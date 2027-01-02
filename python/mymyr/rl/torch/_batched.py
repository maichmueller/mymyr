"""BatchedEnv: N planning environments whose state lives in torch tensors, stepped through the custom ops."""

import operator
from collections.abc import Mapping
from typing import Any, Callable, Literal, NamedTuple, Optional, Union

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor

from mymyr import rl
from mymyr._core import _rl, _rl_torch
from mymyr._waits import as_tensor, first_upload, passive_waits, to_device, to_numpy, wait_scope
from mymyr.rl._ops import require_deterministic
from mymyr.rl._paths import PathStep
from mymyr.rl._starts import Starts
from mymyr.rl._sampling import InstanceSampler, _device_weights, _env_range, _instance_sampler, _num_instances

from . import _ops, _state, rng
from ._graph import CapturedRollout, Rollout, rollout
from ._inputs import TorchInputs
from ._observation import ActionRows, Observer, SuiteObservation
from ._paths import step_path
from ._state import EnvSnapshot

__all__ = ["ActionRows", "BatchedEnv", "Observation", "StepResult", "SuiteObservation"]

_REVISITED = 24  # the position of ``revisited`` in BatchedEnv._step_args
_FINAL_STATES, _FINAL_TASK_IDS = 7, 9  # the positions of these fields in StepResult
_WRITTEN = 14  # the first fields of StepResult, reward to final_cost: the outputs of mymyr::step
_STACKED = 20  # these and count to at_goal, copies of the next observation: the tensors of every step


class Observation(NamedTuple):
    """Owned policy inputs by default; :meth:`BatchedEnv.observation` can explicitly borrow live tensors. ``encoding``
    is the encoded observation of an environment with an ``observation`` encoder (None without one); ``inputs`` the
    arrays of the attached input providers (``obs_inputs``) that it was encoded with, ``{input name: arrays}``."""

    states: Tensor
    task_ids: Tensor
    count: Tensor
    goal_pos: Tensor
    goal_neg: Tensor
    at_goal: Tensor  # bool: the state is a goal (a solved reset, a goal mask that holds): the next step absorbs it
    encoding: Any = None  # the encoding of the rows (see BatchedEnv's observation)
    actions: Any = None  # the expansion rows of the encoding's action entities (ActionRows, with obs_actions)
    action_visited: Any = None  # bool [targets]: the target's successor was visited (track_visited, obs_actions)
    inputs: Any = None  # the input providers' arrays of the observation ({input name: arrays}; obs_inputs)


class StepResult(NamedTuple):
    """The outputs of one :meth:`BatchedEnv.step`, including a stable next observation.

    ``final_states`` precedes autoreset; ``states`` / ``task_ids`` / goal masks describe the next policy observation.
    Empty goal masks have shape [N, 0]. The native environment's public tensors remain borrowed live buffers.

    ``outcome``, ``final_task_ids``, ``final_steps`` and ``final_return`` describe the episode of the step, up to and
    including it, before the autoreset; they are valid in every row, whatever ``final`` is. ``outcome`` is nonzero in
    the one step that ends an episode (:class:`mymyr.rl.Outcome`), so ``final_return[outcome != 0]`` are the returns of
    the episodes that ended. Without autoreset the steps after the end report 0 and keep the episode's return, while
    ``terminated`` and ``truncated`` repeat. With ``costs=True``, ``cost`` is the cost of the step's action and
    ``final_cost`` the sum of the episode's, this one included.

    With an ``observation`` encoder, ``obs`` is the encoding of the next observation (the rows after the step and the
    autoreset) and ``final_obs`` the encoding of the reached states before the autoreset, with the instances and goal
    masks they were reached in (``final=True``; the same batch as ``obs`` without autoreset; None with
    ``final=False``). Both are None without an encoder. Their arrays are new tensors of every step.
    """

    reward: Tensor  # float32
    terminated: Tensor  # bool: goal reached, or a dead end (dead_end_terminal)
    truncated: Tensor  # bool: max_steps reached (not terminated)
    goal: Tensor  # bool: the reached state is a goal
    invalid: Tensor  # bool: an out-of-range index or inapplicable label in a nonterminal, non-stuck row
    schema: Tensor  # int32: the label of the step's action (-1: no move)
    binding: Tensor  # [N, label_width] int32 objects of the row's instance (-1 padding)
    final_states: Tensor  # [N, row_words] int64 with final=True (the reached states before the autoreset), else [0, *]
    outcome: Tensor  # uint8: how the step ended the episode (rl.Outcome: goal 1, dead end 2, step limit 3), 0: not
    final_task_ids: Tensor  # int32: the instance the step was taken in
    final_steps: Tensor  # int32: the episode's steps, this one included
    final_return: Tensor  # float32: the sum of the episode's rewards, this one's included
    cost: Optional[Tensor]  # float32: the cost of the step's action, 0 for no move (costs=True, else None)
    final_cost: Optional[Tensor]  # float32: the sum of the episode's costs, this one included (costs=True, else None)
    count: Tensor  # int32: successors of the state after the step (Label: 0/1; a copy)
    states: Tensor
    task_ids: Tensor
    goal_pos: Tensor
    goal_neg: Tensor
    at_goal: Tensor  # bool: the next observation's state is a goal (an autoreset into a solved initial state)
    obs: Any = None  # the encoding of the next observation
    final_obs: Any = None  # the encoding of the reached states before the autoreset (final=True)
    revisited: Optional[Tensor] = None  # bool [N]: reached state was visited before this step
    actions: Any = None  # the expansion rows of obs's action entities (ActionRows, with obs_actions)
    action_visited: Any = None  # bool [targets] of obs: the target's successor was visited (track_visited, obs_actions)
    inputs: Any = None  # the input providers' arrays of obs ({input name: arrays}; obs_inputs)
    final_inputs: Any = None  # those of final_obs (final=True; obs_inputs; owned with copy=True)
    # with a bank of starts (starts=), else None: the entry the episode began from and that entry's length then
    final_start_ids: Optional[Tensor] = None  # int32
    final_start_length: Optional[Tensor] = None  # int32
    # of probabilistic tasks, else None: the outcome of the action that the step drew (-1: no move)
    drawn: Optional[Tensor] = None  # int32


def _mark_static(t: Tensor) -> None:
    """What ``torch._dynamo.mark_static_address(t)`` does. Calling that would import torch._dynamo, and with it triton,
    which enables the GIL of a free-threaded interpreter, for every environment constructed."""
    t._dynamo_static_input_type = "unguarded"


def _device_index(device: torch.device) -> Optional[int]:
    if device.type == "cpu":
        return None
    if device.type != "cuda":
        raise ValueError(f"mymyr: environments run on the CPU or a CUDA device, not {device}")
    return device.index if device.index is not None else torch.cuda.current_device()


def _task_ids(core: Any, call: str, ids: Any, mask: Optional[Tensor], n: int, device: torch.device, name: str,
              starts: bool = False) -> Tensor:
    """``ids`` (one id for every row, or [n]) as [n] int32 on ``device``. Host values (ints, sequences, NumPy arrays,
    CPU tensors) of ``call`` are checked here: ValueError for an id outside the table's (suite's) instances in a row the
    call uses (``mask``: the masked rows). Device ids are checked on the device: a device environment raises ids outside
    them at :meth:`BatchedEnv.check_errors` and at the general path's next step or refresh (which synchronize).
    ``starts``: the ids name entries of the environments' bank of starts instead."""
    instances = core.num_starts if starts else core.num_instances
    t = as_tensor(ids)
    if t.dim() == 0:
        t = t.expand(n)  # one id for every row
    if t.device.type == "cpu":
        flat = t.reshape(n).to(torch.int64)
        bad = (flat < 0) | (flat >= instances)
        if mask is not None and bool(bad.any()):
            why = "the mask, to find the rows of invalid task_ids"
            bad &= torch.from_numpy(to_numpy(call, why, mask.reshape(n))).to(dtype=torch.bool)
        if bool(bad.any()):
            r = int(bad.nonzero()[0])
            table = core.table
            noun = "suite" if isinstance(table, _rl.TaskSuite) and table.num_domains > 1 else "table"
            what, of = ("start id", f"bank's {instances} entries") if starts else (
                "task id", f"{noun}'s {instances} instances")
            raise ValueError(f"mymyr: {name}: {what} {int(flat[r])} of row {r} is outside the {of}")
    elif t.dtype in (torch.int64, torch.uint32, torch.uint64):  # an id that int32 cannot hold stays outside them
        t = t.to(torch.int64).clamp(-1, instances)
    return to_device(call, "start ids" if starts else "task ids", t.reshape(n), device, torch.int32).contiguous()


def _starts_field(call: str, name: str, value: Any, dtype: torch.dtype, shape: tuple, device: torch.device) -> Tensor:
    """The array ``value`` of the field ``name`` of a :class:`mymyr.rl.Starts` as a tensor of ``dtype`` and ``shape`` on
    ``device``: 64-bit words for int64 (of either signedness), integers for int32, booleans for bool. A ``task_ids``
    value that int32 cannot hold stays an id that names nothing. A ``length`` of another integer type that may not fit
    int32 is checked where its values are read, in host memory, and refused where they are not (a device tensor, under
    torch.compile)."""
    t = as_tensor(value)
    if dtype == torch.int32:
        kind = "integers"
        fits = not (t.dtype.is_floating_point or t.dtype.is_complex or t.dtype == torch.bool)
    else:
        if t.dtype in _state._SIGNED:  # the same bits: 64-bit words
            t = t.view(_state._SIGNED[t.dtype])
        kind = "64-bit words" if dtype == torch.int64 else "booleans"
        fits = t.dtype == dtype
    if not fits or tuple(t.shape) != shape:
        raise ValueError(f"mymyr: {call}: '{name}' must have {kind} and shape {list(shape)}, not {t.dtype} of shape "
                         f"{list(t.shape)}")
    if dtype == torch.int32 and t.dtype not in (torch.int32, torch.int16, torch.int8, torch.uint16, torch.uint8):
        signed, t = t.dtype.is_signed, t.to(torch.int64)  # (uint64 past int64 becomes negative)
        if name == "task_ids":
            t = t.clamp(-1, 0x7FFFFFFF)
        elif torch.compiler.is_compiling() or t.device.type != "cpu":
            raise ValueError(f"mymyr: {call}: '{name}' must be int32 on a device and under torch.compile, where its "
                             "values are not read: convert it with .to(torch.int32)")
        elif bool(((t < (-0x80000000 if signed else 0)) | (t > 0x7FFFFFFF)).any()):
            raise ValueError(f"mymyr: {call}: '{name}' has a value that int32 cannot hold")
    return to_device(call, "starts", t, device, dtype).contiguous()


def _where(mask: Optional[Tensor], new: Tensor, old: Tensor) -> Tensor:
    if mask is None:
        return new
    m = mask.reshape((-1,) + (1,) * (old.dim() - 1))
    return torch.where(m, new, old)


class BatchedEnv:
    """N environments over a TaskSuite or a TaskTable (or a Task), stepped in lockstep (see mymyr.rl.torch).

    The environments' state is held in tensors on ``device`` (None: torch's default device, the CPU unless the program
    set another): ``states`` [N, row_words] int64 (rows over a table are the table's words wide, over a suite the widest
    domain's), ``task_ids`` [N] int32 (each env's instance; global ids over a suite), ``steps`` [N] int32 (the episode's
    steps), ``episode_return`` [N] float32 (the sum of its rewards), with ``costs=True`` ``episode_cost`` [N] float32
    (the sum of its steps' costs), ``episode_over`` [N] bool (it has ended and the row was not reset; written without
    autoreset only), ``draws`` [N] int64 (the RNG draw counters), ``reset_counts`` [N] int32 (with a sampler: each env's
    instance draw counter, uint32 bits), ``seed`` [] int64 (the 64 bits of the RNG key, which :meth:`set_seed` changes:
    a policy that samples with this tensor is reseeded with the environments, in a captured rollout too), ``count`` [N]
    int32 (successors of the current state), ``at_goal`` [N] bool (the current state is a goal: reset, step and refresh
    keep it, a step absorbs those rows), with ``goals=True`` the per-env goal masks ``goal_pos`` / ``goal_neg`` [N,
    words] int64 (the step's goal test is then the mask test; reset sets the instances' goals unless given), and, on a
    device's fast path, the cache ``counts`` / ``views``. The methods run the custom ops ``mymyr::reset`` /
    ``mymyr::step`` / ``mymyr::refresh`` on these tensors in place (on torch's current stream), so they trace under
    ``torch.compile``. Writing ``states``, ``task_ids`` or the goal masks directly needs :meth:`refresh`; the seed is
    written by :meth:`set_seed` only.

    ``env_ids`` [N] int64 are the ids of the environments' random streams, ``first_env + i``: a policy that draws per
    environment passes them to :func:`mymyr.rl.segment_sample` and hindsight relabels to
    :func:`mymyr.rl.her_relabel`, so that environments of one batch that are held by several ``BatchedEnv``, each with
    its own ``first_env``, draw what one holding all of them draws. They do not change and are not to be written.

    ``starts=B`` (with ``goals=True``) gives the environments a bank of B starts, each a state with its instance and
    goal (:class:`mymyr.rl.Starts`), which :meth:`set_starts` replaces while they run; it begins as the instances' own
    problems (entry k: instance ``k % num_instances``). Resets and autoresets then draw entries of the bank, not
    instances: ``sampler`` and :meth:`set_instance_weights` are over the B entries, ``reset(start_ids=)`` and
    ``step(next_start_ids=)`` name them (``task_ids=`` and ``next_task_ids=`` are refused), ``start_ids`` [N] int32 are
    the entries the episodes began from and ``start_length`` [N] int32 their lengths, copied at the reset, and
    ``StepResult.final_start_ids`` / ``final_start_length`` are those of the episode of the step. ``task_ids`` stay the
    instances of the rows.

    ``max_steps`` truncates an episode after that many steps: one limit, or one per instance (a sequence or an array
    [num_instances] of ints; None: never).

    ``costs=True`` gives every step a cost, that of its action under the instance's objective (``StepResult.cost``): 1 in
    a task without action costs, the sum of what the action adds to ``total-cost``, or the change of a metric over the
    state's numeric fluents. A row that does not move costs 0; the reward does not include the cost. ValueError for a
    metric that is maximized or adds other terms to ``total-cost``, and for actions that decrease, assign or scale it.
    Costs of conditional effects and of numeric fluents depend on the state: a device computes them in the step over
    numeric tables, and on the host, which waits, on the general path.

    ``sampler="auto"`` samples instances uniformly unless constructor ``task_ids`` pin the assignment. ``sampler=None``
    keeps instances, ``"uniform"`` always samples, and ``rl.InstanceSampler(I, weights)`` specifies a weighted
    curriculum, which :meth:`set_instance_weights` changes while the environments run. Sampling uses independent per-env
    reset counters, so partial resets and batch splits agree; the native reset and step draw the instances (the draws of
    ``InstanceSampler.sample`` with the seed, env id ``first_env + i`` and the env's counter), on the CPU and on a
    device alike, inside captured steps too.
    ``autoreset=True`` restarts finished environments within the step in sampled instances or explicit
    ``next_task_ids[i]`` (``final=True`` returns the reached states); TorchRL's convention is ``autoreset=False`` plus
    ``reset(mask)``. ``step(action=None)`` is the random policy: a uniform successor from the counter-based RNG (seed,
    env id ``first_env + i``, draw counter), the same on the CPU and on any device and batch split.

    Probabilistic tasks (``probabilistic``): actions are the task's, and every move draws the outcome of its
    action from (seed, env id, draw counter), reported as ``StepResult.drawn`` (-1: no move). With ``obs_actions`` the
    action rows hold labels only (``succ_hash``, ``noop`` and ``action_visited`` are None), and ``obs_drop_noops`` is
    refused.

    ``actions="label"`` takes ``step((schema, binding))`` with int32 tensors [N] and [N, L] on the environments'
    device, where L is at least the largest schema arity. It validates and applies the label directly, without
    enumerating successors. ``count`` is then 0/1 (whether an applicable action exists); ``step(None)`` and
    ``random_actions`` are unavailable. Inapplicable labels do not move and set ``invalid`` in a nonterminal state with
    applicable actions. Padding past a schema's arity is ignored. Labels use each row's domain's schemas and instance's
    objects. On a device, label steps make no host round trip and can be captured (``rollout`` and ``capture`` with a
    policy returning the labels); they need tables without axioms (classical ones without
    conditional effects) whose schemas have at most 16 parameters (``fast_unsupported(table, actions="label")`` says why
    not).

    ``track_visited=H`` keeps hash tables ``visited`` int64 [N, H], ``visited_count`` int32 [N], and
    ``visited_status`` int32 [N] (sticky bit 0: overflow) on ``device``. H is a power of two in [2, 2^20]; True selects
    the next power of two at least 2 * (max_steps + 1), requiring bounded episodes. Reset inserts the initial state;
    step reports ``revisited`` before inserting the reached state and before any autoreset clears its table.
    Equal state hashes share one entry. Above 3/4 occupancy new keys are skipped, so membership can miss revisits.
    ``clear_visited(mask)`` clears selected histories and inserts their current states; refresh keeps histories.
    The table and counts are borrowed read-only views; status can be acknowledged with ``visited_status.zero_()``.
    A device keeps the tables with the same layout and values as the CPU, without host synchronization, and captures
    them with the steps. With ``obs_actions`` and an encoder that lists targets, ``Observation.action_visited`` and
    ``StepResult.action_visited`` say for each target of the encoding (bool [targets], aligned with
    ``target_entity``; a tuple per domain batch over a suite) whether it is an action entity whose successor is in its
    environment's table, the table after the step and its autoreset (a no-op successor is always visited).

    Encoded observations: ``observation`` is a ``mymyr.encoding.FlatRelationEncoder`` or ``SimpleEncoder`` of the
    environments' table (over a suite of several domains: one encoder per domain, in the suite's order). Every step
    then encodes the next observation (``StepResult.obs``) and, with ``final=True``, the reached states before the
    autoreset (``StepResult.final_obs``), from the environment tensors after the step and on torch's current stream; the
    goal relations hold the per-env goal masks with ``goals=True``. On a device the encoding runs the device encoder; on
    the CPU the host encoder. ``obs_capacities`` (``dict(entities=, args=)``, plus ``targets=`` if it has targets and
    ``graphs=``, by default N; over a suite one dict for every domain or one per domain) gives the arrays fixed sizes:
    the true sizes are in the batch's ``device_sizes`` (``sizes``), and a batch that does not fit is all zero with its
    overflow flag set. Without capacities each encoding is exact, which on a device waits for the batch's sizes once
    (and cannot be captured). ``obs_actions=True`` adds the action relations of the observed states (their expansion;
    with capacities the device expansion is bounded, keeps its status on the device and captures with the step;
    tables requiring host expansion are rejected); by default observations hold no action tuples. With ``obs_actions``
    the observation's expansion rows come along as ``Observation.actions`` / ``StepResult.actions``
    (:class:`ActionRows`: labels, successor hashes and no-op flags, without a second expansion), exactly
    the actions ``step`` takes also with ``witness_pruning`` (``canonical_order=False``, whose indices are in another
    order, is refused; with ``actions="label"`` every applicable binding, under either option), and
    ``obs_drop_noops=True`` leaves out the actions whose successor equals the state (unless every successor of the
    state is one): their action entities are absent, the others keep their successor index as
    ``entity_ref``, so ``mymyr.encoding.action_indices`` still gives the actions the environment takes. With
    capacities the most actions of the batch bound the kept action rows (``entities`` action entities, or for actions
    without nodes as many as ``args`` has arguments for, times the largest number of schemas that share an action
    relation), and ``obs_capacities['successors']`` the successors before the drop (default: the same
    rows; with ``obs_drop_noops`` set it to the most successors the observed states have); more of either is an
    overflow, reported alike on the CPU and on a device. Over a suite an observation is a :class:`SuiteObservation`:
    one batch per domain and each row's index in its batch.

    Rollouts: :meth:`rollout` runs steps with a policy ``policy(env, obs)``, which reads each step's encoded observation
    and may return extras such as log-probabilities, and stacks their outputs; :meth:`capture` runs the same rollout as
    one CUDA graph.

    CUDA graphs: on a device's fast path (``capturable``) reset, refresh, step and random_actions synchronize nothing
    and allocate nothing (the environment's scratch is sized for N at construction), and the state tensors are marked
    static for torch.compile (they keep their addresses; assign into them in place). So loops of
    steps capture into CUDA graphs: :meth:`capture` (``torch.cuda.CUDAGraph``), ``torch.cuda.graph`` around the calls,
    or ``torch.compile(mode="reduce-overhead")`` of a function that steps; the encoding of observations with
    ``obs_capacities`` waits for nothing, so it is captured with the steps. On the general path the compiled calls are
    the ``cudagraph_unsafe`` ops ``mymyr::step_sync`` / ``refresh_sync``, which torch.compile leaves out of its graphs.
    """

    @torch.inference_mode(False)  # what is made here is written in place, inside inference mode and outside it
    def __init__(
        self,
        table: Any,
        num_envs: int,
        *,
        task_ids: Optional[Any] = None,
        sampler: Any = "auto",
        device: Union[str, torch.device, None] = None,
        goals: bool = False,
        seed: int = 0,
        max_steps: int | ArrayLike | None = None,
        step_reward: float = 0.0,
        goal_reward: float = 1.0,
        dead_end: str = "no_successors",
        dead_end_reward: float = 0.0,
        dead_end_terminal: bool = True,
        autoreset: bool = True,
        canonical_order: bool = True,
        witness_pruning: bool = False,
        path: str = "auto",
        threads: int = 1,
        ctx: Any = None,
        first_env: int = 0,
        observation: Any = None,
        obs_capacities: Any = None,
        obs_actions: bool = False,
        obs_drop_noops: bool = False,
        actions: Literal["index", "label"] = "index",
        track_visited: bool | int = False,
        obs_inputs: Any = None,
        costs: bool = False,
        starts: Optional[int] = None,
    ) -> None:
        self.device = torch.get_default_device() if device is None else torch.device(device)
        self.num_envs, self.first_env = _env_range(num_envs, first_env)
        if actions not in ("index", "label"):
            raise ValueError("mymyr: actions must be 'index' or 'label'")
        self.actions = actions
        index = _device_index(self.device)
        self.device = torch.device("cpu") if index is None else torch.device("cuda", index)  # as tensors report it
        if starts is not None:
            starts = operator.index(starts)
            if not 1 <= starts <= 0x7FFFFFFF:
                raise ValueError("mymyr: starts must be the number of entries of the bank, in [1, 2**31 - 1]")
            if not goals:
                raise ValueError("mymyr: BatchedEnv: a bank of starts needs per-env goals (goals=True): every start "
                                 "has its own goal")
            if task_ids is not None:
                raise ValueError("mymyr: BatchedEnv: with a bank of starts, task_ids= is refused: episodes begin from "
                                 "entries of the bank (reset(start_ids=) names them)")
        given = _instance_sampler(sampler, starts or _num_instances(table), default_uniform=task_ids is None,
                                  starts=starts is not None)
        self.core = _rl_torch.Env(
            table, device=index, ctx=ctx, seed=seed, max_steps=max_steps, step_reward=step_reward,
            goal_reward=goal_reward, dead_end=dead_end, dead_end_reward=dead_end_reward,
            dead_end_terminal=dead_end_terminal, autoreset=autoreset, canonical_order=canonical_order,
            witness_pruning=witness_pruning, path=path,
            threads=threads, actions=actions, sampler=given, costs=costs, starts=starts,
        )  # fmt: skip
        limits = self.core.max_steps
        self.visited_capacity = _rl._visited_capacity(track_visited, None if limits is None else int(np.max(limits)))
        self.handle = _ops.register(self.core)
        self.multi = self.core.num_instances > 1
        self.num_starts = self.core.num_starts  # the entries of the bank of starts, 0 without one
        self._probabilistic = self.core.probabilistic
        self._autoreset = bool(autoreset)
        n, d = self.num_envs, self.device
        self.states = torch.zeros((n, self.core.row_words), dtype=torch.int64, device=d)
        self.task_ids = torch.zeros(n, dtype=torch.int32, device=d)
        # the sampler's per-env counters (uint32 bits): every reset and autoreset of an env advances its own
        self.reset_counts = torch.zeros(n, dtype=torch.int32, device=d)
        # the distribution of the instances (uint32 bits), which set_instance_weights writes; over one instance the
        # table only takes the check of its weight
        self._sampler, self._thresholds = None, None
        if given is not None:
            self._thresholds = first_upload(given.thresholds.astype(np.int32), d)
            self._sampler = InstanceSampler._of(self._thresholds)
        elif (self.num_starts or self.core.num_instances) == 1:
            self._thresholds = torch.full((1,), -1, dtype=torch.int32, device=d)
        # with a bank of starts: the entry each env's episode began from, and that entry's length then
        self.start_ids = torch.zeros(n, dtype=torch.int32, device=d) if self.num_starts else None
        self.start_length = torch.zeros(n, dtype=torch.int32, device=d) if self.num_starts else None
        H = self.visited_capacity
        self.visited = torch.zeros((n, H), dtype=torch.int64, device=d) if H else None
        self.visited_count = torch.zeros(n, dtype=torch.int32, device=d) if H else None
        self.visited_status = torch.zeros(n, dtype=torch.int32, device=d) if H else None
        self.env_ids = torch.arange(self.first_env, self.first_env + n, dtype=torch.int64, device=d)
        self.steps = torch.zeros(n, dtype=torch.int32, device=d)
        self.episode_return = torch.zeros(n, dtype=torch.float32, device=d)
        self.episode_cost = torch.zeros(n, dtype=torch.float32, device=d) if costs else None
        self.episode_over = torch.zeros(n, dtype=torch.bool, device=d)
        self.draws = torch.zeros(n, dtype=torch.int64, device=d)
        self.seed = torch.full((), rng._signed(self.core.seed), dtype=torch.int64, device=d)
        self.counts = torch.zeros((n, self.core.cache_schemas), dtype=torch.int32, device=d)
        self.views = torch.zeros((n, self.core.cache_view_words), dtype=torch.int64, device=d)
        self.count = torch.zeros(n, dtype=torch.int32, device=d)
        self.at_goal = torch.zeros(n, dtype=torch.bool, device=d)
        self.goal_pos: Optional[Tensor] = None
        self.goal_neg: Optional[Tensor] = None
        self._no_goals = self.states.new_empty((n, 0))  # the goal masks of observations without goals
        if goals:
            self.goal_pos = torch.zeros((n, self.core.words), dtype=torch.int64, device=d)
            self.goal_neg = torch.zeros((n, self.core.words), dtype=torch.int64, device=d)
        # CUDA graphs: the scratch of N rows
        self.capturable = index is not None and not self.core.capture_unsupported
        if index is not None:
            self.core.reserve(n)
        if observation is None and (obs_capacities is not None or obs_actions or obs_drop_noops):
            raise ValueError("mymyr: obs_capacities, obs_actions and obs_drop_noops need an observation encoder")
        self._observer = None if observation is None else Observer(self, observation, obs_capacities, obs_actions,
                                                                    obs_drop_noops)
        from mymyr.rl._inputs import attach

        attachments = attach(obs_inputs, None if self._observer is None else self._observer.encoders,
                             device=str(self.device), words_dtype="int64")
        self._inputs = None
        if attachments:
            # updated by the step itself (registered with the environment)
            self._inputs = TorchInputs(attachments, n, self.core.words, self.core.label_width, d, self.handle,
                                       self.core.row_words, self._autoreset)
        if index is not None:  # CUDA graphs: the tensors that change in place at fixed addresses
            for t in (*self._tensors(), self.seed, self.env_ids):
                _mark_static(t)
        self._layout, self._cache_layout = _state.layout(self), _state.cache_layout(self)
        with passive_waits():
            if task_ids is not None:
                task_ids = _task_ids(self.core, "BatchedEnv", task_ids, None, n, d, "task_ids")
            self.reset(task_ids=task_ids)

    @property
    def table(self) -> Any:
        """The Task, TaskTable or TaskSuite of the instances."""
        return self.core.table

    @property
    def sampler(self) -> Optional[InstanceSampler]:
        """The distribution of the instances that resets and autoresets draw (None: no sampling, or one instance).
        Read-only: :meth:`set_instance_weights` changes it. Its ``thresholds`` is the live int32 tensor [num_instances]
        on ``device`` (the bits of the uint32 values), which the steps read. With a bank of starts it is the
        distribution of the bank's entries, [num_starts]."""
        return self._sampler

    @property
    def num_instances(self) -> int:
        """The number of instances an episode can start in (task ids 0 .. num_instances - 1)."""
        return self.core.num_instances

    @property
    def row_words(self) -> int:
        """Words per state row: the atom words, then the numeric words."""
        return self.core.row_words

    @property
    def words(self) -> int:
        """Atom words per state row (the table's words, at least 1)."""
        return self.core.words

    @property
    def label_width(self) -> int:
        """Columns of a step's binding output (the largest arity, at least 1)."""
        return self.core.label_width

    @property
    def goals(self) -> bool:
        """Whether the environments carry per-env goal masks (``goals=True``)."""
        return self.goal_pos is not None

    @property
    def costs(self) -> bool:
        """Whether the steps have costs (``costs=True``)."""
        return self.episode_cost is not None

    @property
    def probabilistic(self) -> bool:
        """Whether the tasks are probabilistic: every step draws the outcome of its action (``StepResult.drawn``)."""
        return self._probabilistic

    def _ids(self) -> Optional[Tensor]:
        return self.task_ids if self.multi else None

    def _expansion_order(self) -> dict[str, bool]:
        """The ``rl.expand`` options that list a state's successors as the environment's actions, in index order (labels
        name every applicable binding, whatever the environment's options)."""
        if self.actions == "label":
            return dict(canonical_order=True, witness_pruning=False)
        return dict(canonical_order=self.core.canonical_order, witness_pruning=self.core.witness_pruning)

    @property
    def observation_encoders(self) -> Optional[list]:
        """The observation encoders (one per domain over a suite of several domains), or None."""
        return None if self._observer is None else list(self._observer.encoders)

    def observation(self, *, copy: bool = True) -> Observation:
        """Policy inputs that survive later steps/resets by default. ``copy=False`` borrows the live buffers. With an
        observation encoder, ``encoding`` is the encoding of the current rows (new arrays either way)."""
        return self._observation(copy)

    def _observation(self, copy: bool, encode: bool = True) -> Observation:
        """:meth:`observation`; ``encode=False`` leaves out the encoding and what belongs to it."""
        keep = _ops.owned if copy else (lambda tensor: tensor)
        inputs = None if self._inputs is None else self._inputs.arrays(copy)
        encoding, actions = self._observe(inputs) if encode else (None, None)
        return Observation(
            keep(self.states), keep(self.task_ids), keep(self.count),
            keep(self.goal_pos) if self.goals else self._no_goals, keep(self.goal_neg) if self.goals else self._no_goals,
            keep(self.at_goal), encoding, actions, self._action_visited(encoding, actions), inputs,
        )

    @property
    def input_attachments(self) -> tuple:
        """The input providers attached with ``obs_inputs`` (``mymyr.rl.Attachment`` records, by input name)."""
        return () if self._inputs is None else self._inputs.attachments

    @property
    def input_bytes_per_env(self) -> int:
        """The bytes the attached input providers keep per environment (``mymyr.rl.bytes_per_env``; 0 without)."""
        return 0 if self._inputs is None else self._inputs.nbytes_per_env

    def _action_visited(self, encoding: Any, actions: Any) -> Any:
        """The observation's ``action_visited`` against the current tables (None without visited tables, action rows
        or targets)."""
        if not self.visited_capacity or actions is None or not self._observer.has_targets:
            return None
        return self._observer.action_visited(encoding, actions, self.visited, self.visited_count)

    def _goal_masks(self) -> Optional[tuple[Tensor, Tensor]]:
        return (self.goal_pos, self.goal_neg) if self.goals else None

    def encode_observation(self) -> Any:
        """The encoding of the current rows (states, task ids and goal masks) with the observation encoder; None without
        one. On torch's current stream, like a step's ``obs``."""
        return self._observe(None if self._inputs is None else self._inputs.arrays(False))[0]

    def _exact_observations(self) -> bool:
        """Whether an encoded observation waits for the device, for its sizes: those without ``obs_capacities``."""
        observer = self._observer
        return observer is not None and observer.capacities is None and self.device.type == "cuda"

    def _observe(self, inputs: Optional[dict]) -> tuple[Any, Any]:
        """The encoding of the current rows (with the providers' arrays ``inputs``) and the expansion rows of its
        action entities (None, None without an observation encoder)."""
        if self._observer is None:
            return None, None
        return self._observer.encode(self.states, self.task_ids, self._goal_masks(), inputs)

    def _before_step(self, final: bool) -> Optional[tuple]:
        """The goal masks before an autoresetting step, which its final observation needs (() for none, None without a
        final observation); the step returns the task ids, and the providers' pre-step columns are staged already."""
        if self._observer is None or not final or not self._autoreset:
            return None
        return () if self.goal_pos is None else (_ops.owned(self.goal_pos), _ops.owned(self.goal_neg))

    def _after_step(self, before: Optional[tuple], written: tuple, final: bool, owned: bool = True,
                    returned: bool = True) -> tuple[Any, Any]:
        """After the step (which appended the providers' executed transitions and started the autoreset rows over):
        with autoreset the final observation is encoded from the reached states, their instances (both ``written`` by
        the step), their goals and the providers' final views. Returns the final observation's encoding and inputs
        (None, None without autoreset: the next observation is the final one); ``owned=False`` lends the providers' final views (until the next step).
        ``returned=False``: the inputs serve the final encoding only."""
        inputs = self._inputs
        final_obs, final_inputs = None, None
        if final and self._autoreset:
            if inputs is not None and (returned or before is not None):
                final_inputs = inputs.arrays(owned, final=True)
            if before is not None:
                final_obs = self._observer.encode(written[_FINAL_STATES], written[_FINAL_TASK_IDS], before or None,
                                                  final_inputs)[0]
        return final_obs, final_inputs

    def encode_transitions(self, encoder: Any, *, actions: Any = None, capacities: Any = None) -> Any:
        """Encode the current rows and successors with a transition or transition-effects encoder on this device.

        ``actions`` may supply an existing expansion; otherwise successors are expanded on the current stream, in the
        environment's successor order (``canonical_order``, ``witness_pruning``).
        ``capacities`` has the encoder's usual meaning. The returned arrays own their storage.
        """
        from mymyr import encoding
        from mymyr.rl import as_table

        if not isinstance(encoder, (encoding.FlatTransitionEncoder, encoding.FlatTransitionEffectsEncoder)):
            raise ValueError("mymyr: encoding: encode_transitions needs a transition encoder")
        require_deterministic(self.core.table, "encode_transitions")
        if as_table(encoder.table).fingerprint != as_table(self.core.table).fingerprint:
            raise ValueError("mymyr: encoding: the transition encoder belongs to another table")
        order = self._expansion_order()
        if actions is None and (order["witness_pruning"] or not order["canonical_order"]):
            if self.device.type == "cuda" and capacities is not None:
                from mymyr.encoding._device_horizon import _bounded_expansion

                actions = _bounded_expansion(encoder, self.states, self.task_ids, False, capacities, **order)
            else:
                stream = {} if self.device.type != "cuda" else dict(framework="torch", stream=_ops._stream(self.states))
                actions = rl.expand(encoder.table, self.states, self.task_ids, **order, **stream)
        return encoder.encode(self.states, self.task_ids, goals=self._goal_masks(), actions=actions,
                              framework="torch", capacities=capacities)

    def is_goal(self) -> Tensor:
        """Whether each environment's current state is a goal (the goal masks' test with goals=True): [N] bool on
        ``device``, tested on torch's current stream without stepping (``at_goal`` holds the same flags when the
        tensors were not written since the last reset, step or refresh)."""
        out = torch.empty(self.num_envs, dtype=torch.bool, device=self.device)
        self.core.goal(self.states, self._ids(), goal_pos=self.goal_pos, goal_neg=self.goal_neg, out=out,
                       stream=_ops._stream(self.states))
        return out

    def _tensors(self) -> list[Tensor]:
        """The tensors that the environments' calls write in place."""
        return [*_state.columns(self).values(), *(() if self._thresholds is None else (self._thresholds,))]

    def _mask(self, call: str, mask: Tensor) -> Tensor:
        """The rows ``mask`` of ``call`` as bool [N] on ``device``."""
        return to_device(call, "a mask", mask.reshape(self.num_envs), self.device, torch.bool).contiguous()

    def _counters(self) -> Optional[Tensor]:
        """The reset counters the native reset and step advance (None without a sampler: nothing to count)."""
        return None if self._sampler is None else self.reset_counts

    def _distribution(self) -> Optional[Tensor]:
        """The table that the native reset and step draw instances from (None without a sampler)."""
        return None if self._sampler is None else self._thresholds

    def _named(self, call: str, task_ids: Any, start_ids: Any, task_name: str, start_name: str) -> tuple[Any, str]:
        """What a call names for the rows' next episodes, with the name of its argument: instances ``task_ids``, or with
        a bank of starts its entries ``start_ids``. The other one is refused."""
        if self.num_starts:
            if task_ids is not None:
                raise ValueError(f"mymyr: {call}: environments with a bank of starts take {start_name}= (entries of "
                                 f"the bank), not {task_name}=")
            return start_ids, start_name
        if start_ids is not None:
            raise ValueError(f"mymyr: {call}: {start_name}= is for environments with a bank of starts (starts=)")
        return task_ids, task_name

    def _choices(self, call: str, task_ids: Any, start_ids: Any, task_name: str, start_name: str,
                 mask: Optional[Tensor] = None, where: Optional[str] = None) -> Optional[Tensor]:
        """:meth:`_named`'s ids [N] int32 on ``device`` (None: nothing). ``where`` stands for the argument's name in the
        message about an id that is out of range."""
        ids, name = self._named(call, task_ids, start_ids, task_name, start_name)
        if ids is None:
            return None
        return _task_ids(self.core, call, ids, mask, self.num_envs, self.device, where or name,
                         starts=self.num_starts > 0)

    def _next_ids(self, call: str, next_task_ids: Any, next_start_ids: Any) -> Optional[Tensor]:
        """:meth:`_choices` of the autoresets of a step, as the step takes them."""
        ids = self._choices(call, next_task_ids, next_start_ids, "next_task_ids", "next_start_ids")
        return ids if self.multi or self.num_starts else None  # a table of one: every instance is 0

    def set_starts(self, starts: Starts, mask: Optional[Tensor] = None) -> None:
        """Replaces entries of the bank of starts (``starts=``): entry k takes the start state, instance, goal and
        length of row k of ``starts`` (a :class:`mymyr.rl.Starts` of tensors with ``num_starts`` rows) where
        ``starts.valid[k]`` and ``mask[k]`` (bool [B]; None: all); the others stay. Later resets and autoresets begin
        their episodes from the new entries; running episodes, whose states and goals are their own, and
        ``start_length`` of them are untouched.

        ``task_ids`` and ``length`` may be of any integer type. A ``length`` that int32 cannot hold raises ValueError; a
        length of a type that may hold such a value (int64, uint32, uint64) must be in host memory for that check, so a
        device tensor, and any tensor under torch.compile, is int32 (or narrower).

        On a device in stream order on torch's current stream: steps enqueued before read the old entries, steps and
        graph replays after the new ones. On the fast path nothing waits with arrays on the device, and the call may be
        captured, alone or in a graph with what makes the starts. An entry with a task id outside the table, or a state
        or goal with slots its instance does not have, is refused: ValueError on the CPU, and nothing is written; a
        device leaves that entry as it was and :meth:`check_errors` reports it."""
        call = "BatchedEnv.set_starts"
        if not self.num_starts:
            raise ValueError("mymyr: set_starts needs environments with a bank of starts (starts=)")
        if not isinstance(starts, Starts):
            raise TypeError(f"mymyr: {call} takes a mymyr.rl.Starts, not {type(starts).__name__}")
        B, d = self.num_starts, self.device
        # (the widths from the tensors: torch.compile does not trace the core's properties)
        row_words, words = self.states.shape[1], self.goal_pos.shape[1]
        fields = [
            _starts_field(call, "states", starts.states, torch.int64, (B, row_words), d),
            _starts_field(call, "task_ids", starts.task_ids, torch.int32, (B,), d),
            _starts_field(call, "goal_pos", starts.goal_pos, torch.int64, (B, words), d),
            _starts_field(call, "goal_neg", starts.goal_neg, torch.int64, (B, words), d),
            None if starts.length is None else _starts_field(call, "length", starts.length, torch.int32, (B,), d),
            None if starts.valid is None else _starts_field(call, "valid", starts.valid, torch.bool, (B,), d),
            None if mask is None else _starts_field(call, "mask", mask, torch.bool, (B,), d),
        ]
        op = _ops.set_starts if self.capturable else _ops.set_starts_sync
        op(self.handle, self.start_ids, *fields)

    def reset(
        self,
        mask: Optional[Tensor] = None,
        *,
        task_ids: Optional[Tensor] = None,
        goal_pos: Optional[Tensor] = None,
        goal_neg: Optional[Tensor] = None,
        start_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """Resets all environments, or those with mask[i] ([N] bool), to sampled instances (their current instances
        with sampler=None); returns ``count``. ``task_ids`` [N] overrides sampling for reset rows; ``goal_pos`` /
        ``goal_neg`` [N, words] (goals=True) set the reset rows' goals (default: their instances' goals). ``at_goal``
        reports the reset states that are goals already (solved initial states, given goals that hold).

        With a bank of starts the rows begin from drawn entries of the bank (their current ones with sampler=None), or
        from ``start_ids`` [N]; each takes the entry's state, instance, goal and length."""
        if mask is not None:
            mask = self._mask("BatchedEnv.reset", mask)
        ids, entries = self.task_ids, self.start_ids
        # the op draws the reset rows' instances into task_ids, or their entries into start_ids
        sample = task_ids is None and start_ids is None and self._sampler is not None
        new = self._choices("BatchedEnv.reset", task_ids, start_ids, "task_ids", "start_ids", mask, where="reset")
        if new is not None:
            if self.num_starts:
                entries = _where(mask, new, entries).contiguous()
            else:
                ids = _where(mask, new, ids)
        keep = goal_pos is not None or goal_neg is not None
        pos, neg = self.goal_pos, self.goal_neg
        if keep:
            if not self.goals or goal_pos is None or goal_neg is None:
                raise ValueError("mymyr: per-env goals need goals=True and both goal_pos and goal_neg")
            new_pos, new_neg = (to_device("BatchedEnv.reset", "goals", g, self.device, pos.dtype)
                                for g in (goal_pos, goal_neg))
            pos = _where(mask, new_pos.expand_as(pos), pos).contiguous()
            neg = _where(mask, new_neg.expand_as(neg), neg).contiguous()
        # Host reset validates every selected mask against the proposed ids before mutating any output.
        args = (
            self.handle, self.states, ids if self.multi else None, self.steps, self.episode_return, self.episode_cost,
            self.episode_over, self.counts, self.views, pos, neg, self.count, self.at_goal, mask, keep, self.visited,
            self.visited_count, self.visited_status, self._counters(), sample, self.first_env, self._distribution(),
            entries, self.start_length,
        )  # fmt: skip
        _ops.reset(*args)
        if ids is not self.task_ids:
            self.task_ids.copy_(ids)
        if entries is not self.start_ids:
            self.start_ids.copy_(entries)
        if keep:
            self.goal_pos.copy_(pos)
            self.goal_neg.copy_(neg)
        if self._inputs is not None:
            self._inputs.clear(mask, self.states, self.task_ids, self.steps)
        return self.count

    def clear_visited(self, mask: Optional[Tensor] = None) -> None:
        """Clear all tables, or rows selected by bool mask [N], and insert their current states.

        Use after writing states directly; refresh() only updates the action and goal caches. Overflow status is
        sticky across resets and clears; visited_status.zero_() explicitly acknowledges it.
        """
        if not self.visited_capacity:
            return
        if mask is not None:
            mask = self._mask("BatchedEnv.clear_visited", mask)
        args = (self.handle, self.states, self._ids(), self.visited, self.visited_count, self.visited_status, mask)
        _ops.clear_visited(*args)

    def refresh(self) -> Tensor:
        """Recomputes the cache, ``count`` and ``at_goal`` after the caller wrote ``states``, ``task_ids`` or the goal
        masks. Goals stay in the written instance's slot layout; bits outside its fluent slots raise ValueError on
        the host or set a device error reported by :meth:`check_errors`. The episode goes on: who starts one by writing
        states also zeroes the rows of ``steps``, ``episode_return``, ``episode_cost`` and ``episode_over`` (and clears
        the visited tables, :meth:`clear_visited`)."""
        self._refresh_rows()
        if self._inputs is not None:
            self._inputs.refresh(self.states, self.task_ids, self.steps)
        return self.count

    def _refresh_rows(self) -> None:
        """:meth:`refresh` without the input providers."""
        args = (
            self.handle, self.states, self._ids(), self.counts, self.views, self.goal_pos, self.goal_neg, self.count,
            self.at_goal,
        )  # fmt: skip
        (_ops.refresh if self.capturable else _ops.refresh_sync)(*args)

    def step(
        self, action: Tensor | tuple[Tensor, Tensor] | None = None, *, next_task_ids: Optional[Tensor] = None, final: bool = True,
        copy: bool = True, next_start_ids: Optional[Tensor] = None,
    ) -> StepResult:
        """One step of every environment; ``action`` [N] int64 indexes the successors in the environment's order
        (canonical unless ``canonical_order=False``; None: the random policy). It is not the place of an action among
        the targets of an observation, which are in the order of the action relations: a policy that chooses a target
        takes ``mymyr.encoding.action_of_target(obs, slots)``. With ``actions="label"``, action is a tuple (int32 [N] schema,
        int32 [N, L] binding), checked and applied directly; None is refused and count is 0/1. ``next_task_ids`` [N]
        overrides sampling for autoresetting environments (None: sample, or keep their instances with sampler=None);
        with a bank of starts ``next_start_ids`` [N] names their next entries in its place.
        ``final=True`` retains the reached state before reset;
        ``copy=True`` owns the next observation. ``copy=False`` explicitly borrows live observation buffers."""
        next_ids = None
        if next_task_ids is not None or next_start_ids is not None:
            next_ids = self._next_ids("BatchedEnv.step", next_task_ids, next_start_ids)
        if torch.compiler.is_compiling() or not self._exact_observations():
            return self._step(action, next_ids, final, copy)
        with wait_scope("BatchedEnv.step", "the sizes of its observations, without obs_capacities"):
            return self._step(action, next_ids, final, copy)

    def step_path(
        self, schema: Optional[Tensor], binding: Optional[Tensor], index: Optional[Tensor], length: Tensor, *,
        gamma: float = 1.0, next_task_ids: Optional[Tensor] = None, final: bool = False,
        next_start_ids: Optional[Tensor] = None,
    ) -> PathStep:
        """Steps along a path of actions: environment i takes ``min(length[i], T)`` steps with the actions
        ``index[i, k]`` (successor indices [N, T], as for :meth:`step`) or, with ``actions="label"``, with the labels
        ``schema[i, k]`` [N, T] and ``binding[i, k]`` [N, T, L]; the other arrays are not read and may be None.
        ``length`` [N] (negative counts as 0). Each step is a step as :meth:`step` makes it, with its counters, costs,
        visited table and input providers. An environment stops after the step that ends its episode (autoreset happens
        in that step) or got an inapplicable action (``invalid``); the rest of its path is not played. An environment
        whose path is over, or empty, keeps its whole state.

        Returns a :class:`mymyr.rl.PathStep` of tensors: ``reward`` is the sum of ``gamma^k`` times the reward
        of step k, ``steps`` the steps made; ``final=True`` retains the reached states before any autoreset.
        ``next_task_ids`` / ``next_start_ids`` [N]: as for :meth:`step`. No observation is encoded:
        :meth:`observation` gives the one after the paths.

        It makes T steps of all N environments and keeps a copy of their state for each, so its cost is that of T steps
        and T :meth:`snapshot` copies, whatever the lengths (on the CPU it stops once no path goes on). It waits for
        nothing that a step does not wait for, and on a device's fast path it captures into CUDA graphs and traces under
        ``torch.compile``."""
        next_ids = self._next_ids("BatchedEnv.step_path", next_task_ids, next_start_ids)
        return step_path(self, schema, binding, index, length, gamma, next_ids, final)

    def _step(self, action: Tensor | tuple[Tensor, Tensor] | None, next_ids: Optional[Tensor], final: bool,
              copy: bool, encode: bool = True) -> StepResult:
        """:meth:`step` with what :meth:`_next_ids` gave; ``encode=False`` leaves out the encoding of the next
        observation."""
        args = self._step_args(action, next_ids, final)
        before = self._before_step(final)
        r = (_ops.step if self.capturable else _ops.step_sync)(*args)
        final_obs, final_inputs = self._after_step(before, r, final, owned=copy)
        observation = self._observation(copy, encode)
        if final and not self._autoreset:  # without autoreset the reached states are the next observation
            final_obs, final_inputs = observation.encoding, observation.inputs
        priced = r[12:14] if self.costs else (None, None)
        started = r[14:16] if self.num_starts else (None, None)
        drawn = r[16] if self.probabilistic else None
        return StepResult(*r[:12], *priced, observation.count, observation.states, observation.task_ids,
                          observation.goal_pos, observation.goal_neg, observation.at_goal, observation.encoding,
                          final_obs, args[_REVISITED], observation.actions, observation.action_visited,
                          observation.inputs, final_inputs, *started, drawn)

    def _step_args(self, action: Tensor | tuple[Tensor, Tensor] | None, next_ids: Optional[Tensor], final: bool,
                   revisited: Optional[Tensor] = None) -> tuple:
        if revisited is None:
            revisited = torch.empty_like(self.at_goal)  # every step writes all of it
        schema, binding = None, None
        if self.actions == "label":
            if not isinstance(action, tuple) or len(action) != 2:
                raise ValueError("mymyr: label mode requires action=(schema, binding); the random policy is unavailable")
            schema, binding = action
            if not isinstance(schema, Tensor) or not isinstance(binding, Tensor):
                raise ValueError("mymyr: label actions require schema and binding tensors")
            schema, binding = schema.contiguous(), binding.contiguous()
            action = None
        elif isinstance(action, tuple):
            raise ValueError("mymyr: label actions require actions='label'")
        elif action is not None:
            action = as_tensor(action)
            if action.dtype.is_floating_point or action.dtype.is_complex or action.dtype == torch.bool:
                raise TypeError(f"mymyr: actions must be integer successor indices, not {action.dtype}")
            action = to_device("BatchedEnv.step", "actions", action.reshape(self.num_envs), self.device,
                               torch.int64).contiguous()
        return (
            self.handle, self.states, self._ids(), self.steps, self.episode_return, self.episode_cost,
            self.episode_over, self.draws, self.counts, self.views, self.count, self.at_goal, self.goal_pos,
            self.goal_neg, action, next_ids, self.first_env, final,
            [] if self._inputs is None else self._inputs.tensors(), schema, binding,
            self.visited, self.visited_count, self.visited_status, revisited, self._counters(), self._distribution(),
            self.start_ids, self.start_length,
        )  # fmt: skip

    def _step_into(
        self, out: StepResult, action: Tensor | tuple[Tensor, Tensor] | None, next_ids: Optional[Tensor],
        final: bool, encode: bool = True, encode_final: bool = True,
    ) -> tuple[Any, Any, Any, Any, list[Tensor]]:
        """step() writing its outputs into ``out``'s tensors (eager only; a rollout's slices of its stacked outputs);
        returns the step's ``obs``, ``final_obs``, ``actions`` and ``action_visited``, and the environment's tensors it
        wrote in place. ``encode=False`` encodes no next observation, ``encode_final=False`` no final one."""
        args = self._step_args(action, next_ids, final, out.revisited)
        encode_final = encode_final and final
        before = self._before_step(encode_final)
        mutated = _ops.step._mutated(args)
        written = tuple(out)[:_WRITTEN if self.costs else 12]
        if self.num_starts:
            written += (out.final_start_ids, out.final_start_length)
        if self.probabilistic:
            written += (out.drawn,)
        # As mymyr::step does for its mutated arguments: invalidate saved tensors before the step writes them in place
        # (the copies below bump their destinations themselves).
        torch.autograd.graph.increment_version(mutated + list(written))
        _ops.step_impl(*args, out=written)
        env_written = [x for x in mutated if x is not out.revisited]
        out.count.copy_(self.count)
        out.at_goal.copy_(self.at_goal)
        out.states.copy_(self.states)
        out.task_ids.copy_(self.task_ids)
        if self.goals:
            out.goal_pos.copy_(self.goal_pos)
            out.goal_neg.copy_(self.goal_neg)
        final_obs, _ = self._after_step(before, written, final, owned=False, returned=False)
        obs, actions = None, None
        if encode:
            obs, actions = self._observe(None if self._inputs is None else self._inputs.arrays(False))
        if encode_final and not self._autoreset:
            final_obs = obs
        return obs, final_obs, actions, self._action_visited(obs, actions), env_written

    def random_actions(self, max_actions: Optional[int] = None) -> Tensor:
        """The random policy's next choices without stepping ([N] int64 on ``device``): the successors ``step(None)``
        would take now (the counter-based RNG at the current draw counters), limited to the first ``max_actions``
        successors (None: no limit); 0 where there is none. ``step(random_actions())`` equals ``step(None)`` when no
        count exceeds max_actions. No host synchronization; the custom op ``mymyr::random_actions`` under
        torch.compile."""
        if self.actions == "label":
            raise ValueError("mymyr: label mode has no random policy")
        if max_actions is not None and int(max_actions) < 1:
            raise ValueError("mymyr: max_actions must be None or positive")
        args = (self.handle, self.draws, self.count, self.first_env, None if max_actions is None else int(max_actions))
        return _ops.random_actions(*args)

    def set_seed(self, seed: int) -> None:
        """New action and sampling RNG keys (``seed``); action draw and instance reset counters restart at 0. On a
        device, both in stream order on torch's current stream: steps enqueued before draw with the old key, steps and
        graph replays after with the new one."""
        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self.core.set_seed(int(seed), stream=stream)
        self.seed.fill_(rng._signed(int(seed)))
        self.draws.zero_()
        self.reset_counts.zero_()

    def set_instance_weights(self, weights: Any) -> None:
        """New weights [num_instances] for the instances that later resets and autoresets draw: finite, not negative,
        not all zero (float32 or float64; other real dtypes are converted to float64). Equal weights sample uniformly.
        With a bank of starts the weights are those of its entries, [num_starts].

        On a device in stream order on torch's current stream: steps enqueued before draw with the old weights, steps
        and graph replays after with the new ones. Nothing waits with weights on the device, also inside a captured
        graph (a policy of :meth:`capture` may call it). The running episodes, the seed and the reset counters stay.
        Invalid weights leave the distribution as it is: ValueError on the CPU, an error that :meth:`check_errors`
        reports on a device. ValueError for environments with ``sampler=None``; over one instance the weight is only
        checked."""
        if self._thresholds is None:
            raise ValueError("mymyr: set_instance_weights needs environments that sample their instances (a sampler)")
        weights = _device_weights("BatchedEnv.set_instance_weights", weights, self._thresholds.shape[0], self.device,
                                  starts=self.num_starts > 0)
        _ops.set_instance_weights(self.handle, weights, self._thresholds)

    def snapshot(self, out: Optional[EnvSnapshot] = None) -> EnvSnapshot:
        """Copies the state of every environment: rows, counters, goals, visited tables, the episodes' records, the
        input providers' buffers and the device's cache. ``out``, a snapshot of these environments, is overwritten and
        returned: nothing is allocated. Waits for nothing and may be captured into a CUDA graph.

        Not in it: the seed, the instance weights and the arrays of external inputs. After writing ``states`` call
        :meth:`refresh` first: the cache is copied as it is."""
        return _state.snapshot(self, out)

    def restore(self, snapshot: EnvSnapshot, *, index: Optional[Any] = None, mask: Optional[Tensor] = None,
                rng: bool = True) -> None:
        """Environment ``i`` continues from row ``index[i]`` of ``snapshot`` (integers [N]; None: row ``i``) where
        ``mask[i]`` (bool [N]; None: everywhere). In place, so captured graphs stay valid; waits for nothing with
        tensors on the device, and may be captured itself.

        The snapshot may be of other environments over the same tasks with the same options, in any number: with
        another number of rows than N, ``index`` is needed. Without ``index`` and ``mask`` every byte of the state is
        the snapshot's.

        An environment keeps its seed and its id, so two of them that continue from one row draw different random
        actions and instances. ``rng=False`` keeps the present draw counters too: repeated rollouts from one snapshot
        then differ from each other. After a :meth:`set_seed` the restored rows draw with the new seed.

        An index outside the snapshot raises ValueError on the CPU, and nothing changes; on a device that environment
        stays as it is and :meth:`check_errors` reports it. A snapshot of other tasks or options raises ValueError
        with the first difference."""
        _state.restore(self, snapshot, index, mask, rng)

    def state_dict(self) -> dict[str, Any]:
        """The state to save: new tensors on ``device`` by column name, without those that follow from the others
        (``count``, ``at_goal`` and the device's cache), with ``seed`` (int), ``instance_thresholds`` (int32
        [num_instances], None without sampling) and ``layout`` (a dict that says what the state fits). Plain types:
        ``torch.save`` and ``torch.load(weights_only=True)`` take it. Waits for nothing. The arrays of external inputs
        are the caller's to save."""
        return _state.state_dict(self)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Continues from the :meth:`state_dict` of as many environments over the same tasks, on this or another
        device (of a ``CpuEnvPool`` too): every environment's state in place, the seed and, where these environments
        sample, the instance weights; then what follows from them. ``first_env`` and the options of the constructor are
        no state: make the environments with those you want. A state of other tasks, or of options that change what a
        state holds, raises ValueError before anything changes. On a device, tensors in host memory are uploaded, which
        waits, and so does the general path."""
        _state.load_state_dict(self, state)

    def rollout(
        self,
        steps: int,
        policy: Optional[Callable[["BatchedEnv", Observation], Any]] = None,
        *,
        next_task_ids: Optional[Any] = None,
        final: bool = False,
        record_obs: bool = True,
        bootstrap: Optional[Callable[["BatchedEnv", Observation], Any]] = None,
        next_start_ids: Optional[Any] = None,
    ) -> Rollout:
        """``steps`` steps with a policy, their outputs stacked in a :class:`Rollout`: on the CPU and on every device
        path. Step k is ``step(policy(self, obs), next_task_ids=next_task_ids, final=final)`` with ``obs`` the
        :class:`Observation` of the current rows, encoded once by the step before (or before step 0). The rollout
        continues from the environments' current state, and :meth:`capture` with the same arguments replays the same
        rollout, byte for byte, as one CUDA graph (of a policy that computes the same bits every time: torch's scattered
        additions of floating-point numbers on CUDA do not).

        ``policy(env, obs)`` returns the actions, int64 [N] (None instead of a policy: the random policy), or in label
        mode the labels ``(schema int32 [N], binding int32 [N, L])``; or a pair of these and its **extras**, a dict of
        tensors [N, ...] such as log-probabilities and values, stacked in ``Rollout.extras``. The extras keep their
        keys, shapes and dtypes over the calls. ``bootstrap(env, obs)`` gets the observation after the last step; what
        it returns (a tensor, or a dict or tuple of tensors, e.g. that observation's values) is ``Rollout.bootstrap``.
        Both run under ``torch.no_grad()``: a rollout's tensors require no grad, and an update runs the policy again on
        the recorded observations.

        ``obs`` is owned by the rollout; without an observation encoder its ``encoding`` is None. ``final=True`` keeps
        the reached states before an autoreset. ``record_obs=False`` keeps no encoding in the rollout and frees each one
        after the policy used it: ``Rollout.observed()`` gives the rows to encode again. An observation that exceeds
        ``obs_capacities`` is an all-zero batch for the policy, and nothing raises: ``Rollout.obs_sizes`` has the sizes
        and overflow flags of every observation, recorded or not. ``next_task_ids`` [N] (the same in every step) or
        [K, N] overrides sampling for autoresetting environments as in :meth:`step`; with a bank of starts
        ``next_start_ids`` does."""
        return rollout(self, steps, policy, next_task_ids, final, record_obs, bootstrap, next_start_ids)

    def capture(
        self,
        steps: int,
        policy: Optional[Callable[["BatchedEnv", Observation], Any]] = None,
        *,
        next_task_ids: Optional[Tensor] = None,
        final: bool = False,
        record_obs: bool = True,
        bootstrap: Optional[Callable[["BatchedEnv", Observation], Any]] = None,
        pool: Any = None,
        next_start_ids: Optional[Tensor] = None,
    ) -> CapturedRollout:
        """:meth:`rollout` captured into one CUDA graph: a :class:`CapturedRollout`, whose ``replay()`` runs the steps
        and the policy with one launch and returns their stacked outputs. Needs ``capturable`` (a device environment on
        the fast path) and a capturable policy; building it leaves the environments as they are. The capture checks the
        calls of this thread only (torch's ``capture_error_mode="thread_local"``): other threads may use CUDA on their
        own streams meanwhile."""
        return CapturedRollout(self, steps, policy, next_task_ids=next_task_ids, final=final, record_obs=record_obs,
                               bootstrap=bootstrap, pool=pool, next_start_ids=next_start_ids)

    def set_launch(self, launch: str) -> None:
        """'widest' or 'per_bucket': how a device environment launches over a table's row-width buckets."""
        self.core.set_launch(launch)

    def check_errors(self) -> None:
        """Waits for the device work and raises if a fast-path step met states written without :meth:`refresh`, or
        met task ids outside the table (device ``task_ids`` / ``next_task_ids``; host values are checked when given;
        the general path's step and refresh raise such ids themselves), goal masks outside the instance's fluent slots,
        invalid weights (:meth:`set_instance_weights`) or an index outside a snapshot (:meth:`restore`). Raises
        OverflowError if a step of a numeric table met a successor value that is not an int32 (i32 storage). A no-op on
        the CPU.

        With a bank of starts also for start ids outside the bank and for entries that :meth:`set_starts` refused."""
        self.core.check_errors()

    def close(self) -> None:
        """Releases the op handles (the tensors stay); also done when the BatchedEnv is collected."""
        if getattr(self, "_inputs", None) is not None:
            self._inputs.close()
        _ops.unregister(self.handle)
        if getattr(self, "_observer", None) is not None:
            self._observer.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # interpreter shutdown, or a failed __init__
            pass

    def __repr__(self) -> str:
        return f"BatchedEnv(num_envs={self.num_envs}, device={self.device}, {self.core!r})"
