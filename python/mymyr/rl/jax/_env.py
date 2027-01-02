"""The functional JAX planning environment."""

import operator
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from mymyr._core import _rl, _rl_jax
from mymyr._waits import as_numpy, host_wait, read_scope
from mymyr.rl._actions import ActionRows
from mymyr.rl._labels import (NARROW_BINDING, NEEDS_LABEL_MODE, NEEDS_LABELS, NO_RANDOM_POLICY, is_label_pair)
from mymyr.rl._ops import host_array
from mymyr.rl._paths import PathStep
from mymyr.rl._sampling import (InstanceSampler, _env_range, _host_weights, _instance_sampler, _num_instances,
                                _real_jax, _sample)
from mymyr.rl._starts import Starts

from . import _ffi, _state
from ._expand import FlatExpansion, PaddedExpansion, _arrays_in, _device_of, expand, expand_flat
from ._paths import step_path
from ._rollout import Rollout, rollout
from ._starts import StartBank, bank_shapes, checked_bank, flag_field, integer_field, length_field, word_field
from ._varying import in_trace, renews_empty_arrays, renews_empty_results, varying

__all__ = ["Env", "EnvState", "Observation", "SuiteObservation", "key_seed"]

# the fields of EnvState that a step updates in place, in the order of its FFI call
_STEPPED = ("states", "task_ids", "steps", "draws", "count", "counts", "views", "goal_pos", "goal_neg", "at_goal",
            "visited", "visited_count", "visited_status", "reset_counts", "episode_return", "episode_cost",
            "episode_over", "start_ids", "start_length")
# those a reset updates in place
_RESET = ("states", "task_ids", "steps", "count", "counts", "views", "goal_pos", "goal_neg", "at_goal", "visited",
          "visited_count", "visited_status", "start_ids", "start_length")


class EnvState(NamedTuple):
    """The state of N environments (a pytree of arrays; row arrays lead with the environment dimension).

    Fields:
        states: the state words as uint32 halves (a u64 row of ``row_words`` words is ``2 * row_words`` uint32, low
            word first).
        task_ids: each environment's instance (int32; 0 over a table of one).
        steps: the steps of the current episode.
        episode_return: the sum of its rewards (float32).
        episode_cost: the sum of its steps' costs (float32; [N, 0] in environments without costs).
        episode_over: whether it has ended and the row was not reset (bool; steps with autoreset leave it False).
        draws: the counter-based RNG's draw counters (uint32 [N, 2]: low, high).
        env_ids: each environment's RNG stream.
        count: the successors of the current state.
        counts, views: the device fast path's cache of the current state (uint32 [N, C] and [N, 2V]; [N, 0] on the
            CPU and on the general path): opaque, kept current by reset, step and refresh.
        goal_pos, goal_neg: the per-env goal masks (uint32 [N, 2 words] with goals=True, else [N, 0]).
        reset_counts, sampling_seeds: the instance sampler's per-environment counters ([N] uint32) and keys
            ([N, 2] uint32).
        at_goal: whether the current state is a goal ([N] bool; by the goal masks with goals=True, else the
            instance's goal). Reset, step and refresh keep it, and a step leaves those environments where they are
            (absorbing).
        visited: uint32 [N, 2H], low/high halves of the per-episode hash table ([N, 0] when disabled).
        visited_count: int32 [N], stored hashes per row; H denotes overflow.
        visited_status: int32 [N], sticky bit 0 once a row's table overflowed ([N, 0] when disabled).
        inputs: the state of the input providers attached with ``obs_inputs`` (an ``InputState``: the current
            states' staged words and step counters, the previous observations' words, the recorders' rings, heads,
            counts and clocks; ``()`` without providers).
        start_ids, start_length: in environments with a bank of starts the entry that each environment's episode began
            from and that entry's length, copied at the reset (int32 [N]); ``()`` without a bank.

    Every array leads with the environment rows, so a state can be split and joined by rows (``x[idx]``,
    ``jnp.concatenate``).

    Writing ``states`` or the goal masks needs :meth:`Env.refresh`. Who starts an episode by writing states also zeroes
    the rows of ``steps``, ``episode_return``, ``episode_cost`` and ``episode_over``."""

    states: Any
    task_ids: Any
    steps: Any
    episode_return: Any
    episode_cost: Any
    episode_over: Any
    draws: Any
    env_ids: Any
    count: Any
    counts: Any
    views: Any
    goal_pos: Any
    goal_neg: Any
    reset_counts: Any
    sampling_seeds: Any
    at_goal: Any
    visited: Any
    visited_count: Any
    visited_status: Any
    inputs: Any = ()
    start_ids: Any = ()
    start_length: Any = ()


class Observation(NamedTuple):
    """What a policy sees: the state words (uint32 [N, 2 row_words]), the successor count [N] (the action mask of
    successor slots is ``arange(K) < count``), the instance [N], the per-env goal masks ([N, 2 words], or [N, 0]
    without goals=True) and whether the state is a goal already (bool [N]: a reset into a solved state, or a goal mask
    that holds; the next step absorbs it). With an ``observation`` encoder, ``encoding`` is the encoding of the rows (a
    ``mymyr.encoding.jax.JaxFlatBatch``); None without one. With ``obs_actions``, ``actions`` holds the expansion rows
    of the encoding's action entities (:class:`ActionRows`) and, with visited tables and an encoder that lists targets,
    ``action_visited`` says for each target whether its successor was visited in the environment's episode (bool
    [targets], aligned with ``encoding.target_entity``; False for a target that is not an action); None otherwise, and
    a tuple by domain over a suite of several domains. ``inputs`` holds the arrays of the input providers
    (``obs_inputs``) the rows are encoded with, ``{input name: arrays}`` (None without providers)."""

    states: Any
    count: Any
    task_ids: Any
    goal_pos: Any
    goal_neg: Any
    at_goal: Any
    encoding: Any = None
    actions: Any = None
    action_visited: Any = None
    inputs: Any = None


class SuiteObservation(NamedTuple):
    """The encoding of the N rows of environments over a TaskSuite of several domains: one batch per domain, since
    each domain has a relation catalog of its own (a pytree).

    - ``batches[d]``: the ``JaxFlatBatch`` of domain ``d``'s rows, in row order (graph k is the k-th row of domain d);
      its ``task_ids`` are the domain's instance numbers (``suite.local_ids``). With capacities every batch has an entry
      for each of the N rows in its per-graph arrays, zero past the domain's rows, whose number is its
      ``device_graphs``; an exact batch has the domain's rows only.
    - ``domain``: int32 [N], the domain of each row.
    - ``index``: int32 [N], the graph of each row in its domain's batch: row i is graph ``index[i]`` of
      ``batches[domain[i]]``.
    """

    batches: tuple
    domain: Any
    index: Any

    @property
    def nbytes_by_array(self) -> dict[str, int]:
        """Payload bytes of domain batches and row mappings, including capacity and device counters; never waits.
        Names are ``batches.<domain>.<array>``, ``domain`` and ``index``. Aliases are counted by name."""
        out = {f"batches.{d}.{name}": size for d, batch in enumerate(self.batches)
               for name, size in batch.nbytes_by_array.items()}
        out.update(domain=int(self.domain.nbytes), index=int(self.index.nbytes))
        return out

    @property
    def nbytes(self) -> int:
        """The sum of ``nbytes_by_array``; excludes allocator overhead, inputs, schema and scratch."""
        return sum(self.nbytes_by_array.values())


def key_seed(key: Any) -> Any:
    """The Philox seed of a JAX key as uint32 [..., 2] (low, high): the key's first two data words (high, low), so
    ``jax.random.key(s)`` and ``jax.random.PRNGKey(s)`` give seed s (as ``rl::HostEnv``'s EnvConfig::seed). An int is
    taken as the seed itself."""
    if isinstance(key, (int, np.integer)):
        s = int(key) & 0xFFFFFFFFFFFFFFFF
        return jnp.asarray([s & 0xFFFFFFFF, s >> 32], dtype=jnp.uint32)
    key = jnp.asarray(key) if not isinstance(key, jax.Array) else key
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        data = jax.random.key_data(key)
    elif key.ndim == 0 and jnp.issubdtype(key.dtype, jnp.integer):
        # an integer seed (a traced int under jit): the seed itself
        lo = key.astype(jnp.uint32)
        # the high word of a narrow seed is its sign, as in the 64 bits of a negative int
        hi = (key >> 32).astype(jnp.uint32) if key.dtype.itemsize == 8 else jnp.where(key < 0, jnp.uint32(0xFFFFFFFF),
                                                                                     jnp.uint32(0))
        return jnp.stack([lo, hi])
    else:
        data = key  # raw key data (uint32 [..., 2])
    if data.ndim == 0 or data.shape[-1] < 2:
        raise TypeError("mymyr: key must be a JAX key, raw key data [..., 2] or an integer seed")
    data = data.astype(jnp.uint32)
    return jnp.stack([data[..., 1], data[..., 0]], axis=-1)


def _jax_device(device: Any) -> jax.Device:
    """The device that ``device`` names (see :class:`Env`): an index counts the devices of this process, which with
    ``jax.distributed`` are not the first ones."""
    if device is None:
        return _device_of(None)
    if isinstance(device, jax.Device):
        return device
    if isinstance(device, int):
        return jax.local_devices(backend="gpu")[device]
    if isinstance(device, str):
        kind, _, index = device.partition(":")
        kind = {"cuda": "gpu"}.get(kind, kind)
        return jax.local_devices(backend=kind)[int(index) if index else 0]
    raise TypeError(f"mymyr: device must be None, a jax.Device, 'cpu', 'cuda[:i]' or a CUDA index, not {device!r}")


def _env_ids(num_envs: Any, first_env: Any) -> tuple[int, Any]:
    """``num_envs`` as an int and the env ids ``first_env + i`` (uint32 [num_envs]), checked where ``first_env`` is not
    a JAX array."""
    if not isinstance(first_env, jax.Array):
        n, first = _env_range(num_envs, first_env)
        return n, jnp.arange(first, first + n, dtype=jnp.uint32)
    if first_env.ndim or not jnp.issubdtype(first_env.dtype, jnp.integer):
        raise TypeError(f"mymyr: first_env must be an int or an integer scalar, not {first_env.dtype} "
                        f"{list(first_env.shape)}")
    n, _ = _env_range(num_envs, 0)
    return n, first_env.astype(jnp.uint32) + jnp.arange(n, dtype=jnp.uint32)


def _actions(action: Any, name: Optional[str] = None) -> Any:
    """Successor indices, or the array ``name`` of labels, as int32: integers only (TypeError otherwise), and those
    outside [0, 2^31) become -1, which the step flags invalid like any other index outside [0, count) and any label that
    names no schema or object."""
    if not isinstance(action, jax.Array):  # traced actions are jax.Arrays too
        action = np.asarray(action)
    if not jnp.issubdtype(action.dtype, jnp.integer) and (name is None or action.size):
        what = "actions must be integer successor indices" if name is None else f"'{name}' must hold integers"
        raise TypeError(f"mymyr: {what}, not {action.dtype}")
    if action.dtype == jnp.int32:
        return jnp.asarray(action)
    if isinstance(action, np.ndarray):
        outside = (action < 0) | (action > np.iinfo(np.int32).max)
        return jnp.asarray(np.where(outside, -1, action.astype(np.int64)).astype(np.int32))
    if action.dtype.itemsize < 4:
        action = action.astype(jnp.int32)  # (compared in a narrower dtype, the int32 maximum would wrap)
    outside = (action < 0) | (action > jnp.iinfo(jnp.int32).max)
    return jnp.where(outside, jnp.int32(-1), action.astype(jnp.int32))


def _labels(action: Any, n: tuple, label_width: int) -> tuple[Any, Any]:
    """The label (schema, binding) of a step of environments of batch shape ``n``, checked, as int32 [N] and [N, L]."""
    if not isinstance(action, tuple) or len(action) != 2:
        raise ValueError(NEEDS_LABELS)
    schema, binding = _actions(action[0], "schema"), _actions(action[1], "binding")
    if schema.shape != n:
        raise ValueError(f"mymyr: 'schema' must have shape {list(n)}, not {list(schema.shape)}")
    if binding.ndim != len(n) + 1 or binding.shape[:-1] != n:
        raise ValueError(f"mymyr: 'binding' must have shape [{', '.join(map(str, n))}, L], not {list(binding.shape)}")
    if binding.shape[-1] < label_width:
        raise ValueError(NARROW_BINDING)
    return schema, binding


class Env:
    """N planning environments over a TaskSuite or a TaskTable (or a Task: its table of one) as pure JAX functions
    (gymnax / Jumanji style)::

        env = mymyr.rl.jax.Env(table, max_steps=200, goal_reward=1.0)
        state, obs = env.reset(key, task_ids)                                             # int32 [N] instances
        state, obs, reward, terminated, truncated, info = env.step(key, state)            # the random policy
        state, obs, reward, terminated, truncated, info = env.step(key, state, action)    # int32 [N] successor slots
        state, obs, *_ = env.step(key, state, action, next_task_ids=ids)                  # curriculum at autoreset
        table = env.instance_thresholds(weights)                                          # or by instance weights
        state, obs, *_ = env.step(key, state, action, instance_thresholds=table)

    ``reset`` / ``step`` / ``rollout`` / ``restore`` / ``refresh`` / ``reset_where`` / ``expand`` are pure functions of
    their arguments (the environment's native side is configuration only), so they run under ``jax.jit``, ``jax.vmap``
    and ``lax.scan``. They are XLA FFI calls (mymyr._core._rl_jax): on a CUDA device the step runs ``cuda::DeviceEnv``
    on XLA's stream (the fast path: no host synchronization), on the CPU ``rl::HostEnv``; both give the same results bit
    for bit.

    ``actions="label"`` takes labels instead of successor indices, ``step(key, state, (schema, binding))`` with int32
    arrays [N] and [N, L], L at least ``label_width``, as a torch BatchedEnv and a CpuEnvPool with ``actions="label"``:
    the label is checked and applied without an expansion, ``count`` is 0/1 (whether an applicable action exists), an
    inapplicable label does not move and sets ``info["invalid"]``, and there is no random policy. On a CUDA device this
    needs a table that the fast path runs (:func:`mymyr.rl.torch.fast_unsupported` with ``actions="label"`` says why
    not). :func:`applicable_schemas`, :func:`applicable_objects` and :func:`is_applicable` of :mod:`mymyr.rl.jax` give a
    policy the masks to choose labels with, under ``jit`` too.

    A step follows the host environments' (CpuEnvPool's) semantics: the action indexes the current state's successors in
    canonical order (outside [0, count): no move, ``info["invalid"]``), the reward is step_reward (+ goal_reward
    at a goal, + dead_end_reward at a dead end), terminated = goal or dead end (``dead_end_terminal``), truncated = not
    terminated and the episode reached max_steps (one limit, or one per instance: a sequence or an array of ints; None:
    never). With ``autoreset`` (SAME_STEP) a finished environment restarts within the step from the initial state of
    ``next_task_ids[i]`` where given, else of its next sampled instance, else (with ``sampler=None``) of its own
    instance, and ``info["final_states"]`` holds the state it reached (for bootstrapping truncated episodes);
    ``autoreset=False`` leaves resets to :meth:`reset_where`. ``costs=True`` gives every step a cost, that of its action
    under the instance's objective (``info["cost"]``; the reward does not include it), as in a torch BatchedEnv.
    ``sampler`` (``"auto"`` and ``"uniform"``: uniform, an ``rl.InstanceSampler``: weighted, None: no sampling) draws
    the instances of resets without task ids and of autoresets: the draw of the state's ``sampling_seeds``, ``env_ids``
    and ``reset_counts`` (``InstanceSampler.sample``, the draws of a torch BatchedEnv and a CpuEnvPool with that seed),
    inside the native step; every reset and autoreset advances the environment's counter. Weights that change while the environments run
    are an argument, since the environment holds no state: :meth:`instance_thresholds` makes their table and reset,
    reset_where and step draw from it (``instance_thresholds=``) instead of from ``sampler``.
    With ``goals=True`` each environment carries goal masks (the goal test is then the mask test; reset sets its
    instance's goal unless goals are given).

    ``starts=B`` (with ``goals=True``) gives the environments a bank of B starts, each a state with its instance and
    goal, as a torch BatchedEnv's. The bank is a value of the caller's, a pytree of arrays (:class:`StartBank`) that
    :meth:`make_starts` makes and that :meth:`reset`, :meth:`reset_where`, :meth:`step`, :meth:`step_path` and
    :meth:`rollout` take as ``starts=``; the environment holds none, so banks change inside ``jit`` and ``scan``
    without a new trace::

        env = mymyr.rl.jax.Env(table, goals=True, starts=8192, max_steps=64)
        bank = env.make_starts(starts)                          # a mymyr.rl.Starts with 8192 rows
        state, obs = env.reset(key, 4096, starts=bank)
        state, obs, *_ = env.step(key, state, starts=bank)

    ``env.make_starts()`` is the bank of the instances' own problems (entry k: instance ``k % num_instances``). Resets
    and autoresets draw entries of the bank, not instances: ``sampler`` and ``instance_thresholds`` are over the B
    entries, ``reset(start_ids=)`` and ``step(next_start_ids=)`` name them (``task_ids=`` and ``next_task_ids=`` are
    refused; an int N of ``reset`` is still the number of environments). The state has ``start_ids`` and
    ``start_length``, and ``info`` of a step ``final_start_ids`` and ``final_start_length``, those of the episode of
    the step.

    Randomness: ``action=None`` is the random policy, a uniform successor from Philox-4x32-10 of (seed, env id, draw
    counter) with seed = :func:`key_seed` (key): an environment's trajectory depends on the key, its
    ``env_ids`` entry and its draw counter only, not on the batch, the device or ``vmap``. Passing the same key to every
    step reproduces ``rl::HostEnv`` / ``cuda::DeviceEnv`` with that seed; per-step keys are fine too.

    Probabilistic tasks (``env.probabilistic``): actions are the task's, and every move draws the outcome of
    its action from the same (seed, env id, draw counter), so the key of a step matters with actions given too;
    ``info["drawn"]`` and ``Rollout.drawn`` report the outcome (-1: no move). A state stepped twice under one key draws
    the same outcome. With ``obs_actions`` the action rows hold labels only (``succ_hash``, ``noop`` and
    ``action_visited`` are None), and ``obs_drop_noops`` is refused.

    ``device``: None (JAX's default device: that of ``jax.default_device``, else the first device of this process), a
    ``jax.Device``, ``"cpu"``, ``"cuda[:i]"`` or a CUDA index, which count the devices of this process; the arrays of a
    jitted rollout must live there, and in ``jax.shard_map`` over several GPUs the environment is used on all of them.
    ``path`` chooses the device path ('auto': the fast path where the table allows it; 'general': the device expansion,
    which synchronizes on the successor count every step). ``labels=False`` skips the binding labels, and
    ``final=False`` of a step its final states.

    ``track_visited=H`` enables per-episode visited hashes (H a power of two in [2, 2^20]); True chooses
    the next power of two at least 2 * (max_steps + 1), requiring bounded max_steps. The state carries ``visited``,
    ``visited_count`` and sticky ``visited_status``; ``info["revisited"]`` tests the reached state before insertion
    and autoreset. Reset clears histories and inserts initial states; refresh preserves them. Overflow sets status
    bit 0 and saturates a row's count to H; subsequent lookups can miss visits. Equal 64-bit hashes share an entry,
    including zero and the reserved key 0x9E3779B97F4A7C15. On a CUDA device the tables are kept by the device
    kernels and hold the same words as the CPU's. Status is per row, so vmap batches tracked calls like untracked ones. Successor hashes for
    :func:`mymyr.rl.jax.visited_mask` come from ``expand_flat(..., hashes=True).succ_hash`` (or ``expand``).

    Encoded observations: ``observation`` is a ``mymyr.encoding.FlatRelationEncoder`` of the environments' table (over
    a suite of several domains: one encoder per domain, in the suite's order; an observation is then a
    :class:`SuiteObservation`, one batch per domain and each row's index in its batch). Every
    observation (of reset, reset_where and step) then carries the encoding of its rows (``Observation.encoding``,
    through ``mymyr.encoding.jax.encode``: the device encoder on CUDA, the host encoder on the CPU, with equal arrays),
    and a step with ``final=True`` the encoding of the reached states before the autoreset, with the instances
    and goal masks they were reached in (``info["final_obs"]``; the observation's encoding without autoreset). The goal
    relations hold the per-env goal masks with ``goals=True``. ``obs_capacities`` (``dict(entities=, args=)``, plus
    ``targets=`` if it has targets, ``static_instances=, static_args=`` with shared statics and ``graphs=``, by default
    the number of environments) gives the arrays static shapes, which ``jax.jit`` and ``lax.scan`` need; the true sizes
    are in ``encoding.device_sizes`` (with shared statics also ``encoding.device_static_sizes``), and a batch that does
    not fit is all zero with its overflow flag set; over a suite one dict serves every domain, or a sequence gives one
    per domain. Without capacities the encodings are exact (eager calls only). An encoder whose batches JAX does not
    hold raises ValueError when the environment is made: one with the Simple graph of numeric relations, with
    ``index_dtype='int64'`` or ``numeric_dtype='float64'`` unless ``jax_enable_x64`` is on, or, where mymyr has the CUDA
    backend and whatever the environments' device, one that reads derived atoms whose axioms the device cannot
    evaluate: the environments pass no derived words.

    ``obs_actions=True`` adds the action relations of the observed states, for an encoder with ``include_actions``, and
    their expansion comes along as ``Observation.actions`` (:class:`ActionRows`: labels, successor hashes and no-op
    flags, without a second expansion): exactly the actions ``step`` takes, also with ``witness_pruning``
    (``canonical_order=False``, whose indices are in another order, is refused). Where JAX has a CUDA device, an encoder
    with the Simple graph is refused with ``obs_actions=True``, whatever the environments' device: the device encodes
    actions into the relation arrays alone.
    ``mymyr.encoding.action_of_target(obs.encoding, slots)`` gives the action of a target that a policy chose. With
    ``track_visited`` and an encoder that lists targets, ``Observation.action_visited`` marks the targets whose
    successor is in the environment's visited table, the table after the step and its autoreset.
    ``obs_drop_noops=True`` leaves out the actions whose successor equals the state (unless every successor of the state
    is one): their action entities are absent, the others keep their successor index as ``entity_ref``. With capacities
    the kept action rows are bounded by the most actions of the batch (``entities`` action entities, or for actions
    without nodes as many as ``args`` has arguments for) times the largest number of schemas that share an action
    relation, and ``obs_capacities['successors']`` the successors before the drop (default: the same rows; with
    ``obs_drop_noops`` set it to the most successors the observed states have); more of either is an overflow, reported
    by the batch's flags and ``Observation.actions.status``. On a CUDA device such an observation waits for nothing,
    except over a table for which :func:`mymyr.rl.jax.expand_unsupported` gives a reason. ``info["final_obs"]`` holds
    the actions of the reached states as well.
    """

    def __init__(
        self,
        table: Any,
        *,
        device: Any = None,
        goals: bool = False,
        sampler: Any = "auto",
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
        labels: bool = True,
        ctx: Any = None,
        observation: Any = None,
        obs_capacities: Optional[dict] = None,
        obs_actions: bool = False,
        obs_drop_noops: bool = False,
        track_visited: bool | int = False,
        obs_inputs: Any = None,
        costs: bool = False,
        actions: str = "index",
        starts: Optional[int] = None,
    ) -> None:
        if starts is not None:
            starts = operator.index(starts)
            if not 1 <= starts <= 0x7FFFFFFF:
                raise ValueError("mymyr: starts must be the number of entries of the bank, in [1, 2**31 - 1]")
            if not goals:
                raise ValueError("mymyr: Env: a bank of starts needs per-env goals (goals=True): every start has its "
                                 "own goal")
        self._sampler = _instance_sampler(sampler, starts or _num_instances(table), starts=starts is not None)
        self.device: jax.Device = _jax_device(device)
        on_gpu = self.device.platform in ("gpu", "cuda")
        index = getattr(self.device, "local_hardware_id", None)
        if index is None:
            index = self.device.id
        self.native = _rl_jax.Env(
            table,
            device=index if on_gpu else None,
            ctx=ctx,
            max_steps=max_steps,
            step_reward=step_reward,
            goal_reward=goal_reward,
            dead_end=dead_end,
            dead_end_reward=dead_end_reward,
            dead_end_terminal=dead_end_terminal,
            autoreset=autoreset,
            canonical_order=canonical_order,
            witness_pruning=witness_pruning,
            path=path,
            track_visited=track_visited,
            sampler=self._sampler,
            costs=costs,
            actions=actions,
            starts=starts,
        )
        _ffi.register()
        self.actions = actions
        self.table = table
        self.visited_capacity: int = self.native.visited_capacity
        self.handle: int = self.native.handle
        self.num_instances: int = self.native.num_instances
        self.num_starts: int = self.native.num_starts  # the entries of the bank of starts, 0 without one
        self.autoreset = bool(autoreset)
        self.costs: bool = self.native.costs
        #: whether the tasks are probabilistic: every step draws the outcome of its action (``info["drawn"]``)
        self.probabilistic: bool = self.native.probabilistic
        self.words: int = self.native.words
        self.row_words: int = self.native.row_words
        self.label_width: int = self.native.label_width
        self.derived_words: int = self.native.derived_words
        self.cache_schemas: int = self.native.cache_schemas
        self.cache_view_words: int = self.native.cache_view_words
        self.initial_counts: list[int] = list(self.native.initial_counts)
        self.goals = bool(goals)
        self.labels = labels
        rw2 = 2 * self.row_words
        self._initial_states = np.asarray(self.native.initial_states(), dtype=np.uint32).reshape(self.num_instances, rw2)
        self.obs_actions = bool(obs_actions)
        self.obs_drop_noops = bool(obs_drop_noops)
        (self.observation_encoders, self._tables, self.obs_capacities, self._obs_successors,
         self._obs_goals) = _observation(table, observation, obs_capacities, self.obs_actions, self.obs_drop_noops,
                                         bool(canonical_order) or actions == "label", self.goals)
        if self.observation_encoders is not None and len(self.observation_encoders) > 1:
            self._domain_of = np.asarray(table.domain_of, np.int32)
            self._local_ids = np.asarray(table.local_ids, np.int32)
        from mymyr.rl._inputs import attach, domain_inputs, needs_labels

        from ._inputs import JaxInputs, external_keys

        attachments = attach(obs_inputs, self.observation_encoders, device=str(self.device), words_dtype="uint32")
        self._inputs = JaxInputs(attachments, self.words, self.label_width, self.row_words) if attachments else None
        # the attached inputs that each domain's encoder reads (its rows are encoded with these)
        self._domain_inputs = (domain_inputs(attachments, self.observation_encoders)
                               if self.observation_encoders is not None else ())
        # the definitions and inputs that a call's external arrays name
        self._external_keys = external_keys(obs_inputs, self.observation_encoders)
        # a recorder of actions needs the step's bindings
        self._labels = labels or needs_labels(attachments)
        with self._dev():
            self._no_bank = _ffi.no_bank(self.row_words, self.words)
        self._initial_bank = self._own_problems() if self.num_starts else None

    @property
    def sampler(self) -> Optional[InstanceSampler]:
        """The distribution of the instances that resets and autoresets draw where they are given no table
        (``instance_thresholds=``); None: no sampling."""
        return self._sampler

    @property
    def input_attachments(self) -> tuple:
        """The input providers attached with ``obs_inputs`` (``mymyr.rl.Attachment`` records, by input name)."""
        return () if self._inputs is None else self._inputs.attachments

    @property
    def input_bytes_per_env(self) -> int:
        """The bytes the attached input providers keep per environment (``mymyr.rl.bytes_per_env``; 0 without)."""
        return 0 if self._inputs is None else self._inputs.nbytes_per_env

    def __repr__(self) -> str:
        return f"mymyr.rl.jax.Env({self.native!r}, device={self.device})"

    @property
    def fast(self) -> bool:
        """Whether a device environment takes the fast path (the per-environment cache)."""
        return self.native.fast

    @property
    def initial_states(self) -> np.ndarray:
        """The instances' initial states as uint32 [I, 2 row_words]."""
        return self._initial_states

    def _dev(self):
        return jax.default_device(self.device)

    def _reading(self, call: str, *given: Any) -> read_scope:
        """The scope of ``call``, which waits for the arrays on a GPU that an environment on the CPU is given
        (pytrees)."""
        arrays = _arrays_in(given) if self.device.platform == "cpu" else ()
        return read_scope(call, "an environment on the CPU reads arrays of a GPU", *arrays)

    def _reads(self, call: str, *given: Any) -> None:
        """Announces the wait of :meth:`_reading`, for a call that makes no other of mymyr's over these arrays."""
        with self._reading(call, *given):
            pass

    def _goal_cols(self) -> int:
        return 2 * self.words if self.goals else 0

    def _ids(self, task_ids: Any, n: Optional[int] = None) -> Any:
        if task_ids is None:
            if self.num_instances > 1 and n != 0:
                raise ValueError(
                    f"mymyr: a batch over a table of {self.num_instances} instances needs task ids"
                )
            return jnp.zeros((n,), jnp.int32)
        return self._checked(task_ids, "task_ids")

    def _checked(self, ids: Any, name: str, mask: Any = None, starts: bool = False) -> Any:
        """``ids`` as int32. Host values (ints, sequences, NumPy arrays) are checked here: ValueError for an id outside
        the table's (suite's) instances in a row the call uses (``mask``: the masked rows, when it is concrete). JAX
        arrays are checked by the native environment: on the CPU in the call, on a device by :meth:`check_errors` and
        the general path's next step or refresh (which synchronize). ``starts``: the ids name entries of the bank of
        starts instead."""
        choices = self.num_starts if starts else self.num_instances
        if not isinstance(ids, jax.Array):
            ids = host_array(ids, name, np.int64)
            flat = ids.reshape(-1)
            bad = (flat < 0) | (flat >= choices)
            if isinstance(mask, jax.core.Tracer):
                bad[:] = False  # a traced mask: the native environment checks the rows it uses
            elif mask is not None and bad.any():
                host_wait("Env.reset_where", "the mask, to find the rows of invalid task_ids", mask)
                bad &= np.broadcast_to(np.asarray(mask, np.bool_).reshape(-1), bad.shape)
            if bad.any():
                r = int(np.flatnonzero(bad)[0])
                multi = isinstance(self.table, _rl.TaskSuite) and self.table.num_domains > 1
                what, of = ("start id", f"bank's {choices} entries") if starts else (
                    "task id", f"{'suite' if multi else 'table'}'s {choices} instances")
                raise ValueError(f"mymyr: {name}: {what} {int(flat[r])} of row {r} is outside the {of}")
        return jnp.asarray(ids).astype(jnp.int32)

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

    # ---------------------------------------------------------------------------------------------- the bank of starts

    @renews_empty_arrays
    def make_starts(self, starts: Optional[Starts] = None, previous: Optional[StartBank] = None,
                    mask: Optional[Any] = None) -> StartBank:
        """A bank of starts (``starts=``): ``previous`` with entry k taken from row k of ``starts`` (a
        :class:`mymyr.rl.Starts` with ``num_starts`` rows) where ``starts.valid[k]`` and ``mask[k]`` (bool [B]; None:
        all), and what follows from its state computed. ``previous`` None: the bank of the instances' own problems
        (entry k: instance ``k % num_instances``); ``starts`` None: ``previous`` as it is. The result is a new value:
        ``previous`` stays, and environments whose episodes began from it keep their states, goals and
        ``start_length``.

        ``starts`` holds JAX arrays, states and goals as uint32 halves, or host arrays (those of ``rl.RandomWalks``, for
        example, with their 64-bit words). ``task_ids`` and ``length`` may be of any integer type; a JAX ``length``
        that int32 cannot hold is refused. Under ``jit`` and in a ``scan`` the call waits for nothing on the device
        fast path. An entry with a task id outside the table, or a state or goal with slots its instance does not have,
        is refused: an error of the call on the CPU; a device leaves that entry as it was and :meth:`check_errors`
        reports it."""
        call = "Env.make_starts"
        if not self.num_starts:
            raise ValueError("mymyr: make_starts needs an environment with a bank of starts (Env(starts=B))")
        previous = self._initial_bank if previous is None else checked_bank(call, "previous", previous,
                                                                            self._initial_bank)
        if starts is None:
            if mask is not None:
                raise ValueError(f"mymyr: {call}: mask= selects rows of starts, and none are given")
            return previous
        if not isinstance(starts, Starts):
            raise TypeError(f"mymyr: {call} takes a mymyr.rl.Starts, not {type(starts).__name__}")
        with self._reading(call, starts, previous, mask), self._dev():
            fields = self._start_fields(call, starts, mask)
            return StartBank(*_ffi.env_make_starts(self.handle, tuple(previous), fields))

    def _start_fields(self, call: str, starts: Starts, mask: Any) -> tuple:
        """The arrays of a ``Starts`` and ``mask`` as the native call takes them, checked, on this device."""
        B, rw, w = self.num_starts, self.row_words, self.words
        ids = integer_field(call, "task_ids", starts.task_ids, B)
        fields = (
            word_field(call, "states", starts.states, B, rw),
            _actions(ids, "task_ids"),  # (an id that int32 cannot hold stays one that names nothing)
            word_field(call, "goal_pos", starts.goal_pos, B, w),
            word_field(call, "goal_neg", starts.goal_neg, B, w),
            length_field(call, starts.length, B),
            flag_field(call, "valid", starts.valid, B),
            flag_field(call, "mask", mask, B),
        )
        return tuple(self._placed(x) for x in fields)

    def _own_problems(self) -> StartBank:
        """The bank of the instances' own problems, which every bank begins as."""
        B = self.num_starts
        states, ids, pos, neg = self.native.initial_starts()

        def words(x: list, columns: int) -> np.ndarray:
            return as_numpy(x, np.uint32).reshape(B, columns)  # (x: a list of the handle's, on the host)

        starts = Starts(words(states, 2 * self.row_words), as_numpy(ids, np.uint32).astype(np.int32),
                        words(pos, 2 * self.words), words(neg, 2 * self.words))
        with self._dev():
            shapes = bank_shapes(B, self.row_words, self.words, self.native.bank_cache_words,
                                 self.native.bank_view_words)
            empty = tuple(self._placed(jnp.zeros(shape, dtype)) for shape, dtype in shapes)
            fields = self._start_fields("Env.make_starts", starts, None)
            return StartBank(*_ffi.env_make_starts(self.handle, empty, fields))

    def _bank(self, call: str, starts: Any, needed: bool = True) -> Optional[StartBank]:
        """The argument ``starts`` of ``call``: the bank, which environments with one need (``needed``: this call draws
        or names entries) and others refuse."""
        if not self.num_starts:
            if starts is not None:
                raise ValueError(f"mymyr: {call}: starts= is for environments with a bank of starts (Env(starts=B))")
            return None
        if starts is None:
            if needed:
                raise ValueError(f"mymyr: {call}: environments with a bank of starts need starts=, the bank "
                                 "(Env.make_starts)")
            return None
        return checked_bank(call, "starts", starts, self._initial_bank)

    def _operands(self, bank: Optional[StartBank]) -> tuple:
        return self._no_bank if bank is None else tuple(bank)

    def _arrays(self, state: EnvState, names: tuple) -> tuple:
        """The arrays of ``state`` that a native call updates, with empty ones for the columns of a bank it has not."""
        if self.num_starts:
            return tuple(getattr(state, name) for name in names)
        empty = jnp.zeros((*state.states.shape[:-1], 0), jnp.int32)
        return tuple(empty if name.startswith("start_") else getattr(state, name) for name in names)

    def _updated(self, state: EnvState, names: tuple, arrays: tuple) -> EnvState:
        """``state`` with the results of a native call."""
        return state._replace(**{name: x for name, x in zip(names, arrays)
                                 if self.num_starts or not name.startswith("start_")})

    def _reset_rows(self, state: EnvState, mask: Any, bank: Optional[StartBank], keep_goals: bool) -> EnvState:
        """``state`` with the rows ``mask`` reset by the native environment: into their ``task_ids``, or with ``bank``
        into its entries ``start_ids``."""
        arrays = _ffi.env_reset(self.handle, self._arrays(state, _RESET), mask, self._operands(bank), keep_goals)
        return self._updated(state, _RESET, arrays)

    @renews_empty_arrays
    def observation(self, state: EnvState, *, inputs: Optional[Any] = None) -> Observation:
        """The observation of ``state`` (with its encoding, given an observation encoder, and its providers' arrays).
        ``inputs``: the arrays of external inputs ({input handle or name: arrays})."""
        return self._observed(state, inputs)

    def _observed(self, state: EnvState, inputs: Optional[Any], encode: bool = True) -> Observation:
        """The observation of ``state``; without ``encode`` it has no encoding."""
        arrays = self._input_arrays(state.inputs, inputs)
        encoding, actions = (self._encode(state.states, state.task_ids, state.goal_pos, state.goal_neg, arrays)
                             if encode else (None, None))
        visited = None
        if actions is not None and self.visited_capacity and not self.probabilistic and all(
                e.has_targets for e in self.observation_encoders):
            visited = self._action_visited(encoding, actions, state)
        return Observation(state.states, state.count, state.task_ids, state.goal_pos, state.goal_neg, state.at_goal,
                           encoding, actions, visited, arrays)

    def _input_arrays(self, provided: Any, inputs: Optional[Any], final: Any = None) -> Optional[dict]:
        if self._inputs is None:
            if inputs:
                raise ValueError("mymyr: inputs= are the arrays of external inputs attached with obs_inputs")
            return None
        from ._inputs import external_inputs

        with self._dev():
            external = external_inputs(self._inputs.attachments, *self._external_keys, inputs)
            return self._inputs.arrays(provided, external, final)

    @renews_empty_arrays
    def encode(self, states: Any, task_ids: Any, goal_pos: Any = None, goal_neg: Any = None,
               inputs: Optional[dict] = None) -> Any:
        """The encoding of rows (uint32 [N, 2 row_words]) of the instances ``task_ids`` with the observation encoders,
        the goal relations from the goal masks with goals=True, the action relations of the rows' successors with
        ``obs_actions``, the definition's inputs from ``inputs`` ({input name: arrays}): a ``JaxFlatBatch`` over a
        table, a :class:`SuiteObservation` over a suite of several domains; None without an encoder."""
        return self._encode(states, task_ids, goal_pos, goal_neg, inputs)[0]

    def _encode(self, states: Any, task_ids: Any, goal_pos: Any, goal_neg: Any,
                inputs: Optional[dict]) -> tuple[Any, Any]:
        """The encoding of rows and, with ``obs_actions``, the expansion rows of its action entities."""
        encoders = self.observation_encoders
        if encoders is None:
            return None, None
        from mymyr.encoding import jax as encoding_jax

        with self._reading("Env.encode", states, task_ids, goal_pos, goal_neg, inputs), self._dev():
            if len(encoders) == 1:
                from mymyr.rl._inputs import encode_inputs

                caps = self._obs_caps(0, states.shape[0])
                given, rows = self._obs_expansion(encoding_jax, 0, states, task_ids, caps)
                return encoding_jax.encode(encoders[0], states, task_ids, actions=given, capacities=caps,
                                           goals=self._obs_goal_pair(0, goal_pos, goal_neg),
                                           **encode_inputs(encoders[0], inputs)), rows
            return self._encode_suite(encoding_jax, states, task_ids, goal_pos, goal_neg, inputs)

    def _obs_expansion(self, encoding_jax: Any, d: int, states: Any, task_ids: Any, caps: Optional[dict],
                       live: Any = None) -> tuple[Any, Any]:
        """The expansion of domain d's rows for its encoding, and as the observation holds it; None without
        ``obs_actions``."""
        if not self.obs_actions:
            return None, None
        # (probabilistic: chance decides the state an action leads to, so its rows have no successor digests)
        known = not self._tables[d].probabilistic
        return encoding_jax.observed_actions(
            self.observation_encoders[d], self._tables[d], states, task_ids, caps, self._obs_successors[d], live=live,
            hashes=known, noops=known, drop_noops=self.obs_drop_noops,
            witness_pruning=self._order()["witness_pruning"], device=self.device)

    def _action_visited(self, encoding: Any, actions: Any, state: EnvState) -> Any:
        """Whether the successor of each action target of ``encoding`` is in its environment's visited table; a tuple by
        domain over a suite of several domains."""
        with self._dev():
            if len(self.observation_encoders) == 1:
                return _targets_visited(encoding, actions, state, None)
            n = state.visited.shape[0]
            out = []
            for d, (batch, rows) in enumerate(zip(encoding.batches, actions, strict=True)):
                slot = jnp.where(encoding.domain == d, encoding.index, n)  # the rows of other domains share a slot
                owner = jnp.full((n + 1,), -1, jnp.int32).at[slot].set(jnp.arange(n, dtype=jnp.int32))
                out.append(_targets_visited(batch, rows, state, owner))
            return tuple(out)

    def _obs_goal_pair(self, d: int, goal_pos: Any, goal_neg: Any) -> Optional[tuple]:
        return (goal_pos, goal_neg) if self.goals and self._obs_goals[d] else None

    def _obs_caps(self, d: int, rows: int) -> Optional[dict]:
        caps = self.obs_capacities
        return None if caps is None else {"graphs": rows, **caps[d]}

    def _encode_suite(self, encoding_jax: Any, states: Any, task_ids: Any, goal_pos: Any, goal_neg: Any,
                      inputs: Optional[dict] = None) -> tuple[Any, Any]:
        """One batch per domain: the rows of each domain moved to the front of rows of their own (in row order),
        encoded as the live rows of a batch of N; the providers' arrays ``inputs`` move with their rows, to the domain
        encoders with relation definitions. With ``obs_actions`` also the expansion rows of each batch."""
        from mymyr.rl._inputs import encode_inputs

        def given(d: int, take: Any) -> dict:
            own = {name: inputs[name] for name in self._domain_inputs[d] if name in inputs} if inputs else {}
            return encode_inputs(self.observation_encoders[d], jax.tree_util.tree_map(take, own))

        D = len(self.observation_encoders)
        n = states.shape[0]
        ids = jnp.asarray(task_ids).astype(jnp.int32)
        domain = jnp.asarray(self._domain_of)[ids]
        local = jnp.asarray(self._local_ids)[ids]
        within = jnp.cumsum(jax.nn.one_hot(domain, D, dtype=jnp.int32), axis=0)
        index = jnp.take_along_axis(within, domain[:, None], axis=1)[:, 0] - 1
        batches, actions = [], []
        if self.obs_capacities is None:  # exact batches: the rows of each domain, grouped on the host
            host_wait("an observation without obs_capacities", "the rows of each domain", domain)
            host = np.asarray(domain)
            for d in range(D):
                rows = jnp.asarray(np.flatnonzero(host == d))
                goals = self._obs_goal_pair(d, None if goal_pos is None else goal_pos[rows],
                                            None if goal_neg is None else goal_neg[rows])
                own, listed = self._obs_expansion(encoding_jax, d, states[rows], local[rows], None)
                batches.append(encoding_jax.encode(self.observation_encoders[d], states[rows], local[rows], goals=goals,
                                                   actions=own, **given(d, lambda x, rows=rows: x[rows])))
                if listed is not None:  # N + 1 offsets, as with capacities: the total past the domain's graphs
                    tail = jnp.broadcast_to(listed.offsets[-1:], (n - rows.shape[0],))
                    listed = listed._replace(offsets=jnp.concatenate((listed.offsets, tail)))
                actions.append(listed)
            return (SuiteObservation(tuple(batches), domain, index.astype(jnp.int32)),
                    tuple(actions) if self.obs_actions else None)
        counts = within[-1] if n else jnp.zeros((D,), jnp.int32)

        def front(x: Any, at: Any) -> Any:
            return jnp.zeros((n + 1, *x.shape[1:]), x.dtype).at[at].set(x)[:n]

        for d in range(D):
            at = jnp.where(domain == d, index, n)  # the rows of other domains go to a dropped row
            goals = self._obs_goal_pair(d, goal_pos, goal_neg)
            if goals is not None:
                goals = (front(goals[0], at), front(goals[1], at))
            own_states, own_ids, caps = front(states, at), front(local, at), self._obs_caps(d, n)
            own, listed = self._obs_expansion(encoding_jax, d, own_states, own_ids, caps, counts[d])
            actions.append(listed)
            batches.append(encoding_jax.encode(self.observation_encoders[d], own_states, own_ids, goals=goals,
                                               actions=own, capacities=caps, live=counts[d],
                                               **given(d, lambda x, at=at: front(x, at))))
        return (SuiteObservation(tuple(batches), domain, index.astype(jnp.int32)),
                tuple(actions) if self.obs_actions else None)

    # ---------------------------------------------------------------------------------------------- instance sampling

    def instance_thresholds(self, weights: Any, previous: Optional[Any] = None) -> Any:
        """The table of ``weights`` [num_instances] for ``instance_thresholds=`` of :meth:`reset`, :meth:`reset_where`
        and :meth:`step`: uint32 [num_instances], the ``thresholds`` of ``InstanceSampler(num_instances, weights)``.
        With a bank of starts the weights and the table are over its entries, [num_starts].

        Works under ``jax.jit``, ``vmap`` and ``lax.scan``; on a CUDA device it waits for nothing. ``weights``: float32
        or float64; other real dtypes of JAX arrays are converted to the widest float that JAX has (float32 unless
        ``jax_enable_x64`` is on), those of host arrays to float64. Weights that are negative, not finite or all zero
        raise on the host (ValueError for host arrays, the error of the call for JAX arrays); on a CUDA device they give
        ``previous`` (None: the table of ``sampler``, or equal weights without one) and set an error that
        :meth:`check_errors` reports."""
        self._reads("Env.instance_thresholds", weights, previous)
        if previous is not None:
            previous = self._table_of(previous, "previous")
        with self._dev():
            if not isinstance(weights, jax.Array):
                values = _host_weights(None, weights, self._choices, self.num_starts > 0)
                return self._placed(_rl._instance_thresholds(self._choices, values))
            weights = self._placed(_real_jax(weights, self._choices, self.num_starts > 0))
            if previous is None:
                sampler = InstanceSampler(self._choices) if self._sampler is None else self._sampler
                previous = sampler.thresholds
            return _ffi.instance_thresholds(self.handle, weights, self._placed(previous))

    @property
    def _choices(self) -> int:
        """What resets draw from: the instances, or the entries of the bank of starts."""
        return self.num_starts or self.num_instances

    def _placed(self, x: Any) -> Any:
        """``x`` as an array on the environment's device (a traced array as it is)."""
        if isinstance(x, jax.core.Tracer):
            return x
        if not np.size(x) and in_trace():
            return jnp.zeros(np.shape(x), x.dtype)  # (made in the trace: see mymyr.rl.jax._varying)
        return jax.device_put(x, self.device)

    def _table_of(self, table: Any, name: str) -> Any:
        """A table of instance thresholds, checked."""
        if not isinstance(table, jax.Array):
            table = host_array(table, name)
        if table.dtype != jnp.uint32 or table.shape != (self._choices,):
            raise ValueError(f"mymyr: {name} must be uint32 [{self._choices}] (Env.instance_thresholds, "
                             f"InstanceSampler.thresholds), not {table.dtype} {list(table.shape)}")
        return table

    @staticmethod
    def _one_of(thresholds: Optional[Any], given: Any, name: str) -> None:
        if thresholds is not None and given is not None:
            raise ValueError(f"mymyr: give either {name} or instance_thresholds, not both")

    def _drawn(self, thresholds: Optional[Any], seeds: Any, env_ids: Any, reset_counts: Any) -> Optional[Any]:
        """The instances of resets: drawn from ``thresholds``, else by the sampler (None without one)."""
        if thresholds is not None:
            return _sample(jnp.asarray(self._table_of(thresholds, "instance_thresholds")), seeds, env_ids, reset_counts)
        return None if self._sampler is None else self._sampler.sample(seeds, env_ids, reset_counts)

    # ---------------------------------------------------------------------------------------------- env functions

    @renews_empty_arrays
    def reset(
        self,
        key: Any = None,
        task_ids: Optional[Union[int, Any]] = None,
        *,
        first_env: Union[int, Any] = 0,
        goal_pos: Optional[Any] = None,
        goal_neg: Optional[Any] = None,
        inputs: Optional[Any] = None,
        instance_thresholds: Optional[Any] = None,
        starts: Optional[StartBank] = None,
        start_ids: Optional[Any] = None,
    ) -> tuple[EnvState, Observation]:
        """Environments at initial states, with env ids ``first_env + i`` and zero action draw counters. ``first_env``:
        an int, or an integer scalar JAX array, which may be traced and whose value is not checked (the ids are taken
        modulo 2^32). ``task_ids``:
        int32 [N] explicit instances, or an int N (sample N instances with ``key``; None means seed 0); left out: one
        environment. ``sampler=None`` disables sampling and an int N then starts instance 0. ``instance_thresholds``:
        the table that an int N samples from instead of ``sampler`` (:meth:`instance_thresholds`). ``goal_pos`` /
        ``goal_neg`` [N, 2 words] (goals=True) set the goals (default: the instances'). The key and counters are
        retained in the functional state. The input providers start every environment (``previous`` = its state, empty
        rings); ``inputs`` gives the arrays of external inputs for the observation.

        With a bank of starts, ``starts`` is that bank: ``task_ids`` is an int N and the environments begin from N
        drawn entries (``sampler=None``: entry 0), or ``start_ids`` [N] names the entries. Each takes the entry's state,
        instance, goal and length.

        In ``jax.shard_map`` every device runs the same calls on arrays of its own: without a ``first_env`` of its own
        every device makes environments with the env ids 0 .. N - 1, which with the same key have the same instances and
        draw the same actions, so all shards hold the same rows. Give each device the ids of its rows of the whole
        batch, ``first_env=jax.lax.axis_index("rows") * N``, or reset the whole batch outside ``shard_map`` and split
        the state by rows."""
        self._reads("Env.reset", key, task_ids, first_env, goal_pos, goal_neg, instance_thresholds, starts, start_ids)
        call = "Env.reset"
        bank = self._bank(call, starts)
        count = task_ids is None or isinstance(task_ids, (int, np.integer))
        if bank is None:
            named, name = self._named(call, None if count else task_ids, start_ids, "task_ids", "start_ids")
        else:
            if not count:
                raise ValueError(f"mymyr: {call}: environments with a bank of starts take start_ids= (entries of the "
                                 "bank), not task_ids=; an int is the number of environments")
            if start_ids is not None and task_ids is not None:
                raise ValueError(f"mymyr: {call}: give a number of environments or start_ids=, not both")
            named, name = start_ids, "start_ids"
        self._one_of(instance_thresholds, named, name)
        if named is None:
            with self._dev():
                n, env_ids = _env_ids(1 if task_ids is None else task_ids, first_env)
                seed = jnp.broadcast_to(key_seed(0 if key is None else key), (n, 2))
                ids = self._drawn(instance_thresholds, seed, env_ids, jnp.zeros(n, jnp.uint32))
                if ids is None:
                    ids = jnp.zeros((n,), jnp.int32)
        else:
            with self._dev():
                ids = self._checked(named, name, starts=bank is not None)
                if ids.ndim != 1:
                    raise ValueError(f"mymyr: {call}: {name} must have one dimension, not shape {list(ids.shape)}")
        state = self._initial(key, ids, first_env, goal_pos, goal_neg, bank)
        return state, self.observation(state, inputs=inputs)

    def _initial(self, key: Any, ids: Any, first_env: Any, goal_pos: Any = None, goal_neg: Any = None,
                 bank: Optional[StartBank] = None) -> EnvState:
        """The state of :meth:`reset` into the instances ``ids``, or with ``bank`` into its entries ``ids``."""
        with self._dev():
            n, env_ids = _env_ids(ids.shape[0], first_env)
            ids = jnp.asarray(ids)
            instances = ids if bank is None else jnp.zeros((n,), jnp.int32)  # (the bank's entries give theirs)
            shape = (2 * self.row_words, self.cache_schemas, 2 * self.cache_view_words, self._goal_cols(),
                     self.visited_capacity)
            # (with a bank the reset below fills every row from its entry)
            arrays = _ffi.env_init(self.handle, instances, *shape) if bank is None else _ffi.env_blank(n, *shape)
            states, steps, count, counts, views, gpos, gneg, at_goal, visited, visited_count, visited_status = arrays
            episode_return, over = jnp.zeros(n, jnp.float32), jnp.zeros(n, jnp.bool_)
            episode_cost = jnp.zeros(n if self.costs else (n, 0), jnp.float32)
            draws = jnp.zeros((n, 2), jnp.uint32)
            sampling_seeds = jnp.broadcast_to(key_seed(0 if key is None else key), (n, 2))
            reset_counts = jnp.ones(n, jnp.uint32)
            start_length = () if bank is None else jnp.zeros(n, jnp.int32)
        if goal_pos is not None or goal_neg is not None:
            if not self.goals or goal_pos is None or goal_neg is None:
                raise ValueError("mymyr: per-env goals need goals=True and both goal_pos and goal_neg")
            with self._dev():
                gpos = jnp.asarray(goal_pos, jnp.uint32).reshape(gpos.shape)
                gneg = jnp.asarray(goal_neg, jnp.uint32).reshape(gneg.shape)
        state = EnvState(
            states, instances, steps, episode_return, episode_cost, over, draws, env_ids, count, counts, views, gpos,
            gneg, reset_counts, sampling_seeds, at_goal, visited, visited_count, visited_status,
            start_ids=() if bank is None else ids, start_length=start_length,
        )
        if not isinstance(states, jax.core.Tracer):
            # committed to the environment's device: jitted steps of this state run there, whatever the default device
            state = jax.device_put(state, self.device)
        if goal_pos is not None or bank is not None:
            with self._dev():
                state = self._reset_rows(state, jnp.ones(n, jnp.bool_), bank, goal_pos is not None)
        if self._inputs is not None:
            with self._dev():
                state = state._replace(inputs=self._inputs.init(state.states, state.steps, state.task_ids))
        # in shard_map: every column varies over what any does, so that a loop over steps type checks
        return varying(state)

    @renews_empty_arrays
    def reset_where(
        self,
        state: EnvState,
        mask: Any,
        task_ids: Optional[Any] = None,
        *,
        key: Any = None,
        goal_pos: Optional[Any] = None,
        goal_neg: Optional[Any] = None,
        inputs: Optional[Any] = None,
        instance_thresholds: Optional[Any] = None,
        starts: Optional[StartBank] = None,
        start_ids: Optional[Any] = None,
    ) -> tuple[EnvState, Observation]:
        """Resets the environments with ``mask[i]`` (bool [N]) to sampled instances (steps 0; action draw counters
        and env ids kept). ``task_ids`` [N] overrides sampling; sampler=None keeps the instances.
        ``instance_thresholds``: the table to sample from instead of ``sampler`` (:meth:`instance_thresholds`). ``key``
        reseeds only reset rows, restarting their sampling counters. Otherwise the retained sampling keys are used,
        independent of action keys. ``goal_pos`` / ``goal_neg`` [N, 2 words] set their goals (default: their
        instances'). The input providers of the reset rows start over; ``inputs`` gives the arrays of external
        inputs.

        With a bank of starts, ``starts`` is that bank and the rows begin from drawn entries (``sampler=None``: their
        current ones), or from ``start_ids`` [N]."""
        self._reads("Env.reset_where", state, mask, task_ids, key, goal_pos, goal_neg, instance_thresholds, starts,
                    start_ids)
        call = "Env.reset_where"
        bank = self._bank(call, starts)
        named, name = self._named(call, task_ids, start_ids, "task_ids", "start_ids")
        self._one_of(instance_thresholds, named, name)
        with self._dev():
            m = jnp.asarray(mask, jnp.bool_)
            sampling_seeds = (state.sampling_seeds if key is None
                              else jnp.broadcast_to(key_seed(key), state.sampling_seeds.shape))
            reset_counts = state.reset_counts if key is None else jnp.where(m, jnp.uint32(0), state.reset_counts)
            if named is None:
                named = self._drawn(instance_thresholds, sampling_seeds, state.env_ids, reset_counts)
            current = state.task_ids if bank is None else state.start_ids
            ids = (current if named is None
                   else jnp.where(m, self._checked(named, name, mask, starts=bank is not None), current))
            keep = goal_pos is not None or goal_neg is not None
            gpos, gneg = state.goal_pos, state.goal_neg
            if keep:
                if not self.goals or goal_pos is None or goal_neg is None:
                    raise ValueError("mymyr: per-env goals need goals=True and both goal_pos and goal_neg")
                gpos = jnp.where(m[:, None], jnp.asarray(goal_pos, jnp.uint32), gpos)
                gneg = jnp.where(m[:, None], jnp.asarray(goal_neg, jnp.uint32), gneg)
            s = state._replace(goal_pos=gpos, goal_neg=gneg,
                               **{"task_ids" if bank is None else "start_ids": ids})
            s = self._reset_rows(s, m, bank, keep)
            s = s._replace(
                reset_counts=reset_counts + m.astype(jnp.uint32),
                sampling_seeds=jnp.where(m[:, None], sampling_seeds, state.sampling_seeds),
                episode_return=jnp.where(m, jnp.float32(0), state.episode_return),
                episode_cost=jnp.where(m, jnp.float32(0), state.episode_cost) if self.costs else state.episode_cost,
                episode_over=state.episode_over & ~m,
            )
        if self._inputs is not None:
            with self._dev():
                s = s._replace(inputs=self._inputs.clear(state.inputs, m, s.states, s.steps, s.task_ids))
        s = varying(s)
        return s, self.observation(s, inputs=inputs)

    @renews_empty_arrays
    def clear_visited(self, state: EnvState, mask: Any = None) -> EnvState:
        """Clears selected histories and inserts their current states, retaining the sticky overflow status.

        ``mask`` is bool [N] (None selects every row). Use after writing state words when those rows should start
        fresh histories; :meth:`refresh` recomputes observations without changing visit tables.
        """
        if not self.visited_capacity:
            return state
        self._reads("Env.clear_visited", state, mask)
        with self._dev():
            m = jnp.ones(state.task_ids.shape, jnp.bool_) if mask is None else jnp.asarray(mask, jnp.bool_)
            arrays = _ffi.env_reset(self.handle, self._arrays(state, _RESET), m, self._no_bank, True,
                                    clear_visited=True)
        new = dict(zip(_RESET, arrays))
        return varying(state._replace(**{name: new[name] for name in ("visited", "visited_count", "visited_status")}))

    @renews_empty_arrays
    def refresh(self, state: EnvState) -> EnvState:
        """Recomputes the successor counts, the device cache and ``at_goal`` of states, task ids or goal masks the
        caller wrote into ``state``. Goal masks stay in the current instance's slot layout; bits outside its fluent
        slots raise an FFI error on the CPU or set a device error reported by :meth:`check_errors`. The input providers
        of rows whose task id changed start over."""
        self._reads("Env.refresh", state)
        with self._dev():
            count, counts, views, at_goal = _ffi.env_refresh(
                self.handle, state.states, state.task_ids, state.counts, state.views, state.goal_pos, state.goal_neg
            )
        s = state._replace(count=count, counts=counts, views=views, at_goal=at_goal)
        if self._inputs is not None:
            with self._dev():
                s = s._replace(inputs=self._inputs.refresh(state.inputs, state.states, state.steps, state.task_ids))
        return varying(s)

    @renews_empty_arrays
    def step(
        self, key: Any, state: EnvState, action: Optional[Any] = None, *, next_task_ids: Optional[Any] = None,
        instance_thresholds: Optional[Any] = None, inputs: Optional[Any] = None, final: bool = True,
        starts: Optional[StartBank] = None, next_start_ids: Optional[Any] = None,
    ) -> tuple[EnvState, Observation, Any, Any, Any, dict[str, Any]]:
        """One step of every environment: ``(state, obs, reward, terminated, truncated, info)``.

        ``action``: int32 [N] indices into the canonical successor order (None: the random policy of ``key``). With
        ``actions="label"`` it is a tuple (int32 [N] schema, int32 [N, L] binding), checked and applied directly; None
        is refused.
        ``next_task_ids``: int32 [N], overrides sampled autoreset instances (None: sample, or keep with sampler=None).
        ``instance_thresholds``: the table (:meth:`instance_thresholds`) that autoresets sample from instead of
        ``sampler``; not together with ``next_task_ids``.
        ``final``: whether ``info`` holds the reached states before the autoreset (a Python bool, static under jit).
        ``info``: ``final_states`` (the reached states before the autoreset; with final=True), ``goal`` (the
        reached state is a goal), ``invalid`` (the action was outside [0, count)), ``schema`` [N] and ``binding``
        [N, L] (the action's label, objects of the env's instance before the autoreset; -1 for no move; binding with
        labels=True). ``revisited`` bool [N] says whether the reached state was in the episode history before
        this step (before autoreset; false for absorbing rows or disabled tracking). The episode up to and including
        this step, before the autoreset, whatever ``final`` is: ``outcome`` uint8 [N] (how the step ended it,
        :class:`mymyr.rl.Outcome`: nonzero in the one step that does), ``final_task_ids`` int32 [N] (its instance),
        ``final_steps`` int32 [N] and ``final_return`` float32 [N] (the sum of its rewards). Without autoreset the steps
        after the end report outcome 0 and keep the return. With ``costs=True`` also ``cost`` float32 [N] (of this step's
        action, 0 for no move) and ``final_cost`` float32 [N] (the sum of the episode's). With an observation encoder
        and final=True, ``final_obs`` (the encoding of the final states).

        Input providers (``obs_inputs``): the step's executed transitions (``schema`` >= 0) are appended to the rings
        and the pre-step states become the previous observations; ``info["final_inputs"]`` (final=True) holds
        the arrays of the final observation, which include the transition; then the autoreset rows start over, so the
        observation after an autoreset has empty rings and previous = its state. The step's own FFI call updates them
        (its pre-step columns are the states staged by the step, reset or refresh before). ``inputs`` gives the arrays
        of external inputs for both observations.

        With a bank of starts, ``starts`` is that bank (needed with autoreset), ``next_start_ids`` [N] names the entries
        that autoresetting rows take in place of ``next_task_ids``, and ``info`` has ``final_start_ids`` and
        ``final_start_length`` int32 [N], those of the episode of the step."""
        with self._reading("Env.step", key, state, action, next_task_ids, instance_thresholds, inputs, starts,
                           next_start_ids):
            bank = self._bank("Env.step", starts, self.native.autoreset)
            named, name = self._named("Env.step", next_task_ids, next_start_ids, "next_task_ids", "next_start_ids")
            return self._step(key, state, action, named, instance_thresholds, inputs, final, bank=bank, name=name)

    @renews_empty_arrays
    def step_path(
        self, state: EnvState, schema: Any, binding: Any, index: Any, length: Any, *, gamma: float = 1.0,
        next_task_ids: Optional[Any] = None, instance_thresholds: Optional[Any] = None, final: bool = False,
        starts: Optional[StartBank] = None, next_start_ids: Optional[Any] = None, key: Any = None,
    ) -> tuple[EnvState, PathStep]:
        """Steps along a path of actions: ``(state, path)``, where environment i has taken ``min(length[i], T)`` steps
        with the successor indices ``index[i, k]`` (int [N, T], as the actions of :meth:`step`) or, with
        ``actions="label"``, with the labels ``schema[i, k]`` [N, T] and ``binding[i, k]`` [N, T, L] (``length`` int
        [N], negative counts as 0). Each step is a step as :meth:`step` makes it, with its counters, costs, visited
        table and input providers. An environment stops after the step that ends its episode (autoreset happens in that
        step) or got an inapplicable action (``invalid``); the rest of its path is not played. The rows of an
        environment whose path is over, or empty, are those of ``state``. Of the actions, the arrays that the
        environment does not read may be None (or those of a lookahead).

        ``path`` is a :class:`mymyr.rl.PathStep` of arrays: ``reward`` is the sum of ``gamma^k`` times the
        reward of step k, ``steps`` the steps made; ``final=True`` (a Python bool) retains the reached states before any
        autoreset. ``next_task_ids``, ``instance_thresholds``, ``starts`` and ``next_start_ids``: as for :meth:`step`;
        ``gamma`` is a Python number.
        No observation is encoded: :meth:`observation` gives the one after the paths. The actions are given, so no key
        is needed, except for probabilistic tasks: their steps draw the outcomes under ``key``, as :meth:`step` does
        (``path.drawn``: the last outcome drawn). Their paths are labels, or of one successor index (T = 1).

        It makes T steps of all N environments, whatever the lengths, so it costs as much as T steps and T copies of
        the state. It waits for nothing that a step does not wait for, and runs under ``jit``, ``vmap`` and
        ``lax.scan``; inside a trace its steps are themselves a ``lax.scan``."""
        with self._reading("Env.step_path", state, schema, binding, index, length, next_task_ids, instance_thresholds,
                           starts, next_start_ids, key):
            bank = self._bank("Env.step_path", starts, self.native.autoreset)
            named, name = self._named("Env.step_path", next_task_ids, next_start_ids, "next_task_ids",
                                      "next_start_ids")
            return step_path(self, state, schema, binding, index, length, gamma, named, instance_thresholds, final,
                             bank, name, key)

    def _step(self, key: Any, state: EnvState, action: Any, next_ids: Any, instance_thresholds: Any, inputs: Any,
              final: bool, encode: bool = True, encode_final: bool = True, observe: bool = True,
              bank: Optional[StartBank] = None, name: str = "next_task_ids") -> tuple:
        """:meth:`step`, whose observations have encodings with ``encode`` and ``encode_final``; ``observe=False`` makes
        none (None instead of the observation) and no arrays of the providers' final observation. ``next_ids``: the
        instances of the autoresets, or with ``bank`` its entries, given by the argument ``name``."""
        self._one_of(instance_thresholds, next_ids, name)
        n = state.states.shape[:-1]
        final = bool(final)
        final_views = final and observe and self.native.autoreset  # the providers' arrays of the final observations
        with self._dev():
            seed = jnp.broadcast_to(key_seed(key), (*n, 2))
            if self.actions == "label":
                act, binding_in = _labels(action, n, self.label_width)
            else:
                if is_label_pair(action):
                    raise ValueError(NEEDS_LABEL_MODE)
                act = jnp.zeros((0,), jnp.int32) if action is None else _actions(action)
                binding_in = jnp.zeros((0, 0), jnp.int32)
            if next_ids is not None:
                nxt = self._checked(next_ids, name, starts=self.num_starts > 0)
            elif instance_thresholds is not None:  # the draws that the native step makes from the sampler's table
                nxt = self._drawn(instance_thresholds, state.sampling_seeds, state.env_ids, state.reset_counts)
            else:
                nxt = jnp.zeros((0,), jnp.int32)
            outs = _ffi.env_step(
                self.handle, self._arrays(state, _STEPPED), state.env_ids, seed, state.sampling_seeds, act, binding_in,
                nxt, self._operands(bank), self.label_width if self._labels else None, final,
                *(() if self._inputs is None else (
                    self._inputs.operands(state.inputs), self._inputs.capacities,
                    self._inputs.results(n, final_views))),
                probabilistic=self.probabilistic,
            )  # fmt: skip
        own = len(_STEPPED) + _ffi.STEP_OUTPUTS
        (reward, terminated, truncated, goal, invalid, schema, binding, final_states, revisited, outcome, final_task_ids,
         final_steps, final_return, cost, final_cost, final_start_ids, final_start_length, drawn) = (
             outs[len(_STEPPED):own])
        s = self._updated(state, _STEPPED, outs)
        info: dict[str, Any] = {"goal": goal, "invalid": invalid, "schema": schema, "revisited": revisited,
                                "outcome": outcome, "final_task_ids": final_task_ids, "final_steps": final_steps,
                                "final_return": final_return}
        if self.costs:
            info.update(cost=cost, final_cost=final_cost)
        if self.num_starts:
            info.update(final_start_ids=final_start_ids, final_start_length=final_start_length)
        if self.probabilistic:
            info["drawn"] = drawn
        if self.labels:
            info["binding"] = binding
        if final:
            info["final_states"] = final_states
        if not self.native.autoreset:
            info["no_autoreset"] = ()
        final_inputs = None
        if self._inputs is not None:
            provided, seen = self._inputs.unpack(state.inputs, outs[own:], final_views)
            if seen is not None:
                final_inputs = self._input_arrays(provided, inputs, seen)
            s = s._replace(inputs=provided)
        obs = self._observed(s, inputs, encode) if observe else None
        if final and observe and self._inputs is not None:
            info["final_inputs"] = final_inputs if self.native.autoreset else obs.inputs
        if final and observe and encode_final and self.observation_encoders is not None:
            # the reached states in the instances and goals before the step (the observation without autoreset)
            info["final_obs"] = (self.encode(final_states, state.task_ids, state.goal_pos, state.goal_neg, final_inputs)
                                 if self.native.autoreset else obs.encoding)
        return s, obs, reward, terminated, truncated, info

    @renews_empty_arrays
    def rollout(
        self, key: Any, state: EnvState, steps: int, policy: Optional[Callable[[Observation, Any], Any]] = None, *,
        next_task_ids: Optional[Any] = None, instance_thresholds: Optional[Any] = None, inputs: Optional[Any] = None,
        final: bool = False, record_obs: bool = True, bootstrap: Optional[Callable[[Observation], Any]] = None,
        starts: Optional[StartBank] = None, next_start_ids: Optional[Any] = None,
    ) -> tuple[EnvState, Rollout]:
        """``steps`` steps with a policy as one ``lax.scan``: the state after them and their outputs, stacked in a
        :class:`Rollout`. Step k is ``step(key, state, policy(obs, fold_in(key, k)), ...)`` with ``obs`` the
        :class:`Observation` of the current rows, encoded once by the step before (or before step 0). Compile it with
        what is static closed over (every call outside ``jax.jit`` traces and compiles the scan again)::

            @jax.jit
            def collect(params, key, state):
                return env.rollout(key, state, 128, lambda obs, key: act(params, obs, key), bootstrap=...)

        ``policy(obs, key)`` returns the actions, integers [N] (None instead of a policy: the random policy of ``key``),
        or a pair of these and its **extras**, a dict of arrays [N, ...] such as log-probabilities and values, stacked
        in ``Rollout.extras``. ``bootstrap(obs)`` gets the observation after the last step; what it returns (arrays,
        e.g. that observation's values) is ``Rollout.bootstrap``.

        The steps use ``key`` as it is, since the state counts the environments' draws: without a policy, the same
        ``key`` in every rollout continues the random streams, those of a torch ``BatchedEnv`` with that seed. The
        policy's key is ``jax.random.fold_in(key, k)`` in step k: give every rollout whose policy uses it a new ``key``,
        or it repeats its noise.

        ``next_task_ids`` [N] (the same in every step) or [K, N], ``instance_thresholds``, ``inputs`` (the same arrays
        in every step), ``final``, ``starts`` (one bank for all steps) and ``next_start_ids`` (shaped as
        ``next_task_ids``) are those of :meth:`step`. ``record_obs=False`` keeps no encoding in the rollout:
        ``Rollout.observed()`` gives the rows to encode again. Encodings need ``obs_capacities``. An observation that
        exceeds them is an all-zero batch for the policy, and nothing raises: ``Rollout.obs_sizes`` has the sizes and
        overflow flags of every observation, recorded or not."""
        bank = self._bank("Env.rollout", starts, self.native.autoreset)
        named, name = self._named("Env.rollout", next_task_ids, next_start_ids, "next_task_ids", "next_start_ids")
        return rollout(self, key, state, steps, policy, named, instance_thresholds, inputs, bool(final),
                       bool(record_obs), bootstrap, bank, name)

    # ---------------------------------------------------------------------------------------------- saved states

    @renews_empty_arrays
    def restore(self, state: EnvState, source: EnvState, *, index: Optional[Any] = None, mask: Optional[Any] = None,
                rng: bool = True) -> EnvState:
        """``state`` with environment i continuing from row ``index[i]`` of ``source`` (integers [N]; None: row i),
        where ``mask[i]`` (bool [N]; None: everywhere). A state is a pytree of arrays: keeping an old one is a snapshot,
        and this continues from it::

            state = env.restore(state, kept, mask=lost)                            # these environments go back
            wide, _ = env.reset(key, jnp.zeros(N * K, jnp.int32))                  # K continuations of each of N
            wide = env.restore(wide, state, index=jnp.repeat(jnp.arange(N), K))

        ``source`` has any number of rows; with another number than ``state``, ``index`` is needed (ValueError). It is
        a state of an environment over the same tasks with the same options, on a device with the same path.

        An environment keeps its ``env_ids`` and ``sampling_seeds``, so two rows that continue from one source draw
        different random actions and instances. ``rng=False`` keeps its ``draws`` and ``reset_counts`` too: repeated
        rollouts from one state then differ from each other.

        Works under ``jit``, ``vmap`` and ``scan`` and waits for nothing on a CUDA device. An index outside ``source``
        fails the call on the CPU; on a CUDA device that row stays as it is and :meth:`check_errors` reports it. Without
        ``index`` and ``mask`` the result shares the arrays of ``source`` (donate only one of them)."""
        self._reads("Env.restore", state, source, index, mask)
        return _state.restore(self, state, source, index, mask, bool(rng))

    @renews_empty_results
    def state_dict(self, state: EnvState) -> dict[str, Any]:
        """``state`` to save: its arrays by column name (those of the input providers as ``inputs.<...>``), without the
        parts that follow from the others (``count``, ``at_goal``, ``counts``, ``views``), and ``layout``, a dict of
        plain values that says which environments it fits. Any checkpoint library takes it. The key of the steps and the
        instance weights are arguments of the calls and not in it."""
        return _state.state_dict(self, state)

    @renews_empty_arrays
    def load_state_dict(self, saved: Mapping[str, Any]) -> EnvState:
        """The state of a :meth:`state_dict` (JAX or NumPy arrays), on this environment's device: it may have been saved
        on another one, of any number of environments. ``layout`` must fit (ValueError that names the difference), and
        the parts left out are computed."""
        return _state.load_state_dict(self, saved)

    @renews_empty_arrays
    def random_actions(self, key: Any, state: EnvState, max_actions: Optional[int] = None) -> Any:
        """The random policy's next choices without stepping (int32 [N]): the successor slots ``step(key, state)``
        would take (Philox of (key_seed(key), env_ids, draws), in jnp), limited to the first
        ``max_actions`` successors (None: no limit); 0 where there is no successor. ``step(key, state,
        random_actions(key, state))`` equals ``step(key, state)`` when no count exceeds max_actions. ``actions="label"``
        has no random policy (ValueError)."""
        from . import rng

        if self.actions == "label":
            raise ValueError(NO_RANDOM_POLICY)

        self._reads("Env.random_actions", key, state)
        n = state.count.shape
        with self._dev():
            seed = jnp.broadcast_to(key_seed(key), (*n, 2))
            count = state.count.astype(jnp.int32)
            if max_actions is not None:
                if int(max_actions) < 1:
                    raise ValueError("mymyr: max_actions must be None or positive")
                count = jnp.minimum(count, jnp.int32(max_actions))
            lo, hi = rng.bits64(seed, state.env_ids, state.draws, rng.PURPOSE_SUCCESSOR)
            pick = rng.below(lo, hi, jnp.maximum(count, 1).astype(jnp.uint32)).astype(jnp.int32)
            return jnp.where(count > 0, pick, 0)

    # ---------------------------------------------------------------------------------------------- expansions

    @renews_empty_arrays
    def expand(self, states: Any, k: int, task_ids: Optional[Any] = None, derived: bool = False, *,
               hashes: bool = False, noops: bool = False, drop_noops: bool = False,
               capacity: Optional[int] = None) -> PaddedExpansion:
        """The padded expansion [N, K] of uint32 state rows [N, 2 row_words] of instances ``task_ids`` [N] (None: a
        table of one) in the environments' successor order (count > K overflows, ``status`` bit 0).

        ``capacity`` bounds the successors of the whole batch: with one the call is :func:`mymyr.rl.jax.expand`, which
        waits for nothing on a CUDA device. Without one it reads the number of successors back. ``derived=True`` adds
        the successors' derived words (``table.derived_words`` words, as uint32 pairs), the result's ``derived`` field.
        ``hashes``, ``noops`` and ``drop_noops`` add ``succ_hash`` (uint32 pairs), ``noop`` and ``canonical`` (each kept
        successor's position in its parent's full order) as :func:`mymyr.rl.expand` does; ``generated`` counts the
        successors before dropping."""
        with self._reading("Env.expand", states, task_ids), self._dev():
            ids = self._ids(task_ids, states.shape[0])
            if capacity is not None:
                return expand(self.table, states, k, ids, capacity=capacity, derived=derived, hashes=hashes,
                              noops=noops, drop_noops=drop_noops, device=self.device, **self._order())
            dw = self.derived_words if derived else None
            out = _ffi.expand(self.handle, states, ids, int(k), self.label_width, dw,
                              hashes=hashes, noops=noops, drop_noops=drop_noops)
            status = jnp.any(out[5] > int(k)).astype(jnp.int32).reshape(1)
            if hashes or noops or drop_noops:
                return PaddedExpansion(*out[:6], out[6] if derived else None, out[7] if hashes else None,
                                       out[8] if noops or drop_noops else None, out[9] if drop_noops else None,
                                       jnp.sum(out[10]), status)
            return PaddedExpansion(*out, generated=jnp.sum(out[5]), status=status)

    @renews_empty_arrays
    def expand_flat(
        self, states: Any, capacity: int, task_ids: Optional[Any] = None, derived: bool = False, *,
        hashes: bool = False, noops: bool = False, drop_noops: bool = False
    ) -> FlatExpansion:
        """:func:`mymyr.rl.jax.expand_flat` of states [N, 2 row_words] of instances ``task_ids`` into ``capacity``
        rows, in the environments' successor order: the rows of a state are its actions. On a CUDA device it waits only
        where :func:`mymyr.rl.jax.expand_unsupported` gives a reason."""
        with self._reading("Env.expand_flat", states, task_ids), self._dev():
            return expand_flat(self.table, states, self._ids(task_ids, states.shape[0]), capacity=capacity,
                               derived=derived, hashes=hashes, noops=noops, drop_noops=drop_noops, device=self.device,
                               **self._order())

    def _order(self) -> dict[str, bool]:
        """The ``rl.expand`` options that list a state's successors as the environment's actions, in index order (labels
        name every applicable binding, whatever the environment's options)."""
        if self.actions == "label":
            return {"canonical_order": True, "witness_pruning": False}
        return {"canonical_order": self.native.canonical_order, "witness_pruning": self.native.witness_pruning}

    def set_launch(self, launch: str) -> None:
        """'widest' or 'per_bucket': how the device calls launch over a table's row-width buckets."""
        self.native.set_launch(launch)

    def check_errors(self) -> None:
        """Waits for this environment's device work and raises if a fast-path step met a stale cache (states written
        without :meth:`refresh`), task ids outside the table, goal masks outside their instance's fluent slots,
        instance weights that are negative, not finite or all zero, or an index outside the source of
        :meth:`restore`. Raises OverflowError if a step of a numeric table met a successor value that is not an int32
        (i32 storage)."""
        self.native.check_errors()


def _targets_visited(batch: Any, rows: ActionRows, state: EnvState, owner: Any) -> Any:
    """Whether the successor of each target of a batch (bool [targets]; False for a target that is not an action) is in
    the visited table of its environment: graph g is environment ``owner[g]`` (None: g)."""
    from mymyr.encoding import action_rows
    from mymyr.encoding._metadata import _lists, _node_items

    from ._ops import visited_mask

    if batch.implicit_entities:  # no action entities
        return jnp.zeros((0,), jnp.bool_)
    targets = batch.target_entity.shape[0]
    if ("action" not in batch.schema.options["targets"] and not _lists(batch, _node_items(batch)[1])
            or not rows.parent.shape[0]):
        return jnp.zeros((targets,), jnp.bool_)
    row = action_rows(batch, rows)
    at = jnp.maximum(row, 0)
    graph = rows.parent[at]
    env = jnp.where(row >= 0, graph if owner is None else owner[graph], -1)
    return visited_mask(state.visited, state.visited_count, rows.succ_hash[at], env)


def _observation(table: Any, observation: Any, capacities: Any, actions: bool, drop_noops: bool, canonical: bool,
                 goals: bool) -> tuple[Any, Any, Any, Any, Any]:
    """The checked observation encoders (one per domain), the tables they encode, their capacities, the ``successors``
    capacity of their expansions and whether their schemas have goal relations. ``goals``: whether the environments
    carry goal masks. An encoder that no observation could be encoded with raises ValueError here, not at the first
    reset."""
    if observation is None:
        if capacities is not None or actions or drop_noops:
            raise ValueError("mymyr: obs_capacities, obs_actions and obs_drop_noops need an observation encoder")
        return None, None, None, None, None
    from collections.abc import Sequence

    from mymyr import rl
    from mymyr._core._encoding import FlatRelationEncoder
    from mymyr.encoding import jax as encoding_jax
    from mymyr.encoding._flat import check_action_rows

    suite = isinstance(table, _rl.TaskSuite) and table.num_domains > 1
    tables = list(table.tables) if suite else [table.tables[0] if isinstance(table, _rl.TaskSuite) else rl.as_table(table)]
    if hasattr(observation, "encoders"):
        observation = observation.encoders
    encoders = list(observation) if isinstance(observation, (list, tuple)) else [observation]
    if len(encoders) != len(tables):
        raise ValueError(f"mymyr: observation needs {len(tables)} encoders, one per domain of the environments' "
                         f"{'suite' if suite else 'table'}, got {len(encoders)}")
    for d, (encoder, t) in enumerate(zip(encoders, tables, strict=True)):
        if not isinstance(encoder, FlatRelationEncoder):
            raise TypeError(f"mymyr: observation must be a FlatRelationEncoder (or one per domain), not "
                            f"{type(encoder).__name__}")
        if encoder.table_fingerprint != t.fingerprint:
            where = f"domain {d} of the suite" if suite else "the environments' table"
            raise ValueError(f"mymyr: observation: encoder {d} encodes another table than {where} (encode the table "
                             "the environments run on)")
    if actions and not canonical:
        raise ValueError("mymyr: obs_actions lists the actions in canonical order, which is not the index order of "
                         "environments with canonical_order=False: leave canonical_order=True")
    if actions:
        for encoder, t in zip(encoders, tables):
            check_action_rows(encoder, t, drop_noops)
    if drop_noops and not actions:
        raise ValueError("mymyr: obs_drop_noops needs obs_actions=True")
    if actions and not all(e.reads_actions for e in encoders):
        raise ValueError("mymyr: obs_actions needs an encoder that reads the actions (include_actions=True)")
    caps, successors = None, [None] * len(encoders)
    if capacities is not None:
        if isinstance(capacities, Mapping):
            caps = [dict(capacities) for _ in encoders]
        elif isinstance(capacities, Sequence) and not isinstance(capacities, str) and len(capacities) == len(encoders) \
                and all(isinstance(c, Mapping) for c in capacities):
            caps = [dict(c) for c in capacities]
        else:
            raise ValueError(f"mymyr: obs_capacities must be a dict or a sequence of {len(encoders)} dicts (one per "
                             "domain)")
        from mymyr.encoding._device_actions import successors_capacity

        successors = [successors_capacity(c.pop("successors", None)) for c in caps]
        if not actions and any(s is not None for s in successors):
            raise ValueError("mymyr: obs_capacities['successors'] bounds the expansion of obs_actions=True")
    for d, encoder in enumerate(encoders):
        try:
            encoding_jax._check_observation(encoder, goals and encoder.reads_goals, actions)
        except ValueError as error:
            which = f"encoder {d}: " if suite else ""
            raise ValueError(f"mymyr: observation: {which}{str(error).removeprefix('mymyr: encoding: ')}") from None
    return encoders, tables, caps, successors, [e.reads_goals for e in encoders]


def as_words(x: Union[np.ndarray, Any]) -> np.ndarray:
    """uint32 halves [..., 2W] as NumPy uint64 [..., W] (host copy)."""
    a = np.ascontiguousarray(host_array(x, "x", call="rl.jax.as_words"), dtype=np.uint32)
    return a.view(np.uint64)
