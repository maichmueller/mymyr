"""Rollouts of a BatchedEnv: K steps with a policy, run eagerly (:func:`rollout`) or captured into one CUDA graph
(:class:`CapturedRollout`). Both run the same loop, :func:`_run`."""

import contextlib
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import torch
from torch import Tensor

from mymyr._waits import as_tensor, host_wait, to_device, wait_scope
from mymyr.encoding._device import DeviceFlatBatch
from mymyr.rl._inputs import ExternalInput

from ._inputs import map_arrays
from ._ops import check_step_outputs

if TYPE_CHECKING:
    from ._batched import BatchedEnv, Observation

__all__ = ["CapturedRollout", "Rollout"]


class Rollout(NamedTuple):
    """The outputs of a rollout's K steps, stacked over the steps ([K, N, ...] on the environments' device): new tensors
    of every :meth:`BatchedEnv.rollout`, the same tensors after every :meth:`CapturedRollout.replay`, overwritten by
    the next one. None of them requires grad.

    Step k acts on the observation after step k - 1 (``initial`` for k = 0): ``action[k]`` and ``extras[...][k]`` belong
    to that observation, every other field to the transition and the observation after it. :meth:`observed` lines the
    observations up with the actions.

    With an observation encoder, ``obs`` holds the K steps' encoded observations (step k's ``StepResult.obs``: a batch,
    or a ``SuiteObservation`` over a suite of several domains) and ``final_obs`` those of the reached states before the
    autoreset (with ``final=True``), each the same arrays after every replay. ``mymyr.encoding.collate(rollout.obs)``
    concatenates them into one batch of the K * N rows in step order (over a suite: per domain,
    ``collate([o.batches[d] for o in rollout.obs])``). With ``obs_actions``, ``obs_actions`` holds step k's
    ``StepResult.actions``: the expansion rows of the action entities of ``obs[k]``, and with visited tables
    ``action_visited`` step k's ``StepResult.action_visited``. With ``record_obs=False`` these four are None, and so is
    ``initial.encoding``: ``states``, ``task_ids``, the goal masks and ``inputs`` encode again to the same arrays.

    With ``obs_capacities``, ``obs_sizes`` holds the size words of the K + 1 observations' encodings, recorded or not,
    as ``DeviceFlatBatch.device_sizes`` has them: row 0 for ``initial``, row k + 1 for the observation after step k.
    ``obs_sizes[:, 5]`` are the overflow flags: a nonzero one says that the policy (or ``bootstrap``) saw an all-zero
    batch. The row of an observation that was not encoded (``record_obs=False``, and neither function reads it) is
    zero."""

    action: Optional[Tensor]  # int64 [K, N]: the policy's actions (None: the random policy, or label mode)
    reward: Tensor  # float32 [K, N]
    terminated: Tensor  # bool [K, N]
    truncated: Tensor  # bool [K, N]
    goal: Tensor  # bool [K, N]
    invalid: Tensor  # bool [K, N]
    schema: Tensor  # int32 [K, N]
    binding: Tensor  # int32 [K, N, label_width]
    final_states: Tensor  # int64 [K, N, row_words] with final=True, else [K, 0, row_words]
    outcome: Tensor  # uint8 [K, N]: how each step ended its episode (rl.Outcome), 0: not
    final_task_ids: Tensor  # int32 [K, N]: the instance each step was taken in
    final_steps: Tensor  # int32 [K, N]: the episode's steps up to each step, before its autoreset
    final_return: Tensor  # float32 [K, N]: the sum of the episode's rewards up to each step, before its autoreset
    cost: Optional[Tensor]  # float32 [K, N]: the cost of each step's action (costs=True, else None)
    final_cost: Optional[Tensor]  # float32 [K, N]: the sum of the episode's costs up to each step (likewise)
    count: Tensor  # int32 [K, N]: successors after each step
    states: Tensor
    task_ids: Tensor
    goal_pos: Tensor
    goal_neg: Tensor
    at_goal: Tensor  # bool [K, N]: the observed state after each step is a goal
    obs: Optional[tuple] = None  # the K steps' encoded observations
    final_obs: Optional[tuple] = None  # the K steps' encoded final observations (final=True)
    revisited: Optional[Tensor] = None  # bool [K, N]: false when visit tracking is disabled
    action_schema: Optional[Tensor] = None  # int32 [K, N]: the policy's labels in label mode
    action_binding: Optional[Tensor] = None  # int32 [K, N, L]: their bindings (L: the policy's binding columns)
    obs_actions: Optional[tuple] = None  # the K steps' observation action rows (obs_actions=True)
    action_visited: Optional[tuple] = None  # the K steps' StepResult.action_visited (track_visited, obs_actions)
    initial: Any = None  # the Observation before step 0
    inputs: Optional[dict] = None  # the input providers' arrays [K, N, ...] of the K observations (obs_inputs)
    final_inputs: Optional[dict] = None  # those of the final observations (obs_inputs, final=True)
    extras: Optional[dict] = None  # the policy's extras, {name: [K, N, ...]} (None: it returns none)
    bootstrap: Any = None  # what ``bootstrap`` returned for the observation after the last step
    obs_sizes: Any = None  # int64 [K + 1, 6 + ...]: the observations' size words (obs_capacities; a tuple per domain)
    final_start_ids: Optional[Tensor] = None  # int32 [K, N]: the bank entry each step's episode began from (starts=)
    final_start_length: Optional[Tensor] = None  # int32 [K, N]: that entry's length, as it was then
    drawn: Optional[Tensor] = None  # int32 [K, N]: the drawn outcomes (probabilistic tasks, else None; -1: no move)

    def observed(self, rows: Any = None) -> "Observation":
        """The K observations that the policy acted on (``initial``, then those after steps 0 .. K - 2) as one
        Observation of K * N rows in step order: row ``k * N + i`` is environment i before step k, the row of
        ``action.flatten(0, 1)`` and of every extra. ``rows`` (an int64 tensor of these row numbers, or a slice) takes a
        minibatch, whose cost does not depend on the length of the rollout. ``encoding``, ``actions`` and
        ``action_visited`` are None: encode ``states``, ``task_ids``, the goal masks and ``inputs``, or collate
        ``initial.encoding`` and ``obs[:-1]``. The tensors are new; nothing waits for the device."""
        from ._batched import Observation

        steps, n = self.reward.shape
        if rows is not None:
            rows = _row_numbers(rows, steps * n, self.reward.device)
            initial, first_row, later_row = rows < n, rows.clamp(max=n - 1), (rows - n).clamp(min=0)

        def take(first: Tensor, later: Tensor) -> Tensor:
            if rows is None:
                return torch.cat((first[None], later[:-1])).flatten(0, 1)
            if steps == 1:
                return first[rows]
            where = initial.reshape(initial.shape + (1,) * (first.dim() - 1))
            return torch.where(where, first[first_row], later[:-1].flatten(0, 1)[later_row])

        start = self.initial
        fields = ("states", "task_ids", "count", "goal_pos", "goal_neg", "at_goal")
        return Observation(*(take(getattr(start, name), getattr(self, name)) for name in fields),
                           inputs=None if self.inputs is None else map_arrays(take, start.inputs, self.inputs))


def _row_numbers(rows: Any, total: int, device: torch.device) -> Tensor:
    """The numbers of the rows that ``rows`` (integers, a negative one counting from the end, or a slice) picks of
    ``total`` rows: int64 on ``device``, a number past either end as one of at least ``total``."""
    if isinstance(rows, slice):
        picked = range(total)[rows]
        return torch.arange(len(picked), device=device) * picked.step + picked.start
    rows = to_device("Rollout.observed", "rows", rows, device)
    if rows.dtype == torch.bool or rows.is_floating_point():
        raise ValueError(f"mymyr: observed: rows must be int64 row numbers or a slice, not {_describe(rows)}")
    rows = rows.to(torch.int64)
    return torch.where(rows < -total, total, torch.where(rows < 0, rows + total, rows))


def _collect_tensors(value: Any, out: dict[int, Tensor]) -> None:
    """Adds the tensors of a rollout's outputs to ``out`` (by id): tensors, tuples (named ones too), dicts and
    encoded batches."""
    if isinstance(value, Tensor):
        out.setdefault(id(value), value)
    elif isinstance(value, (tuple, list)):
        for x in value:
            _collect_tensors(x, out)
    elif isinstance(value, Mapping):
        for x in value.values():
            _collect_tensors(x, out)
    elif isinstance(value, DeviceFlatBatch):
        _collect_tensors(vars(value), out)


def _describe(value: Any) -> str:
    if isinstance(value, Tensor):
        return f"a {value.dtype} tensor of shape {list(value.shape)} on {value.device}"
    if isinstance(value, tuple):
        return f"a tuple ({', '.join(_describe(x) for x in value)})"
    return "None" if value is None else type(value).__name__


class _Policy:
    """The policy of a rollout: checks what every call returns, and that the extras (and the columns of label bindings)
    keep the form of the first call."""

    def __init__(self, env: "BatchedEnv", policy: Optional[Callable], what: str) -> None:
        self.env, self.policy, self.what = env, policy, what
        self.form: Optional[dict] = None  # the first call's extras, {name: "dtype [shape]"}
        self.columns: Optional[int] = None  # the first call's binding columns

    def _checked(self, value: Any, name: str, dtype: torch.dtype, columns: bool = False) -> Tensor:
        n, dev = self.env.num_envs, self.env.device
        if (not isinstance(value, Tensor) or value.dtype != dtype or value.device != dev
                or value.dim() != 1 + columns or value.shape[0] != n):
            shape = f"[{n}, L]" if columns else f"[{n}]"
            raise ValueError(f"mymyr: {self.what}: the policy's {name} must be a {dtype} tensor of shape {shape} on "
                             f"{dev}, not {_describe(value)}")
        return value

    def __call__(self, obs: "Observation") -> tuple[Any, dict]:
        """The action, or the labels ``(schema, binding)`` in label mode, and the extras ({} for none)."""
        env, what = self.env, self.what
        action, extras = self.policy(env, obs), {}
        if isinstance(action, tuple) and len(action) == 2 and isinstance(action[1], Mapping):
            action, extras = action
        if env.actions == "label":
            if not isinstance(action, tuple) or len(action) != 2:
                raise ValueError(f"mymyr: {what}: a label mode policy returns (schema, binding), or ((schema, "
                                 f"binding), extras) with a dict of extras, not {_describe(action)}")
            schema = self._checked(action[0], "schema", torch.int32)
            binding = self._checked(action[1], "binding", torch.int32, columns=True)
            columns = binding.shape[1]
            if self.columns is None:
                if columns < env.label_width:
                    raise ValueError(f"mymyr: {what}: the policy's binding must have at least the {env.label_width} "
                                     f"columns of the largest schema arity, not {columns}")
                self.columns = columns
            elif columns != self.columns:
                raise ValueError(f"mymyr: {what}: the policy's binding must keep its columns: {self.columns} at the "
                                 f"first call, then {columns}")
            action = (schema, binding)
        elif isinstance(action, tuple):
            raise ValueError(f"mymyr: {what}: the policy returns its action, or (action, extras) with a dict of "
                             f"extras, not {_describe(action)}")
        else:
            action = self._checked(action, "action", torch.int64)
        for name, value in extras.items():
            if not isinstance(value, Tensor) or value.device != env.device or value.shape[:1] != (env.num_envs,):
                raise ValueError(f"mymyr: {what}: the policy's extra {name!r} must be a tensor of shape "
                                 f"[{env.num_envs}, ...] on {env.device}, not {_describe(value)}")
        form = {name: f"{value.dtype} {list(value.shape)}" for name, value in extras.items()}
        if self.form is None:
            self.form = form
        elif form != self.form:
            raise ValueError(f"mymyr: {what}: the policy's extras must keep their keys, shapes and dtypes: {self.form} "
                             f"at the first call, then {form}")
        return action, dict(extras)


def _bootstrapped(env: "BatchedEnv", bootstrap: Callable, obs: "Observation", what: str) -> Any:
    """Copies of the tensors that ``bootstrap`` returns (they may be the environments' own)."""
    value = bootstrap(env, obs)
    found: dict[int, Tensor] = {}
    _collect_tensors(value, found)
    if not found:
        raise ValueError(f"mymyr: {what}: bootstrap must return a tensor, or a dict or tuple of tensors, not "
                         f"{_describe(value)}")
    return map_arrays(Tensor.clone, value)


class _InputStack:
    """The K steps' copies [K, N, ...] of the input providers' arrays (``views``: live buffers at fixed addresses, an
    array that appears twice stacked once)."""

    def __init__(self, steps: int, views: dict) -> None:
        stacks: dict[int, tuple[Tensor, Tensor]] = {}

        def stack(live: Tensor) -> Tensor:
            if id(live) not in stacks:
                stacks[id(live)] = (live, live.new_empty((steps, *live.shape)))
            return stacks[id(live)][1]

        self.arrays = map_arrays(stack, views)
        self._stacks = list(stacks.values())

    def store(self, k: int) -> dict:
        """Copies the live arrays as step k's; returns those slices."""
        for live, stack in self._stacks:
            stack[k].copy_(live)
        return map_arrays(lambda stack: stack[k], self.arrays)


class _SizeStack:
    """The size words [count, W] of a rollout's observations, for each batch of an observation with capacities: zero for
    an observation that is not encoded."""

    def __init__(self, count: int, observer: Any) -> None:
        self.observer = observer
        self._stacks = () if observer is None else tuple(
            torch.zeros((count, width), dtype=torch.int64, device=observer.device) for width in observer.size_widths)

    def store(self, k: int, encoding: Any) -> None:
        if encoding is not None and self._stacks:
            for stack, words in zip(self._stacks, self.observer.size_words(encoding), strict=True):
                stack[k].copy_(words)

    @property
    def arrays(self) -> Any:
        """A tensor, over a suite of several domains a tuple of them; None without capacities."""
        if not self._stacks:
            return None
        return self._stacks if self.observer.suite is not None else self._stacks[0]


def _run(env: "BatchedEnv", steps: int, policy: _Policy, next_ids: Optional[Tensor], final: bool, record_obs: bool,
         bootstrap: Optional[Callable]) -> tuple[Rollout, list[Tensor]]:
    """``steps`` times the policy and the step, on torch's current stream. The steps write into slices of the stacked
    outputs, and a state is encoded only for the policy, the bootstrap or the recording: once. Returns the rollout and
    the environments' tensors that the steps wrote in place."""
    from ._batched import _STACKED, _WRITTEN, Observation, StepResult

    K, n, dev = steps, env.num_envs, env.device
    if not (env.multi or env.num_starts):
        next_ids = None  # a table of one: every instance is 0
    acting, labels = policy.policy is not None, env.actions == "label"
    observer, providers = env._observer, env._inputs

    def stacked(dtype: torch.dtype, *shape: int) -> Tensor:
        return torch.empty((K, *shape), dtype=dtype, device=dev)

    words, goal_words = env.states.dtype, env.words if env.goals else 0
    out = StepResult(
        stacked(torch.float32, n), *(stacked(torch.bool, n) for _ in range(4)), stacked(torch.int32, n),
        stacked(torch.int32, n, env.label_width), stacked(words, n if final else 0, env.row_words),
        stacked(torch.uint8, n), stacked(torch.int32, n), stacked(torch.int32, n), stacked(torch.float32, n),
        *(stacked(torch.float32, n) if env.costs else None for _ in range(2)),
        stacked(torch.int32, n), stacked(words, n, env.row_words), stacked(torch.int32, n),
        stacked(words, n, goal_words), stacked(words, n, goal_words), stacked(torch.bool, n),
        revisited=torch.zeros((K, n), dtype=torch.bool, device=dev),
        final_start_ids=stacked(torch.int32, n) if env.num_starts else None,
        final_start_length=stacked(torch.int32, n) if env.num_starts else None,
        drawn=stacked(torch.int32, n) if env.probabilistic else None,
    )  # fmt: skip
    inputs = None if providers is None else _InputStack(K, providers.arrays(False))
    final_inputs = None
    if final and providers is not None:  # without autoreset the final observation is the next one
        final_inputs = _InputStack(K, providers.arrays(False, final=True)) if env._autoreset else inputs
    actions = schemas = bindings = None
    extras: dict[Any, Tensor] = {}
    encodings, finals, rows, visited = [], [], [], []
    sizes = _SizeStack(K + 1, observer)

    obs = env._observation(True, encode=record_obs or acting)
    sizes.store(0, obs.encoding)
    initial = obs if record_obs else obs._replace(encoding=None, actions=None, action_visited=None)
    for k in range(K):
        action = None
        if acting:
            action, extra = policy(obs)
            if k == 0:
                extras = {name: value.new_empty((K, *value.shape)) for name, value in extra.items()}
                if labels:
                    schemas, bindings = stacked(torch.int32, n), stacked(torch.int32, *action[1].shape)
                else:
                    actions = stacked(torch.int64, n)
            if labels:
                action = (schemas[k].copy_(action[0]), bindings[k].copy_(action[1]))
            else:
                action = actions[k].copy_(action)
            for name, value in extra.items():
                extras[name][k].copy_(value)
            del extra
        obs = None  # an encoding that is not recorded is freed before the next one is made
        step = StepResult(*(None if x is None else x[k] for x in out[:_STACKED]), revisited=out.revisited[k],
                          final_start_ids=out.final_start_ids[k] if env.num_starts else None,
                          final_start_length=out.final_start_length[k] if env.num_starts else None,
                          drawn=out.drawn[k] if env.probabilistic else None)
        if k == 0:  # the slices of the later steps are like these
            written = (*step[:_WRITTEN], step.final_start_ids, step.final_start_length, step.drawn)
            check_step_outputs(env.handle, env.states, final, env.costs, env.num_starts > 0,
                               tuple(x for x in written if x is not None))
        ids = next_ids if next_ids is None or next_ids.dim() == 1 else next_ids[k]
        needed = record_obs or (acting if k + 1 < K else bootstrap is not None)
        encoding, final_encoding, action_rows, action_visited, env_written = env._step_into(
            step, action, ids, final, encode=needed, encode_final=record_obs)
        sizes.store(k + 1, encoding)
        if final_inputs is not None and final_inputs is not inputs:
            final_inputs.store(k)
        obs = Observation(step.states, step.task_ids, step.count, step.goal_pos, step.goal_neg, step.at_goal, encoding,
                          action_rows, action_visited, None if inputs is None else inputs.store(k))
        if record_obs:
            encodings.append(encoding)
            finals.append(final_encoding)
            rows.append(action_rows)
            visited.append(action_visited)
        del encoding, final_encoding, action_rows, action_visited
    recorded = observer is not None and record_obs
    return Rollout(
        actions, *out[:_STACKED], tuple(encodings) if recorded else None, tuple(finals) if recorded and final else None,
        out.revisited, schemas, bindings, tuple(rows) if recorded and observer.actions else None,
        tuple(visited) if recorded and visited[0] is not None else None, initial,
        None if inputs is None else inputs.arrays, None if final_inputs is None else final_inputs.arrays,
        extras or None, None if bootstrap is None else _bootstrapped(env, bootstrap, obs, policy.what), sizes.arrays,
        out.final_start_ids, out.final_start_length, out.drawn,
    ), env_written  # fmt: skip


def _check(env: "BatchedEnv", steps: int, policy: Optional[Callable], what: str) -> None:
    if steps <= 0:
        raise ValueError(f"mymyr: {what}: steps must be positive, not {steps}")
    if env.actions == "label" and policy is None:
        raise ValueError(f"mymyr: {what}: label mode has no random policy; pass a policy returning (schema, binding)")


def rollout(env: "BatchedEnv", steps: int, policy: Optional[Callable], next_task_ids: Any, final: bool,
            record_obs: bool, bootstrap: Optional[Callable], next_start_ids: Any = None) -> Rollout:
    """The body of :meth:`BatchedEnv.rollout`."""
    from ._batched import _task_ids

    steps = int(steps)
    _check(env, steps, policy, "rollout")
    next_ids, name = env._named("BatchedEnv.rollout", next_task_ids, next_start_ids, "next_task_ids", "next_start_ids")
    if next_ids is not None:
        ids, n = as_tensor(next_ids), env.num_envs
        if tuple(ids.shape) not in ((n,), (steps, n)):
            raise ValueError(f"mymyr: rollout: {name} must have shape [{n}] or [{steps}, {n}], not {list(ids.shape)}")
        # host ids are checked before the first step
        next_ids = _task_ids(env.core, "BatchedEnv.rollout", ids, None, ids.numel(), env.device, name,
                             starts=env.num_starts > 0).reshape(ids.shape)
    waits: Any = contextlib.nullcontext()
    if env._exact_observations() and (record_obs or policy is not None or bootstrap is not None):
        waits = wait_scope("BatchedEnv.rollout", "the sizes of its observations, without obs_capacities")
    with waits, torch.no_grad():
        return _run(env, steps, _Policy(env, policy, "rollout"), next_ids, bool(final), bool(record_obs),
                    bootstrap)[0]


def _distinct(tensor: Tensor) -> Tensor:
    """The elements of ``tensor`` once each: a view with length 1 along every dimension that an expansion repeats."""
    for dim, (size, stride) in enumerate(zip(tensor.shape, tensor.stride(), strict=True)):
        if stride == 0 and size > 1:
            tensor = tensor.narrow(dim, 0, 1)
    return tensor


def _warm_up(env: "BatchedEnv", policy: _Policy, bootstrap: Optional[Callable]) -> None:
    """What a capture needs done before it, on torch's current stream: the device contexts and workspaces of the
    observation encoders, and two calls of the policy and the bootstrap with the current observation (lazy
    initializations such as cuBLAS handles). Leaves every tensor of the environments (the input providers' and an
    external input's included) and torch's random number generators as they are, whatever these calls did to them."""
    saved = env.snapshot()
    held: dict[int, Tensor] = {}  # what a snapshot leaves out: the instance weights and the arrays of external inputs
    if env._thresholds is not None:
        held[id(env._thresholds)] = env._thresholds
    if env._inputs is not None:
        external = [a.provider.value for a in env.input_attachments if isinstance(a.provider, ExternalInput)]
        _collect_tensors(external, held)
    # an external input's array may repeat rows (Tensor.expand), which only their own elements can be copied into
    kept = [(t, t.clone()) for t in map(_distinct, held.values())]
    try:
        with torch.random.fork_rng(devices=[env.device.index], device_type="cuda"):
            if env._observer is not None:
                env._observer.warm(env.num_envs)
            if policy.policy is None and bootstrap is None:
                return
            obs = env.observation()
            for _ in range(2):
                if policy.policy is not None:
                    policy(obs)
                if bootstrap is not None:
                    _bootstrapped(env, bootstrap, obs, policy.what)
    finally:
        env.restore(saved)
        for tensor, values in kept:
            tensor.copy_(values)


class CapturedRollout:
    """``steps`` steps of a device :class:`BatchedEnv` with a policy captured into one CUDA graph
    (``torch.cuda.CUDAGraph``); :meth:`replay` runs them again with a single launch, continuing from the environments'
    current state. Made by :meth:`BatchedEnv.capture`, whose arguments are those of :meth:`BatchedEnv.rollout`.

    A replay equals ``env.rollout`` with the same arguments, byte for byte (states, task ids, steps, draw counters, the
    cache, goals, the input providers' buffers and every output), from whatever the environments' tensors hold when it
    runs: write into ``env.states`` (then :meth:`BatchedEnv.refresh`, eagerly), reset rows or change the seed between
    replays as with eager steps. ``next_task_ids`` (int32 [N] or [K, N] on the environments' device) is read at every
    replay: write the next instances into it between replays. With a bank of starts ``next_start_ids`` is that tensor,
    and :meth:`BatchedEnv.set_starts` between replays changes what they begin from.

    ``policy(env, obs)`` and ``bootstrap(env, obs)`` (see :meth:`BatchedEnv.rollout`) must be capturable: torch
    operations on the device without host synchronization, of fixed shapes. They run twice with the current observation
    on a side stream before the capture to warm up (lazy initializations such as cuBLAS handles). Building a capture
    steps nothing and leaves every tensor of the environments and torch's random number generators as they are; only
    state of the policy's own that its calls change is not put back. The graph reads the policy's parameters where they
    are: an optimizer's in-place updates and ``load_state_dict`` act on the next replay, a parameter replaced by another
    tensor does not. Python values and branches (an exploration rate, a training flag) are those of the capture in every
    replay: keep a value that changes in a tensor on the device and write it in place between replays.

    Needs a device environment whose calls can be captured (``env.capturable``: the fast path) and, with an observation
    encoder, ``obs_capacities``. The graph keeps pointers into the environments' tensors and its scratch: it holds the
    BatchedEnv, whose tensors must not be replaced (assign into them in place), the policy and the bootstrap. The graph
    owns its expansion workspaces until its last replay completes. Two instantiations of one capture share its
    workspace, so do not launch them concurrently. ``pool`` shares a memory pool with other graphs
    (``torch.cuda.graph``).

    Making one waits for all work on the device (``torch.cuda.graph`` synchronizes it); a replay waits for nothing.
    """

    def __init__(
        self,
        env: "BatchedEnv",
        steps: int,
        policy: Optional[Callable[["BatchedEnv", "Observation"], Any]] = None,
        *,
        next_task_ids: Optional[Tensor] = None,
        final: bool = False,
        record_obs: bool = True,
        bootstrap: Optional[Callable[["BatchedEnv", "Observation"], Any]] = None,
        pool: Any = None,
        next_start_ids: Optional[Tensor] = None,
    ) -> None:
        steps = int(steps)
        if env.device.type != "cuda":
            raise ValueError("mymyr: capture: CUDA graphs capture device environments and this BatchedEnv runs on the "
                             "CPU; its rollout() runs the same steps")
        why = env.core.capture_unsupported
        if why:
            raise ValueError(f"mymyr: capture: the steps of this BatchedEnv cannot be captured into a CUDA graph: "
                             f"{why}")
        _check(env, steps, policy, "capture")
        if env._observer is not None and env._observer.capacities is None:
            raise ValueError("mymyr: capture: a captured rollout encodes observations at fixed sizes: construct the "
                             "BatchedEnv with obs_capacities")
        next_ids, name = env._named("BatchedEnv.capture", next_task_ids, next_start_ids, "next_task_ids",
                                    "next_start_ids")
        if next_ids is not None:
            n = env.num_envs
            if (not isinstance(next_ids, Tensor) or next_ids.dtype != torch.int32 or next_ids.device != env.device
                    or tuple(next_ids.shape) not in ((n,), (steps, n))):
                raise ValueError(f"mymyr: capture: {name} must be a torch.int32 tensor of shape [{n}] or "
                                 f"[{steps}, {n}] on {env.device}, not {_describe(next_ids)}")
        host_wait("BatchedEnv.capture", "a CUDA graph capture begins with an idle device")
        self.env = env
        self.steps = steps
        self.policy = policy
        self.next_task_ids = next_task_ids
        self.next_start_ids = next_start_ids
        self.final = bool(final)
        self.record_obs = bool(record_obs)
        self.bootstrap = bootstrap
        dev = env.device
        calls = _Policy(env, policy, "capture")
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            try:
                with torch.cuda.stream(side):
                    _warm_up(env, calls, bootstrap)
            finally:
                torch.cuda.current_stream(dev).wait_stream(side)
            # Under a caller's autocast the graph must cast the weights itself, at every replay: neither use the casts
            # cached by the warm-up nor leave its own, which a replay overwrites, to the calls after it.
            torch.clear_autocast_cache()
            try:
                # thread_local: CUDA work that the process's other threads (a JAX runtime, a data loader) do meanwhile
                # on their own streams cannot invalidate the capture; this thread's calls are still checked
                # (dev is made current: torch.cuda.graph synchronizes the current device)
                with torch.cuda.device(dev), torch.cuda.graph(self.graph, pool=pool, stream=side,
                                                              capture_error_mode="thread_local"):
                    self._result, env_written = _run(env, steps, calls, next_ids, self.final, self.record_obs,
                                                     bootstrap)
            finally:
                torch.clear_autocast_cache()
        written: dict[int, Tensor] = {id(x): x for x in env_written}
        _collect_tensors(self._result, written)
        self._written = list(written.values())

    @property
    def result(self) -> Rollout:
        """The outputs of the last replay (the capture itself ran nothing)."""
        return self._result

    def replay(self) -> Rollout:
        """Runs the K captured steps on torch's current stream of the environments' device; returns :attr:`result`
        (the same tensors every time). Like the eager steps, it gives the tensors it writes in place (the environments'
        and the result's) new autograd versions, so a backward through one of them saved before the replay raises."""
        torch.autograd.graph.increment_version(self._written)
        with torch.cuda.device(self.env.device):
            self.graph.replay()
        return self._result

    def __repr__(self) -> str:
        return f"CapturedRollout(steps={self.steps}, policy={self.policy is not None}, env={self.env!r})"
