"""CapturedRollout: K steps of a BatchedEnv (and its policy) captured into one CUDA graph."""

from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional

import torch
from torch import Tensor

from mymyr._waits import host_wait
from mymyr.encoding._device import DeviceFlatBatch

if TYPE_CHECKING:
    from ._batched import BatchedEnv

__all__ = ["CapturedRollout", "Rollout"]


class Rollout(NamedTuple):
    """The outputs of a captured rollout's K steps, stacked over the steps ([K, N, ...] on the environments' device;
    the same tensors after every replay, overwritten by the next one).

    With an observation encoder, ``obs`` holds the K steps' encoded observations (step k's ``StepResult.obs``: a batch,
    or a ``SuiteObservation`` over a suite of several domains) and ``final_obs`` those of the reached states before the
    autoreset (with ``final=True``), each the same arrays after every replay. ``mymyr.encoding.collate(rollout.obs)``
    concatenates them into one batch of the K * N rows in step order (over a suite: per domain,
    ``collate([o.batches[d] for o in rollout.obs])``). With ``obs_actions``, ``obs_actions`` holds step k's
    ``StepResult.actions``: the expansion rows of the action entities of ``obs[k]``, and with visited tables
    ``action_visited`` step k's ``StepResult.action_visited``."""

    action: Optional[Tensor]  # int64 [K, N]: the policy's actions (None: the random policy, or label mode)
    reward: Tensor  # float32 [K, N]
    terminated: Tensor  # bool [K, N]
    truncated: Tensor  # bool [K, N]
    goal: Tensor  # bool [K, N]
    invalid: Tensor  # bool [K, N]
    schema: Tensor  # int32 [K, N]
    binding: Tensor  # int32 [K, N, label_width]
    final_states: Tensor  # int64 [K, N, row_words] with final=True, else [K, 0, row_words]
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


def _collect_tensors(value: Any, out: dict[int, Tensor]) -> None:
    """Adds the tensors of a rollout's outputs to ``out`` (by id): tensors, tuples (named ones too), dicts and
    encoded batches."""
    if isinstance(value, Tensor):
        out.setdefault(id(value), value)
    elif isinstance(value, (tuple, list)):
        for x in value:
            _collect_tensors(x, out)
    elif isinstance(value, dict):
        for x in value.values():
            _collect_tensors(x, out)
    elif isinstance(value, DeviceFlatBatch):
        _collect_tensors(vars(value), out)


class CapturedRollout:
    """``steps`` steps of a device :class:`BatchedEnv` captured into one CUDA graph (``torch.cuda.CUDAGraph``);
    :meth:`replay` runs them again with a single launch, continuing from the environments' current state.

    Step k of the graph is ``env.step(policy(env), next_task_ids=next_task_ids, final=final)`` (``policy=None``: the
    random policy, ``env.step(None)``). A replay equals these calls made eagerly, byte for byte (states, task ids,
    steps, draw counters, the cache, goals and every output), from whatever the environments' tensors hold when it
    runs: write into ``env.states`` (then :meth:`BatchedEnv.refresh`, eagerly), reset rows or change the seed between
    replays as with eager steps. ``policy(env) -> action`` [N] int64 must be capturable: torch operations on the
    device without host synchronization (a network over ``env.states``, a sampler over ``env.random_actions()``); it
    runs twice on a side stream before the capture to warm up (lazy initializations such as cuBLAS handles), without
    stepping. ``next_task_ids`` [N] int32 is read at every replay: write the next instances into it between replays.
    In label mode (``actions="label"``) the policy returns the labels, ``(schema int32 [N], binding int32 [N, L])``,
    and is required; the rollout keeps them in ``action_schema`` and ``action_binding``.

    Needs a device environment whose calls can be captured (``env.capturable``: the fast path). The graph keeps
    pointers into the environments' tensors and its scratch: it holds the BatchedEnv, whose tensors must not be
    replaced (assign into them in place). The graph owns its expansion workspaces until its last replay completes.
    Two instantiations of one capture share its workspace, so do not launch them concurrently.
    ``pool`` shares a memory pool with other graphs (``torch.cuda.graph``).

    Making one waits for all work on the device (``torch.cuda.graph`` synchronizes it); a replay waits for nothing.
    """

    def __init__(
        self,
        env: "BatchedEnv",
        steps: int,
        policy: Optional[Callable[["BatchedEnv"], Tensor]] = None,
        *,
        next_task_ids: Optional[Tensor] = None,
        final: bool = False,
        pool: Any = None,
    ) -> None:
        if env.device.type != "cuda":
            raise ValueError("mymyr: CUDA graphs capture device environments; this BatchedEnv runs on the CPU")
        why = env.core.capture_unsupported
        if why:
            raise ValueError(f"mymyr: this BatchedEnv's steps cannot be captured into a CUDA graph: {why}")
        if steps <= 0:
            raise ValueError("mymyr: a captured rollout needs steps > 0")
        labels = env.actions == "label"
        if labels and policy is None:
            raise ValueError("mymyr: label mode has no random policy; pass a policy returning (schema, binding)")
        observer = env._observer
        if observer is not None and observer.capacities is None:
            raise ValueError("mymyr: a captured rollout encodes observations at fixed sizes: construct the BatchedEnv "
                             "with obs_capacities")
        if next_task_ids is not None:
            n = env.num_envs
            if next_task_ids.dtype != torch.int32 or next_task_ids.device != env.device or tuple(next_task_ids.shape) != (n,):
                raise ValueError(f"mymyr: next_task_ids must be an int32 tensor of shape [{n}] on {env.device}")
        host_wait("BatchedEnv.capture", "a CUDA graph capture begins with an idle device")
        self.env = env
        self.steps = int(steps)
        self.policy = policy
        self.next_task_ids = next_task_ids
        self.final = bool(final)
        dev = env.device
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            if policy is not None:
                for _ in range(2):
                    policy(env)
            if observer is not None:
                observer.warm(env.num_envs)
        torch.cuda.current_stream(dev).wait_stream(side)
        from ._batched import StepResult

        self.graph = torch.cuda.CUDAGraph()
        K, n = self.steps, env.num_envs
        obs, final_obs, obs_actions, visited = [], [], [], []
        # thread_local: CUDA work that the process's other threads (a JAX runtime, a data loader) do meanwhile on
        # their own streams cannot invalidate the capture; this thread's calls are still checked
        with torch.cuda.graph(self.graph, pool=pool, stream=side, capture_error_mode="thread_local"):
            # the steps write into slices of the stacked outputs (no stacking copies)
            b = torch.empty((K, n), dtype=torch.bool, device=dev)
            rows = n if final else 0
            out = StepResult(
                torch.empty((K, n), dtype=torch.float32, device=dev), b, torch.empty_like(b), torch.empty_like(b),
                torch.empty_like(b), torch.empty((K, n), dtype=torch.int32, device=dev),
                torch.empty((K, n, env.label_width), dtype=torch.int32, device=dev),
                torch.empty((K, rows, env.row_words), dtype=env.states.dtype, device=dev),
                torch.empty((K, n), dtype=torch.int32, device=dev),
                torch.empty((K, n, env.row_words), dtype=env.states.dtype, device=dev),
                torch.empty((K, n), dtype=torch.int32, device=dev),
                torch.empty((K, n, env.words if env.goals else 0), dtype=env.states.dtype, device=dev),
                torch.empty((K, n, env.words if env.goals else 0), dtype=env.states.dtype, device=dev),
                torch.empty_like(b), revisited=torch.zeros_like(b),
            )  # fmt: skip
            actions = None if policy is None or labels else torch.empty((K, n), dtype=torch.int64, device=dev)
            label_schema, label_binding = None, None
            for k in range(K):
                a = None
                if actions is not None:
                    a = actions[k]
                    a.copy_(policy(env).reshape(n))
                elif labels:
                    schema, binding = policy(env)
                    if label_binding is None:
                        label_schema = torch.empty((K, n), dtype=torch.int32, device=dev)
                        label_binding = torch.empty((K, n, binding.shape[-1]), dtype=torch.int32, device=dev)
                    label_schema[k].copy_(schema.reshape(n))
                    label_binding[k].copy_(binding.reshape(n, -1))
                    a = (label_schema[k], label_binding[k])
                step_obs, step_final, step_actions, step_visited, env_written = env._step_into(
                    StepResult(*(x[k] for x in out[:14]), revisited=out.revisited[k]), a, next_task_ids, final
                )
                obs.append(step_obs)
                final_obs.append(step_final)
                obs_actions.append(step_actions)
                visited.append(step_visited)
            self._result = Rollout(actions, *out[:14], tuple(obs) if observer is not None else None,
                                   tuple(final_obs) if observer is not None and final else None, out.revisited,
                                   action_schema=label_schema, action_binding=label_binding, obs_actions=(
                                       tuple(obs_actions) if observer is not None and observer.actions else None),
                                   action_visited=tuple(visited) if visited[0] is not None else None)
        written: dict[int, Tensor] = {id(x): x for x in env_written}
        _collect_tensors(self._result, written)
        self._written = list(written.values())

    @property
    def result(self) -> Rollout:
        """The outputs of the last replay (the capture itself ran nothing)."""
        return self._result

    def replay(self) -> Rollout:
        """Runs the K captured steps on torch's current stream; returns :attr:`result` (the same tensors every time).
        Like the eager steps, it gives the tensors it writes in place (the environments' and the result's) new
        autograd versions, so a backward through one of them saved before the replay raises."""
        torch.autograd.graph.increment_version(self._written)
        self.graph.replay()
        return self._result

    def __repr__(self) -> str:
        return f"CapturedRollout(steps={self.steps}, policy={self.policy is not None}, env={self.env!r})"

