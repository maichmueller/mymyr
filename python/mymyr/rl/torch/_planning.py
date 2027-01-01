"""PlanningEnv: the TorchRL environment over a :class:`~mymyr.rl.torch.BatchedEnv` (needs torchrl and tensordict)."""

from contextlib import nullcontext
from typing import Any, Optional, Union

import torch
from numpy.typing import ArrayLike
from tensordict import TensorDict, TensorDictBase
from torchrl.data import Categorical, Composite, Unbounded
from torchrl.envs import EnvBase

from mymyr._waits import capturing_on, host_wait, to_device, wait_scope

from . import _ops, _state
from ._batched import BatchedEnv

__all__ = ["PlanningEnv"]


class PlanningEnv(EnvBase):
    """N planning environments over a TaskSuite or a TaskTable (or a Task) as a TorchRL environment (batch_size [N]).

    Observation: ``state`` [N, row_words] int64 (the state words), ``task_id`` [N] int64 (the env's instance) and
    ``count`` [N] int64 (its successors); ``steps`` [N] int64 and ``episode_return`` [N] float32 (the episode's steps
    and the sum of its rewards) and ``outcome`` [N] uint8 (how the last step ended the episode,
    :class:`mymyr.rl.Outcome`; 0: it did not), and with ``costs=True`` ``cost`` and ``episode_cost`` [N] float32 (the
    cost of the last step's action and the sum of the episode's), all 0 in the rows that a reset starts; with
    ``track_visited`` also ``revisited`` [N] bool (the last step reached a state that the episode had visited; the
    tables are ``batched.visited``); with ``max_actions=K`` also ``action_mask`` [N, K] bool (successor k exists); with
    ``goals=True`` also ``goal_pos`` / ``goal_neg`` [N, words] int64 (the env's goal as word masks: its instance's goal
    after a reset, or the one given; the step's goal test is then the mask test). TorchRL resets in a call of its own,
    so in ``td["next"]`` the instance, the steps and the return are those of the episode that the step belongs to.

    Action: ``action`` [N] int64, an index into the state's successors in canonical order (schema, then binding; in the
    order of the generation with ``canonical_order=False``), Categorical(K) with ``max_actions=K`` (successors past K
    are out of reach), otherwise unbounded (an index outside [0, count) does not move).

    Reward [N, 1] float32: step_reward, plus goal_reward on reaching a goal, plus dead_end_reward on reaching (or being
    stuck in) a dead end. ``terminated`` = goal or dead end (``dead_end_terminal``), ``truncated`` = max_steps reached
    (one limit, or one per instance; None: never), ``done`` = either.

    Finished environments are reset by TorchRL (``_reset`` masks); the reset tensordict may carry ``next_task_id`` [N]
    (curriculum: the instances the reset rows restart in) and, with goals, ``next_goal_pos`` / ``next_goal_neg``.
    Explicit reset kwargs also accept ``goal_pos`` / ``goal_neg``. Observation goal masks are not reset assignments.
    Every reset waits for the device work and raises the device environment's errors (``BatchedEnv.check_errors``: a
    ``task_id`` outside the table, states written into ``batched`` without ``refresh``).

    With ``starts=B`` (and ``goals=True``) the environments begin their episodes from a bank of B starts
    (``batched.set_starts``; see :class:`BatchedEnv`): the observation also holds ``start_id`` and ``start_length`` [N]
    int64, the entry the episode began from and its length, the reset tensordict may carry ``next_start_id`` [N] in
    place of ``next_task_id``, and reset takes ``start_ids`` in place of ``task_ids``.

    ``device``: ``"cpu"`` runs the host environments (any table, numeric ones included; ``threads`` splits a batch),
    ``"cuda[:i]"`` the device ones, including numeric tables, with identical trajectories for the same actions; None:
    torch's default device.

    Random actions (:meth:`rand_action`, used by ``rollout`` without a policy) are the environments' counter-based
    random policy (the seed of ``set_seed``, env id, draw counter) through the custom op ``mymyr::random_actions``:
    uniform over the current successors (the first ``max_actions`` of them), so a rollout without a policy equals
    ``BatchedEnv.step(None)`` and the host, device and JAX environments for the same seed, on any device and batch
    split.

    A TaskSuite, a TaskTable and a Task pickle, so ``ParallelEnv`` and collectors can build PlanningEnvs in
    subprocesses. Over a suite, ``task_id`` is global (``mymyr.rl.task_domains`` gives the rows' domains).

    Saving: ``state_dict()`` and ``load_state_dict()`` of the module hold the environments' state
    (``BatchedEnv.state_dict``), also as a part of another module. A ``TransformedEnv`` saves its transforms only: save
    ``env.base_env.state_dict()`` beside it. ``batched.snapshot()`` and ``batched.restore()`` branch. After either,
    :meth:`observe` gives the TensorDict that a rollout goes on from:
    ``env.rollout(100, auto_reset=False, tensordict=env.observe())``.

    CUDA graphs: on a device environment whose steps can be captured (``batched.capturable``: the fast path), a step
    replays a CUDA graph of the environment step and the observation (captured at the first step, which waits for the
    device; ``graph=False``: eager steps), then copies its outputs into the step's TensorDict: the same tensors, with a
    fraction of the host's launch work (TorchRL's own per-step work stays). The graph reads the environments' tensors in
    place, so resets, ``set_seed`` and writes into ``batched``'s tensors between steps apply as with eager steps. Steps
    traced by torch.compile, or captured into an enclosing CUDA graph, are eager.
    """

    def __init__(
        self,
        table: Any,
        num_envs: int,
        *,
        task_ids: Optional[Any] = None,
        sampler: Any = "auto",
        device: Union[str, torch.device, None] = None,
        max_actions: Optional[int] = None,
        goals: bool = False,
        seed: int = 0,
        max_steps: int | ArrayLike | None = None,
        step_reward: float = 0.0,
        goal_reward: float = 1.0,
        dead_end: str = "no_successors",
        dead_end_reward: float = 0.0,
        dead_end_terminal: bool = True,
        canonical_order: bool = True,
        witness_pruning: bool = False,
        path: str = "auto",
        threads: int = 1,
        ctx: Any = None,
        first_env: int = 0,
        graph: bool = True,
        track_visited: bool | int = False,
        costs: bool = False,
        starts: Optional[int] = None,
    ) -> None:
        env = BatchedEnv(
            table, num_envs, task_ids=task_ids, sampler=sampler, device=device, goals=goals, seed=seed,
            max_steps=max_steps, step_reward=step_reward, goal_reward=goal_reward, dead_end=dead_end,
            dead_end_reward=dead_end_reward, dead_end_terminal=dead_end_terminal, autoreset=False,
            canonical_order=canonical_order, witness_pruning=witness_pruning, path=path, threads=threads, ctx=ctx,
            first_env=first_env, track_visited=track_visited, costs=costs, starts=starts,
        )  # fmt: skip
        super().__init__(device=env.device, batch_size=torch.Size([num_envs]), allow_done_after_reset=True)
        self._env = env
        self._K = None if max_actions is None else int(max_actions)
        self._graph_on = bool(graph) and env.capturable
        self._graph: Any = None  # the step's torch.cuda.CUDAGraph, captured at the first step
        self._static: Optional[dict] = None
        n, d = int(num_envs), env.device
        # of the last step, 0 after a reset
        self._outcome = torch.zeros(n, dtype=torch.uint8, device=d)
        self._cost = torch.zeros(n, dtype=torch.float32, device=d) if env.costs else None
        self._revisited = torch.zeros(n, dtype=torch.bool, device=d) if env.visited_capacity else None
        self._drawn = torch.full((n,), -1, dtype=torch.int32, device=d) if env.probabilistic else None
        if self._K is not None and self._K <= 0:
            raise ValueError("mymyr: max_actions must be positive")
        obs = {
            "state": Unbounded(shape=(n, env.row_words), dtype=torch.int64, device=d),
            "task_id": Unbounded(shape=(n,), dtype=torch.int64, device=d),
            "count": Unbounded(shape=(n,), dtype=torch.int64, device=d),
            "steps": Unbounded(shape=(n,), dtype=torch.int64, device=d),
            "episode_return": Unbounded(shape=(n,), dtype=torch.float32, device=d),
            "outcome": Unbounded(shape=(n,), dtype=torch.uint8, device=d),
        }
        if env.num_starts:
            obs["start_id"] = Unbounded(shape=(n,), dtype=torch.int64, device=d)
            obs["start_length"] = Unbounded(shape=(n,), dtype=torch.int64, device=d)
        if env.costs:
            obs["cost"] = Unbounded(shape=(n,), dtype=torch.float32, device=d)
            obs["episode_cost"] = Unbounded(shape=(n,), dtype=torch.float32, device=d)
        if env.probabilistic:
            obs["drawn"] = Unbounded(shape=(n,), dtype=torch.int64, device=d)
        if env.visited_capacity:
            obs["revisited"] = Categorical(n=2, shape=(n,), dtype=torch.bool, device=d)
        if self._K is not None:
            obs["action_mask"] = Categorical(n=2, shape=(n, self._K), dtype=torch.bool, device=d)
        if env.goals:
            obs["goal_pos"] = Unbounded(shape=(n, env.words), dtype=torch.int64, device=d)
            obs["goal_neg"] = Unbounded(shape=(n, env.words), dtype=torch.int64, device=d)
        self.observation_spec = Composite(obs, shape=(n,), device=d)
        if self._K is not None:
            self.action_spec = Categorical(n=self._K, shape=(n,), dtype=torch.int64, device=d)
        else:
            self.action_spec = Unbounded(shape=(n,), dtype=torch.int64, device=d)
        self.reward_spec = Unbounded(shape=(n, 1), dtype=torch.float32, device=d)
        flag = Categorical(n=2, shape=(n, 1), dtype=torch.bool, device=d)
        self.done_spec = Composite(done=flag.clone(), terminated=flag.clone(), truncated=flag.clone(), shape=(n,), device=d)

    @property
    def batched(self) -> BatchedEnv:
        """The underlying :class:`BatchedEnv` (its tensors are the environments' state)."""
        return self._env

    @property
    def env_ids(self) -> torch.Tensor:
        """``batched.env_ids``: the ids of the environments' random streams, int64 [N], ``first_env + i``."""
        return self._env.env_ids

    @property
    def graph(self) -> bool:
        """Whether steps replay a CUDA graph (``graph=True`` on a device environment whose steps can be captured)."""
        return self._graph_on

    def _observation(self, copy: bool = True) -> dict:
        e = self._env
        keep = _ops.owned if copy else (lambda x: x)
        obs = {"state": keep(e.states), "task_id": e.task_ids.to(torch.int64), "count": e.count.to(torch.int64),
               "steps": e.steps.to(torch.int64), "episode_return": keep(e.episode_return),
               "outcome": keep(self._outcome)}
        if e.num_starts:
            obs["start_id"], obs["start_length"] = e.start_ids.to(torch.int64), e.start_length.to(torch.int64)
        if e.costs:
            obs["cost"], obs["episode_cost"] = keep(self._cost), keep(e.episode_cost)
        if self._revisited is not None:
            obs["revisited"] = keep(self._revisited)
        if self._drawn is not None:
            obs["drawn"] = self._drawn.to(torch.int64)
        if self._K is not None:
            obs["action_mask"] = torch.arange(self._K, device=e.device).unsqueeze(0) < e.count.unsqueeze(1)
        if e.goals:
            obs["goal_pos"], obs["goal_neg"] = keep(e.goal_pos), keep(e.goal_neg)
        return obs

    def _outputs(self, action: Any, copy: bool = True) -> dict:
        """The step's outputs: the observation after stepping with ``action``, reward and flags."""
        r = self._env.step(action, final=False, copy=False)
        self._outcome.copy_(r.outcome)
        if self._cost is not None:
            self._cost.copy_(r.cost)
        if self._revisited is not None:
            self._revisited.copy_(r.revisited)
        if self._drawn is not None:
            self._drawn.copy_(r.drawn)
        out = self._observation(copy)
        out.update(
            reward=r.reward.unsqueeze(-1),
            done=(r.terminated | r.truncated).unsqueeze(-1),
            terminated=r.terminated.unsqueeze(-1),
            truncated=r.truncated.unsqueeze(-1),
        )
        return out

    def _capture(self) -> None:
        """Captures the step (an action buffer in, the outputs as the graph's tensors: the environments' tensors
        themselves where the observation is one) into a CUDA graph; the capture runs nothing."""
        host_wait("PlanningEnv.step", "the capture of its CUDA graph, at the first step, begins with an idle device")
        e = self._env
        self._action = torch.zeros(e.num_envs, dtype=torch.int64, device=e.device)
        self._graph = torch.cuda.CUDAGraph()
        # thread_local: CUDA work that the process's other threads (a JAX runtime, a data loader) do meanwhile on
        # their own streams cannot invalidate the capture; this thread's calls are still checked. The device of the
        # environments is made current, which torch.cuda.graph synchronizes, and the capture's stream is one of it
        with torch.cuda.device(e.device), torch.cuda.graph(self._graph, stream=torch.cuda.Stream(e.device),
                                                           capture_error_mode="thread_local"):
            self._static = self._outputs(self._action, copy=False)

    def _reset(self, tensordict: Optional[TensorDictBase] = None, **kwargs: Any) -> TensorDictBase:
        mask = None
        task_ids, start_ids = kwargs.get("task_ids"), kwargs.get("start_ids")
        goal_pos, goal_neg = kwargs.get("goal_pos"), kwargs.get("goal_neg")
        if tensordict is not None:
            keys = tensordict.keys()
            if "_reset" in keys:
                mask = tensordict.get("_reset").reshape(self._env.num_envs)
            if "next_task_id" in keys:
                task_ids = tensordict.get("next_task_id")
            if "next_start_id" in keys:
                start_ids = tensordict.get("next_start_id")
            if "next_goal_pos" in keys or "next_goal_neg" in keys:
                goal_pos, goal_neg = tensordict.get("next_goal_pos"), tensordict.get("next_goal_neg")
        env = self._env
        on_device = env.device.type == "cuda"
        with wait_scope("PlanningEnv.reset", "the errors of the reset") if on_device else nullcontext():
            env.reset(mask, task_ids=task_ids, goal_pos=goal_pos, goal_neg=goal_neg, start_ids=start_ids)
            env.check_errors()  # device errors (task ids outside the table, ...) surface here
        rows = None if mask is None else env._mask("PlanningEnv.reset", mask)
        for name, last in self._last().items():
            none = -1 if name == "drawn" else 0  # no move drew an outcome
            last.fill_(none) if rows is None else last.masked_fill_(rows, none)
        return self._present(torch.zeros_like(env.episode_over))  # the flags of the other rows are the caller's

    def observe(self) -> TensorDictBase:
        """The observation of the environments' present states and their ``done``, ``terminated`` and ``truncated``, as
        a reset returns them, but without a reset: after ``load_state_dict()``, or a ``restore`` or a write of
        ``batched``. ``truncated``: the episode is over in a state that is not terminal. What a step reports
        (``outcome``, ``cost``, ``revisited``) is that of the last one."""
        return self._present(self._env.episode_over)

    def _present(self, over: torch.Tensor) -> TensorDictBase:
        """:meth:`observe` with ``truncated`` where ``over`` in a state that is not terminal."""
        env = self._env
        terminated = _ops.owned(env.at_goal)
        if env.core.dead_end == "no_successors" and env.core.dead_end_terminal:
            terminated = terminated | (env.count == 0)
        truncated = over & ~terminated
        out = self._observation()
        out.update(done=(terminated | truncated).unsqueeze(-1), terminated=terminated.unsqueeze(-1),
                   truncated=truncated.unsqueeze(-1))
        return TensorDict(out, batch_size=self.batch_size, device=self.device)

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        action = tensordict.get("action")
        if self._graph_on and not torch.compiler.is_compiling() and not capturing_on(self._env.device):
            if self._graph is None:
                self._capture()
            self._action.copy_(to_device("PlanningEnv.step", "actions", action.reshape(self._env.num_envs),
                                         self._env.device))
            with torch.cuda.device(self._env.device):  # a replay runs on the current stream of the current device
                self._graph.replay()
            out = {k: v.clone() for k, v in self._static.items()}
        else:
            out = self._outputs(action)
        return TensorDict(out, batch_size=self.batch_size, device=self.device)

    def _set_seed(self, seed: Optional[int]) -> None:
        s = 0 if seed is None else int(seed)
        self._env.set_seed(s)

    def _last(self) -> dict[str, torch.Tensor]:
        """The environment's own tensors by name: what the observations hold of the last step."""
        last = {"outcome": self._outcome, "cost": self._cost, "revisited": self._revisited, "drawn": self._drawn}
        return {name: t for name, t in last.items() if t is not None}

    def get_extra_state(self) -> dict[str, Any]:
        """The environments' part of ``state_dict()``: ``batched.state_dict()`` with what the observation holds of the
        last step (``outcome``, ``cost``, ``revisited``)."""
        return _state.state_dict(self._env, **self._last())

    def set_extra_state(self, state: Any) -> None:
        """Loads :meth:`get_extra_state` (``load_state_dict()`` calls it), as ``batched.load_state_dict``."""
        _state.load_state_dict(self._env, state, "PlanningEnv.load_state_dict", **self._last())

    def rand_action(self, tensordict: Optional[TensorDictBase] = None) -> TensorDictBase:
        """A uniform successor index of each environment's current state (0 where there is none), from the counter-based
        RNG at the environments' draw counters (the choice their random-policy step would make; the custom op
        ``mymyr::random_actions``, so it traces under torch.compile)."""
        action = self._env.random_actions(self._K)
        if tensordict is None:
            return TensorDict({"action": action}, batch_size=self.batch_size, device=self.device)
        tensordict.set("action", action)
        return tensordict

    def close(self, *, raise_if_closed: bool = True) -> None:
        """Drops the captured step graph and its static tensors and closes the BatchedEnv (torchrl's
        ``EnvBase.close``; ``raise_if_closed`` as there)."""
        self._graph = self._static = None
        self._env.close()
        super().close(raise_if_closed=raise_if_closed)
