"""Evaluating a policy on a set of instances: the record :class:`Evaluation`, the queue of (instance, episode) pairs
that every framework's loop works through, and the NumPy loop over a ``CpuEnvPool``."""

import operator
import time
from collections.abc import Mapping
from typing import Any, Callable, NamedTuple, Optional

import numpy as np

from mymyr._core import Action
from mymyr._core._rl import CpuEnvPool
from mymyr.rl._episodes import Outcome

__all__ = ["Evaluation", "PoolObservation", "evaluate"]

DEFAULT_ENVS = 1024  # num_envs=None: one environment per pair, at most these
# the columns of the records [K, N, COLUMNS + label_width] (int32) that the loops write, one row per environment and step
PAIR, OUTCOME, SCHEMA, STEPS, RETURN, COST, OVERFLOW = range(7)
COLUMNS = 7
_RESERVED = ("autoreset", "sampler", "task_ids")


class PoolObservation(NamedTuple):
    """What a NumPy policy sees (the fields of ``mymyr.rl.torch.Observation``): the state words (uint64 [N, row_words]),
    the instances and successor counts [N], the per-env goal masks ([N, words], or [N, 0] without ``goals=True``),
    whether the state is a goal [N], with an ``observation`` encoder the encoding of the rows, with ``obs_actions`` the
    expansion that its action entities stand for (over a suite one per domain, None for a domain without rows), and the
    input providers' arrays (``obs_inputs``)."""

    states: Any
    task_ids: Any
    count: Any
    goal_pos: Any
    goal_neg: Any
    at_goal: Any
    encoding: Any = None
    actions: Any = None
    action_visited: Any = None
    inputs: Any = None


class Evaluation:
    """The result of :func:`mymyr.rl.evaluate` and its torch and JAX forms: every pair (instance, episode) once.

    ``outcome`` (uint8, :class:`mymyr.rl.Outcome`), ``steps`` (int32), ``returns`` (float32) and ``cost`` (float32, NaN
    with ``costs=False``) are NumPy arrays ``[instances, episodes]``. A solved pair's ``outcome`` is ``Outcome.GOAL``;
    ``steps`` counts the steps of the episode, those of actions that did not move included (:meth:`plan` holds the
    moves). ``seconds`` is the wall time of the evaluation and ``env_steps`` the steps of all episodes together."""

    def __init__(self, table: Any, outcome: np.ndarray, steps: np.ndarray, returns: np.ndarray, cost: np.ndarray,
                 offsets: np.ndarray, schema: np.ndarray, binding: np.ndarray, seconds: float) -> None:
        self.table = table
        self.outcome, self.steps, self.returns, self.cost = outcome, steps, returns, cost
        self._offsets, self._schema, self._binding = offsets, schema, binding
        self.seconds = float(seconds)

    @property
    def num_instances(self) -> int:
        return self.outcome.shape[0]

    @property
    def episodes(self) -> int:
        return self.outcome.shape[1]

    @property
    def env_steps(self) -> int:
        return int(self.steps.sum(dtype=np.int64))

    @property
    def coverage(self) -> float:
        """The fraction of the pairs that ended in a goal."""
        return float((self.outcome == Outcome.GOAL).mean())

    @property
    def solved(self) -> np.ndarray:
        """bool [instances]: whether at least one episode of the instance ended in a goal."""
        return (self.outcome == Outcome.GOAL).any(1)

    def plan(self, instance: int, episode: int = 0) -> list[Action]:
        """The actions of one episode that moved, in order: the plan, if the pair is solved."""
        i, e = operator.index(instance), operator.index(episode)
        if not (0 <= i < self.num_instances and 0 <= e < self.episodes):
            raise IndexError(f"mymyr: Evaluation.plan: pair ({i}, {e}) is outside [{self.num_instances}, "
                             f"{self.episodes}]")
        pair = i * self.episodes + e
        task = self.table.tasks[i]
        return [task.action(int(self._schema[m]), [int(o) for o in self._binding[m] if o >= 0])
                for m in range(int(self._offsets[pair]), int(self._offsets[pair + 1]))]

    def validate(self) -> None:
        """Replays the plan of every solved pair with :func:`mymyr.search.validate_plan`; ValueError if one is not valid
        or costs something else than ``cost`` says (to float32 precision)."""
        from mymyr import search

        for i, e in np.argwhere(self.outcome == Outcome.GOAL):
            check = search.validate_plan(self.table.tasks[int(i)], self.plan(i, e))
            if not check:
                raise ValueError(f"mymyr: Evaluation.validate: the plan of pair ({i}, {e}) is not valid: "
                                 f"{check.message}")
            cost = float(self.cost[i, e])
            if not np.isnan(cost) and not np.isclose(np.float32(check.cost), np.float32(cost), rtol=1e-5, atol=1e-5):
                raise ValueError(f"mymyr: Evaluation.validate: the plan of pair ({i}, {e}) costs {check.cost}, not "
                                 f"{cost}")

    def score(self, reference: Any) -> np.ndarray:
        """The IPC satisficing score per instance, float64 [instances], each in [0, 1]; its sum is the score of the set.

        ``reference`` [instances]: the cost of a known plan per instance, NaN where none is known. The best cost of an
        instance is the smallest of the reference and of the solved episodes. A solved episode scores the best cost
        divided by its own (1 if both are 0), an unsolved one 0, and an instance the mean over its episodes. ValueError
        for negative costs, for a reference of another shape and without costs (``costs=False``)."""
        reference = np.asarray(reference, np.float64)
        if reference.shape != (self.num_instances,):
            raise ValueError(f"mymyr: Evaluation.score: reference must have shape [{self.num_instances}], not "
                             f"{list(reference.shape)}")
        solved = self.outcome == Outcome.GOAL
        cost = np.where(solved, self.cost.astype(np.float64), np.inf)
        if solved.any() and np.isnan(self.cost[solved]).any():
            raise ValueError("mymyr: Evaluation.score needs the costs: evaluate with costs=True")
        if (cost < 0).any() or (reference < 0).any():
            raise ValueError("mymyr: Evaluation.score: costs must not be negative")
        best = np.fmin(np.where(np.isnan(reference), np.inf, reference), cost.min(1))[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(cost <= best, 1.0, best / cost)
        return np.where(solved, share, 0.0).mean(1)

    def as_dict(self) -> dict[str, Any]:
        """The summary for logging, plain Python numbers; means over solved pairs are NaN when none is solved."""
        solved = self.outcome == Outcome.GOAL

        def mean(x: np.ndarray) -> float:
            return float(x[solved].mean(dtype=np.float64)) if solved.any() else float("nan")

        return {
            "instances": self.num_instances, "episodes": self.episodes, "solved_pairs": int(solved.sum()),
            "coverage": self.coverage, "solved_instances": int(self.solved.sum()),
            "dead_ends": int((self.outcome == Outcome.DEAD_END).sum()),
            "step_limits": int((self.outcome == Outcome.STEP_LIMIT).sum()),
            "mean_steps_solved": mean(self.steps), "mean_cost_solved": mean(self.cost),
            "mean_return": float(self.returns.mean(dtype=np.float64)), "env_steps": self.env_steps,
            "seconds": self.seconds,
        }

    def __str__(self) -> str:
        d = self.as_dict()
        return (f"Evaluation of {d['instances']} instances, {d['episodes']} episodes each\n"
                f"  coverage {d['coverage']:.3f} ({d['solved_pairs']} of {d['instances'] * d['episodes']} solved, "
                f"{d['dead_ends']} dead ends, {d['step_limits']} at the step limit)\n"
                f"  solved: {d['mean_steps_solved']:.1f} steps, cost {d['mean_cost_solved']:.1f} on average\n"
                f"  {d['env_steps']} environment steps in {d['seconds']:.2f} s")

    def __repr__(self) -> str:
        return (f"Evaluation(instances={self.num_instances}, episodes={self.episodes}, "
                f"coverage={self.coverage:.3f})")


class Pairs:
    """The pairs (instance, episode) of an evaluation, numbered ``instance * episodes + episode`` and started in that
    order, and the records that the loop brings back to the host."""

    def __init__(self, table: Any, episodes: int, max_steps: Any, num_envs: Optional[int], costs: bool,
                 options: Mapping[str, Any]) -> None:
        from mymyr.rl import TaskSuite, TaskTable, as_table

        self.start = time.perf_counter()
        for name in _RESERVED:
            if name in options:
                raise ValueError(f"mymyr: evaluate: {name} is chosen by evaluate and cannot be given")
        self.table = table if isinstance(table, (TaskSuite, TaskTable)) else as_table(table)
        self.instances = len(self.table)
        self.episodes = operator.index(episodes)
        if self.episodes < 1:
            raise ValueError(f"mymyr: evaluate: episodes must be at least 1, not {self.episodes}")
        limits = None if max_steps is None else np.asarray(max_steps)
        if limits is None or limits.dtype.kind not in "iu" or (limits.size and limits.min() < 1):
            raise ValueError("mymyr: evaluate: max_steps must be a positive int, or one per instance: every episode "
                             "has to end")
        self.count = self.instances * self.episodes
        self.num_envs = min(self.count, DEFAULT_ENVS) if num_envs is None else operator.index(num_envs)
        if self.num_envs < 1:
            raise ValueError(f"mymyr: evaluate: num_envs must be at least 1, not {self.num_envs}")
        self.costs = bool(costs)
        self.instance_of = (np.arange(self.count, dtype=np.int64) // self.episodes).astype(np.int32)
        # the pair of each environment at the start (-1: none) and its instance
        self.first = np.where(np.arange(self.num_envs) < self.count, np.arange(self.num_envs), -1).astype(np.int64)
        self.first_ids = self.instance_of[np.maximum(self.first, 0)]
        self.outcome = np.zeros(self.count, np.uint8)
        self.steps = np.zeros(self.count, np.int32)
        self.returns = np.zeros(self.count, np.float32)
        self.cost = np.full(self.count, 0.0 if self.costs else np.nan, np.float32)
        self.finished = 0
        self._moves: list[tuple] = []

    @property
    def done(self) -> bool:
        return self.finished == self.count

    def add(self, records: np.ndarray) -> None:
        """Takes the records [K, N, COLUMNS + label_width] of K steps, in step order."""
        rows = records.reshape(-1, records.shape[-1])
        rows = rows[rows[:, PAIR] >= 0]
        if rows[:, OVERFLOW].any():
            raise ValueError("mymyr: evaluate: an observation exceeded obs_capacities and was all zero for the policy; "
                             "raise the capacities")
        moved = rows[rows[:, SCHEMA] >= 0]
        self._moves.append((moved[:, PAIR].copy(), moved[:, SCHEMA].copy(), moved[:, COLUMNS:].copy()))
        ended = rows[rows[:, OUTCOME] != 0]
        pair = ended[:, PAIR]
        self.outcome[pair] = ended[:, OUTCOME]
        self.steps[pair] = ended[:, STEPS]
        self.returns[pair] = ended[:, RETURN].view(np.float32) if len(ended) else 0
        if self.costs and len(ended):
            self.cost[pair] = ended[:, COST].view(np.float32)
        self.finished += len(ended)

    def result(self, label_width: int) -> Evaluation:
        pairs = np.concatenate([m[0] for m in self._moves]) if self._moves else np.zeros(0, np.int32)
        schema = np.concatenate([m[1] for m in self._moves]) if self._moves else np.zeros(0, np.int32)
        binding = (np.concatenate([m[2] for m in self._moves]) if self._moves
                   else np.zeros((0, label_width), np.int32))
        order = np.argsort(pairs, kind="stable")  # keeps the step order within a pair
        offsets = np.zeros(self.count + 1, np.int64)
        np.cumsum(np.bincount(pairs, minlength=self.count), out=offsets[1:])
        shape = (self.instances, self.episodes)
        return Evaluation(self.table, self.outcome.reshape(shape), self.steps.reshape(shape),
                          self.returns.reshape(shape), self.cost.reshape(shape), offsets, schema[order],
                          binding[order], time.perf_counter() - self.start)


def _actions(acted: Any, n: int) -> np.ndarray:
    """The actions int64 [N] that a NumPy policy returned (its extras are ignored)."""
    if isinstance(acted, tuple) and len(acted) == 2 and isinstance(acted[1], Mapping):
        acted = acted[0]
    actions = np.asarray(acted)
    if actions.shape != (n,) or actions.dtype.kind not in "iu":
        raise ValueError(f"mymyr: evaluate: the policy's actions must be integers [{n}], not "
                         f"{actions.dtype} {list(actions.shape)}")
    return actions.astype(np.int64)


def evaluate(table: Any, policy: Optional[Callable[[CpuEnvPool, PoolObservation], Any]], *, episodes: int = 1,
             max_steps: Any, num_envs: Optional[int] = None, seed: int = 0, observation: Any = None,
             costs: bool = True, obs_actions: bool = False, obs_drop_noops: bool = False, obs_inputs: Any = None,
             **options: Any) -> Evaluation:
    """Runs ``policy`` on every instance of ``table`` (a Task, TaskTable or TaskSuite) ``episodes`` times, each pair
    exactly once, in ``num_envs`` environments of a :class:`~mymyr.rl.CpuEnvPool`; pairs wait for a free environment.
    Pairs that start in a goal are solved with an empty plan.

    ``policy(pool, obs)`` gets a :class:`PoolObservation` of all environments and returns their actions, int64 [N]
    indices into the successors, or ``(actions, extras)`` (the extras are ignored). ``None`` is the random policy.
    Environments without a pair left still appear in the batch; what the policy returns for them is ignored.
    ``max_steps``: the steps of an episode, one limit or one per instance. ``observation``: an encoder of the table
    (``FlatRelationEncoder``; a ``SuiteEncoder`` over a suite), whose encoding of the rows is ``obs.encoding``, with
    the goal relations from the goal masks of ``goals=True``; ``obs_actions`` adds the actions of the states, and
    ``obs_drop_noops`` leaves out those that change nothing; ``obs_inputs`` attaches input providers. ``costs=False``
    records no costs, for objectives that environments refuse. Further ``options`` are those of ``CpuEnvPool``.

    The results do not depend on ``num_envs`` for a policy without randomness. See
    ``docs/rl.md``, "Evaluating a policy"."""
    from mymyr import rl

    for name in ("actions", "framework", "words", "obs_capacities", "track_visited"):
        if name in options:
            raise ValueError(f"mymyr: evaluate: the NumPy loop does not take {name}; mymyr.rl.torch.evaluate takes the "
                             "options of a BatchedEnv")
    pairs = Pairs(table, episodes, max_steps, num_envs, costs, options)
    table, n = pairs.table, pairs.num_envs
    encoders = None
    if observation is not None:
        if isinstance(observation, (list, tuple)):
            raise ValueError("mymyr: evaluate: give one encoder, over a suite a mymyr.encoding.SuiteEncoder")
        encoders = list(getattr(observation, "encoders", None) or [observation])
    elif obs_actions or obs_drop_noops or obs_inputs is not None:
        raise ValueError("mymyr: obs_actions, obs_drop_noops and obs_inputs need an observation encoder")
    if obs_drop_noops and not obs_actions:
        raise ValueError("mymyr: obs_drop_noops needs obs_actions=True")
    if obs_actions and not options.get("canonical_order", True):
        raise ValueError("mymyr: obs_actions lists the actions in canonical order: leave canonical_order=True")
    words = int(table.words)
    pool = rl.CpuEnvPool(table, n, max_steps=max_steps, seed=seed, costs=costs, autoreset=False, sampler=None,
                         words=words, **options)
    batch = pool.reset(None, pairs.first_ids)
    goals = pool.goals
    columns = ("states", "task_ids", "count", "at_goal") + (("goal_pos", "goal_neg") if goals else ())
    current = {name: np.array(getattr(batch, name)) for name in columns}
    if not goals:
        current["goal_pos"] = current["goal_neg"] = current["states"][:, :0]
    provided = None
    if encoders is not None:
        attachments = rl._inputs.attach(obs_inputs, encoders)
        if attachments:
            provided = rl.HostInputs(attachments, num_envs=n, words=words, label_width=pool.label_width,
                                     autoreset=False, encoders=encoders, numeric_words=table.numeric_words)
            provided.reset(batch)
    goal_relations = goals and encoders is not None and any(e.reads_goals for e in encoders)

    def observe() -> PoolObservation:
        obs = {name: current[name].copy() for name in current}
        encoding = expansion = inputs = None
        if encoders is not None:
            given: dict[str, Any] = {}
            if provided is not None:
                inputs = provided.arrays()
                given = rl.encode_inputs(observation, inputs)
            if goal_relations:
                given["goals"] = (obs["goal_pos"], obs["goal_neg"])
            if obs_actions:
                expand_options = dict(drop_noops=obs_drop_noops, witness_pruning=pool.witness_pruning)
                if hasattr(observation, "encoders"):
                    given.update(actions=True, **expand_options)
                else:
                    expansion = rl.expand(table, obs["states"], obs["task_ids"], hashes=True, noops=True,
                                          **expand_options)
                    given["actions"] = expansion
            encoding = observation.encode(obs["states"], obs["task_ids"], **given)
            if obs_actions and hasattr(observation, "encoders"):  # one expansion per domain, None without rows
                expansion = tuple(encoding.expansions.get(d) for d in range(len(encoders)))
        return PoolObservation(**obs, encoding=encoding, actions=expansion, inputs=inputs)

    pair, waiting = pairs.first.copy(), min(n, pairs.count)
    record = np.empty((1, n, COLUMNS + pool.label_width), np.int32)
    while not pairs.done:
        action = None
        if policy is not None:
            action = _actions(policy(pool, observe()), n)
        step = pool.step(None, action)
        if provided is not None:
            provided.step(step)
        outcome = np.array(step.outcome)
        row = record[0]
        row[:, PAIR] = pair
        row[:, OUTCOME] = outcome
        row[:, SCHEMA] = step.schema
        row[:, STEPS] = step.final_steps
        row[:, RETURN] = np.asarray(step.final_return, np.float32).view(np.int32)
        row[:, COST] = np.asarray(step.final_cost, np.float32).view(np.int32) if costs else 0
        row[:, OVERFLOW] = 0
        row[:, COLUMNS:] = step.binding
        pairs.add(record)
        for name in columns:
            current[name][...] = getattr(step, name)
        # ended environments take the next pairs, in environment order
        ended = np.flatnonzero((outcome != 0) & (pair >= 0))
        pair[ended] = -1
        fresh = ended[: max(pairs.count - waiting, 0)]
        if len(fresh):
            pair[fresh] = np.arange(waiting, waiting + len(fresh))
            waiting += len(fresh)
            batch = pool.reset(fresh, pairs.instance_of[pair[fresh]])
            if provided is not None:
                provided.reset(batch)
            for name in columns:
                current[name][fresh] = getattr(batch, name)
    return pairs.result(pool.label_width)
