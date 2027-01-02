"""Evaluating a policy on a set of instances: the record :class:`Evaluation`, the queue of (instance, episode) pairs
that every framework's loop works through, and the NumPy loop over a ``CpuEnvPool``."""

import copy
import operator
import time
from collections.abc import Iterable, Mapping
from typing import Any, Callable, NamedTuple, Optional

import numpy as np

from mymyr._core import Action
from mymyr._core._rl import CpuEnvPool
from mymyr.rl._episodes import Outcome

__all__ = ["Evaluation", "PoolObservation", "evaluate"]

DEFAULT_ENVS = 1024  # num_envs=None: one environment per pair, at most these
# the columns of the records [K, N, COLUMNS + label_width] (int32) that the loops write, a row per environment and step
PAIR, OUTCOME, SCHEMA, STEPS, RETURN, COST, OVERFLOW = range(7)
COLUMNS = 7
_RESERVED = ("autoreset", "sampler", "task_ids")
# the environment options that decide what episodes do, with the environments' defaults: parts that differ in one of
# them are parts of different evaluations
_SETTINGS = {"actions": "index", "step_reward": 0.0, "goal_reward": 1.0, "dead_end": "no_successors",
             "dead_end_reward": 0.0, "dead_end_terminal": True, "canonical_order": True, "witness_pruning": False}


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
    with ``costs=False``) are NumPy arrays ``[instances, episodes]``. ``cost`` is the sum of the episode's step costs.
    The plan cost that :mod:`mymyr.search` reports also has the objective's value in the initial state (the value of the
    metric or of ``total-cost``; 0 without one): it is ``initial_cost[i] + cost[i, e]``, with ``initial_cost`` float64
    ``[instances]`` (NaN with ``costs=False``). A solved pair's ``outcome`` is ``Outcome.GOAL``;
    ``steps`` counts the steps of the episode, those of actions that did not move included (:meth:`plan` holds the
    moves). ``seconds`` is the wall time of the evaluation and ``env_steps`` the steps of all episodes together.

    The result of one part of an evaluation (``part=(r, R)``) has ``part == (r, R)`` and ran the pairs whose number
    ``instance * episodes + episode`` is ``r`` modulo ``R``. Its arrays have the same shapes, and the pairs of other
    parts hold the outcome ``Outcome.ONGOING``, no steps, no return and the cost NaN. ``coverage``, ``score`` and
    :meth:`as_dict` count its own pairs only, and :meth:`merge` joins the parts to the result of the whole evaluation,
    whose ``part`` is ``(0, 1)``. An Evaluation pickles, with its ``table``; :meth:`without_table` gives it without.

    Of probabilistic tasks a pair is one run with the outcomes that chance drew: :meth:`plan` holds the actions and
    :meth:`drawn` their outcomes. The actions alone are not a plan of the task."""

    def __init__(self, table: Any, outcome: np.ndarray, steps: np.ndarray, returns: np.ndarray, cost: np.ndarray,
                 initial_cost: np.ndarray, magnitude: np.ndarray, offsets: np.ndarray, schema: np.ndarray,
                 binding: np.ndarray, seconds: float, part: tuple[int, int], settings: dict[str, Any],
                 drawn: Optional[np.ndarray] = None) -> None:
        self.table = table
        self._drawn = drawn  # [moves]: the outcome of every move of a probabilistic task; None for deterministic ones
        self._fingerprint: Optional[int] = None  # the table's, where table is None (without_table)
        self.part = part
        self._settings = settings  # what merge() compares: max_steps, costs, seed and the _SETTINGS
        self.outcome, self.steps, self.returns, self.cost = outcome, steps, returns, cost
        self.initial_cost = initial_cost
        self._magnitude = magnitude  # [instances, episodes]: the sum of the absolute step costs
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
    def _own(self) -> np.ndarray:
        """bool [instances, episodes]: the pairs of this part."""
        r, parts = self.part
        return (np.arange(self.outcome.size) % parts == r).reshape(self.outcome.shape)

    @property
    def coverage(self) -> float:
        """The fraction of the pairs that ended in a goal; of one part of its pairs (NaN for a part without pairs)."""
        solved = (self.outcome == Outcome.GOAL)[self._own]
        return float(solved.mean()) if solved.size else float("nan")

    @property
    def solved(self) -> np.ndarray:
        """bool [instances]: whether at least one episode of the instance ended in a goal."""
        return (self.outcome == Outcome.GOAL).any(1)

    def plan(self, instance: int, episode: int = 0) -> list[Action]:
        """The actions of one episode that moved, in order: the plan, if the pair is solved."""
        i, e, moves = self._episode(instance, episode, "plan")
        self._need_table("plan")
        task = self.table.tasks[i]
        return [task.action(int(self._schema[m]), [int(o) for o in self._binding[m] if o >= 0]) for m in moves]

    def drawn(self, instance: int, episode: int = 0) -> list[int]:
        """The outcome that chance drew for every action of :meth:`plan`: its index in ``task.outcomes(schema)``
        (0 for every action of a deterministic task)."""
        _, _, moves = self._episode(instance, episode, "drawn")
        return [0 if self._drawn is None else int(self._drawn[m]) for m in moves]

    def _episode(self, instance: int, episode: int, call: str) -> tuple[int, int, range]:
        """The pair and the rows of its moves."""
        i, e = operator.index(instance), operator.index(episode)
        if not (0 <= i < self.num_instances and 0 <= e < self.episodes):
            raise IndexError(f"mymyr: Evaluation.{call}: pair ({i}, {e}) is outside [{self.num_instances}, "
                             f"{self.episodes}]")
        pair = i * self.episodes + e
        r, parts = self.part
        if pair % parts != r:
            raise ValueError(f"mymyr: Evaluation.{call}: pair ({i}, {e}) is not of part {r} of {parts}; merge the "
                             "parts with Evaluation.merge")
        return i, e, range(int(self._offsets[pair]), int(self._offsets[pair + 1]))

    def _replayed(self, instance: int, episode: int) -> tuple[Any, list]:
        """The task and the actions that :func:`mymyr.search.validate_plan` replays an episode in: of a probabilistic
        task its determinization, each action as the outcome that was drawn."""
        task, plan = self.table.tasks[instance], self.plan(instance, episode)
        if not task.is_probabilistic:
            return task, plan
        _, _, moves = self._episode(instance, episode, "validate")
        determinized = task.determinized()
        return determinized, [
            determinized.action(next(o.schema for o in task.outcomes(int(self._schema[m])) if o.index == index),
                                action.objects)
            for m, index, action in zip(moves, self.drawn(instance, episode), plan, strict=True)]

    def validate(self) -> None:
        """Replays the plan of every solved pair with :func:`mymyr.search.validate_plan`; ValueError if one is not valid
        or costs something else than ``initial_cost`` and ``cost`` say (to float32 precision). Of a probabilistic task
        the replay takes every action with the outcome that was drawn, in ``task.determinized()``."""
        from mymyr import search

        self._need_table("validate")
        for i, e in np.argwhere(self.outcome == Outcome.GOAL):
            check = search.validate_plan(*self._replayed(int(i), int(e)))
            if not check:
                raise ValueError(f"mymyr: Evaluation.validate: the plan of pair ({i}, {e}) is not valid: "
                                 f"{check.message}")
            cost = float(self.initial_cost[i]) + float(self.cost[i, e])
            # the step costs are float32, and so is their sum
            tolerance = 1e-5 + 1e-6 * abs(check.cost) + 2.0**-23 * float(self._magnitude[i, e])
            if not np.isnan(cost) and not abs(check.cost - cost) <= tolerance:
                raise ValueError(f"mymyr: Evaluation.validate: the plan of pair ({i}, {e}) costs {check.cost}, not "
                                 f"{cost}")

    def score(self, reference: Any) -> np.ndarray:
        """The IPC satisficing score per instance, float64 [instances], each in [0, 1]; its sum is the score of the set.

        ``reference`` [instances]: the cost of a known plan per instance, as :mod:`mymyr.search` reports it, NaN where
        none is known. The cost of a solved episode is that of its plan, ``initial_cost + cost``. The best cost of an
        instance is the smallest of the reference and of the solved episodes. A solved episode scores the best cost
        divided by its own (1 if its cost is no larger to float32 precision, so also if both are 0), an unsolved one 0,
        and an instance the mean over its episodes. ValueError for negative plan costs, for a reference of another shape
        and where a solved episode has no cost (``costs=False``, or a metric without a value).

        Of one part, an instance's score is the mean over its episodes of this part, with the best cost of the
        reference and of this part's episodes, and NaN for an instance without one. The scores of the whole evaluation
        are those of :meth:`merge`'s result."""
        reference = np.asarray(reference, np.float64)
        if reference.shape != (self.num_instances,):
            raise ValueError(f"mymyr: Evaluation.score: reference must have shape [{self.num_instances}], not "
                             f"{list(reference.shape)}")
        solved = self.outcome == Outcome.GOAL
        cost = np.where(solved, self.initial_cost[:, None] + self.cost.astype(np.float64), np.inf)
        if np.isnan(cost).any():
            raise ValueError("mymyr: Evaluation.score needs the costs of the solved episodes: evaluate with costs=True "
                             "(a metric that divides by 0 has none)")
        if (cost < 0).any() or (reference < 0).any():
            raise ValueError("mymyr: Evaluation.score: costs must not be negative")
        best = np.fmin(np.where(np.isnan(reference), np.inf, reference), cost.min(1))[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(cost.astype(np.float32) <= best.astype(np.float32), 1.0, best / cost)
        scores = np.where(solved, share, 0.0)
        if self.part[1] == 1:
            return scores.mean(1)
        own = self._own  # (the other pairs are unsolved: they score 0)
        with np.errstate(invalid="ignore"):
            return scores.sum(1) / own.sum(1)

    def as_dict(self) -> dict[str, Any]:
        """The summary for logging, plain Python numbers; means over solved pairs are NaN when none is solved."""
        solved = self.outcome == Outcome.GOAL

        def mean(x: np.ndarray) -> float:
            return float(x[solved].mean(dtype=np.float64)) if solved.any() else float("nan")

        returns = self.returns[self._own]

        return {
            "instances": self.num_instances, "episodes": self.episodes, "solved_pairs": int(solved.sum()),
            "coverage": self.coverage, "solved_instances": int(self.solved.sum()),
            "dead_ends": int((self.outcome == Outcome.DEAD_END).sum()),
            "step_limits": int((self.outcome == Outcome.STEP_LIMIT).sum()),
            "mean_steps_solved": mean(self.steps), "mean_cost_solved": mean(self.cost),
            "mean_return": float(returns.mean(dtype=np.float64)) if returns.size else float("nan"),
            "env_steps": self.env_steps,
            "seconds": self.seconds,
        }

    def without_table(self) -> "Evaluation":
        """The same result without its table (``table`` is None), for sending to another process: it keeps the arrays
        and the table's fingerprint, and pickles in a small part of the size, as the table of a large suite pickles to
        hundreds of megabytes. ``coverage``, ``score`` and :meth:`as_dict` work as before; :meth:`plan` and
        :meth:`validate` need the table and raise ValueError until :meth:`merge` with ``table=`` has put it back."""
        out = copy.copy(self)
        out.table, out._fingerprint = None, self._table_fingerprint
        return out

    @property
    def _table_fingerprint(self) -> int:
        return self._fingerprint if self.table is None else self.table.fingerprint

    def _need_table(self, call: str) -> None:
        if self.table is None:
            raise ValueError(f"mymyr: Evaluation.{call}: this result holds no table (without_table()); put it back "
                             "with Evaluation.merge(parts, table=table)")

    @classmethod
    def merge(cls, parts: Iterable["Evaluation"], *, table: Any = None) -> "Evaluation":
        """The result of a whole evaluation from the results of its ``R`` parts (``part=(r, R)``), in any order: every
        pair from the part that ran it, and ``seconds`` the largest of the parts'. For a policy without randomness it
        equals the result of one evaluation of all pairs, of any backend. ``table`` is the Task, TaskTable or TaskSuite
        that was evaluated, needed where no part holds one (:meth:`without_table`).

        ValueError for parts that are not the parts of one evaluation: a part missing or given twice, another number
        of parts, another table, or other ``episodes``, ``max_steps``, ``costs``, ``seed`` or options of the episodes
        (``actions``, the rewards, ``dead_end`` and its options, ``canonical_order``, ``witness_pruning``)."""
        given = list(parts)
        call = "mymyr: Evaluation.merge"
        if not given:
            raise ValueError(f"{call}: there are no parts")
        other = next((p for p in given if not isinstance(p, Evaluation)), None)
        if other is not None:
            raise TypeError(f"{call}: the parts are Evaluations, not {type(other).__name__}")
        first = given[0]
        count = first.part[1]
        counts = sorted({p.part[1] for p in given})
        if len(counts) > 1:
            raise ValueError(f"{call}: parts of evaluations split into {counts} parts")
        numbers = [p.part[0] for p in given]
        repeated = sorted({r for r in numbers if numbers.count(r) > 1})
        if repeated:
            raise ValueError(f"{call}: part {repeated[0]} of {count} is given more than once")
        if len(numbers) != count:
            missing = sorted(set(range(count)) - set(numbers))
            raise ValueError(f"{call}: {len(missing)} of the {count} parts are missing, part {missing[0]} among them")
        fingerprint = first._table_fingerprint
        for p in given[1:]:
            if p._table_fingerprint != fingerprint or p.num_instances != first.num_instances:
                raise ValueError(f"{call}: the parts are of different tables")
            if p.episodes != first.episodes:
                raise ValueError(f"{call}: the parts have {first.episodes} and {p.episodes} episodes")
            for name, value in first._settings.items():
                if not np.array_equal(value, p._settings[name]):
                    raise ValueError(f"{call}: the parts differ in {name}")
        if table is None:
            table = next((p.table for p in given if p.table is not None), None)
            if table is None:
                raise ValueError(f"{call}: the parts hold no table (without_table()); pass the evaluated one as table=")
        else:
            from mymyr.rl import TaskSuite, TaskTable, as_table

            table = table if isinstance(table, (TaskSuite, TaskTable)) else as_table(table)
            if table.fingerprint != fingerprint:
                raise ValueError(f"{call}: table= is not the table that the parts are of")

        def joined(name: str) -> np.ndarray:
            out = getattr(first, name).copy()
            for p in given:
                out[p._own] = getattr(p, name)[p._own]
            return out

        total = first.outcome.size
        pairs = np.concatenate([np.repeat(np.arange(total), np.diff(p._offsets)) for p in given])
        order = np.argsort(pairs, kind="stable")  # keeps the step order within a pair
        offsets = np.zeros(total + 1, np.int64)
        np.cumsum(np.bincount(pairs, minlength=total), out=offsets[1:])
        drawn = None if first._drawn is None else np.concatenate([p._drawn for p in given])[order]
        return cls(table, joined("outcome"), joined("steps"), joined("returns"), joined("cost"),
                   first.initial_cost.copy(), joined("_magnitude"), offsets,
                   np.concatenate([p._schema for p in given])[order],
                   np.concatenate([p._binding for p in given])[order], max(p.seconds for p in given), (0, 1),
                   first._settings, drawn)

    def __str__(self) -> str:
        d = self.as_dict()
        r, parts = self.part
        pairs = int(self._own.sum())
        part = "" if parts == 1 else f"  part {r} of {parts}: {pairs} of {d['instances'] * d['episodes']} pairs\n"
        return (f"Evaluation of {d['instances']} instances, {d['episodes']} episodes each\n"
                f"{part}"
                f"  coverage {d['coverage']:.3f} ({d['solved_pairs']} of {pairs} solved, "
                f"{d['dead_ends']} dead ends, {d['step_limits']} at the step limit)\n"
                f"  solved: {d['mean_steps_solved']:.1f} steps, cost {d['mean_cost_solved']:.1f} on average\n"
                f"  {d['env_steps']} environment steps in {d['seconds']:.2f} s")

    def __repr__(self) -> str:
        part = "" if self.part[1] == 1 else f"part={self.part}, "
        return (f"Evaluation(instances={self.num_instances}, episodes={self.episodes}, {part}"
                f"coverage={self.coverage:.3f})")


def _checked_part(part: Any) -> tuple[int, int]:
    """``part=`` of an evaluation as ints (r, R); None is (0, 1), all pairs."""
    if part is None:
        return 0, 1
    try:
        r, parts = (operator.index(x) for x in part)
    except (TypeError, ValueError):
        r, parts = 0, 0
    if not 0 <= r < parts:
        raise ValueError(f"mymyr: evaluate: part must be (r, R) with 0 <= r < R, not {part!r}")
    return r, parts


class Pairs:
    """The pairs (instance, episode) of an evaluation or of one of its parts, numbered
    ``instance * episodes + episode``, and the records that the loop brings back to the host. The pairs of part (r, R),
    those numbered r modulo R, have the numbers 0 .. count - 1 in the loop, in the same order, and are started in that
    order."""

    def __init__(self, table: Any, episodes: int, max_steps: Any, num_envs: Optional[int], costs: bool,
                 options: Mapping[str, Any], part: Any = None) -> None:
        from mymyr.rl import TaskSuite, TaskTable, as_table

        self.start = time.perf_counter()
        if "starts" in options:
            raise ValueError("mymyr: evaluate: starts= is not taken: evaluate runs every instance from its initial "
                             "state with its own goal; evaluate other problems as instances of a table")
        for name in _RESERVED:
            if name in options:
                raise ValueError(f"mymyr: evaluate: {name} is chosen by evaluate and cannot be given")
        self.table = table if isinstance(table, (TaskSuite, TaskTable)) else as_table(table)
        # probabilistic: every step draws an outcome, in a stream of its own for every pair (streams)
        self.chance = bool(self.table.probabilistic)
        self.instances = len(self.table)
        self.episodes = operator.index(episodes)
        if self.episodes < 1:
            raise ValueError(f"mymyr: evaluate: episodes must be at least 1, not {self.episodes}")
        limits = None if max_steps is None else np.asarray(max_steps)
        if limits is None or limits.dtype.kind not in "iu" or (limits.size and limits.min() < 1):
            raise ValueError("mymyr: evaluate: max_steps must be a positive int, or one per instance: every episode "
                             "has to end")
        self.part = _checked_part(part)
        r, parts = self.part
        self.total = self.instances * self.episodes
        # the numbers of this part's pairs among all
        self.numbers = np.arange(r, self.total, parts, dtype=np.int64)
        self.count = len(self.numbers)
        # as many environments on every part, those for the largest, so that the parts' env ids do not overlap
        largest = -(-self.total // parts)
        self.num_envs = min(largest, DEFAULT_ENVS) if num_envs is None else operator.index(num_envs)
        if self.num_envs < 1:
            raise ValueError(f"mymyr: evaluate: num_envs must be at least 1, not {self.num_envs}")
        base = operator.index(options.get("first_env", 0))
        self.first_env = base + r * self.num_envs
        self.costs = bool(costs)
        self.settings = {"max_steps": np.broadcast_to(limits, (self.instances,)).copy()
                         if limits.shape in ((), (self.instances,)) else limits, "costs": self.costs}
        self.settings.update((name, options.get(name, value)) for name, value in _SETTINGS.items())
        self.base = base
        if self.chance:
            if base < 0 or base + max(self.total, r * self.num_envs + self.num_envs) > 2**32:
                raise ValueError(f"mymyr: evaluate: first_env must leave an environment id below 2**32 for each of the "
                                 f"{self.total} pairs, not {base}")
            self.settings["first_env"] = base
        self.instance_of = (self.numbers // self.episodes).astype(np.int32)
        # the pair of each environment at the start (-1: none) and its instance (0 without a pair)
        self.first = np.where(np.arange(self.num_envs) < self.count, np.arange(self.num_envs), -1).astype(np.int64)
        self.first_ids = np.zeros(self.num_envs, np.int32)
        self.first_ids[: self.count] = self.instance_of[: self.num_envs]
        self.outcome = np.zeros(self.count, np.uint8)
        self.steps = np.zeros(self.count, np.int32)
        self.returns = np.zeros(self.count, np.float32)
        # the step costs, summed here in float64: a float32 running sum drifts over long episodes
        self.cost = np.full(self.count, 0.0 if self.costs else np.nan, np.float64)
        self.magnitude = np.zeros(self.count, np.float64)
        self.finished = 0
        self._moves: list[tuple] = []

    def streams(self, pair: np.ndarray) -> np.ndarray:
        """The env ids uint32 [num_envs] of a probabilistic evaluation for the environments' pairs ``pair`` (-1: none):
        first_env plus the pair's number among all, so that the outcomes a pair draws depend neither on the number of
        environments nor on the parts. An environment without a pair keeps the id it would have."""
        own = self.first_env + np.arange(self.num_envs, dtype=np.int64)
        return np.where(pair >= 0, self.base + self.part[0] + pair * self.part[1], own).astype(np.uint32)

    @property
    def done(self) -> bool:
        return self.finished == self.count

    def add(self, records: np.ndarray) -> None:
        """Takes the records [K, N, COLUMNS + label_width] of K steps, in step order; of a probabilistic evaluation
        with one more column, the outcome drawn."""
        rows = np.ascontiguousarray(records.reshape(-1, records.shape[-1]))
        rows = rows[rows[:, PAIR] >= 0]
        if rows[:, OVERFLOW].any():
            raise ValueError("mymyr: evaluate: an observation exceeded obs_capacities and was all zero for the policy; "
                             "raise the capacities")
        moved = rows[rows[:, SCHEMA] >= 0]
        end = moved.shape[1] - int(self.chance)
        drawn = moved[:, end].copy() if self.chance else None
        self._moves.append((moved[:, PAIR].copy(), moved[:, SCHEMA].copy(), moved[:, COLUMNS:end].copy(), drawn))
        ended = rows[rows[:, OUTCOME] != 0]
        pair = ended[:, PAIR]
        self.outcome[pair] = ended[:, OUTCOME]
        self.steps[pair] = ended[:, STEPS]
        self.returns[pair] = ended[:, RETURN].view(np.float32) if len(ended) else 0
        if self.costs and len(rows):
            step_cost = rows[:, COST].view(np.float32).astype(np.float64)
            np.add.at(self.cost, rows[:, PAIR], step_cost)
            np.add.at(self.magnitude, rows[:, PAIR], np.abs(step_cost))
        self.finished += len(ended)

    def result(self, label_width: int, seed: int) -> Evaluation:
        pairs = np.concatenate([m[0] for m in self._moves]) if self._moves else np.zeros(0, np.int32)
        schema = np.concatenate([m[1] for m in self._moves]) if self._moves else np.zeros(0, np.int32)
        binding = (np.concatenate([m[2] for m in self._moves]) if self._moves
                   else np.zeros((0, label_width), np.int32))
        order = np.argsort(pairs, kind="stable")  # keeps the step order within a pair
        drawn = None
        if self.chance:
            drawn = (np.concatenate([m[3] for m in self._moves]) if self._moves else np.zeros(0, np.int32))[order]
        moves = np.zeros(self.total, np.int64)
        moves[self.numbers] = np.bincount(pairs, minlength=self.count)
        offsets = np.zeros(self.total + 1, np.int64)
        np.cumsum(moves, out=offsets[1:])

        def placed(values: np.ndarray, other: Any) -> np.ndarray:
            """[instances, episodes]: the values of this part's pairs, ``other`` at the rest."""
            out = np.full(self.total, other, values.dtype)
            out[self.numbers] = values
            return out.reshape(self.instances, self.episodes)

        initial = np.full(self.instances, np.nan)
        if self.costs:
            from mymyr import search

            # the empty plan's cost is the objective's value in the initial state
            initial[:] = [search.validate_plan(task.determinized() if task.is_probabilistic else task, []).cost
                          for task in self.table.tasks]
        return Evaluation(self.table, placed(self.outcome, 0), placed(self.steps, 0), placed(self.returns, 0),
                          placed(self.cost.astype(np.float32), np.nan), initial, placed(self.magnitude, 0), offsets,
                          schema[order], binding[order], time.perf_counter() - self.start, self.part,
                          {**self.settings, "seed": int(seed)}, drawn)


def _actions(acted: Any, n: int) -> np.ndarray:
    """The actions int64 [N] that a NumPy policy returned (its extras are ignored)."""
    if isinstance(acted, tuple) and len(acted) == 2 and isinstance(acted[1], Mapping):
        acted = acted[0]
    actions = np.asarray(acted)
    if actions.shape != (n,) or actions.dtype.kind not in "iu":
        raise ValueError(f"mymyr: evaluate: the policy's actions must be integers [{n}], not "
                         f"{actions.dtype} {list(actions.shape)}")
    return actions.astype(np.int64)


def _labels(acted: Any) -> tuple:
    """The labels (schema [N], binding [N, L]) that a NumPy policy returned in label mode (its extras are ignored); the
    pool checks the arrays."""
    if isinstance(acted, tuple) and len(acted) == 2 and isinstance(acted[1], Mapping):
        acted = acted[0]
    if not isinstance(acted, tuple) or len(acted) != 2:
        raise ValueError("mymyr: evaluate: a label mode policy returns (schema, binding), or ((schema, binding), "
                         f"extras) with a dict of extras, not {type(acted).__name__}")
    return acted


def _checked_encoders(table: Any, observation: Any, actions: bool) -> list:
    """The encoders of ``observation``, one per domain, checked as the torch and JAX environments check them."""
    from mymyr._core._encoding import FlatRelationEncoder
    from mymyr.rl import TaskSuite

    suite = isinstance(table, TaskSuite) and table.num_domains > 1
    tables = list(table.tables) if suite else [table.tables[0] if isinstance(table, TaskSuite) else table]
    encoders = list(getattr(observation, "encoders", None) or [observation])
    if len(encoders) != len(tables):
        raise ValueError(f"mymyr: observation needs {len(tables)} encoders, one per domain of the environments' "
                         f"{'suite' if suite else 'table'}, got {len(encoders)}")
    for d, (encoder, t) in enumerate(zip(encoders, tables, strict=True)):
        if not isinstance(encoder, FlatRelationEncoder):
            raise TypeError(f"mymyr: observation must be a FlatRelationEncoder or a SimpleEncoder (or one per "
                            f"domain), not {type(encoder).__name__}")
        if encoder.table_fingerprint != t.fingerprint:
            where = f"domain {d} of the suite" if suite else "the environments' table"
            raise ValueError(f"mymyr: observation: encoder {d} encodes another table than {where} (encode the table "
                             "the environments run on)")
    if actions and not all(e.reads_actions for e in encoders):
        raise ValueError("mymyr: obs_actions needs an encoder that reads the actions (include_actions=True)")
    return encoders


def _suite_expansions(observation: Any, states: np.ndarray, task_ids: np.ndarray, options: Mapping[str, Any]) -> dict:
    """The expansion of each domain's rows over the domain's table, for the domains that have rows."""
    from mymyr import rl
    from mymyr._suite import _Split, _take
    from mymyr.encoding._flat import listed

    suite = observation.suite
    out = {}
    for d, idx, local in _Split(suite, task_ids, len(states)).parts:
        table = suite.tables[d]
        # probabilistic: the actions' labels alone, as chance decides the states they lead to
        known = not table.probabilistic
        out[d] = listed(table, rl.expand(table._action_table, _take(states, idx, table.words, "states"),
                                         local.astype(np.int32), hashes=known, noops=known, **options))
    return out


def _targets_visited(batch: Any, rows: Any, tables: Any, owner: Optional[np.ndarray]) -> np.ndarray:
    """Whether the successor of each target of a batch (bool [targets]; False for a target that is not an action) is in
    the visited table of its environment (``tables``: a snapshot of the pool): graph g is environment ``owner[g]``
    (None: g)."""
    from mymyr import rl
    from mymyr.encoding import action_rows

    if batch.implicit_entities:  # no action entities
        return np.zeros(0, np.bool_)
    out = np.zeros(len(batch.target_entity), np.bool_)
    if not len(rows.parent):
        return out
    row = np.asarray(action_rows(batch, rows))
    listed = np.flatnonzero(row >= 0)
    env = np.asarray(rows.parent)[row[listed]]
    if owner is not None:
        env = np.asarray(owner)[env]
    out[listed] = rl.visited_mask(np.asarray(tables.arrays["visited"]), np.asarray(tables.arrays["visited_count"]),
                                  np.asarray(rows.succ_hash)[row[listed]], np.ascontiguousarray(env, np.int32))
    return out


def evaluate(table: Any, policy: Optional[Callable[[CpuEnvPool, PoolObservation], Any]], *, episodes: int = 1,
             max_steps: Any, num_envs: Optional[int] = None, seed: int = 0, observation: Any = None,
             costs: bool = True, obs_actions: bool = False, obs_drop_noops: bool = False, obs_inputs: Any = None,
             part: Optional[tuple[int, int]] = None, **options: Any) -> Evaluation:
    """Runs ``policy`` on every instance of ``table`` (a Task, TaskTable or TaskSuite) ``episodes`` times, each pair
    exactly once, in ``num_envs`` environments of a :class:`~mymyr.rl.CpuEnvPool`; pairs wait for a free environment.
    Pairs that start in a goal are solved with an empty plan.

    ``policy(pool, obs)`` gets a :class:`PoolObservation` of all environments and returns their actions, int64 [N]
    indices into the successors, or with ``actions="label"`` their labels ``(schema [N], binding [N, L])``; in both
    cases also with a dict of extras, ``(actions, extras)``, which is ignored. ``None`` is the random policy, which
    label mode does not have.
    Environments without a pair left still appear in the batch; what the policy returns for them is ignored.
    ``max_steps``: the steps of an episode, one limit or one per instance. ``observation``: an encoder of the table
    (``FlatRelationEncoder``; a ``SuiteEncoder`` over a suite), whose encoding of the rows is ``obs.encoding``, with
    the goal relations from the goal masks of ``goals=True``; ``obs_actions`` adds the actions of the states, and
    ``obs_drop_noops`` leaves out those that change nothing (with ``track_visited`` and an encoder that lists targets,
    ``obs.action_visited`` marks the actions whose successor was visited); ``obs_inputs`` attaches input providers.
    ``costs=False`` records no costs, for objectives that environments refuse. Further ``options`` are those of
    ``CpuEnvPool``.

    ``part=(r, R)`` runs one of ``R`` parts of the evaluation, in this or another process: the pairs whose number
    ``instance * episodes + episode`` is ``r`` modulo ``R`` (none for some parts if ``R`` is more than the pairs);
    :meth:`Evaluation.merge` joins the results of all parts. A part takes the environments for the largest part
    (``num_envs=None``), and its environment ids begin at ``first_env + r * num_envs``. The ids of the parts are
    disjoint if every part has the same ``num_envs`` and ``first_env``; a policy that draws needs that, or two parts
    can repeat each other's episodes, which :meth:`Evaluation.merge` does not notice.

    Of probabilistic tasks every step draws the outcome of its action. The environment of a pair then has the env id
    ``first_env`` plus the pair's number and counts its draws from 0, so the outcomes are a function of ``seed``, the
    pair and the step; ``episodes`` samples of each instance estimate ``coverage`` and the expected cost. The actions of
    ``obs_actions`` are the task's, without the states they lead to: ``obs_drop_noops`` is refused and
    ``action_visited`` is None.

    The results do not depend on ``num_envs``, nor on the parts, for a policy without randomness. See
    ``docs/rl.md``, "Evaluating a policy"."""
    from mymyr import rl
    from mymyr.encoding._flat import check_action_rows, listed

    for name in ("framework", "words", "obs_capacities"):
        if name in options:
            raise ValueError(f"mymyr: evaluate: the NumPy loop does not take {name}; mymyr.rl.torch.evaluate takes the "
                             "options of a BatchedEnv")
    pairs = Pairs(table, episodes, max_steps, num_envs, costs, options, part)
    table, n = pairs.table, pairs.num_envs
    options = {**options, "first_env": pairs.first_env}
    encoders = None
    if observation is not None:
        if isinstance(observation, (list, tuple)):
            raise ValueError("mymyr: evaluate: give one encoder, over a suite a mymyr.encoding.SuiteEncoder")
        encoders = _checked_encoders(table, observation, obs_actions)
        if obs_actions and pairs.chance:
            suite = hasattr(observation, "encoders")
            for d, encoder in enumerate(encoders):
                check_action_rows(encoder, table.tables[d] if suite else table, obs_drop_noops)
    elif obs_actions or obs_drop_noops or obs_inputs is not None:
        raise ValueError("mymyr: obs_actions, obs_drop_noops and obs_inputs need an observation encoder")
    if obs_drop_noops and not obs_actions:
        raise ValueError("mymyr: obs_drop_noops needs obs_actions=True")
    labelled = options.get("actions", "index") == "label"
    if obs_actions and not labelled and not options.get("canonical_order", True):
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
    # as in the other environments: the observations list targets (and so carry action_visited with visited tables)
    mark_visited = (obs_actions and pool.visited_capacity and not pairs.chance
                    and all(e.has_targets for e in encoders))
    goal_relations = goals and encoders is not None and any(e.reads_goals for e in encoders)

    def observe() -> PoolObservation:
        obs = {name: current[name].copy() for name in current}
        encoding = expansion = inputs = visited = None
        if encoders is not None:
            given: dict[str, Any] = {}
            if provided is not None:
                inputs = provided.arrays()
                given = rl.encode_inputs(observation, inputs)
            if goal_relations:
                given["goals"] = (obs["goal_pos"], obs["goal_neg"])
            if obs_actions:
                expand_options = dict(drop_noops=obs_drop_noops,
                                      witness_pruning=pool.witness_pruning and not labelled)
                if hasattr(observation, "encoders"):
                    given["actions"] = _suite_expansions(observation, obs["states"], obs["task_ids"], expand_options)
                else:
                    known = not pairs.chance  # (probabilistic: the actions' labels alone)
                    expansion = listed(table, rl.expand(table._action_table, obs["states"], obs["task_ids"],
                                                        hashes=known, noops=known, **expand_options))
                    given["actions"] = expansion
            encoding = observation.encode(obs["states"], obs["task_ids"], **given)
            if obs_actions and hasattr(observation, "encoders"):  # one expansion per domain, None without rows
                expansion = tuple(encoding.expansions.get(d) for d in range(len(encoders)))
            if mark_visited:
                tables = pool.snapshot()
                if hasattr(observation, "encoders"):
                    visited = tuple(
                        None if d not in encoding.batches else
                        _targets_visited(encoding.batches[d], expansion[d], tables, encoding.rows[d])
                        for d in range(len(encoders)))
                else:
                    visited = _targets_visited(encoding, expansion, tables, None)
        return PoolObservation(**obs, encoding=encoding, actions=expansion, action_visited=visited, inputs=inputs)

    pair, waiting = pairs.first.copy(), min(n, pairs.count)
    record = np.empty((1, n, COLUMNS + pool.label_width + int(pairs.chance)), np.int32)
    if pairs.chance:
        pool._set_env_ids(None, pairs.streams(pair))
    while not pairs.done:
        action = None
        if policy is not None:
            acted = policy(pool, observe())
            action = _labels(acted) if labelled else _actions(acted, n)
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
        row[:, COST] = np.asarray(step.cost, np.float32).view(np.int32) if costs else 0
        row[:, OVERFLOW] = 0
        row[:, COLUMNS:COLUMNS + pool.label_width] = step.binding
        if pairs.chance:
            row[:, -1] = step.drawn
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
            if pairs.chance:  # the new pairs' own streams, their draws from 0
                pool._set_env_ids(fresh, pairs.streams(pair)[fresh])
            batch = pool.reset(fresh, pairs.instance_of[pair[fresh]])
            if provided is not None:
                provided.reset(batch)
            for name in columns:
                current[name][fresh] = getattr(batch, name)
    return pairs.result(pool.label_width, seed)
