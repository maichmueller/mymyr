"""The records of episodes: how a step ends one, and the statistics of the finished ones."""

import enum
import operator
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from mymyr.rl._ops import host_array

__all__ = ["EpisodeStats", "EpisodeTotals", "Outcome"]


class Outcome(enum.IntEnum):
    """How a step ended its episode: the values of ``outcome`` in the results of every environment (uint8 [N]). With
    autoreset ``outcome != 0`` is ``terminated | truncated``; without it only the step that ends the episode reports an
    outcome, and those after it, until a reset, 0."""

    ONGOING = 0  #: it did not
    GOAL = 1  #: the reached state is a goal
    DEAD_END = 2  #: a dead end that terminates the episode (``dead_end_terminal``)
    STEP_LIMIT = 3  #: ``max_steps`` was reached, and the episode not terminated


ENDS = len(Outcome) - 1  # the outcomes that end an episode: outcome o is column o - 1 of a table
UNITS = 2.0**20  # a table counts returns and costs in units of 1 / UNITS
LARGEST = 2.0**31  # the largest magnitude of a return or cost that a table adds
COLUMNS = ("outcome", "final_task_ids", "final_steps", "final_return", "final_cost")


class EpisodeTotals(NamedTuple):
    """Sums over the finished episodes per instance and outcome, [num_instances, 3]: outcome ``o`` (:class:`Outcome`) is
    column ``o - 1``."""

    episodes: Any  #: int64: their number
    steps: Any  #: int64: their steps
    returns: Any  #: float64: their returns
    costs: Any  #: float64: their costs (0 without ``costs=True``)


def instances(num_instances: Any) -> int:
    """The argument ``num_instances`` of an EpisodeStats."""
    count = operator.index(num_instances)
    if count < 1:
        raise ValueError(f"mymyr: EpisodeStats: num_instances must be at least 1, not {count}")
    return count


def columns(result: Any, convert: Any) -> list[Any]:
    """The :data:`COLUMNS` of ``result`` (a result of an environment or a mapping), each ``convert(name, value)`` and of
    one shape; None for the costs where it has none."""
    if isinstance(result, Mapping):
        names = set(result.keys())
        values = [result[name] if name in names else None for name in COLUMNS]
    else:
        values = [getattr(result, name, None) for name in COLUMNS]
    if missing := [name for name, value in zip(COLUMNS[:-1], values) if value is None]:
        raise ValueError(f"mymyr: EpisodeStats.update: the result has no {', '.join(missing)}")
    values = [None if value is None else convert(name, value) for name, value in zip(COLUMNS, values)]
    for name, value in zip(COLUMNS, values):
        if value is not None and tuple(value.shape) != tuple(values[0].shape):
            raise ValueError(f"mymyr: EpisodeStats.update: '{name}' has shape {list(value.shape)}, 'outcome' "
                             f"{list(values[0].shape)}")
    return values


def outside(num_instances: int) -> ValueError:
    return ValueError(f"mymyr: EpisodeStats.update: an ended episode is of an instance outside the {num_instances} of "
                      "the table, or its outcome is not one of mymyr.rl.Outcome")


def _units(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        x = x.astype(np.float32, copy=False).astype(np.float64)
    return np.rint(np.clip(np.where(np.isnan(x), 0, x), -LARGEST, LARGEST) * UNITS).astype(np.int64)


class EpisodeStats:
    """Statistics of the finished episodes per instance: how many ended in a goal, a dead end or at the step limit, and
    the sums of their steps, returns and costs::

        stats = mymyr.rl.EpisodeStats(pool.num_instances)
        for _ in range(1000):
            stats.update(pool.step(policy(...)))
        episodes = stats.totals().episodes                        # int64 [num_instances, 3]
        success = episodes[:, 0] / episodes.sum(1).clip(1)        # the success rate per instance

    ``table`` is int64 ``[num_instances, 3, 4]``: instance, outcome (``Outcome - 1``) and the episodes, steps, return
    and cost. Returns and costs are counted in units of 2^-20, each rounded to the nearest (half to even), at most 2^31
    in magnitude, and NaN as 0. Sums of integers do not depend on the order of the episodes, so updates per step or
    once per rollout, on any backend, give one table. Tables add up: ``a.table + b.table`` counts the episodes of both,
    and a difference to an earlier copy those since then.

    ``mymyr.rl.torch.EpisodeStats`` keeps the same table on a device, and ``mymyr.rl.jax.EpisodeStats`` in a pytree.
    ``status``, int32 [1], is 0 here: a row that is not of the table raises. One thread at a time may update."""

    def __init__(self, num_instances: int) -> None:
        self.table = np.zeros((instances(num_instances), ENDS, 4), np.int64)
        self.status = np.zeros(1, np.int32)

    @property
    def num_instances(self) -> int:
        """The instances of the table."""
        return self.table.shape[0]

    def update(self, result: Any) -> None:
        """Adds the episodes that ended in ``result`` (``outcome != 0``): a batch of ``CpuEnvPool`` or a mapping of the
        columns ``outcome``, ``final_task_ids``, ``final_steps``, ``final_return`` and, where the environment has costs,
        ``final_cost``, arrays of one shape, whatever it is. ValueError, before anything is added, for an episode of an
        instance outside the table."""
        outcome, ids, steps, returns, costs = (
            None if x is None else x.reshape(-1) for x in columns(result, lambda name, x: host_array(x, name)))
        ended = np.flatnonzero(outcome)
        ids, end = ids[ended].astype(np.int64), outcome[ended].astype(np.int64) - 1
        if ((ids < 0) | (ids >= self.num_instances) | (end < 0) | (end >= ENDS)).any():
            raise outside(self.num_instances)
        rows = np.zeros((len(ended), 4), np.int64)
        rows[:, 0] = 1
        rows[:, 1] = steps[ended]
        rows[:, 2] = _units(returns[ended])
        if costs is not None:
            rows[:, 3] = _units(costs[ended])
        np.add.at(self.table, (ids, end), rows)

    def totals(self) -> EpisodeTotals:
        """The sums so far: new arrays, int64 and float64."""
        episodes, steps, returns, costs = np.moveaxis(self.table, -1, 0)
        return EpisodeTotals(episodes.copy(), steps.copy(), returns / UNITS, costs / UNITS)

    def reset(self) -> None:
        """Starts again without episodes."""
        self.table[...] = 0
        self.status[...] = 0
