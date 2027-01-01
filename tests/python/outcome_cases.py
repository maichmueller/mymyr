"""The probabilistic test domains as determinized tasks with their states, for the tests of rl.outcomes."""

import functools

import numpy as np
import pytest

from conftest import ROOT

mymyr = pytest.importorskip("mymyr")
if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)

from mymyr import datasets, rl  # noqa: E402

DATA = ROOT / "tests/data/probabilistic"
NAMES = ["tires", "arms", "courier", "relay"]


@functools.cache
def det(name):
    return mymyr.Task.from_pddl(DATA / f"{name}.pddl", DATA / f"{name}-p1.pddl").determinized()


@functools.cache
def space(name):
    return datasets.state_space(det(name), remove_if_unsolvable=False)


def state_rows(task, count):
    """The first `count` states of a task's space (all of a smaller one) as uint64 rows."""
    found = datasets.state_space(task, remove_if_unsolvable=False)
    return np.array(found.arrays()["state_words"][:count])


def values_of(successors):
    """A value in [0, 1) per successor row, a function of its words alone, exact in float32."""
    mixed = successors.astype(np.uint64).sum(axis=1) * np.uint64(0x9E3779B97F4A7C15)
    return (mixed >> np.uint64(44)).astype(np.float32) / np.float32(2**20)


def blocks():
    base = ROOT / "tests/data/pddl/blocks"
    return mymyr.Task.from_pddl(base / "domain.pddl", base / "probBLOCKS-8-0.pddl")


def batch(kind):
    """(table or suite, uint64 states [N, W], int32 task_ids [N]) of one domain, or of three of which one is
    deterministic."""
    if kind == "table":
        table = rl.TaskTable([det("arms")])
        rows = state_rows(det("arms"), 40)
        return table, rows, np.zeros(len(rows), np.int32)
    tasks = [det("tires"), det("courier"), blocks()]
    suite = rl.TaskSuite.group(tasks)
    parts = [state_rows(det("tires"), 20), state_rows(det("courier"), 20),
             np.asarray(rl.initial_states(blocks(), np.zeros(3, np.int32)))]
    width = max(p.shape[1] for p in parts)
    rows = np.concatenate([np.pad(p, ((0, 0), (0, width - p.shape[1]))) for p in parts])
    ids = np.repeat(np.arange(3, dtype=np.int32), [len(p) for p in parts])
    order = np.random.default_rng(0).permutation(len(ids))
    return suite, rows[order], ids[order]


def expected(table, rows, ids, capacity=None):
    """(x, o, q) in NumPy of the values_of the successors."""
    x = rl.expand(table, rows, ids, capacity=capacity)
    o = rl.outcomes(table, x, ids)
    return x, o, rl.outcome_mean(values_of(np.asarray(x.succ)), o)
