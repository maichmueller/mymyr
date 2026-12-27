"""Rows over every state of the state spaces of a suite of three domains, for the tests of rl.RowHeuristic.perfect: a
STRIPS domain (two instances), a numeric one with action costs, and roads of fractional cost with one-way roads into
dead ends. The expected values are read from the spaces' goal distances."""

import functools
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

import mymyr
from mymyr import datasets, rl

PDDL = Path(__file__).resolve().parents[1] / "data/pddl"

# Driving from place to place; a road may lead into a place without a road back. (seen b) marks a visit of b.
ROADS = """(define (domain roads)
 (:requirements :strips :typing :action-costs)
 (:types place)
 (:predicates (at ?p - place) (road ?a ?b - place) (seen ?p - place))
 (:functions (total-cost) (len ?a ?b - place))
 (:action drive :parameters (?a ?b - place)
   :precondition (and (at ?a) (road ?a ?b))
   :effect (and (not (at ?a)) (at ?b) (seen ?b) (increase (total-cost) (len ?a ?b)))))"""


def roads_problem(places, roads, goal):
    """``roads`` are (from, to, length); one-way."""
    facts = "".join(f"(road {a} {b}) (= (len {a} {b}) {c}) " for a, b, c in roads)
    return (f"(define (problem p) (:domain roads) (:objects {' '.join(places)} - place)"
            f" (:init (at s) (= (total-cost) 0) {facts}) (:goal {goal}) (:metric minimize (total-cost)))")


def roads_task(**options):
    domain = mymyr.Domain.from_string(ROADS)
    roads = [("s", "a", 0.1), ("a", "s", 0.1), ("a", "g", 2.5), ("s", "b", 0.7), ("b", "g", 0.3), ("b", "s", 0.7),
             ("a", "trap", 0.2), ("g", "s", 1)]
    return mymyr.Task(domain.instantiate_string(roads_problem(["s", "a", "b", "g", "trap"], roads,
                                                             "(and (at g) (seen a))")), **options)


def tasks():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    gripper = PDDL / "gripper"
    counters = PDDL / "counters"
    return [mymyr.Task.from_pddl(gripper / "domain.pddl", gripper / "p01.pddl"),
            mymyr.Task.from_pddl(counters / "domain.pddl", counters / "p01.pddl"),
            roads_task(),
            mymyr.Task.from_pddl(gripper / "domain.pddl", gripper / "p02.pddl")]


class PerfectRows(NamedTuple):
    suite: object
    spaces: list  # datasets.StateSpace per instance
    words: np.ndarray  # uint64 [N, W + NN]: every state of every space, shuffled
    ids: np.ndarray  # int32 [N]
    unit: np.ndarray  # float32 [N]: the unit goal distances
    real: np.ndarray  # float32 [N]: the cost goal distances
    auto: np.ndarray  # float32 [N]


def rows_of(suite, space_rows, task):
    """Space state words [n, W_s + NN] as rows of the suite."""
    out = np.zeros((len(space_rows), suite.words + suite.numeric_words), np.uint64)
    words = space_rows.shape[1] - task.numeric_words
    out[:, :words] = space_rows[:, :words]
    out[:, suite.words:suite.words + task.numeric_words] = space_rows[:, words:]
    return out


@functools.cache
def perfect_rows():
    suite = rl.TaskSuite.group(tasks())
    spaces = [datasets.state_space(task, remove_if_unsolvable=False) for task in suite.tasks]
    words, ids, unit, real, auto = [], [], [], [], []
    for g, (task, space) in enumerate(zip(suite.tasks, spaces)):
        arrays = space.arrays()
        words.append(rows_of(suite, np.asarray(arrays["state_words"]).reshape(space.num_states, -1), task))
        ids.append(np.full(space.num_states, g, np.int32))
        d = np.asarray(arrays["unit_goal_distances"]).astype(np.float32)
        unit.append(np.where(d < 0, np.float32(np.inf), d))
        real.append(np.asarray(arrays["cost_goal_distances"]).astype(np.float32))
        auto.append(unit[-1] if space.unit_costs else real[-1])
    words, ids, unit, real, auto = (np.concatenate(x) for x in (words, ids, unit, real, auto))
    order = np.random.default_rng(2).permutation(len(ids))
    return PerfectRows(suite, spaces, words[order], ids[order], unit[order], real[order], auto[order])


def outside_rows(c, count=40):
    """(rows, ids) of states that are in no space: rows of the spaces with one atom bit flipped."""
    rng = np.random.default_rng(3)
    known = {(int(g), row.tobytes()) for g, row in zip(c.ids, c.words)}
    rows, ids = [], []
    while len(ids) < count:
        i = int(rng.integers(len(c.ids)))
        g = int(c.ids[i])
        slot = int(rng.integers(c.suite.tasks[g].num_atoms))
        row = c.words[i].copy()
        row[slot // 64] ^= np.uint64(1) << np.uint64(slot % 64)
        if (g, row.tobytes()) not in known:
            rows.append(row)
            ids.append(g)
    return np.stack(rows), np.asarray(ids, np.int32)


def padded_rows(c, extra=3):
    """The rows with ``extra`` atom words more, all of their bits set in part: padding, which changes no value."""
    words = c.suite.words
    fill = np.full((len(c.ids), extra), 0x5A5A5A5A5A5A5A5A, np.uint64)
    return np.concatenate([c.words[:, :words], fill, c.words[:, words:]], axis=1)


def check_values(c, value, status, costs="auto", order=None):
    """``value`` and ``status`` (NumPy) of the rows ``order`` (default all) are the spaces' distances."""
    order = np.arange(len(c.ids)) if order is None else order
    want = getattr(c, costs)[order]
    assert value.dtype == np.float32 and value.tobytes() == want.tobytes()
    assert status.dtype == np.uint8 and not status.any()
