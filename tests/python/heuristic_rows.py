"""Rows of walks over a suite of three domains, and the values that mymyr.search.Heuristic gives their states."""

import functools
from typing import NamedTuple

import numpy as np

from mymyr import search
from conftest import walk
from test_rl_rows import suite_of_three


class HeuristicRows(NamedTuple):
    suite: object
    states: list  # State per row
    words: np.ndarray  # uint64 [N, W + NN]
    ids: np.ndarray  # int32 [N]


@functools.cache
def heuristic_rows(count=60):
    """Rows over every instance of the suite, in a random order."""
    suite = suite_of_three()
    tasks = list(suite.tasks)
    states, ids = [], []
    for g, task in enumerate(tasks):
        found = walk(task, steps=count // 4, seed=g, walks=2)
        states += found
        ids += [g] * len(found)
    order = np.random.default_rng(1).permutation(len(states))
    states, ids = [states[i] for i in order], np.asarray(ids, np.int32)[order]
    words = np.zeros((len(states), suite.words + suite.numeric_words), np.uint64)
    for row, s in zip(words, states):
        row[:len(s.words)] = s.words
    return HeuristicRows(suite, states, words, ids)


def wanted(rows, kind, costs="auto"):
    """float32 [N]: the value of each row's state under mymyr.search.Heuristic."""
    heuristics = [search.Heuristic(t, kind, costs=costs) for t in rows.suite.tasks]
    return np.array([heuristics[g](s) for g, s in zip(rows.ids, rows.states)], np.float64).astype(np.float32)
