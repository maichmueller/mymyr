"""rl.RowHeuristic on host rows: the values of the delete-relaxation heuristics equal mymyr.search.Heuristic's of each
state, rounded to float32, with every cost mode, goals given as masks, pools of threads, padding and invalid rows, and
the errors of a heuristic that cannot be made. The framework parts (torch, JAX) are in test_rl_row_heuristic_torch.py
and test_rl_row_heuristic_jax.py."""

import pickle

import numpy as np
import pytest

import mymyr
from mymyr import rl
from conftest import text_task
from heuristic_rows import heuristic_rows, wanted

KINDS = ["max", "add", "ff", "set_additive", "h2"]


def same(got, want):
    got, want = np.asarray(got), np.asarray(want)
    return got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("costs", ["auto", "unit", "real"])
def test_values_equal_search_heuristic(kind, costs):
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, kind, costs=costs)
    value, status = h(c.words, c.ids)
    assert value.dtype == np.float32 and status.dtype == np.uint8 and value.shape == (len(c.ids),)
    assert same(value, wanted(c, kind, costs)) and not status.any()
    assert h.kind == kind and h.table is c.suite


def test_states_and_a_source_of_one_instance():
    task = text_task("depot__p02")
    states = [task.initial_state] * 3
    for source in (task, rl.TaskTable([task]), rl.TaskSuite([rl.TaskTable([task])])):
        value, status = rl.RowHeuristic(source, "ff")(states)
        assert value.tolist() == [mymyr.search.Heuristic(task, "ff")(task.initial_state)] * 3 and not status.any()


def test_counting_kinds():
    c = heuristic_rows()
    count = rl.num_unsatisfied_goals(c.suite, c.words, c.ids)
    value, status = rl.RowHeuristic(c.suite, "goal_count")(c.words, c.ids)
    assert same(value, count.astype(np.float32)) and not status.any()
    value, status = rl.RowHeuristic(c.suite, "blind")(c.words, c.ids)
    assert same(value, np.zeros(len(c.ids), np.float32)) and not status.any()
    ids = c.ids.copy()
    ids[[1, 4]] = -1
    for kind in ("goal_count", "blind"):
        value, status = rl.RowHeuristic(c.suite, kind)(c.words, ids)
        assert np.isnan(value[[1, 4]]).all() and status[[1, 4]].tolist() == [1, 1] and not np.isnan(value[[0, 2]]).any()
    assert rl.RowHeuristic(c.suite, "goal_count").counters["propositions"] == 0


@pytest.mark.parametrize("kind", KINDS)
def test_goals_given_as_masks(kind):
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, kind)
    own = h(c.words, c.ids)
    pos, neg = rl.goal_masks(c.suite, c.ids)
    given = h(c.words, c.ids, goals=(pos, neg))
    assert same(given.value, own.value) and same(given.status, own.status)
    zero = np.zeros((1, c.suite.words), np.uint64)  # one row of masks for every row: the empty goal
    assert not h(c.words, c.ids, goals=(zero, zero)).value.any()
    wide = np.full((1, c.suite.words), ~np.uint64(0))
    with pytest.raises(ValueError, match="goal"):
        h(c.words, c.ids, goals=(wide, zero))
    value, status = h(c.words[:3], c.ids[:3], goals=(pos[:3], neg[:3]))
    assert same(value, own.value[:3])


def test_padding_and_invalid_rows():
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, "ff")
    ids = c.ids.copy()
    ids[2] = -1
    value, status = h(c.words, ids)
    assert np.isnan(value[2]) and status[2] == 1
    want = wanted(c, "ff")
    keep = np.arange(len(ids)) != 2
    assert same(value[keep], want[keep]) and not status[keep].any()
    ids[5] = len(c.suite)
    with pytest.raises(ValueError, match="RowHeuristic"):
        h(c.words, ids)
    assert h(c.words[:0], ids[:0]).value.shape == (0,)
    with pytest.raises(ValueError, match="needs task ids"):
        h(c.words)


def test_pools_give_equal_values():
    c = heuristic_rows()
    want = rl.RowHeuristic(c.suite, "set_additive")(c.words, c.ids)
    for threads in (1, 2, 5):
        got = rl.RowHeuristic(c.suite, "set_additive", pool=rl.ThreadPool(threads))(c.words, c.ids)
        assert same(got.value, want.value)


def test_counters_and_refusals():
    c = heuristic_rows()
    counters = rl.RowHeuristic(c.suite, "ff").counters
    assert counters["instances"] == len(c.suite)
    assert counters["propositions"] > 0 and counters["operators"] > 0 and counters["ground_actions"] > 0
    assert counters["grounding_seconds"] >= 0
    for kind in ("lmcut", "lmcount"):
        with pytest.raises(ValueError, match="mymyr.search.Heuristic"):
            rl.RowHeuristic(c.suite, kind)
    with pytest.raises(ValueError, match="unknown heuristic"):
        rl.RowHeuristic(c.suite, "perfect")
    with pytest.raises(ValueError, match="costs"):
        rl.RowHeuristic(c.suite, "ff", costs="cheap")
    with pytest.raises(ValueError, match="instance 0.*max_operators"):
        rl.RowHeuristic(c.suite, "ff", max_operators=3)
    assert repr(rl.RowHeuristic(c.suite, "h2")).startswith("RowHeuristic('h2'")


@pytest.mark.parametrize("kind", ["ff", "h2", "goal_count"])
def test_pickles_by_its_arguments(kind):
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, kind, costs="unit", pool=rl.ThreadPool(2))
    got = pickle.loads(pickle.dumps(h))
    assert got.kind == kind and got.counters["instances"] == len(c.suite)
    assert same(got(c.words, c.ids).value, h(c.words, c.ids).value)
    task = text_task("depot__p02")
    for source in (task, rl.TaskTable([task, task])):
        h = rl.RowHeuristic(source, kind)
        got = pickle.loads(pickle.dumps(h))
        rows = np.asarray(task.encode([task.initial_state]))[0]
        ids = np.zeros(1, np.int32)
        assert same(got(rows, ids).value, h(rows, ids).value) and got(rows, ids).status.tolist() == [0]
