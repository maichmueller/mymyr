"""rl.RowHeuristic on host rows: the values of the delete-relaxation heuristics equal mymyr.search.Heuristic's of each
state, rounded to float32, with every cost mode, goals given as masks, pools of threads, padding and invalid rows, and
the errors of a heuristic that cannot be made. The framework parts (torch, JAX) are in test_rl_row_heuristic_torch.py
and test_rl_row_heuristic_jax.py."""

import pickle

import numpy as np
import pytest

import mymyr
from mymyr import datasets, rl, search
from conftest import text_task
from heuristic_rows import heuristic_rows, wanted
from perfect_rows import check_values, outside_rows, padded_rows, perfect_rows, roads_problem, roads_task, rows_of

KINDS = ["max", "add", "ff", "set_additive", "h2", "lmcut"]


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
    assert same(given.status, own.status)
    if kind == "lmcut":  # its ties among goal literals are broken in ascending order under masks, in the goal's without
        # as a search values the same goal passed as goal=, a goal of atoms
        tasks = c.suite.tasks
        want = [mymyr.search.astar(tasks[g], start=s, heuristic="lmcut", goal=tasks[g].goal_condition, max_expanded=1).initial_h
                for g, s in zip(c.ids, c.states)]
        assert same(given.value, np.array(want, np.float64).astype(np.float32))
        assert not same(given.value, own.value)  # the orders differ in some states of these tasks
    else:
        assert same(given.value, own.value)
    zero = np.zeros((1, c.suite.words), np.uint64)  # one row of masks for every row: the empty goal
    assert not h(c.words, c.ids, goals=(zero, zero)).value.any()
    wide = np.full((1, c.suite.words), ~np.uint64(0))
    with pytest.raises(ValueError, match="goal"):
        h(c.words, c.ids, goals=(wide, zero))
    value, status = h(c.words[:3], c.ids[:3], goals=(pos[:3], neg[:3]))
    assert same(value, given.value[:3])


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
    with pytest.raises(ValueError, match="path to a state.*mymyr.search.Heuristic"):
        rl.RowHeuristic(c.suite, "lmcount")
    with pytest.raises(ValueError, match="RowHeuristic.perfect"):
        rl.RowHeuristic(c.suite, "perfect")
    with pytest.raises(ValueError, match="unknown heuristic"):
        rl.RowHeuristic(c.suite, "best")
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


@pytest.mark.parametrize("costs", ["auto", "unit", "real"])
def test_perfect_values_are_the_goal_distances(costs):
    c = perfect_rows()
    h = rl.RowHeuristic.perfect(c.suite, c.spaces, costs=costs)
    check_values(c, *h(c.words, c.ids), costs)
    assert h.kind == "perfect" and h.table is c.suite and h.counters["instances"] == len(c.suite)
    assert np.isinf(c.auto).any() and (c.unit != c.real).any()  # dead ends and costs that are not the unit ones
    # as mymyr.search.Heuristic.perfect values every state of every space
    for g, (task, space) in enumerate(zip(c.suite.tasks, c.spaces)):
        single = search.Heuristic.perfect(space, costs=costs)
        states = [space.state(i) for i in range(space.num_states)]
        want = np.array([single(s) for s in states], np.float64).astype(np.float32)
        words = rows_of(c.suite, np.asarray(space.arrays()["state_words"]).reshape(space.num_states, -1), task)
        got = h(words, np.full(space.num_states, g, np.int32))
        assert same(got.value, want) and not got.status.any()


def test_perfect_does_not_read_padding_words():
    c = perfect_rows()
    h = rl.RowHeuristic.perfect(c.suite, c.spaces)
    check_values(c, *h(padded_rows(c), c.ids))


def test_perfect_states_outside_missing_spaces_and_padding():
    c = perfect_rows()
    h = rl.RowHeuristic.perfect(c.suite, c.spaces)
    rows, ids = outside_rows(c)
    value, status = h(rows, ids)
    assert np.isnan(value).all() and status.tolist() == [64] * len(ids)
    counters = np.flatnonzero(c.ids == 1)[:4]  # a numeric word alone tells these rows from their states
    moved = c.words[counters].copy()
    moved[:, c.suite.words] = np.array(100.5, np.float64).view(np.uint64)
    assert h(moved, c.ids[counters]).status.tolist() == [64] * 4

    some = rl.RowHeuristic.perfect(c.suite, [c.spaces[0], None, c.spaces[2], None])
    value, status = some(c.words, c.ids)
    held = np.isin(c.ids, [0, 2])
    assert same(value[held], c.auto[held]) and not status[held].any()
    assert np.isnan(value[~held]).all() and (status[~held] == 64).all()

    ids = c.ids.copy()
    ids[2] = -1
    value, status = h(c.words, ids)
    assert np.isnan(value[2]) and status[2] == 1 and same(np.delete(value, 2), np.delete(c.auto, 2))
    ids[5] = len(c.suite)
    with pytest.raises(ValueError, match="RowHeuristic"):
        h(c.words, ids)
    assert h(c.words[:0], ids[:0]).value.shape == (0,)
    with pytest.raises(ValueError, match="needs task ids"):
        h(c.words)


def test_perfect_spaces_of_every_form():
    c = perfect_rows()
    first = c.suite.tasks[0]
    one = rl.RowHeuristic.perfect(first, c.spaces[0])  # one space for a table of one instance
    held = c.ids == 0
    assert same(one(c.words[held][:, :1]).value, c.auto[held])
    assert one([first.initial_state]).value.tolist() == [3]
    results = datasets.generate_many(c.suite.tasks, remove_if_unsolvable=False)
    check_values(c, *rl.RowHeuristic.perfect(c.suite, results)(c.words, c.ids))
    gripper = datasets.KnowledgeBase([c.suite.tasks[0], c.suite.tasks[3]], remove_if_unsolvable=False)
    value, status = rl.RowHeuristic.perfect(c.suite, gripper)(c.words, c.ids)
    held = np.isin(c.ids, [0, 3])
    assert same(value[held], c.auto[held]) and (status[~held] == 64).all() and not status[held].any()
    # the space of an equal task serves: the same problem, instantiated anew
    spaces = [*c.spaces[:2], datasets.state_space(roads_task(), remove_if_unsolvable=False), c.spaces[3]]
    check_values(c, *rl.RowHeuristic.perfect(c.suite, spaces)(c.words, c.ids))
    threads = rl.RowHeuristic.perfect(c.suite, c.spaces, pool=rl.ThreadPool(3))
    check_values(c, *threads(c.words, c.ids))
    got = pickle.loads(pickle.dumps(rl.RowHeuristic.perfect(c.suite, c.spaces, costs="unit")))
    assert got.kind == "perfect"
    check_values(c, *got(c.words, c.ids), "unit")


def test_perfect_refusals():
    c = perfect_rows()
    with pytest.raises(ValueError, match="instances 0, 1"):
        rl.RowHeuristic.perfect(c.suite, [c.spaces[1], c.spaces[0], None, None])
    with pytest.raises(ValueError, match="one state space.*4 instances, 1 spaces"):
        rl.RowHeuristic.perfect(c.suite, [c.spaces[0]])
    with pytest.raises(TypeError, match="space of instance 0"):
        rl.RowHeuristic.perfect(c.suite, [1, None, None, None])
    with pytest.raises(TypeError, match="spaces must be"):
        rl.RowHeuristic.perfect(c.suite, 7)
    cut = datasets.generate(c.suite.tasks[0], max_states=3)
    with pytest.raises(ValueError, match=r"instances 0 \(out_of_states\).*cut off"):
        rl.RowHeuristic.perfect(c.suite, [cut, None, None, None])
    with pytest.raises(ValueError, match="knowledge base"):
        rl.RowHeuristic.perfect(c.suite.tasks[0], datasets.KnowledgeBase([c.suite.tasks[3]]))
    h = rl.RowHeuristic.perfect(c.suite, c.spaces)
    masks = rl.goal_masks(c.suite, c.ids)
    with pytest.raises(ValueError, match="takes no goal masks"):
        h(c.words, c.ids, goals=masks)
    with pytest.raises(ValueError, match="costs"):
        rl.RowHeuristic.perfect(c.suite, c.spaces, costs="cheap")
    # a task with other facts is another task
    domain = mymyr.Domain.from_string(
        "(define (domain d) (:requirements :strips) (:predicates (p) (q))"
        " (:action a :parameters () :precondition (p) :effect (q)))")
    have, want = (mymyr.Task(domain.instantiate_string(f"(define (problem i) (:domain d) (:init {init}) (:goal (q)))"))
                  for init in ("(p)", ""))
    with pytest.raises(ValueError, match="another task"):
        rl.RowHeuristic.perfect(want, datasets.state_space(have))


def test_optimal_actions_from_the_values_of_successors():
    """The actions that lead on a cheapest way are those whose cost plus the value of the successor is the value."""
    c = perfect_rows()
    gripper = rl.TaskTable([c.suite.tasks[0], c.suite.tasks[3]])
    spaces = [c.spaces[0], c.spaces[3]]
    h = rl.RowHeuristic.perfect(gripper, spaces)
    for g, space in enumerate(spaces):
        rows = np.asarray(space.arrays()["state_words"]).reshape(space.num_states, -1)
        ids = np.full(space.num_states, g, np.int32)
        x = rl.expand(gripper, rows, ids)
        best = -rl.segment_max(-(1 + h(x.succ, ids[x.parent]).value), x.offsets)
        value = h(rows, ids).value
        goal = rl.is_goal(gripper, rows, ids)
        assert np.array_equal(best[~goal], value[~goal]) and not value[goal].any()


def test_perfect_action_costs_of_a_space_follow_the_successors_of_expand():
    c = perfect_rows()
    task, space = c.suite.tasks[1], c.spaces[1]  # counters, whose actions have different costs
    h = rl.RowHeuristic.perfect(task, space)
    arrays = space.arrays()
    rows = np.asarray(arrays["state_words"]).reshape(space.num_states, -1)
    x = rl.expand(task, rows)
    assert np.array_equal(x.offsets, np.asarray(arrays["forward_offsets"]))
    q = np.asarray(arrays["costs"], np.float32) + h(x.succ).value
    goal = rl.is_goal(task, rows)
    best = -rl.segment_max(-q, x.offsets)
    assert np.array_equal(best[~goal], h(rows).value[~goal]) and len(np.unique(arrays["costs"])) > 1
