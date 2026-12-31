"""rl.IwLookahead: each tree is, node for node, that of search.iw(max_width=1, tree="nodes") from its start (with
root_successors=False that of search.iw_pass(1, tree="nodes")), whatever the capacities of a step and the other starts;
its paths lead to its nodes and its horizons encode like the trees of the host searches."""

import random

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl, search
from conftest import ROOT, assert_same

PDDL = ROOT / "tests/data/pddl"
TASKS = [
    ("beacons", "p02"),
    ("blocks", "smedium"),
    ("blocks", "probBLOCKS-8-0"),
    ("counters", "p02"),
    ("delivery", "test_problem"),
    ("features", "p04"),
    ("goals", "conjunctive"),
    ("goals", "contradiction"),
    ("goals", "exists_forall"),
    ("gripper", "p02"),
    ("logistics00", "probLOGISTICS-6-1"),
    ("philosophers", "p03-phil4-one-blocked"),
    ("relay", "p01"),
    ("triage", "p01"),
    ("visitall", "test_problem"),
]
EXPANDED, GOAL, SKIPPED = 1, 2, 4  # search.TreeNodeFlag

_tasks: dict = {}


def load(domain, problem):
    if (domain, problem) not in _tasks:
        _tasks[domain, problem] = mymyr.Task.from_pddl(PDDL / domain / "domain.pddl", PDDL / domain / f"{problem}.pddl")
    return _tasks[domain, problem]


def starts_of(task, count=4, seed=0):
    """The initial state and states of random walks from it."""
    draw, out = random.Random(seed), [task.initial_state]
    while len(out) < count:
        state = task.initial_state
        for _ in range(draw.randrange(1, 9)):
            successors = state.successor_states()
            if not successors:
                break
            state = draw.choice(successors)
        out.append(state)
    return out


def host_search(task, start, max_nodes, root_successors=True, **options):
    """The tree of the host search, its status as rl.BatchSearchResult numbers it, and its counts."""
    options = {"tree": "nodes", "start": start, "max_states": max_nodes, **options}
    result = (search.iw(task, max_width=1, **options) if root_successors else search.iw_pass(task, 1, **options))
    width1 = result.passes[-1]
    status = getattr(rl.BatchSearchResult, result.status.name)
    return width1.tree, status, width1.stats.expanded, width1.stats.generated


def compare(trees, b, host, goal_flags=True):
    """Tree b of the lookahead is the host's tree."""
    tree, status, expanded, generated = host
    n, N = tree.num_nodes, trees.parent.shape[1]
    where = f"tree {b}"
    assert int(trees.count[b]) == n, where
    assert int(trees.status[b]) == status, where
    assert int(trees.expanded[b]) == expanded, where
    assert int(trees.generated[b]) == generated, where
    rows = tree.rows[:n]
    W = trees.states.shape[2] - tree.numeric_words  # the table's atom words
    words = min(W, tree.words)
    np.testing.assert_array_equal(trees.states[b, :n, :words], rows[:, :words], err_msg=where)
    assert not trees.states[b, :n, words:W].any() and not rows[:, words:tree.words].any(), where
    np.testing.assert_array_equal(trees.states[b, :n, W:], rows[:, tree.words:], err_msg=where)
    np.testing.assert_array_equal(trees.parent[b, :n], tree.parent, err_msg=where)
    np.testing.assert_array_equal(trees.depth[b, :n], tree.depth, err_msg=where)
    np.testing.assert_array_equal(trees.schema[b, :n], tree.schema, err_msg=where)
    L = tree.label_width
    np.testing.assert_array_equal(trees.binding[b, :n, :L], tree.binding, err_msg=where)
    assert (trees.binding[b, 1:n, L:] == -1).all(), where
    flags = trees.flags[b, :n] if goal_flags else trees.flags[b, :n] & ~np.uint8(GOAL)
    np.testing.assert_array_equal(flags, tree.node_flags, err_msg=where)
    np.testing.assert_array_equal(trees.goal[b, :n], (trees.flags[b, :n] & GOAL) >> 1, err_msg=where)
    for array in (trees.states, trees.schema, trees.binding, trees.index, trees.depth, trees.flags):
        assert not array[b, n:N].any(), where
    assert (trees.parent[b, n:N] == -1).all(), where


@pytest.mark.parametrize("domain,problem", TASKS)
@pytest.mark.parametrize("root_successors", [True, False])
def test_trees_are_those_of_the_host_searches(domain, problem, root_successors):
    task = load(domain, problem)
    starts = starts_of(task)
    for max_nodes in (1, 2, 3, 7, 40, 600):
        look = rl.IwLookahead(task, searches=len(starts), max_nodes=max_nodes, root_successors=root_successors)
        trees = look(starts)
        trees.check()
        for b, start in enumerate(starts):
            compare(trees, b, host_search(task, start, max_nodes, root_successors))


@pytest.mark.parametrize("domain,problem", [("blocks", "probBLOCKS-8-0"), ("gripper", "p02"), ("visitall",
                                                                                              "test_problem")])
@pytest.mark.parametrize("root_successors", [True, False])
def test_max_depth_and_stop_at_goal(domain, problem, root_successors):
    task = load(domain, problem)
    starts = starts_of(task, seed=1)
    for max_depth in (0, 1, 2, 4):
        for max_nodes in (5, 300):
            look = rl.IwLookahead(task, searches=len(starts), max_nodes=max_nodes, root_successors=root_successors,
                                  max_depth=max_depth)
            trees = look(starts)
            for b, start in enumerate(starts):
                compare(trees, b, host_search(task, start, max_nodes, root_successors, max_depth=max_depth))
    look = rl.IwLookahead(task, searches=len(starts), max_nodes=300, root_successors=root_successors,
                          stop_at_goal=False)
    trees = look(starts)
    table = rl.as_table(task)
    for b, start in enumerate(starts):
        compare(trees, b, host_search(task, start, 300, root_successors, goal=lambda s: False), goal_flags=False)
        n = int(trees.count[b])
        np.testing.assert_array_equal(trees.goal[b, :n], rl.is_goal(table, trees.states[b, :n]))


@pytest.mark.parametrize("domain,problem", [("blocks", "probBLOCKS-8-0"), ("logistics00", "probLOGISTICS-6-1"),
                                            ("visitall", "test_problem")])
def test_goal_masks(domain, problem):
    """A start whose goal is to reach some state of its own tree ends where the host search with that goal ends."""
    task = load(domain, problem)
    table = rl.as_table(task)
    starts = starts_of(task, seed=2)
    look = rl.IwLookahead(table, searches=len(starts), max_nodes=200)
    full = look(starts, goals=(np.zeros((len(starts), table.words), np.uint64),) * 2)
    # the empty goal holds in every start, which ends each tree at its root
    assert (full.status == rl.BatchSearchResult.SOLVED).all() and (full.count == 1).all()
    assert (full.expanded == 0).all() and (full.goal[:, 0] == 1).all()
    plain = look(starts)
    chosen = [int(n) // 2 for n in plain.count]
    targets = [task.decode(plain.states[b, k:k + 1].copy())[0] for b, k in enumerate(chosen)]
    positive = np.stack([plain.states[b, k] for b, k in enumerate(chosen)])
    trees = look(starts, goals=(positive, np.zeros_like(positive)))
    np.testing.assert_array_equal(trees.goals[0], positive)
    for b, start in enumerate(starts):
        atoms = {str(a) for a in targets[b].atoms()}
        host = host_search(task, start, 200, goal=lambda s: atoms <= {str(a) for a in s.atoms()})
        compare(trees, b, host)


@pytest.mark.parametrize("root_successors", [True, False])
def test_the_capacities_of_a_step_change_nothing(root_successors):
    task = load("blocks", "probBLOCKS-8-0")
    starts = starts_of(task, count=6, seed=3)
    reference = rl.IwLookahead(task, searches=6, max_nodes=150, root_successors=root_successors)(starts)
    for options in ({"parents": 1}, {"parents": 5}, {"parents": 1000}, {"parents": 6, "successors": 90},
                    {"pool": rl.ThreadPool(4)}):
        trees = rl.IwLookahead(task, searches=6, max_nodes=150, root_successors=root_successors, **options)(starts)
        for name in ("states", "parent", "schema", "binding", "index", "depth", "flags", "count", "status", "expanded",
                     "generated"):
            np.testing.assert_array_equal(getattr(trees, name), getattr(reference, name), err_msg=name)


def test_fixed_steps_give_prefixes():
    task = load("blocks", "probBLOCKS-8-0")
    starts = starts_of(task, seed=4)
    look = rl.IwLookahead(task, searches=4, max_nodes=150, parents=8)
    full = look(starts)
    nodes, count, status = full.parent.copy(), full.count.copy(), full.status.copy()
    states = full.states.copy()
    previous = np.ones(4, np.int32)
    for steps in (0, 1, 2, 5, 12, 400):
        trees = look(starts, steps=steps)
        assert (trees.count >= previous).all() or steps == 0
        previous = trees.count
        for b in range(4):
            n = int(trees.count[b])
            np.testing.assert_array_equal(trees.parent[b, :n], nodes[b, :n])
            np.testing.assert_array_equal(trees.states[b, :n], states[b, :n])
            if trees.status[b] == rl.BatchSearchResult.RUNNING:
                assert n <= count[b]
            else:
                assert n == count[b] and trees.status[b] == status[b]
    assert (trees.status == status).all()


def test_kept_trees_keep_their_instances_and_goals():
    """The arrays of the trees and the goals are copies, which a later call leaves as they are."""
    table = rl.TaskTable([load("blocks", "smedium"), load("blocks", "probBLOCKS-8-0")])
    look = rl.IwLookahead(table, searches=2, max_nodes=20)
    rows = np.array(look(task_ids=np.array([1, 0])).states[:, 0])
    masks = rows, np.zeros_like(rows)  # (the goals: the start states, whose atoms their instances have)
    kept = look(task_ids=np.array([1, 0]), goals=masks)
    look(task_ids=np.array([0, 0]), goals=(masks[1], masks[1]))
    np.testing.assert_array_equal(kept.task_ids, [1, 0])
    np.testing.assert_array_equal(kept.goals[0], masks[0])
    np.testing.assert_array_equal(kept.goals[1], masks[1])


def test_a_full_tree_with_goal_nodes_is_solved_only_with_stop_at_goal():
    task = load("blocks", "probBLOCKS-8-0")
    row = np.array(rl.IwLookahead(task, searches=1, max_nodes=60)().states[:, 5])
    goals = (row, np.zeros_like(row))
    stopped = rl.IwLookahead(task, searches=1, max_nodes=200)(goals=goals)
    assert stopped.status[0] == rl.BatchSearchResult.SOLVED and stopped.goal[0].sum() == 1
    for max_nodes, status in [(200, rl.BatchSearchResult.EXHAUSTED), (20, rl.BatchSearchResult.OUT_OF_STATES)]:
        trees = rl.IwLookahead(task, searches=1, max_nodes=max_nodes, stop_at_goal=False)(goals=goals)
        assert trees.status[0] == status and trees.goal[0].sum() == 1


def test_max_nodes_steps_end_the_trees_that_every_step_has_room_for():
    task = load("blocks", "probBLOCKS-8-0")
    starts = starts_of(task, seed=4)
    most = max(len(s.successor_states()) for s in starts) * 4  # (above the most successors of a state of the trees)
    room = rl.IwLookahead(task, searches=4, max_nodes=40, parents=4, successors=4 * most)
    assert (room(starts, steps=40).status != rl.BatchSearchResult.RUNNING).all()
    narrow = rl.IwLookahead(task, searches=4, max_nodes=40, parents=1)
    assert (narrow(starts, steps=40).status == rl.BatchSearchResult.RUNNING).any()


def test_a_lookahead_starts_from_its_own_trees():
    task = load("blocks", "probBLOCKS-8-0")
    for searches, max_nodes in [(1, 60), (1, 1), (4, 30)]:
        look = rl.IwLookahead(task, searches=searches, max_nodes=max_nodes)
        reference = rl.IwLookahead(task, searches=searches, max_nodes=max_nodes)
        k = max_nodes // 2
        for given in (lambda t: t.states[:, k], lambda t: t.states[0, :searches]):
            trees = look()
            rows = given(trees)
            if len(rows) != searches:  # (rows of one tree as the starts of all need a tree of that many nodes)
                continue
            want = reference(np.array(rows))
            got = look(rows)
            for name in ("states", "parent", "count", "status"):
                np.testing.assert_array_equal(getattr(got, name), getattr(want, name), err_msg=name)


def replay(table, row, task_id, path, length):
    """The row after the first `length` actions of a path, each checked against the expansion of the state."""
    state = row[None].copy()
    for k in range(length):
        rows = rl.expand(table, state, np.array([task_id], np.int32), framework="numpy")
        at = int(path.index[k])
        assert rows.schema[at] == path.schema[k]
        np.testing.assert_array_equal(rows.binding[at], path.binding[k])
        state = np.array(rows.succ[at:at + 1])
    return state[0]


def test_paths():
    task = load("logistics00", "probLOGISTICS-6-1")
    table = rl.as_table(task)
    starts = starts_of(task, seed=5)
    trees = rl.IwLookahead(table, searches=4, max_nodes=80)(starts)
    draw = random.Random(0)
    for length in (16, 1, 0):
        node = np.array([int(trees.count[0]) - 1, draw.randrange(int(trees.count[1])), -1, 0], np.int32)
        path = trees.paths(node, length)
        assert path.schema.shape == (4, length) and path.binding.shape == (4, length, table.label_width)
        for b in range(4):
            v = max(int(node[b]), 0)
            assert path.length[b] == trees.depth[b, v]
            steps = min(int(path.length[b]), length)
            assert (path.schema[b, steps:] == -1).all() and (path.index[b, steps:] == -1).all()
            own = rl.BatchPaths(path.schema[b], path.binding[b], path.index[b], None)
            reached = replay(table, trees.states[b, 0], 0, own, steps)
            if steps == path.length[b]:
                np.testing.assert_array_equal(reached, trees.states[b, v])
    for node in (10**6, 2**32 + 1, np.uint64(2**64 - 1)):  # outside the trees, also past the range of int32
        assert (trees.paths(np.full(4, node), 4).length == 0).all()


@pytest.mark.parametrize("mode", ["full", "action"])
@pytest.mark.parametrize("domain,problem", [("blocks", "probBLOCKS-8-0"), ("delivery", "test_problem")])
def test_horizons_encode_like_the_host_trees(domain, problem, mode):
    task = load(domain, problem)
    table = rl.as_table(task)
    starts = starts_of(task, seed=6)
    trees = rl.IwLookahead(table, searches=4, max_nodes=30)(starts)
    hosts = [host_search(task, s, 30)[0] for s in starts]
    counts = np.array([t.num_nodes for t in hosts], np.int32)
    by_hand = encoding.HorizonView(
        np.concatenate([np.asarray(t.rows)[:t.num_nodes, :table.words] for t in hosts]),
        np.concatenate([[0], np.cumsum(counts)]).astype(np.int32),
        np.concatenate([[0], np.cumsum(counts - 1)]).astype(np.int32),
        np.concatenate([t.parent[1:] for t in hosts]).astype(np.int32),
        np.concatenate([np.arange(1, t.num_nodes) for t in hosts]).astype(np.int32),
        np.concatenate([t.schema[1:] for t in hosts]).astype(np.int32),
        np.concatenate([t.binding[1:] for t in hosts]).astype(np.int32),
        np.zeros(4, np.int32))
    encoder = encoding.FlatHorizonEncoder(table, horizon_mode=mode, parent_relation=True)
    view = trees.horizon()
    assert view.nodes.shape == (4 * 30, table.words)
    np.testing.assert_array_equal(view.node_offsets, by_hand.node_offsets)
    np.testing.assert_array_equal(view.edge_offsets, by_hand.edge_offsets)
    assert_same(encoder.encode(view), encoder.encode(by_hand))


def test_suites_give_one_tree_set_per_domain():
    blocks, gripper = load("blocks", "smedium"), load("gripper", "p02")
    suite = rl.TaskSuite([rl.TaskTable([blocks]), rl.TaskTable([gripper])])
    ids = np.array([1, 0, 0, 1, 1], np.int32)
    look = rl.IwLookahead(suite, searches=5, max_nodes=60)
    out = look(task_ids=ids)
    assert isinstance(out, tuple) and len(out) == 2
    for d, task in enumerate((blocks, gripper)):
        trees = out[d]
        assert trees.domain == d
        np.testing.assert_array_equal(trees.search, np.flatnonzero(ids == d))
        np.testing.assert_array_equal(trees.task_ids, 0)
        host = host_search(task, task.initial_state, 60)
        for b in range(len(trees)):
            compare(trees, b, host)
        view = trees.horizon()
        assert view.nodes.shape[1] == suite.tables[d].words
        encoding.FlatHorizonEncoder(suite.tables[d], horizon_mode="action").encode(view)
    only = look(task_ids=np.zeros(5, np.int32))
    assert only[1] is None and len(only[0]) == 5


def test_numeric_tables():
    task = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-counters.txt"))
    table = rl.as_table(task)
    starts = starts_of(task, seed=7)
    for root_successors in (True, False):
        look = rl.IwLookahead(table, searches=4, max_nodes=100, root_successors=root_successors)
        trees = look(starts)
        assert trees.states.shape[2] == table.words + table.numeric_words
        for b, start in enumerate(starts):
            tree, status, expanded, generated = host_search(task, start, 100, root_successors)
            n = tree.num_nodes
            assert (int(trees.count[b]), int(trees.status[b])) == (n, status)
            assert (int(trees.expanded[b]), int(trees.generated[b])) == (expanded, generated)
            np.testing.assert_array_equal(trees.parent[b, :n], tree.parent)
            np.testing.assert_array_equal(trees.flags[b, :n], tree.node_flags)
            np.testing.assert_array_equal(trees.states[b, :n, table.words:], tree.rows[:n, tree.words:])
    with pytest.raises(ValueError, match="numeric state rows"):
        trees.horizon()


def test_refusals():
    blocks = load("blocks", "smedium")
    table = rl.as_table(blocks)
    for options, message in [({"searches": 0}, "searches"), ({"max_nodes": 0}, "max_nodes"),
                             ({"max_depth": -1}, "max_depth"), ({"parents": 0}, "parents"),
                             ({"successors": 0}, "successors")]:
        with pytest.raises(ValueError, match=f"mymyr: IwLookahead: {message}"):
            rl.IwLookahead(table, **{"searches": 2, "max_nodes": 8, **options})
    with pytest.raises(ValueError, match="algorithm"):
        rl.BatchSearch(table, "iw")
    look = rl.IwLookahead(table, searches=2, max_nodes=8)
    with pytest.raises(ValueError, match="task id 1"):
        look(task_ids=np.array([0, 1]))
    with pytest.raises(ValueError, match="one row per search"):
        look([blocks.initial_state])
    with pytest.raises(ValueError, match="steps"):
        look(steps=-1)
    with pytest.raises(ValueError, match="IwLookahead"):
        look(np.full((2, table.words), ~np.uint64(0)))
    trees = look()
    with pytest.raises(ValueError, match="node must be"):
        trees.paths(np.zeros(3, np.int32), 4)
    look()
    with pytest.raises(ValueError, match="later call"):
        trees.paths(np.zeros(2, np.int32), 4)
    with pytest.raises(ValueError, match="later call"):
        trees.horizon()
    # a successor row capacity below a state's successors
    trees = rl.IwLookahead(table, searches=2, max_nodes=50, successors=1)()
    assert (trees.status == rl.BatchSearchResult.FAILED).all()
    with pytest.raises(ValueError, match="successors=1"):
        trees.check()
