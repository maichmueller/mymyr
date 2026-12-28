"""mymyr.rl.jax.IwLookahead: on the CPU and on CUDA, eager and compiled, the trees and paths of mymyr.rl.IwLookahead,
byte for byte, and tree inputs whose encodings are those of the NumPy trees' horizons; calls without a wait for the
device, and the whole loop of a lookahead, an encoding of its trees, a network and a step of the environments in one
lax.scan. The CUDA cases skip without a device."""

import numpy as np
import pytest

from mymyr import encoding, rl
from conftest import ROOT, no_host_waits
from test_rl_batch_search_jax import DEVICES, device_of, halves
from test_rl_batch_search import past_int32
from test_rl_lookahead import load, mymyr, starts_of
from test_rl_lookahead_torch import TASKS, rows_of

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
rj = pytest.importorskip("mymyr.rl.jax")

TREES = ("states", "parent", "schema", "binding", "index", "depth", "flags", "goal", "count", "status", "expanded",
         "generated", "task_ids", "search")


def equal_trees(got, want):
    for name in TREES:
        a = np.asarray(getattr(want, name))
        b = np.asarray(getattr(got, name))
        if name == "states":
            a = halves(a)
        np.testing.assert_array_equal(b, a, err_msg=name)


def equal_paths(got, want):
    for a, b, name in zip(got, want, want._fields):
        np.testing.assert_array_equal(np.asarray(a), b, err_msg=name)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("domain,problem", TASKS)
def test_trees_paths_and_tree_inputs_as_numpy(device, domain, problem):
    device = device_of(device)
    task = load(domain, problem)
    table = rl.as_table(task)
    starts = rows_of(table, starts_of(task, count=5, seed=8))
    for max_nodes, options in [(1, {}), (90, {"root_successors": False}), (90, {"parents": 3, "max_depth": 3}),
                               (300, {"stop_at_goal": False})]:
        options = {"searches": 5, "max_nodes": max_nodes, **options}
        reference = rl.IwLookahead(table, **options)
        look = rj.IwLookahead(table, device=device, **options)
        want = reference(starts)  # (views of the reference's memory)
        # rows in host memory, and on the device
        given = jax.device_put(halves(starts), device)
        for states in (starts, given):
            got = look(states)
            equal_trees(got, want)
        got.check()
        node = np.minimum(want.count - 1, [0, 3, 1000, 7, 1]).astype(np.int32)
        node[2] = -1
        equal_paths(got.paths(jax.device_put(node, device), 6), want.paths(node, 6))
        compiled = jax.jit(lambda s: look(s, steps=7))(given)
        equal_trees(compiled, rl.IwLookahead(table, **options)(starts, steps=7))
        equal_trees(jax.jit(look.__call__)(given), want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["full", "action"])
def test_tree_inputs_encode_like_the_horizons(device, mode):
    from mymyr.encoding import jax as encoding_jax

    device = device_of(device)
    task = load("blocks", "probBLOCKS-8-0")
    table = rl.as_table(task)
    starts = rows_of(table, starts_of(task, count=4, seed=6))
    encoder = encoding.FlatHorizonEncoder(table, horizon_mode=mode, parent_relation=True)
    want = encoder.encode(rl.IwLookahead(table, searches=4, max_nodes=30)(starts).horizon())
    trees = rj.IwLookahead(table, searches=4, max_nodes=30, device=device)(starts)
    capacities = {"graphs": 4, "entities": len(want.entity_ref), "args": len(want.relation_args),
                  "targets": len(want.target_entity), "collections": {"tree": 4 * 30}}
    batch = encoding_jax.encode(encoder, task_ids=trees.task_ids, inputs={"tree": trees.tree()},
                                capacities=capacities)
    for name in ("entity_ref", "entity_role", "relation_args", "relation_counts", "target_entity"):
        np.testing.assert_array_equal(np.asarray(getattr(batch, name)), getattr(want, name), err_msg=name)
    # a tree with more nodes than the input holds is an empty graph
    small = trees.tree(8)
    assert (np.asarray(small["nodes"]["count"]) == -1).all()
    assert small["nodes"]["state"].shape == (4, 8, 2 * table.words) and small["edges"]["src"].shape == (4, 7)


@pytest.mark.parametrize("jitted", [False, True])
def test_a_value_past_int32_fails_the_lookahead(jitted):
    device = device_of("cuda")
    look = rj.IwLookahead(rl.as_table(past_int32()), searches=3, max_nodes=10, device=device)
    trees = (jax.jit(look.__call__) if jitted else look)()
    assert np.all(np.asarray(trees.status) == rl.BatchSearchResult.FAILED)
    with pytest.raises(OverflowError, match="not an int32"):
        trees.check()


@pytest.mark.parametrize("device", DEVICES)
def test_suites_goals_numeric_tables_and_invalid_starts(device):
    device = device_of(device)
    blocks, gripper = load("blocks", "smedium"), load("gripper", "p02")
    suite = rl.TaskSuite([rl.TaskTable([blocks]), rl.TaskTable([gripper])])
    ids = np.array([1, 0, 0, 1, 1], np.int32)
    want = rl.IwLookahead(suite, searches=5, max_nodes=60)(task_ids=ids)
    look = rj.IwLookahead(suite, searches=5, max_nodes=60, device=device)
    got = look(task_ids=jax.device_put(ids, device))
    for d in range(2):
        equal_trees(got[d], want[d])
    with pytest.raises(ValueError, match="split by domain"):
        jax.jit(lambda x: look(task_ids=x))(jax.device_put(ids, device))

    table = rl.TaskTable([blocks, load("blocks", "probBLOCKS-8-0")])
    reference = rl.IwLookahead(table, searches=4, max_nodes=80)
    look = rj.IwLookahead(table, searches=4, max_nodes=80, device=device)
    ids = np.array([1, 0, 1, 0], np.int32)
    full = reference(task_ids=ids)
    rows = np.array(full.states[:, 0])
    positive = np.array([full.states[b, int(full.count[b]) // 2] for b in range(4)])
    goals = (positive, np.zeros_like(positive))
    want = reference(rows, ids, goals)
    got = look(rows, ids, goals)
    equal_trees(got, want)
    np.testing.assert_array_equal(np.asarray(got.goals[0]), halves(want.goals[0]))
    with pytest.raises(ValueError, match="task id 7"):
        look(rows, np.array([7, 0, 1, 0]))
    with pytest.raises(ValueError, match="jax.vmap"):
        jax.vmap(look.__call__)(jnp.zeros((2, 4, 2 * table.words), jnp.uint32), jnp.zeros((2, 4), jnp.int32))
    # traced inputs are not read: an unknown instance and atoms that an instance does not have fail their tree
    bad = rows.copy()
    bad[2] = ~np.uint64(0)
    got = jax.jit(look.__call__)(jax.device_put(halves(bad), device), jax.device_put(np.array([1, 7, 1, 0]), device))
    status = np.asarray(got.status)
    assert list(status == rl.BatchSearchResult.FAILED) == [False, True, True, False]
    assert list(np.asarray(got.count)[1:3]) == [1, 1]
    with pytest.raises(ValueError, match="search 1: the start state or its task id is invalid"):
        got.check()

    task = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-counters.txt"))
    table = rl.as_table(task)
    starts = rows_of(table, starts_of(task, seed=9))
    want = rl.IwLookahead(table, searches=4, max_nodes=100)(starts)
    look = rj.IwLookahead(table, searches=4, max_nodes=100, device=device)
    got = look(starts)
    equal_trees(got, want)
    with pytest.raises(ValueError, match="numeric state rows"):
        got.tree()
    # a jitted lookahead over a numeric table waits for nothing
    other = rows_of(table, starts_of(task, seed=12))
    run = jax.jit(look.__call__)
    run(jax.device_put(halves(starts), device))
    jax.block_until_ready(run(jax.device_put(halves(starts), device)).count)
    given = jax.device_put(halves(other), device)
    with no_host_waits(device.platform == "gpu"):
        got = run(given)
    equal_trees(got, rl.IwLookahead(table, searches=4, max_nodes=100)(other))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "int8", "int16", "int32"])
def test_task_ids_of_every_integer_type(device, dtype):
    device = device_of(device)
    tasks = [load("blocks", "smedium"), load("blocks", "probBLOCKS-8-0")]
    # more instances than the narrow types hold
    for table in (rl.TaskTable(tasks), rl.TaskTable(tasks * 150)):
        want = rl.IwLookahead(table, searches=2, max_nodes=20)(task_ids=np.array([1, 0]))
        look = rj.IwLookahead(table, searches=2, max_nodes=20, device=device)
        ids = jax.device_put(jnp.array([1, 0], dtype), device)
        equal_trees(look(task_ids=ids), want)
        equal_trees(jax.jit(lambda i: look(task_ids=i))(ids), want)


@pytest.mark.parametrize("device", DEVICES)
def test_numpy_task_ids_are_checked_beside_traced_states(device):
    device = device_of(device)
    table = rl.TaskTable([load("blocks", "smedium"), load("blocks", "probBLOCKS-8-0")])
    look = rj.IwLookahead(table, searches=2, max_nodes=20, device=device)
    want = rl.IwLookahead(table, searches=2, max_nodes=20)(task_ids=np.array([1, 0]))
    states = jax.device_put(halves(np.array(want.states[:, 0])), device)
    equal_trees(jax.jit(lambda s: look(s, np.array([1, 0], np.uint64)))(states), want)
    for ids, message in [([7, 0], "task id 7 of search 0"), ([2**32 + 1, 0], "task id 4294967297 of search 0"),
                         ([1, -5], "task id -5 of search 1")]:
        with pytest.raises(ValueError, match=message):
            jax.jit(lambda s: look(s, np.array(ids, np.int64)))(states)
        with pytest.raises(ValueError, match=message):
            look(states, np.array(ids, np.int64))


@pytest.mark.parametrize("device", DEVICES)
def test_invalid_starts_of_a_table_whose_goals_need_the_host(device):
    device = device_of(device)
    task = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-block-grouping.txt"))
    table = rl.as_table(task)
    want = rl.IwLookahead(table, searches=3, max_nodes=50)()
    look = rj.IwLookahead(table, searches=3, max_nodes=50, device=device)
    run = jax.jit(lambda i: look(task_ids=i))
    equal_trees(run(jax.device_put(np.zeros(3, np.int32), device)), want)
    ids = jax.device_put(np.array([0, 7, 0], np.int32), device)
    # a traced id and, eager, an array of a GPU are not read (an eager array of the CPU is checked)
    for got in [run(ids)] + ([look(task_ids=ids)] if device.platform == "gpu" else []):
        status = np.asarray(got.status)
        assert status[1] == rl.BatchSearchResult.FAILED and list(status[[0, 2]]) == list(want.status[[0, 2]])
        assert int(got.count[1]) == 1 and np.asarray(got.task_ids).tolist() == [0, 0, 0]
        for name in ("states", "parent", "schema", "binding", "depth", "flags"):
            a = np.asarray(getattr(want, name))
            np.testing.assert_array_equal(np.asarray(getattr(got, name))[[0, 2]],
                                          (halves(a) if name == "states" else a)[[0, 2]], err_msg=name)
        with pytest.raises(ValueError, match="search 1: the start state or its task id is invalid"):
            got.check()


def test_calls_do_not_wait():
    device = device_of("cuda")
    task = load("blocks", "probBLOCKS-8-0")
    table = rl.as_table(task)
    starts = rows_of(table, starts_of(task, count=5, seed=10))
    want = rl.IwLookahead(table, searches=5, max_nodes=120)(starts)
    look = rj.IwLookahead(table, searches=5, max_nodes=120, device=device)
    given = jax.device_put(halves(starts), device)
    node = jax.device_put(np.ones(5, np.int32), device)

    @jax.jit
    def run(states):
        trees = look(states, steps=60)
        return trees, trees.paths(node, 4), trees.tree()

    run(given)
    with no_host_waits():
        trees, path, tree = run(given)
        jax.block_until_ready((trees, path, tree))
    equal_trees(trees, rl.IwLookahead(table, searches=5, max_nodes=120)(starts, steps=60))
    with no_host_waits(first=True):
        eager = look(given, steps=60)
    with no_host_waits():
        eager = look(given, steps=60)
    equal_trees(eager, rl.IwLookahead(table, searches=5, max_nodes=120)(starts, steps=60))
    assert int(np.asarray(want.count).max()) >= int(np.asarray(trees.count).max())


@pytest.mark.parametrize("device", DEVICES)
def test_the_whole_loop_in_one_scan(device):
    """Lookahead from the states of the environments, the encoding of the trees, a network that scores the nodes, a
    chosen node per environment and step_path along its path, in one lax.scan."""
    from mymyr.encoding import jax as encoding_jax

    device = device_of(device)
    task = load("blocks", "probBLOCKS-8-0")
    table = rl.as_table(task)
    B, N, T, R = 6, 40, 8, 3
    env = rj.Env(table, device=device)
    key = jax.device_put(jax.random.key(0), device)
    state = env.reset(key, B)[0]
    look = rj.IwLookahead(table, searches=B, max_nodes=N, device=device)
    encoder = encoding.FlatHorizonEncoder(table, horizon_mode="full")
    start = np.array(state.states).view(np.uint64)
    sizes = encoder.encode(rl.IwLookahead(table, searches=B, max_nodes=N)(start).horizon())
    capacities = {"graphs": B, "entities": 3 * len(sizes.entity_ref), "args": 3 * len(sizes.relation_args),
                  "targets": 3 * len(sizes.target_entity), "collections": {"tree": B * N}}

    def choose(state, _):
        trees = look(state.states, state.task_ids, steps=N)
        batch = encoding_jax.encode(encoder, task_ids=trees.task_ids, inputs={"tree": trees.tree()},
                                    capacities=capacities)
        E = batch.entity_ref.shape[0]
        args = jnp.clip(batch.relation_args, 0, E - 1)
        degree = jnp.zeros(E).at[args].add(1.0)
        targets = jnp.clip(batch.target_entity, 0, E - 1)
        nodes = batch.entity_ref[targets]
        scores = jnp.where(nodes > 0, degree[targets] + 0.125 * nodes, -jnp.inf)
        best = rl.segment_argmax(scores, batch.target_offsets)
        at = batch.target_offsets[:-1] + jnp.maximum(best, 0)
        node = jnp.where(best >= 0, nodes[at], -1)
        path = trees.paths(node, T)
        state, out = env.step_path(state, path.schema, path.binding, path.index, path.length)
        chosen = trees.states[jnp.arange(B), jnp.maximum(node, 0)]
        return state, (state.states, chosen, node, path.length, out.terminated | out.truncated)

    run = jax.jit(lambda s: jax.lax.scan(choose, s, None, length=R))
    run(state)
    with no_host_waits(device.platform != "cpu"):
        final, (after, chosen, node, length, done) = run(state)
        jax.block_until_ready(after)
    assert (np.asarray(node) > 0).all()
    stays = ~np.asarray(done) & (np.asarray(length) <= T)
    assert stays.any()
    np.testing.assert_array_equal(np.asarray(after)[stays], np.asarray(chosen)[stays])
