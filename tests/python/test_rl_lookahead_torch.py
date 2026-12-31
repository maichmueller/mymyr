"""mymyr.rl.torch.IwLookahead: on the CPU and on CUDA the trees, paths and horizons of mymyr.rl.IwLookahead, byte for
byte; on CUDA without a wait for the device, in captured CUDA graphs of the caller and of the lookahead, and in the whole
loop of a lookahead, an encoding of its trees, a network and a step of the environments. The CUDA cases skip without a
device."""

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, cuda_graph, no_host_waits
from test_rl_lookahead import load, starts_of
from test_rl_table import gpu_device

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")

DEVICES = ["cpu", "cuda"]
TREES = ("states", "parent", "schema", "binding", "index", "depth", "flags", "goal", "count", "status", "expanded",
         "generated", "task_ids", "search")
VIEW = ("nodes", "node_offsets", "edge_offsets", "edge_src", "edge_dst", "edge_schema", "edge_binding", "task_ids",
        "truncated")
TASKS = [("blocks", "probBLOCKS-8-0"), ("gripper", "p02"), ("logistics00", "probLOGISTICS-6-1")]


def device_of(name):
    return torch.device("cpu") if name == "cpu" else gpu_device()


def tensor(a, device):
    a = np.array(a)
    return torch.from_numpy(a.view(np.int64) if a.dtype == np.uint64 else a).to(device)


def host(a, like):
    a = a.cpu().numpy()
    return a.view(like.dtype) if like.dtype == np.uint64 else a


def rows_of(table, states, task_ids=None):
    """The state rows [B, words + numeric_words] of States."""
    out = np.zeros((len(states), table.words + table.numeric_words), np.uint64)
    look = rl.IwLookahead(table, searches=len(states), max_nodes=1)
    out[:] = look(states, task_ids).states[:, 0]
    return out


def equal_trees(got, want):
    for name in TREES:
        a = getattr(want, name)
        np.testing.assert_array_equal(host(getattr(got, name), np.asarray(a)), a, err_msg=name)


def equal_views(got, want):
    for name in VIEW:
        a, b = np.asarray(getattr(want, name)), host(getattr(got, name), np.asarray(getattr(want, name)))
        if name.startswith("edge_") and name != "edge_offsets":
            b = b[:len(a)]  # (a device keeps the capacity of the edge arrays)
        np.testing.assert_array_equal(b, a, err_msg=name)


def equal_paths(got, want):
    for a, b, name in zip(got, want, want._fields):
        np.testing.assert_array_equal(a.cpu().numpy(), b, err_msg=name)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("domain,problem", TASKS)
@pytest.mark.parametrize("root_successors", [True, False])
def test_trees_paths_and_horizons_as_numpy(device, domain, problem, root_successors):
    device = device_of(device)
    task = load(domain, problem)
    table = rl.as_table(task)
    starts = rows_of(table, starts_of(task, count=5, seed=8))
    for max_nodes, options in [(1, {}), (90, {}), (90, {"parents": 3, "max_depth": 3}),
                               (400, {"stop_at_goal": False})]:
        options = {"searches": 5, "max_nodes": max_nodes, "root_successors": root_successors, **options}
        reference = rl.IwLookahead(table, **options)
        look = rt.IwLookahead(table, device=device, **options)
        want = reference(starts)
        # rows on the device (which it reads there) and in host memory
        for given in (tensor(starts, device), starts):
            got = look(given)
            equal_trees(got, want)
            equal_views(got.horizon(), want.horizon())
            node = np.minimum(want.count - 1, [0, 3, 1000, 7, 1]).astype(np.int32)
            node[2] = -1
            equal_paths(got.paths(tensor(node, device), 6), want.paths(node, 6))
            wide = np.where(node < 0, node, node.astype(np.int64) + 2**32)  # outside the trees, not the nodes of their low 32 bits
            equal_paths(got.paths(tensor(wide, device), 6), want.paths(wide, 6))
        for steps in (0, 2, 7):
            equal_trees(look(tensor(starts, device), steps=steps), reference(starts, steps=steps))


@pytest.mark.parametrize("device", DEVICES)
def test_suites_goals_and_invalid_starts(device):
    device = device_of(device)
    blocks, gripper = load("blocks", "smedium"), load("gripper", "p02")
    suite = rl.TaskSuite([rl.TaskTable([blocks]), rl.TaskTable([gripper])])
    ids = np.array([1, 0, 0, 1, 1], np.int32)
    want = rl.IwLookahead(suite, searches=5, max_nodes=60)(task_ids=ids)
    look = rt.IwLookahead(suite, searches=5, max_nodes=60, device=device)
    got = look(task_ids=tensor(ids, device))
    for d in range(2):
        equal_trees(got[d], want[d])
        equal_views(got[d].horizon(), want[d].horizon())
    table = rl.TaskTable([blocks, load("blocks", "probBLOCKS-8-0")])
    reference = rl.IwLookahead(table, searches=4, max_nodes=80)
    look = rt.IwLookahead(table, searches=4, max_nodes=80, device=device)
    ids = np.array([1, 0, 1, 0], np.int32)
    full = reference(task_ids=ids)
    rows = np.array(full.states[:, 0])
    positive = np.array([full.states[b, int(full.count[b]) // 2] for b in range(4)])
    goals = (positive, np.zeros_like(positive))
    want = reference(rows, ids, goals)
    got = look(tensor(rows, device), tensor(ids, device), tuple(tensor(g, device) for g in goals))
    equal_trees(got, want)
    np.testing.assert_array_equal(host(got.goals[0], goals[0]), want.goals[0])
    if device.type == "cpu":
        with pytest.raises(ValueError, match="task id 7"):
            look(tensor(rows, device), tensor(np.array([7, 0, 1, 0], np.int32), device))
        return
    # a device does not read its starts: an unknown instance and atoms that an instance does not have fail their tree
    bad = rows.copy()
    bad[2] = ~np.uint64(0)
    got = look(tensor(bad, device), tensor(np.array([1, 7, 1, 0], np.int32), device))
    status = got.status.cpu().numpy()
    assert list(status == rl.BatchSearchResult.FAILED) == [False, True, True, False]
    assert list(got.count.cpu().numpy()[1:3]) == [1, 1]
    with pytest.raises(ValueError, match="search 1: the start state or its task id is invalid"):
        got.check()
    with pytest.raises(ValueError, match="task id 7"):
        look(rows, np.array([7, 0, 1, 0]))


@pytest.mark.parametrize("device", DEVICES)
def test_a_lookahead_starts_from_its_own_trees(device):
    """Starts and goals that are views of the trees of the lookahead, which the next start clears."""
    device = device_of(device)
    table = rl.as_table(load("blocks", "probBLOCKS-8-0"))
    for searches, max_nodes in [(1, 60), (1, 1), (4, 30)]:
        look = rt.IwLookahead(table, searches=searches, max_nodes=max_nodes, device=device)
        reference = rl.IwLookahead(table, searches=searches, max_nodes=max_nodes)
        k = max_nodes // 2
        for start in (lambda t: (t.states[:, k], None), lambda t: (t.states[0, :searches], None),
                      lambda t: (t.states[:, 0], (t.states[:, k], torch.zeros_like(t.states[:, k])))):
            rows, goals = start(look())
            if len(rows) != searches:  # (rows of one tree as the starts of all need a tree of that many nodes)
                continue
            own = np.zeros(tuple(rows.shape), np.uint64)
            given = None if goals is None else tuple(host(g, own) for g in goals)
            want = reference(host(rows, own), goals=given)
            equal_trees(look(rows, goals=goals), want)


def test_a_captured_lookahead_of_your_own_starts_from_its_trees():
    device = gpu_device()
    table = rl.as_table(load("blocks", "probBLOCKS-8-0"))
    look = rt.IwLookahead(table, searches=1, max_nodes=30, device=device)
    reference = rl.IwLookahead(table, searches=1, max_nodes=30)
    trees = look()
    look(trees.states[:, 3], steps=30)  # (sizes the scratch)
    trees = look()
    graph = torch.cuda.CUDAGraph()
    with cuda_graph(graph):
        ahead = look(trees.states[:, 3], steps=30)
    look()  # the trees of the initial state, whose node 3 the graph reads
    row = np.array(reference().states[:, 3])
    with no_host_waits():
        graph.replay()
    equal_trees(ahead, reference(row))


@pytest.mark.parametrize("device", DEVICES)
def test_kept_trees_keep_their_instances_and_goals(device):
    device = device_of(device)
    table = rl.TaskTable([load("blocks", "smedium"), load("blocks", "probBLOCKS-8-0")])
    look = rt.IwLookahead(table, searches=2, max_nodes=20, device=device)
    rows = look(task_ids=torch.tensor([1, 0], device=device)).states[:, 0].clone()
    zero = torch.zeros_like(rows)  # (the goals: the start states, whose atoms their instances have)
    kept = look(task_ids=torch.tensor([1, 0], device=device), goals=(rows, zero))
    look(task_ids=torch.tensor([0, 0], device=device), goals=(zero, zero))
    assert kept.task_ids.tolist() == [1, 0]
    assert torch.equal(kept.goals[0], rows) and torch.equal(kept.goals[1], zero)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "uint64", "int8", "int16", "int64"])
def test_task_ids_of_every_integer_type(device, dtype):
    device = device_of(device)
    dtype = getattr(torch, dtype)
    tasks = [load("blocks", "smedium"), load("blocks", "probBLOCKS-8-0")]
    # more instances than the narrow types hold
    for table in (rl.TaskTable(tasks), rl.TaskTable(tasks * 150)):
        look = rt.IwLookahead(table, searches=2, max_nodes=20, device=device)
        want = rl.IwLookahead(table, searches=2, max_nodes=20)(task_ids=np.array([1, 0]))
        equal_trees(look(task_ids=torch.tensor([1, 0], device=device).to(dtype)), want)


@pytest.mark.parametrize("device", DEVICES)
def test_numeric_tables(device):
    device = device_of(device)
    task = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-counters.txt"))
    table = rl.as_table(task)
    starts = rows_of(table, starts_of(task, seed=9))
    want = rl.IwLookahead(table, searches=4, max_nodes=100)(starts)
    look = rt.IwLookahead(table, searches=4, max_nodes=100, device=device)
    got = look(tensor(starts, device))
    equal_trees(got, want)
    with pytest.raises(ValueError, match="numeric state rows"):
        got.horizon()
    if device.type == "cuda":
        x = tensor(starts, device)
        with no_host_waits():
            look(x, steps=2)
        captured = look.capture(tensor(starts, device), steps=100)
        other = rows_of(table, starts_of(task, seed=12))
        for rows in (other, starts):
            x = tensor(rows, device)
            with no_host_waits():
                trees = captured(x)
            equal_trees(trees, rl.IwLookahead(table, searches=4, max_nodes=100)(rows))


def test_calls_do_not_wait():
    device = gpu_device()
    task = load("blocks", "probBLOCKS-8-0")
    table = rl.as_table(task)
    starts = rows_of(table, starts_of(task, count=5, seed=10))
    want = rl.IwLookahead(table, searches=5, max_nodes=120)(starts)
    look = rt.IwLookahead(table, searches=5, max_nodes=120, device=device)
    rows = tensor(starts, device)
    with no_host_waits(first=True):
        look(rows, steps=2)
    steps = 0
    while (look(rows, steps=steps).status == rl.BatchSearchResult.RUNNING).any():
        steps += 1
    node = torch.ones(5, dtype=torch.int32, device=device)
    with no_host_waits():
        got = look(rows, steps=steps)
        view = got.horizon()
        path = got.paths(node, 4)
    equal_trees(got, want)
    equal_views(view, want.horizon())
    equal_paths(path, want.paths(np.ones(5, np.int32), 4))


def test_captured_lookaheads_equal_eager_ones():
    device = gpu_device()
    task = load("gripper", "p02")
    table = rl.as_table(task)
    first, second = (rows_of(table, starts_of(task, count=6, seed=s)) for s in (11, 12))
    reference = rl.IwLookahead(table, searches=6, max_nodes=70)
    look = rt.IwLookahead(table, searches=6, max_nodes=70, device=device)
    captured = look.capture(tensor(first, device), steps=70)
    for starts in (second, first, second):
        rows = tensor(starts, device)
        with no_host_waits():
            trees = captured(rows)
            view = trees.horizon()
        equal_trees(trees, reference(starts))
        equal_views(view, reference(starts).horizon())
    node = np.array([1, 2, 3, 4, 5, 6], np.int32)
    equal_paths(trees.paths(tensor(node, device), 5), reference(second).paths(node, 5))
    with pytest.raises(ValueError, match="inputs of its capture"):
        captured(rows, torch.zeros(6, dtype=torch.int32, device=device))
    stale = look(tensor(first, device))
    captured(rows)
    with pytest.raises(ValueError, match="later call"):
        stale.horizon()


def test_captured_lookaheads_of_a_suite():
    device = gpu_device()
    blocks, gripper = load("blocks", "smedium"), load("gripper", "p02")
    suite = rl.TaskSuite([rl.TaskTable([blocks]), rl.TaskTable([gripper])])
    reference = rl.IwLookahead(suite, searches=5, max_nodes=40)
    look = rt.IwLookahead(suite, searches=5, max_nodes=40, device=device)
    ids = np.array([1, 0, 0, 1, 1], np.int32)
    with pytest.raises(ValueError, match="needs task_ids"):
        look.capture(steps=40)
    own = tensor(ids, device)
    with pytest.raises(ValueError, match="under a CUDA graph capture"):
        with cuda_graph(torch.cuda.CUDAGraph()):
            own.add_(0)  # (torch warns about an empty graph)
            look(task_ids=own, steps=4)
    captured = look.capture(task_ids=own, steps=40)
    for other in (ids, np.array([0, 1, 1, 0, 1], np.int32)):  # the same number of each domain, in another order
        given = tensor(other, device)
        with no_host_waits():
            trees = captured(task_ids=given)
        for got, want in zip(trees, reference(task_ids=other)):
            equal_trees(got, want)
    # a start past the searches of its domain fails
    trees = captured(task_ids=tensor(np.array([0, 0, 0, 1, 1], np.int32), device))
    status = np.concatenate([t.status.cpu().numpy() for t in trees])
    assert (status == rl.BatchSearchResult.FAILED).sum() == 1


def network(batch, weights):
    """A score per target (the state entities of the trees' nodes) from the batch: how often the entity is an argument,
    and its node id. The root gets -inf."""
    E = batch.entity_ref.shape[0]
    args = batch.relation_args.long().clamp(0, E - 1)
    degree = torch.zeros(E, device=weights.device).index_add_(0, args, torch.ones_like(args, dtype=torch.float32))
    targets = batch.target_entity.long().clamp(0, E - 1)
    node = batch.entity_ref[targets]
    return torch.where(node > 0, degree[targets] * weights[0] + node * weights[1], -torch.inf), node


@pytest.mark.parametrize("domain,problem", [("blocks", "probBLOCKS-8-0"), ("visitall", "test_problem")])
def test_the_whole_loop_in_one_graph(domain, problem):
    """Lookahead from the states of the environments, the encoding of the trees as horizons, a network that scores the
    nodes, a chosen node per environment and step_path along its path, captured once and replayed."""
    device = gpu_device()
    task = load(domain, problem)
    table = rl.as_table(task)
    B, N, T = 6, 40, 8
    env = rt.BatchedEnv(table, B, device=device)
    env.reset()
    look = rt.IwLookahead(table, searches=B, max_nodes=N, device=device)
    encoder = encoding.FlatHorizonEncoder(table, horizon_mode="full")
    weights = torch.tensor([1.0, 0.125], device=device)
    look(env.states, env.task_ids, steps=N)  # sizes the scratch before the capture
    sizes = encoder.encode(look(env.states, env.task_ids, steps=N).horizon())
    capacities = {"graphs": B, "entities": 3 * len(sizes.entity_ref), "args": 3 * len(sizes.relation_args),
                  "targets": 3 * len(sizes.target_entity)}

    def loop():
        trees = look(env.states, env.task_ids, steps=N)
        batch = encoder.encode(trees.horizon(), capacities=capacities)
        scores, nodes = network(batch, weights)
        offsets = batch.target_offsets
        best = rl.segment_argmax(scores, offsets)
        at = (offsets[:-1] + best.clamp(min=0)).long()
        node = torch.where(best >= 0, nodes[at], -1).to(torch.int32)
        path = trees.paths(node, T)
        out = env.step_path(path.schema, path.binding, path.index, path.length)
        return trees, batch, node, path, out

    # the encoder is warmed up on the stream of the capture
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with no_host_waits(first=True), torch.cuda.stream(stream):
        loop()
    torch.cuda.current_stream(device).wait_stream(stream)
    env.reset()
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with no_host_waits(first=True), cuda_graph(graph, stream=stream):
        trees, batch, node, path, out = loop()
    torch.cuda.current_stream(device).wait_stream(stream)

    reference = rl.IwLookahead(table, searches=B, max_nodes=N)
    env.reset()
    moved = 0
    for _ in range(3):
        before = env.states.cpu().numpy().view(np.uint64)
        with no_host_waits():
            graph.replay()
        want = reference(before)
        equal_trees(trees, want)
        assert not batch.sizes["capacity_overflow"]
        chosen = node.cpu().numpy()
        assert (chosen > 0).all()
        equal_paths(path, want.paths(chosen, T))
        # each environment is at the chosen node, unless its episode ended (and it started again)
        after = env.states.cpu().numpy().view(np.uint64)
        stays = ~(out.terminated | out.truncated).cpu().numpy().astype(bool) & (path.length.cpu().numpy() <= T)
        np.testing.assert_array_equal(after[stays], want.states[np.arange(B), chosen][stays])
        moved += int(stays.sum())
    assert moved
