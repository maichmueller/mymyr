"""rl.RowHeuristic on torch CUDA tensors: the values and status equal the host's bit for bit, eagerly, under
torch.compile and torch.func.vmap and in a CUDA graph capture, and no call waits after the first use of a heuristic;
the same for rl.RowHeuristic.perfect over host and device state spaces."""

import pickle

import numpy as np
import pytest

from mymyr import datasets, rl
from conftest import no_host_waits, text_task
from heuristic_rows import heuristic_rows, wanted
from perfect_rows import outside_rows, padded_rows, perfect_rows
from row_tasks import in_framework

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no visible CUDA device", allow_module_level=True)
cuda = pytest.importorskip("mymyr.cuda", reason="mymyr was built without the CUDA backend", exc_type=ImportError)

KINDS = ["max", "add", "ff", "set_additive", "h2", "lmcut"]


def same(got, want):
    got, want = torch.as_tensor(got).cpu().contiguous(), torch.as_tensor(want).cpu().contiguous()
    return got.dtype == want.dtype and got.shape == want.shape and got.numpy().tobytes() == want.numpy().tobytes()


def rows():
    c = heuristic_rows()
    return c, in_framework(c.words, "torch").cuda(), in_framework(c.ids, "torch").cuda()


def host(h, words, ids, goals=None):
    """The host's values of device rows, invalid rows marked."""
    words, ids = words.cpu().numpy().view(np.uint64), ids.cpu().numpy().astype(np.int32)
    if goals is not None:
        goals = tuple(m.cpu().numpy().view(np.uint64) for m in goals)
    return h._native(words, ids, goals, True)


@pytest.mark.parametrize("kind", KINDS)
def test_eager_calls_equal_the_host_without_waits(kind):
    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, kind)
    assert h.counters["device_bytes"] == 0 and h.counters["launch_classes"] == 0
    with no_host_waits(first=True):
        value, status = h(words, ids)
    assert value.device == words.device and value.dtype == torch.float32 and status.dtype == torch.uint8
    assert same(value, wanted(c, kind)) and not status.any()
    assert h.counters["device_bytes"] > 0 and h.counters["launch_classes"] >= 1
    with no_host_waits():
        again = h(words, ids.to(torch.int64))
    assert same(again.value, value)


@pytest.mark.parametrize("kind", ["ff", "h2", "goal_count", "blind"])
def test_padding_invalid_rows_and_goals(kind):
    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, kind)
    ids = ids.clone()
    ids[[1, 4]] = -1
    ids[7] = len(c.suite)
    value, status = h(words, ids)
    assert torch.isnan(value[[1, 4, 7]]).all() and status[[1, 4, 7]].tolist() == [1, 1, 1]
    wide = ids.to(torch.int64)
    wide[7] = 2**32  # no int32 names it
    assert same(h(words, wide).status, status)
    keep = ids.cpu() >= 0
    keep[7] = False
    assert same(value.cpu()[keep], torch.as_tensor(h(words.cpu()[keep], ids.cpu()[keep]).value))
    valid = torch.where((ids >= 0) & (ids < len(c.suite)), ids, -1)
    pos, neg = rl.goal_masks(c.suite, valid)
    with no_host_waits(first=True):
        given = h(words, ids, goals=(pos, neg))
    assert same(given.value, value) and same(given.status, status)
    zero = torch.zeros((1, c.suite.words), dtype=torch.int64, device="cuda")  # one row of masks for all: no goal
    empty = h(words, ids, goals=(zero, zero)).value
    assert same(torch.isnan(empty), torch.isnan(value)) and not empty[~torch.isnan(empty)].any()
    if kind in ("ff", "h2"):
        got, want = h(words, ids, goals=(pos, neg)), host(h, words, valid, (pos, neg))
        assert same(got.value, want[0])
    none = h(words[:0], ids[:0])
    assert none.value.shape == (0,) and none.status.shape == (0,) and none.value.device == words.device


def test_lm_cut_under_goal_masks_equals_the_host():
    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, "lmcut")
    pos, neg = rl.goal_masks(c.suite, ids)
    want = host(h, words, ids, (pos, neg))
    with no_host_waits(first=True):
        got = h(words, ids, goals=(pos, neg))
    assert same(got.value, want[0]) and same(got.status, want[1]) and torch.isfinite(got.value).any()


def test_wrong_arguments_raise():
    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, "ff")
    with pytest.raises(ValueError, match="needs task ids"):
        h(words)
    with pytest.raises(ValueError, match="device of the states"):
        h(words, ids.cpu())
    with pytest.raises(ValueError, match="goal masks"):
        h(words, ids, goals=(words[:3, : c.suite.words], words[:3, : c.suite.words]))
    big = rl.RowHeuristic(c.suite, "h2", max_scratch_bytes=16)
    with pytest.raises(ValueError, match="instance .* max_scratch_bytes"):
        big(words, ids)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_compiled_and_mapped_calls():
    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, "set_additive")
    want = wanted(c, "set_additive")
    run = torch.compile(lambda w, i: h(w, i), fullgraph=True, backend="aot_eager")
    assert same(run(words, ids)[0], want)
    pos, neg = rl.goal_masks(c.suite, ids)
    given = torch.compile(lambda w, i, p, n: h(w, i, goals=(p, n)), fullgraph=True, backend="aot_eager")
    assert same(given(words, ids, pos, neg)[0], want)
    with no_host_waits():
        again = run(words, ids)[0]
    assert same(again, want)
    n = len(ids) // 4 * 4
    w, i = words[:n].reshape(4, -1, words.shape[1]), ids[:n].reshape(4, -1)
    value, status = torch.func.vmap(lambda a, b: h(a, b))(w, i)
    assert same(value.reshape(-1), want[:n]) and value.shape == i.shape and status.shape == i.shape


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_opcheck():
    from mymyr.rl.torch import _rows as ops

    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, "add")
    torch.library.opcheck(ops.row_heuristic, (ops.heuristic_handle(h), words[:8], ids[:8]))


def test_a_captured_graph_reads_the_rows_of_each_replay():
    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, "ff")
    want = wanted(c, "ff")
    w, i = words.clone(), ids.clone()
    pos, neg = rl.goal_masks(c.suite, ids)
    h(w, i)
    h(w, i, goals=(pos, neg))
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with no_host_waits():
        with torch.cuda.graph(graph, stream=stream):
            out = h(w, i)
            given = h(w, i, goals=(pos, neg))
    for order in (torch.arange(len(ids)), torch.arange(len(ids) - 1, -1, -1), torch.arange(len(ids))):
        order = order.cuda()
        w.copy_(words[order])
        i.copy_(ids[order])
        pos.copy_(rl.goal_masks(c.suite, i)[0])
        neg.copy_(rl.goal_masks(c.suite, i)[1])
        graph.replay()
        torch.cuda.synchronize()
        assert same(out.value, torch.as_tensor(want)[order.cpu()]) and same(given.value, out.value)


def test_the_first_use_in_a_capture_raises():
    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, "max")
    graph, marker = torch.cuda.CUDAGraph(), torch.zeros(1, device="cuda")
    with torch.cuda.graph(graph):
        marker.add_(1)  # (so that the graph is not empty)
        with pytest.raises(ValueError, match="capture"):
            h(words, ids)
    assert same(h(words, ids).value, wanted(c, "max"))


def test_a_task_and_a_table_of_one_task():
    task = text_task("depot__p02")
    words = torch.as_tensor(np.asarray(task.encode([task.initial_state])[0]).view(np.int64).reshape(1, -1),
                            device="cuda")
    for source in (task, rl.TaskTable([task])):
        h = rl.RowHeuristic(source, "ff")
        assert same(h(words).value, h(words.cpu()).value)


def perfect():
    c = perfect_rows()
    words, ids = in_framework(c.words, "torch").cuda(), in_framework(c.ids, "torch").cuda()
    spaces = cuda.state_spaces(c.suite, remove_if_unsolvable=False)
    assert [s.num_states for s in spaces] == [s.num_states for s in c.spaces]
    return c, words, ids, spaces


@pytest.mark.parametrize("source", ["host", "device", "mixed"])
@pytest.mark.parametrize("costs", ["auto", "unit", "real"])
def test_perfect_values_of_host_and_device_spaces(source, costs):
    c, words, ids, device = perfect()
    spaces = {"host": c.spaces, "device": device, "mixed": [device[0], c.spaces[1], device[2], c.spaces[3]]}[source]
    h = rl.RowHeuristic.perfect(c.suite, spaces, costs=costs)
    want = torch.from_numpy(getattr(c, costs).copy())
    before = cuda.sync_count()
    value, status = h(words, ids)
    assert cuda.sync_count() - before == 1  # the upload: a device space does not travel over the host
    assert value.device == words.device and same(value, want) and not status.any()
    assert h.counters["device_bytes"] > 0 and h.counters["launch_classes"] == 1
    with no_host_waits():
        again = h(words, ids.to(torch.int64))
        other = torch.cuda.Stream()
        with torch.cuda.stream(other):
            third = h(words, ids)
    other.synchronize()
    assert same(again.value, value) and same(third.value, value)
    assert same(h(words.cpu(), ids.cpu()).value, want)  # host rows read host copies of device spaces


def test_perfect_states_outside_missing_spaces_and_padding():
    c, words, ids, device = perfect()
    h = rl.RowHeuristic.perfect(c.suite, [device[0], None, device[2], None])
    value, status = h(words, ids)
    held = torch.from_numpy(np.isin(c.ids, [0, 2])).cuda()
    want = torch.from_numpy(c.auto.copy()).cuda()
    assert same(value[held], want[held]) and not status[held].any()
    assert torch.isnan(value[~held]).all() and (status[~held] == 64).all()

    full = rl.RowHeuristic.perfect(c.suite, device)
    rows, own = outside_rows(c)
    value, status = full(in_framework(rows, "torch").cuda(), in_framework(own, "torch").cuda())
    assert torch.isnan(value).all() and status.tolist() == [64] * len(own)
    spoiled = ids.clone()
    spoiled[[1, 4]] = -1
    spoiled[7] = len(c.suite)
    value, status = full(words, spoiled)
    assert torch.isnan(value[[1, 4, 7]]).all() and status[[1, 4, 7]].tolist() == [1, 1, 1]
    keep = spoiled.cpu() >= 0
    keep[7] = False
    assert same(value.cpu()[keep], torch.from_numpy(c.auto.copy())[keep])
    assert full(words[:0], ids[:0]).value.shape == (0,)
    masks = rl.goal_masks(c.suite, ids)
    with pytest.raises(ValueError, match="takes no goal masks"):
        full(words, ids, goals=masks)

    task = c.suite.tasks[0]
    one = rl.RowHeuristic.perfect(task, cuda.state_space(task))  # one instance: no task ids
    start = torch.as_tensor(np.asarray(task.encode([task.initial_state])[0]).view(np.int64).reshape(1, -1),
                            device="cuda")
    assert one(start).value.tolist() == [3]
    copy = pickle.loads(pickle.dumps(rl.RowHeuristic.perfect(c.suite, device, costs="unit")))
    assert same(copy(words, ids).value, torch.from_numpy(c.unit.copy()))
    generations = cuda.generate_state_spaces(c.suite, remove_if_unsolvable=False, output="both")
    assert same(rl.RowHeuristic.perfect(c.suite, generations)(words, ids).value, torch.from_numpy(c.auto.copy()))
    cut = cuda.generate_state_space(task, max_states=3)
    with pytest.raises(ValueError, match="instances 0 .*cut off"):
        rl.RowHeuristic.perfect(c.suite, [cut, None, None, None])


def test_perfect_in_a_captured_graph():
    c, words, ids, device = perfect()
    h = rl.RowHeuristic.perfect(c.suite, device)
    want = torch.from_numpy(c.auto.copy())
    w, i = words.clone(), ids.clone()
    graph, marker = torch.cuda.CUDAGraph(), torch.zeros(1, device="cuda")
    with torch.cuda.graph(graph):
        marker.add_(1)
        with pytest.raises(ValueError, match="capture"):
            h(w, i)
    h(w, i)
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with no_host_waits():
        with torch.cuda.graph(graph, stream=stream):
            out = h(w, i)
    for order in (torch.arange(len(ids)), torch.arange(len(ids) - 1, -1, -1), torch.arange(len(ids))):
        order = order.cuda()
        w.copy_(words[order])
        i.copy_(ids[order])
        graph.replay()
        torch.cuda.synchronize()
        assert same(out.value, want[order.cpu()])


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_perfect_compiled_and_mapped_calls():
    c, words, ids, device = perfect()
    h = rl.RowHeuristic.perfect(c.suite, device)
    want = torch.from_numpy(c.auto.copy())
    run = torch.compile(lambda w, i: h(w, i), fullgraph=True, backend="aot_eager")
    assert same(run(words, ids)[0], want)
    with no_host_waits():
        again = run(words, ids)[0]
    assert same(again, want)
    n = len(ids) // 4 * 4
    w, i = words[:n].reshape(4, -1, words.shape[1]), ids[:n].reshape(4, -1)
    value, status = torch.func.vmap(lambda a, b: h(a, b))(w, i)
    assert same(value.reshape(-1), want[:n]) and value.shape == i.shape and status.shape == i.shape


@pytest.mark.parametrize("source", ["host", "device"])
def test_perfect_does_not_read_padding_words(source):
    c, words, ids, device = perfect()
    h = rl.RowHeuristic.perfect(c.suite, c.spaces if source == "host" else device)
    value, status = h(in_framework(padded_rows(c), "torch").cuda(), ids)
    assert same(value, torch.from_numpy(c.auto.copy())) and not status.any()


def test_perfect_instances_of_one_space_share_it():
    task = perfect_rows().suite.tasks[3]
    space = cuda.state_space(task, remove_if_unsolvable=False)
    row = np.asarray(task.encode([task.initial_state])[0]).view(np.int64).reshape(1, -1)

    def use(h, instances):
        """(device bytes, host waits of a call on host rows) of a heuristic over ``instances`` instances."""
        ids = np.arange(instances, dtype=np.int32)
        rows = np.repeat(row, instances, axis=0)
        h(torch.from_numpy(rows).cuda(), torch.from_numpy(ids).cuda())
        before = cuda.sync_count()
        value, _ = h(rows.view(np.uint64), ids)
        assert len(set(value.tolist())) == 1 and np.isfinite(value).all()
        return h.counters["device_bytes"], cuda.sync_count() - before

    def heuristic(instances):
        return rl.RowHeuristic.perfect(rl.TaskTable([task] * instances), [space] * instances)

    bytes_of_one, waits_of_one = use(heuristic(1), 1)
    rows_bytes = space.num_states * row.shape[1] * 8
    assert bytes_of_one > rows_bytes and waits_of_one > 0
    shared = heuristic(8)
    bytes_of_eight, waits = use(shared, 8)
    # each further instance adds its record, no copy of the arrays; and the space is downloaded once
    assert bytes_of_eight < bytes_of_one + 7 * 128 and waits == waits_of_one
    copy = pickle.loads(pickle.dumps(shared))  # the host copies of a pickle are shared too
    assert use(copy, 8)[0] == bytes_of_eight
