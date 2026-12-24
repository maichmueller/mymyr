"""The goals of rows (rl.is_goal, rl.num_unsatisfied_goals, rl.row_status), the arrays of their instances
(rl.initial_states, rl.goal_masks, rl.object_offsets, rl.task_domains) and rl.numeric_values on torch tensors: on a CUDA
device they equal the host's bit for bit, wait for nothing after their first use and capture into CUDA graphs; on both
devices they trace under torch.compile and torch.func.vmap, with the table as a closure or an argument, and
torch.library.opcheck passes for their ops.

The CUDA parts need a device (conftest.py hides GPUs by default)."""

import numpy as np
import pytest

from mymyr import rl
from conftest import cuda_graph, no_host_waits, text_task
from row_tasks import (in_framework, marked_rows, open_literals, parts_task, random_masks, rows_of_every_goal,
                       rows_of_host_axioms)
from test_rl_rows import instance_arrays, suite_of_three

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")

DEVICES = ["cpu", "cuda"]
INSTANCE_CALLS = {
    "initial_states": rl.initial_states,
    "goal_masks": lambda table, ids: torch.stack(rl.goal_masks(table, ids)),
    "object_offsets": rl.object_offsets,
    "task_domains": rl.task_domains,
}


def device_of(name):
    if name == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
        cuda = pytest.importorskip("mymyr.cuda", reason="mymyr was built without the CUDA backend")
        if not cuda.available():
            pytest.skip("mymyr sees no CUDA device")
        return torch.device("cuda", 0)
    return torch.device(name)


def same(got, want):
    """``got``, a tensor on a device, holds the bytes of the CPU tensor or NumPy array ``want``."""
    got = got.cpu().contiguous()
    want = torch.as_tensor(want).contiguous()
    return got.dtype == want.dtype and got.shape == want.shape and got.numpy().tobytes() == want.numpy().tobytes()


def numeric_batch(device):
    """(table, rows, ids with padding, the values of the host function) of a table of int32 slots."""
    c = rows_of_every_goal()
    ids = torch.from_numpy(np.where(np.arange(len(c.ids)) % 5 == 0, -1, c.ids).astype(np.int32))
    words = in_framework(c.words, "torch")
    return c.table, words.to(device), ids.to(device), rl.numeric_values(c.table, words, ids)


def goal_calls(table, words, ids, goals=None):
    """The three functions of the goals of rows."""
    return (rl.is_goal(table, words, ids, goals=goals), rl.num_unsatisfied_goals(table, words, ids, goals=goals),
            rl.row_status(table, words, ids, goals=goals))


def wanted(open_, status):
    """What goal_calls gives for rows with these goal counts and statuses, invalid rows with their markers."""
    count = np.where(status == 0, open_, -1).astype(np.int32)
    return count == 0, count, status.astype(np.uint8)


def all_same(got, want):
    return len(got) == len(want) and all(same(a, b) for a, b in zip(got, want))


def float_table():
    """A table of two tasks with float64 slots."""
    return rl.TaskTable([parts_task("literals", numeric_storage="f64"),
                         parts_task("numeric", 9, numeric_storage="f64")])


# ------------------------------------------------------------------------------------------------ eager calls
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_arrays_of_the_instances_on_a_device_are_the_hosts(dtype):
    device = device_of("cuda")
    from mymyr import cuda

    suite = suite_of_three()
    ids = torch.tensor([3, 0, -1, 2, 3, 1, -1], dtype=dtype)
    for source, rows in ((suite, ids), (suite.tables[1], torch.tensor([1, -1, 0], dtype=dtype)),
                         (suite.tables[0].tasks[0], torch.tensor([0, -1], dtype=dtype)), (suite, ids[:0])):
        want, there = instance_arrays(source, rows), rows.to(device)
        with cuda.sync_debug_mode("error"):  # a first use, which uploads, is not refused
            first = instance_arrays(source, there)
        with no_host_waits():
            later = instance_arrays(source, there)
        for got in (first, later):
            assert all(x.device == device and x.is_contiguous() and same(x, want[name]) for name, x in got.items())
    # an id outside the table gives a padding row: nothing waits for the ids
    padded = instance_arrays(suite, torch.tensor([3, -1, -1], dtype=dtype))
    outside = torch.tensor([3, 4, -7], dtype=dtype, device=device)
    with no_host_waits():
        got = instance_arrays(suite, outside)
    assert all(same(x, padded[name]) for name, x in got.items())


def test_numeric_values_on_a_device_are_the_hosts():
    device = device_of("cuda")
    from mymyr import cuda

    table, words, ids, want = numeric_batch(device)
    W = table.words
    with cuda.sync_debug_mode("error"):  # a first use, which uploads, is not refused
        assert same(rl.numeric_values(table, words, ids), want)
    extra = torch.zeros((len(words), 3), dtype=torch.int64, device=device)
    with no_host_waits():
        wide = rl.numeric_values(table, torch.cat([words[:, :W], extra, words[:, W:]], 1), ids.to(torch.int64))
        none = rl.numeric_values(table, words[:0])
        strided = rl.numeric_values(table, torch.cat([words, words], 1)[:, words.shape[1]:], ids)
    assert same(wide, want) and same(strided, want) and none.shape == (0, want.shape[1])
    # rows without the last word of the widest instances: theirs are NaN
    narrow = torch.cat([words[:, : W - 1], words[:, W:]], 1)
    needs = np.array([t.words for t in table.tasks])[np.maximum(ids.cpu().numpy(), 0)]
    assert set(needs) == {1, 2}
    got = rl.numeric_values(table, narrow, ids).cpu().numpy()
    assert np.isnan(got[needs == 2]).all() and np.array_equal(got[needs == 1], want.numpy()[needs == 1], equal_nan=True)
    floats = float_table()
    ids = torch.tensor([1, 0, -1, 1], dtype=torch.int32)
    rows = rl.initial_states(floats, ids)
    rows[0, floats.words:] = torch.tensor([-0.0, 1 / 3, 5e-324, 1e308] * 3, dtype=torch.float64).view(torch.int64)
    want = rl.numeric_values(floats, rows, ids)
    assert floats.numeric_storage == "f64" and want[0, 2] == 5e-324 and want[1, 3:].isnan().all()
    assert same(rl.numeric_values(floats, rows.to(device), ids.to(device)), want)


def test_a_source_of_one_instance_needs_no_ids_for_numeric_values():
    task = parts_task("numeric")
    for name in DEVICES:
        if name == "cuda" and not torch.cuda.is_available():
            continue
        device = device_of(name)
        rows = rl.initial_states(task, torch.zeros(3, dtype=torch.int32, device=device))
        assert same(rl.numeric_values(task, rows), np.tile(task.initial_state.numeric_values(), (3, 1)))


@pytest.mark.parametrize("dev", DEVICES)
def test_wrong_arguments_raise_on_every_device(dev):
    device = device_of(dev)
    table, words, ids, _ = numeric_batch(device)
    for bad in (ids.to(torch.float32), ids[None], ids.to(torch.int16)):
        for call in (*INSTANCE_CALLS.values(), lambda t, i: rl.numeric_values(t, words, i)):
            with pytest.raises((TypeError, ValueError)):
                call(rl.TaskTable([parts_task("literals")]), bad)
    for bad in (words.to(torch.float64), words[0], words[:, : table.numeric_words - 1]):
        with pytest.raises((TypeError, ValueError)):
            rl.numeric_values(table, bad, ids)
    with pytest.raises(ValueError, match="needs task ids"):
        rl.numeric_values(table, words)
    with pytest.raises(ValueError):
        rl.numeric_values(table, words, ids[1:])
    with pytest.raises(ValueError, match="a mask test cannot decide it"):
        rl.goal_masks(table, ids)
    if dev == "cuda":
        with pytest.raises((TypeError, ValueError)):
            rl.numeric_values(table, words, ids.cpu())


def test_captured_calls_read_the_current_rows():
    device = device_of("cuda")
    table, words, ids, want = numeric_batch(device)
    words, ids = words.clone(), ids.clone()
    suite = suite_of_three()
    instances = torch.tensor([0, 1, -1, 2], dtype=torch.int32, device=device)

    def calls():
        return [rl.numeric_values(table, words, ids), rl.initial_states(table, ids),
                *(call(suite, instances) for call in INSTANCE_CALLS.values())]

    fresh = torch.cuda.CUDAGraph()
    with pytest.raises(ValueError, match="^mymyr: rl.initial_states: the first call on a device uploads"):
        with cuda_graph(fresh):
            words.clone()  # (torch warns about an empty graph)
            rl.initial_states(rl.TaskTable([parts_task("literals", 40)]), ids)
    calls()
    graph = torch.cuda.CUDAGraph()
    with no_host_waits():
        with cuda_graph(graph):
            captured = calls()
        graph.replay()
    assert all(torch.equal(a.nan_to_num(-5.0) if a.is_floating_point() else a,
                           b.nan_to_num(-5.0) if b.is_floating_point() else b) for a, b in zip(captured, calls()))
    order = torch.randperm(len(ids), device=device)
    words.copy_(words[order])
    ids.copy_(ids[order])
    instances.copy_(torch.tensor([3, -1, 2, 0], device=device))
    graph.replay()
    assert same(captured[0], want[order.cpu()])
    assert all(same(a, b.cpu()) for a, b in zip(captured, calls(), strict=True))


# ------------------------------------------------------------------------------------------------ goals of rows
def test_goals_on_a_device_are_the_hosts():
    """Invalid rows have the marker values and the bits of the host's row_status."""
    device = device_of("cuda")
    from mymyr import cuda

    c = marked_rows()
    want, W = wanted(c.open, c.status), c.table.words
    words = in_framework(c.words, "torch").to(device)
    other = rl.TaskTable([text_task("gripper__prob05")])
    for table in (rl.TaskSuite([c.table]), rl.TaskSuite([rl.TaskTable(c.table.tasks), other]), c.table):
        ids = torch.from_numpy(np.where(c.ids == len(c.table), len(table), c.ids)).to(device)
        small = torch.where(ids.abs() < 100, ids, 100).to(torch.int32)
        with cuda.sync_debug_mode("error"):  # a first use, which uploads, is not refused
            first = rl.is_goal(table, words, ids)
        assert same(first, want[0])
        with no_host_waits():
            got = goal_calls(table, words, ids), goal_calls(table, words, small)
        for calls in got:
            assert all_same(calls, want) and all(x.device == device for x in calls)
    # rows with more atom words, whatever they hold, and rows that are not contiguous
    extra = torch.full((len(words), 3), -1, device=device)
    wide = torch.cat([words[:, :W], extra, words[:, W:]], 1)
    padded = torch.stack([words, ~words], 2)
    with no_host_waits():
        got = [goal_calls(c.table, wide, ids), goal_calls(c.table, padded[:, :, 0], ids),
               goal_calls(c.table, wide[:, torch.arange(wide.shape[1], device=device)], ids)]
        none = goal_calls(c.table, words[:0], ids[:0]), goal_calls(c.table, words[:0], None)
    assert all(all_same(calls, want) for calls in got)
    assert all(all_same(calls, tuple(x[:0] for x in want)) for calls in none)
    # rows without the last word of the widest instances
    narrow = np.concatenate([c.words[:, : W - 1], c.words[:, W:]], 1)
    status = rl.row_status(c.table, narrow, c.ids)
    assert set(status) == {0, 1, 2, 4}
    assert all_same(goal_calls(c.table, in_framework(narrow, "torch").to(device), ids), wanted(c.open, status))


def test_goals_of_one_task_need_no_ids_on_a_device():
    device = device_of("cuda")
    c = rows_of_every_goal()
    for g, task in enumerate(c.table.tasks):
        states = [s for s, i in zip(c.states, c.ids) if i == g]
        rows = torch.from_numpy(task.encode(states).view(np.int64)).to(device)
        assert all_same(goal_calls(task, rows, None), wanted(c.open[c.ids == g], np.zeros(len(rows), np.uint8)))


@pytest.mark.parametrize("rows", ["one row", "a row per state"])
def test_masks_replace_the_whole_goal_on_a_device(rows):
    device = device_of("cuda")
    c = marked_rows()
    rng, W, N = np.random.default_rng(1), c.table.words, len(c.ids)
    words, ids = in_framework(c.words, "torch").to(device), torch.from_numpy(c.ids).to(device)
    instances = np.where((c.ids >= 0) & (c.ids < len(c.table)), c.ids, 0)
    rl.row_status(c.table, words, ids)  # the first use
    for width in (1, W, W + 2):  # narrower and wider than the states
        pos, neg = random_masks(rng, c.table, instances, 1 if rows == "one row" else N, width)
        if rows == "one row" and width > 1:
            neg[0, 1] = 1  # an atom that only the wide instances have
        goals = tuple(in_framework(m, "torch").to(device) for m in (pos, neg))
        status = rl.row_status(c.table, c.words, c.ids, goals=(pos, neg))
        want = wanted(open_literals(c.words[:, :W], pos, neg), status)
        with no_host_waits():
            strided = [m.T.clone().T for m in goals]
            got = goal_calls(c.table, words, ids, goals), goal_calls(c.table, words, ids, strided)
        assert all(all_same(calls, want) for calls in got)
        assert (32 in status) == (rows == "one row" and width > 1)
    empty = (torch.zeros((1, 0), dtype=torch.int64, device=device),) * 2  # masks of no words: the empty goal
    assert all_same(goal_calls(c.table, words, ids, empty), wanted(0 * c.open, c.status))


def test_captured_goals_read_the_current_rows():
    device = device_of("cuda")
    c = marked_rows()
    words, ids = in_framework(c.words, "torch").to(device), torch.from_numpy(c.ids).to(device)
    pos = torch.zeros((1, 1), dtype=torch.int64, device=device)
    neg = torch.ones_like(pos)

    def calls():
        return (*goal_calls(c.table, words, ids), *goal_calls(c.table, words, ids, (pos, neg)))

    fresh = torch.cuda.CUDAGraph()
    for k, call in enumerate((rl.is_goal, rl.num_unsatisfied_goals, rl.row_status)):
        name = f"^mymyr: rl.{call.__name__}: the first call on a device uploads tables: make one before the CUDA graph"
        with pytest.raises(ValueError, match=name):
            with cuda_graph(fresh):
                words.clone()  # (torch warns about an empty graph)
                call(rl.TaskTable([parts_task("literals", 41 + k)]), words, ids)
        fresh = torch.cuda.CUDAGraph()
    calls()
    graph = torch.cuda.CUDAGraph()
    with no_host_waits():
        with cuda_graph(graph):
            captured = calls()
        graph.replay()
    assert all_same(captured[:3], wanted(c.open, c.status))
    order = np.random.default_rng(2).permutation(len(ids))
    words.copy_(in_framework(c.words[order], "torch"))
    ids.copy_(torch.from_numpy(c.ids[order]))
    pos.fill_(4)
    with no_host_waits():
        graph.replay()
    assert all_same(captured[:3], wanted(c.open[order], c.status[order]))
    assert all(same(a, b.cpu()) for a, b in zip(captured, calls(), strict=True))


def test_goals_over_axioms_that_the_device_does_not_evaluate():
    """The host evaluates them, which waits and says so; the masks and the statuses do not need them."""
    device = device_of("cuda")
    from mymyr import cuda

    table, words, ids, open_ = rows_of_host_axioms()
    ids = ids.copy()
    ids[::7] = -1
    want = wanted(open_, np.where(ids == -1, 1, 0))
    rows, k = in_framework(words, "torch").to(device), torch.from_numpy(ids).to(device)
    assert all_same(goal_calls(table, rows, k), want)
    masks = tuple(torch.zeros((1, 1), dtype=torch.int64, device=device) for _ in range(2))
    with no_host_waits():
        status = rl.row_status(table, rows, k)
        given = goal_calls(table, rows, k, masks)
        assert rl.is_goal(table, rows[:0], k[:0]).shape == (0,)
    assert same(status, want[2]) and all_same(given, wanted(0 * open_, want[2]))
    for call in (rl.is_goal, rl.num_unsatisfied_goals):
        with cuda.sync_debug_mode("error"):
            with pytest.raises(RuntimeError, match=f"^mymyr: rl.{call.__name__} waits for the device .*the goal of "
                                                   "instance 1 has derived literals"):
                call(table, rows, k)
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(ValueError, match=f"^mymyr: rl.{call.__name__}: this table runs on the host .*cannot be "
                                             "captured into a CUDA graph"):
            with cuda_graph(graph):
                rows.clone()
                call(table, rows, k)


@pytest.mark.parametrize("dev", DEVICES)
def test_wrong_arguments_of_the_goals_raise_on_every_device(dev):
    device = device_of(dev)
    c = rows_of_every_goal()
    words, ids = in_framework(c.words, "torch").to(device), torch.from_numpy(c.ids).to(device)
    zeros = torch.zeros((len(ids), c.table.words), dtype=torch.int64, device=device)
    for call in (rl.is_goal, rl.num_unsatisfied_goals, rl.row_status):
        with pytest.raises(ValueError, match="needs task ids"):
            call(c.table, words)
        with pytest.raises(ValueError, match="task_ids"):
            call(c.table, words, ids[1:])
        for bad in (ids.to(torch.float32), ids[None]):
            with pytest.raises((TypeError, ValueError)):
                call(c.table, words, bad)
        for bad in (words.to(torch.float64), words[0, :1], words[:, : c.table.numeric_words - 1]):
            with pytest.raises((TypeError, ValueError)):
                call(c.table, bad, ids)
        with pytest.raises(ValueError, match="masks have 2 rows for"):
            call(c.table, words, ids, goals=(zeros[:2], zeros[:2]))
        for bad in (zeros[:1], zeros[:, :1]):
            with pytest.raises(ValueError, match="different shapes"):
                call(c.table, words, ids, goals=(zeros, bad))
        for bad in ((zeros, zeros, zeros), (zeros, None), zeros):
            with pytest.raises((TypeError, ValueError)):
                call(c.table, words, ids, goals=bad)
        with pytest.raises((TypeError, ValueError)):
            call(c.table, words, ids, goals=(zeros.to(torch.float64), zeros.to(torch.float64)))
        if dev == "cuda":
            with pytest.raises((TypeError, ValueError)):
                call(c.table, words, ids.cpu())
            with pytest.raises((TypeError, ValueError)):
                call(c.table, words, ids, goals=(zeros.cpu(), zeros.cpu()))


# ------------------------------------------------------------------------------------------------ transforms
@pytest.mark.needs_gil
@pytest.mark.parametrize("dev", DEVICES)
def test_vmap_maps_the_goals(dev):
    device = device_of(dev)
    c = rows_of_every_goal()
    n, W = len(c.ids) // 2, c.table.words
    words = in_framework(c.words[: 2 * n], "torch").to(device).reshape(2, n, -1)
    ids = torch.from_numpy(c.ids[: 2 * n]).to(device).reshape(2, n)
    pos, neg = random_masks(np.random.default_rng(3), c.table, c.ids[: 2 * n], 2 * n, W)
    pos, neg = (in_framework(m, "torch").to(device).reshape(2, n, W) for m in (pos, neg))
    vmap = torch.func.vmap

    def each(call, *arrays):
        """The calls one at a time."""
        out = [call(*(a[k] for a in arrays)) for k in range(2)]
        return tuple(torch.stack(x) for x in zip(*out))

    def equal(got, want):
        return all(torch.equal(a, b) for a, b in zip(got, want, strict=True))

    own = lambda w, i: goal_calls(c.table, w, i)
    want = tuple(x[: 2 * n].reshape(2, n) for x in wanted(c.open, np.zeros(len(c.ids), np.uint8)))
    assert all_same(vmap(own)(words, ids), want) and equal(vmap(own)(words, ids), each(own, words, ids))
    assert equal(vmap(own, in_dims=(1, 1))(words.transpose(0, 1), ids.T), each(own, words, ids))
    given = lambda w, i, p, q: goal_calls(c.table, w, i, (p, q))
    assert equal(vmap(given)(words, ids, pos, neg), each(given, words, ids, pos, neg))
    # arguments that are not mapped are those of every call; the slots of masks for all rows are in every instance
    one = torch.tensor([[5], [3]], device=device), torch.tensor([[2], [4]], device=device)
    row = one[0][:1], one[1][:1]
    assert equal(vmap(lambda w, i: given(w, i, *row))(words, ids), each(lambda w, i: given(w, i, *row), words, ids))
    masks = lambda p, q: given(words[0], ids[0], p[None], q[None])
    assert equal(vmap(masks)(*one), each(masks, *one))
    half = lambda p: given(words[0], ids[0], p[None], row[1])
    assert equal(vmap(half)(one[0]), each(half, one[0]))
    rest = lambda i: given(words[0][:1], i[:1], pos[0][:1], neg[0][:1])
    same_ids = ids[0].expand(2, n)
    assert equal(vmap(rest)(same_ids), each(rest, same_ids))
    none = pos[:, :0].reshape(2, 0, W)
    assert [x.shape for x in vmap(given)(words[:, :0], ids[:, :0], none, none)] == [(2, 0)] * 3
    empty = torch.zeros((2, n, 0), dtype=torch.int64, device=device)  # masks without words: the empty goal
    assert vmap(given)(words, ids, empty, empty)[0].all()
    for wrong in (lambda w, i, p, q: given(w, i, p[:1], q), lambda w, i, p, q: given(w, i, p, q[:1])):
        with pytest.raises(ValueError, match="the goal masks have different shapes"):
            vmap(wrong)(words, ids, pos, neg)
    task = c.table.tasks[0]
    rows = rl.initial_states(task, torch.zeros(6, dtype=torch.int32, device=device)).reshape(3, 2, -1)
    # (on a) and (on b) are missing, (on c) is there
    assert vmap(lambda w: rl.num_unsatisfied_goals(task, w))(rows).tolist() == [[3, 3]] * 3
    nested = vmap(vmap(lambda w, i: rl.num_unsatisfied_goals(c.table, w, i)))
    m = n // 2
    deep = nested(words[:, : 2 * m].reshape(2, 2, m, -1), ids[:, : 2 * m].reshape(2, 2, m))
    assert torch.equal(deep.reshape(2, -1), rl.num_unsatisfied_goals(
        c.table, words[:, : 2 * m].reshape(4 * m, -1), ids[:, : 2 * m].reshape(-1)).reshape(2, -1))


@pytest.mark.needs_gil
@pytest.mark.parametrize("dev", DEVICES)
def test_vmap_maps_the_calls(dev):
    device = device_of(dev)
    suite = suite_of_three()
    ids = torch.tensor([[3, 0, -1], [2, 1, 1]], dtype=torch.int32, device=device)
    for name, call in INSTANCE_CALLS.items():
        want = torch.stack([call(suite, row) for row in ids])
        assert torch.equal(torch.func.vmap(lambda row: call(suite, row))(ids), want), name
        assert torch.equal(torch.func.vmap(lambda row: call(suite, row), in_dims=1)(ids.T), want), name
    table, words, ids, want = numeric_batch(device)
    n = len(ids) // 2
    words, ids, want = words[: 2 * n].reshape(2, n, -1), ids[: 2 * n].reshape(2, n), want[: 2 * n].reshape(2, n, -1)
    assert same(torch.func.vmap(lambda w, i: rl.numeric_values(table, w, i))(words, ids), want)
    across = torch.func.vmap(lambda w, i: rl.numeric_values(table, w, i), in_dims=(1, 0))
    assert same(across(words.transpose(0, 1), ids), want)
    # an argument that is not mapped is the same for every one
    task = parts_task("literals")
    own = rl.initial_states(task, torch.zeros(6, dtype=torch.int32, device=device)).reshape(2, 3, -1)
    zeros = torch.zeros(3, dtype=torch.int32, device=device)
    assert same(torch.func.vmap(lambda w: rl.numeric_values(task, w, zeros))(own),
                torch.zeros((2, 3, task.numeric_slots), dtype=torch.float64))
    assert same(torch.func.vmap(lambda w: rl.numeric_values(task, w))(own),
                torch.zeros((2, 3, task.numeric_slots), dtype=torch.float64))
    pair = torch.zeros((2, 3), dtype=torch.int32, device=device)
    assert torch.func.vmap(lambda i: rl.numeric_values(task, own[0], i))(pair).shape == (2, 3, task.numeric_slots)
    # tables without numeric slots, and calls without rows
    classical = rl.initial_states(suite, pair.reshape(-1))
    assert not suite.numeric_words and torch.func.vmap(
        lambda w, i: rl.numeric_values(suite, w, i))(classical.reshape(2, 3, -1), pair).shape == (2, 3, 0)
    assert torch.func.vmap(lambda w, i: rl.numeric_values(table, w, i))(words[:, :0], ids[:, :0]).shape == (
        2, 0, want.shape[-1])
    nested = torch.func.vmap(torch.func.vmap(lambda i: rl.initial_states(suite, i)))
    index = torch.arange(4, dtype=torch.int32, device=device).reshape(2, 2, 1)
    assert torch.equal(nested(index).reshape(4, -1), rl.initial_states(suite, index.reshape(-1)))


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("dev", DEVICES)
def test_compiled_calls_equal_the_eager_ones(dev):
    device = device_of(dev)
    suite = suite_of_three()
    table, words, ids, want = numeric_batch(device)
    instances = torch.tensor([3, 0, -1, 2], dtype=torch.int32, device=device)

    @torch.compile(fullgraph=True, backend="aot_eager")
    def closure(rows, i, k):
        pos, neg = rl.goal_masks(suite, k)
        return (rl.numeric_values(table, rows, i), rl.initial_states(suite, k), pos, neg, rl.object_offsets(suite, k),
                rl.task_domains(suite, k))

    got = closure(words, ids, instances)
    eager = instance_arrays(suite, instances)
    assert same(got[0], want)
    for x, name in zip(got[1:], ("initial_states", "goal_pos", "goal_neg", "object_offsets", "domains"), strict=True):
        assert torch.equal(x, eager[name]), name
    # the table as an argument, and another one in its place
    argument = torch.compile(lambda t, k: (rl.initial_states(t, k), rl.object_offsets(t, k)), fullgraph=True,
                             backend="aot_eager")
    zeros = torch.zeros(2, dtype=torch.int32, device=device)
    for source in (suite, suite.tables[1], suite.tables[0].tasks[0], suite.tables[1], suite):
        states, offsets = argument(source, zeros)
        assert torch.equal(states, rl.initial_states(source, zeros))
        assert torch.equal(offsets, rl.object_offsets(source, zeros))
    # an id outside the table: an error on the host, a padding row on a device
    outside = torch.tensor([0, 9], dtype=torch.int32, device=device)
    if dev == "cpu":
        with pytest.raises(ValueError, match="task id 9 of row 1 is outside"):
            argument(suite, outside)
    else:
        assert not argument(suite, outside)[0][1].any()
    with pytest.raises(Exception, match="a mask test cannot decide it"):
        torch.compile(lambda k: rl.goal_masks(table, k), fullgraph=True, backend="aot_eager")(zeros)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("dev", DEVICES)
def test_compiled_goals_equal_the_eager_ones(dev):
    device = device_of(dev)
    c = marked_rows() if dev == "cuda" else rows_of_every_goal()
    status = getattr(c, "status", np.zeros(len(c.ids), np.uint8))
    words, ids = in_framework(c.words, "torch").to(device), torch.from_numpy(c.ids).to(device)
    masks = tuple(torch.tensor([[m]], device=device) for m in (5, 2))

    @torch.compile(fullgraph=True, backend="aot_eager")
    def closure(rows, i, pos, neg):
        return *goal_calls(c.table, rows, i), *goal_calls(c.table, rows, i, (pos, neg))

    got = closure(words, ids, *masks)
    assert all_same(got[:3], wanted(c.open, status))
    assert all(torch.equal(a, b) for a, b in zip(got[3:], goal_calls(c.table, words, ids, masks), strict=True))
    argument = torch.compile(lambda t, w: rl.num_unsatisfied_goals(t, w), fullgraph=True, backend="aot_eager")
    for name in ("derived", "numeric", "derived"):
        task = parts_task(name)
        rows = rl.initial_states(task, torch.zeros(2, dtype=torch.int32, device=device))
        assert argument(task, rows).tolist() == rl.num_unsatisfied_goals(task, [task.initial_state] * 2).tolist()
    with pytest.raises(Exception, match="needs task ids"):
        torch.compile(lambda w: rl.is_goal(c.table, w), fullgraph=True, backend="aot_eager")(words)


# torch's CUDA graph trees capture an empty graph when their manager starts, which warns
@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty:UserWarning")
def test_compiled_calls_run_in_cuda_graphs():
    from test_rl_graphs import compile_mode

    device = device_of("cuda")
    table, words, ids, want = numeric_batch(device)
    rl.initial_states(table, ids)
    rl.numeric_values(table, words, ids)
    rl.row_status(table, words, ids)

    @torch.compile(fullgraph=True, **compile_mode())
    def values(rows, i):
        return rl.numeric_values(table, rows, i), rl.initial_states(table, i), *goal_calls(table, rows, i)

    starts = rl.initial_states(table, ids.cpu())
    goals = goal_calls(table, words.cpu(), ids.cpu())
    for _ in range(4):
        torch.compiler.cudagraph_mark_step_begin()
        got = values(words, ids)
        assert same(got[0], want) and same(got[1], starts) and all_same(got[2:], goals)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("dev", DEVICES)
def test_opcheck(dev):
    device = device_of(dev)
    suite = suite_of_three()
    table, words, ids, values = numeric_batch(device)
    full = torch.as_tensor(~np.isnan(np.asarray(values)).any(axis=1), device=device)  # it compares with NaN != NaN
    k = torch.tensor([3, 0, -1, 2], dtype=torch.int32, device=device)
    cases = [(torch.ops.mymyr.instance_rows.default, (rt.register(suite), what, k)) for what in range(7)]
    cases += [(torch.ops.mymyr.numeric_values.default, (rt.register(table), words[full], ids[full])),
              (torch.ops.mymyr.numeric_values.default, (rt.register(table), words[:0], None)),
              (torch.ops.mymyr.numeric_values.default, (rt.register(suite), rl.initial_states(suite, k), k))]
    masks = tuple(torch.tensor([[m]], device=device) for m in (5, 2))
    for op in (torch.ops.mymyr.is_goal, torch.ops.mymyr.num_unsatisfied_goals, torch.ops.mymyr.row_status):
        cases += [(op.default, (rt.register(table), words, ids)), (op.default, (rt.register(table), words[:0], None)),
                  (op.default, (rt.register(table), words, ids, *masks))]
    for op, args in cases:
        assert set(torch.library.opcheck(op, args).values()) == {"SUCCESS"}, args[1]
