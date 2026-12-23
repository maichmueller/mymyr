"""The arrays of the rows' instances (rl.initial_states, rl.goal_masks, rl.object_offsets, rl.task_domains) and
rl.numeric_values on torch tensors: on a CUDA device they equal the host's bit for bit, wait for nothing after their
first use and capture into CUDA graphs; on both devices they trace under torch.compile and torch.func.vmap, with the
table as a closure or an argument, and torch.library.opcheck passes for their ops.

The CUDA parts need a device (conftest.py hides GPUs by default)."""

import numpy as np
import pytest

from mymyr import rl
from conftest import cuda_graph, no_host_waits
from row_tasks import in_framework, parts_task, rows_of_every_goal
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


# ------------------------------------------------------------------------------------------------ transforms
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

    @torch.compile(fullgraph=True, **compile_mode())
    def values(rows, i):
        return rl.numeric_values(table, rows, i), rl.initial_states(table, i)

    starts = rl.initial_states(table, ids.cpu())
    for _ in range(4):
        torch.compiler.cudagraph_mark_step_begin()
        got = values(words, ids)
        assert same(got[0], want) and same(got[1], starts)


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
    for op, args in cases:
        assert set(torch.library.opcheck(op, args).values()) == {"SUCCESS"}, args[1]
