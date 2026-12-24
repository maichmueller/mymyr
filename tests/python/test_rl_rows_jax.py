"""The goals of rows (rl.is_goal, rl.num_unsatisfied_goals, rl.row_status), the arrays of their instances
(rl.initial_states, rl.goal_masks, rl.object_offsets, rl.task_domains) and rl.numeric_values on JAX arrays: under
jax.jit, jax.vmap and lax.scan, on the CPU and on a GPU, they equal the host functions bit for bit; an invalid row in a
trace gives the marker values.

The GPU parts need a device (conftest.py hides GPUs by default)."""

import gc
import os
import weakref

import numpy as np
import pytest

import mymyr
from mymyr import rl
from conftest import ROOT, no_host_waits, text_task
from row_tasks import marked_rows, open_literals, parts_task, random_masks, rows_of_every_goal, rows_of_host_axioms
from test_rl_rows import instance_arrays, native, suite_of_three

jax = pytest.importorskip("jax")
jnp = jax.numpy

IDS = np.array([3, 0, -1, 2, 3, 1, -1], np.int32)


def gpu():
    """JAX's first CUDA device, or None."""
    try:
        return jax.devices("cuda")[0]
    except RuntimeError:
        return None


def devices():
    out = [pytest.param(jax.devices("cpu")[0], id="cpu")]
    if gpu() is not None:
        out.append(pytest.param(gpu(), id="cuda"))
    else:
        out.append(pytest.param(None, id="cuda", marks=pytest.mark.skip(reason="JAX sees no CUDA device")))
    return out


device = pytest.mark.parametrize("device", devices())


@pytest.fixture
def x64():
    """Sets jax_enable_x64; the setting before the test returns after it."""
    old = jax.config.read("jax_enable_x64")
    yield lambda on: jax.config.update("jax_enable_x64", on)
    jax.config.update("jax_enable_x64", old)


def same(got, want):
    got, want = native(got), np.asarray(want)
    return got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()


def halves(words):
    return np.ascontiguousarray(words).view(np.uint32)


def numeric_batch():
    """(table, the rows as halves, ids with padding, the values of the host function)."""
    c = rows_of_every_goal()
    ids = np.where(np.arange(len(c.ids)) % 5 == 0, -1, c.ids).astype(np.int32)
    return c.table, halves(c.words), ids, rl.numeric_values(c.table, c.words, ids)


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


@pytest.fixture
def ffi():
    if not mymyr._core._rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")


@device
def test_arrays_of_the_rows_instances(device):
    suite = suite_of_three()
    want = instance_arrays(suite, IDS)
    ids = jax.device_put(IDS, device)
    traced = jax.jit(lambda i: instance_arrays(suite, i))
    for got in (instance_arrays(suite, ids), traced(ids)):
        for name, x in got.items():
            assert isinstance(x, jax.Array) and x.devices() == {device} and same(x, want[name]), name
    again = ids + 0
    with no_host_waits(device.platform != "cpu"):
        eager, compiled = instance_arrays(suite, again), traced(again)
    assert all(same(eager[name], want[name]) and same(compiled[name], want[name]) for name in want)
    # an id outside the table is an error in host memory and a padding row where nothing waits for it
    outside = jax.device_put(np.array([3, 4, -7], np.int32), device)
    padded = instance_arrays(suite, np.array([3, -1, -1], np.int32))
    assert all(same(x, padded[name]) for name, x in traced(outside).items())
    if device.platform == "cpu":
        with pytest.raises(ValueError, match="task id 4 of row 1 is outside"):
            rl.initial_states(suite, outside)
    else:
        assert all(same(x, padded[name]) for name, x in instance_arrays(suite, outside).items())
    none = traced(ids[:0])
    assert none["initial_states"].shape == (0, 2 * suite.words) and none["object_offsets"].tolist() == [0]


@device
def test_vmap_and_scan(device):
    suite = suite_of_three()
    ids = np.arange(12, dtype=np.int32).reshape(3, 4) % 5 - 1
    want = [instance_arrays(suite, row) for row in ids]
    mapped = jax.jit(jax.vmap(lambda i: instance_arrays(suite, i)))(jax.device_put(ids, device))
    _, scanned = jax.lax.scan(lambda carry, i: (carry, instance_arrays(suite, i)), 0, jax.device_put(ids, device))
    for got in (mapped, scanned):
        for name, x in got.items():
            assert all(same(x[k], want[k][name]) for k in range(3)), name
    table, words, ids, values = numeric_batch()
    n = len(ids) // 2
    got = jax.vmap(lambda w, i: rl.numeric_values(table, w, i))(
        jax.device_put(words[: 2 * n].reshape(2, n, -1), device), jax.device_put(ids[: 2 * n].reshape(2, n), device))
    assert same(got.reshape(2 * n, -1), values[: 2 * n].astype(np.float32))


@device
@pytest.mark.parametrize("on", [False, True], ids=["float32", "float64"])
def test_numeric_values(device, on, x64):
    x64(on)
    table, words, ids, want = numeric_batch()
    want = want.astype(np.float64 if on else np.float32)
    rows, k = jax.device_put(words, device), jax.device_put(ids, device)
    traced = jax.jit(lambda w, i: rl.numeric_values(table, w, i))
    assert same(rl.numeric_values(table, rows, k), want) and same(traced(rows, k), want)
    # ids outside the table and rows without the last word of the widest instances
    W = table.words
    narrow = np.concatenate([words[:, : 2 * (W - 1)], words[:, 2 * W:]], axis=1)
    needs = np.array([t.words for t in table.tasks])[np.maximum(ids, 0)]
    got = np.asarray(traced(jax.device_put(narrow, device), jax.device_put(np.where(ids == 0, 99, ids), device)))
    lost = (needs == 2) | (ids == 0)
    assert lost.any() and np.isnan(got[lost]).all() and same(got[~lost], want[~lost])
    # float64 slots
    floats = rl.TaskTable([parts_task("literals", numeric_storage="f64"),
                           parts_task("numeric", 9, numeric_storage="f64")])
    ids = np.array([1, 0, -1, 1], np.int32)
    rows = rl.initial_states(floats, ids)
    rows[0, floats.words:] = np.array([-0.0, 1 / 3, 5e-324, 1e308, 1e-40, 1 + 2**-24] * 2, np.float64).view(np.uint64)
    with np.errstate(over="ignore"):
        want = rl.numeric_values(floats, rows, ids).astype(np.float64 if on else np.float32)
    assert same(jax.jit(lambda w, i: rl.numeric_values(floats, w, i))(
        jax.device_put(halves(rows), device), jax.device_put(ids, device)), want)
    task = parts_task("numeric")
    own = jax.device_put(halves(task.encode([task.initial_state] * 2)), device)
    want = np.tile(task.initial_state.numeric_values(), (2, 1)).astype(np.float64 if on else np.float32)
    assert same(jax.jit(lambda w: rl.numeric_values(task, w))(own), want) and same(rl.numeric_values(task, own), want)


def test_float64_bits_round_to_the_nearest_float32():
    """As NumPy converts: halves to even, overflow to infinity, subnormal results, NaN."""
    from mymyr.rl.jax._rows import f64_bits_to_f32

    rng = np.random.default_rng(0)
    with np.errstate(invalid="ignore"):  # NaN of every kind
        exact = rng.integers(0, 2**32, 200_000, dtype=np.uint32).view(np.float32).astype(np.float64)
    ulp = np.abs(np.spacing(exact.astype(np.float32))).astype(np.float64)
    random_bits = rng.integers(0, 2**64, 500_000, dtype=np.uint64).view(np.float64)
    near = np.ldexp(rng.random(300_000) + 1, rng.integers(-155, 130, 300_000)) * rng.choice([-1.0, 1.0], 300_000)
    edges = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 2.0**-149, 2.0**-150, 3 * 2.0**-151, 2.0**-151, 5e-324,
                      1e-310, 2.0**-126, 2.0**-126 - 2.0**-151, 3.4028234663852886e38, 3.4028235677973366e38,
                      1.7976931348623157e308, 16777217.0, -16777217.0, 16777219.0])
    with np.errstate(all="ignore"):
        halfway = exact + ulp / 2  # ties, and their neighbours
        x = np.concatenate([edges, exact, halfway, np.nextafter(halfway, np.inf), np.nextafter(halfway, -np.inf),
                            random_bits, near])
        want = np.where(np.isnan(x), np.float32(np.nan), x.astype(np.float32)).astype(np.float32)
    bits = x.view(np.uint32).reshape(-1, 2)
    got = np.asarray(jax.jit(f64_bits_to_f32)(bits[:, 0], bits[:, 1]))
    assert got.dtype == np.float32 and got.tobytes() == want.tobytes()


def test_wrong_arguments_raise_in_a_trace():
    table, words, ids, _ = numeric_batch()
    traced = jax.jit(lambda w, i: rl.numeric_values(table, w, i))
    with pytest.raises(ValueError, match="'task_ids' must have shape"):
        traced(words, ids[1:])
    with pytest.raises(TypeError, match="'task_ids' must be an int32 array"):
        traced(words, ids.astype(np.float32))
    many = rl.TaskTable([table.tasks[0]] * 200)  # more instances than int8 has ids
    for dtype in (np.int8, np.uint8, np.int16):  # refused as in host memory
        for call in (rl.initial_states, rl.object_offsets, rl.task_domains):
            for run in (call, jax.jit(call, static_argnums=0)):
                with pytest.raises(TypeError, match="'task_ids' must"):
                    run(many, jnp.zeros(2, dtype))
    with pytest.raises(ValueError, match="'states' must be uint32"):
        traced(words[:, : 2 * table.numeric_words - 1], ids)
    with pytest.raises(ValueError, match="the states must be uint32 halves"):
        traced(words[:, : 2 * table.numeric_words - 2], ids)
    with pytest.raises(ValueError, match="needs task ids"):
        jax.jit(lambda w: rl.numeric_values(table, w))(words)
    with pytest.raises(ValueError, match="a mask test cannot decide it"):
        jax.jit(lambda i: rl.goal_masks(table, i))(ids)


# ------------------------------------------------------------------------------------------------ goals of rows
@device
def test_goals_of_rows(device, ffi):
    """Eager calls on a GPU and compiled ones on both, with invalid rows between the others."""
    c = marked_rows()
    want = wanted(c.open, c.status)
    ids = np.where(np.abs(c.ids) < 100, c.ids, 100).astype(np.int32)
    words = jax.device_put(halves(c.words), device)
    other = rl.TaskTable([text_task("gripper__prob05")])
    for table in (rl.TaskSuite([c.table]), rl.TaskSuite([c.table, other]), c.table):
        k = jax.device_put(np.where(ids >= len(c.table), len(table), ids), device)
        traced = jax.jit(lambda w, i: goal_calls(table, w, i))
        assert all_same(traced(words, k), want)
        if device.platform != "cpu":
            assert all_same(goal_calls(table, words, k), want)
        with no_host_waits(device.platform != "cpu"):
            got = traced(words, k) if device.platform == "cpu" else (*traced(words, k), *goal_calls(table, words, k))
        assert all(x.devices() == {device} for x in got) and all_same(got[:3], want) and all_same(got[-3:], want)
        none = traced(words[:0], k[:0])
        assert all_same(none, tuple(x[:0] for x in want))
    # rows with more atom words, whatever they hold, and rows without the last word of the widest instances
    W = c.table.words
    wide = np.concatenate([c.words[:, :W], np.full((len(ids), 2), ~np.uint64(0)), c.words[:, W:]], 1)
    narrow = np.concatenate([c.words[:, : W - 1], c.words[:, W:]], 1)
    status = rl.row_status(c.table, narrow, ids)
    assert set(status) == {0, 1, 2, 4}
    traced = jax.jit(lambda w, i: goal_calls(c.table, w, i))
    assert all_same(traced(jax.device_put(halves(wide), device), k), want)
    assert all_same(traced(jax.device_put(halves(narrow), device), k), wanted(c.open, status))
    task = c.table.tasks[2]
    own = [s for s, g in zip(rows_of_every_goal().states, rows_of_every_goal().ids) if g == 2]
    count = jax.jit(lambda w: rl.num_unsatisfied_goals(task, w))(jax.device_put(halves(task.encode(own)), device))
    assert same(count, rl.num_unsatisfied_goals(task, own))


@device
@pytest.mark.parametrize("rows", ["one row", "a row per state"])
def test_masks_replace_the_whole_goal(device, rows, ffi):
    c = marked_rows()
    rng, W, N = np.random.default_rng(1), c.table.words, len(c.ids)
    ids = np.where(np.abs(c.ids) < 100, c.ids, 100).astype(np.int32)
    words, k = jax.device_put(halves(c.words), device), jax.device_put(ids, device)
    traced = jax.jit(lambda w, i, p, n: goal_calls(c.table, w, i, (p, n)))
    instances = np.where((ids >= 0) & (ids < len(c.table)), ids, 0)
    for width in (1, W, W + 2):  # narrower and wider than the states
        pos, neg = random_masks(rng, c.table, instances, 1 if rows == "one row" else N, width)
        if rows == "one row" and width > 1:
            neg[0, 1] = 1  # an atom that only the wide instances have
        want = wanted(open_literals(c.words[:, :W], pos, neg), rl.row_status(c.table, c.words, ids, goals=(pos, neg)))
        goals = tuple(jax.device_put(halves(m), device) for m in (pos, neg))
        assert all_same(traced(words, k, *goals), want)
        if device.platform != "cpu":
            assert all_same(goal_calls(c.table, words, k, goals), want)
    empty = jax.device_put(np.zeros((1, 0), np.uint32), device)  # masks of no words: the empty goal
    assert all_same(traced(words, k, empty, empty), wanted(0 * c.open, c.status))


@device
def test_transforms_of_the_goals(device, ffi):
    c = rows_of_every_goal()
    n, W = len(c.ids) // 6, c.table.words
    words = jax.device_put(halves(c.words[: 6 * n]), device).reshape(6, n, -1)
    ids = jax.device_put(c.ids[: 6 * n], device).reshape(6, n)
    pos, neg = random_masks(np.random.default_rng(3), c.table, c.ids[: 6 * n], 6 * n, W)
    pos, neg = (jax.device_put(halves(m), device).reshape(6, n, -1) for m in (pos, neg))
    put = lambda x: jax.device_put(np.asarray(x, np.uint32), device)
    one, row = (put([[5, 0]] * 3 + [[3, 0]] * 3), put([[2, 0], [4, 0]] * 3)), (put([[5, 0]]), put([[2, 0]]))
    own = lambda w, i: goal_calls(c.table, w, i)
    given = lambda w, i, p, q: goal_calls(c.table, w, i, (p, q))
    half = lambda p: given(words[0], ids[0], p[None], row[1])
    own_task = c.table.tasks[0]
    starts = jax.device_put(halves(rl.initial_states(own_task, [0] * 12)), device).reshape(6, 2, -1)
    cases = [(own, (words, ids)), (given, (words, ids, pos, neg)), (lambda w, i: given(w, i, *row), (words, ids)),
             (lambda p, q: given(words[0], ids[0], p[None], q[None]), one), (half, one[:1]),
             (lambda i: given(words[0][:1], i[:1], pos[0][:1], neg[0][:1]), (ids[:1].repeat(6, 0),)),
             (lambda w: own(w, ids[0]), (words[:1].repeat(6, 0),)),
             (lambda w: goal_calls(own_task, w, None), (starts,))]
    for call, arrays in cases:
        single = jax.jit(call)
        each = [single(*(a[k] for a in arrays)) for k in range(6)]
        want = [np.stack([np.asarray(x[j]) for x in each]) for j in range(3)]
        across = tuple(jnp.moveaxis(a, 0, 1) for a in arrays)
        nested = tuple(a.reshape(2, 3, *a.shape[1:]) for a in arrays)
        assert all_same(jax.vmap(call)(*arrays), want) and all_same(jax.jit(jax.vmap(call))(*arrays), want)
        assert all_same(jax.vmap(call, in_axes=1)(*across), want)
        deep = jax.jit(jax.vmap(jax.vmap(call)))(*nested)
        assert all_same([x.reshape(6, *x.shape[2:]) for x in deep], want)
        scanned = jax.lax.scan(lambda carry, x: (carry, call(*x)), 0, arrays)[1]
        assert all_same(scanned, want)
    assert all_same(jax.vmap(own)(words, ids), [x[: 6 * n].reshape(6, n) for x in wanted(c.open, 0 * c.ids)])
    # the rows are integers: they have no gradient, and a loss over the goal counts has one in its other arguments
    loss = lambda scale, w, i: (scale * rl.num_unsatisfied_goals(c.table, w, i).astype(jnp.float32)).sum()
    grads = jax.jit(jax.vmap(jax.grad(loss), in_axes=(None, 0, 0)))(jnp.float32(2.0), words, ids)
    assert np.allclose(np.asarray(grads), c.open[: 6 * n].reshape(6, n).sum(1))


@device
def test_words_and_ids_of_64_bits(device, ffi, x64):
    """NumPy's with traced arguments, whose values JAX cuts to 32 bits unless jax_enable_x64 is on, and JAX's own."""
    c = marked_rows()
    want = wanted(c.open, c.status)
    small = np.where(np.abs(c.ids) < 100, c.ids, 100).astype(np.int32)
    pos, neg = np.full((1, 1), 5, np.uint64), np.full((1, 1), 2, np.uint64)
    masked = wanted(open_literals(c.words[:, : c.table.words], pos, neg), c.status)
    values = rl.numeric_values(c.table, rows_of_every_goal().words, np.where(c.status & 1, -1, small))
    with jax.default_device(device):
        for dtype in (np.uint64, np.int64):
            rows = c.words.view(dtype)
            assert all_same(jax.jit(lambda i: goal_calls(c.table, rows, i))(small), want)
            got = jax.jit(lambda i: goal_calls(c.table, rows, i, (pos.astype(dtype), neg.astype(dtype))))(small)
            assert all_same(got, masked)
            assert same(jax.jit(lambda i: rl.numeric_values(c.table, rows, i))(small), values.astype(np.float32))
        assert all_same(jax.jit(lambda w: goal_calls(c.table, w, c.ids))(halves(c.words)), want)
        assert same(jax.jit(lambda w: rl.numeric_values(c.table, w, c.ids))(halves(c.words)), values.astype(np.float32))
        x64(True)
        assert all_same(jax.jit(lambda w, i: goal_calls(c.table, w, i))(c.words, c.ids), want)
        assert all_same(jax.jit(lambda w, i: goal_calls(c.table, w, i))(c.words.view(np.int64), c.ids), want)
        assert same(jax.jit(lambda w, i: rl.numeric_values(c.table, w, i))(c.words, c.ids), values)


def test_goals_in_host_memory_raise_for_an_invalid_row(ffi):
    c = marked_rows()
    cpu = jax.devices("cpu")[0]
    words, ids = jax.device_put(halves(c.words), cpu), jax.device_put(np.clip(c.ids, -1, 100).astype(np.int32), cpu)
    with pytest.raises(ValueError, match="mymyr: is_goal: "):
        rl.is_goal(c.table, words, ids)
    assert same(rl.row_status(c.table, words, ids), c.status)
    good = c.status == 0
    assert same(rl.num_unsatisfied_goals(c.table, words[good], ids[good]), c.open[good])


@device
def test_wrong_arguments_of_the_goals_raise_in_a_trace(device, ffi):
    c = rows_of_every_goal()
    words, ids = jax.device_put(halves(c.words), device), jax.device_put(c.ids, device)
    zeros = jnp.zeros((len(ids), 2 * c.table.words), jnp.uint32)
    for call in (rl.is_goal, rl.num_unsatisfied_goals, rl.row_status):
        def refused(message, w, i, goals=None):
            with pytest.raises((TypeError, ValueError), match=f"^mymyr: ({call.__name__}: )?.*{message}"):
                jax.jit(lambda w, i, g: call(c.table, w, i, goals=g))(w, i, goals)

        refused("needs task ids", words, None)
        refused("'task_ids' must have shape", words, ids[1:])
        refused("'task_ids' must be an int32 array", words, ids.astype(jnp.float32))
        refused("'states' must be uint32", words[:, 1:], ids)
        refused("'states' must be uint32", words.astype(jnp.float32), ids)
        refused("the states must be uint32 halves", words[:, : 2 * c.table.numeric_words - 2], ids)
        refused("masks have 2 rows for", words, ids, (zeros[:2], zeros[:2]))
        refused("different shapes", words, ids, (zeros, zeros[:1]))
        refused("'goal_neg' must be uint32", words, ids, (zeros, zeros[:, 1:]))
        refused("a pair", words, ids, (zeros,))
        refused("a pair", words, ids, (zeros, None))


@device
def test_goals_over_axioms_that_the_device_does_not_evaluate(device, ffi):
    """The host evaluates them, a wait in every call, outside of command buffers."""
    from mymyr.rl.jax import _rows

    table, words, ids, open_ = rows_of_host_axioms()
    ids = np.where(np.arange(len(ids)) % 7 == 0, -1, ids).astype(np.int32)
    want = wanted(open_, np.where(ids == -1, 1, 0))
    rows, k = jax.device_put(halves(words), device), jax.device_put(ids, device)
    zero = jax.device_put(np.zeros((1, 2), np.uint32), device)
    own = jax.jit(lambda w, i: rl.num_unsatisfied_goals(table, w, i))
    rest = jax.jit(lambda w, i: (rl.row_status(table, w, i), *goal_calls(table, w, i, (zero, zero))))
    assert all_same(jax.jit(lambda w, i: goal_calls(table, w, i))(rows, k), want) and same(own(rows, k), want[1])
    status, *given = rest(rows, k)
    assert same(status, want[2]) and all_same(given, wanted(0 * open_, want[2]))
    if hasattr(mymyr._core, "_cuda"):  # what a CUDA build knows, wherever the call runs
        reason = _rows.goals_of(table).native.host_axioms
        assert reason.startswith("the goal of instance 1 has derived literals, and the device cannot run ")
        assert "mymyr_row_goals_sync" in own.lower(rows, k).as_text()
        assert "mymyr_row_goals_sync" not in rest.lower(rows, k).as_text()
    if device.platform != "cpu":
        from mymyr import cuda

        with no_host_waits():
            rest(rows, k)
        waits = pytest.warns(RuntimeWarning, match="^mymyr: rl.is_goal waits for the device")
        with cuda.sync_debug_mode("warn"), waits:
            assert same(rl.is_goal(table, rows, k), want[0])


@device
def test_goals_over_denormal_numbers(device, ffi):
    """XLA runs its CPU targets in threads that take denormal numbers for zero: the constraints have their values on the
    host all the same."""
    task = parts_task("numeric", numeric_storage="f64")  # (level a) is at least 2, (level c) at most (level b)
    rows = np.array(task.encode([task.initial_state] * 4))
    levels = [task.numeric_names.index(f"(level {x})") for x in "abc"]
    rows[:, task.words:][:, levels] = np.array(
        [[2, 0, 5e-324], [2, 5e-324, 0], [2, -5e-324, 0], [2 - 2**-52, 1e-310, 2e-310]]).view(np.uint64)
    want = goal_calls(task, rows, None)
    assert want[1].tolist() == [2, 1, 2, 3]
    assert all_same(jax.jit(lambda w: goal_calls(task, w, None))(jax.device_put(halves(rows), device)), want)


@device
def test_a_compiled_function_keeps_the_goals(device, ffi):
    """Lowering and compiling upload nothing; an executable outlives its table; without one, the table's goals go."""
    from mymyr.rl.jax import _rows

    c = rows_of_every_goal()
    table = rl.TaskTable(c.table.tasks)
    words, ids = jax.device_put(halves(c.words), device), jax.device_put(c.ids, device)
    lowered = jax.jit(lambda w, i: goal_calls(table, w, i)).lower(words, ids)
    compiled = lowered.compile()
    text, native = lowered.as_text(), _rows.goals_of(table).native
    assert text.count("mymyr_row_goals") >= 3 and "mymyr_row_goals_sync" not in text
    assert native.devices == [] and native.cuda_calls == native.cpu_calls == 0
    want = wanted(c.open, 0 * c.ids)
    assert all_same(compiled(words, ids), want)
    if device.platform == "cpu":
        assert native.devices == [] and native.cpu_calls == 3 and native.cuda_calls == 0
    else:
        assert native.devices == [0] and native.cpu_calls == 0 and native.cuda_calls == 3
        # the scratch of the derived goals is a result of the calls for a GPU alone
        need = native.scratch_bytes(len(ids))
        assert need > 0 and f"tensor<{need}xui8>" in text
    assert native.scratch_bytes(0) == 0
    gone = weakref.ref(table)
    del table, lowered, native
    gc.collect()
    assert gone() is None
    assert all_same(compiled(words, ids), want)  # its call site holds the goals
    with pytest.raises(ValueError, match="needs task ids"):
        jax.jit(lambda w: rl.is_goal(c.table, w))(words)


@device
def test_one_compilation_per_shape(device, ffi):
    c = rows_of_every_goal()
    table = rl.TaskTable(c.table.tasks)
    words, ids = jax.device_put(halves(c.words), device), jax.device_put(c.ids, device)
    traces = []

    @jax.jit
    def count(w, i):
        traces.append(w.shape)
        return rl.num_unsatisfied_goals(table, w, i)

    for n in (32, 64, 32, 64, 32):
        assert same(count(words[:n], ids[:n]), c.open[:n])
        if device.platform != "cpu":
            assert same(rl.num_unsatisfied_goals(table, words[:n], ids[:n]), c.open[:n])
    assert len(traces) == 2
    if device.platform != "cpu":  # an eager call compiles for its shape as well
        from mymyr.rl.jax import _rows

        assert _rows.goals_of(table).call(1, False)._cache_size() == 2


@device
def test_goal_count_value(device, ffi):
    """mctx's value function counts the open parts of every kind of goal, or the literals of an environment's masks."""
    from types import SimpleNamespace

    import mymyr.rl.jax as rj

    c = rows_of_every_goal()
    value = rj.goal_count_value(c.table)
    n = len(c.ids) // 2
    words, ids = jax.device_put(halves(c.words[: 2 * n]), device), jax.device_put(c.ids[: 2 * n], device)
    none = jnp.zeros((2 * n, 0), jnp.uint32)
    observe = lambda w, i, p, q: value(None, SimpleNamespace(states=w, task_ids=i, goal_pos=p, goal_neg=q))
    want = -c.open[: 2 * n].astype(np.float32)
    assert same(jax.jit(observe)(words, ids, none, none), want)
    assert same(jax.jit(jax.vmap(observe))(words, ids, none, none), want)  # one environment at a time
    pair = tuple(x.reshape(2, n, -1) for x in (words, none, none))
    assert same(jax.jit(observe)(pair[0], ids.reshape(2, n), *pair[1:]), want.reshape(2, n))
    pos, neg = random_masks(np.random.default_rng(5), c.table, c.ids[: 2 * n], 2 * n, c.table.words)
    masks = tuple(jax.device_put(halves(m), device) for m in (pos, neg))
    want = -open_literals(c.words[: 2 * n, : c.table.words], pos, neg).astype(np.float32)
    assert same(jax.jit(observe)(words, ids, *masks), want)
    # in an environment whose goals are derived, which masks do not hold
    task = parts_task("derived")
    env = rj.Env(task, device=device, autoreset=False)
    state, obs = env.reset(None, 3)
    assert np.asarray(rj.goal_count_value(task)(None, obs)).tolist() == [-3.0] * 3


COMMAND_BUFFERS = """
import gc
import sys
import time
import weakref
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, sys.argv[1])
from mymyr import cuda, rl
from mymyr.rl.jax import _rows
from row_tasks import marked_rows

c = marked_rows()
table, n = rl.TaskTable(c.table.tasks), len(c.ids) // 4
words = np.ascontiguousarray(c.words[: 4 * n]).view(np.uint32).reshape(4, n, -1)
ids = np.where(np.abs(c.ids) < 100, c.ids, 100).astype(np.int32)[: 4 * n].reshape(4, n)
masks = (jnp.array([[5, 0]], jnp.uint32), jnp.array([[2, 0]], jnp.uint32))


@jax.jit
def goals(xs):
    def body(carry, x):
        count = rl.num_unsatisfied_goals(table, *x)
        given = rl.is_goal(table, *x, goals=masks), rl.num_unsatisfied_goals(table, *x, goals=masks)
        return carry + count.sum(), (rl.is_goal(table, *x), count, rl.row_status(table, *x), *given)
    return jax.lax.scan(body, 0, xs)


gpu = jax.devices("gpu")[0]
xs = jax.device_put((words, ids), gpu)
for turn in range(4):  # traced into command buffers, then replayed
    if turn == 3:
        with cuda.sync_debug_mode("error"):
            total, out = goals(xs)
    else:
        total, out = goals(xs)
open_ = c.open[: 4 * n].reshape(4, n)
assert int(total) == open_.sum()
assert np.array_equal(out[0], open_ == 0) and np.array_equal(out[1], open_)
assert np.array_equal(out[2], c.status[: 4 * n].reshape(4, n))
flat = jax.device_put((words.reshape(4 * n, -1), ids.reshape(-1)), jax.devices("cpu")[0])
host = jax.jit(lambda w, i: (rl.is_goal(table, w, i, goals=masks), rl.num_unsatisfied_goals(table, w, i, goals=masks)))
for got, want in zip(out[3:], host(*flat)):
    assert np.array_equal(got, np.asarray(want).reshape(4, n))
native = _rows.goals_of(table).native
print("captured", native.captured_calls, "of", native.cuda_calls)
assert bool(native.captured_calls) == (sys.argv[2] == "on")
if sys.argv[2] == "on":  # the replays enqueue nothing themselves
    assert native.captured_calls <= 2 * 5 * 4
# without the table and its functions a worker frees the goals on the device, whatever became of XLA's streams
gone = weakref.ref(table)
del goals, host, native, table, total, out, xs
jax.clear_caches()
gc.collect()
assert gone() is None
time.sleep(1)
print("ok")
"""


@pytest.mark.parametrize("mode", ["on", "off"])
def test_command_buffers_hold_the_goals(mode, ffi):
    """Traced into XLA's command buffers and run without them, a scan over the goals of rows gives the host's arrays,
    and the replays wait for nothing."""
    from python_children import run_code

    if gpu() is None:
        pytest.skip("no visible CUDA device for JAX")
    flags = ("--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL,WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1"
             if mode == "on" else "--xla_gpu_enable_command_buffer=")
    env = dict(os.environ, XLA_FLAGS=f"{os.environ.get('XLA_FLAGS', '')} {flags}".strip())
    run = run_code(COMMAND_BUFFERS, str(ROOT / "tests/python"), mode, env=env, timeout=None, capture_output=True,
                   check=False)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    assert run.stdout.strip().endswith("ok") and "retained" not in run.stderr
