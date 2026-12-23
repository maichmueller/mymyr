"""The arrays of the rows' instances (rl.initial_states, rl.goal_masks, rl.object_offsets, rl.task_domains) and
rl.numeric_values on JAX arrays: under jax.jit, jax.vmap and lax.scan, on the CPU and on a GPU, they equal the host
functions bit for bit; a traced row with an id outside the table is a padding row.

The GPU parts need a device (conftest.py hides GPUs by default)."""

import numpy as np
import pytest

from mymyr import rl
from conftest import no_host_waits
from row_tasks import parts_task, rows_of_every_goal
from test_rl_rows import instance_arrays, native, suite_of_three

jax = pytest.importorskip("jax")
jnp = jax.numpy

IDS = np.array([3, 0, -1, 2, 3, 1, -1], np.int32)


def devices():
    out = [pytest.param(jax.devices("cpu")[0], id="cpu")]
    try:
        out.append(pytest.param(jax.devices("cuda")[0], id="cuda"))
    except RuntimeError:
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
    with pytest.raises(ValueError, match="must be uint32 halves"):
        traced(words[:, : 2 * table.numeric_words - 1], ids)
    with pytest.raises(ValueError, match="needs task ids"):
        jax.jit(lambda w: rl.numeric_values(table, w))(words)
    with pytest.raises(ValueError, match="a mask test cannot decide it"):
        jax.jit(lambda i: rl.goal_masks(table, i))(ids)
