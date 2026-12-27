"""rl.RowHeuristic on JAX arrays of a GPU: the values and status equal the host's bit for bit, eagerly, under jax.jit,
jax.vmap and lax.scan, and the calls run inside XLA's command buffers without a wait."""

import gc
import os
from pathlib import Path

import numpy as np
import pytest

import mymyr
from mymyr import rl
from conftest import no_host_waits
from heuristic_rows import heuristic_rows, wanted
from perfect_rows import padded_rows, perfect_rows

jax = pytest.importorskip("jax")
jnp = jax.numpy

try:
    jax.devices("gpu")
except RuntimeError:
    pytest.skip("no visible CUDA device", allow_module_level=True)
cuda = pytest.importorskip("mymyr.cuda", reason="mymyr was built without the CUDA backend", exc_type=ImportError)

KINDS = ["max", "add", "ff", "set_additive", "h2", "lmcut"]
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def ffi():
    if not mymyr._core._rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")


def gpu(x):
    x = np.ascontiguousarray(x)
    if x.dtype in (np.uint64, np.int64) and x.ndim == 2:
        x = x.view(np.uint32)
    return jax.device_put(x, jax.devices("gpu")[0])


def same(got, want):
    got, want = np.asarray(got), np.asarray(want)
    return got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()


def registration(h):
    from mymyr.rl.jax import _rows

    return _rows._heuristics[h][0]


@pytest.mark.parametrize("kind", KINDS)
def test_eager_and_jitted_calls_equal_the_host(kind):
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, kind)
    words, ids = gpu(c.words), gpu(c.ids)
    value, status = h(words, ids)
    assert value.devices() == words.devices() and value.dtype == jnp.float32 and status.dtype == jnp.uint8
    assert same(value, wanted(c, kind)) and not np.asarray(status).any()
    run = jax.jit(lambda w, i: h(w, i))
    assert same(run(words, ids)[0], value)
    with no_host_waits():
        again = run(words, ids)
    assert same(again[0], value)
    assert h.counters["device_bytes"] > 0 and h.counters["launch_classes"] >= 1


@pytest.mark.parametrize("kind", ["ff", "h2"])
def test_masks_invalid_rows_vmap_and_scan(kind):
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, kind)
    want = wanted(c, kind)
    words, ids = gpu(c.words), np.array(c.ids)
    pos, neg = rl.goal_masks(c.suite, c.ids)
    given = jax.jit(lambda w, i, p, q: h(w, i, goals=(p, q)))(words, gpu(ids), gpu(pos), gpu(neg))
    assert same(given[0], want)
    zero = gpu(np.zeros((1, c.suite.words), np.uint64))
    assert not np.asarray(jax.jit(lambda w, i: h(w, i, goals=(zero, zero)))(words, gpu(ids))[0]).any()

    spoiled = ids.copy()
    spoiled[[1, 3]] = [-1, len(c.suite)]
    value, status = jax.jit(lambda w, i: h(w, i))(words, gpu(spoiled))
    value, status = np.asarray(value), np.asarray(status)
    assert np.isnan(value[[1, 3]]).all() and status[[1, 3]].tolist() == [1, 1]
    keep = np.ones(len(ids), bool)
    keep[[1, 3]] = False
    assert same(value[keep], want[keep]) and not status[keep].any()

    n = len(ids) // 4 * 4
    w, i = words[:n].reshape(4, -1, words.shape[1]), gpu(ids[:n].reshape(4, -1))
    mapped = jax.vmap(lambda a, b: h(a, b))(w, i)
    assert same(np.asarray(mapped[0]).reshape(-1), want[:n]) and mapped[1].shape == i.shape

    def step(carry, x):
        value, _ = h(x[0], x[1])
        return carry + jnp.sum(jnp.where(jnp.isfinite(value), value, 0)), value

    loop = jax.jit(lambda a, b: jax.lax.scan(step, jnp.float32(0), (a, b)))
    loop(w, i)
    with no_host_waits():
        _, each = loop(w, i)
    assert same(np.asarray(each).reshape(-1), want[:n])


def test_tracing_uploads_nothing_and_a_compiled_function_outlives_its_heuristic():
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, "max")
    words, ids = gpu(c.words), gpu(c.ids)
    run = jax.jit(lambda w, i: h(w, i))
    traced = run.lower(words, ids)
    assert h.counters["device_bytes"] == 0
    compiled = traced.compile()
    first = compiled(words, ids)
    assert same(first[0], wanted(c, "max"))
    del h
    gc.collect()
    assert same(compiled(words, ids)[0], first[0])
    del compiled, run
    gc.collect()


# a scan over the values of rows, run in a child process: XLA reads its command buffer flags once
COMMAND_BUFFERS = """
import gc, sys, time
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, sys.argv[1])
from mymyr import cuda, rl
from mymyr.rl.jax import _rows
from heuristic_rows import heuristic_rows, wanted

c = heuristic_rows()
h = rl.RowHeuristic(c.suite, "ff")
n = len(c.ids) // 4
words = np.ascontiguousarray(c.words[: 4 * n]).view(np.uint32).reshape(4, n, -1)
gpu = jax.devices("gpu")[0]
xs = jax.device_put((words, c.ids[: 4 * n].reshape(4, n)), gpu)
pos, neg = (np.ascontiguousarray(m).view(np.uint32) for m in rl.goal_masks(c.suite, c.ids[:n]))
masks = jax.device_put((np.zeros_like(pos[:1]), np.zeros_like(neg[:1])), gpu)  # one empty goal for every row


@jax.jit
def values(xs):
    def body(carry, x):
        value, status = h(*x)
        # (XLA records a command buffer for a sequence of kernels, not for a single one: a second call over other rows)
        given, _ = h(x[0][::-1], x[1][::-1], goals=masks)
        return carry + jnp.sum(status), (value, given)
    return jax.lax.scan(body, 0, xs)


for turn in range(4):  # traced into command buffers, then replayed
    if turn == 3:
        with cuda.sync_debug_mode("error"):
            total, (out, given) = values(xs)
    else:
        total, (out, given) = values(xs)
assert int(total) == 0 and not np.asarray(given).any()
assert np.asarray(out).tobytes() == np.asarray(wanted(c, "ff"))[: 4 * n].tobytes()
native = _rows._heuristics[h][0]
print("captured", native.captured_calls, "of", native.cuda_calls)
assert bool(native.captured_calls) == (sys.argv[2] == "on")
if sys.argv[2] == "on":  # the replays enqueue nothing themselves
    assert native.captured_calls <= 2 * 2 * 4
# without the heuristic and its functions a worker frees the tables, whatever became of XLA's streams
del values, native, h, total, out, given, xs
jax.clear_caches()
gc.collect()
time.sleep(1)
print("ok")
"""


@pytest.mark.parametrize("mode", ["on", "off"])
def test_command_buffers_hold_the_calls(mode):
    from python_children import run_code

    flags = ("--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL,WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1"
             if mode == "on" else "--xla_gpu_enable_command_buffer=")
    env = dict(os.environ, XLA_FLAGS=f"{os.environ.get('XLA_FLAGS', '')} {flags}".strip())
    run = run_code(COMMAND_BUFFERS, str(ROOT / "tests/python"), mode, env=env, timeout=None, capture_output=True,
                   check=False)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    assert run.stdout.strip().endswith("ok") and "retained" not in run.stderr


def test_an_instance_beyond_the_scratch_limit_is_refused():
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, "h2", max_scratch_bytes=16)
    with pytest.raises(Exception, match="max_scratch_bytes"):
        h(gpu(c.words), gpu(c.ids))


@pytest.mark.parametrize("source", ["host", "device"])
def test_perfect_eager_jitted_mapped_and_scanned_calls(source):
    c = perfect_rows()
    spaces = c.spaces if source == "host" else cuda.state_spaces(c.suite, remove_if_unsolvable=False)
    h = rl.RowHeuristic.perfect(c.suite, spaces)
    words, ids = gpu(c.words), gpu(c.ids)
    value, status = h(words, ids)
    assert value.devices() == words.devices() and same(value, c.auto) and not np.asarray(status).any()
    run = jax.jit(lambda w, i: h(w, i))
    assert same(run(words, ids)[0], c.auto)
    with no_host_waits():
        again = run(words, ids)
    assert same(again[0], c.auto)
    n = len(c.ids) // 4 * 4
    w, i = words[:n].reshape(4, -1, words.shape[1]), gpu(c.ids[:n].reshape(4, -1))
    mapped = jax.vmap(lambda a, b: h(a, b))(w, i)
    assert same(np.asarray(mapped[0]).reshape(-1), c.auto[:n]) and mapped[1].shape == i.shape

    def step(carry, x):
        value, _ = h(x[0], x[1])
        return carry + jnp.sum(jnp.where(jnp.isfinite(value), value, 0)), value

    loop = jax.jit(lambda a, b: jax.lax.scan(step, jnp.float32(0), (a, b)))
    loop(w, i)
    with no_host_waits():
        _, each = loop(w, i)
    assert same(np.asarray(each).reshape(-1), c.auto[:n])
    masks = rl.goal_masks(c.suite, c.ids)
    with pytest.raises(ValueError, match="takes no goal masks"):
        h(words, ids, goals=(gpu(masks[0]), gpu(masks[1])))
    wide = gpu(padded_rows(c))  # words past the instances' are padding, whatever they hold
    assert same(h(wide, ids)[0], c.auto) and same(run(wide, ids)[0], c.auto)
