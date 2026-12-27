"""rl.RowHeuristic on JAX arrays on the CPU: under jax.jit, jax.vmap and lax.scan the values equal the host's bit for
bit, an invalid row is a marked row in a trace, and a compiled function keeps working after its heuristic is gone."""

import gc

import numpy as np
import pytest

import mymyr
from mymyr import rl
from heuristic_rows import heuristic_rows, wanted
from perfect_rows import perfect_rows

jax = pytest.importorskip("jax")
jnp = jax.numpy

KINDS = ["max", "ff", "set_additive", "h2", "lmcut"]


@pytest.fixture
def ffi():
    if not mymyr._core._rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")


def halves(words):
    return np.ascontiguousarray(words).view(np.uint32)


def same(got, want):
    got, want = np.asarray(got), np.asarray(want)
    return got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()


@pytest.mark.parametrize("kind", KINDS)
def test_jit_equals_the_host(kind, ffi):
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, kind)
    value, status = jax.jit(lambda w, i: h(w, i))(halves(c.words), c.ids)
    assert value.dtype == jnp.float32 and status.dtype == jnp.uint8
    assert same(value, wanted(c, kind)) and not np.asarray(status).any()
    assert same(value, h(c.words, c.ids).value)


def test_invalid_rows_are_marked_in_a_trace(ffi):
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, "ff")
    ids = c.ids.copy()
    ids[[1, 3]] = [-1, len(c.suite)]
    value, status = jax.jit(lambda w, i: h(w, i))(halves(c.words), ids)
    value, status = np.asarray(value), np.asarray(status)
    assert np.isnan(value[[1, 3]]).all() and status[[1, 3]].tolist() == [1, 1]
    keep = np.ones(len(ids), bool)
    keep[[1, 3]] = False
    assert same(value[keep], wanted(c, "ff")[keep]) and not status[keep].any()


def test_masks_vmap_and_scan(ffi):
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, "add")
    want = wanted(c, "add")
    words, n = halves(c.words), len(c.ids) // 4 * 4
    pos, neg = rl.goal_masks(c.suite, c.ids)
    given = jax.jit(lambda w, i, p, q: h(w, i, goals=(p, q)))(words, c.ids, halves(pos), halves(neg))
    assert same(given[0], want)
    w, i = words[:n].reshape(4, -1, words.shape[1]), c.ids[:n].reshape(4, -1)
    mapped = jax.vmap(lambda a, b: h(a, b))(w, i)
    assert same(np.asarray(mapped[0]).reshape(-1), want[:n]) and mapped[1].shape == i.shape
    zero = np.zeros((1, 2 * c.suite.words), np.uint32)
    empty = jax.vmap(lambda a, b: h(a, b, goals=(zero, zero)))(w, i)
    assert not np.asarray(empty[0]).any()

    def step(carry, x):
        value, _ = h(x[0], x[1])
        return carry + jnp.sum(value), value

    total, each = jax.lax.scan(step, jnp.float32(0), (w, i))
    assert same(np.asarray(each).reshape(-1), want[:n])


def test_a_compiled_function_outlives_its_heuristic(ffi):
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, "max")
    run = jax.jit(lambda w, i: h(w, i))
    first = run(halves(c.words), c.ids)
    del h
    gc.collect()
    assert same(run(halves(c.words), c.ids)[0], first[0])


def test_wrong_arguments_raise(ffi):
    c = heuristic_rows()
    h = rl.RowHeuristic(c.suite, "ff")
    with pytest.raises(ValueError, match="needs task ids"):
        jax.jit(lambda w: h(w))(halves(c.words))
    with pytest.raises(TypeError, match="'task_ids' must"):
        jax.jit(lambda w, i: h(w, i))(halves(c.words), c.ids.astype(np.float32))


def test_perfect_eager_jitted_and_mapped_calls(ffi):
    c = perfect_rows()
    h = rl.RowHeuristic.perfect(c.suite, c.spaces)
    words, ids = halves(c.words), c.ids
    value, status = h(jnp.asarray(words), jnp.asarray(ids))
    assert same(value, c.auto) and status.dtype == jnp.uint8 and not np.asarray(status).any()
    assert same(jax.jit(lambda w, i: h(w, i))(words, ids)[0], c.auto)
    n = len(ids) // 4 * 4
    w, i = words[:n].reshape(4, -1, words.shape[1]), ids[:n].reshape(4, -1)
    mapped = jax.vmap(lambda a, b: h(a, b))(w, i)
    assert same(np.asarray(mapped[0]).reshape(-1), c.auto[:n]) and mapped[1].shape == i.shape
    masks = rl.goal_masks(c.suite, c.ids)
    with pytest.raises(ValueError, match="takes no goal masks"):
        jax.jit(lambda a, b, p, q: h(a, b, goals=(p, q)))(words, ids, halves(masks[0]), halves(masks[1]))
