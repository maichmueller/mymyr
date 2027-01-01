"""rl.outcomes and rl.outcome_mean on JAX arrays: the same as in NumPy, eager, jitted, scanned and differentiated."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from outcome_cases import batch, det, expected, mymyr, rl, space, state_rows  # noqa: E402

import mymyr.rl.jax as rj  # noqa: E402


def devices():
    try:
        return [jax.devices("cpu")[0], jax.devices("gpu")[0]]
    except RuntimeError:
        return [jax.devices("cpu")[0]]


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    found = devices()
    if request.param == "cuda" and len(found) == 1:
        pytest.skip("JAX sees no CUDA device")
    with jax.default_device(found[request.param == "cuda"]):
        yield found[request.param == "cuda"]


def value_of(successors):
    """outcome_cases.values_of of rows of uint32 halves."""
    low, high = successors[:, 0::2].sum(axis=1, dtype=jnp.uint32), successors[:, 1::2].sum(axis=1, dtype=jnp.uint32)
    return (low + high).astype(jnp.float32) % 1024 / 1024


def numpy_values(successors):
    halves = np.ascontiguousarray(successors).view(np.uint32)
    return (halves.sum(axis=1, dtype=np.uint32).astype(np.float32) % 1024) / np.float32(1024)


def wanted(table, rows, ids, capacity=None):
    x, o, _ = expected(table, rows, ids, capacity)
    return x, o, rl.outcome_mean(numpy_values(np.asarray(x.succ)), o)


def check(o, q, want, total):
    x, theirs, mean = want
    np.testing.assert_array_equal(np.asarray(o.action_row)[:total], theirs.action_row[:total])
    np.testing.assert_allclose(np.asarray(o.probability)[:total], theirs.probability[:total], rtol=1e-7)
    np.testing.assert_array_equal(np.asarray(o.is_action)[:total], theirs.is_action[:total])
    np.testing.assert_allclose(np.asarray(q)[:total], mean[:total], rtol=1e-6)
    assert (np.asarray(o.action_row)[total:] == -1).all() and (np.asarray(o.probability)[total:] == 0).all()
    assert (np.asarray(q)[total:] == -np.inf).all()


def arrays(rows, ids):
    return jnp.asarray(np.ascontiguousarray(rows).view(np.uint32)), jnp.asarray(ids)


@pytest.mark.parametrize("kind", ["table", "suite"])
def test_equal_to_numpy_eager_and_jitted(device, kind):
    table, rows, ids = batch(kind)
    want = wanted(table, rows, ids)
    total = len(want[0].parent)
    states, task_ids = arrays(rows, ids)

    def step(states, task_ids):
        x = rj.expand_flat(table, states, task_ids, capacity=total + 7)
        o = rl.outcomes(table, x, task_ids)
        return o, rl.outcome_mean(value_of(x.succ), o)

    for run in (step, jax.jit(step)):
        o, q = run(states, task_ids)
        assert q.dtype == jnp.float32 and q.devices() == {device}
        check(o, q, want, total)
    x = rl.expand(table, states, task_ids)
    o = rl.outcomes(table, x, task_ids)
    check(o, rl.outcome_mean(value_of(x.succ), o), want, total)


def test_a_capacity_below_the_successors(device):
    table, rows, ids = batch("table")
    total = len(wanted(table, rows, ids)[0].parent)
    want = wanted(table, rows, ids, capacity=total // 2)
    states, task_ids = arrays(rows, ids)
    x = rj.expand_flat(table, states, task_ids, capacity=total // 2)
    o = rl.outcomes(table, x, task_ids)
    assert jnp.isnan(o.probability).any()
    np.testing.assert_allclose(np.asarray(o.probability), want[1].probability, rtol=1e-7)
    np.testing.assert_allclose(np.asarray(rl.outcome_mean(value_of(x.succ), o)), want[2], rtol=1e-6)


def test_in_a_scan_with_the_environment(device):
    table = rl.TaskTable([det("courier")])
    env = rj.Env(table, max_steps=5)
    state, _ = env.reset(jax.random.key(0), 6)

    def body(state, key):
        x = env.expand_flat(state.states, 256, state.task_ids)
        o = rl.outcomes(table, x)
        q = rl.outcome_mean(value_of(x.succ), o)
        target = rl.segment_improve(jnp.where(o.is_action, 0.0, -jnp.inf), jnp.where(o.is_action, q, 0.0), x.offsets)
        action = rl.segment_sample(target, x.offsets, seed=key, env_ids=state.env_ids, draws=state.draws)
        next_state, *_, info = env.step(key, state, action)
        return next_state, (state.states, o.probability, q, action, info["invalid"])

    _, (states, probability, q, action, invalid) = jax.lax.scan(body, state, jax.random.split(jax.random.key(1), 4))
    assert not invalid.any() and not jnp.isnan(probability).any()
    for t in range(4):
        rows = np.asarray(states[t]).view(np.uint64)
        want = wanted(table, rows, np.zeros(len(rows), np.int32))
        total = len(want[0].parent)
        np.testing.assert_allclose(np.asarray(q[t])[:total], want[2], rtol=1e-6)


def test_gradients(device):
    task = det("tires")
    states = jnp.asarray(np.ascontiguousarray(state_rows(task, 20)).view(np.uint32))
    x = rj.expand_flat(task, states, capacity=128)
    o = rl.outcomes(task, x)
    value = jnp.linspace(0, 1, 128)

    def loss(value):
        return jnp.where(o.is_action, rl.outcome_mean(value, o), 0.0).sum()

    np.testing.assert_allclose(np.asarray(jax.jit(jax.grad(loss))(value)), np.asarray(o.probability), rtol=1e-6)


def test_64_bit_integers():
    table, rows, ids = batch("table")
    want = wanted(table, rows, ids)
    total = len(want[0].parent)
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        x = rj.expand_flat(table, *arrays(rows, ids), capacity=total)
        o = rl.outcomes(table, x, jnp.asarray(ids))
        assert o.action_row.dtype == jnp.int64 and o.probability.dtype == jnp.float64
        np.testing.assert_array_equal(np.asarray(o.probability), want[1].probability)
        np.testing.assert_array_equal(np.asarray(o.action_row), want[1].action_row)


def test_refusals():
    task = det("tires")
    x = rj.expand_flat(task, jnp.asarray(state_rows(task, 2).view(np.uint32)), capacity=16)
    with pytest.raises(ValueError, match="drop_noops"):
        rl.outcomes(task, rj.expand_flat(task, jnp.asarray(state_rows(task, 2).view(np.uint32)), capacity=16,
                                         drop_noops=True))
    with pytest.raises(TypeError, match="framework of 'x'"):
        rl.outcomes(task, x, np.zeros(2, np.int32))


class _Rows:
    def __init__(self, parent, schema, binding, offsets):
        self.parent, self.schema, self.binding, self.offsets = parent, schema, binding, offsets


def test_keys_past_32_bit_integers_are_refused():
    task = det("tires")  # 5 schemas
    rows = jax.ShapeDtypeStruct((16,), jnp.int32)
    offsets = jax.ShapeDtypeStruct((2**29 + 1,), jnp.int32)  # abstract: nothing is allocated
    with pytest.raises(ValueError, match="do not fit the keys of int32 integers"):
        jax.eval_shape(lambda *a: rl.outcomes(task, _Rows(*a)), rows, rows,
                       jax.ShapeDtypeStruct((16, 2), jnp.int32), offsets)


def test_under_vmap(device):
    task = det("tires")
    rows = jnp.asarray(np.ascontiguousarray(state_rows(task, 8)).view(np.uint32))

    def values(states):
        x = rj.expand_flat(task, states, capacity=32)
        return rl.outcome_mean(jnp.linspace(0, 1, 32), rl.outcomes(task, x))

    mapped = jax.vmap(values)(rows.reshape(2, 4, -1))
    np.testing.assert_array_equal(np.asarray(mapped), np.stack([values(rows[:4]), values(rows[4:])]))



@pytest.mark.parametrize("name", ["arms", "relay"])
def test_witness_pruned_expansions_are_complete(device, name):
    task = det(name)
    rows = np.array(space(name).arrays()["state_words"])[:100]
    want = rl.expand(task, rows, witness_pruning=True)
    theirs = rl.outcomes(task, want)
    table = rl.TaskTable([task])
    states, ids = arrays(rows, np.zeros(len(rows), np.int32))
    x = rj.expand_flat(table, states, ids, capacity=len(want.parent), witness_pruning=True)
    o = rl.outcomes(table, x, ids)
    assert not np.isnan(np.asarray(o.probability)).any()
    np.testing.assert_array_equal(np.asarray(o.action_row), theirs.action_row)
    np.testing.assert_allclose(np.asarray(o.probability), theirs.probability, rtol=1e-7)
