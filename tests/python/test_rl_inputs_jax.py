"""mymyr.rl.jax: the input providers of Env (``obs_inputs``) as leaves of EnvState against the independent model of
the environment loop (test_rl_inputs.Oracle), on the CPU and, with a visible GPU, on the device: jitted steps,
``lax.scan`` and ``vmap`` equal to the stepwise rollout, buffer donation, two rollouts branched from one state (a legal
self-loop and an invalid action), partial resets and refreshes with reassigned task ids, autoresets into another
domain and rings that wrap.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_inputs_jax.py
"""

import numpy as np
import pytest

from mymyr import encoding, rl
from conftest import no_host_waits
from test_rl_inputs import Oracle, check, definition, suite, table  # noqa: F401

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
rj = pytest.importorskip("mymyr.rl.jax")


def devices():
    out = ["cpu"]
    try:
        if jax.devices("gpu"):
            out.append("cuda")
    except RuntimeError:
        pass
    return out


def words_of(env, states):
    return np.ascontiguousarray(np.asarray(states)[:, : 2 * env.words]).view(np.uint64)


def make(table, dev, capacity, **options):
    spec, providers = definition(capacity=capacity)
    return rj.Env(table, device=dev, sampler=None, obs_inputs=providers, **options)


def ids_of(table, n, seed):
    return np.random.default_rng(seed).integers(0, len(table), n).astype(np.int32)


@pytest.mark.parametrize("dev", devices())
def test_jitted_rollout_matches_the_oracle(table, dev):
    env = make(table, dev, 3, max_steps=7)
    n, capacity = 12, 3
    state, obs = env.reset(jax.random.key(0), ids_of(table, n, 1))
    oracle = Oracle(n, capacity, True)
    oracle.reset(range(n), words_of(env, state.states))
    check(oracle.snapshot(range(n)), obs.inputs, capacity)
    step = jax.jit(env.step)
    reset_where = jax.jit(env.reset_where)
    refresh = jax.jit(env.refresh)
    rng = np.random.default_rng(1)
    seen = dict(moved=0, still=0, done=0, wrapped=0)
    for t in range(50):
        if t and t % 6 == 0:  # partial resets into other instances
            mask = rng.random(n) < 0.3
            state, obs = reset_where(state, jnp.asarray(mask), jnp.asarray(ids_of(table, n, t)))
            oracle.reset(np.flatnonzero(mask).tolist(), words_of(env, state.states)[mask])
            check(oracle.snapshot(range(n)), obs.inputs, capacity)
        if t and t % 9 == 0:  # the caller writes a row of another instance and refreshes
            row, other = int(rng.integers(0, n)), int(rng.integers(0, len(table)))
            changed = int(state.task_ids[row]) != other
            initial = jnp.asarray(env.initial_states[other])
            state = refresh(state._replace(states=state.states.at[row].set(initial),
                                           task_ids=state.task_ids.at[row].set(other)))
            if changed:
                oracle.reset([row], words_of(env, state.states)[row : row + 1])
        pre, pre_steps = words_of(env, state.states), np.asarray(state.steps).copy()
        actions, key = jnp.asarray(rng.integers(-1, 6, n).astype(np.int32)), jax.random.key(t)
        with no_host_waits(dev == "cuda" and t > 0):  # the first call compiles the step
            state, obs, reward, terminated, truncated, info = step(key, state, actions)
        schema = np.asarray(info["schema"])
        done = np.asarray(terminated) | np.asarray(truncated)
        expected = oracle.step(list(range(n)), pre, pre_steps, schema, np.asarray(info["binding"]), done,
                               words_of(env, state.states))
        check(expected, info["final_inputs"], capacity)
        check(oracle.snapshot(range(n)), obs.inputs, capacity)
        seen["moved"] += int((schema >= 0).sum())
        seen["still"] += int((schema < 0).sum())
        seen["done"] += int(done.sum())
        seen["wrapped"] += sum(e > capacity for e in oracle.executed)
    assert all(seen.values()), seen


def leaves(state):
    return [np.asarray(x) for x in jax.tree.leaves(state.inputs)]


def assert_same_inputs(a, b):
    for x, y in zip(leaves(a), leaves(b), strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("dev", devices())
def test_scan_and_donation_equal_the_stepwise_rollout(table, dev):
    env = make(table, dev, 2, max_steps=5)
    n, K = 8, 12
    actions = jnp.asarray(np.random.default_rng(2).integers(-1, 6, (K, n)).astype(np.int32))
    start, _ = env.reset(jax.random.key(1), ids_of(table, n, 2))
    stepwise = start
    step = jax.jit(env.step)
    for k in range(K):
        stepwise = step(jax.random.key(k), stepwise, actions[k])[0]

    def body(state, xs):
        k, action = xs
        return env.step(jax.random.key(k), state, action)[0], None

    scanned, _ = jax.jit(lambda s: jax.lax.scan(body, s, (jnp.arange(K), actions)))(start)
    assert_same_inputs(stepwise, scanned)
    # the states of reset, an eager step and refresh, donated as they are: their leaves own their buffers
    donated = jax.jit(env.step, donate_argnums=1)
    state, _ = env.reset(jax.random.key(1), jnp.asarray(ids_of(table, n, 2)))
    assert_own_buffers(state)
    state = donated(jax.random.key(0), state, actions[0])[0]
    state = env.step(jax.random.key(1), state, actions[1])[0]
    assert_own_buffers(state)
    state = env.refresh(state)
    assert_own_buffers(state)
    for k in range(2, K):
        state = donated(jax.random.key(k), state, actions[k])[0]
    assert_same_inputs(stepwise, state)


def assert_own_buffers(state):
    pointers = [x.unsafe_buffer_pointer() for x in jax.tree.leaves(state) if isinstance(x, jax.Array) and x.size]
    assert len(set(pointers)) == len(pointers)


@pytest.mark.parametrize("dev", devices())
def test_every_step_chooses_whether_it_returns_final_states(table, dev):
    """Steps with ``final=False`` leave out the final states and the providers' final arrays, nothing else: the states,
    the observations and the other results equal those of the steps that return them, alone and mixed in a scan."""
    env = make(table, dev, 2, max_steps=4)
    n, K = 8, 10
    actions = jnp.asarray(np.random.default_rng(5).integers(-1, 6, (K, n)).astype(np.int32))
    start, _ = env.reset(jax.random.key(1), ids_of(table, n, 5))
    step = {final: jax.jit(lambda key, s, a, final=final: env.step(key, s, a, final=final)) for final in (True, False)}
    states = {True: start, False: start}
    for k in range(K):
        out = {final: step[final](jax.random.key(k), states[final], actions[k]) for final in (True, False)}
        with_final, without = out[True][5], dict(out[False][5])
        assert set(with_final) - set(without) == {"final_states", "final_inputs"} and set(without) <= set(with_final)
        same = {name: with_final[name] for name in without}
        want, got = (*out[True][:5], same), (*out[False][:5], without)
        for x, y in zip(jax.tree.leaves(want), jax.tree.leaves(got), strict=True):
            np.testing.assert_array_equal(x, y)
        states = {final: out[final][0] for final in out}

    def body(state, xs):
        k, action = xs
        middle = env.step(jax.random.key(k), state, action[0], final=False)[0]
        state, *_, info = env.step(jax.random.key(k + 1), middle, action[1])
        return state, info["final_states"]

    pairs = jnp.arange(0, K, 2), actions.reshape(K // 2, 2, n)
    scanned, final_states = jax.jit(lambda s: jax.lax.scan(body, s, pairs))(start)
    assert final_states.shape == (K // 2, n, 2 * env.row_words)
    np.testing.assert_array_equal(final_states[-1], with_final["final_states"])
    for x, y in zip(jax.tree.leaves(scanned), jax.tree.leaves(states[True]), strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("dev", devices())
def test_vmap_transforms_every_leaf(table, dev):
    env = make(table, dev, 2, max_steps=5)
    n, B, K = 6, 3, 8
    rng = np.random.default_rng(3)
    starts = [env.reset(jax.random.key(b), ids_of(table, n, 10 + b))[0] for b in range(B)]
    batched = jax.tree.map(lambda *xs: jnp.stack(xs), *starts)
    actions = jnp.asarray(rng.integers(-1, 6, (K, B, n)).astype(np.int32))
    vstep = jax.jit(jax.vmap(lambda key, s, a: env.step(key, s, a)[0], in_axes=(None, 0, 0)))
    singles = list(starts)
    for k in range(K):
        batched = vstep(jax.random.key(k), batched, actions[k])
        singles = [env.step(jax.random.key(k), s, actions[k, b])[0] for b, s in enumerate(singles)]
    for b in range(B):
        assert_same_inputs(singles[b], jax.tree.map(lambda x: x[b], batched))


@pytest.mark.parametrize("dev", devices())
def test_branches_from_one_state(table, dev):
    """Two rollouts from one saved state: a legal self-loop appends a transition whose pre-step state is the
    current one, an invalid action leaves the trace as it is; the saved state is unchanged."""
    env = make(table, dev, 4)
    state, _ = env.reset(jax.random.key(0), np.zeros(2, np.int32))
    state = env.step(jax.random.key(1), state, jnp.zeros(2, jnp.int32))[0]  # one transition in each ring
    saved = jax.tree.map(np.asarray, state.inputs)
    expansion = env.expand(state.states, 8, state.task_ids, noops=True)
    loop = int(np.flatnonzero(np.asarray(expansion.noop)[0])[0])
    looped = env.step(jax.random.key(2), state, jnp.full(2, loop, jnp.int32))
    invalid = env.step(jax.random.key(2), state, jnp.full(2, 99, jnp.int32))
    assert np.asarray(looped[5]["schema"])[0] >= 0 and np.asarray(invalid[5]["schema"])[0] == -1
    a, b = looped[1].inputs["trace"], invalid[1].inputs["trace"]
    assert int(a.count[0]) == 2 and int(b.count[0]) == 1
    newest = (int(a.head[0]) + 1) % 4
    np.testing.assert_array_equal(np.asarray(a.words[0, newest]), np.asarray(state.states[0, : 2 * env.words]))
    np.testing.assert_array_equal(np.asarray(looped[1].inputs["previous"]), np.asarray(state.states[:, : 2 * env.words]))
    np.testing.assert_array_equal(np.asarray(invalid[1].inputs["previous"]), np.asarray(state.states[:, : 2 * env.words]))
    for x, y in zip(jax.tree.leaves(saved), jax.tree.leaves(state.inputs), strict=True):
        np.testing.assert_array_equal(x, np.asarray(y))


@pytest.mark.parametrize("dev", devices())
def test_autoresets_into_another_domain(suite, dev):
    env = make(suite, dev, 2, max_steps=4)
    n, capacity = 10, 2
    state, obs = env.reset(jax.random.key(0), ids_of(suite, n, 4))
    oracle = Oracle(n, capacity, True)
    oracle.reset(range(n), words_of(env, state.states))
    step = jax.jit(env.step)
    rng = np.random.default_rng(4)
    crossed = 0
    for t in range(30):
        pre, pre_steps, before = words_of(env, state.states), np.asarray(state.steps).copy(), np.asarray(state.task_ids)
        nxt = jnp.asarray(ids_of(suite, n, 100 + t))
        actions = jnp.asarray(rng.integers(-1, 6, n).astype(np.int32))
        state, obs, _, terminated, truncated, info = step(jax.random.key(t), state, actions, next_task_ids=nxt)
        done = np.asarray(terminated) | np.asarray(truncated)
        expected = oracle.step(list(range(n)), pre, pre_steps, np.asarray(info["schema"]), np.asarray(info["binding"]),
                               done, words_of(env, state.states))
        check(expected, info["final_inputs"], capacity)
        check(oracle.snapshot(range(n)), obs.inputs, capacity)
        domain = np.asarray(suite.domain_of)
        crossed += int((done & (domain[before] != domain[np.asarray(state.task_ids)])).sum())
    assert crossed


def test_labels_are_emitted_for_a_recorder_of_actions(table):
    env = make(table, "cpu", 2, labels=False)
    state, _ = env.reset(jax.random.key(0), np.zeros(2, np.int32))
    _, obs, *_, info = env.step(jax.random.key(1), state, jnp.zeros(2, jnp.int32))
    assert "binding" not in info  # the caller's choice stands; the recorder still has the bindings
    assert np.asarray(obs.inputs["trace"].binding).shape == (2, 2, env.label_width)
    # the leaves of the state: the generic count, the staged words and an age column beside the clock column
    assert env.input_bytes_per_env == sum(x.nbytes for x in jax.tree.leaves(state.inputs)) // 2
    assert env.input_bytes_per_env == rl.bytes_per_env(env.input_attachments, env.words, env.label_width) + \
        8 * env.words + 4 * 2


def test_external_inputs_come_with_each_call(table):
    spec, providers = definition(external=True)
    providers[spec.input["candidates"]] = rl.ExternalInput()
    env = rj.Env(table, device="cpu", sampler=None, obs_inputs=providers)
    with pytest.raises(ValueError, match="needs its arrays"):
        env.reset(jax.random.key(0), np.zeros(2, np.int32))
    arrays = (jnp.ones(2, jnp.int32), jnp.zeros((2, 3, 1), jnp.int32))
    state, obs = env.reset(jax.random.key(0), np.zeros(2, np.int32), inputs={spec.input["candidates"]: arrays})
    assert obs.inputs["candidates"] is arrays
    providers[spec.input["candidates"]] = rl.ExternalInput(arrays)
    with pytest.raises(ValueError, match="with each call"):
        rj.Env(table, device="cpu", obs_inputs=providers)


@pytest.mark.parametrize("dev", devices())
def test_an_external_sequence_may_be_a_ring(suite, dev):  # noqa: F811
    """Over a suite, whose rows go to the batches of their domains with their inputs, and in a jitted function: the
    observation is that of the window oldest first."""
    spec = encoding.EncodingSpec()
    events = spec.input.sequence("events", keep_last=2)
    spec.entities("moment", each=events, ref=events.source_index, fields={"dt": events.field("dt")})
    encoders = [encoding.FlatRelationEncoder(t, spec=spec) for t in suite.tables]
    env = rj.Env(suite, device=dev, sampler=None, obs_inputs={events: rl.ExternalInput()}, observation=encoders,
                 obs_capacities=dict(entities=200, args=40, collections={"moment": 16}))
    n = 6
    ids = np.arange(n, dtype=np.int32) % len(suite)
    assert len(set(np.asarray(suite.domain_of)[ids])) == 2
    count, head = np.array([0, 1, 2, 3, 3, 2], np.int32), np.array([0, 2, 1, 1, 2, 0], np.int32)
    dt = np.arange(3 * n, dtype=np.int32).reshape(n, 3)
    plain = {"count": count, "dt": np.take_along_axis(dt, (head[:, None] + np.arange(3)) % 3, axis=1)}
    ring = jax.tree.map(jnp.asarray, encoding.SequenceRing(count, head, dt=dt))
    state, want = env.reset(jax.random.key(0), ids, inputs={"events": jax.tree.map(jnp.asarray, plain)})
    jitted = jax.jit(lambda s, r: env.observation(s, inputs={"events": r}))(state, ring)
    for obs in (env.observation(state, inputs={"events": ring}), jitted):
        assert isinstance(obs.inputs["events"], encoding.SequenceRing)
        for a, b in zip(jax.tree.leaves(obs.encoding), jax.tree.leaves(want.encoding), strict=True):
            np.testing.assert_array_equal(a, b)
    assert sum(int(b.sizes["collections"]["moment"]) for b in want.encoding.batches) == int(np.minimum(count, 2).sum())


@pytest.mark.parametrize("dev", devices())
def test_the_step_updates_the_providers_in_its_own_call(table, dev):
    """The jitted step with providers is one environment call that takes the providers' leaves in place: no scatter,
    gather or second custom call, and with donation no copy of a ring column."""
    env = make(table, dev, 3, max_steps=5)
    state, _ = env.reset(jax.random.key(0), ids_of(table, 8, 5))
    hlo = jax.jit(lambda s: env.step(jax.random.key(1), s)[0], donate_argnums=0).lower(state).compile().as_text()
    assert hlo.count("custom_call_target=\"mymyr_env_step") == 1
    assert "scatter" not in hlo and "gather" not in hlo
    trace = state.inputs.rings[0]
    for column in (trace.words, trace.binding):
        dims = ",".join(str(d) for d in column.shape)
        assert "copy(" not in "\n".join(line for line in hlo.splitlines() if f"[{dims}]" in line), dims
