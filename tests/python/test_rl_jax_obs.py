"""mymyr.rl.jax: encoded observations of Env (``observation=``, ``Observation.encoding``, ``info["final_obs"]``)
against the host encoder on the same rows, bit for bit, under ``jax.jit`` and ``lax.scan``, on the CPU and, with a
visible GPU, on CUDA (and the two equal), with per-env goals.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_jax_obs.py
"""

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, assert_same, no_host_waits, text_task
from test_rl_table import sets  # noqa: F401
from test_rl_torch_obs import CAPS

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from mymyr._core import _rl_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.rl.jax as rj  # noqa: E402


def devices():
    out = ["cpu"]
    try:
        if jax.devices("gpu"):
            out.append("cuda")
    except RuntimeError:
        pass
    return out


def words(x):
    return np.ascontiguousarray(rj.as_words(np.asarray(x)))


def host(encoder, states, task_ids, goals=None):
    g = None if goals is None else tuple(words(m) for m in goals)
    return encoder.encode(words(states), np.ascontiguousarray(np.asarray(task_ids, np.int32)), goals=g)


def at(batch, k):
    """Step k of a batch stacked by lax.scan."""
    return jax.tree.map(lambda x: x[k], batch)


def caps_of(targets):
    return {**CAPS, "targets": 1 << 10} if targets else CAPS


@pytest.fixture(scope="module")
def gripper(sets):  # noqa: F811
    return rl.TaskTable(sets["gripper"])


@pytest.mark.parametrize("targets", [(), ("goal_unsatisfied",)], ids=["", "goal-nodes"])
@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_jitted_step_obs_are_the_host_encoding(gripper, dev, layout, targets):
    encoder = encoding.FlatRelationEncoder(gripper, layout=layout, targets=targets)
    env = rj.Env(gripper, device=dev, max_steps=3, observation=encoder, obs_capacities=caps_of(targets))
    key = jax.random.key(1)
    state, obs = env.reset(key, 16)
    assert_same(obs.encoding, host(encoder, obs.states, obs.task_ids))
    step = jax.jit(env.step)
    resets = 0
    for t in range(8):
        before, key = state, jax.random.key(t)
        with no_host_waits(dev == "cuda" and t > 0):  # the first call compiles the step
            state, obs, reward, terminated, truncated, info = step(key, state)
        assert_same(obs.encoding, host(encoder, obs.states, obs.task_ids))
        assert_same(info["final_obs"], host(encoder, info["final_states"], before.task_ids))
        resets += int(np.asarray(terminated | truncated).sum())
    assert resets > 0


@pytest.mark.parametrize("dev", devices())
def test_exact_obs_of_eager_calls(gripper, dev):
    encoder = encoding.FlatRelationEncoder(gripper)
    env = rj.Env(gripper, device=dev, max_steps=3, observation=encoder)
    state, obs = env.reset(jax.random.key(2), 8)
    state, obs, *_ = env.step(jax.random.key(3), state)
    assert obs.encoding.sizes is None
    assert_same(obs.encoding, host(encoder, obs.states, obs.task_ids))
    with pytest.raises(ValueError, match="capacities are required"):
        jax.jit(env.step)(jax.random.key(3), state)


@pytest.mark.parametrize("dev", devices())
def test_scanned_rollout_obs(gripper, dev):
    encoder = encoding.FlatRelationEncoder(gripper)
    env = rj.Env(gripper, device=dev, max_steps=3, observation=encoder, obs_capacities=CAPS)
    state, _ = env.reset(jax.random.key(4), 12)
    K = 6

    def body(s, key):
        s2, obs, _, _, _, info = env.step(key, s)
        return s2, (obs.states, obs.task_ids, obs.encoding, info["final_states"], s.task_ids, info["final_obs"])

    keys = jax.random.split(jax.random.key(5), K)
    rollout = jax.jit(lambda s: jax.lax.scan(body, s, keys))
    rollout(state)
    with no_host_waits(dev == "cuda"):
        _, (states, ids, obs, final, before, final_obs) = rollout(state)
    for k in range(K):
        assert_same(at(obs, k), host(encoder, states[k], ids[k]))
        assert_same(at(final_obs, k), host(encoder, final[k], before[k]))


def test_cpu_and_cuda_obs_are_equal(gripper):
    if "cuda" not in devices():
        pytest.skip("no visible CUDA device for JAX")
    encoder = encoding.FlatRelationEncoder(gripper)
    out = []
    for dev in ("cpu", "cuda"):
        env = rj.Env(gripper, device=dev, max_steps=3, observation=encoder, obs_capacities=CAPS)
        state, _ = env.reset(jax.random.key(6), 10)
        step = jax.jit(env.step)
        batches = []
        for t in range(4):
            state, obs, *_ = step(jax.random.key(t), state)
            batches.append({k: np.asarray(v) for k, v in obs.encoding.as_dict("numpy").items()})
        out.append(batches)
    for a, b in zip(*out):
        assert a.keys() == b.keys()
        for key in a:
            assert np.array_equal(a[key], b[key]), key  # the capacity forms, tails included


@pytest.mark.parametrize("dev", devices())
def test_per_env_goals_are_the_goal_relations(gripper, dev):
    encoder = encoding.FlatRelationEncoder(gripper)
    env = rj.Env(gripper, device=dev, goals=True, max_steps=3, observation=encoder, obs_capacities=CAPS)
    probe = rj.Env(gripper, device=dev)
    ids = jnp.asarray(np.arange(8) % len(gripper), jnp.int32)
    ps, _ = probe.reset(jax.random.key(0), ids)
    for t in range(3):
        ps, *_ = probe.step(jax.random.key(10 + t), ps)
    gpos = ps.states[:, : 2 * env.words]
    gneg = jnp.zeros_like(gpos)
    state, obs = env.reset(jax.random.key(0), ids, goal_pos=gpos, goal_neg=gneg)
    assert_same(obs.encoding, host(encoder, obs.states, obs.task_ids, goals=(obs.goal_pos, obs.goal_neg)))
    step = jax.jit(env.step)
    for t in range(4):
        before = state
        state, obs, _, _, _, info = step(jax.random.key(t), state)
        assert_same(obs.encoding, host(encoder, obs.states, obs.task_ids, goals=(obs.goal_pos, obs.goal_neg)))
        assert_same(info["final_obs"], host(encoder, info["final_states"], before.task_ids,
                                            goals=(before.goal_pos, before.goal_neg)))


def test_without_autoreset_the_final_obs_is_the_obs(gripper):
    encoder = encoding.FlatRelationEncoder(gripper)
    env = rj.Env(gripper, device="cpu", autoreset=False, observation=encoder, obs_capacities=CAPS)
    state, _ = env.reset(jax.random.key(1), 4)
    state, obs, _, _, _, info = env.step(jax.random.key(2), state)
    assert info["final_obs"] is obs.encoding


def test_refusals(gripper, sets):  # noqa: F811
    encoder = encoding.FlatRelationEncoder(gripper)
    with pytest.raises(ValueError, match="an encoder that reads the actions"):
        rj.Env(gripper, device="cpu", observation=encoding.FlatRelationEncoder(gripper, include_actions=False),
               obs_actions=True)
    with pytest.raises(ValueError, match="another table"):
        rj.Env(gripper, device="cpu", observation=encoding.FlatRelationEncoder(rl.TaskTable(sets["gripper"][:2])))
    with pytest.raises(ValueError, match="need an observation encoder"):
        rj.Env(gripper, device="cpu", obs_capacities=CAPS)
    with pytest.raises(TypeError, match="FlatRelationEncoder"):
        rj.Env(gripper, device="cpu", observation=encoding.FlatTransitionEncoder(gripper))


def test_an_encoder_whose_batches_jax_does_not_hold_is_refused_at_construction(gripper, suite):
    """The environment names the option when it is made, not at the first reset; the suite's encoder too."""
    refused = [
        (encoding.SimpleEncoder(gripper), "does not encode Simple.*outputs="),
        (encoding.FlatRelationEncoder(gripper, outputs=("simple",)), "does not encode Simple.*outputs="),
        (encoding.FlatRelationEncoder(gripper, outputs=("relations", "simple")), "does not encode Simple.*outputs="),
        (encoding.FlatRelationEncoder(gripper, statics="shared"), "does not encode shared statics.*statics="),
        (encoding.FlatRelationEncoder(gripper, index_dtype="int64"), "index_dtype='int64' needs .*jax_enable_x64"),
    ]
    for encoder, message in refused:
        for capacities in (CAPS, None):
            with pytest.raises(ValueError, match=f"^mymyr: observation: .*{message}"):
                rj.Env(gripper, device="cpu", observation=encoder, obs_capacities=capacities)
    encoders = [encoding.FlatRelationEncoder(suite.tables[0]), encoding.SimpleEncoder(suite.tables[1])]
    for observation in (encoders, encoding.SuiteEncoder(suite, encoding.SimpleEncoder)):
        with pytest.raises(ValueError, match="^mymyr: observation: encoder [01]: .*does not encode Simple"):
            rj.Env(suite, device="cpu", observation=observation)
    old = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        encoder = encoding.FlatRelationEncoder(gripper, index_dtype="int64")
        env = rj.Env(gripper, device="cpu", observation=encoder, obs_capacities=CAPS)
        _, obs = env.reset(jax.random.key(0), 2)
        assert_same(obs.encoding, host(encoder, obs.states, obs.task_ids))
    finally:
        jax.config.update("jax_enable_x64", old)


def test_an_encoder_whose_axioms_the_device_cannot_evaluate_is_refused_at_construction():
    """The environment passes no derived words, so a table whose instances need them has no encoded observation; one
    whose axioms the device evaluates has."""
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    try:
        from mymyr import cuda  # noqa: F401
    except ImportError:
        pytest.skip("mymyr was built without the CUDA backend")
    from test_encoding_jax import gated_task

    table = rl.TaskTable([gated_task(3), gated_task(2100)])
    for capacities in (CAPS, None):
        with pytest.raises(ValueError, match="^mymyr: observation: .*derived words are required"):
            rj.Env(table, device="cpu", observation=encoding.FlatRelationEncoder(table), obs_capacities=capacities)
    small = rl.TaskTable([gated_task(3), gated_task(5)])
    encoder = encoding.FlatRelationEncoder(small)
    _, obs = rj.Env(small, device="cpu", observation=encoder, obs_capacities=CAPS).reset(jax.random.key(0), 4)
    assert_same(obs.encoding, host(encoder, obs.states, obs.task_ids))


def test_without_an_encoder_there_is_no_encoding():
    task = text_task("gripper__prob05")
    env = rj.Env(task, device="cpu")
    state, obs = env.reset(jax.random.key(0), 2)
    assert obs.encoding is None
    _, obs, _, _, _, info = env.step(jax.random.key(0), state)
    assert obs.encoding is None and "final_obs" not in info


# ------------------------------------------------------------------------------------------------ live rows and suites


@pytest.fixture(scope="module")
def suite(sets):  # noqa: F811
    return rl.TaskSuite([rl.TaskTable(sets["gripper"]), rl.TaskTable(sets["blocks"])])


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_live_rows_are_the_first_rows(gripper, dev, layout):
    from mymyr.encoding import jax as ej

    encoder = encoding.FlatRelationEncoder(gripper, layout=layout)
    env = rj.Env(gripper, device=dev, max_steps=3)
    state, obs = env.reset(jax.random.key(3), 12)
    for t in range(3):
        state, obs, *_ = env.step(jax.random.key(t), state)
    encode = jax.jit(lambda rows, ids, live: ej.encode(encoder, rows, ids, capacities={"graphs": 12, **CAPS}, live=live))
    r = encoder.num_relations
    for live in (-3, 0, 1, 7, 12, 30, np.uint32(1 << 31), np.uint32((1 << 32) - 1)):
        batch = encode(obs.states, obs.task_ids, jnp.asarray(live))
        k = max(0, min(int(live), 12))
        assert int(batch.device_graphs) == k and batch.num_graphs == k
        if k:
            assert_same(batch, host(encoder, obs.states[:k], obs.task_ids[:k]))
        else:
            assert batch.sizes["entities"] == 0
        full = {name: np.asarray(a) for name, a in batch._arrays.items()}
        for name, start in (("task_ids", k), ("num_objects", k), ("entity_offsets", k + 1),
                            ("relation_offsets", k * r + 1), ("relation_arg_offsets", k * r + 1)):
            assert not full[name].reshape(-1)[start:].any(), (live, name)  # zero past the live graphs


def test_live_rows_on_cpu_and_cuda_are_equal(gripper):
    if "cuda" not in devices():
        pytest.skip("no visible CUDA device for JAX")
    from mymyr.encoding import jax as ej

    encoder = encoding.FlatRelationEncoder(gripper)
    env = rj.Env(gripper, device="cpu", max_steps=3)
    state, obs = env.reset(jax.random.key(3), 12)
    state, obs, *_ = env.step(jax.random.key(1), state)
    out = []
    for dev in ("cpu", "cuda"):
        rows, ids = jax.device_put((obs.states, obs.task_ids), jax.devices(dev)[0])
        call = jax.jit(lambda r, i: ej.encode(encoder, r, i, capacities={"graphs": 12, **CAPS}, live=jnp.int32(5)))
        out.append([np.asarray(x) for x in jax.tree_util.tree_leaves(call(rows, ids))])
    for a, b in zip(*out, strict=True):
        assert np.array_equal(a, b)


def test_live_rows_need_capacities(gripper):
    from mymyr.encoding import jax as ej

    encoder = encoding.FlatRelationEncoder(gripper)
    rows = jnp.zeros((2, 2 * gripper.words), jnp.uint32)
    with pytest.raises(ValueError, match="need capacities"):
        ej.encode(encoder, rows, jnp.zeros(2, jnp.int32), live=1)


def suite_check(suite, encoders, obs, states, task_ids, goals=None):
    """A SuiteObservation against the host encodings of each domain's rows."""
    ids = np.asarray(task_ids).astype(np.int64)
    domain = np.asarray(suite.domain_of)[ids]
    local = np.asarray(suite.local_ids, np.int32)[ids]
    assert np.array_equal(np.asarray(obs.domain), domain)
    index = np.asarray(obs.index)
    for d, encoder in enumerate(encoders):
        rows = np.flatnonzero(domain == d)
        assert np.array_equal(index[rows], np.arange(len(rows)))
        assert obs.batches[d].num_graphs == len(rows)
        g = None if goals is None else (np.asarray(goals[0])[rows], np.asarray(goals[1])[rows])
        assert_same(obs.batches[d], host(encoder, np.asarray(states)[rows], local[rows], goals=g))


@pytest.mark.parametrize("targets", [(), ("goal",)], ids=["", "goal-nodes"])
@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("goals", [False, True])
def test_suite_obs_are_one_batch_per_domain(suite, dev, goals, targets):
    encoders = [encoding.FlatRelationEncoder(t, targets=targets) for t in suite.tables]
    env = rj.Env(suite, device=dev, goals=goals, max_steps=3, observation=encoders, obs_capacities=caps_of(targets))
    state, obs = env.reset(jax.random.key(7), 20)

    def masks(o):
        return (o.goal_pos, o.goal_neg) if goals else None

    suite_check(suite, encoders, obs.encoding, obs.states, obs.task_ids, masks(obs))
    step = jax.jit(env.step)
    for t in range(5):
        before, key = state, jax.random.key(t)
        with no_host_waits(dev == "cuda" and t > 0):
            state, obs, _, _, _, info = step(key, state)
        assert isinstance(obs.encoding, rj.SuiteObservation)
        suite_check(suite, encoders, obs.encoding, obs.states, obs.task_ids, masks(obs))
        suite_check(suite, encoders, info["final_obs"], info["final_states"], before.task_ids,
                    (before.goal_pos, before.goal_neg) if goals else None)


def test_exact_suite_obs(suite):
    encoders = [encoding.FlatRelationEncoder(t) for t in suite.tables]
    env = rj.Env(suite, device="cpu", max_steps=3, observation=encoders)
    state, obs = env.reset(jax.random.key(8), 10)
    state, obs, *_ = env.step(jax.random.key(1), state)
    suite_check(suite, encoders, obs.encoding, obs.states, obs.task_ids)
    assert all(b.sizes is None for b in obs.encoding.batches)


def test_scanned_suite_obs(suite):
    encoders = [encoding.FlatRelationEncoder(t) for t in suite.tables]
    env = rj.Env(suite, device=devices()[-1], max_steps=3, observation=encoders, obs_capacities=CAPS)
    state, _ = env.reset(jax.random.key(9), 12)
    K = 4

    def body(s, key):
        s2, obs, *_ = env.step(key, s)
        return s2, (obs.states, obs.task_ids, obs.encoding)

    _, (states, ids, obs) = jax.jit(lambda s: jax.lax.scan(body, s, jax.random.split(jax.random.key(2), K)))(state)
    for k in range(K):
        suite_check(suite, encoders, at(obs, k), states[k], ids[k])


def test_suite_refusals(suite, gripper):
    with pytest.raises(ValueError, match="2 encoders"):
        rj.Env(suite, device="cpu", observation=encoding.FlatRelationEncoder(gripper))
    encoders = [encoding.FlatRelationEncoder(t) for t in reversed(suite.tables)]
    with pytest.raises(ValueError, match="domain 0 of the suite"):
        rj.Env(suite, device="cpu", observation=encoders)


def numeric_table(name="cs-drone"):
    return rl.TaskTable([mymyr.Task.from_text(str(ROOT / f"tests/data/numeric_tasks/{name}.txt"))])


def fitted(encoder, env, key, margin=2):
    """Capacities that hold what some steps of the environments observe, measured with the host encoder."""
    state, obs = env.reset(key, 8)
    most = {}
    for t in range(6):
        batch = host(encoder, obs.states, obs.task_ids)
        sizes = {"entities": int(batch.entity_offsets[-1]), "args": int(batch.relation_arg_offsets[-1]),
                 "numeric": len(batch.numeric_values)}
        most = {k: max(most.get(k, 0), v) for k, v in sizes.items()}
        state, obs, *_ = env.step(jax.random.key(100 + t), state)
    return {k: margin * v for k, v in most.items()}


@pytest.mark.parametrize("fit", ["fitted", "given"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("dev", devices())
def test_numeric_observations_are_the_host_encoding_in_jit_and_scan(dev, dtype, fit):
    """A table with numeric functions: reset, step, a scan and Env.rollout encode the rows with their numeric values."""
    table = numeric_table()
    old = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", dtype == "float64")
    try:
        encoder = encoding.FlatRelationEncoder(table, numeric_dtype=dtype, goal_derivations=())
        env = rj.Env(table, device=dev, max_steps=4, observation=encoder)
        caps = fitted(encoder, env, jax.random.key(0)) if fit == "fitted" else {"entities": 512, "args": 512,
                                                                                "numeric": 256}
        env = rj.Env(table, device=dev, max_steps=4, observation=encoder, obs_capacities=caps)
        state, obs = env.reset(jax.random.key(1), 8)
        assert obs.encoding.numeric_values.shape == (caps["numeric"],)
        assert_same(obs.encoding, host(encoder, obs.states, obs.task_ids))
        step = jax.jit(env.step)
        for t in range(6):
            before = state
            # a numeric table steps on the general path, which waits for the device to read the successor count;
            # the observation's encoding is what this test is about
            state, obs, _, _, _, info = step(jax.random.key(t), state)
            want = host(encoder, obs.states, obs.task_ids)
            assert_same(obs.encoding, want)
            assert obs.encoding.sizes["numeric"] == len(want.numeric_values)
            assert_same(info["final_obs"], host(encoder, info["final_states"], before.task_ids))
        K = 5

        def body(s, key):
            s2, o, _, _, _, i = env.step(key, s)
            return s2, (o.states, o.task_ids, o.encoding, i["final_states"], s.task_ids, i["final_obs"])

        keys = jax.random.split(jax.random.key(5), K)
        _, (states, ids, scanned, final, before, final_obs) = jax.jit(lambda s: jax.lax.scan(body, s, keys))(state)
        for k in range(K):
            assert_same(at(scanned, k), host(encoder, states[k], ids[k]))
            assert_same(at(final_obs, k), host(encoder, final[k], before[k]))
        state, taken = jax.jit(lambda key, s: env.rollout(key, s, K, final=True))(jax.random.key(7), state)
        for k in range(K):
            assert_same(at(taken.obs, k), host(encoder, taken.states[k], taken.task_ids[k]))
        assert taken.obs.numeric_values.shape == (K, caps["numeric"])
        assert not np.asarray(taken.obs_sizes[:, 5, 0]).any()
    finally:
        jax.config.update("jax_enable_x64", old)


def test_numeric_observations_of_the_cpu_and_cuda_are_equal():
    if "cuda" not in devices():
        pytest.skip("no visible CUDA device for JAX")
    table = numeric_table()
    encoder = encoding.FlatRelationEncoder(table, goal_derivations=())
    out = []
    for dev in ("cpu", "cuda"):
        env = rj.Env(table, device=dev, max_steps=3, observation=encoder,
                     obs_capacities={"entities": 512, "args": 512, "numeric": 256})
        state, _ = env.reset(jax.random.key(6), 10)
        step = jax.jit(env.step)
        batches = []
        for t in range(4):
            state, obs, *_ = step(jax.random.key(t), state)
            batches.append({k: np.asarray(v) for k, v in obs.encoding.as_dict("numpy").items()})
        out.append(batches)
    for a, b in zip(*out):
        assert a.keys() == b.keys()
        for key in a:
            assert np.array_equal(a[key], b[key]), key


def test_a_numeric_environment_names_what_its_observation_needs():
    table = numeric_table()
    old = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    try:
        wide = encoding.FlatRelationEncoder(table, numeric_dtype="float64")
        with pytest.raises(ValueError, match="^mymyr: observation: numeric_dtype='float64' needs 64-bit JAX arrays: "
                                             "enable jax_enable_x64, or encode with numeric_dtype='float32'"):
            rj.Env(table, device="cpu", observation=wide)
    finally:
        jax.config.update("jax_enable_x64", old)


@pytest.mark.parametrize("dev", devices())
def test_numeric_observations_compare_the_goals_with_the_previous_states(dev):
    """An encoder that reads the previous states gets whole rows of a numeric table, the numeric words too."""
    table = numeric_table()
    encoder = encoding.FlatRelationEncoder(table, goal_derivations=("plain", "added_satisfied"),
                                           targets=("goal_added_satisfied",))
    assert encoder.reads_previous
    env = rj.Env(table, device=dev, max_steps=3, observation=encoder,
                 obs_capacities={"entities": 512, "args": 512, "numeric": 256, "targets": 256})

    def want(obs, previous):
        return encoder.encode(words(obs.states), np.ascontiguousarray(np.asarray(obs.task_ids, np.int32)),
                              previous=words(previous))

    state, obs = env.reset(jax.random.key(3), 8)
    assert_same(obs.encoding, want(obs, obs.states))  # at the first state of an episode the state is its own previous
    step = jax.jit(env.step)
    for t in range(6):
        before = state
        state, obs, _, terminated, truncated, _ = step(jax.random.key(t), state)
        previous = jnp.where((terminated | truncated)[:, None], obs.states, before.states)
        assert_same(obs.encoding, want(obs, previous))
