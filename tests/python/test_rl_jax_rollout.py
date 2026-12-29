"""mymyr.rl.jax: ``Env.rollout``, the scan of a policy and the step. It equals the loop of steps field by field, bit for
bit, with every kind of observation, and without a policy the rollout of the torch environments with the same seed.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_jax_rollout.py
"""

import numpy as np
import pytest

from mymyr import encoding, rl
from conftest import no_host_waits
import numeric_levels_task
from test_rl_inputs import definition, table  # noqa: F401
from test_rl_table import sets  # noqa: F401

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from mymyr._core import _rl_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.rl.jax as rj  # noqa: E402

CAPS = dict(entities=1 << 12, args=1 << 14)
N, K = 12, 5
SEED = 3


def devices():
    out = ["cpu"]
    try:
        if jax.devices("gpu"):
            out.append("cuda")
    except RuntimeError:
        pass
    return out


@pytest.fixture(scope="module")
def gripper(sets):  # noqa: F811
    return rl.TaskTable(sets["gripper"][:3])


@pytest.fixture(scope="module")
def suite(sets):  # noqa: F811
    return rl.TaskSuite([rl.TaskTable(sets["gripper"][:2]), rl.TaskTable(sets["blocks"][:2])])


CASES = ["states", "records", "relations", "actions", "history", "suite", "absorbing", "numeric"]


@pytest.fixture
def make(gripper, suite, table):  # noqa: F811
    """make(case, device): environments, and the arguments ``inputs`` of their calls."""

    def build(case, device):
        options = dict(device=device, max_steps=4)
        if case == "states":
            return rj.Env(gripper, labels=False, **options), None
        if case == "records":
            return rj.Env(gripper, goals=True, costs=True, track_visited=32, sampler=rl.InstanceSampler(3, [1, 4, 2]),
                          step_reward=-0.1, **{**options, "max_steps": [4, 2, 3]}), None
        if case == "history":
            spec, providers = definition(external=True)
            providers[spec.input["candidates"]] = rl.ExternalInput()
            env = rj.Env(table, observation=encoding.FlatRelationEncoder(table, spec=spec), obs_inputs=providers,
                         obs_capacities=dict(CAPS, collections={"step": 64}), **options)
            given = (jnp.arange(N, dtype=jnp.int32) % 4, jnp.arange(N * 3, dtype=jnp.int32).reshape(N, 3, 1) % 2)
            return env, {"candidates": given}
        if case == "suite":
            encoders = [encoding.FlatRelationEncoder(t) for t in suite.tables]
            return rj.Env(suite, observation=encoders, obs_capacities=CAPS, **options), None
        if case == "numeric":  # numeric goals, dead ends and costs that depend on the state
            source = numeric_levels_task.gauges()
            return rj.Env(source, observation=encoding.FlatRelationEncoder(source), obs_actions=True, costs=True,
                          track_visited=16, obs_capacities=dict(CAPS, numeric=1 << 11), **options), None
        encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
        if case != "relations":
            options |= dict(obs_actions=True, track_visited=True, autoreset=case != "absorbing")
        return rj.Env(gripper, observation=encoder, obs_capacities=dict(CAPS, targets=1 << 11), **options), None

    return build


def policy(obs, key):
    """Actions of every kind (-1 and count: invalid) from the observation and the key, and extras of several shapes."""
    noise = jax.random.randint(key, obs.count.shape, 0, 50)
    action = (obs.states.sum(1).astype(jnp.int32) + noise) % (obs.count + 2) - 1
    extras = {"noise": noise, "seen": obs.states, "solved": obs.at_goal, "score": action / 4}
    batches = getattr(obs.encoding, "batches", () if obs.encoding is None else (obs.encoding,))
    if batches:
        extras["tuples"] = sum(jnp.broadcast_to(b.relation_counts.sum(), obs.count.shape) for b in batches)
    if obs.inputs is not None:
        extras["length"] = obs.inputs["trace"].count
    return action, extras


def last_state(obs):
    return {"count": obs.count, "states": (obs.states, obs.task_ids)}


def equal(got, want, where=""):
    """Pytrees of the same structure and bits."""
    a, b = jax.tree_util.tree_flatten_with_path(got)[0], jax.tree_util.tree_flatten_with_path(want)[0]
    assert [jax.tree_util.keystr(p) for p, _ in a] == [jax.tree_util.keystr(p) for p, _ in b], where
    for (path, x), (_, y) in zip(a, b, strict=True):
        x, y = np.asarray(x), np.asarray(y)
        assert (x.dtype, x.shape) == (y.dtype, y.shape), (where, jax.tree_util.keystr(path))
        assert x.tobytes() == y.tobytes(), (where, jax.tree_util.keystr(path))


def by_steps(env, key, state, steps, policy=None, *, final=False, next_task_ids=None, instance_thresholds=None,
             inputs=None, bootstrap=None):
    """The rollout as a loop of jitted steps, every observation handed to the policy, stacked afterwards."""
    step = jax.jit(lambda state, action, ids: env.step(key, state, action, next_task_ids=ids, inputs=inputs,
                                                       final=final, instance_thresholds=instance_thresholds))
    initial = obs = env.observation(state, inputs=inputs)
    rows = []
    for k in range(steps):
        action, extras = (None, None) if policy is None else policy(obs, jax.random.fold_in(jax.random.key(key), k))
        ids = next_task_ids if next_task_ids is None or next_task_ids.ndim == 1 else next_task_ids[k]
        state, obs, reward, terminated, truncated, info = step(state, action, ids)
        rows.append((action, extras, reward, terminated, truncated, info, obs))
    action, extras, reward, terminated, truncated, info, seen = jax.tree.map(lambda *x: jnp.stack(x), *rows)
    names = ("goal", "invalid", "schema", "binding", "final_states", "outcome", "final_task_ids", "final_steps",
             "final_return", "cost", "final_cost")
    sizes = None
    if env.observation_encoders is not None:
        first, later = (getattr(x.encoding, "batches", (x.encoding,)) for x in (initial, seen))
        sizes = tuple(jnp.concatenate((a.device_sizes[None], b.device_sizes)) for a, b in zip(first, later))
        sizes = sizes if len(sizes) > 1 else sizes[0]
    return state, rj.Rollout(
        action, reward, terminated, truncated, *(info.get(name) for name in names), seen.count, seen.states,
        seen.task_ids, seen.goal_pos, seen.goal_neg, seen.at_goal, seen.encoding, info.get("final_obs"),
        info["revisited"], None, None, seen.actions, seen.action_visited, initial, seen.inputs,
        info.get("final_inputs"), extras,
        None if bootstrap is None else bootstrap(obs), sizes)


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_a_rollout_is_the_loop_of_steps(make, case, final, dev):
    env, inputs = make(case, dev)
    state, _ = env.reset(SEED, N, inputs=inputs)
    run = jax.jit(lambda state: env.rollout(SEED, state, K, policy, inputs=inputs, final=final, bootstrap=last_state))
    ends, outcomes = 0, set()
    for t in range(3):
        want = by_steps(env, SEED, state, K, policy, inputs=inputs, final=final, bootstrap=last_state)
        with no_host_waits(dev == "cuda" and t > 0):
            got = run(state)
        equal(got, want, t)
        state, rollout = got
        ends += int((np.asarray(rollout.outcome) != 0).sum())
        outcomes |= set(np.asarray(rollout.outcome).ravel().tolist())
        assert rollout.action.shape == (K, N) and bool(rollout.invalid.any())
        if env.observation_encoders is not None:
            sizes = rollout.obs_sizes if isinstance(rollout.obs_sizes, tuple) else (rollout.obs_sizes,)
            assert all(x.shape[0] == K + 1 and not np.asarray(x)[:, 5].any() for x in sizes)
    assert ends > 0
    if case == "numeric":
        assert {rl.Outcome.GOAL, rl.Outcome.DEAD_END, rl.Outcome.STEP_LIMIT} <= outcomes, outcomes
    env.check_errors()


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("case", ["relations", "actions", "history", "suite"])
def test_rollouts_without_recorded_observations(make, case, dev):
    """The same steps, extras and sizes; the last observation, which nothing reads, has no sizes."""
    env, inputs = make(case, dev)
    state, _ = env.reset(SEED, N, inputs=inputs)
    options = dict(inputs=inputs, final=True, bootstrap=last_state)
    after, want = jax.jit(lambda s: env.rollout(SEED, s, K, policy, **options))(state)
    want = want._replace(obs=None, final_obs=None, obs_actions=None, action_visited=None, initial=want.initial._replace(
        encoding=None, actions=None, action_visited=None))
    equal(jax.jit(lambda s: env.rollout(SEED, s, K, policy, record_obs=False, **options))(state), (after, want))

    def sizes(**options):
        out = jax.jit(lambda s: env.rollout(SEED, s, K, inputs=inputs, **options)[1].obs_sizes)(state)
        return [np.asarray(x) for x in (out if isinstance(out, tuple) else (out,))]

    recorded, none = sizes(), sizes(record_obs=False)
    read = sizes(record_obs=False, bootstrap=last_state)
    acting = sizes(record_obs=False, policy=lambda obs, key: jnp.full_like(obs.count, -1))
    for x, zero, last, seen in zip(recorded, none, read, acting, strict=True):
        assert x.any((1, 2)).all() and not zero.any() and x.shape == zero.shape == last.shape == seen.shape
        assert not last[:-1].any() and np.array_equal(last[-1], x[-1])
        assert seen[:-1].any((1, 2)).all() and not seen[-1].any()


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("case", ["states", "records", "suite", "numeric"])
def test_the_random_policy_of_torch(gripper, suite, case, dev):
    """The same seed gives the rollouts of a BatchedEnv, one after the other."""
    torch, rt = pytest.importorskip("torch"), pytest.importorskip("mymyr.rl.torch")
    source = suite if case == "suite" else numeric_levels_task.gauges() if case == "numeric" else gripper
    options = dict(max_steps=4)
    if case == "numeric":
        options = dict(max_steps=4, costs=True, track_visited=16, step_reward=-0.1, dead_end_reward=-0.5)
    if case == "records":
        options = dict(goals=True, costs=True, track_visited=32, max_steps=[4, 2, 3], step_reward=-0.1,
                       sampler=rl.InstanceSampler(3, [1, 4, 2]))
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("torch has no visible CUDA device")
    env, other = rj.Env(source, device=dev, **options), rt.BatchedEnv(source, N, device=dev, seed=SEED, **options)
    state, _ = env.reset(SEED, N)
    run = jax.jit(lambda state: env.rollout(SEED, state, 7, final=True))
    for _ in range(3):
        state, got = run(state)
        want = other.rollout(7, final=True)
        assert got.action is None and want.action is None
        for name in ("reward", "terminated", "truncated", "goal", "invalid", "schema", "binding", "final_states",
                     "outcome", "final_task_ids", "final_steps", "final_return", "cost", "final_cost", "count",
                     "states", "task_ids", "goal_pos", "goal_neg", "at_goal", "revisited"):
            x, y = getattr(got, name), getattr(want, name)
            assert (x is None) == (y is None), name
            if x is not None:
                y = y.cpu().numpy()
                x = np.ascontiguousarray(np.asarray(x))
                x = x.view(np.int64) if y.dtype == np.int64 else x
                assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), name
    env.check_errors()
    other.check_errors()


@pytest.mark.parametrize("dev", devices())
def test_the_instances_of_every_step(make, dev):
    env, _ = make("states", dev)
    state, _ = env.reset(SEED, N)
    rng = np.random.default_rng(2)
    for ids in (rng.integers(0, 3, N, np.int32), rng.integers(0, 3, (K, N), np.int32)):
        equal(env.rollout(SEED, state, K, next_task_ids=ids), by_steps(env, SEED, state, K, next_task_ids=ids))
    weights = env.instance_thresholds([0.0, 0.0, 1.0])
    got = env.rollout(SEED, state, 2 * K, instance_thresholds=weights)
    equal(got, by_steps(env, SEED, state, 2 * K, instance_thresholds=weights))
    assert (np.asarray(got[1].task_ids[-1]) == 2).all()


@pytest.mark.parametrize("dev", devices())
def test_rollouts_under_vmap_and_their_statistics(make, dev):
    env, _ = make("records", dev)
    state, _ = env.reset(SEED, N)
    halves = jax.tree.map(lambda x: x.reshape((2, N // 2, *x.shape[1:])), state)

    def collect(key, state):
        state, rollout = env.rollout(key, state, K, policy)
        # (without the order in which a device launches the rows of several instances: here those of both groups)
        state = state._replace(counts=state.counts[:, :-2])
        return state, rollout, rj.EpisodeStats(env.num_instances).update(rollout)

    keys = jax.random.split(jax.random.key(1), 2)
    mapped = jax.jit(jax.vmap(collect))(keys, halves)
    for g in range(2):
        one = jax.jit(collect)(keys[g], jax.tree.map(lambda x, g=g: x[g], halves))
        equal(jax.tree.map(lambda x, g=g: x[g], mapped), one)
        ended = np.asarray(one[1].outcome) != 0
        assert int(np.asarray(one[2].totals().episodes).sum()) == int(ended.sum()) > 0


@pytest.mark.parametrize("steps", [1, K])
@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("case", ["records", "history"])
def test_observed_rows(make, case, steps, dev):
    """The observations of the policy, one row per action."""
    env, inputs = make(case, dev)
    state, _ = env.reset(SEED, N, inputs=inputs)
    _, rollout = env.rollout(SEED, state, steps, policy, inputs=inputs)
    every = rollout.observed()
    np.testing.assert_array_equal(every.states, rollout.extras["seen"].reshape(steps * N, -1))
    np.testing.assert_array_equal(every.at_goal, rollout.extras["solved"].reshape(-1))
    assert every.encoding is None and every.count.shape == (steps * N,)
    if inputs is not None:
        np.testing.assert_array_equal(every.inputs["trace"].count, rollout.extras["length"].reshape(-1))
    total = steps * N
    for rows in (np.array([0, total - 1, 3, N - 1, min(N, total - 1)]), np.array([-1, -total]), slice(1, None, 5),
                 np.zeros((0,), np.int32)):
        picked = jax.jit(rollout.observed, static_argnums=0)(rows) if isinstance(rows, slice) else jax.jit(
            rollout.observed)(rows)
        equal(picked, jax.tree.map(lambda x, rows=rows: x[rows], every))
    with pytest.raises(ValueError, match="rows must be integers"):
        rollout.observed(np.ones(3, np.bool_))


def test_a_seed_is_the_key_with_that_seed(make):
    env, _ = make("states", "cpu")
    state, _ = env.reset(SEED, N)
    want = env.rollout(jax.random.key(7), state, 2, policy)
    for key in (7, np.int64(7), jnp.int32(7), jax.random.PRNGKey(7)):
        equal(env.rollout(key, state, 2, policy), want)
    other = env.rollout(8, state, 2, policy)[1]
    assert not np.array_equal(other.extras["noise"], want[1].extras["noise"])


@pytest.mark.parametrize("dev", devices())
def test_no_environments(make, dev):
    env, _ = make("records", dev)
    state, _ = env.reset(SEED, 0)
    state, rollout = env.rollout(SEED, state, 3, policy, final=True, bootstrap=last_state)
    assert rollout.reward.shape == (3, 0) and rollout.extras["seen"].shape == (3, 0, 2 * env.row_words)
    assert rollout.observed().states.shape == (0, 2 * env.row_words) and state.steps.shape == (0,)


def test_refused_arguments(make, gripper):
    env, _ = make("states", "cpu")
    state, _ = env.reset(SEED, N)
    good = jnp.zeros(N, jnp.int32)
    for steps in (0, -1):
        with pytest.raises(ValueError, match="steps must be positive"):
            env.rollout(SEED, state, steps)
    with pytest.raises(ValueError, match=r"next_task_ids must have shape \[12\] or \[5, 12\]"):
        env.rollout(SEED, state, K, next_task_ids=np.zeros((K + 1, N), np.int32))
    with pytest.raises(ValueError, match="task id 3 of row 0"):
        env.rollout(SEED, state, K, next_task_ids=np.full(N, 3))
    with pytest.raises(ValueError, match="not both"):
        env.rollout(SEED, state, K, next_task_ids=good, instance_thresholds=env.instance_thresholds([1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="one key"):
        env.rollout(jax.random.split(jax.random.key(1), N), state, K, lambda obs, key: good)
    for bad, message in ((lambda obs, key: good[:-1], r"actions must have shape \[12\]"),
                         (lambda obs, key: None, "returns its actions"),
                         (lambda obs, key: (good, good), "returns its actions"),
                         (lambda obs, key: (good, {"x": good[:3]}), "extra 'x' must be an array of shape"),
                         (lambda obs, key: (good, {"x": 1.0}), "extra 'x' must be an array of shape")):
        with pytest.raises(ValueError, match=message):
            env.rollout(SEED, state, K, bad)
    with pytest.raises(TypeError, match="integer successor indices"):
        env.rollout(SEED, state, K, lambda obs, key: good.astype(jnp.float32))
    exact = rj.Env(gripper, device="cpu", observation=encoding.FlatRelationEncoder(gripper))
    state, _ = exact.reset(SEED, N)
    with pytest.raises(ValueError, match="need obs_capacities"):
        exact.rollout(SEED, state, K)
    assert exact.rollout(SEED, state, K, record_obs=False)[1].obs_sizes is None  # nothing is encoded
