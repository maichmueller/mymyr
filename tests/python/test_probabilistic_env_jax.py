"""The JAX environments of probabilistic tasks on the CPU: the draws of a CpuEnvPool, which test_probabilistic_env.py
compares with the task."""

import numpy as np
import pytest

from probabilistic_steps import CASE_RUNS, ENVS, load, options_of, trajectory
from probabilistic_steps import SEED as CASE_SEED

jax = pytest.importorskip("jax")
mymyr = pytest.importorskip("mymyr")
from mymyr import rl  # noqa: E402
from mymyr.rl import jax as rj  # noqa: E402

N, LIMIT, STEPS, SEED = 8, 6, 20, 3
FIELDS = ["drawn", "schema", "terminated", "truncated", "cost"]


@pytest.fixture(autouse=True)
def on_the_cpu():
    """The environments of these tasks run on the CPU, which device=None names only as JAX's default device."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def reference(table):
    pool = rl.CpuEnvPool(table, N, seed=SEED, max_steps=LIMIT, costs=True)
    pool.reset()
    return [pool.step() for _ in range(STEPS)]


def env_of(table, **options):
    env = rj.Env(table, device=None, max_steps=LIMIT, costs=True, **options)
    return env, env.reset(SEED, np.zeros(N, np.int32))[0]


def words(states):
    return np.asarray(states).copy().view(np.uint64)


def same(reward, terminated, truncated, info, batch, states):
    got = {**info, "terminated": terminated, "truncated": truncated}
    for name in FIELDS:
        np.testing.assert_array_equal(np.asarray(got[name]), np.asarray(getattr(batch, name)), err_msg=name)
    np.testing.assert_array_equal(np.asarray(reward), np.asarray(batch.reward))
    np.testing.assert_array_equal(words(states), np.asarray(batch.states))


def halves(rows):
    return np.ascontiguousarray(rows).view(np.uint32)


@pytest.mark.parametrize("name, case", CASE_RUNS)
def test_cases(name, case):
    goals, steps = trajectory(name, case)
    env = rj.Env(rl.TaskTable([load(name)]), device=None, **options_of(case))
    ids = np.zeros(ENVS, np.int32)
    if goals:
        state = env.reset(CASE_SEED, ids, goal_pos=halves(goals[0]), goal_neg=halves(goals[1]))[0]
    else:
        state = env.reset(CASE_SEED, ids)[0]
    for states, _, actions, batch, _ in steps:
        np.testing.assert_array_equal(words(state.states), states)
        if case == "given":
            actions = actions.astype(np.int32)
        state, _, reward, terminated, truncated, info = env.step(CASE_SEED, state, actions)
        # (final_states are the reached states, state.states those after the autoreset)
        same(reward, terminated, truncated, info, batch, state.states)
        np.testing.assert_array_equal(words(info["final_states"]), np.asarray(batch.final_states))
        np.testing.assert_array_equal(np.asarray(info["invalid"]), np.asarray(batch.invalid))


@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_steps_and_rollouts(name):
    table = rl.TaskTable([load(name)])
    batches = reference(table)
    env, state = env_of(table)
    assert env.probabilistic
    for batch in batches:
        state, _, reward, terminated, truncated, info = env.step(SEED, state)
        same(reward, terminated, truncated, info, batch, state.states)
    env, state = env_of(table)
    _, rollout = env.rollout(SEED, state, STEPS)
    for name in ["drawn", "schema", "terminated", "reward", "cost"]:
        want = np.stack([np.asarray(getattr(b, name)) for b in batches])
        np.testing.assert_array_equal(np.asarray(getattr(rollout, name)), want, err_msg=name)
    np.testing.assert_array_equal(words(rollout.states), np.stack([np.asarray(b.states) for b in batches]))


def test_under_jit_and_old_states():
    table = rl.TaskTable([load("tires")])
    batches = reference(table)
    env, state = env_of(table)
    step = jax.jit(lambda s: env.step(SEED, s))
    for batch in batches[:5]:
        again = step(state)
        state, _, reward, terminated, truncated, info = step(state)
        np.testing.assert_array_equal(np.asarray(info["drawn"]), np.asarray(again[5]["drawn"]))
        same(reward, terminated, truncated, info, batch, state.states)


def test_deterministic_tasks_report_none():
    env, state = env_of(rl.TaskTable([load("tires").determinized()]))
    assert not env.probabilistic and "drawn" not in env.step(SEED, state)[5]
    assert env.rollout(SEED, state, 3)[1].drawn is None


def test_step_path():
    table = rl.TaskTable([load("tires")])
    batches = reference(table)
    env, state = env_of(table, actions="label")
    schema = np.stack([np.array(b.schema) for b in batches[:3]], axis=1)
    binding = np.stack([np.array(b.binding) for b in batches[:3]], axis=1)
    after, path = env.step_path(state, schema, binding, None, np.full(N, 3, np.int32), key=SEED)
    # a path stops where its episode ends, and these batches go on with the next one
    going = ~np.any([np.asarray(b.terminated) | np.asarray(b.truncated) for b in batches[:2]], axis=0)
    assert going.any()
    np.testing.assert_array_equal(np.asarray(path.drawn)[going], np.asarray(batches[2].drawn)[going])
    np.testing.assert_array_equal(words(after.states)[going], np.asarray(batches[2].states)[going])
    env, state = env_of(table)
    one = env.step_path(state, None, None, np.zeros((N, 1), np.int32), np.ones(N, np.int32), key=SEED)[1]
    assert (np.asarray(one.drawn) >= 0).all()
    with pytest.raises(ValueError, match="key="):
        env.step_path(state, None, None, np.zeros((N, 1), np.int32), np.ones(N, np.int32))
    with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
        env.step_path(state, None, None, np.zeros((N, 2), np.int32), np.full(N, 2, np.int32), key=SEED)


def test_a_suite():
    suite = rl.TaskSuite.group([load("tires"), load("courier").determinized(), load("relay"), load("pump")])
    ids = np.arange(4, dtype=np.int32)
    pool = rl.CpuEnvPool(suite, 4, seed=SEED, sampler=None, max_steps=LIMIT, costs=True)
    pool.reset(task_ids=ids)
    env = rj.Env(suite, device=None, sampler=None, max_steps=LIMIT, costs=True)
    state = env.reset(SEED, ids)[0]
    for _ in range(STEPS):
        state, _, reward, terminated, truncated, info = env.step(SEED, state)
        same(reward, terminated, truncated, info, pool.step(), state.states)


def test_action_observations_are_refused():
    from mymyr import encoding
    from mymyr.encoding import jax as encoding_jax

    table = rl.TaskTable([load("tires")])
    encoder = encoding.FlatRelationEncoder(table)
    with pytest.raises(ValueError, match="mymyr: obs_actions=True is not available for probabilistic tasks"):
        rj.Env(table, device=None, observation=encoder, obs_actions=True)
    env = rj.Env(table, device=None, observation=encoder, obs_capacities=encoder.capacity_bounds(table, N))
    state = env.reset(SEED, np.zeros(N, np.int32))[0]
    for _ in range(STEPS):
        state, obs, *_ = env.step(SEED, state)
        assert not int(obs.encoding.sizes["capacity_overflow"])
    with pytest.raises(ValueError, match=r"mymyr: encode\(actions=True\) is not available for probabilistic tasks"):
        encoding_jax.encode(encoder, state.states, state.task_ids, actions=True)


def test_the_gpu_masks_refuse():
    if not any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("no CUDA device")
    table = rl.TaskTable([load("tires")])
    suite = rl.TaskSuite.group([load("tires"), load("relay")])
    for masked, ids in ((table, None), (suite, np.zeros(2, np.int32))):
        rows = jax.device_put(halves(np.array(rl.CpuEnvPool(table, 2).reset().states)), jax.devices("gpu")[0])
        binding = np.zeros((2, 1), np.int32)
        for call in (lambda: rj.applicable_schemas(masked, rows, ids),
                     lambda: rj.applicable_objects(masked, rows, 0, None, 0, ids),
                     lambda: rj.is_applicable(masked, rows, 0, binding, ids)):
            with pytest.raises(ValueError, match=r"mymyr: .*probabilistic"):
                call()
    host = jax.device_put(halves(np.array(rl.CpuEnvPool(table, 2).reset().states)), jax.devices("cpu")[0])
    assert rj.applicable_schemas(table, host)[0].shape == (2, table.num_schemas)
    with pytest.raises(ValueError, match=r"mymyr: .*probabilistic"):  # a Task as the table
        rj.applicable_schemas(load("tires"), jax.device_put(np.asarray(host), jax.devices("gpu")[0]))
    assert rj.applicable_schemas(load("tires").determinized(), rows)[0].shape[0] == 2
    det = rl.TaskTable([load("tires").determinized()])
    rows = jax.device_put(halves(np.array(rl.CpuEnvPool(det, 2).reset().states)), jax.devices("gpu")[0])
    assert rj.applicable_schemas(det, rows)[0].shape == (2, det.num_schemas)


def test_refusals():
    table = rl.TaskTable([load("tires")])
    with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
        rj.expand(table, env_of(table)[1].states, 4, capacity=64)
    with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
        rj.RandomWalks(table, 1, 1)
    with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
        rj.evaluate(table, None, max_steps=3)
    with pytest.raises(ValueError, match="canonical_order"):
        rj.Env(table, device=None, canonical_order=False)
    pytest.importorskip("mctx")
    env = rj.Env(table, device=None, autoreset=False)
    state = env.reset(SEED, np.zeros(2, np.int32))[0]
    with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
        rj.mctx_root(env, state, lambda params, obs: obs.count, num_actions=3)
