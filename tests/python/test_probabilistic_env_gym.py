"""The Gymnasium environments of probabilistic tasks: their seeding and records. Their steps are the CpuEnvPool's,
which test_probabilistic_env.py compares with the task."""

import numpy as np
import pytest

from probabilistic_steps import load

gym = pytest.importorskip("gymnasium")
mymyr = pytest.importorskip("mymyr")
from mymyr.rl import gym as mg  # noqa: E402

N, LIMIT, SEED = 4, 6, 3


def drawn(env, steps=30):
    out = []
    for _ in range(steps):
        _, _, terminated, truncated, info = env.step(0)
        out.append(info["drawn"])
        if terminated or truncated:
            assert env.reset()[1]["drawn"] == -1
    return out


def test_a_single_environment():
    task = load("tires")
    env = mg.Env(task, max_steps=LIMIT)
    assert env.reset(seed=SEED)[1]["drawn"] == -1
    first = drawn(env)
    assert {0, 1} <= set(first)
    env.reset(seed=SEED)
    assert drawn(env) == first
    env.reset(seed=SEED + 1)
    assert drawn(env) != first
    saved = env.state_dict()
    rest = drawn(env, 10)
    env.load_state_dict(saved)
    assert drawn(env, 10) == rest
    assert "drawn" not in mg.Env(task.determinized()).reset(seed=SEED)[1]


def test_vector_environments_are_the_single_ones():
    task = load("tires")
    mode = gym.vector.AutoresetMode.SAME_STEP
    env = mg.VectorEnv(task, N, max_steps=LIMIT, autoreset_mode=mode, first_env=2)
    single = [mg.Env(task, max_steps=LIMIT, env_id=2 + e) for e in range(N)]
    assert (env.reset(seed=SEED)[1]["drawn"] == -1).all()
    for s in single:
        s.reset(seed=SEED)
    for _ in range(20):
        info = env.step(np.zeros(N, np.int64))[4]
        for e, s in enumerate(single):
            _, _, terminated, truncated, own = s.step(0)
            assert info["drawn"][e] == own["drawn"]
            if terminated or truncated:
                s.reset()


@pytest.mark.parametrize("seed", [0, SEED, 2**32 + 1, 2**33 + 2])
def test_the_draws_are_those_of_the_pool(seed):
    from mymyr import rl

    table = rl.TaskTable([load("tires")])
    pool = rl.CpuEnvPool(table, N, seed=seed, max_steps=LIMIT, first_env=2)
    pool.reset()
    env = mg.VectorEnv(load("tires"), N, max_steps=LIMIT, first_env=2,
                       autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    env.reset(seed=seed)
    for _ in range(20):
        info = env.step(np.zeros(N, np.int64))[4]
        batch = pool.step(actions=np.zeros(N, np.int64))
        np.testing.assert_array_equal(info["drawn"], batch.drawn)


def test_a_loaded_state_draws_with_its_seeds():
    task = load("tires")
    env = mg.Env(task, max_steps=LIMIT, env_id=1)
    env.reset(seed=SEED)
    drawn(env, 3)
    saved = env.state_dict()
    rest = drawn(env)
    other = mg.Env(task, max_steps=LIMIT, env_id=1)
    other.load_state_dict(saved)
    assert drawn(other) == rest
    vector = mg.VectorEnv(task, N, max_steps=LIMIT)
    vector.reset(seed=SEED)
    for _ in range(3):
        vector.step(np.zeros(N, np.int64))
    saved = vector.state_dict()

    def rollout(of):
        return np.stack([of.step(np.zeros(N, np.int64))[4]["drawn"] for _ in range(12)])

    rest = rollout(vector)
    other = mg.VectorEnv(task, N, max_steps=LIMIT)
    other.load_state_dict(saved)
    np.testing.assert_array_equal(rollout(other), rest)


def test_env_ids_past_32_bits():
    task = load("tires")
    for env in (mg.Env(task.determinized(), env_id=2**40), mg.VectorEnv(task.determinized(), 2, first_env=2**32 - 1)):
        env.reset(seed=SEED)
        env.step(env.action_space.sample() * 0)
    mg.Env(task, env_id=2**32 - 1)
    mg.VectorEnv(task, 2, first_env=2**32 - 2)
    with pytest.raises(ValueError, match="mymyr: env_id must be at most"):
        mg.Env(task, env_id=2**32)
    with pytest.raises(ValueError, match="mymyr: first_env must be at most"):
        mg.VectorEnv(task, 2, first_env=2**32 - 1)


def test_the_environment_checker():
    from gymnasium.utils.env_checker import check_env

    check_env(mg.Env(load("tires"), observation="bits", max_steps=LIMIT), skip_render_check=True)
