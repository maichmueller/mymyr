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


def test_the_environment_checker():
    from gymnasium.utils.env_checker import check_env

    check_env(mg.Env(load("tires"), observation="bits", max_steps=LIMIT), skip_render_check=True)
