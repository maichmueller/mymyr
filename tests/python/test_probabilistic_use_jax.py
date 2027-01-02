"""The actions in the JAX environments' observations, rl.jax.evaluate and its walks for probabilistic tasks on the CPU,
against the determinization's actions and the NumPy results of test_probabilistic_use.py."""

import numpy as np
import pytest

from conftest import assert_same
from probabilistic_steps import load
from probabilistic_use import (check_evaluation, check_mixed, check_mixed_actions, check_rows, labels_of, mixed_suite,
                               same_evaluation, same_starts)

jax = pytest.importorskip("jax")
mymyr = pytest.importorskip("mymyr")
from mymyr import encoding, rl  # noqa: E402
from mymyr.encoding import jax as encoding_jax  # noqa: E402
from mymyr.rl import jax as rj  # noqa: E402

N, SEED, LIMIT = 6, 3, 30


@pytest.fixture(autouse=True)
def on_the_cpu():
    """The environments of these tasks run on the CPU, which device=None names only as JAX's default device."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def words(states):
    return np.asarray(states).copy().view(np.uint64)


@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_observations_with_actions(name):
    task = load(name)
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table)
    capacities = encoder.capacity_bounds(table, N)
    env = rj.Env(table, device=None, max_steps=LIMIT, observation=encoder, obs_capacities=capacities, obs_actions=True,
                 track_visited=16)
    state, observation = env.reset(SEED, np.zeros(N, np.int32))
    step = jax.jit(env.step)
    for _ in range(8):
        rows = words(state.states)
        want = labels_of(task, table, rows)
        check_rows(observation.actions, want)
        assert observation.action_visited is None
        assert_same(observation.encoding, encoder.encode(rows, actions=want, capacities=capacities))
        state, observation, *_ = step(SEED, state, np.zeros(N, np.int32))
    batch = encoding_jax.encode(encoder, state.states, state.task_ids, actions=True, capacities=capacities)
    check_rows(batch.action_rows, labels_of(task, table, words(state.states)))
    exact = encoding_jax.encode(encoder, state.states, state.task_ids, actions=True)
    check_rows(exact.action_rows, labels_of(task, table, words(state.states)))
    assert_same(exact, encoder.encode(words(state.states), actions=True))


def test_what_chance_decides_is_refused():
    table = rl.TaskTable([load("tires")])
    encoder = encoding.FlatRelationEncoder(table)
    with pytest.raises(ValueError, match="mymyr: encoding: drop_noops is not available for probabilistic"):
        rj.Env(table, device=None, observation=encoder, obs_actions=True, obs_drop_noops=True,
               obs_capacities=encoder.capacity_bounds(table, N)).reset(SEED, np.zeros(N, np.int32))


@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_evaluate(name):
    task = load(name)
    want = rl.evaluate(task, None, episodes=8, max_steps=LIMIT, seed=SEED)
    got = rj.evaluate(task, None, episodes=8, max_steps=LIMIT, seed=SEED, device=None, num_envs=3, chunk=4)
    same_evaluation(got, want)
    got.validate()
    check_evaluation(got, task, SEED, LIMIT)
    # one evaluator, called twice, and its parts
    evaluator = rj.Evaluator(task, None, episodes=8, max_steps=LIMIT, device=None, first_env=50)
    for seed in (SEED, SEED + 1):
        shifted = evaluator(None, seed=seed)
        check_evaluation(shifted, task, seed, LIMIT, first_env=50)
    parts = [rj.evaluate(task, None, episodes=8, max_steps=LIMIT, seed=SEED, device=None, part=(r, 3))
             for r in range(3)]
    same_evaluation(rl.Evaluation.merge(parts), want)


def test_planners_are_refused_by_name():
    table = rl.TaskTable([load("tires")])
    for call, made in (("TreeSearch", lambda: rj.TreeSearch(table, device=None)),
                       ("IwLookahead", lambda: rj.IwLookahead(table, device=None))):
        with pytest.raises(ValueError, match=f"mymyr: {call}: the task is probabilistic"):
            made()


def test_evaluate_a_mixed_suite():
    suite = mixed_suite()
    got = rj.evaluate(suite, None, episodes=4, max_steps=LIMIT, seed=SEED, device=None)
    same_evaluation(got, rl.evaluate(suite, None, episodes=4, max_steps=LIMIT, seed=SEED))
    check_mixed(got, suite)
    encoder = encoding.SuiteEncoder(suite)
    capacities = [e.capacity_bounds(t, 4) for e, t in zip(encoder.encoders, suite.tables)]
    env = rj.Env(suite, device=None, sampler=None, max_steps=LIMIT, observation=encoder, obs_capacities=capacities,
                 obs_actions=True)
    _, observation = env.reset(SEED, np.arange(4, dtype=np.int32) % 2)
    check_mixed_actions(observation.actions)


@pytest.mark.parametrize("name", ["tires", "arms", "courier"])
def test_walks(name):
    task = load(name)
    want = rl.RandomWalks(task, 12, 8, 4, seed=SEED)
    got = rj.RandomWalks(task, 8, 4, device=None)
    part = rj.RandomWalks(task, 8, 4, device=None)
    for call in range(2):
        walked = want(prefix=5, length=3, atoms=2)
        starts = got(SEED, 12, prefix=5, length=3, atoms=2, call=call)
        same_starts(starts, walked)
        same_starts(part(SEED, 5, prefix=5, length=3, atoms=2, call=call, first_row=4, total_rows=12), walked,
                    slice(4, 9))
