"""The actions in the torch environments' observations, rl.torch.evaluate and its walks for probabilistic tasks on the
CPU, against the determinization's actions and the NumPy results of test_probabilistic_use.py."""

import numpy as np
import pytest

from conftest import assert_same
from probabilistic_steps import load
from probabilistic_use import (check_evaluation, check_mixed, check_mixed_actions, check_rows, labels_of, mixed_suite,
                               same_evaluation, same_starts)

torch = pytest.importorskip("torch")
mymyr = pytest.importorskip("mymyr")
from mymyr import encoding, rl  # noqa: E402
from mymyr.rl import torch as rt  # noqa: E402

N, SEED, LIMIT = 6, 3, 30


def words(states):
    return np.ascontiguousarray(states.cpu().numpy()).astype(np.uint64)


@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_observations_with_actions(name, bounded):
    task = load(name)
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table)
    capacities = encoder.capacity_bounds(table, N) if bounded else None
    env = rt.BatchedEnv(table, N, device="cpu", seed=SEED, max_steps=LIMIT, observation=encoder,
                        obs_capacities=capacities, obs_actions=True, track_visited=16)
    env.reset()
    for _ in range(12):
        observation = env.observation()
        rows = words(env.states)
        want = labels_of(task, table, rows)
        check_rows(observation.actions, want)
        assert observation.action_visited is None
        assert_same(observation.encoding, encoder.encode(rows, actions=want, capacities=capacities))
        env.step(torch.zeros(N, dtype=torch.int64))
    batch = encoder.encode(env.states, env.task_ids, actions=True, capacities=capacities)
    check_rows(batch.action_rows, labels_of(task, table, words(env.states)))


def test_observations_over_a_suite():
    suite = rl.TaskSuite.group([load("tires"), load("relay")])
    env = rt.BatchedEnv(suite, N, device="cpu", seed=SEED, max_steps=LIMIT, observation=encoding.SuiteEncoder(suite),
                        obs_actions=True)
    env.reset()
    env.step(env.random_actions())
    for rows in env.observation().actions:
        assert rows.succ_hash is None and rows.noop is None and rows.offsets.shape[0] >= 1


def test_what_chance_decides_is_refused():
    table = rl.TaskTable([load("tires")])
    encoder = encoding.FlatRelationEncoder(table)
    with pytest.raises(ValueError, match="mymyr: encoding: drop_noops is not available for probabilistic"):
        rt.BatchedEnv(table, N, device="cpu", observation=encoder, obs_actions=True, obs_drop_noops=True)
    env = rt.BatchedEnv(table, N, device="cpu")
    env.reset()
    with pytest.raises(ValueError, match="mymyr: encode_transitions: the task is probabilistic"):
        env.encode_transitions(encoding.FlatTransitionEncoder(table))
    for call, made in (("TreeSearch", lambda: rt.TreeSearch(table, device="cpu")),
                       ("IwLookahead", lambda: rt.IwLookahead(table, device="cpu"))):
        with pytest.raises(ValueError, match=f"mymyr: {call}: the task is probabilistic"):
            made()


def test_evaluate_a_mixed_suite():
    suite = mixed_suite()
    got = rt.evaluate(suite, None, episodes=4, max_steps=LIMIT, seed=SEED, device="cpu")
    same_evaluation(got, rl.evaluate(suite, None, episodes=4, max_steps=LIMIT, seed=SEED))
    check_mixed(got, suite)

    def policy(env, obs):
        check_mixed_actions(obs.actions)
        return torch.zeros(len(obs.count), dtype=torch.int64)

    rt.evaluate(suite, policy, episodes=2, max_steps=5, seed=SEED, device="cpu",
                observation=encoding.SuiteEncoder(suite), obs_actions=True).validate()


@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_evaluate(name):
    task = load(name)
    want = rl.evaluate(task, None, episodes=8, max_steps=LIMIT, seed=SEED)
    got = rt.evaluate(task, None, episodes=8, max_steps=LIMIT, seed=SEED, device="cpu", num_envs=3, chunk=4)
    same_evaluation(got, want)
    got.validate()
    check_evaluation(got, task, SEED, LIMIT)
    parts = [rt.evaluate(task, None, episodes=8, max_steps=LIMIT, seed=SEED, device="cpu", part=(r, 3))
             for r in range(3)]
    same_evaluation(rl.Evaluation.merge(parts), want)
    # a policy of the observations' actions, the first of every state
    encoder = encoding.FlatRelationEncoder(rl.TaskTable([task]))
    first = rt.evaluate(encoder.table, lambda env, obs: torch.zeros(len(obs.count), dtype=torch.int64), episodes=4,
                        max_steps=10, seed=SEED, device="cpu", observation=encoder, obs_actions=True)
    same_evaluation(first, rl.evaluate(encoder.table, lambda pool, obs: np.zeros(len(obs.count), np.int64),
                                       episodes=4, max_steps=10, seed=SEED))


@pytest.mark.parametrize("name", ["tires", "arms", "courier"])
def test_walks(name):
    task = load(name)
    want = rl.RandomWalks(task, 12, 8, 4, seed=SEED)
    got = rt.RandomWalks(task, 12, 8, 4, seed=SEED, device="cpu")
    part = rt.RandomWalks(task, 5, 8, 4, seed=SEED, device="cpu", first_row=4, total_rows=12)
    for _ in range(2):
        walked = want(prefix=5, length=3, atoms=2)
        same_starts(got(prefix=5, length=3, atoms=2), walked)
        same_starts(part(prefix=5, length=3, atoms=2), walked, slice(4, 9))
