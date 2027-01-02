"""The actions in the encodings, rl.evaluate and RandomWalks of probabilistic tasks with NumPy arrays."""

import pickle

import numpy as np
import pytest

from conftest import assert_same
from probabilistic_steps import NAMES, actions_of, load
from probabilistic_use import (check_evaluation, check_mixed, check_mixed_actions, check_rows, collate, labels_of,
                               mixed_suite, reached_states, run_of, same_evaluation, same_starts, walk_start)

mymyr = pytest.importorskip("mymyr")
from mymyr import encoding, rl  # noqa: E402

SEED, LIMIT, EPISODES = 3, 30, 8


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("graph", ["flat", "simple"])
def test_actions_of_states(name, graph):
    task = load(name)
    table = rl.TaskTable([task])
    make = encoding.FlatRelationEncoder if graph == "flat" else encoding.SimpleEncoder
    if graph == "simple" and name == "pump":
        pytest.skip("the device layout does not exist for Simple with numeric relations")
    encoder = make(table, include_actions=True)
    rows = reached_states(name)
    want = labels_of(task, table, rows)
    assert len(want[0])
    batch = encoder.encode(rows, actions=True)
    check_rows(batch.action_rows, want)
    assert_same(batch, encoder.encode(rows, actions=want))
    # States of the task, and witness pruning, which keeps some of them
    states = task.decode(rows)
    assert_same(encoder.encode(states, actions=True), batch)
    pruned = encoder.encode(rows, actions=True, witness_pruning=True).action_rows
    assert len(pruned.schema) <= len(want[0])


def test_capacities_of_actions():
    task = load("tires")
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table)
    rows = reached_states("tires")
    want = labels_of(task, table, rows)
    capacities = encoder.capacity_bounds(table, len(rows))
    batch = encoder.encode(rows, actions=True, capacities=capacities)
    assert not batch.sizes["capacity_overflow"]
    check_rows(batch.action_rows, want)
    assert_same(batch, encoder.encode(rows, actions=want, capacities=capacities))


def test_actions_over_a_suite():
    tables = [rl.TaskTable([load("tires")]), rl.TaskTable([load("courier").determinized()])]
    suite = rl.TaskSuite(tables)
    encoder = encoding.SuiteEncoder(suite)
    rows = np.array(rl.CpuEnvPool(suite, 2, sampler=None).reset(task_ids=np.arange(2)).states)
    batch = encoder.encode(rows, np.arange(2, dtype=np.int32), actions=True)
    first = batch.expansions[0]
    assert getattr(first, "succ", None) is None and first.succ_hash is None
    check_rows(first, labels_of(load("tires"), tables[0], rows[:1, : tables[0].words]))
    assert batch.expansions[1].succ is not None  # a deterministic domain's expansion, as before
    assert batch.batches[0].action_rows.schema.shape[0] == len(actions_of(load("tires"), load("tires").initial_state))


def test_what_chance_decides_is_refused():
    task = load("tires")
    encoder = encoding.FlatRelationEncoder(task)
    rows = reached_states("tires")
    with pytest.raises(ValueError, match="mymyr: encoding: drop_noops is not available for probabilistic"):
        encoder.encode(rows, actions=True, drop_noops=True)
    spec = encoding.EncodingSpec()
    predicate, actions, state = spec.each_domain_predicate(static=False), spec.actions, spec.state
    move = spec.entities("move", actions.of(spec.each_normalized_action_family()))
    added = actions.after.facts(predicate) - state.facts(predicate)
    spec.relation("[+]" + predicate.name, added, move[added] + added.objects)
    reading = encoding.FlatRelationEncoder(task, spec=spec)
    with pytest.raises(ValueError, match="mymyr: encoding: a definition reads the states that the actions lead to"):
        reading.encode(rows, actions=True)


@pytest.mark.parametrize("name", NAMES)
def test_evaluate(name):
    task = load(name)
    result = rl.evaluate(task, None, episodes=EPISODES, max_steps=LIMIT, seed=SEED)
    check_evaluation(result, task, SEED, LIMIT)
    result.validate()
    assert result.initial_cost[0] == 0
    # the outcomes of a pair depend neither on the environments nor on the parts
    same_evaluation(rl.evaluate(task, None, episodes=EPISODES, max_steps=LIMIT, seed=SEED, num_envs=3), result)
    parts = [rl.evaluate(task, None, episodes=EPISODES, max_steps=LIMIT, seed=SEED, part=(r, 3)) for r in range(3)]
    merged = rl.Evaluation.merge([pickle.loads(pickle.dumps(p)) for p in parts])
    same_evaluation(merged, result)
    merged.validate()
    shifted = rl.evaluate(task, None, episodes=EPISODES, max_steps=LIMIT, seed=SEED, first_env=100, num_envs=2)
    check_evaluation(shifted, task, SEED, LIMIT, first_env=100)


def test_evaluate_parts_of_other_env_ids():
    task = load("tires")
    of = [rl.evaluate(task, None, episodes=4, max_steps=10, seed=SEED, part=(r, 2), first_env=r) for r in range(2)]
    with pytest.raises(ValueError, match="first_env"):
        rl.Evaluation.merge(of)
    with pytest.raises(ValueError, match="mymyr: evaluate: first_env"):
        rl.evaluate(task, None, episodes=4, max_steps=10, first_env=2**32 - 2)


@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_evaluate_a_policy_of_the_actions(name):
    task = load(name)
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table)
    seen = []

    def policy(pool, obs):
        want = labels_of(task, table, obs.states)
        check_rows(obs.actions, want)
        assert obs.action_visited is None
        assert list(np.diff(want[2])) == list(obs.count)
        seen.append(len(want[0]))
        return np.zeros(len(obs.task_ids), np.int64)

    result = rl.evaluate(table, policy, episodes=4, max_steps=10, seed=SEED, observation=encoder, obs_actions=True,
                         track_visited=16)
    result.validate()
    assert seen
    with pytest.raises(ValueError, match="mymyr: encoding: drop_noops"):
        rl.evaluate(table, policy, max_steps=10, observation=encoder, obs_actions=True, obs_drop_noops=True)


def test_evaluate_a_suite():
    suite = rl.TaskSuite.group([load("tires"), load("courier")])
    result = rl.evaluate(suite, None, episodes=4, max_steps=LIMIT, seed=SEED)
    result.validate()
    for i in range(2):
        for e in range(4):
            actions, outcomes, _ = run_of(suite.tables[i].tasks[0], SEED, i * 4 + e, LIMIT)
            assert result.plan(i, e) == actions and result.drawn(i, e) == outcomes
    seen = []

    def policy(pool, obs):
        seen.append(obs.actions)
        return np.zeros(len(obs.task_ids), np.int64)

    rl.evaluate(suite, policy, episodes=2, max_steps=5, seed=SEED, observation=encoding.SuiteEncoder(suite),
                obs_actions=True).validate()
    assert all(getattr(a, "succ", None) is None and a.succ_hash is None for step in seen for a in step if a is not None)


def test_evaluate_a_mixed_suite():
    suite = mixed_suite()
    result = rl.evaluate(suite, None, episodes=4, max_steps=LIMIT, seed=SEED)
    check_mixed(result, suite)

    def policy(pool, obs):
        check_mixed_actions(obs.actions)
        return np.zeros(len(obs.task_ids), np.int64)

    rl.evaluate(suite, policy, episodes=2, max_steps=5, seed=SEED, observation=encoding.SuiteEncoder(suite),
                obs_actions=True).validate()


@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "capacities"])
def test_collate_actions(bounded):
    task = load("tires")
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table)
    rows = reached_states("tires")
    capacities = encoder.capacity_bounds(table, len(rows)) if bounded else None
    got = collate(encoder, rows, capacities)
    check_rows(got.actions, labels_of(task, table, rows))
    assert_same(got.graphs, encoder.encode(rows, actions=True, capacities=capacities))
    with pytest.raises(ValueError, match="mymyr: encoding: drop_noops"):
        collate(encoder, rows, capacities, drop_noops=True)
    with pytest.raises(ValueError, match="mymyr: FlatTransitionEncoder.encode: the task is probabilistic"):
        collate(encoding.FlatTransitionEncoder(table), rows, None)


def test_planners_are_refused_by_name():
    table = rl.TaskTable([load("tires")])
    rows = reached_states("tires")
    for call, made in (("TreeSearch", lambda: rl.TreeSearch(table)), ("IwLookahead", lambda: rl.IwLookahead(table)),
                       ("IwLookahead", lambda: rl.IwLookahead(mixed_suite()))):
        with pytest.raises(ValueError, match=rf"mymyr: {call}: the task is probabilistic .*determinized\(\)"):
            made()
    for kind in (encoding.FlatTransitionEncoder, encoding.FlatTransitionEffectsEncoder):
        with pytest.raises(ValueError, match=rf"mymyr: {kind.__name__}.encode: the task is probabilistic"):
            kind(table).encode(rows)


def test_evaluate_a_deterministic_task_draws_nothing():
    det = load("tires").determinized()
    result = rl.evaluate(det, None, episodes=2, max_steps=LIMIT, seed=SEED)
    assert result.drawn(0, 1) == [0] * len(result.plan(0, 1))


@pytest.mark.parametrize("name", ["tires", "arms", "courier"])
def test_walks(name):
    task = load(name)
    rows, prefix = 12, 5
    walks = rl.RandomWalks(task, rows, 8, 4, seed=SEED)
    got = walks(prefix=prefix, length=3, atoms=2)
    for r in range(rows):
        assert task.decode(got.states[r : r + 1])[0] == walk_start(task, SEED, r, prefix, 8)
    assert got.valid.any()
    again = rl.RandomWalks(task, rows, 8, 4, seed=SEED)
    same_starts(again(prefix=prefix, length=3, atoms=2), got)
    for first in (0, 5):
        part = rl.RandomWalks(task, 5, 8, 4, seed=SEED, first_row=first, total_rows=rows)
        same_starts(part(prefix=prefix, length=3, atoms=2), got, slice(first, first + 5))
    # the starts seed the environments' bank
    pool = rl.CpuEnvPool(walks.table, 4, goals=True, starts=rows, max_steps=8, seed=1)
    pool.set_starts(got)
    pool.reset()
    pool.step()
