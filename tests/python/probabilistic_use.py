"""What the encodings of actions, rl.evaluate and the walks of probabilistic tasks are compared with: the actions from
the determinization and runs replayed with the task and the draws of probabilistic_steps.py."""

import numpy as np
import pytest

from probabilistic_steps import SUCCESSOR, actions_of, bits64, drawn_outcome, load, successor

mymyr = pytest.importorskip("mymyr")
from mymyr import rl  # noqa: E402


def reached_states(name, envs=6, steps=12, seed=2):
    """States of random runs of a task, as rows [N, row words] of uint64."""
    pool = rl.CpuEnvPool(rl.TaskTable([load(name)]), envs, seed=seed, max_steps=steps)
    rows = [np.array(pool.reset().states)]
    rows += [np.array(pool.step().states) for _ in range(steps)]
    return np.unique(np.concatenate(rows), axis=0)


def labels_of(task, table, rows):
    """The actions of the states ``rows`` as (schema, binding, offsets): the rows of the determinization's expansion
    that are actions, which are the first outcomes."""
    det = task.determinized()
    x = rl.expand(rl.TaskTable([det]), np.ascontiguousarray(rows))
    keep = np.asarray(x.schema) < len(task.schemas)
    parent = np.asarray(x.parent)[keep]
    schema = np.array(x.schema)[keep]
    binding = np.array(x.binding)[keep][:, : table.label_width]
    offsets = np.concatenate([[0], np.cumsum(np.bincount(parent, minlength=len(rows)))]).astype(np.int32)
    return np.ascontiguousarray(schema, np.int32), np.ascontiguousarray(binding, np.int32), offsets


def check_rows(rows, want):
    """An ActionRows (of any framework, on any device) holds the actions ``want`` and no successor."""
    assert rows.succ_hash is None and rows.noop is None and rows.index is None
    for got, expected in zip((rows.schema, rows.binding, rows.offsets), want):
        got = got.cpu().numpy() if hasattr(got, "cpu") else np.asarray(got)
        np.testing.assert_array_equal(got[: len(expected)], expected)


def run_of(task, seed, env, limit):
    """The run of the random policy with the draws of env ``env``: its actions, their outcomes and whether it ends in
    the goal."""
    state, actions, outcomes = task.initial_state, [], []
    for draw in range(limit):
        if task.is_goal(state):
            break
        own = actions_of(task, state)
        if not own:
            break
        action = own[bits64(seed, env, draw, SUCCESSOR) * len(own) >> 64]
        outcome = drawn_outcome(task, action.schema, seed, env, draw)
        state = successor(task, state, action, outcome)[0]
        actions.append(action)
        outcomes.append(outcome)
    return actions, outcomes, task.is_goal(state)


def mixed_suite():
    """A probabilistic domain and a deterministic one."""
    return rl.TaskSuite([rl.TaskTable([load("tires")]), rl.TaskTable([load("courier").determinized()])])


def check_mixed(result, suite):
    """An evaluation of the mixed suite with costs: both instances' initial costs, valid plans, and parts that merge."""
    result.validate()
    np.testing.assert_array_equal(result.initial_cost, [0, 0])
    assert not np.isnan(result.cost).any()
    assert result.drawn(1, 0) == [0] * len(result.plan(1, 0))
    parts = [rl.evaluate(suite, None, episodes=result.episodes, max_steps=30, seed=3, part=(r, 2)) for r in range(2)]
    merged = rl.Evaluation.merge(parts)
    merged.validate()
    np.testing.assert_array_equal(merged.initial_cost, result.initial_cost)


def check_mixed_actions(actions):
    """The actions of the mixed suite's observation: labels alone for the probabilistic domain, successor digests and
    no-op flags for the deterministic one (None for a domain without rows)."""
    chance, det = actions
    if chance is not None:
        assert chance.succ_hash is None and chance.noop is None
    if det is not None:
        assert det.succ_hash is not None and det.noop is not None


def collate(encoder, rows, capacities, **options):
    """EncodingCollate with actions of the state rows ``rows`` of instance 0."""
    from mymyr.datasets import EncodingCollate, StateRows

    items = StateRows(rows)
    return EncodingCollate(encoder, actions=True, capacities=capacities, **options)(items)


def check_evaluation(result, task, seed, limit, first_env=0, pairs=None):
    """Every pair of an evaluation of the random policy is the run with the env id first_env + pair."""
    for e in range(result.episodes) if pairs is None else pairs:
        actions, outcomes, solved = run_of(task, seed, first_env + e, limit)
        assert (result.outcome[0, e] == rl.Outcome.GOAL) == solved
        assert result.plan(0, e) == actions and result.drawn(0, e) == outcomes


def labels(actions):
    return [(a.schema, a.binding) for a in actions]


def same_evaluation(got, want):
    for name in ("outcome", "steps", "returns", "cost", "initial_cost"):
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name), err_msg=name)
    for e in range(want.episodes):
        # (the actions of another task object, as of an unpickled result, by their labels)
        assert labels(got.plan(0, e)) == labels(want.plan(0, e)) and got.drawn(0, e) == want.drawn(0, e)


def walk_start(task, seed, row, prefix, max_prefix):
    """The state after the first ``prefix`` moves of the walk of row ``row``, the first call of a walker."""
    state = task.initial_state
    for draw in range(max_prefix):
        own = actions_of(task, state)
        if draw >= prefix or not own:
            break
        action = own[bits64(seed, row, draw, SUCCESSOR) * len(own) >> 64]
        state = successor(task, state, action, drawn_outcome(task, action.schema, seed, row, draw))[0]
    return state


def same_starts(got, want, rows=slice(None)):
    for name in ("states", "task_ids", "goal_pos", "goal_neg", "length", "valid"):
        a, b = getattr(got, name), getattr(want, name)
        a = a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a)
        b = (b.cpu().numpy() if hasattr(b, "cpu") else np.asarray(b))[rows]
        if a.dtype != b.dtype and a.dtype.itemsize == 8:
            a, b = a.astype(np.uint64), b.astype(np.uint64)
        if a.ndim == 2 and a.shape[1] != b.shape[1]:  # JAX: 32-bit halves
            b = np.ascontiguousarray(b).view(np.uint32)
        np.testing.assert_array_equal(a, b, err_msg=name)
