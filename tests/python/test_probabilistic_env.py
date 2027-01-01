"""The environments of probabilistic tasks on the CPU: CpuEnvPool against the task (probabilistic_steps.py) and the
calls that take the tables. The torch, JAX and Gymnasium environments: test_probabilistic_env_{torch,jax,gym}.py."""

import numpy as np
import pytest

from probabilistic_steps import NAMES, SUCCESSOR, actions_of, bits64, drawn_outcome, load, successor

mymyr = pytest.importorskip("mymyr")
from mymyr import rl  # noqa: E402

N, LIMIT = 6, 7


def state_of(task, row):
    return task.decode(np.asarray(row)[None, :])[0]


@pytest.mark.parametrize("name", NAMES)
def test_steps_against_the_task(name):
    task = load(name)
    table = rl.TaskTable([task])
    assert table.probabilistic and table.num_schemas == task.num_schemas
    assert table.schema_names == task.schemas and len(table.schema_arities) == task.num_schemas
    pool = rl.CpuEnvPool(table, N, seed=11, max_steps=LIMIT, first_env=5, costs=True)
    batch = pool.reset()
    assert batch.drawn is None
    states = np.array(batch.states)
    seen = set()
    for _ in range(60):
        draws = pool.state_dict()["draws"].copy()
        batch = pool.step()
        for i in range(N):
            state = state_of(task, states[i])
            own = actions_of(task, state)
            if task.is_goal(state) or not own:
                assert batch.schema[i] == -1 and batch.drawn[i] == -1
                continue
            index = bits64(11, 5 + i, int(draws[i]), SUCCESSOR) * len(own) >> 64
            action = own[index]
            outcome = drawn_outcome(task, action.schema, 11, 5 + i, int(draws[i]))
            reached, chosen = successor(task, state, action, outcome)
            assert (batch.schema[i], batch.drawn[i]) == (action.schema, outcome)
            assert state_of(task, batch.final_states[i]) == reached
            assert batch.goal[i] == task.is_goal(reached)
            det = task.determinized()
            cost = rl.expand(det, [task.translate(state, det)], costs=True)
            labels = [(int(s), tuple(int(o) for o in b if o >= 0)) for s, b in zip(cost.schema, cost.binding)]
            assert batch.cost[i] == cost.cost[labels.index((chosen.schema, chosen.binding))]
            seen.add((action.schema, outcome))
        states = np.array(batch.states)
        assert list(batch.count) == [len(actions_of(task, state_of(task, row))) for row in states]
    assert any(outcome > 0 for _, outcome in seen)


def test_outcomes_come_with_their_probabilities():
    task = load("tires")
    table = rl.TaskTable([task])
    n = 20000
    pool = rl.CpuEnvPool(table, n, seed=2, autoreset=False)
    pool.reset()
    batch = pool.step(actions=np.zeros(n, np.int64))
    schema = int(batch.schema[0])
    assert (np.asarray(batch.schema) == schema).all()
    for outcome in task.outcomes(schema):
        p = float(outcome.probability)
        assert abs((np.asarray(batch.drawn) == outcome.index).mean() - p) < 5 * (p * (1 - p) / n) ** 0.5


def test_labels_and_snapshots():
    task = load("tires")
    table = rl.TaskTable([task])
    index = rl.CpuEnvPool(table, N, seed=4)
    label = rl.CpuEnvPool(table, N, seed=4, actions="label")
    index.reset(), label.reset()
    for _ in range(12):
        a = index.step()
        b = label.step(actions=(np.array(a.schema), np.array(a.binding)))
        for name in ("states", "drawn", "reward", "terminated", "schema"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    # a label of an outcome's schema is no action: no move
    batch = label.step(actions=(np.full(N, task.num_schemas, np.int32), np.array(a.binding)))
    assert np.asarray(batch.invalid).all() and (np.asarray(batch.drawn) == -1).all()
    # the draws come from the saved counters
    saved = index.state_dict()
    first = [np.array(index.step().drawn) for _ in range(5)]
    index.load_state_dict(saved)
    np.testing.assert_array_equal(first, [np.array(index.step().drawn) for _ in range(5)])


def test_step_path():
    task = load("tires")
    table = rl.TaskTable([task])
    walked = rl.CpuEnvPool(table, N, seed=4, actions="label")
    stepped = rl.CpuEnvPool(table, N, seed=4, actions="label")
    walked.reset(), stepped.reset()
    recorded = rl.CpuEnvPool(table, N, seed=4)
    recorded.reset()
    batches = [recorded.step() for _ in range(3)]
    schema = np.stack([np.array(b.schema) for b in batches], axis=1)
    binding = np.stack([np.array(b.binding) for b in batches], axis=1)
    path = walked.step_path(schema=schema, binding=binding, index=None, length=np.full(N, 3))
    for t in range(3):
        last = stepped.step(actions=(schema[:, t], binding[:, t]))
    np.testing.assert_array_equal(path.batch.states, last.states)
    np.testing.assert_array_equal(path.drawn, last.drawn)
    index = rl.CpuEnvPool(table, N, seed=4)
    index.reset()
    one = index.step_path(schema=None, binding=None, index=np.zeros((N, 1), np.int64), length=np.ones(N, np.int64))
    assert (np.asarray(one.drawn) >= 0).all()
    with pytest.raises(ValueError, match="mymyr: .*probabilistic.*determinized"):
        index.step_path(schema=None, binding=None, index=np.zeros((N, 2), np.int64), length=np.full(N, 2))


def test_a_suite_of_both_kinds():
    base = load("tires")
    det = load("courier").determinized()
    suite = rl.TaskSuite.group([base, det, load("relay")])
    assert suite.probabilistic
    assert suite.num_schemas == max(base.num_schemas, det.num_schemas, load("relay").num_schemas)
    pool = rl.CpuEnvPool(suite, 3, seed=1, sampler=None, max_steps=5)
    batch = pool.reset(task_ids=np.arange(3, dtype=np.int32))
    for _ in range(20):
        states, ids = np.array(batch.states), np.array(batch.task_ids)
        masks = rl.applicable_schemas(suite, states, ids)
        assert masks.shape == (3, suite.num_schemas)
        decoded = rl.decode(suite, states, ids)
        for i, state in enumerate(decoded):
            task = state.task
            own = {a.schema for a in task.applicable_actions(state)}
            assert set(np.flatnonzero(masks[i])) == own
        batch = pool.step()
        assert batch.drawn[1] in (-1, 0)


def test_what_takes_the_table_and_what_refuses():
    task = load("tires")
    table = rl.TaskTable([task])
    state = np.array(rl.CpuEnvPool(table, 1).reset().states)
    actions = task.applicable_actions(task.initial_state)
    schemas = {a.schema for a in actions}
    mask = rl.applicable_schemas(table, state)
    assert mask.shape == (1, task.num_schemas) and set(np.flatnonzero(mask[0])) == schemas
    binding = np.array([list(actions[0].binding)], np.int32)
    assert rl.is_applicable(table, state, actions[0].schema, binding)[0]
    assert not rl.is_applicable(table, state, task.num_schemas, binding)[0]
    assert not rl.applicable_objects(table, state, task.num_schemas, None, 0).any()
    assert rl.successor_bounds(table) == rl.successor_bounds(table) and rl.successor_bounds(table)[0] >= len(actions)
    assert rl.successor_bounds(table)[0] < rl.successor_bounds(rl.TaskTable([task.determinized()]))[0]

    calls = [
        lambda: rl.expand(table, state),
        lambda: rl.action_costs(table, state, np.zeros(1, np.int32), binding),
        lambda: rl.BatchSearch(table, "beam", searches=1, width=2),
        lambda: rl.evaluate(table, None, max_steps=3),
        lambda: rl.RandomWalks(table, 2, 1, 1),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=r"mymyr: .*probabilistic"):
            call()
    with pytest.raises(ValueError, match="canonical_order"):
        rl.CpuEnvPool(table, 2, canonical_order=False)


def test_tables_of_other_probabilities_are_other_domains():
    text = """(define (domain d) (:requirements :probabilistic-effects) (:predicates (p))
      (:action go :parameters () :effect (probabilistic {} (p))))"""
    problem = "(define (problem e) (:domain d) (:init) (:goal (p)))"
    tasks = [mymyr.Task(mymyr.Domain.from_string(text.format(p)).instantiate_string(problem)) for p in ("0.5", "0.25")]
    with pytest.raises(ValueError, match="probabilities differ"):
        rl.TaskTable(tasks)
    with pytest.raises(ValueError, match="probabilistic"):
        rl.TaskTable([tasks[0], tasks[0].determinized()])


def test_encoders_name_the_actions():
    from mymyr import encoding

    task = load("tires")
    table = rl.TaskTable([task])
    of_p, of_d = (encoding.FlatRelationEncoder(t) for t in (table, rl.TaskTable([task.determinized()])))
    assert set(of_d.relation_names) - set(of_p.relation_names)
    assert not any("@" in name for name in of_p.relation_names)
    rows = np.array(rl.CpuEnvPool(table, 2).reset().states)
    assert of_p.encode(rows) is not None
    with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
        rl.expand(table, rows)
    det = rl.TaskTable([task.determinized()])
    with pytest.raises(ValueError, match="another domain"):
        of_p.encode(rows, actions=rl.expand(det, rows))
