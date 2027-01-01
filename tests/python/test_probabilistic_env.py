"""The environments of probabilistic tasks on the CPU: CpuEnvPool against the task (probabilistic_steps.py) and the
calls that take the tables. The torch, JAX and Gymnasium environments: test_probabilistic_env_{torch,jax,gym}.py."""

import math
from fractions import Fraction

import numpy as np
import pytest

from probabilistic_steps import (CASE_RUNS, ENVS, LIMIT as CASE_LIMIT, NAMES, OUTCOME, SEED, STEPS, SUCCESSOR, actions_of,
                                 bits64, drawn_outcome, load, successor, trajectory)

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


def pruned_actions(task, state):
    """The actions that witness pruning keeps, from the expansion of the determinization."""
    det = task.determinized()
    x = rl.expand(det, [task.translate(state, det)], witness_pruning=True)
    keep = {(int(s), tuple(int(o) for o in b if o >= 0)) for s, b in zip(x.schema, x.binding) if s < task.num_schemas}
    return [a for a in actions_of(task, state) if (a.schema, a.binding) in keep]


@pytest.mark.parametrize("name, case", CASE_RUNS)
def test_cases_against_the_task(name, case):
    task = load(name)
    goals, steps = trajectory(name, case)
    moved = refused = pruned = 0
    for states, draws, actions, batch, under in steps:
        for i in range(ENVS):
            state = state_of(task, states[i])
            own = actions_of(task, state)
            if case == "witness":
                kept = pruned_actions(task, state)
                pruned += len(own) - len(kept)
                own = kept

            def reached_goal(row, of):
                if under is None:
                    return task.is_goal(of)
                return bool(np.all(row[: under.shape[1]] & under[i] == under[i]))

            if reached_goal(states[i], state) or not own:
                assert batch.schema[i] == -1 and batch.drawn[i] == -1
                continue
            action = None
            if case == "given":
                action = own[actions[i]] if 0 <= actions[i] < len(own) else None
            elif case == "label":
                label = (int(actions[0][i]), tuple(int(o) for o in actions[1][i] if o >= 0))
                action = next((a for a in own if (a.schema, a.binding) == label), None)
            else:
                action = own[bits64(SEED, i, int(draws[i]), SUCCESSOR) * len(own) >> 64]
            if action is None:
                assert batch.invalid[i] and batch.schema[i] == -1 and batch.drawn[i] == -1
                np.testing.assert_array_equal(batch.final_states[i], states[i])
                refused += 1
                continue
            outcome = drawn_outcome(task, action.schema, SEED, i, int(draws[i]))
            reached, _ = successor(task, state, action, outcome)
            assert (batch.schema[i], batch.drawn[i], batch.invalid[i]) == (action.schema, outcome, False)
            assert state_of(task, batch.final_states[i]) == reached
            assert batch.goal[i] == reached_goal(np.asarray(batch.final_states[i]), reached)
            moved += 1
    assert moved > STEPS
    if case in ("given", "label"):
        assert refused
    if case == "witness" and name == "pump":
        assert pruned
    if case == "goals":
        assert any(np.asarray(batch.terminated).any() for _, _, _, batch, _ in steps)
        np.testing.assert_array_equal(steps[0][4], goals[0])


@pytest.mark.parametrize("seed", range(6))
def test_the_draw_at_a_threshold(seed):
    """Probabilities that put the threshold just below, at and just above the 64 bits of the first draw."""
    x = bits64(seed, 0, 0, OUTCOME)
    for numerator in (x // 2 - 1, x // 2, x // 2 + 1):  # the thresholds 2 numerator: around x, one below x among them
        p = Fraction(numerator, 2**63)
        text = f"""(define (domain d) (:requirements :probabilistic-effects) (:predicates (p) (q))
          (:action go :parameters () :effect (probabilistic {p.numerator}/{p.denominator} (q))))"""
        problem = "(define (problem e) (:domain d) (:init) (:goal (p)))"
        task = mymyr.Task(mymyr.Domain.from_string(text).instantiate_string(problem))
        pool = rl.CpuEnvPool(rl.TaskTable([task]), 1, seed=seed)
        pool.reset()
        assert pool.step(actions=np.zeros(1, np.int64)).drawn[0] == (0 if math.floor(p * 2**64) > x else 1)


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
    tasks = [load("tires"), load("courier").determinized(), load("relay"), load("pump")]
    suite = rl.TaskSuite.group(tasks)
    assert suite.probabilistic
    assert suite.num_schemas == max(t.num_schemas for t in tasks)
    n = len(tasks)
    pool = rl.CpuEnvPool(suite, n, seed=SEED, sampler=None, max_steps=CASE_LIMIT, costs=True)
    batch = pool.reset(task_ids=np.arange(n, dtype=np.int32))
    # every row steps as the only environment of a table of its instance with the same env id
    singles = [rl.CpuEnvPool(rl.TaskTable([t]), 1, seed=SEED, first_env=i, max_steps=CASE_LIMIT, costs=True)
               for i, t in enumerate(tasks)]
    for single in singles:
        single.reset()
    drawn = set()
    for _ in range(STEPS):
        masks = rl.applicable_schemas(suite, np.array(batch.states), np.array(batch.task_ids))
        assert masks.shape == (n, suite.num_schemas)
        for i, state in enumerate(rl.decode(suite, np.array(batch.states), np.array(batch.task_ids))):
            own = {a.schema for a in state.task.applicable_actions(state)}
            assert set(np.flatnonzero(masks[i])) == own
        batch = pool.step()
        decoded = rl.decode(suite, np.array(batch.states), np.array(batch.task_ids))
        for i, single in enumerate(singles):
            alone = single.step()
            for name in ("schema", "drawn", "reward", "cost", "terminated", "truncated", "count"):
                if name == "drawn" and alone.drawn is None:
                    assert batch.drawn[i] == (-1 if batch.schema[i] < 0 else 0)
                    continue
                assert getattr(batch, name)[i] == getattr(alone, name)[0], (name, i)
            assert decoded[i] == rl.decode(single.table, np.array(alone.states), np.array(alone.task_ids))[0]
            drawn.add((i, int(batch.drawn[i])))
    assert {(0, 0), (0, 1), (2, 1), (3, 1)} <= drawn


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


@pytest.mark.parametrize("actions", [True, False], ids=["action-relations", "states"])
@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_capacity_bounds(name, actions):
    from mymyr import encoding

    task = load(name)
    own = rl.TaskTable([task, task])
    for table in (own, rl.TaskSuite([own])):
        encoder = encoding.FlatRelationEncoder(own, include_actions=actions)
        bounds = encoder.capacity_bounds(table, ENVS)
        pool = rl.CpuEnvPool(table, ENVS, seed=1, max_steps=20)
        batch = pool.reset()
        for _ in range(30):
            encoded = encoder.encode(np.array(batch.states), np.array(batch.task_ids), capacities=bounds)
            assert not encoded.sizes["overflow"] and not encoded.sizes["capacity_overflow"]
            batch = pool.step()


def test_capacity_bounds_of_a_suite_of_domains():
    from mymyr import encoding

    suite = rl.TaskSuite.group([load("tires"), load("relay"), load("pump")])
    encoder = encoding.SuiteEncoder(suite)
    n = 3
    pool = rl.CpuEnvPool(suite, n, seed=1, sampler=None, max_steps=20)
    batch = pool.reset(task_ids=np.arange(n, dtype=np.int32))
    bounds = [e.capacity_bounds(t, n) for e, t in zip(encoder.encoders, suite.tables)]
    for _ in range(30):
        for e, (encoder_of, capacities) in enumerate(zip(encoder.encoders, bounds)):
            rows = np.array(batch.states)[[e], : suite.tables[e].words + suite.tables[e].numeric_words]
            encoded = encoder_of.encode(rows, capacities=capacities)
            assert not encoded.sizes["overflow"] and not encoded.sizes["capacity_overflow"]
        batch = pool.step()


def test_observations_hold_no_actions():
    from mymyr import encoding

    table = rl.TaskTable([load("tires")])
    encoder = encoding.FlatRelationEncoder(table)
    rows = np.array(rl.CpuEnvPool(table, 2).reset().states)
    for of in (encoder, encoding.FlatRelationEncoder(load("tires"))):
        with pytest.raises(ValueError, match=r"mymyr: encode\(actions=True\) is not available for probabilistic"):
            of.encode(rows, actions=True)
    assert encoding.FlatRelationEncoder(load("tires").determinized()).encode(rows, actions=True) is not None
    suite = rl.TaskSuite.group([load("tires"), load("relay")])
    of_suite = encoding.SuiteEncoder(suite)
    with pytest.raises(ValueError, match=r"mymyr: encode\(actions=True\) is not available for probabilistic tasks"):
        of_suite.encode(rows, np.zeros(2, np.int32), actions=True)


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
