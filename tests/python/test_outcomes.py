"""rl.outcomes, rl.outcome_mean and datasets.action_values in NumPy. Rows, probabilities and values are compared with an
evaluation of the PDDL that shares nothing with mymyr (probabilistic_reference.py)."""

import numpy as np
import pytest

from outcome_cases import DATA, NAMES, batch, blocks, det, expected, mymyr, rl, space, state_rows, values_of
from probabilistic_reference import Reference

from mymyr import datasets


def atoms(state):
    return frozenset(tuple(str(a)[1:-1].split()) for a in state.atoms())


def action_labels(task, state):
    """(name, objects) of the actions of a determinized task that are actions of the probabilistic one."""
    action = task.determinization.action
    return [(a.name, tuple(a.objects)) for a in task.applicable_actions(state) if action[a.schema] == a.schema]


@pytest.mark.parametrize("name", NAMES)
def test_rows_of_an_expansion_against_the_reference(name):
    task, reference = det(name), Reference(DATA / f"{name}.pddl", DATA / f"{name}-p1.pddl")
    states = [space(name).state(i) for i in range(min(space(name).num_states, 150))]
    x = rl.expand(task, states)
    o = rl.outcomes(task, x)
    value = values_of(np.asarray(x.succ))
    q = rl.outcome_mean(value, o)
    assert q.dtype == np.float32 and o.probability.dtype == np.float64
    successors = [atoms(s) for s in task.decode(np.asarray(x.succ))]
    offsets = np.asarray(x.offsets)
    for i, state in enumerate(states):
        rows = np.arange(offsets[i], offsets[i + 1])
        labels = action_labels(task, state)
        # the actions' rows are the first of the state
        assert o.is_action[rows].tolist() == [True] * len(labels) + [False] * (len(rows) - len(labels))
        for row, label in zip(rows, labels):
            mine = rows[o.action_row[rows] == row]
            found, mean = {}, 0.0
            for r in mine:
                found[successors[r]] = found.get(successors[r], 0.0) + o.probability[r]
                mean += o.probability[r] * float(value[r])
            theirs = {}
            for (after, _), p in reference.successors(atoms(state), *label).items():
                theirs[after] = theirs.get(after, 0) + p
            assert found.keys() == theirs.keys()
            assert all(found[k] == pytest.approx(float(theirs[k]), abs=1e-15) for k in found)
            assert q[row] == pytest.approx(mean, abs=1e-6)
    assert (q[~o.is_action] == -np.inf).all()


def distributions(task, x, o, offsets, i):
    """One {(successor, probability) ...} per action of the i-th state of an expansion, with the action's name."""
    successors = task.decode(np.asarray(x.succ))
    schema = np.asarray(x.schema)
    out = []
    for row in range(offsets[i], offsets[i + 1]):
        if not o.is_action[row]:
            continue
        found = {}
        for r in np.flatnonzero(o.action_row == row):
            key = atoms(successors[r])
            found[key] = found.get(key, 0.0) + float(o.probability[r])
        out.append((int(schema[row]), frozenset((k, round(v, 12)) for k, v in found.items())))
    return out


@pytest.mark.parametrize("name", NAMES)
def test_witness_pruning_keeps_or_drops_an_action_with_all_its_outcomes(name):
    task = det(name)
    rows = state_rows(task, 200)
    full, pruned = rl.expand(task, rows), rl.expand(task, rows, witness_pruning=True)
    o, p = rl.outcomes(task, full), rl.outcomes(task, pruned)
    assert not np.isnan(p.probability).any()
    assert (p.action_row >= 0).all()
    mass = np.bincount(p.action_row, p.probability, minlength=len(p.action_row))
    np.testing.assert_allclose(mass[p.is_action], 1)
    for i in range(len(rows)):
        # pruning drops repetitions only: the same actions with the same chances remain
        before = distributions(task, full, o, np.asarray(full.offsets), i)
        after = distributions(task, pruned, p, np.asarray(pruned.offsets), i)
        assert set(after) == set(before) and len(after) <= len(before)


# discount 1 takes the reference long to converge on arms
@pytest.mark.parametrize("name, discount", [(n, d) for n in NAMES for d in (0.95, 1.0) if (n, d) != ("arms", 1.0)])
def test_action_values_against_the_reference(name, discount):
    task, found = det(name), space(name)
    reference = Reference(DATA / f"{name}.pddl", DATA / f"{name}-p1.pddl")
    value, q = reference.optimal_values(discount)
    v = datasets.action_values(found, discount=discount)
    assert v.state.shape == (found.num_states,) and v.action.shape == (found.num_transitions,)
    assert len(value) == found.num_states
    offsets = np.asarray(found.arrays()["forward_offsets"]).astype(np.int64)
    states = [found.state(s) for s in range(found.num_states)]
    np.testing.assert_allclose(v.state, [value[atoms(s)] for s in states], atol=1e-9)
    for s, state in enumerate(states):
        labels = action_labels(task, state)
        of_state = v.action[offsets[s] : offsets[s + 1]]
        np.testing.assert_allclose(of_state[: len(labels)], [q[atoms(state)][label] for label in labels], atol=1e-9)
        assert np.isnan(of_state[len(labels) :]).all()


def test_action_values_of_a_deterministic_task_count_the_steps():
    found = datasets.state_space(blocks())
    v = datasets.action_values(found, discount=0.5)
    arrays = found.arrays()
    distance, goal = np.asarray(arrays["unit_goal_distances"]), np.asarray(arrays["goal"])
    np.testing.assert_allclose(v.state, np.where(goal, 1.0, 0.5 ** np.maximum(distance - 1, 0)))
    assert not np.isnan(v.action).any()


def test_action_values_refusals():
    found = space("tires")
    with pytest.raises(ValueError, match=r"action_values: discount must be in \[0, 1\]"):
        datasets.action_values(found, discount=1.5)
    with pytest.raises(ValueError, match="action_values: tolerance must be positive"):
        datasets.action_values(found, tolerance=0.0)
    with pytest.raises(TypeError, match="action_values: discount must be a number"):
        datasets.action_values(found, discount="1")
    with pytest.raises(TypeError, match="action_values: expected a StateSpace"):
        datasets.action_values(det("tires"))
    unlabelled = datasets.state_space(det("tires"), labels=False, remove_if_unsolvable=False)
    with pytest.raises(ValueError, match="action_values: the space has no labels"):
        datasets.action_values(unlabelled)


def test_a_suite_with_a_deterministic_domain():
    suite, rows, ids = batch("suite")
    x, o, q = expected(suite, rows, ids)
    offsets = np.asarray(x.offsets)
    for i, task_id in enumerate(ids):
        of_state = slice(offsets[i], offsets[i + 1])
        alone = rl.expand(suite[int(task_id)], rows[i : i + 1, : suite[int(task_id)].words])
        one = rl.outcomes(suite[int(task_id)], alone)
        np.testing.assert_array_equal(o.action_row[of_state] - offsets[i], one.action_row)
        np.testing.assert_array_equal(o.probability[of_state], one.probability)
        np.testing.assert_array_equal(o.is_action[of_state], one.is_action)
        if task_id == 2:  # blocks: every row is an action of its own
            assert o.is_action[of_state].all() and (o.probability[of_state] == 1).all()
            np.testing.assert_array_equal(q[of_state], values_of(np.asarray(x.succ))[of_state])
    with pytest.raises(ValueError, match="pass task_ids"):
        rl.outcomes(suite, x)


def test_instances_of_one_table_with_different_probabilities():
    domain = (DATA / "tires.pddl").read_text()
    tables = []
    for text in (domain, domain.replace("2/5", "1/5")):
        parsed = mymyr.Domain.from_string(text)
        tables.append(mymyr.Task(parsed.instantiate_string((DATA / "tires-p1.pddl").read_text())).determinized())
    table = rl.TaskTable(tables)
    ids = np.array([1, 0, 1], np.int32)
    x = rl.expand(table, rl.initial_states(table, ids), ids)
    o = rl.outcomes(table, x, ids)
    for i, task_id in enumerate(ids):
        alone = rl.expand(tables[task_id], [tables[task_id].initial_state])
        rows = slice(x.offsets[i], x.offsets[i + 1])
        np.testing.assert_array_equal(o.probability[rows], rl.outcomes(tables[task_id], alone).probability)
    assert not np.array_equal(o.probability[x.offsets[0] : x.offsets[1]], o.probability[x.offsets[1] : x.offsets[2]])


def test_an_action_with_missing_outcomes_is_nan():
    table, rows, ids = batch("table")
    x, o, q = expected(table, rows, ids)
    total = len(x.parent)
    for capacity in (total + 5, total - 1, total // 2, 3, 0):
        cut = rl.expand(table, rows, ids, capacity=capacity)
        got = rl.outcomes(table, cut, ids)
        mean = rl.outcome_mean(values_of(np.asarray(cut.succ)), got)
        held = len(cut.parent)
        assert held == min(capacity, total)
        complete = ~np.isnan(got.probability)
        np.testing.assert_array_equal(got.probability[complete], o.probability[:held][complete])
        np.testing.assert_array_equal(mean[complete], q[:held][complete])
        # the actions whose every outcome is among the rows
        number, present = np.bincount(o.action_row, minlength=total), np.bincount(o.action_row[:held], minlength=total)
        np.testing.assert_array_equal(complete, (number == present)[o.action_row[:held]])
        assert np.isnan(mean[~complete & got.is_action]).all()


def test_rows_out_of_order_are_nan():
    task = det("tires")
    x = rl.expand(task, state_rows(task, 20))
    o = rl.outcomes(task, x)
    order = np.arange(len(x.parent))
    order[:2] = order[1::-1]  # two actions of the first state change places
    swapped = rl.outcomes(task, _Rows(x.parent[order], x.schema[order], x.binding[order], x.offsets))
    assert np.isnan(swapped.probability[:2]).all()
    assert np.isnan(rl.outcome_mean(np.ones(len(order), np.float32), swapped)[swapped.is_action]).any()
    assert not np.isnan(o.probability).any()


class _Rows:
    def __init__(self, parent, schema, binding, offsets):
        self.parent, self.schema, self.binding, self.offsets = parent, schema, binding, offsets


def test_padding_rows_are_not_read():
    task = det("tires")
    x = rl.expand(task, state_rows(task, 10))
    t, pad = len(x.parent), 4
    padded = _Rows(np.concatenate([x.parent, np.full(pad, -1, np.int32)]),
                   np.concatenate([x.schema, np.full(pad, -1, np.int32)]),
                   np.concatenate([x.binding, np.full((pad, x.binding.shape[1]), -1, np.int32)]), x.offsets)
    o = rl.outcomes(task, padded)
    assert (o.action_row[t:] == -1).all() and (o.probability[t:] == 0).all() and not o.is_action[t:].any()
    value = np.concatenate([np.ones(t, np.float32), np.full(pad, np.nan, np.float32)])
    q = rl.outcome_mean(value, o)
    np.testing.assert_allclose(q[o.is_action], 1)
    assert (q[t:] == -np.inf).all()


def test_empty_batches():
    task = det("tires")
    x = rl.expand(task, state_rows(task, 0))
    o = rl.outcomes(task, x)
    assert o.action_row.shape == o.probability.shape == o.is_action.shape == (0,)
    assert rl.outcome_mean(np.zeros(0, np.float32), o).shape == (0,)


def test_refusals():
    task = det("tires")
    probabilistic = mymyr.Task.from_pddl(DATA / "tires.pddl", DATA / "tires-p1.pddl")
    x = rl.expand(task, [task.initial_state])
    with pytest.raises(ValueError, match="determinized"):
        rl.outcomes(probabilistic, x)
    with pytest.raises(ValueError, match="drop_noops"):
        rl.outcomes(task, rl.expand(task, [task.initial_state], drop_noops=True))
    with pytest.raises(TypeError, match="'x' must be an expansion"):
        rl.outcomes(task, x.parent)
    with pytest.raises(TypeError, match="TaskSuite, a TaskTable or a Task"):
        rl.outcomes("tires", x)
    with pytest.raises(ValueError, match="'task_ids' must have one entry per expanded state"):
        rl.outcomes(task, x, np.zeros(2, np.int32))
    o = rl.outcomes(task, x)
    with pytest.raises(ValueError, match=r"outcome_mean: 'value' must be .* \[4\]"):
        rl.outcome_mean(np.zeros(3, np.float32), o)
    with pytest.raises(TypeError, match="what rl.outcomes returns"):
        rl.outcome_mean(np.zeros(4, np.float32), x)
