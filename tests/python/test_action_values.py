"""datasets.action_values where value iteration is slow or stops short: goals that are reached only after very many
attempts, and systems that are too interconnected to eliminate. Values are compared with their closed forms and with
dense solutions in extended precision."""

import numpy as np
import pytest

mymyr = pytest.importorskip("mymyr")
if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)

from mymyr import datasets  # noqa: E402
from mymyr.datasets import _values  # noqa: E402


def task_space(actions, predicates, objects, init, goal):
    domain = mymyr.Domain.from_string(f"(define (domain d) (:requirements :probabilistic-effects) "
                                      f"(:predicates {predicates}) {actions})")
    task = mymyr.Task(domain.instantiate_string(
        f"(define (problem p) (:domain d) (:objects {objects}) (:init {init}) (:goal {goal}))"))
    return datasets.state_space(task.determinized(), remove_if_unsolvable=False)


def chain(success, failure, length):
    """Positions 0 to ``length``: ``go`` advances one with probability ``success`` and else returns to the start."""
    return task_space(
        f"(:action go :parameters (?a ?b ?s) :precondition (and (at ?a) (next ?a ?b) (start ?s)) :effect "
        f"(probabilistic {success} (and (not (at ?a)) (at ?b)) {failure} (and (not (at ?a)) (at ?s))))",
        "(at ?a) (next ?a ?b) (start ?a)", " ".join(f"p{i}" for i in range(length + 1)),
        "(at p0) (start p0) " + " ".join(f"(next p{i} p{i + 1})" for i in range(length)), f"(at p{length})")


@pytest.mark.parametrize("success, failure, length", [("0.05", "0.95", 10), ("0.1", "0.9", 13), ("0.5", "0.5", 41),
                                                      ("1e-5", "0.99999", 1), ("0.3", "0.7", 600)])
def test_a_goal_that_every_state_reaches_in_the_end_is_worth_one(success, failure, length):
    found = chain(success, failure, length)
    assert found.num_states == length + 1
    v = datasets.action_values(found)
    np.testing.assert_allclose(v.state, 1, rtol=1e-12)
    of_actions = v.action[~np.isnan(v.action)]  # the other entries are further outcomes
    assert len(of_actions) == length
    np.testing.assert_allclose(of_actions, 1, rtol=1e-12)


def test_rare_successes_below_gamma_one():
    # from the start and from the state next to the goal, v0 = g (p v1 + q v0) and v1 = p + q g v0
    p, q, gamma = 0.05, 0.95, 0.999
    v = datasets.action_values(chain("0.05", "0.95", 2), gamma=gamma)
    v0, v1 = np.linalg.solve([[1 - gamma * q, -gamma * p], [-gamma * q, 1]], [0, p])
    np.testing.assert_allclose(np.sort(v.state), np.sort([v0, v1, 1]), rtol=1e-12)


def test_an_advantage_far_below_the_value_counts():
    # two actions of one state, each tried again until it leaves: the better one differs by 5e-19 in one attempt
    found = task_space(
        "(:action a :parameters () :precondition (here) :effect (probabilistic 1e-18 (and (not (here)) (won)) "
        "1e-18 (not (here))))"
        "(:action b :parameters () :precondition (here) :effect (probabilistic 2e-18 (and (not (here)) (won)) "
        "1e-18 (not (here))))", "(here) (won)", "", "(here)", "(won)")
    v = datasets.action_values(found)
    start = found.initial_state_id
    offset = int(found.arrays()["forward_offsets"][start])
    assert v.state[start] == pytest.approx(2 / 3, rel=1e-12)
    assert v.action[offset + 1] == pytest.approx(2 / 3, rel=1e-12)


def random_system(n, per_row, leak, local, seed=0):
    """(rows, columns, w, b, z) of a random system, some entries twice."""
    r = np.random.default_rng(seed)
    rows = np.repeat(np.arange(n), per_row)
    if local:
        columns = (rows + r.integers(-local, local + 1, len(rows))) % n
    else:
        columns = r.integers(0, n, len(rows))
    rows, columns = rows[rows != columns], columns[rows != columns]
    b = leak * r.random(n) * (r.random(n) < 0.3) + 1e-3 * leak * r.random(n)
    z = leak * r.random(n) * (r.random(n) < 0.3)
    return rows, columns, r.random(len(rows)), b, z


def dense_solution(rows, columns, w, b, z):
    """The solution by elimination in a dense matrix of long doubles."""
    n = len(b)
    a = np.zeros((n, n), np.longdouble)
    np.add.at(a, (rows, columns), w)
    b, z = b.astype(np.longdouble), z.astype(np.longdouble)
    leave = np.zeros(n, np.longdouble)
    for k in range(n - 1, -1, -1):
        leave[k] = a[k, :k].sum() + b[k] + z[k]
        f = a[:k, k] / leave[k]
        some = np.flatnonzero(f)
        a[some, :k] += f[some, None] * a[k, :k]
        b[:k] += f * b[k]
        z[:k] += f * z[k]
    x = np.zeros(n, np.longdouble)
    for k in range(n):
        x[k] = (b[k] + a[k, :k] @ x[:k]) / leave[k]
    return x.astype(np.float64)


@pytest.mark.parametrize("n, per_row, leak, local", [(200, 2, 1e-6, 0), (300, 3, 1.0, 0), (700, 3, 1e-9, 3),
                                                     (900, 2, 1e-7, 0)])
def test_solutions_of_random_systems(n, per_row, leak, local):
    system = random_system(n, per_row, leak, local)
    want = dense_solution(*system)
    np.testing.assert_allclose(_values._solve(*(a.copy() for a in system)), want, rtol=1e-12)


def test_sweeps_take_over_where_the_elimination_gives_up(monkeypatch):
    system = random_system(900, 3, 1e-2, 0)
    want = dense_solution(*system)
    monkeypatch.setattr(_values, "_eliminate", lambda *a: None)
    np.testing.assert_allclose(_values._solve(*(a.copy() for a in system)), want, rtol=1e-11)
    with pytest.raises(ValueError, match="cannot be solved exactly"):
        _values._solve(*random_system(900, 3, 1e-9, 0))
