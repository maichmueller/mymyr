"""Exact values of the actions and states of a state space over the outcomes of probabilistic actions."""

import numbers
from typing import Any, NamedTuple, Optional

import numpy as np

from mymyr.rl._outcomes import determinizations, host_outcomes

# policy evaluation: the width of the bounds at which sweeps are enough, relative to the value; the sweeps in which the
# width must halve again for the sweeps to go on before an elimination is tried; the sweeps before it is tried at the
# latest, and in all. Bounds that rounding no longer moves are accepted up to the width _STALLED.
_WIDTH, _STALLED, _CHECK, _SWEEPS, _MOST_SWEEPS = 1e-13, 1e-10, 50, 1000, 100_000
# the elimination goes on in a dense matrix from _DENSE states on (from _LARGEST_DENSE on if the matrix is not sparse),
# and gives up when its entries grow past _FILL times those it started with and past _ENTRIES
_DENSE, _LARGEST_DENSE, _FILL, _ENTRIES = 512, 2048, 20, 1 << 21
# an action replaces the policy's one when it is better by more than this part of the terms of the comparison
_MARGIN = 1e-12


class ActionValues(NamedTuple):
    """What :func:`mymyr.datasets.action_values` returns: ``state`` float64 [N], the value of each state of the space,
    and ``action`` float64 [E], that of each transition that stands for an action (NaN for the further outcomes)."""

    state: np.ndarray
    action: np.ndarray


def action_values(space: Any, gamma: float = 1.0) -> ActionValues:
    """The optimal values of the probabilistic task, by policy iteration over the state space of its determinization::

        space = mymyr.datasets.state_space(task.determinized(), remove_if_unsolvable=False)
        v = mymyr.datasets.action_values(space, gamma=0.95)

    A transition into a goal state is worth 1, one into another state ``gamma`` times that state's value; the value of
    an action is the expectation over its outcomes, and the value of a state that of its best action. Goal states have
    the value 1, states that cannot reach a goal 0. With ``gamma=1`` (the default) the values are the largest
    probabilities of reaching a goal; a greedy policy from them can walk in circles between states of equal value, so
    take a ``gamma`` below 1 for a policy. Costs are not read.

    The values are exact up to float64 rounding, also where a goal is only reached after very many attempts: each
    policy's linear system is solved, by sweeps that bound the values from both sides or, where those are slow, by
    elimination without subtractions. A large state space whose states are densely interconnected cannot be eliminated
    and is left to the sweeps; if a goal is also rare there, ValueError is raised instead of returning values that are
    not exact, as it is where a probability of leaving a set of states is too small for float64.

    Of a state's transitions the first are its actions, in the order of the actions of the probabilistic task:
    ``v.action[forward_offsets[s] + k]`` is the value of the k-th applicable action of state s. Goal states have values
    for their actions too.

    ``space`` is a StateSpace or DeviceStateSpace with labels, generated with ``remove_if_unsolvable=False`` so that it
    is there when the initial state cannot reach a goal. The space of a task without probabilistic effects gives the
    values of that task, in which every transition is an action. It runs in NumPy on the host."""
    if not isinstance(gamma, numbers.Real):
        raise TypeError(f"mymyr: action_values: gamma must be a number, not {type(gamma).__name__}")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"mymyr: action_values: gamma must be in [0, 1], not {gamma}")
    if hasattr(space, "to_host"):
        space = space.to_host()
    if not hasattr(space, "has_labels"):
        raise TypeError(f"mymyr: action_values: expected a StateSpace, not {type(space).__name__}")
    if not space.has_labels:
        raise ValueError("mymyr: action_values: the space has no labels: generate it with labels=True")

    arrays = space.arrays()
    offsets = np.asarray(arrays["forward_offsets"]).astype(np.int64)
    targets = np.asarray(arrays["forward_targets"]).astype(np.int64)
    goal = np.asarray(arrays["goal"]).astype(bool)
    states, edges = len(offsets) - 1, len(targets)
    source = np.repeat(np.arange(states), np.diff(offsets))
    o = host_outcomes(determinizations(space.task), source, np.asarray(arrays["label_schemas"]),
                      np.asarray(arrays["label_bindings"]), offsets, None)
    assert not np.isnan(o.probability).any(), "a state space holds every transition"

    act, probability = o.action_row, o.probability
    policy = _first_policy(source, targets, goal, act, probability, float(gamma))
    live = np.flatnonzero(policy >= 0)
    value = goal.astype(np.float64)
    loops = (targets == source) & (gamma == 1.0)
    for _ in range(1000):
        value[live] = _evaluate(live, policy, source, targets, goal, act, probability, float(gamma))
        # the advantage of every action over its state's value, and the size of the terms that it is the difference of:
        # an advantage far below the value itself counts, as it is gained again at every attempt
        reached = np.where(goal, 1.0, gamma * value)[targets]
        here = value[source]
        advantage = np.bincount(act, probability * (reached - here), minlength=edges)
        noise = _MARGIN * np.bincount(act, np.where(loops, 0.0, probability * (reached + here)), minlength=edges)
        score = np.where(o.is_action, advantage - noise, -np.inf)
        best = np.full(states, -np.inf)
        np.maximum.at(best, source, score)
        current = policy[live]
        better = np.zeros(states, bool)
        better[live] = best[live] > advantage[current] + noise[current]
        rows = np.flatnonzero(better[source] & (score == best[source]))
        if not rows.size:
            break
        chosen, first = np.unique(source[rows], return_index=True)
        policy[chosen] = rows[first]
    else:
        raise RuntimeError("mymyr: action_values: the policy iteration did not end")

    reached = np.where(goal, 1.0, gamma * value)[targets]
    q = np.minimum(np.bincount(act, probability * reached, minlength=edges), 1.0)
    value = np.zeros(states)
    np.maximum.at(value, source, np.where(o.is_action, q, 0.0))
    value[goal] = 1.0
    return ActionValues(value, np.where(o.is_action, q, np.nan))


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The concatenation of arange(starts[i], starts[i] + counts[i])."""
    ends = np.cumsum(counts)
    return np.arange(ends[-1] if ends.size else 0) + np.repeat(starts - ends + counts, counts)


def _first_policy(source: np.ndarray, targets: np.ndarray, goal: np.ndarray, act: np.ndarray, probability: np.ndarray,
                  gamma: float) -> np.ndarray:
    """For each state that is no goal and has a positive value, an action with an outcome one step nearer to a goal
    (the row of the action), else -1. Following it, every such state can reach a goal."""
    states = len(goal)
    possible = np.flatnonzero(probability > 0)
    incoming = possible[np.argsort(targets[possible], kind="stable")]
    count = np.bincount(targets[possible], minlength=states)
    start = np.cumsum(count) - count
    policy = np.full(states, -1, np.int64)
    found = goal.copy()
    frontier = np.flatnonzero(goal)
    while frontier.size:
        rows = incoming[_ranges(start[frontier], count[frontier])]
        rows = rows[~found[source[rows]]]
        frontier, first = np.unique(source[rows], return_index=True)
        policy[frontier] = act[rows[first]]
        found[frontier] = True
        if gamma == 0.0:  # nothing after the first step counts
            break
    return policy


def _evaluate(live: np.ndarray, policy: np.ndarray, source: np.ndarray, targets: np.ndarray, goal: np.ndarray,
              act: np.ndarray, probability: np.ndarray, gamma: float) -> np.ndarray:
    """The values of the ``live`` states under ``policy``."""
    states, n = len(goal), len(live)
    index = np.full(states, -1, np.int64)
    index[live] = np.arange(n)
    chosen = np.zeros(len(act), bool)
    chosen[policy[live]] = True
    edges = np.flatnonzero(chosen[act])
    row, target, p = index[source[edges]], targets[edges], probability[edges]
    column = index[target]
    on = column >= 0
    # each outcome goes on to another state (w), ends in a goal (b) or is lost (z); staying in the state is none of them
    move = on & (column != row)
    b = np.bincount(row, np.where(goal[target], p, 0.0), minlength=n)
    lost = np.where(on, (1.0 - gamma) * p, np.where(goal[target], 0.0, p))
    z = np.bincount(row, lost, minlength=n)
    return _solve(row[move], column[move], gamma * p[move], b, z)


def _normalized(rows: np.ndarray, w: np.ndarray, b: np.ndarray, z: np.ndarray, present: np.ndarray) -> None:
    """Scales the equations of the ``present`` unknowns so that their weights sum to 1."""
    total = np.bincount(rows, w, minlength=len(b)) + b + z
    if not (total[present] > 0).all():
        raise ValueError("mymyr: action_values: a probability of leaving a set of states is too small for float64")
    total[~present] = 1.0
    w /= total[rows]
    b /= total
    z /= total


def _solve(rows: np.ndarray, columns: np.ndarray, w: np.ndarray, b: np.ndarray, z: np.ndarray) -> np.ndarray:
    """v [n] with ``leave * v = b + sum w * v[columns]`` over the entries of each of the n ``rows``, where ``leave`` is
    the sum of the row's w, b and z (all non-negative, no diagonal entries), for a system that has one solution."""
    n = len(b)
    _normalized(rows, w, b, z, np.ones(n, bool))
    # from below and from above: both move towards v, which stays between them
    low, high = np.zeros(n), np.ones(n)

    def sweeps(count: int, patient: bool) -> np.ndarray:
        """Up to ``count`` sweeps, fewer if the bounds narrow slowly and not ``patient``: where they have met."""
        nonlocal low, high
        last, before = np.inf, (low, high)
        for sweep in range(1, count + 1):
            low = b + np.bincount(rows, w * low[columns], minlength=n)
            high = np.minimum(b + np.bincount(rows, w * high[columns], minlength=n), 1.0)
            done = high - low <= _WIDTH * low
            if done.all():
                break
            if sweep % _CHECK == 0:
                if np.array_equal(low, before[0]) and np.array_equal(high, before[1]):
                    return high - low <= _STALLED * low  # as near as float64 rounding lets them come, if that is near
                before = (low, high)
                width = (high - low).max()
                if not patient and width > last / 2:
                    break
                last = width
        return done

    done = sweeps(_SWEEPS, False)
    if done.all():
        return (low + high) / 2
    # the values that the bounds already give are constants of the rest
    v = np.where(done, (low + high) / 2, 0.0)
    rest = np.flatnonzero(~done)
    index = np.full(n, -1, np.int64)
    index[rest] = np.arange(len(rest))
    r, c = index[rows], index[columns]
    known = (r >= 0) & (c < 0)
    x = v[columns[known]]
    b_rest = b[rest] + np.bincount(r[known], w[known] * x, minlength=len(rest))
    z_rest = z[rest] + np.bincount(r[known], w[known] * np.maximum(1.0 - x, 0.0), minlength=len(rest))
    inner = (r >= 0) & (c >= 0)
    solved = _eliminate(r[inner], c[inner], w[inner], b_rest, z_rest)
    if solved is not None:
        v[rest] = solved
        return v
    if sweeps(_MOST_SWEEPS, True).all():
        return (low + high) / 2
    raise ValueError("mymyr: action_values: the values cannot be solved exactly: the states are too densely "
                     "interconnected to eliminate, and a goal is too rare for sweeps; take a gamma further below 1")


def _eliminate(rows: np.ndarray, columns: np.ndarray, w: np.ndarray, b: np.ndarray,
               z: np.ndarray) -> Optional[np.ndarray]:
    """:func:`_solve` by elimination, None if the equations fill up. A row's weight on itself is never formed (the sum of the others, of b and of z is
    the weight of leaving), so nothing is subtracted and small values keep their relative precision. Each step takes out
    unknowns of which no two appear in each other's equations, those with few entries first."""
    n = len(b)
    present = np.ones(n, bool)
    most = max(_ENTRIES, _FILL * len(w))
    priority = np.random.default_rng(0).permutation(n)
    steps = []
    while True:
        alive = np.flatnonzero(present)
        m = len(alive)
        if m <= _DENSE or (m <= _LARGEST_DENSE and 8 * len(w) > m * m):
            break
        cost = np.minimum(np.bincount(rows, minlength=n) * np.bincount(columns, minlength=n), 1 << 30)
        key = (cost << 32) + priority
        chosen = present & (cost <= np.partition(cost[alive], m // 2)[m // 2])
        key[~chosen] = np.iinfo(np.int64).max
        first = key[rows] < key[columns]
        chosen[columns[first]] = False
        chosen[rows[~first]] = False

        own, into = chosen[rows], chosen[columns]
        kept = ~(own | into)
        order = np.flatnonzero(own)[np.argsort(rows[own], kind="stable")]
        count = np.bincount(rows[own], minlength=n)
        start = np.cumsum(count) - count
        out = np.flatnonzero(chosen)
        if m > _LARGEST_DENSE and 200 * len(out) < m:
            return None  # steps that take out almost nothing would take for ever
        steps.append((out, rows[order], columns[order], w[order], b[out]))
        i, k, f = rows[into], columns[into], w[into]
        b += np.bincount(i, f * b[k], minlength=n)
        z += np.bincount(i, f * z[k], minlength=n)
        length = count[k]
        if int(length.sum()) + int(kept.sum()) > most:
            return None
        entries = order[_ranges(start[k], length)]
        i, f = np.repeat(i, length), np.repeat(f, length)
        j, f = columns[entries], f * w[entries]
        move = i != j
        keys = np.concatenate((rows[kept] * n + columns[kept], i[move] * n + j[move]))
        keys, place = np.unique(keys, return_inverse=True)
        w = np.bincount(place, np.concatenate((w[kept], f[move])), minlength=len(keys))
        rows, columns = keys // n, keys % n
        present[chosen] = False
        _normalized(rows, w, b, z, present)

    # the rest as a matrix, eliminated from the last unknown on
    index = np.full(n, -1, np.int64)
    index[alive] = np.arange(m)
    a = np.zeros((m, m))
    np.add.at(a, (index[rows], index[columns]), w)  # outcomes that reach one state are entries of their own
    bs, zs, leave = b[alive].copy(), z[alive].copy(), np.zeros(m)
    for k in range(m - 1, -1, -1):
        leave[k] = a[k, :k].sum() + bs[k] + zs[k]
        if not leave[k] > 0:
            raise ValueError("mymyr: action_values: a probability of leaving a set of states is too small for float64")
        f = a[:k, k] / leave[k]
        some = np.flatnonzero(f)
        a[some, :k] += f[some, None] * a[k, :k]
        bs[:k] += f * bs[k]
        zs[:k] += f * zs[k]
    x = np.zeros(m)
    for k in range(m):
        x[k] = (bs[k] + a[k, :k] @ x[:k]) / leave[k]
    v = np.zeros(n)
    v[alive] = x
    # back through the steps; an eliminated unknown's equation has weights of sum 1 with b and z
    for out, i, j, f, b_out in reversed(steps):
        found = np.bincount(i, f * v[j], minlength=n)
        v[out] = b_out + found[out]
    return v
