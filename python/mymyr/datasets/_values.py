"""Exact values of the actions and states of a state space over the outcomes of probabilistic actions."""

import math
import numbers
from typing import Any, NamedTuple

import numpy as np

from mymyr.rl._outcomes import determinizations, host_outcomes


class ActionValues(NamedTuple):
    """What :func:`mymyr.datasets.action_values` returns: ``state`` float64 [N], the value of each state of the space,
    and ``action`` float64 [E], that of each transition that stands for an action (NaN for the further outcomes)."""

    state: np.ndarray
    action: np.ndarray


def action_values(space: Any, discount: float = 1.0, *, tolerance: float = 1e-12) -> ActionValues:
    """The optimal values of the probabilistic task, by value iteration over the state space of its determinization::

        space = mymyr.datasets.state_space(task.determinized(), remove_if_unsolvable=False)
        v = mymyr.datasets.action_values(space, discount=0.95)

    A transition into a goal state is worth 1, one into another state ``discount`` times that state's value; the value of
    an action is the expectation over its outcomes, and the value of a state that of its best action. Goal states have
    the value 1, states that cannot reach a goal 0. With ``discount=1`` (the default) the values are the largest
    probabilities of reaching a goal; a greedy policy from them can walk in circles between states of equal value, so
    take a discount below 1 for a policy. Costs are not read.

    The iteration starts from 0, rises to the values and stops when no state's value changes by more than
    ``tolerance``. Of a state's transitions the first are its actions, in the order of the actions of the probabilistic
    task: ``v.action[forward_offsets[s] + k]`` is the value of the k-th applicable action of state s. Goal states have
    values for their actions too.

    ``space`` is a StateSpace or DeviceStateSpace with labels, generated with ``remove_if_unsolvable=False`` so that it
    is there when the initial state cannot reach a goal. The space of a task without probabilistic effects gives the
    values of that task, in which every transition is an action. It runs in NumPy on the host."""
    for name, x in (("discount", discount), ("tolerance", tolerance)):
        if not isinstance(x, numbers.Real):
            raise TypeError(f"mymyr: action_values: {name} must be a number, not {type(x).__name__}")
    if not 0.0 <= discount <= 1.0:
        raise ValueError(f"mymyr: action_values: discount must be in [0, 1], not {discount}")
    if not 0.0 < tolerance < math.inf:
        raise ValueError(f"mymyr: action_values: tolerance must be positive and finite, not {tolerance}")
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

    some = np.diff(offsets) > 0
    starts = offsets[:-1][some]
    value = goal.astype(np.float64)
    while True:
        reached = np.where(goal, 1.0, discount * value)[targets]
        q = np.minimum(np.bincount(o.action_row, o.probability * reached, minlength=edges), 1.0)
        best = np.zeros(states)
        if edges:
            best[some] = np.maximum.reduceat(np.where(o.is_action, q, 0.0), starts)
        best[goal] = 1.0
        change = np.abs(best - value).max(initial=0.0)
        value = best
        if change <= tolerance:
            break
    reached = np.where(goal, 1.0, discount * value)[targets]
    q = np.minimum(np.bincount(o.action_row, o.probability * reached, minlength=edges), 1.0)
    return ActionValues(value, np.where(o.is_action, q, np.nan))
