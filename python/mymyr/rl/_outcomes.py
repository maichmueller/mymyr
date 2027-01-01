"""Expected values over the outcomes of probabilistic actions: which rows of an expansion of a determinized task are the
outcomes of one action, with their probabilities, and the expectation of values of the reached states.

NumPy arrays run here, torch tensors in :mod:`mymyr.rl.torch._outcomes` and JAX arrays in
:mod:`mymyr.rl.jax._outcomes`.
"""

import threading
import weakref
from typing import Any, NamedTuple, Optional

import numpy as np

from mymyr._core import Task, TaskHandle
from mymyr._core._rl import TaskSuite, TaskTable
from mymyr.rl._ops import _framework, host_array
from mymyr.rl._segments import _FLOATS, _same_framework, _typed

__all__ = ["OutcomeRows", "outcome_mean", "outcomes"]


class OutcomeRows(NamedTuple):
    """What the rows [T] of an expansion of a determinized task are to the probabilistic task (:func:`outcomes`):
    ``action_row`` int [T], the row of the action that this row is an outcome of (an action's own row points to itself;
    -1 for padding rows), ``probability`` float [T], the outcome's probability (0 for padding rows, NaN where the
    expansion does not hold every outcome of the action), and ``is_action`` bool [T], the rows that stand for the
    actions. The actions' rows of a state are its first, in the order of the actions of the probabilistic task."""

    action_row: Any
    probability: Any
    is_action: Any


class Determinizations(NamedTuple):
    """The outcome tables of the instances of a table or suite: instance i has row ``kind[i]`` of the arrays [U, S] of
    the schemas: ``action`` (the schema of the action), ``probability`` and ``count`` (the action's outcomes)."""

    kind: np.ndarray
    action: np.ndarray
    probability: np.ndarray
    count: np.ndarray


_cache: "weakref.WeakKeyDictionary[Any, Determinizations]" = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _task_outcomes(task: Any) -> tuple[np.ndarray, np.ndarray]:
    """(action, probability) of each schema of a task; a task that is no determinization has one outcome per action."""
    if task.is_probabilistic:
        raise ValueError("mymyr: outcomes: a probabilistic task has no rows of outcomes: expand task.determinized()")
    held = task.determinization
    if held is None:
        return np.arange(task.num_schemas, dtype=np.int64), np.ones(task.num_schemas)
    return held.action.astype(np.int64), np.asarray(held.probability)


def determinizations(table: Any) -> Determinizations:
    """The outcome tables of a TaskTable, TaskSuite or Task, made once while it lives."""
    if not isinstance(table, (Task, TaskHandle, TaskTable, TaskSuite)):
        raise TypeError(f"mymyr: outcomes: expected a TaskSuite, a TaskTable or a Task, not {type(table).__name__}")
    with _lock:
        held = _cache.get(table)
    if held is not None:
        return held
    if isinstance(table, (Task, TaskHandle)):
        tasks = [table.task if isinstance(table, TaskHandle) else table]
    else:
        tasks = table.tasks
    found: dict[tuple[bytes, bytes], int] = {}
    rows: list[tuple[np.ndarray, np.ndarray]] = []
    kind = np.zeros(len(tasks), np.int64)
    for i, task in enumerate(tasks):
        action, probability = _task_outcomes(task)
        key = (action.tobytes(), probability.tobytes())
        if key not in found:
            found[key] = len(rows)
            rows.append((action, probability))
        kind[i] = found[key]
    width = max([1, *(len(action) for action, _ in rows)])
    action = np.full((len(rows), width), -1, np.int64)
    probability = np.zeros((len(rows), width))
    count = np.zeros((len(rows), width), np.int64)
    for u, (a, p) in enumerate(rows):
        action[u, : len(a)] = a
        probability[u, : len(a)] = p
        count[u, : len(a)] = np.bincount(a, minlength=len(a))[a]
    held = Determinizations(kind, action, probability, count)
    for array in held:
        array.flags.writeable = False
    with _lock:
        return _cache.setdefault(table, held)


def check_task_ids(found: Determinizations, given: bool) -> None:
    """ValueError for a call without task ids over instances whose outcomes differ."""
    if not given and len(found.action) > 1:
        raise ValueError("mymyr: outcomes: the instances differ in their outcomes: pass task_ids, the instance of each "
                         "expanded state")


def _rows(x: Any) -> tuple[Any, Any, Any, Any]:
    """(parent, schema, binding, offsets) of an expansion that holds all successors."""
    try:
        arrays = x.parent, x.schema, x.binding, x.offsets
    except AttributeError:
        raise TypeError(f"mymyr: outcomes: 'x' must be an expansion (rl.expand), not {type(x).__name__}") from None
    if getattr(x, "index", None) is not None:
        raise ValueError("mymyr: outcomes: an expansion with drop_noops=True lacks outcomes that change nothing: "
                         "expand without it")
    if any(a is None for a in arrays):
        raise ValueError("mymyr: outcomes: the expansion needs its parent, schema, binding and offsets")
    return arrays


def outcomes(table: Any, x: Any, task_ids: Optional[Any] = None) -> OutcomeRows:
    """The actions and probabilities of the rows of an expansion of a determinized task (:class:`OutcomeRows`).

    ``table`` is a TaskTable or TaskSuite of ``task.determinized()`` tasks (or such a Task), ``x`` the expansion of
    states over it (:func:`mymyr.rl.expand`, ``mymyr.rl.jax.expand_flat``, ``Env.expand_flat``; with torch's
    ``expand_flat``, the op :func:`mymyr.rl.torch.outcomes`) and ``task_ids`` [N] the instances of the expanded states (None
    if all instances have the same outcomes, as those of one domain do). The expansion must hold all successors in
    canonical order, as it does by default: ``drop_noops=True`` is refused, and an action of which rows are missing (a
    capacity below the number of successors) or out of order has the probability NaN in all its rows.
    ``witness_pruning=True`` keeps all outcomes of the actions it keeps: its rows of actions are those of the pruned
    expansion, which leaves out actions that repeat another's outcomes. In a suite, an instance that is no
    determinization has one outcome per action, of probability 1.

    NumPy, torch and JAX arrays, on the CPU and on CUDA; nothing waits for a device (the first call on a CUDA device
    uploads the table's outcomes, which does: make it before a CUDA graph capture), and the call traces under
    ``torch.compile`` and ``jax.jit``. In JAX without 64-bit integers, states times schemas must stay below 2**31."""
    parent, schema, binding, offsets = _rows(x)
    fw = _framework(parent)
    ids = {} if task_ids is None else {"task_ids": task_ids}
    _same_framework("outcomes", fw, "x", parent, schema=schema, binding=binding, offsets=offsets, **ids)
    if fw == "torch":
        from mymyr.rl.torch import _outcomes as ops

        return ops.of_table(table, parent, schema, binding, offsets, task_ids)
    if fw == "jax":
        from mymyr.rl.jax import _outcomes as ops

        return ops.outcomes(table, parent, schema, binding, offsets, task_ids)
    found = determinizations(table)
    check_task_ids(found, task_ids is not None)
    return host_outcomes(found, parent, schema, binding, offsets,
                         None if task_ids is None else host_array(task_ids, "task_ids", np.int64))


def check_shapes(parent: Any, schema: Any, binding: Any, offsets: Any, task_ids: Optional[Any]) -> None:
    rows = parent.shape[0] if parent.ndim == 1 else -1
    if parent.ndim != 1 or schema.ndim != 1 or binding.ndim != 2 or binding.shape[0] != rows or schema.shape[0] != rows:
        raise ValueError("mymyr: outcomes: 'parent' and 'schema' must be [T] and 'binding' [T, L]")
    if offsets.ndim != 1 or offsets.shape[0] < 1:
        raise ValueError("mymyr: outcomes: 'offsets' must be [N + 1]")
    if task_ids is not None and (task_ids.ndim != 1 or task_ids.shape[0] != offsets.shape[0] - 1):
        raise ValueError("mymyr: outcomes: 'task_ids' must have one entry per expanded state")


def host_outcomes(found: Determinizations, parent: np.ndarray, schema: np.ndarray, binding: np.ndarray,
                  offsets: np.ndarray, task_ids: Optional[np.ndarray]) -> OutcomeRows:
    """:func:`outcomes` of NumPy arrays over the outcome tables ``found``."""
    check_shapes(parent, schema, binding, offsets, task_ids)
    t, n, width = len(parent), len(offsets) - 1, found.action.shape[1]
    if not t:
        return OutcomeRows(np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool))
    slots = np.arange(t)
    parent, schema = parent.astype(np.int64), schema.astype(np.int64)
    # the rows of successors, before the padding: ascending by (parent, schema)
    held = (slots < int(offsets[-1])) & (parent >= 0) & (parent < n) & (schema >= 0) & (schema < width)
    key = np.where(held, parent * width + schema, np.iinfo(np.int64).max)
    state = np.where(held, parent, 0)
    column = np.where(held, schema, 0)
    known, kind = held, np.zeros(t, np.int64)
    if task_ids is not None and n:
        instance = task_ids[state]
        known = held & (instance >= 0) & (instance < len(found.kind))
        kind = found.kind[np.where(known, instance, 0)]
    action = found.action[kind, column]
    known = known & (action >= 0)
    # the r-th row of an outcome's schema belongs to the r-th row of its action's schema
    target = state * width + action
    row = np.clip(np.searchsorted(key, target) + slots - np.searchsorted(key, key), 0, t - 1)
    aligned = known & (key[row] == target) & (binding[row] == binding).all(axis=1)
    number = np.bincount(row[aligned], minlength=t)
    complete = aligned & (number[row] == found.count[kind, column])
    probability = np.where(complete, found.probability[kind, column], np.where(known, np.nan, 0.0))
    return OutcomeRows(np.where(aligned, row, -1), probability, known & (action == column))


def outcome_mean(value: Any, o: OutcomeRows) -> Any:
    """The expected value of each action: ``value`` [T] holds one value per row of the expansion (of the reached state),
    ``o`` is :func:`outcomes` of it. The result [T] has in the rows of the actions the sum of ``probability * value``
    over the action's outcomes, and -inf in every other row, so that ``rl.segment_argmax(q, x.offsets)`` is the best
    action of each state as the probabilistic task numbers them. An action of which the expansion does not hold every
    outcome is NaN. Values of padding rows are not read.

    NumPy, torch and JAX arrays; differentiable in torch and JAX. The result has the dtype of ``value``, float32 for
    half precision. Frameworks and devices agree up to rounding."""
    function = "outcome_mean"
    if not isinstance(o, OutcomeRows):
        raise TypeError(f"mymyr: {function}: 'o' must be what rl.outcomes returns, not {type(o).__name__}")
    fw = _framework(value)
    _same_framework(function, fw, "value", value, action_row=o.action_row, probability=o.probability,
                    is_action=o.is_action)
    rows = o.action_row.shape[0]
    _typed(function, "value", value, _FLOATS, value.ndim == 1 and value.shape[0] == rows, "[{}]", rows)
    if fw == "torch":
        from mymyr.rl.torch import _outcomes as ops

        return ops.outcome_mean(value, o.action_row, o.probability, o.is_action)
    if fw == "jax":
        from mymyr.rl.jax import _outcomes as ops

        return ops.outcome_mean(value, o.action_row, o.probability, o.is_action)
    dtype = np.result_type(value.dtype, np.float32)
    valid = (o.action_row >= 0) & ~np.isnan(o.probability)
    with np.errstate(all="ignore"):
        weighted = np.where(valid, o.probability * value.astype(np.float64), 0.0)
        total = np.bincount(np.where(valid, o.action_row, rows), weighted, minlength=rows + 1)[:rows]
        out = np.where(np.isnan(o.probability), np.nan, total)
        return np.where(o.is_action, out, -np.inf).astype(dtype)
