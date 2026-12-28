"""The goals and numeric values of state rows and the arrays of their instances as torch custom ops, what the row
functions of :mod:`mymyr.rl` run on CUDA tensors and in compiled code.

- ``mymyr::instance_rows(table, what, task_ids)``: row i is an array of instance ``task_ids[i]`` of the table with the
  handle ``table`` (:func:`register`): ``what`` 0 its initial state (int64 [N, W + NN]), 1 and 2 the masks of its
  goal's positive and negative atoms (int64 [N, W]), 3 its number of objects, 4 its domain, 5 its number of numeric
  slots and 6 its atom words (int32 [N]).
- ``mymyr::numeric_values(table, states, task_ids)``: the numeric values of the rows (float64 [N, S]), NaN past the
  numeric slots of a row's instance.
- ``mymyr::is_goal(table, states, task_ids, goal_pos, goal_neg)``: whether each row satisfies its goal (bool [N]), and
  its status (uint8 [N], the bits of :func:`mymyr.rl.row_status`); ``mymyr::num_unsatisfied_goals``, with the same
  arguments, its goal count (int32 [N]) and status; ``mymyr::row_status`` the status alone. The goals are those of the
  rows' instances, or the masks ``goal_pos`` and ``goal_neg`` (int64 [N, Wg] or [1, Wg], both or neither).
- ``mymyr::row_heuristic(heuristic, states, task_ids, goal_pos, goal_neg)``: the values of the rows under a
  :class:`mymyr.rl.RowHeuristic` (float32 [N], NaN for a row without a value) and their status (uint8 [N]), with the
  arguments of the goal ops; ``heuristic`` is the handle (:func:`register`) of the heuristic's native object.
- ``mymyr::action_costs(table, states, schema, binding, task_ids, parent)``: the costs of actions that start in the rows
  (float32, in the shape of ``schema``), :func:`mymyr.rl.action_costs`.

``task_ids`` is int32 or int64 [N] on the device of the result. On the CPU the ops are the host functions: a task id -1
is a padding row, whose values are 0 (-1 for a domain and for a goal count, NaN for numeric values), and other invalid
rows raise, except in ``row_status``. On a CUDA device every invalid row is such a row: one with an id outside the
table, with fewer atom words than its instance has and, for the goals, with an atom or goal bit that its instance does
not have. The first use of a table on a device uploads its arrays, which waits; later uses run on torch's current stream
and wait for nothing, so they capture into CUDA graphs. The one exception are goals over derived atoms whose axioms the
device does not evaluate: the values of a table with such a goal come from the host, which waits and which a capture
refuses. The ops trace under ``torch.compile`` and map under ``torch.func.vmap``: the mapped axis becomes more rows."""

from typing import Any, Optional

import torch
from torch import Tensor

from mymyr._core import _rl_rows
from mymyr._tables import device_tables

from .._rows import (COUNT, DOMAINS, GOAL_NEG, GOAL_POS, HOLDS, INITIAL_STATES, NUMERIC_SLOTS, OBJECTS, STATUS,
                     WORDS, _action_shapes, _host_action_costs)
from ._ops import _op, _ordinary_state, _ordinary_tensors, _stream, lookup, register

__all__ = ["action_costs", "instance_rows", "is_goal", "num_unsatisfied_goals", "numeric_values", "row_heuristic", "row_status"]

# what a call over the goals of rows gives (HOLDS, COUNT, STATUS)
_GOAL_CALLS = ("is_goal", "num_unsatisfied_goals", "row_status")
_GOAL_DTYPES = (torch.bool, torch.int32, torch.uint8)

# the arrays that each call of instance_rows uploads together
_UPLOADS = {
    "rl.initial_states": (INITIAL_STATES,),
    "rl.goal_masks": (GOAL_POS, GOAL_NEG),
    "rl.object_offsets": (OBJECTS,),
    "rl.task_domains": (DOMAINS,),
    "mymyr::instance_rows": (NUMERIC_SLOTS, WORDS),
}
_CALLS = {what: call for call, arrays in _UPLOADS.items() for what in arrays}


def handle(table: Any) -> int:
    """The op handle of ``table`` (:func:`register`), a constant of a traced function: a call that brings another table
    recompiles it."""
    return register(table)


def heuristic_handle(heuristic: Any) -> int:
    """The op handle of a :class:`mymyr.rl.RowHeuristic`, a constant of a traced function."""
    return heuristic._handle("torch")


heuristic_handle._dynamo_marked_constant = True  # type: ignore[attr-defined]

# what torch._dynamo.assume_constant_result(handle) does, without the import of torch._dynamo (_batched._mark_static)
handle._dynamo_marked_constant = True  # type: ignore[attr-defined]


def plain(*arguments: Any) -> bool:
    """Whether a call on these arguments runs the implementation itself: nothing traces or transforms it, and the
    tensors among them have memory."""
    return _ordinary_state() and _ordinary_tensors([t for t in arguments if isinstance(t, Tensor)])


def _task_ids(task_ids: Tensor, rows: Optional[int], device: torch.device) -> None:
    if not isinstance(task_ids, Tensor) or task_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("mymyr: 'task_ids' must be an int32 tensor [N]")
    if task_ids.ndim != 1 or (rows is not None and task_ids.shape[0] != rows):
        raise ValueError(f"mymyr: 'task_ids' must have shape [{'N' if rows is None else rows}], not "
                         f"{list(task_ids.shape)}")
    if task_ids.device != device:
        raise ValueError(f"mymyr: 'task_ids' must be on the device of the states, {device}, not on {task_ids.device}")


def _check_goals(what: int, table: Any, states: Tensor, task_ids: Optional[Tensor], goal_pos: Optional[Tensor],
                 goal_neg: Optional[Tensor], name: Optional[str] = None) -> None:
    """Raises for arguments of a call over the goals of rows with the wrong types, shapes and devices."""
    call, info = f"mymyr: {name or _GOAL_CALLS[what]}", _rl_rows.row_info(table)
    if states.dtype != torch.int64 or states.ndim != 2 or states.shape[1] < info.numeric_words:
        numbers = f" + {info.numeric_words}] of atom words and the table's numeric words" if info.numeric_words else "]"
        raise ValueError(f"{call}: the states must be an int64 tensor [N, W{numbers}, not {states.dtype} "
                         f"{list(states.shape)}")
    n = states.shape[0]
    if task_ids is not None:
        _task_ids(task_ids, n, states.device)
    elif info.instances > 1 and n:
        raise ValueError(f"{call}: a batch over {info.instances} instances needs task ids")
    if goal_pos is None and goal_neg is None:
        return
    for mask in (goal_pos, goal_neg):
        if not isinstance(mask, Tensor) or mask.dtype != torch.int64 or mask.ndim != 2:
            given = f"{mask.dtype} {list(mask.shape)}" if isinstance(mask, Tensor) else type(mask).__name__
            raise ValueError(f"{call}: the goal masks must be a pair of int64 tensors [N, W] or [1, W], not {given}")
        if mask.device != states.device:
            raise ValueError(f"{call}: the goal masks must be on the device of the states, {states.device}, not on "
                             f"{mask.device}")
    assert goal_pos is not None and goal_neg is not None
    if goal_pos.shape != goal_neg.shape:
        raise ValueError(f"{call}: the goal masks have different shapes, {list(goal_pos.shape)} and "
                         f"{list(goal_neg.shape)}")
    if goal_pos.shape[0] not in (1, n):
        raise ValueError(f"{call}: the goal masks have {goal_pos.shape[0]} rows for {n} states; they need one row, or "
                         "one per state")


def _with_padding(table: Any, what: int) -> Tensor:
    """The array ``what`` of every instance of ``table``, and after them the row of a padding row, in host memory."""
    return torch.cat([_rl_rows.instance_rows(table, what, ids, "torch") for ids in (None, [-1])])


def _rows(values: Tensor, task_ids: Tensor) -> Tensor:
    """``values[task_ids]`` of instances with a padding row after them, which every id outside the instances gives."""
    return values[task_ids.clamp(-1, values.shape[0] - 1)]


def rows_of(table: Any, what: int, task_ids: Tensor) -> Tensor:
    """``mymyr::instance_rows`` of the table itself."""
    if not task_ids.is_cuda:
        return _rl_rows.instance_rows(table, what, task_ids, "torch")
    _task_ids(task_ids, None, task_ids.device)
    call = _CALLS[what]
    arrays = _UPLOADS[call]
    tables = device_tables(table, call, lambda: tuple(_with_padding(table, a) for a in arrays), task_ids)
    return _rows(tables[arrays.index(what)], task_ids)


def _numeric_shape(table: Any, states: Tensor, task_ids: Optional[Tensor]) -> tuple[Any, int]:
    """(the table's RowInfo, the atom words of the rows) of checked arguments."""
    info = _rl_rows.row_info(table)
    if states.dtype != torch.int64 or states.ndim != 2 or states.shape[1] < info.numeric_words:
        raise ValueError(f"mymyr: numeric_values: the states must be an int64 tensor [N, W + {info.numeric_words}] of "
                         f"atom words and the table's numeric words, not {states.dtype} {list(states.shape)}")
    if task_ids is not None:
        _task_ids(task_ids, states.shape[0], states.device)
    elif info.instances > 1 and states.shape[0]:
        raise ValueError(f"mymyr: numeric_values: a batch over {info.instances} instances needs task ids")
    return info, states.shape[1] - info.numeric_words


def values_of(table: Any, states: Tensor, task_ids: Optional[Tensor]) -> Tensor:
    """``mymyr::numeric_values`` of the table itself."""
    if not states.is_cuda:
        return _rl_rows.numeric_values(table, states, task_ids)
    info, words = _numeric_shape(table, states, task_ids)
    if not info.numeric_slots or not states.shape[0]:
        return states.new_empty((states.shape[0], info.numeric_slots), dtype=torch.float64)
    numbers = states[:, words:].contiguous()
    values = (numbers.view(torch.float64) if info.f64 else numbers.view(torch.int32))[:, : info.numeric_slots]

    def tables() -> tuple[Tensor, Tensor]:
        """The slots that each instance has and its atom words."""
        slots = _with_padding(table, NUMERIC_SLOTS)
        return torch.arange(info.numeric_slots) < slots[:, None], _with_padding(table, WORDS)

    valid, needed = device_tables(table, "rl.numeric_values", tables, states)
    if words < info.words:  # the rows do not hold the states of every instance
        valid = valid & (needed[:, None] <= words)
    valid = valid[:1] if task_ids is None else _rows(valid, task_ids)
    return torch.where(valid, values.to(torch.float64), float("nan"))


def goals_of(what: int, table: Any, states: Tensor, task_ids: Optional[Tensor], goal_pos: Optional[Tensor],
             goal_neg: Optional[Tensor]) -> tuple[Tensor, Tensor]:
    """(value, status) of ``mymyr::is_goal`` and ``mymyr::num_unsatisfied_goals``, and the status twice for
    ``mymyr::row_status``, of the table itself."""
    masks = None if goal_pos is None and goal_neg is None else (goal_pos, goal_neg)
    if not states.is_cuda:
        out = getattr(_rl_rows, _GOAL_CALLS[what])(table, states, task_ids, masks)
        if what == STATUS:
            return out, out
        # the rows that do not raise are valid or padding
        padding = states.new_zeros(states.shape[0], dtype=torch.uint8) if task_ids is None else task_ids == -1
        return out, padding.to(torch.uint8)
    from mymyr._core import _cuda

    _check_goals(what, table, states, task_ids, goal_pos, goal_neg)
    n, device = states.shape[0], states.device
    status = torch.empty((n,), dtype=torch.uint8, device=device)
    out = status if what == STATUS else torch.empty((n,), dtype=_GOAL_DTYPES[what], device=device)
    if not n:
        return out, status
    states = states.contiguous()
    if task_ids is not None:
        if task_ids.dtype == torch.int64:
            task_ids = task_ids.clamp(-1, _rl_rows.row_info(table).instances)
        task_ids = task_ids.to(torch.int32).contiguous()
    pos, neg = (None, None) if masks is None else (m.contiguous() for m in masks)  # type: ignore[union-attr]
    stream = _stream(states)
    need = _cuda._row_goals_scratch(table, what, device.index, stream, n) if pos is None else 0
    scratch = torch.empty((need // 8,), dtype=torch.int64, device=device) if need else None
    given = (0 if t is None else t.data_ptr() for t in (states, task_ids, pos, neg))
    mask_rows, mask_words = (1, -1) if pos is None else pos.shape  # -1: the goals of the instances
    _cuda._row_goals_ptrs(table, what, device.index, stream, n, states.shape[1], *given, mask_rows, mask_words,
                          out.data_ptr(), status.data_ptr(), 0 if scratch is None else scratch.data_ptr())
    return out, status


@_op("mymyr::instance_rows", mutates_args=())
def instance_rows(table: int, what: int, task_ids: Tensor) -> Tensor:
    """An array of each row's instance (see the module docstring)."""
    return rows_of(lookup(table), what, task_ids)


@instance_rows.register_fake
def _(table: int, what: int, task_ids: Tensor) -> Tensor:
    _task_ids(task_ids, None, task_ids.device)
    source, n = lookup(table), task_ids.shape[0]
    if what in (GOAL_POS, GOAL_NEG):
        _rl_rows.instance_rows(source, what, [])  # raises for goals that masks do not decide
    info = _rl_rows.row_info(source)
    if what == INITIAL_STATES:
        return task_ids.new_empty((n, info.words + info.numeric_words), dtype=torch.int64)
    if what in (GOAL_POS, GOAL_NEG):
        return task_ids.new_empty((n, info.words), dtype=torch.int64)
    return task_ids.new_empty((n,), dtype=torch.int32)


@instance_rows.register_vmap
def _(info: Any, in_dims: tuple, table: int, what: int, task_ids: Tensor) -> tuple[Tensor, int]:
    ids = task_ids.movedim(in_dims[2], 0)
    out = instance_rows(table, what, ids.reshape(-1))
    return out.reshape(*ids.shape, *out.shape[1:]), 0


@_op("mymyr::numeric_values", mutates_args=())
def numeric_values(table: int, states: Tensor, task_ids: Optional[Tensor] = None) -> Tensor:
    """The numeric values of rows (see the module docstring)."""
    return values_of(lookup(table), states, task_ids)


@numeric_values.register_fake
def _(table: int, states: Tensor, task_ids: Optional[Tensor] = None) -> Tensor:
    info, _ = _numeric_shape(lookup(table), states, task_ids)
    return states.new_empty((states.shape[0], info.numeric_slots), dtype=torch.float64)


def _mapped_masks(info: Any, n: int, goal_pos: Optional[Tensor], pos_dim: Optional[int], goal_neg: Optional[Tensor],
                  neg_dim: Optional[int]) -> list[tuple[Tensor, None]]:
    """The goal masks of a mapped call over `n` rows per mapped index, as the masks of one call: none, one row for the
    rows of every call, or the masks of all rows."""
    masks = [(m, dim) for m, dim in ((goal_pos, pos_dim), (goal_neg, neg_dim)) if m is not None]
    if any(dim is not None or m.shape[0] != 1 for m, dim in masks):  # else one row for the rows of every call
        maps = [m.unsqueeze(0) if dim is None else m.movedim(dim, 0) for m, dim in masks]
        if all(m.shape[1] == 1 for m in maps):  # else masks of different shapes are refused
            maps = [m.expand(-1, n, -1) for m in maps]
        masks = [(m.expand(info.batch_size, -1, -1).flatten(0, 1), None) for m in maps]
    return masks  # type: ignore[return-value]


def _flat(info: Any, tensor: Optional[Tensor], dim: Optional[int]) -> Optional[Tensor]:
    """A tensor of a mapped call with the mapped axis as more rows; one that is not mapped is repeated for each."""
    if tensor is None:
        return None
    mapped = tensor.expand(info.batch_size, *tensor.shape) if dim is None else tensor.movedim(dim, 0)
    return mapped.flatten(0, 1)


@numeric_values.register_vmap
def _(info: Any, in_dims: tuple, table: int, states: Tensor, task_ids: Optional[Tensor] = None) -> tuple[Tensor, int]:
    dims = (*in_dims, None, None)
    rows = _flat(info, states, dims[1])
    assert rows is not None
    out = numeric_values(table, rows, _flat(info, task_ids, dims[2]))
    return out.reshape(info.batch_size, rows.shape[0] // info.batch_size, out.shape[1]), 0


@_op("mymyr::is_goal", mutates_args=())
def is_goal(table: int, states: Tensor, task_ids: Optional[Tensor] = None, goal_pos: Optional[Tensor] = None,
            goal_neg: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
    """Whether rows satisfy their goals, and their status (see the module docstring)."""
    return goals_of(HOLDS, lookup(table), states, task_ids, goal_pos, goal_neg)


@_op("mymyr::num_unsatisfied_goals", mutates_args=())
def num_unsatisfied_goals(table: int, states: Tensor, task_ids: Optional[Tensor] = None,
                          goal_pos: Optional[Tensor] = None,
                          goal_neg: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
    """The goal counts of rows, and their status (see the module docstring)."""
    return goals_of(COUNT, lookup(table), states, task_ids, goal_pos, goal_neg)


@_op("mymyr::row_status", mutates_args=())
def row_status(table: int, states: Tensor, task_ids: Optional[Tensor] = None, goal_pos: Optional[Tensor] = None,
               goal_neg: Optional[Tensor] = None) -> Tensor:
    """Why rows have no value (see the module docstring)."""
    return goals_of(STATUS, lookup(table), states, task_ids, goal_pos, goal_neg)[0]


GOAL_OPS = (is_goal, num_unsatisfied_goals, row_status)


def _check_actions(table: Any, states: Tensor, schema: Tensor, binding: Tensor, task_ids: Optional[Tensor],
                   parent: Optional[Tensor]) -> None:
    """Raises for arguments of a call over actions with the wrong types, shapes and devices."""
    info = _rl_rows.row_info(table)
    if states.dtype != torch.int64 or states.ndim != 2 or states.shape[1] < info.numeric_words:
        raise ValueError(f"mymyr: action_costs: the states must be an int64 tensor [N, W + {info.numeric_words}] of atom "
                         f"words and the table's numeric words, not {states.dtype} {list(states.shape)}")
    if task_ids is not None:
        _task_ids(task_ids, states.shape[0], states.device)
    elif info.instances > 1 and states.shape[0]:
        raise ValueError(f"mymyr: action_costs: a batch over {info.instances} instances needs task ids")
    for name, x in (("schema", schema), ("binding", binding), ("parent", parent)):
        if x is None:
            continue
        if not isinstance(x, Tensor) or x.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"mymyr: action_costs: '{name}' must be an int32 tensor")
        if x.device != states.device:
            raise ValueError(f"mymyr: action_costs: '{name}' must be on the device of the states, {states.device}, not "
                             f"on {x.device}")
    _action_shapes(tuple(schema.shape), tuple(binding.shape), None if parent is None else tuple(parent.shape))
    if parent is None and schema.shape[0] != states.shape[0]:
        raise ValueError(f"mymyr: action_costs: without parent=, the actions have one row per state, not "
                         f"{schema.shape[0]} for {states.shape[0]} states")


def costs_of(table: Any, states: Tensor, schema: Tensor, binding: Tensor, task_ids: Optional[Tensor],
             parent: Optional[Tensor]) -> Tensor:
    """``mymyr::action_costs`` of the table itself."""
    if not states.is_cuda:
        return _host_action_costs(table, states, schema, binding, task_ids, parent)
    from mymyr._core import _cuda

    _check_actions(table, states, schema, binding, task_ids, parent)
    out = torch.empty(schema.shape, dtype=torch.float32, device=states.device)
    count = out.numel()
    if not count:
        return out

    def int32(x: Optional[Tensor]) -> Optional[Tensor]:
        if x is None:
            return None
        return (x.clamp(-1, 0x7FFFFFFF).to(torch.int32) if x.dtype == torch.int64 else x).contiguous()

    states = states.contiguous()
    if task_ids is not None:
        if task_ids.dtype == torch.int64:
            task_ids = task_ids.clamp(-1, _rl_rows.row_info(table).instances)
        task_ids = task_ids.to(torch.int32).contiguous()
    schema, binding, parent = int32(schema), int32(binding), int32(parent)
    given = (0 if t is None else t.data_ptr() for t in (states, task_ids, parent, schema, binding))
    _cuda._action_costs_ptrs(table, states.device.index, _stream(states), states.shape[0], states.shape[1], *given,
                             count, binding.shape[-1], out.data_ptr())
    return out


@_op("mymyr::action_costs", mutates_args=())
def action_costs(table: int, states: Tensor, schema: Tensor, binding: Tensor, task_ids: Optional[Tensor] = None,
                 parent: Optional[Tensor] = None) -> Tensor:
    """The costs of actions (see the module docstring)."""
    return costs_of(lookup(table), states, schema, binding, task_ids, parent)


@action_costs.register_fake
def _(table: int, states: Tensor, schema: Tensor, binding: Tensor, task_ids: Optional[Tensor] = None,
      parent: Optional[Tensor] = None) -> Tensor:
    _check_actions(lookup(table), states, schema, binding, task_ids, parent)
    return states.new_empty(schema.shape, dtype=torch.float32)


@action_costs.register_vmap
def _(info: Any, in_dims: tuple, table: int, states: Tensor, schema: Tensor, binding: Tensor,
      task_ids: Optional[Tensor] = None, parent: Optional[Tensor] = None) -> tuple[Tensor, int]:
    arrays = (states, schema, binding, task_ids, parent)
    dims = (*in_dims[1:], None, None)[:5]
    calls = [action_costs(table, *(x if x is None or d is None else x.select(d, i) for x, d in zip(arrays, dims)))
             for i in range(info.batch_size)]
    return torch.stack(calls), 0


def heuristic_on_device(native: Any, states: Tensor, task_ids: Optional[Tensor], goal_pos: Optional[Tensor],
                        goal_neg: Optional[Tensor]) -> tuple[Tensor, Tensor]:
    """(value, status) of ``mymyr::row_heuristic`` on CUDA tensors, of the native heuristic itself."""
    from mymyr._core import _cuda

    table = native.table
    _check_goals(HOLDS, table, states, task_ids, goal_pos, goal_neg, "RowHeuristic")
    n, device = states.shape[0], states.device
    value = torch.empty((n,), dtype=torch.float32, device=device)
    status = torch.empty((n,), dtype=torch.uint8, device=device)
    if not n:
        return value, status
    states = states.contiguous()
    if task_ids is not None:
        if task_ids.dtype == torch.int64:
            task_ids = task_ids.clamp(-1, _rl_rows.row_info(table).instances)
        task_ids = task_ids.to(torch.int32).contiguous()
    pos, neg = (None if m is None else m.contiguous() for m in (goal_pos, goal_neg))
    stream = _stream(states)
    need = _cuda._row_heuristic_scratch(native, device.index, stream, n, pos is not None)
    scratch = torch.empty(((need + 7) // 8,), dtype=torch.int64, device=device)
    given = (0 if t is None else t.data_ptr() for t in (states, task_ids, pos, neg))
    mask_rows, mask_words = (1, -1) if pos is None else pos.shape  # -1: the goals of the instances
    _cuda._row_heuristic_ptrs(native, device.index, stream, n, states.shape[1], *given, mask_rows, mask_words,
                              value.data_ptr(), status.data_ptr(), scratch.data_ptr(), need)
    return value, status


@_op("mymyr::row_heuristic", mutates_args=())
def row_heuristic(heuristic: int, states: Tensor, task_ids: Optional[Tensor] = None, goal_pos: Optional[Tensor] = None,
                  goal_neg: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
    """The heuristic values of rows, and their status (see the module docstring)."""
    if states.is_cuda:
        return heuristic_on_device(lookup(heuristic), states, task_ids, goal_pos, goal_neg)
    masks = None if goal_pos is None and goal_neg is None else (goal_pos, goal_neg)
    return lookup(heuristic)(states, task_ids, masks, False)


@row_heuristic.register_fake
def _(heuristic: int, states: Tensor, task_ids: Optional[Tensor] = None, goal_pos: Optional[Tensor] = None,
      goal_neg: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
    _check_goals(HOLDS, lookup(heuristic).table, states, task_ids, goal_pos, goal_neg, "RowHeuristic")
    n = states.shape[0]
    return states.new_empty((n,), dtype=torch.float32), states.new_empty((n,), dtype=torch.uint8)


@row_heuristic.register_vmap
def _(info: Any, in_dims: tuple, heuristic: int, states: Tensor, task_ids: Optional[Tensor] = None,
      goal_pos: Optional[Tensor] = None, goal_neg: Optional[Tensor] = None) -> tuple[Any, Any]:
    dims = (*in_dims, *(None,) * 5)
    n = states.shape[1 if dims[1] == 0 else 0]
    masks = _mapped_masks(info, n, goal_pos, dims[3], goal_neg, dims[4])
    out = row_heuristic(heuristic, _flat(info, states, dims[1]), _flat(info, task_ids, dims[2]), *(m for m, _ in masks))
    return tuple(t.reshape(info.batch_size, n) for t in out), (0, 0)


def _register_goals(what: int) -> None:
    """The fake implementation and the vmap rule of a goal op."""
    op = GOAL_OPS[what]

    @op.register_fake
    def _(table: int, states: Tensor, task_ids: Optional[Tensor] = None, goal_pos: Optional[Tensor] = None,
          goal_neg: Optional[Tensor] = None) -> Any:
        _check_goals(what, lookup(table), states, task_ids, goal_pos, goal_neg)
        status = states.new_empty((states.shape[0],), dtype=torch.uint8)
        return status if what == STATUS else (states.new_empty((states.shape[0],), dtype=_GOAL_DTYPES[what]), status)

    @op.register_vmap
    def _(info: Any, in_dims: tuple, table: int, states: Tensor, task_ids: Optional[Tensor] = None,
          goal_pos: Optional[Tensor] = None, goal_neg: Optional[Tensor] = None) -> tuple[Any, Any]:
        dims = (*in_dims, *(None,) * 5)
        n = states.shape[1 if dims[1] == 0 else 0]
        masks = _mapped_masks(info, n, goal_pos, dims[3], goal_neg, dims[4])
        out = op(table, _flat(info, states, dims[1]), _flat(info, task_ids, dims[2]), *(m for m, _ in masks))
        if what == STATUS:
            return out.reshape(info.batch_size, n), 0
        return tuple(t.reshape(info.batch_size, n) for t in out), (0, 0)


for _what in (HOLDS, COUNT, STATUS):
    _register_goals(_what)
