"""The arrays of the instances and the numeric values of state rows as torch custom ops: ``mymyr::instance_rows`` and
``mymyr::numeric_values``, what the row functions of :mod:`mymyr.rl` run on CUDA tensors and in compiled code.

- ``mymyr::instance_rows(table, what, task_ids)``: row i is an array of instance ``task_ids[i]`` of the table with the
  handle ``table`` (:func:`register`): ``what`` 0 its initial state (int64 [N, W + NN]), 1 and 2 the masks of its
  goal's positive and negative atoms (int64 [N, W]), 3 its number of objects, 4 its domain, 5 its number of numeric
  slots and 6 its atom words (int32 [N]).
- ``mymyr::numeric_values(table, states, task_ids)``: the numeric values of the rows (float64 [N, S]), NaN past the
  numeric slots of a row's instance.

``task_ids`` is int32 or int64 [N] on the device of the result. On the CPU the ops are the host functions: a task id -1
is a padding row, whose values are 0 (-1 for a domain, NaN for numeric values), and other invalid rows raise. On a CUDA
device every row with an id outside the table is such a row, as is one of ``numeric_values`` with fewer atom words than
its instance has. The first use of a table on a device uploads its arrays, which waits; later uses run on torch's
current stream and wait for nothing, so they capture into CUDA graphs. The ops trace under ``torch.compile`` and map
under ``torch.func.vmap``: the mapped axis becomes more rows."""

from typing import Any, Optional

import torch
from torch import Tensor

from mymyr._core import _rl_rows
from mymyr._tables import device_tables

from .._rows import DOMAINS, GOAL_NEG, GOAL_POS, INITIAL_STATES, NUMERIC_SLOTS, OBJECTS, WORDS
from ._ops import _op, _ordinary_state, _ordinary_tensor, lookup, register

__all__ = ["instance_rows", "numeric_values"]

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


# what torch._dynamo.assume_constant_result(handle) does, without the import of torch._dynamo (_batched._mark_static)
handle._dynamo_marked_constant = True  # type: ignore[attr-defined]


def plain(*arguments: Any) -> bool:
    """Whether a call on these arguments runs the implementation itself: nothing traces or transforms it, and the
    tensors among them have memory."""
    return not torch.compiler.is_compiling() and _ordinary_state() and all(
        not isinstance(t, Tensor) or _ordinary_tensor(t) for t in arguments)


def _task_ids(task_ids: Tensor, rows: Optional[int], device: torch.device) -> None:
    if not isinstance(task_ids, Tensor) or task_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("mymyr: 'task_ids' must be an int32 tensor [N]")
    if task_ids.ndim != 1 or (rows is not None and task_ids.shape[0] != rows):
        raise ValueError(f"mymyr: 'task_ids' must have shape [{'N' if rows is None else rows}], not "
                         f"{list(task_ids.shape)}")
    if task_ids.device != device:
        raise ValueError(f"mymyr: 'task_ids' must be on the device of the states, {device}, not on {task_ids.device}")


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


def _flat(info: Any, tensor: Optional[Tensor], dim: Optional[int]) -> Optional[Tensor]:
    """A tensor of a mapped call with the mapped axis as more rows; one that is not mapped is repeated for each."""
    if tensor is None:
        return None
    mapped = tensor.expand(info.batch_size, *tensor.shape) if dim is None else tensor.movedim(dim, 0)
    return mapped.reshape(-1, *mapped.shape[2:])


@numeric_values.register_vmap
def _(info: Any, in_dims: tuple, table: int, states: Tensor, task_ids: Optional[Tensor] = None) -> tuple[Tensor, int]:
    dims = (*in_dims, None, None)
    rows = _flat(info, states, dims[1])
    assert rows is not None
    out = numeric_values(table, rows, _flat(info, task_ids, dims[2]))
    return out.reshape(info.batch_size, -1, out.shape[1]), 0
