""":func:`mymyr.rl.outcomes` and :func:`mymyr.rl.outcome_mean` on torch tensors.

The custom op ``mymyr::outcomes(table, parent, schema, binding, offsets, task_ids)`` gives the three tensors of
:class:`mymyr.rl.OutcomeRows` for the table or suite with the handle ``table`` (:func:`register`). The first use of a
table on a CUDA device uploads its outcomes, which waits; later uses run on torch's current stream, wait for nothing and
capture into CUDA graphs. It traces under ``torch.compile``."""

from typing import Any, Optional

import torch
from torch import Tensor

from mymyr._tables import device_tables

from .._outcomes import OutcomeRows, check_shapes, check_task_ids, determinizations
from ._ops import _op, lookup
from ._rows import handle, plain
from ._segments import _reduce, _single

__all__ = ["outcomes"]


def outcomes(table: int, parent: Tensor, schema: Tensor, binding: Tensor, offsets: Tensor,
             task_ids: Optional[Tensor] = None) -> OutcomeRows:
    """:func:`mymyr.rl.outcomes` for the arrays of :func:`expand_flat`, whose table handle ``table`` is::

        succ, parent, schema, binding, goal, offsets, *_ = expand_flat(table, states, task_ids, capacity)
        o = mymyr.rl.torch.outcomes(table, parent, schema, binding, offsets, task_ids)
    """
    return OutcomeRows(*outcomes_op(table, parent, schema, binding, offsets, task_ids))


def of_table(table: Any, parent: Tensor, schema: Tensor, binding: Tensor, offsets: Tensor,
             task_ids: Optional[Tensor]) -> OutcomeRows:
    """:func:`mymyr.rl.outcomes` of tensors over the table itself."""
    if plain(parent, schema, binding, offsets, task_ids):
        return OutcomeRows(*_compute(table, parent, schema, binding, offsets, task_ids))
    return outcomes(handle(table), parent, schema, binding, offsets, task_ids)


def _check(table: Any, parent: Tensor, schema: Tensor, binding: Tensor, offsets: Tensor,
           task_ids: Optional[Tensor]) -> None:
    named = {"parent": parent, "schema": schema, "binding": binding, "offsets": offsets, "task_ids": task_ids}
    for name, x in named.items():
        if x is None:
            continue
        if x.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"mymyr: outcomes: '{name}' must be an int32 tensor, not {x.dtype}")
        if x.device != parent.device:
            raise ValueError(f"mymyr: outcomes: '{name}' must be on the device of 'parent', {parent.device}, not on "
                             f"{x.device}")
    check_shapes(parent, schema, binding, offsets, task_ids)
    check_task_ids(determinizations(table), task_ids is not None)


def _compute(table: Any, parent: Tensor, schema: Tensor, binding: Tensor, offsets: Tensor,
             task_ids: Optional[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    """The torch form of ``mymyr.rl._outcomes.host_outcomes``."""
    _check(table, parent, schema, binding, offsets, task_ids)
    found = determinizations(table)
    instances, actions, probabilities, counts = device_tables(
        table, "rl.outcomes", lambda: tuple(a.copy() for a in found), parent)
    t, n, width = parent.shape[0], offsets.shape[0] - 1, found.action.shape[1]
    slots = torch.arange(t, device=parent.device)
    parent, schema = parent.long(), schema.long()
    end = offsets[-1]
    held = (slots < end) & (parent >= 0) & (parent < n) & (schema >= 0) & (schema < width)
    key = torch.where(held, parent * width + schema, torch.iinfo(torch.int64).max)
    state = torch.where(held, parent, 0)
    column = torch.where(held, schema, 0)
    known, kind = held, torch.zeros_like(parent)
    if task_ids is not None:
        # a batch without states has no rows of successors: an entry for its padding rows to read
        instance = torch.cat((task_ids.long(), task_ids.new_zeros(1, dtype=torch.int64)))[state]
        known = held & (instance >= 0) & (instance < instances.shape[0])
        kind = instances[torch.where(known, instance, 0)]
    action = actions[kind, column]
    known = known & (action >= 0)
    target = state * width + action
    row = torch.searchsorted(key, target) + slots - torch.searchsorted(key, key)
    row = row.clamp(min=0).clamp(max=max(t - 1, 0)) if t else row
    aligned = known & (key[row] == target) & (binding[row] == binding).all(dim=1)
    # the rows of no action go to a slot of their own
    number = torch.zeros(t + 1, dtype=torch.int64, device=parent.device)
    number = number.index_add(0, torch.where(aligned, row, t), torch.ones_like(parent))
    complete = aligned & (number[row] == counts[kind, column])
    nothing = torch.where(known, torch.nan, 0.0).to(torch.float64)
    probability = torch.where(complete, probabilities[kind, column], nothing)
    return torch.where(aligned, row, -1), probability, known & (action == column)


@_op("mymyr::outcomes", mutates_args=())
def outcomes_op(table: int, parent: Tensor, schema: Tensor, binding: Tensor, offsets: Tensor,
                task_ids: Optional[Tensor] = None) -> tuple[Tensor, Tensor, Tensor]:
    """The tensors of ``mymyr.rl.OutcomeRows`` (see the module docstring)."""
    return _compute(lookup(table), parent, schema, binding, offsets, task_ids)


@outcomes_op.register_fake
def _(table: int, parent: Tensor, schema: Tensor, binding: Tensor, offsets: Tensor,
      task_ids: Optional[Tensor] = None) -> tuple[Tensor, Tensor, Tensor]:
    _check(lookup(table), parent, schema, binding, offsets, task_ids)
    return (parent.new_empty(parent.shape, dtype=torch.int64), parent.new_empty(parent.shape, dtype=torch.float64),
            parent.new_empty(parent.shape, dtype=torch.bool))


def outcome_mean(value: Tensor, action_row: Tensor, probability: Tensor, is_action: Tensor) -> Tensor:
    rows = value.shape[0]
    dtype = _single(value[:0]).dtype
    valid = (action_row >= 0) & ~probability.isnan()
    weighted = torch.where(valid, value.to(torch.float64), 0.0) * torch.where(valid, probability, 0.0)
    # by sorting, so that the sums have one order on every device: a scatter on CUDA has none
    key, order = torch.where(valid, action_row, rows).sort(stable=True)
    offsets = torch.searchsorted(key, torch.arange(rows + 2, device=value.device))
    total = _reduce(weighted[order], "sum", offsets)[:rows]
    out = torch.where(probability.isnan(), torch.nan, total)
    return torch.where(is_action, out, -torch.inf).to(dtype)
