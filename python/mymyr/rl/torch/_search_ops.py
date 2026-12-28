"""The torch custom ops of the searches of a batch (mymyr.rl.torch.BatchSearch), on the CPU and on CUDA.

A search enters an op as a handle of the engine of one domain (a :class:`Bound`) and the list of its arrays: the
searches' blocks of the arrays per search, those per set and the step's scratch, in the engine's order. The ops write
the arrays in place.

- ``mymyr::batch_search_advance(search, arrays, goals)``: closes the finished rounds, expands the next parents and
  collects the batch to value (``goals``: whether the searches were started with goal masks). On a device it waits for
  nothing and captures into CUDA graphs; ``mymyr::batch_search_advance_sync`` is the same step of a table whose
  expansion needs the host, tagged ``cudagraph_unsafe``.
- ``mymyr::batch_search_start(search, arrays, task_ids, states, words, goal_pos, goal_neg)``: the starts of IW
  lookaheads (mymyr.rl.torch.IwLookahead) from tensors on the device, without a wait: ``task_ids`` int32 [B],
  ``states`` int64 [B, W] with ``words`` atom words before the numeric ones, and the goal masks int64 [B, G].
- ``mymyr::batch_search_supply(search, arrays, values, overflow=None)``: the values float32 of the batch; ``overflow``
  (int64 [1], an observation's overflow flags): not zero halts the searches, which then stay as they are.
- ``mymyr::batch_search_paths(search, arrays, node, schema, binding, index, length, replaced)``: the actions to
  ``node`` int32 [B] of each search into ``schema`` and ``index`` int32 [B, T], ``binding`` int32 [B, T, L] and
  ``length`` int32 [B]; ``replaced`` int32 [B, T]: the position of the action that a plan takes instead, else -1.
"""

from typing import Any, List, Optional

import numpy as np
import torch
from torch import Tensor

from ._ops import _op, _stream, _unsafe, lookup

__all__ = ["Bound", "batch_search_advance", "batch_search_advance_sync", "batch_search_paths", "batch_search_start",
           "batch_search_supply"]

DTYPES = {"uint64": torch.int64, "uint32": torch.int32, "int32": torch.int32, "uint8": torch.uint8,
          "float32": torch.float32, "float64": torch.float64}
_VIEWS = {"uint64": np.uint64, "uint32": np.uint32}


class Bound:
    """The engine of one domain's searches and the arrays that it takes: ``specs`` (name, engine dtype, shape) in the
    order of the ops' list."""

    def __init__(self, engine: Any, specs: list, searches: int, pad: int, device: torch.device,
                 per_state: bool) -> None:
        self.engine, self.specs, self.searches, self.pad, self.device = engine, specs, searches, pad, device
        shapes = {name: shape for name, _, shape in specs}
        self.label_width = shapes["binding"][2]
        # the values that a supply takes: one per state of the batch, or one per successor row
        self.values = shapes["batch_states" if per_state else "succ"][0]

    def arrays(self, tensors: list) -> Any:
        """The engine's view of ``tensors``."""
        if len(tensors) != len(self.specs):
            raise ValueError(f"mymyr: BatchSearch: an op takes the {len(self.specs)} arrays of its searches, not "
                             f"{len(tensors)}")
        for t, (name, dtype, shape) in zip(tensors, self.specs):
            if t.dtype != DTYPES[dtype] or t.device != self.device or t.shape != shape or not t.is_contiguous():
                raise ValueError(f"mymyr: BatchSearch: '{name}' must be a contiguous {DTYPES[dtype]} tensor of shape "
                                 f"{list(shape)} on {self.device}, not a {t.dtype} tensor of shape {list(t.shape)} on "
                                 f"{t.device}")
        if self.device.type == "cuda":
            pointers = {name: t.data_ptr() for t, (name, _, _) in zip(tensors, self.specs)}
            return self.engine.arrays(pointers, self.searches, self.pad)
        views = {}
        for t, (name, dtype, _) in zip(tensors, self.specs):
            view = t.numpy()
            views[name] = view.view(_VIEWS[dtype]) if dtype in _VIEWS else view
        return self.engine.arrays(views, self.searches, self.pad)


def _advance(search: int, arrays: list, goals: bool, sync: bool) -> None:
    bound = lookup(search)
    native = bound.arrays(arrays)
    if bound.device.type == "cuda":
        bound.engine.advance(native, goals, sync, _stream(bound.device))
    else:
        bound.engine.advance(native)


@_op("mymyr::batch_search_advance", mutates_args=("arrays",))
def batch_search_advance(search: int, arrays: List[Tensor], goals: bool) -> None:
    """``mymyr::batch_search_advance``: one step's expansion and batch."""
    _advance(search, arrays, goals, False)


@batch_search_advance.register_fake
def _(search, arrays, goals):
    return None


@_op("mymyr::batch_search_advance_sync", mutates_args=("arrays",), tags=_unsafe)
def batch_search_advance_sync(search: int, arrays: List[Tensor], goals: bool) -> None:
    """``mymyr::batch_search_advance_sync``: one step's expansion and batch, waiting for the device."""
    _advance(search, arrays, goals, True)


@batch_search_advance_sync.register_fake
def _(search, arrays, goals):
    return None


@_op("mymyr::batch_search_start", mutates_args=("arrays",))
def batch_search_start(search: int, arrays: List[Tensor], task_ids: Optional[Tensor], states: Optional[Tensor],
                       words: int, goal_pos: Optional[Tensor], goal_neg: Optional[Tensor]) -> None:
    """``mymyr::batch_search_start``: the starts of IW lookaheads from the device's memory."""
    bound = lookup(search)
    if bound.device.type != "cuda":
        raise ValueError("mymyr: IwLookahead: searches on the CPU start from host memory")
    B = bound.searches

    def pointer(name: str, t: Optional[Tensor], dtype: torch.dtype, ndim: int) -> int:
        if t is None:
            return 0
        if t.dtype != dtype or t.device != bound.device or t.dim() != ndim or t.shape[0] != B or not t.is_contiguous():
            raise ValueError(f"mymyr: IwLookahead: '{name}' must be a contiguous {dtype} tensor of {B} rows on "
                             f"{bound.device}")
        return t.data_ptr()

    ids = pointer("task_ids", task_ids, torch.int32, 1)
    rows = pointer("states", states, torch.int64, 2)
    pos = pointer("goal_pos", goal_pos, torch.int64, 2)
    neg = pointer("goal_neg", goal_neg, torch.int64, 2)
    if (goal_pos is None) != (goal_neg is None) or (goal_pos is not None and goal_pos.shape != goal_neg.shape):
        raise ValueError("mymyr: IwLookahead: goals are a pair of masks of one shape")
    native = bound.arrays(arrays)
    bound.engine.start(native, ids, rows, words, pos, neg, 0 if goal_pos is None else goal_pos.shape[1],
                       _stream(bound.device))


@batch_search_start.register_fake
def _(search, arrays, task_ids, states, words, goal_pos, goal_neg):
    return None


@_op("mymyr::batch_search_supply", mutates_args=("arrays",))
def batch_search_supply(search: int, arrays: List[Tensor], values: Tensor, overflow: Optional[Tensor] = None) -> None:
    """``mymyr::batch_search_supply``: the values of the step's batch."""
    bound = lookup(search)
    engine = bound.engine
    rows = bound.values
    if values.dtype != torch.float32 or values.device != bound.device or tuple(values.shape) != (rows,) \
            or not values.is_contiguous():
        raise ValueError(f"mymyr: BatchSearch: the values must be a contiguous float32 tensor of shape [{rows}] on "
                         f"{bound.device}, not a {values.dtype} tensor of shape {list(values.shape)} on "
                         f"{values.device}")
    native = bound.arrays(arrays)
    if bound.device.type == "cuda":
        flags = 0
        if overflow is not None:
            if overflow.dtype != torch.int64 or overflow.device != bound.device or overflow.numel() != 1:
                raise ValueError("mymyr: BatchSearch: overflow must be one int64 word on the searches' device")
            flags = overflow.data_ptr()
        engine.supply(native, values.data_ptr(), flags, _stream(bound.device))
    else:
        engine.supply(native, values.detach().numpy(), overflow is not None and bool(overflow.numpy()[0]))


@batch_search_supply.register_fake
def _(search, arrays, values, overflow=None):
    return None


@_op("mymyr::batch_search_paths", mutates_args=("schema", "binding", "index", "length", "replaced"))
def batch_search_paths(search: int, arrays: List[Tensor], node: Tensor, schema: Tensor, binding: Tensor,
                       index: Tensor, length: Tensor, replaced: Tensor) -> None:
    """``mymyr::batch_search_paths``: the actions to one node of each search."""
    bound = lookup(search)
    native = bound.arrays(arrays)
    B = bound.searches
    steps = schema.shape[1]
    L = binding.shape[2]
    for name, t, shape in (("node", node, (B,)), ("schema", schema, (B, steps)), ("binding", binding, (B, steps, L)),
                           ("index", index, (B, steps)), ("length", length, (B,)), ("replaced", replaced, (B, steps))):
        if t.dtype != torch.int32 or t.device != bound.device or tuple(t.shape) != shape or not t.is_contiguous():
            raise ValueError(f"mymyr: BatchSearch: '{name}' must be a contiguous int32 tensor of shape {list(shape)} "
                             f"on {bound.device}")
    if L != bound.label_width:
        raise ValueError(f"mymyr: BatchSearch: 'binding' must have {bound.label_width} columns")
    if bound.device.type == "cuda":
        bound.engine.paths(native, node.data_ptr(), steps, schema.data_ptr(), binding.data_ptr(), index.data_ptr(),
                           length.data_ptr(), replaced.data_ptr(), _stream(bound.device))
    else:
        bound.engine.paths(native, node.numpy(), schema.numpy(), binding.numpy(), index.numpy(), length.numpy(), steps,
                           replaced.numpy())


@batch_search_paths.register_fake
def _(search, arrays, node, schema, binding, index, length, replaced):
    return None
