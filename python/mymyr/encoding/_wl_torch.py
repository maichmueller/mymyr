"""The refinement of mymyr.encoding.wl on the torch tensors of a batch, in CUDA or CPU memory: the rules that the ops
know by a handle, the ops ``mymyr::wl_refine`` and ``mymyr::wl_stable`` with their fakes, and the calls of
``mymyr.encoding.wl`` on a ``DeviceFlatBatch``.

A call enqueues a fixed sequence of kernels on torch's current stream. It reads how much of a batch is live on the
device and sizes its results and its scratch by the shapes, so that it waits for nothing and can be captured in a CUDA
graph and traced by torch.compile. The first call of a rule on a device uploads the rule, a few KB."""

import operator
from collections.abc import Iterable
from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor

from mymyr._core import _encoding_wl as _core
from mymyr._waits import capturing_on, host_wait, to_device
from mymyr.encoding import _wl_call
from mymyr.encoding._device import DeviceFlatBatch
from mymyr.encoding._wl_call import Call, Rule, entities_of
from mymyr.rl._ops import unwrapped
from mymyr.rl.torch._ops import _op, _stream, lookup, register

__all__ = ["colors", "read", "refine", "require_one", "stable", "wl_refine", "wl_stable"]

_DTYPES = {"uint8": torch.uint8, "int32": torch.int32, "int64": torch.int64, "float32": torch.float32,
           "float64": torch.float64}

_handle = _wl_call.Handles(register)


def _checked(layout: Any, stable: bool, k: Any, variant: Any, ignore: Any, neighbors: Any, rounds: Any,
             max_rounds: Any, max_entities: Any, threads: Any) -> tuple[int, tuple[str, ...], Call]:
    """The handle of the rule of a call, the names of the arrays that the rule takes, and the options."""
    rule, call = _wl_call.checked(layout, stable, k, variant, ignore, neighbors, rounds, max_rounds, max_entities,
                                  threads)
    return _handle(rule), tuple(name for name, _ in rule.arrays), call


# What torch.compiler.assume_constant_result sets, which would import the compiler: a trace calls the function with the
# schema and the options that it was given, and keeps the result.
_checked._dynamo_marked_constant = True  # type: ignore[attr-defined]


def _int(value: Any) -> Any:
    """An int option as the constant that `_checked` takes. A trace of torch.compile has an int argument of the compiled
    function unread, and reads it here: another value of it is then compiled anew."""
    return operator.index(value) if type(value) is int else value


# ------------------------------------------------------------------------------------------------ ops


def _given(rule: Rule, arrays: list, entities: int) -> tuple[list, list]:
    """The arrays that the rule names and the counts (the live graphs and the size words, None where there are none)."""
    names = [name for name, _ in rule.arrays]
    if len(arrays) != len(names) + 2:
        raise ValueError(f"mymyr: wl: the rule takes the {len(names)} arrays {', '.join(names)}, then the live graphs "
                         f"and the size words of a batch, not {len(arrays)}")
    first = arrays[0]
    held = []
    for (name, dtype), array in zip((*rule.arrays, ("device_graphs", "int64"), ("device_sizes", "int64")), arrays,
                                    strict=True):
        optional = len(held) >= len(names)
        if array is None and optional:
            held.append(None)
            continue
        if array is None or first is None:
            raise ValueError(f"mymyr: wl: the batch has no {name if array is None else names[0]}")
        if array.dtype != _DTYPES[dtype] or array.device != first.device:
            raise ValueError(f"mymyr: wl: {name} is {dtype} on {first.device}, not {array.dtype} on {array.device}")
        if optional and array.numel() < (1 if name == "device_graphs" else 6):
            raise ValueError(f"mymyr: wl: {name} has {array.numel()} words")
        held.append(array.contiguous())
    role = rule.at.get("entity_role")
    if role is not None and held[role].shape[0] != entities:
        raise ValueError(f"mymyr: wl: entity_role has {held[role].shape[0]} entries for {entities} entities")
    return held[:-2], held[-2:]


def _run(rule: Rule, request: tuple, arrays: list, entity_capacity: int, entities: bool, threads: int,
         graphs: Optional[Tensor] = None) -> list[Tensor]:
    """The results of a call: graph, entity, tuple, for the stable colours round and settled, and the status."""
    given, (live, sizes) = _given(rule, arrays, entity_capacity)
    stable, _, _, rounds, _, tuples = request
    extents = rule.extents(given, entity_capacity)
    device = given[0].device
    if graphs is not None:
        if graphs.dtype not in (torch.uint8, torch.bool) or tuple(graphs.shape) != extents[:1] or (
                graphs.device != device):
            raise ValueError(f"mymyr: wl: graphs is a uint8 or bool mask of {extents[0]} graphs on {device}, not "
                             f"{graphs.dtype} {list(graphs.shape)} on {graphs.device}")
        graphs = graphs.contiguous()
    results = _results(given[0], stable, rounds, extents, entities, tuples)
    pointers = [(a.data_ptr(), a.numel()) for a in given]
    counts = tuple(0 if a is None else a.data_ptr() for a in (live, sizes, graphs))
    written = [r.data_ptr() for r in results]
    addresses = tuple(written) if stable else (*written[:3], 0, 0, written[-1])
    if device.type != "cuda":
        rule.native.run(request, pointers, extents, counts, addresses, threads)
        return results
    size = _core.scratch_bytes(rule.native, request, pointers, extents)
    scratch = torch.empty(size + 256, dtype=torch.uint8, device=device)
    _core.enqueue(rule.native, request, pointers, extents, counts, addresses, (scratch.data_ptr() + 255) // 256 * 256,
                  size, device.index, _stream(device))
    return results


def _results(like: Tensor, stable: bool, rounds: Any, extents: tuple, entities: bool, tuples: bool) -> list[Tensor]:
    """Room for the results of a call, on the device of ``like`` (or fakes of it): colours that are not asked for have
    no columns, and no address."""
    graphs = extents[0]
    rows = () if stable else (rounds + 1,)
    colors = [like.new_empty((*rows, extent if asked else 0), dtype=torch.int64)
              for extent, asked in zip(extents, (True, entities, tuples), strict=True)]
    rest = [like.new_empty((graphs,), dtype=dtype) for dtype in (torch.int32, torch.uint8)] if stable else []
    return [*colors, *rest, like.new_empty((2,), dtype=torch.int64)]


@_op("mymyr::wl_refine", mutates_args=())
def wl_refine(rule: int, arrays: list[Optional[Tensor]], rounds: int, k: int, oblivious: bool, max_entities: int,
              entity_capacity: int, entities: bool = True, tuples: bool = True, threads: int = 1) -> list[Tensor]:
    """``mymyr::wl_refine``: the colours of a batch after 0 to ``rounds`` rounds of level ``k``, as
    ``mymyr.encoding.wl.refine`` gives them, on CPU or CUDA tensors. ``rule``: the handle of a rule; ``arrays``: the
    arrays of the batch that the rule names, then the live graphs (int64 [1]) and the size words (int64) or None;
    ``entity_capacity``: the extent E of the entities; ``max_entities`` 0: the default of the level. Returns graph
    [rounds + 1, G], entity [rounds + 1, E], tuple [rounds + 1, T] (no columns with ``entities=False`` and
    ``tuples=False``) and status, all int64: the status bits and, for a graph above ``max_entities``, which gets no
    colours, its number and size as ``graph << 32 | entities``, those of the first one, or -1. A CUDA call waits for
    nothing."""
    return _run(lookup(rule), (False, k, oblivious, rounds, max_entities, tuples), arrays, entity_capacity, entities,
                threads)


@wl_refine.register_fake
def _(rule, arrays, rounds, k, oblivious, max_entities, entity_capacity, entities=True, tuples=True, threads=1):
    extents = lookup(rule).extents(arrays, entity_capacity)
    return _results(arrays[0], False, rounds, extents, entities, tuples)


@_op("mymyr::wl_stable", mutates_args=())
def wl_stable(rule: int, arrays: list[Optional[Tensor]], k: int, oblivious: bool, max_rounds: int, max_entities: int,
              entity_capacity: int, entities: bool = True, tuples: bool = True, threads: int = 1,
              graphs: Optional[Tensor] = None) -> list[Tensor]:
    """``mymyr::wl_stable``: the stable colours of level ``k``, as ``mymyr.encoding.wl.stable`` gives them; the
    arguments are those of ``mymyr::wl_refine``. ``max_rounds``: the most rounds of a step; ``graphs``: a mask of the
    graphs whose colours are asked for (uint8 or bool [G]; the others have the colours 0 and the round -1). Returns
    graph [G], entity [E], tuple [T], round int32 [G], settled uint8 [G] (whether the graph's entities all differ, so
    that no later step tells more of it) and status."""
    return _run(lookup(rule), (True, k, oblivious, max_rounds, max_entities, tuples), arrays, entity_capacity, entities,
                threads, graphs)


@wl_stable.register_fake
def _(rule, arrays, k, oblivious, max_rounds, max_entities, entity_capacity, entities=True, tuples=True, threads=1,
      graphs=None):
    extents = lookup(rule).extents(arrays, entity_capacity)
    return _results(arrays[0], True, 0, extents, entities, tuples)


# ------------------------------------------------------------------------------------------------ batches


def _arrays(batch: DeviceFlatBatch, names: tuple[str, ...]) -> list:
    live = batch._device_graphs
    return [*(batch._arrays.get(name) for name in names), None if live is None else live.to(torch.int64), batch._sizes]


def _refuse_large(batch: DeviceFlatBatch, status: Tensor, call: Call, entities: Any) -> None:
    """Raises for a graph above the limit of the entities, as the call on a host batch does: a batch encoded without
    capacities has waited for its sizes, and this waits once more unless none of its graphs can be too large. Any other
    call leaves it to the status."""
    if call.k == 1 or batch._sizes is not None or torch.compiler.is_compiling():
        return
    if type(status) is not Tensor or unwrapped(status) is not status:  # of a trace, without memory to read
        return
    if not _wl_call.may_be_too_large(call, entities) or (
            status.is_cuda and capturing_on(status.device)):
        return
    host_wait(f"encoding.wl.{'stable' if call.stable else 'refine'}",
              "whether max_entities admits the graphs of an exact batch", status)
    bits, word = status.tolist()
    if bits & _wl_call.TOO_LARGE:
        raise _wl_call.too_large(call, word)


def refine(batch: DeviceFlatBatch, rounds: Any, k: Any, variant: Any, ignore: Iterable[str], neighbors: Any,
           tuples: bool, max_entities: Any, threads: Any) -> tuple:
    """``mymyr.encoding.wl.refine`` of a batch of tensors: graph, entity, tuple or None, and status."""
    rule, names, call = _checked(batch._layout, False, _int(k), variant, ignore, neighbors, _int(rounds), None,
                                 _int(max_entities), _int(threads))
    entities = entities_of(batch, batch._layout)
    graph, entity, tuple_, status = wl_refine(rule, _arrays(batch, names), call.rounds, call.k, call.oblivious,
                                              call.max_entities, entities, True, tuples, threads)
    _refuse_large(batch, status, call, entities)
    return graph, entity, tuple_ if tuples else None, status[0]


def stable(batch: DeviceFlatBatch, k: Any, variant: Any, ignore: Iterable[str], neighbors: Any, tuples: bool,
           max_rounds: Any, max_entities: Any, threads: Any) -> tuple:
    """``mymyr.encoding.wl.stable`` of a batch of tensors: graph, entity, tuple or None, round and status."""
    rule, names, call = _checked(batch._layout, True, _int(k), variant, ignore, neighbors, 0, _int(max_rounds),
                                 _int(max_entities), _int(threads))
    entities = entities_of(batch, batch._layout)
    graph, entity, tuple_, round_, _, status = wl_stable(rule, _arrays(batch, names), call.k, call.oblivious,
                                                         call.rounds, call.max_entities, entities, True, tuples,
                                                         threads)
    _refuse_large(batch, status, call, entities)
    return graph, entity, tuple_ if tuples else None, round_, status[0]


# ------------------------------------------------------------------------------------------------ for hierarchies


def require_one(batch: DeviceFlatBatch) -> None:
    """Every batch of tensors is one batch."""


def read(what: str, arrays: dict[str, Tensor], extents: dict[str, int]) -> dict[str, np.ndarray]:
    """The entries in use of arrays of a batch, on the host, for a hierarchy; ``what`` they are there."""
    host_wait(_wl_call.HIERARCHY, what, *arrays.values())
    return {name: _wl_call.cut(name, array, extents).cpu().numpy() for name, array in arrays.items()}


def colors(batch: DeviceFlatBatch, rule: Rule, call: Call, kind: str, node: Optional[np.ndarray],
           graphs: Optional[np.ndarray], threads: Any) -> tuple:
    """The colours of a call on the host: of the graphs, of the entities or tuples ``node`` (``kind``) or None, for
    ``stable`` round and settled, and the two words of the status. ``graphs``: a uint8 mask of the live graphs."""
    device, entities = batch.device, entities_of(batch, batch._layout)
    arrays = _arrays(batch, tuple(name for name, _ in rule.arrays))
    asked = None if graphs is None else torch.zeros(len(batch._arrays["num_objects"]), dtype=torch.uint8, device=device)
    if asked is not None:
        asked[: len(graphs)] = to_device(_wl_call.HIERARCHY, "the graphs to refine", graphs, device)
    own = kind == "entity", kind == "tuple"
    if call.stable:
        out = wl_stable(_handle(rule), arrays, call.k, call.oblivious, call.rounds, call.max_entities, entities, *own,
                        threads, asked)
    else:
        out = wl_refine(_handle(rule), arrays, call.rounds, call.k, call.oblivious, call.max_entities, entities, *own,
                        threads)
    of = None
    if node is not None:
        at = to_device(_wl_call.HIERARCHY, "the items", node.astype(np.int64), device)
        of = out[1 if kind == "entity" else 2].index_select(-1, at)
    host_wait(_wl_call.HIERARCHY, "the colours of the items", out[0])
    graph, of, *more, status = (None if x is None else x.cpu().numpy() for x in (out[0], of, *out[3:]))
    return graph.view(np.uint64), None if of is None else of.view(np.uint64), more, status
