"""The refinement of mymyr.encoding.wl on the torch tensors of a batch, in CUDA or CPU memory: the rules that the ops
know by a handle, the ops ``mymyr::wl_refine`` and ``mymyr::wl_stable`` with their fakes, and the calls of
``mymyr.encoding.wl`` on a ``DeviceFlatBatch``.

A call enqueues a fixed sequence of kernels on torch's current stream. It reads how much of a batch is live on the
device and sizes its results and its scratch by the shapes, so that it waits for nothing and can be captured in a CUDA
graph and traced by torch.compile. The first call of a rule on a device uploads the rule, a few KB."""

import threading
from collections.abc import Iterable
from typing import Any, NamedTuple, Optional

import torch
from torch import Tensor

from mymyr._core import _encoding_wl as _core
from mymyr._waits import host_wait
from mymyr.encoding._device import DeviceFlatBatch
from mymyr.rl.torch._ops import _op, _stream, lookup, register

__all__ = ["refine", "stable", "wl_refine", "wl_stable"]

_DTYPES = {"uint8": torch.uint8, "int32": torch.int32, "int64": torch.int64, "float32": torch.float32,
           "float64": torch.float64}
_TOO_LARGE = 1  # the status bit of a graph above the limit of the entities


# ------------------------------------------------------------------------------------------------ rules


class _Rule:
    """How the graphs of the batches of a schema are read: the names to ignore and the kind of neighbours. The ops know
    it by its handle, which holds it for good, as the uploaded copies of it are."""

    __slots__ = ("__weakref__", "native", "layout", "arrays", "at")

    def __init__(self, layout: Any, ignore: tuple, neighbors: Any):
        self.native = _core.Rule(layout.schema, ignore, neighbors)
        self.layout = layout
        self.arrays = tuple(self.native.arrays)  # (name, dtype) of the arrays that a call takes
        self.at = {name: i for i, (name, _) in enumerate(self.arrays)}

    def extents(self, arrays: list, entities: Any) -> tuple:
        """The graphs, entities and tuples of the results for the arrays of a batch."""
        graphs = arrays[self.at["num_objects"]].shape[0]
        if self.layout.emits_relations:
            return (graphs, entities,
                    arrays[self.at["relation_args"]].shape[0] + graphs * self.layout.argumentless_relations)
        return graphs, entities, arrays[self.at["node_label"]].shape[0] - entities


_lock = threading.Lock()
_rules: dict[tuple, int] = {}


def _rule(layout: Any, ignore: Any, neighbors: Any) -> int:
    """The handle of a rule: one for each schema, set of names and kind of neighbours."""
    key = (layout, ignore, neighbors)
    try:
        handle = _rules.get(key)
    except TypeError:  # a name that is no string
        handle = None
    if handle is not None:
        return handle
    rule = _Rule(layout, ignore, neighbors)  # raises for names and neighbours that are none
    same = (layout, tuple(sorted(set(ignore))), neighbors)
    with _lock:
        handle = _rules.get(same)
        if handle is None:
            handle = _rules[same] = register(rule)
        _rules[key] = handle
        return handle


class _Call(NamedTuple):
    """The checked options of a call. ``max_entities`` 0: the default of the level."""

    rule: int
    arrays: tuple[str, ...]
    k: int
    oblivious: bool
    rounds: int
    max_entities: int


def _checked(layout: Any, stable: bool, k: Any, variant: Any, ignore: Any, neighbors: Any, rounds: Any,
             max_rounds: Any, max_entities: Any, threads: Any) -> _Call:
    handle = _rule(layout, ignore, neighbors)
    rule = lookup(handle)
    _, k, oblivious, rounds, max_entities, _ = rule.native.request(
        stable, k=k, variant=variant, rounds=rounds, max_rounds=max_rounds, max_entities=max_entities, threads=threads)
    return _Call(handle, tuple(name for name, _ in rule.arrays), k, oblivious, rounds, max_entities)


# What torch.compiler.assume_constant_result sets, which would import the compiler: a trace calls the function with the
# schema and the options that it was given, and keeps the result.
_checked._dynamo_marked_constant = True  # type: ignore[attr-defined]


# ------------------------------------------------------------------------------------------------ ops


def _given(rule: _Rule, arrays: list, entities: int) -> tuple[list, list]:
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


def _run(rule: _Rule, request: tuple, arrays: list, entities: int, threads: int,
         graphs: Optional[Tensor] = None) -> list[Tensor]:
    """The results of a call: graph, entity, tuple, for the stable colours round and settled, and the status."""
    given, (live, sizes) = _given(rule, arrays, entities)
    stable, _, _, rounds, _, tuples = request
    extents = rule.extents(given, entities)
    device = given[0].device
    if graphs is not None:
        if graphs.dtype not in (torch.uint8, torch.bool) or tuple(graphs.shape) != extents[:1] or (
                graphs.device != device):
            raise ValueError(f"mymyr: wl: graphs is a uint8 or bool mask of {extents[0]} graphs on {device}, not "
                             f"{graphs.dtype} {list(graphs.shape)} on {graphs.device}")
        graphs = graphs.contiguous()
    results = _results(given[0], stable, rounds, extents, tuples)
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


def _results(like: Tensor, stable: bool, rounds: Any, extents: tuple, tuples: bool) -> list[Tensor]:
    """Room for the results of a call, on the device of ``like`` (or fakes of it)."""
    graphs, entities, count = extents
    rows = () if stable else (rounds + 1,)
    colors = [like.new_empty((*rows, extent), dtype=torch.int64)
              for extent in (graphs, entities, count if tuples else 0)]
    rest = [like.new_empty((graphs,), dtype=dtype) for dtype in (torch.int32, torch.uint8)] if stable else []
    return [*colors, *rest, like.new_empty((2,), dtype=torch.int64)]


@_op("mymyr::wl_refine", mutates_args=())
def wl_refine(rule: int, arrays: list[Optional[Tensor]], rounds: int, k: int, oblivious: bool, max_entities: int,
              entities: int, tuples: bool = True, threads: int = 1) -> list[Tensor]:
    """``mymyr::wl_refine``: the colours of a batch after 0 to ``rounds`` rounds of level ``k``, as
    ``mymyr.encoding.wl.refine`` gives them, on CPU or CUDA tensors. ``rule``: the handle of a rule; ``arrays``: the
    arrays of the batch that the rule names, then the live graphs (int64 [1]) and the size words (int64) or None;
    ``entities``: the extent of the entities; ``max_entities`` 0: the default of the level. Returns graph [rounds + 1,
    G], entity [rounds + 1, E], tuple [rounds + 1, T] (no columns with ``tuples=False``) and status, all int64: the
    status bits and, for a graph above ``max_entities``, which gets no colours, its number and size as ``graph << 32 |
    entities``, those of the first one, or -1. A CUDA call waits for nothing."""
    return _run(lookup(rule), (False, k, oblivious, rounds, max_entities, tuples), arrays, entities, threads)


@wl_refine.register_fake
def _(rule, arrays, rounds, k, oblivious, max_entities, entities, tuples=True, threads=1):
    extents = lookup(rule).extents(arrays, entities)
    return _results(arrays[0], False, rounds, extents, tuples)


@_op("mymyr::wl_stable", mutates_args=())
def wl_stable(rule: int, arrays: list[Optional[Tensor]], k: int, oblivious: bool, max_rounds: int, max_entities: int,
              entities: int, tuples: bool = True, threads: int = 1, graphs: Optional[Tensor] = None) -> list[Tensor]:
    """``mymyr::wl_stable``: the stable colours of level ``k``, as ``mymyr.encoding.wl.stable`` gives them; the
    arguments are those of ``mymyr::wl_refine``. ``max_rounds``: the most rounds of a step; ``graphs``: a mask of the
    graphs whose colours are asked for (uint8 or bool [G]; the others have the colours 0 and the round -1). Returns
    graph [G], entity [E], tuple [T], round int32 [G], settled uint8 [G] (whether the graph's entities all differ, so
    that no later step tells more of it) and status."""
    return _run(lookup(rule), (True, k, oblivious, max_rounds, max_entities, tuples), arrays, entities, threads, graphs)


@wl_stable.register_fake
def _(rule, arrays, k, oblivious, max_rounds, max_entities, entities, tuples=True, threads=1, graphs=None):
    extents = lookup(rule).extents(arrays, entities)
    return _results(arrays[0], True, 0, extents, tuples)


# ------------------------------------------------------------------------------------------------ batches


def _entities(batch: DeviceFlatBatch) -> Any:
    """The extent of the entities of the results."""
    if batch._layout.entity_arrays:
        return batch._arrays["entity_role"].shape[0]
    if batch._entity_capacity is None:
        raise ValueError("mymyr: wl: the batch does not say how many entities it has: give "
                         "DeviceFlatBatch.from_arrays the entity_capacity= of the call that encoded it")
    return batch._entity_capacity


def _arrays(batch: DeviceFlatBatch, call: _Call) -> list:
    live = batch._device_graphs
    return [*(batch._arrays.get(name) for name in call.arrays), None if live is None else live.to(torch.int64),
            batch._sizes]


def _refuse_large(batch: DeviceFlatBatch, name: str, status: Tensor, call: _Call, stable: bool, entities: Any) -> None:
    """Raises for a graph above the limit of the entities, as the call on a host batch does: a batch encoded without
    capacities has waited for its sizes, and this waits once more unless none of its graphs can be too large. Any other
    call leaves it to the status."""
    if call.k == 1 or batch._sizes is not None or torch.compiler.is_compiling() or type(status) is not Tensor:
        return
    limit = _core.entity_limit(call.k, call.k, call.max_entities)
    if entities <= limit or (status.is_cuda and torch.cuda.is_current_stream_capturing()):
        return
    host_wait(f"encoding.wl.{name}", "whether max_entities admits the graphs of an exact batch", status)
    bits, word = status.tolist()
    if bits & _TOO_LARGE:
        graph, count = word >> 32, word & 0xFFFFFFFF
        below = _core.entity_limit(2, call.k, call.max_entities)
        level, limit = (2, below) if stable and count > below else (call.k, limit)
        raise ValueError(f"mymyr: wl: graph {graph} has {count} entities, k={level} takes graphs of up to {limit}: "
                         "take a smaller k, leave relations out with ignore=, or raise max_entities=")


def refine(batch: DeviceFlatBatch, rounds: Any, k: Any, variant: Any, ignore: Iterable[str], neighbors: Any,
           tuples: Any, max_entities: Any, threads: Any) -> tuple:
    """``mymyr.encoding.wl.refine`` of a batch of tensors: graph, entity, tuple or None, and status."""
    call = _checked(batch._layout, False, k, variant, ignore, neighbors, rounds, None, max_entities, threads)
    entities = _entities(batch)
    graph, entity, tuple_, status = wl_refine(call.rule, _arrays(batch, call), call.rounds, call.k, call.oblivious,
                                              call.max_entities, entities, bool(tuples), threads)
    _refuse_large(batch, "refine", status, call, False, entities)
    return graph, entity, tuple_ if tuples else None, status[0]


def stable(batch: DeviceFlatBatch, k: Any, variant: Any, ignore: Iterable[str], neighbors: Any, tuples: Any,
           max_rounds: Any, max_entities: Any, threads: Any) -> tuple:
    """``mymyr.encoding.wl.stable`` of a batch of tensors: graph, entity, tuple or None, round and status."""
    call = _checked(batch._layout, True, k, variant, ignore, neighbors, 0, max_rounds, max_entities, threads)
    entities = _entities(batch)
    graph, entity, tuple_, round_, _, status = wl_stable(call.rule, _arrays(batch, call), call.k, call.oblivious,
                                                         call.rounds, call.max_entities, entities, bool(tuples),
                                                         threads)
    _refuse_large(batch, "stable", status, call, True, entities)
    return graph, entity, tuple_ if tuples else None, round_, status[0]
