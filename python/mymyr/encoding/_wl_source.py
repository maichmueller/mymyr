"""Where the batches of ``mymyr.encoding.wl`` are: the calls for the arrays of a batch, and the batches as ``hierarchy``
reads them, in NumPy. The colours of a batch are computed where its arrays are; of a batch of a framework those that a
hierarchy counts are copied to the host, with the arrays that name its items."""

from __future__ import annotations

import sys
import zlib
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np

from mymyr._core import _encoding
from mymyr._core import _encoding_wl as _core
from mymyr._waits import capturing_on, read_scope
from mymyr.encoding import _wl_call
from mymyr.encoding._device import DeviceFlatBatch
from mymyr.rl._ops import require_memory

__all__ = ["ArraySource", "Colors", "HostSource", "calls_of", "host_batch", "place_of", "read_arrays", "refuse_traced",
           "source_of"]

_ARRAYS = {"torch": "tensors", "jax": "JAX arrays"}


def _bad(message: str) -> ValueError:
    return ValueError(f"mymyr: wl: {message}")


def _framework(batch: Any) -> str | None:
    """The framework of the arrays of a batch: "torch", "jax", or None for a batch in host memory and for what is no
    batch."""
    if isinstance(batch, DeviceFlatBatch):
        return "torch"
    module = sys.modules.get("mymyr.encoding.jax")  # who has a batch of it has imported it
    return "jax" if module is not None and isinstance(batch, module.JaxFlatBatch) else None


def calls_of(batch: Any, pool: Any) -> Any:
    """The module with the calls on the arrays of a framework (_wl_torch, _wl_jax) for a batch of them, else None."""
    framework = _framework(batch)
    if framework is None:
        torch = sys.modules.get("torch")
        if torch is not None and torch.compiler.is_compiling() and isinstance(batch, _encoding.FlatBatch):
            raise _bad("the batch is a FlatBatch, which torch.compile cannot trace: in a compiled function on the CPU "
                       "encode with the op mymyr::encode_flat or mymyr::encode_flat_v2, whose results "
                       "DeviceFlatBatch.from_arrays or from_call makes a batch")
        return None
    if pool is not None:
        raise _bad("pool= computes the colours of batches in host memory, and the batch is one of "
                   f"{_ARRAYS[framework]}: threads= holds for those on the CPU, and a CUDA device needs neither")
    if framework == "torch":
        from mymyr.encoding import _wl_torch

        return _wl_torch
    from mymyr.encoding import _wl_jax

    return _wl_jax


def host_batch(batch: Any) -> Any:
    """The batch if the native functions read it."""
    if isinstance(batch, _encoding.FlatBatch):
        return batch
    name = type(batch).__name__
    if name in ("HGraphView", "DeviceHGraphView"):
        raise TypeError(f"mymyr: wl: the {name} is a view of a batch: pass the batch itself")
    raise TypeError("mymyr: wl: the batch must be a mymyr.encoding.FlatBatch (or a batch of tensors or JAX arrays), "
                    f"not {name}")


def refuse_traced(call: str, *arrays: Any) -> None:
    """Raises where a call that reads its arguments on the host cannot run: while torch.compile traces it, on the CUDA
    tensors of a graph capture, and on the arrays of a function that JAX transforms."""
    torch, jax = sys.modules.get("torch"), sys.modules.get("jax")
    where = None
    on_cuda = [] if torch is None else [a for a in arrays if isinstance(a, torch.Tensor) and a.is_cuda]
    if torch is not None and torch.compiler.is_compiling():
        where = "a function that torch.compile traces"
    elif on_cuda and any(capturing_on(a.device) for a in on_cuda):
        where = "a CUDA graph capture"
    elif jax is not None and any(isinstance(a, jax.core.Tracer) for a in arrays):
        where = "a function that JAX transforms (jax.jit, lax.scan, jax.vmap)"
    if where is not None:
        raise _bad(f"{call} counts classes on the host, and how many there are depends on the colours, so it cannot be "
                   f"part of {where}: take refine or stable there, and call {call} outside")


def place_of(batch: Any) -> Any:
    """For a batch of JAX arrays an empty array where its colours are computed, which the arrays of the batch do not
    always say (``_wl_jax.place``); None for any other batch."""
    if _framework(batch) != "jax":
        return None
    from mymyr.encoding import _wl_jax

    return _wl_jax.place(batch)


def read_arrays(call: str, batch: Any) -> list[Any]:
    """The arrays of a batch of a framework (none of any other one), for a call that reads them on the host: refused
    where it cannot."""
    if _framework(batch) is None:
        return []
    held = {**batch._arrays, "device_graphs": batch.device_graphs, "device_sizes": batch.device_sizes}
    refuse_traced(call, *held.values(), place_of(batch))
    for name, array in held.items():
        require_memory(array, name)
    return list(held.values())


class Colors(NamedTuple):
    """The colours of a call in NumPy: of the graphs ``[.., G]``, of the entities or tuples asked for ``[.., N]`` (None
    for none), and of stable ones ``round`` and ``settled`` ``[G]``, whether all entities of a graph differ."""

    graph: np.ndarray
    own: np.ndarray | None
    round: np.ndarray | None = None
    settled: np.ndarray | None = None


class HostSource:
    """A batch in host memory."""

    def __init__(self, batch: Any) -> None:
        self.batch = host_batch(batch)
        self.schema, self.graphs = batch.schema, batch.num_graphs

    def has(self, name: str) -> bool:
        return name in self.batch.as_dict("numpy")

    def arrays(self, names: Iterable[str]) -> dict[str, np.ndarray]:
        held = self.batch.as_dict("numpy")
        return {name: np.asarray(held[name]) for name in names}

    def structures(self, pairs: Any, slots: np.ndarray, graph: np.ndarray, node: np.ndarray, kind: str,
                   ignore: Any) -> None:
        """Puts the graphs `graph` with their entities or tuples `node` (`kind`) into the slots of the pairs."""
        pairs.read(self.batch, slots, graph, node, kind, ignore)

    def checksum(self) -> int:
        """A checksum of the arrays."""
        return _checksum(self.batch.as_dict("numpy"))

    def _own(self, colors: tuple[Any, ...], node: np.ndarray | None) -> np.ndarray | None:
        return None if node is None else (colors[1] if colors[2] is None else colors[2])[..., node]

    def refine(self, rounds: int, kind: str, node: np.ndarray | None, **call: Any) -> Colors:
        """The colours of level 1 after 0, 1, ..., `rounds` rounds, of the graphs and of the entities or tuples `node`
        (`kind`)."""
        out = _core.refine(self.batch, rounds, 1, entities=kind == "entity", tuples=kind == "tuple", numpy=True, **call)
        return Colors(out[0], self._own(out, node))

    def stable(self, k: int, kind: str, node: np.ndarray | None, **call: Any) -> Colors:
        """The stable colours of level `k`. `graphs`: uint8 [G], the graphs asked for."""
        out = _core.stable(self.batch, k, entities=kind == "entity", tuples=kind == "tuple", numpy=True, **call)
        return Colors(out[0], self._own(out, node), out[3], out[5])


class ArraySource:
    """A batch of a framework's arrays. Its sizes are read once."""

    def __init__(self, batch: Any, calls: Any) -> None:
        held = read_arrays("hierarchy", batch)
        calls.require_one(batch)
        with read_scope(_wl_call.HIERARCHY, "the sizes of a batch", *held):
            sizes = batch.sizes
            if sizes is not None and sizes["overflow"]:
                raise _bad(_overflow(sizes))
            self.graphs = batch.num_graphs
        self.batch, self.calls, self.schema = batch, calls, batch.schema
        self._extents = {} if sizes is None else batch._layout.live(self.graphs, sizes)

    def has(self, name: str) -> bool:
        return name in self.batch._arrays

    def arrays(self, names: Iterable[str]) -> dict[str, np.ndarray]:
        """The entries of the live graphs in arrays of the batch."""
        return self._read("the arrays that name the items", names)

    def _read(self, what: str, names: Iterable[str]) -> dict[str, np.ndarray]:
        return self.calls.read(what, {name: self.batch._arrays[name] for name in names}, self._extents)

    def _copy(self) -> dict[str, Any]:
        """The scalars and arrays of the live graphs as those of a host batch."""
        with read_scope(_wl_call.HIERARCHY, "a copy of a batch", *self.batch._arrays.values()):
            held = self.batch.as_dict("numpy")
        return {name: _wl_call.cut(name, value, self._extents) for name, value in held.items()}

    def structures(self, pairs: Any, slots: np.ndarray, graph: np.ndarray, node: np.ndarray, kind: str,
                   ignore: Any) -> None:
        """What it is for a host batch, over copies of the arrays that a rule of the schema reads."""
        rule = _wl_call.rule_of(self.batch._layout, ignore, "multiset")
        held = self._read("the graphs of the pairs", (name for name, _ in rule.arrays))
        arrays = [np.ascontiguousarray(array) for array in held.values()]
        pairs.read_arrays(rule.native, [(array.ctypes.data, array.size) for array in arrays], self.graphs, slots, graph,
                          node, kind)

    def checksum(self) -> int:
        """A checksum of the arrays, which are copied for it."""
        return _checksum(self._copy())

    def _colors(self, stable: bool, k: int, kind: str, node: np.ndarray | None, *, ignore: Any, neighbors: Any,
                threads: Any, pool: Any, variant: str = "folklore", rounds: int = 0, max_entities: int | None = None,
                graphs: np.ndarray | None = None) -> Colors:
        rule, call = _wl_call.checked(self.batch._layout, stable, k, variant, ignore, neighbors, rounds, None,
                                      max_entities, threads)
        graph, own, more, status = self.calls.colors(self.batch, rule, call, kind, node, graphs, threads)
        bits, word = map(int, status)
        if bits & _wl_call.TOO_LARGE:
            raise _wl_call.too_large(call, word)
        return Colors(graph[..., : self.graphs], own, *(array[: self.graphs] for array in more))

    def refine(self, rounds: int, kind: str, node: np.ndarray | None, **call: Any) -> Colors:
        return self._colors(False, 1, kind, node, rounds=rounds, **call)

    def stable(self, k: int, kind: str, node: np.ndarray | None, **call: Any) -> Colors:
        return self._colors(True, k, kind, node, **call)


def source_of(batch: Any, pool: Any) -> HostSource | ArraySource:
    """The batch as ``hierarchy`` reads it."""
    calls = calls_of(batch, pool)
    return HostSource(batch) if calls is None else ArraySource(batch, calls)


def _checksum(arrays: Mapping[str, Any]) -> int:
    checksum = 0
    for name, array in sorted(arrays.items()):
        array = np.ascontiguousarray(array)
        checksum = zlib.crc32(array.view(np.uint8), zlib.crc32(f"{name}{array.shape}".encode(), checksum))
    return checksum


def _overflow(sizes: Mapping[str, Any]) -> str:
    """Why a batch encoded with capacities has no graphs."""
    if sizes["invalid_input"]:
        return ("a row of the batch was invalid, so its arrays are all zero: encode the rows without capacities for "
                "the error that says why")
    if sizes["index_overflow"]:
        return "the batch overflowed its index type, so its arrays are all zero: encode it with index_dtype='int64'"
    return ("the batch overflowed its capacities, so its arrays are all zero: encode it with the capacities that "
            "batch.sizes names")
