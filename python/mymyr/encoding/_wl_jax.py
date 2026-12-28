"""The refinement of mymyr.encoding.wl on the arrays of a ``JaxFlatBatch``: the XLA FFI targets ``mymyr_wl_refine`` and
``mymyr_wl_stable``, which run the refinement of the host on the CPU and the kernels of the device on CUDA, on XLA's
stream and in XLA's memory.

The shapes of the results and of the scratch follow from those of the batch, and how much of it is live is read where
the arrays are, so that the calls can be part of ``jax.jit``, ``lax.scan`` and ``jax.vmap``, and of a command buffer on
CUDA. A rule is an attribute of the call: a compiled function has the rules of its trace."""

import operator
from collections.abc import Iterable
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr._core import _encoding_wl as _core
from mymyr._waits import host_wait, to_numpy
from mymyr.encoding import _wl_call
from mymyr.encoding import jax as _jax
from mymyr.encoding._metadata import _where_it_is
from mymyr.encoding._wl_call import Call, Rule
from mymyr.rl.jax import _ffi
from mymyr.rl.jax._expand import live_count

__all__ = ["colors", "place", "read", "refine", "require_one", "stable"]

_handle = _wl_call.Handles(lambda rule: _core.register_rule(rule.native))


def _stacked(batch: Any) -> bool:
    """Whether ``lax.scan`` or ``jax.vmap`` stacked batches into it."""
    return batch._arrays["num_objects"].ndim != 1


def require_one(batch: Any) -> None:
    """Refuses stacked batches for a hierarchy."""
    if _stacked(batch):
        raise ValueError("mymyr: wl: the batch is one that lax.scan or jax.vmap stacked: give hierarchy a list of its "
                         "batches, [jax.tree_util.tree_map(lambda array: array[i], batch) for i in range(...)]")


def _results(call: Call, extents: tuple) -> tuple:
    """The shapes and dtypes of the results of a target in their order: the colours as uint32 halves, for ``stable``
    round and settled, then the two words of the status."""
    rows = () if call.stable else (call.rounds + 1,)
    colors = (((*rows, extent, 2), jnp.uint32) for extent in extents)
    more = ((extents[:1], jnp.int32), (extents[:1], jnp.uint8)) if call.stable else ()
    return (*colors, *more, ((2, 2), jnp.uint32))


def _run(rule: Rule, call: Call, batch: Any, entities: bool, tuples: bool, threads: int, graphs: Any = None) -> tuple:
    """The results of the call, with the colours of the ``entities`` and of the ``tuples`` if they are asked for.
    ``graphs``: uint8 [G], the graphs whose stable colours are."""
    _ffi.register()
    if _stacked(batch):
        raise ValueError("mymyr: wl: the batch is one that lax.scan or jax.vmap stacked: call refine or stable for "
                         "each batch of it, with jax.vmap(lambda batch: ...)")
    layout = rule.layout
    if layout.index == "int64" and not jax.config.read("jax_enable_x64"):
        raise ValueError("mymyr: wl: the batch has index_dtype='int64', which needs 64-bit JAX arrays: enable "
                         "jax_enable_x64")
    none = jnp.zeros((0,), jnp.uint32)
    live = none if batch._graphs is None else jnp.stack(
        [live_count(batch._graphs, batch._arrays["num_objects"].shape[0]).astype(jnp.uint32), jnp.uint32(0)])
    # (the rule reads the two rows of edge_index one after the other)
    operands = [*(batch._arrays[name].reshape(-1) if name == "edge_index" else batch._arrays[name]
                  for name, _ in rule.arrays), live, none if batch._sizes is None else batch._sizes]
    if call.stable:
        operands.append(jnp.zeros((0,), jnp.uint8) if graphs is None else graphs)
    capacity = _wl_call.entities_of(batch, layout)
    extents = rule.extents(operands, capacity)
    results = _results(call, (extents[0], extents[1] if entities else 0, extents[2] if tuples else 0))
    scratch = None
    if _jax._encoding_jax.has_cuda() and _jax._cuda_device() is not None:
        sizes = [(0, operands[i].size) for i in range(len(rule.arrays))]
        scratch = _core.scratch_bytes(rule.native, call.request(tuples), sizes, extents) + 255
    attributes = (("entities", entities), ("entity_capacity", capacity), ("handle", _handle(rule)), ("k", call.k),
                  ("max_entities", call.max_entities), ("oblivious", call.oblivious), ("rounds", call.rounds),
                  ("threads", operator.index(threads)), ("tuples", tuples))
    return _jax._target_call(f"mymyr_wl_{'stable' if call.stable else 'refine'}", tuple(operands), results, scratch,
                             attributes)


def _refuse_large(batch: Any, status: Any, call: Call) -> None:
    """Raises for a graph above the limit of the entities, as the call on a host batch does. Only an eager call on a
    batch encoded without capacities does, which reads the status unless none of its graphs can be too large. Any other
    call leaves it to the status."""
    if batch._sizes is not None or isinstance(status, jax.core.Tracer) or not _wl_call.may_be_too_large(
            call, _wl_call.entities_of(batch, batch._layout)):
        return
    bits, word = _words(to_numpy(f"encoding.wl.{'stable' if call.stable else 'refine'}",
                                 "whether max_entities admits the graphs of an exact batch", status)).tolist()
    if bits & _wl_call.TOO_LARGE:
        raise _wl_call.too_large(call, word)


def _words(halves: np.ndarray) -> np.ndarray:
    """The uint64 words [...] of their uint32 halves [..., 2]."""
    return _jax._packed_words(halves)


def _call(batch: Any, is_stable: bool, k: Any, variant: Any, ignore: Iterable[str], neighbors: Any, rounds: Any,
          max_rounds: Any, max_entities: Any, threads: Any) -> tuple[Rule, Call]:
    return _wl_call.checked(batch._layout, is_stable, k, variant, ignore, neighbors, rounds, max_rounds, max_entities,
                            threads)


@_where_it_is
def refine(batch: Any, rounds: Any, k: Any, variant: Any, ignore: Iterable[str], neighbors: Any, tuples: bool,
           max_entities: Any, threads: Any) -> tuple:
    """``mymyr.encoding.wl.refine`` of a ``JaxFlatBatch``: graph, entity, tuple or None, and status."""
    rule, call = _call(batch, False, k, variant, ignore, neighbors, rounds, None, max_entities, threads)
    graph, entity, tuple_, status = _run(rule, call, batch, True, tuples, threads)
    _refuse_large(batch, status, call)
    return graph, entity, tuple_ if tuples else None, status[0, 0]


@_where_it_is
def stable(batch: Any, k: Any, variant: Any, ignore: Iterable[str], neighbors: Any, tuples: bool, max_rounds: Any,
           max_entities: Any, threads: Any) -> tuple:
    """``mymyr.encoding.wl.stable`` of a ``JaxFlatBatch``: graph, entity, tuple or None, round and status."""
    rule, call = _call(batch, True, k, variant, ignore, neighbors, 0, max_rounds, max_entities, threads)
    graph, entity, tuple_, round_, _, status = _run(rule, call, batch, True, tuples, threads)
    _refuse_large(batch, status, call)
    return graph, entity, tuple_ if tuples else None, round_, status[0, 0]


# ------------------------------------------------------------------------------------------------ for hierarchies


@_where_it_is
def place(batch: Any) -> Any:
    """An array without elements that is where the colours of the batch are computed. Of a batch of NumPy arrays
    (``jax.device_get``) that is JAX's default device, and in a function that ``jax.jit`` traces it is an array of the
    trace, also for a batch that the function closes over."""
    return jnp.zeros((0,), jnp.uint32)


def read(what: str, arrays: dict[str, Any], extents: dict[str, int]) -> dict[str, np.ndarray]:
    """The entries in use of arrays of a batch, on the host, for a hierarchy; ``what`` they are there."""
    host_wait(_wl_call.HIERARCHY, what, *arrays.values())
    return {name: _wl_call.cut(name, np.asarray(array), extents) for name, array in arrays.items()}


@_where_it_is
def colors(batch: Any, rule: Rule, call: Call, kind: str, node: Optional[np.ndarray], graphs: Optional[np.ndarray],
           threads: Any) -> tuple:
    """The colours of a call on the host: of the graphs, of the entities or tuples ``node`` (``kind``) or None, for
    ``stable`` round and settled, and the two words of the status. ``graphs``: a uint8 mask of the live graphs."""
    asked = None
    if graphs is not None:
        mask = np.zeros(len(batch._arrays["num_objects"]), np.uint8)
        mask[: len(graphs)] = graphs
        # (the arrays of a batch that jax.device_get copied are NumPy's: None is JAX's default device, as for them)
        asked = jax.device_put(mask, getattr(batch._arrays["num_objects"], "sharding", None))
    out = _run(rule, call, batch, kind == "entity", kind == "tuple", threads, asked)
    host_wait(_wl_call.HIERARCHY, "the colours of the items", out[0])
    own = None if node is None else _words(np.asarray(out[1 if kind == "entity" else 2])[..., node, :])
    return _words(np.asarray(out[0])), own, [np.asarray(x) for x in out[3:-1]], _words(np.asarray(out[-1]))
