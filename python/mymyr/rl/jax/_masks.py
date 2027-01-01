"""Action masks without an expansion in JAX: :func:`mymyr.rl.applicable_schemas`, ``applicable_objects`` and
``is_applicable`` as calls of the FFI targets ``mymyr_action_masks`` and ``mymyr_action_masks_sync``, which run under
``jit``, ``vmap`` and ``scan``."""

import functools
import operator
import threading
import weakref
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr._core import _rl_rows_jax

from .._ops import host_array, is_probabilistic
from . import _ffi
from ._expand import _cuda_index, _place_of, where_its_arrays_are

__all__ = ["applicable_objects", "applicable_schemas", "is_applicable"]

_SCHEMAS, _OBJECTS, _APPLICABLE = 0, 1, 2
_NO_IDS = np.zeros((0,), np.int32)

_lock = threading.Lock()


class _Masks:
    """The action masks of a table, registered for the FFI targets, and the calls over them. The calls live as long as
    the table, and with them what they have compiled."""

    def __init__(self, table: Any) -> None:
        self.native = _rl_rows_jax.ActionMasks(table)
        self._calls: dict[tuple[int, int, int], Callable[..., Any]] = {}

    def call(self, kind: int, depth: int, columns: int) -> Callable[..., Any]:
        key = (kind, depth, columns)
        run = self._calls.get(key)
        return run if run is not None else self._calls.setdefault(key, _mask_call(self.native, *key))


_registered: "weakref.WeakKeyDictionary[Any, _Masks]" = weakref.WeakKeyDictionary()


def _rows_of(call: str, masks: _Masks, states: Any, task_ids: Any) -> tuple[Any, Any]:
    """The checked rows and task ids of a mask call, those of the functions of rows."""
    from ._rows import _rows_and_ids  # (it imports mymyr.encoding.jax, which imports this package)

    return _rows_and_ids(call, masks.native, states, task_ids)


def _refuse_cuda(table: Any, states: Any) -> None:
    """The device masks do not run probabilistic tasks. A traced call cannot know its device: there the CUDA target
    raises when it runs."""
    if is_probabilistic(table):
        place = _place_of((states,))
        if place is not None and _cuda_index(place) is not None:
            raise ValueError("mymyr: the task is probabilistic and the CUDA backend does not run it: pass rows in host "
                             "memory (the masks are those of the actions), or a table of task.determinized()")


def _masks_of(table: Any) -> _Masks:
    """The registered masks of a table, one per table while it lives."""
    _ffi.register()
    with _lock:
        x = _registered.get(table)
        if x is None:
            x = _registered[table] = _Masks(table)
    return x


def _mask_call(native: Any, kind: int, depth: int, columns: int) -> Callable[..., Any]:
    """The call of an FFI target over the masks of a table: (mask, status) of the rows ``states`` (uint32 [N, 2 RW])
    with the task ids ``ids`` (int32 [N], or [0]: a table of one), the schemas ``schema`` (int32 [N] or [0]) and the labels
    (int32 [N, L] or [0, 0])."""
    target = "mymyr_action_masks_sync" if native.host else "mymyr_action_masks"
    attributes = {"handle": np.int64(native.handle), "kind": np.int64(kind), "depth": np.int64(depth)}

    def call(views: int, *arrays: Any) -> tuple[Any, Any]:
        rows = arrays[0].shape[0]
        results = [jax.ShapeDtypeStruct((rows,) if kind == _APPLICABLE else (rows, columns), jnp.bool_),
                   jax.ShapeDtypeStruct((), jnp.int32)]
        if views:
            results.append(jax.ShapeDtypeStruct((rows, 2 * views), jnp.uint32))
        # contiguous row-major buffers (major-to-minor axis orders)
        out = _ffi.ffi_call(target, results, input_layouts=[tuple(range(a.ndim)) for a in arrays],
                               output_layouts=[tuple(range(len(r.shape))) for r in results],
                               vmap_method="sequential")(*arrays, **attributes)
        return out[0], out[1]

    def run(*arrays: Any) -> tuple[Any, Any]:
        words = native.applicable_view_words if kind == _APPLICABLE else native.view_words
        scratch = 0 if native.host or not _ffi.on_cuda() else words
        if not scratch:
            return call(0, *arrays)
        return jax.lax.platform_dependent(*arrays, cpu=functools.partial(call, 0),
                                          cuda=functools.partial(call, scratch))

    return jax.jit(run, inline=True)


def _int32(x: Any, name: str) -> Any:
    """``x``, integers, as int32; a value beyond int32 stays outside every schema and instance."""
    if not isinstance(x, jax.Array):
        x = host_array(x, name)
    if not jnp.issubdtype(x.dtype, jnp.integer):
        raise TypeError(f"mymyr: '{name}' must hold integers, not {x.dtype}")
    if x.dtype.itemsize > 4 or x.dtype == np.uint32:
        x = x.clip(0 if jnp.issubdtype(x.dtype, jnp.unsignedinteger) else -1, 0x7FFFFFFF)
    return jnp.asarray(x if x.dtype == np.int32 else x.astype(np.int32))


def _schemas(schema: Any, rows: int) -> Any:
    """``schema``, an int or int32 [N], as int32 [N]."""
    if schema is None:
        raise TypeError("mymyr: schema must be an int or an int32 array [N]")
    schema = _int32(schema, "schema")
    if schema.ndim == 0:
        return jnp.full((rows,), schema, jnp.int32)
    if schema.shape != (rows,):
        raise ValueError(f"mymyr: 'schema' must have shape [{rows}], not {list(schema.shape)}")
    return schema


def _labels(x: Any, name: str, rows: int) -> Any:
    x = _int32(x, name)
    if x.ndim != 2 or x.shape[0] != rows:
        raise ValueError(f"mymyr: '{name}' must have shape [{rows}, L], not {list(x.shape)}")
    return x


def _zero(shape: tuple) -> tuple[Any, Any]:
    return jnp.zeros(shape, jnp.bool_), jnp.zeros((), jnp.int32)


@where_its_arrays_are
def applicable_schemas(table: Any, states: Any, task_ids: Optional[Any] = None) -> tuple[Any, Any]:
    """``(mask, status)``: :func:`mymyr.rl.applicable_schemas` (bool [N, S]) of rows ``states`` (uint32
    [N, 2 row_words], as an environment's observation holds them) of the instances ``task_ids`` (int32 [N]; None over a table of one), and
    an int32 status scalar.

    Under ``jit``, ``vmap`` and ``scan`` too. On a CUDA device the call waits for nothing and compiles into command
    buffers: instead of raising, inputs that the host functions refuse set bits of ``status`` (1: a task id outside the
    table; 2: a row sets atom slots its instance does not have; 4: rows with fewer atom words than an instance's; 8:
    ``depth`` not below a selected schema's arity; 16: a binding narrower than a selected schema's arity; 128: an
    applicable action's successor has a numeric value that is not an int32, i32 storage), and the mask rows they concern
    are unspecified. The kernels run tables without axioms whose schemas have at most 16 parameters and, over numeric
    tables, states of at most 64 words, numeric instances of at most 512 objects and no schema on the CPU fallback; over
    other tables the rows are copied to the host and computed there, which waits and raises. On the CPU these are the
    host functions (status 0)."""
    masks = _masks_of(table)
    states, ids = _rows_of("applicable_schemas", masks, states, task_ids)
    _refuse_cuda(table, states)
    rows, columns = states.shape[0], masks.native.num_schemas
    if not rows:
        return _zero((0, columns))
    run = masks.call(_SCHEMAS, 0, columns)
    return run(states, _NO_IDS if ids is None else ids, _NO_IDS, jnp.zeros((0, 0), jnp.int32))


@where_its_arrays_are
def applicable_objects(table: Any, states: Any, schema: Any, prefix: Optional[Any], depth: int,
                       task_ids: Optional[Any] = None, num_objects: Optional[int] = None) -> tuple[Any, Any]:
    """``(mask, status)``: :func:`mymyr.rl.applicable_objects` (bool [N, O]), the objects that extend ``prefix`` (int32
    [N, >= depth]; None at depth 0) of ``schema`` (an int or int32 [N]) at ``depth`` to an applicable action.
    ``num_objects``: O (default: the table's maximum object count). ``depth`` and ``num_objects`` are Python ints,
    static under ``jit``. Rows, task ids and status as in :func:`applicable_schemas`."""
    masks = _masks_of(table)
    states, ids = _rows_of("applicable_objects", masks, states, task_ids)
    _refuse_cuda(table, states)
    rows, depth = states.shape[0], operator.index(depth)
    columns = masks.native.max_objects if num_objects is None else operator.index(num_objects)
    if columns < masks.native.max_objects:
        raise ValueError("mymyr: parameter_masks: num_objects is below the suite's maximum")
    schema = _schemas(schema, rows)
    prefix = jnp.zeros((rows, 0), jnp.int32) if prefix is None else _labels(prefix, "prefix", rows)
    if depth < 0 or prefix.shape[1] < depth:
        raise ValueError("mymyr: parameter_masks: prefix needs at least depth columns")
    if not rows:
        return _zero((0, columns))
    return masks.call(_OBJECTS, depth, columns)(states, _NO_IDS if ids is None else ids, schema, prefix)


@where_its_arrays_are
def is_applicable(table: Any, states: Any, schema: Any, binding: Any,
                  task_ids: Optional[Any] = None) -> tuple[Any, Any]:
    """``(mask, status)``: :func:`mymyr.rl.is_applicable` (bool [N]) of the labels ``schema`` (an int or int32 [N]) and
    ``binding`` (int32 [N, L]). Rows, task ids and status as in :func:`applicable_schemas`."""
    masks = _masks_of(table)
    states, ids = _rows_of("is_applicable", masks, states, task_ids)
    _refuse_cuda(table, states)
    rows = states.shape[0]
    schema, binding = _schemas(schema, rows), _labels(binding, "binding", rows)
    if not rows:
        return _zero((0,))
    return masks.call(_APPLICABLE, 0, 1)(states, _NO_IDS if ids is None else ids, schema, binding)
