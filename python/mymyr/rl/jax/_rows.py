"""The arrays of the instances and the numeric values of state rows in JAX: what the row functions of :mod:`mymyr.rl`
run on arrays of a GPU and in traces. The tables' arrays are constants of a compiled function, and a device keeps those
that eager calls have used while the table lives. A row with a task id outside the table is a padding row (0; -1 for a
domain, NaN for numeric values), wherever the function runs."""

import threading
import weakref
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr._core import _rl_rows

from .._rows import DOMAINS, NUMERIC_SLOTS, WORDS
from ._expand import _device_of, where_its_arrays_are

__all__ = ["instance_rows", "numeric_values"]

_uploaded: "weakref.WeakKeyDictionary[Any, dict[tuple, jax.Array]]" = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _instances(table: Any, what: int, *arrays: Any) -> jax.Array:
    """The array ``what`` of every instance (mymyr.rl._rows), 64-bit words as uint32 halves, for a call on ``arrays``: a
    constant if one of them is traced, else the array that the call's device keeps."""

    def upload() -> jax.Array:
        values = np.asarray(_rl_rows.instance_rows(table, what, None, "numpy"))
        return jnp.asarray(values.view(np.uint32) if values.dtype == np.uint64 else values)

    if any(isinstance(a, jax.core.Tracer) for a in arrays):
        return upload()
    key = (what, _device_of(None))
    with _lock:
        held = _uploaded.setdefault(table, {}).get(key)
    if held is None:
        held = upload()
        if isinstance(held, jax.core.Tracer):  # arrays of a device in a traced function: a constant of it, too
            return held
        with _lock:
            held = _uploaded.setdefault(table, {}).setdefault(key, held)
    return held


def _check_ids(task_ids: Any, rows: Optional[int] = None) -> None:
    if not jnp.issubdtype(task_ids.dtype, jnp.integer):
        raise TypeError(f"mymyr: 'task_ids' must be an int32 array [N], not {task_ids.dtype}")
    if task_ids.ndim != 1 or (rows is not None and task_ids.shape[0] != rows):
        raise ValueError(f"mymyr: 'task_ids' must have shape [{'N' if rows is None else rows}], not "
                         f"{list(task_ids.shape)}")


@where_its_arrays_are
def instance_rows(table: Any, what: int, task_ids: Any) -> Any:
    """Row i: the array ``what`` of instance ``task_ids[i]``; 0 (-1 for a domain) for an id outside the table."""
    _check_ids(task_ids)
    values = _instances(table, what, task_ids)
    inside = (task_ids >= 0) & (task_ids < values.shape[0])
    rows = values[jnp.clip(task_ids, 0, values.shape[0] - 1)]
    marker = jnp.asarray(-1 if what == DOMAINS else 0, rows.dtype)
    return jnp.where(inside if rows.ndim == 1 else inside[:, None], rows, marker)


def f64_bits_to_f32(low: Any, high: Any) -> Any:
    """The float32 nearest to each float64 with the bits ``high << 32 | low`` (uint32 halves), ties to even, as NumPy
    converts; NaN is 0x7FC00000. In integer arithmetic: JAX has no float64 without ``jax_enable_x64``."""
    u = jnp.uint32
    sign = high & u(0x80000000)
    exponent = ((high >> 20) & u(0x7FF)).astype(jnp.int32) - 896  # that of the float32
    top = ((high & u(0xFFFFF)) << 3) | (low >> 29)  # the 23 upper bits of the fraction
    rest, half = low & u(0x1FFFFFFF), u(0x10000000)
    up = ((rest > half) | ((rest == half) & ((top & 1) == 1))).astype(u)
    normal = (jnp.clip(exponent, 0, 255).astype(u) << 23) + top + up  # a carry moves into the exponent
    # a subnormal float32: the significand shifted right by 1 - exponent (from 25 on, nothing of it is left)
    shift = jnp.clip(1 - exponent, 1, 25).astype(u)
    significand = u(0x800000) | top
    kept, cut, middle = significand >> shift, significand & ((u(1) << shift) - u(1)), u(1) << (shift - u(1))
    subnormal = kept + ((cut > middle) | ((cut == middle) & ((rest != 0) | ((kept & 1) == 1)))).astype(u)
    infinity = u(0x7F800000)
    finite = jnp.where(exponent <= 0, jnp.where(1 - exponent > 25, u(0), subnormal), jnp.minimum(normal, infinity))
    nan = (exponent == 0x7FF - 896) & (((high & u(0xFFFFF)) | low) != 0)
    bits = jnp.where(nan, u(0x7FC00000), jnp.where(exponent >= 255, infinity, finite) | sign)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


@where_its_arrays_are
def numeric_values(table: Any, states: Any, task_ids: Optional[Any]) -> Any:
    """:func:`mymyr.rl.numeric_values` of rows ``states`` (uint32 [N, 2 (W + NN)]): float32 [N, S], float64 with
    ``jax_enable_x64``."""
    info = _rl_rows.row_info(table)
    states = jnp.asarray(states)
    if states.ndim != 2 or states.dtype not in (jnp.uint32, jnp.int32) or states.shape[1] % 2 or (
            states.shape[1] < 2 * info.numeric_words):
        raise ValueError(f"mymyr: numeric_values: the states must be uint32 halves [N, 2 (W + {info.numeric_words})] "
                         f"of atom words and the table's numeric words, not {states.dtype} {list(states.shape)}")
    rows, slots = states.shape[0], info.numeric_slots
    if task_ids is not None:
        task_ids = jnp.asarray(task_ids)
        _check_ids(task_ids, rows)
    elif info.instances > 1 and rows:
        raise ValueError(f"mymyr: numeric_values: a batch over {info.instances} instances needs task ids")
    x64 = jax.config.jax_enable_x64
    dtype = jnp.float64 if x64 else jnp.float32
    if not slots or not rows:
        return jnp.zeros((rows, slots), dtype)
    words = states.shape[1] // 2 - info.numeric_words
    halves = states[:, 2 * words:].astype(jnp.uint32)
    if not info.f64:
        values = jax.lax.bitcast_convert_type(halves[:, :slots], jnp.int32).astype(dtype)
    elif x64:
        values = jax.lax.bitcast_convert_type(halves[:, : 2 * slots].reshape(rows, slots, 2), jnp.float64)
    else:
        values = f64_bits_to_f32(halves[:, : 2 * slots : 2], halves[:, 1 : 2 * slots : 2])
    counts = jnp.where(_instances(table, WORDS, states, task_ids) <= words,
                       _instances(table, NUMERIC_SLOTS, states, task_ids), 0)
    if task_ids is None:
        counts = counts[:1]
    else:
        inside = (task_ids >= 0) & (task_ids < info.instances)
        counts = jnp.where(inside, counts[jnp.clip(task_ids, 0, info.instances - 1)], 0)
    return jnp.where(jnp.arange(slots) < counts[:, None], values, jnp.asarray(jnp.nan, dtype))

