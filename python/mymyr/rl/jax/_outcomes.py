""":func:`mymyr.rl.outcomes` and :func:`mymyr.rl.outcome_mean` on JAX arrays: pure jnp functions that run under
``jax.jit``, ``jax.vmap`` and ``lax.scan``."""

import threading
import weakref
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .._outcomes import OutcomeRows, check_shapes, check_task_ids, determinizations
from ._expand import _device_of, where_its_arrays_are

_uploaded: "weakref.WeakKeyDictionary[Any, dict[Any, tuple]]" = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _tables(table: Any, *arrays: Any) -> tuple:
    """The outcome tables for a call on ``arrays``: constants if one of them is traced, else the arrays that the call's
    device keeps."""

    def upload() -> tuple:
        found = determinizations(table)
        dtypes = (np.int64, np.int64, np.float64, np.int64)
        return tuple(jnp.asarray(a.astype(jax.dtypes.canonicalize_dtype(d))) for a, d in zip(found, dtypes))

    if any(isinstance(a, jax.core.Tracer) for a in arrays):
        return upload()
    key = (_device_of(None), jax.config.jax_enable_x64)
    with _lock:
        held = _uploaded.setdefault(table, {}).get(key)
    if held is None:
        held = upload()
        if isinstance(held[0], jax.core.Tracer):
            return held
        with _lock:
            held = _uploaded.setdefault(table, {}).setdefault(key, held)
    return held


@where_its_arrays_are
def outcomes(table: Any, parent: Any, schema: Any, binding: Any, offsets: Any,
             task_ids: Optional[Any] = None) -> OutcomeRows:
    """The JAX form of ``mymyr.rl._outcomes.host_outcomes``."""
    for name, x in (("parent", parent), ("schema", schema), ("binding", binding), ("offsets", offsets),
                    ("task_ids", task_ids)):
        if x is not None and not jnp.issubdtype(x.dtype, jnp.integer):
            raise TypeError(f"mymyr: outcomes: '{name}' must be an int32 array, not {x.dtype}")
    check_shapes(parent, schema, binding, offsets, task_ids)
    found = determinizations(table)
    check_task_ids(found, task_ids is not None)
    t, n, width = parent.shape[0], offsets.shape[0] - 1, found.action.shape[1]
    integer = jax.dtypes.canonicalize_dtype(np.int64)
    largest = np.iinfo(integer).max
    if (n + 1) * width > largest:
        raise ValueError(f"mymyr: outcomes: {n} states of {width} schemas do not fit the keys of {integer} integers: "
                         "expand fewer states at once, or enable jax_enable_x64")
    instances, actions, probabilities, counts = _tables(table, parent, schema, binding, offsets, task_ids)
    slots = jnp.arange(t, dtype=integer)
    parent, schema = parent.astype(integer), schema.astype(integer)
    held = (slots < offsets[-1]) & (parent >= 0) & (parent < n) & (schema >= 0) & (schema < width)
    key = jnp.where(held, parent * width + schema, largest)
    state = jnp.where(held, parent, 0)
    column = jnp.where(held, schema, 0)
    known, kind = held, jnp.zeros_like(parent)
    if task_ids is not None:
        # a batch without states has no rows of successors: an entry for its padding rows to read
        instance = jnp.concatenate((task_ids.astype(integer), jnp.zeros(1, integer)))[state]
        known = held & (instance >= 0) & (instance < instances.shape[0])
        kind = instances[jnp.where(known, instance, 0)]
    action = actions[kind, column]
    known = known & (action >= 0)
    target = state * width + action
    row = jnp.searchsorted(key, target).astype(integer) + slots - jnp.searchsorted(key, key).astype(integer)
    row = jnp.clip(row, 0, max(t - 1, 0))
    aligned = known & (key[row] == target) & (binding[row] == binding).all(axis=1)
    number = jax.ops.segment_sum(jnp.ones(t, integer), jnp.where(aligned, row, t), num_segments=t + 1)
    complete = aligned & (number[row] == counts[kind, column])
    nothing = jnp.where(known, jnp.nan, 0.0).astype(probabilities.dtype)
    probability = jnp.where(complete, probabilities[kind, column], nothing)
    return OutcomeRows(jnp.where(aligned, row, -1), probability, known & (action == column))


@where_its_arrays_are
def outcome_mean(value: Any, action_row: Any, probability: Any, is_action: Any) -> Any:
    rows = value.shape[0]
    dtype = jnp.result_type(value.dtype, jnp.float32)
    wide = jax.dtypes.canonicalize_dtype(np.float64)
    valid = (action_row >= 0) & ~jnp.isnan(probability)
    weighted = jnp.where(valid, value.astype(wide), 0.0) * jnp.where(valid, probability, 0.0).astype(wide)
    total = jax.ops.segment_sum(weighted, jnp.where(valid, action_row, rows), num_segments=rows + 1)[:rows]
    out = jnp.where(jnp.isnan(probability), jnp.nan, total)
    return jnp.where(is_action, out, -jnp.inf).astype(dtype)
