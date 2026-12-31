"""The goals and numeric values of state rows and the arrays of their instances in JAX: what the row functions of
:mod:`mymyr.rl` run on arrays of a GPU and in traces. The arrays of the instances are constants of a compiled function,
and a device keeps those that eager calls have used while the table lives. The goals are calls of the FFI target
``mymyr_row_goals``. An invalid row, of a task id outside the table for one, is a padding row (0; -1 for a domain and
for a goal count, NaN for numeric values), wherever the function runs. The step costs of actions are calls of the FFI
target ``mymyr_action_costs``."""

import functools
import threading
import weakref
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr._core import _rl_rows, _rl_rows_jax
from mymyr.encoding.jax import _cuda_devices, _ordinal

from .._ops import host_array
from .._rows import COUNT, DOMAINS, GOAL_NEG, GOAL_POS, NUMERIC_SLOTS, STATUS, WORDS, _action_shapes
from . import _ffi
from ._expand import _device_of, where_its_arrays_are

__all__ = ["action_costs", "goal_masks", "goals", "heuristic", "instance_rows", "numeric_values"]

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
    if not jnp.issubdtype(task_ids.dtype, jnp.integer) or task_ids.dtype.itemsize < 4:  # as in host memory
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


@where_its_arrays_are
def goal_masks(table: Any, task_ids: Any) -> tuple[Any, Any]:
    """:func:`mymyr.rl.goal_masks` of the ids ``task_ids``, read once for both."""
    return instance_rows(table, GOAL_POS, task_ids), instance_rows(table, GOAL_NEG, task_ids)


def _halves(call: str, x: Any, name: str) -> Any:
    """``x``, rows of u64 words as uint64 or int64 [N, W] or as their halves in uint32 or int32 [N, 2 W], low half
    first, as uint32 [N, 2 W]."""
    if not isinstance(x, jax.Array):  # JAX cuts NumPy's 64-bit words without jax_enable_x64
        x = host_array(x, name)
        if x.dtype in (np.uint64, np.int64) and x.ndim == 2:
            x = np.ascontiguousarray(x).view(np.uint32)
        x = jnp.asarray(x)
    if x.ndim == 2 and x.dtype in (jnp.uint64, jnp.int64):
        return jax.lax.bitcast_convert_type(x, jnp.uint32).reshape(x.shape[0], 2 * x.shape[1])
    if x.ndim != 2 or x.dtype not in (jnp.uint32, jnp.int32) or x.shape[1] % 2:
        raise ValueError(f"mymyr: {call}: '{name}' must be uint32 [N, 2 W], the halves of rows of u64 words, not "
                         f"{x.dtype} {list(x.shape)}")
    return x if x.dtype == jnp.uint32 else jax.lax.bitcast_convert_type(x, jnp.uint32)


def _rows_and_ids(call: str, info: Any, states: Any, task_ids: Optional[Any]) -> tuple[Any, Any]:
    """The rows of a call as uint32 halves [N, 2 (W + NN)], and their task ids (int32 [N]) or None."""
    states = _halves(call, states, "states")
    rows = states.shape[0]
    if states.shape[1] < 2 * info.numeric_words:
        raise ValueError(f"mymyr: {call}: the states must be uint32 halves [N, 2 (W + {info.numeric_words})] of atom "
                         f"words and the table's numeric words, not {states.dtype} {list(states.shape)}")
    if task_ids is None:
        if info.instances > 1 and rows:
            raise ValueError(f"mymyr: {call}: a batch over {info.instances} instances needs task ids")
        return states, None
    if not isinstance(task_ids, jax.Array):
        task_ids = host_array(task_ids, "task_ids")
    _check_ids(task_ids, rows)
    if task_ids.dtype.itemsize > 4 or task_ids.dtype == np.uint32:  # an id beyond int32 stays outside the table
        least = 0 if jnp.issubdtype(task_ids.dtype, jnp.unsignedinteger) else -1
        task_ids = task_ids.clip(least, info.instances)
    return states, jnp.asarray(task_ids if task_ids.dtype == np.int32 else task_ids.astype(np.int32))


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
    states, task_ids = _rows_and_ids("numeric_values", info, states, task_ids)
    rows, slots = states.shape[0], info.numeric_slots
    x64 = jax.config.jax_enable_x64
    dtype = jnp.float64 if x64 else jnp.float32
    if not slots or not rows:
        return jnp.zeros((rows, slots), dtype)
    words = states.shape[1] // 2 - info.numeric_words
    halves = states[:, 2 * words:]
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


_GOAL_CALLS = ("is_goal", "num_unsatisfied_goals", "row_status")
# the operands of a call without task ids, and of one without masks
_NO_IDS, _NO_MASK = np.zeros((0,), np.int32), np.zeros((0, 0), np.uint32)


def _goal_call(native: Any, what: int, on_host: bool) -> Callable[..., Any]:
    """The call of an FFI target over the goals of a table: (value, status) of the rows ``states`` (uint32 [N, 2 RW])
    with the task ids ``ids`` (int32 [N], or [0]: a table of one) under the masks ``pos`` and ``neg`` (uint32 [M, 2 GW],
    or [0, 0]: the goals of their instances); ``value`` is empty for the status alone. A mapped axis becomes more rows
    of one call. An eager call is compiled as well, since only a compiled call runs where its arrays are."""
    target = "mymyr_row_goals_sync" if on_host else "mymyr_row_goals"
    value_type = jnp.int32 if what == COUNT else jnp.bool_
    attributes = {"handle": np.int64(native.handle), "what": np.int64(what)}

    def call(scratch: int, *arrays: Any) -> tuple[Any, Any]:
        rows = arrays[0].shape[0]
        results = [jax.ShapeDtypeStruct((0 if what == STATUS else rows,), value_type),
                   jax.ShapeDtypeStruct((rows,), jnp.uint8)]
        if scratch:
            results.append(jax.ShapeDtypeStruct((scratch,), jnp.uint8))
        # contiguous row-major buffers (major-to-minor axis orders)
        out = _ffi.ffi_call(target, results, input_layouts=[tuple(range(a.ndim)) for a in arrays],
                               output_layouts=[(0,)] * len(results))(*arrays, **attributes)
        return out[0], out[1]

    @jax.custom_batching.custom_vmap
    def run(states: Any, ids: Any, pos: Any, neg: Any) -> tuple[Any, Any]:
        arrays = (states, ids, pos, neg)
        evaluated = what != STATUS and not on_host and pos.shape[0] == 0 and _ffi.on_cuda()
        scratch = native.scratch_bytes(states.shape[0]) if evaluated else 0
        if not scratch:
            return call(0, *arrays)
        return jax.lax.platform_dependent(*arrays, cpu=functools.partial(call, 0),
                                          cuda=functools.partial(call, scratch))

    @run.def_vmap
    def _(size: int, mapped: Any, states: Any, ids: Any, pos: Any, neg: Any) -> tuple[Any, Any]:
        rows = states.shape[1 if mapped[0] else 0]

        def flat(x: Any, is_mapped: bool, repeat: Optional[int] = None) -> Any:
            """The rows of every call; with ``repeat`` those of a call that has one row are repeated."""
            x = x if is_mapped else x[None]
            shape = (size, x.shape[1] if repeat is None or x.shape[1] != 1 else repeat, *x.shape[2:])
            return jnp.broadcast_to(x, shape).reshape(shape[0] * shape[1], *shape[2:])

        if mapped[1] or ids.shape[0]:
            ids = flat(ids, mapped[1])
        if mapped[2] or mapped[3] or pos.shape[0] > 1:  # else no masks, or one row for the rows of every call
            pos, neg = flat(pos, mapped[2], rows), flat(neg, mapped[3], rows)
        value, status = run(flat(states, mapped[0]), ids, pos, neg)
        return (value.reshape(size, 0 if what == STATUS else rows), status.reshape(size, rows)), (True, True)

    return jax.jit(run, inline=True)


class _Goals:
    """The goals of a table, registered for the FFI targets, and the calls over them. The calls live as long as the
    table (and the functions that hold them), and with them what they have compiled."""

    def __init__(self, table: Any) -> None:
        self.native = _rl_rows_jax.RowGoals(table)
        self._calls: dict[tuple[int, bool], Callable[..., Any]] = {}

    def call(self, what: int, masks: bool) -> Callable[..., Any]:
        key = (what, bool(self.native.host_axioms) and not masks and what != STATUS)
        run = self._calls.get(key)
        return run if run is not None else self._calls.setdefault(key, _goal_call(self.native, *key))


_registered: "weakref.WeakKeyDictionary[Any, _Goals]" = weakref.WeakKeyDictionary()


def goals_of(table: Any) -> _Goals:
    """The registered goals of a table, one per table while it lives."""
    _ffi.register()
    with _lock:
        x = _registered.get(table)
        if x is None:
            x = _registered[table] = _Goals(table)
    return x


@where_its_arrays_are
def goals(what: int, table: Any, states: Any, task_ids: Optional[Any], goal_pos: Optional[Any],
          goal_neg: Optional[Any]) -> Any:
    """:func:`mymyr.rl.is_goal`, :func:`~mymyr.rl.num_unsatisfied_goals` or :func:`~mymyr.rl.row_status` (``what``) of
    the rows ``states`` (uint32 [N, 2 (W + NN)]) under the goals of their instances, or under masks (uint32 [N, 2 Wg] or
    [1, 2 Wg], both or neither)."""
    call, info = _GOAL_CALLS[what], _rl_rows.row_info(table)
    states, ids = _rows_and_ids(call, info, states, task_ids)
    rows = states.shape[0]
    if goal_pos is None or goal_neg is None:
        pos = neg = _NO_MASK
    else:
        pos, neg = _halves(call, goal_pos, "goal_pos"), _halves(call, goal_neg, "goal_neg")
        if pos.shape != neg.shape:
            raise ValueError(f"mymyr: {call}: the goal masks have different shapes, {list(pos.shape)} and "
                             f"{list(neg.shape)}")
        if pos.shape[0] not in (1, rows):
            raise ValueError(f"mymyr: {call}: the goal masks have {pos.shape[0]} rows for {rows} states; they need one "
                             "row, or one per state")
    if not rows:
        return jnp.zeros((0,), (jnp.bool_, jnp.int32, jnp.uint8)[what])
    run = goals_of(table).call(what, goal_pos is not None)
    value, status = run(states, _NO_IDS if ids is None else ids, pos, neg)
    return status if what == STATUS else value


def _heuristic_call(native: Any) -> Callable[..., Any]:
    """The call of the FFI target ``mymyr_row_heuristic`` over a RowHeuristic: (value, status) of the rows ``states``
    (uint32 [N, 2 RW]) with the task ids ``ids`` (int32 [N], or [0]: a table of one) under the masks ``pos`` and ``neg``
    (uint32 [M, 2 GW], or [0, 0]: the goals of their instances). A mapped axis becomes more rows of one call."""
    attributes = {"handle": np.int64(native.handle)}

    def call(scratch: int, *arrays: Any) -> tuple[Any, Any]:
        rows = arrays[0].shape[0]
        results = [jax.ShapeDtypeStruct((rows,), jnp.float32), jax.ShapeDtypeStruct((rows,), jnp.uint8)]
        if scratch:
            results.append(jax.ShapeDtypeStruct((scratch,), jnp.uint8))
        out = _ffi.ffi_call("mymyr_row_heuristic", results, input_layouts=[tuple(range(a.ndim)) for a in arrays],
                               output_layouts=[(0,)] * len(results))(*arrays, **attributes)
        return out[0], out[1]

    @jax.custom_batching.custom_vmap
    def run(states: Any, ids: Any, pos: Any, neg: Any) -> tuple[Any, Any]:
        arrays = (states, ids, pos, neg)
        if not _ffi.on_cuda():
            return call(0, *arrays)
        # for this process's GPUs, with 255 bytes to spare for the alignment; asking uploads nothing
        scratch = max(native.scratch_bytes(states.shape[0], pos.shape[0] != 0, _ordinal(d))
                      for d in _cuda_devices()) + 255
        return jax.lax.platform_dependent(*arrays, cpu=functools.partial(call, 0),
                                          cuda=functools.partial(call, scratch))

    @run.def_vmap
    def _(size: int, mapped: Any, states: Any, ids: Any, pos: Any, neg: Any) -> tuple[Any, Any]:
        rows = states.shape[1 if mapped[0] else 0]

        def flat(x: Any, is_mapped: bool, repeat: Optional[int] = None) -> Any:
            x = x if is_mapped else x[None]
            shape = (size, x.shape[1] if repeat is None or x.shape[1] != 1 else repeat, *x.shape[2:])
            return jnp.broadcast_to(x, shape).reshape(shape[0] * shape[1], *shape[2:])

        if mapped[1] or ids.shape[0]:
            ids = flat(ids, mapped[1])
        if mapped[2] or mapped[3] or pos.shape[0] > 1:
            pos, neg = flat(pos, mapped[2], rows), flat(neg, mapped[3], rows)
        value, status = run(flat(states, mapped[0]), ids, pos, neg)
        return (value.reshape(size, rows), status.reshape(size, rows)), (True, True)

    return jax.jit(run, inline=True)


_heuristics: "weakref.WeakKeyDictionary[Any, tuple[Any, Callable[..., Any]]]" = weakref.WeakKeyDictionary()


@where_its_arrays_are
def heuristic(owner: Any, native: Any, states: Any, task_ids: Optional[Any], goal_pos: Optional[Any],
              goal_neg: Optional[Any]) -> tuple[Any, Any]:
    """:meth:`mymyr.rl.RowHeuristic.__call__` of rows ``states`` (uint32 [N, 2 (W + NN)]) in JAX: the values (float32
    [N]) and the status (uint8 [N]). ``owner`` is the RowHeuristic, which keeps the registration of ``native`` alive as
    long as it lives."""
    call, info = "RowHeuristic", _rl_rows.row_info(native.table)
    states, ids = _rows_and_ids(call, info, states, task_ids)
    rows = states.shape[0]
    if goal_pos is None or goal_neg is None:
        pos = neg = _NO_MASK
    else:
        pos, neg = _halves(call, goal_pos, "goal_pos"), _halves(call, goal_neg, "goal_neg")
        if pos.shape != neg.shape:
            raise ValueError(f"mymyr: {call}: the goal masks have different shapes, {list(pos.shape)} and "
                             f"{list(neg.shape)}")
        if pos.shape[0] not in (1, rows):
            raise ValueError(f"mymyr: {call}: the goal masks have {pos.shape[0]} rows for {rows} states; they need one "
                             "row, or one per state")
    if not rows:
        return jnp.zeros((0,), jnp.float32), jnp.zeros((0,), jnp.uint8)
    _ffi.register()
    with _lock:
        held = _heuristics.get(owner)
        if held is None:
            registration = _rl_rows_jax.RowHeuristicFfi(native)
            held = _heuristics[owner] = (registration, _heuristic_call(registration))
    return held[1](states, _NO_IDS if ids is None else ids, pos, neg)


def _costs_call(native: Any) -> Callable[..., Any]:
    """The call of an FFI target over the step costs of a table: the costs (float32 [M]) of the actions (``schema`` int32
    [M], ``binding`` int32 [M, L], ``parent`` int32 [M], or [0]: action i is of state i / (M / N)) that start in the rows
    ``states`` (uint32 [N, 2 RW]) with the task ids ``ids`` (int32 [N], or [0]: a table of one). Costs that depend on the
    state are those of the target that waits for the device, which XLA runs outside command buffers."""
    target = "mymyr_action_costs_sync" if native.needs_state else "mymyr_action_costs"
    attributes = {"handle": np.int64(native.handle)}

    def run(states: Any, ids: Any, schema: Any, binding: Any, parent: Any) -> Any:
        arrays = (states, ids, schema, binding, parent)
        return _ffi.ffi_call(target, [jax.ShapeDtypeStruct((schema.shape[0],), jnp.float32)],
                                input_layouts=[tuple(range(a.ndim)) for a in arrays], output_layouts=[(0,)],
                                vmap_method="sequential")(*arrays, **attributes)[0]

    return jax.jit(run, inline=True)


# per table its registration, which lives as long as the calls, and the calls
_costs: "weakref.WeakKeyDictionary[Any, tuple[Any, Callable[..., Any]]]" = weakref.WeakKeyDictionary()


def _costs_of(table: Any) -> Callable[..., Any]:
    """The registered step costs of a table, one per table while it lives."""
    _ffi.register()
    with _lock:
        held = _costs.get(table)
        if held is None:
            native = _rl_rows_jax.RowCosts(table)
            held = _costs[table] = (native, _costs_call(native))
    return held[1]


@where_its_arrays_are
def action_costs(table: Any, states: Any, schema: Any, binding: Any, task_ids: Optional[Any],
                 parent: Optional[Any]) -> Any:
    """:func:`mymyr.rl.action_costs` of rows ``states`` (uint32 [N, 2 (W + NN)]) in JAX."""
    info = _rl_rows.row_info(table)
    states, ids = _rows_and_ids("action_costs", info, states, task_ids)

    def int32(x: Any, name: str) -> Any:
        if not isinstance(x, jax.Array):
            x = host_array(x, name)
        if not jnp.issubdtype(x.dtype, jnp.integer):
            raise TypeError(f"mymyr: action_costs: '{name}' must hold integers, not {x.dtype}")
        if x.dtype.itemsize > 4 or x.dtype == np.uint32:  # a value beyond int32 stays outside the instance
            x = x.clip(0 if jnp.issubdtype(x.dtype, jnp.unsignedinteger) else -1, 0x7FFFFFFF)
        return jnp.asarray(x if x.dtype == np.int32 else x.astype(np.int32))

    schema, binding = int32(schema, "schema"), int32(binding, "binding")
    parent = None if parent is None else int32(parent, "parent")
    _action_shapes(schema.shape, binding.shape, None if parent is None else parent.shape)
    if parent is None and schema.shape[0] != states.shape[0]:
        raise ValueError(f"mymyr: action_costs: without parent=, the actions have one row per state, not "
                         f"{schema.shape[0]} for {states.shape[0]} states")
    count = schema.size
    if not count:
        return jnp.zeros(schema.shape, jnp.float32)
    out = _costs_of(table)(states, _NO_IDS if ids is None else ids, schema.reshape(-1),
                           binding.reshape(count, binding.shape[-1]), _NO_IDS if parent is None else parent)
    return out.reshape(schema.shape)
