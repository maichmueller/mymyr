"""The successors of a batch of states in arrays of a fixed capacity, inside ``jax.jit`` and ``lax.scan``."""

import contextlib
import functools
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping
from typing import Any, NamedTuple, Optional, TypeVar, cast

import jax
import jax.numpy as jnp
import numpy as np

from mymyr._core import _rl_jax
from mymyr._waits import host_wait, read_scope
from mymyr.encoding._spec import RowRing
from mymyr.rl._actions import ActionRows
from mymyr.rl._ops import host_array

from . import _ffi

__all__ = ["FlatExpansion", "PaddedExpansion", "expand", "expand_flat", "expand_unsupported"]

jax.tree_util.register_pytree_node_class(RowRing)


class PaddedExpansion(NamedTuple):
    """The padded [N, K] expansion in canonical order (rl.expand's padded view): succ [N, K, 2 row_words], schema
    [N, K] (-1 padding), binding [N, K, L] (-1 padding), goal [N, K], mask [N, K], count [N] (true counts; count > K
    is an overflow)."""

    succ: Any
    schema: Any
    binding: Any
    goal: Any
    mask: Any
    count: Any
    derived: Any = None  # [N, K, 2 D] uint32 derived words of the successors (derived=True)
    succ_hash: Any = None  # [N, K, 2] uint32 pairs
    noop: Any = None  # [N, K] bool
    canonical: Any = None  # [N, K] position in the parent's full successor order (drop_noops=True), -1 padding
    generated: Any = None  # scalar: successors before drop_noops
    status: Any = None  # int32 [1]: the bits of FlatExpansion.status; bit 0 also for a count above K


class FlatExpansion(NamedTuple):
    """The flat expansion with capacity M (rl.expand's CSR): succ [M, 2 row_words], parent, schema [M], binding
    [M, L], goal [M], offsets [N + 1] (true counts: offsets[N] > M is an overflow). Rows past the total are padding
    (succ 0, parent / schema / binding -1, goal False).

    ``status`` (int32 [1]) is 0 for a complete expansion. Bit 0: there are more than M successors (before
    ``drop_noops``); the first M of them are there, or none with ``drop_noops``, whose offsets then count the successors
    before dropping. Bit 1: a state or a task id is invalid (alone: the batch has no rows and zero offsets). Bit 2
    (value 4), set with bit 1: a successor's numeric value is not an int32 (a numeric table with i32 storage), which
    invalidates the batch; ``rl.expand`` raises ``OverflowError`` for it. Above 2^31 - 1 successors the offsets are
    unusable."""

    succ: Any
    parent: Any
    schema: Any
    binding: Any
    goal: Any
    offsets: Any
    derived: Any = None  # [M, 2 D] uint32 derived words of the successors (derived=True)
    succ_hash: Any = None  # [M, 2] uint32 pairs
    noop: Any = None  # [M] bool
    index: Any = None  # [M] canonical successor positions (drop_noops=True), -1 padding
    generated: Any = None  # scalar pre-drop count
    status: Any = None  # int32 [1]


_Function = TypeVar("_Function", bound=Callable[..., Any])
_expanders: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _expander(table: Any) -> Any:
    """The registered successors of a TaskTable, TaskSuite or Task, one per table while it lives."""
    _ffi.register()
    with _lock:
        x = _expanders.get(table)
        if x is None:
            x = _expanders[table] = _rl_jax.Expander(table)
    return x


def _device_of(device: Any) -> jax.Device:
    """``device`` as in :class:`Env`, None for JAX's default device."""
    if device is not None:
        from ._env import _jax_device

        return _jax_device(device)
    default = jax.config.jax_default_device
    if default is None or isinstance(default, str):
        return jax.local_devices(backend=default)[0]
    return default


def _place_of(arrays: tuple) -> Optional[jax.Device]:
    """The device a call over ``arrays`` runs on; None inside a trace, which cannot know it: JAX places a compiled
    function by the arguments of its calls."""
    if any(isinstance(a, jax.core.Tracer) for a in arrays):
        return None
    for a in arrays:
        if a.committed:
            return next(iter(a.devices()))
    return _device_of(None)


# the arrays of an expansion's rows that an encoding reads (``mymyr.encoding.jax.encode(actions=)``)
ROWS = ("offsets", "schema", "binding", "parent", "index", "status")


def _arrays_in(values: Any) -> Iterator[jax.Array]:
    """The JAX arrays of a call's arguments: of pytrees, mappings with keys of any kind and the rows of an expansion."""
    for x in jax.tree_util.tree_leaves(values, is_leaf=lambda x: isinstance(x, Mapping)):
        if isinstance(x, jax.Array):
            yield x
        elif isinstance(x, Mapping):
            yield from _arrays_in(list(x.values()))
        elif all(hasattr(x, name) for name in ROWS[:3]):
            yield from _arrays_in([getattr(x, name, None) for name in ROWS])


def where_its_arrays_are(function: _Function) -> _Function:
    """``function`` as a call that runs on the device its arrays are committed to, or else on JAX's default device. JAX
    makes the arrays that depend on no other (ranges, constants, the arguments from NumPy) on its default device: for a
    call in host memory that may be a GPU, from which they would have to come back. Arguments on a GPU, where JAX itself
    has put them (they are not committed), are copied to a call in host memory, which is announced as one wait. A call
    inside a trace runs as it is."""

    @functools.wraps(function)
    def call(*arguments: Any, **options: Any) -> Any:
        given = tuple(_arrays_in((arguments, options)))
        place = _place_of(given)
        if place is None:
            return function(*arguments, **options)
        read = given if place.platform == "cpu" else ()
        with (read_scope("a host operation", "arguments in device memory", *read),
              contextlib.nullcontext() if place == _device_of(None) else jax.default_device(place)):
            return function(*arguments, **options)

    return cast(_Function, call)


def _cuda_index(device: jax.Device) -> Optional[int]:
    if device.platform not in ("gpu", "cuda"):
        return None
    index = getattr(device, "local_hardware_id", None)
    return device.id if index is None else index


def _waits(x: Any, arrays: tuple, device: Any, witness_pruning: bool) -> bool:
    """Whether a call over ``arrays`` (the state rows first) takes the target that reads the number of successors back.
    Without ``device`` a trace, which may run on either platform, answers for a CUDA device where the targets have one:
    the CPU runs both targets alike."""
    place = _place_of(arrays) if device is None else _device_of(device)
    if place is None:
        if not _ffi.on_cuda():
            return False
        place = _device_of(None)
        if _cuda_index(place) is None:
            place = jax.local_devices(backend="gpu")[0]
    index = _cuda_index(place)
    if index is None:
        return False
    # the rows' own width: they can have more atom words than the table
    rows, words = arrays[0].shape[0], arrays[0].shape[1] // 2 - x.numeric_words
    return x.async_unsupported(rows, index, witness_pruning=bool(witness_pruning), words=words) != ""


def expand_unsupported(table: Any, rows: int, *, device: Any = None, witness_pruning: bool = False) -> str:
    """Why :func:`expand_flat` of ``rows`` states waits for the device: an empty string when it does not (always on the
    CPU). The reasons are those of ``cuda::DeviceExpander``: numeric state rows of more than 64 words, numeric
    instances of more than 512 objects, schemas or axioms that need the CPU, an instance with numeric conditions or
    effects and no numeric value, atoms of a lazy task without a slot, a batch above one chunk of the device's scratch,
    a suite of several domains. It answers for rows of the table's width (:func:`expand_flat` also asks for the width of
    the rows it gets). ``device`` as in
    :class:`Env` (None: JAX's default device). An expansion with a reason still runs, as a call that reads the number of
    successors back: a jitted function that holds it waits in every call."""
    index = _cuda_index(_device_of(device))
    if index is None:
        return ""
    return _expander(table).async_unsupported(int(rows), index, witness_pruning=bool(witness_pruning))


def _capacity(capacity: Any) -> int:
    if isinstance(capacity, bool) or not hasattr(capacity, "__index__") or not 0 <= capacity.__index__() <= 0x7FFFFFFF:
        raise ValueError(f"mymyr: an expansion needs its capacity as an int in [0, 2**31 - 1], not {capacity!r}")
    return capacity.__index__()


def live_count(live: Any, rows: int) -> Any:
    """The argument ``live`` of a call over ``rows`` rows, clamped to [0, rows], as an int32 scalar."""
    if not isinstance(live, jax.Array):
        return jnp.asarray(min(max(int(host_array(live, "live").reshape(())), 0), rows), jnp.int32)
    return jnp.clip(live.reshape(()), 0, rows).astype(jnp.int32)


def _padded(x: Any, used: Any, fill: Any) -> Any:
    return jnp.where(used.reshape(used.shape + (1,) * (x.ndim - used.ndim)), x, jnp.asarray(fill, x.dtype))


@where_its_arrays_are
def expand_flat(
    table: Any, states: Any, task_ids: Optional[Any] = None, *, capacity: int, live: Optional[Any] = None,
    rows: bool = True, derived: bool = False, hashes: bool = False, noops: bool = False, drop_noops: bool = False,
    canonical_order: bool = True, witness_pruning: bool = False, device: Any = None,
) -> FlatExpansion:
    """The successors of the states (uint32 [N, 2 row_words]) of the instances ``task_ids`` (int32 [N]; None: a table
    of one, or no states) of ``table`` (a TaskTable, a TaskSuite or a Task) in arrays of ``capacity`` rows: a
    :class:`FlatExpansion` whose ``status`` reports an overflow or an invalid state, on the CPU and on CUDA bit for bit
    the same.

    It runs under ``jax.jit``, ``lax.scan`` and ``jax.vmap`` (one expansion per batch element, each with its capacity)
    and waits for nothing on a CUDA device, except where :func:`expand_unsupported` gives a reason. ``live`` (an integer
    scalar, clamped to [0, N]): only the first ``live`` states are present. ``rows=False`` leaves ``succ`` and ``goal``
    out (None): labels and digests alone. ``derived``, ``hashes``, ``noops``, ``drop_noops``, ``canonical_order`` and
    ``witness_pruning`` are :func:`mymyr.rl.expand`'s; an environment's own order and pruning list its successors by
    action index. ``capacity`` bounds the successors before ``drop_noops`` drops any.

    JAX places the call, by its arrays or by the arguments of the jitted function around it. A trace does not know
    that place: it holds for the CPU and for CUDA, and where JAX has a CUDA device it uploads the table there to ask
    whether the expansion waits. ``device`` (as in :class:`Env`) names the place. A trace with ``device='cpu'`` uploads
    nothing and, if it runs on CUDA after all, raises an error where the expansion waits."""
    m = _capacity(capacity)
    if derived and not rows:
        raise ValueError("mymyr: derived outputs require successor rows")
    x = _expander(table)
    states = states if isinstance(states, jax.Array) else host_array(states, "states")
    if states.ndim != 2 or states.dtype != jnp.uint32:
        raise ValueError(f"mymyr: expand_flat takes state rows as uint32 [N, 2 row_words], not {states.dtype} "
                         f"{list(states.shape)}")
    least = 2 * (min(x.words, max(getattr(table, "instance_words", None) or [x.words])) + x.numeric_words)
    if states.shape[1] % 2 or states.shape[1] < least:
        raise ValueError(f"mymyr: the state rows have {states.shape[1]} uint32 columns; the table's rows need {least}")
    states, n = jnp.asarray(states), states.shape[0]
    if task_ids is None:
        if x.num_instances > 1 and n:
            raise ValueError(f"mymyr: a batch over a table of {x.num_instances} instances needs task ids")
        ids = jnp.zeros((0,), jnp.int32)
    else:
        if not isinstance(task_ids, jax.Array):
            task_ids = host_array(task_ids, "task_ids")
        if task_ids.dtype.kind in "iu" and (task_ids.dtype.itemsize > 4 or task_ids.dtype == np.uint32):
            # beyond int32 there is no instance
            task_ids = task_ids.clip(0 if task_ids.dtype.kind == "u" else -1, 0x7FFFFFFF)
        ids = jnp.asarray(task_ids).astype(jnp.int32)
        if ids.shape != (n,):
            raise ValueError(f"mymyr: task_ids must be [{n}], one per state, not {list(ids.shape)}")
    count = None if live is None else live_count(live, n)
    present = jnp.zeros((0,), jnp.uint32) if count is None else count.astype(jnp.uint32).reshape(1)
    (succ, parent, schema, binding, goal, offsets, status, generated, der, digest, noop, at) = _ffi.expand_flat(
        x.handle, states, ids, present, m, x.label_width, x.derived_words, rows=rows, derived=derived, hashes=hashes,
        noops=noops, canonical_order=canonical_order, witness_pruning=witness_pruning, drop_noops=drop_noops,
        waits=_waits(x, (states, ids, present), device, witness_pruning),
    )
    if count is not None:
        offsets = offsets[jnp.minimum(jnp.arange(n + 1), count)]
    invalid = (status & 2) != 0
    status = jnp.where(invalid, status & 6, status)
    offsets = jnp.where(invalid, 0, offsets)
    generated = jnp.where(invalid, 0, generated)[0]
    nothing = (status[0] != 0) if drop_noops else invalid[0]
    used = jnp.arange(m) < jnp.where(nothing, 0, offsets[-1])
    return FlatExpansion(
        _padded(succ, used, 0) if rows else None, _padded(parent, used, -1), _padded(schema, used, -1),
        _padded(binding, used, -1), _padded(goal, used, False) if rows else None, offsets,
        _padded(der, used, 0) if derived else None, _padded(digest, used, 0) if hashes else None,
        _padded(noop, used, False) if noops or drop_noops else None, _padded(at, used, -1) if drop_noops else None,
        generated, status,
    )


def _pad(flat: FlatExpansion, k: int) -> PaddedExpansion:
    """The padded [N, k] view of a flat expansion."""
    m = flat.parent.shape[0]
    count = flat.offsets[1:] - flat.offsets[:-1]
    at = flat.offsets[:-1, None] + jnp.arange(k, dtype=jnp.int32)
    mask = (jnp.arange(k) < count[:, None]) & (at < m)
    at = jnp.where(mask, at, m)  # a row of padding past the capacity

    def gather(x: Any, fill: Any) -> Any:
        if x is None:
            return None
        return jnp.concatenate((x, jnp.full((1, *x.shape[1:]), fill, x.dtype)))[at]

    # an expansion without rows (an overflow with drop_noops) has offsets that count successors which are not there
    mask = mask & (gather(flat.parent, -1) >= 0)
    return PaddedExpansion(
        gather(flat.succ, 0), gather(flat.schema, -1), gather(flat.binding, -1), gather(flat.goal, False), mask, count,
        gather(flat.derived, 0), gather(flat.succ_hash, 0), gather(flat.noop, False), gather(flat.index, -1),
        flat.generated, flat.status | jnp.any(count > k).astype(jnp.int32),
    )


@where_its_arrays_are
def expand(
    table: Any, states: Any, k: int, task_ids: Optional[Any] = None, *, capacity: int, live: Optional[Any] = None,
    rows: bool = True, derived: bool = False, hashes: bool = False, noops: bool = False, drop_noops: bool = False,
    canonical_order: bool = True, witness_pruning: bool = False, device: Any = None,
) -> PaddedExpansion:
    """:func:`expand_flat` as a :class:`PaddedExpansion` of ``k`` successors per state: ``capacity`` bounds the
    successors of the whole batch, and ``status`` bit 0 also reports a state with more than ``k``."""
    k = _capacity(k)
    if k < 1:
        raise ValueError("mymyr: expand needs k > 0")
    return _pad(expand_flat(table, states, task_ids, capacity=capacity, live=live, rows=rows, derived=derived,
                            hashes=hashes, noops=noops, drop_noops=drop_noops, canonical_order=canonical_order,
                            witness_pruning=witness_pruning, device=device), k)


# ---------------------------------------------------------------------------------------------- the rows of an encoding


def _own_words(table: Any, states: Any, ids: Any) -> Any:
    """Padded rows as an expansion takes them: as wide as the table's, the atom words past each instance's width clear
    (the numeric words of a numeric table, which follow the atom words of the table, stay)."""
    words, widths = table.words, table.instance_words
    missing = 2 * words - states.shape[1]
    if missing > 0:
        states = jnp.concatenate((states, jnp.zeros((states.shape[0], missing), states.dtype)), axis=1)
    if not widths or min(states.shape[1], 2 * words) <= 2 * min(widths):
        return states
    if ids is None:
        local = jnp.zeros((states.shape[0],), jnp.int32)
    else:
        local = jnp.where((ids >= 0) & (ids < len(widths)), ids, 0)
    width = 2 * jnp.asarray(widths, jnp.int32)[local]
    column = jnp.arange(states.shape[1])
    return jnp.where((column < width[:, None]) | (column >= 2 * words), states, 0)


class ReachedRows(NamedTuple):
    """The rows of an expansion with the states they lead to, for the call of an encoder that reads those: the arrays
    of :class:`ActionRows`, then ``succ`` (uint32 [M, 2 row_words]) and optionally their ``derived`` words."""

    parent: Any
    schema: Any
    binding: Any
    offsets: Any
    succ_hash: Any
    noop: Any
    index: Any
    status: Any
    succ: Any
    derived: Any = None


def _labels(flat: FlatExpansion, rows: int) -> Any:
    """The labels and digests of an expansion (with its successor rows, if it has them: :class:`ReachedRows`) in arrays
    of ``rows`` rows, zero past its total and all zero unless it is complete and fits."""
    total = flat.offsets[-1]
    status = flat.status | (total > rows).astype(jnp.int32)
    used = jnp.arange(rows) < jnp.where(status[0] != 0, 0, total)

    def take(x: Any) -> Any:
        if x is None:
            return None
        if x.shape[0] < rows:
            x = jnp.concatenate((x, jnp.zeros((rows - x.shape[0], *x.shape[1:]), x.dtype)))
        return _padded(x[:rows], used, 0)

    labels = ActionRows(take(flat.parent), take(flat.schema), take(flat.binding), flat.offsets, take(flat.succ_hash),
                        take(flat.noop), take(flat.index), status)
    return labels if flat.succ is None else ReachedRows(*labels, take(flat.succ), take(flat.derived))


def bounded_rows(encoder: Any, table: Any, states: Any, ids: Any, actions: int, *, successors: Optional[int] = None,
                 live: Any = None, hashes: bool = False, noops: bool = False, drop_noops: bool = False,
                 witness_pruning: bool = False, device: Any = None, succ: bool = False, derived: bool = False) -> Any:
    """The rows of the expansion that an encoding of at most ``actions`` actions (``actions_bound`` of its capacities)
    encodes, in arrays of ``action_capacity(encoder, actions)`` rows. ``successors`` bounds the successors before
    ``drop_noops`` drops any (default: the rows of the arrays). ``table`` holds the encoder's instances; the order is
    canonical, as an encoding needs it. ``succ``: with the successor rows (:class:`ReachedRows`), ``derived``: and their
    derived words."""
    from mymyr.encoding._device_actions import action_capacity, expansion_rows

    flat = expand_flat(table, _own_words(table, states, ids), ids,
                       capacity=expansion_rows(encoder, actions, successors, drop_noops), live=live, rows=succ,
                       hashes=hashes, noops=noops, drop_noops=drop_noops, witness_pruning=witness_pruning,
                       device=device, derived=derived)
    return _labels(flat, action_capacity(encoder, actions))


def exact_rows(table: Any, states: Any, ids: Any, held: int, *, succ: bool = False, derived: bool = False,
               **options: Any) -> tuple[Any, int, int]:
    """The rows of the expansion of concrete states in arrays with some room (so that batches of similar sizes share a
    compiled call), how many there are, and the room that held them: ``held``, or more if they did not fit it. Waits for
    the number of successors. ``succ``: with the successor rows (:class:`ReachedRows`), ``derived``: and their derived
    words."""
    states = _own_words(table, states, ids)
    room = held
    while True:
        flat = expand_flat(table, states, ids, capacity=room, rows=succ, derived=derived, **options)
        host_wait("encode without capacities", "the number of successors", flat.status)
        status, generated, total = int(flat.status[0]), int(flat.generated), int(flat.offsets[-1])
        if status & 4:
            raise OverflowError("mymyr: a numeric value is not an int32; build the task with 64-bit float numeric "
                                "storage")
        if status & 2:
            raise ValueError("mymyr: encoding: a row is invalid: a task id outside the table, or a state row that is "
                             "not one of its instance")
        if not status:
            return _labels(flat, room), total, room
        grown = rounded(generated)
        if grown <= room:
            raise OverflowError("mymyr: encoding: the batch has more successors than an expansion indexes")
        room = grown


def rounded(n: int) -> int:
    """The capacity that holds ``n`` entries: a power of two (at most 2**31 - 1), so that similar batches share it."""
    return 0 if n == 0 else min(0x7FFFFFFF, max(64, 1 << (n - 1).bit_length()))
