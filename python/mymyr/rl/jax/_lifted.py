"""Lifted matching and lifted hindsight relabelling in JAX: :func:`mymyr.rl.match_first` and
:func:`mymyr.rl.her_relabel_lifted` as calls of the FFI targets ``mymyr_match_first`` and ``mymyr_her_relabel_lifted``,
which run under ``jit``, ``vmap`` and ``scan``."""

import operator
import threading
import weakref
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr._core import _rl_lifted_jax

from .._her_lifted import HerLiftedBatch, _limit
from .._match import DeviceGoalTemplates, MatchResult
from .._ops import host_array
from . import _ffi
from ._expand import _cuda_index, _place_of, where_its_arrays_are

__all__ = ["her_relabel_lifted", "match_first"]

_NO_IDS = np.zeros((0,), np.int32)
_NO_WORDS = np.zeros((0, 0), np.uint32)
_NO_STEPS = np.zeros((0, 0, 0), np.uint32)

_lock = threading.Lock()


class _Templates:
    """Goal templates registered for the FFI targets, and the calls over them. The calls live as long as the templates,
    and with them what they have compiled."""

    def __init__(self, templates: Any) -> None:
        self.native = _rl_lifted_jax.LiftedTemplates(templates)
        self._calls: dict[tuple, Callable[..., Any]] = {}

    def call(self, make: Callable[..., Callable[..., Any]], *key: Any) -> Callable[..., Any]:
        run = self._calls.get((make, key))
        return run if run is not None else self._calls.setdefault((make, key), make(self.native, *key))


_registered: "weakref.WeakKeyDictionary[Any, _Templates]" = weakref.WeakKeyDictionary()


def _templates_of(call: str, templates: Any, arrays: tuple) -> _Templates:
    """The registered templates, one per GoalTemplates while it lives."""
    if isinstance(templates, DeviceGoalTemplates):
        raise ValueError(f"mymyr: {call}: JAX uploads the templates itself: pass the host GoalTemplates, not "
                         "GoalTemplates.to(device)")
    _ffi.register()
    with _lock:
        x = _registered.get(templates)
        if x is None:
            x = _registered[templates] = _Templates(templates)
    if x.native.max_vars > 64:
        place = _place_of(tuple(a for a in arrays if isinstance(a, jax.Array)))
        if place is not None and _cuda_index(place) is not None:
            raise ValueError("mymyr: device templates support at most 64 variables")
    return x


def _halves(call: str, x: Any, name: str) -> Any:
    """Rows [N, W] of words, or [N, 2 W] of their halves, as uint32 halves, as the functions of rows take them."""
    from ._rows import _halves as halves  # (it imports mymyr.encoding.jax, which imports this package)

    return halves(call, x, name)


def _array(x: Any, name: str) -> Any:
    """``x`` as it is for a JAX array, else in host memory."""
    return x if isinstance(x, jax.Array) else host_array(x, name)


def _rows(call: str, x: Any, name: str) -> Any:
    """``x`` [..., W] words or [..., 2 W] halves as uint32 halves [..., 2 W]."""
    lead = x.shape[:-1]
    flat = _halves(call, x.reshape((int(np.prod(lead)), x.shape[-1])), name)
    return flat.reshape((*lead, flat.shape[-1]))


def _ids(call: str, task_ids: Any, shapes: tuple, instances: int) -> Any:
    """``task_ids`` of one of ``shapes`` as int32, or the empty array for None."""
    if task_ids is None:
        if instances != 1:
            raise ValueError(f"mymyr: {call}: task_ids are required for several instances")
        return _NO_IDS
    task_ids = _array(task_ids, "task_ids")
    if not jnp.issubdtype(task_ids.dtype, jnp.integer) or task_ids.dtype.itemsize < 4:
        raise TypeError(f"mymyr: 'task_ids' must be an int32 array, not {task_ids.dtype}")
    if task_ids.shape not in shapes:
        allowed = " or ".join(str(list(s)) for s in shapes)
        raise ValueError(f"mymyr: {call}: 'task_ids' must have shape {allowed}, not {list(task_ids.shape)}")
    if task_ids.dtype.itemsize > 4 or task_ids.dtype == np.uint32:  # an id beyond int32 stays outside the templates
        least = 0 if jnp.issubdtype(task_ids.dtype, jnp.unsignedinteger) else -1
        task_ids = task_ids.clip(least, instances)
    return jnp.asarray(task_ids if task_ids.dtype == np.int32 else task_ids.astype(np.int32))


def _threads(call: str, threads: int) -> int:
    threads = operator.index(threads)
    if threads < 0:
        raise ValueError(f"mymyr: {call}: threads must not be negative")
    return threads


def _call(target: str, results: list, operands: tuple, attributes: dict) -> Any:
    """The FFI call with contiguous row-major buffers (major-to-minor axis orders)."""
    return jax.ffi.ffi_call(target, results, input_layouts=[tuple(range(a.ndim)) for a in operands],
                            output_layouts=[tuple(range(len(r.shape))) for r in results],
                            vmap_method="sequential")(*operands, **attributes)


def _match_call(native: Any, first: bool, capacity: int, max_steps: Optional[int], threads: int
                ) -> Callable[..., Any]:
    attributes = {"handle": np.int64(native.handle), "first": np.int64(first),
                  "max_steps": np.int64(-1 if max_steps is None else max_steps), "threads": np.int64(threads)}
    variables = native.max_vars

    def run(states: Any, ids: Any, derived: Any) -> tuple:
        rows = states.shape[0]
        results = [jax.ShapeDtypeStruct((rows, capacity), jnp.bool_),
                   jax.ShapeDtypeStruct((rows, capacity, variables), jnp.int32),
                   jax.ShapeDtypeStruct((rows, capacity), jnp.int32),
                   jax.ShapeDtypeStruct((rows,), jnp.int32),
                   jax.ShapeDtypeStruct((2,), jnp.uint32)]
        found, binding, template, count, status = _call("mymyr_match_first", results, (states, ids, derived),
                                                        attributes)
        if first:
            found, binding, template = found[:, 0], binding[:, 0], template[:, 0]
        return found, binding, template, count, status[0].astype(jnp.int32)

    return jax.jit(run, inline=True)


@where_its_arrays_are
def match_first(rows: Any, task_ids: Optional[Any], templates: Any, *, first: bool = False, derived: Any = None,
                capacity: Optional[int] = None, max_steps: Optional[int] = 100_000_000,
                threads: int = 1) -> MatchResult:
    """:func:`mymyr.rl.match_first` of JAX arrays, with the same results, on the CPU or a CUDA device, under ``jit``,
    ``vmap`` and ``scan``.

    ``rows`` is uint32 [N, 2 row_words], as an environment's observation holds them (also uint64 [N, row_words] with
    ``jax_enable_x64``, or NumPy's); ``derived`` likewise, ``task_ids`` int32 [N] (None for templates of one instance).
    ``templates`` are the host :class:`~mymyr.rl.GoalTemplates`: they are uploaded once per device, and a call after
    that waits for nothing. ``status`` is an int32 scalar with the bits of :class:`~mymyr.rl.MatchResult`. ``threads``:
    of the CPU (0: one per hardware thread)."""
    call = "match_first"
    max_steps = None if max_steps is None else operator.index(max_steps)
    if max_steps is not None and not 0 <= max_steps < 2**63:
        raise ValueError(f"mymyr: {call} max_steps must be None or in [0, 2**63)")
    rows = _array(rows, "rows")
    if rows.ndim != 2:
        raise ValueError(f"mymyr: {call} rows must have shape [N, RW]")
    states = _halves(call, rows, "rows")
    n = states.shape[0]
    registered = _templates_of(call, templates, (rows, task_ids, derived))
    info = registered.native
    capacity = (1 if first else info.capacity) if capacity is None else operator.index(capacity)
    if capacity < 0 or capacity >= 2**31 or (first and capacity != 1):
        raise ValueError(f"mymyr: {call} capacity must be in [0, 2**31), or 1 with first=True")
    if states.shape[1] < 2 * info.words:
        raise ValueError(f"mymyr: {call}: rows are narrower than the template source")
    ids = _ids(call, task_ids, ((n,),), info.num_instances)
    extra = _NO_WORDS
    if derived is not None:
        extra = _halves(call, _array(derived, "derived"), "derived")
        if extra.shape[0] != n:
            raise ValueError(f"mymyr: {call}: 'derived' must have {n} rows, not {extra.shape[0]}")
    if info.needs_derived and (derived is None or extra.shape[1] < 2 * info.derived_words):
        raise ValueError(f"mymyr: {call}: derived words are required and must cover the template source")
    run = registered.call(_match_call, bool(first), capacity, max_steps, _threads(call, threads))
    return MatchResult(*run(states, ids, extra))


def _relabel_call(native: Any, segments: int, words: int, max_generated: Optional[int], max_steps: Optional[int],
                  step_reward: float, goal_reward: float, threads: int) -> Callable[..., Any]:
    attributes = {"handle": np.int64(native.handle),
                  "max_generated": np.int64(-1 if max_generated is None else max_generated),
                  "max_steps": np.int64(-1 if max_steps is None else max_steps),
                  "step_reward": np.float32(step_reward), "goal_reward": np.float32(goal_reward),
                  "threads": np.int64(threads)}
    variables = native.max_vars

    def run(states: Any, done: Any, ids: Any, previous: Any, derived: Any, previous_derived: Any) -> tuple:
        steps, envs = states.shape[0], states.shape[1]
        layers = derived.shape[2] // 2 if derived.shape[0] == steps and derived.shape[1] == envs else 0
        window, slots = (steps, envs), (envs, segments)
        shapes = [(window, jnp.int32), (window, jnp.float32), (window, jnp.bool_), (slots, jnp.int32),
                  (slots, jnp.int32), (slots, jnp.bool_), (slots, jnp.int32), ((*slots, variables), jnp.int32),
                  ((*slots, 2 * words), jnp.uint32), ((*slots, 2 * words), jnp.uint32),
                  ((*slots, 2 * layers), jnp.uint32), ((*slots, 2 * layers), jnp.uint32), ((envs,), jnp.int32),
                  ((2,), jnp.uint32), ((native.scratch_bytes(steps, envs, words, layers),), jnp.uint8)]
        results = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in shapes]
        out = _call("mymyr_her_relabel_lifted", results, (states, done, ids, previous, derived, previous_derived),
                    attributes)
        return (*out[:13], out[13][0].astype(jnp.int32))

    return jax.jit(run, inline=True)


@where_its_arrays_are
def her_relabel_lifted(states: Any, done: Any, task_ids: Optional[Any], templates: Any, *, prev_states: Any,
                       max_segments: int, max_generated: Optional[int] = None, step_reward: float = 0.0,
                       goal_reward: float = 1.0, words: Optional[int] = None, derived: Any = None,
                       prev_derived: Any = None, max_steps: Optional[int] = 100_000_000,
                       threads: int = 1) -> HerLiftedBatch:
    """:func:`mymyr.rl.her_relabel_lifted` of JAX arrays, with the same results, on the CPU or a CUDA device, under
    ``jit``, ``vmap`` and ``scan``.

    ``states`` and ``prev_states`` are uint32 [T, N, 2 row_words], as a rollout holds them (also uint64 [T, N,
    row_words] with ``jax_enable_x64``, or NumPy's), ``derived`` and ``prev_derived`` likewise; ``done`` bool [T, N],
    ``task_ids`` int32 [N] or [T, N]. ``templates`` are the host :class:`~mymyr.rl.GoalTemplates`: they are uploaded
    once per device, and a call after that waits for nothing. The goal masks are uint32 [N, S, 2 words] and the derived
    goals [N, S, 2 derived_words], the halves of the words of :class:`~mymyr.rl.HerLiftedBatch`; ``status`` is an int32
    scalar. ``max_segments``, ``max_generated``, the rewards, ``words`` and ``max_steps`` are static arguments of a
    compiled function. ``threads``: of the CPU (0: one per hardware thread)."""
    call = "her_relabel_lifted"
    if prev_states is None or done is None:
        raise ValueError(f"mymyr: {call} prev_states and done are required")
    states, previous, done = _array(states, "states"), _array(prev_states, "prev_states"), _array(done, "done")
    if states.ndim != 3:
        raise ValueError(f"mymyr: {call} states must have shape [T,N,RW]")
    segments = operator.index(max_segments)
    if not 0 <= segments < 2**31:
        raise ValueError(f"mymyr: {call} max_segments must be in [0, 2**31)")
    generated = _limit(max_generated, "max_generated", None)
    budget = _limit(max_steps, "max_steps", None)
    states = _rows(call, states, "states")
    steps, envs = states.shape[0], states.shape[1]
    registered = _templates_of(call, templates, (states, done, task_ids, previous, derived, prev_derived))
    info = registered.native
    words = info.words if words is None else operator.index(words)
    if words < 0 or words >= 2**31:
        raise ValueError(f"mymyr: {call} words must be in [0, 2**31)")
    if previous.ndim != 3 or previous.shape[:2] != (steps, envs):
        raise ValueError(f"mymyr: {call}: prev_states must match states, covering the template source")
    previous = _rows(call, previous, "prev_states")
    if previous.shape != states.shape or states.shape[2] < 2 * (info.words + info.numeric_words):
        raise ValueError(f"mymyr: {call}: prev_states must match states, covering the template source")
    if words < info.words or 2 * words > states.shape[2]:
        raise ValueError(f"mymyr: {call}: goal masks must have matching widths covering the template source")
    if done.shape != (steps, envs) or done.dtype not in (np.bool_, np.uint8):
        raise ValueError(f"mymyr: {call}: 'done' must be bool [{steps}, {envs}], not {done.dtype} {list(done.shape)}")
    done = jnp.asarray(done) if done.dtype == np.bool_ else jnp.asarray(done) != 0
    ids = _ids(call, task_ids, ((envs,), (steps, envs)), info.num_instances)
    covering = f"mymyr: {call}: derived and prev_derived must have matching widths covering the source"
    layers, previous_layers = _NO_STEPS, _NO_STEPS
    if (derived is None) != (prev_derived is None):
        raise ValueError(covering)
    if derived is not None:
        layers, previous_layers = _array(derived, "derived"), _array(prev_derived, "prev_derived")
        if layers.ndim != 3:
            raise ValueError(f"mymyr: {call} derived must have shape [T,N,DW]")
        if previous_layers.ndim != 3 or layers.shape[:2] != (steps, envs) or previous_layers.shape[:2] != (steps, envs):
            raise ValueError(covering)
        layers, previous_layers = _rows(call, layers, "derived"), _rows(call, previous_layers, "prev_derived")
        if layers.shape != previous_layers.shape:
            raise ValueError(covering)
    if info.needs_derived and (derived is None or layers.shape[2] < 2 * info.derived_words):
        raise ValueError(covering)
    run = registered.call(_relabel_call, segments, words, generated, budget, float(step_reward), float(goal_reward),
                          _threads(call, threads))
    return HerLiftedBatch(*run(states, done, ids, previous, layers, previous_layers))
