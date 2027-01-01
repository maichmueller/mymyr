"""The torch custom ops of mymyr.rl.torch (torch.library).

Tables, tasks and environments enter an op as an int handle (:func:`register`): a custom op's arguments are tensors
and scalars only. Every op runs on the input's device, on torch's current stream there (host arrays: on the CPU), and
has a fake implementation, so it traces under ``torch.compile`` (no graph break) and under ``torch.export``.

CUDA graphs: ``reset``, ``refresh``, ``step`` and ``random_actions`` of a device environment on the fast path
synchronize nothing and allocate nothing (the environment's scratch is sized for its batch), so they can be captured
(``torch.cuda.graph``, ``torch.compile(mode="reduce-overhead")``) and replayed; the tensors they mutate must keep their
addresses (BatchedEnv marks its tensors static). The general path synchronizes on the successor count: its calls go
through ``refresh_sync`` and ``step_sync`` (the same ops, tagged ``cudagraph_unsafe``: torch.compile leaves them out of
its CUDA graphs), and so do ``expand`` and ``expand_flat``.

The environment state over a table: ``states`` [N, row_words] int64, ``task_ids`` [N] int32 (the rows' instances;
None over a table of one), ``steps`` [N] int32, the episodes' records ``episode_return`` [N] float32 (the sum of the
rewards), ``episode_cost`` [N] float32 (the sum of the step costs; None in environments without costs) and
``episode_over`` [N] bool (the episode ended and the row was not reset; steps with autoreset do not read it), ``draws``,
the fast path's cache (``counts``, ``views``), optional per-env goal masks ``goal_pos`` / ``goal_neg`` [N, words] int64
(the step's goal test is then the mask test) and ``at_goal`` [N] bool, whether each row's state is a goal (reset,
refresh and step keep it; a step absorbs those rows without testing the states again; required on a device), and, with
an instance sampler, ``reset_counts`` [N] int32 (the sampler's per-env counters, as uint32 bits) and
``instance_thresholds`` [I] int32 (its distribution of the instances, ``InstanceSampler.thresholds``, as uint32 bits).

- ``mymyr::reset(env, states, task_ids, steps, episode_return, episode_cost, episode_over, counts, views, goal_pos,
  goal_neg, count, at_goal, mask, keep_goals, visited=None, visited_count=None, visited_status=None,
  reset_counts=None, sample=False, first_env=0, instance_thresholds=None)``: resets rows (all, or those with mask[i]) in place into their instances
  (task_ids, set by the caller first, or with ``sample`` drawn by the op from ``instance_thresholds``, None: the
  environment's sampler); every reset row's counter advances.
- ``mymyr::refresh(env, states, task_ids, counts, views, goal_pos, goal_neg, count, at_goal)``: recomputes the cache,
  counts and at_goal flags of states (task ids, goal masks) the caller wrote.
- ``mymyr::step(env, states, task_ids, steps, episode_return, episode_cost, episode_over, draws, counts, views, count,
  at_goal, goal_pos, goal_neg, action, next_task_ids, first_env, final, inputs, action_schema=None, action_binding=None,
  visited=None, visited_count=None, visited_status=None, revisited=None, reset_counts=None, instance_thresholds=None)``:
  one step of every environment in place (autoresetting rows restart in next_task_ids[i] where given, else, with
  ``reset_counts``, in their next sampled instances; every autoreset advances its row's counter); returns (reward,
  terminated, truncated, goal, invalid, schema, binding, final_states, outcome, final_task_ids, final_steps,
  final_return, cost, final_cost, final_start_ids, final_start_length, drawn), cost and final_cost of shape [0] without
  ``episode_cost``, the next two without ``start_ids`` and drawn for deterministic tasks. ``inputs``: the buffers of the
  environment's input providers (``TorchInputs.tensors()``; empty without), which the step updates in place too.
- ``mymyr::refresh_sync`` / ``mymyr::step_sync``: ``refresh`` / ``step`` of environments whose calls synchronize (the
  device's general path), tagged ``cudagraph_unsafe``.
- ``mymyr::set_instance_weights(env, weights, thresholds)``: the distribution of the weights [I] float32 or float64
  into ``thresholds`` in place. Weights that are negative, not finite or all zero raise on the CPU; on a device they
  leave the table as it is and set an error that ``Env.check_errors`` reports.
- ``mymyr::set_starts(env, start_ids, states, task_ids, goal_pos, goal_neg, length, valid, mask)``: writes starts into
  the bank of an environment made with ``starts=B`` (``mymyr::set_starts_sync`` on the device's general path). ``reset``
  and ``step`` of such an environment take its ``start_ids`` and ``start_length`` [N] as well, and ``step`` returns the
  ``final_start_ids`` and ``final_start_length`` of the episodes.
- ``mymyr::restore(env, dst, src, index, mask)``: the environments' tensors ``dst`` continue from the rows of the saved
  tensors ``src`` in place: row i from row ``index[i]`` (int64 [N]; None: row i) where ``mask[i]`` (None: everywhere).
  ``dst[0]`` is task_ids and ``dst[1]`` counts; the rest are the other tensors of the state in any order.
- ``mymyr::owned_copy(x)``: a new tensor with the values of ``x``, which later ops of a compiled function leave as it is.
- ``mymyr::random_actions(env, draws, count, first_env, max_actions)``: the random policy's next choices [N] int64
  (the counter-based RNG at the draw counters; no step).
- ``mymyr::expand(table, states, task_ids, k, witness_pruning, canonical_order)``: the padded expansion [N, k] with the same fields as expand_flat.
- ``mymyr::expand_flat(table, states, task_ids, capacity, witness_pruning, canonical_order)``: the flat expansion (succ, parent, schema, binding, goal, offsets,
  derived, succ_hash, noop, index, status). ``capacity=None`` sizes the outputs by the data: the row count M is an unbacked symbolic
  size under ``torch.compile``; a capacity gives static shapes (rows past it are dropped, rows past the total are
  padding: succ 0, parent / schema / binding -1, goal False; offsets keep the true counts).
- ``mymyr::bounded_actions(encoder, states, task_ids, actions, successors=None, drop_noops=False)``: the label-only
  expansion of a ``register``-ed encoder's task whose rows at most ``actions`` encoded actions stand for (the entity
  capacity of the encoding, for actions with nodes), with successor digests and no-op flags: (labels, binding, offsets,
  succ_hash, noop, status, succ), the rows of ``labels`` parent, schema and, with ``drop_noops``, index; ``succ`` has
  the successor rows if the encoder's definition reads the states after the actions, else none. Static shapes, zero
  past the kept rows; ``successors`` bounds the successors before ``drop_noops`` drops the no-op rows. It waits for
  nothing, so it captures (no ``cudagraph_unsafe`` tag).
- ``mymyr::encode_flat(encoder, states, task_ids, derived, goal_pos, goal_neg, goal_derived_pos, goal_derived_neg,
  subgoal_pos, subgoal_neg, subgoal_derived_pos, subgoal_derived_neg, history_pos, history_neg, history_dt,
  history_count, history_derived_pos, history_derived_neg, graphs, entities, args, targets, history, numeric=0,
  static_instances=0, static_args=0)``: the encoding of device rows by a ``FlatRelationEncoder`` (``register``
  handle) with the capacities ``graphs``, ``entities``, ``args``, ``targets``, ``history``, ``numeric``,
  ``static_instances`` and ``static_args`` (0 for an absent lane): a list of 29 tensors, the arrays of a batch in the
  order of ``DeviceFlatBatch.array_names`` (an array the schema does not store is an empty tensor), ``static_sizes``
  int64 [3] and ``sizes`` int64 [6] ([7] with the numeric value count appended). It waits for nothing and allocates
  only its outputs and scratch, on torch's current stream, so it captures in a CUDA graph (warm it once on the capture
  stream first; no scratch reservation is needed) and traces under ``torch.compile``. The expansion rows and horizon
  views follow as keyword tensors: ``action_schema``, ``action_binding``, ``action_offsets``, ``action_parent``,
  ``node_offsets``, ``edge_offsets``, ``edge_src``, ``edge_dst``, ``edge_schema``, ``edge_binding`` and
  ``action_succ``, and so do the constant literals of the goals and subgoal layers (``goal_constants``,
  ``subgoal_constants``: int32 [N or 1, K, C], ``GoalMasks.constants``), the actions of the history steps
  (``history_action_schema`` int32 [N, H], ``history_action_binding`` int32 [N, H, B]) and the previous states with
  their derived words (``previous`` [N, W], ``previous_derived`` [N, D]).
- ``mymyr::encode_flat_v2(encoder, operands, capacities, threads=1)``: the same encoding through the encoder's call
  signature (version 2), on CPU and CUDA tensors: ``operands`` one tensor or None per logical operand of the encoder
  (the constant literals of its goals and the definition's inputs included), then the live rows; ``capacities``
  entities, args, targets, history and one per node set of the definition; returns the variant's results (``DeviceFlatBatch.from_call`` wraps them).
- ``mymyr::visited_mask(table, count, succ_hash, parent, rows)``: membership of successor hashes in visited tables
  (bool [M]); ``mymyr::clear_visited(env, ...)``: restarts the visited tables of rows.
- ``mymyr::target_visited(target, role, ref, entity_offsets, live, row_offsets, row_index, succ_hash, status, table,
  count, env_rows)``: whether each action target of an encoded batch reaches a visited successor (bool [T]; one
  thread per target, the observations' ``action_visited``).
- ``mymyr::instance_rows(table, what, task_ids)`` / ``mymyr::numeric_values(table, states, task_ids=None)``: an array of
  each row's instance and the numeric values of rows, what the row functions of ``mymyr.rl`` run in compiled code
  (``mymyr.rl.torch._rows``).
- ``mymyr::is_goal(table, states, task_ids=None, goal_pos=None, goal_neg=None)`` /
  ``mymyr::num_unsatisfied_goals(...)``: whether each row satisfies the goal of its instance or its masks (bool [N]),
  and how many parts of it do not hold (int32 [N]), each with the rows' status (uint8 [N]); ``mymyr::row_status(...)``:
  the status alone.
- ``mymyr::literal_slots`` / ``mymyr::literal_masks``: CUDA lookup of table predicate ids and instance-local objects
  on a registered encoder; kinds and slots, or goal/subgoal masks, with a device status scalar for invalid input.
  ``literal_keys`` makes the keys of literals from the first.
- ``mymyr::goal_masks_of``: the masks of the goals that literal keys name, on CPU and CUDA tensors.
The expansion ops take ``derived``, ``rows``, ``hashes``, ``noops`` and ``drop_noops`` flags and return the same
eleven fields: succ, parent, schema, binding, goal, offsets, derived, succ_hash, noop, index, status. Absent parts
are empty tensors; a capacity keeps counts and status on the device.
"""

import functools
import itertools
import math
import threading
import weakref
from typing import Any, List, Optional

import torch
from torch import Tensor

import mymyr.rl
from mymyr.encoding import _device
from mymyr.rl._ops import tensor_view

__all__ = [
    "bounded_actions",
    "encode_flat",
    "encode_flat_v2",
    "goal_masks_of",
    "literal_keys",
    "literal_masks",
    "literal_slots",
    "match_first",
    "her_relabel_lifted",
    "expand",
    "expand_flat",
    "lookup",
    "random_actions",
    "refresh",
    "refresh_sync",
    "register",
    "reset",
    "restore",
    "set_instance_weights",
    "set_starts",
    "set_starts_sync",
    "step",
    "step_sync",
    "unregister",
]

_unsafe = (torch.Tag.cudagraph_unsafe,)

_key = torch._C.DispatchKey
_keyset = torch._C.DispatchKeySet
_eager_tls_keys = (_keyset(_key.BackendSelect) | _keyset(_key.ADInplaceOrView)).raw_repr()
_eager_tensor_keys = (
    _keyset(_key.CPU) | _keyset(_key.CUDA) | _keyset(_key.ADInplaceOrView)
    | _keyset(_key.AutogradCPU) | _keyset(_key.AutogradCUDA)
    | _keyset(_key.AutocastCPU) | _keyset(_key.AutocastCUDA)
).raw_repr()
_eager_excluded_keys = (_keyset(_key.AutogradOther) | _keyset(_key.AutogradNestedTensor)).raw_repr()
# The default autocast exclusions include keys that the Python enum does not expose.
for _backend in ("CPU", "MTIA", "MAIA", "XPU", "IPU", "HPU", "XLA", "MPS", "CUDA", "PrivateUse1"):
    _eager_excluded_keys |= _keyset(torch._C._parse_dispatch_key(f"Autocast{_backend}")).raw_repr()


_not_eager_tensor_keys = ~_eager_tensor_keys
_inplace_key = _keyset(_key.ADInplaceOrView).raw_repr()  # of every plain tensor but those of inference mode
_dispatch_keys = torch._C._dispatch_keys


def _ordinary_state() -> bool:
    """Whether this thread dispatches ordinary eager calls: no mode, transform, functionalization or tracing is
    active."""
    return not (
        torch.compiler.is_compiling()
        # Modes, transforms and functionalization add keys to the thread's dispatch state.
        or torch._C._dispatch_tls_local_include_set().raw_repr() & ~_eager_tls_keys
        or torch._C._dispatch_tls_local_exclude_set().raw_repr() & ~_eager_excluded_keys
        or torch._C._len_torch_dispatch_stack()
        or torch._C._are_functorch_transforms_active()
        or torch._C._is_torch_function_mode_enabled()
        or torch.jit.is_tracing()
    )


def _ordinary_tensors(tensors: list[Any]) -> bool:
    """Whether an implementation may read ``tensors`` themselves: CPU or CUDA tensors with data and without a
    gradient."""
    inference = torch.is_inference_mode_enabled()
    for tensor in tensors:
        if type(tensor) is not Tensor or tensor.requires_grad:
            return False
        keys = _dispatch_keys(tensor).raw_repr()
        if keys & _not_eager_tensor_keys or not (inference or keys & _inplace_key):
            return False
    return True


def _tensors_at(values: tuple, positions: tuple[tuple[int, ...], tuple[int, ...]]) -> list[Any]:
    """The arguments of an op at ``positions``, (those of tensors, those of lists of tensors), without None."""
    tensors, lists = positions
    out = [value for index in tensors if (value := values[index]) is not None]
    for index in lists:
        if (value := values[index]) is not None:
            out += [x for x in (value if type(value) is list else (value,)) if x is not None]
    return out


class _EagerOp(torch.library.CustomOpDef):
    """A custom op with direct execution for plain CPU/CUDA tensors in ordinary dispatch state."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._eager_disabled or not _ordinary_state():
            return super().__call__(*args, **kwargs)
        values = args
        if len(args) < len(self._eager_arguments):
            values += tuple([kwargs.get(name, default) for name, default in self._eager_arguments[len(args):]])
        if not _ordinary_tensors(_tensors_at(values, self._eager_tensors)):
            return super().__call__(*args, **kwargs)
        if mutated := self._mutated(values):
            # Invalidate saved tensors before the implementation can write and then raise.
            torch.autograd.graph.increment_version(mutated)
        return self._init_fn(*args, **kwargs)

    def _mutated(self, values: tuple) -> list[Tensor]:
        """The tensors that a call writes in place, those of a list argument included. ``values``: all its arguments in
        the order of the schema."""
        return _tensors_at(values, self._eager_mutations)

    def register_kernel(self, device_types: Any, fn: Any = None, /) -> Any:
        self._eager_disabled = True
        return super().register_kernel(device_types, fn)

    def register_autograd(self, backward: Any, /, *, setup_context: Any = None) -> None:
        self._eager_disabled = True
        return super().register_autograd(backward, setup_context=setup_context)

    def register_vmap(self, func: Any = None) -> Any:
        self._eager_disabled = True
        return super().register_vmap(func)

    def register_autocast(self, device_type: str, cast_inputs: torch.dtype) -> None:
        self._eager_disabled = True
        return super().register_autocast(device_type, cast_inputs)


def _op(name: str, **kwargs: Any) -> Any:
    """Register a traceable op with a direct eager entry point and the implementation's signature and docstring.

    Ordinary eager calls avoid the dispatcher and its compiler imports. Subclasses, non-data tensors, tracing,
    transforms, gradient inputs and ops with additional registrations use the registered op.
    """

    def wrap(fn: Any) -> Any:
        op = torch.library.custom_op(name, **kwargs)(fn)
        arguments = op._opoverload._schema.arguments
        op._eager_arguments = tuple((arg.name, arg.default_value) for arg in arguments)
        tensors = [i for i, arg in enumerate(arguments) if "Tensor" in str(arg.type)]
        written = [i for i in tensors if (alias := arguments[i].alias_info) is not None and alias.is_write]
        op._eager_tensors, op._eager_mutations = (  # of the tensors and of the lists of tensors
            tuple(tuple(i for i in found if ("List" in str(arguments[i].type)) is many) for many in (False, True))
            for found in (tensors, written)
        )
        op._eager_disabled = False
        # Keep the registered object and its registration methods, including CustomOpDef's opcheck support.
        op.__class__ = _EagerOp
        return functools.update_wrapper(op, fn)

    return wrap

_lock = threading.Lock()
_objects: dict[int, Any] = {}
_by_id: dict[int, int] = {}
_ids = itertools.count(1)


def register(obj: Any) -> int:
    """The op handle of a task source, host or uploaded templates, an encoder or a native Env (the same handle for
    the same object). The
    registry holds a reference until :func:`unregister`."""
    with _lock:
        h = _by_id.get(id(obj))
        if h is not None and _objects.get(h) is obj:
            return h
        h = next(_ids)
        _objects[h] = obj
        _by_id[id(obj)] = h
        return h


def constant_handle(table: Any) -> int:
    """The op handle of ``table`` (:func:`register`), a constant of a traced function: a call that brings another table
    recompiles it."""
    return register(table)


# what torch._dynamo.assume_constant_result(constant_handle) does, without the import of torch._dynamo
# (_batched._mark_static)
constant_handle._dynamo_marked_constant = True  # type: ignore[attr-defined]


def unregister(handle: int) -> None:
    """Drops the registry's reference (ops with this handle fail afterwards)."""
    with _lock:
        obj = _objects.pop(handle, None)
        _info.pop(handle, None)
        _input_forms.pop(handle, None)
        if obj is not None and _by_id.get(id(obj)) == handle:
            del _by_id[id(obj)]


def _register_owned(obj: Any) -> int:
    """An independent handle whose owner may unregister it without affecting other registrations of ``obj``."""
    with _lock:
        h = next(_ids)
        _objects[h] = obj
        return h


def lookup(handle: int) -> Any:
    """The object registered under ``handle`` (:func:`register`). Raises ValueError for an unknown handle."""
    if isinstance(handle, torch.SymInt):
        # A handle passed to a compiled function becomes symbolic once it varies: specialize on it (one guard and
        # one recompilation per handle) since every handle names a different object.
        handle = int(handle)
    try:
        return _objects[handle]
    except KeyError:
        raise ValueError(f"mymyr: no object registered under handle {handle} (see mymyr.rl.torch.register)") from None


def _stream(t: Tensor | torch.device) -> Optional[int]:
    """The current stream of a tensor's or a CUDA device, None on the CPU."""
    if isinstance(t, torch.device):
        return torch.cuda.current_stream(t).cuda_stream if t.type == "cuda" else None
    return torch._C._cuda_getCurrentRawStream(t.get_device()) if t.is_cuda else None  # without a Stream object


# ------------------------------------------------------------------------------------------------ environments
# The ops check the tensors here (dtype, shape, device, contiguity) and pass their data pointers to the native Env
# (Env._step_ptrs, ...), which runs on torch's current stream: a DLPack import costs about 10 us per torch tensor, a
# check about 1 us. The *_impl functions also support calls into preallocated environment buffers.

# handle -> (env, (device, row_words, words, S, V, L, C)); C: what resets draw, the instances or the bank's entries
_info: dict[int, tuple] = {}


def _env_info(env: int) -> tuple[Any, tuple]:
    e = lookup(env)
    info = _info.get(env)
    if info is None or info[0] is not e:
        dev = torch.device("cpu") if e.device is None else torch.device("cuda", e.device)
        info = (e, (dev, e.row_words, e.words, e.cache_schemas, e.cache_view_words, e.label_width,
                    e.num_starts or e.num_instances))
        _info[env] = info
    return info


def _ptr(t: Optional[Tensor], name: str, dtype: torch.dtype, shape: tuple, device: torch.device) -> int:
    if t is None:
        return 0
    if t.dtype != dtype or t.device != device or t.shape != shape or not t.is_contiguous():
        raise ValueError(
            f"mymyr: '{name}' must be a contiguous {dtype} tensor of shape {list(shape)} on {device}, not a "
            f"{t.dtype} tensor of shape {list(t.shape)} on {t.device}"
        )
    return t.data_ptr()


def _batch_ptrs(
    info: tuple,
    states: Tensor,
    task_ids: Optional[Tensor],
    steps: Optional[Tensor],
    draws: Optional[Tensor],
    counts: Optional[Tensor],
    views: Optional[Tensor],
    goal_pos: Optional[Tensor],
    goal_neg: Optional[Tensor],
) -> list[int]:
    """Pointers of states, task_ids, steps, draws, counts, views, goal_pos, goal_neg."""
    dev, rw, w, S, V = info[:5]
    n = states.shape[0]
    return [
        _ptr(states, "states", torch.int64, (n, rw), dev),
        _ptr(task_ids, "task_ids", torch.int32, (n,), dev),
        _ptr(steps, "steps", torch.int32, (n,), dev),
        _ptr(draws, "draws", torch.int64, (n,), dev),
        _ptr(counts, "counts", torch.int32, (n, S), dev),
        _ptr(views, "views", torch.int64, (n, V), dev),
        _ptr(goal_pos, "goal_pos", torch.int64, (n, w), dev),
        _ptr(goal_neg, "goal_neg", torch.int64, (n, w), dev),
    ]


def _visited_ptrs(info: tuple, states: Tensor, visited: Optional[Tensor], visited_count: Optional[Tensor],
                  visited_status: Optional[Tensor]) -> tuple[list[int], int]:
    if visited is None:
        if visited_count is not None or visited_status is not None:
            raise ValueError("mymyr: visited tracking needs table, count and status arrays")
        return [0, 0, 0], 0
    if visited.ndim != 2:
        raise ValueError("mymyr: visited must have shape [N, H]")
    n, H = states.shape[0], visited.shape[1]
    if H < 2 or H > 1 << 20 or H & (H - 1):
        raise ValueError("mymyr: visited capacity must be a power of two in [2, 2^20]")
    if visited_count is None or visited_status is None:
        raise ValueError("mymyr: visited tracking needs table, count and status arrays")
    return [
        _ptr(visited, "visited", torch.int64, (n, H), info[0]),
        _ptr(visited_count, "visited_count", torch.int32, (n,), info[0]),
        _ptr(visited_status, "visited_status", torch.int32, (n,), info[0]),
    ], H


def reset_impl(
    env: int,
    states: Tensor,
    task_ids: Optional[Tensor],
    steps: Tensor,
    episode_return: Tensor,
    episode_cost: Optional[Tensor],
    episode_over: Tensor,
    counts: Tensor,
    views: Tensor,
    goal_pos: Optional[Tensor],
    goal_neg: Optional[Tensor],
    count: Tensor,
    at_goal: Optional[Tensor],
    mask: Optional[Tensor],
    keep_goals: bool,
    visited: Optional[Tensor] = None,
    visited_count: Optional[Tensor] = None,
    visited_status: Optional[Tensor] = None,
    reset_counts: Optional[Tensor] = None,
    sample: bool = False,
    first_env: int = 0,
    instance_thresholds: Optional[Tensor] = None,
    start_ids: Optional[Tensor] = None,
    start_length: Optional[Tensor] = None,
) -> None:
    """The body of ``mymyr::reset``."""
    e, info = _env_info(env)
    n = states.shape[0]
    p = _batch_ptrs(info, states, task_ids, steps, None, counts, views, goal_pos, goal_neg)
    del p[3]  # draws
    p += [
        _ptr(count, "count", torch.int32, (n,), info[0]),
        _ptr(mask, "mask", torch.bool, (n,), info[0]),
        _ptr(at_goal, "at_goal", torch.bool, (n,), info[0]),
    ]
    vp, H = _visited_ptrs(info, states, visited, visited_count, visited_status)
    p += vp + [
        _ptr(reset_counts, "reset_counts", torch.int32, (n,), info[0]),
        _ptr(instance_thresholds, "instance_thresholds", torch.int32, (info[6],), info[0]),
        _ptr(episode_return, "episode_return", torch.float32, (n,), info[0]),
        _ptr(episode_cost, "episode_cost", torch.float32, (n,), info[0]),
        _ptr(episode_over, "episode_over", torch.bool, (n,), info[0]),
        _ptr(start_ids, "start_ids", torch.int32, (n,), info[0]),
        _ptr(start_length, "start_length", torch.int32, (n,), info[0]),
    ]
    e._reset_ptrs(n, p, keep_goals, _stream(states), H, sample, first_env)


def refresh_impl(
    env: int,
    states: Tensor,
    task_ids: Optional[Tensor],
    counts: Tensor,
    views: Tensor,
    goal_pos: Optional[Tensor],
    goal_neg: Optional[Tensor],
    count: Tensor,
    at_goal: Optional[Tensor],
) -> None:
    """The body of ``mymyr::refresh``."""
    e, info = _env_info(env)
    n = states.shape[0]
    p = _batch_ptrs(info, states, task_ids, None, None, counts, views, goal_pos, goal_neg)
    p = [
        p[0], p[1], p[4], p[5], p[6], p[7], _ptr(count, "count", torch.int32, (n,), info[0]),
        _ptr(at_goal, "at_goal", torch.bool, (n,), info[0]),
    ]  # fmt: skip
    e._refresh_ptrs(n, p, _stream(states))


_input_forms: dict[int, list[tuple]] = {}  # environment handle -> the (dtype, shape) of its input providers' buffers


def set_inputs(env: int, rows: int, words: int, row_words: int, state_words: int, label_width: int, autoreset: bool,
               capacities: list[int], columns: list[Optional[Tensor]]) -> None:
    """Registers the input providers of an environment, whose steps then take their buffers (``inputs`` of
    :func:`step`) and update them. ``state_words``: the words of a staged or previous state (``words``, or ``row_words``
    with the numeric ones). ``capacities``: a ring's per recorder; ``columns``: the buffers in the order of
    ``Env._set_inputs`` (None: not kept)."""
    lookup(env)._set_inputs(rows, words, row_words, state_words, label_width, autoreset, capacities,
                            [t is not None for t in columns])
    _input_forms[env] = [(t.dtype, tuple(t.shape)) for t in columns if t is not None]


def clear_inputs(env: int) -> None:
    """Unregisters what :func:`set_inputs` registered (nothing to do after :func:`unregister`)."""
    if _input_forms.pop(env, None) is not None:
        lookup(env)._clear_inputs()


def _input_ptrs(env: int, inputs: list[Tensor], device: torch.device) -> list[int]:
    forms = _input_forms.get(env, ())
    if len(inputs) != len(forms):
        raise ValueError(f"mymyr: a step takes the {len(forms)} buffers of its environment's input providers, not "
                         f"{len(inputs)}")
    return [_ptr(t, "inputs", dtype, shape, device) for t, (dtype, shape) in zip(inputs, forms)]


def _step_outputs(label_width: int, states: Tensor, final: bool) -> tuple[Tensor, ...]:
    """New tensors for the outputs of a step before ``cost`` and ``final_cost``."""
    n = states.shape[0]
    f = states.new_empty(n, dtype=torch.float32)
    b = states.new_empty(n, dtype=torch.bool)
    i = states.new_empty(n, dtype=torch.int32)
    return (
        f,  # reward
        b,  # terminated
        torch.empty_like(b),  # truncated
        torch.empty_like(b),  # goal
        torch.empty_like(b),  # invalid
        i,  # schema
        states.new_empty((n, label_width), dtype=torch.int32),  # binding
        states.new_empty((n if final else 0, states.shape[1])),  # final_states
        torch.empty_like(b, dtype=torch.uint8),  # outcome
        torch.empty_like(i),  # final_task_ids
        torch.empty_like(i),  # final_steps
        torch.empty_like(f),  # final_return
    )


def _cost_outputs(states: Tensor, costs: bool) -> tuple[Tensor, Tensor]:
    """New tensors for the outputs ``cost`` and ``final_cost`` of a step, of shape [0] without costs."""
    cost = states.new_empty(states.shape[0] if costs else 0, dtype=torch.float32)
    return cost, torch.empty_like(cost)


@functools.lru_cache(maxsize=None)
def _no_costs(device: torch.device) -> tuple[Tensor, Tensor]:
    """The outputs ``cost`` and ``final_cost`` of all steps without costs on a device: nothing is ever in them."""
    with torch.inference_mode(False):
        return _cost_outputs(torch.empty(0, device=device), False)


def _start_outputs(states: Tensor, starts: bool) -> tuple[Tensor, Tensor]:
    """New tensors for the outputs ``final_start_ids`` and ``final_start_length`` of a step, of shape [0] without a
    bank of starts."""
    ids = states.new_empty(states.shape[0] if starts else 0, dtype=torch.int32)
    return ids, torch.empty_like(ids)


@functools.lru_cache(maxsize=None)
def _no_starts(device: torch.device) -> tuple[Tensor, Tensor]:
    """The outputs ``final_start_ids`` and ``final_start_length`` of all steps without a bank on a device."""
    with torch.inference_mode(False):
        return _start_outputs(torch.empty(0, device=device), False)


def _drawn_outputs(states: Tensor, probabilistic: bool) -> tuple[Tensor]:
    """A new tensor for the output ``drawn`` of a step, of shape [0] for deterministic tasks."""
    return (states.new_empty(states.shape[0] if probabilistic else 0, dtype=torch.int32),)


@functools.lru_cache(maxsize=None)
def _no_drawn(device: torch.device) -> tuple[Tensor]:
    """The output ``drawn`` of all steps of deterministic tasks on a device."""
    with torch.inference_mode(False):
        return _drawn_outputs(torch.empty(0, device=device), False)


def check_step_outputs(env: int, states: Tensor, final: bool, costs: bool, starts: bool,
                       out: tuple[Tensor, ...]) -> None:
    """Raises ValueError unless ``out`` can take the outputs of :func:`step_impl`: contiguous tensors of
    :func:`_step_outputs`' shapes and dtypes, with costs of :func:`_cost_outputs`' and with a bank of starts of
    :func:`_start_outputs`'; for probabilistic tasks ``drawn``, of :func:`_drawn_outputs`', comes last."""
    probabilistic = _env_info(env)[0].probabilistic
    n, L = states.shape[0], _env_info(env)[1][5]
    shapes = ([(n,)] * 6 + [(n, L), (n if final else 0, states.shape[1])] + [(n,)] * (6 if costs else 4)
              + [(n,)] * (2 if starts else 0) + [(n,)] * probabilistic)
    dtypes = [torch.float32] + [torch.bool] * 4 + [torch.int32] * 2 + [
        states.dtype, torch.uint8, torch.int32, torch.int32] + [torch.float32] * (3 if costs else 1) + [
        torch.int32] * (2 if starts else 0) + [torch.int32] * probabilistic
    for x, shape, dtype in zip(out, shapes, dtypes, strict=True):
        if tuple(x.shape) != shape or x.dtype != dtype or x.device != states.device or not x.is_contiguous():
            raise ValueError("mymyr: a step's output destinations must match its outputs")


def step_impl(
    env: int,
    states: Tensor,
    task_ids: Optional[Tensor],
    steps: Tensor,
    episode_return: Tensor,
    episode_cost: Optional[Tensor],
    episode_over: Tensor,
    draws: Tensor,
    counts: Tensor,
    views: Tensor,
    count: Tensor,
    at_goal: Optional[Tensor],
    goal_pos: Optional[Tensor],
    goal_neg: Optional[Tensor],
    action: Optional[Tensor],
    next_task_ids: Optional[Tensor],
    first_env: int,
    final: bool,
    inputs: List[Tensor],
    action_schema: Optional[Tensor] = None,
    action_binding: Optional[Tensor] = None,
    visited: Optional[Tensor] = None,
    visited_count: Optional[Tensor] = None,
    visited_status: Optional[Tensor] = None,
    revisited: Optional[Tensor] = None,
    reset_counts: Optional[Tensor] = None,
    instance_thresholds: Optional[Tensor] = None,
    start_ids: Optional[Tensor] = None,
    start_length: Optional[Tensor] = None,
    out: Optional[tuple[Tensor, ...]] = None,
) -> tuple[Tensor, ...]:
    """The body of ``mymyr::step``; ``out``: the outputs' destinations (a rollout's slices of its stacked outputs, which
    :func:`check_step_outputs` accepts; without cost and final_cost where the environment has none, and without
    final_start_ids and final_start_length where it has no bank of starts, and with drawn last for probabilistic tasks
    only), else new tensors."""
    e, info = _env_info(env)
    dev, L = info[0], info[5]
    n, costs, starts = states.shape[0], episode_cost is not None, start_ids is not None
    if (action_schema is None) != (action_binding is None):
        raise ValueError("mymyr: label actions require both action_schema and action_binding")
    stride = 0
    if action_binding is not None:
        if action_binding.ndim != 2:
            raise ValueError("mymyr: action_binding must have shape [N, L]")
        stride = action_binding.shape[1]
    if out is None:
        out = (_step_outputs(L, states, final) + (_cost_outputs(states, True) if costs else _no_costs(dev))
               + (_start_outputs(states, True) if starts else _no_starts(dev))
               + (_drawn_outputs(states, True) if e.probabilistic else _no_drawn(dev)))
        start_at = 14
    else:
        start_at = 14 if costs else 12
    reward, terminated, truncated, goal, invalid, schema, binding, final_states = out[:8]
    p = _batch_ptrs(info, states, task_ids, steps, draws, counts, views, goal_pos, goal_neg)
    p += [
        _ptr(action, "action", torch.int64, (n,), dev),
        _ptr(next_task_ids, "next_task_ids", torch.int32, (n,), dev),
        reward.data_ptr(),
        terminated.data_ptr(),
        truncated.data_ptr(),
        _ptr(count, "count", torch.int32, (n,), dev),
        final_states.data_ptr() if final else 0,
        schema.data_ptr(),
        binding.data_ptr(),
        invalid.data_ptr(),
        goal.data_ptr(),
        _ptr(at_goal, "at_goal", torch.bool, (n,), dev),
        _ptr(action_schema, "action_schema", torch.int32, (n,), dev),
        _ptr(action_binding, "action_binding", torch.int32, (n, stride), dev),
    ]
    vp, H = _visited_ptrs(info, states, visited, visited_count, visited_status)
    p += vp + [
        _ptr(revisited, "revisited", torch.bool, (n,), dev),
        _ptr(reset_counts, "reset_counts", torch.int32, (n,), dev),
        _ptr(instance_thresholds, "instance_thresholds", torch.int32, (info[6],), dev),
        _ptr(episode_return, "episode_return", torch.float32, (n,), dev),
        _ptr(episode_cost, "episode_cost", torch.float32, (n,), dev),
        _ptr(episode_over, "episode_over", torch.bool, (n,), dev),
        *(x.data_ptr() for x in out[8:12]),  # outcome, final_task_ids, final_steps, final_return
        *((x.data_ptr() for x in out[12:14]) if costs else (0, 0)),  # cost, final_cost
        # start_ids, start_length, final_start_ids, final_start_length
        *((_ptr(start_ids, "start_ids", torch.int32, (n,), dev),
           _ptr(start_length, "start_length", torch.int32, (n,), dev),
           *(x.data_ptr() for x in out[start_at:start_at + 2])) if starts else (0, 0, 0, 0)),
        out[-1].data_ptr() if e.probabilistic else 0,  # drawn
    ]
    ip = _input_ptrs(env, inputs, dev) if inputs or env in _input_forms else []
    e._step_ptrs(n, p, L, ip, first_env, _stream(states), stride, H)
    return out


def visited_mask_impl(table: Tensor, count: Tensor, succ_hash: Tensor, parent: Tensor,
                      rows: Optional[Tensor] = None) -> Tensor:
    """The body of ``mymyr::visited_mask``."""
    from mymyr._core import _rl_ops

    if table.device.type == "cuda" and not table.shape[0]:  # nothing was visited, and the kernel takes no empty arrays
        return torch.zeros(succ_hash.shape, dtype=torch.bool, device=table.device)
    out = torch.empty(succ_hash.shape, dtype=torch.bool, device=table.device)
    v = tensor_view
    _rl_ops.visited_mask(v(table), v(count), v(succ_hash), v(parent), rows=v(rows), out=v(out), stream=_stream(table))
    return out


@_op("mymyr::visited_mask", mutates_args=())
def visited_mask(table: Tensor, count: Tensor, succ_hash: Tensor, parent: Tensor,
                 rows: Optional[Tensor] = None) -> Tensor:
    """Membership of successor hashes in visited tables (CPU or CUDA tensors; CUDA on torch's current stream, without
    a host synchronization); -1 parent or mapped row denotes padding."""
    return visited_mask_impl(table, count, succ_hash, parent, rows)


@visited_mask.register_fake
def _(table, count, succ_hash, parent, rows=None):
    return succ_hash.new_empty(succ_hash.shape, dtype=torch.bool)


def target_visited_impl(target: Tensor, role: Tensor, ref: Tensor, entity_offsets: Tensor, live: Optional[Tensor],
                        row_offsets: Tensor, row_index: Optional[Tensor], succ_hash: Tensor, status: Optional[Tensor],
                        table: Tensor, count: Tensor, env_rows: Optional[Tensor]) -> Tensor:
    """The eager body of ``mymyr::target_visited``."""
    from mymyr._core import _rl_ops

    if table.device.type == "cuda" and not (table.shape[0] and succ_hash.shape[0]):
        # no environments, or no successors: nothing was visited, and the kernel takes no empty arrays
        return torch.zeros(target.shape, dtype=torch.bool, device=table.device)
    out = torch.empty(target.shape, dtype=torch.bool, device=table.device)
    v = tensor_view
    _rl_ops.target_visited(v(target), v(role), v(ref), v(entity_offsets), v(row_offsets), v(succ_hash), v(table),
                           v(count), live=v(live), row_index=v(row_index), status=v(status), env_rows=v(env_rows),
                           out=v(out), stream=_stream(table))
    return out


@_op("mymyr::target_visited", mutates_args=())
def target_visited(target: Tensor, role: Tensor, ref: Tensor, entity_offsets: Tensor, live: Optional[Tensor],
                   row_offsets: Tensor, row_index: Optional[Tensor], succ_hash: Tensor, status: Optional[Tensor],
                   table: Tensor, count: Tensor, env_rows: Optional[Tensor]) -> Tensor:
    """Whether each target of an encoded batch (``target`` [T]: target_entity; ``live`` int64 [1]: the live targets,
    None: all) is an action entity (``role``: entity_role) whose successor row is in its environment's visited table:
    bool [T]. The graph of an entity comes from ``entity_offsets``, its row from ``entity_ref`` (``ref``), the graph's
    rows ``[row_offsets[g], row_offsets[g + 1])`` and, with the drop of no-op rows, ``row_index``; ``env_rows`` [G]
    maps graphs to table rows (None: graph g is row g). A nonzero ``status`` [1] makes every target false. CPU or CUDA
    tensors (one thread per target on torch's current stream, without a host synchronization)."""
    return target_visited_impl(target, role, ref, entity_offsets, live, row_offsets, row_index, succ_hash, status,
                               table, count, env_rows)


@target_visited.register_fake
def _(target, role, ref, entity_offsets, live, row_offsets, row_index, succ_hash, status, table, count, env_rows):
    return target.new_empty(target.shape, dtype=torch.bool)


def clear_visited_impl(env: int, states: Tensor, task_ids: Optional[Tensor], visited: Tensor,
                       visited_count: Tensor, visited_status: Tensor, mask: Optional[Tensor]) -> None:
    """The eager body of ``mymyr::clear_visited``."""
    e, info = _env_info(env)
    n = states.shape[0]
    p = _batch_ptrs(info, states, task_ids, None, None, None, None, None, None)[:2]
    vp, H = _visited_ptrs(info, states, visited, visited_count, visited_status)
    e._clear_visited_ptrs(n, p + vp + [_ptr(mask, "mask", torch.bool, (n,), info[0])], _stream(states), H)


@_op("mymyr::clear_visited", mutates_args=("visited", "visited_count"))
def clear_visited(env: int, states: Tensor, task_ids: Optional[Tensor], visited: Tensor,
                  visited_count: Tensor, visited_status: Tensor, mask: Optional[Tensor]) -> None:
    """``mymyr::clear_visited``: the visited tables of the rows with ``mask[i]`` (None: all) hold their current states
    only; the overflow status is kept."""
    clear_visited_impl(env, states, task_ids, visited, visited_count, visited_status, mask)


@clear_visited.register_fake
def _(env, states, task_ids, visited, visited_count, visited_status, mask):
    return None


def random_actions_impl(env: int, draws: Tensor, count: Tensor, first_env: int, max_actions: Optional[int]) -> Tensor:
    """The body of ``mymyr::random_actions``."""
    e, info = _env_info(env)
    dev = info[0]
    n = draws.shape[0]
    out = torch.empty(n, dtype=torch.int64, device=draws.device)
    p = [_ptr(draws, "draws", torch.int64, (n,), dev), _ptr(count, "count", torch.int32, (n,), dev), out.data_ptr()]
    e._random_actions_ptrs(n, p, first_env, max_actions, _stream(draws))
    return out


@_op(
    "mymyr::reset",
    mutates_args=(
        "states", "task_ids", "steps", "episode_return", "episode_cost", "episode_over", "counts", "views", "goal_pos",
        "goal_neg", "count", "at_goal", "visited", "visited_count", "visited_status", "reset_counts", "start_ids",
        "start_length"
    ),
)
def reset(
    env: int,
    states: Tensor,
    task_ids: Optional[Tensor],
    steps: Tensor,
    episode_return: Tensor,
    episode_cost: Optional[Tensor],
    episode_over: Tensor,
    counts: Tensor,
    views: Tensor,
    goal_pos: Optional[Tensor],
    goal_neg: Optional[Tensor],
    count: Tensor,
    at_goal: Optional[Tensor],
    mask: Optional[Tensor],
    keep_goals: bool,
    visited: Optional[Tensor] = None,
    visited_count: Optional[Tensor] = None,
    visited_status: Optional[Tensor] = None,
    reset_counts: Optional[Tensor] = None,
    sample: bool = False,
    first_env: int = 0,
    instance_thresholds: Optional[Tensor] = None,
    start_ids: Optional[Tensor] = None,
    start_length: Optional[Tensor] = None,
) -> None:
    """``mymyr::reset``: resets the rows (all, or those with ``mask[i]``) in place into their instances ``task_ids``
    (set by the caller first, or with ``sample`` their next sampled ones of the distribution ``instance_thresholds``,
    None: the environment's sampler's, written into ``task_ids``): steps and the episode's record 0, the instance's goal
    masks unless ``keep_goals``, the cache, ``count`` and ``at_goal``; ``reset_counts[i]`` advances for every reset row.
    ``env`` is a :func:`register` handle; the tensors are the environment state of the module docstring. With a bank
    of starts the rows begin from their entries ``start_ids`` int32 [N] (set by the caller first, or with ``sample``
    drawn), whose state, instance, goal and length (``start_length`` [N]) they take."""
    reset_impl(env, states, task_ids, steps, episode_return, episode_cost, episode_over, counts, views, goal_pos,
               goal_neg, count, at_goal, mask, keep_goals, visited, visited_count, visited_status, reset_counts, sample,
               first_env, instance_thresholds, start_ids, start_length)


@reset.register_fake
def _(env, states, task_ids, steps, episode_return, episode_cost, episode_over, counts, views, goal_pos, goal_neg,
      count, at_goal, mask, keep_goals, visited=None, visited_count=None, visited_status=None, reset_counts=None,
      sample=False, first_env=0, instance_thresholds=None, start_ids=None, start_length=None):
    return None


@_op("mymyr::set_instance_weights", mutates_args=("thresholds",))
def set_instance_weights(env: int, weights: Tensor, thresholds: Tensor) -> None:
    """``mymyr::set_instance_weights``: the distribution of ``weights`` [I] float32 or float64 into ``thresholds`` [I]
    int32 (``InstanceSampler.thresholds``, as uint32 bits), the ``instance_thresholds`` of later resets and steps.
    ``env`` is a :func:`register` handle; both tensors are on its device, where the op waits for nothing and captures
    into CUDA graphs. Weights that are negative, not finite or all zero leave ``thresholds`` as it is: ValueError on the
    CPU, an error that ``check_errors`` reports on a device."""
    e, info = _env_info(env)
    if weights.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"mymyr: instance weights must be float32 or float64, not {weights.dtype}")
    shape = (info[6],)
    e._set_instance_weights_ptrs(_ptr(weights, "weights", weights.dtype, shape, info[0]), weights.dtype == torch.float64,
                                 _ptr(thresholds, "thresholds", torch.int32, shape, info[0]), _stream(weights))


@set_instance_weights.register_fake
def _(env, weights, thresholds):
    return None


def set_starts_impl(env: int, states: Tensor, task_ids: Tensor, goal_pos: Tensor, goal_neg: Tensor,
                    length: Optional[Tensor], valid: Optional[Tensor], mask: Optional[Tensor]) -> None:
    """The body of ``mymyr::set_starts``."""
    e, info = _env_info(env)
    dev, rw, w, B = info[0], info[1], info[2], e.num_starts
    p = [
        _ptr(states, "states", torch.int64, (B, rw), dev), _ptr(task_ids, "task_ids", torch.int32, (B,), dev),
        _ptr(goal_pos, "goal_pos", torch.int64, (B, w), dev), _ptr(goal_neg, "goal_neg", torch.int64, (B, w), dev),
        _ptr(length, "length", torch.int32, (B,), dev), _ptr(valid, "valid", torch.bool, (B,), dev),
        _ptr(mask, "mask", torch.bool, (B,), dev),
    ]  # fmt: skip
    e._set_starts_ptrs(p, _stream(states))


# start_ids is what orders these calls among the steps and resets that read the bank (torch.compile keeps the order of
# the ops that write one tensor); it is not written


@_op("mymyr::set_starts", mutates_args=("start_ids",))
def set_starts(env: int, start_ids: Tensor, states: Tensor, task_ids: Tensor, goal_pos: Tensor, goal_neg: Tensor,
               length: Optional[Tensor], valid: Optional[Tensor], mask: Optional[Tensor]) -> None:
    """``mymyr::set_starts``: entry k of the environment's bank of starts takes ``states[k]`` int64 [B, row_words],
    ``task_ids[k]`` int32, ``goal_pos[k]`` / ``goal_neg[k]`` int64 [B, words] and ``length[k]`` int32 (None: 0) where
    ``valid[k]`` and ``mask[k]`` bool (None: all); later resets and steps begin episodes from the new entries.
    ``env`` is a :func:`register` handle, ``start_ids`` the environment's tensor of that name (the call's place among
    its steps), the other tensors on its device. On a device's fast path the op waits for nothing and captures into CUDA
    graphs. A task id outside the table or a slot the instance does not have: ValueError on the CPU, and nothing is
    written; on a device that entry stays as it is and ``check_errors`` reports it."""
    set_starts_impl(env, states, task_ids, goal_pos, goal_neg, length, valid, mask)


@set_starts.register_fake
def _(env, start_ids, states, task_ids, goal_pos, goal_neg, length, valid, mask):
    return None


@_op("mymyr::set_starts_sync", mutates_args=("start_ids",), tags=_unsafe)
def set_starts_sync(env: int, start_ids: Tensor, states: Tensor, task_ids: Tensor, goal_pos: Tensor, goal_neg: Tensor,
                    length: Optional[Tensor], valid: Optional[Tensor], mask: Optional[Tensor]) -> None:
    """``mymyr::set_starts_sync``: :func:`set_starts` for environments whose calls synchronize (the device's general
    path); tagged ``cudagraph_unsafe``."""
    set_starts_impl(env, states, task_ids, goal_pos, goal_neg, length, valid, mask)


@set_starts_sync.register_fake
def _(env, start_ids, states, task_ids, goal_pos, goal_neg, length, valid, mask):
    return None


@_op("mymyr::owned_copy", mutates_args=())
def owned_copy(x: Tensor) -> Tensor:
    """``mymyr::owned_copy``: a new tensor with the values of ``x`` (:func:`owned`)."""
    return x.clone()


@owned_copy.register_fake
def _(x):
    return torch.empty_like(x)


def owned(x: Tensor) -> Tensor:
    """A copy of ``x`` that later writes to ``x`` leave as it is, also as an output of a compiled function. Between two
    in-place custom ops, torch's inductor takes a ``clone`` for a no-op: a function that only returns it would return
    a later write. It keeps the output of a custom op."""
    return owned_copy(x) if torch.compiler.is_compiling() and not x.requires_grad else x.clone()


@_op("mymyr::restore", mutates_args=("dst",))
def restore(env: int, dst: List[Tensor], src: List[Tensor], index: Optional[Tensor], mask: Optional[Tensor]) -> None:
    """``mymyr::restore``: row i of each of the environments' tensors ``dst`` (``task_ids``, ``counts``, then the other
    tensors of the state) takes row ``index[i]`` (int64 [N]; None: row i) of its saved tensor in ``src`` where
    ``mask[i]`` (bool [N]; None: everywhere). ``env`` is a :func:`register` handle; all tensors are contiguous and on
    its device, where the op waits for nothing and captures into CUDA graphs. An index outside ``src``: ValueError on
    the CPU, and nothing changes; on a device its row stays as it is and ``check_errors`` reports it."""
    e, info = _env_info(env)
    dev, S = info[0], info[3]
    if len(dst) < 2 or len(dst) != len(src):
        raise ValueError("mymyr: restore takes task_ids, counts and the other tensors of the state, and a saved tensor "
                         "for each")
    n, m = dst[0].shape[0], src[0].shape[0]
    to = [_ptr(dst[0], "task_ids", torch.int32, (n,), dev), _ptr(dst[1], "counts", torch.int32, (n, S), dev)]
    to += [_ptr(t, "dst", t.dtype, (n, *t.shape[1:]), dev) for t in dst[2:]]
    of = [_ptr(t, "src", like.dtype, (m, *like.shape[1:]), dev) for t, like in zip(src, dst)]
    row_bytes = [math.prod(t.shape[1:]) * t.element_size() for t in dst]
    e._restore_ptrs(n, m, to, of, row_bytes, _ptr(index, "index", torch.int64, (n,), dev),
                    _ptr(mask, "mask", torch.bool, (n,), dev), to[0], to[1], _stream(dev))


@restore.register_fake
def _(env, dst, src, index, mask):
    return None


@_op("mymyr::refresh", mutates_args=("counts", "views", "count", "at_goal"))
def refresh(
    env: int,
    states: Tensor,
    task_ids: Optional[Tensor],
    counts: Tensor,
    views: Tensor,
    goal_pos: Optional[Tensor],
    goal_neg: Optional[Tensor],
    count: Tensor,
    at_goal: Optional[Tensor],
) -> None:
    """``mymyr::refresh``: recomputes the cache, ``count`` and ``at_goal`` of states (task ids, goal masks) the
    caller wrote. ``env`` is a :func:`register` handle."""
    refresh_impl(env, states, task_ids, counts, views, goal_pos, goal_neg, count, at_goal)


@refresh.register_fake
def _(env, states, task_ids, counts, views, goal_pos, goal_neg, count, at_goal):
    return None


@_op("mymyr::refresh_sync", mutates_args=("counts", "views", "count", "at_goal"), tags=_unsafe)
def refresh_sync(
    env: int,
    states: Tensor,
    task_ids: Optional[Tensor],
    counts: Tensor,
    views: Tensor,
    goal_pos: Optional[Tensor],
    goal_neg: Optional[Tensor],
    count: Tensor,
    at_goal: Optional[Tensor],
) -> None:
    """``mymyr::refresh_sync``: :func:`refresh` for environments whose calls synchronize (the device's general path);
    tagged ``cudagraph_unsafe``."""
    refresh_impl(env, states, task_ids, counts, views, goal_pos, goal_neg, count, at_goal)


@refresh_sync.register_fake
def _(env, states, task_ids, counts, views, goal_pos, goal_neg, count, at_goal):
    return None


@_op(
    "mymyr::step",
    mutates_args=(
        "states", "task_ids", "steps", "episode_return", "episode_cost", "episode_over", "draws", "counts", "views",
        "count", "at_goal", "goal_pos", "goal_neg", "visited", "visited_count", "visited_status", "revisited",
        "reset_counts", "inputs", "start_ids", "start_length"
    ),
)
def step(
    env: int,
    states: Tensor,
    task_ids: Optional[Tensor],
    steps: Tensor,
    episode_return: Tensor,
    episode_cost: Optional[Tensor],
    episode_over: Tensor,
    draws: Tensor,
    counts: Tensor,
    views: Tensor,
    count: Tensor,
    at_goal: Optional[Tensor],
    goal_pos: Optional[Tensor],
    goal_neg: Optional[Tensor],
    action: Optional[Tensor],
    next_task_ids: Optional[Tensor],
    first_env: int,
    final: bool,
    inputs: List[Tensor],
    action_schema: Optional[Tensor] = None,
    action_binding: Optional[Tensor] = None,
    visited: Optional[Tensor] = None,
    visited_count: Optional[Tensor] = None,
    visited_status: Optional[Tensor] = None,
    revisited: Optional[Tensor] = None,
    reset_counts: Optional[Tensor] = None,
    instance_thresholds: Optional[Tensor] = None,
    start_ids: Optional[Tensor] = None,
    start_length: Optional[Tensor] = None,
) -> tuple[
    Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
    Tensor, Tensor, Tensor
]:
    """``mymyr::step``: one step of every environment in place, ``action`` [N] int64 (None: the random policy);
    label mode instead takes ``action_schema`` int32 [N] and ``action_binding`` int32 [N, L] with action=None.
    Autoresetting rows restart in ``next_task_ids[i]`` where given, else, with ``reset_counts``, in their next sampled
    instances of the distribution ``instance_thresholds`` (None: the environment's sampler's; every autoreset advances
    its row's counter). ``inputs``: the buffers of the environment's input providers ([] without providers), updated
    after the step. Returns (reward, terminated, truncated, goal, invalid, schema, binding, final_states, outcome,
    final_task_ids, final_steps, final_return, cost, final_cost); ``final_states`` is [N, row_words], the reached states
    before the autoreset, with ``final`` and [0, row_words] without. ``outcome`` to ``final_return`` describe the
    episode up to this step, before the autoreset: how it ended (``rl.Outcome``, uint8), its instance, steps and sum of
    rewards. An environment with costs takes ``episode_cost`` and gives ``cost`` [N] float32, the cost of this step's
    action, and ``final_cost`` [N] float32, the sum of the episode's; without it both are of shape [0]. With a bank of
    starts, ``next_task_ids`` names its entries, ``start_ids`` and ``start_length`` int32 [N] follow the autoresets, and
    the two last results ``final_start_ids`` and ``final_start_length`` int32 [N] are those of the episode up to this
    step; without a bank both are of shape [0]. The last result ``drawn`` int32 [N] of probabilistic tasks is the
    outcome of the row's action that the step drew (-1: no move); for deterministic tasks it is of shape [0]."""
    return step_impl(
        env, states, task_ids, steps, episode_return, episode_cost, episode_over, draws, counts, views, count, at_goal,
        goal_pos, goal_neg, action, next_task_ids, first_env, final, inputs, action_schema, action_binding, visited,
        visited_count, visited_status, revisited, reset_counts, instance_thresholds, start_ids, start_length,
    )  # fmt: skip


@step.register_fake
def _(
    env, states, task_ids, steps, episode_return, episode_cost, episode_over, draws, counts, views, count, at_goal,
    goal_pos, goal_neg, action, next_task_ids, first_env, final, inputs, action_schema=None, action_binding=None,
    visited=None, visited_count=None, visited_status=None, revisited=None, reset_counts=None, instance_thresholds=None,
    start_ids=None, start_length=None,
):  # fmt: skip
    return (_step_outputs(lookup(env).label_width, states, final) + _cost_outputs(states, episode_cost is not None)
            + _start_outputs(states, start_ids is not None) + _drawn_outputs(states, lookup(env).probabilistic))


@_op(
    "mymyr::step_sync",
    mutates_args=(
        "states", "task_ids", "steps", "episode_return", "episode_cost", "episode_over", "draws", "counts", "views",
        "count", "at_goal", "goal_pos", "goal_neg", "visited", "visited_count", "visited_status", "revisited",
        "reset_counts", "inputs", "start_ids", "start_length"
    ),
    tags=_unsafe,
)
def step_sync(
    env: int,
    states: Tensor,
    task_ids: Optional[Tensor],
    steps: Tensor,
    episode_return: Tensor,
    episode_cost: Optional[Tensor],
    episode_over: Tensor,
    draws: Tensor,
    counts: Tensor,
    views: Tensor,
    count: Tensor,
    at_goal: Optional[Tensor],
    goal_pos: Optional[Tensor],
    goal_neg: Optional[Tensor],
    action: Optional[Tensor],
    next_task_ids: Optional[Tensor],
    first_env: int,
    final: bool,
    inputs: List[Tensor],
    action_schema: Optional[Tensor] = None,
    action_binding: Optional[Tensor] = None,
    visited: Optional[Tensor] = None,
    visited_count: Optional[Tensor] = None,
    visited_status: Optional[Tensor] = None,
    revisited: Optional[Tensor] = None,
    reset_counts: Optional[Tensor] = None,
    instance_thresholds: Optional[Tensor] = None,
    start_ids: Optional[Tensor] = None,
    start_length: Optional[Tensor] = None,
) -> tuple[
    Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
    Tensor, Tensor, Tensor
]:
    """``mymyr::step_sync``: :func:`step` for environments whose calls synchronize (the device's general path);
    tagged ``cudagraph_unsafe``."""
    return step_impl(
        env, states, task_ids, steps, episode_return, episode_cost, episode_over, draws, counts, views, count, at_goal,
        goal_pos, goal_neg, action, next_task_ids, first_env, final, inputs, action_schema, action_binding, visited,
        visited_count, visited_status, revisited, reset_counts, instance_thresholds, start_ids, start_length,
    )  # fmt: skip


@step_sync.register_fake
def _(
    env, states, task_ids, steps, episode_return, episode_cost, episode_over, draws, counts, views, count, at_goal,
    goal_pos, goal_neg, action, next_task_ids, first_env, final, inputs, action_schema=None, action_binding=None,
    visited=None, visited_count=None, visited_status=None, revisited=None, reset_counts=None, instance_thresholds=None,
    start_ids=None, start_length=None,
):  # fmt: skip
    return (_step_outputs(lookup(env).label_width, states, final) + _cost_outputs(states, episode_cost is not None)
            + _start_outputs(states, start_ids is not None) + _drawn_outputs(states, lookup(env).probabilistic))


@_op("mymyr::random_actions", mutates_args=())
def random_actions(env: int, draws: Tensor, count: Tensor, first_env: int, max_actions: Optional[int]) -> Tensor:
    """``mymyr::random_actions``: the random policy's next choices [N] int64 at the draw counters (no step);
    ``max_actions`` (at least 1) caps the choice at that many actions, None does not."""
    return random_actions_impl(env, draws, count, first_env, max_actions)


@random_actions.register_fake
def _(env, draws, count, first_env, max_actions):
    return draws.new_empty(draws.shape[0], dtype=torch.int64)


# ------------------------------------------------------------------------------------------------ expansion


def _expansion_outputs(t: Any, states: Tensor, capacity: Any, derived: bool, rows: bool,
                       hashes: bool, noops: bool, drop_noops: bool) -> tuple[Tensor, ...]:
    n, rw = states.shape
    return (
        states.new_zeros((capacity, rw) if rows else (0, 0)),
        states.new_full((capacity,), -1, dtype=torch.int32),
        states.new_full((capacity,), -1, dtype=torch.int32),
        states.new_full((capacity, t.label_width), -1, dtype=torch.int32),
        states.new_zeros((capacity,) if rows else (0,), dtype=torch.bool),
        states.new_empty(n + 1, dtype=torch.int32),
        states.new_zeros((capacity, t.derived_words) if derived else (0, 0)),
        states.new_zeros((capacity,) if hashes else (0,)),
        states.new_zeros((capacity,) if noops or drop_noops else (0,), dtype=torch.bool),
        states.new_full((capacity,) if drop_noops else (0,), -1, dtype=torch.int32),
        states.new_zeros(1, dtype=torch.int32),
    )


@_op("mymyr::expand_flat", mutates_args=(), tags=_unsafe)
def expand_flat(
    table: int, states: Tensor, task_ids: Optional[Tensor], capacity: Optional[int] = None,
    witness_pruning: bool = False, derived: bool = False, rows: bool = True,
    hashes: bool = False, noops: bool = False, drop_noops: bool = False, canonical_order: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Flat CSR expansion: succ, parent, schema, binding, goal, offsets, derived, succ_hash, noop, index, status.

    Absent fields are empty tensors. Capacity bounds the count before dropping; status bit 0 reports overflow,
    bit 1 invalid input or insufficient row width, bit 2 (with bit 1) a successor's numeric value that is not an int32
    (i32 storage; where the call waits for the device, it raises ``OverflowError`` instead). A CUDA capacity call has
    no host wait and captures after warm-up.
    Label-only calls (rows=False) build requested digests without storing successor rows. ``canonical_order`` and
    ``witness_pruning`` are ``rl.expand``'s; pass an environment's own to list its successors by action index.
    """
    t = lookup(table)
    if derived and not rows:
        raise ValueError("mymyr: derived outputs require successor rows")
    dynamic_labels = capacity is None and not rows
    if dynamic_labels:
        offsets = states.new_empty(states.shape[0] + 1, dtype=torch.int32)
        counted = mymyr.rl.expand_into(t, states, task_ids, offsets=offsets,
                                      witness_pruning=witness_pruning, canonical_order=canonical_order,
                                      stream=_stream(states))
        capacity = counted["generated"]
    if capacity is None:
        x = mymyr.rl.expand(t, states, task_ids, words=states.shape[1] - t.numeric_words, goal=rows,
                            derived=derived, hashes=hashes, noops=noops, drop_noops=drop_noops,
                            witness_pruning=witness_pruning, canonical_order=canonical_order, stream=_stream(states))
        empty = states.new_empty(0)
        return (x.succ if rows else states.new_empty((0, 0)), x.parent, x.schema, x.binding,
                x.goal if rows else empty.bool(), x.offsets, x.derived if derived else states.new_empty((0, 0)),
                x.succ_hash if hashes else empty, x.noop if noops or drop_noops else empty.bool(),
                x.index if drop_noops else empty.int(), states.new_full((1,), int(x.overflow), dtype=torch.int32))
    out = _expansion_outputs(t, states, capacity, derived, rows, hashes, noops, drop_noops)
    succ, parent, schema, binding, goal, offsets, der, digest, noop, index, status = out
    result = mymyr.rl.expand_into(
        t, states, task_ids, succ=succ if rows else None, parent=parent, schema=schema, binding=binding,
        goal=goal if rows else None, offsets=offsets, derived=der if derived else None,
        succ_hash=digest if hashes else None, noop=noop if noops or drop_noops else None,
        index=index if drop_noops else None, drop_noops=drop_noops,
        status=status if states.is_cuda and not dynamic_labels else None, stream=_stream(states),
        witness_pruning=witness_pruning, canonical_order=canonical_order,
    )
    if not states.is_cuda or dynamic_labels:
        status.fill_(int(result["overflow"]) | (2 if result["words_needed"] > states.shape[1] - t.numeric_words else 0))
    elif rows:
        # the device's capturable form evaluates goal and axioms on the zero rows past the total: pad them as the
        # host does, without a host read of the total
        live = torch.arange(capacity, device=states.device) < offsets[-1]
        goal.logical_and_(live)
        if derived:
            der.masked_fill_(~live[:, None], 0)
    if dynamic_labels:
        count = result["total"]
        return tuple(x if i in (5, 10) else x[:count] for i, x in enumerate(out))
    return out


@expand_flat.register_fake
def _(table, states, task_ids, capacity=None, witness_pruning=False, derived=False, rows=True,
      hashes=False, noops=False, drop_noops=False, canonical_order=True):
    m = torch.library.get_ctx().new_dynamic_size() if capacity is None else capacity
    return _expansion_outputs(lookup(table), states, m, derived, rows, hashes, noops, drop_noops)


def _pad_expansion(flat: tuple[Tensor, ...], states: Tensor, k: int, rows: bool, derived: bool,
                   hashes: bool, noops: bool, drop_noops: bool) -> tuple[Tensor, ...]:
    succ, parent, schema, binding, goal, offsets, der, digest, noop, index, status = flat
    n = states.shape[0]
    pos = offsets[:-1, None].to(torch.int64) + torch.arange(k, device=states.device)
    counts = offsets[1:] - offsets[:-1]
    valid = (torch.arange(k, device=states.device) < counts[:, None]) & (pos < schema.shape[0])
    at = pos.clamp(0, max(schema.shape[0] - 1, 0))
    # A sentinel makes gathering safe even for capacity zero.
    def gather(x, fill=0):
        extra = x.new_full((1, *x.shape[1:]), fill)
        padded = torch.cat((x, extra), dim=0)
        selected = padded[torch.where(valid, at, x.shape[0])]
        mask = valid.reshape((*valid.shape, *((1,) * (x.ndim - 1))))
        return torch.where(mask, selected, torch.full_like(selected, fill))
    status = status | torch.any(counts > k).to(torch.int32).reshape(1)
    return (gather(succ) if rows else succ, gather(parent, -1), gather(schema, -1), gather(binding, -1),
            gather(goal) if rows else goal, offsets, gather(der) if derived else der,
            gather(digest) if hashes else digest, gather(noop) if noops or drop_noops else noop,
            gather(index, -1) if drop_noops else index, status)


@_op("mymyr::expand", mutates_args=(), tags=_unsafe)
def expand(
    table: int, states: Tensor, task_ids: Optional[Tensor], k: int, witness_pruning: bool = False,
    derived: bool = False, rows: bool = True, hashes: bool = False, noops: bool = False,
    drop_noops: bool = False, capacity: Optional[int] = None, canonical_order: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Padded [N, k] expansion with the same eleven fields as expand_flat; offsets remain CSR counts.

    Capacity bounds successors before dropping and makes CUDA calls capturable after warm-up. Parent -1 marks
    padding; hashes/noop pad with zero/False, and canonical indices with -1. Status also reports counts above k.
    """
    if k <= 0:
        raise ValueError("mymyr: expand needs k > 0")
    flat = expand_flat(table, states, task_ids, capacity, witness_pruning, derived, rows, hashes, noops, drop_noops,
                       canonical_order)
    return _pad_expansion(flat, states, k, rows, derived, hashes, noops, drop_noops)


@expand.register_fake
def _(table, states, task_ids, k, witness_pruning=False, derived=False, rows=True,
      hashes=False, noops=False, drop_noops=False, capacity=None, canonical_order=True):
    n, rw = states.shape
    t = lookup(table)
    return (
        states.new_empty((n, k, rw) if rows else (0, 0)),
        states.new_empty((n, k), dtype=torch.int32),
        states.new_empty((n, k), dtype=torch.int32),
        states.new_empty((n, k, t.label_width), dtype=torch.int32),
        states.new_empty((n, k) if rows else (0,), dtype=torch.bool),
        states.new_empty(n + 1, dtype=torch.int32),
        states.new_empty((n, k, t.derived_words) if derived else (0, 0)),
        states.new_empty((n, k) if hashes else (0,)),
        states.new_empty((n, k) if noops or drop_noops else (0,), dtype=torch.bool),
        states.new_empty((n, k) if drop_noops else (0,), dtype=torch.int32),
        states.new_empty(1, dtype=torch.int32),
    )


# ------------------------------------------------------------------------------------------------ encoding


@_op("mymyr::bounded_actions", mutates_args=())
def bounded_actions(
    encoder: int, states: Tensor, task_ids: Optional[Tensor], actions: int, successors: Optional[int] = None,
    drop_noops: bool = False, witness_pruning: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """The expansion rows that the actions of an encoding of ``states`` [N, W] (CPU or CUDA rows) by the
    :func:`register`-ed ``FlatRelationEncoder`` ``encoder`` stand for, labels only: ``labels`` int32 [2, M] (parent
    and schema; [3, M] with index as the third row with ``drop_noops``), binding [M, label_width], offsets [N + 1],
    succ_hash (int64 [M]), noop (bool [M]), the int32 status [1], and for an encoder whose definition reads the states
    that the actions lead to those states, succ int64 [M, words] (else [0, words]).

    The row arrays have the rows that ``actions`` encoded actions can stand for (their number times the largest number
    of schemas that share an action relation; an action with a node is an entity, so the entity capacity bounds them,
    and one without a node has the arguments of its tuple) and are zero past the kept rows (unlike
    ``expand_flat``'s padding, so that the rows past them index nothing out of range). ``successors`` bounds
    the successors before ``drop_noops`` drops the no-op rows (default: the rows of the arrays). Status bit 0 reports
    more successors than that or more kept rows than the arrays have, bit 1 an invalid row; pass the arrays and the
    status (and succ) to ``encode_flat`` (``action_*``), whose batch then reports the overflow. ``witness_pruning`` is
    ``rl.expand``'s: an environment's own makes the rows its actions. Nothing waits for the device and
    the op allocates only its outputs and scratch that a captured call keeps, so it captures into CUDA graphs (warm it
    on the capture stream first)."""
    from mymyr.encoding._device_actions import bounded_actions as bounded

    x = bounded(lookup(encoder), states, task_ids, actions, successors=successors, hashes=True, noops=True,
                drop_noops=drop_noops, witness_pruning=witness_pruning)
    succ = states.new_empty((0, _table_words(lookup(encoder)))) if x.succ is None else x.succ
    return x.labels, x.binding, x.offsets, x.succ_hash, x.noop, x.status, succ


def _table_words(encoder: Any) -> int:
    from mymyr.encoding._device_actions import table_of

    return int(table_of(encoder).words)


@bounded_actions.register_fake
def _(encoder, states, task_ids, actions, successors=None, drop_noops=False, witness_pruning=False):
    from mymyr.encoding._device_actions import action_capacity, table_of

    enc = lookup(encoder)
    rows = action_capacity(enc, actions)
    i32 = dict(dtype=torch.int32)
    return (states.new_empty((3 if drop_noops else 2, rows), **i32),
            states.new_empty((rows, table_of(enc).label_width), **i32), states.new_empty(states.shape[0] + 1, **i32),
            states.new_empty(rows, dtype=torch.int64), states.new_empty(rows, dtype=torch.bool),
            states.new_empty(1, **i32),
            states.new_empty((rows if _device.layout_of(enc).reads_after else 0, _table_words(enc))))


def _encode_flat_outputs(
    encoder: int, states: Tensor, graphs: int, entities: int, args: int, targets: int, history: int, numeric: int,
    static_instances: int, static_args: int,
) -> list[Tensor]:
    layout = _device.layout_of(lookup(int(encoder)))
    n = states.shape[0] if states.ndim == 2 else 1
    if n > graphs:
        raise ValueError("mymyr: encoding: the batch has more graphs than the output capacity")
    specs = layout.specs(torch, n, entities, args, targets, history, numeric=numeric,
                         static_instances=static_instances, static_args=static_args)
    return [torch.empty(specs[name][0], dtype=specs[name][1], device=states.device) for name in _device._OUTPUTS]


@_op("mymyr::encode_flat", mutates_args=())
def encode_flat(
    encoder: int,
    states: Tensor,
    task_ids: Optional[Tensor],
    derived: Optional[Tensor],
    goal_pos: Optional[Tensor],
    goal_neg: Optional[Tensor],
    goal_derived_pos: Optional[Tensor],
    goal_derived_neg: Optional[Tensor],
    subgoal_pos: Optional[Tensor],
    subgoal_neg: Optional[Tensor],
    subgoal_derived_pos: Optional[Tensor],
    subgoal_derived_neg: Optional[Tensor],
    history_pos: Optional[Tensor],
    history_neg: Optional[Tensor],
    history_dt: Optional[Tensor],
    history_count: Optional[Tensor],
    history_derived_pos: Optional[Tensor],
    history_derived_neg: Optional[Tensor],
    graphs: int,
    entities: int,
    args: int,
    targets: int,
    history: int,
    numeric: int = 0,
    static_instances: int = 0,
    static_args: int = 0,
    action_schema: Optional[Tensor] = None,
    action_binding: Optional[Tensor] = None,
    action_offsets: Optional[Tensor] = None,
    action_parent: Optional[Tensor] = None,
    node_offsets: Optional[Tensor] = None,
    edge_offsets: Optional[Tensor] = None,
    edge_src: Optional[Tensor] = None,
    edge_dst: Optional[Tensor] = None,
    edge_schema: Optional[Tensor] = None,
    edge_binding: Optional[Tensor] = None,
    action_succ: Optional[Tensor] = None,
    expand_actions: bool = False,
    action_index: Optional[Tensor] = None,
    action_status: Optional[Tensor] = None,
    goal_constants: Optional[Tensor] = None,
    subgoal_constants: Optional[Tensor] = None,
    history_action_schema: Optional[Tensor] = None,
    history_action_binding: Optional[Tensor] = None,
    previous: Optional[Tensor] = None,
    previous_derived: Optional[Tensor] = None,
) -> list[Tensor]:
    """``mymyr::encode_flat``: ``FlatRelationEncoder.encode`` of the device rows ``states`` [N, W] (int64 words; the
    other arguments as in ``encode``: ``task_ids`` int32 [N], ``derived`` [N, D], the goal masks [N or 1, W] and
    [N or 1, D], the subgoal layers [N or 1, L, W] (and [N or 1, L, D]), the history masks [N, H, W] (and [N, H, D]),
    ``history_dt`` int32 [N, H] and ``history_count`` int32 [N] or None) with the capacities ``graphs``, ``entities``,
    ``args``, ``targets``, ``history`` and ``numeric`` (0 for an absent lane); shared statics also take
    ``static_instances`` and ``static_args``, and ``static_sizes`` holds their device counts [instances, tuples, args].
    ``encoder`` is a :func:`register` handle of the encoder. Returns the 29 arrays of ``DeviceFlatBatch.array_names``
    (arrays that the schema does not
    store are empty) with ``sizes`` last; ``DeviceFlatBatch.from_arrays`` wraps them. A batch exceeding ``graphs``
    raises before launch. Nothing waits for the device, and a batch that exceeds its array capacities is all zero with
    the overflow flags in ``sizes``. Warm it on the capture stream to acquire its context before capturing a CUDA
    graph, and keep the encoder registered and input owners alive while the graph can replay. Scratch belongs to
    torch's allocator and needs no reservation. Horizon schemas take node/edge arrays, or parent ``states`` with
    ``action_succ`` and expansion labels to build depth-one transitions; ``derived`` is per node for a horizon schema.
    ``expand_actions=True`` expands observation actions into buffers bounded by the actions that the capacities hold
    (an entity each, or for actions without nodes their arguments) and the schema multiplicity, with device overflow
    status; it requires asynchronous expansion. It takes no explicit action or
    horizon arrays. Explicit expansion rows (``action_schema``, ``action_binding``, ``action_offsets``, optionally
    ``action_parent``) may carry ``action_index``, each row's position in its state's full canonical successor order
    (``mymyr::expand_flat``'s ``index`` with ``drop_noops``: the ``entity_ref`` of its action entity), and
    ``action_status``, the expansion's int32 or int64 device status word [1] (bit 0 overflow, bit 1 invalid input),
    which the batch's overflow flags then report (capacity, invalid row): such a batch is all zero. ``goal_constants``
    and ``subgoal_constants`` (int32 [N or 1, K, C]) are the constant literals of the goals and the subgoal layers
    (``GoalMasks.constants``, ``LayerMasks.constants``). ``history_action_schema`` int32 [N, H] and
    ``history_action_binding`` int32 [N, H, B] are the actions of the history steps (``history_masks``' last two
    arrays, for ``history_actions=True``); with them the history masks may be None (steps of actions alone).
    ``previous`` [N, W] is the state before each row, which an encoder with added or kept parts of the goals needs
    (``encoder.reads_previous``), and ``previous_derived`` [N, D] its derived words (None: evaluated here). The
    arguments after ``numeric`` are passed by keyword."""
    goals = (goal_pos, goal_neg, goal_derived_pos, goal_derived_neg)
    given = [g for g in goals if g is not None]
    if len(given) not in (0, 2, 4) or any(goals[k] is None for k in range(len(given))):
        raise ValueError("mymyr: encoding: goals are (goal_pos, goal_neg) or all four masks")
    if goal_constants is not None and not given:
        raise ValueError("mymyr: encoding: goal_constants need the goal masks")
    enc = lookup(encoder)
    caps = _device._capacities(
        {"entities": entities, "graphs": graphs, "args": args, "targets": targets, "history": history, "numeric": numeric,
         "static_instances": static_instances, "static_args": static_args},
        _device.layout_of(enc),
    )
    subgoals = _layer_tuple(
        "subgoals", (subgoal_pos, subgoal_neg), (subgoal_derived_pos, subgoal_derived_neg), ()
    )
    if subgoal_constants is not None and subgoals is None:
        raise ValueError("mymyr: encoding: subgoal_constants need the subgoal masks")
    subgoals = _with_constants(subgoals, subgoal_constants)
    steps = _history_tuple((history_pos, history_neg), (history_derived_pos, history_derived_neg),
                           (history_dt, history_count), (history_action_schema, history_action_binding))
    actions = None
    if expand_actions:
        if any(a is not None for a in (action_schema, action_binding, action_offsets, action_parent, action_succ,
                                      action_index, action_status, node_offsets, edge_offsets, edge_src, edge_dst,
                                      edge_schema, edge_binding)):
            raise ValueError("mymyr: encoding: expand_actions takes no explicit action or horizon arrays")
        from mymyr.encoding._device_actions import actions_bound, bounded_actions
        actions = bounded_actions(enc, states, task_ids,
                                  actions_bound(enc, {"graphs": graphs, "entities": entities, "args": args}))
    if any(a is not None for a in (action_schema, action_binding, action_offsets, action_parent, action_succ,
                                   action_index, action_status)):
        if any(a is None for a in (action_schema, action_binding, action_offsets)):
            raise ValueError("mymyr: encoding: actions need schema, binding and offsets")
        from types import SimpleNamespace
        actions = SimpleNamespace(schema=action_schema, binding=action_binding, offsets=action_offsets,
                                  parent=action_parent, succ=action_succ, index=action_index, status=action_status)
    horizon = None
    if node_offsets is not None:
        if steps is not None or actions is not None:
            raise ValueError("mymyr: encoding: horizons take edge labels and no history or expansion rows")
        from mymyr.encoding import HorizonView
        horizon = HorizonView(states, node_offsets, edge_offsets, edge_src, edge_dst, edge_schema,
                              edge_binding, task_ids)
    elif enc.options["horizon_mode"] is not None:
        if actions is None or action_succ is None or steps is not None:
            raise ValueError("mymyr: encoding: a horizon op needs node offsets and edges, or successor rows and "
                             "expansion labels")
        from mymyr.encoding._device_horizon import build_horizon
        horizon = build_horizon(enc, states, task_ids, actions, merge=False)
        actions = None
    arrays = _device.encode_arrays(
        enc, states, task_ids, derived, _with_constants(tuple(given) or None, goal_constants), caps,
        subgoals=subgoals, history=steps, actions=actions, horizon=horizon, previous=previous,
        previous_derived=previous_derived
    )
    return [arrays[name] for name in _device.DeviceFlatBatch.array_names]


def _with_constants(masks: Optional[tuple], constants: Optional[Tensor]) -> Optional[tuple]:
    """The masks of the op's goals or subgoal layers with their constant literals (None: without)."""
    if masks is None or constants is None:
        return masks
    out = _device._ConstantMasks(masks)
    out.constants = constants
    return out


def _history_tuple(masks: tuple, derived: tuple, rest: tuple, actions: tuple) -> Optional[tuple]:
    """The ``history`` argument of ``encode`` from the operands of the op: (pos, neg, dt, count, derived_pos,
    derived_neg) and, with the steps' actions, (action_schema, action_binding) after them (None when absent)."""
    if all(a is None for a in actions):
        return _layer_tuple("history", masks, derived, rest)
    if any(a is None for a in actions):
        raise ValueError("mymyr: encoding: the history actions need their schema and their binding")
    if (masks[0] is None) != (masks[1] is None) or (derived[0] is None) != (derived[1] is None):
        raise ValueError("mymyr: encoding: the history masks come in pairs (positive and negative)")
    return (*masks, *rest, *derived, *actions)


def _layer_tuple(name: str, masks: tuple, derived: tuple, rest: tuple) -> Optional[tuple]:
    """The ``subgoals`` or ``history`` argument of ``encode`` from the operands of the op: the masks, then for the
    history (dt, count) and the derived masks (None when the pair is absent)."""
    if all(m is None for m in (*masks, *derived, *rest)):
        return None
    if (masks[0] is None) != (masks[1] is None) or (derived[0] is None) != (derived[1] is None):
        raise ValueError(f"mymyr: encoding: the {name} masks come in pairs (positive and negative)")
    if masks[0] is None:
        raise ValueError(f"mymyr: encoding: the {name} need their masks over the fluent slots")
    if name == "history":
        return (*masks, *rest, *(derived if derived[0] is not None else ()))
    return (*masks, *(derived if derived[0] is not None else ()))


@encode_flat.register_fake
def _(
    encoder, states, task_ids, derived, goal_pos, goal_neg, goal_derived_pos, goal_derived_neg, subgoal_pos, subgoal_neg,
    subgoal_derived_pos, subgoal_derived_neg, history_pos, history_neg, history_dt, history_count,
    history_derived_pos, history_derived_neg, graphs, entities, args, targets, history, numeric=0,
    static_instances=0, static_args=0,
    action_schema=None, action_binding=None, action_offsets=None, action_parent=None,
    node_offsets=None, edge_offsets=None, edge_src=None, edge_dst=None, edge_schema=None, edge_binding=None,
    action_succ=None,
    expand_actions=False,
    action_index=None,
    action_status=None,
    goal_constants=None,
    subgoal_constants=None,
    history_action_schema=None,
    history_action_binding=None,
    previous=None,
    previous_derived=None,
):  # fmt: skip
    if node_offsets is not None:
        states = states[:node_offsets.shape[0] - 1]
    return _encode_flat_outputs(encoder, states, graphs, entities, args, targets, history, numeric, static_instances,
                                static_args)


# ------------------------------------------------------------------------------------------------ the call signature
# mymyr::encode_flat_v2 passes the operands of an encoder's call signature (mymyr.encoding._call) as one positional
# list. A variant (presence bitmap) bound for one shape is made once per encoder, device and shape: a HostCall on the
# CPU, a prepared device encode on CUDA (made outside any capture: warm the shape before capturing it).

_CALL_DTYPES = {"uint64": torch.int64, "int64": torch.int64, "int32": torch.int32, "uint8": torch.uint8}
_calls_lock = threading.Lock()
_calls: "weakref.WeakKeyDictionary[Any, dict]" = weakref.WeakKeyDictionary()
_CALLS_PER_ENCODER = 64


def _call_variant(enc: Any, operands: list) -> tuple[Any, Any, tuple, list]:
    """The encoder's call template, the variant of ``operands``, its presence bitmap and its operands: those given,
    with the required inputs that a call without rows leaves out as empty tensors."""
    from mymyr.encoding import _call

    t = _call.template(enc)
    if len(operands) != len(t.names) + 1:
        raise ValueError(f"mymyr: encoding: encode_flat_v2 takes {len(t.names) + 1} operands, the encoder's logical "
                         f"operands ({', '.join(t.names)}) and the live rows, not {len(operands)}")
    states = operands[t.index["states"]]
    if states is not None and t.required:
        operands = list(operands)
        t.complete(operands, states.shape[0], lambda shape, dtype: states.new_empty(shape, dtype=_CALL_DTYPES[dtype]))
    present = tuple(o is not None for o in operands)
    return t, t.variant(present), present, operands


def _call_capacities(t: Any, capacities: list) -> tuple[int, ...]:
    if len(capacities) != 4 + len(t.collections):
        raise ValueError(f"mymyr: encoding: encode_flat_v2 takes the capacities entities, args, targets, history"
                         f"{', then one per collection' if t.collections else ''} ({4 + len(t.collections)}), not "
                         f"{len(capacities)}")
    return tuple(int(c) for c in capacities)


def _bound_call(enc: Any, key: tuple, make: Any) -> Any:
    with _calls_lock:
        calls = _calls.get(enc)
        if calls is None:
            calls = _calls[enc] = {}
        call = calls.get(key)
    if call is None:
        call = make()
        with _calls_lock:
            if len(calls) >= _CALLS_PER_ENCODER:
                calls.pop(next(iter(calls)))
            call = calls.setdefault(key, call)
    return call


@_op("mymyr::encode_flat_v2", mutates_args=())
def encode_flat_v2(encoder: int, operands: list[Optional[Tensor]], capacities: list[int],
                   threads: int = 1) -> list[Tensor]:
    """``mymyr::encode_flat_v2``: the encoding of rows by a ``FlatRelationEncoder`` (``register`` handle) through its
    call signature (``mymyr.encoding.call_signature``, version 2, with u64 words and sizes). ``operands`` has one entry
    per operand of the encoder's logical signature (``encoder.signature["operands"]``: the core arrays, then the
    definition's inputs by name), then the live rows; None for an absent operand (which operands are given selects the
    variant; a given operand may be empty, and a call without rows may leave out the definition's required inputs).
    Word operands are int64 bit patterns, counts, ids, objects and fields int32, the live rows int64 [1] (only the
    first ``clamp(live, 0, N)`` rows are graphs). ``capacities``: entities, args, targets, history, then one per
    collection of the definition in its order. Returns the variant's results: the arrays the schema stores in the
    order of the flat batch, each collection's offsets, entity ids and fields, then ``sizes`` int64 (the six size
    words, then each collection's entities), all on the rows' device (CPU or CUDA). ``threads`` is the CPU encoder's
    worker count (0: one per hardware thread). Nothing waits for the device, and a CUDA call captures in a CUDA graph
    once its shape has been called outside the capture; keep the encoder registered and the inputs alive while a
    graph can replay. A batch past a capacity, its index type or with an invalid row is zero but for ``sizes``."""
    enc = lookup(encoder)
    t, v, present, operands = _call_variant(enc, operands)
    caps = _call_capacities(t, capacities)
    states = operands[t.index["states"]]
    device = states.device
    arrays = []
    for op, slot in zip(v.signature["operands"], v.slots, strict=True):
        a = operands[slot]
        want = _CALL_DTYPES[op["dtype"]]
        if a.dtype != want or a.device != device:
            raise ValueError(f"mymyr: encoding: the operand '{op['name']}' of encode_flat_v2 is {want} on {device}, "
                             f"not {a.dtype} on {a.device}")
        arrays.append(a.contiguous())
    extents = tuple(tuple(a.shape) for a in arrays)
    key = (present, extents, caps, device)
    if device.type == "cuda":
        native = _device._device_encoder(enc, device.index)
        call = _bound_call(enc, key, lambda: native.prepare_call(list(present[:-1]), present[-1],
                                                                 [list(e) for e in extents], list(caps[:4]),
                                                                 list(caps[4:])))
    else:
        from mymyr._core import _encoding

        call = _bound_call(enc, key, lambda: _encoding.HostCall(enc, list(present[:-1]), "words", present[-1],
                                                                [list(e) for e in extents], list(caps[:4]),
                                                                list(caps[4:])))
    results = [torch.empty(tuple(shape), dtype=_CALL_DTYPES[dtype], device=device)
               for shape, (_, dtype, _) in zip(call.results, v.results, strict=True)]
    pointers = [a.data_ptr() for a in arrays]
    result_pointers = [r.data_ptr() for r in results]
    if device.type == "cuda":
        scratch = torch.empty(call.scratch_bytes + 256, dtype=torch.uint8, device=device)
        address = (scratch.data_ptr() + 255) // 256 * 256
        call.encode(_stream(device), pointers, result_pointers, address, call.scratch_bytes)
    else:
        call.encode(pointers, result_pointers, threads)
    return results


@encode_flat_v2.register_fake
def _(encoder, operands, capacities, threads=1):
    t, v, _, operands = _call_variant(lookup(int(encoder)), operands)
    caps = _call_capacities(t, capacities)
    states = operands[t.index["states"]]
    values = t.values(states.shape[0], caps)
    return [states.new_empty(shape, dtype=_CALL_DTYPES[dtype])
            for shape, (_, dtype, _) in zip(v.result_shapes(values), v.results, strict=True)]


@_op("mymyr::literal_slots", mutates_args=())
def literal_slots(encoder: int, predicates: Tensor, objects: Tensor,
                  task_ids: Optional[Tensor] = None) -> list[Tensor]:
    """CUDA literal lookup on a registered encoder: kinds uint8 [N], slots int32 [N], status int64 scalar.

    Predicate ids are table domain predicate ids; objects [N, k] are instance-local with -1 padding. task_ids is
    int32 [N] or None over one instance. Status value 4 reports invalid literals. Warm on the capture stream and
    retain the registered encoder and buffers through the last replay; no host synchronization occurs.
    """
    from mymyr.encoding._device_literals import slots
    return list(slots(lookup(encoder), predicates, objects, task_ids))


@literal_slots.register_fake
def _(encoder, predicates, objects, task_ids=None):
    return [predicates.new_empty(predicates.shape, dtype=torch.uint8),
            predicates.new_empty(predicates.shape, dtype=torch.int32),
            predicates.new_empty((), dtype=torch.int64)]


def literal_keys(encoder: int, predicates: Tensor, objects: Tensor, positive: Any = True, level: Any = 0,
                 task_ids: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
    """``mymyr.encoding.literal_keys`` of CUDA tensors on a registered encoder, in the ops that torch.compile traces:
    the keys int32 [N] (-1 for a literal without a slot) and the status of ``literal_slots``. ``positive`` is a bool or
    bool [N], ``level`` an int or integers [N]."""
    from mymyr.encoding._goals import key_of_slots

    kinds, slots, status = literal_slots(encoder, predicates, objects, task_ids)
    return key_of_slots(kinds, slots, positive, level, status)


@_op("mymyr::goal_masks_of", mutates_args=())
def goal_masks_of(source: int, keys: Tensor, task_ids: Optional[Tensor] = None,
                  fluent_only: bool = False) -> list[Tensor]:
    """``mymyr.encoding.goal_masks_of`` of a registered encoder or task source: pos, neg, derived_pos, derived_neg
    (int64 [N, W/D], width zero without derived slots or with ``fluent_only``) and status, an int64 scalar.

    A key that names no literal, and with ``fluent_only`` (the goals of an environment) one of a derived predicate,
    raises ValueError on the CPU; on CUDA it sets the status to 4 and gives an empty goal.
    The first CUDA call with ``task_ids`` uploads a table for every stream: make one before a CUDA graph capture, and
    retain the registered source through the last replay. No host synchronization occurs.
    """
    from mymyr.encoding._goals import goal_masks_of as masks_of

    goals = masks_of(lookup(source), keys, task_ids, fluent_only=fluent_only)
    empty = keys.new_empty((keys.shape[0], 0), dtype=torch.int64)
    derived = goals[2:] or (empty, empty.clone())
    status = goals.status
    return [*goals[:2], *derived, keys.new_zeros((), dtype=torch.int64) if status is None else status]


@goal_masks_of.register_fake
def _(source, keys, task_ids=None, fluent_only=False):
    from mymyr.encoding._goals import _slots_of

    info = _slots_of(lookup(int(source)))
    derived = 0 if fluent_only else info.derived_words
    return [*(keys.new_empty((keys.shape[0], words), dtype=torch.int64)
              for words in (info.words, info.words, derived, derived)),
            keys.new_empty((), dtype=torch.int64)]


@_op("mymyr::literal_masks", mutates_args=())
def literal_masks(encoder: int, predicates: Tensor, objects: Tensor, positive: Tensor, rows: Tensor,
                  num_rows: int, task_ids: Optional[Tensor] = None, layers: Optional[Tensor] = None,
                  num_layers: int = 1) -> list[Tensor]:
    """CUDA literal masks: pos, neg, derived_pos, derived_neg, unsatisfiable, status.

    The four masks are int64 [num_rows, W/D], or [num_rows, num_layers, W/D] with layers. Derived masks have width
    zero without derived slots. Signs are bool [N]; ids, rows and layers are contiguous int32 on the same device.
    task_ids is per output row. Fixed false literals set unsatisfiable (bool); invalid entries are skipped and set
    status (int64 scalar) to 4. Outputs have fixed shapes and allocate on torch's current stream. Warm on the capture
    stream and retain the registered encoder and buffers through the last replay.
    """
    from mymyr.encoding._device_literals import masks
    return masks(lookup(encoder), predicates, objects, positive, rows, num_rows, task_ids, layers, num_layers)


@literal_masks.register_fake
def _(encoder, predicates, objects, positive, rows, num_rows, task_ids=None, layers=None, num_layers=1):
    table = mymyr.rl.as_table(lookup(int(encoder)).table)
    shape = (num_rows,) if layers is None else (num_rows, num_layers)
    return [*(predicates.new_empty((*shape, words), dtype=torch.int64)
              for words in (table.words, table.words, table.derived_words, table.derived_words)),
            predicates.new_empty(shape, dtype=torch.bool), predicates.new_empty((), dtype=torch.int64)]


@_op("mymyr::match_first", mutates_args=())
def match_first(templates: int, rows: Tensor, task_ids: Optional[Tensor] = None, first: bool = False,
                derived: Optional[Tensor] = None, capacity: Optional[int] = None,
                max_steps: Optional[int] = 100_000_000) -> list[Tensor]:
    """Lifted matching on registered host or uploaded templates; found, binding, template, count, status.

    Shapes and canonical binding order are those of mymyr.rl.match_first. Upload before capture and retain the
    registered templates through the last replay. Output capacity is static; no host read of device counts occurs.
    """
    from mymyr.rl._match import _match
    return list(_match(rows, task_ids, lookup(templates), first, derived, capacity, max_steps=max_steps))


@match_first.register_fake
def _(templates, rows, task_ids=None, first=False, derived=None, capacity=None, max_steps=100_000_000):
    t = lookup(int(templates))
    width = (1 if first else t.capacity) if capacity is None else capacity
    shape = (rows.shape[0],) if first else (rows.shape[0], width)
    return [rows.new_empty(shape, dtype=torch.bool),
            rows.new_empty((*shape, t.max_vars), dtype=torch.int32),
            rows.new_empty(shape, dtype=torch.int32), rows.new_empty((rows.shape[0],), dtype=torch.int32),
            rows.new_empty((), dtype=torch.int64)]


def her_relabel_lifted_impl(templates: int, states: Tensor, done: Tensor, task_ids: Optional[Tensor],
                            prev_states: Tensor, max_segments: int, max_generated: Optional[int] = None,
                            step_reward: float = 0.0, goal_reward: float = 1.0, words: Optional[int] = None,
                            derived: Optional[Tensor] = None, prev_derived: Optional[Tensor] = None,
                            max_steps: Optional[int] = 100_000_000) -> list[Tensor]:
    from mymyr.rl._her_lifted import _relabel
    return list(_relabel(states, done, task_ids, lookup(templates), prev_states, max_segments, max_generated,
                         step_reward, goal_reward, words, derived, prev_derived, max_steps=max_steps))


@_op("mymyr::her_relabel_lifted", mutates_args=())
def _her_relabel_lifted_op(templates: int, states: Tensor, done: Tensor, task_ids: Optional[Tensor],
                        prev_states: Tensor, max_segments: int, max_generated: Optional[int] = None,
                        step_reward: float = 0.0, goal_reward: float = 1.0, words: Optional[int] = None,
                        derived: Optional[Tensor] = None, prev_derived: Optional[Tensor] = None,
                        max_steps: Optional[int] = 100_000_000) -> list[Tensor]:
    """Lifted hindsight segments; the output field order and shapes are those of mymyr.rl.HerLiftedBatch.

    Register and, on CUDA, upload templates before compiling or capturing. Fixed padded output shapes support
    torch.compile and CUDA capture after warm-up. Ordinary eager calls run the native implementation directly.
    """
    return her_relabel_lifted_impl(templates, states, done, task_ids, prev_states, max_segments, max_generated,
                                  step_reward, goal_reward, words, derived, prev_derived, max_steps)


@_her_relabel_lifted_op.register_fake
def _(templates, states, done, task_ids, prev_states, max_segments, max_generated=None, step_reward=0.0,
      goal_reward=1.0, words=None, derived=None, prev_derived=None, max_steps=100_000_000):
    t = lookup(int(templates))
    T, N, _ = states.shape
    W = t.words if words is None else words
    D = 0 if derived is None else derived.shape[-1] // (2 if derived.dtype.itemsize == 4 else 1)
    S = max_segments
    specs = [((T, N), torch.int32), ((T, N), torch.float32), ((T, N), torch.bool),
             ((N, S), torch.int32), ((N, S), torch.int32), ((N, S), torch.bool), ((N, S), torch.int32),
             ((N, S, t.max_vars), torch.int32), *(( (N, S, w), torch.int64) for w in (W, W, D, D)),
             ((N,), torch.int32), ((), torch.int64)]
    return [states.new_empty(shape, dtype=dtype) for shape, dtype in specs]


her_relabel_lifted = _her_relabel_lifted_op
