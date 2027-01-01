"""The XLA FFI targets of mymyr.rl.jax and mymyr.rl (and those of mymyr.encoding: the encoders and the refinement of
mymyr.encoding.wl): registration and the typed ``jax.ffi.ffi_call`` wrappers of the environments and expansions.

Every call carries the environment's registry handle as the int64 attribute ``handle`` (FFI attributes are scalars; the
table and the configuration stay native), and the rows' instances as an int32 operand ``task_ids``. The environment
state is updated in place: its arrays are both operands and results (``input_output_aliases``), so a ``lax.scan``
carries them without copies. A bank of starts is the caller's too: its arrays are operands of the resets and steps (all
empty without one). Batching (``jax.vmap``) broadcasts the unbatched operands and flattens the leading dimensions into
more environments (``vmap_method="broadcast_all"``); the flat expansion loops instead (its capacity is per call), and so
do calls with a bank, whose entries are not rows of environments.

Command buffers: on CUDA, the environment targets are compatible with XLA's command buffers (the FFI trait
``kCmdBufferCompatible``: XLA traces them into CUDA graphs, so a jitted ``lax.scan`` of steps runs as graphs), and
their initialize stage sizes the device environment's scratch for the call's rows before XLA runs or traces them. The
general path's refresh and step synchronize on the successor count: states without the cache columns call the targets
``mymyr_env_refresh_sync`` / ``mymyr_env_step_sync`` (the same handlers without the trait; on the CPU the same as the
others), which XLA runs outside command buffers. So does ``mymyr_expand_flat_sync``, the flat expansion of the tables
and batches that the bounded ``mymyr_expand_flat`` cannot run without waiting
(:func:`mymyr.rl.jax.expand_unsupported`).

The searches of a batch (:class:`mymyr.rl.jax.BatchSearch`) update their arrays in place too:
``mymyr_search_advance``, ``mymyr_search_supply`` and the ``mymyr_search_supply_tree`` of a tree search are
command-buffer compatible, and ``mymyr_search_advance_sync`` is the step of the tables whose expansion needs the host. ``mymyr_search_init`` computes
the start states on the host and waits.
"""

import threading
from collections.abc import Callable, Sequence
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr._core import _encoding_jax, _encoding_wl, _rl_jax, _rl_lifted_jax, _rl_rows_jax, _rl_search_jax

from ._varying import axes_of, cast, in_trace, refuse_uncompiled_shard_map

__all__ = ["register", "registered", "TARGETS"]

TARGETS = (
    "mymyr_env_init",
    "mymyr_env_reset",
    "mymyr_env_refresh",
    "mymyr_env_refresh_sync",
    "mymyr_env_step",
    "mymyr_env_step_sync",
    "mymyr_env_make_starts",
    "mymyr_env_make_starts_sync",
    "mymyr_instance_thresholds",
    "mymyr_env_restored",
    "mymyr_expand",
    "mymyr_expand_flat",
    "mymyr_expand_flat_sync",
    "mymyr_row_goals",
    "mymyr_row_goals_sync",
    "mymyr_row_heuristic",
    "mymyr_action_masks",
    "mymyr_action_masks_sync",
    "mymyr_match_first",
    "mymyr_her_relabel_lifted",
    "mymyr_encode_flat",
    "mymyr_encode_flat_blocks",
    "mymyr_encode_flat_v2",
    "mymyr_wl_refine",
    "mymyr_wl_stable",
    "mymyr_search_init",
    "mymyr_search_advance",
    "mymyr_search_advance_sync",
    "mymyr_search_supply",
    "mymyr_search_paths",
    "mymyr_search_supply_tree",
    "mymyr_search_tree_result",
)

_lock = threading.Lock()
_done = False
_cuda = False  # with the CUDA targets


def register() -> None:
    """Registers the FFI targets with JAX (CPU, and CUDA in a CUDA build); idempotent and thread-safe."""
    global _done, _cuda
    with _lock:
        if _done:
            return
        modules = (_rl_jax, _rl_rows_jax, _rl_lifted_jax, _rl_search_jax, _encoding_jax, _encoding_wl)
        targets = [target for module in modules for target in module.ffi_targets()]
        if not targets:
            raise RuntimeError(
                "mymyr: this mymyr was built without the XLA FFI headers (jaxlib was not found when it was built); "
                "rebuild it in an environment with jaxlib to use mymyr.rl.jax"
            )
        cuda = _has_cuda()
        types = [registered_type for module in modules for registered_type in module.ffi_types()]  # of stateful targets
        for name, platform, registration in types:
            if platform.lower() != "cuda" or cuda:
                jax.ffi.register_ffi_type(name, registration, platform=platform)
        for name, platform, stages, cmd_buffer in targets:
            if platform.lower() == "cuda" and not cuda:
                continue  # JAX without a CUDA backend: the CPU targets only
            jax.ffi.register_ffi_target(name, stages, platform=platform, **_traits(cmd_buffer))
            _cuda |= platform.lower() == "cuda"
        _done = True


def registered() -> bool:
    """Whether :func:`register` has registered the FFI targets with JAX."""
    return _done


def on_cuda() -> bool:
    """Whether :func:`register` has registered CUDA targets: mymyr and JAX both have a CUDA backend."""
    return _cuda


def _has_cuda() -> bool:
    """Whether JAX has a CUDA backend, its default one or not."""
    try:
        return bool(jax.local_devices(backend="gpu"))
    except RuntimeError:
        return False


def _traits(cmd_buffer: bool) -> dict:
    """The registration's traits: XLA traces a command-buffer compatible target's calls into CUDA graphs (the handler
    declares kCmdBufferCompatible; JAX's registration needs it again)."""
    if not cmd_buffer:
        return {}
    from jax._src.lib import xla_client

    return {"traits": xla_client.CustomCallTargetTraits.COMMAND_BUFFER_COMPATIBLE}


def ffi_call(target_name: str, result_shape_dtypes: Any, **options: Any) -> Callable[..., Any]:
    """``jax.ffi.ffi_call`` for calls that ``jax.shard_map`` can hold, with JAX's default partitioner and type check:
    the operands and the results vary over the union of the mesh axes that the operands vary over (JAX's own rule gives
    the results of an FFI call none, so a loop over them fails to type check), and in a trace an array without elements
    is made anew, as an operand and as a result (XLA's compiler crashes where such an array of a custom call crosses
    the boundary of a ``shard_map`` or of a loop). A call with such an operand raises ValueError in a ``shard_map``
    without ``jax.jit`` around it, where every operation is a program of its own."""
    function = jax.ffi.ffi_call(target_name, result_shape_dtypes, **options)

    def call(*operands: Any, **attributes: Any) -> Any:
        if not in_trace():
            return function(*operands, **attributes)
        if not all(x.size for x in operands):
            refuse_uncompiled_shard_map(target_name)
            operands = tuple(x if x.size else jnp.zeros(x.shape, x.dtype) for x in operands)
        axes = axes_of(operands)
        if axes:
            operands = tuple(cast(jnp.asarray(x), axes) for x in operands)

        def result(x: Any) -> Any:
            if not isinstance(x, jax.core.Tracer):
                return x  # (made without the trace's arrays, under jax.ensure_compile_time_eval)
            return cast(x if x.size else jnp.zeros(x.shape, x.dtype), axes)

        return jax.tree_util.tree_map(result, function(*operands, **attributes))

    return call


def _u32(shape: tuple) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape, jnp.uint32)


def _i32(shape: tuple) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape, jnp.int32)


def _f32(shape: tuple) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape, jnp.float32)


def _bool(shape: tuple) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape, jnp.bool_)


def _env_shapes(n: tuple, rw2: int, c: int, v2: int, g2: int, h: int) -> tuple:
    """The results of mymyr_env_init for rows of batch shape ``n``."""
    return (_u32((*n, rw2)), _i32(n), _i32(n), _u32((*n, c)), _u32((*n, v2)), _u32((*n, g2)), _u32((*n, g2)), _bool(n),
            _u32((*n, 2 * h)), _i32(n), _i32(n if h else (*n, 0)))


def env_init(handle: int, task_ids, rw2: int, c: int, v2: int, g2: int, h: int) -> tuple[Any, ...]:
    """states [n, rw2], steps, count [n], counts [n, c], views [n, v2], goal_pos / goal_neg [n, g2], at_goal [n],
    visited [n, 2h], visited_count, visited_status [n]: every row at the initial state of its instance task_ids[i]."""
    shapes = _env_shapes(tuple(task_ids.shape), rw2, c, v2, g2, h)
    call = ffi_call("mymyr_env_init", shapes, vmap_method="broadcast_all")
    return call(task_ids, handle=np.int64(handle))


def env_blank(n: int, rw2: int, c: int, v2: int, g2: int, h: int) -> tuple[Any, ...]:
    """The arrays of :func:`env_init` as zeros, for rows that a reset fills (from a bank of starts)."""
    return tuple(jnp.zeros(x.shape, x.dtype) for x in _env_shapes((n,), rw2, c, v2, g2, h))


def env_reset(handle: int, state: tuple, mask, bank: tuple, keep_goals: bool, clear_visited: bool = False) -> tuple:
    """The environments' arrays after resetting the rows with mask[i]: ``state`` and the results are states, task_ids,
    steps, count, counts, views, goal_pos, goal_neg, at_goal, visited, visited_count, visited_status, start_ids,
    start_length (the last two [N, 0] without a bank), all updated in place. ``bank``: the nine arrays of a bank of
    starts (:func:`no_bank` without one), whose entries ``start_ids`` the rows then take."""
    call = ffi_call(
        "mymyr_env_reset",
        tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in state),
        input_output_aliases={i: i for i in range(len(state))},
        vmap_method=_batched(bank),
    )
    return tuple(call(*state, mask, *bank, handle=np.int64(handle), keep_goals=bool(keep_goals),
                      clear_visited=bool(clear_visited)))


def no_bank(row_words: int, words: int) -> tuple:
    """The nine empty arrays that stand for the bank of starts in environments without one."""
    return (
        jnp.zeros((0, 2 * row_words), jnp.uint32), jnp.zeros((0,), jnp.int32),
        jnp.zeros((0, 2 * words), jnp.uint32), jnp.zeros((0, 2 * words), jnp.uint32), jnp.zeros((0,), jnp.int32),
        jnp.zeros((0,), jnp.uint32), jnp.zeros((0, 2), jnp.uint32), jnp.zeros((0, 0), jnp.uint32),
        jnp.zeros((0, 0), jnp.uint32),
    )  # fmt: skip


def _batched(bank: tuple) -> str:
    """The vmap method of a call with these arrays of a bank: its entries are not rows to flatten."""
    return "sequential" if bank[0].shape[0] else "broadcast_all"


def env_make_starts(handle: int, bank: tuple, starts: tuple) -> tuple:
    """The nine arrays of ``bank``, updated in place from ``starts``: states, task_ids, goal_pos, goal_neg, length,
    valid and mask (the last three may be empty)."""
    call = ffi_call(
        # (the columns of the bank's cache say which device path its states are for)
        "mymyr_env_make_starts" if bank[7].shape[-1] else "mymyr_env_make_starts_sync",
        tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in bank),
        input_output_aliases={i: i for i in range(len(bank))},
        vmap_method="sequential",
    )
    return tuple(call(*bank, *starts, handle=np.int64(handle)))


def _fast(counts) -> bool:
    """Whether a state carries the fast path's cache (its calls are command-buffer compatible)."""
    return counts.shape[-1] > 0


def env_refresh(handle: int, states, task_ids, counts, views, goal_pos, goal_neg) -> tuple[Any, ...]:
    """count, counts, views, at_goal of the states (under the per-env goal masks, or the instances' goals)."""
    n = states.shape[:-1]
    call = ffi_call(
        "mymyr_env_refresh" if _fast(counts) else "mymyr_env_refresh_sync",
        (
            _i32(n), jax.ShapeDtypeStruct(counts.shape, counts.dtype), jax.ShapeDtypeStruct(views.shape, views.dtype),
            _bool(n),
        ),
        input_output_aliases={2: 1, 3: 2},
        vmap_method="broadcast_all",
    )  # fmt: skip
    return call(states, task_ids, counts, views, goal_pos, goal_neg, handle=np.int64(handle))


STEP_OUTPUTS = 18  # the results of mymyr_env_step after the state arrays, before the input providers'


def env_step(
    handle: int, state: tuple, env_ids, seed, sampling_seeds, action, binding, next_task_ids, bank: tuple,
    label_width: Optional[int], final: bool, provided: Sequence[Any] = (), capacities: Optional[np.ndarray] = None,
    provided_results: Sequence[Any] = (), probabilistic: bool = False,
):  # fmt: skip
    """The results of mymyr_env_step. ``state``: the environments' arrays that it updates in place (states, task_ids,
    steps, draws, count, counts, views, goal_pos, goal_neg, at_goal, visited, visited_count, visited_status,
    reset_counts, episode_return, episode_cost, episode_over, start_ids, start_length), its first results; then follow
    reward, terminated, truncated, goal, invalid, schema, binding, final_states, revisited, outcome, final_task_ids,
    final_steps, final_return, cost, final_cost (these two empty where episode_cost is, in environments without costs),
    final_start_ids and final_start_length (empty where start_ids is, without a bank) and, with ``probabilistic``,
    drawn (else empty). ``next_task_ids`` names the
    entries of the ``bank`` in environments with one.
    ``action``: successor indices (empty: the random policy), in label mode the schemas, with their objects
    ``binding`` [N, L] (else [0, 0]). ``label_width`` None: no binding labels (an empty [0, 1] output), else their
    columns (0 when every schema is nullary). ``provided``: the input providers' operands (updated in place: aliased
    results follow the step's own), ``capacities`` their recorders' capacities and ``provided_results`` the shapes of
    their further results."""
    states, counts, episode_cost, start_ids = state[0], state[5], state[15], state[17]
    n = states.shape[:-1]

    def same(arrays: Sequence[Any]) -> tuple:
        return tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in arrays)

    outputs = (
        _f32(n),
        _bool(n),
        _bool(n),
        _bool(n),
        _bool(n),
        _i32(n),
        _i32((0, 1) if label_width is None else (*n, label_width)),
        _u32((*n, states.shape[-1]) if final else (0, states.shape[-1])),
        _bool(n),
        jax.ShapeDtypeStruct(n, jnp.uint8),
        _i32(n),
        _i32(n),
        _f32(n),
        *(_f32(n if episode_cost.shape == n else (0,)) for _ in range(2)),
        *(_i32(n if start_ids.shape == n else (0,)) for _ in range(2)),
        _i32(n if probabilistic else (0,)),
    )
    inputs = (env_ids, seed, sampling_seeds, action, binding, next_task_ids, *bank)
    first_operand, first_result = len(state) + len(inputs), len(state) + STEP_OUTPUTS
    aliases = {i: i for i in range(len(state))}
    aliases |= {first_operand + k: first_result + k for k in range(len(provided))}
    call = ffi_call(
        "mymyr_env_step" if _fast(counts) else "mymyr_env_step_sync",
        (*same(state), *outputs, *same(provided), *provided_results),
        input_output_aliases=aliases,
        vmap_method=_batched(bank),
    )
    return call(*state, *inputs, *provided, handle=np.int64(handle),
                capacities=np.zeros(0, np.int64) if capacities is None else capacities)


def instance_thresholds(handle: int, weights, previous):
    """The sampling table (uint32 [I]) of ``weights`` (float32 or float64 [I]); ``previous`` (uint32 [I]) is updated in
    place, and stays where weights on a CUDA device are not valid."""
    call = ffi_call(
        "mymyr_instance_thresholds",
        jax.ShapeDtypeStruct(previous.shape, previous.dtype),
        input_output_aliases={1: 0},
        vmap_method="broadcast_all",
    )
    return call(weights, previous, handle=np.int64(handle))


def env_restored(handle: int, task_ids, counts, index, mask, source_rows: int) -> tuple[Any, Any]:
    """The ``task_ids`` and the count cache of environments whose rows with mask[i] took row ``index[i]`` (uint32
    [N, 2], the halves of an int64; [0, 2]: each its own) of a state of ``source_rows`` rows: the index is checked, and
    the launch order in the cache made anew."""
    call = ffi_call(
        "mymyr_env_restored",
        tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (task_ids, counts)),
        input_output_aliases={0: 0, 1: 1},
        vmap_method="broadcast_all",
    )
    return tuple(call(task_ids, counts, index, mask, handle=np.int64(handle), source_rows=np.int64(source_rows)))


def expand(handle: int, states, task_ids, k: int, label_width: int, derived_words: Optional[int] = None, *, hashes=False, noops=False, drop_noops=False) -> tuple[Any, ...]:
    n = states.shape[:-1]
    extra = () if derived_words is None else (_u32((*n, k, 2 * derived_words)),)
    if hashes or noops or drop_noops:
        extra = (
            _u32((*n, k, 2 * (derived_words or 0))),
            _u32((*n, k, 2) if hashes else (0, 2)),
            _bool((*n, k) if noops or drop_noops else (0,)),
            _i32((*n, k) if drop_noops else (0,)),
            _i32(n),  # successors of each state before drop_noops (one per state, so that vmap batches it)
        )
    call = ffi_call(
        "mymyr_expand",
        (
            _u32((*n, k, states.shape[-1])),
            _i32((*n, k)),
            _i32((*n, k, label_width)),
            _bool((*n, k)),
            _bool((*n, k)),
            _i32(n),
            *extra,
        ),
        vmap_method="broadcast_all",
    )
    return call(states, task_ids, handle=np.int64(handle), hashes=bool(hashes), noops=bool(noops), drop_noops=bool(drop_noops))


def expand_flat(
    handle: int, states, task_ids, live, capacity: int, label_width: int, derived_words: int, *, rows: bool,
    derived: bool, hashes: bool, noops: bool, canonical_order: bool, witness_pruning: bool, drop_noops: bool,
    waits: bool,
) -> tuple[Any, ...]:
    """The twelve results of mymyr_expand_flat for ``capacity`` rows (an array that is not wanted has none): succ,
    parent, schema, binding, goal, offsets, status, generated, derived, succ_hash, noop, index. Rows past the total are
    unspecified. ``task_ids`` [N] (or [0]: a table of one), ``live`` uint32 [1] (or [0]: every state); ``waits`` takes
    the target that synchronizes on the number of successors."""

    def of(wanted: bool) -> tuple:
        return (capacity,) if wanted else (0,)

    call = ffi_call(
        "mymyr_expand_flat_sync" if waits else "mymyr_expand_flat",
        (
            _u32((*of(rows), states.shape[-1])),
            _i32((capacity,)),
            _i32((capacity,)),
            _i32((capacity, label_width)),
            _bool(of(rows)),
            _i32((states.shape[0] + 1,)),
            _i32((1,)),
            _i32((1,)),
            _u32((*of(derived), 2 * derived_words)),
            _u32((*of(hashes), 2)),
            _bool(of(noops or drop_noops)),
            _i32(of(drop_noops)),
        ),
        vmap_method="sequential",
    )
    return call(states, task_ids, live, handle=np.int64(handle), canonical_order=bool(canonical_order),
                witness_pruning=bool(witness_pruning), drop_noops=bool(drop_noops))


def _aliased(name: str, arrays: tuple, **options: Any) -> Any:
    """A call of the target ``name`` whose first results are ``arrays``, updated in place."""
    return ffi_call(name, tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in arrays),
                            input_output_aliases={i: i for i in range(len(arrays))}, **options)


def search_init(shapes: list, attributes: dict, task_ids, states, goal_pos, goal_neg) -> Any:
    """The arrays (of ``shapes``) of started searches. ``attributes``: handle, domain, pad and goals."""
    return ffi_call("mymyr_search_init", tuple(shapes))(task_ids, states, goal_pos, goal_neg, **attributes)


def search_advance(attributes: dict, arrays: tuple, waits: bool, whole_step: bool = False) -> Any:
    """``arrays`` after the first half of a step, in place; ``waits`` takes the target that reads the number of
    successors back. ``whole_step``: the call is all that a step does (a lookahead), so a loop may consist of it."""
    name = "mymyr_search_advance_sync" if waits else "mymyr_search_advance"
    # XLA moves a call without side effects out of a while loop whose body and condition read only its results
    return _aliased(name, arrays, has_side_effect=whole_step)(*arrays, **attributes)


def search_supply(attributes: dict, arrays: tuple, values, overflow) -> Any:
    """``arrays`` after the step's values (float32 [E] or [M]), in place; ``overflow`` (uint32 [2] or [0]) not zero:
    the values are not taken and the searches halt."""
    return _aliased("mymyr_search_supply", arrays)(*arrays, values, overflow, **attributes)


def search_paths(attributes: dict, shapes: list, operands: tuple) -> Any:
    """schema, binding, index, length and replaced of the paths to the nodes (the last operand) in the searches' arrays
    (the others)."""
    return ffi_call("mymyr_search_paths", tuple(shapes))(*operands, **attributes)


def search_supply_tree(attributes: dict, arrays: tuple, logits, values, overflow, flat_exponent: int) -> Any:
    """:func:`search_supply` of a tree search: logits (float32 [M]) and values (float32 [P])."""
    return _aliased("mymyr_search_supply_tree", arrays)(*arrays, logits, values, overflow,
                                                        flat_exponent=np.int64(flat_exponent), **attributes)


def search_tree_result(attributes: dict, shapes: list, arrays: tuple, begin, rows: tuple) -> Any:
    """action, schema, binding, value and raw_value of the tree searches in ``arrays``, then ``rows`` (policy, visits,
    q) with the rows of these searches written from ``begin`` (uint32 [n, 2]) on."""
    given = len(arrays) + 1
    specs = (*shapes, *(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in rows))
    return ffi_call("mymyr_search_tree_result", specs, input_output_aliases={given + i: len(shapes) + i for i in range(
        len(rows))})(*arrays, begin, *rows, **attributes)
