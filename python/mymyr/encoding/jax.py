"""Encoding rows inside JAX: :func:`encode` is ``FlatRelationEncoder.encode`` as the XLA FFI target
``mymyr_encode_flat``, so a jitted function (and ``lax.scan``, ``jax.vmap``) can encode states. The target runs the
CPU encoder on the CPU and the device kernels on CUDA (on XLA's stream, with XLA's memory), wherever the arrays of the
call are; both give the arrays of the encoder's capacity form bit for bit, and :class:`JaxFlatBatch` holds them with the
names of ``FlatBatch``.

Rows are the u64 words of each state as JAX sees them without 64-bit types: uint32 ``[N, 2 W]`` (the low half first;
``task.encode(states)`` gives the uint64 words, which a NumPy view or ``mymyr.rl.jax.as_words`` turns into halves).
uint64 and int64 words are accepted too, and int32 halves. Subgoal layers and history steps are masks of the same words
per layer, ``[N, L, 2 W]`` (or ``[N, L, W]`` words), with the forms of ``FlatRelationEncoder.encode``.

Tables with numeric functions: the rows end with the table's numeric words (``[N, 2 (W + NN)]`` halves; ``task.encode``,
``rl.initial_states`` and the rows of an environment have them), and a schema that stores ``numeric_values`` gives them as
``batch.numeric_values``, float32 or, with ``numeric_dtype='float64'`` and ``jax_enable_x64``, float64. Their capacity is
``numeric``, and the number of them is a seventh word of ``device_sizes``.

Capacities: shapes are static under ``jax.jit``, so a traced call needs ``capacities=dict(graphs=, entities=, args=,
targets=, history=, numeric=)`` (``targets`` only for a schema with targets, ``history`` only with history steps,
``numeric`` only for a schema with numeric values): the variable-size arrays have the capacities' sizes, the true sizes
and the overflow flags are in ``batch.device_sizes``, and a batch that does not fit is all zero with its flag set. An
eager call without capacities waits once for the batch's sizes: it encodes at the capacities held for the encoder and the
number of rows (the first call counts the batch to find them, rounded up to powers of two), encodes again at larger ones
if the batch did not fit, and cuts the arrays to the batch. The held capacities only grow, so batches of similar sizes
share one compiled call.

Handles: the target finds the encoder through the FFI handle registry. :func:`register` enters an encoder (``encode``
does so on first use) for as long as the encoder lives: the registry does not keep it alive, and collecting the encoder
(or :func:`unregister`) removes its handle. A compiled function holds what it calls, so it keeps working after its
encoder is collected or unregistered; tracing a function anew needs its encoder registered (a function that holds only
the handle needs the encoder kept alive elsewhere).

The Simple graph (``outputs`` with ``'simple'``, alone or beside the relations) and shared statics
(``statics='shared'``) go through the target ``mymyr_encode_flat_blocks``. The Simple arrays ``node_offsets``,
``node_label``, ``edge_offsets``, ``edge_index`` [2, 2 args] and ``edge_label`` follow the capacities of the entities
and of ``args``, as a device batch's. Shared statics have the capacities ``static_instances`` and ``static_args``, the
batch the static arrays, and ``batch.device_static_sizes`` the sizes of its blocks (uint32 [3, 2]: instances, tuples,
args).

What the target encodes: what the device encodes, on both platforms (a function gives the same arrays wherever it
runs): the rows with their goals, subgoal layers, history steps, previous states (``previous=``, for a schema that
``reads_previous``) and the actions of their expansion, but no schema the device refuses, no actions with the Simple
graph (the device encodes actions into the relation arrays alone), and the rows'
derived words are required where the device cannot evaluate the axioms a graph reads (an axiom that reads a numeric
value, a body or object set beyond the device's matcher limits). Such calls raise ``ValueError``
(``mymyr: encoding: ...``) when the function is traced.

Actions: ``encode(actions=True)`` expands the rows with ``mymyr.rl.jax.expand_flat`` and encodes their actions, and
``actions=`` takes the rows of an expansion that the caller made (``mymyr.rl.jax.expand_flat``, an environment's
``Observation.actions``). The batch of ``actions=True`` keeps their labels (``batch.action_rows``), and the maps of
``mymyr.encoding`` (``action_of_target``, ``target_of_action``, ``action_rows``, ...) work on the batch under
``jax.jit``.

Horizons and transitions: a horizon or transition encoder encodes the definition of its options
(``EncodingSpec.preset``) over the padded rows of trees, ``encode(encoder, inputs={"tree": encoding.pad_rows(view,
(nodes, edges))})``; :func:`successor_tree` makes the trees of the transitions of rows from an expansion.

Relation definitions: the encoder of a schema with relation definitions (``EncodingSpec``) encodes through the target
``mymyr_encode_flat_v2``, the encoder's call signature (``mymyr.encoding.call_signature``): the operands its call
passes, the definition's inputs (``inputs=``) among them, and the arrays it returns, each collection's offsets, entity
ids and fields among them (``batch.<collection>_offsets``, ...), with ``capacities['collections']``. Every variant
(which optional operands a call passes) and shape is its own compiled call. Its batch is version 2 and its
``device_sizes`` add the entities of each collection.

``mymyr.encoding.literal_slots``, ``literal_masks``, ``literal_keys``, ``goal_of_target``, ``goal_masks_of`` and
``target_mask`` take JAX arrays and batches, also under ``jax.jit``: the lookup of literals is the target
``mymyr_literal_slots``.

An invalid row (a task id outside the table, a row narrower than its instance, an input outside its bounds) counts as
an empty graph: the size words hold the sizes of the valid rows with the flag 4 (and the capacity and index flags of
those sizes), and every other array is zero, on the CPU and on CUDA alike, as the device encoder reports them.
"""

from __future__ import annotations

import functools
import threading
import weakref
from collections.abc import Mapping
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr._core import _encoding_jax
from mymyr._core._encoding import definition_index
from mymyr._waits import to_numpy
from mymyr.encoding import _device
from mymyr.encoding._device_actions import actions_bound
from mymyr.encoding._flat import check_action_rows
from mymyr.encoding._literals import GoalMasks, LayerMasks, LiteralKind
from mymyr.encoding._spec import call_inputs, pad_rows
from mymyr.encoding._suite import SuiteEncoder
from mymyr.rl._actions import ActionRows
from mymyr.rl._ops import host_array
from mymyr.rl.jax import _ffi
from mymyr.rl.jax._expand import (
    ROWS, ReachedRows, bounded_rows, exact_rows, live_count, where_its_arrays_are,
)
from mymyr.rl.jax._expand import rounded as _rounded

__all__ = ["ActionRows", "JaxFlatBatch", "encode", "register", "registered", "successor_tree", "unregister"]

jax.tree_util.register_pytree_node_class(GoalMasks)
jax.tree_util.register_pytree_node_class(LayerMasks)

_ARRAYS = _device._ARRAYS
# the results of mymyr_encode_flat: the arrays without those of the Simple graph and of the static blocks, which only
# mymyr_encode_flat_blocks has
_FLAT_ARRAYS = tuple(name for name in _ARRAYS
                     if name not in (*_device._SIMPLE_ARRAYS, *_device._STATIC_ARRAYS))
_SIZE_FIELDS = _device._SIZE_FIELDS
_OVERFLOW_WORD = _SIZE_FIELDS.index("overflow")
_PHYSICAL = ("layout", "index_dtype", "numeric_dtype", "emit_counts", "entity_arrays", "statics", "outputs",
             "constant_labels")
# what a refusal of a form that a jitted function cannot encode offers instead
_OUTSIDE = "outside jax.jit, encoder.encode takes them as JAX arrays"
_NEEDS_DERIVED = ("the rows' derived words are required: a graph reads derived atoms whose axioms the device cannot "
                  "evaluate")


def _error(message: str) -> ValueError:
    return ValueError(f"mymyr: encoding: {message}")


# ------------------------------------------------------------------------------------------------ the registry


class _Registration:
    """What the Python side keeps of a registered encoder: its schema, which arrays it stores, what the target needs,
    the scratch sizes asked so far and the capacities of its eager calls."""

    __slots__ = ("info", "layout", "options", "schema", "fingerprint", "table_fingerprint", "scratch", "held",
                 "encoder", "template", "call_scratch")

    def __init__(self, encoder: Any, handle: int):
        from mymyr.encoding import _call

        self.encoder = weakref.ref(encoder)
        self.template = _call.template(encoder)
        # the scratch of the calls of the call signature, by variant, operand extents, capacities and device
        self.call_scratch: dict[tuple, int] = {}
        self.schema = encoder.schema
        self.fingerprint = encoder.schema_fingerprint
        self.table_fingerprint = encoder.table_fingerprint
        self.options = encoder.options
        self.layout = _device.layout_of(encoder)
        self.info = _encoding_jax.info(handle)
        self.scratch: dict[tuple[int, int, bool, int], int] = {}
        # the capacities of eager calls without capacities, per number of rows: (entities, args, targets, history,
        # numeric, static_instances, static_args); they only grow
        self.held: dict[Any, tuple[int, ...]] = {}


_lock = threading.Lock()
_handles: "weakref.WeakKeyDictionary[Any, int]" = weakref.WeakKeyDictionary()
_registrations: dict[int, _Registration] = {}
# of each horizon or transition encoder the encoder of its definition
_definitions: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_finalizers: dict[int, weakref.finalize] = {}


def _release(handle: int) -> None:
    """Removes a registration (its encoder was collected or unregistered). Lock-free, as it may run inside a garbage
    collection: whichever of the encoder's finalizer and :func:`unregister` pops the registration releases the handle."""
    _finalizers.pop(handle, None)
    if _registrations.pop(handle, None) is not None:
        _encoding_jax.unregister(handle)


def _definition_of(encoder: Any) -> Any:
    """The encoder that the target calls for ``encoder``: itself, or for a horizon or transition encoder the one of the
    definition of its options, which lives as long as it does."""
    options = getattr(encoder, "options", None)
    if not isinstance(options, dict) or options["horizon_mode"] is None:
        return encoder
    if "simple" in options["outputs"]:
        raise _error(f"the device does not encode Simple horizons; {_OUTSIDE}")
    with _lock:
        defined = _definitions.get(encoder)
    if defined is None:
        from mymyr.encoding import EncodingSpec, FlatRelationEncoder

        physical = {name: options[name] for name in _PHYSICAL if name in options}
        try:
            spec = EncodingSpec.preset(**{name: value for name, value in options.items() if name not in physical})
        except ValueError as error:
            raise _error("the JAX FFI encodes a horizon or transition encoder by the definition of its options: "
                         f"{str(error).removeprefix('mymyr: encoding: ')}; {_OUTSIDE}") from None
        made = FlatRelationEncoder(encoder.table, spec=spec, **physical)
        with _lock:
            defined = _definitions.setdefault(encoder, made)
    return defined


def register(encoder: Any) -> int:
    """The FFI handle of ``encoder``, a ``FlatRelationEncoder`` or a horizon or transition encoder, whose handle is that
    of the definition of its options (the same handle for the same encoder while it is registered). The registration
    lasts while the encoder lives (it does not keep the encoder alive) or until :func:`unregister`; executables compiled
    with the handle keep the native encoder they call. ``ValueError`` for an encoder whose batches have no form in JAX."""
    if isinstance(encoder, SuiteEncoder):
        raise _error("a call encodes the rows of one domain, and a SuiteEncoder has an encoder per domain: encode the "
                     "rows of domain d with suite_encoder.encoders[d], or give the suite encoder to "
                     "mymyr.rl.jax.Env(observation=)")
    options = getattr(encoder, "options", None)
    if not isinstance(options, dict):
        raise TypeError(f"mymyr: encoding: expected a FlatRelationEncoder, not {type(encoder).__name__}")
    encoder = _definition_of(encoder)
    with _lock:
        handle = _handles.get(encoder)
        if handle is not None and handle in _registrations:
            return handle
        handle = _encoding_jax.register(encoder)
        try:
            _registrations[handle] = _Registration(encoder, handle)
        except BaseException:
            _encoding_jax.unregister(handle)
            raise
        _handles[encoder] = handle
        finalizer = weakref.finalize(encoder, _release, handle)
        finalizer.atexit = False  # the process-wide native registry outlives the interpreter
        _finalizers[handle] = finalizer
        return handle


def registered(encoder: Any) -> Optional[int]:
    """The handle of ``encoder`` if it is registered, else None."""
    with _lock:
        handle = _handles.get(_definitions.get(encoder, encoder))
        return handle if handle in _registrations else None


def unregister(encoder: Any) -> None:
    """Removes the registration of an encoder (or of a handle) before the encoder is collected, which removes it as
    well. Functions traced afterwards with the encoder register it again; executables already compiled keep the native
    encoder until they are destroyed (``jax.clear_caches()`` and dropping the jitted functions frees them). A function
    that is being traced or compiled while its encoder is unregistered fails with ``no encoder is registered`` (an
    executable looks its encoder up when it is created), so unregister an encoder only once the functions that use it
    are compiled or no longer needed."""
    with _lock:
        if isinstance(encoder, int) and not isinstance(encoder, bool):
            handle: Optional[int] = encoder
        else:
            handle = _handles.pop(_definitions.get(encoder, encoder), None)
        if handle is None:
            return
        finalizer = _finalizers.get(handle)
        if finalizer is not None:
            finalizer.detach()
        _release(handle)


def _check(reg: _Registration) -> None:
    """Raises for a registered encoder whose schema the target does not encode where JAX has a CUDA device (which device
    a traced call runs on is not known here), or whose arrays JAX cannot hold."""
    if reg.info["device_refusal"] and _cuda_devices():
        raise ValueError(reg.info["device_refusal"])
    if reg.options["index_dtype"] == "int64" and not jax.config.read("jax_enable_x64"):
        raise _error("index_dtype='int64' needs 64-bit JAX arrays: enable jax_enable_x64")
    if reg.layout.numeric and reg.options["numeric_dtype"] == "float64" and not jax.config.read("jax_enable_x64"):
        raise _error("numeric_dtype='float64' needs 64-bit JAX arrays: enable jax_enable_x64, or encode with "
                     "numeric_dtype='float32'")


def _check_actions(reg: _Registration, instead: str) -> None:
    """Raises for actions with the Simple graph where JAX has a CUDA device: the device encodes actions into the
    relation arrays alone. ``instead``: what the caller can do."""
    if reg.layout.simple and reg.info["cuda"] and _cuda_devices():
        raise _error(f"the device does not encode actions with the Simple graph: {instead}")


def _check_observation(encoder: Any, goals: bool, actions: bool = False) -> None:
    """Raises ``ValueError`` for an encoder that no ``encode(encoder, states, task_ids)`` takes, with the goal masks
    ``(goal_pos, goal_neg)`` (``goals``) or without, and with the actions of the states (``actions``) or without: what
    an environment, which gives no derived words, asks before it has rows to encode."""
    if encoder.options["horizon_mode"] is not None:
        raise _error("a horizon or transition encoder encodes trees, not the rows of an environment")
    _, reg = _registration(encoder)
    _check(reg)
    if actions:
        _check_actions(reg, "leave obs_actions off, or use an encoder with outputs=('relations',)")
    need = reg.info["needs_derived"]
    if need and need[int(goals)]:
        raise _error(_NEEDS_DERIVED + "; without the derived relations (include_derived=False) only a goal over "
                     "derived atoms does")


def _check_search_actions(encoder: Any, scores: str) -> None:
    """``_check_actions`` for a search with ``scores`` other than 'state', before it has rows to encode."""
    _, reg = _registration(encoder)
    _check_actions(reg, f"scores={scores!r} encodes the actions of each row: use an encoder with "
                        "outputs=('relations',), or scores='state'")


def _registration(encoder: Any) -> tuple[int, _Registration]:
    """The handle and registration of an encoder (registered now if it is not) or of a handle."""
    if isinstance(encoder, int) and not isinstance(encoder, bool):
        with _lock:
            reg = _registrations.get(encoder)
        if reg is None:
            raise _error(f"no encoder is registered under handle {encoder} (see mymyr.encoding.jax.register)")
        return encoder, reg
    handle = register(encoder)
    with _lock:
        return handle, _registrations[handle]


# ------------------------------------------------------------------------------------------------ the trees


def successor_tree(states: Any, expansion: Any, most: int, *, derived: Any = None) -> dict[str, Any]:
    """The trees of depth one of the rows ``states`` (uint32 [N, 2 W] halves, as the expansion took them) and their
    successors in ``expansion`` (``mymyr.rl.jax.expand_flat``, with its successor rows): the input ``tree`` of a
    transition encoder or of a definition over ``spec.input.tree()``. Node 0 of a tree is the row and node ``1 + k`` its
    successor ``k``, to which edge ``k`` leads with its action.

    The nodes are padded to ``most + 1`` and the edges to ``most``, an int: usable inside ``jax.jit`` and it waits for no
    device. A row with more successors than ``most``, and every row of an expansion whose status is not 0, is invalid
    for the encoder (the batch's ``invalid_input``). ``derived``: the derived words of ``states`` [N, 2 D], which go with
    those of the successors (``expand_flat(derived=True)``) into the tree; without either the encoder evaluates them."""
    if getattr(expansion, "succ", None) is None:
        raise _error("the trees need the successor states of the expansion: expand with rows=True")
    if (derived is None) != (getattr(expansion, "derived", None) is None):
        raise _error("give the derived words of the rows and of their successors, or neither")
    states = _halves(states, "states", True)
    below = _halves(expansion.succ, "the successor states", True)
    if states.shape[1] != below.shape[1]:
        raise _error(f"the rows have {states.shape[1] // 2} words, their successors {below.shape[1] // 2}")
    if states.shape[0] + 1 != expansion.offsets.shape[0]:
        raise _error(f"the expansion is of {expansion.offsets.shape[0] - 1} rows, not of {states.shape[0]}")
    offsets, schema, binding = (jnp.asarray(x) for x in (expansion.offsets, expansion.schema, expansion.binding))
    rows = {"offsets": offsets, "state": below, "schema": schema, "binding": binding}
    if derived is not None:
        rows["derived"] = _halves(expansion.derived, "the successors' derived words", True)
    padded = pad_rows(rows, most)
    count = padded["count"]
    status = getattr(expansion, "status", None)
    if status is not None:
        count = jnp.where(jnp.any(jnp.asarray(status) != 0), -1, count)

    def nodes(root: Any, below: Any) -> Any:
        return jnp.concatenate([root[:, None].astype(below.dtype), below], axis=1)

    columns = {"state": nodes(states, padded["state"])}
    if derived is not None:
        columns["state.derived"] = nodes(_halves(derived, "derived", True), padded["derived"])
    held = padded["schema"].shape
    return {
        "nodes": {"count": jnp.where(count < 0, -1, count + 1), **columns},
        "edges": {"count": count, "src": jnp.zeros(held, jnp.int32),
                  "dst": jnp.broadcast_to(jnp.arange(1, held[1] + 1, dtype=jnp.int32), held),
                  "actions": {"schema": padded["schema"], "binding": padded["binding"]}},
    }


def _most(offsets: Any) -> int:
    """The most rows of a graph, rounded up, so that calls of similar trees share one compiled call."""
    return _rounded(int(np.diff(to_numpy("encode of a view or of transitions", "the offsets of the trees", offsets))
                        .max(initial=0)))


def _of_trees(encoder: Any, states: Any, task_ids: Any, inputs: Any, actions: Any,
              derived: Any) -> tuple[Any, Any, Any, Any]:
    """The states, task ids, inputs and actions of a call: a HorizonView, as the states or as an input, becomes the
    padded rows of its trees, and so do the rows of a transition encoder with their expansion. A horizon encoder takes
    trees alone."""
    given = dict(inputs) if isinstance(inputs, Mapping) else {}
    if hasattr(states, "node_offsets"):
        if "tree" in given:
            raise _error("the trees are given twice: as a HorizonView and as the input 'tree'")
        states, given["tree"] = None, states
    views = {name: value for name, value in given.items() if hasattr(value, "node_offsets")}
    for name, view in views.items():
        if _traced(view.node_offsets, view.edge_offsets):
            raise _error("the offsets of a HorizonView are traced, so the number of its rows is not known: pass "
                         "inputs={'tree': encoding.pad_rows(view, (nodes, edges))}, and its task_ids")
        if view.task_ids is not None:
            if task_ids is not None:
                raise _error("the HorizonView has the task ids of the call: leave out task_ids")
            task_ids = view.task_ids
        given[name] = pad_rows(view, (_most(view.node_offsets), _most(view.edge_offsets)))
    options = getattr(encoder, "options", None)
    if not isinstance(options, dict) or options["horizon_mode"] is None:
        return states, task_ids, given or inputs, actions
    from mymyr import encoding, rl

    if "tree" not in given and "tree.nodes" not in given:
        transitions = isinstance(encoder, (encoding.FlatTransitionEncoder, encoding.FlatTransitionEffectsEncoder))
        if states is None or not transitions:
            raise TypeError("mymyr: encoding: a horizon encoder encodes trees: pass a HorizonView, or inputs={'tree': "
                            "...} with encoding.pad_rows of one")
        rows = _halves(states, "states", True)
        own = actions is None or actions is True
        if _traced(rows, *(() if own else (actions.offsets,))):
            raise _error("how many successors a traced row has is not known: pass inputs={'tree': "
                         "successor_tree(states, expansion, most)} with an expand_flat of the rows")
        if own:
            ids = np.zeros(rows.shape[0], np.int32) if task_ids is None else task_ids
            actions = rl.expand(encoder.table, rows, ids, derived=derived is not None, framework="jax")
        states, given["tree"] = None, successor_tree(rows, actions, _most(actions.offsets), derived=derived)
    elif actions is not None and actions is not False:
        raise _error("the actions of a tree are those of its edges: leave out actions")
    return states, task_ids, given, None


# ------------------------------------------------------------------------------------------------ the literals


def _any_array(value: Any, name: str) -> Any:
    """A JAX array as it is, everything else in NumPy."""
    return value if isinstance(value, jax.Array) else host_array(value, name)


_lookups: "weakref.WeakKeyDictionary[Any, int]" = weakref.WeakKeyDictionary()


def _lookup_handle(encoder: Any) -> int:
    """The handle under which mymyr_literal_slots finds ``encoder``: its registration, or one for the lookup alone for
    an encoder that the encode targets do not take."""
    if isinstance(encoder, int) and not isinstance(encoder, bool):
        return _registration(encoder)[0]
    if not hasattr(encoder, "schema") or not hasattr(encoder, "table"):
        raise TypeError("mymyr: encoding: literals in JAX arrays need an encoder")
    handle = registered(encoder)
    if handle is not None:
        return handle
    with _lock:
        handle = _lookups.get(encoder)
        if handle is None:
            handle = _lookups[encoder] = _encoding_jax.register(encoder)
            weakref.finalize(encoder, _encoding_jax.unregister, handle).atexit = False
    return handle


@where_its_arrays_are
def _literal_slots(encoder: Any, predicates: Any, objects: Any, task_ids: Any = None) -> tuple[Any, Any, Any]:
    """``mymyr.encoding.literal_slots`` of JAX arrays: (kinds uint8 [N], slots int32 [N], status uint32 scalar)."""
    _ffi.register()
    handle = _lookup_handle(encoder)
    predicates = _any_array(predicates, "predicates")
    if predicates.ndim != 1:
        raise _error(f"predicates must be [N], not {list(predicates.shape)}")
    n = predicates.shape[0]
    objects = _any_array(objects, "objects")
    if objects.size == 0 and objects.ndim < 2:
        objects = objects.reshape(n, 0)
    operands = []
    for value, name, ndim in ((predicates, "predicates", 1), (objects, "objects", 2), (task_ids, "task_ids", 1)):
        if value is None:
            value = jnp.zeros((0,), jnp.int32)
        value = _any_array(value, name)
        if value.size and not jnp.issubdtype(value.dtype, jnp.integer):
            raise TypeError(f"mymyr: encoding: {name} must hold integers, not {value.dtype}")
        if value.ndim != ndim or value.shape[0] != n and not (name == "task_ids" and task_ids is None):
            raise _error(f"{name} has shape {list(value.shape)}: it needs one row per literal ({n})")
        narrow = jnp.asarray(value.astype(jnp.int32))
        if _wider_than_int32(value.dtype):  # -2 is no predicate, object or task
            narrow = jnp.where(_outside_int32_traced(value), jnp.int32(-2), narrow)
        operands.append(narrow)
    if task_ids is None and n and _encoding_jax.info(handle)["instances"] != 1:
        raise _error("task_ids are required for a table of several instances")
    shapes = [jax.ShapeDtypeStruct((n,), jnp.uint8), jax.ShapeDtypeStruct((n,), jnp.int32),
              jax.ShapeDtypeStruct((2,), jnp.uint32)]
    kinds, slots, status = _ffi.ffi_call(
        "mymyr_literal_slots", shapes, vmap_method="sequential",
        input_layouts=[tuple(range(a.ndim)) for a in operands], output_layouts=[(0,)] * 3,
    )(*operands, handle=np.int64(handle))  # fmt: skip
    return kinds, slots, status[0]


@where_its_arrays_are
def _literal_masks(encoder: Any, predicates: Any, objects: Any, positive: Any, rows: Any, num_rows: int,
                   task_ids: Any, layers: Any, num_layers: int) -> tuple[Any, ...]:
    """``mymyr.encoding.literal_masks`` of JAX arrays: pos, neg, derived_pos, derived_neg (uint32 halves
    [num_rows, num_layers, words]), unsatisfiable bool [num_rows, num_layers] and the status."""
    from mymyr.encoding._goals import _slots_of

    if num_rows < 0 or num_layers < 0:
        raise _error("num_rows and num_layers must not be negative")
    predicates = _any_array(predicates, "predicates")
    count, info = predicates.shape[0] if predicates.ndim == 1 else -1, _slots_of(encoder)
    given = {"positive": positive, "rows": rows, "layers": jnp.zeros(count, jnp.int32) if layers is None else layers}
    given = {name: jnp.asarray(_any_array(value, name)) for name, value in given.items()}
    for name, value in given.items():
        if value.shape != (count,):
            raise _error(f"{name} has shape {list(value.shape)}, expected [{count}]")
    rows, layers, positive = given["rows"], given["layers"], given["positive"] != 0
    row_known = (rows >= 0) & (rows < num_rows)
    known = row_known & (layers >= 0) & (layers < num_layers)
    wrong, instances = ~known.all(), None
    if task_ids is not None:
        task_ids = jnp.asarray(_any_array(task_ids, "task_ids"))
        if task_ids.shape != (num_rows,):
            raise _error(f"task_ids has shape {list(task_ids.shape)}, expected [{num_rows}]")
        wrong |= ((task_ids < 0) | (task_ids >= info.counts.shape[0])).any()
        instances = jnp.full(count, -1, jnp.int32) if num_rows == 0 else \
            jnp.where(row_known, task_ids[jnp.where(row_known, rows, 0)], -1)
    kinds, slots, status = _literal_slots(encoder, predicates, objects, instances)
    kinds = jnp.where(known, kinds, int(LiteralKind.INVALID))
    row, layer = (jnp.where(known, at, 0) for at in (rows, layers))

    def bits(where: Any, words: int) -> Any:
        """The bits of the slots of the literals ``where``: a literal elsewhere has an index that the scatter drops."""
        size = 64 * words
        held = jnp.zeros((num_rows, num_layers, size), jnp.bool_)
        held = held.at[row, layer, jnp.where(where, slots, size)].set(True, mode="drop")
        halves = held.reshape(num_rows, num_layers, 2 * words, 32).astype(jnp.uint32)
        return (halves << jnp.arange(32, dtype=jnp.uint32)).sum(-1, dtype=jnp.uint32)

    fluent, derived = kinds == int(LiteralKind.FLUENT), kinds == int(LiteralKind.DERIVED)
    holds = kinds == int(LiteralKind.STATIC_TRUE)
    fixed = holds | (kinds == int(LiteralKind.STATIC_FALSE)) | (kinds == int(LiteralKind.UNREACHABLE))
    failed = jnp.zeros((num_rows, num_layers), jnp.bool_)
    failed = failed.at[jnp.where(fixed & (holds != positive), row, num_rows), layer].set(True, mode="drop")
    masks = [bits(kind & (positive == sign), words)
             for kind, words in ((fluent, info.words), (derived, info.derived_words)) for sign in (True, False)]
    return *masks, failed, status | jnp.where(wrong, 4, 0).astype(status.dtype)


# ------------------------------------------------------------------------------------------------ the batch


def _signed(fingerprint: int) -> int:
    return fingerprint - (1 << 64) if fingerprint >= 1 << 63 else fingerprint


@jax.tree_util.register_pytree_node_class
class JaxFlatBatch:
    """The graphs of a batch of states as JAX arrays: what a ``FlatBatch`` is, with the same array names, shapes and
    dtypes (an array that the schema does not store raises ``AttributeError``). A pytree, so it passes through
    ``jax.jit``, ``lax.scan`` and ``jax.vmap`` (vmapped, every array gains the leading axis). Encoded with capacities,
    the variable-size arrays have the capacities' sizes, ``device_sizes`` holds the true sizes and flags and, with
    shared statics, ``device_static_sizes`` those of the static blocks; ``sizes`` reads them on the host.
    ``action_rows`` are the labels of the expansion that ``encode(actions=True)`` encoded."""

    __slots__ = ("_arrays", "_graphs", "_sizes", "_static", "_entity_capacity", "_action_rows")

    # (names of the stored arrays, num_relations, layout, index_dtype, schema fingerprint, implicit entities, the layout
    # of the schema, table fingerprint, for a definition its collections). Pytree structures compare it: the layout is
    # one object for all encoders of equal schemas (_device.layout_of).
    def __init__(self, arrays: dict[str, Any], sizes: Optional[Any], static: tuple, graphs: Optional[Any] = None,
                 *, entity_capacity: Optional[int] = None, action_rows: Optional[ActionRows] = None):
        self._arrays = arrays
        self._sizes = sizes
        self._static = static
        self._graphs = graphs
        self._entity_capacity = entity_capacity
        self._action_rows = action_rows

    def tree_flatten(self) -> tuple[tuple, tuple]:
        names = self._static[0]
        return ((*(self._arrays[n] for n in names), self._sizes, self._graphs, self._action_rows),
                (*self._static, self._entity_capacity))

    @classmethod
    def tree_unflatten(cls, static: tuple, children: tuple) -> "JaxFlatBatch":
        names = static[0]
        return cls(dict(zip(names, children[:-3], strict=True)), children[-3], static[:-1], children[-2],
                   entity_capacity=static[-1], action_rows=children[-1])

    @property
    def nbytes_by_array(self) -> dict[str, int]:
        """Output array names and payload bytes, including unused capacity, device counters and stacked axes.
        Uses static shape/dtype metadata only, including inside ``jax.jit``; never waits for the device."""
        arrays = dict(self._arrays)
        if self._graphs is not None:
            arrays["device_graphs"] = self._graphs
        out = {name: int(value.nbytes) for name, value in arrays.items()}
        # (from the shapes: device_sizes of a batch with shared statics is a view of the words the target wrote)
        if self._sizes is not None:
            words = 3 * 8 if self._shared else 0
            out["device_sizes"] = int(self._sizes.nbytes) - words * int(np.prod(self._sizes.shape[:-2], dtype=np.int64))
        if self._shared:
            stacked = self._arrays["static_task_ids"].shape[:-1]
            out["device_static_sizes"] = 3 * 8 * int(np.prod(stacked, dtype=np.int64))
        return out

    @property
    def nbytes(self) -> int:
        """The sum of ``nbytes_by_array``; excludes allocator overhead, inputs, schema and scratch."""
        return sum(self.nbytes_by_array.values())

    @property
    def num_graphs(self) -> int:
        """The number of graphs (states) in the batch: its rows, or its live rows (``device_graphs``, read on the
        host)."""
        if self._graphs is not None:
            return int(_read(self._graphs, "JaxFlatBatch.num_graphs", "device_graphs"))
        return int(self._arrays["task_ids"].shape[-1])

    @property
    def device_graphs(self) -> Optional[Any]:
        """The live rows of a batch encoded with ``live=`` (int32 scalar: the graphs; the per-graph arrays have an
        entry for every row and are zero past them); None otherwise."""
        return self._graphs

    @property
    def action_rows(self) -> Optional[ActionRows]:
        """The expansion rows that the action entities of a batch of ``encode(actions=True)`` stand for
        (:class:`ActionRows`: their labels, offsets and status, without successor rows), or None for any other batch.
        ``mymyr.encoding.action_rows(batch)`` gives the row of each target."""
        return self._action_rows

    @property
    def num_relations(self) -> int:
        """The number of relations of the schema the batch was encoded with."""
        return self._static[1]

    @property
    def _layout(self) -> Any:
        """The layout of the schema (``_device.layout_of``)."""
        return self._static[6]

    @property
    def _shared(self) -> bool:
        """Whether the statics of the batch are blocks of its instances."""
        return "static_task_ids" in self._static[0]

    @property
    def schema(self) -> Any:
        """The EncodingSchema the batch was encoded for."""
        return self._layout.schema

    @property
    def implicit_entities(self) -> bool:
        """True if the batch has no entity_role and entity_ref (see ``FlatBatch.implicit_entities``)."""
        return self._static[5]

    @property
    def device_sizes(self) -> Optional[Any]:
        """After an encoding with capacities: uint32 [S, 2], the S 64-bit words named by ``DeviceFlatBatch.sizes`` (entities,
        tuples, args, targets, history and the overflow flags: 1 a capacity, 2 the index type, 4 an invalid row) as
        uint32 halves, low half first; None for an exact batch."""
        if self._sizes is None or not self._shared:
            return self._sizes
        return self._sizes[..., :-3, :]

    @property
    def device_static_sizes(self) -> Optional[Any]:
        """The sizes of the shared static blocks as uint32 [3, 2]: instances, tuples and args, as uint32 halves, low
        half first; None for a batch without shared statics."""
        if not self._shared:
            return None
        if self._sizes is not None:
            return self._sizes[..., -3:, :]
        offsets = self._arrays["static_offsets"]  # an exact batch: the blocks are its arrays
        counts = jnp.stack([jnp.full(offsets.shape[:-1], self._arrays["static_task_ids"].shape[-1], jnp.uint32),
                            offsets[..., -1].astype(jnp.uint32),
                            jnp.full(offsets.shape[:-1], self._arrays["static_args"].shape[-1], jnp.uint32)], axis=-1)
        return jnp.stack([counts, jnp.zeros_like(counts)], axis=-1)

    @property
    def overflow(self) -> Optional[Any]:
        """After an encoding with capacities: the overflow flags as a uint32 scalar (0: the batch fits), usable under
        ``jax.jit``; None for an exact batch."""
        return None if self._sizes is None else self._sizes[..., _OVERFLOW_WORD, 0]

    @property
    def sizes(self) -> Optional[dict[str, Any]]:
        """After an encoding with capacities: the true entities, tuples, args and targets of the batch (and history
        steps, for a schema with history; with shared statics, ``static_instances``, ``static_tuples`` and
        ``static_args``), and whether it overflowed (``overflow``: the batch is all zero) because of
        the capacities (``capacity_overflow``), the index type (``index_overflow``) or an invalid row
        (``invalid_input``); None for an exact batch. It reads ``device_sizes`` on the host, which waits for the
        computation (not under ``jax.jit``). Of a batch stacked by ``lax.scan`` or ``jax.vmap`` every value is a NumPy
        array over the stacked axes."""
        if self._sizes is None:
            return None
        custom = len(self._static) > 8
        words = _read(self._sizes, "JaxFlatBatch.sizes", "device_sizes")
        return _host_sizes(words, "history_offsets" in self._static[0],
                           tuple(c.name for c in self._collections) if custom else None,
                           "numeric_values" in self._static[0], self._shared)

    @property
    def _collections(self) -> tuple:
        """The collections of the schema's definition (``_device.Collection``), in their order (a batch of a custom
        schema)."""
        return self._static[8] if len(self._static) > 8 else ()

    def as_dict(self, framework: Optional[str] = None) -> dict[str, Any]:
        """The scalars (version, num_graphs, num_relations, layout, index_dtype, schema_fingerprint, table_fingerprint,
        statics) and the arrays
        of the batch. framework: ``"jax"`` (default) or ``"dlpack"`` (the JAX arrays, which speak DLPack) or ``"numpy"``
        (host copies, which wait for the computation). The size words of a definition's batch are uint32 halves
        [6 + collections, 2] in the JAX arrays and uint64 [6 + collections] in NumPy, as a host batch exports them
        (``FlatBatch.from_arrays`` takes them)."""
        relations, layout, index, fingerprint, table_fingerprint = (self._static[k] for k in (1, 2, 3, 4, 7))
        custom = len(self._static) > 8
        graphs = self.num_graphs
        scalars = {
            "version": 2 if custom else 1,
            "num_graphs": graphs,
            "num_relations": relations,
            "layout": layout,
            "index_dtype": index,
            "schema_fingerprint": fingerprint,
            "table_fingerprint": table_fingerprint,
            "statics": int(self._shared),
        }
        if "numeric_values" in self._static[0]:
            scalars["numeric_dtype"] = int(self._layout.numeric_dtype == "float64")
            scalars["numeric_relations"] = self._layout.numeric_relations
        if self._layout.simple:
            scalars["simple_node_labels"] = len(self.schema.simple_label_names)
            scalars["simple_edge_labels"] = len(self.schema.simple_edge_label_names)
        arrays = self._arrays
        if self._graphs is not None:  # the live graphs' entries of the per-graph and per-cell arrays
            g, r = graphs, relations
            extents = {"task_ids": g, "num_objects": g, "entity_offsets": g + 1, "relation_counts": g * r,
                       "relation_offsets": g * r + 1, "relation_arg_offsets": g * r + 1, "goal_complete": g,
                       "target_offsets": g + 1, "history_offsets": g + 1, "node_offsets": g + 1,
                       "edge_offsets": g + 1, **{c.offsets: g + 1 for c in self._collections}}
            arrays = {name: a.reshape(-1)[: extents[name]].reshape((g, r) if name == "relation_counts" else (-1,))
                      if name in extents else a for name, a in arrays.items()}
        if custom and self._sizes is not None:
            arrays = {**arrays, "sizes": self._sizes}
        if framework in (None, "jax", "dlpack"):
            return {**scalars, **arrays}
        if framework == "numpy":
            out = {name: _read(a, "JaxFlatBatch.as_dict", "the arrays, for NumPy") for name, a in arrays.items()}
            if "sizes" in out:
                out["sizes"] = _packed_words(out["sizes"])
            return {**scalars, **out}
        raise _error(f"a JAX batch exports to 'jax', 'dlpack' or 'numpy', not {framework!r}")

    def relation(self, relation: Any) -> Any:
        """The tuples of one relation (a RelationHandle of the schema's definition or a relation name): a
        ``mymyr.encoding.RelationView`` of the batch's JAX arrays, without a copy; its ``counts()`` and ``decode()``
        read them on the host. A view takes a batch that ``lax.scan`` or ``jax.vmap`` did not stack."""
        from mymyr.encoding._spec import RelationView

        schema = self.schema
        try:
            relation_id = schema.relation_id(relation)
        except KeyError:
            raise _error(f"the schema has no relation {relation!r}") from None
        return RelationView(self, relation_id, schema.relation_names[relation_id],
                            int(schema.relation_arities[relation_id]))

    def nodes(self, nodes: Any) -> Any:
        """The nodes of one declared set of the schema's definition (a NodeSet or its name): a
        ``mymyr.encoding.NodeSetView`` of the batch's JAX arrays, without a copy; its ``decode()`` reads them on the
        host. A view takes a batch that ``lax.scan`` or ``jax.vmap`` did not stack."""
        from mymyr.encoding._spec import NodeSetView

        if not self._collections:
            raise _error("the batch's schema has no collections")
        k = definition_index(self.schema, nodes, True)
        c = self._collections[k]
        return NodeSetView(self, k, c.name, c.fields, c.arrays)

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("_") and name in self._arrays:
            return self._arrays[name]  # an array of a collection of the schema's definition
        if name in _ARRAYS:
            raise AttributeError(f"mymyr: encoding: this batch has no {name}")
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __repr__(self) -> str:
        return f"JaxFlatBatch(num_graphs={self.num_graphs}, num_relations={self.num_relations})"

    array_names = _ARRAYS


def _array_property(name: str) -> property:
    def get(self: JaxFlatBatch) -> Any:
        try:
            return self._arrays[name]
        except KeyError:
            raise AttributeError(f"mymyr: encoding: this batch has no {name}") from None

    return property(get, doc=getattr(_device.FlatBatch, name).__doc__)


for _name in _ARRAYS:
    setattr(JaxFlatBatch, _name, _array_property(_name))
del _name


def _packed_words(halves: np.ndarray) -> np.ndarray:
    """uint64 words [...] of their uint32 halves [..., 2], low half first."""
    halves = np.ascontiguousarray(halves, dtype=np.uint32).astype(np.uint64)
    return halves[..., 0] | (halves[..., 1] << np.uint64(32))


def _host_sizes(words: np.ndarray, history: bool, collections: Optional[tuple] = None,
                numeric: bool = False, shared: bool = False) -> dict[str, Any]:
    """The sizes of ``device_sizes`` words (uint32 [..., S, 2]): Python values for one batch, NumPy arrays over the
    leading axes of a stacked batch. ``history``: the schema has history steps (otherwise the dict has the keys of a
    host batch without them). ``collections``: the collection names of a custom schema's definition, whose sizes name
    them as a host batch's do (an empty dict for none); None for a preset's schema. ``numeric``: the schema stores
    numeric values, whose count is the word after the others. ``shared``: the schema shares its statics, and the words
    end with the sizes of the static blocks."""
    packed = _packed_words(words)  # [..., S]
    values = {name: packed[..., k] for k, name in enumerate(_SIZE_FIELDS) if history or name != "history"}
    if collections is not None:
        values["collections"] = {c: packed[..., len(_SIZE_FIELDS) + k] for k, c in enumerate(collections)}
    if numeric:
        values["numeric"] = packed[..., len(_SIZE_FIELDS) + len(collections or ())]
    if shared:
        for k, name in enumerate(("static_instances", "static_tuples", "static_args"), start=packed.shape[-1] - 3):
            values[name] = packed[..., k]
    flags = values["overflow"]
    values["overflow"] = flags != 0
    values["capacity_overflow"] = (flags & _device._OVERFLOW_CAPACITY) != 0
    values["index_overflow"] = (flags & _device._OVERFLOW_INDEX) != 0
    values["invalid_input"] = (flags & _device._OVERFLOW_INPUT) != 0
    if packed.ndim == 1:
        return {name: ({c: int(n) for c, n in v.items()} if isinstance(v, dict) else
                       bool(v) if v.dtype == np.bool_ else int(v)) for name, v in values.items()}
    return values


# ------------------------------------------------------------------------------------------------ the arguments


def _traced(*values: Any) -> bool:
    return any(isinstance(v, jax.core.Tracer) for v in values)


def _read(x: Any, call: str, why: str) -> np.ndarray:
    """``x`` on the host. A device array waits for its computation (``mymyr.cuda.sync_debug_mode``)."""
    return to_numpy(call, why, x)


def _halves(x: Any, name: str, one_row: bool) -> Any:
    """``x`` as uint32 [rows, 2 words]: the u64 words of each row as halves, low half first. A single row [2 words]
    becomes [1, 2 words] when ``one_row``."""
    if isinstance(x, jax.Array):
        if x.dtype in (jnp.uint64, jnp.int64):
            x = jax.lax.bitcast_convert_type(x, jnp.uint32).reshape(*x.shape[:-1], 2 * x.shape[-1])
        elif x.dtype == jnp.int32:
            x = jax.lax.bitcast_convert_type(x, jnp.uint32)
        elif x.dtype != jnp.uint32:
            raise _error(f"'{name}' must hold uint32 or int32 halves or uint64 or int64 words, not {x.dtype}")
    else:
        a = host_array(x, name)
        if a.dtype in (np.uint64, np.int64):
            a = np.ascontiguousarray(a).view(np.uint32)
        elif a.dtype in (np.uint32, np.int32):
            a = a.view(np.uint32)
        else:
            raise _error(f"'{name}' must hold uint32 or int32 halves or uint64 or int64 words (task.encode(states)), "
                         f"not {a.dtype}")
        x = jnp.asarray(a)
    if x.ndim == 1 and one_row:
        x = x.reshape(1, x.shape[0])
    if x.ndim != 2 or x.shape[1] % 2:
        raise _error(f"'{name}' must be [rows, 2 words] uint32 halves (or [rows, words] 64-bit words), got shape "
                     f"{tuple(x.shape)}")
    return x


def _rows(states: Any, reg: _Registration) -> Any:
    """The state rows of a call as uint32 halves. The rows of a table with numeric functions end with its numeric words
    (``task.encode(states)``, ``rl.initial_states``)."""
    rows = _halves(states, "states", True)
    need = reg.info["numeric_words"]
    if rows.shape[1] // 2 < need:
        raise _error(f"the rows have {rows.shape[1] // 2} words, fewer than the {need} numeric words that the rows of "
                     "the table end with: encode rows of atom words followed by numeric words (task.encode(states) "
                     "gives them)")
    return rows


def _task_ids(task_ids: Any, graphs: int, instances: int) -> Any:
    if task_ids is None:
        if instances > 1 and graphs:
            raise _error("task_ids are required for a table of several instances")
        return jnp.zeros((0,), jnp.int32)
    if isinstance(task_ids, jax.Array):
        if not jnp.issubdtype(task_ids.dtype, jnp.integer):
            raise _error(f"task_ids must be integers, not {task_ids.dtype}")
        ids = task_ids.astype(jnp.int32)
        if _wider_than_int32(task_ids.dtype):
            if _traced(task_ids):
                # a traced id that int32 cannot hold is an invalid id (-1), not its narrowed value
                ids = jnp.where(_outside_int32_traced(task_ids), jnp.int32(-1), ids)
            elif _outside_int32(_read(task_ids, "encode", "the 64-bit task_ids, checked for int32")):
                raise ValueError("mymyr: 'task_ids' has a value that int32 cannot hold")
    else:
        a = host_array(task_ids, "task_ids")
        if a.size and not np.issubdtype(a.dtype, np.integer):
            raise _error(f"task_ids must be integers, not {a.dtype}")
        if _outside_int32(a):
            raise ValueError("mymyr: 'task_ids' has a value that int32 cannot hold")
        ids = jnp.asarray(a.astype(np.int32))
    if ids.ndim == 0:
        ids = ids.reshape(1)
    if ids.shape != (graphs,):
        raise _error(f"task_ids must be [{graphs}] (one per row), got shape {tuple(ids.shape)}")
    return ids


def _goals(goals: Any, graphs: int) -> tuple[Any, Any, Any, Any]:
    empty = jnp.zeros((0,), jnp.uint32)
    if goals is None:
        return empty, empty, empty, empty
    if isinstance(goals, str) or not hasattr(goals, "__len__") or len(goals) not in (2, 4):
        raise _error("goals are (goal_pos, goal_neg) or (goal_pos, goal_neg, goal_derived_pos, goal_derived_neg)")
    names = ("goal_pos", "goal_neg", "goal_derived_pos", "goal_derived_neg")
    masks = [_halves(g, names[k], True) for k, g in enumerate(goals)]
    for k in range(0, len(masks), 2):
        p, n = masks[k], masks[k + 1]
        if p.shape != n.shape:
            raise _error(f"'{names[k]}' and '{names[k + 1]}' must have the same shape")
        if p.shape[0] not in (graphs, 1):
            raise _error(f"'{names[k]}' must have one row per state ({graphs}) or one row for all")
    masks += [empty] * (4 - len(masks))
    return masks[0], masks[1], masks[2], masks[3]


def _constants(masks: Any, name: str, graphs: int, width: int) -> Any:
    """The constant literals of a GoalMasks or LayerMasks as an int32 operand [N or 1, K, C], [0] without; C is at
    least ``width``."""
    constants = getattr(masks, "constants", None)
    if constants is None:
        return jnp.zeros((0,), jnp.int32)
    if isinstance(constants, jax.Array):
        if constants.dtype != jnp.int32:
            raise _error(f"'{name}' must be int32, not {constants.dtype}")
        c = constants
    else:
        a = host_array(constants, name)
        if a.dtype != np.int32:
            raise _error(f"'{name}' must be int32, not {a.dtype}")
        c = jnp.asarray(a)
    if c.ndim != 3 or c.shape[0] not in (graphs, 1):
        raise _error(f"'{name}' must be int32 [N, K, C] with one row per state ({graphs}) or one row for all, not of "
                     f"shape {tuple(c.shape)}")
    if c.shape[1] != 0 and c.shape[2] < width:
        raise _error(f"'{name}' has {c.shape[2]} columns, at least {width} are needed (3 + the widest predicate's "
                     "arity)")
    return c


def _layer_halves(x: Any, name: str) -> Any:
    """``x`` as uint32 [rows, layers, 2 words]: masks of u64 words as halves, low half first."""
    if x is None:
        raise _error(f"'{name}' must be an array, not None")
    if isinstance(x, jax.Array):
        if x.dtype in (jnp.uint64, jnp.int64):
            x = jax.lax.bitcast_convert_type(x, jnp.uint32).reshape(*x.shape[:-1], 2 * x.shape[-1])
        elif x.dtype == jnp.int32:
            x = jax.lax.bitcast_convert_type(x, jnp.uint32)
        elif x.dtype != jnp.uint32:
            raise _error(f"'{name}' must hold uint32 or int32 halves or uint64 or int64 words, not {x.dtype}")
    else:
        a = host_array(x, name)
        if a.dtype in (np.uint64, np.int64, np.uint32, np.int32):
            a = np.ascontiguousarray(a).view(np.uint32)
        else:
            raise _error(f"'{name}' must hold uint32 or int32 halves or uint64 or int64 words, not {a.dtype}")
        x = jnp.asarray(a)
    if x.ndim != 3 or x.shape[2] % 2:
        raise _error(f"'{name}' must be an array of masks [N, layers, 2 words] uint32 halves (or [N, layers, words] "
                     f"64-bit words), got shape {tuple(x.shape)}")
    return x


_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1


def _wider_than_int32(dtype: Any) -> bool:
    """Whether an integer dtype has values that int32 cannot hold."""
    limits = jnp.iinfo(dtype)
    return limits.min < _INT32_MIN or limits.max > _INT32_MAX


def _outside_int32(a: np.ndarray) -> bool:
    """Whether an integer array has an entry that int32 cannot hold."""
    if not a.size:
        return False
    if np.issubdtype(a.dtype, np.unsignedinteger):
        return bool(a.max() > _INT32_MAX)
    return bool(a.min() < _INT32_MIN or a.max() > _INT32_MAX)


def _outside_int32_traced(x: Any) -> Any:
    """The mask of the entries of an integer array that int32 cannot hold."""
    if jnp.iinfo(x.dtype).min >= 0:
        return x > _INT32_MAX
    return (x < _INT32_MIN) | (x > _INT32_MAX)


def _ints(x: Any, name: str, shape: tuple[int, ...]) -> tuple[Any, Optional[Any]]:
    """``x`` as int32 of ``shape`` and, for a traced array of an integer type wider than int32, the mask of its entries
    that int32 cannot hold (None where every entry is known to fit). A concrete entry outside int32 raises ValueError,
    as the host encoder does."""
    def refuse() -> ValueError:
        return ValueError(f"mymyr: '{name}' has a value that int32 cannot hold")

    outside = None
    if isinstance(x, jax.Array):
        if not jnp.issubdtype(x.dtype, jnp.integer):
            raise _error(f"'{name}' must be integers, not {x.dtype}")
        if _wider_than_int32(x.dtype):
            if _traced(x):
                outside = _outside_int32_traced(x)
            elif _outside_int32(_read(x, "encode", f"the 64-bit '{name}', checked for int32")):
                raise refuse()
        t = x.astype(jnp.int32)
    else:
        a = host_array(x, name)
        if a.size and not np.issubdtype(a.dtype, np.integer):
            raise _error(f"'{name}' must be integers, not {a.dtype}")
        if _outside_int32(a):
            raise refuse()
        t = jnp.asarray(a.astype(np.int32))
    if tuple(t.shape) != shape:
        raise _error(f"'{name}' must be int32 of shape {list(shape)}, not of shape {list(t.shape)}")
    return t, outside


def _layer_pair(items: tuple, at: int, names: tuple, graphs: int, may_share: bool) -> tuple[Any, Any]:
    """The masks ``items[at]`` and ``items[at + 1]`` as halves, checked to be a pair of one row per state (or of one
    row for all, if ``may_share``)."""
    pos, neg = _layer_halves(items[at], names[at]), _layer_halves(items[at + 1], names[at + 1])
    if pos.shape != neg.shape:
        raise _error(f"'{names[at + 1]}' has another shape than '{names[at]}'")
    rows = pos.shape[0]
    if rows != graphs and not (may_share and rows == 1):
        raise _error(f"'{names[at]}' has {rows} rows: one per state ({graphs})" +
                     (" or a single shared row" if may_share else ""))
    if at and pos.shape[1] != items[0].shape[1]:
        raise _error(f"'{names[at]}' has {pos.shape[1]} layers, '{names[0]}' has {items[0].shape[1]}")
    return pos, neg


def _subgoals(subgoals: Any, graphs: int, reg: _Registration) -> tuple[Any, ...]:
    """The four subgoal operands: (pos, neg, derived_pos, derived_neg), [0] for an absent pair."""
    empty = jnp.zeros((0,), jnp.uint32)
    if subgoals is None:
        return empty, empty, empty, empty
    if isinstance(subgoals, str) or not hasattr(subgoals, "__len__") or len(subgoals) not in (2, 4):
        raise _error("subgoals must be (pos, neg) or (pos, neg, derived_pos, derived_neg)")
    names = ("subgoals[0] (pos)", "subgoals[1] (neg)", "subgoals[2] (derived_pos)", "subgoals[3] (derived_neg)")
    items = tuple(subgoals)
    out = [*_layer_pair(items, 0, names, graphs, True)]
    items = (out[0], *items[1:])
    if len(items) == 4:
        out += _layer_pair(items, 2, names, graphs, True)
    layers, levels = out[0].shape[1], reg.options["max_goal_level"]
    if layers and not levels:
        raise _error("subgoal layers are given, but the schema has no subgoal relations")
    if layers > levels:
        raise _error(f"{layers} subgoal layers are given, the schema has {levels} levels")
    return (*out, *[empty] * (4 - len(out)))


def _history(history: Any, graphs: int, reg: _Registration) -> tuple[Any, ...]:
    """The eight history operands: (pos, neg, dt, count, derived_pos, derived_neg, action_schema, action_binding), [0]
    for an absent one."""
    empty, none = jnp.zeros((0,), jnp.uint32), jnp.zeros((0,), jnp.int32)
    if history is None:
        return empty, empty, none, none, empty, empty, none, none
    if isinstance(history, str) or not hasattr(history, "__len__") or len(history) not in (3, 4, 6, 8):
        raise _error("history must be (pos, neg, dt), (pos, neg, dt, count), (pos, neg, dt, count, derived_pos, "
                     "derived_neg) or (pos, neg, dt, count, derived_pos, derived_neg, action_schema, action_binding)")
    names = ("history[0] (pos)", "history[1] (neg)", "history[2] (dt)", "history[3] (count)",
             "history[4] (derived_pos)", "history[5] (derived_neg)", "history[6] (action_schema)",
             "history[7] (action_binding)")
    items = tuple(history)
    actions = len(items) == 8
    if actions and (items[6] is None or items[7] is None):
        raise _error(f"'{names[6]}' and '{names[7]}' must be arrays, not None")
    if actions and not reg.options["history_actions"]:
        raise _error("history actions are given, but the schema has no history actions (history_actions)")
    if actions and items[0] is None and items[1] is None:
        # steps of actions alone: no masks
        if items[4] is not None or items[5] is not None:
            raise _error("the history's derived masks need its masks over the fluent slots")
        pos = neg = empty
        steps = int(np.shape(items[6])[1]) if np.ndim(items[6]) == 2 else -1
        if steps < 0:
            raise _error(f"'{names[6]}' must be int32 of shape [{graphs}, steps], not of shape "
                         f"{list(np.shape(items[6]))}")
    else:
        pos, neg = _layer_pair(items, 0, names, graphs, False)
        steps = pos.shape[1]
    if steps and not reg.options["history"]:
        raise _error("history steps are given, but the schema has no history relations")
    dt_outside = count_outside = None
    if items[2] is None:
        if graphs * steps:
            raise _error(f"'{names[2]}' must be an array, not None")
        dt = none
    else:
        dt, dt_outside = _ints(items[2], names[2], (graphs, steps))
    count = none
    if len(items) >= 4 and items[3] is not None:
        count, count_outside = _ints(items[3], names[3], (graphs,))
    if steps == 0:
        dt_outside = None
    action_schema = action_binding = none
    outside = [dt_outside]
    if actions:
        width = int(np.shape(items[7])[2]) if np.ndim(items[7]) == 3 else -1
        action_schema, schema_outside = _ints(items[6], names[6], (graphs, steps))
        action_binding, binding_outside = _ints(items[7], names[7], (graphs, steps, width))
        outside += [schema_outside, None if binding_outside is None else binding_outside.any(axis=2)]
    if any(o is not None for o in outside) or count_outside is not None:
        # a traced entry that int32 cannot hold makes its row invalid: its count becomes -1, which the target flags
        # (the invalid-input flag) as it flags any count outside [0, steps]
        bad = jnp.zeros((graphs,), jnp.bool_)
        for o in outside:
            if o is not None and steps:
                bad = bad | o.any(axis=1)
        if count_outside is not None:
            bad = bad | count_outside
        valid = count if count.shape == (graphs,) else jnp.full((graphs,), steps, jnp.int32)
        count = jnp.where(bad, jnp.int32(-1), valid)
    derived = (empty, empty)
    if len(items) >= 6 and not (actions and items[4] is None and items[5] is None):
        if pos is empty:
            raise _error("the history's derived masks need its masks over the fluent slots")
        derived = _layer_pair((pos, *items[1:]), 4, names, graphs, False)
    return pos, neg, dt, count, *derived, action_schema, action_binding


def _cuda_devices() -> list:
    """One CUDA device of this process per model of GPU, JAX's default device standing for its own; none when JAX has no
    CUDA backend. A scratch size depends on the model of its device, and a call that ``jax.shard_map`` runs on several
    takes the largest."""
    try:
        devices = jax.local_devices(backend="gpu")
    except RuntimeError:
        return []
    default = jax.config.jax_default_device
    if default in devices:
        devices = [default, *devices]
    return list({d.device_kind: d for d in reversed(devices)}.values())


def _ordinal(device: Any) -> int:
    """The CUDA ordinal of a JAX device: its local hardware id (0 is a valid one), else its id."""
    local = getattr(device, "local_hardware_id", None)
    return int(device.id if local is None else local)


def _scratch(reg: _Registration, handle: int, graphs: int, derived: bool, args: int) -> Optional[int]:
    """The bytes of the call's scratch result: the device encoder's scratch for `graphs` rows (with `derived`: the rows
    come with their derived words, otherwise the device evaluates them; a Simple graph without relation arrays also
    keeps those of `args` arguments there) plus 255 bytes of alignment slack, or None without a CUDA backend (the CPU
    target needs none)."""
    if not reg.info["cuda"]:
        return None
    ordinals = tuple(map(_ordinal, _cuda_devices()))
    if not ordinals:
        return None
    args = args if reg.layout.simple and not reg.layout.emits_relations else 0
    key = (graphs, ordinals, derived, args)
    n = reg.scratch.get(key)
    if n is None:
        n = reg.scratch[key] = max(_encoding_jax.scratch_bytes(handle, graphs, ordinal, derived, args)
                                   for ordinal in ordinals) + 255
    return n


@functools.partial(jax.jit, static_argnums=(0, 2, 3, 4), inline=True)
def _target_call(target: str, rows: tuple, results: tuple, scratch: Optional[int], attributes: tuple) -> tuple:
    """A call of an encoding target over the arrays ``rows``: its arrays, as ``results`` gives them ((shape, dtype)
    each). On CUDA the target has one result more, its device scratch of ``scratch`` bytes (None: no CUDA backend).
    An eager call is compiled as well (once for its shapes and attributes), since only a compiled call runs where its
    arrays are: outside a trace, ``platform_dependent`` takes the platform of JAX's default device."""

    def call(size: Optional[int], *arrays: Any) -> tuple:
        shapes = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in results]
        if size is not None:
            shapes.append(jax.ShapeDtypeStruct((size,), jnp.uint8))
        # contiguous row-major buffers in and out (major-to-minor axis orders): the target reads every array at its
        # extents
        out = _ffi.ffi_call(
            target, shapes, vmap_method="sequential", input_layouts=[tuple(range(a.ndim)) for a in arrays],
            output_layouts=[tuple(range(len(s.shape))) for s in shapes],
        )(*arrays, **{name: np.asarray(value, np.int64) if isinstance(value, tuple) else np.int64(value)
                      for name, value in attributes})  # fmt: skip
        return tuple(out[: len(results)])

    if scratch is None:
        return call(None, *rows)
    return jax.lax.platform_dependent(*rows, cpu=functools.partial(call, None), cuda=functools.partial(call, scratch))


def _call(handle: int, reg: _Registration, operands: tuple, graphs: int, entities: int, args: int, targets: int,
          history: int, numeric: int, static_instances: int, static_args: int,
          threads: int) -> tuple[dict[str, Any], Any]:
    """One mymyr_encode_flat or mymyr_encode_flat_blocks call: the stored arrays by name and the sizes."""
    # the FFI results: the arrays of the target in their order, then the sizes, which a schema that stores numeric
    # values gives one more word and shared statics three more
    blocks = reg.layout.simple or reg.layout.shared
    specs = reg.layout.specs(jnp, graphs, entities, args, targets, history, numeric=numeric,
                             static_instances=static_instances, static_args=static_args)
    specs = {name: specs[name] for name in (_ARRAYS if blocks else _FLAT_ARRAYS)}
    size_words = len(_SIZE_FIELDS) + int(reg.layout.numeric) + 3 * int(reg.layout.shared)
    results = (*((tuple(shape), dtype) for shape, dtype in specs.values()), ((size_words, 2), jnp.uint32))
    attributes = (("args", args), ("entities", entities), ("handle", handle), ("history", history),
                  ("numeric", numeric), ("targets", targets), ("threads", threads))
    if blocks:
        attributes += (("static_args", static_args), ("static_instances", static_instances))
    # the derived words count as given if the call has all that the encoder reads: also those of the previous states
    given = operands[2].shape[0] != 0 and (operands[-1].shape[0] != 0 or operands[-2].ndim != 2)
    scratch = _scratch(reg, handle, graphs, given, args)
    target = "mymyr_encode_flat_blocks" if blocks else "mymyr_encode_flat"
    out = _target_call(target, tuple(operands), results, scratch, attributes)
    arrays = {name: out[k] for k, name in enumerate(specs) if reg.layout.present(name)}
    return arrays, out[len(specs)]


# ------------------------------------------------------------------------------------------------ the call signature
# A schema with relation definitions is encoded through mymyr_encode_flat_v2: the encoder's call signature
# (mymyr.encoding._call) with the u64 words of its word operands and its size words as uint32 halves.

_CALL_DTYPES = {"uint32": jnp.uint32, "int32": jnp.int32, "int64": jnp.int64, "uint8": jnp.uint8}
_CALL_INPUTS = {"uint64": jnp.uint32, "int32": jnp.int32}  # the logical dtype of an input's array: words are halves


def _call_words(x: Any, name: str) -> Any:
    """``x`` (u64 words [..., W] as uint64 / int64, or halves [..., 2 W] as uint32 / int32) as uint32 halves."""
    if isinstance(x, jax.Array):
        if x.dtype in (jnp.uint64, jnp.int64):
            return jax.lax.bitcast_convert_type(x, jnp.uint32).reshape(*x.shape[:-1], 2 * x.shape[-1])
        if x.dtype == jnp.int32:
            return jax.lax.bitcast_convert_type(x, jnp.uint32)
        if x.dtype != jnp.uint32:
            raise _error(f"'{name}' must hold uint32 or int32 halves or uint64 or int64 words, not {x.dtype}")
        return x
    a = host_array(x, name)
    if a.dtype in (np.uint64, np.int64):
        a = np.ascontiguousarray(a).view(np.uint32)
    elif a.dtype in (np.uint32, np.int32):
        a = a.view(np.uint32)
    else:
        raise _error(f"'{name}' must hold uint32 or int32 halves or uint64 or int64 words, not {a.dtype}")
    return jnp.asarray(a)


def _call_ints(x: Any, name: str) -> Any:
    """``x`` as int32: a concrete entry outside int32 raises ValueError, and so does a traced array of a type wider
    than int32 (its values cannot be checked before the call narrows them)."""
    if isinstance(x, jax.Array):
        if not jnp.issubdtype(x.dtype, jnp.integer):
            raise _error(f"'{name}' must be integers, not {x.dtype}")
        if _wider_than_int32(x.dtype):
            if _traced(x):
                raise ValueError(f"mymyr: '{name}' is a traced {x.dtype} array: pass int32 (a traced value cannot be "
                                 "checked before it is narrowed to int32)")
            if _outside_int32(_read(x, "encode", f"the 64-bit '{name}', checked for int32")):
                raise ValueError(f"mymyr: '{name}' has a value that int32 cannot hold")
        return x.astype(jnp.int32)
    a = host_array(x, name)
    if a.size and not np.issubdtype(a.dtype, np.integer):
        raise _error(f"'{name}' must be integers, not {a.dtype}")
    if _outside_int32(a):
        raise ValueError(f"mymyr: '{name}' has a value that int32 cannot hold")
    return jnp.asarray(a.astype(np.int32))


def _call_scratch(reg: _Registration, handle: int, present: tuple, extents: tuple, caps: tuple) -> Optional[int]:
    """The bytes of a call's scratch result on this process's CUDA devices (plus 255 bytes of alignment slack), or None
    without a CUDA backend. The key is the whole variant and shape: the presence bitmap, every operand extent and every
    capacity, and the devices."""
    if not reg.info["cuda"]:
        return None
    ordinals = tuple(map(_ordinal, _cuda_devices()))
    if not ordinals:
        return None
    key = (present, extents, caps, ordinals)
    n = reg.call_scratch.get(key)
    if n is None:
        n = max(_encoding_jax.call_scratch_bytes(handle, list(present), [list(e) for e in extents], list(caps),
                                                 ordinal) for ordinal in ordinals) + 255
        with _lock:
            reg.call_scratch[key] = n
    return n


def _call_v2(handle: int, reg: _Registration, present: tuple, operands: list, graphs: int, caps: tuple,
             threads: int) -> tuple[dict[str, Any], Any]:
    """One mymyr_encode_flat_v2 call: the arrays by name and the size words."""
    v = reg.template.variant(present, "halves", "halves")
    values = reg.template.values(graphs, caps)
    results = tuple((tuple(shape), _CALL_DTYPES[dtype])
                    for shape, (_, dtype, _) in zip(v.result_shapes(values), v.results, strict=True))
    attributes = (("capacities", tuple(caps)), ("handle", handle), ("present", tuple(present)), ("threads", threads))
    rows = tuple(operands)
    scratch = _call_scratch(reg, handle, present, tuple(tuple(int(d) for d in a.shape) for a in rows), caps)
    out = _target_call("mymyr_encode_flat_v2", rows, results, scratch, attributes)
    return dict(zip(v.names[:-1], out[:-1], strict=True)), out[-1]


def _encode_call(handle: int, reg: _Registration, states: Any, task_ids: Any, derived: Any, goals: Any,
                 subgoals: Any, history: Any, inputs: Any, capacities: Optional[dict], threads: int,
                 live: Any, actions: Any, expansion: dict, previous: Any, previous_derived: Any) -> JaxFlatBatch:
    """``encode`` of a schema with relation definitions (mymyr_encode_flat_v2)."""
    from mymyr.encoding import _call

    encoder = reg.encoder()
    if encoder is None:
        raise _error(f"the encoder of handle {handle} was collected")
    if inputs and any(isinstance(key, str) and key in reg.template.groups for key in inputs):
        states, task_ids, inputs = call_inputs(states, task_ids, inputs, tuple(reg.template.input_index))
    if states is None:
        raise TypeError("mymyr: encoding: the call needs the states of its rows (only a tree supplies its own)")
    rows = _rows(states, reg)
    graphs = int(rows.shape[0])
    if task_ids is None and reg.info["instances"] > 1 and graphs:
        raise _error("task_ids are required for a table of several instances")
    count = None
    if live is not None:
        if capacities is None:
            raise _error("live rows need capacities (the arrays keep the entries of every row)")
        count = live_count(live, graphs)
        live = jnp.stack([count.astype(jnp.uint32), jnp.uint32(0)])
    if derived is None or (previous is not None and previous_derived is None):
        _check_evaluated(reg, graphs, goals, subgoals is not None and len(subgoals) == 4, previous)
    if previous is not None:
        previous, previous_derived = _previous(reg, previous, previous_derived, rows)
        previous_derived = previous_derived if previous_derived.ndim == 2 else None
    caps = successors = None
    if capacities is not None:
        capacities, successors = _split(capacities, actions)
        caps = _call.capacities_of(encoder, {k: c for k, c in capacities.items() if k != "graphs"})
        if capacities.get("graphs", graphs) < graphs:
            raise _error(f"the batch has {graphs} graphs, more than the capacity {capacities['graphs']}")
    kept = None
    if actions is not None:
        ids = _task_ids(task_ids, graphs, reg.info["instances"])
        bound = None if caps is None else actions_bound(encoder, {"graphs": graphs, **capacities})
        actions, kept = _action_operands(encoder, reg, actions, rows, ids, count, bound, successors, expansion)
    slots = _call.operands(encoder, rows, task_ids, derived=derived, goals=goals, subgoals=subgoals,
                           history=history, actions=actions, inputs=inputs, live=live, previous=previous,
                           previous_derived=previous_derived)
    reg.template.complete(slots, graphs, lambda shape, dtype: jnp.zeros(shape, _CALL_INPUTS[dtype]))
    present = tuple(s is not None for s in slots)
    v = reg.template.variant(present, "halves", "halves")
    operands = []
    for op, slot in zip(v.signature["operands"], v.slots, strict=True):
        value = slots[slot]
        if op["logical"] < 0:
            operands.append(value)
        elif op["dtype"] == "uint32":
            operands.append(_call_words(value, op["name"]))
        else:
            operands.append(_call_ints(value, op["name"]))
    names = v.names[:-1]
    collections = reg.template.collections
    static = (names, reg.layout.relations, 1 if reg.options["layout"] == "relation" else 0,
              1 if reg.options["index_dtype"] == "int64" else 0, _signed(reg.fingerprint),
              bool(not reg.layout.entity_arrays), reg.layout, _signed(reg.table_fingerprint),
              collections)
    if caps is not None:
        arrays, sizes = _call_v2(handle, reg, present, operands, graphs, caps, threads)
        return JaxFlatBatch(arrays, sizes, static, count, entity_capacity=caps[0], action_rows=kept)
    if _traced(*operands):
        raise _need_capacities(reg)
    caps, sizes = _eager_capacities(handle, reg, present, operands, graphs, threads, actions is not None)
    arrays, words = _call_v2(handle, reg, present, operands, graphs, caps, threads)
    extents = {"entity_role": "entities", "entity_ref": "entities", "relation_args": "args",
               "target_entity": "targets", "target_group": "targets", "history_entity": "history",
               "history_dt": "history"}  # fmt: skip
    cut = {}
    for name in names:
        if name in extents:
            cut[name] = sizes[extents[name]]
    for c in reg.template.collections:
        for array in c.arrays[1:]:
            cut[array] = sizes["collections"][c.name]
    arrays = {name: a[: cut[name]] if name in cut else a for name, a in arrays.items()}
    arrays["sizes"] = words  # the size words of the exact batch, as as_dict exports them
    return JaxFlatBatch(arrays, None, (names + ("sizes",), *static[1:]), entity_capacity=sizes["entities"],
                        action_rows=kept)


def _eager_capacities(handle: int, reg: _Registration, present: tuple, operands: list, graphs: int,
                      threads: int, actions: bool) -> tuple[tuple, dict]:
    """The capacities of an eager call without capacities and the batch's sizes: the call runs at zero capacities to
    count the batch (its size words are the true sizes), then at the counted ones rounded up to powers of two, held
    per number of rows so that batches of similar sizes reuse one compiled call."""
    history = reg.layout.history
    collections = tuple(c.name for c in reg.template.collections)
    zero = (0,) * (4 + len(collections))
    _, words = _call_v2(handle, reg, present, operands, graphs, zero, threads)
    sizes = _host_sizes(_read(words, "encode without capacities", "the batch's sizes"), history, collections)
    _check_sizes(sizes, actions)
    counted = (sizes["entities"], sizes["args"], sizes.get("targets", 0), sizes.get("history", 0),
               *(sizes["collections"][c] for c in collections))
    with _lock:
        held = reg.held.get(("call", graphs), zero)
        held = tuple(max(h, _rounded(n)) for h, n in zip(held, counted, strict=True))
        reg.held[("call", graphs)] = held
    return held, sizes


# ------------------------------------------------------------------------------------------------ the actions


def _need_capacities(reg: _Registration) -> ValueError:
    return _error("capacities are required under jax.jit and other transformations (the arrays need static shapes): "
                  "pass capacities=dict(graphs=, entities=, args=, targets=, history="
                  f"{', numeric=' if reg.layout.numeric else ''}"
                  f"{', static_instances=, static_args=' if reg.layout.shared else ''}"
                  f"{', collections=' if reg.layout.custom else ''})")


def _split(capacities: dict, actions: Any) -> tuple[dict, Optional[int]]:
    """The capacities of the encoding and the bound ``successors`` of the expansion of ``actions=True``."""
    if actions is not True:
        return capacities, None
    from mymyr.encoding._flat import split_successors

    out, successors = split_successors(capacities)
    return out, successors  # type: ignore[return-value]


def _given_rows(actions: Any, graphs: int, label_width: int, after: bool = False) -> Any:
    """The rows of an expansion that the caller made, as int32 arrays checked against the call's rows; ``after``: with
    the states they lead to (ReachedRows)."""
    succ = getattr(actions, "succ", None)
    derived = getattr(actions, "derived", None)
    if any(not hasattr(actions, name) for name in ROWS[:3]):
        if not isinstance(actions, (tuple, list)) or len(actions) != 3:
            raise _error("actions must be True or the rows of an expansion (mymyr.rl.jax.expand_flat, ActionRows, "
                         f"rl.expand or (schema, binding, offsets)), not {type(actions).__name__}")
        schema, binding, offsets = actions
        actions = ActionRows(None, schema, binding, offsets)
    arrays = {}
    for name in ROWS:
        value = getattr(actions, name, None)
        if value is not None:
            arrays[name] = _call_ints(value, f"actions.{name}")
        elif name in ROWS[:3]:
            raise _error(f"'actions.{name}' must be an array, not None")
    if arrays["offsets"].shape != (graphs + 1,):
        raise _error(f"'actions.offsets' must be [{graphs + 1}], one per state and one more, not "
                     f"{list(arrays['offsets'].shape)}")
    if arrays["schema"].ndim != 1:
        raise _error(f"'actions.schema' must be [rows], not {list(arrays['schema'].shape)}")
    rows, width = arrays["schema"].shape[0], arrays["binding"].shape
    if len(width) != 2 or width[0] != rows or width[1] < label_width:
        raise _error(f"'actions.binding' must be [{rows}, objects] with at least the table's label width "
                     f"{label_width}, not {list(width)}")
    for name in ("parent", "index"):
        if name in arrays and arrays[name].shape != (rows,):
            raise _error(f"'actions.{name}' must be [{rows}], one per expansion row, not {list(arrays[name].shape)}")
    if "status" in arrays:
        if arrays["status"].size != 1:
            raise _error(f"'actions.status' is one word, not {list(arrays['status'].shape)}")
        arrays["status"] = arrays["status"].reshape(1)
    given = ActionRows(**{name: arrays.get(name) for name in ActionRows._fields})
    if not after:
        return given
    if succ is None:
        raise _error("the definition reads the states that the actions lead to: pass the expansion with its successor "
                     "states (mymyr.rl.jax.expand_flat), not its labels alone")
    states = {}
    for name, value in (("succ", succ), ("derived", derived)):
        if value is not None:
            words = states[name] = _call_words(value, f"actions.{name}")
            if words.ndim != 2 or words.shape[0] != rows:
                raise _error(f"'actions.{name}' must be [{rows}, words], one row per expansion row, not "
                             f"{list(words.shape)}")
    return ReachedRows(*given, **states)


def _action_operands(encoder: Any, reg: _Registration, actions: Any, rows: Any, ids: Any, live: Any,
                     bound: Optional[int], successors: Optional[int],
                     expansion: dict) -> tuple[Any, Optional[ActionRows]]:
    """The expansion rows that a call encodes and those its batch keeps (of ``actions=True``). ``bound`` is the most
    encoded actions of its capacities (``actions_bound``), None for an exact batch of concrete rows; ``expansion`` the
    options of the expansion."""
    from mymyr.encoding._device_actions import table_of

    if not encoder.reads_actions:
        raise _error("actions are given, but the schema has no action relations")
    _check_actions(reg, "leave the actions out (actions=None), or encode them with outputs=('relations',)")
    table = table_of(encoder)
    graphs = int(rows.shape[0])
    if actions is not True:
        return _given_rows(actions, graphs, table.label_width, reg.layout.reads_after), None
    return _expanded(encoder, reg, table, rows, ids, live, bound, successors, expansion)


def _expanded(encoder: Any, reg: _Registration, table: Any, rows: Any, ids: Any, live: Any, bound: Optional[int],
              successors: Optional[int], expansion: dict) -> tuple[Any, ActionRows]:
    """The rows of the expansion of the states, over ``table`` (the encoder's instances), as a call takes them and as
    its batch keeps them. They differ without capacities (``bound`` None): the call takes arrays with some room, so that
    batches of similar sizes share its compiled form, and the batch keeps exactly the rows. The call's also have the
    states they lead to where the encoder reads those."""
    check_action_rows(encoder, table, expansion.get("drop_noops", False))
    table = table._action_table  # probabilistic: the actions alone
    after = reg.layout.reads_after
    # the device evaluates the derived atoms of the states after the actions from their atom words, which is exact
    # unless an axiom reads a numeric value: the expansion of a numeric table gives their derived words
    derived = bool(after and table.numeric and table.derived_words)
    if ids is not None and ids.shape[0] != rows.shape[0]:
        ids = None  # a table of one instance
    if bound is not None:
        given = bounded_rows(encoder, table, rows, ids, bound, successors=successors, live=live, succ=after,
                             derived=derived, **expansion)
        return given, ActionRows(*given[:len(ActionRows._fields)])
    if _traced(rows, *(() if ids is None else (ids,))):
        raise _need_capacities(reg)
    key = ("actions", int(rows.shape[0]))
    with _lock:
        (held,) = reg.held.get(key, (0,))
    given, total, room = exact_rows(table, rows, ids, held, succ=after, derived=derived, **expansion)
    with _lock:
        reg.held[key] = (max(room, *reg.held.get(key, (0,))),)
    return given, ActionRows(*(a if a is None or name in ("offsets", "status") else a[:total]
                               for name, a in zip(ActionRows._fields, given)))


def observed_actions(encoder: Any, table: Any, states: Any, ids: Any, capacities: Optional[dict],
                     successors: Optional[int], *, live: Any = None, **expansion: Any) -> tuple[ActionRows, ActionRows]:
    """The expansion of an environment's rows for its encoding with ``capacities``: the rows to pass as ``actions`` and
    those of its observation."""
    _ffi.register()
    _, reg = _registration(encoder)
    rows = _halves(states, "states", True)
    ids = _task_ids(ids, int(rows.shape[0]), reg.info["instances"])
    if capacities is not None:  # the encoding refuses malformed ones, but the expansion comes before it
        if reg.layout.custom:
            from mymyr.encoding import _call

            _call.capacities_of(encoder, {k: c for k, c in capacities.items() if k != "graphs"})
        else:
            _device._capacities(capacities, reg.layout)
    bound = None if capacities is None else actions_bound(encoder, {"graphs": int(rows.shape[0]), **capacities})
    return _expanded(encoder, reg, table, rows, ids, live, bound, successors, expansion)


def _check_evaluated(reg: _Registration, graphs: int, goals: Any, derived_layers: bool, previous: Any) -> None:
    """Refuses a call without all the derived words that it reads if the device cannot evaluate them: ``derived_layers``
    of a call whose subgoal layers have derived literals."""
    need = reg.info["needs_derived"]
    goal_mode = 0 if goals is None else (1 if len(goals) == 2 else 2)
    if need and graphs and need[goal_mode + (3 if derived_layers else 0)]:
        raise _error(_NEEDS_DERIVED + (" (pass derived=)" if previous is None else
                                       " (pass derived= and previous_derived=)"))


def _previous(reg: _Registration, previous: Any, derived: Any, rows: Any) -> tuple[Any, Any]:
    """The operands of the previous states, rows like ``rows``, and of their derived words ([0]: not given)."""
    none = jnp.zeros((0,), jnp.uint32)
    if previous is None:
        return none, none
    words = _halves(previous, "previous", True)
    if words.shape != rows.shape:
        raise _error(f"'previous' must have the shape of 'states': {list(words.shape)} halves, the states "
                     f"{list(rows.shape)}")
    if derived is None:
        return words, none
    derived = _halves(derived, "previous_derived", True)
    if derived.shape[0] != rows.shape[0]:
        raise _error(f"'previous_derived' has {derived.shape[0]} rows, the states {rows.shape[0]}")
    if derived.shape[1] // 2 < reg.info["derived_words"]:
        raise _error(f"'previous_derived' needs at least {reg.info['derived_words']} words per row")
    return words, derived


@where_its_arrays_are
def encode(
    encoder: Any,
    states: Any = None,
    task_ids: Any = None,
    *,
    derived: Any = None,
    actions: Any = None,
    drop_noops: bool = False,
    witness_pruning: bool = False,
    goals: Any = None,
    subgoals: Any = None,
    history: Any = None,
    capacities: Optional[dict] = None,
    threads: int = 1,
    live: Any = None,
    inputs: Any = None,
    previous: Any = None,
    previous_derived: Any = None,
) -> JaxFlatBatch:
    """``FlatRelationEncoder.encode`` of the rows ``states`` as an XLA FFI call: the CPU encoder on the CPU, the device
    kernels on CUDA, with equal arrays. Usable inside ``jax.jit``, ``lax.scan`` and ``jax.vmap`` (each vmapped batch
    is encoded on its own, with the same capacities). ``encoder`` is a ``FlatRelationEncoder`` (registered on first
    use) or the handle :func:`register` returned, which a function can hold instead of the encoder while the encoder
    lives.

    states: uint32 [N, 2 W] (the u64 words of each row as halves, low first), or uint64 / int64 [N, W] words, or one row;
    for a table with numeric functions W counts its numeric words, which end each row.
    task_ids: int32 [N], the instance of each row (None: instance 0; rows of a table of several instances need them).
    derived: the derived words of the rows, [N, 2 D] halves or [N, D] words, D at least the table's derived words;
    required where the graph of a row reads derived atoms whose axioms the device cannot evaluate (otherwise the target
    evaluates them). goals: ``(goal_pos, goal_neg)`` or ``(goal_pos, goal_neg,
    goal_derived_pos, goal_derived_neg)``, each with N rows or one row for all (halves or words), replacing the
    instances' goals as in ``FlatRelationEncoder.encode``; a ``GoalMasks`` (a pytree) also gives the constant literals
    of its rows (``constants``), and a ``LayerMasks`` those of its layers.

    subgoals: ``(pos, neg)`` or ``(pos, neg, derived_pos, derived_neg)``, the subgoal layers of the rows as masks
    [N, L, 2 W] (halves; or [N, L, W] words; one row [1, L, ...] for all), at most as many layers as the encoder's
    ``max_goal_level``. history: ``(pos, neg, dt)``, ``(pos, neg, dt, count)``, ``(pos, neg, dt, count,
    derived_pos, derived_neg)`` or, for ``history_actions=True``, ``(pos, neg, dt, count, derived_pos, derived_neg,
    action_schema, action_binding)``, the history steps of the rows, oldest first: masks [N, H, 2 W], ``dt`` int32
    [N, H], ``count`` int32 [N], the valid steps of each row (None: all H), and the action of each step, its schema
    int32 [N, H] (-1: none) and binding int32 [N, H, B] (the masks may be None for steps of actions alone); wider
    integers are accepted where int32 holds their values: a concrete value outside int32 raises ``ValueError``, a
    traced one makes its row invalid (its ``invalid_input`` flag). Both as in ``FlatRelationEncoder.encode``; the
    schema needs subgoal levels or history.

    actions: True encodes the actions of the rows, for a schema with action relations: the call expands them
    (``mymyr.rl.jax.expand_flat`` over the encoder's table, with the ``drop_noops`` and ``witness_pruning`` of the
    environment that takes the actions) and the batch keeps the labels of the expansion as ``batch.action_rows`` (an
    :class:`ActionRows`). With capacities the expansion is bounded too: the kept rows by the rows that the most actions
    of the batch can stand for (``entities`` action entities, or for actions without nodes as many as ``args`` has
    arguments for), the successors before ``drop_noops`` drops any by the optional key ``successors``
    (default: the same rows); a batch whose expansion exceeds them overflows (its capacity flag, all arrays zero). On a
    CUDA device it waits for nothing unless ``mymyr.rl.jax.expand_unsupported`` gives a reason for the encoder's table.
    Otherwise ``actions`` are the rows of an expansion in canonical order: ``offsets`` [N + 1], ``schema`` [M],
    ``binding`` [M, L] and, where they have them, ``parent``, ``index`` and ``status`` (a ``FlatExpansion``, an
    :class:`ActionRows`, an ``rl.Expansion``), or ``(schema, binding, offsets)``. Rows whose status is not 0 are not
    encoded: the batch is all zero, with the capacity flag for an expansion that overflowed and the input flag for one
    with an invalid row. False is None.

    capacities: ``dict(graphs=, entities=, args=, targets=, history=, numeric=, static_instances=, static_args=)``
    (``targets`` only for a schema with targets, ``history`` only with history steps, ``numeric`` only for a schema
    that stores ``numeric_values``, ``static_instances`` and ``static_args`` only with shared statics; ``graphs`` at
    least N), required under ``jax.jit``: the arrays have static
    shapes, the true sizes are in ``batch.device_sizes`` and a batch that does not fit is all zero with its flag set.
    Without capacities (eager calls only) the call waits once for the batch's sizes, raises ``ValueError`` for an
    invalid row and ``OverflowError`` when the index type is too narrow, and returns exact arrays.

    threads: the CPU target's worker threads (0: one per hardware thread); the result does not depend on it.
    ``index_dtype='int64'`` needs ``jax_enable_x64``.

    live: an integer scalar array (traced or not), the live rows, clamped to [0, N] as every call's live count is (a
    negative count encodes no rows): only that prefix is encoded, as a batch of that many graphs whose per-graph and
    per-cell arrays keep the entries of N graphs and are zero past them (``batch.device_graphs`` holds the count;
    ``as_dict`` and ``num_graphs`` read it). It needs capacities; subgoal layers and history steps use the same live
    prefix.

    inputs: the inputs of the schema's relation definitions, ``{input handle or name: value}`` as
    ``FlatRelationEncoder.encode`` takes them (state words [N, W] words or [N, 2 W] halves, rows ``(count,
    *columns)``, a dict with an optional ``head`` and ``first`` or a ``RowRing``; int32 counts, integers, objects and
    references), arrays or tracers; a call without rows (N = 0) may leave them out. Rows have a count here, not offsets.
    A tree given as ``{"tree": {"nodes": ..., "edges": ...}}`` supplies the states of the call: leave them out. The
    input of a horizon or transition encoder is the ``tree`` of its definition (``encoding.pad_rows`` of a HorizonView,
    :func:`successor_tree`). Outside of traced functions it also takes the arguments of its own ``encode``: the
    HorizonView as ``states``, or the rows of the transitions with or without their expansion. The batch has the graphs
    of the encoder, as the batch of that definition. Such a
    schema's capacities name each collection's capacity (``collections``: by name or handle).

    previous: the state before each row, in the form of ``states``, for a schema that splits the goals by a previous
    state (``encoder.reads_previous``: 'goal_added_satisfied' and the other added and kept parts), at the first state of
    an episode the state itself. previous_derived: their derived words, in the form of ``derived``; the target evaluates
    them, as well as those of the rows, unless both are given."""
    states, task_ids, inputs, actions = _of_trees(encoder, states, task_ids, inputs, actions, derived)
    actions = None if actions is False else actions
    if (drop_noops or witness_pruning) and actions is not True:
        raise _error(f"{'drop_noops' if drop_noops else 'witness_pruning'} needs actions=True")
    expansion = {"drop_noops": bool(drop_noops), "witness_pruning": bool(witness_pruning)}
    _ffi.register()
    handle, reg = _registration(encoder)
    info = reg.info
    _check(reg)
    _device._need_previous(reg.template, previous is not None, previous_derived is not None)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 0:
        raise _error(f"threads must be an int of at least 0, got {threads!r}")
    if reg.layout.custom:
        return _encode_call(handle, reg, states, task_ids, derived, goals, subgoals, history, inputs, capacities,
                            threads, live, actions, expansion, previous, previous_derived)
    if inputs:
        raise _error("inputs are given, but the encoder's schema binds no relation definition with inputs")
    if states is None:
        raise TypeError("mymyr: encoding: the call needs the states of its rows")
    rows = _rows(states, reg)
    graphs = int(rows.shape[0])
    ids = _task_ids(task_ids, graphs, info["instances"])
    goal_pos, goal_neg, goal_derived_pos, goal_derived_neg = _goals(goals, graphs)
    if goals is not None and not reg.layout.goal_complete:
        raise _error("goals are given, but the schema has no goal relations")
    layers = _subgoals(subgoals, graphs, reg)
    steps = _history(history, graphs, reg)
    if derived is None or (previous is not None and previous_derived is None):
        _check_evaluated(reg, graphs, goals, layers[2].ndim == 3 and layers[0].shape[1] != 0, previous)
    if derived is None:
        derived_words = jnp.zeros((0,), jnp.uint32)
    else:
        derived_words = _halves(derived, "derived", True)
        if derived_words.shape[0] != graphs:
            raise _error(f"'derived' has {derived_words.shape[0]} rows, the states {graphs}")
        if derived_words.shape[1] // 2 < info["derived_words"]:
            raise _error(f"'derived' needs at least {info['derived_words']} words per row")
    if live is None:
        count, live_words = None, jnp.zeros((0,), jnp.uint32)
    else:
        if capacities is None:
            raise _error("live rows need capacities (the arrays keep the entries of every row)")
        count = live_count(live, graphs)
        live_words = jnp.stack([count.astype(jnp.uint32), jnp.uint32(0)])
    caps = successors = kept = None
    if capacities is not None:
        capacities, successors = _split(capacities, actions)
        caps = _device._capacities(capacities, reg.layout)
        if caps[0] < graphs:
            raise _error(f"the batch has {graphs} graphs, more than the capacity {caps[0]}")
    none = jnp.zeros((0,), jnp.int32)
    action_operands = (none,) * 6
    if actions is not None:
        own = reg.encoder()
        if own is None:
            raise _error(f"the encoder of handle {handle} was collected")
        bound = None if caps is None else actions_bound(own, dict(zip(("graphs", "entities", "args"), caps)))
        given, kept = _action_operands(own, reg, actions, rows, ids, count, bound, successors, expansion)
        action_operands = tuple(none if a is None else a for a in (given.offsets, given.schema, given.binding,
                                                                   given.parent, given.index, given.status))
    operands = (rows, ids, derived_words, goal_pos, goal_neg, goal_derived_pos, goal_derived_neg, *layers, *steps[:6],
                live_words, _constants(goals, "goals.constants", graphs, info["constant_width"]),
                _constants(subgoals, "subgoals.constants", graphs, info["constant_width"]), *steps[6:],
                *action_operands, *_previous(reg, previous, previous_derived, rows))
    static = (
        tuple(n for n in _ARRAYS if reg.layout.present(n)),
        reg.layout.relations,
        1 if reg.options["layout"] == "relation" else 0,
        1 if reg.options["index_dtype"] == "int64" else 0,
        _signed(reg.fingerprint),
        bool(not reg.layout.entity_arrays),
        reg.layout,
        _signed(reg.table_fingerprint),
    )
    if caps is not None:
        arrays, sizes = _call(handle, reg, operands, graphs, *caps[1:], threads)
        return JaxFlatBatch(arrays, sizes, static, count, entity_capacity=caps[1], action_rows=kept)
    if _traced(*operands):
        raise _need_capacities(reg)
    arrays, sizes = _eager(handle, reg, operands, graphs, threads, actions is not None)
    cut = {"entity_role": "entities", "entity_ref": "entities", "relation_args": "args", "target_entity": "targets",
           "target_group": "targets", "history_entity": "history", "history_dt": "history",
           "numeric_values": "numeric"}  # fmt: skip
    extents = {name: sizes[key] for name, key in cut.items() if name in arrays}
    if reg.layout.simple:
        extents.update(node_label=sizes["entities"] + sizes["tuples"], edge_label=2 * sizes["args"])
        arrays["edge_index"] = arrays["edge_index"][:, : 2 * sizes["args"]]
    if reg.layout.shared:
        cells = sizes["static_instances"] * reg.layout.static_relations + 1
        extents.update(static_task_ids=sizes["static_instances"], static_offsets=cells, static_arg_offsets=cells,
                       static_args=sizes["static_args"])
    arrays = {name: a[: extents[name]] if name in extents else a for name, a in arrays.items()}
    return JaxFlatBatch(arrays, None, static, entity_capacity=sizes["entities"], action_rows=kept)


def _eager(handle: int, reg: _Registration, operands: tuple, graphs: int, threads: int,
           actions: bool) -> tuple[dict[str, Any], dict]:
    """The arrays and sizes of an eager call without capacities. The call runs at the capacities held for this encoder
    and number of rows (the first call counts the batch at zero capacities to find them), reads its sizes and, if the
    batch did not fit, runs once more at capacities that hold it; the held capacities only grow, so that batches of
    similar sizes reuse one compiled call."""
    history, numeric, shared = reg.layout.history, reg.layout.numeric, reg.layout.shared
    keys = ("entities", "args", "targets", "history", "numeric", "static_instances", "static_args")
    none = (0,) * len(keys)

    def grown(held: tuple, sizes: dict) -> tuple:
        return tuple(max(h, _rounded(sizes.get(key, 0))) for h, key in zip(held, keys))

    def read(words: Any) -> dict:
        sizes = _host_sizes(_read(words, "encode without capacities", "the batch's sizes"), history, None, numeric,
                            shared)
        _check_sizes(sizes, actions)
        return sizes

    with _lock:
        held = reg.held.get(graphs)
    if held is None:
        _, counted = _call(handle, reg, operands, graphs, *none, threads)
        held = grown(none, read(counted))
    while True:
        arrays, words = _call(handle, reg, operands, graphs, *held, threads)
        sizes = read(words)
        if not sizes["capacity_overflow"]:
            break
        held = grown(held, sizes)
    with _lock:
        old = reg.held.get(graphs, none)
        reg.held[graphs] = tuple(max(a, b) for a, b in zip(old, held))
    return arrays, sizes


def _check_sizes(sizes: dict, actions: bool) -> None:
    """Raises for a batch with an invalid row, one whose expansion rows (``actions``: it has some) are not complete, or
    one that its index type cannot hold."""
    if sizes["invalid_input"]:
        rows = ", or offsets that give a state no slice of the expansion rows" if actions else ""
        raise _error("a row is invalid: a task id outside the table, a state row, goal mask, subgoal layer or history "
                     "step narrower than its instance, a history count outside [0, steps], a bit that its instance "
                     "has no atom for, a constant literal that it cannot encode, or a derived literal over a helper "
                     f"predicate that include_derived='domain' leaves out{rows}")
    if actions and sizes["capacity_overflow"] and not sizes["entities"] and not sizes["tuples"]:
        # a batch that does not fit has sizes
        raise _error("the expansion rows are not complete: the expansion overflowed its capacity (its status bit 0)")
    if sizes["index_overflow"]:
        history = f", history {sizes['history']}" if "history" in sizes else ""
        raise OverflowError(
            f"mymyr: encoding: the batch needs more indices than its index type holds (entities {sizes['entities']}, "
            f"tuples {sizes['tuples']}, args {sizes['args']}, targets {sizes['targets']}{history}): use "
            "index_dtype='int64'"
        )
