"""Encoding rows in CUDA memory: ``FlatRelationEncoder.encode`` on device rows and the torch op behind it.

Rows (and the per-row task ids, derived words and goal masks) that are CUDA tensors, or any DLPack or
``__cuda_array_interface__`` array on a CUDA device, are encoded by the device kernels into torch tensors on the same
device. The arrays are allocated on torch's current stream and the kernels run on it, in stream order, like torch's own
operations: nothing needs a synchronization before or after the call. ``DeviceFlatBatch`` is the result; it has the
arrays, names and accessors of the host ``FlatBatch``.

Synchronization: an encoding without ``capacities`` must size its arrays by the batch, so it counts the batch, copies the
sizes to the host and waits for them once, then allocates and fills the arrays. An encoding with ``capacities`` allocates
every array at its capacity, writes the true sizes into a device tensor (``DeviceFlatBatch.device_sizes``) and never
waits: it is what ``torch.compile`` and CUDA graphs run.

Capacity calls allocate scratch through torch's caching allocator on the current stream. During capture the graph's
private pool owns it through the last replay. Warm the encoder on the capture stream to upload and acquire its context;
no scratch reservation is needed. Exact calls reuse a workspace per stream; ``reserve_device`` can size it in advance
and ``release_device`` frees it.

The subgoal layers and history steps of the rows (``subgoals=``, ``history=``) are CUDA tensors of the same forms as on
the host: masks [N, L, W] (or [1, L, W] for layers that every row shares) of 64-bit words, ``dt`` int32 [N, H], the
valid step ``count`` int32 [N] and the steps' actions (int32 [N, H] and [N, H, B]). A device stream
(``DeviceFlatStream``) holds the subgoal layers, history steps and expansion rows of its rows; device collation
concatenates the history arrays of its batches as it does every other array. What the device does not encode: the
Simple graph with numeric relations or of a horizon. Shared statics (``statics='shared'``) keep one static block per
instance of the batch, as on the host. The device evaluates axioms into scratch when a graph needs derived atoms and
``derived=`` is absent; supplied derived words take precedence. The previous states of the rows (``previous=``), which
an encoder with added or kept parts of the goals needs, are state words like the rows, and ``previous_derived=`` their
derived words.

A schema bound to a relation definition (``spec=``) takes its inputs (``inputs=``) as CUDA arrays of the host forms:
state words [N, W], rows ``(count, *columns)``, a dict of them with an optional ring ``head`` or a ``RowRing`` of CUDA
arrays (columns of integers, literals and actions, or one column of objects). A capacity call names each collection's
capacity (``capacities['collections']``); the size words then hold one count per collection after the overflow flags,
before the numeric count. ``DeviceFlatBatch.relation`` and ``nodes`` view the device arrays without a copy.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Mapping
from typing import Any, NamedTuple, Optional

import numpy as np

from mymyr._core._encoding import FlatBatch, definition_index
from mymyr._tables import device_tables
from mymyr._waits import as_tensor, first_upload, host_wait, to_device
from mymyr.rl._ops import require_memory

__all__ = ["DeviceFlatBatch"]

# The arrays of the Simple graph; a Simple-only batch stores them in place of the relation arrays.
_SIMPLE_ARRAYS = ("node_offsets", "node_label", "edge_offsets", "edge_index", "edge_label")
# The shared static blocks of the instances of a batch (statics='shared').
_STATIC_ARRAYS = ("static_task_ids", "static_offsets", "static_arg_offsets", "static_args", "static_relations")
# The arrays of a batch in the order that the native side takes them, then the sizes.
_ARRAYS = (
    "task_ids",
    "num_objects",
    "entity_offsets",
    "entity_role",
    "entity_ref",
    "relation_counts",
    "relation_offsets",
    "relation_arg_offsets",
    "relation_args",
    "goal_complete",
    "target_offsets",
    "target_entity",
    "target_group",
    "history_offsets",
    "history_entity",
    "history_dt",
    *_SIMPLE_ARRAYS,
    "numeric_values",
    *_STATIC_ARRAYS,
)
_OUTPUTS = (*_ARRAYS, "static_sizes", "sizes")
# The private relation storage of a Simple-only fill that follows the outputs in the native pointer list.
_RELATION_SCRATCH = ("_relation_offsets", "_relation_arg_offsets", "_relation_args")
# The native output fields: the outputs, the private relation storage and the edge_index row stride.
_POINTER_FIELDS = len(_OUTPUTS) + len(_RELATION_SCRATCH) + 1
# The row record (_Rows.fields) the native side decodes by position: the graph count; the states (pointer, row stride,
# words), task ids and derived words (pointer, row stride); the goal masks (8), subgoal layers (9) and history steps
# (11, with dt and count); the expansion rows (offsets, schema, binding, parent, capacity, label width, status,
# canonical index); the
# horizon view (node offsets, edge offsets, src, dst, schema, binding, nodes, edges, label width, scratch, scratch
# words, status); the constant literals of the goals and of the subgoal layers (rows, row stride, capacity, width); the
# actions of the history steps (schema, binding, binding width); the previous states and their derived words (pointer,
# row stride).
_ROW_STATES = 1
_ROW_DERIVED = 5
_ROW_ACTIONS = 35
_ROW_HORIZON = 43
_ROW_HORIZON_NODES = _ROW_HORIZON + 6
_ROW_CONSTANTS = 55
_ROW_HISTORY_ACTIONS = 63
_ROW_PREVIOUS = 66
_ROW_AFTER = 70
_ROW_FIELDS = 75
_SIZE_FIELDS = ("entities", "tuples", "args", "targets", "history", "overflow")
# The rows of an input without columns, whose count only int32 bounds.
_FIELDLESS_ITEMS = 0x7FFFFFFF
_OVERFLOW_CAPACITY, _OVERFLOW_INDEX, _OVERFLOW_INPUT = 1, 2, 4
_INVALID = "a row is invalid"


def _error(message: str) -> ValueError:
    return ValueError(f"mymyr: encoding: {message}")


def _torch() -> Any:
    try:
        import torch
    except ImportError:
        raise _error("encoding on the device needs torch (the arrays are torch tensors)") from None
    return torch


def _native() -> Any:
    try:
        from mymyr._core._encoding import DeviceEncoder
    except ImportError:
        raise _error("this mymyr was built without the CUDA backend: encode host arrays") from None
    return DeviceEncoder


# ------------------------------------------------------------------------------------------------ the schema's arrays


class _Layout:
    """Which arrays a batch of a schema stores, and their dtypes, with the schema itself: one object for all encoders of
    equal schemas (:func:`layout_of`), so that what a trace of torch.compile reads of a batch is the same object for
    every batch of the schema."""

    __slots__ = ("__weakref__", "schema", "fingerprint", "options", "target_roles", "_node_items",
                 "counts", "entity_arrays", "goal_complete", "history", "index", "relations", "targets",
                 "numeric", "numeric_dtype", "numeric_relations", "emits_relations", "simple", "shared",
                 "static_relations", "argumentless_relations", "custom", "inputs", "collections", "reads_after",
                 "linked_inputs",
                 "object_arities")

    def __init__(self, encoder: Any):
        self.schema = encoder.schema
        self.fingerprint = encoder.schema_fingerprint
        self.options = options = encoder.options
        self.target_roles = target_roles(encoder)
        # the entity roles of the definition's nodes of goal literals, and of its nodes of actions
        self._node_items = tuple(map(tuple, encoder._node_items))
        numeric_relations = encoder.relation_lanes.count("numeric")
        # the refusals of the device encoder (DeviceEncoder::check_schema), also where the build has no CUDA backend
        if numeric_relations and "simple" in options["outputs"]:
            raise _error("the device does not encode Simple with numeric relations")
        if options["horizon_mode"] is not None and "simple" in options["outputs"]:
            raise _error("the device does not encode Simple horizons")
        self.numeric_relations = numeric_relations
        self.numeric = self.numeric_relations != 0
        self.numeric_dtype = options["numeric_dtype"]
        self.shared = options["statics"] == "shared"
        self.static_relations = sum(lane == "static" for lane in encoder.relation_lanes)
        self.index = options["index_dtype"]
        self.relations = encoder.num_relations
        # a cell of a relation without argument slots holds at most one tuple: they bound the Simple nodes
        self.argumentless_relations = list(encoder.relation_arities).count(0)
        self.entity_arrays = not encoder.implicit_entities
        self.emits_relations = "relations" in options["outputs"]
        self.simple = "simple" in options["outputs"]
        self.counts = self.emits_relations and bool(options["emit_counts"])
        self.targets = encoder.has_targets
        self.history = bool(options["history"])
        self.goal_complete = encoder.reads_goals
        self.custom = bool(encoder.custom)
        self.inputs, self.collections = _definition(encoder) if self.custom else ((), ())
        operands = {op["name"] for op in encoder.signature["operands"]} if self.custom else set()
        # the definition reads the states that the expansion rows lead to
        self.reads_after = "action_succ" in operands
        # per input of rows, whether references to them hold the serial numbers `first` of a call
        self.linked_inputs = tuple(f"{name}.first" in operands and all(field != "first" for field, _ in fields)
                                   for name, _, _, fields in self.inputs)
        # per input the arity of each column of objects
        self.object_arities = tuple({name: arity for name, kind, arity in given["columns"] if kind == "objects"}
                                    for given in encoder.signature["inputs"]) if self.inputs else ()

    def collection_arrays(self) -> list[str]:
        """The arrays of the definition's collections, in their order: offsets, entity and fields of each."""
        return [array for c in self.collections for array in c.arrays]

    def present(self, name: str) -> bool:
        if name in ("entity_role", "entity_ref"):
            return self.entity_arrays
        if name == "numeric_values":
            return self.numeric
        if name == "relation_counts":
            return self.counts
        if name.startswith("relation_"):
            return self.emits_relations
        if name in _SIMPLE_ARRAYS:
            return self.simple
        if name == "goal_complete":
            return self.goal_complete
        if name.startswith("static_"):
            return self.shared
        if name.startswith("target_"):
            return self.targets
        if name.startswith("history_"):
            return self.history
        return True

    def live(self, graphs: int, sizes: Mapping[str, Any]) -> dict[str, int]:
        """The entries of the arrays of a batch with ``graphs`` graphs and those ``sizes`` (the dict of a batch encoded
        with capacities) that it uses: the rows of ``relation_counts``, the columns of ``edge_index``."""
        g, cells = graphs, graphs * self.relations
        entities, args, targets, history = (sizes.get(name, 0) for name in ("entities", "args", "targets", "history"))
        extents = {"task_ids": g, "num_objects": g, "entity_offsets": g + 1, "goal_complete": g, "relation_counts": g,
                   "target_offsets": g + 1, "relation_offsets": cells + 1, "relation_arg_offsets": cells + 1,
                   "entity_role": entities, "entity_ref": entities, "relation_args": args, "target_entity": targets,
                   "target_group": targets, "history_offsets": g + 1, "history_entity": history, "history_dt": history,
                   "numeric_values": sizes.get("numeric", 0), "node_offsets": g + 1,
                   "node_label": entities + sizes["tuples"], "edge_offsets": g + 1, "edge_label": 2 * args,
                   "edge_index": 2 * args}
        if self.shared:
            blocks = sizes["static_instances"] * self.static_relations + 1
            extents.update(static_task_ids=sizes["static_instances"], static_offsets=blocks, static_arg_offsets=blocks,
                           static_args=sizes["static_args"], static_relations=self.static_relations)
        for c in self.collections:
            extents[c.offsets] = g + 1
            extents.update((array, sizes["collections"][c.name]) for array in c.arrays[1:])
        return extents

    def specs(
        self, torch: Any, graphs: int, entities: int, args: int, targets: int, history: int = 0, *,
        tuples: Optional[int] = None, numeric: int = 0, static_instances: int = 0, static_args: int = 0,
        collections: tuple = (),
    ) -> dict[str, tuple[tuple[int, ...], Any]]:
        """The shape and dtype of every output, absent arrays included (as empty arrays)."""
        index = torch.int32 if self.index == "int32" else torch.int64
        g, r = graphs, self.relations
        shapes = {
            "task_ids": ((g,), torch.int32),
            "num_objects": ((g,), index),
            "entity_offsets": ((g + 1,), index),
            "entity_role": ((entities,), torch.uint8),
            "entity_ref": ((entities,), index),
            "relation_counts": ((g, r), index),
            "relation_offsets": ((g * r + 1,), index),
            "relation_arg_offsets": ((g * r + 1,), index),
            "relation_args": ((args,), index),
            "goal_complete": ((g,), torch.uint8),
            "target_offsets": ((g + 1,), index),
            "target_entity": ((targets,), index),
            "target_group": ((targets,), torch.uint8),
            "history_offsets": ((g + 1,), index),
            "history_entity": ((history,), index),
            "history_dt": ((history,), torch.int32),
            "node_offsets": ((g + 1,), index),
            "node_label": ((entities + (args + g * self.argumentless_relations if tuples is None else tuples),),
                           torch.int32),
            "edge_offsets": ((g + 1,), index),
            "edge_index": ((2, 2 * args), index),
            "edge_label": ((2 * args,), torch.int32),
            "numeric_values": ((numeric,), torch.float64 if self.numeric_dtype == "float64" else torch.float32),
            "static_task_ids": ((static_instances,), torch.int32),
            "static_offsets": ((static_instances * self.static_relations + 1,), index),
            "static_arg_offsets": ((static_instances * self.static_relations + 1,), index),
            "static_args": ((static_args,), index),
            "static_relations": ((self.static_relations,), index),
            "static_sizes": ((3,), torch.int64),
        }
        specs = {name: (shape if self.present(name) else (0,), dtype) for name, (shape, dtype) in shapes.items()}
        for c, capacity in zip(self.collections, collections, strict=True):
            specs[c.offsets] = ((g + 1,), index)
            for array in c.arrays[1:]:
                specs[array] = ((capacity,), index if array == c.entity else torch.int32)
        specs["sizes"] = ((len(_SIZE_FIELDS) + len(self.collections) + int(self.numeric),), torch.int64)
        return specs


class Collection(NamedTuple):
    """A collection of a schema's definition: its name, its exported fields and the names of its arrays (its offsets,
    its entity ids, then one per field, in field order), as the schema's signature lists them."""

    name: str
    fields: tuple[str, ...]
    arrays: tuple[str, ...]

    @property
    def offsets(self) -> str:
        return self.arrays[0]

    @property
    def entity(self) -> str:
        return self.arrays[1]

    @property
    def values(self) -> dict[str, str]:
        """The array of each exported field, by field name."""
        return dict(zip(self.fields, self.arrays[2:], strict=True))


def _definition(encoder: Any) -> tuple[tuple, tuple[Collection, ...]]:
    """The inputs and collections of the definition of an encoder's schema, in definition order, from its logical
    signature. An input is its name, its kind (``"state_words"``, ``"objects"``: rows whose one column is the objects
    ``objects``, ``"rows"``), the arity of that column, and per column its name and type (``int32``,
    ``signed_atom_masks``, ``tagged_binding``, ``objects``, ``ref`` or ``states``). A collection's arrays are the
    results at its positions, never found by their names."""
    signature = encoder.signature
    inputs = []
    for given in signature["inputs"]:
        columns = given["columns"]
        objects = len(columns) == 1 and columns[0][:2] == ("objects", "objects")
        inputs.append((given["name"], "objects" if objects else given["kind"], columns[0][2] if objects else 0,
                       () if objects else tuple((name, kind) for name, kind, _ in columns)))
    names = [array["name"] for array in signature["results"]]
    collections = tuple(
        Collection(c["name"], tuple(c["fields"]),
                   tuple(names[c["first_result"]:c["first_result"] + 2 + len(c["fields"])]))
        for c in signature["collections"])
    return tuple(inputs), collections


_layouts: "weakref.WeakKeyDictionary[Any, _Layout]" = weakref.WeakKeyDictionary()
_devices: "weakref.WeakKeyDictionary[Any, dict[int, Any]]" = weakref.WeakKeyDictionary()
_lock = threading.Lock()


# the layouts by the value of their schemas, while an encoder or a batch has them
_interned: "weakref.WeakValueDictionary[tuple, _Layout]" = weakref.WeakValueDictionary()


def _schema_key(encoder: Any) -> tuple:
    """What two encoders with equal schemas agree in: the fingerprint has the relations or the definition, but neither
    the options that decide how a batch stores them nor what is known of the constants."""
    constants = encoder.constants
    return (encoder.schema_fingerprint, repr(sorted(encoder.options.items())),
            None if constants is None else tuple(constants), encoder.constants_fault)


def layout_of(encoder: Any) -> _Layout:
    """The layout of the encoder's schema."""
    with _lock:
        layout = _layouts.get(encoder)
        if layout is None:
            key = _schema_key(encoder)
            layout = _interned.get(key)
            if layout is None:
                layout = _interned[key] = _Layout(encoder)
            _layouts[encoder] = layout
        return layout


def target_roles(schema: Any) -> tuple[int, ...]:
    """The entity roles of the targets of a schema (or encoder) that stand for tuples, ascending."""
    return tuple(schema._target_entity_roles)


def _device_encoder(encoder: Any, index: int) -> Any:
    """The encoder's native device side on CUDA device ``index``, made (and its context uploaded) on first use."""
    with _lock:
        per_device = _devices.get(encoder)
        if per_device is None:
            per_device = _devices[encoder] = {}
        device = per_device.get(index)
        if device is None:
            device = per_device[index] = _native()(encoder, index)
        return device


# ------------------------------------------------------------------------------------------------ the arguments


def _cuda_tensor(torch: Any, x: Any, name: str, keep: list) -> Any:
    """``x`` as a torch tensor on a CUDA device: a tensor as it is, another DLPack or CUDA-array-interface producer
    wrapped without a copy (and kept alive until the kernels that read it are done)."""
    if isinstance(x, torch.Tensor):
        require_memory(x, name)
        t = x
    elif hasattr(x, "__dlpack__"):
        t = torch.from_dlpack(x)
        keep.append(t)
    elif hasattr(x, "__cuda_array_interface__"):
        stream = x.__cuda_array_interface__.get("stream")
        if stream == 0:
            raise _error(f"'{name}' has CUDA array interface stream 0: use 1 for the legacy default stream or "
                         "2 for the per-thread default stream")
        t = torch.as_tensor(x)
        keep.append(t)
        if stream is not None and t.device.type == "cuda":
            if stream == 1:
                wait = torch.cuda.default_stream(t.device)
            else:
                wait = torch.cuda.ExternalStream(stream, t.device)
            event = torch.cuda.Event()
            event.record(wait)
            torch.cuda.current_stream(t.device).wait_event(event)
    else:
        raise _error(f"'{name}' must be a CUDA tensor or an array that speaks DLPack or __cuda_array_interface__, not "
                     f"{type(x).__name__}")
    if t.device.type != "cuda":
        raise _error(f"'{name}' is on {t.device}: the rows of one call are all CUDA arrays on one device or all host "
                     f"arrays")
    return t


class _ConstantMasks(tuple):
    """CUDA masks (a tuple of tensors) with the constant literals of their rows (``constants``)."""

    constants: Any = None


def _with_constants(masks: Optional[tuple], given: Any) -> Optional[tuple]:
    """``masks`` (a tuple, or None) with the constant literals of ``given`` (a GoalMasks or LayerMasks) if it has
    any."""
    constants = getattr(given, "constants", None)
    if masks is None or constants is None:
        return masks
    out = _ConstantMasks(masks)
    out.constants = constants
    return out


def _constant_tensor(torch: Any, constants: Any, name: str, device: Any) -> Any:
    """Constant literals as a tensor on ``device``, the rows' device: a CUDA array in place, a host array copied (which
    waits for the device and cannot be captured)."""
    require_memory(constants, name)
    if isinstance(constants, torch.Tensor):
        c = constants
    elif hasattr(constants, "__cuda_array_interface__") or (
            hasattr(constants, "__dlpack_device__") and constants.__dlpack_device__()[0] == 2):
        c = torch.from_dlpack(constants)
    else:
        c = as_tensor(np.asarray(constants))
    if c.device == device:
        return c
    if c.device.type != "cpu":
        raise _error(f"'{name}' is on {c.device}, the states on {device}")
    if torch.cuda.is_current_stream_capturing():
        raise _error(f"'{name}' is a host array: give CUDA constant literals under capture")
    return to_device("encode", f"'{name}'", c, device)


def _ints(torch: Any, x: Any, name: str, shape: tuple, keep: list) -> Any:
    """``x`` as a contiguous int32 CUDA tensor of ``shape`` (None: any extent)."""
    t = _cuda_tensor(torch, x, name, keep)
    if t.dtype != torch.int32:
        raise _error(f"'{name}' must be int32, not {t.dtype}")
    if t.ndim != len(shape) or any(want is not None and have != want for have, want in zip(t.shape, shape)):
        want = ", ".join("*" if n is None else str(n) for n in shape)
        raise _error(f"'{name}' must have the shape [{want}], not {list(t.shape)}")
    if not t.is_contiguous():
        t = t.contiguous()
        keep.append(t)
    return t


_MASK_PARTS = ("pos", "neg", "derived_pos", "derived_neg")
_BINDING_PARTS = ("schema", "binding")


def _field_parts(value: Any, name: str, field: str, keys: tuple, required: int) -> list:
    """The parts of a column of signed masks or a tagged binding: a dict of them, or a tuple in the order of ``keys``
    with at least ``required`` of them."""
    out = [None] * len(keys)
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in keys:
                raise _error(f"the column '{field}' of the input '{name}' has no part {key!r}")
            out[keys.index(key)] = item
    elif isinstance(value, (tuple, list)) and required <= len(value) <= len(keys):
        out[:len(value)] = value
    for key, item in zip(keys[:required], out):
        if item is None:
            raise _error(f"the column '{field}' of the input '{name}' is missing its '{key}' array")
    return out


def _item_words(torch: Any, x: Any, name: str, graphs: Optional[int], items: Optional[int], keep: list) -> Any:
    """The words of the rows of an input as contiguous 64-bit words [N, H, W] (``graphs`` None: [H, W], the rows of all
    graphs)."""
    t = _cuda_tensor(torch, x, name, keep)
    if t.dtype == torch.uint64:
        t = t.view(torch.int64)
    if t.dtype != torch.int64:
        raise _error(f"'{name}' must hold 64-bit words, not {t.dtype}")
    lead = (items,) if graphs is None else (graphs, items)
    if t.ndim != len(lead) + 1 or any(want is not None and have != want for have, want in zip(t.shape, lead)):
        want = ", ".join("*" if n is None else str(n) for n in lead)
        raise _error(f"'{name}' must have the shape [{want}, W], not {list(t.shape)}")
    if not t.is_contiguous():
        t = t.contiguous()
        keep.append(t)
    return t


def _rows_value(name: str, kind: str, fields: tuple, value: Any) -> tuple:
    """The parts of the value of an input of rows: its count, ring head, offsets (rows without padding), serial
    numbers and columns by name (``<column>.<part>`` for the arrays of a column given one by one)."""
    if kind == "objects":
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return value[0], None, None, None, {"objects": value[1]}
        if not isinstance(value, Mapping) or not set(value) <= {"count", "objects", "offsets", "first"}:
            raise _error(f"the input '{name}' is rows of objects, on a device (count, objects) or {{'count': "
                         "count, 'objects': objects} with an optional 'first', count int32 [N] and objects int32 "
                         "[N, K, arity], or {'offsets': offsets, 'objects': objects}, offsets int32 [N + 1]")
        return value.get("count"), None, value.get("offsets"), value.get("first"), {"objects": value.get("objects")}
    if isinstance(getattr(value, "fields", None), Mapping) and hasattr(value, "count") and hasattr(value, "head"):
        # a RowRing or a recorder's Trace
        return value.count, value.head, None, getattr(value, "first", None), dict(value.fields)
    if isinstance(value, Mapping):
        controls = ["count", "head", "offsets", "first"]
        for field, _ in fields:  # an older definition can have a column of that name
            if field in controls:
                controls.remove(field)
        named = {key: item for key, item in value.items() if key not in controls}
        return (*(value.get(key) if key in controls else None for key in ("count", "head", "offsets", "first")), named)
    if isinstance(value, (tuple, list)) and len(value) == 1 + len(fields):
        return value[0], None, None, None, dict(zip((field for field, _ in fields), value[1:], strict=True))
    raise _error(f"the input '{name}' is rows, on a device (count, *columns) with its columns in name order, "
                 "{'count': count, '<column>': values, ...} with an optional 'head' and 'first', {'offsets': offsets, "
                 "'<column>': values, ...}, or a mymyr.encoding.RowRing or a mymyr.rl.Trace; count int32 [N], offsets "
                 "int32 [N + 1], a column [N, K, ...], or [offsets[N], ...] with offsets")


def _input_tensors(torch: Any, layout: _Layout, inputs: Any, graphs: int, device: Any, keep: list) -> list:
    """The checked device arrays of a definition's inputs (``inputs``: per input of the definition its value, None when
    not given), per input None (not given) or a tuple: ("state_words", words [N, W]), ("objects", count, objects, first,
    offsets) or ("rows", count, head, parts, first, offsets), ``parts`` per column (in their order) its arrays:
    (values,) of an int32, ref or objects column, (pos, neg, derived_pos, derived_neg) of signed masks (derived None
    when not given), (schema, binding) of a tagged binding and (words, derived) of states (derived None when not given).
    Rows without padding have their ``offsets`` [N + 1] in place of the count and arrays without the graphs' extent."""
    if not layout.inputs:
        return []
    out: list = []
    for (name, kind, _, fields), arities, value in zip(layout.inputs, layout.object_arities,
                                                       inputs or [None] * len(layout.inputs), strict=True):
        if value is None:
            out.append(None)
            continue
        if kind == "state_words":
            w = _words(torch, _cuda_tensor(torch, value, name, keep), name)
            if w.shape[0] != graphs:
                raise _error(f"the input '{name}' has {w.shape[0]} rows, the batch {graphs}")
            if w.numel() and w.stride(0) != w.shape[1]:
                w = w.contiguous()
                keep.append(w)
            entry: tuple = ("state_words", w)
            tensors = [w]
        else:
            count, head, offsets, first, named = _rows_value(name, kind, fields, value)
            if (count is None) == (offsets is None):
                raise _error(f"the input '{name}' is rows with their count [N], or without padding with their offsets "
                             "[N + 1]: give one of them")
            if offsets is not None and head is not None:
                raise _error(f"the input '{name}' has offsets and a ring head: rows without padding have no ring")
            lead = () if count is None else (graphs,)
            controls = [None if x is None else _ints(torch, x, f"{name}.{part}", (n,), keep)
                        for x, part, n in ((count, "count", graphs), (head, "head", graphs), (first, "first", graphs),
                                           (offsets, "offsets", graphs + 1))]
            c, h, f, o = controls
            tensors = [x for x in controls if x is not None]
            columns = [("objects", "objects")] if kind == "objects" else fields
            parts, items = _columns(torch, name, columns, named, arities, lead, keep)
            tensors += [t for part in parts for t in part if t is not None]
            entry = ("objects", c, parts[0][0], f, o) if kind == "objects" else ("rows", c, h, parts, f, o)
        for t in tensors:
            if t.device != device:
                raise _error(f"the input '{name}' is on {t.device}, the rows on {device}")
        keep.extend(tensors)
        out.append(entry)
    return out


def _columns(torch: Any, name: str, fields: Any, named: dict, arities: dict, lead: tuple,
             keep: list) -> tuple[list, Any]:
    """The arrays per column of an input of rows (_input_tensors), whose columns ``fields`` have the values ``named``
    (``arities``: of its columns of objects) and the leading extents ``lead`` before their rows, and the extent of the
    rows (None without columns)."""
    known = {field for field, _ in fields}
    split: dict[str, dict] = {field: {} for field in known}
    for key in [key for key in named if key not in known]:
        field, dot, part = key.partition(".") if isinstance(key, str) else (key, "", "")
        if not dot or field not in known:
            raise _error(f"the input '{name}' has no column {key!r}")
        split[field][part] = named.pop(key)
    graphs = lead[0] if lead else None
    items = None
    parts: list = []
    for field, dtype in fields:
        value, given = named.get(field), split[field]
        what = f"the column '{field}' of the input '{name}'"
        if value is None and not given:
            raise _error(f"{what} is missing")
        path = f"{name}.{field}"
        if dtype == "signed_atom_masks":
            masks = [None if m is None else _item_words(torch, m, f"{path}.{part}", graphs, items, keep)
                     for m, part in zip(_field_parts(given if value is None else value, name, field, _MASK_PARTS, 2),
                                        _MASK_PARTS)]
            if (masks[2] is None) != (masks[3] is None):
                raise _error(f"{what} needs both derived masks or neither")
            for a, b, masked in ((masks[0], masks[1], "masks"), (masks[2], masks[3], "derived masks")):
                if a is not None and a.shape != b.shape:
                    raise _error(f"the {masked} of the column '{field}' of the input '{name}' have different shapes")
            if masks[2] is not None and masks[2].shape[:-1] != masks[0].shape[:-1]:
                raise _error(f"{what} has derived masks of other rows")
            items = masks[0].shape[len(lead)]
            parts.append(tuple(masks))
        elif dtype == "tagged_binding":
            schema, binding = _field_parts(given if value is None else value, name, field, _BINDING_PARTS, 2)
            sc = _ints(torch, schema, f"{path}.schema", (*lead, items), keep)
            items = sc.shape[len(lead)]
            parts.append((sc, _ints(torch, binding, f"{path}.binding", (*lead, items, None), keep)))
        elif dtype == "states":
            if set(given) - {"derived"}:
                raise _error(f"{what} has no part {sorted(set(given) - {'derived'})[0]!r}")
            if value is None:
                raise _error(f"{what} is missing its words")
            words = _item_words(torch, value, path, graphs, items, keep)
            items = words.shape[len(lead)]
            derived = given.get("derived")
            parts.append((words, None if derived is None else
                          _item_words(torch, derived, f"{path}.derived", graphs, items, keep)))
        else:
            if given:
                raise _error(f"{what} has no part {sorted(given)[0]!r}")
            width = () if dtype != "objects" else (arities[field],)
            a = _ints(torch, value, path, (*lead, items, *width), keep)
            items = a.shape[len(lead)]
            parts.append((a,))
    return parts, items


def _input_pointers(layout: _Layout, tensors: list) -> list[list[int]]:
    """The arrays of _input_tensors for the native encoder: per input its words, width, count, objects, rows, head,
    items, offsets, first and the parts of its columns."""

    def at(t: Any) -> int:
        return 0 if t is None else t.data_ptr()

    out = []
    for (name, kind, arity, fields), entry in zip(layout.inputs, tensors, strict=True):
        if entry is None:
            out.append([0] * 9)
        elif entry[0] == "state_words":
            w = entry[1]
            out.append([w.data_ptr() if w.numel() else 0, w.shape[1], 0, 0, 0, 0, 0, 0, 0])
        elif entry[0] == "objects":
            c, objects, first, offsets = entry[1:]
            out.append([0, 0, at(c), at(objects), objects.shape[-2], 0, 0, at(offsets), at(first)])
        else:
            c, h, parts, first, offsets = entry[1:]
            pointers: list[int] = []
            items = None
            for (field, dtype), arrays in zip(fields, parts, strict=True):
                pointers += [at(a) for a in arrays]
                if dtype == "signed_atom_masks":
                    pointers += [arrays[0].shape[-1], 0 if arrays[2] is None else arrays[2].shape[-1]]
                elif dtype == "tagged_binding":
                    pointers.append(arrays[1].shape[-1])
                elif dtype == "states":
                    pointers += [arrays[0].shape[-1], 0 if arrays[1] is None else arrays[1].shape[-1]]
                items = arrays[0].shape[0 if c is None else 1]
            out.append([0, 0, at(c), 0, 0, at(h), _FIELDLESS_ITEMS if items is None else items, at(offsets), at(first),
                        *pointers])
    return out


def _spec_inputs(torch: Any, layout: _Layout, inputs: Any, graphs: int, device: Any, keep: list) -> list[list[int]]:
    """The device arrays of a definition's inputs (``inputs``: per input of the definition its value, None when not
    given), for the native encoder (_input_pointers)."""
    return _input_pointers(layout, _input_tensors(torch, layout, inputs, graphs, device, keep))


def _input_extents(layout: _Layout, shapes: Any, encoder: Any) -> list:
    """The most rows of a graph in each input of rows of a definition (``input_shapes``, by handle or name of
    ``encoder``'s definition), in definition order; None for state words."""
    given = dict(shapes or {})
    out: list = [None] * len(layout.inputs)
    for key, value in given.items():
        k = definition_index(encoder, key, False)
        name = layout.inputs[k][0]
        if layout.inputs[k][1] == "state_words":
            raise _error(f"input_shapes['{name}']: the input is state words, a row's own width")
        if isinstance(value, (tuple, list)) and len(value) >= 2:  # the shape of a column
            value = value[1]
        if isinstance(value, bool) or not hasattr(value, "__index__") or value.__index__() < 0:
            raise _error(f"input_shapes['{name}'] is the most rows of a graph, an int of at least 0, or the shape "
                         f"[N, K, ...] of a column, got {value!r}")
        out[k] = value.__index__()
    for (name, kind, *_), extent in zip(layout.inputs, out, strict=True):
        if kind != "state_words" and extent is None:
            raise _error(f"a device stream of the definition needs input_shapes['{name}']: the most rows of a graph")
    return out


def _input_list(encoder: Any, inputs: Any, required: bool) -> list:
    """The value of each input of the encoder's definition in ``inputs`` (by handle or name), None when not given;
    ``required``: a required input that is not given raises ValueError."""
    from mymyr._core._encoding import _definition_inputs

    return _definition_inputs(encoder, inputs, required)


class _InputRing:
    """The inputs of a custom schema's definition for the rows of a device ring: per input the arrays of `capacity` + 1
    rows (the last one takes the inputs of an append that does not fit), with as many rows of an input as
    ``input_shapes`` gives it. A ring row holds its state words and the rows of its inputs in logical order, oldest
    first, with their count, so that a flush reads them in the plain layout and a row's index is the one its append
    gave; and for rows that others refer to their serial number ``first`` (0 where an append gives none), which the
    references hold. An input that an append does not give is stored empty (no word, no row). With ``derived`` the ring
    holds the derived words of the columns of states, which every append then gives; without, a flush evaluates them.

    An append is checked against its own arrays, as an encode of them checks them: a count outside its rows, offsets
    that are no range of its rows or give a graph more rows than the ring holds, and masks or states narrower than the
    row's instance (with retained rows), are stored as the count -1; state words narrower than the row's instance make
    the row invalid (``append`` returns them)."""

    def __init__(self, torch: Any, encoder: Any, layout: _Layout, capacity: int, shapes: list, device: Any,
                 derived: bool = False):
        from mymyr import rl

        table = encoder.table
        rows = capacity + 1
        self.capacity = capacity
        self.extents = shapes
        self.table = rl.as_table(table)
        self.derived = derived and table.derived_words != 0
        # the atom words and derived words of each instance, which an append's narrower arrays must cover
        instances = range(len(self.table))
        self._instance_words = first_upload(list(self.table.instance_words), device, torch.int32)
        words = any(dtype in ("signed_atom_masks", "states") for *_, fields in layout.inputs for _, dtype in fields)
        self._instance_derived = (first_upload([self.table[i].derived_words for i in instances], device, torch.int32)
                                  if words and self.table.derived_words else None)
        ints = dict(dtype=torch.int32, device=device)
        self.inputs: list = []
        for (name, kind, _, fields), arities, linked, extent in zip(layout.inputs, layout.object_arities,
                                                                    layout.linked_inputs, shapes, strict=True):
            if kind == "state_words":
                self.inputs.append(("state_words",
                                    torch.zeros((rows, table.words + table.numeric_words), dtype=torch.int64,
                                                device=device)))
                continue
            count = torch.zeros(rows, **ints)
            first = torch.zeros(rows, **ints) if linked else None
            if kind == "objects":
                objects = torch.zeros((rows, extent, arities["objects"]), **ints)
                self.inputs.append(("objects", count, objects, first, None))
                continue
            parts: list = []
            for field, dtype in fields:
                if dtype in ("signed_atom_masks", "states"):
                    derived_words = table.derived_words
                    widths = ((table.words, table.words, derived_words, derived_words) if dtype != "states" else
                              (table.words, derived_words if self.derived else 0))
                    parts.append(tuple(torch.zeros((rows, extent, w), dtype=torch.int64, device=device) if w else None
                                       for w in widths))
                elif dtype == "tagged_binding":
                    parts.append((torch.full((rows, extent), -1, **ints),
                                  torch.full((rows, extent, table.label_width), -1, **ints)))
                else:
                    width = (arities[field],) if dtype == "objects" else ()
                    parts.append((torch.zeros((rows, extent, *width), **ints),))
            self.inputs.append(("rows", count, None, parts, first, None))

    def _instances(self, torch: Any, ids: Any, n: int, derived: bool) -> Any:
        """The atom words (``derived``: derived words) of the instances of the appended rows' task ids (instance 0
        for an id outside the table: such a row is invalid anyway)."""
        words = self._instance_derived if derived else self._instance_words
        if ids is None:
            return words[:1].expand(n)
        index = ids.to(torch.int64)
        index = torch.where((index >= 0) & (index < words.numel()), index, 0)
        return words[index]

    def _check(self, layout: _Layout, given: list) -> None:
        """Refuses inputs that are wider than the ring's, or of other derived words."""
        for (name, kind, _, fields), ring, extent, entry in zip(layout.inputs, self.inputs, self.extents, given,
                                                                strict=True):
            if entry is None:
                continue
            if kind == "state_words":
                if entry[1].shape[1] > ring[1].shape[1]:
                    raise _error(f"the input '{name}' has rows of {entry[1].shape[1]} words, the device ring holds "
                                 f"{ring[1].shape[1]}")
                continue
            columns = [(ring[2],)] if kind == "objects" else ring[3]
            sources = [(entry[2],)] if kind == "objects" else entry[3]
            padded = entry[1] is not None
            types = ["objects"] if kind == "objects" else [dtype for _, dtype in fields]
            for dtype, target, source in zip(types, columns, sources, strict=True):
                if padded and source[0].shape[1] > extent:
                    raise _error(f"the input '{name}' has {source[0].shape[1]} rows, the device ring holds {extent} "
                                 "(input_shapes)")
                if dtype == "states" and self.table.derived_words and (target[1] is None) != (source[1] is None):
                    raise _error(f"the input '{name}' has derived words of its states, the device ring holds none: "
                                 "construct it with derived=True" if target[1] is None else
                                 f"the device ring holds the derived words of the states of the input '{name}': every "
                                 "append gives them")
                for t, part in zip(target, source):
                    if (t is not None and part is not None and part.ndim == (3 if padded else 2)
                            and part.shape[-1] > t.shape[2]):
                        raise _error(f"the input '{name}' has a column of {part.shape[-1]} entries, the device ring "
                                     f"holds {t.shape[2]}")

    def append(self, torch: Any, layout: _Layout, given: list, status: Any, n: int, ids: Any) -> tuple:
        """Copies the inputs ``given`` (_input_tensors of ``n`` rows of the task ids ``ids``, None for instance 0) to
        the ring rows the append of those rows takes, or to the extra row if they do not fit (``status``: the ring's
        int64 [first, live, dropped]). Returns the ring rows of the append [n], whether it fits and the rows whose
        state words are narrower than their instance (None when none can be)."""
        self._check(layout, given)
        capacity = self.capacity
        live = status[1]
        fits = (live <= capacity) & (live + n <= capacity)
        at = torch.remainder(status[0] + live + torch.arange(n, device=status.device), capacity)
        slots = torch.where(fits, at, torch.full_like(at, capacity))
        narrow_words = None
        for (name, kind, _, fields), ring, extent, entry in zip(layout.inputs, self.inputs, self.extents, given,
                                                                strict=True):
            if kind == "state_words":
                words = ring[1]
                words.index_fill_(0, slots, 0)
                if entry is not None:
                    w = entry[1].shape[1]
                    words[slots, :w] = entry[1]
                    if w < self.table.words:  # zero words past the given ones would hide a row's own words
                        narrow = self._instances(torch, ids, n, False) > w
                        narrow_words = narrow if narrow_words is None else narrow_words | narrow
                continue
            count, first = ring[1], ring[-2]
            if entry is None:
                count.index_fill_(0, slots, 0)
                continue
            if kind == "objects":
                c, h, sources, start, offsets = entry[1], None, [(entry[2],)], entry[3], entry[4]
                targets, types = [(ring[2],)], ["objects"]
            else:
                _, c, h, sources, start, offsets = entry
                targets, types = ring[3], [dtype for _, dtype in fields]
            if first is not None:
                first[slots] = 0 if start is None else start
            order = None  # [n, items] the row of the arrays that is row p, None: row p itself
            if offsets is not None:
                rows = sources[0][0].shape[0] if sources else _FIELDLESS_ITEMS
                low, high = offsets[:-1], offsets[1:]
                valid = (low >= 0) & (low <= high) & (high <= rows) & (high.to(torch.int64) - low <= (
                    extent if sources else _FIELDLESS_ITEMS))
                c = torch.where(valid, high - low, 0)
                items = extent if rows else 0
                order = torch.where(valid, low, 0)[:, None] + torch.arange(items, device=low.device)
                order = order.clamp(max=max(rows - 1, 0)).to(torch.int64) if sources else None
            else:
                items = sources[0][0].shape[1] if sources else _FIELDLESS_ITEMS
                # a count past the given rows would read the rows the slot held before: -1, as encode refuses it
                valid = (c >= 0) & (c <= items)
                if h is not None and sources:
                    valid &= (h >= 0) & ((h < items) | (items == 0))
                    if items:
                        order = torch.remainder(h.clamp(0, items - 1)[:, None] + torch.arange(items, device=c.device),
                                                items)
            # masks and states narrower than the row's instance, where the input retains a row (it always retains its
            # newest one): -1, as encode refuses them
            for dtype, target, source in zip(types, targets, sources, strict=True):
                if dtype not in ("signed_atom_masks", "states"):
                    continue
                for k, (t, part) in enumerate(zip(target, source, strict=True)):
                    if t is not None and part is not None and part.shape[-1] < t.shape[2]:
                        wide = self._instances(torch, ids, n, 2 * k >= len(target)) > part.shape[-1]
                        valid &= ~(wide & (c > 0))
            count[slots] = torch.where(valid, c, torch.full_like(c, -1))
            if not sources:  # rows without columns: their count alone
                continue
            for target, source in zip(targets, sources, strict=True):
                for t, part in zip(target, source):
                    if t is None:
                        continue
                    if part is None:
                        t.index_fill_(0, slots, 0)
                        continue
                    if offsets is not None:
                        part = part[order]
                    elif order is not None:
                        index = order if part.ndim == 2 else order[:, :, None].expand(-1, -1, part.shape[2])
                        part = torch.gather(part, 1, index)
                    if part.ndim == 3 and part.shape[2] != t.shape[2]:
                        t.index_fill_(0, slots, -1 if t.dtype == torch.int32 else 0)
                        t[slots, :items, :part.shape[2]] = part
                    else:
                        t[slots, :items] = part
        return at, fits, narrow_words

    def views(self) -> list:
        """The ring's inputs over its `capacity` rows, as _input_tensors gives them."""
        n = self.capacity

        def rows(t: Any) -> Any:
            return None if t is None else t[:n]

        out: list = []
        for ring in self.inputs:
            if ring[0] == "state_words":
                out.append(("state_words", rows(ring[1])))
            elif ring[0] == "objects":
                out.append(("objects", *(rows(t) for t in ring[1:])))
            else:
                out.append(("rows", rows(ring[1]), None, [tuple(rows(t) for t in part) for part in ring[3]],
                            rows(ring[4]), None))
        return out


def _collection_pointers(out: dict, layout: _Layout) -> list[list[int]]:
    """The device arrays of the definition's collections, for the native encoder: per collection its offsets, entity
    and fields."""
    return [[out[array].data_ptr() if out[array].numel() else 0 for array in c.arrays] for c in layout.collections]


def _cuda_tuple(torch: Any, items: Any, name: str, keep: list) -> Optional[tuple]:
    """The arrays of ``items`` (a tuple of masks, with None for an absent entry) as CUDA tensors, with the constant
    literals of a GoalMasks or LayerMasks."""
    if items is None:
        return None
    if isinstance(items, str) or not hasattr(items, "__len__"):
        raise _error(f"{name} must be a tuple of arrays")
    return _with_constants(
        tuple(None if x is None else _cuda_tensor(torch, x, f"{name}[{k}]", keep) for k, x in enumerate(items)), items)


def _words(torch: Any, t: Any, name: str) -> Any:
    """``t`` as 64-bit words [rows, width] (a 1-d array is one row): 64-bit integers, or 32-bit halves that are
    reinterpreted as the little-endian halves of words."""
    if t.dtype == torch.int64:
        w = t
    elif t.dtype == torch.uint64:
        w = t.view(torch.int64)
    elif t.dtype in (torch.int32, torch.uint32):
        if t.ndim == 0 or t.shape[-1] % 2 or (t.numel() and t.stride(-1) != 1):
            raise _error(f"'{name}' holds 32-bit halves: it needs an even number of contiguous columns")
        try:
            w = t.view(torch.int64)
        except RuntimeError as error:
            raise _error(f"'{name}' holds 32-bit halves that cannot be read as 64-bit words ({error})") from None
    else:
        raise _error(f"'{name}' must hold 64-bit state words (or 32-bit halves), not {t.dtype}")
    if w.ndim == 1:
        w = w.unsqueeze(0)
    if w.ndim != 2:
        raise _error(f"'{name}' must be an array of state words [N, W], not {w.ndim}-dimensional")
    if w.numel() and w.shape[1] > 1 and w.stride(1) != 1:
        raise _error(f"'{name}' must have contiguous rows")
    if w.numel() and w.data_ptr() % 8:
        raise _error(f"'{name}' must be 8-byte aligned")
    if w.shape[0] > 1 and w.stride(0) < w.shape[1]:
        raise _error(f"'{name}' has rows that overlap")
    return w


def _stride(w: Any) -> int:
    return w.stride(0) if w.shape[0] > 1 else w.shape[1]


def _same_strides(pos: Any, neg: Any, pos_name: str, neg_name: str) -> None:
    """The two masks of a pair (of the same shape) are read with one row stride: they need the same one."""
    if pos.shape[0] > 1 and pos.numel() and pos.stride(0) != neg.stride(0):
        raise _error(f"'{neg_name}' has a row stride of {neg.stride(0)} words, '{pos_name}' of {pos.stride(0)}: the two "
                     f"masks need the same one (make both contiguous)")


def _layer_words(torch: Any, t: Any, name: str, graphs: int, may_share: bool) -> Any:
    """``t`` as 64-bit masks [rows, layers, width]: 64-bit integers, or 32-bit halves reinterpreted as little-endian
    halves of words. A row's layers are contiguous; one row per state, or a single row that all share if ``may_share``."""
    if t.ndim != 3:
        raise _error(f"'{name}' must be an array of masks [N, layers, words], not {t.ndim}-dimensional")
    if t.dtype == torch.int64:
        w = t
    elif t.dtype == torch.uint64:
        w = t.view(torch.int64)
    elif t.dtype in (torch.int32, torch.uint32):
        if t.shape[-1] % 2 or (t.numel() and t.stride(-1) != 1):
            raise _error(f"'{name}' holds 32-bit halves: it needs an even number of contiguous columns")
        try:
            w = t.view(torch.int64)
        except RuntimeError as error:
            raise _error(f"'{name}' holds 32-bit halves that cannot be read as 64-bit words ({error})") from None
    else:
        raise _error(f"'{name}' must hold 64-bit mask words (or 32-bit halves), not {t.dtype}")
    rows, layers, width = w.shape
    if rows != graphs and not (may_share and rows == 1):
        raise _error(f"'{name}' has {rows} rows: one per state ({graphs})" + (" or a single shared row" if may_share else ""))
    if w.numel() and (width > 1 and w.stride(2) != 1 or layers > 1 and w.stride(1) != width):
        raise _error(f"'{name}' must have contiguous layers")
    if w.numel() and w.data_ptr() % 8:
        raise _error(f"'{name}' must be 8-byte aligned")
    if w.numel() and rows > 1 and w.stride(0) < layers * width:
        raise _error(f"'{name}' has rows that overlap")
    return w


class _Rows:
    """The checked rows of a call: the device pointers and strides the native side takes."""

    __slots__ = ("device", "fields", "graphs", "history_actions", "history_layers", "tensors")

    def __init__(self, torch: Any, states: Any, task_ids: Any, derived: Any, goals: Any, subgoals: Any = None,
                 history: Any = None, previous: Any = None, previous_derived: Any = None):
        if states.device.type != "cuda":
            raise _error(f"'states' is on {states.device}: the rows must be CUDA tensors")
        w = _words(torch, states, "states")
        self.device = w.device
        graphs = w.shape[0]
        self.graphs = graphs
        tensors = [w]
        ids_ptr = 0
        if task_ids is not None:
            ids = task_ids
            if ids.ndim == 0:
                ids = ids.reshape(1)
            if ids.dtype != torch.int32 or ids.ndim != 1 or ids.shape[0] != graphs or not ids.is_contiguous():
                raise _error(f"'task_ids' must be a contiguous int32 tensor of {graphs} entries, one per row, not a "
                             f"{ids.dtype} tensor of shape {list(ids.shape)} (convert with .to(torch.int32))")
            self._same_device(ids, "task_ids")
            ids_ptr = ids.data_ptr()
            tensors.append(ids)
        derived_ptr = derived_stride = 0
        if derived is not None:
            d = _words(torch, derived, "derived")
            if d.shape[0] != graphs:
                raise _error(f"'derived' has {d.shape[0]} rows, the states {graphs}")
            self._same_device(d, "derived")
            derived_ptr, derived_stride = d.data_ptr(), _stride(d)
            tensors.append(d)
        goal = [0] * 8  # goal_pos, goal_neg, stride, words, derived_pos, derived_neg, stride, words
        if goals is not None:
            if isinstance(goals, str) or not hasattr(goals, "__len__") or len(goals) not in (2, 4):
                raise _error("goals must be (goal_pos, goal_neg) or (goal_pos, goal_neg, goal_derived_pos, "
                             "goal_derived_neg)")
            names = ("goals[0] (goal_pos)", "goals[1] (goal_neg)", "goals[2] (goal_derived_pos)", "goals[3] (goal_derived_neg)")
            masks = []
            for k, mask in enumerate(goals):
                m = _words(torch, mask, names[k])
                if m.shape[0] != 1 and m.shape[0] != graphs:
                    raise _error(f"{names[k]} has {m.shape[0]} rows: one per state ({graphs}) or a single shared row")
                if k % 2 == 1 and (m.shape != masks[-1].shape):
                    raise _error(f"{names[k]} has another shape than {names[k - 1]}")
                self._same_device(m, names[k])
                masks.append(m)
                tensors.append(m)
            for pair in range(len(masks) // 2):
                pos, neg = masks[2 * pair], masks[2 * pair + 1]
                _same_strides(pos, neg, names[2 * pair], names[2 * pair + 1])
                shared = pos.shape[0] == 1 and graphs != 1
                at = 4 * pair
                goal[at:at + 4] = [pos.data_ptr(), neg.data_ptr(), 0 if shared else _stride(pos), pos.shape[1]]
        sub = self._subgoals(torch, subgoals, graphs, tensors)
        hist, self.history_layers, self.history_actions = self._history(torch, history, graphs, tensors)
        constants = [*self._constants(torch, getattr(goals, "constants", None), "goals.constants", graphs, tensors),
                     *self._constants(torch, getattr(subgoals, "constants", None), "subgoals.constants", graphs,
                                      tensors)]
        before = self._previous(torch, previous, previous_derived, w, tensors)
        self.tensors = tensors
        self.fields = [graphs, w.data_ptr() if w.numel() else 0, _stride(w), w.shape[1], ids_ptr, derived_ptr,
                       derived_stride, *goal[:4], *goal[4:], *sub, *hist]
        self.fields += [0] * (_ROW_CONSTANTS - _ROW_ACTIONS)  # no expansion rows, no horizon view
        self.fields += constants
        self.fields += self.history_actions
        self.fields += before
        self.fields += [0] * (_ROW_FIELDS - _ROW_AFTER)  # the states after the actions (_device_horizon.bind_actions)
        if len(self.fields) != _ROW_FIELDS:
            raise AssertionError("the row fields have a fixed length")

    @property
    def derived_given(self) -> bool:
        """Whether the call gives every derived word that a graph can read: nothing is evaluated."""
        previous, _, derived, _ = self.fields[_ROW_PREVIOUS:_ROW_AFTER]
        return self.fields[_ROW_DERIVED] != 0 and (derived != 0 or previous == 0)

    def _previous(self, torch: Any, previous: Any, derived: Any, states: Any, tensors: list) -> list[int]:
        """The fields of the previous states, rows like ``states``, and of their derived words."""
        if previous is None:
            if derived is not None:
                raise _error("'previous_derived' is given without 'previous'")
            return [0] * 4
        out: list[int] = []
        for t, name in ((previous, "previous"), (derived, "previous_derived")):
            if t is None:
                out += [0, 0]
                continue
            w = _words(torch, t, name)
            if w.shape[0] != states.shape[0]:
                raise _error(f"'{name}' has {w.shape[0]} rows, the states {states.shape[0]}")
            if name == "previous" and w.shape[1] != states.shape[1]:
                raise _error(f"'previous' has rows of {w.shape[1]} words, the states of {states.shape[1]}")
            self._same_device(w, name)
            out += [w.data_ptr() if w.numel() else 0, _stride(w)]
            tensors.append(w)
        return out

    def _same_device(self, t: Any, name: str) -> None:
        if t.device != self.device:
            raise _error(f"'{name}' is on {t.device}, the states on {self.device}")

    def _pair(self, torch: Any, items: Any, at: int, names: tuple, graphs: int, may_share: bool, tensors: list) -> tuple:
        """The masks ``items[at]`` and ``items[at + 1]`` as (pos, neg, row stride) (stride 0: shared by all rows)."""
        pair = []
        for k in (at, at + 1):
            if items[k] is None:
                raise _error(f"'{names[k]}' must be an array, not None")
            m = _layer_words(torch, items[k], names[k], graphs, may_share)
            self._same_device(m, names[k])
            tensors.append(m)
            pair.append(m)
        pos, neg = pair
        if pos.shape != neg.shape:
            raise _error(f"'{names[at + 1]}' has another shape than '{names[at]}'")
        _same_strides(pos, neg, names[at], names[at + 1])
        shared = pos.shape[0] == 1 and graphs != 1
        stride = 0 if shared else (pos.stride(0) if pos.shape[0] > 1 else pos.shape[1] * pos.shape[2])
        return pos, neg, stride

    def _layers(self, torch: Any, items: Any, names: tuple, derived_at: int, graphs: int, may_share: bool,
                tensors: list) -> list[int]:
        """The fields of a set of layers: pos, neg, stride, layers, words, then the derived pointers, stride and
        words (0 without derived masks)."""
        pos, neg, stride = self._pair(torch, items, 0, names, graphs, may_share, tensors)
        fields = [pos.data_ptr() if pos.numel() else 0, neg.data_ptr() if neg.numel() else 0, stride, pos.shape[1],
                  pos.shape[2], 0, 0, 0, 0]
        if len(items) > derived_at:
            dpos, dneg, dstride = self._pair(torch, items, derived_at, names, graphs, may_share, tensors)
            if dpos.shape[1] != pos.shape[1]:
                raise _error(f"'{names[derived_at]}' has {dpos.shape[1]} layers, '{names[0]}' has {pos.shape[1]}")
            fields[5:] = [dpos.data_ptr() if dpos.numel() else 0, dneg.data_ptr() if dneg.numel() else 0, dstride,
                          dpos.shape[2]]
        return fields

    def _constants(self, torch: Any, constants: Any, name: str, graphs: int, tensors: list) -> list[int]:
        """The fields of constant literals (rows, row stride, capacity, width; zeros without): an int32 array
        ``[N, K, C]`` with one row per state or a single shared row, on the rows' device (a host array is copied to
        it)."""
        if constants is None:
            return [0] * 4
        c = _constant_tensor(torch, constants, name, self.device)
        if c.dtype != torch.int32 or c.ndim != 3:
            raise _error(f"'{name}' must be an int32 array [N, K, C], not a {c.dtype} array of shape {list(c.shape)}")
        rows, capacity, width = c.shape
        if rows != graphs and rows != 1:
            raise _error(f"'{name}' has {rows} rows: one per state ({graphs}) or a single shared row")
        if capacity == 0 or c.numel() == 0:
            return [0] * 4
        if not c[0].is_contiguous():
            c = c.contiguous()
        tensors.append(c)
        shared = rows == 1 and graphs != 1
        return [c.data_ptr(), 0 if shared else (c.stride(0) if rows > 1 else capacity * width), capacity, width]

    def _subgoals(self, torch: Any, subgoals: Any, graphs: int, tensors: list) -> list[int]:
        if subgoals is None:
            return [0] * 9
        names = ("subgoals[0] (pos)", "subgoals[1] (neg)", "subgoals[2] (derived_pos)", "subgoals[3] (derived_neg)")
        if isinstance(subgoals, str) or not hasattr(subgoals, "__len__") or len(subgoals) not in (2, 4):
            raise _error("subgoals must be (pos, neg) or (pos, neg, derived_pos, derived_neg)")
        return self._layers(torch, subgoals, names, 2, graphs, True, tensors)

    def _history(self, torch: Any, history: Any, graphs: int, tensors: list) -> tuple[list[int], int, list[int]]:
        """The fields of the history (its masks, the pointers of dt and count), the steps of its longest row and the
        fields of the steps' actions (schema, binding, binding width)."""
        if history is None:
            return [0] * 11, 0, [0] * 3
        names = ("history[0] (pos)", "history[1] (neg)", "history[2] (dt)", "history[3] (count)",
                 "history[4] (derived_pos)", "history[5] (derived_neg)", "history[6] (action_schema)",
                 "history[7] (action_binding)")
        if isinstance(history, str) or not hasattr(history, "__len__") or len(history) not in (3, 4, 6, 8):
            raise _error("history must be (pos, neg, dt), (pos, neg, dt, count), (pos, neg, dt, count, derived_pos, "
                         "derived_neg) or (pos, neg, dt, count, derived_pos, derived_neg, action_schema, "
                         "action_binding)")
        actions = len(history) == 8
        if actions and (history[6] is None or history[7] is None):
            raise _error(f"'{names[6]}' and '{names[7]}' must be arrays, not None")
        if actions and history[0] is None and history[1] is None:
            # steps of actions alone: no masks
            if history[4] is not None or history[5] is not None:
                raise _error("the history's derived masks need its masks over the fluent slots")
            schema = history[6]
            if schema.ndim != 2:
                raise _error(f"'{names[6]}' must be an int32 tensor [{graphs}, steps], not of shape {list(schema.shape)}")
            masks = [0, 0, 0, schema.shape[1], 0, 0, 0, 0, 0]
        else:
            derived = () if len(history) < 6 or (actions and history[4] is None and history[5] is None) else \
                history[4:6]
            masks = self._layers(torch, (history[0], history[1], *derived), (names[0], names[1], *names[4:6]), 2,
                                 graphs, False, tensors)
        steps = masks[3]
        ptrs = []
        shapes = ((2, (graphs, steps)), (3, (graphs,)))
        if actions:
            width = history[7].shape[-1] if history[7].ndim == 3 else -1
            shapes += ((6, (graphs, steps)), (7, (graphs, steps, width)))
        for k, shape in shapes:
            x = history[k] if k < len(history) else None
            if x is None:
                if k == 2 and graphs * steps != 0:
                    raise _error(f"'{names[2]}' must be an array, not None")
                ptrs.append(0)
                continue
            t = x
            if t.dtype != torch.int32 or tuple(t.shape) != shape or not t.is_contiguous():
                raise _error(f"'{names[k]}' must be a contiguous int32 tensor of shape {list(shape)}, not a {t.dtype} "
                             f"tensor of shape {list(t.shape)} (convert with .to(torch.int32))")
            self._same_device(t, names[k])
            tensors.append(t)
            ptrs.append(t.data_ptr() if t.numel() else 0)
        if not actions:
            return [*masks, *ptrs], steps, [0] * 3
        return [*masks, *ptrs[:2]], steps, [*ptrs[2:], history[7].shape[-1]]


def _capacities(value: Any, layout: _Layout) -> tuple[int, int, int, int, int, int, int, int]:
    """The (graphs, entities, args, targets, history, numeric, static_instances, static_args) capacities of a
    ``capacities`` dict."""
    if not isinstance(value, dict):
        raise _error(f"capacities must be a dict, not {type(value).__name__}")
    keys = {"entities", "graphs", "args", "targets", "history", "numeric", "static_instances", "static_args",
            "collections"}
    unknown = set(value) - keys
    if unknown:
        raise _error(f"capacities has the unknown key '{sorted(unknown, key=str)[0]}'; the keys are 'entities', "
                     f"'graphs', 'args', 'targets', 'history', 'numeric', 'static_instances', 'static_args' and "
                     f"'collections'")
    if not {"entities", "graphs", "args"} <= set(value):
        raise _error("capacities needs the keys 'entities', 'graphs' and 'args'")
    if "targets" not in value and layout.targets:
        raise _error("the schema has targets: capacities needs the key 'targets' as well")
    if "history" not in value and layout.history:
        raise _error("the schema has history: capacities needs the key 'history' as well")
    if "numeric" not in value and layout.numeric:
        raise _error("the schema has numeric values: capacities needs the key 'numeric' as well")
    if layout.shared and not {"static_instances", "static_args"} <= set(value):
        raise _error("shared statics need capacities 'static_instances' and 'static_args'")
    if not layout.shared and (value.get("static_instances", 0) or value.get("static_args", 0)):
        raise _error("repeated statics take no static capacities")
    out = []
    for key in ("graphs", "entities", "args", "targets", "history", "numeric", "static_instances", "static_args"):
        n = value.get(key, 0)
        if isinstance(n, bool) or not isinstance(n, int):
            if hasattr(n, "__index__") and not isinstance(n, bool):
                n = n.__index__()
            else:
                raise _error(f"capacities['{key}'] must be an int, not {type(n).__name__}")
        if n < 0:
            raise _error(f"capacities['{key}'] must be at least 0, got {n}")
        out.append(n)
    return tuple(out)


def _collection_capacities(value: Any, layout: _Layout, encoder: Any) -> tuple[int, ...]:
    """The capacity of each collection of the definition (``capacities['collections']``, in definition order): a dict
    by name or handle of ``encoder``'s definition, or a sequence in definition order."""
    given = value.get("collections") if isinstance(value, dict) else None
    if not layout.collections:
        if given:
            raise _error("the schema has no collections: capacities takes no 'collections'")
        return ()
    if given is None or len(given) != len(layout.collections):
        raise _error("the schema's definition has collections: capacities needs the key 'collections', a dict of each "
                     "collection's capacity by name or handle")
    if not isinstance(given, dict):  # in definition order (the encoder's capacities)
        return tuple(int(n) for n in given)
    out: list = [None] * len(layout.collections)
    for key, n in given.items():
        k = definition_index(encoder, key, True)
        name = layout.collections[k].name
        if out[k] is not None:
            raise _error(f"capacities['collections'] gives the collection '{name}' twice")
        if isinstance(n, bool) or not hasattr(n, "__index__") or n.__index__() < 0:
            raise _error(f"capacities['collections']['{name}'] must be an int of at least 0, got {n!r}")
        out[k] = n.__index__()
    return tuple(out)


# ------------------------------------------------------------------------------------------------ pending inputs

_pending: list = []
_pending_lock = threading.Lock()


def _retain(torch: Any, keep: list, device: Any) -> None:
    """Keeps the wrappers of foreign arrays alive until the work enqueued so far has completed (their owners free the
    memory when the wrappers go). During capture, torch owns temporary allocations through the graph, and callers
    keep external input owners alive across every replay."""
    if torch.cuda.is_current_stream_capturing():
        return
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    with _pending_lock:
        _pending.append((event, keep))


def _drain(torch: Any) -> None:
    """Drops the wrappers whose work has completed (not during a capture: querying an event would invalidate it)."""
    with _pending_lock:
        if _pending and not torch.cuda.is_current_stream_capturing():
            _pending[:] = [item for item in _pending if not item[0].query()]


# ------------------------------------------------------------------------------------------------ encoding


def _pointers(tensors: dict[str, Any]) -> list[int]:
    names = (*_OUTPUTS, *_RELATION_SCRATCH)
    pointers = [tensors[name].data_ptr() if tensors.get(name) is not None and tensors[name].numel() else 0
                for name in names]
    edge = tensors.get("edge_index")
    pointers.append(edge.shape[1] if edge is not None and edge.ndim == 2 else 0)
    return pointers


def _outputs(torch: Any, specs: dict, device: Any) -> dict[str, Any]:
    """Independent uninitialized outputs; the fill kernel writes the used entries and the tails it zeroes."""
    return {name: torch.empty(shape, dtype=dtype, device=device) for name, (shape, dtype) in specs.items()}


def _relation_scratch(torch: Any, out: dict, layout: _Layout, graphs: int, args: int, device: Any) -> None:
    """Private relation storage used while filling a Simple-only graph, retained through the launch."""
    if layout.emits_relations:
        return
    index = torch.int32 if layout.index == "int32" else torch.int64
    cells = graphs * layout.relations + 1
    for name, entries in zip(_RELATION_SCRATCH, (cells, cells, args), strict=True):
        out[name] = torch.empty(entries, dtype=index, device=device)


def _need_previous(encoder: Any, given: bool, derived: bool = False) -> None:
    """Refuses a call without the previous states that the encoder compares with, and one with them for no use."""
    if encoder.reads_previous and not given:
        raise _error("this schema compares with a previous state: pass previous=, at the first state of an episode the "
                     "states themselves")
    if not encoder.reads_previous and (given or derived):
        raise _error("previous states are given, but no part of the goals in the schema compares with them "
                     "(goal_derivations, nodes and targets name no added or kept part)")


def _scratch(torch: Any, native: Any, stream: int, graphs: int, device: Any, derived: bool, layout: _Layout,
             fields: list, inputs: Optional[list]) -> Any:
    """Per-call scratch, owned by the graph's private allocator pool during capture; `derived`: the derived words of the
    rows (and of their previous states) are given, so nothing of theirs is evaluated. ``fields`` and ``inputs``: the
    native arrays of the call or the ring that it is for."""
    call = (fields, inputs or []) if layout.custom else ()
    size = native.scratch_bytes(stream, graphs, derived, *call)
    return torch.empty(size, dtype=torch.uint8, device=device)


def encode_arrays(
    encoder: Any,
    states: Any,
    task_ids: Any,
    derived: Any,
    goals: Any,
    capacities: Optional[tuple[int, int, int, int, int, int, int, int]],
    keep: Optional[list] = None,
    subgoals: Any = None,
    history: Any = None,
    actions: Any = None,
    horizon: Any = None,
    inputs: Any = None,
    collections: tuple = (),
    previous: Any = None,
    previous_derived: Any = None,
) -> dict[str, Any]:
    """The arrays of checked tensors, by name (absent arrays empty), and int64 sizes: entities, tuples, args, targets,
    history, overflow flags, each collection's entities and the numeric count when stored. Sizes are None without
    capacities. ``inputs``: a definition's inputs, per input its value or None; ``collections``: their capacities."""
    torch = _torch()
    layout = layout_of(encoder)
    _need_previous(encoder, previous is not None, previous_derived is not None)
    if horizon is None:
        rows = _Rows(torch, states, task_ids, derived, goals, subgoals, history, previous, previous_derived)
        if actions is not None:
            from mymyr.encoding._device_horizon import bind_actions
            bind_actions(encoder, rows, actions)
            keep = [*(keep or []), actions, *rows.tensors]
    else:
        from mymyr.encoding._device_horizon import horizon_rows
        rows = horizon_rows(encoder, horizon, derived, goals, subgoals)
    if layout.inputs or inputs:
        # a definition that the device does not encode is refused before its inputs are read
        _device_encoder(encoder, rows.device.index)
        keep = [*(keep or [])]
        spec_inputs = _spec_inputs(torch, layout, inputs, rows.graphs, rows.device, keep)
    else:
        spec_inputs = []
    try:
        return _encode_rows(encoder, rows, capacities, keep, inputs=spec_inputs, collections=collections)
    except ValueError as error:
        state = None if actions is None or _INVALID not in str(error) else _misordered(torch, encoder, actions,
                                                                                         task_ids)
        if state is None:
            raise
        raise _error(f"the action rows of state {state} are not in canonical order: strictly ascending in (schema, "
                     "binding), and in index (from 0) for an expansion with an index") from None


def _misordered(torch: Any, encoder: Any, actions: Any, task_ids: Any) -> Optional[int]:
    """The first state whose expansion rows (device arrays) are not in canonical order, or None: the diagnosis of an
    exact call that found an invalid row (it waits for the device). Rows that are not valid labels (a schema or an
    object the instance does not have, a parent that is not their state) are the cause first, as on the host: then
    None."""
    offsets = actions.offsets.to(torch.int64)
    host_wait("encode without capacities", "the invalid action row", offsets)
    total = int(offsets[-1])
    counts = (offsets[1:] - offsets[:-1]).clamp(min=0)
    if total < 1 or int(counts.sum()) != total or total > actions.schema.shape[0]:
        return None
    parent = torch.repeat_interleave(torch.arange(counts.shape[0], device=offsets.device), counts)
    if not _valid_labels(torch, encoder, actions, task_ids, parent, total):
        return None
    key = torch.cat((actions.schema[:total, None], actions.binding[:total]), dim=1).to(torch.int64)
    step = key[1:] - key[:-1]
    changed = step != 0
    first = changed.to(torch.int8).argmax(dim=1, keepdim=True)
    ascending = changed.any(dim=1) & (step.gather(1, first).squeeze(1) > 0)
    same = parent[1:] == parent[:-1]
    bad = torch.zeros(total, dtype=torch.bool, device=offsets.device)
    bad[1:] = same & ~ascending
    index = getattr(actions, "index", None)
    if index is not None:
        index = index[:total].to(torch.int64)
        bad[1:] |= same & (index[1:] <= index[:-1])
        bad |= index < 0
    at = torch.nonzero(bad)
    return int(parent[at[0, 0]]) if at.shape[0] else None


def _valid_labels(torch: Any, encoder: Any, actions: Any, task_ids: Any, parent: Any, total: int) -> bool:
    """Whether the first ``total`` rows are labels of their states' instances: schemas of the table, parents that are
    their states, and objects of the instance in the schema's arguments."""
    from mymyr.encoding._device_actions import table_of

    table = table_of(encoder)
    device = parent.device
    schema = actions.schema[:total].to(torch.int64)
    if bool(((schema < 0) | (schema >= table.num_schemas)).any()):
        return False
    given = getattr(actions, "parent", None)
    if given is not None and not bool((given[:total].to(torch.int64) == parent).all()):
        return False
    if task_ids is None:
        instance = torch.zeros_like(parent)
    else:
        instance = task_ids.to(torch.int64)[parent]
        if bool(((instance < 0) | (instance >= len(table))).any()):
            return False
    num_objects, arities = device_tables(table, "encode", lambda: (np.asarray(table.num_objects, np.int64),
                                                                  np.asarray(table.schema_arities, np.int64)), parent)
    objects, arity = num_objects[instance], arities[schema]
    binding = actions.binding[:total].to(torch.int64)
    used = torch.arange(binding.shape[1], device=device) < arity[:, None]
    return not bool((used & ((binding < 0) | (binding >= objects[:, None]))).any())


def _encode_rows(encoder: Any, rows: Any, capacities: Any, keep: Any = None, *, graph_count: Any = None,
                 inputs: Optional[list] = None, collections: tuple = ()) -> dict[str, Any]:
    torch = _torch()
    _drain(torch)
    layout = layout_of(encoder)
    device = rows.device
    native = _device_encoder(encoder, device.index)
    from mymyr.rl.torch._ops import _stream

    stream = _stream(device)
    horizon = rows.fields[_ROW_HORIZON] != 0
    scratch_rows = max(rows.graphs, rows.fields[_ROW_HORIZON_NODES]) if horizon else rows.graphs
    out: dict[str, Any] = {}
    if capacities is not None:
        graphs, entities, args, targets, steps, numeric, static_instances, static_args = capacities
        if rows.graphs > graphs:
            raise _error("the batch has more graphs than the output capacity")
        specs = layout.specs(torch, rows.graphs, entities, args, targets, steps, numeric=numeric,
                             static_instances=static_instances, static_args=static_args, collections=collections)
        out = _outputs(torch, specs, device)
        out["_entity_capacity"] = entities
        _relation_scratch(torch, out, layout, rows.graphs, args, device)
        scratch = _scratch(torch, native, stream, scratch_rows, device, rows.derived_given, layout,
                           rows.fields, inputs)
        native.encode(stream, rows.fields, _pointers(out),
                      [out["task_ids"].shape[0], entities, args, targets, steps, numeric, static_instances, static_args,
                       *collections],
                      scratch.data_ptr(), scratch.numel(), 0 if graph_count is None else graph_count.data_ptr(),
                      inputs or [], _collection_pointers(out, layout) if layout.collections else [])
    else:

        def allocate(
            entities: int, tuples: int, args: int, targets: int, steps: int, numeric: int, flags: int,
            static_instances: int, static_tuples: int, static_args: int, collection_entities: list[int],
        ) -> list[int]:
            if flags & _OVERFLOW_INPUT:
                raise _error(_INVALID + ": a task id outside the table, a state row, goal mask, subgoal layer or "
                             "history step narrower than its instance, invalid expansion labels, horizon offsets or "
                             "endpoints, a history count outside [0, steps], a bit that its instance has no atom "
                             "for, a constant literal that it cannot encode, or a derived literal over a helper "
                             "predicate that include_derived='domain' leaves out" +
                             (" (or a previous state with a bit that its instance has no atom for)"
                              if encoder.reads_previous else "") +
                             (" (or an input of the definition with a count, ring head, offset, object or reference "
                              "outside its bounds)"
                              if layout.inputs else ""))
            if flags & _OVERFLOW_INDEX:
                raise OverflowError("mymyr: encoding: the batch needs more indices than its index type holds "
                                    f"(entities {entities}, tuples {tuples}, args {args}, targets {targets}, "
                                    f"history {steps}): use index_dtype='int64'")
            specs = layout.specs(torch, rows.graphs, entities, args, targets, steps, tuples=tuples, numeric=numeric,
                                 static_instances=static_instances, static_args=static_args,
                                 collections=tuple(collection_entities))
            out["_entity_capacity"] = entities
            if layout.custom:
                out["_size_words"] = [entities, tuples, args, targets, steps, flags, *collection_entities]
            for name, (shape, dtype) in specs.items():
                if name != "sizes":
                    out[name] = torch.empty(shape, dtype=dtype, device=device)
            _relation_scratch(torch, out, layout, rows.graphs, args, device)
            pointers = [out["task_ids"].shape[0], *_pointers(out)]
            if layout.collections:
                pointers += [pointer for arrays in _collection_pointers(out, layout) for pointer in arrays]
            return pointers

        native.encode_exact(stream, rows.fields, allocate, inputs or [])
        out["sizes"] = None
    _retain(torch, [*rows.tensors, *(keep or [])], device)
    return out


def encode(
    encoder: Any,
    states: Any,
    task_ids: Any,
    derived: Any,
    goals: Any,
    actions: Any,
    subgoals: Any,
    history: Any,
    framework: Any,
    threads: Any,
    pool: Any,
    capacities: Any,
    *,
    inputs: Any = None,
    previous: Any = None,
    previous_derived: Any = None,
) -> "DeviceFlatBatch":
    """``FlatRelationEncoder.encode`` for arguments that are CUDA arrays (``inputs``: a definition's inputs, per input
    its value or None)."""
    torch = _torch()
    if pool is not None:
        raise _error("pool is a pool of host threads: it has no meaning for rows on the device")
    if framework is not None and not (isinstance(framework, str) and framework in ("torch", "pytorch")):
        raise _error(f"device rows are encoded into torch tensors: framework must be 'torch' or None, got {framework!r}")
    layout = layout_of(encoder)
    caps = _capacities(capacities, layout) if capacities is not None else None
    collections = _collection_capacities(capacities, layout, encoder) if capacities is not None else ()
    _drain(torch)
    keep: list = []
    if not (hasattr(states, "__dlpack__") or hasattr(states, "__cuda_array_interface__")):
        raise _error(f"'states' must be a CUDA array when other arguments are: got {type(states).__name__}")
    s = _cuda_tensor(torch, states, "states", keep)
    ids = None if task_ids is None else _cuda_tensor(torch, task_ids, "task_ids", keep)
    d = None if derived is None else _cuda_tensor(torch, derived, "derived", keep)
    g = None
    if goals is not None:
        if isinstance(goals, str) or not hasattr(goals, "__len__"):
            raise _error("goals must be (goal_pos, goal_neg) or (goal_pos, goal_neg, goal_derived_pos, goal_derived_neg)")
        g = _with_constants(tuple(_cuda_tensor(torch, mask, f"goals[{k}]", keep) for k, mask in enumerate(goals)),
                            goals)
    sub = _cuda_tuple(torch, subgoals, "subgoals", keep)
    hist = _cuda_tuple(torch, history, "history", keep)
    before, before_derived = (None if x is None else _cuda_tensor(torch, x, name, keep)
                              for x, name in ((previous, "previous"), (previous_derived, "previous_derived")))
    arrays = encode_arrays(encoder, s, ids, d, g, caps, keep, sub, hist, actions=actions, inputs=inputs,
                           collections=collections, previous=before, previous_derived=before_derived)
    return DeviceFlatBatch(encoder, arrays, exact=caps is None)


# ------------------------------------------------------------------------------------------------ workspaces


def _device_index(torch: Any, device: Any) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise _error(f"device must be a CUDA device, not {device}")
        return torch.cuda.current_device() if device.index is None else device.index
    if isinstance(device, int) and not isinstance(device, bool) and device >= 0:
        return device
    raise _error(f"device must be a CUDA device index or a torch.device, got {device!r}")


def _stream_pointer(torch: Any, stream: Any, index: int) -> int:
    if stream is None:
        from mymyr.rl.torch._ops import _stream

        return _stream(torch.device("cuda", index))
    handle = getattr(stream, "cuda_stream", stream)
    if isinstance(handle, bool) or not isinstance(handle, int):
        raise _error(f"stream must be a torch.cuda.Stream or an int cudaStream_t, got {stream!r}")
    return handle


def reserve(encoder: Any, graphs: Any, device: Any, stream: Any) -> None:
    torch = _torch()
    if isinstance(graphs, bool) or not isinstance(graphs, int) or graphs < 0:
        raise _error(f"graphs must be an int of at least 0, got {graphs!r}")
    index = _device_index(torch, device)
    _device_encoder(encoder, index).reserve(_stream_pointer(torch, stream, index), graphs)


def release(encoder: Any, device: Any, stream: Any) -> None:
    torch = _torch()
    index = _device_index(torch, device)
    with _lock:
        native = _devices.get(encoder, {}).get(index)
    if native is not None:
        native.release(None if stream is None else _stream_pointer(torch, stream, index))


def workspace_state(encoder: Any, device: Any = None, stream: Any = None) -> dict[str, int]:
    """The graphs the workspace of a stream holds, its scratch bytes, the reservations made on it and the host waits its
    calls made (a diagnostic of the workspace reuse and of the one-wait rule)."""
    torch = _torch()
    index = _device_index(torch, device)
    graphs, scratch, reservations, waits = _device_encoder(encoder, index).state(_stream_pointer(torch, stream, index))
    return {"graphs": graphs, "scratch_bytes": scratch, "reservations": reservations, "host_waits": waits}


# ------------------------------------------------------------------------------------------------ the batch


class _Host:
    """One graph's arrays on the host, with graph-local offsets for the naming accessors."""

    def __init__(self, batch: "DeviceFlatBatch", graph: int):
        import numpy as np

        if not 0 <= graph < batch.num_graphs:
            raise IndexError(f"mymyr: encoding: graph {graph} is out of range for a batch of {batch.num_graphs} graphs")
        host_wait("entity_names or describe", "the graph's arrays", batch.task_ids)
        self.schema = batch.schema
        self.num_graphs = 1
        self.num_relations = batch.num_relations
        self.implicit_entities = batch.implicit_entities
        self.sizes = batch.sizes
        if self.sizes is not None and self.sizes["overflow"]:
            return
        torch = _torch()
        self.task_ids = batch.task_ids[graph:graph + 1].cpu().numpy()
        self.num_objects = batch.num_objects[graph:graph + 1].cpu().numpy()
        begin, end = batch.entity_offsets[graph:graph + 2].tolist()
        self.entity_offsets = np.array([0, end - begin], dtype=np.int64)
        if not self.implicit_entities:
            self.entity_role = batch.entity_role[begin:end].cpu().numpy()
            self.entity_ref = batch.entity_ref[begin:end].cpu().numpy()
        r = self.num_relations
        if batch._options["layout"] == "relation":
            segments = torch.arange(r, device=batch.device) * batch.num_graphs + graph
            bounds = torch.stack((batch.relation_arg_offsets[segments],
                                  batch.relation_arg_offsets[segments + 1]), dim=1).tolist()
            args = torch.cat([batch.relation_args[a:b] for a, b in bounds]) if r else batch.relation_args[:0]
            lengths = [b - a for a, b in bounds]
            tuples = (batch.relation_offsets[segments + 1] - batch.relation_offsets[segments]).tolist()
        else:
            offsets = batch.relation_arg_offsets[graph * r:(graph + 1) * r + 1].tolist()
            args = batch.relation_args[offsets[0]:offsets[-1]]
            lengths = np.diff(offsets)
            tuples = np.diff(batch.relation_offsets[graph * r:(graph + 1) * r + 1].tolist())
        # graph-local offsets: the tuples of a relation without argument slots have no entries in relation_args
        self.relation_offsets = np.concatenate(([0], np.cumsum(tuples, dtype=np.int64)))
        self.relation_arg_offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
        self.relation_args = args.cpu().numpy() - begin
        if batch._layout.shared:
            ids = batch.static_task_ids
            blocks = ids.numel() if self.sizes is None else self.sizes["static_instances"]
            block = int(torch.searchsorted(ids[:blocks], int(self.task_ids[0])).item())
            count = batch._layout.static_relations
            offsets = batch.static_arg_offsets[block * count:(block + 1) * count + 1].cpu().numpy()
            tuples = batch.static_offsets[block * count:(block + 1) * count + 1].cpu().numpy()
            self.static_task_ids = self.task_ids.copy()
            self.static_relations = batch.static_relations.cpu().numpy()
            self.static_offsets = tuples - tuples[0]
            self.static_arg_offsets = offsets - offsets[0]
            self.static_args = batch.static_args[int(offsets[0]):int(offsets[-1])].cpu().numpy()
            if self.sizes is not None:
                self.sizes = {**self.sizes, "static_instances": 1, "static_args": len(self.static_args)}
        if batch._layout.history:
            first, last = batch.history_offsets[graph:graph + 2].tolist()
            self.history_offsets = np.array([0, last - first], dtype=np.int64)
            self.history_entity = batch.history_entity[first:last].cpu().numpy() - begin
            self.history_dt = batch.history_dt[first:last].cpu().numpy()


def _signed(fingerprint: int) -> int:
    return fingerprint - (1 << 64) if fingerprint >= 1 << 63 else fingerprint


class DeviceFlatBatch:
    """The graphs of a batch of states encoded on the device: what a ``FlatBatch`` is, with the arrays in CUDA memory as
    torch tensors. ``FlatRelationEncoder.encode`` returns it for rows on the device. The array names, shapes and dtypes are
    those of ``FlatBatch``; an array that the schema does not store raises ``AttributeError``. Encoded with ``capacities``,
    the variable-size arrays have the capacities' sizes and the true sizes are in ``device_sizes`` (a tensor: reading it
    on the host waits for the device); ``sizes`` reads it. ``entity_names`` and ``describe`` of the encoder copy only the requested graph
    to the host (and wait for the device). ``action_rows`` are the labels of the expansion that ``encode(actions=True)``
    encoded."""

    _action_rows: Any = None

    def __init__(self, encoder: Any, arrays: dict[str, Any], exact: bool):
        layout = layout_of(encoder)
        self._encoder = encoder
        self._device_graphs = None
        self._schema = layout.schema
        self._fingerprint = layout.fingerprint
        self._table_fingerprint = encoder.table_fingerprint
        self._options = layout.options
        self._layout = layout
        self._arrays = {name: arrays[name] for name in _ARRAYS if layout.present(name)}
        for name in layout.collection_arrays():
            self._arrays[name] = arrays[name]
        self._sizes = None if exact else arrays["sizes"]
        self._size_words = arrays.get("_size_words")
        self._static_sizes = arrays["static_sizes"]
        self._graphs = self._arrays["task_ids"].shape[0]
        self._entity_capacity = arrays.get("_entity_capacity")

    @property
    def nbytes_by_array(self) -> dict[str, int]:
        """Output array names and payload bytes, including unused capacity and device counters. Reads only host
        metadata: no device wait, tensor export or device allocation. Excludes inputs, schema and scratch."""
        arrays = dict(self._arrays)
        for name, value in (("device_sizes", self._sizes), ("device_static_sizes", self.device_static_sizes),
                            ("device_graphs", self._device_graphs)):
            if value is not None:
                arrays[name] = value
        return {name: int(value.nbytes) for name, value in arrays.items()}

    @property
    def nbytes(self) -> int:
        """The sum of ``nbytes_by_array``; includes unused capacity, excludes allocator overhead. Does not wait."""
        return sum(self.nbytes_by_array.values())

    @property
    def device_static_sizes(self) -> Optional[Any]:
        """The device counts [instances, tuples, args] of the shared static blocks, or None."""
        return self._static_sizes if self._layout.shared else None

    @property
    def action_rows(self) -> Optional[Any]:
        """The expansion rows that the action entities of a batch of ``encode(actions=True)`` stand for
        (``mymyr.rl.ActionRows``: their labels, offsets and status, without successor rows), or None for any
        other batch. ``mymyr.encoding.action_rows(batch)`` gives the row of each target."""
        return self._action_rows

    @property
    def device(self) -> Any:
        """The ``torch.device`` of the arrays."""
        return self._arrays["task_ids"].device

    @property
    def num_graphs(self) -> int:
        """The number of graphs (states) in the batch."""
        if self._device_graphs is None:
            return self._graphs
        host_wait("DeviceFlatBatch.num_graphs", "device_graphs", self._device_graphs)
        return int(self._device_graphs.item())

    @property
    def device_graphs(self) -> Any:
        """A device count for a dynamically sized stream batch; None for an ordinary row batch."""
        return self._device_graphs

    @property
    def num_relations(self) -> int:
        """The number of relations of the schema the batch was encoded with."""
        return self._layout.relations  # not the schema's property, a native call that torch.compile does not trace

    @property
    def schema(self) -> Any:
        """The EncodingSchema the batch was encoded for."""
        return self._schema

    @property
    def implicit_entities(self) -> bool:
        """True if the batch has no entity_role and entity_ref (see ``FlatBatch.implicit_entities``)."""
        return not self._layout.entity_arrays  # as in num_relations

    @property
    def device_sizes(self) -> Optional[Any]:
        """After an encoding with capacities: int64 [6] with entities, tuples, args, targets, history steps and overflow
        flags (1: a capacity, 2: the index type, 4: an invalid row), then the entities of each collection of a
        definition. Numeric batches append the numeric value count. Reading the tensor on the host waits; None for
        exact calls."""
        return self._sizes

    @property
    def sizes(self) -> Optional[dict[str, Any]]:
        """After an encoding with capacities: the true entities, tuples, args and targets of the batch (and history steps, for
        a schema with history), and whether it overflowed
        (``overflow``: the batch is all zero) because of the capacities (``capacity_overflow``), the index type
        (``index_overflow``) or an invalid row (``invalid_input``: a task id outside the table, a row or goal mask
        narrower than its instance, an atom bit its instance has no slot for); None otherwise. It reads
        ``device_sizes`` on the host, which waits for the device."""
        if self._sizes is None:
            return None
        host_wait("DeviceFlatBatch.sizes", "device_sizes", self._sizes)
        collections = self._layout.collections
        words = self._sizes
        if self._layout.shared:
            words = _torch().cat((words, self._static_sizes))  # one transfer for both counts
        words = words.tolist()
        # the base words, each collection's (by position: a collection may take the name of a size word), the numeric
        # count, then the static blocks' sizes
        values = dict(zip(_SIZE_FIELDS, words, strict=False))
        at = len(_SIZE_FIELDS) + len(collections)
        if self._layout.numeric:
            values["numeric"] = words[at]
            at += 1
        if self._layout.shared:
            values.update(zip(("static_instances", "static_tuples", "static_args"), words[at:], strict=True))
        if self._layout.custom:  # each collection by name, as a host batch's sizes (an empty dict for none)
            values["collections"] = {c.name: words[len(_SIZE_FIELDS) + k] for k, c in enumerate(collections)}
        if not self._layout.history:
            del values["history"]  # a schema without history has the keys of a batch without it
        flags = values["overflow"]
        values["overflow"] = flags != 0
        values["capacity_overflow"] = bool(flags & _OVERFLOW_CAPACITY)
        values["index_overflow"] = bool(flags & _OVERFLOW_INDEX)
        values["invalid_input"] = bool(flags & _OVERFLOW_INPUT)
        return values

    def as_dict(self, framework: Optional[str] = None) -> dict[str, Any]:
        """The scalars (version, num_graphs, num_relations, layout, index_dtype, schema_fingerprint, table_fingerprint,
        statics) and the arrays of the batch. framework: ``"torch"`` or ``"dlpack"`` (default; the tensors, which speak DLPack) or ``"numpy"``
        (copies to the host and waits for the device). A batch of a custom schema is version 2 and adds ``sizes``:
        uint64 [6 + collections], the words of ``device_sizes`` without the numeric count."""
        scalars = {
            "version": 2 if self._layout.custom else 1,
            "num_graphs": self.num_graphs,
            "num_relations": self.num_relations,
            "layout": 1 if self._options["layout"] == "relation" else 0,
            "index_dtype": 1 if self._options["index_dtype"] == "int64" else 0,
            "schema_fingerprint": _signed(self._fingerprint),
            "table_fingerprint": _signed(self._table_fingerprint),
            "statics": int(self._layout.shared),
        }
        if self._layout.numeric:
            scalars["numeric_dtype"] = int(self._layout.numeric_dtype == "float64")
            scalars["numeric_relations"] = self._layout.numeric_relations
        if self._layout.simple:
            scalars["simple_node_labels"] = len(self._schema.simple_label_names)
            scalars["simple_edge_labels"] = len(self._schema.simple_edge_label_names)
        arrays = self._arrays
        if self._device_graphs is not None:
            extents = self._layout.live(scalars["num_graphs"], self.sizes)
            arrays = {name: value[:, : extents[name]] if name == "edge_index" else value[: extents[name]]
                      for name, value in arrays.items()}
        if self._layout.custom:
            torch = _torch()
            if self._sizes is not None:
                words = self._sizes[: 6 + len(self._layout.collections)]
            else:  # filled word by word: a copy of a host array would wait for the device
                words = torch.empty(len(self._size_words), dtype=torch.int64, device=self.device)
                for word, value in zip(words, self._size_words, strict=True):
                    word.fill_(value)
            arrays = {**arrays, "sizes": words.view(torch.uint64)}
        name = "torch" if framework is None else framework
        if name in ("torch", "pytorch", "dlpack", "array_api"):
            return {**scalars, **arrays}
        if name in ("numpy", "np"):
            torch = _torch()
            host_wait("DeviceFlatBatch.as_dict", "the arrays, for NumPy", self.task_ids)
            if self.device.type == "cuda":  # (a call's batch of CPU tensors is complete)
                torch.cuda.current_stream(self.device).synchronize()
            return {**scalars, **{key: t.cpu().numpy() for key, t in arrays.items()}}
        raise _error(f"a device batch exports to 'torch', 'dlpack' or 'numpy', not {framework!r}")

    def relation(self, relation: Any) -> Any:
        """The tuples of one relation (a RelationHandle of the schema's definition or a relation name): a
        ``mymyr.encoding.RelationView`` of the batch's device arrays, without a copy; its ``decode()`` copies the tuples
        to the host."""
        from mymyr.encoding._spec import RelationView

        try:
            relation_id = self._encoder.relation_id(relation)
        except KeyError:
            raise _error(f"the schema has no relation {relation!r}") from None
        return RelationView(self, relation_id, self._encoder.relation_names[relation_id],
                            int(self._encoder.relation_arities[relation_id]))

    def nodes(self, nodes: Any) -> Any:
        """The nodes of one declared set of the schema's definition (a NodeSet or its name): a
        ``mymyr.encoding.NodeSetView`` of the batch's device arrays, without a copy."""
        from mymyr.encoding._spec import NodeSetView

        if not self._layout.collections:
            raise _error("the batch's schema has no collections")
        k = definition_index(self._encoder, nodes, True)
        c = self._layout.collections[k]
        return NodeSetView(self, k, c.name, c.fields, c.arrays)

    def __getattr__(self, name: str) -> Any:
        if name in _ARRAYS:
            raise AttributeError(f"mymyr: encoding: this batch has no {name}")
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    @classmethod
    def from_arrays(cls, encoder: Any, arrays: Any, exact: bool = False, *,
                    entity_capacity: Optional[int] = None) -> "DeviceFlatBatch":
        """The batch of the outputs of ``torch.ops.mymyr.encode_flat``: a tuple of its 29 tensors (the arrays in the
        order of ``mymyr.encoding.DeviceFlatBatch.array_names``, sizes last), for ``encoder``.
        Supply ``entity_capacity`` for per-entity metadata when the entity arrays are implicit: their omitted tensors
        do not retain the entity extent. This is a Python integer and does not read device counters.
        """
        if len(arrays) != len(_OUTPUTS):
            raise _error(f"expected the {len(_OUTPUTS)} outputs of encode_flat, got {len(arrays)}")
        columns = dict(zip(_OUTPUTS, arrays, strict=True))
        columns["_entity_capacity"] = entity_capacity
        return cls(encoder, columns, exact)

    array_names = _OUTPUTS

    @staticmethod
    def _template(encoder: Any) -> tuple:
        """What every capacity batch of ``encoder`` shares, for :meth:`_of`."""
        layout = layout_of(encoder)
        present = tuple((k, name) for k, name in enumerate(_ARRAYS) if layout.present(name))
        return (encoder, layout.schema, layout.fingerprint, encoder.table_fingerprint, layout.options, layout, present)

    @classmethod
    def _of(cls, template: tuple, outputs: Any, entity_capacity: Optional[int] = None) -> "DeviceFlatBatch":
        """The capacity batch of the outputs of ``encode_flat`` (in ``array_names`` order) for a :meth:`_template`,
        made with attribute writes only (so that torch.compile traces it without a break)."""
        batch = object.__new__(cls)
        batch._encoder, batch._schema, batch._fingerprint, batch._table_fingerprint, batch._options, batch._layout = (
            template[:6]
        )
        batch._device_graphs = None
        batch._arrays = {name: outputs[k] for k, name in template[6]}
        batch._static_sizes = outputs[len(_ARRAYS)]
        batch._sizes = outputs[len(_ARRAYS) + 1]
        batch._size_words = None
        batch._graphs = outputs[0].shape[0]
        batch._entity_capacity = entity_capacity
        return batch

    @classmethod
    def from_call(cls, encoder: Any, outputs: Any, entity_capacity: Optional[int] = None,
                  live: Any = None) -> "DeviceFlatBatch":
        """The capacity batch of the results of ``torch.ops.mymyr.encode_flat_v2`` (``encoder``'s call signature, in
        its order; on CPU or CUDA tensors). ``entity_capacity``: the call's entity capacity; ``live``: the live rows
        the call was given (int64 [1]). ``device_graphs`` is the rows the call encoded: ``live`` clamped to
        [0, rows], as the call clamps it (a negative count encodes no rows, one past the rows all of them)."""
        return cls._of_call(cls._call_template(encoder), outputs, entity_capacity, live)

    @staticmethod
    def _call_template(encoder: Any) -> tuple:
        """What every call batch of ``encoder`` shares, for :meth:`_of_call`."""
        names = tuple(r["name"] for r in encoder.signature["results"])
        return (*DeviceFlatBatch._template(encoder)[:6], names)

    @classmethod
    def _of_call(cls, template: tuple, outputs: Any, entity_capacity: Optional[int] = None,
                 live: Any = None) -> "DeviceFlatBatch":
        """The batch of the results of a call for a :meth:`_call_template`, made with attribute writes only (so
        that torch.compile traces it without a break)."""
        names = template[6]
        if len(outputs) != len(names):
            raise _error(f"the call of the encoder returns {len(names)} results, not {len(outputs)}")
        batch = object.__new__(cls)
        batch._encoder, batch._schema, batch._fingerprint, batch._table_fingerprint, batch._options, batch._layout = (
            template[:6]
        )
        batch._arrays = dict(zip(names[:-1], outputs[:-1]))
        graphs = batch._arrays["task_ids"].shape[0]
        # the rows the call encoded: the count clamped to [0, rows]
        batch._device_graphs = None if live is None else live.clamp(0, graphs)
        batch._static_sizes = None
        batch._sizes = outputs[-1]
        batch._size_words = None
        batch._graphs = graphs
        batch._entity_capacity = entity_capacity
        return batch


def size_width(encoder: Any) -> int:
    """The number of size words of a batch of ``encoder`` (``DeviceFlatBatch.device_sizes``)."""
    collections = len(encoder.signature["collections"]) if encoder.custom else 0
    return len(_SIZE_FIELDS) + collections + ("numeric" in encoder.relation_lanes)


def size_words(batch: Any) -> Any:
    """The size words of a batch encoded with capacities as an int64 tensor: a device batch's ``device_sizes``, and the
    same words of a host batch's ``sizes`` on the CPU."""
    if isinstance(batch, DeviceFlatBatch):
        return batch.device_sizes
    sizes = batch.sizes
    flags = ((_OVERFLOW_CAPACITY if sizes["capacity_overflow"] else 0)
             | (_OVERFLOW_INDEX if sizes["index_overflow"] else 0) | (_OVERFLOW_INPUT if sizes["invalid_input"] else 0))
    words = [*(sizes.get(name, 0) for name in _SIZE_FIELDS[:-1]), flags, *sizes.get("collections", {}).values()]
    if "numeric" in sizes:
        words.append(sizes["numeric"])
    return _torch().tensor(words, dtype=_torch().int64)


def _array_property(name: str) -> property:
    def get(self: DeviceFlatBatch) -> Any:
        try:
            return self._arrays[name]
        except KeyError:
            raise AttributeError(f"mymyr: encoding: this batch has no {name}") from None

    return property(get, doc=getattr(FlatBatch, name).__doc__)


for _name in _ARRAYS:
    setattr(DeviceFlatBatch, _name, _array_property(_name))
del _name


class DeviceFlatStream:
    """A fixed-capacity ring of CUDA rows, task ids and optional goal masks, derived words, subgoal layers, action rows
    and history steps.

    The ring is bound to the current torch stream at construction. Append and capacity flush may be captured;
    keep the stream, inputs, returned batches and this ring alive through the last replay. Append copies all rows
    or sets the sticky device overflow flag without changing the ring. ``clear`` clears that flag. The mutable
    stream remains host-only. With ``constant_literals``, each row holds up to that many constant literals of its goal
    and, with ``subgoals``, of its layers: appended goals and layers may carry them (``GoalMasks.constants``,
    ``LayerMasks.constants``, at most that many per row; under capture a CUDA array).

    With ``subgoals`` (a schema with ``max_goal_level``), each row holds that many subgoal layers, over the derived
    slots too with ``derived_subgoals``. Appended rows give theirs as ``encode`` takes them (``subgoals=``), with at
    most as many layers and masks as wide as the table's words; the layers a row is not given are empty.

    With ``actions`` (a schema with action relations), the ring holds up to that many expansion rows of all the rows it
    holds together, and every append gives the expansion of its rows as ``encode`` takes it on a device (``actions=``:
    an ``rl.Expansion``, an ``rl.ActionRows``, the labels of an environment's observation). A flush encodes them as one
    expansion, so that the ``entity_ref`` of an action entity is its action's canonical successor index, whatever the
    append. An append whose expansion rows do not fit, or whose expansion overflowed its own capacity (``status`` bit
    0), sets the sticky overflow flag; one with an invalid row (bit 1) makes the flush that encodes it
    ``invalid_input``.

    With ``history`` (a schema with history), each row holds up to that many history steps: their literal masks over
    the fluent slots (unless ``history_literals`` is False, for steps of actions alone), over the derived slots with
    ``history_derived``, their dt, the row's valid steps and, with the schema's ``history_actions``, their actions.
    Appended rows give theirs as ``encode`` takes them (``history=``), with at most that many steps, masks as wide as
    the table's words and bindings as wide as its largest action arity; a row appended without history has none.

    The ring of an encoder that compares the goals with a previous state (``reads_previous``) holds the state before
    each row, and with ``derived`` its derived words too; every append gives them as ``encode`` takes them
    (``previous=``, ``previous_derived=``). Without ``derived`` a flush evaluates the derived words of both.

    The ring of an encoder whose definition reads the states that the actions lead to holds those of its expansion rows
    too, with ``derived`` their derived words as well; every append gives them with its expansion (``succ`` and, for a
    ring with derived words, ``derived`` of ``mymyr.rl.expand``).

    With a custom schema whose definition has inputs, each row also holds their values: ``input_shapes`` gives the
    most rows that a graph has in each input of rows (by handle or name). Appended rows give their inputs as ``encode``
    takes them (``inputs=``); the ring keeps each row's state words and the rows of its inputs in logical order (a
    RowRing's too, with their serial numbers ``first`` where columns refer to them, and rows given without padding), so
    that a flush gives the batch that encoding the rows with their inputs gives. With ``derived`` it also holds the
    derived words of the columns of states, which every append then gives. An optional input that an append does not
    give is empty in its rows. A flush takes the capacities of the definition's collections
    (``capacities['collections']``).
    """

    def __init__(self, encoder: Any, capacity: int, *, device: Any = None, goals: bool = False,
                 derived: bool = False, derived_goals: bool = False, constant_literals: int = 0, history: int = 0,
                 history_literals: bool = True, history_derived: bool = False, input_shapes: Any = None,
                 subgoals: bool = False, derived_subgoals: bool = False, actions: int = 0):
        torch = _torch()
        from mymyr import rl
        from mymyr.rl.torch._ops import _stream

        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            raise _error("a device stream needs a positive integer capacity")
        if derived_goals and not goals:
            raise _error("derived goal masks need fluent goal masks")
        if isinstance(constant_literals, bool) or not isinstance(constant_literals, int) or constant_literals < 0:
            raise _error(f"constant_literals must be an int of at least 0, got {constant_literals!r}")
        if constant_literals and not (goals or subgoals):
            raise _error("constant literals need goal masks or subgoal layers")
        if derived_subgoals and not subgoals:
            raise _error("derived subgoal masks need subgoal layers")
        if isinstance(actions, bool) or not isinstance(actions, int) or not 0 <= actions <= 0x7fffffff:
            raise _error("actions must be an int in [0, 2**31 - 1] (the expansion rows the ring holds), got "
                         f"{actions!r}")
        if isinstance(history, bool) or not isinstance(history, int) or history < 0:
            raise _error(f"history must be an int of at least 0 (the steps a row holds), got {history!r}")
        options = encoder.options
        if subgoals and not options["max_goal_level"]:
            raise _error("subgoal layers need a schema with subgoal levels (max_goal_level)")
        if actions and not encoder.reads_actions:
            raise _error("actions are given, but the schema has no action relations")
        if history and not options["history"]:
            raise _error("history steps need a schema with history (history=True)")
        if history and not history_literals and not options["history_actions"]:
            raise _error("history steps without literals need the schema's history_actions")
        if history_derived and not (history and history_literals):
            raise _error("derived history masks need history steps with literals")
        self.encoder, self.capacity = encoder, capacity
        self.device = torch.device("cuda", _device_index(torch, device))
        self._stream = torch.cuda.current_stream(self.device)
        self._stream_ptr = _stream(self.device)
        if torch.cuda.is_current_stream_capturing():
            raise _error("construct the device stream outside capture")
        table = rl.as_table(encoder.table)
        _native().check_stream_schema(encoder)
        self._native = _device_encoder(encoder, self.device.index)
        # Acquiring the immutable context before capture is independent of the scratch allocation.
        self._native.scratch_bytes(self._stream_ptr, capacity)
        self.device_status = torch.zeros(3, dtype=torch.int64, device=self.device)
        self._states = torch.empty((capacity, table.words + table.numeric_words), dtype=torch.int64, device=self.device)
        self._ids = torch.empty(capacity, dtype=torch.int32, device=self.device)
        self._derived = torch.empty((capacity, table.derived_words), dtype=torch.int64, device=self.device) if derived else None
        self._previous = torch.empty_like(self._states) if encoder.reads_previous else None
        self._previous_derived = torch.empty_like(self._derived) if derived and encoder.reads_previous else None
        self._goals = None
        if goals:
            self._goals = tuple(torch.empty((capacity, table.words), dtype=torch.int64, device=self.device) for _ in range(2))
            if derived_goals:
                self._goals += tuple(torch.empty((capacity, table.derived_words), dtype=torch.int64, device=self.device) for _ in range(2))
            self._goals = self._constant_column(torch, self._goals, constant_literals)
        self.subgoal_layers = options["max_goal_level"] if subgoals else 0
        self._subgoals = None
        if subgoals:
            pairs = [table.words] * 2 + ([table.derived_words] * 2 if derived_subgoals and table.derived_words else [])
            self._subgoals = self._constant_column(torch, tuple(
                torch.empty((capacity, self.subgoal_layers, words), dtype=torch.int64, device=self.device)
                for words in pairs), constant_literals)
        self._actions = None
        if actions:
            # offsets (of the live rows, from 0), schema, binding, canonical index
            ints = dict(dtype=torch.int32, device=self.device)
            self._actions = (torch.zeros(capacity + 1, **ints), torch.empty(actions, **ints),
                             torch.empty((actions, table.label_width), **ints), torch.empty(actions, **ints))
        self.history_steps = history
        self._history = None
        if history:
            steps = (capacity, history)
            masks = [None] * 4
            if history_literals:
                masks[:2] = (torch.zeros((*steps, table.words), dtype=torch.int64, device=self.device) for _ in range(2))
                if history_derived and table.derived_words:
                    masks[2:] = (torch.zeros((*steps, table.derived_words), dtype=torch.int64, device=self.device)
                                 for _ in range(2))
            dt = torch.zeros(steps, dtype=torch.int32, device=self.device)
            count = torch.zeros(capacity, dtype=torch.int32, device=self.device)
            if options["history_actions"]:
                schema = torch.full(steps, -1, dtype=torch.int32, device=self.device)
                binding = torch.full((*steps, table.label_width), -1, dtype=torch.int32, device=self.device)
                self._history = (*masks[:2], dt, count, *masks[2:], schema, binding)
            else:
                self._history = (*masks[:2], dt, count, *(masks[2:] if masks[2] is not None else ()))
        self._rows = _Rows(torch, self._states, self._ids, self._derived, self._goals, self._subgoals, self._history,
                           self._previous, self._previous_derived)
        if self._actions is not None:
            offsets, schema, binding, index = self._actions
            self._rows.fields[_ROW_ACTIONS:_ROW_HORIZON] = [offsets.data_ptr(), schema.data_ptr(), binding.data_ptr(),
                                                            0, actions, table.label_width, 0, index.data_ptr()]
        self._layout = layout_of(encoder)
        self._after = None
        if actions and self._layout.reads_after:
            # the states that the expansion rows lead to, with their derived words in a ring that holds those
            words = dict(dtype=torch.int64, device=self.device)
            derived_words = table.derived_words if derived else 0
            self._after = (torch.empty((actions, table.words), **words),
                           torch.empty((actions, derived_words), **words) if derived_words else None)
            succ, succ_derived = self._after
            self._rows.fields[_ROW_AFTER:_ROW_FIELDS] = [
                succ.data_ptr(), table.words, table.words,
                0 if succ_derived is None else succ_derived.data_ptr(), derived_words]
        self._inputs = (_InputRing(torch, encoder, self._layout, capacity,
                                   _input_extents(self._layout, input_shapes, encoder), self.device, derived)
                        if self._layout.inputs else None)
        if input_shapes and not self._layout.inputs:
            raise _error("input_shapes are given, but the schema binds no relation definition with inputs")

    def _constant_column(self, torch: Any, masks: tuple, literals: int) -> tuple:
        """The masks of a ring with room for ``literals`` constant literals per row."""
        if not literals:
            return masks
        from mymyr._core._encoding import _constant_width

        masks = _ConstantMasks(masks)
        masks.constants = torch.full((self.capacity, literals, _constant_width(self.encoder)), -1, dtype=torch.int32,
                                     device=self.device)
        return masks

    def _check_stream(self) -> None:
        from mymyr.rl.torch._ops import _stream
        if _stream(self.device) != self._stream_ptr:
            raise _error("use the device stream on the torch stream that constructed it")

    @property
    def device_overflow(self) -> Any:
        """A device int64 scalar view; nonzero means an append did not fit. Reading it on the host waits."""
        return self.device_status[2]

    def __len__(self) -> int:
        """The number of live rows; waits for the device and cannot be read during capture."""
        self._check_stream()
        host_wait("len(DeviceFlatStream)", "device_status")
        return int(self.device_status[1].item())

    def append(self, states: Any, task_ids: Any = None, *, derived: Any = None, goals: Any = None,
               history: Any = None, inputs: Any = None, subgoals: Any = None, actions: Any = None,
               previous: Any = None, previous_derived: Any = None) -> None:
        """Copy CUDA rows into the ring. Widths and optional inputs match the columns chosen at construction;
        ``history`` and ``subgoals`` take the forms of ``encode`` with at most the ring's steps and layers (none: the
        rows have no steps, their layers are empty); ``inputs`` the inputs of a custom schema's definition, as
        ``encode`` takes them (without rows, none is needed); ``actions`` the expansion of the rows, which every
        append to a ring with action rows gives; ``previous`` and ``previous_derived`` the state before each row, for an
        encoder that ``reads_previous``."""
        torch = _torch()
        self._check_stream()
        keep: list = []
        states = _cuda_tensor(torch, states, "states", keep)
        ids = None if task_ids is None else _cuda_tensor(torch, task_ids, "task_ids", keep)
        d = None if derived is None else _cuda_tensor(torch, derived, "derived", keep)
        g = _cuda_tuple(torch, goals, "goals", keep)
        h = _cuda_tuple(torch, history, "history", keep)
        sub = _cuda_tuple(torch, subgoals, "subgoals", keep)
        if h is not None and self._history is None:
            raise _error("the device ring holds no history steps: construct it with history=<steps>")
        if sub is not None and self._subgoals is None:
            raise _error("the device ring holds no subgoal layers: construct it with subgoals=True")
        if (actions is None) != (self._actions is None):
            raise _error("the device ring holds no expansion rows: construct it with actions=<rows>"
                         if self._actions is None else
                         "the device ring holds the expansion rows of its states: every append gives them (actions=)")
        _need_previous(self.encoder, previous is not None, previous_derived is not None)
        before, before_derived = (None if x is None else _cuda_tensor(torch, x, name, keep)
                                  for x, name in ((previous, "previous"), (previous_derived, "previous_derived")))
        rows = _Rows(torch, states, ids, d, g, sub, h, before, before_derived)
        if rows.device != self.device:
            raise _error("appended rows and the device ring must be on the same device")
        if actions is not None:
            from mymyr.encoding._device_horizon import bind_actions

            bind_actions(self.encoder, rows, actions)
        if rows.history_layers > self.history_steps:
            raise _error(f"the appended rows have {rows.history_layers} history steps, the device ring holds at most "
                         f"{self.history_steps}")
        if inputs is not None and self._inputs is None:
            raise _error("inputs are given, but the schema binds no relation definition with inputs")
        given = None
        if self._inputs is not None:
            # an append without rows reads no input
            given = _input_tensors(torch, self._layout, _input_list(self.encoder, inputs, rows.graphs > 0),
                                   rows.graphs, self.device, keep)
        if not rows.graphs:
            return
        narrow = None
        if given is not None:
            at, fits, narrow = self._inputs.append(torch, self._layout, given, self.device_status, rows.graphs, ids)
        self._native.append(self._stream_ptr, rows.fields, self._rows.fields, self.device_status.data_ptr())
        if narrow is not None:
            # a row whose state words input is narrower than its instance is invalid, as encode finds it: its task id
            # in the ring becomes -1
            self._ids[at] = torch.where(fits & narrow, torch.full_like(self._ids[at], -1), self._ids[at])
        for tensor in rows.tensors:
            tensor.record_stream(self._stream)
        if keep:
            _retain(torch, keep, self.device)

    def clear(self) -> None:
        """Empty the ring and clear its sticky overflow flag, in stream order."""
        self._check_stream()
        self._native.clear(self._stream_ptr, self.device_status.data_ptr(), self.capacity)

    def flush(self, *, capacities: dict[str, int]) -> DeviceFlatBatch:
        """Encode all live rows once and empty the ring, without a host wait.

        Graph capacity covers the entire ring. Arrays are allocated at capacity; ``device_graphs`` gives the live
        graph count. ``num_graphs`` and exporting a compact dictionary read counts on the host and wait. Direct
        tensor properties retain their capacities: per-graph entries past the live graphs are zero, variable entries
        past the sizes are left unwritten.
        """
        torch = _torch()
        self._check_stream()
        layout = layout_of(self.encoder)
        caps = _capacities(capacities, layout)
        if caps[0] < self.capacity:
            raise _error("flush graph capacity must cover the entire device ring")
        result, scratch = _flush_rows(torch, self._native, self._stream_ptr, self._rows, self.device_status,
                                      self.encoder, self.capacity, caps, self.device, self._rows.derived_given,
                                      inputs=None if self._inputs is None else
                                      _input_pointers(self._layout, self._inputs.views()),
                                      collections=_collection_capacities(capacities, layout, self.encoder))
        result._keepalive = (self, scratch)
        return result


def _flush_rows(torch: Any, native: Any, stream: int, rows: "_Rows", status: Any, encoder: Any, capacity: int,
                caps: tuple, device: Any, derived: bool, zero_unused: bool = False, inputs: Optional[list] = None,
                collections: tuple = ()) -> tuple[DeviceFlatBatch, Any]:
    """Encodes the live rows of a ring (``rows``, with its int64 [3] ``status``: first row, live count, dropped rows)
    into a batch of the graph capacity ``capacity`` and the capacities ``caps`` (of ``_capacities``), with the private
    relation storage of a Simple-only fill, and empties the ring, on ``stream`` without a host wait. ``derived``: the
    rows carry their derived words (and those of their previous states). ``zero_unused`` also zeroes the variable arrays
    past their sizes. Returns the batch (its ``device_graphs`` the live count) and the scratch, which must live as long
    as the batch. ``inputs``: the native arrays of the ring's inputs of a definition (_input_pointers), ``collections``
    the capacities of its collections."""
    layout = layout_of(encoder)
    out = _outputs(torch, layout.specs(torch, capacity, *caps[1:5], numeric=caps[5], static_instances=caps[6],
                                       static_args=caps[7], collections=collections), device)
    _relation_scratch(torch, out, layout, capacity, caps[2], device)
    graphs = torch.empty(1, dtype=torch.int64, device=device)
    scratch = _scratch(torch, native, stream, capacity, device, derived, layout, rows.fields, inputs)
    native.flush(stream, rows.fields, status.data_ptr(), _pointers(out), [capacity, *caps[1:], *collections],
                 graphs.data_ptr(), scratch.data_ptr(), scratch.numel(), zero_unused=zero_unused, inputs=inputs or [],
                 collections=_collection_pointers(out, layout) if layout.collections else [])
    batch = DeviceFlatBatch(encoder, out, exact=False)
    batch._entity_capacity = caps[1]
    batch._device_graphs = graphs
    return batch, scratch


class DeviceCollator:
    """A prepared list of CUDA batches for repeated or captured rollout collation.

    Construct outside capture on the stream that will encode the batches. The batch tensors keep their addresses;
    values may be updated in stream order before each encode, with graph counts and array shapes fixed.
    Capacity calls allocate output and scratch through
    torch, including its CUDA graph pool. Keep this object and the returned batch alive through the final replay.
    """

    def __init__(self, batches: Any):
        batches = list(batches)
        if not batches or not all(isinstance(batch, DeviceFlatBatch) for batch in batches):
            raise _error("a DeviceCollator needs at least one device batch")
        torch = _torch()
        first = batches[0]
        for batch in batches:
            if batch.device != first.device:
                raise _error("collate received mixed CUDA devices")
            for option in ("layout", "index_dtype", "statics"):
                if batch._options.get(option, "repeat") != first._options.get(option, "repeat"):
                    raise _error(f"collate received mixed {option}")
            if batch._layout.numeric_relations != first._layout.numeric_relations:
                raise _error("collate received mixed numeric_relations")
            if batch._layout.numeric and batch._layout.numeric_dtype != first._layout.numeric_dtype:
                raise _error("collate received mixed numeric_dtype")
            if batch._fingerprint != first._fingerprint:
                raise _error("collate received mixed schemas")
            if batch._table_fingerprint != first._table_fingerprint:
                raise _error("collate received batches of different tables: their task ids name different instances")
        if torch.cuda.is_current_stream_capturing():
            raise _error("prepare a DeviceCollator outside capture for captured collation")
        from mymyr._core._encoding import DeviceCollator as NativeCollator
        from mymyr.rl.torch._ops import _stream

        encoder = first._encoder
        # Keep capacity storage: empty live views have null data pointers.
        arrays = [batch._arrays.copy() for batch in batches]
        inputs = [_pointers({**a, "sizes": batch._sizes, "static_sizes": batch._static_sizes})
                  for a, batch in zip(arrays, batches, strict=True)]
        counts = [batch.num_graphs for batch in batches]
        encoders = [batch._encoder for batch in batches]
        shapes = [[count, batch.static_task_ids.numel() if batch._layout.shared else 0,
                   batch.static_args.numel() if batch._layout.shared else 0]
                  for count, batch in zip(counts, batches, strict=True)]
        collections = [_collection_pointers(a, batch._layout) if batch._layout.collections else []
                       for a, batch in zip(arrays, batches, strict=True)]
        native = NativeCollator(encoders, first.device.index, _stream(first.device), inputs, shapes, collections)
        self._prepared = (torch, first, encoder, native, arrays, batches, counts)
        self._stream = _stream(first.device)

    def encode(self, *, capacities: Any = None) -> DeviceFlatBatch:
        """Concatenate the prepared graphs; a capacity call never waits and is capturable."""
        from mymyr.rl.torch._ops import _stream
        torch, first, encoder, native, arrays, batches, counts = self._prepared
        if _stream(first.device) != self._stream:
            raise _error("use the collator on the torch stream that constructed it")
        scratch = torch.empty(native.scratch_bytes, dtype=torch.uint8, device=first.device)
        layout = layout_of(encoder)
        graphs = sum(counts)
        out: dict[str, Any] = {}
        caps = None if capacities is None else _capacities(capacities, layout)
        if caps is None:
            def allocate(entities: int, tuples: int, args: int, targets: int, history: int, numeric: int, flags: int,
                         static_instances: int, static_tuples: int, static_args: int,
                         collection_entities: list[int]) -> list[int]:
                if flags & _OVERFLOW_INDEX:
                    raise OverflowError("mymyr: encoding: collated totals exceed the index type")
                if flags:
                    raise _error("cannot collate an overflowed batch")
                specs = layout.specs(torch, graphs, entities, args, targets, history, tuples=tuples, numeric=numeric,
                                     static_instances=static_instances, static_args=static_args,
                                     collections=tuple(collection_entities))
                out["_entity_capacity"] = entities
                if layout.custom:
                    out["_size_words"] = [entities, tuples, args, targets, history, flags, *collection_entities]
                for name, (shape, dtype) in specs.items():
                    if name != "sizes":
                        out[name] = torch.empty(shape, dtype=dtype, device=first.device)
                pointers = _pointers(out)
                if layout.collections:
                    pointers += [pointer for arrays in _collection_pointers(out, layout) for pointer in arrays]
                return pointers
            native.encode_exact(scratch.data_ptr(), scratch.numel(), allocate)
            out["sizes"] = None
        else:
            if caps[0] < graphs:
                raise _error("collated graphs exceed the output capacity")
            collections = _collection_capacities(capacities, layout, encoder)
            out = _outputs(torch, layout.specs(torch, graphs, *caps[1:5], numeric=caps[5], static_instances=caps[6],
                                               static_args=caps[7], collections=collections), first.device)
            out["_entity_capacity"] = caps[1]
            native.encode(_pointers(out), [graphs, *caps[1:], *collections], scratch.data_ptr(), scratch.numel(),
                          _collection_pointers(out, layout) if layout.collections else [])
        result = DeviceFlatBatch(encoder, out, exact=caps is None)
        result._keepalive = (native, scratch, batches, arrays)
        return result


def collate_device(batches: list[DeviceFlatBatch], capacities: Any = None) -> DeviceFlatBatch:
    """Concatenate device batches with one count/scan/fill, rebuilding offsets on the device."""
    return DeviceCollator(batches).encode(capacities=capacities)
