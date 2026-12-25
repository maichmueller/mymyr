"""Native relational encodings of states, independent of model frameworks.

FlatRelationEncoder encodes states of a Task or a one-domain rl.TaskTable into graphs: one graph per state, with the
objects as entities and, for every relation of its EncodingSchema, the tuples of the state's atoms. The result is a
FlatBatch of read-only arrays (batch.as_dict(framework) exports them to NumPy, torch, JAX or DLPack without a copy).
For a numeric task, every fluent numeric function f has a relation ``[num]f`` with a tuple for each of its ground terms
in the instance, and ``batch.numeric_values`` holds their values (``numeric_dtype``; NaN for a term without a value).

encoder.stream() and encoder.mutable_stream() collect rows over time and encode them in one call per flush
(FlatStream, FlatMutableStream); encoder.entity_names(batch, g) and encoder.describe(batch, g) name the entities and
tuples of one graph. An encoder pickles as its table and options.

The rows of an encoding can carry goals of their own, subgoal layers and a history (``encode(..., goals=...,
subgoals=..., history=...)``, also on the streams): arrays of masks over the atom slots, which ``goal_masks``,
``subgoal_masks`` and ``history_masks`` build from lists of literals and ``literal_masks`` from arrays of predicate and
object ids. ``literal_slots`` resolves literals to their slots, or to a ``LiteralKind`` of fixed truth (static, or an
atom without a slot) that the masks leave out or report as unsatisfiable (``fixed=``).

A goal or subgoal literal can be an entity of its graph and a target (``nodes=``, ``targets=``), whose ``entity_ref`` is
its literal key, the number that names it in every state of its instance. ``target_mask`` gives the targets of a kind or
part (``target_mask(batch, "goal_unsatisfied")``), ``goal_of_target`` the key of one chosen target of each graph and
``goal_masks_of`` the goal of its own that a key names; ``literal_keys`` gives the keys of literals and
``literal_text`` writes them. They take NumPy, torch and JAX arrays.

The goals are divided by whether they hold, and on request by whether that is as in the state before: the parts
``added_satisfied``, ``added_unsatisfied``, ``kept_satisfied`` and ``kept_unsatisfied`` can be named one by one for the
relations (``goal_derivations=``), the nodes and the targets (``"goal_added_satisfied"``). Such an encoder
(``encoder.reads_previous``) takes the state before each row, ``encode(..., previous=...)``.

FlatHorizonEncoder encodes horizons: a root state and the nodes below it, given as a HorizonView (node rows, offsets and
edges; ``rl.expand`` rows have this form), into one graph each with the facts of the nodes, the goal's satisfaction at
them, their deltas to the root and the action and parent edges. ``horizon(table, roots, depth)`` and
``horizon_of_space(space, roots, depth)`` build the HorizonView of states by expanding them or from a state space (nodes
merged by state, in the order they are reached; ``max_nodes`` bounds the size). FlatRootedHorizonEncoder is the
horizon encoder for rooted graphs, with the root as an encoded node, the ``_parent_`` relation and, on request, the
``_sibling_`` and ``_cousin_`` relations between nodes. FlatTransitionEncoder and FlatTransitionEffectsEncoder encode
the transitions of states (the horizons of depth one, with the successors' facts or their deltas) from the states
themselves. Streams do not encode horizons; the device encodes horizon views of any depth into torch arrays.

SimpleEncoder encodes states into homogeneous graphs with integer node and edge labels, the form that standard graph
neural networks consume: a node for each entity and for each tuple of the relational encoding and, for every position
of a tuple, an edge from its entity to the tuple's node and one back (``outputs=('relations', 'simple')`` on any
encoder gives the Simple graph next to the relation arrays). ``schema.simple_label_names`` and
``schema.simple_edge_label_names`` name the labels.

``hgraph(batch)`` views a relation-major batch as a heterogeneous graph (HGraphView): a node type per relation and one
for the entities, an edge type per relation and tuple position, the edges' entity ids a strided view of the batch's
arguments. The view copies no tuple and keeps the batch alive. Of a relation-major DeviceFlatBatch it is a
DeviceHGraphView: the same types and arrays as torch tensors on the batch's device, the edge rows strided views of the
device arguments.

``encode(..., actions=True)`` expands the rows and encodes their actions in one call. A policy chooses among the action
targets of a graph, in the order of the action relations, and an environment takes the position of an action among the
successors of its state, in the order of the table's schemas: ``action_indices`` gives the action of every target slot,
``action_of_target`` that of one chosen slot of each graph and ``target_of_action`` the slot of an action.
``action_rows`` gives the row of the expansion each target stands for, ``action_entities`` and ``action_entities_of``
the action entities themselves. ``target_graph`` names the graph of each target slot and ``tuple_columns`` the tuple,
position and relation of each argument slot (TupleColumns). These maps take NumPy, torch and JAX batches, answer in the
batch's framework on its device, and but for ``action_entities`` read nothing on the host for a device batch.
``SuiteEncoder`` encodes the rows of a task suite, one encoder and one batch per domain, with each row's place in its
batch (``SuiteBatch``). ``encode(..., capacities=..., into=batch)`` writes into the memory of an earlier batch of the
same capacities (the arrays it exported change with it). ``schema_to_dict`` and ``schema_from_dict`` serialize a
schema as options, catalog, fingerprint and version and check it when it is rebuilt over a table;
``FlatBatch.from_arrays(schema, arrays)`` reads back a batch from ``batch.as_dict()`` and checks it against the schema.
``mymyr.encoding.wl`` tells which graphs, entities and tuples of an encoding the Weisfeiler-Leman hierarchy tells apart,
after how many rounds and at which level.
``encoder.capacity_bounds(table, graphs)`` gives capacities that no batch of that many rows exceeds, per relation too
(``CapacityBounds``), computed from the instances and the schema without encoding a state.

EncodingSchema is the relation catalog of an encoding: the relations a batch holds, sorted by name, with their
arities, lanes and slot roles, and a fingerprint. It is a function of the domain and the options alone.

EncodingSpec is a relation definition: what an encoding's relations are made of, declared once from typed handles (the
facts of the encoded and of the previous state, the literals of the goal and the subgoals, the applicable actions,
inputs passed beside the states: state words, rows with columns (``spec.input.rows``) and search trees
(``spec.input.tree``), and views over them such as conjunctions of masks and pairs of rows), node sets over any of them
(``spec.entities``), relations with any number of their nodes in each tuple, also nodes that reference columns name
(``spec.relation(name, both, fact[both] + goal[both])``), and target groups (``spec.targets``). It is bound to a table
by ``FlatRelationEncoder(table, spec=spec)``. ``EncodingSpec.preset(**options)`` is the catalog of the keyword options;
declarations added to it extend that catalog into a custom schema (``schema.custom``). ``schema.relation_id(handle)``
maps a relation handle to its id, ``schema.signature`` gives the ordered operands and results of an encode call,
``call_signature(encoder, present, ...)`` those of a framework call (version 2: the operands a call passes, as the torch
op ``mymyr::encode_flat_v2`` and the XLA FFI target ``mymyr_encode_flat_v2`` take them), and ``encoder.explain()`` the
source, slots, native operator, kernel and bound of every relation and the nodes of the graphs with the relations that
carry them (Explanation). ``encoder.encode(states, task_ids, inputs={handle: arrays}, ...)`` encodes a custom schema,
with each input given by its handle or name (rows padded, ragged or in the ring layout of RowRing, a tree as a
HorizonView; ``pad_rows`` pads ragged rows for calls inside compiled functions): on the CPU for rows in host memory, and on the device for rows and inputs in CUDA memory (int32 tensors,
state words as 64-bit words; exact, with capacities, or captured into a CUDA graph). ``encoder.capacity_bounds(...,
input_shapes=...)`` bounds its batches, ``batch.relation(handle)`` and ``batch.nodes(handle)`` view a relation's tuples
and the nodes of a declared set (RelationView, NodeSetView) in the batch's own arrays, on the device for a device batch.
``mymyr.encoding.jax.encode(..., inputs=...)`` encodes a custom schema inside JAX, and ``SuiteEncoder.encode(...,
inputs=...)`` the rows of a suite with each domain's share of the inputs. Device collation concatenates the node sets of
device batches, and a device stream (``input_shapes=``) keeps the inputs of its rows.
"""

from mymyr._core._encoding import (
    EncodingSchema,
    FlatBatch,
    FlatHorizonEncoder,
    FlatMutableStream,
    FlatRelationEncoder,
    FlatRootedHorizonEncoder,
    FlatStream,
    FlatTransitionEffectsEncoder,
    FlatTransitionEncoder,
    HGraphView,
    SimpleEncoder,
    call_signature,
)
from mymyr.encoding._actions import (
    action_entities,
    action_entities_of,
    action_indices,
    action_of_target,
    action_rows,
    target_of_action,
)
from mymyr.encoding._capacity import CapacityBounds
from mymyr.encoding._device import DeviceCollator, DeviceFlatBatch, DeviceFlatStream
from mymyr.encoding._goals import goal_masks_of, goal_of_target, literal_keys, literal_text, target_mask
from mymyr.encoding._hgraph import DeviceHGraphView, hgraph
from mymyr.encoding._horizon import HorizonView, horizon, horizon_of_space
from mymyr.encoding._literals import (
    GoalMasks,
    LayerMasks,
    LiteralKind,
    goal_masks,
    history_masks,
    literal_masks,
    literal_slots,
    subgoal_masks,
)
from mymyr.encoding._metadata import (
    TupleColumns,
    entity_counts,
    entity_graph,
    entity_roles,
    object_entities,
    object_mask,
    target_graph,
    target_tuples,
    tuple_columns,
    tuple_counts,
    tuple_graph,
    tuple_relation,
)
from mymyr.encoding._names import GraphDescription
from mymyr.encoding._record import schema_from_dict, schema_to_dict
from mymyr.encoding._spec import (
    ActionFamily,
    BindingItems,
    Bindings,
    EncodingSpec,
    Ends,
    EventNames,
    EventRelations,
    Explanation,
    Facts,
    Field,
    InputRequirement,
    LiteralSource,
    NameTemplate,
    NodePlan,
    NodeRef,
    NodeSet,
    NodeSetView,
    PredicateFamily,
    RefColumn,
    RelationHandle,
    RelationPlan,
    RelationView,
    RowRef,
    RowRing,
    Rows,
    Slots,
    SpecActions,
    SpecHandle,
    SpecNodes,
    StateSource,
    StateWords,
    Tree,
    event_relations,
    pad_rows,
)
from mymyr.encoding._suite import SuiteBatch, SuiteEncoder
from mymyr.encoding import wl

__all__ = [
    "ActionFamily",
    "BindingItems",
    "Bindings",
    "CapacityBounds",
    "DeviceCollator",
    "DeviceFlatBatch",
    "DeviceFlatStream",
    "DeviceHGraphView",
    "EncodingSchema",
    "EncodingSpec",
    "Ends",
    "EventNames",
    "EventRelations",
    "Explanation",
    "Facts",
    "Field",
    "FlatBatch",
    "FlatHorizonEncoder",
    "FlatMutableStream",
    "FlatRelationEncoder",
    "FlatRootedHorizonEncoder",
    "FlatStream",
    "FlatTransitionEffectsEncoder",
    "FlatTransitionEncoder",
    "GoalMasks",
    "GraphDescription",
    "HGraphView",
    "HorizonView",
    "InputRequirement",
    "LayerMasks",
    "LiteralKind",
    "LiteralSource",
    "NameTemplate",
    "NodePlan",
    "NodeRef",
    "NodeSet",
    "NodeSetView",
    "PredicateFamily",
    "RefColumn",
    "RelationHandle",
    "RelationPlan",
    "RelationView",
    "RowRef",
    "RowRing",
    "Rows",
    "SimpleEncoder",
    "Slots",
    "SpecActions",
    "SpecHandle",
    "SpecNodes",
    "StateSource",
    "StateWords",
    "SuiteBatch",
    "SuiteEncoder",
    "Tree",
    "TupleColumns",
    "action_entities",
    "action_entities_of",
    "action_indices",
    "action_of_target",
    "action_rows",
    "call_signature",
    "collate",
    "entity_counts",
    "entity_graph",
    "entity_roles",
    "event_relations",
    "goal_masks",
    "goal_masks_of",
    "goal_of_target",
    "hgraph",
    "history_masks",
    "horizon",
    "horizon_of_space",
    "literal_keys",
    "literal_masks",
    "literal_slots",
    "literal_text",
    "object_entities",
    "object_mask",
    "schema_from_dict",
    "schema_to_dict",
    "subgoal_masks",
    "target_graph",
    "target_mask",
    "target_of_action",
    "target_tuples",
    "tuple_columns",
    "tuple_counts",
    "tuple_graph",
    "tuple_relation",
    "wl",
]


def collate(batches, *, capacities=None):
    """Concatenate encoded graphs in batch order, rebuilding offsets and shifting entity ids.

    Batches must share a table, schema, layout, index type and static representation. Empty slices are allowed;
    the list itself must contain a batch to establish the schema. Host and CUDA batches cannot be mixed.
    """
    batches = list(batches)
    if not batches:
        raise ValueError("mymyr: encoding: collate needs at least one batch")
    if all(isinstance(batch, FlatBatch) for batch in batches):
        if capacities is not None:
            raise ValueError("mymyr: encoding: host collation allocates exactly; capacities are for device batches")
        from mymyr._core._encoding import _collate
        return _collate(batches)
    if all(isinstance(batch, DeviceFlatBatch) for batch in batches):
        from mymyr.encoding._device import collate_device
        return collate_device(batches, capacities)
    raise ValueError("mymyr: encoding: collate received mixed host and device batches or an invalid batch")
