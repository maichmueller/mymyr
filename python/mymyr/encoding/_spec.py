"""Relation definitions of the flat encoder (EncodingSpec) and what an encoder does with one (Explanation).

An EncodingSpec declares what an encoding's relations are made of; FlatRelationEncoder(table, spec=spec) binds it to a
table. The definition classes are native (mymyr._core._encoding); this module adds the plain records of
``encoder.explain()``, the ring layout of an input of rows (RowRing), the inputs of a call by name (call_inputs) and the
views of a batch's relations and node sets (``batch.relation(handle)``, ``batch.nodes(handle)``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mymyr._core._encoding import (
    ActionFamily,
    BindingItems,
    Bindings,
    EncodingSpec,
    Ends,
    EventNames,
    EventRelations,
    Facts,
    Field,
    LiteralSource,
    NameTemplate,
    NodeRef,
    NodeSet,
    PredicateFamily,
    RefColumn,
    RelationHandle,
    RowRef,
    Rows,
    Slots,
    SpecActions,
    SpecHandle,
    SpecNodes,
    StateSource,
    StateWords,
    Tree,
    event_relations,
)
from mymyr._waits import to_numpy

__all__ = [
    "ActionFamily",
    "BindingItems",
    "Bindings",
    "EncodingSpec",
    "Ends",
    "EventNames",
    "EventRelations",
    "Explanation",
    "Facts",
    "Field",
    "InputRequirement",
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
    "Slots",
    "SpecActions",
    "SpecHandle",
    "SpecNodes",
    "StateSource",
    "StateWords",
    "Tree",
    "event_relations",
    "pad_rows",
]


@dataclass(frozen=True)
class RelationPlan:
    """How an encoder extracts the tuples of one relation.

    ``source`` is the definition's view (``(state.facts(on/2) - previous.facts(on/2))``, an input name,
    ``trace.pairs(0, 1)``) or, for a relation of the built-in catalog, its lane and predicate; ``slots`` names each slot
    (``object k`` of the item, ``step[left]``, or a built-in slot role); ``op`` is the native operator that extracts
    the tuples and ``kernel`` how the executor writes them for a relation of the definition (``objects1`` ...
    ``objects4``: the item's objects in column order, ``item``, ``left_right``: the two sides of a pair,
    ``projection``: the general loop over the slots, ``nodes``: a conjunction, the actions of the call, or slots that are
    nodes of literals, atoms or actions, ``empty``; empty for a built-in relation); ``bound`` the bound on
    the tuples of one graph as a formula, and ``max_tuples`` its value over the table when the table alone decides it
    (None when it depends on a call's inputs).
    """

    id: int
    name: str
    lane: str
    source: str
    slots: tuple[str, ...]
    op: str
    kernel: str
    bound: str
    max_tuples: int | None


@dataclass(frozen=True)
class NodePlan:
    """The nodes of one kind that a graph can have, and the relations that carry them.

    ``name`` is the name ``nodes`` gives them (``object``, ``goal_unsatisfied``), or for nodes that no option names
    ``auxiliary``, ``predicate``, ``history_step``, ``state``, a node set of the definition (``goal:todo`` for the nodes
    of role ``todo`` of the set ``goal``) or a target group of its event relations;
    ``source`` what they stand for; ``role`` their entry of ``schema.entity_role_names``; ``targets`` the groups of
    ``schema.target_group_names`` that list them; ``relations`` the relations whose tuples hold one, in id order;
    ``bound`` the bound on the nodes of one graph as a formula, and ``max_nodes`` its value over the table when the
    table alone decides it (None when it depends on a call's inputs; of the goal nodes the value for the graphs that
    keep their instance's goal).
    """

    name: str
    source: str
    role: str
    targets: tuple[str, ...]
    bound: str
    max_nodes: int | None
    relations: tuple[str, ...]


@dataclass(frozen=True)
class InputRequirement:
    """An input of the definition and the operands that carry it (dicts of ``schema.signature``)."""

    name: str
    kind: str
    optional: bool
    arrays: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Explanation:
    """What an encoder does with its schema over its table (``encoder.explain()``): a RelationPlan per relation in id
    order, a NodePlan per kind of node (the objects first), the inputs a call supplies by name, and the instances (of
    ``instances``) whose graphs read derived words (the evaluator runs for them unless a call passes the words).
    ``str(explanation)`` is a readable table."""

    relations: tuple[RelationPlan, ...]
    nodes: tuple[NodePlan, ...]
    inputs: tuple[InputRequirement, ...]
    derived_instances: int
    instances: int
    text: str

    def relation(self, name: str) -> RelationPlan:
        """The plan of the relation named ``name``. Raises KeyError for an unknown name."""
        for plan in self.relations:
            if plan.name == name:
                return plan
        raise KeyError(f"mymyr: encoding: no relation named {name!r}")

    def node(self, name: str) -> NodePlan:
        """The plan of the nodes named ``name``. Raises KeyError for nodes that the graphs do not have."""
        for plan in self.nodes:
            if plan.name == name:
                return plan
        raise KeyError(f"mymyr: encoding: no nodes named {name!r}: the graphs have "
                       f"{', '.join(plan.name for plan in self.nodes)}")

    def __str__(self) -> str:
        return self.text


def _explanation(record: dict[str, Any]) -> Explanation:
    return Explanation(
        relations=tuple(RelationPlan(**plan) for plan in record["relations"]),
        nodes=tuple(NodePlan(**plan) for plan in record["nodes"]),
        inputs=tuple(
            InputRequirement(item["name"], item["kind"], item["optional"], tuple(item["arrays"]))
            for item in record["inputs"]
        ),
        derived_instances=record["derived_instances"],
        instances=record["instances"],
        text=record["text"],
    )


class RowRing:
    """Rows in the ring layout, for ``encode(inputs={rows: RowRing(count, head, **columns)})``.

    ``count`` int32 [N] is the live rows of each graph (0 <= count <= K), ``head`` int32 [N] the physical slot of the
    oldest live one (0 <= head < K when K > 0), and each column an array of physical shape [N, K, ...]: the live row at
    logical position j of graph g (0 the oldest) is at slot ``(head[g] + j) % K``. Nothing is shifted when a row is
    appended: a recorder writes the new row at ``(head + count) % K`` and advances ``head`` once the window is full. The
    retained rows are the newest ``min(count, keep_last)`` of the logical window, and the entity_ref of a node set over
    the rows is the logical position, never the physical slot. ``first`` int32 [N] (optional) is the serial number of
    the oldest live row: references to the rows then hold serial numbers, so that an append changes none of them; one to
    a row that the ring has dropped names nothing. The plain form (oldest first) is the ring with ``head`` 0. A count
    outside [0, K] or a head outside [0, K) raises ValueError naming the graph and the input. Importing ``mymyr.rl.jax``
    or ``mymyr.encoding.jax`` registers it as a JAX pytree.
    """

    __slots__ = ("count", "head", "fields", "first")

    def __init__(self, count: Any, head: Any, first: Any = None, **fields: Any) -> None:
        self.count = count
        self.head = head
        self.fields = fields
        self.first = first

    def tree_flatten(self) -> tuple[tuple[Any, Any, dict[str, Any], Any], None]:
        return (self.count, self.head, self.fields, self.first), None

    @classmethod
    def tree_unflatten(cls, _: None, children: tuple[Any, Any, dict[str, Any], Any]) -> RowRing:
        count, head, fields, first = children
        return cls(count, head, first, **fields)

    def __repr__(self) -> str:
        return f"RowRing(fields={sorted(self.fields)})"


def pad_rows(rows: Any, most: int | tuple[int, int]) -> dict[str, Any]:
    """The padded form of rows without padding, for a call that takes no other: one inside a compiled function.

    ``rows`` is the ragged form of an input, ``{"offsets": offsets, "<column>": array, ...}``, of NumPy, torch or JAX
    arrays, and the result ``{"count": count, "<column>": array, ...}`` has the columns ``[G, most, ...]`` in the same
    framework and on the same device, zero past the rows of a graph, for every form that a column takes. ``rows`` may be
    a HorizonView too: the result is then the ``{"nodes": ..., "edges": ...}`` of a tree, and ``most`` a pair (nodes,
    edges) or an int for both; the view's task ids are for the caller to pass on.

    ``most`` is an int, so that the shapes do not depend on the values: the function compiles (torch.compile, jax.jit)
    and waits for no device. A graph with more rows than ``most`` keeps its count, and offsets outside the arrays give
    the count -1: the encoder refuses both, or flags the row (``sizes['invalid_input']``) where it waits for nothing."""
    if hasattr(rows, "node_offsets"):
        nodes, edges = (most, most) if hasattr(most, "__index__") else most
        tree = _tree_rows(rows)
        return {"nodes": pad_rows(tree["nodes"], nodes), "edges": pad_rows(tree["edges"], edges)}
    if not isinstance(rows, Mapping) or rows.get("offsets") is None or "head" in rows or "count" in rows:
        raise TypeError("mymyr: encoding: pad_rows takes rows without padding, {'offsets': offsets, '<column>': "
                        "array, ...}, or a HorizonView")
    if isinstance(most, bool) or not hasattr(most, "__index__") or most.__index__() < 0:
        raise ValueError(f"mymyr: encoding: pad_rows needs the most rows of a graph, an int of at least 0, not {most!r}")
    most = most.__index__()
    offsets = rows["offsets"]
    on_torch = hasattr(offsets, "detach")
    device = {"device": offsets.device} if on_torch else {}
    xp: Any = np
    if on_torch:
        import torch as xp
    elif hasattr(offsets, "at"):
        import jax.numpy as xp
    else:
        offsets = np.asarray(offsets)
    begin, end = offsets[:-1], offsets[1:]
    slots = begin[:, None] + xp.arange(most, dtype=offsets.dtype, **device)[None]
    inside = (slots < end[:, None]) & (begin[:, None] >= 0)
    held: list[int] = []

    def padded(column: Any) -> Any:
        if column is None:
            return None
        if isinstance(column, Mapping):
            return {part: padded(array) for part, array in column.items()}
        if isinstance(column, (tuple, list)):
            return tuple(padded(array) for array in column)
        column = column if on_torch else xp.asarray(column)
        held.append(column.shape[0])
        if held[-1] == 0:
            shape = (*slots.shape, *column.shape[1:])
            if on_torch:
                return column.new_zeros(shape)
            nothing = slots.reshape(*slots.shape, *(1,) * (column.ndim - 1)) * 0  # on the device of the offsets
            return xp.broadcast_to(nothing, shape).astype(column.dtype)
        taken = column[slots.clip(0, held[-1] - 1)]
        return xp.where(inside.reshape(*inside.shape, *(1,) * (taken.ndim - 2)), taken, xp.zeros_like(taken))

    out = {name: value if name == "first" else padded(value) for name, value in rows.items() if name != "offsets"}
    valid = begin >= 0
    if held:
        valid = valid & (end <= min(held))
    return {"count": xp.where(valid, end - begin, xp.full_like(begin, -1)), **out}


def _tree_rows(view: Any) -> dict[str, Any]:
    """The rows of a tree in the ragged form, from a HorizonView."""
    if isinstance(view.nodes, (list, tuple)):
        raise TypeError("mymyr: encoding: the nodes of a tree are an array of state words [M, W] here, not States "
                        "(mymyr.encoding.horizon builds a HorizonView of such arrays)")
    return {
        "nodes": {"offsets": view.node_offsets, "state": view.nodes},
        "edges": {"offsets": view.edge_offsets, "src": view.edge_src, "dst": view.edge_dst,
                  "actions": {"schema": view.edge_schema, "binding": view.edge_binding}},
    }


def _roots(name: str, nodes: Any, task_ids: Any) -> tuple[Any, Any]:
    """The states of the roots of a tree, of the first row of each graph's nodes, and the task ids of the graphs. A tree
    without a node is an error on the host; on a device its task id becomes -1, which marks the batch invalid."""
    states = nodes.get("state") if isinstance(nodes, Mapping) else None
    if states is None or nodes.get("head") is not None:
        raise ValueError(f"mymyr: encoding: the nodes of the tree '{name}' are {{'count': count, 'state': states}} or "
                         "{'offsets': offsets, 'state': states}")
    offsets, count = nodes.get("offsets"), nodes.get("count")
    bounds = count if offsets is None else offsets
    if isinstance(bounds, np.ndarray) or getattr(getattr(bounds, "device", None), "type", None) == "cpu":
        rows = np.asarray(bounds) if offsets is None else np.diff(np.asarray(bounds))
        empty = np.flatnonzero(rows < 1)
        if empty.size:
            raise ValueError(f"mymyr: encoding: the tree '{name}' of row {empty[0]} has no node: a tree has at least "
                             "its root, node 0")
        if offsets is not None and np.asarray(bounds)[-1] > states.shape[0]:
            raise ValueError(f"mymyr: encoding: the offsets of the tree '{name}' end at {int(np.asarray(bounds)[-1])}, "
                             f"it has {states.shape[0]} nodes")
        return (states[:, 0] if offsets is None else states[offsets[:-1]]), task_ids
    held = states.shape[1 if offsets is None else 0]
    if held == 0 and bounds.shape[0] > (offsets is not None):
        raise ValueError(f"mymyr: encoding: the tree '{name}' has no nodes: a tree has at least its root, node 0")
    if hasattr(bounds, "clamp") and not hasattr(bounds, "at"):  # torch
        import torch

        from mymyr.encoding._device import _cuda_tensor

        where, zeros = torch.where, lambda like: torch.zeros_like(like, dtype=torch.int32)
        task_ids = None if task_ids is None else _cuda_tensor(torch, task_ids, "task_ids", [])
        place = None if offsets is None else offsets[:-1].clamp(0, max(held - 1, 0)).long()
    else:
        import jax.numpy as jnp

        where, zeros = jnp.where, lambda like: jnp.zeros_like(like, dtype=jnp.int32)
        place = None if offsets is None else jnp.clip(offsets[:-1], 0, max(held - 1, 0))
    if offsets is None:
        roots, valid = states[:, 0], count >= 1
    else:
        roots, valid = states[place], (offsets[1:] > offsets[:-1]) & (offsets[:-1] >= 0) & (offsets[:-1] < held)
    return roots, where(valid, zeros(valid) if task_ids is None else task_ids, -1)


def call_inputs(states: Any, task_ids: Any, inputs: Mapping[Any, Any],
                names: Sequence[str]) -> tuple[Any, Any, dict[Any, Any]]:
    """The states, task ids and inputs of a call whose inputs may be groups: a group ``{"tree": {"nodes": ...,
    "edges": ...}}`` becomes the inputs ``tree.nodes`` and ``tree.edges``, a HorizonView the rows of such a tree. A tree
    supplies the states of a call, those of its roots, and a view its task ids. ``names`` are those of the definition's
    inputs."""
    flat: dict[Any, Any] = {}
    trees = []

    def add(name: str, value: Any) -> None:
        nonlocal task_ids
        if not any(own.startswith(f"{name}.") for own in names):
            flat[name] = value
            return
        if not isinstance(value, Mapping):
            if not hasattr(value, "node_offsets"):
                raise TypeError(f"mymyr: encoding: the inputs '{name}' are a dict of the inputs under this name, or a "
                                f"HorizonView for a tree, not {type(value).__name__}")
            if value.task_ids is not None:
                if task_ids is not None:
                    raise ValueError(f"mymyr: encoding: the view '{name}' has the task ids of the call: leave out "
                                     "task_ids")
                task_ids = value.task_ids
            value = _tree_rows(value)
        if "nodes" in value and "edges" in value:
            trees.append((name, value["nodes"]))
        for part, rows in value.items():
            add(f"{name}.{part}", rows)

    for key, value in inputs.items():
        if isinstance(key, str):
            add(key, value)
        else:
            flat[key] = value
    if trees:
        if states is not None:
            raise ValueError("mymyr: encoding: a tree supplies its own states: leave out states")
        if len(trees) > 1:
            raise ValueError(f"mymyr: encoding: the trees '{trees[0][0]}' and '{trees[1][0]}' would both supply the "
                             f"states: pass states, and the rows of each tree as '{trees[0][0]}.nodes' and "
                             f"'{trees[0][0]}.edges'")
        states, task_ids = _roots(*trees[0], task_ids)
    elif states is None:
        raise TypeError("mymyr: encoding: the call needs the states of its rows (only a tree supplies its own)")
    return states, task_ids, flat


def _host(array: Any) -> np.ndarray:
    """``array`` on the host: a device array is copied (which waits for the device)."""
    return to_numpy("a relation's or a node set's counts() or decode()", "the arrays", array)


class RelationView:
    """The tuples of one relation in a FlatBatch (``batch.relation(handle_or_name)``), without a copy.

    - ``id``, ``name``, ``arity``: the relation's schema id, name and arguments per tuple;
    - ``layout``: ``"graph"`` (segment ``g * R + id`` of graph g: one segment per graph, apart from each other) or
      ``"relation"`` (segments ``id * G + g``: contiguous);
    - ``segments``: the segment of each graph, an int64 NumPy array [G];
    - ``relation_offsets``, ``relation_arg_offsets``, ``relation_args``: the batch's resident arrays, in its framework;
      the tuples of graph g are the entries [relation_arg_offsets[s], relation_arg_offsets[s + 1]) of relation_args for
      its segment s, ``arity`` per tuple, batch-global entity ids.

    ``counts()`` gives the tuples per graph and ``decode()`` copies the tuples to the host for inspection.
    """

    def __init__(self, batch: Any, relation_id: int, name: str, arity: int) -> None:
        self.batch = batch
        self.id = relation_id
        self.name = name
        self.arity = arity
        arrays = batch.as_dict()
        self.num_graphs = int(arrays["num_graphs"])
        self.num_relations = int(arrays["num_relations"])
        self.layout = "relation" if int(arrays["layout"]) == 1 else "graph"
        graphs = np.arange(self.num_graphs, dtype=np.int64)
        self.segments = (relation_id * self.num_graphs + graphs if self.layout == "relation"
                         else graphs * self.num_relations + relation_id)
        self.relation_offsets = arrays["relation_offsets"]
        self.relation_arg_offsets = arrays["relation_arg_offsets"]
        self.relation_args = arrays["relation_args"]

    def counts(self) -> np.ndarray:
        """The tuples of the relation in each graph: int64 [G] on the host."""
        offsets = _host(self.relation_offsets).astype(np.int64)
        return offsets[self.segments + 1] - offsets[self.segments]

    def decode(self) -> list[np.ndarray]:
        """The tuples of each graph, copied to the host: per graph an int64 array [tuples, arity] of entity ids."""
        if not self.arity:  # a nullary tuple has no arguments: the tuple offsets count them
            return [np.zeros((int(n), 0), np.int64) for n in self.counts()]
        offsets = _host(self.relation_arg_offsets).astype(np.int64)
        args = _host(self.relation_args).astype(np.int64)
        out = []
        for segment in self.segments:
            lo, hi = offsets[segment], offsets[segment + 1]
            out.append(args[lo:hi].reshape(-1, self.arity))
        return out

    def __repr__(self) -> str:
        return f"RelationView(id={self.id}, name={self.name!r}, arity={self.arity}, layout={self.layout!r})"


class NodeSetView:
    """The nodes of one declared set of a definition in a FlatBatch (``batch.nodes(handle_or_name)``), without a copy:
    ``offsets`` [G + 1] (graph g's entries are [offsets[g], offsets[g + 1])), ``entity`` [C] (their batch-global
    entity ids, in order: of a set over rows those retained, oldest first) and ``fields`` (a dict of each exported
    field's int32 [C] values), the batch's resident arrays in its framework. ``decode()`` copies them to the host per graph.

    ``arrays`` names the set's arrays in the batch: its offsets, its entity ids, then one per field (in the
    order of ``fields``), as the schema's signature lists them."""

    def __init__(self, batch: Any, index: int, name: str, fields: tuple[str, ...], arrays: tuple[str, ...]) -> None:
        if len(arrays) != 2 + len(fields):
            raise ValueError(f"mymyr: encoding: the node set '{name}' has {2 + len(fields)} arrays, not "
                             f"{len(arrays)}")
        self.batch = batch
        self.index = index
        self.name = name
        resident = batch.as_dict()
        self.offsets = resident[arrays[0]]
        self.entity = resident[arrays[1]]
        self.fields = {field: resident[array] for field, array in zip(fields, arrays[2:], strict=True)}

    def decode(self) -> list[dict[str, np.ndarray]]:
        """Per graph a dict of its entity ids (``"entity"``) and each field's values, int64 NumPy arrays on the host."""
        offsets = _host(self.offsets).astype(np.int64)
        entity = _host(self.entity).astype(np.int64)
        fields = {name: _host(values).astype(np.int64) for name, values in self.fields.items()}
        out = []
        for g in range(len(offsets) - 1):
            lo, hi = offsets[g], offsets[g + 1]
            out.append({"entity": entity[lo:hi], **{name: values[lo:hi] for name, values in fields.items()}})
        return out

    def __repr__(self) -> str:
        return f"NodeSetView(name={self.name!r}, fields={tuple(self.fields)})"
