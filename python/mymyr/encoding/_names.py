"""Names of the entities and tuples of an encoded graph, built from the arrays of a batch and the task.

A batch stores no names. The naming rules, per entity role:

- an object is named as in its task (``entity_ref`` is its index in ``task.objects``);
- the auxiliary entity is ``auxiliary``;
- a goal entity is named after the goal tuple it leads, its literal: ``[+](on c b)[g]``, ``[-](clear a)[g]``; a
  nullary literal is ``[+](handempty)[g]``; a subgoal entity likewise with the level of its relation,
  ``[+](on c b)[sg]``, ``[ssg]``, ``[sssg]``;
- an action entity is named after its action tuple: ``(unstack a b)``, the schema name followed by the objects;
- a history step is ``history:<dt>#<i>``, with the dt of the step and ``i`` its position among the graph's history
  steps, counted from 0; a history target is ``history:<dt>#<i>:[+](on c b)``, after the step and the literal of the
  history tuple it is the target of, or ``history:<dt>#<i>:(drive t a b)`` after the step and its action;
- a predicate virtual node is ``predicate:<name>`` after the predicate of its key relation (``entity_ref``);
- a state entity of a horizon graph is ``target:<k>``, with ``k`` its ``entity_ref``: the node's index in its graph (the
  root is ``target:0``; under the ``exclude`` root policy the graph has no entity for the root, and the root's relations
  are the plain ones);
- a node of a set that a relation definition declares is ``<role>#<i>``, its role (the set's name unless its source has
  a role of its own) with ``i`` its position among the graph's entities of that role, counted from 0; ``entity_ref``
  tells what it is the node of;
- a target that a definition's event relations give a tuple is named like a history target: after the nodes of the steps
  of the tuple it is the target of, then the tuple's literal or action, ``step#0:[-](on c b)``, ``step#0:(drive t a
  b)`` (a tuple of neither is ``<relation>(<objects>)``).

The names come from the schema's metadata of each relation (its sign, goal level, predicate or action schema name and
slot roles) and of the target groups, never from a relation's display name.

With shared statics (``statics="shared"``) the static relations of a graph are read from the static block of its
instance, whose ids are graph-local.
"""

from dataclasses import dataclass

import numpy as np

from mymyr._core._encoding import FlatBatch
from mymyr.encoding._device import DeviceFlatBatch, _Host

_OBJECT, _PREDICATE_VIRTUAL, _STATE, _AUXILIARY = 0, 1, 7, 8
_ARGUMENT_SLOT, _PREDICATE_SLOT, _ACTION_SLOT, _HISTORY_SLOT, _AUXILIARY_SLOT = 0, 1, 3, 7, 8
_GOAL_GROUP, _SUBGOAL_GROUP, _ACTION_GROUP, _STATE_GROUP = 0, 1, 2, 4


@dataclass(frozen=True)
class GraphDescription:
    """One graph of a batch by names: ``entities`` lists ``(role, name)`` in entity order (the position is the
    graph-local entity id), ``relations`` maps each relation that has tuples to its tuples as tuples of entity names, in
    catalog order and in the order of the encoding. ``str(description)`` prints it."""

    graph: int
    task_id: int
    entities: tuple[tuple[str, str], ...]
    relations: dict[str, tuple[tuple[str, ...], ...]]

    def __str__(self) -> str:
        lines = [f"graph {self.graph} (instance {self.task_id}): {len(self.entities)} entities"]
        width = len(str(max(len(self.entities) - 1, 0)))
        lines += [f"  {i:>{width}}  {role:<17} {name}" for i, (role, name) in enumerate(self.entities)]
        lines.append(f"{len(self.relations)} relations with tuples")
        for relation, tuples in self.relations.items():
            lines += [f"  {relation}({', '.join(t)})" for t in tuples]
        return "\n".join(lines)


def _tasks_of(encoder):
    table = encoder.table
    tasks = getattr(table, "tasks", None)
    return list(tasks) if tasks is not None else [table]


def _host(encoder, batch, graph):
    """A device graph as host arrays (waits for that graph), or a host batch and its graph unchanged, after checking
    that the batch is one of the encoder's schema and table: the names of its objects are those of the table."""
    if not isinstance(batch, (FlatBatch, DeviceFlatBatch)):
        raise TypeError(
            f"mymyr: encoding: batch must be a FlatBatch or a DeviceFlatBatch, not {type(batch).__name__}"
        )
    if batch.schema.schema_fingerprint != encoder.schema_fingerprint:
        raise ValueError("mymyr: encoding: the batch was encoded with another schema than this encoder's")
    table = batch._table_fingerprint if isinstance(batch, DeviceFlatBatch) else batch.table_fingerprint
    if table != encoder.table_fingerprint:
        raise ValueError("mymyr: encoding: the batch was encoded over another table than this encoder's: its "
                         "objects have other names")
    if isinstance(batch, DeviceFlatBatch):
        return _Host(batch, int(graph)), 0
    return batch, graph


def _check(encoder, batch, graph):
    if "relations" not in batch.schema.outputs:
        raise ValueError(
            "mymyr: encoding: entity_names and describe read the tuples of the relation arrays; this batch holds only "
            "the Simple graph (encode with outputs=('relations', 'simple'))"
        )
    sizes = batch.sizes
    if sizes is not None and sizes["overflow"]:
        raise ValueError("mymyr: encoding: the batch overflowed its capacities and holds no graphs")
    graph = int(graph)
    if not 0 <= graph < batch.num_graphs:
        raise IndexError(f"mymyr: encoding: graph {graph} is out of range for a batch of {batch.num_graphs} graphs")
    # the batch is one of this encoder's table (_host); a batch read back with from_arrays may still name instances
    # the table has not
    tasks = _tasks_of(encoder)
    task_id = int(np.asarray(batch.task_ids)[graph])
    if not 0 <= task_id < len(tasks) or int(np.asarray(batch.num_objects)[graph]) != len(tasks[task_id].objects):
        raise ValueError(
            f"mymyr: encoding: graph {graph} of the batch is not an instance of this encoder's table (instance "
            f"{task_id} has {int(np.asarray(batch.num_objects)[graph])} objects in the batch)"
        )
    return graph


class _Graph:
    """The arrays of one graph of a batch, as NumPy."""

    def __init__(self, encoder, batch, graph):
        schema = batch.schema
        self.names = schema.relation_names
        self.members = schema.relation_members
        self.signs = schema.relation_signs
        self.levels = schema.relation_levels
        self.schemas = schema.relation_schemas
        self.custom = [lane == "custom" for lane in schema.relation_lanes]
        # the targets that are nodes of declared sets have names of their own
        sets = {f"{c['name']}_slot" for c in (schema.signature or {}).get("collections", ())}
        slots = schema.slot_role_names
        self.target_roles = [(entity, slot) if slot < len(slots) and slots[slot] not in sets else None
                             for entity, slot in schema.target_group_roles]
        self.arities = schema.relation_arities
        self.slot_roles = schema.relation_slot_roles
        self.entity_role_names = schema.entity_role_names
        self.graph = graph
        self.task_id = int(np.asarray(batch.task_ids)[graph])
        self.offsets = np.asarray(batch.relation_offsets)
        self.arg_offsets = np.asarray(batch.relation_arg_offsets)
        self.args = np.asarray(batch.relation_args)
        # the batch's own layout, which another encoder of the same definition and table may not share
        self.by_relation = schema.options["layout"] == "relation"
        self.relations = batch.num_relations
        self.graphs = batch.num_graphs
        self.history_dt = self.history_entities = None
        if batch.schema.options["history"]:
            offsets = np.asarray(batch.history_offsets)
            first, last = int(offsets[graph]), int(offsets[graph + 1])
            self.history_entities = np.asarray(batch.history_entity)[first:last].astype(np.int64)
            self.history_dt = np.asarray(batch.history_dt)[first:last].astype(np.int64)
        entity_offsets = np.asarray(batch.entity_offsets)
        self.begin, self.end = int(entity_offsets[graph]), int(entity_offsets[graph + 1])
        if batch.implicit_entities:
            objects = int(np.asarray(batch.num_objects)[graph])
            count = self.end - self.begin
            self.role = np.full(count, _AUXILIARY, dtype=np.int64)
            self.role[:objects] = _OBJECT
            self.ref = np.full(count, -1, dtype=np.int64)
            self.ref[:objects] = np.arange(objects)
        else:
            self.role = np.asarray(batch.entity_role)[self.begin : self.end].astype(np.int64)
            self.ref = np.asarray(batch.entity_ref)[self.begin : self.end].astype(np.int64)
        self.static = None
        static_ids = getattr(batch, "static_task_ids", None)
        if static_ids is not None:
            sizes = batch.sizes
            blocks = len(static_ids) if sizes is None else sizes["static_instances"]
            relations = np.asarray(batch.static_relations)
            self.static = (
                int(np.searchsorted(np.asarray(static_ids)[:blocks], self.task_id)),
                {int(relation): k for k, relation in enumerate(relations)},
                np.asarray(batch.static_offsets),
                np.asarray(batch.static_arg_offsets),
                np.asarray(batch.static_args),
            )

    def segment(self, relation):
        return relation * self.graphs + self.graph if self.by_relation else self.graph * self.relations + relation

    def tuples(self, relation):
        """The tuples of a relation in this graph as an array [count, arity] of graph-local entity ids."""
        if self.static is not None and relation in self.static[1]:
            return self._static_tuples(relation)
        segment = self.segment(relation)
        first, last = int(self.arg_offsets[segment]), int(self.arg_offsets[segment + 1])
        count = int(self.offsets[segment + 1]) - int(self.offsets[segment])
        return (self.args[first:last] - self.begin).reshape(count, self.arities[relation])

    def _static_tuples(self, relation):
        """The tuples of a static relation from the static block of the graph's instance: graph-local ids, with the key of
        a predicate slot replaced by the graph's virtual node of that key."""
        block, index, offsets, arg_offsets, args = self.static
        segment = block * len(index) + index[relation]
        first, last = int(arg_offsets[segment]), int(arg_offsets[segment + 1])
        count = int(offsets[segment + 1]) - int(offsets[segment])
        rows = args[first:last].astype(np.int64).reshape(count, self.arities[relation])
        for position, role in enumerate(self.slot_roles[relation]):
            if role == _PREDICATE_SLOT:
                nodes = {
                    ref: local
                    for local, (kind, ref) in enumerate(zip(self.role.tolist(), self.ref.tolist()))
                    if kind == _PREDICATE_VIRTUAL
                }
                rows[:, position] = [nodes[key] for key in rows[:, position].tolist()]
        return rows


def _argument_names(graph, relation, local, objects):
    """The names of the argument entities of a tuple (the slots of the argument role)."""
    row = graph.tuples(relation)[local]
    roles = graph.slot_roles[relation]
    return [objects[int(graph.ref[int(e)])] for e, role in zip(row, roles) if role == _ARGUMENT_SLOT]


def _label(graph, relation, local, row, objects, names, collection_slots, suffix):
    """The name of the target of a tuple: the names of the tuple's collection entities, then its literal or action."""
    members = [graph.members[relation]] + _argument_names(graph, relation, local, objects)
    if graph.schemas[relation] >= 0:
        body = f"({' '.join(members)})"
    elif graph.signs[relation] != 0 and graph.members[relation]:
        body = f"[{'+' if graph.signs[relation] > 0 else '-'}]({' '.join(members)}){suffix}"
    else:
        body = f"{graph.names[relation]}({' '.join(members[1:])})"
    roles = graph.slot_roles[relation]
    return "".join(f"{names[int(row[p])]}:" for p, role in enumerate(roles) if role in collection_slots) + body


def _names(encoder, batch, graph):
    g = _Graph(encoder, batch, graph)
    objects = _tasks_of(encoder)[g.task_id].objects
    names = [None] * len(g.role)
    target_entities = {roles[0] for roles in g.target_roles if roles}
    collected = {}  # the nodes of each role of a definition's sets named so far
    for i, (role, ref) in enumerate(zip(g.role.tolist(), g.ref.tolist())):
        if role == _OBJECT:
            names[i] = objects[ref]
        elif role == _AUXILIARY:
            names[i] = g.entity_role_names[_AUXILIARY]
        elif role == _PREDICATE_VIRTUAL:
            names[i] = f"predicate:{g.members[ref]}"
        elif role == _STATE:
            names[i] = f"target:{ref}"
        elif role > _AUXILIARY and role not in target_entities:
            position = collected.get(role, 0)
            collected[role] = position + 1
            names[i] = f"{g.entity_role_names[role]}#{position}"
    if g.history_entities is not None:
        for step, (entity, dt) in enumerate(zip(g.history_entities.tolist(), g.history_dt.tolist())):
            names[entity - g.begin] = f"history:{dt}#{step}"
    # goal, subgoal, history and a definition's targets are named after the tuple they are the target of, the entities
    # of ground actions after their action tuple
    target_slots = {}  # the first group of each slot role: the parts of the goals share the slot of the goals
    for group, target_role in enumerate(g.target_roles):
        if group not in (_ACTION_GROUP, _STATE_GROUP) and target_role:
            target_slots.setdefault(target_role[1], group)
    collection_slots = {_HISTORY_SLOT} | {
        role for roles in g.slot_roles for role in roles if role > _AUXILIARY_SLOT and role not in target_slots
    }
    for relation, roles in enumerate(g.slot_roles):
        target = next((p for p, role in enumerate(roles) if role in target_slots), None)
        if g.custom[relation] and (target is None or target_slots[roles[target]] in (_GOAL_GROUP, _SUBGOAL_GROUP)):
            continue  # a definition's relation about nodes that other relations or their set name
        if target is not None:
            group, level = target_slots[roles[target]], g.levels[relation]
            suffix = f"[{'s' * level}g]" if group in (_GOAL_GROUP, _SUBGOAL_GROUP) and level >= 0 else ""
            for local, row in enumerate(g.tuples(relation)):
                names[int(row[target])] = _label(g, relation, local, row, objects, names, collection_slots, suffix)
        elif _ACTION_SLOT in roles:
            position = roles.index(_ACTION_SLOT)
            for local, row in enumerate(g.tuples(relation)):
                label = " ".join([g.members[relation]] + _argument_names(g, relation, local, objects))
                names[int(row[position])] = f"({label})"
    if any(g.custom) or batch.schema.custom:  # the nodes of a declared set whose role is a built-in one
        for i, role in enumerate(g.role.tolist()):
            if names[i] is None:
                names[i] = f"{g.entity_role_names[role]}#{collected.setdefault(role, 0)}"
                collected[role] += 1
    unnamed = [i for i, name in enumerate(names) if name is None]
    if unnamed:
        raise ValueError(f"mymyr: encoding: no naming rule for the entities {unnamed} of graph {graph} (roles "
                         f"{sorted({g.entity_role_names[int(g.role[i])] for i in unnamed})})")
    return g, names


def entity_names(encoder, batch, graph):
    """The names of the entities of graph ``graph`` of ``batch`` in entity order (see the module's naming rules)."""
    batch, graph = _host(encoder, batch, graph)
    graph = _check(encoder, batch, graph)
    return _names(encoder, batch, graph)[1]


def describe(encoder, batch, graph):
    """A GraphDescription of graph ``graph`` of ``batch``: its entities and its relations' tuples by name."""
    original_graph = int(graph)
    batch, graph = _host(encoder, batch, graph)
    graph = _check(encoder, batch, graph)
    g, names = _names(encoder, batch, graph)
    entities = tuple((g.entity_role_names[int(role)], name) for role, name in zip(g.role.tolist(), names))
    relations = {}
    for relation, name in enumerate(g.names):
        rows = g.tuples(relation)
        if len(rows):
            relations[name] = tuple(tuple(names[int(e)] for e in row) for row in rows)
    return GraphDescription(original_graph, g.task_id, entities, relations)
