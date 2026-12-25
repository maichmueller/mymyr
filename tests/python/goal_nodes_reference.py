"""A second implementation of the goal nodes of the flat encoders, in terms of encoders without them.

An encoder without goal nodes gives the tuples of every goal relation. The reference reads from them which goal literals
a graph lists at which level and whether they hold, numbers the ones that get a node (the goal, then the subgoal
levels, by relation name and then by objects), and writes the node in front of every tuple of the relations all of whose
literals have one. Whether a literal held before is read from the same encoder over the previous states."""

from __future__ import annotations

import random
from typing import Any, NamedTuple

import numpy as np

from mymyr import encoding, rl

LEVELS = ("[g]", "[sg]", "[ssg]", "[sssg]")
# the literals that a part covers: newly satisfied (8), still satisfied (4), newly unsatisfied (2), still unsatisfied
# (1)
CLASSES = {"plain": 15, "satisfied": 12, "unsatisfied": 3, "added_satisfied": 8, "kept_satisfied": 4,
           "added_unsatisfied": 2, "kept_unsatisfied": 1}
GOAL_LANES = ("goal", "goal_derivation", "goal_satisfaction")


class Graph(NamedTuple):
    """A graph of a batch by names: ``(role, entity_ref)`` per entity, ``(entity, group)`` per target, and the tuples of
    each relation that has some, over graph-local entities."""

    entities: list[tuple[str, int]]
    targets: list[tuple[int, str]]
    relations: dict[str, list[tuple[int, ...]]]


def on_host(array: Any) -> np.ndarray:
    return np.asarray(array.cpu() if hasattr(array, "cpu") else array)


def graphs_of(batch: Any, graphs: int | None = None) -> list[Graph]:
    """The graphs of a batch in either layout; ``graphs`` of them are live where the batch has more."""
    schema = batch.schema
    roles, groups = schema.entity_role_names, schema.target_group_names
    count, relations = batch.num_graphs if graphs is None else graphs, schema.num_relations
    entity_offsets, relation_offsets = on_host(batch.entity_offsets), on_host(batch.relation_offsets)
    arg_offsets, args = on_host(batch.relation_arg_offsets), on_host(batch.relation_args)
    role, ref = on_host(batch.entity_role), on_host(batch.entity_ref)
    target_offsets = on_host(batch.target_offsets) if hasattr(batch, "target_offsets") else np.zeros(count + 1, int)
    by_relation = schema.options["layout"] == "relation"
    out = []
    for g in range(count):
        begin, end = entity_offsets[g], entity_offsets[g + 1]
        tuples = {}
        for r, name in enumerate(schema.relation_names):
            segment = r * count + g if by_relation else g * relations + r
            size, arity = relation_offsets[segment + 1] - relation_offsets[segment], schema.relation_arities[r]
            block = args[arg_offsets[segment]:arg_offsets[segment + 1]].reshape(size, arity) - begin
            if size:
                tuples[name] = [tuple(row) for row in block.tolist()]
        first, last = target_offsets[g], target_offsets[g + 1]
        targets = []
        if last > first:
            entities = on_host(batch.target_entity)[first:last] - begin
            group = on_host(batch.target_group)[first:last]
            targets = [(e, groups[c]) for e, c in zip(entities.tolist(), group.tolist())]
        entities = [(roles[c], v) for c, v in zip(role[begin:end].tolist(), ref[begin:end].tolist())]
        out.append(Graph(entities, targets, tuples))
    return out


def parts_of(names: tuple[str, ...], level: str) -> dict[int, str]:
    """The names of a level (``goal`` or ``subgoal``) by the classes of literals they cover, with the role or group they
    give: an undivided name has the role and the group of its kind."""
    out = {}
    for name in names:
        kind, _, part = name.partition("_")
        if kind == level:
            out[CLASSES[part or "plain"]] = level if part in ("", "plain") else name
    return out


def label_of(parts: dict[int, str], literal: int) -> str | None:
    """The label of the finest part that covers a literal of the class ``literal``."""
    return next((parts[classes] for classes in sorted(parts, key=int.bit_count) if classes & literal), None)


class Reference:
    """The batches of ``encoder`` (single states, goal nodes in every relation) from encoders without goal nodes."""

    def __init__(self, encoder: Any):
        options = dict(encoder.options)
        assert options["goal_node_in"] == "every"
        self.options, self.table, self.schema = options, encoder.table, encoder.schema
        self.nodes = {level: parts_of(options["nodes"], level) for level in ("goal", "subgoal")}
        self.targets = {level: parts_of(options["targets"], level) for level in ("goal", "subgoal")}
        for name in ("horizon_mode", "root_policy", "parent_relation", "sibling_relation", "cousin_relation",
                     "unsatisfied_at"):
            del options[name]
        for name in ("nodes", "targets"):
            options[name] = tuple(x for x in options[name] if not x.startswith(("goal", "subgoal", "state")))
        self.flat = encoding.FlatRelationEncoder(encoder.table, **options)
        self.truth = encoding.FlatRelationEncoder(encoder.table, **{
            **options, "goal_derivations": ("plain", "satisfied", "unsatisfied"), "layout": "graph"})

    def literals(self, graph: Graph, before: Graph) -> dict[tuple[int, str, tuple[int, ...]], int]:
        """The goal literals of a graph, ``(level, plain relation, objects)``, and their classes; ``before`` is the
        graph of the previous state."""
        schema, out = self.truth.schema, {}
        for name, tuples in graph.relations.items():
            r = schema.relation_id(name)
            if schema.relation_lanes[r] not in GOAL_LANES or schema.relation_derivations[r] is not None:
                continue
            # by their objects: the numbers of the other entities differ between the two graphs
            held, held_before = ({self.objects(schema, r, row) for row in g.relations.get(name + "[sat]", ())}
                                 for g in (graph, before))
            literals = [self.objects(schema, r, row) for row in tuples]
            assert held | {self.objects(schema, r, row) for row in graph.relations.get(name + "[unsat]", ())} == set(
                literals)
            for objects in literals:
                holds = objects in held
                out[schema.relation_levels[r], name, objects] = 1 << (2 * holds + (holds != (objects in held_before)))
        return out

    @staticmethod
    def objects(schema: Any, relation: int, row: tuple[int, ...]) -> tuple[int, ...]:
        return row[len(row) - schema.relation_logical_arities[relation]:]

    def constants(self, task_ids: list[int], inputs: dict[str, Any]) -> list[dict[tuple[int, ...], int]]:
        """Per graph, the row of each literal of fixed truth among those of its level, ``(level, predicate, negative,
        objects...)``: rows of the goal it is given, else of its instance's goal, and of its subgoal layers."""
        goals = inputs.get("goals")
        if goals is None:
            goals = encoding.goal_masks(self.table, [[]] * len(task_ids), np.array(task_ids, np.int32), fixed="encode",
                                        instance_constants=True)
        out: list[dict[tuple[int, ...], int]] = [{} for _ in task_ids]
        for first, masks in ((0, goals), (1, inputs.get("subgoals"))):
            rows = getattr(masks, "constants", None)
            for g, literals in enumerate([] if rows is None else np.asarray(rows).tolist()):
                count: dict[int, int] = {}
                for layer, predicate, negative, *objects in literals:
                    if predicate >= 0:
                        key = (first + layer, predicate, negative, *(o for o in objects if o >= 0))
                        out[g][key] = count.get(layer, 0)
                        count[layer] = count.get(layer, 0) + 1
        return out

    def keys(self, literals: list[tuple[int, str, tuple[int, ...]]], task_id: int,
             constants: dict[tuple[int, ...], int]) -> dict[Any, int]:
        """The literal key of every goal literal of a graph."""
        schema, table = self.truth.schema, rl.as_table(self.table)
        if not literals:
            return {}
        relations = [schema.relation_id(name) for _, name, _ in literals]
        width = max(1, max(len(objects) for _, _, objects in literals))
        predicates = np.array([schema.relation_predicates[r] for r in relations], np.int32)
        objects = np.array([[*o, *[-1] * (width - len(o))] for _, _, o in literals], np.int32)
        kinds, slots = encoding.literal_slots(table, predicates, objects, np.full(len(literals), task_id, np.int32))
        out = {}
        for literal, relation, kind, slot in zip(literals, relations, np.asarray(kinds), np.asarray(slots)):
            level, negative = literal[0], int(schema.relation_signs[relation] < 0)
            if slot >= 0:
                derived = int(kind) == int(encoding.LiteralKind.DERIVED)
                out[literal] = 16 * int(slot) + 4 * level + 2 * derived + negative
            else:
                out[literal] = -2 - constants[level, schema.relation_predicates[relation], negative, *literal[2]]
        return out

    def graph(self, flat: Graph, truth: Graph, before: Graph, task_id: int,
              constants: dict[tuple[int, ...], int]) -> Graph:
        held = self.literals(truth, before)
        order = sorted(held, key=lambda literal: (literal[0] > 0, literal[1].encode(), literal[2]))
        keys = self.keys(order, task_id, constants)
        first = next((i for i, (role, _) in enumerate(flat.entities)
                      if role not in ("object", "auxiliary")), len(flat.entities))
        nodes, entities, targets = {}, [], []
        for literal in order:
            level = "subgoal" if literal[0] else "goal"
            role = label_of(self.nodes[level], held[literal])
            if role is None:
                continue
            nodes[literal] = first + len(entities)
            entities.append((role, keys[literal]))
            if (group := label_of(self.targets[level], held[literal])) is not None:
                targets.append((nodes[literal], group))
        moved = lambda e: e + len(entities) if e >= first else e
        relations = {}
        for name, tuples in flat.relations.items():
            r = self.flat.schema.relation_id(name)
            rows = [tuple(map(moved, row)) for row in tuples]
            if self.flat.schema.relation_lanes[r] in GOAL_LANES:
                level, derivation = self.flat.schema.relation_levels[r], self.flat.schema.relation_derivations[r]
                listed = [k for k, classes in held.items() if classes & CLASSES[derivation or "plain"]
                          and k[:2] == (level, name[: name.index("g]") + 2])]
                assert sorted(k[2] for k in listed) == [self.objects(self.flat.schema, r, row) for row in tuples], name
                covered = 0
                for classes in self.nodes["subgoal" if level else "goal"]:
                    covered |= classes
                if not CLASSES[derivation or "plain"] & ~covered:
                    home = name[: name.index("g]") + 2]
                    rows = [(nodes[level, home, self.objects(self.flat.schema, r, old)], *row)
                            for old, row in zip(tuples, rows)]
            relations[name] = rows
        return Graph(flat.entities[:first] + entities + flat.entities[first:],
                     targets + [(moved(e), group) for e, group in flat.targets], relations)

    def encode(self, states: Any, task_ids: Any = None, previous: Any = None, **inputs: Any) -> list[Graph]:
        flat = self.flat.encode(states, task_ids, **inputs,
                                **({"previous": previous} if self.flat.reads_previous else {}))
        truth = self.truth.encode(states, task_ids, **inputs)
        before = truth if previous is None else self.truth.encode(previous, task_ids, **inputs)
        ids = np.asarray(flat.task_ids).tolist()
        return [self.graph(*graph) for graph in zip(graphs_of(flat), graphs_of(truth), graphs_of(before), ids,
                                                    self.constants(ids, inputs))]


def random_literals(table: Any, rng: random.Random, task_id: int, size: int, atoms: list[str]) -> list[str]:
    """``size`` literals of an instance: atoms of its states and, one in three, any predicate over any objects (static
    ones and atoms that no state holds included), a third of them negative."""
    task = table.tasks[task_id]
    names = [str(o) for o in task.objects]
    # the predicates of the problem and the helpers of the domain have no relation of their own in every schema
    predicates = [(n, a) for n, a in zip(table.predicate_names, table.predicate_arities) if "@" not in n and n != "="]
    out = []
    for _ in range(size):
        if rng.random() < 2 / 3 and atoms:
            atom = rng.choice(atoms)
        else:
            name, arity = rng.choice(predicates)
            atom = f"({' '.join([name, *(rng.choice(names) for _ in range(arity))])})"
        out.append(f"(not {atom})" if rng.random() < 1 / 3 else atom)
    return out
