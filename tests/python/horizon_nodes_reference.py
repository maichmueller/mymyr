"""A second implementation of the goal nodes of the horizon encoders, in terms of encoders without them.

The horizon encoder without goal nodes gives the tuples of every relation, and a flat encoder of the roots gives the
goal literals of each graph and which of them hold at the root. The reference numbers the literals that get a node
behind the objects and the auxiliary entity, and writes the node into every tuple of the relations all of whose literals
have one, behind the state."""

from __future__ import annotations

from typing import Any

import numpy as np

from mymyr import encoding
from goal_nodes_reference import CLASSES, GOAL_LANES, Graph, Reference, graphs_of, label_of

SATISFIED, UNSATISFIED = CLASSES["satisfied"], CLASSES["unsatisfied"]


def root_classes(options: dict[str, Any], derivation: str | None, anchored: bool) -> int:
    """The literals that a goal relation can list, by whether they hold at the root. The relations of a full horizon
    list the goals at every node (``anchored``: every node but an excluded root)."""
    of_nodes = options["horizon_mode"] == "full" and (anchored or options["root_policy"] != "exclude")
    if derivation in ("added_satisfied", "added_unsatisfied"):  # they do not hold, or hold, at the root
        return UNSATISFIED if derivation == "added_satisfied" else SATISFIED
    if derivation == "satisfied":
        return SATISFIED | (UNSATISFIED if of_nodes else 0)
    if derivation == "unsatisfied":
        return UNSATISFIED | (SATISFIED if of_nodes and options["unsatisfied_at"] == "states" else 0)
    return CLASSES["plain"]


def horizon_options(encoder: Any) -> dict[str, Any]:
    """The options of an encoder that FlatHorizonEncoder takes."""
    return {name: value for name, value in encoder.options.items() if not name.startswith("history")}


class HorizonReference:
    """The batches of ``encoder`` (goal nodes in every relation) from encoders without goal nodes."""

    def __init__(self, encoder: Any):
        self.options = horizon_options(encoder)
        self.literals = Reference(encoder)
        self.plain = encoding.FlatHorizonEncoder(
            encoder.table, **{**self.options, "nodes": ("object",), "targets": ("state",)})
        self.carriers: set[str] = set()  # the relations that hold goal nodes, of those with tuples so far

    def graph(self, plain: Graph, truth: Graph, task_id: int, constants: dict[tuple[int, ...], int]) -> Graph:
        schema, nodes_of, targets_of = self.plain.schema, self.literals.nodes, self.literals.targets
        held = self.literals.literals(truth, truth)
        order = sorted(held, key=lambda literal: (literal[0] > 0, literal[1].encode(), literal[2]))
        keys = self.literals.keys(order, task_id, constants)
        first = next(i for i, (role, _) in enumerate(plain.entities) if role not in ("object", "auxiliary"))
        nodes, entities, targets = {}, [], []
        for literal in order:
            level = "subgoal" if literal[0] else "goal"
            role = label_of(nodes_of[level], held[literal])
            if role is None:
                continue
            nodes[literal] = first + len(entities)
            entities.append((role, keys[literal]))
            if (group := label_of(targets_of[level], held[literal])) is not None:
                targets.append((nodes[literal], group))
        moved = lambda e: e + len(entities) if e >= first else e
        relations = {}
        for name, tuples in plain.relations.items():
            r = schema.relation_id(name)
            rows = [tuple(map(moved, row)) for row in tuples]
            if schema.relation_lanes[r] in GOAL_LANES:
                covered = 0
                for classes in nodes_of["subgoal" if schema.relation_levels[r] else "goal"]:
                    covered |= classes
                listed = root_classes(self.options, schema.relation_derivations[r], name.endswith("[state]"))
                if not listed & ~covered:
                    self.carriers.add(name)
                    home = name[: name.index("g]") + 2]
                    lead = int(bool(tuples[0]) and plain.entities[tuples[0][0]][0] == "state")
                    rows = [(*row[:lead], nodes[schema.relation_levels[r], home, self.literals.objects(schema, r, old)],
                             *row[lead:]) for old, row in zip(tuples, rows)]
            relations[name] = rows
        states = [(moved(e), group) for e, group in plain.targets] if "state" in self.options["targets"] else []
        return Graph(plain.entities[:first] + entities + plain.entities[first:], targets + states, relations)

    def encode(self, view: Any, **inputs: Any) -> list[Graph]:
        roots = np.asarray(view.nodes)[np.asarray(view.node_offsets)[:-1]]
        plain = self.plain.encode(view, **inputs)
        ids = np.asarray(plain.task_ids).tolist()
        truth = self.literals.truth.encode(roots, np.array(ids, np.int32), **inputs)
        return [self.graph(*graph) for graph in zip(graphs_of(plain), graphs_of(truth), ids,
                                                    self.literals.constants(ids, inputs))]
