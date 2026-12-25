"""A second implementation of relation definitions over masks, actions and rows.

It covers sources, node sets, references and targets, works on one graph at a time and on sets of ground atoms, and
decides what a declaration may say by trying every assignment of its masks. `random_definition` declares the
same definition for an encoder and here; `evaluate` gives the entities, tuples and targets of a graph by names."""

from __future__ import annotations

import collections
import functools
import itertools
from typing import Any, NamedTuple

import numpy as np

import mymyr
from mymyr import encoding, rl

DOMAIN = """(define (domain net)
 (:requirements :strips :negative-preconditions :disjunctive-preconditions :derived-predicates
  :existential-preconditions)
 (:predicates (road ?a ?b) (big ?a) (at ?x) (link ?a ?b) (open) (tri ?a ?b ?c) (reach ?a ?b) (lit))
 (:derived (reach ?a ?b) (or (link ?a ?b) (exists (?c) (and (link ?a ?c) (reach ?c ?b)))))
 (:derived (lit) (and (open) (exists (?x) (at ?x))))
 (:action go :parameters (?a ?b) :precondition (and (at ?a) (or (road ?a ?b) (link ?a ?b)))
   :effect (and (at ?b) (not (at ?a))))
 (:action join :parameters (?a ?b ?c) :precondition (and (at ?a) (at ?b) (big ?c))
   :effect (and (link ?a ?b) (not (tri ?a ?b ?c))))
 (:action cut :parameters (?a ?b) :precondition (link ?a ?b) :effect (and (not (link ?a ?b)) (tri ?a ?b ?b)))
 (:action toggle :parameters () :precondition (not (open)) :effect (open)))"""
PROBLEMS = (
    """(define (problem n3) (:domain net) (:objects a b c) (:init (road a b) (road b c) (road b b) (big c) (at a)
 (link a b)) (:goal (and (at c) (not (at a)) (link b c) (open) (road a b) (road b b) (reach a c) (not (reach c a)))))""",
    """(define (problem n2) (:domain net) (:objects a b) (:init (road b a) (big a) (big b) (at a)) (:goal (and (at b)
 (big b) (not (link a b)))))""",
)
STATIC, FLUENT, DERIVED = (("road", 2), ("big", 1)), (("at", 1), ("link", 2), ("open", 0), ("tri", 3)), (
    ("reach", 2), ("lit", 0))
ARITY = dict(STATIC + FLUENT + DERIVED)
KIND = {name: kind for kind, group in (("static", STATIC), ("fluent", FLUENT), ("derived", DERIVED)) for name, _ in group}
ACTIONS = {"go": 2, "join": 3, "cut": 2, "toggle": 0}
FAMILIES = {"fluents": {"static": False, "derived": False}, "changing": {"static": False}, "all": {}}
MEMBERS = {"fluents": tuple(n for n, _ in FLUENT), "changing": tuple(n for n, _ in FLUENT + DERIVED), "all": tuple(ARITY)}
NULLARY = ("auxiliary", "arity0", "omit")
CHANGING = MEMBERS["changing"]
MAX_TERMS = 4

# ("goal", level, sign), ("items", input, sign), ("state",), ("previous",), ("words", name), ("row", input): the state
# of a row, ("named", input, reference, input): that of the row which a row names, ("after", "actions"): that after an
# action
Mask = tuple
Atom = tuple[str, tuple[int, ...]]


class Refused(ValueError):
    pass


def literal(mask: Mask) -> bool:
    return mask[0] in ("goal", "items")


def rows_of(mask: Mask) -> str | None:
    """The input whose rows have a mask each; "actions" for the actions of the call."""
    return mask[1] if mask[0] in ("items", "row", "named", "after") else None


class Facts(NamedTuple):
    """The atoms that are in some masks and not in others, of one predicate or of each member of a family."""
    predicates: tuple[str, ...]
    family: str | None
    terms: frozenset[tuple[Mask, bool]]
    sign: int = 0  # of literals
    rows: str | None = None  # the input whose items the facts are of
    skip: int = 0  # the first retained rows that are left out

    def check(self, mask: Mask, holds: bool) -> None:
        """Whether the facts can be (or not be) in one more mask."""
        if None not in (self.rows, rows_of(mask)) and self.rows != rows_of(mask):
            raise Refused("facts of the rows of two inputs")
        terms = self.terms | {(mask, holds)}
        if (mask, not holds) in terms:
            raise Refused("no atom can be there")
        if len(terms) > MAX_TERMS:
            raise Refused("more than 4 masks")


class Actions(NamedTuple):
    names: tuple[str, ...]
    family: bool


class Items(NamedTuple):
    """The retained rows of an input but the first ``skip``."""
    rows: str
    skip: int = 0


class RowActions(NamedTuple):
    """The rows of an input whose action is one of the names; with ``ref`` the distinct (row it names, objects)."""
    names: tuple[str, ...]
    rows: str
    ref: Column | None = None
    family: bool = True


class Ends(NamedTuple):
    """Pairs of rows: (left, right) at two offsets, the distinct ones that two columns name, or the kin of these."""
    rows: str
    skip: int
    kind: str  # "pairs", "distinct", "siblings", "cousins"
    ends: tuple[Any, Any]

    def rows_of(self, side: str) -> str:
        """The input whose rows an end is one of."""
        return self.rows if self.kind == "pairs" else self.ends[0 if side == "left" else 1].to.rows


class Pair(NamedTuple):
    left: int
    right: int


class Named(NamedTuple):
    row: int


class Column(NamedTuple):
    """A column of references: of an input, to a view of the rows of an input, to "actions" or to a node set."""
    name: str
    rows: str
    to: Any  # Items, "actions" or the name of a set


OF_KINDS = {"fluents": ("fluent",), "changing": ("fluent", "derived")}


def covers(x: Facts, predicate: str) -> bool:
    """Whether the facts are of the predicate, too, as its kind is taken to be."""
    if x.family is None:
        return predicate in x.predicates
    return KIND[predicate] in OF_KINDS.get(x.family, ("static", "fluent", "derived"))


def variable(mask: Mask, kind: str) -> Mask:
    """The truth that a mask stands for: every state has the same static atoms."""
    return mask if literal(mask) or kind != "static" else ("fixed",)


def assignments(sources: Any, kind: str) -> Any:
    variables = sorted({variable(mask, kind) for x in sources for mask, _ in x.terms}, key=str)
    for truth in itertools.product((False, True), repeat=len(variables)):
        yield dict(zip(variables, truth))


def holds(x: Facts, truth: dict[Mask, bool], kind: str) -> bool:
    return all(truth[variable(mask, kind)] == positive for mask, positive in x.terms)


def possible(x: Facts, kind: str) -> bool:
    return any(holds(x, truth, kind) for truth in assignments([x], kind))


def inside(x: Facts, parts: list[Facts], kind: str) -> bool:
    """Whether every item of ``x`` is an item of a part, whatever the masks hold."""
    return all(any(holds(p, truth, kind) for p in parts) for truth in assignments([x, *parts], kind)
               if holds(x, truth, kind))


def share(a: Facts, b: Facts, kind: str) -> bool:
    return any(holds(a, truth, kind) and holds(b, truth, kind) for truth in assignments([a, b], kind))


Home = tuple  # (literal mask or None, rows)
LITERAL_ORDER = {"goal": 0, "items": 1}


def homes(x: Facts) -> list[Home]:
    """What an item of ``x`` is: a literal for each literal mask that holds it, and an atom."""
    found = sorted((mask for mask, positive in x.terms if positive and literal(mask)),
                   key=lambda mask: (LITERAL_ORDER[mask[0]], *mask[1:]))
    out = [(mask, x.rows if mask[0] == "items" else None) for mask in found]
    return [*out, (None, x.rows), *([(None, None)] if x.rows is not None else [])]


def home(x: Facts) -> Home:
    """What the nodes of ``x`` are: the literal of its lowest literal mask, or the atom; per row for facts per row."""
    first = homes(x)[0]
    return first[0], x.rows


def seen_from(x: Facts, column: Column) -> Facts:
    """Facts of rows read in the row that a reference names: the states it names there are the states of the rows."""
    def there(mask: Mask) -> Mask:
        return ("row", mask[3]) if mask[0] == "named" and mask[2] == column.name else (
            ("elsewhere", *mask) if rows_of(mask) else mask)

    return x._replace(terms=frozenset((there(mask), positive) for mask, positive in x.terms), rows=column.to.rows)


class NodeSet(NamedTuple):
    name: str
    parts: tuple[tuple[str, Any], ...]  # (role, source)

    def facts(self, predicate: str, where: Home) -> list[Facts]:
        return [s for _, s in self.parts if isinstance(s, Facts) and covers(s, predicate) and home(s) == where]

    def home_of(self, x: Facts, predicate: str) -> Home | None:
        """The one home under which every item of ``x`` has a node in the set."""
        kind = KIND[predicate]
        candidates = list(dict.fromkeys(where for mask, _ in homes(x) for where in ((mask, x.rows), (mask, None))))
        found = [where for where in candidates if (parts := self.facts(predicate, where)) and inside(x, parts, kind)]
        if len(found) > 1:
            raise Refused("two nodes")
        return found[0] if found else None

    def holds(self, x: Any) -> bool:
        """Whether every item of ``x`` has a node in the set; raises for a source whose items have two."""
        if isinstance(x, Actions):
            return any(isinstance(s, Actions) and set(x.names) <= set(s.names) for _, s in self.parts)
        if isinstance(x, Ends) or isinstance(x, RowActions) and x.ref:
            return False
        if isinstance(x, (Items, RowActions)) or x.rows is not None and self.by_row(x):
            return self.by_row(x)
        found = [self.home_of(x, p) for p in x.predicates if possible(x, KIND[p])]
        if not found:
            raise Refused("no item")
        return None not in found


    def by_row(self, x: Any) -> bool:
        """Whether an item of rows has the node of its row, or that of the action of its row."""
        if x.rows == "actions":
            return any(isinstance(s, Actions) and set(ACTIONS) <= set(s.names) for _, s in self.parts)
        return any(isinstance(s, Items) and s.rows == x.rows and s.skip <= getattr(x, "skip", 0)
                   or isinstance(s, RowActions) and s.rows == x.rows
                   and set(getattr(x, "names", ACTIONS)) <= set(s.names) for _, s in self.parts)

    def of_rows(self, rows: str | None) -> NodeSet:
        """The set without the facts that are not of these rows."""
        return self._replace(parts=tuple(p for p in self.parts if isinstance(p[1], Facts) and p[1].rows == rows))

    def keyed(self) -> str | None:
        """What the literal keys of a reference to the set stand for: "literals" or "atoms"."""
        kinds = {"literals" if home(s)[0] else "atoms" for _, s in self.parts if isinstance(s, Facts)}
        only = all(isinstance(s, Facts) and s.rows is None for _, s in self.parts)
        return kinds.pop() if only and len(kinds) == 1 else None


def overlapping(a: Any, b: Any) -> bool:
    """Whether two sources of nodes can share an item."""
    if isinstance(a, Facts) and isinstance(b, Facts):
        common = [p for p in a.predicates if covers(a, p) and covers(b, p)]
        return home(a) == home(b) and any(share(a, b, KIND[p]) for p in common)
    if isinstance(a, Actions) and isinstance(b, Actions):
        return bool(set(a.names) & set(b.names))
    if isinstance(a, RowActions) and isinstance(b, RowActions):
        return a.rows == b.rows and bool(set(a.names) & set(b.names))
    return isinstance(a, Items) and isinstance(b, Items) and a.rows == b.rows


class Definition:
    """The declarations, each with a check that raises Refused for one that may not be made."""

    def __init__(self, nullary: str):
        self.nullary = nullary
        self.sets: dict[str, NodeSet] = {}
        self.relations: dict[str, tuple[Any, list[str]]] = {}  # name template -> source and slots,
        # ("node", set), ("objects", nullary policy), ("ref", set, column), ("there", set, column) for the node of the
        # same atom in the row that is named, ("end", set, side), ("fixed", set, index, skip), ("column", name)
        self.groups: list[tuple[str, str, Any]] = []  # group, set, source or None for the whole set

    def check_entities(self, parts: list[tuple[str, Any]]) -> None:
        sources = [s for _, s in parts]
        others = [s for n in self.sets.values() for _, s in n.parts]
        if any(overlapping(a, b) for a, b in itertools.combinations(sources, 2)):
            raise Refused("two sources of a set share an item")
        if any(overlapping(a, b) for a in sources for b in others):
            raise Refused("an item already has a node")

    @staticmethod
    def check_node(nodes: NodeSet, x: Any) -> None:
        if not nodes.holds(x):
            raise Refused("an item has no node")

    def check_targets(self, nodes: NodeSet, x: Any) -> None:
        listed = [s for _, s in nodes.parts] if x is None else [x]
        if x is not None:
            self.check_node(nodes, x)
            if isinstance(x, Facts) and x.rows is not None and (
                    nodes.by_row(x)
                    or any(nodes.home_of(x, p)[1] is None for p in x.predicates if possible(x, KIND[p]))):
                raise Refused("several items name one target")
        for _, other, source in self.groups:
            before = [s for _, s in nodes.parts] if source is None else [source]
            if other == nodes.name and any(self.named_twice(nodes, a, b) for a in listed for b in before):
                raise Refused("two groups list a node")

    @staticmethod
    def named_twice(nodes: NodeSet, a: Any, b: Any) -> bool:
        if not (isinstance(a, Facts) and isinstance(b, Facts)):
            return overlapping(a, b)
        common = [p for p in a.predicates if covers(a, p) and covers(b, p) and possible(a, KIND[p])
                  and possible(b, KIND[p])]
        return any(nodes.home_of(a, p) == nodes.home_of(b, p) and share(a, b, KIND[p]) for p in common)


class World(NamedTuple):
    """One graph: the atoms of each mask, those of the masks of each item, and the action rows."""
    objects: int
    masks: dict[Mask, set[Atom]]
    items: dict[str, list[int]]  # the retained positions of an input
    item_masks: dict[Mask, list[set[Atom]]]  # by position
    actions: list[tuple[str, tuple[int, ...]]]
    keys: Any  # (atom, level, negative) -> the literal key
    rows: dict[str, list[dict[str, Any]]]  # by input, the values of each row
    fixed: set[Atom]  # the static atoms, which hold in every state
    first: int = 0  # the serial number of the oldest of the rows that others name, in a ring


def mask_atoms(world: World, mask: Mask, row: int | None) -> set[Atom]:
    if mask[0] == "named":
        named = world.rows[mask[1]][row][mask[2]]
        return world.fixed if named is None else world.rows[mask[3]][named]["state"]
    if mask[0] in ("row", "after"):
        return world.rows[mask[1]][row]["state"]
    return world.item_masks[mask][row] if mask[0] == "items" else world.masks.get(mask, set())


def named_row(world: World, column: Column, row: int) -> int | None:
    """The row that a reference names in the view of its column, None for nothing."""
    named = world.rows[column.rows][row][column.name]
    if column.to == "actions" and named is not None:
        return world.actions.index(world.actions[named])  # the first row of the ground action
    return named if column.to == "actions" or named in world.items[column.to.rows][column.to.skip:] else None


def pairs(world: World, x: Ends) -> list[tuple[int, int]]:
    rows = world.items[x.rows][x.skip:]
    if x.kind == "pairs":
        return [(rows[j + x.ends[0]], rows[j + x.ends[1]]) for j in range(len(rows) - max(x.ends))]
    found = {(named_row(world, x.ends[0], r), named_row(world, x.ends[1], r)) for r in rows}
    out = {pair for pair in found if None not in pair}
    if x.kind != "distinct":
        up = {(a, b) for a, b in out if a != b}
        out = siblings = {(a, b) for p, a in up for q, b in up if p == q and a != b}
        if x.kind == "cousins":
            out = {(a, b) for p, a in up for q, b in up if (p, q) in siblings and a != b}
    return sorted(out)


def items(world: World, x: Any, member: str) -> list[tuple[int | None, tuple[int, ...]]]:
    """The items of a source for one member of its family: the row (None without rows) and the objects."""
    if isinstance(x, Actions):
        return sorted({(None, objects) for name, objects in world.actions if name == member}, key=lambda i: i[1])
    if isinstance(x, Items):
        return [(row, ()) for row in world.items[x.rows][x.skip:]]
    if isinstance(x, Ends):
        return [(Pair(*pair), ()) for pair in pairs(world, x)]
    if isinstance(x, RowActions):
        done = [(row, world.rows[x.rows][row]["action"]) for row in world.items[x.rows]]
        rows = [(row, did[1]) for row, did in done if did is not None and did[0] == member]
        if x.ref is None:
            return rows
        named = {(named_row(world, x.ref, row), objects) for row, objects in rows}
        return [(Named(row), objects) for row, objects in sorted(n for n in named if n[0] is not None)]
    out = []
    for row in [None] if x.rows is None else world.items[x.rows][x.skip:]:
        wanted = [mask_atoms(world, mask, row) for mask, positive in x.terms if positive]
        refused = [mask_atoms(world, mask, row) for mask, positive in x.terms if not positive]
        out += [(row, objects) for predicate, objects in sorted(set.intersection(*wanted).difference(*refused))
                if predicate == member]
    return out


def members_of(x: Any) -> tuple[str, ...]:
    return x.predicates if isinstance(x, Facts) and x.family else ()


def members(x: Any) -> tuple[str, ...]:
    """The members of a source that a relation is declared for."""
    if isinstance(x, (Items, Ends)):
        return ("",)
    return x.names if isinstance(x, (Actions, RowActions)) else tuple(p for p in x.predicates if possible(x, KIND[p]))


def plain_name(where: Home, predicate: str) -> str:
    """The plain relation of the presets for the literals or atoms of a home."""
    mask, _ = where
    if mask is None:
        return predicate
    sign = "[+]" if mask[-1] > 0 else "[-]"
    return sign + predicate + ("[" + "s" * mask[1] + "g]" if mask[0] == "goal" else "")


def identity(x: Any, member: str, where: Home | None, row: int | None, objects: tuple[int, ...]) -> tuple[Any, ...]:
    """What a node stands for, in the order of the nodes of a set."""
    if isinstance(x, Items):
        return "", x.rows, row, ()
    if isinstance(x, Actions):
        return member, "", -1, objects
    if isinstance(x, RowActions):
        return member, x.rows, row, ()
    # the rows of the inputs by name, then those of the actions
    home = "~" if where[1] == "actions" else where[1] or ""
    return plain_name(where, member), home, -1 if where[1] is None else row, objects


class Graph(NamedTuple):
    entities: list[tuple[str, Any]]
    targets: list[tuple[int, str]]
    relations: dict[str, list[tuple[int, ...]]]


def without_objects(definition: Definition, x: Any, member: str, slots: list[Any]) -> str | None:
    """What the objects of a member without any are: 'auxiliary', 'omit' (no relation) or nothing."""
    policies = [what[0] or ("arity0" if isinstance(x, Facts) and not x.sign else definition.nullary)
                for kind, *what in slots if kind == "objects"]
    if isinstance(x, (Items, Ends)) or not policies or {**ARITY, **ACTIONS}[member]:
        return None
    return policies[0]


def evaluate(definition: Definition, world: World, auxiliary: bool = False) -> Graph:
    """The graph of a world. It has the auxiliary entity (`auxiliary`) when a tuple needs it."""
    entities: list[tuple[str, Any]] = [("object", i) for i in range(world.objects)]
    relations = {}
    for template, (x, slots) in definition.relations.items():
        for member in members(x):
            policy = without_objects(definition, x, member, slots)
            if policy != "omit":
                relations[template.replace("{name}", member)] = x, member, slots, policy == "auxiliary"
    if auxiliary:
        entities.append(("auxiliary", -1))
    node: dict[tuple[Any, ...], int] = {}
    for nodes in sorted(definition.sets.values()):
        block = []
        for role, x in nodes.parts:
            for member in members(x):
                where = home(x) if isinstance(x, Facts) else None
                for row, objects in items(world, x, member):
                    block.append((identity(x, member, where, row, objects), role, reference(world, x, member, row, objects)))
        assert len({key for key, _, _ in block}) == len(block), "two nodes for one item"
        for key, role, ref in sorted(block):
            node[nodes.name, *key] = len(entities)
            entities.append((role, ref))

    def row_node(nodes: NodeSet, rows: str, row: int | None) -> int | None:
        """The node of a row, or of the action of a row of "actions"."""
        if row is None:
            return None
        if any(isinstance(s, Items) and s.rows == rows for _, s in nodes.parts):
            return node.get((nodes.name, *identity(Items(rows), "", None, row, ())))
        did = world.actions[row] if rows == "actions" else world.rows[rows][row]["action"]
        if did is None:
            return None
        member, objects = did
        if rows != "actions":
            return node.get((nodes.name, *identity(RowActions((member,), rows), member, None, row, ())))
        return node.get((nodes.name, *identity(Actions((member,), False), member, None, None, objects)))

    def named(nodes: NodeSet, column: Column, x: Any, row: Any) -> int | None:
        """The node that a reference of an item's row names."""
        if isinstance(column.to, str) and column.to != "actions":
            value = world.rows[column.rows][row][column.name]
            if value is None:
                return None
            atom, level, negative = value
            where = (("goal", level, -1 if negative else 1) if nodes.keyed() == "literals" else None), None
            return node.get((nodes.name, *identity(None, atom[0], where, None, atom[1])))
        at = row.row if isinstance(row, Named) else named_row(world, column, row)
        return row_node(nodes, column.to if column.to == "actions" else column.to.rows, at)

    def there(nodes: NodeSet, column: Column, x: Facts, member: str, row: int, objects: tuple[int, ...]) -> int | None:
        """The node of the same atom in the row that a reference names."""
        where = nodes.of_rows(column.to.rows).home_of(seen_from(x, column), member)
        at = world.rows[column.rows][row][column.name]
        return node.get((nodes.name, *identity(None, member, where, at, objects)))

    def slot(x: Any, member: str, row: Any, objects: tuple[int, ...], kind: str, *what: Any) -> tuple[Any, ...]:
        if kind == "column":
            return world.rows[x.rows][row][what[0]]
        nodes = definition.sets[what[0]]
        if kind == "ref":
            return (named(nodes, what[1], x, row),)
        if kind == "there":
            return (there(nodes, what[1], x, member, row, objects),)
        if kind == "end":
            return (row_node(nodes, x.rows_of(what[1]), getattr(row, what[1])),)
        if kind == "fixed":
            rows, index, skip = what[1:]
            held = world.items[rows][skip:]
            return (row_node(nodes, rows, held[index]) if held else None,)
        return (of(nodes, x, member, row, objects),)

    def of(nodes: NodeSet, x: Any, member: str, row: int | None, objects: tuple[int, ...]) -> int:
        if isinstance(x, Facts) and x.rows is not None and nodes.by_row(x):
            return row_node(nodes, x.rows, row)
        if isinstance(x, (Items, RowActions)):
            return row_node(nodes, x.rows, row)
        where = nodes.home_of(x, member) if isinstance(x, Facts) else None
        return node[nodes.name, *identity(x, member, where, row, objects)]

    tuples: dict[str, list[tuple[int, ...]]] = {}
    for name, (x, member, slots, uses) in relations.items():
        rows = []
        for row, objects in items(world, x, member):
            values: list[int] = []
            for kind, *what in slots:
                if kind == "objects":
                    values += [world.objects] if uses else objects
                else:
                    values += slot(x, member, row, objects, kind, *what)
            if None not in values:  # a tuple exists when every node it names does
                rows.append(tuple(values))
        tuples[name] = rows
    if not auxiliary and any(uses and tuples[name] for name, (_, _, _, uses) in relations.items()):
        return evaluate(definition, world, True)
    targets: dict[int, str] = {}
    for group, name, x in definition.groups:
        nodes = definition.sets[name]
        for source in [s for _, s in nodes.parts] if x is None else [x]:
            for member in members(source):
                for row, objects in items(world, source, member):
                    if x is None:
                        where = home(source) if isinstance(source, Facts) else None
                        entity = node[name, *identity(source, member, where, row, objects)]
                    else:
                        entity = of(nodes, source, member, row, objects)
                    assert entity not in targets, "a node is listed once"
                    targets[entity] = group
    return Graph(entities, sorted(targets.items()), tuples)


def reference(world: World, x: Any, member: str, row: int | None, objects: tuple[int, ...]) -> Any:
    """The entity_ref of a node."""
    if isinstance(x, Actions):
        return world.actions.index((member, objects))  # the first of the schemas that give it
    if row is not None:
        return row
    mask, _ = home(x)
    return world.keys((member, objects), mask[1] if mask else None, mask is not None and mask[-1] < 0)


# ------------------------------------------------------------------------------------------------ random definitions


class Random:
    """A random definition, declared for an encoder (`spec`) and here (`model`): both accept the same declarations.
    `refused` counts what was refused, `skipped` what the builder leaves to the binding of the definition, since it
    does not know the kind of a predicate that a definition names."""

    def __init__(self, rng: Any, *, inputs: bool = True, actions: bool = True, links: bool = False):
        self.rng = rng
        self.refused: collections.Counter[str] = collections.Counter()
        self.skipped = 0
        nullary = rng.choice(NULLARY)
        self.spec, self.model = encoding.EncodingSpec(nullary=nullary), Definition(nullary)
        spec = self.spec
        self.families = {name: spec.each_domain_predicate(**kinds) for name, kinds in FAMILIES.items()}
        self.families["actions"] = spec.each_normalized_action_family()
        self.states = {("state",): spec.state, ("previous",): spec.previous}
        self.keep_last, self.levels, self.log = rng.choice([1, 2, 3]), rng.choice([0, 1, 2]), None
        if inputs:
            self.states["words", "other"] = spec.input.state_words("other")
            self.log = spec.input.rows("log", keep_last=self.keep_last)
            self.seen = self.log.signed_masks("seen")
        self.sets: list[tuple[Any, NodeSet]] = []
        self.links = links
        if links:
            self.rows_inputs()
        self.pool = {kind: [self.source(kind) for _ in range(5)] for kind in rng.sample([*FAMILIES, *CHANGING], 3)}
        self.facts = [pair for pairs in self.pool.values() for pair in pairs]
        for k in range(rng.randint(1, 3)):
            self.node_set(f"n{k}")
        self.items: list[tuple[Any, Any]] = list(self.facts)
        if actions:
            self.items.append((spec.actions.of(self.families["actions"]), Actions(tuple(ACTIONS), True)))
        if inputs:
            self.items.append((self.log, Items("log")))
        for name, (handle, x) in zip(("move", "event"), self.items[len(self.facts):]):
            if rng.random() < 0.7:
                self.entities(name, handle, [(name, x)])
        if links:
            self.references()
        for k, (handle, x) in enumerate(self.items):
            self.relations_of(k, handle, x)
        for _, nodes in self.sets:
            for i in range(rng.randint(0, 2)):
                self.targets(f"g_{nodes.name}_{i}", nodes.name)

    def both(self, declare: Any, check: Any, sources: list[Any], family: tuple[str, ...] = ()) -> bool:
        """Declares for the encoder what the check lets pass; whether it did. Both refuse the same. `family`: the
        predicates of the family whose nodes are asked for, which need not have those that a source names."""
        named = {x.predicates[0] for x in sources if isinstance(x, Facts) and not x.family}
        outcomes = []
        for kind in (None, "static", "fluent", "derived"):  # a predicate that is named may be of any kind
            real = dict(KIND)
            KIND.update(dict.fromkeys(named if kind else (), kind))
            try:
                outcomes.append(check())
            except Refused as refusal:
                outcomes.append(str(refusal))
            finally:
                KIND.update(real)
        if len(set(outcomes)) > 1 or outcomes[0] and family and named & set(family):
            self.skipped += 1
            return False
        if outcomes[0] is None:
            declare()
            return True
        try:
            declare()
        except ValueError as error:
            assert str(error).startswith("mymyr: encoding: "), error
            self.refused[outcomes[0]] += 1
            return False
        raise AssertionError(f"accepted, but {outcomes[0]}: {sources}")

    def source(self, kind: str) -> tuple[Any, Facts]:
        """Random facts of a predicate or a family."""
        rng, spec = self.rng, self.spec
        family, predicates = (kind, MEMBERS[kind]) if kind in FAMILIES else (None, (kind,))
        what, arity = (self.families[kind], {}) if family else (kind, {"arity": ARITY[kind]})
        words = all(KIND[p] == "fluent" for p in predicates)
        states = [mask for mask in self.states if mask[0] != "words" or words]
        choice, sign = rng.random(), rng.choice([1, -1])

        def literals(mask: Mask) -> Any:
            if mask[0] == "items":
                return self.seen.facts(what, sign, **arity)
            return (spec.subgoal(mask[1]) if mask[1] else spec.goal).facts(what, sign, **arity)

        mask: Mask = rng.choice(states)
        if choice < 0.6:
            mask = "goal", rng.randint(0, self.levels), sign
        elif choice < 0.75 and self.log is not None and words:
            mask = "items", "log", sign
        handle = literals(mask) if literal(mask) else self.states[mask].facts(what, **arity)
        x = Facts(predicates, family, frozenset({(mask, True)}), sign if literal(mask) else 0, rows_of(mask),
                  self.skip if rows_of(mask) == "spots" else 0)
        for _ in range(rng.randint(0, 3)):
            way = rng.choice(["&", "-", "literal", *(["true_in", "false_in"] if x.sign else [])])
            mask = rng.choice(states)
            positive = {"&": True, "-": False, "true_in": x.sign > 0, "false_in": x.sign < 0, "literal": True}[way]
            if way == "literal":
                mask = "goal", rng.randint(0, self.levels), sign
            if (mask, True) in x.terms or (mask, False) in x.terms and positive is False:
                positive, way = not positive, "&" if way == "literal" else way  # the refusal, or nothing to add
                continue
            made: list[Any] = []

            def declare(way: str = way, mask: Mask = mask, handle: Any = handle, made: list[Any] = made) -> None:
                if way in ("true_in", "false_in"):
                    made.append(getattr(handle, way)(self.states[mask]))
                    return
                other = literals(mask) if literal(mask) else self.states[mask].facts(what, **arity)
                made.append(handle - other if way == "-" else handle & other)

            if self.both(declare, lambda x=x, t=(mask, positive): x.check(*t), []):
                handle = made[0]
                rows = x.rows or rows_of(mask)
                x = x._replace(terms=x.terms | {(mask, positive)}, sign=x.sign or (sign if literal(mask) else 0),
                               rows=rows, skip=self.skip if rows == "spots" else 0)
        return handle, x

    def entities(self, name: str, each: Any, parts: list[tuple[str, Any]]) -> None:
        others = [x for _, nodes in self.sets for _, x in nodes.parts]
        if self.both(lambda: self.sets.append((self.spec.entities(name, each), NodeSet(name, tuple(parts)))),
                     lambda: self.model.check_entities(parts), [*(x for _, x in parts), *others]):
            self.model.sets[name] = self.sets[-1][1]

    def node_set(self, name: str) -> None:
        """The goal of a level, its parts in a state, or some of the sources, as nodes."""
        rng, choice = self.rng, self.rng.random()
        level = rng.randint(0, self.levels)
        literals = self.spec.subgoal(level) if level else self.spec.goal

        def goals(*conditions: tuple[Mask, bool]) -> list[Facts]:
            return [Facts(tuple(ARITY), "goals", frozenset(
                {(("goal", level, sign), True), *((mask, met == (sign > 0)) for mask, met in conditions)}), sign)
                for sign in (1, -1)]

        if choice < 0.25:
            self.entities(name, literals, [(name, x) for x in goals()])
        elif choice < 0.5:
            mask = rng.choice([("state",), ("previous",)])
            done, todo = literals.split(self.states[mask])
            self.entities(name, {"done": done, "todo": todo},
                          [(role, x) for role, met in (("done", True), ("todo", False)) for x in goals((mask, met))])
        else:
            chosen = rng.sample(self.facts, rng.randint(1, 3))
            self.entities(name, {f"r{i}": handle for i, (handle, _) in enumerate(chosen)},
                          [(f"r{i}", x) for i, (_, x) in enumerate(chosen)])

    def relations_of(self, k: int, handle: Any, x: Any) -> None:
        """A relation of the node of the source in each set that holds its items, and one of all of them and the
        objects in a random order."""
        family = getattr(x, "family", None)
        token = self.families["actions" if family is True else family].name if family else ""
        suffix = "{name}" if family else ""
        item = handle.item if isinstance(x, Items) else handle
        slots = []
        if not isinstance(x, (Items, Ends)):
            policy = self.rng.choice([None, None, *NULLARY])
            slots.append((("objects", policy), handle.objects if policy is None else handle.objects_as(policy)))
        if self.links:
            slots += self.links_of(k, handle, x, token, suffix)
        for handles, nodes in self.sets if not isinstance(x, Ends) and not getattr(x, "ref", None) else []:
            name = f"one{k}_{nodes.name}_"
            if self.both(lambda: self.spec.relation(name + token, handle, handles[item]),
                         lambda: self.model.check_node(nodes, x), [x, *(s for _, s in nodes.parts)], members_of(x)):
                self.model.relations[name + suffix] = x, [("node", nodes.name)]
                slots.append((("node", nodes.name), handles[item]))
        self.rng.shuffle(slots)
        empty = isinstance(x, Facts) and not x.family and not ARITY[x.predicates[0]]
        if len(slots) > 1 or slots and not empty:  # a relation without slots is one of a state fact
            slots = slots[:6]
            self.spec.relation(f"all{k}_" + token, handle, [slot for _, slot in slots])
            self.model.relations[f"all{k}_" + suffix] = x, [name for name, _ in slots]

    def rows_inputs(self) -> None:
        """Rows with states, and rows that name them, actions and nodes."""
        rng, spec = self.rng, self.spec
        self.keeps, self.skip = {name: rng.choice([None, 2, 3]) for name in ("spots", "edges")}, rng.choice([0, 0, 1])
        spots, self.edges = (spec.input.rows(name, keep_last=keep) for name, keep in self.keeps.items())
        self.spots, state = spots[self.skip:], spots.states("state")
        self.about = spots.objects("about", 2)
        self.columns: list[tuple[Any, Column]] = []
        self.optional: dict[str, bool] = {}
        whole = Items("spots"), spots
        source = rng.choice([whole, (Items("spots", self.skip), self.spots)])
        for name, (to, handle) in (("src", source), ("dst", whole), ("act", ("actions", spec.actions))):
            self.optional[name] = rng.random() < 0.5
            self.columns.append((self.edges.ref(name, handle, self.optional[name]), Column(name, "edges", to)))
        src, dst = self.columns[0][0], self.columns[1][0]
        self.states["row", "spots"] = state[self.spots] if self.skip else state
        self.states["named", "edges", "src", "spots"] = state[src]
        self.states["named", "edges", "dst", "spots"] = state[dst]
        self.states["after", "actions"] = spec.actions.after

    def references(self) -> None:
        """Nodes of rows, references to node sets, and the items of rows that are no facts."""
        rng, names = self.rng, tuple(ACTIONS)
        did = self.edges.bindings("action").of(self.families["actions"])
        if rng.random() < 0.8:
            view = rng.choice([(self.spots, Items("spots", self.skip)), (self.edges, Items("edges"))])
            for name, (handle, x) in (("spot", (self.spots, Items("spots", self.skip))), ("step", view)):
                self.entities(name, handle, [(name, x)])
        if rng.random() < 0.5:
            self.entities("did", did, [("did", RowActions(names, "edges"))])
        for handles, nodes in self.sets:
            name = f"to_{nodes.name}"

            def declare(handles: Any = handles, nodes: NodeSet = nodes, name: str = name) -> None:
                ref = self.edges.ref(name, handles, self.optional[name])
                self.columns.append((ref, Column(name, "edges", nodes.name)))

            def check(nodes: NodeSet = nodes) -> None:
                if nodes.keyed() is None:
                    raise Refused("neither literals nor atoms")

            self.optional[name] = rng.random() < 0.5
            self.both(declare, check, [])
        (src, to_src), (dst, to_dst) = self.columns[:2]
        self.items += [(self.spots, Items("spots", self.skip)), (self.edges, Items("edges")),
                       (did, RowActions(names, "edges")), (did.distinct(dst), RowActions(names, "edges", to_dst))]
        a, b = rng.randint(0, 2), rng.randint(0, 2)
        pair = self.edges.distinct(src, dst)
        up = "edges", 0
        self.items += [(self.spots.pairs(a, b), Ends("spots", self.skip, "pairs", (a, b))),
                       (pair, Ends(*up, "distinct", (to_src, to_dst))),
                       (pair.siblings(), Ends(*up, "siblings", (to_src, to_dst))),
                       (pair.cousins(), Ends(*up, "cousins", (to_src, to_dst)))]

    def links_of(self, k: int, handle: Any, x: Any, token: str, suffix: str) -> list[Any]:
        """The slots over other rows, actions and nodes that a relation over a source can have, each in a relation of
        its own, too."""
        rows, out = getattr(x, "rows", None), []

        def offer(name: str, slot: tuple[Any, ...], handles: Any, key: Any, check: Any, sources: list[Any]) -> None:
            nodes = self.model.sets[slot[1]]
            name = f"{name}{k}_{nodes.name}_"
            if self.both(lambda: self.spec.relation(name + token, handle, handles[key()]), check,
                         [*sources, *(s for _, s in nodes.parts)], members_of(x)):
                self.model.relations[name + suffix] = x, [slot]
                out.append((slot, handles[key()]))

        def needs(holds: bool) -> None:
            if not holds:
                raise Refused("no reference to the set")

        for handles, nodes in self.sets:
            over = any(isinstance(s, Items) and s.rows == "spots" for _, s in nodes.parts)
            for ref, column in self.columns if rows == "edges" and not isinstance(x, Ends) else []:
                fits = column.to == nodes.name if isinstance(column.to, str) and column.to != "actions" else (
                    over if column.to != "actions" else nodes.by_row(Items("actions")))
                fits = fits and getattr(x, "ref", None) in (None, column)
                offer(f"ref_{column.name}", ("ref", nodes.name, column), handles, lambda ref=ref: ref,
                      lambda fits=fits: needs(fits), [])
                if isinstance(x, Facts) and isinstance(column.to, Items):

                    def check(nodes: NodeSet = nodes, column: Column = column) -> None:
                        y = seen_from(x, column)
                        kinds = [p for p in x.predicates if possible(x, KIND[p])]
                        if not kinds:
                            raise Refused("no item")
                        needs(None not in [nodes.of_rows(y.rows).home_of(y, p) for p in kinds])

                    offer(f"there_{column.name}", ("there", nodes.name, column), handles, lambda ref=ref: (ref, handle),
                          check, [x])
            if isinstance(x, Ends):
                over_ends = over if x.kind != "pairs" else any(
                    isinstance(s, Items) and s.rows == x.rows and s.skip <= x.skip for _, s in nodes.parts)
                for side in ("left", "right"):
                    offer(side, ("end", nodes.name, side), handles, lambda side=side: getattr(handle, side),
                          lambda: needs(over_ends), [])
            if self.rng.random() < 0.3:
                index = self.rng.choice([0, -1])
                offer("fixed", ("fixed", nodes.name, "spots", index, self.skip), handles, lambda: self.spots[index],
                      lambda: needs(over), [])
        if rows == "spots" and isinstance(x, (Items, Facts)):
            out.append((("column", "about"), self.about))
        return out

    def targets(self, group: str, name: str) -> None:
        """Every node of a set, or the nodes of the items of a random source, as a group of targets."""
        handles, nodes = next(pair for pair in self.sets if pair[1].name == name)
        handle, x = self.rng.choice([(None, None), *self.facts])
        parts = [s for _, s in nodes.parts]
        if self.both(lambda: self.spec.targets(group, handles if x is None else handles[handle]),
                     lambda: self.model.check_targets(nodes, x), [*parts, *([x] if x else []), *(
                         g[2] for g in self.model.groups if g[1] == name and g[2])], members_of(x)):
            self.model.groups.append((group, name, x))


# ------------------------------------------------------------------------------------------------ random graphs


@functools.cache
def table(atoms: str = "dense") -> Any:
    domain = mymyr.Domain.from_string(DOMAIN)
    return rl.TaskTable([mymyr.Task(domain.instantiate_string(p), atoms=atoms) for p in PROBLEMS])


@functools.cache
def instance(task_id: int) -> tuple[int, dict[Atom, tuple[int, bool]], dict[str, list[tuple[int, ...]]]]:
    """The objects of an instance, the slots of its atoms and its static atoms."""
    source = table()
    objects = int(source.num_objects[task_id])
    atoms = [(p, o) for p, k in ARITY.items() for o in itertools.product(range(objects), repeat=k)]
    names = source.predicate_names
    padded = np.array([[*o, *(-1,) * (3 - len(o))] for _, o in atoms], np.int32)
    kinds, slots = encoding.literal_slots(source, np.array([names.index(p) for p, _ in atoms], np.int32), padded,
                                          np.full(len(atoms), task_id, np.int32))
    found = {atom: (int(slot), KIND[atom[0]] == "derived") for atom, slot in zip(atoms, slots.tolist()) if slot >= 0}
    static = {("road", (0, 1)), ("road", (1, 2)), ("road", (1, 1)), ("big", (2,))} if task_id == 0 else {
        ("road", (1, 0)), ("big", (0,)), ("big", (1,))}
    del kinds
    return objects, found, {p: sorted(o for q, o in static if q == p) for p, _ in STATIC}


class Call(NamedTuple):
    """Random graphs: what `encode` is given for each, and what each graph is."""
    encoder: Any
    words: np.ndarray
    task_ids: np.ndarray
    previous: np.ndarray
    literals: list[list[list[Any]]]  # per row the literals of its goal and of each layer
    inputs: dict[str, Any]
    actions: bool
    worlds: list[World]
    # of the rows: "padded", "ragged" or "ring", the room beyond the most rows, and a value of each column
    forms: dict[str, tuple[str, int, dict[str, Any]]] = {}

    def arguments(self, first: int = 0, last: int | None = None) -> dict[str, Any]:
        """The arguments of `encode` for some of the rows."""
        rows = slice(first, last)
        ids, literals, schema = self.task_ids[rows], self.literals[rows], self.encoder.schema
        out: dict[str, Any] = {"states": self.words[rows], "task_ids": ids, "goals": encoding.goal_masks(
            self.encoder, [row[0] for row in literals], ids, fixed="encode")}
        if schema.options["max_goal_level"]:
            out["subgoals"] = encoding.subgoal_masks(self.encoder, [row[1:] for row in literals], ids, fixed="encode")
        if schema.reads_previous:
            out["previous"] = self.previous[rows]
        if self.inputs:
            log = self.inputs["log"]
            out["inputs"] = {"other": self.inputs["other"][rows], "log": {
                "count": log["count"][rows], "seen": {sign: words[rows] for sign, words in log["seen"].items()}}}
        for name, form in self.forms.items():
            out["inputs"][name] = rows_arrays([world.rows[name] for world in self.worlds[rows]], *form)
            if name == "spots" and form[0] == "ring":
                out["inputs"][name]["first"] = np.array([world.first for world in self.worlds[rows]], np.int32)
        if self.actions:
            out["actions"] = rl.expand(table(), out["states"], ids)
        return out

    def encode(self, encoder: Any = None, **more: Any) -> Any:
        return (encoder or self.encoder).encode(**self.arguments(), **more)


def text(atom: Atom) -> str:
    predicate, objects = atom
    return "(" + " ".join([predicate, *("abc"[o] for o in objects)]) + ")"


def words_of(atoms: list[set[Atom]], ids: Any) -> np.ndarray:
    """The state words of sets of atoms."""
    out = np.zeros((len(atoms), table().words), np.uint64)
    for words, held, task_id in zip(out, atoms, ids):
        slots = instance(int(task_id))[1]
        for atom in held:
            if KIND[atom[0]] == "fluent":
                words[slots[atom][0] // 64] |= np.uint64(1) << np.uint64(slots[atom][0] % 64)
    return out


def with_fixed(atoms: set[Atom], task_id: int) -> set[Atom]:
    """The atoms of a state: with the static ones and those that the axioms derive."""
    objects, _, static = instance(task_id)
    reach = {o for p, o in atoms if p == "link"}
    while more := {(a, c) for a, b in reach for d, c in reach if b == d} - reach:
        reach |= more
    lit = {("lit", ())} if ("open", ()) in atoms and any(p == "at" for p, _ in atoms) else set()
    return atoms | {(p, o) for p, rows in static.items() for o in rows} | {("reach", o) for o in reach} | lit


def rows_arrays(graphs: list[list[dict[str, Any]]], form: str, room: int, columns: dict[str, Any]) -> dict[str, Any]:
    """The arrays of an input of the rows of each graph. What lies past the rows of a graph is no valid value."""
    count = np.array([len(rows) for rows in graphs], np.int32)
    most = int(count.max(initial=0)) + room
    every = [row["arrays"] for rows in graphs for row in rows]
    first_rows = [(g, k) for g, rows in enumerate(graphs) for k in range(len(rows))]
    out: dict[str, Any] = {"offsets": np.concatenate([[0], np.cumsum(count)]).astype(np.int32)}
    head = np.arange(len(graphs), dtype=np.int32) % max(most, 1)
    if form != "ragged":
        out = {"count": count} | ({"head": head} if form == "ring" else {})

    def column(values: list[Any], like: np.ndarray) -> np.ndarray:
        if form == "ragged":
            return np.array(values, like.dtype).reshape(len(values), *like.shape)
        padded = np.full((len(graphs), most, *like.shape), -7 if like.dtype == np.int32 else ~np.uint64(0), like.dtype)
        for (g, k), value in zip(first_rows, values):
            padded[g, (k + head[g]) % most if form == "ring" else k] = value
        return padded

    for name, like in columns.items():
        out[name] = column([values[name] for values in every], like)
    return out


def state_of(words: np.ndarray, task_id: int) -> set[Atom]:
    """The atoms of a state from its words."""
    held = {atom for atom, (slot, derived) in instance(task_id)[1].items()
            if not derived and int(words[slot // 64]) >> slot % 64 & 1}
    return with_fixed(held, task_id)


def random_rows(rng: Any, definition: Random, call: Call, after: list[list[set[Atom]]]) -> None:
    """Gives the worlds of a call rows of the two inputs of a definition with links, and the states of the actions."""
    ids, width = call.task_ids.tolist(), table().label_width
    form = rng.choice(["padded", "ragged", "ring"])
    zero = np.zeros((), np.int32)
    refs = {column.name: column for _, column in definition.columns}
    call.forms["spots"] = form, rng.randint(0, 2), {
        "state": np.zeros(table().words, np.uint64), "about": np.zeros(2, np.int32)}
    call.forms["edges"] = rng.choice(["padded", "ragged", "ring"]), rng.randint(0, 2), {
        **dict.fromkeys(refs, zero), "action.schema": zero, "action.binding": np.zeros(width, np.int32)}
    for g, i in enumerate(ids):
        world, (objects, slots, static) = call.worlds[g], instance(i)
        universe = [a for a in sorted(slots) if KIND[a[0]] == "fluent"]
        first = rng.choice([0, 3]) if form == "ring" else 0
        spots = []
        for _ in range(rng.choice([0, 1, 3, 5])):
            held = {a for a in universe if rng.random() < 0.3}
            about = tuple(rng.randrange(objects) for _ in range(2))
            spots.append({"state": with_fixed(held, i), "about": about,
                          "arrays": {"state": words_of([held], [i])[0], "about": about}})
        choices: dict[str, list[Any]] = {}
        for name, column in refs.items():
            optional = [(None, -1)] if definition.optional[name] else []
            if column.to == "actions":
                choices[name] = [(k, k) for k in range(len(world.actions))]
            elif isinstance(column.to, Items):
                choices[name] = [(p, first + p) for p in range(len(spots))]
                optional += [(None, first - 1)] if first else []
            else:
                literals = definition.model.sets[column.to].keyed() == "literals"
                named = [(a, rng.randint(0, 3) if literals else 0, literals and rng.random() < 0.5)
                         for a in sorted(slots)]
                choices[name] = [(value, world.keys(*value)) for value in named]
            choices[name] += optional
        edges = []
        for _ in range(rng.choice([0, 2, 4, 6]) if all(choices.values()) else 0):
            row: dict[str, Any] = {}
            arrays = dict.fromkeys(refs)
            for name, offered in choices.items():
                row[name], arrays[name] = rng.choice(offered)
            schema = rng.randrange(-1, len(table().schema_names))
            arity = int(table().schema_arities[schema]) if schema >= 0 else 0
            did = tuple(rng.randrange(objects) for _ in range(arity))
            row["action"] = (table().schema_names[schema], did) if schema >= 0 else None
            arrays["action.schema"], arrays["action.binding"] = schema, (*did, *(-1,) * (width - arity))
            edges.append({**row, "arrays": arrays})
        world.rows.update(spots=spots, edges=edges, actions=[{"state": held} for held in after[g]])
        for name, keep in definition.keeps.items():
            count = len(world.rows[name])
            world.items[name] = list(range(0 if keep is None else max(0, count - keep), count))
        world.items["actions"] = [k for k, did in enumerate(world.actions) if world.actions.index(did) == k]
        world.fixed.update((p, o) for p, rows in static.items() for o in rows)
        call.worlds[g] = world._replace(first=first)


def random_call(rng: Any, definition: Random, encoder: Any, graphs: int, *, fixed: bool = True) -> Call:
    """Random graphs for the encoder of a definition: arbitrary states, goals, subgoal layers and item masks. `fixed`:
    the goals and layers have static literals, too."""
    source = table()
    ids = np.array([rng.randrange(len(PROBLEMS)) for _ in range(graphs)], np.int32)
    universe = [sorted(instance(i)[1]) for i in range(len(PROBLEMS))]

    def fluents(share: float) -> list[set[Atom]]:
        return [{a for a in universe[i] if KIND[a[0]] == "fluent" and rng.random() < share} for i in ids]

    states = {mask: fluents(rng.choice([0.2, 0.5])) for mask in (("state",), ("previous",), ("words", "other"))}
    words = {mask: words_of(atoms, ids) for mask, atoms in states.items()}
    worlds = [World(instance(i)[0], {mask: with_fixed(atoms[g], i) for mask, atoms in states.items()}, {}, {}, [], None,
                    {}, set())
              for g, i in enumerate(ids.tolist())]

    # goals and layers with literals of every kind, those of fixed truth included
    def literals(i: int) -> dict[int, set[Atom]]:
        objects = instance(i)[0]
        atoms = list(universe[i])
        if fixed:
            atoms += [(p, o) for p, k in STATIC for o in itertools.product(range(objects), repeat=k)]
        return {sign: {a for a in atoms if rng.random() < 0.2} for sign in (1, -1)}

    levels = range(encoder.schema.options["max_goal_level"] + 1)
    goals = [[literals(i) for _ in levels] for i in ids.tolist()]
    as_literals = [[[source.tasks[i].literal(text(a) if sign > 0 else f"(not {text(a)})") for sign, atoms in
                     level.items() for a in sorted(atoms)] for level in row] for i, row in zip(ids.tolist(), goals)]
    inputs: dict[str, Any] = {}
    call = Call(encoder, words["state",], ids, words["previous",], as_literals, inputs, encoder.schema.reads_actions,
                worlds, {})
    constants: list[dict[Any, int]] = [{} for _ in worlds]
    arguments = call.arguments()
    for first, given in ((0, arguments["goals"]), (1, arguments.get("subgoals"))):
        rows = None if given is None else given.constants
        for g, listed in enumerate([] if rows is None else np.asarray(rows).tolist()):
            place: collections.Counter[int] = collections.Counter()
            for layer, predicate, negative, *objects in listed:
                if predicate >= 0:
                    atom = source.predicate_names[predicate], tuple(o for o in objects if o >= 0)
                    constants[g][atom, first + layer, bool(negative)] = place[layer]
                    place[layer] += 1
    for g, world in enumerate(worlds):
        slots, static = instance(int(ids[g]))[1:]
        # the static atoms of an instance follow the predicates of the domain: its type `object`, then the others
        first, rows_before = {}, world.objects
        for predicate, rows in static.items():
            first[predicate] = rows_before
            rows_before += len(rows)

        def key(atom: Atom, level: int | None, negative: bool, g: int = g, slots: Any = slots, static: Any = static,
                first: Any = first) -> int:
            if atom in slots:
                slot, derived = slots[atom]
                return 16 * slot + 4 * (level or 0) + 2 * derived + negative
            if level is None:
                return first[atom[0]] + static[atom[0]].index(atom[1])
            return -2 - constants[g][atom, level, negative]

        world.masks.update({("goal", level, sign): atoms for level, row in enumerate(goals[g])
                            for sign, atoms in row.items()})
        worlds[g] = world._replace(keys=key)

    if definition.log is not None:
        held = 4
        count = np.array([rng.randint(0, held) for _ in ids], np.int32)
        seen = {sign: [fluents(0.2) for _ in range(held)] for sign in (1, -1)}
        inputs.update(other=words["words", "other"], log={"count": count, "seen": {
            name: np.stack([words_of(atoms, ids) for atoms in seen[sign]], 1) for name, sign in (("pos", 1), ("neg", -1))}})
        for g, world in enumerate(worlds):
            world.items["log"] = list(range(max(0, count[g] - definition.keep_last), count[g]))
            for sign in (1, -1):
                world.item_masks["items", "log", sign] = [atoms[g] for atoms in seen[sign]]
    after: list[list[set[Atom]]] = [[] for _ in worlds]
    if call.actions:
        rows = arguments["actions"]
        states_after = np.asarray(rows.succ)
        offsets, schema, binding = (np.asarray(x).tolist() for x in (rows.offsets, rows.schema, rows.binding))
        for g, world in enumerate(worlds):
            for r in range(offsets[g], offsets[g + 1]):
                world.actions.append((source.schema_names[schema[r]], tuple(o for o in binding[r] if o >= 0)))
                after[g].append(state_of(states_after[r], int(ids[g])))
    if definition.links:
        random_rows(rng, definition, call, after)
    return call
