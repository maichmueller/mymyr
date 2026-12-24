"""A second implementation of relation definitions over masks, actions and sequences: sources, node sets, `N[x]`, targets.

It works on one graph at a time and on sets of ground atoms, and decides what a declaration may say by trying every
assignment of its masks. `random_definition` declares the same definition for an encoder and here; `evaluate` gives
the entities, tuples and targets of a graph by names."""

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

Mask = tuple  # ("goal", level, sign), ("items", input, sign), ("state",), ("previous",), ("words", name)
Atom = tuple[str, tuple[int, ...]]


class Refused(ValueError):
    pass


def literal(mask: Mask) -> bool:
    return mask[0] in ("goal", "items")


class Facts(NamedTuple):
    """The atoms that are in some masks and not in others, of one predicate or of each member of a family."""
    predicates: tuple[str, ...]
    family: str | None
    terms: frozenset[tuple[Mask, bool]]
    sign: int = 0  # of literals
    rows: str | None = None  # the input whose items the facts are of

    def check(self, mask: Mask, holds: bool) -> None:
        """Whether the facts can be (or not be) in one more mask."""
        terms = self.terms | {(mask, holds)}
        if (mask, not holds) in terms:
            raise Refused("no atom can be there")
        if len(terms) > MAX_TERMS:
            raise Refused("more than 4 masks")


class Actions(NamedTuple):
    names: tuple[str, ...]
    family: bool


class Items(NamedTuple):
    rows: str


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
        if isinstance(x, Items) or x.rows is not None and any(isinstance(s, Items) for _, s in self.parts):
            return any(isinstance(s, Items) for _, s in self.parts)
        found = [self.home_of(x, p) for p in x.predicates if possible(x, KIND[p])]
        if not found:
            raise Refused("no item")
        return None not in found


def overlapping(a: Any, b: Any) -> bool:
    """Whether two sources of nodes can share an item."""
    if isinstance(a, Facts) and isinstance(b, Facts):
        common = [p for p in a.predicates if covers(a, p) and covers(b, p)]
        return home(a) == home(b) and any(share(a, b, KIND[p]) for p in common)
    if isinstance(a, Actions) and isinstance(b, Actions):
        return bool(set(a.names) & set(b.names))
    return isinstance(a, Items) and isinstance(b, Items)


class Definition:
    """The declarations, each with a check that raises Refused for one that may not be made."""

    def __init__(self, nullary: str):
        self.nullary = nullary
        self.sets: dict[str, NodeSet] = {}
        self.relations: dict[str, tuple[Any, list[str]]] = {}  # name template -> source and slots,
        # ("node", set) and ("objects", nullary policy)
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
                    any(isinstance(s, Items) for _, s in nodes.parts)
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


def mask_atoms(world: World, mask: Mask, row: int | None) -> set[Atom]:
    return world.item_masks[mask][row] if mask[0] == "items" else world.masks.get(mask, set())


def items(world: World, x: Any, member: str) -> list[tuple[int | None, tuple[int, ...]]]:
    """The items of a source for one member of its family: the row (None without rows) and the objects."""
    if isinstance(x, Actions):
        return sorted({(None, objects) for name, objects in world.actions if name == member}, key=lambda i: i[1])
    if isinstance(x, Items):
        return [(row, ()) for row in world.items[x.rows]]
    out = []
    for row in [None] if x.rows is None else world.items[x.rows]:
        wanted = [mask_atoms(world, mask, row) for mask, positive in x.terms if positive]
        refused = [mask_atoms(world, mask, row) for mask, positive in x.terms if not positive]
        out += [(row, objects) for predicate, objects in sorted(set.intersection(*wanted).difference(*refused))
                if predicate == member]
    return out


def members_of(x: Any) -> tuple[str, ...]:
    return x.predicates if isinstance(x, Facts) and x.family else ()


def members(x: Any) -> tuple[str, ...]:
    """The members of a source that a relation is declared for."""
    if isinstance(x, Items):
        return ("",)
    return x.names if isinstance(x, Actions) else tuple(p for p in x.predicates if possible(x, KIND[p]))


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
    return plain_name(where, member), where[1] or "", -1 if where[1] is None else row, objects


class Graph(NamedTuple):
    entities: list[tuple[str, Any]]
    targets: list[tuple[int, str]]
    relations: dict[str, list[tuple[int, ...]]]


def without_objects(definition: Definition, x: Any, member: str, slots: list[Any]) -> str | None:
    """What the objects of a member without any are: 'auxiliary', 'omit' (no relation) or nothing."""
    policies = [policy or ("arity0" if isinstance(x, Facts) and not x.sign else definition.nullary)
                for kind, policy in slots if kind == "objects"]
    if isinstance(x, Items) or not policies or {**ARITY, **ACTIONS}[member]:
        return None
    return policies[0]


def evaluate(definition: Definition, world: World) -> Graph:
    entities: list[tuple[str, Any]] = [("object", i) for i in range(world.objects)]
    relations = {}
    for template, (x, slots) in definition.relations.items():
        for member in members(x):
            policy = without_objects(definition, x, member, slots)
            if policy != "omit":
                relations[template.replace("{name}", member)] = x, member, slots, policy == "auxiliary"
    if any(uses and items(world, x, member) for x, member, _, uses in relations.values()):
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

    def of(nodes: NodeSet, x: Any, member: str, row: int | None, objects: tuple[int, ...]) -> int:
        if isinstance(x, Facts) and x.rows is not None and any(isinstance(s, Items) for _, s in nodes.parts):
            return node[nodes.name, *identity(Items(x.rows), "", None, row, ())]
        where = nodes.home_of(x, member) if isinstance(x, Facts) else None
        return node[nodes.name, *identity(x, member, where, row, objects)]

    tuples: dict[str, list[tuple[int, ...]]] = {}
    for name, (x, member, slots, uses) in relations.items():
        rows = []
        for row, objects in items(world, x, member):
            values: list[int] = []
            for kind, name_of_set in slots:
                if kind == "node":
                    values.append(of(definition.sets[name_of_set], x, member, row, objects))
                else:
                    values += [world.objects] if uses else objects
            rows.append(tuple(values))
        tuples[name] = rows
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

    def __init__(self, rng: Any, *, inputs: bool = True, actions: bool = True):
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
            self.log = spec.input.sequence("log", keep_last=self.keep_last)
            self.seen = self.log.signed_atom_masks("seen")
        self.sets: list[tuple[Any, NodeSet]] = []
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
        x = Facts(predicates, family, frozenset({(mask, True)}), sign if literal(mask) else 0,
                  "log" if mask[0] == "items" else None)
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
                x = x._replace(terms=x.terms | {(mask, positive)}, sign=x.sign or (sign if literal(mask) else 0))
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
        if not isinstance(x, Items):
            policy = self.rng.choice([None, None, *NULLARY])
            slots.append((("objects", policy), handle.objects if policy is None else handle.objects_as(policy)))
        for handles, nodes in self.sets:
            name = f"one{k}_{nodes.name}_"
            if self.both(lambda: self.spec.relation(name + token, handle, handles[item]),
                         lambda: self.model.check_node(nodes, x), [x, *(s for _, s in nodes.parts)], members_of(x)):
                self.model.relations[name + suffix] = x, [("node", nodes.name)]
                slots.append((("node", nodes.name), handles[item]))
        self.rng.shuffle(slots)
        empty = isinstance(x, Facts) and not x.family and not ARITY[x.predicates[0]]
        if len(slots) > 1 or slots and not empty:  # a relation without slots is one of a state fact
            self.spec.relation(f"all{k}_" + token, handle, [slot for _, slot in slots])
            self.model.relations[f"all{k}_" + suffix] = x, [name for name, _ in slots]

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
    worlds = [World(instance(i)[0], {mask: with_fixed(atoms[g], i) for mask, atoms in states.items()}, {}, {}, [], None)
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
    call = Call(encoder, words["state",], ids, words["previous",], as_literals, inputs, encoder.schema.reads_actions, worlds)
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
    if call.actions:
        rows = arguments["actions"]
        offsets, schema, binding = (np.asarray(x).tolist() for x in (rows.offsets, rows.schema, rows.binding))
        for g, world in enumerate(worlds):
            for r in range(offsets[g], offsets[g + 1]):
                world.actions.append((source.schema_names[schema[r]], tuple(o for o in binding[r] if o >= 0)))
    return call
