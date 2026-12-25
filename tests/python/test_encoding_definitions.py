"""Definitions with node sets: sources over states and literals, conjunctions of masks, `N[x]`, targets, and the sets of
a preset, checked against the second implementation in definition_reference.py."""

import functools
import itertools
import pickle
import random
import types

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from mymyr.encoding import EncodingSpec, FlatRelationEncoder, _call

from conftest import assert_same, text_task, walk
import definition_reference as reference
from goal_nodes_reference import graphs_of

LAYOUTS = [(layout, index) for layout in ("graph", "relation") for index in ("int32", "int64")]


def definition_of(seed, **options):
    """A random definition with its encoder, in one of the forms of a batch."""
    rng = random.Random(seed)
    definition = reference.Random(rng, **options)
    layout, index = LAYOUTS[seed % len(LAYOUTS)]
    encoder = FlatRelationEncoder(reference.table(), spec=definition.spec, layout=layout, index_dtype=index)
    return rng, definition, encoder


def assert_graphs(batch, definition, worlds):
    """The graphs of a batch are those that the second implementation gives; returns them."""
    graphs = graphs_of(batch)
    assert len(graphs) == len(worlds)
    for graph, world in zip(graphs, worlds):
        expected = reference.evaluate(definition.model, world)
        assert graph.entities == expected.entities
        assert graph.targets == expected.targets
        assert set(expected.relations) == set(batch.schema.relation_names)
        assert graph.relations == {name: rows for name, rows in expected.relations.items() if rows}
    return graphs


def needed(batch):
    """The capacities that a batch needs, to the unit."""
    out = dict(graphs=batch.num_graphs, entities=len(batch.entity_role), args=int(batch.relation_arg_offsets[-1]))
    if "target_entity" in batch.as_dict():
        out["targets"] = len(batch.target_entity)
    # The node sets of the definition: those of a preset have no arrays and no capacity of their own.
    if names := [name for name in batch.schema.spec.nodes if f"{name}_offsets" in batch.as_dict()]:
        out["collections"] = {name: len(batch.nodes(name).entity) for name in names}
    return out


def short_of(need):
    """The capacities `need` with one entry less of each kind that it has."""
    for unit in ("entities", "args", "targets"):
        if need.get(unit):
            yield {**need, unit: need[unit] - 1}
    for name, size in need.get("collections", {}).items():
        if size:
            yield {**need, "collections": {**need["collections"], name: size - 1}}


def larger(need, by=5):
    return {unit: {name: n + by for name, n in size.items()} if unit == "collections" else size + by
            for unit, size in need.items()}


def larger_of(a, b):
    """The larger capacity of each kind."""
    return {unit: larger_of(size, b[unit]) if isinstance(size, dict) else max(size, b[unit])
            for unit, size in a.items()}


def moved(value, move):
    """The arguments of an encode with `move` of each array."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {name: moved(x, move) for name, x in value.items()}
    if hasattr(value, "constants"):
        return type(value)(*(moved(x, move) for x in (value.pos, value.neg, value.derived_pos, value.derived_neg)),
                           value.unsatisfiable, constants=moved(value.constants, move))
    if hasattr(value, "binding"):  # expansion rows
        return types.SimpleNamespace(**{name: moved(getattr(value, name), move)
                                        for name in ("offsets", "schema", "binding", "parent", "succ")
                                        if getattr(value, name, None) is not None})
    return move(np.ascontiguousarray(value))


def padded(masks, room):
    """Goal masks with room for `room` constant literals per row."""
    rows, held, width = masks.constants.shape
    constants = np.concatenate([masks.constants, np.full((rows, room - held, width), -1, np.int32)], 1)
    return type(masks)(masks.pos, masks.neg, masks.derived_pos, masks.derived_neg, masks.unsatisfiable,
                       constants=constants)


def padded_rows(actions, size):
    """Expansion rows with room for `size` of them."""
    rows = {name: np.asarray(getattr(actions, name)) for name in ("schema", "binding", "parent", "succ")}
    return types.SimpleNamespace(offsets=np.asarray(actions.offsets), index=None, status=None, **{
        name: np.concatenate([x, np.full((size - len(x), *x.shape[1:]), -1).astype(x.dtype)])
        for name, x in rows.items()})


def same_room(given):
    """The arguments of several calls of one encoder and as many rows, with arrays of one shape: room for as many
    constant literals per row and as many expansion rows as any of them has."""
    for name in ("goals", "subgoals"):
        held = [x[name].constants for x in given if name in x]
        if held and held[0] is not None:
            room = max(c.shape[1] for c in held)
            for x in given:
                x[name] = padded(x[name], room)
    size = max((len(x["actions"].schema) for x in given if "actions" in x), default=0)
    for x in given:
        if "actions" in x:
            x["actions"] = padded_rows(x["actions"], size)
    return given


def one_goal_for_all():
    """The arguments of three rows with one row of goals, two literals of it static, and the encoder: a node for each
    goal literal."""
    table = reference.table()
    spec = EncodingSpec()
    fixed, open_goals = spec.goal.facts("road", 1, arity=2), spec.goal.facts("at", 1, arity=1)
    for name, want in (("fixed", fixed), ("goal", open_goals)):
        spec.relation(f"{name}_goal", want, spec.entities(name, want)[want] + want.objects)
    states = np.repeat(np.asarray(table.tasks[0].encode([table.tasks[0].initial_state])), 3, 0)
    goals = encoding.goal_masks(table, [["(road a b)", "(road b a)", "(at b)"]], [0], fixed="encode")
    return dict(states=states, task_ids=np.zeros(3, np.int32), goals=goals), FlatRelationEncoder(table, spec=spec)


@pytest.mark.parametrize("seed", range(4))
def test_random_definitions_give_the_graphs_of_the_reference(seed):
    """Sources, node sets, references and targets of random definitions, over random states, goals with literals of
    fixed truth, subgoal layers, item masks and actions; and the builder refuses exactly what the reference refuses."""
    seen, refused = {"several nodes": 0, "targets": 0, "constants": 0, "roles": set()}, set()
    for k in range(24):
        rng, definition, encoder = definition_of(100 * seed + k)
        call = reference.random_call(rng, definition, encoder, 5)
        batch = call.encode()
        for graph in assert_graphs(batch, definition, call.worlds):
            seen["targets"] += len(graph.targets)
            seen["constants"] += sum(ref < -1 for _, ref in graph.entities)
            seen["roles"] |= {role for role, _ in graph.entities}
            seen["several nodes"] += sum(len(rows) for name, rows in graph.relations.items() if len(
                definition.model.relations.get(name, definition.model.relations.get(
                    name.split("_")[0] + "_{name}", (None, ())))[1]) > 2)
        refused |= set(definition.refused)
    assert min(seen["several nodes"], seen["targets"], seen["constants"]) > 0 and len(seen["roles"]) > 3
    assert {"an item has no node", "no atom can be there"} <= refused


def check_other_paths(definition, encoder, call):
    """Exactly the capacities that a batch of four rows needs hold it and one less of any flags it; the bounds hold
    every batch; a restored definition encodes alike; single graphs collate to the batch of all, and a stream flushes
    it."""
    batch = call.encode()
    need = needed(batch)
    fixed = call.encode(capacities=need)
    assert not fixed.sizes["overflow"] and fixed.sizes["entities"] == need["entities"]
    assert fixed.sizes.get("collections", {}) == need.get("collections", {})
    assert graphs_of(fixed) == graphs_of(batch)
    for name in ("entities", "args", "targets"):
        if need.get(name):
            assert call.encode(capacities={**need, name: need[name] - 1}).sizes["overflow"]
    for name, count in need.get("collections", {}).items():
        if count:
            less = {**need["collections"], name: count - 1}
            assert call.encode(capacities={**need, "collections": less}).sizes["overflow"]
    shapes = {"log": 4} if definition.log is not None else {}
    shapes |= {name: max(len(world.rows[name]) for world in call.worlds) for name in call.forms}
    bounds = encoder.capacity_bounds(reference.table(), len(call.words), **({"input_shapes": shapes} if shapes else {}))
    assert all(bounds[name] >= need[name] for name in need if name != "collections")
    assert all(bounds["collections"][name] >= count for name, count in need.get("collections", {}).items())

    assert_same(call.encode(pickle.loads(pickle.dumps(encoder))), batch)
    restored = EncodingSpec.from_dict(definition.spec.to_dict())
    assert restored == definition.spec and restored.canonical == definition.spec.canonical

    assert_same(encoding.FlatBatch.from_arrays(encoder.schema, batch.as_dict()), batch)

    parts = [call.arguments(first, last) for first, last in ((0, 1), (1, 1), (1, 3), (3, 4))]
    assert_same(encoding.collate([encoder.encode(**part) for part in parts]), batch)
    stream = encoder.stream()
    for part in parts:
        stream.append(**part)
    assert_same(stream.flush(), batch)


@pytest.mark.parametrize("seed", range(4))
def test_other_paths_of_random_definitions(seed):
    for k in range(5):
        rng, definition, encoder = definition_of(9000 + 100 * seed + k)
        check_other_paths(definition, encoder, reference.random_call(rng, definition, encoder, 4))


def check_torch_operator(encoder, call, live):
    """mymyr::encode_flat_v2 of CPU tensors gives the graphs of a call, with more room than the batch needs and with
    `live` rows that are not alive."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")

    def tensor(array):
        array = np.ascontiguousarray(array)
        return torch.from_numpy(array.view(np.int64) if array.dtype == np.uint64 else array)

    given = call.arguments()
    rows = 3 if live else 4
    batch = encoder.encode(**{**call.arguments(0, rows)})
    capacities = {name: size + 3 if name != "collections" else {n: c + 1 for n, c in size.items()}
                  for name, size in {**needed(batch), "graphs": 4}.items()}
    capacities["graphs"] = 4
    sizes = list(_call.capacities_of(encoder, capacities))
    slots = _call.operands(encoder, given.pop("states"), given.pop("task_ids"), **given,
                           live=np.array([rows], np.int64) if live else None)
    handle = rt.register(encoder)
    try:
        out = rt.encode_flat_v2(handle, [None if slot is None else tensor(slot) for slot in slots], sizes)
    finally:
        rt.unregister(handle)
    given = encoding.DeviceFlatBatch.from_call(encoder, out, 4)
    assert graphs_of(given, rows) == graphs_of(batch) and not given.sizes["overflow"]


@pytest.mark.parametrize("live", [True, False])
def test_the_torch_operator_encodes_random_definitions_on_the_cpu(live):
    for seed in range(400, 412):
        rng, definition, encoder = definition_of(seed)
        check_torch_operator(encoder, reference.random_call(rng, definition, encoder, 4), live)


# ------------------------------------------------------------------------------------------------ written-out graphs

GRIPPER = """(define (domain two-rooms) (:requirements :strips :negative-preconditions)
 (:predicates (room ?r) (ball ?b) (gripper ?g) (at-robby ?r) (at ?b ?r) (free ?g) (carry ?o ?g))
 (:action move :parameters (?from ?to) :precondition (and (room ?from) (room ?to) (at-robby ?from))
   :effect (and (at-robby ?to) (not (at-robby ?from))))
 (:action pick :parameters (?obj ?room ?gripper)
   :precondition (and (ball ?obj) (room ?room) (gripper ?gripper) (at ?obj ?room) (at-robby ?room) (free ?gripper))
   :effect (and (carry ?obj ?gripper) (not (at ?obj ?room)) (not (free ?gripper)))))"""
PROBLEM = """(define (problem two) (:domain two-rooms) (:objects rooma roomb left right ball1 ball2)
 (:init (room rooma) (room roomb) (ball ball1) (ball ball2) (gripper left) (gripper right) (at-robby roomb)
  (at ball1 roomb) (at ball2 rooma) (free left) (free right))
 (:goal (and (at ball1 roomb) (at ball2 roomb) (not (at-robby rooma)))))"""


def two_rooms():
    return mymyr.Task(mymyr.Domain.from_string(GRIPPER).instantiate_string(PROBLEM))


def several_nodes():
    """Facts, goals and actions with nodes, in relations of one and of two nodes with and without objects."""
    spec = EncodingSpec()
    p, a, acts = spec.each_domain_predicate(static=False), spec.each_normalized_action_family(), spec.actions
    done, todo = spec.goal.split(spec.state)
    fact = spec.entities("fact", spec.state.facts(p))
    goal = spec.entities("goal", {"done": done, "todo": todo})
    move = spec.entities("move", acts.of(a))
    here = spec.state.facts(p)
    spec.relation(p.name, here, fact[here] + here.objects)
    for sign, mark in ((1, "[+]"), (-1, "[-]")):
        want = spec.goal.facts(p, sign)
        met, unmet = want.true_in(spec.state), want.false_in(spec.state)
        spec.relation("done_" + mark + p.name, met, goal[met] + met.objects)
        spec.relation("todo_" + mark + p.name, unmet, goal[unmet] + unmet.objects)
        both = want & here
        spec.relation(("meets_" if sign > 0 else "breaks_") + p.name, both, fact[both] + goal[both])
    x = acts.of(a)
    spec.relation(a.name, x, move[x] + x.objects)
    spec.targets("todo", goal[todo])
    return spec


def rows_of_open_goals():
    """`several_nodes` over states in which every number of goal literals is open, from all of them to none: the
    encoder, the arguments of calls of four rows with arrays of one shape, their batches, and capacities for each."""
    drop = """ (:action drop :parameters (?obj ?room ?gripper)
   :precondition (and (ball ?obj) (room ?room) (gripper ?gripper) (carry ?obj ?gripper) (at-robby ?room))
   :effect (and (at ?obj ?room) (free ?gripper) (not (carry ?obj ?gripper)))))"""
    task = mymyr.Task(mymyr.Domain.from_string(GRIPPER[:-1] + drop).instantiate_string(PROBLEM))
    encoder = FlatRelationEncoder(task, spec=several_nodes())
    words, seen, k = np.asarray(task.encode([task.initial_state])), set(), 0
    seen.add(words[0].tobytes())
    while k < len(words):
        for row in np.asarray(task.encode(task.successor_states(task.decode(words[k])))):
            if row.tobytes() not in seen:
                seen.add(row.tobytes())
                words = np.concatenate([words, row[None]])
        k += 1
    count = np.diff(encoder.encode(words, actions=True).target_offsets)
    of = {n: np.flatnonzero(count == n) for n in range(4)}
    assert all(len(rows) for rows in of.values())
    picks = [np.resize(of[3], 4), np.resize(of[0], 4), np.array([of[n][0] for n in (0, 3, 1, 2)]), np.resize(of[2], 4)]
    given = same_room([dict(states=words[rows], task_ids=np.zeros(4, np.int32), actions=rl.expand(task, words[rows]))
                       for rows in picks])
    host = [encoder.encode(words[rows], actions=True) for rows in picks]
    capacities = {**functools.reduce(larger_of, map(needed, host)), "graphs": 4}
    return encoder, given, host, capacities


@pytest.mark.parametrize("layout,index_dtype", LAYOUTS)
def test_relations_with_nodes_of_several_sets_on_a_small_task(layout, index_dtype):
    task = two_rooms()
    encoder = FlatRelationEncoder(task, spec=several_nodes(), layout=layout, index_dtype=index_dtype)
    words = np.asarray(task.encode([task.initial_state]))
    batch = encoder.encode(words, actions=True)
    (graph,) = graphs_of(batch)
    roles = [role for role, _ in graph.entities]
    assert roles == ["object"] * 6 + ["fact"] * 5 + ["done", "todo", "done"] + ["move"] * 4
    assert graph.targets == [(12, "todo")]
    assert graph.relations == {
        "at": [(6, 4, 1), (7, 5, 0)], "at-robby": [(8, 1)], "free": [(9, 2), (10, 3)],
        "done_[+]at": [(11, 4, 1)], "todo_[+]at": [(12, 5, 1)], "done_[-]at-robby": [(13, 0)], "meets_at": [(6, 11)],
        "move": [(14, 1, 0), (15, 1, 1)], "pick": [(16, 4, 1, 2), (17, 4, 1, 3)]}
    # the literals and atoms are named by their keys, the actions by their successors
    names = rl.as_table(task).predicate_names
    keys = encoding.literal_keys(task, np.array([names.index("at")] * 2 + [names.index("at-robby")], np.int32),
                                 np.array([[4, 1], [5, 1], [0, -1]], np.int32), np.array([True, True, False]), 0,
                                 np.zeros(3, np.int32))
    refs = [ref for _, ref in graph.entities]
    assert refs[11:14] == keys.tolist() and refs[6] == refs[11] and sorted(refs[14:]) == [0, 1, 2, 3]
    assert batch.nodes("goal").entity.tolist() == [11, 12, 13] and batch.nodes("goal").offsets.tolist() == [0, 3]
    assert [part["entity"].tolist() for part in batch.nodes("move").decode()] == [[14, 15, 16, 17]]
    assert encoder.entity_names(batch, 0)[11:14] == ["done#0", "todo#0", "done#1"]
    described = encoder.describe(batch, 0)
    assert described.relations["todo_[+]at"] == (("todo#0", "ball2", "roomb"),)
    plan = encoder.explain()
    assert plan.relation("meets_at").op == "mask_conjunction" and plan.relation("move").op == "ground_actions"
    assert plan.node("goal:todo").targets == ("todo",) and "meets_at" in plan.node("fact").relations


def test_objects_and_nodes_mix_in_any_order():
    """The objects and the nodes of any set, each any number of times."""
    task = two_rooms()
    spec = EncodingSpec()
    held, want = spec.state.facts("at", arity=2), spec.goal.facts("at", 1, arity=2)
    fact, goal = spec.entities("fact", held), spec.entities("goal", want)
    both = want & held
    spec.relation("mixed", both, both.objects + goal[both] + fact[both] + both.objects + goal[both])
    spec.relation("only", both, goal[both])
    batch = FlatRelationEncoder(task, spec=spec).encode([task.initial_state])
    (graph,) = graphs_of(batch)
    assert [role for role, _ in graph.entities[6:]] == ["fact", "fact", "goal", "goal"]
    assert graph.relations == {"mixed": [(4, 1, 8, 6, 4, 1, 8)], "only": [(8,)]}
    assert batch.schema.relation_arities == [7, 1]


@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "gripper__prob05", "philosophers__p03-phil4"])
@pytest.mark.parametrize("previous", [False, True])
def test_a_preset_written_out_gives_the_same_graphs(name, previous):
    """The relations of a preset, its goal and action nodes and their targets, as declarations of a definition."""
    parts = ("added_satisfied", "kept_satisfied", "added_unsatisfied", "kept_unsatisfied") if previous else (
        "satisfied", "unsatisfied")
    task = text_task(name)
    preset = FlatRelationEncoder(task, goal_derivations=parts, max_goal_level=1, targets=("goal", "subgoal", "action"))
    spec = EncodingSpec()
    p, a = spec.each_domain_predicate(), spec.each_normalized_action_family()
    every = spec.each_domain_predicate(types=True)
    held = spec.state.facts(every)
    spec.relation(every.name, held, held.objects_as("auxiliary"))
    suffixes = {"satisfied": "[sat]", "unsatisfied": "[unsat]", "added_satisfied": "[sat+]", "kept_satisfied": "[sat=]",
                "added_unsatisfied": "[sat-]", "kept_unsatisfied": "[unsat=]"}

    def part_of(literals, part):
        met = "unsatisfied" not in part
        literals = literals.true_in(spec.state) if met else literals.false_in(spec.state)
        if previous:
            literals = literals.true_in(spec.previous) if met == part.startswith("kept") else literals.false_in(
                spec.previous)
        return literals

    for level, kind in enumerate(("goal", "subgoal")):
        source = spec.subgoal(level) if level else spec.goal
        nodes = spec.entities("ab"[level] + "_" + kind, {f"{kind}_{part}": part_of(source, part) for part in parts})
        for part, sign in itertools.product(parts, (1, -1)):
            x = part_of(source.facts(p, sign), part)
            template = ("[+]" if sign > 0 else "[-]") + p.name + ("[sg]" if level else "[g]") + suffixes[part]
            spec.relation(template, x, nodes[x] + x.objects)
        for part in parts:
            spec.targets(f"{kind}_{part}", nodes[part_of(source, part)])
    acts = spec.actions.of(a)
    moves = spec.entities("c_action", {"action": acts})
    spec.relation(a.qualified_name, acts, moves[acts] + acts.objects_as("arity0"))
    spec.targets("action", moves)
    by_hand = FlatRelationEncoder(task, spec=spec)
    assert by_hand.relation_names == [name for name in preset.relation_names if not name.endswith("[hist]")]

    states = walk(task, steps=6, seed=3, walks=1)
    words = np.asarray(task.encode(states))
    goals = encoding.subgoal_masks(preset, [[[task.literal(str(atom)) for atom in list(states[-1].atoms())[:3]]]] * len(
        states))
    call = {"actions": True, "subgoals": goals, **({"previous": np.roll(words, 1, 0)} if previous else {})}
    assert graphs_of(by_hand.encode(words, **call)) == graphs_of(preset.encode(words, **call))


# ------------------------------------------------------------------------------------------------ the sets of a preset


def test_a_definition_names_the_nodes_of_its_preset():
    """`spec.nodes[name]` are the nodes that a preset gives its goals, subgoals and actions, for relations and targets
    of a definition beside sets of its own."""
    task = two_rooms()
    spec = EncodingSpec.preset(nodes=("object", "goal", "action"), targets=("goal_unsatisfied",))
    assert list(spec.nodes) == ["goal", "action"] and "subgoal" not in spec.nodes
    goal, action = spec.nodes["goal"], spec.nodes["action"]
    fact = spec.entities("fact", spec.state.facts("at", arity=2))
    met = spec.goal.facts("at", 1, arity=2) & spec.state.facts("at", arity=2)
    spec.relation("met_by", met, goal[met] + fact[met])
    does = spec.actions.of(spec.each_normalized_action_family())
    spec.relation("does_" + spec.each_normalized_action_family().name, does, does.objects + action[does])
    spec.targets("move", action)
    encoder = FlatRelationEncoder(task, spec=spec)
    batch = encoder.encode([task.initial_state], actions=True)
    (graph,) = graphs_of(batch)
    roles = [role for role, _ in graph.entities]
    assert roles[6:] == ["goal_satisfied", "goal_unsatisfied", "goal_satisfied"] + ["action"] * 4 + ["fact"] * 2
    assert graph.relations["met_by"] == [(6, 13)] and graph.relations["does_move"] == [(1, 0, 9), (1, 1, 10)]
    assert graph.targets == [(7, "goal_unsatisfied"), (9, "move"), (10, "move"), (11, "move"), (12, "move")]
    for key in ("goal", action):
        with pytest.raises(ValueError, match="is a node set of the preset: a batch tells its nodes by entity_role"):
            batch.nodes(key)
    with pytest.raises(ValueError, match="subgoal"):
        spec.nodes["subgoal"]

    clash = EncodingSpec.preset(targets=("goal",))
    with pytest.raises(ValueError, match=r"entities open: .* already has nodes in goal, and an item has one node: use "
                                         r"spec.nodes\[\"goal\"\]"):
        clash.entities("open", clash.goal.false_in(clash.state))
        FlatRelationEncoder(task, spec=clash)


# ------------------------------------------------------------------------------------------------ refusals


def refusals():
    def twice(spec):
        spec.entities("goal", spec.goal)
        spec.entities("open", spec.goal.false_in(spec.state))

    def shared_sources(spec):
        spec.entities("goal", {"all": spec.goal, "open": spec.goal.false_in(spec.state)})

    def not_contained(spec):
        goal = spec.entities("goal", spec.goal.false_in(spec.state))
        x = spec.goal.facts("at", 1, arity=2)
        spec.relation("wants", x, goal[x] + x.objects)

    def goal_as_fact(spec):
        fact = spec.entities("fact", spec.state.facts("at", arity=2))
        x = spec.goal.facts("at", 1, arity=2)
        spec.relation("wants", x, fact[x] + x.objects)

    def two_homes(spec):
        nodes = spec.entities("n", [spec.goal.facts("at", 1, arity=2), spec.state.facts("at", arity=2)])
        x = spec.goal.facts("at", 1, arity=2) & spec.state.facts("at", arity=2)
        spec.relation("met", x, nodes[x])

    def other_item(spec):
        goal = spec.entities("goal", spec.goal)
        x, y = spec.goal.facts("at", 1, arity=2), spec.goal.facts("at", -1, arity=2)
        spec.relation("wants", x, goal[y] + x.objects)

    def two_groups(spec):
        goal = spec.entities("goal", spec.goal)
        spec.targets("every", goal)
        spec.targets("open", goal[spec.goal.false_in(spec.state)])

    def nothing_left(spec):
        x = spec.state.facts("at", arity=2) - spec.previous.facts("at", arity=2)
        x & spec.previous.facts("at", arity=2)

    def too_many(spec):
        x = spec.goal.facts("at", 1, arity=2).true_in(spec.state).false_in(spec.previous)
        for name in ("a", "b"):
            x = x.true_in(spec.input.state_words(name))

    def two_conditions(spec):
        at = spec.state.facts("at", arity=2)
        at - (spec.previous.facts("at", arity=2) & spec.goal.facts("at", 1, arity=2))

    def static_difference(spec):
        x = spec.state.facts("room", arity=1) - spec.previous.facts("room", arity=1)
        spec.relation("new", x, x.objects)

    def two_predicates(spec):
        spec.state.facts("at", arity=2) & spec.previous.facts("carry", arity=2)

    return {
        "twice": (twice, "already ha.* nodes in goal, and an item has one node"),
        "shared_sources": (shared_sources, "entities goal: .* two of (the|its) sources"),
        "not_contained": (not_contained, "relation wants: not every item is one of the nodes goal: write the inters"),
        "goal_as_fact": (goal_as_fact, "relation wants: not every item is one of the nodes fact: write the intersect"),
        "two_homes": (two_homes, r"an item has two nodes in n, one as \[\+\].*\[g\] and one as .*: use two sets"),
        "other_item": (other_item, "relation 'wants': .*an invalid projection"),
        "two_groups": (two_groups, "targets open: .*every"),
        "nothing_left": (nothing_left, "no atom can be in "),
        "too_many": (too_many, "more than 4 masks"),
        "two_conditions": (two_conditions, "declare a relation per part"),
        "static_difference": (static_difference, "room"),
        "two_predicates": (two_predicates, "are over different predicates"),
    }


@pytest.mark.parametrize("case", list(refusals()))
def test_a_declaration_that_cannot_hold_says_why(case):
    declare, message = refusals()[case]
    spec = EncodingSpec()
    with pytest.raises(ValueError, match="mymyr: encoding: .*" + message):
        declare(spec)
        FlatRelationEncoder(two_rooms(), spec=spec)


def test_static_members_of_a_family_have_no_relation_in_a_comparison_of_states():
    task = two_rooms()
    spec = EncodingSpec()
    p = spec.each_domain_predicate()
    new = spec.state.facts(p) - spec.previous.facts(p)
    spec.relation("new_" + p.name, new, new.objects)
    want = spec.goal.facts(p, 1).true_in(spec.state).false_in(spec.previous)
    spec.relation("reached_" + p.name, want, want.objects)
    names = FlatRelationEncoder(task, spec=spec).relation_names
    changing = ["at", "at-robby", "carry", "free"]
    assert names == [f"new_{n}" for n in changing] + [f"reached_{n}" for n in changing]


def tuples_of_actions(options=None):
    """The states of the instances and an encoder of a relation over the objects of the actions: no node set and no
    conjunction, alone or beside the relations of a preset."""
    table = reference.table()
    spec = EncodingSpec() if options is None else EncodingSpec.preset(**options)
    action = spec.each_normalized_action_family()
    does = spec.actions.of(action)
    spec.relation("does_" + action.name, does, does.objects_as("arity0"))
    words = np.zeros((2, table.words), np.uint64)
    for row, task in zip(words, table.tasks):
        own = np.asarray(task.encode([task.initial_state]))[0]
        row[: len(own)] = own
    return dict(states=words, task_ids=np.array([0, 1], np.int32)), FlatRelationEncoder(table, spec=spec)


@pytest.mark.parametrize("options", [None, {}, {"include_actions": False}, {"targets": ("action",)}])
def test_a_definition_that_reads_only_actions_beside_its_preset_has_their_tuples(options):
    given, encoder = tuples_of_actions(options)
    table = reference.table()
    rows = rl.expand(table, *given.values())
    # two rows with the schemas that one action was split into are one item
    expected = [{(table.schema_names[rows.schema[r]], *(o for o in rows.binding[r].tolist() if o >= 0))
                 for r in range(rows.offsets[g], rows.offsets[g + 1])} for g in range(2)]
    graphs = graphs_of(encoder.encode(actions=True, **given))
    for graph, actions in zip(graphs, expected):
        held = [(name.removeprefix("does_"), *row) for name, tuples in graph.relations.items()
                if name.startswith("does_") for row in tuples]
        assert actions and sorted(held) == sorted(actions)


@pytest.mark.parametrize("kinds", [{}, {"static": False}, {"static": False, "derived": False}])
def test_the_goal_of_the_instance_is_the_same_goal_given_by_a_row(kinds):
    """The constant literals count among each other, also those that the definition has no node and no relation for: the
    static ones here, before one over an atom that no state can have."""
    table = reference.table("reachable")
    spec = EncodingSpec()
    p = spec.each_domain_predicate(**kinds)
    for name, sign in (("have", 1), ("avoid", -1)):
        want = spec.goal.facts(p, sign)
        spec.relation(f"{name}_" + p.name, want, spec.entities(name, want)[want] + want.objects)
    encoder = FlatRelationEncoder(table, spec=spec)
    texts = [["(road a b)", "(road b b)", "(at c)", "(link b c)", "(open)", "(reach a c)", "(not (at a))",
              "(not (reach c a))"], ["(big b)", "(at b)", "(not (link a b))"]]
    ids = np.array([0, 1], np.int32)
    states = [task.initial_state for task in table.tasks]
    goals = encoding.goal_masks(table, texts, ids, fixed="encode")
    own, given = (encoder.encode(states, task_ids=ids, **x).as_dict() for x in ({}, {"goals": goals}))
    assert own.keys() == given.keys()
    for name in own.keys() - {"goal_complete"}:  # a row's goal is complete, whatever the definition reads of it
        assert np.array_equal(own[name], given[name]), name


@pytest.mark.parametrize("own", [False, True])
def test_a_subgoal_repeats_a_literal_of_a_goal_that_the_definition_does_not_read(own):
    """With `repeated_literals="lowest"` a literal of the goal is no literal of the subgoal, whoever gives the goal."""
    task = reference.table().tasks[0]
    spec = EncodingSpec.preset(max_goal_level=1, repeated_literals="lowest", nullary="omit")
    for name, arity in (("open", 0), ("lit", 0), ("at", 1)):
        want = spec.subgoal(1).facts(name, 1, arity=arity)
        spec.relation("sub_" + name, want, want.objects_as("arity0") + spec.entities("n_" + name, want)[want])
    encoder = FlatRelationEncoder(task, spec=spec)
    goals = None if own else encoding.goal_masks(encoder, [["(at c)", "(open)", "(link b c)"]])
    subgoals = encoding.subgoal_masks(encoder, [[["(open)", "(lit)", "(at b)", "(at c)"]]])
    batch = encoder.encode([task.initial_state], goals=goals, subgoals=subgoals)
    assert {name: batch.relation("sub_" + name).counts().tolist() for name in ("open", "lit", "at")} == {
        "open": [0], "lit": [1], "at": [1]}


def test_predicates_without_a_slot_in_a_relation_have_no_virtual_node():
    """The tuples of `gone` have the objects alone, so the predicate of a fact that the state lost has no node."""
    task = text_task("blocks__probBLOCKS-8-0")
    spec = EncodingSpec.preset(predicate_virtual_nodes=True, goal_derivations=())
    p = spec.each_domain_predicate(static=False)
    gone = spec.previous.facts(p) - spec.state.facts(p)
    spec.relation("gone_" + p.name, gone, gone.objects)
    encoder = FlatRelationEncoder(task, spec=spec)
    first = task.initial_state
    batch = encoder.encode([task.successor_states(first)[0]], previous=[first])
    assert batch.relation("gone_handempty").counts().tolist() == [1]
    virtual = np.asarray(batch.entity_role) == encoder.schema.entity_role_names.index("predicate_virtual")
    assert set(np.flatnonzero(virtual).tolist()) <= set(np.asarray(batch.relation_args).tolist())
    names = {encoder.relation_names[r] for r in np.asarray(batch.entity_ref)[virtual]}
    assert "handempty" not in names and names >= {"clear", "holding"}


def test_targets_may_be_the_literals_that_the_items_of_an_input_hold():
    """That a named predicate may be static, whose atoms have one node per graph, does not matter to signed masks."""
    task = text_task("blocks__probBLOCKS-8-0")
    spec = EncodingSpec()
    log = spec.input.rows("log", keep_last=2)
    seen = log.signed_masks("seen")
    clear = seen.facts("clear", 1, arity=1) & spec.previous.facts("clear", arity=1)
    item = spec.entities("item", {"fact": spec.state.facts(spec.each_domain_predicate()), "event": clear})
    spec.targets("event", item[clear])
    encoder = FlatRelationEncoder(task, spec=spec)
    words = np.asarray(task.encode([task.initial_state]))
    masks = {"pos": words[:, None], "neg": np.zeros_like(words[:, None])}
    batch = encoder.encode(words, inputs={log: {"count": np.array([1], np.int32), "seen": masks}}, previous=words)
    event = encoder.schema.entity_role_names.index("event")
    held = np.asarray(batch.entity_role)[np.asarray(batch.target_entity)]
    assert len(held) == sum(atom.startswith("(clear") for atom in map(str, task.initial_state.atoms())) > 0
    assert set(held.tolist()) == {event}


def test_targets_have_the_nodes_that_the_items_have_in_the_domain():
    """`want` has the node of its literal, and in a domain where the predicate is static that of its atom as well: such
    a domain is refused, and nothing else is on its account."""
    task = reference.table().tasks[0]

    def spec_of(name):
        spec = EncodingSpec()
        want = spec.goal.facts(name, 1, arity=2) & spec.state.facts(name, arity=2)
        kept = spec.previous.facts(name, arity=2) & spec.state.facts(name, arity=2)
        item = spec.entities("item", {"want": want, "kept": kept})
        spec.targets("kept", item[kept])
        spec.targets("want", item[want])
        return spec

    encoder = FlatRelationEncoder(task, spec=spec_of("link"))
    goals = encoding.goal_masks(encoder, [["(link a b)", "(link b c)"]])
    batch = encoder.encode([task.initial_state], previous=[task.initial_state], goals=goals)
    names = encoder.schema.target_group_names
    assert [names[g] for g in np.asarray(batch.target_group)] == ["want", "kept"]
    assert len(set(np.asarray(batch.target_entity).tolist())) == 2
    with pytest.raises(ValueError, match="road"):
        FlatRelationEncoder(task, spec=spec_of("road"))


def test_the_facts_of_a_nullary_predicate_need_no_slot():
    """One tuple per graph and no argument: of the state, of state words and of conjunctions."""
    task = text_task("blocks__probBLOCKS-8-0")
    spec = EncodingSpec()
    words = spec.input.state_words("words")
    now, then = spec.state.facts("handempty", arity=0), words.facts("handempty", arity=0)
    for name, facts in (("now", now), ("then", then), ("both", now & then), ("lost", then - now)):
        spec.relation(name, facts, facts.objects)
    encoder = FlatRelationEncoder(task, spec=spec)
    rows = np.asarray(task.encode([task.initial_state, task.successor_states(task.initial_state)[0]]))
    batch = encoder.encode(rows, inputs={"words": rows[[0, 0]]})
    assert {name: batch.relation(name).counts().tolist() for name in encoder.relation_names} == {
        "now": [1, 0], "then": [1, 1], "both": [1, 0], "lost": [0, 1]}


# ------------------------------------------------------------------------------------------------ records and copies


def test_the_order_of_the_declarations_does_not_change_the_record():
    def spec_of(order, sources):
        spec = EncodingSpec()
        want, now = spec.goal.facts("at", 1, arity=2), spec.state.facts("at", arity=2)
        met, unmet = want & now, want - now
        gone, avoid = spec.previous.facts("at", arity=2) - now, spec.goal.facts("at", -1, arity=2)
        parts = [("met", met), ("unmet", unmet), ("gone", gone), ("avoid", avoid)]
        item = spec.entities("item", dict(parts[k] for k in sources))
        for group in order:
            spec.targets(group, item[{"b": met, "a": unmet, "c": gone}[group]])
        return spec

    specs = [spec_of(order, sources) for order in itertools.permutations("abc")
             for sources in ((0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1))]
    assert len({spec.fingerprint for spec in specs}) == 1
    for spec in specs:
        record = spec.to_dict()
        assert EncodingSpec.from_dict(record).to_dict() == record
        assert EncodingSpec.from_dict(record) == spec == pickle.loads(pickle.dumps(spec))


def test_equal_conjunctions_have_one_text_and_fingerprint():
    def spec_of(write):
        spec = EncodingSpec()
        x = write(spec, spec.goal.facts("at", 1, arity=2), spec.state.facts("at", arity=2),
                  spec.previous.facts("at", arity=2))
        spec.relation("r", x, x.objects)
        return spec

    specs = [spec_of(write) for write in (
        lambda spec, want, now, then: want.true_in(spec.state).false_in(spec.previous),
        lambda spec, want, now, then: (want & now) - then,
        lambda spec, want, now, then: (now - then) & want,
        lambda spec, want, now, then: want.false_in(spec.previous) & now & now)]
    assert len({spec.canonical for spec in specs}) == 1 and len({spec.fingerprint for spec in specs}) == 1
    assert EncodingSpec.from_dict(specs[0].to_dict()) == specs[0] == pickle.loads(pickle.dumps(specs[0]))


def test_a_suite_encodes_each_domain_with_its_own_nodes():
    tasks = [two_rooms(), text_task("blocks__probBLOCKS-8-0"), text_task("gripper__prob05")]
    suite = rl.TaskSuite([rl.TaskTable([task]) for task in tasks])
    ids = np.array([2, 0, 1, 0], np.int32)
    states = np.zeros((4, suite.words), np.uint64)
    for row, i in zip(states, ids):
        own = np.asarray(tasks[i].encode([tasks[i].initial_state]))[0]
        row[: len(own)] = own
    spec = several_nodes()
    batches = encoding.SuiteEncoder(suite, spec=spec).encode(states, ids, actions=True)
    for d, rows in batches.rows.items():
        table = suite.tables[d]
        own = np.ascontiguousarray(states[rows][:, : table.words])
        alone = FlatRelationEncoder(table, spec=spec).encode(own, np.asarray(suite.local_ids, np.int32)[ids[rows]],
                                                             actions=True)
        assert_same(batches[d], alone)
        assert len(alone.nodes("goal").entity) > 0


def test_a_stream_keeps_the_derived_literals_of_an_encoder_that_reads_no_derived_atom():
    """The goals and layers of appended rows may have derived literals although no relation reads those of the state."""
    table = reference.table()
    spec = EncodingSpec()
    want = spec.goal.facts("reach", 1, arity=2)
    goal = spec.entities("goal", want)
    spec.relation("want", want, goal[want] + want.objects)
    encoder = FlatRelationEncoder(table, spec=spec)
    states = np.stack([np.asarray(task.encode([task.initial_state]))[0] for task in table.tasks])
    goals = encoding.goal_masks(table, [["(reach a c)"], ["(reach c b)", "(at a)"]], [0, 0])
    given = dict(states=states[[0, 0]], task_ids=np.zeros(2, np.int64), goals=goals)
    batch = encoder.encode(**given)
    stream = encoder.stream()
    stream.append(**given)
    assert len(batch.nodes("goal").entity) == 2
    assert_same(stream.flush(), batch)


# ------------------------------------------------------------------------------------------------ helpers of targets


def shared_nodes():
    """A preset with nodes of its goals and a definition's nodes of actions, both of them targets of one group."""
    spec = EncodingSpec.preset(nodes=("object", "goal"), targets=(), include_actions=False)
    x = spec.actions.of("move", arity=2)
    move = spec.entities("move", x)
    spec.relation("moves", x, move[x] + x.objects)
    spec.targets("choice", spec.nodes["goal"])
    spec.targets("choice", move)
    return spec


def arrays_of(place):
    """What moves an array of NumPy to a framework and a device, and the encode there."""
    framework, device = place
    if framework == "numpy":
        return np.asarray, lambda encoder, words, **given: encoder.encode(words, **given)
    if framework == "torch":
        torch = pytest.importorskip("torch")
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")

        def to(x):
            return torch.from_numpy(np.array(x.view(np.int64) if x.dtype == np.uint64 else x)).to(device)

        return to, lambda encoder, words, **given: encoder.encode(to(words), **given)
    jax = pytest.importorskip("jax")
    encoding_jax = pytest.importorskip("mymyr.encoding.jax")
    try:
        (where, *_) = jax.devices(device)
    except RuntimeError:
        pytest.skip("JAX has no CUDA device")
    to = lambda x: jax.device_put(x, where)  # noqa: E731
    return to, lambda encoder, words, **given: encoding_jax.encode(encoder, to(words.view(np.uint32)), **given)


@pytest.mark.parametrize("place", [("numpy", "cpu"), ("torch", "cpu"), ("torch", "cuda"), ("jax", "cpu"),
                                   ("jax", "cuda")], ids="-".join)
@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
def test_the_helpers_read_the_nodes_of_goals_and_actions(place, capacities):
    task = two_rooms()
    to, encode = arrays_of(place)
    words = np.asarray(task.encode([task.initial_state, *task.successor_states(task.initial_state)]))
    applicable = rl.expand(task, words)
    host = lambda x: x if isinstance(x, np.ndarray) else np.asarray(x.cpu() if hasattr(x, "cpu") else x)  # noqa: E731
    for spec, chosen in ((several_nodes(), "todo"), (shared_nodes(), "choice")):
        encoder = FlatRelationEncoder(task, spec=spec)
        room = dict(capacities={"graphs": len(words), **{unit: size for unit, size in encoder.capacity_bounds(
            task, len(words)).items() if unit != "graphs"}}) if capacities else {}
        batch = encode(encoder, words, actions=True, **room)
        want = encoder.encode(words, actions=True)
        role = np.array(encoder.schema.entity_role_names)[np.asarray(want.entity_role)]
        ref, offsets = np.asarray(want.entity_ref), np.asarray(want.target_offsets)
        # the actions: the entities, their successors and the inverse
        entities = host(encoding.action_entities(batch))
        assert entities.tolist() == np.flatnonzero(role == "move").tolist() and len(entities)
        assert host(encoding.action_indices(batch, to(entities))).tolist() == ref[entities].tolist()
        graph = np.searchsorted(np.asarray(want.entity_offsets), entities, side="right") - 1
        back = encoding.action_entities_of(batch, to(ref[entities].astype(np.int32)), to(graph.astype(np.int32)))
        assert host(back).tolist() == entities.tolist()
        # the targets: per slot the literal of a goal or the action of a move
        most = int(np.diff(offsets).max())
        slots = np.tile(np.arange(most + 1, dtype=np.int32), (len(words), 1))
        inside = slots < np.diff(offsets)[:, None]
        at = np.asarray(want.target_entity)[np.where(inside, offsets[:-1, None] + slots, 0)]
        keys = np.where(inside & (role[at] != "move"), ref[at], -1)
        np.testing.assert_array_equal(host(encoding.goal_of_target(batch, to(slots))), keys)
        mask = host(encoding.target_mask(batch, chosen))
        assert mask[: len(want.target_entity)].all() and not mask[len(want.target_entity):].any()
        if chosen == "choice":
            actions = np.where(inside & (role[at] == "move"), ref[at], -1)
            np.testing.assert_array_equal(host(encoding.action_of_target(batch, to(slots))), actions)
            targets = host(encoding.target_of_action(batch, to(np.where(actions < 0, -1, actions).astype(np.int32))))
            np.testing.assert_array_equal(targets, np.where(actions < 0, -1, slots))
            rows = host(encoding.action_rows(batch, applicable if place[0] == "numpy" else None))
            live = np.asarray(want.target_entity)
            first = np.asarray(applicable.offsets)[np.searchsorted(want.entity_offsets, live, side="right") - 1]
            np.testing.assert_array_equal(rows[: len(live)], np.where(role[live] == "move", first + ref[live], -1))
        else:
            with pytest.raises(ValueError, match="no action targets"):
                encoding.action_of_target(batch, to(slots))
        # a goal that one policy chooses is the goal of another
        first = keys[:, 0]
        if place[0] != "jax":  # its literals are read on the host
            own = encoding.goal_masks_of(encoder, to(first.astype(np.int64)))
            goal = [encoding.literal_text(encoder, [key]) for key in first]
            assert all(text and text[0] for text in goal)
            again = encode(encoder, words, actions=True, goals=own)
            assert (np.diff(host(again.target_offsets))[: len(words)] >= 0).all()


def test_actions_that_no_node_and_no_relation_reads_are_bounded_too():
    """A definition may read some actions alone: every applicable action still counts against the capacities."""
    task = two_rooms()
    spec = EncodingSpec()
    at, x = spec.state.facts("at", arity=2), spec.actions.of("move", arity=2)
    move = spec.entities("move", x)
    spec.relation("at", at, at.objects)
    spec.relation("move", x, move[x] + x.objects)
    encoder, words = FlatRelationEncoder(task, spec=spec), np.asarray(task.encode([task.initial_state]))
    exact = encoder.encode(words, actions=True)
    assert exact.nodes("move").offsets.tolist() == [0, 2] and rl.expand(task, words).total == 4
    room = {"graphs": 1, "entities": len(exact.entity_role), "args": len(exact.relation_args),
            "collections": {"move": 2}}
    batch = encoder.encode(words, actions=True, capacities=room)
    assert not batch.sizes["overflow"]
    for name, value in exact.as_dict().items():
        if np.ndim(value) and name != "sizes":
            np.testing.assert_array_equal(batch.as_dict()[name], value, err_msg=name)
