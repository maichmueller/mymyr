"""Definitions with node sets: sources over states and literals, conjunctions of masks, `N[x]`, targets, and the sets of
a preset, checked against the second implementation in definition_reference.py."""

import itertools
import pickle
import random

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
    if names := list(batch.schema.spec.nodes):
        out["collections"] = {name: len(batch.nodes(name).entity) for name in names}
    return out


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


@pytest.mark.parametrize("seed", range(4))
def test_other_paths_of_random_definitions(seed):
    """Exactly the capacities that a batch needs hold it and one less of any flags it; the bounds hold every batch; a
    restored definition encodes alike; single graphs collate to the batch of all, and a stream flushes it."""
    for k in range(5):
        rng, definition, encoder = definition_of(9000 + 100 * seed + k)
        call = reference.random_call(rng, definition, encoder, 4)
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
        shapes = {"input_shapes": {"log": 4}} if definition.log is not None else {}
        bounds = encoder.capacity_bounds(reference.table(), len(call.words), **shapes)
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


@pytest.mark.parametrize("live", [True, False])
def test_the_torch_operator_encodes_random_definitions_on_the_cpu(live):
    """mymyr::encode_flat_v2 of CPU tensors, with more room than the batch needs and rows that are not live."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")

    def tensor(array):
        array = np.ascontiguousarray(array)
        return torch.from_numpy(array.view(np.int64) if array.dtype == np.uint64 else array)

    for seed in range(400, 412):
        rng, definition, encoder = definition_of(seed)
        call = reference.random_call(rng, definition, encoder, 4, fixed=False)
        given = call.arguments()
        given.update({name: tuple(given[name])[:4] for name in ("goals", "subgoals") if name in given})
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


# ------------------------------------------------------------------------------------------------ records and copies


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


# ------------------------------------------------------------------------------------------------------ other devices

REFUSED = "the device does not encode definitions with nodes of literals"


def met_goals(task):
    """An encoder of the goal literals that hold, and the words of the initial state."""
    spec = EncodingSpec()
    held, want = spec.state.facts("at", arity=2), spec.goal.facts("at", 1, arity=2)
    goal = spec.entities("goal", want)
    spec.relation("met", want & held, goal[want & held])
    return FlatRelationEncoder(task, spec=spec), np.asarray(task.encode([task.initial_state]))


@pytest.mark.parametrize("platform", ["cpu", "gpu"])
def test_jax_refuses_a_definition_with_nodes_of_literals(platform):
    jax = pytest.importorskip("jax")
    try:
        device = jax.devices(platform)[0]
    except RuntimeError:
        pytest.skip("needs a CUDA device")
    from mymyr.encoding import jax as mjax

    encoder, words = met_goals(two_rooms())
    halves = jax.device_put(words.view(np.uint32), device)
    with pytest.raises(ValueError, match=REFUSED):
        mjax.encode(encoder, halves, capacities={"graphs": 1, "entities": 64, "args": 64})


def test_cuda_calls_refuse_a_definition_with_nodes_of_literals():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    task = two_rooms()
    encoder, words = met_goals(task)
    words = torch.from_numpy(words.view(np.int64).copy()).cuda()
    capacities = {"graphs": 1, "entities": 64, "args": 64, "collections": {"goal": 8}}
    calls = [lambda: encoder.encode(words),
             lambda: encoder.encode(words, capacities=capacities),
             lambda: encoder.device_stream(4, device=0),
             lambda: encoding.SuiteEncoder(rl.TaskSuite([rl.as_table(task)]), spec=encoder.spec).encode(
                 words, torch.zeros(1, dtype=torch.int32, device="cuda"))]
    for call in calls:
        with pytest.raises(ValueError, match=REFUSED):
            call()
