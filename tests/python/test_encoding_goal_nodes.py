"""Goal and subgoal nodes of the flat encoders, whole or divided by whether the literal holds, against a reference that
builds the graphs from encoders without goal nodes (goal_nodes_reference.py): the entities with their roles and literal
keys, the relations that carry them, the targets by part, and the same batch from every way of making one."""

import random

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import text_task, walk
from goal_nodes_reference import LEVELS, Reference, graphs_of, random_literals

TASKS = ["blocks__probBLOCKS-8-0", "gripper__prob05", "philosophers__p03-phil4", "logistics00__probLOGISTICS-6-1",
         "miconic-simpleadl__s10-2"]
THREE = ("plain", "satisfied", "unsatisfied")
FORMS = {
    "every-target": dict(targets=("goal", "subgoal", "action")),
    "nodes-without-targets": dict(nodes=("object", "goal", "subgoal", "action")),
    "goals-alone": dict(targets=("goal",)),
    "open-goals": dict(nodes=("object", "goal_unsatisfied", "subgoal", "action"),
                       targets=("goal_unsatisfied", "subgoal_satisfied")),
    "one-relation": dict(goal_derivations=("satisfied",), targets=("goal_satisfied", "subgoal_satisfied")),
    "undivided": dict(nodes=("object", "goal_plain", "subgoal_plain", "action"),
                      targets=("goal_satisfied", "subgoal", "action")),
    "all-relations": dict(goal_derivations=THREE, targets=("goal", "subgoal", "action")),
    "all-relations-parts": dict(goal_derivations=THREE, targets=("goal_unsatisfied", "subgoal"),
                                nodes=("object", "goal_satisfied", "goal_unsatisfied", "subgoal", "action")),
    "plain-relation": dict(goal_derivations=("plain",), targets=("goal", "subgoal")),
    "parts-of-the-plain-relation": dict(goal_derivations=("plain",), targets=("goal_unsatisfied", "subgoal_satisfied")),
    "virtual-predicates": dict(targets=("goal", "subgoal", "action"), predicate_virtual_nodes=True),
    "without-actions": dict(targets=("goal", "subgoal_unsatisfied"), include_actions=False),
    "nullary-arity0": dict(targets=("goal", "subgoal"), nullary="arity0"),
    "nullary-omit": dict(targets=("goal", "subgoal"), nullary="omit"),
    "relation-major": dict(targets=("goal", "subgoal", "action"), layout="relation", index_dtype="int64"),
}


class Rows:
    """Rows of walks over the tasks of a table with goals, subgoal layers and histories of their own."""

    def __init__(self, tasks, seed, steps=5):
        self.table, rng = rl.TaskTable(tasks), random.Random(seed)
        self.states, self.task_ids, atoms = [], [], []
        for i, task in enumerate(self.table.tasks):
            states = walk(task, steps=steps, walks=2)
            texts = {str(a) for s in states for a in (*s.atoms(), *s.derived_atoms())}
            atoms.append(sorted(text for text in texts if "@" not in text))
            self.states += states
            self.task_ids += [i] * len(states)
        literals = lambda i, size: random_literals(self.table, rng, i, size, atoms[i])
        # a goal shares literals with the layers, so that repeated_literals has something to decide
        self.goals = [literals(i, 6) for i in self.task_ids]
        self.layers = [[literals(i, 3) + goal[:2], literals(i, 2) + goal[1:3]]
                       for i, goal in zip(self.task_ids, self.goals)]
        self.steps = [[(-k, [a for a in rng.sample(atoms[i], 2)]) for k in range(rng.randrange(4), 0, -1)]
                      for i in self.task_ids]

    def inputs(self, encoder, *names):
        out = {}
        if "goals" in names:
            out["goals"] = encoding.goal_masks(encoder, self.goals, self.task_ids, fixed="encode")
        if "subgoals" in names:
            out["subgoals"] = encoding.subgoal_masks(encoder, self.layers, self.task_ids, fixed="encode")
        if "history" in names:
            out["history"] = encoding.history_masks(encoder, self.steps, self.task_ids)
        if "actions" in names:
            out["actions"] = rl.expand(self.table, self.states, self.task_ids)
        return out


@pytest.fixture(scope="module")
def rows_of():
    cache = {}

    def make(name):
        if name not in cache:
            cache[name] = Rows([text_task(name)], seed=TASKS.index(name))
        return cache[name]

    return make


def check(encoder, rows, inputs, seen=None):
    batch = encoder.encode(rows.states, rows.task_ids, **inputs)
    expected = Reference(encoder).encode(rows.states, rows.task_ids, **inputs)
    actual = graphs_of(batch)
    assert len(actual) == len(expected)
    for g, (got, want) in enumerate(zip(actual, expected)):
        assert got.entities == want.entities, g
        assert got.targets == want.targets, g
        assert got.relations == want.relations, g
        if seen is not None:
            seen["nodes"] += sum(role.startswith(("goal", "subgoal")) for role, _ in got.entities)
            seen["constants"] += sum(ref < -1 for role, ref in got.entities if role.startswith(("goal", "subgoal")))
            seen["targets"] += len(got.targets)
    again = encoding.FlatBatch.from_arrays(encoder.schema, batch.as_dict())
    assert graphs_of(again) == actual
    return batch


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", FORMS)
def test_goal_nodes_of_rows_equal_the_reference(rows_of, name, form):
    rows, seen = rows_of(name), {"nodes": 0, "constants": 0, "targets": 0}
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    actions = ("actions",) if encoder.options["include_actions"] else ()
    for names in ((), ("goals",), ("subgoals", *actions), ("goals", "subgoals", *actions)):
        check(encoder, rows, rows.inputs(encoder, *names), seen)
    # the static predicates of the other tasks give literals of fixed truth
    assert seen["nodes"] and bool(seen["constants"]) == (name != "blocks__probBLOCKS-8-0")
    assert bool(seen["targets"]) == bool(encoder.options["targets"])


@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
@pytest.mark.parametrize("form", ["every-target", "open-goals", "undivided", "all-relations"])
def test_a_literal_of_several_levels_has_the_nodes_of_the_levels_that_list_it(rows_of, policy, form):
    for name in TASKS[:3]:
        rows = rows_of(name)
        encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, repeated_literals=policy, **FORMS[form])
        batch = check(encoder, rows, rows.inputs(encoder, "goals", "subgoals"))
        # the two copies of a literal at two levels are two nodes with two keys
        keys = [ref for g in graphs_of(batch) for role, ref in g.entities if role.startswith(("goal", "subgoal"))]
        levels = {(key >> 2) & 3 for key in keys if key >= 0}
        assert levels >= {0, 1} and (policy == "every") == any(
            len({k & ~12 for k in per}) < len(per)
            for per in ([ref for role, ref in g.entities if ref >= 0 and role.startswith(("goal", "subgoal"))]
                        for g in graphs_of(batch)))


@pytest.mark.parametrize("targets", [(), ("goal_unsatisfied", "history")])
def test_goal_nodes_with_a_history(rows_of, targets):
    for name in TASKS[:3]:
        rows = rows_of(name)
        encoder = encoding.FlatRelationEncoder(rows.table, history=True, max_goal_level=1, targets=targets,
                                               nodes=("object", "goal", "subgoal_satisfied", "action", "history"))
        inputs = rows.inputs(encoder, "goals", "subgoals", "history")
        inputs["subgoals"] = encoding.subgoal_masks(encoder, [layers[:1] for layers in rows.layers], rows.task_ids,
                                                    fixed="encode")
        check(encoder, rows, inputs)


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
def test_goal_nodes_over_the_instances_of_a_table():
    from conftest import BLOCKS

    problems = ("smedium", "probBLOCKS-8-0")
    tasks = [mymyr.Task.from_pddl(BLOCKS / "domain.pddl", BLOCKS / f"{name}.pddl") for name in problems]
    rows = Rows(tasks, seed=7)
    for form in ("every-target", "open-goals", "undivided"):
        encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
        check(encoder, rows, {})
        check(encoder, rows, rows.inputs(encoder, "goals", "subgoals", "actions"))


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
@pytest.mark.parametrize("form", FORMS)
def test_derived_literals_are_divided_by_their_truth(form):
    """beacons: ``powered`` is derived, and in the goals of the instances, of the rows and of the layers."""
    from conftest import ROOT

    pddl = ROOT / "tests/data/pddl/beacons"
    tasks = [mymyr.Task.from_pddl(pddl / "domain.pddl", pddl / name) for name in ("p01.pddl", "p02.pddl")]
    rows = Rows(tasks, seed=11)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    roles = set()
    for names in ((), ("goals",), ("goals", "subgoals")):
        batch = check(encoder, rows, rows.inputs(encoder, *names))
        derived = (batch.entity_ref >= 0) & (batch.entity_ref & 2 != 0)
        roles |= {encoder.schema.entity_role_names[code] for code in np.unique(batch.entity_role[derived])}
    # a derived literal among the nodes of every kind and part the encoder has
    wanted = {name.removesuffix("_plain") for name in encoder.options["nodes"] if name.startswith(("goal", "subgoal"))}
    assert wanted <= roles


# ------------------------------------------------------------------------------------------------ what a node is


def test_the_relations_and_roles_of_the_forms():
    task = text_task("gripper__prob05")

    def roles(**options):
        schema = encoding.EncodingSchema(task, **options)
        names = [name.removesuffix("_slot") for name in schema.slot_role_names]
        return {name: [names[r] for r in schema.relation_slot_roles[schema.relation_id(name)]]
                for name in schema.relation_names if name.startswith("[+]at[g]")}

    argument = ["argument"] * 2
    plain, sat, unsat = "[+]at[g]", "[+]at[g][sat]", "[+]at[g][unsat]"
    assert roles() == {sat: argument, unsat: argument}
    assert roles(targets=("goal",)) == {sat: ["goal_target", *argument], unsat: ["goal_target", *argument]}
    assert roles(nodes=("object", "goal_unsatisfied")) == {sat: argument, unsat: ["goal_target", *argument]}
    # the plain relation lists every goal: it has a node where every goal has one
    assert roles(goal_derivations=THREE, targets=("goal_satisfied",),
                 nodes=("object", "goal_satisfied")) == {plain: argument, sat: ["goal_target", *argument],
                                                         unsat: argument}
    assert set(map(tuple, roles(goal_derivations=THREE, targets=("goal",)).values())) == {("goal_target", *argument)}
    # the form with the node in the plain relation alone
    assert roles(goal_derivations=THREE, targets=("goal",), goal_node_in="plain") == {
        plain: ["goal_target", *argument], sat: argument, unsat: argument}


def test_the_roles_and_groups_of_the_parts_are_listed_when_goals_are_divided():
    task = text_task("gripper__prob05")
    basic = encoding.EncodingSchema(task)
    parts = encoding.EncodingSchema(task, targets=("goal", "action"))
    undivided = encoding.EncodingSchema(task, goal_derivations=("plain", "satisfied"), targets=("goal",))
    assert len(basic.entity_role_names) == len(undivided.entity_role_names) == 9
    assert len(basic.target_group_names) == len(undivided.target_group_names) == 5
    assert parts.entity_role_names[:9] == basic.entity_role_names
    assert [parts.entity_role_names.index(name) for name in (
        "goal_satisfied", "goal_unsatisfied", "subgoal_satisfied", "subgoal_unsatisfied")] == [9, 10, 15, 16]
    assert parts.target_group_names[:5] == basic.target_group_names
    assert [parts.target_group_names.index(name) for name in (
        "goal_satisfied", "goal_unsatisfied", "subgoal_satisfied", "subgoal_unsatisfied")] == [5, 6, 11, 12]


def test_a_goal_that_is_reached_changes_its_part_and_keeps_its_key():
    task = text_task("gripper__prob05")
    states = walk(task, steps=60, walks=6)
    encoder = encoding.FlatRelationEncoder(task, targets=("goal",))
    parts = {}
    for graph in graphs_of(encoder.encode(states)):
        assert [group for _, group in graph.targets] == [graph.entities[e][0] for e, _ in graph.targets]
        goals = {ref: role for role, ref in graph.entities if role.startswith("goal")}
        assert len(goals) == len(task.encoding_goal)
        for key, role in goals.items():
            parts.setdefault(key, set()).add(role)
    assert len(parts) == len(task.encoding_goal)
    assert set().union(*parts.values()) == {"goal_satisfied", "goal_unsatisfied"}


def test_the_names_of_goal_nodes_are_their_literals(rows_of):
    rows = rows_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, targets=("goal", "subgoal_unsatisfied"))
    batch = encoder.encode(rows.states, rows.task_ids, **rows.inputs(encoder, "goals", "subgoals"))
    for g in range(len(rows.states)):
        names = encoder.entity_names(batch, g)
        listed = {(name, level) for level, literals in enumerate([rows.goals[g], *rows.layers[g]]) for name in literals
                  if "(object " not in name and "(number " not in name}  # the top types have no goal relations
        text = {f"[{'-' if name.startswith('(not ') else '+'}]"
                f"{name.removeprefix('(not ').replace('))', ')')}{LEVELS[level]}" for name, level in listed}
        roles = [role for role, _ in encoder.describe(batch, g).entities]
        assert {name for name, role in zip(names, roles) if role.startswith(("goal", "subgoal"))} == text


def nodes_held(encoder, batch):
    """The entities of each role that a batch has: the most in one graph, and the relations whose tuples hold one."""
    held = {}
    for graph in graphs_of(batch):
        roles = [role for role, _ in graph.entities]
        for role in set(roles):
            most, relations = held.get(role, (0, set()))
            held[role] = max(most, roles.count(role)), relations | {
                name for name, rows in graph.relations.items() for row in rows for e in row if roles[e] == role}
    return held


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", FORMS)
def test_explain_lists_the_nodes_and_the_relations_that_hold_them(rows_of, name, form):
    rows = rows_of(name)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    explained = encoder.explain()
    plans = {plan.role: plan for plan in explained.nodes}
    assert len(plans) == len(explained.nodes) and explained.nodes[0].name == "object"
    named = {node.removesuffix("_plain") for node in encoder.options["nodes"]}
    if any(node in ("goal", "subgoal") for node in encoder.options["nodes"]):
        named = {role for role in plans if role.startswith(("goal", "subgoal"))} | {
            node for node in named if node not in ("goal", "subgoal")}
    assert {plan.name for plan in explained.nodes} - {"auxiliary", "predicate"} <= named
    targets = [group for plan in explained.nodes for group in plan.targets]
    assert sorted(set(targets)) == sorted(set(encoder.options["targets"])) and explained.node("object").targets == ()
    actions = ("actions",) if encoder.options["include_actions"] else ()
    for inputs in ((), ("goals", "subgoals", *actions)):
        batch = encoder.encode(rows.states, rows.task_ids, **rows.inputs(encoder, *inputs))
        held = nodes_held(encoder, batch)
        for role, (most, relations) in held.items():
            plan = plans[role]
            assert relations <= set(plan.relations), role
            assert plan.max_nodes is None or most <= plan.max_nodes or inputs and role.startswith("goal"), role
        groups = {encoder.schema.target_group_names[c] for c in np.unique(batch.target_group)} if targets else set()
        for graph in graphs_of(batch):
            assert all(group in plans[graph.entities[e][0]].targets for e, group in graph.targets)
        assert groups <= set(targets)
    parts = [plan for plan in explained.nodes if plan.role.startswith("goal")]
    assert all(f"nodes {plan.name} [{plan.role}" in str(explained) and plan.source in str(explained) for plan in parts)
    if {plan.role for plan in parts} >= {"goal_satisfied", "goal_unsatisfied"} or [p.role for p in parts] == ["goal"]:
        # the graphs that keep the goal of the instance have one node per literal that a relation lists
        batch = encoder.encode(rows.states, rows.task_ids)
        counts = {sum(role.startswith("goal") for role, _ in graph.entities) for graph in graphs_of(batch)}
        assert counts == {plan.max_nodes for plan in parts} or form in ("open-goals", "all-relations-parts")
    with pytest.raises(KeyError):
        explained.node("missing")


# ------------------------------------------------------------------------------------------------ actions


@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("name", TASKS)
def test_action_tuples_without_nodes_are_the_tuples_without_the_first_slot(rows_of, name, layout):
    rows = rows_of(name)
    options = dict(layout=layout, max_goal_level=1)
    with_nodes = encoding.FlatRelationEncoder(rows.table, **options)
    without = encoding.FlatRelationEncoder(rows.table, nodes=("object",), **options)
    actions = rows.inputs(with_nodes, "actions")
    lanes = dict(zip(without.relation_names, without.relation_lanes))
    count = 0
    for a, b in zip(graphs_of(with_nodes.encode(rows.states, **actions)),
                    graphs_of(without.encode(rows.states, **actions))):
        assert b.entities == [e for e in a.entities if e[0] != "action"]
        assert b.relations == {n: [t[1:] for t in rows_] if lanes[n] == "action" else rows_
                               for n, rows_ in a.relations.items()}
        count += sum(len(t) for n, t in b.relations.items() if lanes[n] == "action")
    assert count
    assert without.schema.implicit_entities is False
    implicit = encoding.FlatRelationEncoder(rows.table, nodes=("object",), entity_arrays="auto", **options)
    assert implicit.schema.implicit_entities
    batch = implicit.encode(rows.states, **actions)
    assert not hasattr(batch, "entity_role") and batch.relation_args.tolist() == without.encode(
        rows.states, **actions).relation_args.tolist()


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
@pytest.mark.parametrize("nullary", ["auxiliary", "arity0", "omit"])
def test_an_action_without_parameters_and_node_is_encoded_as_a_nullary_atom(nullary):
    import encoding_fixtures as fixtures

    task = fixtures.task("lights")
    states = walk(task, steps=12, walks=3)
    encoder = encoding.FlatRelationEncoder(task, nodes=("object",), nullary=nullary, goal_derivations=())
    batch = encoder.encode(states, actions=True)
    schema = encoder.schema
    reset = list(rl.as_table(task).schema_names).index("reset")
    relation = schema.schema_relations[reset]
    applicable = [any(a.name == "reset" for a in state.task.applicable_actions(state)) for state in states]
    assert any(applicable) and not all(applicable)
    # the capacities of the batch bound its expansion, whose rows are no entities and here have no arguments
    need = dict(graphs=len(states), entities=len(batch.entity_role), args=len(batch.relation_args))
    tight = encoder.encode(states, actions=True, capacities=need)
    assert not tight.sizes["overflow"]
    same_arrays(batch, tight)
    if nullary == "omit":
        assert relation == -1 and "reset" not in schema.relation_names
        return
    assert schema.relation_arities[relation] == (1 if nullary == "auxiliary" else 0)
    assert [bool(c) for c in np.asarray(batch.relation_counts)[:, relation]] == applicable
    if nullary == "auxiliary":
        auxiliary = [len(task.objects)]
        assert all(graph.relations["reset"] == [tuple(auxiliary)]
                   for graph, has in zip(graphs_of(batch), applicable) if has)


# ------------------------------------------------------------------------------------------------ every way to a batch


def same_arrays(a, b):
    a, b = a.as_dict(), b.as_dict()
    assert a.keys() == b.keys()
    for name, value in a.items():
        if isinstance(value, np.ndarray):
            assert value.dtype == b[name].dtype and np.array_equal(value, b[name]), name
        else:
            assert value == b[name], name


CAPACITY_FORMS = ["every-target", "open-goals", "undivided", "all-relations", "nullary-arity0", "relation-major"]


@pytest.mark.parametrize("name", TASKS[:3])
@pytest.mark.parametrize("form", CAPACITY_FORMS)
def test_the_capacity_form_holds_exactly_what_it_needs(rows_of, name, form):
    rows = rows_of(name)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    inputs = rows.inputs(encoder, "goals", "subgoals", "actions")
    exact = encoder.encode(rows.states, rows.task_ids, **inputs)
    need = dict(graphs=len(rows.states), entities=len(exact.entity_role), args=len(exact.relation_args),
                targets=len(exact.target_entity))
    tight = encoder.encode(rows.states, rows.task_ids, capacities=need, **inputs)
    assert not tight.sizes["overflow"]
    same_arrays(exact, tight)
    ample = encoder.encode(rows.states, rows.task_ids, capacities={k: v + 7 for k, v in need.items()}, **inputs)
    assert not ample.sizes["overflow"] and graphs_of(exact) == graphs_of(ample)[: len(rows.states)]
    for unit in ("entities", "args", "targets"):
        short = encoder.encode(rows.states, rows.task_ids, capacities={**need, unit: need[unit] - 1}, **inputs)
        assert short.sizes["overflow"] and not np.asarray(short.relation_args).any()
    bounds = encoder.capacity_bounds(rows.table, len(rows.states), history=0)
    assert all(bounds[unit] >= need[unit] for unit in need)


@pytest.mark.parametrize("form", ["every-target", "open-goals", "undivided", "relation-major"])
def test_threads_streams_collation_and_suites_give_the_same_batch(rows_of, form):
    rows = rows_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    inputs = rows.inputs(encoder, "goals", "subgoals", "actions")
    expected = encoder.encode(rows.states, rows.task_ids, **inputs)
    words = np.asarray(rows.table.tasks[0].encode(rows.states))
    # many graphs over several threads
    repeat = 1 + 1100 // len(words)
    many = np.concatenate([words] * repeat)
    same_arrays(encoder.encode(many, threads=1), encoder.encode(many, threads=4))
    # a batch of two halves
    half = len(words) // 2
    parts = []
    for chosen in (slice(0, half), slice(half, None)):
        part = Rows.__new__(Rows)
        part.table, part.states, part.task_ids = rows.table, rows.states[chosen], rows.task_ids[chosen]
        part.goals, part.layers, part.steps = rows.goals[chosen], rows.layers[chosen], rows.steps[chosen]
        parts.append((part, part.inputs(encoder, "goals", "subgoals", "actions")))
    same_arrays(encoding.collate([encoder.encode(p.states, p.task_ids, **i) for p, i in parts]), expected)
    # rows that arrive over time
    stream = encoder.stream()
    for part, given in parts:
        stream.append(part.states, part.task_ids, **given)
    same_arrays(stream.flush(), expected)


def test_a_suite_encodes_the_goal_nodes_of_every_domain(rows_of):
    names = ["blocks__probBLOCKS-8-0", "gripper__prob05"]
    tables = [rows_of(name).table for name in names]
    suite = rl.TaskSuite(tables)
    encoder = encoding.SuiteEncoder(suite, targets=("goal_unsatisfied", "action"),
                                    nodes=("object", "goal", "action"))
    states = [state for name in names for state in rows_of(name).states[:4]]
    batch = encoder.encode(states, [0] * 4 + [1] * 4, actions=True)
    for d, name in enumerate(names):
        single = encoding.FlatRelationEncoder(tables[d], targets=("goal_unsatisfied", "action"),
                                              nodes=("object", "goal", "action"))
        expected = single.encode(rows_of(name).states[:4], actions=True)
        assert graphs_of(batch.batches[d]) == graphs_of(expected)


def test_the_simple_graph_labels_the_parts(rows_of):
    rows = rows_of("gripper__prob05")
    options = dict(targets=("goal", "action"), max_goal_level=1)
    both = encoding.FlatRelationEncoder(rows.table, outputs=("relations", "simple"), **options)
    simple = encoding.SimpleEncoder(rows.table, **options)
    batch, alone = both.encode(rows.states), simple.encode(rows.states)
    names, roles = both.schema.simple_label_names, both.schema.entity_role_names
    assert names[: len(roles)] == roles and names[len(roles):] == both.relation_names
    nodes, labels = np.asarray(batch.node_offsets), np.asarray(batch.node_label)
    assert np.array_equal(labels, np.asarray(alone.node_label))
    for g, graph in enumerate(graphs_of(batch)):
        own = [names[label] for label in labels[nodes[g]:nodes[g + 1]]]
        assert own[: len(graph.entities)] == [role for role, _ in graph.entities]
        assert own[len(graph.entities):] == [n for n in both.relation_names for _ in graph.relations.get(n, ())]


# ------------------------------------------------------------------------------------------------ keys


def test_a_node_reference_is_the_literal_key(rows_of):
    rows = rows_of("philosophers__p03-phil4")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, targets=("goal", "subgoal"))
    inputs = rows.inputs(encoder, "subgoals")
    goals = [["(blocked o0)", "(not (blocked o1))", *goal] for goal in rows.goals]
    inputs["goals"] = encoding.goal_masks(encoder, goals, rows.task_ids, fixed="encode")
    batch = encoder.encode(rows.states, rows.task_ids, **inputs)
    metadata = rows.table.tasks[0]
    kinds = set()
    for g, graph in enumerate(graphs_of(batch)):
        names = encoder.entity_names(batch, g)
        for name, (role, key) in zip(names, graph.entities):
            if not role.startswith(("goal", "subgoal")) or key < 0:
                continue
            slot, level, derived, negative = key >> 4, (key >> 2) & 3, (key >> 1) & 1, key & 1
            assert name.startswith("[-]" if negative else "[+]") and name.endswith(LEVELS[level])
            atom = name[3: name.index(")") + 1]
            predicate, *objects = atom.strip("()").split()
            ids = [[*(list(map(str, metadata.objects)).index(o) for o in objects), -1]]
            kind, found = encoding.literal_slots(rows.table, [rows.table.predicate_names.index(predicate)], ids, [0])
            assert int(found[0]) == slot and (int(kind[0]) == int(encoding.LiteralKind.DERIVED)) == bool(derived)
            kinds.add(derived)
    assert kinds == {0, 1}
