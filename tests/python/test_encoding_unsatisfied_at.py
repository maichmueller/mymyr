"""Where full horizons and transitions list the unsatisfied goals: with ``unsatisfied_at="root"`` a graph is the graph
of ``"states"`` without the unsatisfied goals of the nodes that are not its root, whatever the root policy, the depth
and the encoder."""

import random

import numpy as np
import pytest

from mymyr import encoding, rl
from conftest import text_task, walk
from goal_nodes_reference import random_literals

TASKS = ["blocks__probBLOCKS-8-0", "gripper__prob05", "philosophers__p03-phil4", "miconic-simpleadl__s10-2"]
POLICIES = ("include", "encode_only", "exclude")
SPLIT = ("satisfied", "unsatisfied")
FULL = {
    "horizon": lambda source, **o: encoding.FlatHorizonEncoder(source, horizon_mode="full", **o),
    "rooted": lambda source, **o: encoding.FlatRootedHorizonEncoder(source, **o),
    "transitions": lambda source, **o: encoding.FlatTransitionEncoder(source, **o),
}


def roots_of(task, count=3):
    return np.ascontiguousarray(task.encode(walk(task, steps=5, walks=2)[:count]))


def encode(encoder, table, roots, depth, **inputs):
    if isinstance(encoder, encoding.FlatTransitionEncoder):
        return encoder.encode(roots, **inputs)
    return encoder.encode(encoding.horizon(table, roots, depth, merge=False, max_nodes=200, truncate=True), **inputs)


def without_open_goals_of_nodes(encoder, description, policy):
    """The described graph of "states" with the unsatisfied goals of its root alone: the tuples of the other nodes go,
    and with them an auxiliary entity that no other tuple has."""
    relations = {}
    for name, tuples in description.relations.items():
        if "[unsat]" in name:
            if policy == "exclude":
                tuples = () if name.endswith("[state]") else tuples
            else:
                tuples = tuple(t for t in tuples if t[0] == "target:0")
        if tuples:
            relations[name] = tuples
    used = {entity for tuples in relations.values() for t in tuples for entity in t}
    entities = [e for e in description.entities if e[0] != "auxiliary" or e[1] in used]
    return entities, relations


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("kind", FULL)
@pytest.mark.parametrize("name", TASKS)
def test_the_root_lists_the_open_goals_once(name, kind, policy):
    task = text_task(name)
    table, roots = rl.as_table(task), roots_of(task)
    options = dict(root_policy=policy, max_goal_level=1, goal_derivations=("plain", *SPLIT))
    at_root = FULL[kind](table, **options)
    at_states = FULL[kind](table, unsatisfied_at="states", **options)
    assert at_root.options["unsatisfied_at"] == "root" and at_states.options["unsatisfied_at"] == "states"
    rng = random.Random(len(name))
    atoms = [str(a) for a in task.initial_state.atoms()]
    layers = [[random_literals(table, rng, 0, 3, atoms)] for _ in roots]
    goals = [random_literals(table, rng, 0, 4, atoms) for _ in roots]
    removed = 0
    for depth in (1, 2) if kind != "transitions" else (1,):
        for inputs in ({}, {"goals": encoding.goal_masks(table, goals, fixed="decide"),
                            "subgoals": encoding.subgoal_masks(table, layers, fixed="decide")}):
            small = encode(at_root, table, roots, depth, **inputs)
            whole = encode(at_states, table, roots, depth, **inputs)
            for g in range(len(roots)):
                got, all_ = at_root.describe(small, g), at_states.describe(whole, g)
                entities, relations = without_open_goals_of_nodes(at_states, all_, policy)
                assert list(got.entities) == entities and dict(got.relations) == relations
                removed += sum(map(len, all_.relations.values())) - sum(map(len, relations.values()))
    assert removed


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("kind", FULL)
def test_the_catalog_has_the_relations_that_a_graph_can_have(kind, policy):
    task = text_task(TASKS[1])
    at_root = FULL[kind](task, root_policy=policy)
    at_states = FULL[kind](task, root_policy=policy, unsatisfied_at="states")
    # only an excluded root has relations of its own, and then the nodes have no unsatisfied ones
    gone = [n for n in at_states.relation_names if "[unsat][state]" in n]
    assert bool(gone) == (policy == "exclude")
    assert at_root.relation_names == [n for n in at_states.relation_names if n not in gone]
    assert at_root.schema_fingerprint != at_states.schema_fingerprint
    assert not any(n.endswith("[g]") for n in at_root.relation_names)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_root_and_the_satisfied_goals_of_a_node_say_which_goals_it_has_open(policy):
    task = text_task(TASKS[0])
    table, roots = rl.as_table(task), roots_of(task)
    at_root = encoding.FlatHorizonEncoder(table, horizon_mode="full", root_policy=policy)
    at_states = encoding.FlatHorizonEncoder(table, horizon_mode="full", root_policy=policy, unsatisfied_at="states")
    small, whole = encode(at_root, table, roots, 2), encode(at_states, table, roots, 2)

    def by_node(relations, part):
        """The literals of the part at each node; the goals of an excluded root are those of node None."""
        out = {}
        for relation, tuples in relations.items():
            if f"[g][{part}]" in relation:
                stated = policy != "exclude" or relation.endswith("[state]")
                for t in tuples:
                    node, objects = (t[0], t[1:]) if stated else (None, t)
                    out.setdefault(node, set()).add((relation.split("[g]")[0], objects))
        return out

    root = None if policy == "exclude" else "target:0"
    for g in range(len(roots)):
        got, all_ = at_root.describe(small, g).relations, at_states.describe(whole, g).relations
        satisfied, unsatisfied = by_node(got, "sat"), by_node(got, "unsat")
        assert set(unsatisfied) <= {root}
        goal = satisfied.get(root, set()) | unsatisfied.get(root, set())
        nodes = {name for role, name in at_root.describe(small, g).entities if role == "state"} | {root}
        open_goals = {n: goal - satisfied.get(n, set()) for n in nodes}
        assert {n: literals for n, literals in open_goals.items() if literals} == by_node(all_, "unsat")


@pytest.mark.parametrize("mode", ["delta", "action"])
def test_the_other_modes_list_the_goal_at_the_root_whatever_the_option_says(mode):
    task = text_task(TASKS[1])
    table, roots = rl.as_table(task), roots_of(task)
    encoders = [encoding.FlatHorizonEncoder(table, horizon_mode=mode, unsatisfied_at=at) for at in ("root", "states")]
    assert encoders[0].schema_fingerprint == encoders[1].schema_fingerprint
    batches = [encode(e, table, roots, 1).as_dict() for e in encoders]
    assert batches[0].keys() == batches[1].keys()
    assert all(np.array_equal(value, batches[1][key]) for key, value in batches[0].items())
    names = encoders[0].relation_names
    counts = np.diff(np.asarray(batches[0]["relation_offsets"])).reshape(len(roots), len(names))
    open_goals = counts[:, ["[unsat]" in n for n in names]].sum(1)
    satisfied = counts[:, ["[sat]" in n for n in names]].sum(1)
    assert np.array_equal(open_goals + satisfied, np.full(len(roots), len(set(map(str, task.encoding_goal)))))


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_threads_capacities_and_records_keep_the_unsatisfied_goals_of_the_root(layout):
    task = text_task(TASKS[3])
    table, roots = rl.as_table(task), roots_of(task, 6)
    encoder = encoding.FlatRootedHorizonEncoder(table, layout=layout, index_dtype="int64")
    view = encoding.horizon(table, roots, 2, merge=False, max_nodes=100, truncate=True)
    batch = encoder.encode(view)
    expected = batch.as_dict()
    again = encoding.schema_from_dict(encoding.schema_to_dict(encoder.schema), table)
    assert again.schema_fingerprint == encoder.schema_fingerprint and again.options["unsatisfied_at"] == "root"
    threaded = encoder.encode(view, threads=4).as_dict()
    assert all(np.array_equal(value, threaded[key]) for key, value in expected.items())
    sizes = dict(graphs=len(roots), entities=len(batch.entity_role), args=len(batch.relation_args),
                 targets=len(batch.target_entity))
    tight = encoder.encode(view, capacities=sizes)
    assert not tight.sizes["overflow"]
    assert all(np.array_equal(value, tight.as_dict()[key]) for key, value in expected.items())
