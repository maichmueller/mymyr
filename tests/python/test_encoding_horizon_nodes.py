"""Goal and subgoal nodes of the horizon and transition encoders against a reference that builds the graphs from encoders
without goal nodes (horizon_nodes_reference.py): one node per literal of a graph, whichever of its states list it, with
the role of the part that the literal is in at the root."""

import itertools
import pickle

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import BLOCKS, text_task
from goal_nodes_reference import graphs_of
from horizon_nodes_reference import HorizonReference, horizon_options
from test_encoding_goal_nodes import Rows

TASKS = ["blocks__probBLOCKS-8-0", "gripper__prob05", "philosophers__p03-phil4", "logistics00__probLOGISTICS-6-1",
         "miconic-simpleadl__s10-2"]
MODES = ("full", "delta", "action")
POLICIES = ("include", "encode_only", "exclude")
ALL = ("plain", "satisfied", "unsatisfied")
FORMS = {
    "goals": dict(targets=("goal", "subgoal")),
    "states-and-goals": dict(targets=("state", "goal", "subgoal")),
    "nodes-without-targets": dict(nodes=("object", "goal", "subgoal")),
    "open-goals": dict(nodes=("object", "goal_unsatisfied", "subgoal"), targets=("goal_unsatisfied", "state")),
    "undivided": dict(nodes=("object", "goal_plain", "subgoal_plain"), targets=("goal_satisfied", "subgoal")),
    "all-relations": dict(goal_derivations=ALL, targets=("goal", "subgoal_unsatisfied")),
    "plain-relation": dict(goal_derivations=("plain",), targets=("goal_unsatisfied", "subgoal", "state")),
    "at-every-state": dict(targets=("goal", "subgoal"), unsatisfied_at="states"),
    "virtual-predicates": dict(targets=("goal", "subgoal", "state"), predicate_virtual_nodes=True),
    "kinship": dict(targets=("goal",), parent_relation=True, sibling_relation=True, cousin_relation=True),
    "nullary-arity0": dict(targets=("goal", "subgoal"), nullary="arity0"),
    "relation-major": dict(targets=("state", "goal", "subgoal"), layout="relation", index_dtype="int64"),
}


def options_of(form, mode, **more):
    options = dict(horizon_mode=mode, max_goal_level=2, **FORMS[form], **more)
    if mode == "delta" and form in ("all-relations", "open-goals"):
        options["goal_derivations"] = (*options.get("goal_derivations", ("satisfied", "unsatisfied")),
                                       "added_satisfied", "added_unsatisfied")
    return options


class Trees(Rows):
    """Horizons of some of the rows, with their goals and subgoal layers."""

    def __init__(self, tasks, seed, graphs=3):
        super().__init__(tasks, seed)
        keep = np.linspace(0, len(self.states) - 1, graphs * len(tasks)).astype(int).tolist()
        for name in ("states", "task_ids", "goals", "layers"):
            setattr(self, name, [getattr(self, name)[k] for k in keep])
        width = self.table.words
        self.roots = np.zeros((len(keep), width), np.uint64)
        for g, (state, i) in enumerate(zip(self.states, self.task_ids)):
            row = np.asarray(self.table.tasks[i].encode([state]))
            self.roots[g, : row.shape[1]] = row[0]
        self.ids = np.array(self.task_ids, np.int32)

    def view(self, depth):
        return encoding.horizon(self.table, self.roots, depth, task_ids=self.ids, merge=depth > 1, max_nodes=40,
                                truncate=True)


@pytest.fixture(scope="module")
def trees_of():
    cache = {}

    def make(name):
        if name not in cache:
            cache[name] = Trees([text_task(name)], seed=TASKS.index(name))
        return cache[name]

    return make


def check(encoder, view, inputs, seen=None):
    batch, reference = encoder.encode(view, **inputs), HorizonReference(encoder)
    expected, actual = reference.encode(view, **inputs), graphs_of(batch)
    assert len(actual) == len(expected)
    for g, (got, want) in enumerate(zip(actual, expected)):
        assert got.entities == want.entities, g
        assert got.targets == want.targets, g
        assert got.relations.keys() == want.relations.keys(), g
        for name, tuples in want.relations.items():
            assert got.relations[name] == tuples, (g, name)
        if seen is not None:
            goals = [(role, ref) for role, ref in got.entities if role.startswith(("goal", "subgoal"))]
            seen["nodes"] += len(goals)
            seen["constants"] += sum(ref < -1 for _, ref in goals)
    # the arrays are those of a valid batch
    again = encoding.FlatBatch.from_arrays(encoder.schema, batch.as_dict())
    assert graphs_of(again) == actual
    return batch, reference


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", FORMS)
def test_goal_nodes_of_horizons_equal_the_reference(trees_of, name, form):
    trees, seen = trees_of(name), dict(nodes=0, constants=0)
    for mode, policy in itertools.product(MODES, POLICIES):
        encoder = encoding.FlatHorizonEncoder(trees.table, root_policy=policy, **options_of(form, mode))
        for depth, names in ((1, ("goals", "subgoals")), (2, ("subgoals",))):
            check(encoder, trees.view(depth), trees.inputs(encoder, *names), seen)
    # every predicate of blocks is fluent: its rows have no goal of fixed truth
    assert seen["nodes"] and (seen["constants"] or name == TASKS[0])


@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
@pytest.mark.parametrize("mode", MODES)
def test_a_literal_of_several_levels_has_the_nodes_of_the_levels_that_list_it(trees_of, mode, policy):
    trees = trees_of("blocks__probBLOCKS-8-0")
    for form in ("goals", "open-goals", "undivided"):
        encoder = encoding.FlatHorizonEncoder(trees.table, repeated_literals=policy, **options_of(form, mode))
        check(encoder, trees.view(2), trees.inputs(encoder, "goals", "subgoals"))


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
def test_goal_nodes_of_horizons_over_the_instances_of_a_table():
    trees = Trees([mymyr.Task.from_pddl(BLOCKS / "domain.pddl", BLOCKS / f"{name}.pddl")
                   for name in ("smedium", "probBLOCKS-8-0")], seed=3)
    for mode, form in itertools.product(MODES, ("states-and-goals", "relation-major")):
        encoder = encoding.FlatHorizonEncoder(trees.table, **options_of(form, mode))
        check(encoder, trees.view(2), trees.inputs(encoder, "goals", "subgoals"))


TRANSITIONS = {
    "transitions": (encoding.FlatTransitionEncoder, "full"),
    "effects": (encoding.FlatTransitionEffectsEncoder, "delta"),
}


@pytest.mark.parametrize("kind", TRANSITIONS)
@pytest.mark.parametrize("form", ["goals", "states-and-goals", "open-goals", "undivided", "relation-major"])
@pytest.mark.parametrize("name", TASKS)
def test_transitions_have_the_goal_nodes_of_their_horizons(trees_of, name, form, kind):
    trees, (cls, mode) = trees_of(name), TRANSITIONS[kind]
    options = options_of(form, mode)
    del options["horizon_mode"]
    encoder = cls(trees.table, **options)
    inputs = trees.inputs(encoder, "goals", "subgoals")
    batch = encoder.encode(trees.roots, trees.ids, **inputs)
    view = encoding.horizon(trees.table, trees.roots, 1, task_ids=trees.ids, merge=False)
    horizon = encoding.FlatHorizonEncoder(trees.table, **horizon_options(encoder))
    same, _ = check(horizon, view, inputs)
    assert horizon.schema_fingerprint == encoder.schema_fingerprint
    for key, value in same.as_dict().items():
        np.testing.assert_array_equal(np.asarray(batch.as_dict()[key]), np.asarray(value), err_msg=key)


def carriers(encoder):
    schema = encoder.schema
    return {n for n, roles in zip(schema.relation_names, schema.relation_slot_roles)
            if any(schema.slot_role_names[r].startswith(("goal", "subgoal")) for r in roles)}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("mode", MODES)
def test_a_relation_holds_goal_nodes_when_all_its_literals_have_one(trees_of, mode, policy):
    trees = trees_of("blocks__probBLOCKS-8-0")
    part = lambda name: name[name.index("[g]") + 3:]
    parts = lambda **options: {part(n) for n in carriers(encoding.FlatHorizonEncoder(
        trees.table, horizon_mode=mode, root_policy=policy, **options))}
    every = {part(n) for n in encoding.FlatHorizonEncoder(trees.table, horizon_mode=mode, root_policy=policy,
                                                          targets=("goal",)).relation_names if "[g]" in n}
    assert parts(targets=("goal",)) == every
    # the open goals alone: at the root no relation of the satisfied goals has them, and in a full horizon a goal that
    # is open at the root can be satisfied below, whose relation also lists the ones that are not
    assert parts(nodes=("object", "goal_unsatisfied"), targets=("goal_unsatisfied",)) == {"[unsat]"}


def test_the_satisfied_relations_of_a_full_horizon_need_every_goal(trees_of):
    table = trees_of("blocks__probBLOCKS-8-0").table
    make = lambda **options: encoding.FlatHorizonEncoder(table, horizon_mode="full", **options)
    for options, text in (
        (dict(nodes=("object", "goal_satisfied")), 'write nodes=("object", "goal")'),
        (dict(nodes=("object", "goal_unsatisfied"), unsatisfied_at="states"),
         'write unsatisfied_at="root", or nodes=("object", "goal")'),
    ):
        with pytest.raises(ValueError, match="^mymyr: encoding: nodes: ") as error:
            make(**options)
        assert text in str(error.value)
    # without its root the horizon lists the root's satisfied goals in a relation of their own
    assert "[+]on[g][sat]" in carriers(make(nodes=("object", "goal_satisfied"), root_policy="exclude"))


def test_the_options_of_a_horizon_are_written_out(trees_of):
    table = trees_of("gripper__prob05").table
    make = lambda **options: encoding.FlatHorizonEncoder(table, horizon_mode="full", **options)
    plain = make()
    assert plain.options["nodes"] == ("object",) and plain.options["targets"] == ("state",)
    for same in (dict(nodes=("object",)), dict(targets=("state",)), dict(nodes=("object",), targets=("state",))):
        assert make(**same).schema_fingerprint == plain.schema_fingerprint
    goals = make(targets=("state", "goal"))
    assert goals.options["nodes"] == ("object", "goal_satisfied", "goal_unsatisfied")
    assert goals.options["targets"] == ("goal_satisfied", "goal_unsatisfied", "state")
    assert encoding.FlatHorizonEncoder(table, **horizon_options(goals)).schema_fingerprint == goals.schema_fingerprint
    assert pickle.loads(pickle.dumps(goals)).schema_fingerprint == goals.schema_fingerprint
    prints = {e.schema_fingerprint for e in (plain, goals, make(targets=("goal",)), make(nodes=("object", "goal")))}
    assert len(prints) == 4


@pytest.mark.parametrize("options, text", [
    (dict(targets=("goal_added_satisfied",)), 'write targets=("goal",)'),
    (dict(nodes=("object", "goal_added_unsatisfied")), "a goal node belongs to the whole graph"),
    (dict(nodes=("object", "action")), 'write nodes=("object",)'),
    (dict(targets=("history",)), 'write targets=("state",)'),
    (dict(nodes=("object", "state")), "a horizon always has its state nodes"),
    (dict(targets=("goal",), goal_node_in="plain"), 'write goal_node_in="every"'),
    (dict(targets=("subgoal",)), "write max_goal_level=1"),
])
def test_names_that_a_horizon_does_not_have_say_what_to_write(trees_of, options, text):
    table = trees_of("gripper__prob05").table
    with pytest.raises(ValueError, match="^mymyr: encoding: ") as error:
        encoding.FlatHorizonEncoder(table, horizon_mode="full", **options)
    assert text in str(error.value)


def test_a_flat_encoder_has_no_state_targets(trees_of):
    with pytest.raises(ValueError, match="needs a horizon mode"):
        encoding.FlatRelationEncoder(trees_of("gripper__prob05").table, targets=("state",))


@pytest.mark.parametrize("form", ["states-and-goals", "relation-major"])
def test_threads_give_the_same_arrays(trees_of, form):
    trees = trees_of("philosophers__p03-phil4")
    encoder = encoding.FlatHorizonEncoder(trees.table, **options_of(form, "full"))
    inputs = trees.inputs(encoder, "goals", "subgoals")
    one, many = (encoder.encode(trees.view(2), threads=t, **inputs).as_dict() for t in (1, 4))
    for key, value in one.items():
        np.testing.assert_array_equal(np.asarray(value), np.asarray(many[key]), err_msg=key)


def test_masks_and_keys_of_the_goal_targets(trees_of):
    trees = trees_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatHorizonEncoder(trees.table, horizon_mode="full", targets=("state", "goal"))
    batch = encoder.encode(trees.view(1))
    group = [encoder.schema.target_group_names[c] for c in np.asarray(batch.target_group)]
    for name in ("state", "goal", "goal_unsatisfied"):
        np.testing.assert_array_equal(np.asarray(encoding.target_mask(batch, name)),
                                      [g == name or g.startswith(name + "_") for g in group])
    offsets, entity = np.asarray(batch.target_offsets), np.asarray(batch.target_entity)
    slots = np.arange(int(np.diff(offsets).max()))[None].repeat(len(offsets) - 1, 0)
    keys = np.asarray(encoding.goal_of_target(batch, slots))
    for g, row in enumerate(keys):
        for k, key in enumerate(row):
            at = offsets[g] + k
            goal = at < offsets[g + 1] and group[at] != "state"
            assert key == (np.asarray(batch.entity_ref)[entity[at]] if goal else -1)


def test_explain_lists_the_goal_nodes_and_the_states(trees_of):
    trees = trees_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatHorizonEncoder(trees.table, horizon_mode="full", targets=("goal",))
    text = str(encoder.explain())
    assert "goal_unsatisfied" in text and "the states of the horizon" in text
    batch = encoder.encode(trees.view(1))
    names = encoder.entity_names(batch, 0)
    roles = [encoder.schema.entity_role_names[r] for r in np.asarray(batch.entity_role)[: len(names)]]
    literals = [n for n, role in zip(names, roles) if role.startswith("goal")]
    assert len(literals) == len(set(literals)) > 0
