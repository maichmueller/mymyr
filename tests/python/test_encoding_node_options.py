"""``goal_derivations=``, ``nodes=``, ``targets=`` and ``goal_node_in=`` of the flat encoders against a second
implementation of their resolution (node_options_reference.py): every combination ends with the same names or is refused
with the same text, and the advice of a refusal leads to a call that works."""

import itertools
import random

import pytest

from mymyr import encoding
from conftest import text_task
from node_options_reference import COMPARED, DEFAULT_DERIVATIONS, HALVES, PARTS, Refused, repaired, resolve

NAMES = ("goal", "goal_plain", "goal_satisfied", "goal_unsatisfied")
WHERE = ("every", "every", "every", "plain")
RESOLVED = ("goal_derivations", "nodes", "targets", "goal_node_in")


def subsets(names):
    return [chosen for size in range(len(names) + 1) for chosen in itertools.combinations(names, size)]


def subgoals(names):
    return tuple(name.replace("goal", "subgoal") for name in names)


def check(task, call, seen):
    """The resolved names of a call, or its refusal, are those of the reference."""
    try:
        expected = resolve(**call)
    except Refused as refused:
        with pytest.raises(ValueError) as error:
            encoding.EncodingSchema(task, **call)
        assert str(error.value) == str(refused), call
        seen.add(str(refused).partition(": write ")[0])
        call = repaired(call)
        expected = resolve(**call)
    schema = encoding.EncodingSchema(task, **call)
    options = schema.options
    assert {name: options[name] for name in RESOLVED} == expected, call
    again = encoding.EncodingSchema(task, **options)
    assert again.options == options and again.schema_fingerprint == schema.schema_fingerprint


@pytest.mark.parametrize("derivations", subsets(HALVES), ids=lambda parts: "-".join(parts) or "none")
def test_goal_names_resolve_as_the_reference_says(derivations):
    task, seen = text_task("gripper__prob05"), set()
    for nodes in (None, *subsets(NAMES)):
        for targets in subsets(NAMES):
            common = dict(goal_derivations=derivations)
            given = None if nodes is None else ("object", *nodes)
            for where in ("every", "plain"):
                check(task, dict(common, nodes=given, targets=targets, goal_node_in=where), seen)
            check(task, dict(common, max_goal_level=1, targets=(*targets, *subgoals(targets)),
                             nodes=None if nodes is None else (*given, *subgoals(nodes))), seen)
            check(task, dict(common, max_goal_level=1, targets=subgoals(targets), nodes=given), seen)
    assert seen


@pytest.mark.parametrize("seed", range(4))
def test_the_parts_against_a_previous_state_resolve_as_the_reference_says(seed):
    task, seen, rng = text_task("gripper__prob05"), set(), random.Random(seed)
    names = ("goal", *(f"goal_{part}" for part in PARTS))

    def some(names, limit):
        return tuple(rng.sample(names, rng.randint(0, limit)))

    for _ in range(1500):
        nodes = rng.choice((None, ("object", *some(names, 4), *subgoals(some(names, 4)))))
        call = dict(max_goal_level=1, goal_derivations=some(PARTS, 7), nodes=nodes, goal_node_in=rng.choice(WHERE),
                    targets=(*some(names, 4), *subgoals(some(names, 4))))
        check(task, call, seen)
    # each of the four parts is a relation, a node and a target alone and with each of the others
    for parts in subsets(COMPARED)[1:]:
        goals = tuple(f"goal_{part}" for part in parts)
        for derivations, nodes in itertools.product((DEFAULT_DERIVATIONS, parts), (None, ("object", *goals))):
            check(task, dict(goal_derivations=derivations, nodes=nodes, targets=goals), seen)
    assert seen


@pytest.mark.parametrize("history", [False, True])
@pytest.mark.parametrize("include_actions", [False, True])
def test_the_other_kinds_resolve_as_the_reference_says(history, include_actions):
    task, seen = text_task("gripper__prob05"), set()
    others = subsets(("object", "goal", "action", "history"))
    for nodes, targets in itertools.product((None, *others), others):
        check(task, dict(nodes=nodes, targets=targets, history=history, include_actions=include_actions), seen)
    assert seen


@pytest.mark.parametrize("option", ["nodes", "targets"])
@pytest.mark.parametrize("name", ["goals", "goal_", "goal_kept", "goal_newly_satisfied", "predicate", "states",
                                  "fluent", "atom", "action_satisfied", ""])
def test_unknown_names_are_refused_with_the_kinds_there_are(option, name):
    call = {option: ("object", name) if option == "nodes" else (name,)}
    with pytest.raises(Refused) as refused:
        resolve(**call)
    with pytest.raises(ValueError) as error:
        encoding.EncodingSchema(text_task("gripper__prob05"), **call)
    assert str(error.value) == str(refused.value)
    assert "the kinds are object, goal, subgoal, action, history, state, and goal_ or subgoal_ followed by" in str(error.value)


PLAIN_NODES = ("goal_node_in='plain' puts the node of a goal into the tuples of its plain relation alone, which needs "
               "undivided goals")


def test_names_that_overlap_repeat_or_do_not_exist_say_what_to_write():
    task = text_task("gripper__prob05")
    for call, text in (
        (dict(targets=("goal", "goal_satisfied")),
         "targets: 'goal' and 'goal_satisfied' both name the satisfied goals, and a goal is listed once: "
         'write targets=("goal",)'),
        (dict(targets=("action", "action")), "targets: 'action' is listed twice: write targets=(\"action\",)"),
        (dict(targets=("object",)), "targets: 'object' nodes are no targets: write targets=()"),
        (dict(nodes=("goal",)), 'nodes: every graph has object nodes: write nodes=("object", "goal")'),
        (dict(nodes=("object",), targets=("action",)),
         "targets: 'action' has no nodes: write nodes=(\"object\", \"action\")"),
        # the advice keeps the call: no targets that it does not name, no action nodes, the history nodes
        (dict(nodes=("object", "goal"), goal_node_in="plain"),
         f'{PLAIN_NODES}: write goal_derivations=("plain", "satisfied", "unsatisfied")'),
        (dict(nodes=("object", "goal_satisfied", "goal_unsatisfied", "history"), history=True, goal_node_in="plain"),
         f'{PLAIN_NODES}: write goal_derivations=("plain", "satisfied", "unsatisfied"), '
         'nodes=("object", "goal", "history")'),
        (dict(targets=("action", "goal_unsatisfied"), goal_derivations=("plain",), goal_node_in="plain"),
         f'{PLAIN_NODES}: write targets=("action", "goal")'),
    ):
        with pytest.raises(ValueError) as error:
            encoding.EncodingSchema(task, **call)
        assert str(error.value) == f"mymyr: encoding: {text}"


ENCODERS = {
    "FlatRelationEncoder": encoding.FlatRelationEncoder,
    "SimpleEncoder": encoding.SimpleEncoder,
    "EncodingSchema": encoding.EncodingSchema,
    "preset": lambda task, **options: encoding.EncodingSchema(task, spec=encoding.EncodingSpec.preset(**options)),
}


@pytest.mark.parametrize("name", ENCODERS)
def test_every_encoder_splits_the_goals_by_default(name):
    task = text_task("blocks__probBLOCKS-8-0")
    made = ENCODERS[name](task)
    assert made.options["goal_derivations"] == DEFAULT_DERIVATIONS
    assert made.options["nodes"] == ("object", "action") and made.options["targets"] == ()
    names = [n for n in made.relation_names if "[g]" in n]
    assert names and all(n.endswith(("[g][sat]", "[g][unsat]")) for n in names)
    parts = ENCODERS[name](task, targets=("goal",))
    assert parts.options["targets"] == ("goal_satisfied", "goal_unsatisfied")
    assert parts.options["nodes"] == ("object", "goal_satisfied", "goal_unsatisfied", "action")
    open_goals = ENCODERS[name](task, targets=("goal_unsatisfied",), nodes=("object", "goal", "action"))
    assert open_goals.options["targets"] == ("goal_unsatisfied",)


HORIZONS = {
    "FlatHorizonEncoder": lambda task, **o: encoding.FlatHorizonEncoder(task, **{"horizon_mode": "full", **o}),
    "FlatRootedHorizonEncoder": encoding.FlatRootedHorizonEncoder,
    "FlatTransitionEncoder": encoding.FlatTransitionEncoder,
    "FlatTransitionEffectsEncoder": encoding.FlatTransitionEffectsEncoder,
}


@pytest.mark.parametrize("name", HORIZONS)
def test_horizon_encoders_split_the_goals_and_have_the_targets_state(name):
    task, make = text_task("gripper__prob05"), HORIZONS[name]
    encoder = make(task)
    assert encoder.options["goal_derivations"] == DEFAULT_DERIVATIONS
    assert encoder.options["nodes"] == ("object",) and encoder.options["targets"] == ("state",)
    assert encoder.options["unsatisfied_at"] == "root"
    goals = make(task, targets=("goal",))
    assert goals.options["targets"] == ("goal_satisfied", "goal_unsatisfied")
    assert goals.options["nodes"] == ("object", "goal_satisfied", "goal_unsatisfied")
    for option in ("nodes", "targets"):
        with pytest.raises(ValueError, match=f"^mymyr: encoding: {option}: 'action' has no nodes in a horizon"):
            make(task, **{option: ("object", "action") if option == "nodes" else ("action",)})
    states = make(task, unsatisfied_at="states")
    full = name != "FlatTransitionEffectsEncoder"  # the other modes list the root's goals alone
    assert states.options["unsatisfied_at"] == ("states" if full else "root")
    assert (states.schema_fingerprint != encoder.schema_fingerprint) == full


def test_an_option_that_changes_nothing_is_written_out():
    task = text_task("gripper__prob05")
    assert encoding.EncodingSchema(task, goal_node_in="plain").options["goal_node_in"] == "every"
    assert encoding.EncodingSchema(task, unsatisfied_at="states").options["unsatisfied_at"] == "root"
    without = encoding.EncodingSchema(task, goal_derivations=("plain", "satisfied"), horizon_mode="full",
                                      unsatisfied_at="states")
    assert without.options["unsatisfied_at"] == "root"
