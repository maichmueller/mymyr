"""``EncodingSpec.preset`` with a horizon mode: the definition over the rows of a tree gives the graphs of the horizon
encoder with the same options, entity for entity and tuple for tuple, for each mode, root policy and nullary policy."""

import itertools
import json

import numpy as np
import pytest

from mymyr import encoding
from mymyr.encoding import EncodingSpec, FlatRelationEncoder
from goal_nodes_reference import graphs_of
from test_encoding_horizon_nodes import FORMS as GOAL_FORMS
from test_encoding_horizon_nodes import MODES, POLICIES, TASKS, TRANSITIONS, options_of, trees_of  # noqa: F401

PHYSICAL = ("layout", "index_dtype")
FORMS = {name: form for name, form in GOAL_FORMS.items() if name != "virtual-predicates"}
# the catalog without goal nodes
PLAIN = {
    "default": dict(),
    "rooted": dict(parent_relation=True, sibling_relation=True, cousin_relation=True),
    "every-relation": dict(goal_derivations=("plain", "satisfied", "unsatisfied"), max_goal_level=3, equality=True),
    "states-alone": dict(goal_derivations=(), include_actions=False),
    "without-statics": dict(include_static=False, unsatisfied_at="states"),
    "without-derived": dict(include_derived=False, nullary="omit"),
    "domain-derived": dict(include_derived="domain", nullary="arity0"),
}


def encoders(table, options):
    """The horizon encoder of the options, and the flat encoder of their preset."""
    physical = {name: options[name] for name in PHYSICAL if name in options}
    spec = EncodingSpec.preset(**{name: value for name, value in options.items() if name not in physical})
    return encoding.FlatHorizonEncoder(table, **options), FlatRelationEncoder(table, spec=spec, **physical)


def check(trees, options, depths=(1, 2)):
    encoder, defined = encoders(trees.table, options)
    assert defined.relation_names == encoder.relation_names
    assert list(defined.relation_arities) == list(encoder.relation_arities)
    names = ("goals", "subgoals") if options.get("max_goal_level") else ("goals",)
    if options.get("goal_derivations") == ():
        names = ()
    for depth in depths:
        view = trees.view(depth)
        batch = defined.encode(inputs={"tree": view}, **trees.inputs(defined, *names))
        expected = encoder.encode(view, **trees.inputs(encoder, *names))
        for got, want in zip(graphs_of(batch), graphs_of(expected), strict=True):
            assert got.entities == want.entities
            assert got.targets == want.targets
            assert got.relations == want.relations
    return encoder, defined


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", FORMS)
def test_the_preset_has_the_goal_nodes_of_the_encoder(trees_of, name, form):  # noqa: F811
    for mode, policy in itertools.product(MODES, POLICIES):
        check(trees_of(name), options_of(form, mode, root_policy=policy))


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", PLAIN)
def test_the_preset_has_the_relations_of_the_encoder(trees_of, name, form):  # noqa: F811
    for mode, policy in itertools.product(MODES, POLICIES):
        if mode == "action" and not PLAIN[form].get("include_actions", True):
            continue
        check(trees_of(name), dict(horizon_mode=mode, root_policy=policy, **PLAIN[form]))


@pytest.mark.parametrize("kind", TRANSITIONS)
def test_the_preset_of_a_transition_is_its_tree_of_depth_one(trees_of, kind):  # noqa: F811
    trees, (cls, mode) = trees_of("gripper__prob05"), TRANSITIONS[kind]
    defined = FlatRelationEncoder(trees.table, spec=EncodingSpec.preset(
        horizon_mode=mode, root_policy="exclude", targets=("goal", "state")))
    encoder = cls(trees.table, targets=("goal", "state"))
    view = encoding.horizon(trees.table, trees.roots, 1, task_ids=trees.ids, merge=False)
    assert graphs_of(defined.encode(inputs={"tree": view})) == graphs_of(encoder.encode(trees.roots, trees.ids))


def test_a_preset_is_restored_and_extended(trees_of):  # noqa: F811
    trees = trees_of("blocks__probBLOCKS-8-0")
    spec = EncodingSpec.preset(horizon_mode="full", targets=("goal", "state"))
    same = EncodingSpec.from_dict(json.loads(json.dumps(EncodingSpec.preset(
        horizon_mode="full", targets=("state", "goal")).to_dict())))
    assert list(spec.nodes) == ["goal", "tree"]
    tree, wanted = spec.input.tree(), spec.goal.facts("on", 1, arity=2)
    still_open = wanted.false_in(tree.state)
    spec.relation("open_at_leaf", still_open, spec.nodes["tree"][still_open] + spec.nodes["goal"][still_open])
    extended = FlatRelationEncoder(trees.table, spec=spec)
    assert "open_at_leaf" in extended.relation_names
    view = trees.view(1)
    batch = extended.encode(inputs={"tree": view})
    restored = FlatRelationEncoder(trees.table, spec=same)
    plain = restored.encode(inputs={"tree": view})
    for got, want in zip(graphs_of(batch), graphs_of(plain), strict=True):
        assert got.entities == want.entities and got.targets == want.targets
        assert {k: v for k, v in got.relations.items() if k != "open_at_leaf"} == want.relations
    assert int(np.asarray(batch.relation("open_at_leaf").counts()).sum()) > 0


@pytest.mark.parametrize("options, text", [
    (dict(predicate_virtual_nodes=True), "write predicate_virtual_nodes=False"),
    (dict(max_goal_level=1, repeated_literals="lowest"), 'write repeated_literals="every"'),
    (dict(layout="relation"), "are options of the encoder"),
])
def test_what_the_preset_does_not_say_is_refused(options, text):
    with pytest.raises(ValueError, match="^mymyr: encoding: ") as error:
        EncodingSpec.preset(horizon_mode="full", **options)
    assert text in str(error.value)
