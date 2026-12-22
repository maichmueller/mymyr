"""Relation definitions of the flat encoder (EncodingSpec): declaring them from typed handles, binding them to a table,
their identity and serialized forms, explain(), the schema records and pickles of custom schemas, and the refusal to
encode a custom definition without its inputs."""

import json
import pickle

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from mymyr.encoding import EncodingSchema, EncodingSpec, FlatRelationEncoder

from conftest import ROOT, text_task
from test_encoding_schema import FINGERPRINT_VARIANTS

PHYSICAL = ("layout", "index_dtype", "numeric_dtype", "emit_counts", "entity_arrays", "statics", "outputs",
            "constant_labels")
needs_pddl = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the loki front end")


def worked_example(spec=None):
    """The facts of on that the previous state words do not have, bounded candidate rows, and a trace whose four
    newest steps are entities linked to their successors and to the steps two back."""
    spec = EncodingSpec() if spec is None else spec
    previous = spec.input.state_words("previous")
    on = spec.state.facts("on", arity=2)
    new_on = on - previous.facts("on", arity=2)
    added = spec.relation("added_on", each=new_on, slots=new_on.objects)

    candidates = spec.input.object_rows("candidates", arity=2)
    spec.relation("proposed_support", each=candidates, slots=candidates.objects)

    trace = spec.input.sequence("trace", keep_last=4)
    dt = trace.field("dt", dtype="int32")
    step = spec.entities("step", each=trace, ref=trace.source_index, fields={"dt": dt})
    pair = trace.pairs(0, 1)
    spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    back = trace.pairs(2, 0)
    spec.relation("two_steps_back", each=back, slots=(step[back.left], step[back.right]))
    return spec, added


@pytest.fixture(scope="module")
def blocks():
    return text_task("blocks__probBLOCKS-8-0")


def test_the_worked_example_binds_to_a_table(blocks):
    spec, added = worked_example()
    encoder = FlatRelationEncoder(blocks, spec=spec)
    schema = encoder.schema
    assert schema.custom and spec.frozen
    assert encoder.spec == spec
    assert schema.relation_names == ["added_on", "next_step", "proposed_support", "two_steps_back"]
    assert schema.relation_id(added) == schema.relation_id("added_on") == 0
    assert schema.relation_lanes == ["custom"] * 4
    assert schema.relation_arities == [2, 2, 2, 2]
    assert schema.relation_logical_arities == [2, 0, 2, 0]
    assert schema.entity_role_names[-1] == "step"
    assert schema.slot_role_names[-1] == "step_slot"
    step_slot = len(schema.slot_role_names) - 1
    assert schema.relation_slot_roles[1] == [step_slot, step_slot]
    assert schema.relation_slot_roles[0] == [0, 0]  # argument slots

    # a preset extended by declarations: the preset's relations and the definition's, sorted together
    extended, _ = worked_example(EncodingSpec.preset(goal_derivations=()))
    custom = EncodingSchema(blocks, spec=extended)
    builtin = EncodingSchema(blocks, goal_derivations=())
    assert custom.custom and not builtin.custom
    assert sorted(custom.relation_names) == custom.relation_names
    assert set(custom.relation_names) == set(builtin.relation_names) | set(schema.relation_names)
    assert custom.schema_fingerprint != builtin.schema_fingerprint


@needs_pddl
def test_constant_labels_are_part_of_the_fingerprint():
    """Two encoders of one definition, with and without the constants' labels, do not take each other's batches; the
    encoder without them has the fingerprint it has when the option is left out."""
    domain = ROOT / "tests/data/pddl/gripper"
    task = mymyr.Task.from_pddl(domain / "domain.pddl", domain / "p01.pddl")
    spec = EncodingSpec()
    at = spec.state.facts("at", arity=2)
    spec.relation("place", each=at, slots=at.objects)
    plain, labelled = FlatRelationEncoder(task, spec=spec), FlatRelationEncoder(task, spec=spec, constant_labels=True)
    assert FlatRelationEncoder(task, spec=spec, constant_labels=False).schema_fingerprint == plain.schema_fingerprint
    assert labelled.schema_fingerprint != plain.schema_fingerprint
    assert pickle.loads(pickle.dumps(labelled)).schema_fingerprint == labelled.schema_fingerprint
    assert encoding.schema_from_dict(encoding.schema_to_dict(labelled.schema), task).schema_fingerprint \
        == labelled.schema_fingerprint
    rows = task.encode([task.initial_state])
    caps = dict(graphs=1, entities=64, args=64)
    batch = plain.encode(rows, capacities=caps)
    assert plain.encode(rows, capacities=caps, into=batch) is batch
    with pytest.raises(ValueError, match="is a batch of another schema"):
        labelled.encode(rows, capacities=caps, into=batch)
    with pytest.raises(ValueError, match="schema"):
        encoding.collate([plain.encode(rows), labelled.encode(rows)])


def test_handles_are_typed_and_belong_to_one_definition():
    spec, added = worked_example()
    assert isinstance(spec.input["previous"], encoding.StateWords)
    assert isinstance(spec.input["candidates"], encoding.ObjectRows)
    assert isinstance(spec.input["trace"], encoding.SequenceInput)
    assert spec.input["trace"].keep_last == 4
    view = spec.handle("view", "(state.facts(on/2) - previous.facts(on/2))")
    assert isinstance(view, encoding.Facts) and view.predicate == "on" and view.arity == 2
    assert isinstance(spec.handle("view", "trace.pairs(0, 1)"), encoding.Pairs)
    assert isinstance(spec.handle("field", "trace.dt"), encoding.SequenceField)
    assert spec.relation("added_on") == added and hash(spec.relation("added_on")) == hash(added)
    assert added.kind == "relation" and added.key == "added_on" and added.spec == spec
    assert {added: 1}[spec.relation("added_on")] == 1
    assert spec.collection("step").kind == "collection"
    with pytest.raises(ValueError, match="has no relation 'missing'"):
        spec.relation("missing")

    # a handle of another definition, also one with the same declarations
    other, other_added = worked_example()
    assert other_added != added
    on = spec.state.facts("on", arity=2)
    with pytest.raises(ValueError, match="belongs to another definition"):
        spec.relation("foreign", each=other.state.facts("on", arity=2), slots=on.objects)
    with pytest.raises(ValueError, match="belongs to another definition"):
        _ = on - other.input["previous"].facts("on", arity=2)
    with pytest.raises(ValueError, match="already has the relation 'added_on'"):
        spec.relation("added_on", each=on, slots=on.objects)
    with pytest.raises(ValueError, match="an invalid projection"):
        spec.relation("wrong", each=on, slots=spec.state.facts("clear", arity=1).objects)
    with pytest.raises(ValueError, match="'state' is reserved"):
        spec.input.state_words("state")
    for core in ("derived", "action_schema", "action_status"):
        with pytest.raises(ValueError, match=f"'{core}' is the name of a core operand of an encode call"):
            spec.input.state_words(core)
    with pytest.raises(ValueError, match="kind is 'fluent', 'derived', 'static' or None"):
        spec.state.facts("on", arity=2, kind="numeric")
    with pytest.raises(TypeError, match="Slots or a sequence of Slots"):
        spec.relation("bad_slots", each=on, slots=[1])
    spec.freeze()
    with pytest.raises(ValueError, match="the definition is frozen"):
        spec.input.state_words("late")


def test_the_fingerprint_is_the_logical_identity_of_a_definition():
    def difference(reverse=False, intersect=False, optional=False):
        spec = EncodingSpec()
        on = spec.state.facts("on", arity=2)
        previous = spec.input.state_words("previous", optional=optional).facts("on", arity=2)
        view = (on & previous) if intersect else (previous - on) if reverse else (on - previous)
        spec.relation("r", each=view, slots=view.objects)
        return spec.fingerprint

    prints = [difference(), difference(reverse=True), difference(intersect=True), difference(optional=True)]
    assert len(set(prints)) == len(prints)
    assert difference() == difference()

    # declaration order does not matter, slot order does
    a, _ = worked_example()
    b = EncodingSpec()
    trace = b.input.sequence("trace", keep_last=4)
    step = b.entities("step", each=trace, ref=trace.source_index, fields={"dt": trace.field("dt")})
    back = trace.pairs(2, 0)
    b.relation("two_steps_back", each=back, slots=step[back.left] + step[back.right])
    pair = trace.pairs(0, 1)
    b.relation("next_step", each=pair, slots=[step[pair.left], step[pair.right]])
    candidates = b.input.object_rows("candidates", arity=2)
    b.relation("proposed_support", each=candidates, slots=candidates.objects)
    new_on = b.state.facts("on", arity=2) - b.input.state_words("previous").facts("on", arity=2)
    b.relation("added_on", each=new_on, slots=new_on.objects)
    assert a.canonical == b.canonical and a.fingerprint == b.fingerprint
    swapped = EncodingSpec()
    trace = swapped.input.sequence("trace", keep_last=4)
    step = swapped.entities("step", each=trace, ref=trace.source_index)
    pair = trace.pairs(0, 1)
    swapped.relation("next_step", each=pair, slots=(step[pair.right], step[pair.left]))
    straight = EncodingSpec()
    trace = straight.input.sequence("trace", keep_last=4)
    step = straight.entities("step", each=trace, ref=trace.source_index)
    pair = trace.pairs(0, 1)
    straight.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    assert swapped.fingerprint != straight.fingerprint


def test_equal_definitions_and_their_handles_compare_and_hash_by_value():
    """A frozen definition equals its copies restored by pickle and from_dict, and another one with the same
    declarations; its handles equal theirs of the same kind and key, so either keys a dict. An open definition equals
    only itself, and comparing does not freeze it."""
    spec, _ = worked_example(EncodingSpec.preset(goal_derivations=("plain",)))
    twin, _ = worked_example(EncodingSpec.preset(goal_derivations=("plain",)))
    assert not spec.frozen and spec == spec and spec != twin and not spec.frozen and not twin.frozen
    spec.freeze()
    assert spec != twin and not twin.frozen  # the open twin equals only itself
    restored = EncodingSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    loaded = pickle.loads(pickle.dumps(spec))
    assert hash(twin) == hash(spec) and twin.frozen  # hashing freezes a definition
    for other in (restored, loaded, twin):
        assert other == spec and spec == other and hash(other) == hash(spec)
        for name in ("next_step", "added_on"):
            assert other.relation(name) == spec.relation(name)
            assert hash(other.relation(name)) == hash(spec.relation(name))
        assert other.collection("step") == spec.collection("step") and other.input["trace"] == spec.input["trace"]
        assert other.relation("next_step") != spec.relation("added_on")
    assert len({spec, restored, loaded, twin}) == 1
    assert {spec.relation("next_step"): 1}[restored.relation("next_step")] == 1
    other, _ = worked_example(EncodingSpec.preset(goal_derivations=()))
    assert other != spec and other.relation("next_step") != spec.relation("next_step")
    assert spec != "spec" and spec.relation("next_step") != "next_step"
    with pytest.raises(ValueError, match="frozen"):
        twin.input.sequence("late", keep_last=1)


def test_a_definition_round_trips_through_its_dict_json_and_pickle():
    spec, _ = worked_example(EncodingSpec.preset(goal_derivations=("plain",)))
    record = spec.to_dict()
    assert record["format"] == 1 and record["preset"]["goal_derivations"] == ["plain"]
    assert json.loads(json.dumps(record)) == record
    restored = EncodingSpec.from_dict(json.loads(json.dumps(record)))
    assert restored.frozen and restored.canonical == spec.canonical and restored.fingerprint == spec.fingerprint
    loaded = pickle.loads(pickle.dumps(spec))
    assert loaded.fingerprint == spec.fingerprint
    assert loaded.relation("next_step").key == "next_step"
    broken = json.loads(json.dumps(record))
    broken["format"] = 7
    with pytest.raises(ValueError, match="the serialized definition"):
        EncodingSpec.from_dict(broken)
    with pytest.raises(TypeError):
        EncodingSpec.from_dict("{}")


def test_an_unedited_preset_is_the_schema_of_its_options():
    task = text_task("philosophers__p03-phil4")
    for name, options in {"default": {}, **FINGERPRINT_VARIANTS}.items():
        if "horizon_mode" in options:
            continue
        logical = {k: v for k, v in options.items() if k not in PHYSICAL}
        physical = {k: v for k, v in options.items() if k in PHYSICAL}
        spec = EncodingSpec.preset(**logical)
        assert spec.is_preset, name
        bound = EncodingSchema(task, spec=spec, **physical)
        builtin = EncodingSchema(task, **options)
        assert not bound.custom, name
        assert bound.schema_fingerprint == builtin.schema_fingerprint, name
        assert bound.relation_names == builtin.relation_names, name
        assert bound.relation_slot_roles == builtin.relation_slot_roles, name
        assert encoding.schema_to_dict(bound) == encoding.schema_to_dict(builtin), name
        # the preset of a flat schema is its definition
        assert builtin.spec.fingerprint == spec.fingerprint, name
    with pytest.raises(ValueError, match="a horizon encoding has no definition form"):
        EncodingSpec.preset(horizon_mode="full")
    with pytest.raises(ValueError, match="are options of the encoder"):
        EncodingSpec.preset(layout="relation")
    with pytest.raises(TypeError):
        EncodingSpec.preset(no_such_option=True)
    assert EncodingSchema(task, horizon_mode="full").spec is None


def test_an_unedited_preset_encodes_as_its_options(blocks):
    states = [blocks.initial_state]
    builtin = FlatRelationEncoder(blocks, goal_derivations=(), layout="relation")
    preset = FlatRelationEncoder(blocks, spec=EncodingSpec.preset(goal_derivations=()), layout="relation")
    assert preset.schema_fingerprint == builtin.schema_fingerprint and not preset.schema.custom
    a, b = builtin.encode(states).as_dict(), preset.encode(states).as_dict()
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key
    # with spec= the logical options come from the definition
    with pytest.raises(ValueError, match="pass only the physical options"):
        FlatRelationEncoder(blocks, spec=EncodingSpec(), include_static=False)
    with pytest.raises(ValueError, match="pass only the physical options"):
        EncodingSchema(blocks, spec=EncodingSpec(), horizon_mode="full")


def test_a_custom_definition_needs_its_inputs(blocks):
    spec, _ = worked_example()
    encoder = FlatRelationEncoder(blocks, spec=spec)
    with pytest.raises(ValueError, match="the input 'candidates' is required"):
        encoder.encode([blocks.initial_state])
    with pytest.raises(ValueError, match=r"input_shapes\['candidates'\]: K, its rows"):
        encoder.capacity_bounds(blocks, 4)
    # the device path reads the definition's inputs and collections from the signature
    from mymyr.encoding._device import layout_of

    layout = layout_of(encoder)
    assert layout.inputs == (("candidates", "object_rows", 2, ()), ("previous", "state_words", 0, ()),
                             ("trace", "sequence", 0, (("dt", "int32"),)))
    assert layout.collections == (("step", ("dt",), ("step_offsets", "step_entity", "step_dt")),)
    assert layout.collections[0].offsets == "step_offsets" and layout.collections[0].values == {"dt": "step_dt"}


def test_explain_shows_the_source_slots_operator_and_bound_of_each_relation(blocks):
    spec, _ = worked_example(EncodingSpec.preset(goal_derivations=()))
    encoder = FlatRelationEncoder(blocks, spec=spec)
    x = encoder.explain()
    assert isinstance(x, encoding.Explanation)
    assert [plan.name for plan in x.relations] == encoder.relation_names
    added = x.relation("added_on")
    assert (added.lane, added.op, added.source) == ("custom", "mask_difference", "(state.facts(on/2) - previous.facts(on/2))")
    assert added.kernel == "objects2" and x.relation("on").kernel == ""
    assert added.slots == ("object 0", "object 1") and added.bound == "slots(on)"
    on = x.relation("on")
    assert (on.op, on.bound) == ("fluent_slots", "slots(on)")
    assert added.max_tuples == on.max_tuples > 0  # the instance's slots of on
    support = x.relation("proposed_support")
    assert (support.op, support.bound, support.max_tuples) == (
        "object_rows", "min(count[candidates], K[candidates])", None)
    next_step = x.relation("next_step")
    assert next_step.slots == ("step[left]", "step[right]")
    assert (next_step.op, next_step.kernel, next_step.bound, next_step.max_tuples) == (
        "sequence_pairs", "left_right", "max(min(count[trace], 4) - 1, 0)", 3)
    assert x.relation("two_steps_back").max_tuples == 2
    assert [i.name for i in x.inputs] == ["candidates", "previous", "trace"]
    assert [a["name"] for a in x.inputs[2].arrays] == ["trace.count", "trace.head", "trace.dt"]
    assert (x.derived_instances, x.instances) == (0, 1)
    assert "added_on [custom] mask_difference/objects2 <- (state.facts(on/2) - previous.facts(on/2))" in str(x)
    with pytest.raises(KeyError):
        x.relation("missing")
    # an encoder of keyword options explains its built-in relations
    plain = FlatRelationEncoder(blocks).explain()
    assert plain.inputs == () and plain.relation("on").op == "fluent_slots"


def test_the_signature_lists_the_operands_and_results_of_a_call(blocks):
    spec, _ = worked_example()
    schema = EncodingSchema(blocks, spec=spec, index_dtype="int64")
    s = schema.signature
    assert [a["name"] for a in s["operands"]] == ["states", "task_ids", "derived", "candidates.count",
                                                 "candidates.objects", "previous", "trace.count", "trace.head",
                                                 "trace.dt"]
    assert [a["name"] for a in s["results"]][-4:] == ["step_offsets", "step_entity", "step_dt", "sizes"]
    assert s["size_words"] == ("entities", "tuples", "args", "targets", "history", "status", "step")
    objects = s["operands"][4]
    assert objects == {"name": "candidates.objects", "dtype": "int32", "extents": ("G", "K[candidates]", "2"),
                       "row_axis": 0, "optional": False}
    assert s["results"][1]["dtype"] == "int64"
    assert EncodingSchema(blocks, horizon_mode="full").signature is None
    # a preset with action relations takes the expansion rows, one with shared statics writes their size words
    preset = EncodingSchema(blocks, spec=EncodingSpec.preset(goal_derivations=())).signature
    assert [a["name"] for a in preset["operands"]] == ["states", "task_ids", "derived", "action_offsets",
                                                      "action_schema", "action_binding", "action_parent",
                                                      "action_index", "action_status"]
    assert preset["operands"][5]["extents"] == ("X", "Bx") and all(a["optional"] for a in preset["operands"][3:])
    shared = EncodingSchema(blocks, statics="shared").signature
    assert [a["name"] for a in shared["results"]][-3:] == ["static_relations", "static_sizes", "sizes"]


def test_a_custom_schema_record_round_trips_and_restores_the_handles(blocks):
    spec, added = worked_example(EncodingSpec.preset(goal_derivations=()))
    schema = EncodingSchema(blocks, spec=spec, layout="relation")
    record = encoding.schema_to_dict(schema)
    assert set(record) == {"version", "spec", "physical", "fingerprint", "catalog", "roles", "signature", "fields"}
    assert record["physical"]["layout"] == "relation"
    assert record["fields"] == {"step": ["dt"]}
    assert record["roles"]["entity"][-1] == "step" and record["roles"]["target"] == list(schema.target_group_names)
    assert record["fingerprint"] == f"{schema.schema_fingerprint:016x}"
    assert json.loads(json.dumps(record)) == record
    for copy in (json.loads(json.dumps(record)), pickle.loads(pickle.dumps(record))):
        rebuilt = encoding.schema_from_dict(copy, blocks)
        assert rebuilt.custom and rebuilt.schema_fingerprint == schema.schema_fingerprint
        assert encoding.schema_to_dict(rebuilt) == record
        # the restored definition gives the handles by name and kind; the schema takes them and the original ones
        handle = rebuilt.spec.relation("added_on")
        assert rebuilt.relation_id(handle) == rebuilt.relation_id(added) == schema.relation_id(added)
    # a record whose catalog or vocabulary differs from the rebuilt schema's is refused
    altered = json.loads(json.dumps(record))
    altered["roles"]["entity"][-1] = "stage"
    with pytest.raises(ValueError, match="the record's roles differs"):
        encoding.schema_from_dict(altered, blocks)
    with pytest.raises(ValueError, match="has no dict 'signature'"):
        encoding.schema_from_dict({k: v for k, v in record.items() if k != "signature"}, blocks)
    # the physical options are the encoder's: they leave the fingerprint alone
    assert EncodingSchema(blocks, spec=spec).schema_fingerprint == schema.schema_fingerprint
    # a record of keyword options keeps its members
    assert set(encoding.schema_to_dict(EncodingSchema(blocks))) == {"version", "options", "fingerprint", "catalog"}


def test_a_custom_encoder_pickles_as_its_definition_and_physical_options(blocks):
    spec, added = worked_example()
    encoder = FlatRelationEncoder(blocks, spec=spec, index_dtype="int64")
    loaded = pickle.loads(pickle.dumps(encoder))
    assert loaded.schema.custom and loaded.schema_fingerprint == encoder.schema_fingerprint
    assert loaded.options["index_dtype"] == "int64"
    assert loaded.spec.fingerprint == spec.fingerprint
    assert loaded.schema.relation_id(added) == encoder.schema.relation_id(added)
    # the pickle of an encoder of keyword options holds its options
    reduced = FlatRelationEncoder(blocks).__reduce__()
    assert "spec" not in reduced[1][2]


@needs_pddl
def test_a_reordered_domain_binds_to_the_same_ids_and_fingerprint(tmp_path):
    directory = ROOT / "tests/data/pddl/blocks"
    text = (directory / "domain.pddl").read_text()
    declared = "(:predicates (on ?x ?y)\n\t       (ontable ?x)\n\t       (clear ?x)\n\t       (handempty)\n\t       (holding ?x)\n\t       )"
    assert declared in text
    reordered = tmp_path / "domain.pddl"
    reordered.write_text(text.replace(declared, "(:predicates (holding ?x) (handempty) (clear ?x) (ontable ?x) (on ?x ?y))"))
    a = mymyr.Task.from_pddl(directory / "domain.pddl", directory / "smedium.pddl")
    b = mymyr.Task.from_pddl(reordered, directory / "smedium.pddl")
    spec, added = worked_example(EncodingSpec.preset(goal_derivations=()))
    x, y = FlatRelationEncoder(a, spec=spec), FlatRelationEncoder(b, spec=spec)
    assert x.schema_fingerprint == y.schema_fingerprint
    assert x.relation_names == y.relation_names
    assert x.schema.relation_id(added) == y.schema.relation_id(added)
    assert x.explain().relation("added_on").max_tuples == y.explain().relation("added_on").max_tuples


def test_a_suite_binds_one_definition_to_each_domain():
    spec = EncodingSpec.preset(goal_derivations=())
    trace = spec.input.sequence("trace", keep_last=3)
    step = spec.entities("step", each=trace, ref=trace.source_index)
    pair = trace.pairs(0, 1)
    link = spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    blocks, gripper = text_task("blocks__probBLOCKS-8-0"), text_task("gripper__prob05")
    suite = encoding.SuiteEncoder(rl.TaskSuite([rl.TaskTable([blocks]), rl.TaskTable([gripper])]), spec=spec)
    assert all(schema.custom for schema in suite.schemas)
    assert all(encoder.spec == spec for encoder in suite.encoders)
    # each domain's catalog holds its own relations and the definition's, with ids of its own
    for schema, task in zip(suite.schemas, (blocks, gripper)):
        builtin = EncodingSchema(task, goal_derivations=())
        assert schema.relation_names == sorted([*builtin.relation_names, "next_step"])
        assert schema.relation_id(link) == schema.relation_names.index("next_step")
    # a definition that reads a predicate binds only where the domain has it
    reads = EncodingSpec()
    clear = reads.state.facts("clear", arity=1)
    reads.relation("clear_now", each=clear, slots=clear.objects)
    FlatRelationEncoder(blocks, spec=reads)
    with pytest.raises(ValueError, match="the domain has no predicate 'clear'"):
        FlatRelationEncoder(gripper, spec=reads)


def test_families_expand_per_domain_member_and_their_names_must_not_collide(blocks):
    """A relation over a family is one relation per member, named by its template; a generated name that is also a
    user's name, or a preset's, is refused when the definition binds, and a per-tuple target needs a relation over
    the items of a sequence."""
    from mymyr.encoding import NameTemplate

    def events(spec):
        trace = spec.input.sequence("trace", keep_last=2)
        step = spec.entities("step", each=trace, ref=trace.source_index)
        return trace.signed_atom_masks("seen"), trace.tagged_bindings("did"), step

    spec = EncodingSpec()
    seen, did, step = events(spec)
    fluent = spec.each_domain_predicate(static=False, derived=False)
    assert fluent.filter == {"static": False, "fluent": True, "derived": False, "equality": False, "compiled": True,
                             "types": False}
    name = "now+" + fluent.name
    assert isinstance(name, NameTemplate) and name.parameterized and name.text == "now+{name}"
    rows = seen.facts(fluent, +1)
    spec.relation(name, each=rows, slots=(step[rows.item], spec.predicate_slots(rows)))
    family = spec.each_normalized_action_family()
    actions = did.bindings(family)
    acted = spec.relation(family.qualified_name + "!", each=actions,
                          slots=(step[actions.item], spec.binding_slots(actions)))
    acted.prepend_tuple_target("acted")
    schema = FlatRelationEncoder(blocks, spec=spec).schema
    assert {"now+on", "now+clear", "now+holding", "now+handempty", "now+ontable", "stack!", "pick-up!"} <= set(
        schema.relation_names)
    assert "acted" in schema.target_group_names and "acted_target" in schema.entity_role_names

    clash = EncodingSpec()
    seen, _, step = events(clash)
    rows = seen.facts(clash.each_domain_predicate(), -1)
    clash.relation("gone_" + clash.each_domain_predicate().name, each=rows,
                   slots=(step[rows.item], clash.predicate_slots(rows)))
    on = clash.state.facts("on", arity=2)
    clash.relation("gone_on", each=on, slots=on.objects)
    with pytest.raises(ValueError, match="two relations are named 'gone_on'"):
        FlatRelationEncoder(blocks, spec=clash)

    preset = EncodingSpec.preset(history=True)
    seen, _, step = events(preset)
    rows = seen.facts(preset.each_domain_predicate(), +1)
    preset.relation("[+]" + preset.each_domain_predicate().name + "[hist]", each=rows,
                    slots=(step[rows.item], preset.predicate_slots(rows)))
    with pytest.raises(ValueError, match=r"the relation name '\[\+\][a-z-]+\[hist\]' of the definition is also"):
        FlatRelationEncoder(blocks, spec=preset)

    plain = EncodingSpec()
    clear = plain.state.facts("clear", arity=1)
    with pytest.raises(ValueError, match="per-tuple targets"):
        plain.relation("c", each=clear, slots=clear.objects).prepend_tuple_target("mark")

    roles = EncodingSpec()
    trace = roles.input.sequence("trace", keep_last=2)
    marked = roles.entities("mark_target", each=trace, ref=trace.source_index)
    rows = trace.signed_atom_masks("seen").facts("clear", +1, arity=1)
    seen_clear = roles.relation("seen_clear", each=rows, slots=(marked[rows.item], roles.predicate_slots(rows)))
    seen_clear.prepend_tuple_target("mark")
    with pytest.raises(ValueError, match="the collection 'mark_target' has the entity role of the targets"):
        FlatRelationEncoder(blocks, spec=roles)

    # two templates that give members of their families the same name: on + "table" and ontable
    twice = EncodingSpec()
    seen, _, step = events(twice)
    family = twice.each_domain_predicate(static=False)
    for sign, name in ((+1, family.name + "table"), (-1, family.name)):
        rows = seen.facts(family, sign)
        twice.relation(name, each=rows, slots=(step[rows.item], twice.predicate_slots(rows)))
    with pytest.raises(ValueError, match="two relations are named 'ontable'"):
        FlatRelationEncoder(blocks, spec=twice)


def test_every_array_of_a_collection_has_a_name_no_other_array_has():
    """A collection's arrays are named by the collection and its fields: two that give one name are refused when the
    second is declared, naming both; names that merely prefix each other are fine."""
    for field_first in (True, False):
        spec = EncodingSpec()
        s1, s2 = spec.input.sequence("s1", keep_last=3), spec.input.sequence("s2", keep_last=3)

        def a():
            spec.entities("a", each=s1, ref=s1.source_index, fields={"b_offsets": s1.field("x")})

        def ab():
            spec.entities("a_b", each=s2, ref=s2.source_index)

        (a if field_first else ab)()
        owners = ("the offsets of collection 'a_b' and the field 'b_offsets' of collection 'a'" if field_first else
                  "the field 'b_offsets' of collection 'a' and the offsets of collection 'a_b'")
        with pytest.raises(ValueError, match=f"two arrays are named 'a_b_offsets': {owners}; rename one of them"):
            (ab if field_first else a)()
    spec = EncodingSpec()
    s1, s2 = spec.input.sequence("s1", keep_last=3), spec.input.sequence("s2", keep_last=3)
    spec.entities("a_b", each=s2, ref=s2.source_index, fields={"y": s2.field("y")})
    with pytest.raises(ValueError, match="two arrays are named 'a_b_entity': the field 'b_entity' of collection 'a' "
                                         "and the entity ids of collection 'a_b'"):
        spec.entities("a", each=s1, ref=s1.source_index, fields={"b_entity": s1.field("x")})
    with pytest.raises(ValueError, match="two arrays are named 'a_b_y'"):
        spec.entities("a", each=s1, ref=s1.source_index, fields={"b_y": s1.field("x")})
    spec.entities("a", each=s1, ref=s1.source_index, fields={"b_x": s1.field("x")})
    with pytest.raises(ValueError, match="the field 'objects' of collection 'num' gives the output num_objects, an "
                                         "array of every batch"):
        spec.entities("num", each=s1, ref=s1.source_index, fields={"objects": s1.field("x")})


def test_a_collection_array_cannot_take_the_name_of_an_attribute_of_a_batch():
    """No collection array takes the name of an attribute of the host, device or JAX batch (such as device_sizes, the
    size words of a batch encoded with capacities): the attribute would shadow the array or the array the attribute."""
    spec = EncodingSpec()
    s = spec.input.sequence("s", keep_last=3)
    with pytest.raises(ValueError, match="two arrays are named 'device_sizes': the field 'sizes' of collection "
                                         "'device' and the batch's own device_sizes; rename the collection or its "
                                         "field"):
        spec.entities("device", each=s, ref=s.source_index, fields={"sizes": s.field("x")})
    with pytest.raises(ValueError, match="two arrays are named 'as_dict'"):
        spec.entities("as", each=s, ref=s.source_index, fields={"dict": s.field("x")})
    classes = [encoding.FlatBatch, encoding.DeviceFlatBatch]
    try:
        from mymyr.encoding.jax import JaxFlatBatch
        classes.append(JaxFlatBatch)
    except ImportError:
        pass
    names = {n for c in classes for n in dir(c) if not n.startswith("_") and "_" in n}
    assert {"device_sizes", "device_graphs", "device_static_sizes", "nbytes_by_array"} <= names
    for name in sorted(names):
        collection, field = name.split("_", 1)
        with pytest.raises(ValueError):
            spec.entities(collection, each=s, ref=s.source_index, fields={field: s.field("x")})
    spec.entities("device", each=s, ref=s.source_index, fields={"size": s.field("x")})  # the name of no attribute
