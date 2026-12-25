"""The operands of a call are known by their positions and roles in the signature, never by their spelling: inputs
named like core operands, the live rows or a mask pair are inputs like any other; the control names of a sequence
(its count and ring head) are not field names; an absent optional sequence stays absent; and the history operands a
call gives together are checked by the signature, before any row is read. Each call is compared with the eager CPU
executor."""

import json
import random

import numpy as np
import pytest

import mymyr
from mymyr._core import _encoding
from mymyr.encoding import EncodingSpec, FlatRelationEncoder, _call

from test_encoding_events import OPTIONS, walked
from test_encoding_relations import random_rows, table  # noqa: F401 (table is a fixture)

if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)

DTYPES = {"uint64": np.uint64, "int64": np.int64, "int32": np.int32, "uint8": np.uint8}


def host_call(encoder, slots, caps):
    """The results of the host call of the positional operands ``slots`` (mymyr.encoding._call.operands) by name."""
    present = tuple(s is not None for s in slots)
    variant = _call.template(encoder).variant(present)
    arrays = [np.ascontiguousarray(slots[k], DTYPES[op["dtype"]])
              for op, k in zip(variant.signature["operands"], variant.slots, strict=True)]
    capacities = _call.capacities_of(encoder, caps)
    call = _encoding.HostCall(encoder, list(present[:-1]), "words", present[-1], [list(a.shape) for a in arrays],
                              list(capacities[:4]), list(capacities[4:]))
    results = [np.full(tuple(e), 0x5A, DTYPES[r[1]]) for e, r in zip(call.results, variant.results, strict=True)]
    call.encode([a.ctypes.data for a in arrays], [r.ctypes.data for r in results], 2)
    return dict(zip(variant.names, results, strict=True))


def same(got, want):
    """Every array of the batch ``want`` has the bytes of the call result ``got``'s entry."""
    for name, value in want.as_dict().items():
        if np.ndim(value):
            assert np.ascontiguousarray(got[name]).tobytes() == np.ascontiguousarray(value).tobytes(), name


def rows_of(table, seed, graphs=5):
    rows = random_rows(table, random.Random(seed), graphs, 3, 2, False)
    states = np.zeros((graphs, table.words), np.uint64)
    for g, row in enumerate(rows):
        words = np.asarray(row["state"].words)
        states[g, :len(words)] = words
    return rows, states, np.array([r["instance"] for r in rows], np.int32)


def words_of(table, states):
    out = np.zeros((len(states), table.words), np.uint64)
    for g, state in enumerate(states):
        words = np.asarray(state.words)
        out[g, :len(words)] = words
    return out


def snapshot_definition(name):
    """The facts of `on` that a state-words input named `name` does not have."""
    spec = EncodingSpec()
    on = spec.state.facts("on", arity=2)
    snapshot = spec.input.state_words(name)
    new_on = on - snapshot.facts("on", arity=2)
    spec.relation("new_on", each=new_on, slots=new_on.objects)
    return spec


@pytest.mark.parametrize("name", ["history_previous_pos", "live", "subgoal_pos_words"])
def test_state_words_named_like_core_operands_are_inputs(table, name):
    encoder = FlatRelationEncoder(table, spec=snapshot_definition(name))
    rows, states, ids = rows_of(table, 3)
    # the snapshot's first word zero: read as the live rows, it would leave no graph
    previous = words_of(table, [r["previous"] or r["state"] for r in rows])
    previous[:, 0] = 0
    caps = {"entities": 400, "args": 4000}
    want = encoder.encode(states, task_ids=ids, inputs={name: previous}, capacities={"graphs": len(rows), **caps})
    assert want.sizes["tuples"] > 0
    same(host_call(encoder, _call.operands(encoder, states, ids, inputs={name: previous}), caps), want)


@pytest.mark.parametrize("name", ["subgoal_log", "history_log", "action_log"])
def test_rows_named_like_core_operands_are_inputs(table, name):
    spec = EncodingSpec()
    log = spec.input.rows(name, keep_last=2)
    entry = spec.entities("entry", log)
    spec.relation("entry_item", each=log, slots=entry[log.item])
    rows_input = spec.input.rows(name.replace("_log", "_candidates"))
    spec.relation("candidate", each=rows_input, slots=rows_input.objects("objects", 2))
    encoder = FlatRelationEncoder(table, spec=spec)
    rows, states, ids = rows_of(table, 4)
    G = len(rows)
    inputs = {name: (np.array([g % 4 for g in range(G)], np.int32),),
              name.replace("_log", "_candidates"): (np.array([g % 3 for g in range(G)], np.int32),
                                                    np.zeros((G, 2, 2), np.int32))}
    caps = {"entities": 400, "args": 4000, "collections": {"entry": 64}}
    want = encoder.encode(states, task_ids=ids, inputs=inputs, capacities={"graphs": G, **caps})
    assert want.sizes["tuples"] > 0
    same(host_call(encoder, _call.operands(encoder, states, ids, inputs=inputs), caps), want)


@pytest.mark.parametrize("field", ["count", "head", "first", "objects"])
def test_the_control_names_of_rows_are_no_column_names(field):
    spec = EncodingSpec()
    trace = spec.input.rows("trace", keep_last=2)
    with pytest.raises(ValueError, match="column"):
        trace.field(field)
    with pytest.raises(ValueError, match="column"):
        trace.signed_masks(field)
    # nor in a record
    spec = EncodingSpec()
    trace = spec.input.rows("trace", keep_last=2)
    step = spec.entities("step", trace, fields={"value": trace.field("value")})
    spec.relation("step_item", each=trace, slots=step[trace.item])
    record = json.loads(json.dumps(spec.to_dict()).replace('"value"', f'"{field}"'))
    if field == "first":  # a stored text may have a column of this name: its rows then have no operand ``first``
        restored = EncodingSpec.from_dict(record)
        assert restored.to_dict() == record
        return
    with pytest.raises(ValueError, match="column"):
        EncodingSpec.from_dict(record)


def test_inputs_whose_names_end_like_masks_are_independent(table):
    spec = EncodingSpec()
    on = spec.state.facts("on", arity=2)
    for name in ("candidate_pos", "candidate_neg"):
        snapshot = spec.input.state_words(name, optional=True)
        kept = on & snapshot.facts("on", arity=2)
        spec.relation("kept_" + name, each=kept, slots=kept.objects)
    encoder = FlatRelationEncoder(table, spec=spec)
    rows, states, ids = rows_of(table, 5)
    caps = {"entities": 400, "args": 4000}
    wide = np.concatenate([states, np.zeros((len(rows), 1), np.uint64)], axis=1)
    for inputs in ({"candidate_pos": states}, {"candidate_neg": states},
                   {"candidate_pos": states, "candidate_neg": wide}):
        want = encoder.encode(states, task_ids=ids, inputs=inputs, capacities={"graphs": len(rows), **caps})
        same(host_call(encoder, _call.operands(encoder, states, ids, inputs=inputs), caps), want)


def test_a_field_named_like_derived_masks_is_given_with_its_sequence(table):
    spec = EncodingSpec()
    trace = spec.input.rows("trace", keep_last=2, optional=True)
    step = spec.entities("step", trace,
                         fields={"a": trace.field("derived_pos"), "b": trace.field("pos")})
    spec.relation("step_item", each=trace, slots=step[trace.item])
    encoder = FlatRelationEncoder(table, spec=spec)
    names = [op["name"] for op in encoder.signature["operands"]]
    for missing in ("trace.derived_pos", "trace.pos"):
        present = [name in ("states", "trace.count", "trace.derived_pos", "trace.pos") and name != missing
                   for name in names]
        with pytest.raises(ValueError, match="given together"):
            _encoding.call_signature(encoder, present)


def test_an_absent_optional_sequence_with_fields_is_an_empty_collection(table):
    spec = EncodingSpec()
    clear = spec.state.facts("clear", arity=1)
    spec.relation("clear_now", each=clear, slots=clear.objects)
    trace = spec.input.rows("trace", keep_last=2, optional=True)
    step = spec.entities("step", trace, fields={"dt": trace.field("dt")})
    spec.relation("step_item", each=trace, slots=step[trace.item])
    encoder = FlatRelationEncoder(table, spec=spec)
    rows, states, ids = rows_of(table, 6)
    G = len(rows)
    caps = {"entities": 400, "args": 4000, "collections": {"step": 16}}
    absent = encoder.encode(states, task_ids=ids, capacities={"graphs": G, **caps})
    got = host_call(encoder, _call.operands(encoder, states, ids), caps)
    same(got, absent)
    assert got["sizes"][5] == 0 and got["sizes"][1] > 0
    # a present sequence without items (width 0) is another variant, with the same batch
    empty = {"trace": (np.zeros(G, np.int32), np.zeros((G, 0), np.int32))}
    same(host_call(encoder, _call.operands(encoder, states, ids, inputs=empty), caps),
         encoder.encode(states, task_ids=ids, inputs=empty, capacities={"graphs": G, **caps}))


def history_present(encoder, without=(), only=None):
    names = [op["name"] for op in encoder.signature["operands"]]
    given = {"states"} | {n for n in names if n.startswith("history_")}
    if only is not None:
        given = {"states"} | set(only)
    return [n in given and n not in without for n in names]


def history_encoder():
    return FlatRelationEncoder(walked(5, (4, 0, 2, 6))[0], **OPTIONS)


@pytest.mark.parametrize("without,only", [
    ((), None),
    (("history_derived_pos", "history_derived_neg"), None),
    ((), ("history_dt", "history_count", "history_action_schema", "history_action_binding")),  # steps of actions alone
    ((), ("history_count",)),
], ids=["all", "no-derived", "actions-alone", "count-alone"])
def test_history_operands_in_admissible_combinations_are_a_variant(without, only):
    encoder = history_encoder()
    _encoding.call_signature(encoder, history_present(encoder, without, only))


@pytest.mark.parametrize("without,only", [
    (("history_action_schema",), None),
    (("history_action_binding",), None),
    (("history_dt",), None),
    (("history_pos", "history_neg"), None),
    ((), ("history_dt",)),
], ids=["bindings-without-schemas", "schemas-without-bindings", "steps-without-dt", "derived-without-masks",
        "dt-without-steps"])
def test_history_operands_in_other_combinations_are_refused_by_the_signature(without, only):
    encoder = history_encoder()
    with pytest.raises(ValueError, match="history"):
        _encoding.call_signature(encoder, history_present(encoder, without, only))


def test_history_bindings_narrower_than_the_table_refuse_the_call():
    source, rows, history = walked(5, (4, 0, 2, 6))
    encoder = FlatRelationEncoder(source, **OPTIONS)
    caps = {"entities": 400, "args": 4000, "targets": 400, "history": 64}
    pos, neg, dt, count, dpos, dneg, schema, binding = history
    narrow = (pos, neg, dt, count, dpos, dneg, schema, np.ascontiguousarray(binding[:, :, :1]))
    with pytest.raises(ValueError, match="bindings"):
        host_call(encoder, _call.operands(encoder, np.asarray(rows), history=narrow), caps)
