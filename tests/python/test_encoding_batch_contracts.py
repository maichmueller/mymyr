"""What consumers of a relation definition's batches rely on beyond its logical schema: a batch encoded into again has
the physical storage of its new encoder, an independent event log with the history's target names reconstructs and
collates, a description reads the layout and the table of the batch, a nullary relation's view decodes its tuples, a
reconstructed batch has one account of its sizes, and the pairs of a sequence may relate a position to itself."""

import itertools
import random

import numpy as np
import pytest

import mymyr
from mymyr import rl
from mymyr.encoding import EncodingSpec, EventNames, FlatBatch, FlatRelationEncoder, collate, event_relations

from test_encoding_events import events_of, walked
from test_encoding_relations import BLOCKS, call_inputs, definition, random_rows, table  # noqa: F401

if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)


def rows_of(table, seed, graphs=4, H=4, K=2):
    spec, h = definition()
    rows = random_rows(table, random.Random(seed), graphs, H, K, False)
    states = [r["state"] for r in rows]
    ids = np.array([r["instance"] for r in rows], np.int32)
    inputs = call_inputs(h, rows, H, K, True, table.words)
    return rows, states, ids, {(k if isinstance(k, str) else k.key): v for k, v in inputs.items()}


PHYSICAL = [dict(zip(("index_dtype", "layout", "emit_counts", "entity_arrays"), values))
            for values in itertools.product(("int32", "int64"), ("graph", "relation"), (True, False),
                                            ("always", "auto"))]


def test_a_batch_is_encoded_into_only_by_an_encoder_of_its_physical_options(table):
    spec, _ = definition()
    encoders = [FlatRelationEncoder(table, spec=spec, **physical) for physical in PHYSICAL]
    assert len({encoder.schema_fingerprint for encoder in encoders}) == 1
    rows, states, ids, inputs = rows_of(table, 1)
    caps = {"graphs": len(rows), "entities": 200, "args": 2000, "collections": {"step": 32}}
    batches = [encoder.encode(states, task_ids=ids, inputs=inputs, capacities=caps) for encoder in encoders]
    for i, batch in enumerate(batches):
        for j, encoder in enumerate(encoders):
            if i == j:  # the batch's own encoder writes it
                assert encoder.encode(states, task_ids=ids, inputs=inputs, capacities=caps, into=batch) is batch
            else:
                with pytest.raises(ValueError, match="into"):
                    encoder.encode(states, task_ids=ids, inputs=inputs, capacities=caps, into=batch)


def test_an_independent_event_log_with_the_history_target_names_reconstructs_and_collates():
    source, rows, history = walked(5, (4, 0, 2, 6))
    spec = EncodingSpec()
    events = spec.input.sequence("events", keep_last=3)
    seen, did = events.signed_atom_masks("seen"), events.tagged_bindings("did")
    moment = spec.entities("moment", each=events, ref=events.source_index, fields={"at": events.field("at")})
    event_relations(spec, moment, seen, did, names=EventNames.history(), targets=True)
    encoder = FlatRelationEncoder(source, spec=spec)
    assert not encoder.schema.options["history"]
    batch = encoder.encode(rows, inputs={"events": events_of(history)})
    assert batch.sizes is None and np.asarray(batch.as_dict()["target_offsets"])[-1] > 0
    again = FlatBatch.from_arrays(encoder.schema, batch.as_dict())
    for name, value in batch.as_dict().items():
        assert np.array_equal(np.asarray(again.as_dict()[name]), np.asarray(value)), name
    both = collate([batch, again])
    assert both.num_graphs == 2 * batch.num_graphs
    FlatBatch.from_arrays(encoder.schema, both.as_dict())


def unary_definition():
    spec = EncodingSpec()
    for predicate in ("clear", "ontable"):
        facts = spec.state.facts(predicate, arity=1)
        spec.relation(predicate + "_now", each=facts, slots=facts.objects)
    return spec


def test_a_description_reads_the_layout_of_the_batch(table):
    spec = unary_definition()
    graph = FlatRelationEncoder(table, spec=spec)
    relation = FlatRelationEncoder(table, spec=spec, layout="relation")
    rows, states, ids, _ = rows_of(table, 2, graphs=3)
    for producer, reader in ((graph, relation), (relation, graph)):
        batch = producer.encode(states, task_ids=ids)
        for g in range(len(rows)):
            assert reader.describe(batch, g) == producer.describe(batch, g)
            assert reader.entity_names(batch, g) == producer.entity_names(batch, g)


def renamed_blocks_problem(path, objects):
    path.write_text(f"(define (problem five) (:domain BLOCKS) (:objects {' '.join(objects)})\n"
                    f"(:init (clear {objects[0]}) (ontable {objects[4]}) (on {objects[0]} {objects[1]}) "
                    f"(on {objects[1]} {objects[2]}) (on {objects[2]} {objects[3]}) (on {objects[3]} {objects[4]}) "
                    "(handempty))\n(:goal (and (on e a))))\n".replace("(on e a)", f"(on {objects[4]} {objects[0]})"))
    return path


def test_a_description_refuses_a_batch_of_another_table(tmp_path):
    tables = [rl.TaskTable([mymyr.Task.from_pddl(BLOCKS / "domain.pddl",
                                                 renamed_blocks_problem(tmp_path / f"{k}.pddl", objects)).frozen()])
              for k, objects in enumerate((("a", "b", "c", "d", "e"), ("v", "w", "x", "y", "z")))]
    spec = unary_definition()
    encoders = [FlatRelationEncoder(t, spec=spec) for t in tables]
    batch = encoders[0].encode([tables[0][0].initial_state])
    assert encoders[1].schema_fingerprint == encoders[0].schema_fingerprint
    assert "a" in encoders[0].entity_names(batch, 0)
    for read in (encoders[1].describe, encoders[1].entity_names):
        with pytest.raises(ValueError, match="table"):
            read(batch, 0)


def test_a_nullary_relation_view_decodes_one_row_per_tuple(table):
    spec = EncodingSpec()
    hand = spec.state.facts("handempty", arity=0)
    spec.relation("hand_empty", each=hand, slots=hand.objects)
    holding = spec.state.facts("holding", arity=1)
    spec.relation("holding_now", each=holding, slots=holding.objects)
    encoder = FlatRelationEncoder(table, spec=spec)
    task = table[0]
    states = [task.initial_state]
    for _, successor in task.initial_state.successors():
        states.append(successor)  # holding a block: the hand is not empty
        break
    for layout in ("graph", "relation"):
        batch = FlatRelationEncoder(table, spec=spec, layout=layout).encode(states, task_ids=np.zeros(2, np.int32))
        view = batch.relation("hand_empty")
        assert view.counts().tolist() == [1, 0]
        assert [a.shape for a in view.decode()] == [(1, 0), (0, 0)]
    assert encoder.num_relations == 2


def custom_capacity_batch(table):
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    rows, states, ids, inputs = rows_of(table, 3)
    caps = {"graphs": len(rows), "entities": 200, "args": 2000, "collections": {"step": 32}}
    return encoder, encoder.encode(states, task_ids=ids, inputs=inputs, capacities=caps)


def test_reconstruction_checks_the_collection_counts_of_the_sizes(table):
    encoder, batch = custom_capacity_batch(table)
    assert batch.sizes["collections"]["step"] > 0
    again = FlatBatch.from_arrays(encoder.schema, batch.as_dict(), sizes=batch.sizes)
    assert again.sizes == batch.sizes
    changed = dict(batch.sizes, collections={"step": batch.sizes["collections"]["step"] - 1})
    with pytest.raises(ValueError, match="sizes"):
        FlatBatch.from_arrays(encoder.schema, batch.as_dict(), sizes=changed)
    without = {k: v for k, v in batch.sizes.items() if k != "collections"}
    with pytest.raises(ValueError, match="collections"):
        FlatBatch.from_arrays(encoder.schema, batch.as_dict(), sizes=without)


def test_reconstruction_of_an_overflowed_batch_checks_its_two_accounts_of_the_sizes(table):
    encoder, batch = custom_capacity_batch(table)
    arrays = {k: (np.zeros_like(v) if np.ndim(v) else v) for k, v in batch.as_dict().items()}
    true = batch.sizes
    overflowed = dict(true, overflow=True, capacity_overflow=True)
    words = np.array([true["entities"], true["tuples"], true["args"], true["targets"], 0, 1,
                      true["collections"]["step"]], np.uint64)
    again = FlatBatch.from_arrays(encoder.schema, dict(arrays, sizes=words), sizes=overflowed)
    assert again.sizes == overflowed
    assert np.asarray(again.as_dict()["sizes"]).tolist() == words.tolist()
    for word, value in ((5, 0), (5, 2), (0, true["entities"] + 1), (6, 0)):
        contradicting = words.copy()
        contradicting[word] = value
        with pytest.raises(ValueError, match="sizes"):
            FlatBatch.from_arrays(encoder.schema, dict(arrays, sizes=contradicting), sizes=overflowed)
    # the status names its causes, and the dictionary's flag says whether there is one
    invalid = dict(true, overflow=True, invalid_input=True)
    words[5] = 4
    assert FlatBatch.from_arrays(encoder.schema, dict(arrays, sizes=words), sizes=invalid).sizes == invalid
    with pytest.raises(ValueError, match="overflow"):
        FlatBatch.from_arrays(encoder.schema, dict(arrays, sizes=words), sizes=dict(invalid, overflow=False))


@pytest.mark.parametrize("offsets,pairs", [((0, 0), 3), ((1, 1), 2), ((0, 2), 1)])
def test_the_pairs_of_a_sequence_may_relate_a_position_to_itself(table, offsets, pairs):
    spec = EncodingSpec()
    trace = spec.input.sequence("trace", keep_last=3)
    step = spec.entities("step", each=trace, ref=trace.source_index)
    pair = trace.pairs(*offsets)
    spec.relation("pair", each=pair, slots=(step[pair.left], step[pair.right]))
    again = EncodingSpec.from_dict(spec.to_dict())
    for definition_ in (spec, again):
        encoder = FlatRelationEncoder(table, spec=definition_)
        batch = encoder.encode([table[0].initial_state], task_ids=np.zeros(1, np.int32),
                               inputs={"trace": (np.array([5], np.int32),)})
        (tuples,) = batch.relation("pair").decode()
        assert len(tuples) == pairs
        assert (tuples[:, 1] - tuples[:, 0]).tolist() == [offsets[1] - offsets[0]] * pairs
