"""What consumers of a relation definition's batches rely on beyond its logical schema: a batch encoded into again has
the physical storage of its new encoder and an independent event log with the history's target names reconstructs and
collates."""

import random

import numpy as np
import pytest

import mymyr
from mymyr.encoding import EncodingSpec, EventNames, FlatBatch, FlatRelationEncoder, collate, event_relations

from test_encoding_events import events_of, walked
from test_encoding_relations import call_inputs, definition, random_rows, table  # noqa: F401

if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)


def rows_of(table, seed, graphs=4, H=4, K=2):
    spec, h = definition()
    rows = random_rows(table, random.Random(seed), graphs, H, K, False)
    states = [r["state"] for r in rows]
    ids = np.array([r["instance"] for r in rows], np.int32)
    inputs = call_inputs(h, rows, H, K, True, table.words)
    return rows, states, ids, {(k if isinstance(k, str) else k.key): v for k, v in inputs.items()}


@pytest.mark.parametrize("physical", [{"index_dtype": "int64"}, {"layout": "relation"},
                                      {"emit_counts": False}, {"entity_arrays": "auto"}])
def test_a_batch_is_encoded_into_only_by_an_encoder_of_its_physical_options(table, physical):
    spec, _ = definition()
    first = FlatRelationEncoder(table, spec=spec)
    second = FlatRelationEncoder(table, spec=spec, **physical)
    assert first.schema_fingerprint == second.schema_fingerprint
    rows, states, ids, inputs = rows_of(table, 1)
    caps = {"graphs": len(rows), "entities": 200, "args": 2000, "collections": {"step": 32}}
    batch = first.encode(states, task_ids=ids, inputs=inputs, capacities=caps)
    with pytest.raises(ValueError, match="into"):
        second.encode(states, task_ids=ids, inputs=inputs, capacities=caps, into=batch)
    # the batch's own encoder still writes it
    assert first.encode(states, task_ids=ids, inputs=inputs, capacities=caps, into=batch) is batch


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
