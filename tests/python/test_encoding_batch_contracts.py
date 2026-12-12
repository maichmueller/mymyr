"""What consumers of a relation definition's batches rely on beyond its logical schema: a batch encoded into again has
the physical storage of its new encoder."""

import random

import numpy as np
import pytest

import mymyr
from mymyr.encoding import FlatRelationEncoder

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
