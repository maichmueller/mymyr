"""Item relations on the device: an event log declared with the recipe of the history relations (signed masks and
tagged bindings per item, a per-tuple target of each event tuple) and a preset's history run as declarations encode in
CUDA memory as the CPU does, byte for byte: exact, with capacities and replayed from a captured CUDA graph after the
events change in place.

The tests run only when a GPU is made visible explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_events_device.py
"""

import numpy as np
import pytest

from mymyr.encoding import EncodingSpec, FlatRelationEncoder

from test_encoding_cuda import gpu, same_batch, to_device, torch
from test_encoding_events import OPTIONS, declare, events_of, walked

PHYSICAL = [("graph", "int32"), ("graph", "int64"), ("relation", "int32"), ("relation", "int64")]


def on_device(value, dev):
    """Inputs and history arrays as CUDA tensors (u64 words as int64), through dicts and tuples."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {key: on_device(item, dev) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(on_device(item, dev) for item in value)
    return to_device(np.asarray(value), dev)


class Call:
    """One call of the events and the history on the host and their arrays on the device."""

    def __init__(self, rows, history, dev):
        self.rows, self.history = rows, history
        self.events = events_of(history)
        self.device_history = on_device(history, dev)
        self.device_events = on_device(self.events, dev)
        self.words = to_device(np.asarray(rows), dev)

    def host(self, encoder, **kwargs):
        return encoder.encode(self.rows, history=self.history, inputs={"events": self.events}, **kwargs)

    def device(self, encoder, **kwargs):
        return encoder.encode(self.words, history=self.device_history,
                              inputs={"events": self.device_events}, **kwargs)


def capacities_of(batch, factor=2):
    return {"graphs": batch.num_graphs * factor, "entities": int(batch.entity_offsets[-1]) * factor,
            "args": int(batch.relation_arg_offsets[-1]) * factor,
            "targets": int(batch.as_dict()["target_offsets"][-1]) * factor,
            "history": int(batch.as_dict()["history_offsets"][-1]) * factor,
            "collections": {"moment": len(batch.collection("moment").entity) * factor}}


@pytest.mark.parametrize("layout,index", PHYSICAL)
def test_device_event_batches_equal_the_cpu_executor_exact_and_with_capacities(layout, index):
    dev = gpu()
    source, rows, history = walked(5, (4, 0, 2, 6))
    for keep_last in (2, history[0].shape[1]):
        spec = EncodingSpec.from_legacy(**OPTIONS)
        declare(spec, keep_last=keep_last)
        encoder = FlatRelationEncoder(source, spec=spec, layout=layout, index_dtype=index)
        call = Call(rows, history, dev)
        host = call.host(encoder)
        same_batch(host, call.device(encoder))
        caps = capacities_of(host)
        bounded = call.device(encoder, capacities=caps)
        same_batch(call.host(encoder, capacities=caps), bounded)
        assert not bounded.sizes["overflow"]


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_a_captured_encode_replays_the_events_changed_in_place(layout):
    dev = gpu()
    source, rows, history = walked(7, (5, 3, 6))
    spec = EncodingSpec.from_legacy(**OPTIONS)
    declare(spec, keep_last=4)
    encoder = FlatRelationEncoder(source, spec=spec, layout=layout)
    call = Call(rows, history, dev)
    caps = {"graphs": 3, "entities": 400, "args": 4000, "targets": 400, "history": 64, "collections": {"moment": 32}}
    stream = torch.cuda.Stream(dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        call.device(encoder, capacities=caps)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        batch = call.device(encoder, capacities=caps)
    graph.replay()
    torch.cuda.synchronize()
    same_batch(call.host(encoder, capacities=caps), batch)
    # the events change in place: row 0's newest item observes and does nothing, row 1 drops its newest item, and
    # row 2 takes no action at its oldest retained item
    events = call.events
    newest = int(events["count"][0]) - 1
    events["seen"]["pos"][0, newest] = 0
    events["seen"]["neg"][0, newest] = 0
    events["did"]["schema"][0, newest] = -1
    events["count"][1] -= 1
    events["did"]["schema"][2, int(events["count"][2]) - 4] = -1
    changed = on_device(events, dev)
    for old, new in ((call.device_events["count"], changed["count"]),
                     (call.device_events["seen"]["pos"], changed["seen"]["pos"]),
                     (call.device_events["seen"]["neg"], changed["seen"]["neg"]),
                     (call.device_events["did"]["schema"], changed["did"]["schema"])):
        old.copy_(new)
    graph.replay()
    torch.cuda.synchronize()
    same_batch(call.host(encoder, capacities=caps), batch)
    del graph
