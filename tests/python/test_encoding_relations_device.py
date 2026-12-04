"""Relation definitions on the device: FlatRelationEncoder.encode of rows and inputs in CUDA memory equals the CPU
executor byte for byte (exact, with capacities, and replayed from a captured CUDA graph after its inputs change in
place), and the batch's relation and collection views read its device arrays.

The tests run only when a GPU is made visible explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_relations_device.py
"""

import random

import numpy as np
import pytest

import mymyr
from mymyr import rl
from mymyr.encoding import EncodingSpec, FlatRelationEncoder, SequenceRing

from conftest import walk
from test_encoding_cuda import gpu, same_batch, to_device, torch
from test_encoding_relations import (  # noqa: F401 (table is a fixture)
    CUSTOM, KEEP, PHILOSOPHERS, call_inputs, decoded, definition, oracle, random_rows, table,
)

PHYSICAL = [("graph", "int32"), ("graph", "int64"), ("relation", "int32"), ("relation", "int64")]


def state_words(rows, width):
    """The state words of `rows` as uint64 [G, width]."""
    out = np.zeros((len(rows), width), np.uint64)
    for g, row in enumerate(rows):
        words = np.asarray(row["state"].words)
        out[g, :len(words)] = words
    return out


def int32(array, dev):
    return torch.from_numpy(np.ascontiguousarray(np.asarray(array).astype(np.int32))).to(dev)


def device_inputs(inputs, dev):
    """The inputs of call_inputs in CUDA memory: state words as int64, the rest int32, the ring a SequenceRing of
    device arrays."""
    out = {}
    for key, value in inputs.items():
        if value is None:
            out[key] = None
        elif isinstance(value, SequenceRing):
            out[key] = SequenceRing(int32(value.count, dev), int32(value.head, dev),
                                    **{field: int32(a, dev) for field, a in value.fields.items()})
        elif isinstance(value, dict):
            out[key] = {field: int32(a, dev) for field, a in value.items()}
        elif isinstance(value, tuple):
            out[key] = tuple(int32(a, dev) for a in value)
        else:
            out[key] = to_device(value, dev)
    return out


def exact_capacities(batch, factor=1):
    """The capacities of a batch of the definition, times `factor`."""
    return {"graphs": batch.num_graphs * factor, "entities": int(batch.entity_offsets[-1]) * factor,
            "args": int(batch.relation_arg_offsets[-1]) * factor,
            "collections": {"step": len(batch.collection("step").entity) * factor}}


class Call:
    """One call of the definition on the host and its arrays on the device."""

    def __init__(self, table, h, rows, H, K, ring, dev):
        self.words = state_words(rows, table.words)
        self.ids = np.array([r["instance"] for r in rows], np.int32)
        self.inputs = call_inputs(h, rows, H, K, ring, table.words)
        self.device_words, self.device_ids = to_device(self.words, dev), to_device(self.ids, dev)
        self.device_inputs = device_inputs(self.inputs, dev)

    def host(self, encoder, **kwargs):
        return encoder.encode(self.words, task_ids=self.ids, inputs=self.inputs, **kwargs)

    def device(self, encoder, **kwargs):
        return encoder.encode(self.device_words, task_ids=self.device_ids, inputs=self.device_inputs, **kwargs)


@pytest.mark.parametrize("layout,index", PHYSICAL)
def test_device_batches_equal_the_cpu_executor_exact_and_with_capacities(table, layout, index):
    dev = gpu()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec, layout=layout, index_dtype=index)
    rng = random.Random(f"{layout}-{index}")
    for H, K in ((0, 0), (1, 1), (2, 3), (5, 2)):
        for ring in (False, True):
            rows = random_rows(table, rng, 9, H, K, picks=rng.random() < 0.5)
            call = Call(table, h, rows, H, K, ring, dev)
            host = call.host(encoder)
            device = call.device(encoder)
            same_batch(host, device)
            assert device.as_dict()["version"] == 2 and decoded(device) == oracle(rows), (H, K, ring)
            caps = exact_capacities(host, 2)
            bounded = call.device(encoder, capacities=caps)
            same_batch(call.host(encoder, capacities=caps), bounded)
            assert not bounded.sizes["overflow"]
            assert bounded.sizes["collections"] == {"step": caps["collections"]["step"] // 2}


def test_the_views_of_a_device_batch_are_its_device_arrays(table):
    dev = gpu()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec, layout="relation")
    rows = random_rows(table, random.Random(7), 6, 4, 2, picks=True)
    batch = Call(table, h, rows, 4, 2, True, dev).device(encoder)
    arrays = batch.as_dict()
    for name in CUSTOM:
        view = batch.relation(h[name])
        assert view.relation_args is arrays["relation_args"] and view.relation_args.is_cuda, name
    step = batch.collection(h["step"])
    assert step.entity is arrays["step_entity"] and step.fields["dt"].is_cuda and step.offsets.is_cuda
    assert decoded(batch) == oracle(rows)
    with pytest.raises(ValueError, match="no collection 'trace'"):
        batch.collection("trace")


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_a_captured_encode_replays_the_inputs_changed_in_place(table, layout):
    """Capture once, change masks, counts, object ids, window lengths and ring heads in place, replay."""
    dev = gpu()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec, layout=layout)
    rng = random.Random(3)
    rows = random_rows(table, rng, 5, 4, 2, picks=True)
    call = Call(table, h, rows, 4, 2, True, dev)
    caps = {"graphs": 5, "entities": 5 * 12, "args": 5 * 200, "collections": {"step": 5 * KEEP}}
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
    changed = random_rows(table, rng, 5, 4, 2, picks=True)
    for row, new in zip(rows, changed):
        n = row["objects"]
        new.update(instance=row["instance"], objects=n, state=row["state"],
                   previous=rng.choice([None, row["state"], row["previous"]]))
        new["cand_objects"] = [[rng.randrange(n), rng.randrange(n)] if k < new["cand_count"] else [-5, 1 << 20]
                               for k in range(2)]
        new["pick_objects"] = [[rng.randrange(n)], [rng.randrange(n)]]
    again = Call(table, h, changed, 4, 2, True, dev)
    for key, value in again.device_inputs.items():  # into the captured arrays
        old = call.device_inputs[key]
        if isinstance(value, SequenceRing):
            pairs = [(old.count, value.count), (old.head, value.head),
                     *((old.fields[f], value.fields[f]) for f in value.fields)]
        elif isinstance(value, dict):
            pairs = [(old[f], value[f]) for f in value]
        elif isinstance(value, tuple):
            pairs = list(zip(old, value))
        else:
            pairs = [(old, value)]
        for a, b in pairs:
            a.copy_(b)
    graph.replay()
    torch.cuda.synchronize()
    same_batch(again.host(encoder, capacities=caps), batch)
    assert decoded(batch) == oracle(changed)
    del graph


def test_one_less_unit_of_each_capacity_overflows_with_the_true_sizes(table):
    dev = gpu()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    rows = random_rows(table, random.Random(5), 6, 5, 3, picks=True)
    call = Call(table, h, rows, 5, 3, False, dev)
    exact = exact_capacities(call.host(encoder))
    words = call.device(encoder, capacities=exact).as_dict("numpy")["sizes"]
    assert words.dtype == np.uint64 and words[5] == 0
    for less in ({"entities": exact["entities"] - 1}, {"args": exact["args"] - 1},
                 {"collections": {"step": exact["collections"]["step"] - 1}}):
        caps = {**exact, **less}
        batch = call.device(encoder, capacities=caps)
        assert batch.sizes["capacity_overflow"] and not batch.sizes["invalid_input"], less
        same_batch(call.host(encoder, capacities=caps), batch)
        assert batch.as_dict("numpy")["sizes"].tolist() == [*words[:5].tolist(), 1, *words[6:].tolist()], less


def test_malformed_inputs_set_the_invalid_input_status(table):
    """Counts outside [0, K] or [0, H], ring heads outside [0, H) and objects outside their instance: an exact call
    raises, a call with capacities writes the invalid-input bit and an all-zero batch."""
    dev = gpu()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    rows = random_rows(table, random.Random(2), 3, 4, 2, picks=False)
    good = Call(table, h, rows, 4, 2, True, dev)
    caps = exact_capacities(good.host(encoder), 2)
    n0 = rows[0]["objects"]

    def set_object(i):
        i["candidates"][0][0] = 1
        i["candidates"][1][0, 0, 0] = n0

    for edit in (lambda i: i[h["trace"]].count.__setitem__(1, 5), lambda i: i[h["trace"]].count.__setitem__(0, -1),
                 lambda i: i[h["trace"]].head.__setitem__(2, 4), lambda i: i["candidates"][0].__setitem__(0, 3),
                 set_object):
        call = Call(table, h, rows, 4, 2, True, dev)
        edit(call.device_inputs)
        with pytest.raises(ValueError, match="^mymyr: encoding: a row is invalid"):
            call.device(encoder)
        batch = call.device(encoder, capacities=caps)
        assert batch.sizes["invalid_input"] and batch.sizes["overflow"]
        assert not any(t.any() for k, t in batch.as_dict().items() if k != "sizes" and getattr(t, "ndim", 0) > 0)


def test_inputs_are_device_arrays_of_the_rows_device(table):
    dev = gpu()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    rows = random_rows(table, random.Random(4), 3, 2, 1, picks=False)
    call = Call(table, h, rows, 2, 1, False, dev)
    with pytest.raises(ValueError, match="'candidates.count' is on cpu: the rows of one call are all CUDA arrays"):
        encoder.encode(call.device_words, task_ids=call.device_ids, inputs={**call.device_inputs,
                                                                             "candidates": call.inputs["candidates"]})
    wide = {**call.device_inputs, "candidates": tuple(t.to(torch.int64) for t in call.device_inputs["candidates"])}
    with pytest.raises(ValueError, match="'candidates.count' must be int32"):
        encoder.encode(call.device_words, task_ids=call.device_ids, inputs=wide)
    with pytest.raises(ValueError, match="a stream encodes the rows it is given alone"):
        encoder.device_stream(4)


def test_derived_facts_are_equal_supplied_or_evaluated_on_the_device():
    dev = gpu()
    tasks = [mymyr.Task.from_pddl(PHILOSOPHERS / "domain.pddl", PHILOSOPHERS / p).frozen()
             for p in ("p03-phil4.pddl", "p03-phil4-one-blocked.pddl")]
    table = rl.TaskTable(tasks)
    spec = EncodingSpec()
    blocked = spec.state.facts("blocked", arity=1, kind="derived")
    enabled = spec.state.facts("enabled", arity=2)
    spec.relation("x_blocked", each=blocked, slots=blocked.objects)
    spec.relation("x_enabled", each=enabled, slots=enabled.objects)
    encoder = FlatRelationEncoder(table, spec=spec)
    words, ids = [], []
    for index, task in enumerate(tasks):
        raw = np.asarray(task.encode(walk(task, steps=20, walks=2, seed=index)))
        padded = np.zeros((len(raw), table.words), np.uint64)
        padded[:, :raw.shape[1]] = raw
        words.append(padded)
        ids += [index] * len(raw)
    rows, ids = np.ascontiguousarray(np.concatenate(words)), np.asarray(ids, np.int32)
    x = rl.expand(table, rows, ids, derived=True)
    succ, derived = np.ascontiguousarray(np.asarray(x.succ)), np.ascontiguousarray(np.asarray(x.derived))
    succ_ids = np.ascontiguousarray(np.repeat(ids, np.diff(np.asarray(x.offsets))))
    host = encoder.encode(succ, task_ids=succ_ids)
    assert any(len(t) for t in host.relation("x_blocked").decode())
    d_succ, d_ids = to_device(succ, dev), to_device(succ_ids, dev)
    same_batch(host, encoder.encode(d_succ, task_ids=d_ids))
    same_batch(host, encoder.encode(d_succ, task_ids=d_ids, derived=to_device(derived, dev)))
    cleared = np.zeros_like(derived)
    same_batch(encoder.encode(succ, task_ids=succ_ids, derived=cleared),
               encoder.encode(d_succ, task_ids=d_ids, derived=to_device(cleared, dev)))
