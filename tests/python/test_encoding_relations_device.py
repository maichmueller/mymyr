"""Relation definitions on the device: FlatRelationEncoder.encode of rows and inputs in CUDA memory equals the CPU
executor byte for byte (exact, with capacities, and replayed from a captured CUDA graph after its inputs change in
place), collating device batches concatenates their collections, a device stream keeps the inputs of its rows, and
the batch's relation and collection views read its device arrays.

The tests run only when a GPU is made visible explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_relations_device.py
"""

import random

import numpy as np
import pytest

import mymyr
from mymyr import rl
from mymyr.encoding import DeviceCollator, EncodingSpec, EventNames, FlatRelationEncoder, SequenceRing, collate

from conftest import cuda_graph, no_host_waits, walk
from test_encoding_cuda import gpu, same_batch, to_device, torch
from test_encoding_relations import (  # noqa: F401 (table is a fixture)
    CUSTOM, KEEP, PHILOSOPHERS, call_inputs, check_prefixed, decoded, definition, oracle, prefixed, random_rows,
    snapshot_definition, table,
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
    with cuda_graph(graph, stream=stream), no_host_waits():
        batch = call.device(encoder, capacities=caps)
    with no_host_waits():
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
    with no_host_waits():
        graph.replay()
    torch.cuda.synchronize()
    same_batch(again.host(encoder, capacities=caps), batch)
    assert decoded(batch) == oracle(changed)
    del graph


@pytest.mark.parametrize("layout,index", PHYSICAL)
def test_device_collation_of_slices_equals_one_encode_exact_with_capacities_and_captured(table, layout, index):
    """Collating the device batches of slices of the rows gives the device batch of all rows, the collections and
    their fields included: exact, with capacities (the size words hold each collection's entities, one less unit of a
    collection overflows) and replayed from a captured CUDA graph."""
    dev = gpu()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec, layout=layout, index_dtype=index)
    rows = random_rows(table, random.Random(f"collate-{layout}-{index}"), 9, 4, 2, picks=True)
    whole = Call(table, h, rows, 4, 2, True, dev)
    host = whole.host(encoder)
    parts = [Call(table, h, rows[a:b], 4, 2, True, dev).device(encoder) for a, b in ((0, 2), (2, 3), (3, 9))]
    same_batch(host, collate(parts))
    plan = DeviceCollator(parts)
    caps = exact_capacities(host, 2)
    bounded = plan.encode(capacities=caps)
    same_batch(whole.host(encoder, capacities=caps), bounded)
    assert bounded.sizes["collections"] == {"step": caps["collections"]["step"] // 2}
    exact = exact_capacities(host)
    short = plan.encode(capacities={**exact, "collections": {h["step"]: exact["collections"]["step"] - 1}})
    assert short.sizes["capacity_overflow"] and not short.sizes["invalid_input"]
    assert not torch.count_nonzero(short.collection("step").offsets).item()
    stream = torch.cuda.Stream(dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        captured_plan = DeviceCollator(parts)
        captured_plan.encode(capacities=caps)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream), no_host_waits():
            captured = captured_plan.encode(capacities=caps)
        for _ in range(2):
            with no_host_waits():
                graph.replay()
        stream.synchronize()
    same_batch(whole.host(encoder, capacities=caps), captured)
    assert decoded(captured) == oracle(rows)
    del graph


def with_empty_picks(rows):
    """`rows` with the picks of rows that give none as zero picks: the rows an encode gives without them."""
    return [dict(r, pick_count=0, pick_objects=[[0], [0]]) if r["pick_count"] is None else r for r in rows]


def copy_inputs(old, new):
    """The device inputs `new` into the arrays of `old`, in place."""
    for key, value in new.items():
        if value is None:
            continue
        before = old[key]
        if isinstance(value, SequenceRing):
            pairs = [(before.count, value.count), (before.head, value.head),
                     *((before.fields[f], value.fields[f]) for f in value.fields)]
        elif isinstance(value, dict):
            pairs = [(before[f], value[f]) for f in value]
        elif isinstance(value, tuple):
            pairs = list(zip(before, value))
        else:
            pairs = [(before, value)]
        for a, b in pairs:
            a.copy_(b)


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_a_device_stream_flushes_the_batch_of_its_rows_with_their_inputs(table, layout):
    """Rows appended with their inputs (a ring trace, the plain form, picks left out by some appends) wrap around the
    device ring: each flush equals the batch of the live rows with their inputs, eagerly and replayed from a captured
    CUDA graph after the inputs change in place; an append that does not fit is reported until the ring is cleared."""
    dev = gpu()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec, layout=layout)
    rng = random.Random(f"stream-{layout}")
    H, K = 4, 2
    shapes = {h["candidates"]: K, "picks": 2, h["trace"]: H}
    caps = {"graphs": 6, "entities": 6 * 12, "args": 6 * 200, "collections": {"step": 6 * KEEP}}

    def expected(rows):
        return Call(table, h, with_empty_picks(rows), H, K, False, dev).host(encoder)

    def append(ring, call):
        ring.append(call.device_words, call.device_ids, inputs=call.device_inputs)

    ring = encoder.device_stream(6, device=dev, input_shapes=shapes)
    for _ in range(3):  # the rows of the later flushes wrap around the ring
        a = random_rows(table, rng, 2, H, K, picks=True)
        b = random_rows(table, rng, 2, H, K, picks=False)
        append(ring, Call(table, h, a, H, K, True, dev))
        append(ring, Call(table, h, b, H, K, False, dev))
        flushed = ring.flush(capacities=caps)
        same_batch(expected(a + b), flushed)
        assert decoded(flushed) == oracle(with_empty_picks(a + b))
    rows = random_rows(table, rng, 5, H, K, picks=True)
    append(ring, Call(table, h, rows[:2], H, K, True, dev))
    append(ring, Call(table, h, rows, H, K, True, dev))
    assert int(ring.device_overflow.item()) == 1 and ring.flush(capacities=caps).sizes["capacity_overflow"]
    ring.clear()
    append(ring, Call(table, h, rows, H, K, True, dev))
    same_batch(expected(rows), ring.flush(capacities=caps))
    call = Call(table, h, rows, H, K, True, dev)
    with pytest.raises(ValueError, match="the input 'candidates' is required"):
        ring.append(call.device_words, call.device_ids, inputs={h["previous"]: call.device_inputs[h["previous"]]})
    with pytest.raises(ValueError, match=r"has 4 items, the device ring holds 3 \(input_shapes\)"):
        encoder.device_stream(6, device=dev, input_shapes={**shapes, h["trace"]: 3}).append(
            call.device_words, call.device_ids, inputs=call.device_inputs)

    stream = torch.cuda.Stream(dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        captured = encoder.device_stream(6, device=dev, input_shapes=shapes)
        append(captured, call)
        captured.flush(capacities=caps)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream), no_host_waits():
            append(captured, call)
            batch = captured.flush(capacities=caps)
        with no_host_waits():
            graph.replay()
        stream.synchronize()
    same_batch(expected(rows), batch)
    changed = random_rows(table, rng, 5, H, K, picks=True)
    for row, new in zip(rows, changed):
        n = row["objects"]
        new.update(instance=row["instance"], objects=n, state=row["state"],
                   previous=rng.choice([None, row["state"], row["previous"]]))
        new["cand_objects"] = [[rng.randrange(n), rng.randrange(n)] for _ in range(K)]
        new["pick_objects"] = [[rng.randrange(n)], [rng.randrange(n)]]
    copy_inputs(call.device_inputs, Call(table, h, changed, H, K, True, dev).device_inputs)
    with torch.cuda.stream(stream):
        with no_host_waits():
            graph.replay()
        stream.synchronize()
    same_batch(expected(changed), batch)
    assert decoded(batch) == oracle(changed)
    del graph


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_a_device_stream_appends_no_rows_without_inputs(table, layout):
    """No row reads an input: an append without rows may leave out some or all of them, and leaves the ring as it is."""
    dev = gpu()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec, layout=layout)
    H, K = 4, 2
    caps = {"graphs": 6, "entities": 6 * 12, "args": 6 * 200, "collections": {"step": 6 * KEEP}}
    ring = encoder.device_stream(6, device=dev, input_shapes={h["candidates"]: K, "picks": K, h["trace"]: H})
    rows = random_rows(table, random.Random(f"no-rows-{layout}"), 5, H, K, picks=True)
    call = Call(table, h, rows, H, K, False, dev)
    none, no_ids = call.device_words[:0], call.device_ids[:0]
    empty = device_inputs(call_inputs(h, [], H, K, False, table.words), dev)
    for some in (None, {}, empty, *({key: value} for key, value in empty.items())):
        ring.append(none, no_ids, inputs=some)
    assert ring.flush(capacities=caps).num_graphs == 0
    ring.append(call.device_words, call.device_ids, inputs=call.device_inputs)
    ring.append(none, no_ids)
    same_batch(call.host(encoder), ring.flush(capacities=caps))
    with pytest.raises(ValueError, match="candidates"):
        ring.append(call.device_words, call.device_ids)


def masks_definition(keep_last=2):
    """A sequence of signed atom masks per item, whose positive literals are tuples of their item's entity; a
    keep_last of None retains every item (the record's form of such a sequence)."""
    spec = EncodingSpec()
    events = spec.input.sequence("events", keep_last=2 if keep_last is None else keep_last)
    seen = events.signed_atom_masks("seen")
    moment = spec.entities("moment", each=events, ref=events.source_index)
    predicates = spec.each_domain_predicate()
    facts = seen.facts(predicates, +1)
    spec.relation(EventNames.history().literal(predicates, +1), each=facts,
                  slots=spec.slots(moment[facts.item], spec.predicate_slots(facts)))
    if keep_last is None:
        record = spec.to_dict()
        record["inputs"][0]["keep_last"] = None
        return EncodingSpec.from_dict(record)
    return spec


def same_arrays(a, b):
    """Two device batches export the same arrays and scalars (exact ones, or the live rows of a flush)."""
    x, y = a.as_dict("numpy"), b.as_dict("numpy")
    assert x.keys() == y.keys()
    for key in x:
        assert np.asarray(x[key]).dtype == np.asarray(y[key]).dtype and np.array_equal(x[key], y[key]), key


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_a_device_stream_checks_an_append_against_its_own_arrays(table, layout):
    """Appends narrower than the ring: a count past the appended object rows (the rows a reused slot held are not
    read), state words or item masks narrower than a row's instance make the row invalid at the flush, with the sizes
    a direct encode of the appended arrays reports; narrow arrays that cover their rows' instances flush as their
    direct encode."""
    dev = gpu()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec, layout=layout)
    rng = random.Random(f"narrow-{layout}")
    H, K = 4, 3
    caps = {"graphs": 6, "entities": 6 * 12, "args": 6 * 200, "collections": {"step": 6 * KEEP}}
    ring = encoder.device_stream(6, device=dev, input_shapes={h["candidates"]: K, "picks": 2, h["trace"]: H})
    words = table.instance_words
    small = next(i for i in range(len(table)) if words[i] == 1)
    large = next(i for i in range(len(table)) if words[i] > 1)

    def rows_of(instances, k):
        """Random rows of the given instances with k candidate rows."""
        out = []
        while len(out) < len(instances):
            row = random_rows(table, rng, 1, H, k, picks=True)[0]
            if row["instance"] == instances[len(out)]:
                out.append(row)
        return out

    def check(call, invalid):
        """The flush of the call's rows appended alone against their direct encode."""
        ring.append(call.device_words, call.device_ids, inputs=call.device_inputs)
        flushed = ring.flush(capacities=caps)
        direct = call.device(encoder, capacities=caps)
        assert direct.sizes["invalid_input"] == flushed.sizes["invalid_input"] == invalid
        assert flushed.sizes == direct.sizes
        if not invalid:
            same_arrays(call.device(encoder), flushed)

    full = Call(table, h, rows_of([small] * 6, K), H, K, False, dev)
    full.device_inputs["candidates"][0].fill_(K)  # every slot holds K valid candidate rows
    full.device_inputs["candidates"][1].fill_(0)
    check(full, False)
    for _ in range(4):  # slots that held K rows
        one = Call(table, h, rows_of([small, small], 1), H, 1, False, dev)
        one.device_inputs["candidates"][0][1] = 2  # counts 2 of the 1 row given
        check(one, True)
        check(Call(table, h, rows_of([small, small], 1), H, 1, False, dev), False)
    # the previous state words one word wide: enough for the small instance, not for the large one
    for instances, invalid in (([small, small], False), ([small, large], True), ([large, small], True)):
        call = Call(table, h, rows_of(instances, 1), H, 1, False, dev)
        previous = call.device_inputs[h["previous"]]
        call.device_inputs[h["previous"]] = previous[:, :1].contiguous()
        check(call, invalid)

    # item masks one word wide, in rows with and without items, of a sequence that retains its newest two items and
    # of one that retains every item
    caps = {"graphs": 6, "entities": 6 * 40, "args": 6 * 200, "collections": {"moment": 12}}
    for keep_last in (2, None):
        events = FlatRelationEncoder(table, spec=masks_definition(keep_last), layout=layout)
        stream = events.device_stream(6, device=dev, input_shapes={"events": H})
        for instances, counts, invalid in (([small, large], [2, 2], True), ([small, large], [2, 0], False),
                                           ([large, small], [1, 0], True), ([small, small], [1, 2], False)):
            states = to_device(state_words([{"state": table[i].initial_state} for i in instances], table.words), dev)
            ids = to_device(np.asarray(instances, np.int32), dev)
            pos = np.zeros((2, H, 1), np.uint64)
            pos[:, :, 0] = 1  # the instance's first atom
            given = {"events": {"count": int32(counts, dev),
                                "seen": {"pos": to_device(pos, dev), "neg": to_device(np.zeros_like(pos), dev)}}}
            stream.append(states, ids, inputs=given)
            flushed = stream.flush(capacities=caps)
            direct = events.encode(states, ids, inputs=given, capacities=caps)
            where = (keep_last, instances, counts)
            assert direct.sizes["invalid_input"] == flushed.sizes["invalid_input"] == invalid, where
            assert flushed.sizes == direct.sizes
            if not invalid:
                assert flushed.sizes["tuples"]
                same_arrays(events.encode(states, ids, inputs=given), flushed)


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


@pytest.mark.parametrize("collections", [True, False], ids=["collections", "none"])
def test_the_numpy_export_of_a_device_batch_rebuilds_with_its_sizes(table, collections):
    """``FlatBatch.from_arrays`` rebuilds a device batch of capacities from its NumPy export and its sizes, which
    name each collection as a host batch's do (none: an empty dict)."""
    from mymyr.encoding import FlatBatch

    dev = gpu()
    spec, h = definition()
    rows = random_rows(table, random.Random(17), 6, 4, 2, picks=True)
    call = Call(table, h, rows, 4, 2, False, dev)
    caps = {"graphs": 6, "entities": 400, "args": 4000, "collections": {"step": 64}}
    if not collections:
        spec = snapshot_definition()
        call.inputs = {"previous": call.inputs[h["previous"]]}
        call.device_inputs = {"previous": call.device_inputs[h["previous"]]}
        del caps["collections"]
    encoder = FlatRelationEncoder(table, spec=spec)
    host, device = call.host(encoder, capacities=caps), call.device(encoder, capacities=caps)
    assert device.sizes == host.sizes and ("collections" in host.sizes)
    rebuilt = FlatBatch.from_arrays(encoder.schema, device.as_dict("numpy"), sizes=device.sizes)
    expected = host.as_dict()
    assert rebuilt.sizes == host.sizes and rebuilt.as_dict().keys() == expected.keys()
    for name, value in expected.items():
        assert np.array_equal(np.asarray(rebuilt.as_dict()[name]), np.asarray(value)), name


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
    with pytest.raises(ValueError, match=r"needs input_shapes\['candidates'\]: K, its rows"):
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


def other_definition(table):
    """Another definition with a collection `a` and a relation `r1`: (its collection, its relation)."""
    spec = EncodingSpec()
    s1 = spec.input.sequence("s1", keep_last=3)
    a = spec.entities("a", each=s1, ref=s1.source_index)
    r1 = spec.relation("r1", each=s1, slots=a[s1.item])
    FlatRelationEncoder(table, spec=spec)
    return a, r1


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_collections_whose_names_prefix_each_other_read_their_own_device_arrays(table, layout):
    """The collections `a` (field `b_x`) and `a_b` (field `y`) on the device: eagerly exact and within capacities,
    replayed from a captured CUDA graph, flushed from a device stream and collated, each equals the host and each
    collection reads its own arrays."""
    dev = gpu()
    spec, (s1, s2), rows, inputs, expected = prefixed(table)
    encoder = FlatRelationEncoder(table, spec=spec, layout=layout)
    words, ids = state_words(rows, table.words), np.array([r["instance"] for r in rows], np.int32)
    device_words, device_ids = to_device(words, dev), to_device(ids, dev)
    device_in = {k: tuple(int32(a, dev) for a in value) for k, value in inputs.items()}

    def host(**kwargs):
        return encoder.encode(words, task_ids=ids, inputs=inputs, **kwargs)

    def device(a=0, b=len(rows), **kwargs):
        return encoder.encode(device_words[a:b], task_ids=device_ids[a:b],
                              inputs={k: tuple(t[a:b] for t in value) for k, value in device_in.items()}, **kwargs)

    exact = device()
    same_batch(host(), exact)
    check_prefixed(exact, expected)
    caps = {"graphs": 6, "entities": 400, "args": 400, "collections": {"a": 9, spec.collection("a_b"): 8}}
    with pytest.raises(TypeError, match="a key of capacities\\['collections'\\] is a collection of the definition, "
                                        "not 's2'"):
        device(capacities={**caps, "collections": {"a": 9, s2: 8}})
    bounded = device(capacities=caps)
    same_batch(host(capacities=caps), bounded)
    assert bounded.sizes["collections"] == {"a": 6, "a_b": 6} and not bounded.sizes["overflow"]

    stream = torch.cuda.Stream(dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        device(capacities=caps)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream), no_host_waits():
            captured = device(capacities=caps)
        with no_host_waits():
            graph.replay()
        stream.synchronize()
    same_batch(host(capacities=caps), captured)
    del graph

    ring = encoder.device_stream(6, device=dev, input_shapes={s1: 3, s2: 3})
    ring.append(device_words, device_ids, inputs=device_in)
    same_batch(host(), ring.flush(capacities=caps))  # a flush cuts its batch to the rows

    joined = collate([device(0, 1), device(1, 3), device(3, 4)])
    same_batch(host(), joined)
    check_prefixed(joined, expected)


def test_a_device_batch_refuses_the_handles_of_another_definition(table):
    """A collection or relation handle of another definition is refused by a device batch's views and capacities, as
    by a host batch's; its own handles and names are taken."""
    dev = gpu()
    spec, (s1, s2), rows, inputs, expected = prefixed(table)
    encoder = FlatRelationEncoder(table, spec=spec)
    words, ids = state_words(rows, table.words), np.array([r["instance"] for r in rows], np.int32)
    device_in = {k: tuple(int32(a, dev) for a in value) for k, value in inputs.items()}
    host = encoder.encode(words, task_ids=ids, inputs=inputs)
    device = encoder.encode(to_device(words, dev), task_ids=to_device(ids, dev), inputs=device_in)
    collection, relation = other_definition(table)
    for batch in (host, device):
        with pytest.raises(ValueError, match="belongs to another definition"):
            batch.collection(collection)
        with pytest.raises(ValueError, match="belongs to another definition"):
            batch.relation(relation)
        assert batch.collection("a").name == "a" and batch.relation("r1").name == "r1"
    with pytest.raises(ValueError, match="belongs to another definition"):
        encoder.encode(to_device(words, dev), task_ids=to_device(ids, dev), inputs=device_in,
                       capacities={"graphs": 6, "entities": 400, "args": 400, "collections": {collection: 9, "a_b": 8}})


def test_a_collection_may_take_the_name_of_a_size_word(table):
    """A collection named `entities` (a size word of every batch) has its own entry in the device sizes."""
    dev = gpu()
    spec = EncodingSpec()
    s = spec.input.sequence("s", keep_last=3)
    c = spec.entities("entities", each=s, ref=s.source_index, fields={"x": s.field("x")})
    spec.relation("r", each=s, slots=c[s.item])
    encoder = FlatRelationEncoder(table, spec=spec)
    rows = random_rows(table, random.Random(5), 3, 0, 0, picks=False)
    words, ids = state_words(rows, table.words), np.array([r["instance"] for r in rows], np.int32)
    count, x = np.array([2, 0, 3], np.int32), np.array([[1, 2, 3], [0, 0, 0], [4, 5, 6]], np.int32)
    caps = {"graphs": 4, "entities": 400, "args": 400, "collections": {"entities": 7}}
    host = encoder.encode(words, task_ids=ids, inputs={s: (count, x)}, capacities=caps)
    device = encoder.encode(to_device(words, dev), task_ids=to_device(ids, dev),
                            inputs={s: (int32(count, dev), int32(x, dev))}, capacities=caps)
    same_batch(host, device)
    assert device.sizes["collections"] == {"entities": 5}
    assert device.sizes["entities"] == host.sizes["entities"] > 5
    assert [g["x"].tolist() for g in device.collection(c).decode()[:3]] == [[1, 2], [], [4, 5, 6]]
