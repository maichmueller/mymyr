"""The framework calls of relation definitions, byte for byte against the eager CPU executor (encode with capacities):
the call signature (version 2) and the host call, the torch operator mymyr::encode_flat_v2 (eager, torch.compile,
CUDA graph replay, streams) and the XLA FFI target mymyr_encode_flat_v2 (jit, lax.scan, vmap) on the CPU and, with a
visible GPU, on CUDA.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_calls.py
"""

import contextlib
import os
import random
import sys

import numpy as np
import pytest

import mymyr
from mymyr._core import _encoding
from mymyr.encoding import EncodingSpec, FlatRelationEncoder, SequenceRing, _call

from conftest import cuda_graph
from test_encoding_relations import (  # noqa: F401 (table is a fixture)
    KEEP, PREFIXED_ARRAYS, call_inputs, check_prefixed, definition, prefixed, random_rows, snapshot_definition,
    table,
)

if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)

CAPS = {"entities": 400, "args": 4000, "collections": {"step": 64}}


def gpu_visible():
    return os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")


def words_of(table, rows):
    states = np.zeros((len(rows), table.words), np.uint64)
    for g, row in enumerate(rows):
        words = np.asarray(row["state"].words)
        states[g, : len(words)] = words
    return states


def make_batch(table, seed, graphs=7, H=4, K=2, ring=True, picks=True):
    """A batch of the definition's rows: (h, rows, task ids, state words, inputs)."""
    _, h = definition()
    rows = random_rows(table, random.Random(seed), graphs, H, K, picks)
    ids = np.array([r["instance"] for r in rows], np.int32)
    inputs = call_inputs(h, rows, H, K, ring, table.words)
    # by name: the handles belong to this definition's spec, the encoders to their own
    return h, rows, ids, words_of(table, rows), {(k if isinstance(k, str) else k.key): v for k, v in inputs.items()}


def named(inputs):
    return {(k if isinstance(k, str) else k.key): v for k, v in inputs.items()}


def host(encoder, rows, ids, inputs, caps=CAPS, graphs=None):
    """The CPU executor's batch (its per-graph arrays cut to the rows, the others at their capacities)."""
    states = [r["state"] for r in rows]
    capacities = {"graphs": len(rows) if graphs is None else graphs, **caps}
    return encoder.encode(states, task_ids=ids, inputs=inputs, capacities=capacities).as_dict()


def as_bytes(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(value)).tobytes()


def assert_same(got, want, where=""):
    """Every array of ``want`` (a batch's as_dict) has the bytes of ``got``'s entry (sizes: u64 words or halves)."""
    for name, value in want.items():
        if np.ndim(value) == 0:
            continue
        assert name in got, (where, name)
        assert as_bytes(got[name]) == as_bytes(value), (where, name)


def int32_inputs(inputs):
    """The inputs with int32 objects (call_inputs gives the candidates as int64, which encode converts)."""
    out = dict(inputs)
    count, objects = out["candidates"]
    out["candidates"] = (count, np.asarray(objects, np.int32))
    return out


# ------------------------------------------------------------------------------------------------ the signature


def test_the_call_signature_orders_the_passed_operands_and_the_results(table):
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    logical = encoder.signature
    names = [op["name"] for op in logical["operands"]]
    present = [not op["optional"] for op in logical["operands"]]
    words = _encoding.call_signature(encoder, present)
    assert words["version"] == 2
    assert [op["name"] for op in words["operands"]] == [n for n, p in zip(names, present) if p]
    assert [op["logical"] for op in words["operands"]] == [k for k, p in enumerate(present) if p]
    assert [r["name"] for r in words["results"]] == [r["name"] for r in logical["results"]]
    assert words["results"][-1]["extents"] == (str(6 + 1),) and words["results"][-1]["dtype"] == "uint64"
    halves = _encoding.call_signature(encoder, [True] * len(names), "halves", "halves", True, True)
    by_name = {op["name"]: op for op in halves["operands"]}
    assert by_name["states"]["dtype"] == "uint32" and by_name["states"]["extents"] == ("G", "2*W")
    assert by_name["previous"]["dtype"] == "uint32" and by_name["trace.dt"]["dtype"] == "int32"
    assert halves["operands"][-1] == {"name": "live", "dtype": "uint32", "extents": ("2",), "optional": True,
                                      "logical": -1}
    assert [r["name"] for r in halves["results"][-2:]] == ["sizes", "scratch"]
    assert halves["results"][-2]["extents"] == ("7", "2") and halves["results"][-1]["dtype"] == "uint8"
    assert [bool(w) for w in halves["words"]] == [op["dtype"] == "uint32" and op["logical"] >= 0
                                                  for op in halves["operands"]]
    with pytest.raises(ValueError, match="states"):
        _encoding.call_signature(encoder, [False] * len(names))
    with pytest.raises(ValueError):
        _encoding.call_signature(encoder, present[:-1])
    with pytest.raises(ValueError):
        _encoding.call_signature(encoder, present, words="bytes")
    live = _encoding.call_signature(encoder, present, live=True)["operands"][-1]
    assert live == {"name": "live", "dtype": "int64", "extents": ("1",), "optional": True, "logical": -1}


def test_the_operands_of_a_template_refuse_an_unknown_input_as_those_of_the_encoder(table):
    """Placing a call's operands by the encoder's template alone (the path that traces) refuses an input the
    definition does not have, by name or by a handle of another definition, with the error of the encoder's path."""
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    _, rows, ids, states, inputs = make_batch(table, 3, graphs=2)
    template = _call.template(encoder)
    other = EncodingSpec().input.sequence("trace", keep_last=2)
    for key, message in (("nope", "the definition has no input 'nope'"), (other, "belongs to another definition")):
        errors = []
        for owner in (encoder, None):
            with pytest.raises(ValueError, match=message) as error:
                _call.operands(owner, states, ids, inputs={**inputs, key: inputs["trace"]}, of=template)
            errors.append(str(error.value))
        assert errors[0] == errors[1], key


@pytest.mark.parametrize("importer", ["host", "call", "device"])
def test_a_sequence_that_is_none_of_its_forms_is_refused_with_every_form(table, importer):
    """The host import, the device import and the call's placement name the same forms of a sequence input, the ring
    layout as a SequenceRing or a recorder's mymyr.rl.Trace among them."""
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    _, rows, ids, states, inputs = make_batch(table, 3, graphs=2)
    given = {**int32_inputs(inputs), "trace": 5}
    with pytest.raises((TypeError, ValueError), match="the input 'trace' is a sequence") as error:
        if importer == "host":
            encoder.encode(states, ids, inputs=given)
        elif importer == "call":
            _call.operands(encoder, states, ids, inputs=given)
        else:
            torch = pytest.importorskip("torch")
            if not gpu_visible() or not torch.cuda.is_available():
                pytest.skip("no visible CUDA device for torch")
            device = torch.device("cuda", 0)

            def on_device(a):
                if isinstance(a, (tuple, list)):
                    return type(a)(on_device(x) for x in a)
                if isinstance(a, dict):
                    return {k: on_device(v) for k, v in a.items()}
                if isinstance(a, SequenceRing):
                    return SequenceRing(on_device(a.count), on_device(a.head), **on_device(a.fields))
                if not isinstance(a, np.ndarray):
                    return a
                return torch.from_numpy(a.view(np.int64) if a.dtype == np.uint64 else a).to(device)

            encoder.encode(on_device(states), on_device(ids), inputs={k: on_device(v) for k, v in given.items()})
    assert "mymyr.encoding.SequenceRing or a mymyr.rl.Trace" in str(error.value)


@pytest.mark.parametrize("physical", [{}, {"layout": "relation", "index_dtype": "int64"}], ids=["graph", "relation"])
@pytest.mark.parametrize("seed", range(3))
def test_the_host_call_equals_the_cpu_executor(table, physical, seed):
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec, **physical)
    rng = random.Random(seed)
    for H, K in ((0, 0), (1, 1), (3, 2), (5, 3)):
        for ring in (False, True):
            h, rows, ids, states, inputs = make_batch(table, rng.randrange(1 << 20), 7, H, K, ring,
                                                      picks=rng.random() < 0.5)
            got = host_call(encoder, states, ids, int32_inputs(inputs))
            assert_same(got, host(encoder, rows, ids, inputs), (H, K, ring))


def host_call(encoder, states, ids, inputs, live=None, caps=CAPS, threads=2):
    slots = _call.operands(encoder, states, ids, inputs=inputs, live=live)
    present = tuple(s is not None for s in slots)
    variant = _call.template(encoder).variant(present)
    dtypes = {"uint64": np.uint64, "int64": np.int64, "int32": np.int32, "uint8": np.uint8}
    arrays = [np.ascontiguousarray(slots[k], dtypes[op["dtype"]])
              for op, k in zip(variant.signature["operands"], variant.slots, strict=True)]
    capacities = _call.capacities_of(encoder, caps)
    call = _encoding.HostCall(encoder, list(present[:-1]), "words", present[-1], [list(a.shape) for a in arrays],
                              list(capacities[:4]), list(capacities[4:]))
    results = [np.full(tuple(e), 0x5A, dtypes[r[1]]) for e, r in zip(call.results, variant.results, strict=True)]
    call.encode([a.ctypes.data for a in arrays], [r.ctypes.data for r in results], threads)
    return dict(zip(variant.names, results, strict=True))


def test_live_rows_encode_a_prefix_and_zero_the_rest(table):
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    h, rows, ids, states, inputs = make_batch(table, 5, graphs=6)
    inputs = int32_inputs(inputs)
    # the count clamped to [0, 6]: a negative count encodes no rows
    for live in (0, 1, 4, 6, 9, -1, -(2**63)):
        got = host_call(encoder, states, ids, inputs, live=np.array([live], np.int64))
        g = min(max(live, 0), 6)
        if g == 0:
            assert all(not np.asarray(a).any() for a in got.values())
            continue
        prefix = host(encoder, rows[:g], ids[:g], named(call_inputs(h, rows[:g], 4, 2, True, table.words)))
        R = encoder.num_relations
        per_graph = {"task_ids": g, "num_objects": g, "entity_offsets": g + 1, "relation_counts": g * R,
                     "relation_offsets": g * R + 1, "relation_arg_offsets": g * R + 1, "step_offsets": g + 1}
        for name, a in got.items():
            a = np.asarray(a).reshape(-1) if name == "relation_counts" else np.asarray(a)
            n = per_graph.get(name)
            if n is None:
                continue
            want = np.asarray(prefix[name])
            assert a[:n].tobytes() == want.reshape(-1)[:n].tobytes(), (live, name)
            assert not a[n:].any(), (live, name)


def test_an_invalid_row_keeps_the_sizes_of_the_valid_rows(table):
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    h, rows, ids, states, inputs = make_batch(table, 8, graphs=5)
    bad = ids.copy()
    bad[2] = len(table) + 3
    got = host_call(encoder, states, bad, int32_inputs(inputs))
    valid = [g for g in range(5) if g != 2]
    want = np.zeros(7, np.uint64)
    for g in valid:
        sizes = np.asarray(host(encoder, [rows[g]], ids[g:g + 1], named(call_inputs(h, [rows[g]], 4, 2, True, table.words)))["sizes"])
        want[:5] += sizes[:5]
        want[6] += sizes[6]
    want[5] = 4
    assert np.asarray(got["sizes"]).tolist() == want.tolist()
    assert all(not np.asarray(a).any() for name, a in got.items() if name != "sizes")


def test_the_host_call_refuses_a_shape_that_does_not_match(table):
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    _, rows, ids, states, inputs = make_batch(table, 1, graphs=4, ring=False)
    inputs = int32_inputs(inputs)
    count, act, dt = inputs["trace"]
    with pytest.raises(ValueError, match=r"along H\[trace\]"):
        host_call(encoder, states, ids, {**inputs, "trace": (count, act, dt[:, :2])})
    with pytest.raises(ValueError, match="along G"):
        host_call(encoder, states, ids[:3], inputs)


# ------------------------------------------------------------------------------------------------ torch


def torch_devices():
    return ["cpu", "cuda"] if gpu_visible() else ["cpu"]


def torch_operands(torch, encoder, states, ids, inputs, device, live=None):
    def tensor(a):
        a = np.ascontiguousarray(a)
        if a.dtype == np.uint64:
            a = a.view(np.int64)
        elif a.dtype == np.int64:
            a = a.astype(np.int32)
        return torch.from_numpy(a).to(device)

    slots = _call.operands(encoder, states, ids, inputs=inputs, live=live)
    return [None if s is None else tensor(s) for s in slots]


@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=[pytest.mark.needs_gil,
                                                                       pytest.mark.torch_compile])],
                         ids=["eager", "compiled"])
@pytest.mark.parametrize("dev", torch_devices())
def test_the_torch_operator_equals_the_cpu_executor(table, dev, compiled):
    """The eager entry point (which keeps torch's compiler modules unloaded) and the registered op compiled into one
    graph equal the CPU executor."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from mymyr.encoding import DeviceFlatBatch

    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec, layout="relation", index_dtype="int64")
    handle = rt.register(encoder)
    capacities = list(_call.capacities_of(encoder, CAPS))
    if compiled:
        torch._dynamo.reset()
        call = torch.compile(lambda ops: torch.ops.mymyr.encode_flat_v2(handle, ops, capacities), fullgraph=True,
                             backend="aot_eager")
    else:
        call = lambda ops: rt.encode_flat_v2(handle, ops, capacities)  # noqa: E731
    try:
        for seed in range(3):
            h, rows, ids, states, inputs = make_batch(table, seed, graphs=6, H=4, K=2, ring=bool(seed % 2))
            out = call(torch_operands(torch, encoder, states, ids, inputs, device))
            batch = DeviceFlatBatch.from_call(encoder, out, capacities[0])
            assert all(t.device == device for t in out)
            assert_same(batch.as_dict("numpy"), host(encoder, rows, ids, inputs), seed)
    finally:
        rt.unregister(handle)
        if compiled:
            torch._dynamo.reset()


def without_rows(table, form):
    """A call without rows: (encoder, state words, task ids, its inputs by name, each without elements, capacities) of
    the definition above, or of one whose sequence holds signed masks and tagged bindings."""
    states, ids = np.zeros((0, table.words), np.uint64), np.zeros(0, np.int32)
    if form == "definition":
        spec, h = definition()
        return (FlatRelationEncoder(table, spec=spec), states, ids, named(call_inputs(h, [], 4, 2, True, table.words)),
                CAPS)
    spec = EncodingSpec()
    events = spec.input.sequence("events", keep_last=2)
    events.signed_atom_masks("seen")
    events.tagged_bindings("did")
    spec.entities("moment", each=events, ref=events.source_index)
    encoder = FlatRelationEncoder(table, spec=spec)
    masks, bindings = np.zeros((0, 3, table.words), np.uint64), np.zeros((0, 3, 2), np.int32)
    given = {"count": ids, "seen": {"pos": masks, "neg": masks},
             "did": {"schema": bindings[:, :, 0], "binding": bindings}}
    return encoder, states, ids, {"events": given}, dict(CAPS, collections={"moment": 8})


@pytest.mark.needs_gil
@pytest.mark.parametrize("form", ["definition", "events"])
@pytest.mark.parametrize("dev", torch_devices())
def test_the_torch_operator_without_rows_needs_no_inputs(table, dev, form):
    """No row reads an input: the operator and its fake implementation take a call without rows that leaves out some or
    all inputs as the call with empty ones. With rows, a required input that is missing is refused by its name."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from torch._subclasses.fake_tensor import FakeTensorMode

    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    encoder, states, ids, inputs, caps = without_rows(table, form)
    capacities = list(_call.capacities_of(encoder, caps))
    required = next(op["name"] for op in encoder.signature["operands"][1:] if not op["optional"])

    def forms(outputs):
        return [(t.dtype, t.device, tuple(t.shape)) for t in outputs]

    handle = rt.register(encoder)
    try:
        want = rt.encode_flat_v2(handle, torch_operands(torch, encoder, states, ids, inputs, device), capacities)
        for some in (None, {}, *({name: value} for name, value in inputs.items())):
            for live in (None, np.zeros(1, np.int64)):
                given = torch_operands(torch, encoder, states, ids, some, device, live)
                if live is not None:
                    given[-1] = given[-1].to(torch.int64)
                for call in (rt.encode_flat_v2, torch.ops.mymyr.encode_flat_v2):
                    out = call(handle, given, capacities)
                    assert forms(out) == forms(want) and all(torch.equal(a, b) for a, b in zip(out, want))
                mode = FakeTensorMode()
                fakes = [None if t is None else mode.from_tensor(t) for t in given]
                with mode:
                    assert forms(torch.ops.mymyr.encode_flat_v2(handle, fakes, capacities)) == forms(want)
        given = torch_operands(torch, encoder, states, ids, None, device)
        rt.encode_flat_v2(handle, given, capacities)
        assert given[_call.template(encoder).index[required]] is None  # the caller's operands stay as given
        _, _, ids, states, _ = make_batch(table, 1, graphs=2)
        with pytest.raises(ValueError, match=f"'{required}' is required"):
            rt.encode_flat_v2(handle, torch_operands(torch, encoder, states, ids, None, device), capacities)
    finally:
        rt.unregister(handle)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("dev", torch_devices())
def test_compiled_calls_of_equal_graphs_with_other_extents_and_capacities(table, dev):
    """One compiled function called with equal graph counts but other H, K and capacities: each call binds its own
    variant shape (its own prepared encode and scratch on CUDA) and equals the CPU executor."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from mymyr.encoding import DeviceFlatBatch

    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    handle = rt.register(encoder)
    torch._dynamo.reset()
    call = torch.compile(lambda ops, caps: torch.ops.mymyr.encode_flat_v2(handle, ops, caps), fullgraph=True,
                         backend="aot_eager")
    try:
        for H, K, caps in ((2, 1, CAPS), (5, 3, dict(CAPS, args=3000, collections={"step": 40})), (2, 1, CAPS)):
            h, rows, ids, states, inputs = make_batch(table, H + K, graphs=6, H=H, K=K)
            capacities = list(_call.capacities_of(encoder, caps))
            out = call(torch_operands(torch, encoder, states, ids, inputs, device), capacities)
            assert_same(DeviceFlatBatch.from_call(encoder, out).as_dict("numpy"), host(encoder, rows, ids, inputs, caps),
                        (H, K))
    finally:
        rt.unregister(handle)
        torch._dynamo.reset()


def cuda_or_skip():
    torch = pytest.importorskip("torch")
    pytest.importorskip("mymyr.rl.torch")
    if not gpu_visible() or not torch.cuda.is_available():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    return torch


def test_a_cuda_graph_replays_the_operator_with_changed_values_and_live_rows(table):
    torch = cuda_or_skip()
    import mymyr.rl.torch as rt
    from mymyr.encoding import DeviceFlatBatch

    device = torch.device("cuda", 0)
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    handle = rt.register(encoder)
    capacities = list(_call.capacities_of(encoder, CAPS))
    h, rows, ids, states, inputs = make_batch(table, 3, graphs=6)
    live = torch.tensor([6], dtype=torch.int64, device=device)
    static = torch_operands(torch, encoder, states, ids, inputs, device, live=np.array([6], np.uint64))
    static[-1] = live
    side = torch.cuda.Stream(device)  # a non-default stream
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        rt.encode_flat_v2(handle, static, capacities)  # binds the shape outside the capture
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=side):
            out = rt.encode_flat_v2(handle, static, capacities)
    torch.cuda.current_stream(device).wait_stream(side)
    try:
        for seed, n in ((4, 6), (5, 6), (6, 3), (7, 0)):
            h, rows, ids, states, inputs = make_batch(table, seed, graphs=6)
            for target, value in zip(static[:-1], torch_operands(torch, encoder, states, ids, inputs, device)):
                if target is not None:
                    target.copy_(value)
            live.fill_(n)
            graph.replay()
            torch.cuda.synchronize(device)
            batch = DeviceFlatBatch.from_call(encoder, out, capacities[0], live)
            if n == 0:
                assert batch.num_graphs == 0 and not any(np.asarray(t.cpu()).any() for t in out[:-1])
                continue
            prefix = named(call_inputs(h, rows[:n], 4, 2, True, table.words))
            # the live batch is the prefix's exact batch; its padded arrays are zero past the prefix
            assert batch.num_graphs == n
            assert_same(batch.as_dict("numpy"), encoder.encode([r["state"] for r in rows[:n]], task_ids=ids[:n],
                                                               inputs=prefix).as_dict(), (seed, n))
            padded = DeviceFlatBatch.from_call(encoder, out, capacities[0]).as_dict("numpy")
            for name, value in host(encoder, rows[:n], ids[:n], prefix, graphs=6).items():
                if np.ndim(value):
                    value, full = np.asarray(value).reshape(-1), np.asarray(padded[name]).reshape(-1)
                    assert full[:value.size].tobytes() == value.tobytes() and not full[value.size:].any(), name
    finally:
        del graph
        torch.cuda.synchronize(device)
        rt.unregister(handle)


def test_concurrent_streams_with_their_own_arrays(table):
    torch = cuda_or_skip()
    import mymyr.rl.torch as rt
    from mymyr.encoding import DeviceFlatBatch

    device = torch.device("cuda", 0)
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    handle = rt.register(encoder)
    capacities = list(_call.capacities_of(encoder, CAPS))
    batches = [make_batch(table, seed, graphs=6) for seed in (11, 12)]
    operands = [torch_operands(torch, encoder, b[3], b[2], b[4], device) for b in batches]
    streams = [torch.cuda.Stream(device) for _ in batches]
    for s in streams:
        s.wait_stream(torch.cuda.current_stream(device))
    outs = []
    try:
        for _ in range(3):
            outs.clear()
            for s, ops in zip(streams, operands, strict=True):
                with torch.cuda.stream(s):
                    outs.append(rt.encode_flat_v2(handle, ops, capacities))
            torch.cuda.synchronize(device)
            for b, out in zip(batches, outs, strict=True):
                h, rows, ids, _, inputs = b
                assert_same(DeviceFlatBatch.from_call(encoder, out).as_dict("numpy"), host(encoder, rows, ids, inputs))
    finally:
        torch.cuda.synchronize(device)
        rt.unregister(handle)


def address_definition(fields, extra_input):
    """A definition whose inputs and collections pass 4 + 2 fields arrays (one more with ``extra_input``)."""
    spec = EncodingSpec()
    seq = spec.input.sequence("seq", keep_last=2)
    named = {f"f{k:02d}": seq.field(f"f{k:02d}") for k in range(fields)}
    item = spec.entities("item", each=seq, ref=seq.source_index, fields=named)
    spec.relation("item_of", each=seq, slots=item[seq.item])
    if extra_input:
        previous = spec.input.state_words("previous")
        on = spec.state.facts("on", arity=2)
        new = on - previous.facts("on", arity=2)
        spec.relation("added_on", each=new, slots=new.objects)
    return spec


def test_signatures_at_the_address_limit_and_one_past_it(table):
    torch = cuda_or_skip()
    import mymyr.rl.torch as rt
    from mymyr.encoding import DeviceFlatBatch

    device = torch.device("cuda", 0)
    at_limit = FlatRelationEncoder(table, spec=address_definition(30, False))
    rows = random_rows(table, random.Random(2), 4, 2, 0, False)
    ids = np.array([r["instance"] for r in rows], np.int32)
    count = np.array([0, 1, 2, 2], np.int32)
    fields = {f"f{k:02d}": np.arange(8, dtype=np.int32).reshape(4, 2) + 100 * k for k in range(30)}
    inputs = {"seq": {"count": count, **fields}}
    caps = {"entities": 64, "args": 256, "collections": {"item": 16}}
    handle = rt.register(at_limit)
    try:
        out = rt.encode_flat_v2(
            handle, torch_operands(torch, at_limit, words_of(table, rows), ids, inputs, device),
            list(_call.capacities_of(at_limit, caps)))
        torch.cuda.synchronize(device)
        assert_same(DeviceFlatBatch.from_call(at_limit, out).as_dict("numpy"), host(at_limit, rows, ids, inputs, caps))
    finally:
        rt.unregister(handle)
    past = FlatRelationEncoder(table, spec=address_definition(30, True))
    handle = rt.register(past)
    previous = words_of(table, rows)
    try:
        with pytest.raises(ValueError, match="65 arrays, more than the 64"):
            rt.encode_flat_v2(
                handle, torch_operands(torch, past, previous, ids, {**inputs, "previous": previous}, device),
                list(_call.capacities_of(past, caps)))
    finally:
        rt.unregister(handle)


@pytest.mark.parametrize("dev", torch_devices())
def test_an_operator_call_runs_no_python_per_row(table, dev):
    """The Python work of a call does not grow with its rows: the rows are encoded natively."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    handle = rt.register(encoder)
    capacities = list(_call.capacities_of(encoder, dict(CAPS, entities=4000, args=40000,
                                                         collections={"step": 400})))

    def python_calls(graphs):
        _, _, ids, states, inputs = make_batch(table, graphs, graphs=graphs)
        ops = torch_operands(torch, encoder, states, ids, inputs, device)
        rt.encode_flat_v2(handle, ops, capacities)  # binds the shape
        calls = [0]

        def profile(frame, event, arg):
            if event == "call" and frame.f_code.co_filename.startswith(os.path.dirname(mymyr.__file__)):
                calls[0] += 1

        sys.setprofile(profile)
        try:
            rt.encode_flat_v2(handle, ops, capacities)
        finally:
            sys.setprofile(None)
        return calls[0]

    try:
        assert python_calls(4) == python_calls(64)
    finally:
        rt.unregister(handle)


# ------------------------------------------------------------------------------------------------ JAX


def jax_platforms():
    jax = pytest.importorskip("jax")
    out = ["cpu"]
    try:
        if gpu_visible() and jax.devices("gpu"):
            out.append("cuda")
    except RuntimeError:
        pass
    return out


def jax_or_skip(platform):
    jax = pytest.importorskip("jax")
    pytest.importorskip("mymyr.encoding.jax")
    if platform == "cuda" and "cuda" not in jax_platforms():
        pytest.skip("no visible CUDA device for JAX")
    return jax


def jax_inputs(inputs):
    """The inputs as plain arrays a JAX function takes (a dict per input: no SequenceRing, no handles)."""
    out = {}
    for key, value in int32_inputs(inputs).items():
        if isinstance(value, SequenceRing):
            value = {"count": value.count, "head": value.head, **value.fields}
        elif isinstance(value, np.ndarray) and value.dtype == np.uint64:
            value = value.view(np.uint32)
        out[key] = value
    return out


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_jax_jit_scan_and_vmap_equal_the_cpu_executor(table, platform):
    jax = jax_or_skip(platform)
    import jax.numpy as jnp
    from mymyr.encoding import jax as ej

    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    device = jax.devices(platform if platform == "cpu" else "gpu")[0]
    caps = {"graphs": 6, **CAPS}
    batches = [make_batch(table, seed, graphs=6) for seed in (21, 22, 23)]
    with jax.default_device(device):
        encode = jax.jit(lambda s, i, x: ej.encode(encoder, s, i, inputs=x, capacities=caps))
        for h, rows, ids, states, inputs in batches:
            got = encode(states.view(np.uint32), ids, jax_inputs(inputs))
            assert_same(got.as_dict("numpy"), host(encoder, rows, ids, inputs))
        stacked = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *[
            (b[3].view(np.uint32), b[2], jax_inputs(b[4])) for b in batches])

        def body(carry, xs):
            return carry, ej.encode(encoder, *xs[:2], inputs=xs[2], capacities=caps)

        _, scanned = jax.jit(lambda xs: jax.lax.scan(body, 0, xs))(stacked)
        mapped = jax.jit(jax.vmap(lambda s, i, x: ej.encode(encoder, s, i, inputs=x, capacities=caps)))(*stacked)
        for k, (h, rows, ids, states, inputs) in enumerate(batches):
            want = host(encoder, rows, ids, inputs)
            for name in ("relation_args", "step_entity", "step_dt", "entity_offsets"):
                assert as_bytes(getattr(scanned, name)[k]) == as_bytes(want[name]), (k, name)
                assert as_bytes(getattr(mapped, name)[k]) == as_bytes(want[name]), (k, name)
            assert as_bytes(scanned.device_sizes[k]) == as_bytes(want["sizes"])
    handle = ej.registered(encoder)
    calls = mymyr._core._encoding_jax.calls(handle)
    assert calls["cuda" if platform == "cuda" else "cpu"] >= 3


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_a_sequence_ring_is_a_jax_pytree(table, platform):
    """An argument of a jitted, mapped and scanned function, like the dict of its arrays."""
    jax = jax_or_skip(platform)
    import jax.numpy as jnp
    from mymyr.encoding import jax as ej

    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    caps = {"graphs": 6, **CAPS}
    batches = [make_batch(table, seed, graphs=6, ring=True) for seed in (31, 32)]
    leaves, structure = jax.tree_util.tree_flatten(batches[0][4]["trace"])
    assert len(leaves) == 4
    again = jax.tree_util.tree_unflatten(structure, leaves)
    assert isinstance(again, SequenceRing) and list(again.fields) == ["act", "dt"]

    def arguments(batch):
        _, _, ids, states, inputs = batch
        return states.view(np.uint32), ids, {**jax_inputs(inputs), "trace": inputs["trace"]}

    def encode(s, i, x):
        assert isinstance(x["trace"], SequenceRing)
        return ej.encode(encoder, s, i, inputs=x, capacities=caps)

    with jax.default_device(jax.devices(platform if platform == "cpu" else "gpu")[0]):
        stacked = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *map(arguments, batches))
        mapped = jax.jit(jax.vmap(encode))(*stacked)
        _, scanned = jax.jit(lambda xs: jax.lax.scan(lambda carry, x: (carry, encode(*x)), 0, xs))(stacked)
        for k, batch in enumerate(batches):
            want = host(encoder, batch[1], batch[2], batch[4])
            assert_same(jax.jit(encode)(*arguments(batch)).as_dict("numpy"), want)
            for out in (mapped, scanned):
                assert_same(jax.tree_util.tree_map(lambda a, k=k: a[k], out).as_dict("numpy"), want)


@pytest.mark.parametrize("form", ["definition", "events"])
@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_jax_calls_without_rows_need_no_inputs(table, platform, form):
    """As the torch operator: exact and with capacities, eager and under jit."""
    jax = jax_or_skip(platform)
    from mymyr.encoding import jax as ej

    encoder, states, ids, inputs, caps = without_rows(table, form)
    required = next(op["name"] for op in encoder.signature["operands"][1:] if not op["optional"])
    states = states.view(np.uint32)
    if form == "definition":
        inputs = jax_inputs(inputs)
    else:
        inputs["events"]["seen"] = {part: x.view(np.uint32) for part, x in inputs["events"]["seen"].items()}
    device = jax.devices(platform if platform == "cpu" else "gpu")[0]
    with jax.default_device(device):
        for capacities in (None, caps):
            want = ej.encode(encoder, states, ids, inputs=inputs, capacities=capacities).as_dict("numpy")
            for some in (None, {}, *({name: value} for name, value in inputs.items())):
                def encode(s, i, x, capacities=capacities):
                    return ej.encode(encoder, s, i, inputs=x, capacities=capacities)

                for call in (encode,) if capacities is None else (encode, jax.jit(encode)):
                    assert_same(call(states, ids, some).as_dict("numpy"), want, (capacities, some))
        _, _, ids, states, _ = make_batch(table, 1, graphs=2)
        with pytest.raises(ValueError, match=f"'{required}' is required"):
            ej.encode(encoder, states.view(np.uint32), ids, capacities=caps)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_jax_calls_of_other_extents_bind_their_own_shapes_and_survive_unregister(table, platform):
    jax = jax_or_skip(platform)
    from mymyr.encoding import jax as ej

    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    device = jax.devices(platform if platform == "cpu" else "gpu")[0]
    with jax.default_device(device):
        compiled = []
        for H, K, caps in ((2, 1, CAPS), (5, 3, dict(CAPS, args=3000, collections={"step": 40}))):
            h, rows, ids, states, inputs = make_batch(table, 30 + H, graphs=6, H=H, K=K)
            f = jax.jit(lambda s, i, x, caps=caps: ej.encode(encoder, s, i, inputs=x, capacities={"graphs": 6, **caps}))
            args = (states.view(np.uint32), ids, jax_inputs(inputs))
            assert_same(f(*args).as_dict("numpy"), host(encoder, rows, ids, inputs, caps), (H, K))
            compiled.append((f.lower(*args).compile(), args, host(encoder, rows, ids, inputs, caps)))
        reg = ej._registration(encoder)[1]
        if platform == "cuda":
            assert len(reg.call_scratch) == 2  # one scratch per variant shape and capacities
        ej.unregister(encoder)
        for executable, args, want in compiled:  # the executables keep their encoder
            assert_same(executable(*args).as_dict("numpy"), want)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_jax_reports_an_invalid_row_by_the_valid_rows_sizes(table, platform):
    jax = jax_or_skip(platform)
    from mymyr.encoding import jax as ej

    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    h, rows, ids, states, inputs = make_batch(table, 8, graphs=5)
    bad = ids.copy()
    bad[2] = len(table) + 3
    with jax.default_device(jax.devices(platform if platform == "cpu" else "gpu")[0]):
        got = jax.jit(lambda s, i: ej.encode(encoder, s, i, inputs=jax_inputs(inputs), capacities={"graphs": 5, **CAPS}))(
            states.view(np.uint32), bad)
    want = host_call(encoder, states, bad, int32_inputs(inputs))
    assert as_bytes(got.device_sizes) == as_bytes(want["sizes"])
    assert got.sizes["invalid_input"] and got.sizes["entities"] > 0


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_jax_live_rows_of_a_definition_without_relations(table, platform):
    """A definition of a collection alone, encoded with live rows: as_dict, collection() and relation() read the live
    rows of a batch with no relations, as the host encode of those rows does."""
    jax = jax_or_skip(platform)
    from mymyr.encoding import jax as ej

    spec = EncodingSpec()
    trace = spec.input.sequence("trace", keep_last=KEEP)
    spec.entities("step", each=trace, ref=trace.source_index, fields={"dt": trace.field("dt")})
    encoder = FlatRelationEncoder(table, spec=spec)
    rows = random_rows(table, random.Random("live-alone"), 7, 5, 1, picks=False)
    ids = np.array([r["instance"] for r in rows], np.int32)
    states = words_of(table, rows)
    count = np.array([r["trace_count"] for r in rows], np.int32)
    dt = np.array([[r["trace_items"][p][0] if p < r["trace_count"] else 0 for p in range(5)] for r in rows], np.int32)
    caps = {"graphs": len(rows), "entities": 400, "args": 64, "collections": {"step": 40}}
    live = 4
    with jax.default_device(jax.devices(platform if platform == "cpu" else "gpu")[0]):
        batch = ej.encode(encoder, states.view(np.uint32), ids, inputs={"trace": {"count": count, "dt": dt}},
                          capacities=caps, live=live)
    want = encoder.encode(states[:live], ids[:live], inputs={trace: {"count": count[:live], "dt": dt[:live]}})
    arrays = batch.as_dict("numpy")
    assert arrays["num_graphs"] == live and arrays["num_relations"] == 0
    assert arrays["relation_counts"].shape == (live, 0)
    expected = want.as_dict("numpy")
    for name in ("task_ids", "num_objects", "entity_offsets", "step_offsets"):
        assert np.array_equal(arrays[name], expected[name]), name
    got, wanted = batch.collection("step").decode(), want.collection("step").decode()
    assert len(got) == live and any(len(g["entity"]) for g in wanted)
    for g in range(live):
        for field in ("entity", "dt"):
            assert np.array_equal(got[g][field], wanted[g][field]), (g, field)
    with pytest.raises(ValueError, match="has no relation 'x'"):
        batch.relation("x")


def test_a_jitted_call_runs_no_python(table):
    jax = jax_or_skip("cpu")
    from mymyr.encoding import jax as ej

    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    h, rows, ids, states, inputs = make_batch(table, 9, graphs=6)
    args = (states.view(np.uint32), ids, jax_inputs(inputs))
    f = jax.jit(lambda s, i, x: ej.encode(encoder, s, i, inputs=x, capacities={"graphs": 6, **CAPS}))
    jax.block_until_ready(f(*args).relation_args)
    calls = []

    def profile(frame, event, arg):
        if event == "call" and frame.f_code.co_filename.startswith(os.path.dirname(mymyr.__file__)):
            calls.append((os.path.basename(frame.f_code.co_filename), frame.f_code.co_name))

    sys.setprofile(profile)
    try:
        jax.block_until_ready(f(*args).relation_args)
    finally:
        sys.setprofile(None)
    # only the batch's pytree is rebuilt from the executable's leaves: nothing of the call runs in Python
    assert {name for name, _ in calls} <= {"jax.py"}, calls
    assert not {fn for _, fn in calls} & {"encode", "_encode_call", "_call_v2", "operands"}, calls


# ------------------------------------------------------------------------------------------------ collection arrays

PREFIXED_CAPS = {"entities": 400, "args": 400, "collections": {"a": 9, "a_b": 8}}


def prefixed_call(table):
    """The `prefixed` definition's encoder and call: (encoder, rows, ids, state words, inputs by name, expected)."""
    spec, _, rows, inputs, expected = prefixed(table)
    encoder = FlatRelationEncoder(table, spec=spec)
    return encoder, rows, np.array([r["instance"] for r in rows], np.int32), words_of(table, rows), named(inputs), \
        expected


def test_the_host_call_of_collections_whose_names_prefix_each_other(table):
    encoder, rows, ids, states, inputs, expected = prefixed_call(table)
    got = host_call(encoder, states, ids, inputs, caps=PREFIXED_CAPS)
    assert_same(got, host(encoder, rows, ids, inputs, PREFIXED_CAPS))
    assert {k for k in got if k.startswith("a_")} == PREFIXED_ARRAYS


@pytest.mark.parametrize("dev", torch_devices())
def test_the_torch_operator_reads_collections_whose_names_prefix_each_other(table, dev):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from mymyr.encoding import DeviceFlatBatch

    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    encoder, rows, ids, states, inputs, expected = prefixed_call(table)
    handle = rt.register(encoder)
    try:
        capacities = list(_call.capacities_of(encoder, PREFIXED_CAPS))
        out = rt.encode_flat_v2(handle, torch_operands(torch, encoder, states, ids, inputs, device), capacities)
        batch = DeviceFlatBatch.from_call(encoder, out, capacities[0])
        assert_same(batch.as_dict("numpy"), host(encoder, rows, ids, inputs, PREFIXED_CAPS))
        check_prefixed(batch, expected)
    finally:
        rt.unregister(handle)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_jax_collections_whose_names_prefix_each_other_and_handles_of_another_definition(table, platform):
    """A JAX batch's collection() reads each collection's own arrays, eagerly and from a jitted call, and refuses a
    collection or relation handle of another definition."""
    jax = jax_or_skip(platform)
    from mymyr.encoding import jax as ej

    encoder, rows, ids, states, inputs, expected = prefixed_call(table)
    device = jax.devices(platform if platform == "cpu" else "gpu")[0]
    other = EncodingSpec()
    s1 = other.input.sequence("s1", keep_last=3)
    collection = other.entities("a", each=s1, ref=s1.source_index)
    relation = other.relation("r1", each=s1, slots=collection[s1.item])
    with jax.default_device(device):
        eager = ej.encode(encoder, states.view(np.uint32), ids, inputs=inputs)
        caps = {"graphs": len(rows), **PREFIXED_CAPS}
        jitted = jax.jit(lambda s, i, x: ej.encode(encoder, s, i, inputs=x, capacities=caps))(
            states.view(np.uint32), ids, inputs)
    assert_same(jitted.as_dict("numpy"), host(encoder, rows, ids, inputs, PREFIXED_CAPS))
    for batch in (eager, jitted):
        check_prefixed(batch, expected)
        with pytest.raises(ValueError, match="belongs to another definition"):
            batch.collection(collection)
        with pytest.raises(ValueError, match="belongs to another definition"):
            batch.relation(relation)


# ------------------------------------------------------------------------------------------------ integer operands


@contextlib.contextmanager
def x64(jax):
    """JAX keeps 64-bit integers (jax_enable_x64) in this scope."""
    old = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", old)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_jax_refuses_traced_integers_wider_than_int32(table, platform):
    """With x64 a traced int64 count, object or task id cannot be checked before the call narrows it to int32: the
    call refuses it when it is traced, as an eager call refuses a value that int32 cannot hold, instead of encoding
    the wrapped value (2**32 + n wraps to the valid count n). Traced int32 and narrower integers are taken."""
    jax = jax_or_skip(platform)
    import jax.numpy as jnp
    from mymyr.encoding import jax as ej

    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    h, rows, ids, states, inputs = make_batch(table, 3, graphs=4, ring=False)
    given = jax_inputs(inputs)
    count, objects = given["candidates"]
    caps = {"graphs": 4, **CAPS}
    words = states.view(np.uint32)
    want = host(encoder, rows, ids, inputs)
    wrapped = np.asarray(count, np.int64)
    wrapped[0] += 2**32  # narrowed to int32 it is the row's own count
    with x64(jax), jax.default_device(jax.devices(platform if platform == "cpu" else "gpu")[0]):
        with pytest.raises(ValueError, match="has a value that int32 cannot hold"):
            ej.encode(encoder, words, ids, inputs={**given, "candidates": (wrapped, objects)}, capacities=caps)
        with pytest.raises(ValueError, match="has a value that int32 cannot hold"):
            ej.encode(encoder, words, ids.astype(np.int64) + 2**32, inputs=given, capacities=caps)
        jitted = jax.jit(lambda c, o, i: ej.encode(encoder, words, i, inputs={**given, "candidates": (c, o)},
                                                   capacities=caps))
        for c, o, i, dtype in ((jnp.asarray(wrapped), objects, ids, "int64"),
                               (jnp.asarray(count, jnp.int64), objects, ids, "int64"),
                               (jnp.asarray(count, jnp.uint32), objects, ids, "uint32"),
                               (count, jnp.asarray(objects, jnp.int64), ids, "int64"),
                               (count, objects, jnp.asarray(ids, jnp.int64), "int64")):
            with pytest.raises(ValueError, match=f"is a traced {dtype} array"):
                jitted(c, o, i)
        for c in (jnp.asarray(count, jnp.int32), jnp.asarray(count, jnp.int16), jnp.asarray(count, jnp.uint16)):
            assert_same(jitted(c, objects, ids).as_dict("numpy"), want)
        # an encoder without a definition: a traced task id that int32 cannot hold is an invalid id, not the instance
        # its low half names
        plain = FlatRelationEncoder(table)
        traced = jax.jit(lambda i: ej.encode(plain, words, i, capacities={"graphs": 4, "entities": 400,
                                                                          "args": 4000}))
        wide = ids.astype(np.int64)
        wide[1] += 2**32
        invalid = ids.copy()
        invalid[1] = -1
        got, ref = traced(jnp.asarray(wide)), traced(jnp.asarray(invalid))
        assert got.sizes["invalid_input"] and got.sizes["entities"] == ref.sizes["entities"]
        assert_same(got.as_dict("numpy"), ref.as_dict("numpy"))


# ------------------------------------------------------------------------------------------------ reconstruction


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
@pytest.mark.parametrize("collections", [True, False], ids=["collections", "none"])
def test_jax_numpy_exports_rebuild_the_batch(table, platform, collections):
    """``as_dict("numpy")`` of a JAX batch gives its size words as uint64 [6 + collections], as a host batch exports
    them, so that ``FlatBatch.from_arrays`` rebuilds an exact batch, and with its sizes (``collections`` by name, empty
    for a definition without collections) a batch of capacities; the JAX arrays keep the uint32 halves."""
    jax = jax_or_skip(platform)
    import jax.numpy as jnp
    from mymyr.encoding import FlatBatch
    from mymyr.encoding import jax as ej

    h, rows, ids, states, inputs = make_batch(table, 12, graphs=5)
    if collections:
        spec, _ = definition()
        given, caps, words = jax_inputs(inputs), {"graphs": 5, **CAPS}, 7
    else:
        spec = snapshot_definition()
        inputs = {"previous": inputs["previous"]}
        given, caps, words = {"previous": inputs["previous"].view(np.uint32)}, {"graphs": 5, **CAPS}, 6
        del caps["collections"]
    encoder = FlatRelationEncoder(table, spec=spec)
    with jax.default_device(jax.devices(platform if platform == "cpu" else "gpu")[0]):
        exact = ej.encode(encoder, states.view(np.uint32), ids, inputs=given)
        bounded = jax.jit(lambda s, i, x: ej.encode(encoder, s, i, inputs=x, capacities=caps))(
            states.view(np.uint32), ids, given)
    states_of = [r["state"] for r in rows]
    host_bounded = encoder.encode(states_of, task_ids=ids, inputs=inputs, capacities=caps)
    assert bounded.sizes == host_bounded.sizes
    for batch, sizes, want in ((exact, None, encoder.encode(states_of, task_ids=ids, inputs=inputs)),
                               (bounded, bounded.sizes, host_bounded)):
        arrays = batch.as_dict("numpy")
        assert arrays["sizes"].dtype == np.uint64 and arrays["sizes"].shape == (words,)
        assert batch.as_dict()["sizes"].dtype == jnp.uint32
        rebuilt = FlatBatch.from_arrays(encoder.schema, arrays, sizes=sizes).as_dict()
        expected = want.as_dict()
        assert rebuilt.keys() == expected.keys()
        for name, value in expected.items():
            assert as_bytes(rebuilt[name]) == as_bytes(value), name
            assert np.asarray(rebuilt[name]).dtype == np.asarray(value).dtype, name


# ------------------------------------------------------------------------------------------------ live rows


@pytest.mark.parametrize("dev", torch_devices())
def test_the_batch_of_a_torch_call_keeps_the_live_rows_the_call_encoded(table, dev):
    """The live rows of encode_flat_v2 are a count clamped to the N rows: a count past them encodes all N, a negative
    one none. ``DeviceFlatBatch.from_call`` keeps the count the call encoded, so that ``num_graphs``, ``as_dict`` and
    the views stay within the rows."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from mymyr.encoding import DeviceFlatBatch

    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    handle = rt.register(encoder)
    capacities = list(_call.capacities_of(encoder, CAPS))
    h, rows, ids, states, inputs = make_batch(table, 13, graphs=4)
    operands = torch_operands(torch, encoder, states, ids, inputs, device, live=np.array([4], np.uint64))
    try:
        for live, n in ((2, 2), (4, 4), (5, 4), (-1, 0), (-(2**40), 0), (0, 0)):
            operands[-1] = torch.tensor([live], dtype=torch.int64, device=device)
            out = rt.encode_flat_v2(handle, operands, capacities)
            batch = DeviceFlatBatch.from_call(encoder, out, capacities[0], operands[-1])
            assert batch.num_graphs == n and int(batch.device_graphs.item()) == n, live
            if n == 0:
                assert not any(np.asarray(t.cpu()).any() for t in out[:-1]), live
                continue
            prefix = named(call_inputs(h, rows[:n], 4, 2, True, table.words))
            assert_same(batch.as_dict("numpy"), encoder.encode([r["state"] for r in rows[:n]], task_ids=ids[:n],
                                                               inputs=prefix).as_dict(), live)
            assert len(batch.relation("proposed").decode()) == n
    finally:
        rt.unregister(handle)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_jax_live_rows_are_clamped_to_the_rows_as_the_torch_call_clamps_them(table, platform):
    """``live=`` of a JAX call is the count of the torch op and the host call: clamped to the N rows, eager and
    traced, so that a count past them encodes all N and a negative one none; ``device_graphs`` is the count encoded."""
    jax = jax_or_skip(platform)
    import jax.numpy as jnp
    from mymyr.encoding import jax as ej

    spec, _ = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    _, _, ids, states, inputs = make_batch(table, 13, graphs=4)
    caps = {"graphs": 4, **CAPS}
    with jax.default_device(jax.devices(platform if platform == "cpu" else "gpu")[0]):
        traced = jax.jit(lambda s, i, x, n: ej.encode(encoder, s, i, inputs=x, capacities=caps, live=n))

        def both(live):
            return (ej.encode(encoder, states.view(np.uint32), ids, inputs=jax_inputs(inputs), capacities=caps,
                              live=live),
                    traced(states.view(np.uint32), ids, jax_inputs(inputs), jnp.int32(live)))

        for live, n in ((2, 2), (4, 4), (5, 4), (-1, 0), (-(2**31), 0), (0, 0)):
            # the batch of the clamped count, whose rows the other tests compare with the host
            want = both(n)[0].as_dict("numpy")
            for batch in both(live):
                assert batch.num_graphs == n and int(batch.device_graphs) == n, live
                assert_same(batch.as_dict("numpy"), want, live)
