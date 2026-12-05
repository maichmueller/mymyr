"""The framework calls of history declarations, byte for byte against the eager CPU executor (encode with capacities):
an event log declared with the recipe of the history relations (signed masks and tagged bindings per item) and a
preset's history run as declarations, through the torch operator mymyr::encode_flat_v2 (eager, on fake tensors,
compiled into one graph, replayed from a CUDA graph after its arrays change in place) and through JAX (jit, lax.scan
and vmap), on the CPU and, with a visible GPU, on CUDA.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_history_calls.py
"""

import os

import numpy as np
import pytest

from mymyr._core import _encoding
from mymyr.encoding import EncodingSpec, FlatRelationEncoder, _call

from test_encoding_events import OPTIONS, declare, events_of, walked

CAPS = {"entities": 400, "args": 4000, "targets": 400, "history": 64, "collections": {"moment": 32}}
WALKS = ((5, (4, 0, 2, 6)), (7, (5, 3, 6, 1)), (9, (2, 6, 6, 3)))


def gpu_visible():
    return os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")


@pytest.fixture
def declared_history():
    """The presets' history runs as declarations while the test runs (the choice is read when an encoding context
    is made)."""
    before = _encoding._history_execution()
    _encoding._set_history_execution("declarations")
    try:
        yield
    finally:
        _encoding._set_history_execution(before)


def events_encoder(source, **options):
    spec = EncodingSpec.from_legacy(**OPTIONS)
    declare(spec, keep_last=4)
    return FlatRelationEncoder(source, spec=spec, **options)


def make(kind, **options):
    """The encoder of ``kind`` ("events": the recipe beside the preset's history; "preset": the preset's history
    alone, run as declarations) on the walks' task."""
    source = walked(*WALKS[0])[0]
    if kind == "events":
        return events_encoder(source, **options)
    return FlatRelationEncoder(source, **OPTIONS, **options)


class Batch:
    """One walk's rows, history and events, on the host."""

    def __init__(self, k, kind):
        self.kind = kind
        _, rows, history = walked(*WALKS[k])
        self.rows = np.asarray(rows)
        self.history = history
        self.events = events_of(history) if kind == "events" else None

    @property
    def inputs(self):
        return None if self.events is None else {"events": self.events}

    def host(self, encoder, graphs=None):
        caps = CAPS if self.kind == "events" else {k: v for k, v in CAPS.items() if k != "collections"}
        return encoder.encode(self.rows, history=self.history, inputs=self.inputs,
                              capacities={"graphs": graphs or len(self.rows), **caps})


def capacities(encoder, kind):
    caps = CAPS if kind == "events" else {k: v for k, v in CAPS.items() if k != "collections"}
    return list(_call.capacities_of(encoder, caps))


def same(got, want, where=None):
    """Every array of the host batch ``want`` has the bytes of the call batch ``got``'s entry."""
    got = got.as_dict("numpy")
    for name, value in want.as_dict().items():
        if np.ndim(value):
            assert np.ascontiguousarray(got[name]).tobytes() == np.ascontiguousarray(value).tobytes(), (where, name)


# ------------------------------------------------------------------------------------------------ torch


def torch_devices():
    return ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not gpu_visible(), reason="no visible CUDA device "
                                                                                           "(set CUDA_VISIBLE_DEVICES)"))]


def tensors(torch, value, device):
    """Host arrays as tensors on ``device`` (u64 words as int64), through dicts and tuples."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {k: tensors(torch, v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(tensors(torch, v, device) for v in value)
    a = np.asarray(value)
    if a.dtype == np.uint64:
        a = a.view(np.int64)
    return torch.from_numpy(np.array(a, order="C")).to(device)


def torch_operands(torch, encoder, batch, device):
    return _call.operands(encoder, tensors(torch, batch.rows, device), history=tensors(torch, batch.history, device),
                          inputs=tensors(torch, batch.inputs, device))


@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=[pytest.mark.needs_gil,
                                                                       pytest.mark.torch_compile])],
                         ids=["eager", "compiled"])
@pytest.mark.parametrize("dev", torch_devices())
@pytest.mark.parametrize("kind", ["events", "preset"])
def test_the_torch_operator_of_history_declarations_equals_the_cpu_executor(kind, dev, compiled, declared_history):
    """The eager entry point and the registered op compiled into one graph; fake tensors give the results' shapes."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from torch._subclasses.fake_tensor import FakeTensorMode

    from mymyr.encoding import DeviceFlatBatch

    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    encoder = make(kind, layout="relation", index_dtype="int64")
    handle = rt.register(encoder)
    caps = capacities(encoder, kind)
    if compiled:
        torch._dynamo.reset()
        call = torch.compile(lambda ops: torch.ops.mymyr.encode_flat_v2(handle, ops, caps), fullgraph=True,
                             backend="aot_eager")
    else:
        call = lambda ops: rt.encode_flat_v2(handle, ops, caps)  # noqa: E731
    try:
        for k in range(len(WALKS)):
            batch = Batch(k, kind)
            ops = torch_operands(torch, encoder, batch, device)
            out = call(ops)
            assert all(t.device == device for t in out)
            same(DeviceFlatBatch.from_call(encoder, out, caps[0]), batch.host(encoder), (kind, k))
            if not compiled:
                with FakeTensorMode() as mode:
                    fake = torch.ops.mymyr.encode_flat_v2(
                        handle, [None if t is None else mode.from_tensor(t) for t in ops], caps)
                assert [(t.shape, t.dtype) for t in fake] == [(t.shape, t.dtype) for t in out]
    finally:
        rt.unregister(handle)
        if compiled:
            torch._dynamo.reset()


def change_in_place(kind, batch, static, encoder, torch):
    """Changes the batch on the host and its operands in place: row 0's newest step observes and does nothing, row 1
    drops its newest step and row 2 takes no action at its oldest one."""
    pos, neg, dt, count, derived_pos, derived_neg, schema, binding = batch.history
    newest = int(count[0]) - 1
    pos[0, newest] = 0
    neg[0, newest] = 0
    schema[0, newest] = -1
    count[1] -= 1
    pos[1, count[1]] = 0  # the dropped step is padding
    neg[1, count[1]] = 0
    schema[1, count[1]] = -1
    schema[2, 0] = -1
    if kind == "events":
        batch.events = events_of(batch.history)
    changed = _call.operands(encoder, tensors(torch, batch.rows, "cpu"), history=tensors(torch, batch.history, "cpu"),
                             inputs=tensors(torch, batch.inputs, "cpu"))
    for target, value in zip(static, changed, strict=True):
        if target is not None:
            target.copy_(value)


@pytest.mark.parametrize("kind", ["events", "preset"])
def test_a_cuda_graph_replays_the_operator_of_history_declarations_changed_in_place(kind, declared_history):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    if not gpu_visible() or not torch.cuda.is_available():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    from mymyr.encoding import DeviceFlatBatch

    device = torch.device("cuda", 0)
    encoder = make(kind)
    handle = rt.register(encoder)
    caps = capacities(encoder, kind)
    batch = Batch(1, kind)
    static = torch_operands(torch, encoder, batch, device)
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        rt.encode_flat_v2(handle, static, caps)  # binds the shape outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            out = rt.encode_flat_v2(handle, static, caps)
    torch.cuda.current_stream(device).wait_stream(side)
    try:
        graph.replay()
        torch.cuda.synchronize(device)
        same(DeviceFlatBatch.from_call(encoder, out, caps[0]), batch.host(encoder), "captured")
        change_in_place(kind, batch, static, encoder, torch)
        graph.replay()
        torch.cuda.synchronize(device)
        same(DeviceFlatBatch.from_call(encoder, out, caps[0]), batch.host(encoder), "changed")
    finally:
        del graph
        torch.cuda.synchronize(device)
        rt.unregister(handle)


# ------------------------------------------------------------------------------------------------ JAX


def jax_device(platform):
    jax = pytest.importorskip("jax")
    pytest.importorskip("mymyr.encoding.jax")
    try:
        return jax, jax.devices("cpu" if platform == "cpu" else "gpu")[0]
    except RuntimeError:
        pytest.skip(f"no {platform} device for JAX")


def halves(value):
    """u64 words as uint32 halves, through dicts and tuples (None kept)."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {k: halves(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(halves(v) for v in value)
    a = np.asarray(value)
    return a.view(np.uint32) if a.dtype == np.uint64 else a


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["events", "preset"])
def test_jax_jit_scan_and_vmap_of_history_declarations_equal_the_cpu_executor(kind, platform, declared_history):
    jax, device = jax_device(platform)
    import jax.numpy as jnp
    from mymyr.encoding import jax as ej

    encoder = make(kind)
    caps = {"graphs": 4, **(CAPS if kind == "events" else {k: v for k, v in CAPS.items() if k != "collections"})}
    batches = [Batch(k, kind) for k in range(len(WALKS))]
    args = [(halves(b.rows), halves(b.history), halves(b.inputs)) for b in batches]

    def encode(rows, history, inputs):
        return ej.encode(encoder, rows, history=history, inputs=inputs, capacities=caps)

    with jax.default_device(device):
        jitted = jax.jit(encode)
        for k, b in enumerate(batches):
            same(jitted(*args[k]), b.host(encoder), ("jit", k))
        stacked = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *args)
        _, scanned = jax.jit(lambda xs: jax.lax.scan(lambda c, x: (c, encode(*x)), 0, xs))(stacked)
        mapped = jax.jit(jax.vmap(encode))(*stacked)
    for k, b in enumerate(batches):
        want = b.host(encoder).as_dict()
        for got, how in ((scanned, "scan"), (mapped, "vmap")):
            compared = set()
            for name, value in want.items():
                array = getattr(got, name, None)
                if np.ndim(value) and hasattr(array, "shape"):
                    assert np.asarray(array[k]).tobytes() == np.ascontiguousarray(value).tobytes(), (how, k, name)
                    compared.add(name)
            assert {"relation_args", "entity_offsets", "history_dt"} <= compared, (how, sorted(compared))
            if "sizes" in want:
                assert np.asarray(got.device_sizes[k]).tobytes() == np.ascontiguousarray(want["sizes"]).tobytes(), how
