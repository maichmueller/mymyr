"""The framework calls of history declarations, byte for byte against the eager CPU executor (encode with capacities):
an event log declared with the recipe of the history relations (signed masks and tagged bindings per item), on the
CPU and on CUDA, and a preset's history on CUDA, where the device encoders run it as declarations, through the torch
operator mymyr::encode_flat_v2 (eager, on fake tensors, compiled into one graph, replayed from a CUDA graph after its
arrays change in place), through JAX (jit, lax.scan and vmap) and in the rollouts of the CUDA environments.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_history_calls.py
"""

import os

import numpy as np
import pytest

from mymyr._core import _encoding
from mymyr.encoding import EncodingSpec, FlatRelationEncoder, _call

from test_encoding_events import OPTIONS, declare, events_of, walked
from test_rl_inputs import table  # noqa: F401
from test_rl_inputs_compiled import assert_padded, jax_or_skip, on_host, words64

CAPS = {"entities": 400, "args": 4000, "targets": 400, "history": 64, "collections": {"moment": 32}}
WALKS = ((5, (4, 0, 2, 6)), (7, (5, 3, 6, 1)), (9, (2, 6, 6, 3)))


def gpu_visible():
    return os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")


@pytest.fixture
def declared_history():
    """Where a build has a process-wide choice of how a preset's history runs, the test selects declarations (read
    when an encoding context is made); the device encoders of a preset declare its history either way."""
    choose = getattr(_encoding, "_set_history_execution", None)
    if choose is None:
        yield
        return
    before = _encoding._history_execution()
    choose("declarations")
    try:
        yield
    finally:
        choose(before)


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


NO_GPU = pytest.mark.skipif(not gpu_visible(), reason="no visible CUDA device (set CUDA_VISIBLE_DEVICES)")


def cases(gpu="cuda"):
    """The event log on the CPU and on CUDA, the preset on CUDA (on the host a preset's history runs its own cells)."""
    return [pytest.param("events", "cpu", id="events-cpu"),
            pytest.param("events", gpu, marks=NO_GPU, id=f"events-{gpu}"),
            pytest.param("preset", gpu, marks=NO_GPU, id=f"preset-{gpu}")]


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


@pytest.mark.parametrize("mode", ["eager", pytest.param("fake", marks=pytest.mark.needs_gil),
                                  pytest.param("compiled", marks=[pytest.mark.needs_gil, pytest.mark.torch_compile])])
@pytest.mark.parametrize("kind, dev", cases())
def test_the_torch_operator_of_history_declarations_equals_the_cpu_executor(kind, dev, mode, declared_history):
    """The eager entry point, with fake tensors giving the results' shapes ("fake"), and the registered op compiled
    into one graph."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from mymyr.encoding import DeviceFlatBatch

    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    encoder = make(kind, layout="relation", index_dtype="int64")
    handle = rt.register(encoder)
    caps = capacities(encoder, kind)
    compiled = mode == "compiled"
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
            if mode == "fake":
                from torch._subclasses.fake_tensor import FakeTensorMode

                with FakeTensorMode() as fake_mode:
                    fake = torch.ops.mymyr.encode_flat_v2(
                        handle, [None if t is None else fake_mode.from_tensor(t) for t in ops], caps)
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


@pytest.mark.parametrize("kind, platform", cases())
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


# ------------------------------------------------------------------------------------------------ rollouts

ROLLOUT_CAPS = {"entities": 256, "args": 2048, "history": 8}


def preset_executor(encoder, states, task_ids, words, n):
    """The CPU executor's batch of an environment's rows (an environment gives a preset no history steps)."""
    return encoder.encode(words64(states, words), np.asarray(on_host(task_ids), np.int32),
                          capacities={"graphs": n, **ROLLOUT_CAPS})


def test_cuda_torch_rollouts_of_a_history_preset_equal_the_cpu_executor(table, declared_history):
    """Eager steps and a captured rollout of the CUDA BatchedEnv observe the preset through its declared history."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    if not gpu_visible() or not torch.cuda.is_available():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    n, K = 6, 3
    encoder = FlatRelationEncoder(table, history=True, history_actions=True)
    ids = np.arange(n, dtype=np.int32) % len(table)
    eager, captured = [rt.BatchedEnv(table, n, device=torch.device("cuda", 0), seed=3, sampler=None, max_steps=5,
                                     observation=encoder, obs_capacities=ROLLOUT_CAPS, task_ids=ids)
                       for _ in range(2)]
    policy = lambda env: torch.remainder(env.draws, 5) - 1  # noqa: E731
    rollout = captured.capture(K, policy, final=True)
    for replay in range(2):
        want = []
        for k in range(K):
            before = eager.task_ids.clone()
            r = eager.step(policy(eager), final=True)
            assert_padded(r.obs, preset_executor(encoder, r.states, r.task_ids, eager.words, n), (replay, k))
            assert_padded(r.final_obs, preset_executor(encoder, r.final_states, before, eager.words, n),
                          (replay, k, "final"))
            want.append(r.obs.as_dict("numpy"))
        out = rollout.replay()
        torch.cuda.synchronize()
        for k, ref in enumerate(want):
            got = out.obs[k].as_dict("numpy")
            for key, value in ref.items():
                if np.ndim(value):
                    assert np.asarray(got[key]).tobytes() == np.asarray(value).tobytes(), (replay, k, key)


def test_cuda_jax_rollouts_of_a_history_preset_equal_the_cpu_executor(table, declared_history):
    if not gpu_visible():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    jax, rj = jax_or_skip("cuda")
    import jax.numpy as jnp

    n = 6
    encoder = FlatRelationEncoder(table, history=True, history_actions=True)
    env = rj.Env(table, device="cuda", sampler=None, max_steps=5, observation=encoder, obs_capacities=ROLLOUT_CAPS)
    state, obs = env.reset(jax.random.key(2), jnp.arange(n, dtype=jnp.int32) % len(table))
    step = jax.jit(env.step)
    for t in range(6):
        before = state
        state, obs, _, _, _, info = step(jax.random.key(t), state)
        assert_padded(obs.encoding, preset_executor(encoder, obs.state, obs.task_id, env.words, n), ("obs", t))
        assert_padded(info["final_obs"], preset_executor(encoder, info["final_state"], before.task_id, env.words, n),
                      ("final", t))
