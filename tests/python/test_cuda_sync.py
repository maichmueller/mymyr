"""The guard of the host waits: mymyr.cuda.sync_debug_mode and mymyr.cuda.sync_count.

- every waiting call is refused in the mode "error" with its name, has then waited for nothing, and can be repeated;
- the modes: warnings, nesting, threads, torch's own mode;
- the paths that the documentation says do not wait run in the mode "error", without a wait, as eager calls and as
  captured replays (more of them in the test files of their features, with conftest.no_host_waits);
- what a first use uploads is read later without a wait;
- the sources: no blocking CUDA function outside of cuda/src/waits.cpp, no unannounced wait in mymyr's Python code
  (these run without a GPU).

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_cuda_sync.py
"""

import ast
import gc
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import threading
import warnings
import weakref

import numpy as np
import pytest

import mymyr
from mymyr import datasets, encoding, rl
from conftest import ROOT, cuda_graph, jax_operands, no_garbage_collection, no_host_waits, text_task
from mymyr.encoding import wl

GRIPPER = ROOT / "tests/data/pddl/gripper"
CAPS = dict(entities=1 << 12, args=1 << 14)
BATCH_CAPS = dict(CAPS, graphs=4)


# ------------------------------------------------------------------------------------------------ the sources

BLOCKING = re.compile(
    r"\b(cuda(?:Stream|Event|Device|Ctx)Synchronize|cu(?:Stream|Event|Ctx)Synchronize"
    r"|cudaMem(?:cpy|set)(?:2D|3D|Peer|(?:To|From)Array)?|cudaFree|cudaFreeHost|cudaHostUnregister|cudaDeviceReset)"
    r"\s*\(")
ASYNC_COPY = re.compile(r"\bcudaMemcpy(?:2D|3D)?Async\s*\([^;]*;")
COMMENT_OR_STRING = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', re.S)


def raw_waits(source):
    """(line, function) of the calls in a C++ source that may block the host: the blocking functions, and asynchronous
    copies that are not between device addresses (they block for pageable memory)."""
    code = COMMENT_OR_STRING.sub(lambda m: "\n" * m[0].count("\n"), source)
    found = [(m.start(), m[1]) for m in BLOCKING.finditer(code)]
    copies = [m for m in ASYNC_COPY.finditer(code) if "cudaMemcpyDeviceToDevice" not in m[0]]
    found += [(m.start(), "cudaMemcpyAsync") for m in copies]
    return [(code.count("\n", 0, at) + 1, name) for at, name in sorted(found)]


def test_the_source_check_finds_raw_waits():
    checked = "x;\ncheck(cudaStreamSynchronize(s), \"cudaStreamSynchronize\");"
    assert raw_waits(checked) == [(2, "cudaStreamSynchronize")]
    assert raw_waits("cudaMemcpy(a, b, n, cudaMemcpyDeviceToHost);") == [(1, "cudaMemcpy")]
    assert raw_waits("cudaMemcpyAsync(a, b, n,\n cudaMemcpyDeviceToHost, s);") == [(1, "cudaMemcpyAsync")]
    assert raw_waits("cudaMemset(a, 0, n); (void)cudaFreeHost(p);") == [(1, "cudaMemset"), (1, "cudaFreeHost")]
    assert not raw_waits("// cudaStreamSynchronize(s)\n/* cudaFree(p) */ f(\"cudaMemcpy(a)\");")
    assert not raw_waits("cudaMemcpyAsync(a, b, n, cudaMemcpyDeviceToDevice, s); cudaMemsetAsync(a, 0, n, s);")
    assert not raw_waits("cudaFreeAsync(p, s);")


def test_blocking_cuda_functions_are_called_in_the_guard_only():
    files = [p for d in ("cuda/src", "include/mymyr/cuda", "python/src") for p in sorted((ROOT / d).rglob("*"))
             if p.suffix in (".cpp", ".hpp", ".cu", ".cuh", ".h", ".inl")]
    assert len(files) > 100
    guard = ROOT / "cuda/src/waits.cpp"
    assert {name for _, name in raw_waits(guard.read_text())} >= {"cudaStreamSynchronize", "cudaEventSynchronize"}
    found = [f"{p.relative_to(ROOT)}:{line}: {name}"
             for p in files if p != guard for line, name in raw_waits(p.read_text())]
    assert not found, "wait through mymyr/cuda/waits.hpp:\n" + "\n".join(found)


# what reads a device array on the host, whatever it is called on
READS = {"item", "cpu", "synchronize", "nonzero", "block_until_ready", "tolist"}
ANNOUNCED = re.compile(r"\b(host_wait|wait_scope|read_scope|to_numpy|_?host_array|to_device|first_upload)\(")
# what reads a JAX array on the host, in the modules that import JAX, also inside a function (the other modules convert
# host arrays with them); a function that asks whether its argument is a JAX array converts the others only
CONVERSIONS = {"np.asarray", "np.array", "np.ascontiguousarray"}
ASKS = re.compile(r"\bisinstance\([^()]*\bjax\.Array\)")
# Python functions that read NumPy arrays only, or whose .to() is one of mymyr's
NO_WAITS = {
    "_suite.py:_Split.__init__",
    "encoding/_spec.py:_roots",
    "encoding/_spec.py:pad_rows",
    "encoding/_suite.py:_states_of",
    "encoding/jax.py:_packed_words",
    "encoding/jax.py:_target_call.call",
    "rl/_rows.py:object_offsets",
    "rl/jax/_env.py:Env.__init__",
    "rl/jax/_inputs.py:JaxInputs.__init__",
    "rl/jax/_rows.py:_instances.upload",
    "rl/jax/_search.py:BatchSearch._batch",
    "rl/jax/_search.py:BatchSearch._placed",
    "rl/jax/_search.py:BatchSearch.init.of_part",
    "rl/jax/_search.py:_halves",
    "rl/_match.py:DeviceGoalTemplates.to",
    "rl/gym/_env.py:Env._index",
    "rl/gym/_vector.py:VectorEnv._capture",
    "rl/gym/_vector.py:VectorEnv._final_infos",
}


def python_waits(source):
    """(line, function, call) of the calls in a Python source that may wait for a device, in functions that announce
    nothing: reads (READS), NumPy's conversions in a module that imports JAX (CONVERSIONS), the copies of torch to a
    named device, and torch's CUDA graph captures."""
    found = []
    of_jax = re.search(r"^\s*(import|from) jax\b", source, re.M) is not None

    def waits(call, function):
        name = call.func.attr
        if of_jax and ast.get_source_segment(source, call.func) in CONVERSIONS:
            return not ASKS.search(function)
        arguments = [ast.get_source_segment(source, a) for a in call.args]
        to_device = any(k.arg == "device" for k in call.keywords)
        if name in ("tensor", "as_tensor"):
            return to_device
        if name == "to":
            return to_device or any("device" in a or "cuda" in a for a in arguments)
        return name in READS or name in ("new_tensor", "cuda") or (
            name == "graph" and ast.get_source_segment(source, call.func) == "torch.cuda.graph")

    def visit(node, function):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            function = [*function, node]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            inner = [f for f in function if isinstance(f, ast.FunctionDef)]
            text = ast.get_source_segment(source, inner[-1]) if inner else ""
            if waits(node, text) and not ANNOUNCED.search(text):
                found.append((node.lineno, ".".join(f.name for f in function), f".{node.func.attr}()"))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(ast.parse(source), [])
    return found


def test_the_source_check_finds_the_waits_of_python_code():
    checked = """
def read(x):
    return x.sum().item()

class Env:
    def move(self, x, d):
        a = torch.as_tensor(x, device=d), torch.tensor(3, device=d), x.new_tensor([1]), x.cuda()
        return x.to(self.device), x.to(device=d, dtype=int), x.to("cuda")

    def capture(self):
        with torch.cuda.graph(self.graph):
            pass

def announced(x):
    host_wait("f", "x", x)
    return x.cpu()

def device_only(x):
    return x.to(torch.int64), torch.as_tensor(x), networkx.graph(x)
"""
    assert [(line, where) for line, where, _ in python_waits(checked)] == [
        (3, "read"), *[(7, "Env.move")] * 4, *[(8, "Env.move")] * 3, (11, "Env.capture")]
    converted = """
def words(x):
    return np.ascontiguousarray(np.asarray(x), dtype=np.uint32)

def ids(x):
    return x if isinstance(x, jax.Array) else jnp.asarray(np.asarray(x))

def announced(x):
    return np.asarray(to_numpy("f", "x", x)), np.array(host_array(x, "x"))
"""
    assert [(line, where) for line, where, _ in python_waits("import jax" + converted)] == [(3, "words")] * 2
    assert not python_waits("import numpy" + converted)
    inside = converted + """
def tables(x):
    if x is None:
        import jax.numpy as jnp
"""
    assert [(line, where) for line, where, _ in python_waits(inside)] == [(3, "words")] * 2


def test_the_waits_of_python_code_are_announced():
    found = []
    for path in sorted((ROOT / "python/mymyr").rglob("*.py")):
        source = path.read_text()
        if "torch" in source or "jax" in source:
            name = path.relative_to(ROOT / "python/mymyr")
            found += [f"{name}:{where} (line {line}): {call}" for line, where, call in python_waits(source)
                      if f"{name}:{where}" not in NO_WAITS]
    assert not found, "announce with mymyr._waits, or list the function in NO_WAITS:\n" + "\n".join(found)


# ------------------------------------------------------------------------------------------------ without a device


def test_a_warning_names_the_line_outside_of_mymyr_and_the_frameworks():
    """It passes over the frames of mymyr, torch and JAX, and not over those of a package whose directory only begins
    like theirs (mymyr_agents, torch_geometric, jaxrl)."""
    from mymyr import _waits

    def function(path):
        code = {}
        exec(compile("def call(f, *args):\n    f(*args)\n", str(path), "exec"), code)
        return code["call"]

    for name in ("mymyr", "torch", "jax"):
        if name not in sys.modules:
            continue
        package = pathlib.Path(sys.modules[name].__file__).parent
        inside, beside = package / "inside.py", package.with_name(f"{name}_agents") / "train.py"
        for path, expected in ((beside, str(beside)), (inside, __file__)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                function(path)(function(inside), _waits._warn, "a wait")
            assert [w.filename for w in caught] == [expected]


def test_torch_true_without_a_device_sets_mymyrs_mode_only(monkeypatch):
    torch = pytest.importorskip("torch")
    try:
        from mymyr import cuda
    except ImportError:
        pytest.skip("mymyr was built without the CUDA backend")

    def no_device(*args):
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", no_device)
    monkeypatch.setattr(torch.cuda, "set_sync_debug_mode", no_device)
    with cuda.sync_debug_mode("error", torch=True):
        assert cuda._impl._sync_mode() == 2
    assert cuda._impl._sync_mode() == 0


# ------------------------------------------------------------------------------------------------ on a device


def gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    try:
        from mymyr import cuda
    except ImportError:
        pytest.skip("mymyr was built without the CUDA backend")
    if not cuda.available():
        pytest.skip("mymyr sees no CUDA device")
    return torch.device("cuda", 0)


class Case:
    """A task, a table of it, a suite of the table and another domain, and device rows of the task's initial state."""

    def __init__(self):
        import torch
        from mymyr import cuda

        self.device = gpu()
        self.ctx = cuda.Context(0, max_bytes=2 << 30)
        self.task = mymyr.Task.from_pddl(GRIPPER / "domain.pddl", GRIPPER / "p01.pddl")
        self.table = rl.TaskTable([self.task])
        self.host = self.task.encode([self.task.initial_state] * 4)
        self.rows = torch.as_tensor(self.host.view(np.int64)).to(self.device)
        self.ids = torch.zeros(4, dtype=torch.int32, device=self.device)
        self.states = [self.task.initial_state]
        self.other = text_task("blocks__probBLOCKS-8-0")
        self.suite = rl.TaskSuite([self.table, rl.TaskTable([self.other])])
        self.suite_ids = torch.tensor([1, 0], dtype=torch.int32, device=self.device)
        rows = np.zeros((2, self.suite.words), np.uint64)
        for row, task in zip(rows, (self.other, self.task), strict=True):
            words = task.encode([task.initial_state])[0]
            row[:len(words)] = words
        self.suite_rows = torch.as_tensor(rows.view(np.int64)).to(self.device)

    def jax(self, array):
        """The values of ``array`` as a JAX array on the GPU (uint32 halves for words)."""
        jax = pytest.importorskip("jax")
        try:
            device = jax.devices("gpu")[0]
        except RuntimeError:
            pytest.skip("JAX sees no GPU (set JAX_PLATFORMS=cuda,cpu)")
        array = np.asarray(array.cpu() if hasattr(array, "cpu") else array)
        return jax.device_put(array.view(np.uint32) if array.dtype.itemsize == 8 else array, device)


@pytest.fixture(scope="module")
def case():
    gpu()
    return Case()


@pytest.fixture(autouse=True)
def no_waits_of_collected_objects():
    with no_garbage_collection():
        yield


def general_env(c):
    from mymyr.rl.torch import BatchedEnv

    return BatchedEnv(c.table, 4, device=c.device, path="general", ctx=c.ctx)


def expand_into(c, **options):
    import torch

    out = dict(succ=torch.zeros((256, c.rows.shape[1]), dtype=torch.int64, device=c.device),
               schema=torch.zeros(256, dtype=torch.int32, device=c.device))
    return rl.expand_into(c.table, c.rows, c.ids, **out, ctx=c.ctx, **options)


def other_parse(c):
    """The map of the rows into another parse of the task."""
    twin = mymyr.Task.from_pddl(GRIPPER / "domain.pddl", GRIPPER / "p01.pddl", atoms="dense")
    return mymyr.SlotMap(c.task, twin)


def arena(c):
    from mymyr import cuda

    return cuda.StateArena(c.ctx, c.host.shape[1])


def with_cuda(name):
    def make(c, *args, **kwargs):
        from mymyr import cuda

        return getattr(cuda, name)(*args, **kwargs)
    return make


def encoder(c, **options):
    return encoding.FlatRelationEncoder(c.table, **options)


def env_of(c, **options):
    """Environments whose calls do not wait."""
    from mymyr.rl.torch import BatchedEnv

    return BatchedEnv(c.table, 4, device=c.device, ctx=c.ctx, **options)


def env_with_goals(c):
    env = env_of(c, goals=True)
    return env, env.goal_pos.cpu(), env.goal_neg.cpu()


def cpu_env(c):
    from mymyr.rl.torch import BatchedEnv

    return BatchedEnv(c.table, 4, device="cpu")


def cpu_jax_env(c, **options):
    c.jax(c.ids)
    import mymyr.rl.jax as rj

    env = rj.Env(c.table, device="cpu", **options)
    return env, env.reset(None, np.zeros(4, np.int32))[0]


def default_jax(array):
    """The values of ``array`` as JAX makes an array of them: on the GPU, uncommitted."""
    import jax.numpy as jnp

    return jnp.asarray(array.cpu().numpy() if hasattr(array, "cpu") else array)


def saved_on_the_gpu(c):
    """A JAX environment on the CPU and a state of it whose arrays are on the GPU."""
    env, state = cpu_jax_env(c)
    import jax.numpy as jnp

    return env, {name: value if name == "layout" else jnp.asarray(np.asarray(value))
                 for name, value in env.state_dict(state).items()}


def on_the_suite(c, name, ids):
    from mymyr import cuda

    starts = [c.other.initial_state, c.task.initial_state] if name == "multi_iw" else c.suite_rows
    return getattr(cuda, name)(c.suite, starts, task_ids=ids, ctx=c.ctx)


def jax_batch(c):
    rows, ids = c.jax(c.host), c.jax(c.ids)  # skips the test without JAX
    import mymyr.encoding.jax as ej

    return ej.encode(encoder(c), rows, ids, capacities=dict(CAPS, graphs=4))


def numpy_jax_batch(c):
    """The batch of the rows that JAX encoded, copied to NumPy arrays."""
    batch = jax_batch(c)
    import jax

    return jax.device_get(batch)


def cpu_jax_rows(c):
    """The rows as JAX halves committed to host memory, and an encoder of them."""
    c.jax(c.ids)
    import jax

    return jax.device_put(c.host.view(np.uint32), jax.devices("cpu")[0]), encoder(c)


def jax_encode(e, *args, **options):
    import mymyr.encoding.jax as ej

    return ej.encode(e, *args, **options)


def on_a_cpu_default(call):
    """``call`` while JAX's default device is the CPU."""
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        return call()


def sequence_encoder(c):
    """The rows as JAX halves committed to host memory, an encoder of a definition with a sequence input, the sequence
    as a RowRing on the GPU, and an environment on the CPU with this observation."""
    rows, _ = cpu_jax_rows(c)
    import mymyr.rl.jax as rj

    spec = encoding.EncodingSpec()
    events = spec.input.rows("events", keep_last=2)
    spec.entities("moment", events, fields={"dt": events.field("dt")})
    count, head, dt = np.full(4, 2, np.int32), np.array([0, 1, 1, 0], np.int32), np.arange(8, dtype=np.int32)
    ring = encoding.RowRing(default_jax(count), default_jax(head), dt=default_jax(dt.reshape(4, 2)))
    e = encoding.FlatRelationEncoder(c.table, spec=spec)
    env = rj.Env(c.table, device="cpu", observation=e, obs_inputs={events: rl.ExternalInput()},
                     obs_capacities=dict(CAPS, collections=RING_CAPS["collections"]))
    return rows, e, {"events": ring}, env


RING_CAPS = dict(BATCH_CAPS, collections={"moment": 16})


def recorded_jax_encoder(c):
    """An encoder after the encodes of actions in which XLA records its command buffers, whose waits are counted."""
    e = encoder(c)
    for _ in range(4):
        jax_encode(e, c.jax(c.host), c.jax(c.ids), actions=True)
    return e


def jax_expand(c, *args, **options):
    import mymyr.rl.jax as rj

    return rj.expand_flat(c.table, *args, **options)


def host_jax_batch(c):
    """A batch in host memory as JAX arrays, encoded with its actions, and its action entities."""
    c.jax(c.ids)
    e = encoder(c, targets=("action",))
    return e.encode(c.host, np.zeros(4, np.int32), actions=True, framework="jax"), encoding.action_entities(
        e.encode(c.host, np.zeros(4, np.int32), actions=True))


def each_time(c):
    """An iterable that gives the batch of the rows, on the device, at every pass over it."""
    batch = encoder(c).encode(c.rows, c.ids)

    class Batches:
        def __iter__(self):
            yield batch

    return Batches()


def constant_goals(c):
    """Row goals whose constant literals are a host array."""
    goals = encoding.goal_masks(c.table, [[]] * 4, np.zeros(4, np.int32), instance_constants=True)
    import torch

    words = tuple(torch.as_tensor(np.asarray(m).view(np.int64)).to(c.device) for m in goals)
    return encoding.GoalMasks(*words, *[None] * (4 - len(words)), None,
                              constants=np.zeros((4, 1, 3 + c.table.label_width), np.int32) - 1)


# the call's name in the refusal, with a remark after a slash -> (the objects it needs, the call)
WAITING = {
    "Context.synchronize": (None, lambda c, _: c.ctx.synchronize()),
    "Context.usage": (None, lambda c, _: c.ctx.usage()),
    "Context.trim": (None, lambda c, _: c.ctx.trim()),
    "DeviceTask.download": (lambda c: with_cuda("DeviceTask")(c, c.task, ctx=c.ctx), lambda c, t: t.download()),
    "DeviceTask.validate": (lambda c: with_cuda("DeviceTask")(c, c.task, ctx=c.ctx), lambda c, t: t.validate()),
    "StateArena.append": (arena, lambda c, a: a.append(c.host)),
    "StateArena.wait": (arena, lambda c, a: (a.append(c.rows), a.sync(), a.wait())),
    "to_memory": (None, lambda c, _: with_cuda("to_memory")(c, c.host, "device", ctx=c.ctx)),
    "rl.expand": (None, lambda c, _: rl.expand(c.table, c.rows, c.ids, ctx=c.ctx)),
    "rl.expand_into": (None, lambda c, _: expand_into(c)),
    "DeviceExpansion.counts": (lambda c: rl.expand(c.table, c.rows, c.ids, ctx=c.ctx), lambda c, e: e.counts),
    "DeviceExpansion.pad": (lambda c: rl.expand(c.table, c.rows, c.ids, ctx=c.ctx), lambda c, e: e.pad(4)),
    "DeviceExpansion.action": (lambda c: rl.expand(c.table, c.rows, c.ids, ctx=c.ctx), lambda c, e: e.action(0)),
    "DeviceExpansion.actions": (lambda c: rl.expand(c.table, c.rows, c.ids, ctx=c.ctx), lambda c, e: e.actions(0)),
    "rl.applicable_schemas": (None, lambda c, _: rl.applicable_schemas(c.table, c.rows, c.ids)),
    "translate": (other_parse, lambda c, slots: slots.translate(c.rows)),
    "Env.step": (general_env, lambda c, env: env.step()),
    "Env.refresh": (general_env, lambda c, env: env.refresh()),
    "Env.check_errors": (general_env, lambda c, env: env.check_errors()),
    "encode without capacities": (encoder, lambda c, e: e.encode(c.rows, c.ids)),
    "encode without capacities / JAX": (encoder, lambda c, e: jax_encode(e, c.jax(c.host), c.jax(c.ids))),
    "encode without capacities / JAX actions": (
        recorded_jax_encoder, lambda c, e: jax_encode(e, c.jax(c.host), c.jax(c.ids), actions=True)),
    "DeviceFlatBatch.sizes": (lambda c: encoder(c).encode(c.rows, c.ids, capacities=BATCH_CAPS), lambda c, b: b.sizes),
    "DeviceFlatBatch.as_dict": (lambda c: encoder(c).encode(c.rows, c.ids), lambda c, b: b.as_dict("numpy")),
    "DeviceHGraphView": (lambda c: encoder(c, layout="relation").encode(c.rows, c.ids, capacities=BATCH_CAPS),
                         lambda c, b: encoding.hgraph(b)),
    "collate without capacities": (lambda c: encoding.DeviceCollator([encoder(c).encode(c.rows, c.ids)] * 2),
                                   lambda c, collator: collator.encode()),
    "object_entities": (lambda c: encoder(c).encode(c.rows, c.ids), lambda c, b: encoding.object_entities(b)),
    "action_entities": (lambda c: encoder(c, targets=("action",)).encode(c.rows, c.ids, actions=True),
                        lambda c, b: encoding.action_entities(b)),
    "literal_text": (None, lambda c, _: encoding.literal_text(c.table, c.ids)),
    "brfs": (None, lambda c, _: with_cuda("brfs")(c, c.task, ctx=c.ctx, max_states=500)),
    "BrfsResult.plan_to": (lambda c: with_cuda("brfs")(c, c.task, ctx=c.ctx, max_states=500),
                           lambda c, r: r.plan_to(3)),
    "multi_iw": (None, lambda c, _: with_cuda("multi_iw")(c, c.task, c.states, ctx=c.ctx, max_width=1)),
    "batched_iw1": (None, lambda c, _: with_cuda("batched_iw1")(c, c.task, c.rows, ctx=c.ctx)),
    "liw": (None, lambda c, _: with_cuda("liw")(c, c.task, c.states, ctx=c.ctx, landmarks=None)),
    "rollouts": (None, lambda c, _: with_cuda("rollouts")(c, c.task, [1, 2], ctx=c.ctx, max_width=1)),
    "astar": (None, lambda c, _: with_cuda("astar")(c, c.task, ctx=c.ctx, max_states=500)),
    "gbfs": (None, lambda c, _: with_cuda("gbfs")(c, c.task, ctx=c.ctx, max_states=500)),
    "state_space": (None, lambda c, _: with_cuda("state_space")(c, c.task, ctx=c.ctx)),
    "state_spaces": (None, lambda c, _: with_cuda("state_spaces")(c, c.table, ctx=c.ctx)),
    "DeviceStateSpace.to_host": (lambda c: with_cuda("state_space")(c, c.task, ctx=c.ctx), lambda c, s: s.to_host()),
    "DeviceStateSpace.state": (lambda c: with_cuda("state_space")(c, c.task, ctx=c.ctx), lambda c, s: s.state(1)),
    "a host operation": (lambda c: with_cuda("to_memory")(c, c.host, "pinned", ctx=c.ctx),
                         lambda c, pinned: rl.is_goal(c.table, pinned)),
    "rl.goal_masks / JAX ids for tensors": (
        lambda c: c.jax(c.ids), lambda c, ids: rl.goal_masks(c.table, ids, "torch")),
    "a host operation / JAX ids for a host batch": (
        host_jax_batch, lambda c, b: encoding.action_of_target(b[0], default_jax(c.ids))),
    "a host operation / JAX ids for an encoding in host memory": (
        cpu_jax_rows, lambda c, r: jax_encode(r[1], r[0], default_jax(c.ids), capacities=BATCH_CAPS)),
    "a host operation / JAX ids for an expansion in host memory": (
        cpu_jax_rows, lambda c, r: jax_expand(c, r[0], default_jax(c.ids), capacity=99)),
    "a host operation / a ring for an encoding in host memory": (
        sequence_encoder, lambda c, r: jax_encode(r[1], r[0], inputs=r[2], capacities=RING_CAPS)),
    # (the arrays that place the call are on JAX's default device already, or there are none)
    "a host operation / JAX ids for an encoding on the default device, the CPU": (
        cpu_jax_rows, lambda c, r: (ids := default_jax(c.ids), on_a_cpu_default(
            lambda: jax_encode(r[1], r[0], ids, capacities=BATCH_CAPS)))),
    "a host operation / JAX ids for an expansion on the default device, the CPU": (
        cpu_jax_rows, lambda c, r: (ids := default_jax(c.ids), on_a_cpu_default(
            lambda: jax_expand(c, r[0], ids, capacity=99)))),
    "a host operation / JAX ids for NumPy rows on the default device, the CPU": (
        cpu_jax_rows, lambda c, r: (ids := default_jax(c.ids), on_a_cpu_default(
            lambda: jax_encode(r[1], c.host, ids, capacities=BATCH_CAPS)))),
    # the arrays of torch and JAX that mymyr reads for a call
    "rl.decode": (None, lambda c, _: rl.decode(c.table, c.rows, c.ids)),
    "rl.decode / ids": (None, lambda c, _: rl.decode(c.table, c.host, c.ids)),
    "rl.decode / JAX ids": (lambda c: c.jax(c.ids), lambda c, ids: rl.decode(c.table, c.host, ids)),
    "rl.decode / a task": (None, lambda c, _: rl.decode(c.task, c.rows)),
    "rl.jax.as_words": (lambda c: c.jax(c.host), lambda c, x: __import__("mymyr.rl.jax").rl.jax.as_words(x)),
    "multi_iw / a suite": (None, lambda c, _: on_the_suite(c, "multi_iw", [1, 0])),
    "multi_iw / a suite, ids": (None, lambda c, _: on_the_suite(c, "multi_iw", c.suite_ids)),
    "multi_iw / a suite, JAX ids": (lambda c: c.jax(c.suite_ids), lambda c, ids: on_the_suite(c, "multi_iw", ids)),
    "batched_iw1 / a suite": (None, lambda c, _: on_the_suite(c, "batched_iw1", c.suite_ids)),
    "a relation's or a node set's counts() or decode()": (
        lambda c: encoder(c).encode(c.rows, c.ids, capacities=BATCH_CAPS),
        lambda c, b: b.relation(encoder(c).relation_names[0]).counts()),
    "a relation's or a node set's counts() or decode() / JAX": (
        jax_batch, lambda c, b: b.relation(encoder(c).relation_names[0]).counts()),
    # (the four graphs together have more entities than one may have)
    "encoding.wl.stable": (lambda c: encoder(c).encode(c.rows, c.ids),
                           lambda c, b: wl.stable(b, 2, max_entities=len(b.entity_role) // 4)),
    "encoding.wl.refine / JAX": (lambda c: jax_encode(encoder(c), c.jax(c.host), c.jax(c.ids)),
                                 lambda c, b: wl.refine(b, 1, 2, max_entities=len(b.entity_role) // 4)),
    "encoding.wl.hierarchy": (lambda c: encoder(c).encode(c.rows, c.ids), lambda c, b: wl.hierarchy(b)),
    "encoding.wl.hierarchy / with capacities": (
        lambda c: encoder(c).encode(c.rows, c.ids, capacities=BATCH_CAPS), lambda c, b: wl.hierarchy([b])),
    "encoding.wl.hierarchy / JAX": (jax_batch, lambda c, b: wl.hierarchy(b)),
    "encoding.wl.hierarchy / a JAX batch in NumPy": (numpy_jax_batch, lambda c, b: wl.hierarchy(b)),
    "encoding.wl.hierarchy / batches made on the way": (each_time, lambda c, b: wl.hierarchy(b)),
    "encoding.wl.hierarchy / labels": (
        lambda c: encoder(c).encode(c.host), lambda c, b: wl.hierarchy(b, c.ids)),
    "encoding.wl.conflicts": (None, lambda c, _: wl.conflicts(c.ids + 1, np.arange(4))),
    "encoding.wl.conflicts / JAX labels": (lambda c: c.jax(c.ids), lambda c, ids: wl.conflicts(np.arange(4), ids)),
    # the device arrays that an environment on the CPU takes
    "BatchedEnv.reset / CUDA ids for the CPU": (cpu_env, lambda c, env: env.reset(task_ids=c.ids)),
    "BatchedEnv.step / CUDA actions for the CPU": (cpu_env, lambda c, env: env.step(c.ids)),
    "Env.reset / JAX ids for the CPU": (cpu_jax_env, lambda c, e: e[0].reset(None, default_jax(c.ids))),
    "Env.reset_where / a JAX mask for the CPU": (
        cpu_jax_env, lambda c, e: e[0].reset_where(e[1], default_jax(c.ids) == 0)),
    "Env.step / JAX actions for the CPU": (cpu_jax_env, lambda c, e: e[0].step(0, e[1], default_jax(c.ids))),
    "BatchedEnv.set_instance_weights / CUDA weights for the CPU": (
        cpu_env, lambda c, env: env.set_instance_weights(c.ids[:1] + 1)),
    "CpuEnvPool.set_instance_weights": (lambda c: rl.CpuEnvPool(c.table, 2),
                                        lambda c, pool: pool.set_instance_weights(c.ids[:1] + 1)),
    "Env.instance_thresholds / JAX weights for the CPU": (
        cpu_jax_env, lambda c, e: e[0].instance_thresholds(default_jax(c.ids[:1] + 1))),
    "Env.random_actions / a JAX key for the CPU": (
        cpu_jax_env, lambda c, e: e[0].random_actions(__import__("jax").random.key(0), e[1])),
    "BatchedEnv.restore / a CUDA index for the CPU": (
        cpu_env, lambda c, env: env.restore(env.snapshot(), index=c.ids)),
    "BatchedEnv.load_state_dict / a state on a device for the CPU": (
        lambda c: (cpu_env(c), env_of(c).state_dict()), lambda c, e: e[0].load_state_dict(e[1])),
    "Env.restore / a JAX index for the CPU": (
        cpu_jax_env, lambda c, e: e[0].restore(e[1], e[1], index=default_jax(c.ids))),
    "Env.rollout / JAX ids for the CPU": (
        cpu_jax_env, lambda c, e: e[0].rollout(0, e[1], 2, next_task_ids=default_jax(c.ids))),
    "Env.load_state_dict / JAX arrays for the CPU": (saved_on_the_gpu, lambda c, e: e[0].load_state_dict(e[1])),
    "Env.expand / JAX ids for the CPU": (cpu_jax_env, lambda c, e: e[0].expand(e[1].states, 8, default_jax(c.ids))),
    "Env.expand_flat / JAX ids for the CPU": (
        cpu_jax_env, lambda c, e: e[0].expand_flat(e[1].states, 99, default_jax(c.ids))),
    "Env.encode / JAX ids for the CPU": (
        lambda c: cpu_jax_env(c, observation=encoder(c), obs_capacities=CAPS, obs_actions=True),
        lambda c, e: e[0].encode(e[1].states, default_jax(c.ids))),
    "Env.encode / a ring for the CPU": (
        sequence_encoder, lambda c, r: r[3].encode(r[0], np.zeros(4, np.int32), inputs=r[2])),
    # the host values that a call on a device takes
    "BatchedEnv.reset / task_ids": (env_of, lambda c, env: env.reset(task_ids=[0] * 4)),
    "BatchedEnv.reset / mask": (env_of, lambda c, env: env.reset(c.rows.cpu()[:, 0] == 0)),
    "BatchedEnv.reset / goals": (env_with_goals, lambda c, e: e[0].reset(goal_pos=e[1], goal_neg=e[2])),
    "BatchedEnv.step / actions": (env_of, lambda c, env: env.step(np.zeros(4, np.int64))),
    "BatchedEnv.step / next_task_ids": (env_of, lambda c, env: env.step(next_task_ids=[0] * 4)),
    "BatchedEnv.set_instance_weights": (env_of, lambda c, env: env.set_instance_weights([1.0])),
    "BatchedEnv.clear_visited": (lambda c: env_of(c, track_visited=True, max_steps=4),
                                 lambda c, env: env.clear_visited(c.rows.cpu()[:, 0] == 0)),
    "BatchedEnv.restore": (env_of, lambda c, env: env.restore(env.snapshot(), index=[0, 0, 1, 3])),
    "BatchedEnv.restore / mask": (env_of, lambda c, env: env.restore(env.snapshot(), mask=c.rows.cpu()[:, 0] == 0)),
    "BatchedEnv.load_state_dict": (lambda c: (env_of(c), cpu_env(c).state_dict()),
                                   lambda c, e: e[0].load_state_dict(e[1])),
    "BatchedEnv.capture": (env_of, lambda c, env: env.capture(2)),
    "BatchedEnv.rollout": (lambda c: env_of(c, observation=encoder(c)),
                           lambda c, env: env.rollout(2, record_obs=False, bootstrap=lambda env, obs: obs.count)),
    "BatchedEnv.rollout / next_task_ids": (env_of, lambda c, env: env.rollout(2, next_task_ids=[0] * 4)),
    "Rollout.observed": (lambda c: env_of(c).rollout(2), lambda c, out: out.observed([0, -1])),
    "InstanceSampler.sample": (None, lambda c, _: rl.InstanceSampler(3).sample(np.zeros(2, np.uint32), c.ids, c.ids)),
    "StateRows": (None, lambda c, _: datasets.StateRows(c.rows, [0] * 4)),
    "StateRows.take": (lambda c: datasets.StateRows(c.rows), lambda c, rows: rows.take([2, 1])),
    "horizon_of_space": (lambda c: with_cuda("state_space")(c, c.task, ctx=c.ctx, labels=True),
                         lambda c, space: encoding.horizon_of_space(space, [0, 1])),
    "encode / constant literals": (constant_goals, lambda c, goals: encoder(c).encode(
        c.rows, c.ids, goals=goals, capacities=BATCH_CAPS)),
}


@pytest.mark.parametrize("name", WAITING)
def test_a_waiting_call_is_refused_by_name_and_can_be_repeated(case, name):
    from mymyr import cuda

    make, call = WAITING[name]
    name = name.split(" / ")[0]
    objects = None if make is None else make(case)
    call(case, objects)  # the first use of a table or an encoder uploads it
    before = cuda.sync_count()
    for _ in range(2):
        with pytest.raises(RuntimeError, match=rf"^mymyr: {re.escape(name)} waits for the device( \(|$)"):
            with cuda.sync_debug_mode("error"):
                call(case, objects)
    assert cuda.sync_count() == before, "a refused call has waited"
    call(case, objects)
    # (Context.usage waits only for releases that are under way, but is refused at every call)
    assert cuda.sync_count() > before or name == "Context.usage"


@pytest.mark.parametrize("jit", [False, True])
def test_a_jax_expansion_that_waits_is_refused(case, jit):
    """The error is one of JAX, which runs the call, with the message of the refusal."""
    rows, ids = case.jax(case.suite_rows), case.jax(case.suite_ids)
    import jax
    import mymyr.rl.jax as rj
    from mymyr import cuda

    def expand(rows, ids):
        return rj.expand_flat(case.suite, rows, ids, capacity=200)

    assert "several domains" in rj.expand_unsupported(case.suite, 2)
    run = jax.jit(expand) if jit else expand
    expected = jax.device_get(run(rows, ids))
    before = cuda.sync_count()
    with pytest.raises(Exception, match="mymyr: expand_flat waits for the device"), cuda.sync_debug_mode("error"):
        jax.block_until_ready(run(rows, ids))
    assert cuda.sync_count() == before
    again = run(rows, ids)
    assert cuda.sync_count() > before
    for x, y in zip(jax.tree_util.tree_leaves(expected), jax.tree_util.tree_leaves(again), strict=True):
        np.testing.assert_array_equal(x, y)


def test_the_host_values_of_a_call_change_nothing_when_they_are_refused(case):
    import torch
    from mymyr import cuda

    env = env_of(case, seed=5)
    env.step()
    states, steps, draws = env.states.clone(), env.steps.clone(), env.draws.clone()
    for call in (lambda: env.step([0] * 4), lambda: env.reset(task_ids=[0] * 4), lambda: env.capture(1),
                 lambda: env.rollout(2, next_task_ids=[0] * 4)):
        with pytest.raises(RuntimeError, match="waits for the device"), cuda.sync_debug_mode("error"):
            call()
        assert torch.equal(env.states, states) and torch.equal(env.steps, steps) and torch.equal(env.draws, draws)
    # Python numbers are written on the device, and arrays of the device are read there
    ids = torch.zeros(4, dtype=torch.int64, device=case.device)
    with no_host_waits():
        env.step(ids)
        env.reset(task_ids=ids)
        rl.InstanceSampler(3).sample(7, ids, 0)


@pytest.mark.needs_gil
def test_the_first_step_of_a_planning_environment_captures_it(case):
    pytest.importorskip("torchrl")
    import torch
    from mymyr import cuda
    from mymyr.rl.torch import PlanningEnv
    from tensordict import TensorDict

    env, other = (PlanningEnv(case.table, 4, device=case.device, ctx=case.ctx, seed=2) for _ in range(2))
    a, b = env.rand_action(env.reset()), other.rand_action(other.reset())
    with pytest.raises(RuntimeError, match="mymyr: PlanningEnv.step waits for the device"), \
            cuda.sync_debug_mode("error"):
        env.step(a)
    first, expected = env.step(a)["next"], other.step(b)["next"]
    assert all(torch.equal(first[key], expected[key]) for key in ("state", "steps", "reward", "done")
               if key in expected.keys())
    on_host = TensorDict({"action": a["action"].cpu()}, batch_size=[4])
    before = cuda.sync_count()
    env.step(a)  # a replay
    assert cuda.sync_count() == before
    env._step(on_host)
    assert cuda.sync_count() == before + 1


def test_a_refused_step_leaves_the_environments_unchanged(case):
    from mymyr import cuda

    env, other = general_env(case), general_env(case)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="Env.step"), cuda.sync_debug_mode("error"):
            env.step()
        a, b = env.step(), other.step()
        for x, y in zip(a, b, strict=True):
            if x is not None:
                assert bool((x == y).all())


def test_a_step_or_rollout_with_exact_observations_is_refused_before_it_steps(case):
    import torch
    from mymyr import cuda
    from mymyr.rl.torch import BatchedEnv

    env = BatchedEnv(case.table, 4, device=case.device, observation=encoder(case), ctx=case.ctx)
    states, draws = env.states.clone(), env.draws.clone()
    # (the rollout encodes the observation after its last step only)
    for name, call in (("step", env.step),
                       ("rollout", lambda: env.rollout(2, record_obs=False, bootstrap=lambda env, obs: obs.count))):
        with pytest.raises(RuntimeError, match=f"BatchedEnv.{name} waits for the device"), \
                cuda.sync_debug_mode("error"):
            call()
        assert torch.equal(env.states, states) and torch.equal(env.draws, draws)
    assert env.step().obs.num_graphs == 4
    with no_host_waits():  # nothing reads an observation
        env.rollout(2, record_obs=False)


def test_known_calls_wait_once(case):
    from mymyr import cuda

    e = encoder(case)
    e.encode(case.rows, case.ids)
    space = cuda.state_space(case.task, ctx=case.ctx)
    bounded = e.encode(case.rows, case.ids, capacities=BATCH_CAPS)
    for call in (lambda: e.encode(case.rows, case.ids), lambda: space.state(0), lambda: bounded.sizes):
        before = cuda.sync_count()
        call()
        assert cuda.sync_count() == before + 1


# ------------------------------------------------------------------------------------------------ the modes


def test_warnings_name_the_line_that_called_mymyr(case):
    from mymyr import cuda

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        with cuda.sync_debug_mode("warn"):
            for _ in range(3):
                case.ctx.synchronize()
            encoder(case).encode(case.rows, case.ids)
            rl.expand(case.table, case.rows, case.ids)
    messages = [str(w.message) for w in caught]
    assert len(messages) == 3, messages  # once per line
    for w, name in zip(caught, ("Context.synchronize", "encode without capacities", "rl.expand")):
        assert w.category is RuntimeWarning and str(w.message).startswith(f"mymyr: {name} waits for the device")
        assert w.filename == __file__

    # a filter that makes it an error refuses the wait
    before = cuda.sync_count()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning, match="Context.synchronize"), cuda.sync_debug_mode("warn"):
            case.ctx.synchronize()
    assert cuda.sync_count() == before
    case.ctx.synchronize()


def test_a_call_that_reads_device_arrays_is_reported_once(case):
    """Whatever calls of mymyr it makes itself."""
    rows, e = cpu_jax_rows(case)
    env, state = cpu_jax_env(case, observation=e, obs_capacities=CAPS, obs_actions=True)
    import mymyr.rl.jax as rj
    from mymyr import cuda

    ids = default_jax(case.ids)
    exact, bounded, in_numpy = e.encode(case.rows, case.ids), jax_batch(case), numpy_jax_batch(case)
    suite = encoding.SuiteEncoder(case.suite).encode(case.suite_rows, case.suite_ids)
    calls = {
        "encoding.wl.hierarchy": (lambda: wl.hierarchy(exact, case.ids), lambda: wl.hierarchy([exact, bounded], k=3),
                                  lambda: wl.hierarchy(suite, {0: case.ids[:1], 1: case.ids[:1]}),
                                  lambda: wl.hierarchy([suite, suite]), lambda: wl.hierarchy(in_numpy)),
        "encoding.wl.conflicts": (lambda: wl.conflicts(wl.stable(exact).graph, case.ids),
                                  lambda: wl.conflicts(wl.stable(bounded).graph, ids)),
        "a host operation": (lambda: jax_expand(case, rows, ids, capacity=99),
                             lambda: rj.expand(case.table, rows, 8, ids, capacity=99),
                             lambda: jax_encode(e, rows, ids, actions=True, capacities=BATCH_CAPS),
                             lambda: jax_encode(e, rows, ids, actions=True),
                             lambda: rl.is_goal(case.table, rows, ids),
                             lambda: rl.numeric_values(case.table, rows, ids),
                             lambda: on_a_cpu_default(lambda: rl.goal_masks(case.table, ids)),
                             lambda: rj.EpisodeStats(1).update(env.step(0, state)[-1])),
        "Env.expand": (lambda: env.expand(state.states, 8, ids), lambda: env.expand(state.states, 8, ids, capacity=99)),
        "Env.expand_flat": (lambda: env.expand_flat(state.states, 99, ids),),
        "Env.encode": (lambda: env.encode(state.states, ids),),
        "Env.step": (lambda: env.step(0, state._replace(task_ids=ids)),),
        "Env.rollout": (lambda: env.rollout(0, state._replace(task_ids=ids), 2, final=True),),
    }
    for name, own in calls.items():
        for k, call in enumerate(own):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with cuda.sync_debug_mode("warn"):
                    call()
            assert [str(w.message).split(" waits for")[0] for w in caught] == [f"mymyr: {name}"], (name, k)
            assert caught[0].filename == __file__


def test_an_iterable_of_batches_reports_its_own_waits(case):
    """The waits of its code are reported under their names, whether the labels are on the device or not."""
    import torch
    from mymyr import cuda

    e = encoder(case)

    class Encoded:
        passes = 0

        def __iter__(self):
            self.passes += 1
            yield e.encode(case.rows, case.ids)

    wl.hierarchy(Encoded(), k=1)
    reported = []
    for labels in (np.arange(4), torch.arange(4, device=case.device)):
        batches = Encoded()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with cuda.sync_debug_mode("warn"):
                wl.hierarchy(batches, labels, k=1)
        reported.append([str(w.message).removeprefix("mymyr: ").split(" waits for")[0] for w in caught])
        assert reported[-1].count("encode without capacities") == batches.passes
    assert sorted(reported[1]) == sorted([*reported[0], "encoding.wl.hierarchy"])


def test_modes_nest_and_end_with_their_block(case):
    from mymyr import cuda

    with cuda.sync_debug_mode("error"):
        with cuda.sync_debug_mode("default"):
            case.ctx.synchronize()
        with pytest.raises(RuntimeError, match="waits for the device"):
            case.ctx.synchronize()
    case.ctx.synchronize()
    with pytest.raises(KeyError), cuda.sync_debug_mode("error"):
        raise KeyError
    case.ctx.synchronize()
    for mode in ("raise", 2, None):
        with pytest.raises(ValueError, match="'default', 'warn' or 'error'"), cuda.sync_debug_mode(mode):
            pass


def test_threads_have_their_own_mode_and_count(case):
    from mymyr import cuda

    ready = threading.Barrier(2)
    outcome = {}

    def run(mode):
        with cuda.sync_debug_mode(mode):
            ready.wait()
            try:
                case.ctx.synchronize()
                outcome[mode] = cuda.sync_count()
            except RuntimeError as error:
                outcome[mode] = str(error)
            ready.wait()

    before = cuda.sync_count()
    threads = [threading.Thread(target=run, args=(mode,)) for mode in ("default", "error")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcome["default"] > 0
    assert outcome["error"] == "mymyr: Context.synchronize waits for the device"
    assert cuda.sync_count() == before


# a call runs Python code (the report of its wait, the allocation of its arrays) under the lock of its object while
# another thread, which holds the GIL, calls a function that takes that lock
LOCK_SCRIPT = textwrap.dedent("""
    import faulthandler, sys, threading, time, warnings
    faulthandler.dump_traceback_later(300, exit=True)  # a deadlock ends the process, with the stacks
    sys.path.insert(0, {tests!r})
    import numpy as np
    from conftest import text_task
    from mymyr import cuda, encoding

    assert getattr(sys, "_is_gil_enabled", lambda: True)()
    task = text_task("gripper__prob05")
    order, inside = [], threading.Event()

    def python_code():
        order.append("begin")
        inside.set()
        time.sleep(0.5)  # gives the GIL away
        order.append("end")

    def show(message, *args, **kwargs):
        if "Env.step waits for the device" in str(message):
            python_code()

    warnings.simplefilter("always")
    warnings.showwarning = show

    def torch_environment():
        from mymyr.rl.torch import BatchedEnv

        env = BatchedEnv(task, 4, device="cuda", path="general")
        return env.step, env.core._clear_inputs

    def jax_environment():
        import jax
        import mymyr.rl.jax as rj

        env = rj.Env(task, device="cuda", path="general")
        state, _ = env.reset(None, np.zeros(4, np.int32))
        return lambda: jax.block_until_ready(env.step(0, state)[0].states), lambda: env.set_launch("widest")

    def torch_encoder():
        import torch
        from mymyr.encoding import _device

        encoder = encoding.FlatRelationEncoder(task)
        rows = torch.as_tensor(task.encode([task.initial_state] * 4).view(np.int64)).to("cuda")
        original = _device._relation_scratch
        def scratch(*args):
            if threading.current_thread() is not threading.main_thread():
                python_code()
            return original(*args)
        _device._relation_scratch = scratch
        return lambda: encoder.encode(rows), lambda: _device.workspace_state(encoder)

    call, other = {make}()
    call()

    def run():
        with cuda.sync_debug_mode("warn"):
            call()

    thread = threading.Thread(target=run)
    thread.start()
    assert inside.wait(120)
    other()
    order.append("other")
    thread.join()
    assert order.index("other") > order.index("end"), order  # it waited for the lock
    print("ok")
    """)


@pytest.mark.parametrize("make", ["torch_environment", "jax_environment", "torch_encoder"])
def test_python_code_under_a_lock_does_not_deadlock_with_the_gil(case, make):
    if make == "jax_environment":
        case.jax(case.ids)
    script = LOCK_SCRIPT.format(tests=str(ROOT / "tests/python"), make=make)
    run = subprocess.run([sys.executable, "-c", script], env=dict(os.environ, PYTHON_GIL="1"), capture_output=True,
                         text=True, check=False)
    assert run.returncode == 0 and run.stdout.strip().endswith("ok"), run.stdout[-2000:] + run.stderr[-4000:]


def test_torch_true_sets_torchs_mode_too(case):
    import torch
    from mymyr import cuda

    previous = torch.cuda.get_sync_debug_mode()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # torch's remark that its mode is a prototype is not passed on
        with cuda.sync_debug_mode("error", torch=True):
            assert torch.cuda.get_sync_debug_mode() == 2
            with pytest.raises(RuntimeError, match="synchronizing CUDA operation"):
                case.ids.sum().item()
        assert torch.cuda.get_sync_debug_mode() == previous
        with cuda.sync_debug_mode("error"):
            assert torch.cuda.get_sync_debug_mode() == previous
            case.ids.sum().item()  # torch's own wait


def test_construction_and_destruction_are_counted_not_refused(case):
    from mymyr import cuda
    from mymyr.rl.torch import BatchedEnv

    before = cuda.sync_count()
    with cuda.sync_debug_mode("error"):
        ctx = cuda.Context(0, max_bytes=1 << 30)
        task = cuda.DeviceTask(case.task, ctx=ctx)
        env = BatchedEnv(case.table, 4, device=case.device, ctx=ctx, task_ids=[0] * 4)
        heuristic = rl.RowHeuristic(case.table, "max")
        heuristic(case.rows, case.ids)  # the first use uploads the groundings
        encoder(case).encode(case.rows, case.ids, capacities=BATCH_CAPS)  # the first use uploads the encoder
        del task, env, heuristic, ctx
    assert cuda.sync_count() > before


def test_what_is_built_from_device_arrays_is_refused(case):
    from mymyr import cuda

    space = cuda.state_space(case.task, ctx=case.ctx)
    batch = encoder(case, layout="relation").encode(case.rows, case.ids, capacities=BATCH_CAPS)
    parts = encoding.SuiteEncoder(case.suite).encode(case.suite_rows, case.suite_ids, capacities={
        d: dict(CAPS, graphs=2) for d in range(2)}).batches  # their graph counts are on the device
    for name, make in (("DeviceHGraphView", lambda: encoding.hgraph(batch)),
                       ("StateSpaceSampler", lambda: datasets.StateSpaceSampler(space)),
                       ("DeviceFlatBatch.num_graphs", lambda: encoding.DeviceCollator([parts[0]] * 2))):
        make()
        with pytest.raises(RuntimeError, match=f"^mymyr: {name} waits for the device"), cuda.sync_debug_mode("error"):
            make()


# ------------------------------------------------------------------------------------------------ paths without a wait


@pytest.mark.parametrize("costs", [False, True], ids=["", "costs"])
def test_the_fast_path_does_not_wait(case, costs):
    import torch
    from mymyr.rl.torch import BatchedEnv

    suite = rl.TaskSuite([case.table, rl.TaskTable([text_task("blocks__probBLOCKS-8-0")])])
    per_domain = [encoding.FlatRelationEncoder(t) for t in suite.tables]
    for table, encoders in ((case.table, encoder(case)), (suite, per_domain)):
        env = BatchedEnv(table, 8, device=case.device, seed=3, max_steps=4, track_visited=True, observation=encoders,
                         obs_capacities=CAPS, costs=costs)
        mask = torch.arange(8, device=case.device) % 2 == 0
        weights = torch.ones(env.num_instances, device=case.device)
        env.step()  # the first calls allocate the scratch of the stream
        kept, index = env.snapshot(), torch.arange(7, -1, -1, device=case.device)
        with no_host_waits():
            for _ in range(6):
                env.step(env.random_actions())
                env.reset(mask)
                env.refresh()
                env.clear_visited(mask)
                env.set_instance_weights(weights)
                env.snapshot(kept)
                env.restore(kept, index=index, mask=mask, rng=False)
                env.state_dict()
                env.is_goal()
                env.encode_observation()
        env.check_errors()


def test_the_maps_of_a_host_batch_of_jax_arrays_stay_in_host_memory(case):
    """Ids of the host do not go through JAX's default device, the GPU, from which the maps would read them back."""
    batch, entities = host_jax_batch(case)
    import jax

    expansion, zeros = rl.expand(case.table, case.host, np.zeros(4, np.int32)), np.zeros(4, np.int64)
    empty = encoder(case, targets=("action",)).encode(case.host[:0], zeros[:0], framework="jax")
    goals = encoder(case, targets=("goal",)).encode(case.host, zeros, framework="jax")
    rows, e = cpu_jax_rows(case)
    jitted = [jax_encode(e, rows, zeros, actions=True, capacities=BATCH_CAPS, live=3),
              jax_encode(e, rows, zeros, actions=True)]
    import mymyr.rl.jax as rj

    env, state = cpu_jax_env(case)
    rollout, stats = env.rollout(0, state, 3)[1], jax.device_put(rj.EpisodeStats(1), jax.devices("cpu")[0])
    ended = {name: getattr(rollout, name) for name in ("outcome", "final_task_ids", "final_steps", "final_return")}
    with no_host_waits(), jax.transfer_guard_device_to_host("disallow_explicit"):
        out = [encoding.action_indices(batch), encoding.action_indices(batch, entities),
               encoding.action_rows(batch, expansion), encoding.action_rows(batch, expansion, entities),
               encoding.action_of_target(batch, zeros), encoding.target_of_action(batch, zeros),
               encoding.action_entities_of(batch, zeros, zeros), encoding.target_graph(batch),
               encoding.action_indices(empty, np.full(3, -1)), encoding.action_of_target(empty, zeros[:0]),
               encoding.tuple_graph(batch), encoding.tuple_relation(batch), encoding.target_tuples(batch),
               encoding.target_mask(goals, "goal_unsatisfied"), encoding.goal_of_target(goals, zeros),
               rollout.observed().states, rollout.observed(np.arange(-3, 3)).states, rollout.observed(slice(5)).states,
               stats.update(ended).table, *stats.totals(),
               *(colors for b in (batch, *jitted) for colors in (*wl.refine(b, 1, 2), *wl.stable(b, 2)))]
        for b in (batch, *jitted):
            wl.hierarchy(b)
    assert {d.platform for x in out for d in x.devices()} == {"cpu"}


def table_reads(table, ids):
    """name -> a call that reads tables of ``table`` at the torch ids; on a device its first use uploads them."""
    import torch

    counters = torch.zeros_like(ids)
    sampler = rl.InstanceSampler(3, weights=[1.0, 2.0, 5.0])
    return {
        "rl.initial_states": lambda: rl.initial_states(table, ids),
        "rl.object_offsets": lambda: rl.object_offsets(table, ids),
        "rl.goal_masks": lambda: torch.cat(rl.goal_masks(table, ids), 1),
        "rl.task_domains": lambda: rl.task_domains(table, ids),
        "goal_masks_of": lambda: encoding.goal_masks_of(table, 16 + torch.zeros_like(ids), ids).pos,
        "rl.is_goal": lambda: rl.is_goal(table, rl.initial_states(table, ids), ids),
        "InstanceSampler.sample": lambda: sampler.sample(7, ids, counters),
    }


@pytest.mark.needs_gil
def test_tables_are_uploaded_by_their_first_use(case):
    """It is counted and not refused; the later uses read the uploaded tables, on every stream and in a capture, and
    they are the ones of the host."""
    import torch
    from mymyr import cuda

    suite = rl.TaskSuite([rl.TaskTable([case.task]), rl.TaskTable([case.other])])
    ids = torch.tensor([1, 0, 1])
    host = {name: call().numpy() for name, call in table_reads(suite, ids).items()}
    parameter = torch.nn.Parameter(ids.to(case.device), requires_grad=False)
    for name, call in table_reads(suite, ids.to(case.device)).items():
        stream = torch.cuda.Stream(case.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), pytest.raises(ValueError, match=f"^mymyr: {name}: the first call on a device"):
            with cuda_graph(graph, stream=stream):
                case.ids.clone()  # (torch warns about an empty graph)
                call()
        before = cuda.sync_count()
        with cuda.sync_debug_mode("error"):
            expected = call()
        assert cuda.sync_count() > before
        np.testing.assert_array_equal(expected.cpu().numpy(), host[name])
        graph = torch.cuda.CUDAGraph()
        with no_host_waits():
            again = call()
            # (the dict has a new sampler, whose first draw uploads its tables)
            of_subclass = again if name == "InstanceSampler.sample" else table_reads(suite, parameter)[name]()
            with torch.cuda.stream(stream):
                on_stream = call()
            with cuda_graph(graph, stream=stream):
                captured = call()
            with torch.cuda.stream(stream):
                graph.replay()
        stream.synchronize()
        for result in (again, of_subclass, on_stream, captured):
            assert torch.equal(result, expected), name


def test_uploaded_tables_live_as_long_as_their_source(case):
    import torch
    from mymyr import _tables

    table = rl.TaskTable([case.other])
    ids = torch.zeros(2, dtype=torch.int32, device=case.device)
    rl.object_offsets(table, ids)
    uploaded = weakref.ref(next(iter(_tables._uploaded[table].values()))[0])
    assert uploaded() is not None
    del table
    gc.collect()
    assert uploaded() is None


def test_exports_and_eager_capacity_calls_do_not_wait(case):
    spec = encoding.EncodingSpec()
    hand = spec.state.facts("free", arity=1)
    spec.relation("free_now", each=hand, slots=hand.objects)
    custom = encoding.FlatRelationEncoder(case.table, spec=spec)
    batch = custom.encode(case.rows, case.ids)
    with no_host_waits():
        exported = batch.as_dict("torch")
    expected = custom.encode(case.host, np.zeros(4, np.int32)).as_dict("numpy")
    np.testing.assert_array_equal(exported["sizes"].cpu().numpy(), expected["sizes"])


@pytest.mark.parametrize("custom", [False, True])
def test_eager_jax_capacity_calls_do_not_wait(case, custom):
    words, ids = case.jax(case.host), case.jax(case.ids)
    import jax
    import mymyr.encoding.jax as ej

    options = {}
    if custom:
        spec = encoding.EncodingSpec()
        hand = spec.state.facts("free", arity=1)
        spec.relation("free_now", each=hand, slots=hand.objects)
        options = dict(spec=spec)
    e = encoder(case, **options)
    capacities = dict(BATCH_CAPS)
    ej.encode(e, words, ids, capacities=capacities)
    with no_host_waits():
        batch = ej.encode(e, words, ids, capacities=capacities)
    jitted = jax.jit(lambda w, i: ej.encode(e, w, i, capacities=capacities))(words, ids)
    cpu = jax.devices("cpu")[0]
    on_cpu = ej.encode(e, jax.device_put(words, cpu), jax.device_put(ids, cpu), capacities=capacities)
    for x, y, z in zip(*(jax.tree_util.tree_leaves(b) for b in (batch, jitted, on_cpu)), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        np.testing.assert_array_equal(np.asarray(x), np.asarray(z))


def test_eager_jax_expansions_with_a_capacity_do_not_wait(case):
    """Nor do the encodings of their actions. The first runs, in which the table is uploaded and XLA records its command
    buffers, are counted and not refused. The arrays of a call in host memory do not go through JAX's default device,
    the GPU: its compiled calls get arrays in host memory only."""
    words, ids = case.jax(case.host), case.jax(case.ids)
    import jax
    import mymyr.encoding.jax as ej
    import mymyr.rl.jax as rj
    from mymyr import cuda

    table = rl.TaskTable([case.task])
    e = encoding.FlatRelationEncoder(table, targets=("action",))
    capacities = dict(BATCH_CAPS, targets=1 << 10)

    def run(w, i):
        return (rj.expand_flat(table, w, i, capacity=99, derived=True, hashes=True),
                rj.expand(table, w, 8, i, capacity=99, drop_noops=True),
                ej.encode(e, w, i, actions=True, drop_noops=True, capacities=capacities),
                ej.encode(e, w, i, actions=rj.expand_flat(table, w, i, capacity=99), capacities=capacities))

    before = cuda.sync_count()
    with cuda.sync_debug_mode("error"):
        assert rj.expand_unsupported(table, 4) == ""
        for _ in range(3):
            run(words, ids)
    assert cuda.sync_count() > before
    with no_host_waits():
        on_device = run(words, ids)
    on_host = [jax.device_put(a, jax.devices("cpu")[0]) for a in (words, ids)]
    zeros = np.zeros(4, np.int32)
    with no_host_waits(), jax.transfer_guard_device_to_host("disallow_explicit"), jax_operands() as operands:
        in_host_memory, of_numpy_ids = run(*on_host), run(on_host[0], zeros)
    assert {d.platform for d in operands} == {"cpu"}
    for x, y, z in zip(*map(jax.tree_util.tree_leaves, (on_device, in_host_memory, of_numpy_ids)), strict=True):
        assert {d.platform for d in x.devices()} == {"gpu"}
        assert {d.platform for a in (y, z) for d in a.devices()} == {"cpu"}
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        np.testing.assert_array_equal(np.asarray(x), np.asarray(z))


@pytest.mark.parametrize("suite", [False, True])
def test_constant_literals_on_the_device_are_taken_in_place(case, suite):
    """Arrays of torch and of JAX; the ones in host memory give the same batch."""
    import torch

    static = np.array([case.table.predicate_names.index("room")] * 2, np.int32)
    host = encoding.literal_masks(case.table, static, np.array([[0], [1]], np.int32), np.array([1, 0], np.uint8),
                                  np.array([0, 2], np.int32), 4, task_ids=np.zeros(4, np.int32), fixed="encode")
    assert (host.constants >= 0).any()
    words = [None if m is None else torch.as_tensor(m.view(np.int64)).to(case.device) for m in
             (host.pos, host.neg, host.derived_pos, host.derived_neg)]
    e = encoding.SuiteEncoder(rl.TaskSuite([case.table])) if suite else encoder(case)

    def encode(constants):
        batch = e.encode(case.rows, case.ids, goals=encoding.GoalMasks(*words, None, constants=constants),
                         capacities={0: BATCH_CAPS} if suite else BATCH_CAPS)
        return batch[0] if suite else batch

    read_only = host.constants.copy()
    read_only.flags.writeable = False
    expected = encode(read_only)
    given = {"torch": torch.as_tensor(host.constants).to(case.device), "jax": case.jax(host.constants)}
    with no_host_waits():
        batches = {name: encode(constants) for name, constants in given.items()}
        without = encode(None)
    assert expected.sizes != without.sizes, "the constant literals are in no relation"
    arrays = {key: x for key, x in expected.as_dict("torch").items() if isinstance(x, torch.Tensor)}
    for name, batch in batches.items():
        assert batch.sizes == expected.sizes, name
        exported = batch.as_dict("torch")
        for key, array in arrays.items():
            assert torch.equal(exported[key], array), (name, key)


def test_a_captured_rollout_replays_without_a_wait(case):
    from mymyr.rl.torch import BatchedEnv

    env = BatchedEnv(case.table, 8, device=case.device, seed=3, max_steps=4, observation=encoder(case),
                     obs_capacities=CAPS)
    other = BatchedEnv(case.table, 8, device=case.device, seed=3, max_steps=4, observation=encoder(case),
                       obs_capacities=CAPS)
    graph = env.capture(3)
    with no_host_waits():
        first = graph.replay()
        rewards, states = first.reward.clone(), first.states.clone()
        graph.replay()
    steps = [other.step() for _ in range(6)]
    for t in range(3):
        assert bool((rewards[t] == steps[t].reward).all()) and bool((states[t] == steps[t].states).all())
    assert bool((env.states == other.states).all())


def test_an_encoding_is_captured_in_the_mode_error(case):
    import torch

    e = encoder(case)
    stream = torch.cuda.Stream(case.device)
    with torch.cuda.stream(stream):
        e.encode(case.rows, case.ids, capacities=BATCH_CAPS)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with no_host_waits(), cuda_graph(graph, stream=stream):
        batch = e.encode(case.rows, case.ids, capacities=BATCH_CAPS)
    with torch.cuda.stream(stream), no_host_waits():
        graph.replay()
    stream.synchronize()
    assert batch.sizes == e.encode(case.rows, case.ids, capacities=BATCH_CAPS).sizes
