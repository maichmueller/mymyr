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
import pathlib
import re
import sys
import threading
import warnings
import weakref

import numpy as np
import pytest

import mymyr
from mymyr import datasets, encoding, rl
from conftest import ROOT, cuda_graph, no_host_waits, text_task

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


# Python functions that read NumPy arrays only
HOST_READS = {
    "encoding/_suite.py:_states_of",
    "rl/__init__.py:decode",
    "rl/gym/_env.py:Env._index",
    "rl/gym/_vector.py:VectorEnv._capture",
    "rl/gym/_vector.py:VectorEnv._final_infos",
}


def test_the_waits_of_python_code_are_announced():
    names = {"item", "cpu", "synchronize", "nonzero", "block_until_ready", "tolist"}
    found = []
    for path in sorted((ROOT / "python/mymyr").rglob("*.py")):
        source = path.read_text()
        if "torch" not in source and "jax" not in source:
            continue

        def visit(node, function):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                function = [*function, node]
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in names:
                inner = [f for f in function if isinstance(f, ast.FunctionDef)]
                text = ast.get_source_segment(source, inner[-1]) if inner else ""
                where = f"{path.relative_to(ROOT / 'python/mymyr')}:{'.'.join(f.name for f in function)}"
                if "host_wait(" not in text and where not in HOST_READS:
                    found.append(f"{where} (line {node.lineno}): .{node.func.attr}()")
            for child in ast.iter_child_nodes(node):
                visit(child, function)

        visit(ast.parse(source), [])
    assert not found, "announce with mymyr._waits.host_wait, or list the function in HOST_READS:\n" + "\n".join(found)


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
    """A task, a table of it and device rows of its initial state, and a task of another domain."""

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


# the call's name in the refusal -> (the objects it needs, the call)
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
    "DeviceFlatBatch.sizes": (lambda c: encoder(c).encode(c.rows, c.ids, capacities=BATCH_CAPS), lambda c, b: b.sizes),
    "DeviceFlatBatch.as_dict": (lambda c: encoder(c).encode(c.rows, c.ids), lambda c, b: b.as_dict("numpy")),
    "DeviceHGraphView": (lambda c: encoder(c, layout="relation").encode(c.rows, c.ids, capacities=BATCH_CAPS),
                         lambda c, b: encoding.hgraph(b)),
    "collate without capacities": (lambda c: encoding.DeviceCollator([encoder(c).encode(c.rows, c.ids)] * 2),
                                   lambda c, collator: collator.encode()),
    "object_entities": (lambda c: encoder(c).encode(c.rows, c.ids), lambda c, b: encoding.object_entities(b)),
    "brfs": (None, lambda c, _: with_cuda("brfs")(c, c.task, ctx=c.ctx, max_states=500)),
    "BrfsResult.plan_to": (lambda c: with_cuda("brfs")(c, c.task, ctx=c.ctx, max_states=500),
                           lambda c, r: r.plan_to(3)),
    "multi_iw": (None, lambda c, _: with_cuda("multi_iw")(c, c.task, c.states, ctx=c.ctx, max_width=1)),
    "batched_iw1": (None, lambda c, _: with_cuda("batched_iw1")(c, c.task, c.rows, ctx=c.ctx)),
    "liw": (None, lambda c, _: with_cuda("liw")(c, c.task, c.states, ctx=c.ctx, landmarks=None)),
    "rollouts": (None, lambda c, _: with_cuda("rollouts")(c, c.task, [1, 2], ctx=c.ctx, max_width=1)),
    "astar": (None, lambda c, _: with_cuda("astar")(c, c.task, ctx=c.ctx, max_states=500)),
    "gbfs": (None, lambda c, _: with_cuda("gbfs")(c, c.task, ctx=c.ctx, max_states=500)),
    "Heuristic.evaluate": (lambda c: with_cuda("Heuristic")(c, c.task, "max", ctx=c.ctx),
                           lambda c, h: h.evaluate(c.states)),
    "state_space": (None, lambda c, _: with_cuda("state_space")(c, c.task, ctx=c.ctx)),
    "state_spaces": (None, lambda c, _: with_cuda("state_spaces")(c, c.table, ctx=c.ctx)),
    "DeviceStateSpace.to_host": (lambda c: with_cuda("state_space")(c, c.task, ctx=c.ctx), lambda c, s: s.to_host()),
    "DeviceStateSpace.state": (lambda c: with_cuda("state_space")(c, c.task, ctx=c.ctx), lambda c, s: s.state(1)),
    "a host operation": (lambda c: with_cuda("to_memory")(c, c.host, "pinned", ctx=c.ctx),
                         lambda c, pinned: rl.is_goal(c.table, pinned)),
}


@pytest.mark.parametrize("name", WAITING)
def test_a_waiting_call_is_refused_by_name_and_can_be_repeated(case, name):
    from mymyr import cuda

    make, call = WAITING[name]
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


def test_a_step_with_exact_observations_is_refused_before_it_steps(case):
    import torch
    from mymyr import cuda
    from mymyr.rl.torch import BatchedEnv

    env = BatchedEnv(case.table, 4, device=case.device, observation=encoder(case), ctx=case.ctx)
    states, draws = env.states.clone(), env.draws.clone()
    with pytest.raises(RuntimeError, match="BatchedEnv.step waits for the device"), cuda.sync_debug_mode("error"):
        env.step()
    assert torch.equal(env.states, states) and torch.equal(env.draws, draws)
    assert env.step().obs.num_graphs == 4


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
        env = BatchedEnv(case.table, 4, device=case.device, ctx=ctx)
        heuristic = cuda.Heuristic(case.task, "max", ctx=ctx)
        encoder(case).encode(case.rows, case.ids, capacities=BATCH_CAPS)  # the first use uploads the encoder
        del task, env, heuristic, ctx
    assert cuda.sync_count() > before


# ------------------------------------------------------------------------------------------------ paths without a wait


def test_the_fast_path_does_not_wait(case):
    import torch
    from mymyr.rl.torch import BatchedEnv

    suite = rl.TaskSuite([case.table, rl.TaskTable([text_task("blocks__probBLOCKS-8-0")])])
    per_domain = [encoding.FlatRelationEncoder(t) for t in suite.tables]
    for table, encoders in ((case.table, encoder(case)), (suite, per_domain)):
        env = BatchedEnv(table, 8, device=case.device, seed=3, max_steps=4, track_visited=True, observation=encoders,
                         obs_capacities=CAPS)
        mask = torch.arange(8, device=case.device) % 2 == 0
        env.step()  # the first calls allocate the scratch of the stream
        with no_host_waits():
            for _ in range(6):
                env.step(env.random_actions())
                env.reset(mask)
                env.refresh()
                env.clear_visited(mask)
                env.is_goal()
                env.encode_observation()
        env.check_errors()


def table_reads(table, ids):
    """name -> a call that reads tables of ``table`` at the torch ids; on a device its first use uploads them."""
    import torch

    counters = torch.zeros_like(ids)
    sampler = rl.InstanceSampler(3, weights=[1.0, 2.0, 5.0])
    return {
        "rl.object_offsets": lambda: rl.object_offsets(table, ids),
        "rl.goal_masks": lambda: torch.cat(rl.goal_masks(table, ids), 1),
        "rl.task_domains": lambda: rl.task_domains(table, ids),
        "InstanceSampler.sample": lambda: sampler.sample(7, ids, counters),
    }


def test_tables_are_uploaded_by_their_first_use(case):
    """It is counted and not refused; the later uses read the uploaded tables, on every stream and in a capture, and
    they are the ones of the host."""
    import torch
    from mymyr import cuda

    suite = rl.TaskSuite([rl.TaskTable([case.task]), rl.TaskTable([case.other])])
    ids = torch.tensor([1, 0, 1])
    host = {name: call().numpy() for name, call in table_reads(suite, ids).items()}
    for name, call in table_reads(suite, ids.to(case.device)).items():
        stream = torch.cuda.Stream(case.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), pytest.raises(ValueError, match=f"^mymyr: {name}: the first call on a device"):
            with cuda_graph(graph, stream=stream):
                call()
        before = cuda.sync_count()
        with cuda.sync_debug_mode("error"):
            expected = call()
        assert cuda.sync_count() > before
        np.testing.assert_array_equal(expected.cpu().numpy(), host[name])
        graph = torch.cuda.CUDAGraph()
        with no_host_waits():
            again = call()
            with torch.cuda.stream(stream):
                on_stream = call()
            with cuda_graph(graph, stream=stream):
                captured = call()
            with torch.cuda.stream(stream):
                graph.replay()
        stream.synchronize()
        for result in (again, on_stream, captured):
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


def test_datasets_of_a_device_space_name_their_wait(case):
    from mymyr import cuda

    space = cuda.state_space(case.task, ctx=case.ctx)
    refused = pytest.raises(RuntimeError, match="mymyr: StateSpaceSampler waits for the device")
    with refused, cuda.sync_debug_mode("error"):
        datasets.StateSpaceSampler(space)
    datasets.StateSpaceSampler(space)
