"""Shared test setup. JAX and torch (when installed) stay on the CPU unless the caller sets CUDA_VISIBLE_DEVICES (and
JAX_PLATFORMS) explicitly: only test_cuda.py uses a GPU, and it skips otherwise."""

import contextlib
import functools
import gc
import importlib.util
import inspect
import json
import os
import pathlib
import sys
import sysconfig
import tempfile

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
BLOCKS = ROOT / "tests/data/pddl/blocks"
TASKS = ROOT / "tests/data/tasks"

# Suite tasks (normalized text format) with a mix of features, small enough for exhaustive label checks.
SMALL_TASKS = [
    "blocks__probBLOCKS-8-0",
    "gripper__prob05",
    "logistics00__probLOGISTICS-6-1",
    "depot__p02",
    "miconic-simpleadl__s10-2",  # conditional effects
    "openstacks-opt08-adl__p03",  # axioms
    "philosophers__p03-phil4",  # axioms, derived goal
]


def text_task(name, **options):
    import mymyr

    return mymyr.Task.from_text(str(TASKS / f"{name}.txt"), **options)


@pytest.fixture(scope="session")
def blocks():
    import mymyr

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    return mymyr.Task.from_pddl(BLOCKS / "domain.pddl", BLOCKS / "probBLOCKS-8-0.pddl")


def split_task():
    """A task with a disjunctive precondition: two schemas of one relation with common bindings."""
    import mymyr

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    domain = mymyr.Domain.from_string("""(define (domain split)
      (:requirements :strips :typing :disjunctive-preconditions)
      (:types item) (:predicates (p ?x - item) (q ?x - item) (done ?x - item) (flag))
      (:action go :parameters (?x - item) :precondition (or (p ?x) (q ?x)) :effect (done ?x))
      (:action toggle :parameters () :precondition (and) :effect (flag)))""")
    return mymyr.Task(domain.instantiate_string("""(define (problem p) (:domain split) (:objects a b c - item)
      (:init (p a) (q a) (p b) (q c)) (:goal (done a)))"""))


def walk(task, steps=20, seed=0, walks=2):
    """States of seeded random walks (the initial state first)."""
    import random

    rng = random.Random(seed)
    out = []
    for _ in range(walks):
        s = task.initial_state
        out.append(s)
        for _ in range(steps):
            succ = task.successor_states(s)
            if not succ:
                break
            s = rng.choice(succ)
            out.append(s)
    return out


# the size that bounds each array of a batch whose entries have no fixed count per graph
VARIABLE = {"entity_role": "entities", "entity_ref": "entities", "relation_args": "args", "target_entity": "targets",
            "target_group": "targets", "numeric_values": "numeric"}


def arrays(batch):
    """A batch's scalars and arrays as NumPy, cut to its graphs and its sizes (capacity forms)."""
    import numpy as np

    d = batch.as_dict("numpy")
    sizes = batch.sizes
    g, r = d["num_graphs"], d["num_relations"]
    graphs = {"task_ids": g, "num_objects": g, "entity_offsets": g + 1, "relation_counts": g,
              "relation_offsets": g * r + 1, "relation_arg_offsets": g * r + 1, "goal_complete": g,
              "target_offsets": g + 1, "node_offsets": g + 1, "edge_offsets": g + 1}
    out = {}
    for key, value in d.items():
        if isinstance(value, np.ndarray):
            if key in graphs:
                value = value[: graphs[key]]
            if sizes is not None and key in VARIABLE:
                value = value[: sizes[VARIABLE[key]]]
            if sizes is not None and key == "node_label":
                value = value[: sizes["entities"] + sizes["tuples"]]
            if sizes is not None and key == "edge_label":
                value = value[: 2 * sizes["args"]]
            if sizes is not None and key == "edge_index":
                value = value[:, : 2 * sizes["args"]]
        out[key] = value
    return out


def assert_same(batch, expected):
    """Two batches have equal scalars and arrays, those of a capacity batch cut to its sizes."""
    import numpy as np

    a, b = arrays(batch), arrays(expected)
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], np.ndarray):
            assert a[key].dtype == b[key].dtype, key
            assert np.array_equal(a[key], b[key]), key
        else:
            assert a[key] == b[key], key


@contextlib.contextmanager
def no_garbage_collection():
    """No collection runs in the block, which would destroy the device objects of earlier tests there: their waits would
    be counted, and a CUDA graph that is destroyed during a capture invalidates it."""
    collecting = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if collecting:
            gc.enable()


@contextlib.contextmanager
def no_host_waits(when=True, *, first=False):
    """The calls in the block do not wait for a device: neither mymyr's (none is refused, none counted), nor torch's own
    (with torch loaded), nor JAX's reads of its arrays (with JAX loaded). Nothing is checked with ``when=False``.
    ``first``: a call may be the first that uses a table or an encoder on its stream, whose uploads are counted and not
    refused."""
    if not when:
        yield
        return
    from mymyr import cuda

    with no_garbage_collection():
        before = cuda.sync_count()
        jax = sys.modules.get("jax")
        reads = contextlib.nullcontext() if jax is None else jax.transfer_guard_device_to_host("disallow")
        with cuda.sync_debug_mode("error", torch="torch" in sys.modules), reads:
            yield
        assert first or cuda.sync_count() == before, "a call has waited for the device"


@contextlib.contextmanager
def jax_operands():
    """Yields a set that fills with the devices of the arrays that mymyr gives the compiled calls behind
    ``mymyr.encoding.jax.encode`` and the JAX expansions in the block (outside a trace). JAX copies one that is on
    another device than the call itself, without a word in mymyr's guard."""
    import jax
    import mymyr.encoding.jax as encoding_jax
    from mymyr.rl.jax import _ffi

    devices = set()

    def seen(function):
        def call(*arguments, **options):
            for x in jax.tree_util.tree_leaves((arguments, options)):
                if isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer):
                    devices.update(x.devices())
            return function(*arguments, **options)
        return call

    targets = [(encoding_jax, "_target_call"), (_ffi, "expand_flat")]
    originals = [getattr(module, name) for module, name in targets]
    try:
        for (module, name), function in zip(targets, originals, strict=True):
            setattr(module, name, seen(function))
        yield devices
    finally:
        for (module, name), function in zip(targets, originals, strict=True):
            setattr(module, name, function)


@contextlib.contextmanager
def cuda_graph(graph, **kwargs):
    """``torch.cuda.graph(graph, **kwargs)`` in ``capture_error_mode="thread_local"`` and with
    :func:`no_garbage_collection`: the capture of a test.

    Under torch's default mode, "global", a CUDA call that is unsafe during a capture fails on every thread of the
    process and invalidates the capture. Once a test has used JAX on the GPU, JAX's runtime synchronizes its own streams
    from its own threads at times no test controls: under a global capture that call fails, the capture is invalidated
    and JAX's stream stays in an error state for the rest of the process. In "thread_local" mode an unsafe call on the
    capturing thread, the one that makes the captured mymyr calls, still invalidates the capture. Tests of what other
    threads do during a capture keep the global mode and run in a child process whose JAX uses only the CPU
    (``jax_on_cpu``)."""
    import torch

    with no_garbage_collection(), torch.cuda.graph(graph, capture_error_mode="thread_local", **kwargs):
        yield


class ThreadMeeting:
    """Shows that callbacks run on several threads without depending on the OS scheduler: arrive() holds the first
    call on each thread until `parties` distinct threads have arrived, so one fast thread cannot drain the work before
    the others start. It raises TimeoutError if they do not arrive within `timeout` seconds, which is the failure of
    work that runs on fewer threads. Call it only where every waiting thread leaves work the others can take."""

    def __init__(self, parties=2, timeout=60):
        import threading

        self.parties = parties
        self.timeout = timeout
        self.threads = set()
        self._changed = threading.Condition()

    def arrive(self):
        import threading

        ident = threading.get_ident()
        with self._changed:
            if ident in self.threads:
                return
            self.threads.add(ident)
            self._changed.notify_all()
            if not self._changed.wait_for(lambda: len(self.threads) >= self.parties, self.timeout):
                raise TimeoutError(f"{len(self.threads)} of {self.parties} threads arrived in {self.timeout} s")


def python_lines(file_suffix, call):
    """The number of Python lines of the source file whose path ends in `file_suffix` that `call()` executes (line
    events of the tracer): a call whose count does not grow with its input runs no Python code of that file per item."""
    count = 0

    def trace(frame, event, arg):
        nonlocal count
        if not frame.f_code.co_filename.endswith(file_suffix):
            return None
        if event == "line":
            count += 1
        return trace

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        call()
    finally:
        sys.settrace(previous)
    return count


# Tests that load an extension module which cannot run without the GIL (torchrl and tensordict import
# torch._dynamo, which loads triton; so do torch.compile and torch._dynamo themselves) are marked
# ``needs_gil``. Loading such a module enables the GIL for the rest of the process, and the free-threading
# tests assert that it stays disabled, so a marked test runs in a child pytest process: the tests of one
# module that were selected for this run share one child, and each reports the child's outcome.
# Every other test fails if it leaves the GIL enabled, so that a missing mark is found at the test that
# causes it rather than at a free-threading test later in the session. The child runs with the GIL enabled from
# the start (PYTHON_GIL=1, which its own worker processes inherit): it exists to load such modules, and a worker that
# loaded one under ``-W error`` would die on the interpreter's warning about enabling the GIL.

ISOLATED_REPORT = "MYMYR_TEST_ISOLATED_REPORT"
# the markers of tests that run in a child process, one per test file and marker, and the child's environment
ISOLATED_MARKERS = {
    "needs_gil": {"PYTHON_GIL": "1"},
    # an initialized XLA GPU client polls its streams, which invalidates a torch CUDA graph capture held meanwhile
    "jax_on_cpu": {"JAX_PLATFORMS": "cpu"},
}
_isolated_outcomes: dict[str, dict] = {}
_isolated_groups: dict[tuple[str, str, str], list[str]] = {}


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "needs_gil: loads a module that enables the GIL; runs in a child process (tests/python/conftest.py)"
    )
    config.addinivalue_line(
        "markers", "jax_on_cpu: holds a CUDA graph capture while it waits; runs in a child process whose JAX uses only "
        "the CPU; per_case=True isolates each case (tests/python/conftest.py)"
    )
    config.addinivalue_line(
        "markers", "torch_compile: calls torch.compile or torch._dynamo; skips where this torch cannot compile on this "
        "interpreter (tests/python/conftest.py)"
    )


def _isolated_marker(item):
    return next((name for name in ISOLATED_MARKERS if item.get_closest_marker(name)), None)


def _isolated_key(item, marker):
    per_case = item.get_closest_marker(marker).kwargs.get("per_case", False)
    return str(item.path), marker, item.nodeid if per_case else ""


def pytest_collection_modifyitems(config, items):
    if ISOLATED_REPORT in os.environ:
        return
    for item in items:
        if marker := _isolated_marker(item):
            _isolated_groups.setdefault(_isolated_key(item, marker), []).append(item.nodeid)


def pytest_runtest_logreport(report):
    path = os.environ.get(ISOLATED_REPORT)
    if path is None:
        return
    entry = {"nodeid": report.nodeid, "when": report.when, "outcome": report.outcome}
    if report.skipped:
        entry["skip"] = str(report.longrepr[2]) if isinstance(report.longrepr, tuple) else str(report.longrepr)
    elif report.failed:
        entry["text"] = report.longreprtext
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def _run_isolated(config, key):
    path, marker, _ = key
    fd, report = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    from python_children import run_code

    args = ["-q", "-p", "no:cacheprovider", "--rootdir", str(config.rootpath)]
    if config.inipath is not None:
        args += ["-c", str(config.inipath)]
    confcutdir = config.getoption("confcutdir")
    if confcutdir is None:
        confcutdir = config.inipath.parent if config.inipath is not None else config.rootpath
    args += ["--confcutdir", str(pathlib.Path(confcutdir).resolve()), "--import-mode", config.getoption("importmode")]
    for override in config.getoption("override_ini") or []:
        args += ["-o", override]
    for w in config.getoption("pythonwarnings") or []:
        args += ["-W", w]
    group = _isolated_groups[key]
    targets = [path + "::" + nodeid.split("::", 1)[1] for nodeid in group]
    proc = run_code("import pytest; sys.exit(pytest.main(sys.argv[1:]))", *args, *targets,
                    env={**os.environ, ISOLATED_REPORT: report, **ISOLATED_MARKERS[marker]}, timeout=None,
                    capture_output=True, check=False)
    try:
        for line in pathlib.Path(report).read_text().splitlines():
            entry = json.loads(line)
            old = _isolated_outcomes.get(entry["nodeid"])
            if old is None or old["outcome"] == "passed":
                _isolated_outcomes[entry["nodeid"]] = entry
    finally:
        os.unlink(report)
    for nodeid in group:
        _isolated_outcomes.setdefault(nodeid, {"outcome": "failed", "text": proc.stdout[-4000:] + proc.stderr[-4000:]})


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    marker = None if ISOLATED_REPORT in os.environ else _isolated_marker(pyfuncitem)
    if marker is None:
        return None
    if pyfuncitem.nodeid not in _isolated_outcomes:
        _run_isolated(pyfuncitem.config, _isolated_key(pyfuncitem, marker))
    entry = _isolated_outcomes[pyfuncitem.nodeid]
    if entry["outcome"] == "failed":
        pytest.fail(f"in the child process:\n{entry['text']}", pytrace=False)
    if entry["outcome"] == "skipped":
        pytest.skip(entry["skip"])
    return True


# A free-threaded interpreter. On the GIL build the threads of the concurrency tests take turns on the GIL.
FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def gil_stays_off():
    """Whether a free-threaded interpreter still runs without the GIL (always True on the GIL build)."""
    return not FREE_THREADED or not sys._is_gil_enabled()


@pytest.fixture(autouse=True)
def _gil_stays_disabled():
    if ISOLATED_REPORT in os.environ or not hasattr(sys, "_is_gil_enabled") or sys._is_gil_enabled():
        yield
        return
    compiler = "torch._dynamo" in sys.modules
    yield
    if sys._is_gil_enabled():
        pytest.fail("this test enabled the GIL (it loaded a module that needs it); mark it @pytest.mark.needs_gil")
    # the GIL stays off here only because triton is not installed
    if not compiler and "torch._dynamo" in sys.modules:
        pytest.fail("this test loaded torch._dynamo, which enables the GIL with triton; mark it @pytest.mark.needs_gil")


# Tests that call torch.compile or torch._dynamo are marked ``torch_compile``: they skip where torch cannot compile on
# this interpreter (a torch release refuses the interpreters newer than it supports). The probe compiles a trivial
# function once per process. Compiling loads torch._dynamo, which enables the GIL, so a free-threaded process that still
# runs without the GIL probes in a child process; the tests in a ``needs_gil`` child are probed there.
def _torch_compile_error():
    import torch

    try:
        torch.compile(lambda x: x + 1, fullgraph=True, backend="eager")(torch.zeros(1))
    except RuntimeError as e:
        return str(e)
    finally:
        torch.compiler.reset()
    return None


@functools.cache
def torch_compile_refusal():
    """Why torch.compile cannot compile on this interpreter (its error message), or None where it can or where torch
    is not installed (the tests then skip on the missing torch)."""
    if importlib.util.find_spec("torch") is None:
        return None
    if not FREE_THREADED or sys._is_gil_enabled():
        return _torch_compile_error()
    from python_children import run_code

    code = inspect.getsource(_torch_compile_error) + "print(_torch_compile_error() or '')\n"
    return run_code(code, env={**os.environ, "PYTHON_GIL": "1"}, capture_output=True).stdout.strip() or None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    if not item.get_closest_marker("torch_compile"):
        return
    if ISOLATED_REPORT not in os.environ and _isolated_marker(item):
        return  # the child process that runs the test probes
    if reason := torch_compile_refusal():
        pytest.skip(reason)


def wide_task(tmp_path, objects=80, atoms="dense", initial_atoms=1, extra_effects=False):
    """A four-state task whose two high-slot goals require IW(2) from the initial state."""
    import mymyr

    text = f"O {objects}\nP 1\nF 2 cell\nSI 0\nFI {initial_atoms}\n"
    text += "".join(f"0 {i // objects} {i % objects}\n" for i in range(initial_atoms))
    text += f"G 2\n0 1 {objects - 1} {objects - 1}\n0 1 {objects - 1} {objects - 2}\nA 3\n"
    for i in range(2):
        a, b = -objects, -objects + i
        text += f"set{i} 0\nL 1\n0 0 {a} {b}\nE 1\n0\nL 0\nF {2 if extra_effects else 1}\n0 1 {a} {b}\n"
        if extra_effects:
            text += f"0 1 {a + 1} {b}\n"
    text += "touch 2\nL 1\n0 1 0 1\nE 1\n0\nL 0\nF 1\n0 1 0 1\n"
    path = tmp_path / "wide.txt"
    path.write_text(text)
    return mymyr.Task.from_text(path, atoms=atoms)


@pytest.fixture(params=["p01-medium", "p05-medium"])
def rovers_task(request):
    import mymyr

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    directory = ROOT / "tests/data/ipc/rovers-ipc/test"
    return mymyr.Task.from_pddl(directory / "domain.pddl", directory / f"{request.param}.pddl", atoms="dense")


@pytest.fixture(scope="session")
def blocksworld_wide():
    """Blocksworld with 69 blocks: dense rows of more than 64 words."""
    import mymyr

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    directory = ROOT / "tests/data/ipc/blocksworld-ipc/test"
    return mymyr.Task.from_pddl(directory / "domain.pddl", directory / "p10-medium.pddl", atoms="dense")


def random_task(tmp_path, seed, numeric=False, objects=4, **options):
    """A seeded random task: unary, binary and nullary fluents, add and delete effects. numeric: with a counter that
    actions change and that preconditions and the goal compare."""
    import random

    import mymyr

    rng = random.Random(seed)
    arities = [1, 1, 2, 0]
    text = f"O {objects}\nP {len(arities)}\n" + "".join(f"F {a} p{i}\n" for i, a in enumerate(arities))
    if numeric:
        text += "N 1\nF 0 total\n"

    def ground(i):
        return " ".join([str(i), *(str(rng.randrange(objects)) for _ in range(arities[i]))])

    def literal(params, positive):
        i = rng.randrange(len(arities))
        # a parameter, or (rarely, and always without parameters) a constant object
        terms = [str(rng.randrange(params)) if params and rng.random() < 0.9 else str(-rng.randrange(objects) - 1)
                 for _ in range(arities[i])]
        return " ".join([str(i), str(int(positive)), *terms]) + "\n"

    initial = sorted({ground(rng.randrange(len(arities))) for _ in range(6)})
    text += f"SI 0\nFI {len(initial)}\n" + "".join(f"{a}\n" for a in initial)
    if numeric:
        text += "NI 1\n0 0\n"
    goal = sorted({ground(rng.randrange(len(arities))) for _ in range(rng.randint(2, 5))})
    text += f"G {len(goal)}\n" + "".join(f"{a.split()[0]} 1 {' '.join(a.split()[1:])}\n" for a in goal)
    if numeric:
        text += f"NG 1\n>= 1 f 0 1 c {rng.randint(0, 2)}\nM none\n"
    schemas = 5
    text += f"A {schemas}\n"
    for s in range(schemas):
        params = rng.randint(1, 2)
        pre = [literal(params, rng.random() < 0.8) for _ in range(rng.randint(0, 2))]
        eff = [literal(params, rng.random() < 0.65) for _ in range(rng.randint(1, 3))]
        text += f"a{s} {params}\nL {len(pre)}\n" + "".join(pre)
        if numeric:
            change = rng.choice(["increase", "increase", "decrease", None])
            text += "NC 1\n<= 1 f 0 1 c 2\n" if change == "increase" else (
                "NC 1\n>= 1 f 0 1 c 1\n" if change == "decrease" else "NC 0\n")
        text += "E 1\n0\nL 0\n" + ("NC 0\n" if numeric else "") + f"F {len(eff)}\n" + "".join(eff)
        if numeric:
            text += (f"NE 1\n{change} 0 1 c 1\n" if change else "NE 0\n") + "NA -\n"
    path = tmp_path / f"random-{seed}-{int(numeric)}.txt"
    path.write_text(text)
    return mymyr.Task.from_text(path, **options)


def reference_liw_pass(task, k, landmarks, start=None):
    """LIW(k) from the definition, on the public successor function: one rank per landmark atom and BOT; a successor
    is kept when it has a tuple of atoms of size <= k that is new for one of the ranks it holds, among the tuples with
    an added atom for a rank its parent holds too. Returns (solved, expanded, generated, plan length)."""
    from itertools import combinations

    start = task.initial_state if start is None else start

    def ranks(state):
        return {i for i, atom in enumerate(landmarks) if state.holds(atom)} or {len(landmarks)}

    def tuples(atoms):
        if len(atoms) < k - 1:
            return []
        return [c for size in range(k + 1) for c in combinations(sorted(atoms), size)]

    marked = {(r, t) for r in ranks(start) for t in tuples(set(start.atom_slots()))}
    queue = [(start, 0)]
    expanded = generated = head = 0
    while head < len(queue):
        state, depth = queue[head]
        head += 1
        if task.is_goal(state):
            return True, expanded, generated, depth
        expanded += 1
        atoms, held = set(state.atom_slots()), ranks(state)
        for child in task.successor_states(state):
            generated += 1
            child_atoms = set(child.atom_slots())
            added = child_atoms - atoms
            if not added and child == state:
                continue
            all_tuples = tuples(child_atoms)
            new = {(r, t) for r in ranks(child) for t in all_tuples
                   if (r not in held or added.intersection(t)) and (r, t) not in marked}
            if new:
                marked |= new
                queue.append((child, depth + 1))
    return False, expanded, generated, -1


def random_landmarks(task, seed, count=3):
    """Atoms of states near the start, as landmarks."""
    import random

    rng = random.Random(seed)
    atoms = list(task.initial_state.atoms())
    for state in task.successor_states(task.initial_state):
        atoms += [a for a in state.atoms() if a not in atoms]
    return rng.sample(atoms, min(count, len(atoms)))


def successor_refusal(search, successors, max_bytes):
    """The pattern of a device search's refusal of a state whose successors exceed the context's memory."""
    room = rf"\d+ bytes \(max_bytes={max_bytes}\)"
    return (rf"^mymyr: {search}: a state has {successors} successors, which need (\d+ bytes of device memory; the CUDA "
            rf"context can still allocate {room}|more device memory than the CUDA context can still allocate \({room}\))\. "
            r"Raise the Context's max_bytes, or use the CPU search\.$")


def fan_task(tmp_path, objects):
    """A task whose initial state has objects * objects successors, one per pair of objects, all dead ends; the goal
    is the last pair's."""
    import mymyr

    n = objects
    text = f"O {n}\nP 3\nF 1 left\nF 1 right\nF 0 free\nSI 0\nFI 1\n2\nG 2\n0 1 {n - 1}\n1 1 {n - 1}\n"
    text += "A 1\npick 2\nL 1\n2 1\nE 1\n0\nL 0\nF 3\n2 0\n0 1 0\n1 1 1\n"
    path = tmp_path / "fan.txt"
    path.write_text(text)
    return mymyr.Task.from_text(path)


def symfan_task(tmp_path, objects, drop=True):
    """pick(?x ?y) adds left(x) and left(y): the initial state has objects * objects successors, of which
    objects * (objects + 1) / 2 are distinct ((a, b) and (b, a) lie far apart in the successor order); drop(?x) turns
    left(x) into done(x), a second layer with duplicates across parents. Goal: done(o[-1]) and left(o[-2])."""
    import mymyr

    n = objects
    text = f"O {n}\nP 3\nF 1 left\nF 0 free\nF 1 done\nSI 0\nFI 1\n1\nG 2\n2 1 {n - 1}\n0 1 {n - 2}\n"
    text += f"A {2 if drop else 1}\npick 2\nL 1\n1 1\nE 1\n0\nL 0\nF 3\n1 0\n0 1 0\n0 1 1\n"
    if drop:
        text += "drop 1\nL 1\n0 1 0\nE 1\n0\nL 0\nF 2\n0 0 0\n2 1 0\n"
    path = tmp_path / f"symfan-{n}-{int(drop)}.txt"
    path.write_text(text)
    return mymyr.Task.from_text(path)


def wide_fan_task(tmp_path, objects=1100):
    """Rows of objects * objects / 64 words or more: the initial state has `objects` successors; the goal follows
    the last of them."""
    import mymyr

    n = objects
    text = f"O {n}\nP 4\nF 1 picked\nF 0 free\nF 2 pad\nF 0 done\nSI 0\nFI 1\n1\nG 1\n3 1\n"
    text += "A 2\npick 1\nL 1\n1 1\nE 1\n0\nL 0\nF 3\n1 0\n0 1 0\n2 1 0 0\n"
    text += f"finish 0\nL 1\n0 1 {-n}\nE 1\n0\nL 0\nF 1\n3 1\n"
    path = tmp_path / "wide-fan.txt"
    path.write_text(text)
    return mymyr.Task.from_text(path, atoms="dense")
