"""Paired A/B timing of the flat relational encoder: a baseline and a candidate build, side by side.

Each build runs as a warmed persistent worker process (one per build and backend); every round times the same
workload on both, in alternating order, on identical serialized inputs, and the raw times of every round go to a
JSON-lines file. Before timing, the outputs of both sides on those inputs must be byte-identical (their digests are
compared), unless the workload says otherwise. The rounds of a workload are split into ``--blocks`` blocks, each on
fresh worker processes and targets servers of both sides, started, prepared and warmed in alternating order: a process
keeps some speed of its own for its whole life (its memory layout, its heap, which side took memory first), and only
new processes show it. Backends:

- ``cpu-native``: each build's ``mymyr_encoding_bench --targets-server`` on one task, N rows and seed (the bench makes
  the rows from a seeded walk); one ``run`` per side and round gives every metric of the report (core_us: one thread,
  graph-major; eight_threads_us; single_cpp_us: single-row calls; relation_us; actions_us: with expansion rows;
  reused_derived_us: supplied derived words; without_derived_us; simple_us). Both sides must report the same N and
  batch hash.
- ``cuda-native``: each build's ``mymyr_device_encoding_bench`` on rows written once by the driver, N (the
  workload's ``rows``) fixed per run: captured replay graph- and relation-major (``graph``, ``relation``: microseconds
  per replay) and the eager capacity call (``eager``). The bench is one process per run; a round is one run per side
  with ``device_rounds`` rounds of its own, whose median is the round's sample. Both sides must report the requested
  N, the same number of samples, matching device and host sizes, the same fill paths and scan width, and the same
  output sizes, and the workload hash (rows, task files and arguments) is recorded; otherwise the workload is not
  compared. Kernel and memset counts of the captured graphs are recorded, and a difference is flagged. A bench that
  reports output digests (FNV-1a of each layout's output block, after the eager encode and after replays) must report
  the same digests on both sides. With ``--device-server`` each block of rounds runs on one persistent bench process
  per side (``--server``), started in alternating order, instead of one process per round.
- ``python``: ``FlatRelationEncoder.encode`` on the CPU through each build's Python environment, input binding
  included: rows, task ids, history, goals, derived words and expansion rows as the workload asks.
- ``python-device``: the same on CUDA device rows (torch, ``--device``): ``exact`` (an eager call that sizes its
  arrays, synchronized), ``capacity`` (eager with capacities, synchronized) or ``replay`` (one capacity encode captured
  into a CUDA graph, replayed between CUDA events).
- ``relations-native``: each build's ``mymyr_relations_bench`` (the worked relation definition of
  ``encoding_ab_relations.py`` or one of its parts, ``definition``; ``extra_relations`` empty relations more) on the
  rows and inputs the driver writes once, as a persistent server per side and block: each round is one ``run`` per side
  (``calls`` encodes into buffers of the batch's exact sizes; its median is the round's sample). With
  ``"sides": {"baseline": {"bench_args": ["--reference"]}}`` and one build on both sides it compares the executor of
  definitions with the bench's hand-specialized encoder of the same definition; both must report the same digest.
- ``cold``: a fresh worker process per side and round (``python`` or ``python-device`` underneath): the process start
  up to an imported ``mymyr`` (``fresh_process_us``), loading the tasks (``load_us``), the first encoder construction
  (``first_bind_us``) and call (``first_call_us``, the device context upload included), the encoder of a different
  table and its first call (``second_bind_us``, ``second_call_us``), and the warm call (``warm_us``).

With ``--trace K`` every ``cuda-native`` and ``python-device`` workload is also traced once per side: a process of the
side runs under Nsight Systems (``--nsys``) with a profiler-API capture range around K warm calls (the device bench's
``trace K`` command: K eager encodes and K replays of each layout; a Python worker's ``trace`` command: K timed calls),
and the per-call counts of CUDA API calls (launches, graph launches, synchronizations, copies, memsets, allocations,
frees), of kernels and of copies on the device are compared: the ``trace`` metric passes when the candidate makes no
call of any of these kinds more often than the baseline. A Python worker also reports the CUDA caching allocator's
allocations per call (``torch.cuda.memory_stats``). Each block of rounds records the host load and, for device
workloads, the GPU's utilization and memory in use (its other clients are not listed under MPS) before and after.

Workloads are data (``--workloads``, default ``encoding_ab_workloads.json`` next to this file): a list of objects with
``name`` and ``backend`` and the fields of the backend; a list value of ``task``, ``rows``, ``history``, ``layout``,
``threads``, ``mode``, ``metric``, ``definition``, ``window`` or ``candidates`` expands the entry to every combination,
``{field}`` in the name standing for the field's value. A ``python`` / ``python-device`` workload may name its own setup, ``"setup": "file.py:function"``
(relative to this directory): ``function(workload, context)`` returns an object with ``call()`` (one timed call) and
``outputs()`` (a dict of NumPy arrays compared across sides), and ``"inputs": "file.py:function"`` makes the inputs
both sides read (``function(workload, context)`` returns a dict of arrays). ``"sides": {"baseline": {...},
"candidate": {...}}`` overrides workload fields per side, for instance a reference setup on one side. The
``*/relations/*`` workloads (``encoding_ab_relations.py``) encode relation definitions, so both sides need a build
that has them.

Decision per workload and metric, with at least 15 paired warm rounds: the paired ratio candidate / baseline of every
round, its median, and the 95% bootstrap interval of that median (``--bootstrap`` resamples, seeded; it draws blocks,
then rounds within each drawn block, so that the spread between processes widens the interval). The upper bound at
most 1.05 passes, a lower bound above 1.05 fails, anything else is inconclusive (repeat on an idle GPU or a pinned
CPU). A workload that is skipped, falls back to another backend, lacks a trace or whose sides disagree on N, hash,
status, backend or outputs is invalid, never a pass. A p95 of the candidate more than 10% above the baseline's is
flagged. The summary (``--summary``) holds the environment, both builds, and per workload the medians, p95s, ratio
interval, verdict and flags; ``--raw`` holds every round of every side.

    python bench/python/encoding_ab.py run --baseline BASE_ROOT --candidate CAND_ROOT --select 'cpu-native/*' \\
        --data DATA --rounds 15 --raw ab.jsonl --summary ab.json

A build root holds ``build/dev/mymyr_encoding_bench``, ``build/cuda/cuda/mymyr_device_encoding_bench``, ``.venv`` (CPU
Python) and ``.venv-rl`` (CUDA Python); ``--baseline-*`` and ``--candidate-*`` options name other paths. ``DATA``
contains ``pddl/`` and ``ipc/`` (tasks missing there are read from tests/data). ``--cpus`` pins both sides to the same
CPUs. The same root on both sides is an A/A run.
"""

import argparse
import fnmatch
import hashlib
import importlib.util
import itertools
import json
import os
import platform
import random
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIDES = ("baseline", "candidate")
MIN_ROUNDS = 15
BUDGET = 1.05
P95_BUDGET = 1.10
EXPANDED_FIELDS = ("task", "rows", "history", "layout", "threads", "mode", "metric", "definition", "window",
                   "candidates", "index", "extra_relations")
CPU_METRICS = ("core_us", "eight_threads_us", "single_cpp_us", "relation_us", "actions_us", "reused_derived_us",
               "without_derived_us", "simple_us", "action_core_us", "hgraph_us")
DEVICE_METRICS = ("graph", "relation", "eager")
NSYS = "/usr/local/bin/nsys"
TRACE_KINDS = ("launches", "graph_launches", "syncs", "copies", "memsets", "allocations", "frees", "kernels",
               "device_copies")
COLD_METRICS = ("fresh_process_us", "load_us", "first_bind_us", "first_call_us", "second_bind_us", "second_call_us",
                "warm_us")


def _cpu_bench_module():
    spec = importlib.util.spec_from_file_location("bench_cpu_encoding", HERE / "encoding.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TASKS = _cpu_bench_module().TASKS  # name -> (directory under the data root, problem)


def task_files(name, data):
    """(domain, problem) of a task of TASKS: under tests/data first, then under `data`."""
    directory, problem = TASKS[name]
    for base in (ROOT / "tests/data", Path(data) if data else None):
        if base is not None and (base / directory / f"{problem}.pddl").is_file():
            return base / directory / "domain.pddl", base / directory / f"{problem}.pddl"
    raise FileNotFoundError(f"no task files for {name} under tests/data or {data}")


# ================================================================================================ the Python worker


class Context:
    """What a setup function gets: the workload's tasks, inputs and device."""

    def __init__(self, workload, inputs, data, device):
        self.workload, self.inputs, self.data, self.device = workload, inputs, data, device

    def tasks(self):
        import mymyr

        names = self.workload["task"]
        names = names if isinstance(names, list) else names.split("+")
        out = []
        for name in names:
            domain, problem = task_files(name, self.data)
            out.append(mymyr.Task.from_pddl(str(domain), str(problem)))
        return out

    def table(self):
        from mymyr import rl

        tasks = self.tasks()
        return rl.TaskTable(tasks) if len(tasks) > 1 else rl.as_table(tasks[0])


def _walk_rows(source, count, seed, depth=64, patience=100):
    """Up to `count` distinct reachable states of seeded random walks, as u64 rows."""
    import numpy as np

    rng = random.Random(seed)
    seen, states, stale = set(), [], 0
    while len(states) < count and stale < patience:
        state, fresh = source.initial_state, False
        for _ in range(depth):
            if state not in seen:
                seen.add(state)
                states.append(state)
                fresh = True
                if len(states) >= count:
                    break
            successors = source.successor_states(state)
            if not successors:
                break
            state = rng.choice(successors)
        stale = 0 if fresh else stale + 1
    return np.ascontiguousarray(np.asarray(source.encode(states), dtype=np.uint64))


def make_inputs(workload, context):
    """The arrays of a legacy workload: `rows` u64 [N, W] (distinct walk states of every task of the table, interleaved
    and shuffled, tiled to N), `task_ids`, and as asked a history of H steps per row (masks of atoms of other walk
    states: the atoms two states share and those of a third that they lack, or with `"history_masks": "dense"` the
    atoms of one state and those of another that it lacks; dt counting down to 0, counts H, H-1 and H-2 in turn,
    actions from the rows' expansions), row goals and the rows' derived words."""
    import numpy as np
    from mymyr import rl

    rng = np.random.default_rng(workload.get("seed", 1))
    tasks = context.tasks()
    table = rl.TaskTable(tasks) if len(tasks) > 1 else rl.as_table(tasks[0])
    distinct = int(workload.get("distinct", 256))
    blocks, ids = [], []
    for index, source in enumerate(tasks):
        block = _walk_rows(source, max(1, distinct // len(tasks)), workload.get("seed", 1) + index)
        blocks.append(np.pad(block, ((0, 0), (0, table.words - block.shape[1]))))
        ids.append(np.full(len(block), index, np.int32))
    base, base_ids = np.concatenate(blocks), np.concatenate(ids)
    order = rng.permutation(len(base))
    base, base_ids = base[order], base_ids[order]
    n = int(workload["rows"])
    pick = np.arange(n) % len(base)
    arrays = {"rows": np.ascontiguousarray(base[pick]), "task_ids": np.ascontiguousarray(base_ids[pick])}
    steps = int(workload.get("history", 0))
    options = workload.get("options", {})
    if steps:
        other = lambda shift: base[(pick[:, None] + shift[None, :]) % len(base)]
        same_task = lambda shift: base_ids[(pick[:, None] + shift[None, :]) % len(base)] == base_ids[pick][:, None]
        h = np.arange(steps)
        if workload.get("history_masks", "sparse") == "dense":
            pos = other(h + 1)
            neg = other(h + 2) & ~pos
        else:
            pos = other(h + 1) & other(h + 2)
            neg = other(2 * h + 3) & ~pos
        keep = same_task(h + 1) & same_task(h + 2) & same_task(2 * h + 3)
        pos[~keep] = 0
        neg[~keep] = 0
        count = np.maximum(steps - (np.arange(n) % 3), 0).astype(np.int32)
        valid = h[None, :] < count[:, None]
        dt = np.where(valid, h[None, :] - count[:, None] + 1, 0).astype(np.int32)
        pos[~valid] = 0
        neg[~valid] = 0
        arrays.update(history_pos=pos, history_neg=neg, history_dt=dt, history_count=count)
        if options.get("history_actions"):
            expansion = rl.expand(table, base, base_ids)
            offsets = np.asarray(expansion.offsets)
            schema, binding = np.asarray(expansion.schema), np.asarray(expansion.binding)
            choice = rng.integers(0, 1 << 30, size=(n, steps))
            first, total = offsets[pick], offsets[pick + 1] - offsets[pick]
            at = first[:, None] + np.where(total[:, None] > 0, choice % np.maximum(total[:, None], 1), 0)
            has = (total[:, None] > 0) & valid
            arrays["history_schema"] = np.where(has, schema[at], -1).astype(np.int32)
            arrays["history_binding"] = np.where(has[..., None], binding[at], -1).astype(np.int32)
    if workload.get("goals"):
        arrays["goal_pos"] = np.ascontiguousarray(base[(pick + 7) % len(base)] & base[(pick + 11) % len(base)])
        arrays["goal_neg"] = np.ascontiguousarray(base[(pick + 13) % len(base)] & ~arrays["goal_pos"])
        mismatch = base_ids[(pick + 7) % len(base)] != base_ids[pick]
        arrays["goal_pos"][mismatch | (base_ids[(pick + 11) % len(base)] != base_ids[pick])] = 0
        arrays["goal_neg"][base_ids[(pick + 13) % len(base)] != base_ids[pick]] = 0
    if workload.get("derived") == "supply" and table.derived_words:
        expansion = rl.expand(table, arrays["rows"], arrays["task_ids"], derived=True)
        succ, derived = np.asarray(expansion.succ), np.asarray(expansion.derived)
        offsets = np.asarray(expansion.offsets)
        index = np.minimum(offsets[:-1], len(succ) - 1)
        # expansion.task_ids is per parent row: a successor's instance is its parent's
        succ_ids = np.repeat(np.asarray(expansion.task_ids), np.diff(offsets))
        arrays["rows"] = np.ascontiguousarray(succ[index][:, : table.words])
        arrays["task_ids"] = np.ascontiguousarray(succ_ids[index]).astype(np.int32)
        arrays["derived"] = np.ascontiguousarray(derived[index])
    return arrays


class LegacyCall:
    """`encoder.encode` on the workload's inputs: host arrays (`python`) or device tensors (`python-device`, mode
    exact, capacity or replay)."""

    def __init__(self, workload, context, *, table=None, encoder=None):
        from mymyr import encoding, rl

        self.workload = workload
        inputs = context.inputs
        table = context.table() if table is None else table
        options = dict(workload.get("options", {}))
        self.encoder = encoding.FlatRelationEncoder(table, **options) if encoder is None else encoder
        self.device = workload.get("device_rows", workload["backend"] == "python-device")
        self.mode = workload.get("mode", "exact")
        if self.device and workload.get("actions"):
            raise ValueError("expansion rows are timed on the host only")
        self.threads = int(workload.get("threads", 1))
        put = self._put if self.device else (lambda a: a)
        self.rows, self.task_ids = put(inputs["rows"]), put(inputs["task_ids"])
        kwargs = {}
        if "history_pos" in inputs:
            history = [put(inputs["history_pos"]), put(inputs["history_neg"]), put(inputs["history_dt"]),
                       put(inputs["history_count"])]
            if "history_schema" in inputs:
                history += [None, None, put(inputs["history_schema"]), put(inputs["history_binding"])]
            kwargs["history"] = tuple(history)
        if "goal_pos" in inputs:
            kwargs["goals"] = (put(inputs["goal_pos"]), put(inputs["goal_neg"]))
        if "derived" in inputs:
            kwargs["derived"] = put(inputs["derived"])
        if workload.get("actions"):
            kwargs["actions"] = rl.expand(table, inputs["rows"], inputs["task_ids"])
        if not self.device:
            kwargs["threads"] = self.threads
        self.kwargs = kwargs
        self.capacities = None
        if self.mode in ("capacity", "replay"):
            exact = self.encoder.encode(inputs["rows"], inputs["task_ids"], **{
                k: (v if k == "actions" else self._host_tree(v)) for k, v in kwargs.items() if k != "threads"})
            self.capacities = self._capacities(exact, len(inputs["rows"]))
        self.graph = self.out = None
        if self.mode == "replay":
            self._capture()

    @staticmethod
    def _host_tree(value):
        if isinstance(value, tuple):
            return tuple(LegacyCall._host_tree(v) for v in value)
        return value.cpu().numpy() if hasattr(value, "cpu") else value

    def _put(self, array):
        import numpy as np
        import torch

        if array.dtype == np.uint64:
            array = array.view(np.int64)
        return torch.as_tensor(array).to(f"cuda:{self._device_index()}").contiguous()

    def _device_index(self):
        return int(self.workload.get("device", 0))

    @staticmethod
    def _capacities(exact, n):
        """The exact sizes of a batch as capacities (each at least 1)."""
        arrays = exact.as_dict()
        caps = dict(graphs=n, entities=int(exact.entity_offsets[-1]), args=int(exact.relation_arg_offsets[-1]))
        if "target_offsets" in arrays:
            caps["targets"] = int(exact.target_offsets[-1])
        if "history_offsets" in arrays:
            caps["history"] = int(exact.history_offsets[-1])
        return {k: max(int(v), 1) for k, v in caps.items()}

    def _capture(self):
        import torch

        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.encoder.encode(self.rows, self.task_ids, capacities=self.capacities, **self.kwargs)
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.out = self.encoder.encode(self.rows, self.task_ids, capacities=self.capacities, **self.kwargs)
        self.stream.synchronize()

    def call(self):
        if self.mode == "replay":
            import torch

            replays = int(self.workload.get("replays", 10))
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(self.stream):
                start.record()
                for _ in range(replays):
                    self.graph.replay()
                stop.record()
            stop.synchronize()
            return start.elapsed_time(stop) * 1e3 / replays
        begin = time.perf_counter_ns()
        batch = self.encoder.encode(self.rows, self.task_ids, capacities=self.capacities, **self.kwargs)
        if self.device:
            import torch

            torch.cuda.synchronize(self._device_index())
        elapsed = (time.perf_counter_ns() - begin) / 1e3
        self.out = batch
        return elapsed

    def outputs(self):
        import numpy as np

        if self.out is None:
            self.call()
        if self.mode == "replay":
            self.stream.synchronize()
        arrays = {}
        for key, value in self.out.as_dict("numpy").items():
            arrays[key] = np.asarray(value)
        return arrays

    def close(self):
        if self.graph is not None:
            self.stream.synchronize()
            self.graph = None
        self.out = None


def _load_function(spec):
    path, _, name = spec.partition(":")
    module_spec = importlib.util.spec_from_file_location(Path(path).stem, HERE / path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, name)


def _digest(arrays):
    import numpy as np

    h = hashlib.sha256()
    for key in sorted(arrays):
        value = np.asarray(arrays[key])
        h.update(f"{key}:{value.dtype.str}:{value.shape}".encode())
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def _load_inputs(path):
    import numpy as np

    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def worker(data, device):
    """Reads JSON commands from stdin and answers each with one JSON line: `inputs` (make and save the inputs of a
    workload), `prepare` (set it up and return its output digest), `time` (`calls` timed calls), `cold` (the first-use
    timings of a fresh process), `release` and `quit`."""
    started = time.perf_counter_ns()
    import mymyr

    ready = {"ready": True, "version": mymyr.__version__, "module": str(Path(mymyr.__file__).resolve().parent),
             "import_us": (time.perf_counter_ns() - started) / 1e3, "pid": os.getpid(), "python": sys.version}
    print(json.dumps(ready), flush=True)
    prepared = {}
    for line in sys.stdin:
        command = json.loads(line)
        op = command["op"]
        try:
            if op == "quit":
                break
            workload = command.get("workload")
            if op == "inputs":
                context = Context(workload, None, data, device)
                maker = _load_function(workload["inputs"]) if "inputs" in workload else make_inputs
                arrays = maker(workload, context)
                import numpy as np

                np.savez(command["path"], **arrays)
                reply = {"arrays": {k: [str(v.dtype), list(v.shape)] for k, v in arrays.items()}}
            elif op == "prepare":
                context = Context(workload, _load_inputs(command["path"]), data, device)
                begin = time.perf_counter_ns()
                setup = _load_function(workload["setup"]) if "setup" in workload else LegacyCall
                call = setup(workload, context)
                call.call()
                prepared[command["id"]] = call
                reply = {"digest": _digest(call.outputs()), "prepare_us": (time.perf_counter_ns() - begin) / 1e3}
            elif op == "time":
                call = prepared[command["id"]]
                reply = {"times_us": [call.call() for _ in range(int(command["calls"]))]}
            elif op == "trace":
                reply = _trace_calls(prepared[command["id"]], int(command["calls"]), device)
            elif op == "cold":
                reply = cold(workload, _load_inputs(command["path"]), data, device)
            elif op == "release":
                call = prepared.pop(command["id"], None)
                if call is not None and hasattr(call, "close"):
                    call.close()
                reply = {}
            else:
                raise ValueError(f"unknown command {op}")
        except Exception as error:  # noqa: BLE001 - reported to the driver, which stops the workload
            import traceback

            reply = {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
        print(json.dumps(reply), flush=True)
    for call in prepared.values():
        if hasattr(call, "close"):
            call.close()


def _trace_calls(call, calls, device):
    """`calls` timed calls of a prepared device workload between torch.cuda.profiler.start and stop (a profiler with a
    profiler-API capture range sees exactly these), and the CUDA caching allocator's allocations during them."""
    import torch

    call.call()
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_stats(device).get("allocation.all.allocated", 0)
    torch.cuda.profiler.start()
    for _ in range(calls):
        call.call()
    torch.cuda.synchronize(device)
    torch.cuda.profiler.stop()
    after = torch.cuda.memory_stats(device).get("allocation.all.allocated", 0)
    return {"traced": calls, "torch_allocations": after - before}


def trace_counts(database, calls):
    """Per-call counts of an Nsight Systems export (SQLite): CUDA API calls by kind and in total by name, kernels and
    copies on the device."""
    connection = sqlite3.connect(database)
    try:
        def rows(query):
            try:
                return connection.execute(query).fetchall()
            except sqlite3.OperationalError:  # the table is missing when the trace holds no such activity
                return []

        names = dict(rows("SELECT id, value FROM StringIds"))
        api = {}
        for (name_id,) in rows("SELECT nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
            name = names.get(name_id, str(name_id)).split("_v")[0]
            api[name] = api.get(name, 0) + 1
        kinds = dict.fromkeys(TRACE_KINDS, 0)
        for name, count in api.items():
            if name.startswith(("cudaGraphLaunch", "cuGraphLaunch")):
                kinds["graph_launches"] += count
            elif name.startswith(("cudaLaunch", "cuLaunch")):
                kinds["launches"] += count
            elif "Synchronize" in name:
                kinds["syncs"] += count
            elif name.startswith(("cudaMemcpy", "cuMemcpy")):
                kinds["copies"] += count
            elif name.startswith(("cudaMemset", "cuMemset", "cuMemsetD")):
                kinds["memsets"] += count
            elif name.startswith(("cudaMalloc", "cuMemAlloc", "cuMemCreate", "cudaHostAlloc", "cuMemHostAlloc")):
                kinds["allocations"] += count
            elif name.startswith(("cudaFree", "cuMemFree", "cuMemRelease")):
                kinds["frees"] += count
        kinds["kernels"] = len(rows("SELECT 1 FROM CUPTI_ACTIVITY_KIND_KERNEL"))
        kinds["device_copies"] = len(rows("SELECT 1 FROM CUPTI_ACTIVITY_KIND_MEMCPY"))
    finally:
        connection.close()
    return {"per_call": {k: v / calls for k, v in kinds.items()},
            "api_per_call": {k: v / calls for k, v in sorted(api.items())}}


def gpu_state(device):
    """The GPU's utilization (%) and memory in use (MiB), or None without nvidia-smi."""
    try:
        done = subprocess.run(["nvidia-smi", f"--id={device}", "--query-gpu=utilization.gpu,memory.used",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    if done.returncode != 0:
        return None
    try:
        utilization, memory = (int(v) for v in done.stdout.strip().split(","))
    except ValueError:
        return None
    return {"utilization": utilization, "memory_mib": memory}


def cold(workload, inputs, data, device):
    """First-use timings in this (fresh) process: loading the tasks, the first encoder and call, an encoder of a
    different table (`second_task`) and its call, and a warm call."""
    from mymyr import encoding, rl

    clock = time.perf_counter_ns
    workload = dict(workload, mode="exact")
    begin = clock()
    context = Context(workload, inputs, data, device)
    table = context.table()
    second = Context(dict(workload, task=workload["second_task"]), None, data, device).tasks()[0]
    times = {"load_us": (clock() - begin) / 1e3}
    options = workload.get("options", {})
    begin = clock()
    encoder = encoding.FlatRelationEncoder(table, **options)
    times["first_bind_us"] = (clock() - begin) / 1e3
    call = LegacyCall(workload, context, table=table, encoder=encoder)
    times["first_call_us"] = call.call()
    begin = clock()
    other = encoding.FlatRelationEncoder(rl.as_table(second), **options)
    times["second_bind_us"] = (clock() - begin) / 1e3
    rows = _walk_rows(second, 4, 1)
    rows = call._put(rows) if call.device else rows
    begin = clock()
    other.encode(rows)
    if call.device:
        import torch

        torch.cuda.synchronize(call._device_index())
    times["second_call_us"] = (clock() - begin) / 1e3
    times["warm_us"] = statistics.median(call.call() for _ in range(int(workload.get("calls", 5))))
    times["digest"] = _digest(call.outputs())
    call.close()
    return times


# ================================================================================================ the decision


def percentile(values, q):
    """The q-th percentile of `values`, linear between closest ranks (NumPy's default)."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def decide(baseline, candidate, *, blocks=None, resamples=10000, seed=0, min_rounds=MIN_ROUNDS):
    """The verdict on paired samples (one per round and side): the medians and p95 of both sides, the median of the
    per-round ratios candidate / baseline with its 95% bootstrap interval, the verdict (pass: upper bound <= 1.05;
    fail: lower bound > 1.05; inconclusive otherwise; invalid with fewer than `min_rounds` rounds) and the flags.

    `blocks` gives the block of each round (the rounds of a block share their processes): the bootstrap then resamples
    blocks and, within each drawn block, its rounds, so that what differs between processes widens the interval."""
    if len(baseline) != len(candidate):
        raise ValueError("unpaired samples")
    out = {"rounds": len(baseline), "flags": []}
    if not baseline:
        return dict(out, verdict="invalid", reason="no rounds")
    ratios = [c / b for b, c in zip(baseline, candidate)]
    rng = random.Random(seed)
    groups = {}
    for block, ratio in zip(blocks or [0] * len(ratios), ratios):
        groups.setdefault(block, []).append(ratio)
    groups = list(groups.values())
    out["blocks"] = len(groups)

    def resample():
        drawn = rng.choices(groups, k=len(groups))
        return statistics.median(r for group in drawn for r in rng.choices(group, k=len(group)))

    medians = sorted(resample() for _ in range(resamples))
    low, high = percentile(medians, 2.5), percentile(medians, 97.5)
    out.update(baseline={"median": statistics.median(baseline), "p95": percentile(baseline, 95)},
               candidate={"median": statistics.median(candidate), "p95": percentile(candidate, 95)},
               ratio={"median": statistics.median(ratios), "low": low, "high": high})
    p95_ratio = out["candidate"]["p95"] / out["baseline"]["p95"]
    out["p95_ratio"] = p95_ratio
    if p95_ratio > P95_BUDGET:
        out["flags"].append(f"p95 regression {100 * (p95_ratio - 1):.1f}% (> {100 * (P95_BUDGET - 1):.0f}%)")
    if len(baseline) < min_rounds:
        out.update(verdict="invalid", reason=f"{len(baseline)} rounds, at least {min_rounds} are needed")
    elif high <= BUDGET:
        out["verdict"] = "pass"
    elif low > BUDGET:
        out["verdict"] = "fail"
    else:
        out.update(verdict="inconclusive", reason="repeat on an idle GPU or a pinned CPU")
    return out


# ================================================================================================ the driver


class WorkloadError(RuntimeError):
    """A workload that cannot be compared (a failed call, a mismatch between the sides); its result is invalid."""


class Side:
    """The paths of one build: CPU bench, device bench and the two Python environments."""

    def __init__(self, name, root, args):
        self.name = name
        root = Path(root).resolve()
        self.root = root
        pick = lambda option, default: Path(getattr(args, f"{name}_{option}") or default)
        self.cpu_bench = pick("cpu_bench", root / "build/dev/mymyr_encoding_bench")
        self.device_bench = pick("device_bench", root / "build/cuda/cuda/mymyr_device_encoding_bench")
        self.relations_bench = pick("relations_bench", root / "build/dev/mymyr_relations_bench")
        self.python = pick("python", root / ".venv/bin/python")
        self.python_rl = pick("python_rl", root / ".venv-rl/bin/python")
        self.label = getattr(args, f"{name}_label") or str(root)

    def describe(self):
        """The paths and the commit: of the root's own git checkout or worktree, or the first line of its COMMIT
        file."""
        commit = None
        if (self.root / ".git").exists():
            done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True)
            commit = done.stdout.strip() if done.returncode == 0 else None
        elif (self.root / "COMMIT").is_file():
            commit = (self.root / "COMMIT").read_text().split("\n")[0].strip()
        return {"label": self.label, "root": str(self.root), "commit": commit, "cpu_bench": str(self.cpu_bench),
                "device_bench": str(self.device_bench), "relations_bench": str(self.relations_bench),
                "python": str(self.python), "python_rl": str(self.python_rl)}


def _read_json(process):
    """The next JSON line of a process's output; other lines (a profiler's messages) are skipped."""
    while True:
        line = process.stdout.readline()
        if not line:
            process.wait()
            raise WorkloadError(f"the process exited with status {process.returncode}")
        if line.lstrip().startswith("{"):
            return json.loads(line)


def _nsys(output, nsys=NSYS):
    """The command prefix of a trace: Nsight Systems, CUDA API and activities only, the profiler-API range."""
    return [str(nsys), "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none", "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop", "--export=sqlite", "--force-overwrite=true", "-o", str(output)]


def _pinned(command, cpus):
    return ["taskset", "-c", cpus, *command] if cpus else command


class Worker:
    """A persistent Python worker of one side (this file's `worker` command under the side's interpreter)."""

    def __init__(self, python, args, prefix=()):
        begin = time.perf_counter_ns()
        command = [*prefix, str(python), str(Path(__file__).resolve()), "worker", "--device", str(args.device)]
        if args.data:
            command += ["--data", str(args.data)]
        self.process = subprocess.Popen(_pinned(command, args.cpus), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, cwd=ROOT)
        self.info = self._read()
        self.info["fresh_process_us"] = (time.perf_counter_ns() - begin) / 1e3

    def _read(self):
        return _read_json(self.process)

    def request(self, **command):
        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()
        reply = self._read()
        if "error" in reply:
            raise WorkloadError(f"{reply['error']}\n{reply.get('traceback', '')}")
        return reply

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self.process.stdin.flush()
            except BrokenPipeError:
                pass
        self.process.stdin.close()
        self.process.wait()
        self.process.stdout.close()


def normalized(workload):
    """A workload with its layout and history in its encoder options and its timed calls per round (by default
    200 for one row, 50 up to 256 rows, 20 up to 1,024 and 5 above)."""
    options = dict(workload.get("options", {}))
    if "layout" in workload:
        options["layout"] = workload["layout"]
    if workload.get("history") and workload["backend"] != "cuda-native":
        options["history"] = True
    rows = int(workload.get("rows", 1))
    calls = workload.get("calls") or (200 if rows == 1 else 50 if rows <= 256 else 20 if rows <= 1024 else 5)
    return dict(workload, options=options, calls=calls)


def expand(entries):
    """The workloads of the entries: a list value of an expanded field gives one workload per value (every
    combination), `{field}` in the name standing for the value."""
    out = []
    for entry in entries:
        varying = [k for k in EXPANDED_FIELDS if isinstance(entry.get(k), list)]
        for values in itertools.product(*(entry[k] for k in varying)):
            workload = dict(entry, **dict(zip(varying, values)))
            workload["name"] = entry["name"].format(**workload)
            out.append(normalized(workload))
    names = [w["name"] for w in out]
    if len(set(names)) != len(names):
        raise ValueError(f"workload names repeat: {sorted({n for n in names if names.count(n) > 1})}")
    return out


class Run:
    """One A/B run: the sides, the raw file and the results."""

    def __init__(self, args):
        self.args = args
        self.sides = {name: Side(name, getattr(args, name), args) for name in SIDES}
        self.raw = open(args.raw, "w") if args.raw else None
        self.results = []
        self.workers = {}
        self.makers = {}
        self.workdir = Path(tempfile.mkdtemp(prefix="encoding-ab-", dir=args.workdir))
        self.inputs = {}
        self.environment = {}

    def write_raw(self, **record):
        if self.raw:
            self.raw.write(json.dumps(dict(record, time=time.time(), load=os.getloadavg())) + "\n")
            self.raw.flush()

    def block_record(self, workload, block, event):
        """The host load (and the GPU's state for a device workload) at the start or end of a block of rounds."""
        record = {"workload": workload["name"], "event": event, "block": block, "load": os.getloadavg()}
        if workload["backend"] in ("cuda-native", "python-device") or workload.get("under") == "python-device":
            record["gpu"] = gpu_state(self.args.device)
        self.write_raw(**record)
        self.environment.setdefault(workload["name"], []).append(
            {k: record[k] for k in ("event", "block", "load", "gpu") if k in record})

    def result(self, workload, metric, samples=None, *, blocks=None, invalid=None, checks=None, extra=None):
        record = {"workload": workload["name"], "backend": workload["backend"], "metric": metric,
                  "checks": checks or {}, **(extra or {})}
        if workload["name"] in self.environment:
            record["environment"] = self.environment[workload["name"]]
        if invalid is not None:
            record.update(verdict="invalid", reason=invalid, rounds=0, flags=[])
        else:
            record.update(decide(samples["baseline"], samples["candidate"], blocks=blocks,
                                 resamples=self.args.bootstrap, seed=self.args.seed, min_rounds=self.args.min_rounds))
        self.results.append(record)
        ratio = record.get("ratio")
        shown = f"{ratio['median']:.4f} [{ratio['low']:.4f}, {ratio['high']:.4f}]" if ratio else "-"
        flags = "; ".join(record["flags"])
        print(f"{record['verdict']:>12}  {workload['name']} {metric}: ratio {shown} "
              f"{record.get('reason', '')} {flags}".rstrip(), flush=True)

    def trace_result(self, workload, counts):
        """The `trace` verdict of a workload from the per-call counts of both sides: pass when the candidate makes no
        call of any kind more often than the baseline, fail otherwise, invalid when a side traced nothing."""
        record = {"workload": workload["name"], "backend": workload["backend"], "metric": "trace", "checks": {},
                  "trace": counts, "rounds": 1, "flags": []}
        per_side = {side: dict(counts[side]["per_call"]) for side in SIDES}
        for side in SIDES:
            if "torch_allocations" in counts[side]:
                per_side[side]["torch_allocations"] = counts[side]["torch_allocations"]
        if any(not (c["kernels"] or c["launches"] or c["graph_launches"]) for c in per_side.values()):
            record.update(verdict="invalid", reason="a side's trace holds no launch")
        else:
            more = {k: [per_side["baseline"][k], v] for k, v in per_side["candidate"].items()
                    if v > per_side["baseline"].get(k, 0) + 1e-9}
            fewer = {k: [v, per_side["candidate"].get(k, 0)] for k, v in per_side["baseline"].items()
                     if per_side["candidate"].get(k, 0) + 1e-9 < v}
            record.update(verdict="fail" if more else "pass", more=more, fewer=fewer)
            if more:
                record["flags"].append(f"more calls per call: {more}")
        self.results.append(record)
        print(f"{record['verdict']:>12}  {workload['name']} trace: {record.get('reason', '')} "
              f"{'; '.join(record['flags'])}".rstrip(), flush=True)

    def trace_python(self, workload, path):
        """Each side's worker under Nsight Systems: the workload prepared, then `--trace` calls inside the profiler
        range."""
        calls = int(self.args.trace)
        counts = {}
        for side in SIDES:
            output = self.workdir / f"trace-{side}-{len(self.results)}"
            worker = Worker(self.sides[side].python_rl, self.args, prefix=_nsys(output, self.args.nsys))
            try:
                worker.request(op="prepare", id=workload["name"], path=str(path),
                               workload=self.per_side(workload, side))
                reply = worker.request(op="trace", id=workload["name"], calls=calls)
            finally:
                worker.close()
            counts[side] = trace_counts(f"{output}.sqlite", calls)
            counts[side]["torch_allocations"] = reply["torch_allocations"] / calls
        self.trace_result(workload, counts)

    def order(self, round_index):
        return SIDES if round_index % 2 == 0 else SIDES[::-1]

    def blocks(self):
        """The rounds split into `--blocks` consecutive blocks of near-equal size, each a range of round indices."""
        count = max(1, min(self.args.blocks, self.args.rounds))
        bounds = [self.args.rounds * b // count for b in range(count + 1)]
        return [range(bounds[b], bounds[b + 1]) for b in range(count)]

    # --- Python workers

    def worker(self, side, interpreter, *, fresh=False):
        """The persistent worker of a side and interpreter; `fresh` replaces it with a new process."""
        key = (side, interpreter)
        if fresh and key in self.workers:
            self.workers.pop(key).close()
        if key not in self.workers:
            python = self.sides[side].python if interpreter == "cpu" else self.sides[side].python_rl
            self.workers[key] = Worker(python, self.args)
        return self.workers[key]

    def input_file(self, workload, interpreter):
        """The inputs of `workload`, made once and read by both sides. A process of the baseline's environment of
        its own makes them, so that the two timed workers have the same history (making the inputs grows a
        process's heap, and a worker that made them times large batches faster than one that did not)."""
        fields = {k: workload.get(k) for k in ("task", "rows", "distinct", "seed", "history", "history_masks",
                                               "goals", "derived", "inputs", "window", "candidates", "definition")}
        fields["history_actions"] = bool(workload.get("options", {}).get("history_actions"))
        key = json.dumps(fields, sort_keys=True)
        if key not in self.inputs:
            path = self.workdir / f"inputs-{len(self.inputs)}.npz"
            if interpreter not in self.makers:
                baseline = self.sides["baseline"]
                self.makers[interpreter] = Worker(baseline.python if interpreter == "cpu" else baseline.python_rl,
                                                  self.args)
            self.makers[interpreter].request(op="inputs", workload=workload, path=str(path))
            self.inputs[key] = path
        return self.inputs[key]

    def per_side(self, workload, side):
        return dict(workload, **workload.get("sides", {}).get(side, {}))

    def run_python(self, workload):
        """Each block of rounds on fresh workers of both sides, started in alternating order: prepare (the output
        digests of the sides and of every block must agree), warm up, then alternating timed rounds."""
        interpreter = "cpu" if workload["backend"] == "python" else "rl"
        path = self.input_file(workload, interpreter)
        samples, blocks, digests = {side: [] for side in SIDES}, [], {}
        calls = int(workload.get("calls", 5))
        for block, rounds in enumerate(self.blocks()):
            prepared = []
            self.block_record(workload, block, "start")
            try:
                for side in self.order(block):  # which side allocates first alternates too
                    worker = self.worker(side, interpreter, fresh=True)
                    reply = worker.request(op="prepare", id=workload["name"], path=str(path),
                                           workload=self.per_side(workload, side))
                    prepared.append(side)
                    if digests.setdefault(side, reply["digest"]) != reply["digest"]:
                        return self.result(workload, "call_us", invalid=f"the {side} outputs differ between blocks",
                                           checks={"digests": digests})
                if workload.get("equal_outputs", True) and digests["baseline"] != digests["candidate"]:
                    return self.result(workload, "call_us", invalid="the outputs of the two sides differ",
                                       checks={"digests": digests})
                for side in self.order(block):
                    for _ in range(self.args.warmup):
                        self.worker(side, interpreter).request(op="time", id=workload["name"], calls=calls)
                for round_index in rounds:
                    for position, side in enumerate(self.order(round_index)):
                        times = self.worker(side, interpreter).request(op="time", id=workload["name"], calls=calls)
                        value = statistics.median(times["times_us"])
                        samples[side].append(value)
                        self.write_raw(workload=workload["name"], metric="call_us", round=round_index, block=block,
                                       side=side, position=position, value_us=value, calls_us=times["times_us"])
                    blocks.append(block)
            finally:
                for side in prepared:
                    self.worker(side, interpreter).request(op="release", id=workload["name"])
                self.block_record(workload, block, "end")
        self.result(workload, "call_us", samples, blocks=blocks, checks={"digests": digests})
        if self.args.trace and workload["backend"] == "python-device":
            self.trace_python(workload, path)

    def run_cold(self, workload):
        underlying = workload.get("under", "python")
        interpreter = "cpu" if underlying == "python" else "rl"
        path = self.input_file(dict(workload, backend=underlying), interpreter)
        samples = {m: {side: [] for side in SIDES} for m in COLD_METRICS}
        digests = set()
        for round_index in range(self.args.rounds):
            for position, side in enumerate(self.order(round_index)):
                python = self.sides[side].python if interpreter == "cpu" else self.sides[side].python_rl
                worker = Worker(python, self.args)
                try:
                    reply = worker.request(op="cold", path=str(path),
                                           workload=dict(self.per_side(workload, side), backend=underlying,
                                                         device_rows=underlying == "python-device"))
                finally:
                    worker.close()
                reply["fresh_process_us"] = worker.info["fresh_process_us"]
                digests.add(reply.pop("digest"))
                for metric in COLD_METRICS:
                    samples[metric][side].append(reply[metric])
                self.write_raw(workload=workload["name"], metric="cold", round=round_index, side=side,
                               position=position, **reply)
        for metric in COLD_METRICS:
            if len(digests) > 1 and workload.get("equal_outputs", True):
                self.result(workload, metric, invalid="the outputs of the two sides differ")
            else:
                self.result(workload, metric, samples[metric])

    # --- the native benches

    def run_cpu_native(self, workloads):
        """For each block of rounds, a fresh targets server per side for the workloads of one (task, rows, seed); each
        round's report gives every metric they ask for."""
        first = workloads[0]
        domain, problem = task_files(first["task"], self.args.data)
        n, seed = int(first["rows"]), int(first.get("seed", 1))
        samples = {w["name"]: {side: [] for side in SIDES} for w in workloads}
        blocks = []
        checks = {"N": {}, "hash": {}}
        try:
            for block, rounds in enumerate(self.blocks()):
                servers = {}
                self.block_record(first, block, "start")
                try:
                    for side in self.order(block):
                        command = [str(self.sides[side].cpu_bench), "--targets-server", str(domain), str(problem),
                                   str(n), str(seed)]
                        servers[side] = subprocess.Popen(_pinned(command, self.args.cpus), text=True,
                                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                    for round_index in [*range(-self.args.warmup, 0), *rounds]:
                        reports = {}
                        for position, side in enumerate(self.order(round_index)):
                            server = servers[side]
                            server.stdin.write("run\n")
                            server.stdin.flush()
                            line = server.stdout.readline()
                            if not line:
                                raise WorkloadError(f"the {side} targets server exited with status {server.wait()}")
                            reports[side] = json.loads(line)
                            if round_index >= 0:
                                self.write_raw(workload=f"cpu-native/{first['task']}/{n}", round=round_index,
                                               block=block, side=side, position=position, report=reports[side])
                        for side in SIDES:
                            checks["N"].setdefault(side, set()).add(reports[side]["N"])
                            checks["hash"].setdefault(side, set()).add(reports[side]["hash"])
                        if reports["baseline"]["N"] != n or reports["candidate"]["N"] != n:
                            raise WorkloadError(f"the servers report N {reports['baseline']['N']} and "
                                                f"{reports['candidate']['N']}, the run asks for {n}")
                        if reports["baseline"]["hash"] != reports["candidate"]["hash"]:
                            raise WorkloadError("the two sides encode different batches (hash "
                                                f"{reports['baseline']['hash']} != {reports['candidate']['hash']})")
                        if round_index < 0:
                            continue
                        for workload in workloads:
                            for side in SIDES:
                                value = reports[side].get(workload["metric"])
                                if value is None:
                                    raise WorkloadError(f"the {side} report has no {workload['metric']}")
                                samples[workload["name"]][side].append(value)
                        blocks.append(block)
                finally:
                    for server in servers.values():
                        if server.poll() is None:
                            try:
                                server.stdin.write("quit\n")
                                server.stdin.flush()
                            except BrokenPipeError:
                                pass
                        server.stdin.close()
                        server.wait()
                        server.stdout.close()
                    self.block_record(first, block, "end")
        except WorkloadError as error:
            for workload in workloads:
                self.result(workload, workload["metric"], invalid=str(error))
            return
        for workload in workloads[1:]:
            self.environment[workload["name"]] = self.environment.get(first["name"], [])
        plain = {k: {s: sorted(v) for s, v in by_side.items()} for k, by_side in checks.items()}
        for workload in workloads:
            self.result(workload, workload["metric"], samples[workload["name"]], blocks=blocks, checks=plain)

    def run_cuda_native(self, workload):
        """Alternating runs of both sides' device bench on the same rows file and arguments."""
        import numpy as np

        domain, problem = task_files(workload["task"], self.args.data)
        distinct = int(workload.get("distinct", 256))
        path = self.input_file(dict(workload, backend="python", rows=distinct, history=0, goals=False, derived=None),
                               "cpu")
        with np.load(path) as data:
            rows = np.ascontiguousarray(data["rows"], dtype=np.uint64)
        rows_file = self.workdir / f"rows-{path.stem}.u64"
        if not rows_file.exists():
            rows.tofile(rows_file)
        n = int(workload["rows"])
        replays = int(workload.get("replays", 10))
        device_rounds = int(workload.get("device_rounds", 5))
        arguments = ["--domain", str(domain), "--problem", str(problem), "--rows", str(rows_file), "--words",
                     str(rows.shape[1]), "--n", str(n), "--rounds", str(device_rounds), "--replays", str(replays),
                     "--device", str(self.args.device)]
        if workload.get("secondary"):
            arguments += ["--secondary-problem", str(task_files(workload["secondary"], self.args.data)[1])]
        if workload.get("history"):
            arguments += ["--history", str(int(workload["history"]))]
        arguments += [str(a) for a in workload.get("bench_args", [])]
        h = hashlib.sha256()
        for part in (rows_file.read_bytes(), Path(domain).read_bytes(), Path(problem).read_bytes(),
                     json.dumps(arguments[4:], sort_keys=True).encode()):
            h.update(part)
        workload_hash = h.hexdigest()
        metrics = workload.get("metrics", list(DEVICE_METRICS))
        samples = {m: {side: [] for side in SIDES} for m in metrics}
        facts = {side: None for side in SIDES}
        flags = []
        blocks = []
        servers = {}

        def start(side, prefix=()):
            command = [*prefix, str(self.sides[side].device_bench), *arguments, "--server"]
            server = subprocess.Popen(_pinned(command, self.args.cpus), text=True, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            reply = _read_json(server)
            if "error" in reply:
                raise WorkloadError(f"the {side} device bench failed: {reply['error']}")
            return server

        def stop(server):
            if server.poll() is None:
                try:
                    server.stdin.write("quit\n")
                    server.stdin.flush()
                except BrokenPipeError:
                    pass
            server.stdin.close()
            server.wait()
            server.stdout.close()
            server.stderr.close()

        def one(side):
            if self.args.device_server:
                servers[side].stdin.write("run\n")
                servers[side].stdin.flush()
                result = _read_json(servers[side])
                if "error" in result:
                    raise WorkloadError(f"the {side} device bench failed: {result['error']}")
                return result
            command = _pinned([str(self.sides[side].device_bench), *arguments], self.args.cpus)
            done = subprocess.run(command, capture_output=True, text=True, check=False)
            try:
                result = json.loads(done.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                raise WorkloadError(f"the {side} device bench gave no result: {done.stderr.strip()[:300]}")
            if done.returncode != 0 or "error" in result:
                raise WorkloadError(f"the {side} device bench failed: {result.get('error', done.returncode)}")
            return result

        schedule = list(enumerate(self.blocks())) if self.args.device_server else [(0, range(self.args.rounds))]
        try:
            for block, rounds in schedule:
                self.block_record(workload, block, "start")
                try:
                    if self.args.device_server:
                        for side in self.order(block):
                            servers[side] = start(side)
                    for round_index in [*range(-self.args.warmup, 0), *rounds]:
                        results = {}
                        for position, side in enumerate(self.order(round_index)):
                            result = results[side] = one(side)
                            if round_index >= 0:
                                self.write_raw(workload=workload["name"], round=round_index, block=block, side=side,
                                               position=position, workload_hash=workload_hash, result=result)
                        for side, result in results.items():
                            fact = self._device_facts(result, n, device_rounds, metrics, replays)
                            if facts[side] is None:
                                facts[side] = fact
                            elif fact != facts[side]:
                                raise WorkloadError(f"the {side} device bench changed between runs: {facts[side]} -> "
                                                    f"{fact}")
                        compared = {k: v for k, v in facts["baseline"].items() if k != "launches"}
                        if compared != {k: v for k, v in facts["candidate"].items() if k != "launches"}:
                            raise WorkloadError(f"the sides differ: {facts['baseline']} != {facts['candidate']}")
                        if round_index < 0:
                            continue
                        for metric in metrics:
                            scale = 1 if metric == "eager" else replays
                            for side in SIDES:
                                samples[metric][side].append(
                                    statistics.median(results[side]["times_us"][metric]) / scale)
                        blocks.append(block)
                finally:
                    for side in list(servers):
                        stop(servers.pop(side))
                    self.block_record(workload, block, "end")
        except WorkloadError as error:
            for metric in metrics:
                self.result(workload, metric, invalid=str(error), extra={"workload_hash": workload_hash})
            return
        if facts["baseline"]["launches"] != facts["candidate"]["launches"]:
            flags.append(f"launches differ: {facts['baseline']['launches']} -> {facts['candidate']['launches']}")
        for side in SIDES:
            unequal = [k for k, (eager, replay) in facts[side]["digests"].items() if eager != replay]
            if unequal:
                flags.append(f"the {side} replay digests differ from the eager ones: {unequal}")
        for metric in metrics:
            self.result(workload, metric, samples[metric], blocks=blocks, checks=facts,
                        extra={"workload_hash": workload_hash, "device_flags": flags})
            self.results[-1]["flags"] += flags
        if self.args.trace:
            counts = {}
            try:
                for side in SIDES:
                    output = self.workdir / f"trace-{side}-{len(self.results)}"
                    server = start(side, _nsys(output, self.args.nsys))
                    try:
                        server.stdin.write(f"trace {int(self.args.trace)}\n")
                        server.stdin.flush()
                        reply = _read_json(server)
                        if "error" in reply:
                            raise WorkloadError(f"the {side} device bench failed: {reply['error']}")
                    finally:
                        stop(server)
                    counts[side] = trace_counts(f"{output}.sqlite", int(self.args.trace))
            except WorkloadError as error:
                self.result(workload, "trace", invalid=str(error))
                return
            self.trace_result(workload, counts)

    def run_relations_native(self, workload):
        """Both sides' relations bench as persistent servers per block of rounds, on the inputs written once."""
        import numpy as np

        path = self.input_file(dict(workload, backend="python"), "cpu")
        directory = self.workdir / f"raw-{path.stem}"
        with np.load(path) as data:
            arrays = {k: data[k] for k in data.files}
        if not directory.exists():
            directory.mkdir()
            for name, array in arrays.items():
                words = ("rows", "previous", "log_pos", "log_neg")
                kind = np.uint64 if array.dtype in (np.uint64, np.int64) and name in words else np.int32
                np.ascontiguousarray(array, dtype=kind).tofile(directory / name)
        names = workload["task"] if isinstance(workload["task"], list) else workload["task"].split("+")
        files = [task_files(name, self.args.data) for name in names]
        n, words = arrays["rows"].shape
        arguments = ["--domain", str(files[0][0])]
        for _, problem in files:
            arguments += ["--problem", str(problem)]
        arguments += ["--inputs", str(directory), "--n", str(n), "--words", str(words),
                      "--window", str(arrays["trace_dt"].shape[1]), "--candidates", str(arrays["cand_objects"].shape[1]),
                      "--definition", workload.get("definition", "worked"),
                      "--layout", workload.get("options", {}).get("layout", "graph"),
                      "--index", workload.get("index", "int32"), "--threads", str(int(workload.get("threads", 1))),
                      "--calls", str(int(workload.get("calls", 5))),
                      "--extra-relations", str(int(workload.get("extra_relations", 0)))]
        if "log_binding" in arrays:
            arguments += ["--binding-width", str(arrays["log_binding"].shape[2])]
        h = hashlib.sha256()
        for part in (path.read_bytes(), *(Path(f).read_bytes() for pair in files for f in pair),
                     json.dumps(arguments[2:], sort_keys=True).encode()):
            h.update(part)
        workload_hash = h.hexdigest()
        samples, blocks, digests = {side: [] for side in SIDES}, [], {}
        try:
            for block, rounds in enumerate(self.blocks()):
                servers = {}
                self.block_record(workload, block, "start")
                try:
                    for side in self.order(block):
                        side_workload = self.per_side(workload, side)
                        command = [str(self.sides[side].relations_bench), *arguments,
                                   *[str(a) for a in side_workload.get("bench_args", [])]]
                        servers[side] = subprocess.Popen(_pinned(command, self.args.cpus), text=True,
                                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                        ready = _read_json(servers[side])
                        if "error" in ready:
                            raise WorkloadError(f"the {side} relations bench failed: {ready['error']}")
                        if digests.setdefault(side, ready["digest"]) != ready["digest"]:
                            raise WorkloadError(f"the {side} outputs differ between blocks")
                    if workload.get("equal_outputs", True) and digests["baseline"] != digests["candidate"]:
                        raise WorkloadError(f"the outputs of the two sides differ: {digests}")
                    for round_index in [*range(-self.args.warmup, 0), *rounds]:
                        for position, side in enumerate(self.order(round_index)):
                            servers[side].stdin.write("run\n")
                            servers[side].stdin.flush()
                            reply = _read_json(servers[side])
                            if "error" in reply or reply["digest"] != digests[side]:
                                raise WorkloadError(f"the {side} relations bench failed: {reply}")
                            if round_index < 0:
                                continue
                            value = statistics.median(reply["times_us"])
                            samples[side].append(value)
                            self.write_raw(workload=workload["name"], metric="call_us", round=round_index,
                                           block=block, side=side, position=position, value_us=value,
                                           calls_us=reply["times_us"])
                        if round_index >= 0:
                            blocks.append(block)
                finally:
                    for server in servers.values():
                        if server.poll() is None:
                            try:
                                server.stdin.write("quit\n")
                                server.stdin.flush()
                            except BrokenPipeError:
                                pass
                        server.stdin.close()
                        server.wait()
                        server.stdout.close()
                    self.block_record(workload, block, "end")
        except WorkloadError as error:
            self.result(workload, "call_us", invalid=str(error), extra={"workload_hash": workload_hash})
            return
        self.result(workload, "call_us", samples, blocks=blocks, checks={"digests": digests},
                    extra={"workload_hash": workload_hash})

    @staticmethod
    def _device_facts(result, n, rounds, metrics, replays):
        """What both sides of a device run must agree on, and the launch counts of their captured graphs."""
        if result["n"] != n or result["replays"] != replays:
            raise WorkloadError(f"the device bench ran N {result['n']}, {result['replays']} replays; "
                                f"the run asks for {n}, {replays}")
        counts = {m: len(result["times_us"].get(m, [])) for m in metrics}
        if any(c != rounds for c in counts.values()):
            raise WorkloadError(f"the device bench gives {counts} samples; the run asks for {rounds} each")
        layouts = [k for k in ("graph", "relation", "graph_given", "relation_given") if k in result]
        if not all(result[k]["sizes_match"] for k in layouts):
            raise WorkloadError("the device's sizes differ from the host encoder's")
        backend = {k: {f: result[k][f] for f in ("thread_fills", "group_fills", "warp_fills", "wide", "cells",
                                                 "relations")} for k in layouts}
        sizes = {k: {f: result[k][f] for f in ("entities", "tuples", "args", "targets", "history", "output_bytes",
                                               "scratch_bytes")} for k in layouts}
        launches = {k: {f: result[k][f] for f in ("kernels", "memsets", "other_nodes")} for k in layouts}
        digests = {k: (result[k].get("digest"), result[k].get("replay_digest")) for k in layouts}
        return {"n": result["n"], "words": result["words"], "instances": result["instances"], "samples": counts,
                "backend": backend, "sizes": sizes, "launches": launches, "digests": digests}

    # --- everything

    def run(self, workloads):
        native = {}
        for workload in workloads:
            if workload["backend"] == "cpu-native":
                native.setdefault((workload["task"], workload["rows"], workload.get("seed", 1)), []).append(workload)
        done = set()
        for workload in workloads:
            backend = workload["backend"]
            try:
                if backend == "cpu-native":
                    key = (workload["task"], workload["rows"], workload.get("seed", 1))
                    if key not in done:
                        done.add(key)
                        self.run_cpu_native(native[key])
                elif backend == "cuda-native":
                    self.run_cuda_native(workload)
                elif backend in ("python", "python-device"):
                    self.run_python(workload)
                elif backend == "cold":
                    self.run_cold(workload)
                elif backend == "relations-native":
                    self.run_relations_native(workload)
                else:
                    raise WorkloadError(f"unknown backend {backend}")
            except (WorkloadError, FileNotFoundError) as error:
                self.result(workload, workload.get("metric", "call_us"), invalid=str(error).strip())

    def close(self):
        for worker in (*self.workers.values(), *self.makers.values()):
            worker.close()
        if self.raw:
            self.raw.close()

    def summary(self):
        info = {side: s.describe() for side, s in self.sides.items()}
        for (side, interpreter), worker in self.workers.items():
            info[side][f"python_{interpreter}"] = worker.info
        verdicts = [r["verdict"] for r in self.results]
        return {
            "host": socket.gethostname(), "platform": platform.platform(), "cpus": os.cpu_count(),
            "pinned_cpus": self.args.cpus, "device": self.args.device, "gpu": _gpu_name(self.args.device),
            "load_end": os.getloadavg(), "rounds": self.args.rounds, "warmup": self.args.warmup,
            "bootstrap": self.args.bootstrap, "seed": self.args.seed, "budget": BUDGET, "p95_budget": P95_BUDGET,
            "sides": info, "results": self.results,
            "counts": {v: verdicts.count(v) for v in ("pass", "fail", "inconclusive", "invalid")},
        }


def _gpu_name(device):
    try:
        done = subprocess.run(["nvidia-smi", f"--id={device}", "--query-gpu=name,driver_version",
                               "--format=csv,noheader"], capture_output=True, text=True, check=False)
        return (done.stdout.strip() or None) if done.returncode == 0 else None
    except OSError:
        return None


def select(workloads, patterns, backends):
    out = []
    for workload in workloads:
        if backends and workload["backend"] not in backends:
            continue
        if patterns and not any(fnmatch.fnmatchcase(workload["name"], p) for p in patterns):
            continue
        out.append(workload)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="time the selected workloads on both sides (the default command)")
    work = sub.add_parser("worker", help="a Python worker (started by the driver)")
    work.add_argument("--data", type=Path)
    work.add_argument("--device", type=int, default=0)
    listing = sub.add_parser("list", help="list the workloads")
    for p in (run, listing):
        p.add_argument("--workloads", type=Path, default=HERE / "encoding_ab_workloads.json")
        p.add_argument("--select", nargs="*", default=[], help="fnmatch patterns of workload names")
        p.add_argument("--backends", nargs="*", default=[])
    run.add_argument("--baseline", type=Path, required=True, help="the baseline's build root")
    run.add_argument("--candidate", type=Path, required=True, help="the candidate's build root")
    for side in SIDES:
        for option in ("cpu-bench", "device-bench", "relations-bench", "python", "python-rl", "label"):
            run.add_argument(f"--{side}-{option}")
    run.add_argument("--data", type=Path, help="a directory with pddl/ and ipc/ task data")
    run.add_argument("--rounds", type=int, default=MIN_ROUNDS)
    run.add_argument("--warmup", type=int, default=1, help="untimed rounds before the paired rounds of each block")
    run.add_argument("--blocks", type=int, default=4,
                     help="split the rounds into this many blocks, each on fresh workers and targets servers")
    run.add_argument("--min-rounds", type=int, default=MIN_ROUNDS)
    run.add_argument("--bootstrap", type=int, default=10000)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--cpus", help="pin every process of both sides to these CPUs (taskset -c). Single-thread "
                     "workloads take one CPU: over a set of CPUs the side that runs second in a round can run much "
                     "slower (a position effect the paired rounds turn into wide intervals); multi-thread ones "
                     "take physical cores without their SMT siblings")
    run.add_argument("--device", type=int, default=0)
    run.add_argument("--raw", type=Path, help="JSON lines of every round of every side")
    run.add_argument("--summary", type=Path, help="the summary as JSON")
    run.add_argument("--workdir", type=Path, help="where the serialized inputs go (default: TMPDIR)")
    run.add_argument("--device-server", action="store_true",
                     help="cuda-native blocks of rounds on persistent device bench processes (--server)")
    run.add_argument("--trace", type=int, default=0,
                     help="trace this many warm calls per side of every device workload (Nsight Systems)")
    run.add_argument("--nsys", default=NSYS, help="the Nsight Systems command line tool")
    args = parser.parse_args(argv)
    if args.command == "worker":
        worker(args.data, args.device)
        return 0
    if args.command is None:
        parser.error("choose run, list or worker")
    workloads = select(expand(json.loads(args.workloads.read_text())), args.select, args.backends)
    if args.command == "list":
        for workload in workloads:
            print(workload["name"])
        return 0
    if not workloads:
        parser.error("no workload selected")
    runner = Run(args)
    try:
        runner.run(workloads)
    finally:
        runner.close()
    summary = runner.summary()
    if args.summary:
        args.summary.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
