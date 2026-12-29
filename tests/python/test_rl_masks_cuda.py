"""Action masks and label-mode environments on a CUDA device, equal to the host's bit for bit.

- rl.applicable_schemas / applicable_objects / is_applicable on CUDA torch tensors == on host rows (random walks of
  the small tasks, tables, a suite, invalid labels, prefixes and bindings; tasks the kernels do not run take the host
  functions); the host errors for the same inputs; the torch ops (status bits instead of errors, fakes under
  torch.compile, CUDA graph capture);
- BatchedEnv(actions="label") on the device == on the CPU (random walks with invalid labels, autoreset with
  next_task_ids, final states, per-env goal masks, a suite), and BatchedEnv.capture of label steps (a policy of the
  mask ops) == the eager steps == the CPU env.

GPU only (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_masks_cuda.py
"""

import numpy as np
import pytest

import mymyr
from mymyr import rl
from conftest import ROOT, SMALL_TASKS, cuda_graph, no_host_waits, text_task, walk
import numeric_levels_task

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")

DEVICE_TASKS = ["blocks__probBLOCKS-8-0", "gripper__prob05", "logistics00__probLOGISTICS-6-1", "depot__p02"]


def gpu():
    if not torch.cuda.is_available():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    try:
        import mymyr.cuda as mc
    except ImportError:
        pytest.skip("mymyr was built without the CUDA backend")
    if not mc.available():
        pytest.skip("mymyr sees no CUDA device")
    return torch.device("cuda", 0)


def numeric_task():
    return mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-counters.txt"))


def arities(table):
    """Per row's domain: the schema arities ([S] per domain; a TaskSuite: per global instance id)."""
    if isinstance(table, rl.TaskSuite):
        return [[s.arity for s in table[g].formalism.schemas] for g in range(len(table))]
    task = table if isinstance(table, mymyr.Task) else table[0]
    return [s.arity for s in task.formalism.schemas]


def row_arities(table, ids, n):
    a = arities(table)
    if isinstance(table, rl.TaskSuite):
        return [a[int(ids[i])] for i in range(n)]
    return [a] * n


def compare(table, rows, ids=None, seed=3):
    """The three functions on device rows == on host rows; returns how many labels were applicable."""
    dev = gpu()
    host = np.ascontiguousarray(np.asarray(rows).view(np.int64)).copy()
    d_rows = torch.from_numpy(host).to(dev)
    d_ids = None if ids is None else torch.from_numpy(np.asarray(ids, np.int32)).to(dev)
    h_ids = None if ids is None else np.asarray(ids, np.int32)
    actual = rl.applicable_schemas(table, d_rows, d_ids)
    assert actual.device == dev and actual.dtype == torch.bool
    expected = np.asarray(rl.applicable_schemas(table, host, h_ids))
    np.testing.assert_array_equal(actual.cpu().numpy(), expected)
    n = host.shape[0]
    per_row = row_arities(table, h_ids, n)
    S = max(len(a) for a in per_row)
    width = max([max(a, default=0) for a in per_row] + [1])
    O = table.max_objects if not isinstance(table, mymyr.Task) else table.num_objects
    rng = np.random.default_rng(seed)
    exp = rl.expand(table, host, h_ids, witness_pruning=False)
    offsets, schemas, bindings = np.asarray(exp.offsets), np.asarray(exp.schema), np.asarray(exp.binding)
    applicable = 0
    for depth in range(width):
        for query in range(3):
            schema = rng.integers(-1, S + 1, n).astype(np.int32)
            for i in range(n):
                if 0 <= schema[i] < len(per_row[i]) and per_row[i][schema[i]] <= depth:
                    schema[i] = -1  # the host functions raise for a depth at or past the arity
            prefix = rng.integers(-1, O + 1, (n, width)).astype(np.int32)
            if query == 0:  # prefixes of applicable labels
                for i in range(n):
                    js = [j for j in range(offsets[i], offsets[i + 1]) if per_row[i][schemas[j]] > depth]
                    if js:
                        j = js[rng.integers(len(js))]
                        schema[i], prefix[i, :bindings.shape[1]] = schemas[j], bindings[j]
            pre = prefix if depth else None
            want = np.asarray(rl.applicable_objects(table, host, schema, pre, depth, h_ids))
            got = rl.applicable_objects(table, d_rows, torch.from_numpy(schema).to(dev),
                                        None if pre is None else torch.from_numpy(pre).to(dev), depth, d_ids)
            np.testing.assert_array_equal(got.cpu().numpy(), want, err_msg=f"depth {depth} query {query}")
    for query in range(3):
        schema = rng.integers(-1, S + 1, n).astype(np.int32)
        binding = rng.integers(-1, O + 1, (n, width)).astype(np.int32)
        if query < 2:
            for i in range(n):
                if offsets[i + 1] > offsets[i]:
                    j = rng.integers(offsets[i], offsets[i + 1])
                    schema[i], binding[i, :bindings.shape[1]] = schemas[j], bindings[j]
                    if query == 1 and per_row[i][schema[i]]:  # a valid label with one object changed
                        binding[i, rng.integers(per_row[i][schema[i]])] = rng.integers(O)
        want = np.asarray(rl.is_applicable(table, host, schema, binding, h_ids))
        got = rl.is_applicable(table, d_rows, torch.from_numpy(schema).to(dev), torch.from_numpy(binding).to(dev),
                               d_ids)
        np.testing.assert_array_equal(got.cpu().numpy(), want)
        applicable += int(want.sum())
        scalar = int(schema[0])
        np.testing.assert_array_equal(
            rl.is_applicable(table, d_rows, scalar, torch.from_numpy(binding).to(dev), d_ids).cpu().numpy(),
            np.asarray(rl.is_applicable(table, host, scalar, binding, h_ids)))
    # the torch ops: the same masks, status 0
    h = rt.register(table)
    mask, status = rt.applicable_schemas(h, d_rows, d_ids)
    assert int(status) == 0
    np.testing.assert_array_equal(mask.cpu().numpy(), expected)
    return applicable


@pytest.mark.parametrize("name", SMALL_TASKS + ["numeric"])
def test_device_masks_equal_host_on_walks(name):
    task = numeric_task() if name == "numeric" else text_task(name)
    states = walk(task, steps=6, walks=3)
    compare(task, task.encode(states))
    if name in DEVICE_TASKS:
        assert rt.fast_unsupported(task, actions="label") == ""
        dense = text_task(name, atoms="dense")
        compare(dense, dense.encode(walk(dense, steps=6, walks=3)))


def test_device_masks_tables_and_suites():
    gpu()
    blocks = rl.TaskTable([text_task("blocks__probBLOCKS-8-0")])
    suite = rl.TaskSuite.group([text_task("gripper__prob05"), text_task("blocks__probBLOCKS-8-0"),
                                text_task("logistics00__probLOGISTICS-6-1")])
    for table in (blocks, suite):
        env = rt.BatchedEnv(table, 24, task_ids=torch.arange(24) % len(table), seed=7, max_steps=5)
        for _ in range(4):
            env.step()
        ids = None if len(table) == 1 else env.task_ids.numpy()
        assert compare(table, env.states.numpy(), ids) > 0
    # a suite with an instance the kernels do not run: the host functions
    mixed = rl.TaskSuite.group([text_task("gripper__prob05"), text_task("openstacks-opt08-adl__p03")])
    ids = np.array([0, 1, 1, 0], np.int32)
    compare(mixed, rl.initial_states(mixed, ids), ids)


def test_device_masks_errors_and_status():
    dev = gpu()
    task = text_task("blocks__probBLOCKS-8-0")
    host = np.ascontiguousarray(np.asarray(task.encode(walk(task, steps=3, walks=1))).view(np.int64)).copy()
    rows = torch.from_numpy(host).to(dev)
    n = host.shape[0]
    h = rt.register(task)
    schema = next(i for i, s in enumerate(task.formalism.schemas) if s.arity >= 2)
    arity = task.formalism.schemas[schema].arity
    sch = torch.full((n,), schema, dtype=torch.int32, device=dev)
    # depth at the arity: the host's ValueError; status bit 8 in the op
    with pytest.raises(ValueError, match="depth must be below the schema arity"):
        rl.applicable_objects(task, rows, sch, torch.zeros((n, arity), dtype=torch.int32, device=dev), arity)
    _, status = rt.applicable_objects(h, rows, sch, torch.zeros((n, arity), dtype=torch.int32, device=dev), arity)
    assert int(status) == 8
    # narrow bindings
    narrow = torch.zeros((n, arity - 1), dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="binding width must be at least the schema arity"):
        rl.is_applicable(task, rows, sch, narrow)
    assert int(rt.is_applicable(h, rows, sch, narrow)[1]) == 16
    # task ids outside the table, atom bits past the instance's slots
    table = rl.TaskTable([task, task])
    bad_ids = torch.tensor([0, 2] + [1] * (n - 2), dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="task id 2 of row 1 is outside"):
        rl.applicable_schemas(table, rows, bad_ids)
    assert int(rt.applicable_schemas(rt.register(table), rows, bad_ids)[1]) == 1
    slots = task.num_atoms
    if slots % 64:
        bad = host.copy()
        bad[0, slots // 64] |= np.int64(1) << np.int64(63)
        d_bad = torch.from_numpy(bad).to(dev)
        with pytest.raises(ValueError, match="atom slots"):
            rl.applicable_schemas(task, d_bad)
        assert int(rt.applicable_schemas(h, d_bad)[1]) == 2
    # the scalar checks and the inputs' devices
    with pytest.raises(ValueError, match="num_objects"):
        rl.applicable_objects(task, rows, sch, None, 0, num_objects=0)
    with pytest.raises(ValueError, match="prefix"):
        rl.applicable_objects(task, rows, sch, None, 1)
    with pytest.raises(TypeError, match="CUDA"):
        rl.applicable_objects(task, rows, sch.cpu(), None, 0)
    with pytest.raises(TypeError, match="int32"):
        rl.is_applicable(task, rows, sch, torch.zeros((n, arity), dtype=torch.int64, device=dev))
    with pytest.raises(ValueError, match="shape"):
        rl.is_applicable(task, rows, sch[:1], torch.zeros((n, arity), dtype=torch.int32, device=dev))
    empty = rl.applicable_schemas(task, rows[:0])
    assert tuple(empty.shape) == (0, task.num_schemas) and empty.device == dev


def against_expansion(table, rows, ids=None):
    """The device's masks of numeric rows == the labels of an unpruned expansion of those rows."""
    dev = gpu()
    d_rows = torch.from_numpy(np.ascontiguousarray(np.asarray(rows).view(np.int64)).copy()).to(dev)
    d_ids = None if ids is None else torch.from_numpy(np.asarray(ids, np.int32)).to(dev)
    exp = rl.expand(table, np.asarray(rows).view(np.uint64), ids, witness_pruning=False)
    offsets, schemas, bindings = np.asarray(exp.offsets), np.asarray(exp.schema), np.asarray(exp.binding)
    n = len(offsets) - 1
    with no_host_waits():
        h = rt.register(table)
    rl.applicable_schemas(table, d_rows, d_ids)  # (uploads the table)
    with no_host_waits():
        mask, status = rt.applicable_schemas(h, d_rows, d_ids)
    assert int(status) == 0
    np.testing.assert_array_equal(mask.cpu().numpy(), np.asarray(rl.schema_masks(exp)))
    arity = row_arities(table, ids, n)
    O = table.num_objects if isinstance(table, mymyr.Task) else table.max_objects
    for s in range(mask.shape[1]):
        have = [i for i in range(n) if s < len(arity[i])]
        sch = torch.full((n,), s, dtype=torch.int32, device=dev)
        for depth in range(min((arity[i][s] for i in have), default=0)):
            prefix = np.zeros((n, depth), np.int32)
            for i in have:
                js = offsets[i] + np.flatnonzero(schemas[offsets[i]:offsets[i + 1]] == s)
                prefix[i] = bindings[js[i % len(js)], :depth] if len(js) else i % O
            pre = torch.from_numpy(prefix).to(dev) if depth else None
            with no_host_waits():
                got, status = rt.applicable_objects(h, d_rows, sch, pre, depth, d_ids)
            assert int(status) == 0
            want = np.asarray(rl.prefix_masks(exp, np.full(n, s, np.int32), prefix if depth else None, depth))
            np.testing.assert_array_equal(got.cpu().numpy()[:, :want.shape[1]], want, err_msg=f"{s}/{depth}")
    # every label of the expansion, and each with its objects shifted by one
    of = np.repeat(np.arange(n), np.diff(offsets))
    if not len(of):
        return 0
    labels = {(int(i), int(schemas[j]), tuple(bindings[j, :arity[i][schemas[j]]].tolist()))
              for j, i in enumerate(of)}
    for shift in (0, 1):
        binding = np.where(bindings >= 0, (bindings + shift) % O, 0).astype(np.int32)
        want = [(int(i), int(schemas[j]), tuple(binding[j, :arity[i][schemas[j]]].tolist())) in labels
                for j, i in enumerate(of)]
        take = torch.from_numpy(of).to(dev)
        label_rows = d_rows[take]
        label_ids = None if d_ids is None else d_ids[take]
        sch = torch.from_numpy(schemas.astype(np.int32)).to(dev)
        bound = torch.from_numpy(binding).to(dev)
        rl.is_applicable(table, label_rows, sch, bound, label_ids)
        with no_host_waits():
            got, status = rt.is_applicable(h, label_rows, sch, bound, label_ids)
        assert int(status) == 0
        np.testing.assert_array_equal(got.cpu().numpy(), want)
    return len(labels)


RULES = """(define (domain rules)
  (:requirements :typing :adl :numeric-fluents :action-costs)
  (:types item) (:predicates (done ?x - item) (hot ?x - item) (next ?x ?y - item))
  (:functions (f ?x - item) (g ?x - item) (divisor ?x - item) (total-cost))
  (:action change :parameters (?x ?y - item)
    :precondition (>= (f ?x) 0)
    :effect (and (done ?x) (scale-down (f ?x) (divisor ?y))))
  (:action conflict :parameters (?x ?y - item)
    :precondition (next ?x ?y)
    :effect (and (assign (f ?x) 1) (increase (f ?y) 2)))
  (:action undefined :parameters (?x - item)
    :precondition (not (done ?x))
    :effect (and (done ?x) (increase (g ?x) 1)))
  (:action spread :parameters (?x - item)
    :precondition (<= (f ?x) 40)
    :effect (and (hot ?x) (increase (total-cost) 1)
                 (when (hot ?x) (assign (g ?x) (/ (f ?x) (divisor ?x))))
                 (forall (?y - item) (when (next ?x ?y) (increase (f ?y) (f ?x)))))))"""
RULES_PROBLEM = """(define (problem rules-p) (:domain rules) (:objects a b c d - item)
  (:init (next a b) (next b c) (next c a) (next c c) (= (f a) 1) (= (f b) 2) (= (f c) 3) (= (g b) 1)
         (= (divisor a) 0) (= (divisor b) 1) (= (divisor c) 2) (= (total-cost) 0))
  (:goal (and (done a) (>= (f c) 5))) (:metric minimize (total-cost)))"""


def rules_task(problem=RULES_PROBLEM):
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    return mymyr.Task(mymyr.Domain.from_string(RULES).instantiate_string(problem))


@pytest.mark.parametrize("name", ["cs-counters", "cs-drone", "cs-sailing", "m-fo-counters", "cs-ext-plant-watering"])
def test_device_numeric_masks_equal_expansion(name):
    gpu()
    task = mymyr.Task.from_text(str(ROOT / f"tests/data/numeric_tasks/{name}.txt"))
    assert rt.fast_unsupported(task) == ""
    assert against_expansion(task, task.encode(walk(task, steps=8, walks=3))) > 0


def test_device_numeric_effect_rules():
    """Conflicting effects, undefined values and divisions by zero, in conditional and universal effects too."""
    gpu()
    smaller = RULES_PROBLEM.replace("a b c d - item", "a b c - item").replace("(= (f c) 3)", "(= (f c) 4)")
    table = rl.TaskTable([rules_task(), rules_task(smaller)])
    for k in range(2):
        states = walk(table[k], steps=6, walks=3)
        assert compare(table[k], table[k].encode(states)) > 0
        assert against_expansion(table[k], table[k].encode(states)) > 0
    ids = np.arange(32, dtype=np.int32) % 2
    env = rt.BatchedEnv(table, 32, task_ids=torch.from_numpy(ids), seed=5, max_steps=6)
    for _ in range(5):
        env.step()
    assert compare(table, env.states.numpy(), env.task_ids.numpy()) > 0
    assert against_expansion(table, env.states.numpy(), env.task_ids.numpy()) > 0
    # beside a classical domain
    suite = rl.TaskSuite.group([table[0], text_task("gripper__prob05")])
    ids = np.arange(16, dtype=np.int32) % 2
    env = rt.BatchedEnv(suite, 16, task_ids=torch.from_numpy(ids), seed=3, max_steps=8)
    for _ in range(4):
        env.step()
    assert compare(suite, env.states.numpy(), env.task_ids.numpy()) > 0
    assert against_expansion(suite, env.states.numpy(), env.task_ids.numpy()) > 0


POWERS = """(define (domain powers) (:requirements :strips :numeric-fluents :conditional-effects)
  (:predicates (p ?o) (done)) (:functions (n) (zero))
  (:action divide :parameters () :precondition ()
    :effect (and (done) (forall (?y) (when (p ?y) (scale-down (n) (n))))))
  (:action subtract :parameters () :precondition () :effect (forall (?y) (when (p ?y) (decrease (n) (n)))))
  (:action multiply :parameters () :precondition () :effect (forall (?y) (when (p ?y) (scale-up (n) (zero)))))
  (:action square :parameters () :precondition () :effect (scale-up (n) (n))))"""


def test_device_numeric_effects_through_an_undefined_value():
    """Several effects on one function whose value passes through inf / inf, inf - inf or inf * 0: a modification needs
    a value in the state before the action only, so the action applies and leaves the function without a value."""
    dev = gpu()
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    problem = """(define (problem powers-p) (:domain powers) (:objects x y z)
      (:init (p x) (p y) (p z) (= (n) 1e200) (= (zero) 0)) (:goal (done)))"""
    task = mymyr.Task(mymyr.Domain.from_string(POWERS).instantiate_string(problem), numeric_storage="f64")
    initial = np.ascontiguousarray(np.asarray(task.encode([task.initial_state])).view(np.uint64))
    squared = np.asarray(rl.expand(task, initial).succ)[3:]  # n = inf
    rows = np.ascontiguousarray(np.concatenate((initial, squared, np.asarray(rl.expand(task, squared).succ))))
    n = len(rows)
    want = rl.expand(task, rows)
    assert np.diff(np.asarray(want.offsets))[1] == 4  # every action applies where n is infinite
    d_rows = torch.from_numpy(rows.view(np.int64).copy()).to(dev)
    got = rl.expand(task, d_rows)
    for f in ("succ", "schema", "binding", "offsets"):
        a, b = np.asarray(getattr(want, f)), getattr(got, f).cpu().numpy()
        np.testing.assert_array_equal(b.view(a.dtype), a, err_msg=f)
    assert compare(task, rows) > 0
    assert against_expansion(task, rows) > 0
    for actions in ("index", "label"):
        host_env = rt.BatchedEnv(task, n, actions=actions, autoreset=False)
        dev_env = rt.BatchedEnv(task, n, device=dev, actions=actions, autoreset=False)
        for schema in range(task.num_schemas):
            host_env.reset()
            dev_env.reset()
            host_env.states.copy_(torch.from_numpy(rows.view(np.int64).copy()))
            dev_env.states.copy_(d_rows)
            host_env.refresh()
            dev_env.refresh()
            if actions == "label":
                sch = torch.full((n,), schema, dtype=torch.int32)
                binding = torch.zeros((n, host_env.label_width), dtype=torch.int32)
                a, b = host_env.step((sch, binding)), dev_env.step((sch.to(dev), binding.to(dev)))
            else:
                action = torch.full((n,), schema, dtype=torch.int64)
                a, b = host_env.step(action), dev_env.step(action.to(dev))
            expect_equal(host_env, dev_env, a, b, (actions, schema))
        dev_env.check_errors()


def test_jax_masks_of_numeric_rows():
    """The masks of numeric rows under jit on the GPU, is_applicable's scratch for conditional effects included."""
    gpu()
    jax = pytest.importorskip("jax")
    rj = pytest.importorskip("mymyr.rl.jax")
    try:
        device = jax.devices("gpu")[0]
    except RuntimeError:
        pytest.skip("JAX sees no GPU")
    task = rules_task()
    rows = np.ascontiguousarray(np.asarray(task.encode(walk(task, steps=6, walks=3))))
    n = len(rows)
    exp = rl.expand(task, rows, witness_pruning=False)
    offsets = np.asarray(exp.offsets)
    of = np.repeat(np.arange(n), np.diff(offsets))
    states = jax.device_put(rows.view(np.uint32).reshape(n, -1), device)
    schemas, status = jax.jit(lambda x: rj.applicable_schemas(task, x))(states)
    assert int(status) == 0
    np.testing.assert_array_equal(np.asarray(schemas), np.asarray(rl.schema_masks(exp)))
    for s in range(task.num_schemas):
        got, status = jax.jit(lambda x: rj.applicable_objects(task, x, s, None, 0))(states)
        assert int(status) == 0
        want = np.asarray(rl.prefix_masks(exp, np.full(n, s, np.int32), None, 0))
        np.testing.assert_array_equal(np.asarray(got), want)
    binding = np.asarray(exp.binding)
    call = jax.jit(lambda x, s, b: rj.is_applicable(task, x, s, b))
    for shift in (0, 1):
        moved = np.where(binding >= 0, (binding + shift) % task.num_objects, -1).astype(np.int32)
        want = np.asarray(rl.is_applicable(task, rows[of], np.asarray(exp.schema, np.int32), moved))
        got, status = call(states[of], np.asarray(exp.schema, np.int32), moved)
        assert int(status) == 0
        np.testing.assert_array_equal(np.asarray(got), want)
    assert len(of)


COUNTS = """(define (domain counts)
  (:requirements :typing :numeric-fluents)
  (:types item) (:functions (f ?x - item))
  (:action add :parameters (?x - item) :precondition (>= (f ?x) 0) :effect (increase (f ?x) 1000)))"""


@pytest.mark.parametrize("values", [(0, 2147483000), (2147483000, 0), (0, 0)])
def test_device_masks_of_values_beyond_int32(values):
    """A successor value that is not an int32 (i32 storage): the device reports it where the host raises, which is
    where the host's search meets such an action before one that applies."""
    dev = gpu()
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    problem = f"""(define (problem counts-p) (:domain counts) (:objects a b - item)
      (:init (= (f a) {values[0]}) (= (f b) {values[1]})) (:goal (>= (f a) 5000)))"""
    task = mymyr.Task(mymyr.Domain.from_string(COUNTS).instantiate_string(problem), numeric_storage="i32")
    host = np.ascontiguousarray(np.asarray(task.encode([task.initial_state])).view(np.int64)).copy()
    rows = torch.from_numpy(host).to(dev)
    h = rt.register(task)
    zero, sch = np.zeros(1, np.int32), torch.zeros(1, dtype=torch.int32, device=dev)
    calls = {
        "schemas": (lambda x: rl.applicable_schemas(task, x), lambda x: rt.applicable_schemas(h, x)),
        "objects": (lambda x: rl.applicable_objects(task, x, sch if x is rows else zero, None, 0),
                    lambda x: rt.applicable_objects(h, x, sch, None, 0)),
    }
    for o in range(2):
        label = np.full((1, 1), o, np.int32)
        bound = torch.from_numpy(label).to(dev)
        calls[f"label {o}"] = (lambda x, label=label, bound=bound:
                               rl.is_applicable(task, x, sch if x is rows else zero, bound if x is rows else label),
                               lambda x, bound=bound: rt.is_applicable(h, x, sch, bound))
    raised = []
    for name, (function, op) in calls.items():
        try:
            want = np.asarray(function(host))
        except OverflowError:
            raised.append(name)
            with pytest.raises(OverflowError, match="int32"):
                function(rows)
            assert int(op(rows)[1]) == 128, name
            continue
        np.testing.assert_array_equal(function(rows).cpu().numpy(), want, err_msg=name)
        mask, status = op(rows)
        assert int(status) == 0, name
        np.testing.assert_array_equal(mask.cpu().numpy(), want, err_msg=name)
    big = [o for o in range(2) if values[o] > 0]
    assert [f"label {o}" in raised for o in range(2)] == [o in big for o in range(2)]
    assert ("objects" in raised) == bool(big)


@pytest.mark.parametrize("actions", ["index", "label"])
def test_device_env_reports_values_beyond_int32(actions):
    """The CPU environments raise in the step; on a device the step marks the environment and check_errors raises."""
    dev = gpu()
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    problem = """(define (problem counts-p) (:domain counts) (:objects a - item)
      (:init (= (f a) 2147482000)) (:goal (>= (f a) 2147483600)))"""
    task = mymyr.Task(mymyr.Domain.from_string(COUNTS).instantiate_string(problem), numeric_storage="i32")
    for device in ("cpu", dev):
        env = rt.BatchedEnv(task, 2, device=device, actions=actions, max_steps=5)
        label = (torch.zeros(2, dtype=torch.int32, device=device), torch.zeros((2, 1), dtype=torch.int32, device=device))
        action = label if actions == "label" else torch.zeros(2, dtype=torch.int64, device=device)
        if device == "cpu":
            with pytest.raises(OverflowError, match="int32"):
                env.step(action)
            continue
        assert env.core.fast if actions == "index" else env.capturable
        with no_host_waits():
            env.step(action)
        with pytest.raises(OverflowError, match="int32"):
            env.check_errors()


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_mask_ops_compile_and_capture():
    dev = gpu()
    task = text_task("gripper__prob05")
    host = np.ascontiguousarray(np.asarray(task.encode(walk(task, steps=8, walks=2))).view(np.int64)).copy()
    rows = torch.from_numpy(host).to(dev)
    n = rows.shape[0]
    h = rt.register(task)
    sch = torch.zeros(n, dtype=torch.int32, device=dev)
    binding = torch.zeros((n, task.label_width), dtype=torch.int32, device=dev)

    def masks(states):
        s, s_status = torch.ops.mymyr.applicable_schemas(h, states)
        o, o_status = torch.ops.mymyr.applicable_objects(h, states, sch, None, 0)
        a, a_status = torch.ops.mymyr.is_applicable(h, states, sch, binding)
        return s, o, a, s_status | o_status | a_status

    eager = masks(rows)
    assert int(eager[3]) == 0
    with no_host_waits():
        masks(rows)
    np.testing.assert_array_equal(eager[0].cpu().numpy(), np.asarray(rl.applicable_schemas(task, host)))
    compiled = torch.compile(masks, backend="aot_eager", fullgraph=True)(rows)
    for x, y in zip(eager, compiled):
        assert torch.equal(x, y)
    # CUDA graph: warm on a side stream, capture, then replay over new rows written in place
    static = rows.clone()
    side = torch.cuda.Stream(dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        masks(static)
    torch.cuda.current_stream(dev).wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with no_host_waits(), cuda_graph(graph):
        out = masks(static)
    static.copy_(rows.flip(0))
    with no_host_waits():
        graph.replay()
    expected = masks(rows.flip(0))
    for x, y in zip(out, expected):
        assert torch.equal(x, y)
    # the CPU op: the host functions
    cpu_mask, cpu_status = rt.applicable_schemas(h, torch.from_numpy(host))
    assert int(cpu_status) == 0 and torch.equal(cpu_mask, eager[0].cpu())


# ------------------------------------------------------------------------------------------------ label-mode env


def labels_of(env, actions):
    """The labels of index actions in the states of a CPU env (-1 schema for out-of-range indices)."""
    exp = rl.expand(env.table, env.states, env._ids(), witness_pruning=False)
    schema = torch.full((env.num_envs,), -1, dtype=torch.int32)
    binding = torch.full((env.num_envs, env.label_width), -1, dtype=torch.int32)
    for i, a in enumerate(actions.tolist()):
        if 0 <= a < int(exp.offsets[i + 1] - exp.offsets[i]):
            j = int(exp.offsets[i]) + a
            schema[i] = exp.schema[j]
            binding[i, :exp.label_width] = exp.binding[j]
    return schema, binding


ENV_FIELDS = ("states", "task_ids", "steps", "draws", "count", "at_goal", "goal_pos", "goal_neg", "reset_counts")


def expect_equal(host_env, dev_env, a, b, where):
    for f in a._fields:
        x, y = getattr(a, f), getattr(b, f)
        if isinstance(x, torch.Tensor):
            assert torch.equal(x, y.cpu()), (where, f)
    for f in ENV_FIELDS:
        x, y = getattr(host_env, f), getattr(dev_env, f)
        assert (x is None and y is None) or torch.equal(x, y.cpu()), (where, f)


@pytest.mark.parametrize("name", DEVICE_TASKS + ["suite", "numeric", "levels", "gauges"])
@pytest.mark.parametrize("goals", [False, True])
def test_label_env_device_equals_host(name, goals):
    dev = gpu()
    if name == "suite":
        table = rl.TaskSuite.group([text_task("gripper__prob05"), text_task("blocks__probBLOCKS-8-0")])
    elif name in ("levels", "gauges"):
        table = numeric_levels_task.table() if name == "levels" else numeric_levels_task.gauges()
    else:
        table = numeric_task() if name == "numeric" else text_task(name)
    n = 24
    several = name in ("suite", "levels", "gauges")
    ids = torch.arange(n, dtype=torch.int32) % (len(table) if several else 1)
    kwargs = dict(actions="label", max_steps=6, seed=19, step_reward=-1.0, goal_reward=5.0, dead_end_reward=-3.0,
                  goals=goals, task_ids=ids, sampler="uniform" if several else None, costs=True)
    if goals and name in ("numeric", "gauges"):  # goal masks cannot express goals with numeric conditions
        for device in ("cpu", dev):
            with pytest.raises(ValueError, match="goal masks cannot express"):
                rt.BatchedEnv(table, n, device=device, **kwargs)
        return
    host_env = rt.BatchedEnv(table, n, **kwargs)
    dev_env = rt.BatchedEnv(table, n, device=dev, **kwargs)
    assert dev_env.capturable
    if goals:
        for env in (host_env, dev_env):
            env.goal_pos[::4].zero_()
            env.goal_neg[::4].zero_()
            env.refresh()
    # follows host_env's states and instances to translate index actions; per-env goals are not needed for that
    index = rt.BatchedEnv(table, n, **{k: v for k, v in kwargs.items() if k not in ("actions", "goals")})
    gen = torch.Generator().manual_seed(5)
    for t in range(30):
        index.states.copy_(host_env.states)
        index.task_ids.copy_(host_env.task_ids)
        index.refresh()
        actions = torch.randint(-1, 6, (n,), generator=gen)
        schema, binding = labels_of(index, actions)
        if t % 4 == 1:  # applicable objects in another schema, or objects outside the instance
            schema[::5] = (schema[::5] + 1) % (table.num_schemas + 1)
            binding[1::7, 0] = 1000
        nxt = None if not several or t % 3 else (torch.arange(n, dtype=torch.int32) + t) % len(table)
        final = t % 2 == 0
        a = host_env.step((schema, binding), next_task_ids=nxt, final=final)
        labels, nxt = (schema.to(dev), binding.to(dev)), None if nxt is None else nxt.to(dev)
        with no_host_waits():
            b = dev_env.step(labels, next_task_ids=nxt, final=final)
        expect_equal(host_env, dev_env, a, b, (name, t))
    dev_env.refresh()
    host_env.refresh()
    assert torch.equal(host_env.count, dev_env.count.cpu())
    dev_env.check_errors()


def test_label_env_device_refusals():
    dev = gpu()
    for name in ("openstacks-opt08-adl__p03", "miconic-simpleadl__s10-2"):
        task = text_task(name)
        why = rt.fast_unsupported(task, actions="label")
        assert why
        with pytest.raises(ValueError, match="label"):
            rt.BatchedEnv(task, 2, actions="label", device=dev)
    suite = rl.TaskSuite.group([numeric_task(), text_task("gripper__prob05")])
    assert "several domains" in rt.fast_unsupported(suite, actions="label")
    with pytest.raises(ValueError, match="label"):
        rt.BatchedEnv(suite, 2, actions="label", device=dev)
    env = rt.BatchedEnv(text_task("blocks__probBLOCKS-8-0"), 4, actions="label", device=dev)
    with pytest.raises(ValueError, match="label"):
        env.step(None)
    with pytest.raises(ValueError, match="label"):
        env.random_actions()
    with pytest.raises(ValueError, match="label"):
        env.step(torch.zeros(4, dtype=torch.int64, device=dev))
    with pytest.raises(ValueError, match="random policy"):
        env.capture(2)


def mask_policy(table):
    """A capturable policy of the mask ops: per row the applicable schema first in a rotation by the step counter,
    then objects depth by depth, the first applicable one in a rotation by the state."""
    h = rt.register(table)
    task = table if isinstance(table, mymyr.Task) else table[0]
    arity = torch.tensor([s.arity for s in task.formalism.schemas], dtype=torch.int32)
    S, L = len(arity), int(arity.max())
    O = table.num_objects if isinstance(table, mymyr.Task) else table.max_objects
    on_device = {}  # the arities per device, copied outside the capture (the warm-up calls)

    def policy(env, obs):
        dev = env.states.device
        if dev not in on_device:
            on_device[dev] = arity.to(dev)
        ar = on_device[dev]
        smask, _ = torch.ops.mymyr.applicable_schemas(h, env.states, env.task_ids)
        rot = (torch.arange(S, device=dev)[None, :] + env.steps[:, None]) % S
        schema = torch.argmax(smask.to(torch.int32) * (S - rot), dim=1).to(torch.int32)
        binding = torch.zeros((env.num_envs, L), dtype=torch.int32, device=dev)
        orot = (torch.arange(O, device=dev)[None, :] + env.states[:, :1]) % O
        for d in range(L):
            sd = torch.where(ar[schema.long()] > d, schema, torch.full_like(schema, -1))
            omask, _ = torch.ops.mymyr.applicable_objects(h, env.states, sd, binding, d, env.task_ids)
            binding[:, d] = torch.argmax(omask[:, :O].to(torch.int64) * (O - orot), dim=1).to(torch.int32)
        return schema, binding

    return policy


@pytest.mark.needs_gil
@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "gripper__prob05", "gauges"])
def test_label_capture_equals_eager_and_host(name):
    dev = gpu()
    task = numeric_levels_task.gauges() if name == "gauges" else text_task(name)
    n, K = 64, 4
    kwargs = dict(actions="label", max_steps=7, seed=3, goal_reward=1.0, dead_end_reward=-2.0, costs=True)
    if name == "gauges":
        kwargs["sampler"] = "uniform"
    a = rt.BatchedEnv(task, n, device=dev, **kwargs)
    b = rt.BatchedEnv(task, n, device=dev, **kwargs)
    c = rt.BatchedEnv(task, n, **kwargs)
    policy = mask_policy(task)
    g = a.capture(K, policy, final=True)
    moved = 0
    for r in range(5):
        if r == 3:
            mask = torch.arange(n, device=dev) % 3 == 1
            with no_host_waits():
                a.reset(mask)
                b.reset(mask)
            c.reset(mask.cpu())
        with no_host_waits():
            out = g.replay()
        for k in range(K):
            with no_host_waits():
                labels = policy(b, None)
            assert torch.equal(out.action_schema[k], labels[0]) and torch.equal(out.action_binding[k], labels[1])
            with no_host_waits():
                eager = b.step(labels, final=True)
            host = c.step((labels[0].cpu(), labels[1].cpu()), final=True)
            for f in ("reward", "terminated", "truncated", "goal", "invalid", "schema", "binding", "final_states",
                      "count", "states", "task_ids", "at_goal", "cost"):
                x = getattr(out, f)[k]
                assert torch.equal(x, getattr(eager, f)), (name, r, k, f)
                assert torch.equal(x.cpu(), getattr(host, f)), (name, r, k, f)
            moved += int((out.schema[k] >= 0).sum())
        for f in ENV_FIELDS:
            x, y, z = getattr(a, f), getattr(b, f), getattr(c, f)
            assert (x is None and z is None) or (torch.equal(x, y) and torch.equal(x.cpu(), z)), (name, r, f)
    assert moved > n
    a.check_errors()


def test_mask_ops_refuse_capturing_the_host_path():
    """A table the kernels do not run (a schema of 31 parameters) takes the host path, which a capture refuses."""
    dev = gpu()
    task = text_task("organic-synthesis-opt18-strips__p20")
    rows = torch.from_numpy(np.asarray(task.encode([task.initial_state])).view(np.int64).copy()).to(dev)
    h = rt.register(task)
    schema = torch.zeros(1, dtype=torch.int32, device=dev)
    binding = torch.zeros((1, task.label_width), dtype=torch.int32, device=dev)
    mask, status = rt.is_applicable(h, rows, schema, binding)  # eager: the host functions
    assert int(status) == 0
    assert torch.equal(mask.cpu(), torch.from_numpy(np.asarray(rl.is_applicable(task, rows.cpu().numpy(), 0,
                                                                                binding.cpu().numpy()))))
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(ValueError, match="runs on the host .*parameters.*cannot be captured"):
        with cuda_graph(graph):
            schema.add_(0)  # captured work before the refused call
            rt.is_applicable(h, rows, schema, binding)
