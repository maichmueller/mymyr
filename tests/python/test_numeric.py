"""Numeric fluents in Python: numeric slots of a task, State.numeric_values(), value semantics and pickling
of states with numeric values, and [W + NN] rows in mymyr.rl."""

import pickle

import numpy as np
import pytest

import mymyr
import mymyr.rl as rl
from conftest import ROOT

NUMERIC = ROOT / "tests/data/numeric_tasks"


def numeric_task(name, **options):
    return mymyr.Task.from_text(str(NUMERIC / f"{name}.txt"), **options)


@pytest.fixture(scope="module")
def counters():
    return numeric_task("cs-counters")


@pytest.fixture(scope="module")
def hydropower():
    return numeric_task("cs-hydropower")  # f64 slots


def test_numeric_slots(counters, hydropower):
    assert counters.numeric_slots == 4 and counters.numeric_storage == "i32" and counters.numeric_words == 2
    assert hydropower.numeric_storage == "f64" and hydropower.numeric_words == hydropower.numeric_slots
    names = counters.numeric_names
    assert len(names) == 4 and all(n.startswith("(") and n.endswith(")") for n in names)
    s = counters.initial_state
    v = s.numeric_values()
    assert v.dtype == np.float64 and v.shape == (4,)
    assert s.numeric_words.dtype == np.uint64 and s.numeric_words.shape == (2,)
    assert "=" in repr(s)  # values are shown


def test_states_differ_by_their_values(counters):
    s = counters.initial_state
    succ = counters.successor_states(s)
    same_atoms = [t for t in succ if np.array_equal(t.words, s.words)]
    assert same_atoms  # counters: increments change values only
    for t in same_atoms:
        assert t != s and hash(t) != hash(s)
        assert not np.array_equal(t.numeric_values(), s.numeric_values())
    assert len(set(succ)) == len(succ)


def test_pickle_keeps_the_values(counters, hydropower):
    for task in (counters, hydropower):
        s = task.initial_state
        t = task.successor_states(s)[-1]
        for x in (s, t):
            y = pickle.loads(pickle.dumps(x))  # a new task instance: compare content
            assert y.canonical_hash() == x.canonical_hash() and np.array_equal(y.words, x.words)
            assert np.array_equal(y.numeric_values(), x.numeric_values())
            task2, z = pickle.loads(pickle.dumps((task, x)))  # the same task in one pickle: equal states
            assert z.task is task2 and z == task2.decode(task2.encode([z]))[0]


def rows(task, states):
    W = max(max(s.num_words for s in states), task.words, 1)
    NN = task.numeric_words
    out = np.zeros((len(states), W + NN), dtype=np.uint64)
    for i, s in enumerate(states):
        out[i, : s.num_words] = s.words
        out[i, W:] = s.numeric_words
    return out, W


def test_rl_rows_carry_the_numeric_words(counters, hydropower):
    for task in (counters, hydropower):
        s0 = task.initial_state
        batch = [s0] + task.successor_states(s0)
        arr, W = rows(task, batch)
        NN = task.numeric_words
        for states in (arr, batch):
            exp = rl.expand(task, states, goal=True)
            assert exp.numeric_words == NN and exp.succ.shape[1] == exp.words + NN
            want = [t for s in batch for t in task.successor_states(s)]
            assert exp.total == len(want)
            for j, t in enumerate(want):
                row = exp.succ[j]
                assert np.array_equal(row[exp.words:], t.numeric_words)
                assert np.array_equal(row[: t.num_words], t.words) and not row[t.num_words: exp.words].any()
                assert bool(exp.goal[j]) == t.is_goal()
            pad = exp.pad()
            assert pad.succ.shape[2] == exp.words + NN
        goals = rl.is_goal(task, arr)
        assert [bool(g) for g in goals] == [s.is_goal() for s in batch]
        # destination passing: succ is [capacity, W + NN]
        cap = 256
        succ = np.zeros((cap, W + NN), dtype=np.uint64)
        r = rl.expand_into(task, arr, succ=succ)
        assert not r["overflow"] and np.array_equal(succ[: r["total"]], rl.expand(task, arr, words=W).succ)
        with pytest.raises(ValueError):
            rl.expand(task, np.zeros((1, NN), dtype=np.uint64))  # no atom words


@pytest.mark.parametrize("name", ["cs-counters", "cs-hydropower"])
def test_numeric_values_are_float64_or_what_jax_holds(name):
    """rl.numeric_values gives float64 values, and float32 ones in JAX unless jax_enable_x64 is on."""
    task = numeric_task(name)
    arr, _ = rows(task, [task.initial_state, *task.successor_states(task.initial_state)[:3]])
    values = rl.numeric_values(task, arr)
    assert values.dtype == np.float64 and values.shape == (len(arr), task.numeric_slots)
    assert np.array_equal(values[0], task.initial_state.numeric_values())
    torch = pytest.importorskip("torch")
    tensor = rl.numeric_values(task, torch.from_numpy(arr.view(np.int64)))
    assert tensor.dtype == torch.float64 and np.array_equal(tensor.numpy(), values)
    jax = pytest.importorskip("jax")
    old = jax.config.read("jax_enable_x64")
    with jax.default_device(jax.devices("cpu")[0]):
        try:
            for x64 in (False, True):
                jax.config.update("jax_enable_x64", x64)
                got = np.asarray(rl.numeric_values(task, jax.numpy.asarray(arr.view(np.uint32))))
                assert got.dtype == (np.float64 if x64 else np.float32)
                assert np.array_equal(got, values.astype(got.dtype))
        finally:
            jax.config.update("jax_enable_x64", old)


def test_device_numeric_expand_and_search(counters):
    try:
        import mymyr.cuda as mc
    except ImportError:
        pytest.skip("mymyr was built without the CUDA backend")
    if not mc.available():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    torch = pytest.importorskip("torch")
    from mymyr import search

    ctx = mc.Context(0, max_bytes=1 << 28)
    uploaded = mc.DeviceTask(counters, ctx)
    assert uploaded.validate() == (0, 0)
    cpu_brfs = search.brfs(counters, stop_at_goal=False)
    gpu_brfs = mc.brfs(counters, ctx=ctx, stop_at_goal=False)
    assert gpu_brfs.stats.states == cpu_brfs.stats.states
    stored = torch.from_dlpack(gpu_brfs.state_words()).cpu().numpy()
    decoded = counters.decode(stored)
    assert len(decoded) == gpu_brfs.stats.states and decoded[0] == counters.initial_state
    assert len(set(decoded)) == gpu_brfs.stats.states
    starts = [counters.initial_state] + counters.successor_states(counters.initial_state)
    arr, _ = rows(counters, starts)
    device_rows = torch.from_numpy(arr).cuda()
    expected = rl.expand(counters, arr, goal=True)
    actual = rl.expand(counters, device_rows, goal=True, ctx=ctx)
    assert actual.numeric_words == counters.numeric_words
    assert np.array_equal(torch.from_dlpack(actual.succ).cpu().numpy(), expected.succ)
    assert np.array_equal(torch.from_dlpack(actual.goal).cpu().numpy(), expected.goal)
    padded = actual.pad()
    assert padded.succ.shape[-1] == expected.words + counters.numeric_words
    batch = mc.multi_iw(counters, starts, ctx=ctx)
    for i, start in enumerate(starts):
        want = search.iw(counters, start=start)
        assert batch.status[i] == want.status
        assert len(batch.plan(i)) == len(want.plan)


def replay_to_goal(task, plan):
    s = task.initial_state
    for a in plan:
        s = task.apply(s, a)
    assert task.is_goal(s)
    return s


@pytest.mark.parametrize("h", ["blind", "goal_count", "max", "add", "ff"])
def test_best_first_search_on_numeric_tasks(counters, h):
    from mymyr import search

    optimal = search.astar(counters, heuristic="blind")
    assert optimal.status == search.Status.SOLVED and optimal.cost == len(optimal.plan)  # unit costs
    for r in (search.astar(counters, heuristic=h), search.gbfs(counters, heuristic=h),
              search.gbfs(counters, heuristic=h, lazy=True)):
        assert r.status == search.Status.SOLVED, (r.algorithm, h)
        goal = replay_to_goal(counters, r.plan)
        assert np.array_equal(goal.numeric_values(), r.goal_state.numeric_values())
        assert r.cost >= optimal.cost
    if h in ("blind", "max"):  # admissible
        assert search.astar(counters, heuristic=h).cost == optimal.cost


def test_python_heuristic_reads_the_values(counters):
    from mymyr import search

    seen = []

    def h(s):
        seen.append(s.numeric_values().sum())
        return 0.0

    r = search.astar(counters, heuristic=h)
    assert r.status == search.Status.SOLVED and len(set(seen)) > 1


def test_numeric_device_arrays_have_programs(counters, hydropower):
    for task in (counters, hydropower):
        arrays = task.device_arrays()
        assert arrays["section_numeric"] == 1
        assert arrays["numeric_slots"] == task.numeric_slots
        assert arrays["num_code"].dtype == np.uint32 and arrays["num_code"].shape[1] == 4
        assert arrays["num_effects"].shape[1] == 8
        assert arrays["num_tables"].dtype == np.uint64
        assert arrays["num_initial"].dtype == np.float64
        assert np.array_equal(arrays["num_initial"], task.initial_state.numeric_values())
        assert not arrays["num_code"].flags.writeable


def test_classical_device_arrays_have_no_numeric_section():
    task = mymyr.Task.from_text(str(ROOT / "tests/data/tasks/gripper__prob05.txt"))
    arrays = task.device_arrays()
    assert "section_numeric" not in arrays and "num_code" not in arrays


@pytest.mark.parametrize("name", ["cs-counters", "cs-hydropower", "m-refuel-adl"])
def test_numeric_cuda_labels_heuristics_and_table_starts(name):
    mc = pytest.importorskip("mymyr.cuda", exc_type=ImportError)
    if not mc.available():
        pytest.skip("no visible CUDA device")
    torch = pytest.importorskip("torch")
    from mymyr import search

    task = numeric_task(name, atoms="dense")
    states = [task.initial_state]
    for i in range(8):
        actions = task.applicable_actions(states[-1])
        states.append(task.apply(states[-1], actions[i % len(actions)]) if actions else task.initial_state)
    packed, _ = rows(task, states)
    device_rows = torch.from_numpy(packed.view(np.int64)).cuda()
    ctx = mc.Context(0, max_bytes=2 << 30)
    dt = mc.DeviceTask(task, ctx)
    labels = []
    for s in states:
        labels.extend((a.schema, list(a.binding)) for a in task.applicable_actions(s)[:8])
    labels = labels[:48]
    assert labels
    idx = np.arange(len(labels), dtype=np.int32) % len(states)
    schema = np.array([a[0] for a in labels], dtype=np.int32)
    binding = np.zeros((len(labels), max(1, task.label_width)), dtype=np.int32)
    for i, (_, b) in enumerate(labels):
        binding[i, :len(b)] = b
    indices, schemas, bindings = (torch.from_numpy(x).cuda() for x in (idx, schema, binding))
    derived = torch.from_numpy(dt.host_derived(states).view(np.int64)).cuda() if task.has_axioms else None
    expected_ok = [task.is_applicable(states[i], label) for i, label in zip(idx, labels)]
    assert dt.applicable(device_rows, indices, schemas, bindings, derived=derived).cpu().tolist() == expected_ok
    successors, status = dt.apply(device_rows, indices, schemas, bindings, derived=derived)
    successors = successors.cpu().numpy().view(np.uint64)
    for j, (i, label, ok) in enumerate(zip(idx, labels, expected_ok)):
        assert status[j].item() == (0 if ok else -1)
        expected = rows(task, [task.apply(states[i], label)])[0][0] if ok else np.zeros(packed.shape[1], np.uint64)
        assert np.array_equal(successors[j], expected)
    assert dt.goal(device_rows, derived=derived).cpu().tolist() == [task.is_goal(s) for s in states]
    for kind in ("max", "add", "ff"):
        h = rl.RowHeuristic(task, kind)
        cpu = search.Heuristic(task, kind)
        expected = [float(np.float32(cpu(s))) for s in states]
        assert h(states).value.tolist() == expected
        assert h(device_rows).value.cpu().tolist() == expected
    table = rl.TaskTable([task, task])
    ids = [0, 1, 0, 1]
    starts = states[:4]
    host = mc.batched_iw1(table, starts, task_ids=ids, ctx=ctx, max_states=20000)
    device = mc.batched_iw1(table, torch.from_numpy(rows(task, starts)[0].view(np.int64)).cuda(), task_ids=ids, ctx=ctx, max_states=20000)
    for i, start in enumerate(starts):
        expected = search.iw(task, start=start, max_width=1, max_states=20000)
        assert host.status[i] == device.status[i] == expected.status
        assert host.goal_state(i) == device.goal_state(i) == expected.goal_state
        assert host.cost(i) == device.cost(i) == expected.cost
    ctx.synchronize()


@pytest.mark.parametrize("matching", ["fixed", "fc"])
def test_an_overflow_error_leaves_the_successors_of_other_states_alone(matching):
    """A value past int32 raises in the middle of an expansion, and the expansions after it are as before."""
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    domain = mymyr.Domain.from_string(
        "(define (domain d) (:requirements :strips :typing :numeric-fluents) (:types a) (:predicates (p))"
        " (:functions (x ?a - a) (y))"
        " (:action inc :parameters (?a - a) :precondition (and) :effect (and (increase (y) 1) (increase (x ?a) 1))))")
    task = mymyr.Task(domain.instantiate_string(
        "(define (problem p) (:domain d) (:objects a b c - a)"
        " (:init (= (x a) 1) (= (x b) 2147483647) (= (x c) 5) (= (y) 0)) (:goal (p)))"),
        numeric_storage="i32", matching=matching)
    table = rl.TaskTable([task])
    names = task.numeric_names
    top = np.zeros((1, table.words + table.numeric_words), np.uint64)
    top[0, table.words :] = task.initial_state.numeric_words
    valid = top.copy()
    valid[0, table.words :].view(np.int32)[names.index("(x b)")] = 2

    def successors():
        out = rl.expand(table, valid, np.zeros(1, np.int32))
        return [dict(zip(names, row[table.words :].view(np.int32).tolist())) for row in out.succ]

    before = {"(x a)": 1, "(x b)": 2, "(x c)": 5, "(y)": 0}
    want = [{**before, "(y)": 1, f"(x {o})": before[f"(x {o})"] + 1} for o in "abc"]
    assert successors() == want
    for _ in range(2):
        with pytest.raises(OverflowError, match="not an int32"):
            rl.expand(table, top, np.zeros(1, np.int32))
        assert successors() == want


def test_cuda_effects_through_an_undefined_value_keep_the_action():
    """Several effects on one function whose value passes through inf / inf, inf - inf or inf * 0: a modification needs
    a value in the state before the action only, so the action applies and leaves the function without a value."""
    pytest.importorskip("mymyr.cuda", exc_type=ImportError)
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    domain = mymyr.Domain.from_string("""(define (domain powers)
      (:requirements :strips :numeric-fluents :conditional-effects)
      (:predicates (p ?o) (done)) (:functions (n) (zero))
      (:action divide :parameters () :precondition ()
        :effect (and (done) (forall (?y) (when (p ?y) (scale-down (n) (n))))))
      (:action subtract :parameters () :precondition () :effect (forall (?y) (when (p ?y) (decrease (n) (n)))))
      (:action multiply :parameters () :precondition () :effect (forall (?y) (when (p ?y) (scale-up (n) (zero)))))
      (:action square :parameters () :precondition () :effect (scale-up (n) (n))))""")
    task = mymyr.Task(domain.instantiate_string("""(define (problem powers-p) (:domain powers) (:objects x y z)
      (:init (p x) (p y) (p z) (= (n) 1e200) (= (zero) 0)) (:goal (done)))"""), numeric_storage="f64")
    initial = np.ascontiguousarray(np.asarray(task.encode([task.initial_state])).view(np.uint64))
    squared = np.ascontiguousarray(np.asarray(rl.expand(task, initial).succ)[3:])  # n = inf
    states = np.ascontiguousarray(np.concatenate((initial, squared, np.asarray(rl.expand(task, squared).succ))))
    want = rl.expand(task, states)
    assert np.diff(np.asarray(want.offsets))[1] == 4  # every action applies where n is infinite
    got = rl.expand(task, torch.from_numpy(states.view(np.int64).copy()).cuda())
    for field in ("offsets", "schema", "binding", "succ"):
        a, b = np.asarray(getattr(want, field)), getattr(got, field).cpu().numpy()
        np.testing.assert_array_equal(b.view(a.dtype), a, err_msg=field)
