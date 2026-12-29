"""Expansions of numeric tables: on CUDA, waiting and not, captured and jitted, byte-equal to rl.expand on the host;
and the environment steps that pick one successor among many."""

import functools

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, cuda_graph, no_host_waits, walk
import numeric_axiom_task
import numeric_levels_task

torch = pytest.importorskip("torch")

TASKS = sorted(p.stem for p in (ROOT / "tests/data/numeric_tasks").glob("*.txt"))
WAITING = {"cs-block-grouping", "m-refuel-adl"}  # schemas that run on the CPU, axioms with numeric comparisons
ARRAYS = ("succ", "parent", "schema", "binding", "goal", "offsets", "succ_hash", "noop", "derived")


def gpu():
    mc = pytest.importorskip("mymyr.cuda", exc_type=ImportError)
    if not torch.cuda.is_available() or not mc.available():
        pytest.skip("requires a visible CUDA device")
    return "cuda"


def cuda(array):
    array = np.asarray(array)
    return torch.as_tensor(np.array(array.view(np.int64) if array.dtype == np.uint64 else array), device="cuda")


def host(x):
    result = x.cpu().numpy()
    return result.view(np.uint64) if result.dtype == np.int64 else result


def rows_of(table, steps=5, seed=0):
    """Rows [N, W + NN] of walks of every instance, the instances interleaved, and their instance ids."""
    walks = [walk(t, steps=steps, walks=1, seed=seed + i) for i, t in enumerate(table.tasks)]
    states, ids = [], []
    for k in range(max(map(len, walks))):
        for i in range(len(walks)):
            at = (i + 1) % len(walks)
            if k < len(walks[at]):
                states.append(walks[at][k])
                ids.append(at)
    out = np.zeros((len(states), table.words + table.numeric_words), np.uint64)
    for i, state in enumerate(states):
        out[i, : state.num_words] = state.words
        out[i, table.words : table.words + len(state.numeric_words)] = state.numeric_words
    return out, np.asarray(ids, np.int32)


@functools.cache
def table_of(name, storage, instances):
    if name == "levels":
        sizes = (4,) if instances == "one" else (4, 4, 4) if instances == "equal" else (2, 7, 3)
        return numeric_levels_task.table(sizes, storage)
    if name == "mixax":
        both = numeric_axiom_task.table()
        picked = (0,) if instances == "one" else (0, 0, 0) if instances == "equal" else (0, 1, 0)
        return rl.TaskTable([both.tasks[i] for i in picked])
    path = str(ROOT / "tests/data/numeric_tasks" / f"{name}.txt")
    task = mymyr.Task.from_text(path, numeric_storage=storage)
    if instances == "one":
        return rl.TaskTable([task])
    return rl.TaskTable([task, mymyr.Task.from_text(path, numeric_storage=storage), task])


def destinations(table, rows, capacity, want):
    """Arrays for an expansion of ``rows`` rows into ``capacity`` rows, poisoned."""
    n = max(capacity, 1)
    shapes = {"succ": ((n, table.words + table.numeric_words), torch.int64), "parent": ((n,), torch.int32),
              "schema": ((n,), torch.int32), "binding": ((n, want.binding.shape[1]), torch.int32),
              "goal": ((n,), torch.bool), "offsets": ((rows + 1,), torch.int32), "succ_hash": ((n,), torch.int64),
              "noop": ((n,), torch.bool)}
    if want.derived is not None:
        shapes["derived"] = ((n, want.derived.shape[1]), torch.int64)
    out = {name: torch.full(shape, 1 if dtype == torch.bool else 0x5A, dtype=dtype, device="cuda")
           for name, (shape, dtype) in shapes.items()}
    out["status"] = torch.full((1,), 0x5A, dtype=torch.int32, device="cuda")
    return out


def same(out, want, rows=None):
    """The first ``rows`` rows (None: all of them) of the arrays of ``out`` are the host's."""
    rows = int(want.total) if rows is None else rows
    for name in ARRAYS:
        if name in out:
            expected = np.asarray(getattr(want, name))
            got = host(out[name])
            if name != "offsets":
                got, expected = got[:rows], expected[:rows]
            np.testing.assert_array_equal(got, expected, err_msg=name)


def expected(table, rows, ids, **options):
    return rl.expand(table, rows, ids, goal=True, hashes=True, noops=True, derived=table_derived(table), **options)


def table_derived(table):
    return any(t.has_axioms for t in table.tasks)


def compare(table, rows, ids, waits=False, **options):
    """The waiting expansion and the one into arrays with a status word equal the host's."""
    want = expected(table, rows, ids, **options)
    source, tasks = cuda(rows), cuda(ids)
    exact = rl.expand(table, source, tasks, goal=True, hashes=True, noops=True, derived=table_derived(table), **options)
    assert exact.total == want.total
    for name in ARRAYS:
        if getattr(want, name) is not None:
            got = host(torch.as_tensor(getattr(exact, name)))
            np.testing.assert_array_equal(got, getattr(want, name), err_msg=name)
    out = destinations(table, len(rows), int(want.total) + 3, want)
    stream = torch.cuda.current_stream()
    for repeat in range(2):
        with no_host_waits(when=repeat == 1 and not waits):
            result = rl.expand_into(table, source, tasks, **out, stream=stream, **options)
    assert ("total" in result) == waits
    if not waits:
        assert int(out["status"].item()) == 0
    same(out, want)


@pytest.mark.parametrize("instances", ["one", "equal", "different"])
@pytest.mark.parametrize("storage", ["i32", "f64"])
@pytest.mark.parametrize("name", [*TASKS, "levels", "mixax"])
def test_device_expansions_equal_the_host(name, storage, instances):
    gpu()
    if name in TASKS and instances == "different":
        pytest.skip("a task of tests/data has one instance")
    if name == "mixax" and storage == "i32":
        pytest.skip("a value of the task is not an integer")
    try:
        table = table_of(name, storage, instances)
        rows, ids = rows_of(table)
    except (ValueError, OverflowError) as error:  # a task whose values are not all integers
        if storage == "i32" and "int32" in str(error):
            pytest.skip(str(error))
        raise
    for witness in (False, True):
        compare(table, rows, ids, waits=name in WAITING, witness_pruning=witness)


@pytest.mark.parametrize("instances", ["one", "different"])
def test_capacity_invalid_rows_task_ids_and_live_rows(instances):
    gpu()
    table = table_of("levels", "i32", instances)
    rows, ids = rows_of(table)
    want = expected(table, rows, ids)
    total = int(want.total)
    stream = torch.cuda.current_stream()

    def run(rows, ids, capacity=total + 3, **options):
        out = destinations(table, len(rows), capacity, want)
        rl.expand_into(table, cuda(rows), cuda(ids), **out, stream=stream, **options)
        return out

    short = run(rows, ids, total - 1)
    assert int(short["status"].item()) == 1
    np.testing.assert_array_equal(host(short["offsets"]), want.offsets)
    bad = rows.copy()
    bad[1, 0] |= np.uint64(1) << np.uint64(63)
    wrong = ids.copy()
    wrong[2] = len(table)
    for invalid in (run(bad, ids), run(rows, wrong)):
        assert int(invalid["status"].item()) == 2
        assert torch.all(invalid["schema"] == 0x5A) and torch.all(invalid["parent"] == 0x5A)
        assert not invalid["succ"].any()
    live = torch.tensor([3], dtype=torch.int32, device="cuda")
    out = run(rows, ids, row_count=live)
    assert int(out["status"].item()) == 0
    first = int(want.offsets[3])
    same({name: value for name, value in out.items() if name != "offsets"}, want, first)
    np.testing.assert_array_equal(host(out["offsets"]), np.minimum(want.offsets, first))


@pytest.mark.parametrize("instances", ["one", "different"])
def test_an_expansion_of_no_rows_leaves_no_successor_row(instances):
    gpu()
    table = table_of("levels", "f64", instances)
    rows = np.zeros((0, table.words + table.numeric_words), np.uint64)
    out = dict(succ=torch.full((6, rows.shape[1]), 7, dtype=torch.int64, device="cuda"),
               offsets=torch.full((1,), 9, dtype=torch.int32, device="cuda"),
               status=torch.full((1,), 9, dtype=torch.int32, device="cuda"))
    with no_host_waits(first=True):
        rl.expand_into(table, cuda(rows), cuda(np.zeros(0, np.int32)), **out, stream=torch.cuda.current_stream())
    assert int(out["status"].item()) == 0 and int(out["offsets"].item()) == 0
    assert not out["succ"].any()


@pytest.mark.parametrize("platform", ["cpu", "gpu"])
def test_rows_with_more_atom_words_than_the_table(platform):
    """Rows that with the numeric values are wider than the numeric kernels hold: the expansion waits for the host and
    equals the host's, also when a jitted function is traced with them."""
    jax = pytest.importorskip("jax")
    import mymyr.rl.jax as rj

    if platform == "gpu":
        gpu()
    device = jax.devices(platform)[0]
    table = numeric_levels_task.table((40, 2), "f64")
    rows, ids = rows_of(table)
    W = table.words
    wide = np.concatenate([rows[:, :W], np.zeros((len(rows), 30), np.uint64), rows[:, W:]], axis=1)
    want = rl.expand(table, rows, ids, hashes=True)
    total = int(want.total)
    x = jax.device_put(wide.view(np.uint32).reshape(len(wide), -1), device)
    i = jax.device_put(ids, device)
    got = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=total + 3, hashes=True))(x, i)
    assert int(got.status[0]) == 0
    np.testing.assert_array_equal(np.asarray(got.offsets), want.offsets)
    for name, expect in (("schema", want.schema), ("parent", want.parent), ("binding", want.binding)):
        np.testing.assert_array_equal(np.asarray(getattr(got, name))[:total], expect, err_msg=name)
    succ = np.ascontiguousarray(np.asarray(got.succ)[:total]).view(np.uint64).reshape(total, -1)
    np.testing.assert_array_equal(succ[:, :W], want.succ[:, :W])
    np.testing.assert_array_equal(succ[:, succ.shape[1] - table.numeric_words :], want.succ[:, W:])
    assert not succ[:, W : succ.shape[1] - table.numeric_words].any()
    np.testing.assert_array_equal(np.asarray(got.succ_hash)[:total],
                                  np.ascontiguousarray(want.succ_hash).view(np.uint32).reshape(-1, 2))


def slotless_table():
    """Two instances of one domain, the second without an object of the type that carries the function: numeric effects
    and no numeric value."""
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    domain = mymyr.Domain.from_string(
        "(define (domain d) (:requirements :strips :typing :numeric-fluents) (:types a b) (:predicates (p ?x - a))"
        " (:functions (g ?y - b))"
        " (:action fill :parameters (?y - b) :precondition (and) :effect (and (increase (g ?y) 1)))"
        " (:action mark :parameters (?x - a) :precondition (and) :effect (p ?x)))")
    problem = "(define (problem p) (:domain d) (:objects {}) (:init {}) (:goal (p a1)))"
    return rl.TaskTable([mymyr.Task(domain.instantiate_string(problem.format(objects, init)))
                         for objects, init in (("a1 a2 - a b1 - b", "(= (g b1) 0)"), ("a1 a2 a3 - a", ""))])


def test_an_instance_without_numeric_values_is_named_as_the_reason_to_wait():
    gpu()
    pytest.importorskip("jax")
    import mymyr.rl.jax as rj

    table = slotless_table()
    assert [t.numeric_slots for t in table.tasks] == [1, 0]
    rows, ids = rows_of(table)
    compare(table, rows, ids, waits=True)
    why = rj.expand_unsupported(table, len(rows), device="cuda")
    assert "instance 1: numeric conditions or effects without numeric state values" in why
    alone = rj.expand_unsupported(table.tasks[1], len(rows), device="cuda")
    assert "numeric conditions or effects without numeric state values" in alone


@pytest.mark.parametrize("instances", ["one", "different"])
def test_a_captured_expansion_replays_with_other_rows(instances):
    gpu()
    table = table_of("levels", "f64", instances)
    rows, ids = rows_of(table)
    want = expected(table, rows, ids)
    source, tasks = cuda(rows), cuda(ids)
    capacity = int(want.total) + 4 * len(rows)
    out = destinations(table, len(rows), capacity, want)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def run():
        rl.expand_into(table, source, tasks, **out, stream=stream)

    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    for seed in (1, 2, 0):
        other, other_ids = rows_of(table, seed=seed)
        other, other_ids = other[: len(rows)], other_ids[: len(rows)]
        assert len(other) == len(rows)
        source.copy_(cuda(other))
        tasks.copy_(cuda(other_ids))
        with no_host_waits():
            graph.replay()
        assert int(out["status"].item()) == 0
        same(out, expected(table, other, other_ids))


def idle_table(several):
    """Instances with actions that change nothing beside ones that do."""
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    domain = mymyr.Domain.from_string(
        "(define (domain idle) (:requirements :strips :numeric-fluents) (:predicates (p)) (:functions (x) (y))"
        " (:action keep :parameters () :precondition (and) :effect (and (assign (x) (x))))"
        " (:action count :parameters () :precondition (and) :effect (and (increase (y) 1)))"
        " (:action mark :parameters () :precondition (and) :effect (p)))")
    problem = "(define (problem o) (:domain idle) (:init (= (x) {0}) (= (y) 0)) (:goal (and (p) (>= (y) {0}))))"
    tasks = [mymyr.Task(domain.instantiate_string(problem.format(x))) for x in ((1, 2, 3) if several else (1,))]
    return rl.TaskTable(tasks)


@pytest.mark.parametrize("several", [False, True])
def test_dropped_no_ops_and_label_only_expansions(several):
    gpu()
    table = idle_table(several)
    rows, ids = rows_of(table)
    source, tasks = cuda(rows), cuda(ids)
    stream = torch.cuda.current_stream()
    want = rl.expand(table, rows, ids, goal=True, hashes=True, noops=True, drop_noops=True)
    assert 0 < want.total < want.generated
    capacity = int(want.generated) + 2
    out = destinations(table, len(rows), capacity, want)
    index = torch.zeros(capacity, dtype=torch.int32, device="cuda")
    for repeat in range(2):
        with no_host_waits(when=repeat == 1):
            rl.expand_into(table, source, tasks, **out, index=index, drop_noops=True, stream=stream)
    assert int(out["status"].item()) == 0
    same(out, want)
    np.testing.assert_array_equal(host(index)[: int(want.total)], want.index)
    labels = {name: value for name, value in destinations(table, len(rows), capacity, want).items()
              if name not in ("succ", "goal", "noop")}
    want = rl.expand(table, rows, ids, hashes=True)
    with no_host_waits():
        rl.expand_into(table, source, tasks, **labels, stream=stream)
    assert int(labels["status"].item()) == 0
    same(labels, want)


# ------------------------------------------------------------------------------------------------ int32 overflow


def top_table(several):
    """Instances whose one action increases x, the last at the largest int32."""
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    domain = mymyr.Domain.from_string(
        "(define (domain overflow) (:requirements :strips :numeric-fluents) (:predicates (p)) (:functions (x))"
        " (:action inc :parameters () :precondition (and) :effect (and (increase (x) 1))))")
    problem = "(define (problem o) (:domain overflow) (:init (= (x) {})) (:goal (and (>= (x) 2147483648))))"
    tasks = [mymyr.Task(domain.instantiate_string(problem.format(x)), numeric_storage="i32") for x in (0, 2147483647)]
    return rl.TaskTable(tasks if several else tasks[1:])


@pytest.mark.parametrize("several", [False, True])
def test_a_value_past_int32_sets_the_status(several):
    gpu()
    table = top_table(several)
    rows = np.zeros((len(table), table.words + table.numeric_words), np.uint64)
    for i, task in enumerate(table.tasks):
        state = task.initial_state
        rows[i, table.words : table.words + len(state.numeric_words)] = state.numeric_words
    ids = np.arange(len(table), dtype=np.int32)
    for states, tasks in ((rows, ids), (cuda(rows), cuda(ids))):
        with pytest.raises(OverflowError, match="not an int32"):
            rl.expand(table, states, tasks)
    n = 4
    out = dict(succ=torch.zeros((n, rows.shape[1]), dtype=torch.int64, device="cuda"),
               schema=torch.full((n,), 7, dtype=torch.int32, device="cuda"),
               offsets=torch.zeros(len(table) + 1, dtype=torch.int32, device="cuda"),
               status=torch.zeros(1, dtype=torch.int32, device="cuda"))
    rl.expand_into(table, cuda(rows), cuda(ids), **out, stream=torch.cuda.current_stream())
    assert int(out["status"].item()) == 6
    assert torch.all(out["schema"] == 7) and not out["succ"].any()
    encoder = encoding.FlatRelationEncoder(table, targets=("action",))
    with pytest.raises(OverflowError, match="not an int32"):
        encoder.encode(cuda(rows), cuda(ids), actions=True)


@pytest.mark.parametrize("platform", ["cpu", "gpu"])
def test_a_value_past_int32_sets_the_jax_status(platform):
    jax = pytest.importorskip("jax")
    import mymyr.encoding.jax as encoding_jax
    import mymyr.rl.jax as rj

    if platform == "gpu":
        gpu()
    device = jax.devices(platform)[0]
    table = top_table(True)
    rows = np.zeros((len(table), table.words + table.numeric_words), np.uint64)
    for i, task in enumerate(table.tasks):
        state = task.initial_state
        rows[i, table.words : table.words + len(state.numeric_words)] = state.numeric_words
    x = jax.device_put(rows.view(np.uint32).reshape(len(table), -1), device)
    ids = jax.device_put(np.arange(len(table), dtype=np.int32), device)
    got = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=4, device=platform))(x, ids)
    assert int(got.status[0]) == 6
    encoder = encoding.FlatRelationEncoder(table, targets=("action",))
    with jax.default_device(device), pytest.raises(OverflowError, match="not an int32"):
        encoding_jax.encode(encoder, x, ids, actions=True)


@pytest.mark.parametrize("name", ["levels", "mixax"])
def test_jitted_expansions_of_several_instances_do_not_wait(name):
    gpu()
    jax = pytest.importorskip("jax")
    import mymyr.rl.jax as rj

    table = table_of(name, "f64", "different")
    rows, ids = rows_of(table)
    want = expected(table, rows, ids)
    total = int(want.total)
    device = jax.devices("gpu")[0]
    x = jax.device_put(rows.view(np.uint32).reshape(len(rows), -1), device)
    i = jax.device_put(ids, device)
    assert rj.expand_unsupported(table, len(rows), device="cuda") == ""
    run = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=total + 3, hashes=True, noops=True,
                                              derived=table_derived(table)))
    run(x, i), run(x, i)
    with no_host_waits():
        got = jax.block_until_ready(run(x, i))
    assert int(got.status[0]) == 0
    np.testing.assert_array_equal(np.asarray(got.offsets), want.offsets)
    for name, expect in (("schema", want.schema), ("parent", want.parent), ("binding", want.binding),
                         ("noop", want.noop)):
        np.testing.assert_array_equal(np.asarray(getattr(got, name))[:total], expect, err_msg=name)
    succ = np.ascontiguousarray(np.asarray(got.succ)[:total]).view(np.uint64)
    np.testing.assert_array_equal(succ.reshape(total, -1), want.succ)
    np.testing.assert_array_equal(np.asarray(got.succ_hash)[:total],
                                  np.ascontiguousarray(want.succ_hash).view(np.uint32).reshape(-1, 2))


MANY = ("(define (domain many) (:requirements :strips :numeric-fluents) (:predicates (ok ?o)) (:functions (n))"
        " (:action take :parameters (?o) :precondition (and (ok ?o) (< (n) 2))"
        " :effect (and (not (ok ?o)) (increase (n) 1))))")


def test_more_objects_than_the_numeric_kernels_take_run_on_the_host():
    """600 objects: the expansions wait for the host, and the environments take the general path."""
    dev = gpu()
    rt = pytest.importorskip("mymyr.rl.torch")
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    names = " ".join(f"o{i}" for i in range(600))
    problem = (f"(define (problem p) (:domain many) (:objects {names}) (:init (ok o0) (ok o599) (ok o300) (= (n) 0))"
               " (:goal (= (n) 2)))")
    table = rl.as_table(mymyr.Task(mymyr.Domain.from_string(MANY).instantiate_string(problem)))
    assert "512 objects" in rt.fast_unsupported(table)
    ids = torch.zeros(2, dtype=torch.int32)
    host_env, env = (rt.BatchedEnv(table, 2, device=d, max_steps=4) for d in ("cpu", dev))
    want, got = (rl.expand(table, e.states, ids.to(e.states.device)) for e in (host_env, env))
    assert want.schema.shape[0] == 6
    for name in ("succ", "schema", "binding", "offsets"):
        assert torch.equal(getattr(got, name).cpu(), getattr(want, name)), name
    for _ in range(3):
        action = torch.ones(2, dtype=torch.int64)
        a, b = host_env.step(action), env.step(action.to(dev))
        for name in ("states", "reward", "terminated", "truncated", "goal", "count"):
            assert torch.equal(getattr(b, name).cpu(), getattr(a, name)), name
    env.check_errors()


ORDERED = """(define (domain ordered) (:requirements :strips :numeric-fluents :action-costs)
  (:predicates (p ?o) (q ?o) (done ?o)) (:functions (n) (f ?o) (total-cost))
  (:action a :parameters %s :precondition (and %s (<= (f ?x1) (n)))
    :effect (and (done ?x0) (increase (n) 1) (increase (f ?x2) 1) (increase (total-cost) (+ (f ?x0) 0.5)))))"""


def ordered_task(objects, parameters):
    """One schema whose numeric and unary preconditions are on later parameters, so that the matcher binds them out of
    parameter order; some values are above the bound and one is missing."""
    names = [f"o{i:03}" for i in range(objects)]
    atoms = [f"(p {o})" for o in names[1::objects // 3]] + [f"(q {o})" for o in names[::objects - 1]]
    values = [f"(= (f {o}) {3 * (i % 4 == 1)})" for i, o in enumerate(names) if i != objects - 2]
    variables = " ".join(f"?x{i}" for i in range(parameters))
    preconditions = "(p ?x2)" + (" (q ?x3)" if parameters > 3 else "")
    problem = (f"(define (problem x) (:domain ordered) (:objects {' '.join(names)})"
               f" (:init (= (n) 1) (= (total-cost) 0) {' '.join(atoms)} {' '.join(values)})"
               " (:goal (>= (n) 1000)) (:metric minimize (total-cost)))")
    domain = mymyr.Domain.from_string(ORDERED % (f"({variables})", preconditions))
    return mymyr.Task(domain.instantiate_string(problem))


@pytest.mark.parametrize("objects, parameters", [(8, 3), (10, 3), (50, 3), (40, 4)])
def test_the_device_step_picks_every_one_of_many_successors(objects, parameters):
    """Indices of the canonical order, every one of a few hundred successors of one schema and 500 spread over thousands,
    with keys that take up to four passes of the device's search."""
    gpu()
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    rt = pytest.importorskip("mymyr.rl.torch")
    task = ordered_task(objects, parameters)
    count = int(rt.BatchedEnv(task, 1).count[0])
    assert count > 64
    n = min(count, 500)
    host_env = rt.BatchedEnv(task, n, autoreset=False, costs=True)
    dev_env = rt.BatchedEnv(task, n, device="cuda", autoreset=False, costs=True)
    assert dev_env.core.fast
    matcher = rt.BatchedEnv(task, n, autoreset=False, costs=True, canonical_order=False)
    action = torch.linspace(0, count - 1, n, dtype=torch.float64).round().long()
    for step in range(3):
        a = host_env.step(action)
        on_device = action.cuda()
        with no_host_waits():
            b = dev_env.step(on_device)
        for f in ("schema", "binding", "cost", "count", "invalid", "goal"):
            assert torch.equal(getattr(a, f), getattr(b, f).cpu()), (step, f)
        assert torch.equal(host_env.states, dev_env.states.cpu()), step
        if step == 0:  # the matcher's order is another one
            assert not torch.equal(matcher.step(action).binding, a.binding)
        action = (torch.arange(n) * 7919 + step) % host_env.count.clamp(min=1)
    dev_env.check_errors()
