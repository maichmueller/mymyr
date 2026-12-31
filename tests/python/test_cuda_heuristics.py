"""The device heuristics and searches: rl.RowHeuristic on torch CUDA rows of walk states against
mymyr.search.Heuristic; astar / gbfs at batch 1 against mymyr.search.astar /
gbfs (statistics and plan), larger batches against the optimal cost with replayed plans; weights, cost bounds and
anytime_astar against mymyr.search on suite tasks and random small tasks; ehc against mymyr.search.ehc (helpful
actions, fallbacks and budgets); refusals.

Runs only when a GPU is made visible explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_cuda_heuristics.py
"""

import math
import os
import random

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import mymyr  # noqa: E402
import mymyr.search  # noqa: E402
from mymyr import rl  # noqa: E402
from conftest import ROOT, SMALL_TASKS, text_task, walk  # noqa: E402

mc = pytest.importorskip("mymyr.cuda", reason="mymyr was built without the CUDA backend", exc_type=ImportError)
if not mc.available():
    pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)", allow_module_level=True)


@pytest.fixture(scope="module")
def ctx():
    c = mc.Context(0, max_bytes=2 << 30)
    yield c
    c.synchronize()


def replay(task, plan, start=None):
    s = task.initial_state if start is None else start
    for a in plan:
        assert task.is_applicable(s, a)
        s = task.apply(s, a)
    return s


def device_rows(task, states, extra=0):
    """The atom words of States as a torch CUDA tensor [N, W + extra]."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch has no CUDA device")
    W = max(task.words, max(s.num_words for s in states)) + extra
    rows = np.zeros((len(states), W), dtype=np.uint64)
    for i, s in enumerate(states):
        rows[i, : s.num_words] = s.words
    return torch.from_numpy(rows.view(np.int64)).cuda()


def values_of(heuristic, rows):
    """The values of device rows as floats; every row has one."""
    value, status = heuristic(rows)
    assert value.is_cuda and not status.any().item()
    return value.cpu().tolist()


def as_float32(values):
    return [float(np.float32(v)) for v in values]


@pytest.mark.parametrize("name", SMALL_TASKS)
@pytest.mark.parametrize("kind", ["max", "add", "ff", "h2", "set_additive", "lmcut"])
def test_heuristic_equals_cpu(name, kind):
    task = text_task(name, atoms="dense")
    states = walk(task, steps=25, seed=5, walks=3)
    h = rl.RowHeuristic(task, kind)
    cpu = mymyr.search.Heuristic(task, kind)
    assert values_of(h, device_rows(task, states)) == as_float32(cpu(s) for s in states)
    assert h.kind == kind and h.counters["operators"] > 0 and h.counters["device_bytes"] > 0


def test_heuristic_real_costs():
    task = text_task("depot__p02", atoms="dense")
    states = walk(task, steps=10, seed=2, walks=1)[-3:]
    for kind in ("max", "add", "h2", "set_additive", "lmcut"):
        h = rl.RowHeuristic(task, kind, costs="real")
        cpu = mymyr.search.Heuristic(task, kind, costs="real")
        assert values_of(h, device_rows(task, states)) == as_float32(cpu(s) for s in states)


@pytest.mark.parametrize("kind", ["ff", "h2", "set_additive"])
def test_heuristic_of_wider_rows_on_another_stream(kind):
    torch = pytest.importorskip("torch")
    task = text_task("blocks__probBLOCKS-8-0", atoms="dense")
    states = walk(task, steps=30, seed=7, walks=4)
    rows = device_rows(task, states, extra=1)
    h = rl.RowHeuristic(task, kind)
    want = values_of(h, rows)
    with torch.cuda.stream(torch.cuda.Stream()):
        copy = rows.clone()
        value = h(copy).value
        assert value.cpu().tolist() == want
    torch.cuda.synchronize()
    assert want == as_float32(mymyr.search.Heuristic(task, kind)(s) for s in states)


def test_heuristic_dead_ends():
    task = text_task("philosophers__p03-phil4", atoms="dense")
    states = walk(task, steps=40, seed=1, walks=6)
    cpu = mymyr.search.Heuristic(task, "max")
    assert values_of(rl.RowHeuristic(task, "max"), device_rows(task, states)) == as_float32(cpu(s) for s in states)


@pytest.mark.parametrize("problem", ["static_false", "contradiction"])
def test_a_goal_that_no_state_can_have_is_a_dead_end(ctx, problem):
    goals = ROOT / "tests/data/pddl/goals"
    task = mymyr.Task.from_pddl(goals / "domain.pddl", goals / f"{problem}.pddl", atoms="dense")
    states = walk(task, steps=10)
    rows = device_rows(task, states)
    for kind in ("max", "add", "ff", "h2", "set_additive", "lmcut"):
        assert set(values_of(rl.RowHeuristic(task, kind), rows)) == {math.inf}, kind
    dev, cpu = mc.astar(task, heuristic="max", ctx=ctx), mymyr.search.astar(task, heuristic="max")
    assert not dev.solved and (dev.status, dev.stats.expanded) == (cpu.status, cpu.stats.expanded)


@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "logistics00__probLOGISTICS-6-1", "depot__p02"])
@pytest.mark.parametrize("h", ["blind", "max", "lmcut"])
def test_astar_batch_one_is_the_cpu_search(ctx, name, h):
    task = text_task(name)
    cpu = mymyr.search.astar(task, heuristic=h, max_expanded=20000)
    dev = mc.astar(task, heuristic=h, ctx=ctx, batch=1, max_expanded=20000)
    assert dev.status == cpu.status and dev.solved == cpu.solved
    assert (dev.stats.expanded, dev.stats.generated, dev.stats.states) == (
        cpu.stats.expanded,
        cpu.stats.generated,
        cpu.stats.states,
    )
    assert [str(a) for a in dev.plan] == [str(a) for a in cpu.plan] and dev.cost == cpu.cost
    assert dev.evaluations == cpu.evaluations and dev.initial_h == cpu.initial_h
    assert dev.algorithm == "astar_eager (device)"
    assert dev.counters["steps"] > 0 and dev.counters["popped"] >= dev.stats.expanded


@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "gripper__prob05", "logistics00__probLOGISTICS-6-1"])
def test_astar_batches_find_optimal_plans(ctx, name):
    task = text_task(name)
    cpu = mymyr.search.astar(task, heuristic="max")
    assert cpu.solved
    for batch, single in ((64, True), (1000, True), (1000, False)):
        dev = mc.astar(task, heuristic="max", ctx=ctx, batch=batch, single_bucket=single)
        assert dev.solved and dev.cost == cpu.cost, (batch, single)
        assert replay(task, dev.plan) == dev.goal_state
        assert task.is_goal(dev.goal_state)
        assert dev.counters["max_batch"] <= batch
        again = mc.astar(task, heuristic="max", ctx=ctx, batch=batch, single_bucket=single, chunk_states=97)
        assert [str(a) for a in again.plan] == [str(a) for a in dev.plan]
        assert again.stats.expanded == dev.stats.expanded and again.stats.generated == dev.stats.generated


@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "gripper__prob05"])
def test_astar_with_lm_cut_in_batches_finds_optimal_plans(ctx, name):
    task = text_task(name)
    cpu = mymyr.search.astar(task, heuristic="lmcut")
    assert cpu.solved
    dev = mc.astar(task, heuristic="lmcut", ctx=ctx, batch=256)
    assert dev.solved and dev.cost == cpu.cost
    assert replay(task, dev.plan) == dev.goal_state and task.is_goal(dev.goal_state)


def test_gbfs(ctx):
    task = text_task("depot__p02")
    cpu = mymyr.search.gbfs(task, heuristic="add")
    one = mc.gbfs(task, heuristic="add", ctx=ctx, batch=1)
    assert [str(a) for a in one.plan] == [str(a) for a in cpu.plan]
    assert (one.stats.expanded, one.stats.generated) == (cpu.stats.expanded, cpu.stats.generated)
    many = mc.gbfs(task, ctx=ctx, batch=100)  # h_FF
    assert many.solved and many.algorithm == "gbfs_eager (device)"
    assert replay(task, many.plan) == many.goal_state


def test_start_and_budgets(ctx):
    task = text_task("blocks__probBLOCKS-8-0")
    start = walk(task, steps=6, seed=4, walks=1)[-1]
    cpu = mymyr.search.astar(task, heuristic="max", start=start)
    dev = mc.astar(task, heuristic="max", ctx=ctx, start=start, batch=100)
    assert dev.cost == cpu.cost and replay(task, dev.plan, start) == dev.goal_state
    cut = mc.astar(task, heuristic="blind", ctx=ctx, batch=1, max_expanded=50)
    assert cut.status == mymyr.search.astar(task, heuristic="blind", max_expanded=50).status
    assert cut.stats.expanded == 50 and not cut.solved
    assert mc.astar(task, ctx=ctx, max_seconds=0).status == mymyr.search.Status.OUT_OF_TIME


@pytest.mark.parametrize("name", ["astar", "gbfs", "anytime_astar", "ehc"])
def test_cancellation(ctx, name):
    run = getattr(mc, name)
    numeric = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-counters.txt"))
    for task in (text_task("blocks__probBLOCKS-8-0"), numeric):
        token = mymyr.search.CancelToken()
        limited = run(task, ctx=ctx, heuristic="max", cancel=token, max_expanded=10)
        assert limited.status != mymyr.search.Status.CANCELLED and limited.stats.expanded > 0
        token.request()
        r = run(task, ctx=ctx, heuristic="max", cancel=token)
        assert r.status == mymyr.search.Status.CANCELLED and r.stats.expanded == 0
        with pytest.raises(TypeError, match="CancelToken"):
            run(task, ctx=ctx, cancel=1)


def test_errors(ctx):
    numeric = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-counters.txt"))
    assert mc.astar(numeric, ctx=ctx, max_expanded=10).status == mymyr.search.astar(numeric, heuristic="max", max_expanded=10).status
    task = text_task("depot__p02")
    other = text_task("gripper__prob05")
    for search in (mc.astar, mc.gbfs):
        with pytest.raises(ValueError, match="'lmcount'"):
            search(task, heuristic="lmcount", ctx=ctx)
    with pytest.raises(ValueError, match="heuristic"):
        mc.astar(task, heuristic="nope", ctx=ctx)
    with pytest.raises(ValueError, match="batch"):
        mc.astar(task, ctx=ctx, batch=0)
    with pytest.raises(ValueError, match="another task"):
        mc.astar(task, ctx=ctx, start=other.initial_state)


NEGATIVE_COSTS = """(define (domain d) (:requirements :strips :negative-preconditions :action-costs)
 (:predicates (a) (goal)) (:functions (total-cost) (c))
 (:action on :parameters () :precondition (not (a)) :effect (and (a) (increase (total-cost) (c))))
 (:action off :parameters () :precondition (a) :effect (and (not (a)) (increase (total-cost) (c))))
 (:action finish :parameters () :precondition (a) :effect (and (goal) (increase (total-cost) 100))))"""
CONSTANT_NEGATIVE = """(define (domain d) (:requirements :strips :action-costs)
 (:predicates (goal)) (:functions (total-cost))
 (:action finish :parameters () :precondition () :effect (and (goal) (increase (total-cost) -1))))"""
FLUENT_NEGATIVE = """(define (domain d) (:requirements :numeric-fluents :action-costs)
 (:predicates (goal)) (:functions (total-cost) (x))
 (:action step :parameters () :precondition (< (x) 3) :effect (and (increase (x) 1) (increase (total-cost) (- 1 (x)))))
 (:action finish :parameters () :precondition (>= (x) 3) :effect (and (goal) (increase (total-cost) 10))))"""


def test_negative_costs_fail_as_on_the_cpu(ctx):
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    failed = mymyr.search.Status.FAILED

    def task_of(domain, init):
        problem = f"(define (problem p) (:domain d) (:init {init}) (:goal (goal)) (:metric minimize (total-cost)))"
        return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))

    # a cost of -1 from a static function: known on the transition
    task = task_of(NEGATIVE_COSTS, "(= (total-cost) 0) (= (c) -1)")
    assert mymyr.search.astar(task, heuristic="blind").status == failed
    for batch in (1, 64):
        a = mc.astar(task, ctx=ctx, heuristic="blind", batch=batch)
        assert a.status == failed and a.plan == [] and a.goal_state is None
        assert a.message.startswith("mymyr astar_eager (device): A* needs non-negative action costs"), a.message
        g = mc.gbfs(task, ctx=ctx, heuristic="blind", batch=batch)
        assert g.status == failed and g.plan == [] and "the CPU GBFS accepts negative costs" in g.message, g.message
    assert mymyr.search.gbfs(task, heuristic="blind").solved
    # a constant negative cost: before the search starts, with the CPU's message
    task = task_of(CONSTANT_NEGATIVE, "(= (total-cost) 0)")
    cpu = mymyr.search.astar(task, heuristic="blind")
    assert cpu.status == failed and "negative action cost" in cpu.message
    for search in (mc.astar, mc.gbfs):
        r = search(task, ctx=ctx, heuristic="blind")
        assert (r.status, r.message) == (failed, cpu.message)
    # a cost that depends on a numeric fluent: the numeric device A* fails at the transition that lowers g, as the CPU
    task = task_of(FLUENT_NEGATIVE, "(= (total-cost) 0) (= (x) 0)")
    cpu = mymyr.search.astar(task, heuristic="blind")
    dev = mc.astar(task, ctx=ctx, heuristic="blind")
    assert cpu.status == failed and (dev.status, dev.message) == (failed, cpu.message)
    assert mc.gbfs(task, ctx=ctx, heuristic="blind").cost == mymyr.search.gbfs(task, heuristic="blind").cost


@pytest.mark.parametrize("kind", ["h2", "set_additive"])
@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "cs-counters"])
def test_pair_heuristics_search_plans(ctx, kind, name):
    task = (
        mymyr.Task.from_text(ROOT / "tests/data/numeric_tasks" / f"{name}.txt")
        if name == "cs-counters"
        else text_task(name)
    )
    cpu = mymyr.search.astar(task, heuristic="h2")
    assert cpu.solved
    for batch in (1, 64):
        for search in (mc.astar, mc.gbfs):
            result = search(task, heuristic=kind, ctx=ctx, batch=batch, max_expanded=100000)
            assert result.solved and task.is_goal(replay(task, result.plan))
            if search is mc.astar and kind == "h2":
                assert result.cost == cpu.cost


def test_pair_heuristic_names_and_scratch_budget():
    task = text_task("depot__p02", atoms="dense")
    assert rl.RowHeuristic(task, "set_additive").kind == "set_additive"
    for kind in ("hsa", "setadd"):
        with pytest.raises(ValueError, match="unknown heuristic"):
            rl.RowHeuristic(task, kind)
    rows = device_rows(task, [task.initial_state])
    with pytest.raises(ValueError, match="instance 0 .*max_scratch_bytes is 16"):
        rl.RowHeuristic(task, "h2", max_scratch_bytes=16)(rows)
    assert values_of(rl.RowHeuristic(task, "h2"), rows) == values_of(
        rl.RowHeuristic(task, "h2", max_scratch_bytes=64 << 20), rows)


def test_h2_proposition_limit_names_the_size_and_limit(tmp_path):
    n = 8192
    path = tmp_path / "initial-propositions.txt"
    path.write_text(
        f"O {n}\nP 1\nF 1 p\nSI 0\nFI {n}\n"
        + "".join(f"0 {i}\n" for i in range(n))
        + "G 0\nA 0\nX 0\n"
    )
    task = mymyr.Task.from_text(str(path), atoms="dense")
    with pytest.raises(ValueError) as caught:
        rl.RowHeuristic(task, "h2")
    assert "8192" in str(caught.value) and "8191" in str(caught.value)


@pytest.mark.parametrize("objects", [65, 80, 129, 192])
@pytest.mark.parametrize("heuristic", ["blind", "max"])
def test_wide_best_first_equals_cpu(ctx, tmp_path, objects, heuristic):
    from conftest import wide_task

    task = wide_task(tmp_path, objects)
    assert task.words > 64
    for device_search, cpu_search in ((mc.astar, mymyr.search.astar), (mc.gbfs, mymyr.search.gbfs)):
        cpu = cpu_search(task, heuristic=heuristic)
        dev = device_search(task, ctx=ctx, heuristic=heuristic, batch=1, chunk_states=1)
        assert dev.status == cpu.status and dev.plan == cpu.plan
        assert dev.goal_state == cpu.goal_state and dev.cost == cpu.cost
        assert (dev.stats.expanded, dev.stats.generated) == (cpu.stats.expanded, cpu.stats.generated)


@pytest.mark.parametrize("heuristic", ["blind", "max"])
def test_ipc_astar_equals_cpu(ctx, rovers_task, heuristic):
    task = rovers_task
    cpu = mymyr.search.astar(task, heuristic=heuristic, max_expanded=2)
    dev = mc.astar(task, ctx=ctx, heuristic=heuristic, batch=1, max_expanded=2)
    assert dev.status == cpu.status and dev.plan == cpu.plan
    assert (dev.stats.expanded, dev.stats.generated) == (cpu.stats.expanded, cpu.stats.generated)


def test_very_wide_astar_respects_byte_reservations(tmp_path):
    from conftest import wide_task

    task = wide_task(tmp_path, objects=2048)
    assert task.words == 65536
    budget = 512 << 20
    small = mc.Context(0, max_bytes=budget)
    cpu = mymyr.search.astar(task, heuristic="blind")
    dev = mc.astar(task, ctx=small, heuristic="blind")
    assert dev.status == cpu.status and dev.plan == cpu.plan
    assert dev.goal_state == cpu.goal_state and dev.cost == cpu.cost
    assert dev.counters["device_bytes"] <= budget
    small.synchronize()


def test_lazy_astar_crosses_wide_boundary(ctx, tmp_path):
    from conftest import wide_task

    task = wide_task(tmp_path, atoms="lazy", initial_atoms=4093, extra_effects=True)
    assert task.words == 64
    dev = mc.astar(task, ctx=ctx, heuristic="blind", batch=1)
    cpu = mymyr.search.astar(task, heuristic="blind")
    assert task.words > 64 and dev.counters["widenings"] > 0
    assert dev.status == cpu.status and dev.plan == cpu.plan
    assert dev.goal_state == cpu.goal_state and dev.cost == cpu.cost
    assert (dev.stats.expanded, dev.stats.generated) == (cpu.stats.expanded, cpu.stats.generated)


@pytest.mark.parametrize("batch", [1, 64])
def test_wide_ipc_best_first_equals_cpu(ctx, blocksworld_wide, batch):
    task = blocksworld_wide
    assert task.words > 64
    for device_search, cpu_search in ((mc.astar, mymyr.search.astar), (mc.gbfs, mymyr.search.gbfs)):
        cpu = cpu_search(task, heuristic="blind", max_expanded=300)
        dev = device_search(task, ctx=ctx, heuristic="blind", batch=batch, max_expanded=300)
        assert dev.status == cpu.status
        if batch == 1:
            assert dev.plan == cpu.plan and dev.goal_state == cpu.goal_state
            assert (dev.stats.expanded, dev.stats.generated) == (cpu.stats.expanded, cpu.stats.generated)
        elif device_search is mc.astar:
            assert dev.cost == cpu.cost


def test_wide_best_first_keeps_the_requested_batch(ctx, tmp_path):
    """Rows of 18,924 words: a step still pops `batch` states (the rows are gathered a chunk at a time). The initial
    state has 1100 successors; the goal follows the last of them."""
    from conftest import wide_fan_task

    task = wide_fan_task(tmp_path)
    assert task.words > 16 << 10
    for device_search, cpu_search in ((mc.astar, mymyr.search.astar), (mc.gbfs, mymyr.search.gbfs)):
        cpu = cpu_search(task, heuristic="blind")
        dev = device_search(task, ctx=ctx, heuristic="blind", batch=512)
        assert dev.status == cpu.status and len(dev.plan) == len(cpu.plan) == 2
        assert dev.counters["max_batch"] == 512


def test_best_first_refuses_successors_beyond_memory(tmp_path):
    from conftest import fan_task, successor_refusal

    task = fan_task(tmp_path, 400)
    small = mc.Context(0, max_bytes=32 << 20)
    for device_search, name in ((mc.astar, r"device A\*"), (mc.gbfs, "device GBFS")):
        with pytest.raises(ValueError, match=successor_refusal(name, 160000, 32 << 20)):
            device_search(task, ctx=small, heuristic="blind", batch=1)
    small.synchronize()


def test_best_first_in_a_tiny_context_equals_cpu_or_names_its_bytes(tmp_path):
    """A 256 KiB context: the search's tables and buffers start within it, so that fans of 16 and 400 successors give
    the CPU's plan, and a fan of 1600 is refused with the bytes they need beside the bytes the context can still
    allocate."""
    import re

    from conftest import fan_task, successor_refusal

    tiny = mc.Context(0, max_bytes=256 << 10)
    searches = ((mc.astar, mymyr.search.astar, r"device A\*"), (mc.gbfs, mymyr.search.gbfs, "device GBFS"))
    for objects in (4, 20):
        task = fan_task(tmp_path, objects)
        for device_search, cpu_search, _ in searches:
            cpu = cpu_search(task, heuristic="blind")
            dev = device_search(task, ctx=tiny, heuristic="blind", batch=1)
            assert dev.status == cpu.status and dev.plan == cpu.plan
    task = fan_task(tmp_path, 40)
    for device_search, _, name in searches:
        with pytest.raises(ValueError, match=successor_refusal(name, 1600, 256 << 10)) as refused:
            device_search(task, ctx=tiny, heuristic="blind", batch=1)
        need, room = map(int, re.search(r"need (\d+) bytes.*allocate (\d+) bytes", str(refused.value)).groups())
        assert 0 < room < need
    tiny.synchronize()


# ---------------------------------------------------------------- weights, cost bounds and the anytime search


def random_task(seed, costs=(1,), derived=False, conditional=False, start_cost=0):
    """A small random STRIPS task: actions of one or two parameters with random preconditions and effects; `costs` the
    values of their total-cost effects (all 1: unit costs), with a derived predicate and conditional effects on
    demand."""
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    rng = random.Random(seed)
    objects = [f"o{i}" for i in range(rng.randint(3, 4))]
    predicates = ["p0", "p1", "p2", "p3"]

    def atom(*variables):
        if rng.random() < 0.25:
            return f"(r {rng.choice(variables)} {rng.choice(variables)})"
        return f"({rng.choice(predicates)} {rng.choice(variables)})"

    actions = []
    for i in range(rng.randint(4, 7)):
        variables = ["?x", "?y"][: rng.randint(1, 2)]
        pre = [atom(*variables) for _ in range(rng.randint(1, 2))]
        pre = [a if rng.random() < 0.7 else f"(not {a})" for a in pre]
        if derived and rng.random() < 0.4:
            pre.append(f"(d {rng.choice(variables)})")
        effects = [atom(*variables) for _ in range(rng.randint(1, 2))]
        if rng.random() < 0.6:
            effects.append(f"(not {atom(*variables)})")
        if conditional and rng.random() < 0.6:
            effects.append(f"(when {atom(*variables)} {atom(*variables)})")
        cost = f"(increase (total-cost) {rng.choice(costs)})"
        parameters = " ".join(f"{v} - item" for v in variables)
        actions.append(f"(:action a{i} :parameters ({parameters}) :precondition (and {' '.join(pre)}) "
                       f":effect (and {' '.join(effects)} {cost}))")
    axiom = "(:derived (d ?x - item) (exists (?y - item) (and (r ?x ?y) (p0 ?y))))" if derived else ""
    domain = (f"(define (domain random) (:requirements :adl :derived-predicates :action-costs) (:types item) "
              f"(:predicates {' '.join(f'({p} ?x - item)' for p in predicates)} (r ?x - item ?y - item)"
              f"{' (d ?x - item)' if derived else ''}) (:functions (total-cost)) {axiom} {' '.join(actions)})")
    init = {f"({rng.choice(predicates)} {rng.choice(objects)})" for _ in range(rng.randint(2, 5))}
    init |= {f"(r {rng.choice(objects)} {rng.choice(objects)})" for _ in range(rng.randint(1, 4))}
    goal = [f"({rng.choice(predicates)} {o})" for o in rng.sample(objects, rng.randint(2, 3))]
    if derived and rng.random() < 0.5:
        goal.append(f"(d {rng.choice(objects)})")
    problem = (f"(define (problem p) (:domain random) (:objects {' '.join(objects)} - item) "
               f"(:init {' '.join(sorted(init))} (= (total-cost) {start_cost})) (:goal (and {' '.join(goal)})) "
               f"(:metric minimize (total-cost)))")
    return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))


def random_numeric_task(seed):
    """A small random numeric task: bounded counters that step and transfer, costs that read them."""
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    rng = random.Random(seed)
    objects = [f"o{i}" for i in range(3)]
    weights = [rng.choice([1, 2, 3, 1.5]) for _ in range(3)]
    domain = f"""(define (domain counters) (:requirements :typing :numeric-fluents :action-costs)
      (:types item) (:predicates (on ?x - item)) (:functions (v ?x - item) (total-cost))
      (:action inc :parameters (?x - item) :precondition (< (v ?x) 5)
        :effect (and (increase (v ?x) 1) (increase (total-cost) {weights[0]})))
      (:action switch :parameters (?x - item) :precondition (>= (v ?x) 1)
        :effect (and (on ?x) (increase (total-cost) (+ {weights[1]} (v ?x)))))
      (:action move :parameters (?x - item ?y - item) :precondition (and (on ?x) (>= (v ?x) 2) (< (v ?y) 4))
        :effect (and (increase (v ?y) 2) (decrease (v ?x) 2) (increase (total-cost) {weights[2]}))))"""
    init = " ".join(f"(= (v {o}) {rng.randint(0, 2)})" for o in objects)
    goal = " ".join(f"(>= (v {o}) {rng.randint(2, 4)})" for o in objects[: rng.randint(2, 3)])
    problem = (f"(define (problem p) (:domain counters) (:objects {' '.join(objects)} - item) "
               f"(:init {init} (= (total-cost) 0)) (:goal (and {goal} (on {rng.choice(objects)}))) "
               f"(:metric minimize (total-cost)))")
    return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))


RANDOM = {
    "unit": dict(),
    "costs": dict(costs=(1, 2, 5)),
    "zero": dict(costs=(0, 0, 1, 3), start_cost=7),
    "conditional": dict(costs=(1, 2), conditional=True),
    "derived": dict(costs=(1, 3), derived=True, conditional=True),
}


def solvable_random(kind, count, first=0):
    """`count` solvable random tasks of RANDOM[kind] (or numeric ones) with their optimal costs: those whose optimal
    plan has at least three actions."""
    out = []
    for seed in range(first, first + 400):
        task = random_numeric_task(seed) if kind == "numeric" else random_task(seed, **RANDOM[kind])
        r = mymyr.search.astar(task, heuristic="blind", max_expanded=3000)
        if r.solved and len(r.plan) >= 3:
            out.append((task, r.cost))
            if len(out) == count:
                return out
    raise AssertionError(f"too few solvable random tasks of kind {kind}")


def outcome(r, pruned=True):
    """What a batch-1 device search shares with the CPU's (`pruned`: not under a bound with several action costs)."""
    return (str(r.status), r.stats.expanded, r.stats.generated, r.stats.states, r.evaluations, r.dead_ends, r.reopened,
            r.cost, r.initial_h, [str(a) for a in r.plan], r.stats.pruned if pruned else None)


@pytest.mark.parametrize("kind", ["unit", "costs", "zero", "conditional", "derived", "numeric"])
def test_weighted_and_bounded_astar_at_batch_one_is_the_cpu_search(ctx, kind):
    for task, optimum in solvable_random(kind, 3):
        for heuristic in ("blind", "max", "ff"):
            for weight, bound in [(1, optimum), (1, optimum + 1), (1.2, None), (2, None), (2.5, optimum + 2),
                                  (5, 1.5 * optimum + 2), (1, -1.0)]:
                options = dict(heuristic=heuristic, weight=weight, cost_bound=bound, max_expanded=4000)
                cpu = mymyr.search.astar(task, **options)
                dev = mc.astar(task, ctx=ctx, batch=1, **options)
                pruned = bound is None or kind in ("unit", "numeric")
                assert outcome(dev, pruned) == outcome(cpu, pruned), (heuristic, weight, bound)


@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "depot__p02", "logistics00__probLOGISTICS-6-1",
                                  "miconic-simpleadl__s10-2", "openstacks-opt08-adl__p03", "pegsol-08-strips__p22",
                                  "sokoban-opt08-strips__p14"])
def test_weighted_astar_of_suite_tasks_at_batch_one(ctx, name):
    task = text_task(name)
    for heuristic, weight, bound in [("ff", 2, None), ("max", 1.2, None), ("add", 5, None), ("ff", 2.5, 40.0),
                                     ("max", 1, 20.0)]:
        options = dict(heuristic=heuristic, weight=weight, cost_bound=bound, max_expanded=600)
        cpu = mymyr.search.astar(task, **options)
        dev = mc.astar(task, ctx=ctx, batch=1, **options)
        assert outcome(dev, bound is None) == outcome(cpu, bound is None), (heuristic, weight, bound)


@pytest.mark.parametrize("kind", ["unit", "costs", "zero", "conditional", "derived", "numeric"])
def test_weights_and_bounds_hold_with_every_batch(ctx, kind):
    for task, optimum in solvable_random(kind, 3, first=1000):
        for batch in (3, 64, 1000):
            for heuristic in ("blind", "max"):
                for weight in (1, 1.2, 2.5):
                    r = mc.astar(task, ctx=ctx, heuristic=heuristic, weight=weight, batch=batch)
                    assert r.solved and r.cost <= weight * optimum + 1e-9, (batch, heuristic, weight)
                    assert weight != 1 or r.cost == optimum
                    assert replay(task, r.plan) == r.goal_state and task.is_goal(r.goal_state)
                    # a bound at a weighted search's own reach: an optimal plan is below optimum + 1
                    under = mc.astar(task, ctx=ctx, heuristic=heuristic, weight=weight, batch=batch,
                                     cost_bound=optimum + 0.5)
                    assert under.solved and under.cost == optimum, (batch, heuristic, weight)
                    nothing = mc.astar(task, ctx=ctx, heuristic=heuristic, weight=weight, batch=batch,
                                       cost_bound=optimum)
                    assert nothing.status == mymyr.search.Status.EXHAUSTED and nothing.plan == []


def test_weighted_suite_plans_stay_within_the_weight(ctx):
    for name in ("blocks__probBLOCKS-8-0", "depot__p02", "gripper__prob05"):
        task = text_task(name)
        optimum = mymyr.search.astar(task, heuristic="lmcut").cost
        for weight in (1.2, 2, 5):
            r = mc.astar(task, ctx=ctx, heuristic="max", weight=weight, batch=500, max_expanded=300000)
            assert r.status == mymyr.search.Status.OUT_OF_STATES or r.cost <= weight * optimum
            r = mc.astar(task, ctx=ctx, heuristic="lmcut", weight=weight, batch=500)
            assert r.solved and r.cost <= weight * optimum and replay(task, r.plan) == r.goal_state


@pytest.mark.parametrize("weight", [65536, 65537, 2**31, 1e16, 1e300, 1.0000000001])
def test_large_and_fine_weights(ctx, weight):
    for task, _ in solvable_random("costs", 2, first=2000):
        for heuristic in ("max", "ff"):
            options = dict(heuristic=heuristic, weight=weight, max_expanded=2000)
            assert outcome(mc.astar(task, ctx=ctx, batch=1, **options)) == outcome(mymyr.search.astar(task, **options))


def test_an_f_past_32_bits_keeps_its_order(ctx):
    # costs of 100000 and a weight of 65536: f does not fit the integer keys
    found = 0
    for seed in range(40):
        task = random_task(seed, costs=(100000, 200000, 500000))
        options = dict(heuristic="max", weight=65536, max_expanded=2000)
        cpu = mymyr.search.astar(task, **options)
        if not cpu.solved or len(cpu.plan) < 3:
            continue
        assert cpu.initial_h * 65536 >= 2**32
        for batch in (1, 64):
            dev = mc.astar(task, ctx=ctx, batch=batch, **options)
            assert dev.solved and replay(task, dev.plan) == dev.goal_state
            if batch == 1:
                assert outcome(dev) == outcome(cpu)
        # an overflow widens the keys of its weight, not those of the later, smaller ones
        r = mc.anytime_astar(task, ctx=ctx, heuristic="max", weights=(65536, 1), batch=1, max_expanded=4000)
        assert len(r.iterations) == 2 and r.counters["wide_searches"] == 1
        found += 1
        if found == 3:
            break
    assert found == 3


def test_wide_keys_are_chosen_for_each_iteration(ctx):
    task = text_task("blocks__probBLOCKS-8-0")
    for weight, wide in ((1.5, 1), (2, 0), (65537, 1)):
        r = mc.astar(task, ctx=ctx, heuristic="max", weight=weight, max_expanded=100)
        assert r.counters["wide_searches"] == wide, weight
    r = mc.anytime_astar(task, ctx=ctx, heuristic="max", weights=(1.5, 1))
    assert len(r.iterations) == 2 and r.counters["wide_searches"] == 1


def test_pruned_counts_a_state_once_per_expansion_under_a_bound(ctx):
    # two actions reach (p), the second more cheaply, both beyond the bound: the CPU counts each, the device the state
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    domain = """(define (domain two) (:requirements :strips :action-costs) (:predicates (s) (p) (g))
      (:functions (total-cost))
      (:action dear :parameters () :precondition (s) :effect (and (p) (increase (total-cost) 3)))
      (:action cheap :parameters () :precondition (s) :effect (and (p) (increase (total-cost) 2)))
      (:action finish :parameters () :precondition (p) :effect (and (g) (increase (total-cost) 1))))"""
    problem = """(define (problem p) (:domain two) (:init (s) (= (total-cost) 0)) (:goal (g))
      (:metric minimize (total-cost)))"""
    task = mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))
    for bound, counts in ((1.5, (2, 1)), (math.inf, (0, 0))):
        options = dict(heuristic="blind", cost_bound=bound)
        cpu, dev = mymyr.search.astar(task, **options), mc.astar(task, ctx=ctx, batch=1, **options)
        assert outcome(dev, False) == outcome(cpu, False), bound
        assert (cpu.stats.pruned, dev.stats.pruned) == counts, bound


def test_the_time_budget_counts_the_preparation_once(ctx):
    task = text_task("folding-opt23-adl__p01")  # its grounding takes much longer than a first expansion

    def run(**options):
        return mc.anytime_astar(task, ctx=ctx, heuristic="ff", weights=(5,), batch=100, **options)

    setup = min(run(max_expanded=1).setup_seconds for _ in range(4))
    # a budget of 1.6 preparations leaves time to search; with the preparation counted twice it would leave none
    assert any(run(max_seconds=1.6 * setup).stats.expanded for _ in range(5))


@pytest.mark.parametrize("search", ["astar", "gbfs"])
def test_the_time_budget_of_a_numeric_search_holds_from_the_call(ctx, search):
    # a grounding of 27000 actions takes far longer than evaluating the start state
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    domain = """(define (domain many) (:requirements :typing :numeric-fluents) (:types item)
      (:predicates (on ?x - item)) (:functions (v ?x - item))
      (:action move :parameters (?x - item ?y - item ?z - item) :precondition (>= (v ?x) 1)
        :effect (and (on ?y) (decrease (v ?x) 1) (increase (v ?z) 1))))"""
    objects = [f"o{i}" for i in range(30)]
    init = " ".join(f"(= (v {o}) {int(o in ('o0', 'o1'))})" for o in objects)
    goal = " ".join(f"(on {o})" for o in objects[:12])
    problem = f"""(define (problem p) (:domain many) (:objects {' '.join(objects)} - item) (:init {init})
      (:goal (and {goal})))"""
    task = mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))

    def run(**options):
        return getattr(mc, search)(task, ctx=ctx, heuristic="ff", batch=1, **options)

    setup = min(run(max_expanded=1).setup_seconds for _ in range(4))
    r = run(max_seconds=setup / 2)
    assert r.status == mymyr.search.Status.OUT_OF_TIME and r.stats.expanded == 0


def test_weight_and_bound_at_the_start(ctx):
    task, optimum = solvable_random("zero", 1)[0]  # total-cost starts at 7
    for bound in (-1.0, 6.5, 7.0, 7.5, optimum, math.inf):
        for heuristic in ("blind", "max"):
            options = dict(heuristic=heuristic, cost_bound=bound)
            dev = mc.astar(task, ctx=ctx, batch=1, **options)
            assert outcome(dev, False) == outcome(mymyr.search.astar(task, **options), False)
    with pytest.raises(ValueError, match="weight must be"):
        mc.astar(task, ctx=ctx, weight=0.5)
    with pytest.raises(ValueError, match="weight"):
        mc.astar(task, ctx=ctx, weight=math.inf)
    with pytest.raises(ValueError, match="cost bound is NaN|cost_bound"):
        mc.astar(task, ctx=ctx, cost_bound=math.nan)


def anytime_record(r):
    return (str(r.status), r.cost, r.optimal, [str(a) for a in r.plan], r.stats.expanded, r.stats.generated,
            r.stats.states, r.evaluations,
            [(i.weight, i.cost_bound, str(i.status), i.stats.expanded, i.stats.states, i.evaluations, i.cost)
             for i in r.iterations],
            [(s.cost, s.weight, s.iteration, s.expanded, s.length) for s in r.solutions])


@pytest.mark.parametrize("kind", ["unit", "costs", "zero", "conditional", "derived", "numeric"])
def test_anytime_at_batch_one_is_the_cpu_search(ctx, kind):
    for task, optimum in solvable_random(kind, 3, first=3000):
        for heuristic, weights in (("ff", (5, 3, 2, 1)), ("max", (2.5, 1.2, 1)), ("blind", (1,))):
            cpu = mymyr.search.anytime_astar(task, heuristic=heuristic, weights=weights)
            dev = mc.anytime_astar(task, ctx=ctx, heuristic=heuristic, weights=weights, batch=1)
            assert anytime_record(dev) == anytime_record(cpu), (heuristic, weights)
            assert dev.cost == optimum or heuristic == "ff"


@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "depot__p02", "gripper__prob05"])
def test_anytime_finds_cheaper_plans_until_optimal(ctx, name):
    task = text_task(name)
    optimum = mymyr.search.astar(task, heuristic="lmcut").cost
    for batch in (20, 200):
        r = mc.anytime_astar(task, ctx=ctx, heuristic="lmcut", weights=(5, 2, 1), batch=batch)
        assert r.solved and r.optimal and r.cost == optimum and r.algorithm == "anytime_astar (device)"
        assert [s.cost for s in r.solutions] == sorted({s.cost for s in r.solutions}, reverse=True)
        assert r.solutions[-1].cost == r.cost and replay(task, r.plan) == r.goal_state and task.is_goal(r.goal_state)
        assert r.stats.expanded == sum(i.stats.expanded for i in r.iterations)
        assert r.counters["steps"] > 0


def test_anytime_budgets_bounds_and_refusals(ctx):
    task = text_task("blocks__probBLOCKS-8-0")
    for options in (dict(max_expanded=40), dict(max_expanded=400, max_expanded_local=60), dict(cost_bound=19.0),
                    dict(cost_bound=18.0), dict(max_depth=17), dict(reopen=False),
                    dict(start=walk(task, steps=6, seed=4, walks=1)[-1])):
        # (h_FF is inadmissible: without a budget the last iteration expands every state cheaper than its plan)
        options.setdefault("max_expanded", 1500)
        cpu = mymyr.search.anytime_astar(task, heuristic="ff", **options)
        dev = mc.anytime_astar(task, ctx=ctx, heuristic="ff", batch=1, **options)
        assert anytime_record(dev) == anytime_record(cpu), options
    # max_states bounds the states of the whole search (the device checks it between chunks)
    out = mc.anytime_astar(task, ctx=ctx, heuristic="ff", max_states=300, batch=1)
    assert out.iterations[-1].status == mymyr.search.Status.OUT_OF_STATES
    assert sum(i.stats.states for i in out.iterations) < 320
    out = mc.anytime_astar(task, ctx=ctx, max_seconds=0)
    assert out.status == mymyr.search.Status.OUT_OF_TIME and not out.plan and not out.solutions
    with pytest.raises(ValueError, match="mymyr: .*lazy"):
        mc.anytime_astar(task, ctx=ctx, lazy=True)
    for weights, message in (((), "the weights are empty"), ((2, 3), "must not increase"),
                             ((2, 0.5), "weights must be")):
        with pytest.raises(ValueError, match=message):
            mc.anytime_astar(task, ctx=ctx, weights=weights)


def test_anytime_grows_and_reuses_the_device_memory(ctx):
    # tables and steps that grow in the first iteration serve the later ones
    task = text_task("logistics00__probLOGISTICS-6-1")
    r = mc.anytime_astar(task, ctx=ctx, heuristic="max", weights=(3, 1.5, 1), batch=2000)
    assert r.solved and r.optimal and r.cost == mymyr.search.astar(task, heuristic="max").cost
    for i, iteration in enumerate(r.iterations):
        alone = mc.astar(task, ctx=ctx, heuristic="max", weight=iteration.weight, cost_bound=iteration.cost_bound,
                         batch=2000)
        assert (alone.stats.expanded, alone.stats.states, str(alone.status)) == (
            iteration.stats.expanded, iteration.stats.states, str(iteration.status)), i


def ehc_record(r, fallback_counts):
    """What cuda.ehc shares with mymyr.search.ehc: everything hill-climbing does, and with `fallback_counts` (a
    fallback that is the CPU's search node for node) the totals after a fallback too."""
    e = r.ehc
    out = (str(r.status), r.message, r.initial_h, e.lookaheads, e.improvements, e.retries, e.max_depth, e.expanded,
           e.evaluations, e.failed, e.fallback)
    if fallback_counts or not e.fallback:
        out += (r.cost, [str(a) for a in r.plan], r.stats.expanded, r.stats.generated, r.stats.pruned, r.stats.states,
                r.evaluations, r.dead_ends)
    return out


EHC_MODES = {"ff": ("auto", "off", "only", "first"), "set_additive": ("auto", "only"), "max": ("auto",),
             "add": ("auto",), "blind": ("off",)}


@pytest.mark.parametrize("kind", ["unit", "costs", "zero", "conditional", "derived", "numeric"])
def test_ehc_is_the_cpu_search(ctx, kind):
    for task, _ in solvable_random(kind, 4, first=4000):
        for heuristic, modes in EHC_MODES.items():
            for mode in modes:
                for fallback in ("none", "gbfs"):
                    options = dict(heuristic=heuristic, helpful_actions=mode, fallback=fallback, max_expanded=3000)
                    cpu = mymyr.search.ehc(task, **options)
                    # the device GBFS at batch 1 is the CPU's with max and add
                    same = heuristic in ("max", "add")
                    for batch in (1, 3, 1000):
                        dev = mc.ehc(task, ctx=ctx, batch=batch, **options)
                        counts = same and batch == 1
                        assert ehc_record(dev, counts) == ehc_record(cpu, counts), (heuristic, mode, fallback, batch)
                        if dev.solved:
                            assert replay(task, dev.plan) == dev.goal_state and task.is_goal(dev.goal_state)


@pytest.mark.parametrize("name", SMALL_TASKS)
def test_ehc_of_suite_tasks(ctx, name):
    task = text_task(name)
    for heuristic, mode in (("ff", "auto"), ("ff", "off"), ("ff", "only"), ("set_additive", "auto"), ("add", "auto")):
        options = dict(heuristic=heuristic, helpful_actions=mode, fallback="none", max_expanded=1500)
        cpu = mymyr.search.ehc(task, **options)
        for batch in (1, 1000):
            dev = mc.ehc(task, ctx=ctx, batch=batch, **options)
            assert ehc_record(dev, False) == ehc_record(cpu, False), (heuristic, mode, batch)
            assert dev.algorithm == "ehc (device)" and dev.counters["expanded"] >= dev.ehc.expanded


def test_ehc_budgets_and_start(ctx):
    task = text_task("blocks__probBLOCKS-8-0")
    budgets = [dict(max_expanded=n) for n in (0, 1, 2, 5, 13, 60)] + [dict(max_states=n) for n in (1, 2, 7, 30, 200)]
    budgets += [dict(max_depth=n) for n in (0, 1, 2, 4, 30)]
    budgets.append(dict(start=walk(task, steps=8, seed=9, walks=1)[-1]))
    for options in budgets:
        options.setdefault("max_expanded", 400)  # (a fallback that a depth limit cannot end would go through the space)
        for heuristic in ("ff", "add"):
            cpu = mymyr.search.ehc(task, heuristic=heuristic, **options)
            for batch in (1, 64):
                dev = mc.ehc(task, ctx=ctx, heuristic=heuristic, batch=batch, **options)
                # a fallback: the device GBFS counts its expansions up to the budget as the CPU's with add at batch 1
                if not cpu.ehc.fallback:
                    assert ehc_record(dev, False) == ehc_record(cpu, False), (heuristic, batch, options)
                elif heuristic == "add" and batch == 1:
                    assert ehc_record(dev, True) == ehc_record(cpu, True), (heuristic, batch, options)
    out = mc.ehc(task, ctx=ctx, max_seconds=0)
    assert out.status == mymyr.search.Status.OUT_OF_TIME and not out.plan


def test_ehc_edges_and_refusals(ctx):
    task = text_task("gripper__prob05")
    goal = mymyr.search.ehc(task).goal_state
    at_goal = mc.ehc(task, ctx=ctx, start=goal)
    assert at_goal.solved and at_goal.plan == [] and at_goal.cost == 0 and at_goal.ehc.lookaheads == 0
    for mode in ("only", "first"):
        r = mc.ehc(task, ctx=ctx, heuristic="max", helpful_actions=mode)
        assert r.status == mymyr.search.Status.FAILED
        assert r.message == mymyr.search.ehc(task, heuristic="max", helpful_actions=mode).message
    for options, message in ((dict(helpful_actions="some"), "helpful_actions"), (dict(fallback="astar"), "fallback"),
                             (dict(heuristic="lmcount"), "mymyr: "), (dict(batch=0), "batch")):
        with pytest.raises(ValueError, match=message):
            mc.ehc(task, ctx=ctx, **options)
    with pytest.raises(TypeError, match="start"):
        mc.ehc(task, ctx=ctx, start=3)
    with mc.sync_debug_mode("error"), pytest.raises(RuntimeError, match="mymyr: ehc waits for the device"):
        mc.ehc(task, ctx=ctx)


def test_ehc_of_a_grounding_without_actions(ctx):
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    domain = """(define (domain idle) (:requirements :strips :typing) (:types item) (:predicates (a ?x - item)
      (b ?x - item))
      (:action two :parameters (?x - item) :precondition (a ?x) :effect (b ?x))
      (:action three :parameters (?x - item) :precondition (b ?x) :effect (a ?x)))"""
    d = mymyr.Domain.from_string(domain)
    for init in ("", "(b o0)"):  # the goal out of reach, and already true
        problem = f"(define (problem p) (:domain idle) (:objects o0 o1 - item) (:init {init}) (:goal (b o0)))"
        task = mymyr.Task(d.instantiate_string(problem))
        for heuristic in ("ff", "set_additive"):
            for mode in ("auto", "off", "only", "first"):
                options = dict(heuristic=heuristic, helpful_actions=mode)
                cpu = mymyr.search.ehc(task, **options)
                dev = mc.ehc(task, ctx=ctx, **options)
                assert ehc_record(dev, True) == ehc_record(cpu, True), (init, heuristic, mode)


def metric_task(actions, goal, v=1):
    """A task whose metric t / v is undefined where (v) is 0."""
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    domain = f"""(define (domain ratio) (:requirements :strips :numeric-fluents :negative-preconditions)
      (:predicates (key) (s) (s2) (p) (q) (g) (h)) (:functions (v) (t)) {actions})"""
    problem = f"""(define (problem p) (:domain ratio) (:init (key) (= (v) {v}) (= (t) 0)) (:goal {goal})
      (:metric minimize (/ (t) (v))))"""
    return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))


def action(name, precondition, effect):
    return f"(:action {name} :parameters () :precondition {precondition} :effect (and {effect}))"


def test_ehc_of_an_undefined_metric_is_the_cpu_search(ctx):
    one = "(increase (t) 1)"
    spoil = action("spoil", "(not (h))", "(h) (assign (v) 0)")
    plain = action("first", "(not (p))", f"(p) {one}") + action("second", "(not (q))", f"(q) {one}")
    # the helpful actions lead into dead ends, so that only the fallback generates the undefined state
    dead = action("first", "(key)", f"(p) (not (key)) {one}") + action("second", "(key)", f"(q) (not (key)) {one}")
    for name, task, failing in (("lookahead", metric_task(plain + spoil, "(and (p) (q))"), "off"),
                                ("fallback", metric_task(dead + spoil, "(and (p) (q))"), "only"),
                                ("start", metric_task(plain, "(and (p) (q))", v=0), "auto")):
        cpu = mymyr.search.ehc(task, heuristic="ff", costs="unit", helpful_actions=failing)
        assert cpu.status == mymyr.search.Status.FAILED and cpu.ehc.fallback == (name == "fallback")
        for heuristic, mode in (("ff", "only"), ("ff", "off"), ("max", "auto"), ("blind", "auto")):
            for fallback in ("none", "gbfs"):
                options = dict(heuristic=heuristic, costs="unit", helpful_actions=mode, fallback=fallback)
                cpu = mymyr.search.ehc(task, **options)
                for batch in (1, 64):
                    dev = mc.ehc(task, ctx=ctx, batch=batch, **options)
                    got = (str(dev.status), dev.message, [str(a) for a in dev.plan], dev.ehc.fallback)
                    want = (str(cpu.status), cpu.message, [str(a) for a in cpu.plan], cpu.ehc.fallback)
                    assert got == want, (name, heuristic, mode, fallback, batch)
                    if not cpu.ehc.fallback:
                        assert (dev.stats.expanded, dev.stats.generated, dev.evaluations) == (
                            cpu.stats.expanded, cpu.stats.generated, cpu.evaluations), (name, heuristic, mode, batch)


def test_anytime_keeps_its_plan_when_an_iteration_meets_an_undefined_metric(ctx):
    one = "(increase (t) 1)"
    # the direct goal costs 10; the first weight takes it before it expands the state where spoil applies
    task = metric_task(
        action("direct", "(key)", "(g) (increase (t) 10)")
        + action("a", "(key)", f"(s) (not (key)) {one}")  # (no direct goal after this)
        + action("b", "(s)", f"(s2) {one}")
        + action("c", "(s2)", f"(g) {one}")
        + action("spoil", "(s)", "(h) (assign (v) 0)"),
        "(g)")
    options = dict(heuristic="max", costs="unit", weights=(5, 1))  # (a state metric: h of unit costs)
    cpu = mymyr.search.anytime_astar(task, **options)
    assert cpu.solved and [str(i.status) for i in cpu.iterations][1] == str(mymyr.search.Status.FAILED)
    for batch in (1, 64):
        dev = mc.anytime_astar(task, ctx=ctx, batch=batch, **options)
        assert (str(dev.status), dev.cost, [str(a) for a in dev.plan], dev.message, dev.optimal) == (
            str(cpu.status), cpu.cost, [str(a) for a in cpu.plan], cpu.message, cpu.optimal), batch
        assert [str(i.status) for i in dev.iterations] == [str(i.status) for i in cpu.iterations], batch
        # the failed iteration counts what it did before it failed
        counts = lambda r: [(i.stats.expanded, i.stats.generated, i.stats.states, i.stats.pruned, i.evaluations)
                            for i in r.iterations]
        assert counts(dev) == counts(cpu), batch


def test_ehc_of_wide_states(ctx, blocksworld_wide):
    task = blocksworld_wide
    for heuristic in ("ff", "max"):
        options = dict(heuristic=heuristic, fallback="none", max_expanded=60)
        cpu = mymyr.search.ehc(task, **options)
        for batch in (1, 64):
            dev = mc.ehc(task, ctx=ctx, batch=batch, **options)
            assert ehc_record(dev, False) == ehc_record(cpu, False), (heuristic, batch)
