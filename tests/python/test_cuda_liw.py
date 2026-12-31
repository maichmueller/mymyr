"""Device landmark novelty equals CPU LIW(1) and LIW(2), including launch grouping, budgets, seeded layer orders,
task tables and suites and numeric tasks."""

import collections
import os
import random
import re

import numpy as np
import pytest

import mymyr
import mymyr.search as search
from conftest import ROOT, SMALL_TASKS, random_landmarks, random_task, text_task, walk, wide_task
from test_cuda_iw import assert_equal, ctx, walk_goals  # noqa: F401

mc = pytest.importorskip("mymyr.cuda", reason="mymyr was built without the CUDA backend", exc_type=ImportError)
pytestmark = pytest.mark.skipif(not mc.available(), reason="no CUDA device")

GROUPINGS = [{}, {"max_searches": 1, "chunk_states": 1}, {"max_searches": 2, "chunk_states": 3}]
NUMERIC = ROOT / "tests/data/numeric_tasks"


def graphs_of(task):
    atoms = list(task.initial_state.atoms())[:4]
    return [
        search.FactLandmarkGraph(task, []),
        search.FactLandmarkGraph(task, atoms[:1], [atoms[:2], atoms[1:]]),
        search.approximate_fact_landmarks(task),
    ]


@pytest.mark.parametrize("name", SMALL_TASKS)
@pytest.mark.parametrize("grouping", [{}, {"disjunctive": True}, {"disjunctive": True, "all_private": True}])
@pytest.mark.parametrize("width", [1, 2])
def test_liw_shared_and_per_search_graphs(ctx, name, grouping, width):
    task = text_task(name)
    starts = walk(task, steps=4, seed=5, walks=1)[:4]
    graphs = graphs_of(task)
    graphs = [graphs[i % len(graphs)] for i in range(len(starts))]
    goals = walk_goals(starts, 2)
    conditions = [task.ground_condition([task.atom(k) for k in positive]) for positive, _ in goals]
    for landmarks in (graphs, graphs[-1]):
        states = 80 if width == 1 else 600
        cpu = [search.liw(task, start=s, goal=conditions[i], landmarks=landmarks[i] if isinstance(landmarks, list) else landmarks,
                          max_width=width, max_states=states, **grouping) for i, s in enumerate(starts)]
        for options in GROUPINGS:
            batch = mc.liw(task, starts, ctx=ctx, landmarks=landmarks, goals=conditions, max_width=width,
                           max_states=states, **grouping, **options)
            for i, expected in enumerate(cpu):
                assert_equal(batch, i, expected)


def test_landmarks_of_a_wrong_type(ctx):
    task = text_task(SMALL_TASKS[0])
    starts, graph = [task.initial_state], graphs_of(task)[1]
    for landmarks in (7, {graph}, {0: graph}, [3], ["graph"]):
        with pytest.raises(TypeError, match="mymyr: landmarks must"):
            mc.liw(task, starts, ctx=ctx, landmarks=landmarks)


@pytest.mark.parametrize("budget", [{}, {"max_states": 1}, {"max_states": 8}, {"max_expanded": 2},
                                   {"max_depth": 1}, {"max_seconds": 0}, {"max_states": 30},
                                   {"max_expanded": 12}, {"max_expanded_local": 6}])
@pytest.mark.parametrize("width_zero", ["expand_depth_one", "root_only"])
@pytest.mark.parametrize("width", [1, 2])
def test_liw_budgets_and_width_zero(ctx, budget, width_zero, width):
    task = text_task("blocks__probBLOCKS-8-0")
    # (without landmarks LIW(1) fails on this task, so the budgets reach LIW(2))
    graph = search.FactLandmarkGraph(task, []) if width == 2 else search.approximate_fact_landmarks(task)
    starts = [task.initial_state] * 3
    options = {"max_width": width, "width_zero": width_zero, **budget}
    batch = mc.liw(task, starts, ctx=ctx, landmarks=graph, chunk_states=1, **options)
    expected = search.liw(task, landmarks=graph, **options)
    for i in range(len(starts)):
        assert_equal(batch, i, expected)


@pytest.mark.parametrize("private", [False, True])
def test_liw_unshared_overlapping_ranks_and_bot(ctx, tmp_path, private):
    task = wide_task(tmp_path)
    goals = list(task.successor_states(task.initial_state))
    atoms = [task.atom(slot) for state in goals for slot in state.atom_slots() if slot not in task.initial_state.atom_slots()]
    graph = search.FactLandmarkGraph(task, atoms[:1], [atoms, atoms[-1:]])
    grouping = {"disjunctive": True, "all_private": private}
    if not private:
        grouping["unshared_atoms"] = atoms[-1:]
    starts = [task.initial_state, *goals]
    for width in (1, 2):
        batch = mc.liw(task, starts, ctx=ctx, landmarks=graph, max_width=width, chunk_states=1, max_searches=2,
                       **grouping)
        for i, start in enumerate(starts):
            assert_equal(batch, i, search.liw(task, start=start, landmarks=graph, max_width=width, **grouping))


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("width", [1, 2])
def test_liw_wide_rows_and_many_ranks(ctx, tmp_path, lazy, width):
    task = wide_task(tmp_path, atoms="lazy" if lazy else "dense", initial_atoms=4093 if lazy else 80,
                     extra_effects=lazy)
    # LIW(2)'s tables of 75 ranks over wide rows are hundreds of megabytes each: fewer ranks there
    graph = search.FactLandmarkGraph(task, list(task.initial_state.atoms())[:75 if width == 1 else 9])
    starts = [task.initial_state] * 3
    batch = mc.liw(task, starts, ctx=ctx, landmarks=graph, max_width=width, chunk_states=1,
                   table_bytes=1 << 20 if width == 1 else 64 << 20)
    expected = search.liw(task, landmarks=graph, max_width=width)
    for i in range(len(starts)):
        assert_equal(batch, i, expected)
    if not lazy:
        assert task.words > 64


@pytest.mark.parametrize("truncation", [None, 3])
@pytest.mark.parametrize("width", [1, 2])
def test_liw_rollout_seeds(ctx, truncation, width):
    task = text_task("blocks__probBLOCKS-8-0")
    graphs = graphs_of(task)
    seeds = [0, 1, 12345]
    for grouping in ({}, {"disjunctive": True}, {"disjunctive": True, "all_private": True}):
        states = 60 if width == 1 else 500
        cpu = [search.liw(task, landmarks=graphs[i], max_width=width, layer_order="randomized", seed=seed,
                          max_states=states, max_next_layer_states=truncation, **grouping)
               for i, seed in enumerate(seeds)]
        for options in GROUPINGS:
            batch = mc.rollouts(task, seeds, ctx=ctx, landmarks=graphs, max_width=width, max_states=states,
                                max_next_layer_states=truncation, **grouping, **options)
            for i, expected in enumerate(cpu):
                assert_equal(batch, i, expected)


def test_liw_rollouts_with_a_shared_graph_and_goal(ctx):
    task = text_task("blocks__probBLOCKS-8-0")
    graph = search.approximate_fact_landmarks(task)
    start = walk(task, steps=3, seed=2, walks=1)[-1]
    goal = task.ground_condition(list(task.initial_state.atoms())[:2])
    seeds = [3, 4, 99]
    cpu = [search.liw(task, start=start, goal=goal, landmarks=graph, max_width=1, layer_order="randomized", seed=seed,
                      max_states=200) for seed in seeds]
    for options in ({}, {"max_searches": 2, "chunk_states": 2}):
        batch = mc.rollouts(task, seeds, ctx=ctx, start=start, goal=goal, landmarks=graph, max_states=200, **options)
        for i, expected in enumerate(cpu):
            assert_equal(batch, i, expected)
            assert set(start.atom_slots()) <= set(batch.reached_slots(i))


def test_liw_chunk_shapes_replay(ctx):
    task = text_task("blocks__probBLOCKS-8-0")
    graph = search.approximate_fact_landmarks(task)
    starts = walk(task, steps=4, seed=1, walks=1)[:4]
    expected = [search.liw(task, start=s, landmarks=graph, max_width=1, max_states=300) for s in starts]
    for run in range(2):
        batch = mc.liw(task, starts, ctx=ctx, landmarks=graph, max_states=300, chunk_states=4)
        for i, cpu in enumerate(expected):
            assert_equal(batch, i, cpu)
    if os.environ.get("MYMYR_CUDA_GRAPHS") != "0":
        assert batch.counters["replays"] > 0


@pytest.mark.parametrize("width", [1, 2])
def test_liw_task_table(ctx, width):
    import mymyr.rl as rl

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    domain = ROOT / "tests/data/benchmarks/small/gripper/domain.pddl"
    tasks = [mymyr.Task.from_pddl(domain, ROOT / f"tests/data/table_instances/gripper/gripper-{n}.pddl", atoms="dense")
             for n in (4, 20)]
    table = rl.TaskTable(tasks)
    ids = [1, 0, 1, 0]
    starts = [tasks[i].initial_state for i in ids]
    graphs = [search.approximate_fact_landmarks(tasks[i]) for i in ids]
    rows = np.zeros((len(ids), table.words), dtype=np.uint64)
    for i, task_id in enumerate(ids):
        encoded = np.asarray(tasks[task_id].encode([starts[i]]))
        rows[i, :encoded.shape[1]] = encoded[0]
    for rows in (starts, rows):
        states = 40 if width == 1 else 2000
        for options in ({"max_searches": 1, "chunk_states": 1}, {}):
            batch = mc.liw(table, rows, ctx=ctx, task_ids=ids, landmarks=graphs, max_width=width, max_states=states,
                           **options)
            assert batch.task_ids == ids
            for i, task_id in enumerate(ids):
                cpu = search.liw(tasks[task_id], landmarks=graphs[i], max_width=width, max_states=states)
                assert_equal(batch, i, cpu)


def numeric_chains(tmp_path, places):
    """Two walkers on a chain of places that share a fuel count and count their visits of each place: instances of
    `places` places, whose numeric rows and, past 32 places, atom rows differ in width."""
    domain = tmp_path / "walkers.pddl"
    steps = "".join(f"""
 (:action step-{w} :parameters (?p ?q - place)
   :precondition (and (at-{w} ?p) (next ?p ?q) (>= (fuel) 1))
   :effect (and (not (at-{w} ?p)) (at-{w} ?q) (decrease (fuel) 1) (increase (visits ?q) 1)))""" for w in "ab")
    domain.write_text(f"""(define (domain walkers) (:requirements :strips :typing :numeric-fluents)
 (:types place)
 (:predicates (at-a ?p - place) (at-b ?p - place) (next ?p ?q - place))
 (:functions (fuel) (visits ?p - place)){steps})""")
    out = []
    for n in places:
        names = [f"p{i}" for i in range(n)]
        init = " ".join(f"(next {p} {q}) (next {q} {p})" for p, q in zip(names, names[1:]))
        visits = " ".join(f"(= (visits {p}) 0)" for p in names)
        problem = tmp_path / f"walkers-{n}.pddl"
        problem.write_text(f"""(define (problem walkers-{n}) (:domain walkers) (:objects {" ".join(names)} - place)
 (:init (at-a p0) (at-b p0) {init} (= (fuel) {n}) {visits})
 (:goal (and (at-a p{n - 1}) (at-b p{n - 1}))))""")
        out.append(mymyr.Task.from_pddl(domain, problem, atoms="dense"))
    return out


@pytest.mark.parametrize("width", [1, 2])
def test_liw_numeric_task_table(ctx, tmp_path, width):
    import mymyr.rl as rl

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    tasks = numeric_chains(tmp_path, [4, 40, 9])
    table = rl.TaskTable(tasks)
    assert len({task.numeric_words for task in tasks}) == 3 and len({task.words for task in tasks}) > 1
    ids = [2, 0, 1, 0, 2]
    starts = [walk(tasks[k], steps=i, seed=i, walks=1)[-1] for i, k in enumerate(ids)]
    graphs = [search.FactLandmarkGraph(tasks[k], random_landmarks(tasks[k], i)) for i, k in enumerate(ids)]
    cpu = [search.liw(tasks[k], start=starts[i], landmarks=graphs[i], max_width=width, max_states=200)
           for i, k in enumerate(ids)]
    assert any(r.passes[-1].width == width and r.passes[-1].expanded > 1 for r in cpu)
    for options in ({"max_searches": 1, "chunk_states": 1}, {}):
        batch = mc.liw(table, starts, ctx=ctx, task_ids=ids, landmarks=graphs, max_width=width, max_states=200,
                       **options)
        assert batch.task_ids == ids
        for i, expected in enumerate(cpu):
            assert_equal(batch, i, expected)


@pytest.mark.parametrize("name, seed, steps", [("gripper__prob05", 3, 4), ("gripper__prob05", 1, 6),
                                              ("driverlog__p03", 2, 8)])
def test_liw_reached_atoms_leave_the_emission_estimate_alone(ctx, name, seed, steps):
    """With truncated layers the reached atoms take further successors after a pass, which emits no novelty tuples. A
    limit that truncates nothing changes no search: with it, the searches that follow a LIW(2) pass overflow and run
    again as many chunks as without it."""
    task = text_task(name)
    graph = search.FactLandmarkGraph(task, [])
    initial = set(map(str, task.initial_state.atoms()))
    state = walk(task, steps=steps, seed=seed, walks=1)[-1]
    goal = task.ground_condition([a for a in state.atoms() if str(a) not in initial][-2:])
    plain, extracted = (mc.rollouts(task, range(32), ctx=ctx, landmarks=graph, goal=goal, max_width=2,
                                    max_searches=4, max_next_layer_states=limit) for limit in (None, 1 << 30))
    assert all(plain.solved) and all(plain.effective_width[i] == 2 for i in range(32))
    for i in range(32):
        assert plain.plan(i) == extracted.plan(i)
    keys = ("chunks", "redone", "splits")
    assert [extracted.counters[k] for k in keys] == [plain.counters[k] for k in keys]


def test_liw_ipc_samples(ctx, rovers_task):
    task = rovers_task
    graph = search.approximate_fact_landmarks(task)
    expected = search.liw(task, landmarks=graph, max_width=1, max_states=40)
    batch = mc.liw(task, [task.initial_state] * 2, ctx=ctx, landmarks=graph, max_states=40, chunk_states=1)
    for i in range(2):
        assert_equal(batch, i, expected)


def test_liw_wide_ipc(ctx, blocksworld_wide):
    task = blocksworld_wide
    graph = search.FactLandmarkGraph(task, list(task.initial_state.atoms())[:3])
    batch = mc.liw(task, [task.initial_state] * 2, ctx=ctx, landmarks=graph, max_states=40, chunk_states=1)
    expected = search.liw(task, landmarks=graph, max_width=1, max_states=40)
    for i in range(2):
        assert_equal(batch, i, expected)


def test_liw_refusals(ctx, tmp_path):
    task = wide_task(tmp_path)
    graph = search.FactLandmarkGraph(task, [])
    with pytest.raises(ValueError, match=r"LIW arity 3 .*use CPU search\.liw"):
        mc.liw(task, [task.initial_state], ctx=ctx, landmarks=graph, max_width=3)
    with pytest.raises(ValueError, match="one graph or one per search"):
        mc.liw(task, [task.initial_state] * 2, ctx=ctx, landmarks=[graph])
    other = text_task("gripper__prob05")
    with pytest.raises(ValueError, match="another task"):
        mc.liw(other, [other.initial_state], ctx=ctx, landmarks=graph)
    atoms = list(task.initial_state.atoms())
    graph = search.FactLandmarkGraph(task, [], [atoms])
    with pytest.raises(ValueError, match="all_private"):
        mc.liw(task, [task.initial_state], ctx=ctx, landmarks=graph, disjunctive=True,
               all_private=True, unshared_atoms=atoms)
    assert len(mc.liw(task, [], ctx=ctx, landmarks=graph)) == 0
    assert len(mc.rollouts(task, [], ctx=ctx, landmarks=graph)) == 0


def test_liw_childsnack_ipc(ctx):
    from conftest import ROOT

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    data = ROOT / "tests/data/ipc/childsnack-ipc/test"
    task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p01-medium.pddl", atoms="dense")
    graph = search.approximate_fact_landmarks(task)
    batch = mc.liw(task, [task.initial_state] * 2, ctx=ctx, landmarks=graph, max_states=10000, max_depth=1, chunk_states=128)
    expected = search.liw(task, landmarks=graph, max_width=1, max_states=10000, max_depth=1)
    assert len(expected.passes) == 2
    for i in range(2):
        assert_equal(batch, i, expected)


def failed_at_width_one(batch, i, cpu):
    """Search i ran the CPU's width-0 pass and was refused at the LIW(1) pass."""
    assert batch.status[i] == search.Status.FAILED and not batch.solved[i] and batch.plan_length[i] == -1
    passes = batch.passes(i)
    assert [(p.width, p.status) for p in passes] == [(0, cpu.passes[0].status), (1, search.Status.FAILED)]
    assert (passes[0].expanded, passes[0].generated) == (cpu.passes[0].expanded, cpu.passes[0].generated)


def test_liw_table_beyond_table_bytes_fails_only_its_search(ctx):
    task = text_task("blocks__probBLOCKS-8-0")
    atoms = list(task.initial_state.atoms())
    graphs = [search.FactLandmarkGraph(task, atoms[:1]), search.FactLandmarkGraph(task, atoms[:8])]
    budget = 8 * 2 * (task.words + 1)  # the tables of one landmark and BOT
    cpu = [search.liw(task, landmarks=graph, max_width=1, max_states=60) for graph in graphs]
    assert len(cpu[1].passes) == 2
    for group in (1, 2):
        batch = mc.liw(task, [task.initial_state] * 2, ctx=ctx, landmarks=graphs, table_bytes=budget, max_states=60,
                       max_searches=group)
        assert_equal(batch, 0, cpu[0])
        failed_at_width_one(batch, 1, cpu[1])
        expected = (f"mymyr: device LIW(1): the novelty table requires {8 * 9 * (task.words + 1)} bytes per search for "
                    f"{64 * task.words} atom slots and 9 landmark ranks, and table_bytes is {budget} (raise table_bytes=)")
        assert batch.message == expected
    # no search's table fits: the call raises before a search runs
    with pytest.raises(ValueError, match=r"^mymyr: device LIW\(1\): the novelty table requires \d+ bytes per search "
                                         r"for \d+ atom slots and 2 landmark ranks, and table_bytes is 8 \(raise table_bytes=\)$"):
        mc.liw(task, [task.initial_state] * 2, ctx=ctx, landmarks=graphs, table_bytes=8)


def test_liw_table_beyond_the_context_fails_its_search(tmp_path):
    task = wide_task(tmp_path, objects=192)
    graph = search.FactLandmarkGraph(task, [task.atom(slot) for slot in range(8191)])
    cpu = search.liw(task, landmarks=graph, max_width=1)
    small = mc.Context(0, max_bytes=32 << 20)
    batch = mc.liw(task, [task.initial_state] * 2, ctx=small, landmarks=graph)
    for i in range(2):
        failed_at_width_one(batch, i, cpu)
    assert re.search(r"^mymyr: device LIW\(1\): the CUDA context has too little device memory left for the novelty "
                     r"table of \d+ bytes: it can still allocate \d+ bytes \(max_bytes=33554432\), and \d+ bytes are in "
                     r"use: search nodes \d+, novelty tables 0, .*Raise the Context's max_bytes, or use the CPU search\.$",
                     batch.message), batch.message
    small.synchronize()


@pytest.mark.parametrize("name", ["cs-counters", "cs-delivery", "cs-expedition", "cs-farmland", "m-refuel-adl",
                                  "m-zenotravel-numeric"])
def test_liw_numeric_tasks(ctx, name):
    task = mymyr.Task.from_text(str(NUMERIC / f"{name}.txt"))
    starts = walk(task, steps=4, seed=3, walks=1)[:4]
    graphs = [search.FactLandmarkGraph(task, random_landmarks(task, i)) for i in range(len(starts))]
    for width in (1, 2):
        cpu = [search.liw(task, start=s, landmarks=graphs[i], max_width=width, max_states=300)
               for i, s in enumerate(starts)]
        for options in GROUPINGS:
            batch = mc.liw(task, starts, ctx=ctx, landmarks=graphs, max_width=width, max_states=300, **options)
            for i, expected in enumerate(cpu):
                assert_equal(batch, i, expected)
        seeds = [0, 7]
        rolled = mc.rollouts(task, seeds, ctx=ctx, landmarks=graphs[0], max_width=width, max_states=200)
        for i, seed in enumerate(seeds):
            assert_equal(rolled, i, search.liw(task, landmarks=graphs[0], max_width=width, layer_order="randomized",
                                               seed=seed, max_states=200))


@pytest.mark.parametrize("numeric", [False, True])
def test_liw_random_tasks(ctx, tmp_path, numeric):
    widths, solved = set(), set()
    for seed in range(30):
        task = random_task(tmp_path, seed, numeric=numeric)
        starts = walk(task, steps=3, seed=seed, walks=2)[:6]
        graphs = [search.FactLandmarkGraph(task, random_landmarks(task, seed + i, count=(seed + i) % 5))
                  for i in range(len(starts))]
        cpu = [search.liw(task, start=s, landmarks=graphs[i], max_width=2) for i, s in enumerate(starts)]
        batch = mc.liw(task, starts, ctx=ctx, landmarks=graphs, max_width=2, **GROUPINGS[seed % 3])
        for i, expected in enumerate(cpu):
            assert_equal(batch, i, expected)
            widths.add(expected.passes[-1].width)
            if expected.solved:
                solved.add(expected.effective_width)
    assert widths >= {1, 2} and solved >= {1, 2}


@pytest.mark.parametrize("initial", [0, 1])
def test_liw_two_from_a_start_without_atoms(ctx, tmp_path, initial):
    """A start without atoms marks no pair and does not enter the LIW(2) pass, as on the CPU; a successor that drops
    every atom is not novel at width 2, one that drops the landmark is."""
    source = """O 1
P 3
F 0 l
F 0 p
F 0 q
SI 0
FI {initial}
G 1
2 1
A 3
addl 0
L 0
E 1
0
L 0
F 1
0 1
addp 0
L 0
E 1
0
L 0
F 1
1 1
swap 0
L 1
0 1
E 1
0
L 0
F 2
0 0
1 1
"""
    path = tmp_path / "start-atoms.txt"
    path.write_text(source.replace("{initial}", "1\n1" if initial else "0"))
    task = mymyr.Task.from_text(path)
    with_l = task.apply(task.initial_state, "(addl)")
    graph = search.FactLandmarkGraph(task, [a for a in with_l.atoms() if a not in task.initial_state.atoms()])
    starts = [task.initial_state, with_l, task.initial_state]
    expected = [search.liw(task, start=s, landmarks=graph, max_width=2) for s in starts]
    assert (expected[0].passes[2].expanded == 0) == (initial == 0) and expected[1].passes[2].expanded > 0
    for chunk in (1, 8):
        batch = mc.liw(task, starts, ctx=ctx, landmarks=graph, max_width=2, chunk_states=chunk)
        for i in range(3):
            assert_equal(batch, i, expected[i])
    # a budget that the earlier passes used up ends the search before the pass, with atoms at the start or without
    for budget in ("max_expanded", "max_states", "max_expanded_local"):
        for value in range(sum(p.expanded for p in expected[0].passes) + 4):
            batch = mc.liw(task, starts, ctx=ctx, landmarks=graph, max_width=2, **{budget: value})
            for i, start in enumerate(starts):
                assert_equal(batch, i, search.liw(task, start=start, landmarks=graph, max_width=2, **{budget: value}))


@pytest.mark.parametrize("width", [1, 2])
def test_liw_used_up_budget_comes_before_a_table_that_does_not_fit(ctx, width):
    task = text_task("blocks__probBLOCKS-8-0")
    atoms = list(task.initial_state.atoms())
    graphs = [search.FactLandmarkGraph(task, []), search.FactLandmarkGraph(task, atoms[:8])]
    table_bytes = 8 * 2 * (task.words + 1) if width == 1 else liw_two_bytes(task.words, 1)
    # what the passes below `width` expand: nothing is left for the pass whose table the second search lacks room for
    budget = sum(p.expanded for p in search.liw(task, landmarks=graphs[1], max_width=width).passes[:width])
    cpu = [search.liw(task, landmarks=graph, max_width=width, max_expanded=budget) for graph in graphs]
    assert cpu[1].status == search.Status.OUT_OF_STATES and len(cpu[1].passes) == width
    for group in (1, 2):
        batch = mc.liw(task, [task.initial_state] * 2, ctx=ctx, landmarks=graphs, max_width=width, max_expanded=budget,
                       table_bytes=table_bytes, max_searches=group)
        for i, expected in enumerate(cpu):
            assert_equal(batch, i, expected)
        assert batch.message == ""


def meet_task(tmp_path, marks, length=12, objects=80, atoms="dense"):
    """Two walkers on a chain that mark a pair of positions when they meet, in states that hold `marks` further atoms.
    With dense atoms the rows have more than 64 words and the set bits fall anywhere in them."""
    rng = random.Random(0)
    filler = rng.sample([(x, y) for x in range(length, objects) for y in range(objects)], marks)
    text = f"O {objects}\nP 4\nS 2 next\nF 1 a\nF 1 b\nF 2 mark\nSI {length - 1}\n"
    text += "".join(f"0 {i} {i + 1}\n" for i in range(length - 1))
    text += f"FI {2 + marks}\n1 0\n2 0\n" + "".join(f"3 {x} {y}\n" for x, y in filler)
    text += "G 2\n1 1 0\n1 1 1\nA 3\n"
    for name, p in (("stepa", 1), ("stepb", 2)):
        text += f"{name} 2\nL 2\n{p} 1 0\n0 1 0 1\nE 1\n0\nL 0\nF 2\n{p} 0 0\n{p} 1 1\n"
    text += "meet 2\nL 2\n1 1 0\n2 1 1\nE 1\n0\nL 0\nF 1\n3 1 0 1\n"
    path = tmp_path / "meet.txt"
    path.write_text(text)
    return mymyr.Task.from_text(path, atoms=atoms)


def outcome_across_tasks(status, plan, goal_state, passes):
    """A search's result, comparable between two Task objects (whose lazy slots are numbered differently)."""
    goal = None if goal_state is None else sorted(map(str, goal_state.atoms()))
    return status, list(map(str, plan)), goal, [(p.width, p.status, p.expanded, p.generated, p.generated_in_tree,
                                                 p.skipped) for p in passes]


@pytest.mark.parametrize("interned", [0, 4040])
def test_liw_two_rows_that_widen_during_the_pass(ctx, tmp_path, interned):
    """Lazy atoms that only the LIW(2) pass reaches: its pair tables are laid out again for the wider rows, over one
    word of rows and past 64 words."""

    def make():
        task = meet_task(tmp_path, marks=0, length=10, atoms="lazy")
        if interned:  # (slots no state holds: the atoms of the search come after them)
            task.state([f"(mark o{79 - i // 80} o{i % 80})" for i in range(interned)])
        return task, search.FactLandmarkGraph(task, [])

    for width in (1, 2):
        task, graph = make()
        words = task.words
        batch = mc.liw(task, [task.initial_state] * 3, ctx=ctx, landmarks=graph, max_width=width)
        # LIW(1) stays at the initial width, so what widens at width 2 is the pass of the pair tables
        assert (task.words > words) == (width == 2) == (batch.counters["widenings"] > 0)
        cpu_task, cpu_graph = make()
        cpu = search.liw(cpu_task, landmarks=cpu_graph, max_width=width)
        assert cpu.passes[-1].width == width and cpu.passes[-1].expanded > 1
        for i in range(3):
            assert outcome_across_tasks(batch.status[i], batch.plan(i), batch.goal_state(i), batch.passes(i)) == \
                outcome_across_tasks(cpu.status, cpu.plan, cpu.goal_state, cpu.passes)


@pytest.mark.parametrize("marks", [90, 300])
def test_liw_two_wide_rows_and_ranks_gained_on_the_way(ctx, tmp_path, marks):
    """A successor that reaches a landmark new to its path marks every pair of its atoms: over wide rows."""
    task = meet_task(tmp_path, marks)
    assert task.words > 64
    initial = set(task.initial_state.atom_slots())
    later = {slot for state in walk(task, steps=12, seed=1, walks=2) for slot in state.atom_slots()} - initial
    graph = search.FactLandmarkGraph(task, [task.atom(slot) for slot in sorted(later)[::3][:4]])
    batch = mc.liw(task, [task.initial_state] * 2, ctx=ctx, landmarks=graph, max_width=2)
    cpu = search.liw(task, landmarks=graph, max_width=2)
    assert cpu.passes[-1].width == 2 and cpu.passes[-1].expanded > 1
    for i in range(2):
        assert_equal(batch, i, cpu)


def test_liw_two_solves_what_one_does_not(ctx):
    task = text_task("blocks__probBLOCKS-8-0")
    graph = search.FactLandmarkGraph(task, [])
    state = walk(task, steps=4, seed=3, walks=1)[-1]
    goal = task.ground_condition([a for a in state.atoms() if str(a) in ("(on o5 o4)", "(on o6 o7)")])
    cpu = search.liw(task, landmarks=graph, goal=goal, max_width=2)
    assert cpu.solved and cpu.effective_width == 2
    batch = mc.liw(task, [task.initial_state] * 2, ctx=ctx, landmarks=graph, goals=[goal] * 2, max_width=2)
    for i in range(2):
        assert_equal(batch, i, cpu)


@pytest.mark.parametrize("width", [1, 2])
def test_liw_task_suite(ctx, width):
    import mymyr.rl as rl

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    sets = []
    for domain, instances in (("gripper", ["gripper-4", "gripper-10"]), ("logistics", ["logistics-c1-s2-p2-a1"])):
        path = ROOT / f"tests/data/benchmarks/small/{domain}/domain.pddl"
        sets.append([mymyr.Task.from_pddl(path, ROOT / f"tests/data/table_instances/{domain}/{n}.pddl", atoms="dense")
                     for n in instances])
    suite = rl.TaskSuite([rl.TaskTable(tasks) for tasks in sets])
    ids = [2, 0, 1, 2, 0]
    tasks = [suite[i] for i in ids]
    starts = [task.initial_state for task in tasks]
    graphs = [search.approximate_fact_landmarks(task) for task in tasks]
    states = 60 if width == 1 else 2000
    for landmarks in (graphs, None):
        cpu = [search.liw(task, start=starts[i], landmarks=None if landmarks is None else landmarks[i], max_width=width,
                          max_states=states) for i, task in enumerate(tasks)]
        batch = mc.liw(suite, starts, ctx=ctx, task_ids=ids, landmarks=landmarks, max_width=width, max_states=states)
        assert batch.task_ids == ids and len(batch) == len(ids)
        for i, expected in enumerate(cpu):
            assert batch.status[i] == expected.status and batch.plan(i) == expected.plan
            assert batch.goal_state(i) == expected.goal_state
            assert [(p.width, p.expanded, p.generated) for p in batch.passes(i)] == [
                (p.width, p.expanded, p.generated) for p in expected.passes]
    # any sequence of graphs, as over a table
    objects = np.empty(len(graphs), dtype=object)
    objects[:] = graphs
    cpu = [search.liw(task, landmarks=graphs[i], max_width=width, max_states=states) for i, task in enumerate(tasks)]
    for sequence in (tuple(graphs), collections.deque(graphs), objects):
        batch = mc.liw(suite, starts, ctx=ctx, task_ids=ids, landmarks=sequence, max_width=width, max_states=states)
        for i, expected in enumerate(cpu):
            assert batch.status[i] == expected.status and batch.plan(i) == expected.plan
            assert [(p.width, p.expanded, p.generated) for p in batch.passes(i)] == [
                (p.width, p.expanded, p.generated) for p in expected.passes]
    for short in (graphs[:2], collections.deque(graphs[:2])):
        with pytest.raises(ValueError, match="one graph or one per search"):
            mc.liw(suite, starts, ctx=ctx, task_ids=ids, landmarks=short)
    with pytest.raises(ValueError, match="needs task_ids"):
        mc.liw(suite, starts, ctx=ctx, landmarks=graphs)


def test_liw_task_suite_tables_that_do_not_fit(ctx):
    import mymyr.rl as rl

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    sets = []
    for domain, instance in (("gripper", "gripper-4"), ("logistics", "logistics-c6-s5-p30-a4")):
        path = ROOT / f"tests/data/benchmarks/small/{domain}/domain.pddl"
        sets.append([mymyr.Task.from_pddl(path, ROOT / f"tests/data/table_instances/{domain}/{instance}.pddl",
                                          atoms="dense")])
    suite = rl.TaskSuite([rl.TaskTable(tasks) for tasks in sets])
    small, large = suite[0], suite[1]
    assert suite.tables[1].words > suite.tables[0].words
    starts = [small.initial_state, large.initial_state]
    graphs = [search.FactLandmarkGraph(task, list(task.initial_state.atoms())[:5]) for task in (small, large)]
    budget = 8 * 6 * (suite.tables[0].words + 1)  # the small domain's tables of five landmarks and BOT
    batch = mc.liw(suite, starts, ctx=ctx, task_ids=[0, 1], landmarks=graphs, table_bytes=budget, max_states=5000)
    assert_equal(batch.parts[0], 0, search.liw(small, landmarks=graphs[0], max_width=1, max_states=5000))
    assert batch.status[1] == search.Status.FAILED and "device LIW(1): the novelty table requires" in batch.message
    with pytest.raises(ValueError, match=r"^mymyr: device LIW\(1\): the novelty table requires"):
        mc.liw(suite, starts, ctx=ctx, task_ids=[0, 1], landmarks=graphs, table_bytes=budget // 2)


def liw_two_bytes(words, ranks):
    """The table of a LIW(2) search over narrow rows: per rank 64 * words rows of words."""
    assert words <= 64
    return 8 * ranks * 64 * words * words


@pytest.mark.parametrize("group", [1, 3])
def test_liw_two_tables_beyond_table_bytes(ctx, group):
    task = text_task("blocks__probBLOCKS-8-0")
    atoms = list(task.initial_state.atoms())
    graphs = [search.FactLandmarkGraph(task, []), search.FactLandmarkGraph(task, atoms[:8]),
              search.FactLandmarkGraph(task, [])]
    budget = liw_two_bytes(task.words, 1)
    cpu = [search.liw(task, landmarks=graph, max_width=2) for graph in graphs]
    assert all(len(r.passes) == 3 for r in cpu[::2]) and len(cpu[1].passes) >= 2
    batch = mc.liw(task, [task.initial_state] * 3, ctx=ctx, landmarks=graphs, max_width=2, table_bytes=budget,
                   max_searches=group)
    assert_equal(batch, 0, cpu[0])
    assert_equal(batch, 2, cpu[2])
    if len(cpu[1].passes) == 3:
        assert batch.status[1] == search.Status.FAILED
        assert [p.width for p in batch.passes(1)] == [0, 1, 2]
        assert batch.message == (
            f"mymyr: device LIW(2): the novelty table requires {liw_two_bytes(task.words, 9)} bytes per search for "
            f"{64 * task.words} atom slots and 9 landmark ranks, and table_bytes is {budget} "
            "(raise table_bytes=, or lower max_width)")
    else:
        assert_equal(batch, 1, cpu[1])


def test_liw_two_tables_beyond_the_context_fail_their_searches(tmp_path):
    task = wide_task(tmp_path)
    graph = search.FactLandmarkGraph(task, [task.atom(slot) for slot in range(1, 10)])
    cpu = search.liw(task, landmarks=graph, max_width=2)
    assert len(cpu.passes) == 3
    small = mc.Context(0, max_bytes=16 << 20)  # LIW(1)'s tables fit, ten pair tables of 6400 atoms do not
    batch = mc.liw(task, [task.initial_state] * 2, ctx=small, landmarks=graph, max_width=2)
    for i in range(2):
        assert batch.status[i] == search.Status.FAILED
        assert [p.width for p in batch.passes(i)] == [0, 1, 2]
    assert re.search(r"^mymyr: device LIW\(2\): the CUDA context has too little device memory left for the novelty "
                     r"table of \d+ bytes: .*Raise the Context's max_bytes, or use the CPU search\.$",
                     batch.message), batch.message
    small.synchronize()


def test_liw_empty_successor_marks_bot_empty_tuple(ctx, tmp_path):
    source = """O 1
P 2
F 0 p
F 0 q
SI 0
FI 1
0
G 1
1 1
A 2
clear 0
L 1
0 1
E 1
0
L 0
F 1
0 0
finish 0
L 1
0 0
E 1
0
L 0
F 1
1 1
"""
    path = tmp_path / "empty-transition.txt"
    path.write_text(source)
    task = mymyr.Task.from_text(path)
    graph = search.FactLandmarkGraph(task, list(task.initial_state.atoms()))
    expected = search.liw(task, landmarks=graph, max_width=1)
    assert expected.solved and len(expected.plan) == 2 and expected.effective_width == 1
    for chunk in (1, 3):
        batch = mc.liw(task, [task.initial_state] * 3, ctx=ctx, landmarks=graph, chunk_states=chunk)
        for i in range(3):
            assert_equal(batch, i, expected)


def test_liw_table_budget_changes_only_grouping(ctx):
    task = text_task("blocks__probBLOCKS-8-0")
    atoms = list(task.initial_state.atoms())[:3]
    graph = search.FactLandmarkGraph(task, atoms)
    per_search = 8 * (len(atoms) + 1) * (task.words + 1)
    starts = [task.initial_state] * 3
    batch = mc.liw(task, starts, ctx=ctx, landmarks=graph, table_bytes=per_search, max_states=60)
    assert batch.counters["groups"] == 3
    expected = search.liw(task, landmarks=graph, max_width=1, max_states=60)
    for i in range(3):
        assert_equal(batch, i, expected)


def test_liw_tables_are_needed_only_by_searches_reaching_width_one(ctx):
    task = text_task("blocks__probBLOCKS-8-0")
    graphs = [search.FactLandmarkGraph(task, list(task.initial_state.atoms())), search.FactLandmarkGraph(task, [])]
    goals = [task.ground_condition([]), task.goal_condition]
    expected = [search.liw(task, landmarks=graph, goal=goal, max_width=1, max_states=60)
                for graph, goal in zip(graphs, goals)]
    assert len(expected[0].passes) == 1 and len(expected[1].passes) == 2
    budget = 2 * 8 * (task.words + 1)
    for group in (1, 2):
        batch = mc.liw(task, [task.initial_state] * 2, ctx=ctx, landmarks=graphs, goals=goals,
                       max_searches=group, table_bytes=budget, max_states=60)
        for i, cpu in enumerate(expected):
            assert_equal(batch, i, cpu)
