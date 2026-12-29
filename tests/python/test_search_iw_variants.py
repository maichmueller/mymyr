"""mymyr.search: the IW family variants, landmarks and relaxed reachability from Python.

Checks determinism of the randomized searches across runs and thread counts, the control surface (budgets,
cancellation, observers with on_transition and make_worker, callback errors, numeric tasks), the landmark and
reachability API against the searches and BrFS, and 8 Python threads running the variants at once on shared tasks.
"""

import json
import threading

import pytest

import mymyr
from mymyr import search
from mymyr.search import ActionOrdering, Status, TransitionOutcome

from conftest import (ROOT, ThreadMeeting, gil_stays_off, random_landmarks, random_task, reference_liw_pass, text_task,
                      walk)

NUMERIC = ROOT / "tests/data/numeric_tasks"


def rollout_stats(s):
    return {k: getattr(s, k) for k in ("rollouts", "generated", "expanded", "feature_depth_improvements", "case1",
                                       "case2", "case3", "case4", "solved_propagations", "dead_ends",
                                       "depth_bound_prunings", "incumbent_bound_prunings", "max_rollout_depth",
                                       "tree_nodes")}


# ------------------------------------------------------------------------------------------------ helpers

@pytest.fixture(scope="module")
def gripper():
    return text_task("gripper__prob05")


def replay(task, plan, start=None):
    s = task.initial_state if start is None else start
    for a in plan:
        s = task.apply(s, a)
    return s


def rollout_key(r):
    """Everything a rollout reports, comparable across runs."""
    return (str(r.status), [(p.width, p.expanded, p.generated, p.generated_in_tree) for p in r.passes],
            [str(a) for a in r.plan], r.num_created_states, [str(a) for a in r.reached_fluent_atoms],
            [str(a) for a in r.reached_derived_atoms],
            [(tuple(map(str, s.atoms)), s.direct_dead_end, tuple(sorted(map(str, s.state.atoms())))) for s in r.landing_states],
            {str(a): i for a, i in r.landing_state_by_atom.items()},
            {str(a): [str(b) for b in row] for a, row in r.co_occurrence.items()})


def portfolio_key(r):
    return (str(r.status), [str(a) for a in r.plan], r.cost, r.certified_optimal, r.winning_worker,
            r.iw_completed_depth, r.stats.expanded, [rollout_stats(s) for s in r.rollout_statistics],
            r.rollout_statuses, r.rollout_rounds)


def iw_key(r):
    return (str(r.status), [(p.width, p.expanded, p.generated, p.generated_in_tree) for p in r.passes],
            [str(a) for a in r.plan], r.cost)


# ------------------------------------------------------------------------------------------------ results and plans

@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "gripper__prob05", "miconic-simpleadl__s10-2",
                                  "openstacks-opt08-adl__p03", "philosophers__p03-phil4", "pathways__p02"])
def test_plans_replay(name):
    """Every solved variant's plan replays to a goal state from the start, the reported goal state."""
    task = text_task(name)
    runs = [search.liw(task, max_width=1, landmarks="lifted", max_seconds=20),
            search.abstracted_iw(task, width=1), search.projective_iw(task, typed_projection=True),
            search.rollout_iw(task, ordering="direct_goal_achiever_first", max_seconds=20),
            search.atomic_goal_portfolio(task, threads=1, max_seconds=20)]
    runs += list(search.find_rollouts_parallel(task, [1, 2, 3], max_width=1, threads=2))
    for r in runs:
        if not r.solved:
            continue
        end = replay(task, r.plan)
        assert task.is_goal(end), (name, r)
        if hasattr(r, "goal_state"):
            assert r.goal_state == end


@pytest.mark.parametrize("name", ["iw", "iw_pass", "siw", "liw", "abstracted_iw", "projective_iw", "brfs"])
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("explicit_queue", [False, True])
def test_beam_requires_ordered_layers(gripper, name, threads, explicit_queue):
    options = {"beam_width": 4, "threads": threads}
    if name == "iw_pass":
        options["width"] = 1
    if explicit_queue:
        options["layer_order"] = "queue"
    with pytest.raises(ValueError, match="beam_width.*ordered layer"):
        getattr(search, name)(gripper, **options)


@pytest.mark.parametrize("name", ["iw", "iw_pass", "siw", "liw", "abstracted_iw", "projective_iw", "brfs"])
@pytest.mark.parametrize("threads", [1, 4])
def test_beam_accepts_ordered_layers(gripper, name, threads):
    options = {"beam_width": 4, "layer_order": "in_order", "threads": threads, "max_expanded": 20}
    if name == "iw_pass":
        options["width"] = 1
    result = getattr(search, name)(gripper, **options)
    assert result.status != Status.FAILED, result.message


def test_liw_landmark_sources_agree(blocks):
    lifted = search.lifted_fact_landmarks(blocks)
    approx = search.approximate_fact_landmarks(blocks)
    assert iw_key(search.liw(blocks, max_width=1, landmarks="lifted")) == iw_key(
        search.liw(blocks, max_width=1, landmarks=lifted))
    assert iw_key(search.liw(blocks, max_width=1, landmarks="approximate")) == iw_key(
        search.liw(blocks, max_width=1, landmarks=approx))
    # no landmarks: every state's coordinate is BOT (a valid, weaker LIW)
    r = search.liw(blocks, max_width=1)
    assert [p.width for p in r.passes] == [0, 1]
    # abstracted LIW with a graph differs from abstracted IW without one
    assert search.abstracted_iw(blocks, landmarks=lifted).passes[0].expanded != search.abstracted_iw(
        blocks).passes[0].expanded


def test_projective_iw_is_abstracted_iw(blocks):
    for typed in (False, True):
        for keep in (False, True):
            assert iw_key(search.projective_iw(blocks, typed_projection=typed, keep_goal_nonunary_atoms=keep)) == \
                iw_key(search.abstracted_iw(blocks, width=1, base_abstracted=not typed, preserve_goal_atoms=keep))


def test_layer_orders(blocks):
    q = search.abstracted_iw(blocks, width=2)
    o = search.abstracted_iw(blocks, width=2, layer_order="in_order")
    assert q.passes[0].expanded == o.passes[0].expanded  # the same tree, layer by layer
    r1 = search.abstracted_iw(blocks, width=2, layer_order="randomized", seed=5)
    r2 = search.abstracted_iw(blocks, width=2, layer_order="randomized", seed=5)
    assert iw_key(r1) == iw_key(r2)
    t = search.liw(blocks, max_width=2, layer_order="in_order", max_next_layer_states=4)
    assert all(p.expanded <= q.passes[0].expanded for p in t.passes)


def test_rollout_iw_orderings(blocks):
    goal = [["(on h c)"]]
    for name, kind in (("in_order", ActionOrdering.IN_ORDER), ("randomized", ActionOrdering.RANDOMIZED),
                       ("direct_goal_achiever_first", ActionOrdering.DIRECT_GOAL_ACHIEVER_FIRST),
                       ("goal_regression_relevance", ActionOrdering.GOAL_REGRESSION_RELEVANCE),
                       ("mixed_regression_random", ActionOrdering.MIXED_REGRESSION_RANDOM)):
        a = search.rollout_iw(blocks, ordering=kind, seed=3, goal=goal)
        b = search.rollout_iw(blocks, ordering=name, seed=3, goal=goal)
        assert rollout_stats(a.rollout) == rollout_stats(b.rollout) and a.plan == b.plan, name
        assert not a.solved or "(on h c)" in {str(x) for x in a.goal_state.atoms()}
        assert str(kind) == name
    for other in ("dgaf", "regression", "mixed"):
        with pytest.raises(ValueError, match="ordering must be"):
            search.rollout_iw(blocks, ordering=other)
    # seeds matter for the randomized orderings only
    s = [rollout_stats(search.rollout_iw(blocks, ordering="randomized", seed=k).rollout) for k in range(4)]
    assert len({json.dumps(x, sort_keys=True) for x in s}) > 1
    assert rollout_stats(search.rollout_iw(blocks, seed=1).rollout) == rollout_stats(
        search.rollout_iw(blocks, seed=2).rollout)
    # incumbent bound and max_rollouts
    r = search.rollout_iw(blocks, incumbent_bound=3)
    assert r.rollout.incumbent_bound_prunings > 0
    capped = search.rollout_iw(blocks, max_rollouts=5)
    assert capped.status == Status.OUT_OF_STATES and capped.rollout.rollouts == 5 and not capped.solved


# ------------------------------------------------------------------------------------------------ determinism

@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "logistics00__probLOGISTICS-6-1", "rovers__p02",
                                  "openstacks-opt08-adl__p03"])
def test_rollouts_identical_across_threads_and_runs(name):
    task = text_task(name)
    seeds = list(range(1, 17))
    kw = dict(max_width=1, report_landing_states=True, report_co_occurrence=True, max_expanded=20_000)
    ref = [rollout_key(r) for r in search.find_rollouts_parallel(task, seeds, threads=1, **kw)]
    for threads in (3, 8, 16):
        b = search.find_rollouts_parallel(task, seeds, threads=threads, **kw)
        assert b.threads_used == min(threads, len(seeds))
        assert [rollout_key(r) for r in b] == ref, threads
    fresh = text_task(name)  # a fresh task: lazy slots assigned concurrently, canonical ids unchanged
    assert [rollout_key(r) for r in search.find_rollouts_parallel(fresh, seeds, threads=8, **kw)] == ref
    # a subset of seeds gives the same rollouts
    sub = search.find_rollouts_parallel(task, seeds[3:7], threads=2, **kw)
    assert [rollout_key(r) for r in sub] == ref[3:7]
    # intersect and merge are functions of the batch
    b = search.find_rollouts_parallel(task, seeds, threads=8, **kw)
    rows = search.intersect_co_occurrence(b)
    assert {str(k): sorted(map(str, v)) for k, v in rows.items()} == \
        {str(k): sorted(map(str, v)) for k, v in search.intersect_co_occurrence(list(b)).items()}
    first = b[0].co_occurrence
    for atom, row in rows.items():
        assert set(row) <= set(first[atom])
    merged = search.merge_landing_states(b)
    assert len(merged.by_rollout) == len(b) and len(set(merged.states)) == len(merged.states)
    for r, idx in zip(b, merged.by_rollout):
        assert {merged.states[i] for i in idx} == {s.state for s in r.landing_states}


def test_portfolio_serial_reproducible(blocks):
    goal = [["(on h c)"]]
    a = search.atomic_goal_portfolio(blocks, goal=goal, threads=1, seed=7)
    b = search.atomic_goal_portfolio(blocks, goal=goal, threads=1, seed=7)
    assert portfolio_key(a) == portfolio_key(b)
    assert a.solved and a.certified_optimal and a.winning_worker == 0 and a.threads_used == 1
    # threaded: timing decides the winner, but every plan is valid and as short as the certified one
    c = search.atomic_goal_portfolio(blocks, goal=goal, threads=4)
    assert c.solved and len(c.plan) == len(a.plan)
    assert "(on h c)" in {str(x) for x in replay(blocks, c.plan).atoms()}
    # the full goal, no plan within width 1: the certifier exhausts its space
    d = search.atomic_goal_portfolio(blocks, threads=1, num_rollout_workers=2,
                                     rollout_orderings=[ActionOrdering.IN_ORDER, ("randomized", 3)])
    assert d.status == Status.EXHAUSTED and d.plan_length is None and d.winning_worker is None
    assert len(d.rollout_statistics) == 2 and d.certifier_status == Status.EXHAUSTED


# ------------------------------------------------------------------------------------------------ control surface

def test_budgets_and_cancel(blocks):
    token = search.CancelToken()
    token.request()
    for fn in (lambda **k: search.liw(blocks, max_width=2, **k), lambda **k: search.abstracted_iw(blocks, width=2, **k),
               lambda **k: search.rollout_iw(blocks, **k)):
        assert fn(cancel=token).status == Status.CANCELLED
        assert fn(max_seconds=0.0).status == Status.OUT_OF_TIME
    assert search.liw(blocks, max_width=2, max_states=10).status == Status.OUT_OF_STATES
    assert search.rollout_iw(blocks, max_states=10).status == Status.OUT_OF_STATES
    b = search.find_rollouts_parallel(blocks, [1, 2], max_width=2, cancel=token, threads=2)
    assert all(r.status == Status.CANCELLED for r in b)
    p = search.atomic_goal_portfolio(blocks, threads=1, max_expanded=10)
    assert p.status != Status.SOLVED and p.stats.expanded <= 12


def test_cancel_from_another_thread(blocks):
    token = search.CancelToken()
    started = threading.Event()

    class Obs:
        def on_start(self, state):
            started.set()

    t = threading.Thread(target=lambda: (started.wait(10), token.request()))
    t.start()
    r = search.liw(blocks, max_width=3, cancel=token, observer=Obs(), progress_interval=100)
    t.join()
    assert token.requested and r.status in (Status.CANCELLED, Status.SOLVED, Status.EXHAUSTED)


def test_observer_transition_events(blocks):
    class Obs:
        def __init__(self):
            self.expand = 0
            self.outcomes = {}
            self.passes = 0

        def on_expand(self, i, state):
            self.expand += 1

        def on_transition(self, parent, action, child, state, outcome):
            assert isinstance(outcome, TransitionOutcome)
            assert isinstance(state, mymyr.State) and isinstance(parent, int)
            if outcome == TransitionOutcome.OPENED:  # a new node: its id
                assert isinstance(child, int)
            self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1

        def on_pass(self, arity, stats):
            self.passes += 1

    o = Obs()
    r = search.abstracted_iw(blocks, width=1, observer=o)
    assert o.expand == r.stats.expanded and o.passes == 1
    assert sum(o.outcomes.values()) == r.stats.generated
    assert o.outcomes[TransitionOutcome.OPENED] == r.passes[0].generated_in_tree
    o = Obs()
    r = search.rollout_iw(blocks, ordering="direct_goal_achiever_first", goal=[["(on h c)"]], observer=o)
    assert r.solved and o.outcomes.get(TransitionOutcome.GOAL) == 1
    assert sum(o.outcomes.values()) == r.rollout.generated


def test_transition_outcomes_are_the_same_in_every_search(gripper):
    """Every search that sends on_transition reports a blocked successor as BLOCKED and a self loop as SELF_LOOP,
    before any other reason, and never uses either outcome for anything else."""
    blocked = search.iw(gripper, max_width=1, tree="nodes", max_states=3).passes[-1].tree.states()[1:3]
    assert len(blocked) == 2

    class Obs:
        def __init__(self):
            self.states, self.outcomes = {}, []

        def on_expand(self, i, state):
            self.states[i] = state

        def on_transition(self, parent, action, child, state, outcome):
            self.outcomes.append(outcome)
            if any(state == b for b in blocked):
                assert outcome == TransitionOutcome.BLOCKED
            elif state == self.states[parent]:
                assert outcome == TransitionOutcome.SELF_LOOP
            else:
                assert outcome not in (TransitionOutcome.BLOCKED, TransitionOutcome.SELF_LOOP)

    runs = {
        "iw": lambda o: search.iw(gripper, max_width=2, observer=o, blocked_states=blocked),
        "iw1": lambda o: search.iw(gripper, max_width=1, optimize_iw1=False, observer=o, blocked_states=blocked),
        "iw_beam": lambda o: search.iw(gripper, max_width=1, layer_order="in_order", beam_width=2,
                                       beam_novelty="survivors_only", observer=o, blocked_states=blocked),
        "iw_pass": lambda o: search.iw_pass(gripper, 1, observer=o, blocked_states=blocked),
        "siw": lambda o: search.siw(gripper, max_width=2, observer=o, blocked_states=blocked),
        "liw": lambda o: search.liw(gripper, max_width=1, landmarks="approximate", observer=o, blocked_states=blocked),
        "abstracted_iw": lambda o: search.abstracted_iw(gripper, width=1, observer=o, blocked_states=blocked),
        "astar_iw": lambda o: search.astar_iw(gripper, heuristic="blind", observer=o, blocked_states=blocked),
        "rollout_iw": lambda o: search.rollout_iw(gripper, seed=3, observer=o, blocked_states=blocked,
                                                  max_states=300),
    }
    for name, run in runs.items():
        o = Obs()
        r = run(o)
        assert r.status != Status.FAILED, name
        assert TransitionOutcome.BLOCKED in o.outcomes, name
        assert TransitionOutcome.SELF_LOOP in o.outcomes, name


def test_make_worker_protocol(blocks):
    """An observer with make_worker(k) runs the batch on several threads, each worker's hot events on its own object;
    without it the batch runs on the calling thread alone."""
    class Worker:
        def __init__(self, meeting):
            self.expand = 0
            self.threads = set()
            self.meeting = meeting

        def on_expand(self, i, state):
            self.expand += 1
            self.threads.add(threading.get_ident())
            if self.meeting:
                self.meeting.arrive()

    class Root:
        def __init__(self, meeting=None):
            self.workers = {}
            self.expand = 0
            self.passes = 0
            self.ended = 0
            self.meeting = meeting

        def make_worker(self, k):
            self.workers[k] = Worker(self.meeting)
            return self.workers[k]

        def on_expand(self, i, state):
            self.expand += 1

        def on_pass(self, arity, stats):
            self.passes += 1

        def on_end(self, status, stats):
            self.ended += 1

    # each of the 4 threads waits in its first expansion until all of them are in one: the rollouts run on 4 threads
    # however the OS schedules them (a thread that waits holds one rollout, and every rollout expands a state)
    seeds = list(range(8))
    meeting = ThreadMeeting(4)
    root = Root(meeting)
    b = search.find_rollouts_parallel(blocks, seeds, max_width=1, threads=4, observer=root)
    assert b.threads_used == 4 and sorted(root.workers) == seeds and root.expand == 0 and root.ended == 1
    for k, r in enumerate(b):
        assert root.workers[k].expand == sum(p.expanded for p in r.passes) > 0
        assert len(root.workers[k].threads) == 1  # a rollout runs on one thread
    assert root.passes == sum(len(r.passes) for r in b)
    assert set().union(*(w.threads for w in root.workers.values())) == meeting.threads and len(meeting.threads) == 4

    class Plain:
        def __init__(self):
            self.expand = 0

        def on_expand(self, i, state):
            self.expand += 1

    p = Plain()
    b2 = search.find_rollouts_parallel(blocks, seeds, max_width=1, threads=4, observer=p)
    assert b2.threads_used == 1  # no make_worker: the calling thread alone
    assert p.expand == sum(pp.expanded for r in b2 for pp in r.passes)
    assert [rollout_key(r) for r in b2] == [rollout_key(r) for r in b]

    # a goal callable with make_worker(k); a plain one runs serially
    target = "(on h c)"

    class Goal:
        def __call__(self, s):
            return s.holds(target)

        def make_worker(self, k):
            return lambda s: s.holds(target)

    g = search.find_rollouts_parallel(blocks, seeds, max_width=1, threads=4, goal=Goal())
    assert g.threads_used == 4 and any(r.solved for r in g)
    serial = search.find_rollouts_parallel(blocks, seeds, max_width=1, threads=4, goal=lambda s: s.holds(target))
    assert serial.threads_used == 1
    assert [rollout_key(r) for r in g] == [rollout_key(r) for r in serial]
    # the portfolio's workers: 0 is the certifier
    root = Root()
    r = search.atomic_goal_portfolio(blocks, goal=Goal(), threads=1, num_rollout_workers=3, observer=root)
    assert sorted(root.workers) == [0, 1, 2, 3] and r.solved


def test_callback_errors_propagate(blocks):
    class Boom:
        def on_expand(self, i, state):
            raise KeyError("boom")

    for fn in (lambda **k: search.liw(blocks, **k), lambda **k: search.abstracted_iw(blocks, **k),
               lambda **k: search.rollout_iw(blocks, **k),
               lambda **k: search.find_rollouts_parallel(blocks, [1, 2], max_width=1, **k),
               lambda **k: search.atomic_goal_portfolio(blocks, threads=1, **k)):
        with pytest.raises(KeyError, match="boom"):
            fn(observer=Boom())
        with pytest.raises(ZeroDivisionError):
            fn(goal=lambda s: 1 / 0)

    class BadWorker:
        def make_worker(self, k):
            raise RuntimeError("no worker")

    with pytest.raises(RuntimeError, match="no worker"):
        search.find_rollouts_parallel(blocks, [1, 2], max_width=1, threads=2, observer=BadWorker())


def test_numeric_tasks_refused():
    path = NUMERIC / "cs-counters.txt"
    if not path.is_file():
        pytest.skip("numeric tasks not found")
    task = mymyr.Task.from_text(str(path))
    for fn in (lambda: search.abstracted_iw(task), lambda: search.projective_iw(task), lambda: search.rollout_iw(task),
               lambda: search.find_rollouts_parallel(task, [1]), lambda: search.atomic_goal_portfolio(task)):
        with pytest.raises(ValueError, match="numeric"):
            fn()
    assert search.iw(task, max_width=1).status in (Status.SOLVED, Status.EXHAUSTED)  # IW supports them


@pytest.mark.parametrize("numeric", [False, True])
def test_liw_equals_its_definition(tmp_path, numeric):
    """search.liw on random tasks (numeric ones: states differ by their values too, novelty counts atoms only)."""
    widths, solved = set(), set()
    for seed in range(40):
        task = random_task(tmp_path, seed, numeric=numeric)
        landmarks = random_landmarks(task, seed, count=seed % 4)
        start = walk(task, steps=seed % 3, seed=seed, walks=1)[-1]
        graph = search.FactLandmarkGraph(task, landmarks)
        for options in ({}, {"layer_order": "in_order"}):
            r = search.liw(task, start=start, landmarks=graph, max_width=2, **options)
            for p in r.passes[1:]:
                found, expanded, generated, length = reference_liw_pass(task, p.width, landmarks, start)
                assert (p.status == Status.SOLVED, p.expanded, p.generated) == (found, expanded, generated), seed
                widths.add(p.width)
                if found:
                    assert len(r.plan) == length
                    state = start
                    for action in r.plan:
                        state = task.apply(state, action)
                    assert task.is_goal(state) and state == r.goal_state
                    solved.add(p.width)
    assert widths == {1, 2} and solved == {1, 2}


def test_liw_numeric_layer_orders(tmp_path):
    """The beam's layer step reads the numeric values as the plain search does."""
    for seed in range(12):
        task = random_task(tmp_path, seed, numeric=True)
        graph = search.FactLandmarkGraph(task, random_landmarks(task, seed))
        plain = search.liw(task, landmarks=graph, max_width=2)
        for threads in (1, 4):
            beam = search.liw(task, landmarks=graph, max_width=2, layer_order="in_order", beam_width=1000,
                              threads=threads)
            assert [(p.expanded, p.generated) for p in beam.passes] == [(p.expanded, p.generated) for p in plain.passes]


def test_argument_errors(blocks, gripper):
    g = search.approximate_fact_landmarks(gripper)
    with pytest.raises(ValueError):
        search.liw(blocks, landmarks=g)  # another task's graph
    with pytest.raises(ValueError):
        search.liw(blocks, landmarks="exact")
    with pytest.raises(TypeError):
        search.liw(blocks, landmarks=5)
    with pytest.raises(ValueError):
        search.abstracted_iw(blocks, layer_order="sideways")
    with pytest.raises(ValueError):
        search.rollout_iw(blocks, ordering="best")
    with pytest.raises(ValueError):
        search.abstracted_iw(blocks, start=gripper.initial_state)
    with pytest.raises(ValueError):
        search.iw(blocks, transition_ordering=search.LandmarkTransitionOrdering(g))
    with pytest.raises(ValueError):
        search.atomic_goal_portfolio(blocks, rollout_orderings=[("direct_goal_achiever_first", 1, 2)])
    # the C++'s own option checks: a FAILED result with a message
    g2 = search.FactLandmarkGraph(blocks, [], [["(on c a)", "(on b a)"]])
    r = search.liw(blocks, landmarks=g2, disjunctive=True, all_private=True, unshared_atoms=["(on a b)"])
    assert r.status == Status.FAILED and "all_private" in r.message
    with pytest.raises(ValueError, match="max_next_layer_states"):
        search.abstracted_iw(blocks, max_next_layer_states=3)
    b = search.find_rollouts_parallel(blocks, [1], max_width=1)
    b2 = search.find_rollouts_parallel(gripper, [1], max_width=1)
    with pytest.raises(ValueError):
        search.intersect_co_occurrence([b[0], b2[0]])
    with pytest.raises(IndexError):
        b[1]
    with pytest.raises(ValueError, match="width"):
        search.abstracted_iw(blocks, width=4)


# ------------------------------------------------------------------------------------------------ landmarks, reachability

def test_landmark_graphs(blocks, gripper):
    for task in (blocks, gripper):
        a = search.approximate_fact_landmarks(task, max_disjunctive_landmark_size=4)
        lifted = search.lifted_fact_landmarks(task)
        assert a.has_achiever_index and not lifted.has_achiever_index and lifted.lifted and not a.lifted
        s0 = task.initial_state
        for g in (a, lifted):
            assert len(g) == len(g.landmarks) and g.num_unachieved(s0) + g.num_achieved(s0) == len(g)
            assert set(g.achieved(s0)) == {x for x in g.landmarks if s0.holds(x)}
            for before, after in g.orderings:
                assert before in g.predecessors(after) and after in g.successors(before)
                assert g.is_landmark(before) and g.is_landmark(after)
        search.verify_pi_plus_fact_landmarks(lifted)
        for x in a.landmarks:
            ach = a.achievers(x)
            assert set(map(str, a.first_achievers(x))) <= set(map(str, ach))
            u = a.unique_achiever(x)
            assert (u is None) == (len(ach) != 1)
            for act in ach:
                assert x in a.achieved_by(act) and a.is_landmark_achiever(act)
        with pytest.raises(ValueError):
            lifted.achievers(lifted.landmarks[0])
        for lm in lifted.lifted:
            assert str(lm).startswith(lm.predicate + "(") and (lm.fact is not None) == lm.is_fact
            assert all(isinstance(m, mymyr.GroundAtom) for m in lm.members)
    # max_disjunctive_landmark_depth: None expands every layer, 0 none, d the first d; max_seconds=None: no time bound
    def disjunctive(**kw):
        return {tuple(map(str, s)) for s in search.approximate_fact_landmarks(gripper, max_disjunctive_landmark_size=4,
                                                                             **kw).disjunctive}
    unbounded = disjunctive(max_disjunctive_landmark_depth=None, max_seconds=None)
    assert unbounded == disjunctive() and unbounded and disjunctive(max_disjunctive_landmark_depth=0) == set()
    assert set() < disjunctive(max_disjunctive_landmark_depth=1) < unbounded
    with pytest.raises(ValueError, match="max_seconds"):
        search.approximate_fact_landmarks(blocks, max_seconds=-1)
    # a graph from given atoms, normalized
    g = search.FactLandmarkGraph(blocks, ["(on a g)", "(on a g)", "(clear f)"], [["(on a g)", "(on b a)"],
                                                                                   ["(on c a)", "(on b a)"]],
                                 [("(clear f)", "(on a g)")])
    assert [str(x) for x in g.landmarks] == ["(on a g)", "(clear f)"]
    assert len(g.disjunctive) == 1 and g.orderings[0][0] == blocks.atom("(clear f)")
    assert "FactLandmarkGraph(landmarks=2" in repr(g)


def test_relaxed_reachability(blocks, gripper):
    for task in (blocks, gripper, text_task("openstacks-opt08-adl__p03")):
        rr = search.RelaxedReachability(task)
        assert rr.goal_reachable and rr.table.goal_reachable
        # every atom of every reachable state is relaxed reachable
        seen = set()
        for s in task.successor_states(task.initial_state) + [task.initial_state]:
            for t in task.successor_states(s):
                seen.update(t.atoms())
        assert all(rr.is_reachable(a) for a in seen)
        preds = {a.predicate for a in seen}
        n = sum(len(rr.table.atoms(p)) for p in preds)
        assert n <= rr.table.num_fluent_atoms + rr.table.num_derived_atoms
        assert rr.stats.fluent_atoms == rr.table.num_fluent_atoms
        # the lifted landmarks block the relaxed goal once forbidden (pi+), unless initially true
        g = search.lifted_fact_landmarks(task, reachability=rr)
        s0 = task.initial_state
        for x in g.landmarks:
            if not s0.holds(x):
                assert not rr.goal_reachable_without([x]), x
                assert not rr.restricted([x]).goal_reachable
        q = rr.table.witness_query([])
        some = next(iter(seen))
        assert q.avoids(some) == search.WitnessVerdict.REACHABLE_WITHOUT and q.memoized >= 1
        assert not search.RelaxedReachability(task, record_witnesses=False).table.has_witnesses
    rr = search.RelaxedReachability(blocks)
    on = rr.table.project(2, [("on", [0, 1])])
    assert len(on) == 2 and set(on[0]) <= {o for o in "abcdefgh"}
    assert rr.table.project(1, [("on", [0, "a"])], disequalities=[(0, "b")])[0].count("b") == 0


def test_transition_ordering(blocks):
    g = search.approximate_fact_landmarks(blocks)
    order = search.LandmarkTransitionOrdering(g)
    assert order.prefer_new_landmarks and order.graph.landmarks == g.landmarks
    r = search.iw(blocks, max_width=1, transition_ordering=order)
    plain = search.iw(blocks, max_width=1)
    assert r.status == plain.status and [p.width for p in r.passes] == [p.width for p in plain.passes]
    if r.solved:
        assert blocks.is_goal(replay(blocks, r.plan))
    s0 = blocks.initial_state
    a = blocks.applicable_actions(s0)[0]
    sc = order.score(s0, a, blocks.apply(s0, a))
    assert sc.num_new_landmarks >= 0 and not order.prefer(sc, sc)
    with pytest.raises(ValueError):
        search.LandmarkTransitionOrdering(search.lifted_fact_landmarks(blocks))  # no achiever index
    s = search.siw(blocks, max_width=1, transition_ordering=order)
    assert s.status in (Status.SOLVED, Status.EXHAUSTED)


# ------------------------------------------------------------------------------------------------ free threading

def test_eight_threads_share_tasks():
    """Gate 2: 8 Python threads run the variants at once on shared tasks; every result equals the single-threaded one.
    The interpreter is free-threaded (the GIL stays disabled)."""
    assert gil_stays_off()
    tasks = [text_task("gripper__prob05"), text_task("logistics00__probLOGISTICS-6-1"), text_task("driverlog__p03"),
             text_task("openstacks-opt08-adl__p03")]
    graphs = [search.lifted_fact_landmarks(t) for t in tasks]

    def run(i, task, graph, local):
        t = task.local() if local else task
        if i == 0:
            return iw_key(search.liw(t, max_width=3, landmarks=graph, max_states=300_000))  # 0.06-0.3 s each
        if i == 1:
            return iw_key(search.abstracted_iw(t, width=3, max_states=300_000))
        if i == 2:
            return iw_key(search.projective_iw(t, layer_order="randomized", seed=11))
        if i == 3:
            r = search.rollout_iw(t, ordering="mixed_regression_random", seed=5, max_states=20_000)
            return (str(r.status), rollout_stats(r.rollout), [str(a) for a in r.plan])
        if i == 4:
            b = search.find_rollouts_parallel(t, list(range(32)), max_width=2, threads=2,
                                              report_landing_states=True, report_co_occurrence=True)
            return [rollout_key(r) for r in b]
        return portfolio_key(search.atomic_goal_portfolio(t, threads=1, num_rollout_workers=2,
                                                          max_expanded=20_000))

    jobs = [(i, k) for i in range(6) for k in range(len(tasks))]
    ref = {(i, k): run(i, tasks[k], graphs[k], False) for i, k in jobs}
    errors, results = [], {}
    barrier = threading.Barrier(8)

    def work(w):
        try:
            barrier.wait()
            for rep in range(2):
                for n, (i, k) in enumerate(jobs):
                    if (n + w + rep) % 2 == 0:
                        results[(w, rep, i, k)] = run(i, tasks[k], graphs[k], (w + rep) % 2 == 1)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work, args=(w,)) for w in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert len(results) == 8 * len(jobs)
    for (w, rep, i, k), v in results.items():
        assert v == ref[(i, k)], (w, rep, i, k)
    assert gil_stays_off()


def test_reprs_and_types(blocks):
    r = search.rollout_iw(blocks)
    assert "RolloutIwResult(" in repr(r) and isinstance(r.rollout, search.RolloutIwStatistics)
    assert isinstance(r.stats, search.Statistics)
    b = search.find_rollouts_parallel(blocks, [1, 2], max_width=1, report_landing_states=True)
    assert "ParallelRolloutsResult(" in repr(b) and isinstance(b[0], search.RolloutResult)
    assert isinstance(b.rollouts[1].stats, search.Statistics) and b[-1].seed == 2
    assert isinstance(b[0].landing_states[0], search.LandingState) and "LandingState(" in repr(b[0].landing_states[0])
    p = search.atomic_goal_portfolio(blocks, threads=1, goal=[["(on h c)"]])
    assert "PortfolioResult(" in repr(p) and isinstance(p.certifier, search.IwResult)
    rr = search.RelaxedReachability(blocks)
    assert "RelaxedReachability(" in repr(rr) and isinstance(rr.stats, search.ReachabilityStatistics)
    assert isinstance(search.merge_landing_states(b), search.MergedLandingStates)
    assert isinstance(search.lifted_fact_landmarks(blocks).lifted[0], search.LiftedLandmark)
