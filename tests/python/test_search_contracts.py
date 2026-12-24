"""Search contracts on small PDDL tasks: callable goals and heuristic dead ends, open-list keys a bucket queue cannot
hold, and the queue kinds' common order."""

import math
import zlib

import pytest

import mymyr
from mymyr import search
from mymyr.search import Status

from conftest import text_task
from row_tasks import parts_task


def pddl(domain, problem):
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))


def labels(plan):
    return [str(a) for a in plan]


# ------------------------------------------------------------------------------------------------ callable goals

# The task goal (goal) is unreachable (never is false) while a callable goal on (b) is one action away.
UNREACHABLE_TASK_GOAL = (
    """(define (domain d) (:requirements :strips)
  (:predicates (b) (never) (goal))
  (:action go-b :parameters () :precondition (and) :effect (b))
  (:action finish :parameters () :precondition (never) :effect (goal)))""",
    "(define (problem p) (:domain d) (:init) (:goal (goal)))",
)

# (b) holds only after go-trap, from where the task goal is unreachable: every state with (b) has h = +inf.
TRAP = (
    """(define (domain d) (:requirements :strips :negative-preconditions)
  (:predicates (a) (b) (trap) (goal))
  (:action go-trap :parameters () :precondition (not (trap)) :effect (and (trap) (b)))
  (:action go-a :parameters () :precondition (not (trap)) :effect (a))
  (:action finish :parameters () :precondition (and (a) (not (trap))) :effect (goal)))""",
    "(define (problem p) (:domain d) (:init) (:goal (goal)))",
)


def holds_b(state):
    return "(b)" in str(state)


CALLABLE_GOAL_SEARCHES = [
    ("astar", lambda t, **kw: search.astar(t, **kw)),
    ("astar_lazy", lambda t, **kw: search.astar(t, lazy=True, **kw)),
    ("astar_batched", lambda t, **kw: search.astar(t, expansion_batch=4, **kw)),
    ("gbfs", lambda t, **kw: search.gbfs(t, **kw)),
    ("gbfs_lazy", lambda t, **kw: search.gbfs(t, lazy=True, **kw)),
    ("gbfs_batched", lambda t, **kw: search.gbfs(t, expansion_batch=4, **kw)),
    ("ehc", lambda t, **kw: search.ehc(t, **kw)),
    ("beam", lambda t, **kw: search.beam(t, **kw)),
    ("anytime_astar", lambda t, **kw: search.anytime_astar(t, **kw)),
    ("astar_iw", lambda t, **kw: search.astar_iw(t, **kw)),
]


@pytest.mark.parametrize("heuristic", ["blind", "max", "ff", "lmcut"])
@pytest.mark.parametrize("name,run", CALLABLE_GOAL_SEARCHES, ids=[n for n, _ in CALLABLE_GOAL_SEARCHES])
def test_infinite_heuristic_values_do_not_prune_under_a_callable_goal(name, run, heuristic):
    # the heuristic estimates the task's goal: its infinite values prove nothing about the callable goal
    task = pddl(*UNREACHABLE_TASK_GOAL)
    r = run(task, heuristic=heuristic, goal=holds_b)
    assert r.status == Status.SOLVED, (name, heuristic, r.status)
    assert labels(r.plan) == ["(go-b)"]
    trap = pddl(*TRAP)
    r = run(trap, heuristic=heuristic, goal=holds_b)
    assert r.status == Status.SOLVED, (name, heuristic, r.status)
    assert holds_b(r.goal_state)
    # the task's goal keeps the dead-end proof
    r = run(task, heuristic=heuristic)
    assert r.status in ((Status.EXHAUSTED,) if heuristic == "blind" else (Status.UNSOLVABLE,)), (name, r.status)


@pytest.mark.parametrize("heuristic", ["max", "ff", "lmcut"])
def test_callable_goal_never_reports_unsolvable(heuristic):
    task = pddl(*UNREACHABLE_TASK_GOAL)
    for run in (search.astar, search.gbfs, search.beam, search.anytime_astar):
        r = run(task, heuristic=heuristic, goal=lambda s: False)
        assert r.status == Status.EXHAUSTED


@pytest.mark.parametrize("heuristic", ["max", "ff"])
def test_anytime_optimality_under_a_callable_goal_rests_on_exhaustion(heuristic):
    task = pddl(*TRAP)
    r = search.anytime_astar(task, heuristic=heuristic, goal=holds_b)
    assert r.status == Status.SOLVED
    assert labels(r.plan) == ["(go-trap)"]  # the cheapest plan; optimal only because the last iteration exhausted
    assert r.optimal
    assert r.iterations[-1].status == Status.EXHAUSTED


# ------------------------------------------------------------------------------------------------ open lists

# refund lowers total-cost by 1: GBFS's tie-breaking key g - g0 becomes -1.
REFUND = (
    """(define (domain d) (:requirements :strips :negative-preconditions :action-costs)
  (:predicates (a) (goal)) (:functions (total-cost))
  (:action refund :parameters () :precondition (not (a)) :effect (and (a) (decrease (total-cost) 1)))
  (:action finish :parameters () :precondition (a) :effect (and (goal) (increase (total-cost) 3))))""",
    "(define (problem p) (:domain d) (:init (= (total-cost) 0)) (:goal (goal)) (:metric minimize (total-cost)))",
)


def outcome(r):
    return (r.status, labels(r.plan), r.cost, r.stats.expanded, r.stats.generated, r.stats.states, r.evaluations)


@pytest.mark.parametrize("lazy", [False, True])
def test_bucket_queue_rejects_a_negative_key(lazy):
    task = pddl(*REFUND)
    with pytest.raises(ValueError, match="queue='heap'") as e:
        search.gbfs(task, heuristic="blind", queue="bucket", lazy=lazy)
    assert "Queue::" not in str(e.value) and "BestFirstOptions" not in str(e.value)


@pytest.mark.parametrize("lazy", [False, True])
def test_auto_queue_moves_into_a_heap_at_a_negative_key(lazy):
    task = pddl(*REFUND)
    auto = search.gbfs(task, heuristic="blind", lazy=lazy)
    heap = search.gbfs(task, heuristic="blind", queue="heap", lazy=lazy)
    assert auto.status == Status.SOLVED and labels(auto.plan) == ["(refund)", "(finish)"]
    assert auto.queue == "heap"
    assert outcome(auto) == outcome(heap)


def fractional_late(state):
    """Integral values for most states, a fractional value for some: an auto bucket queue moves into a heap with many
    entries in it."""
    k = zlib.crc32(str(state).encode())
    return (k % 9) + (0.5 if k % 23 == 0 else 0.0)


@pytest.mark.parametrize(
    "run",
    [
        lambda t, **kw: search.astar(t, **kw),
        lambda t, **kw: search.astar(t, lazy=True, **kw),
        lambda t, **kw: search.gbfs(t, **kw),
        lambda t, **kw: search.gbfs(t, lazy=True, **kw),
        lambda t, **kw: search.astar(t, expansion_batch=8, **kw),
        lambda t, **kw: search.gbfs(t, expansion_batch=8, **kw),
    ],
    ids=["astar", "astar_lazy", "gbfs", "gbfs_lazy", "astar_batched", "gbfs_batched"],
)
def test_auto_queue_pops_in_the_heap_order_across_the_move(run):
    task = text_task("gripper__prob05")
    auto = run(task, heuristic=fractional_late, max_expanded=3000)
    heap = run(task, heuristic=fractional_late, queue="heap", max_expanded=3000)
    assert auto.queue == "heap"
    assert outcome(auto) == outcome(heap)
    with pytest.raises(ValueError, match="queue='heap'"):
        run(task, heuristic=fractional_late, queue="bucket", max_expanded=3000)
    # integral values stay in buckets, in the same order
    integral = lambda s: zlib.crc32(str(s).encode()) % 9  # noqa: E731
    auto = run(task, heuristic=integral, max_expanded=3000)
    heap = run(task, heuristic=integral, queue="heap", max_expanded=3000)
    bucket = run(task, heuristic=integral, queue="bucket", max_expanded=3000)
    assert auto.queue == "bucket" and bucket.queue == "bucket"
    assert outcome(auto) == outcome(heap) == outcome(bucket)


def test_auto_queue_takes_infinite_values_under_a_callable_goal():
    task = pddl(*TRAP)
    r = search.astar(task, heuristic="max", goal=holds_b)
    assert r.status == Status.SOLVED and r.queue == "heap"
    with pytest.raises(ValueError, match="queue='heap'"):
        search.astar(task, heuristic="max", goal=holds_b, queue="bucket")


# ------------------------------------------------------------------------------------------------ observer events


class EventLog(search.Observer):
    def __init__(self):
        self.expanded = 0
        self.generated = 0
        self.pruned = 0
        self.last_generate = None
        self.unpaired = 0

    def on_expand(self, id, state):
        self.expanded += 1

    def on_generate(self, parent, action, child, state, is_new):
        self.generated += 1
        self.last_generate = (parent, str(action), state)

    def on_prune(self, parent, action, state):
        self.pruned += 1
        if self.last_generate != (parent, str(action), state):
            self.unpaired += 1
        self.last_generate = None


OBSERVED_SEARCHES = [
    ("astar", lambda t, **kw: search.astar(t, heuristic="blind", **kw)),
    ("astar_lazy", lambda t, **kw: search.astar(t, heuristic="ff", lazy=True, **kw)),
    ("gbfs", lambda t, **kw: search.gbfs(t, heuristic="ff", **kw)),
    ("gbfs_lazy", lambda t, **kw: search.gbfs(t, heuristic="ff", lazy=True, **kw)),
    ("astar_batched", lambda t, **kw: search.astar(t, heuristic="blind", expansion_batch=8, **kw)),
    ("gbfs_batched", lambda t, **kw: search.gbfs(t, heuristic="ff", expansion_batch=8, **kw)),
    ("beam", lambda t, **kw: search.beam(t, **kw)),
    ("ehc", lambda t, **kw: search.ehc(t, **kw)),
    ("anytime_astar", lambda t, **kw: search.anytime_astar(t, **kw)),
    ("brfs", lambda t, **kw: search.brfs(t, **kw)),
    ("brfs_compact", lambda t, **kw: search.brfs(t, store="compact", **kw)),
    ("iw", lambda t, **kw: search.iw(t, **kw)),
    ("siw", lambda t, **kw: search.siw(t, **kw)),
    ("astar_iw", lambda t, **kw: search.astar_iw(t, **kw)),
    ("rollout_iw", lambda t, **kw: search.rollout_iw(t, max_rollouts=20, **kw)),
    ("liw", lambda t, **kw: search.liw(t, **kw)),
    ("abstracted_iw", lambda t, **kw: search.abstracted_iw(t, **kw)),
]


@pytest.mark.parametrize("name,run", OBSERVED_SEARCHES, ids=[n for n, _ in OBSERVED_SEARCHES])
def test_observer_events_match_the_statistics(name, run):
    task = text_task("gripper__prob05")
    s0 = task.initial_state
    blocked = task.successor_states(s0)[:2]
    budgets = [{"max_expanded": 500}, {"max_expanded": 500, "blocked_states": blocked}, {"max_states": 40},
               {"max_states": 40, "blocked_states": blocked}, {"max_expanded": 7, "blocked_states": blocked}]
    if name == "rollout_iw":  # budgets of its own (max_rollouts)
        budgets = [{}, {"blocked_states": blocked}]
    for kw in budgets:
        log = EventLog()
        r = run(task, observer=log, **kw)
        assert (log.expanded, log.generated) == (r.stats.expanded, r.stats.generated), (name, kw, r.status)
        assert log.unpaired == 0, (name, kw)
        if "blocked_states" in kw and name != "rollout_iw":
            assert log.pruned > 0, (name, kw)


# ------------------------------------------------------------------------------------------------ BrFS threads


def brfs_outcome(r):
    return (r.status, labels(r.plan), r.stats.expanded, r.stats.generated, r.stats.pruned, r.stats.states,
            r.num_goal_states, r.exhausted, r.solved)


BRFS_CASES = [
    ("visitall", "tests/data/pddl/visitall/domain.pddl", "tests/data/pddl/visitall/test_problem.pddl"),
    ("goals", "tests/data/pddl/goals/domain.pddl", "tests/data/pddl/goals/exists_single_witness.pddl"),
    ("gripper", None, "gripper__prob05"),
    ("blocks", None, "blocks__probBLOCKS-8-0"),
]


def brfs_task(domain, problem):
    from conftest import ROOT

    if domain is None:
        return text_task(problem)
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    return mymyr.Task.from_pddl(ROOT / domain, ROOT / problem)


@pytest.mark.parametrize("name,domain,problem", BRFS_CASES, ids=[c[0] for c in BRFS_CASES])
def test_brfs_thread_count_does_not_change_the_result(name, domain, problem):
    task = brfs_task(domain, problem)
    s0 = task.initial_state
    blocked = task.successor_states(s0)[:1]
    budgets = [{}, {"max_states": 50}, {"max_states": 2}, {"max_states": 137}, {"max_states": 1000},
               {"max_expanded": 1}, {"max_expanded": 45}, {"max_expanded": 300},
               {"max_states": 400, "max_expanded": 100}, {"stop_at_goal": False, "max_states": 3000},
               {"stop_at_goal": False, "max_expanded": 500}, {"max_states": 300, "blocked_states": blocked},
               {"max_depth": 3, "stop_at_goal": False}]
    for kw in budgets:
        want = brfs_outcome(search.brfs(task, **kw))
        for threads in (2, 4, 8):
            got = brfs_outcome(search.brfs(task, threads=threads, **kw))
            assert got == want, (name, kw, threads)


def test_brfs_without_worker_observers_keeps_the_result():
    # an observer without make_worker runs the search on one thread: the result is the same as with workers
    task = text_task("gripper__prob05")

    class Plain(search.Observer):
        def on_expand(self, id, state):
            pass

    class Workers(Plain):
        def make_worker(self, k):
            return Plain()

    for kw in [{"max_states": 137}, {"max_expanded": 45}, {}]:
        plain = search.brfs(task, threads=4, observer=Plain(), **kw)
        workers = search.brfs(task, threads=4, observer=Workers(), **kw)
        assert plain.threads_used == 1 and workers.threads_used == 4
        assert brfs_outcome(plain) == brfs_outcome(workers) == brfs_outcome(search.brfs(task, **kw)), kw


class EventList(search.Observer):
    def __init__(self, sink=None):
        self.sink = [] if sink is None else sink

    def on_expand(self, id, state):
        self.sink.append(("expand", id, str(state)))

    def on_generate(self, parent, action, child, state, is_new):
        self.sink.append(("generate", parent, str(action), str(state), is_new))

    def on_prune(self, parent, action, state):
        self.sink.append(("prune", parent, str(action), str(state)))

    def make_worker(self, k):
        return EventList(self.sink)  # list.append is atomic: the workers share one list


def test_brfs_on_one_thread_of_the_concurrent_store_sends_the_serial_events():
    # what an observer without make_worker gets from brfs(threads > 1)
    threads = 1
    task = text_task("gripper__prob05")
    blocked = task.successor_states(task.initial_state)[:1]
    for kw in [{"max_states": 137}, {"max_expanded": 45}, {"max_states": 300, "blocked_states": blocked},
               {"stop_at_goal": False, "max_states": 500}]:
        serial = EventList()
        want = search.brfs(task, observer=serial, **kw)
        log = EventList()
        r = search.brfs(task, threads=threads, store="concurrent", observer=log, **kw)
        assert brfs_outcome(r) == brfs_outcome(want), kw
        assert sorted(log.sink) == sorted(serial.sink), kw
        assert sum(e[0] == "generate" for e in log.sink) == r.stats.generated
        assert sum(e[0] == "expand" for e in log.sink) == r.stats.expanded


# ------------------------------------------------------------------------------------------------ static goals

STATICALLY_FALSE_GOALS = ["static_false", "contradiction", "or_all_static_false", "forall_static_guard_unsatisfiable",
                          "not_imply_false", "forall_equality"]

UNSOLVABLE_SEARCHES = [
    ("brfs", lambda t: search.brfs(t)),
    ("brfs_threads", lambda t: search.brfs(t, threads=2)),
    ("brfs_compact", lambda t: search.brfs(t, store="compact")),
    ("astar", lambda t: search.astar(t, heuristic="blind")),
    ("gbfs", lambda t: search.gbfs(t, heuristic="ff")),
    ("ehc", lambda t: search.ehc(t)),
    ("beam", lambda t: search.beam(t)),
    ("iw", lambda t: search.iw(t)),
    ("siw", lambda t: search.siw(t)),
]


@pytest.mark.parametrize("problem", STATICALLY_FALSE_GOALS)
def test_statically_false_goals_are_unsolvable_at_once(problem):
    from conftest import ROOT

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    goals = ROOT / "tests/data/pddl/goals"
    task = mymyr.Task.from_pddl(goals / "domain.pddl", goals / f"{problem}.pddl")
    for name, run in UNSOLVABLE_SEARCHES:
        r = run(task)
        assert r.status == Status.UNSOLVABLE, (name, r.status)
        assert r.stats.expanded == 0, name
    assert not any(task.is_goal(s) for s in [task.initial_state, *task.successor_states(task.initial_state)])


@pytest.mark.parametrize("name", ["false", "false function"])
def test_a_statically_false_goal_ends_every_best_first_search_at_once(name):
    task = parts_task(name)
    for heuristic in ("blind", "goal_count", "max", "add", "ff", "h2", "set_additive", "lmcut", "lmcount", "perfect"):
        for run in (search.astar, search.gbfs):
            r = run(task, heuristic=heuristic)
            assert (r.status, r.stats.expanded) == (Status.UNSOLVABLE, 0), (run, heuristic)


def test_brfs_without_stop_at_goal_expands_the_space_of_a_statically_false_goal():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    domain = mymyr.Domain.from_string(
        "(define (domain bits) (:requirements :strips :negative-preconditions) (:predicates (p ?x) (q))"
        " (:action set :parameters (?x) :precondition (not (p ?x)) :effect (p ?x)))")
    task = mymyr.Task(domain.instantiate_string(
        "(define (problem bits) (:domain bits) (:objects a b c) (:init) (:goal (and (p a) (q))))"))
    assert search.brfs(task).status == Status.UNSOLVABLE  # no action adds q
    for kw in ({}, {"threads": 2}, {"store": "compact"}):
        r = search.brfs(task, stop_at_goal=False, **kw)
        assert r.status == Status.EXHAUSTED and r.exhausted, kw
        assert (r.stats.states, r.stats.expanded, r.stats.generated) == (8, 8, 12), kw


# ------------------------------------------------------------------------------------------------ derived goals

DERIVED_GOAL_DOMAIN = """(define (domain dg) (:requirements :strips :typing :derived-predicates :negative-preconditions)
  (:types obj)
  (:predicates (p) (q ?x - obj) (r ?x - obj) (s ?x - obj) (dq ?x - obj))
  (:derived (dq ?x - obj) (and (q ?x) (r ?x)))
  (:action start :parameters () :precondition (not (p)) :effect (p))
  (:action make-s :parameters (?x - obj) :precondition (p) :effect (s ?x))
  (:action make-q :parameters (?x - obj) :precondition (s ?x) :effect (q ?x))
  (:action make-r :parameters (?x - obj) :precondition (and (p) (q ?x)) :effect (r ?x)))"""


def derived_goal_problem(goal):
    return f"(define (problem dg1) (:domain dg) (:objects o1 o2 - obj) (:init) (:goal {goal}))"


@pytest.mark.parametrize(
    "heuristic,evaluation",
    [(h, "grounded") for h in ["goal_count", "max", "add", "ff", "lmcut", "h2"]] + [(h, "lifted") for h in ["max", "add", "ff"]],
)
def test_derived_atoms_of_goal_alternatives_are_estimated_like_the_task_goal(heuristic, evaluation):
    task = pddl(DERIVED_GOAL_DOMAIN, derived_goal_problem("(and (q o2))"))
    as_goal = pddl(DERIVED_GOAL_DOMAIN, derived_goal_problem("(dq o1)"))
    h = search.Heuristic(as_goal, heuristic, evaluation=evaluation)
    # every reachable state of task with its twin in as_goal (the same actions from the initial state)
    pairs = {str(task.initial_state): (task.initial_state, as_goal.initial_state)}
    frontier = list(pairs.values())
    while frontier:
        nxt = []
        for s, twin in frontier:
            twins = {str(a): u for a, u in as_goal.successors(twin)}
            for a, u in task.successors(s):
                if str(u) not in pairs:
                    pairs[str(u)] = (u, twins[str(a)])
                    nxt.append(pairs[str(u)])
        frontier = nxt
    checked = 0
    for s, twin in pairs.values():
        assert str(s) == str(twin)
        alternative = search.astar(task, start=s, heuristic=heuristic, evaluation=evaluation,
                                   goal=[["(dq o1)"]]).initial_h
        if not as_goal.is_goal(twin):
            assert alternative == h(twin), (str(s), heuristic)
            checked += 1
    assert checked > 5


# ------------------------------------------------------------------------------------------------ landmark count

# a3 makes (p) true through a conditional effect: the landmark (s c c) or (s o1 o1) of the goal is false in the goal
# state, so the goal state alone does not show that a path to it reached it.
LANDMARK_GOAL_TASK = (
    """(define (domain d) (:requirements :adl :derived-predicates :action-costs) (:constants c)
  (:predicates (p) (t) (q ?x) (r ?x) (s ?x ?y) (dq ?x)) (:functions (total-cost))
  (:derived (dq ?x0) (or (r ?x0) (and (p) (not (p)))))
  (:action a0 :parameters (?x0) :precondition (and (q ?x0) (p))
    :effect (and (q ?x0) (p) (s ?x0 ?x0) (when (q ?x0) (r ?x0)) (increase (total-cost) 1)))
  (:action a1 :parameters (?x0) :precondition (and (r ?x0) (not (dq ?x0)))
    :effect (and (p) (not (p)) (q ?x0) (increase (total-cost) 2)))
  (:action a2 :parameters (?x0 ?x1) :precondition (and (not (dq ?x0)) (not (r ?x1)))
    :effect (and (s ?x0 ?x1) (increase (total-cost) 2)))
  (:action a3 :parameters (?x0) :precondition (and (s ?x0 ?x0) (not (p)))
    :effect (and (q ?x0) (not (p)) (not (s ?x0 ?x0)) (when (s ?x0 ?x0) (p)) (increase (total-cost) 0))))""",
    """(define (problem pr) (:domain d) (:objects o1) (:init (q c) (q o1) (= (total-cost) 0))
  (:goal (and (p) (p))) (:metric minimize (total-cost)))""",
)


@pytest.mark.parametrize("costs", ["unit", "real"])
def test_landmark_count_is_zero_on_a_goal_state_alone(costs):
    task = pddl(*LANDMARK_GOAL_TASK)
    h = search.Heuristic(task, "lmcount", costs=costs)
    seen = {str(task.initial_state): task.initial_state}
    frontier = [task.initial_state]
    while frontier:
        frontier = [u for s in frontier for u in task.successor_states(s) if str(u) not in seen and not seen.update({str(u): u})]
    goals = [s for s in seen.values() if task.is_goal(s)]
    assert goals
    for s in goals:
        assert h(s) == 0, str(s)


# ------------------------------------------------------------------------------------------------ grounded and lifted

# The second disjunct of dq wants (r ?x0) both true and false; the delete relaxation must not derive dq from it.
CONTRADICTORY_AXIOM_TASK = (
    """(define (domain d) (:requirements :adl :derived-predicates :action-costs) (:constants c)
  (:predicates (p) (t) (q ?x) (r ?x) (s ?x ?y) (dq ?x)) (:functions (total-cost))
  (:derived (dq ?x0) (or (not (p)) (and (r ?x0) (not (r ?x0)))))
  (:action a0 :parameters (?x0) :precondition (and (q ?x0)) :effect (and (r ?x0) (increase (total-cost) 1)))
  (:action a1 :parameters (?x0) :precondition (and )
    :effect (and (q ?x0) (when (not (r ?x0)) (q ?x0)) (forall (?y) (when (not (r ?x0)) (not (s ?y ?x0))))
                 (increase (total-cost) 1)))
  (:action a2 :parameters (?x0) :precondition (and (r ?x0)) :effect (and (not (r ?x0)) (p) (s ?x0 ?x0) (increase (total-cost) 3)))
  (:action a3 :parameters (?x0 ?x1) :precondition (and (r ?x0)) :effect (and (p) (s ?x0 ?x1) (not (p)) (increase (total-cost) 3)))
  (:action a4 :parameters (?x0) :precondition (and (s ?x0 ?x0))
    :effect (and (q ?x0) (s ?x0 ?x0) (not (s ?x0 ?x0)) (when (q ?x0) (q ?x0)) (increase (total-cost) 2))))""",
    """(define (problem pr) (:domain d) (:objects o1) (:init (s o1 c) (= (total-cost) 0))
  (:goal (and (q o1) (not (p)) (dq o1))) (:metric minimize (total-cost)))""",
)

# cheat applies only to a binding with ?x != ?y (?x = ?y wants (q ?x) both true and false); the effect condition of
# mark contradicts its precondition, which does not make the action inapplicable.
CONTRADICTORY_BINDING_TASK = (
    """(define (domain d) (:requirements :adl :action-costs)
  (:predicates (p) (q ?x) (r ?x) (done ?x)) (:functions (total-cost))
  (:action set-q :parameters (?x) :precondition (and) :effect (and (q ?x) (increase (total-cost) 4)))
  (:action unset-q :parameters (?x) :precondition (and) :effect (and (not (q ?x)) (increase (total-cost) 1)))
  (:action cheat :parameters (?x ?y) :precondition (and (q ?x) (not (q ?y))) :effect (and (r ?y) (increase (total-cost) 1)))
  (:action mark :parameters (?x) :precondition (and (r ?x) (p))
    :effect (and (done ?x) (when (not (p)) (q ?x)) (increase (total-cost) 1)))
  (:action set-p :parameters () :precondition (and) :effect (and (p) (increase (total-cost) 2))))""",
    """(define (problem pr) (:domain d) (:objects o1 o2) (:init (q o1) (= (total-cost) 0))
  (:goal (and (done o1) (done o2))) (:metric minimize (total-cost)))""",
)


@pytest.mark.parametrize("name,task_text", [("axiom", CONTRADICTORY_AXIOM_TASK), ("binding", CONTRADICTORY_BINDING_TASK)])
def test_grounded_and_lifted_relaxations_agree_on_contradictory_conditions(name, task_text):
    task = pddl(*task_text)
    seen = {str(task.initial_state): task.initial_state}
    frontier = [task.initial_state]
    while frontier:
        frontier = [u for s in frontier for u in task.successor_states(s) if str(u) not in seen and not seen.update({str(u): u})]
    assert len(seen) > 5
    for kind in ["max", "add", "ff"]:
        grounded = search.Heuristic(task, kind, evaluation="grounded")
        lifted = search.Heuristic(task, kind, evaluation="lifted")
        for s in seen.values():
            a, b = grounded(s), lifted(s)
            if kind == "ff":
                assert (a == math.inf) == (b == math.inf), (kind, str(s))
            else:
                assert a == b, (kind, str(s), a, b)


# ------------------------------------------------------------------------------------------------ budgets of passes

@pytest.fixture(scope="module")
def logistics():
    return text_task("logistics00__probLOGISTICS-6-1")


def iw_passes(r):
    if hasattr(r, "subproblems"):
        return [p.stats for s in r.subproblems for p in s.passes]
    return [p.stats for p in r.passes]


PASS_SEARCHES = [
    ("iw", lambda t, **kw: [search.iw(t, **kw)], iw_passes),
    ("siw", lambda t, **kw: [search.siw(t, **kw)], iw_passes),
    ("liw", lambda t, **kw: [search.liw(t, **kw)], iw_passes),
    ("find_rollouts_parallel", lambda t, **kw: list(search.find_rollouts_parallel(t, [1, 2], **kw).rollouts), iw_passes),
    ("anytime_astar", lambda t, **kw: [search.anytime_astar(t, heuristic="blind", weights=(3, 2, 1), **kw)],
     lambda r: [i.stats for i in r.iterations]),
]


@pytest.mark.parametrize("name,run,passes", PASS_SEARCHES, ids=[p[0] for p in PASS_SEARCHES])
def test_budgets_bound_every_pass_together(logistics, name, run, passes):
    for limit in [5, 17, 50]:
        for r in run(logistics, max_expanded=limit):
            assert r.stats.expanded <= limit and sum(p.expanded for p in passes(r)) == r.stats.expanded
            assert r.status == Status.OUT_OF_STATES
        for r in run(logistics, max_states=limit):
            assert r.stats.states <= limit
            assert r.status == Status.OUT_OF_STATES


@pytest.mark.parametrize("name,run,passes", PASS_SEARCHES, ids=[p[0] for p in PASS_SEARCHES])
def test_max_expanded_local_bounds_each_pass(logistics, name, run, passes):
    unbounded = run(logistics, max_expanded_local=10**9)
    for limit in [3, 12, 40]:
        for r, free in zip(run(logistics, max_expanded_local=limit), unbounded):
            per_pass = [p.expanded for p in passes(r)]
            assert per_pass and max(per_pass) <= limit
            # a pass that reached the limit ends the search; the passes before it ran as without a limit
            assert per_pass[:-1] == [p.expanded for p in passes(free)][: len(per_pass) - 1]
            if per_pass[-1] == limit and r.status != Status.SOLVED:
                assert r.status == Status.OUT_OF_STATES
        both = run(logistics, max_expanded_local=limit, max_expanded=limit + 5)
        for r in both:
            assert r.stats.expanded <= limit + 5 and max(p.expanded for p in passes(r)) <= limit


def test_single_pass_searches_take_no_max_expanded_local(logistics):
    for f in (search.astar, search.gbfs, search.brfs, search.iw_pass, search.astar_iw, search.ehc):
        args = (logistics, 1) if f is search.iw_pass else (logistics,)
        with pytest.raises(TypeError):
            f(*args, max_expanded_local=5)


# ------------------------------------------------------------------------------------------------ argument errors

@pytest.mark.parametrize(
    "call",
    [
        lambda t: search.iw(t, max_width=6),
        lambda t: search.iw(t, max_width=100),
        lambda t: search.siw(t, max_width=6),
        lambda t: search.liw(t, max_width=6),
        lambda t: search.find_rollouts_parallel(t, [1], max_width=6),
        lambda t: search.iw_pass(t, 7),
        lambda t: search.astar_iw(t, width=6),
        lambda t: search.abstracted_iw(t, width=4),
    ],
)
def test_novelty_widths_beyond_the_tables_raise(call):
    with pytest.raises(ValueError, match="width"):
        call(text_task("gripper__prob05"))


@pytest.mark.parametrize(
    "call",
    [
        lambda t: search.brfs(t, layer_order="in_order", beam_width=0),
        lambda t: search.brfs(t, beam_width=4),
        lambda t: search.iw(t, layer_order="in_order", randomize_ties=True),
        lambda t: search.iw(t, threads=2),
        lambda t: search.anytime_astar(t, weights=[]),
        lambda t: search.anytime_astar(t, weights=[1.5], queue="bucket"),
        lambda t: search.astar(t, weight=1.5, queue="bucket"),
    ],
)
def test_python_errors_name_no_cpp_types(call):
    with pytest.raises(ValueError) as e:
        call(text_task("gripper__prob05"))
    assert "::" not in str(e.value), str(e.value)


# ------------------------------------------------------------------------------------------------ parameter bounds

def wide_action_task(n, collapse=False):
    params = " ".join(f"?v{i}" for i in range(n))
    domain = ("(define (domain wide) (:requirements :strips) (:predicates (g) (o ?x)) "
              f"(:action x :parameters ({params}) :precondition (o ?v0) :effect (g)))")
    problem = "(define (problem wide1) (:domain wide) (:objects a) (:init (o a)) (:goal (g)))"
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem, collapse_unused_parameters=collapse))


def test_actions_with_more_parameters_than_binding_supports_are_refused():
    with pytest.raises(ValueError, match="1100 parameters; at most 1024"):
        wide_action_task(1100)
    r = search.brfs(wide_action_task(1024))
    assert r.status == Status.SOLVED and len(r.plan) == 1
    # collapsed, the action binds ?v0 alone
    wide = wide_action_task(1100, collapse=True)
    assert wide.formalism.schemas[0].arity == 1
    r = search.brfs(wide)
    assert r.status == Status.SOLVED and len(str(r.plan[0]).split()) == 1101


def test_task_text_refuses_parameter_counts_beyond_the_maximum(tmp_path):
    text = text_task("gripper__prob05").to_text()
    lines = text.split("\n")
    at = next(i for i, line in enumerate(lines) if line.startswith("move "))
    for count in ["1025", "65535"]:
        bad = list(lines)
        bad[at] = "move " + count
        path = tmp_path / "bad.txt"
        path.write_text("\n".join(bad))
        with pytest.raises(Exception, match="parameters exceed the maximum"):
            mymyr.Task.from_text(str(path))
