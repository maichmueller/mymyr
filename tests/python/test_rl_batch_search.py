"""rl.BatchSearch: with the values of states, a search of the batch has the status, plan, cost and counts of
search.beam, search.gbfs or search.astar with the same options and evaluator; action and policy scores against a plain
Python loop over State.apply; and results that depend neither on the capacities of a step nor on the other searches."""

import heapq
import math
import random

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl, search
from conftest import ROOT

PDDL = ROOT / "tests/data/pddl"
# one instance per domain (and features and goals: the ones that add something)
TASKS = [
    ("beacons", "p02"),
    ("blocks", "smedium"),
    ("blocks", "probBLOCKS-8-0"),
    ("blocks_flags", "p01"),
    ("counters", "p01"),
    ("counters", "p02"),
    ("delivery", "test_problem"),
    ("features", "p02_expanded"),
    ("features", "p04"),
    ("forall", "p02"),
    ("goals", "conjunctive"),
    ("goals", "contradiction"),
    ("goals", "exists_forall"),
    ("goals", "forall_nested"),
    ("goals", "or_conjunctions"),
    ("gripper", "p02"),
    ("linking", "p03"),
    ("logistics00", "probLOGISTICS-6-1"),
    ("philosophers", "p03-phil4-one-blocked"),
    ("relay", "p01"),
    ("rollout", "p02"),
    ("triage", "p01"),
    ("visitall", "test_problem"),
    ("wide_predicates", "p01"),
]
WIDTHS = (1, 3, 64)
VARIANTS = [("beam", {}), ("gbfs", {}), ("astar", {}), ("astar", {"reopen": False}), ("astar", {"weight": 2.5}),
            ("astar", {"weight": 2.5, "reopen": False})]

_tasks: dict = {}


def load(domain, problem):
    if (domain, problem) not in _tasks:
        _tasks[domain, problem] = mymyr.Task.from_pddl(PDDL / domain / "domain.pddl", PDDL / domain / f"{problem}.pddl")
    return _tasks[domain, problem]


def mix(rows):
    """A hash of each state row: many ties, nothing to do with the distance to a goal."""
    words = np.asarray(rows, np.uint64)
    factors = np.arange(1, words.shape[1] + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    mixed = (words * factors).sum(axis=1, dtype=np.uint64)
    mixed = (mixed ^ (mixed >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9)
    return (mixed >> np.uint64(40)).astype(np.int64)


def values_of(task, kind):
    """rows -> float32 values, the same for the host searches and the batch."""
    if kind.startswith("hash"):
        modulus = int(kind[4:])

        def hashed(rows):
            h = mix(rows)
            out = (h % modulus).astype(np.float32)
            out[h % 13 == 7] = np.inf
            return out

        return hashed
    heuristic = rl.RowHeuristic(task, kind)
    return lambda rows: np.asarray(heuristic(np.ascontiguousarray(rows), np.zeros(len(rows), np.int32)).value)


class Rows:
    """A host evaluator of rows."""

    def __init__(self, values):
        self.values = values

    def evaluate_batch(self, batch):
        return self.values(np.asarray(batch.rows))


def host(task, algorithm, width, values, **options):
    evaluator = Rows(values)
    if algorithm == "beam":
        return search.beam(task, beam_width=width, heuristic=evaluator, **options)
    if algorithm == "gbfs":
        return search.gbfs(task, heuristic=evaluator, lazy=False, expansion_batch=width, **options)
    return search.astar(task, heuristic=evaluator, lazy=False, expansion_batch=width, **options)


def of_states(values):
    """The function of a batch search with scores='state'; rows past the count get a value that must not be read."""

    def fn(batch):
        out = np.full(len(batch.states), np.nan, np.float32)
        n = int(batch.count[0])
        out[:n] = values(batch.states[:n])
        return out

    return fn


def names(plan):
    return [str(a) for a in plan]


def same_as_host(result, plans, i, want, what):
    status = getattr(rl.BatchSearchResult, want.status.name)
    got = (int(result.status[i]), int(result.expanded[i]), int(result.generated[i]), int(result.states[i]),
           float(result.cost[i]), names(plans[i]))
    wanted = (status, want.stats.expanded, want.stats.generated, want.stats.states,
              want.cost if want.solved else 0.0, names(want.plan) if want.solved else [])
    assert got == wanted, what


def check(task, algorithm, width, values, what=(), searches=1, **options):
    batch = rl.BatchSearch(task, algorithm, searches=searches, width=width, **options)
    result = batch.run(of_states(values))
    plans = result.plans()
    result.check()
    want = host(task, algorithm, width, values, **options)
    for i in range(searches):
        same_as_host(result, plans, i, want, (algorithm, width, options, *what))
    return result


# ------------------------------------------------------------------------------------------------ the two risks


@pytest.mark.parametrize("domain, problem", [("blocks", "probBLOCKS-8-0"), ("logistics00", "probLOGISTICS-6-1"),
                                             ("gripper", "p02"), ("counters", "p02")])
def test_astar_reopens_as_the_host_does_with_rounds_of_several_states(domain, problem):
    task = load(domain, problem)
    reopened = 0
    for kind in ("hash5", "hash40"):
        for width in (2, 3, 7, 64):
            for weight in (1.0, 2.5):
                for reopen in (True, False):
                    result = check(task, "astar", width, values_of(task, kind), what=(kind,), max_states=1500,
                                   weight=weight, reopen=reopen)
                    assert reopen or not result.reopened[0]
                    reopened += int(result.reopened[0])
    assert reopened > 0, "the inadmissible values must force reopening"


@pytest.mark.parametrize("algorithm", ["beam", "gbfs", "astar"])
@pytest.mark.parametrize("domain, problem", [("rollout", "p02"), ("linking", "p03"), ("gripper", "p02")])
def test_every_state_budget_ends_a_search_where_the_host_ends(domain, problem, algorithm):
    task = load(domain, problem)
    values = values_of(task, "goal_count")
    for width in (3, 64):
        full = check(task, algorithm, width, values, max_states=4000)
        assert full.status[0] == rl.BatchSearchResult.SOLVED
        statuses = set()
        for max_states in range(1, int(full.states[0]) + 2):
            statuses.add(int(check(task, algorithm, width, values, max_states=max_states).status[0]))
        assert statuses == {rl.BatchSearchResult.SOLVED, rl.BatchSearchResult.OUT_OF_STATES}


@pytest.mark.parametrize("algorithm, options", [("beam", {}), ("gbfs", {}), ("astar", {}), ("astar", {"weight": 2.5})])
@pytest.mark.parametrize("kind", ["goal_count", "hash5"])
def test_every_expansion_budget_ends_a_search_where_the_host_ends(algorithm, options, kind):
    task = load("rollout", "p02")
    values = values_of(task, kind)
    for width in (1, 3, 64):
        full = check(task, algorithm, width, values, max_states=4000, **options)
        for max_expanded in range(int(full.expanded[0]) + 2):
            check(task, algorithm, width, values, max_states=4000, max_expanded=max_expanded, **options)


@pytest.mark.parametrize("domain, problem, kind", [("blocks", "probBLOCKS-8-0", "hash40"),
                                                   ("logistics00", "probLOGISTICS-6-1", "hash5"),
                                                   ("counters", "p02", "hash5")])
def test_every_expansion_budget_of_an_astar_that_reopens(domain, problem, kind):
    # an entry of the host's open list that a cheaper path replaced still counts against max_expanded until it is passed
    task = load(domain, problem)
    values = values_of(task, kind)
    reopened = 0
    for width, weight in ((1, 1.0), (3, 1.0), (7, 2.5)):
        for reopen in (True, False):
            options = dict(max_states=500, weight=weight, reopen=reopen)
            full = check(task, "astar", width, values, **options)
            reopened += int(full.reopened[0])
            for max_expanded in range(int(full.expanded[0]) + 2):
                check(task, "astar", width, values, max_expanded=max_expanded, **options)
    assert reopened > 0


@pytest.mark.parametrize("algorithm", ["beam", "gbfs"])
def test_every_depth_limit_is_the_hosts(algorithm):
    task = load("rollout", "p02")
    values = values_of(task, "goal_count")
    for width in (1, 3, 64):
        for max_depth in range(10):
            check(task, algorithm, width, values, max_states=4000, max_depth=max_depth)
            check(task, algorithm, width, values, max_states=4000, max_depth=max_depth, max_expanded=12)


# ------------------------------------------------------------------------------------------------ against the host


@pytest.mark.parametrize("domain, problem", TASKS)
def test_every_domain_as_the_host_searches_it(domain, problem):
    task = load(domain, problem)
    for kind in ("goal_count", "ff", "hash5"):
        values = values_of(task, kind)
        for algorithm, options in VARIANTS:
            for width in WIDTHS:
                check(task, algorithm, width, values, what=(kind,), max_states=600, **options)


def task_from_strings(domain, problem):
    return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))


TRAVEL = """(define (domain travel) (:requirements :strips :action-costs)
  (:predicates (at ?l) (road ?a ?b) (charged ?l))
  (:functions (total-cost) (length ?a ?b) (toll))
  (:action drive :parameters (?a ?b) :precondition (and (at ?a) (road ?a ?b))
    :effect (and (not (at ?a)) (at ?b) (increase (total-cost) (length ?a ?b))))
  (:action ride :parameters (?a ?b) :precondition (and (at ?a) (road ?a ?b))
    :effect (and (not (at ?a)) (at ?b) (increase (total-cost) 4)))
  (:action walk :parameters (?a ?b) :precondition (and (at ?a) (road ?a ?b))
    :effect (and (not (at ?a)) (at ?b) (increase (total-cost) 6)))
  (:action charge :parameters (?a) :precondition (at ?a)
    :effect (and (charged ?a) (increase (total-cost) {charge}))))"""


def travel(side=4, charge="1", seed=5):
    """A grid of places with three actions between neighbours at different costs, and charging at places."""
    rng = random.Random(seed)
    places = [f"p{x}{y}" for x in range(side) for y in range(side)]
    roads = [(f"p{x}{y}", f"p{x + dx}{y + dy}") for x in range(side) for y in range(side)
             for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)) if 0 <= x + dx < side and 0 <= y + dy < side]
    facts = " ".join(f"(road {a} {b}) (= (length {a} {b}) {rng.randint(1, 9)})" for a, b in roads)
    problem = f"""(define (problem grid) (:domain travel) (:objects {' '.join(places)})
      (:init (at p00) (= (total-cost) 5) (= (toll) 2) {facts})
      (:goal (and (at p{side - 1}{side - 1}) (charged p0{side - 1}) (charged p{side - 1}0)))
      (:metric minimize (total-cost)))"""
    return task_from_strings(TRAVEL.format(charge=charge), problem)


def test_action_costs_as_the_host_searches_count_and_report_them():
    task = travel()
    reported = set()
    for kind in ("goal_count", "hash5", "hash40"):
        values = values_of(task, kind)
        for algorithm, options in VARIANTS:
            for width in WIDTHS:
                result = check(task, algorithm, width, values, what=(kind,), max_states=4000, **options)
                reported.add(float(result.cost[0]))
        for max_states in range(1, 140, 3):
            for algorithm in ("beam", "gbfs", "astar"):
                check(task, algorithm, 3, values, what=(kind,), max_states=max_states, costs="real")
    assert len(reported - {0.0}) > 1
    assert max(reported) > 20


@pytest.mark.parametrize("algorithm", ["beam", "gbfs", "astar"])
def test_unit_costs_count_actions(algorithm):
    # the host searches have no such option, so the Python loop of the action scores is the other side
    task = travel(side=3)
    values = values_of(task, "goal_count")

    def of_successor(state, action):
        return float(values(np.array([state.apply(action).words], np.uint64))[0])

    for width in WIDTHS:
        result = rl.BatchSearch(task, algorithm, searches=1, width=width, max_states=2000, costs="unit").run(
            of_states(values))
        status, plan, expanded, generated, states, reopened = reference(task, algorithm, width, of_successor,
                                                                        max_states=2000)
        got = (int(result.status[0]), int(result.expanded[0]), int(result.generated[0]), int(result.states[0]),
               int(result.reopened[0]), names(result.plans()[0]))
        assert got == (getattr(result, status), expanded, generated, states, reopened, plan), (algorithm, width)
        assert result.cost[0] == len(plan)


def test_cost_refusals():
    text = TRAVEL.format(charge="(toll)").replace(":action-costs", ":action-costs :numeric-fluents").replace(
        "(increase (total-cost) 6)", "(increase (total-cost) (toll)) (increase (toll) 1)")
    problem = """(define (problem two) (:domain travel) (:objects a b)
      (:init (at a) (road a b) (= (length a b) 1) (= (total-cost) 0) (= (toll) 2))
      (:goal (at b)) (:metric minimize (total-cost)))"""
    task = task_from_strings(text, problem)
    with pytest.raises(ValueError, match=r'mymyr: BatchSearch: .*depend on the state.*costs="unit"'):
        rl.BatchSearch(task, "astar", searches=2, max_states=8)
    check(task, "astar", 1, values_of(task, "goal_count"), max_states=64, costs="unit")
    for effect, why in (("(increase (total-cost) -1)", "negative action cost in schema 'drive'"),
                        ("(decrease (total-cost) 1)", "action 'drive' decreases total-cost")):
        task = task_from_strings(text.replace("(increase (total-cost) (length ?a ?b))", effect)
                                 .replace("(increase (total-cost) (toll)) (increase (toll) 1)",
                                          "(increase (total-cost) 1)"), problem)
        with pytest.raises(ValueError, match=rf'mymyr: BatchSearch: {why}.*; or use costs="unit"'):
            rl.BatchSearch(task, "beam", searches=1, max_states=8)


# ------------------------------------------------------------------------------------------------ against a Python loop


def row_of(state):
    return tuple(state.words)


def ordered_successors(state):
    """(action, successor) in the order of rl.expand: by schema, then by the objects bound."""
    actions = sorted(state.applicable_actions(), key=lambda a: (a.schema, tuple(a.binding)))
    return [(a, state.apply(a)) for a in actions]


def reference(task, algorithm, width, score, *, policy=False, max_states=10**6, max_expanded=10**9, max_depth=10**9,
              weight=1.0, reopen=True):
    """The searches of action and policy scores, one state at a time: (status, plan, expanded, generated, states,
    reopened). score(state, action) is the value of the action: a heuristic value, or a log-probability."""
    start = task.initial_state
    nodes = {row_of(start): {"state": start, "g": 0.0, "h": 0.0, "seq": 0, "parent": None, "depth": 0,
                             "status": "open", "candidate": True, "goal": start.is_goal()}}
    counts = {"expanded": 0, "generated": 0, "reopened": 0}
    heap = [(0.0, 0, 0.0, 0, row_of(start))]
    found = []  # goal states, first first

    def end(status, goal=None):
        plan = []
        while goal is not None and nodes[goal]["parent"] is not None:
            goal, action = nodes[goal]["parent"]
            plan.append(str(action))
        return status, plan[::-1], counts["expanded"], counts["generated"], len(nodes), counts["reopened"]

    if nodes[row_of(start)]["goal"]:
        return end("SOLVED", row_of(start))

    def push(key):
        n = nodes[key]
        f = n["g"] + weight * n["h"]
        bits = 0 if n["goal"] else int(np.float32(n["h"]).view(np.uint32)) + 1
        heapq.heappush(heap, (f, bits, n["seq"], n["g"], key))

    def expand(parent, g_parent, depth):
        """None, or the status that ends the search inside this expansion."""
        counts["expanded"] += 1
        if len(nodes) >= max_states:
            return end("OUT_OF_STATES")
        state = nodes[parent]["state"]
        goal_here = None
        for action, successor in ordered_successors(state):
            counts["generated"] += 1
            seq = counts["generated"]
            value = float(np.float32(score(state, action)))
            g = g_parent + (max(0.0, -value) if policy else 1.0)
            key = row_of(successor)
            link = {"g": g, "seq": seq, "parent": (parent, action), "depth": depth + 1}
            node = nodes.get(key)
            if node is None:
                goal = successor.is_goal()
                dead = not policy and math.isinf(value)
                status = "new" if policy and math.isinf(g) else "dead" if dead else "open"
                nodes[key] = {"state": successor, "h": 0.0 if policy else value, "goal": goal, "status": status,
                              "candidate": status == "open", **link}
                if len(nodes) >= max_states:
                    return end("OUT_OF_STATES")
                if goal and goal_here is None:
                    goal_here = key
                if algorithm == "astar" and status == "open":
                    push(key)
                continue
            if algorithm == "beam":
                # a state that no layer has kept competes again, with its earlier parent unless g got smaller
                if node["status"] not in ("open", "new") or node["status"] == "dead":
                    continue
                if not policy and node["candidate"]:
                    continue
                if g < node["g"]:
                    node.update(link, status="open")
                elif node["candidate"] or math.isinf(node["g"]):
                    continue
                else:
                    node["seq"] = seq
                node["candidate"] = True
            elif algorithm == "gbfs":
                if policy and node["status"] in ("open", "new") and g < node["g"]:
                    node.update(link, status="open")
            elif g < node["g"] and (node["status"] == "open" or (node["status"] == "closed" and reopen)):
                counts["reopened"] += node["status"] == "closed"
                node.update(link, status="open")
                push(key)
        if goal_here is not None:
            if algorithm == "beam":
                return end("SOLVED", goal_here)
            found.append(goal_here)
        return None

    while True:
        selected, cut = [], False
        if algorithm == "astar":
            while len(selected) < width and heap:
                if counts["expanded"] + len(selected) >= max_expanded:
                    cut = True
                    break
                entry = heapq.heappop(heap)
                key = entry[4]
                node = nodes[key]
                if node["status"] != "open" or node["seq"] != entry[2]:
                    continue
                if node["goal"]:
                    if not selected:
                        return end("SOLVED", key)
                    heapq.heappush(heap, entry)
                    break
                node["status"] = "closed"
                selected.append(key)
        else:
            if algorithm == "beam":
                layer = [k for k, n in nodes.items() if n["candidate"]]
            else:
                layer = [k for k, n in nodes.items() if n["status"] == "open"]
            layer.sort(key=lambda k: (nodes[k]["h"], nodes[k]["g"], nodes[k]["seq"]))
            if algorithm == "beam":
                for k in layer:
                    nodes[k]["candidate"] = False
                layer = layer[:width]
            for k in layer:
                if len(selected) >= (len(layer) if algorithm == "beam" else width):
                    break
                if counts["expanded"] + len(selected) >= max_expanded:
                    cut = True
                    break
                nodes[k]["status"] = "closed"
                if nodes[k]["depth"] < max_depth:
                    selected.append(k)
        if not selected:
            return end("OUT_OF_STATES" if cut else "EXHAUSTED")
        round_ = [(k, nodes[k]["g"], nodes[k]["depth"]) for k in selected]
        for k, g, depth in round_:
            done = expand(k, g, depth)
            if done is not None:
                return done
        if cut:
            return end("OUT_OF_STATES")
        if algorithm == "gbfs" and found:
            return end("SOLVED", found[0])


def action_score(words, schema, binding, policy):
    """A value of an action from its state and label: ties, and now and then a dead end."""
    key = hash((tuple(int(w) for w in words), int(schema), tuple(int(o) for o in binding))) & 0x7FFFFFFF
    if policy:
        return -math.inf if key % 17 == 3 else -0.5 * (key % 4)
    return math.inf if key % 17 == 3 else float(key % 7)


def of_actions(policy):
    def fn(batch):
        out = np.full(len(batch.actions.schema), np.nan, np.float32)
        offsets = batch.actions.offsets
        for p in range(int(batch.count[0])):
            for r in range(offsets[p], offsets[p + 1]):
                binding = [o for o in batch.actions.binding[r] if o >= 0]
                out[r] = action_score(batch.states[p], batch.actions.schema[r], binding, policy)
        return out

    return fn


def compare_with_reference(task, algorithm, scores, width, **options):
    policy = scores == "policy"
    batch = rl.BatchSearch(task, algorithm, searches=1, width=width, scores=scores, **options)
    result = batch.run(of_actions(policy))
    result.check()
    score = lambda state, action: action_score(state.words, action.schema, action.binding, policy)  # noqa: E731
    status, plan, expanded, generated, states, reopened = reference(task, algorithm, width, score, policy=policy,
                                                                    **options)
    got = (int(result.status[0]), names(result.plans()[0]), int(result.expanded[0]), int(result.generated[0]),
           int(result.states[0]), int(result.reopened[0]), int(result.evaluations[0]))
    cost = float(len(plan)) if status == "SOLVED" else 0.0
    wanted = (getattr(rl.BatchSearchResult, status), plan, expanded, generated, states, reopened, expanded)
    # a parent that the search never reached, in a round that ended early, was not valued
    assert got[:-1] == wanted[:-1], (algorithm, scores, width, options)
    assert got[-1] <= expanded
    assert result.cost[0] == cost
    return status


@pytest.mark.parametrize("algorithm, scores", [("beam", "action"), ("gbfs", "action"), ("astar", "action"),
                                               ("beam", "policy"), ("gbfs", "policy")])
@pytest.mark.parametrize("domain, problem", [("blocks", "smedium"), ("gripper", "p02"), ("rollout", "p02"),
                                             ("linking", "p03"), ("visitall", "test_problem"),
                                             ("blocks", "probBLOCKS-8-0")])
def test_action_and_policy_scores_against_a_python_loop(domain, problem, algorithm, scores):
    task = load(domain, problem)
    seen = set()
    for width in (1, 3, 64):
        seen.add(compare_with_reference(task, algorithm, scores, width, max_states=250))
        for max_states in (1, 2, 5, 17, 40):
            compare_with_reference(task, algorithm, scores, width, max_states=max_states)
        for max_expanded in (0, 1, 4, 11):
            seen.add(compare_with_reference(task, algorithm, scores, width, max_states=250,
                                            max_expanded=max_expanded))
        if algorithm == "astar":
            compare_with_reference(task, algorithm, scores, width, max_states=250, weight=2.5)
            compare_with_reference(task, algorithm, scores, width, max_states=250, reopen=False)
        else:
            compare_with_reference(task, algorithm, scores, width, max_states=250, max_depth=4)
    assert "OUT_OF_STATES" in seen


def test_scores_of_targets_maps_the_targets_of_an_observation_to_the_rows():
    task = load("blocks", "probBLOCKS-8-0")
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))

    def by_rows(batch):
        return of_actions(False)(batch)

    def by_targets(batch):
        rows = np.asarray(encoding.action_rows(batch.obs, batch.actions))
        values = np.full(len(rows), np.nan, np.float32)
        offsets = batch.actions.offsets
        live = offsets[int(batch.count[0])]
        for t, r in enumerate(rows):
            if 0 <= r < live:
                p = batch.actions.parent[r]
                binding = [o for o in batch.actions.binding[r] if o >= 0]
                values[t] = action_score(batch.states[p], batch.actions.schema[r], binding, False)
        out = batch.scores_of_targets(values[:, None])
        assert out.dtype == np.float32 and out.shape == batch.actions.schema.shape
        # every action of a live parent has a target here
        assert np.array_equal(out[:live], by_rows(batch)[:live])
        return out

    results = []
    for fn, observation in ((by_rows, None), (by_targets, encoder)):
        batch = rl.BatchSearch(task, "gbfs", searches=2, width=4, max_states=300, scores="action",
                               observation=observation)
        results.append(batch.run(fn))
    for name in ("status", "cost", "expanded", "generated", "states", "goal_node"):
        assert np.array_equal(getattr(results[0], name), getattr(results[1], name)), name
    assert names(results[0].plans()[1]) == names(results[1].plans()[1])


# ------------------------------------------------------------------------------------------------ invariance


def blocks_table():
    return rl.TaskTable([load("blocks", "smedium"), load("blocks", "probBLOCKS-8-0")])


def fields(result):
    plans = result.plans()
    return [(int(result.status[i]), float(result.cost[i]), int(result.expanded[i]), int(result.generated[i]),
             int(result.reopened[i]), int(result.states[i]), int(result.goal_node[i]), names(plans[i]))
            for i in range(len(result))]


@pytest.mark.parametrize("algorithm, scores", [("beam", "state"), ("gbfs", "state"), ("astar", "state"),
                                               ("beam", "action"), ("astar", "action"), ("gbfs", "policy")])
def test_results_depend_on_neither_the_capacities_nor_the_other_searches(algorithm, scores):
    table = blocks_table()
    values = [values_of(load("blocks", "smedium"), "hash5"), values_of(load("blocks", "probBLOCKS-8-0"), "hash5")]
    rng = random.Random(11)
    ids = np.array([rng.randrange(2) for _ in range(17)], np.int32)
    ids[:2] = 0, 1

    def fn(batch):
        if scores != "state":
            return of_actions(scores == "policy")(batch)
        n = int(batch.count[0])
        out = np.full(len(batch.states), np.nan, np.float32)
        for t in (0, 1):
            rows = np.flatnonzero(batch.task_ids[:n] == t)
            if len(rows):
                out[rows] = values[t](batch.states[rows])
        return out

    def run(task_ids, **options):
        batch = rl.BatchSearch(table, algorithm, searches=len(task_ids), width=5, max_states=200, scores=scores,
                               **options)
        return fields(batch.run(fn, task_ids=task_ids))

    alone = {t: run(np.array([t], np.int32))[0] for t in (0, 1)}
    want = [alone[int(t)] for t in ids]
    assert run(ids) == want
    order = np.array(rng.sample(range(17), 17))
    assert run(ids[order]) == [want[i] for i in order]
    for _ in range(12):
        options = {"parents": rng.randint(1, 90), "successors": rng.randint(30, 400)}
        if scores == "state":
            options["evaluations"] = rng.randint(1, 60)
        assert run(ids, **options) == want, options
    assert run(ids, pool=rl.ThreadPool(4)) == want
    assert run(ids, pool=rl.ThreadPool(3), parents=7, successors=31) == want


def test_searches_start_again_in_the_same_arrays():
    table = blocks_table()
    values = [values_of(load("blocks", t), "goal_count") for t in ("smedium", "probBLOCKS-8-0")]

    def fn(batch):
        t = batch.task_ids
        out = np.zeros(len(batch.states), np.float32)
        for k in (0, 1):
            rows = np.flatnonzero(t == k)
            if len(rows):
                out[rows] = values[k](batch.states[rows])
        return out

    for algorithm, options in VARIANTS:
        kwargs = dict(searches=2, width=4, max_states=500, **options)
        reused = rl.BatchSearch(table, algorithm, **kwargs)
        for ids in ([1, 1], [0, 1], [1, 0], [0, 0], [1, 1]):
            fresh = rl.BatchSearch(table, algorithm, **kwargs)
            ids = np.array(ids, np.int32)
            assert fields(reused.run(fn, task_ids=ids)) == fields(fresh.run(fn, task_ids=ids))


def test_stepping_by_hand_after_an_exception_of_the_function():
    task = load("blocks", "probBLOCKS-8-0")
    for scores, fn in (("state", of_states(values_of(task, "goal_count"))), ("action", of_actions(False))):
        for algorithm in ("beam", "gbfs", "astar"):
            kwargs = dict(searches=3, width=4, max_states=300, scores=scores, parents=5, successors=64)
            want = fields(rl.BatchSearch(task, algorithm, **kwargs).run(fn))
            batch = rl.BatchSearch(task, algorithm, **kwargs)
            batch.reset()
            calls = [0]

            def flaky(b):
                calls[0] += 1
                if calls[0] % 3 == 2:
                    raise KeyError("not now")
                return fn(b)

            while batch.running:
                try:
                    batch.step(flaky)
                except KeyError:
                    pass
            assert fields(batch.result()) == want


# ------------------------------------------------------------------------------------------------ starts, goals, paths


def test_start_states_and_goal_masks():
    task = load("blocks", "probBLOCKS-8-0")
    table = rl.TaskTable([task])
    starts = [task.initial_state]
    rng = random.Random(3)
    for _ in range(5):
        state = starts[-1]
        starts.append(state.apply(rng.choice(state.applicable_actions())))
    targets = [task.atom("on", "a", "b"), task.atom("on", "c", "d"), task.atom("holding", "e")]
    def mask(atoms):
        words = list(task.state(atoms).words)
        return words + [0] * (table.words - len(words))

    pos = np.array([mask([targets[i % 3]]) for i in range(len(starts))], np.uint64)
    neg = np.array([mask([task.atom("ontable", "a")] if i % 2 else []) for i in range(len(starts))], np.uint64)
    count = rl.RowHeuristic(table, "goal_count")

    def fn(batch):
        value, status = count(batch.states, batch.task_ids, goals=batch.goals)
        return value

    B = len(starts)
    packed = np.array([list(s.words) + [0] * (table.words - len(s.words)) for s in starts], np.uint64)
    for rows in (starts, packed):
        for algorithm in ("beam", "gbfs", "astar"):
            batch = rl.BatchSearch(table, algorithm, searches=B, width=3, max_states=2000)
            result = batch.run(fn, states=rows, goals=(pos, neg))
            plans, paths = result.plans(), result.paths(64)
            for i, start in enumerate(starts):
                wanted_atom, forbidden = targets[i % 3], task.atom("ontable", "a")

                def reached(state, atom=wanted_atom, negative=bool(i % 2), other=forbidden):
                    return state.holds(atom) and not (negative and state.holds(other))

                def values(rows, i=i):
                    n = len(rows)
                    masks = (np.repeat(pos[i:i + 1], n, 0), np.repeat(neg[i:i + 1], n, 0))
                    return np.asarray(count(np.ascontiguousarray(rows), np.zeros(n, np.int32), goals=masks).value)

                want = host(task, algorithm, 3, values, max_states=2000, start=start, goal=reached)
                same_as_host(result, plans, i, want, (algorithm, i))
                assert paths.length[i] == len(plans[i])
                state = start
                for a in plans[i]:
                    state = state.apply(a)
                assert not want.solved or reached(state)


def test_paths_are_the_recorded_actions():
    task = travel(side=3)
    values = values_of(task, "goal_count")
    for algorithm in ("beam", "gbfs", "astar"):
        batch = rl.BatchSearch(task, algorithm, searches=2, width=2, max_states=3000)
        result = batch.run(of_states(values))
        assert (result.status == result.SOLVED).all()
        plans = result.plans()
        longest = max(len(p) for p in plans)
        for T in (0, 2, longest, longest + 3):
            paths = result.paths(T)
            assert paths.schema.shape == (2, T) and paths.binding.shape == (2, T, task.label_width)
            assert paths.index.shape == (2, T) and np.array_equal(paths.length, [len(p) for p in plans])
            for i, plan in enumerate(plans):
                state = task.initial_state
                recorded, cheapest = [], []
                for k in range(min(T, len(plan))):
                    successors = ordered_successors(state)
                    action, successor = successors[paths.index[i, k]]
                    assert action.schema == paths.schema[i, k]
                    assert list(action.binding) == [o for o in paths.binding[i, k] if o >= 0]
                    assert row_of(successor) == row_of(state.apply(plan[k]))
                    recorded.append(action)
                    state = successor
                assert (paths.schema[i, len(plan):] == -1).all() and (paths.index[i, len(plan):] == -1).all()
                assert (paths.binding[i, len(plan):] == -1).all()


def test_searches_that_end_at_once():
    solved = load("blocks_flags", "no_blocks")
    assert solved.initial_state.is_goal()
    result = rl.BatchSearch(solved, "beam", searches=3, max_states=4).run(None)
    assert list(result.status) == [result.SOLVED] * 3 and list(result.goal_node) == [0] * 3
    assert result.plans() == [[], [], []] and list(result.states) == [1] * 3
    result = rl.BatchSearch(load("goals", "contradiction"), "astar", searches=2, max_states=4).run(None)
    assert list(result.status) == [result.UNSOLVABLE] * 2 and not result.expanded.any()

    task = load("blocks", "probBLOCKS-8-0")
    inf = lambda batch: np.full(len(batch.states), np.inf, np.float32)  # noqa: E731
    for algorithm in ("beam", "gbfs", "astar"):
        result = check(task, algorithm, 4, lambda rows: np.full(len(rows), np.inf, np.float32), max_states=100)
        assert result.status[0] == result.UNSOLVABLE
        result = rl.BatchSearch(task, algorithm, searches=1, max_states=100).run(inf)
        assert result.evaluations[0] == 1
    result = rl.BatchSearch(task, "gbfs", searches=2, max_states=100, max_expanded=0).run(
        of_states(values_of(task, "goal_count")))
    assert list(result.status) == [result.OUT_OF_STATES] * 2


@pytest.mark.parametrize("algorithm", ["beam", "gbfs", "astar"])
@pytest.mark.parametrize("bad", [np.nan, -1.0, -np.inf])
def test_a_bad_value_fails_the_search_that_got_it(algorithm, bad):
    table = blocks_table()
    values = [values_of(load("blocks", t), "goal_count") for t in ("smedium", "probBLOCKS-8-0")]

    def fn(batch):
        out = np.full(len(batch.states), np.nan, np.float32)
        n = int(batch.count[0])
        for k in (0, 1):
            rows = np.flatnonzero(batch.task_ids[:n] == k)
            if len(rows):
                out[rows] = values[k](batch.states[rows]) if k == 0 else bad
        return out

    batch = rl.BatchSearch(table, algorithm, searches=4, width=3, max_states=200)
    result = batch.run(fn, task_ids=np.array([1, 0, 1, 0]))
    assert list(result.status) == [result.FAILED, result.SOLVED, result.FAILED, result.SOLVED]
    assert result.plans()[0] == [] and result.plans()[1]
    with pytest.raises(ValueError, match="mymyr: BatchSearch: search 0: the function returned NaN or a negative"):
        result.check()


def test_a_bad_value_of_an_action_fails_the_search():
    task = load("blocks", "smedium")
    for scores, bad in (("action", -1.0), ("action", np.nan), ("policy", 0.5), ("policy", np.nan)):
        fn = lambda b, bad=bad: np.full(len(b.actions.schema), bad, np.float32)  # noqa: E731
        result = rl.BatchSearch(task, "beam", searches=2, max_states=50, scores=scores).run(fn)
        assert list(result.status) == [result.FAILED] * 2
        with pytest.raises(ValueError, match="search 0: the function returned NaN or a"):
            result.check()
    # values just above 0 count as log-probability 0
    result = rl.BatchSearch(task, "beam", searches=1, max_states=500, scores="policy").run(
        lambda b: np.full(len(b.actions.schema), 1e-6, np.float32))
    assert result.status[0] == result.SOLVED


def test_a_state_with_more_successors_than_a_step_takes_fails():
    task = load("blocks", "probBLOCKS-8-0")
    branching = len(task.initial_state.applicable_actions())
    for scores in ("state", "action"):
        fn = of_states(values_of(task, "goal_count")) if scores == "state" else of_actions(False)
        batch = rl.BatchSearch(task, "beam", searches=2, max_states=100, successors=branching - 1, scores=scores)
        result = batch.run(fn)
        assert list(result.status) == [result.FAILED] * 2
        with pytest.raises(ValueError, match=f"more than successors={branching - 1} successors"):
            result.check()


WIDE = """(define (domain wide) (:requirements :strips)
  (:predicates (item ?x) (linked ?x ?y) (flag) (here) (there) (never))
  (:action {name} :parameters (?a ?b) :precondition (and (item ?a) (item ?b)) :effect {effect})
  (:action go :parameters () :precondition (here) :effect (and (not (here)) (there)))
  (:action back :parameters () :precondition (there) :effect (and (not (there)) (here)))
  (:action win :parameters () :precondition (and (here) (there)) :effect (never)))"""


def wide(name, effect, items=100):
    """A task whose states have items**2 successors."""
    objects = " ".join(f"i{k}" for k in range(items))
    facts = " ".join(f"(item i{k})" for k in range(items))
    problem = f"(define (problem p) (:domain wide) (:objects {objects}) (:init (here) {facts}) (:goal (never)))"
    return task_from_strings(WIDE.format(name=name, effect=effect), problem)


@pytest.mark.parametrize("algorithm", ["beam", "gbfs", "astar"])
def test_a_state_with_more_successors_than_the_table_has_room_for(algorithm):
    # 10000 new states: they fill a store of max_states, as in the host searches
    task = wide("link", "(linked ?a ?b)")
    values = values_of(task, "blind")
    for max_states in (1, 10, 4000, 5000):
        check(task, algorithm, 2, values, max_states=max_states)
    # 10000 successors that are one state: they do not fill the store, and the table of 10 states has 8182 more slots
    task = wide("set", "(flag)")
    check(task, algorithm, 2, values_of(task, "blind"), max_states=5000)
    batch = rl.BatchSearch(task, algorithm, searches=2, width=2, max_states=10)
    result = batch.run(of_states(values_of(task, "blind")))
    assert list(result.status) == [result.FAILED] * 2
    with pytest.raises(ValueError, match="more successors than the table of a search of max_states=10 has room for"):
        result.check()


# ------------------------------------------------------------------------------------------------ observations


class OpenGoals:
    """The open goals of each graph of an encoding, a heuristic that reads only the observation."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.weights = np.array([1.0 if n.endswith("[g][unsat]") else 0.0 for n in encoder.schema.relation_names])

    def of(self, obs):
        offsets = np.diff(np.asarray(obs.relation_offsets))
        counts = offsets[: obs.num_graphs * len(self.weights)].reshape(obs.num_graphs, -1)
        return np.maximum(counts @ self.weights, 0.0)

    def evaluate_batch(self, batch):
        return self.of(batch.encoded)


@pytest.mark.parametrize("algorithm", ["beam", "gbfs", "astar"])
def test_values_of_an_observation_as_an_evaluator_with_an_encoder_gives_them(algorithm):
    task = load("blocks", "probBLOCKS-8-0")
    model = OpenGoals(encoding.FlatRelationEncoder(task))
    batch = rl.BatchSearch(task, algorithm, searches=3, width=5, max_states=800, observation=model.encoder,
                           evaluations=32)
    seen = []

    def fn(b):
        assert b.obs.num_graphs == len(b.states) == 32 and b.actions is None and b.domain == 0
        assert b.count.shape == (1,) and not b.states.flags.writeable and not b.task_ids.flags.writeable
        seen.append(int(b.count[0]))
        return model.of(b.obs)

    result = batch.run(fn)
    if algorithm == "beam":
        want = search.beam(task, beam_width=5, heuristic=model, max_states=800)
    else:
        options = dict(heuristic=model, lazy=False, expansion_batch=5, max_states=800)
        want = getattr(search, algorithm)(task, **options)
    for i in range(3):
        same_as_host(result, result.plans(), i, want, algorithm)
    assert max(seen) <= 32 and sum(seen) == result.evaluations.sum()
    assert set(batch.obs_capacities) >= {"graphs", "entities", "args"}


def test_observations_that_do_not_fit_stop_the_searches_until_the_capacities_are_larger():
    task = load("blocks", "probBLOCKS-8-0")
    for scores in ("state", "action"):
        encoder = encoding.FlatRelationEncoder(task, targets=("action",))
        kwargs = dict(searches=2, width=3, max_states=200, scores=scores, observation=encoder)
        fn = ((lambda b: of_states(values_of(task, "goal_count"))(b)) if scores == "state" else of_actions(False))
        want = fields(rl.BatchSearch(task, "gbfs", **kwargs).run(fn))
        batch = rl.BatchSearch(task, "gbfs", **kwargs)
        full = batch.obs_capacities
        batch.obs_capacities = dict(full, entities=30)
        with pytest.raises(ValueError, match=r"mymyr: BatchSearch: an observation needs entities=\d+ "
                                             r"\(obs_capacities has 30\)"):
            batch.run(fn)
        with pytest.raises(ValueError, match="set search.obs_capacities"):
            batch.step(fn)
        batch.obs_capacities = full
        while batch.running:
            batch.step(fn)
        assert fields(batch.result()) == want, scores


def test_capacities_of_an_observation_are_checked():
    task = load("blocks", "smedium")
    encoder = encoding.FlatRelationEncoder(task)
    with pytest.raises(ValueError, match="obs_capacities needs an observation"):
        rl.BatchSearch(task, "beam", searches=1, max_states=8, obs_capacities={"graphs": 1})
    with pytest.raises(ValueError, match=r"obs_capacities\['graphs'\] must be at least the 16 rows"):
        rl.BatchSearch(task, "beam", searches=1, max_states=8, observation=encoder, evaluations=16,
                       obs_capacities={"graphs": 4, "entities": 100, "args": 1000})
    search_ = rl.BatchSearch(task, "beam", searches=1, max_states=8, observation=encoder, evaluations=16,
                             obs_capacities={"entities": 1000, "args": 10000})
    assert search_.obs_capacities["graphs"] == 16
    assert rl.BatchSearch(task, "beam", searches=1, max_states=8).obs_capacities is None


# ------------------------------------------------------------------------------------------------ suites


def test_a_suite_searches_each_instance_with_its_domains_encoder():
    blocks = rl.TaskTable([load("blocks", "smedium"), load("blocks", "probBLOCKS-8-0")])
    gripper = rl.TaskTable([load("gripper", "p01"), load("gripper", "p02")])
    logistics = rl.TaskTable([load("logistics00", "probLOGISTICS-6-1")])
    suite = rl.TaskSuite([blocks, gripper, logistics])
    models = [OpenGoals(encoding.FlatRelationEncoder(t)) for t in suite.tables]
    ids = np.array([3, 0, 4, 1, 2, 0, 3], np.int32)
    heuristics = [rl.RowHeuristic(t, "goal_count") for t in suite.tables]
    for algorithm in ("beam", "astar"):
        for observation in (None, [m.encoder for m in models], encoding.SuiteEncoder(suite)):
            batch = rl.BatchSearch(suite, algorithm, searches=len(ids), width=4, max_states=700,
                                   observation=observation)
            domains = set()

            def fn(b, observation=observation, domains=domains):
                domains.add(b.domain)
                table = suite.tables[b.domain]
                assert b.states.shape[1] == table.words + table.numeric_words
                assert b.task_ids.max() < len(table)
                if observation is None:
                    return heuristics[b.domain](b.states, b.task_ids).value
                return models[b.domain].of(b.obs)

            result = batch.run(fn, task_ids=ids)
            plans = result.plans()
            assert domains == {0, 1, 2}
            for i, g in enumerate(ids):
                task = suite.tasks[g]
                values = values_of(task, "goal_count")
                if observation is not None:
                    model = OpenGoals(encoding.FlatRelationEncoder(suite.tables[suite.domain_of[g]]))
                    local = suite.local_ids[g]

                    def values(rows, model=model, local=local):
                        return model.of(model.encoder.encode(rows, np.full(len(rows), local, np.int32)))

                want = host(task, algorithm, 4, values, max_states=700)
                same_as_host(result, plans, i, want, (algorithm, i))
    # one domain only, and another order of the same searches
    batch = rl.BatchSearch(suite, "beam", searches=2, width=4, max_states=700)
    result = batch.run(lambda b: heuristics[b.domain](b.states, b.task_ids).value, task_ids=[3, 2])
    for i, g in enumerate((3, 2)):
        same_as_host(result, result.plans(), i,
                     host(suite.tasks[g], "beam", 4, values_of(suite.tasks[g], "goal_count"), max_states=700), g)


# ------------------------------------------------------------------------------------------------ arguments


def test_arguments_are_checked():
    task = load("blocks", "smedium")
    refusals = [
        (dict(algorithm="dfs"), "algorithm must be"),
        (dict(scores="value"), "scores must be"),
        (dict(costs="cheap"), "costs must be"),
        (dict(algorithm="astar", scores="policy"), 'a policy gives no cost-to-go; use "gbfs", or "beam"'),
        (dict(searches=0), "searches must be in"),
        (dict(width=0), "width must be in"),
        (dict(width=1025), "width must be in"),
        (dict(max_states=0), "max_states must be in"),
        (dict(searches=100_000, max_states=100_000), r"searches \* max_states must be at most"),
        (dict(weight=2.0), "apply to"),
        (dict(reopen=False), "apply to"),
        (dict(algorithm="astar", weight=0.5), "weight must be finite and at least 1"),
        (dict(algorithm="astar", weight=math.inf), "weight must be finite and at least 1"),
        (dict(algorithm="astar", max_depth=3), "max_depth applies to"),
        (dict(max_expanded=-1), "max_expanded must be in"),
        (dict(parents=0), "parents must be in"),
        (dict(successors=0), "successors must be in"),
        (dict(evaluations=0), "evaluations must be in"),
        (dict(scores="action", evaluations=4), "evaluations applies to scores='state' only"),
        (dict(observation=encoding.FlatRelationEncoder(load("gripper", "p01"))), "encodes another table"),
        (dict(scores="action", observation=encoding.FlatRelationEncoder(task, include_actions=False)),
         "needs an encoder that reads them"),
    ]
    for options, message in refusals:
        kwargs = dict(searches=1, max_states=8)
        kwargs.update(options)
        algorithm = kwargs.pop("algorithm", "beam")
        with pytest.raises(ValueError, match=message):
            rl.BatchSearch(task, algorithm, **kwargs)
    with pytest.raises(TypeError, match="width must be an int"):
        rl.BatchSearch(task, "beam", width=2.5)


def test_calls_are_checked():
    table = blocks_table()
    batch = rl.BatchSearch(table, "beam", searches=2, max_states=8)
    zero = of_states(values_of(load("blocks", "smedium"), "blind"))
    for call in (lambda: batch.step(zero), batch.result):
        with pytest.raises(ValueError, match="call reset or run first"):
            call()
    assert batch.running == 0
    for options, message in [
        (dict(), "needs task_ids"),
        (dict(task_ids=[0]), r"task_ids must be integers \[2\]"),
        (dict(task_ids=[0.0, 1.0]), r"task_ids must be integers"),
        (dict(task_ids=[0, 2]), "task id 2 of search 1 is outside"),
        (dict(task_ids=[0, -1]), "task id -1 of search 1 is outside"),
        (dict(task_ids=[0, 1], states=[table.tasks[0].initial_state]), "states must have one row per search"),
        (dict(task_ids=[0, 1], goals=np.zeros((2, 1), np.uint64)), "goals must be a pair"),
        (dict(task_ids=[0, 1], goals=(np.zeros((1, 1), np.uint64),) * 2), r"each goal mask must be \[2, words\]"),
    ]:
        with pytest.raises(ValueError, match=message):
            batch.reset(**options)
    with pytest.raises(ValueError, match="not a state of instance 1"):
        batch.reset([0, 1], states=[table.tasks[0].initial_state, table.tasks[0].initial_state])
    with pytest.raises(ValueError, match="check_every must be in"):
        batch.run(zero, task_ids=[0, 1], check_every=0)

    batch.reset([0, 1])
    with pytest.raises(ValueError, match=r"the function must return numbers \[\d+\], one per state"):
        batch.step(lambda b: np.zeros(3, np.float32))
    with pytest.raises(ValueError, match="the function must return numbers"):
        batch.step(lambda b: np.array(["a"] * len(b.states)))
    with pytest.raises(ValueError, match="the object is in use"):
        batch.step(lambda b: batch.step(zero))
    result = batch.run(zero, task_ids=[0, 1])
    with pytest.raises(ValueError, match="scores_of_targets takes"):
        rl.SearchBatch(None, None, None, None).scores_of_targets(np.zeros(1))
    with pytest.raises(ValueError, match="max_length must be in"):
        result.paths(-1)
    batch.reset([0, 1])
    with pytest.raises(ValueError, match="a later reset has replaced"):
        result.plans()
    with pytest.raises(ValueError, match="a later reset has replaced"):
        result.paths(4)
    assert batch.nbytes > 2 * 8 * 8
