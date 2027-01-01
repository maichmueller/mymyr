"""rl.TreeSearch: against a plain Python search written from the paper (dicts and State.apply), against mctx, under other
capacities and batches, at its limits, and against exact values of small state spaces."""

import hashlib
import math

import numpy as np
import pytest

import mymyr
from mymyr import datasets, encoding, rl
from conftest import ROOT

PDDL = ROOT / "tests/data/pddl"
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

_tasks: dict = {}


def load(domain, problem):
    if (domain, problem) not in _tasks:
        _tasks[domain, problem] = mymyr.Task.from_pddl(PDDL / domain / "domain.pddl", PDDL / domain / f"{problem}.pddl")
    return _tasks[domain, problem]


def from_strings(domain, problem):
    return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))


def graph(edges, goal="g"):
    """A token that moves from s along the edges of a graph to the goal."""
    domain = """(define (domain graph) (:requirements :strips) (:predicates (at ?l) (e ?a ?b))
      (:action go :parameters (?a ?b) :precondition (and (at ?a) (e ?a ?b)) :effect (and (not (at ?a)) (at ?b))))"""
    places = sorted({p for edge in edges for p in edge} | {"s", goal})
    facts = " ".join(f"(e {a} {b})" for a, b in edges)
    problem = f"""(define (problem p) (:domain graph) (:objects {' '.join(places)})
      (:init (at s) {facts}) (:goal (at {goal})))"""
    return from_strings(domain, problem)


# ------------------------------------------------------------------------------------------------ the function


def digest(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little")


def logit_of(seed, words, schema, binding, masks):
    h = digest(seed, words, schema, binding)
    if masks and h % 7 == 3:
        return -math.inf
    return float(np.float32((h >> 8) % 100000 / 100000 * 4 - 2))


def value_of(seed, words):
    return float(np.float32(digest(seed, words) % 100000 / 100000))


def function(task, seed=0, masks=False):
    """fn(batch) of logits and values that depend on the state and the action alone."""
    atom_words = rl.TaskTable([task]).words

    def words_of(row):
        return tuple(int(w) for w in row[:atom_words])

    def fn(batch):
        logits = np.full(len(batch.actions.schema), np.nan, np.float32)
        values = np.full(len(batch.states), np.nan, np.float32)
        offsets = batch.actions.offsets
        for p in range(int(batch.count[0])):
            words = words_of(batch.states[p])
            values[p] = value_of(seed, words)
            for r in range(offsets[p], offsets[p + 1]):
                binding = tuple(int(o) for o in batch.actions.binding[r] if o >= 0)
                logits[r] = logit_of(seed, words, int(batch.actions.schema[r]), binding, masks)
        return logits, values

    return fn


# ------------------------------------------------------------------------------------------------ the reference


def ordered_successors(state):
    """(action, successor) in the order of rl.expand: by schema, then by the objects bound."""
    actions = sorted(state.applicable_actions(), key=lambda a: (a.schema, tuple(a.binding)))
    return [(a, state.apply(a)) for a in actions]


def schedule(m, simulations):
    """The visit counts of sequential halving, simulation by simulation (mctx's table)."""
    if m <= 1:
        return list(range(simulations))
    rounds = math.ceil(math.log2(m))
    sequence, visits, k = [], [0] * m, m
    while len(sequence) < simulations:
        for _ in range(max(1, int(simulations / (rounds * k)))):
            sequence.extend(visits[:k])
            for i in range(k):
                visits[i] += 1
        k = max(2, k // 2)
    return sequence[:simulations]


def gumbels(seed, env, draw, n):
    """-log(-log(u)) of the Philox blocks that rl/tree_search.hpp names."""
    from mymyr._core import _rl_torch

    counters = np.array([[draw & 0xFFFFFFFF, draw >> 32, env, 4 + (a << 8)] for a in range(n)], np.uint32)
    words = np.asarray(_rl_torch.philox(counters.reshape(n, 4), seed), np.uint64)
    bits = words[:, 0] | (words[:, 1] << np.uint64(32))
    u = ((bits >> np.uint64(12)).astype(np.float64) + 0.5) * 2.0**-52
    return -np.log(-np.log(u))


class Reference:
    """One search of the paper, one node at a time."""

    def __init__(self, task, seed=0, masks=False, *, simulations, considered=16, gamma=0.99, step_reward=0.0,
                 goal_reward=1.0, dead_end_reward=0.0, revisits="mask", visit_offset=50.0, value_scale=0.1,
                 max_depth=None, noise=None, start=None, cost_weight=0.0, cost=None, constant=None):
        self.atom_words = rl.TaskTable([task]).words
        self.seed, self.masks = seed, masks
        self.cost_weight, self.cost, self.constant = cost_weight, cost, constant
        self.gamma, self.step_reward, self.goal_reward = gamma, step_reward, goal_reward
        self.dead_end_reward, self.revisits = dead_end_reward, revisits
        self.visit_offset, self.value_scale = visit_offset, value_scale
        self.max_depth = math.inf if max_depth is None else max_depth
        start = task.initial_state if start is None else start
        self.nodes, self.goal = [], -1
        root = self.node(start, parent=None, edge=None, reward=0.0, depth=0)
        root_goal = start.is_goal()
        self.expand(root)
        root["visits"], root["returns"] = 1, root["raw"]
        n = len(root["edges"])
        self.g = np.zeros(n) if noise is None else gumbels(*noise, n)
        if root_goal:
            self.goal = 0
        done = 0
        selectable = sum(not e["masked"] for e in root["edges"])
        if not root_goal and selectable:
            table = schedule(min(considered, selectable), simulations)
            for done in range(simulations):
                self.simulate(table[done])
        self.root_goal = root_goal

    def words(self, state):
        return tuple([*(int(w) for w in state.words), *[0] * self.atom_words][:self.atom_words])

    def node(self, state, *, parent, edge, reward, depth):
        node = {"state": state, "parent": parent, "edge": edge, "reward": reward, "depth": depth, "visits": 0,
                "returns": 0.0, "raw": 0.0, "edges": [], "leaf": None, "index": len(self.nodes)}
        self.nodes.append(node)
        return node

    def on_path(self, node, state):
        while node is not None:
            if node["state"] == state:
                return True
            node = node["parent"]
        return False

    def expand(self, node):
        words = self.words(node["state"])
        for action, successor in ordered_successors(node["state"]):
            logit = (self.constant[0] if self.constant else
                     logit_of(self.seed, words, action.schema, tuple(action.binding), self.masks))
            goal = successor.is_goal()
            masked = logit == -math.inf or (self.revisits == "mask" and self.on_path(node, successor))
            reward = self.step_reward + (self.goal_reward if goal else 0.0)
            if self.cost_weight:
                reward -= self.cost_weight * self.cost(action)
            node["edges"].append({"successor": successor, "logit": logit, "goal": goal, "masked": masked,
                                  "reward": reward, "child": None})
        if not node["edges"]:
            node["leaf"] = 0.0
        else:
            node["raw"] = self.constant[1] if self.constant else value_of(self.seed, words)
            if all(e["masked"] for e in node["edges"]):
                node["leaf"] = node["raw"]

    def q(self, edge):
        child = edge["child"]
        return child["reward"] + self.gamma * child["returns"] / child["visits"]

    def improved(self, node):
        """(completed q, sigma, improved policy, visit counts) over the edges of a node (equations 8, 10, 11, 33)."""
        edges = node["edges"]
        open_ = [i for i, e in enumerate(edges) if not e["masked"]]
        n = np.array([e["child"]["visits"] if e["child"] else 0 for e in edges])
        visited = [i for i in open_ if n[i]]
        mixed = node["raw"]
        if visited:
            prior = np.array([edges[i]["logit"] for i in visited])
            weight = np.exp(prior - prior.max())
            mean = float((weight * [self.q(edges[i]) for i in visited]).sum() / weight.sum())
            total = int(n.sum())
            mixed = (node["raw"] + total * mean) / (1 + total)
        completed = np.zeros(len(edges))
        for i in open_:
            completed[i] = self.q(edges[i]) if n[i] else mixed
        low, high = completed[open_].min(), completed[open_].max()
        scaled = np.zeros(len(edges))
        if high - low > 2.0**-16 * max(abs(low), abs(high)):
            scaled = (completed - low) / (high - low)
        sigma = (self.visit_offset + (n.max() if len(n) else 0)) * self.value_scale * scaled
        x = np.full(len(edges), -math.inf)
        x[open_] = [edges[i]["logit"] + sigma[i] for i in open_]
        p = np.exp(x - x.max())
        return completed, sigma, p / p.sum(), n, mixed

    def root_scores(self, sigma):
        edges = self.nodes[0]["edges"]
        top = max(e["logit"] for e in edges if not e["masked"])
        return [self.g[i] + e["logit"] - top + sigma[i] if not e["masked"] else -math.inf for i, e in enumerate(edges)]

    def select_root(self, count):
        root = self.nodes[0]
        _, sigma, _, n, _ = self.improved(root)
        scores = self.root_scores(sigma)
        among = [i for i, e in enumerate(root["edges"]) if not e["masked"] and n[i] == count]
        return max(among, key=lambda i: (scores[i], -i))

    def select_interior(self, node):
        _, _, p, n, _ = self.improved(node)
        among = [i for i, e in enumerate(node["edges"]) if not e["masked"]]
        return max(among, key=lambda i: (p[i] - n[i] / (1 + n.sum()), -i))

    def backup(self, node, value):
        while node is not None:
            node["visits"] += 1
            node["returns"] += value
            value = node["reward"] + self.gamma * value
            node = node["parent"]

    def simulate(self, count):
        node = self.nodes[0]
        while True:
            i = self.select_root(count) if node["parent"] is None else self.select_interior(node)
            edge = node["edges"][i]
            if edge["child"] is None:
                child = self.node(edge["successor"], parent=node, edge=i, reward=edge["reward"],
                                  depth=node["depth"] + 1)
                edge["child"] = child
                if edge["goal"]:
                    child["leaf"] = 0.0
                    if self.goal < 0:
                        self.goal = child["index"]
                    return self.backup(child, 0.0)
                self.expand(child)
                if not child["edges"]:
                    child["reward"] += self.dead_end_reward
                return self.backup(child, child["raw"])
            node = edge["child"]
            if node["leaf"] is not None:
                return self.backup(node, node["leaf"])
            if node["depth"] >= self.max_depth:
                return self.backup(node, node["raw"])

    def result(self):
        root = self.nodes[0]
        edges = root["edges"]
        zeros = np.zeros(len(edges))
        if self.root_goal:
            return -1, 0.0, zeros, zeros, zeros
        if not edges:
            return -1, self.dead_end_reward, zeros, zeros, zeros
        if all(e["masked"] for e in edges):
            return -1, root["raw"], zeros, zeros, zeros
        completed, sigma, p, n, mixed = self.improved(root)
        scores = self.root_scores(sigma)
        among = [i for i, e in enumerate(edges) if not e["masked"] and n[i] == n.max()]
        action = max(among, key=lambda i: (scores[i], -i))
        completed[[i for i, e in enumerate(edges) if e["masked"]]] = 0
        return action, mixed, p, n, completed


def check_tree(search, b, want):
    """The nodes of search b of the engine's arrays, in the order in which they were made."""
    a = search._engine._search_arrays
    place = int(search._engine._places[b])
    count = int(a["control"][place, 1])
    assert count == len(want.nodes)
    assert a["parent"][place, :count].tolist() == [-1 if n["parent"] is None else n["parent"]["index"]
                                                   for n in want.nodes]
    assert a["index"][place, :count].tolist() == [-1 if n["edge"] is None else n["edge"] for n in want.nodes]
    assert a["visits"][place, :count].tolist() == [n["visits"] for n in want.nodes]


def check_against_reference(task, *, seed=0, masks=False, searches=1, noise=True, starts=None, cost=None, fixed=None,
                            **options):
    """`cost(action)`: what the reference subtracts per unit of cost_weight; `fixed`: (logit, value) of every action and
    state in place of the drawn ones."""
    search = rl.TreeSearch(task, searches=searches, max_edges=1 << 16, **options)
    env_ids, draws = np.arange(searches) * 3 + 1, np.arange(searches) + 5
    states = None if starts is None else starts
    result = search.run(constant(*fixed) if fixed else function(task, seed, masks), task_ids=np.zeros(searches, np.int32), states=states, seed=9,
                        env_ids=env_ids, draws=draws, noise=noise)
    result.check()
    for b in range(searches):
        want = Reference(task, seed, masks, noise=(9, int(env_ids[b]), int(draws[b])) if noise else None,
                         start=None if starts is None else starts[b], cost=cost, constant=fixed, **options)
        action, value, policy, visits, q = want.result()
        span = slice(result.offsets[b], result.offsets[b + 1])
        assert span.stop - span.start == len(policy)
        assert result.visits[span].tolist() == [int(v) for v in visits], (b, options)
        assert result.action[b] == action
        np.testing.assert_allclose(result.policy[span], policy, atol=1e-5)
        np.testing.assert_allclose(result.q[span], q, atol=1e-5)
        assert result.value[b] == pytest.approx(value, abs=1e-5)
        assert result.goal_node[b] == want.goal
        check_tree(search, b, want)
    return result


@pytest.mark.parametrize("domain, problem", TASKS)
def test_every_domain_as_a_python_search_from_the_paper(domain, problem):
    check_against_reference(load(domain, problem), simulations=32, considered=8, searches=2)


@pytest.mark.parametrize("options", [
    {"simulations": 0},
    {"simulations": 1},
    {"simulations": 64, "considered": 16},
    {"simulations": 33, "considered": 5, "gamma": 1.0},
    {"simulations": 32, "considered": 1},
    {"simulations": 48, "revisits": "keep"},
    {"simulations": 48, "revisits": "keep", "step_reward": 0.1, "gamma": 0.8},
    {"simulations": 48, "step_reward": -0.05, "goal_reward": 2.0, "dead_end_reward": -1.0},
    {"simulations": 48, "visit_offset": 10.0, "value_scale": 1.0},
    {"simulations": 48, "max_depth": 2},
    {"simulations": 48, "max_depth": 1},
])
@pytest.mark.parametrize("domain, problem", [("blocks", "probBLOCKS-8-0"), ("gripper", "p02"), ("rollout", "p02")])
def test_options_as_a_python_search(domain, problem, options):
    for noise in (True, False):
        check_against_reference(load(domain, problem), noise=noise, **options)


@pytest.mark.parametrize("domain, problem", [("blocks", "probBLOCKS-8-0"), ("gripper", "p02"), ("visitall",
                                                                                               "test_problem")])
def test_masked_logits_as_a_python_search(domain, problem):
    for seed in range(4):
        check_against_reference(load(domain, problem), seed=seed, masks=True, simulations=24)


def test_searches_from_other_states_as_a_python_search():
    task = load("gripper", "p02")
    rng = np.random.default_rng(3)
    starts = []
    for _ in range(6):
        state = task.initial_state
        for _ in range(int(rng.integers(1, 12))):
            successors = ordered_successors(state)
            state = successors[rng.integers(len(successors))][1]
        starts.append(state)
    check_against_reference(task, searches=6, starts=starts, simulations=32)


GRAPHS = {
    # a dead end beside the goal, and a node whose only action leads back
    "ends": [("s", "a"), ("s", "b"), ("s", "c"), ("b", "s"), ("c", "d"), ("d", "g"), ("c", "s")],
    "loops": [("s", "s"), ("s", "a"), ("a", "a"), ("a", "s"), ("a", "g")],
    "no-ops": [("s", "s")],
    "one": [("s", "a")],
}


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("revisits", ["mask", "keep"])
def test_dead_ends_and_cycles_as_a_python_search(name, revisits):
    for noise in (True, False):
        check_against_reference(graph(GRAPHS[name]), simulations=20, revisits=revisits, dead_end_reward=-0.5,
                                noise=noise)


def test_equal_entries_below_the_start_go_to_the_first():
    for task in (load("gripper", "p02"), load("blocks", "probBLOCKS-8-0")):
        for noise in (True, False):
            check_against_reference(task, fixed=(0.0, 0.5), noise=noise, simulations=48)


# (several steps to the goal, and places with actions of both costs)
TOWNS = [("s", "a"), ("a", "b"), ("b", "c"), ("c", "g"), ("s", "c"), ("a", "s"), ("b", "a"), ("c", "b")]


@pytest.mark.parametrize("revisits", ["mask", "keep"])
def test_costs_at_every_depth_as_a_python_search(revisits):
    places = sorted({p for edge in TOWNS for p in edge})
    facts = " ".join(f"(e {a} {b})" for a, b in TOWNS)
    problem = f"""(define (problem p) (:domain roads) (:objects {' '.join(places)})
      (:init (at s) (= (total-cost) 0) {facts}) (:goal (at g)) (:metric minimize (total-cost)))"""
    task = from_strings(ROADS, problem)
    for noise in (True, False):
        result = check_against_reference(task, simulations=40, cost_weight=0.1, cost=lambda a: (1, 5)[a.schema],
                                         revisits=revisits, noise=noise)
        assert result.goal_node[0] > 0


# ------------------------------------------------------------------------------------------------ mctx


def regular_graph(places, degree, seed):
    """Every place has `degree` edges, one place is the goal."""
    rng = np.random.default_rng(seed)
    names = ["s", "g", *(f"n{i}" for i in range(places - 2))]
    edges = [(a, b) for a in names for b in rng.choice(names, degree, replace=False)]
    return graph(edges)


@pytest.mark.parametrize("seed", range(3))
def test_the_visits_and_actions_of_mctx(seed):
    mctx = pytest.importorskip("mctx")
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    K, S, B = 6, 40, 1
    task = regular_graph(24, K, seed)
    # the state space as arrays, for a tabular model of mctx
    states, ids = [task.initial_state], {}
    ids[tuple(states[0].words)] = 0
    table = []
    for state in states:  # (grows)
        row = []
        for _, successor in ordered_successors(state):
            key = tuple(successor.words)
            if key not in ids:
                ids[key] = len(states)
                states.append(successor)
            row.append(ids[key])
        table.append(row)
    assert all(len(row) == K for row in table)
    atom_words = rl.TaskTable([task]).words
    words = [tuple([*(int(w) for w in s.words), *[0] * atom_words][:atom_words]) for s in states]
    goal = np.array([s.is_goal() for s in states])
    logits = np.array([[logit_of(seed, words[i], a.schema, tuple(a.binding), False)
                        for a, _ in ordered_successors(s)] for i, s in enumerate(states)], np.float32)
    values = np.array([0.0 if goal[i] else value_of(seed, words[i]) for i in range(len(states))], np.float32)
    n = len(states)
    nxt, goal_j = jnp.array(table), jnp.array(goal)
    logits_j, values_j = jnp.array(logits), jnp.array(values)

    def recurrent_fn(params, key, action, state):
        absorbed = goal_j[state]
        successor = jnp.where(absorbed, state, nxt[state, action])
        arrived = goal_j[successor]
        out = mctx.RecurrentFnOutput(
            reward=jnp.where(~absorbed & arrived, 1.0, 0.0).astype(jnp.float32),
            discount=jnp.where(arrived, 0.0, 0.9).astype(jnp.float32),
            prior_logits=logits_j[successor], value=values_j[successor])
        return out, successor

    start = jnp.zeros(B, jnp.int32)
    root = mctx.RootFnOutput(prior_logits=logits_j[start], value=values_j[start], embedding=start)
    policy = mctx.gumbel_muzero_policy(None, jax.random.key(0), root, recurrent_fn, num_simulations=S,
                                       max_num_considered_actions=4, gumbel_scale=0.0)
    search = rl.TreeSearch(task, searches=B, simulations=S, considered=4, gamma=0.9, revisits="keep")
    result = search.run(function(task, seed), noise=False)
    want = np.asarray(policy.search_tree.summary().visit_counts)[0]
    assert n > K and result.visits.tolist() == want.tolist()
    assert result.action[0] == int(policy.action[0])
    np.testing.assert_allclose(result.policy, np.asarray(policy.action_weights)[0], atol=1e-4)


# ------------------------------------------------------------------------------------------------ invariance


def arrays_of(result):
    return {name: getattr(result, name) for name in ("action", "schema", "binding", "value", "raw_value", "offsets",
                                                     "policy", "visits", "q", "goal_node", "simulations", "status")}


def rows_of(task, count, seed=1):
    """`count` states of random walks."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        state = task.initial_state
        for _ in range(int(rng.integers(0, 8))):
            successors = ordered_successors(state)
            state = successors[rng.integers(len(successors))][1]
        out.append(state)
    return out


def segments(result, b):
    span = slice(result.offsets[b], result.offsets[b + 1])
    return (result.action[b], result.value[b], result.status[b], result.goal_node[b], result.policy[span].tobytes(),
            result.visits[span].tobytes(), result.q[span].tobytes())


@pytest.mark.parametrize("domain, problem", [("blocks", "probBLOCKS-8-0"), ("gripper", "p02")])
def test_results_depend_on_neither_the_batch_nor_the_capacities(domain, problem):
    task = load(domain, problem)
    B = 17
    starts = rows_of(task, B)
    env_ids, draws = np.arange(B) + 100, np.arange(B) * 2
    fn = function(task, masks=True)
    options = {"simulations": 24, "considered": 8}

    def run(rows, **capacities):
        search = rl.TreeSearch(task, searches=len(rows), **options, **capacities)
        return search.run(fn, states=[starts[i] for i in rows], seed=4, env_ids=env_ids[rows], draws=draws[rows])

    whole = run(np.arange(B))
    assert (whole.simulations == 24).all()
    most = int(np.diff(whole.offsets).max())
    order = np.random.default_rng(0).permutation(B)
    for rows, capacities in [
        (order, {}),
        (np.arange(B), {"successors": 4 * most}),
        (np.arange(B), {"successors": 2 * most}),
        (np.arange(B), {"pool": rl.ThreadPool(3)}),
        (np.arange(5), {}),
        (np.arange(5, B), {}),
    ]:
        # (a state of the trees can have more successors than the widest start)
        capacities = dict(capacities)
        if "successors" in capacities:
            capacities["successors"] += 16
        part = run(rows, **capacities)
        part.check()
        for i, row in enumerate(rows):
            assert segments(part, i) == segments(whole, int(row)), (capacities, row)
    for row in (0, 7):
        alone = run(np.array([row]))
        assert segments(alone, 0) == segments(whole, row)


def test_searches_that_start_again_in_the_same_arrays():
    task = load("gripper", "p02")
    search = rl.TreeSearch(task, searches=4, simulations=16)
    fresh = rl.TreeSearch(task, searches=4, simulations=16)
    fn = function(task)
    starts = rows_of(task, 4)
    search.run(fn, states=starts, seed=1)
    again = search.run(fn, seed=2)
    first = fresh.run(fn, seed=2)
    for name, x in arrays_of(again).items():
        assert x.tobytes() == arrays_of(first)[name].tobytes(), name
    for name, x in search._engine._search_arrays.items():
        assert x.tobytes() == fresh._engine._search_arrays[name].tobytes(), name


def test_steps_by_hand_and_the_draws():
    task = load("gripper", "p02")
    search = rl.TreeSearch(task, searches=3, simulations=8)
    fn = function(task)
    search.reset(seed=1)
    calls = []

    def counted(batch):
        calls.append(int(batch.count[0]))
        return fn(batch)

    search.step(counted)
    partial = search.result()
    assert (partial.status == partial.RUNNING).all() and (partial.simulations == 0).all()
    assert partial.visits.sum() == 0 and search.running == 3
    steps = 1
    while search.running:
        search.step(counted)
        steps += 1
    # (a simulation that ends in the tree asks for no row)
    assert steps == 9 and calls[0] == 3 and max(calls) == 3
    result = search.result()
    assert (result.simulations == 8).all()
    # the noise of a search is a function of seed, env id and draw: by default its place in the batch and 0
    same = search.run(fn, seed=1, env_ids=np.arange(3), draws=np.zeros(3, np.int64))
    for name, x in arrays_of(result).items():
        assert x.tobytes() == arrays_of(same)[name].tobytes(), name
    other = search.run(fn, seed=1, env_ids=np.full(3, 2), draws=np.zeros(3, np.int64))
    assert segments(other, 0) == segments(other, 1) == segments(other, 2) == segments(result, 2)
    chosen = {search.run(fn, seed=1, draws=np.full(3, t)).action.tobytes() for t in range(12)}
    assert len(chosen) > 3
    quiet = search.run(fn, seed=1, noise=False)
    assert segments(quiet, 0) == segments(quiet, 1) == segments(search.run(fn, seed=77, noise=False), 0)


def test_the_labels_and_paths_of_a_result():
    task = load("blocks", "smedium")
    search = rl.TreeSearch(task, searches=2, simulations=32)
    result = search.run(function(task), seed=3)
    states = [task.initial_state] * 2
    expansion = rl.expand(task, states)
    np.testing.assert_array_equal(result.offsets, expansion.offsets)
    for b in range(2):
        row = result.offsets[b] + result.action[b]
        assert result.schema[b] == expansion.schema[row]
        assert result.binding[b].tolist() == expansion.binding[row].tolist()
    assert (result.status == result.SOLVED).all()
    paths = result.paths(32)
    for b in range(2):
        state = task.initial_state
        for t in range(paths.length[b]):
            action, successor = ordered_successors(state)[paths.index[b, t]]
            assert action.schema == paths.schema[b, t]
            state = successor
        assert paths.length[b] > 0 and state.is_goal()
    search.reset()
    with pytest.raises(ValueError, match="TreeSearch: paths .* later reset"):
        result.paths(4)


# ------------------------------------------------------------------------------------------------ suites, numbers, costs


def test_a_suite_of_two_domains_has_the_searches_of_each():
    blocks, gripper = load("blocks", "probBLOCKS-8-0"), load("gripper", "p02")
    suite = rl.TaskSuite([rl.TaskTable([blocks]), rl.TaskTable([gripper])])
    ids = np.array([1, 0, 1, 0], np.int32)
    tasks = [blocks, gripper]
    fns = [function(blocks), function(gripper)]
    seen = []

    def fn(batch):
        seen.append(batch.domain)
        return fns[batch.domain](batch)

    result = rl.TreeSearch(suite, searches=4, simulations=16).run(fn, task_ids=ids, seed=2)
    assert set(seen) == {0, 1}
    for i, t in enumerate(ids):
        alone = rl.TreeSearch(tasks[t], searches=1, simulations=16).run(fns[t], seed=2, env_ids=np.array([i]))
        assert segments(result, i) == segments(alone, 0)
        assert result.binding[i][:alone.binding.shape[1]].tolist() == alone.binding[0].tolist()
    paths = result.paths(16)
    assert paths.length.shape == (4,)


ROADS = """(define (domain roads) (:requirements :strips :action-costs) (:predicates (at ?l) (e ?a ?b))
  (:functions (total-cost))
  (:action cheap :parameters (?a ?b) :precondition (and (at ?a) (e ?a ?b))
    :effect (and (not (at ?a)) (at ?b) (increase (total-cost) 1)))
  (:action dear :parameters (?a ?b) :precondition (and (at ?a) (e ?a ?b))
    :effect (and (not (at ?a)) (at ?b) (increase (total-cost) 5))))"""


def test_a_cost_weight_subtracts_the_costs_of_the_actions():
    problem = """(define (problem p) (:domain roads) (:objects s g)
      (:init (at s) (= (total-cost) 0) (e s g)) (:goal (at g)) (:metric minimize (total-cost)))"""
    task = from_strings(ROADS, problem)

    def fn(batch):
        return np.zeros(len(batch.actions.schema), np.float32), np.zeros(len(batch.states), np.float32)

    for weight in (0.0, 0.1):
        result = rl.TreeSearch(task, searches=1, simulations=4, cost_weight=weight).run(fn, noise=False)
        np.testing.assert_allclose(result.q, [1 - weight, 1 - 5 * weight], atol=1e-6)
        assert result.visits.sum() == 4


def test_goal_masks_per_search():
    task = load("gripper", "p02")
    states = [task.initial_state] * 3
    successors = ordered_successors(task.initial_state)
    wanted = [successors[i][1] for i in (1, 2)] + [task.initial_state]
    words = rl.TaskTable([task]).words
    pos, neg = np.zeros((3, words), np.uint64), np.zeros((3, words), np.uint64)
    for i, state in enumerate(wanted):  # every atom of the state holds (the first two searches: one action away)
        pos[i, :len(state.words)] = state.words
    search = rl.TreeSearch(task, searches=3, simulations=32)
    result = search.run(function(task), states=states, goals=(pos, neg), seed=1)
    assert list(result.status) == [result.SOLVED] * 3 and result.goal_node[2] == 0 and result.action[2] == -1
    paths = result.paths(32)
    for i in (0, 1):
        state = task.initial_state
        for t in range(paths.length[i]):
            state = ordered_successors(state)[paths.index[i, t]][1]
        assert paths.length[i] > 0 and state == wanted[i]


def test_numeric_tables_and_costs_that_depend_on_the_state():
    import numeric_levels_task

    task = numeric_levels_task.task(3)
    assert rl.TaskTable([task]).numeric_words > 0
    # (rows that differ in their numeric values only are different states)
    result = check_against_reference(task, simulations=40)
    assert result.status[0] == result.SOLVED
    with pytest.raises(ValueError, match="TreeSearch: the action costs of instance 0 depend on the state"):
        rl.TreeSearch(task, searches=1, cost_weight=0.1)


# ------------------------------------------------------------------------------------------------ limits


def constant(logit=0.0, value=0.5):
    def fn(batch):
        return (np.full(len(batch.actions.schema), logit, np.float32),
                np.full(len(batch.states), value, np.float32))

    return fn


def test_starts_that_end_at_once():
    # a goal, a dead end, only no-ops, only masked actions, one action
    goal = graph([("s", "a"), ("a", "s")], goal="s")
    result = rl.TreeSearch(goal, searches=2, simulations=8).run(constant())
    assert list(result.status) == [result.SOLVED] * 2
    assert (result.action == -1).all() and (result.goal_node == 0).all() and (result.value == 0).all()
    assert result.offsets.tolist() == [0, 1, 2] and result.policy.tolist() == [0, 0]
    assert result.paths(4).length.tolist() == [0, 0]

    dead = graph([("a", "b")])
    result = rl.TreeSearch(dead, searches=1, simulations=8, dead_end_reward=-1).run(constant())
    assert result.status[0] == result.UNSOLVABLE and result.action[0] == -1 and result.value[0] == -1
    assert result.offsets.tolist() == [0, 0] and result.simulations[0] == 0

    for task, logit in ((graph([("s", "s")]), 0.0), (graph([("s", "a"), ("s", "b")]), -np.inf)):
        result = rl.TreeSearch(task, searches=1, simulations=8).run(constant(logit))
        assert result.status[0] == result.EXHAUSTED and result.action[0] == -1
        assert result.value[0] == 0.5 and (result.policy == 0).all() and result.simulations[0] == 0

    one = graph([("s", "a")])
    result = rl.TreeSearch(one, searches=1, simulations=8).run(constant())
    assert result.status[0] == result.EXHAUSTED and result.action[0] == 0 and result.policy.tolist() == [1]
    assert result.visits.tolist() == [8] and result.simulations[0] == 8


def test_a_state_whose_successors_do_not_fit_the_edges():
    task = load("gripper", "p02")
    fn = function(task)
    degree = len(ordered_successors(task.initial_state))
    result = rl.TreeSearch(task, searches=2, simulations=32, max_edges=degree - 1).run(fn)
    assert list(result.status) == [result.FAILED] * 2 and result.offsets.tolist() == [0, 0, 0]
    with pytest.raises(ValueError, match="TreeSearch: search 0: the start has more successors than max_edges"):
        result.check()
    small = rl.TreeSearch(task, searches=2, simulations=32, max_edges=3 * degree).run(fn)
    with pytest.warns(RuntimeWarning, match=f"2 of 2 searches ran out of max_edges={3 * degree} after as few as"):
        small.check()
    assert list(small.status) == [small.OUT_OF_STATES] * 2
    done = int(small.simulations[0])
    assert 0 < done < 32 and small.visits[:degree].sum() == done and (small.action >= 0).all()
    assert small.policy[:degree].sum() == pytest.approx(1)


def gripper(balls):
    names = [f"ball{i}" for i in range(balls)]
    facts = " ".join(f"(ball {b}) (at {b} rooma)" for b in names)
    problem = f"""(define (problem p) (:domain gripper-strips) (:objects left right {' '.join(names)})
      (:init (room rooma) (room roomb) (gripper left) (gripper right) (free left) (free right) (at-robby rooma) {facts})
      (:goal (and {' '.join(f'(at {b} roomb)' for b in names)})))"""
    return from_strings((PDDL / "gripper/domain.pddl").read_text(), problem)


def test_the_default_max_edges_holds_the_simulations_of_a_wide_task(monkeypatch):
    narrow, wide = gripper(2), gripper(100)
    degree = len(ordered_successors(wide.initial_state))
    assert degree == 202
    for table, ids in ((wide, None), (rl.TaskTable([narrow, wide]), [1, 0])):
        search = rl.TreeSearch(table, searches=2, simulations=32)
        assert search.max_edges == 33 * degree
        result = search.run(constant(), task_ids=ids)
        result.check()
        assert (result.simulations == 32).all()
    assert rl.TreeSearch(narrow, searches=2, simulations=32).max_edges == 1024
    # searches * max_edges stays an int32 (of a search without its arrays, which would take 100 GiB)
    monkeypatch.setattr(rl.TreeSearch._engine_class, "_setup", lambda *_: None)
    assert rl.TreeSearch(wide, searches=2**16, simulations=2**12, successors=1).max_edges == (2**31 - 1) // 2**16


def test_nodes_of_max_depth_keep_no_edges():
    task = load("gripper", "p02")
    degree = len(ordered_successors(task.initial_state))
    search = rl.TreeSearch(task, searches=2, simulations=32, max_depth=1, max_edges=degree)
    result = search.run(function(task), seed=1)
    result.check()
    assert (result.simulations == 32).all()
    a = search._engine._search_arrays
    for b in range(2):
        count = int(a["control"][b, 1])
        assert count > 1 and a["num_edges"][b, :count].tolist() == [degree, *[0] * (count - 1)]


def test_a_start_that_is_a_goal_needs_no_room_and_no_values():
    task = graph([("s", "a"), ("s", "b"), ("s", "c")], goal="s")
    for capacities in ({"max_edges": 2}, {"successors": 2}, {}):
        result = rl.TreeSearch(task, searches=3, simulations=8, **capacities).run(constant(np.nan, np.nan))
        result.check()
        assert list(result.status) == [result.SOLVED] * 3 and result.offsets.tolist() == [0, 3, 6, 9]
        assert (result.action == -1).all() and (result.value == 0).all() and (result.raw_value == 0).all()
        assert (result.policy == 0).all() and (result.visits == 0).all() and (result.goal_node == 0).all()


TOLLS = """(define (domain tolls) (:requirements :strips :action-costs) (:predicates (at ?l) (e ?a ?b))
  (:functions (total-cost) (toll ?a ?b))
  (:action go :parameters (?a ?b) :precondition (and (at ?a) (e ?a ?b))
    :effect (and (not (at ?a)) (at ?b) (increase (total-cost) (toll ?a ?b)))))"""


def test_a_negative_cost_that_pays_is_refused_where_revisits_are_masked():
    problem = """(define (problem p) (:domain tolls) (:objects s a g)
      (:init (at s) (= (total-cost) 0) (e s a) (= (toll s a) 1) (e a s) (= (toll a s) -9) (e s g) (= (toll s g) 1))
      (:goal (at g)) (:metric minimize (total-cost)))"""
    task = from_strings(TOLLS, problem)

    def run(**options):
        return rl.TreeSearch(task, searches=1, simulations=16, **options).run(constant(value=0.0), noise=False)

    result = run(cost_weight=1.0)
    assert result.status[0] == result.FAILED and (result.policy == 0).all()
    with pytest.raises(ValueError, match='TreeSearch: search 0: an action has a negative cost.*revisits="keep"'):
        result.check()
    for options in ({"cost_weight": 1.0, "revisits": "keep"}, {"cost_weight": 0.0}):
        result = run(**options)
        result.check()
        assert result.status[0] == result.SOLVED
    # (a step reward that outweighs the negative cost: no action pays)
    run(cost_weight=0.1, step_reward=-1.0).check()


@pytest.mark.parametrize("name, unit", [("float16", 2.0**-11), ("bfloat16", 2.0**-8)])
def test_values_that_differ_by_the_last_place_of_half_precision_count_as_equal(name, unit):
    dtype = np.float16 if name == "float16" else pytest.importorskip("ml_dtypes").bfloat16
    task = load("gripper", "p02")

    def run(dtype):
        def fn(batch):
            values = [0.5 + unit * (digest(*row.tolist()) % 2) for row in batch.states]
            return np.zeros(len(batch.actions.schema), np.float32), np.array(values, dtype)

        search = rl.TreeSearch(task, searches=1, simulations=32, gamma=1.0, goal_reward=0.0)
        return search.run(fn, noise=False)

    open_ = np.array([successor != task.initial_state for _, successor in ordered_successors(task.initial_state)])
    prior = (open_ / open_.sum()).astype(np.float32)
    np.testing.assert_allclose(run(dtype).policy, prior, atol=1e-6)
    assert np.abs(run(np.float32).policy - prior).max() > 0.1


def test_a_state_with_more_successors_than_a_step_holds():
    task = load("gripper", "p02")
    degree = len(ordered_successors(task.initial_state))
    result = rl.TreeSearch(task, searches=2, simulations=8, successors=degree - 1).run(function(task))
    assert list(result.status) == [result.FAILED] * 2
    with pytest.raises(ValueError, match="more than successors="):
        result.check()


@pytest.mark.parametrize("bad", [(np.nan, 0.5), (np.inf, 0.5), (0.0, np.nan), (0.0, np.inf), (0.0, -np.inf)])
def test_a_bad_logit_or_value_fails_the_search_that_got_it(bad):
    task = load("gripper", "p02")
    search = rl.TreeSearch(task, searches=3, simulations=8)

    def fn(batch):
        logits, values = constant()(batch)
        if batch.count[0] == 3:  # the second search of the batch
            offsets = batch.actions.offsets
            logits[offsets[1]:offsets[2]] = bad[0]
            values[1] = bad[1]
        return logits, values

    result = search.run(fn)
    assert result.status.tolist() == [result.EXHAUSTED, result.FAILED, result.EXHAUSTED]
    assert result.action[1] == -1 and result.goal_node[1] == -1
    with pytest.raises(ValueError, match="search 1: the function returned a logit"):
        result.check()


def test_a_function_and_arguments_that_are_refused():
    task = load("gripper", "p02")
    search = rl.TreeSearch(task, searches=2, simulations=4)
    with pytest.raises(ValueError, match="TreeSearch: the function must return"):
        search.run(lambda b: np.zeros(len(b.states), np.float32))
    with pytest.raises(ValueError, match="value must be numbers"):
        search.run(lambda b: (np.zeros(len(b.actions.schema)), np.zeros(3)))
    with pytest.raises(ValueError, match="call reset or run first"):
        rl.TreeSearch(task, searches=2).result()
    with pytest.raises(ValueError, match="env_ids must be integers"):
        search.reset(env_ids=np.zeros(3, np.int64))
    with pytest.raises(TypeError, match="seed must be an int"):
        search.reset(seed=1.5)
    for noise in (None, "no", np.ones(2, np.bool_), [True]):
        with pytest.raises(ValueError, match="mymyr: TreeSearch: noise must be one bool"):
            search.reset(noise=noise)
    with pytest.raises(ValueError, match=r"mymyr: TreeSearch: states must be \[2, words\]"):
        search.reset(states=np.zeros(2, np.uint64))
    for options, match in [
        ({"revisits": "drop"}, "revisits"),
        ({"gamma": 1.5}, "gamma"),
        ({"step_reward": 0.5}, "positive step_reward"),
        ({"cost_weight": -1}, "cost_weight"),
        ({"max_edges": 0}, "max_edges"),
        ({"max_depth": 0}, "max_depth"),
        ({"considered": 0}, "considered"),
        ({"simulations": -1}, "simulations"),
        ({"goal_reward": math.inf}, "goal_reward"),
    ]:
        with pytest.raises(ValueError, match=f"TreeSearch: .*{match}"):
            rl.TreeSearch(task, searches=1, **options)


def test_an_observation_that_does_not_fit_stops_until_the_capacities_grow():
    task = load("gripper", "p02")
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table, targets=("action",))

    def fn(batch):
        scores = batch.scores_of_targets(np.zeros(len(batch.obs.target_entity), np.float32))
        return scores, np.full(len(batch.states), 0.5, np.float32)

    want = rl.TreeSearch(table, searches=2, simulations=8, observation=encoder).run(fn, task_ids=[0, 0], seed=5)
    small = dict(encoder.capacity_bounds(table, 2, actions=True))
    small["entities"] = 1
    search = rl.TreeSearch(table, searches=2, simulations=8, observation=encoder, obs_capacities=small)
    with pytest.raises(ValueError, match="TreeSearch: an observation needs entities="):
        search.run(fn, task_ids=[0, 0], seed=5)
    search.obs_capacities = encoder.capacity_bounds(table, 2, actions=True)
    while search.running:
        search.step(fn)
    for name, x in arrays_of(search.result()).items():
        assert x.tobytes() == arrays_of(want)[name].tobytes(), name
    with pytest.raises(ValueError, match="TreeSearch: a tree search values actions"):
        rl.TreeSearch(table, searches=2, observation=encoding.FlatRelationEncoder(table, include_actions=False))


# ------------------------------------------------------------------------------------------------ rules


def test_equal_values_leave_the_prior():
    task = load("gripper", "p02")

    def fn(batch):
        logits = np.asarray(batch.actions.binding[:, 0], np.float32) / 3
        return logits, np.zeros(len(batch.states), np.float32)

    result = rl.TreeSearch(task, searches=1, simulations=16, goal_reward=0.0).run(fn)
    logits = np.asarray(rl.expand(task, [task.initial_state]).binding[:, 0], np.float64) / 3
    open_ = np.array([successor != task.initial_state for _, successor in ordered_successors(task.initial_state)])
    prior = np.where(open_, np.exp(logits), 0)
    np.testing.assert_allclose(result.policy, prior / prior.sum(), atol=1e-6)


def test_no_path_of_a_tree_has_a_state_twice():
    task = load("gripper", "p02")
    search = rl.TreeSearch(task, searches=4, simulations=128)
    result = search.run(function(task), seed=1)
    result.check()
    a = search._engine._search_arrays
    deepest = 0
    for b in range(4):
        for node in range(int(a["control"][b, 1])):
            seen, v = [], node
            while v >= 0:
                seen.append(a["states"][b, v].tobytes())
                v = int(a["parent"][b, v])
            assert len(seen) == len(set(seen))
            deepest = max(deepest, len(seen))
    assert deepest > 4


def test_exp_and_log_of_the_search():
    from mymyr._core import _rl_search

    rng = np.random.default_rng(0)
    # (where long double is double, the reference itself is off by up to an ulp)
    close = 4e-16 if np.finfo(np.longdouble).nmant > 52 else 1e-15
    x = np.concatenate([rng.uniform(-700, 700, 4000), rng.uniform(-1, 1, 4000), [0.0, -1e-300, -707.9, 708.9]])
    got = np.array([_rl_search.tree_exp(float(v)) for v in x])
    want = np.exp(np.asarray(x, np.longdouble))
    assert float(np.max(np.abs(got / want - 1))) < close
    assert _rl_search.tree_exp(-709.0) == 0 and _rl_search.tree_exp(-math.inf) == 0
    assert _rl_search.tree_exp(710.0) == math.inf
    y = np.concatenate([np.exp(rng.uniform(-700, 700, 4000)), rng.uniform(0.5, 2, 4000), [1.0, 2.0**-53, 1 - 2**-53]])
    got = np.array([_rl_search.tree_log(float(v)) for v in y])
    want = np.log(np.asarray(y, np.longdouble))
    assert float(np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-300))) < close


# ------------------------------------------------------------------------------------------------ improvement


@pytest.mark.parametrize("domain, problem", [("blocks", "smedium"), ("gripper", "p02"), ("visitall", "test_problem")])
def test_the_policy_improves_on_the_prior_under_exact_values(domain, problem):
    task = load(domain, problem)
    table = rl.TaskTable([task])
    space = datasets.state_space(task, remove_if_unsolvable=False)
    perfect = rl.RowHeuristic.perfect(table, space)
    gamma = 0.95

    def values(rows):
        d = np.asarray(perfect(np.ascontiguousarray(rows), np.zeros(len(rows), np.int32)).value, np.float64)
        return np.where(np.isfinite(d), gamma ** np.maximum(d - 1, 0), 0.0)

    starts = [s for s in rows_of(task, 40, seed=5) if not s.is_goal()]

    def open_of(state):  # an action back to the state itself has probability 0
        return np.array([successor != state for _, successor in ordered_successors(state)])

    by_degree: dict = {}
    for s in starts:
        by_degree.setdefault((len(open_of(s)), int(open_of(s).sum())), []).append(s)
    rng = np.random.default_rng(1)

    def fn(batch):
        logits = rng.normal(0, 1, len(batch.actions.schema)).astype(np.float32)
        return logits, values(batch.states).astype(np.float32)

    taken_under_noise, under_prior = [], []
    for (n, n_open), roots in by_degree.items():
        prior_logits = rng.normal(0, 1, (len(roots), n)).astype(np.float32)
        first = [True]

        def rooted(batch, prior_logits=prior_logits, first=first):
            logits, value = fn(batch)
            if first[0]:
                first[0] = False
                for p in range(int(batch.count[0])):
                    logits[batch.actions.offsets[p]:batch.actions.offsets[p + 1]] = prior_logits[p]
            return logits, value

        # as many simulations as actions of nonzero probability: each is tried once, so its value is the exact one
        search = rl.TreeSearch(table, searches=len(roots), simulations=n_open, considered=n_open, gamma=gamma)
        result = search.run(rooted, task_ids=np.zeros(len(roots), np.int32), states=roots, seed=3)
        expansion = rl.expand(table, roots, np.zeros(len(roots), np.int32), goal=True)
        exact = np.where(expansion.goal, 1.0, gamma * values(expansion.succ))
        for i, root in enumerate(roots):
            span = slice(result.offsets[i], result.offsets[i + 1])
            open_ = open_of(root)
            assert result.visits[span].tolist() == open_.astype(int).tolist()
            prior = np.where(open_, np.exp(prior_logits[i].astype(np.float64)), 0)
            prior /= prior.sum()
            np.testing.assert_allclose(result.q[span][open_], exact[span][open_], atol=1e-6)
            assert (result.policy[span] * exact[span]).sum() >= (prior * exact[span]).sum() - 1e-6
            taken_under_noise.append(exact[span][result.action[i]])
            under_prior.append((prior * exact[span]).sum())
    assert len(under_prior) > 20 and np.mean(taken_under_noise) >= np.mean(under_prior)


def tower(n):
    """(a table of n blocks that start as one tower, the state row with all of them on the table), from which there are
    n times the successors of the start."""
    domain = (PDDL / "blocks/domain.pddl").read_text()
    blocks = [f"b{i}" for i in range(n)]
    facts = " ".join(f"(on {a} {b})" for a, b in zip(blocks, blocks[1:]))
    problem = f"""(define (problem tower) (:domain blocks) (:objects {' '.join(blocks)})
      (:init (clear b0) (ontable b{n - 1}) (handempty) {facts}) (:goal (and (on b3 b0))))"""
    table = rl.TaskTable([from_strings(domain, problem)])
    state, one = table.initial_states()[[0]], np.zeros(1, np.int32)
    names = list(table.schema_names)
    for step in range(2 * (n - 1)):
        x = rl.expand(table, state, one)
        schema = names.index(("unstack", "put-down")[step % 2])
        state = x.succ[[int(np.flatnonzero(x.schema == schema)[0])]]
    return table, state


def two_counters():
    """Two instances of a numeric domain, the second of which starts just below the largest int32."""
    domain = """(define (domain counting) (:requirements :strips :numeric-fluents) (:predicates (on) (g))
      (:functions (x))
      (:action up :parameters () :precondition (on) :effect (and (increase (x) 1)))
      (:action off :parameters () :precondition (on) :effect (and (not (on))))
      (:action go :parameters () :precondition (and (on) (>= (x) 100)) :effect (and (g))))"""

    def problem(value):
        return f"(define (problem p) (:domain counting) (:init (on) (= (x) {value})) (:goal (and (g) (<= (x) 50))))"

    parsed = mymyr.Domain.from_string(domain)
    return rl.TaskTable([mymyr.Task(parsed.instantiate_string(problem(value))) for value in (0, 2**31 - 3)])


def break_arrays(arrays, zeroed, zero):
    """Makes the arrays of running searches hold no tree: all zeros, as a zero fill that lands late leaves them, or
    every node its own parent and child."""
    for name, array in arrays.items():
        if zeroed or name in ("parent", "edge_child"):
            zero(array)


@pytest.mark.parametrize("zeroed", [True, False])
def test_arrays_that_hold_no_tree_fail_the_search(zeroed):
    search = rl.TreeSearch(rl.TaskTable([load("blocks", "probBLOCKS-8-0")]), searches=3, simulations=12)
    search.reset(seed=1)
    for _ in range(3):
        search.step(constant())
    break_arrays(search._engine._search_arrays, zeroed, lambda a: a.fill(0))
    search.result().paths(8)  # ends
    for _ in range(search.simulations + 1):
        search.step(constant())
    assert search.running == 0
    result = search.result()
    assert (result.status == result.FAILED).all()
    with pytest.raises(ValueError, match="mymyr: TreeSearch: search 0: the search's arrays hold no tree"):
        result.check()


def test_the_rows_of_host_results_are_exact():
    table = rl.TaskTable([load("gripper", "p02")])
    want = rl.TreeSearch(table, searches=3, simulations=4).run(constant())
    got = rl.TreeSearch(table, searches=3, simulations=4, result_rows=1).run(constant())
    assert len(got.policy) == got.offsets[-1] > 1 and not got.truncated.any()
    assert np.array_equal(want.policy, got.policy)
    with pytest.raises(ValueError, match="mymyr: TreeSearch: result_rows"):
        rl.TreeSearch(table, result_rows=0)
