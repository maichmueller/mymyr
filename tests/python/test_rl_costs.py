"""Action costs in the environments: what every step costs, against the transitions of the instances' state spaces; the
sums of an episode; the objectives without such a cost; and actions whose cost has no value, which are no successors.

The CUDA cases run only when a GPU is made visible explicitly (conftest.py hides GPUs by default)."""

import functools

import numpy as np
import pytest

import mymyr
from conftest import TASKS, text_task
from mymyr import datasets, rl
from test_rl_episodes import BACKENDS, constructors, open_env, torch_env, walks

pytestmark = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the loki front end")


# ------------------------------------------------------------------------------------------------ the tasks


@functools.cache
def lake_domain(name, go, dry):
    """Walks between places: ``go`` has further effects of going from ?a to ?b, ``dry`` of drying the place ?a, whose
    action has the ``name`` (domains of equal actions and predicates are one domain of a suite). None for both: a
    domain without functions."""
    functions = """(:functions (toll ?a ?b - place) - number (height ?p - place) - number (load) - number
                                (level) - number (total-cost) - number)""" if go is not None else ""
    return mymyr.Domain.from_string(f"""(define (domain lake)
      (:requirements :strips :typing :negative-preconditions :conditional-effects :numeric-fluents :action-costs)
      (:types place)
      (:predicates (at ?p - place) (road ?a ?b - place) (wet ?p - place))
      {functions}
      (:action go :parameters (?a ?b - place) :precondition (and (at ?a) (road ?a ?b))
        :effect (and (at ?b) (not (at ?a)) {go or ""}))
      (:action dry-{name} :parameters (?a - place) :precondition (and (at ?a) (wet ?a))
        :effect (and (not (wet ?a)) {dry or ""})))""")


def lake_task(n, wet, name, go, dry, metric="(:metric minimize (total-cost))", **options):
    """``n`` places in a ring with chords, the places ``wet`` wet, and a goal that some walks reach."""
    pairs = [(a, (a + d) % n) for a in range(n) for d in (1, 2, n - 1)]
    init = " ".join([*(f"(road l{a} l{b})" for a, b in pairs), *(f"(wet l{a})" for a in wet)])
    if go is not None:
        init += " (= (total-cost) 0) (= (load) 0) (= (level) 1) " + " ".join([
            *(f"(= (toll l{a} l{b}) {(7 * a + 3 * b) % 11 / 10})" for a, b in pairs),
            *(f"(= (height l{a}) {a * a % 5 / 4})" for a in range(n))])
    return mymyr.Task(lake_domain(name, go, dry).instantiate_string(
        f"(define (problem p) (:domain lake) (:objects {' '.join(f'l{i}' for i in range(n))} - place)"
        f" (:init (at l0) {init})"
        f" (:goal (and (at l{n // 2}) (not (wet l{wet[-1]})))) {metric})"), **{"atoms": "dense", **options})


LAKES = {  # name: (effects of go, effects of dry, metric)
    "constants": ("(increase (total-cost) 0.1)", "(increase (total-cost) 3)"),
    "static": ("(increase (total-cost) (toll ?a ?b))", ""),
    "sum": ("(increase (total-cost) (toll ?a ?b)) (increase (total-cost) (* 2 (height ?b)))",
            "(increase (total-cost) 1) (increase (total-cost) (/ (height ?a) 3)) (increase (total-cost) 0.7)"),
    "conditional": ("(increase (total-cost) 0.3) (when (wet ?b) (increase (total-cost) (toll ?a ?b)))",
                    "(increase (total-cost) 1)"),
    "fluent": ("(increase (total-cost) (+ (height ?a) (* 0.7 (load))))", "(increase (load) 1)"),
    "metric": ("", "(increase (load) (+ 0.3 (height ?a)))", "(:metric minimize (+ (* 0.1 (load)) (level)))"),
}
GENERAL = ("conditional",)  # classical tables whose costs depend on the state: the general path
HOST_ONLY = ("conditional",)  # what the device's label step refuses
ON_HOST = ("conditional", "fluent", "metric")  # state-dependent costs: rl.action_costs of device rows waits


@functools.cache
def lakes(name):
    return rl.TaskTable([lake_task(n, wet, name, *LAKES[name]) for n, wet in ((5, [1, 3]), (9, [2, 5, 6]), (6, [4]))])


@functools.cache
def mixed():
    """One table of instances with different costs: a static function's, none (each step costs 1) and constants."""
    return rl.TaskTable([lake_task(5, [1, 3], "mixed", *LAKES["static"]), lake_task(9, [2, 5], "mixed", None, None, ""),
                         lake_task(6, [4], "mixed", *LAKES["constants"])])


@functools.cache
def suite():
    """Four domains, one of them without costs, in a mixed order of their instances."""
    tasks = [task for table in (walks(), lakes("sum"), lakes("constants"), lakes("static")) for task in table.tasks]
    return rl.TaskSuite.group([tasks[i] for i in np.random.default_rng(6).permutation(len(tasks))])


TABLES = {"unit": walks, "suite": suite, "mixed": mixed, **{name: functools.partial(lakes, name) for name in LAKES}}


# ------------------------------------------------------------------------------------------------ the costs


class Edges:
    """The transitions of the state spaces of a table's instances and what they cost."""

    def __init__(self, table):
        self.table, self.spaces = table, []
        for task in table.tasks:
            space = datasets.state_space(task, remove_if_unsolvable=False)
            assert space.unit_costs == ("costs" not in space.arrays())
            a = space.arrays()
            ids = {row.tobytes(): i for i, row in enumerate(np.ascontiguousarray(a["state_words"], np.uint64))}
            offsets = a["forward_offsets"].astype(np.int64)
            costs = a.get("costs", np.ones(int(offsets[-1])))
            self.spaces.append((ids, offsets, costs, task.words))

    def count(self, instance, row):
        ids, offsets, _, words = self.spaces[instance]
        state = ids[self._key(row, words)]
        return offsets[state + 1] - offsets[state]

    def cost(self, instance, row, action):
        ids, offsets, costs, words = self.spaces[instance]
        return costs[offsets[ids[self._key(row, words)]] + action]

    def _key(self, row, words):
        return np.concatenate([row[:words], row[self.table.words:]]).tobytes()


@functools.cache
def edges(name):
    return Edges(TABLES[name]())


def bits(x):
    return x.view(np.uint32)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("autoreset", [True, False], ids=["autoreset", "manual"])
@pytest.mark.parametrize("name", list(TABLES))
def test_steps_cost_what_the_searches_count(name, backend, autoreset):
    """Random walks, some of their actions invalid: a step costs what its transition costs in the state space of the
    instance it was made in, to the bit, and 0 without a move; an episode's cost is the sum of its steps' costs, and
    does not grow after its end."""
    if backend == "label-cuda" and name in HOST_ONLY:
        pytest.skip("label mode on a device takes no conditional effects of classical tables")
    table, n = TABLES[name](), 32
    env = open_env(backend, table, n, max_steps=12, costs=True, autoreset=autoreset)
    if backend.startswith("torch-cuda-auto"):
        assert env.env.core.fast == (name not in GENERAL)
    now, known = env.reset(), edges(name)
    assert now["episode_cost"].dtype == np.float32 and not bits(now["episode_cost"]).any()
    rng, over = np.random.default_rng(4), np.zeros(n, np.bool_)
    sums, seen = np.zeros(n, np.float32), []
    for t in range(60):
        rows, ids = env.states(), now["task_ids"]
        action = rng.integers(0, np.maximum(now["count"], 1) + (rng.random(n) < 0.1))
        moves = ~now["at_goal"] & (action < now["count"])
        for i in range(n):
            assert now["count"][i] == known.count(ids[i], rows[i])
        cost = np.array([known.cost(ids[i], rows[i], action[i]) if moves[i] else 0 for i in range(n)], np.float32) + 0
        now = env.step(action)
        np.testing.assert_array_equal(bits(now["cost"]), bits(cost), f"step {t}")
        sums = np.where(over, sums, sums + cost)
        np.testing.assert_array_equal(bits(now["final_cost"]), bits(sums), f"step {t}")
        done = now["terminated"] | now["truncated"]
        if autoreset:
            sums = np.where(done, np.float32(0), sums)
        else:
            over |= done
            if t % 20 == 19:
                now |= {k: v for k, v in env.reset_rows(over).items()}
                sums, over = np.where(over, np.float32(0), sums), np.zeros(n, np.bool_)
        np.testing.assert_array_equal(bits(now["episode_cost"]), bits(sums), f"step {t}")
        seen.append(cost)
    seen = np.stack(seen)
    assert (seen == 0).any() and len(np.unique(seen)) > (1 if name == "unit" else 2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_metric_that_falls_costs_less_than_nothing(backend):
    """With a metric over the state's fluents a step costs the change of its value, here a fluent of its own word."""
    if backend == "label-cuda":
        pytest.skip("label mode on a device takes no numeric effects")
    table = rl.TaskTable([lake_task(n, [1], "level", "(assign (level) (toll ?a ?b))", "", "(:metric minimize (level))",
                                    numeric_storage="f64") for n in (5, 8)])
    assert table.numeric_words == 1
    env = open_env(backend, table, 16, max_steps=1000, costs=True, autoreset=False)
    now, rng, seen = env.reset(), np.random.default_rng(5), []
    for _ in range(40):
        before = env.states()[:, table.words].view(np.float64)
        now = env.step(rng.integers(0, now["count"]))
        seen.append((env.states()[:, table.words].view(np.float64) - before).astype(np.float32) + 0)
        np.testing.assert_array_equal(bits(now["cost"]), bits(seen[-1]))
    seen = np.stack(seen)
    assert (seen < 0).any() and (seen > 0).any() and (seen == 0).any()


@pytest.mark.parametrize("name", list(LAKES))
def test_the_steps_of_a_plan_cost_what_the_plan_costs(name):
    from mymyr import search

    task = lakes(name).tasks[1]
    found = search.astar(task)
    assert found.solved and len(found.plan) > 3
    table = rl.TaskTable([task])
    env = rl.CpuEnvPool(table, 1, costs=True, autoreset=False)
    batch, total = env.reset(), 1.0 if name == "metric" else 0.0  # the value of the metric in the start state
    for action in found.plan:
        successors, (schema, binding) = rl.expand(table, np.asarray(batch.states)), action.label
        same = np.asarray(successors.schema) == schema
        same &= (np.asarray(successors.binding)[:, :len(binding)] == np.asarray(binding)).all(axis=1)
        batch = env.step(actions=np.flatnonzero(same))
        total += float(batch.cost[0])
    assert batch.outcome[0] == rl.Outcome.GOAL and total == pytest.approx(found.cost, abs=1e-5)


# ------------------------------------------------------------------------------------------------ without a cost


EFFECTS = {"static": "(increase (total-cost) (toll ?a ?b))",
           "conditional": "(when (wet ?b) (increase (total-cost) (toll ?a ?b)))"}


@functools.cache
def toll_table(effect):
    """Two instances of 5 and 8 places with a road between any two, and tolls for the next two places only."""
    domain = mymyr.Domain.from_string(f"""(define (domain tolls)
      (:requirements :strips :typing :conditional-effects :action-costs) (:types place)
      (:predicates (at ?p - place) (road ?a ?b - place) (wet ?p - place))
      (:functions (toll ?a ?b - place) - number (total-cost) - number)
      (:action go :parameters (?a ?b - place) :precondition (and (at ?a) (road ?a ?b))
        :effect (and (at ?b) (not (at ?a)) {EFFECTS[effect]})))""")

    def task(n):
        roads = " ".join(f"(road l{a} l{b}) (wet l{b})" for a in range(n) for b in range(n) if a != b)
        tolls = " ".join(f"(= (toll l{a} l{(a + d) % n}) {a * d % 4})" for a in range(n) for d in (1, 2))
        return mymyr.Task(domain.instantiate_string(
            f"(define (problem p) (:domain tolls) (:objects {' '.join(f'l{i}' for i in range(n + 1))} - place)"
            f" (:init (at l0) (= (total-cost) 0) {roads} {tolls}) (:goal (at l{n}))"
            " (:metric minimize (total-cost)))"), atoms="dense")

    return rl.TaskTable([task(5), task(8)])


@pytest.mark.parametrize("effect", list(EFFECTS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_an_action_without_a_cost_is_no_successor(backend, effect):
    table = toll_table(effect)
    if backend == "label-cuda" and effect == "conditional":
        pytest.skip("label mode on a device takes no conditional effects")
    env = open_env(backend, table, 16, max_steps=9)
    if backend.startswith("torch-cuda-auto"):
        assert env.env.core.fast == (effect == "static")
    now = env.reset()
    assert (now["count"] == 2).all()
    rng = np.random.default_rng(2)
    for t in range(30):
        action = rng.integers(0, 3, 16)
        now = env.step(action)
        assert (now["count"] == 2).all(), t
        np.testing.assert_array_equal(now["invalid"], action == 2)


@pytest.mark.parametrize(
    "go, metric, why",
    [
        ("(increase (level) 1)", "(:metric maximize (level))", r"\(:metric maximize \(level\)\)"),
        ("(increase (total-cost) 1)", "(:metric minimize (+ (total-cost) (level)))", "only be the whole metric"),
        ("(increase (total-cost) (- 2 3))", "(:metric minimize (total-cost))", "negative action cost in schema 'go'"),
        ("(decrease (total-cost) 1)", "(:metric minimize (total-cost))", "action 'go' decreases total-cost"),
        ("(assign (total-cost) 1)", "(:metric minimize (total-cost))", "action 'go' changes total-cost"),
        ("(scale-up (total-cost) 2)", "(:metric minimize (total-cost))", "action 'go' changes total-cost"),
    ],
)
@pytest.mark.parametrize("name, make", constructors(), ids=lambda x: x if isinstance(x, str) else "")
def test_objectives_without_step_costs_are_refused_with_costs_only(name, make, go, metric, why):
    """The error names the metric or the action."""
    table = rl.TaskTable([lake_task(5, [1], "refused", go, "", metric)])
    with pytest.raises(ValueError, match=f"^mymyr: .*{why}"):
        make(table, costs=True)
    env = make(table)
    assert not getattr(env, "costs", False)


# ------------------------------------------------------------------------------------------------ what costs change


def test_costs_change_no_path_and_no_capture():
    """The tables of the fast path stay on it with costs, and what can be captured stays so."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no visible CUDA device")
    names, fast = sorted(path.stem for path in TASKS.glob("*.txt")), 0
    for name in [*names, *TABLES]:
        table = TABLES[name]() if name in TABLES else rl.TaskTable([text_task(name)])
        with_costs, without = (torch_env("cuda", table, 2, costs=costs) for costs in (True, False))
        if name in GENERAL:
            assert not with_costs.capturable
            continue
        assert with_costs.capturable == without.capturable, name
        assert with_costs.core.fast == without.core.fast, name
        fast += with_costs.capturable
    assert fast > 10


def test_environments_without_costs_have_none():
    pool = rl.CpuEnvPool(lakes("static"), 2)
    pool.reset()
    batch = pool.step(actions=np.zeros(2, np.int64))
    assert not pool.costs and batch.cost is batch.final_cost is batch.episode_cost is None
    pool = rl.CpuEnvPool(lakes("static"), 2, costs=True)
    batch = pool.reset()
    assert pool.costs and batch.cost is batch.final_cost is None and batch.episode_cost.tolist() == [0, 0]
    env = torch_env("cpu", lakes("static"), 2)
    r = env.step()
    assert not env.costs and r.cost is r.final_cost is env.episode_cost is None and env.rollout(2).cost is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("name", ["suite", "metric"])
def test_rollouts_and_captured_graphs_stack_the_costs(device, name):
    env, rolled = (torch_env(device, TABLES[name](), 24, max_steps=7, costs=True) for _ in range(2))
    captured = None
    if device == "cuda" and name == "suite":
        captured = torch_env(device, suite(), 24, max_steps=7, costs=True).capture(10)
    for _ in range(4):
        results = [env.step() for _ in range(10)]
        outs = [rolled.rollout(10)] + ([captured.replay()] if captured is not None else [])
        for out in outs:
            for field in ("cost", "final_cost"):
                stacked = getattr(out, field)
                assert stacked.shape == (10, 24)
                for k, r in enumerate(results):
                    assert (stacked[k] == getattr(r, field)).all(), (field, k)
        assert (env.episode_cost == rolled.episode_cost).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_costs_in_jax_need_no_labels(device):
    """``labels=False`` drops labels that the costs are computed from: they stay the same."""
    first, second = (open_env(f"jax-{device}{'-auto' * (device == 'cuda')}", suite(), 16, max_steps=6, costs=True,
                              labels=labels) for labels in (True, False))
    a, b = first.reset(), second.reset()
    rng = np.random.default_rng(1)
    for _ in range(20):
        action = rng.integers(0, a["count"] + 1)
        a, b = first.step(action), second.step(action)
        for field in a:
            if a[field] is not None:
                np.testing.assert_array_equal(a[field], b[field], field)
        assert a["cost"].any()


# ------------------------------------------------------------------------------------------------ Gymnasium, TorchRL


@pytest.mark.parametrize("mode", ["same_step", "next_step"])
def test_gymnasium_infos_hold_the_costs(mode):
    pytest.importorskip("gymnasium")
    from mymyr.rl import gym as mg

    n = 6
    env = mg.VectorEnv(lakes("sum"), n, max_steps=8, autoreset_mode=mode, costs=True)
    _, info = env.reset(seed=4)
    assert not info["cost"].any() and not info["episode_cost"].any()
    sums, pending = np.zeros(n, np.float32), np.zeros(n, np.bool_)
    rng = np.random.default_rng(8)
    ended = 0
    for _ in range(100):
        _, _, terminated, truncated, info = env.step(rng.integers(0, info["num_actions"] + 1))
        assert info["cost"].dtype == info["episode_cost"].dtype == np.float32 and info["_cost"].all()
        assert not info["cost"][pending].any()
        sums = np.where(pending, np.float32(0), sums + info["cost"])
        done = terminated | truncated
        if mode == "same_step":
            if done.any():
                assert np.array_equal(info["final_info"]["episode_cost"], np.where(done, sums, 0))
            sums[done] = 0
        else:
            pending = done
        assert np.array_equal(info["episode_cost"], sums)
        ended += int(done.sum())
    assert ended > 20
    env.close()
    single = mg.Env(lakes("constants"), max_steps=8, costs=True)
    _, info = single.reset(seed=4, options={"task_id": 1})
    assert info["cost"] == info["episode_cost"] == 0 and isinstance(info["episode_cost"], float)
    _, _, _, _, info = single.step(0)
    assert info["cost"] == info["episode_cost"] == np.float32(0.1) and isinstance(info["cost"], float)
    _, _, _, _, info = single.step(single.max_actions)  # no such action
    assert info["cost"] == 0 and info["episode_cost"] == np.float32(0.1)
    plain = mg.Env(lakes("constants"), max_steps=8)
    _, info = plain.reset(seed=4)
    assert not {"cost", "episode_cost"} & (info.keys() | plain.step(0)[-1].keys())


@pytest.mark.needs_gil
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torchrl_tensordicts_hold_the_costs(device):
    """A rollout's ``next`` has each step's cost and the episode's cost up to it; a reset starts with none."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchrl")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no visible CUDA device")
    from mymyr.rl.torch import PlanningEnv

    n, steps = 8, 80
    env = PlanningEnv(lakes("sum"), n, device=device, max_steps=8, max_actions=4, costs=True)
    td = env.rollout(steps, break_when_any_done=False).cpu()
    now, after = td, td["next"]
    assert after["cost"].dtype == after["episode_cost"].dtype == now["episode_cost"].dtype == torch.float32
    assert after["cost"].any() and after["cost"].shape == (n, steps)
    done, sums = after["done"].squeeze(-1), torch.zeros(n)
    for t in range(steps):
        assert torch.equal(now["episode_cost"][:, t], sums)
        sums = sums + after["cost"][:, t]
        assert torch.equal(after["episode_cost"][:, t], sums)
        sums = torch.where(done[:, t], 0, sums)
    assert done.any()
    env.close()
    env = PlanningEnv(lakes("sum"), n, device=device, max_steps=8, max_actions=4)
    assert "cost" not in env.rollout(2)["next"].keys()
    env.close()
