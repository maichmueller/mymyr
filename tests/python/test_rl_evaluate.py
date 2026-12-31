"""mymyr.rl.evaluate, mymyr.rl.torch.evaluate and mymyr.rl.jax.evaluate: every pair (instance, episode) once, against a
plain Python loop over ``task.successors`` with the same deterministic policy.

The CUDA cases run only when a GPU is made visible explicitly (conftest.py hides GPUs by default)."""

import contextlib
import functools
import pathlib
import pickle

import numpy as np
import pytest

import mymyr
from mymyr import rl, search
import numeric_levels_task

pytestmark = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the loki front end")

ROOT = pathlib.Path(__file__).resolve().parents[2]
PDDL = ROOT / "tests/data/pddl"
BACKENDS = ["numpy", "torch-cpu", "torch-cuda", "jax-cpu", "jax-cuda"]
MASK = 0xFFFFFFFF
CAPACITIES = dict(entities=1 << 12, args=1 << 14, targets=1 << 10)


# ------------------------------------------------------------------------------------------------ the tasks


@functools.cache
def walk_domain():
    return mymyr.Domain.from_string("""(define (domain walk) (:requirements :strips)
      (:predicates (at ?x) (road ?x ?y))
      (:action go :parameters (?x ?y) :precondition (and (at ?x) (road ?x ?y)) :effect (and (at ?y) (not (at ?x)))))""")


def walk_task(places, roads, goal):
    init = " ".join(["(at l0)", *(f"(road l{a} l{b})" for a, b in roads)])
    return mymyr.Task(walk_domain().instantiate_string(
        f"(define (problem p) (:domain walk) (:objects {' '.join(f'l{i}' for i in range(places))}) (:init {init})"
        f" (:goal (at l{goal})))"), atoms="dense")


def ring(n):
    return [(i, (i + 1) % n) for i in range(n)] + [((i + 1) % n, i) for i in range(n)]


@functools.cache
def walks():
    """Instance 0 starts in its goal, 1 in a dead end; 2 to 4 are rings with chords, one with a place nothing leaves."""
    return rl.TaskTable([walk_task(3, ring(3), 0), walk_task(2, [], 1), walk_task(7, [*ring(6), (2, 6), (3, 6)], 5),
                         walk_task(5, [*ring(4), (3, 4)], 2), walk_task(9, [*ring(9), (1, 4), (4, 7)], 6)])


@functools.cache
def blocks_table():
    return rl.TaskTable([mymyr.Task.from_pddl(PDDL / "blocks/domain.pddl", PDDL / f"blocks/{p}.pddl", atoms="dense")
                         for p in ("smedium", "probBLOCKS-8-0")])


@functools.cache
def suite():
    return rl.TaskSuite([walks(), blocks_table()])


@functools.cache
def numeric():
    """Bounded counters with numeric preconditions and state-dependent action costs."""
    return rl.TaskTable.from_pddl(PDDL / "counters/domain.pddl",
                                  [PDDL / f"counters/{p}.pddl" for p in ("p01", "p02", "p03-half")])


@functools.cache
def priced_domain():
    return mymyr.Domain.from_string("""(define (domain priced) (:requirements :strips :action-costs)
      (:predicates (at ?x) (road ?x ?y)) (:functions (total-cost) (len ?x ?y))
      (:action go :parameters (?x ?y) :precondition (and (at ?x) (road ?x ?y))
        :effect (and (at ?y) (not (at ?x)) (increase (total-cost) (len ?x ?y)))))""")


def priced_task(places, roads, goal, start):
    """A walk whose roads are ``(from, to, cost)``, with total-cost ``start`` in the initial state."""
    init = " ".join(f"(road l{a} l{b}) (= (len l{a} l{b}) {c})" for a, b, c in roads)
    return mymyr.Task(priced_domain().instantiate_string(
        f"(define (problem p) (:domain priced) (:objects {' '.join(f'l{i}' for i in range(places))})"
        f" (:init (= (total-cost) {start}) (at l0) {init}) (:goal (at l{goal})) (:metric minimize (total-cost)))"),
        atoms="dense")


@functools.cache
def priced():
    """Two solvable lines and one instance whose goal no road reaches."""
    return rl.TaskTable([priced_task(4, [(0, 1, 2), (1, 2, 5), (2, 3, 3)], 3, 5),
                         priced_task(3, [(0, 1, 4), (1, 2, 1)], 2, 7),
                         priced_task(3, [(0, 1, 6), (1, 0, 2)], 2, 1)])


@functools.cache
def metric_domain():
    return mymyr.Domain.from_string("""(define (domain measured)
      (:requirements :strips :typing :negative-preconditions :numeric-fluents)
      (:types v) (:predicates (done ?x - v)) (:functions (x) (y))
      (:action a :parameters (?v - v) :precondition (not (done ?v)) :effect (and (done ?v) (increase (x) 3)))
      (:action b :parameters (?v - v) :precondition (not (done ?v)) :effect (and (done ?v) (decrease (y) 2))))""")


def metric_task(metric):
    """Three things to do, under a metric over the numeric fluents that is not 0 at the start."""
    return mymyr.Task(metric_domain().instantiate_string(
        "(define (problem p) (:domain measured) (:objects v0 v1 v2 - v) (:init (= (x) 7) (= (y) 100))"
        f" (:goal (and (done v0) (done v1) (done v2))) (:metric minimize {metric}))"), atoms="dense")


def empty_cost(task):
    """The objective's value in the initial state: what the empty plan costs."""
    return search.validate_plan(task, []).cost


# ------------------------------------------------------------------------------------------------ the policy


def hashed(halves):
    """The sum of the 32-bit halves of the state words, mixed."""
    return ((sum(halves) & MASK) * 40503) >> 7


def numpy_choice(states, count):
    x = ((states & np.uint64(MASK)) + (states >> np.uint64(32))).sum(1) & np.uint64(MASK)
    return (((x * np.uint64(40503)) >> np.uint64(7)) % np.maximum(count, 1).astype(np.uint64)).astype(np.int64)


def torch_choice(states, count):
    x = ((states & MASK) + ((states >> 32) & MASK)).sum(1) & MASK
    return ((x * 40503) >> 7) % count.clamp(min=1)


def jax_choice(states, count):
    import jax.numpy as jnp

    x = states.sum(1, dtype=jnp.uint32)
    # (x * 40503) >> 7 has 41 bits: high * 2^9 + (low >> 7), with the product split at bit 16
    part = (x & 0xFFFF) * 40503
    low, high = part & 0xFFFF, (x >> 16) * 40503 + (part >> 16)
    return ((high % count) * (512 % count) + (low >> 7)) % count


def backend_of(name):
    """(evaluate, policy, options) of a backend; skips without its framework or device."""
    framework, _, device = name.partition("-")
    if framework == "numpy":
        return rl.evaluate, lambda pool, obs: numpy_choice(obs.states, obs.count), {}
    if framework == "torch":
        torch = pytest.importorskip("torch")
        rt = pytest.importorskip("mymyr.rl.torch")
        if device == "cuda" and not (torch.cuda.is_available()
                                     and pytest.importorskip("mymyr.cuda", exc_type=ImportError).available()):
            pytest.skip("no visible CUDA device")
        return rt.evaluate, lambda env, obs: torch_choice(obs.states, obs.count), dict(device=device)
    jax = pytest.importorskip("jax")
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without XLA FFI headers")
    if device == "cuda" and jax.default_backend() == "cpu":
        pytest.skip("no visible CUDA device for JAX (set JAX_PLATFORMS)")
    rj = pytest.importorskip("mymyr.rl.jax")
    return rj.evaluate, lambda obs, key: jax_choice(obs.states, obs.count).astype("int32"), dict(device=device)


def run(name, table, **options):
    evaluate, policy, own = backend_of(name)
    return evaluate(table, policy, **own, **options)


# ------------------------------------------------------------------------------------------------ the plain loop


def plain(table, max_steps, choose=hashed):
    """Per instance: outcome, steps and the plan of the deterministic policy, by ``task.successors``."""
    limits = np.broadcast_to(np.asarray(max_steps), (len(table),))
    out = []
    for task, limit in zip(table.tasks, limits):
        state, plan = task.initial_state, []
        outcome = rl.Outcome.GOAL if task.is_goal(state) else None
        while outcome is None:
            successors = task.successors(state)
            if not successors:
                outcome = rl.Outcome.DEAD_END
                break
            row = np.asarray(task.encode([state], framework="numpy"), np.uint64).reshape(-1)
            halves = [int(w) & MASK for w in row] + [int(w) >> 32 for w in row]
            action, state = successors[choose(halves) % len(successors)]
            plan.append(action)
            if task.is_goal(state):
                outcome = rl.Outcome.GOAL
            elif not task.successors(state):
                outcome = rl.Outcome.DEAD_END
            elif len(plan) == limit:
                outcome = rl.Outcome.STEP_LIMIT
        out.append((outcome, len(plan), plan))
    return out


def check(result, table, max_steps, episodes):
    expected = plain(table, max_steps)
    assert result.outcome.shape == result.steps.shape == (len(table), episodes)
    assert result.outcome.dtype == np.uint8 and result.steps.dtype == np.int32
    assert result.returns.dtype == result.cost.dtype == np.float32
    for i, (outcome, steps, plan) in enumerate(expected):
        for e in range(episodes):
            assert (result.outcome[i, e], result.steps[i, e]) == (outcome, steps), (i, e)
            assert [str(a) for a in result.plan(i, e)] == [str(a) for a in plan], (i, e)
            assert result.returns[i, e] == (1.0 if outcome == rl.Outcome.GOAL and steps else 0.0)
            start = empty_cost(table.tasks[i])
            assert result.initial_cost[i] == start
            assert result.cost[i, e] == np.float32(search.validate_plan(table.tasks[i], plan).cost - start)
    result.validate()
    assert result.env_steps == episodes * sum(s for _, s, _ in expected)
    assert result.coverage == np.mean([o == rl.Outcome.GOAL for o, _, _ in expected])
    np.testing.assert_array_equal(result.solved, [o == rl.Outcome.GOAL for o, _, _ in expected])


def same(a, b):
    for name in ("outcome", "steps", "returns", "cost"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    for i in range(a.num_instances):
        for e in range(a.episodes):
            assert [str(x) for x in a.plan(i, e)] == [str(x) for x in b.plan(i, e)]


# ------------------------------------------------------------------------------------------------ the tests


@pytest.mark.parametrize("backend", BACKENDS)
def test_against_a_plain_loop_and_independent_of_the_environments(backend):
    table, limits = walks(), [3, 3, 9, 5, 30]
    reference = run(backend, table, max_steps=limits, episodes=3)
    check(reference, table, limits, 3)
    assert {int(o) for o in reference.outcome[:, 0]} >= {rl.Outcome.GOAL, rl.Outcome.DEAD_END}
    assert reference.outcome[0, 0] == rl.Outcome.GOAL and reference.plan(0) == []
    others = [dict(num_envs=1), dict(num_envs=4), dict(num_envs=40)]
    if backend != "numpy":
        others += [dict(num_envs=2, chunk=1), dict(num_envs=2, chunk=7)]
    for options in others:
        same(reference, run(backend, table, max_steps=limits, episodes=3, **options))


@pytest.mark.parametrize("backend", BACKENDS)
def test_suites(backend):
    table = suite()
    check(run(backend, table, max_steps=12, num_envs=3), table, 12, 1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_numeric_tasks(backend):
    table = numeric()
    result = run(backend, table, max_steps=10, num_envs=2, episodes=2)
    check(result, table, 10, 2)
    assert (result.cost != result.steps).any()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("actions", ["index", "label"])
def test_numeric_goals_dead_ends_and_limits(backend, actions):
    """Numeric goals, states without an applicable action and step limits, with fewer environments than episodes."""
    evaluate, _, own = backend_of(backend)
    table = numeric_levels_task.gauges()
    if actions == "label":
        result = evaluate(table, label_policy(backend, table), max_steps=3, actions="label", num_envs=2, episodes=3,
                          **own)
    else:
        result = run(backend, table, max_steps=3, num_envs=2, episodes=3)
    check(result, table, 3, 3)
    assert {int(o) for o in result.outcome[:, 0]} == {rl.Outcome.GOAL, rl.Outcome.DEAD_END, rl.Outcome.STEP_LIMIT}
    levels = numeric_levels_task.table()
    if actions == "index":
        check(run(backend, levels, max_steps=20, num_envs=2), levels, 20, 1)


def counting_task(armed=True):
    """An i32 task whose action ``add``, applicable once ``armed``, leaves int32; ``arm`` and ``stay`` set an atom."""
    domain = mymyr.Domain.from_string("""(define (domain counting) (:requirements :strips :numeric-fluents)
      (:predicates (armed) (idle)) (:functions (f))
      (:action add :parameters () :precondition (armed) :effect (increase (f) 1000))
      (:action arm :parameters () :precondition () :effect (armed))
      (:action stay :parameters () :precondition () :effect (idle)))""")
    return mymyr.Task(domain.instantiate_string(
        f"(define (problem p) (:domain counting) (:init {'(armed)' if armed else ''} (= (f) 2147483000))"
        " (:goal (>= (f) 2147483647)))"), numeric_storage="i32")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("actions", ["index", "label"])
def test_a_value_past_int32_is_raised(backend, actions):
    """A successor value that is not an int32 raises on every backend, also where a device's step only marks it: the
    policy arms (index 0; in label mode schema 1), and then `add` is among the successors."""
    evaluate, _, own = backend_of(backend)
    table = rl.TaskTable([counting_task(armed=False)])
    L = table.label_width
    if backend.startswith("jax"):
        import jax.numpy as xp
    else:
        xp = np
    if backend.startswith("torch"):
        def policy(env, obs):
            zero = obs.count.new_zeros(obs.count.shape).int()
            return zero.long() if actions == "index" else (zero + 1, zero[:, None].repeat(1, L))
    else:
        def policy(*args):
            obs = args[1] if backend == "numpy" else args[0]
            zero = xp.zeros(obs.count.shape, xp.int32)
            return zero if actions == "index" else (zero + 1, xp.zeros((obs.count.shape[0], L), xp.int32))
    # XLA has its own error type for one of its CPU calls
    error = (OverflowError, RuntimeError) if backend == "jax-cpu" else OverflowError
    with pytest.raises(error, match="not an int32"):
        evaluate(table, policy, max_steps=4, actions=actions, **own)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_an_evaluator_runs_on_after_a_value_past_int32(platform):
    _, _, own = backend_of(f"jax-{platform}")
    import jax.numpy as jnp
    from mymyr.rl.jax import Evaluator

    evaluator = Evaluator(rl.TaskTable([counting_task(armed=False)]),
                          lambda action, obs, key: jnp.full(obs.count.shape, action), max_steps=4, **own)
    error = (OverflowError, RuntimeError) if platform == "cpu" else OverflowError
    for _ in range(2):
        with pytest.raises(error, match="not an int32"):
            evaluator(jnp.int32(0))  # arms, and then `add` is among the successors
        assert evaluator(jnp.int32(1)).steps.tolist() == [[4]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_action_costs_with_a_start_value(backend):
    table = priced()
    result = run(backend, table, max_steps=6, num_envs=2)
    check(result, table, 6, 1)
    np.testing.assert_array_equal(result.initial_cost, [5, 7, 1])
    np.testing.assert_array_equal(result.cost[:, 0], [10, 5, 24])
    np.testing.assert_array_equal(result.steps[:, 0], [3, 2, 6])
    # the references are what the searches report, start value included
    best = [search.astar(table.tasks[i]).cost for i in (0, 1)]
    assert best == [15, 12]
    np.testing.assert_allclose(result.score(best + [np.nan]), [1, 1, 0])
    np.testing.assert_allclose(result.score([12, 6, np.nan]), [12 / 15, 0.5, 0])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("metric", ["(x)", "(+ (x) (y))", "(/ (x) (y))"])
def test_state_metrics_with_a_start_value(backend, metric):
    task = metric_task(metric)
    result = run(backend, task, max_steps=5)
    check(result, rl.TaskTable([task]), 5, 1)
    assert result.coverage == 1 and result.initial_cost[0] != 0
    plan_cost = search.validate_plan(task, result.plan(0)).cost
    np.testing.assert_allclose(result.score([plan_cost / 2]), [0.5])
    np.testing.assert_array_equal(result.score([plan_cost]), [1.0])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("price", ["0.1", "1234.567"])
def test_long_episodes_with_fractional_costs(backend, price):
    n = 3000
    task = priced_task(n + 1, [(i, i + 1, price) for i in range(n)], n, 0)
    result = run(backend, task, max_steps=n + 1, **({} if backend == "numpy" else dict(chunk=256)))
    assert result.steps[0, 0] == n
    result.validate()
    exact = search.validate_plan(task, result.plan(0)).cost
    np.testing.assert_allclose(result.cost[0, 0], exact, rtol=1e-6)
    np.testing.assert_array_equal(result.score([exact]), [1.0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_encoders_of_other_tables_are_refused(backend):
    from mymyr import encoding

    evaluate, policy, own = backend_of(backend)
    a, b = walk_task(4, ring(4), 2), walk_task(4, ring(4), 3)
    table, other = rl.TaskTable([a, b]), rl.TaskTable([b, a])
    if backend != "numpy":
        own = own | dict(obs_capacities=CAPACITIES)
    for observed, encoder, error, message in [
        (table, encoding.FlatRelationEncoder(other), ValueError, "another table"),
        (table, encoding.FlatTransitionEncoder(table), TypeError, "FlatRelationEncoder"),
        (suite(), encoding.FlatRelationEncoder(blocks_table()), ValueError, "needs 2 encoders"),
    ]:
        with pytest.raises(error, match=f"mymyr: .*{message}"):
            evaluate(observed, policy, max_steps=3, observation=encoder, **own)
    with pytest.raises(ValueError, match="mymyr: .*include_actions"):
        evaluate(table, policy, max_steps=3, observation=encoding.FlatRelationEncoder(table, include_actions=False),
                 obs_actions=True, **own)


@pytest.mark.parametrize("backend", BACKENDS)
def test_action_columns_of_a_suite(backend):
    from mymyr import encoding

    evaluate, policy, own = backend_of(backend)
    table = suite()
    if backend != "numpy":
        own = own | dict(obs_capacities=CAPACITIES)
    seen = []

    def watched(*args):
        obs = args[0] if backend.startswith("jax") else args[1]
        rows = [rows for rows in obs.actions if rows is not None]
        seen.append(all(r.succ_hash is not None and r.noop is not None for r in rows) and bool(rows))
        return policy(*args)

    evaluate(table, watched, max_steps=3, observation=encoding.SuiteEncoder(table, targets=("action",)),
             obs_actions=True, **own)
    assert seen and all(seen)


def visited_policy(backend, seen):
    """A policy that reads ``action_visited``; ``seen(obs)`` is called with the observations of a host loop."""
    def of(obs):
        batches = obs.action_visited if isinstance(obs.action_visited, tuple) else (obs.action_visited,)
        return [b for b in batches if b is not None]

    if backend.startswith("jax"):
        return lambda obs, key: ((jax_choice(obs.states, obs.count).astype("uint32")
                                  + sum(b.sum(dtype="uint32") for b in of(obs))) % obs.count).astype("int32")

    def policy(env, obs):
        seen(obs)
        total = sum(int(b.sum()) for b in of(obs))
        if backend == "numpy":
            return (numpy_choice(obs.states, obs.count) + total) % obs.count.astype(np.int64)
        return (torch_choice(obs.states, obs.count) + total) % obs.count

    return policy


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("over", ["table", "suite"])
def test_visited_actions(backend, over):
    from mymyr import encoding

    evaluate, _, own = backend_of(backend)
    task = walk_task(7, ring(6), 6)  # the goal is unreachable
    table = rl.TaskTable([task])
    if over == "suite":
        table = rl.TaskSuite([table, blocks_table()])
        encoder = encoding.SuiteEncoder(table, targets=("action",))
        limits = [12, 6, 6]
    else:
        encoder = encoding.FlatRelationEncoder(table, targets=("action",))
        limits = 12
    options = dict(max_steps=limits, num_envs=1, observation=encoder, obs_actions=True, track_visited=True)
    history, hits = {task.initial_state}, []

    def against_the_history(obs):
        if int(obs.task_ids[0]) != 0:
            return
        words = np.asarray(obs.states if backend == "numpy" else obs.states.cpu().numpy()).view(np.uint64)
        state = rl.decode(task, words)[0]
        history.add(state)
        batch, visited = obs.encoding, obs.action_visited
        if over == "suite":
            batch, visited = batch.batches[0], visited[0]
        columns = batch.as_dict("numpy")
        successors = task.successors(state)
        want = [columns["entity_role"][t] == 4 and successors[columns["entity_ref"][t]][1] in history
                for t in columns["target_entity"]]
        assert list(np.asarray(visited if backend == "numpy" else visited.cpu())[:len(want)]) == want
        hits.append(sum(want))

    reference_options = dict(options)
    if backend != "numpy":
        options["obs_capacities"] = CAPACITIES
        own = dict(own)
    result = evaluate(table, visited_policy(backend, against_the_history if not backend.startswith("torch") or
                                            own["device"] == "cpu" else lambda obs: None), **options, **own)
    result.validate()
    if backend == "numpy":
        assert sum(hits) > 0
    else:
        same(result, rl.evaluate(table, visited_policy("numpy", lambda obs: None), **reference_options))


@pytest.mark.parametrize("backend", BACKENDS)
def test_external_inputs(backend):
    from mymyr import encoding

    evaluate, _, own = backend_of(backend)
    table = walks()
    spec = encoding.EncodingSpec()
    events = spec.input.rows("events", keep_last=2)
    spec.entities("moment", events, fields={"dt": events.field("dt")})
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    count, dt = np.array([1, 2], np.int32), np.arange(4, dtype=np.int32).reshape(2, 2)
    seen = []

    if backend.startswith("jax"):
        import jax.numpy as jnp

        arrays = {"count": jnp.asarray(count), "dt": jnp.asarray(dt)}
        given = dict(obs_inputs={events: rl.ExternalInput()}, inputs={events: arrays})

        def policy(obs, key):
            seen.append("events" in obs.inputs)
            return jax_choice(obs.states, obs.count).astype(jnp.int32)
    else:
        if backend == "numpy":
            arrays, choose = {"count": count, "dt": dt}, numpy_choice
        else:
            import torch

            arrays = {"count": torch.tensor(count, device=own["device"]), "dt": torch.tensor(dt, device=own["device"])}
            choose = torch_choice
        given = dict(obs_inputs={events: rl.ExternalInput(arrays)})

        def policy(env, obs):
            seen.append("events" in obs.inputs)
            return choose(obs.states, obs.count)

    if backend != "numpy":
        given["obs_capacities"] = dict(CAPACITIES, collections={"moment": 16})
    result = evaluate(table, policy, max_steps=9, num_envs=2, observation=encoder, **given, **own)
    check(result, table, 9, 1)
    assert seen and all(seen)


@pytest.mark.parametrize("backend", BACKENDS)
def test_episodes_of_different_lengths_are_not_favoured_by_their_length(backend):
    # instance 0 is solved in one step, instance 1 walks a ring without its goal for 40
    table = rl.TaskTable([walk_task(2, [(0, 1)], 1), walk_task(7, ring(6), 6)])
    result = run(backend, table, max_steps=40, episodes=4, num_envs=2)
    check(result, table, 40, 4)
    assert result.coverage == 0.5
    # the biased way: restart finished environments and stop after as many finished episodes as there are pairs
    pool = rl.CpuEnvPool(table, 2, max_steps=40, sampler=None)
    batch, outcomes = pool.reset(None, [0, 1]), []
    while len(outcomes) < 8:
        batch = pool.step(None, numpy_choice(np.asarray(batch.states), np.asarray(batch.count)))
        outcomes += [int(o) for o in np.asarray(batch.outcome) if o]
    assert outcomes[:8] == [rl.Outcome.GOAL] * 8


def test_every_backend_gives_one_result():
    table, results, random = suite(), [], []
    for name in BACKENDS:
        try:
            evaluate, _, own = backend_of(name)
        except pytest.skip.Exception:
            continue
        results.append(run(name, table, max_steps=15, episodes=2))
        random.append(evaluate(table, None, max_steps=15, episodes=2, num_envs=4, seed=7, **own))
    for other, drawn in zip(results[1:], random[1:]):
        same(results[0], other)
        same(random[0], drawn)


@pytest.mark.parametrize("backend", BACKENDS)
def test_extras_random_policy_and_the_arguments(backend):
    evaluate, policy, own = backend_of(backend)
    table = walks()
    if backend.startswith("jax"):
        extra = lambda obs, key: (policy(obs, key), {"value": obs.count})  # noqa: E731
    else:
        extra = lambda env, obs: (policy(env, obs), {"value": obs.count})  # noqa: E731
    same(evaluate(table, extra, max_steps=8, **own), evaluate(table, policy, max_steps=8, **own))
    random = evaluate(table, None, max_steps=8, episodes=3, seed=3, **own)
    random.validate()
    same(random, evaluate(table, None, max_steps=8, episodes=3, seed=3, **own))
    single = evaluate(table.tasks[2], policy, max_steps=50, **own)
    assert single.outcome.shape == (1, 1)
    single.validate()
    for options, message in [(dict(max_steps=None), "max_steps"), (dict(max_steps=0), "max_steps"),
                             (dict(max_steps=4, episodes=0), "episodes"), (dict(max_steps=4, num_envs=0), "num_envs"),
                             (dict(max_steps=4, autoreset=True), "autoreset"),
                             (dict(max_steps=4, sampler=None), "sampler")]:
        with pytest.raises(ValueError, match=f"mymyr: .*{message}"):
            evaluate(table, policy, **options, **own)
    if backend != "numpy":
        with pytest.raises(ValueError, match="mymyr: .*chunk"):
            evaluate(table, policy, max_steps=4, chunk=0, **own)


@pytest.mark.parametrize("backend", BACKENDS)
def test_encoded_observations(backend):
    from mymyr import encoding

    evaluate, _, own = backend_of(backend)
    table = blocks_table()
    encoder = encoding.FlatRelationEncoder(table, targets=("action",))
    options = dict(max_steps=6, observation=encoder, obs_actions=True, num_envs=2, **own)
    if not backend.startswith("numpy"):
        options["obs_capacities"] = CAPACITIES
    seen = []
    if backend.startswith("jax"):
        import jax.numpy as jnp

        def policy(obs, key):
            seen.append(obs.encoding.relation_args.shape)
            return jax_choice(obs.states, obs.count).astype(jnp.int32)
    else:
        def policy(env, obs):
            seen.append(int(obs.encoding.target_offsets[-1]))
            if backend == "numpy":
                return numpy_choice(obs.states, obs.count)
            return torch_choice(obs.states, obs.count)

    result = evaluate(table, policy, episodes=2, **options)
    check(result, table, 6, 2)
    if backend.startswith("jax"):
        assert len(seen) == 1, "the chunk is compiled once"
    else:
        assert seen and all(seen)
    if backend != "numpy":
        with pytest.raises(ValueError, match="mymyr: .*obs_capacities"):
            evaluate(table, policy, **(options | dict(obs_capacities=dict(entities=4, args=4, targets=4))))
    if backend.startswith("jax"):
        with pytest.raises(ValueError, match="mymyr: .*obs_capacities"):
            evaluate(table, policy, **{k: v for k, v in options.items() if k != "obs_capacities"})


def test_numpy_refusals():
    for name in ("obs_capacities", "framework", "words"):
        with pytest.raises(ValueError, match=f"mymyr: .*{name}"):
            rl.evaluate(walks(), None, max_steps=4, **{name: 1})
    with pytest.raises(ValueError, match="mymyr: .*observation encoder"):
        rl.evaluate(walks(), None, max_steps=4, obs_actions=True)
    with pytest.raises(ValueError, match="mymyr: .*actions must be"):
        rl.evaluate(walks(), lambda pool, obs: np.zeros(1, np.int64), max_steps=4)


def test_numpy_input_providers_and_goal_masks():
    from mymyr import encoding

    table = walks()
    encoder = encoding.FlatRelationEncoder(table, goal_derivations=("satisfied", "unsatisfied", "added_satisfied"))
    seen = []

    def policy(pool, obs):
        seen.append((obs.inputs, obs.goal_pos.shape))
        return numpy_choice(obs.states, obs.count)

    result = rl.evaluate(table, policy, max_steps=9, observation=encoder, goals=True, num_envs=2)
    check(result, table, 9, 1)
    assert seen[0][0] and seen[0][1] == (2, table.words)


def label_policy(backend, table):
    """The policy of ``backend_of`` as labels: the action of an expansion that the state words choose."""
    framework = backend.partition("-")[0]
    if framework == "numpy":
        def policy(pool, obs):
            expansion = rl.expand(table, obs.states, obs.task_ids)
            count = np.diff(expansion.offsets)
            if not len(expansion.schema):  # (only finished environments are left)
                return np.full(len(count), -1, np.int32), np.full((len(count), table.label_width), -1, np.int32)
            row = np.minimum(expansion.offsets[:-1] + numpy_choice(obs.states, count), len(expansion.schema) - 1)
            return expansion.schema[row], expansion.binding[row]
    elif framework == "torch":
        def policy(env, obs):
            expansion = rl.expand(env.table, obs.states, obs.task_ids)
            offsets = expansion.offsets.to(obs.count.dtype).long()
            if not len(expansion.schema):
                schema = obs.count.new_full((len(obs.count),), -1).int()
                return schema, schema[:, None].expand(-1, env.table.label_width).contiguous()
            row = offsets[:-1] + torch_choice(obs.states, offsets.diff())
            row = row.clamp(max=len(expansion.schema) - 1)
            return expansion.schema[row], expansion.binding[row]
    else:
        def policy(obs, key):
            import jax.numpy as jnp
            from mymyr.rl import jax as rj

            expansion = rj.expand(table, obs.states, 64, obs.task_ids, capacity=1024)
            rows = jnp.arange(obs.states.shape[0])
            chosen = jax_choice(obs.states, jnp.maximum(expansion.count, 1)).astype("int32")
            return expansion.schema[rows, chosen], expansion.binding[rows, chosen]
    return policy


@pytest.mark.parametrize("backend", BACKENDS)
def test_label_mode(backend):
    evaluate, _, own = backend_of(backend)
    table = suite()
    result = evaluate(table, label_policy(backend, table), max_steps=12, actions="label", num_envs=3, **own)
    check(result, table, 12, 1)
    with pytest.raises(ValueError, match="^mymyr: .*label mode"):
        evaluate(table, None, max_steps=4, actions="label", **own)


@pytest.mark.parametrize("backend", BACKENDS)
def test_label_mode_takes_labels(backend):
    evaluate, policy, own = backend_of(backend)
    with pytest.raises(ValueError, match="^mymyr: evaluate: a label mode policy returns"):
        evaluate(walks(), policy, max_steps=4, actions="label", **own)


def shifted_policy(traces):
    """The action of ``backend_of``'s policy plus ``params["shift"]``; ``traces`` counts the runs of its Python code."""
    def policy(params, obs, key):
        import jax.numpy as jnp

        traces.append(1)
        chosen = jax_choice(obs.states, jnp.maximum(obs.count, 1)).astype("int32")
        return (chosen + params["shift"]) % jnp.maximum(obs.count, 1).astype("int32")

    return policy


@contextlib.contextmanager
def compilations(jax):
    """The compilations of XLA in the block, one entry each."""
    compiled = []

    def listen(event, duration, **more):
        if event == "/jax/core/compile/backend_compile_duration":
            compiled.append(duration)

    jax.monitoring.register_event_duration_secs_listener(listen)
    try:
        yield compiled
    finally:
        jax.monitoring.unregister_event_duration_listener(listen)


@pytest.mark.parametrize("backend", ["jax-cpu", "jax-cuda"])
def test_an_evaluator_compiles_once(backend):
    evaluate, _, own = backend_of(backend)
    import jax
    import jax.numpy as jnp
    from mymyr.rl import jax as rj

    table, traces = suite(), []
    policy = shifted_policy(traces)
    evaluator = rj.Evaluator(table, policy, max_steps=12, episodes=2, num_envs=3, chunk=8, **own)

    def params(shift):
        return {"shift": jnp.int32(shift)}

    with compilations(jax) as compiled:
        first = evaluator(params(0))
    assert compiled and traces == [1]
    check(first, table, 12, 2)
    with compilations(jax) as compiled:
        others = [evaluator(params(shift), seed=seed) for shift, seed in ((1, 0), (0, 5), (2, 7))]
        again = evaluator({"shift": np.int32(0)})
    assert not compiled and traces == [1]
    same(again, first)
    same(others[1], first)  # the seed changes nothing that the policy reads
    for shift, other in zip((1, 0, 2), others):
        closed = evaluate(table, lambda obs, key: policy(params(shift), obs, key), max_steps=12, episodes=2,
                          num_envs=3, chunk=8, **own)
        same(other, closed)
    with pytest.raises(AssertionError):  # other parameters give other episodes
        same(others[0], first)


@pytest.mark.parametrize("backend", ["jax-cpu", "jax-cuda"])
def test_an_evaluator_of_the_random_policy_and_of_labels(backend):
    evaluate, _, own = backend_of(backend)
    from mymyr.rl import jax as rj

    table = walks()
    evaluator = rj.Evaluator(table, None, max_steps=9, episodes=3, **own)
    for seed in (0, 4):
        same(evaluator(None, seed=seed), evaluate(table, None, max_steps=9, episodes=3, seed=seed, **own))
    acting = label_policy(backend, suite())
    labelled = rj.Evaluator(suite(), lambda params, obs, key: acting(obs, key), max_steps=12, actions="label",
                            num_envs=3, **own)
    check(labelled(None), suite(), 12, 1)
    gauges = numeric_levels_task.gauges()
    for actions, chosen in (("index", None), ("label", label_policy(backend, gauges))):
        policy = None if chosen is None else (lambda params, obs, key: chosen(obs, key))
        ours = rj.Evaluator(gauges, policy, max_steps=4, actions=actions, num_envs=2, **own)
        same(ours(None, seed=2), evaluate(gauges, chosen, max_steps=4, actions=actions, num_envs=2, seed=2, **own))
    with pytest.raises(ValueError, match="^mymyr: evaluate: chunk"):
        rj.Evaluator(table, None, max_steps=9, chunk=0, **own)
    with pytest.raises(ValueError, match="^mymyr: evaluate: max_steps"):
        rj.Evaluator(table, None, max_steps=None, **own)


def test_score_summary_and_pickle():
    result = run("numpy", walks(), max_steps=9, episodes=2)
    solved = result.outcome == rl.Outcome.GOAL
    assert solved.any() and not solved.all()
    nothing = np.full(len(walks()), np.nan)
    np.testing.assert_array_equal(result.score(nothing), solved.mean(1))
    reference = np.where(solved[:, 0], result.cost[:, 0] / 2, 1.0)
    np.testing.assert_array_equal(result.initial_cost, 0)
    expected = [0.0 if not s else (1.0 if c == 0 else min(r, c) / c)
                for s, c, r in zip(solved[:, 0], result.cost[:, 0], reference)]
    np.testing.assert_allclose(result.score(reference), expected)
    with pytest.raises(ValueError, match="mymyr: .*shape"):
        result.score(np.zeros(2))
    with pytest.raises(ValueError, match="mymyr: .*negative"):
        result.score(-np.ones(len(walks())))
    free = run("numpy", walks(), max_steps=9, costs=False)
    assert np.isnan(free.cost).all()
    free.validate()
    with pytest.raises(ValueError, match="mymyr: .*costs"):
        free.score(nothing)

    d = result.as_dict()
    assert all(type(v) in (int, float) for v in d.values())
    assert d["solved_pairs"] == solved.sum() and d["instances"] == 5 and d["env_steps"] == result.env_steps
    assert d["solved_pairs"] + d["dead_ends"] + d["step_limits"] == 10
    assert "coverage" in str(result) and "coverage" in repr(result)
    back = pickle.loads(pickle.dumps(result))
    same(result, back)
    back.validate()
    with pytest.raises(IndexError, match="mymyr: "):
        result.plan(5)
    broken = pickle.loads(pickle.dumps(result))
    i = int(np.flatnonzero(broken.outcome[:, 0] == rl.Outcome.GOAL)[-1])
    broken.cost[i, 0] += 1
    with pytest.raises(ValueError, match="mymyr: .*costs"):
        broken.validate()


@pytest.mark.parametrize("backend", ["torch-cuda", "jax-cuda"])
@pytest.mark.parametrize("values", ["classical", "numeric"])
def test_one_wait_per_chunk(backend, values):
    evaluate, policy, own = backend_of(backend)
    from mymyr import cuda

    if values == "classical":
        table = rl.TaskTable([walk_task(7, ring(6), 6)])  # the goal is unreachable: max_steps steps
    else:  # the first gauge is past its goal, and 40 others have at least two steps each
        table = rl.TaskTable([numeric_levels_task.gauge([3] + [0] * 40)])
    waits = {}
    for chunk in (4, 16):
        before = cuda.sync_count()
        evaluate(table, policy, max_steps=64, chunk=chunk, **own)
        waits[chunk] = cuda.sync_count() - before
    assert waits[4] - waits[16] == 16 - 4, waits
    with cuda.sync_debug_mode("error"), pytest.raises(RuntimeError, match="evaluate"):
        evaluate(table, policy, max_steps=8, **own)


@pytest.mark.parametrize("backend", BACKENDS)
def test_encoded_suites(backend):
    from mymyr import encoding

    table = suite()
    encoders = encoding.SuiteEncoder(table, targets=("action",))
    options = dict(max_steps=6, obs_actions=True, obs_drop_noops=True, num_envs=3)
    if backend != "numpy":
        options["obs_capacities"] = CAPACITIES
    evaluate, policy, own = backend_of(backend)
    seen = []

    def watched(*args):
        obs = args[0] if backend.startswith("jax") else args[1]
        seen.append(len(obs.encoding.batches))
        assert len(obs.actions) == 2
        return policy(*args)

    check(evaluate(table, watched, observation=encoders, **options, **own), table, 6, 1)
    assert max(seen) == 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_actions_that_do_not_move(backend):
    evaluate, policy, own = backend_of(backend)
    if backend.startswith("jax"):
        outside = lambda obs, key: policy(obs, key) - 100  # noqa: E731
    else:
        outside = lambda env, obs: policy(env, obs) - 100  # noqa: E731
    result = evaluate(walks(), outside, max_steps=5, **own)
    assert list(result.steps[:, 0]) == [0, 0, 5, 5, 5]
    assert all(result.plan(i) == [] for i in range(5))
    assert list(result.cost[:, 0]) == [0] * 5


# ----------------------------------------------------------------------------------------------- parts of an evaluation

LIMITS = [3, 3, 9, 5, 30, 12, 12]  # of the seven instances of suite()


def in_parts(backend, table, count, **options):
    """The results of the parts 0 .. count - 1 of an evaluation."""
    return [run(backend, table, part=(r, count), **options) for r in range(count)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("count", [1, 2, 3])
def test_parts_merge_to_the_evaluation_of_all_pairs(backend, count):
    table, episodes = suite(), 3
    whole = run(backend, table, max_steps=LIMITS, episodes=episodes)
    parts = in_parts(backend, table, count, max_steps=LIMITS, episodes=episodes)
    numbers = np.arange(len(table) * episodes).reshape(len(table), episodes)
    for r, part in enumerate(parts):
        own = numbers % count == r
        assert part.part == (r, count) and part.outcome.shape == whole.outcome.shape
        for name in ("outcome", "steps", "returns"):
            np.testing.assert_array_equal(getattr(part, name)[own], getattr(whole, name)[own], err_msg=name)
            assert not getattr(part, name)[~own].any(), name
        np.testing.assert_array_equal(part.cost[own], whole.cost[own])
        assert np.isnan(part.cost[~own]).all()
        assert part.env_steps == whole.steps[own].sum()
        assert part.coverage == (whole.outcome[own] == rl.Outcome.GOAL).mean()
        assert part.as_dict()["solved_pairs"] == (whole.outcome[own] == rl.Outcome.GOAL).sum()
        assert part.as_dict()["mean_return"] == whole.returns[own].mean(dtype=np.float64)
        part.validate()
    # what one process per part exchanges: the parts pickled, in any order
    merged = rl.Evaluation.merge([pickle.loads(pickle.dumps(part)) for part in parts[::-1]])
    assert merged.part == (0, 1) and merged.seconds == max(part.seconds for part in parts)
    check(merged, merged.table, LIMITS, episodes)
    same(merged, whole)
    for name in ("initial_cost",):
        np.testing.assert_array_equal(getattr(merged, name), getattr(whole, name))
    assert merged.coverage == whole.coverage
    assert {k: v for k, v in merged.as_dict().items() if k != "seconds"} == {
        k: v for k, v in whole.as_dict().items() if k != "seconds"}
    reference = np.full(len(table), np.nan)
    np.testing.assert_array_equal(merged.score(reference), whole.score(reference))
    same(rl.Evaluation.merge([merged]), whole)


@pytest.mark.parametrize("backend", BACKENDS)
def test_more_parts_than_pairs(backend):
    table, limits = walks(), [3, 3, 9, 5, 30]
    count = len(table) + 2
    parts = in_parts(backend, table, count, max_steps=limits)
    check(rl.Evaluation.merge(parts), table, limits, 1)
    for part in parts[len(table):]:  # empty parts
        assert not part.outcome.any() and not part.steps.any() and part.env_steps == 0
        assert np.isnan(part.coverage) and np.isnan(part.as_dict()["mean_return"])
        assert part.as_dict()["solved_pairs"] == 0 and np.isnan(part.score(np.full(len(table), np.nan))).all()
        assert "of 0 solved" in str(part) and "part=(" in repr(part)


def test_the_score_of_a_part():
    table = walks()
    whole = run("numpy", table, max_steps=30, episodes=2)
    part = run("numpy", table, max_steps=30, episodes=2, part=(1, 4))  # the pairs 1, 5 and 9
    reference = np.full(len(table), np.nan)
    score = part.score(reference)
    np.testing.assert_array_equal(np.isnan(score), [False, True, False, True, False])
    np.testing.assert_array_equal(score[[0, 2, 4]], whole.score(reference)[[0, 2, 4]])
    assert part.plan(0, 1) == whole.plan(0, 1) and part.plan(2, 1) == whole.plan(2, 1)
    with pytest.raises(ValueError, match=r"mymyr: Evaluation.plan: pair \(0, 0\) is not of part 1 of 4"):
        part.plan(0, 0)
    assert "part 1 of 4: 3 of 10 pairs" in str(part)


def test_merge_refuses_what_are_not_the_parts_of_one_evaluation():
    table = walks()

    def part(r, count=2, table=table, **options):
        return run("numpy", table, part=(r, count), **dict(dict(max_steps=8, episodes=2), **options))

    first, second = part(0), part(1)
    with pytest.raises(ValueError, match="mymyr: Evaluation.merge: there are no parts"):
        rl.Evaluation.merge([])
    with pytest.raises(TypeError, match="the parts are Evaluations, not int"):
        rl.Evaluation.merge([first, 1])
    with pytest.raises(ValueError, match="1 of the 2 parts are missing, part 1 among them"):
        rl.Evaluation.merge([first])
    with pytest.raises(ValueError, match="part 0 of 2 is given more than once"):
        rl.Evaluation.merge([first, first])
    with pytest.raises(ValueError, match=r"split into \[2, 3\] parts"):
        rl.Evaluation.merge([first, part(1, 3)])
    with pytest.raises(ValueError, match="the parts are of different tables"):
        rl.Evaluation.merge([first, part(1, table=rl.TaskTable(table.tasks[::-1]))])
    with pytest.raises(ValueError, match="the parts have 2 and 3 episodes"):
        rl.Evaluation.merge([first, part(1, episodes=3)])
    for name, options in [("max_steps", dict(max_steps=9)), ("max_steps", dict(max_steps=[8, 8, 8, 8, 9])),
                          ("costs", dict(costs=False)), ("seed", dict(seed=1)), ("step_reward", dict(step_reward=-1.0)),
                          ("goal_reward", dict(goal_reward=2.0)), ("dead_end", dict(dead_end="none")),
                          ("canonical_order", dict(canonical_order=False))]:
        with pytest.raises(ValueError, match=f"the parts differ in {name}$"):
            rl.Evaluation.merge([first, part(1, **options)])
    # what does not change the episodes may differ: one limit or one per instance, the environments
    rl.Evaluation.merge([first, part(1, max_steps=[8] * 5, num_envs=1, threads=2)])
    rl.Evaluation.merge([second, first])


@pytest.mark.parametrize("given", [(2, 2), (-1, 2), (0, 0), 1, (0,), (0, 1, 2), (0.0, 2), "ab"])
def test_a_part_that_is_none_is_refused(given):
    with pytest.raises(ValueError, match=r"mymyr: evaluate: part must be \(r, R\) with 0 <= r < R"):
        rl.evaluate(walks(), None, max_steps=3, part=given)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("options", [dict(), dict(first_env=100, num_envs=2)])
def test_the_env_ids_of_a_part(backend, options):
    """Part r draws with the ids from first_env + r * num_envs, num_envs being that of the largest part: the random
    policy of a part is that of NumPy's."""
    table, count, episodes = blocks_table(), 3, 4  # 8 pairs: parts of 3, 3 and 2
    width = options.get("num_envs", 3)
    for r in range(count):
        ids = options.get("first_env", 0) + r * width + np.arange(width)
        given = dict(options, max_steps=20, episodes=episodes, part=(r, count))
        reference = rl.evaluate(table, None, **given)
        evaluate, _, own = backend_of(backend)
        got = evaluate(table, None, **given, **own)
        for name in ("outcome", "cost", "steps", "returns"):
            np.testing.assert_array_equal(getattr(got, name), getattr(reference, name), err_msg=name)
        if backend.startswith("jax"):
            continue
        seen = []

        def policy(env, obs):
            seen.append(np.asarray(env.env_ids.cpu() if hasattr(env.env_ids, "cpu") else env.env_ids))
            return obs.count.astype(np.int64) - 1 if backend == "numpy" else obs.count.long() - 1

        evaluate(table, policy, **given, **own)
        for got in seen:
            np.testing.assert_array_equal(got, ids)
        assert seen


@pytest.mark.parametrize("backend", BACKENDS)
def test_parts_without_their_table(backend):
    table, episodes = suite(), 2
    whole = run(backend, table, max_steps=LIMITS, episodes=episodes)
    parts = in_parts(backend, table, 3, max_steps=LIMITS, episodes=episodes)
    light = [part.without_table() for part in parts]
    for part, small in zip(parts, light):
        assert small.table is None and part.table is not None and small.part == part.part
        assert len(pickle.dumps(small)) < len(pickle.dumps(part)) - len(pickle.dumps(table)) // 2
        assert small.coverage == part.coverage and str(small) == str(part) and repr(small) == repr(part)
        np.testing.assert_array_equal(small.score(np.full(len(table), np.nan)), part.score(np.full(len(table), np.nan)))
        with pytest.raises(ValueError, match=r"mymyr: Evaluation.plan: this result holds no table"):
            small.plan(*divmod(part.part[0], episodes))  # the part's first pair
        with pytest.raises(ValueError, match=r"mymyr: Evaluation.validate: this result holds no table"):
            small.validate()
    sent = [pickle.loads(pickle.dumps(part)) for part in light]
    merged = rl.Evaluation.merge(sent, table=table)
    assert merged.table is table
    merged.validate()
    same(merged, whole)
    # one part with its table is enough, and a merged result can go without it in turn
    same(rl.Evaluation.merge([sent[0], parts[1], sent[2]]), whole)
    again = merged.without_table().without_table()
    same(rl.Evaluation.merge([again], table=table), whole)
    with pytest.raises(ValueError, match="mymyr: Evaluation.merge: the parts hold no table"):
        rl.Evaluation.merge(sent)
    other = rl.TaskSuite([blocks_table(), walks()])  # the same instances in another order
    with pytest.raises(ValueError, match="mymyr: Evaluation.merge: table= is not the table that the parts are of"):
        rl.Evaluation.merge(sent, table=other)
    with pytest.raises(ValueError, match="mymyr: Evaluation.merge: table= is not the table"):
        rl.Evaluation.merge(parts, table=other)
    foreign = run(backend, other, max_steps=LIMITS[::-1], episodes=episodes, part=(1, 3)).without_table()
    with pytest.raises(ValueError, match="the parts are of different tables"):
        rl.Evaluation.merge([sent[0], foreign, sent[2]], table=table)


def test_a_task_as_the_table_of_parts_without_one():
    task = walks().tasks[2]
    parts = [rl.evaluate(task, None, max_steps=20, episodes=4, part=(r, 2)).without_table() for r in range(2)]
    merged = rl.Evaluation.merge(parts, table=task)
    assert merged.outcome.shape == (1, 4)
    merged.validate()


@pytest.mark.parametrize("backend", ["jax-cpu", "jax-cuda"])
def test_a_jax_policy_that_draws_draws_differently_in_every_part(backend):
    """The observations have no environment ids, so the parts differ by the key: the episodes of one instance that fall
    into different parts are not copies of each other. One part draws with the keys of the whole evaluation."""
    evaluate, _, own = backend_of(backend)
    import jax
    import jax.numpy as jnp

    def drawing(obs, key):
        return (jax.random.uniform(key, obs.count.shape) * obs.count).astype(jnp.int32)

    table = rl.TaskTable(blocks_table().tasks[1:])
    options = dict(max_steps=30, episodes=8, seed=3, **own)
    whole = evaluate(table, drawing, **options)
    merged = rl.Evaluation.merge([evaluate(table, drawing, part=(r, 4), **options) for r in range(4)])
    for result in (whole, merged):
        assert len({str(result.plan(0, e)) for e in range(8)}) == 8
    same(evaluate(table, drawing, part=(0, 1), **options), whole)
