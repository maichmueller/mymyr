"""The torch and JAX environments of probabilistic tasks on CUDA give the arrays of the CPU ones, whose draws
test_probabilistic_env.py compares with the task: over successor indices, labels, the random policy, goals, paths,
rollouts (eager, captured and under jit), suites and two GPUs, without waiting for the device."""

import random

import numpy as np
import pytest

from conftest import cuda_graph, no_host_waits
from probabilistic_steps import CASE_RUNS, DATA, ENVS, SEED, load, options_of, trajectory
from test_rl_table import gpu_device
from test_rl_torch_obs import assert_same, host

torch = pytest.importorskip("torch")
mymyr = pytest.importorskip("mymyr")
from mymyr import rl  # noqa: E402
from mymyr.rl import torch as rt  # noqa: E402

N, LIMIT, STEPS = 8, 6, 20
FIELDS = ["states", "drawn", "reward", "terminated", "truncated", "schema", "binding", "count", "final_states", "cost",
          "invalid"]


def arrays_of(step, k=None):
    """The fields of a StepResult or a rollout's step ``k`` as NumPy arrays (None: the field is absent)."""
    out = {}
    for name in FIELDS:
        x = getattr(step, name, None)
        out[name] = None if x is None else (x if k is None else x[k]).cpu().numpy().copy()
    return out


def same(step, batch, k=None, what=""):
    for name, got in arrays_of(step, k).items():
        if got is None or (name in ("states", "final_states") and got.shape[0] == 0):
            continue
        want = np.asarray(getattr(batch, name))
        if name in ("states", "final_states"):
            got = got.astype(np.uint64)
        np.testing.assert_array_equal(got, want, err_msg=f"{what} {name}")


def pool_of(table, n=N, **options):
    pool = rl.CpuEnvPool(table, n, seed=SEED, max_steps=LIMIT, costs=True, **options)
    pool.reset()
    return [pool.step() for _ in range(STEPS)]


def env_of(table, device, n=N, **options):
    env = rt.BatchedEnv(table, n, device=device, seed=SEED, max_steps=LIMIT, costs=True, **options)
    env.reset()
    return env


def suite_of():
    return rl.TaskSuite.group([load("tires"), load("courier").determinized(), load("relay"), load("pump")])


@pytest.mark.parametrize("path", ["auto", "general"])
@pytest.mark.parametrize("name, case", CASE_RUNS)
def test_cases(name, case, path):
    device = gpu_device()
    goals, steps = trajectory(name, case)
    table = rl.TaskTable([load(name)])
    try:
        env = rt.BatchedEnv(table, ENVS, device=device, seed=SEED, path=path, **options_of(case))
    except ValueError as refused:  # labels need the fast path, which some of these tasks do not have
        assert case == "label" and "fast path" in str(refused), refused
        pytest.skip(str(refused))
    if goals:
        env.reset(goal_pos=torch.from_numpy(goals[0].astype(np.int64)).to(device),
                  goal_neg=torch.from_numpy(goals[1].astype(np.int64)).to(device))
    else:
        env.reset()
    for states, _, actions, batch, _ in steps:
        np.testing.assert_array_equal(env.states.cpu().numpy().astype(np.uint64), states)
        if case == "label":
            actions = tuple(torch.from_numpy(a).to(device) for a in actions)
        elif actions is not None:
            actions = torch.from_numpy(actions).to(device)
        same(env.step(actions, final=True), batch)
    env.check_errors()


@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_steps_and_rollouts_without_waiting(name):
    device = gpu_device()
    table = rl.TaskTable([load(name)])
    batches = pool_of(table)
    env = env_of(table, device)
    assert env.probabilistic
    fast = env.capturable
    saved = env.state_dict()
    env.step(None, final=True)  # the first step on the stream may upload
    env.load_state_dict(saved)  # the draw counters too
    with no_host_waits(fast):
        steps = [env.step(None, final=True) for _ in range(STEPS)]
    for step, batch in zip(steps, batches):
        same(step, batch)
    env = env_of(table, device)
    rollout = env.rollout(STEPS, final=True)
    for k, batch in enumerate(batches):
        same(rollout, batch, k, "rollout")
    if not fast:
        return
    env = env_of(table, device)
    captured = env.capture(STEPS, final=True)
    out = captured.replay()
    for k, batch in enumerate(batches):
        same(out, batch, k, "captured")
    env = env_of(table, device)
    saved = env.state_dict()
    env.step(None)
    env.load_state_dict(saved)
    stream = torch.cuda.Stream(device)  # a graph is captured on a stream of its own
    graph = torch.cuda.CUDAGraph()
    with cuda_graph(graph, stream=stream):
        step = env.step(None, final=True)
    for batch in batches[:5]:
        graph.replay()
        torch.cuda.current_stream(device).wait_stream(stream)
        same(step, batch, what="CUDA graph")
    env.check_errors()


@pytest.mark.parametrize("path", ["auto", "general"])
def test_a_suite(path):
    device = gpu_device()
    suite = suite_of()
    ids = np.arange(N, dtype=np.int32) % 4
    pool = rl.CpuEnvPool(suite, N, seed=SEED, sampler=None, max_steps=LIMIT, costs=True)
    pool.reset(task_ids=ids)
    env = rt.BatchedEnv(suite, N, device=device, seed=SEED, sampler=None, max_steps=LIMIT, costs=True, path=path)
    env.reset(task_ids=torch.from_numpy(ids).to(device))
    for _ in range(STEPS):
        same(env.step(None, final=True), pool.step())
    env.check_errors()


def test_step_path():
    device = gpu_device()
    table = rl.TaskTable([load("tires")])
    batches = pool_of(table)
    schema = torch.from_numpy(np.stack([np.array(b.schema) for b in batches[:3]], axis=1)).to(device)
    binding = torch.from_numpy(np.stack([np.array(b.binding) for b in batches[:3]], axis=1)).to(device)
    walked = env_of(table, device, actions="label")
    path = walked.step_path(schema=schema, binding=binding, index=None, length=torch.full((N,), 3, device=device))
    going = ~np.any([np.asarray(b.terminated) | np.asarray(b.truncated) for b in batches[:2]], axis=0)
    assert going.any()
    np.testing.assert_array_equal(path.drawn.cpu().numpy()[going], np.asarray(batches[2].drawn)[going])
    np.testing.assert_array_equal(walked.states.cpu().numpy().astype(np.uint64)[going],
                                  np.asarray(batches[2].states)[going])
    index = torch.zeros((N, 1), dtype=torch.int64, device=device)
    length = torch.ones(N, dtype=torch.int64, device=device)
    one = env_of(table, device).step_path(schema=None, binding=None, index=index, length=length)
    want = env_of(table, "cpu").step_path(schema=None, binding=None, index=index.cpu(), length=length.cpu())
    assert torch.equal(one.drawn.cpu(), want.drawn)


def test_observations_and_saved_states():
    from mymyr import encoding

    device = gpu_device()
    table = rl.TaskTable([load("tires")])
    encoder = encoding.FlatRelationEncoder(table)
    capacities = encoder.capacity_bounds(table, N)
    envs = [env_of(table, d, observation=encoder, obs_capacities=capacities) for d in ("cpu", device)]
    for _ in range(6):
        for env in envs:
            env.step(None)
        assert_same(envs[1].observation().encoding, host(encoder, envs[0].states, envs[0].task_ids))
    saved = envs[1].state_dict()
    first = [envs[1].step(None).drawn.clone() for _ in range(5)]
    envs[1].load_state_dict(saved)
    for drawn in first:
        assert torch.equal(envs[1].step(None).drawn, drawn)


def test_two_gpus():
    gpu_device()
    if torch.cuda.device_count() < 2:
        pytest.skip("one visible GPU")
    table = rl.TaskTable([load("tires")])
    batches = pool_of(table)
    half = N // 2
    envs = [env_of(table, torch.device("cuda", k), half, first_env=k * half) for k in range(2)]
    for batch in batches:
        steps = [env.step(None) for env in envs]
        for name in ("states", "drawn", "reward", "schema"):
            got = torch.cat([getattr(s, name).cpu() for s in steps]).numpy()
            np.testing.assert_array_equal(got.astype(np.asarray(getattr(batch, name)).dtype),
                                          np.asarray(getattr(batch, name)), err_msg=name)


@pytest.mark.needs_gil
def test_the_planning_env():
    pytest.importorskip("torchrl")
    device = gpu_device()
    table = rl.TaskTable([load("tires")])
    envs = [rt.PlanningEnv(table, N, device=d, seed=SEED, max_steps=LIMIT, costs=True) for d in ("cpu", device)]
    tds = [env.reset() for env in envs]
    for _ in range(4):
        for k, env in enumerate(envs):
            tds[k]["action"] = env.batched.random_actions()
            tds[k] = env.step(tds[k])["next"]
        for name in ("drawn", "reward", "done"):
            assert torch.equal(tds[0][name], tds[1][name].cpu()), name


# ------------------------------------------------------------------------- instances of different sizes

# Many parameters over dynamic atoms (forward checking, sorted segments) and a parameter that only some outcomes name.
HAUL = """(define (domain haul) (:requirements :typing :negative-preconditions :probabilistic-effects :equality)
 (:types box place cart)
 (:predicates (on ?b - box ?p - place) (near ?a ?b - place) (docked ?c - cart ?p - place) (in ?b - box ?c - cart)
              (hot ?b - box) (dented ?c - cart) (link ?x ?y - box))
 (:action tie :parameters (?x ?y ?z - box ?p ?q - place)
   :precondition (and (on ?x ?p) (on ?y ?p) (on ?z ?q) (near ?p ?q) (not (= ?x ?y)) (not (hot ?z)))
   :effect (probabilistic 1/5 (link ?x ?y) 1/5 (and (hot ?z) (not (link ?x ?y))) 1/5 (link ?y ?x) 1/10 (hot ?x)))
 (:action pick :parameters (?b - box ?c - cart ?p - place) :precondition (and (on ?b ?p) (docked ?c ?p))
   :effect (and (not (on ?b ?p)) (probabilistic 3/4 (in ?b ?c) 1/4 (and (on ?b ?p) (dented ?c)))))
 (:action drop :parameters (?b - box ?c - cart ?p - place) :precondition (and (in ?b ?c) (docked ?c ?p))
   :effect (and (not (in ?b ?c)) (on ?b ?p) (probabilistic 1/3 (not (hot ?b)))))
 (:action go :parameters (?c - cart ?p ?q - place) :precondition (and (docked ?c ?p) (near ?p ?q))
   :effect (and (not (docked ?c ?p)) (docked ?c ?q)))
 (:action cool :parameters (?x ?y - box ?c ?d - cart) :precondition (and (link ?x ?y) (in ?x ?c) (in ?y ?d))
   :effect (and (not (hot ?x)) (probabilistic 0.5 (not (link ?x ?y)) 0.25 (dented ?d)))))"""

# Derived atoms and no schema the device leaves to the host.
WIRE = """(define (domain wire)
 (:requirements :typing :negative-preconditions :disjunctive-preconditions :existential-preconditions
                :derived-predicates :probabilistic-effects)
 (:types node)
 (:predicates (link ?a ?b - node) (up ?a - node) (source ?a - node) (powered ?a - node) (broken ?a - node))
 (:derived (powered ?a - node) (and (up ?a) (or (source ?a) (exists (?b - node) (and (link ?b ?a) (powered ?b))))))
 (:action switch :parameters (?a - node) :precondition (and (not (up ?a)) (not (broken ?a)))
   :effect (probabilistic 3/4 (up ?a) 1/8 (broken ?a)))
 (:action cut :parameters (?a ?b - node) :precondition (and (powered ?a) (link ?a ?b))
   :effect (probabilistic 0.5 (not (up ?a)))))"""


def parsed(domain, problem):
    return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))


def tires(n):
    r = random.Random(n)
    o = [f"l{i}" for i in range(n)]
    roads = {(o[i], o[(i + 1) % n]) for i in range(n)} | {tuple(r.sample(o, 2)) for _ in range(2 * n)}
    init = " ".join([f"(at {o[0]})"] + [f"(road {a} {b})" for a, b in sorted(roads)]
                    + [f"(spare {x})" for x in r.sample(o, n // 2)])
    return parsed((DATA / "tires.pddl").read_text(),
                  f"(define (problem t) (:domain tires) (:objects {' '.join(o)} - place) (:init {init}) "
                  f"(:goal (at {o[-1]})))")


def haul(n):
    r = random.Random(n)
    boxes = [f"b{i}" for i in range(n)]
    places = [f"p{i}" for i in range(max(2, n // 2))]
    carts = [f"c{i}" for i in range(max(1, n // 3))]
    init = " ".join([f"(on {x} {r.choice(places)})" for x in boxes] + [f"(docked {x} {r.choice(places)})" for x in carts]
                    + [f"(near {x} {y})" for x in places for y in places if x != y and r.random() < 0.7])
    return parsed(HAUL, f"(define (problem t) (:domain haul) (:objects {' '.join(boxes)} - box "
                        f"{' '.join(places)} - place {' '.join(carts)} - cart) (:init {init}) "
                        f"(:goal (and (in b0 c0) (link b0 b1))))")


def wire(n):
    o = [f"n{i}" for i in range(n)]
    links = " ".join(f"(link {o[i]} {o[i + 1]})" for i in range(n - 1))
    return parsed(WIRE, f"(define (problem t) (:domain wire) (:objects {' '.join(o)} - node) "
                        f"(:init (source n0) {links}) (:goal (powered {o[-1]})))")


def sized(name):
    """(table or suite, the instances of its rows) of several instances of different sizes."""
    if name == "haul":
        table = rl.TaskTable([haul(4), haul(7), haul(5)])
    elif name == "fast":  # several domains, all on the fast path
        table = rl.TaskSuite.group([tires(4), haul(4), tires(11), tires(5).determinized(), haul(6)])
    else:
        raise AssertionError(name)
    return table, np.arange(N, dtype=np.int32) % len(table)


def pair(table, ids, n=N, **options):
    """The CPU and the CUDA environments of the same rows."""
    device = gpu_device()
    options = dict(seed=SEED, sampler=None, max_steps=LIMIT, **options)
    envs = [rt.BatchedEnv(table, n, device=d, **options) for d in ("cpu", device)]
    if "starts" not in options:  # a bank's entries name their instances
        for env in envs:
            env.reset(task_ids=torch.from_numpy(ids).to(env.device))
    return envs


def same_step(cpu, cuda, what=""):
    for name, got in arrays_of(cuda).items():
        want = getattr(cpu, name, None)
        if got is not None:
            np.testing.assert_array_equal(got, want.cpu().numpy(), err_msg=f"{what} {name}")


@pytest.mark.parametrize("actions", ["index", "label"])
@pytest.mark.parametrize("witness", [False, True])
@pytest.mark.parametrize("name", ["haul", "fast"])
def test_instances_of_different_sizes(name, witness, actions):
    table, ids = sized(name)
    cpu, cuda = pair(table, ids, actions=actions, witness_pruning=witness)
    assert cuda.capturable  # the fast path
    # label actions: those a random step of a copy of the rows takes
    shadow = rt.BatchedEnv(table, N, device="cpu", seed=SEED, sampler=None, max_steps=LIMIT, witness_pruning=witness)
    r = np.random.default_rng(1)
    for t in range(STEPS):
        if t % 5 == 4:  # refresh() over a cache that holds garbage
            cuda.counts.fill_(7)
            cuda.refresh()
            assert torch.equal(cuda.count.cpu(), cpu.count), t
        if actions == "label":
            shadow.states.copy_(cpu.states)
            shadow.task_ids.copy_(cpu.task_ids)
            shadow.refresh()
            walk = shadow.step(None)
            label = (walk.schema.clone(), walk.binding.clone())
            a, b = cpu.step(label), cuda.step(tuple(x.to(cuda.device) for x in label))
        else:
            given = torch.from_numpy(r.integers(0, np.maximum(cpu.count.numpy(), 1))) if t % 2 else None
            a, b = cpu.step(given), cuda.step(None if given is None else given.to(cuda.device))
        same_step(a, b, f"step {t}")
        assert torch.equal(cuda.count.cpu(), cpu.count), t
    cuda.check_errors()


def test_visited_tables():
    table, ids = sized("fast")
    cpu, cuda = pair(table, ids, track_visited=16)
    for t in range(STEPS):
        a, b = cpu.step(None), cuda.step(None)
        same_step(a, b, f"step {t}")
        for name in ("visited", "visited_count", "visited_status"):
            assert torch.equal(getattr(cuda, name).cpu(), getattr(cpu, name)), (name, t)
        assert torch.equal(b.revisited.cpu(), a.revisited), t
    cuda.check_errors()


def test_a_bank_of_starts():
    table, ids = sized("fast")
    B = 2 * len(table)
    cpu, cuda = pair(table, ids, goals=True, starts=B)
    # the bank: states that a walk from the instances' own problems reaches, with their goals
    walk = rt.BatchedEnv(table, B, device="cpu", seed=3, sampler=None, goals=True, autoreset=False)
    walk.reset(task_ids=torch.arange(B, dtype=torch.int32) % len(table))
    for _ in range(3):
        walk.step(None)
    starts = rl.Starts(walk.states.clone(), walk.task_ids.clone(), walk.goal_pos.clone(), walk.goal_neg.clone())
    cpu.set_starts(starts)
    cuda.set_starts(rl.Starts(*(None if x is None else x.to(cuda.device) for x in starts)))
    for env in (cpu, cuda):
        env.reset(start_ids=torch.arange(N, dtype=torch.int32, device=env.device) % B)
    for t in range(STEPS):
        same_step(cpu.step(None), cuda.step(None), f"step {t}")
        assert torch.equal(cuda.start_ids.cpu(), cpu.start_ids), t
        assert torch.equal(cuda.task_ids.cpu(), cpu.task_ids), t
    cuda.check_errors()


@pytest.mark.parametrize("bad", [7, -1, 0])
def test_task_ids_changed_without_refresh(bad):
    """A task id outside the suite, or of a domain with fewer actions, draws nothing past the tables of the outcomes."""
    device = gpu_device()
    one = parsed("""(define (domain one) (:requirements :strips :probabilistic-effects) (:predicates (p) (q))
                   (:action a :parameters () :precondition (p) :effect (probabilistic 0.5 (q))))""",
                 "(define (problem t) (:domain one) (:init (p)) (:goal (q)))")
    suite = rl.TaskSuite.group([one, load("tires").determinized()])
    n = 4096
    env = rt.BatchedEnv(suite, n, device=device, seed=SEED, sampler=None, max_steps=50)
    env.reset(task_ids=torch.ones(n, dtype=torch.int32, device=device))
    env.step(None)
    env.task_ids.fill_(bad)
    for _ in range(40):
        drawn = env.step(None).drawn
        assert -1 <= int(drawn.min()) and int(drawn.max()) <= 1
    if bad == 0:
        # the other domain's id: its cached counts are not the row's, which check_errors() may say
        try:
            env.check_errors()
        except RuntimeError as error:
            assert "without refresh" in str(error)
    else:
        with pytest.raises(ValueError, match="mymyr: .*task id"):
            env.check_errors()


@pytest.mark.parametrize("determinized", [True, False])
@pytest.mark.parametrize("other", ["tires", "wire"])
def test_a_suite_of_numeric_and_propositional_domains(other, determinized):
    """Two instances of a propositional domain beside a numeric one: their successors go into the suite's rows, which
    hold numeric words behind the atom words."""
    device = gpu_device()
    make = {"tires": tires, "wire": wire}[other]
    tasks = [make(4), load("pump"), make(9)]
    if determinized:
        tasks = [t.determinized() for t in tasks]
    suite = rl.TaskSuite.group(tasks)
    assert suite.numeric_words > 0
    ids = np.arange(N, dtype=np.int32) % 3
    cpu, cuda = pair(suite, ids)
    for t in range(STEPS):
        if determinized:
            a, b = (rl.expand(suite, env.states, env.task_ids) for env in (cpu, cuda))
            for name in ("offsets", "succ", "schema", "binding"):
                x, y = getattr(a, name), getattr(b, name)
                np.testing.assert_array_equal(y.cpu().numpy(), np.asarray(x), err_msg=f"step {t} {name}")
        same_step(cpu.step(None, final=True), cuda.step(None, final=True), f"step {t}")
        assert torch.equal(cuda.count.cpu(), cpu.count), t
    cuda.check_errors()


# ------------------------------------------------------------------------------------------------ masks


def mask_rows(table, ids):
    """Rows a few random steps from the instances' initial states."""
    env = rt.BatchedEnv(table, len(ids), device="cpu", seed=2, sampler=None, autoreset=False)
    env.reset(task_ids=torch.from_numpy(ids))
    for _ in range(3):
        env.step(None)
    return env.states.clone()


@pytest.mark.needs_gil
@pytest.mark.parametrize("name", ["haul", "fast", "one"])
def test_masks(name):
    device = gpu_device()
    table, ids = (rl.TaskTable([load("tires")]), np.zeros(N, np.int32)) if name == "one" else sized(name)
    states, task_ids = mask_rows(table, ids), torch.from_numpy(ids)
    on_device = [states.to(device), task_ids.to(device)]
    n = len(ids)
    schema = torch.zeros(n, dtype=torch.int32)  # a schema with parameters in every domain here
    binding = torch.zeros((n, table.label_width), dtype=torch.int32)
    handle = rt.register(table)
    calls = [
        ("schemas", lambda x, i, s, b: rt.applicable_schemas(handle, x, i),
         lambda x, i, s, b: rl.applicable_schemas(table, x, i)),
        ("objects", lambda x, i, s, b: rt.applicable_objects(handle, x, s, None, 0, i),
         lambda x, i, s, b: rl.applicable_objects(table, x, s, None, 0, i)),
        ("applicable", lambda x, i, s, b: rt.is_applicable(handle, x, s, b, i),
         lambda x, i, s, b: rl.is_applicable(table, x, s, b, i)),
    ]
    for what, op, function in calls:
        want = function(states, task_ids, schema, binding)
        args = (*on_device, schema.to(device), binding.to(device))
        got, status = op(*args)
        assert int(status) == 0, what
        assert got.shape == want.shape and torch.equal(got.cpu(), want), what
        again = function(*args)
        assert again.shape == want.shape and torch.equal(again.cpu(), want), what
        compiled = torch.compile(lambda *a, op=op: op(*a)[0], backend="aot_eager")(*args)
        assert compiled.shape == want.shape and torch.equal(compiled.cpu(), want), what


def test_the_refusal_names_the_call():
    device = gpu_device()
    table = rl.TaskTable([load("courier")])
    env = env_of(table, device)
    step = env.step(None)
    parent = torch.arange(N, dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match=r"mymyr: rl\.action_costs: .*probabilistic"):
        rl.action_costs(table, env.states, step.schema, step.binding, parent=parent)
    with pytest.raises(ValueError, match=r"mymyr: rl\.expand: .*probabilistic"):
        rl.expand(table, env.states)
    with pytest.raises(ValueError, match=r"mymyr: state_spaces: .*probabilistic"):
        mymyr.cuda.state_spaces(table)
    with pytest.raises(ValueError, match=r"mymyr: multi_iw: .*probabilistic"):
        mymyr.cuda.multi_iw(table, env.states, task_ids=np.zeros(N, np.int32))


def test_what_plans_refuses():
    device = gpu_device()
    table = rl.TaskTable([load("tires")])
    env = env_of(table, device)
    for refused in (lambda: rt.RandomWalks(table, 2, 1, 1, device=device),
                    lambda: rt.evaluate(table, None, max_steps=3, device=device),
                    lambda: rt.BatchSearch(table, "gbfs", searches=2, device=device),
                    lambda: rt.TreeSearch(table, searches=2, simulations=4, device=device),
                    lambda: rl.expand(table, env.states)):
        with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
            refused()


# ------------------------------------------------------------------------------------------------ JAX


def jax_of():
    """(jax, mymyr.rl.jax, the GPU)"""
    gpu_device()
    jax = pytest.importorskip("jax")
    try:
        gpu = jax.devices("gpu")[0]
    except RuntimeError:
        pytest.skip("JAX has no GPU here")
    from mymyr._core import _rl_jax
    from mymyr.rl import jax as rj

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    return jax, rj, gpu


def words(states):
    return np.asarray(states).copy().view(np.uint64)


def halves(rows):
    return np.ascontiguousarray(rows).view(np.uint32)


def jax_same(reward, terminated, truncated, info, batch, states):
    got = {**info, "terminated": terminated, "truncated": truncated}
    for name in ("drawn", "schema", "terminated", "truncated", "cost"):
        np.testing.assert_array_equal(np.asarray(got[name]), np.asarray(getattr(batch, name)), err_msg=name)
    np.testing.assert_array_equal(np.asarray(reward), np.asarray(batch.reward))
    np.testing.assert_array_equal(words(states), np.asarray(batch.states))


@pytest.mark.parametrize("path", ["auto", "general"])
@pytest.mark.parametrize("name, case", CASE_RUNS)
def test_jax_cases(name, case, path):
    _, rj, _ = jax_of()
    goals, steps = trajectory(name, case)
    try:
        env = rj.Env(rl.TaskTable([load(name)]), device="cuda", path=path, **options_of(case))
    except ValueError as refused:
        assert case == "label" and "fast path" in str(refused), refused
        pytest.skip(str(refused))
    ids = np.zeros(ENVS, np.int32)
    if goals:
        state = env.reset(SEED, ids, goal_pos=halves(goals[0]), goal_neg=halves(goals[1]))[0]
    else:
        state = env.reset(SEED, ids)[0]
    for states, _, actions, batch, _ in steps:
        np.testing.assert_array_equal(words(state.states), states)
        if case == "given":
            actions = actions.astype(np.int32)
        state, _, reward, terminated, truncated, info = env.step(SEED, state, actions)
        jax_same(reward, terminated, truncated, info, batch, state.states)
        np.testing.assert_array_equal(words(info["final_states"]), np.asarray(batch.final_states))
        np.testing.assert_array_equal(np.asarray(info["invalid"]), np.asarray(batch.invalid))


@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_jax_jit_and_rollouts(name):
    jax, rj, _ = jax_of()
    table = rl.TaskTable([load(name)])
    batches = pool_of(table)
    env = rj.Env(table, device="cuda", max_steps=LIMIT, costs=True)
    start = env.reset(SEED, np.zeros(N, np.int32))[0]
    step = jax.jit(lambda s: env.step(SEED, s))
    step(start)  # compiles
    state, results = start, []
    with no_host_waits(env.fast, first=True):
        for _ in range(5):
            state, _, reward, terminated, truncated, info = step(state)
            results.append((reward, terminated, truncated, info, state.states))
    for (reward, terminated, truncated, info, states), batch in zip(results, batches):
        jax_same(reward, terminated, truncated, info, batch, states)
    _, rollout = jax.jit(lambda s: env.rollout(SEED, s, STEPS))(start)
    for field in ("drawn", "schema", "terminated", "reward", "cost"):
        want = np.stack([np.asarray(getattr(b, field)) for b in batches])
        np.testing.assert_array_equal(np.asarray(getattr(rollout, field)), want, err_msg=field)
    np.testing.assert_array_equal(words(rollout.states), np.stack([np.asarray(b.states) for b in batches]))


def test_jax_a_suite():
    _, rj, _ = jax_of()
    suite = suite_of()
    ids = np.arange(N, dtype=np.int32) % 4
    pool = rl.CpuEnvPool(suite, N, seed=SEED, sampler=None, max_steps=LIMIT, costs=True)
    pool.reset(task_ids=ids)
    env = rj.Env(suite, device="cuda", sampler=None, max_steps=LIMIT, costs=True)
    state = env.reset(SEED, ids)[0]
    for _ in range(STEPS):
        state, _, reward, terminated, truncated, info = env.step(SEED, state)
        jax_same(reward, terminated, truncated, info, pool.step(), state.states)


def test_jax_masks_and_refusals():
    jax, rj, gpu = jax_of()
    table = rl.TaskTable([load("tires")])
    suite = rl.TaskSuite.group([load("tires"), load("relay")])
    rows = halves(np.array(rl.CpuEnvPool(table, 2).reset().states))
    binding = np.zeros((2, table.label_width), np.int32)
    for masked, ids in ((table, None), (suite, np.zeros(2, np.int32)), (load("tires"), None)):
        for call in (lambda x: rj.applicable_schemas(masked, x, ids),
                     lambda x: rj.applicable_objects(masked, x, 0, None, 0, ids),
                     lambda x: rj.is_applicable(masked, x, 0, binding, ids)):
            want, got = (call(jax.device_put(rows, d))[0] for d in (jax.devices("cpu")[0], gpu))
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    states = jax.device_put(rows, gpu)
    for refused in (lambda: rj.expand(table, states, 4, capacity=64),
                    lambda: rj.RandomWalks(table, 1, 1, device="cuda"),
                    lambda: rj.evaluate(table, None, max_steps=3, device="cuda"),
                    lambda: rj.BatchSearch(table, "gbfs", searches=2, device="cuda")):
        with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
            refused()
