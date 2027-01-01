"""The torch and JAX environments of probabilistic tasks on CUDA give the arrays of the CPU ones, whose draws
test_probabilistic_env.py compares with the task: over successor indices, labels, the random policy, goals, paths,
rollouts (eager, captured and under jit), suites and two GPUs, without waiting for the device."""

import numpy as np
import pytest

from conftest import cuda_graph, no_host_waits
from probabilistic_steps import CASE_RUNS, ENVS, SEED, load, options_of, trajectory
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


def test_masks():
    device = gpu_device()
    table = rl.TaskTable([load("tires")])
    suite = rl.TaskSuite.group([load("tires"), load("relay")])
    states = np.array(rl.CpuEnvPool(table, 4).reset().states).astype(np.int64)
    for masked, ids in ((table, None), (suite, np.zeros(4, np.int32))):
        args = [torch.from_numpy(states), None if ids is None else torch.from_numpy(ids)]
        on_device = [None if x is None else x.to(device) for x in args]
        got = rl.applicable_schemas(masked, *on_device)
        assert got.shape == (4, table.num_schemas) and torch.equal(got.cpu(), rl.applicable_schemas(masked, *args))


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
