"""The actions in observations and encodings, evaluate and walks of probabilistic tasks on CUDA give the arrays of the
CPU, which test_probabilistic_use{,_torch,_jax}.py compare with the task, and two GPUs run the parts of an
evaluation."""

import numpy as np
import pytest

from conftest import assert_same, cuda_graph, no_host_waits
from probabilistic_steps import load
from probabilistic_use import (check_mixed, check_mixed_actions, check_rows, collate, labels_of, mixed_suite,
                               reached_states, same_evaluation, same_starts)
from test_rl_table import gpu_device

torch = pytest.importorskip("torch")
mymyr = pytest.importorskip("mymyr")
from mymyr import encoding, rl  # noqa: E402
from mymyr.rl import torch as rt  # noqa: E402

N, SEED, LIMIT = 6, 3, 30


def words(states):
    return np.ascontiguousarray(states.cpu().numpy()).astype(np.uint64)


def effects_without_successors(table):
    """A definition with a node per action, which the device encodes through its call operator."""
    spec = encoding.EncodingSpec()
    predicate, actions = spec.each_domain_predicate(static=False), spec.actions
    facts = spec.state.facts(predicate)
    spec.relation(predicate.name, facts, facts.objects)
    of = actions.of(spec.each_normalized_action_family())
    move = spec.entities("move", of)
    spec.relation("does_" + spec.each_normalized_action_family().name, of, move[of] + of.objects)
    return encoding.FlatRelationEncoder(table, spec=spec)


def encoder_of(kind, table):
    if kind == "definition":
        return effects_without_successors(table)
    return encoding.FlatRelationEncoder(table)


@pytest.mark.parametrize("path", ["auto", "general"])
@pytest.mark.parametrize("kind", ["flat", "definition"])
@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_observations_with_actions(name, bounded, kind, path):
    device = gpu_device()
    table = rl.TaskTable([load(name)])
    encoder = encoder_of(kind, table)
    capacities = encoder.capacity_bounds(table, N) if bounded else None
    envs = [rt.BatchedEnv(table, N, device=d, seed=SEED, max_steps=LIMIT, observation=encoder,
                          obs_capacities=capacities, obs_actions=True, path=path if d != "cpu" else "auto")
            for d in ("cpu", device)]
    for env in envs:
        env.reset()
    for _ in range(8):
        host, there = (env.observation() for env in envs)
        check_rows(there.actions, labels_of(load(name), table, words(envs[0].states)))
        assert there.action_visited is None
        assert_same(there.encoding, host.encoding)
        for env in envs:
            env.step(env.random_actions())
    rows, ids = envs[1].states, envs[1].task_ids
    batch = encoder.encode(rows, ids, actions=True, capacities=capacities)
    check_rows(batch.action_rows, labels_of(load(name), table, words(envs[0].states)))
    assert_same(batch, encoder.encode(words(envs[0].states), actions=True, capacities=capacities))
    envs[1].check_errors()


def test_captured_steps_with_actions():
    device = gpu_device()
    table = rl.TaskTable([load("tires")])
    encoder = encoding.FlatRelationEncoder(table)
    capacities = encoder.capacity_bounds(table, N)
    envs = [rt.BatchedEnv(table, N, device=d, seed=SEED, max_steps=LIMIT, observation=encoder,
                          obs_capacities=capacities, obs_actions=True) for d in ("cpu", device)]
    for env in envs:
        env.reset()
        env.step(None)
    stream = torch.cuda.Stream(device)
    with torch.cuda.stream(stream):
        envs[1].observation()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    saved = envs[1].state_dict()
    with torch.cuda.stream(stream):
        envs[1].step(None)
    envs[1].load_state_dict(saved)
    with no_host_waits(first=True), cuda_graph(graph, stream=stream):
        step = envs[1].step(None)
    for _ in range(4):
        graph.replay()
        torch.cuda.current_stream(device).wait_stream(stream)
        host = envs[0].step(None)
        assert torch.equal(step.drawn.cpu(), host.drawn)
        want = envs[0].observation()
        assert_same(step.obs, want.encoding)
        check_rows(step.actions, labels_of(load("tires"), table, words(envs[0].states)))
    envs[1].check_errors()


@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "capacities"])
def test_a_suite(bounded):
    device = gpu_device()
    suite = rl.TaskSuite.group([load("tires"), load("relay")])
    encoder = encoding.SuiteEncoder(suite)
    capacities = ([e.capacity_bounds(t, N) for e, t in zip(encoder.encoders, suite.tables)] if bounded else None)
    envs = [rt.BatchedEnv(suite, N, device=d, seed=SEED, sampler=None, max_steps=LIMIT, observation=encoder,
                          obs_capacities=capacities, obs_actions=True) for d in ("cpu", device)]
    ids = torch.arange(N, dtype=torch.int32) % 2
    for env in envs:
        env.reset(task_ids=ids.to(env.device))
    for _ in range(6):
        host, there = (env.observation() for env in envs)
        for d, (a, b) in enumerate(zip(there.actions, host.actions)):
            assert a.succ_hash is None and a.noop is None
            count = int(b.offsets[-1])
            for name in ("schema", "binding"):
                assert torch.equal(getattr(a, name)[:count].cpu(), getattr(b, name)[:count])
            assert int(there.encoding.batches[d].num_graphs) == int(host.encoding.batches[d].num_graphs)
        for env in envs:
            env.step(env.random_actions())
    envs[1].check_errors()


def test_evaluate_a_mixed_suite():
    device = gpu_device()
    suite = mixed_suite()
    got = rt.evaluate(suite, None, episodes=4, max_steps=LIMIT, seed=SEED, device=device)
    same_evaluation(got, rl.evaluate(suite, None, episodes=4, max_steps=LIMIT, seed=SEED))
    check_mixed(got, suite)

    def policy(env, obs):
        check_mixed_actions(obs.actions)
        return torch.zeros(len(obs.count), dtype=torch.int64, device=device)

    rt.evaluate(suite, policy, episodes=2, max_steps=5, seed=SEED, device=device,
                observation=encoding.SuiteEncoder(suite), obs_actions=True).validate()
    jax, rj, gpu = jax_of()
    got = rj.evaluate(suite, None, episodes=4, max_steps=LIMIT, seed=SEED, device=gpu)
    same_evaluation(got, rl.evaluate(suite, None, episodes=4, max_steps=LIMIT, seed=SEED))
    check_mixed(got, suite)


@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "capacities"])
def test_collate_actions(bounded):
    device = gpu_device()
    task = load("tires")
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table)
    rows = reached_states("tires")
    capacities = encoder.capacity_bounds(table, len(rows)) if bounded else None
    there = torch.from_numpy(rows.astype(np.int64)).to(device)
    got = collate(encoder, there, capacities)
    check_rows(got.actions, labels_of(task, table, rows))
    assert_same(got.graphs, collate(encoder, rows, capacities).graphs)
    with pytest.raises(ValueError, match="mymyr: FlatTransitionEncoder.encode: the task is probabilistic"):
        encoding.FlatTransitionEncoder(table).encode(there)


def test_device_planners_are_refused_by_name():
    device = gpu_device()
    from mymyr import cuda

    task = load("tires")
    table = rl.TaskTable([task])
    for call, made in (("TreeSearch", lambda: rt.TreeSearch(table, device=device)),
                       ("IwLookahead", lambda: rt.IwLookahead(table, device=device)),
                       ("rollouts", lambda: cuda.rollouts(task, [1, 2])),
                       ("batched_iw1", lambda: cuda.batched_iw1(task, [task.initial_state])),
                       ("batched_iw1", lambda: cuda.batched_iw1(table, [task.initial_state])),
                       ("liw", lambda: cuda.liw(table, [task.initial_state], landmarks=None))):
        with pytest.raises(ValueError, match=f"mymyr: {call}: the task is probabilistic"):
            made()


@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_evaluate(name):
    device = gpu_device()
    task = load(name)
    want = rl.evaluate(task, None, episodes=16, max_steps=LIMIT, seed=SEED)
    got = rt.evaluate(task, None, episodes=16, max_steps=LIMIT, seed=SEED, device=device, num_envs=5, chunk=4)
    same_evaluation(got, want)
    got.validate()
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table)
    of = dict(episodes=8, max_steps=10, seed=SEED, observation=encoder, obs_actions=True)
    first = rt.evaluate(table, lambda env, obs: torch.zeros(len(obs.count), dtype=torch.int64, device=device),
                        device=device, obs_capacities=encoder.capacity_bounds(table, 8), **of)
    same_evaluation(first, rl.evaluate(table, lambda pool, obs: np.zeros(len(obs.count), np.int64), **of))


def test_evaluate_on_two_gpus():
    gpu_device()
    if torch.cuda.device_count() < 2:
        pytest.skip("one visible GPU")
    task = load("tires")
    want = rl.evaluate(task, None, episodes=16, max_steps=LIMIT, seed=SEED)
    parts = [rt.evaluate(task, None, episodes=16, max_steps=LIMIT, seed=SEED, device=torch.device("cuda", r),
                         part=(r, 2)) for r in range(2)]
    same_evaluation(rl.Evaluation.merge(parts), want)


@pytest.mark.parametrize("name", ["tires", "courier"])
def test_walks(name):
    device = gpu_device()
    task = load(name)
    want = rl.RandomWalks(task, 12, 8, 4, seed=SEED)
    got = rt.RandomWalks(task, 12, 8, 4, seed=SEED, device=device)
    for _ in range(2):
        same_starts(got(prefix=5, length=3, atoms=2), want(prefix=5, length=3, atoms=2))
    captured = got.capture(prefix=5, length=3, atoms=2)
    for _ in range(3):
        starts = captured.replay()
        torch.cuda.synchronize(device)
        same_starts(starts, want(prefix=5, length=3, atoms=2))
    got.check_errors()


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


@pytest.mark.parametrize("name", ["tires", "courier", "pump"])
def test_jax_observations_with_actions(name):
    jax, rj, gpu = jax_of()
    task = load(name)
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table)
    capacities = encoder.capacity_bounds(table, N)
    env = rj.Env(table, device=gpu, max_steps=LIMIT, observation=encoder, obs_capacities=capacities, obs_actions=True)
    state, observation = env.reset(SEED, np.zeros(N, np.int32))
    step = jax.jit(env.step)
    for _ in range(6):
        rows = np.asarray(state.states).copy().view(np.uint64)
        want = labels_of(task, table, rows)
        check_rows(observation.actions, want)
        assert_same(observation.encoding, encoder.encode(rows, actions=want, capacities=capacities))
        state, observation, *_ = step(SEED, state, np.zeros(N, np.int32))
    env.check_errors()


@pytest.mark.parametrize("name", ["tires", "pump"])
def test_jax_evaluate_and_walks(name):
    jax, rj, gpu = jax_of()
    task = load(name)
    want = rl.evaluate(task, None, episodes=16, max_steps=LIMIT, seed=SEED)
    same_evaluation(rj.evaluate(task, None, episodes=16, max_steps=LIMIT, seed=SEED, device=gpu, num_envs=5), want)
    if name == "pump":  # (its goal is numeric: no walks)
        return
    walks = rl.RandomWalks(task, 12, 8, 4, seed=SEED)
    there = rj.RandomWalks(task, 8, 4, device=gpu)
    for call in range(2):
        same_starts(there(SEED, 12, prefix=5, length=3, atoms=2, call=call), walks(prefix=5, length=3, atoms=2))
