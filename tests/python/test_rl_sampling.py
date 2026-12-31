"""Instance curricula are deterministic, independent of batch layout and safe in compiled framework loops."""

import importlib.util
import itertools
import math
import pathlib
from fractions import Fraction

import numpy as np
import pytest

import mymyr
from mymyr import rl
from mymyr._core import _rl
from mymyr.rl import _sampling


@pytest.fixture(scope="module")
def tasks():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    domain = mymyr.Domain.from_string("""
    (define (domain toggles)
      (:requirements :strips :negative-preconditions)
      (:predicates (p) (q))
      (:action up :parameters () :precondition (not (p)) :effect (p))
      (:action down :parameters () :precondition (p) :effect (not (p))))
    """)
    return [mymyr.Task(domain.instantiate_string(f"""
        (define (problem instance{index}) (:domain toggles) (:init {initial}) (:goal (q)))
    """)) for index, initial in enumerate(["", "(p)"])]


@pytest.fixture(scope="module")
def table(tasks):
    return rl.TaskTable(tasks)


def _table_of(tasks, instances):
    return rl.TaskTable([tasks[i % 2] for i in range(instances)])


@pytest.mark.parametrize("weights", [[1], [-1, 2], [0, 0], [np.nan, 1], [np.inf, 1]])
def test_sampler_rejects_invalid_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        rl.InstanceSampler(2, weights)


def _weights(*sizes):
    """Weights of many sizes and ranges: random ones, over many orders of magnitude, equal, mostly zeros, subnormal."""
    rng = np.random.default_rng(3)
    for n in sizes or (1, 2, 3, 7, 64, 1000, 4096):
        kinds = (rng.random(n), rng.lognormal(0, 8, n), np.full(n, 1 / 3), rng.random(n) * (rng.random(n) < 0.2),
                 np.exp2(rng.integers(-1074, 1023, n).astype(np.float64)), rng.integers(0, 9, n) * 5e-324)
        for weights in kinds:
            if weights.max() == 0:
                weights[rng.integers(n)] = 5e-324
            yield weights


def _exact_table(weights):
    """The table of a distribution by its definition, in fractions."""
    top = math.frexp(max(weights))[1]
    units = [int(Fraction(float(w)) * Fraction(2) ** (32 - top)) for w in weights]  # the largest takes 32 bits
    total = sum(units)
    return [min((c * 2**32 + total - 1) // total, 2**32 - 1) for c in itertools.accumulate(units)]


def test_thresholds_are_the_exact_cumulative_distribution():
    for weights in _weights():
        table = rl.InstanceSampler(len(weights), weights).thresholds
        assert table.dtype == np.uint32 and not table.flags.writeable
        assert table.tolist() == _exact_table(weights)
        single = np.minimum(weights, 3e38).astype(np.float32)
        if single.max() > 0:
            assert _rl._instance_thresholds(len(single), single).tolist() == _exact_table(single)
    for n in (1, 2, 3, 1000, 4096):
        equal = rl.InstanceSampler(n).thresholds
        assert equal.tolist() == [min(-(-(i << 32) // n), 2**32 - 1) for i in range(1, n + 1)]
        assert np.array_equal(equal, rl.InstanceSampler(n, np.full(n, 0.1)).thresholds)


def test_draws_are_the_first_instance_above_the_hash():
    """Every framework draws the first instance whose threshold is above the hash, also at the thresholds; an instance
    without weight is never drawn, and no table draws outside the instances."""
    torch, jnp = pytest.importorskip("torch"), pytest.importorskip("jax.numpy")

    def draws(table, bits):
        got = _sampling._pick(table, bits.astype(np.uint64))
        assert got.dtype == np.int32
        yield got
        table, wide = torch.from_numpy(table.astype(np.int64)), torch.from_numpy(bits.astype(np.int64))
        for device in _devices():
            got = _sampling._pick(table.to(device), wide.to(device))
            assert got.dtype == torch.int32
            yield got.cpu().numpy()
        got = _sampling._pick(jnp.asarray(table.numpy().astype(np.uint32)), jnp.asarray(bits))
        assert got.dtype == jnp.int32
        yield np.asarray(got)

    random = np.random.default_rng(4).integers(0, 2**32, 512, np.uint32)
    for weights in _weights():
        if len(weights) > 64:
            continue
        table = rl.InstanceSampler(len(weights), weights).thresholds
        near = np.concatenate([table, table - np.uint32(1), table + np.uint32(1)])
        bits = np.concatenate([random, near, np.array([0, 2**32 - 2, 2**32 - 1], np.uint32)])
        expected = (table[None] <= np.minimum(bits, 2**32 - 2)[:, None]).sum(1)
        assert (weights[expected] > 0).all()
        for got in draws(table, bits):
            assert np.array_equal(got, expected)
    for table in ([0] * 5, [2**32 - 1] * 5, [9, 3, 7, 1, 0]):
        for got in draws(np.array(table, np.uint32), random):
            assert got.min() >= 0 and got.max() < 5


def test_equal_weights_draw_what_uniform_sampling_draws():
    env_ids = np.arange(4096, dtype=np.uint32)
    for n in (1, 2, 3, 7, 1000, 4096):
        uniform, weighted = rl.InstanceSampler(n), rl.InstanceSampler(n, np.full(n, 3.0))
        assert np.array_equal(uniform.sample(5, env_ids, env_ids % 9), weighted.sample(5, env_ids, env_ids % 9))


def test_numpy_sampler_distribution_and_streams():
    streams = np.arange(20000, dtype=np.uint32)
    counts = np.zeros_like(streams)
    uniform = rl.InstanceSampler(4)
    draws = uniform.sample(37, streams, counts)
    assert draws.dtype == np.int32
    assert np.all(np.abs(np.bincount(draws) / len(draws) - 0.25) < 0.02)
    assert np.array_equal(draws, np.concatenate([
        uniform.sample(37, streams[:123], counts[:123]), uniform.sample(37, streams[123:], counts[123:])
    ]))
    assert not np.array_equal(draws, uniform.sample(37, streams, counts + 1))
    weighted = rl.InstanceSampler(4, [0, 1, 0, 3]).sample(37, streams, counts)
    assert set(weighted) == {1, 3}
    assert abs(np.mean(weighted == 3) - 0.75) < 0.02
    high_seed = uniform.sample(2**40 + 37, streams, counts)
    assert not np.array_equal(draws, high_seed)


# instances -> the uniform draws of seed 2**40 + 7 for the env ids 5 .. 12 and the reset counters 0 .. 7
UNIFORM_DRAWS = {
    2: [0, 1, 0, 1, 1, 0, 0, 0],
    3: [0, 2, 0, 2, 2, 0, 1, 1],
    7: [1, 6, 1, 5, 5, 0, 2, 3],
    1000: [170, 861, 207, 724, 740, 62, 407, 484],
    4096: [699, 3527, 849, 2968, 3033, 254, 1669, 1985],
    2**31 - 1: [366679413, 1849578971, 445258519, 1556226384, 1590489794, 133339174, 875076289, 1041060284],
}


def test_uniform_draws_are_fixed():
    """The default sampler's draws are part of what a seed means: runs with the same seed repeat across versions."""
    env_ids, counters = np.arange(5, 13, dtype=np.uint32), np.arange(8, dtype=np.uint32)
    for instances, expected in UNIFORM_DRAWS.items():
        sampler = rl.InstanceSampler(instances)
        assert sampler.sample(2**40 + 7, env_ids, counters).tolist() == expected
        torch = pytest.importorskip("torch")
        for device in _devices():
            ids, counts = (torch.from_numpy(x.astype(np.int64)).to(device) for x in (env_ids, counters))
            assert sampler.sample(2**40 + 7, ids, counts).tolist() == expected
        jnp = pytest.importorskip("jax.numpy")
        assert np.asarray(sampler.sample(2**40 + 7, jnp.asarray(env_ids), jnp.asarray(counters))).tolist() == expected


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_torch_numpy_sampling_and_compile():
    torch = pytest.importorskip("torch")
    for sampler in [rl.InstanceSampler(5), rl.InstanceSampler(5, [0, 1, 0, 3, 2])]:
        streams = np.arange(256, dtype=np.uint32)
        counters = streams % 7
        expected = sampler.sample(2**40 + 3, streams, counters)
        run = torch.compile(lambda ids, draws: sampler.sample(2**40 + 3, ids, draws), backend="eager", fullgraph=True)
        result = run(torch.from_numpy(streams.astype(np.int64)), torch.from_numpy(counters.astype(np.int64)))
        assert np.array_equal(result.numpy(), expected)


def test_batched_sampler_partial_reset_and_reseed(table):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    whole = rt.BatchedEnv(table, 32, seed=9, max_steps=1)
    first = rt.BatchedEnv(table, 11, seed=9, max_steps=1)
    second = rt.BatchedEnv(table, 21, seed=9, max_steps=1, first_env=11)
    assert torch.equal(whole.task_ids, torch.cat([first.task_ids, second.task_ids]))
    mask = torch.arange(32) % 3 == 0
    before_ids, before_counts = whole.task_ids.clone(), whole.reset_counts.clone()
    whole.reset(mask)
    first.reset(mask[:11])
    second.reset(mask[11:])
    assert torch.equal(whole.task_ids, torch.cat([first.task_ids, second.task_ids]))
    assert torch.equal(whole.task_ids[~mask], before_ids[~mask])
    assert torch.equal(whole.reset_counts, before_counts + mask.int())
    for _ in range(3):
        whole.step()
        first.step()
        second.step()
        assert torch.equal(whole.task_ids, torch.cat([first.task_ids, second.task_ids]))
    whole.set_seed(9)
    whole.reset()
    fresh = rt.BatchedEnv(table, 32, seed=9, max_steps=1)
    assert torch.equal(whole.task_ids, fresh.task_ids)
    expected = whole.reset_counts.clone()
    whole.reset(mask, task_ids=torch.ones(32, dtype=torch.int32))
    assert bool((whole.task_ids[mask] == 1).all())
    assert torch.equal(whole.reset_counts, expected + mask.int())


def _devices():
    torch = pytest.importorskip("torch")
    return ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("weights", [None, [3, 1]])
def test_native_draws_are_the_samplers_in_every_environment(table, weights):
    """The torch BatchedEnv (CPU and device, eager and captured), the JAX Env and the CpuEnvPool draw their resets'
    and autoresets' instances natively: InstanceSampler.sample(seed, env id, the env's reset counter), with a seed past
    2^32, env ids from first_env and the counters crossing their 2^32 wrap."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    sampler = rl.InstanceSampler(2, weights)
    n, first, seed = 24, 5, 2**40 + 7
    env_ids = np.arange(first, first + n, dtype=np.uint32)

    def draws(counters):
        return sampler.sample(seed, env_ids, np.asarray(counters, np.uint32)).tolist()

    counters = np.zeros(n, np.int64)
    expected = [draws(counters)]  # the start, then every step autoresets every env (max_steps 1)
    for _ in range(6):
        counters += 1
        expected.append(draws(counters))
    for device in _devices():
        env = rt.BatchedEnv(table, n, device=device, seed=seed, max_steps=1, sampler=sampler, first_env=first)
        assert env.task_ids.tolist() == expected[0]
        for k in range(1, 4):
            env.step()
            assert env.task_ids.tolist() == expected[k], (device, k)
        assert env.reset_counts.tolist() == [4] * n
        # a counter at its wrap: the draws continue with counter 0
        env.reset_counts.fill_(-1)
        env.reset()
        assert env.task_ids.tolist() == sampler.sample(seed, env_ids, np.full(n, 2**32 - 1, np.uint32)).tolist()
        assert env.reset_counts.tolist() == [0] * n
        env.step()
        assert env.task_ids.tolist() == expected[0]
        if env.capturable:
            env.set_seed(seed)
            env.reset()
            rollout = env.capture(3)
            env.set_seed(seed)
            env.reset()
            result = rollout.replay()
            torch.cuda.synchronize()
            assert result.task_ids.tolist() == expected[1:4]
    if "jax" in _jax_platforms():
        jax = pytest.importorskip("jax")
        rj = pytest.importorskip("mymyr.rl.jax")
        jenv = rj.Env(table, max_steps=1, sampler=sampler)
        state, _ = jenv.reset(seed, n, first_env=first)
        assert np.asarray(state.task_ids).tolist() == expected[0]
        step = jax.jit(lambda s: jenv.step(11, s)[0])
        for k in range(1, 4):
            state = step(state)
            assert np.asarray(state.task_ids).tolist() == expected[k]
        assert np.asarray(state.reset_counts).tolist() == [4] * n
    pool = rl.CpuEnvPool(table, num_envs=n, threads=2, seed=seed, max_steps=1, sampler=sampler, first_env=first)
    for k in range(4):  # the constructor's start drew counter 0: the reset draws counter 1
        batch = pool.reset() if k == 0 else pool.step(actions=np.zeros(n, np.int64))
        assert np.asarray(batch.task_ids)[np.argsort(np.asarray(batch.env_ids))].tolist() == expected[k + 1]


def _jax_platforms():
    try:
        import jax  # noqa: F401
    except ImportError:
        return ()
    return ("jax",)


def test_reset_counters_are_mutated_arguments_of_the_ops():
    """The native step and reset advance the reset counters in place: a mutated argument of mymyr::step,
    mymyr::step_sync and mymyr::reset (so their autograd versions bump with the other environment tensors)."""
    pytest.importorskip("torch")
    pytest.importorskip("mymyr.rl.torch")
    import torch

    for op in (torch.ops.mymyr.step.default, torch.ops.mymyr.step_sync.default, torch.ops.mymyr.reset.default):
        written = [a.name for a in op._schema.arguments if a.alias_info is not None and a.alias_info.is_write]
        assert "reset_counts" in written, op


@pytest.mark.parametrize("weights", [None, [1, 3]])
@pytest.mark.parametrize("threads", [1, 3])
def test_pool_samples_the_batched_envs_instances(table, weights, threads):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    sampler = "auto" if weights is None else rl.InstanceSampler(2, weights)
    n = 12
    env = rt.BatchedEnv(table, n, seed=5, max_steps=2, sampler=sampler)
    pool = rl.CpuEnvPool(table, num_envs=n, threads=threads, seed=5, max_steps=2, sampler=sampler)
    assert (pool.sampler is not None) and pool.sampler.num_instances == 2

    def ids(batch):
        return np.asarray(batch.task_ids)[np.argsort(np.asarray(batch.env_ids))].tolist()

    env.reset()
    assert ids(pool.reset()) == env.task_ids.tolist()
    mask = np.arange(n) % 4 == 1
    env.reset(torch.from_numpy(mask))
    part = pool.reset(env_ids=np.flatnonzero(mask).astype(np.uint32))
    assert ids(part) == env.task_ids[torch.from_numpy(mask)].tolist()
    for _ in range(7):  # max_steps 2: the truncations autoreset into sampled instances
        env.step(torch.zeros(n, dtype=torch.int64))
        assert ids(pool.step(actions=np.zeros(n, np.int64))) == env.task_ids.tolist()
    # explicit ids override the draw and still advance the row's counter, as in BatchedEnv
    env.reset(torch.from_numpy(mask), task_ids=torch.ones(n, dtype=torch.int32))
    pool.reset(env_ids=np.flatnonzero(mask).astype(np.uint32), task_ids=np.ones(int(mask.sum()), np.int32))
    env.reset()
    assert ids(pool.reset()) == env.task_ids.tolist()
    fixed = rl.CpuEnvPool(table, num_envs=4, max_steps=1, sampler=None)
    assert fixed.sampler is None
    assert ids(fixed.reset()) == [0, 0, 0, 0]
    assert ids(fixed.reset(task_ids=np.array([1, 0, 1, 0], np.int32))) == [1, 0, 1, 0]
    assert ids(fixed.step(actions=np.zeros(4, np.int64))) == [1, 0, 1, 0]


@pytest.mark.parametrize("weights", [None, [1, 3]])
def test_pool_instances_are_the_numpy_samplers_draws(table, weights):
    """The pool's resets and autoresets draw InstanceSampler.sample(seed, env id, the env's reset counter); the
    constructor's start takes counter 0 and every reset or autoreset of an env advances its counter."""
    sampler = rl.InstanceSampler(2, weights)
    n = 16
    pool = rl.CpuEnvPool(table, num_envs=n, threads=3, seed=9, max_steps=1, sampler=sampler)
    env_ids = np.arange(n, dtype=np.uint32)

    def ids(batch):
        return np.asarray(batch.task_ids)[np.argsort(np.asarray(batch.env_ids))]

    def draws(k):
        return sampler.sample(9, env_ids, np.full(n, k, np.uint32))

    assert np.array_equal(ids(pool.reset()), draws(1))
    for k in range(2, 6):  # max_steps 1: every step autoresets each env into its next draw
        assert np.array_equal(ids(pool.step(actions=np.zeros(n, np.int64))), draws(k))


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_batched_sampler_compiled_autoreset_and_fixed_ids(table):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    eager = rt.BatchedEnv(table, 16, seed=3, max_steps=1)
    compiled = rt.BatchedEnv(table, 16, seed=3, max_steps=1)
    run = torch.compile(lambda: compiled.step(), backend="eager", fullgraph=True)
    for _ in range(4):
        eager.step()
        run()
        assert torch.equal(compiled.task_ids, eager.task_ids)
        assert torch.equal(compiled.reset_counts, eager.reset_counts)
    fixed = rt.BatchedEnv(table, 16, task_ids=[1] * 16, max_steps=1)
    fixed.reset()
    fixed.step()
    assert fixed.task_ids.tolist() == [1] * 16
    weighted = rt.BatchedEnv(table, 16, sampler=rl.InstanceSampler(2, [0, 1]), max_steps=1)
    weighted.step()
    assert weighted.task_ids.tolist() == [1] * 16


@pytest.mark.needs_gil
def test_planning_sampler_rollout_and_external_curriculum(table):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchrl")
    rt = pytest.importorskip("mymyr.rl.torch")
    from tensordict import TensorDict

    env = rt.PlanningEnv(table, 16, seed=4, max_steps=1)
    rollout = env.rollout(8, break_when_any_done=False)
    assert torch.unique(rollout["task_id"]).tolist() == [0, 1]
    assert bool((rollout["task_id"][:, 1:] != rollout["task_id"][:, :-1]).any())
    mask = torch.arange(16) % 2 == 0
    previous = env.batched.task_ids.clone()
    out = env.reset(TensorDict({
        "_reset": mask.unsqueeze(-1), "task_id": torch.zeros(16, dtype=torch.int64),
        "next_task_id": torch.ones(16, dtype=torch.int64),
    }, batch_size=[16]))
    assert bool((env.batched.task_ids[mask] == 1).all())
    assert torch.equal(env.batched.task_ids[~mask], previous[~mask])
    assert bool((out["task_id"][mask] == 1).all())
    env.reset(task_ids=torch.zeros(16, dtype=torch.int32))
    assert env.batched.task_ids.tolist() == [0] * 16


@pytest.mark.parametrize("weights", [None, [0, 1, 0, 3, 2]])
def test_jax_sampling_jit_vmap_and_scan(weights):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    sampler = rl.InstanceSampler(5, weights)
    streams = np.arange(256, dtype=np.uint32)
    counts = streams % 7
    expected = sampler.sample(2**40 + 3, streams, counts)
    run = jax.jit(lambda ids, draws: sampler.sample(2**40 + 3, ids, draws))
    assert np.array_equal(np.asarray(run(jnp.asarray(streams), jnp.asarray(counts))), expected)
    mapped = jax.jit(jax.vmap(lambda ids, draws: sampler.sample(2**40 + 3, ids, draws)))
    assert np.array_equal(np.asarray(mapped(jnp.asarray(streams.reshape(4, 64)), jnp.asarray(counts.reshape(4, 64)))),
                          expected.reshape(4, 64))

    def advance(counters, _):
        return counters + 1, sampler.sample(3, jnp.asarray(streams), counters)

    _, values = jax.jit(lambda: jax.lax.scan(advance, jnp.asarray(counts), None, length=4))()
    assert np.array_equal(np.asarray(values), np.stack([sampler.sample(3, streams, counts + step) for step in range(4)]))


def test_jax_env_sampler_partial_reset_autoreset_and_reseed(table):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    rj = pytest.importorskip("mymyr.rl.jax")
    env = rj.Env(table, max_steps=1)
    whole, _ = jax.jit(lambda key: env.reset(key, 32))(jax.random.key(9))
    first, _ = env.reset(9, 11)
    second, _ = env.reset(9, 21, first_env=11)
    assert np.array_equal(np.asarray(whole.task_ids), np.concatenate([first.task_ids, second.task_ids]))
    mask = jnp.arange(32) % 3 == 0
    whole, _ = jax.jit(env.reset_where)(whole, mask)
    first, _ = env.reset_where(first, mask[:11])
    second, _ = env.reset_where(second, mask[11:])
    assert np.array_equal(np.asarray(whole.task_ids), np.concatenate([first.task_ids, second.task_ids]))

    def advance(state, _):
        next_state, *_ = env.step(123, state)
        return next_state, next_state.task_ids

    result, values = jax.jit(lambda state: jax.lax.scan(advance, state, None, length=4))(whole)
    assert np.array_equal(np.asarray(result.reset_counts), np.asarray(whole.reset_counts) + 4)
    assert set(np.asarray(values).flat) == {0, 1}
    restarted, _ = jax.jit(lambda state: env.reset_where(state, jnp.ones(32, jnp.bool_), key=9))(result)
    fresh, _ = env.reset(9, 32)
    assert np.array_equal(restarted.task_ids, fresh.task_ids)
    override, _ = jax.jit(lambda state: env.step(7, state, next_task_ids=jnp.ones(32, jnp.int32))[0:2])(result)
    assert np.asarray(override.task_ids).tolist() == [1] * 32
    halves = jax.tree.map(lambda array: array.reshape(2, 16, *array.shape[1:]), whole)
    mapped, *_ = jax.jit(jax.vmap(lambda state: env.step(123, state)))(halves)
    expected, *_ = env.step(123, whole)
    assert np.array_equal(np.asarray(mapped.task_ids).reshape(-1), expected.task_ids)
    alternate_key, *_ = env.step(999, whole)
    assert np.array_equal(alternate_key.task_ids, expected.task_ids)


def test_environment_rejects_mismatched_sampler(table):
    rt = pytest.importorskip("mymyr.rl.torch")
    with pytest.raises(ValueError, match="instance count"):
        rt.BatchedEnv(table, 2, sampler=rl.InstanceSampler(3))
    with pytest.raises(ValueError, match="sampler must"):
        rt.BatchedEnv(table, 2, sampler="unknown")


def test_jax_weighted_and_disabled_sampling(table):
    pytest.importorskip("jax")
    rj = pytest.importorskip("mymyr.rl.jax")
    weighted = rj.Env(table, sampler=rl.InstanceSampler(2, [0, 1]), max_steps=1)
    state, _ = weighted.reset(3, 16)
    state, *_ = weighted.step(7, state)
    assert np.asarray(state.task_ids).tolist() == [1] * 16
    fixed = rj.Env(table, sampler=None, max_steps=1)
    state, _ = fixed.reset(3, np.ones(16, np.int32))
    state, *_ = fixed.step(7, state)
    assert np.asarray(state.task_ids).tolist() == [1] * 16


# --------------------------------------------------------------------------- weights that change while environments run

OLD, NEW = [1.0, 0.0, 2.0, 1.0, 4.0], [0.0, 3.0, 1.0, 5.0, 0.5]
INVALID = ([1, 1, -1, 1, 1], [1, np.nan, 1, 1, 1], [1, 1, 1, 1, np.inf], [0, 0, 0, 0, 0])


def _has(module):
    return importlib.util.find_spec(module) is not None


class _Draws:
    """The draws of ``n`` environments whose k-th reset takes the weights that hold then."""

    def __init__(self, weights, n, seed=11, first=3, count=0):
        self.sampler, self.count, self.seed = rl.InstanceSampler(5, weights), count, seed
        self.env_ids = np.arange(first, first + n, dtype=np.uint32)

    def set(self, weights):
        self.sampler = rl.InstanceSampler(5, weights)

    def next(self):
        self.count += 1
        return self.sampler.sample(self.seed, self.env_ids, np.uint32(self.count - 1)).tolist()


def _paths():
    """(device, path) of the torch environments."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("mymyr.rl.torch")
    return [("cpu", "auto")] + ([("cuda:0", "auto"), ("cuda:0", "general")] if torch.cuda.is_available() else [])


def _batched(tasks, path=("cpu", "auto"), sampler=OLD, n=32, **options):
    from mymyr.rl.torch import BatchedEnv

    if isinstance(sampler, list):
        sampler = rl.InstanceSampler(5, sampler)
    options = dict(seed=11, max_steps=1, first_env=3) | options
    return BatchedEnv(_table_of(tasks, 5), n, device=path[0], path=path[1], sampler=sampler, **options)


@pytest.mark.parametrize("actions", ["index", "label"])
def test_new_weights_hold_from_the_next_reset(tasks, actions):
    """The draws after set_instance_weights are those of environments made with the new sampler, the ones before are
    the old sampler's; the running episodes and the reset counters stay."""
    torch = pytest.importorskip("torch")
    for path in _paths():
        if actions == "label" and path[1] == "general":
            continue
        env, draws = _batched(tasks, path, actions=actions), _Draws(OLD, 32)
        action = None
        if actions == "label":
            action = tuple(torch.zeros(shape, dtype=torch.int32, device=env.device)
                           for shape in (32, (32, env.label_width)))
        assert env.task_ids.tolist() == draws.next()
        for weights in (None, NEW, OLD, np.float32([1, 1, 1, 1, 1]), [0, 0, 0, 7, 0]):
            if weights is not None:
                ids, counts = env.task_ids.tolist(), env.reset_counts.tolist()
                env.set_instance_weights(weights)
                draws.set(weights)
                assert env.task_ids.tolist() == ids and env.reset_counts.tolist() == counts
            assert env.sampler.thresholds.dtype == torch.int32
            assert env.sampler.thresholds.cpu().numpy().astype(np.uint32).tolist() == draws.sampler.thresholds.tolist()
            env.step(action)
            assert env.task_ids.tolist() == draws.next(), path
            env.reset()
            assert env.task_ids.tolist() == draws.next(), path
        streams = torch.arange(3, 35, device=env.device)
        sampled = env.sampler.sample(11, streams, torch.full_like(streams, 4))
        assert sampled.tolist() == draws.sampler.sample(11, draws.env_ids, np.uint32(4)).tolist()
        env.check_errors()


def test_new_weights_in_the_host_environments(tasks):
    table, n = _table_of(tasks, 5), 24
    for threads in (1, 3):
        pool = rl.CpuEnvPool(table, num_envs=n, threads=threads, seed=11, max_steps=1, first_env=3,
                             sampler=rl.InstanceSampler(5, OLD))
        draws = _Draws(OLD, n, count=1)

        def ids(batch):
            return np.asarray(batch.task_ids)[np.argsort(np.asarray(batch.env_ids))].tolist()

        for weights in (None, NEW, np.float32(OLD)):
            if weights is not None:
                pool.set_instance_weights(weights)
                draws.set(weights)
            assert pool.sampler.thresholds.tolist() == draws.sampler.thresholds.tolist()
            assert ids(pool.reset()) == draws.next()
            assert ids(pool.step(actions=np.zeros(n, np.int64))) == draws.next()
        # a step in flight draws from the table it was sent with
        for weights in (NEW, OLD, NEW):
            pool.send(np.arange(n, dtype=np.int32), actions=np.zeros(n, np.int64))
            pool.set_instance_weights(weights)
            assert ids(pool.recv()) == draws.next()
            draws.set(weights)


def test_new_weights_in_the_gymnasium_environments(tasks):
    pytest.importorskip("gymnasium")
    from mymyr.rl.gym import Env, VectorEnv

    table = _table_of(tasks, 5)
    env = Env(table, sampler=rl.InstanceSampler(5, OLD), max_steps=1)
    vector = VectorEnv(table, 8, sampler=rl.InstanceSampler(5, OLD), max_steps=1, autoreset_mode="same_step")
    env.reset(seed=11)
    vector.reset(seed=11)
    one, many = env.task_id, vector.task_ids.tolist()
    for weights in ([0, 0, 0, 2, 0], [0.5, 0, 0, 0, 0]):
        env.set_instance_weights(weights)
        vector.set_instance_weights(weights)
        assert env.task_id == one and vector.task_ids.tolist() == many  # the running episodes stay
        env.reset()
        vector.step(np.zeros(8, np.int64))
        one, many = env.task_id, vector.task_ids.tolist()
        only = int(np.argmax(weights))
        assert one == only and many == [only] * 8
        assert env.sampler.thresholds.tolist() == vector.sampler.thresholds.tolist() == rl.InstanceSampler(
            5, weights).thresholds.tolist()


def test_sampler_attributes_are_read_only(tasks):
    table, one = _table_of(tasks, 5), _table_of(tasks, 1)
    made = [(rl.CpuEnvPool(table, 2), rl.CpuEnvPool(table, 2, sampler=None), rl.CpuEnvPool(one, 2))]
    if _has("torch"):
        from mymyr.rl.torch import BatchedEnv

        for device in _devices():
            made.append((BatchedEnv(table, 2, device=device), BatchedEnv(table, 2, device=device, sampler=None),
                         BatchedEnv(one, 2, device=device)))
    if _has("gymnasium"):
        from mymyr.rl.gym import Env, VectorEnv

        made.append((Env(table), Env(table, sampler=None), Env(one)))
        made.append((VectorEnv(table, 2), VectorEnv(table, 2, sampler=None), VectorEnv(one, 2)))
    for sampling, fixed, single in made:
        for env in (sampling, fixed, single):
            with pytest.raises(AttributeError):
                env.sampler = rl.InstanceSampler(5, NEW)
        assert sampling.sampler is not None and fixed.sampler is None and single.sampler is None
        with pytest.raises(ValueError, match="sampler"):
            fixed.set_instance_weights(NEW)
        with pytest.raises(ValueError, match="one value per instance, shape \\[5\\], not \\[3\\]"):
            sampling.set_instance_weights([1, 2, 3])
        with pytest.raises(TypeError, match="real"):
            sampling.set_instance_weights([1j] * 5)
        single.set_instance_weights([0.25])
    if _has("jax"):
        from mymyr.rl import jax as rj

        with pytest.raises(AttributeError):
            rj.Env(table).sampler = rl.InstanceSampler(5, NEW)


def test_invalid_weights_leave_the_distribution(tasks):
    table = _table_of(tasks, 5)
    host = [rl.CpuEnvPool(table, 2, sampler=rl.InstanceSampler(5, OLD))]
    if _has("torch"):
        host.append(_batched(tasks))
    if _has("gymnasium"):
        from mymyr.rl.gym import VectorEnv

        host.append(VectorEnv(table, 2, sampler=rl.InstanceSampler(5, OLD)))
    for env in host:
        before = env.sampler.thresholds.tolist()
        for weights in INVALID:
            with pytest.raises(ValueError, match="weights"):
                env.set_instance_weights(weights)
            assert env.sampler.thresholds.tolist() == before
    one = rl.CpuEnvPool(_table_of(tasks, 1), 2)
    with pytest.raises(ValueError, match="weights"):
        one.set_instance_weights([-1.0])


def test_invalid_weights_on_a_device(tasks):
    """The next check_errors reports them, and the resets draw from the weights before."""
    paths, n = _paths()[1:], 16
    if not paths:
        pytest.skip("needs a CUDA device")
    for path in paths:
        env, draws = _batched(tasks, path, n=n), _Draws(OLD, n)
        draws.next()
        for weights in INVALID:
            for convert in (np.float32, np.float64):
                env.set_instance_weights(convert(weights))
                with pytest.raises(ValueError, match="instance weights"):
                    env.check_errors()
                env.step()
                assert env.task_ids.tolist() == draws.next()
                env.check_errors()


def test_every_backend_makes_the_table_of_the_rule(tasks):
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import BatchedEnv

    for n in (1, 2, 3, 100):
        table = _table_of(tasks, n)
        envs = [BatchedEnv(table, 1, device=device, path=path, sampler="uniform") for device, path in _paths()]
        for weights in _weights(n):
            single = np.minimum(weights, 3e38).astype(np.float32)
            single[np.argmax(single)] = max(single.max(), 1e-40)
            for values in (weights, single):
                expected = _exact_table(values)
                for env in envs:
                    env.set_instance_weights(torch.from_numpy(values).to(env.device))
                    assert env._thresholds.cpu().numpy().astype(np.uint32).tolist() == expected
                    env.check_errors()


def test_weights_of_every_dtype(tasks):
    torch = pytest.importorskip("torch")
    expected = rl.InstanceSampler(5, [1, 0, 2, 0, 5]).thresholds.tolist()
    integers = [np.array([1, 0, 2, 0, 5], dtype) for dtype in (np.int64, np.uint8, np.float16, np.float32, np.float64)]
    for device in _devices():
        env = _batched(tasks, (device, "auto"))
        given = [[1, 0, 2, 0, 5], *integers, *(torch.from_numpy(x) for x in integers),
                 torch.tensor([1, 0, 2, 0, 5], dtype=torch.bfloat16, device=device),
                 torch.tensor([1.0, 9, 0, 9, 2, 9, 0, 9, 5, 9], device=device)[::2],
                 torch.tensor([1.0, 0, 2, 0, 5], device=device, requires_grad=True)]
        for weights in given:
            env.set_instance_weights(OLD)
            env.set_instance_weights(weights)
            assert env.sampler.thresholds.cpu().numpy().astype(np.uint32).tolist() == expected, weights


def test_a_batched_envs_sampler_for_another_environment(tasks):
    """An environment made with the live sampler of another takes its distribution as it is then."""
    pytest.importorskip("torch")
    for path in _paths():
        env = _batched(tasks, path)
        env.set_instance_weights(NEW)
        other = _batched(tasks, sampler=env.sampler)
        pool = rl.CpuEnvPool(_table_of(tasks, 5), 2, sampler=env.sampler)
        env.set_instance_weights(OLD)
        table = rl.InstanceSampler(5, NEW).thresholds
        assert np.array_equal(other.sampler.thresholds.numpy().astype(np.uint32), table)
        assert np.array_equal(pool.sampler.thresholds, table)


def test_weights_and_captured_graphs(tasks):
    """A replay reads the weights of its time, also when they are set in the graph; building the graph sets none."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("captures need a CUDA device")
    path = ("cuda:0", "auto")
    env, draws = _batched(tasks, path), _Draws(OLD, 32)
    draws.next()
    graph = env.capture(3)
    for weights in (OLD, NEW, OLD):
        env.set_instance_weights(torch.tensor(weights, device=env.device))
        draws.set(weights)
        assert graph.replay().task_ids.tolist() == [draws.next() for _ in range(3)]

    # a policy that sets the weights of the next step's autoresets
    def policy_with(schedule):
        def policy(env, obs):
            env.set_instance_weights(schedule)
            schedule.copy_(schedule.roll(1))
            return env.random_actions()

        return policy

    schedule, twin_schedule = (torch.tensor([1.0, 0, 0, 0, 0], device=env.device) for _ in range(2))
    twin = _batched(tasks, path)
    held = env._thresholds.clone(), schedule.clone()
    graph = env.capture(4, policy_with(schedule))
    assert torch.equal(env._thresholds, held[0])
    schedule.copy_(held[1])  # the policy's own tensor: its warm-up calls rolled it
    for _ in range(3):
        out = graph.replay()
        expected = twin.rollout(4, policy_with(twin_schedule))
        assert torch.equal(out.task_ids, expected.task_ids) and torch.equal(env._thresholds, twin._thresholds)
        assert (out.task_ids == out.task_ids[:, :1]).all()  # one instance has all the weight
    assert out.task_ids[:, 0].tolist() == [3, 4, 0, 1]
    env.check_errors()


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_weights_and_steps_in_a_compiled_function(tasks):
    """torch.compile keeps the update between the steps before and after it."""
    torch = pytest.importorskip("torch")
    for path in _paths():
        env, twin = _batched(tasks, path), _batched(tasks, path)

        def run(env, first, second):
            before = env.step().reward.sum()
            env.set_instance_weights(first)
            seen = env.task_ids.clone()
            env.step()
            env.set_instance_weights(second)
            return before, seen, env.task_ids.clone(), env.step().states.sum()

        weights = [torch.tensor(w, device=env.device) for w in ([0.0, 0, 1, 0, 0], [0.0, 0, 0, 1, 0])]
        compiled = torch.compile(lambda *w: run(env, *w), backend="aot_eager", fullgraph=True)
        for _ in range(3):
            for a, b in zip(compiled(*weights), run(twin, *weights), strict=True):
                assert torch.equal(a, b)
            assert env.task_ids.tolist() == twin.task_ids.tolist() == [3] * 32
            assert torch.equal(env._thresholds, twin._thresholds)


def test_jax_instance_thresholds_are_the_samplers(tasks):
    """The table of instance_thresholds is InstanceSampler's, for host and JAX weights, per group under vmap; steps and
    resets that take it draw what an environment made with that sampler draws."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    rj = pytest.importorskip("mymyr.rl.jax")
    for n in (1, 2, 3, 100):
        env = rj.Env(_table_of(tasks, n))
        made = jax.jit(env.instance_thresholds)
        for weights in _weights(n):
            single = np.minimum(weights, 3e38).astype(np.float32)
            single[np.argmax(single)] = max(single.max(), 1e-40)
            assert np.asarray(env.instance_thresholds(weights)).tolist() == _exact_table(weights)
            assert np.asarray(made(jnp.asarray(single))).tolist() == _exact_table(single)
            with jax.enable_x64(True):
                assert np.asarray(env.instance_thresholds(jnp.asarray(weights))).tolist() == _exact_table(weights)
        groups = np.random.default_rng(1).random((3, n), np.float32)
        tables = jax.jit(jax.vmap(env.instance_thresholds))(jnp.asarray(groups))
        assert np.asarray(tables).tolist() == [_exact_table(w) for w in groups]
        env.check_errors()

    table, n = _table_of(tasks, 5), 32
    options = dict(max_steps=1, device=env.device)
    env = rj.Env(table, sampler=rl.InstanceSampler(5, OLD), **options)
    new = rj.Env(table, sampler=rl.InstanceSampler(5, NEW), **options)
    weights = jnp.asarray(NEW, jnp.float32)

    @jax.jit
    def run(state, weights):
        thresholds = env.instance_thresholds(weights)

        def advance(state, _):
            state, *_ = env.step(7, state, instance_thresholds=thresholds)
            return state, state

        return jax.lax.scan(advance, state, None, length=3)

    def equal(a, b):
        return all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))

    thresholds = env.instance_thresholds(weights)
    state, _ = env.reset(5, n, instance_thresholds=thresholds)
    other, _ = new.reset(5, n)
    assert equal(state, other)
    got, states = run(state, weights)
    for k in range(3):
        other, *_ = new.step(7, other)
        assert equal(jax.tree.map(lambda x, k=k: x[k], states), other)
    assert equal(got, other)
    mask = jnp.arange(n) % 3 == 0
    assert equal(env.reset_where(got, mask, instance_thresholds=thresholds)[0], new.reset_where(other, mask)[0])
    assert equal(env.reset_where(got, mask, key=4, instance_thresholds=thresholds)[0],
                 new.reset_where(other, mask, key=4)[0])
    halves = jax.tree.map(lambda x: x.reshape(2, n // 2, *x.shape[1:]), got)
    mapped, *_ = jax.jit(jax.vmap(lambda s: env.step(7, s, instance_thresholds=thresholds)))(halves)
    assert equal(jax.tree.map(lambda x: x.reshape(n, *x.shape[2:]), mapped), new.step(7, other)[0])
    per_group = jnp.stack([thresholds, env.instance_thresholds([0, 1, 0, 0, 0])])
    mapped, *_ = jax.jit(jax.vmap(lambda s, t: env.step(7, s, instance_thresholds=t)))(halves, per_group)
    assert mapped.task_ids[0].tolist() == new.step(7, other)[0].task_ids[:n // 2].tolist()
    assert mapped.task_ids[1].tolist() == [1] * (n // 2)


def test_jax_instance_thresholds_refusals(tasks):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    rj = pytest.importorskip("mymyr.rl.jax")
    table = _table_of(tasks, 5)
    env = rj.Env(table, sampler=rl.InstanceSampler(5, OLD), max_steps=1)
    fixed = rj.Env(table, sampler=None, device=env.device)
    good = env.instance_thresholds(NEW)
    state, _ = env.reset(0, 4)
    for call in (lambda t: env.reset(0, 4, instance_thresholds=t),
                 lambda t: env.reset_where(state, jnp.ones(4, bool), instance_thresholds=t),
                 lambda t: env.step(0, state, instance_thresholds=t)):
        for bad in (good[:4], np.asarray(good).astype(np.int64), NEW):
            with pytest.raises(ValueError, match="instance_thresholds must be uint32"):
                call(bad)
    with pytest.raises(ValueError, match="either task_ids or instance_thresholds"):
        env.reset(0, jnp.zeros(4, jnp.int32), instance_thresholds=good)
    with pytest.raises(ValueError, match="either task_ids or instance_thresholds"):
        env.reset_where(state, jnp.ones(4, bool), jnp.zeros(4, jnp.int32), instance_thresholds=good)
    with pytest.raises(ValueError, match="either next_task_ids or instance_thresholds"):
        env.step(0, state, next_task_ids=jnp.zeros(4, jnp.int32), instance_thresholds=good)
    with pytest.raises(ValueError, match="one value per instance"):
        env.instance_thresholds(jnp.ones(3))
    with pytest.raises(TypeError, match="real"):
        env.instance_thresholds(jnp.ones(5, jnp.complex64))
    with pytest.raises(ValueError, match="previous must be uint32"):
        env.instance_thresholds(jnp.ones(5), jnp.ones(5))
    equal = rl.InstanceSampler(5).thresholds
    for weights in INVALID:
        with pytest.raises(ValueError, match="weights"):
            env.instance_thresholds(weights)
        if env.device.platform == "cpu":
            with pytest.raises(Exception, match="weights"):
                jax.block_until_ready(env.instance_thresholds(jnp.asarray(weights, jnp.float32)))
            continue
        weights = jnp.asarray(weights, jnp.float32)
        for environment, given, expected in ((env, None, env.sampler.thresholds), (fixed, None, equal),
                                             (env, good, good)):
            got = jax.jit(environment.instance_thresholds)(weights, given)
            assert np.asarray(got).tolist() == np.asarray(expected).tolist()
            with pytest.raises(Exception, match="instance weights"):
                environment.check_errors()
            environment.check_errors()


# ------------------------------------------------------------------------------------------------ parts of a batch

N_ROWS, BOUNDS = 48, (0, 5, 29, 48)  # the rows of one batch, and where its parts begin and end
WIDTH = 24  # action slots per environment


@pytest.fixture(scope="module")
def blocks_instances():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    directory = pathlib.Path(__file__).resolve().parents[1] / "data/pddl/blocks"
    return rl.TaskTable.from_pddl(directory / "domain.pddl",
                                  [directory / "probBLOCKS-8-0.pddl", directory / "smedium.pddl"])


@pytest.mark.parametrize("dev", ["cpu", "cuda:0"])
def test_environments_of_parts_of_a_batch_act_as_one(blocks_instances, dev):
    """Resets, sampled instances, the random policy, segment_sample with env.env_ids, hindsight goals and episode
    statistics of environments that hold the rows of a batch in parts are those of one batch of all rows."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    if dev not in _devices():
        pytest.skip("no visible CUDA device")
    options = dict(device=dev, seed=2**40 + 9, max_steps=5, sampler=rl.InstanceSampler(2, [3, 1]))
    spans = list(zip(BOUNDS, BOUNDS[1:]))
    whole = rt.BatchedEnv(blocks_instances, N_ROWS, **options)
    parts = [rt.BatchedEnv(blocks_instances, b - a, first_env=a, **options) for a, b in spans]
    for env, (a, b) in zip([whole, *parts], [(0, N_ROWS), *spans]):
        assert env.env_ids.dtype == torch.int64 and env.env_ids.device == env.device
        assert env.env_ids.tolist() == list(range(a, b))

    def sampled(env):
        offsets = torch.arange(env.num_envs + 1, device=env.device) * WIDTH
        slot = torch.arange(WIDTH, device=env.device)
        logits = torch.where(slot < env.count[:, None], (slot % 3).float(), -torch.inf)
        return rl.segment_sample(logits.flatten(), offsets, seed=env.seed, env_ids=env.env_ids, draws=env.draws)

    stats = [rt.EpisodeStats(2, device=env.device) for env in [whole, *parts]]
    seen = [[] for _ in [whole, *parts]]
    for t in range(14):
        for env, table, rows in zip([whole, *parts], stats, seen):
            out = env.step(sampled(env) if t % 3 else None)
            table.update(out)
            rows.append((env.states.clone(), out.final_states.clone(), out.terminated | out.truncated))
        for name in ("states", "task_ids", "draws", "reset_counts", "steps"):
            joined = torch.cat([getattr(env, name) for env in parts])
            assert torch.equal(getattr(whole, name), joined), (name, t)
    assert stats[0].totals().episodes.sum() > 0
    assert torch.equal(stats[0].table, sum(part.table for part in stats[1:]))

    def relabels(rows, **ids):
        states, final, done = (torch.stack(column) for column in zip(*rows))
        return rl.her_relabel(final, done, strategy="future", k=3, subset=2, seed=11, **ids)

    want = relabels(seen[0], env_ids=whole.env_ids)
    for env, rows, (a, b) in zip(parts, seen[1:], spans):
        for given in (dict(env_ids=env.env_ids), dict(env_ids=env.env_ids.to(torch.int32)), dict(first_env=a)):
            got = relabels(rows, **given)
            for x, y in zip(got, want):
                assert torch.equal(x, y[:, a:b]), given.keys()


@pytest.mark.parametrize("framework", ["numpy", "torch", "jax"])
def test_the_env_ids_of_a_pool(blocks_instances, framework):
    """pool.env_ids are the ids of the random streams, first_env + e: pools that hold the rows of a batch in parts draw
    with them what one pool draws, also with 32-bit ids past 2**31."""
    if framework != "numpy":
        pytest.importorskip(framework)
    first, spans = 2**32 - N_ROWS, list(zip(BOUNDS, BOUNDS[1:]))
    made = [rl.CpuEnvPool(blocks_instances, b - a, seed=3, max_steps=5, framework=framework, first_env=first + a)
            for a, b in [(0, N_ROWS), *spans]]
    for pool, (a, b) in zip(made, [(0, N_ROWS), *spans]):
        ids = np.asarray(pool.env_ids)
        assert ids.dtype == (np.uint32 if framework == "jax" else np.int64)
        np.testing.assert_array_equal(ids, np.arange(first + a, first + b, dtype=np.int64))
    batches = [pool.reset() for pool in made]

    def sampled(pool, batch, t):
        ids = np.asarray(pool.env_ids)[np.asarray(batch.env_ids)]
        count = np.asarray(batch.count)
        logits = np.where(np.arange(WIDTH) < count[:, None], (np.arange(WIDTH) % 3).astype(np.float32), -np.inf)
        offsets = np.arange(len(count) + 1) * WIDTH
        return rl.segment_sample(logits.reshape(-1).astype(np.float32), offsets, seed=pool.seed, env_ids=ids,
                                 draws=np.full(len(count), t))

    def states(batch):
        words = np.ascontiguousarray(np.asarray(batch.states))
        return words.reshape(len(words), -1).view(np.uint64) if framework == "jax" else words.astype(np.uint64)

    for t in range(8):
        batches = [pool.step(actions=sampled(pool, batch, t)) for pool, batch in zip(made, batches)]
        np.testing.assert_array_equal(states(batches[0]), np.concatenate([states(b) for b in batches[1:]]))


@pytest.mark.parametrize("framework", ["numpy", "torch"])
def test_her_relabel_takes_ids_of_either_framework(blocks_instances, framework):
    """env_ids of 64 bits are converted as what they are, whatever the framework of the states: NumPy ids (those of a
    CpuEnvPool or a gym VectorEnv) with torch states, and torch ids with NumPy states."""
    torch = pytest.importorskip("torch")
    pool = rl.CpuEnvPool(blocks_instances, 6, max_steps=4, seed=1, framework=framework, first_env=2**32 - 6)
    batch = pool.reset()
    states, done = [], []
    for _ in range(6):
        batch = pool.step(actions=None)
        states.append(np.asarray(batch.final_states).copy())
        done.append(np.asarray(batch.terminated) | np.asarray(batch.truncated))
    states, done = np.stack(states), np.stack(done)
    if framework == "torch":
        states, done = torch.from_numpy(states.astype(np.int64)), torch.from_numpy(done)
    ids = np.arange(2**32 - 6, 2**32, dtype=np.int64)
    options = dict(strategy="future", k=3, subset=2, seed=5)
    want = np.asarray(rl.her_relabel(states, done, first_env=2**32 - 6, **options).goal)
    for given in (ids, ids.astype(np.uint64), torch.from_numpy(ids), torch.from_numpy(ids.astype(np.uint64))):
        np.testing.assert_array_equal(np.asarray(rl.her_relabel(states, done, env_ids=given, **options).goal), want)


def test_the_env_ids_of_a_vector_env(blocks_instances):
    pytest.importorskip("gymnasium")
    from mymyr.rl.gym import VectorEnv

    env = VectorEnv(blocks_instances, 4, first_env=2**31, observation="bits")
    assert env.env_ids.dtype == np.int64 and env.env_ids.tolist() == list(range(2**31, 2**31 + 4))
    env.env_ids[0] = 0  # a copy
    assert env.env_ids[0] == 2**31


@pytest.mark.needs_gil
def test_the_env_ids_of_a_planning_env(table):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchrl")
    rt = pytest.importorskip("mymyr.rl.torch")

    env = rt.PlanningEnv(table, 4, first_env=7)
    assert torch.equal(env.env_ids, env.batched.env_ids) and env.env_ids.tolist() == [7, 8, 9, 10]
