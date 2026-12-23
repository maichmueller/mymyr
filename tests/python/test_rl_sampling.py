"""Instance curricula are deterministic, independent of batch layout and safe in compiled framework loops."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import mymyr
from mymyr import rl
from mymyr._core import _rl
from mymyr.rl import _sampling


@pytest.fixture(scope="module")
def table():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    domain = mymyr.Domain.from_string("""
    (define (domain toggles)
      (:requirements :strips :negative-preconditions)
      (:predicates (p) (q))
      (:action up :parameters () :precondition (not (p)) :effect (p))
      (:action down :parameters () :precondition (p) :effect (not (p))))
    """)
    tasks = [mymyr.Task(domain.instantiate_string(f"""
        (define (problem instance{index}) (:domain toggles) (:init {initial}) (:goal (q)))
    """)) for index, initial in enumerate(["", "(p)"])]
    return rl.TaskTable(tasks)


@pytest.mark.parametrize("weights", [[1], [-1, 2], [0, 0], [np.nan, 1], [np.inf, 1]])
def test_sampler_rejects_invalid_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        rl.InstanceSampler(2, weights)


def _weights():
    """Weights of many sizes and ranges: random ones, over many orders of magnitude, equal, mostly zeros, subnormal."""
    rng = np.random.default_rng(3)
    for n in (1, 2, 3, 7, 64, 1000, 4096):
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
