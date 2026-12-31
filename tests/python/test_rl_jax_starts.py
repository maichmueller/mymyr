"""A bank of starts (``starts=``) in the JAX environments, and ``mymyr.rl.jax.RandomWalks``, on the CPU and, with a
visible GPU, on CUDA.

The reference of the environments is the NumPy pool with the same bank and seed, which test_rl_starts.py checks against
the tasks, and that of the walks the NumPy walks, which test_rl_walks.py checks against breadth-first search; both are
compared bit for bit. One test compares both with the torch walks and environments directly.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_jax_starts.py
"""

import logging
import weakref

import numpy as np
import pytest

from mymyr import rl
from conftest import assert_same, no_garbage_collection, no_host_waits
from test_rl_starts import CASES, RESULTS, Bank, banks, cases, make_starts, pool_weights  # noqa: F401
from test_rl_table import sets  # noqa: F401
from test_rl_walks import PARTS, arguments, chain, part_of

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from mymyr._core import _rl_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.rl.jax as rj  # noqa: E402

SEED = 7
N, P, L = 24, 3, 4
ROWS = ("states", "task_ids", "goal_pos", "goal_neg", "steps", "count", "at_goal", "start_ids", "start_length")
INFO = [name for name in RESULTS if name not in ("reward", "terminated", "truncated", "count")]


def gpu(dev):
    """``dev`` ('cpu' or 'cuda') as the tests' device; skips without a visible one for JAX."""
    if dev == "cuda":
        try:
            found = bool(jax.devices("gpu"))
        except RuntimeError:
            found = False
        if found:
            import mymyr.cuda

            found = mymyr.cuda.available()
        if not found:
            pytest.skip("no visible CUDA device for JAX (set CUDA_VISIBLE_DEVICES and JAX_PLATFORMS)")
    return dev


def host(x):
    """An array as NumPy, rows of uint32 halves as their 64-bit words."""
    x = np.asarray(x)
    if x.dtype == np.uint32 and x.ndim >= 2:
        x = np.ascontiguousarray(x).view(np.uint64)
    return x


def halves(x):
    """uint64 words as uint32 halves."""
    return np.ascontiguousarray(x).view(np.uint32).reshape(*x.shape[:-1], 2 * x.shape[-1])


def jax_starts(starts):
    """A NumPy Starts as JAX arrays."""
    return rl.Starts(*(None if x is None else jnp.asarray(halves(x) if x.dtype == np.uint64 else x) for x in starts))


def assert_rows(state, batch, where, names=ROWS):
    for name in names:
        x, y = host(getattr(state, name)), np.asarray(getattr(batch, name))
        if name in ("goal_pos", "goal_neg", "states"):
            x = x.reshape(y.shape)
        np.testing.assert_array_equal(x, y, err_msg=f"{name} {where}")


def assert_step(got, batch, where):
    state, _, reward, terminated, truncated, info = got
    for name, x in (("reward", reward), ("terminated", terminated), ("truncated", truncated)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(getattr(batch, name)), err_msg=f"{name} {where}")
    for name in INFO:
        y = np.asarray(getattr(batch, name))
        x = host(info[name]).reshape(y.shape) if name == "final_states" else np.asarray(info[name])
        np.testing.assert_array_equal(x, y, err_msg=f"{name} {where}")
    assert_rows(state, batch, where)


# ------------------------------------------------------------------------------------------------ walks


def assert_walks(got, want, where=None):
    assert type(got) is rl.Starts
    for name, x, y in zip(rl.Starts._fields, got, want):
        x = host(x)
        assert x.dtype == y.dtype, (where, name, x.dtype, y.dtype)
        np.testing.assert_array_equal(x.reshape(y.shape), y, err_msg=f"{where} {name}")


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("name", CASES)
def test_the_jax_walks_equal_the_numpy_walks(cases, name, dev):  # noqa: F811
    gpu(dev)
    table = cases(name).table
    reference = rl.RandomWalks(table, N, P, L, seed=SEED)
    walks = rj.RandomWalks(table, P, L, device=dev)
    waits = dev == "cpu" or not walks.env.fast
    for k, given in enumerate(arguments(table, np.random.default_rng(5))):
        key = SEED if k % 2 else jax.random.key(SEED)
        ids = given.pop("task_ids", None)
        got = walks(key, N if ids is None else ids, call=k, **given)
        want = reference(**given, task_ids=ids)
        assert_walks(got, want, k)
        # arrays as arguments, among as the halves of its words, inside a jitted function
        traced = {name: jnp.asarray(halves(v) if name == "among" else v) if isinstance(v, np.ndarray) else v
                  for name, v in given.items() if name not in ("atoms", "new")}

        @jax.jit
        def walk(key, ids, call, traced):
            return walks(key, ids, call=call, atoms=given.get("atoms"), new=given.get("new", True), **traced)

        jitted_ids = jnp.asarray(np.arange(N) % len(table) if ids is None else ids, jnp.int32)
        with no_host_waits(not waits):
            got = walk(jax.random.key(SEED), jitted_ids, jnp.uint32(k), traced)
        assert_walks(got, want, f"jitted {k}")
    # numbers of moves outside their range in a JAX array: the nearest numbers in it
    reference = rl.RandomWalks(table, N, P, L, seed=SEED)
    outside = (jnp.full((N,), n, jnp.int32) for n in (-5, L + 90))
    assert_walks(walks(SEED, N, *outside), reference(0, L))
    walks.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("name", CASES)
def test_the_jax_parts_of_a_batch_walk_as_one_walker(cases, name, dev):  # noqa: F811
    gpu(dev)
    table = cases(name).table
    reference = rl.RandomWalks(table, N, P, L, seed=SEED)
    walks = rj.RandomWalks(table, P, L, device=dev)
    waits = dev == "cpu" or not walks.env.fast
    third = N // 3

    @jax.jit
    def walk(first, total, call):
        return walks(SEED, third, P, L, atoms=2, call=call, first_row=first, total_rows=total)

    def joined(parts):
        return rl.Starts(*(np.concatenate([np.asarray(x) for x in column]) for column in zip(*parts)))

    for call in range(2):  # parts of one size: one function, the first row traced
        with no_host_waits(not waits and call > 0):
            got = [walk(jnp.int32(a), jnp.uint32(N), jnp.uint32(call)) for a in range(0, N, third)]
        assert_walks(joined(got), reference(P, L, atoms=2), call)
    assert walk._cache_size() == 1
    # parts of other sizes, with arguments of each row, the part in host values
    reference = rl.RandomWalks(table, N, P, L, seed=SEED)
    for k, given in enumerate(arguments(table, np.random.default_rng(5))):
        got = []
        for a, b in PARTS[0]:
            own = part_of(given, a, b)
            ids = own.pop("task_ids", None)
            got.append(walks(SEED, b - a if ids is None else ids, call=k, first_row=a, total_rows=N, **own))
        assert_walks(joined(got), reference(**given), k)
    walks.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_jax_walks_of_the_last_rows_of_32_bit_ids(cases, dev):  # noqa: F811
    table = cases("logistics").table
    walks = rj.RandomWalks(table, P, L, device=gpu(dev))
    first = 2**32 - N
    reference = rl.RandomWalks(table, N, P, L, seed=SEED, first_row=first, total_rows=2**32)
    for call in range(2):
        want = reference(P, L, atoms=2)
        assert_walks(walks(SEED, N, P, L, atoms=2, call=call, first_row=first, total_rows=2**32), want, call)
    assert_walks(walks(SEED, N, P, L, atoms=2, call=0, first_row=jnp.uint32(first), total_rows=2**32),
                 rl.RandomWalks(table, N, P, L, seed=SEED, first_row=first, total_rows=2**32)(P, L, atoms=2))
    walks.check_errors()


def test_jax_walks_refuse_a_part_that_is_none(cases):  # noqa: F811
    walks = rj.RandomWalks(cases("blocks").table, P, L, device="cpu")
    for first in (0, 3, jnp.int32(3)):
        with pytest.raises(ValueError, match="mymyr: RandomWalks: first_row= needs total_rows="):
            walks(0, N, P, L, first_row=first)
    for first, total in [(-1, 2 * N), (N + 1, 2 * N), (0, N - 1)]:
        with pytest.raises(ValueError, match="mymyr: RandomWalks: the rows"):
            walks(0, N, P, L, first_row=first, total_rows=total)
    with pytest.raises(ValueError, match=r"first_row must be one integer"):
        walks(0, N, P, L, first_row=jnp.zeros(2, jnp.int32), total_rows=2 * N)
    with pytest.raises(ValueError, match=r"total_rows must be in \[24, "):
        walks(0, N, P, L, first_row=jnp.int32(0), total_rows=N - 1)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_narrow_numbers_of_moves_walk_as_themselves(cases, dev):  # noqa: F811
    table = cases("blocks").table
    walks = rj.RandomWalks(table, 300, 300, device=gpu(dev))  # bounds that the narrow types do not hold
    reference = rl.RandomWalks(table, N, 300, 300, seed=SEED)
    for k, (dtype, moves) in enumerate([(np.uint8, 200), (np.int8, 100)]):
        given = jnp.full(N, moves, dtype)
        assert_walks(walks(SEED, N, given, given, call=k), reference(moves, moves), k)
    walks.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_jax_walks_of_a_table_of_one_name_its_instance(cases, dev):  # noqa: F811
    table = rl.as_table(cases("blocks").tasks[0])
    walks = rj.RandomWalks(table, P, L, device=gpu(dev))
    ids = jnp.array([0, 9] * (N // 2), jnp.int32)  # ids that are not read
    assert_walks(walks(SEED, ids, P, L), rl.RandomWalks(table, N, P, L, seed=SEED)(P, L))
    walks.check_errors()


def test_a_dropped_jax_walker_is_freed_at_once(cases):  # noqa: F811
    with no_garbage_collection():
        walks = rj.RandomWalks(cases("blocks").table, P, L, device="cpu")
        walks(SEED, N, P, L)
        walker, env = weakref.ref(walks), weakref.ref(walks.env)
        del walks
        assert walker() is None and env() is None


def test_jax_walks_refuse_what_does_not_fit(cases):  # noqa: F811
    table = cases("blocks").table
    walks = rj.RandomWalks(table, P, L, device="cpu")
    with pytest.raises(ValueError, match="mymyr: RandomWalks needs rows >= 1"):
        rj.RandomWalks(table, -1, L)
    with pytest.raises(ValueError, match=rf"length must be in \[0, {L}\] \(max_length\), not {L + 1}"):
        walks(0, N, P, L + 1)
    with pytest.raises(ValueError, match=rf"prefix must be an int or integers \[{N}\]"):
        walks(0, N, jnp.zeros(N + 1, jnp.int32), L)
    with pytest.raises(ValueError, match="length must be an int or integers"):
        walks(0, N, P, jnp.zeros(N))
    with pytest.raises(ValueError, match="atoms must be None"):
        walks(0, N, P, L, atoms=0)
    with pytest.raises(ValueError, match="among must be uint32 halves"):
        walks(0, N, P, L, among=jnp.zeros((N, table.words), jnp.uint32))
    with pytest.raises(ValueError, match="among must be 64-bit state words"):
        walks(0, N, P, L, among=np.zeros(table.words, np.uint32))
    with pytest.raises(ValueError, match="task_ids must name at least one row"):
        walks(0, 0, P, L)
    with pytest.raises(ValueError, match="mymyr: task_ids: task id"):
        walks(0, np.full(N, len(table)), P, L)
    with pytest.raises(ValueError, match="task_ids must be int32"):
        walks(0, jnp.zeros((N, 1), jnp.int32), P, L)
    with pytest.raises(ValueError, match=r"call must be in \[0, 2\*\*32\)"):
        walks(0, N, P, L, call=-1)
    with pytest.raises(ValueError, match="a walk takes one key"):
        walks(jax.random.split(jax.random.key(0), 3), N, P, L)


# ------------------------------------------------------------------------------------------------ environments


def pair(case, dev, B, n=N, **options):
    """A JAX environment with a bank and the pool that does the same."""
    options.setdefault("max_steps", 3)
    env = rj.Env(case.table, goals=True, starts=B, device=dev, **options)
    options.pop("path", None)
    pool = rl.CpuEnvPool(case.table, n, goals=True, starts=B, seed=SEED, words=case.table.words, **options)
    return env, pool


def both_reset(env, pool, bank, n=N, key=SEED):
    """The environments' and the pool's rows after a reset to drawn entries: a pool has drawn once when it is made."""
    state, _ = env.reset(key, n, starts=bank)
    state, _ = env.reset_where(state, np.ones(n, np.bool_), starts=bank)
    batch = pool.reset()
    assert_rows(state, batch, "after the reset")
    return state


def assert_bank(bank, expected, where):
    np.testing.assert_array_equal(host(bank.states), np.stack([e.state for e in expected]), err_msg=where)
    np.testing.assert_array_equal(np.asarray(bank.task_ids), [e.task for e in expected], err_msg=where)
    np.testing.assert_array_equal(host(bank.goal_pos), np.stack([e.goal_pos for e in expected]), err_msg=where)
    np.testing.assert_array_equal(host(bank.goal_neg), np.stack([e.goal_neg for e in expected]), err_msg=where)
    np.testing.assert_array_equal(np.asarray(bank.length), [e.length for e in expected], err_msg=where)


def lockstep(env, pool, case, B, key=SEED):
    """Steps a JAX environment and a pool through the same changes of their banks and compares."""
    step = jax.jit(env.step)
    reset_where = jax.jit(env.reset_where)
    changes = banks(case, B)
    kept = Bank(case, B)
    bank = env.make_starts()
    assert_bank(bank, kept.entries, "the instances' own problems")
    state = both_reset(env, pool, bank, key=key)
    table = None
    for k in range(12):
        if k in changes:
            starts, mask = changes[k]
            # host arrays, and every other time JAX arrays
            bank = env.make_starts(starts if k % 2 else jax_starts(starts), bank, mask)
            pool.set_starts(starts, mask)
            kept.set(starts, mask)
            assert_bank(bank, kept.entries, f"the bank of step {k}")
        if k == 6:
            table = env.instance_thresholds(pool_weights(B))
            pool.set_instance_weights(pool_weights(B))
        given = {} if table is None else {"instance_thresholds": table}
        if k == 9:
            named = (np.arange(N, dtype=np.int32) * 5) % B
            got, batch = step(key, state, starts=bank, next_start_ids=named), pool.step(next_start_ids=named)
        else:
            got, batch = step(key, state, starts=bank, **given), pool.step()
        state = got[0]
        assert_step(got, batch, f"of step {k}")
        if k == 7:  # a reset of some rows, drawn and named
            mask = np.arange(N) % 2 == 0
            state, _ = reset_where(state, mask, starts=bank, **given)
            batch = pool.reset(np.flatnonzero(mask))
            np.testing.assert_array_equal(np.asarray(state.start_ids)[mask], batch.start_ids)
            named = (np.arange(N, dtype=np.int32) + 3) % B
            state, _ = reset_where(state, ~mask, starts=bank, start_ids=named)
            batch = pool.reset(np.flatnonzero(~mask), start_ids=named[~mask])
            np.testing.assert_array_equal(host(state.states)[~mask], batch.states)
    env.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("name", CASES)
def test_the_jax_environments_equal_the_pool(cases, name, dev):  # noqa: F811
    gpu(dev)
    case = cases(name)
    B = 3 * len(case.tasks) + 2
    env, pool = pair(case, dev, B)
    assert env.num_starts == B and env.sampler.num_instances == B
    lockstep(env, pool, case, B)
    if dev == "cuda" and env.fast:  # the general path of a table that the fast path runs
        env, pool = pair(case, dev, B, path="general")
        assert not env.fast
        lockstep(env, pool, case, B)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_the_jax_walks_and_banks_equal_the_torch_ones(cases, dev):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import BatchedEnv, RandomWalks

    gpu(dev)
    case = cases("blocks")
    B = 32
    other = BatchedEnv(case.table, N, device=dev, goals=True, starts=B, seed=SEED, max_steps=4)
    others = RandomWalks(case.table, B, P, L, seed=SEED, device=dev)
    env = rj.Env(case.table, goals=True, starts=B, device=dev, max_steps=4)
    walks = rj.RandomWalks(case.table, P, L, device=dev)
    bank = env.make_starts()
    state, _ = env.reset(SEED, N, starts=bank)
    state, _ = env.reset_where(state, np.ones(N, np.bool_), starts=bank)
    other.reset()

    def assert_torch(got, want, where):
        x, y = host(got), want.cpu().numpy()
        if y.dtype == np.int64 and x.dtype == np.uint64:
            y = y.view(np.uint64)
        np.testing.assert_array_equal(x.reshape(y.shape), y, err_msg=where)

    for call in range(3):
        made, want = walks(SEED, B, 2, L, atoms=2, call=call), others(prefix=2, length=L, atoms=2)
        for name, x, y in zip(rl.Starts._fields, made, want):
            assert_torch(x, y, f"{name} of walk {call}")
        bank = env.make_starts(made, bank)
        other.set_starts(want)
        for k in range(6):
            state, _, reward, terminated, truncated, info = env.step(SEED, state, starts=bank)
            out = other.step()
            where = f"of step {k} after walk {call}"
            for name, x, y in (("reward", reward, out.reward), ("terminated", terminated, out.terminated),
                               ("truncated", truncated, out.truncated)):
                assert_torch(x, y, f"{name} {where}")
            for name in ROWS:
                assert_torch(getattr(state, name), getattr(other, name), f"{name} {where}")
    env.check_errors()
    other.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_reset_names_or_draws_entries(cases, dev):  # noqa: F811
    gpu(dev)
    case = cases("logistics")
    B = 9
    starts = make_starts(case, B, seed=1, valid=False)
    env = rj.Env(case.table, goals=True, starts=B, device=dev)
    bank = env.make_starts(starts)
    named = np.array([8, 0, 3, 3], np.int32)
    state, obs = env.reset(SEED, starts=bank, start_ids=named)
    np.testing.assert_array_equal(np.asarray(state.start_ids), named)
    np.testing.assert_array_equal(host(state.states), starts.states[named])
    np.testing.assert_array_equal(host(obs.goal_pos), starts.goal_pos[named])
    np.testing.assert_array_equal(np.asarray(obs.task_ids), starts.task_ids[named])
    np.testing.assert_array_equal(np.asarray(state.start_length), starts.length[named])
    one, _ = env.reset(SEED, starts=bank)
    assert one.start_ids.shape == (1,)
    # own goals beside the entries
    goals = np.zeros((4, 2 * case.table.words), np.uint32)
    goals[:, 0] = 1
    state, _ = env.reset(SEED, starts=bank, start_ids=named, goal_pos=goals, goal_neg=np.zeros_like(goals))
    np.testing.assert_array_equal(np.asarray(state.goal_pos), goals)
    np.testing.assert_array_equal(host(state.states), starts.states[named])
    # without sampling an int of reset starts entry 0 and a reset_where keeps the entries
    env = rj.Env(case.table, goals=True, starts=B, sampler=None, device=dev, max_steps=1)
    bank = env.make_starts(starts)
    state, _ = env.reset(SEED, 4, starts=bank)
    assert np.asarray(state.start_ids).tolist() == [0] * 4
    state, _ = env.reset(SEED, starts=bank, start_ids=named)
    stepped = env.step(SEED, state, starts=bank)
    np.testing.assert_array_equal(np.asarray(stepped[0].start_ids), named)
    np.testing.assert_array_equal(np.asarray(stepped[5]["final_start_ids"]), named)
    again, _ = env.reset_where(state, np.ones(4, np.bool_), starts=bank)
    np.testing.assert_array_equal(np.asarray(again.start_ids), named)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_jitted_loop_with_changing_banks_compiles_once(cases, dev, caplog):  # noqa: F811
    gpu(dev)
    case = cases("logistics")
    table = case.table
    rows, B, K = 16, 32, 6
    env = rj.Env(table, goals=True, starts=B, max_steps=4, device=dev)
    walks = rj.RandomWalks(table, P, L, device=dev)
    pool = rl.CpuEnvPool(table, rows, goals=True, starts=B, seed=SEED, max_steps=4, words=table.words)
    reference = rl.RandomWalks(table, B, P, L, seed=SEED)

    @jax.jit
    def iteration(call, state, bank, length):
        bank = env.make_starts(walks(SEED, B, P, length, atoms=2, call=call), bank)

        def body(state, _):
            state, _, reward, terminated, truncated, info = env.step(SEED, state, starts=bank)
            return state, (reward, info["final_start_ids"], info["final_start_length"])

        state, out = jax.lax.scan(body, state, None, length=K)
        return state, bank, out

    bank = env.make_starts()
    state = both_reset(env, pool, bank, n=rows)
    def compilations():
        """The messages of jax.log_compiles about compiling the loop."""
        return [r.getMessage() for r in caplog.records
                if "Compiling" in r.getMessage() and "iteration" in r.getMessage()]

    with caplog.at_level(logging.WARNING), jax.log_compiles():
        for it in range(4):
            length = jnp.full((B,), 1 + it % L, jnp.int32)
            if it == 0:
                state, bank, out = iteration(jnp.uint32(it), state, bank, length)
                assert compilations()  # the log sees it
                caplog.clear()
            else:
                with no_host_waits(dev == "cuda" and env.fast):
                    state, bank, out = iteration(jnp.uint32(it), state, bank, length)
            pool.set_starts(reference(P, 1 + it % L, atoms=2))
            for k in range(K):
                batch = pool.step()
                for x, name in zip(out, ("reward", "final_start_ids", "final_start_length")):
                    np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(getattr(batch, name)), err_msg=name)
            assert_rows(state, batch, f"after iteration {it}")
        assert not compilations()
    assert iteration._cache_size() == 1
    env.check_errors()
    walks.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_rollouts_and_paths_from_a_bank(cases, dev):  # noqa: F811
    gpu(dev)
    case = cases("blocks")
    B, K = 8, 5
    env = rj.Env(case.table, goals=True, starts=B, max_steps=3, device=dev)
    bank = env.make_starts(make_starts(case, B, seed=4, valid=False))
    state, _ = env.reset(SEED, N, starts=bank)
    named = (np.arange(N, dtype=np.int32) + np.arange(K, dtype=np.int32)[:, None]) % B
    loop = state
    for ids in (None, named[0], named):
        state, rollout = env.rollout(SEED, state, K, starts=bank, next_start_ids=ids, final=True)
        for k in range(K):
            step = env.step(SEED, loop, starts=bank, next_start_ids=ids if ids is None or ids.ndim == 1 else ids[k])
            loop, info = step[0], step[5]
            for name, x in (("reward", step[2]), ("terminated", step[3]), ("truncated", step[4]),
                            ("final_states", info["final_states"]), ("final_start_ids", info["final_start_ids"]),
                            ("final_start_length", info["final_start_length"])):
                np.testing.assert_array_equal(np.asarray(getattr(rollout, name)[k]), np.asarray(x),
                                              err_msg=f"{name} of step {k}")
        for name in ROWS:
            np.testing.assert_array_equal(np.asarray(getattr(state, name)), np.asarray(getattr(loop, name)),
                                          err_msg=name)

    T = 4
    index = np.zeros((N, T), np.int32)
    length = np.full(N, T, np.int32)
    after, path = env.step_path(state, None, None, index, length, starts=bank, next_start_ids=named[1], final=True)
    ends = np.zeros(N, np.bool_)
    final_ids, final_length = np.asarray(state.start_ids), np.asarray(state.start_length)
    for k in range(T):
        step = env.step(SEED, loop, index[:, k], starts=bank, next_start_ids=named[1])
        stepped, info = step[0], step[5]
        # rows whose path ended stay where their autoreset put them
        loop = env.restore(stepped, loop, mask=ends)
        final_ids = np.where(ends, final_ids, np.asarray(info["final_start_ids"]))
        final_length = np.where(ends, final_length, np.asarray(info["final_start_length"]))
        ends = ends | np.asarray(step[3] | step[4])
    assert ends.any()
    np.testing.assert_array_equal(np.asarray(path.final_start_ids), final_ids)
    np.testing.assert_array_equal(np.asarray(path.final_start_length), final_length)
    for name in ROWS:
        np.testing.assert_array_equal(np.asarray(getattr(after, name)), np.asarray(getattr(loop, name)), err_msg=name)
    env.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_vmapped_environments_share_a_bank(cases, dev):  # noqa: F811
    gpu(dev)
    case = cases("suite")
    B = 11
    env = rj.Env(case.table, goals=True, starts=B, max_steps=2, device=dev)
    bank = env.make_starts(make_starts(case, B, seed=2, valid=False))
    flat, _ = env.reset(SEED, 12, starts=bank)
    split = jax.tree.map(lambda x: x.reshape(3, 4, *x.shape[1:]), flat)
    step = jax.jit(jax.vmap(lambda s: env.step(SEED, s, starts=bank)[0]))
    for _ in range(4):
        flat = env.step(SEED, flat, starts=bank)[0]
        split = step(split)
        for name in ROWS:
            x, y = np.asarray(getattr(split, name)), np.asarray(getattr(flat, name))
            np.testing.assert_array_equal(x.reshape(y.shape), y, err_msg=name)
    split, _ = jax.vmap(lambda s: env.reset_where(s, jnp.ones(4, jnp.bool_), starts=bank))(split)
    flat, _ = env.reset_where(flat, np.ones(12, np.bool_), starts=bank)
    np.testing.assert_array_equal(np.asarray(split.states).reshape(flat.states.shape), np.asarray(flat.states))


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_observations_labels_and_visited_tables_with_a_bank(cases, dev):  # noqa: F811
    gpu(dev)
    from mymyr import encoding

    case = cases("logistics")
    B = 8
    encoder = encoding.FlatRelationEncoder(case.table)
    starts = make_starts(case, B, seed=6, valid=False)
    env = rj.Env(case.table, goals=True, starts=B, max_steps=3, device=dev, observation=encoder,
                 obs_capacities=dict(entities=1 << 12, args=1 << 14), track_visited=True)
    reference = rj.Env(case.table, goals=True, starts=B, max_steps=3, device="cpu", track_visited=True)
    labelled = rj.Env(case.table, goals=True, starts=B, max_steps=3, device=dev, actions="label")
    bank, ref_bank = env.make_starts(starts), reference.make_starts(starts)
    label_bank = labelled.make_starts(starts)
    state, _ = env.reset(SEED, 16, starts=bank)
    ref_state, _ = reference.reset(SEED, 16, starts=ref_bank)
    label_state, _ = labelled.reset(SEED, 16, starts=label_bank)

    def encoded(states, task_ids, goal_pos, goal_neg):
        return encoder.encode(host(states), np.asarray(task_ids).copy(), goals=(host(goal_pos), host(goal_neg)))

    ended = 0
    for k in range(7):
        ids, pos, neg = state.task_ids, state.goal_pos, state.goal_neg
        state, obs, _, terminated, truncated, info = env.step(SEED, state, starts=bank)
        assert_same(obs.encoding, encoded(state.states, state.task_ids, state.goal_pos, state.goal_neg))
        assert_same(info["final_obs"], encoded(info["final_states"], ids, pos, neg))
        ref_state, _, _, _, _, want = reference.step(SEED, ref_state, starts=ref_bank)
        for name in ("final_states", "final_start_ids", "final_start_length", "revisited", "schema", "binding"):
            np.testing.assert_array_equal(np.asarray(info[name]), np.asarray(want[name]), err_msg=f"{name} {k}")
        np.testing.assert_array_equal(np.asarray(state.visited_count), np.asarray(ref_state.visited_count))
        labels = (np.asarray(want["schema"]), np.asarray(want["binding"]))
        label_state, _, _, _, _, got = labelled.step(SEED, label_state, labels, starts=label_bank)
        assert not np.asarray(got["invalid"]).any()
        for name in ("states", "start_ids", "start_length", "goal_pos"):
            np.testing.assert_array_equal(np.asarray(getattr(label_state, name)),
                                          np.asarray(getattr(ref_state, name)), err_msg=f"{name} {k}")
        ended += int(np.asarray(terminated | truncated).sum())
    assert ended


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_costs_beside_the_entries(dev):
    gpu(dev)
    from test_rl_costs import lakes
    from test_rl_starts import Case

    table = lakes("static")  # steps of different costs
    case = Case(table, list(table.tasks))
    B = 11
    env, pool = pair(case, dev, B, costs=True, max_steps=4)
    bank = env.make_starts()
    state = both_reset(env, pool, bank)
    costs = set()
    for round_ in range(3):
        starts = make_starts(case, B, seed=4 + round_, valid=False)
        bank = env.make_starts(starts, bank)
        pool.set_starts(starts)
        state, rollout = env.rollout(SEED, state, 6, starts=bank)
        for k in range(6):
            batch = pool.step()
            for name in ("reward", "cost", "final_cost", "final_return", "final_start_ids", "final_start_length"):
                np.testing.assert_array_equal(np.asarray(getattr(rollout, name)[k]),
                                              np.asarray(getattr(batch, name)), err_msg=f"{name} of step {k}")
            costs.update(np.asarray(batch.cost).tolist())
        assert_rows(state, batch, f"after round {round_}")
    assert len(costs) > 3
    env.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_jax_env_saves_and_loads_with_a_bank(cases, dev):  # noqa: F811
    gpu(dev)
    case = cases("numeric")
    B = 7
    env = rj.Env(case.table, goals=True, starts=B, max_steps=3, device=dev)
    bank = env.make_starts(make_starts(case, B, seed=1))
    state, _ = env.reset(SEED, 16, starts=bank)
    for _ in range(4):
        state = env.step(SEED, state, starts=bank)[0]
    saved = env.state_dict(state)
    assert saved["layout"]["starts"] == B
    saved = {name: x if name == "layout" else np.asarray(x) for name, x in saved.items()}
    for target in {dev, "cpu"}:
        other = rj.Env(case.table, goals=True, starts=B, max_steps=3, device=target)
        # a bank carries over by its first five fields; the rest follows from the states
        carried = other.make_starts(rl.Starts(*(np.asarray(x) for x in bank[:5])))
        for x, y in zip(carried[:7], bank[:7]):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        loaded, twin = other.load_state_dict(saved), state
        for k in range(5):
            x = other.step(SEED, loaded, starts=carried)
            y = env.step(SEED, twin, starts=bank)
            loaded, twin = x[0], y[0]
            for name in ROWS:
                np.testing.assert_array_equal(np.asarray(getattr(loaded, name)), np.asarray(getattr(twin, name)),
                                              err_msg=f"{name} {k}")
            np.testing.assert_array_equal(np.asarray(x[2]), np.asarray(y[2]))
    plain = rj.Env(case.table, goals=True, max_steps=3, device=dev)
    with pytest.raises(ValueError, match="starts"):
        plain.load_state_dict(saved)
    with pytest.raises(ValueError, match="mymyr: Env.restore: "):
        env.restore(state, plain.reset(SEED, np.zeros(16, np.int32))[0])


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_jax_env_refuses_what_does_not_fit_its_bank(cases, dev):  # noqa: F811
    gpu(dev)
    case = cases("blocks")
    B, n = 4, 4
    with pytest.raises(ValueError, match="mymyr: .*goals=True"):
        rj.Env(case.table, starts=B, device=dev)
    with pytest.raises(ValueError, match="mymyr: starts must be"):
        rj.Env(case.table, goals=True, starts=0, device=dev)
    with pytest.raises(ValueError, match="mymyr: evaluate: starts="):
        rj.evaluate(case.table, None, max_steps=3, goals=True, starts=B, device=dev)
    with pytest.raises(ValueError, match="mymyr: with a bank of starts the sampler is over its 4 entries"):
        rj.Env(case.table, goals=True, starts=B, sampler=rl.InstanceSampler(len(case.tasks) + 3), device=dev)
    env = rj.Env(case.table, goals=True, starts=B, max_steps=3, device=dev)
    with pytest.raises(ValueError, match="mymyr: with a bank of starts the instance weights are over its 4 entries"):
        env.instance_thresholds(np.ones(B + 1))
    with pytest.raises(ValueError, match="mymyr: with a bank of starts the instance weights are over its 4 entries"):
        env.instance_thresholds(jnp.ones(B + 1))
    with pytest.raises(ValueError, match=rf"mymyr: instance_thresholds must be uint32 \[{B}\]"):
        env.reset(SEED, n, starts=env.make_starts(), instance_thresholds=np.zeros(B + 1, np.uint32))
    bank = env.make_starts()
    state, _ = env.reset(SEED, n, starts=bank)
    ids = np.zeros(n, np.int32)
    index, length = np.zeros((n, 2), np.int32), np.ones(n, np.int32)
    every = np.ones(n, np.bool_)
    calls = [lambda: env.reset(SEED, ids, starts=bank), lambda: env.step(SEED, state, next_task_ids=ids, starts=bank),
             lambda: env.reset_where(state, every, ids, starts=bank),
             lambda: env.rollout(SEED, state, 2, next_task_ids=ids, starts=bank),
             lambda: env.step_path(state, None, None, index, length, next_task_ids=ids, starts=bank)]
    for call in calls:
        with pytest.raises(ValueError, match="mymyr: .*start_ids"):
            call()
    calls = [lambda: env.reset(SEED, n), lambda: env.step(SEED, state), lambda: env.reset_where(state, every),
             lambda: env.rollout(SEED, state, 2), lambda: env.step_path(state, None, None, index, length)]
    for call in calls:
        with pytest.raises(ValueError, match="mymyr: .*need starts="):
            call()
    with pytest.raises(ValueError, match="^mymyr: start_ids: start id 4 of row 0 is outside the bank's 4 entries$"):
        env.reset(SEED, starts=bank, start_ids=np.full(n, B, np.int32))
    with pytest.raises(ValueError, match="^mymyr: next_start_ids: start id -1 of row 0 is outside"):
        env.step(SEED, state, starts=bank, next_start_ids=[-1, 0, 0, 0])
    with pytest.raises(ValueError, match="mymyr: Env.reset: give a number of environments or start_ids="):
        env.reset(SEED, n, starts=bank, start_ids=ids)
    with pytest.raises(ValueError, match="mymyr: Env.reset: starts must be a bank of starts"):
        env.reset(SEED, n, starts=make_starts(case, B, seed=1))
    with pytest.raises(ValueError, match="bank of other environments"):
        env.reset(SEED, n, starts=rj.Env(case.table, goals=True, starts=B + 1, device=dev).make_starts())

    good = make_starts(case, B, seed=5, valid=False)
    with pytest.raises(TypeError, match="mymyr: Env.make_starts takes a mymyr.rl.Starts"):
        env.make_starts((good.states, good.task_ids))
    for bad in (good._replace(states=good.states[:, :0]), good._replace(task_ids=good.task_ids[:-1]),
                good._replace(goal_pos=good.goal_pos.astype(np.float32)), good._replace(valid=good.task_ids)):
        with pytest.raises(ValueError, match="mymyr: Env.make_starts: "):
            env.make_starts(bad)
    with pytest.raises(ValueError, match="mymyr: Env.make_starts: mask= selects rows of starts"):
        env.make_starts(mask=every)

    plain = rj.Env(case.table, goals=True, max_steps=3, device=dev)
    assert plain.num_starts == 0
    state, _ = plain.reset(SEED, np.zeros(n, np.int32))
    assert state.start_ids == () and state.start_length == ()
    assert "final_start_ids" not in plain.step(SEED, state)[5]
    assert "start_ids" not in plain.state_dict(state) and "starts" not in plain.state_dict(state)["layout"]
    with pytest.raises(ValueError, match="mymyr: make_starts needs an environment with a bank of starts"):
        plain.make_starts(good)
    calls = [lambda: plain.reset(SEED, starts=bank), lambda: plain.step(SEED, state, starts=bank),
             lambda: plain.rollout(SEED, state, 2, starts=bank),
             lambda: plain.step_path(state, None, None, index, length, starts=bank),
             lambda: plain.reset(SEED, start_ids=ids), lambda: plain.step(SEED, state, next_start_ids=ids),
             lambda: plain.reset_where(state, every, start_ids=ids),
             lambda: plain.rollout(SEED, state, 2, next_start_ids=ids),
             lambda: plain.step_path(state, None, None, index, length, next_start_ids=ids)]
    for call in calls:
        with pytest.raises(ValueError, match="mymyr: .*starts="):
            call()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_lengths_of_any_integers(cases, dev):  # noqa: F811
    gpu(dev)
    case = cases("blocks")
    B = 4
    good = make_starts(case, B, seed=5, valid=False)
    env = rj.Env(case.table, goals=True, starts=B, device=dev)
    for value, dtype in ((-5, np.int64), (-(2**31), np.int64), (2**31 - 1, np.uint32), (-3, np.int16), (200, np.uint8)):
        bank = env.make_starts(good._replace(length=np.full(B, value, dtype)))
        assert np.asarray(bank.length).tolist() == [value] * B
    for value, dtype in ((2**40, np.int64), (-(2**31) - 1, np.int64), (2**31, np.uint32), (2**64 - 1, np.uint64)):
        with pytest.raises(ValueError, match="^mymyr: Env.make_starts: 'length' has a value that int32 cannot hold$"):
            env.make_starts(good._replace(length=np.full(B, value, dtype)))
    with pytest.raises(ValueError, match="^mymyr: Env.make_starts: 'length' must be int32 as a JAX array"):
        env.make_starts(good._replace(length=jnp.zeros(B, jnp.uint32)))
    assert np.asarray(env.make_starts(good._replace(length=None)).length).tolist() == [0] * B


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_an_entry_that_is_no_problem_stays_as_it_was(cases, dev):  # noqa: F811
    gpu(dev)
    case = cases("blocks")
    B = 4
    good = make_starts(case, B, seed=5, valid=False)
    ids_past, foreign = good.task_ids.copy(), good.states.copy()
    ids_past[0] = len(case.tasks)
    foreign[1, case.table.words - 1] |= np.uint64(1) << np.uint64(63)  # a slot no instance has
    own = Bank(case, B)
    for bad, row, message in ((good._replace(task_ids=ids_past), 0, "task id"),
                              (good._replace(states=foreign), 1, "slots")):
        env = rj.Env(case.table, goals=True, starts=B, device=dev)
        before = env.make_starts()
        if dev == "cpu":
            with pytest.raises(jax.errors.JaxRuntimeError, match="mymyr: .*" + message):
                jax.block_until_ready(env.make_starts(bad, before))
        else:
            bank = env.make_starts(bad, before)
            with pytest.raises(ValueError, match="mymyr: .*" + message):
                env.check_errors()
            assert_bank(bank, [own.entries[k] if k == row else
                               type(own.entries[0])(bad.states[k], int(bad.task_ids[k]), bad.goal_pos[k],
                                                    bad.goal_neg[k], int(bad.length[k])) for k in range(B)], message)
        assert_bank(before, own.entries, "the bank that was given")  # a bank is a value
    env.check_errors()


def test_an_entry_that_is_not_written_is_not_checked(cases):  # noqa: F811
    case = cases("blocks")
    B = 4
    good = make_starts(case, B, seed=5, valid=False)
    ids = good.task_ids.copy()
    ids[0] = len(case.tasks)
    env = rj.Env(case.table, goals=True, starts=B, device="cpu")
    for given in (dict(mask=np.arange(B) != 0), {}):
        starts = good._replace(task_ids=ids, valid=None if given else np.arange(B) != 0)
        bank = env.make_starts(starts, **given)
        np.testing.assert_array_equal(np.asarray(bank.task_ids)[1:], good.task_ids[1:])
    env.check_errors()


def test_a_walk_ends_at_a_dead_end():
    task = chain(4)
    walks = rj.RandomWalks(task, 3, 3, device="cpu")
    got = walks(0, 4, prefix=np.array([0, 1, 2, 3]), length=3)
    assert np.asarray(got.length).tolist() == [3, 2, 1, 0]
    assert np.asarray(got.valid).tolist() == [True, True, True, False]
