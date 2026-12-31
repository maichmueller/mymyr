"""mymyr.rl.jax: the functional JAX environment against rl::HostEnv step by step (states, labels, rewards,
terminated / truncated, final states, autoreset) under jit, vmap and lax.scan, on the CPU and (with a visible GPU) on
CUDA; batch splits, env ids and concurrent calls; the mctx adapter; flashbax items; the jnp prefix masks, novelty
rewards and HER relabels against the native ones.

Without JAX (or a mymyr built without the XLA FFI headers) the module is skipped. The GPU cases run only when a GPU is
made visible explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_jax.py

MYMYR_TEST_FULL_SUITE=1 runs the environment equality on all 22 suite tasks (the default: the small ones).
"""

import os
import threading

import numpy as np
import pytest

import mymyr
from mymyr import rl
from conftest import ROOT, SMALL_TASKS, TASKS, no_host_waits, text_task, walk
from python_children import run_code

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from mymyr._core import _rl_jax, _rl_torch  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.rl.jax as rj  # noqa: E402

NUMERIC = ROOT / "tests/data/numeric_tasks"
ALL_TASKS = sorted(p.stem for p in TASKS.glob("*.txt"))
SUITE = ALL_TASKS if os.environ.get("MYMYR_TEST_FULL_SUITE") else SMALL_TASKS


def devices():
    out = ["cpu"]
    try:
        if jax.devices("gpu"):
            out.append("cuda")
    except RuntimeError:
        pass
    return out


def test_task_ids_outside_the_table_are_reported():
    """Host ids are checked at the call; JAX ids by the native environment: on the CPU in the call, on a device by
    check_errors() and by the general path's next step."""
    table = rl.TaskTable([text_task("gripper__prob05"), text_task("gripper__prob05")])
    for device in devices():
        for path in ("auto", "general") if device == "cuda" else ("auto",):
            env = rj.Env(table, device=device, path=path)
            with pytest.raises(ValueError, match=r"^mymyr: task_ids: task id 99 of row 3 is outside the table's 2"):
                env.reset(None, np.array([0, 1, 0, 99], np.int32))
            state, _ = env.reset(None, np.array([0, 1, 0, 1], np.int32))
            with pytest.raises(ValueError, match=r"^mymyr: next_task_ids: task id 5 of row 0 is outside"):
                env.step(0, state, next_task_ids=[5, 0, 0, 0])
            with pytest.raises(ValueError, match=r"^mymyr: task_ids: task id -1 of row 2"):
                env.reset_where(state, np.array([False, False, True, False]), np.array([7, 7, -1, 0], np.int32))
            env.reset_where(state, np.array([True, False, False, False]), np.array([1, 7, -1, 0], np.int32))
            bad = jax.device_put(jnp.asarray([0, 1, 0, 99], jnp.int32), on(device))
            if device == "cpu":
                with pytest.raises(jax.errors.JaxRuntimeError, match="outside the table's 2 instances"):
                    jax.block_until_ready(env.reset(None, bad)[0].states)
                continue
            state, _ = env.reset(None, bad)
            if path == "general":  # the step's FFI call raises
                with pytest.raises(jax.errors.JaxRuntimeError, match="a task id outside the table's 2 instances"):
                    jax.block_until_ready(env.step(0, state)[0].states)
            else:
                with pytest.raises(ValueError, match="a task id outside the table's 2 instances"):
                    env.check_errors()
            env.check_errors()


def need_gpu():
    if "cuda" not in devices():
        pytest.skip("no visible CUDA device for JAX (set CUDA_VISIBLE_DEVICES and JAX_PLATFORMS)")
    import mymyr.cuda as mc

    if not mc.available():
        pytest.skip("mymyr sees no CUDA device")


def test_a_call_outside_a_trace_copies_nothing_from_the_host():
    """Whether a call is part of a trace is not found out by making an array: the calls that only read a state run under
    jax.transfer_guard("disallow")."""
    need_gpu()
    env = rj.Env(text_task("gripper__prob05"), device="cuda", max_steps=8)
    state, _ = env.reset(None, 4)
    env.observation(state), env.refresh(state)  # (compiles JAX's own programs)
    with jax.transfer_guard("disallow"):
        obs, refreshed = env.observation(state), env.refresh(state)
    assert np.array_equal(np.asarray(obs.count), np.asarray(refreshed.count))


# ------------------------------------------------------------------------------------------------ the reference


class HostRef:
    """rl::HostEnv (mymyr._core._rl_torch.Env on the CPU) on NumPy arrays: the reference of every step."""

    def __init__(self, task, n, seed, first_env=0, **cfg):
        self.env = _rl_torch.Env(task, seed=seed, **cfg)
        rw = self.env.row_words
        self.first_env = first_env
        self.states = np.tile(self.env.initial_states()[0], (n, 1))
        self.steps = np.zeros(n, np.int32)
        self.draws = np.zeros(n, np.uint64)
        self.count = np.full(n, self.env.initial_counts[0], np.int32)
        self.episode_return = np.zeros(n, np.float32)
        self.episode_over = np.zeros(n, np.bool_)
        self.n, self.rw, self.L = n, rw, self.env.label_width

    def step(self, action=None):
        n = self.n
        out = dict(
            reward=np.zeros(n, np.float32),
            terminated=np.zeros(n, np.bool_),
            truncated=np.zeros(n, np.bool_),
            count=np.zeros(n, np.int32),
            final_states=np.zeros((n, self.rw), np.uint64),
            schema=np.zeros(n, np.int32),
            binding=np.zeros((n, self.L), np.int32),
            invalid=np.zeros(n, np.bool_),
            goal=np.zeros(n, np.bool_),
            outcome=np.zeros(n, np.uint8),
            final_task_ids=np.zeros(n, np.int32),
            final_steps=np.zeros(n, np.int32),
            final_return=np.zeros(n, np.float32),
        )
        act = None if action is None else np.asarray(action, np.int64)
        self.env.step(self.states, steps=self.steps, draws=self.draws, action=act, first_env=self.first_env,
                      episode_return=self.episode_return, episode_over=self.episode_over, **out)
        self.count = out["count"]
        return out


def u64(x):
    return rj.as_words(jax.device_get(x))


def check_equal(ref, out, state, obs, t):
    """One JAX step against the reference's step."""
    s2, o2, reward, terminated, truncated, info = out
    assert np.array_equal(u64(s2.states), ref.states), t
    assert np.array_equal(np.asarray(s2.steps), ref.steps), t
    draws = np.asarray(s2.draws).astype(np.uint64)
    assert np.array_equal(draws[:, 0] | (draws[:, 1] << np.uint64(32)), ref.draws), t
    assert np.array_equal(np.asarray(s2.count), ref.count), t
    assert np.array_equal(np.asarray(o2.count), ref.count), t
    r = ref.last
    assert np.array_equal(np.asarray(reward), r["reward"]), t
    assert np.array_equal(np.asarray(terminated), r["terminated"]), t
    assert np.array_equal(np.asarray(truncated), r["truncated"]), t
    assert np.array_equal(np.asarray(info["goal"]), r["goal"]), t
    assert np.array_equal(np.asarray(info["invalid"]), r["invalid"]), t
    assert np.array_equal(np.asarray(info["schema"]), r["schema"]), t
    assert np.array_equal(np.asarray(info["binding"]), r["binding"]), t
    assert np.array_equal(u64(info["final_states"]), r["final_states"]), t
    for key in ("outcome", "final_task_ids", "final_steps", "final_return"):
        assert np.array_equal(np.asarray(info[key]), r[key]), (t, key)
    assert np.array_equal(np.asarray(s2.episode_return), ref.episode_return), t
    assert np.array_equal(np.asarray(s2.episode_over), ref.episode_over), t


CFG = dict(max_steps=12, step_reward=-1.0, goal_reward=2.5, dead_end_reward=-0.5)


def actions_for(t, count, gen):
    """The step's actions: the random policy (None) on most steps, given ones (some invalid) on every third."""
    if t % 3 != 2:
        return None
    a = (gen.random(count.shape[0]) * (count + 1).clip(min=1)).astype(np.int32)
    a[::7] = -1
    return a


def run_equal(task, device, n=64, steps=30, seed=5, **cfg):
    """A jitted JAX env equals HostEnv step by step; then lax.scan and vmap over the same trajectory."""
    env = rj.Env(task, device=device, **cfg)
    ref = HostRef(task, n, seed, **cfg)
    key = jax.random.key(seed)
    state, obs = env.reset(key, n)
    assert np.array_equal(u64(state.states), ref.states)
    assert np.array_equal(np.asarray(state.count), ref.count)
    step = jax.jit(env.step)
    gen = np.random.default_rng(3)
    start = state
    acts = []
    for t in range(steps):
        a = actions_for(t, ref.count, gen)
        acts.append(np.full(n, -2, np.int32) if a is None else a)
        ref.last = ref.step(a)
        out = step(key, state) if a is None else step(key, state, jnp.asarray(a))
        check_equal(ref, out, state, obs, t)
        state, obs = out[0], out[1]
    env.check_errors()
    return env, key, start, np.stack(acts), state


def scan_rollout(env, key, state, acts):
    """The same trajectory in one lax.scan (-2 rows: the random policy of that step)."""

    def body(s, a):
        rand = env.step(key, s)
        given = env.step(key, s, jnp.maximum(a, -1))
        pick = a[0] == -2
        out = jax.tree.map(lambda x, y: jnp.where(pick, x, y), rand, given)
        return out[0], (out[2], out[5]["final_states"])

    return jax.jit(lambda s, a: jax.lax.scan(body, s, a))(state, jnp.asarray(acts))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("atoms", ["dense", "reachable"])
@pytest.mark.parametrize("name", SUITE)
def test_jax_env_equals_host_env(name, atoms, device):
    if device == "cuda":
        need_gpu()
    task = text_task(name, atoms=atoms)
    env, key, start, acts, last = run_equal(task, device, **CFG)
    final, (rewards, finals) = scan_rollout(env, key, start, acts)
    for a, b in zip(jax.tree.leaves(final), jax.tree.leaves(last)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    # vmap: two halves as a batch dimension (per-row env ids keep each environment's stream)
    half = jax.tree.map(lambda x: x.reshape(2, x.shape[0] // 2, *x.shape[1:]), start)
    vstep = jax.jit(jax.vmap(env.step, in_axes=(None, 0)))
    whole = jax.jit(env.step)(key, start)
    split = vstep(key, half)
    for a, b in zip(jax.tree.leaves(whole), jax.tree.leaves(split)):
        assert np.array_equal(np.asarray(a), np.asarray(b).reshape(np.asarray(a).shape))
    if device == "cuda" and env.fast:
        env2 = rj.Env(task, device=device, path="general", **CFG)
        s2, _ = env2.reset(key, start.states.shape[0])
        g = jax.jit(env2.step)(key, s2)
        f = jax.jit(env.step)(key, env.reset(key, s2.states.shape[0])[0])
        assert np.array_equal(np.asarray(g[0].states), np.asarray(f[0].states))
        assert np.array_equal(np.asarray(g[2]), np.asarray(f[2]))


def test_autoreset_off_and_reset_where():
    task = text_task("blocks__probBLOCKS-8-0")
    for device in devices():
        env = rj.Env(task, device=device, autoreset=False, max_steps=4)
        ref = HostRef(task, 40, 2, autoreset=False, max_steps=4)
        key = jax.random.key(2)
        state, _ = env.reset(key, 40)
        step = jax.jit(env.step)
        for t in range(9):
            ref.last = ref.step()
            out = step(key, state)
            check_equal(ref, out, state, None, t)
            state = out[0]
            done = np.asarray(out[3]) | np.asarray(out[4])
            if done.any():
                ref.env.reset(ref.states, steps=ref.steps, count=ref.count, mask=done,
                              episode_return=ref.episode_return, episode_over=ref.episode_over)
                state, obs = jax.jit(env.reset_where)(state, jnp.asarray(done))
                assert np.array_equal(u64(state.states), ref.states)
                assert np.array_equal(np.asarray(obs.count), ref.count)
                assert np.array_equal(np.asarray(state.episode_return), ref.episode_return)
                assert np.array_equal(np.asarray(state.episode_over), ref.episode_over)
        env.check_errors()


def test_batch_splits_env_ids_and_threads():
    task = text_task("gripper__prob05")
    for device in devices():
        env = rj.Env(task, device=device, max_steps=7)
        key = jax.random.key(11)
        n = 300

        @jax.jit
        def rollout(state):
            def body(s, _):
                s, obs, r, term, trunc, info = env.step(key, s)
                return s, (r, info["schema"])

            return jax.lax.scan(body, state, None, length=20)

        whole, _ = env.reset(key, n)
        a, _ = env.reset(key, 120)
        b, _ = env.reset(key, n - 120, first_env=120)
        rw, (rr, rs) = rollout(whole)
        ra, (ar, as_) = rollout(a)
        rb, (br, bs) = rollout(b)
        assert np.array_equal(np.asarray(rw.states), np.concatenate([np.asarray(ra.states), np.asarray(rb.states)]))
        assert np.array_equal(np.asarray(rr), np.concatenate([np.asarray(ar), np.asarray(br)], axis=1))
        assert np.array_equal(np.asarray(rs), np.concatenate([np.asarray(as_), np.asarray(bs)], axis=1))
        # concurrent calls from threads (one Env, the device's XLA streams) give the same results
        results = [None] * 4

        def work(i):
            results[i] = jax.device_get(rollout(whole)[1])

        threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        for r in results:
            assert np.array_equal(r[0], np.asarray(rr)) and np.array_equal(r[1], np.asarray(rs))
        env.check_errors()


def test_keys_seed_the_counter_rng():
    task = text_task("blocks__probBLOCKS-8-0")
    env = rj.Env(task, device="cpu")
    assert np.array_equal(np.asarray(rj.key_seed(jax.random.key(7))), [7, 0])
    assert np.array_equal(np.asarray(rj.key_seed(jax.random.PRNGKey(7))), [7, 0])
    assert np.array_equal(np.asarray(rj.key_seed((1 << 40) + 3)), [3, 1 << 8])
    for seed in (-5, 5, np.uint32(2**32 - 5)):  # the 64 bits of the int, also of a traced one
        assert np.array_equal(np.asarray(jax.jit(rj.key_seed)(seed)), np.asarray(rj.key_seed(seed)))
    assert np.array_equal(np.asarray(rj.key_seed(-5)), [2**32 - 5, 2**32 - 1])
    # per-step keys: each step's draws follow its key
    state, _ = env.reset(None, 16)
    k1, k2 = jax.random.key(1), jax.random.key(2)
    a = env.step(k1, state)
    b = env.step(k2, state)
    ref1, ref2 = HostRef(task, 16, 1), HostRef(task, 16, 2)
    ref1.step()
    ref2.step()
    assert np.array_equal(u64(a[0].states), ref1.states) and np.array_equal(u64(b[0].states), ref2.states)
    # the jnp Philox equals the native one
    c = np.arange(40, dtype=np.uint32).reshape(10, 4)
    want = np.asarray(_rl_torch.philox(c, 0x1234_5678_9ABC_DEF0), dtype=np.uint32)
    got = np.stack(rj.rng.philox(c[:, 0], c[:, 1], c[:, 2], c[:, 3], 0x9ABCDEF0, 0x12345678), axis=-1)
    assert np.array_equal(np.asarray(got), want)


def test_expansions_equal_rl_expand():
    task = text_task("logistics00__probLOGISTICS-6-1")
    rng = np.random.default_rng(1)
    for device in devices():
        env = rj.Env(task, device=device)
        state, _ = env.reset(None, 32)
        key = jax.random.key(3)
        for _ in range(int(rng.integers(3, 9))):
            state = env.step(key, state)[0]
        rows = u64(state.states)
        x = rl.expand(task, rows, words=env.row_words, goal=True)
        flat = env.expand_flat(state.states, int(x.total) + 5)
        assert np.array_equal(u64(flat.succ)[: x.total], x.succ)
        assert np.array_equal(np.asarray(flat.parent)[: x.total], x.parent)
        assert np.array_equal(np.asarray(flat.schema)[: x.total], x.schema)
        assert np.array_equal(np.asarray(flat.binding)[: x.total], x.binding)
        assert np.array_equal(np.asarray(flat.goal)[: x.total], x.goal)
        assert np.array_equal(np.asarray(flat.offsets), x.offsets)
        assert int(flat.generated) == x.generated
        assert np.all(np.asarray(flat.parent)[x.total :] == -1)
        pad = env.expand(state.states, 16)
        p = x.pad(16)
        assert np.array_equal(np.asarray(pad.count), p.count)
        assert int(pad.generated) == x.generated
        assert np.array_equal(np.asarray(pad.mask), p.mask)
        assert np.array_equal(np.asarray(pad.schema), p.schema)
        assert np.array_equal(np.asarray(pad.binding), p.binding)
        assert np.array_equal(u64(pad.succ).reshape(p.succ.shape), p.succ)
        # vmap of the padded expansion
        v = jax.vmap(lambda s: env.expand(s, 16))(state.states.reshape(4, 8, -1))
        assert np.array_equal(np.asarray(v.schema).reshape(32, 16), p.schema)


def test_numeric_tasks():
    task = mymyr.Task.from_text(str(NUMERIC / "cs-counters.txt"))
    assert task.numeric_slots > 0
    assert rj.Env(task, max_steps=10).device == jax.devices()[0]  # as for a classical task
    key = jax.random.key(4)
    for name in devices():
        env = rj.Env(task, device=name, max_steps=10)
        ref = HostRef(task, 8, 4, max_steps=10)
        state, _ = env.reset(key, 8)
        for t in range(12):
            ref.last = ref.step()
            out = jax.jit(env.step)(key, state)
            check_equal(ref, out, state, None, t)
            state = out[0]
        assert env.fast == (name == "cuda")


@pytest.mark.parametrize("name", ["cs-drone", "cs-tpp", "m-refuel-adl"])
def test_denormal_numbers(name):
    """XLA runs its CPU targets in threads that take denormal numbers for zero: the conditions and effects of a task are
    those of the host all the same."""
    task = mymyr.Task.from_text(str(NUMERIC / f"{name}.txt"), numeric_storage="f64")
    table = rl.TaskTable([task])
    tiny = np.finfo(np.float64).smallest_subnormal
    values = np.array([tiny, -tiny, 3 * tiny, 1e-310, -1e-310, 0.0, 2.0])
    rows = np.array(task.encode(walk(task, steps=6, walks=1)))
    drawn = np.random.default_rng(1).integers(0, len(values), (len(rows), table.numeric_words))
    rows[:, table.words:] = values[drawn].view(np.uint64)
    want = rl.expand(table, rows, goal=True)
    offsets, ids = np.asarray(want.offsets), np.zeros(len(rows), np.int32)
    first = np.flatnonzero(np.diff(offsets) * ~np.asarray(rl.is_goal(table, rows)))
    assert len(first)
    for device in devices():
        env = rj.Env(table, device=device, autoreset=False)
        x = jax.device_put(rows.view(np.uint32), env.device)
        flat = rj.expand_flat(table, x, ids, capacity=want.total)
        np.testing.assert_array_equal(flat.offsets, offsets)
        np.testing.assert_array_equal(u64(flat.succ), want.succ)
        np.testing.assert_array_equal(flat.goal, want.goal)
        state = env.refresh(env.reset(None, len(rows))[0]._replace(states=x))
        np.testing.assert_array_equal(state.count, np.diff(offsets))
        info = env.step(0, state, ids)[-1]
        np.testing.assert_array_equal(u64(info["final_states"])[first], np.asarray(want.succ)[offsets[first]])


# ------------------------------------------------------------------------------------------------ mctx, flashbax


@pytest.mark.parametrize("policy", ["muzero", "gumbel"])
@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "gripper__prob05", "logistics00__probLOGISTICS-6-1"])
def test_mctx_on_successor_slots(name, policy):
    mctx = pytest.importorskip("mctx")
    task = text_task(name)
    B, K = 16, 32
    for device in devices():
        env = rj.Env(task, device=device, autoreset=False)
        value = rj.goal_count_value(task)
        recurrent = rj.mctx_recurrent_fn(env, value, num_actions=K)

        @jax.jit
        def search(state, key):
            root, invalid = rj.mctx_root(env, state, value, num_actions=K)
            if policy == "muzero":
                out = mctx.muzero_policy(None, key, root, recurrent, num_simulations=16, invalid_actions=invalid)
            else:
                out = mctx.gumbel_muzero_policy(
                    None, key, root, recurrent, num_simulations=16, invalid_actions=invalid, max_num_considered_actions=8
                )
            return out.action, out.search_tree.children_index

        # the adapter hands mctx no index: logits, values, rewards and discounts are floats, the embedding is data
        root, invalid = jax.jit(lambda s: rj.mctx_root(env, s, value, num_actions=K))(env.reset(None, B)[0])
        rec, _ = jax.jit(lambda s, a: recurrent(None, None, a, s))(env.reset(None, B)[0], jnp.zeros(B, jnp.int32))
        for x in (root.prior_logits, root.value, rec.prior_logits, rec.value, rec.reward, rec.discount):
            assert x.dtype == jnp.float32
        assert invalid.dtype == jnp.bool_ and invalid.shape == (B, K)
        state, obs = env.reset(None, B)
        step = jax.jit(env.step)
        for t in range(6):
            action, children = search(state, jax.random.key(t))
            again, _ = search(state, jax.random.key(t))
            assert np.array_equal(np.asarray(action), np.asarray(again))  # deterministic
            count = np.asarray(state.count)
            a = np.asarray(action)
            assert np.all((a >= 0) & ((a < count) | (count == 0))), (t, a, count)
            ch = np.asarray(children)  # mctx's node indices: -1 (unexpanded) or a node of the 16 simulations
            assert ch.min() >= -1 and ch.max() <= 16
            state, obs, reward, terminated, truncated, info = step(0, state, action)
            assert not np.any(np.asarray(info["invalid"]) & (count > 0))
            done = np.asarray(terminated)
            if done.any():
                state, obs = env.reset_where(state, jnp.asarray(done))
        env.check_errors()
    with pytest.raises(ValueError, match="autoreset"):
        rj.mctx_recurrent_fn(rj.Env(task, device="cpu"), rj.goal_count_value(task), num_actions=K)


def test_flashbax_item_buffer():
    fbx = pytest.importorskip("flashbax")
    task = text_task("blocks__probBLOCKS-8-0")
    for device in devices():
        env = rj.Env(task, device=device, max_steps=10, goal_reward=1.0)
        spec = rj.transition_spec(env)
        example = rj.transition_example(env)
        assert {k: (v.shape, v.dtype) for k, v in example.items()} == {k: (v.shape, v.dtype) for k, v in spec.items()}
        buf = fbx.make_item_buffer(max_length=4096, min_length=16, sample_batch_size=64, add_batches=True)
        key = jax.random.key(1)
        state, obs = env.reset(key, 32)

        @jax.jit
        def collect(state, obs, bstate):
            def body(c, _):
                state, obs, bstate = c
                out = env.step(key, state)
                bstate = buf.add(bstate, rj.transition_item(obs, None, out))
                return (out[0], out[1], bstate), None

            return jax.lax.scan(body, (state, obs, buf.init(example) if bstate is None else bstate), None, length=20)[0]

        state, obs, bstate = collect(state, obs, None)
        sample = jax.device_get(buf.sample(bstate, jax.random.key(2)).experience)
        for k, v in spec.items():
            assert sample[k].shape == (64, *v.shape) and sample[k].dtype == v.dtype
        rows = rj.as_words(sample["state"])
        nxt = rj.as_words(sample["next_state"])
        x = rl.expand(task, rows, words=env.row_words, goal=True)
        off = np.asarray(x.offsets)
        for i in range(64):
            s = int(sample["schema"][i])
            if s < 0:
                assert np.array_equal(nxt[i], rows[i])
                continue
            j = [
                j
                for j in range(off[i], off[i + 1])
                if x.schema[j] == s and np.array_equal(x.binding[j], sample["binding"][i])
            ]
            assert len(j) == 1 and np.array_equal(x.succ[j[0]], nxt[i])
            assert bool(sample["goal"][i]) == bool(x.goal[j[0]])
            assert float(sample["reward"][i]) == float(x.goal[j[0]])


# ------------------------------------------------------------------------------------------------ jnp helpers


def jwindow(task, n, steps, seed=3):
    from test_rl_ops import window

    return window(task, n=n, steps=steps, seed=seed)


def jtrajectory(task, n, steps, seed=3):
    from test_rl_ops import trajectory

    return trajectory(task, n=n, steps=steps, seed=seed)


def on(device):
    return jax.devices("gpu")[0] if device == "cuda" else jax.devices("cpu")[0]


@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "logistics00__probLOGISTICS-6-1", "sokoban-opt08-strips__p14"])
def test_jnp_prefix_masks_equal_native(name):
    from test_rl_ops import queries

    task = text_task(name)
    states, _ = jwindow(task, 24, 7)
    rows = states[-1]
    exp = rl.expand(task, rows)
    schema, prefix = queries(exp, 24)
    for device in devices():
        env = rj.Env(task, device=device)
        js = jax.device_put(jnp.asarray(rows.view(np.uint32)), on(device))
        flat = env.expand_flat(js, int(exp.total) + 8)
        pad = env.expand(js, 32)
        fm = jax.jit(rj.prefix_masks, static_argnums=(3, 4))
        for d in range(exp.label_width):
            want = rl.prefix_masks(exp, schema, prefix, d)
            q, p = jnp.asarray(schema), jnp.asarray(prefix)
            assert np.array_equal(np.asarray(fm(flat, q, p, d, task.num_objects)), want), (device, d)
            assert np.array_equal(np.asarray(fm(pad, q, p, d, task.num_objects)), want), (device, d)
            # rl.prefix_masks dispatches JAX expansions to the jnp version
            assert np.array_equal(np.asarray(rl.prefix_masks(pad, q, p, d, num_objects=task.num_objects)), want)
        want_s = rl.schema_masks(exp)
        assert np.array_equal(np.asarray(rj.schema_masks(flat, 24, task.num_schemas)), want_s)
        assert np.array_equal(np.asarray(rl.schema_masks(pad, num_schemas=task.num_schemas)), want_s)


def test_jnp_novelty_equals_native():
    task = text_task("gripper__prob05")
    states, _ = jwindow(task, 16, 20)
    for device in devices():
        seen = np.zeros((16, states.shape[-1]), np.uint64)
        jseen = jax.device_put(jnp.zeros((16, 2 * states.shape[-1]), jnp.uint32), on(device))
        upd = jax.jit(rj.novelty_update)
        for t in range(states.shape[0]):
            r, _ = rl.novelty_update(seen, states[t])
            jr, jseen = upd(jseen, jnp.asarray(states[t].view(np.uint32)))
            assert np.array_equal(np.asarray(jr), r), (device, t)
            assert np.array_equal(rj.as_words(jseen), seen)


@pytest.mark.parametrize("strategy", ["future", "final", "episode"])
def test_jnp_her_equals_native(strategy):
    task = text_task("sokoban-opt08-strips__p14")
    prev, states, done = jtrajectory(task, 12, 24)
    atoms = np.full(states.shape[-1], 0x0F0F0F0F0F0F0F0F, np.uint64)
    for device in devices():
        for subset in (None, 2, 5):
            for extras in (False, True):
                kw = dict(strategy=strategy, k=3, subset=subset, step_reward=-0.5, goal_reward=4.0)
                if extras:
                    kw.update(goal_atoms=atoms, env_ids=np.arange(100, 112, dtype=np.uint32), prev_states=prev)
                want = rl.her_relabel(states, done, seed=0xABCDEF123, **kw)
                js = jax.device_put(jnp.asarray(states.view(np.uint32)), on(device))
                jd = jax.device_put(jnp.asarray(done), on(device))
                jkw = dict(kw)
                if extras:
                    jkw.update(
                        goal_atoms=jnp.asarray(atoms.view(np.uint32)), env_ids=jnp.asarray(kw["env_ids"]),
                        prev_states=jax.device_put(jnp.asarray(prev.view(np.uint32)), on(device)),
                    )
                f = jax.jit(lambda s, d: rj.her_relabel(s, d, 0xABCDEF123, **jkw))
                got = f(js, jd)
                assert np.array_equal(rj.as_words(got.goal), want.goal), (device, subset, extras)
                for a, b in zip(got[1:], want[1:]):
                    assert np.array_equal(np.asarray(a), b), (device, subset, extras)
                # rl.her_relabel dispatches JAX arrays to the jnp version
                g2 = rl.her_relabel(js, jd, seed=0xABCDEF123, **jkw)
                assert np.array_equal(np.asarray(g2.source), want.source)
                assert np.array_equal(np.asarray(g2.valid), want.valid)


@pytest.mark.parametrize("name", ["gripper__prob05", "logistics00__probLOGISTICS-6-1"])
def test_indices_stay_in_range(name):
    """No index that mymyr.rl.jax computes reaches a gather or scatter out of range (checkify's index checks over the
    step, the expansions, the masks, HER, novelty, random actions and flashbax items), and the FFI outputs that are
    labels or counts stay in their ranges (-1 only as the documented "none"). The mctx adapter passes no index to mctx
    (prior logits, values, rewards, discounts are floats; the embedding is data): mctx's own indices are checked in
    test_mctx_on_successor_slots (checkify cannot check mctx's batched scatters)."""
    from jax.experimental import checkify

    def checked(f, *args):
        err, out = jax.jit(checkify.checkify(f, errors=checkify.index_checks))(*args)
        err.throw()
        return out

    # the check is live for the scatter mode the masks use
    with pytest.raises(checkify.JaxRuntimeError, match="out-of-bounds"):
        checked(lambda r: jnp.zeros((4, 3), jnp.uint8).at[r, 0].max(1, mode="promise_in_bounds"), jnp.array([4]))
    task = text_task(name)
    S, O = task.num_schemas, task.num_objects
    n = 24
    for device in devices():
        env = rj.Env(task, device=device, max_steps=5)
        key = jax.random.key(3)
        state, obs = env.reset(key, n)
        ids = np.asarray(state.env_ids)
        reached, done = [], []
        for t in range(12):
            if t % 3 == 2:
                a = jnp.asarray((np.arange(n) % 7 - 1).astype(np.int32))  # -1 and slots at or past the count
                out = checked(lambda s, a: env.step(key, s, a), state, a)
            else:
                out = checked(lambda s: env.step(key, s), state)
            s2, o2, reward, terminated, truncated, info = out
            assert np.all(np.asarray(s2.count) >= 0) and np.array_equal(np.asarray(s2.env_ids), ids)
            sch, bnd = np.asarray(info["schema"]), np.asarray(info["binding"])
            assert np.all((sch >= -1) & (sch < S)) and np.all((bnd >= -1) & (bnd < O))
            assert np.all((sch >= 0) | np.asarray(info["invalid"]) | (np.asarray(state.count) == 0))
            ra = np.asarray(checked(lambda s: env.random_actions(key, s, 3), s2))
            c = np.asarray(s2.count)
            assert np.all((ra >= 0) & ((ra < np.minimum(c, 3)) | (c == 0)))
            checked(lambda o, s: rj.transition_item(o, None, env.step(key, s)), o2, s2)
            reached.append(info["final_states"])
            done.append(terminated | truncated)
            state = s2
        checked(lambda s, m: env.reset_where(s, m), state, jnp.asarray(np.arange(n) % 2 == 0))
        pad = env.expand(state.states, 16)
        flat = env.expand_flat(state.states, 600)
        par = np.asarray(flat.parent)
        total = min(int(np.asarray(flat.offsets)[-1]), par.shape[0])
        assert np.all((par[:total] >= 0) & (par[:total] < n)) and np.all(par[total:] == -1)
        assert np.all(np.diff(np.asarray(flat.offsets)) >= 0) and np.asarray(flat.offsets)[0] == 0
        for e in (pad, flat):
            es, eb = np.asarray(e.schema), np.asarray(e.binding)
            assert np.all((es >= -1) & (es < S)) and np.all((eb >= -1) & (eb < O))
        m = np.asarray(pad.mask)
        assert np.all(np.asarray(pad.schema)[m] >= 0)
        qs = jnp.asarray(np.asarray(pad.schema)[:, 0].clip(0))
        qp = jnp.asarray(np.asarray(pad.binding)[:, 0])
        for d in range(pad.binding.shape[-1] + 1):
            for e in (pad, flat):
                checked(lambda e, s, p: rj.prefix_masks(e, s, p, d, O), e, qs, qp)
        for e in (pad, flat):
            checked(lambda e: rj.schema_masks(e, n, S), e)
        states, dones = jnp.stack(reached), jnp.stack(done)
        for strategy in ("future", "final", "episode"):
            for subset in (None, 2):
                h = checked(lambda s, d: rj.her_relabel(s, d, 7, strategy=strategy, k=3, subset=subset), states, dones)
                src = np.asarray(h.source)
                assert np.all((src >= 0) & (src < states.shape[0]))
        checked(lambda a, b: rj.novelty_update(a, b), jnp.zeros((n, states.shape[-1]), jnp.uint32), states[0])
        env.check_errors()


def test_random_actions_are_the_random_policy():
    task = text_task("gripper__prob05")
    for device in devices():
        env = rj.Env(task, device=device, max_steps=5)
        key = jax.random.key(4)
        state, _ = env.reset(key, 50, first_env=7)
        step = jax.jit(env.step)
        ra = jax.jit(env.random_actions, static_argnums=2)
        with pytest.raises(ValueError, match="max_actions"):
            env.random_actions(key, state, 0)
        for _ in range(10):
            a = ra(key, state, None)
            r1 = step(key, state)
            r2 = step(key, state, a)
            for x, y in zip(jax.tree.leaves(r1), jax.tree.leaves(r2)):
                assert np.array_equal(np.asarray(x), np.asarray(y))
            limited = np.asarray(ra(key, state, 2))
            assert np.all(limited < np.maximum(np.minimum(np.asarray(state.count), 2), 1))
            state = r1[0]


# ------------------------------------------------------------------------------------------------ episode visits


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("autoreset", [False, True])
@pytest.mark.parametrize("name", ["gripper__prob05", "numeric", "suite"])
def test_visited_rollouts_equal_cpu_pool(name, autoreset, threads):
    tasks = [text_task("gripper__prob05")]
    if name in ("numeric", "suite"):
        numeric = mymyr.Task.from_text(str(NUMERIC / "cs-counters.txt"))
        tasks = [numeric] if name == "numeric" else [*tasks, numeric]
    table = rl.TaskSuite.group(tasks) if name == "suite" else rl.TaskTable(tasks)
    n, seed = 12, 71
    cfg = dict(track_visited=True, max_steps=7, autoreset=autoreset, sampler=None)
    env = rj.Env(table, device="cpu", **cfg)
    pool = rl.CpuEnvPool(table, n, seed=seed, threads=threads, **cfg)
    ids = np.arange(n, dtype=np.int32) % len(tasks)
    state, _ = env.reset(seed, ids)
    initial = state
    batch = pool.reset(task_ids=ids)
    histories = [{s} for s in rl.decode(table, np.asarray(batch.states), ids)]
    step = jax.jit(env.step)
    for t in range(24):
        actions = np.full(n, -1, np.int32) if t % 5 == 0 else None
        nxt = 1 - ids if name == "suite" else ids
        before = state
        state, obs, reward, term, trunc, info = step(seed, state, actions, next_task_ids=nxt)
        batch = pool.step(actions=actions, next_task_ids=nxt)
        for left, right in ((u64(state.states), batch.states), (reward, batch.reward), (term, batch.terminated),
                            (trunc, batch.truncated), (info["revisited"], batch.revisited),
                            (info["schema"], batch.schema), (info["binding"], batch.binding),
                            (u64(info["final_states"]), batch.final_states), (state.task_ids, batch.task_ids)):
            np.testing.assert_array_equal(left, right)
        reached = rl.decode(table, u64(info["final_states"]), ids)
        absorbed = np.asarray(before.at_goal) | (np.asarray(before.steps) >= 7) | (np.asarray(before.count) == 0)
        expected = [s in histories[i] and (autoreset or not absorbed[i]) for i, s in enumerate(reached)]
        np.testing.assert_array_equal(info["revisited"], expected)
        done = np.asarray(term) | np.asarray(trunc)
        observed = rl.decode(table, u64(state.states), np.asarray(state.task_ids))
        for i, s in enumerate(reached):
            histories[i].add(s)
            if autoreset and done[i]:
                histories[i] = {observed[i]}
        ids = np.asarray(state.task_ids).copy()
        assert not np.asarray(state.visited_status).any()
        if t % 4 == 0:
            if not autoreset:
                mask = done.copy()
                state, _ = jax.jit(env.reset_where)(state, mask, ids)
                pool.reset(env_ids=np.flatnonzero(mask).astype(np.int32), task_ids=ids[mask])
                for i in np.flatnonzero(mask):
                    histories[i] = {tasks[int(ids[i])].initial_state}
            np.testing.assert_array_equal(jax.jit(env.refresh)(state).visited, state.visited)
            assert np.asarray(state.visited_count).max() <= 8
    # Reusing an earlier pytree retains its original tables and random stream.
    again = step(seed, initial, np.full(n, -1, np.int32))
    assert np.asarray(again[-1]["revisited"]).all()
    np.testing.assert_array_equal(initial.visited_count, np.ones(n, np.int32))


VISITED_FIELDS = ("states", "task_ids", "steps", "count", "at_goal", "visited", "visited_count", "visited_status")


@pytest.mark.parametrize("capacity", [2, True])
@pytest.mark.parametrize("autoreset", [False, True])
@pytest.mark.parametrize("name", ["gripper__prob05", "numeric", "suite"])
def test_cuda_visited_tables_equal_cpu(name, autoreset, capacity):
    """A CUDA Env keeps the CPU Env's tables word for word: steps (fast and general paths, overflow at H = 2, also
    after the overflow status is zeroed), reset_where, clear_visited and jitted scans. The compiled calls of the fast
    path do not wait for the device."""
    need_gpu()
    tasks = [text_task("gripper__prob05")]
    if name in ("numeric", "suite"):
        numeric = mymyr.Task.from_text(str(NUMERIC / "cs-counters.txt"))
        tasks = [numeric] if name == "numeric" else [*tasks, numeric]
    table = rl.TaskSuite.group(tasks) if name == "suite" else rl.TaskTable(tasks)
    n, seed = 12, 71
    cfg = dict(track_visited=capacity, max_steps=7, autoreset=autoreset, sampler=None)
    envs = rj.Env(table, device="cpu", **cfg), rj.Env(table, device="cuda", **cfg)
    ids = np.arange(n, dtype=np.int32) % len(tasks)
    states = [env.reset(seed, ids)[0] for env in envs]

    def expect_equal(a, b, where):
        for field in VISITED_FIELDS:
            np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)),
                                          err_msg=f"{where} {field}")

    expect_equal(*states, "reset")
    steps = [jax.jit(env.step) for env in envs]
    clear = [jax.jit(env.clear_visited) for env in envs]
    fast = name == "gripper__prob05"
    for t in range(24):
        actions = np.full(n, -1, np.int32) if t % 5 == 0 else None
        nxt = 1 - ids if name == "suite" else ids
        outs = [steps[0](seed, states[0], actions, next_task_ids=nxt)]
        with no_host_waits(fast and t > 1):  # the first call of each signature compiles
            outs.append(steps[1](seed, states[1], actions, next_task_ids=nxt))
        states = [out[0] for out in outs]
        expect_equal(*states, t)
        for k, field in ((2, "reward"), (3, "terminated"), (4, "truncated")):
            np.testing.assert_array_equal(np.asarray(outs[0][k]), np.asarray(outs[1][k]), err_msg=f"{t} {field}")
        np.testing.assert_array_equal(np.asarray(outs[0][-1]["revisited"]), np.asarray(outs[1][-1]["revisited"]))
        ids = np.asarray(states[0].task_ids).copy()
        done = np.asarray(outs[0][3]) | np.asarray(outs[0][4])
        if t % 4 == 0 and not autoreset:
            states = [jax.jit(env.reset_where)(state, done, ids)[0] for env, state in zip(envs, states)]
            expect_equal(*states, f"{t} reset_where")
        if t % 6 == 3:
            mask = np.arange(n) % 3 == t % 2
            with no_host_waits():
                states = [call(state, mask) for call, state in zip(clear, states)]
            expect_equal(*states, f"{t} clear_visited")
        if t in (8, 14):
            # an acknowledged overflow: saturated rows set their bit again on the next step
            states = [state._replace(visited_status=jnp.zeros_like(state.visited_status)) for state in states]
    if capacity == 2:
        assert np.asarray(states[1].visited_status).any()

    def rollout(env, state):
        def body(s, _):
            out = env.step(seed, s, next_task_ids=nxt)
            return out[0], out[-1]["revisited"]
        return jax.lax.scan(body, state, None, length=6)

    scans = [jax.jit(lambda s, env=env: rollout(env, s))(state) for env, state in zip(envs, states)]
    expect_equal(scans[0][0], scans[1][0], "scan")
    np.testing.assert_array_equal(np.asarray(scans[0][1]), np.asarray(scans[1][1]))


def test_visited_overflow_clear_reset_and_scan():
    task = text_task("gripper__prob05")
    env = rj.Env(task, device="cpu", track_visited=2, sampler=None, dead_end="none", max_steps=3)
    start, _ = env.reset(8, 6)

    @jax.jit
    def rollout(state):
        def body(s, _):
            out = env.step(8, s)
            return out[0], out[-1]["revisited"]
        return jax.lax.scan(body, state, None, length=8)

    state, flags = rollout(start)
    pool = rl.CpuEnvPool(task, 6, track_visited=2, sampler=None, dead_end="none", max_steps=3, seed=8)
    expected = [np.asarray(pool.step().revisited).copy() for _ in range(8)]
    np.testing.assert_array_equal(flags, expected)
    status = np.asarray(state.visited_status)
    assert status.shape == (6,) and set(status.tolist()) <= {0, 1} and status.any()
    np.testing.assert_array_equal(pool.visited_status, status)
    # a row whose table is full overflowed
    assert np.all(status[np.asarray(state.visited_count) == 2] == 1)
    mask = np.array([True, False, True, False, False, True])
    cleared = jax.jit(env.clear_visited)(state, mask)
    np.testing.assert_array_equal(cleared.visited_count, np.where(mask, 1, state.visited_count))
    np.testing.assert_array_equal(np.asarray(cleared.visited)[~mask], np.asarray(state.visited)[~mask])
    np.testing.assert_array_equal(cleared.states, state.states)
    np.testing.assert_array_equal(cleared.visited_status, status)
    reset, _ = jax.jit(env.reset_where)(state, mask)
    np.testing.assert_array_equal(np.asarray(reset.visited)[~mask], np.asarray(state.visited)[~mask])
    np.testing.assert_array_equal(reset.visited_status, status)
    moved = state._replace(states=start.states)
    moved = jax.jit(env.clear_visited)(moved)
    np.testing.assert_array_equal(moved.visited, start.visited)
    np.testing.assert_array_equal(moved.visited_count, start.visited_count)


HOST_VALUES = """
import jax
import numpy as np
import mymyr.rl.jax as rj
from mymyr import encoding, rl
from conftest import text_task

gripper = text_task("gripper__prob05")
suite = rl.TaskSuite([rl.TaskTable([gripper] * 2), rl.TaskTable([text_task("blocks__probBLOCKS-8-0")])])
encoders = [encoding.FlatRelationEncoder(t) for t in suite.tables]
device = jax.devices()[1]
ids, mask, actions = np.array([1, 0, 1, 2], np.int32), np.array([True, False, True, False]), np.array([0, 1, 0, 0])
goals = dict(zip(("goal_pos", "goal_neg"), (g.view(np.uint32) for g in rl.goal_masks(suite, ids)), strict=True))
for capacities in (None, dict(entities=1 << 10, args=1 << 12)):
    env = rj.Env(suite, device=device, goals=True, track_visited=True, max_steps=8, observation=encoders,
                 obs_capacities=capacities)
    with jax.transfer_guard_device_to_device("disallow_explicit"):
        env.reset(3, 4)
        state, obs = env.reset(3, ids, **goals)
        state, obs = env.reset_where(state, mask)
        state, obs = env.reset_where(state, mask, ids, key=4, **goals)
        state = env.refresh(env.clear_visited(state, mask))
        chosen = env.random_actions(5, state)
        step = env.step(6, state, actions, next_task_ids=ids)
        expansion = env.expand(state.states, 8, ids)
    assert {d for x in jax.tree.leaves((state, obs, chosen, step, expansion)) for d in x.devices()} == {device}
print("ok")
"""


def test_host_values_go_to_the_device_of_the_environment():
    """They are not on the default device in between, from which another device's environment would read them back."""
    run = run_code(HOST_VALUES, capture_output=True, check=False, timeout=600, env={
        **os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2"})
    assert run.returncode == 0 and run.stdout.strip() == "ok", run.stderr[-4000:]


def test_visited_vmap_keeps_each_batch_status():
    task = text_task("gripper__prob05")
    env = rj.Env(task, device="cpu", track_visited=2, sampler=None, dead_end="none")
    cpu = jax.devices("cpu")[0]  # the CPU environment's arrays, also beside a GPU
    keys = jax.device_put(np.array([8, 9], np.int32), cpu)
    starts, _ = jax.jit(jax.vmap(lambda key: env.reset(key, 3)))(keys)
    # The first batch stays in place; the second inserts new states and overflows.
    exp = rl.expand(task, [task.initial_state])
    initial = task.encode([task.initial_state])[0]
    move = int(np.flatnonzero(np.any(np.asarray(exp.succ) != initial, axis=1))[0])
    actions = jax.device_put(np.array([[-1, -1, -1], [move, move, move]], np.int32), cpu)
    out = jax.jit(jax.vmap(env.step))(keys, starts, actions)
    np.testing.assert_array_equal(out[0].visited_status, [[0, 0, 0], [1, 1, 1]])
    for i, key in enumerate([8, 9]):
        start = jax.tree.map(lambda x: x[i], starts)
        single = jax.jit(env.step)(key, start, actions[i])
        for a, b in zip(jax.tree.leaves(single), jax.tree.leaves(out)):
            np.testing.assert_array_equal(a, b[i])
    reset, _ = jax.jit(jax.vmap(env.reset_where))(out[0], jax.device_put(np.ones((2, 3), bool), cpu))
    np.testing.assert_array_equal(reset.visited_count, np.ones((2, 3), np.int32))
    np.testing.assert_array_equal(reset.visited_status, [[0, 0, 0], [1, 1, 1]])
    cleared = jax.jit(jax.vmap(env.clear_visited))(out[0])
    np.testing.assert_array_equal(cleared.visited_count, np.ones((2, 3), np.int32))


def test_visited_states_split_and_join_by_rows():
    task = text_task("gripper__prob05")
    env = rj.Env(task, device="cpu", track_visited=2, sampler=None, dead_end="none")
    state, _ = env.reset(3, 4)
    exp = rl.expand(task, [task.initial_state])
    initial = task.encode([task.initial_state])[0]
    move = int(np.flatnonzero(np.any(np.asarray(exp.succ) != initial, axis=1))[0])
    # rows 0 and 2 move (and overflow at H = 2), rows 1 and 3 stay
    actions = jnp.array([move, -1, move, -1], jnp.int32)
    step = jax.jit(env.step)
    full = step(5, state, actions)
    np.testing.assert_array_equal(full[0].visited_status, [1, 0, 1, 0])
    order = np.array([2, 1, 3, 0])
    head = jax.tree.map(lambda x: x[order[:2]], state)
    tail = jax.tree.map(lambda x: x[order[2:]], state)
    joined = jax.tree.map(lambda x, y: jnp.concatenate([x, y]), head, tail)
    for part, rows in ((head, order[:2]), (joined, order)):
        out = step(5, part, actions[rows])
        for got, want in zip(jax.tree.leaves(out[0]), jax.tree.leaves(full[0])):
            np.testing.assert_array_equal(got, np.asarray(want)[rows])
        np.testing.assert_array_equal(out[-1]["revisited"], np.asarray(full[-1]["revisited"])[rows])


@pytest.mark.parametrize("name", ["gripper__prob05", "numeric"])
def test_visited_mask_of_flat_successor_hashes(name):
    task = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-counters.txt")) if name == "numeric" \
        else text_task(name)
    env = rj.Env(task, device="cpu", track_visited=64, sampler=None, dead_end="none", autoreset=False)
    state, _ = env.reset(1, 4)

    def u64(x):
        return np.ascontiguousarray(np.asarray(x)).view(np.uint64)

    history = [{s} for s in task.decode(u64(state.states))]
    step = jax.jit(env.step)
    for t in range(5):
        state = step(t, state)[0]
        for i, s in enumerate(task.decode(u64(state.states))):
            history[i].add(s)
    flat = env.expand_flat(state.states, 256, hashes=True)
    total = int(np.asarray(flat.offsets)[-1])
    parent = np.asarray(flat.parent)[:total]
    succ = task.decode(u64(flat.succ)[:total])
    expected = [s in history[int(p)] for s, p in zip(succ, parent)]
    assert any(expected)
    got = jax.jit(rj.visited_mask)(state.visited, state.visited_count, flat.succ_hash[:total], flat.parent[:total])
    np.testing.assert_array_equal(got, expected)


def test_jnp_visited_mask_refuses_64_bit_inputs_without_x64():
    table = np.zeros((2, 4), np.uint64)
    hashes = np.zeros(3, np.uint64)
    parent = np.zeros(3, np.int32)
    with jax.enable_x64(False):
        with pytest.raises(TypeError, match="64-bit table needs JAX x64"):
            rj.visited_mask(table, np.zeros(2, np.int32), hash_halves(hashes), parent)
        with pytest.raises(TypeError, match="64-bit succ_hash needs JAX x64"):
            rj.visited_mask(table.view(np.uint32), np.zeros(2, np.int32), hashes, parent)
        assert not np.asarray(rj.visited_mask(table.view(np.uint32), np.zeros(2, np.int32), hash_halves(hashes),
                                              parent)).any()
    with jax.enable_x64(True):
        assert not np.asarray(rj.visited_mask(table, np.zeros(2, np.int32), hashes, parent)).any()


def test_visited_absorbing_goal_and_disabled_tracking():
    task = text_task("gripper__prob05")
    env = rj.Env(task, device="cpu", goals=True, track_visited=8, autoreset=False)
    state, _ = env.reset(0, 4)
    zero = jnp.zeros_like(state.goal_pos)
    state = env.refresh(state._replace(goal_pos=zero, goal_neg=zero))
    out = jax.jit(env.step)(0, state, jnp.full(4, -1, jnp.int32))
    assert np.asarray(out[3]).all()
    assert not np.asarray(out[-1]["revisited"]).any()
    np.testing.assert_array_equal(out[0].visited, state.visited)
    off = rj.Env(task, device="cpu")
    state, _ = off.reset(0, 4)
    assert state.visited.shape == (4, 0)
    assert state.visited_status.shape == (4, 0)
    assert not np.asarray(jax.jit(off.step)(0, state)[-1]["revisited"]).any()
    np.testing.assert_array_equal(off.clear_visited(state).states, state.states)


@pytest.mark.parametrize("capacity", [0, 1, 3, -2, (1 << 20) + 1, 2.5, None])
def test_jax_visited_capacity_validation(capacity):
    with pytest.raises((ValueError, TypeError), match="track_visited"):
        rj.Env(text_task("gripper__prob05"), device="cpu", track_visited=capacity)


def test_jax_visited_default_capacity():
    task = text_task("gripper__prob05")
    with pytest.raises(ValueError, match="max_steps"):
        rj.Env(task, device="cpu", track_visited=True)
    assert rj.Env(task, device="cpu", track_visited=True, max_steps=7).visited_capacity == 16


def hash_halves(x):
    return np.ascontiguousarray(x, dtype=np.uint64).view(np.uint32).reshape(*x.shape, 2)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
def test_jnp_visited_mask_equals_numpy(x64, mapped):
    h, n = 16, 4
    reserved = 0x9E3779B97F4A7C15
    table = np.zeros((n, h), np.uint64)
    count = np.array([8, h, 0, 12], np.int32)
    keys = [0, reserved, 15, 31, 47, (1 << 63) + 15, (1 << 32) + 15, 2, 3, 4, 5, 6, 7]
    for i, size in enumerate([8, 12, 0, 12]):
        for k in keys[:size]:
            key = k or reserved
            at = key & (h - 1)
            while table[i, at] and int(table[i, at]) != key:
                at = (at + 1) & (h - 1)
            table[i, at] = key
    hashes = np.tile(np.array([*keys, 1, 8, 16, 32, (1 << 64) - 1], np.uint64), n + 1)
    parent = np.repeat(np.arange(-1, n, dtype=np.int32), len(hashes) // (n + 1))
    rows = np.array([3, 0, -1, 1], np.int32) if mapped else None
    expected = rl.visited_mask(table, count, hashes, parent, rows=rows)
    with jax.enable_x64(x64):
        jt = jnp.asarray(table if x64 else hash_halves(table).reshape(n, 2 * h))
        jh = jnp.asarray(hashes if x64 else hash_halves(hashes))
        for lookup in (rj.visited_mask, rl.visited_mask):
            got = jax.jit(lookup)(jt, jnp.asarray(count), jh, jnp.asarray(parent), rows=rows)
            np.testing.assert_array_equal(got, expected)
        both = jax.jit(jax.vmap(lambda t: rj.visited_mask(t, count, jh, parent, rows=rows)))(jnp.stack([jt, jt]))
        np.testing.assert_array_equal(both, np.stack([expected, expected]))


def test_jnp_visited_mask_empty_padding_and_full_probe():
    table = jnp.zeros((0, 4), jnp.uint32)
    hashes = jnp.zeros((3, 2), jnp.uint32)
    assert not np.asarray(jax.jit(rj.visited_mask)(table, jnp.zeros(0, jnp.int32), hashes, jnp.full(3, -1))).any()
    table = jnp.array([[1, 0, 3, 0]], jnp.uint32)
    assert not np.asarray(jax.jit(rj.visited_mask)(table, jnp.array([2]), hashes, jnp.zeros(3, jnp.int32))).any()
    assert not np.asarray(rj.visited_mask(table, jnp.array([2]), hashes, jnp.zeros(3, jnp.int32),
                                        rows=jnp.zeros(0, jnp.int32))).any()
    assert rj.visited_mask(table, jnp.array([2]), jnp.zeros((0, 2), jnp.uint32), jnp.zeros(0, jnp.int32)).shape == (0,)
