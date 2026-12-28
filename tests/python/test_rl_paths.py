"""step_path of the environments against single steps of every environment: row i is as after its own steps, up to the
end of its path, and nothing of it changes afterwards.

The CUDA cases run only when a GPU is made visible explicitly (conftest.py hides GPUs by default)."""

import contextlib
import functools

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import cuda_graph, no_host_waits
from test_rl_episodes import ends
from test_rl_state import BACKENDS, CASES, N, equal, host, open_env, run, visible, walks

pytestmark = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the loki front end")

T = 5
GAMMA = 0.9
RESULTS = ("reward", "terminated", "truncated", "goal", "invalid", "final_states", "cost", "outcome", "final_task_ids",
           "final_steps", "final_return", "final_cost")
ENDINGS = ("terminated", "truncated", "invalid")
# instances that start in their goal, in a dead end, or walk until the step limit
ENDS = (ends, dict(max_steps=4, costs=True, step_reward=-0.1, dead_end_reward=-0.5))


def kind(backend):
    return backend.split("-")[0]


def state_rows(columns):
    """The state words of the columns as uint64 [N, words + numeric_words]."""
    states = np.ascontiguousarray(columns["states"])
    return states.reshape(len(states), -1).view(np.uint64).copy()


def lookahead(env, columns, rng):
    """Paths of T actions from the current rows: a random walk with rl.expand, some of whose actions are inapplicable,
    and lengths from -1 to T + 2."""
    states, task_ids = state_rows(columns), columns["task_ids"]
    n, width = len(task_ids), env.env.label_width
    index = np.full((n, T), -1, np.int64)
    schema, binding = np.full((n, T), -1, np.int32), np.full((n, T, width), -1, np.int32)
    for k in range(T):
        exp = rl.expand(env.table, states, task_ids)
        offsets = np.asarray(exp.offsets).astype(np.int64)
        count = np.diff(offsets)
        has = count > 0
        pick = rng.integers(0, 1 << 30, n) % np.maximum(count, 1)
        at = (offsets[:-1] + pick)[has]
        index[has, k] = pick[has]
        schema[has, k] = np.asarray(exp.schema)[at]
        binding[has, k, :exp.binding.shape[1]] = np.asarray(exp.binding)[at]
        succ = np.asarray(exp.succ)[at]
        states[has] = 0
        states[has, :succ.shape[1]] = succ
    bad = rng.random((n, T)) < 0.06
    index[bad] = rng.choice([-1, 10**6], bad.sum())
    schema[bad] = -1
    return index, schema, binding, rng.integers(-1, T + 3, n)


def wide(states, words, env):
    """A pool batch's state rows, as wide as the batch's widest instance, at the width of a snapshot's rows."""
    W = env.env.row_words - env.env.numeric_words
    out = np.zeros((len(states), env.env.row_words), np.uint64)
    out[:, :words] = states[:, :words]
    out[:, W:] = states[:, words:]
    return out


def single(env, backend, index, schema, binding, **options):
    """One step of every environment: the results that a path reports, as NumPy arrays."""
    index, schema, binding = (np.ascontiguousarray(x) for x in (index, schema, binding))
    if kind(backend) == "pool":
        batch = env.env.step(actions=index, **options)
        if env.inputs is not None:
            env.inputs.step(batch)
        out = {name: np.array(getattr(batch, name)) for name in RESULTS if getattr(batch, name) is not None}
        out["final_states"] = wide(out["final_states"], batch.words, env)
        return out
    if kind(backend) == "jax":
        env.state, _, reward, terminated, truncated, info = env._step(env.key, env.state, index.astype(np.int32),
                                                                      **options)
        info = info | dict(reward=reward, terminated=terminated, truncated=truncated)
        return {name: host(info[name]) for name in RESULTS if name in info}
    at = functools.partial(env.torch.as_tensor, device=env.env.device)
    action = (at(schema), at(binding)) if kind(backend) == "label" else at(index)
    result = env.env.step(action, **options)
    return {name: host(getattr(result, name)) for name in RESULTS if getattr(result, name) is not None}


def path_step(env, backend, index, schema, binding, length, *, waits=True, compiled=False, **options):
    """step_path of the environments: its fields as NumPy arrays. ``waits=False``: under the wait guard."""
    guard = contextlib.nullcontext() if waits else no_host_waits(first=True)
    if kind(backend) == "pool":
        path = env.env.step_path(None, None, index, length, inputs=env.inputs, **options)
        out = {name: np.array(x) for name, x in path._asdict().items() if x is not None and name != "batch"}
        if "final_states" in out:
            out["final_states"] = wide(out["final_states"], path.batch.words, env)
        return out, path
    if kind(backend) == "jax":
        import jax

        step = functools.partial(env.env.step_path, **options)
        step = jax.jit(step) if compiled else step
        with guard:
            env.state, path = step(env.state, None, None, index, length)
    else:
        at = functools.partial(env.torch.as_tensor, device=env.env.device)
        if "next_task_ids" in options:  # (on the device: the upload of host ids waits)
            options = options | dict(next_task_ids=at(options["next_task_ids"]))
        given = (at(schema), at(binding), None) if kind(backend) == "label" else (None, None, at(index))
        length = at(length)
        with guard:
            path = env.env.step_path(*given, length, **options)
    return {name: host(x) for name, x in path._asdict().items() if x is not None}, path


def expected(env, backend, paths, before, **options):
    """What step_path returns and the columns it leaves, from single steps of every environment: row i is as after its
    min(length[i], T) steps, fewer where a step ends its path."""
    index, schema, binding, length = paths
    columns, results = [before], []
    for k in range(T):
        results.append(single(env, backend, index[:, k], schema[:, k], binding[:, k], **options))
        columns.append(env.columns(order=False))
    n = len(length)
    made, going = np.zeros(n, np.int64), np.ones(n, np.bool_)
    for k in range(T):
        moving = going & (length > k)
        made[moving] += 1
        going &= ~(moving & np.logical_or.reduce([results[k][name] for name in ENDINGS]))
    rows = np.arange(n)
    state = {name: np.stack([c[name] for c in columns])[made, rows] for name in before}

    def last(name, none):
        return np.stack([none] + [r[name] for r in results])[made, rows]

    want = {name: last(name, np.zeros(n, np.bool_)) for name in ("terminated", "truncated", "goal", "invalid")}
    want.update(steps=made.astype(np.int32), outcome=last("outcome", np.zeros(n, np.uint8)),
                final_task_ids=last("final_task_ids", before["task_ids"]),
                final_steps=last("final_steps", before["steps"]),
                final_return=last("final_return", before["episode_return"]),
                final_states=last("final_states", before["states"]))
    sums = {"reward": (GAMMA, np.zeros(n, np.float32))}
    if "cost" in results[0]:
        sums["cost"] = (1.0, np.zeros(n, np.float32))
        want["final_cost"] = last("final_cost", before["episode_cost"])
    for name, (gamma, total) in sums.items():
        for k in range(T):
            took = made > k
            total[took] += results[k][name][took] * np.float32(gamma**k)
        want[name] = total
    return want, state, made


def guarded(env, backend):
    """Whether the environments of a backend step without waiting for a device."""
    if "cuda" not in backend:
        return False
    return env.env.fast if kind(backend) == "jax" else env.env.capturable


def compare(env, backend, rng, rounds, *, next_ids=False):
    """Rounds of lookahead and step_path against single steps; returns the endings that fell inside a path."""
    seen = set()
    for r in range(rounds):
        before = env.columns(order=False)
        saved = env.snapshot()
        paths = lookahead(env, before, rng)
        options = {}
        if next_ids and r % 2:
            options["next_task_ids"] = ((before["task_ids"] + 1) % env.env.num_instances).astype(np.int32)
        want, state, made = expected(env, backend, paths, before, **options)
        env.restore(saved)
        got, _ = path_step(env, backend, *paths, gamma=GAMMA, final=True, waits=not guarded(env, backend),
                           compiled=r % 2 == 0, **options)
        equal(got, want, f"round {r}")
        equal(env.columns(order=False), state, f"round {r}")
        cut = made < np.clip(paths[3], 0, T)
        seen.update(name for name in ("goal", *ENDINGS) if (cut & got[name]).any())
        if (cut & got["terminated"] & ~got["goal"]).any():
            seen.add("dead_end")
    return seen


def opened(backend, case, monkeypatch, n=N, **more):
    monkeypatch.setitem(CASES, "ends", ENDS)
    if backend.startswith("label") and case in ("axioms", "history", "previous", "numeric"):
        more.pop("actions", None)
    return open_env(backend, case, n, **more)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", [*CASES, "ends"])
def test_a_path_is_its_steps(case, backend, monkeypatch):
    env = opened(backend, case, monkeypatch)
    run(env, 0, 4)
    seen = compare(env, backend, np.random.default_rng(len(case)), 4,
                   next_ids=case in ("walks", "suite", "everything", "gauges"))
    if case == "everything":
        assert {"goal", "truncated", "invalid"} <= seen, seen
    if case == "ends":
        assert {"terminated", "truncated"} <= seen, seen
    if case == "gauges":  # numeric goals and dead ends
        assert {"goal", "dead_end", "truncated", "invalid"} <= seen, seen


@pytest.mark.parametrize("backend", ["pool-1", "pool-3"])
@pytest.mark.parametrize("case", ["everything", "suite", "history", "numeric", "gauges"])
def test_paths_of_some_environments_of_a_pool(case, backend):
    env = open_env(backend, case)
    run(env, 0, 4)
    rng = np.random.default_rng(1)
    ids = rng.permutation(N)[:7].astype(np.int32)
    for _ in range(3):
        before, saved = env.columns(), env.snapshot()
        paths = lookahead(env, before, rng)
        want, state, _ = expected(env, backend, paths, before)
        env.restore(saved)
        path = env.env.step_path(None, None, paths[0][ids], paths[3][ids], env_ids=ids, gamma=GAMMA, final=True,
                                 inputs=env.inputs)
        got = {name: np.array(x) for name, x in path._asdict().items() if x is not None and name != "batch"}
        got["final_states"] = wide(got["final_states"], path.batch.words, env)
        equal(got, {name: x[ids] for name, x in want.items()})
        inside = np.isin(np.arange(N), ids)
        equal(env.columns(), {name: np.where(inside.reshape(-1, *[1] * (x.ndim - 1)), state[name], x)
                              for name, x in before.items()})
        batch = path.batch
        assert not batch.stepped and np.array_equal(batch.env_ids, ids)
        np.testing.assert_array_equal(wide(np.asarray(batch.states), batch.words, env), state["states"][ids])
        for name in ("task_ids", "steps", "episode_return", "at_goal", "count"):
            if name in state:
                np.testing.assert_array_equal(getattr(batch, name), state[name][ids], err_msg=name)


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_a_pool_returns_its_framework(framework):
    pytest.importorskip(framework)
    pool = rl.CpuEnvPool(walks(), 6, framework=framework, max_steps=9)
    path = pool.step_path(None, None, np.zeros((6, 3), np.int64), np.full(6, 2), final=True)
    assert type(path.reward) is type(path.batch.states) and type(path.steps) is type(path.batch.steps)
    np.testing.assert_array_equal(np.asarray(path.steps), np.full(6, 2))


@pytest.mark.parametrize("backend", BACKENDS)
def test_empty_and_short_paths(backend):
    env = open_env(backend, "everything")
    run(env, 0, 4)
    before = env.columns(order=False)
    width = env.env.label_width
    empty = (np.zeros((N, 0), np.int64), np.zeros((N, 0), np.int32), np.zeros((N, 0, width), np.int32))
    for paths in ((*empty, np.full(N, 3)), (*(np.zeros((N, 2, *x.shape[2:]), x.dtype) for x in empty), np.zeros(N, int))):
        got, path = path_step(env, backend, *paths, gamma=GAMMA)
        assert path.final_states is None
        assert not got["steps"].any() and not got["reward"].any() and not got["outcome"].any()
        np.testing.assert_array_equal(got["final_return"], before["episode_return"])
        equal(env.columns(order=False), before)


@pytest.mark.parametrize("backend", ["pool-1", "torch-cpu", "label-cpu", "jax-cpu", "torch-cuda-auto",
                                     "jax-cuda-auto"])
def test_episode_stats_take_a_path(backend):
    """An episode ends at most once along a path, and a PathStep has its record."""
    env, twin = (open_env(backend, "everything") for _ in range(2))
    rng = np.random.default_rng(7)
    ours, theirs = rl.EpisodeStats(3), rl.EpisodeStats(3)
    for _ in range(3):
        before = env.columns(order=False)
        paths = lookahead(env, before, rng)
        got, _ = path_step(env, backend, *paths)
        ours.update(got)
        going = np.ones(N, np.bool_)
        for k in range(T):
            result = single(twin, backend, paths[0][:, k], paths[1][:, k], paths[2][:, k])
            took = going & (paths[3] > k)
            theirs.update({name: np.where(took, result[name], 0) if name == "outcome" else result[name]
                           for name in ("outcome", "final_task_ids", "final_steps", "final_return", "final_cost")})
            going &= ~(took & np.logical_or.reduce([result[name] for name in ENDINGS]))
        twin.restore(env.snapshot())
    assert ours.totals().episodes.sum() > 0
    np.testing.assert_array_equal(ours.table, theirs.table)


@pytest.mark.parametrize("backend", ["pool-1", "torch-cpu", "label-cpu", "jax-cpu"])
def test_arguments_are_checked(backend):
    env = open_env(backend, "everything")
    run(env, 0, 3)
    before = env.columns()
    width = env.env.label_width
    index, length = np.zeros((N, 3), np.int64), np.full(N, 3)
    schema, binding = np.zeros((N, 3), np.int32), np.zeros((N, 3, width), np.int32)

    def call(index=index, schema=schema, binding=binding, length=length, **options):
        return path_step(env, backend, index, schema, binding, length, **options)

    label = kind(backend) == "label"
    bad = dict(schema=schema[:, 0]) if label else dict(index=index[:, 0])
    with pytest.raises(ValueError, match=f"'{'schema' if label else 'index'}' must have shape"):
        call(**bad)
    with pytest.raises(ValueError, match="'length' must have shape"):
        call(length=length[:3])
    if label:
        with pytest.raises(ValueError, match="'binding' must have shape"):
            call(binding=binding[:, :2])
        with pytest.raises(TypeError, match="'schema' must have integers"):
            call(schema=schema.astype(np.float32))
    else:
        with pytest.raises(TypeError, match="'index' must have integers"):
            call(index=index.astype(np.float32))
    with pytest.raises(TypeError, match="'length' must have integers"):
        call(length=length > 0)
    not_numbers = ["1"]
    if kind(backend) == "jax":
        import jax

        not_numbers.append(jax.numpy.float32(GAMMA))
    elif backend != "pool-1":
        not_numbers.append(env.torch.tensor(GAMMA))  # (a device's would be read with a wait)
    for gamma in not_numbers:
        with pytest.raises(TypeError, match="gamma must be a number"):
            call(gamma=gamma)
    for gamma in (np.float32(GAMMA), np.array(GAMMA), 1):
        call(length=np.zeros(N, np.int64), gamma=gamma)
    with pytest.raises(ValueError, match="task id 3 of row"):
        call(next_task_ids=np.full(N, 3, np.int32))
    if kind(backend) == "pool":
        with pytest.raises(ValueError, match="given twice"):
            env.env.step_path(None, None, index[:2], length[:2], env_ids=np.array([1, 1]))
        with pytest.raises(ValueError, match="outside the pool"):
            env.env.step_path(None, None, index[:2], length[:2], env_ids=np.array([1, N]))
        few = rl.HostInputs({}, num_envs=3, words=env.table.words, label_width=width, autoreset=True)
        with pytest.raises(ValueError, match="'inputs' keeps 3 environments"):
            env.env.step_path(None, None, index, length, inputs=few)
        ticket = env.env.send(np.array([4]), np.array([-1]))
        with pytest.raises(ValueError, match="step in flight"):
            env.env.step_path(None, None, index, length)
        env.env.recv_ticket(ticket)
        return
    equal(env.columns(), before)


# ------------------------------------------------------------------------------------------------ whole loops

WIDTH = 8  # successors per state of the walks, at most


@functools.cache
def encoder():
    return encoding.FlatRelationEncoder(walks(), include_actions=False)


def capacities():
    return {"entities": 16 * N, "args": 64 * N, "graphs": N}


def torch_loop(torch, rt, env, handle, enc, noise):
    """A lookahead of T successors, the encoding of the states it reaches, a choice of each path's length from the
    encoding, and the steps along the paths."""
    states, rows = env.states.clone(), torch.arange(N, device=env.device)
    index, schema, binding = [], [], []
    for d in range(T):
        out = rt.expand(handle, states, env.task_ids, WIDTH, capacity=N * WIDTH)
        succ, _, s, b, _, offsets = out[:6]
        count = offsets[1:] - offsets[:-1]
        slot = ((noise + 5 * d) % count.clamp(min=1)).long()
        has = count > 0
        index.append(torch.where(has, slot, -1))
        schema.append(torch.where(has, s[rows, slot], -1))
        binding.append(torch.where(has[:, None], b[rows, slot], -1))
        states = torch.where(has[:, None], succ[rows, slot], states)
    if enc is None:
        length = (states % (T + 1)).sum(1) % (T + 1)
    else:
        length = enc.encode(states, env.task_ids, capacities=capacities()).relation_counts.sum(1) % (T + 1)
    path = env.step_path(torch.stack(schema, 1), torch.stack(binding, 1), torch.stack(index, 1), length, gamma=GAMMA,
                         final=True)
    noise.add_(path.steps).add_(1)
    return path, length


def loop_environments(torch, rt, device, actions):
    """Two batches of the same environments, each with its noise for the lookahead's choices."""
    envs = [rt.BatchedEnv(walks(), N, device=device, seed=5, actions=actions, **CASES["everything"][1])
            for _ in range(2)]
    return envs, [torch.arange(N, device=device, dtype=torch.int32) for _ in range(2)]


def check_loop(torch, rt, handle, enc, envs, noises, replay, rounds=6):
    """``replay`` (the loop of envs[0]) against the eager loop of envs[1]."""
    cut = 0
    for r in range(rounds):
        path, length = replay()
        if envs[0].device.type == "cuda":
            torch.cuda.synchronize(envs[0].device)
        want, _ = torch_loop(torch, rt, envs[1], handle, enc, noises[1])
        for name, x in want._asdict().items():
            if x is not None:
                assert torch.equal(getattr(path, name), x), (r, name)
        states = [{k: host(t) for k, t in e.snapshot().tensors.items() if k not in ("counts", "views")} for e in envs]
        equal(*states)
        cut += int((path.steps < length).sum())
    assert cut > 0
    for e in envs:
        e.check_errors()


@pytest.mark.parametrize("actions", ["index", "label"])
def test_a_whole_loop_is_one_cuda_graph(actions):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    dev = torch.device(visible("cuda"))
    handle, enc = rt.register(walks()), encoder()
    try:
        envs, noises = loop_environments(torch, rt, dev, actions)
        env, noise = envs[0], noises[0]
        stream = torch.cuda.Stream(dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            saved = env.snapshot()
            torch_loop(torch, rt, env, handle, enc, noise.clone())  # warm-up: the expansions' workspaces
            env.restore(saved)
            torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream):
            out = torch_loop(torch, rt, env, handle, enc, noise)

        def replay():
            with no_host_waits():
                graph.replay()
            return out

        check_loop(torch, rt, handle, enc, envs, noises, replay)
    finally:
        rt.unregister(handle)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("actions", ["index", "label"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_whole_loop_under_torch_compile(device, actions):
    """Compiled without a graph break; the lengths are chosen from the states (encode is no call that torch.compile
    traces; the CUDA graph above holds it)."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    dev = torch.device(visible(device))
    handle = rt.register(walks())
    try:
        envs, noises = loop_environments(torch, rt, dev, actions)
        torch._dynamo.reset()

        def loop(env, noise):
            return torch_loop(torch, rt, env, handle, None, noise)

        compiled = torch.compile(loop, fullgraph=True, backend="aot_eager")
        check_loop(torch, rt, handle, None, envs, noises, lambda: compiled(envs[0], noises[0]), rounds=3)
    finally:
        rt.unregister(handle)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_whole_loop_in_one_lax_scan(device):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without XLA FFI headers")
    import mymyr.rl.jax as rj

    if visible(device) == "cuda" and jax.default_backend() == "cpu":
        pytest.skip("no visible CUDA device for JAX (set JAX_PLATFORMS)")
    options = CASES["everything"][1]
    env = rj.Env(walks(), device=device, observation=encoder(), obs_capacities=capacities(), **options)
    start, _ = env.reset(5, np.arange(N, dtype=np.int32) % 3)
    rows = jnp.arange(N)

    def loop(carry, _):
        state, noise = carry
        states = state.states
        index = []
        for d in range(T):
            exp = env.expand(states, WIDTH, state.task_ids, capacity=N * WIDTH)
            slot = (noise + 5 * d) % jnp.maximum(exp.count, 1)
            has = exp.count > 0
            index.append(jnp.where(has, slot, -1))
            states = jnp.where(has[:, None], exp.succ[rows, slot], states)
        batch = env.encode(states, state.task_ids, state.goal_pos, state.goal_neg)
        length = batch.relation_counts.sum(1) % (T + 1)
        state, path = env.step_path(state, None, None, jnp.stack(index, 1), length, gamma=GAMMA, final=True)
        return (state, noise + path.steps + 1), (path, length)

    carry = (start, jnp.arange(N, dtype=jnp.int32))
    scan = jax.jit(lambda carry: jax.lax.scan(loop, carry, None, length=6))
    jax.block_until_ready(scan(carry))  # compiles
    with no_host_waits(device == "cuda"):
        (state, noise), (paths, lengths) = scan(carry)
    state, noise, paths, lengths = jax.block_until_ready((state, noise, paths, lengths))
    for r in range(6):
        carry, (path, length) = loop(carry, None)  # eagerly
        for name, x in path._asdict().items():
            if x is not None:
                assert np.array_equal(host(getattr(paths, name)[r]), host(x)), (r, name)
        assert np.array_equal(host(lengths[r]), host(length))
    for name in ("states", "task_ids", "steps", "draws", "reset_counts", "episode_return", "visited"):
        assert np.array_equal(host(getattr(state, name)), host(getattr(carry[0], name))), name
    assert (host(paths.steps) < host(lengths)).any()
    env.check_errors()
