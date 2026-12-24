"""Environments whose observation encoder has a definition with node sets: the nodes of facts, of goal literals and of
the applicable actions, relations over several of them and over the previous states, and open goals and actions as
targets. Every observation of torch's BatchedEnv (eager, compiled and captured), of JAX's Env (jitted and scanned), over
suites, of a CpuEnvPool and of the Gymnasium environments equals the host's encoding of its rows with the expansion of
their states and the previous states of the environment loop, and the helpers of targets and visited actions read the
nodes of the definition.

    env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_definitions.py
"""

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, no_host_waits
from test_encoding_definitions import several_nodes
from test_rl_inputs_compiled import (
    assert_exact, assert_padded, exact, jax_devices, jax_or_skip, on_host, reassign, step_at, torch_device,
    torch_or_skip,
)
from test_rl_previous import states64, table  # noqa: F401
from test_rl_visited import target_reference

pytestmark = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")

DEVICES = ["cpu", "cuda"]
CAPS = {"entities": 1024, "args": 4096, "targets": 512, "successors": 512, "collections": {
    "fact": 512, "goal": 128, "move": 512}}


@pytest.fixture(scope="module")
def gripper():
    data = ROOT / "tests/data/benchmarks/small/gripper"
    return rl.TaskTable.from_pddl(str(data / "domain.pddl"), [str(data / "test_problem4.pddl")])


@pytest.fixture(scope="module")
def suite(table, gripper):  # noqa: F811
    return rl.TaskSuite([table, gripper])


def encoder_of(source, **physical):
    """The nodes of facts, goals and actions, a relation over the facts that the last step made true, and the open goals
    and the actions as targets."""
    spec = several_nodes()
    arity = 1 if "marked" in source.tasks[0].predicates else 2
    new = spec.state.facts("at", arity=arity) - spec.previous.facts("at", arity=arity)
    spec.relation("entered", new, spec.nodes["fact"][new] + new.objects)
    spec.targets("move", spec.nodes["move"])
    return encoding.FlatRelationEncoder(source, spec=spec, **physical)


def expansion(source, states, ids, drop=False):
    return rl.expand(source, states, ids, hashes=True, noops=True, drop_noops=drop)


def host_batch(encoder, source, states, ids, previous, graphs=None, drop=False, caps=CAPS):
    """The host's batch of the rows with the expansion of their states."""
    states, ids = states64(states), np.asarray(on_host(ids), np.int32)
    return encoder.encode(states, ids, previous=states64(previous), actions=expansion(source, states, ids, drop),
                          capacities=None if graphs is None else {"graphs": graphs, **{
                              unit: size for unit, size in caps.items() if unit != "successors"}})


def same(got, want, where):
    (assert_exact if want.sizes is None or got.sizes == want.sizes else assert_padded)(got, want, where)


def move_role(encoder):
    return encoder.schema.entity_role_names.index("move")


def entered(encoder, batch):
    """The tuples of the relation over the previous states."""
    counts = np.asarray(batch.relation_counts).reshape(-1, len(encoder.relation_names))
    return int(counts[:, encoder.relation_names.index("entered")].sum())


# ------------------------------------------------------------------------------------------------ the host


def test_a_pool_with_host_inputs(table):  # noqa: F811
    """The rows of a CpuEnvPool with their previous states, the goals of every slot written into the pool."""
    n, encoder = 6, encoder_of(table)
    pool = rl.CpuEnvPool(table, n, seed=3, max_steps=7, sampler=None)
    inputs = rl.HostInputs(None, encoders=[encoder], num_envs=n, words=table.words, numeric_words=table.numeric_words,
                           label_width=pool.label_width, autoreset=True)
    batch, seen = pool.reset(task_ids=np.arange(n, dtype=np.int32) % len(table)), 0
    inputs.reset(batch)
    previous, rng = states64(batch.states), np.random.default_rng(1)
    for t in range(20):
        states, ids = states64(batch.states), np.asarray(batch.task_ids)
        got = encoder.encode(states, ids, actions=True, **rl.encode_inputs(encoder, inputs.arrays()))
        assert_exact(got, host_batch(encoder, table, states, ids, previous), t)
        # an action target steps its environment: the successor it reaches is the action's
        own = np.flatnonzero(np.asarray(got.entity_role)[np.asarray(got.target_entity)] == move_role(encoder))
        assert len(own) == int(expansion(table, states, ids).total)
        slots = np.array([rng.integers(0, max(1, b - a)) for a, b in zip(got.target_offsets, got.target_offsets[1:])])
        actions = encoding.action_of_target(got, slots)
        named = np.asarray(got.entity_role)[np.asarray(got.target_entity)[
            np.minimum(got.target_offsets[:-1] + slots, len(got.target_entity) - 1)]] == move_role(encoder)
        np.testing.assert_array_equal(actions >= 0, named & (np.diff(got.target_offsets) > 0))
        batch = pool.step(actions=actions)
        inputs.step(batch)
        done = np.asarray(batch.terminated) | np.asarray(batch.truncated)
        previous = np.where(done[:, None], states64(batch.states), states)
        seen += entered(encoder, got)
    assert seen


def assert_graph(obs, batch):
    for key, value in batch.as_dict().items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(obs[key], value, err_msg=key)


def words_of(source, states, ids):
    out = np.zeros((len(states), source.words), np.uint64)
    for row, state, i in zip(out, states, ids, strict=True):
        own = np.asarray(source.tasks[i].encode([state]))[0]
        row[: len(own)] = own
    return out


def test_a_gymnasium_environment(table):  # noqa: F811
    pytest.importorskip("gymnasium")
    from mymyr.rl import gym as mg

    encoder = encoder_of(table, emit_counts=False, entity_arrays="auto")
    env = mg.Env(table, observation="graph", graph_options={"spec": encoder.spec}, max_steps=8)
    rng = np.random.default_rng(2)
    words = lambda: words_of(table, [env.state], [env.task_id])  # noqa: E731
    obs, info = env.reset(seed=2)
    previous = words()
    for _ in range(40):
        assert env.observation_space.contains(obs)
        assert_graph(obs, host_batch(encoder, table, words(), [env.task_id], previous))
        assert len(obs["move_entity"]) == info["num_actions"]
        previous = words()
        obs, _, terminated, truncated, info = env.step(int(rng.integers(0, info["num_actions"] + 1)))
        if terminated or truncated:
            obs, info = env.reset()
            previous = words()


def test_gymnasium_vector_environments(table):  # noqa: F811
    pytest.importorskip("gymnasium")
    from mymyr.rl import gym as mg

    n, encoder = 5, encoder_of(table, emit_counts=False, entity_arrays="auto")
    env = mg.VectorEnv(table, n, observation="graph", graph_options={"spec": encoder.spec}, max_steps=6,
                       autoreset_mode="same_step")
    rng = np.random.default_rng(4)
    words = lambda: words_of(table, env.states(), env.task_ids)  # noqa: E731
    obs, info = env.reset(seed=4)
    previous = words()
    for _ in range(25):
        assert env.observation_space.contains(obs)
        assert_graph(obs, host_batch(encoder, table, words(), env.task_ids, previous))
        before = words()
        obs, _, terminated, truncated, info = env.step(rng.integers(0, info["num_actions"] + 1))
        previous = np.where((terminated | truncated)[:, None], words(), before)


# ------------------------------------------------------------------------------------------------ torch


@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("dev", DEVICES)
def test_torch_observations(table, dev, capacities, drop):  # noqa: F811
    torch, rt = torch_or_skip(dev)
    n, encoder = 7, encoder_of(table)
    env = rt.BatchedEnv(table, n, device=torch_device(torch, dev), seed=3, max_steps=9, dead_end="none",
                        observation=encoder, obs_actions=True, obs_drop_noops=drop, track_visited=True,
                        obs_capacities=CAPS if capacities else None)
    assert env.observation().inputs["previous"].shape == (n, env.row_words)
    graphs, hits, seen = n if capacities else None, 0, 0
    history = [{s} for s in rl.decode(table, states64(env.states), on_host(env.task_ids))]
    previous = states64(env.states)
    for t in range(14):
        before, ids = states64(env.states), on_host(env.task_ids).copy()
        with no_host_waits(capacities and dev == "cuda" and t > 1):
            r = env.step(final=True)
        done = on_host(r.terminated | r.truncated)
        previous = np.where(done[:, None], states64(r.states), before)
        want = host_batch(encoder, table, r.states, r.task_ids, previous, graphs, drop)
        same(r.obs, want, t)
        seen += entered(encoder, want)
        # the successors that an environment has visited
        reached = rl.decode(table, states64(r.final_states), ids)
        now = rl.decode(table, states64(r.states), on_host(r.task_ids))
        for i in range(n):
            history[i] = {now[i]} if done[i] else history[i] | {reached[i]}
        visited = target_reference(table, r.obs, r.states, r.task_ids, history, action_role=move_role(encoder))
        assert torch.equal(r.action_visited.cpu(), visited)
        hits += int(visited.sum())
        # every target of a move names its successor, those of open goals a literal
        targets = on_host(encoding.action_rows(r.obs, r.actions))
        role = on_host(r.obs.entity_role)[on_host(r.obs.target_entity)]
        live = r.obs.sizes["targets"] if capacities else len(role)
        np.testing.assert_array_equal(targets[:live] >= 0, role[:live] == move_role(encoder))
        slot = torch.zeros(n, dtype=torch.int64, device=env.device)
        np.testing.assert_array_equal(on_host(encoding.goal_of_target(r.obs, slot)),
                                      encoding.goal_of_target(want, np.zeros(n, int)))
    assert hits and seen
    env.close()


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("dev", DEVICES)
def test_compiled_torch_steps(table, dev):  # noqa: F811
    torch, rt = torch_or_skip(dev)
    n, encoder = 5, encoder_of(table)
    env = rt.BatchedEnv(table, n, device=torch_device(torch, dev), seed=5, max_steps=7, observation=encoder,
                        obs_actions=True, obs_capacities=CAPS, track_visited=True)
    torch._dynamo.reset()
    try:
        step = torch.compile(lambda: env.step(final=True), fullgraph=True, backend="aot_eager")
        for t in range(8):
            before = states64(env.states)
            r = step()
            previous = np.where(on_host(r.terminated | r.truncated)[:, None], states64(r.states), before)
            same(r.obs, host_batch(encoder, table, r.states, r.task_ids, previous, n), t)
            assert r.action_visited.shape == r.obs.target_entity.shape
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("form", ["table", "suite"])
def test_captured_torch_rollouts(table, suite, form):  # noqa: F811
    """Replays give the observations of eager steps from the same state, which are the host's, without a wait."""
    torch, rt = torch_or_skip("cuda")
    n, K = 8, 3
    over, observation, caps = table, encoder_of(table), CAPS
    if form == "suite":
        over, observation, caps = suite, [encoder_of(t) for t in suite.tables], [CAPS, CAPS]
    ids = np.random.default_rng(9).integers(0, len(over), n).astype(np.int32)
    eager, captured = (rt.BatchedEnv(over, n, device=torch.device("cuda", 0), seed=9, sampler=None, max_steps=6,
                                     task_ids=ids, observation=observation, obs_capacities=caps, obs_actions=True,
                                     track_visited=True) for _ in range(2))
    policy = lambda env, obs: torch.remainder(env.draws, 5) - 1  # noqa: E731 (invalid -1 included)
    rollout = captured.capture(K, policy, final=True)
    parts = lambda batch: batch.batches if form == "suite" else (batch,)  # noqa: E731
    rngs, initial = [np.random.default_rng(6), np.random.default_rng(6)], [None, None]
    for replay in range(3):
        if replay:
            for k, env in enumerate((eager, captured)):
                initial[k] = reassign(torch, rt, env, rngs[k], initial[k])
        wanted = [eager.step(policy(eager, None), final=True) for _ in range(K)]
        with no_host_waits():
            out = rollout.replay()
        torch.cuda.synchronize()
        for k, r in enumerate(wanted):
            if form == "table":
                same(r.obs, host_batch(observation, table, r.states, r.task_ids, r.inputs["previous"], n), k)
            for got, want in ((out.obs[k], r.obs), (out.final_obs[k], r.final_obs)):
                for a, b in zip(parts(got), parts(want), strict=True):
                    a, b = exact(a), exact(b)
                    assert all(a[key].tobytes() == b[key].tobytes() for key in b), (replay, k)
            visited = (out.action_visited[k], r.action_visited)
            for a, b in zip(*(visited if form == "suite" else [(x,) for x in visited]), strict=True):
                assert torch.equal(a, b)


@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("dev", DEVICES)
def test_torch_suites(suite, dev, capacities):
    torch, rt = torch_or_skip(dev)
    n, encoders = 7, [encoder_of(t) for t in suite.tables]
    env = rt.BatchedEnv(suite, n, device=torch_device(torch, dev), seed=2, max_steps=6, observation=encoders,
                        obs_actions=True, obs_capacities=[CAPS, CAPS] if capacities else None,
                        task_ids=np.arange(n, dtype=np.int32) % len(suite))
    for t in range(6):
        r = env.step()
        check_suite(suite, encoders, r.obs, r.states, r.task_ids, r.inputs["previous"], t)
        # the chosen target of every environment, over the domains
        actions = on_host(encoding.action_of_target(r.obs, torch.zeros(n, dtype=torch.int64, device=env.device)))
        assert actions.shape == (n,) and (actions >= -1).all()
    env.close()


def check_suite(suite, encoders, obs, states, ids, previous, where):  # noqa: F811
    states, previous, ids = states64(states), states64(previous), on_host(ids)
    domain, local = np.asarray(suite.domain_of)[ids], np.asarray(suite.local_ids, np.int32)[ids]
    for d, (source, encoder) in enumerate(zip(suite.tables, encoders, strict=True)):
        mine = np.flatnonzero(domain == d)
        own = lambda rows: np.ascontiguousarray(rows[mine][:, : source.words])  # noqa: E731, B023
        want = host_batch(encoder, source, own(states), np.ascontiguousarray(local[mine]), own(previous))
        assert_exact(obs.batches[d], want, (where, d))


# ------------------------------------------------------------------------------------------------ JAX


@pytest.mark.parametrize("dev", jax_devices())
def test_jax_observations(table, dev):  # noqa: F811
    """Jitted steps, a scan and the exact observation outside of jit."""
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n, encoder = 6, encoder_of(table)
    env = rj.Env(table, device=dev, max_steps=7, observation=encoder, obs_actions=True, obs_capacities=CAPS,
                 track_visited=True)
    state, obs = env.reset(jax.random.key(1), jnp.arange(n, dtype=jnp.int32) % len(table))
    previous, step, hits = states64(obs.states), jax.jit(env.step), 0

    def check(o, previous, where):
        assert_padded(o.encoding, host_batch(encoder, table, o.states, o.task_ids, previous, n), where)

    check(obs, previous, "reset")
    for t in range(10):
        before = states64(obs.states)
        with no_host_waits(dev == "cuda" and t > 1):  # the first two steps set the compiled function up
            state, obs, _, terminated, truncated, info = step(jax.random.key(t), state)
        previous = np.where(np.asarray(terminated | truncated)[:, None], states64(obs.states), before)
        check(obs, previous, t)
        want = expansion(table, states64(obs.states), np.ascontiguousarray(np.asarray(obs.task_ids)))
        row = np.asarray(encoding.action_rows(obs.encoding, obs.actions))
        role = np.asarray(obs.encoding.entity_role)[np.asarray(obs.encoding.target_entity)]
        live = obs.encoding.sizes["targets"]
        np.testing.assert_array_equal(row[:live] >= 0, role[:live] == move_role(encoder))
        known = states64(state.visited)
        for slot in range(live):
            r = row[slot]
            assert obs.action_visited[slot] == (r >= 0 and want.succ_hash[r] in known[int(want.parent[r])])
        hits += int(obs.action_visited.sum())
        keys = encoding.goal_of_target(obs.encoding, jnp.zeros(n, jnp.int32))
        host = host_batch(encoder, table, obs.states, obs.task_ids, previous)
        np.testing.assert_array_equal(keys, encoding.goal_of_target(host, np.zeros(n, int)))
    assert hits

    def body(s, key):
        s2, o, *_ = env.step(key, s)
        return s2, o

    _, seen = jax.jit(lambda s: jax.lax.scan(body, s, jax.random.split(jax.random.key(3), 4)))(state)
    for k in range(4):
        o = step_at(seen, k)
        check(o, states64(o.inputs["previous"]), k)
    bare = rj.Env(table, device=dev, max_steps=7, observation=encoder, obs_actions=True)
    _, obs = bare.reset(jax.random.key(1), n)
    assert_exact(obs.encoding, host_batch(encoder, table, obs.states, obs.task_ids, obs.states), "exact")


@pytest.mark.parametrize("dev", jax_devices())
def test_jax_suites(suite, dev):
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n, encoders = 6, [encoder_of(t) for t in suite.tables]
    env = rj.Env(suite, device=dev, max_steps=5, observation=encoders, obs_actions=True, obs_capacities=[CAPS, CAPS],
                 track_visited=True)
    state, obs = env.reset(jax.random.key(1), jnp.arange(n, dtype=jnp.int32) % len(suite))
    step = jax.jit(env.step)
    for t in range(5):
        check_suite(suite, encoders, obs.encoding, obs.states, obs.task_ids, obs.inputs["previous"], t)
        assert [v.shape for v in obs.action_visited] == [b.target_entity.shape for b in obs.encoding.batches]
        state, obs, *_ = step(jax.random.key(t), state)
