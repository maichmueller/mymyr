"""mymyr.rl.torch and mymyr.rl.jax: observations of relation definitions encoded with the providers' arrays by the
compiled calls of their encoders (mymyr::encode_flat_v2, mymyr_encode_flat_v2): on a device, under torch.compile,
captured into CUDA graphs, jitted, scanned and vmapped, over a table and over a suite with a definition per domain,
across partial resets and rows reassigned to other instances. Every observation and final observation equals the CPU
executor's encoding of the same rows with the providers' arrays, byte for byte; the worked example of the encoding
spec equals its encoding with explicit arrays of the environment loop's model.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_inputs_compiled.py
"""

import importlib.util
import os
import warnings

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from mymyr.rl._inputs import encoder_inputs
from test_encoding_relations import BLOCKS
from test_encoding_spec import worked_example
from test_rl_inputs import Oracle, definition, suite, table  # noqa: F401

CAPS = {"entities": 256, "args": 2048, "collections": {"step": 64}}


def gpu_visible():
    return os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")


def on_host(tree):
    """``tree`` (tensors, JAX arrays, records, dicts, tuples) with NumPy arrays for its arrays."""
    if tree is None:
        return None
    if hasattr(tree, "detach"):
        return tree.detach().cpu().numpy()
    if isinstance(tree, dict):
        return {k: on_host(v) for k, v in tree.items()}
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*(on_host(v) for v in tree))
    if isinstance(tree, (tuple, list)):
        return type(tree)(on_host(v) for v in tree)
    return np.asarray(tree)


def words64(states, words):
    """State rows as uint64 [N, words] (from torch's int64 bit patterns or JAX's uint32 halves)."""
    a = on_host(states)
    if a.dtype == np.uint32:
        return np.ascontiguousarray(a[:, : 2 * words]).view(np.uint64)
    return np.ascontiguousarray(a[:, :words]).view(np.uint64)


def executor(encoder, states, task_ids, inputs, words, graphs=None):
    """The CPU executor's batch of the rows with the arrays ``inputs`` ({input name: arrays}, providers' or explicit),
    at the capacities with ``graphs`` rows (None: exact)."""
    caps = None if graphs is None else {"graphs": graphs, **CAPS}
    return encoder.encode(words64(states, words), np.asarray(on_host(task_ids), np.int32),
                          inputs=encoder_inputs(encoder, on_host(inputs)), capacities=caps)


def assert_padded(batch, want, where):
    """``batch`` (at the capacities) holds the bytes of the CPU executor's ``want`` in every array."""
    got = batch.as_dict("numpy")
    for key, value in want.as_dict("numpy").items():
        if np.ndim(value):
            assert np.ascontiguousarray(got[key]).tobytes() == np.ascontiguousarray(value).tobytes(), (where, key)


def exact(batch):
    """A batch's arrays on the host cut to its graphs and its sizes."""
    d = batch.as_dict("numpy")
    g, r, sizes = int(d["num_graphs"]), int(d["num_relations"]), batch.sizes
    extents = {"task_ids": g, "num_objects": g, "goal_complete": g, "relation_counts": g, "entity_offsets": g + 1,
               "target_offsets": g + 1, "relation_offsets": g * r + 1, "relation_arg_offsets": g * r + 1}
    if sizes is not None:
        extents.update(entity_role=sizes["entities"], entity_ref=sizes["entities"], relation_args=sizes["args"],
                       target_entity=sizes["targets"], target_group=sizes["targets"])
        for name, size in sizes.get("collections", {}).items():
            extents.update({key: size for key in d if key.startswith(f"{name}_")})
            extents[f"{name}_offsets"] = g + 1
    return {k: np.asarray(v)[: extents[k]] if k in extents else np.asarray(v) for k, v in d.items() if np.ndim(v)}


def assert_exact(batch, want, where):
    got = exact(batch)
    for key, value in exact(want).items():
        if key != "sizes":
            assert np.ascontiguousarray(got[key]).tobytes() == np.ascontiguousarray(value).tobytes(), (where, key)


def gripper_definition():
    """The definition of test_rl_inputs over gripper's robot: the same inputs, another state relation."""
    spec = encoding.EncodingSpec()
    previous = spec.input.state_words("previous")
    at = spec.state.facts("at-robby", arity=1)
    moved = at - previous.facts("at-robby", arity=1)
    spec.relation("arrived", each=moved, slots=moved.objects)
    trace = spec.input.sequence("trace", keep_last=2)
    fields = {name: trace.field(name) for name in ("age", "clock", "stamp")}
    step = spec.entities("step", each=trace, ref=trace.source_index, fields=fields)
    pair = trace.pairs(0, 1)
    spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    spec.freeze()
    return spec


def suite_encoders(suite):
    """An encoder per domain of the suite, each of its own definition, and the providers of their inputs."""
    spec, providers = definition(capacity=3)
    return [encoding.FlatRelationEncoder(suite.tables[0], spec=spec),
            encoding.FlatRelationEncoder(suite.tables[1], spec=gripper_definition())], providers


def assert_suite(suite, encoders, obs, states, task_ids, inputs, words):
    """A SuiteObservation equals the CPU executor's exact batches of each domain's rows with their arrays."""
    ids = np.asarray(on_host(task_ids)).astype(np.int64)
    domain = np.asarray(suite.domain_of)[ids]
    local = np.asarray(suite.local_ids, np.int32)[ids]
    host = on_host(inputs)
    for d, encoder in enumerate(encoders):
        rows = np.flatnonzero(domain == d)
        assert obs.batches[d].num_graphs == len(rows)
        declared = {record["name"] for record in encoder.spec.to_dict()["inputs"]}
        part = {name: _rows(value, rows) for name, value in host.items() if name in declared}
        want = executor(encoder, words64(states, words)[rows], local[rows], part, suite.tables[d].words)
        assert_exact(obs.batches[d], want, d)


def _rows(value, rows):
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_rows(v, rows) for v in value))
    if isinstance(value, dict):
        return {k: _rows(v, rows) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_rows(v, rows) for v in value)
    return None if value is None else value[rows]


# ------------------------------------------------------------------------------------------------ torch


def torch_or_skip(dev):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    if dev == "cuda" and (not gpu_visible() or not torch.cuda.is_available()):
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    return torch, rt


def torch_device(torch, dev):
    return torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")


def reassign(torch, rt, env, rng, initial=None):
    """Partial resets into other instances, then a row written with another instance's initial state and refreshed."""
    n, d = env.num_envs, env.device
    mask = torch.as_tensor(rng.random(n) < 0.4, device=d)
    env.reset(mask, task_ids=torch.as_tensor(rng.integers(0, env.num_instances, n).astype(np.int32), device=d))
    if initial is None:
        probe = rt.BatchedEnv(env.table, env.num_instances, device=d, sampler=None,
                              task_ids=np.arange(env.num_instances, dtype=np.int32))
        initial = probe.states.clone()
    row, other = int(rng.integers(0, n)), int(rng.integers(0, env.num_instances))
    env.states[row] = initial[other]
    env.task_ids[row] = other
    env.refresh()
    return initial


@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=[pytest.mark.needs_gil,
                                                                       pytest.mark.torch_compile])],
                         ids=["eager", "compiled"])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_torch_observations_equal_the_cpu_executor(table, dev, compiled):
    torch, rt = torch_or_skip(dev)
    n = 8
    spec, providers = definition(capacity=3)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    env = rt.BatchedEnv(table, n, device=torch_device(torch, dev), seed=4, sampler=None, max_steps=6,
                        observation=encoder, obs_inputs=providers, obs_capacities=CAPS,
                        task_ids=np.arange(n, dtype=np.int32) % len(table))
    step = lambda a: env.step(a, final=True)  # noqa: E731
    if compiled:
        torch._dynamo.reset()
        step = torch.compile(step, fullgraph=True, backend="aot_eager")
    rng = np.random.default_rng(4)
    initial, items = None, 0
    try:
        for t in range(14):
            if t and t % 5 == 0:
                initial = reassign(torch, rt, env, rng, initial)
            ids = env.task_ids.clone()
            r = step(torch.as_tensor(rng.integers(-1, 6, n), device=env.device))
            assert_padded(r.obs, executor(encoder, r.states, r.task_ids, r.inputs, env.words, n), ("obs", t))
            assert_padded(r.final_obs, executor(encoder, r.final_states, ids, r.final_inputs, env.words, n),
                          ("final", t))
            items += int(r.obs.sizes["collections"]["step"])
        assert items
    finally:
        if compiled:
            torch._dynamo.reset()


def inductor_or_skip(torch, dev):
    """Skips where torch's inductor cannot build its code for ``dev``."""
    import shutil

    if dev == "cuda":
        pytest.importorskip("triton")
    elif importlib.util.find_spec("setuptools") is None or shutil.which(os.environ.get("CXX", "g++")) is None:
        pytest.skip("inductor's CPU code needs a C++ compiler and setuptools")


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("backend", ["aot_eager", "aot_eager_decomp_partition", "inductor"])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_compiled_reads_of_provider_buffers_keep_their_place_between_steps(table, dev, backend):
    """A compiled function that copies the providers' buffers before and after steps gets the values of the eager
    calls at each place, and leaves the same buffers: the step names what it writes."""
    torch, rt = torch_or_skip(dev)
    if backend == "inductor":
        inductor_or_skip(torch, dev)
    n = 8
    _, providers = definition(capacity=3)
    envs = [rt.BatchedEnv(table, n, device=torch_device(torch, dev), seed=4, max_steps=6, obs_inputs=providers)
            for _ in range(2)]
    one = torch.ones(1, dtype=torch.int64, device=torch_device(torch, dev))

    def reads(env):
        def run(x):
            out = []
            for _ in range(3):
                out += [t.clone() for t in env._inputs.tensors()] + [env.states.clone()]
                env.step(copy=False)
            # computed from the copies: a graph of outputs that are only copies has nothing to order
            return [t + x if t.dtype != torch.bool else t for t in out + env._inputs.tensors()]

        return run

    torch._dynamo.reset()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the compiler's own
            for env in envs:
                env.step()
            compiled = torch.compile(reads(envs[1]), fullgraph=True, backend=backend)
            for call in range(3):
                want, got = reads(envs[0])(one), compiled(one)
                assert len(want) == len(got)
                assert [i for i, (a, b) in enumerate(zip(want, got)) if not torch.equal(a, b)] == [], call
                changed = len(envs[0]._inputs.tensors()) + 1
                assert any(not torch.equal(a, b) for a, b in zip(want, want[changed:]))
                for a, b in zip(envs[0]._tensors() + envs[0]._inputs.tensors(),
                                envs[1]._tensors() + envs[1]._inputs.tensors(), strict=True):
                    assert torch.equal(a, b), call
    finally:
        torch._dynamo.reset()


def captured_twins(torch, rt, table, encoder, providers, n, seed, **options):
    """Two device environments at the same state: one stepped eagerly, one captured."""
    return [rt.BatchedEnv(table, n, device=torch.device("cuda", 0), seed=seed, sampler=None, observation=encoder,
                          obs_inputs=providers, obs_capacities=CAPS, **options) for _ in range(2)]


def test_a_captured_rollout_equals_the_eager_steps(table):
    """Replays of a captured rollout give the observations of eager steps from the same state byte for byte (each of
    them the CPU executor's), across partial resets and reassigned rows between the replays."""
    torch, rt = torch_or_skip("cuda")
    n, K = 12, 4
    spec, providers = definition(capacity=3)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    ids = np.random.default_rng(5).integers(0, len(table), n).astype(np.int32)
    eager, captured = captured_twins(torch, rt, table, encoder, providers, n, 5, max_steps=5, task_ids=ids)
    policy = lambda env, obs: torch.remainder(env.draws, 5) - 1  # noqa: E731 (invalid -1 included)
    rollout = captured.capture(K, policy, final=True)
    rngs = [np.random.default_rng(6), np.random.default_rng(6)]
    initial = [None, None]
    for replay in range(3):
        if replay:
            for k, env in enumerate((eager, captured)):
                initial[k] = reassign(torch, rt, env, rngs[k], initial[k])
        want = []
        for k in range(K):
            before = eager.task_ids.clone()
            r = eager.step(policy(eager, None), final=True)
            assert_padded(r.obs, executor(encoder, r.states, r.task_ids, r.inputs, eager.words, n), (replay, k))
            assert_padded(r.final_obs, executor(encoder, r.final_states, before, r.final_inputs, eager.words, n),
                          (replay, k))
            want.append((r.obs.as_dict("numpy"), r.final_obs.as_dict("numpy")))
        out = rollout.replay()
        torch.cuda.synchronize()
        for k, (obs, final) in enumerate(want):
            for batch, ref in ((out.obs[k], obs), (out.final_obs[k], final)):
                got = batch.as_dict("numpy")
                for key, value in ref.items():
                    if np.ndim(value):
                        assert np.asarray(got[key]).tobytes() == np.asarray(value).tobytes(), (replay, k, key)
        assert torch.equal(eager.states, captured.states)


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
def test_device_suite_observations_encode_each_domains_inputs(suite, captured):
    """A device environment over a suite with a definition per domain: each domain's rows and their providers' arrays
    are the live rows of the domain's call, equal to the CPU executor's exact batch of those rows."""
    torch, rt = torch_or_skip("cuda")
    n, K = 10, 3
    encoders, providers = suite_encoders(suite)
    ids = np.random.default_rng(7).integers(0, len(suite), n).astype(np.int32)
    env = rt.BatchedEnv(suite, n, device=torch.device("cuda", 0), seed=7, max_steps=4, observation=encoders,
                        obs_inputs=providers, obs_capacities=[CAPS, CAPS], task_ids=ids)
    next_ids = torch.as_tensor(np.random.default_rng(8).integers(0, len(suite), n).astype(np.int32),
                               device=env.device)
    if not captured:
        for t in range(8):
            r = env.step(next_task_ids=next_ids)
            assert_suite(suite, encoders, r.obs, r.states, r.task_ids, r.inputs, env.words)
        return
    eager = rt.BatchedEnv(suite, n, device=torch.device("cuda", 0), seed=7, max_steps=4, observation=encoders,
                          obs_inputs=providers, obs_capacities=[CAPS, CAPS], task_ids=ids)
    rollout = env.capture(K, next_task_ids=next_ids)
    for _ in range(2):
        want = []
        for k in range(K):
            r = eager.step(next_task_ids=next_ids)
            assert_suite(suite, encoders, r.obs, r.states, r.task_ids, r.inputs, eager.words)
            want.append([exact(b) for b in r.obs.batches])
        out = rollout.replay()
        torch.cuda.synchronize()
        for k in range(K):
            for d, ref in enumerate(want[k]):
                got = exact(out.obs[k].batches[d])
                for key, value in ref.items():
                    assert got[key].tobytes() == value.tobytes(), (k, d, key)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_rollout_inputs_encode_offline_as_they_are(table, dev):
    """The inputs of a torch rollout (the recorder's Trace by input name) go to an ordinary encode call as they are,
    on the environments' device and copied to the host, and give the CPU executor's batch of the same window."""
    torch, rt = torch_or_skip(dev)
    n = 6
    spec, providers = definition(capacity=3)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    env = rt.BatchedEnv(table, n, device=torch_device(torch, dev), seed=16, sampler=None, max_steps=5,
                        obs_inputs=providers, task_ids=np.arange(n, dtype=np.int32) % len(table))
    rng = np.random.default_rng(16)
    items = 0
    for t in range(8):
        r = env.step(torch.as_tensor(rng.integers(-1, 6, n), device=env.device))
        assert isinstance(r.inputs["trace"], rl.Trace)
        want = executor(encoder, r.states, r.task_ids, r.inputs, env.words)
        host = encoder.encode(words64(r.states, env.words), on_host(r.task_ids), inputs=on_host(r.inputs))
        assert_exact(host, want, t)
        if dev == "cuda":
            assert_exact(encoder.encode(r.states[:, : env.words], r.task_ids, inputs=r.inputs), want, t)
        items += sum(len(graph["entity"]) for graph in want.collection("step").decode())
    assert items


def split_encoders(suite):
    """A definition per domain with inputs of its own (the rollout domain's previous words, gripper's trace) and the
    providers of both."""
    from test_rl_inputs import gripper_trace, rollout_previous

    a, b = rollout_previous(), gripper_trace()
    encoders = [encoding.FlatRelationEncoder(suite.tables[0], spec=a),
                encoding.FlatRelationEncoder(suite.tables[1], spec=b)]
    providers = {a.input["previous"]: rl.PreviousObservation(),
                 b.input["trace"]: rl.TransitionRecorder(3, fields={"age": "age"})}
    return encoders, providers


SPLIT_CAPS = [{"entities": 256, "args": 2048}, CAPS]


@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_torch_suite_observations_of_definitions_with_inputs_of_their_own(suite, dev, capacities):
    """Each domain's rows are encoded with the inputs its definition declares, the other domain's providers left out."""
    torch, rt = torch_or_skip(dev)
    n = 10
    encoders, providers = split_encoders(suite)
    ids = np.random.default_rng(13).integers(0, len(suite), n).astype(np.int32)
    env = rt.BatchedEnv(suite, n, device=torch_device(torch, dev), seed=13, max_steps=4, observation=encoders,
                        obs_inputs=providers, obs_capacities=SPLIT_CAPS if capacities else None, task_ids=ids)
    next_ids = torch.as_tensor(np.random.default_rng(14).integers(0, len(suite), n).astype(np.int32),
                               device=env.device)
    for _ in range(6):
        r = env.step(next_task_ids=next_ids)
        assert_suite(suite, encoders, r.obs, r.states, r.task_ids, r.inputs, env.words)


@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("domain", [0, 1])
def test_a_domain_without_rows_needs_no_inputs(suite, dev, capacities, domain):
    """While no environment is of a domain, that domain's batch is empty: its definition's inputs have no rows."""
    torch, rt = torch_or_skip(dev)
    ids = np.full(4, list(suite.domain_of).index(domain), np.int32)
    for (encoders, providers), caps in ((suite_encoders(suite), [CAPS, CAPS]), (split_encoders(suite), SPLIT_CAPS)):
        env = rt.BatchedEnv(suite, 4, device=torch_device(torch, dev), seed=13, max_steps=4, observation=encoders,
                            obs_inputs=providers, obs_capacities=caps if capacities else None, task_ids=ids)
        for _ in range(3):
            r = env.step(next_task_ids=torch.as_tensor(ids, device=env.device))
            assert [b.num_graphs for b in r.obs.batches] == ([4, 0] if domain == 0 else [0, 4])
            assert_suite(suite, encoders, r.obs, r.states, r.task_ids, r.inputs, env.words)


@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_no_environments_with_input_providers(table, dev, capacities):
    torch, rt = torch_or_skip(dev)
    spec, providers = definition(capacity=3)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    env = rt.BatchedEnv(table, 0, device=torch_device(torch, dev), sampler=None, observation=encoder,
                        obs_inputs=providers, obs_capacities=CAPS if capacities else None)
    assert env.observation().encoding.num_graphs == 0
    r = env.step(torch.zeros(0, dtype=torch.int64, device=env.device))
    for batch, inputs in ((r.obs, r.inputs), (r.final_obs, r.final_inputs)):
        assert batch.num_graphs == 0 and inputs["previous"].shape[0] == 0
        assert_exact(batch, executor(encoder, r.states, r.task_ids, inputs, env.words), "no environments")


# ------------------------------------------------------------------------------------------------ jax


def jax_devices():
    out = ["cpu"]
    if gpu_visible():
        out.append("cuda")
    return out


def jax_or_skip(dev):
    jax = pytest.importorskip("jax")
    rj = pytest.importorskip("mymyr.rl.jax")
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    if dev == "cuda":
        try:
            jax.devices("gpu")
        except RuntimeError:
            pytest.skip("JAX has no CUDA device")
    return jax, rj


def step_at(tree, k):
    import jax

    return jax.tree.map(lambda x: x[k], tree)


@pytest.mark.parametrize("dev", jax_devices())
def test_jitted_jax_observations_equal_the_cpu_executor(table, dev):
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n = 8
    spec, providers = definition(capacity=3)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    env = rj.Env(table, device=dev, sampler=None, max_steps=6, observation=encoder, obs_inputs=providers,
                 obs_capacities=CAPS)
    state, obs = env.reset(jax.random.key(1), jnp.arange(n, dtype=jnp.int32) % len(table))
    assert_padded(obs.encoding, executor(encoder, obs.states, obs.task_ids, obs.inputs, env.words, n), "reset")
    step = jax.jit(env.step)
    reset = jax.jit(env.reset_where)
    rng = np.random.default_rng(1)
    initial = env.initial_states
    items = 0
    for t in range(12):
        if t and t % 5 == 0:  # partial resets into other instances, and a row of another instance written
            ids = jnp.asarray(rng.integers(0, len(table), n).astype(np.int32))
            state, obs = reset(state, jnp.asarray(rng.random(n) < 0.4), ids)
            assert_padded(obs.encoding, executor(encoder, obs.states, obs.task_ids, obs.inputs, env.words, n),
                          ("reset", t))
            row, other = int(rng.integers(0, n)), int(rng.integers(0, len(table)))
            state = env.refresh(state._replace(states=state.states.at[row].set(jnp.asarray(initial[other])),
                                               task_ids=state.task_ids.at[row].set(other)))
        before = state
        state, obs, _, _, _, info = step(jax.random.key(t), state)
        assert_padded(obs.encoding, executor(encoder, obs.states, obs.task_ids, obs.inputs, env.words, n), ("obs", t))
        assert_padded(info["final_obs"], executor(encoder, info["final_states"], before.task_ids,
                                                  info["final_inputs"], env.words, n), ("final", t))
        items += int(obs.encoding.sizes["collections"]["step"])
    assert items


@pytest.mark.parametrize("dev", jax_devices())
def test_scanned_and_vmapped_jax_observations(table, dev):
    """A jitted lax.scan of steps and a vmap over batches of environments: each step's observation is the CPU
    executor's encoding of its rows with its arrays."""
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n, K, B = 6, 4, 2
    spec, providers = definition(capacity=3)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    env = rj.Env(table, device=dev, sampler=None, max_steps=5, observation=encoder, obs_inputs=providers,
                 obs_capacities=CAPS)
    state, _ = env.reset(jax.random.key(2), jnp.arange(n, dtype=jnp.int32) % len(table))

    def body(s, key):
        s2, obs, _, _, _, info = env.step(key, s)
        return s2, (obs, info["final_obs"], info["final_states"], info["final_inputs"], s.task_ids)

    _, (obs, final, final_states, final_inputs, before) = jax.jit(
        lambda s: jax.lax.scan(body, s, jax.random.split(jax.random.key(3), K)))(state)
    for k in range(K):
        o = step_at(obs, k)
        assert_padded(o.encoding, executor(encoder, o.states, o.task_ids, o.inputs, env.words, n), ("scan", k))
        assert_padded(step_at(final, k), executor(encoder, final_states[k], before[k], step_at(final_inputs, k),
                                                  env.words, n), ("scan final", k))
    starts = [env.reset(jax.random.key(10 + b), jnp.asarray((np.arange(n) + b) % len(table), jnp.int32))[0]
              for b in range(B)]
    batched = jax.tree.map(lambda *xs: jnp.stack(xs), *starts)
    vstep = jax.jit(jax.vmap(lambda s: env.step(jax.random.key(4), s)[:2]))
    for k in range(3):
        batched, obs = vstep(batched)
        for b in range(B):
            o = step_at(obs, b)
            assert_padded(o.encoding, executor(encoder, o.states, o.task_ids, o.inputs, env.words, n), ("vmap", k, b))


@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("dev", jax_devices())
def test_jax_suite_observations_encode_each_domains_inputs(suite, dev, capacities):
    jax, rj = jax_or_skip(dev)
    n = 10
    encoders, providers = suite_encoders(suite)
    ids = np.random.default_rng(9).integers(0, len(suite), n).astype(np.int32)
    env = rj.Env(suite, device=dev, max_steps=4, observation=encoders, obs_inputs=providers,
                 obs_capacities=[CAPS, CAPS] if capacities else None)
    state, obs = env.reset(jax.random.key(5), ids)
    assert_suite(suite, encoders, obs.encoding, obs.states, obs.task_ids, obs.inputs, env.words)
    step = jax.jit(env.step) if capacities else env.step
    for t in range(6):
        state, obs, *_ = step(jax.random.key(t), state)
        assert_suite(suite, encoders, obs.encoding, obs.states, obs.task_ids, obs.inputs, env.words)


@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("dev", jax_devices())
def test_jax_suite_observations_of_definitions_with_inputs_of_their_own(suite, dev, capacities):
    jax, rj = jax_or_skip(dev)
    n = 10
    encoders, providers = split_encoders(suite)
    ids = np.random.default_rng(15).integers(0, len(suite), n).astype(np.int32)
    env = rj.Env(suite, device=dev, max_steps=4, observation=encoders, obs_inputs=providers,
                 obs_capacities=SPLIT_CAPS if capacities else None)
    state, obs = env.reset(jax.random.key(15), ids)
    assert_suite(suite, encoders, obs.encoding, obs.states, obs.task_ids, obs.inputs, env.words)
    step = jax.jit(env.step) if capacities else env.step
    for t in range(5):
        state, obs, *_ = step(jax.random.key(t), state)
        assert_suite(suite, encoders, obs.encoding, obs.states, obs.task_ids, obs.inputs, env.words)


@pytest.mark.parametrize("dev", jax_devices())
def test_jax_external_inputs_are_resolved_against_the_attached_ones(table, dev):
    """A call's external arrays are keyed by the attached input's handle (of the environment's definition) or its
    name: a handle of another definition or of another kind, an input without an external provider, an unknown name
    and two keys of one input are refused."""
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n = 4
    spec, providers = definition(capacity=3, external=True)
    candidates = spec.input["candidates"]
    providers[candidates] = rl.ExternalInput()
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    env = rj.Env(table, device=dev, sampler=None, max_steps=6, observation=encoder, obs_inputs=providers)
    given = (jnp.ones(n, jnp.int32), jnp.zeros((n, 2, 1), jnp.int32))
    ids = jnp.arange(n, dtype=jnp.int32) % len(table)
    for key in (candidates, "candidates"):
        state, obs = env.reset(jax.random.key(1), ids, inputs={key: given})
        assert obs.inputs["candidates"] is given and obs.encoding.num_graphs == n
    other, _ = definition(capacity=3, keep_last=3, external=True)
    kinds = encoding.EncodingSpec()
    rows = kinds.input.sequence("rows", keep_last=2)
    collection = kinds.entities("candidates", each=rows, ref=rows.source_index)
    refused = (({other.input["candidates"]: given}, "belongs to another definition"),
               ({collection: given}, "keys are input handles"),
               ({"previous": given}, "the input 'previous' has no external provider"),
               ({spec.input["previous"]: given}, "the input 'previous' has no external provider"),
               ({"nope": given}, "no input 'nope'"),
               ({"candidates": given, candidates: given}, "two arrays for the input 'candidates'"))
    for inputs, message in refused:
        with pytest.raises((TypeError, ValueError), match=message):
            env.reset(jax.random.key(1), ids, inputs=inputs)
        with pytest.raises((TypeError, ValueError), match=message):
            env.step(jax.random.key(2), state, inputs=inputs)


# ------------------------------------------------------------------------------------------------ the worked example


@pytest.fixture(scope="module")
def blocks_table():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    return rl.TaskTable.from_pddl(str(BLOCKS / "domain.pddl"),
                                  [str(BLOCKS / "smedium.pddl"), str(BLOCKS / "probBLOCKS-8-0.pddl")])


KEEP = 4  # the worked example's trace keeps its four newest steps
SUPPORTS = 3  # candidate rows per environment
OBJECTS = 3  # the objects of the smallest instance (smedium), which the candidates name


def worked(table):
    """The worked example's encoder and providers: the previous words, a recorder of the four newest steps with dt
    their age, and candidates that the caller writes."""
    spec, _ = worked_example()
    spec.freeze()
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    providers = {spec.input["previous"]: rl.PreviousObservation(),
                 spec.input["trace"]: rl.TransitionRecorder(KEEP, fields={"dt": "age"}, words=False, action=False)}
    return spec, encoder, providers


def candidates_of(rng, n):
    count = rng.integers(0, SUPPORTS + 1, n).astype(np.int32)
    rows = rng.integers(0, OBJECTS, (n, SUPPORTS, 2)).astype(np.int32)
    return count, rows


def explicit(snapshot, candidates, words):
    """The model's ``snapshot`` as the worked example's explicit arrays: the previous words, the trace oldest first
    with dt the age of each step, and the candidates."""
    n = len(snapshot)
    previous = np.zeros((n, words), np.uint64)
    count = np.zeros(n, np.int32)
    dt = np.zeros((n, KEEP), np.int32)
    for k, (prev, items, executed) in enumerate(snapshot):
        previous[k, : len(prev)] = prev
        count[k] = len(items)
        for j, item in enumerate(items):
            dt[k, j] = executed - item.clock
    return {"previous": previous, "trace": {"count": count, "dt": dt}, "candidates": tuple(candidates)}


def test_the_worked_example_in_a_captured_torch_rollout(blocks_table):
    torch, rt = torch_or_skip("cuda")
    n, K = 8, 5
    spec, encoder, providers = worked(blocks_table)
    rng = np.random.default_rng(11)
    count, rows = (torch.as_tensor(a, device="cuda:0") for a in candidates_of(rng, n))
    providers[spec.input["candidates"]] = rl.ExternalInput((count, rows))
    env = rt.BatchedEnv(blocks_table, n, device=torch.device("cuda", 0), seed=11, sampler=None, max_steps=6,
                        observation=encoder, obs_inputs=providers, obs_capacities=CAPS,
                        task_ids=np.arange(n, dtype=np.int32) % len(blocks_table))
    policy = lambda env, obs: torch.remainder(env.draws, 7) - 1  # noqa: E731
    rollout = env.capture(K, policy, final=True)
    oracle = Oracle(n, KEEP, True)
    oracle.reset(range(n), words64(env.states, env.words))
    items = 0
    for _ in range(3):
        values = candidates_of(rng, n)  # the caller's arrays of this replay, written in place
        count.copy_(torch.as_tensor(values[0]))
        rows.copy_(torch.as_tensor(values[1]))
        pre, before = words64(env.states, env.words), on_host(env.task_ids)
        out = rollout.replay()
        torch.cuda.synchronize()
        for k in range(K):
            done = on_host(out.terminated[k] | out.truncated[k])
            post = words64(out.states[k], env.words)
            final = oracle.step(list(range(n)), pre, np.zeros(n), on_host(out.schema[k]), on_host(out.binding[k]),
                                done, post)
            assert_padded(out.final_obs[k], executor(encoder, out.final_states[k], before,
                                                     explicit(final, values, env.words), env.words, n), k)
            assert_padded(out.obs[k], executor(encoder, out.states[k], out.task_ids[k],
                                               explicit(oracle.snapshot(range(n)), values, env.words), env.words, n),
                          k)
            items += int(out.obs[k].sizes["collections"]["step"])
            pre, before = post, on_host(out.task_ids[k])
    assert items


@pytest.mark.parametrize("dev", jax_devices())
def test_the_worked_example_in_a_jitted_jax_scan(blocks_table, dev):
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n, K = 8, 6
    spec, encoder, providers = worked(blocks_table)
    providers[spec.input["candidates"]] = rl.ExternalInput()
    rng = np.random.default_rng(12)
    env = rj.Env(blocks_table, device=dev, sampler=None, max_steps=6, observation=encoder, obs_inputs=providers,
                 obs_capacities=CAPS)
    first = candidates_of(rng, n)
    state, obs = env.reset(jax.random.key(6), jnp.arange(n, dtype=jnp.int32) % len(blocks_table),
                           inputs={spec.input["candidates"]: tuple(jnp.asarray(a) for a in first)})
    oracle = Oracle(n, KEEP, True)
    oracle.reset(range(n), words64(state.states, env.words))
    assert_padded(obs.encoding, executor(encoder, obs.states, obs.task_ids,
                                         explicit(oracle.snapshot(range(n)), first, env.words), env.words, n), "reset")
    values = [candidates_of(rng, n) for _ in range(K)]
    xs = (jax.random.split(jax.random.key(7), K), tuple(jnp.asarray(np.stack(a)) for a in zip(*values)))

    def body(s, x):
        key, given = x
        s2, o, _, terminated, truncated, info = env.step(key, s, inputs={spec.input["candidates"]: given})
        return s2, (o, info["final_obs"], info["final_states"], info["schema"], terminated | truncated, s.task_ids)

    _, (obs, final, final_states, schema, done, before) = jax.jit(lambda s, x: jax.lax.scan(body, s, x))(state, xs)
    pre = words64(state.states, env.words)
    items = 0
    for k in range(K):
        o = step_at(obs, k)
        post = words64(o.states, env.words)
        snapshot = oracle.step(list(range(n)), pre, np.zeros(n), np.asarray(schema[k]), np.zeros((n, 1), np.int32),
                               np.asarray(done[k]), post)
        assert_padded(step_at(final, k), executor(encoder, final_states[k], before[k],
                                                  explicit(snapshot, values[k], env.words), env.words, n), k)
        assert_padded(o.encoding, executor(encoder, o.states, o.task_ids,
                                           explicit(oracle.snapshot(range(n)), values[k], env.words), env.words, n), k)
        items += int(o.encoding.sizes["collections"]["step"])
        pre = post
    assert items
