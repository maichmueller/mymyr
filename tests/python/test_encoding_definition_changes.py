"""A relation definition changed through its declaration alone (another relation name, the other mask source of a
fact difference, another gap between paired steps) reaches every entry point unchanged otherwise: the CPU executor,
device calls eager, with capacities and replayed from a CUDA graph, the torch op, the JAX target, rollouts of the
torch and JAX environments with their providers, and a CUDA consumer captured with the encode that reads the declared
relation by name from device memory.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_definition_changes.py
"""

import numpy as np
import pytest

from mymyr import encoding, rl
from mymyr.encoding import _call
from mymyr.rl._inputs import encoder_inputs
from conftest import cuda_graph
from test_rl_inputs import Oracle
from test_rl_inputs_compiled import (  # noqa: F401 (blocks_table is a fixture)
    CAPS, KEEP, assert_padded, blocks_table, candidates_of, executor, explicit, jax_devices, jax_or_skip, on_host,
    step_at, torch_or_skip, words64,
)

VARIANTS = {
    "as_declared": {},
    "renamed": {"name": "stacked_on"},
    "mask_source": {"source": "removed"},
    "step_gap": {"gap": 2},
}
H = KEEP + 2  # trace columns: counts past keep_last drop their oldest items


def declare(name="added_on", source="added", gap=1):
    """The facts of on that the previous state words do not have (source "removed": that they have and the state
    does not), bounded candidate rows, and a trace whose newest steps are entities, each linked to the one `gap`
    steps later."""
    spec = encoding.EncodingSpec()
    previous = spec.input.state_words("previous")
    now, before = spec.state.facts("on", arity=2), previous.facts("on", arity=2)
    facts = now - before if source == "added" else before - now
    spec.relation(name, each=facts, slots=facts.objects)
    candidates = spec.input.object_rows("candidates", arity=2)
    spec.relation("proposed_support", each=candidates, slots=candidates.objects)
    trace = spec.input.sequence("trace", keep_last=KEEP)
    step = spec.entities("step", each=trace, ref=trace.source_index, fields={"dt": trace.field("dt")})
    pair = trace.pairs(0, gap)
    spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    spec.freeze()
    return spec


@pytest.fixture(params=list(VARIANTS), ids=list(VARIANTS))
def variant(request):
    options = {"name": "added_on", "source": "added", "gap": 1, **VARIANTS[request.param]}
    return options, declare(**options)


def providers_of(spec):
    return {spec.input["previous"]: rl.PreviousObservation(),
            spec.input["trace"]: rl.TransitionRecorder(KEEP, fields={"dt": "age"}, words=False, action=False)}


def sample(table, seed, n=8):
    """Rows of a short random walk of a CPU pool with the previous step's rows as their previous words, candidates
    and a trace of up to H steps: (states uint64 [n, W], task ids, inputs by name)."""
    rng = np.random.default_rng(seed)
    pool = rl.CpuEnvPool(table, n, seed=seed, max_steps=100, sampler=None)
    batch = pool.reset(task_ids=np.arange(n, dtype=np.int32) % len(table))
    previous = None
    for _ in range(int(rng.integers(1, 4))):
        previous = np.asarray(batch.states)[:, : table.words].copy()
        batch = pool.step(actions=rng.integers(0, 4, n))
    states = np.asarray(batch.states)[:, : table.words].copy()
    trace = {"count": rng.integers(0, H + 1, n).astype(np.int32), "dt": rng.integers(0, 50, (n, H)).astype(np.int32)}
    inputs = {"previous": previous, "candidates": candidates_of(rng, n), "trace": trace}
    return states, np.asarray(batch.task_ids, np.int32).copy(), inputs


def on_facts(table, states, task_ids):
    """The facts of on of each row as a set of object pairs, read by the keyword encoder."""
    plain = encoding.FlatRelationEncoder(table)
    batch = plain.encode(states, task_ids)
    return local_tuples(batch, "on")


def local_tuples(batch, relation):
    """The tuples of a relation per graph as a set of graph-local entity tuples (the objects first)."""
    base = np.asarray(batch.entity_offsets[:-1]).astype(np.int64)
    return [{tuple(t) for t in (graph - base[g]).tolist()} for g, graph in enumerate(batch.relation(relation).decode())]


# ------------------------------------------------------------------------------------------------ the CPU executor


@pytest.mark.parametrize("layout,index", [("graph", "int32"), ("relation", "int64")])
def test_the_cpu_executor_encodes_the_changed_declaration(blocks_table, variant, layout, index):
    options, spec = variant
    encoder = encoding.FlatRelationEncoder(blocks_table, spec=spec, layout=layout, index_dtype=index)
    assert encoder.relation_names == sorted([options["name"], "next_step", "proposed_support"])
    tuples = pairs = 0
    for seed in range(1, 7):
        states, ids, inputs = sample(blocks_table, seed)
        batch = encoder.encode(states, ids, inputs=encoder_inputs(encoder, inputs))
        now, before = on_facts(blocks_table, states, ids), on_facts(blocks_table, inputs["previous"], ids)
        want = [n - b if options["source"] == "added" else b - n for n, b in zip(now, before)]
        got = local_tuples(batch, options["name"])
        assert got == want and batch.relation(options["name"]).counts().tolist() == [len(w) for w in want], seed
        retained = np.minimum(inputs["trace"]["count"], KEEP)
        counts = np.maximum(retained - options["gap"], 0)
        assert batch.relation("next_step").counts().tolist() == counts.tolist(), seed
        tuples, pairs = tuples + sum(map(len, want)), pairs + int(counts.sum())
    assert tuples and pairs
    plan = encoder.explain().relation("next_step")
    assert plan.max_tuples == KEEP - options["gap"]


# ------------------------------------------------------------------------------------------------ calls


def gpu_visible():
    from test_rl_inputs_compiled import gpu_visible as visible

    return visible()


def torch_operands(torch, encoder, states, ids, inputs, device):
    slots = _call.operands(encoder, states, ids, inputs=encoder_inputs(encoder, inputs))
    return [None if s is None else torch.from_numpy(np.ascontiguousarray(s).view(np.int64) if s.dtype == np.uint64
                                                    else np.ascontiguousarray(s)).to(device) for s in slots]


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_the_torch_op_encodes_the_changed_declaration(blocks_table, variant, dev):
    torch, rt = torch_or_skip(dev)
    from mymyr.encoding import DeviceFlatBatch

    _, spec = variant
    encoder = encoding.FlatRelationEncoder(blocks_table, spec=spec)
    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    handle = rt.register(encoder)
    capacities = list(_call.capacities_of(encoder, CAPS))
    try:
        for seed in (2, 3):
            states, ids, inputs = sample(blocks_table, seed)
            out = rt.encode_flat_v2(handle, torch_operands(torch, encoder, states, ids, inputs, device), capacities)
            assert all(t.device == device for t in out)
            batch = DeviceFlatBatch.from_call(encoder, out, capacities[0])
            assert_padded(batch, executor(encoder, states, ids, inputs, blocks_table.words, len(ids)), seed)
    finally:
        rt.unregister(handle)


@pytest.mark.parametrize("dev", jax_devices())
def test_the_jax_target_encodes_the_changed_declaration(blocks_table, variant, dev):
    jax, _ = jax_or_skip(dev)
    from mymyr.encoding import jax as ej

    options, spec = variant
    encoder = encoding.FlatRelationEncoder(blocks_table, spec=spec)
    states, ids, inputs = sample(blocks_table, 4)
    caps = {"graphs": len(ids), **CAPS}
    given = {"previous": inputs["previous"].view(np.uint32), "candidates": inputs["candidates"],
             "trace": inputs["trace"]}
    with jax.default_device(jax.devices("cpu" if dev == "cpu" else "gpu")[0]):
        got = jax.jit(lambda s, i, x: ej.encode(encoder, s, i, inputs=x, capacities=caps))(states.view(np.uint32),
                                                                                             ids, given)
    want = executor(encoder, states, ids, inputs, blocks_table.words, len(ids))
    assert_padded(got, want, dev)
    assert got.relation(options["name"]).counts().tolist() == want.relation(options["name"]).counts().tolist()
    steps = [[int(x) for x in graph["dt"]] for graph in got.collection("step").decode()]
    assert steps == [[int(x) for x in graph["dt"]] for graph in want.collection("step").decode()]


# ------------------------------------------------------------------------------------------------ device calls


def device_inputs(torch, inputs, device):
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a).view(np.int64) if a.dtype == np.uint64  # noqa: E731
                                        else np.ascontiguousarray(a)).to(device)
    return {"previous": tensor(inputs["previous"]), "candidates": tuple(tensor(a) for a in inputs["candidates"]),
            "trace": {k: tensor(a) for k, a in inputs["trace"].items()}}


def write_inputs(torch, dst, src):
    dst["previous"].copy_(src["previous"])
    for a, b in zip(dst["candidates"], src["candidates"]):
        a.copy_(b)
    for key in dst["trace"]:
        dst["trace"][key].copy_(src["trace"][key])


def test_device_calls_encode_the_changed_declaration_eager_and_captured(blocks_table, variant):
    torch, _ = torch_or_skip("cuda")
    from test_encoding_cuda import same_batch

    _, spec = variant
    encoder = encoding.FlatRelationEncoder(blocks_table, spec=spec)
    device = torch.device("cuda", 0)
    words = blocks_table.words
    states, ids, inputs = sample(blocks_table, 5)
    rows = torch.from_numpy(states.view(np.int64)).to(device)
    task_ids = torch.from_numpy(ids).to(device)
    given = device_inputs(torch, inputs, device)
    by_handle = lambda x: encoder_inputs(encoder, x)  # noqa: E731
    same_batch(executor(encoder, states, ids, inputs, words), encoder.encode(rows, task_ids, inputs=by_handle(given)))
    caps = {"graphs": len(ids), **CAPS}
    assert_padded(encoder.encode(rows, task_ids, inputs=by_handle(given), capacities=caps),
                  executor(encoder, states, ids, inputs, words, len(ids)), "capacities")

    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        encoder.encode(rows, task_ids, inputs=by_handle(given), capacities=caps)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with cuda_graph(graph, stream=stream):
        captured = encoder.encode(rows, task_ids, inputs=by_handle(given), capacities=caps)
    for seed in (6, 7):
        states, ids, inputs = sample(blocks_table, seed)
        rows.copy_(torch.from_numpy(states.view(np.int64)))
        task_ids.copy_(torch.from_numpy(ids))
        write_inputs(torch, given, device_inputs(torch, inputs, device))
        graph.replay()
        torch.cuda.synchronize(device)
        assert_padded(captured, executor(encoder, states, ids, inputs, words, len(ids)), seed)


def consume(torch, batch, layout, relation, num_relations, entity_capacity):
    """A downstream consumer on the device: the tuples of `relation` each argument entity takes part in, by entity,
    from the batch's offsets and arguments alone (no host read)."""
    offsets = batch.relation_arg_offsets.long()
    position = torch.arange(batch.relation_args.numel(), device=offsets.device)
    segment = torch.searchsorted(offsets, position, right=True) - 1
    graphs = (offsets.numel() - 1) // num_relations
    if layout == "relation":
        of_relation = segment // graphs
    else:
        of_relation = segment % num_relations
    keep = ((of_relation == relation) & (position < offsets[-1])).to(torch.int32)
    degree = torch.zeros(entity_capacity, dtype=torch.int32, device=offsets.device)
    return degree.index_add_(0, batch.relation_args.long(), keep)


def consumed_on_host(batch, relation):
    """The consumer's result from a host batch: per relation tuple, its argument entities (batch-global ids)."""
    degree = np.zeros(int(batch.entity_offsets[-1]), np.int32)
    for tuples in batch.relation(relation).decode():
        for t in tuples.tolist():
            for entity in t:
                degree[entity] += 1
    return degree


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_a_captured_cuda_consumer_reads_the_changed_relation_by_name(blocks_table, variant, layout):
    """The encode and a consumer of the relation named by the declaration are captured into one CUDA graph: a replay
    after the rows and inputs change in place reads nothing on the host and equals the host batch."""
    torch, _ = torch_or_skip("cuda")
    options, spec = variant
    encoder = encoding.FlatRelationEncoder(blocks_table, spec=spec, layout=layout)
    relation = encoder.relation_id(options["name"])
    device = torch.device("cuda", 0)
    states, ids, inputs = sample(blocks_table, 8)
    rows = torch.from_numpy(states.view(np.int64)).to(device)
    task_ids = torch.from_numpy(ids).to(device)
    given = device_inputs(torch, inputs, device)
    caps = {"graphs": len(ids), **CAPS}
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        warm = encoder.encode(rows, task_ids, inputs=encoder_inputs(encoder, given), capacities=caps)
        consume(torch, warm, layout, relation, len(encoder.relation_names), CAPS["entities"])
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with cuda_graph(graph, stream=stream):
        batch = encoder.encode(rows, task_ids, inputs=encoder_inputs(encoder, given), capacities=caps)
        degree = consume(torch, batch, layout, relation, len(encoder.relation_names), CAPS["entities"])
    touched = 0
    for seed in (9, 10, 11):
        states, ids, inputs = sample(blocks_table, seed)
        rows.copy_(torch.from_numpy(states.view(np.int64)))
        task_ids.copy_(torch.from_numpy(ids))
        write_inputs(torch, given, device_inputs(torch, inputs, device))
        graph.replay()
        torch.cuda.synchronize(device)
        want = consumed_on_host(executor(encoder, states, ids, inputs, blocks_table.words), options["name"])
        got = degree.cpu().numpy()
        assert np.array_equal(got[: len(want)], want) and not got[len(want):].any(), seed
        touched += int(want.sum())
    assert touched


# ------------------------------------------------------------------------------------------------ rollouts


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_torch_rollouts_encode_the_changed_declaration(blocks_table, variant, dev):
    """Eager steps on the CPU, a captured rollout on the device: every observation and final observation equals the
    CPU executor's encoding of its rows with the explicit arrays of the environment loop's model."""
    torch, rt = torch_or_skip(dev)
    options, spec = variant
    encoder = encoding.FlatRelationEncoder(blocks_table, spec=spec)
    providers = providers_of(spec)
    n, K = 8, 4
    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    rng = np.random.default_rng(12)
    values = candidates_of(rng, n)
    count, objects = (torch.as_tensor(a, device=device) for a in values)
    providers[spec.input["candidates"]] = rl.ExternalInput((count, objects))
    env = rt.BatchedEnv(blocks_table, n, device=device, seed=12, sampler=None, max_steps=6, observation=encoder,
                        obs_inputs=providers, obs_capacities=CAPS,
                        task_ids=np.arange(n, dtype=np.int32) % len(blocks_table))
    oracle = Oracle(n, KEEP, True)
    oracle.reset(range(n), words64(env.states, env.words).copy())
    policy = lambda env, obs: torch.remainder(env.draws, 7) - 1  # noqa: E731
    rollout = env.capture(K, policy, final=True) if dev == "cuda" else None
    seen = {"tuples": 0}

    def check(states, task_ids, final_states, obs, final_obs, schema, binding, done):
        post = words64(states, env.words)
        final = oracle.step(list(range(n)), seen["pre"], np.zeros(n), on_host(schema), on_host(binding),
                            on_host(done), post)
        assert_padded(final_obs, executor(encoder, final_states, seen["before"], explicit(final, values, env.words),
                                          env.words, n), "final")
        assert_padded(obs, executor(encoder, states, task_ids, explicit(oracle.snapshot(range(n)), values, env.words),
                                    env.words, n), "obs")
        seen["tuples"] += int(np.sum(on_host(obs.relation(options["name"]).counts())))
        seen["pre"], seen["before"] = post, on_host(task_ids)

    for _ in range(2):
        # copies: a CPU tensor shares its memory with the environment
        seen["pre"], seen["before"] = words64(env.states, env.words).copy(), on_host(env.task_ids).copy()
        if rollout is not None:
            out = rollout.replay()
            torch.cuda.synchronize()
            for k in range(K):
                check(out.states[k], out.task_ids[k], out.final_states[k], out.obs[k], out.final_obs[k],
                      out.schema[k], out.binding[k], out.terminated[k] | out.truncated[k])
        else:
            for _ in range(K):
                r = env.step(policy(env, None))
                check(r.states, r.task_ids, r.final_states, r.obs, r.final_obs, r.schema, r.binding,
                      r.terminated | r.truncated)
    assert seen["tuples"]


@pytest.mark.parametrize("dev", jax_devices())
def test_a_jitted_jax_scan_encodes_the_changed_declaration(blocks_table, variant, dev):
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    options, spec = variant
    encoder = encoding.FlatRelationEncoder(blocks_table, spec=spec)
    providers = providers_of(spec)
    providers[spec.input["candidates"]] = rl.ExternalInput()
    n, K = 8, 5
    rng = np.random.default_rng(13)
    env = rj.Env(blocks_table, device=dev, sampler=None, max_steps=6, observation=encoder, obs_inputs=providers,
                 obs_capacities=CAPS)
    first = candidates_of(rng, n)
    state, _ = env.reset(jax.random.key(3), jnp.arange(n, dtype=jnp.int32) % len(blocks_table),
                         inputs={spec.input["candidates"]: tuple(jnp.asarray(a) for a in first)})
    oracle = Oracle(n, KEEP, True)
    oracle.reset(range(n), words64(state.states, env.words))
    values = [candidates_of(rng, n) for _ in range(K)]
    xs = (jax.random.split(jax.random.key(4), K), tuple(jnp.asarray(np.stack(a)) for a in zip(*values)))

    def body(s, x):
        key, given = x
        s2, o, _, terminated, truncated, info = env.step(key, s, inputs={spec.input["candidates"]: given})
        return s2, (o, info["final_obs"], info["final_states"], info["schema"], terminated | truncated, s.task_ids)

    _, (obs, final, final_states, schema, done, before) = jax.jit(lambda s, x: jax.lax.scan(body, s, x))(state, xs)
    pre = words64(state.states, env.words)
    tuples = 0
    for k in range(K):
        o = step_at(obs, k)
        post = words64(o.states, env.words)
        snapshot = oracle.step(list(range(n)), pre, np.zeros(n), np.asarray(schema[k]), np.zeros((n, 1), np.int32),
                               np.asarray(done[k]), post)
        assert_padded(step_at(final, k), executor(encoder, final_states[k], before[k],
                                                  explicit(snapshot, values[k], env.words), env.words, n), k)
        assert_padded(o.encoding, executor(encoder, o.states, o.task_ids,
                                           explicit(oracle.snapshot(range(n)), values[k], env.words), env.words, n), k)
        tuples += int(np.asarray(o.encoding.relation(options["name"]).counts()).sum())
        pre = post
    assert tuples
