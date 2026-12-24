"""History declarations in rollouts: a sequence whose items carry signed atom masks and tagged bindings, fed by a
TransitionRecorder (the effects of each executed transition and its label), with the relations of an event log
declared by the recipe of the history relations: under names of its own, and under the history relations' names
(EventNames.history(), the preset's history built through declarations). The recorder's arrays follow an independent
model of the environment loop, and every observation and final observation of the torch environment (eager, compiled
into one graph, captured into a CUDA graph) and of the JAX environment (jitted, scanned, vmapped), on the CPU and on
CUDA, equals the CPU executor's encoding of the same rows with the recorder's arrays, byte for byte.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_inputs_history.py
"""

import numpy as np
import pytest

from mymyr import encoding, rl
from mymyr.encoding import EventNames, event_relations
from test_rl_inputs import Oracle, numpy_words, table  # noqa: F401
from test_rl_inputs_compiled import (
    assert_padded,
    executor,
    gpu_visible,
    jax_devices,
    jax_or_skip,
    on_host,
    step_at,
    torch_device,
    torch_or_skip,
)

CAPS = {"entities": 256, "args": 2048, "collections": {"step": 64}}
CAPACITY, KEEP = 3, 2


def definition(names):
    """An event log over the recorder's transitions: per item the effects ``seen`` (signed atom masks), the label
    ``did`` (tagged bindings) and its age ``dt``; the collection ``step`` of the retained items, the event relations
    over it named by ``names`` ("events": names of their own, "history": the history relations' names) and the
    order of consecutive steps."""
    spec = encoding.EncodingSpec()
    events = spec.input.sequence("events", keep_last=KEEP)
    seen, did = events.signed_atom_masks("seen"), events.tagged_bindings("did")
    step = spec.entities("step", each=events, ref=events.source_index, fields={"dt": events.field("dt")})
    if names == "history":
        given = EventNames.history()
    else:
        given = EventNames(literal=lambda p, sign: ("seen+" if sign > 0 else "seen-") + p.name,
                           action=lambda a: "did:" + a.qualified_name, group="event")
    event_relations(spec, step, seen, did, names=given)
    pair = events.pairs(0, 1)
    spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    spec.freeze()
    recorder = rl.TransitionRecorder(CAPACITY, fields={"dt": "age", "seen": "effects", "did": "action"})
    return spec, {events: recorder}


def test_the_recorder_maps_item_fields_to_effects_and_labels(table):
    spec, providers = definition("events")
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    (attachment,) = rl._inputs.attach(providers, [encoder])
    assert dict(attachment.dtypes) == {
        "events.count": "int32", "events.head": "int32", "events.did.schema": "int32", "events.did.binding": "int32",
        "events.dt": "int32", "events.seen.pos": "uint64", "events.seen.neg": "uint64",
        "events.schema": "int32", "events.binding": "int32"}
    recorder = providers[spec.input["events"]]
    assert recorder.action and recorder.effects and not recorder.words
    W, L = table.words, table.label_width
    assert recorder.bytes_per_env(W, L) == 12 + CAPACITY * (16 * W + 4 * (1 + L) + 4)
    events = spec.input["events"]
    for fields, message in (({"dt": "age", "seen": "action", "did": "action"}, "'effects', not 'action'"),
                            ({"dt": "effects", "seen": "effects", "did": "action"}, "int32"),
                            ({"dt": "age", "seen": "effects", "did": "clock"}, "'action', not 'clock'")):
        with pytest.raises(ValueError, match=message):
            rl._inputs.attach({events: rl.TransitionRecorder(CAPACITY, fields=fields)}, [encoder])


def check_items(snapshot, trace, words):
    """The recorder's items (``trace``: count, head, the fields dt, seen and did) equal the model's: the effects and
    label of each executed transition and its age."""
    count, head = on_host(trace.count), on_host(trace.head)
    seen = {k: numpy_words(v) for k, v in trace.fields["seen"].items()}
    did = on_host(trace.fields["did"])
    dt = on_host(trace.fields["dt"])
    for k, (_, items, executed) in enumerate(snapshot):
        assert count[k] == len(items), k
        for j, item in enumerate(items):
            slot = (head[k] + j) % CAPACITY
            assert tuple(seen["pos"][k, slot, :words]) == item.added, (k, j)
            assert tuple(seen["neg"][k, slot, :words]) == item.removed, (k, j)
            assert did["schema"][k, slot] == item.schema, (k, j)
            assert dt[k, slot] == executed - item.clock, (k, j)


# ------------------------------------------------------------------------------------------------ torch


@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=[pytest.mark.needs_gil,
                                                                       pytest.mark.torch_compile])],
                         ids=["eager", "compiled"])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("names", ["events", "history"])
def test_torch_observations_of_recorded_events_equal_the_cpu_executor(table, names, dev, compiled):
    torch, rt = torch_or_skip(dev)
    n = 8
    spec, providers = definition(names)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    env = rt.BatchedEnv(table, n, device=torch_device(torch, dev), seed=4, sampler=None, max_steps=6,
                        observation=encoder, obs_inputs=providers, obs_capacities=CAPS,
                        task_ids=np.arange(n, dtype=np.int32) % len(table))
    oracle = Oracle(n, CAPACITY, autoreset=True)
    oracle.reset(range(n), numpy_words(env.states)[:, : env.words])
    step = lambda a: env.step(a, final=True)  # noqa: E731
    if compiled:
        torch._dynamo.reset()
        step = torch.compile(step, fullgraph=True, backend="aot_eager")
    rng = np.random.default_rng(4)
    items = 0
    try:
        for t in range(14):
            pre = numpy_words(env.states)[:, : env.words].copy()
            pre_steps = on_host(env.steps).copy()
            ids = env.task_ids.clone()
            r = step(torch.as_tensor(rng.integers(-1, 6, n), device=env.device))
            done = on_host(r.terminated) | on_host(r.truncated)
            final = oracle.step(range(n), pre, pre_steps, on_host(r.schema), on_host(r.binding), done,
                                numpy_words(r.states)[:, : env.words],
                                reached=numpy_words(r.final_states)[:, : env.words])
            check_items(final, r.final_inputs["events"], env.words)
            check_items(oracle.snapshot(range(n)), r.inputs["events"], env.words)
            assert_padded(r.obs, executor(encoder, r.states, r.task_ids, r.inputs, env.words, n), ("obs", t))
            assert_padded(r.final_obs, executor(encoder, r.final_states, ids, r.final_inputs, env.words, n),
                          ("final", t))
            items += int(r.obs.sizes["collections"]["step"])
        assert items
    finally:
        if compiled:
            torch._dynamo.reset()


@pytest.mark.parametrize("names", ["events", "history"])
def test_a_captured_rollout_of_recorded_events_equals_the_eager_steps(table, names):
    torch, rt = torch_or_skip("cuda")
    n, K = 12, 4
    spec, providers = definition(names)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    ids = np.random.default_rng(5).integers(0, len(table), n).astype(np.int32)
    eager, captured = [rt.BatchedEnv(table, n, device=torch.device("cuda", 0), seed=5, sampler=None,
                                     observation=encoder, obs_inputs=providers, obs_capacities=CAPS, max_steps=5,
                                     task_ids=ids) for _ in range(2)]
    policy = lambda env, obs: torch.remainder(env.draws, 5) - 1  # noqa: E731 (invalid -1 included)
    rollout = captured.capture(K, policy, final=True)
    for replay in range(3):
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


# ------------------------------------------------------------------------------------------------ jax


@pytest.mark.parametrize("dev", jax_devices())
@pytest.mark.parametrize("names", ["events", "history"])
def test_jitted_scanned_and_vmapped_jax_observations_of_recorded_events(table, names, dev):
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n, K, B = 6, 5, 2
    spec, providers = definition(names)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    env = rj.Env(table, device=dev, sampler=None, max_steps=5, observation=encoder, obs_inputs=providers,
                 obs_capacities=CAPS)
    state, obs = env.reset(jax.random.key(1), jnp.arange(n, dtype=jnp.int32) % len(table))
    oracle = Oracle(n, CAPACITY, autoreset=True)
    oracle.reset(range(n), numpy_words(state.states)[:, : env.words])
    step = jax.jit(env.step)
    items = 0
    for t in range(10):
        before = state
        state, obs, _, terminated, truncated, info = step(jax.random.key(t), state)
        done = on_host(terminated) | on_host(truncated)
        final = oracle.step(range(n), numpy_words(before.states)[:, : env.words], on_host(before.steps),
                            on_host(info["schema"]), on_host(info["binding"]), done,
                            numpy_words(state.states)[:, : env.words],
                            reached=numpy_words(info["final_states"])[:, : env.words])
        check_items(final, info["final_inputs"]["events"], env.words)
        check_items(oracle.snapshot(range(n)), obs.inputs["events"], env.words)
        assert_padded(obs.encoding, executor(encoder, obs.states, obs.task_ids, obs.inputs, env.words, n), ("obs", t))
        assert_padded(info["final_obs"], executor(encoder, info["final_states"], before.task_ids,
                                                  info["final_inputs"], env.words, n), ("final", t))
        items += int(obs.encoding.sizes["collections"]["step"])
    assert items

    def body(s, key):
        s2, o, _, _, _, info = env.step(key, s)
        return s2, (o, info["final_obs"], info["final_states"], info["final_inputs"], s.task_ids)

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


def test_host_inputs_of_recorded_events_follow_the_model(table):
    """HostInputs over a CpuEnvPool: the recorder's effects and labels, and the CPU encoding of its arrays."""
    n = 6
    spec, providers = definition("events")
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    pool = rl.CpuEnvPool(table, n, seed=3, max_steps=5, sampler=None)
    inputs = rl.HostInputs(providers, num_envs=n, words=table.words, label_width=pool.label_width, autoreset=True,
                           encoders=[encoder])
    oracle = Oracle(n, CAPACITY, autoreset=True)
    batch = pool.reset(task_ids=np.arange(n, dtype=np.int32) % len(table))
    inputs.reset(batch)
    oracle.reset(range(n), numpy_words(batch.states)[:, : table.words])
    rng = np.random.default_rng(3)
    for t in range(12):
        pre_words = numpy_words(batch.states)[:, : table.words].copy()
        pre_steps = np.asarray(batch.steps).copy()
        batch = pool.step(actions=rng.integers(-1, 4, n))
        final = inputs.step(batch)
        done = np.asarray(batch.terminated) | np.asarray(batch.truncated)
        model = oracle.step(range(n), pre_words, pre_steps, np.asarray(batch.schema), np.asarray(batch.binding), done,
                            numpy_words(batch.states)[:, : table.words],
                            reached=numpy_words(batch.final_states)[:, : table.words])
        check_items(model, final["events"], table.words)
        check_items(oracle.snapshot(range(n)), inputs.arrays()["events"], table.words)
        encoder.encode(numpy_words(batch.states)[:, : table.words], np.asarray(batch.task_ids, np.int32),
                       inputs=rl._inputs.encoder_inputs(encoder, inputs.arrays()))
