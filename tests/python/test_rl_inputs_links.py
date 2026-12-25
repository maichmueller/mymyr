"""Environments whose observations are the graphs of a definition over rows that hold states and name each other, and
over the states that the actions lead to: every observation of the torch, JAX, host and Gymnasium environments equals the
encoding of its state rows with the arrays of its providers by the CPU encoder.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_inputs_links.py
"""

import numpy as np
import pytest

from mymyr import encoding, rl
from mymyr.rl import encode_inputs

from goal_nodes_reference import graphs_of
from test_encoding_rows import padded_trees
from test_rl_inputs import table  # noqa: F401
from test_rl_inputs_compiled import (assert_padded, jax_devices, jax_or_skip, on_host, torch_device, torch_or_skip,
                                     words64)

CAPS = {"entities": 256, "args": 4096, "collections": {"mark": 32, "move": 64, "step": 32}}


def definition():
    """The transitions of a recorder with the states before them, marks of the caller that name each other, and what
    each action adds and deletes; with the recorder."""
    spec = encoding.EncodingSpec()
    trace, marks = spec.input.rows("trace", keep_last=2), spec.input.rows("marks")
    p = spec.each_domain_predicate(static=False)
    a = spec.each_normalized_action_family()
    step, mark = spec.entities("step", trace), spec.entities("mark", marks)
    move = spec.entities("move", spec.actions.of(a))
    lost = trace.states("was").facts(p) - spec.state.facts(p)
    spec.relation("[lost]" + p.name, lost, step[lost] + lost.objects)
    did = trace.bindings("did").of(a)
    spec.relation("[did]" + a.name, did, step[did] + did.objects)
    spec.relation("follows", marks, mark[marks] + mark[marks.ref("before", marks, optional=True)] +
                  marks.objects("cell", 1))
    now, after = spec.state, spec.actions.after
    for side, x in (("[+]", after.facts(p) - now.facts(p)), ("[-]", now.facts(p) - after.facts(p))):
        spec.relation(side + p.name, x, move[x] + x.objects)
    spec.freeze()
    return spec, trace, marks, rl.TransitionRecorder(3, fields={"was": "state", "did": "action"})


def marks_of(rng, n):
    """Random marks of ``n`` environments in rings of 3, whose references are serial numbers: of a live mark, of one
    that the ring has dropped or none."""
    count, head, first = (rng.integers(0, high, n).astype(np.int32) for high in (4, 3, 9))
    before = np.full((n, 3), -99, np.int32)  # what lies past the rows is not read
    cell = np.full((n, 3, 1), -99, np.int32)
    for g in range(n):
        for k in range(count[g]):
            slot = (head[g] + k) % 3
            before[g, slot] = rng.integers(-1, first[g] + count[g])
            cell[g, slot] = rng.integers(0, 2)
    return encoding.RowRing(count, head, first, before=before, cell=cell)


def mapped(ring, move):
    return encoding.RowRing(move(ring.count), move(ring.head), move(ring.first),
                            **{name: move(x) for name, x in ring.fields.items()})


def host_arrays(inputs):
    return {name: mapped(x, on_host) if isinstance(x, encoding.RowRing) else on_host(x) for name, x in inputs.items()}


def executor(encoder, states, task_ids, inputs, words, graphs=None):
    """The batch of the CPU encoder, with the actions of the rows expanded."""
    rows, ids = words64(states, words), np.asarray(on_host(task_ids), np.int32)
    return encoder.encode(rows, ids, actions=True, capacities=None if graphs is None else {"graphs": graphs, **CAPS},
                          **encode_inputs(encoder, host_arrays(inputs)))


def seen_in(batch, seen):
    """Adds the tuples of each kind of relation of a batch to ``seen``."""
    for name in batch.schema.relation_names:
        kind = name.split("]")[0].strip("[")
        seen[kind] = seen.get(kind, 0) + int(batch.relation(name).counts().sum())


def assert_seen(seen):
    assert all(seen[kind] > 0 for kind in ("lost", "did", "follows", "+", "-")), seen


@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=[pytest.mark.needs_gil,
                                                                       pytest.mark.torch_compile])],
                         ids=["eager", "compiled"])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_torch_observations_equal_the_cpu_encoder(table, dev, compiled):  # noqa: F811
    torch, rt = torch_or_skip(dev)
    device, n, rng = torch_device(torch, dev), 8, np.random.default_rng(4)
    spec, trace, marks, recorder = definition()
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    ring = mapped(marks_of(rng, n), lambda x: torch.as_tensor(x, device=device))
    env = rt.BatchedEnv(table, n, device=device, seed=4, sampler=None, max_steps=6, observation=encoder,
                        obs_inputs={trace: recorder, marks: rl.ExternalInput(ring)}, obs_actions=True,
                        obs_capacities=CAPS, task_ids=np.arange(n, dtype=np.int32) % len(table))
    step, seen = lambda a: env.step(a, final=True), {}  # noqa: E731
    if compiled:
        torch._dynamo.reset()
        step = torch.compile(step, fullgraph=True, backend="aot_eager")
    try:
        for t in range(12):
            new = marks_of(rng, n)
            for old, value in zip((ring.count, ring.head, ring.first, *ring.fields.values()),
                                  (new.count, new.head, new.first, *new.fields.values()), strict=True):
                old.copy_(torch.as_tensor(value))
            ids = env.task_ids.clone()
            r = step(torch.as_tensor(rng.integers(-1, 6, n), device=env.device))
            want = executor(encoder, r.states, r.task_ids, r.inputs, env.words, n)
            assert_padded(r.obs, want, ("obs", t))
            assert_padded(r.final_obs, executor(encoder, r.final_states, ids, r.final_inputs, env.words, n),
                          ("final", t))
            seen_in(want, seen)
        assert_seen(seen)
    finally:
        if compiled:
            torch._dynamo.reset()


@pytest.mark.parametrize("dev", jax_devices())
def test_jitted_and_scanned_jax_observations_equal_the_cpu_encoder(table, dev):  # noqa: F811
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n, rng, seen = 6, np.random.default_rng(5), {}
    spec, trace, marks, recorder = definition()
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    env = rj.Env(table, device=dev, sampler=None, max_steps=6, observation=encoder, obs_actions=True,
                 obs_inputs={trace: recorder, marks: rl.ExternalInput()}, obs_capacities=CAPS)
    given = lambda: {"marks": mapped(marks_of(rng, n), jnp.asarray)}  # noqa: E731
    state, obs = env.reset(jax.random.key(1), jnp.arange(n, dtype=jnp.int32) % len(table), inputs=given())
    assert_padded(obs.encoding, executor(encoder, obs.states, obs.task_ids, obs.inputs, env.words, n), "reset")
    step = jax.jit(lambda key, state, inputs: env.step(key, state, inputs=inputs))
    for t in range(12):
        before = state
        state, obs, _, _, _, info = step(jax.random.key(t), state, given())
        want = executor(encoder, obs.states, obs.task_ids, obs.inputs, env.words, n)
        assert_padded(obs.encoding, want, ("obs", t))
        assert_padded(info["final_obs"], executor(encoder, info["final_states"], before.task_ids,
                                                  info["final_inputs"], env.words, n), ("final", t))
        seen_in(want, seen)
    assert_seen(seen)

    rows = given()

    def body(s, key):
        s, obs, *_ = env.step(key, s, inputs=rows)
        return s, obs

    _, scanned = jax.jit(lambda s: jax.lax.scan(body, s, jax.random.split(jax.random.key(3), 3)))(state)
    for k in range(3):
        o = jax.tree.map(lambda x, k=k: x[k], scanned)
        assert_padded(o.encoding, executor(encoder, o.states, o.task_ids, o.inputs, env.words, n), ("scan", k))


def test_a_host_pool_records_the_states_before_its_transitions(table):  # noqa: F811
    """The states of the trace are those that the pool had, and the graphs of its observations are encoded from them."""
    n, rng, seen = 6, np.random.default_rng(6), {}
    spec, trace, marks, recorder = definition()
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    pool = rl.CpuEnvPool(table, n, seed=6, max_steps=7, sampler=None)
    ring = marks_of(rng, n)
    inputs = rl.HostInputs({trace: recorder, marks: rl.ExternalInput(ring)}, num_envs=n, words=table.words,
                           label_width=pool.label_width, autoreset=True)
    batch = pool.reset(task_ids=np.arange(n, dtype=np.int32) % len(table))
    inputs.reset(batch)
    past = [[] for _ in range(n)]
    for _ in range(20):
        before = np.asarray(batch.states)[:, : table.words].copy()
        batch = pool.step(actions=rng.integers(-1, 6, n))
        inputs.step(batch)
        done = np.asarray(batch.terminated) | np.asarray(batch.truncated)
        arrays = inputs.arrays()
        held = arrays["trace"]
        was = held.logical(held.fields["was"])
        for g in range(n):
            if np.asarray(batch.schema)[g] >= 0:
                past[g] = [*past[g], before[g].tolist()][-3:]
            if done[g]:
                past[g] = []
            assert was[g, : held.count[g]].tolist() == past[g]
        got = encoder.encode(np.asarray(batch.states)[:, : table.words], np.asarray(batch.task_ids), actions=True,
                             **encode_inputs(encoder, arrays))
        plain = {trace: {"count": held.count, "was": was, "did": {
            name: held.logical(x) for name, x in held.fields["did"].items()}}, marks: ring}
        want = encoder.encode(np.asarray(batch.states)[:, : table.words], np.asarray(batch.task_ids), actions=True,
                              inputs=plain)
        for key, value in want.as_dict().items():
            assert np.array_equal(got.as_dict()[key], value), key
        seen_in(want, seen)
    assert_seen(seen)


def test_gymnasium_observations_equal_the_cpu_encoder(table):  # noqa: F811
    pytest.importorskip("gymnasium")
    from mymyr.rl import gym

    n, rng, seen = 4, np.random.default_rng(7), {}
    spec, trace, marks, recorder = definition()
    encoder = encoding.FlatRelationEncoder(table, spec=spec, emit_counts=False, entity_arrays="auto")
    ring = marks_of(rng, n)
    env = gym.VectorEnv(table, n, observation="graph", graph_options={"spec": spec}, max_steps=6,
                        graph_inputs={trace: recorder, marks: rl.ExternalInput(ring)})
    obs, info = env.reset(seed=7)
    for _ in range(20):
        assert env.observation_space.contains(obs)
        words = np.asarray([np.asarray(table.tasks[i].encode(s), np.uint64)[: table.words]
                            for i, s in zip(env.task_ids, env.states())]).reshape(n, table.words)
        want = encoder.encode(words, env.task_ids, actions=True, **encode_inputs(encoder, env._inputs.arrays()))
        for key, value in want.as_dict().items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(obs[key], value, err_msg=key)
        seen_in(want, seen)
        obs, _, _, _, info = env.step(rng.integers(0, info["num_actions"] + 1))
    assert_seen(seen)


def test_environments_take_the_rows_of_a_tree():
    """A tree of the caller comes as its two inputs of rows, beside the states of the environments."""
    other, rows = padded_trees()
    spec = encoding.EncodingSpec()
    tree, p = spec.input.tree(), spec.each_domain_predicate(static=False)
    node, step = spec.entities("state", tree.nodes), spec.entities("step", tree.edges)
    spec.relation("leads", tree.edges, node[tree.src] + step[tree.edges] + node[tree.dst])
    new = tree.state[tree.dst].facts(p) - spec.state.facts(p)
    spec.relation("new_" + p.name, new, step[new] + new.objects)
    table, n = other.table, len(rows["nodes"]["count"])
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    own = {tree.nodes: rl.ExternalInput(rows["nodes"]), tree.edges: rl.ExternalInput(rows["edges"])}
    pool = rl.CpuEnvPool(table, n, seed=0, max_steps=5)
    inputs = rl.HostInputs(own, num_envs=n, words=table.words, label_width=pool.label_width, autoreset=True)
    batch = pool.reset()
    inputs.reset(batch)
    for _ in range(2):
        states = np.asarray(batch.states)[:, : table.words]
        got = encoder.encode(states, np.asarray(batch.task_ids), inputs=inputs.arrays())
        assert graphs_of(got) == graphs_of(encoder.encode(states, inputs={
            "tree.nodes": rows["nodes"], "tree.edges": rows["edges"]}))
        assert got.relation("leads").counts().all()
        batch = pool.step(actions=np.zeros(n, np.int64))
        inputs.step(batch)
