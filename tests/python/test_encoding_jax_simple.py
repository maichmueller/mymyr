"""The Simple graph in mymyr.encoding.jax (the target mymyr_encode_flat_blocks): on the CPU and on CUDA the JAX batches
equal the host encoder's and torch's bit for bit, alone and beside the relations, in both layouts and index types, exact
and with capacities (one too small included), for empty and live rows, under jit, vmap, scan and grad and in command
buffers; the environments, the searches and the refinement of mymyr.encoding.wl take them.

Without JAX (or a mymyr built without the XLA FFI headers) the module is skipped; the CUDA cases run only when a GPU is
made visible (see test_encoding_jax.py)."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, no_host_waits, text_task, walk

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from mymyr._core import _rl_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.encoding.jax as ej  # noqa: E402
from mymyr.encoding import wl  # noqa: E402
from test_encoding_jax import (  # noqa: E402, F401  (release_encoders: a fixture)
    PLATFORMS, Case, device, fluent_goals, halves, jax_encode, layered_rows, need_gpu, pddl_task, put,
    release_encoders, same_batch, same_sizes, x64,
)
from test_encoding_simple import BOTH, GOALS, TASK_NAMES  # noqa: E402

FORMS = ["simple", "graph", "relation"]
OPTIONS = [
    dict(include_actions=False),
    dict(include_actions=False, goal_derivations=GOALS, targets=("goal",), goal_node_in="plain"),
    dict(nullary="omit", equality=True, include_static=False, include_derived=False),
    dict(goal_derivations=GOALS, targets=("goal",), goal_node_in="plain"),
    dict(targets=("goal",)),
    dict(goal_derivations=GOALS, nodes=("object", "goal", "action"), targets=("goal_unsatisfied",)),
]
NAMES = [*TASK_NAMES, "mixed_blocks", "mixed_derived"]


@pytest.fixture(scope="module")
def graph_cases():
    made = {}

    def get(name):
        if name not in made:
            if name == "mixed_blocks":
                tasks = [pddl_task("blocks", p, atoms="dense") for p in ("smedium", "probBLOCKS-8-0")]
                made[name] = Case(rl.TaskTable(tasks), tasks, steps=4)
            elif name == "mixed_derived":
                tasks = [pddl_task("philosophers", p, atoms="dense") for p in ("p03-phil4", "p03-phil4-one-blocked")]
                made[name] = Case(rl.TaskTable(tasks), tasks, derived=True, steps=4)
            else:
                task = text_task(name)
                made[name] = Case(task, [task], derived="philosophers" in name, steps=4)
        return made[name]

    return get


def encoder_of(source, form, **options):
    if form == "simple":
        return encoding.SimpleEncoder(source, **options)
    return encoding.FlatRelationEncoder(source, outputs=BOTH, layout=form, **options)


def capacities(batch, factor=1):
    values = dict(graphs=batch.num_graphs, entities=int(batch.entity_offsets[-1]) if batch.num_graphs else 0,
                  args=int(batch.edge_offsets[-1]) // 2 if batch.num_graphs else 0, targets=0)
    if hasattr(batch, "target_offsets") and batch.num_graphs:
        values["targets"] = int(batch.target_offsets[-1])
    if hasattr(batch, "history_offsets"):
        values["history"] = int(batch.history_offsets[-1]) if batch.num_graphs else 0
    return {name: value * factor for name, value in values.items()}


def host(encoder, case, n=None, **kwargs):
    n = case.n if n is None else n
    return encoder.encode(case.rows[:n], None if case.ids is None else case.ids[:n],
                          derived=None if case.derived is None else case.derived[:n], **kwargs)


def part(case, n):
    out = case.resized(n)
    if n == 0:
        out.rows = case.rows[:0]
    return out


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("form, index", [("simple", "int32"), ("simple", "int64"), ("graph", "int32"),
                                         ("relation", "int64")])
@pytest.mark.parametrize("name", NAMES)
def test_the_simple_graph_equals_the_host_encoder(graph_cases, name, form, index, platform):
    case = graph_cases(name)
    with x64(index == "int64"):
        for options in OPTIONS:
            encoder = encoder_of(case.source, form, index_dtype=index, **options)
            want = host(encoder, case)
            same_batch(want, jax_encode(encoder, case, platform, jit=False))
            caps = capacities(want, 2)
            expected = host(encoder, case, capacities=caps)
            got = jax_encode(encoder, case, platform, capacities=caps)
            same_batch(expected, got)
            same_sizes(expected, got)
            assert got.edge_index.shape == (2, 2 * caps["args"])
            assert got.edge_index.dtype == (jnp.int64 if index == "int64" else jnp.int32)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("form", FORMS)
def test_capacities_one_too_small_and_empty_batches(graph_cases, form, platform):
    case = graph_cases("mixed_derived")
    encoder = encoder_of(case.source, form, goal_derivations=GOALS, targets=("goal",), goal_node_in="plain")
    want = host(encoder, case)
    caps = capacities(want)
    same_batch(host(encoder, case, capacities=caps), jax_encode(encoder, case, platform, capacities=caps))
    for name in ("entities", "args", "targets"):
        short = dict(caps, **{name: caps[name] - 1})
        expected = host(encoder, case, capacities=short)
        got = jax_encode(encoder, case, platform, capacities=short)
        same_batch(expected, got)
        same_sizes(expected, got)
        assert got.sizes["capacity_overflow"]
        assert not any(np.asarray(a).any() for a in got.as_dict("numpy").values() if isinstance(a, np.ndarray))
    empty = part(case, 0)
    want = host(encoder, empty, 0)
    same_batch(want, jax_encode(encoder, empty, platform, jit=False))
    for graphs in (0, 3):
        room = dict(caps, graphs=graphs)
        expected = host(encoder, empty, 0, capacities=room)
        got = jax_encode(encoder, empty, platform, capacities=room)
        same_batch(expected, got)
        same_sizes(expected, got)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("form", FORMS)
def test_live_rows(graph_cases, form, platform):
    """A call with live rows is the batch of those rows, whose arrays keep the entries of every row."""
    case = graph_cases("mixed_blocks")
    encoder = encoder_of(case.source, form)
    caps = capacities(host(encoder, case))
    for live in (0, 1, case.n // 2, case.n):
        batch = jax_encode(encoder, case, platform, capacities=caps, live=jnp.int32(live))
        want = host(encoder, case, live, capacities=dict(caps, graphs=case.n))
        got = batch.as_dict("numpy")
        assert batch.num_graphs == live and got["node_offsets"].shape == (live + 1,)
        for name, array in want.as_dict().items():
            if isinstance(array, np.ndarray):
                np.testing.assert_array_equal(got[name], array, err_msg=name)
        for name in ("node_offsets", "edge_offsets"):
            assert not np.asarray(getattr(batch, name))[live + 1:].any()


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("form", FORMS)
def test_goals_layers_and_history(graph_cases, form, platform):
    case = graph_cases("mixed_derived")
    encoder = encoder_of(case.source, form, max_goal_level=3, history=True, goal_derivations=GOALS,
                         targets=("goal", "subgoal", "history"), goal_node_in="every")
    subgoals, history = layered_rows(case)
    goals = (*fluent_goals(case), case.derived.copy(), np.zeros_like(case.derived))
    kwargs = dict(goals=goals, subgoals=subgoals, history=history)
    want = host(encoder, case, **kwargs)
    same_batch(want, jax_encode(encoder, case, platform, jit=False, **kwargs))
    caps = dict(capacities(want), history=int(want.history_offsets[-1]))
    for room in (caps, dict(caps, args=0), dict(caps, entities=0), dict(caps, history=0)):
        expected = host(encoder, case, capacities=room, **kwargs)
        got = jax_encode(encoder, case, platform, capacities=room, **kwargs)
        same_batch(expected, got)
        same_sizes(expected, got)


@pytest.mark.parametrize("form", FORMS)
def test_invalid_rows_zero_every_array_with_the_same_sizes_on_both_platforms(graph_cases, form):
    case = graph_cases("mixed_blocks")
    encoder = encoder_of(case.source, form)
    caps = capacities(host(encoder, case))
    ids = case.ids.copy()
    ids[0] = 1000
    seen = []
    for platform in PLATFORMS:
        batch = ej.encode(encoder, put(halves(case.rows), platform), put(ids, platform), capacities=caps)
        assert batch.sizes["invalid_input"]
        assert not any(np.asarray(a).any() for a in batch.as_dict("numpy").values() if isinstance(a, np.ndarray))
        seen.append(np.asarray(batch.device_sizes))
    for other in seen[1:]:
        np.testing.assert_array_equal(seen[0], other)


@pytest.mark.parametrize("form", FORMS)
def test_the_batches_are_those_of_torch_on_cuda(graph_cases, form):
    need_gpu()
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch sees no CUDA device")
    case = graph_cases("mixed_derived")
    encoder = encoder_of(case.source, form, goal_derivations=GOALS, targets=("goal",), goal_node_in="plain")
    caps = capacities(host(encoder, case), 2)
    rows = torch.from_numpy(case.rows.view(np.int64)).cuda()
    ids, derived = torch.from_numpy(case.ids).cuda(), torch.from_numpy(case.derived.view(np.int64)).cuda()
    for room in (None, caps):
        tensors = encoder.encode(rows, ids, derived=derived, capacities=room)
        batch = jax_encode(encoder, case, "cuda", capacities=room, jit=room is not None)
        same_numbers(tensors, batch)


def same_numbers(want, got):
    """The arrays of two framework batches, by their NumPy copies."""
    a, b = want.as_dict("numpy"), got.as_dict("numpy")
    assert a.keys() == b.keys()
    for key in a:
        x, y = np.asarray(a[key]), np.asarray(b[key])
        assert x.dtype == y.dtype and x.shape == y.shape, key
        np.testing.assert_array_equal(x, y, err_msg=key)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("form", FORMS)
def test_transformations_and_waits(form, platform):
    task = text_task("gripper__prob05")
    states = np.asarray(task.encode(walk(task, steps=15, walks=4)))[:24]
    encoder = encoder_of(task, form)
    caps = capacities(encoder.encode(states), 2)
    rows = put(halves(states), platform)
    eager = ej.encode(encoder, rows, capacities=caps)

    def same(got, want):
        for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want), strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    jitted = jax.jit(lambda r: ej.encode(encoder, r, capacities=caps))
    same(jitted(rows), eager)
    with no_host_waits(platform == "cuda"):
        again = jitted(rows)
        unjitted = ej.encode(encoder, rows, capacities=caps)
    same(again, eager)
    same(unjitted, eager)

    stacked = rows.reshape(3, 8, -1)
    mapped = jax.jit(jax.vmap(lambda r: ej.encode(encoder, r, capacities=caps)))(stacked)
    scanned = jax.jit(lambda r: jax.lax.scan(lambda _, x: (None, ej.encode(encoder, x, capacities=caps)), None, r)[1])(
        stacked)
    for k in range(3):
        one = ej.encode(encoder, stacked[k], capacities=caps)
        same(jax.tree_util.tree_map(lambda a: a[k], mapped), one)
        same(jax.tree_util.tree_map(lambda a: a[k], scanned), one)

    def loss(weight):
        batch = ej.encode(encoder, rows, capacities=caps)
        return weight * batch.node_label.astype(jnp.float32).sum() + batch.edge_label.astype(jnp.float32).sum()

    assert float(jax.jit(jax.grad(loss))(put(np.float32(1.0), platform))) == float(
        np.asarray(eager.node_label).sum())


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("form", FORMS)
def test_wl_takes_the_batches(form, platform):
    task = text_task("gripper__prob05")
    states = np.asarray(task.encode(walk(task, steps=8, walks=2)))
    encoder = encoder_of(task, form)
    want = encoder.encode(states)
    exact = ej.encode(encoder, put(halves(states), platform))
    roomy = ej.encode(encoder, put(halves(states), platform), capacities=capacities(want, 2))
    for batch in (exact, roomy):
        for k in (1, 2):
            colors = np.asarray(wl.stable(batch, k=k).graph)
            expected = wl.stable(want, k=k).graph
            np.testing.assert_array_equal(halves(expected).reshape(colors.shape[-2:])[:len(states)],
                                          colors[:len(states)])


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("form", FORMS)
def test_environment_observations_are_the_host_encoding(form, platform):
    task = text_task("gripper__prob05")
    encoder = encoder_of(task, form, goal_derivations=GOALS)
    states = walk(task, steps=40, walks=6)
    caps = capacities(encoder.encode(states), 2)
    del caps["graphs"]
    env = rl.jax.Env(task, device=platform, observation=encoder, obs_capacities=caps, goals=True, max_steps=3)
    state, obs = env.reset(jax.random.key(1), 6)
    step = jax.jit(env.step)
    for t in range(5):
        state, obs, *_ = step(jax.random.key(t), state)
        goals = tuple(np.ascontiguousarray(np.asarray(x)).view(np.uint64) for x in (obs.goal_pos, obs.goal_neg))
        rows = np.ascontiguousarray(np.asarray(obs.states)).view(np.uint64)
        want = encoder.encode(rows, np.asarray(obs.task_ids), goals=goals, capacities=dict(caps, graphs=6))
        same_batch(want, obs.encoding)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("form", FORMS)
def test_suite_observations_are_the_host_encodings(form, platform):
    """One batch per domain of a suite, each the Simple graph of that domain's rows."""
    suite = rl.TaskSuite([rl.TaskTable([text_task("gripper__prob05")]),
                          rl.TaskTable([text_task("blocks__probBLOCKS-8-0")])])
    encoders = [encoder_of(table, form) for table in suite.tables]
    env = rl.jax.Env(suite, device=platform, observation=encoders, max_steps=3,
                     obs_capacities=dict(entities=400, args=2000))
    state, obs = env.reset(jax.random.key(7), 12)
    step = jax.jit(env.step)
    seen = set()
    for t in range(4):
        domain = np.asarray(suite.domain_of)[np.asarray(obs.task_ids)]
        local = np.asarray(suite.local_ids, np.int32)[np.asarray(obs.task_ids)]
        for d, encoder in enumerate(encoders):
            at = np.flatnonzero(domain == d)
            batch = obs.encoding.batches[d]
            assert batch.num_graphs == len(at)
            seen.update([d] if len(at) else [])
            rows = np.ascontiguousarray(np.asarray(obs.states)[at]).view(np.uint64)[:, :suite.tables[d].words]
            want = encoder.encode(rows, local[at], capacities=dict(entities=400, args=2000, graphs=len(domain)))
            got = batch.as_dict("numpy")
            for name, array in want.as_dict().items():
                if isinstance(array, np.ndarray) and name not in ("node_offsets", "edge_offsets", "entity_offsets",
                                                                  "relation_offsets", "relation_arg_offsets",
                                                                  "task_ids", "num_objects", "goal_complete",
                                                                  "relation_counts"):
                    np.testing.assert_array_equal(got[name], array, err_msg=name)
            for name in ("node_offsets", "edge_offsets", "entity_offsets"):
                np.testing.assert_array_equal(got[name], want.as_dict()[name][:len(at) + 1], err_msg=name)
        state, obs, *_ = step(jax.random.key(t), state)
    assert seen == {0, 1}


@pytest.mark.parametrize("outputs", [("simple",), BOTH])
def test_simple_horizons_are_refused(outputs):
    task = text_task("blocks__probBLOCKS-8-0")
    states = np.asarray(task.encode([task.initial_state]))
    for encoder, args in (
            (encoding.FlatHorizonEncoder(task, horizon_mode="full", outputs=outputs),
             (encoding.horizon(task, states, depth=1),)),
            (encoding.FlatTransitionEncoder(task, outputs=outputs),
             (jnp.asarray(halves(states)), jnp.zeros(1, jnp.int32)))):
        with pytest.raises(ValueError, match="^mymyr: encoding: the device does not encode Simple horizons"):
            ej.encode(encoder, *args)


# the device encodes actions into the relation arrays alone: where JAX has a CUDA device they are refused with the
# Simple graph on either platform, and without one the CPU target encodes them
ACTIONS_REFUSED = "cuda" in PLATFORMS
REFUSAL = "the device does not encode actions with the Simple graph: "


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("outputs", [("simple",), BOTH])
def test_actions_with_the_simple_graph(outputs, platform):
    task = text_task("gripper__prob05")
    encoder = encoding.FlatRelationEncoder(task, outputs=outputs)
    states = np.asarray(task.encode(walk(task, steps=4, walks=1)))[:3]
    rows = put(halves(states), platform)
    expansion = rl.expand(task, states)
    labels = tuple(put(np.asarray(x, np.int32), platform)
                   for x in (expansion.schema, expansion.binding, expansion.offsets))
    given = dict(graphs=3, entities=400, args=2000)
    values = dict(given, successors=100)
    calls = [  # of the host encoder and in JAX: expanded in the call (exact and traced), and rows the caller made
        (lambda: encoder.encode(states, actions=True), lambda: ej.encode(encoder, rows, actions=True)),
        (lambda: encoder.encode(states, actions=True, capacities=values),
         lambda: jax.jit(lambda r: ej.encode(encoder, r, actions=True, capacities=values))(rows)),
        (lambda: encoder.encode(states, actions=expansion, capacities=given),
         lambda: jax.jit(lambda r, a: ej.encode(encoder, r, actions=a, capacities=given))(rows, labels)),
    ]
    for of_host, of_jax in calls:
        if ACTIONS_REFUSED:
            with pytest.raises(ValueError, match=f"^mymyr: encoding: {REFUSAL}leave the actions out"):
                of_jax()
        else:
            same_batch(of_host(), of_jax())
    same_batch(encoder.encode(states), ej.encode(encoder, rows))  # without actions both platforms encode

    options = dict(device=platform, observation=encoder, obs_capacities=dict(entities=400, args=2000))
    rl.jax.Env(task, **options).reset(jax.random.key(0), 3)
    if ACTIONS_REFUSED:
        with pytest.raises(ValueError, match=f"^mymyr: observation: {REFUSAL}leave obs_actions off"):
            rl.jax.Env(task, obs_actions=True, **options)
    else:
        env = rl.jax.Env(task, obs_actions=True, **options)
        _, obs = env.reset(jax.random.key(0), 3)
        seen = np.ascontiguousarray(np.asarray(obs.states)).view(np.uint64)
        same_batch(encoder.encode(seen, actions=True, capacities=given), obs.encoding)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("scores", ["action", "policy"])
@pytest.mark.parametrize("outputs", [("simple",), BOTH])
def test_a_search_that_values_actions_over_the_simple_graph(outputs, scores, platform):
    task = text_task("gripper__prob05")
    table = rl.as_table(task)
    encoder = encoding.FlatRelationEncoder(task, outputs=outputs)
    options = dict(searches=2, width=4, observation=encoder, scores=scores, max_states=300, parents=8)
    if ACTIONS_REFUSED:
        with pytest.raises(ValueError,
                           match=f"^mymyr: encoding: {REFUSAL}scores='{scores}' .*or scores='state'"):
            rl.jax.BatchSearch(table, "beam", device=platform, **options)
        return

    def value(np_like, batch):
        return np_like.zeros(batch.actions.schema.shape[0], np_like.float32)

    want = rl.BatchSearch(table, "beam", **options).run(lambda b: value(np, b), task_ids=np.zeros(2, np.int32))
    search = rl.jax.BatchSearch(table, "beam", device=platform, **options)
    got = search.result(search.run(search.init(np.zeros(2, np.int32)), lambda b: value(jnp, b), max_steps=300))
    np.testing.assert_array_equal(got.status, want.status)
    np.testing.assert_array_equal(got.cost, want.cost)
    np.testing.assert_array_equal(got.expanded, want.expanded)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_a_search_over_the_simple_graph_is_the_hosts(platform):
    task = text_task("gripper__prob05")
    table = rl.as_table(task)
    encoder = encoding.SimpleEncoder(task)
    options = dict(searches=3, width=8, observation=encoder, max_states=2000, parents=16)

    def value(np_like, batch):
        low = batch.states[:, 0].astype("uint32")  # the low half of the first word on both sides
        return np_like.diff(batch.obs.edge_offsets).astype("float32") + (low % 7).astype("float32")

    want = rl.BatchSearch(table, "beam", **options).run(lambda b: value(np, b), task_ids=np.zeros(3, np.int32))
    search = rl.jax.BatchSearch(table, "beam", device=platform, **options)
    state = jax.jit(lambda s: search.run(s, lambda b: value(jnp, b), max_steps=200))(search.init(np.zeros(3, np.int32)))
    got = search.result(state)
    np.testing.assert_array_equal(got.status, want.status)
    np.testing.assert_array_equal(got.cost, want.cost)
    np.testing.assert_array_equal(got.expanded, want.expanded)
    search.obs_capacities = dict(search.obs_capacities, args=3)
    with pytest.raises(ValueError, match=r"^mymyr: BatchSearch: an observation needs args=\d+ \(obs_capacities has 3\)"):
        search.run(search.init(np.zeros(3, np.int32)), lambda b: value(jnp, b), max_steps=10)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("outputs", [("simple",), BOTH])
def test_simple_of_a_numeric_table_without_its_numeric_relations(outputs, platform):
    """With numeric relations the graph is refused, in the environment too; without them it is encoded."""
    task = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-counters.txt"))
    with pytest.raises(ValueError, match="^mymyr: observation: .*does not encode Simple with numeric relations"):
        rl.jax.Env(task, device=platform, observation=encoding.FlatRelationEncoder(task, outputs=outputs))
    encoder = encoding.FlatRelationEncoder(task, outputs=outputs, include_numeric=False)
    states = np.asarray(task.encode([task.initial_state]))
    same_batch(encoder.encode(states), ej.encode(encoder, put(halves(states), platform)))


COMMAND_BUFFER_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import jax, jax.numpy as jnp
    sys.path.insert(0, {tests!r})
    from conftest import text_task, walk
    from mymyr import cuda, encoding
    from mymyr._core import _encoding_jax
    import mymyr.encoding.jax as ej

    task = text_task("gripper__prob05")
    rows = np.ascontiguousarray(np.asarray(task.encode(walk(task, steps=30, walks=4)))).view(np.uint32)[:120]
    out = []
    for encoder in ({encoders}):
        handle = ej.register(encoder)
        host = encoder.encode(rows.view(np.uint64))
        caps = dict({capacities})
        gpu = jax.devices("gpu")[0]
        steps = jax.device_put(rows.reshape(3, 40, -1), gpu)

        def body(carry, xs):
            b = ej.encode(handle, xs, capacities=caps)
            return carry + jnp.sum(b.entity_offsets, dtype=jnp.uint32), b

        scan = jax.jit(lambda r: jax.lax.scan(body, jnp.uint32(0), r))
        single = jax.jit(lambda r: ej.encode(handle, r, capacities=caps))
        for _ in range(3):  # traced into command buffers, then replayed
            total, stacked = scan(steps)
            batch = single(steps[1])
            empty = single(steps[1][:0])
        with cuda.sync_debug_mode("error"):  # the replays wait for nothing
            total, stacked = scan(steps)
            batch = single(steps[1])
            empty = single(steps[1][:0])
        jax.block_until_ready((total, stacked, batch, empty))
        leaves = jax.tree_util.tree_leaves
        for k in range(3):
            eager = ej.encode(handle, steps[k], capacities=caps)
            for a, b in zip(leaves(eager), leaves(stacked), strict=True):
                assert np.array_equal(np.asarray(a), np.asarray(b)[k])
        for r, got in ((steps[1], batch), (steps[1][:0], empty)):
            for a, b in zip(leaves(got), leaves(ej.encode(handle, r, capacities=caps)), strict=True):
                assert np.array_equal(np.asarray(a), np.asarray(b))
        out.append(_encoding_jax.calls(handle))
    print("calls", out)
    assert all(c["captured"] > 0 for c in out), out
    print("ok")
    """
)


def run_command_buffers(encoders, capacities):
    """Runs COMMAND_BUFFER_SCRIPT for the encoders (their Python text) with XLA's command buffers on."""
    need_gpu()
    env = dict(os.environ)
    env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL,WHILE,CONDITIONAL"
                        " --xla_gpu_graph_min_graph_size=1").strip()
    script = COMMAND_BUFFER_SCRIPT.format(tests=str(ROOT / "tests/python"), encoders=encoders, capacities=capacities)
    run = subprocess.run([sys.executable, "-W", "error", "-c", script], env=env, capture_output=True, text=True,
                         check=False)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    assert run.stdout.strip().endswith("ok")


def test_command_buffers_give_the_eager_arrays():
    run_command_buffers(
        "encoding.SimpleEncoder(task), "
        "encoding.FlatRelationEncoder(task, outputs=('relations', 'simple'), layout='relation')",
        "graphs=40, entities=int(host.entity_offsets[-1]), args=int(host.edge_offsets[-1]) // 2, targets=0")
