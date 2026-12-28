"""Shared statics in mymyr.encoding.jax (the target mymyr_encode_flat_blocks): on the CPU and on CUDA the JAX batches
equal the host encoder's and torch's bit for bit, in both layouts and index types, exact and with capacities (one too
small included), for one instance and tables of several, for empty and live rows and invalid ones, under jit, vmap, scan
and grad and in command buffers; the environments, the searches and the refinement of mymyr.encoding.wl take them.

Without JAX (or a mymyr built without the XLA FFI headers) the module is skipped; the CUDA cases run only when a GPU is
made visible (see test_encoding_jax.py)."""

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
from test_encoding_jax_simple import run_command_buffers, same_numbers  # noqa: E402
from test_encoding_statics import NULLARY_STATIC_TASKS, OPTION_SETS, STATIC_ARRAYS, TASKS  # noqa: E402

LAYOUTS = ["graph", "relation"]
NAMES = [*TASKS, "mixed_blocks", "mixed_derived"]


@pytest.fixture(scope="module")
def static_cases():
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


def encoder_of(source, **options):
    return encoding.FlatRelationEncoder(source, statics="shared", **options)


def labels_of(encoder, case, platform):
    """The actions of the call, for an encoder with action targets."""
    if "action" not in encoder.options["targets"]:
        return {}, {}
    task = case.source
    return dict(actions=rl.expand(rl.as_table(task), case.rows)), dict(
        actions=rl.expand(rl.as_table(task), put(halves(case.rows), platform)))


def host(encoder, case, n=None, **kwargs):
    n = case.n if n is None else n
    return encoder.encode(case.rows[:n], None if case.ids is None else case.ids[:n],
                          derived=None if case.derived is None else case.derived[:n], **kwargs)


def part(case, n):
    out = case.resized(n)
    if n == 0:
        out.rows = case.rows[:0]
    return out


def capacities(batch, factor=1):
    values = dict(entities=int(batch.entity_offsets[-1]) if batch.num_graphs else 0,
                  args=int(batch.relation_arg_offsets[-1]) if batch.num_graphs else 0, targets=0,
                  static_instances=len(batch.static_task_ids), static_args=len(batch.static_args))
    if hasattr(batch, "target_offsets") and batch.num_graphs:
        values["targets"] = int(batch.target_offsets[-1])
    if hasattr(batch, "history_offsets"):
        values["history"] = int(batch.history_offsets[-1]) if batch.num_graphs else 0
    return dict(graphs=batch.num_graphs, **{name: value * factor for name, value in values.items()})


def static_sizes(batch):
    """The instances, static tuples and static arguments of a host batch with exact arrays."""
    return [len(batch.static_task_ids), int(batch.static_offsets[-1]), len(batch.static_args)]


def check(encoder, case, platform, room, host_kwargs=None, jax_kwargs=None):
    """A call with the capacities `room` gives the host's arrays and sizes."""
    expected = host(encoder, case, capacities=room, **(host_kwargs or {}))
    got = jax_encode(encoder, case, platform, capacities=room, **(jax_kwargs or {}))
    same_batch(expected, got)
    same_sizes(expected, got)
    words = np.asarray(got.device_static_sizes)
    assert words.shape == (3, 2) and words.dtype == np.uint32
    assert words[:, 0].tolist() == [expected.sizes[k] for k in ("static_instances", "static_tuples", "static_args")]
    assert not words[:, 1].any()
    return got


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("options", OPTION_SETS.values(), ids=OPTION_SETS.keys())
@pytest.mark.parametrize("layout, index", [("graph", "int32"), ("relation", "int64")])
@pytest.mark.parametrize("name", NAMES)
def test_shared_statics_equal_the_host_encoder(static_cases, name, layout, index, options, platform):
    case = static_cases(name)
    if "action" in options.get("targets", ()) and case.ids is not None:
        pytest.skip("action rows of one instance")
    with x64(index == "int64"):
        encoder = encoder_of(case.source, layout=layout, index_dtype=index, **options)
        host_labels, jax_labels = labels_of(encoder, case, platform)
        want = host(encoder, case, **host_labels)
        got = jax_encode(encoder, case, platform, jit=False, **jax_labels)
        same_batch(want, got)
        assert got.as_dict("numpy")["statics"] == 1 and got.sizes is None
        assert np.asarray(got.device_static_sizes)[:, 0].tolist() == static_sizes(want)
        check(encoder, case, platform, capacities(want, 2), host_labels, jax_labels)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_tables_hold_the_blocks_of_the_instances_of_the_rows(static_cases, layout, platform):
    case = static_cases("mixed_blocks")
    encoder = encoder_of(case.source, layout=layout, goal_derivations=("plain",), predicate_virtual_nodes=True)
    room = capacities(host(encoder, case), 2)
    for ids in (case.ids, np.zeros_like(case.ids), np.ones_like(case.ids), case.ids[::-1].copy()):
        rows = case.resized(case.n)
        # the rows of an instance, whichever their place in the batch
        rows.rows = np.stack([case.rows[np.flatnonzero(case.ids == i)[0]] for i in ids])
        rows.ids = ids
        want = host(encoder, rows)
        assert want.static_task_ids.tolist() == sorted(set(ids.tolist()))
        same_batch(want, jax_encode(encoder, rows, platform, jit=False))
        check(encoder, rows, platform, room)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_capacities_one_too_small_and_empty_batches(static_cases, layout, platform):
    case = static_cases("mixed_derived")
    encoder = encoder_of(case.source, layout=layout, goal_derivations=("plain", "satisfied"), targets=("goal",),
                         goal_node_in="plain")
    want = host(encoder, case)
    room = capacities(want)
    check(encoder, case, platform, room)
    for name in ("entities", "args", "targets", "static_instances", "static_args"):
        got = check(encoder, case, platform, dict(room, **{name: room[name] - 1}))
        assert got.sizes["capacity_overflow"]
        assert not any(np.asarray(a).any() for a in got.as_dict("numpy").values() if isinstance(a, np.ndarray))
    empty = part(case, 0)
    want = host(encoder, empty, 0)
    same_batch(want, jax_encode(encoder, empty, platform, jit=False))
    for graphs in (0, 3):
        for factor in (0, 1):
            less = {k: v * factor for k, v in room.items()}
            expected = host(encoder, empty, 0, capacities=dict(less, graphs=graphs))
            got = jax_encode(encoder, empty, platform, capacities=dict(less, graphs=graphs))
            same_batch(expected, got)
            same_sizes(expected, got)
            assert not np.asarray(got.device_static_sizes).any()


@pytest.mark.parametrize("platform", PLATFORMS)
def test_the_static_capacities_are_those_of_the_option(static_cases, platform):
    case = static_cases("gripper__prob05")
    rows = put(halves(case.rows), platform)
    shared, repeated = encoder_of(case.source), encoding.FlatRelationEncoder(case.source)
    room = capacities(host(shared, case))
    with pytest.raises(ValueError, match="^mymyr: encoding: .*static_instances"):
        ej.encode(shared, rows, capacities={k: v for k, v in room.items() if not k.startswith("static")})
    with pytest.raises(ValueError, match="^mymyr: encoding: repeated statics take no static capacities"):
        ej.encode(repeated, rows, capacities=room)
    batch = ej.encode(repeated, rows)
    assert batch.device_static_sizes is None and not set(STATIC_ARRAYS) & set(batch.as_dict("numpy"))
    for name in STATIC_ARRAYS:
        with pytest.raises(AttributeError):
            getattr(batch, name)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_the_sizes_and_bytes_of_a_batch(static_cases, platform):
    case = static_cases("gripper__prob05")
    encoder = encoder_of(case.source)
    want = host(encoder, case)
    room = capacities(want, 2)
    batch = jax_encode(encoder, case, platform, capacities=room)
    assert batch.device_sizes.shape == (6, 2) and batch.sizes["static_args"] == len(want.static_args)
    assert batch.nbytes_by_array["device_sizes"] == 48 and batch.nbytes_by_array["device_static_sizes"] == 24
    assert batch.nbytes_by_array["static_args"] == 4 * room["static_args"]
    exact = jax_encode(encoder, case, platform, jit=False)
    assert exact.nbytes == sum(exact.nbytes_by_array.values())
    assert exact.nbytes_by_array["static_args"] == 4 * len(want.static_args)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_live_rows(static_cases, layout, platform):
    """A call with live rows is the batch of those rows, with the blocks of their instances."""
    case = static_cases("mixed_blocks")
    encoder = encoder_of(case.source, layout=layout)
    room = capacities(host(encoder, case))
    first = case.ids.copy()
    first[: case.n // 2], first[case.n // 2:] = 0, 1  # the instances of the first rows alone
    rows = case.resized(case.n)
    rows.rows = np.stack([case.rows[np.flatnonzero(case.ids == i)[0]] for i in first])
    rows.ids = first
    for live in (0, 1, case.n // 2, case.n):
        batch = jax_encode(encoder, rows, platform, capacities=room, live=jnp.int32(live))
        want = host(encoder, rows, live, capacities=dict(room, graphs=case.n))
        got = batch.as_dict("numpy")
        assert batch.num_graphs == live
        for name, array in want.as_dict().items():
            if isinstance(array, np.ndarray):
                np.testing.assert_array_equal(got[name], array[: len(got[name])], err_msg=name)
        assert batch.sizes["static_instances"] == len(set(first[:live].tolist()))
        if live:
            exact = host(encoder, rows, live)
            assert np.asarray(batch.device_static_sizes)[:, 0].tolist() == static_sizes(exact)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_goals_layers_and_history(static_cases, layout, platform):
    case = static_cases("mixed_derived")
    encoder = encoder_of(case.source, layout=layout, max_goal_level=3, history=True,
                         goal_derivations=("plain", "satisfied"), targets=("goal", "subgoal", "history"),
                         goal_node_in="every")
    subgoals, history = layered_rows(case)
    goals = (*fluent_goals(case), case.derived.copy(), np.zeros_like(case.derived))
    kwargs = dict(goals=goals, subgoals=subgoals, history=history)
    want = host(encoder, case, **kwargs)
    same_batch(want, jax_encode(encoder, case, platform, jit=False, **kwargs))
    room = capacities(want)
    for less in ({}, dict(static_args=0), dict(entities=0), dict(history=0)):
        expected = host(encoder, case, capacities=dict(room, **less), **kwargs)
        got = jax_encode(encoder, case, platform, capacities=dict(room, **less), **kwargs)
        same_batch(expected, got)
        same_sizes(expected, got)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", ["cs-drone", "m-refuel"])
def test_numeric_tables(name, dtype, platform):
    task = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks" / f"{name}.txt"))
    states = np.asarray(task.encode(walk(task, steps=12, walks=3)))
    with x64(dtype == "float64"):
        for layout in LAYOUTS:
            encoder = encoder_of(task, layout=layout, numeric_dtype=dtype)
            want = encoder.encode(states)
            rows = put(halves(states), platform)
            same_batch(want, ej.encode(encoder, rows))
            room = dict(capacities(want, 2), graphs=len(states), numeric=2 * len(want.numeric_values))
            expected = encoder.encode(states, capacities=room)
            got = ej.encode(encoder, rows, capacities=room)
            same_batch(expected, got)
            same_sizes(expected, got)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("name", NULLARY_STATIC_TASKS)
def test_a_nullary_static_atom_gives_every_graph_its_auxiliary_entity(name, platform):
    domain, problem = NULLARY_STATIC_TASKS[name]
    task = mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))
    states = np.asarray(task.encode(walk(task, steps=8, walks=3)))
    encoder = encoder_of(task, predicate_virtual_nodes=True)
    want = encoder.encode(states)
    rows = put(halves(states), platform)
    same_batch(want, ej.encode(encoder, rows))
    room = dict(capacities(want, 2), graphs=len(states))
    same_batch(encoder.encode(states, capacities=room), ej.encode(encoder, rows, capacities=room))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_invalid_rows_zero_every_array_with_the_same_sizes_on_both_platforms(static_cases, layout):
    case = static_cases("mixed_blocks")
    encoder = encoder_of(case.source, layout=layout)
    room = capacities(host(encoder, case))
    for bad in (1000, -1):
        ids = case.ids.copy()
        ids[0] = bad
        seen = []
        for platform in PLATFORMS:
            batch = ej.encode(encoder, put(halves(case.rows), platform), put(ids, platform), capacities=room)
            assert batch.sizes["invalid_input"]
            assert not any(np.asarray(a).any() for a in batch.as_dict("numpy").values() if isinstance(a, np.ndarray))
            seen.append((np.asarray(batch.device_sizes), np.asarray(batch.device_static_sizes)))
        for sizes, statics in seen[1:]:
            np.testing.assert_array_equal(seen[0][0], sizes)
            np.testing.assert_array_equal(seen[0][1], statics)
        # the blocks of the valid instances count, those of the invalid row's included in no other way
        assert seen[0][1][0, 0] == len({int(i) for i in ids if 0 <= i < 2})


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_batches_are_those_of_torch_on_cuda(static_cases, layout):
    need_gpu()
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch sees no CUDA device")
    case = static_cases("mixed_derived")
    encoder = encoder_of(case.source, layout=layout, goal_derivations=("plain", "satisfied"), targets=("goal",),
                         goal_node_in="plain")
    room = capacities(host(encoder, case), 2)
    rows = torch.from_numpy(case.rows.view(np.int64)).cuda()
    ids, derived = torch.from_numpy(case.ids).cuda(), torch.from_numpy(case.derived.view(np.int64)).cuda()
    for less in (None, room, dict(room, static_args=1)):
        tensors = encoder.encode(rows, ids, derived=derived, capacities=less)
        batch = jax_encode(encoder, case, "cuda", capacities=less, jit=less is not None)
        same_numbers(tensors, batch)
        if less is not None:
            want = tensors.sizes
            assert batch.sizes == want


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_transformations_and_waits(layout, platform):
    task = text_task("gripper__prob05")
    states = np.asarray(task.encode(walk(task, steps=15, walks=4)))[:24]
    encoder = encoder_of(task, layout=layout)
    room = dict(capacities(encoder.encode(states), 2), graphs=24)
    rows = put(halves(states), platform)
    eager = ej.encode(encoder, rows, capacities=room)

    def same(got, want):
        for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want), strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    jitted = jax.jit(lambda r: ej.encode(encoder, r, capacities=room))
    same(jitted(rows), eager)
    with no_host_waits(platform == "cuda"):
        again = jitted(rows)
        unjitted = ej.encode(encoder, rows, capacities=room)
    same(again, eager)
    same(unjitted, eager)

    stacked = rows.reshape(3, 8, -1)
    room8 = dict(room, graphs=8)
    mapped = jax.jit(jax.vmap(lambda r: ej.encode(encoder, r, capacities=room8)))(stacked)
    scanned = jax.jit(lambda r: jax.lax.scan(lambda _, x: (None, ej.encode(encoder, x, capacities=room8)), None, r)[1])(
        stacked)
    assert mapped.device_static_sizes.shape == scanned.device_static_sizes.shape == (3, 3, 2)
    assert mapped.device_sizes.shape == (3, 6, 2)
    assert mapped.sizes["static_args"].tolist() == scanned.sizes["static_args"].tolist()
    assert mapped.nbytes_by_array["device_static_sizes"] == 72 and mapped.nbytes_by_array["device_sizes"] == 144
    for k in range(3):
        one = ej.encode(encoder, stacked[k], capacities=room8)
        same(jax.tree_util.tree_map(lambda a: a[k], mapped), one)
        same(jax.tree_util.tree_map(lambda a: a[k], scanned), one)

    def loss(weight):
        batch = ej.encode(encoder, rows, capacities=room)
        return weight * batch.static_args.astype(jnp.float32).sum()

    assert float(jax.jit(jax.grad(loss))(put(np.float32(1.0), platform))) == float(
        np.asarray(eager.static_args).sum())


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_wl_takes_the_batches(layout, platform):
    task = text_task("gripper__prob05")
    states = np.asarray(task.encode(walk(task, steps=8, walks=2)))
    encoder = encoder_of(task, layout=layout)
    want = encoder.encode(states)
    rows = put(halves(states), platform)
    exact = ej.encode(encoder, rows)
    roomy = ej.encode(encoder, rows, capacities=dict(capacities(want, 2), graphs=len(states)))
    for batch in (exact, roomy):
        for k in (1, 2):
            colors = np.asarray(wl.stable(batch, k=k).graph)
            np.testing.assert_array_equal(halves(wl.stable(want, k=k).graph).reshape(colors.shape), colors)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_environment_observations_are_the_host_encoding(static_cases, layout, platform):
    case = static_cases("mixed_blocks")
    table = case.source
    encoder = encoder_of(table, layout=layout, goal_derivations=("plain", "satisfied"))
    room = dict(entities=200, args=800, static_instances=2, static_args=200)
    env = rl.jax.Env(table, device=platform, observation=encoder, obs_capacities=room, goals=True, max_steps=3)
    state, obs = env.reset(jax.random.key(1), 6)
    step = jax.jit(env.step)
    for t in range(5):
        state, obs, *_ = step(jax.random.key(t), state)
        goals = tuple(np.ascontiguousarray(np.asarray(x)).view(np.uint64) for x in (obs.goal_pos, obs.goal_neg))
        rows = np.ascontiguousarray(np.asarray(obs.states)).view(np.uint64)
        want = encoder.encode(rows, np.asarray(obs.task_ids), goals=goals, capacities=dict(room, graphs=6))
        same_batch(want, obs.encoding)
        same_sizes(want, obs.encoding)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_suite_observations_are_the_host_encodings(platform):
    """One batch per domain of a suite, each with the blocks of that domain's instances."""
    suite = rl.TaskSuite([rl.TaskTable([text_task("gripper__prob05")]),
                          rl.TaskTable([text_task("blocks__probBLOCKS-8-0")])])
    encoders = [encoder_of(table) for table in suite.tables]
    room = dict(entities=400, args=2000, static_instances=1, static_args=400)
    env = rl.jax.Env(suite, device=platform, observation=encoders, max_steps=3, obs_capacities=room)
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
            rows = np.ascontiguousarray(np.asarray(obs.states)[at]).view(np.uint64)[:, : suite.tables[d].words]
            want = encoder.encode(rows, local[at], capacities=dict(room, graphs=len(domain)))
            got = batch.as_dict("numpy")
            for name in ("entity_ref", "relation_args", "static_task_ids", "static_args", "static_relations"):
                np.testing.assert_array_equal(got[name], want.as_dict()[name], err_msg=name)
            if len(at):
                seen.add(d)
                assert batch.sizes["static_instances"] == 1
        state, obs, *_ = step(jax.random.key(t), state)
    assert seen == {0, 1}


@pytest.mark.parametrize("platform", PLATFORMS)
def test_a_search_over_shared_statics_is_the_hosts(static_cases, platform):
    table = static_cases("mixed_blocks").source
    encoder = encoder_of(table)
    ids = np.array([0, 1, 1], np.int32)
    options = dict(searches=3, width=8, observation=encoder, max_states=2000, parents=16)

    def value(np_like, batch):
        low = batch.states[:, 0].astype("uint32")  # the low half of the first word on both sides
        return np_like.diff(batch.obs.entity_offsets).astype("float32") + (low % 7).astype("float32")

    want = rl.BatchSearch(table, "beam", **options).run(lambda b: value(np, b), task_ids=ids)
    search = rl.jax.BatchSearch(table, "beam", device=platform, **options)
    state = jax.jit(lambda s: search.run(s, lambda b: value(jnp, b), max_steps=200))(search.init(ids))
    got = search.result(state)
    np.testing.assert_array_equal(got.status, want.status)
    np.testing.assert_array_equal(got.cost, want.cost)
    np.testing.assert_array_equal(got.expanded, want.expanded)
    search.obs_capacities = dict(search.obs_capacities, static_args=3)
    with pytest.raises(ValueError,
                       match=r"^mymyr: BatchSearch: an observation needs static_args=\d+ \(obs_capacities has 3\)"):
        search.run(search.init(ids), lambda b: value(jnp, b), max_steps=10)


@pytest.mark.parametrize("actions", [None, True])
def test_the_capacities_that_a_traced_call_asks_for_name_the_static_ones(actions):
    task = text_task("gripper__prob05")
    rows = jnp.asarray(halves(np.asarray(task.encode([task.initial_state]))))
    for options, static in ((dict(statics="shared"), True), ({}, False)):
        encoder = encoding.FlatRelationEncoder(task, **options)
        with pytest.raises(ValueError, match=r"^mymyr: encoding: capacities are required under jax.jit") as raised:
            jax.jit(lambda r: ej.encode(encoder, r, actions=actions))(rows)
        assert ("static_instances=, static_args=)" in str(raised.value)) == static
        assert ("static_" in str(raised.value)) == static


def test_command_buffers_give_the_eager_arrays():
    run_command_buffers(
        "encoding.FlatRelationEncoder(task, statics='shared'), "
        "encoding.FlatRelationEncoder(task, statics='shared', layout='relation')",
        "graphs=40, entities=int(host.entity_offsets[-1]), args=int(host.relation_arg_offsets[-1]), targets=0, "
        "static_instances=1, static_args=len(host.static_args)")
