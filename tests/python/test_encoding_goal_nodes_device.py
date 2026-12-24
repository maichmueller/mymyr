"""Goal and subgoal nodes on the device: every form of the flat encoders with them, whole or divided by whether the
literal holds, equals the host encoder bit for bit, exact, with capacities, through the torch operators (eager, on fake
tensors, compiled and replayed from a CUDA graph), from device streams, collations and suites, and in the observations
of CUDA environments. test_encoding_goal_nodes.py compares the host with a reference.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_goal_nodes_device.py
"""

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, cuda_graph, no_host_waits
from test_encoding_cuda import device_masks, exact_capacities, gpu, same_batch, to_device
from test_encoding_goal_nodes import FORMS, TASKS, Rows, rows_of  # noqa: F401

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")

# the forms by what their kernels differ in: every form with a goal node in some relation
PARTS = ["every-target", "open-goals", "undivided", "all-relations-parts", "parts-of-the-plain-relation",
         "virtual-predicates", "nullary-arity0", "relation-major"]
# goal nodes beside actions without nodes, and bare actions alone
BARE_ACTIONS = {
    "goal-nodes": dict(nodes=("object", "goal", "subgoal"), targets=("goal_unsatisfied",)),
    "goal-nodes-arity0": dict(nodes=("object", "goal_satisfied"), targets=(), nullary="arity0"),
    "objects": dict(nodes=("object",)),
    "objects-omit-relation-major": dict(nodes=("object",), nullary="omit", layout="relation", index_dtype="int64"),
}


def tables_of(rows, encoder, *names):
    """The words of the rows, their task ids (None over one instance), and host and device forms of their inputs."""
    dev = gpu()
    ids = None if len(rows.table) == 1 else np.asarray(rows.task_ids, np.int32)
    words = np.zeros((len(rows.states), rows.table.words), np.uint64)
    for row, (state, i) in enumerate(zip(rows.states, rows.task_ids, strict=True)):
        own = np.asarray(rows.table.tasks[i].encode([state]))
        words[row, : own.shape[1]] = own[0]
    host = rows.inputs(encoder, *(name for name in names if name != "actions"))
    on_device = {key: device_masks(value, dev) if key != "history" else
                 tuple(None if x is None else to_device(np.asarray(x), dev) for x in value)
                 for key, value in host.items()}
    device_ids = None if ids is None else to_device(ids, dev)
    if "actions" in names:
        host["actions"] = rl.expand(rows.table, words, ids)
        on_device["actions"] = rl.expand(rows.table, to_device(words, dev), device_ids, framework="torch")
    return (words, ids, host), (to_device(words, dev), device_ids, on_device)


def check(encoder, rows, *names):
    """The exact batch of the rows, and the batch at its exact, larger and too small capacities, on the device as on
    the host."""
    (words, ids, given), (device_words, device_ids, device_given) = tables_of(rows, encoder, *names)
    exact = encoder.encode(words, ids, **given)
    same_batch(exact, encoder.encode(device_words, device_ids, **device_given))
    need = exact_capacities(exact)
    short = [dict(need, **{unit: need[unit] - 1}) for unit in ("entities", "args", "targets") if need[unit]]
    for capacities in (need, {unit: size + 5 for unit, size in need.items()}, *short):
        host = encoder.encode(words, ids, capacities=capacities, **given)
        batch = encoder.encode(device_words, device_ids, capacities=capacities, **device_given)
        same_batch(host, batch)
        assert batch.sizes == host.sizes and host.sizes["overflow"] == (capacities in short)
    return exact


# ------------------------------------------------------------------------------------------------ CPU == GPU


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", FORMS)
def test_every_form_equals_the_host(rows_of, name, form):  # noqa: F811
    encoder = encoding.FlatRelationEncoder(rows_of(name).table, max_goal_level=2, **FORMS[form])
    actions = ("actions",) if encoder.options["include_actions"] else ()
    for names in ((), ("goals",), ("subgoals", *actions), ("goals", "subgoals", *actions)):
        batch = check(encoder, rows_of(name), *names)
    roles = {encoder.entity_role_names[code] for code in np.unique(batch.entity_role)}
    assert any(role.startswith("goal") for role in roles) == any(
        node.startswith("goal") for node in encoder.options["nodes"])


@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
@pytest.mark.parametrize("form", PARTS)
def test_the_levels_of_repeated_literals_equal_the_host(rows_of, policy, form):  # noqa: F811
    for name in TASKS[:3]:
        encoder = encoding.FlatRelationEncoder(rows_of(name).table, max_goal_level=2, repeated_literals=policy,
                                               **FORMS[form])
        check(encoder, rows_of(name), "goals", "subgoals")


@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("targets", [(), ("goal_unsatisfied", "history")])
def test_goal_nodes_and_history_nodes_equal_the_host(rows_of, targets, layout):  # noqa: F811
    for name in TASKS[:3]:
        encoder = encoding.FlatRelationEncoder(rows_of(name).table, history=True, max_goal_level=2, targets=targets,
                                               nodes=("object", "goal", "subgoal_satisfied", "action", "history"),
                                               layout=layout)
        check(encoder, rows_of(name), "goals", "subgoals", "history", "actions")


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", BARE_ACTIONS)
def test_actions_without_nodes_equal_the_host(rows_of, name, form):  # noqa: F811
    encoder = encoding.FlatRelationEncoder(rows_of(name).table, max_goal_level=1, **BARE_ACTIONS[form])
    batch = check(encoder, rows_of(name), "goals", "actions")
    assert encoder.entity_role_names.index("action") not in np.asarray(batch.entity_role)


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
@pytest.mark.parametrize("domain, problems", [("beacons", ("p01", "p02")), ("blocks", ("smedium", "probBLOCKS-8-0"))])
@pytest.mark.parametrize("form", PARTS)
def test_the_instances_of_a_table_equal_the_host(domain, problems, form):
    """beacons: derived literals among the goals of the instances, of the rows and of the layers."""
    pddl = ROOT / "tests/data/pddl" / domain
    tasks = [mymyr.Task.from_pddl(pddl / "domain.pddl", pddl / f"{problem}.pddl") for problem in problems]
    rows = Rows(tasks, seed=11)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    check(encoder, rows)
    check(encoder, rows, "goals", "subgoals", "actions")


@pytest.mark.parametrize("form", PARTS)
def test_shared_statics_beside_goal_nodes_equal_the_host(rows_of, form):  # noqa: F811
    rows = rows_of("logistics00__probLOGISTICS-6-1")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, statics="shared", **FORMS[form])
    (words, _, given), (device_words, _, device_given) = tables_of(rows, encoder, "goals", "subgoals", "actions")
    host = encoder.encode(words, **given)
    capacities = {**exact_capacities(host), "static_instances": len(host.static_task_ids),
                  "static_args": len(host.static_args)}
    same_batch(host, encoder.encode(device_words, **device_given))
    same_batch(host, encoder.encode(device_words, capacities=capacities, **device_given))


@pytest.mark.parametrize("outputs", [("simple",), ("relations", "simple")])
def test_the_simple_graph_of_the_parts_equals_the_host(rows_of, outputs):  # noqa: F811
    rows = rows_of("gripper__prob05")
    for form in ("every-target", "open-goals", "relation-major"):
        options = dict(FORMS[form], outputs=outputs)
        if outputs == ("simple",):
            options.pop("layout", None)
        encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=1, **options)
        words = np.asarray(rows.table.tasks[0].encode(rows.states))
        host = encoder.encode(words)
        same_batch(host, encoder.encode(to_device(words, gpu())))


# ------------------------------------------------------------------------------------------------ capacities


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", ["every-target", "open-goals", "all-relations", "nullary-arity0"])
def test_the_capacity_bounds_hold_the_batches_of_the_device(rows_of, name, form):  # noqa: F811
    rows = rows_of(name)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=1, **FORMS[form])
    words = np.asarray(rows.table.tasks[0].encode(rows.states))
    bounds = encoder.capacity_bounds(rows.table, len(words))
    batch = encoder.encode(to_device(words, gpu()), actions=True, capacities=bounds)
    assert not batch.sizes["overflow"]
    host = encoder.encode(words, actions=True)
    assert batch.sizes["targets"] == len(host.target_entity) and batch.sizes["args"] == len(host.relation_args)


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", BARE_ACTIONS)
def test_the_expansion_of_actions_without_nodes_is_bounded_by_their_arguments(rows_of, name, form):  # noqa: F811
    """``actions=True`` at the exact capacities of the batch: the entities, which no action takes, do not bound it."""
    rows = rows_of(name)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=1, **BARE_ACTIONS[form])
    words = np.asarray(rows.table.tasks[0].encode(rows.states))
    device_words = to_device(words, gpu())
    host = encoder.encode(words, actions=True)
    same_batch(host, encoder.encode(device_words, actions=True))
    need = exact_capacities(host)
    batch = encoder.encode(device_words, actions=True, capacities=need)
    same_batch(encoder.encode(words, actions=True, capacities=need), batch)
    assert not batch.sizes["overflow"]
    with no_host_waits():
        encoder.encode(device_words, actions=True, capacities=need)


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
@pytest.mark.parametrize("nullary", ["auxiliary", "arity0", "omit"])
def test_actions_without_parameters_and_nodes_equal_the_host(nullary):
    import encoding_fixtures as fixtures
    from conftest import walk

    task = fixtures.task("lights")
    encoder = encoding.FlatRelationEncoder(task, nodes=("object",), nullary=nullary, goal_derivations=())
    words = np.asarray(task.encode(walk(task, steps=12, walks=3)))
    device_words = to_device(words, gpu())
    host = encoder.encode(words, actions=True)
    same_batch(host, encoder.encode(device_words, actions=True))
    batch = encoder.encode(device_words, actions=True, capacities=exact_capacities(host))
    assert not batch.sizes["overflow"]
    same_batch(host, batch)


# ------------------------------------------------------------------------------------------------ the operators


def op_call(handle, ids, given, capacities):
    """mymyr::encode_flat of the words it is called with, and of masks, constant literals and expansion rows as encode
    takes them."""
    goals, layers, actions = given["goals"], given["subgoals"], given["actions"]
    masks = [*tuple(goals), *[None] * (4 - len(tuple(goals))), *tuple(layers), *[None] * (4 - len(tuple(layers)))]
    sizes = [capacities[unit] for unit in ("graphs", "entities", "args", "targets")]
    keywords = dict(action_schema=actions.schema, action_binding=actions.binding, action_offsets=actions.offsets,
                    action_parent=actions.parent, goal_constants=goals.constants, subgoal_constants=layers.constants)
    return lambda words: torch.ops.mymyr.encode_flat(handle, words, ids, None, *masks, *[None] * 6, *sizes, 0,
                                                     **keywords)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("name", TASKS[1:3])
@pytest.mark.parametrize("form", ["every-target", "open-goals", "all-relations-parts", "relation-major"])
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
def test_the_op_equals_the_host_compiled_on_fakes_and_captured(rows_of, name, form):  # noqa: F811
    from torch._subclasses.fake_tensor import FakeTensorMode

    dev = gpu()
    rows = rows_of(name)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    (words, ids, given), (device_words, device_ids, device_given) = tables_of(rows, encoder, "goals", "subgoals",
                                                                              "actions")
    capacities = {unit: size + 9 for unit, size in exact_capacities(encoder.encode(words, ids, **given)).items()}
    expected = encoder.encode(words, ids, capacities=capacities, **given)
    handle = rt.register(encoder)
    call = op_call(handle, device_ids, device_given, capacities)
    try:
        eager = call(device_words)
        same_batch(expected, encoding.DeviceFlatBatch.from_arrays(encoder, eager))
        with FakeTensorMode(allow_non_fake_inputs=True) as mode:
            fake = call(mode.from_tensor(device_words))
        assert [(f.shape, f.dtype, f.device) for f in fake] == [(r.shape, r.dtype, r.device) for r in eager]
        torch._dynamo.reset()
        compiled = torch.compile(call, fullgraph=True, backend="aot_eager")(device_words)
        assert all(torch.equal(a, b) for a, b in zip(compiled, eager, strict=True))
        stream = torch.cuda.Stream(dev)
        stream.wait_stream(torch.cuda.default_stream(dev))
        with torch.cuda.stream(stream):
            call(device_words)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream), no_host_waits():
            captured = call(device_words)
        # the parts of the goals follow the rows that a replay reads, their keys and the relations' counts do not move
        device_words.copy_(to_device(words[::-1].copy(), dev))
        with no_host_waits():
            graph.replay()
        torch.cuda.synchronize()
        changed = encoder.encode(words[::-1].copy(), ids, capacities=capacities, **given)
        same_batch(changed, encoding.DeviceFlatBatch.from_arrays(encoder, captured))
        assert not np.array_equal(changed.entity_role, expected.entity_role)
        del graph
    finally:
        rt.unregister(handle)


@pytest.mark.needs_gil
def test_opcheck_of_the_op_with_goal_nodes(rows_of):  # noqa: F811
    dev = gpu()
    rows = rows_of("gripper__prob05")
    encoder = encoding.FlatRelationEncoder(rows.table, targets=("goal",))
    words = np.asarray(rows.table.tasks[0].encode(rows.states))
    capacities = exact_capacities(encoder.encode(words))
    handle = rt.register(encoder)
    try:
        torch.library.opcheck(torch.ops.mymyr.encode_flat.default, (
            handle, to_device(words, dev), *[None] * 16, *(capacities[u] for u in ("graphs", "entities", "args")),
            capacities["targets"], 0))
    finally:
        rt.unregister(handle)


def first(masks, live):
    """The masks of the first ``live`` rows with their constant literals."""
    part = [x[:live] for x in masks]
    return type(masks)(*part, *[None] * (4 - len(part)), masks.unsatisfiable[:live],
                       constants=None if masks.constants is None else masks.constants[:live])


@pytest.mark.needs_gil
@pytest.mark.parametrize("form", ["every-target", "open-goals"])
def test_the_call_of_the_signature_equals_the_host(rows_of, form):  # noqa: F811
    """mymyr::encode_flat_v2: the operands of ``encode`` in the encoder's logical order, then the live rows."""
    from mymyr.encoding import _call

    rows = rows_of("gripper__prob05")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    (words, _, given), (device_words, _, device_given) = tables_of(rows, encoder, "goals", "subgoals", "actions")
    assert given["goals"].constants is not None or given["subgoals"].constants is not None
    need = exact_capacities(encoder.encode(words, **given))
    capacities = {unit: size + 3 * (unit != "graphs") for unit, size in need.items()}
    sizes = list(_call.capacities_of(encoder, capacities))
    handle = rt.register(encoder)
    try:
        for live in (len(words), 3, 0):
            masks = {key: first(value, live) for key, value in given.items() if key != "actions"}
            host = encoder.encode(words[:live], actions=rl.expand(rows.table, words[:live]), **masks)
            count = torch.tensor([live], device=gpu())
            slots = _call.operands(encoder, device_words, live=count, **device_given)
            out = torch.ops.mymyr.encode_flat_v2(handle, slots, sizes)
            batch = encoding.DeviceFlatBatch.from_call(encoder, out, sizes[0], count).as_dict("numpy")
            for name, value in host.as_dict().items():
                if np.ndim(value):
                    assert np.ascontiguousarray(batch[name]).tobytes() == np.ascontiguousarray(value).tobytes(), name
    finally:
        rt.unregister(handle)


# ------------------------------------------------------------------------------------------------ rows in parts


def slices(rows, sizes):
    """The rows in consecutive parts of these sizes."""
    begin = 0
    for size in sizes:
        part = Rows.__new__(Rows)
        part.table = rows.table
        for name in ("states", "task_ids", "goals", "layers", "steps"):
            setattr(part, name, getattr(rows, name)[begin: begin + size])
        begin += size
        yield part


@pytest.mark.parametrize("form", ["every-target", "open-goals", "undivided", "relation-major"])
def test_device_collations_equal_one_encode(rows_of, form):  # noqa: F811
    for name in ("blocks__probBLOCKS-8-0", "philosophers__p03-phil4"):
        rows = rows_of(name)
        encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
        (words, ids, given), _ = tables_of(rows, encoder, "goals", "subgoals")
        host = encoder.encode(words, ids, **given)
        n = len(words)
        batches = []
        for part in slices(rows, (2, 0, n - 7, 5)):
            _, (part_words, part_ids, part_given) = tables_of(part, encoder, "goals", "subgoals")
            batches.append(encoder.encode(part_words, part_ids, **part_given))
        same_batch(host, encoding.collate(batches))
        plan = encoding.DeviceCollator(batches)
        capacities = exact_capacities(host, 2)
        same_batch(encoder.encode(words, ids, capacities=capacities, **given), plan.encode(capacities=capacities))


@pytest.mark.parametrize("form", ["every-target", "open-goals", "undivided", "relation-major"])
@pytest.mark.parametrize("history", [False, True])
def test_device_streams_equal_one_encode(rows_of, form, history):  # noqa: F811
    for name in ("gripper__prob05", "philosophers__p03-phil4"):
        rows = rows_of(name)
        options = dict(FORMS[form])
        for kinds in options.keys() & {"nodes", "targets"}:
            options[kinds] = tuple(kind for kind in options[kinds] if "subgoal" not in kind)
        encoder = encoding.FlatRelationEncoder(rows.table, history=history, **options)
        names = ("goals", "history") if history else ("goals",)
        (words, ids, given), _ = tables_of(rows, encoder, *names)
        host = encoder.encode(words, ids, **given)
        n = len(words)
        capacities = {**exact_capacities(host, 2), "graphs": n + 2}
        goals, steps = given["goals"], given.get("history")
        ring = encoder.device_stream(
            n + 2, goals=True, derived_goals=len(tuple(goals)) > 2,
            constant_literals=0 if goals.constants is None else goals.constants.shape[1],
            **({"history": steps[0].shape[1], "history_derived": steps[1] is not None} if history else {}))
        for _ in range(2):
            for part in slices(rows, (3, n - 3)):
                _, (part_words, part_ids, part_given) = tables_of(part, encoder, *names)
                ring.append(part_words, part_ids, **part_given)
            same_batch(host, ring.flush(capacities=capacities))


@pytest.mark.parametrize("capacity", [False, True])
@pytest.mark.parametrize("nodes", [("object", "goal", "action"), ("object", "goal")], ids=["actions", "bare-actions"])
def test_device_suites_equal_the_encoders_of_their_domains(rows_of, nodes, capacity):  # noqa: F811
    dev = gpu()
    names = ["blocks__probBLOCKS-8-0", "gripper__prob05", "philosophers__p03-phil4"]
    suite = rl.TaskSuite([rows_of(name).table for name in names])
    encoder = encoding.SuiteEncoder(suite, targets=("goal_unsatisfied",), nodes=nodes)
    chosen = [(d, state) for d, name in enumerate(names) for state in rows_of(name).states[:4]]
    chosen = [chosen[i] for i in np.random.default_rng(3).permutation(len(chosen))]
    ids = np.array([d for d, _ in chosen], np.int32)
    words = np.zeros((len(chosen), suite.words), np.uint64)
    for row, (d, state) in enumerate(chosen):
        own = np.asarray(suite.tables[d].tasks[0].encode([state]))
        words[row, : own.shape[1]] = own[0]
    host = encoder.encode(words, ids, actions=True)
    capacities = {d: {**exact_capacities(host.batches[d]), "graphs": len(ids)} for d in range(len(names))}
    batch = encoder.encode(to_device(words, dev), to_device(ids, dev), actions=True,
                           **({"capacities": capacities} if capacity else {}))
    for d in range(len(names)):
        if not capacity:
            same_batch(host.batches[d], batch.batches[d])
            continue
        assert not batch.batches[d].sizes["overflow"]
        for name in ("entity_role", "entity_ref", "relation_args", "target_entity", "target_group"):
            assert np.array_equal(getattr(batch.batches[d], name).cpu().numpy(), getattr(host.batches[d], name)), name


# ------------------------------------------------------------------------------------------------ environments


@pytest.mark.parametrize("form", ["default-targets", "bare-actions"])
def test_observations_of_captured_steps_equal_the_cpu_environment(rows_of, form):  # noqa: F811
    """Goal nodes in the observations of an environment with goals of its own, with their actions as nodes and as bare
    tuples, whose capacities leave the actions no entities to count."""
    dev = gpu()
    table = rows_of("blocks__probBLOCKS-8-0").table
    options = dict(targets=("goal", "action")) if form == "default-targets" else dict(
        nodes=("object", "goal"), targets=("goal_unsatisfied",))
    encoder = encoding.FlatRelationEncoder(table, **options)
    n, steps = 8, 5
    capacities = dict(entities=n * (64 if form == "default-targets" else 17), args=n * 512, targets=n * 64)
    common = dict(seed=3, observation=encoder, obs_actions=True, obs_capacities=capacities, max_steps=4)
    device_env, cpu_env = rt.BatchedEnv(table, n, device=dev, **common), rt.BatchedEnv(table, n, **common)
    graph = device_env.capture(steps)
    for _ in range(2):
        out = graph.replay()
        for k in range(steps):
            want = cpu_env.step()
            assert torch.equal(out.states[k].cpu(), want.states)
            same_batch(want.obs, out.obs[k])
            assert not want.obs.sizes["overflow"] and want.obs.sizes == out.obs[k].sizes
            for field in ("parent", "schema", "binding", "offsets"):
                assert torch.equal(getattr(out.obs_actions[k], field).cpu(), getattr(want.actions, field))
    device_env.check_errors()
