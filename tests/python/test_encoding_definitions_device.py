"""Definitions with node sets on the device and in the framework targets: random ones, with conjunctions of masks,
several nodes per relation, targets, row goals with literals of fixed truth, item masks and actions, equal the host bit
for bit: exact, with capacities, through mymyr::encode_flat_v2 (eager, on fake tensors, compiled and replayed from a
CUDA graph), from device streams, collations and suites, and through the JAX target. test_encoding_definitions.py compares
the host with a second implementation.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_definitions_device.py
"""

import numpy as np
import pytest

from mymyr import encoding, rl
from mymyr.encoding import FlatRelationEncoder, _call

from conftest import cuda_graph, no_host_waits, text_task
import definition_reference as reference
from test_encoding_cuda import device_masks, gpu, same_batch, to_device
from test_encoding_definitions import (definition_of, larger, larger_of, moved, needed, rows_of_open_goals, same_room,
                                       several_nodes, short_of, tuples_of_actions, two_rooms)

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")


def on(call, dev, first=0, last=None):
    """The arguments of `encode` for some rows of a call on `dev`; the actions are expanded there."""
    given = call.arguments(first, last)
    actions = given.pop("actions", None)
    out = moved(given, lambda x: to_device(x, dev))
    if actions is not None:
        out["actions"] = rl.expand(reference.table(), out["states"], out["task_ids"], framework="torch")
    return out


# ------------------------------------------------------------------------------------------------ CPU == GPU


@pytest.mark.parametrize("seed", range(6))
def test_random_definitions_equal_the_host(seed):
    """The exact batch, and the batch at its exact, larger and too small capacities; those of no rows, too."""
    dev = gpu()
    for k in range(6):
        rng, _, encoder = definition_of(20000 + 100 * seed + k)
        for graphs in (5, 0):
            call = reference.random_call(rng, _, encoder, graphs)
            given, device_given = call.arguments(), on(call, dev)
            exact = encoder.encode(**given)
            same_batch(exact, encoder.encode(**device_given))
            need = needed(exact)
            short = list(short_of(need))
            nothing = {unit: dict.fromkeys(size, 0) if unit == "collections" else 0 for unit, size in need.items()}
            for capacities in (need, larger(need), *short, {**nothing, "graphs": graphs}):
                host = encoder.encode(capacities=capacities, **given)
                with no_host_waits(first=True):
                    batch = encoder.encode(capacities=capacities, **device_given)
                same_batch(host, batch)
                assert batch.sizes == host.sizes
                assert host.sizes["overflow"] or capacities not in short


def test_many_rows_equal_the_host():
    """More rows than one launch gives lanes of one block, with one and with many rows alive."""
    dev = gpu()
    for seed in (20900, 20901, 20902, 20903):
        rng, definition, encoder = definition_of(seed)
        call = reference.random_call(rng, definition, encoder, 400)
        same_batch(call.encode(), encoder.encode(**on(call, dev)))


@pytest.mark.parametrize("name", ["two_rooms", "blocks__probBLOCKS-8-0", "logistics00__probLOGISTICS-6-1"])
def test_relations_over_nodes_of_facts_goals_and_actions_equal_the_host(name):
    from conftest import walk

    dev = gpu()
    task = two_rooms() if name == "two_rooms" else text_task(name)
    words = np.asarray(task.encode(walk(task, steps=6, walks=2)))
    for layout in ("graph", "relation"):
        encoder = FlatRelationEncoder(task, spec=several_nodes(), layout=layout)
        host = encoder.encode(words, actions=True)
        same_batch(host, encoder.encode(to_device(words, dev), actions=True))
        capacities = needed(host)
        batch = encoder.encode(to_device(words, dev), actions=True, capacities=capacities)
        same_batch(encoder.encode(words, actions=True, capacities=capacities), batch)
        bounds = encoder.capacity_bounds(rl.as_table(task), len(words))
        assert not encoder.encode(to_device(words, dev), actions=True, capacities=bounds).sizes["overflow"]


@pytest.mark.parametrize("options", [None, {"targets": ("goal",)}])
def test_a_definition_that_reads_only_actions_beside_its_preset_equals_the_host(options):
    given, encoder = tuples_of_actions(options)
    device_given = moved(given, lambda x: to_device(x, gpu()))
    host = encoder.encode(actions=True, **given)
    assert host.relation("does_go").counts().tolist() == [1, 0]
    same_batch(host, encoder.encode(actions=True, **device_given))
    same_batch(host, encoder.encode(actions=True, capacities=needed(host), **device_given))


def test_rows_that_the_device_does_not_encode_are_refused():
    """Definitions whose rows refer to each other, and the forms of rows that the host alone takes."""
    dev = gpu()
    task = two_rooms()
    words = to_device(np.asarray(task.encode([task.initial_state])), dev)
    count, place = (torch.tensor(x, dtype=torch.int32, device=dev) for x in ([1], [[0]]))

    def linked(declare):
        spec = encoding.EncodingSpec()
        declare(spec, spec.input.rows("log"))
        return FlatRelationEncoder(task, spec=spec)

    def named(spec, log):
        entry = spec.entities("entry", log)
        spec.relation("before", log, entry[log.item] + entry[log.ref("before", log)])

    def held(spec, log):
        now = log.states("state").facts("free", arity=1)
        spec.relation("free", now, now.objects)

    def left(spec, log):
        gone = spec.state.facts("free", arity=1).false_in(spec.actions.after)
        spec.relation("taken", gone, gone.objects)

    for declare, inputs in ((named, {"log": {"count": count, "before": place}}),
                            (held, {"log": {"count": count, "state": words[:, None]}}), (left, {})):
        encoder = linked(declare)
        capacities = {"graphs": 1, "entities": 64, "args": 64}
        if encoder.schema.spec.nodes:
            capacities["collections"] = dict.fromkeys(encoder.schema.spec.nodes, 4)
        for room in ({}, {"capacities": capacities}):
            with pytest.raises(ValueError, match="mymyr: .* the device does not encode this definition"):
                encoder.encode(words, inputs=inputs, actions=encoder.reads_actions or None, **room)
        with pytest.raises(ValueError, match="mymyr: .* the device does not encode this definition"):
            encoder.device_stream(2, **({"input_shapes": {"log": 1}} if inputs else {"actions": 8}))

    def plain(spec, log):
        spec.entities("entry", log, fields={"at": log.field("at")})

    encoder = linked(plain)
    ring = encoding.RowRing(count, count - 1, count, at=place)
    ragged = {"offsets": torch.tensor([0, 1], dtype=torch.int32, device=dev), "at": place[0]}
    for value in (ring, ragged):
        with pytest.raises(ValueError, match="mymyr: .* the input 'log' .* the device does not encode"):
            encoder.encode(words, inputs={"log": value})


# ------------------------------------------------------------------------------------------------ the operator


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
def test_the_operator_equals_the_host_on_fakes_compiled_and_captured(seed):
    """The operands of `encode` in the order of the signature, the constant literals of goals and layers among them, and
    a prefix of live rows. A replay reads other rows, goals and items: the nodes and their counts change with them."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    dev = gpu()
    rng, definition, encoder = definition_of(21000 + seed)
    calls = [reference.random_call(rng, definition, encoder, 6) for _ in range(2)]
    given = same_room([call.arguments() for call in calls])
    device_given = moved(given[0], lambda x: to_device(x, dev))
    capacities = larger(larger_of(*(needed(call.encode()) for call in calls)), 3)
    capacities["graphs"] = 6
    live = torch.tensor([6], device=dev)
    slots = _call.operands(encoder, device_given.pop("states"), device_given.pop("task_ids"), live=live, **device_given)
    sizes = list(_call.capacities_of(encoder, capacities))
    handle = rt.register(encoder)

    def check(out, x, rows):
        x = {name: value if name == "actions" else moved(value, lambda x: x[:rows]) for name, value in x.items()}
        if "actions" in x:
            x["actions"] = rl.expand(reference.table(), x["states"], x["task_ids"])
        batch = encoding.DeviceFlatBatch.from_call(encoder, out, 6, live).as_dict("numpy")
        for name, value in encoder.encode(**x).as_dict().items():
            if np.ndim(value):
                assert np.ascontiguousarray(batch[name]).tobytes() == np.ascontiguousarray(value).tobytes(), name

    try:
        call = lambda ops: torch.ops.mymyr.encode_flat_v2(handle, ops, sizes)  # noqa: E731
        eager = call(slots)
        check(eager, given[0], 6)
        with FakeTensorMode(allow_non_fake_inputs=True) as mode:
            fake = call([None if x is None else mode.from_tensor(x) for x in slots])
        assert [(f.shape, f.dtype, f.device) for f in fake] == [(r.shape, r.dtype, r.device) for r in eager]
        torch._dynamo.reset()
        compiled = torch.compile(call, fullgraph=True, backend="aot_eager")(slots)
        assert all(torch.equal(a, b) for a, b in zip(compiled, eager, strict=True))
        stream = torch.cuda.Stream(dev)
        stream.wait_stream(torch.cuda.default_stream(dev))
        with torch.cuda.stream(stream):
            call(slots)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream), no_host_waits():
            captured = call(slots)
        other = moved(given[1], lambda x: to_device(x, dev))
        now = _call.operands(encoder, other.pop("states"), other.pop("task_ids"), live=live, **other)
        for slot, x in zip(slots, now):
            if slot is not None and slot is not live:
                slot.copy_(x)
        for rows in (6, 0, 6):
            live.fill_(rows)
            if rows != 6 and "actions" in given[1]:
                continue  # the expansion rows are those of all rows
            with no_host_waits():
                graph.replay()
            torch.cuda.synchronize()
            check(captured, given[1], rows)
        del graph
    finally:
        rt.unregister(handle)
        torch._dynamo.reset()


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
def test_one_graph_and_one_compiled_function_hold_every_number_of_open_goals():
    """The nodes of the open goals come and go, down to none in the whole batch: one captured graph and one compilation
    give the batch of the host for each."""
    from torch._dynamo.testing import CompileCounterWithBackend

    dev = gpu()
    encoder, given, _, capacities = rows_of_open_goals()
    host = [encoder.encode(capacities=capacities, **x) for x in given]
    sizes = list(_call.capacities_of(encoder, capacities))

    def slots_of(given):
        x = moved(given, lambda x: to_device(x, dev))
        return _call.operands(encoder, x.pop("states"), x.pop("task_ids"), **x)

    check = lambda out, want: same_batch(want, encoding.DeviceFlatBatch.from_call(encoder, out, 4))  # noqa: E731
    handle = rt.register(encoder)
    try:
        call = lambda ops: torch.ops.mymyr.encode_flat_v2(handle, ops, sizes)  # noqa: E731
        rows = [slots_of(x) for x in given]
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("aot_eager")
        compiled = torch.compile(call, fullgraph=True, backend=counter)
        for x, want in zip(rows, host):
            check(call(x), want)
            check(compiled(x), want)
        assert counter.frame_count == 1
        slots = [None if x is None else x.clone() for x in rows[0]]
        stream = torch.cuda.Stream(dev)
        stream.wait_stream(torch.cuda.default_stream(dev))
        with torch.cuda.stream(stream):
            call(slots)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream), no_host_waits():
            captured = call(slots)
        for x, want in zip(rows, host):
            for slot, value in zip(slots, x):
                if slot is not None:
                    slot.copy_(value)
            with no_host_waits():
                graph.replay()
            torch.cuda.synchronize()
            check(captured, want)
        del graph
    finally:
        rt.unregister(handle)
        torch._dynamo.reset()


# ------------------------------------------------------------------------------------------------ rows in parts


@pytest.mark.parametrize("seed", range(3))
def test_collations_and_slices_equal_one_encode(seed):
    dev = gpu()
    for k in range(4):
        rng, definition, encoder = definition_of(22000 + 100 * seed + k)
        call = reference.random_call(rng, definition, encoder, 7)
        want = call.encode()
        parts = [encoder.encode(**on(call, dev, a, b)) for a, b in ((0, 2), (2, 2), (2, 3), (3, 7))]
        same_batch(want, encoding.collate(parts))
        capacities = larger(needed(want))
        same_batch(call.encode(capacities=capacities), encoding.DeviceCollator(parts).encode(capacities=capacities))


@pytest.mark.parametrize("seed", range(4))
def test_device_streams_equal_one_encode(seed):
    dev = gpu()
    for k in range(4):
        rng, definition, encoder = definition_of(23000 + 100 * seed + k)
        call = reference.random_call(rng, definition, encoder, 6)
        given = call.arguments()
        options = {name: True for name in ("goals", "subgoals") if name in given}
        constants = [given[name].constants for name in options if given[name].constants is not None]
        options.update(derived_goals=True, derived_subgoals="subgoals" in given,
                       constant_literals=max((c.shape[1] for c in constants), default=0))
        if definition.log is not None:
            options["input_shapes"] = {"log": 4}
        if call.actions:
            options["actions"] = len(given["actions"].schema) + 3
        ring = encoder.device_stream(8, **options)
        capacities = {**larger(needed(call.encode())), "graphs": 8}
        for _ in range(3):
            for part in ((0, 4), (4, 6)):
                ring.append(**on(call, dev, *part))
            same_batch(call.encode(), ring.flush(capacities=capacities))


@pytest.mark.parametrize("capacity", [False, True])
def test_a_suite_equals_the_encoders_of_its_domains(capacity):
    dev = gpu()
    tasks = [two_rooms(), text_task("blocks__probBLOCKS-8-0"), text_task("gripper__prob05")]
    suite = rl.TaskSuite([rl.TaskTable([task]) for task in tasks])
    ids = np.array([2, 0, 1, 0], np.int32)
    words = np.zeros((4, suite.words), np.uint64)
    for row, i in zip(words, ids):
        own = np.asarray(tasks[i].encode([tasks[i].initial_state]))[0]
        row[: len(own)] = own
    encoder = encoding.SuiteEncoder(suite, spec=several_nodes())
    host = encoder.encode(words, ids, actions=True)
    capacities = {d: {**needed(host.batches[d]), "graphs": 4} for d in range(3)}
    batch = encoder.encode(to_device(words, dev), to_device(ids, dev), actions=True,
                           **({"capacities": capacities} if capacity else {}))
    for d in range(3):
        if not capacity:
            same_batch(host.batches[d], batch.batches[d])
            continue
        got, want = batch.batches[d], host.batches[d]
        assert not got.sizes["overflow"]
        for name in ("entity_role", "entity_ref", "relation_args", "target_entity", "target_group"):
            assert np.array_equal(getattr(got, name).cpu().numpy(), getattr(want, name)), name
        for name in want.schema.spec.nodes:
            assert np.array_equal(got.nodes(name).entity.cpu().numpy(), want.nodes(name).entity)
