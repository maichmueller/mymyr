"""Goals split by the previous state on the device: every form equals the host encoder bit for bit, exact, with
capacities, through the torch operators (eager, on fake tensors, compiled and replayed from a CUDA graph), from
collations and suites, as the Simple graph and through the JAX target. test_encoding_previous.py compares the host with
a reference.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_previous_device.py
"""

import random

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import cuda_graph, no_host_waits
from test_encoding_cuda import device_masks, exact_capacities, gpu, same_batch, to_device
from test_encoding_goal_nodes import TASKS
from test_encoding_previous import (
    CALL_FORMS,
    FORMS,
    FOUR,
    MESSAGE,
    beacons,
    check_jax,
    check_jax_derived,
    derived_of,
    extended,
    pairs_of,
    rows_of,  # noqa: F401
    words_of,
)

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")

needs_pddl = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")


def tables_of(rows, encoder, *names):
    """The words of the rows and their task ids, and the host and device forms of their inputs, previous states among
    them."""
    dev = gpu()
    ids = np.asarray(rows.task_ids, np.int32)
    words = words_of(rows, rows.states)
    host = rows.inputs(encoder, *(name for name in names if name != "actions"))
    host["previous"] = words_of(rows, rows.previous)
    on_device = {}
    for key, value in host.items():
        if key == "previous":
            on_device[key] = to_device(value, dev)
        elif key == "history":
            on_device[key] = tuple(None if x is None else to_device(np.asarray(x), dev) for x in value)
        else:
            on_device[key] = device_masks(value, dev)
    device_words, device_ids = to_device(words, dev), to_device(ids, dev)
    if "actions" in names:
        host["actions"] = rl.expand(rows.table, words, ids)
        on_device["actions"] = rl.expand(rows.table, device_words, device_ids, framework="torch")
    return (words, ids, host), (device_words, device_ids, on_device)


def check(encoder, rows, *names):
    """The exact batch of the rows and the batch at its exact, larger and too small capacities, as on the host."""
    (words, ids, given), (device_words, device_ids, device_given) = tables_of(rows, encoder, *names)
    exact = encoder.encode(words, ids, **given)
    same_batch(exact, encoder.encode(device_words, device_ids, **device_given))
    need = exact_capacities(exact)
    short = dict(need, args=need["args"] - 1)
    for capacities in (need, {unit: size + 5 for unit, size in need.items()}, short):
        host = encoder.encode(words, ids, capacities=capacities, **given)
        batch = encoder.encode(device_words, device_ids, capacities=capacities, **device_given)
        same_batch(host, batch)
        assert batch.sizes == host.sizes and host.sizes["overflow"] == (capacities is short)
    return exact


# ------------------------------------------------------------------------------------------------ CPU == GPU


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", FORMS)
def test_every_form_equals_the_host(rows_of, name, form):  # noqa: F811
    encoder = encoding.FlatRelationEncoder(rows_of(name).table, max_goal_level=2, **FORMS[form])
    for names in ((), ("goals",), ("goals", "subgoals", "actions")):
        check(encoder, rows_of(name), *names)


@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_repeated_literals_and_histories_equal_the_host(rows_of, policy, layout):  # noqa: F811
    for name in TASKS[:3]:
        encoder = encoding.FlatRelationEncoder(
            rows_of(name).table, max_goal_level=2, repeated_literals=policy, history=True, layout=layout,
            goal_derivations=FOUR, targets=("goal", "subgoal_added_satisfied", "history"))
        check(encoder, rows_of(name), "goals", "subgoals", "history", "actions")


@needs_pddl
@pytest.mark.parametrize("form", FORMS)
def test_derived_literals_equal_the_host(form):
    """The axioms of both states evaluated on the device, or the derived words given for one of them or both."""
    rows = beacons()
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    exact = check(encoder, rows)
    check(encoder, rows, "goals", "subgoals")
    _, (words, ids, given) = tables_of(rows, encoder)
    derived, before = (to_device(derived_of(rows, states), gpu()) for states in (rows.states, rows.previous))
    for more in ({"derived": derived}, {"previous_derived": before}, {"derived": derived, "previous_derived": before}):
        same_batch(exact, encoder.encode(words, ids, **given, **more))
        capacities = exact_capacities(exact)
        with no_host_waits():
            batch = encoder.encode(words, ids, capacities=capacities, **given, **more)
        same_batch(exact, batch)


@pytest.mark.parametrize("outputs", [("simple",), ("relations", "simple")])
def test_the_simple_graph_equals_the_host(rows_of, outputs):  # noqa: F811
    rows = rows_of("gripper__prob05")
    for form in ("four-parts", "added-beside-divided"):
        encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=1, outputs=outputs, **FORMS[form])
        words, previous = words_of(rows, rows.states), words_of(rows, rows.previous)
        host = encoder.encode(words, previous=previous)
        same_batch(host, encoder.encode(to_device(words, gpu()), previous=to_device(previous, gpu())))


def test_shared_statics_beside_the_parts_equal_the_host(rows_of):  # noqa: F811
    rows = rows_of("logistics00__probLOGISTICS-6-1")
    encoder = encoding.FlatRelationEncoder(rows.table, statics="shared", **FORMS["added-targets"])
    (words, ids, given), (device_words, device_ids, device_given) = tables_of(rows, encoder, "goals", "actions")
    same_batch(encoder.encode(words, ids, **given), encoder.encode(device_words, device_ids, **device_given))


def test_a_definition_that_extends_a_preset_equals_the_host(rows_of):  # noqa: F811
    rows = rows_of("blocks__probBLOCKS-8-0")
    spec = extended(dict(goal_derivations=FOUR, targets=("goal", "action"), max_goal_level=1))
    encoder = encoding.FlatRelationEncoder(rows.table, spec=spec)
    (words, ids, given), (device_words, device_ids, device_given) = tables_of(rows, encoder, "actions")
    pairs = pairs_of(rows)
    device_pairs = {"pairs": tuple(to_device(a, gpu()) for a in pairs["pairs"])}
    host = encoder.encode(words, ids, inputs=pairs, **given)
    same_batch(host, encoder.encode(device_words, device_ids, inputs=device_pairs, **device_given))
    capacities = exact_capacities(host)
    batch = encoder.encode(device_words, device_ids, inputs=device_pairs, capacities=capacities, **device_given)
    same_batch(encoder.encode(words, ids, inputs=pairs, capacities=capacities, **given), batch)


def test_the_previous_states_are_checked(rows_of):  # noqa: F811
    rows = rows_of("gripper__prob05")
    encoder = encoding.FlatRelationEncoder(rows.table, targets=("goal_added_satisfied",))
    words = to_device(words_of(rows, rows.states), gpu())
    with pytest.raises(ValueError, match=MESSAGE):
        encoder.encode(words)
    with pytest.raises(ValueError, match="'previous' has"):
        encoder.encode(words, previous=words[1:])
    with pytest.raises(ValueError, match="'previous' is on cpu"):
        encoder.encode(words, previous=words.cpu())
    plain = encoding.FlatRelationEncoder(rows.table, targets=("goal",))
    with pytest.raises(ValueError, match="previous states are given, but no part of the goals"):
        plain.encode(words, previous=words)
    # a bit that the instance has no atom for makes the row invalid
    host = encoder.encode(words.cpu(), previous=words.cpu())
    bad = words.clone()
    bad[1, -1] |= 1 << 62
    slots = int(rl.as_table(rows.table).atom_metadata()["atom_pred"].shape[0])
    assert slots % 64 <= 62
    batch = encoder.encode(words, previous=bad, capacities=exact_capacities(host))
    assert batch.sizes["invalid_input"]
    with pytest.raises(ValueError, match="previous state"):
        encoder.encode(words, previous=bad)
    empty = encoder.encode(words[:0], previous=words[:0])
    assert empty.num_graphs == 0


# ------------------------------------------------------------------------------------------------ the operators


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("form", CALL_FORMS)
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
def test_the_op_equals_the_host_compiled_on_fakes_and_captured(rows_of, form):  # noqa: F811
    from torch._subclasses.fake_tensor import FakeTensorMode

    dev = gpu()
    rows = rows_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    (words, ids, given), (device_words, device_ids, device_given) = tables_of(rows, encoder)
    previous, device_previous = given["previous"], device_given["previous"]
    capacities = {unit: size + 9 for unit, size in exact_capacities(encoder.encode(words, ids, **given)).items()}
    expected = encoder.encode(words, ids, capacities=capacities, **given)
    sizes = [capacities[unit] for unit in ("graphs", "entities", "args", "targets")]
    handle = rt.register(encoder)

    def call(states, before):
        return torch.ops.mymyr.encode_flat(handle, states, device_ids, *[None] * 15, *sizes, 0, previous=before)

    try:
        eager = call(device_words, device_previous)
        same_batch(expected, encoding.DeviceFlatBatch.from_arrays(encoder, eager))
        with FakeTensorMode(allow_non_fake_inputs=True) as mode:
            fake = call(mode.from_tensor(device_words), mode.from_tensor(device_previous))
        assert [(f.shape, f.dtype, f.device) for f in fake] == [(r.shape, r.dtype, r.device) for r in eager]
        torch._dynamo.reset()
        compiled = torch.compile(call, fullgraph=True, backend="aot_eager")(device_words, device_previous)
        assert all(torch.equal(a, b) for a, b in zip(compiled, eager, strict=True))
        stream = torch.cuda.Stream(dev)
        stream.wait_stream(torch.cuda.default_stream(dev))
        with torch.cuda.stream(stream):
            call(device_words, device_previous)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream), no_host_waits():
            captured = call(device_words, device_previous)
        # a replay reads the previous states of its time
        device_previous.copy_(to_device(previous[::-1].copy(), dev))
        with no_host_waits():
            graph.replay()
        torch.cuda.synchronize()
        changed = encoder.encode(words, ids, capacities=capacities, previous=previous[::-1].copy())
        same_batch(changed, encoding.DeviceFlatBatch.from_arrays(encoder, captured))
        assert not np.array_equal(changed.relation_counts, expected.relation_counts)
        del graph
        with pytest.raises(ValueError, match=MESSAGE):
            call(device_words, None)
    finally:
        rt.unregister(handle)
        torch._dynamo.reset()


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_opcheck_of_the_op_with_previous_states(rows_of):  # noqa: F811
    dev = gpu()
    rows = rows_of("gripper__prob05")
    encoder = encoding.FlatRelationEncoder(rows.table, targets=("goal_added_satisfied",))
    words, previous = words_of(rows, rows.states), words_of(rows, rows.previous)
    capacities = exact_capacities(encoder.encode(words, previous=previous))
    handle = rt.register(encoder)
    try:
        torch.library.opcheck(torch.ops.mymyr.encode_flat.default, (
            handle, to_device(words, dev), *[None] * 16, *(capacities[u] for u in ("graphs", "entities", "args")),
            capacities["targets"], 0), {"previous": to_device(previous, dev)})
    finally:
        rt.unregister(handle)


@pytest.mark.needs_gil
@pytest.mark.parametrize("form", CALL_FORMS)
def test_the_call_of_the_signature_equals_the_host(rows_of, form):  # noqa: F811
    """mymyr::encode_flat_v2 with the previous states among its operands, also of a prefix of live rows."""
    from mymyr.encoding import _call

    rows = rows_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    (words, _, given), (device_words, _, device_given) = tables_of(rows, encoder)
    need = exact_capacities(encoder.encode(words, **given))
    sizes = list(_call.capacities_of(encoder, need))
    handle = rt.register(encoder)
    try:
        for live in (len(words), 3, 0):
            host = encoder.encode(words[:live], previous=given["previous"][:live])
            count = torch.tensor([live], device=gpu())
            slots = _call.operands(encoder, device_words, live=count, previous=device_given["previous"])
            out = torch.ops.mymyr.encode_flat_v2(handle, slots, sizes)
            batch = encoding.DeviceFlatBatch.from_call(encoder, out, sizes[0], count).as_dict("numpy")
            for name, value in host.as_dict().items():
                if np.ndim(value):
                    assert np.ascontiguousarray(batch[name]).tobytes() == np.ascontiguousarray(value).tobytes(), name
    finally:
        rt.unregister(handle)


# ------------------------------------------------------------------------------------------------ rows in parts


@pytest.mark.parametrize("form", ["four-parts", "relation-major-omit"])
def test_device_collations_equal_one_encode(rows_of, form):  # noqa: F811
    rows = rows_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    (words, ids, given), _ = tables_of(rows, encoder, "goals", "subgoals")
    batches = []
    for chosen in (slice(0, 2), slice(2, 2), slice(2, None)):
        _, (part_words, part_ids, part_given) = tables_of(rows.part(chosen), encoder, "goals", "subgoals")
        batches.append(encoder.encode(part_words, part_ids, **part_given))
    same_batch(encoder.encode(words, ids, **given), encoding.collate(batches))


@needs_pddl
@pytest.mark.parametrize("capacity", [False, True])
def test_device_suites_give_each_domain_its_previous_states(rows_of, capacity):  # noqa: F811
    dev = gpu()
    parts = [rows_of("blocks__probBLOCKS-8-0"), beacons(), rows_of("philosophers__p03-phil4")]
    suite = rl.TaskSuite([part.table for part in parts])
    encoder = encoding.SuiteEncoder(suite, goal_derivations=("satisfied", "unsatisfied", "added_satisfied"),
                                    targets=("goal_added_satisfied", "goal_kept_unsatisfied"))
    first = np.cumsum([0, *(len(part.table) for part in parts)])
    chosen = [(d, k) for d, part in enumerate(parts) for k in range(min(9, len(part.states)))]
    random.Random(3).shuffle(chosen)
    ids = np.array([first[d] + parts[d].task_ids[k] for d, k in chosen], np.int32)
    words, previous = (np.zeros((len(chosen), suite.words), np.uint64) for _ in range(2))
    for row, (d, k) in enumerate(chosen):
        words[row, : parts[d].table.words] = words_of(parts[d], parts[d].states)[k]
        previous[row, : parts[d].table.words] = words_of(parts[d], parts[d].previous)[k]
    host = encoder.encode(words, ids, actions=True, previous=previous)
    capacities = {d: {**exact_capacities(host.batches[d]), "graphs": len(ids)} for d in range(len(parts))}
    call = lambda: encoder.encode(to_device(words, dev), to_device(ids, dev), actions=True,  # noqa: E731
                                  previous=to_device(previous, dev), **({"capacities": capacities} if capacity else {}))
    batch = call()
    for d in range(len(parts)):
        if not capacity:
            same_batch(host.batches[d], batch.batches[d])
            continue
        assert not batch.batches[d].sizes["overflow"]
        for name in ("entity_role", "entity_ref", "relation_args", "target_entity", "target_group"):
            assert np.array_equal(getattr(batch.batches[d], name).cpu().numpy(), getattr(host.batches[d], name)), name
    with pytest.raises(ValueError, match=MESSAGE):
        encoder.encode(to_device(words, dev), to_device(ids, dev), **({"capacities": capacities} if capacity else {}))


@needs_pddl
@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("form", ["four-parts", "relation-major-omit", "added-targets"])
def test_a_device_ring_keeps_the_previous_state_of_each_row(form, derived):
    """A ring that wraps, appended and flushed eagerly and from a CUDA graph, gives the host's encode of its rows."""
    dev = gpu()
    rows = beacons()
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=1, **FORMS[form])
    words, before, ids = words_of(rows, rows.states), words_of(rows, rows.previous), np.asarray(rows.task_ids, np.int32)
    given = {"derived": derived_of(rows, rows.states), "previous_derived": derived_of(rows, rows.previous)}
    given = given if derived else {}
    n = len(ids)
    want = encoder.encode(words, ids, previous=before, **given)
    capacities = {**{unit: size + 7 for unit, size in exact_capacities(want).items()}, "graphs": n + 3}
    stream = torch.cuda.Stream(dev)
    with torch.cuda.stream(stream):
        ring = encoder.device_stream(n + 3, derived=derived)
        on_device = {"states": words, "task_ids": ids, "previous": before, **given}
        on_device = {name: to_device(x, dev) for name, x in on_device.items()}

        def fill():
            for part in (slice(0, 2), slice(2, None)):
                ring.append(**{name: x[part] for name, x in on_device.items()})
            return ring.flush(capacities=capacities)

        for _ in range(3):
            same_batch(want, fill())
        with pytest.raises(ValueError, match=MESSAGE):
            ring.append(on_device["states"], on_device["task_ids"], derived=on_device.get("derived"))
        if derived:
            with pytest.raises(ValueError, match="previous_derived|derived words of the previous"):
                ring.append(on_device["states"], on_device["task_ids"], derived=on_device["derived"],
                            previous=on_device["previous"])
        assert len(ring) == 0
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream), no_host_waits():
            captured = fill()
        order = np.arange(n)[::-1].copy()  # a replay takes the rows, and what was before them, of its time
        for name, x in (("states", words), ("task_ids", ids), ("previous", before), *given.items()):
            on_device[name].copy_(to_device(x[order], dev))
        with no_host_waits():
            graph.replay()
        stream.synchronize()
        changed = encoder.encode(words[order], ids[order], previous=before[order],
                                 **{name: x[order] for name, x in given.items()})
        same_batch(changed, captured)
        del graph
    with pytest.raises(ValueError, match="previous"):
        encoding.FlatRelationEncoder(rows.table).device_stream(4).append(
            on_device["states"][:1], on_device["task_ids"][:1], previous=on_device["previous"][:1])


@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("names", [("goals",), ("goals", "subgoals"), ("history",)], ids="-".join)
@pytest.mark.parametrize("reads", [False, True], ids=["default", "four-parts"])
def test_a_device_ring_keeps_goals_layers_and_steps(rows_of, layout, names, reads):  # noqa: F811
    """The goals, subgoal layers (with their constant literals) and history steps of the rows of a ring that wraps, for
    an encoder without actions, with and without previous states."""
    rows = rows_of("gripper__prob05")
    steps = "history" in names
    encoder = encoding.FlatRelationEncoder(
        rows.table, layout=layout, include_actions=False, history=steps, max_goal_level=0 if steps else 2,
        targets=("goal",), **(dict(goal_derivations=FOUR) if reads else {}))
    (words, ids, given), (device_words, device_ids, device_given) = tables_of(rows, encoder, *names)
    if not reads:
        del given["previous"], device_given["previous"]
    want = encoder.encode(words, ids, **given)
    n, options = len(ids), {}
    if steps:
        options["history"] = given["history"][0].shape[1]
    else:
        options.update({name: True for name in names},
                       constant_literals=max(given[name].constants.shape[1] for name in names))
    ring = encoder.device_stream(n + 2, **options)
    capacities = {**{unit: size + 3 for unit, size in exact_capacities(want).items()}, "graphs": n + 2}
    for _ in range(3):
        ring.append(device_words, device_ids, **device_given)
        same_batch(want, ring.flush(capacities=capacities))


# ------------------------------------------------------------------------------------------------ JAX


def needs_jax_gpu():
    jax = pytest.importorskip("jax")
    from mymyr._core import _encoding_jax

    try:
        devices = jax.devices("gpu")
    except RuntimeError:
        devices = []
    if not devices or not _encoding_jax.has_cuda():
        pytest.skip("JAX sees no GPU")


@pytest.mark.parametrize("form", CALL_FORMS)
def test_the_jax_target_equals_the_host(rows_of, form):  # noqa: F811
    needs_jax_gpu()
    check_jax(rows_of("blocks__probBLOCKS-8-0"), form, "cuda")


@needs_pddl
def test_the_jax_target_evaluates_or_takes_the_derived_words_of_both_states():
    needs_jax_gpu()
    check_jax_derived("cuda")
