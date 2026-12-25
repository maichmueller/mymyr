"""The rows of an expansion beside the batch that encodes them: ``batch.action_rows`` of host batches, the bounded
expansion and the definition calls of torch on CPU tensors, and the device ring that holds subgoal layers and expansion
rows with its states.

    env CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python -m pytest tests/python/test_encoding_action_rows.py
"""

import importlib.util

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from mymyr.encoding import _call
from conftest import assert_same, cuda_graph, no_host_waits, text_task, walk
from encoding_options import THREE_GOALS
from test_encoding_action_maps import capacities, gpu, idle_task, rows_of, suite_case, task_of, to_device

OPTIONS = [{}, {"drop_noops": True}, {"witness_pruning": True}]
LABELS = ("parent", "schema", "binding", "offsets", "noop", "index")


def halves(x):
    """uint64 words as uint32 halves."""
    return np.ascontiguousarray(x).view(np.uint32)


def same_rows(rows, want, drop, extent=None):
    """The labels ``rows`` are those of the host expansion ``want``, in arrays of ``extent`` rows, zero past its own."""
    assert isinstance(rows, rl.ActionRows)
    total = int(want.total)
    for name in LABELS:
        got = getattr(rows, name)
        if name in ("noop", "index") and not drop:
            assert got is None, name
            continue
        got, expected = np.asarray(got), np.asarray(getattr(want, name))
        assert got.dtype == expected.dtype, name
        if name == "offsets":
            np.testing.assert_array_equal(got, expected)
            continue
        assert len(got) == (total if extent is None else extent), name
        np.testing.assert_array_equal(got[:total], expected, err_msg=name)
        assert not got[total:].any(), name
    assert np.asarray(rows.status).tolist() == [0] and np.asarray(rows.status).dtype == np.int32


# ------------------------------------------------------------------------------------------------ host batches


@pytest.mark.parametrize("options", OPTIONS, ids=lambda o: "_".join(o) or "all")
@pytest.mark.parametrize("name", ["gripper", "split", "floortile"])
def test_a_host_batch_keeps_the_labels_of_its_expansion(name, options):
    from mymyr.encoding._device_actions import action_capacity

    task = idle_task() if name == "floortile" else task_of(name)
    rows = rows_of(task, steps=6)
    encoder = encoding.FlatRelationEncoder(task, targets=("goal", "action"))
    want, drop = rl.expand(task, rows, **options), "drop_noops" in options
    exact = encoder.encode(rows, actions=True, **options)
    same_rows(exact.action_rows, want, drop)
    caps = capacities(exact)
    bounded = encoder.encode(rows, actions=True, capacities=dict(caps, successors=int(want.generated)), **options)
    same_rows(bounded.action_rows, want, drop, action_capacity(encoder, caps["entities"]))
    # the maps take them without an argument
    found = encoding.action_rows(exact, want)
    for batch in (exact, bounded):
        np.testing.assert_array_equal(encoding.action_rows(batch)[: len(found)], found)
        assert (encoding.action_rows(batch)[len(found):] == -1).all()
        entities = encoding.action_entities(batch)
        np.testing.assert_array_equal(encoding.action_rows(batch, entities=entities),
                                      encoding.action_rows(batch, want, entities))


@pytest.mark.parametrize("framework", ["torch", "jax", "dlpack"])
def test_the_labels_of_a_host_batch_are_in_its_framework(framework):
    if framework != "dlpack":
        pytest.importorskip(framework)
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    want = rl.expand(task, rows, drop_noops=True)
    module = {"torch": "torch", "jax": "jax", "dlpack": "numpy"}[framework]
    given = [rows]
    if framework == "torch":
        given.append(pytest.importorskip("torch").from_numpy(rows.view(np.int64).copy()))
    for states in given:
        batch = encoder.encode(states, actions=True, drop_noops=True, framework=framework)
        same_rows(batch.action_rows, want, True)
        assert {type(x).__module__.split(".")[0].removesuffix("lib")
                for x in batch.action_rows if x is not None} == {module}
        np.testing.assert_array_equal(np.asarray(encoding.action_rows(batch)),
                                      encoding.action_rows(encoder.encode(rows, actions=want), want))


def test_only_a_batch_that_expanded_its_rows_keeps_them():
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    expansion = rl.expand(task, rows)
    caps = capacities(encoder.encode(rows, actions=True))
    given = encoder.encode(rows, actions=expansion, capacities=caps)
    assert given.action_rows is None and encoder.encode(rows).action_rows is None
    with pytest.raises(ValueError, match="the batch keeps no expansion rows"):
        encoding.action_rows(given)
    with pytest.raises(AttributeError):
        given.action_rows = expansion
    # the memory of a batch that is written again is not the one of its rows any more
    batch = encoder.encode(rows, actions=True, capacities=caps)
    kept = batch.action_rows
    again = encoder.encode(rows, actions=expansion, capacities=caps, into=batch)
    assert again is batch and batch.action_rows is None
    same_rows(kept, expansion, False, len(kept.parent))


def test_the_labels_of_an_overflowed_host_batch_tell_it():
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    exact = encoder.encode(rows, actions=True)
    total = int(exact.action_rows.offsets[-1])
    for short in (dict(successors=total - 1), dict(entities=total - 1)):
        batch = encoder.encode(rows, actions=True, capacities={**capacities(exact), **short})
        assert batch.sizes["capacity_overflow"] and batch.action_rows.status.tolist() == [1]
        assert batch.action_rows.offsets[-1] == total
        assert (encoding.action_rows(batch) == -1).all()


def forms_of(rows):
    """The labels of an expansion as a host call takes them: the ActionRows of NumPy, torch and JAX, of 64-bit labels,
    and, for rows without an ``index``, the tuple of their three arrays."""
    yield rows
    yield rows._replace(**{name: getattr(rows, name).astype(np.int64) for name in LABELS
                           if name != "noop" and getattr(rows, name) is not None})
    if rows.index is None:
        yield rows.schema, rows.binding, rows.offsets
        yield [rows.schema, rows.binding, rows.offsets]
    if importlib.util.find_spec("torch"):
        import torch

        yield rl.ActionRows(*(a if a is None else torch.from_numpy(a) for a in rows))
    if importlib.util.find_spec("jax"):
        import jax

        yield rl.ActionRows(*(a if a is None else jax.device_put(a, jax.devices("cpu")[0]) for a in rows))


@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("options", OPTIONS, ids=lambda o: "_".join(o) or "all")
@pytest.mark.parametrize("name", ["gripper", "split", "floortile"])
def test_a_host_batch_encodes_the_labels_that_another_kept(name, options, layout):
    task = idle_task() if name == "floortile" else task_of(name)
    rows = rows_of(task, steps=6)
    encoder = encoding.FlatRelationEncoder(task, targets=("goal", "action"), layout=layout)
    exact = encoder.encode(rows, actions=True, **options)
    caps = capacities(exact)
    bounded = encoder.encode(rows, actions=True, capacities=dict(caps, successors=1 << 12), **options)
    into = encoder.encode(rows, actions=True, capacities=caps)
    for kept in (exact.action_rows, bounded.action_rows):  # exactly the rows, and with padding
        for actions in forms_of(kept):
            again = encoder.encode(rows, actions=actions)
            assert_same(again, exact)
            assert again.action_rows is None
            assert_same(encoder.encode(rows, actions=actions, capacities=caps), bounded)
        assert_same(encoder.encode(rows, actions=kept, capacities=caps, into=into), bounded)
    # the expansion of mymyr.rl with its digests, and a stream that takes them row by row
    observed = rl.expand(task, rows, hashes=True, noops=True, **options)
    stream = encoder.stream()
    for k in range(len(rows)):
        stream.append(rows[k : k + 1], actions=encoder.encode(rows[k : k + 1], actions=True, **options).action_rows)
    assert_same(stream.flush(), encoder.encode(rows, actions=observed))


def test_a_host_batch_of_an_expansion_that_overflowed_is_empty():
    task = task_of("gripper")
    rows = rows_of(task)
    previous = {"previous": np.roll(rows, 1, axis=0)}
    plain = encoding.FlatRelationEncoder(task, targets=("action",))
    for encoder, inputs in ((plain, {}), (definition(task)[0], {"inputs": previous})):
        exact = encoder.encode(rows, actions=True, **inputs)
        caps, kept = capacities(exact), exact.action_rows
        cut = kept._replace(status=np.ones(1, np.int32), schema=kept.schema[:-1], binding=kept.binding[:-1],
                            parent=kept.parent[:-1])
        want = encoder.encode(rows, actions=True, capacities=dict(caps, successors=1), **inputs)
        into = encoder.encode(rows, actions=True, capacities=caps, **inputs)
        for batch in (encoder.encode(rows, actions=cut, capacities=caps, **inputs),
                      encoder.encode(rows, actions=cut, capacities=caps, into=into, **inputs)):
            assert batch.sizes == want.sizes and batch.sizes["capacity_overflow"]
            got, expected = batch.as_dict("numpy"), want.as_dict("numpy")
            assert got.keys() == expected.keys()
            for key, value in expected.items():
                np.testing.assert_array_equal(got[key], value, err_msg=key)
        with pytest.raises(ValueError, match="the expansion rows are not complete"):
            encoder.encode(rows, actions=cut, **inputs)
        with pytest.raises(ValueError, match="the expansion rows are not complete"):
            encoder.stream().append(rows, actions=cut, **inputs)
        for status in (2, 3, 4):
            invalid = kept._replace(status=np.full(1, status, np.int32))
            with pytest.raises(ValueError, match="an expansion with an invalid row"):
                encoder.encode(rows, actions=invalid, capacities=caps, **inputs)


def test_host_encodes_check_the_labels_they_are_given():
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    kept = encoder.encode(rows, actions=True).action_rows
    first = int(kept.offsets[1])

    def changed(name, at, value):
        array = getattr(kept, name).copy()
        array[at] = value
        return kept._replace(**{name: array})

    for actions, message in ((kept._replace(offsets=None), "'actions.offsets' must be an array, not None"),
                             (kept._replace(schema=None), "'actions.schema' must be an array, not None"),
                             (kept._replace(offsets=kept.offsets[1:]), "'actions.offsets' must have shape"),
                             (kept._replace(binding=kept.binding[1:]), "'actions.binding' must have shape"),
                             (kept._replace(parent=kept.parent[1:]), "'actions.parent' must have shape"),
                             (kept._replace(index=kept.parent[1:]), "'actions.index' must have shape"),
                             (kept._replace(binding=kept.binding[:, :-1].copy()), "below the table's largest action"),
                             (kept._replace(offsets=kept.offsets + 1), "'actions.offsets' must start at 0"),
                             (changed("offsets", -1, len(kept.schema) + 1), "state"),
                             (changed("schema", 0, 99), "state 0"),
                             (changed("binding", (0, 0), 1 << 20), "state 0"),
                             (changed("parent", 0, 1), "state"),
                             (changed("schema", slice(0, first), kept.schema[:first][::-1]), "state 0")):
        with pytest.raises(ValueError, match=f"^mymyr: .*{message}"):
            encoder.encode(rows, actions=actions)
    with pytest.raises(TypeError, match="must hold integers"):
        encoder.encode(rows, actions=kept._replace(schema=kept.schema.astype(np.float32)))
    with pytest.raises(TypeError, match="'actions.binding' must be C-contiguous"):
        encoder.encode(rows, actions=kept._replace(binding=np.asfortranarray(kept.binding)))
    for actions in ((kept.schema, kept.binding), 3, "expansion"):
        with pytest.raises(TypeError, match="expected a mymyr.rl.Expansion over host states or its rows"):
            encoder.encode(rows, actions=actions)
    with pytest.raises(ValueError, match="the schema has no action relations"):
        encoding.FlatRelationEncoder(task, include_actions=False).encode(rows, actions=kept)
    with pytest.raises(ValueError, match="needs its succ, schema, binding and offsets"):
        encoding.FlatTransitionEncoder(task).encode(rows, actions=kept)


def test_a_host_encode_of_no_rows_takes_labels_without_entries():
    for name in ("gripper", "split"):
        task = task_of(name)
        rows = rows_of(task)[:0]
        encoder = encoding.FlatRelationEncoder(task, targets=("action",))
        batch = encoder.encode(rows, actions=True)
        for actions in forms_of(batch.action_rows):
            assert_same(encoder.encode(rows, actions=actions), batch)


@pytest.mark.parametrize("bounded", [False, True])
def test_the_batches_of_a_host_suite_keep_their_labels(bounded):
    suite, rows, ids = suite_case()
    encoder = encoding.SuiteEncoder(suite, targets=("goal", "action"))
    exact = encoder.encode(rows, ids, actions=True, drop_noops=True)
    caps = {d: dict(graphs=len(ids), entities=1 << 11, args=1 << 13, targets=1 << 11) for d in range(4)}
    result = encoder.encode(rows, ids, actions=True, drop_noops=True, capacities=caps) if bounded else exact
    for d in exact:
        want = exact.expansions[d]
        same_rows(result[d].action_rows, want, True, len(result[d].action_rows.parent) if bounded else None)
        np.testing.assert_array_equal(encoding.action_rows(result)[d][: len(exact[d].target_entity)],
                                      encoding.action_rows(exact[d], want))
    # the labels that the domains kept, given to a call
    labels = {d: result[d].action_rows for d in result}
    given = {d: {k: v for k, v in c.items() if k != "successors"} for d, c in caps.items()} if bounded else None
    again = encoder.encode(rows, ids, actions=labels, capacities=given)
    for d in exact:
        assert_same(again[d], result[d])
        assert again.expansions[d] is labels[d]
    np.testing.assert_array_equal(encoding.action_indices(again)[0], encoding.action_indices(result)[0])


# ------------------------------------------------------------------------------------------------ torch on the CPU


def definition(source, layout="graph"):
    """An encoder of a definition whose catalog is a preset and the atoms that a row's previous state had too, and the
    handle of its input."""
    spec = encoding.EncodingSpec.preset(targets=("action",))
    previous = spec.input.state_words("previous")
    fluent = spec.each_domain_predicate(static=False, derived=False)
    kept = spec.state.facts(fluent) & previous.facts(fluent)
    spec.relation("kept_" + fluent.name, each=kept, slots=kept.objects)
    return encoding.FlatRelationEncoder(source, spec=spec, layout=layout), previous


def tensors_of(torch, slots):
    def tensor(a):
        a = np.ascontiguousarray(a)
        return torch.from_numpy((a.view(np.int64) if a.dtype == np.uint64 else a).copy())

    return [None if s is None else s if isinstance(s, torch.Tensor) else tensor(s) for s in slots]


@pytest.mark.needs_gil
@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize("name", ["gripper", "split", "floortile"])
def test_the_torch_call_of_a_definition_takes_expansion_rows_on_the_cpu(name, drop, layout):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    task = idle_task() if name == "floortile" else task_of(name)
    rows = rows_of(task, steps=6)
    previous = np.roll(rows, 1, axis=0)
    encoder, _ = definition(task, layout)
    exact = encoder.encode(rows, actions=True, drop_noops=drop, inputs={"previous": previous})
    total = int(rl.expand(task, rows).total)
    caps = {**capacities(exact), "successors": total}
    size = [caps["entities"], caps["args"], caps["targets"], 0]
    handle = rt.register(encoder)
    states = torch.from_numpy(rows.view(np.int64).copy())
    try:
        out = torch.ops.mymyr.bounded_actions(handle, states, None, caps["entities"], total, drop)
        labels, binding, offsets, _, _, status, succ = out
        assert succ.shape == (0, encoder.table.words)  # no relation reads the states after the actions
        actions = rl.ActionRows(labels[0], labels[1], binding, offsets, None, None, labels[2] if drop else None, status)
        slots = tensors_of(torch, _call.operands(encoder, rows, None, actions=actions, inputs={"previous": previous}))
        batch = encoding.DeviceFlatBatch.from_call(encoder, rt.encode_flat_v2(handle, slots, size), size[0])
        want = encoder.encode(rows, actions=True, drop_noops=drop, inputs={"previous": previous}, capacities=caps)
        got = batch.as_dict("numpy")
        for key, value in want.as_dict("numpy").items():
            if isinstance(value, np.ndarray) and key != "sizes":
                np.testing.assert_array_equal(got[key], value, err_msg=key)
        assert batch.sizes == want.sizes and not batch.sizes["overflow"]
        np.testing.assert_array_equal(encoding.action_rows(batch, actions).numpy(), encoding.action_rows(want))
        # an expansion that reports an overflow or an invalid row, and offsets that are no ranges
        k = encoder.signature["operands"].index(next(o for o in encoder.signature["operands"]
                                                     if o["name"] == "action_status"))
        for word, flag in ((1, "capacity_overflow"), (2, "invalid_input"), (3, "capacity_overflow")):
            flagged = [*slots]
            flagged[k] = torch.tensor([word], dtype=torch.int32)
            batch = encoding.DeviceFlatBatch.from_call(encoder, rt.encode_flat_v2(handle, flagged, size), size[0])
            assert batch.sizes[flag] and not batch.entity_offsets.any()
    finally:
        rt.unregister(handle)


@pytest.mark.needs_gil
@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_bounded_actions_of_no_rows_need_no_task_ids(dev, custom):
    """Over a table of several instances: the operator and its fake implementation take the call on either device."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from torch._subclasses.fake_tensor import FakeTensorMode

    device = torch.device("cpu") if dev == "cpu" else gpu()[1]
    table = rl.TaskTable([task_of("gripper"), text_task("gripper__prob05", atoms="dense")])
    encoder = definition(table)[0] if custom else encoding.FlatRelationEncoder(table, targets=("action",))
    none = torch.zeros((0, table.words), dtype=torch.int64, device=device)
    handle = rt.register(encoder)
    try:
        for ids in (None, torch.zeros(0, dtype=torch.int32, device=device)):
            out = torch.ops.mymyr.bounded_actions(handle, none, ids, 40, None, False)
            assert out[0].shape == (2, 40) and out[2].tolist() == [0] and out[5].tolist() == [0]
            assert not any(x.any() for x in out)
            mode = FakeTensorMode()
            with mode:
                fake = torch.ops.mymyr.bounded_actions(
                    handle, mode.from_tensor(none), None if ids is None else mode.from_tensor(ids), 40, None, False)
            assert [(x.shape, x.dtype, x.device) for x in fake] == [(x.shape, x.dtype, x.device) for x in out]
        one = torch.zeros((1, table.words), dtype=torch.int64, device=device)
        with pytest.raises(ValueError, match="task.ids"):
            torch.ops.mymyr.bounded_actions(handle, one, None, 40, None, False)
    finally:
        rt.unregister(handle)


@pytest.mark.needs_gil
@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize("name", ["gripper", "floortile"])
def test_bounded_actions_on_cpu_tensors_equal_the_expansion(name, drop):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    task = idle_task() if name == "floortile" else task_of(name)
    rows = rows_of(task, steps=6)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    want = rl.expand(task, rows, hashes=True, noops=True, drop_noops=drop)
    total, generated = int(want.total), int(want.generated)
    handle = rt.register(encoder)
    states = torch.from_numpy(rows.view(np.int64).copy())
    try:
        for entities, successors, complete in ((total, generated, True), (total + 9, generated, True),
                                               (total - 1, generated, False), (total + 9, generated - 1, False)):
            labels, binding, offsets, succ_hash, noop, status, _ = torch.ops.mymyr.bounded_actions(
                handle, states, None, entities, successors, drop)
            assert status.tolist() == [0 if complete else 1]
            assert labels.shape == (3 if drop else 2, entities) and offsets.shape == (len(rows) + 1,)
            assert int(offsets[-1]) == total
            if not complete:
                continue
            same_rows(rl.ActionRows(labels[0], labels[1], binding, offsets, None, noop if drop else None,
                                    labels[2] if drop else None, status), want, drop, entities)
            np.testing.assert_array_equal(succ_hash[:total].numpy().view(np.uint64), want.succ_hash)
            np.testing.assert_array_equal(noop[:total].numpy(), want.noop)
        invalid = states.clone()
        invalid[1, -1] |= torch.iinfo(torch.int64).min  # an atom past the instance's own
        if task.num_atoms % 64:
            out = torch.ops.mymyr.bounded_actions(handle, invalid, None, total, None, drop)
            assert out[5].tolist() == [2] and not out[0].any()
    finally:
        rt.unregister(handle)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_compiled_observation_of_a_definition_holds_its_actions(dev, drop):
    """With a definition the observation of a compiled step goes through ``bounded_actions`` and ``encode_flat_v2`` on
    either device, and equals the eager one and the host's encoding."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    device = torch.device("cpu") if dev == "cpu" else gpu()[1]
    task = idle_task()
    encoder, handle = definition(task)
    caps = dict(graphs=5, entities=1 << 11, args=1 << 13, targets=1 << 11)
    envs = [rt.BatchedEnv(task, 5, device=device, seed=4, max_steps=5, observation=encoder, obs_actions=True,
                          obs_drop_noops=drop, obs_capacities=caps, obs_inputs={handle: rl.PreviousObservation()})
            for _ in range(2)]
    torch._dynamo.reset()
    try:
        compiled = torch.compile(lambda: envs[0].step(final=False), fullgraph=True, backend="aot_eager")
        for _ in range(4):
            got, eager = compiled(), envs[1].step(final=False)
            rows = got.states.cpu().numpy().view(np.uint64).copy()
            want = encoder.encode(rows, actions=True, drop_noops=drop, capacities=caps,
                                  inputs={"previous": got.inputs["previous"].cpu().numpy().view(np.uint64).copy()})
            for step in (got, eager):
                assert_same(step.obs, want)
                same_rows(rl.ActionRows(*(None if x is None else x.cpu() for x in step.actions))._replace(
                    noop=step.actions.noop.cpu() if drop else None),
                    rl.expand(task, rows, drop_noops=drop), drop, len(step.actions.parent))
    finally:
        for env in envs:
            env.close()
        torch._dynamo.reset()


# ------------------------------------------------------------------------------------------------ the device ring


def layers_of(masks, change):
    """The LayerMasks of ``change`` of every array of ``masks``."""
    arrays = [None if x is None else change(x)
              for x in (masks.pos, masks.neg, masks.derived_pos, masks.derived_neg, masks.constants)]
    return encoding.LayerMasks(*arrays[:4], masks.unsatisfiable, constants=arrays[4])


class Ring:
    """States with two subgoal layers and goals, in host memory and on the device, and the encoder of them and of their
    actions."""

    def __init__(self, torch, device, name="gripper", layout="graph", **options):
        self.torch, self.device = torch, device
        self.task = idle_task() if name == "floortile" else task_of(name)
        self.rows = rows_of(self.task, steps=8)
        self.encoder = encoding.FlatRelationEncoder(
            self.task, layout=layout, max_goal_level=2, **{"targets": ("goal", "subgoal", "action"), **options})
        states = walk(self.task, steps=8, walks=1, seed=3)
        layers = [[[str(a) for a in list(states[(i + k) % len(states)].atoms())[:3]] for k in range(1 + i % 2)]
                  for i in range(len(self.rows))]
        self.layers = encoding.subgoal_masks(self.encoder, layers, fixed="encode")
        self.device_rows = to_device(torch, self.rows, device)

    def masks(self, part=slice(None)):
        """The layers of some rows on the device."""
        return layers_of(self.layers, lambda x: to_device(self.torch, x[part], self.device))

    def expansion(self, part=slice(None), **options):
        return rl.expand(self.task, self.device_rows[part], framework="torch", **options)

    def capacities(self, batch, graphs):
        return {**capacities(batch), "graphs": graphs}


@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("options", [{}, {"drop_noops": True}], ids=["all", "drop_noops"])
@pytest.mark.parametrize("name", ["gripper", "split", "floortile"])
def test_the_device_ring_holds_subgoal_layers_and_expansion_rows(name, options, layout):
    torch, device = gpu()
    case = Ring(torch, device, name, layout)
    n, encoder = len(case.rows), case.encoder
    want = encoder.encode(case.rows, actions=rl.expand(case.task, case.rows, **options), subgoals=case.layers)
    total = int(rl.expand(case.task, case.rows, **options).total)
    constants = 0 if case.layers.constants is None else case.layers.constants.shape[1]
    ring = encoder.device_stream(n + 2, subgoals=True, actions=total, constant_literals=constants)
    caps = case.capacities(want, n + 2)
    inputs = [(case.device_rows[part], case.masks(part), case.expansion(part, **options))
              for part in (slice(0, 1), slice(1, 4), slice(4, n))]
    for _ in range(4):  # the head moves on by n rows a pass and wraps around the ring
        with no_host_waits():
            for states, layers, actions in inputs:
                ring.append(states, subgoals=layers, actions=actions)
            batch = ring.flush(capacities=caps)
        assert_same(batch, want)
        assert len(ring) == 0 and int(ring.device_overflow) == 0
    # the labels of a bounded observation, with a status, are an expansion as well
    direct = encoder.encode(case.device_rows, actions=True, capacities=dict(caps, graphs=n, successors=1 << 12),
                            **options)
    ring.append(case.device_rows, subgoals=case.masks(), actions=direct.action_rows)
    assert_same(ring.flush(capacities=caps), want)
    # rows without layers have empty ones
    ring.append(case.device_rows, actions=direct.action_rows)
    assert_same(ring.flush(capacities=caps), encoder.encode(case.rows, actions=True, **options))


@pytest.mark.parametrize("options", [
    {"nodes": ("object", "goal_unsatisfied", "subgoal"), "targets": ("goal_unsatisfied", "subgoal_satisfied")},
    {"nodes": ("object", "goal", "subgoal"), "targets": ("goal_satisfied",), "goal_derivations": THREE_GOALS},
], ids=["open_goals", "three_relations"])
def test_the_device_ring_holds_bare_actions_beside_goal_nodes(options):
    torch, device = gpu()
    case = Ring(torch, device, "split", "relation", **options)
    n, encoder = len(case.rows), case.encoder
    assert "action" not in encoder.options["nodes"]
    want = encoder.encode(case.rows, actions=True, subgoals=case.layers)
    caps = case.capacities(want, n + 1)
    ring = encoder.device_stream(n + 1, subgoals=True, actions=int(want.action_rows.offsets[-1]),
                                 constant_literals=case.layers.constants.shape[1])
    for _ in range(3):  # the rows wrap around the ring
        for part in (slice(0, 3), slice(3, n)):
            ring.append(case.device_rows[part], subgoals=case.masks(part), actions=case.expansion(part))
        assert_same(ring.flush(capacities=caps), want)


def test_a_captured_ring_replays_layers_and_actions():
    torch, device = gpu()
    case = Ring(torch, device)
    n, encoder = len(case.rows), case.encoder
    want = encoder.encode(case.rows, actions=True, subgoals=case.layers)
    flipped = encoder.encode(case.rows[::-1].copy(), actions=True,
                             subgoals=layers_of(case.layers, lambda x: np.ascontiguousarray(x[::-1])))
    caps = {**case.capacities(want, n), "successors": 1 << 11}
    caps = {k: v if k in ("graphs", "successors") else 2 * v for k, v in caps.items()}
    flush = {k: v for k, v in caps.items() if k != "successors"}
    rows, layers = case.device_rows.clone(), case.masks()
    stream = torch.cuda.Stream()

    def step():
        batch = encoder.encode(rows, actions=True, capacities=caps)
        ring.append(rows, subgoals=layers, actions=batch.action_rows)
        return ring.flush(capacities=flush)

    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.default_stream())
        ring = encoder.device_stream(n, subgoals=True, actions=1 << 11)
        assert_same(step(), want)
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream):
            captured = step()
        for flip, wanted in ((False, want), (True, flipped), (False, want)):
            rows.copy_(case.device_rows.flip(0) if flip else case.device_rows)
            for x, y in zip(layers[:2], case.masks()[:2]):
                x.copy_(y.flip(0) if flip else y)
            graph.replay()
            assert_same(captured, wanted)
    stream.synchronize()


def test_the_device_ring_reports_expansion_rows_it_cannot_hold():
    torch, device = gpu()
    case = Ring(torch, device)
    n, encoder = len(case.rows), case.encoder
    want = encoder.encode(case.rows, actions=True)
    caps, total = case.capacities(want, n), int(rl.expand(case.task, case.rows).total)
    first, rest = slice(0, 3), slice(3, n)
    ring = encoder.device_stream(n, actions=total - 1)
    ring.append(case.device_rows[first], actions=case.expansion(first))
    ring.append(case.device_rows[rest], actions=case.expansion(rest))  # one row too many: the append is dropped
    assert int(ring.device_overflow) == 1 and len(ring) == 3
    assert ring.flush(capacities=caps).sizes["capacity_overflow"]
    ring.clear()
    ring.append(case.device_rows[first], actions=case.expansion(first))
    assert_same(ring.flush(capacities=caps), encoder.encode(case.rows[first], actions=True))
    # an expansion past its own capacity, then one of an invalid state
    ring = encoder.device_stream(n, actions=total)
    short = encoder.encode(case.device_rows, actions=True, capacities={**caps, "successors": total - 1}).action_rows
    ring.append(case.device_rows, actions=short)
    assert int(ring.device_overflow) == 1 and len(ring) == 0
    ring.clear()
    status = torch.tensor([2], dtype=torch.int32, device=device)
    labels = encoder.encode(case.device_rows[first], actions=True, capacities=caps).action_rows
    ring.append(case.device_rows[first], actions=labels._replace(status=status))
    sizes = ring.flush(capacities=caps).sizes
    assert sizes["invalid_input"] and not sizes["capacity_overflow"]
    ring.append(case.device_rows, actions=case.expansion())
    assert_same(ring.flush(capacities=caps), want)


def test_the_device_ring_refuses_layers_and_actions_it_has_no_columns_for():
    torch, device = gpu()
    case = Ring(torch, device)
    encoder, n = case.encoder, len(case.rows)
    plain = encoding.FlatRelationEncoder(case.task, include_actions=False)
    for options, message in ((dict(subgoals=True), "need a schema with subgoal levels"),
                             (dict(actions=8), "the schema has no action relations"),
                             (dict(derived_subgoals=True), "derived subgoal masks need subgoal layers"),
                             (dict(actions=-1), "actions must be an int in"),
                             (dict(actions=True), "actions must be an"),
                             (dict(constant_literals=1), "need goal masks or subgoal layers")):
        with pytest.raises(ValueError, match=f"^mymyr: encoding: .*{message}"):
            plain.device_stream(4, **options)
    ring = encoder.device_stream(n)
    with pytest.raises(ValueError, match="holds no subgoal layers: construct it with subgoals=True"):
        ring.append(case.device_rows, subgoals=case.masks())
    with pytest.raises(ValueError, match="holds no expansion rows: construct it with actions="):
        ring.append(case.device_rows, actions=case.expansion())
    ring = encoder.device_stream(n, actions=1 << 11)
    with pytest.raises(ValueError, match="every append gives them"):
        ring.append(case.device_rows)
    with pytest.raises(ValueError):
        ring.append(case.device_rows, actions=case.expansion(slice(0, 2)))
    assert len(ring) == 0
