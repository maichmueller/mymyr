"""target_mask, goal_of_target, goal_masks_of, literal_keys and literal_text of CUDA batches and arrays equal the host's
(test_encoding_goal_helpers.py): torch tensors, eager, in a CUDA graph that is replayed with other rows, and compiled,
rows of suites, and JAX arrays under jit.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_goal_helpers_device.py
"""

import functools

import numpy as np
import pytest

from mymyr import encoding, rl
from conftest import cuda_graph, no_host_waits
from test_encoding_cuda import exact_capacities, gpu, to_device
from test_encoding_goal_helpers import (  # noqa: F401
    TASKS, WITH_TARGETS, Loops, arrays_of, literals_of, suite_of, suite_rows, rows_of)
from test_encoding_goal_nodes import FORMS
from test_encoding_goal_nodes_device import tables_of

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")


def on_host(value):
    assert value.device.type == "cuda"
    return value.cpu().numpy()


def names_of(encoder):
    named = [(name,) for name in encoder.options["targets"]]
    return [*named, tuple(encoder.options["targets"]), ("goal",)]


def case_of(rows, i=0):
    """The literals of instance ``i`` of ``rows`` as arrays, with their levels and keys."""
    predicates, objects, positive = arrays_of(rows.table.tasks[i], literals_of(rows, i))
    levels = np.arange(len(positive)) % 4
    keys = encoding.literal_keys(rows.table.tasks[i], predicates, objects, positive, levels)
    return (predicates, objects, positive, levels), keys


def same_masks(host, device, status=0):
    assert device.status.dtype == torch.int64 and device.status.shape == () and int(device.status) == status
    assert len(host) == len(device) and not device.unsatisfiable.any()
    for a, b in zip(host, device, strict=True):
        assert b.dtype == torch.int64
        np.testing.assert_array_equal(a, on_host(b).view(np.uint64))


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", WITH_TARGETS)
def test_the_targets_of_device_batches_equal_the_host(rows_of, name, form):  # noqa: F811
    rows, dev = rows_of(name), gpu()
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    actions = ("actions",) if encoder.options["include_actions"] else ()
    for names in ((), ("goals", "subgoals", *actions)):
        (words, ids, given), (device_words, device_ids, device_given) = tables_of(rows, encoder, *names)
        host = encoder.encode(words, ids, **given)
        loops, need = Loops(host), exact_capacities(host)
        asked = loops.questions()
        for limits in (None, need, {unit: size + 5 * (unit != "graphs") for unit, size in need.items()}):
            keywords = {} if limits is None else {"capacities": limits}
            batch = encoder.encode(device_words, device_ids, **device_given, **keywords)
            slots = [to_device(asked, dev), to_device(asked[:, 3], dev), to_device(asked[:, -3:].astype(np.int32), dev)]
            with no_host_waits():
                masks = [encoding.target_mask(batch, *chosen) for chosen in names_of(encoder)]
                keys = [encoding.goal_of_target(batch, slot) for slot in slots]
            for chosen, mask in zip(names_of(encoder), masks, strict=True):
                assert mask.dtype == torch.bool
                np.testing.assert_array_equal(on_host(mask), loops.mask(*chosen, targets=len(mask)))
            for given_slots, key in zip((asked, asked[:, 3], asked[:, -3:]), keys, strict=True):
                assert key.dtype == torch.int64
                np.testing.assert_array_equal(on_host(key), loops.keys(given_slots))


@pytest.mark.parametrize("name", TASKS)
def test_the_keys_and_masks_of_device_arrays_equal_the_host(rows_of, name):  # noqa: F811
    rows, dev = rows_of(name), gpu()
    encoder = encoding.FlatRelationEncoder(rows.table)
    arrays, wanted = case_of(rows)
    device = [to_device(np.asarray(array), dev) for array in arrays]
    for size in (len(wanted), 1, 0):
        keys, status = encoding.literal_keys(encoder, *(array[:size] for array in device))
        assert keys.dtype == torch.int32 and status.shape == () and int(status) == 0
        np.testing.assert_array_equal(on_host(keys), wanted[:size])
        assert encoding.literal_text(encoder, keys) == encoding.literal_text(encoder, wanted[:size])
        ids = torch.zeros(size, dtype=torch.int32, device=dev)
        for task_ids in (None, ids):
            same_masks(encoding.goal_masks_of(encoder, wanted[:size]), encoding.goal_masks_of(encoder, keys, task_ids))
    # invalid input sets the status, and the row holds nothing
    wrong = device[0].clone()
    wrong[0] = 10**6
    keys, status = encoding.literal_keys(encoder, wrong, *device[1:])
    assert int(status) == 4
    np.testing.assert_array_equal(on_host(keys), [-1, *wanted[1:]])
    keys, status = encoding.literal_keys(encoder, *device[:3], torch.where(device[3] == 3, 4, device[3]))
    assert int(status) == 4
    np.testing.assert_array_equal(on_host(keys), np.where(arrays[3] == 3, -1, wanted))
    bad = np.array([wanted.max(), -1, 1 << 28, -5])
    same_masks(encoding.goal_masks_of(encoder, np.where(bad == wanted.max(), bad, -1)),
               encoding.goal_masks_of(encoder, to_device(bad, dev)), status=4)
    fluent = (wanted < 0) | (wanted >> 1 & 1 == 0)
    masks = encoding.goal_masks_of(encoder, to_device(np.where(wanted < 0, -1, wanted), dev), fluent_only=True)
    same_masks(encoding.goal_masks_of(encoder, np.where(fluent & (wanted >= 0), wanted, -1), fluent_only=True), masks,
               status=0 if fluent.all() else 4)
    outside = torch.ones(1, dtype=torch.int64, device=dev)
    same_masks(encoding.goal_masks_of(encoder, bad[1:2]),
               encoding.goal_masks_of(encoder, to_device(bad[:1], dev), outside), 4)
    with pytest.raises(TypeError, match="CUDA literals require an encoder"):
        encoding.literal_keys(rows.table, *device)


@pytest.mark.parametrize("name", ["gripper__prob05", "philosophers__p03-phil4"])
def test_a_captured_step_chooses_goals_for_a_second_encoder(rows_of, name):  # noqa: F811
    """encode, choose a target, goal_masks_of and encode again in one CUDA graph, replayed with other rows and other
    choices."""
    rows, dev = rows_of(name), gpu()
    high = encoding.FlatRelationEncoder(rows.table, targets=("goal_unsatisfied",))
    low = encoding.FlatRelationEncoder(rows.table, targets=("goal",))
    words = np.ascontiguousarray(np.asarray(rows.table.tasks[0].encode(rows.states)))
    n = len(words)
    first, _ = high.encode(words), low.encode(words)
    limits = [encoder.capacity_bounds(rows.table, n) for encoder in (high, low)]
    states = to_device(words, dev)
    slots, ids = torch.zeros(n, dtype=torch.int64, device=dev), torch.zeros(n, dtype=torch.int32, device=dev)
    literals, _ = case_of(rows)
    literals = [to_device(np.asarray(array), dev) for array in literals]

    def step():
        batch = high.encode(states, capacities=limits[0])
        keys = encoding.goal_of_target(batch, slots)
        goals = encoding.goal_masks_of(low, keys, ids)
        lower = low.encode(states, goals=goals, capacities=limits[1])
        return (keys, goals.status, lower.relation_counts, encoding.goal_of_target(lower, torch.zeros_like(slots)),
                encoding.target_mask(batch, "goal"), *encoding.literal_keys(high, *literals))

    stream = torch.cuda.Stream(dev)
    stream.wait_stream(torch.cuda.default_stream(dev))
    with torch.cuda.stream(stream):
        step()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with cuda_graph(graph, stream=stream), no_host_waits():
        captured = step()
    count = np.diff(first.target_offsets)
    for order, chosen in ((words, np.zeros(n, np.int64)), (words[::-1].copy(), count[::-1] - 1),
                          (words, np.where(np.arange(n) % 2, 0, -1))):
        with torch.cuda.stream(stream):
            states.copy_(to_device(order, dev))
            slots.copy_(to_device(np.array(chosen, np.int64), dev))
            with no_host_waits():
                graph.replay()
        stream.synchronize()
        host = high.encode(order)
        keys = encoding.goal_of_target(host, chosen)
        # goals of fixed truth and rows without an open goal have no masks: the first are invalid
        masked = np.where(keys < -1, -1, keys)
        lower = low.encode(order, goals=encoding.goal_masks_of(low, masked))
        np.testing.assert_array_equal(on_host(captured[0]), keys)
        assert int(captured[1]) == (4 if (keys < -1).any() else 0)
        np.testing.assert_array_equal(on_host(captured[2]), lower.relation_counts)
        np.testing.assert_array_equal(on_host(captured[3]), masked)
        np.testing.assert_array_equal(on_host(captured[4])[: len(host.target_entity)], True)
        np.testing.assert_array_equal(on_host(captured[5]), case_of(rows)[1])
        assert int(captured[6]) == 0
    del graph


def test_a_capture_needs_the_uploaded_slot_counts(rows_of):  # noqa: F811
    """goal_masks_of with task ids uploads a table on its first call, which a capture cannot hold; every stream takes
    it from then on."""
    dev = gpu()
    rows = rows_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatRelationEncoder(rows.table)
    keys, ids = torch.zeros(3, dtype=torch.int64, device=dev), torch.zeros(3, dtype=torch.int32, device=dev)
    stream = torch.cuda.Stream(dev)
    with pytest.raises(ValueError, match="^mymyr: goal_masks_of: the first call on a device uploads tables: make one "
                                         "before the CUDA graph capture$"), \
            cuda_graph(torch.cuda.CUDAGraph(), stream=stream):
        keys + 1
        encoding.goal_masks_of(encoder, keys, ids)
    expected = encoding.goal_masks_of(encoder, keys, ids).pos
    graph = torch.cuda.CUDAGraph()
    with no_host_waits():
        with cuda_graph(graph, stream=stream):
            captured = encoding.goal_masks_of(encoder, keys, ids).pos
        with torch.cuda.stream(stream):
            graph.replay()
    stream.synchronize()
    assert torch.equal(captured, expected)


@pytest.mark.parametrize("capacity", [False, True])
def test_the_rows_of_a_device_suite(rows_of, capacity):  # noqa: F811
    dev = gpu()
    names, suite = suite_of(rows_of)
    states, ids = suite_rows(rows_of, names)
    encoder = encoding.SuiteEncoder(suite, targets=("goal", "action"))
    words = np.zeros((len(states), suite.words), np.uint64)
    for row, (state, i) in enumerate(zip(states, ids)):
        own = np.asarray(suite.tables[i].tasks[0].encode([state]))
        words[row, : own.shape[1]] = own[0]
    ids = ids.astype(np.int32)
    host = encoder.encode(words, ids, actions=True)
    keywords = {} if not capacity else {"capacities": {
        k: single.capacity_bounds(suite.tables[k], len(words)) for k, single in enumerate(encoder.encoders)}}
    batch = encoder.encode(to_device(words, dev), to_device(ids, dev), actions=True, **keywords)
    slots = np.tile(np.arange(-1, 12), (len(ids), 1))
    wanted = encoding.goal_of_target(host, slots)
    np.testing.assert_array_equal(on_host(encoding.goal_of_target(batch, to_device(slots, dev))), wanted)
    masks, expected = encoding.target_mask(batch, "goal_unsatisfied"), encoding.target_mask(host, "goal_unsatisfied")
    for key, mask in expected.items():
        np.testing.assert_array_equal(on_host(masks[key])[: len(mask)], mask)
        assert not on_host(masks[key])[len(mask):].any()
    chosen = wanted[:, 1]
    same_masks(encoding.goal_masks_of(encoder, chosen, ids),
               encoding.goal_masks_of(encoder, to_device(chosen, dev), to_device(ids, dev)))
    texts = [encoding.literal_text(encoder, chosen[g:g + 1], ids[g])[0] for g in range(len(ids))]
    arrays = [arrays_of(suite.tables[i].tasks[0], [text]) for text, i in zip(texts, ids)]
    arrays = [np.concatenate(part) for part in zip(*arrays)]
    device = [to_device(array, dev) for array in arrays]
    keys, status = encoding.literal_keys(encoder, *device, 0, to_device(ids, dev))
    np.testing.assert_array_equal(on_host(keys), chosen)
    assert int(status) == 0
    keys, status = encoding.literal_keys(encoder, *device, 0, to_device(np.where(ids == 1, 2, ids), dev))
    np.testing.assert_array_equal(on_host(keys), np.where(ids == 1, -1, chosen))
    assert int(status) == 4
    with pytest.raises(TypeError, match="pass the SuiteEncoder"):
        encoding.literal_keys(suite, *device, 0, to_device(ids, dev))


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_compiled_helpers_equal_the_eager_ones(rows_of, dev):  # noqa: F811
    """The helpers of a batch trace as they are, those that take a source as the ops of mymyr.rl.torch."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    if dev == "cuda":
        gpu()
    rows = rows_of("philosophers__p03-phil4")
    high = encoding.FlatRelationEncoder(rows.table, targets=("goal", "action"))
    words = np.ascontiguousarray(np.asarray(rows.table.tasks[0].encode(rows.states)))
    n, limits = len(words), exact_capacities(high.encode(words))
    env = rt.BatchedEnv(rows.table, n, device=dev, seed=1, observation=high, obs_actions=True,
                        obs_capacities=dict(entities=1 << 12, args=1 << 14, targets=1 << 12))
    handle = rt.register(high)
    literals, wanted = case_of(rows)
    predicates, objects, positive, levels = (torch.as_tensor(np.asarray(x)).to(dev) for x in literals)
    ids = torch.zeros(n, dtype=torch.int32, device=dev)
    assert limits["targets"]

    def chosen(batch, slots):
        keys = encoding.goal_of_target(batch, slots)
        return [keys, encoding.target_mask(batch, "goal"), encoding.target_mask(batch, "goal_unsatisfied", "action"),
                *rt.goal_masks_of(handle, torch.where(keys < 0, -1, keys), ids)]

    def named(p, o, s, l):
        return [*rt.literal_keys(handle, p, o, s, l), *rt.literal_keys(handle, p, o)]

    calls = [(chosen, (env.observation().encoding, torch.arange(n, device=dev)))]
    if dev == "cuda":  # the lookup of literals in host memory is no operator
        calls.append((named, (predicates, objects, positive, levels)))
    else:
        batch = calls[0][1][0]
        arrays = [torch.as_tensor(getattr(batch, name)) if hasattr(batch, name) else torch.zeros(0)
                  for name in encoding.DeviceFlatBatch.array_names[:-2]]
        batch = encoding.DeviceFlatBatch.from_arrays(high, (*arrays, torch.zeros(3), torch.zeros(6)),
                                                     entity_capacity=1 << 12)
        calls = [(chosen, (batch, calls[0][1][1]))]
    torch._dynamo.reset()
    try:
        for function, arguments in calls:
            eager = function(*arguments)
            compiled = torch.compile(function, fullgraph=True, backend="aot_eager")(*arguments)
            for a, b in zip(compiled, eager, strict=True):
                assert a.dtype == b.dtype and torch.equal(a, b)
        if dev == "cuda":
            np.testing.assert_array_equal(eager[0].cpu().numpy(), wanted)
        keys = torch.as_tensor(np.where(wanted < 0, -1, wanted)).to(dev)
        for op, given in ((torch.ops.mymyr.goal_masks_of, (handle, keys)),
                          (torch.ops.mymyr.goal_masks_of, (handle, keys, torch.zeros_like(keys, dtype=torch.int32)))):
            real = op(*given)
            with FakeTensorMode(allow_non_fake_inputs=True) as mode:
                fake = op(given[0], *(mode.from_tensor(x) for x in given[1:]))
            assert [(f.shape, f.dtype, f.device) for f in fake] == [(r.shape, r.dtype, r.device) for r in real]
            torch.library.opcheck(op.default, given)
        # a key without a literal, and with fluent_only one of a derived literal: status 4 and an empty goal in its row
        derived = (keys >= 0) & (keys >> 1 & 1 == 1)
        assert derived.any()
        for spoiled, options in ((torch.where(torch.arange(len(keys), device=dev) == 1, 1 << 28, keys), {}),
                                 (keys, dict(fluent_only=True))):
            wrong = derived if options else spoiled == 1 << 28
            for task_ids in (None, torch.zeros_like(keys, dtype=torch.int32)):
                if dev == "cpu":
                    with pytest.raises(ValueError, match="derived predicate" if options else "names no literal"):
                        torch.ops.mymyr.goal_masks_of(handle, spoiled, task_ids, **options)
                    continue
                *masks, status = torch.ops.mymyr.goal_masks_of(handle, spoiled, task_ids, **options)
                assert status.item() == 4
                assert torch.cat(masks, 1).any(1).tolist() == ((keys >= 0) & ~wrong).tolist()
                *right, status = torch.ops.mymyr.goal_masks_of(handle, torch.where(wrong, -1, spoiled), task_ids,
                                                               **options)
                assert status.item() == 0 and all(map(torch.equal, masks, right))
    finally:
        env.close()
        rt.unregister(handle)
        torch._dynamo.reset()


def test_jax_arrays_on_the_device_equal_the_host(rows_of):  # noqa: F811
    gpu()
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    if jax.default_backend() not in ("gpu", "cuda"):
        pytest.skip("JAX sees no CUDA device")
    from mymyr.encoding.jax import encode

    for name in ("gripper__prob05", "philosophers__p03-phil4"):
        rows = rows_of(name)
        high = encoding.FlatRelationEncoder(rows.table, targets=("goal_unsatisfied",))
        low = encoding.FlatRelationEncoder(rows.table, targets=("goal",))
        words = np.ascontiguousarray(np.asarray(rows.table.tasks[0].encode(rows.states)))
        host = high.encode(words)
        n = len(words)
        capacities = [{k: v for k, v in encoder.capacity_bounds(rows.table, n).items()
                       if k in ("graphs", "entities", "args", "targets")} for encoder in (high, low)]

        @jax.jit
        def choose(states, slots):
            batch = encode(high, states, capacities=capacities[0])
            keys = encoding.goal_of_target(batch, slots)
            goals = encoding.goal_masks_of(low, keys, jnp.zeros(n, jnp.int32))
            lower = encode(low, states, goals=goals, capacities=capacities[1])
            return keys, encoding.target_mask(batch, "goal"), goals.status, lower.relation_counts

        slots = np.diff(host.target_offsets) - 1
        keys, mask, status, counts = choose(jnp.asarray(words.view(np.uint32)), jnp.asarray(slots))
        wanted = encoding.goal_of_target(host, slots)
        masked = np.where(wanted < -1, -1, wanted)
        np.testing.assert_array_equal(keys, wanted)
        np.testing.assert_array_equal(np.asarray(mask)[: len(host.target_entity)], True)
        assert int(np.sum(mask)) == len(host.target_entity)
        assert int(status) == (4 if (wanted < -1).any() else 0)
        np.testing.assert_array_equal(
            counts, low.encode(words, goals=encoding.goal_masks_of(low, masked)).relation_counts)

        arrays, wanted = case_of(rows)
        for call in (lambda f: f, jax.jit):
            of = call(functools.partial(encoding.literal_keys, high))
            for size in (len(wanted), 1, 0):
                keys, status = of(*(jnp.asarray(array)[:size] for array in arrays))
                assert keys.devices() == {jax.devices()[0]} and int(status) == 0
                np.testing.assert_array_equal(keys, wanted[:size])
            keys, status = of(jnp.asarray(arrays[0]).at[0].set(10**6), *map(jnp.asarray, arrays[1:]))
            assert int(status) == 4
            np.testing.assert_array_equal(keys, [-1, *wanted[1:]])


def test_a_table_of_instances_on_the_device():
    """Rows of two instances: a key is checked against the slots of its own."""
    import mymyr
    from conftest import BLOCKS

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    dev = gpu()
    table = rl.TaskTable([mymyr.Task.from_pddl(BLOCKS / "domain.pddl", BLOCKS / f"{name}.pddl")
                          for name in ("smedium", "probBLOCKS-8-0")])
    encoder = encoding.FlatRelationEncoder(table)
    slots = [task.num_atoms if isinstance(task.num_atoms, int) else task.num_atoms() for task in table.tasks]
    small = int(np.argmin(slots))
    keys = torch.tensor([16 * (min(slots) - 1), 16 * (max(slots) - 1), 16 * (max(slots) - 1), 0], device=dev)
    ids = torch.tensor([small, 1 - small, small, 2], device=dev)
    masks = encoding.goal_masks_of(encoder, keys, ids)
    assert int(masks.status) == 4
    np.testing.assert_array_equal(on_host(masks.pos != 0).any(axis=1), [True, True, False, False])
    same_masks(encoding.goal_masks_of(encoder, keys[:2].cpu().numpy(), ids[:2].cpu().numpy()),
               encoding.goal_masks_of(encoder, keys[:2], ids[:2]))
