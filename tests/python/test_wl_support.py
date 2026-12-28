"""The tables of docs/wl.md that say which calls of mymyr.encoding.wl run where and which batches they take: every "yes"
gives what the host gives for the batch in host memory, colours bit for bit and hierarchies step by step, on the arrays
of NumPy, torch and JAX and in compiled functions; every "no" raises the error that says why. Whatever an encoder makes
has colours, so an encoder that learns a kind of batch fails here until the table says so.

The parts for torch and JAX need them, and those for a CUDA device one that is visible (conftest.py hides GPUs by
default)."""

import contextlib
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest

from conftest import ROOT, cuda_graph, text_task
from mymyr import encoding, rl
from mymyr.encoding import wl
from mymyr.encoding._device import layout_of
from test_wl import BLOCKS, Arena, every_way, ring, rows, suite  # noqa: F401  (fixture)
from wl_support import (
    _ROOM,
    BATCHES,
    CALLS,
    COMPILED,
    FRAMEWORKS,
    KINDS,
    ON_THE_HOST,
    PLACES,
    SIMPLE_ON_DEVICES,
    Except,
    No,
    assert_colors,
    cases,
    device_or_skip,
    extents_of,
    jax_device_or_skip,
    jax_of,
    moved,
    table,
    tensors_of,
    wanted,
)

CAPTURE, COMPILE, TRANSFORMED = COMPILED


@pytest.fixture(scope="module")
def kinds():
    return cases()


class Place:
    """The arrays of a framework on a device: how the arguments of an encoder get there, and what encodes them."""

    def __init__(self, name):
        self.name = name
        self.framework, _, self.platform = name.partition(", ")
        self.device = None
        if self.framework == "torch":
            pytest.importorskip("torch")
            self.device = device_or_skip(self.platform.lower())
        elif self.framework == "JAX":
            pytest.importorskip("jax")
            self.device = jax_device_or_skip(self.platform.lower())

    def bits(self):
        """The types of 64 bits, for a test of JAX with index_dtype="int64" and with values."""
        import jax

        return jax.enable_x64(True)

    def put(self, array):
        if array.dtype == np.int64:  # what the host takes for an int32 array
            array = array.astype(np.int32)
        if self.framework == "torch":
            import torch

            array = np.array(array.view(np.int64) if array.dtype == np.uint64 else array)
            return torch.from_numpy(array).to(self.device)
        if self.framework == "JAX":
            import jax

            return jax.device_put(array, self.device)
        return array

    def encode(self, case, **more):
        """The batch of the encoder for arrays of this place: for JAX that of mymyr.encoding.jax."""
        encode = case.encoder.encode
        if self.framework == "JAX":
            from mymyr.encoding import jax as encoding_jax

            encode = partial(encoding_jax.encode, case.encoder)
        return case.encode(self.put, lambda *args, **options: encode(*args, **options, **more))

    def of(self, encoder, batch, **room):
        """A host batch as arrays of this place."""
        if self.framework == "NumPy":
            return batch
        return (tensors_of if self.framework == "torch" else jax_of)(encoder, batch, self.device, **room)


@pytest.fixture(params=PLACES)
def place(request):
    it = Place(request.param)
    with it.bits() if it.framework == "JAX" else contextlib.nullcontext():
        yield it


def assert_same_colors(place, host, batch, call):
    """The colours of a batch are those of the host batch, as arrays of the place."""
    want, got = call(host), call(batch)
    if place.framework == "NumPy":
        want = (want.graph, want.entity, want.tuple, *want[3:])
        assert all(type(x) is np.ndarray for x in got[:3])
        for mine, other in zip(got, want, strict=True):
            np.testing.assert_array_equal(mine, other)
        return
    exact = tuple(colors.shape[-1] for colors in want[:3])
    extents = exact if isinstance(batch, encoding.FlatBatch) else extents_of(batch)
    assert_colors(got, wanted(want, extents), place.device)


def assert_same_hierarchy(want, got):
    assert got.steps == want.steps and str(got) == str(want)
    for step in want.steps:
        which = step.k, step.round, step.variant
        np.testing.assert_array_equal(got.classes(*which), want.classes(*which))
    np.testing.assert_array_equal(got.same_graph, want.same_graph)


def items_of(batch):
    """What a hierarchy of the batch can be of: its graphs, its targets if it has some, a relation with tuples."""
    schema, arrays = batch.schema, batch.as_dict("numpy")
    if "relation_counts" in arrays:
        relations = np.flatnonzero(arrays["relation_counts"].sum(0))
    else:  # the Simple graph alone, whose labels are those of the entities and then the relations
        relations = np.unique(arrays["node_label"]) - len(schema.entity_role_names)
    names = [f"relation:{schema.relation_names[r]}" for r in relations[relations >= 0]]
    return ["graph", *(["target"] if "target_entity" in arrays else []), *names[-1:]]


# ------------------------------------------------------------------------------------------------ the tables


def test_the_tables_of_the_docs():
    text = (ROOT / "docs/wl.md").read_text()
    assert table("Call", (*PLACES, *COMPILED), CALLS) in text
    assert table("Batch", FRAMEWORKS, BATCHES) in text
    assert {row for row, _ in KINDS.values()} >= set(BATCHES) - {_ROOM, "suites"}


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_batch(kind, kinds, place):
    """The batch that the encoder makes of the arrays of a framework, or the error that it raises."""
    _, host, case = kinds(kind)
    no = BATCHES[KINDS[kind][0]].get(place.framework)
    no = None if isinstance(no, Except) else no
    if no is not None:
        with pytest.raises(ValueError, match=no.error):
            place.encode(case)
        batch = case.encode(place.put)  # the encoder itself takes the arrays, outside of compiled functions
    else:
        batch = place.encode(case)
    if place.framework != "NumPy" and not type(batch).__name__ == "JaxFlatBatch":
        assert isinstance(batch, encoding.DeviceFlatBatch if place.platform == "CUDA" else encoding.FlatBatch)
    if no is not None and place.framework == "JAX" and place.platform == "CUDA":
        return  # a batch of tensors on the device, as for the arrays of torch
    if "relations" in batch.schema.options["outputs"]:
        assert len(wl.stable(batch).tuple) == len(encoding.tuple_relation(batch))
    limit = {"max_entities": max(64, int(np.diff(host.entity_offsets).max(initial=0)))}
    for how in every_way():
        how = {**how, **(limit if how["k"] == 3 else {})}
        if how["k"] == 3 and limit["max_entities"] > 64 and how["variant"] == "folklore":
            continue
        for call in (lambda b: wl.refine(b, 2, **how), lambda b: wl.stable(b, **how)):  # noqa: B023
            assert_same_colors(place, host, batch, call)


@pytest.mark.parametrize("kind", KINDS)
def test_the_hierarchy_of_every_kind_of_batch(kind, kinds, place):
    """Of exact arrays and of arrays with room for more, with the same classes, counts and pairs as in host memory."""
    encoder, host, _ = kinds(kind)
    if place.framework == "JAX" and isinstance(BATCHES[KINDS[kind][0]].get("JAX"), No):
        pytest.skip("JAX has no such batches")
    batches = [place.of(encoder, host)]
    if place.framework != "NumPy":
        batches += [place.of(encoder, host, spare=7), place.of(encoder, host, spare=0, live=False)]
    for neighbors in ("multiset", "set"):
        for of in items_of(host):
            plain = wl.hierarchy(host, of=of, neighbors=neighbors)
            labels = np.arange(len(plain.classes())) % 3
            want = wl.hierarchy(host, labels, of=of, neighbors=neighbors)
            for batch in batches:
                assert_same_hierarchy(want, wl.hierarchy(batch, labels, of=of, neighbors=neighbors))
                assert wl.hierarchy(batch, of=of, neighbors=neighbors).steps == plain.steps


def test_capacities_and_live_rows(kinds, place):
    """The encoder with capacities, and in JAX with a count of its live rows."""
    encoder, host, case = kinds("goals and subgoals of the rows")
    room = {"graphs": host.num_graphs, "entities": len(host.entity_role) + 9, "args": len(host.relation_args) + 5,
            "targets": len(host.target_entity) + 3}
    labels = np.arange(host.num_graphs) % 2
    batch = place.encode(case, capacities=room)
    for call in (lambda b: wl.stable(b, 2), lambda b: wl.refine(b, 1, 2, variant="oblivious")):
        if place.framework != "NumPy" and not isinstance(batch, encoding.FlatBatch):
            assert_same_colors(place, host, batch, call)
        got = call(batch)
        assert int(got.status) == 0
    assert_same_hierarchy(wl.hierarchy(host, labels), wl.hierarchy(batch, labels))
    if place.framework == "JAX":
        live = place.encode(case, capacities=room, live=host.num_graphs - 1)
        states, goals, subgoals = case.args[0], case.options["goals"], case.options["subgoals"]
        part = encoder.encode(states[:-1], goals=tuple(x[:-1] for x in goals), subgoals=tuple(x[:-1] for x in subgoals))
        assert_same_colors(place, part, live, lambda b: wl.stable(b, 2))
        assert_same_hierarchy(wl.hierarchy(part, labels[:-1]), wl.hierarchy(live, labels[:-1]))


def test_a_count_of_live_graphs_is_clamped(kinds, place):
    """One below 0 is none, and one above the extent of the batch all of it."""
    if place.framework == "NumPy":
        pytest.skip("a host batch has no such count")
    encoder, host, case = kinds("graphs")
    none = encoder.encode(*moved(case.args, lambda array: array[:0]), **moved(case.options, lambda array: array[:0]))
    for count, same in ((-2, none), (host.num_graphs + 3, host)):
        batch = place.of(encoder, host, spare=0)
        shape, name = ((1,), "_device_graphs") if place.framework == "torch" else ((), "_graphs")
        setattr(batch, name, place.put(np.full(shape, count, np.int32)))
        for call in (lambda b: wl.refine(b, 2), lambda b: wl.stable(b, 2)):
            assert_same_colors(place, same, batch, call)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_the_actions_that_jax_expands(layout, device):
    """The encoder in JAX expands the rows itself, eagerly and in functions that JAX transforms: the colours are those
    of the batch that the host encodes with the expansion of the host."""
    jax = pytest.importorskip("jax")
    from mymyr.encoding import jax as encoding_jax

    device, task = jax_device_or_skip(device), text_task(BLOCKS)
    encoder = encoding.FlatRelationEncoder(task, layout=layout, targets=("goal", "action"))
    states = np.ascontiguousarray(rows(task, steps=5, walks=1)[:6])
    count, half = len(states), len(states) // 2
    x = jax.device_put(states.view(np.uint32), device)
    whole = encoder.encode(states, actions=True)
    room = {"entities": len(whole.entity_role) + 9, "args": len(whole.relation_args) + 5,
            "targets": len(whole.target_entity) + 3}

    def look(batch):
        return [wl.refine(batch, 2), wl.stable(batch, 2), wl.stable(batch, 2, variant="oblivious", neighbors="set")]

    def coloured(x, **options):
        batch = encoding_jax.encode(encoder, x, actions=True, **options)
        return look(batch), batch

    def check(got, part):
        (colors, batch), host = got, encoder.encode(states[part], actions=True)
        assert batch.action_rows is not None
        for mine, want in zip(colors, look(host), strict=True):
            assert_colors(mine, wanted(want, extents_of(batch)), device)
        for of in items_of(host):
            labels = np.arange(len(wl.hierarchy(host, of=of).classes())) % 3
            assert_same_hierarchy(wl.hierarchy(host, labels, of=of), wl.hierarchy(batch, labels, of=of))

    check(coloured(x), slice(None))
    for live in (None, count, count - 2, 0):
        check(coloured(x, capacities={"graphs": count, **room}, live=live), slice(live))
        check(jax.jit(lambda x, n: coloured(x, capacities={"graphs": count, **room}, live=n))(x, live), slice(live))
    pairs = x.reshape(2, half, -1)
    one = partial(coloured, capacities={"graphs": half, **room})
    for both in (jax.jit(jax.vmap(one))(pairs),
                 jax.jit(lambda xs: jax.lax.scan(lambda carry, x: (carry, one(x)), 0, xs)[1])(pairs)):
        for i in range(2):
            check(jax.tree_util.tree_map(lambda array: array[i], both), slice(i * half, (i + 1) * half))  # noqa: B023


@pytest.mark.parametrize("kind", ["numeric", "numeric in the relation layout"])
def test_numbers_of_every_kind(kind, kinds, place):
    """Among them denormal ones, which XLA and torch.set_flush_denormal read as zero where they compute on the CPU."""
    encoder, host, _ = kinds(kind)
    arrays = host.as_dict("numpy")
    dtype, count = arrays["numeric_values"].dtype, len(arrays["numeric_values"])
    tiny, bits = np.finfo(dtype).smallest_subnormal, np.dtype(f"u{dtype.itemsize}")
    values = np.resize(np.array([0.0, -0.0, np.nan, -np.nan, np.inf, -np.inf, tiny, -tiny, 3 * tiny, 1000 * tiny, 1.0,
                                 0.1, np.finfo(dtype).tiny, np.finfo(dtype).max], dtype), count)
    values.view(bits)[::15] = 0x7F800123 if dtype == np.float32 else 0x7FF0000000000123  # another NaN
    host = encoding.FlatBatch.from_arrays(host.schema, {**arrays, "numeric_values": values})
    given = [place.of(encoder, host), *([] if place.framework == "NumPy" else [place.of(encoder, host, spare=3)])]
    calls = partial(wl.refine, rounds=2), wl.stable, partial(wl.stable, neighbors="set")
    want = [(call, call(host)) for call in calls]
    flush = contextlib.nullcontext()
    if place.name == "torch, CPU":
        import torch

        flush = contextlib.ExitStack()
        if torch.set_flush_denormal(True):
            flush.callback(torch.set_flush_denormal, False)
    with flush:
        got = [[call(batch) for call, _ in want] for batch in given]
        again = [call(host) for call, _ in want]
    for (call, first), second in zip(want, again, strict=True):
        assert all(np.array_equal(x, y) for x, y in zip(first, second, strict=True))
    for batch, results in zip(given, got, strict=True):
        for (_, expected), colors in zip(want, results, strict=True):
            if place.framework == "NumPy":
                assert all(np.array_equal(x, y) for x, y in zip(expected, colors, strict=True))
            else:
                assert_colors(colors, wanted(expected, extents_of(batch)), place.device)


@pytest.mark.parametrize("outputs", [("simple",), ("relations", "simple")])
def test_the_simple_graphs_that_a_device_does_not_encode(outputs):
    import mymyr

    counters = mymyr.Task.from_text(ROOT / "tests/data/numeric_tasks/cs-counters.txt")
    task = text_task(BLOCKS)
    for encoder, batch in (
            (encoding.FlatRelationEncoder(counters, outputs=outputs), [counters.initial_state]),
            (encoding.FlatHorizonEncoder(task, horizon_mode="full", outputs=outputs),
             encoding.horizon(task, rows(task, steps=1), depth=1))):
        with pytest.raises(ValueError, match=SIMPLE_ON_DEVICES.error):
            layout_of(encoder)
        assert wl.stable(encoder.encode(batch)).graph.all()


def test_suites(suite, place):  # noqa: F811
    """The batch of a suite's encoder, or the observation of environments over one."""
    tables, states, ids = suite
    encoder = encoding.SuiteEncoder(tables, include_actions=False)
    if place.framework == "JAX":
        from mymyr.rl import jax as rj

        room = {"graphs": 6, "entities": 400, "args": 3000}
        env = rj.Env(tables, device=place.platform.lower(), max_steps=3, observation=encoder.encoders,
                     obs_capacities=room)
        import jax

        _, observation = env.reset(jax.random.key(3), 6)
        states = np.asarray(observation.states)
        states = states.astype(np.uint32).view(np.uint64) if states.dtype == np.uint32 else states.view(np.uint64)
        ids, batch = np.asarray(observation.task_ids), observation.encoding
        parts = dict(enumerate(batch.batches))
    else:
        batch = encoder.encode(place.put(states), place.put(ids))
        parts = dict(batch.items())
    host = encoder.encode(np.ascontiguousarray(states), np.asarray(ids, np.int32))
    labels = {d: np.arange(part.num_graphs) % 2 for d, part in host.items()}
    for call in (lambda b: wl.refine(b, 2), lambda b: wl.stable(b, 2), lambda b: wl.stable(b, 2, variant="oblivious")):
        colors = call(batch)
        assert set(colors) >= set(host)
        for d, part in host.items():
            assert_same_colors(place, part, parts[d], call)
            np.testing.assert_array_equal(np.asarray(colors[d].graph.cpu() if place.framework == "torch" else
                                                     colors[d].graph),
                                          np.asarray(call(parts[d]).graph.cpu() if place.framework == "torch" else
                                                     call(parts[d]).graph))
    got = wl.hierarchy(batch, {d: labels.get(d, []) for d in parts})
    want = wl.hierarchy(host, labels)
    for d in host:
        assert_same_hierarchy(want[d], got[d])


# ------------------------------------------------------------------------------------------------ calls in functions


CALLS_OF = dict(zip(CALLS, ("refine", "stable", "hierarchy", "conflicts"), strict=True))
each_call = pytest.mark.parametrize("name", CALLS, ids=CALLS_OF.values())


@pytest.fixture(scope="module")
def few(kinds):
    """An encoder and a host batch of a few graphs, on which every step is quick."""
    return kinds("preset")[:2]


def colored(batch, call):
    """All colours of a call, in every variant."""
    return [colors for how in every_way() for colors in
            (wl.refine(batch, 2, **how) if call == "refine" else wl.stable(batch, **how))]


def on_the_host(batch, call):
    """A call that reads its arguments on the host."""
    if call == "hierarchy":
        return wl.hierarchy(batch)
    return wl.conflicts(wl.stable(batch).graph, np.zeros(len(batch.num_objects), np.int64))


def assert_all_colors(got, encoder, host, batch, call, device):
    want = [each for how in every_way()
            for each in wanted((wl.refine(host, 2, **how) if call == "refine" else wl.stable(host, **how)),
                               extents_of(batch))]
    names = ("graph", "entity", "tuple", *(("status",) if call == "refine" else ("round", "status")))
    assert len(got) == len(want)
    for i, (mine, other) in enumerate(zip(got, want, strict=True)):
        kind = wl.Refinement if call == "refine" else wl.Stable
        fields = dict.fromkeys(names)
        name = names[i % len(names)]
        assert_colors(kind(**{**fields, name: mine}), [other if each == name else None for each in names], device)


@each_call
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("how", ["jit", "scan", "vmap"])
def test_calls_that_jax_transforms(name, device, how, few):
    jax = pytest.importorskip("jax")
    device, call = jax_device_or_skip(device), CALLS_OF[name]
    encoder, host = few
    batch = jax_of(encoder, host, device, spare=2)
    one = jax.tree_util.tree_map(lambda array: array[None], batch)

    def transformed(function):
        if how == "jit":
            return jax.jit(function)(batch)
        out = (jax.lax.scan(lambda carry, b: (carry, function(b)), 0, one)[1] if how == "scan" else
               jax.vmap(function)(one))
        return jax.tree_util.tree_map(lambda array: array[0], out)

    no = CALLS[name].get(TRANSFORMED)
    if no is None:
        assert_all_colors(jax.device_put(transformed(lambda b: colored(b, call)), device), encoder, host, batch, call,
                          device)
        return
    with pytest.raises(ValueError, match=no.error.format(call=call) + "a function that JAX transforms"):
        transformed(lambda b: on_the_host(b, call))


@each_call
def test_calls_in_a_cuda_graph_capture(name, few):
    torch = pytest.importorskip("torch")
    device, call = device_or_skip("cuda"), CALLS_OF[name]
    encoder, host = few
    batch = tensors_of(encoder, host, device, spare=2)
    colored(batch, "stable")  # uploads the rules
    no, graph = CALLS[name].get(CAPTURE), torch.cuda.CUDAGraph()
    with cuda_graph(graph):
        if no is None:
            out = colored(batch, call)
        else:
            batch.entity_offsets + 1  # torch warns of a graph without kernels
            with pytest.raises(ValueError, match=no.error.format(call=call) + "a CUDA graph capture"):
                on_the_host(batch, call)
    if no is None:
        graph.replay()
        torch.cuda.synchronize()
        assert_all_colors(out, encoder, host, batch, call, device)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@each_call
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_calls_that_torch_compiles(name, device, few):
    torch = pytest.importorskip("torch")
    device, call = device_or_skip(device), CALLS_OF[name]
    encoder, host = few
    batch = tensors_of(encoder, host, device, spare=2)
    no = CALLS[name].get(COMPILE)
    torch._dynamo.reset()
    try:
        if isinstance(no, Except):
            compiled = torch.compile(partial(colored, call=call), fullgraph=True, backend="aot_eager")
            assert_all_colors(compiled(batch), encoder, host, batch, call, device)
            with pytest.raises(Exception) as error:
                compiled(host)
            assert no.error in str(error.value)
            return
        message = no.error.format(call=call).removeprefix("^") + "a function that torch.compile traces"
        with pytest.raises(Exception) as error:
            torch.compile(partial(on_the_host, call=call), fullgraph=True, backend="eager")(batch)
        assert re.search(message, str(error.value))
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_suites_in_functions_that_jax_transforms(device, few):
    jax = pytest.importorskip("jax")
    from mymyr.rl.jax import SuiteObservation

    device = jax_device_or_skip(device)
    encoder, host = few
    parts = tuple(jax_of(encoder, host, device, spare=k) for k in (2, 5))
    got = jax.jit(lambda observation: wl.stable(observation, 2))(SuiteObservation(parts, None, None))
    assert list(got) == [0, 1]
    for d, part in enumerate(parts):
        assert_colors(got[d], wanted(wl.stable(host, 2), extents_of(part)), device)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_suites_in_functions_that_torch_compiles(device, few):
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import SuiteObservation

    device = device_or_skip(device)
    encoder, host = few
    parts = tuple(tensors_of(encoder, host, device, spare=k) for k in (2, 5))
    torch._dynamo.reset()
    try:
        got = torch.compile(lambda observation: wl.stable(observation, 2), fullgraph=True, backend="aot_eager")(
            SuiteObservation(parts, None, None))
    finally:
        torch._dynamo.reset()
    assert list(got) == [0, 1]
    for d, part in enumerate(parts):
        assert_colors(got[d], wanted(wl.stable(host, 2), extents_of(part)), device)


# ------------------------------------------------------------------------------------------------ sets of batches


def test_a_hierarchy_of_batches_from_several_frameworks(kinds):
    encoder, host, _ = kinds("graphs")
    places = []
    for name in PLACES[1:]:
        with contextlib.suppress(pytest.skip.Exception):
            places.append(Place(name))
    if not places:
        pytest.skip("needs torch or JAX")
    batches = [host, *(place.of(encoder, host, spare=k) for k, place in enumerate(places))]
    for of in ("graph", "g"):
        count = len(batches) * len(wl.hierarchy(host, of=of).classes())
        labels = np.arange(count) % 4
        assert_same_hierarchy(wl.hierarchy([host] * len(batches), labels, of=of, k=3),
                              wl.hierarchy(batches, labels, of=of, k=3))


@pytest.mark.parametrize("kind", ["graphs", "virtual nodes", "history in the relation layout"])
def test_hierarchies_with_batches_without_graphs(kind, kinds, place):
    encoder, host, case = kinds(kind)

    def none(value):
        return moved(value, lambda array: array[:0])

    empty = encoder.encode(*none(case.args), **none(case.options))
    for of in items_of(host):
        for room in ({}, {"spare": 3}, {"spare": 0}):
            nothing, some = place.of(encoder, empty, **room), place.of(encoder, host, spare=2)
            for want, got in ((empty, nothing), ([empty], [nothing]), ([empty, host, empty], [nothing, some, nothing])):
                labels = np.arange(len(wl.hierarchy(want, of=of).classes())) % 3
                assert_same_hierarchy(wl.hierarchy(want, labels, of=of), wl.hierarchy(got, labels, of=of))


def test_the_batches_of_an_iterable_are_compared_where_they_are_live(kinds, place, monkeypatch):
    """What a batch has behind its graphs may differ from pass to pass, and only the graphs of the batch count."""
    if place.framework == "NumPy":
        pytest.skip("a host batch has nothing behind its graphs")
    import wl_support

    encoder, host, case = kinds("graphs")
    labels = np.arange(2 * host.num_graphs) % 4

    class Encoded:
        def __init__(self, *batches):
            self.batches, self.passes = batches, 0

        def __iter__(self):
            self.passes += 1
            monkeypatch.setattr(wl_support, "GARBAGE", self.passes)
            for batch in self.batches:
                yield place.of(encoder, batch, spare=5)

    lazy = Encoded(host, host)
    assert_same_hierarchy(wl.hierarchy([host, host], labels), wl.hierarchy(lazy, labels))
    assert lazy.passes == 4

    class Changing(Encoded):
        def __iter__(self):
            self.passes += 1
            yield place.of(encoder, self.batches[min(self.passes, 2) - 1], spare=5)

    fewer = {name: (np.minimum(count, 1), objects) for name, (count, objects) in case.options["inputs"].items()}
    few = encoder.encode(*case.args, inputs=fewer)
    with pytest.raises(ValueError, match="mymyr: wl: .*the iterable must give the same batches each time"):
        wl.hierarchy(Changing(host, few))


def test_what_a_hierarchy_refuses(kinds, place):
    if place.framework == "NumPy":
        pytest.skip("the refusals of host batches are in test_wl.py")
    encoder, host, _ = kinds("graphs")
    good = place.of(encoder, host, spare=2)
    for bits, why in ((1, "the batch overflowed its capacities, so its arrays are all zero: encode it with the "),
                      (2, "the batch overflowed its index type, .* index_dtype='int64'"),
                      (4, "a row of the batch was invalid"), (5, "a row of the batch was invalid")):
        bad = place.of(encoder, host, spare=2, overflow=bits)
        with pytest.raises(ValueError, match=f"^mymyr: wl: {why}"):
            wl.hierarchy(bad)
        with pytest.raises(ValueError, match=f"^mymyr: wl: batch 1: {why}"):
            wl.hierarchy([good, bad])
    with pytest.raises(ValueError) as want:
        wl.hierarchy([host, host], max_entities=2)
    for batches in ([good, good], [place.of(encoder, host)] * 2):
        with pytest.raises(ValueError, match=f"^{re.escape(str(want.value))}$"):
            wl.hierarchy(batches, max_entities=2)
    with pytest.raises(ValueError, match="^mymyr: wl: pool= computes the colours of batches in host memory"):
        wl.hierarchy(good, pool=rl.ThreadPool(2))
    with pytest.raises(ValueError, match="^mymyr: wl: of='target' needs the targets of the encoding"):
        wl.hierarchy(good, of="target")
    with pytest.raises(ValueError, match="^mymyr: wl: ignore leaves out .* that of='e' asks for"):
        wl.hierarchy(good, of="e", ignore=("e",))


class Batches:
    """An iterable of batches that is no list."""

    def __init__(self, *batches):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)


def test_an_error_names_the_batch(few, place):
    """Also that of a batch that cannot be read where the call is, alone, in a list and in any other iterable."""
    if place.framework == "NumPy":
        pytest.skip("the errors of host batches are in test_wl_hierarchy.py")
    encoder, host = few
    good = place.of(encoder, host)
    refused = re.escape(ON_THE_HOST.error.format(call="hierarchy").removeprefix("^mymyr: wl: ").partition(",")[0])

    def refusals(batch, message, error=ValueError):
        for batches, which in ((batch, ""), ([batch], "batch 0: "), ([host, batch], "batch 1: "),
                               ((host, host, batch), "batch 2: "), (Batches(host, batch), "batch 1: ")):
            with pytest.raises(error, match=f"^mymyr: wl: {which}{message}" if which else f"^mymyr: (wl: )?{message}"):
                wl.hierarchy(batches)

    refusals(place.of(encoder, host, spare=1, overflow=1), "the batch overflowed its capacities")
    if place.framework == "JAX":
        import jax

        jax.jit(lambda batch: refusals(batch, refused))(good)
        # the colours of a batch that a traced function closes over are of the trace, too
        jax.jit(lambda x: (refusals(good, refused), refusals(jax.device_get(good), refused), x)[-1])(0)
        return
    import torch

    traced = place.of(encoder, host)
    traced._arrays["relation_args"] = torch._to_functional_tensor(traced._arrays["relation_args"])
    refusals(traced, "'relation_args' must be an array in memory", TypeError)
    if place.platform == "CUDA":
        with cuda_graph(torch.cuda.CUDAGraph()):
            good.entity_offsets + 1  # torch warns of a graph without kernels
            refusals(good, refused)


@pytest.mark.parametrize("kind", ["graphs", "implicit entities", "actions", "collections in the relation layout"])
def test_a_jax_batch_that_was_copied_to_numpy(kind, kinds, place):
    """The arrays of a batch that jax.device_get copied are NumPy's: it has the same colours, made on JAX's default
    device."""
    if place.framework != "JAX":
        pytest.skip("a batch of JAX")
    import jax

    encoder, host, _ = kinds(kind)
    for room in ({}, {"spare": 5}, {"spare": 0, "live": False}):
        batch = place.of(encoder, host, **room)
        with jax.default_device(place.device):
            copied = jax.device_get(batch)
            assert type(copied) is type(batch) and type(copied._arrays["num_objects"]) is np.ndarray
            for of in items_of(host):
                labels = np.arange(len(wl.hierarchy(host, of=of).classes())) % 3
                want = wl.hierarchy(host, labels, of=of)
                assert_same_hierarchy(want, wl.hierarchy(copied, labels, of=of))
                assert_same_hierarchy(want, wl.hierarchy(Batches(copied), labels, of=of))
                assert kind != "graphs" or want.steps[-1].k == 2
            for call in (lambda b: wl.refine(b, 2, 2), lambda b: wl.stable(b, 2)):
                assert_same_colors(place, host, copied, call)


def test_only_the_batches_of_compared_pairs_are_copied(kinds, place, monkeypatch):
    if place.framework == "NumPy":
        pytest.skip("a host batch is not copied")
    from mymyr.encoding import _wl_source

    encoder, host, _ = kinds("graphs")
    copies = []
    native = _wl_source.ArraySource.structures
    monkeypatch.setattr(_wl_source.ArraySource, "structures",
                        lambda self, *pairs: copies.append(self.batch) or native(self, *pairs))
    batches = [place.of(encoder, host, spare=k) for k in range(3)]
    count = host.num_graphs
    # the graphs of one batch have a label each, and those of the others the class
    plain = wl.hierarchy([host] * 3)
    labels = plain.classes().astype(np.int64)
    assert wl.hierarchy(batches, labels).needed is not None and not copies
    twice = np.flatnonzero(np.bincount(plain.classes()[:count]) > 1)
    assert len(twice)
    first, second = np.flatnonzero(plain.classes()[:count] == twice[0])[:2]
    labels[[first, count + first, 2 * count + first]] = 1000
    h = wl.hierarchy(batches, labels)
    assert h.pairs().tolist() == [[first, second]] and h.same_graph.tolist() == [1]
    assert copies == batches[:1]


def test_the_graphs_of_the_pairs_are_read_without_a_batch_in_host_memory(kinds, place, monkeypatch):
    """A batch of a framework is not checked array by array for the few graphs that are compared."""
    if place.framework == "NumPy":
        pytest.skip("a host batch is there")
    from mymyr.encoding import _wl_source

    encoder, host, _ = kinds("graphs")
    labels = np.arange(host.num_graphs) % 4
    want, batch = wl.hierarchy(host, labels), place.of(encoder, host, spare=2)
    monkeypatch.setattr(_wl_source.ArraySource, "_copy", lambda self: pytest.fail("the whole batch is copied"))
    got = wl.hierarchy(batch, labels)
    assert len(got.same_graph) and set(got.same_graph.tolist()) <= {0, 1}
    assert_same_hierarchy(want, got)


# ------------------------------------------------------------------------------------------------ limits and options


def test_a_graph_alone_in_its_class_does_not_count(place):
    """The largest graph is told from the others at level 1, so max_entities leaves it alone: a batch is refined for the
    graphs that share a class, on every kind of arrays."""
    arena, arities = Arena(9), {"e": 2}
    encoder = arena.encoder(arities)
    host = arena.encode([(9, False, ring(*range(9))), (6, False, ring(*range(6))),
                         (6, False, ring(0, 1, 2) + ring(3, 4, 5))], arities)
    want = wl.hierarchy(host, max_entities=6)
    assert [step.classes for step in want.steps] == [2, 2, 3]
    for room in ({}, {"spare": 2}, {"spare": 0, "live": False}):
        assert wl.hierarchy(place.of(encoder, host, **room), max_entities=6).steps == want.steps
    with pytest.raises(ValueError, match="^mymyr: wl: graph 0 has 9 entities, k=2 takes graphs of up to 6"):
        wl.stable(place.of(encoder, host), 2, max_entities=6)  # which refines the classes of one graph too


def test_the_level_that_refuses_a_graph(place):
    """Level 3 goes through level 2: the error names the level whose limit the graph is above, and that limit."""
    arena, arities = Arena(600), {"e": 2}
    encoder = arena.encoder(arities)
    host = arena.encode([(100, False, ring(*range(100))), (600, False, ring(*range(600)))], arities)
    batch = place.of(encoder, host)
    for k, limit, message in ((3, None, "graph 0 has 100 entities, k=3 takes graphs of up to 64"),
                              (3, 100, "graph 1 has 600 entities, k=2 takes graphs of up to 512"),
                              (2, 599, "graph 1 has 600 entities, k=2 takes graphs of up to 599")):
        errors = []
        for given in (host, batch):
            with pytest.raises(ValueError, match=f"^mymyr: wl: {message}") as error:
                wl.stable(given, k, variant="oblivious", max_entities=limit)
            errors.append(str(error.value))
        assert errors[0] == errors[1]


@pytest.mark.parametrize("options, message", [
    ({"tuples": 0}, "tuples must be a bool, not int"),
    ({"tuples": "no"}, "tuples must be a bool, not str"),
    ({"tuples": None}, "tuples must be a bool, not NoneType"),
    *(({name: None}, f"{name} must not be None") for name in ("k", "variant", "ignore", "neighbors", "threads")),
    ({"k": "1"}, "k must be an int, not str"),
    ({"variant": 2}, "variant must be 'folklore' or 'oblivious', got 2"),
    ({"neighbors": ["set"]}, "neighbors must be 'multiset' or 'set', got ['set']"),
    ({"ignore": (1,)}, "ignore must be a collection of strings, not of int"),
], ids=lambda value: next(iter(value)) if isinstance(value, dict) else "")
def test_options_of_a_wrong_type(options, message, few, place):
    encoder, host = few
    batch = place.of(encoder, host)
    for call in (partial(wl.stable, **options), partial(wl.refine, rounds=1, **options)):
        for given in (host, batch):
            with pytest.raises((TypeError, ValueError)) as error:
                call(given)
            assert str(error.value) == f"mymyr: wl: {message}"
    for given in (host, batch):
        with pytest.raises(TypeError, match="^mymyr: wl: rounds must not be None$"):
            wl.refine(given, None)
        assert wl.stable(given, tuples=np.bool_(False)).tuple is None


def test_labels_and_batches_that_a_hierarchy_does_not_take(few, place):
    encoder, host = few
    batch = place.of(encoder, host)
    colors, labels = wl.stable(batch).graph, np.zeros(host.num_graphs, np.int64)
    for given in (({0: colors}, labels), (colors, {0: labels})):
        with pytest.raises(TypeError, match="mymyr: wl: conflicts takes the (colours|labels) of one domain"):
            wl.conflicts(*given)
    if place.framework == "NumPy":
        return
    if place.framework == "torch":
        import torch
        from mymyr.rl.torch import SuiteObservation

        domain, index = torch.zeros(host.num_graphs, dtype=torch.int32), None
    else:
        import jax
        from mymyr.rl.jax import SuiteObservation

        domain, index = np.zeros(host.num_graphs, np.int32), None
        two = [place.of(encoder, host, spare=1)] * 2
        several = jax.tree_util.tree_map(lambda *arrays: jax.numpy.stack(arrays), *two)
        with pytest.raises(ValueError, match="stacked: give hierarchy a list of its batches"):
            wl.hierarchy(several)
        each = [jax.tree_util.tree_map(lambda array: array[i], several) for i in range(2)]  # noqa: B023
        assert_same_hierarchy(wl.hierarchy([host] * 2, np.arange(2 * host.num_graphs) % 2),
                              wl.hierarchy(each, np.arange(2 * host.num_graphs) % 2))
    observation = SuiteObservation((batch,), domain, index)
    flat = np.arange(host.num_graphs) % 2
    with pytest.raises(TypeError, match=re.escape("{d: labels[batch.domain == d] for d in range(len(batch.batches))}")):
        wl.hierarchy(observation, flat)
    got = wl.hierarchy(observation, {d: flat[np.asarray(observation.domain) == d]
                                     for d in range(len(observation.batches))})
    assert_same_hierarchy(wl.hierarchy(host, flat), got[0])


# ------------------------------------------------------------------------------------------------ waits and threads


def test_the_waits_of_a_hierarchy(kinds, place):
    """They are one wait of the hierarchy for the guard, whatever it calls itself."""
    if place.platform != "CUDA":
        pytest.skip("only a device is waited for")
    import mymyr.cuda

    refused = "^mymyr: encoding.wl.hierarchy waits for the device"
    encoder, host, _ = kinds("graphs")
    batches = [place.of(encoder, host), place.of(encoder, host, spare=3)]
    labels = np.arange(2 * host.num_graphs) % 4
    for of in ("graph", "g"):
        items = labels if of == "graph" else None
        wl.hierarchy(batches, items, of=of)  # uploads the rules
        for batch in batches:
            wl.hierarchy(batch, of=of)
            with mymyr.cuda.sync_debug_mode("error"), pytest.raises(RuntimeError, match=refused):
                wl.hierarchy(batch, of=of)
        before = mymyr.cuda.sync_count()
        got = wl.hierarchy(batches, items, of=of)
        assert mymyr.cuda.sync_count() > before
        assert_same_hierarchy(wl.hierarchy([host, host], items, of=of), got)


def test_hierarchies_of_shared_batches_in_many_threads(kinds, place):
    """The first calls of the rules of the names to ignore and the later ones from sixteen threads, which share a pool
    where the batches are in host memory."""
    encoder, host, _ = kinds("graphs")
    batches = [host, place.of(encoder, host), place.of(encoder, host, spare=4)]
    labels = np.arange(3 * host.num_graphs) % 4
    calls = [{"of": of, "ignore": ignore, "k": k} for of in ("graph", "g") for ignore in ((), ("p",), ("p", "f"))
             for k in (1, 3)]
    for call in calls:
        call["labels"] = labels if call["of"] == "graph" else None
    want = [wl.hierarchy([host] * 3, **call) for call in calls]
    shared = {"pool": rl.ThreadPool(3)} if place.framework == "NumPy" else {}
    meeting = threading.Barrier(16)

    def run(i):
        meeting.wait()
        at = (i % len(calls), (i + 5) % len(calls))
        return [(k, wl.hierarchy(batches, **calls[k], **shared)) for k in at]

    with ThreadPoolExecutor(16) as pool:
        for results in pool.map(run, range(16)):
            for k, got in results:
                assert_same_hierarchy(want[k], got)
