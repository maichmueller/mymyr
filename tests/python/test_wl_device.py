"""mymyr.encoding.wl on the tensors of a batch, on the CPU and on a CUDA device: refine and stable give the colours of
the batch in host memory bit for bit, over every kind of batch and in every variant; what is not live and what a graph
above the limit gets; which calls wait for the device; captured and compiled calls; the rules and the ops.

The tests of a CUDA device run only when a GPU is made visible explicitly (conftest.py hides GPUs by default)."""

import contextlib
import gc
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")

from conftest import cuda_graph, no_garbage_collection, no_host_waits, text_task  # noqa: E402
from mymyr import encoding  # noqa: E402
from mymyr.encoding import _wl_call, _wl_torch, wl  # noqa: E402
from mymyr.encoding._device import DeviceFlatBatch, layout_of  # noqa: E402
from test_wl import ARITIES, BLOCKS, Arena, every_way, random_graph, ring, rows, way_id  # noqa: E402
from wl_support import (  # noqa: E402
    KINDS,
    assert_colors,
    assert_host_colors,
    cases,
    device_or_skip,
    extents_of,
    outcome,
    tensors_of,
    wanted,
)

SETTLED = (3, False, [("e", (0, 1)), ("e", (1, 2))])


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    return device_or_skip(request.param)


@pytest.fixture
def cuda():
    return device_or_skip("cuda")


@pytest.fixture(scope="module")
def kinds():
    """The encoder and the host batch of each kind, made at the first use."""
    made = cases()
    return lambda kind: made(kind)[:2]


@pytest.fixture(scope="module")
def arena():
    return Arena(6)


def calls_of(how, **options):
    """refine and stable as functions of a batch."""
    return (lambda b: wl.refine(b, 2, **how, **options), lambda b: wl.stable(b, **how, **options))


def stable_call(batch, how, max_entities=None):
    """The handle of the rule of ``stable``, its arrays and its options for the ops."""
    return _wl_torch._checked(batch._layout, True, how["k"], how["variant"], (), how["neighbors"], rounds=0,
                              max_rounds=None, max_entities=max_entities, threads=1)


# ------------------------------------------------------------------------------------------------ the colours


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_batch_has_the_colors_of_the_host(kind, kinds, device):
    encoder, batch = kinds(kind)
    exact = tensors_of(encoder, batch, device)
    roomy = {live: tensors_of(encoder, batch, device, spare=7, live=live) for live in (True, False)}
    colored = 0
    for how in every_way():
        for call in calls_of(how):
            host = assert_host_colors(encoder, batch, exact, call)
            if isinstance(host, str):  # a graph too large for level 3, which a batch with room has in its status
                assert how["k"] == 3 and "k=3 takes graphs of up to 64" in host
                continue
            colored += 1
            assert_host_colors(encoder, batch, roomy[True], call)
    assert colored >= 12
    # without a count of the graphs the ones past the batch are read: give them the offsets of empty graphs
    assert roomy[False].device_graphs is None
    length = encoding.tuple_relation(exact).shape[0] if layout_of(encoder).emits_relations else extents_of(exact)[2]
    assert wl.stable(exact).tuple.shape == (length,)


@pytest.mark.parametrize("how", every_way(), ids=way_id)
def test_graphs_of_every_size_in_one_batch(how, device):
    """Graphs of 0 to 512 entities at level 2 and of up to 64 at level 3 (the largest ones for the oblivious variant
    alone), next to each other in one batch."""
    sizes = {1: (0, 1, 2, 31, 33, 200, 512), 2: (0, 1, 2, 5, 31, 32, 33, 63, 64, 65, 130, 257, 512),
             3: (0, 1, 2, 3, 8, 15, 16, 17, 31, 33, 48, 64)}[how["k"]]
    if how["k"] == 2 and how["variant"] == "folklore" and how["neighbors"] == "set":
        sizes = sizes[:-2]
    rng = random.Random(how["k"])
    large = Arena(max(sizes))
    graphs = []
    for n in sizes:
        covers = [("e", pair) for pair in zip(range(n), rng.sample(range(n), n))]
        covers += [("g", (a, b, (a + b) % n)) for a, b in zip(range(n), rng.sample(range(n), n))]
        graphs.append((n, n % 2 == 1, covers))
        if n > 1:
            graphs.append((n, False, ring(*range(n // 2)) + ring(*range(n // 2, n))))
    rng.shuffle(graphs)
    encoder, batch = large.encoder(ARITIES), large.encode(graphs, ARITIES)
    tensors = tensors_of(encoder, batch, device)
    for call in (lambda b: wl.refine(b, 1, threads=4, **how), lambda b: wl.stable(b, threads=4, **how)):
        assert not isinstance(assert_host_colors(encoder, batch, tensors, call), str)


@pytest.mark.parametrize("how", every_way(), ids=way_id)
def test_options_are_those_of_a_host_batch(how, arena, kinds, device):
    rng = random.Random(5)
    graphs = [random_graph(rng, 6) for _ in range(40)]
    encoder, batch = arena.encoder(ARITIES), arena.encode(graphs, ARITIES)
    tensors = tensors_of(encoder, batch, device)
    for options in ({"ignore": ("e",)}, {"ignore": iter(["p", "g"])}, {"tuples": False}):
        options = {name: tuple(value) if name == "ignore" else value for name, value in options.items()}
        for call in calls_of(how, **options):
            assert_host_colors(encoder, batch, tensors, call)
    for rounds in (1, 2, 3):
        call = lambda b: wl.stable(b, max_rounds=rounds, **how)  # noqa: B023, E731
        assert_host_colors(encoder, batch, tensors, call)
    cut = wl.stable(tensors, max_rounds=1, **how)
    assert int(cut.status) == 8 and bool((cut.round == -1).any()) and cut.status.shape == ()
    encoder, batch = kinds("numeric")
    for ignore in (("numeric_values",), ("goals",)):
        assert_host_colors(encoder, batch, tensors_of(encoder, batch, device),
                           lambda b: wl.stable(b, ignore=ignore, **{**how, "k": min(how["k"], 2)}))  # noqa: B023


@pytest.mark.parametrize("live", [0, 1, 20, 40])
def test_only_live_graphs_have_colors(live, arena, device):
    rng = random.Random(6)
    graphs = [random_graph(rng, 6) for _ in range(40)]
    for layout in ("graph", "relation"):
        encoder = arena.encoder(ARITIES, layout=layout)
        some = arena.encode(graphs[:live], ARITIES, layout=layout)
        tensors = tensors_of(encoder, some, device, spare=40 - live)
        for how in every_way():
            for call in calls_of(how):
                assert_host_colors(encoder, some, tensors, call)


def test_a_batch_without_graphs_or_entities(arena, device):
    for graphs in ([], [(0, False, [])], [(0, True, []), (0, False, [])]):
        encoder, batch = arena.encoder(ARITIES), arena.encode(graphs, ARITIES)
        for how in every_way():
            for call in calls_of(how):
                assert_host_colors(encoder, batch, tensors_of(encoder, batch, device), call)
                assert_host_colors(encoder, batch, tensors_of(encoder, batch, device, spare=3), call)


@pytest.mark.parametrize("bits", [1, 2, 4, 5])
def test_a_batch_that_overflowed_has_its_bits_and_no_colors(bits, arena, device):
    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED, (2, True, [])], ARITIES)
    tensors = tensors_of(encoder, batch, device, spare=2, overflow=bits)
    for how in every_way():
        for call in calls_of(how):
            colors = call(tensors)
            assert int(colors.status) == bits
            assert not any(bool(x.any()) for x in colors[:3])
            assert not hasattr(colors, "round") or bool((colors.round == -1).all())


@pytest.mark.parametrize("spare", [None, 3])
def test_an_entity_capacity_below_the_entities_gives_no_colors(spare, kinds, device):
    """Of implicit entity arrays the batch alone knows the extent. One that is too small is a batch above its
    capacities: nothing is written where the results have no room."""
    encoder, batch = kinds("implicit entities")
    entities = int(batch.entity_offsets[-1])
    tensors = tensors_of(encoder, batch, device, spare=spare)
    for capacity in (entities - 1, 1, 0):
        tensors._entity_capacity = capacity
        for how in every_way():
            for call in calls_of(how):
                colors = call(tensors)
                assert int(colors.status) == 1 and colors.entity.shape[-1] == capacity
                assert not any(bool(x.any()) for x in colors[:3])
                assert not hasattr(colors, "round") or bool((colors.round == -1).all())
        with pytest.raises(ValueError, match="mymyr: wl: the batch has more entities than the entity_capacity= that"):
            wl.hierarchy(tensors)
    tensors._entity_capacity = entities - 1
    if spare is None:  # an exact batch whose graphs may be above a limit is waited for, and raises
        with pytest.raises(ValueError, match="mymyr: wl: the batch has more entities than the entity_capacity= that"):
            wl.stable(tensors, 2, max_entities=1)
    tensors._entity_capacity = entities
    assert_host_colors(encoder, batch, tensors, lambda b: wl.stable(b, 2))


@pytest.mark.parametrize("how", every_way((1, 2)), ids=way_id)
@pytest.mark.parametrize("options", [{}, {"layout": "relation", "index_dtype": "int64"}], ids=["graph", "relation"])
def test_large_graphs_beside_small_ones(options, how, device):
    """Level 1 has workers of many lanes for the large graphs of a batch and of few for the others."""
    rng = random.Random(4)
    sizes = [3, 191, 192, 193, 700, 0, 1500, 300, 1, 194] if how["k"] == 1 else [3, 191, 192, 193, 0, 300, 1]
    large = Arena(max(sizes))
    graphs = []
    for n in sizes:
        cut = n // 3
        edges = [("e", pair) for pair in zip(range(n), rng.sample(range(n), n))]
        edges += [("g", (0, a, b)) for a, b in zip(range(n), rng.sample(range(n), n))]
        graphs.append((n, n % 2 == 1, edges))
        graphs.append((n, False, ring(*range(cut)) + ring(*range(cut, n)) if cut else []))
        graphs.append((n, False, [("p", (e,)) for e in range(n)]))  # every entity alike, and settled for none
    encoder, batch = large.encoder(ARITIES, **options), large.encode(graphs, ARITIES, **options)
    variants = [{"max_rounds": 2}, {"ignore": ("e",)}, {"tuples": False}]
    if how["k"] == 2 and (how["variant"], how["neighbors"]) == ("folklore", "set"):
        variants = []  # these colours take the host long
    for tensors in (tensors_of(encoder, batch, device), tensors_of(encoder, batch, device, spare=900)):
        for more in ({}, *variants):
            call = lambda b: wl.stable(b, threads=4, **more, **how)  # noqa: B023, E731
            assert not isinstance(assert_host_colors(encoder, batch, tensors, call), str)
        assert_host_colors(encoder, batch, tensors, lambda b: wl.refine(b, 1, threads=4, **how))


def test_threads_reach_the_calls_in_host_memory(arena, monkeypatch):
    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED], ARITIES)
    tensors = tensors_of(encoder, batch, torch.device("cpu"))
    given, lookup = [], _wl_torch.lookup

    class Recorded:
        """A rule whose native run notes its threads."""

        def __init__(self, rule):
            self.arrays, self.at, self.extents = rule.arrays, rule.at, rule.extents
            self.native, self.real = self, rule.native

        def run(self, *arguments):
            given.append(arguments[-1])
            return self.real.run(*arguments)

    monkeypatch.setattr(_wl_torch, "lookup", lambda handle: Recorded(lookup(handle)))
    wl.refine(tensors, 1, threads=3)
    wl.stable(tensors, 2, threads=5)
    wl.hierarchy(tensors, threads=2)
    assert given[:2] == [3, 5] and len(given) > 2 and set(given[2:]) == {2}


def test_the_encoder_on_a_device_and_its_capacities(cuda):
    """What encode() gives for rows in device memory, exact and with capacities it fits and does not."""
    task = text_task(BLOCKS)
    states = rows(task, steps=4)
    given = torch.from_numpy(states.view(np.int64)).to(cuda)
    for options in ({}, {"layout": "relation", "index_dtype": "int64"}, {"entity_arrays": "auto", "nullary": "omit",
                                                                        "include_actions": False}):
        encoder = encoding.FlatRelationEncoder(task, **options)
        host = encoder.encode(states)
        room = {"graphs": len(states), "entities": int(host.entity_offsets[-1]) + 11,
                "args": len(host.relation_args) + 13}
        for batch in (encoder.encode(given), encoder.encode(given, capacities=room)):
            for how in every_way((1, 2)):
                for call in calls_of(how):
                    assert_host_colors(encoder, host, batch, call)
        small = encoder.encode(given, capacities={**room, "entities": 5})
        assert int(wl.stable(small, 2).status) == 1 and not bool(wl.stable(small, 2).graph.any())


def test_batches_of_a_call_and_of_a_suite(device):
    task = text_task(BLOCKS)
    states = rows(task, steps=3)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False)
    host = encoder.encode(states)
    handle = rt.register(encoder)
    try:
        operands = [None] * (len(encoder.signature["operands"]) + 1)
        operands[[op["name"] for op in encoder.signature["operands"]].index("states")] = (
            torch.from_numpy(states.view(np.int64)).to(device))
        live = torch.tensor([len(states) - 2], device=device)
        for count in (None, live):
            operands[-1] = count
            room = [len(host.entity_role) + 5, len(host.relation_args) + 9, 0, 0]
            batch = DeviceFlatBatch.from_call(encoder, rt.encode_flat_v2(handle, operands, room), room[0], count)
            part = host if count is None else encoder.encode(states[:-2])
            for how in every_way((1, 2)):
                for call in calls_of(how):
                    assert_host_colors(encoder, part, batch, call)
    finally:
        rt.unregister(handle)
    parts = (tensors_of(encoder, host, device), tensors_of(encoder, encoder.encode(states[:3]), device))
    colors = wl.stable(rt.SuiteObservation(parts, None, None), 2)
    assert list(colors) == [0, 1]
    for d, part in enumerate(parts):
        assert torch.equal(colors[d].graph, wl.stable(part, 2).graph)


# ------------------------------------------------------------------------------------------------ the limit of a level


@pytest.mark.parametrize("how", every_way((2, 3)), ids=way_id)
def test_the_largest_graph_of_a_level(how, arena, device):
    graphs = [SETTLED, (4, False, ring(0, 1, 2, 3)), (5, True, ring(0, 1, 2, 3, 4)), (6, False, ring(0, 1, 2, 3, 4, 5)),
              (5, False, ring(0, 1, 2, 3, 4))]
    encoder, batch = arena.encoder(ARITIES), arena.encode(graphs, ARITIES)
    exact, roomy = tensors_of(encoder, batch, device), tensors_of(encoder, batch, device, spare=3)
    whole = [wanted(call(batch), extents_of(roomy)) for call in calls_of(how)]
    for call, want in zip(calls_of(how, max_entities=5), whole, strict=True):
        message = outcome(lambda: call(batch))
        assert re.match(f"mymyr: wl: graph 3 has 6 entities, k={how['k']} takes graphs of up to 5: ", message)
        assert outcome(lambda: call(exact)) == message
        got = call(roomy)
        # the graph that is too large has no colours, and the others keep theirs
        want[0][..., 3] = 0
        want[1][..., batch.entity_offsets[3]: batch.entity_offsets[4]] = 0
        offsets = np.asarray(batch.relation_offsets)
        first, last = offsets[3 * encoder.num_relations], offsets[4 * encoder.num_relations]
        want[2][..., first:last] = 0
        if len(want) == 5:
            want[3][3] = -1
        want[-1] = np.int64(1)
        assert_colors(got, want, device)
    for call, want in zip(calls_of(how, max_entities=6), whole, strict=True):
        assert_host_colors(encoder, batch, exact, call)


def test_a_limit_of_level_3_is_none_of_level_2(device):
    large = Arena(70)
    encoder = large.encoder(ARITIES)
    batch = large.encode([(70, False, ring(*range(35)) + ring(*range(35, 70)))], ARITIES)
    tensors = tensors_of(encoder, batch, device)
    for variant in ("oblivious", "folklore"):
        for limit in (None, 69):
            host = outcome(lambda: wl.stable(batch, 3, variant=variant, max_entities=limit))  # noqa: B023
            assert f"graph 0 has 70 entities, k=3 takes graphs of up to {limit or 64}" in host
            assert outcome(lambda: wl.stable(tensors, 3, variant=variant, max_entities=limit)) == host  # noqa: B023
        assert_host_colors(encoder, batch, tensors, lambda b: wl.stable(b, 2, variant=variant))  # noqa: B023


# ------------------------------------------------------------------------------------------------ arguments


@pytest.mark.parametrize("call, message", [
    (lambda b: wl.stable(b, 4), "mymyr: wl: k must be 1, 2 or 3, got 4"),
    (lambda b: wl.stable(b, 2, variant="fwl"), "mymyr: wl: variant must be 'folklore' or 'oblivious', got 'fwl'"),
    (lambda b: wl.refine(b, -1), "mymyr: wl: rounds"),
    (lambda b: wl.stable(b, max_rounds=0), "mymyr: wl: max_rounds"),
    (lambda b: wl.stable(b, 2, max_entities=65_536), "mymyr: wl: max_entities"),
    (lambda b: wl.stable(b, ignore=("nothing",)), "mymyr: wl: ignore names 'nothing'"),
    (lambda b: wl.stable(b, ignore="e"), "mymyr: wl: ignore"),
    (lambda b: wl.stable(b, neighbors="bag"), "mymyr: wl: neighbors"),
    (lambda b: wl.stable(b, threads=-1), "threads"),
])
def test_arguments_are_refused_as_for_a_host_batch(call, message, arena, device):
    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED], ARITIES)
    errors = []
    for given in (batch, tensors_of(encoder, batch, device)):
        with pytest.raises((ValueError, TypeError)) as error:
            call(given)
        errors.append((type(error.value), str(error.value)))
    assert errors[0] == errors[1] and message in errors[0][1]


def test_what_a_batch_of_tensors_does_not_take(arena, device):
    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED], ARITIES)
    tensors = tensors_of(encoder, batch, device)
    from mymyr.rl import ThreadPool
    with pytest.raises(ValueError, match="mymyr: wl: pool= computes the colours of batches in host memory"):
        wl.stable(tensors, pool=ThreadPool(2))
    encoder = encoding.FlatRelationEncoder(text_task(BLOCKS), entity_arrays="auto", nullary="omit",
                                           include_actions=False, goal_derivations=("plain",))
    assert encoder.implicit_entities
    tensors = tensors_of(encoder, encoder.encode(rows(text_task(BLOCKS), steps=1)), device)
    tensors._entity_capacity = None
    with pytest.raises(ValueError, match="mymyr: wl: the batch does not say how many entities it has"):
        wl.stable(tensors)


# ------------------------------------------------------------------------------------------------ waits and captures


def test_which_calls_wait_for_the_device(arena, cuda):
    from mymyr.cuda import sync_count

    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED, (6, False, ring(0, 1, 2, 3, 4, 5))], ARITIES)
    exact, roomy = tensors_of(encoder, batch, cuda), tensors_of(encoder, batch, cuda, spare=3)
    for how in every_way():
        for call in calls_of(how):
            call(exact)  # uploads the rule, once
        with no_host_waits():
            for call in calls_of(how):
                call(roomy)
                call(exact)  # no graph of so few entities is too large
            if how["k"] == 1:
                continue
            wl.stable(roomy, max_entities=5, **how)
        for call in calls_of(how, max_entities=6):
            with no_garbage_collection():
                before = sync_count()
                call(exact)
                assert sync_count() == before + 1
    arities = {**ARITIES, "q": 2}
    first = tensors_of(arena.encoder(arities), arena.encode([SETTLED], arities), cuda, spare=1)
    with no_host_waits(first=True):
        wl.stable(first, 2)


@pytest.mark.parametrize("how", every_way(), ids=way_id)
def test_a_captured_call_reads_other_contents(how, arena, cuda):
    """A CUDA graph over a batch with room for 30 graphs, replayed on other rows, other counts and an overflow."""
    encoder, rng = arena.encoder(ARITIES), random.Random(8)
    graphs = [random_graph(rng, 6) for _ in range(90)]
    parts = [arena.encode(part, ARITIES) for part in (graphs[:30], graphs[30:47], graphs[50:51], [], graphs[60:])]
    room = [max(len(getattr(part, name)) for part in parts) for name in ("entity_role", "relation_args")]

    def filled(part, overflow=0):
        """The batch in arrays of one size for all parts."""
        spare = [30 - part.num_graphs, room[0] - len(part.entity_role), room[1] - len(part.relation_args)]
        whole = tensors_of(encoder, part, cuda, spare=max(spare), overflow=overflow)
        extents = {"entity_role": room[0], "entity_ref": room[0], "relation_args": room[1], "num_objects": 30,
                   "task_ids": 30, "entity_offsets": 31, "relation_offsets": 30 * encoder.num_relations + 1,
                   "relation_arg_offsets": 30 * encoder.num_relations + 1, "relation_counts": 30}
        for name, extent in extents.items():
            if name in whole._arrays:
                whole._arrays[name] = whole._arrays[name][:extent].clone()
        whole._graphs = 30
        return whole

    held = filled(parts[0])
    stream = torch.cuda.Stream()
    calls = (*calls_of(how), lambda b: wl.stable(b, max_rounds=1, tuples=False, **how))
    for call in calls:
        call(held)
    captured = []
    for call in calls:
        graph = torch.cuda.CUDAGraph()
        with no_host_waits(first=True), cuda_graph(graph, stream=stream):
            out = call(held)
        captured.append((call, graph, out))
    for part, overflow in ((parts[1], 0), (parts[4], 0), (parts[2], 0), (parts[0], 3), (parts[3], 0), (parts[0], 0)):
        now = filled(part, overflow)
        for name, array in now._arrays.items():
            held._arrays[name].copy_(array)
        held._sizes.copy_(now._sizes)
        held._device_graphs.copy_(now._device_graphs)
        for call, graph, out in captured:
            graph.replay()
            torch.cuda.synchronize()
            if overflow:
                assert int(out.status) == overflow and not bool(out.graph.any())
            else:
                assert_colors(out, wanted(call(part), extents_of(held), out.tuple is not None), cuda)


@pytest.mark.needs_gil
def test_a_traced_call_reads_no_status(arena, device):
    """The tensors with which torch.func.functionalize and torch.export trace have no memory: the status says there what
    an eager call on an exact batch raises."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED, (6, False, ring(0, 1, 2, 3, 4, 5))], ARITIES)

    def call(arrays):
        tensors = tensors_of(encoder, batch, device)
        tensors._arrays = arrays
        return tuple(wl.stable(tensors, 2, max_entities=5))

    arrays = dict(tensors_of(encoder, batch, device)._arrays)
    with pytest.raises(ValueError, match="k=2 takes graphs of up to 5"):
        call(arrays)
    *_, status = torch.func.functionalize(call)(arrays)
    assert int(status) == 1
    mode = FakeTensorMode()
    graph, *_ = call({name: mode.from_tensor(array) for name, array in arrays.items()})
    assert graph.shape == (2,) and graph.device == device


def test_the_first_call_of_a_rule_is_not_captured(arena, cuda):
    arities = {**ARITIES, "only_here": 2}
    encoder = arena.encoder(arities)
    tensors = tensors_of(encoder, arena.encode([SETTLED], arities), cuda, spare=1)
    with cuda_graph(torch.cuda.CUDAGraph()):
        tensors.entity_offsets + 1  # torch warns of a graph without kernels
        with pytest.raises(ValueError, match="mymyr: encoding.wl: the first call on a device uploads the names of "
                                             "the relations: make one before the CUDA graph capture"):
            wl.stable(tensors)
    wl.stable(tensors)
    with cuda_graph(torch.cuda.CUDAGraph()):
        wl.stable(tensors)


@pytest.mark.parametrize("how", every_way(), ids=way_id)
def test_nothing_is_written_behind_the_scratch(how, kinds, cuda):
    from mymyr._core import _encoding_wl as core

    for kind in ("graphs", "shared statics", "numeric"):
        encoder, batch = kinds(kind)
        for spare in (None, 9):
            tensors = tensors_of(encoder, batch, cuda, spare=spare)
            limit = 500 if how["k"] == 3 else None
            handle, names, call = stable_call(tensors, how, limit)
            rule = rt.lookup(handle)
            arrays = [(a.data_ptr(), a.numel()) for a in _wl_torch._arrays(tensors, names)[:-2]]
            extents = extents_of(tensors)
            request = call.request(True)
            want = wl.stable(tensors, max_entities=limit, **how)
            size = core.scratch_bytes(rule.native, request, arrays, extents)
            scratch = torch.full((size + 8192,), 0xA5, dtype=torch.uint8, device=cuda)
            begin = (scratch.data_ptr() + 255) // 256 * 256
            out = [torch.full((extent,), -7, dtype=dtype, device=cuda) for extent, dtype in zip(
                (*extents, extents[0], extents[0], 2), (torch.int64,) * 3 + (torch.int32, torch.uint8, torch.int64),
                strict=True)]
            sizes = 0 if spare is None else tensors._sizes.data_ptr()
            live = 0 if spare is None else tensors._device_graphs.data_ptr()
            core.enqueue(rule.native, request, arrays, extents, (live, sizes, 0),
                         tuple(o.data_ptr() for o in out), begin, size, cuda.index,
                         torch.cuda.current_stream(cuda).cuda_stream)
            assert bool((scratch[begin - scratch.data_ptr() + size:] == 0xA5).all())
            assert all(torch.equal(a, b) for a, b in zip(out[:4], want[:4], strict=True))
            with pytest.raises(ValueError, match="mymyr: wl: the scratch has"):
                core.enqueue(rule.native, request, arrays, extents, (live, sizes, 0),
                             tuple(o.data_ptr() for o in out), begin, size - 1, cuda.index,
                             torch.cuda.current_stream(cuda).cuda_stream)


# ------------------------------------------------------------------------------------------------ rules


def test_encoders_of_equal_schemas_share_a_rule(arena):
    def handle(encoder, ignore=(), neighbors="multiset"):
        rule = _wl_call.rule_of(layout_of(encoder), ignore, neighbors)
        assert _wl_torch._handle(rule) == _wl_torch._handle(rule)
        return _wl_torch._handle(rule)

    task = text_task(BLOCKS)
    first = handle(encoding.FlatRelationEncoder(task))
    gc.collect()
    assert handle(encoding.FlatRelationEncoder(task)) == first
    assert handle(encoding.FlatRelationEncoder(task), ("goals", "action", "goals")) == handle(
        encoding.FlatRelationEncoder(task), ("action", "goals"))
    others = [handle(encoding.FlatRelationEncoder(task, **options)) for options in (
        {"layout": "relation"}, {"index_dtype": "int64"}, {"include_actions": False}, {"statics": "shared"})]
    others += [handle(encoding.FlatRelationEncoder(task), neighbors="set"),
               handle(encoding.FlatRelationEncoder(task), ("goals",)), handle(arena.encoder(ARITIES))]
    assert len({first, *others}) == len(others) + 1
    assert layout_of(encoding.FlatRelationEncoder(task)) is layout_of(encoding.FlatRelationEncoder(task))
    # the batches of one encoder hold one schema object, and encoders without batches are free to go
    encoder = encoding.FlatRelationEncoder(task, max_goal_level=3)
    batches = [tensors_of(encoder, encoder.encode(rows(task, steps=1)), torch.device("cpu")) for _ in range(2)]
    assert batches[0].schema is batches[1].schema and batches[0]._options is batches[1]._options


def test_threads_share_batches_and_rules(device):
    """The first calls of a rule and the later ones from eight threads, each on a stream of its own."""
    arities = {**ARITIES, "of_all_threads": 1}
    arena, rng = Arena(6), random.Random(3)
    encoder, batch = arena.encoder(arities), arena.encode([random_graph(rng, 6) for _ in range(40)], arities)
    tensors = tensors_of(encoder, batch, device, spare=5)
    ways = every_way()
    whole = [wanted(wl.stable(batch, **how), extents_of(tensors)) for how in ways]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    meeting = threading.Barrier(8)

    def colors(thread):
        own = torch.cuda.Stream(device) if device.type == "cuda" else None
        meeting.wait()
        out = []
        for i in range(3 * len(ways)):
            at = (i + thread) % len(ways)
            with torch.cuda.stream(own) if own is not None else contextlib.nullcontext():
                out.append((at, wl.stable(tensors, **ways[at])))
        if own is not None:
            own.synchronize()
        return out

    with ThreadPoolExecutor(8) as threads:
        for out in threads.map(colors, range(8)):
            for at, got in out:
                assert_colors(got, whole[at], device)


@pytest.mark.needs_gil
@pytest.mark.parametrize("change, message", [
    (lambda a: a[:-1], "the rule takes the"),
    (lambda a: [None, *a[1:]], "the batch has no"),
    (lambda a: [a[0].to(torch.int16), *a[1:]], "is int32 on"),
    (lambda a: [*a[:-1], a[-2]], "device_sizes has 1 words"),
])
def test_the_ops_check_their_arrays(change, message, arena, device):
    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED], ARITIES)
    tensors = tensors_of(encoder, batch, device, spare=1)
    rule, names, _ = _wl_torch._checked(tensors._layout, False, 2, "folklore", (), "multiset", 1, None, None, 1)
    arrays = _wl_torch._arrays(tensors, names)
    entities = extents_of(tensors)[1]
    out = torch.ops.mymyr.wl_refine(rule, arrays, 1, 2, False, 0, entities)
    assert all(torch.equal(a, b) for a, b in zip(out[:3], wl.refine(tensors, 1, 2)[:3], strict=True))
    assert out[3].tolist() == [0, -1]
    with pytest.raises(ValueError, match=f"mymyr: wl: .*{message}"):
        torch.ops.mymyr.wl_refine(rule, change(arrays), 1, 2, False, 0, entities)
    with pytest.raises(ValueError, match="entity_role has 4 entries for 5 entities"):
        torch.ops.mymyr.wl_refine(rule, arrays, 1, 2, False, 0, entities + 1)
    with pytest.raises(ValueError, match="mymyr: wl: graphs is a uint8 or bool mask of 2 graphs"):
        torch.ops.mymyr.wl_stable(rule, arrays, 2, False, 9, 0, entities, graphs=torch.ones(
            3, dtype=torch.bool, device=device))
    with pytest.raises(ValueError, match="no object registered under handle"):
        torch.ops.mymyr.wl_refine(-5, arrays, 1, 2, False, 0, entities)


@pytest.mark.needs_gil
def test_the_op_for_some_of_the_graphs(arena, device):
    rng = random.Random(9)
    graphs = [random_graph(rng, 6) for _ in range(24)]
    encoder, batch = arena.encoder(ARITIES), arena.encode(graphs, ARITIES)
    tensors = tensors_of(encoder, batch, device)
    asked = torch.arange(24, device=device) % 3 == 1
    owner = encoding.entity_graph(tensors)
    for how in every_way():
        rule, names, call = stable_call(tensors, how)
        graph, entity, tuples, rounds, settled, status = torch.ops.mymyr.wl_stable(
            rule, _wl_torch._arrays(tensors, names), call.k, call.oblivious, call.rounds, 0, extents_of(tensors)[1],
            graphs=asked)
        whole = wl.stable(tensors, **how)
        assert torch.equal(graph, torch.where(asked, whole.graph, 0)) and status.tolist() == [0, -1]
        assert torch.equal(entity, torch.where(asked[owner.long()], whole.entity, 0))
        assert torch.equal(rounds, torch.where(asked, whole.round, -1))
        # a graph is settled if its entities have a colour each
        for g in range(24):
            own = whole.entity[owner == g]
            assert bool(settled[g]) == (bool(asked[g]) and len(own.unique()) == len(own))
        assert tuples.shape == whole.tuple.shape


# ------------------------------------------------------------------------------------------------ torch.compile


@pytest.fixture
def compiler():
    """Compiled functions of this test alone. Nothing is compiled where torch._dynamo is not loaded: in the parent of the
    child process that runs the test (needs_gil)."""

    def reset():
        if "torch._dynamo" in sys.modules:
            torch._dynamo.reset()

    reset()
    yield
    reset()


def with_room(encoder, batch, device, room):
    """The batch as tensors with ``room`` graphs, entities and arguments."""
    whole = tensors_of(encoder, batch, device, spare=room)
    for name, array in whole._arrays.items():
        extent = {"entity_offsets": room, "relation_offsets": room * encoder.num_relations,
                  "relation_arg_offsets": room * encoder.num_relations}.get(name)
        extent = room if extent is None else extent + 1
        assert len(getattr(batch, name)) <= extent <= len(array)
        whole._arrays[name] = array[:extent].clone()
    whole._graphs = whole._entity_capacity = room
    return whole


# torch's CUDA graph trees capture an empty graph when their manager starts, which warns
@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty:UserWarning")
@pytest.mark.parametrize("stable", [False, True])
def test_compiled_calls(arena, device, compiler, stable):
    """One compiled function for the batches of a schema: 20 batches with room of one shape are compiled once, those of
    another encoder of the schema need no other compilation, and another schema of equal shapes does."""
    from torch._dynamo.testing import CompileCounterWithBackend

    # CUDA graph trees: the first call of a shape warms up, the second one captures and the later ones replay
    counter = CompileCounterWithBackend("cudagraphs" if device.type == "cuda" else "aot_eager")
    rng = random.Random(10)

    def colors(batch):
        out = []
        for how in ({}, {"k": 2, "neighbors": "set"}, {"k": 2, "variant": "oblivious", "ignore": ["p"]},
                    {"k": 3, "tuples": False}):
            out += [x for x in (wl.stable(batch, **how) if stable else wl.refine(batch, 1, **how)) if x is not None]
        return out

    compiled = torch.compile(colors, fullgraph=True, backend=counter)
    encoder = arena.encoder(ARITIES)
    for i in range(20):
        if i == 10:
            encoder = arena.encoder(ARITIES)
        graphs = [random_graph(rng, 6) for _ in range(5 + i % 3)]
        batch = arena.encode(graphs, ARITIES)
        whole = with_room(encoder, batch, device, 200)
        assert all(torch.equal(a, b) for a, b in zip(compiled(whole), colors(whole), strict=True))
        assert counter.frame_count == 1
    other = {"h" if name == "e" else name: arity for name, arity in ARITIES.items()}
    encoder = arena.encoder(other)
    whole = with_room(encoder, arena.encode([(3, False, [("h", (0, 1)), ("f", (1, 2))])], other), device, 200)
    assert all(torch.equal(a, b) for a, b in zip(compiled(whole), colors(whole), strict=True))
    assert counter.frame_count > 1


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_int_options_that_are_arguments_of_a_compiled_function(arena, compiler):
    """Another value of one is compiled anew, and one that was there is not."""
    from torch._dynamo.testing import CompileCounterWithBackend

    encoder, rng = arena.encoder(ARITIES), random.Random(12)
    batch = tensors_of(encoder, arena.encode([random_graph(rng, 6) for _ in range(9)], ARITIES), torch.device("cpu"),
                       spare=2)
    for call, values in ((lambda b, x: wl.refine(b, x, 2), (1, 2, 0, 1, 2)),
                         (lambda b, x: wl.refine(b, 1, x), (1, 2, 3, 1)),
                         (lambda b, x: wl.stable(b, x, threads=x), (1, 2, 3, 2)),
                         (lambda b, x: wl.stable(b, 2, max_rounds=x), (1, 2, None, 2, 1)),
                         (lambda b, x: wl.stable(b, 2, max_entities=x), (4, 6, None, 4))):
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(call, fullgraph=True, backend=counter)
        for value in values:
            got, want = compiled(batch, value), call(batch, value)
            assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
        assert counter.frame_count == len(set(values))


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_a_compiled_encode_with_its_colors(device, compiler):
    task = text_task(BLOCKS)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False)
    states = rows(task, steps=4)
    host = encoder.encode(states)
    room = [len(host.entity_role) + 40, len(host.relation_args) + 40, 0, 0]
    handle = rt.register(encoder)
    template = DeviceFlatBatch._call_template(encoder)
    names = [op["name"] for op in encoder.signature["operands"]]

    @torch.compile(fullgraph=True, backend="aot_eager")
    def step(words):
        operands = [None] * (len(names) + 1)
        operands[names.index("states")] = words
        batch = DeviceFlatBatch._of_call(template, torch.ops.mymyr.encode_flat_v2(handle, operands, room), room[0])
        return wl.stable(batch, 2), wl.refine(batch, 2, variant="oblivious")

    try:
        for order in (slice(None), slice(None, None, -1)):
            part = np.ascontiguousarray(states[order])
            stable, refined = step(torch.from_numpy(part.view(np.int64)).to(device))
            batch, tuples = encoder.encode(part), stable.tuple.shape[0]
            extents = (len(states), room[0], tuples)
            assert_colors(stable, wanted(wl.stable(batch, 2), extents), device)
            assert_colors(refined, wanted(wl.refine(batch, 2, variant="oblivious"), extents), device)
    finally:
        rt.unregister(handle)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_errors_of_arguments_come_while_compiling(arena, compiler):
    encoder = arena.encoder(ARITIES)
    tensors = tensors_of(encoder, arena.encode([SETTLED], ARITIES), torch.device("cpu"), spare=1)
    for call, message in ((lambda b: wl.stable(b, 5), "k must be 1, 2 or 3, got 5"),
                          (lambda b: wl.stable(b, ignore=("nothing",)), "ignore names 'nothing'")):
        with pytest.raises(Exception, match=re.escape(message)):
            torch.compile(call, fullgraph=True, backend="eager")(tensors)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("how", every_way((1, 2)), ids=way_id)
def test_opcheck(how, arena, device):
    graphs = [SETTLED, (2, True, []), (4, False, ring(0, 1, 2, 3))]
    encoder, batch = arena.encoder(ARITIES), arena.encode(graphs, ARITIES)
    tensors = tensors_of(encoder, batch, device, spare=2)
    rule, names, call = stable_call(tensors, how)
    arrays, entities = _wl_torch._arrays(tensors, names), extents_of(tensors)[1]
    torch.library.opcheck(torch.ops.mymyr.wl_refine.default,
                          (rule, arrays, 2, call.k, call.oblivious, 0, entities))
    torch.library.opcheck(torch.ops.mymyr.wl_stable.default,
                          (rule, arrays, call.k, call.oblivious, call.rounds, 0, entities),
                          {"graphs": torch.tensor([1, 0, 1, 0, 1], dtype=torch.bool, device=device)})
