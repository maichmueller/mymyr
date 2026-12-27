"""mymyr.encoding.wl on JAX arrays, on the CPU and on a CUDA device: refine and stable give the colours of the batch in
host memory bit for bit, over every kind of batch and in every variant, in eager calls, under jax.jit, lax.scan and
jax.vmap and in command buffers; what is not live and what a graph above the limit gets; which calls wait for the
device; the memory of a batched call.

Without JAX (or a mymyr built without the XLA FFI headers) the module is skipped. The CUDA cases run only when a GPU is
made visible explicitly (conftest.py hides GPUs by default)."""

import os
import random
import re
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from conftest import ROOT, no_garbage_collection, no_host_waits, text_task  # noqa: E402
from mymyr import encoding, rl  # noqa: E402
from mymyr._core import _encoding_wl as core  # noqa: E402
from mymyr._core import _rl_jax  # noqa: E402
from mymyr.encoding import wl  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.encoding.jax as ej  # noqa: E402
from mymyr.encoding import _wl_call, _wl_jax  # noqa: E402
from mymyr.encoding._device import layout_of  # noqa: E402
from test_wl import ARITIES, BLOCKS, Arena, every_way, random_graph, ring, rows, way_id  # noqa: E402
from wl_support import (  # noqa: E402
    KINDS,
    assert_colors,
    assert_host_colors,
    cases,
    extents_of,
    jax_device_or_skip,
    jax_of,
    outcome,
    wanted,
)

SETTLED = (3, False, [("e", (0, 1)), ("e", (1, 2))])


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    return jax_device_or_skip(request.param)


@pytest.fixture
def cuda():
    return jax_device_or_skip("cuda")


@pytest.fixture(autouse=True)
def x64():
    """The index types and values of 64 bits, for every kind of batch."""
    with jax.enable_x64(True):
        yield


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


def stacked(batches):
    """Batches of one shape as one with a first axis over them, as lax.scan and jax.vmap take it."""
    return jax.tree_util.tree_map(lambda *arrays: jnp.stack(arrays), *batches)


def part_of(colors, *at):
    """The results of one batch in those of stacked ones."""
    return jax.tree_util.tree_map(lambda array: array[at], colors)


def on(colors, device):
    return jax.tree_util.tree_map(lambda array: jax.device_put(array, device), colors)


# ------------------------------------------------------------------------------------------------ the colours


# a JaxFlatBatch has the relation arrays, not those of the Simple graph
@pytest.mark.parametrize("kind", [kind for kind in KINDS if kind != "simple"])
def test_every_kind_of_batch_has_the_colors_of_the_host(kind, kinds, device):
    encoder, batch = kinds(kind)
    exact, roomy = jax_of(encoder, batch, device), jax_of(encoder, batch, device, spare=7)
    colored = 0
    for how in every_way():
        for call in calls_of(how):
            host = assert_host_colors(encoder, batch, exact, call, device)
            if isinstance(host, str):  # a graph too large for level 3, which a batch with room has in its status
                assert how["k"] == 3 and "k=3 takes graphs of up to 64" in host
                continue
            colored += 1
            assert_host_colors(encoder, batch, roomy, call, device)
    assert colored >= 12


@pytest.mark.parametrize("how", every_way(), ids=way_id)
def test_options_are_those_of_a_host_batch(how, arena, device):
    rng = random.Random(5)
    encoder, batch = arena.encoder(ARITIES), arena.encode([random_graph(rng, 6) for _ in range(40)], ARITIES)
    arrays = jax_of(encoder, batch, device)
    for options in ({"ignore": ("e",)}, {"ignore": ["p", "g"]}, {"tuples": False}, {"threads": 3}):
        for call in calls_of(how, **options):
            assert_host_colors(encoder, batch, arrays, call, device)
    for rounds in (1, 2, 3):
        call = lambda b: wl.stable(b, max_rounds=rounds, **how)  # noqa: B023, E731
        assert_host_colors(encoder, batch, arrays, call, device)
    cut = wl.stable(arrays, max_rounds=1, **how)
    assert int(cut.status) == 8 and bool((cut.round == -1).any()) and cut.status.shape == ()


@pytest.mark.parametrize("live", [0, 1, 20, 40])
def test_only_live_graphs_have_colors(live, arena, device):
    rng = random.Random(6)
    graphs = [random_graph(rng, 6) for _ in range(40)]
    for layout in ("graph", "relation"):
        encoder = arena.encoder(ARITIES, layout=layout)
        some = arena.encode(graphs[:live], ARITIES, layout=layout)
        arrays = jax_of(encoder, some, device, spare=40 - live)
        for how in every_way():
            for call in calls_of(how):
                assert_host_colors(encoder, some, arrays, call, device)


def test_a_batch_without_graphs_or_entities(arena, device):
    for graphs in ([], [(0, False, [])], [(0, True, []), (0, False, [])]):
        encoder, batch = arena.encoder(ARITIES), arena.encode(graphs, ARITIES)
        for how in every_way():
            for call in calls_of(how):
                assert_host_colors(encoder, batch, jax_of(encoder, batch, device), call, device)
                assert_host_colors(encoder, batch, jax_of(encoder, batch, device, spare=3), call, device)


@pytest.mark.parametrize("bits", [1, 2, 4, 5])
def test_a_batch_that_overflowed_has_its_bits_and_no_colors(bits, arena, device):
    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED, (2, True, [])], ARITIES)
    arrays = jax_of(encoder, batch, device, spare=2, overflow=bits)
    for how in every_way():
        for call in calls_of(how):
            colors = call(arrays)
            assert int(colors.status) == bits
            assert not any(bool(x.any()) for x in colors[:3])
            assert not hasattr(colors, "round") or bool((colors.round == -1).all())


@pytest.mark.parametrize("options", [{}, {"layout": "relation", "index_dtype": "int64"},
                                     {"entity_arrays": "auto", "nullary": "omit", "include_actions": False}],
                         ids=["graph", "relation int64", "implicit entities"])
def test_the_encoder_in_jax_and_its_capacities(options, device):
    """What encode() gives for rows in JAX arrays: exact, with capacities it fits, live rows, and too small ones."""
    task = text_task(BLOCKS)
    states = rows(task, steps=4)
    given = jax.device_put(np.ascontiguousarray(states).view(np.uint32), device)
    encoder = encoding.FlatRelationEncoder(task, **options)
    host = encoder.encode(states)
    room = {"graphs": len(states), "entities": int(host.entity_offsets[-1]) + 11, "args": len(host.relation_args) + 13}
    some = encoder.encode(states[:-3])
    batches = [(host, ej.encode(encoder, given)), (host, ej.encode(encoder, given, capacities=room)),
               (some, ej.encode(encoder, given, capacities=room, live=len(states) - 3))]
    for want, batch in batches:
        for how in every_way((1, 2)):
            for call in calls_of(how):
                assert_host_colors(encoder, want, batch, call, device)
        tuples = encoding.tuple_relation(batch)
        assert wl.stable(batch).tuple.shape == (*tuples.shape, 2)
    small = ej.encode(encoder, given, capacities={**room, "entities": 5})
    assert int(wl.stable(small, 2).status) == 1 and not bool(wl.stable(small, 2).graph.any())


@pytest.mark.parametrize("spare", [None, 3])
def test_an_entity_capacity_below_the_entities_gives_no_colors(spare, kinds, device):
    """Of implicit entity arrays the batch alone knows the extent. One that is too small is a batch above its
    capacities: nothing is written where the results have no room."""
    encoder, batch = kinds("implicit entities")
    entities = int(batch.entity_offsets[-1])
    arrays = jax_of(encoder, batch, device, spare=spare)
    for capacity in (entities - 1, 1, 0):
        arrays._entity_capacity = capacity
        for how in every_way():
            for call in calls_of(how):
                for colors in (call(arrays), jax.jit(call)(arrays)):
                    assert int(colors.status) == 1 and colors.entity.shape[-2] == capacity
                    assert not any(bool(x.any()) for x in colors[:3])
                    assert not hasattr(colors, "round") or bool((colors.round == -1).all())
        with pytest.raises(ValueError, match="mymyr: wl: the batch has more entities than the entity_capacity= that"):
            wl.hierarchy(arrays)
    arrays._entity_capacity = entities - 1
    if spare is None:  # an exact batch whose graphs may be above a limit is waited for, and raises
        with pytest.raises(ValueError, match="mymyr: wl: the batch has more entities than the entity_capacity= that"):
            wl.stable(arrays, 2, max_entities=1)
    arrays._entity_capacity = entities
    assert_host_colors(encoder, batch, arrays, lambda b: wl.stable(b, 2), device)


def test_an_eager_call_is_compiled_once(arena, device, monkeypatch):
    """For the shapes of its batch, its rule and its options, of which the threads reach the call."""
    rng = random.Random(13)
    encoder = arena.encoder(ARITIES)
    parts = [arena.encode([random_graph(rng, 6) for _ in range(9)], ARITIES) for _ in range(3)]
    room = 9 * 6 + 8, max(len(part.relation_args) for part in parts) + 5
    batches = [with_room(encoder, part, device, 12, *room) for part in parts]
    calls = (lambda b: wl.stable(b, 2), lambda b: wl.refine(b, 1, 2), lambda b: wl.stable(b, 2, neighbors="set"))
    for call in calls:
        call(batches[0])
    held = ej._target_call._cache_size()
    for part, batch in zip(parts, batches, strict=True):
        for call in calls:
            assert_host_colors(encoder, part, batch, call, device)
    assert ej._target_call._cache_size() == held
    given = []
    native = ej._target_call
    monkeypatch.setattr(ej, "_target_call", lambda *call: given.append(dict(call[-1])["threads"]) or native(*call))
    wl.stable(batches[0], threads=3)
    wl.hierarchy(batches[0], threads=2)
    assert given[0] == 3 and set(given[1:]) == {2}


def test_large_graphs_beside_small_ones(device):
    """Level 1 has workers of many lanes for the large graphs of a batch and of few for the others."""
    large, sizes = Arena(700), (3, 191, 192, 193, 700, 0, 1, 194)
    graphs = [(n, n % 2 == 1, [("e", (e, (e + 1) % n)) for e in range(n)] + [("g", (0, e, n - 1 - e)) for e in range(n)])
              for n in sizes]
    encoder, batch = large.encoder(ARITIES), large.encode(graphs, ARITIES)
    for arrays in (jax_of(encoder, batch, device), jax_of(encoder, batch, device, spare=300)):
        for how in every_way((1,)):
            for call in calls_of(how):
                assert_host_colors(encoder, batch, arrays, call, device)


def test_batches_of_a_suite(device, arena):
    from mymyr.rl.jax import SuiteObservation

    encoder, rng = arena.encoder(ARITIES), random.Random(2)
    parts = [arena.encode([random_graph(rng, 6) for _ in range(count)], ARITIES) for count in (3, 5)]
    observation = SuiteObservation(tuple(jax_of(encoder, part, device, spare=2) for part in parts), None, None)
    for call in calls_of({"k": 2}):
        for colors in (call(observation), jax.jit(call)(observation)):
            assert list(colors) == [0, 1]
            for d, part in enumerate(parts):
                assert_colors(colors[d], wanted(call(part), extents_of(observation.batches[d])), device)


# ------------------------------------------------------------------------------------------------ the limit of a level


@pytest.mark.parametrize("how", every_way((2, 3)), ids=way_id)
def test_the_largest_graph_of_a_level(how, arena, device):
    graphs = [SETTLED, (4, False, ring(0, 1, 2, 3)), (5, True, ring(0, 1, 2, 3, 4)), (6, False, ring(0, 1, 2, 3, 4, 5)),
              (5, False, ring(0, 1, 2, 3, 4))]
    encoder, batch = arena.encoder(ARITIES), arena.encode(graphs, ARITIES)
    exact, roomy = jax_of(encoder, batch, device), jax_of(encoder, batch, device, spare=3)
    whole = [wanted(call(batch), extents_of(roomy)) for call in calls_of(how)]
    for call, want in zip(calls_of(how, max_entities=5), whole, strict=True):
        message = outcome(lambda: call(batch))
        assert re.match(f"mymyr: wl: graph 3 has 6 entities, k={how['k']} takes graphs of up to 5: ", message)
        assert outcome(lambda: call(exact)) == message
        assert int(jax.jit(call)(exact).status) == 1  # a compiled call has it in the status
        want[0][..., 3] = 0  # the graph that is too large has no colours, and the others keep theirs
        want[1][..., batch.entity_offsets[3]: batch.entity_offsets[4]] = 0
        offsets = np.asarray(batch.relation_offsets)
        first, last = offsets[3 * encoder.num_relations], offsets[4 * encoder.num_relations]
        want[2][..., first:last] = 0
        if len(want) == 5:
            want[3][3] = -1
        want[-1] = np.int64(1)
        assert_colors(call(roomy), want, device)
    for call in calls_of(how, max_entities=6):
        assert_host_colors(encoder, batch, exact, call, device)


# ------------------------------------------------------------------------------------------------ transformations


@pytest.mark.parametrize("how", every_way(), ids=way_id)
def test_jit_scan_and_vmap_give_the_colors_of_the_host(how, arena, device):
    """Six batches with room of one shape, one of them without graphs, in one function under every transformation."""
    encoder, rng = arena.encoder(ARITIES), random.Random(7)
    parts = [arena.encode([random_graph(rng, 6) for _ in range(count)], ARITIES) for count in (12, 7, 0, 12, 1, 9)]
    room = 12 * 6 + 8, max(len(part.relation_args) for part in parts) + 5
    held = [with_room(encoder, part, device, 12, *room) for part in parts]
    several = stacked(held)
    pairs = jax.tree_util.tree_map(lambda array: array.reshape(2, 3, *array.shape[1:]), several)

    for call in (*calls_of(how), lambda b: wl.stable(b, max_rounds=1, tuples=False, **how)):
        whole = [wanted(host, extents_of(held[0]), host.tuple is not None) for host in map(call, parts)]
        compiled = jax.jit(call)
        for batch, want in zip(held, whole, strict=True):
            assert_colors(compiled(batch), want, device)

        def step(carry, batch):
            colors = call(batch)  # noqa: B023
            return carry + colors.status, colors

        for colors in (jax.jit(lambda b: jax.lax.scan(step, jnp.uint32(0), b)[1])(several), jax.vmap(call)(several),
                       jax.jit(jax.vmap(call))(several)):
            for i, want in enumerate(whole):
                assert_colors(on(part_of(colors, i), device), want, device)
        colors = jax.jit(lambda b: jax.lax.map(jax.vmap(call), b))(pairs)  # noqa: B023
        for i, want in enumerate(whole):
            assert_colors(on(part_of(colors, i // 3, i % 3), device), want, device)


def with_room(encoder, batch, device, graphs, entities, args):
    """The batch as JAX arrays with that much room."""
    whole = jax_of(encoder, batch, device, spare=max(graphs, entities, args))
    extents = {"entity_role": entities, "entity_ref": entities, "relation_args": args, "entity_offsets": graphs + 1,
               "relation_offsets": graphs * encoder.num_relations + 1,
               "relation_arg_offsets": graphs * encoder.num_relations + 1}
    for name, array in whole._arrays.items():
        whole._arrays[name] = array[: extents.get(name, graphs)]
        assert len(whole._arrays[name]) == extents.get(name, graphs) >= len(getattr(batch, name))
    whole._entity_capacity = entities
    return whole


def test_a_compiled_encode_with_its_colors(device):
    task = text_task(BLOCKS)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False)
    states = rows(task, steps=4)
    states = states[: len(states) // 4 * 4]
    host = [encoder.encode(part) for part in states.reshape(4, -1, states.shape[1])]
    room = {"graphs": host[0].num_graphs, "entities": max(len(b.entity_role) for b in host) + 9,
            "args": max(len(b.relation_args) for b in host) + 4}

    @jax.jit
    def encode_and_color(words):
        def step(carry, part):
            batch = ej.encode(encoder, part, capacities=room)
            return carry, (wl.stable(batch, 2), wl.refine(batch, 2, variant="oblivious"))
        return jax.lax.scan(step, 0, words)[1]

    words = np.ascontiguousarray(states).view(np.uint32).reshape(4, -1, 2 * states.shape[1])
    stable, refined = encode_and_color(jax.device_put(words, device))
    for i, batch in enumerate(host):
        extents = (batch.num_graphs, room["entities"], stable.tuple.shape[1])
        for colors, want in ((stable, wl.stable(batch, 2)), (refined, wl.refine(batch, 2, variant="oblivious"))):
            assert_colors(on(part_of(colors, i), device), wanted(want, extents), device)


def test_encoders_of_equal_schemas_share_a_compiled_function(device):
    task = text_task(BLOCKS)
    states = rows(task, steps=2)
    given = jax.device_put(np.ascontiguousarray(states).view(np.uint32), device)
    room = {"graphs": len(states), "entities": 4000, "args": 9000}
    traces = []

    @jax.jit
    def colors(batch):
        traces.append(1)
        return wl.stable(batch, 2)

    batches = [ej.encode(encoding.FlatRelationEncoder(task, **options), given, capacities=room)
               for options in ({}, {}, {"goal_derivations": ("plain",)})]
    assert jax.tree_util.tree_structure(batches[0]) == jax.tree_util.tree_structure(batches[1])
    assert batches[0].schema is batches[1].schema
    first, second, _ = [colors(batch) for batch in batches]
    assert len(traces) == 2 and bool((first.graph == second.graph).all())


def temporary_bytes(function, *arguments):
    return jax.jit(function).lower(*arguments).compile().memory_analysis().temp_size_in_bytes


def test_a_batched_call_has_the_scratch_of_one(cuda):
    """jax.vmap runs the calls one after the other in one scratch: that of the encoder and that of the colours."""
    task = text_task(BLOCKS)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False)
    states = np.ascontiguousarray(rows(task, steps=4)[:8]).view(np.uint32)
    room = {"graphs": 8, "entities": 200, "args": 900}
    one = jax.device_put(states, cuda)
    many = jnp.broadcast_to(one, (16, *one.shape))
    handle = ej.register(encoder)
    batch = ej.encode(encoder, one, capacities=room)
    batches = jax.tree_util.tree_map(lambda array: jnp.broadcast_to(array, (16, *array.shape)), batch)
    for call, single, several in ((lambda words: ej.encode(handle, words, capacities=room), one, many),
                                  (lambda b: wl.stable(b, 2, max_entities=64), batch, batches),
                                  (lambda b: wl.refine(b, 2, 3), batch, batches)):
        results = 16 * sum(array.nbytes for array in jax.tree_util.tree_leaves(call(single)))
        alone = temporary_bytes(call, single)
        assert alone > 0
        assert temporary_bytes(jax.vmap(call), several) <= 2 * alone + 4 * results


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
    for given, how in ((batch, call), (jax_of(encoder, batch, device), call),
                       (jax_of(encoder, batch, device), jax.jit(call))):
        with pytest.raises((ValueError, TypeError)) as error:
            how(given)
        errors.append((type(error.value), str(error.value)))
    assert errors[0] == errors[1] == errors[2] and message in errors[0][1]


def test_what_a_batch_of_jax_arrays_does_not_take(arena, device):
    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED], ARITIES)
    arrays = jax_of(encoder, batch, device)
    with pytest.raises(ValueError, match="mymyr: wl: pool= computes the colours of batches in host memory, and the "
                                         "batch is one of JAX arrays"):
        wl.stable(arrays, pool=rl.ThreadPool(2))
    several = stacked([jax_of(encoder, batch, device, spare=1)] * 2)
    for call in calls_of({}):
        with pytest.raises(ValueError, match="mymyr: wl: the batch is one that lax.scan or jax.vmap stacked"):
            call(several)
        assert jax.vmap(call)(several).graph.shape[0] == 2
    wide = arena.encoder(ARITIES, index_dtype="int64")
    held = jax_of(wide, arena.encode([SETTLED], ARITIES, index_dtype="int64"), device)
    with jax.enable_x64(False), pytest.raises(ValueError, match="mymyr: wl: the batch has index_dtype='int64'"):
        wl.stable(held)


# ------------------------------------------------------------------------------------------------ waits, rules, threads


def test_which_calls_wait_for_the_device(arena, cuda):
    from mymyr.cuda import sync_count

    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED, (6, False, ring(0, 1, 2, 3, 4, 5))], ARITIES)
    exact, roomy = jax_of(encoder, batch, cuda), jax_of(encoder, batch, cuda, spare=3)
    for how in every_way():
        for call in calls_of(how):
            jax.block_until_ready((call(exact), call(roomy)))  # compiles, and uploads the rule once
        jax.block_until_ready(wl.stable(roomy, **{"max_entities": 5} if how["k"] > 1 else {}, **how))
        with no_host_waits():
            for call in calls_of(how):
                call(roomy)
                call(exact)  # no graph of so few entities is too large
            if how["k"] == 1:
                continue
            wl.stable(roomy, max_entities=5, **how)
        for call in calls_of(how, max_entities=6):
            call(exact)
            with no_garbage_collection():
                before = sync_count()
                call(exact)
                assert sync_count() == before + 1


def test_the_calls_of_a_rule_run_where_the_batch_is(arena, device):
    encoder, batch = arena.encoder(ARITIES), arena.encode([SETTLED], ARITIES)
    arrays = jax_of(encoder, batch, device)
    handle = _wl_jax._handle(_wl_call.rule_of(layout_of(encoder), ("f",), "multiset"))
    here, other = ("cpu", "cuda") if device.platform == "cpu" else ("cuda", "cpu")
    before = core.rule_calls(handle)
    jax.block_until_ready(wl.stable(arrays, ignore=("f",)))
    jax.block_until_ready(jax.jit(lambda b: wl.refine(b, 1, ignore=("f",)))(arrays))
    after = core.rule_calls(handle)
    assert after[here] == before[here] + 2 and after[other] == before[other]
    with pytest.raises(ValueError, match="mymyr: wl: no rule is registered under handle"):
        core.rule_calls(-3)


def test_threads_share_batches_and_rules(device):
    """The first calls of a rule and the later ones from eight threads."""
    arities = {**ARITIES, "of_all_threads": 1}
    arena, rng = Arena(6), random.Random(3)
    encoder, batch = arena.encoder(arities), arena.encode([random_graph(rng, 6) for _ in range(40)], arities)
    arrays = jax_of(encoder, batch, device, spare=5)
    ways = every_way()
    whole = [wanted(wl.stable(batch, **how), extents_of(arrays)) for how in ways]
    meeting = threading.Barrier(8)

    def colors(thread):
        meeting.wait()
        with jax.enable_x64(True):
            at = [(i + thread) % len(ways) for i in range(2 * len(ways))]
            return [(i, wl.stable(arrays, **ways[i])) for i in at]

    with ThreadPoolExecutor(8) as threads:
        for out in threads.map(colors, range(8)):
            for at, got in out:
                assert_colors(got, whole[at], device)


COMMAND_BUFFER_SCRIPT = textwrap.dedent(
    """
    import random, sys
    import numpy as np
    import jax, jax.numpy as jnp
    sys.path.insert(0, {tests!r})
    from mymyr import cuda
    from mymyr._core import _encoding_wl
    from mymyr.encoding import _wl_jax, wl
    from test_wl import ARITIES, Arena, every_way, random_graph
    from test_wl_jax import part_of, stacked, with_room
    from wl_support import assert_colors, extents_of, wanted

    gpu, arena, rng = jax.devices("gpu")[0], Arena(6), random.Random(11)
    encoder = arena.encoder(ARITIES)
    parts = [arena.encode([random_graph(rng, 6) for _ in range(count)], ARITIES) for count in (12, 5, 0, 9)]
    args = max(len(part.relation_args) for part in parts) + 3
    held = [with_room(encoder, part, gpu, 12, 80, args) for part in parts]
    several = stacked(held)
    for how in every_way():
        for call in (lambda b: wl.refine(b, 2, **how), lambda b: wl.stable(b, **how)):
            whole = [wanted(call(part), extents_of(held[0])) for part in parts]
            scan = jax.jit(lambda b: jax.lax.scan(lambda carry, x: (carry, call(x)), 0, b)[1])
            single = jax.jit(call)
            for _ in range(3):  # traced into command buffers, then replayed
                jax.block_until_ready((scan(several), [single(b) for b in held]))
            with cuda.sync_debug_mode("error"):  # the replays wait for nothing
                loop, alone = scan(several), [single(b) for b in held]
            for i, want in enumerate(whole):
                assert_colors(part_of(loop, i), want, gpu)
                assert_colors(alone[i], want, gpu)
    calls = [_encoding_wl.rule_calls(handle) for handle in _wl_jax._handle._of.values()]
    print("calls", calls)
    assert calls and all(c["captured"] > 0 for c in calls), calls
    print("ok")
    """
)


def test_command_buffers_give_the_colors_of_the_host(cuda):
    """With XLA's command buffers on for custom calls and loops, the calls run under stream capture, and replays give
    the colours of what the arrays hold then."""
    env = dict(os.environ)
    env["XLA_FLAGS"] = " ".join((env.get("XLA_FLAGS", ""), "--xla_gpu_graph_min_graph_size=1",
                                 "--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL,WHILE,CONDITIONAL")).strip()
    script = COMMAND_BUFFER_SCRIPT.format(tests=str(ROOT / "tests/python"))
    run = subprocess.run([sys.executable, "-W", "error", "-c", script], env=env, capture_output=True, text=True,
                         check=False)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    assert run.stdout.strip().endswith("ok")
