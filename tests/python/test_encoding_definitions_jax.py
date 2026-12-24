"""The JAX target of definitions with node sets, on the CPU and on CUDA: random definitions, with previous states, item
masks, actions and row goals with literals of fixed truth, give the arrays of the host encoder, eagerly without and with
capacities, under jit, in a scan and vmapped.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_definitions_jax.py
"""

import numpy as np
import pytest

import definition_reference as reference
from mymyr import rl
from conftest import no_host_waits
from test_encoding_definitions import (definition_of, larger, larger_of, moved, needed, one_goal_for_all,
                                       rows_of_open_goals, same_room, short_of, tuples_of_actions)

jax = pytest.importorskip("jax")
ej = pytest.importorskip("mymyr.encoding.jax")
import jax.numpy as jnp  # noqa: E402

from test_encoding_jax import PLATFORMS, halves, put, release_encoders, same_batch, same_sizes, x64  # noqa: E402, F401


def on(given, platform):
    """The arguments of an encode as JAX arrays, words as halves."""
    out = moved(given, lambda x: put(halves(x) if x.dtype == np.uint64 else x, platform))
    if "actions" in out:
        out["actions"] = ej.ActionRows(**{name: getattr(out["actions"], name)
                                          for name in ("parent", "schema", "binding", "offsets")})
    return out


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
@pytest.mark.parametrize("seed", range(8))
def test_random_definitions_equal_the_host(seed, platform):
    if platform not in PLATFORMS:
        pytest.skip("no visible CUDA device")
    rng, definition, encoder = definition_of(30000 + seed)
    calls = [reference.random_call(rng, definition, encoder, 4) for _ in range(2)]
    given = same_room([call.arguments() for call in calls])
    capacities = larger(larger_of(*(needed(call.encode()) for call in calls)), 3)
    capacities["graphs"] = 4
    host = [call.encode(capacities=capacities) for call in calls]
    with x64(encoder.options["index_dtype"] == "int64"):
        arrays = [on(x, platform) for x in given]
        same_batch(calls[0].encode(), ej.encode(encoder, **arrays[0]))
        encode = jax.jit(lambda x: ej.encode(encoder, capacities=capacities, **x))
        for want, x in zip(host, arrays):
            batch = encode(x)
            same_batch(want, batch)
            same_sizes(want, batch)
            same_batch(want, ej.encode(encoder, capacities=capacities, **x))
        with no_host_waits(platform == "cuda"):
            encode(arrays[1])
        stacked = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *arrays)
        _, scanned = jax.lax.scan(lambda carry, x: (carry, encode(x)), 0, stacked)
        mapped = jax.vmap(encode)(stacked)
        for batches in (scanned, mapped):
            for k, want in enumerate(host):
                same_batch(want, jax.tree_util.tree_map(lambda x, k=k: x[k], batches))
        need = needed(calls[0].encode())
        for short in list(short_of(need))[:2]:
            batch = ej.encode(encoder, capacities=short, **arrays[0])
            same_batch(calls[0].encode(capacities=short), batch)
            assert batch.sizes["overflow"]


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_one_row_of_goals_with_constant_literals_stands_for_all(platform):
    """As `encode` takes them, for the masks and for the constant literals that go with them."""
    if platform not in PLATFORMS:
        pytest.skip("no visible CUDA device")
    given, encoder = one_goal_for_all()
    host = encoder.encode(**given)
    fixed = host.nodes("fixed").entity
    assert len(fixed) == 6 and (host.entity_ref[fixed] < -1).all()
    same_batch(host, ej.encode(encoder, **on(given, platform)))
    capacities = needed(host)
    encode = jax.jit(lambda x: ej.encode(encoder, capacities=capacities, **x))
    same_batch(encoder.encode(capacities=capacities, **given), encode(on(given, platform)))


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_a_definition_that_reads_only_actions_equals_the_host(platform):
    if platform not in PLATFORMS:
        pytest.skip("no visible CUDA device")
    given, encoder = tuples_of_actions()
    given["actions"] = rl.expand(reference.table(), *given.values())
    host = encoder.encode(**given)
    assert host.relation("does_go").counts().tolist() == [1, 0]
    capacities = needed(host)
    same_batch(host, ej.encode(encoder, **on(given, platform)))
    encode = jax.jit(lambda x: ej.encode(encoder, capacities=capacities, **x))
    same_batch(encoder.encode(capacities=capacities, **given), encode(on(given, platform)))


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_one_jitted_function_holds_every_number_of_open_goals(platform):
    """The nodes of the open goals come and go, down to none in the whole batch, without another compilation."""
    if platform not in PLATFORMS:
        pytest.skip("no visible CUDA device")
    encoder, given, host, capacities = rows_of_open_goals()
    encode = jax.jit(lambda x: ej.encode(encoder, capacities=capacities, **x))
    arrays = [on(x, platform) for x in given]
    for k, (x, want) in enumerate(zip(arrays, host)):
        with no_host_waits(platform == "cuda" and k > 0):
            batch = encode(x)
        same_batch(encoder.encode(capacities=capacities, **given[k]), batch)
        assert not batch.sizes["overflow"] and int(batch.target_offsets[-1]) == len(want.target_entity)
    assert encode._cache_size() == 1
