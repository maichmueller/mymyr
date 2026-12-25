"""Horizon and transition encoders inside JAX: the target encodes the definition of their options over padded trees, and
``successor_tree`` makes the trees of the transitions of rows from an expansion."""

import gc
import weakref

import numpy as np
import pytest

jax = pytest.importorskip("jax")
ej = pytest.importorskip("mymyr.encoding.jax")

import jax.numpy as jnp  # noqa: E402

from mymyr import encoding, rl  # noqa: E402
from mymyr.rl.jax import expand_flat  # noqa: E402
from goal_nodes_reference import graphs_of  # noqa: E402
from test_encoding_horizon_nodes import MODES, POLICIES, TRANSITIONS, options_of, trees_of  # noqa: E402, F401
from test_encoding_horizon_presets import FORMS, PLAIN  # noqa: E402
from test_encoding_jax import halves, put  # noqa: E402
from test_encoding_rows import jax_devices  # noqa: E402
from wl_support import moved  # noqa: E402

GRAPHS = ["blocks__probBLOCKS-8-0", "philosophers__p03-phil4"]


def padded(view, dev, extra=1):
    """The tree of a view as padded rows on a device."""
    most = tuple(int(np.diff(np.asarray(x)).max()) + extra for x in (view.node_offsets, view.edge_offsets))
    return moved(encoding.pad_rows(view, most), lambda x: put(halves(x) if x.dtype == np.uint64 else x, dev))


def capacities_of(host, slack=3):
    return dict(graphs=len(host.entity_offsets) - 1, entities=int(host.entity_offsets[-1]) + slack,
                args=int(host.relation_arg_offsets[-1]) + slack, targets=int(host.target_offsets[-1]) + slack,
                collections={})


def capacities_for(encoder, view, host):
    """Capacities that hold the batch, those of the node sets of the definition included."""
    out, nodes = capacities_of(host), int(np.asarray(view.node_offsets)[-1])
    names = [str(name) for name in encoding.EncodingSpec.preset(**logical(encoder)).nodes]
    out["collections"] = {name: (nodes if name == "tree" else out["entities"]) for name in names}
    return out


def logical(encoder):
    return {name: value for name, value in encoder.options.items() if name not in ej._PHYSICAL}


@pytest.mark.parametrize("dev", jax_devices())
@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("mode", MODES)
def test_horizon_encoders_give_their_graphs(trees_of, name, mode, dev):  # noqa: F811
    trees = trees_of(name)
    forms = [dict(options_of(form, mode, root_policy=policy)) for form, policy in zip(FORMS, POLICIES * 5, strict=False)]
    forms += [dict(horizon_mode=mode, root_policy=policy, **PLAIN[form])
              for form, policy in zip(("default", "rooted"), POLICIES, strict=False)]
    view = trees.view(2)
    for options in forms:
        encoder = encoding.FlatHorizonEncoder(trees.table, **options)
        names = ("goals", "subgoals") if options.get("max_goal_level") else ("goals",)
        inputs = trees.inputs(encoder, *names)
        with jax.enable_x64(options.get("index_dtype") == "int64"):
            batch = ej.encode(encoder, inputs={"tree": padded(view, dev)}, **inputs)
            assert graphs_of(batch) == graphs_of(encoder.encode(view, **inputs))
            assert graphs_of(ej.encode(encoder, view, **inputs)) == graphs_of(batch)


@pytest.mark.parametrize("dev", jax_devices())
@pytest.mark.parametrize("mode", MODES)
def test_a_jitted_function_encodes_horizons(trees_of, mode, dev):  # noqa: F811
    trees = trees_of("gripper__prob05")
    encoder = encoding.FlatHorizonEncoder(trees.table, horizon_mode=mode, targets=("goal", "state"))
    view = trees.view(2)
    host = encoder.encode(view)
    caps = capacities_for(encoder, view, host)
    tree = padded(view, dev)
    encode = jax.jit(lambda tree: ej.encode(encoder, inputs={"tree": tree}, capacities=caps))
    batch = encode(tree)
    assert int(batch.overflow) == 0 and graphs_of(batch) == graphs_of(host)
    # the state of node k of the tree is the row k of the node set
    offsets, entity = (np.asarray(x) for x in (batch.nodes("tree").offsets, batch.nodes("tree").entity))
    assert np.array_equal(offsets, np.asarray(view.node_offsets) - np.arange(len(offsets)) * (
        encoder.options["root_policy"] == "exclude"))
    assert (np.diff(entity[: offsets[-1]]) > 0).all()
    # several trees per call, mapped over calls
    twice = jax.tree.map(lambda x: jnp.stack([x, x]), tree)
    for k in range(2):
        assert graphs_of(jax.tree.map(lambda x, k=k: x[k], jax.vmap(encode)(twice))) == graphs_of(host)


@pytest.mark.parametrize("dev", jax_devices())
@pytest.mark.parametrize("kind", TRANSITIONS)
@pytest.mark.parametrize("name", ["gripper__prob05", *GRAPHS])
def test_transitions_of_an_expansion_in_one_function(trees_of, name, kind, dev):  # noqa: F811
    """Expansion, trees and batch in one compiled function: the transitions of the encoder, whose state node k is the
    successor k of the row."""
    trees = trees_of(name)
    encoder = TRANSITIONS[kind][0](trees.table, targets=("goal", "state"))
    host = encoder.encode(trees.roots, trees.ids)
    view = encoding.horizon(trees.table, trees.roots, 1, task_ids=trees.ids, merge=False)
    caps = capacities_for(encoder, view, host)
    edges = np.diff(np.asarray(view.edge_offsets))
    total, most = int(edges.sum()), int(edges.max())

    def encode(rows, ids, most, capacity):
        found = expand_flat(trees.table, rows, ids, capacity=capacity)
        return ej.encode(encoder, task_ids=ids, inputs={"tree": ej.successor_tree(rows, found, most)}, capacities=caps)

    encode = jax.jit(encode, static_argnums=(2, 3))
    rows, ids = put(halves(trees.roots), dev), put(np.asarray(trees.ids, np.int32), dev)
    batch = encode(rows, ids, most, total + 2)
    assert int(batch.overflow) == 0 and graphs_of(batch) == graphs_of(host)
    # outside of a traced function the encoder's own arguments do
    assert graphs_of(ej.encode(encoder, rows, ids)) == graphs_of(host)
    assert graphs_of(ej.encode(encoder, rows, ids, actions=expand_flat(
        trees.table, rows, ids, capacity=total + 2))) == graphs_of(host)
    with pytest.raises(ValueError, match="how many successors a traced row has is not known"):
        jax.jit(lambda rows: ej.encode(encoder, rows, ids, capacities=caps))(rows)
    # an expansion that is cut off and a row with more successors than its tree holds are reported, not encoded
    assert encode(rows, ids, most, total - 1).sizes["invalid_input"]
    assert encode(rows, ids, most - 1, total + 2).sizes["invalid_input"]


@pytest.mark.parametrize("dev", jax_devices())
def test_the_derived_words_of_a_tree(trees_of, dev):  # noqa: F811
    trees = trees_of("philosophers__p03-phil4")
    encoder = encoding.FlatTransitionEncoder(trees.table)
    first = rl.expand(trees.table, trees.roots, trees.ids, derived=True)
    ids = np.asarray(trees.ids, np.int32)[np.asarray(first.parent)]
    count = len(rl.expand(trees.table, np.asarray(first.succ), ids).parent)
    rows, ids, above = (put(x, dev) for x in (halves(first.succ), ids, halves(first.derived)))
    found = expand_flat(trees.table, rows, ids, capacity=count, derived=True)
    tree = ej.successor_tree(rows, found, count, derived=above)
    batch = ej.encode(encoder, derived=above, task_ids=ids, inputs={"tree": tree})
    assert graphs_of(batch) == graphs_of(
        encoder.encode(np.asarray(first.succ), np.asarray(ids)))
    with pytest.raises(ValueError, match="or neither"):
        ej.successor_tree(rows, found, count)


def test_the_arguments_of_a_tree_are_checked(trees_of):  # noqa: F811
    trees = trees_of("gripper__prob05")
    rows, ids = jnp.asarray(halves(trees.roots)), jnp.asarray(trees.ids, jnp.int32)
    found = expand_flat(trees.table, rows, ids, capacity=64)
    with pytest.raises(ValueError, match="expand with rows=True"):
        ej.successor_tree(rows, expand_flat(trees.table, rows, ids, capacity=64, rows=False), 8)
    with pytest.raises(ValueError, match="the expansion is of 3 rows, not of 2"):
        ej.successor_tree(rows[:2], found, 8)
    with pytest.raises(ValueError, match="words, their successors"):
        ej.successor_tree(jnp.concatenate([rows, rows], axis=1), found, 8)
    encoder = encoding.FlatHorizonEncoder(trees.table, horizon_mode="full")
    with pytest.raises(TypeError, match="encodes trees: pass a HorizonView"):
        ej.encode(encoder, rows, ids)
    view = trees.view(1)
    with pytest.raises(ValueError, match="given twice"):
        ej.encode(encoder, view, inputs={"tree": view})


def test_the_registration_of_a_horizon_encoder(trees_of):  # noqa: F811
    """One handle per encoder, which goes with it; an environment takes no encoder of trees."""
    trees = trees_of("gripper__prob05")
    encoder = encoding.FlatHorizonEncoder(trees.table, horizon_mode="full")
    assert ej.registered(encoder) is None
    handle = ej.register(encoder)
    assert ej.register(encoder) == ej.registered(encoder) == handle
    ej.unregister(encoder)
    assert ej.registered(encoder) is None
    defined = weakref.ref(ej._definition_of(encoder))
    ej.register(encoder)
    del encoder
    gc.collect()
    assert defined() is None
    with pytest.raises(ValueError, match="encodes trees, not the rows of an environment"):
        ej._check_observation(encoding.FlatHorizonEncoder(trees.table, horizon_mode="full"), False)
