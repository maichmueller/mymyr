"""Goal and subgoal nodes of horizons and transitions on the device: every form of test_encoding_horizon_nodes.py equals
the host encoder bit for bit, exact and with capacities. That file compares the host with a reference.

    env CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python -m pytest tests/python/test_encoding_horizon_nodes_device.py
"""

import itertools

import numpy as np
import pytest

import mymyr
from mymyr import encoding
from conftest import ROOT
from test_encoding_cuda import device_masks, exact_capacities, gpu, same_batch, to_device
from test_encoding_device_actions import upload
from test_encoding_horizon_nodes import (FORMS, MODES, POLICIES, TASKS, TRANSITIONS, Trees, options_of,
                                         trees_of)  # noqa: F401

pytest.importorskip("torch")


def inputs_of(trees, encoder, names):
    """The goals and layers of the trees, on the host and on the device."""
    host = trees.inputs(encoder, *names)
    return host, {key: device_masks(value, gpu()) for key, value in host.items()}


def check(host, device):
    """``host(**capacities)`` and ``device(**capacities)`` give the same batch: exact, at the exact and at larger
    capacities, and the same report of each capacity that is one too small."""
    exact = host()
    same_batch(exact, device())
    need = exact_capacities(exact)
    short = [dict(need, **{unit: need[unit] - 1}) for unit in ("entities", "args", "targets") if need[unit]]
    for capacities in (need, {unit: size + 5 for unit, size in need.items()}, *short):
        expected, batch = host(capacities=capacities), device(capacities=capacities)
        same_batch(expected, batch)
        assert batch.sizes == expected.sizes and expected.sizes["overflow"] == (capacities in short)
    return exact


def check_view(encoder, trees, depth, *names):
    host, device = inputs_of(trees, encoder, names)
    view = trees.view(depth)
    there = upload(view, gpu())
    return check(lambda **more: encoder.encode(view, **host, **more),
                 lambda **more: encoder.encode(there, **device, **more))


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", FORMS)
def test_every_form_equals_the_host(trees_of, name, form):  # noqa: F811
    trees = trees_of(name)
    for mode, policy in itertools.product(MODES, POLICIES):
        encoder = encoding.FlatHorizonEncoder(trees.table, root_policy=policy, **options_of(form, mode))
        batch = check_view(encoder, trees, 1, "goals", "subgoals")
        roles = {encoder.entity_role_names[code] for code in np.unique(batch.entity_role)}
        assert any(role.startswith(("goal", "subgoal")) for role in roles)
        check_view(encoder, trees, 2, "subgoals")


@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
@pytest.mark.parametrize("mode", MODES)
def test_the_levels_of_repeated_literals_equal_the_host(trees_of, mode, policy):  # noqa: F811
    for name, form in itertools.product(TASKS[:3], ("goals", "open-goals", "undivided")):
        trees = trees_of(name)
        encoder = encoding.FlatHorizonEncoder(trees.table, repeated_literals=policy, **options_of(form, mode))
        check_view(encoder, trees, 2, "goals", "subgoals")


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
@pytest.mark.parametrize("domain, problems", [("beacons", ("p01", "p02")), ("blocks", ("smedium", "probBLOCKS-8-0"))])
def test_the_instances_of_a_table_equal_the_host(domain, problems):
    """beacons: derived literals among the goals of the instances, of the graphs and of the layers."""
    gpu()
    pddl = ROOT / "tests/data/pddl" / domain
    trees = Trees([mymyr.Task.from_pddl(pddl / "domain.pddl", pddl / f"{p}.pddl") for p in problems], seed=11)
    for mode, form in itertools.product(MODES, ("states-and-goals", "undivided", "relation-major")):
        encoder = encoding.FlatHorizonEncoder(trees.table, **options_of(form, mode))
        check_view(encoder, trees, 2)
        check_view(encoder, trees, 1, "goals", "subgoals")


@pytest.mark.parametrize("kind", TRANSITIONS)
@pytest.mark.parametrize("name", TASKS)
def test_transitions_equal_the_host(trees_of, name, kind):  # noqa: F811
    trees, (cls, mode) = trees_of(name), TRANSITIONS[kind]
    for form in ("goals", "open-goals", "relation-major"):
        options = options_of(form, mode)
        del options["horizon_mode"]
        encoder = cls(trees.table, **options)
        host, device = inputs_of(trees, encoder, ("goals", "subgoals"))
        words, ids = to_device(trees.roots, gpu()), to_device(trees.ids, gpu())
        check(lambda **more: encoder.encode(trees.roots, trees.ids, **host, **more),
              lambda **more: encoder.encode(words, ids, **device, **more))
