"""Batches of every kind for the tests of mymyr.encoding.wl on tensors, and the comparison of their colours with those
of the batch in host memory. A batch of the host becomes a DeviceFlatBatch of the same arrays (``tensors_of``), exact or
with room for more, where the entries past the batch hold anything."""

import random

import numpy as np
import torch

import encoding_fixtures as fixtures
import mymyr
import test_wl
from conftest import ROOT, text_task, walk
from horizon_support import expand_horizons
from mymyr import encoding, rl
from mymyr.encoding import wl
from mymyr.encoding._device import DeviceFlatBatch, layout_of
from test_wl import BLOCKS, HISTORY, Arena, expanded, front_end, random_graph, rows

GARBAGE = 0x5A
SPARE = 7  # the entries of each kind that a batch with room has beside its own

# ------------------------------------------------------------------------------------------------ kinds of batches


def _preset(name=BLOCKS, steps=2, **options):
    encoder = encoding.FlatRelationEncoder(text_task(name), **options)
    states = rows(text_task(name), steps=steps, walks=1)
    call = {"actions": expanded(text_task(name), states)} if options.get("include_actions") else {}
    return encoder, encoder.encode(states, **call)


def _simple(outputs):
    task = text_task("logistics00__probLOGISTICS-6-1")
    states = rows(task, steps=2, walks=1)
    encoder = (encoding.SimpleEncoder(task, target_sources=("goal",)) if outputs == ("simple",) else
               encoding.FlatRelationEncoder(task, outputs=outputs, target_sources=("goal",)))
    return encoder, encoder.encode(states)


def _numeric(name, layout, dtype):
    task = mymyr.Task.from_text(ROOT / f"tests/data/numeric_tasks/{name}.txt")
    encoder = encoding.FlatRelationEncoder(task, layout=layout, numeric_dtype=dtype, include_actions=False)
    return encoder, encoder.encode(walk(task, steps=3, walks=1))


def _history(layout):
    task = fixtures.task(BLOCKS)
    states, steps = fixtures.history_walk(task, seed=5, steps=(3, 0, 2, 2), with_actions=True)
    encoder = encoding.FlatRelationEncoder(task, layout=layout, **HISTORY)
    return encoder, encoder.encode(states, history=encoding.history_masks(encoder, steps))


def _horizon(mode):
    task = text_task(BLOCKS)
    encoder = encoding.FlatHorizonEncoder(task, horizon_mode=mode)
    return encoder, encoder.encode(expand_horizons(task, rows(task, steps=1, walks=1), depth=2, max_children=2))


def _transitions():
    task = text_task(BLOCKS)
    states = rows(task, steps=2, walks=1)
    encoder = encoding.FlatTransitionEncoder(task)
    return encoder, encoder.encode(states, actions=expanded(task, states))


def _collections(layout, index):
    front_end()
    from test_encoding_relations import BLOCKS as directory
    from test_encoding_relations import call_inputs, definition, random_rows
    table = rl.TaskTable([mymyr.Task.from_pddl(directory / "domain.pddl", directory / f"{p}.pddl")
                          for p in ("smedium", "probBLOCKS-8-0")])
    spec, handles = definition()
    drawn = random_rows(table, random.Random(3), 8, 5, 4, True)
    encoder = encoding.FlatRelationEncoder(table, spec=spec, layout=layout, index_dtype=index)
    return encoder, encoder.encode(
        [row["state"] for row in drawn], np.array([row["instance"] for row in drawn], np.int32),
        inputs=call_inputs(handles, drawn, 5, 4, True, table.words))


def _shared(layout):
    front_end()
    domain = mymyr.Domain.from_string((ROOT / "tests/data/ipc/ferry-ipc/train/domain.pddl").read_text())
    tasks = []
    for cars, places in ((1, 2), (2, 1), (2, 2), (3, 1)):
        c, p = (" ".join(f"{kind}{i}" for i in range(n)) for kind, n in (("c", cars), ("l", places)))
        tasks.append(mymyr.Task(domain.instantiate_string(
            f"(define (problem p) (:domain ferry) (:objects {c} - car {p} - location) (:init (empty-ferry) "
            "(at-ferry l0) " + " ".join(f"(at {car} l0)" for car in c.split()) + ") (:goal (at c0 l0)))")))
    table = rl.TaskTable(tasks)
    ids = np.array([3, 1, 3, 0, 1], np.int32)
    states = np.zeros((len(ids), table.words), np.uint64)
    for g, i in enumerate(ids.tolist()):
        words = np.asarray(tasks[i].encode([tasks[i].initial_state]))[0]
        states[g, : len(words)] = words
    encoder = encoding.FlatRelationEncoder(table, statics="shared", layout=layout, include_actions=False)
    return encoder, encoder.encode(states, ids)


def _graphs(count=60, most=6, seed=4, **options):
    arena, rng = Arena(most), random.Random(seed)
    graphs = [random_graph(rng, most) for _ in range(count)]
    return arena.encoder(test_wl.ARITIES, **options), arena.encode(graphs, test_wl.ARITIES, **options)


KINDS = {
    "graphs": _graphs,
    "graphs in the relation layout": lambda: _graphs(layout="relation", index_dtype="int64"),
    "preset": _preset,
    "unsatisfied goals in the relation layout": lambda: _preset(
        layout="relation", goal_derivations=("plain", "satisfied", "unsatisfied"), target_sources=("goal",)),
    "arity 0 and int64": lambda: _preset(nullary="arity0", index_dtype="int64"),
    "virtual nodes": lambda: _preset(predicate_virtual_nodes=True, layout="relation"),
    "implicit entities": lambda: _preset(entity_arrays="auto", nullary="omit", include_actions=False,
                                         goal_derivations=("plain",)),
    "derived atoms": lambda: _preset("philosophers__p03-phil4"),
    "actions": lambda: _preset(include_actions=True, target_sources=("goal", "action")),
    "history": lambda: _history("graph"),
    "history in the relation layout": lambda: _history("relation"),
    "numeric": lambda: _numeric("cs-counters", "graph", "float32"),
    "numeric in the relation layout": lambda: _numeric("cs-drone", "relation", "float64"),
    "collections": lambda: _collections("graph", "int32"),
    "collections in the relation layout": lambda: _collections("relation", "int64"),
    "simple": lambda: _simple(("simple",)),
    "simple beside relations": lambda: _simple(("relations", "simple")),
    "shared statics": lambda: _shared("graph"),
    "shared statics in the relation layout": lambda: _shared("relation"),
    "horizon full": lambda: _horizon("full"),
    "horizon delta": lambda: _horizon("delta"),
    "horizon action": lambda: _horizon("action"),
    "transitions": _transitions,
}

# ------------------------------------------------------------------------------------------------ batches of tensors


def device_or_skip(name):
    import pytest

    if name == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    try:
        import mymyr.cuda
    except ImportError:
        pytest.skip("mymyr was built without the CUDA backend")
    if not mymyr.cuda.available():
        pytest.skip("mymyr sees no CUDA device")
    return torch.device("cuda", 0)


def tensor(array, device):
    array = np.asarray(array)
    return torch.from_numpy(np.array(array.view(np.int64) if array.dtype == np.uint64 else array)).to(device)


def arrays_of(encoder, batch):
    """The arrays of a host batch by name."""
    layout = layout_of(encoder)
    held = {name: np.asarray(value) for name, value in batch.as_dict("numpy").items() if isinstance(value, np.ndarray)}
    names = [*DeviceFlatBatch.array_names[:-2], *layout.collection_arrays()]
    return {name: held[name] for name in names if name in held}


def _counts(encoder, batch, arrays):
    layout, graphs = layout_of(encoder), batch.num_graphs
    entities = int(arrays["entity_offsets"][graphs])
    if layout.emits_relations:
        tuples, args = int(arrays["relation_offsets"][-1]), len(arrays["relation_args"])
    else:
        tuples, args = len(arrays["node_label"]) - entities, arrays["edge_index"].shape[1] // 2
    return graphs, entities, tuples, args


def tensors_of(encoder, batch, device, *, spare=None, live=True, overflow=0):
    """The batch as a DeviceFlatBatch on `device`: exact, or with `spare` more entries of everything, which hold
    garbage, the size words with the bits `overflow` and, with `live`, the count of the graphs."""
    layout, arrays = layout_of(encoder), arrays_of(encoder, batch)
    graphs, entities, tuples, args = _counts(encoder, batch, arrays)
    if spare is None:
        held = {name: tensor(array, device) for name, array in arrays.items()}
        held["static_sizes"] = torch.zeros(3, dtype=torch.int64, device=device)
        held["_entity_capacity"] = entities
        return DeviceFlatBatch(encoder, held, True)
    held = {}
    for name, array in arrays.items():
        more = spare
        if name in ("relation_offsets", "relation_arg_offsets"):
            more = spare * layout.relations
        elif name in ("static_offsets", "static_arg_offsets"):
            more = spare * layout.static_relations
        elif name == "static_relations":
            more = 0
        elif name == "node_label":
            # the nodes of a batch with room: its entities, its arguments and a node for each tuple without them
            more = entities + spare + args + spare + (graphs + spare) * layout.argumentless_relations - len(array)
        elif name in ("edge_index", "edge_label"):
            more = 2 * spare
        shape = (*array.shape[:-1], array.shape[-1] + more) if name != "relation_counts" else (graphs + spare,
                                                                                               array.shape[1])
        grown = np.full(shape, 0 if name == "static_task_ids" else GARBAGE, array.dtype)
        grown[tuple(slice(0, extent) for extent in array.shape)] = array
        held[name] = tensor(grown, device)
    words = [entities, tuples, args, 0, 0, overflow, *(0 for _ in layout.collections)] + ([0] if layout.numeric else [])
    held["sizes"] = torch.tensor(words, dtype=torch.int64, device=device)
    held["static_sizes"] = torch.zeros(3, dtype=torch.int64, device=device)
    held["_entity_capacity"] = entities + spare
    out = DeviceFlatBatch(encoder, held, False)
    if live:
        out._device_graphs = torch.tensor([graphs], dtype=torch.int64, device=device)
    return out


def extents_of(batch):
    """The graphs, entities and tuples of the results for a batch of tensors."""
    layout, arrays = batch._layout, batch._arrays
    graphs = len(arrays["num_objects"])
    entities = len(arrays["entity_role"]) if layout.entity_arrays else batch._entity_capacity
    tuples = (len(arrays["relation_args"]) + graphs * layout.argumentless_relations if layout.emits_relations else
              len(arrays["node_label"]) - entities)
    return graphs, entities, tuples


# ------------------------------------------------------------------------------------------------ comparisons


def outcome(call):
    """What a call gives, or the message of its error."""
    try:
        return call()
    except ValueError as error:
        return str(error)


def wanted(host, extents, tuples=True):
    """The results of the host in arrays of the extents of a batch of tensors, as tensors have them."""
    def grown(array, extent, fill=0):
        out = np.full((*array.shape[:-1], extent), fill, array.dtype)
        out[..., : array.shape[-1]] = array
        return out.view(np.int64) if out.dtype == np.uint64 else out

    out = [grown(np.asarray(host.graph), extents[0]), grown(np.asarray(host.entity), extents[1]),
           grown(np.asarray(host.tuple), extents[2]) if tuples else None]
    if isinstance(host, wl.Stable):
        out.append(grown(np.asarray(host.round), extents[0], -1))
    return [*out, np.int64(host.status)]


def assert_colors(got, expected, device):
    """The tensors of a call are those arrays."""
    if isinstance(expected, str) or isinstance(got, str):
        assert got == expected
        return
    for name, mine, want in zip(type(got)._fields, got, expected, strict=True):
        assert (mine is None) == (want is None), name
        if want is None:
            continue
        assert mine.device == device and mine.shape == want.shape and str(mine.dtype) == f"torch.{want.dtype}", name
        np.testing.assert_array_equal(mine.cpu().numpy(), want, err_msg=name)


def assert_host_colors(encoder, batch, tensors, call):
    """``call(tensors)`` gives what ``call(batch)`` does, in the extents of the tensors."""
    host = outcome(lambda: call(batch))
    if not isinstance(host, str):
        host = wanted(host, extents_of(tensors), host.tuple is not None)
    assert_colors(outcome(lambda: call(tensors)), host, tensors.device)
    return host
