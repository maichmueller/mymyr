"""What the calls of mymyr.encoding.wl take on which arrays, as data: the tables of docs/wl.md (``CALLS``, ``BATCHES``
and ``table``), with an example of every kind of batch (``KINDS``). Then the batches of the arrays of torch and JAX for
the tests: a batch of the host becomes a DeviceFlatBatch (``tensors_of``) or a JaxFlatBatch (``jax_of``) of the same
arrays, exact or with room for more, where the entries past the batch hold anything, and ``assert_host_colors`` compares
its colours with those of the batch in host memory."""

import random
import textwrap
from typing import Any, NamedTuple

import numpy as np

import encoding_fixtures as fixtures
import mymyr
import test_wl
from conftest import ROOT, text_task, walk
from encoding_options import UNDIVIDED
from horizon_support import expand_horizons
from mymyr import encoding, rl
from mymyr.encoding import wl
from mymyr.encoding._device import DeviceFlatBatch, layout_of
from test_wl import BLOCKS, HISTORY, Arena, front_end, random_graph, rows

GARBAGE = 0x5A
SPARE = 7  # the entries of each kind that a batch with room has beside its own

# ------------------------------------------------------------------------------------------------ the tables


class No(NamedTuple):
    """Why something does not work: the footnote of the table, and what the error says."""

    why: str
    error: str
    cell = "no"


class Except(NamedTuple):
    """What does not work of something that does otherwise."""

    why: str
    error: str
    cell = "yes"


ON_THE_HOST = No("How many steps, classes or pairs there are depends on the colours, and the result is on the host. "
                 "Take `refine` or `stable` there, and make this call on their colours or on the batch outside.",
                 "^mymyr: wl: {call} counts classes on the host, .* so it cannot be part of ")
NOT_IN_JAX = {
    "horizons": No("The encoder in JAX has no operands for the nodes and edges of a horizon or a transition.",
                   "the JAX FFI does not encode horizons or transitions"),
    "numeric": No("The encoder in JAX has no array for the values.", "the JAX FFI has no numeric output buffer"),
    "simple": No("The encoder in JAX has no arrays for the nodes and edges.", "the JAX FFI does not encode Simple"),
    "shared": No("The encoder in JAX has no arrays for the blocks of the instances.",
                 "the JAX FFI .*(static|shared)"),
}
SIMPLE_ON_DEVICES = Except("The encoder does not make the Simple graph with numeric functions or of a horizon on a "
                           "device.", "the device does not encode Simple")

DEVICE_BATCH = Except("Of a `DeviceFlatBatch`: what an encoder gives for CUDA tensors, and on the CPU what "
                      "`DeviceFlatBatch.from_arrays` and `from_call` make of the results of the ops `mymyr::encode_flat` "
                      "and `mymyr::encode_flat_v2`. The `FlatBatch` of an encoder call on the CPU is no tensor code.",
                      "mymyr: wl: the batch is a FlatBatch, which torch.compile cannot trace")

# where a call runs: the eager calls, then those that are part of something compiled
PLACES = ("NumPy", "torch, CPU", "torch, CUDA", "JAX, CPU", "JAX, CUDA")
COMPILED = ("CUDA graph capture", "`torch.compile`", "`jax.jit`, `lax.scan`, `jax.vmap`")
CALLS = {
    "`refine`, `k` 1, 2 and 3 in both variants, over multisets and sets": {"`torch.compile`": DEVICE_BATCH},
    "`stable`, the same": {"`torch.compile`": DEVICE_BATCH},
    "`hierarchy`, the same": dict.fromkeys(COMPILED, ON_THE_HOST),
    "`conflicts`": dict.fromkeys(COMPILED, ON_THE_HOST),
}
FRAMEWORKS = ("NumPy", "torch", "JAX")
BATCHES = {
    "relations in both layouts and index types, with goals, targets, virtual nodes and derived atoms": {},
    "subgoal layers and history steps": {},
    "goals split by the previous state of the rows (`previous=`)": {},
    "exact, with capacities, and with a count of live rows": {},
    "a definition (`spec=`) with collections and their fields": {},
    "a definition with nodes of facts, goal literals and actions": {},
    "a definition with rows that name rows, actions and nodes, trees and the states after the actions": {},
    "action rows (`actions=`)": {},
    "horizons and transitions": {"JAX": NOT_IN_JAX["horizons"]},
    "numeric functions": {"JAX": NOT_IN_JAX["numeric"]},
    "the Simple graph, alone and beside the relations": {"torch": SIMPLE_ON_DEVICES, "JAX": NOT_IN_JAX["simple"]},
    "shared statics": {"JAX": NOT_IN_JAX["shared"]},
    "suites": {},
}


def table(first, columns, data):
    """A table of `data` (the cells of each row that are no "yes") in Markdown, with its footnotes."""
    notes = []

    def cell(note):
        if note is None:
            return "yes"
        if note.why not in notes:
            notes.append(note.why)
        return f"{note.cell} ({'abcdefgh'[notes.index(note.why)]})"

    lines = [f"| {' | '.join((first, *columns))} |", "|---" * (1 + len(columns)) + "|"]
    for name, cells in data.items():
        lines.append(f"| {' | '.join((name, *(cell(cells.get(column)) for column in columns)))} |")
    lines.append("")
    for letter, why in zip("abcdefgh", notes, strict=False):
        lines += textwrap.wrap(f"- ({letter}) {why}", 120, subsequent_indent="  ", break_on_hyphens=False)
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ kinds of batches


def moved(value: Any, put: Any) -> Any:
    """The arguments of an encoder with `put(array)` for each array in them."""
    if isinstance(value, np.ndarray):
        return put(value)
    if isinstance(value, dict):
        return {name: moved(each, put) for name, each in value.items()}
    if isinstance(value, encoding.RowRing):
        first = None if value.first is None else put(value.first)
        return encoding.RowRing(put(value.count), put(value.head), first, **moved(value.fields, put))
    if isinstance(value, encoding.HorizonView):
        fields = ("nodes", "node_offsets", "edge_offsets", "edge_src", "edge_dst", "edge_schema", "edge_binding",
                  "task_ids")
        return encoding.HorizonView(**{name: moved(getattr(value, name), put) for name in fields})
    return tuple(moved(each, put) for each in value) if isinstance(value, tuple) else value


class Case:
    """An encoder with the arguments of a call of it, in NumPy. `expand`: the task whose expansion of the rows are the
    actions of the batch."""

    def __init__(self, encoder, *args, expand=None, **options):
        self.encoder, self.args, self.options, self.expand = encoder, args, options, expand

    def encode(self, put=lambda array: array, encode=None):
        """The batch of the encoder, or what `encode` gives for the arguments, whose arrays `put` moved."""
        args, options = moved(self.args, put), moved(self.options, put)
        if self.expand is not None:
            # the module of an array: numpy, torch or jaxlib
            how = {"framework": type(args[0]).__module__.split(".")[0].removesuffix("lib")}
            ids = put(np.zeros(len(self.args[0]), np.int32))
            options["actions"] = rl.expand(self.expand, args[0], ids, **how)
        return (self.encoder.encode if encode is None else encode)(*args, **options)


def _preset(name=BLOCKS, steps=2, **options):
    encoder = encoding.FlatRelationEncoder(text_task(name), **options)
    return Case(encoder, rows(text_task(name), steps=steps, walks=1),
                expand=text_task(name) if options.get("include_actions") else None)


def _simple(outputs):
    task = text_task("logistics00__probLOGISTICS-6-1")
    encoder = (encoding.SimpleEncoder(task, targets=("goal",)) if outputs == ("simple",) else
               encoding.FlatRelationEncoder(task, outputs=outputs, targets=("goal",)))
    return Case(encoder, rows(task, steps=2, walks=1))


def _numeric(name, layout, dtype):
    task = mymyr.Task.from_text(ROOT / f"tests/data/numeric_tasks/{name}.txt")
    encoder = encoding.FlatRelationEncoder(task, layout=layout, numeric_dtype=dtype, include_actions=False)
    return Case(encoder, np.asarray(task.encode(walk(task, steps=3, walks=1))))


def _history(layout):
    task = fixtures.task(BLOCKS)
    states, steps = fixtures.history_walk(task, seed=5, steps=(3, 0, 2, 2), with_actions=True)
    encoder = encoding.FlatRelationEncoder(task, layout=layout, **HISTORY)
    return Case(encoder, np.asarray(states), history=encoding.history_masks(encoder, steps))


def _layers(layout, **goals):
    """Goals of the rows and two layers of subgoals: the atoms of other rows. `goals`: the options of their relations
    and nodes, by default undivided ones."""
    task = text_task(BLOCKS)
    states = rows(task, steps=3, walks=1)
    encoder = encoding.FlatRelationEncoder(task, layout=layout, max_goal_level=2,
                                           **(goals or {"targets": ("goal", "subgoal"), **UNDIVIDED}))
    none = np.zeros_like(states)
    layers = np.stack([np.roll(states, 1, 0), np.roll(states, 2, 0)], 1)
    return Case(encoder, states, goals=(np.flip(states, 0).copy(), none), subgoals=(layers, np.zeros_like(layers)))


def _previous(name, layout, **goals):
    """Rows whose previous states are other rows, and their goals split by them."""
    task = text_task(name)
    states = rows(task, steps=6, walks=2)
    encoder = encoding.FlatRelationEncoder(task, layout=layout, include_actions=False, **goals)
    return Case(encoder, states, previous=np.roll(states, 2, 0))


def _horizon(mode):
    task = text_task(BLOCKS)
    encoder = encoding.FlatHorizonEncoder(task, horizon_mode=mode)
    return Case(encoder, expand_horizons(task, rows(task, steps=1, walks=1), depth=2, max_children=2))


def _transitions():
    task = text_task(BLOCKS)
    return Case(encoding.FlatTransitionEncoder(task), rows(task, steps=2, walks=1), expand=task)


def _collections(layout, index):
    front_end()
    from test_encoding_relations import BLOCKS as directory
    from test_encoding_relations import call_inputs, definition, random_rows
    tasks = rl.TaskTable([mymyr.Task.from_pddl(directory / "domain.pddl", directory / f"{p}.pddl")
                          for p in ("smedium", "probBLOCKS-8-0")])
    spec, handles = definition()
    drawn = random_rows(tasks, random.Random(3), 8, 5, 4, True)
    encoder = encoding.FlatRelationEncoder(tasks, spec=spec, layout=layout, index_dtype=index)
    states = np.zeros((len(drawn), tasks.words), np.uint64)
    for g, row in enumerate(drawn):
        words = np.asarray(row["state"].words)
        states[g, : len(words)] = words
    return Case(encoder, states, np.array([row["instance"] for row in drawn], np.int32),
                inputs=call_inputs(handles, drawn, 5, 4, True, tasks.words))


def _nodes(layout, index):
    """Nodes of facts, goal literals and actions, in relations of one and of two of them, with goals of the rows: the
    atoms of other rows."""
    from test_encoding_definitions import several_nodes

    task = text_task(BLOCKS)
    states = rows(task, steps=2, walks=1)
    encoder = encoding.FlatRelationEncoder(task, spec=several_nodes(), layout=layout, index_dtype=index)
    return Case(encoder, states, goals=(np.flip(states, 0).copy(), np.zeros_like(states)), expand=task)


def _links(layout, index):
    """Rows with a state each that name the row before them, an action and a goal, some of them dropped by their ring,
    and the changes and the goals that the actions of the call give."""
    from test_encoding_rows import keys_of

    task = text_task(BLOCKS)
    states, rng = rows(task, steps=2, walks=1), np.random.default_rng(5)
    spec = encoding.EncodingSpec()
    p, visits, actions = spec.each_domain_predicate(static=False), spec.input.rows("visits"), spec.actions
    visit, goal = spec.entities("visit", visits), spec.entities("goal", spec.goal)
    move = spec.entities("move", actions.of(spec.each_normalized_action_family()))
    before, act = visits.ref("before", visits, optional=True), visits.ref("act", actions, optional=True)
    spec.relation("chose", visits, visit[visits] + move[act])
    spec.relation("follows", visits, visit[before] + visit[visits] + goal[visits.ref("aim", goal)])
    new = visits.states("state").facts(p) - spec.state.facts(p)
    spec.relation("new_" + p.name, new, visit[new] + new.objects)
    adds = actions.after.facts(p) - spec.state.facts(p)
    spec.relation("adds_" + p.name, adds, move[adds] + adds.objects)
    gain = spec.goal.facts(p, 1).false_in(spec.state).true_in(actions.after)
    spec.relation("reaches_" + p.name, gain, move[gain] + goal[gain])
    encoder = encoding.FlatRelationEncoder(task, spec=spec, layout=layout, index_dtype=index)
    n, k = len(states), 4
    count, first = rng.integers(0, k + 1, n, np.int32), rng.integers(0, 9, n, np.int32)
    head, place = rng.integers(0, k, n, np.int32), np.arange(k, dtype=np.int32)
    serial = first[:, None] + (place - head[:, None]) % k  # of the row in each slot
    pairs = rng.integers(0, len(task.objects), (n * k, 2)).tolist()
    aims = keys_of(task, [("on", pair, True) for pair in pairs]).astype(np.int32)  # not all of them are goals
    ring_rows = encoding.RowRing(
        count, head, first, state=states[rng.integers(0, n, (n, k))], before=(serial - 1).astype(np.int32),
        act=rng.integers(-1, 1, (n, k), np.int32), aim=aims.reshape(n, k))
    return Case(encoder, states, inputs={"visits": ring_rows}, expand=task)


def _tree(layout, index):
    """The states and the edges of a tree under each of some roots, as rows."""
    from test_encoding_rows import padded_trees

    encoder, tree = padded_trees()
    return Case(encoding.FlatRelationEncoder(encoder.table, spec=encoder.spec, layout=layout, index_dtype=index),
                inputs={"tree": tree})


def _shared(layout):
    front_end()
    domain = mymyr.Domain.from_string((ROOT / "tests/data/ipc/ferry-ipc/train/domain.pddl").read_text())
    tasks = []
    for cars, places in ((1, 2), (2, 1), (2, 2), (3, 1)):
        c, p = (" ".join(f"{kind}{i}" for i in range(n)) for kind, n in (("c", cars), ("l", places)))
        tasks.append(mymyr.Task(domain.instantiate_string(
            f"(define (problem p) (:domain ferry) (:objects {c} - car {p} - location) (:init (empty-ferry) "
            "(at-ferry l0) " + " ".join(f"(at {car} l0)" for car in c.split()) + ") (:goal (at c0 l0)))")))
    tasks_table = rl.TaskTable(tasks)
    ids = np.array([3, 1, 3, 0, 1], np.int32)
    states = np.zeros((len(ids), tasks_table.words), np.uint64)
    for g, i in enumerate(ids.tolist()):
        words = np.asarray(tasks[i].encode([tasks[i].initial_state]))[0]
        states[g, : len(words)] = words
    return Case(encoding.FlatRelationEncoder(tasks_table, statics="shared", layout=layout, include_actions=False),
                states, ids)


def _graphs(count=60, most=6, seed=4, **options):
    arena, rng = Arena(most), random.Random(seed)
    states, ids, inputs = arena.arguments([random_graph(rng, most) for _ in range(count)], test_wl.ARITIES)
    return Case(arena.encoder(test_wl.ARITIES, **options), states, ids, inputs=inputs)


(_RELATIONS, _LAYERS, _PREVIOUS, _ROOM, _DEFINITION, _NODES, _LINKS, _ACTIONS, _HORIZONS, _NUMERIC, _SIMPLE, _STATICS,
 _SUITES) = BATCHES
# for each kind of batch the row of BATCHES that it is an example of, and what makes its Case; the row _ROOM is every
# kind with capacities, and _SUITES several batches in one
KINDS = {
    "graphs": (_DEFINITION, _graphs),
    "graphs in the relation layout": (_DEFINITION, lambda: _graphs(layout="relation", index_dtype="int64")),
    "preset": (_RELATIONS, _preset),
    "unsatisfied goals in the relation layout": (_RELATIONS, lambda: _preset(
        layout="relation", goal_derivations=("plain", "satisfied", "unsatisfied"), targets=("goal",))),
    "goal nodes of which the open ones are targets": (_RELATIONS, lambda: _preset(
        nodes=("object", "goal"), targets=("goal_unsatisfied",), predicate_virtual_nodes=True)),
    "arity 0 and int64": (_RELATIONS, lambda: _preset(nullary="arity0", index_dtype="int64")),
    "virtual nodes": (_RELATIONS, lambda: _preset(predicate_virtual_nodes=True, layout="relation")),
    "implicit entities": (_RELATIONS, lambda: _preset(entity_arrays="auto", nullary="omit", include_actions=False,
                                                      goal_derivations=("plain",))),
    "derived atoms": (_RELATIONS, lambda: _preset("philosophers__p03-phil4")),
    "goals and subgoals of the rows": (_LAYERS, lambda: _layers("graph")),
    "subgoals in the relation layout": (_LAYERS, lambda: _layers("relation")),
    "divided goals and subgoals of the rows": (_LAYERS, lambda: _layers(
        "graph", nodes=("object", "goal", "subgoal", "action"), targets=("goal_unsatisfied", "subgoal_satisfied"))),
    "divided subgoals in the relation layout": (_LAYERS, lambda: _layers("relation", targets=("goal", "subgoal"))),
    "goals newly and still satisfied": (_PREVIOUS, lambda: _previous(
        BLOCKS, "graph", goal_derivations=("added_satisfied", "added_unsatisfied", "kept_satisfied",
                                           "kept_unsatisfied"), targets=("goal",))),
    "newly satisfied goals in the relation layout": (_PREVIOUS, lambda: _previous(
        "philosophers__p03-phil4", "relation", goal_derivations=("plain", "added_satisfied"),
        targets=("goal_added_satisfied",))),
    "history": (_LAYERS, lambda: _history("graph")),
    "history in the relation layout": (_LAYERS, lambda: _history("relation")),
    "actions": (_ACTIONS, lambda: _preset(include_actions=True, targets=("goal", "action"))),
    "numeric": (_NUMERIC, lambda: _numeric("cs-counters", "graph", "float32")),
    "numeric in the relation layout": (_NUMERIC, lambda: _numeric("cs-drone", "relation", "float64")),
    "collections": (_DEFINITION, lambda: _collections("graph", "int32")),
    "collections in the relation layout": (_DEFINITION, lambda: _collections("relation", "int64")),
    "nodes of facts, goals and actions": (_NODES, lambda: _nodes("graph", "int32")),
    "nodes of facts, goals and actions in the relation layout": (_NODES, lambda: _nodes("relation", "int64")),
    "rows that name rows, actions and goals": (_LINKS, lambda: _links("graph", "int32")),
    "rows that name rows, actions and goals in the relation layout": (_LINKS, lambda: _links("relation", "int64")),
    "trees": (_LINKS, lambda: _tree("graph", "int64")),
    "trees in the relation layout": (_LINKS, lambda: _tree("relation", "int32")),
    "simple": (_SIMPLE, lambda: _simple(("simple",))),
    "simple beside relations": (_SIMPLE, lambda: _simple(("relations", "simple"))),
    "shared statics": (_STATICS, lambda: _shared("graph")),
    "shared statics in the relation layout": (_STATICS, lambda: _shared("relation")),
    "horizon full": (_HORIZONS, lambda: _horizon("full")),
    "horizon delta": (_HORIZONS, lambda: _horizon("delta")),
    "horizon action": (_HORIZONS, lambda: _horizon("action")),
    "transitions": (_HORIZONS, _transitions),
}


def cases():
    """The encoder, the batch in host memory and the Case of a kind, made at the first use."""
    made = {}

    def get(kind):
        if kind not in made:
            case = KINDS[kind][1]()
            made[kind] = case.encoder, case.encode(), case
        return made[kind]
    return get


# ------------------------------------------------------------------------------------------------ framework batches


def device_or_skip(name):
    """The torch device, for a test that runs only where mymyr can use it."""
    import pytest
    import torch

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


def jax_device_or_skip(name):
    """The JAX device, for a test that runs only where mymyr can use it."""
    import jax
    import pytest

    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    if name == "cuda" and not any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("no visible CUDA device for JAX (set CUDA_VISIBLE_DEVICES and JAX_PLATFORMS)")
    return jax.devices("cpu" if name == "cpu" else "gpu")[0]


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


def roomy(encoder, batch, spare, overflow=0):
    """The arrays of a host batch with `spare` more entries of everything, which hold garbage, and the size words of the
    batch with the bits `overflow`."""
    layout, arrays = layout_of(encoder), arrays_of(encoder, batch)
    graphs, entities, tuples, args = _counts(encoder, batch, arrays)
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
        held[name] = grown
    targets, history, *collections = (len(arrays.get(name, ())) for name in (
        "target_entity", "history_entity", *(c.entity for c in layout.collections)))
    values = [len(arrays["numeric_values"])] if layout.numeric else []
    return held, [entities, tuples, args, targets, history, overflow, *collections, *values]


def _static_sizes(arrays):
    """The instances, tuples and arguments of the shared static blocks."""
    if "static_offsets" not in arrays:
        return [0, 0, 0]
    return [len(arrays["static_task_ids"]), int(arrays["static_offsets"][-1]), len(arrays["static_args"])]


def tensors_of(encoder, batch, device, *, spare=None, live=True, overflow=0):
    """The batch as a DeviceFlatBatch on `device`: exact, or with the room `spare` (``roomy``) and, with `live`, the
    count of the graphs."""
    import torch

    def tensor(array):
        array = np.asarray(array)
        return torch.from_numpy(np.array(array.view(np.int64) if array.dtype == np.uint64 else array)).to(device)

    entities = int(batch.entity_offsets[batch.num_graphs])
    exact = arrays_of(encoder, batch)
    arrays, words = (exact, None) if spare is None else roomy(encoder, batch, spare, overflow)
    held = {name: tensor(array) for name, array in arrays.items()}
    held["static_sizes"] = torch.tensor(_static_sizes(exact), dtype=torch.int64, device=device)
    held["_entity_capacity"] = entities + (spare or 0)
    if spare is None:
        if layout_of(encoder).custom:
            held["_size_words"] = batch.as_dict("numpy")["sizes"].tolist()
        return DeviceFlatBatch(encoder, held, True)
    held["sizes"] = torch.tensor(words, dtype=torch.int64, device=device)
    out = DeviceFlatBatch(encoder, held, False)
    if live:
        out._device_graphs = torch.tensor([batch.num_graphs], dtype=torch.int64, device=device)
    return out


def jax_of(encoder, batch, device, *, spare=None, live=True, overflow=0):
    """``tensors_of`` as a JaxFlatBatch on a JAX device. An index type of 64 bits needs JAX to have them."""
    import jax
    import jax.numpy as jnp

    from mymyr.encoding.jax import JaxFlatBatch

    layout = layout_of(encoder)
    entities = int(batch.entity_offsets[batch.num_graphs])
    arrays, words = (arrays_of(encoder, batch), None) if spare is None else roomy(encoder, batch, spare, overflow)

    def halves(words):
        return np.array(words, np.uint64).view(np.uint32).reshape(-1, 2)

    if spare is None and layout.custom:
        arrays["sizes"] = halves(batch.as_dict("numpy")["sizes"])
    held = {name: jax.device_put(array, device) for name, array in arrays.items()}
    static = (tuple(held), layout.relations, int(layout.options["layout"] == "relation"), int(layout.index == "int64"),
              layout.fingerprint, not layout.entity_arrays, layout, encoder.table_fingerprint,
              *((layout.collections,) if layout.custom else ()))
    graphs = sizes = None
    if spare is not None:
        sizes = jax.device_put(halves(words), device)
        graphs = jax.device_put(jnp.int32(batch.num_graphs), device) if live else None
    return JaxFlatBatch(held, sizes, static, graphs, entity_capacity=entities + (spare or 0))


def extents_of(batch):
    """The graphs, entities and tuples of the results for a batch of a framework."""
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
    """The results of the host in arrays of the extents of a batch of a framework."""
    def grown(array, extent, fill=0):
        array = np.asarray(array)
        out = np.full((*array.shape[:-1], extent), fill, array.dtype)
        out[..., : array.shape[-1]] = array
        return out

    out = [grown(host.graph, extents[0]), grown(host.entity, extents[1]),
           grown(host.tuple, extents[2]) if tuples else None]
    if isinstance(host, wl.Stable):
        out.append(grown(host.round, extents[0], -1))
    return [*out, np.int64(host.status)]


def assert_colors(got, expected, device):
    """The arrays of a call are those arrays, in the form of their framework: colours of 64 bits as int64 in torch and
    as two uint32 in JAX."""
    if isinstance(expected, str) or isinstance(got, str):
        assert got == expected
        return
    for name, mine, want in zip(type(got)._fields, got, expected, strict=True):
        assert (mine is None) == (want is None), name
        if want is None:
            continue
        want = np.asarray(want)
        if type(mine).__module__.startswith("torch"):
            assert mine.device == device, name
            mine, want = mine.cpu().numpy(), want.view(np.int64) if want.dtype == np.uint64 else want
        else:
            assert mine.devices() == {device}, name
            mine = np.asarray(mine)
            if name == "status":
                want = want.astype(np.uint32)
            elif want.dtype == np.uint64:
                want = np.stack([want & 0xFFFFFFFF, want >> 32], -1).astype(np.uint32)
        assert mine.shape == want.shape and mine.dtype == want.dtype, name
        np.testing.assert_array_equal(mine, want, err_msg=name)


def assert_host_colors(encoder, batch, arrays, call, device=None):
    """``call(arrays)`` for the arrays of a framework gives what ``call(batch)`` does, in their extents."""
    host = outcome(lambda: call(batch))
    if not isinstance(host, str):
        host = wanted(host, extents_of(arrays), host.tuple is not None)
    assert_colors(outcome(lambda: call(arrays)), host, arrays.device if device is None else device)
    return host
