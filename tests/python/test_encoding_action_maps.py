"""The maps between the action targets of a batch, the actions an environment takes, the rows of the expansion and the
arguments of the tuples, against loops over the explicit host arrays: NumPy, torch and JAX batches, exact and with
capacities, over one table and over a suite. ``encode(actions=True)`` against the encoding of the exact expansion."""

import functools
import os
import warnings

import numpy as np
import pytest

import mymyr
from mymyr import datasets, encoding, rl
from conftest import ROOT, assert_same, cuda_graph, no_host_waits, split_task, text_task, walk
from python_children import run_code
from test_encoding_layers import same
from encoding_options import UNDIVIDED

TASKS = ["gripper", "childsnack", "hiking", "split", "blocks", "logistics"]
SOURCES = [("action",), ("goal", "action")]
SMALL = ROOT / "tests/data/benchmarks/small"


def task_of(name):
    if name == "split":  # a disjunctive precondition: two schemas of one relation, whose common bindings are merged
        return split_task()
    text = {"gripper": "gripper__prob05", "blocks": "blocks__probBLOCKS-8-0",
            "logistics": "logistics00__probLOGISTICS-6-1"}
    if name in text:
        return text_task(text[name])
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    return mymyr.Task.from_pddl(SMALL / name / "domain.pddl", SMALL / name / "test_problem.pddl")


def rows_of(task, steps=5, walks=1):
    return np.ascontiguousarray(np.asarray(task.encode(walk(task, steps=steps, walks=walks, seed=3))))


class Loops:
    """The maps of a host batch by loops over its arrays, padded to ``graphs``, ``targets`` and ``args`` slots."""

    def __init__(self, batch, *, graphs=None, targets=None, args=None):
        arrays = batch.as_dict("numpy")
        self.live = batch.num_graphs
        self.graphs = self.live if graphs is None else graphs
        self.indices, self.owner, self.rows_of_slot = [], [], []
        self.places = [{} for _ in range(self.graphs)]  # per graph: its targets' actions by their place
        self.entities = {}  # (graph, action): entity
        offsets = arrays["target_offsets"]
        for graph in range(self.live):
            for place, slot in enumerate(range(offsets[graph], offsets[graph + 1])):
                entity = arrays["target_entity"][slot]
                action = int(arrays["entity_ref"][entity]) if arrays["entity_role"][entity] == 4 else -1
                self.indices.append(action)
                self.owner.append(graph)
                self.places[graph][place] = action
                if action >= 0:
                    self.entities[graph, action] = int(entity)
        pad = (len(self.indices) if targets is None else targets) - len(self.indices)
        self.indices += [-1] * pad
        self.owner += [max(self.live - 1, 0)] * pad
        self._tuples(batch, arrays, args)

    def _tuples(self, batch, arrays, args):
        relations, arities = batch.num_relations, batch.schema.relation_arities
        relation_major = batch.schema.options["layout"] == "relation"
        order = ([(g, r) for r in range(relations) for g in range(self.live)] if relation_major
                 else [(g, r) for g in range(self.live) for r in range(relations)])
        self.columns, number = [], 0
        for graph, relation in order:
            for _ in range(arrays["relation_counts"][graph, relation]):
                self.columns += [(number, position, relation, True) for position in range(arities[relation])]
                number += 1
        assert len(self.columns) == int(arrays["relation_arg_offsets"][-1])
        self.columns += [(0, 0, 0, False)] * ((len(self.columns) if args is None else args) - len(self.columns))

    def action_of_target(self, slots):
        return self._each(slots, lambda g, s: self.places[g].get(s, -1))

    def target_of_action(self, actions):
        found = [{a: place for place, a in places.items() if a >= 0} for places in self.places]
        return self._each(actions, lambda g, a: found[g].get(a, -1))

    def entities_of(self, actions):
        return self._each(actions, lambda g, a: self.entities.get((g, a), -1))

    @staticmethod
    def _each(values, of):
        values = np.asarray(values)
        out = [of(g, int(v)) for g, row in enumerate(values) for v in np.atleast_1d(row)]
        return np.array(out, np.int64).reshape(values.shape)


def numpy_of(value, kind=np.ndarray):
    assert isinstance(value, kind), type(value)
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def questions(loops):
    """Per graph every place and action up to past its last, -1 and a value past every index, as [G, K]."""
    most = max((max([len(p), *(a + 1 for a in p.values())]) for p in loops.places), default=0)
    return np.tile(np.concatenate([[-1, 1 << 30, -7], np.arange(most + 2)]), (loops.graphs, 1))


def check(batch, loops, put=lambda x: x, kind=np.ndarray, wide=np.int64, call=lambda f, *a: f(*a)):
    """Every map of ``batch`` equals the loops. ``put`` makes an argument an array of the batch's framework, ``call``
    applies a map (jitted, compiled)."""
    def same(value, wanted):
        value = numpy_of(value, kind)
        assert value.dtype == wide
        np.testing.assert_array_equal(value, wanted)

    same(call(encoding.action_indices, batch), loops.indices)
    same(call(encoding.target_graph, batch), loops.owner)
    asked = questions(loops)
    for function, wanted in ((encoding.action_of_target, loops.action_of_target),
                             (encoding.target_of_action, loops.target_of_action),
                             (encoding.action_entities_of, loops.entities_of)):
        same(call(function, batch, put(asked)), wanted(asked))
        for k in range(0, asked.shape[1], 3):
            column = np.roll(asked, k, axis=1)[np.arange(len(asked)), np.arange(len(asked)) % max(asked.shape[1], 1)]
            same(call(function, batch, put(column)), wanted(column))
    columns = call(encoding.tuple_columns, batch)
    assert isinstance(columns, encoding.TupleColumns)
    wanted = np.array(loops.columns, np.int64).reshape(-1, 4)
    for k, column in enumerate(columns[:3]):
        same(column, wanted[:, k])
    assert numpy_of(columns.live, kind).dtype == bool
    np.testing.assert_array_equal(numpy_of(columns.live, kind), wanted[:, 3].astype(bool))


def capacities(batch, extra=7):
    arrays = batch.as_dict("numpy")
    return dict(graphs=batch.num_graphs, entities=int(arrays["entity_offsets"][-1]) + extra,
                args=int(arrays["relation_arg_offsets"][-1]) + 2 * extra,
                targets=int(arrays["target_offsets"][-1]) + extra)


# ------------------------------------------------------------------------------------------------ host batches


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("sources", SOURCES)
def test_host_maps_equal_the_loops(name, layout, sources):
    task = task_of(name)
    rows = rows_of(task)
    for index in ("int32", "int64"):
        encoder = encoding.FlatRelationEncoder(task, layout=layout, targets=sources, index_dtype=index,
                                               **UNDIVIDED)
        for chosen in (rows, rows[:1], rows[:0]):
            batch = encoder.encode(chosen, actions=True)
            loops = Loops(batch)
            check(batch, loops)
            wanted = [e for g in range(loops.live) for e in sorted(e for (h, _), e in loops.entities.items() if h == g)]
            np.testing.assert_array_equal(encoding.action_entities(batch), wanted)
            caps = capacities(batch)
            check(encoder.encode(chosen, actions=True, capacities=caps),
                  Loops(batch, targets=caps["targets"], args=caps["args"]))


@pytest.mark.parametrize("name", TASKS)
def test_every_legal_action_has_a_target_and_back(name):
    """target_of_action and action_of_target invert each other on the actions an environment of the state takes; an
    action that several schemas list has the target at its first row."""
    task = task_of(name)
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    batch, expansion = encoder.encode(rows, actions=True), rl.expand(task, rows)
    seen = 0
    for g in range(len(rows)):
        first = {}
        for action in range(int(expansion.offsets[g + 1] - expansion.offsets[g])):
            label = str(expansion.action(int(expansion.offsets[g]) + action))
            asked = np.full(len(rows), -1)
            asked[g] = action
            slot = encoding.target_of_action(batch, asked)
            assert (np.delete(slot, g) == -1).all()
            assert (slot[g] >= 0) == (label not in first), "one target for each distinct action"
            if first.setdefault(label, action) == action:
                assert encoding.action_of_target(batch, slot)[g] == action
                seen += 1
    assert seen == batch.target_offsets[-1]


def test_the_place_of_a_target_is_not_its_action():
    """The targets follow the relations' order, the successors the schemas': where the two differ (gripper), a target's
    place in its graph is another action than the one it stands for."""
    differ = {}
    for name in ("gripper", "blocks"):
        task = task_of(name)
        rows = rows_of(task, steps=20, walks=2)
        batch = encoding.FlatRelationEncoder(task, targets=("action",)).encode(rows, actions=True)
        action = encoding.action_indices(batch)
        place = np.arange(len(action)) - batch.target_offsets[encoding.target_graph(batch)]
        differ[name] = np.mean(place != action)
        np.testing.assert_array_equal(encoding.action_of_target(batch, np.zeros(len(rows), int)),
                                      action[batch.target_offsets[:-1]])
    assert differ["gripper"] > 0.5


@pytest.mark.parametrize("framework", ["torch", "jax", "dlpack"])
def test_host_maps_answer_in_the_framework_of_the_batch(framework):
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("goal", "action"), **UNDIVIDED)
    loops = Loops(encoder.encode(rows, actions=True))
    if framework == "dlpack":
        check(encoder.encode(rows, actions=True, framework=framework), loops)
        return
    module = pytest.importorskip(framework)
    batch = encoder.encode(rows, actions=True, framework=framework)
    if framework == "torch":
        check(batch, loops, put=module.from_numpy, kind=module.Tensor)
        check(batch, loops, kind=module.Tensor)  # NumPy arguments of a batch in host memory
        return
    jnp = pytest.importorskip("jax.numpy")
    wide = jnp.result_type(int)
    check(batch, loops, put=jnp.asarray, kind=module.Array, wide=wide)
    check(batch, loops, kind=module.Array, wide=wide)


# the maps that take values per graph or per entity: (batch, expansion, actions of the graphs) -> the result
OF_VALUES = {
    "action_of_target": lambda b, x, a: encoding.action_of_target(b, a),
    "target_of_action": lambda b, x, a: encoding.target_of_action(b, a),
    "action_entities_of": lambda b, x, a: encoding.action_entities_of(b, a),
    "action_entities_of graphs": lambda b, x, a: encoding.action_entities_of(b, a, a % 3),
    "action_indices": lambda b, x, a: encoding.action_indices(b, encoding.action_entities_of(b, a)),
    "action_rows": lambda b, x, a: encoding.action_rows(b, x, encoding.action_entities_of(b, a)),
}


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("name", OF_VALUES)
def test_torch_func_transforms_the_maps(dev, name):
    """They are operations on their arguments: under vmap and functionalize as without."""
    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu()[1]
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    if dev == "cpu":
        batch = encoder.encode(rows, actions=True, framework="torch")
        expansion = rl.expand(task, rows, framework="torch")
    else:
        batch = encoder.encode(to_device(torch, rows, device), actions=True)
        expansion = batch.action_rows
    actions = torch.arange(-1, 5, device=device)[:, None].expand(-1, len(rows))
    function = functools.partial(OF_VALUES[name], batch, expansion)
    wanted = torch.stack([function(a) for a in actions])
    assert (wanted >= 0).any() and (wanted < 0).any()
    assert torch.equal(torch.func.vmap(function)(actions), wanted)
    assert torch.equal(torch.func.vmap(torch.func.vmap(function))(actions[None]), wanted[None])
    assert torch.equal(torch.func.functionalize(function)(actions[2]), wanted[2])


JAX_BATCH_OF_THE_HOST = """
import jax, numpy as np
from conftest import text_task
from mymyr import encoding, rl
from mymyr.encoding import wl
from wl_support import assert_colors, wanted

first, second = jax.devices()
task = text_task("gripper__prob05")
rows = np.asarray(task.encode([task.initial_state] * 3))
encoder = encoding.FlatRelationEncoder(task, targets=("action",))
host = encoder.encode(rows, actions=True)
expansion, zeros, entities = rl.expand(task, rows), np.zeros(3, np.int64), encoding.action_entities(host)
calls = [lambda b: encoding.action_indices(b), lambda b: encoding.action_indices(b, entities),
         lambda b: encoding.action_rows(b, expansion), lambda b: encoding.action_rows(b, expansion, entities),
         lambda b: encoding.action_of_target(b, zeros), lambda b: encoding.target_of_action(b, zeros),
         lambda b: encoding.action_entities_of(b, zeros, zeros), lambda b: encoding.target_graph(b),
         lambda b: encoding.tuple_columns(b).tuple, encoding.entity_counts, encoding.tuple_counts,
         encoding.entity_graph, encoding.entity_roles, encoding.object_mask, encoding.tuple_graph,
         encoding.tuple_relation, encoding.target_tuples]
of_none = [lambda b: encoding.action_of_target(b, zeros[:0]), lambda b: encoding.action_indices(b, np.full(4, -1))]
no_actions = encoder.encode(rows, framework="jax")
with jax.default_device(second):
    for batch, same, functions in ((encoder.encode(rows, actions=True, framework="jax"), host, calls),
                                   (encoder.encode(rows[:0], framework="jax"), encoder.encode(rows[:0]), of_none),
                                   (no_actions, encoder.encode(rows), calls[4:7])):
        assert batch.entity_offsets.devices() == {first}
        for k, function in enumerate(functions):
            with jax.transfer_guard_device_to_device("disallow_explicit"):
                out = function(batch)
            assert out.devices() == {first}, k
            np.testing.assert_array_equal(out, function(same))
    rows_of_suite = encoding.SuiteEncoder(rl.TaskTable([task]), targets=("action",)).encode(
        rows, np.zeros(3, np.int32), actions=True, framework="jax")
    with jax.transfer_guard_device_to_device("disallow_explicit"):
        out = encoding.action_of_target(rows_of_suite, zeros)
    assert out.devices() == {first}
    np.testing.assert_array_equal(out, encoding.action_of_target(host, zeros))
    out = encoding.action_of_target(batch, jax.numpy.zeros(3, int))  # JAX moves an array of its default device
    assert out.devices() == {first}
    np.testing.assert_array_equal(out, encoding.action_of_target(same, zeros))
    exact = encoder.encode(rows, actions=True, framework="jax")
    from mymyr.encoding import jax as ej
    given, ids = jax.device_put(rows.view(np.uint32), first), jax.device_put(zeros.astype(np.int32), first)
    caps = dict(graphs=3, entities=len(host.entity_role), args=len(host.relation_args), targets=len(host.target_entity))
    live = ej.encode(encoder, given, ids, actions=True, capacities=caps, live=3)
    for batch in (exact, live, ej.encode(encoder, given, ids, actions=True)):
        with jax.transfer_guard_device_to_device("disallow_explicit"):
            colors = wl.refine(batch, 2), wl.stable(batch, 2)
            assert wl.hierarchy(batch, of="target").steps == wl.hierarchy(host, of="target").steps
        for got, want in zip(colors, (wl.refine(host, 2), wl.stable(host, 2)), strict=True):
            assert_colors(got, wanted(want, [array.shape[-2] for array in got[:3]]), first)
print("ok")
"""


def test_the_maps_of_a_jax_batch_run_where_it_is():
    """Not on JAX's default device, through which host ids would go to the batch and back."""
    pytest.importorskip("jax")
    run = run_code(JAX_BATCH_OF_THE_HOST, capture_output=True, check=False, timeout=600, env={
        **os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT / "tests/python"),
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2"})
    assert run.returncode == 0 and run.stdout.strip() == "ok", run.stderr[-4000:]


@pytest.mark.parametrize("name", ["gripper", "split"])
@pytest.mark.parametrize("live", [None, 0, 2, 6])
@pytest.mark.parametrize("wide", [False, True])
def test_jax_maps_under_jit(name, live, wide):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from mymyr.encoding.jax import JaxFlatBatch

    task = task_of(name)
    rows = rows_of(task)
    old = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", wide)
    jitted = functools.cache(jax.jit)
    try:
        for layout in ("graph", "relation"):
            encoder = encoding.FlatRelationEncoder(task, layout=layout, targets=("goal", "action"), **UNDIVIDED)
            host = encoder.encode(rows[:live], actions=True)
            caps = capacities(host)
            loops = Loops(host, graphs=len(rows), targets=caps["targets"], args=caps["args"])
            batch = jax_batch(JaxFlatBatch, encoder, host, len(rows), caps, live)
            check(batch, loops, put=jnp.asarray, kind=jax.Array, wide=jnp.result_type(int),
                  call=lambda function, *arguments: jitted(function)(*arguments))
            expansion = rl.expand(task, rows[:live])
            if live is None:
                got = jax.jit(lambda b: encoding.action_rows(b, expansion))(batch)
                np.testing.assert_array_equal(got[: len(encoding.action_rows(host, expansion))],
                                              encoding.action_rows(host, expansion))
    finally:
        jax.clear_caches()
        jax.config.update("jax_enable_x64", old)


def jax_batch(cls, encoder, host, graphs, caps, live):
    """``host`` as a JAX batch of ``graphs`` rows with capacities, whose first ``live`` rows are its graphs."""
    import jax.numpy as jnp

    extents = {"target_entity": "targets", "target_group": "targets", "entity_role": "entities",
               "entity_ref": "entities", "relation_args": "args"}
    cells = graphs * host.num_relations + 1
    arrays = {}
    for key, value in host.as_dict("numpy").items():
        if not isinstance(value, np.ndarray):
            continue
        size = (caps[extents[key]] if key in extents else cells if key in ("relation_offsets", "relation_arg_offsets")
                else graphs + 1 if key.endswith("_offsets") else graphs)
        out = np.zeros((size, *value.shape[1:]), value.dtype)
        out[: len(value)] = value
        if key in extents:
            out[len(value):] = 4  # what a ring leaves in unused slots
        arrays[key] = jnp.asarray(out)
    static = (tuple(arrays), host.num_relations, 0, 0, 0, False, encoder, 0)
    return cls(arrays, None, static, None if live is None else jnp.int32(live), entity_capacity=caps["entities"])


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_maps_take_transposed_arguments(dev):
    """The actions of a rollout ([T, N]) enter transposed: no memory layout of an argument is copied with a warning."""
    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu()[1]
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("goal", "action"), **UNDIVIDED)
    expansion = rl.expand(task, rows, drop_noops=True)
    host = encoder.encode(rows, actions=expansion)
    batch = encoder.encode(rows if dev == "cpu" else to_device(torch, rows, device), actions=True, drop_noops=True,
                           framework="torch")
    asked = questions(Loops(host))
    entities = encoding.action_entities_of(host, asked)
    calls = [(encoding.action_of_target, asked), (encoding.target_of_action, asked),
             (encoding.action_entities_of, asked), (encoding.action_indices, entities),
             (lambda b, e: encoding.action_rows(b, expansion if b is host else None, e), entities)]
    warned = torch.is_warn_always_enabled()
    torch.set_warn_always(True)  # torch gives most warnings once in a process
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for function, values in calls:
                wanted = function(host, values)
                np.testing.assert_array_equal(function(host, np.asfortranarray(values)), wanted)
                transposed = torch.from_numpy(values.T.copy()).to(device).T
                assert not transposed.is_contiguous()
                np.testing.assert_array_equal(function(batch, transposed).cpu().numpy(), wanted)
    finally:
        torch.set_warn_always(warned)


def test_maps_of_batches_without_expansion_rows():
    """A schema with action targets encoded without actions has no action: every map answers -1."""
    task = task_of("gripper")
    rows = rows_of(task)
    for sources in SOURCES:
        batch = encoding.FlatRelationEncoder(task, targets=sources, **UNDIVIDED).encode(rows)
        assert (encoding.action_indices(batch) == -1).all()
        assert len(encoding.action_entities(batch)) == 0
        zeros = np.zeros(len(rows), int)
        for function in (encoding.action_of_target, encoding.target_of_action, encoding.action_entities_of):
            np.testing.assert_array_equal(function(batch, zeros), np.full(len(rows), -1))
        check(batch, Loops(batch))


def test_maps_refuse_what_a_batch_does_not_have():
    task = task_of("gripper")
    rows = rows_of(task)
    zeros = np.zeros(len(rows), int)
    maps = {"indices": lambda b: encoding.action_indices(b), "of_target": lambda b: encoding.action_of_target(b, zeros),
            "of_action": lambda b: encoding.target_of_action(b, zeros),
            "rows": lambda b: encoding.action_rows(b, rl.expand(task, rows))}
    plain = encoding.FlatRelationEncoder(task, include_actions=False, targets=("goal",), **UNDIVIDED).encode(rows)
    horizon = encoding.FlatHorizonEncoder(task, horizon_mode="full").encode(encoding.horizon(task, rows, depth=1))
    for batch in (plain, horizon):
        for call in (*maps.values(), lambda b: encoding.action_entities_of(b, zeros),
                     lambda b: encoding.action_indices(b, [0])):
            with pytest.raises(ValueError, match="mymyr: encoding: the batch has no action entities"):
                call(batch)
        assert len(encoding.target_graph(batch)) == batch.target_offsets[-1]  # targets of any source have graphs
    untargeted = encoding.FlatRelationEncoder(task, targets=("goal",), **UNDIVIDED).encode(rows, actions=True)
    for call in maps.values():
        with pytest.raises(ValueError, match="no action targets: its schema's targets do not list 'action'"):
            call(untargeted)
    none = encoding.FlatRelationEncoder(task).encode(rows, actions=True)
    with pytest.raises(ValueError, match="the batch has no targets"):
        encoding.target_graph(none)
    entities, expansion = encoding.action_entities(none), rl.expand(task, rows)  # which it still has
    np.testing.assert_array_equal(np.sort(encoding.action_rows(none, expansion, entities)), np.arange(expansion.total))
    with pytest.raises(ValueError, match="no relation arrays"):
        encoding.tuple_columns(encoding.SimpleEncoder(task).encode(rows))


def test_maps_check_their_arguments():
    task = task_of("gripper")
    rows = rows_of(task)
    batch = encoding.FlatRelationEncoder(task, targets=("goal", "action"), **UNDIVIDED).encode(rows, actions=True)
    n = len(rows)
    for function, name in ((encoding.action_of_target, "slots"), (encoding.target_of_action, "actions")):
        message = rf"{name} must be \[{n}\] or \[{n}, K\], one row per graph, not \[{n - 1}\]"
        with pytest.raises(ValueError, match=message):
            function(batch, np.zeros(n - 1, int))
        with pytest.raises(ValueError, match=f"{name} must be integers, not float64"):
            function(batch, np.zeros(n))
        assert function(batch, [0] * n).shape == (n,)
        assert function(batch, np.zeros((n, 0), int)).shape == (n, 0)
    with pytest.raises(ValueError, match="is not an action entity"):
        encoding.action_indices(batch, [0])
    with pytest.raises(ValueError, match="outside the batch"):
        encoding.action_indices(batch, [-2])
    np.testing.assert_array_equal(encoding.action_indices(batch, [[-1, -1]]), [[-1, -1]])
    given = encoding.FlatRelationEncoder(task, targets=("action",)).encode(rows, actions=rl.expand(task, rows))
    with pytest.raises(ValueError, match="the batch keeps no expansion rows"):
        encoding.action_rows(given)


def test_action_rows_name_the_row_of_every_target():
    task = task_of("split")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("goal", "action"), **UNDIVIDED)
    for drop in (False, True):
        expansion = rl.expand(task, rows, drop_noops=drop)
        batch = encoder.encode(rows, actions=True, drop_noops=drop)
        got, action = encoding.action_rows(batch, expansion), encoding.action_indices(batch)
        np.testing.assert_array_equal(got >= 0, action >= 0)
        named = np.flatnonzero(got >= 0)
        index = expansion.index if drop else np.arange(expansion.total) - expansion.offsets[expansion.parent]
        np.testing.assert_array_equal(index[got[named]], action[named])
        np.testing.assert_array_equal(expansion.parent[got[named]], encoding.target_graph(batch)[named])


# ------------------------------------------------------------------------------------------------ encode(actions=True)


def idle_task():
    """A task whose states have no-op successors, some of them nothing else."""
    from test_encoding_actions import ipc_task

    return ipc_task("floortile")


@pytest.mark.parametrize("name", [*TASKS, "floortile"])
@pytest.mark.parametrize("options", [{}, {"drop_noops": True}, {"witness_pruning": True}])
def test_encoding_with_actions_equals_the_encoding_of_the_expansion(name, options):
    task = idle_task() if name == "floortile" else task_of(name)
    rows = rows_of(task, steps=8)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    want = encoder.encode(rows, actions=rl.expand(task, rows, **options))
    got = encoder.encode(rows, actions=True, **options)
    assert_same(got, want)
    states = walk(task, steps=8, walks=1, seed=3)
    assert_same(encoder.encode(states, actions=True, **options), want)
    assert_same(encoder.encode(states[0], actions=True, **options),
                encoder.encode([states[0]], actions=rl.expand(task, [states[0]], **options)))
    assert_same(encoder.encode(rows, actions=True, capacities=capacities(want), **options), want)
    assert_same(encoder.encode(rows, actions=False), encoder.encode(rows))
    assert_same(encoder.encode(rows, None, actions=None), encoder.encode(rows))


def test_the_capacities_bound_the_expansion_on_the_host():
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    exact = encoder.encode(rows, actions=True)
    caps, total = capacities(exact), rl.expand(task, rows).total
    assert not encoder.encode(rows, actions=True, capacities=dict(caps, successors=total)).sizes["overflow"]
    for short in (dict(caps, successors=total - 1), dict(caps, entities=total - 1)):
        batch = encoder.encode(rows, actions=True, capacities=short)
        assert batch.sizes["capacity_overflow"] and not batch.entity_offsets.any()
        assert (encoding.action_indices(batch) == -1).all() and not encoding.tuple_columns(batch).live.any()
        slots = encoding.target_of_action(batch, np.zeros(len(rows), int))
        np.testing.assert_array_equal(slots, np.full(len(rows), -1))


@pytest.mark.parametrize("suite", [False, True])
@pytest.mark.parametrize("atoms", ["auto", "lazy"])
def test_encoding_with_actions_takes_the_states_that_encode_takes(atoms, suite):
    """States of an equal task, and of the lazy task whose frozen twin the table holds, encode as the table's own."""
    names = ["gripper__prob05", "blocks__probBLOCKS-8-0"][: 1 + suite]
    sources = [text_task(name, atoms=atoms) for name in names]
    owners = [task.frozen() if atoms == "lazy" else text_task(name) for task, name in zip(sources, names)]
    if suite:
        table = rl.TaskSuite([rl.TaskTable([task]) for task in owners])
        encoder = encoding.SuiteEncoder(table, targets=("action",))
    else:
        encoder = encoding.FlatRelationEncoder(owners[0], targets=("action",))
    states, own, ids = [], [], []
    for i, (source, owner) in enumerate(zip(sources, owners)):
        for state in [source.initial_state, *source.successor_states(source.initial_state)]:
            states.append(state)
            own.append(owner.state([str(atom) for atom in state.atoms()]))
            ids.append(i)
    assert all(state.task.uid != owners[i].uid for state, i in zip(states, ids))
    got, want = encoder.encode(states, ids, actions=True), encoder.encode(own, ids, actions=True)
    for a, b in zip(got.values(), want.values(), strict=True) if suite else [(got, want)]:
        same(a, b)


@pytest.mark.parametrize("suite", [False, True])
@pytest.mark.parametrize("foreign", ["logistics", "blocks", "numbers"])
def test_encoding_with_actions_names_the_state_of_another_task(foreign, suite):
    """An unknown object, predicate or kind of number: the refusal is that of the call without actions."""
    if foreign == "numbers":  # halves do not fit into the integers of the table's task
        if not hasattr(mymyr, "Domain"):
            pytest.skip("built without the PDDL front end")
        counters = ROOT / "tests/data/pddl/counters"
        task, other = (mymyr.Task.from_pddl(counters / "domain.pddl", counters / f"{name}.pddl")
                       for name in ("p01", "p03-half"))
    else:
        task, other = task_of("gripper"), task_of(foreign)
    states = [task.initial_state, other.initial_state]
    options = dict(targets=("action",))
    encoder = (encoding.SuiteEncoder(rl.TaskSuite([rl.TaskTable([task])]), **options) if suite
               else encoding.FlatRelationEncoder(task, **options))
    with pytest.raises(ValueError, match="state 1 |a state of another task") as plain:
        encoder.encode(states, [0, 0])
    with pytest.raises(ValueError) as refused:
        encoder.encode(states, [0, 0], actions=True)
    assert str(refused.value) == str(plain.value)


@pytest.mark.parametrize("ids", [0, np.int32(0), np.array(0), [[0]], [None], [0.5], [0, 0], [1]], ids=repr)
def test_encoding_with_actions_refuses_task_ids_as_encode_does(ids):
    task = task_of("gripper")
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    for states in ([task.initial_state], [task_of("gripper").initial_state]):  # the table's own task and an equal one
        with pytest.raises((TypeError, ValueError), match="^mymyr: ") as plain:
            encoder.encode(states, ids)
        with pytest.raises(plain.type) as refused:
            encoder.encode(states, ids, actions=True)
        assert str(refused.value) == str(plain.value)


def test_encoding_with_actions_checks_its_options():
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    with pytest.raises(ValueError, match="drop_noops needs actions=True"):
        encoder.encode(rows, drop_noops=True)
    with pytest.raises(ValueError, match="witness_pruning needs actions=True"):
        encoder.encode(rows, actions=rl.expand(task, rows), witness_pruning=True)
    with pytest.raises(ValueError, match="the schema has no action relations"):
        encoding.FlatRelationEncoder(task, include_actions=False).encode(rows, actions=True)
    batch = encoder.encode(rows, actions=True, capacities=capacities(encoder.encode(rows, actions=True)))
    with pytest.raises(ValueError, match="into takes the actions of an expansion"):
        encoder.encode(rows, actions=True, capacities=batch.sizes, into=batch)
    with pytest.raises(ValueError, match="unknown key"):
        encoder.encode(rows, capacities=dict(capacities(batch), successors=9))  # bounds actions=True only
    for wrong in (-1, 1 << 31, True, 3.0, "3"):
        with pytest.raises(ValueError, match="the successors capacity must be an int in"):
            encoder.encode(rows, actions=True, capacities=dict(capacities(batch), successors=wrong))


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_capacities_may_be_numpy_integers(dev):
    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu()[1]
    task = task_of("gripper")
    rows = rows_of(task)
    given = rows if dev == "cpu" else to_device(torch, rows, device)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    want, total = encoder.encode(rows, actions=True), rl.expand(task, rows).total
    caps = {name: np.int64(size) for name, size in capacities(want).items()}
    for successors, overflow in ((np.int64(total), False), (np.int32(total - 1), True), (None, False)):
        batch = encoder.encode(given, actions=True, capacities=dict(caps, successors=successors))
        assert batch.sizes["capacity_overflow"] is overflow
        if not overflow:
            assert_same(batch, want)
    rt = pytest.importorskip("mymyr.rl.torch")
    env = rt.BatchedEnv(rl.TaskTable([task]), 2, device=device, seed=1, observation=encoder, obs_actions=True,
                        obs_capacities=dict(entities=np.int64(4096), args=np.int64(16384), targets=np.int64(1024),
                                            successors=np.int64(1024)))
    assert not env.observation().encoding.sizes["overflow"]
    env.close()


@pytest.mark.parametrize("capacity", [False, True])
def test_a_collate_function_labels_its_batch_with_the_plans_actions(capacity):
    """Behaviour cloning: the target of a plan step's action is the class of a row's cross-entropy."""
    task = task_of("gripper")
    table = rl.TaskTable([task])
    rows = rows_of(task, steps=8)
    counts = np.diff(rl.expand(table, rows).offsets)
    action = np.random.default_rng(0).integers(0, counts)
    dataset = datasets.StateRows(rows, labels={"action": action})
    encoder = encoding.FlatRelationEncoder(table, targets=("goal", "action"), **UNDIVIDED)
    caps = capacities(encoder.encode(rows, np.zeros(len(rows), np.int32), actions=True))
    loaded = datasets.EncodingCollate(encoder, actions=True, capacities=caps if capacity else None)(dataset)
    slot = encoding.target_of_action(loaded.graphs, loaded.labels["action"])
    assert (slot >= 0).all()
    np.testing.assert_array_equal(encoding.action_of_target(loaded.graphs, slot), action)
    chosen = encoding.action_rows(loaded.graphs, loaded.actions)[loaded.graphs.target_offsets[:-1] + slot]
    np.testing.assert_array_equal(chosen, loaded.actions.offsets[:-1] + action)
    with pytest.raises(ValueError, match="witness_pruning needs actions=True"):
        datasets.EncodingCollate(encoder, witness_pruning=True)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("options", [{}, {"drop_noops": True}, {"witness_pruning": True}])
def test_a_collate_function_lists_the_actions_of_its_options(dev, options):
    pytest.importorskip("torch")
    task = task_of("hiking")  # where both options leave out actions
    rows = rows_of(task)
    ids = np.zeros(len(rows), np.int32)
    expansion = rl.expand(task, rows, **options)
    assert bool(options) == (expansion.total < rl.expand(task, rows).total)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    want = encoder.encode(rows, ids, actions=expansion)
    dataset = datasets.StateRows(rows, ids)
    if dev == "cuda":
        torch, device = gpu()
        dataset = datasets.StateRows(to_device(torch, rows, device), to_device(torch, ids, device))
    caps = capacities(want)
    for given in (None, caps, dict(caps, successors=int(expansion.generated))):
        loaded = datasets.EncodingCollate(encoder, actions=True, capacities=given, **options)(dataset)
        assert_same(loaded.graphs, want)
        for column in ("parent", "schema", "binding"):
            got = getattr(loaded.actions, column)
            np.testing.assert_array_equal(got[:expansion.total].tolist(), getattr(expansion, column))
    for short in (dict(caps, successors=int(expansion.generated) - 1), dict(caps, entities=expansion.total - 1)):
        loaded = datasets.EncodingCollate(encoder, actions=True, capacities=short, **options)(dataset)
        assert loaded.graphs.sizes["capacity_overflow"] and not loaded.graphs.entity_offsets.any()
    suite = encoding.SuiteEncoder(rl.TaskTable([task]), targets=("action",))
    for given in (None, {0: caps}):
        loaded = datasets.EncodingCollate(suite, actions=True, capacities=given, **options)(dataset)
        assert_same(loaded.graphs[0], want)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_collate_function_encodes_with_the_encode_of_a_subclass(dev):
    pytest.importorskip("torch")
    calls = []

    class Recorded(encoding.FlatRelationEncoder):
        def encode(self, states, task_ids=None, **inputs):
            calls.append({name for name, value in inputs.items() if value is not None})
            return super().encode(states, task_ids, **inputs)

    task = task_of("gripper")
    rows = rows_of(task)
    options = dict(targets=("action",))
    encoder, plain = Recorded(task, **options), encoding.FlatRelationEncoder(task, **options)
    dataset = datasets.StateRows(rows)
    if dev == "cuda":
        torch, device = gpu()
        dataset = datasets.StateRows(to_device(torch, rows, device))
    given = {"threads"}
    for actions in (False, True):
        for drop in {False, actions}:
            want = plain.encode(rows, actions=actions, drop_noops=drop)
            for caps in (None, capacities(want)):
                calls.clear()
                loaded = datasets.EncodingCollate(encoder, actions=actions, drop_noops=drop, capacities=caps)(dataset)
                assert_same(loaded.graphs, want)
                assert len(calls) == 1
                assert calls[0] == given | ({"actions"} if actions else set()) | ({"capacities"} if caps else set()) | (
                    {"drop_noops"} if drop and dev == "cuda" else set())  # host rows are expanded before the call


def test_a_collate_function_takes_an_encoder_without_capacities():
    task = task_of("gripper")
    rows = rows_of(task)

    class Own:
        def encode(self, rows, task_ids, *, goals, framework, threads, pool):
            return len(rows)

    assert datasets.EncodingCollate(Own())(datasets.StateRows(rows)).graphs == len(rows)


# ------------------------------------------------------------------------------------------------ suites


def suite_case():
    """A suite of four domains (one with split schemas, one whose states witness pruning takes actions from) and
    interleaved rows of three of them."""
    tasks = [task_of("gripper"), task_of("split"), task_of("hiking"), task_of("blocks")]
    suite = rl.TaskSuite([rl.TaskTable([task]) for task in tasks])
    parts = [rows_of(task, steps=3) for task in tasks[:3]]
    rows = np.zeros((sum(map(len, parts)), suite.words), np.uint64)
    ids, at = [], 0
    for k, part in enumerate(parts):
        rows[at:at + len(part), :part.shape[1]] = part
        ids += [k] * len(part)
        at += len(part)
    order = np.random.default_rng(1).permutation(len(ids))
    return suite, np.ascontiguousarray(rows[order]), np.array(ids, np.int32)[order]


def suite_loops(host, targets=None, args=None):
    return {d: Loops(host[d], targets=targets and targets[d], args=args and args[d]) for d in host}


def check_suite(result, host, put=lambda x: x, kind=np.ndarray, call=lambda f, *a: f(*a)):
    """The maps over the rows of the call equal the loops of each row's own domain batch."""
    n = host.num_rows
    loops = suite_loops(host)
    actions = np.tile(np.arange(-1, 40), (n, 1))
    for function, name in ((encoding.action_of_target, "action_of_target"),
                           (encoding.target_of_action, "target_of_action")):
        want = np.full(actions.shape, -1)
        for d in host:
            want[host.rows[d]] = getattr(loops[d], name)(actions[: host[d].num_graphs])
        got = numpy_of(call(function, result, put(actions)), kind)
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(numpy_of(call(function, result, put(actions[:, 3])), kind), want[:, 3])
    for function in (encoding.action_indices, encoding.target_graph, encoding.tuple_columns):
        per_domain = call(function, result)
        for d in host:
            live = {"action_indices": loops[d].indices, "target_graph": loops[d].owner}.get(function.__name__)
            if live is not None:
                np.testing.assert_array_equal(numpy_of(per_domain[d], kind)[: len(live)], live)
            else:
                assert int(numpy_of(per_domain[d].live, kind).sum()) == len(loops[d].columns)


@pytest.mark.parametrize("framework", ["numpy", "torch", "jax"])
def test_host_suite_maps_take_and_give_the_rows_of_the_call(framework):
    kind = np.ndarray
    if framework != "numpy":
        module = pytest.importorskip(framework)
        kind = module.Tensor if framework == "torch" else module.Array
    suite, rows, ids = suite_case()
    encoder = encoding.SuiteEncoder(suite, targets=("goal", "action"), **UNDIVIDED)
    host = encoder.encode(rows, ids, actions=True)
    assert 3 not in host
    check_suite(encoder.encode(rows, ids, actions=True, framework=framework), host, kind=kind)
    got = encoding.action_rows(host)
    for d in host:
        np.testing.assert_array_equal(got[d], encoding.action_rows(host[d], host.expansions[d]))
        np.testing.assert_array_equal(encoding.action_entities(host)[d], encoding.action_entities(host[d]))
    with pytest.raises(ValueError, match="take the batch of a domain"):
        encoding.action_entities_of(host, np.zeros(len(ids), int))
    with pytest.raises(ValueError, match="take the batch of a domain"):
        encoding.action_indices(host, [0])
    with pytest.raises(ValueError, match="one row per row of the suite's batch"):
        encoding.action_of_target(host, np.zeros(len(ids) + 1, int))
    with pytest.raises(ValueError, match="witness_pruning needs actions=True"):
        encoder.encode(rows, ids, witness_pruning=True)
    caps = {d: capacities(host[d]) for d in host}
    with pytest.raises(ValueError, match="capacities has no entry for domain 1"):
        encoder.encode(rows, ids, actions=True, capacities={**caps, 1: None})


@pytest.mark.parametrize("options", [{"drop_noops": True}, {"witness_pruning": True}])
def test_host_suites_list_the_actions_of_their_options(options):
    suite, rows, ids = suite_case()
    encoder = encoding.SuiteEncoder(suite, targets=("goal", "action"), **UNDIVIDED)
    every, some = encoder.encode(rows, ids, actions=True), encoder.encode(rows, ids, actions=True, **options)
    for d in every:
        part = np.ascontiguousarray(rows[every.rows[d]][:, :suite.tables[d].words])
        local = np.zeros(len(part), np.int32)
        want = rl.expand(suite.tables[d], part, local, **options)
        np.testing.assert_array_equal(some.expansions[d].schema, want.schema)
        np.testing.assert_array_equal(some.expansions[d].binding, want.binding)
        assert_same(some[d], encoder.encoders[d].encode(part, local, actions=want))
    assert some.expansions[2].total < every.expansions[2].total  # hiking


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_action_rows_of_a_suite_with_expansions_of_some_domains(dev):
    """A domain that was encoded without an expansion has no actions; one that had an expansion needs it."""
    pytest.importorskip("torch")
    suite, rows, ids = suite_case()
    encoder = encoding.SuiteEncoder(suite, targets=("goal", "action"), **UNDIVIDED)
    if dev == "cuda":
        torch, device = gpu()
        rows, ids = to_device(torch, rows, device), to_device(torch, ids, device)
    every = encoder.encode(rows, ids, actions=True)
    some = encoder.encode(rows, ids, actions={1: every.expansions[1]})
    for given in (None, {1: every.expansions[1]}, every.expansions):
        got = encoding.action_rows(some, given)
        assert got.keys() == every.batches.keys()
        for d in got:
            np.testing.assert_array_equal(got[d].tolist(), encoding.action_rows(every)[d].tolist() if d == 1
                                          else np.full(len(some[d].target_entity), -1))
    np.testing.assert_array_equal(encoding.action_indices(some)[0].tolist(), np.full(len(some[0].target_entity), -1))
    with pytest.raises(ValueError, match="no expansion for domain 0, whose batch was encoded with one"):
        encoding.action_rows(every, {1: every.expansions[1]})
    with pytest.raises(ValueError, match="the suite's batch keeps no expansions"):
        encoding.action_rows(encoder.encode(rows, ids))


# ------------------------------------------------------------------------------------------------ environments


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("suite", [False, True])
@pytest.mark.parametrize("capacity", [False, True])
def test_an_environment_takes_the_action_of_the_chosen_target(dev, suite, capacity):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from test_encoding_actions import noop_table

    device = torch.device("cpu") if dev == "cpu" else gpu()[1]
    table = noop_table("rovers")
    source = rl.TaskSuite([table, noop_table("childsnack")]) if suite else table
    options = dict(targets=("goal", "action"), **UNDIVIDED)
    encoder = encoding.SuiteEncoder(source, **options) if suite else encoding.FlatRelationEncoder(table, **options)
    caps = dict(entities=1 << 13, args=1 << 15, targets=1 << 13) if capacity else None
    n = 16
    env = rt.BatchedEnv(source, n, device=device, seed=3, observation=encoder, obs_actions=True, obs_capacities=caps)
    observation = env.observation()
    generator = np.random.default_rng(0)
    for _ in range(3):
        encoded, actions = observation.encoding, observation.actions
        # a random action target of each row, whose place is counted after the row's goal targets
        every = encoding.action_of_target(encoded, torch.arange(300, device=device).expand(n, -1)).cpu().numpy()
        slot = np.array([generator.choice(np.flatnonzero(row >= 0)) for row in every])
        action = encoding.action_of_target(encoded, torch.from_numpy(slot).to(device))
        np.testing.assert_array_equal(action.cpu().numpy(), every[np.arange(n), slot])
        slot = encoding.target_of_action(encoded, action)
        np.testing.assert_array_equal(encoding.action_of_target(encoded, slot).cpu().numpy(), action.cpu().numpy())
        hashes = torch.zeros(n, dtype=torch.int64, device=device)
        parts = zip(encoded.batches, encoding.action_rows(encoded, actions), actions) if suite else [
            (encoded, encoding.action_rows(encoded, actions), actions)]
        for d, (batch, rows, labels) in enumerate(parts):
            mine = torch.nonzero(encoded.domain == d)[:, 0] if suite else torch.arange(n, device=device)
            graph = encoded.index[mine].long() if suite else mine
            hashes[mine] = labels.succ_hash[rows[batch.target_offsets[graph] + slot[mine]]]
        step = env.step(action)
        assert not step.invalid.any()
        assert torch.equal(mymyr.hash_rows(step.final_states), hashes)
        observation = env.observation()
    if suite:
        with pytest.raises(ValueError, match="1 expansions are given for the 2 domains"):
            encoding.action_rows(observation.encoding, observation.actions[:1])
    env.close()


# ------------------------------------------------------------------------------------------------ the device


def gpu():
    from test_rl_table import gpu_device

    device = gpu_device()
    import torch

    return torch, device


def to_device(torch, array, device):
    array = np.asarray(array)
    signed = array.view(np.int64) if array.dtype == np.uint64 else array
    return torch.from_numpy(np.ascontiguousarray(signed)).to(device)


@pytest.mark.parametrize("name", [*TASKS, "floortile"])
@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("options", [{}, {"drop_noops": True}, {"witness_pruning": True}])
def test_device_batches_with_actions_equal_the_host(name, layout, options):
    torch, device = gpu()
    task = idle_task() if name == "floortile" else task_of(name)
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, layout=layout, targets=("goal", "action"), **UNDIVIDED)
    words = to_device(torch, rows, device)
    for count in (len(rows), 1, 0):
        expansion = rl.expand(task, rows[:count], **options)
        want = encoder.encode(rows[:count], actions=expansion)
        for caps in (None, capacities(want), dict(capacities(want), successors=int(expansion.generated) + 3)):
            batch = encoder.encode(words[:count], actions=True, capacities=caps, **options)
            assert_same(batch, want)
            loops = Loops(want, targets=caps and caps["targets"], args=caps and caps["args"])
            check(batch, loops, put=lambda x: torch.from_numpy(x).to(device), kind=torch.Tensor)
            kept = batch.action_rows
            assert type(kept).__name__ == "ActionRows" and int(kept.status) == 0
            np.testing.assert_array_equal(kept.offsets.cpu().numpy(), expansion.offsets)
            for column in ("parent", "schema", "binding"):
                np.testing.assert_array_equal(getattr(kept, column)[:expansion.total].cpu().numpy(),
                                              getattr(expansion, column))
            got, wanted = encoding.action_rows(batch).cpu().numpy(), encoding.action_rows(want, expansion)
            np.testing.assert_array_equal(got[: len(wanted)], wanted)
            assert (got[len(wanted):] == -1).all()
            # the batch's rows encode again as an expansion does
            again = encoder.encode(words[:count], actions=kept, capacities=caps and capacities(want))
            assert_same(again, want)
            assert again.action_rows is None


def test_device_rows_enter_the_expansion_without_their_padding():
    """What a row holds past the words of its instance is no atom of it, whatever memory the rows are a view of."""
    torch, device = gpu()
    from mymyr.encoding._device_actions import action_states

    names = ("blocks__probBLOCKS-8-0", "gripper__prob05")
    for tasks in ([text_task(name)] for name in names):
        table = rl.TaskTable(tasks)
        rows = rows_of(tasks[0])
        encoder = encoding.FlatRelationEncoder(table, targets=("action",))
        want = encoder.encode(rows, actions=True)
        wide = np.full((2 * len(rows), rows.shape[1] + 3), np.uint64(0xffffffffffffffff))
        wide[::2, :rows.shape[1]] = rows
        words = to_device(torch, wide, device)
        given = {"exact": words[::2, :rows.shape[1]], "padded": words[::2], "own": to_device(torch, rows, device)}
        for name, chosen in given.items():
            for caps in (None, capacities(want)):
                assert_same(encoder.encode(chosen, actions=True, capacities=caps), want)
        assert action_states(encoder, given["own"], None).data_ptr() == given["own"].data_ptr()  # nothing to clear


def test_device_maps_do_not_read_unused_slots():
    """The unused slots of a ring's batch hold what the allocation held: they do not reach an index."""
    torch, device = gpu()
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("goal", "action"), **UNDIVIDED)
    want = encoder.encode(rows)
    caps = dict(capacities(want, extra=50), graphs=len(rows) + 2)
    ring = encoder.device_stream(len(rows) + 2, device=device)
    ring.append(to_device(torch, rows, device))
    batch = ring.flush(capacities=caps)
    for name in ("target_entity", "entity_ref", "relation_args", "entity_role"):
        array = getattr(batch, name)
        used = int(np.asarray(getattr(want, name)).shape[0])
        array[used:] = 4 if name == "entity_role" else torch.iinfo(array.dtype).max
    check(batch, Loops(want, graphs=len(rows) + 2, targets=caps["targets"], args=caps["args"]),
          put=lambda x: torch.from_numpy(x).to(device), kind=torch.Tensor)


def test_an_overflowed_device_batch_has_no_actions():
    torch, device = gpu()
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    want = encoder.encode(rows, actions=True)
    words, caps = to_device(torch, rows, device), capacities(want)
    for short in (dict(caps, successors=3), dict(caps, entities=5), dict(caps, targets=2)):
        batch = encoder.encode(words, actions=True, capacities=short)
        host = encoder.encode(rows, actions=True, capacities=short)
        assert batch.sizes == host.sizes and batch.sizes["capacity_overflow"]
        assert (encoding.action_indices(batch) == -1).all() and not encoding.tuple_columns(batch).live.any()
        zeros = torch.zeros(len(rows), dtype=torch.int64, device=device)
        for function in (encoding.action_of_target, encoding.target_of_action, encoding.action_entities_of):
            assert (function(batch, zeros) == -1).all()
        assert (encoding.target_graph(batch) == len(rows) - 1).all()


def test_device_maps_refuse_arrays_of_another_memory():
    torch, device = gpu()
    task = task_of("gripper")
    rows = rows_of(task)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    batch = encoder.encode(to_device(torch, rows, device), actions=True)
    zeros = np.zeros(len(rows), np.int64)
    for given in (zeros, torch.from_numpy(zeros)):
        with pytest.raises(ValueError, match="cuda:0"):
            encoding.action_of_target(batch, given)
    with pytest.raises(ValueError, match="the batch in host memory"):
        encoding.action_of_target(encoder.encode(rows, actions=True), torch.from_numpy(zeros).to(device))
    with pytest.raises(ValueError, match="on cpu|on cuda"):
        encoding.action_of_target(encoder.encode(rows, actions=True, framework="torch"),
                                  torch.from_numpy(zeros).to(device))


MAPS = {
    "action_indices": lambda batch, values: encoding.action_indices(batch),
    "action_indices of entities": lambda batch, values: encoding.action_indices(
        batch, encoding.action_entities_of(batch, values)),
    "action_of_target": encoding.action_of_target,
    "target_of_action": encoding.target_of_action,
    "target_of_action of sets": lambda batch, values: encoding.target_of_action(batch, values[:, None].expand(-1, 3)),
    "action_rows": lambda batch, values: encoding.action_rows(batch),
}
METADATA = {name: lambda batch, values, helper=getattr(encoding, name): helper(batch)
            for name in ("entity_counts", "tuple_counts", "entity_graph", "entity_roles", "object_mask", "target_graph",
                         "tuple_columns")}
FIXED = {**MAPS, **METADATA}


def leaves(value):
    return [leaf for part in value for leaf in leaves(part)] if isinstance(value, tuple) else [value]


@pytest.mark.parametrize("drop", [False, True])
def test_capacity_calls_return_before_the_device(drop):
    torch, device = gpu()
    from test_encoding_device_transitions import returns_before_the_device

    task = task_of("gripper")
    rows = rows_of(task)
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table, targets=("goal", "action"), **UNDIVIDED)
    ids = np.zeros(len(rows), np.int32)
    want = encoder.encode(rows, ids, actions=True, drop_noops=drop)
    caps = capacities(want)
    words, task_ids = to_device(torch, rows, device), to_device(torch, ids, device)
    collate = datasets.EncodingCollate(encoder, actions=True, drop_noops=drop, capacities=caps)
    dataset = datasets.StateRows(words, task_ids, labels={"action": torch.zeros(len(rows), dtype=torch.int64)})
    calls = {
        "encode": lambda: encoder.encode(words, task_ids, actions=True, drop_noops=drop, capacities=caps),
        "collate": lambda: collate(dataset).graphs,
    }
    for name, call in calls.items():
        for _ in range(2):  # the expander, the encoder's context and torch's allocator
            call()
        early, batch = returns_before_the_device(call)
        assert early, f"{name} waited for the device"
        assert_same(batch, want)
    values = torch.zeros(len(rows), dtype=torch.int64, device=device)
    for name, function in FIXED.items():
        expected = [x.clone() for x in leaves(function(batch, values))]
        early, got = returns_before_the_device(lambda: function(batch, values))
        assert early, f"{name} waited for the device"
        assert all(torch.equal(a, b) for a, b in zip(leaves(got), expected, strict=True)), name
    # nor does mymyr or torch know of an operation of theirs that synchronizes
    with no_host_waits():
        for function in FIXED.values():
            function(batch, values)
        calls["encode"]()


def test_encoding_and_maps_replay_in_a_cuda_graph():
    torch, device = gpu()
    task = task_of("gripper")
    rows = rows_of(task, steps=9)
    encoder = encoding.FlatRelationEncoder(task, targets=("goal", "action"), **UNDIVIDED)
    n = 5
    caps = capacities(encoder.encode(rows, actions=True))
    stream = torch.cuda.Stream(device)
    words = to_device(torch, rows[:n], device)
    values = torch.zeros(n, dtype=torch.int64, device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    def step():
        batch = encoder.encode(words, actions=True, drop_noops=True, capacities=caps)
        return batch, {name: function(batch, values) for name, function in FIXED.items()}

    with torch.cuda.stream(stream):
        step()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream):
            batch, out = step()
        for start in (0, 3, 5):
            chosen = rows[start:start + n]
            words.copy_(to_device(torch, chosen, device))
            values.fill_(start % 3)
            graph.replay()
            stream.synchronize()
            want = encoder.encode(chosen, actions=True, drop_noops=True)
            assert_same(batch, want)
            loops = Loops(want, targets=caps["targets"], args=caps["args"])
            asked = np.full(n, start % 3)
            np.testing.assert_array_equal(out["action_indices"].cpu().numpy(), loops.indices)
            np.testing.assert_array_equal(out["target_graph"].cpu().numpy(), loops.owner)
            np.testing.assert_array_equal(out["action_of_target"].cpu().numpy(), loops.action_of_target(asked))
            np.testing.assert_array_equal(out["target_of_action"].cpu().numpy(), loops.target_of_action(asked))
            np.testing.assert_array_equal(out["target_of_action of sets"][:, 1].cpu().numpy(),
                                          loops.target_of_action(asked))
            np.testing.assert_array_equal(out["tuple_columns"].tuple.cpu().numpy(), [c[0] for c in loops.columns])
            eager = encoder.encode(words, actions=True, drop_noops=True, capacities=caps)
            for name, function in FIXED.items():
                for a, b in zip(leaves(out[name]), leaves(function(eager, values)), strict=True):
                    assert torch.equal(a, b), name
    stream.synchronize()


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("form", ["graph", "relation", "implicit", "suite"])
def test_compiled_maps_equal_the_eager_ones(dev, form):
    """The maps and metadata of an observation trace in one graph, and none of their operations keeps it out of a CUDA
    graph."""
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from torch._dynamo.backends.common import aot_autograd
    from torch._inductor.utils import get_first_incompatible_cudagraph_node
    from test_encoding_actions import noop_table

    if dev == "cuda":
        gpu()
    n, extent = 4, 1 << 12
    source, functions = noop_table("rovers"), FIXED
    options, caps = dict(targets=("goal", "action"), **UNDIVIDED), dict(entities=extent, args=1 << 14, targets=extent)
    if form == "implicit":  # no entity arrays, and no counts to add up
        options = dict(include_actions=False, entity_arrays="auto", emit_counts=False, goal_derivations=())
        del caps["targets"]
        functions = {name: METADATA[name] for name in METADATA if name != "target_graph"}
    if form == "suite":
        source = rl.TaskSuite([source, noop_table("childsnack")])
        encoder = encoding.SuiteEncoder(source, **options)
        functions = {name: FIXED[name] for name in FIXED if "entities" not in name}  # they are of one batch
    else:
        encoder = encoding.FlatRelationEncoder(source, layout="relation" if form == "relation" else "graph", **options)
    env = rt.BatchedEnv(source, n, device=dev, seed=1, observation=encoder, obs_actions=form != "implicit",
                        obs_capacities=caps)
    observation = env.observation()
    batch, values, graphs = observation.encoding, torch.arange(n, device=dev), []

    def as_traced(of, host):
        """The arrays of a CPU observation as a compiled step has them."""
        arrays = [torch.as_tensor(getattr(host, name)) if hasattr(host, name) else torch.zeros(0)
                  for name in encoding.DeviceFlatBatch.array_names[:-2]]
        return encoding.DeviceFlatBatch.from_arrays(of, (*arrays, torch.zeros(3), torch.zeros(6)),
                                                    entity_capacity=extent)

    if dev == "cpu":
        batch = as_traced(encoder, batch) if form != "suite" else batch._replace(
            batches=tuple(as_traced(*pair) for pair in zip(encoder.encoders, batch.batches, strict=True)))

    def forward(gm, inputs):
        graphs.append(gm)
        return gm

    torch._dynamo.reset()
    try:
        for name, function in functions.items():
            if name == "action_rows":
                function = lambda b, v: encoding.action_rows(b, observation.actions)  # noqa: E731
            compiled = torch.compile(function, fullgraph=True, backend=aot_autograd(fw_compiler=forward))
            for a, b in zip(leaves(compiled(batch, values)), leaves(function(batch, values)), strict=True):
                assert torch.equal(a, b), name
        assert len(graphs) >= len(functions)
        if dev == "cuda":
            assert all(get_first_incompatible_cudagraph_node(g) is None for g in graphs)
    finally:
        env.close()
        torch._dynamo.reset()


@pytest.mark.parametrize("capacity", [False, True])
def test_device_suite_maps_take_and_give_the_rows_of_the_call(capacity):
    torch, device = gpu()
    suite, rows, ids = suite_case()
    encoder = encoding.SuiteEncoder(suite, targets=("goal", "action"), **UNDIVIDED)
    every = encoder.encode(rows, ids, actions=True).expansions
    for options in ({}, {"drop_noops": True}, {"witness_pruning": True}):
        host = encoder.encode(rows, ids, actions=True, **options)
        assert bool(options) == (host.expansions[2].total < every[2].total)  # hiking
        caps = {d: dict(graphs=len(ids), entities=1 << 11, args=1 << 13, targets=1 << 11) for d in range(4)}
        result = encoder.encode(to_device(torch, rows, device), to_device(torch, ids, device), actions=True,
                                capacities=caps if capacity else None, **options)
        for d in host:
            assert_same(result[d], host[d])
            kept, wanted = result[d].action_rows, host.expansions[d]
            np.testing.assert_array_equal(kept.schema[:wanted.total].cpu().numpy(), wanted.schema)
            want = encoding.action_rows(host[d], wanted)
            for got in (encoding.action_rows(result[d]), encoding.action_rows(result)[d]):
                np.testing.assert_array_equal(got[: len(want)].cpu().numpy(), want)
        check_suite(result, host, put=lambda x: torch.from_numpy(x).to(device), kind=torch.Tensor)
    with pytest.raises(ValueError, match="capacities has no entry for domain 1"):
        encoder.encode(to_device(torch, rows, device), to_device(torch, ids, device), actions=True,
                       capacities={**caps, 1: None})


@pytest.mark.parametrize("capacity", [False, True])
def test_device_rows_collate_with_the_labels_of_their_actions(capacity):
    torch, device = gpu()
    task = task_of("gripper")
    rows = rows_of(task, steps=8)
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    want = encoder.encode(rows, actions=True)
    counts = np.diff(rl.expand(task, rows).offsets)
    action = np.random.default_rng(0).integers(0, counts)
    dataset = datasets.StateRows(to_device(torch, rows, device), labels={"action": action})
    collate = datasets.EncodingCollate(encoder, actions=True, capacities=capacities(want) if capacity else None)
    loaded = collate(dataset)
    assert_same(loaded.graphs, want)
    assert loaded.actions is loaded.graphs.action_rows
    slot = encoding.target_of_action(loaded.graphs, loaded.labels["action"])
    np.testing.assert_array_equal(encoding.action_of_target(loaded.graphs, slot).cpu().numpy(), action)
    row = encoding.action_rows(loaded.graphs)[loaded.graphs.target_offsets[:-1] + slot]
    np.testing.assert_array_equal(row.cpu().numpy(), rl.expand(task, rows).offsets[:-1] + action)
