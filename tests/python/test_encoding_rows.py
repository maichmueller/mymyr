"""Definitions over rows of the caller: columns of references, states and bindings, trees as inputs, and the states
after the actions of a call."""

import collections
import json
import os
import pickle
import random
import types

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from mymyr.encoding import EncodingSpec, FlatRelationEncoder, _call

from conftest import assert_same, text_task
import definition_reference as reference
from goal_nodes_reference import graphs_of
from test_encoding_definitions import (LAYOUTS, assert_graphs, check_other_paths, check_torch_operator, moved, needed,
                                       several_nodes, two_rooms)
from test_encoding_operand_roles import host_call, same


def keys_of(task, atoms, level=0):
    """The literal keys of (predicate, objects, positive)."""
    names = rl.as_table(task).predicate_names
    padded = np.array([[*o, *(-1,) * (3 - len(o))] for _, o, _ in atoms], np.int32)
    return encoding.literal_keys(task, np.array([names.index(p) for p, _, _ in atoms], np.int32), padded,
                                 np.array([sign for _, _, sign in atoms]), level, np.zeros(len(atoms), np.int32))


def linked_nodes():
    """`several_nodes` with the goal literals that each action makes true or false, and rows that name an action, a
    goal literal and a fact."""
    spec = several_nodes()
    p, acts = spec.each_domain_predicate(static=False), spec.actions
    fact, goal, move = (spec.nodes[name] for name in ("fact", "goal", "move"))
    for sign, mark in ((1, "[+]"), (-1, "[-]")):
        want = spec.goal.facts(p, sign)
        gain = want.false_in(spec.state).true_in(acts.after)
        lose = want.true_in(spec.state).false_in(acts.after)
        spec.relation("gains_" + mark + p.name, gain, move[gain] + goal[gain])
        spec.relation("loses_" + mark + p.name, lose, move[lose] + goal[lose])
    note = spec.input.rows("note")
    act, want, seen = note.ref("act", acts), note.ref("want", goal), note.ref("fact", fact, optional=True)
    spec.relation("note", note, move[act] + goal[want] + fact[seen])
    return spec


@pytest.mark.parametrize("layout,index_dtype", LAYOUTS)
def test_rows_name_actions_goals_and_facts(layout, index_dtype):
    task = two_rooms()
    encoder = FlatRelationEncoder(task, spec=linked_nodes(), layout=layout, index_dtype=index_dtype)
    words = np.asarray(task.encode([task.initial_state]))
    done, todo, away = keys_of(task, [("at", (4, 1), True), ("at", (5, 1), True), ("at-robby", (0,), False)]).tolist()
    held, false, robby = keys_of(task, [("at", (4, 1), True), ("at", (4, 0), True), ("at-robby", (1,), True)]).tolist()
    note = {"count": np.array([4], np.int32), "act": np.array([[3, 1, 0, 0]], np.int32),
            "want": np.array([[todo, away, done, done]], np.int32),
            "fact": np.array([[held, robby, -1, false]], np.int32)}
    batch = encoder.encode(words, actions=True, inputs={"note": note})
    (graph,) = graphs_of(batch)
    roles = ["object"] * 6 + ["fact"] * 5 + ["done", "todo", "done"] + ["move"] * 4
    assert [role for role, _ in graph.entities] == roles
    # the third row names no fact, the fact that the fourth names is false
    assert graph.relations["note"] == [(17, 12, 6), (15, 13, 8)]
    # what an action undoes: picking the ball that is in its room, and moving back to the room to be left
    assert graph.relations["loses_[+]at"] == [(16, 11), (17, 11)]
    assert graph.relations["loses_[-]at-robby"] == [(14, 13)]
    assert "gains_[+]at" not in graph.relations
    # with offsets in place of the counts the rows have no padding
    ragged = {"offsets": np.array([0, 4], np.int64), **{name: x[0] for name, x in note.items() if name != "count"}}
    assert graphs_of(encoder.encode(words, actions=True, inputs={"note": ragged})) == [graph]


def changes_of_a_tree():
    """A tree with nodes for its states, edges and goal literals, and the changes against the parent."""
    spec = EncodingSpec()
    tree = spec.input.tree()
    src, dst, at = tree.src, tree.dst, tree.state
    p, a = spec.each_domain_predicate(static=False, derived=False), spec.each_normalized_action_family()
    state, step = spec.entities("state", tree.nodes), spec.entities("step", tree.edges)
    goal = spec.entities("goal", spec.goal)
    spec.relation("leads", tree.edges, state[src] + step[tree.edges] + state[dst])
    root = spec.state.facts(p)
    spec.relation(p.name, root, state[tree.nodes[0]] + root.objects)
    new, old = at[dst].facts(p) - at[src].facts(p), at[src].facts(p) - at[dst].facts(p)
    spec.relation("[+]" + p.name, new, step[new] + new.objects)
    spec.relation("[-]" + p.name, old, step[old] + old.objects)
    for sign, mark in ((1, "[+]"), (-1, "[-]")):
        want = spec.goal.facts(p, sign)
        met = want.true_in(at)
        spec.relation(mark + p.name + "[g]", want, goal[want] + want.objects)
        spec.relation(mark + p.name + "[met]", met, state[met] + goal[met])
    x = tree.actions.of(a)
    spec.relation(a.name, x, step[x] + x.objects)
    siblings = tree.edges.distinct(src, dst).siblings()
    spec.relation("_sibling_", siblings, state[siblings.left] + state[siblings.right])
    spec.targets("state", state[tree.nodes[1:]])
    return spec


def test_a_tree_written_as_rows():
    task = two_rooms()
    encoder = FlatRelationEncoder(task, spec=changes_of_a_tree())
    table = rl.as_table(task)
    words = np.asarray(task.encode([task.initial_state]))
    first = rl.expand(table, words)
    after = np.asarray(first.succ)
    second = rl.expand(table, after[:1])  # from the state after move(1, 0)
    picks = [k for k, schema in enumerate(np.asarray(second.schema).tolist()) if table.schema_names[schema] == "pick"]
    states = np.concatenate([words, after, np.asarray(second.succ)[picks]])
    schema = np.concatenate([np.asarray(first.schema), np.asarray(second.schema)[picks]])
    binding = np.concatenate([np.asarray(first.binding), np.asarray(second.binding)[picks]])
    tree = {"nodes": {"count": np.array([7], np.int32), "state": states[None]},
            "edges": {"count": np.array([6], np.int32), "src": np.array([[0, 0, 0, 0, 1, 1]], np.int32),
                      "dst": np.array([[1, 2, 3, 4, 5, 6]], np.int32),
                      "actions": {"schema": schema[None], "binding": binding[None]}}}
    (graph,) = graphs_of(encoder.encode(inputs={"tree": tree}))
    assert [role for role, _ in graph.entities] == ["object"] * 6 + ["goal"] * 3 + ["state"] * 7 + ["step"] * 6
    assert graph.targets == [(e, "state") for e in range(10, 16)]
    r = graph.relations
    assert r["leads"] == [(9, 16, 10), (9, 17, 11), (9, 18, 12), (9, 19, 13), (10, 20, 14), (10, 21, 15)]
    assert r["at"] == [(9, 4, 1), (9, 5, 0)]
    assert r["[-]at"] == [(18, 4, 1), (19, 4, 1), (20, 5, 0), (21, 5, 0)]
    assert r["[+]carry"] == [(18, 4, 2), (19, 4, 3), (20, 5, 2), (21, 5, 3)]
    assert r["[+]at-robby"] == [(16, 0)]
    assert r["[+]at[g]"] == [(6, 4, 1), (7, 5, 1)] and r["[-]at-robby[g]"] == [(8, 0)]
    assert r["[+]at[met]"] == [(9, 6), (10, 6), (11, 6), (14, 6), (15, 6)]
    assert r["[-]at-robby[met]"] == [(9, 8), (11, 8), (12, 8), (13, 8)]
    assert r["pick"] == [(18, 4, 1, 2), (19, 4, 1, 3), (20, 5, 0, 2), (21, 5, 0, 3)]
    assert len(r["_sibling_"]) == 14


# ------------------------------------------------------------------------------------------------ trees as definitions


def horizon_as_rows(mode, root_policy, nullary, levels=1, unsatisfied_at="root", types=("object", "number")):
    """What a FlatHorizonEncoder with every goal derivation of its mode and every relation of kin says, as a
    definition over the rows of a tree."""
    spec = EncodingSpec(nullary=nullary)
    p, a = spec.each_domain_predicate(), spec.each_normalized_action_family()
    moving = spec.each_domain_predicate(static=False)
    rooted = root_policy != "exclude"
    tree = spec.input.tree(root=rooted)
    nodes, at, now = tree.nodes, tree.state, spec.state
    state = spec.entities("state", nodes)

    def of_root(name, x):
        spec.relation(name, x, (state[nodes[0]] + x.objects_as(nullary)) if rooted else x.objects_as(nullary))

    def of_nodes(name, x):
        spec.relation(name, x, state[x] + x.objects_as(nullary))

    for name in types:
        of_root(name, now.facts(name, arity=1))
    fixed = spec.each_domain_predicate(fluent=False, derived=False)
    if mode == "full" and rooted:
        of_root(fixed.name, now.facts(fixed))
        of_nodes(moving.name, at.facts(moving))
    else:
        of_root(p.name, now.facts(p))
    if mode == "full" and not rooted:
        of_nodes(moving.name + "[state]", at.facts(moving))
    if mode == "delta":
        of_nodes("[+]" + moving.name, at.facts(moving) - now.facts(moving))
        of_nodes("[-]" + moving.name, now.facts(moving) - at.facts(moving))
    for level in range(levels + 1):
        source, mark = (spec.subgoal(level) if level else spec.goal), "[" + "s" * level + "g]"
        for sign, side in ((1, "[+]"), (-1, "[-]")):
            want, name = source.facts(p, sign), side + p.name + mark
            of_root(name, want)
            if mode == "full" and rooted:
                of_nodes(name + "[sat]", want.true_in(at))
            else:
                of_root(name + "[sat]", want.true_in(now))
            if mode == "full" and not rooted:
                of_nodes(name + "[sat][state]", want.true_in(at))
            if mode == "full" and unsatisfied_at == "states":
                of_nodes(name + "[unsat]" + ("" if rooted else "[state]"), want.false_in(at))
                if not rooted:
                    of_root(name + "[unsat]", want.false_in(now))
            else:
                of_root(name + "[unsat]", want.false_in(now))
            if mode == "delta":
                change = source.facts(moving, sign)
                of_nodes(side + moving.name + mark + "[sat+]", change.false_in(now).true_in(at))
                of_nodes(side + moving.name + mark + "[sat-]", change.true_in(now).false_in(at))
    x = tree.actions.of(a).distinct(tree.dst)
    spec.relation(a.name, x, state[tree.dst] + x.objects_as("arity0"))
    up = tree.edges.distinct(tree.src, tree.dst)
    for name, pair in (("_parent_", up), ("_sibling_", up.siblings()), ("_cousin_", up.cousins())):
        spec.relation(name, pair, state[pair.left] + state[pair.right])
    spec.targets("state", state if root_policy != "encode_only" else state[nodes[1:]])
    return spec


def derivations_of(mode):
    changes = ("added_satisfied", "added_unsatisfied") if mode == "delta" else ()
    return ("plain", "satisfied", "unsatisfied", *changes)


@pytest.mark.parametrize("nullary", reference.NULLARY)
@pytest.mark.parametrize("root_policy", ["include", "encode_only", "exclude"])
@pytest.mark.parametrize("mode", ["full", "delta", "action"])
def test_a_tree_encoding_written_as_a_definition(mode, root_policy, nullary):
    """The graphs of a definition over the rows of a tree are those of the horizon encoder: with random goals and
    subgoals, merged nodes with several parents, self-loops, and graphs of the root alone."""
    rng = random.Random(f"{mode}{root_policy}{nullary}")
    table = reference.table()
    encoder = encoding.FlatHorizonEncoder(
        table, horizon_mode=mode, root_policy=root_policy, nullary=nullary, goal_derivations=derivations_of(mode),
        max_goal_level=1, repeated_literals="every", parent_relation=True, sibling_relation=True, cousin_relation=True)
    written = FlatRelationEncoder(table, spec=horizon_as_rows(mode, root_policy, nullary))
    assert written.schema.relation_names == encoder.schema.relation_names
    for depth in (2, 0, 1):
        roots, ids, goals = random_roots(rng, encoder, 6)
        view = encoding.horizon(table, roots, depth, task_ids=ids, merge=depth == 2)
        expected = graphs_of(encoder.encode(view, **goals))
        assert graphs_of(written.encode(inputs={"tree": view}, **goals)) == expected


def random_roots(rng, encoder, count):
    """Random states with their task ids, goals and one layer of subgoals."""
    call = reference.random_call(rng, types.SimpleNamespace(log=None, links=False), encoder, count)
    given = call.arguments()
    return given["states"], given["task_ids"], {name: given[name] for name in ("goals", "subgoals") if name in given}


# ------------------------------------------------------------------------------------------------ random definitions


def linked_definition(seed):
    """A random definition with rows that name rows, actions and nodes, with its encoder."""
    rng = random.Random(seed)
    definition = reference.Random(rng, links=True)
    layout, index = LAYOUTS[seed % len(LAYOUTS)]
    encoder = FlatRelationEncoder(reference.table(), spec=definition.spec, layout=layout, index_dtype=index)
    return rng, definition, encoder


@pytest.mark.parametrize("seed", range(3))
def test_random_definitions_over_rows_give_the_graphs_of_the_reference(seed):
    refused = collections.Counter()
    for case in range(12):
        rng, definition, encoder = linked_definition(100 * seed + case)
        refused.update(definition.refused)
        for graphs in (4, 1):
            call = reference.random_call(rng, definition, encoder, graphs)
            assert_graphs(call.encode(), definition, call.worlds)
    assert sum(refused.values()) > 100


@pytest.mark.parametrize("seed", range(4))
def test_other_paths_of_random_definitions_over_rows(seed):
    for k in range(8):
        rng, definition, encoder = linked_definition(9000 + 100 * seed + k)
        check_other_paths(definition, encoder, reference.random_call(rng, definition, encoder, 4))


@pytest.mark.parametrize("seed", range(3))
def test_the_forms_of_rows_give_one_batch(seed):
    """Padded, ragged and ring rows of the same items encode alike, and so do the operands of a call."""
    for k in range(6):
        rng, definition, encoder = linked_definition(7000 + 100 * seed + k)
        call = reference.random_call(rng, definition, encoder, 4)
        if any(world.first for world in call.worlds):  # references are serial numbers
            continue
        batch = call.encode()
        columns = {name: form[2] for name, form in call.forms.items()}
        for form, room in (("padded", 0), ("padded", 3), ("ring", 0), ("ring", 2), ("ragged", 0)):
            call.forms.update({name: (form, room, likes) for name, likes in columns.items()})
            assert_same(call.encode(), batch)
            if form != "ragged":
                given = call.arguments()
                operands = _call.operands(encoder, given.pop("states"), given.pop("task_ids"), **given)
                capacities = {**needed(batch), "graphs": 4}
                same(host_call(encoder, operands, capacities), call.encode(capacities=capacities))


def framework_call(seed, graphs=4):
    """A random linked definition's encoder and a call of it with padded and ring rows alone."""
    rng, definition, encoder = linked_definition(seed)
    call = reference.random_call(rng, definition, encoder, graphs)
    call.forms.update({name: ("ring" if form[0] == "ring" else "padded", *form[1:])
                       for name, form in call.forms.items()})
    return encoder, call


@pytest.mark.parametrize("live", [True, False])
def test_the_torch_operator_encodes_definitions_over_rows_on_the_cpu(live):
    for seed in range(400, 412):
        check_torch_operator(*framework_call(seed), live)


def jax_devices():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
    return ["cpu", "cuda"] if visible else ["cpu"]


@pytest.mark.parametrize("dev", jax_devices())
def test_jax_encodes_definitions_over_rows(dev):
    """Eager, jitted and mapped over calls: the batches of the host. The states that actions lead to come with the
    expansion of the call (``actions=True``); given labels do not have them."""
    jax = pytest.importorskip("jax")
    ej = pytest.importorskip("mymyr.encoding.jax")
    from test_encoding_jax import halves, put, same_batch, x64

    refused = 0
    for seed in range(500, 512):
        encoder, call = framework_call(seed)
        host_given = call.arguments()
        given = moved(host_given, lambda x: put(halves(x) if x.dtype == np.uint64 else x, dev))
        after = "action_succ" in (operand["name"] for operand in encoder.signature["operands"])
        with x64(encoder.options["index_dtype"] == "int64"):
            if "actions" in given:
                rows = ej.ActionRows(**{name: getattr(given["actions"], name)
                                        for name in ("parent", "schema", "binding", "offsets")})
                if after:
                    with pytest.raises(ValueError, match="mymyr: .*successor states"):
                        ej.encode(encoder, **{**given, "actions": rows})
                    refused += 1
                given["actions"] = True if after else rows
            host = call.encode()
            same_batch(host, ej.encode(encoder, **given))
            capacities = {**needed(host), "graphs": 4}
            if after:  # room for the expansion of the rows
                capacities["successors"] = len(host_given["actions"].schema)
            arrays = {name: x for name, x in given.items() if name != "actions" or not after}
            fixed = {"actions": True} if after else {}

            def encode(x, encoder=encoder, room=capacities, fixed=fixed):
                return ej.encode(encoder, capacities=room, **fixed, **x)

            room = {name: size for name, size in capacities.items() if name != "successors"}
            want = call.encode(capacities=room)
            same_batch(want, jax.jit(encode)(arrays))
            twice = jax.jit(jax.vmap(encode))(jax.tree.map(lambda x: jax.numpy.stack([x, x]), arrays))
            for k in range(2):
                same_batch(want, jax.tree.map(lambda x, k=k: x[k], twice))
    assert refused > 2


@pytest.mark.parametrize("dev", jax_devices())
def test_jax_encodes_trees_of_padded_rows(dev):
    """A tree supplies the states of its call; one without a node sets the input flag."""
    jax = pytest.importorskip("jax")
    ej = pytest.importorskip("mymyr.encoding.jax")
    from test_encoding_jax import halves, put, same_batch

    encoder, tree = padded_trees()
    host = encoder.encode(inputs={"tree": tree})
    given = moved(tree, lambda x: put(halves(x) if x.dtype == np.uint64 else x, dev))
    same_batch(host, ej.encode(encoder, inputs={"tree": given}))
    capacities = {**needed(host), "graphs": 3}
    encode = jax.jit(lambda tree: ej.encode(encoder, inputs={"tree": tree}, capacities=capacities))
    same_batch(encoder.encode(inputs={"tree": tree}, capacities=capacities), encode(given))
    given["nodes"]["count"] = given["nodes"]["count"].at[1].set(0)
    given["edges"]["count"] = given["edges"]["count"].at[1].set(0)
    assert encode(given).sizes["overflow"]
    with pytest.raises(TypeError, match="needs the states of its rows"):
        ej.encode(encoder, inputs={"tree.nodes": given["nodes"], "tree.edges": given["edges"]})


def padded_trees():
    """The encoder of the changes of a tree and the padded rows of three trees."""
    task = two_rooms()
    words = np.asarray(task.encode([task.initial_state, *task.successor_states(task.initial_state)[:2]]))
    view = encoding.horizon(task, words, 1, merge=False)

    most = tuple(int(np.diff(np.asarray(x)).max()) + 1 for x in (view.node_offsets, view.edge_offsets))
    tree = encoding.pad_rows(view, most)
    return FlatRelationEncoder(task, spec=changes_of_a_tree()), tree


FRAMEWORKS = ["numpy", "torch-cpu", "torch-cuda", *(f"jax-{dev}" for dev in jax_devices())]


def framework_of(name):
    """The arrays of a framework: ``put(array)`` and ``compiled(function)``, or a skip without it."""
    if name == "numpy":
        return (lambda x: x), (lambda f: f)
    if name.startswith("torch"):
        torch = pytest.importorskip("torch")
        dev = name.removeprefix("torch-")
        if dev == "cuda":
            from test_encoding_cuda import gpu

            dev = gpu()
        return (lambda x: torch.from_numpy(x.view(np.int64) if x.dtype == np.uint64 else x).to(dev)), (lambda f: f)
    jax = pytest.importorskip("jax")
    dev = jax.devices(name.removeprefix("jax-").replace("cuda", "gpu"))[0]
    return (lambda x: jax.device_put(x.view(np.uint32) if x.dtype == np.uint64 else x, dev)), jax.jit


def ragged_and_padded(extra=2):
    """Rows without padding, one graph without any, and their padded form with room for ``extra`` more."""
    words = np.arange(24, dtype=np.uint64).reshape(6, 4)
    rows = {"offsets": np.array([1, 4, 4, 6], np.int32), "dt": np.arange(6, dtype=np.int32),
            "about": np.arange(12, dtype=np.int32).reshape(6, 2), "seen": {"pos": words, "neg": words + np.uint64(30)},
            "at": words, "first": np.array([7, 0, 2], np.int32)}
    most = 3 + extra

    def padded(x):
        out = np.zeros((3, most, *x.shape[1:]), x.dtype)
        out[0, :3], out[2, :2] = x[1:4], x[4:6]
        return out

    want = {name: rows[name] if name == "first" else moved(rows[name], padded) for name in rows if name != "offsets"}
    return rows, {"count": np.array([3, 0, 2], np.int32), **want}, most


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_rows_are_padded_in_their_framework(framework):
    """The columns of every form, on the device of the rows, and counts that an encoder refuses for more rows than
    there is room for and for offsets outside the arrays."""
    put, compiled = framework_of(framework)

    def expect(got, want):
        assert set(got) == set(want)
        for name, array in want.items():
            if isinstance(array, dict):
                expect(got[name], array)
                continue
            like, have = put(array), got[name]
            assert have.dtype == like.dtype and getattr(have, "device", None) == getattr(like, "device", None)
            assert np.array_equal(have.cpu() if hasattr(have, "cpu") else have, like.cpu() if hasattr(like, "cpu") else like)

    for extra in (2, 0):
        rows, want, most = ragged_and_padded(extra)
        expect(compiled(lambda rows, most=most: encoding.pad_rows(rows, most))(moved(rows, put)), want)
    few = encoding.pad_rows(moved(rows, put), 2)
    expect({"count": few["count"], "dt": few["dt"]}, {"count": want["count"], "dt": want["dt"][:, :2]})
    outside = moved({"offsets": np.array([-1, 2, 9, 3], np.int32), "dt": rows["dt"]}, put)
    expect({"count": encoding.pad_rows(outside, 4)["count"]}, {"count": np.array([-1, -1, -6], np.int32)})
    nothing = moved({"offsets": np.zeros(3, np.int32), "about": np.zeros((0, 2), np.int32)}, put)
    for most in (0, 2):
        expect(encoding.pad_rows(nothing, most),
               {"count": np.zeros(2, np.int32), "about": np.zeros((2, most, 2), np.int32)})
    no_graph = moved({"offsets": np.zeros(1, np.int32), "dt": np.zeros(0, np.int32)}, put)
    expect(encoding.pad_rows(no_graph, 2), {"count": np.zeros(0, np.int32), "dt": np.zeros((0, 2), np.int32)})


def test_what_is_not_ragged_is_not_padded():
    rows, padded, most = ragged_and_padded()
    for given in (padded, {**rows, "head": rows["first"]}, [1, 2], {"dt": rows["dt"]}):
        with pytest.raises(TypeError, match="mymyr: encoding: pad_rows takes rows without padding"):
            encoding.pad_rows(given, most)
    for most in (-1, True, "2"):
        with pytest.raises(ValueError, match="mymyr: encoding: pad_rows needs the most rows"):
            encoding.pad_rows(rows, most)


def test_padded_rows_encode_like_the_ragged_ones():
    """Those of random definitions, on the host and as the operands of a framework call, which takes no ragged rows."""
    seen = 0
    for seed in range(8000, 8024):
        rng, definition, encoder = linked_definition(seed)
        call = reference.random_call(rng, definition, encoder, 4)
        if any(world.first for world in call.worlds):  # the serial numbers of a ring
            continue
        call.forms.update({name: ("ragged", 0, form[2]) for name, form in call.forms.items()})
        given = call.arguments()
        ragged = {name: x for name, x in (given.get("inputs") or {}).items() if isinstance(x, dict) and "offsets" in x}
        if not ragged:
            continue
        seen += 1
        batch = call.encode()
        with pytest.raises(ValueError, match="pad_rows"):
            _call.operands(encoder, given["states"], given["task_ids"],
                           **{name: x for name, x in given.items() if name not in ("states", "task_ids")})
        for extra in (0, 2):
            given["inputs"] = {**given["inputs"], **{
                name: encoding.pad_rows(rows, int(np.diff(rows["offsets"]).max()) + extra)
                for name, rows in ragged.items()}}
            assert_same(encoder.encode(**given), batch)
            more = {name: x for name, x in given.items() if name not in ("states", "task_ids")}
            operands = _call.operands(encoder, given["states"], given["task_ids"], **more)
            capacities = {**needed(batch), "graphs": 4}
            same(host_call(encoder, operands, capacities), call.encode(capacities=capacities))
        name, rows = max(ragged.items(), key=lambda item: np.diff(item[1]["offsets"]).max())
        if np.diff(rows["offsets"]).max() > 0:
            given["inputs"][name] = encoding.pad_rows(rows, int(np.diff(rows["offsets"]).max()) - 1)
            with pytest.raises(ValueError, match="count"):
                encoder.encode(**given)
    assert seen > 6


def test_the_bounds_of_rows_that_few_graphs_have():
    """One graph with many rows beside empty ones needs the room of its rows: a total says so, and no batch of rows
    within it exceeds the bounds, which stay what they are where the total says nothing new."""
    looser = 0
    for seed in range(8100, 8130):
        rng, definition, encoder = linked_definition(seed)
        call = reference.random_call(rng, definition, encoder, 5, fixed=False)  # no literals of fixed truth
        if any(world.first for world in call.worlds):  # the serial numbers of a ring
            continue
        call.forms.update({name: ("ragged", 0, form[2]) for name, form in call.forms.items()})
        given = call.arguments()
        rows = {name: np.diff(x["offsets"]) if "offsets" in x else x["count"]
                for name, x in (given.get("inputs") or {}).items() if isinstance(x, dict)}
        shapes = {name: int(count.max()) for name, count in rows.items()}
        shapes.update({x["name"]: 0 for x in encoder.signature["inputs"]
                       if x["kind"] != "state_words" and x["name"] not in rows})
        bounds = encoder.capacity_bounds(reference.table(), 5, input_shapes=shapes)
        same_bounds = encoder.capacity_bounds(reference.table(), 5, input_shapes=shapes,
                                              input_totals={name: 5 * most for name, most in shapes.items()})
        assert same_bounds == bounds and same_bounds.relation_tuples == bounds.relation_tuples
        totals = {name: int(count.sum()) for name, count in rows.items()}
        tight = encoder.capacity_bounds(reference.table(), 5, input_shapes=shapes, input_totals=totals)
        batch = encoder.encode(**given)
        for key, need in needed(batch).items():
            for need_of, most, before in ([(need, tight[key], bounds[key])] if key != "collections" else
                                          [(n, tight[key][name], bounds[key][name]) for name, n in need.items()]):
                assert before is None or need_of <= most <= before, key
                looser += before is not None and most < before
        for name, most in tight.relation_tuples.items():
            assert most is None or batch.relation(name).counts().sum() <= most <= bounds.relation_tuples[name]
    assert looser > 20


def test_a_total_of_rows_that_cannot_be_is_refused():
    spec = EncodingSpec()
    before, rows = spec.input.state_words("before"), spec.input.rows("rows")
    spec.relation("on", rows, rows.objects("objects", 2) + rows.objects("others", 1))
    was = before.facts("at-robby", arity=1)
    spec.relation("was_at", was, was.objects)
    encoder = FlatRelationEncoder(two_rooms(), spec=spec)
    bounds = encoder.capacity_bounds(two_rooms(), 1000, input_shapes={rows: 50000}, input_totals={rows: 60000})
    assert bounds.relation_tuples["on"] == 60000 and bounds["args"] == 3 * 60000 + bounds.relation_tuples["was_at"]
    for totals, error, message in (({before: 3}, ValueError, "state words"), ({"rows": "3"}, TypeError, "an int"),
                                   ({"others": 3}, ValueError, "no input 'others'"), ({rows: -1}, ValueError, "rows")):
        with pytest.raises(error, match=message):
            encoder.capacity_bounds(two_rooms(), 2, input_shapes={rows: 5}, input_totals=totals)
    with pytest.raises(ValueError, match="input_totals are given"):
        FlatRelationEncoder(two_rooms()).capacity_bounds(two_rooms(), 2, input_totals={"rows": 5})


@pytest.mark.parametrize("live", [True, False])
def test_the_torch_operator_encodes_trees_on_the_cpu(live):
    torch = pytest.importorskip("torch")
    encoder, tree = padded_trees()
    rows = 2 if live else 3
    given = moved(tree, lambda x: torch.from_numpy(x.view(np.int64) if x.dtype == np.uint64 else x))
    slots = _call.operands(encoder, None, inputs={"tree": given},
                           live=torch.tensor([rows]) if live else None)
    want = encoder.encode(inputs={"tree": moved(tree, lambda x: x[:rows])})
    capacities = {**needed(encoder.encode(inputs={"tree": tree})), "graphs": 3}
    rt = pytest.importorskip("mymyr.rl.torch")
    handle = rt.register(encoder)
    try:
        out = rt.encode_flat_v2(handle, slots, list(_call.capacities_of(encoder, capacities)))
    finally:
        rt.unregister(handle)
    assert graphs_of(encoding.DeviceFlatBatch.from_call(encoder, out, 3), rows) == graphs_of(want)


def notes_on_choices():
    """The encoder of rows that note an action and the goal it was chosen for, both of them targets."""
    spec = EncodingSpec()
    goal = spec.entities("goal", spec.goal)
    move = spec.entities("move", spec.actions.of(spec.each_normalized_action_family()))
    p, after = spec.each_domain_predicate(static=False), spec.actions.after
    notes = spec.input.rows("notes", optional=True)
    spec.relation("chosen", notes, move[notes.ref("act", spec.actions)] + goal[notes.ref("aim", goal)])
    reached = spec.goal.facts(p, 1).true_in(after)
    spec.relation("reached_" + p.name, reached, move[reached] + goal[reached])
    spec.targets("move", move)
    spec.targets("goal", goal)
    return FlatRelationEncoder(two_rooms(), spec=spec)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_the_choices_of_a_model_come_back_as_references(framework):
    """The action of a chosen target and the key of a chosen goal are what the columns of the next call hold: no
    lookup on the host lies between them, and the tuple names the nodes that were chosen."""
    encoder = notes_on_choices()
    task = two_rooms()
    states = np.asarray(task.encode([task.initial_state, *task.successor_states(task.initial_state)[:2]]))
    host = encoder.encode(states, actions=True)
    put, capacities, on_host = (lambda x: x), {**needed(host), "graphs": 3}, np.asarray
    encode = encoder.encode
    if framework.startswith("torch"):
        torch = pytest.importorskip("torch")
        dev = framework.removeprefix("torch-")
        if dev == "cuda":
            from test_encoding_cuda import gpu

            dev = gpu()
        put = lambda x: torch.from_numpy(x.view(np.int64) if x.dtype == np.uint64 else x).to(dev)  # noqa: E731
        on_host = lambda x: x.numpy(force=True)  # noqa: E731
    elif framework.startswith("jax"):
        jax = pytest.importorskip("jax")
        from mymyr.encoding import jax as encoding_jax

        dev = jax.devices(framework.removeprefix("jax-").replace("cuda", "gpu"))[0]
        put = lambda x: jax.device_put(x.view(np.uint32) if x.dtype == np.uint64 else x, dev)  # noqa: E731
        encode = lambda *args, **options: encoding_jax.encode(encoder, *args, **options)  # noqa: E731
    capacities["args"] += 2 * 3
    batch = encode(put(states), actions=True, capacities=capacities)
    # each graph lists its goals, then its actions: the last of either is chosen
    is_goal = on_host(encoding.target_mask(batch, "goal"))
    offsets = on_host(batch.target_offsets)
    goals = np.array([is_goal[a:b].sum() for a, b in zip(offsets, offsets[1:])])
    slots = np.diff(offsets) - 1, goals - 1
    acts = encoding.action_of_target(batch, put(slots[0].astype(np.int32)))
    aims = encoding.goal_of_target(batch, put(slots[1].astype(np.int32)))
    notes = {"count": np.ones(3, np.int32), "act": on_host(acts).astype(np.int32)[:, None],
             "aim": on_host(aims).astype(np.int32)[:, None]}
    again = encode(put(states), actions=True, capacities=capacities,
                   inputs={"notes": {name: put(column) for name, column in notes.items()}})
    arrays = again.as_dict("numpy")
    assert not again.sizes["overflow"]
    assert graphs_of(again) == graphs_of(encoder.encode(states, actions=True, inputs={"notes": notes}))
    want = [arrays["target_entity"][offsets[g] + slots[k][g]] for g in range(3) for k in (0, 1)]
    chosen = encoder.encode(states, actions=True, inputs={"notes": notes}).relation("chosen").decode()
    assert np.concatenate(chosen).ravel().tolist() == want


def test_a_reference_to_a_row_that_a_ring_has_dropped_names_nothing():
    spec = EncodingSpec()
    log = spec.input.rows("log")
    before = log.ref("before", log)
    entry = spec.entities("entry", log)
    spec.relation("after", log, entry[log.item] + entry[before])
    task = two_rooms()
    encoder = FlatRelationEncoder(task, spec=spec)
    words = np.asarray(task.encode([task.initial_state]))
    # the rows 4, 5 and 6 of a log are left, in the slots 1, 2 and 0; each names the row two before it
    ring = encoding.RowRing(np.array([3], np.int32), np.array([1], np.int32), np.array([4], np.int32),
                            before=np.array([[4, 2, 3]], np.int32))
    (graph,) = graphs_of(encoder.encode(words, inputs={log: ring}))
    assert graph.relations == {"after": [(8, 6)]}
    assert [ref for _, ref in graph.entities[6:]] == [0, 1, 2]
    for value, first in ((7, 4), (-1, 4), (-1, 0)):
        ring = encoding.RowRing(np.array([3], np.int32), np.array([1], np.int32), np.array([first], np.int32),
                                before=np.array([[value, first, first]], np.int32))
        with pytest.raises(ValueError, match=f"the input log, row 2: before = {value} is outside the 3 rows of log"):
            encoder.encode(words, inputs={log: ring})


def rows_of_links():
    """Rows of states, and rows with every kind of reference: the encoder, the states of a call and its rows."""
    spec = EncodingSpec()
    spots, links = spec.input.rows("spots"), spec.input.rows("links")
    state, goal = spots.states("state"), spec.entities("goal", spec.goal)
    fact = spec.entities("fact", spec.state.facts(spec.each_domain_predicate(static=False)))
    spot = spec.entities("spot", spots)
    refs = {"src": spot[links.ref("src", spots)], "want": goal[links.ref("want", goal, optional=True)],
            "seen": fact[links.ref("seen", fact)]}
    moves = spec.entities("move", spec.actions.of(spec.each_normalized_action_family()))
    refs["act"] = moves[links.ref("act", spec.actions, optional=True)]
    spec.relation("link", links, sum(refs.values(), start=links.objects("about", 2)))
    held = state.facts("at", arity=2)
    spec.relation("held", held, spot[held] + held.objects)
    task = two_rooms()
    words = np.asarray(task.encode([task.initial_state]))
    want, seen = keys_of(task, [("at", (4, 1), True), ("at", (5, 0), True)]).tolist()
    rows = {"spots": {"count": np.array([1], np.int32), "state": words[None]},
            "links": {"count": np.array([1], np.int32), "src": np.array([[0]], np.int32),
                      "want": np.array([[want]], np.int32), "seen": np.array([[seen]], np.int32),
                      "act": np.array([[2]], np.int32), "about": np.array([[[4, 5]]], np.int32)}}
    return FlatRelationEncoder(task, spec=spec), words, rows


@pytest.mark.parametrize("column,value,message", [
    ("src", 1, "row 0: src = 1 is outside the 1 rows of spots"),
    ("src", -1, "row 0: src = -1 is outside the 1 rows of spots"),
    ("act", 4, "row 0: act = 4 is outside the 4 actions of the call"),
    ("act", -2, "row 0: act = -2 is outside the 4 actions of the call"),
    ("want", 1 << 20, "row 0: want = 1048576 is no literal key"),
    ("want", -2, "row 0: want = -2 is no literal key"),
    ("seen", -1, "row 0: seen = -1 is no literal key"),
    ("seen", 49, "row 0: seen = 49 is no literal key"),  # the negative literal of an atom is no atom
    ("about", 6, "row 0: about has the object 6 in column 0, outside its instance's 6 objects"),
    ("count", 2, r"has the count 2, outside \[0, 1\]"),
])
def test_a_value_of_a_column_that_names_nothing_is_refused(column, value, message):
    encoder, words, rows = rows_of_links()
    (graph,) = graphs_of(encoder.encode(words, actions=True, inputs=rows))
    assert len(graph.relations["link"]) == 1
    links = {**rows["links"], column: np.full_like(rows["links"][column], value)}
    with pytest.raises(ValueError, match="mymyr: encoding: the input links.*" + message):
        encoder.encode(words, actions=True, inputs={**rows, "links": links})


def test_a_state_of_a_row_is_one_of_its_instance():
    encoder, words, rows = rows_of_links()
    spots = {**rows["spots"], "state": rows["spots"]["state"] | np.uint64(1 << 63)}
    with pytest.raises(ValueError, match="the input spots, row 0: state sets an atom bit its instance does not have"):
        encoder.encode(words, actions=True, inputs={**rows, "spots": spots})
    spots = {"offsets": np.array([0, 2], np.int32), "state": words}
    with pytest.raises(ValueError, match="spots.*offsets"):
        encoder.encode(words, actions=True, inputs={**rows, "spots": spots})


def refusals_of_rows():
    def tree_of(spec):
        t = spec.input.tree()
        return t, t.nodes, t.edges

    def names_other_rows(spec):
        t, nodes, edges = tree_of(spec)
        step = spec.entities("step", edges)
        spec.relation("r", edges, step[t.src])

    def no_column_of_the_rows(spec):
        t, nodes, edges = tree_of(spec)
        state = spec.entities("state", nodes)
        spec.relation("r", nodes, state[t.src])

    def keys_of_rows(spec):
        note = spec.input.rows("note")
        note.ref("want", spec.entities("n", note))

    def keys_of_both(spec):
        n = spec.entities("n", [spec.goal, spec.state.facts(spec.each_domain_predicate())])
        spec.input.rows("note").ref("want", n)

    def part_of_a_view(spec):
        t, nodes, edges = tree_of(spec)
        state = spec.entities("state", nodes[1:])
        x = t.state.facts("at", arity=2)
        spec.relation("r", x, state[x] + x.objects)

    def two_inputs(spec):
        a, b = (spec.input.rows(name).states("s").facts("at", arity=2) for name in "ab")
        a & b

    def static_change(spec):
        t, _, _ = tree_of(spec)
        t.state[t.dst].facts("room", arity=1) - t.state[t.src].facts("room", arity=1)
        x = t.state[t.dst].facts("room", arity=1) - t.state[t.src].facts("room", arity=1)
        spec.relation("r", x, x.objects)

    def some_actions(spec):
        move = spec.entities("move", spec.actions.of("move", arity=2))
        x = spec.actions.after.facts("at-robby", arity=1)
        spec.relation("r", x, move[x])

    def after_of_a_row(spec):
        t, _, _ = tree_of(spec)
        spec.actions.after[t.src]

    def kin_of_pairs(spec):
        spec.input.rows("a").pairs(0, 1).siblings()

    def names_no_rows(spec):
        a = spec.input.rows("a")
        a.distinct(a.ref("x", a), a.ref("y", spec.actions))

    def a_slice(spec):
        spec.input.rows("a")[:3]

    def an_index(spec):
        spec.input.rows("a")[2]

    def another_type(spec):
        a = spec.input.rows("a")
        a.field("x")
        a.ref("x", a)

    def another_target(spec):
        a, b = spec.input.rows("a"), spec.input.rows("b")
        a.ref("x", a)
        a.ref("x", b)

    def shared_node(spec):
        t, nodes, edges = tree_of(spec)
        state = spec.entities("state", nodes)
        spec.targets("met", state[t.state.facts("at", arity=2)])

    def per_graph(spec):
        t, nodes, edges = tree_of(spec)
        goal = spec.entities("goal", spec.goal)
        spec.targets("met", goal[spec.goal.true_in(t.state)])

    return {
        "names_other_rows": (names_other_rows, "tree.edges.src does not index the nodes step"),
        "no_column_of_the_rows": (no_column_of_the_rows, "tree.edges.src is no column of the rows of its items"),
        "keys_of_rows": (keys_of_rows, "rows note: want can hold the literal keys of .* and n is neither"),
        "keys_of_both": (keys_of_both, "rows note: want can hold the literal keys of .* and n is neither"),
        "part_of_a_view": (part_of_a_view, "relation r: "),
        "two_inputs": (two_inputs, "facts of the rows of two inputs"),
        "static_change": (static_change, "room"),
        "some_actions": (some_actions, "each_normalized_action_family"),
        "after_of_a_row": (after_of_a_row, "S = rows.states"),
        "kin_of_pairs": (kin_of_pairs, "siblings are those of distinct pairs of a parent and a child"),
        "names_no_rows": (names_no_rows, "a.y names no rows, and distinct pairs are pairs of rows"),
        "a_slice": (a_slice, "keep_last"),
        "an_index": (an_index, r"rows\[0\]"),
        "another_type": (another_type, "the column 'a.x' is declared with another type"),
        "another_target": (another_target, "the column 'a.x' is declared with another target"),
        "shared_node": (shared_node, "targets met: .*several"),
        "per_graph": (per_graph, "targets met: .*nodes per graph"),
    }


@pytest.mark.parametrize("case", list(refusals_of_rows()))
def test_a_declaration_over_rows_that_cannot_hold_says_why(case):
    declare, message = refusals_of_rows()[case]
    spec = EncodingSpec()
    with pytest.raises(ValueError, match="mymyr: encoding: .*" + message):
        declare(spec)
        FlatRelationEncoder(two_rooms(), spec=spec)


# ------------------------------------------------------------------------------------------------ the states after
# actions


def test_the_changes_of_actions_are_those_of_the_transitions():
    """The facts and goal literals that an action changes, as relations of its node, are the delta relations of the
    transition encoder, whose state node k + 1 is the state after action k."""
    rng = random.Random(5)
    table = reference.table()
    spec = EncodingSpec(nullary="arity0")
    p = spec.each_domain_predicate(static=False)
    move = spec.entities("move", spec.actions.of(spec.each_normalized_action_family()))
    after, now = spec.actions.after, spec.state
    for name, x in (("[+]" + p.name, after.facts(p) - now.facts(p)), ("[-]" + p.name, now.facts(p) - after.facts(p))):
        spec.relation(name, x, move[x] + x.objects)
    for sign, mark in ((1, "[+]"), (-1, "[-]")):
        want = spec.goal.facts(p, sign)
        for change, x in (("[g][sat+]", want.false_in(now).true_in(after)),
                          ("[g][sat-]", want.true_in(now).false_in(after))):
            spec.relation(mark + p.name + change, x, move[x] + x.objects)
    written = FlatRelationEncoder(table, spec=spec)
    encoder = encoding.FlatTransitionEffectsEncoder(table, nullary="arity0",
                                                    goal_derivations=("added_satisfied", "added_unsatisfied"))
    states, ids, goals = random_roots(rng, encoder, 12)
    rows = np.asarray(rl.expand(table, states, ids).offsets)
    total = 0
    for g, (a, b) in enumerate(zip(graphs_of(written.encode(states, ids, actions=True, **goals)),
                                   graphs_of(encoder.encode(states, ids, **goals)))):
        successor = {e: ref for e, (role, ref) in enumerate(a.entities) if role == "move"}
        node = {e: ref - 1 for e, (role, ref) in enumerate(b.entities) if role == "state"}
        assert len(node) == rows[g + 1] - rows[g]
        for name in written.schema.relation_names:
            mine = sorted((successor[t[0]], *t[1:]) for t in a.relations.get(name, []))
            theirs = sorted((node[t[0]], *t[1:]) for t in b.relations.get(name, []) if node[t[0]] in successor.values())
            assert mine == theirs
            total += len(mine)
    assert total > 50


# ------------------------------------------------------------------------------------------------ stored definitions

# a list of objects and a sequence with nodes, as their definitions were always written
STORED = (
    '{"collections":[{"fields":[],"name":"row","sources":[{"each":0}]},{"fields":[{"field":"dt","name":"dt"}],"input"'
    ':"trace","name":"step","ref":"source_index"}],"format":2,"inputs":[{"arity":2,"dtype":"int32","kind":"object_row'
    's","name":"pick","optional":true},{"fields":[{"name":"did","type":"tagged_binding"},{"name":"dt","type":"int32"}'
    ',{"name":"seen","type":"signed_atom_masks"}],"keep_last":2,"kind":"sequence","name":"trace","optional":false}],"'
    'operators":[{"input":"pick","multiplicity":"list","op":"rows","order":"input"},{"action":"move","arity":2,"field'
    '":"did","input":"trace","multiplicity":"list","op":"item_actions","order":"time"},{"input":"trace","left":0,"mul'
    'tiplicity":"list","op":"pairs","order":"time","right":1},{"arity":2,"field":"seen","input":"trace","multiplicity'
    '":"list","op":"item_literals","order":"time_then_slot","predicate":"at","sign":1}],"preset":null,"relations":[{"'
    'name":"did","producer":1,"slots":[{"collection":"step","kind":"entity","position":"item"},{"kind":"binding_slots'
    '"}]},{"name":"next","producer":2,"slots":[{"collection":"step","kind":"entity","position":"left"},{"collection":'
    '"step","kind":"entity","position":"right"}]},{"name":"pick","producer":0,"slots":[{"collection":"row","kind":"en'
    'tity","position":"item"},{"column":0,"kind":"object"},{"column":1,"kind":"object"}]},{"name":"saw","producer":3,'
    '"slots":[{"collection":"step","kind":"entity","position":"item"},{"kind":"predicate_slots"}]}]}'
)


def test_lists_and_sequences_keep_their_text():
    """A list of objects without a limit and rows of integers, literals and actions with one are written as the kinds
    ``object_rows`` and ``sequence``, so a stored definition of them has the text and fingerprint of the same
    declarations made now."""
    spec = EncodingSpec()
    pick, trace = spec.input.rows("pick", optional=True), spec.input.rows("trace", keep_last=2)
    step, row = spec.entities("step", trace, fields={"dt": trace.field("dt")}), spec.entities("row", pick)
    spec.relation("pick", pick, row[pick.item] + pick.objects("objects", 2))
    pair = trace.pairs(0, 1)
    spec.relation("next", pair, step[pair.left] + step[pair.right])
    seen = trace.signed_masks("seen").facts("at", 1, arity=2)
    spec.relation("saw", seen, step[seen] + seen.objects)
    did = trace.bindings("did").of("move", arity=2)
    spec.relation("did", did, step[did] + did.objects)
    assert spec.canonical == STORED and spec.fingerprint == 10064117750244223013
    stored = EncodingSpec.from_dict(json.loads(STORED))
    assert stored == spec and stored.canonical == STORED and stored.fingerprint == spec.fingerprint
    task = two_rooms()
    words = np.asarray(task.encode([task.initial_state]))
    zero = np.zeros((1, 2, words.shape[1]), np.uint64)
    inputs = {"pick": (np.array([1], np.int32), np.array([[[4, 1]]], np.int32)), "trace": {
        "count": np.array([2], np.int32), "dt": np.array([[7, 8]], np.int32),
        "seen": {"pos": zero | words, "neg": zero},
        "did": {"schema": np.array([[0, -1]], np.int32), "binding": np.array([[[1, 0, -1], [-1, -1, -1]]], np.int32)}}}
    batches = [FlatRelationEncoder(task, spec=s).encode(words, inputs=inputs) for s in (spec, stored)]
    assert_same(*batches)
    (graph,) = graphs_of(batches[0])
    assert graph.relations == {"pick": [(6, 4, 1)], "next": [(7, 8)], "did": [(7, 1, 0)],
                               "saw": [(7, 4, 1), (7, 5, 0), (8, 4, 1), (8, 5, 0)]}


def test_a_definition_over_rows_is_restored():
    """The text of a definition with references, trees and effects restores it, and so does its pickle."""
    for spec in (linked_nodes(), changes_of_a_tree(), rows_of_links()[0].schema.spec):
        restored = EncodingSpec.from_dict(json.loads(spec.canonical))
        assert restored == spec and restored.canonical == spec.canonical and restored.fingerprint == spec.fingerprint
        assert pickle.loads(pickle.dumps(spec)) == spec
        assert spec.to_dict()["format"] == 2


# ------------------------------------------------------------------------------------------------ calls


def test_an_encoder_explains_the_rows_of_its_definition():
    encoder, words, rows = rows_of_links()
    plan = encoder.explain()
    assert plan.relation("link").op == "row_items" and "links" in str(plan) and "links.src" in str(plan)
    batch = encoder.encode(words, actions=True, inputs=rows)
    described = encoder.describe(batch, 0)
    assert described.relations["held"] == (("spot#0", "ball1", "roomb"), ("spot#0", "ball2", "rooma"))
    (link,) = described.relations["link"]
    assert link[:3] == ("ball1", "ball2", "spot#0")


def suite_of_trees(form):
    """The encoder of a suite, the task ids of some graphs, their trees as rows of one form and, for each domain, its
    task ids with the view of each tree."""
    suite = rl.TaskSuite.group([two_rooms(), text_task("blocks__probBLOCKS-8-0"), text_task("gripper__prob05")])
    encoder = encoding.SuiteEncoder(suite, spec=changes_of_a_tree())
    ids, trees, alone = [1, 0, 2, 1, 0], [], {}
    for i in ids:
        table = suite.tables[suite.domain_of[i]]
        local = np.array([suite.local_ids[i]], np.int32)
        view = encoding.horizon(table, rl.initial_states(table, local), len(trees) % 3, task_ids=local, max_nodes=9,
                                truncate=True)
        alone.setdefault(int(suite.domain_of[i]), []).append((int(local[0]), view))
        trees.append(view)
    words, labels = (max(getattr(t, name) for t in suite.tables) for name in ("words", "label_width"))

    def widened(array, width, fill):
        array = np.asarray(array)
        return np.pad(array, ((0, 0), (0, width - array.shape[1])), constant_values=fill)

    columns = {"nodes": {"state": [widened(t.nodes, words, 0) for t in trees]}, "edges": {
        "src": [t.edge_src for t in trees], "dst": [t.edge_dst for t in trees],
        "actions.schema": [t.edge_schema for t in trees],
        "actions.binding": [widened(t.edge_binding, labels, -1) for t in trees]}}
    tree = {}
    for name, arrays in columns.items():
        rows = [len(a) for a in next(iter(arrays.values()))]
        if form == "ragged":
            tree[name] = {"offsets": np.cumsum([0, *rows]).astype(np.int32),
                          **{column: np.concatenate(values) for column, values in arrays.items()}}
        else:
            tree[name] = {"count": np.array(rows, np.int32)}
            for column, values in arrays.items():
                like = np.asarray(values[0])
                tree[name][column] = np.zeros((len(rows), max(rows), *like.shape[1:]), like.dtype)
                for g, value in enumerate(values):
                    tree[name][column][g, :len(value)] = value
    return encoder, ids, tree, alone


@pytest.mark.parametrize("form", ["ragged", "padded"])
def test_a_suite_splits_the_rows_of_its_graphs(form):
    """Each domain encodes the trees of its graphs, in either form, and the trees supply the states of the call."""
    encoder, ids, tree, alone = suite_of_trees(form)
    batches = encoder.encode(task_ids=ids, inputs={"tree": tree})
    assert set(batches) == set(alone)
    for domain, own in alone.items():
        graphs = graphs_of(batches[domain])
        for (local, view), graph in zip(own, graphs, strict=True):
            assert graphs_of(encoder.encoders[domain].encode(inputs={"tree": view})) == [graph]


def test_a_tree_supplies_the_states_of_its_call():
    task = two_rooms()
    encoder = FlatRelationEncoder(task, spec=changes_of_a_tree())
    words = np.asarray(task.encode([task.initial_state]))
    view = encoding.horizon(task, words, 1, merge=False)
    batch = encoder.encode(inputs={"tree": view})
    nodes = {"offsets": view.node_offsets, "state": view.nodes}
    edges = {"offsets": view.edge_offsets, "src": view.edge_src, "dst": view.edge_dst,
             "actions": {"schema": view.edge_schema, "binding": view.edge_binding}}
    assert_same(encoder.encode(inputs={"tree": {"nodes": nodes, "edges": edges}}), batch)
    assert_same(encoder.encode(words, inputs={"tree.nodes": nodes, "tree.edges": edges}), batch)
    with pytest.raises(ValueError, match="a tree supplies its own states: leave out states"):
        encoder.encode(words, inputs={"tree": view})
    with pytest.raises(TypeError, match="needs the states of its rows"):
        encoder.encode(inputs={"tree.nodes": nodes, "tree.edges": edges})
    with pytest.raises(TypeError, match="a HorizonView for a tree"):
        encoder.encode(inputs={"tree": words})
    with pytest.raises(ValueError, match="has no node"):
        nodes = {"count": np.zeros(1, np.int32), "state": words[None]}
        encoder.encode(inputs={"tree": {"nodes": nodes, "edges": edges}})
