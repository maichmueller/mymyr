"""The colours of mymyr.encoding.wl over host batches: refine and stable against an exact refinement and the documented
formulas (wl_oracle.py), over the batches of every encoder and over random graphs; golden values; what the colours do
not depend on, what ``ignore`` leaves out, the limits, the refusals, frameworks, suites and threads. The classes of
sets of graphs are in test_wl_hierarchy.py."""

import itertools
import random
import re
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest

import encoding_fixtures as fixtures
import mymyr
import wl_oracle
from conftest import ROOT, text_task, walk
from encoding_options import THREE_GOALS
from horizon_support import expand_horizons
from mymyr import encoding, rl
from mymyr._core import _encoding_wl
from mymyr.encoding import wl
from test_encoding_events import declare, events_of
from test_encoding_families import snapshot

BLOCKS = "blocks__probBLOCKS-8-0"
NAMES = (BLOCKS, "gripper__prob05", "logistics00__probLOGISTICS-6-1", "philosophers__p03-phil4", "miconic__s7-4")
HISTORY = {"history": True, "history_actions": True, "history_order": True, "targets": ("history",)}

# the graphs of the random tests: `flag` gives a tuple without entities, the other relations come from object rows
ARENA = """(define (domain arena) (:requirements :strips) (:predicates (on ?x ?y) (flag))
  (:action flip :parameters (?x ?y) :precondition (on ?x ?y) :effect (and (not (on ?x ?y)) (on ?y ?x) (flag))))"""


def front_end():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")


def task_of(domain, problem):
    front_end()
    return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))


def rows(task, steps=5, walks=2, seed=0):
    return np.ascontiguousarray(task.encode(walk(task, steps=steps, walks=walks, seed=seed)))


def expanded(task, states):
    return rl.expand(task, states, np.zeros(len(states), np.int32))


def batch_of(task, options, states=None, **call):
    """An encoder of a task with the options and the batch of a few walked states, with their actions if it has them."""
    encoder = encoding.FlatRelationEncoder(task, **options)
    states = rows(task) if states is None else states
    actions = {"actions": expanded(task, states)} if options.get("include_actions") else {}
    return encoder, encoder.encode(states, **actions, **call)


class Arena:
    """Graphs with any numbers of entities and any tuples, as the batch of a definition."""

    def __init__(self, entities):
        front_end()
        domain = mymyr.Domain.from_string(ARENA)
        problem = "(define (problem p) (:domain arena) (:objects {}) (:init {}) (:goal (and)))"
        self.entities = entities
        self.tasks = [mymyr.Task(domain.instantiate_string(problem.format(" ".join(f"o{i}" for i in range(n)), flag)))
                      for n in range(entities + 1) for flag in ("", "(flag)")]
        self.table = rl.TaskTable(self.tasks)

    def encoder(self, arities, **options):
        spec = encoding.EncodingSpec()
        flag = spec.state.facts("flag", arity=0)
        spec.relation("flag", each=flag, slots=flag.objects)
        for name, arity in arities.items():
            each = spec.input.object_rows(name, arity=arity)
            spec.relation(name, each=each, slots=each.objects)
        return encoding.FlatRelationEncoder(self.table, spec=spec, **options)

    def arguments(self, graphs, arities):
        """The states, task ids and inputs of `graphs`, each (number of entities, whether it has the flag, [(relation,
        entities), ...])."""
        ids = np.array([2 * n + bool(flag) for n, flag, _ in graphs], np.int32)
        states = np.zeros((len(graphs), self.table.words), np.uint64)
        for g, i in enumerate(ids.tolist()):
            words = np.asarray(self.tasks[i].encode([self.tasks[i].initial_state]))[0]
            states[g, : len(words)] = words
        inputs = {}
        for name, arity in arities.items():
            mine = [[args for relation, args in tuples if relation == name] for _, _, tuples in graphs]
            objects = np.zeros((len(graphs), max(map(len, mine), default=0), arity), np.int32)
            for g, args in enumerate(mine):
                if args:
                    objects[g, : len(args)] = args
            inputs[name] = (np.array([len(args) for args in mine], np.int32), objects)
        return states, ids, inputs

    def encode(self, graphs, arities, **options):
        """The batch of `graphs` (``arguments``)."""
        states, ids, inputs = self.arguments(graphs, arities)
        return self.encoder(arities, **options).encode(states, ids, inputs=inputs)


@pytest.fixture(scope="module")
def arena():
    return Arena(6)


def assert_equal(a, b):
    for x, y in zip(a, b, strict=True):
        assert (x is None) == (y is None)
        if x is not None:
            np.testing.assert_array_equal(x, y)


def variants(levels=(1, 2, 3)):
    """The levels with their variants as arguments of the calls: level 1 has one."""
    return [{"k": k, "variant": variant} for k, variant in wl_oracle.STEPS if k in levels]


def every_way(levels=(1, 2, 3)):
    """The levels with their variants and both kinds of neighbours."""
    return [{**how, "neighbors": neighbors} for how in variants(levels) for neighbors in ("multiset", "set")]


def way_id(how):
    return f"{wl_oracle.step_name(how['k'], how['variant'])} {how.get('neighbors', '')}".strip().replace(" ", "-")


def check_colors(batch, levels=(1, 2), *, ignore=(), rounds=4, exact_entities=30):
    """refine and stable of a batch are the documented hash, and their classes those of an exact refinement (at the
    levels above 1 for graphs of up to `exact_entities` entities), for both variants and both kinds of neighbours."""
    graphs = wl_oracle.graphs(batch, ignore)
    largest = max((len(graph.labels) for graph in graphs.graphs), default=0)
    steps = wl_oracle.steps_to(max(levels))
    exact_to = steps if largest <= exact_entities else wl_oracle.steps_to(1)
    for neighbors in ("multiset", "set"):
        hashed = wl_oracle.hashed_steps(graphs, steps, neighbors=neighbors)
        exact = wl_oracle.exact_steps(graphs, exact_to, neighbors=neighbors)
        for i, (k, variant) in enumerate(steps):
            if k not in levels:
                continue
            how = {"variant": variant, "neighbors": neighbors}
            refined, stable = (call(ignore=ignore, **how) for call in (partial(wl.refine, batch, rounds, k),
                                                                       partial(wl.stable, batch, k)))
            assert refined.graph.shape == (rounds + 1, batch.num_graphs) and refined.graph.dtype == np.uint64
            assert refined.entity.shape[0] == refined.tuple.shape[0] == rounds + 1
            assert refined.status == stable.status == 0
            assert_equal(refined[:3], wl_oracle.hashed_refine(graphs, rounds, k, **how))
            assert_equal(stable[:4], hashed[i])
            if (k, variant) not in exact_to:
                continue
            for mine, wanted in zip(refined[:3], wl_oracle.exact_refine(graphs, rounds, k, **how), strict=True):
                assert all(wl_oracle.same_partition(a, b) for a, b in zip(mine, wanted, strict=True))
            assert all(wl_oracle.same_partition(a, b) for a, b in zip(stable[:3], exact[i][:3], strict=True))
            np.testing.assert_array_equal(stable.round, exact[i][3])
    return graphs


# ------------------------------------------------------------------------------------------------ the encoders

CASES = {
    "default": {},
    "relation layout": {"layout": "relation", "goal_derivations": ("plain", "satisfied", "unsatisfied")},
    "arity0": {"nullary": "arity0", "index_dtype": "int64"},
    "virtual nodes": {"predicate_virtual_nodes": True, "layout": "relation"},
    "actions": {"include_actions": True, "targets": ("goal", "action")},
    "open goal nodes": {"nodes": ("object", "goal_unsatisfied"), "targets": ("goal_unsatisfied",),
                        "layout": "relation"},
    "goal nodes in three relations": {"goal_derivations": ("plain", "satisfied", "unsatisfied"),
                                      "targets": ("goal_satisfied",), "nodes": ("object", "goal")},
}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", NAMES)
def test_presets_have_the_documented_and_exact_colors(name, case):
    _, batch = batch_of(text_task(name), CASES[case])
    check_colors(batch, (1,))
    small = encoding.FlatRelationEncoder(text_task(name), **CASES[case])
    states = rows(text_task(name), steps=2, walks=1)
    actions = {"actions": expanded(text_task(name), states)} if "include_actions" in CASES[case] else {}
    check_colors(small.encode(states, **actions), (2,), rounds=2)


def test_level_three_of_a_preset():
    _, batch = batch_of(text_task(BLOCKS), {"include_actions": False}, rows(text_task(BLOCKS), steps=2, walks=1))
    check_colors(batch, (3,), rounds=1)


def test_goals_split_by_the_previous_state():
    """A goal that is newly satisfied has another colour than one that still is, and without the relations of the goals
    the colours are those of an encoding without them."""
    task = text_task(BLOCKS)
    states = rows(task)
    previous = np.roll(states, 1, 0)
    parts = ("added_satisfied", "added_unsatisfied", "kept_satisfied", "kept_unsatisfied")
    options = dict(goal_derivations=parts, targets=("goal",), include_actions=False)
    encoder, batch = batch_of(task, options, states, previous=previous)
    check_colors(batch, (1,))
    still = encoder.encode(states, previous=states)
    added = np.array([name.endswith(("[sat+]", "[sat-]")) for name in encoder.relation_names])
    changed = np.asarray(batch.relation_counts)[:, added].any(1)
    assert changed.any() and not np.asarray(still.relation_counts)[:, added].any()
    np.testing.assert_array_equal(wl.stable(batch).graph != wl.stable(still).graph, changed)
    _, bare = batch_of(task, {**options, "goal_derivations": (), "targets": ()}, states)
    np.testing.assert_array_equal(wl.stable(batch, ignore=("goals",)).graph, wl.stable(bare).graph)


@pytest.mark.parametrize("mode", ["full", "delta", "action"])
def test_horizons(mode):
    task = text_task(BLOCKS)
    view = expand_horizons(task, rows(task, steps=1, walks=1), depth=2, max_children=2)
    batch = encoding.FlatHorizonEncoder(task, horizon_mode=mode).encode(view)
    graphs = check_colors(batch, (1, 2), rounds=2)
    assert any(label[1] == "state" for graph in graphs.graphs for label in graph.labels)
    # the states are there without a tuple that holds them, like the objects
    names = tuple(batch.schema.relation_names)
    check_colors(batch, (1, 2), ignore=names, rounds=1)
    roles = np.asarray(batch.schema.entity_role_names)[np.asarray(batch.entity_role)]
    assert (roles == "state").any()
    np.testing.assert_array_equal(wl.stable(batch, ignore=names).entity != 0, np.isin(roles, ("object", "state")))


def test_transitions():
    task = text_task(BLOCKS)
    states = rows(task, steps=3)
    check_colors(encoding.FlatTransitionEncoder(task).encode(states, actions=expanded(task, states)), rounds=2)


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_histories(layout):
    task = fixtures.task(BLOCKS)
    states, steps = fixtures.history_walk(task, seed=5, steps=(3, 0, 2, 2), with_actions=True)
    encoder = encoding.FlatRelationEncoder(task, layout=layout, **HISTORY)
    batch = encoder.encode(states, history=encoding.history_masks(encoder, steps))
    graphs = check_colors(batch, rounds=2, exact_entities=20)
    ages = {label[2] for graph in graphs.graphs for label in graph.labels if label[1] == "history"}
    assert len(ages) > 1 and all(name == "history_dt" for ((name, _),) in ages)


@pytest.mark.parametrize("name, dtype", [("cs-counters", "float32"), ("cs-drone", "float64")])
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_numeric_states(name, dtype, layout):
    task = mymyr.Task.from_text(ROOT / f"tests/data/numeric_tasks/{name}.txt")
    states = walk(task, steps=4, walks=1)
    encoder = encoding.FlatRelationEncoder(task, layout=layout, numeric_dtype=dtype, include_actions=False)
    batch = encoder.encode(states)
    graphs = check_colors(batch, exact_entities=20)
    values = {value for graph in graphs.graphs for _, value, _ in graph.tuples}
    assert len(values) > 2 and None in values
    check_colors(batch, ignore=("numeric_values",), exact_entities=20)


@pytest.mark.parametrize("layout, index", [("graph", "int32"), ("relation", "int64")])
def test_definitions_with_inputs_and_collections(layout, index):
    front_end()
    from test_encoding_relations import BLOCKS as directory
    from test_encoding_relations import call_inputs, definition, random_rows
    table = rl.TaskTable([mymyr.Task.from_pddl(directory / "domain.pddl", directory / f"{p}.pddl")
                          for p in ("smedium", "probBLOCKS-8-0")])
    spec, handles = definition()
    drawn = random_rows(table, random.Random(3), 12, 5, 4, True)
    batch = encoding.FlatRelationEncoder(table, spec=spec, layout=layout, index_dtype=index).encode(
        [row["state"] for row in drawn], np.array([row["instance"] for row in drawn], np.int32),
        inputs=call_inputs(handles, drawn, 5, 4, True, table.words))
    graphs = check_colors(batch, exact_entities=14)
    fields = {tuple(name for name, _ in label[2]) for graph in graphs.graphs for label in graph.labels}
    assert fields == {(), ("step_act", "step_dt")}
    for ignore in (("step_dt",), ("value:step_act", "triple"), ("step_act", "step_dt")):
        plain = tuple(name.removeprefix("value:") for name in ignore)
        assert_equal(wl.stable(batch, ignore=ignore)[:4], wl_oracle.hashed_stable(wl_oracle.graphs(batch, plain)))


@pytest.mark.parametrize("name", [BLOCKS, "philosophers__p03-phil4"])
def test_definitions_over_predicate_families(name):
    task = text_task(name)
    states = rows(task)
    spec = snapshot(encoding.EncodingSpec.preset(include_actions=False), True)
    encoder = encoding.FlatRelationEncoder(task, spec=spec)
    assert any(relation.startswith("added_") for relation in encoder.relation_names)
    check_colors(encoder.encode(states, inputs={"previous": np.roll(states, 1, axis=0)}), exact_entities=12)


def test_definitions_with_a_target_per_tuple():
    task = fixtures.task(BLOCKS)
    states, steps = fixtures.history_walk(task, seed=2, steps=(2, 0, 3), with_actions=True)
    masks = encoding.history_masks(encoding.FlatRelationEncoder(task, **HISTORY), steps)
    spec = encoding.EncodingSpec()
    declare(spec, 3)
    encoder = encoding.FlatRelationEncoder(task, spec=spec)
    batch = encoder.encode(states, inputs={"events": events_of(masks)})
    graphs = check_colors(batch, exact_entities=20)
    assert {"moment", "event_target"} <= {label[1] for graph in graphs.graphs for label in graph.labels}
    # without the relations of one sign their targets are gone, and the moments stay
    negative = tuple(name for name in encoder.relation_names if name.startswith("seen-"))
    assert_equal(wl.stable(batch, ignore=negative)[:4], wl_oracle.hashed_stable(wl_oracle.graphs(batch, negative)))
    bare = wl.stable(batch, ignore=tuple(encoder.relation_names)).entity
    roles = np.asarray(encoder.schema.entity_role_names)[np.asarray(batch.entity_role)]
    assert ((bare != 0) == (roles != "event_target")).all()


# ------------------------------------------------------------------------------------------------ random graphs

ARITIES = {"e": 2, "f": 2, "g": 3, "p": 1}


def random_graph(rng, entities):
    """A graph with many look-alikes: an entity is in every relation of a cover once at every position, which one round
    cannot see through; some have a path attached that delays the final round, some are random."""
    if rng.random() < 0.6:
        n = rng.randint(2, entities - 2)
        tuples = []
        for relation in rng.choice((("e",), ("e", "f"), ("g",), ("e", "g"), ("e", "e"))):
            columns = [rng.sample(range(n), n) for _ in range(ARITIES[relation])]
            tuples += [(relation, args) for args in zip(*columns)]
        if rng.random() < 0.4:
            path = [0, *range(n, rng.randint(n, entities - 1) + 1)]
            tuples += [("e", pair) for pair in zip(path, path[1:])]
            n += len(path) - 1
        return n, rng.random() < 0.2, tuples
    n = rng.choice((0, 1, 2, 3, 4))
    names = [name for name in ("e", "e", "g", "p") if n for _ in range(rng.randint(0, 3))]
    tuples = [(name, tuple(rng.randrange(n) for _ in range(ARITIES[name]))) for name in names]
    return n, rng.random() < 0.5, tuples + rng.sample(tuples, min(len(tuples), rng.choice((0, 0, 2))))


def ring(*entities):
    return [("e", pair) for pair in zip(entities, (*entities[1:], entities[0]))]


# three layers of three entities, which level 1 sees as wholes; the pairs with both relations tell all nine apart
BRAID = (9, False, [("e", (i, i + 3)) for i in range(6)] +
         [("f", pair) for pair in ((0, 3), (1, 5), (2, 4), (3, 7), (4, 6), (5, 8))])


def corners(odd):
    """The triples of one of (0, 1), (2, 3) and (4, 5) each whose sum is even, or odd."""
    return [(a, b + 2, c + 4) for a, b, c in itertools.product((0, 1), repeat=3) if (a + b + c) % 2 == odd]


# two graphs for each step from the second to the fourth, which are alike up to it and differ there
SEPARATED = {
    (2, "oblivious"): (
        ((2, False, [("e", (0, 0)), ("e", (1, 1))]), (2, False, [("e", (0, 1)), ("e", (1, 0))])),
        ((4, False, [(name, pair) for name in "ef" for pair in ((0, 1), (2, 3))]),
         (4, False, [("e", (0, 1)), ("e", (2, 3)), ("f", (0, 3)), ("f", (2, 1))]))),
    (2, "folklore"): (
        ((6, False, ring(0, 1, 2, 3, 4, 5)), (6, False, ring(0, 1, 2) + ring(3, 4, 5))),),
    (3, "oblivious"): (
        tuple((6, False, [("g", x) for x in corners(0)] + [("g", (b, a, c)) for a, b, c in corners(odd)])
              for odd in (0, 1)),),
}


def test_random_graphs(arena):
    rng = random.Random(0)
    graphs = [random_graph(rng, 6) for _ in range(150)]
    batch = arena.encode(graphs, ARITIES)
    what = check_colors(batch, (1, 2), rounds=5)
    small = [graph for graph in graphs if graph[0] <= 4][:60]
    check_colors(arena.encode(small, ARITIES), (3,), rounds=3)
    assert {len(graph.labels) for graph in what.graphs} == set(range(7))


@pytest.mark.parametrize("step", SEPARATED, ids=lambda step: "-".join(map(str, step)))
def test_the_graphs_that_a_step_is_the_first_to_tell_apart(arena, step):
    for pair in SEPARATED[step]:
        batch = arena.encode(pair, ARITIES)
        check_colors(batch, (1, 2, 3), rounds=2)
        for how in every_way():
            a, b = wl.stable(batch, **how).graph
            assert (a != b) == (wl_oracle.STEPS.index((how["k"], how["variant"])) >= wl_oracle.STEPS.index(step))


@pytest.mark.parametrize("entities", [63, 64, 65, 130])
def test_level_two_of_large_graphs(entities):
    """One cycle and two of them, of more entities than the fold of a round takes at a time."""
    problem = "(define (problem p) (:domain d) (:objects {}) (:init {}) (:goal (on o0 o1)))"
    objects = " ".join(f"o{i}" for i in range(entities))
    batches = []
    for lengths in ((entities,), (entities // 2, entities - entities // 2)):
        first = np.cumsum((0, *lengths))
        on = " ".join(f"(on o{a + i} o{a + (i + 1) % n})" for a, n in zip(first, lengths) for i in range(n))
        task = task_of(FLIP, problem.format(objects, on))
        spec = encoding.EncodingSpec()
        facts = spec.state.facts("on", arity=2)
        spec.relation("on", each=facts, slots=facts.objects)
        batch = encoding.FlatRelationEncoder(task, spec=spec).encode([task.initial_state])
        graphs = check_colors(batch, (2,), rounds=2)
        # the entities of a cycle are one up to names: folklore has a class for every length, oblivious one for all
        for variant, classes in (("folklore", np.repeat(lengths, lengths)), ("oblivious", np.ones(entities))):
            for colors in wl.stable(batch, 2, variant=variant)[1:3]:
                assert wl_oracle.same_partition(colors, classes)
            if entities <= 65:
                refined, exact = (call(graph, 1, 2, variant=variant) for call, graph in (
                    (wl.refine, batch), (wl_oracle.exact_refine, graphs)))
                for mine, wanted in zip(refined[:3], exact, strict=True):
                    assert all(wl_oracle.same_partition(a, b) for a, b in zip(mine, wanted, strict=True))
        batches.append(batch)
    for how in every_way((1, 2)):
        one, two = (wl.stable(batch, **how).graph[0] for batch in batches)
        assert (one != two) == (how["k"] == 2 and how["variant"] == "folklore")


@pytest.mark.parametrize("how", every_way(), ids=way_id)
def test_stable_colors_are_those_of_any_number_of_rounds(arena, how):
    """Two graphs, and two entities or tuples in their graphs, have one stable colour iff no number of rounds from the
    labels tells them apart."""
    k = how["k"]
    rng = random.Random(k)
    graphs = [random_graph(rng, 6 if k < 3 else 5) for _ in range(300 if k < 3 else 150)]
    batch = arena.encode(graphs, ARITIES)
    refined, stable = wl.refine(batch, 9, **how), wl.stable(batch, **how)
    # the classes of the rounds have become final before the last one
    assert wl_oracle.same_partition(refined.graph[-2], refined.graph[-1])
    assert wl_oracle.same_partition(stable.graph, refined.graph[-1])
    assert 1 < len(np.unique(stable.graph)) < len(graphs)
    for mine, last, graph in ((stable.entity, refined.entity[-1], encoding.entity_graph(batch)),
                              (stable.tuple, refined.tuple[-1], encoding.tuple_graph(batch))):
        wanted = wl_oracle.Numbers()
        assert wl_oracle.same_partition(mine, [wanted(*x) for x in zip(refined.graph[-1][graph].tolist(),
                                                                       last.tolist(), strict=True)])
    if k == 1:
        for g, s in enumerate(stable.round.tolist()):
            own = refined.entity[:, np.asarray(encoding.entity_graph(batch)) == g]
            classes = [len(np.unique(row)) for row in own]
            assert classes[s] == classes[-1] and (s == 0 or classes[s - 1] < classes[s])


@pytest.mark.parametrize("how", every_way(), ids=way_id)
def test_equal_colors_of_graphs_that_are_equal_up_to_names(arena, how):
    rng = random.Random(7)
    graphs, copies = [random_graph(rng, 6) for _ in range(120)], []
    for n, flag, tuples in graphs:
        name = rng.sample(range(n), n)
        moved = [(relation, tuple(name[x] for x in args)) for relation, args in tuples]
        copies.append((n, flag, rng.sample(moved, len(moved))))
    a, b = (wl.stable(arena.encode(x, ARITIES), **how) for x in (graphs, copies))
    np.testing.assert_array_equal(a.graph, b.graph)
    np.testing.assert_array_equal(np.sort(a.entity), np.sort(b.entity))
    # a class of settled graphs is one graph; whether two graphs are one is found by trying every permutation
    batch = arena.encode(graphs, ARITIES)
    exact, number = wl_oracle.graphs(batch).graphs, wl_oracle.Numbers()
    steps, sets = wl_oracle.steps_to(how["k"], how["variant"]), how["neighbors"] == "set"
    settled = [wl_oracle.exact_steps_of(graph, steps, number, neighbors=how["neighbors"])[-1].settled
               for graph in exact]
    same = [(i, j) for i, j in itertools.combinations(range(len(graphs)), 2) if a.graph[i] == a.graph[j]]
    assert same and any(settled) and not all(settled)
    if sets:  # which do not see how often a tuple is there
        exact = [graph._replace(tuples=list(dict.fromkeys(graph.tuples))) for graph in exact]
    for i, j in same:
        assert settled[i] == settled[j]
        if settled[i]:
            assert wl_oracle.isomorphic(exact[i], exact[j])


# ------------------------------------------------------------------------------------------------ the steps


@pytest.mark.parametrize("neighbors", ["multiset", "set"])
def test_each_step_refines_the_one_before(arena, neighbors):
    """The stable colours of graphs, entities and tuples from step to step, and the rounds of folklore those of the
    oblivious variant, row by row."""
    rng = random.Random(21)
    apart = [graph for pairs in SEPARATED.values() for pair in pairs for graph in pair]
    batch = arena.encode([random_graph(rng, 5) for _ in range(250)] + apart, ARITIES)
    stable = [wl.stable(batch, neighbors=neighbors, **how) for how in variants()]
    for coarse, fine in itertools.pairwise(stable):
        for a, b in zip(fine[:3], coarse[:3], strict=True):
            assert wl_oracle.refines(a, b)
    counts = [len(np.unique(x.graph)) for x in stable]
    assert counts[0] < counts[1] < counts[2] < counts[3] == counts[4]
    for k in (2, 3):
        fine, coarse = (wl.refine(batch, 4, k, variant=v, neighbors=neighbors) for v in ("folklore", "oblivious"))
        for a, b in zip(fine[:3], coarse[:3], strict=True):
            assert all(wl_oracle.refines(x, y) for x, y in zip(a, b, strict=True))
            assert (a[0] == b[0]).all() and (a[1:] != b[1:]).any()


def test_the_first_level_has_one_variant(arena):
    rng = random.Random(22)
    batch = arena.encode([random_graph(rng, 6) for _ in range(80)], ARITIES)
    for neighbors in ("multiset", "set"):
        for call in (partial(wl.refine, batch, 3), partial(wl.stable, batch)):
            assert_equal(*(call(variant=variant, neighbors=neighbors) for variant in ("folklore", "oblivious")))


def alike(fine, coarse):
    """Whether two results have the same classes of graphs and of entities."""
    return all(wl_oracle.same_partition(a, b) for a, b in zip(fine[:2], coarse[:2], strict=True))


def test_the_second_oblivious_step_adds_nothing_where_tuples_meet_once(arena):
    """It is the first level where no tuple holds an entity twice and any two share at most one, over multisets. Over
    sets it also sees how many pairs have a tuple."""
    rng, graphs = random.Random(23), [*SEPARATED[2, "folklore"][0]]
    while len(graphs) < 250:
        n, held, tuples = rng.randint(3, 6), [], []
        for _ in range(rng.randint(1, 12)):
            relation = rng.choice("efgp")
            args = rng.sample(range(n), ARITIES[relation])
            if len(args) == 1 or all(len(held_by & set(args)) <= 1 for held_by in held):
                held += [set(args)] if len(args) > 1 else []
                tuples.append((relation, tuple(args)))
        graphs.append((n, False, tuples))
    batch = arena.encode(graphs, ARITIES)
    first, oblivious = (wl.stable(batch, **how) for how in variants()[:2])
    assert alike(oblivious, first) and 50 < len(np.unique(first.graph)) < 250
    assert not alike(wl.stable(batch, 2), first)
    # six entities that each are in a relation at both places, with two other ones or with four
    cycle = ring(0, 1, 2, 3, 4, 5)
    batch = arena.encode([(6, False, cycle), (6, False, cycle + [("e", (i, (i + 2) % 6)) for i in range(6)])], ARITIES)
    one, two = (wl.stable(batch, **how).graph for how in every_way()[1:4:2])
    assert one[0] == one[1] and two[0] != two[1]


def test_the_second_oblivious_step_is_the_first_level_over_conjunctions(arena):
    """For relations of up to two places and multisets: a relation for every combination of facts that hold for an
    ordered pair, and one for each that hold for one entity, make the first level see the same."""
    rng, graphs = random.Random(24), [graph for step in ((2, "oblivious"), (2, "folklore"))
                                      for pair in SEPARATED[step] for graph in pair]
    while len(graphs) < 250:
        graph = random_graph(rng, 5)
        if all(len(args) <= 2 for _, args in graph[2]):
            graphs.append(graph)
    joined, arities = [], {}
    for n, flag, tuples in graphs:
        facts = {}
        for relation, args in tuples:
            facts.setdefault(args, []).append(relation)
            if len(set(args)) == 2:
                facts.setdefault(args[::-1], []).append(f"{relation} backwards")
            elif len(args) == 2:
                facts.setdefault(args[:1], []).append(f"{relation} twice")
        out = []
        for args, names in facts.items():
            if len(args) == len(set(args)):
                name = f"{len(args)}: {' and '.join(sorted(names))}"
                arities[name] = len(args)
                out.append((name, args))
        joined.append((n, flag, out))
    numbers = {name: f"r{i}" for i, name in enumerate(arities)}
    batch = arena.encode([(n, flag, [(numbers[name], args) for name, args in tuples]) for n, flag, tuples in joined],
                         {numbers[name]: arity for name, arity in arities.items()})
    plain = arena.encode(graphs, ARITIES)
    assert alike(wl.stable(plain, 2, variant="oblivious"), wl.stable(batch))
    assert not alike(wl.stable(plain), wl.stable(batch))


@pytest.mark.parametrize("neighbors", ["multiset", "set"])
def test_the_third_oblivious_step_adds_nothing_without_facts_about_three_entities(arena, neighbors):
    """It is the second folklore step there. Over multisets it is also with such facts, of which no two are about the
    same three entities."""
    rng, graphs = random.Random(25), [*SEPARATED[2, "folklore"][0]]
    while len(graphs) < 200:
        n, flag, tuples = random_graph(rng, 5)
        wide = [set(args) for _, args in tuples if len(set(args)) > 2]
        if not wide or neighbors == "multiset" and len(set(map(frozenset, wide))) == len(wide):
            graphs.append((n, flag, tuples))
    if neighbors == "multiset":
        assert sum(any(len(set(args)) > 2 for _, args in tuples) for _, _, tuples in graphs) > 5
    batch = arena.encode(graphs, ARITIES)
    before, folklore, oblivious = (wl.stable(batch, neighbors=neighbors, **how) for how in variants()[1:4])
    assert alike(oblivious, folklore) and not alike(oblivious, before)


# ------------------------------------------------------------------------------------------------ golden values

FLIP = """(define (domain d) (:requirements :strips) (:predicates (on ?x ?y))
  (:action flip :parameters (?x ?y) :precondition (on ?x ?y) :effect (and (not (on ?x ?y)) (on ?y ?x))))"""


def pair_batch(init, objects="a b"):
    task = task_of(FLIP, f"(define (problem p) (:domain d) (:objects {objects}) (:init {init}) (:goal (on b a)))")
    spec = encoding.EncodingSpec()
    on = spec.state.facts("on", arity=2)
    spec.relation("on", each=on, slots=on.objects)
    return encoding.FlatRelationEncoder(task, spec=spec).encode([task.initial_state])


# by the facts and the kinds of neighbours: the colours of the graph, the entities and the tuples, equal ones in a row
# once, after a number of rounds (refine) or at the end (stable)
GOLDEN = {
    ("(on a b)", "multiset set"): """
        refine 1 0            c6302bfaefa08879 564239df43e7de64 3a9c28c5ab9e8a5c
        refine 1 1            61ae2e54d83a4091 336d4d940a123d50 0d28586e4ff78d2d b879b51f2e848088
        refine 2 oblivious 0  5f55b67483bf6ee0 f45d96e52205f81c 410c1e1c45298b52
        refine 2 oblivious 1  b62583f734eb7538 9b1dabf47c549c29 39a667ea5409edb7 2fcd994c3ab3d165
        refine 2 0            5f55b67483bf6ee0 f45d96e52205f81c 410c1e1c45298b52
        refine 2 1            3daca7d9eb34dc13 95707265cec131ad 73321e2b31a4324e 0cdad97b7b2362e5
        refine 3 oblivious 0  3299370c38625a91 c377b043e2024a51 63dbbeb4b6e848ac
        refine 3 oblivious 1  907e1ff38a55d848 63491277b8ee72fc 5c01d955c813a00d 244e5a81ce3865cd
        refine 3 0            3299370c38625a91 c377b043e2024a51 63dbbeb4b6e848ac
        refine 3 1            91673c10d41c20c6 f5d71659f3a04148 f478b875972c50c4 339d52de62ab2daf
        stable 1              be624de0fabce9b7 0e375b3b65046df7 ac8986f685db93b2 2fd7378f622e416b
        stable 2 oblivious    824ac9663a4ef495 11f81437ddc9aa6d 6937fae16785e234 395c0d48b0139b2f
        stable 2              5a0ccae5bb4b62bf 42fc6fc87def9cb1 42ee51d9d1a1cf05 9e9d2b954af59e66
        stable 3 oblivious    2935aeb7a6ab0dd1 634337cc9c958147 58b2d1c18c3fdf1a 83921b90a8a445be
        stable 3              5b5bf7242765f3b0 10f99b0582de2f5b d8ae17623e390c2a 858ec39ff885fc37""",
    ("(on a b) (on b a)", "multiset set"): """
        refine 2 oblivious 0  5f55b67483bf6ee0 f45d96e52205f81c 410c1e1c45298b52
        refine 2 oblivious 1  e0590764a1df04a7 fe19fd876cf0b299 8ddc6919b2cf192a
        refine 2 0            5f55b67483bf6ee0 f45d96e52205f81c 410c1e1c45298b52
        refine 2 1            db07614f96b9d517 562557ef2f4800c5 f31041bbf935b33a
        refine 3 oblivious 0  3299370c38625a91 c377b043e2024a51 63dbbeb4b6e848ac
        refine 3 oblivious 1  d51c568c4d00c953 da8ea97b84ef89d3 ac95f4f4e37572e0
        refine 3 0            3299370c38625a91 c377b043e2024a51 63dbbeb4b6e848ac
        refine 3 1            ff3ec124267ddbf7 ec168c4e6134776b f4498b6f57a10ee0
        stable 1              b769c5c938a28838 7fd16a3e7fa68187 20ec116588de6a83
        stable 2 oblivious    498a431c20c9138b 7229aef0c173d71f 3479687ddee4b0b7
        stable 2              28595781c902d8e2 3360553918481483 7926d9b982b3e494
        stable 3 oblivious    91c5778acef5bd41 42c5c96c59a14fc6 a1e060e9faee1272
        stable 3              0d25d877c5966337 343cfb76550e814a bb5ce25c4f6bee8e""",
    ("(on a b) (on a c)", "multiset"): """
        refine 2 oblivious 0  dc3e796b4aaeb480 f45d96e52205f81c 410c1e1c45298b52
        refine 2 oblivious 1  9e0998784d28d981 56cf189075c6d383 0b7aa1bbad7889a9 0f1fab3f9559a73a
        refine 2 0            dc3e796b4aaeb480 f45d96e52205f81c 410c1e1c45298b52
        refine 2 1            9c767d2692f8473f 923515fd58fe3625 13dc9968391ecc4f 58945c2b0145829c
        refine 3 oblivious 0  66a05c36411878e8 c377b043e2024a51 63dbbeb4b6e848ac
        refine 3 oblivious 1  bc99bf7d5fc38271 75a8b861d5d5054a 081dd26d95e38408 caecc24ebc7cd1e5
        refine 3 0            66a05c36411878e8 c377b043e2024a51 63dbbeb4b6e848ac
        refine 3 1            af44effd57b78ab2 b4702f8a02c8310d 4523e4cb28722ae1 035f2d254436f53d
        stable 1              8573fd8c2482fce8 8d47670b68814e9e 078e07622a584b8f 5c152989f839f675
        stable 2 oblivious    b96b44b31e1c8abf 76a88643144f5ddb 912e46101bcf3120 a514ff9ec559e550
        stable 2              7a54806948734a00 1d79896921cf6b68 f8e738c78a303bfa 69847eb41f691843
        stable 3 oblivious    33371a18c351dd1e e705482d3233ac45 51f0b8a3875ffbfd 152fde287dc35eae
        stable 3              bfbdb7811f76162e 8c955e7f846a0cc2 0e5bc210ee90b749 4e67dcbcc21e38f1""",
    ("(on a b) (on a c)", "set"): """
        refine 2 oblivious 1  98cc9355bd976d3e 9b1dabf47c549c29 39a667ea5409edb7 2fcd994c3ab3d165
        refine 2 1            bb623cb3a4647f34 95707265cec131ad 73321e2b31a4324e 0c83d7937f3e084c
        refine 3 oblivious 1  3da4d1b944bf5912 63491277b8ee72fc 5c01d955c813a00d 9526fc772c889c1e
        refine 3 1            2c45edebc0ea795d f5d71659f3a04148 f478b875972c50c4 964f56adc7dc79d5
        stable 1              48e88daea14f0017 c3bca12344711afd 0083785ce1d42a16 c81fdca477eeabd3
        stable 2 oblivious    f9a8781af5c88d4b 36b4b43d48f9074c d9ee339de0278b2a 34c3f4a66ad422ab
        stable 2              26d830dc4402ca4d 3ad90cc9b72d087a 934809155fc28482 21306f07f58a4388
        stable 3 oblivious    aae20f1348e398bd dbf43b14a46ee797 9d994abcf08118eb 8e32e830c6d0caf3
        stable 3              df9bb6f0b4fa2233 31074d67ca05a6c1 0a69f26155b639e1 44f5d9218fc5693d""",
}


def text_of(*arrays):
    return [f"{c:016x}" for array in arrays for c in np.ravel(array).tolist()]


@pytest.mark.parametrize("init, kinds", GOLDEN)
def test_golden_colors(init, kinds):
    """Version 1 of the hash: these numbers change only with ``wl.HASH_VERSION``."""
    assert wl.HASH_VERSION == 1
    batch = pair_batch(init, "a b c" if " c)" in init else "a b")
    for line in GOLDEN[init, kinds].strip().splitlines():
        call, k, variant, row, wanted = re.fullmatch(r" *(refine|stable) (\d)( oblivious)?( \d)? +(.*)", line).groups()
        for neighbors in kinds.split():
            how = {"k": int(k), "variant": (variant or "folklore").strip(), "neighbors": neighbors}
            if call == "refine":
                colors = [x[int(row)] for x in wl.refine(batch, 1, **how)[:3]]
            else:
                colors = wl.stable(batch, **how)
                assert colors.round.tolist() == [int(k == "1" and "(on b a)" not in init)]
            assert [x for x, _ in itertools.groupby(text_of(*colors[:3]))] == wanted.split(), line


LEVELS = """(define (domain n) (:requirements :strips :numeric-fluents) (:predicates (on ?x ?y)) (:functions (level ?x))
  (:action flip :parameters (?x ?y) :precondition (on ?x ?y)
   :effect (and (not (on ?x ?y)) (increase (level ?x) 1))))"""


def field_batch(task):
    """Two objects, and an entity of a collection with a field."""
    spec = encoding.EncodingSpec()
    trace = spec.input.sequence("trace", keep_last=2)
    step = spec.entities("step", each=trace, ref=trace.source_index, fields={"dt": trace.field("dt")})
    spec.relation("item", each=trace, slots=step[trace.item])
    inputs = {"trace": {"count": np.array([1], np.int32), "dt": np.array([[-3]], np.int32)}}
    return encoding.FlatRelationEncoder(task, spec=spec).encode([task.initial_state], inputs=inputs)


def test_golden_colors_of_values():
    """The value of a tuple and the field of an entity of a collection."""
    task = task_of(LEVELS, "(define (problem p) (:domain n) (:objects a b) "
                           "(:init (on a b) (= (level a) 2.5) (= (level b) 0)) (:goal (on b a)))")
    batch = encoding.FlatRelationEncoder(task, include_actions=False, goal_derivations=()).encode([task.initial_state])
    names = np.asarray(batch.schema.relation_names)
    for k, i, wanted in (
        (1, 0, "c6302bfaefa08879 564239df43e7de64 564239df43e7de64 b0a9df6e07fc3a74 17c9f7b0cfdc8166"),
        (1, 1, "f0bd9b843018d777 91ccb645883b542c 8fff211f1a654793 8e4b9bb2d13f4229 333001bf3e14e42c"),
        (2, 1, "91098a9646e71c28 6784b3f7a316d2b0 42206b6f9556df96 7dd586ecd35ccaad 49c3cb5832fc7175"),
    ):
        refined = wl.refine(batch, 1, k)
        level = refined.tuple[i][names[encoding.tuple_relation(batch)] == "[num]level"]
        assert text_of(refined.graph[i], refined.entity[i], level) == wanted.split()
    batch = field_batch(task)
    for k, i, wanted in (
        (1, 0, "fe2be7aeb2d131ae 564239df43e7de64 564239df43e7de64 dd5f4cfa580f6aad e16796836455e3f4"),
        (1, 1, "77cda2ae114d0c95 3a14c87e3b9ecf71 3a14c87e3b9ecf71 cace61a90f822a73 2ee1dc4eceefe99e"),
        (2, 1, "ba7fe55799954ea9 50f8e015fc643793 50f8e015fc643793 91e6a7e6f4b53c0f 68f87525f8f38efa"),
    ):
        refined = wl.refine(batch, 1, k)
        assert text_of(refined.graph[i], refined.entity[i], refined.tuple[i]) == wanted.split()


CONSTANTS = """(define (domain c) (:requirements :strips) (:constants left right) (:predicates (at ?x))
  (:action go :parameters () :precondition (at left) :effect (and (at right) (not (at left)))))"""


ROADS = """(define (domain r) (:requirements :strips) (:predicates (road ?x ?y) (at ?x))
  (:action go :parameters (?x ?y) :precondition (and (at ?x) (road ?x ?y)) :effect (and (at ?y) (not (at ?x)))))"""


def golden_batches(arena):
    """Batches of one graph that no level settles, with every part that a colour is made of."""
    options = {"include_actions": False, "goal_derivations": ()}
    levels, constants, roads = (task_of(domain, f"(define (problem p) (:domain {name}) (:objects {objects}) (:init "
                                                f"{init}) (:goal (and)))") for domain, name, objects, init in (
        (LEVELS, "n", "a b", "(on a b) (on b a) (= (level a) 2.5) (= (level b) 2.5)"),
        (CONSTANTS, "c", "a b", "(at left)"),
        (ROADS, "r", "a b c d", "(at a) (at b) (road a b) (road b a) (road c d)")))
    parity = SEPARATED[3, "oblivious"][0]
    return {
        "numbers": encoding.FlatRelationEncoder(levels, **options).encode([levels.initial_state]),
        "a field": field_batch(levels),
        "constants": encoding.SimpleEncoder(constants, constant_labels=True, **options).encode(
            [constants.initial_state]),
        "shared statics": encoding.FlatRelationEncoder(roads, statics="shared", **options).encode(
            [roads.initial_state]),
        "a flag": arena.encode([(2, True, [("e", (0, 1)), ("e", (1, 0))])], ARITIES),
        "the same triples": arena.encode(parity[:1], ARITIES),
        "other triples": arena.encode(parity[1:], ARITIES),
    }


# the stable colours of the graph at every step
GOLDEN_STEPS = {
    ("numbers", "multiset"):
        "c672443fc8fe4529 8b8bf4cea8b72048 3fd77257e2b13d38 39160e1cca075a10 4cdf4db16ae808e0",
    ("numbers", "set"):
        "c672443fc8fe4529 8b8bf4cea8b72048 3fd77257e2b13d38 39160e1cca075a10 4cdf4db16ae808e0",
    ("a field", "multiset"):
        "083808fb829711cf d7f979b14a208c4d 2bcca7a9e8015f3c 3728809edb0987c9 e471e7bf296d98e0",
    ("a field", "set"):
        "083808fb829711cf 1a009390df583c88 1fa6d201f0ce7502 dfbfde8dbb276fc1 75606fe4d2621fce",
    ("constants", "multiset"):
        "5482e0eaec175ee4 81bef2fe1a0f2b7a 8ea60e83ec086acd e64ced66036fd13c 7d0e112238921761",
    ("constants", "set"):
        "5482e0eaec175ee4 72e45d054f290fbc e016b722a62bdaf3 d474b57df7375a79 37d597d958d9f6de",
    ("shared statics", "multiset"):
        "0417e9820721398e ddc47cedae4498ff df3130854c78c771 6d0c33a9cb67349b c0eb442819b1e5cf",
    ("shared statics", "set"):
        "0417e9820721398e c28b3d141fffb202 2cc6f6a84e8e914a 8f117dfa27890a97 81e348c6f8a6e14d",
    ("a flag", "multiset"):
        "93589a6b1630fcb7 4ddfdeb6a8600a3c 86f6a3e7d24f4c75 5a86ef0dccdd4fc2 140263c9431b01bb",
    ("a flag", "set"):
        "93589a6b1630fcb7 4ddfdeb6a8600a3c 86f6a3e7d24f4c75 5a86ef0dccdd4fc2 140263c9431b01bb",
    ("the same triples", "multiset"):
        "8e2f6207e0005239 e6952734bb00eb8e dfd284195e7e28c2 a1f2ec7fd0621abd ac0f52b55374ca26",
    ("the same triples", "set"):
        "7f1efdc5516eda00 9e77747dae9240c7 712307c3eb9bfdad 5964709fb599740b c54ba8917d9a4fff",
    ("other triples", "multiset"):
        "8e2f6207e0005239 e6952734bb00eb8e dfd284195e7e28c2 20e36b23d5dba9db 42d4caaf3cb76a1e",
    ("other triples", "set"):
        "7f1efdc5516eda00 9e77747dae9240c7 712307c3eb9bfdad 2b0a9a7d974f7d80 3e3d5322152a49fb",
}


def test_golden_colors_of_every_step(arena):
    batches = golden_batches(arena)
    assert {(name, neighbors) for name in batches for neighbors in ("multiset", "set")} == set(GOLDEN_STEPS)
    for (name, neighbors), wanted in GOLDEN_STEPS.items():
        stable = [wl.stable(batches[name], neighbors=neighbors, **how) for how in variants()]
        assert text_of(*(x.graph for x in stable)) == wanted.split(), (name, neighbors)
        rounds = [1, 0, 0, 0, 0] if name == "shared statics" else [1, 1, 0, 1, 0] if "triples" in name else [0] * 5
        assert [int(x.round[0]) for x in stable] == rounds
        assert len(np.unique(stable[-1].entity)) < len(stable[-1].entity)


# ------------------------------------------------------------------------------------------------ independence


@pytest.mark.parametrize("how", every_way((1, 2)), ids=way_id)
@pytest.mark.parametrize("name", [BLOCKS, "philosophers__p03-phil4"])
def test_colors_do_not_depend_on_how_a_batch_is_stored(name, how):
    task = text_task(name)
    states = rows(task)
    options = {"include_actions": False, "goal_derivations": ()}
    reference = encoding.FlatRelationEncoder(task, **options)
    batch = reference.encode(states)
    wanted, first = wl.stable(batch, **how), wl.refine(batch, 3, **how)
    for more in ({"layout": "relation"}, {"index_dtype": "int64"}, {"emit_counts": False}, {"entity_arrays": "auto"},
                 {"layout": "relation", "index_dtype": "int64", "entity_arrays": "auto", "emit_counts": False}):
        other = encoding.FlatRelationEncoder(task, **options, **more).encode(states)
        for a, b in ((wanted, wl.stable(other, **how)), (first, wl.refine(other, 3, **how))):
            np.testing.assert_array_equal(a.graph, b.graph)
            np.testing.assert_array_equal(a.entity, b.entity)
            np.testing.assert_array_equal(np.sort(a.tuple), np.sort(b.tuple))
    # the graphs in another order, some of them, and in parts
    order = np.random.default_rng(0).permutation(len(states))
    np.testing.assert_array_equal(wl.stable(reference.encode(states[order]), **how).graph, wanted.graph[order])
    np.testing.assert_array_equal(wl.stable(reference.encode(states[3:7]), **how).graph, wanted.graph[3:7])
    tuples = np.asarray(encoding.tuple_graph(batch))
    part = wl.stable(reference.encode(states[3:7]), **how)
    np.testing.assert_array_equal(part.tuple, wanted.tuple[(tuples >= 3) & (tuples < 7)])


@pytest.mark.parametrize("how", every_way((1, 2)), ids=way_id)
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_unused_capacity_has_no_color(layout, how):
    task = text_task(BLOCKS)
    states = rows(task)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False, layout=layout)
    batch = encoder.encode(states)
    E = int(batch.entity_offsets[-1])
    roomy = encoder.encode(states, capacities={"graphs": len(states) + 3, "entities": E + 5, "targets": 0,
                                               "args": int(batch.relation_arg_offsets[-1]) + 9})
    assert len(roomy.entity_role) == E + 5
    for a, b in ((wl.refine(batch, 2, **how), wl.refine(roomy, 2, **how)),
                 (wl.stable(batch, **how), wl.stable(roomy, **how))):
        np.testing.assert_array_equal(a.graph, b.graph)
        np.testing.assert_array_equal(a.tuple, b.tuple)
        assert a.entity.shape[-1] == E and b.entity.shape[-1] == E + 5
        np.testing.assert_array_equal(a.entity, b.entity[..., :E])
        assert not b.entity[..., E:].any()
    # the hierarchy reads the items alone
    assert wl.hierarchy(roomy, **how).steps == wl.hierarchy(batch, **how).steps


@pytest.mark.parametrize("neighbors", ["multiset", "set"])
@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("options", [{}, {"predicate_virtual_nodes": True, "nullary": "arity0"}])
def test_shared_statics_have_the_colors_of_repeated_ones(options, layout, neighbors):
    task = text_task("miconic__s7-4")
    states = rows(task, steps=3)
    repeated, shared = (encoding.FlatRelationEncoder(task, statics=statics, layout=layout, include_actions=False,
                                                     **options) for statics in ("repeat", "shared"))
    a, b = repeated.encode(states), shared.encode(states)
    lanes = np.asarray([lane == "static" for lane in repeated.schema.relation_lanes])
    kept = ~lanes[np.asarray(encoding.tuple_relation(a))]
    assert not kept.all()
    for how in variants((1, 2)):
        how["neighbors"] = neighbors
        for x, y in ((wl.refine(a, 3, **how), wl.refine(b, 3, **how)), (wl.stable(a, **how), wl.stable(b, **how))):
            np.testing.assert_array_equal(x.graph, y.graph)
            np.testing.assert_array_equal(x.entity, y.entity)
            np.testing.assert_array_equal(x.tuple[..., kept], y.tuple)
    without = [wl.stable(batch, ignore=("static",), neighbors=neighbors).graph for batch in (a, b)]
    np.testing.assert_array_equal(*without)
    assert (without[0] != wl.stable(a, neighbors=neighbors).graph).all()


def test_shared_statics_of_several_instances():
    tasks = [text_task(name) for name in ("miconic__s7-4", "miconic__s7-4")]
    table = rl.TaskTable(tasks)
    states = np.concatenate([rows(task, steps=3, walks=1, seed=i) for i, task in enumerate(tasks)])
    ids = np.repeat(np.arange(2, dtype=np.int32), len(states) // 2)
    order = np.random.default_rng(1).permutation(len(ids))
    encoders = (encoding.FlatRelationEncoder(table, statics=statics, include_actions=False)
                for statics in ("repeat", "shared"))
    a, b = (encoder.encode(states[order], ids[order]) for encoder in encoders)
    for how in every_way((1, 2)):
        np.testing.assert_array_equal(wl.stable(a, **how).entity, wl.stable(b, **how).entity)
        np.testing.assert_array_equal(wl.stable(a, **how).graph, wl.stable(b, **how).graph)


@pytest.mark.parametrize("spare", [None, 0, 1, 6])
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_every_graph_has_the_shared_statics_of_its_instance(layout, spare):
    """Instances with other static facts, in any order, some of them absent, and with room for more of them."""
    front_end()
    domain = mymyr.Domain.from_string((ROOT / "tests/data/ipc/ferry-ipc/train/domain.pddl").read_text())
    tasks = []
    for cars, places in ((1, 2), (2, 1), (2, 2), (3, 1), (1, 3), (2, 3)):
        c, l = (" ".join(f"{kind}{i}" for i in range(n)) for kind, n in (("c", cars), ("l", places)))
        tasks.append(mymyr.Task(domain.instantiate_string(
            f"(define (problem p) (:domain ferry) (:objects {c} - car {l} - location) (:init (empty-ferry) "
            "(at-ferry l0) " + " ".join(f"(at {car} l0)" for car in c.split()) + ") (:goal (at c0 l0)))")))
    table = rl.TaskTable(tasks)
    ids = np.array([4, 1, 5, 1, 4, 0, 5], np.int32)
    states = np.zeros((len(ids), table.words), np.uint64)
    for g, i in enumerate(ids.tolist()):
        words = np.asarray(tasks[i].encode([tasks[i].initial_state]))[0]
        states[g, : len(words)] = words
    repeated, shared = (encoding.FlatRelationEncoder(table, statics=statics, layout=layout, include_actions=False)
                        for statics in ("repeat", "shared"))
    a, b = repeated.encode(states, ids), shared.encode(states, ids)
    if spare is not None:
        room = {"graphs": len(ids), "entities": len(b.entity_role), "args": len(b.relation_args),
                "static_instances": len(b.static_task_ids) + spare, "static_args": len(b.static_args) + 7 * spare}
        b = shared.encode(states, ids, capacities=room)
        assert len(b.static_task_ids) == 4 + spare and not b.sizes["overflow"]
    static = wl.stable(a).graph != wl.stable(a, ignore=("static",)).graph
    assert static.all() and len(np.unique(wl.stable(a, ignore=("fluent", "goals")).graph)) == 4
    for how in every_way((1, 2)):
        x, y = wl.stable(a, **how), wl.stable(b, **how)
        np.testing.assert_array_equal(x.graph, y.graph)
        np.testing.assert_array_equal(x.entity, y.entity)


@pytest.mark.parametrize("nullary", ["auxiliary", "arity0"])
def test_the_simple_graph_holds_the_same_graphs(nullary):
    """A batch without relation arrays has the colours of the relation arrays: its tuples are the nodes behind the
    entities, in the order of the nodes."""
    task = text_task("logistics00__probLOGISTICS-6-1")
    states = rows(task, steps=3)
    options = {"nullary": nullary, "include_actions": True, "targets": ("goal", "action")}
    actions = expanded(task, states)
    simple = encoding.SimpleEncoder(task, **options).encode(states, actions=actions)
    both = encoding.FlatRelationEncoder(task, outputs=("relations", "simple"), **options).encode(states,
                                                                                                 actions=actions)
    assert "relation_args" not in simple.as_dict()
    for how in every_way((1, 2)):
        for a, b in ((wl.refine(both, 2, **how), wl.refine(simple, 2, **how)),
                     (wl.stable(both, **how), wl.stable(simple, **how))):
            np.testing.assert_array_equal(a.graph, b.graph)
            np.testing.assert_array_equal(a.entity, b.entity)
            np.testing.assert_array_equal(a.tuple, b.tuple)
    np.testing.assert_array_equal(*(wl.stable(batch, ignore=("action",)).graph for batch in (both, simple)))


def test_the_simple_graph_holds_the_values():
    task = mymyr.Task.from_text(ROOT / "tests/data/numeric_tasks/cs-counters.txt")
    states = walk(task, steps=6, walks=1)
    a = encoding.FlatRelationEncoder(task).encode(states)
    b = encoding.SimpleEncoder(task).encode(states)
    for how in every_way((1, 2)):
        assert_equal(wl.stable(a, **how), wl.stable(b, **how))
    assert len(np.unique(wl.stable(b).graph)) > len(np.unique(wl.stable(b, ignore=("numeric_values",)).graph))


def test_colors_do_not_depend_on_names_or_order_of_the_objects():
    problem = "(define (problem p) (:domain d) (:objects {}) (:init {}) (:goal (and (on {}) (on {}))))"
    edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 3), (5, 5)]
    colored = []
    for order in ([0, 1, 2, 3, 4, 5], [4, 2, 0, 5, 1, 3]):
        name = [f"o{order.index(i)}" for i in range(6)]
        task = task_of(FLIP, problem.format(" ".join(f"o{k}" for k in range(6)),
                                            " ".join(f"(on {name[x]} {name[y]})" for x, y in edges),
                                            f"{name[0]} {name[3]}", f"{name[5]} {name[1]}"))
        batch = encoding.FlatRelationEncoder(task, include_actions=False).encode([task.initial_state])
        for how in every_way():
            stable = wl.stable(batch, **how)
            colored.append((stable.graph, stable.entity[[task.objects.index(n) for n in name]], np.sort(stable.tuple)))
    for a, b in zip(colored[: len(every_way())], colored[len(every_way()):], strict=True):
        assert_equal(a, b)


def test_fewer_rounds_are_the_first_rows():
    _, batch = batch_of(text_task("philosophers__p03-phil4"), {}, rows(text_task("philosophers__p03-phil4"), steps=2))
    for how in every_way((1, 2)):
        long = wl.refine(batch, 6 if how["k"] == 1 else 4, **how)
        for rounds in (0, 3):
            assert_equal(wl.refine(batch, rounds, **how)[:3], [x[: rounds + 1] for x in long[:3]])


# ------------------------------------------------------------------------------------------------ ignore


@pytest.mark.parametrize("options", [{}, {"goal_derivations": ("plain", "satisfied")}], ids=["divided", "plain"])
def test_ignored_parts_are_as_if_the_batch_did_not_have_them(options):
    task = text_task(BLOCKS)
    states = rows(task)
    full = encoding.FlatRelationEncoder(task, include_actions=True, targets=("goal", "action"), **options)
    batch = full.encode(states, actions=expanded(task, states))
    plain = encoding.FlatRelationEncoder(task, include_actions=False, targets=("goal",),
                                         **options).encode(states)
    bare = encoding.FlatRelationEncoder(task, include_actions=False, goal_derivations=()).encode(states)
    for how in every_way((1, 2)):
        for ignore, other in ((("action",), plain), (("action", "goals"), bare)):
            np.testing.assert_array_equal(wl.stable(batch, ignore=ignore, **how).graph, wl.stable(other, **how).graph)
        np.testing.assert_array_equal(wl.refine(batch, 3, ignore=["lane:action", "goals"], **how).graph,
                                      wl.refine(bare, 3, **how).graph)
    # the entities and tuples of the actions have no colour
    ignored = wl.stable(batch, ignore=("action",))
    roles = np.asarray(full.schema.entity_role_names)[np.asarray(batch.entity_role)]
    assert (roles == "action").any() and ((ignored.entity == 0) == (roles == "action")).all()
    lanes = np.asarray(full.schema.relation_lanes)[np.asarray(encoding.tuple_relation(batch))]
    assert ((ignored.tuple == 0) == (lanes == "action")).all()


@pytest.mark.parametrize("left_out", THREE_GOALS)
def test_a_goal_node_stays_while_a_relation_of_its_goal_counts(left_out):
    """Goals in three relations without those of one of them: the colours of an encoder that has the other two."""
    task = text_task(BLOCKS)
    states = rows(task)
    left = tuple(name for name in THREE_GOALS if name != left_out)
    full, other = (encoding.FlatRelationEncoder(task, include_actions=False, goal_derivations=derivations,
                                                nodes=("object", "goal_plain")) for derivations in (THREE_GOALS, left))
    ignore = [name for name in full.schema.relation_names if name not in other.schema.relation_names]
    batch, expected = full.encode(states), other.encode(states)
    assert ignore and (batch.entity_role == full.schema.entity_role_names.index("goal")).any()
    for how in every_way((1, 2)):
        ignored = wl.stable(batch, ignore=ignore, **how)
        np.testing.assert_array_equal(ignored.graph, wl.stable(expected, **how).graph)
    assert (ignored.entity != 0).all()


def test_ignored_relations_of_a_definition():
    """The relation goes, the entities of the collection stay."""
    task = text_task(BLOCKS)
    states = np.repeat(rows(task, steps=0, walks=1), 4, axis=0)
    dt = np.array([[1, 2, 3], [1, 2, 4], [3, 2, 1], [1, 2, 3]], np.int32)
    batches = {}
    for order in (True, False):
        spec = encoding.EncodingSpec()
        trace = spec.input.sequence("trace", keep_last=3)
        step = spec.entities("step", each=trace, ref=trace.source_index, fields={"dt": trace.field("dt")})
        on = spec.state.facts("on", arity=2)
        spec.relation("on", each=on, slots=on.objects)
        if order:
            pair = trace.pairs(0, 1)
            spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
        batches[order] = encoding.FlatRelationEncoder(task, spec=spec).encode(
            states, inputs={trace: {"count": np.array([3, 3, 3, 2], np.int32), "dt": dt}})
    for how in every_way((1, 2)):
        stable = wl.stable(batches[True], ignore=("next_step",), **how)
        np.testing.assert_array_equal(stable.graph, wl.stable(batches[False], **how).graph)
        np.testing.assert_array_equal(stable.entity, wl.stable(batches[False], **how).entity)
        assert stable.entity.all()
        # the order of the steps counts through the relation alone, their fields and their number always
        assert [len(np.unique(wl.stable(batch, ignore=ignore, **how).graph)) for batch, ignore in (
            (batches[True], ()), (batches[False], ()), (batches[True], ("step_dt",)))] == [4, 3, 2]


@pytest.mark.parametrize("make", [tuple, list, iter, lambda names: (name for name in names),
                                  lambda names: dict.fromkeys(names)])
def test_the_names_to_ignore_come_from_any_iterable(suite, make):
    """Also one that gives them once, for the calls that read a batch, a level or a domain after the other."""
    task = text_task(BLOCKS)
    batch = batch_of(task, {"include_actions": False})[1]
    suite, states, ids = suite
    names, labels = ("goals", "on", "ontable"), np.arange(batch.num_graphs) % 3
    assert_equal(wl.refine(batch, 2, ignore=make(names)), wl.refine(batch, 2, ignore=names))
    assert_equal(wl.stable(batch, 2, ignore=make(names)), wl.stable(batch, 2, ignore=names))
    got, wanted = (wl.hierarchy([batch] * 2, np.tile(labels, 2), ignore=ignore) for ignore in (make(names), names))
    assert got.steps == wanted.steps and wanted.steps != wl.hierarchy([batch] * 2, np.tile(labels, 2)).steps
    np.testing.assert_array_equal(got.same_graph, wanted.same_graph)
    both = encoding.SuiteEncoder(suite, include_actions=False).encode(states, ids)
    for call in (lambda ignore: wl.refine(both, 2, ignore=ignore), lambda ignore: wl.stable(both, ignore=ignore)):
        got, wanted = call(make(("goals",))), call(("goals",))
        for d in both:
            assert_equal(got[d], wanted[d])
    got, wanted = (wl.hierarchy(both, ignore=ignore) for ignore in (make(("goals",)), ("goals",)))
    assert all(got[d].steps == wanted[d].steps for d in both)


def test_ignored_history():
    task = fixtures.task(BLOCKS)
    states, steps = fixtures.history_walk(task, seed=5, steps=(3, 0, 2, 2), with_actions=True)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False, **HISTORY)
    batch = encoder.encode(states, history=encoding.history_masks(encoder, steps))
    plain = encoding.FlatRelationEncoder(task, include_actions=False).encode(states)
    for how in every_way((1, 2)):
        np.testing.assert_array_equal(wl.stable(batch, ignore=("history",), **how).graph,
                                      wl.stable(plain, **how).graph)
    # its relations by their names: the steps stay
    names = tuple(name for name, lane in zip(encoder.schema.relation_names, encoder.schema.relation_lanes, strict=True)
                  if lane == "history")
    stable = wl.stable(batch, ignore=names)
    steps_at = np.asarray(batch.history_entity)
    assert stable.entity[steps_at].all()
    assert (stable.graph != wl.stable(plain).graph).tolist() == [True, False, True, True]


def test_a_history_step_without_literals_has_a_color():
    task = text_task(BLOCKS)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False, history=True)
    states = rows(task, steps=0, walks=1)
    batch = encoder.encode(states, history=encoding.history_masks(encoder, [[(-2, []), (-1, [])]]))
    assert not np.isin(np.asarray(batch.history_entity), np.asarray(batch.relation_args)).any()
    check_colors(batch, (1, 2), rounds=2)
    colors = wl.stable(batch).entity[np.asarray(batch.history_entity)]
    assert colors.all() and len(np.unique(colors)) == 2
    assert len(np.unique(wl.stable(batch, ignore=("history_dt",)).entity[np.asarray(batch.history_entity)])) == 1


def test_ignored_numbers():
    task = mymyr.Task.from_text(ROOT / "tests/data/numeric_tasks/cs-counters.txt")
    states = walk(task, steps=6, walks=1)
    batch = encoding.FlatRelationEncoder(task, include_actions=False).encode(states)
    without = encoding.FlatRelationEncoder(task, include_actions=False, include_numeric=False).encode(states)
    np.testing.assert_array_equal(wl.stable(batch, ignore=("numeric",)).graph, wl.stable(without).graph)
    counts = [len(np.unique(wl.stable(batch, ignore=ignore).graph))
              for ignore in ((), ("numeric_values",), ("numeric",))]
    assert counts[0] > counts[1] >= counts[2]


# ------------------------------------------------------------------------------------------------ values and constants


def test_values_count_as_numbers():
    """0.0 and -0.0 are one value, and so are all NaN."""
    task = mymyr.Task.from_text(ROOT / "tests/data/numeric_tasks/cs-counters.txt")
    encoder = encoding.FlatRelationEncoder(task, numeric_dtype="float64")
    arrays = encoder.encode([task.initial_state] * 5).as_dict("numpy")
    per_graph = len(arrays["numeric_values"]) // 5
    values = np.zeros((5, per_graph))
    values[1, 0] = -0.0
    values[2, 0], values[3, 0], values[4, 0] = np.nan, -np.nan, 5e-324
    batch = encoding.FlatBatch.from_arrays(encoder.schema, {**arrays, "numeric_values": values.ravel()})
    graph = wl.stable(batch).graph
    assert graph[0] == graph[1] and graph[2] == graph[3] and len(np.unique(graph)) == 3
    check_colors(batch, (1,), rounds=2)


def test_constants_look_alike_without_labels_of_their_own():
    task = task_of(CONSTANTS, "(define (problem p) (:domain c) (:objects a) (:init (at left)) (:goal (at right)))")
    states = [task.initial_state, task.successor_states(task.initial_state)[0]]
    options = {"include_actions": False, "goal_derivations": ()}
    plain = encoding.FlatRelationEncoder(task, **options).encode(states)
    labelled = encoding.FlatRelationEncoder(task, outputs=("relations", "simple"), constant_labels=True, **options)
    batch = labelled.encode(states)
    for how in every_way((1, 2)):
        # the state with (at left) and the one with (at right) are one graph up to names, unless the names count
        assert len(np.unique(wl.stable(plain, **how).graph)) == 1
        assert len(np.unique(wl.stable(batch, **how).graph)) == 2
    check_colors(batch)
    simple = encoding.SimpleEncoder(task, constant_labels=True, **options).encode(states)
    np.testing.assert_array_equal(wl.stable(simple).graph, wl.stable(batch).graph)
    names = task.objects
    first = wl.refine(batch, 0).entity[0][:3]
    assert first[names.index("left")] != first[names.index("right")] != first[names.index("a")]
    # everything else has the colours it has without them: a graph without constants does not change
    assert_equal(wl.refine(plain, 0).entity[0][names.index("a")][None], first[names.index("a")][None])


def test_a_definition_shows_a_constant_by_a_relation():
    task = task_of(CONSTANTS, "(define (problem p) (:domain c) (:objects a) (:init (at left)) (:goal (at right)))")
    states = [task.initial_state, task.successor_states(task.initial_state)[0]]
    spec = encoding.EncodingSpec()
    at = spec.state.facts("at", arity=1)
    spec.relation("at", each=at, slots=at.objects)
    left = spec.input.object_rows("left", arity=1, optional=True)
    spec.relation("is_left", each=left, slots=left.objects)
    encoder = encoding.FlatRelationEncoder(task, spec=spec)
    only = np.full((2, 1, 1), task.objects.index("left"), np.int32)
    for how in every_way((1, 2)):
        plain = wl.stable(encoder.encode(states), **how).graph
        shown = wl.stable(encoder.encode(states, inputs={left: (np.ones(2, np.int32), only)}), **how).graph
        assert plain[0] == plain[1] and shown[0] != shown[1]
    # the labels of the Simple graph are no option of a definition, which has no such graph
    with pytest.raises(ValueError, match="^mymyr: encoding: a custom schema has no constant_labels.* a relation"):
        encoding.FlatRelationEncoder(task, spec=spec, constant_labels=True)


def test_values_are_seen_as_they_are_stored():
    """A number counts by the value that the batch holds of it, whose dtype alone changes no colour."""
    problem = ("(define (problem p) (:domain n) (:objects a b) (:init (on a b) (= (level a) {}) (= (level b) 0)) "
               "(:goal (on b a)))")
    for value, equal in ((2.5, True), (0.1, False)):
        task = task_of(LEVELS, problem.format(value))
        colors = [wl.stable(encoding.FlatRelationEncoder(task, numeric_dtype=dtype).encode([task.initial_state])).graph
                  for dtype in ("float32", "float64")]
        assert (colors[0] == colors[1]).all() == equal


# ------------------------------------------------------------------------------------------------ limits and edges


@pytest.mark.parametrize("neighbors", ["multiset", "set"])
def test_max_rounds_cuts_a_graph_off(arena, neighbors):
    """A step whose classes are final after s rounds needs s + 1 of them, and a graph is found if every step up to the
    one asked for has enough."""
    rng = random.Random(8)
    graphs = [(n, False, [("e", (i, i + 1)) for i in range(n - 1)]) for n in range(7)]
    graphs += [graph for step in SEPARATED.values() for pair in step for graph in pair]
    graphs += [random_graph(rng, 5) for _ in range(40)]
    batch = arena.encode(graphs, ARITIES)
    owner, of_tuple = np.asarray(encoding.entity_graph(batch)), np.asarray(encoding.tuple_graph(batch))
    needs = np.ones(len(graphs), np.int32)
    for how in variants():
        whole = wl.stable(batch, neighbors=neighbors, **how)
        assert whole.status == 0 and (whole.round >= 0).all()
        needs = np.maximum(needs, whole.round + 1)
        if how["k"] == 1:
            assert whole.round[:7].tolist() == [0, 0, 1, 1, 2, 2, 3]
        else:
            assert whole.round.any() == (wl_oracle.step_name(**how) != "3")
        for limit in range(1, needs.max() + 2):
            cut = wl.stable(batch, max_rounds=limit, neighbors=neighbors, **how)
            found = needs <= limit
            np.testing.assert_array_equal(cut.round, np.where(found, whole.round, -1))
            np.testing.assert_array_equal(cut.graph, np.where(found, whole.graph, 0))
            np.testing.assert_array_equal(cut.entity, np.where(found[owner], whole.entity, 0))
            np.testing.assert_array_equal(cut.tuple, np.where(found[of_tuple], whole.tuple, 0))
            assert cut.status == (0 if found.all() else 8)
    assert needs.max() > 3


@pytest.mark.parametrize("how", every_way(), ids=way_id)
def test_graphs_without_entities_tuples_or_batches(arena, how):
    empty = arena.encode([], ARITIES)
    refined, stable = wl.refine(empty, 2, **how), wl.stable(empty, **how)
    assert [x.shape for x in refined[:3]] == [(3, 0)] * 3 and [x.shape for x in stable[:4]] == [(0,)] * 4
    assert refined.status == stable.status == 0
    graphs = [(0, False, []), (0, True, []), (1, False, []), (1, True, []), (1, False, [("e", (0, 0))]),
              (1, False, [("e", (0, 0))] * 2), (1, False, [("p", (0,))]), (2, False, []),
              (2, False, [("g", (0, 0, 0))] * 3)]
    batch = arena.encode(graphs, ARITIES)
    if how["neighbors"] == "multiset":
        check_colors(batch, (how["k"],), rounds=2)
    # a repeated tuple counts once over sets
    assert len(np.unique(wl.stable(batch, **how).graph)) == len(graphs) - (how["neighbors"] == "set")
    for colors in (wl.stable(batch, tuples=False, **how), wl.refine(batch, 1, tuples=False, **how)):
        assert colors.tuple is None


def test_the_largest_graph_of_a_level(arena):
    path = (5, False, [("e", (i, i + 1)) for i in range(4)])
    batch = arena.encode([path, (5, False, ring(0, 1, 2, 3, 4))], ARITIES)
    for how in every_way((2, 3)):
        with pytest.raises(ValueError, match=f"^mymyr: wl: graph 1 has 5 entities, k={how['k']} takes graphs of up to "
                                             "4: take a smaller k, leave relations out with ignore=, or raise "
                                             "max_entities=$"):
            wl.stable(batch, max_entities=4, **how)
        # a graph whose entities all differ below the level costs nothing and is no error, but refine takes every graph
        settled = arena.encode([path], ARITIES)
        assert_equal(wl.stable(settled, max_entities=4, **how), wl.stable(settled, **how))
        with pytest.raises(ValueError, match=f"graph 0 has 5 entities, k={how['k']} takes graphs of up to 4"):
            wl.refine(settled, 1, max_entities=4, **how)
        assert_equal(wl.refine(batch, 1, max_entities=5, **how), wl.refine(batch, 1, **how))


def test_a_limit_of_level_3_is_none_of_level_2():
    """A graph that level 1 leaves open and level 2 settles."""
    batch = Arena(9).encode([BRAID], ARITIES)
    entities = [len(np.unique(wl.stable(batch, k, variant="oblivious").entity)) for k in (1, 2)]
    assert entities == [3, 9]
    for how in every_way((3,)):
        assert_equal(wl.stable(batch, max_entities=8, **how), wl.stable(batch, **how))
    with pytest.raises(ValueError, match="graph 0 has 9 entities, k=2 takes graphs of up to 8"):
        wl.stable(batch, 2, max_entities=8)
    assert [_encoding_wl.entity_limit(level, 3, limit) for level in (2, 3) for limit in (0, 8, 600)] == [
        512, 512, 600, 64, 8, 600]
    assert [_encoding_wl.entity_limit(2, 2, limit) for limit in (0, 8, 600)] == [512, 8, 600]


# ------------------------------------------------------------------------------------------------ refusals


@pytest.fixture(scope="module")
def blocks_batch():
    task = text_task(BLOCKS)
    return batch_of(task, {"include_actions": False}, rows(task, steps=2))[1]


@pytest.mark.parametrize("call, kind, message", [
    (lambda b: wl.refine("batch", 1), TypeError, "must be a mymyr.encoding.FlatBatch .*, not str"),
    (lambda b: wl.stable(None), TypeError, "must be a mymyr.encoding.FlatBatch .*, not NoneType"),
    (lambda b: wl.refine(b, 1, 0), ValueError, "k must be 1, 2 or 3, got 0"),
    (lambda b: wl.stable(b, 4), ValueError, "k must be 1, 2 or 3, got 4"),
    (lambda b: wl.hierarchy(b, k=4), ValueError, "k must be 1, 2 or 3, got 4"),
    (lambda b: wl.hierarchy(b, k="2"), TypeError, "k must be an int, not str"),
    (lambda b: wl.hierarchy(b, max_entities="2"), TypeError, "max_entities must be an int, not str"),
    (lambda b: wl.refine(b, -1), ValueError, "rounds must be an int in .*, got -1"),
    (lambda b: wl.stable(b, max_rounds=0), ValueError, "max_rounds must be None or an int in .*, got 0"),
    (lambda b: wl.stable(b, 2, max_rounds=0), ValueError, "max_rounds must be None or an int in .*, got 0"),
    (lambda b: wl.refine(b, 1, neighbors="bag"), ValueError, "neighbors must be 'multiset' or 'set'"),
    (lambda b: wl.hierarchy(b, neighbors="bag"), ValueError, "neighbors must be 'multiset' or 'set'"),
    (lambda b: wl.refine(b, 1, variant="owl"), ValueError, "variant must be 'folklore' or 'oblivious', got 'owl'$"),
    (lambda b: wl.stable(b, 2, variant=2), ValueError, "variant must be 'folklore' or 'oblivious', got 2$"),
    (lambda b: wl.hierarchy(b, variant="owl"), ValueError, "variant must be 'folklore' or 'oblivious', got 'owl'$"),
    *((lambda b, call=call: call(b, max_entities=0), ValueError, "max_entities must be None or an int >= 1, got 0$")
      for call in (wl.stable, partial(wl.hierarchy, k=1))),
    *((lambda b, call=call, k=k, value=value: call(b, k=k, max_entities=value), ValueError,
       rf"max_entities must be None or an int in \[1, {most}\], got {value}$")
      for call in (partial(wl.refine, rounds=1), wl.stable, wl.hierarchy) for k, most in ((2, 65535), (3, 1625))
      for value in (0, most + 1)),
    (lambda b: wl.refine(b, 1, ignore=("no",)), ValueError,
     "ignore names 'no', which is neither .*; the lanes are 'goals', "),
    (lambda b: wl.stable(b, ignore=("relation:goals",)), ValueError, "'relation:goals', which is no relation"),
    (lambda b: wl.stable(b, ignore=("numeric_values",)), ValueError, "the schema has no value arrays"),
    (lambda b: wl.stable(b, ignore="goals"), TypeError, "ignore must be a collection of strings, not str"),
    (lambda b: wl.hierarchy(b, ignore=1), TypeError, "ignore must be a collection of strings, not int"),
    (lambda b: wl.refine(b, 1, ignore=(1,)), TypeError, "ignore must be a collection of strings, not of int"),
    (lambda b: wl.hierarchy(b, of="no"), ValueError,
     "of names 'no', which is neither 'graph' nor 'target' nor a relation"),
    (lambda b: wl.hierarchy(b, of="target"), ValueError, r"of='target' needs the targets .*targets="),
])
def test_refused_arguments(blocks_batch, call, kind, message):
    with pytest.raises(kind, match=f"^mymyr: wl: .*{message}"):
        call(blocks_batch)


@pytest.mark.parametrize("name, value", [("rounds", 1.5), ("k", "2"), ("max_entities", 0.5), ("max_rounds", 2.0)])
def test_counts_are_integers(blocks_batch, name, value):
    call = {"rounds": 1, name: value}
    with pytest.raises(TypeError, match=f"^mymyr: wl: {name} must be"):
        if name == "max_rounds":
            wl.stable(blocks_batch, max_rounds=value)
        else:
            wl.refine(blocks_batch, call.pop("rounds"), **call)


def test_a_view_and_an_overflowed_batch_are_refused():
    task = text_task(BLOCKS)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False, layout="relation")
    states = rows(task, steps=2)
    with pytest.raises(TypeError, match="^mymyr: wl: the HGraphView is a view of a batch: pass the batch itself$"):
        wl.stable(encoding.hgraph(encoder.encode(states)))
    sizes = {"graphs": len(states), "entities": 4, "args": 5, "targets": 0}
    overflowed = encoder.encode(states, capacities=sizes)
    assert overflowed.sizes["overflow"]
    for call in (lambda: wl.refine(overflowed, 1), lambda: wl.stable(overflowed), lambda: wl.hierarchy(overflowed)):
        with pytest.raises(ValueError, match="^mymyr: wl: the batch overflowed"):
            call()


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_a_host_batch_of_the_arrays_of_jax(layout):
    jax = pytest.importorskip("jax")
    import mymyr.encoding.jax as encoding_jax
    task = text_task(BLOCKS)
    states = rows(task, steps=2)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False, layout=layout)
    halves = jax.numpy.asarray(states.view(np.uint32))
    wanted = wl.stable(encoder.encode(states))
    for capacities in (None, {"graphs": len(states), "entities": 100, "args": 600}):
        batch = encoding_jax.encode(encoder, halves, capacities=capacities)
        copy = encoding.FlatBatch.from_arrays(batch.schema, batch.as_dict("numpy"), sizes=batch.sizes)
        stable, live = wl.stable(copy), len(wanted.entity)
        assert_equal((stable.graph, stable.entity[:live], stable.tuple), wanted[:3])
        assert not stable.entity[live:].any()


def test_a_name_with_two_meanings_says_which():
    task = text_task(BLOCKS)
    spec = encoding.EncodingSpec()
    on, trace = spec.state.facts("on", arity=2), spec.input.sequence("trace", keep_last=2)
    step = spec.entities("step", each=trace, ref=trace.source_index, fields={"dt": trace.field("dt")})
    spec.relation("custom", each=on, slots=on.objects)
    spec.relation("step_dt", each=trace, slots=step[trace.item])
    encoder = encoding.FlatRelationEncoder(task, spec=spec)
    states = rows(task, steps=2, walks=1)
    batch = encoder.encode(states, inputs={trace: {"count": np.full(3, 2, np.int32),
                                                   "dt": np.arange(6, dtype=np.int32).reshape(3, 2)}})
    for name, message in (("custom", "a lane and a relation: write 'lane:custom' or 'relation:custom'"),
                          ("step_dt", "a relation and a value array: write 'relation:step_dt' or 'value:step_dt'")):
        with pytest.raises(ValueError, match=f"^mymyr: wl: ignore names '{name}', which is {message}"):
            wl.stable(batch, ignore=(name,))
    relation = np.asarray(encoder.relation_names)[np.asarray(encoding.tuple_relation(batch))]
    none = np.zeros(len(relation), bool)
    for name, gone in (("relation:custom", relation == "custom"), ("relation:step_dt", relation == "step_dt"),
                       ("value:step_dt", none), ("lane:custom", ~none)):
        np.testing.assert_array_equal(wl.stable(batch, ignore=(name,)).tuple == 0, gone)
    assert len(np.unique(wl.stable(batch, ignore=("relation:custom",)).graph)) == 3
    assert len(np.unique(wl.stable(batch, ignore=("relation:custom", "value:step_dt")).graph)) == 1


def test_a_lane_is_no_name_for_the_relations_of_a_definition():
    """They are in the lane custom, so that 'goals' would leave nothing out: it is refused, and names them."""
    task = text_task(BLOCKS)
    states = rows(task, steps=3)
    spec = encoding.EncodingSpec()
    goal = spec.input.state_words("goal")
    for name, source in (("on", spec.state), ("goal_on", goal), ("fluent", spec.state)):
        facts = source.facts("on", arity=2)
        spec.relation(name, each=facts, slots=facts.objects)
    batch = encoding.FlatRelationEncoder(task, spec=spec).encode(states, inputs={goal: np.flip(states, 0).copy()})
    for name in ("goals", "goal", "lane:static", "lane:fluent", "history"):
        with pytest.raises(ValueError, match=f"^mymyr: wl: ignore names '{name}', a lane that no relation of the "
                                             "definition is in: .* 'custom', .*: 'fluent', 'goal_on', 'on'$"):
            wl.stable(batch, ignore=(name,))
    # so a relation may be called like one of the lanes
    relation = np.asarray(batch.schema.relation_names)[np.asarray(encoding.tuple_relation(batch))]
    np.testing.assert_array_equal(wl.stable(batch, ignore=("fluent",)).tuple == 0, relation == "fluent")
    assert not wl.stable(batch, ignore=("custom",)).tuple.any()
    # in a definition that extends a preset the lanes are those of the relations of the preset
    extended = encoding.EncodingSpec.preset(include_actions=False)
    facts = extended.state.facts("on", arity=2)
    extended.relation("again", each=facts, slots=facts.objects)
    batch = encoding.FlatRelationEncoder(task, spec=extended).encode(states)
    relation = np.asarray(batch.schema.relation_names)[np.asarray(encoding.tuple_relation(batch))]
    np.testing.assert_array_equal(wl.stable(batch, ignore=("goals",)).tuple == 0, np.char.find(relation, "[g]") >= 0)


def test_a_relation_too_wide_for_the_levels_above_the_first():
    task = text_task(BLOCKS)
    spec = encoding.EncodingSpec()
    pairs = spec.input.object_rows("pairs", arity=2)
    spec.relation("wide", each=pairs, slots=(pairs.objects,) * 129)
    encoder = encoding.FlatRelationEncoder(task, spec=spec)
    assert encoder.relation_arities == [258]
    one = (np.array([1], np.int32), np.array([[[0, 1]]], np.int32))
    batch = encoder.encode(rows(task, steps=0, walks=1), inputs={pairs: one})
    check_colors(batch, (1,), rounds=2)
    for how in every_way((2, 3)):
        for call in (partial(wl.stable, batch), partial(wl.refine, batch, 1)):
            with pytest.raises(ValueError, match="^mymyr: wl: .*'wide' has 258 places.*256"):
                call(**how)
        assert wl.stable(batch, ignore=("wide",), **how).graph.all()


# ------------------------------------------------------------------------------------------------ results


@pytest.mark.parametrize("framework", ["torch", "jax", "dlpack"])
def test_results_are_in_the_framework_of_the_batch(framework):
    if framework != "dlpack":
        pytest.importorskip(framework)
    task = text_task(BLOCKS)
    states = rows(task)
    encoder = encoding.FlatRelationEncoder(task, include_actions=True, targets=("goal", "action"))
    actions = expanded(task, states)
    batch, other = (encoder.encode(states, actions=actions, framework=f) for f in ("numpy", framework))

    def plain(value):
        if framework == "torch":
            import torch
            assert isinstance(value, torch.Tensor) and value.device.type == "cpu"
            return value.numpy()
        if framework == "jax":
            import jax
            assert isinstance(value, jax.Array)
            return np.asarray(value)
        return value if isinstance(value, np.ndarray) else np.from_dlpack(value)

    def colors(value):
        value = plain(value)
        if framework == "torch":
            assert value.dtype == np.int64
        if framework == "jax":
            assert value.dtype == np.uint32
            return np.ascontiguousarray(value).view(np.uint64)[..., 0]
        return value.view(np.uint64)

    def status(value, wanted):
        value = plain(value)
        assert value.dtype == (np.uint32 if framework == "jax" else np.int64)
        assert value.shape == () and int(value) == wanted

    for how in every_way((1, 2)):
        for a, b in ((wl.refine(batch, 2, **how), wl.refine(other, 2, **how)),
                     (wl.stable(batch, **how), wl.stable(other, **how))):
            assert type(a) is type(b)
            assert_equal(a[:3], [colors(x) for x in b[:3]])
            assert type(a.status) is np.int64
            status(b.status, a.status)
        rounds = plain(b.round)
        assert rounds.dtype == np.int32
        np.testing.assert_array_equal(rounds, a.round)
    status(wl.stable(other, max_rounds=1).status, 8)
    labels = np.arange(len(states)) % 3
    a, b = wl.hierarchy(batch, labels), wl.hierarchy(other, labels.tolist())
    assert a.steps == b.steps and str(a) == str(b) and isinstance(b.classes(), np.ndarray)
    np.testing.assert_array_equal(wl.conflicts(wl.stable(other).graph, labels),
                                  wl.conflicts(wl.stable(batch).graph, labels))


@pytest.fixture(scope="module")
def suite():
    tasks = [text_task(BLOCKS), text_task("gripper__prob05")]
    suite = rl.TaskSuite([rl.TaskTable([task]) for task in tasks])
    states, ids = [], []
    for i, task in enumerate(tasks):
        own = rows(task)
        padded = np.zeros((len(own), suite.words), np.uint64)
        padded[:, : own.shape[1]] = own
        states.append(padded)
        ids += [i] * len(own)
    order = np.random.default_rng(0).permutation(len(ids))
    return suite, np.concatenate(states)[order], np.array(ids, np.int32)[order]


def test_a_suite_has_colors_by_domain(suite):
    suite, states, ids = suite
    encoder = encoding.SuiteEncoder(suite, include_actions=False)
    batch = encoder.encode(states, ids)
    for call in (lambda b: wl.refine(b, 2), lambda b: wl.stable(b, 2),
                 lambda b: wl.refine(b, 1, 2, variant="oblivious", neighbors="set"),
                 lambda b: wl.stable(b, 2, variant="oblivious", neighbors="set"),
                 lambda b: wl.stable(b, max_rounds=1, tuples=False)):
        whole = call(batch)
        assert list(whole) == list(batch) == [0, 1]
        for d in batch:
            assert_equal(whole[d], call(batch[d]))
    one = encoder.encode(states[ids == 1], ids[ids == 1])
    assert list(wl.stable(one)) == [1]
    # an error names nothing that the batch does not have: the names are those of each domain's schema
    with pytest.raises(ValueError, match="ignore names 'on-table'"):
        wl.stable(batch, ignore=("on-table",))


@pytest.mark.needs_gil
@pytest.mark.parametrize("statics", ["repeat", "shared"])
def test_observations_of_an_environment_pool(suite, statics):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensordict")
    from mymyr.rl import torch as rt
    suite, _, _ = suite
    encoder = encoding.SuiteEncoder(suite, include_actions=False, statics=statics)
    env = rt.BatchedEnv(suite, 16, seed=0, max_steps=3, observation=encoder.encoders)
    try:
        for _ in range(3):
            observation = env.step().obs
            assert isinstance(observation, rt.SuiteObservation)
            colors = wl.stable(observation)
            for d, part in enumerate(observation.batches):
                assert isinstance(colors[d].graph, torch.Tensor) and len(colors[d].graph) == part.num_graphs
                assert torch.equal(colors[d].graph, wl.stable(part).graph)
    finally:
        env.close()


def test_threads_and_pools_give_the_same_arrays():
    task = text_task(BLOCKS)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False)
    batch = encoder.encode(np.concatenate([rows(task, steps=40, walks=4, seed=s) for s in range(8)]))
    assert batch.num_graphs > 1024
    pool = rl.ThreadPool(3)
    labels = np.arange(batch.num_graphs) % 5
    calls = [partial(call, **how) for how in every_way((1, 2)) for call in (partial(wl.refine, batch, 2),
                                                                            partial(wl.stable, batch))]
    calls += [partial(wl.stable, batch, 3), lambda **how: (wl.hierarchy(batch, labels, **how).classes(),)]
    for call in calls:
        alone = call()
        for how in ({"threads": 4}, {"threads": 0}, {"pool": pool}):
            assert_equal(alone, call(**how))


def test_batches_and_pools_are_shared_between_threads():
    task = text_task(BLOCKS)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False)
    batches = [encoder.encode(rows(task, steps=8, seed=s)) for s in range(4)]
    pool = rl.ThreadPool(2)

    def work(i):
        batch, labels = batches[i % 4], np.arange(batches[i % 4].num_graphs) % 2
        h = wl.hierarchy([batch, batches[0]], np.concatenate([labels, np.arange(batches[0].num_graphs) % 2]), pool=pool)
        return (*wl.refine(batch, 2, pool=pool), *wl.stable(batch, 2, pool=pool), *wl.stable(batch, neighbors="set"),
                *wl.stable(batch, 2, variant="oblivious", neighbors="set", pool=pool), *wl.refine(batch, 1, 2),
                h.classes(), h.pairs(), h.same_graph,
                wl.conflicts(wl.stable(batch).graph, labels))

    alone = [work(i) for i in range(4)]
    with ThreadPoolExecutor(16) as executor:
        for i, result in enumerate(executor.map(work, range(64))):
            assert_equal(result, alone[i % 4])


def test_the_native_functions_check_their_mask(blocks_batch):
    with pytest.raises(ValueError, match="^mymyr: wl: .*graphs"):
        _encoding_wl.stable(blocks_batch, 1, graphs=np.ones(blocks_batch.num_graphs + 1, np.uint8))
