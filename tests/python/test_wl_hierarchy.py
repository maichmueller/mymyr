"""The classes of sets of graphs, targets and tuples by mymyr.encoding.wl.hierarchy, and conflicts: against brute force
over all pairs, the graphs that separate the levels, labelled state spaces, networks whose power the levels bound, and
the refusals. The colours themselves are in test_wl.py."""

import itertools
import random
from collections import Counter

import numpy as np
import pytest

import mymyr
import wl_oracle
from conftest import ROOT, text_task
from mymyr import datasets, encoding, rl
from mymyr._core import _encoding_wl
from mymyr.encoding import wl
from test_wl import (ARITIES, BLOCKS, BRAID, SEPARATED, Arena, batch_of, expanded, front_end, random_graph, ring, rows,
                     variants)
from test_wl import arena, suite  # noqa: F401  (fixtures)

IPC = ROOT / "tests/data/ipc"

LOGISTICS = """(define (domain logistics) (:requirements :strips :typing)
 (:types city place - object truck plane - vehicle package vehicle - object)
 (:predicates (at ?p - package ?c - city) (parked ?v - vehicle ?c - city) (in ?p - package ?v - vehicle))
 (:action load :parameters (?p - package ?v - vehicle ?c - city)
  :precondition (and (at ?p ?c) (parked ?v ?c)) :effect (and (in ?p ?v) (not (at ?p ?c))))
 (:action unload :parameters (?p - package ?v - vehicle ?c - city)
  :precondition (and (in ?p ?v) (parked ?v ?c)) :effect (and (at ?p ?c) (not (in ?p ?v))))
 (:action fly :parameters (?v - plane ?a ?b - city)
  :precondition (parked ?v ?a) :effect (and (parked ?v ?b) (not (parked ?v ?a)))))"""
THREE_CITIES = """(define (problem three-cities) (:domain logistics)
 (:objects c1 c2 c3 - city t1 t2 t3 - truck a1 - plane p1 p2 p3 - package)
 (:init (at p1 c1) (at p2 c2) (at p3 c3) (parked t1 c1) (parked t2 c2) (parked t3 c3) (parked a1 c1))
 (:goal (and (at p1 c1) (at p2 c2) (at p3 c3))))"""
TWO_PLANES = """(define (problem two-planes) (:domain logistics)
 (:objects c1 c2 - city t1 t2 - truck a1 a2 - plane p1 p2 - package)
 (:init (at p1 c1) (at p2 c2) (parked t1 c1) (parked t2 c2) (parked a1 c1) (parked a2 c2))
 (:goal (and (at p1 c1) (at p2 c2))))"""
FOUR_CARS = """(define (problem four-cars) (:domain ferry)
 (:objects c1 c2 c3 c4 - car l1 l2 l3 l4 - location)
 (:init (empty-ferry) (at-ferry l1) (at c1 l1) (at c2 l1) (at c3 l2) (at c4 l3))
 (:goal (and (at c1 l1) (at c2 l2) (at c3 l3) (at c4 l1))))"""
TWO_CARS = """(define (problem two-cars) (:domain ferry)
 (:objects c1 c2 - car l1 l2 l3 - location)
 (:init (empty-ferry) (at-ferry l1) (at c1 l1) (at c2 l1)) (:goal (and (at c1 l1) (at c2 l2))))"""


def ferry(problem):
    front_end()
    domain = mymyr.Domain.from_string((IPC / "ferry-ipc/train/domain.pddl").read_text())
    return mymyr.Task(domain.instantiate_string(problem))


def logistics(problem):
    front_end()
    return mymyr.Task(mymyr.Domain.from_string(LOGISTICS).instantiate_string(problem))


def space(task):
    """The states of a task as rows and their goal distances."""
    arrays = datasets.state_space(task, remove_if_unsolvable=False).arrays()
    distance = np.array(arrays["unit_goal_distances"])
    return np.array(arrays["state_words"]).reshape(len(distance), -1), distance


def brute_force(ids, labels):
    """(classes, mixed classes, undecided items, conflicts) from all pairs of items."""
    ids, labels = list(ids), list(labels)
    classes = {}
    for x, label in zip(ids, labels, strict=True):
        classes.setdefault(x, []).append(label)
    mixed = [c for c in classes.values() if len(set(c)) > 1]
    pairs = sum(ids[i] == ids[j] and labels[i] != labels[j] for i, j in itertools.combinations(range(len(ids)), 2))
    return len(classes), len(mixed), sum(map(len, mixed)), pairs


def first_appearance(keys):
    numbers = {}
    return [numbers.setdefault(key, len(numbers)) for key in keys]


def counts_of(step):
    return step.classes, step.mixed, step.undecided, step.conflicts


def place(step):
    """(k, variant, round) of a step; None for no step."""
    return step and (step.k, step.variant, step.round)


# the places of the steps above the first level
ABOVE = [(how["k"], how["variant"], None) for how in variants((2, 3))]


# ------------------------------------------------------------------------------------------------ classes and counts


@pytest.mark.parametrize("neighbors", ["multiset", "set"])
@pytest.mark.parametrize("of", ["graph", "g", "target"])
def test_a_hierarchy_is_brute_force_over_all_pairs(arena, of, neighbors):  # noqa: F811
    rng = random.Random(3)
    if of == "target":
        task = logistics(TWO_PLANES)
        states = space(task)[0][::5]
        encoder = encoding.FlatRelationEncoder(task, target_sources=("action",))
        batches = [encoder.encode(x, actions=expanded(task, x)) for x in (states[:9], states[9:])]
    else:
        graphs = [random_graph(rng, 5) for _ in range(120)]
        graphs += [graph for step in SEPARATED.values() for pair in step for graph in pair]
        batches = [arena.encode(x, ARITIES) for x in (graphs[:50], graphs[50:50], graphs[50:])]
    # the items as (graph, own colour) at every step, from the colours of the rounds
    items = []
    for batch in batches:
        if of == "graph":
            graph, node = np.arange(batch.num_graphs), None
        elif of == "target":
            node = np.asarray(batch.target_entity)
            graph = np.asarray(encoding.entity_graph(batch))[node]
        else:
            node = np.flatnonzero(np.asarray(encoding.tuple_relation(batch)) == batch.schema.relation_names.index(of))
            graph = np.asarray(encoding.tuple_graph(batch))[node]
        items.append((graph, node))

    def keys(colors, row=...):
        out = []
        for c, (graph, node) in zip(colors, items, strict=True):
            own = c.entity if of == "target" else c.tuple
            out += zip(c.graph[row][graph].tolist(), [0] * len(graph) if node is None else own[row][node].tolist(),
                       strict=True)
        return first_appearance(out)

    count = sum(len(graph) for graph, _ in items)
    labels = [rng.randrange(3) for _ in range(count)]
    h = wl.hierarchy(batches, labels, k=3, of=of, neighbors=neighbors)
    assert h.of == of and count > 100
    rounds = [step.round for step in h.steps if step.k == 1]
    assert rounds == list(range(len(rounds)))
    assert list(map(place, h.steps)) == [(1, None, i) for i in rounds] + ABOVE
    refined = [wl.refine(batch, len(rounds) + 1, neighbors=neighbors) for batch in batches]
    for i in rounds:
        wanted = keys(refined, i)
        assert h.classes(1, i).tolist() == wanted and counts_of(h.steps[i]) == brute_force(wanted, labels)
        assert h.classes(1, i).dtype == np.int32
    # the last round of the table is the first one with the final classes
    final = keys(refined, len(rounds) + 1)
    last = len(rounds) - 1
    assert final == h.classes(1).tolist() and (last == 0 or h.steps[last].classes > h.steps[last - 1].classes)
    assert h.classes(1, len(rounds) + 7).tolist() == final
    for step, how in zip(h.steps[len(rounds):], variants((2, 3)), strict=True):
        wanted = keys([wl.stable(batch, neighbors=neighbors, **how) for batch in batches])
        assert h.classes(**how).tolist() == wanted
        assert counts_of(step) == brute_force(wanted, labels)
        assert h.pairs(**how).tolist() == wl.conflicts(h.classes(**how), labels).tolist()
    # without a variant the last step of a level
    for k in (2, 3):
        assert h.classes(k).tolist() == h.classes(k, variant="folklore").tolist()
    assert h.classes().tolist() == h.classes(3).tolist()
    if of == "graph":
        counts = [step.classes for step in h.steps[last:]]
        assert counts[0] < counts[1] < counts[2] < counts[3] == counts[4]
    steps = [h.classes(step.k, step.round, step.variant) for step in h.steps]
    assert all(wl_oracle.refines(fine, coarse) for coarse, fine in itertools.pairwise(steps))
    # one pair of each mixed class: its first item and the first one of another label
    for ids in (h.classes(1), h.classes()):
        wanted = []
        for c in sorted(set(ids.tolist())):
            members = np.flatnonzero(ids == c).tolist()
            other = [i for i in members if labels[i] != labels[members[0]]]
            wanted += [(members[0], other[0])] if other else []
        assert wl.conflicts(ids, labels).tolist() == [list(pair) for pair in sorted(wanted)]
    assert h.pairs().tolist() == wl.conflicts(h.classes(), labels).tolist() and h.pairs().dtype == np.int64
    assert h.pairs(1).tolist() == wl.conflicts(h.classes(1), labels).tolist()
    assert h.pairs(1, 0).tolist() == wl.conflicts(h.classes(1, 0), labels).tolist()


def test_classes_with_labels_are_those_without(arena):  # noqa: F811
    rng = random.Random(5)
    batch = arena.encode([random_graph(rng, 5) for _ in range(80)], ARITIES)
    plain = wl.hierarchy(batch, k=3)
    assert [step[1:] for step in map(counts_of, plain.steps)] == [(None, None, None)] * len(plain.steps)
    assert plain.needed is None and plain.same_graph is None and list(map(place, plain.steps))[-4:] == ABOVE
    # labels that a round of the first level decides: the hierarchy ends there
    decided = wl.hierarchy(batch, plain.classes(1, 1), k=3)
    assert decided.needed is decided.steps[1] and place(decided.needed) == (1, None, 1)
    assert [s.k for s in decided.steps] == [1] * len(decided.steps)
    assert decided.steps[1].mixed == decided.steps[1].undecided == decided.steps[1].conflicts == 0
    labels = plain.classes(3) % 7
    h = wl.hierarchy(batch, labels, k=3)
    for step in h.steps:
        np.testing.assert_array_equal(h.classes(step.k, step.round, step.variant),
                                      plain.classes(step.k, step.round, step.variant))
    constant = wl.hierarchy(batch, [1.5] * batch.num_graphs)
    assert place(constant.needed) == (1, None, 0) and len(constant.pairs()) == len(constant.same_graph) == 0


@pytest.mark.parametrize("neighbors", ["multiset", "set"])
def test_the_steps_of_the_calls(arena, neighbors):  # noqa: F811
    """Up to the variant of the level asked for, and with labels no further than the first step that decides them."""
    graphs = [graph for step in SEPARATED.values() for pair in step for graph in pair]
    batch = arena.encode(graphs, ARITIES)
    whole = wl.hierarchy(batch, k=3, neighbors=neighbors)
    first = len(whole.steps) - 4
    for k, variant, count in ((1, "folklore", 0), (1, "oblivious", 0), (None, "folklore", 2), (2, "oblivious", 1),
                              (2, "folklore", 2), (3, "oblivious", 3), (3, "folklore", 4)):
        h = wl.hierarchy(batch, k=k, variant=variant, neighbors=neighbors)
        assert h.steps == whole.steps[: first + count]
        # labels that a step is the first to decide
        for i, step in enumerate(h.steps):
            labels = whole.classes(step.k, step.round, step.variant)
            again = wl.hierarchy(batch, labels, k=k, variant=variant, neighbors=neighbors)
            new = next(j for j, other in enumerate(h.steps) if other.classes == step.classes)
            assert again.needed is again.steps[new] and place(again.needed) == place(h.steps[new]), i
            assert len(again.steps) == max(new + 1, first) and len(again.pairs()) == 0


def test_equal_numbers_of_classes_in_two_rounds_do_not_end_the_first_level():
    """The marks of a long cycle are far apart, so the graphs differ late, while another one differs from the start."""
    arena = Arena(12)
    cycle = [("e", pair) for i in range(12) for pair in ((i, (i + 1) % 12), ((i + 1) % 12, i))]
    marked = lambda *at: (12, False, cycle + [("p", (i,)) for i in at])
    batch = arena.encode([marked(0, 6), marked(0, 5), marked(0, 6), marked(0)], ARITIES)
    for neighbors in ("multiset", "set"):
        h = wl.hierarchy(batch, [0, 1, 0, 2], neighbors=neighbors)
        counts = [step.classes for step in h.steps if step.k == 1]
        assert counts[0] == 1 and max(counts) == 3 and counts.count(2) >= 2 and counts == sorted(counts)
        assert place(h.needed) == (1, None, counts.index(3)) and [step.k for step in h.steps] == [1] * len(counts)
    # and a hierarchy goes on until every graph of the set has its final classes
    alone = wl.stable(batch).round
    assert len(counts) - 1 <= alone.max() + 1


def test_parts_and_iterables_give_the_classes_of_the_whole(arena):  # noqa: F811
    rng = random.Random(9)
    graphs = [random_graph(rng, 5) for _ in range(90)]
    labels = [rng.choice("abc") for _ in graphs]
    whole = wl.hierarchy(arena.encode(graphs, ARITIES), labels, k=3)
    cuts = [[0, 90], [0, 1, 2, 90], list(range(0, 91, 10)), [0, 40, 40, 90]]
    for cut in cuts:
        parts = [arena.encode(graphs[a:b], ARITIES) for a, b in itertools.pairwise(cut)]

        class Lazy:
            passes = 0
            encoded = 0

            def __iter__(self):
                self.passes += 1
                for part in parts:
                    self.encoded += 1
                    yield part

        lazy = Lazy()
        for batches in (parts, tuple(parts), iter(parts), (part for part in parts), lazy):
            h = wl.hierarchy(batches, labels, k=3)
            assert h.steps == whole.steps and str(h) == str(whole)
            np.testing.assert_array_equal(h.same_graph, whole.same_graph)
            for step in h.steps:
                which = step.k, step.round, step.variant
                np.testing.assert_array_equal(h.classes(*which), whole.classes(*which))
        # for the first level, for each step above it and for the pairs, and no batch of a pass is made twice
        assert lazy.passes == 6 and lazy.encoded == 6 * len(parts)


def test_sets_without_items(arena):  # noqa: F811
    empty, nothing = arena.encode([], ARITIES), arena.encode([(0, False, [])] * 2, ARITIES)
    for batch, of in ((empty, "graph"), (empty, "e"), (nothing, "e")):
        plain, labelled = wl.hierarchy(batch, of=of, k=3), wl.hierarchy(batch, [], of=of)
        assert list(map(place, plain.steps)) == [(1, None, 0), *ABOVE]
        assert {step.classes for step in plain.steps} == {0}
        assert place(labelled.needed) == (1, None, 0) and "0 labels" in str(labelled)
        assert labelled.pairs().shape == (0, 2) and len(labelled.same_graph) == 0
    # graphs without entities are graphs
    h = wl.hierarchy([empty, nothing, empty], [0, 1])
    assert h.needed is None and h.pairs().tolist() == [[0, 1]] and h.same_graph.tolist() == [1]


def test_an_iterable_that_changes_is_refused(arena):  # noqa: F811
    cycle = arena.encode([(3, False, [("e", (i, (i + 1) % 3)) for i in range(3)])] * 2, ARITIES)
    other = arena.encode([(3, False, [("e", (i, i)) for i in range(3)])] * 2, ARITIES)

    class Changing:
        def __init__(self, *passes):
            self.passes = iter(passes)

        def __iter__(self):
            return iter(next(self.passes))

    # the values that the tuples of a batch hold are part of its graphs
    task = mymyr.Task.from_text(ROOT / "tests/data/numeric_tasks/cs-counters.txt")
    encoder = encoding.FlatRelationEncoder(task)
    counters = encoder.encode([task.initial_state] * 2)
    arrays = counters.as_dict("numpy")
    values = np.array(arrays["numeric_values"])
    values[0] += 1
    more = encoding.FlatBatch.from_arrays(encoder.schema, {**arrays, "numeric_values": values})
    assert wl.hierarchy(Changing([counters], [counters], [counters])).steps[-1].classes == 1
    for first, second in ((cycle, [other]), (cycle, [cycle, cycle]), (cycle, []), (counters, [more])):
        with pytest.raises(ValueError, match="^mymyr: wl: .*the iterable must give the same batches each time"):
            wl.hierarchy(Changing([first], second))


def test_only_the_colors_of_the_items_are_computed(arena, monkeypatch):  # noqa: F811
    """The entities of all graphs in every round would need far more memory than the graphs."""
    outputs = []

    def watch(call):
        def watched(*args, **how):
            outputs.append(call(*args, **how))
            return outputs[-1]
        return watched

    for name in ("refine", "stable"):
        monkeypatch.setattr(_encoding_wl, name, watch(getattr(_encoding_wl, name)))
    task = text_task(BLOCKS)
    states = rows(task)
    acting = encoding.FlatRelationEncoder(task, target_sources=("action",)).encode(states,
                                                                                   actions=expanded(task, states))
    cycles = arena.encode([(3, False, [("e", (i, (i + 1) % 3)) for i in range(3)])] * 2, ARITIES)
    # the entities of the states with actions all differ at the first step above level 1
    for batch, of, wanted, calls in ((cycles, "graph", [True, False, False], 6), (cycles, "e", [True, False, True], 6),
                                     (acting, "target", [True, True, False], 3)):
        outputs.clear()
        wl.hierarchy(batch, k=3, of=of)
        assert len(outputs) == calls and all([x is not None for x in out[:3]] == wanted for out in outputs)


def test_a_graph_whose_entities_all_differ_is_refined_once(arena, monkeypatch):  # noqa: F811
    """It is known up to names then, so no later step splits its class."""
    asked, native = [], _encoding_wl.stable

    def watch(batch, k, **how):
        if "graphs" in how:
            asked.append(np.flatnonzero(how["graphs"]).tolist())
        return native(batch, k, **how)

    monkeypatch.setattr(_encoding_wl, "stable", watch)
    path, both = (3, False, [("e", (0, 1)), ("e", (1, 2))]), (2, False, [("e", (0, 1)), ("e", (1, 0))])
    for of, classes in (("graph", [0, 1, 0, 1, 2]), ("e", [0, 1, 2, 2, 0, 1, 2, 2])):
        asked.clear()
        h = wl.hierarchy(arena.encode([path, both, path, both, (1, False, [])], ARITIES), k=3, of=of)
        assert asked == [[0, 1, 2, 3]] + 3 * [[1, 3]]
        assert list(map(place, h.steps))[-4:] == ABOVE
        for how in variants((2, 3)):
            assert h.classes(**how).tolist() == classes
    # a pass over the batches that would refine nothing is left out
    batches = arena.encode([path], ARITIES), arena.encode([path], ARITIES)
    asked.clear()
    assert [step.classes for step in wl.hierarchy(batches, k=3).steps[-4:]] == [1] * 4
    assert asked == [[0], [0]]


@pytest.mark.parametrize("make", [
    lambda values: values, np.array, lambda values: np.array(values, np.float64),
    lambda values: [str(v) for v in values],
    lambda values: np.array([str(v) for v in values], object), lambda values: np.array([2.0, np.nan])[values],
    lambda values: [float("nan") if v else 1.0 for v in values], lambda values: np.array(values, bool),
])
def test_labels_are_compared_for_equality(make):
    colors = np.array([5, 5, 6, 6, 7, 5], np.uint64)
    assert wl.conflicts(colors, make([0, 1, 1, 1, 0, 0])).tolist() == [[0, 1]]
    assert wl.conflicts(colors, make([0, 0, 1, 0, 0, 1])).tolist() == [[0, 5], [2, 3]]


@pytest.mark.parametrize("labels", [
    [1, "1", 1, 2, 2], [0.5, "0.5", 0.5, 2, 2], [None, "None", None, True, 1], ["a", "a\0", "a", b"", b""],
    [2**60, 2**60 + 1, 2.0**60, 0.5, 0.5], [2**63, -1, 2**63, 0, 0], [2**70, 2**70 + 1, 2**70, 0, 0.0],
    [np.float32(0.1), 0.1, np.float32(0.1), 1, 1.0], [np.int64(2**60), np.float64(1), 2**60, np.uint8(3), 3],
    [float("nan"), "nan", np.float32("nan"), 1, 1],
])
def test_labels_of_several_types_are_told_apart(labels):
    """By the equality of Python, whatever dtype NumPy has for all of them."""
    assert wl.conflicts(np.array([5, 5, 5, 6, 6], np.uint64), labels).tolist() == [[0, 1]]
    assert wl.conflicts(np.array([5, 7, 5, 6, 6], np.uint64), tuple(labels)).tolist() == []


def test_a_list_of_colors_has_those_of_an_array():
    colors = np.array([5, 2**63 + 5, 5, 2**63 + 5, 2**64 - 1], np.uint64)
    for given in (colors, colors.tolist(), list(colors), tuple(colors.tolist())):
        assert wl.conflicts(given, [0, 1, 1, 1, 0]).tolist() == [[0, 2]]
    with pytest.raises(ValueError, match="^mymyr: wl: item 1 has the colour 0"):
        wl.conflicts([2**63, 0], [0, 1])
    for given in ([2**63, -1], [2**64, 1]):
        with pytest.raises(ValueError, match="^mymyr: wl: colors must be class numbers or 64-bit colours"):
            wl.conflicts(given, [0, 1])


def test_colors_and_labels_of_other_frameworks():
    colors, labels = np.array([1 << 63, 1 << 63, 3], np.uint64), [0, 1, 0]
    torch = pytest.importorskip("torch")
    assert wl.conflicts(torch.from_numpy(colors.view(np.int64)), torch.tensor(labels)).tolist() == [[0, 1]]
    assert wl.conflicts(colors, [torch.tensor(x) for x in (0.5, 1.5, 0.5)]).tolist() == [[0, 1]]
    assert wl.conflicts(colors, [torch.tensor(0.5), 0.5, 1]).tolist() == []
    with pytest.raises(ValueError, match="item 1 has the colour 0"):
        wl.conflicts(torch.tensor([4, 0]), [1, 2])
    pytest.importorskip("jax")
    import jax.numpy as jnp
    halves = jnp.asarray(colors.view(np.uint32).reshape(3, 2))
    assert wl.conflicts(halves, jnp.asarray(labels)).tolist() == [[0, 1]]
    with pytest.raises(ValueError, match="item 0 has the colour 0"):
        wl.conflicts(jnp.zeros((2, 2), jnp.uint32), [1, 2])


def test_two_encodings_are_compared_by_their_classes(arena):  # noqa: F811
    rng = random.Random(4)
    graphs = [random_graph(rng, 5) for _ in range(100)]
    a = wl.hierarchy(arena.encode(graphs, ARITIES), ignore=("g", "f"))
    b = wl.hierarchy(arena.encode(graphs, ARITIES))
    assert len(wl.conflicts(a.classes(), b.classes())) > 0 == len(wl.conflicts(b.classes(), a.classes()))


def test_the_items_of_static_relations_and_odd_names():
    task = text_task("miconic__s7-4")
    states = rows(task, steps=2, walks=1)
    a, b = (encoding.FlatRelationEncoder(task, statics=statics, include_actions=False).encode(states)
            for statics in ("repeat", "shared"))
    static = next(name for name, lane in zip(a.schema.relation_names, a.schema.relation_lanes, strict=True)
                  if lane == "static" and np.asarray(a.relation(name).counts()).any())
    h = wl.hierarchy(a, of=static)
    assert len(h.classes()) == np.asarray(a.relation(static).counts()).sum()
    with pytest.raises(ValueError, match=f"^mymyr: wl: of='{static}' is a static relation.*statics='repeat'"):
        wl.hierarchy(b, of=static)
    # relations called like the other items
    blocks = text_task(BLOCKS)
    spec = encoding.EncodingSpec()
    for name in ("graph", "target"):
        facts = spec.state.facts("clear" if name == "graph" else "ontable", arity=1)
        spec.relation(name, each=facts, slots=facts.objects)
    batch = encoding.FlatRelationEncoder(blocks, spec=spec).encode(rows(blocks, steps=2))
    for name in ("graph", "target"):
        h = wl.hierarchy(batch, of=f"relation:{name}")
        assert h.of == f"relation:{name}"
        assert str(h).startswith(f"WL hierarchy of {len(h.classes())} tuples of '{name}'\n")
        assert len(h.classes()) == np.asarray(batch.relation(name).counts()).sum()
    assert len(wl.hierarchy(batch).classes()) == batch.num_graphs
    with pytest.raises(ValueError, match="of='target' needs the targets"):
        wl.hierarchy(batch, of="target")
    with pytest.raises(ValueError, match="ignore leaves out .* items that of='relation:graph' asks for"):
        wl.hierarchy(batch, of="relation:graph", ignore=("graph",))


def test_a_suite_has_a_hierarchy_by_domain(suite):  # noqa: F811
    suite, states, ids = suite
    encoder = encoding.SuiteEncoder(suite, include_actions=False)
    batch = encoder.encode(states, ids)
    labels = {d: np.arange(batch[d].num_graphs) % 3 for d in batch}
    parts = [encoder.encode(states[i: i + 5], ids[i: i + 5]) for i in range(0, len(ids), 5)]
    split = {d: np.concatenate([part[d].task_ids for part in parts if d in part]) for d in batch}
    assert [len(split[d]) for d in batch] == [batch[d].num_graphs for d in batch]
    whole = wl.hierarchy(batch, labels)
    for got in (whole, wl.hierarchy(parts, labels), wl.hierarchy(iter(parts), labels)):
        assert list(got) == [0, 1]
        for d in batch:
            alone = wl.hierarchy(batch[d], labels[d])
            assert got[d].steps == alone.steps
            np.testing.assert_array_equal(got[d].classes(), alone.classes())
    with pytest.raises(TypeError, match="^mymyr: wl: the labels of a suite's batches are a dict.* not nd.*"
                                         r"\{d: labels\[batch.domain == d\] for d in batch\}$"):
        wl.hierarchy(batch, np.arange(len(ids)))
    with pytest.raises(ValueError, match=r"^mymyr: wl: the labels are of the domains \[0\], the batches of \[0, 1\]"):
        wl.hierarchy(batch, {0: labels[0]})
    # a label per row of the call, split by the rows of the domains
    each = np.arange(len(ids)) % 4
    split = {d: each[batch.rows[d]] for d in batch}
    assert all((split[d] == each[batch.domain == d]).all() for d in batch)
    got = wl.hierarchy(batch, split)
    for d in batch:
        assert got[d].steps == wl.hierarchy(batch[d], each[ids == d]).steps

    class Lazy:
        passes = 0

        def __iter__(self):
            self.passes += 1
            return iter(parts)

    # a pass that finds the domains, then for each of them one for the first level, one per step above it with classes
    # to split and one for the pairs
    lazy, constant = Lazy(), {d: np.zeros(len(labels[d])) for d in batch}
    wl.hierarchy(lazy)
    assert lazy.passes == 1 + (1 + 2) + (1 + 1)
    lazy.passes = 0
    wl.hierarchy(lazy, {d: np.arange(len(labels[d])) for d in batch}, k=1)
    assert lazy.passes == 1 + 2 * 2
    lazy.passes = 0
    wl.hierarchy(lazy, constant)
    assert lazy.passes == 1 + 2


def test_an_error_about_a_batch_of_a_suite_has_its_number_among_all(suite):  # noqa: F811
    """Also where batches before it have no row of the domain."""
    suite, states, ids = suite
    first, second = ids == 0, ids == 1
    encoder = encoding.SuiteEncoder(suite, include_actions=False)
    blocks, gripper = (encoder.encode(states[rows], ids[rows]) for rows in (first, second))
    assert (list(blocks), list(gripper)) == ([0], [1])
    # one class of the first domain, whose graphs no level above the first refines
    labels = {0: np.zeros(2 * first.sum()), 1: np.arange(second.sum())}
    batches = [blocks, blocks, gripper]

    class Lazy:
        def __iter__(self):
            return iter(batches)

    too_large = "graph 0 has .* entities, k=2 takes graphs of up to 2"
    for given in (batches, tuple(batches), iter(batches), Lazy()):
        with pytest.raises(ValueError, match=f"^mymyr: wl: batch 2: {too_large}"):
            wl.hierarchy(given, labels, max_entities=2)
    with pytest.raises(ValueError, match=f"^mymyr: wl: {too_large}"):
        wl.hierarchy(gripper, {1: labels[1]}, max_entities=2)


# ------------------------------------------------------------------------------------------------ levels


def both_ways(edges):
    return [pair for a, b in edges for pair in ((a, b), (b, a))]


def level_pairs():
    hexagon = both_ways([(i, (i + 1) % 6) for i in range(6)])
    triangles = both_ways([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    # two strongly regular graphs with the same parameters
    rook = [(a, b) for a in range(16) for b in range(16) if a != b and (a // 4 == b // 4 or a % 4 == b % 4)]
    steps = {(0, 1), (0, 3), (1, 0), (3, 0), (1, 1), (3, 3)}
    shrikhande = [(a, b) for a in range(16) for b in range(16)
                  if ((b // 4 - a // 4) % 4, (b % 4 - a % 4) % 4) in steps]
    name = np.random.default_rng(0).permutation(16).tolist()
    triples = {odd: [(a, b + 2, c + 4) for a, b, c in itertools.product((0, 1), repeat=3) if (a + b + c) % 2 == odd]
               for odd in (0, 1)}
    return {
        "a loop each | an edge each way": (2, {"p": 2}, [(0, 0), (1, 1)], [(0, 1), (1, 0)], "2 oblivious", 0),
        "two relations on the same pairs | crossed": (
            4, {"q": 2, "r": 2}, {"q": [(0, 1), (2, 3)], "r": [(0, 1), (2, 3)]},
            {"q": [(0, 1), (2, 3)], "r": [(0, 3), (2, 1)]}, "2 oblivious", 0),
        "a cycle of six | two of three": (6, {"edge": 2}, hexagon, triangles, "2", 0),
        "two relations on the same triples | on others": (
            6, {"r": 3, "s": 3}, {"r": triples[0], "s": triples[0]}, {"r": triples[0], "s": triples[1]},
            "3 oblivious", 0),
        "rook 4x4 | Shrikhande": (16, {"edge": 2}, rook, shrikhande, "3", 0),
        "rook 4x4 | Shrikhande, over triples": (
            16, {"edge": 3}, [(a, b, a) for a, b in rook], [(a, b, a) for a, b in shrikhande], "3", 0),
        "rook 4x4 | renamed": (16, {"edge": 2}, rook, [(name[a], name[b]) for a, b in rook], None, 1),
    }


@pytest.fixture(scope="module")
def large_arena():
    return Arena(16)


@pytest.mark.parametrize("neighbors", ["multiset", "set"])
@pytest.mark.parametrize("title", level_pairs())
def test_the_pairs_that_separate_the_steps(large_arena, title, neighbors):
    entities, arities, a, b, apart_from, same = level_pairs()[title]
    relations = [x if isinstance(x, dict) else {next(iter(arities)): x} for x in (a, b)]
    graphs = [(entities, False, [(name, args) for name, tuples in x.items() for args in tuples]) for x in relations]
    batch = large_arena.encode(graphs, arities)
    names = [wl_oracle.step_name(**how) for how in variants()]
    alike = names.index(apart_from) if apart_from else len(names)
    colors = [wl.stable(batch, neighbors=neighbors, **how).graph for how in variants()]
    assert [x == y for x, y in colors] == [i < alike for i in range(len(names))]
    h = wl.hierarchy(batch, ["a", "b"], k=3, neighbors=neighbors)
    assert place(h.needed) == (ABOVE[alike - 1] if apart_from else None)
    assert [step.classes for step in h.steps] == [1] * (len(h.steps) - 1) + [2 if apart_from else 1]
    first = wl.hierarchy(batch, ["a", "b"], k=1, neighbors=neighbors)
    assert first.needed is None and first.same_graph.tolist() == [same]


def test_same_graph_is_an_isomorphism(arena):  # noqa: F811
    """Pairs of graphs that the first level does not tell apart, against every permutation of the entities."""
    rng = random.Random(11)
    graphs = [random_graph(rng, 6) for _ in range(250)]
    batch = arena.encode(graphs, ARITIES)
    exact = wl_oracle.graphs(batch).graphs
    found = Counter()
    ids = wl.stable(batch).graph
    for c in np.unique(ids):
        for i, j in itertools.combinations(np.flatnonzero(ids == c).tolist()[:4], 2):
            h = wl.hierarchy(arena.encode([graphs[i], graphs[j]], ARITIES), [0, 1], k=1)
            assert h.pairs().tolist() == [[0, 1]] and h.same_graph.dtype == np.int8
            assert h.same_graph.tolist() == [wl_oracle.isomorphic(exact[i], exact[j])]
            found[int(h.same_graph[0])] += 1
    assert found[0] > 3 and found[1] > 20


def test_same_graph_of_entities_and_tuples():
    """An entity or a tuple counts at its place in its graph."""
    arena = Arena(6)
    cycles = [("e", pair) for pair in ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3))]
    batch = arena.encode([(6, False, cycles), (6, False, [("e", (i, (i + 1) % 6)) for i in range(6)])], ARITIES)
    h = wl.hierarchy(batch, np.arange(12), k=1, of="e")
    # all twelve have one colour: the first pair is of one graph
    assert h.steps[-1].classes == 1 and h.pairs().tolist() == [[0, 1]] and h.same_graph.tolist() == [1]
    h = wl.hierarchy(batch, [0] * 6 + [1] * 6, k=1, of="e")
    assert h.pairs().tolist() == [[0, 6]] and h.same_graph.tolist() == [0]
    # two places of one graph: a tuple of a triangle, and one of a cycle of the same colour
    arena = Arena(7)
    edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (6, 3)]
    batch = arena.encode([(7, False, [("e", pair) for pair in edges])], ARITIES)
    for other, same in ((1, 1), (3, 0)):
        h = wl.hierarchy(batch, np.arange(7) == other, k=1, of="e")
        assert h.steps[-1].classes == 1 and h.pairs().tolist() == [[0, other]] and h.same_graph.tolist() == [same]
    assert str(h).endswith("\n     1  two tuples, which a higher k tells apart")


def test_same_graph_leaves_out_what_the_colors_do(arena):  # noqa: F811
    """Two graphs that differ in an ignored relation alone are one without it."""
    path = [("e", (0, 1)), ("e", (1, 2))]
    batch = arena.encode([(3, False, [*path, ("f", (0, 2))]), (3, False, [*path, ("f", (2, 0))])], ARITIES)
    assert place(wl.hierarchy(batch, [0, 1]).needed) == (1, None, 1)
    h = wl.hierarchy(batch, [0, 1], ignore=("f",))
    assert h.needed is None and h.same_graph.tolist() == [1]
    assert str(h).endswith("\n     1  one graph up to names without what ignore leaves out, which no k tells apart")


def test_the_first_thousand_pairs_are_compared(arena):  # noqa: F811
    """Each graph is there twice with two labels, told from the others by the numbers of its tuples."""
    several = [(1, False, [("p", (0,))] * p + [("e", (0, 0))] * e + [("g", (0, 0, 0))] * g)
               for p, e, g in itertools.islice(itertools.product(range(11), repeat=3), 1003)]
    batch = arena.encode([graph for graph in several for _ in range(2)], ARITIES)
    h = wl.hierarchy(batch, np.arange(2 * len(several)) % 2)
    assert h.steps[-1].mixed == len(h.pairs()) == 1003
    assert h.same_graph.tolist() == [1] * 1000 + [-1] * 3
    assert str(h).endswith("\n  one pair of each mixed class:"
                           "\n  1000  one graph up to names, which no k tells apart"
                           "\n     3  not compared: only the first 1000 pairs are")


def test_the_table_says_what_tells_two_graphs_apart(arena):  # noqa: F811
    batch = arena.encode([(1, False, [("e", (0, 0))] * n) for n in (1, 2)], ARITIES)
    h = wl.hierarchy(batch, [0, 1], neighbors="set")
    assert h.needed is None and h.same_graph.tolist() == [0]
    assert place(wl.hierarchy(batch, [0, 1]).needed) == (1, None, 1)
    assert str(h).endswith("\n  one pair of each mixed class:"
                           "\n     1  two graphs, which neighbors='multiset' or a higher k tells apart")
    # the folklore variant of the level comes before a higher one where the call left it out
    rings = arena.encode([(6, False, ring(*range(6))), (6, False, ring(0, 1, 2) + ring(3, 4, 5))], ARITIES)
    for neighbors, first in (("multiset", ""), ("set", "neighbors='multiset', ")):
        h = wl.hierarchy(rings, [0, 1], variant="oblivious", neighbors=neighbors)
        assert h.needed is None and h.same_graph.tolist() == [0]
        assert str(h).endswith(f"\n     1  two graphs, which {first}the folklore variant or a higher k tells apart")
        assert place(wl.hierarchy(rings, [0, 1], neighbors=neighbors).needed) == (2, "folklore", None)
    # what the search of same_graph does not find out is no statement about the graphs
    ids, labels = np.repeat(np.arange(3, dtype=np.int32), 2), np.tile(np.arange(2, dtype=np.int32), 3)
    h = wl.Hierarchy("graph", [wl.Step(1, None, 0, 3, 3, 6, 3)], [ids], labels, np.array([-1, 0, -1], np.int8))
    assert str(h).endswith("\n  one pair of each mixed class:"
                           "\n     1  two graphs, which a higher k tells apart"
                           "\n     2  the bounded search did not find out")


def test_the_table_says_what_the_first_deciding_step_means():
    """The lines behind the step that decides every label, for the graphs of one entity or class each."""
    ids, labels = [np.arange(2, dtype=np.int32)], np.arange(2, dtype=np.int32)

    def lines(k, variant, round, over_sets):
        step = wl.Step(k, variant, round, 2, 0, 0, 0)
        text = str(wl.Hierarchy("graph", [wl.Step(1, None, 0, 1, 1, 2, 1), step] if k > 1 else [step], ids * 2, labels,
                                np.zeros(0, np.int8), over_sets=over_sets))
        return text.split("  every label is decided at ")[1].split("\n  ")

    for sets in (False, True):
        assert lines(1, None, 0, sets) == [
            "k=1 after 0 rounds", "the entities with their roles and fields are enough, without a message"]
        assert lines(2, "folklore", None, sets) == [
            "k=2 folklore", "what k=2 oblivious misses: how two entities are connected over a third, as in a cycle"]
        assert lines(3, "folklore", None, sets) == [
            "k=3 folklore", "what k=3 oblivious misses: how three entities are connected over a fourth"]
    assert lines(1, None, 1, False) == ["k=1 after 1 round", "message passing can tell them apart with 1 layer"]
    assert lines(1, None, 2, True) == [
        "k=1 after 2 rounds", "message passing that takes maxima can tell them apart with 2 layers"]
    twice = "what k=1 misses: two facts about one pair of entities, or a fact that holds an entity twice"
    assert lines(2, "oblivious", None, False) == [
        "k=2 oblivious", twice, "(if no fact has more than two places, relations for these cases make k=1 enough)"]
    assert lines(2, "oblivious", None, True) == [
        "k=2 oblivious", twice + ",", "or a pair without a fact, or how many facts there are"]
    assert lines(3, "oblivious", None, False) == [
        "k=3 oblivious", "what k=2 folklore misses: two facts about the same three entities"]
    assert lines(3, "oblivious", None, True) == [
        "k=3 oblivious", "what k=2 folklore misses: facts about three entities"]


# ------------------------------------------------------------------------------------------------ labelled state spaces


def blocks_with(task, states, *more):
    """A definition with the current, the wanted and the achieved `on`."""
    spec = encoding.EncodingSpec()
    goal = spec.input.state_words("goal")
    on, want = spec.state.facts("on", arity=2), goal.facts("on", arity=2)
    for name, each in (("on", on), ("goal_on", want), ("done_on", on & want)):
        spec.relation(name, each=each, slots=each.objects)
    for name in more:
        facts = spec.state.facts(name, arity=1)
        spec.relation(name, each=facts, slots=facts.objects)
    words = np.repeat(np.asarray(rl.goal_masks(rl.as_table(task))[0]), len(states), 0)
    return encoding.FlatRelationEncoder(task, spec=spec).encode(states, inputs={goal: words})


def test_a_definition_that_misses_a_relation():
    front_end()
    directory = IPC / "blocksworld-ipc/train"
    task = mymyr.Task.from_pddl(directory / "domain.pddl", directory / "p13.pddl")
    states, distance = space(task)
    h = wl.hierarchy(blocks_with(task, states), distance)
    assert str(h) == """WL hierarchy of 125 graphs, 13 labels
  k    variant  round   classes  mixed  undecided  conflicts
  1          -      0         1      1        125       6715
  1          -      1        61     35         95         77
  1          -      2*       73     37         89         58
  2  oblivious  stable       73     37         89         58
  2   folklore  stable       73     37         89         58
  * no later round changes a class
  no level here decides every label
  one pair of each mixed class:
    37  one graph up to names, which no k tells apart"""
    assert repr(h) == "Hierarchy(125 graphs, 5 steps, needed=None)"
    assert h.needed is None and h.same_graph.tolist() == [1] * 37 == [1] * len(h.pairs())
    assert wl.hierarchy(blocks_with(task, states), distance, k=3).steps[-1].mixed == 37
    whole = wl.hierarchy(blocks_with(task, states, "holding"), distance)
    assert place(whole.needed) == (1, None, 2)
    assert repr(whole) == "Hierarchy(125 graphs, 3 steps, needed=k=1 round=2)"
    assert str(whole).endswith("\n  every label is decided at k=1 after 2 rounds"
                               "\n  message passing can tell them apart with 2 layers")
    x, y = h.pairs()[0]
    assert distance[x] != distance[y] and h.classes()[x] == h.classes()[y] and whole.classes()[x] != whole.classes()[y]
    # a function of the class is right on the states with one of its distances: 84 of 125 at best, 48 of the undecided
    groups = [np.bincount(distance[h.classes() == c]) for c in range(73)]
    assert sum(group.max() for group in groups) == 84
    assert sum(group.max() for group in groups if np.count_nonzero(group) > 1) == 48
    # what the second encoding tells apart and the first does not, and the first is the second without its relation
    assert len(wl.conflicts(h.classes(), whole.classes())) >= 37 and not len(wl.conflicts(whole.classes(), h.classes()))
    np.testing.assert_array_equal(wl.stable(blocks_with(task, states, "holding"), ignore=("holding",)).graph,
                                  wl.stable(blocks_with(task, states)).graph)
    bare = str(wl.hierarchy(blocks_with(task, states))).splitlines()
    assert bare[0] == "WL hierarchy of 125 graphs" and bare[1].split() == ["k", "variant", "round", "classes"]
    assert bare[-1] == "  * no later round changes a class"


@pytest.mark.parametrize("neighbors", ["multiset", "set"])
@pytest.mark.parametrize("goals", [("plain",), ("plain", "satisfied")], ids="-".join)
def test_a_goal_that_holds_is_two_facts_about_one_pair(goals, neighbors):
    """`at` holds of a car and a place, and is wanted of them: level 1 needs a relation for both."""
    task = ferry(FOUR_CARS)
    states, distance = space(task)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False, goal_derivations=goals)
    h = wl.hierarchy([encoder.encode(states[i: i + 500]) for i in range(0, len(states), 500)], distance,
                     neighbors=neighbors, threads=4)
    if goals == ("plain",):
        assert place(h.needed) == (2, "oblivious", None) and repr(h).endswith("needed=k=2 oblivious)")
        assert h.steps[-1].mixed == 0 < h.steps[-2].mixed
    else:
        assert place(h.needed) == (1, None, 2 if neighbors == "multiset" else 4)
    np.testing.assert_array_equal(wl.hierarchy(encoder.encode(states), distance, neighbors=neighbors).classes(),
                                  h.classes())


@pytest.mark.parametrize("neighbors", ["multiset", "set"])
def test_a_domain_whose_types_need_a_third_entity(neighbors):
    """A truck serves the packages of its city, over the city."""
    task = logistics(THREE_CITIES)
    states, distance = space(task)
    encoder = encoding.FlatRelationEncoder(task, include_actions=False)
    batches = [encoder.encode(states[i: i + 1000]) for i in range(0, len(states), 1000)]
    h = wl.hierarchy(batches, distance, neighbors=neighbors, threads=4)
    assert place(h.needed) == (2, "folklore", None)
    assert [step.mixed for step in h.steps][-3:] == [3, 3, 0]
    assert wl.hierarchy(batches, distance, k=2, variant="oblivious", neighbors=neighbors).needed is None


def test_one_label_per_action():
    task = logistics(TWO_PLANES)
    states, distance = space(task)
    where = {row.tobytes(): i for i, row in enumerate(states)}
    actions = expanded(task, states)
    encoder = encoding.FlatRelationEncoder(task, target_sources=("action",))
    batch = encoder.encode(states, actions=actions)
    after = distance[[where[row.tobytes()] for row in np.asarray(actions.succ)[encoding.action_rows(batch, actions)]]]
    good = after < np.repeat(distance, np.diff(batch.target_offsets))
    h = wl.hierarchy(batch, good, of="target")
    assert len(good) == len(h.classes()) and place(h.needed) == (2, "oblivious", None)
    assert [step.mixed for step in h.steps if step.k == 1][-1] == 2
    assert str(h).startswith(f"WL hierarchy of {len(good)} targets, 2 labels\n")
    # a head that reads the entity of the action alone, after three rounds
    seen = wl.refine(batch, 3).entity[3][batch.target_entity]
    assert len(wl.conflicts(seen, good)) >= 1


# ------------------------------------------------------------------------------------------------ networks


class Tuples:
    """The tuples of a batch by relation, with the entities as rows of one feature matrix."""

    def __init__(self, batch):
        graphs = wl_oracle.graphs(batch).graphs
        sizes = np.cumsum([0] + [len(graph.labels) for graph in graphs])
        self.size, self.sizes = sizes[-1], sizes
        self.graph = np.repeat(np.arange(len(graphs)), np.diff(sizes))
        labels = first_appearance([label for graph in graphs for label in graph.labels])
        self.label = np.array(labels)
        groups = {}
        for base, graph in zip(sizes, graphs, strict=False):
            for relation, value, args in graph.tuples:
                assert value is None
                groups.setdefault(relation, []).append([base + e for e in args])
        self.relations = {name: np.array(args) for name, args in groups.items() if len(args[0])}


def outputs_against(out, ids):
    """Whether equal classes give equal outputs, and different ones different outputs, up to rounding errors."""
    first = np.unique(ids, return_index=True)[1]
    heads = out[first]
    spread = np.abs(out - heads[ids]).max()
    distance = np.abs(heads[:, None] - heads[None]).max(-1) + 10 * np.eye(len(heads))
    return spread < 1e-7, distance.min() > 1e-6


@pytest.fixture(scope="module")
def spaces():
    out = {}
    for name, task in (("ferry", ferry(FOUR_CARS)), ("logistics", logistics(THREE_CITIES))):
        states, _ = space(task)
        pick = np.random.default_rng(0).choice(len(states), 300, replace=False)
        encoder = encoding.FlatRelationEncoder(task, include_actions=False, goal_derivations=("plain",))
        out[name] = encoder.encode(states[pick])
    return out


@pytest.mark.parametrize("name", ["ferry", "logistics"])
def test_a_round_is_a_layer_of_message_passing(spaces, name):
    """A random network with sums has as many outputs after L layers as there are classes after L rounds; with maxima
    and a sum over the entities it separates nothing that the rounds over sets of neighbours do not."""
    batch, rng, d = spaces[name], np.random.default_rng(1), 12
    tuples = Tuples(batch)
    label = rng.normal(size=(tuples.label.max() + 1, d))
    own = rng.normal(size=(d, d)) * 0.7
    weights = {name: rng.normal(size=(args.shape[1], d, d)) for name, args in tuples.relations.items()}
    shift = {name: rng.normal(size=(args.shape[1], d)) for name, args in tuples.relations.items()}

    unary = {name: args[:, 0] for name, args in tuples.relations.items() if args.shape[1] == 1}
    assert len(unary) > 1

    def run(layers, maximum, unary_facts_are_inputs=False):
        x = label[tuples.label]
        if unary_facts_are_inputs:
            x = x.copy()
            for relation, entities in unary.items():
                np.add.at(x, entities, shift[relation][0])
        for _ in range(layers):
            heard = np.full_like(x, -9.0) if maximum else np.zeros_like(x)
            for relation, args in tuples.relations.items():
                if unary_facts_are_inputs and relation in unary:
                    continue
                message = np.einsum("pij,tpj->ti", weights[relation], x[args])
                for p in range(args.shape[1]):
                    (np.maximum if maximum else np.add).at(heard, args[:, p], np.sin(message + shift[relation][p]))
            x = np.sin(x @ own + heard)
        out = np.zeros((batch.num_graphs, d))
        np.add.at(out, tuples.graph, x)
        return out

    def classes(colors, row):
        return np.unique(colors.graph[row], return_inverse=True)[1]

    multiset, over_sets = wl.refine(batch, 4), wl.refine(batch, 4, neighbors="set")
    for layers in range(4):
        assert outputs_against(run(layers, False), classes(multiset, layers)) == (True, True), layers
        assert outputs_against(run(layers, True), classes(over_sets, layers))[0], layers
        # facts among the inputs are a round more
        for colors, maximum in ((multiset, False), (over_sets, True)):
            assert outputs_against(run(layers, maximum, True), classes(colors, layers + 1))[0], layers
    assert not outputs_against(run(2, False, True), classes(multiset, 2))[0]
    assert len(np.unique(multiset.graph[3])) > len(np.unique(multiset.graph[1]))


@pytest.mark.parametrize("maximum", [False, True], ids=["sum", "maximum"])
@pytest.mark.parametrize("variant", ["folklore", "oblivious"])
def test_a_round_of_the_second_level_is_a_layer_over_pairs(variant, maximum):
    """A folklore layer composes two pairs over every entity, an oblivious one takes in the pairs that differ in one
    place, place by place. A network with maxima and a sum over the pairs separates no more than the rounds over sets.
    """
    task = ferry(TWO_CARS)
    states, _ = space(task)
    batch = encoding.FlatRelationEncoder(task, include_actions=False, goal_derivations=("plain",)).encode(states)
    tuples, rng, d = Tuples(batch), np.random.default_rng(2), 10
    label, left, right, own = (rng.normal(size=(20, d)), *(rng.normal(size=(d, d)) for _ in range(3)))
    same = rng.normal(size=d)
    weights = {name: rng.normal(size=(args.shape[1],) * 2 + (d, d)) for name, args in tuples.relations.items()}
    shift = {name: rng.normal(size=(args.shape[1],) * 2 + (d,)) for name, args in tuples.relations.items()}
    refined = wl.refine(batch, 3, 2, variant=variant, neighbors="set" if maximum else "multiset")
    take = np.max if maximum else np.sum
    for layers, facts_are_inputs in itertools.product(range(3), (False, True)):
        out = []
        for g in range(batch.num_graphs):
            base, n = tuples.sizes[g], tuples.sizes[g + 1] - tuples.sizes[g]
            z = label[tuples.label[base: base + n]]
            x = (z @ left)[:, None] + (z @ right)[None] + np.eye(n)[:, :, None] * same
            of_graph = [(relation, a) for relation, args in tuples.relations.items()
                        for a in args[tuples.graph[args[:, 0]] == g] - base]
            if facts_are_inputs:
                for relation, a in of_graph:
                    np.add.at(x, np.ix_(a, a), shift[relation])
            x = np.sin(x)
            for _ in range(layers):
                heard = np.full_like(x, -9.0) if maximum else np.zeros_like(x)
                for relation, a in of_graph if not facts_are_inputs else ():
                    message = np.einsum("pqij,pqj->i", weights[relation], x[a][:, a])
                    (np.maximum if maximum else np.add).at(heard, np.ix_(a, a), np.sin(message + shift[relation]))
                if variant == "folklore":
                    fold = take(np.sin((x @ left)[:, :, None] + (x @ right)[None]), axis=1)
                else:
                    fold = take(np.sin(x @ left), axis=1)[:, None] + take(np.sin(x @ right), axis=0)[None]
                x = np.sin(x @ own * 0.7 + heard + fold)
            out.append(x.sum((0, 1)))
        ids = [np.unique(row, return_inverse=True)[1] for row in refined.graph]
        if facts_are_inputs:  # a round more
            assert outputs_against(np.array(out), ids[layers + 1])[0], layers
            assert layers > 0 or not outputs_against(np.array(out), ids[layers])[0]
        else:
            equal, different = outputs_against(np.array(out), ids[layers])
            assert equal and (different or maximum), layers


# ------------------------------------------------------------------------------------------------ refusals


def test_refused_sets_and_labels(arena):  # noqa: F811
    batch = arena.encode([(3, False, [("e", (0, 1))]), (3, False, [("e", (0, 0))])], ARITIES)
    _, other = batch_of(text_task(BLOCKS), {})
    labelled = wl.hierarchy(batch, [0, 1])
    plain = wl.hierarchy(batch)
    for call, message in (
        (lambda: wl.hierarchy([]), "there is no batch"),
        (lambda: wl.hierarchy(iter([])), "there is no batch"),
        (lambda: wl.hierarchy([batch, other]), "batch 1: the schema is not that of the first batch"),
        (lambda: wl.hierarchy(batch, [0]), "1 labels for 2 items"),
        (lambda: wl.hierarchy(batch, [[0], [1]]), r"labels must have one value per item, .* shape \(2, 1\)"),
        (lambda: wl.conflicts([1, 2, 3], [0, 1]), "3 colours and 2 labels"),
        (lambda: wl.conflicts(np.array([4, 0], np.uint64), [0, 1]), "item 1 has the colour 0, which stands for no"),
        (lambda: wl.conflicts(wl.refine(batch, 1).graph, [0, 1]), r"colors must have one colour per item, .*\(2, 2\)"),
        (plain.pairs, r"pairs\(\) needs the labels"),
        (lambda: labelled.classes(3), "the hierarchy has no step k=3, its last one is k=1$"),
        (lambda: labelled.pairs(2, variant="oblivious"), "the hierarchy has no step k=2 oblivious, its last one is k="),
        (lambda: wl.hierarchy(batch, variant="oblivious").classes(2, variant="folklore"),
         "the hierarchy has no step k=2 folklore, its last one is k=2 oblivious$"),
        (lambda: plain.classes(variant="oblivious"), "variant='oblivious' needs the level k$"),
        (lambda: plain.classes(2, variant="owl"), "variant must be 'folklore' or 'oblivious', got 'owl'$"),
        (lambda: plain.classes(2, 1), "the level k=2 has its stable classes alone, no round 1"),
        (lambda: plain.classes(round=-1), "round must be at least 0, got -1"),
        (lambda: wl.hierarchy([batch, batch], ignore=("no",)), "batch 0: ignore names 'no'"),
    ):
        with pytest.raises(ValueError, match=f"^mymyr: wl: {message}"):
            call()
    for call, message in (
        (lambda: wl.hierarchy([batch, 3]), "batch 1: the batch must be a mymyr.encoding.FlatBatch"),
        (lambda: wl.hierarchy(None), "the batch must be a mymyr.encoding.FlatBatch"),
        (lambda: wl.hierarchy(batch, of=1), "of must be a string, not int"),
        (lambda: wl.conflicts([0.5, 1.5], [0, 1]), "colors must be an array of colours or class numbers, not of fl"),
        (lambda: plain.classes("1"), "k must be an int, not str"),
    ):
        with pytest.raises(TypeError, match=f"^mymyr: wl: {message}"):
            call()
    # class numbers begin at 0
    assert wl.conflicts([0, 0, 1], [0, 1, 0]).tolist() == [[0, 1]]
    assert wl.conflicts([], []).shape == (0, 2)


def test_a_graph_too_large_for_a_level_is_named(arena):  # noqa: F811
    cycles = [(5, False, [("e", (i, (i + 1) % 5)) for i in range(5)])] * 2
    small = arena.encode([(2, False, [])], ARITIES)
    batches = [small, arena.encode(cycles, ARITIES)]
    with pytest.raises(ValueError, match="^mymyr: wl: batch 1: graph 0 has 5 entities, k=2 takes graphs of up to 4"):
        wl.hierarchy(batches, max_entities=4)
    # a graph alone in its class is not refined further
    assert wl.hierarchy([small, arena.encode(cycles[:1], ARITIES)], max_entities=4).steps[-1].k == 2
    # nor is one whose entities all differ at the step before
    paths = arena.encode([(5, False, [("e", (i, i + 1)) for i in range(4)])] * 2, ARITIES)
    h = wl.hierarchy(paths, k=3, max_entities=4)
    assert list(map(place, h.steps))[-4:] == ABOVE and h.steps[-1].classes == 1
    # with k=3 the limit is that of level 3, and level 2 goes on to take larger graphs
    for limit in (2, 4):
        with pytest.raises(ValueError, match=f"^mymyr: wl: graph 0 has 5 entities, k=3 takes graphs of up to {limit}:"):
            wl.hierarchy(batches[1], k=3, max_entities=limit)
    twice = Arena(9).encode([BRAID, BRAID], ARITIES)
    with pytest.raises(ValueError, match="^mymyr: wl: graph 0 has 9 entities, k=2 takes graphs of up to 8:"):
        wl.hierarchy(twice, max_entities=8)
    h = wl.hierarchy(twice, k=3, max_entities=8)
    assert list(map(place, h.steps))[-4:] == ABOVE and h.steps == wl.hierarchy(twice, k=3).steps


def test_arrays_of_a_hierarchy_are_read_only(arena):  # noqa: F811
    batch = arena.encode([(3, False, []), (2, False, []), (3, False, [])], ARITIES)
    h = wl.hierarchy(batch, [0, 1, 2])
    for array in (h.classes(), h.classes(1, 0), h.same_graph):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 5
    assert isinstance(h.steps, tuple) and h.steps[0] == wl.Step(1, None, 0, 2, 1, 2, 1)
    with pytest.raises(AttributeError):
        h.steps[0].classes = 3
