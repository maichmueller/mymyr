"""Goals split by the previous state (``goal_added_satisfied`` and the other added and kept parts) in the relations, the
nodes and the targets of the flat encoders, against the reference of goal_nodes_reference.py, and the same batch from
every way of making one on the host: State lists and arrays, capacities, threads, collations, suites, the Simple graph,
the call signature, the torch operators and the JAX target."""

import json
import pickle
import random

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, text_task, walk
from goal_nodes_reference import Reference, graphs_of
from test_encoding import derived_words
from test_encoding_goal_nodes import TASKS, Rows, same_arrays

ADDED = ("added_satisfied", "added_unsatisfied")
KEPT = ("kept_satisfied", "kept_unsatisfied")
FOUR = ADDED + KEPT
FORMS = {
    "four-parts": dict(goal_derivations=FOUR, targets=("goal", "subgoal", "action")),
    "every-relation": dict(goal_derivations=("plain", "satisfied", "unsatisfied", *FOUR), targets=("goal", "subgoal")),
    "added-relations-alone": dict(goal_derivations=ADDED),
    "added-beside-divided": dict(goal_derivations=("satisfied", "unsatisfied", "added_satisfied"),
                                 targets=("goal_added_satisfied", "goal_unsatisfied", "subgoal")),
    "added-targets": dict(targets=("goal_added_satisfied", "goal_added_unsatisfied", "action")),
    "one-part": dict(goal_derivations=("added_unsatisfied",), targets=("goal_added_unsatisfied",)),
    "undivided-nodes": dict(goal_derivations=FOUR, nodes=("object", "goal_plain", "subgoal_plain"),
                            targets=("goal_kept_unsatisfied", "subgoal")),
    "kept-subgoals-arity0": dict(targets=("goal", "subgoal_kept_satisfied"), nullary="arity0"),
    "virtual-predicates": dict(goal_derivations=FOUR, targets=("goal_added_satisfied", "subgoal"),
                               predicate_virtual_nodes=True),
    "relation-major-omit": dict(goal_derivations=("plain", *FOUR), targets=("goal", "subgoal"), layout="relation",
                                index_dtype="int64", nullary="omit"),
}
MESSAGE = "this schema compares with a previous state: pass previous="


class PreviousRows(Rows):
    """Rows with a previous state each: the row itself, or any other one of its instance."""

    def __init__(self, tasks, seed, steps=5):
        super().__init__(tasks, seed, steps)
        rng = random.Random(seed + 1)
        of = [[k for k, other in enumerate(self.task_ids) if other == i] for i in range(len(tasks))]
        self.previous = [state if rng.random() < 0.2 else self.states[rng.choice(of[i])]
                         for state, i in zip(self.states, self.task_ids)]

    def part(self, chosen):
        """The rows ``chosen`` (a slice)."""
        part = PreviousRows.__new__(PreviousRows)
        part.table = self.table
        for name in ("states", "task_ids", "goals", "layers", "steps", "previous"):
            setattr(part, name, getattr(self, name)[chosen])
        return part

    def inputs(self, encoder, *names):
        given = super().inputs(encoder, *names)
        return {**given, "previous": self.previous} if encoder.reads_previous else given


@pytest.fixture(scope="module")
def rows_of():
    cache = {}

    def make(name):
        if name not in cache:
            cache[name] = PreviousRows([text_task(name)], seed=TASKS.index(name))
        return cache[name]

    return make


def beacons():
    """Rows of a table whose goals, those of the instances among them, have derived literals."""
    pddl = ROOT / "tests/data/pddl/beacons"
    return PreviousRows([mymyr.Task.from_pddl(pddl / "domain.pddl", pddl / name) for name in ("p01.pddl", "p02.pddl")],
                        seed=11)


def words_of(rows, states):
    """The rows ``states`` as words ``[N, W]``."""
    out = np.zeros((len(states), rows.table.words), np.uint64)
    for row, (state, i) in enumerate(zip(states, rows.task_ids, strict=True)):
        own = np.asarray(rows.table.tasks[i].encode([state]))
        out[row, : own.shape[1]] = own[0]
    return out


def derived_of(rows, states):
    """The derived words of the rows ``states``, ``[N, D]``."""
    out = np.zeros((len(states), rows.table.derived_words), np.uint64)
    for row, (state, i) in enumerate(zip(states, rows.task_ids, strict=True)):
        own = derived_words(rows.table.tasks[i], [state])[0, : out.shape[1]]
        out[row, : len(own)] = own
    return out


def check(encoder, rows, *names):
    inputs = rows.inputs(encoder, *names)
    batch = encoder.encode(rows.states, rows.task_ids, **inputs)
    actual = graphs_of(batch)
    for g, (got, want) in enumerate(zip(actual, Reference(encoder).encode(rows.states, rows.task_ids, **inputs),
                                        strict=True)):
        assert got == want, g
    assert graphs_of(encoding.FlatBatch.from_arrays(encoder.schema, batch.as_dict())) == actual
    return batch


def groups(batch):
    """The names of the target groups that the batch has."""
    return {batch.schema.target_group_names[code] for code in np.unique(np.asarray(batch.target_group))}


# ------------------------------------------------------------------------------------------------ what a batch holds


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", FORMS)
def test_the_parts_of_rows_equal_the_reference(rows_of, name, form):
    rows = rows_of(name)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    assert encoder.reads_previous and encoder.schema.reads_previous
    for names in ((), ("goals",), ("goals", "subgoals", "actions")):
        batch = check(encoder, rows, *names)
    if any(target.partition("_")[2] in FOUR for target in encoder.options["targets"]):
        assert any(group.partition("_")[2] in FOUR for group in groups(batch))


@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
def test_repeated_literals_and_histories_equal_the_reference(rows_of, policy):
    for name in TASKS[:3]:
        rows = rows_of(name)
        encoder = encoding.FlatRelationEncoder(
            rows.table, max_goal_level=2, repeated_literals=policy, history=True, goal_derivations=FOUR,
            targets=("goal", "subgoal_added_satisfied", "history"))
        check(encoder, rows, "goals", "subgoals", "history")


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
@pytest.mark.parametrize("form", FORMS)
def test_derived_literals_are_compared_by_their_truth_in_both_states(form):
    rows = beacons()
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    batch = check(encoder, rows)
    check(encoder, rows, "goals", "subgoals")
    # the derived words given for the states, the previous ones or both change nothing
    states, previous = words_of(rows, rows.states), words_of(rows, rows.previous)
    ids = np.asarray(rows.task_ids, np.int32)
    derived, before = derived_of(rows, rows.states), derived_of(rows, rows.previous)
    for given in ({}, {"derived": derived}, {"previous_derived": before},
                  {"derived": derived, "previous_derived": before}):
        same_arrays(batch, encoder.encode(states, ids, previous=previous, **given))


def test_a_state_that_is_its_own_previous_state_has_no_added_literals(rows_of):
    rows = rows_of("gripper__prob05")
    encoder = encoding.FlatRelationEncoder(rows.table, goal_derivations=FOUR, targets=("goal",))
    divided = encoding.FlatRelationEncoder(rows.table, targets=("goal",))
    batch, plain = encoder.encode(rows.states, previous=rows.states), divided.encode(rows.states)
    assert groups(batch) <= {"goal_kept_satisfied", "goal_kept_unsatisfied"}
    for name in ("entity_ref", "entity_offsets", "target_entity", "target_offsets"):
        assert np.array_equal(getattr(batch, name), getattr(plain, name))
    names = encoder.relation_names
    counts = np.asarray(batch.relation_counts).sum(axis=0)
    assert not any(count for name, count in zip(names, counts) if name.endswith(("[sat+]", "[sat-]")))


def test_a_goal_that_is_reached_is_newly_satisfied_once(rows_of):
    """Along the plan of an episode each goal is newly satisfied in the state that reaches it, and still satisfied
    after it."""
    task = text_task("blocks__probBLOCKS-8-0")
    rows = rows_of("blocks__probBLOCKS-8-0")
    states = walk(task, steps=120, seed=5, walks=1)
    encoder = encoding.FlatRelationEncoder(rows.table, targets=("goal_added_satisfied", "goal_added_unsatisfied"))
    batch = encoder.encode(states, previous=[states[0], *states[:-1]])
    changes = 0
    held = None
    for graph in graphs_of(batch):
        now = {ref for role, ref in graph.entities if role == "goal_satisfied"}
        group_of = {group: {graph.entities[e][1] for e, own in graph.targets if own == group}
                    for group in ("goal_added_satisfied", "goal_added_unsatisfied")}
        before = now if held is None else held
        assert group_of == {"goal_added_satisfied": now - before, "goal_added_unsatisfied": before - now}
        changes += len(now ^ before)
        held = now
    assert changes


# ------------------------------------------------------------------------------------------------ options


def test_names_codes_and_relations_of_the_parts():
    task = text_task("gripper__prob05")
    schema = encoding.EncodingSchema(task, goal_derivations=("plain", "satisfied", "unsatisfied", *FOUR),
                                     targets=("goal", "subgoal"), max_goal_level=1)
    own = [name for name in schema.relation_names if name.startswith("[+]at[g]")]
    assert own == sorted(own, key=str.encode)
    assert {name.removeprefix("[+]at[g]") for name in own} == {
        "", "[sat]", "[unsat]", "[sat+]", "[sat-]", "[sat=]", "[unsat=]"}
    assert {schema.relation_derivations[schema.relation_id(name)] for name in own} == {
        None, "satisfied", "unsatisfied", *FOUR}
    parts = [f"{kind}_{part}" for kind in ("goal", "subgoal") for part in ("satisfied", "unsatisfied", *FOUR)]
    divided = encoding.EncodingSchema(task, goal_derivations=FOUR, targets=("goal", "subgoal"), max_goal_level=1)
    assert [divided.entity_role_names.index(part) for part in parts] == list(range(9, 21))
    assert [divided.target_group_names.index(part) for part in parts] == list(range(5, 17))
    assert divided.options["targets"] == tuple(part for part in parts if part.partition("_")[2] in FOUR)
    assert not encoding.EncodingSchema(task, targets=("goal",)).reads_previous
    assert encoding.EncodingSchema(task, targets=("goal_kept_unsatisfied",)).reads_previous


@pytest.mark.parametrize("options", [
    dict(goal_derivations=("satisfied", "newly_satisfied")),
    dict(targets=("goal_added",)),
    dict(targets=("action_added_satisfied",)),
], ids=str)
def test_unknown_parts_are_refused(options):
    with pytest.raises(ValueError, match="mymyr: "):
        encoding.EncodingSchema(text_task("gripper__prob05"), **options)


def test_previous_states_are_given_where_they_are_compared_with(rows_of):
    rows = rows_of("gripper__prob05")
    encoder = encoding.FlatRelationEncoder(rows.table, targets=("goal_added_satisfied",))
    with pytest.raises(ValueError, match=f"{MESSAGE}, at the first state of an episode the states themselves"):
        encoder.encode(rows.states)
    with pytest.raises(ValueError, match="mymyr: "):
        encoder.encode(rows.states, previous=rows.previous[:-1])
    words = words_of(rows, rows.states)
    with pytest.raises(ValueError, match="mymyr: "):
        encoder.encode(words, previous=np.concatenate([words, words], axis=1))
    with pytest.raises(ValueError, match="mymyr: "):
        encoder.encode(words, previous_derived=np.zeros((len(words), 1), np.uint64))
    plain = encoding.FlatRelationEncoder(rows.table, targets=("goal",))
    with pytest.raises(ValueError, match="previous states are given, but no part of the goals"):
        plain.encode(rows.states, previous=rows.previous)
    empty = encoder.encode(words[:0], previous=words[:0])
    assert empty.num_graphs == 0


def test_explain_records_and_pickles_keep_the_parts(rows_of):
    rows = rows_of("gripper__prob05")
    for form in FORMS:
        encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=1, **FORMS[form])
        expected = encoder.encode(rows.states, previous=rows.previous)
        assert "previous" in str(encoder.explain())
        record = json.loads(json.dumps(encoding.schema_to_dict(encoder.schema)))
        rebuilt = encoding.schema_from_dict(record, rows.table)
        assert rebuilt.schema_fingerprint == encoder.schema_fingerprint
        assert rebuilt.relation_names == encoder.relation_names
        again = pickle.loads(pickle.dumps(encoder))
        assert again.schema_fingerprint == encoder.schema_fingerprint and again.reads_previous
        same_arrays(expected, again.encode(rows.states, previous=rows.previous))
    text = str(encoding.FlatRelationEncoder(rows.table, targets=("goal",), goal_derivations=FOUR).explain())
    for part in ("newly hold", "newly do not hold", "still hold", "still do not hold"):
        assert part in text, part
    assert "previous" not in str(encoding.FlatRelationEncoder(rows.table, targets=("goal",)).explain())


def test_the_names_and_the_helpers_of_the_targets_know_the_parts(rows_of):
    rows = rows_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatRelationEncoder(rows.table, goal_derivations=FOUR, targets=("goal", "action"))
    divided = encoding.FlatRelationEncoder(rows.table, targets=("goal", "action"))
    inputs = rows.inputs(encoder, "goals", "actions")
    batch = encoder.encode(rows.states, rows.task_ids, **inputs)
    inputs.pop("previous")
    plain = divided.encode(rows.states, rows.task_ids, **inputs)
    for name in ("goal", "goal_satisfied", "goal_unsatisfied", "action"):
        assert np.array_equal(encoding.target_mask(batch, name), encoding.target_mask(plain, name)), name
    masks = [np.asarray(encoding.target_mask(batch, f"goal_{part}")) for part in FOUR]
    assert np.array_equal(sum(mask.astype(int) for mask in masks), encoding.target_mask(batch, "goal").astype(int))
    assert all(mask.any() for mask in masks)
    with pytest.raises(ValueError, match="target_mask"):
        encoding.target_mask(plain, "goal_added_satisfied")
    slots = np.zeros(len(rows.states), np.int64)
    assert np.array_equal(encoding.goal_of_target(batch, slots), encoding.goal_of_target(plain, slots))
    assert (np.asarray(encoding.goal_of_target(batch, slots)) != -1).any()
    for g in range(len(rows.states)):
        assert encoder.entity_names(batch, g) == divided.entity_names(plain, g)


def extended(preset):
    """A definition that extends ``preset`` with a relation over object rows, and the rows' input."""
    spec = encoding.EncodingSpec.preset(**preset)
    pairs = spec.input.object_rows("pairs", arity=2)
    spec.relation("listed_pair", each=pairs, slots=pairs.objects)
    return spec


def pairs_of(rows):
    """The input ``pairs`` of :func:`extended`: up to two pairs of objects per row."""
    count = np.arange(len(rows.states), dtype=np.int32) % 3
    return {"pairs": (count, np.tile(np.array([[0, 1], [2, 0]], np.int32), (len(count), 1, 1)))}


def test_a_definition_extends_a_preset_that_reads_previous_states(rows_of):
    rows = rows_of("blocks__probBLOCKS-8-0")
    preset = dict(goal_derivations=FOUR, targets=("goal", "action"), max_goal_level=1)
    spec = extended(preset)
    encoder = encoding.FlatRelationEncoder(rows.table, spec=spec)
    assert encoder.schema.custom and encoder.reads_previous
    record = spec.to_dict()
    assert record["format"] == 2 and record["preset"]["goal_derivations"] == list(FOUR)
    assert encoding.EncodingSpec.from_dict(json.loads(json.dumps(record))) == spec
    names = [op["name"] for op in encoder.signature["operands"]]
    assert names.index("previous_derived") == names.index("previous") + 1 < names.index("pairs.count")
    assert [op["optional"] for op in encoder.signature["operands"] if "previous" in op["name"]] == [False, True]
    base = encoding.FlatRelationEncoder(rows.table, **preset)
    inputs = rows.inputs(base, "actions")
    batch = encoder.encode(rows.states, rows.task_ids, inputs=pairs_of(rows), **inputs)
    pairs = 0
    for got, want in zip(graphs_of(batch), graphs_of(base.encode(rows.states, rows.task_ids, **inputs)), strict=True):
        pairs += len(got.relations.pop("listed_pair", ()))
        assert got == want
    assert pairs == pairs_of(rows)["pairs"][0].sum()
    with pytest.raises(ValueError, match=MESSAGE):
        encoder.encode(rows.states, rows.task_ids, inputs=pairs_of(rows))
    # the name of the operand is taken only where the encoding has it
    clash = encoding.EncodingSpec.preset(**preset)
    clash.input.state_words("previous")
    with pytest.raises(ValueError, match="previous"):
        encoding.EncodingSchema(rows.table, spec=clash)
    free = encoding.EncodingSpec.preset(targets=("goal",))
    free.input.state_words("previous")
    assert not encoding.EncodingSchema(rows.table, spec=free).reads_previous


def test_state_words_of_an_input_may_be_a_slice_of_wider_rows(rows_of):
    """The words of an input are read from the first columns of wider rows, as the states are, in every word format."""
    rows = rows_of("blocks__probBLOCKS-8-0")
    spec = encoding.EncodingSpec()
    earlier = spec.input.state_words("earlier")
    on = spec.state.facts("on", arity=2) - earlier.facts("on", arity=2)
    spec.relation("added_on", each=on, slots=on.objects)
    encoder = encoding.FlatRelationEncoder(rows.table, spec=spec)
    words, before = words_of(rows, rows.states), words_of(rows, rows.previous)
    want = encoder.encode(words, inputs={"earlier": before})
    wide = np.concatenate([before, np.full((len(before), 2), 0xFF, np.uint64)], axis=1)
    width = before.shape[1]
    for given in (wide[:, :width], wide.view(np.int64)[:, :width], wide.view(np.uint32)[:, : 2 * width]):
        same_arrays(want, encoder.encode(words, inputs={"earlier": given}))
    for given in (np.repeat(before, 2, axis=1)[:, ::2], before[::-1]):  # columns apart, rows backwards
        with pytest.raises(TypeError, match="'earlier' must have contiguous rows of whole words"):
            encoder.encode(words, inputs={"earlier": given})


# ------------------------------------------------------------------------------------------------ every way to a batch


@pytest.mark.parametrize("form", FORMS)
def test_every_way_of_the_host_gives_the_same_batch(rows_of, form):
    rows = rows_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    inputs = rows.inputs(encoder, "goals", "subgoals", "actions")
    expected = encoder.encode(rows.states, rows.task_ids, **inputs)
    words, previous = words_of(rows, rows.states), words_of(rows, rows.previous)
    same_arrays(expected, encoder.encode(words, **{**inputs, "previous": previous}))
    # capacities
    need = dict(graphs=len(words), entities=len(expected.entity_role), args=len(expected.relation_args))
    if encoder.options["targets"]:
        need["targets"] = len(expected.target_entity)
    tight = encoder.encode(rows.states, rows.task_ids, capacities=need, **inputs)
    assert not tight.sizes["overflow"]
    same_arrays(expected, tight)
    short = encoder.encode(rows.states, rows.task_ids, capacities={**need, "args": need["args"] - 1}, **inputs)
    assert short.sizes["overflow"] and not np.asarray(short.relation_args).any()
    bounds = encoder.capacity_bounds(rows.table, len(words))
    assert all(bounds[unit] >= need[unit] for unit in need)
    # threads
    repeat = 1 + 1100 // len(words)
    many, before = np.concatenate([words] * repeat), np.concatenate([previous] * repeat)
    same_arrays(encoder.encode(many, previous=before, threads=1), encoder.encode(many, previous=before, threads=4))
    # a batch of parts
    half = len(words) // 2
    parts = [rows.part(slice(0, half)), rows.part(slice(half, None))]
    same_arrays(expected, encoding.collate([
        encoder.encode(part.states, part.task_ids, **part.inputs(encoder, "goals", "subgoals", "actions"))
        for part in parts]))


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
def test_a_suite_gives_each_domain_its_previous_states(rows_of):
    parts = [rows_of("blocks__probBLOCKS-8-0"), beacons(), rows_of("gripper__prob05")]
    suite = rl.TaskSuite([part.table for part in parts])
    encoder = encoding.SuiteEncoder(suite, goal_derivations=("satisfied", "unsatisfied", "added_satisfied"),
                                    targets=("goal", "action"))
    first = np.cumsum([0, *(len(part.table) for part in parts)])
    chosen = [(d, k) for d, part in enumerate(parts) for k in range(min(9, len(part.states)))]
    random.Random(3).shuffle(chosen)
    ids = np.array([first[d] + parts[d].task_ids[k] for d, k in chosen], np.int32)
    words, previous = (np.zeros((len(chosen), suite.words), np.uint64) for _ in range(2))
    for row, (d, k) in enumerate(chosen):
        words[row, : parts[d].table.words] = words_of(parts[d], parts[d].states)[k]
        previous[row, : parts[d].table.words] = words_of(parts[d], parts[d].previous)[k]
    lists = encoder.encode([parts[d].states[k] for d, k in chosen], ids, actions=True,
                           previous=[parts[d].previous[k] for d, k in chosen])
    arrays = encoder.encode(words, ids, actions=True, previous=previous)
    for d, part in enumerate(parts):
        own = [k for e, k in chosen if e == d]
        single = encoding.FlatRelationEncoder(part.table, **{
            name: encoder.encoders[d].options[name] for name in ("goal_derivations", "nodes", "targets")})
        expected = single.encode([part.states[k] for k in own], [part.task_ids[k] for k in own], actions=True,
                                 previous=[part.previous[k] for k in own])
        same_arrays(expected, lists.batches[d])
        same_arrays(expected, arrays.batches[d])
    with pytest.raises(ValueError, match=MESSAGE):
        encoder.encode(words, ids)
    with pytest.raises(ValueError, match="'previous' has"):
        encoder.encode(words, ids, previous=previous[1:])


def test_the_simple_graph_labels_the_parts(rows_of):
    rows = rows_of("blocks__probBLOCKS-8-0")
    options = dict(targets=("goal",), goal_derivations=FOUR, max_goal_level=1)
    both = encoding.FlatRelationEncoder(rows.table, outputs=("relations", "simple"), **options)
    simple = encoding.SimpleEncoder(rows.table, **options)
    goals = encoding.goal_masks(both, rows.goals, rows.task_ids)
    batch, alone = (e.encode(rows.states, previous=rows.previous, goals=goals) for e in (both, simple))
    names = both.schema.simple_label_names
    nodes, labels = np.asarray(batch.node_offsets), np.asarray(batch.node_label)
    assert np.array_equal(labels, np.asarray(alone.node_label))
    seen = set()
    for g, graph in enumerate(graphs_of(batch)):
        own = [names[label] for label in labels[nodes[g]:nodes[g + 1]]]
        assert own[: len(graph.entities)] == [role for role, _ in graph.entities]
        assert own[len(graph.entities):] == [n for n in both.relation_names for _ in graph.relations.get(n, ())]
        seen |= {role for role, _ in graph.entities}
    assert {f"goal_{part}" for part in FOUR} <= seen


# ------------------------------------------------------------------------------------------------ operators and targets


CALL_FORMS = ["four-parts", "added-beside-divided", "relation-major-omit"]


def call_case(rows, form):
    """An encoder with the words of its rows and previous rows, and the capacity batch that a call gives."""
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    words, previous = words_of(rows, rows.states), words_of(rows, rows.previous)
    ids = np.asarray(rows.task_ids, np.int32)
    exact = encoder.encode(words, ids, previous=previous)
    capacities = dict(graphs=len(words), entities=len(exact.entity_role) + 3, args=len(exact.relation_args) + 5,
                      targets=len(exact.target_entity) + 2)
    host = encoder.encode(words, ids, previous=previous, capacities=capacities)
    return encoder, words, previous, ids, capacities, exact, host


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("form", CALL_FORMS)
def test_the_torch_operator_on_the_cpu_equals_the_host(rows_of, form):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    from mymyr.encoding import _call
    from torch._subclasses.fake_tensor import FakeTensorMode

    encoder, words, previous, ids, capacities, exact, host = call_case(rows_of("blocks__probBLOCKS-8-0"), form)
    rows, before = (torch.from_numpy(a.view(np.int64).copy()) for a in (words, previous))
    by_encode = encoder.encode(rows, torch.from_numpy(ids), previous=before)
    for name, value in exact.as_dict().items():
        if np.ndim(value):
            assert np.array_equal(np.asarray(getattr(by_encode, name)), value), name
    template = _call.template(encoder)
    assert {"previous", "previous_derived"} <= set(template.names)
    sizes = list(_call.capacities_of(encoder, capacities))
    handle = rt.register(encoder)
    try:
        def call(states, earlier):
            slots = _call.operands(None, states, torch.from_numpy(ids), previous=earlier, of=template)
            return torch.ops.mymyr.encode_flat_v2(handle, slots, sizes)

        eager = call(rows, before)
        slots = _call.operands(encoder, rows, torch.from_numpy(ids), previous=before)
        names = template.variant(tuple(s is not None for s in slots), "words", "words").names
        for name, out in zip(names[:-1], eager):
            assert out.numpy().tobytes() == np.ascontiguousarray(getattr(host, name)).tobytes(), name
        with FakeTensorMode(allow_non_fake_inputs=True) as mode:
            fake = call(mode.from_tensor(rows), mode.from_tensor(before))
        assert [(f.shape, f.dtype) for f in fake] == [(r.shape, r.dtype) for r in eager]
        torch._dynamo.reset()
        compiled = torch.compile(lambda a, b: torch.ops.mymyr.encode_flat_v2(
            handle, [a if k == template.index["states"] else b if k == template.index["previous"] else s
                     for k, s in enumerate(slots)], sizes), fullgraph=True, backend="aot_eager")(rows, before)
        assert all(torch.equal(a, b) for a, b in zip(compiled, eager, strict=True))
        with pytest.raises(ValueError, match=MESSAGE):
            _call.operands(encoder, rows)
    finally:
        rt.unregister(handle)
        torch._dynamo.reset()


@pytest.mark.parametrize("form", CALL_FORMS)
def test_the_jax_target_on_the_cpu_equals_the_host(rows_of, form):
    check_jax(rows_of("blocks__probBLOCKS-8-0"), form, "cpu")


def check_jax(rows, form, platform):
    """The FFI target on ``platform``: eager, under jit, in a scan and vmapped, as the host's capacity batches."""
    jax = pytest.importorskip("jax")
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("built without the XLA FFI headers")
    import mymyr.encoding.jax as ej
    from test_encoding_history_actions_jax import put, same_batch, x64

    with x64(FORMS[form].get("index_dtype") == "int64"):
        encoder, words, previous, ids, capacities, exact, host = call_case(rows, form)
        handle = ej.register(encoder)
        try:
            states, before, tasks = (put(a, platform) for a in (words, previous, ids))
            same_batch(exact, ej.encode(encoder, states, tasks, previous=before))
            encode = jax.jit(lambda s, b: ej.encode(handle, s, tasks, previous=b, capacities=capacities))
            same_batch(host, encode(states, before))
            turned, turned_previous = words[::-1].copy(), previous[::-1].copy()
            backwards = encoder.encode(turned, ids, previous=turned_previous, capacities=capacities)
            same_batch(backwards, encode(put(turned, platform), put(turned_previous, platform)))
            # two batches: the rows and the rows backwards, one after the other and side by side
            pair = [put(np.stack([a, a[::-1]]), platform) for a in (words, previous)]
            _, scanned = jax.lax.scan(lambda carry, x: (carry, encode(*x)), 0, tuple(pair))
            mapped = jax.vmap(encode)(*pair)
            for batches in (scanned, mapped):
                for k, want in enumerate((host, backwards)):
                    same_batch(want, jax.tree_util.tree_map(lambda x: x[k], batches))
            for given, message in (({}, MESSAGE), ({"previous": before[:-1]}, "shape of 'states'")):
                with pytest.raises(ValueError, match=message):
                    ej.encode(encoder, states, tasks, capacities=capacities, **given)
        finally:
            ej.unregister(handle)
            jax.clear_caches()


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
def test_the_jax_target_evaluates_or_takes_the_derived_words_of_both_states():
    check_jax_derived("cpu")


def check_jax_derived(platform):
    pytest.importorskip("jax")
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("built without the XLA FFI headers")
    import mymyr.encoding.jax as ej
    from test_encoding_history_actions_jax import put, same_batch

    rows = beacons()
    encoder = encoding.FlatRelationEncoder(rows.table, goal_derivations=FOUR, targets=("goal",))
    words, previous = words_of(rows, rows.states), words_of(rows, rows.previous)
    ids = np.asarray(rows.task_ids, np.int32)
    derived, before = derived_of(rows, rows.states), derived_of(rows, rows.previous)
    host = encoder.encode(words, ids, previous=previous)
    given = {"derived": put(derived, platform), "previous_derived": put(before, platform)}
    try:
        for chosen in ((), ("derived",), ("previous_derived",), ("derived", "previous_derived")):
            batch = ej.encode(encoder, put(words, platform), put(ids, platform), previous=put(previous, platform),
                              **{name: given[name] for name in chosen})
            same_batch(host, batch)
    finally:
        ej.unregister(encoder)


# ------------------------------------------------------------------------------------------------ streams


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("form", ["four-parts", "relation-major-omit"])
def test_a_stream_keeps_the_previous_state_of_each_row(form, derived):
    """Appends of arrays with their previous states, derived words and goals flush to one encode of the rows; the arrays
    may be written once an append has returned."""
    rows = beacons()
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=1, **FORMS[form])
    words, before = words_of(rows, rows.states), words_of(rows, rows.previous)
    ids = np.asarray(rows.task_ids, np.int32)
    given = {"derived": derived_of(rows, rows.states), "previous_derived": derived_of(rows, rows.previous)}
    given = given if derived else {}
    want = encoder.encode(words, ids, previous=before, **given)
    stream = encoder.stream()
    for _ in range(2):
        for part in (slice(0, 3), slice(3, 3), slice(3, None)):
            copies = [x[part].copy() for x in (words, ids, before)]
            stream.append(copies[0], copies[1], previous=copies[2], **{k: v[part] for k, v in given.items()})
            for x in copies:
                x[...] = 0
        same_arrays(want, stream.flush())
    stream.append(rows.states, rows.task_ids, previous=rows.previous)  # States, as encode takes them
    same_arrays(encoder.encode(rows.states, rows.task_ids, previous=rows.previous), stream.flush())
    with pytest.raises(ValueError, match=MESSAGE):
        stream.append(words, ids)
    with pytest.raises(ValueError, match="previous"):
        encoding.FlatRelationEncoder(rows.table).stream().append(words, ids, previous=before)
    assert len(stream) == 0


def test_a_mutable_stream_updates_the_previous_states_with_the_rows(rows_of):
    rows = rows_of("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=1, **FORMS["four-parts"])
    words, before = words_of(rows, rows.states), words_of(rows, rows.previous)
    stream, row = encoder.mutable_stream(), {}  # the row of each index
    for call, indices, picked in (("append", [5, 2, 9, -1], [0, 1, 2, 3]), ("update", [9, 5], [4, 5]),
                                  ("append", [3], [6])):
        getattr(stream, call)(indices, words[picked], previous=before[picked])
        row.update(zip(indices, picked))
    stream.remove([2])
    del row[2]
    order = [row[index] for index in sorted(row)]
    want = encoder.encode(words[order], previous=before[order])
    same_arrays(want, stream.flush())
    same_arrays(want, stream.flush())  # the rows stay
    for call in (stream.append, stream.update):
        with pytest.raises(ValueError, match=MESSAGE):
            call([7 if call == stream.append else 9], words[:1])
