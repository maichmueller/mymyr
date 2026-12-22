"""The CPU executor of relation definitions: encode(inputs=...), capacities, batch views, against an oracle.

The oracle below is written from the definition's semantics alone: the facts of a predicate in ascending slot order
(a difference or intersection of two snapshots the same), object rows in input order with duplicates, and per
sequence the newest min(count, keep_last) items of its logical window (oldest first), their pairs (j + left,
j + right) and their entities after the graph's objects.
"""

import random

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from mymyr.encoding import EncodingSpec, FlatBatch, FlatRelationEncoder, SequenceRing, collate

from conftest import ROOT, walk

if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)

BLOCKS = ROOT / "tests" / "data" / "pddl" / "blocks"
PHILOSOPHERS = ROOT / "tests" / "data" / "pddl" / "philosophers"
KEEP = 3


def five_blocks_problem(path):
    path.write_text("(define (problem five) (:domain BLOCKS) (:objects e d c b a)\n"
                    "(:init (clear a) (ontable e) (on a b) (on b c) (on c d) (on d e) (handempty))\n"
                    "(:goal (and (on e a))))\n")
    return path


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    problems = [BLOCKS / "smedium.pddl", BLOCKS / "probBLOCKS-8-0.pddl",
                five_blocks_problem(tmp_path_factory.mktemp("blocks") / "five.pddl")]
    return rl.TaskTable([mymyr.Task.from_pddl(BLOCKS / "domain.pddl", p).frozen() for p in problems])


def definition(spec=None):
    """Snapshot differences and intersections, object rows (one optional), and a trace whose retained items are
    entities with two fields, read by several relations."""
    spec = EncodingSpec() if spec is None else spec
    h = {}
    previous = h["previous"] = spec.input.state_words("previous")
    on = spec.state.facts("on", arity=2)
    new_on = on - previous.facts("on", arity=2)
    kept_on = on & previous.facts("on", arity=2)
    h["added_on"] = spec.relation("added_on", each=new_on, slots=new_on.objects)
    h["kept_on"] = spec.relation("kept_on", each=kept_on, slots=kept_on.objects)
    clear = spec.state.facts("clear", arity=1)
    h["clear_now"] = spec.relation("clear_now", each=clear, slots=clear.objects)
    candidates = h["candidates"] = spec.input.object_rows("candidates", arity=2)
    h["proposed"] = spec.relation("proposed", each=candidates, slots=candidates.objects)
    h["proposed_twice"] = spec.relation("proposed_twice", each=candidates, slots=(candidates.objects, candidates.objects))
    picks = h["picks"] = spec.input.object_rows("picks", arity=1, optional=True)
    h["picked"] = spec.relation("picked", each=picks, slots=picks.objects)
    trace = h["trace"] = spec.input.sequence("trace", keep_last=KEEP)
    step = h["step"] = spec.entities("step", each=trace, ref=trace.source_index,
                                     fields={"dt": trace.field("dt"), "act": trace.field("act")})
    h["step_item"] = spec.relation("step_item", each=trace, slots=step[trace.item])
    pair = trace.pairs(0, 1)
    h["next_step"] = spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    back = trace.pairs(2, 0)
    h["skip_back"] = spec.relation("skip_back", each=back, slots=(step[back.left], step[back.right]))
    wide = trace.pairs(0, 2)
    h["triple"] = spec.relation("triple", each=wide, slots=(step[wide.left], step[wide.right], step[wide.left]))
    return spec, h


CUSTOM = ("added_on", "kept_on", "clear_now", "proposed", "proposed_twice", "picked", "step_item", "next_step",
          "skip_back", "triple")


def facts(state, predicate):
    """The facts of `predicate` in `state`, in ascending slot order, as object index tuples."""
    atoms = [a for a in state.atoms() if a.predicate.name == predicate]
    return [tuple(a.object_indices) for a in sorted(atoms, key=lambda a: a.slot)]


def oracle(rows, natives=None):
    """Per graph: its entity count, the step entities' refs and fields, and each custom relation's tuples
    (graph-local entity ids). The collection's entities follow the graph's native ones (`natives`, its objects unless
    given)."""
    out = []
    for g, row in enumerate(rows):
        n = row["objects"] if natives is None else natives[g]
        previous = set(facts(row["previous"], "on")) if row["previous"] is not None else set()
        on = facts(row["state"], "on")
        count, items = row["trace_count"], row["trace_items"]
        used = min(count, KEEP)
        start = count - used
        retained = items[start:count]
        ids = [n + j for j in range(used)]
        pairs = lambda l, r: [(j + l, j + r) for j in range(max(used - max(l, r), 0))]  # noqa: E731
        rows_of = lambda c, objects: [tuple(objects[k]) for k in range(c)]  # noqa: E731
        candidates = rows_of(row["cand_count"], row["cand_objects"])
        tuples = {
            "added_on": [f for f in on if f not in previous],
            "kept_on": [f for f in on if f in previous],
            "clear_now": facts(row["state"], "clear"),
            "proposed": candidates,
            "proposed_twice": [c + c for c in candidates],
            "picked": rows_of(row["pick_count"], row["pick_objects"]) if row["pick_count"] is not None else [],
            "step_item": [(i,) for i in ids],
            "next_step": [(ids[a], ids[b]) for a, b in pairs(0, 1)],
            "skip_back": [(ids[a], ids[b]) for a, b in pairs(2, 0)],
            "triple": [(ids[a], ids[b], ids[a]) for a, b in pairs(0, 2)],
        }
        out.append({"entities": n + used, "refs": list(range(start, count)), "step": ids,
                    "dt": [it[0] for it in retained], "act": [it[1] for it in retained], "tuples": tuples})
    return out


def decoded(batch):
    """The batch per graph (on the host or the device), decoded through its views, with graph-local entity ids."""
    arrays = batch.as_dict("numpy")
    offsets = np.asarray(arrays["entity_offsets"]).astype(np.int64)
    refs = np.asarray(arrays["entity_ref"]).astype(np.int64)
    views = {name: batch.relation(name).decode() for name in CUSTOM}
    for name in CUSTOM:
        assert batch.relation(name).counts().tolist() == [len(t) for t in views[name]]
    step = batch.collection("step").decode()
    out = []
    for g in range(len(offsets) - 1):
        base, end = offsets[g], offsets[g + 1]
        ids = (step[g]["entity"] - base).tolist()
        out.append({"entities": int(end - base), "refs": refs[step[g]["entity"]].tolist(), "step": ids,
                    "dt": step[g]["dt"].tolist(), "act": step[g]["act"].tolist(),
                    "tuples": {name: [tuple((t - base).tolist()) for t in views[name][g]] for name in CUSTOM}})
    return out


def random_rows(table, rng, graphs, H, K, picks):
    """Rows over the table's instances in random order, each with a random reachable state, a previous state (or
    none), candidate rows (padding poisoned), picks (or none at all) and a trace window of H items."""
    tasks = [table[i] for i in range(len(table))]
    rows = []
    for _ in range(graphs):
        instance = rng.randrange(len(tasks))
        task = tasks[instance]
        n = len(task.objects)
        walk = [task.initial_state]
        for _ in range(rng.randrange(6)):
            successors = walk[-1].successors()
            if successors:
                walk.append(rng.choice(successors)[1])
        count = rng.randint(0, K)
        objects = [[rng.randrange(n), rng.randrange(n)] if k < count else [-5, 1 << 20] for k in range(K)]
        if count and rng.random() < 0.3:
            objects[count - 1] = list(objects[0])  # a duplicate row
        pick_count = rng.randint(0, 2) if picks else None
        trace_count = rng.randint(0, H)
        rows.append({
            "instance": instance, "objects": n, "state": walk[-1],
            "previous": rng.choice(walk) if rng.random() < 0.8 else None,
            "cand_count": count, "cand_objects": objects,
            "pick_count": pick_count, "pick_objects": [[rng.randrange(n)], [rng.randrange(n)]],
            "trace_count": trace_count,
            "trace_items": [(rng.randrange(-100, 100), rng.randrange(1000)) for _ in range(H)],
            "head": rng.randrange(H) if H else 0,
        })
    return rows


def snapshot_definition():
    """The facts of every fluent predicate newly true since a previous state: a definition without collections."""
    snapshot = EncodingSpec()
    previous = snapshot.input.state_words("previous")
    fluent = snapshot.each_domain_predicate(static=False, derived=False)
    newly = snapshot.state.facts(fluent) - previous.facts(fluent)
    snapshot.relation("added_" + fluent.name, each=newly, slots=newly.objects)
    return snapshot


def call_inputs(h, rows, H, K, ring, width):
    """The `inputs` of encode for `rows`: handles and names mixed, the trace oldest first or in the ring layout."""
    G = len(rows)
    previous = np.zeros((G, width), np.uint64)
    for g, row in enumerate(rows):
        if row["previous"] is not None:
            words = np.asarray(row["previous"].words)
            previous[g, :len(words)] = words
    cand_count = np.array([r["cand_count"] for r in rows], np.int32)
    cand_objects = np.array([r["cand_objects"] for r in rows], np.int64).reshape(G, K, 2)  # converted to int32
    count = np.array([r["trace_count"] for r in rows], np.int32)
    head = np.array([r["head"] for r in rows], np.int32)
    dt = np.full((G, H), -7, np.int32)
    act = np.full((G, H), -7, np.int32)
    for g, row in enumerate(rows):
        for p in range(row["trace_count"]):
            slot = (row["head"] + p) % H if ring else p
            dt[g, slot], act[g, slot] = row["trace_items"][p]
    inputs = {h["previous"]: previous, "candidates": (cand_count, cand_objects)}
    if rows and rows[0]["pick_count"] is not None:
        inputs["picks"] = {"count": np.array([r["pick_count"] for r in rows], np.int32),
                           "objects": np.array([r["pick_objects"] for r in rows], np.int32)}
    else:
        inputs["picks"] = None
    if ring:
        inputs[h["trace"]] = SequenceRing(count, head, dt=dt, act=act)
    else:
        inputs["trace"] = (count, act, dt)  # the fields in name order
    return inputs


@pytest.mark.parametrize("physical", [{}, {"layout": "relation", "index_dtype": "int64"}])
@pytest.mark.parametrize("seed", range(4))
def test_randomized_batches_match_the_oracle(table, physical, seed):
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec, **physical)
    width = table.words
    rng = random.Random(seed)
    for H, K in ((0, 0), (1, 1), (2, 3), (5, 2)):
        for ring in (False, True):
            rows = random_rows(table, rng, 9, H, K, picks=rng.random() < 0.5)
            ids = np.array([r["instance"] for r in rows], np.int32)
            states, inputs = [r["state"] for r in rows], call_inputs(h, rows, H, K, ring, width)
            batch = encoder.encode(states, task_ids=ids, inputs=inputs)
            assert decoded(batch) == oracle(rows), (H, K, ring)
            threaded = encoder.encode(states, task_ids=ids, inputs=inputs, threads=4)  # graph ranges per worker
            assert decoded(threaded) == decoded(batch), (H, K, ring)


def test_the_relations_of_a_preset_keep_their_tuples_beside_the_definitions(table):
    preset = EncodingSpec.preset(goal_derivations=())
    spec, h = definition(preset)
    custom = FlatRelationEncoder(table, spec=spec)
    native = FlatRelationEncoder(table, goal_derivations=())
    width = table.words
    rows = random_rows(table, random.Random(11), 12, 4, 2, picks=True)
    states, ids = [r["state"] for r in rows], np.array([r["instance"] for r in rows], np.int32)
    batch = custom.encode(states, task_ids=ids, inputs=call_inputs(h, rows, 4, 2, False, width))
    plain = native.encode(states, task_ids=ids)
    got_offsets = np.asarray(batch.entity_offsets).astype(np.int64)
    want_offsets = np.asarray(plain.entity_offsets).astype(np.int64)
    assert decoded(batch) == oracle(rows, natives=np.diff(want_offsets).tolist())
    for name in native.relation_names:
        got, want = batch.relation(name).decode(), plain.relation(name).decode()
        for g in range(len(rows)):
            assert np.array_equal(got[g] - got_offsets[g], want[g] - want_offsets[g]), (name, g)


def test_capacities_bound_the_batch_and_one_less_unit_overflows(table):
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    width = table.words
    rng = random.Random(5)
    rows = random_rows(table, rng, 6, 5, 3, picks=True)
    for row in rows:  # every row at its bound
        n = row["objects"]
        row["trace_count"], row["cand_count"] = 5, 3
        row["cand_objects"] = [[rng.randrange(n), rng.randrange(n)] for _ in range(3)]
    states, ids = [r["state"] for r in rows], np.array([r["instance"] for r in rows], np.int32)
    inputs = call_inputs(h, rows, 5, 3, False, width)
    bounds = encoder.capacity_bounds(table, 6, actions=False,
                                     input_shapes={"candidates": 3, h["picks"]: (6, 2, 1), h["trace"]: (6, 5)})
    assert bounds["collections"] == {"step": 6 * KEEP} and bounds.exact["collections"]
    caps = {k: v for k, v in bounds.items() if k in ("graphs", "entities", "args", "collections")}
    bounded = encoder.encode(states, task_ids=ids, inputs=inputs, capacities=caps)
    assert not bounded.sizes["overflow"] and decoded(bounded) == oracle(rows)
    words = np.asarray(bounded.as_dict()["sizes"])
    assert words.tolist()[5:] == [0, 6 * KEEP] and bounded.sizes["collections"] == {"step": 6 * KEEP}
    exact = {"graphs": 6, "entities": int(words[0]), "args": int(words[2]), "collections": {"step": 6 * KEEP}}
    assert decoded(encoder.encode(states, task_ids=ids, inputs=inputs, capacities=exact)) == oracle(rows)
    for less in ({"entities": exact["entities"] - 1}, {"args": exact["args"] - 1},
                 {"collections": {h["step"]: 6 * KEEP - 1}}):
        batch = encoder.encode(states, task_ids=ids, inputs=inputs, capacities={**exact, **less})
        assert batch.sizes["capacity_overflow"] and batch.sizes["overflow"], less
        arrays = batch.as_dict()
        assert np.asarray(arrays["sizes"]).tolist() == words.tolist()[:5] + [1, 6 * KEEP]
        assert all(not np.asarray(v).any() for k, v in arrays.items() if k != "sizes" and np.ndim(v) > 0), less
    with pytest.raises(ValueError, match="needs the key 'collections'"):
        encoder.encode(states, task_ids=ids, inputs=inputs, capacities={k: exact[k] for k in ("graphs", "entities", "args")})


def test_a_batch_encoded_into_again_has_the_changed_inputs(table):
    """Capture once, change masks, counts, object ids and window lengths in place, encode into the same batch."""
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    width = table.words
    rng = random.Random(3)
    rows = random_rows(table, rng, 5, 4, 2, picks=False)
    states, ids = [r["state"] for r in rows], np.array([r["instance"] for r in rows], np.int32)
    inputs = call_inputs(h, rows, 4, 2, True, width)
    caps = {"graphs": 5, "entities": 5 * 12, "args": 5 * 200, "collections": {"step": 5 * KEEP}}
    batch = encoder.encode(states, task_ids=ids, inputs=inputs, capacities=caps)
    assert decoded(batch) == oracle(rows)
    changed = random_rows(table, rng, 5, 4, 2, picks=False)
    for row, new in zip(rows, changed):
        n = row["objects"]
        new.update(instance=row["instance"], objects=n, state=row["state"],
                   previous=rng.choice([None, row["state"], row["previous"]]))
        new["cand_objects"] = [[rng.randrange(n), rng.randrange(n)] if k < new["cand_count"] else [-5, 1 << 20]
                               for k in range(2)]
    again = call_inputs(h, changed, 4, 2, True, width)
    for key, value in again.items():  # write the new values into the captured arrays
        if value is None:
            continue
        old = inputs[key]
        if isinstance(value, SequenceRing):
            for a, b in ((old.count, value.count), (old.head, value.head), (old.fields["dt"], value.fields["dt"]),
                         (old.fields["act"], value.fields["act"])):
                a[...] = b
        elif isinstance(value, tuple):
            for a, b in zip(old, value):
                a[...] = b
        else:
            old[...] = value
    assert encoder.encode(states, task_ids=ids, inputs=inputs, capacities=caps, into=batch) is batch
    assert decoded(batch) == oracle(changed)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_batch_without_rows_needs_no_inputs(table, dev):
    """No row reads an input: a call of no rows may leave the inputs out, or give arrays without rows (a tensor
    without elements has no address)."""
    from test_rl_table import gpu_device

    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    states, ids = np.zeros((0, table.words), np.uint64), np.zeros(0, np.int32)

    def tensors(value):
        if isinstance(value, SequenceRing):
            return SequenceRing(tensors(value.count), tensors(value.head),
                                **{name: tensors(field) for name, field in value.fields.items()})
        if isinstance(value, tuple):
            return tuple(tensors(x) for x in value)
        if value is None:
            return None
        return torch.from_numpy(value.view(np.int64) if value.dtype == np.uint64 else value.astype(np.int32)).to(device)

    inputs = call_inputs(h, [], 4, 2, True, table.words)
    expected = encoder.encode(states, task_ids=ids, inputs=inputs)
    assert expected.num_graphs == 0
    given = {key: tensors(value) for key, value in inputs.items()}
    for some in (given, {}, None, *({key: value} for key, value in given.items())):
        batch = encoder.encode(tensors(states), task_ids=tensors(ids), inputs=some)
        for name, value in expected.as_dict("numpy").items():
            assert np.array_equal(batch.as_dict("numpy")[name], value), name


def test_malformed_inputs_raise_naming_the_row_and_the_input(table):
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    width = table.words
    rows = random_rows(table, random.Random(2), 3, 4, 2, picks=False)
    states, ids = [r["state"] for r in rows], np.array([r["instance"] for r in rows], np.int32)

    def refused(edit, message, error=ValueError):
        inputs = call_inputs(h, rows, 4, 2, True, width)
        edit(inputs)
        with pytest.raises(error, match=message):
            encoder.encode(states, task_ids=ids, inputs=inputs)

    refused(lambda i: i[h["trace"]].count.__setitem__(1, 5), r"the input 'trace' of row 1 has the count 5, outside \[0, 4\]")
    refused(lambda i: i[h["trace"]].count.__setitem__(0, -1), "the count -1")
    refused(lambda i: i[h["trace"]].head.__setitem__(2, 4), r"the input 'trace' of row 2 has the ring head 4, outside \[0, 4\)")
    refused(lambda i: i["candidates"][0].__setitem__(0, 3), "the input 'candidates' of row 0 has the count 3")
    n0 = rows[0]["objects"]

    def bad_object(i):
        i["candidates"][0][0] = 1
        i["candidates"][1][0, 0] = (0, n0)

    refused(bad_object, f"has the object {n0} in column 1 of its live row 0")
    refused(lambda i: i[h["trace"]].fields.pop("act"), "the field 'act' of the input 'trace' is missing")
    refused(lambda i: i.pop(h["previous"]), "the input 'previous' is required")
    refused(lambda i: i.update(unknown=None), "the definition has no input 'unknown'")
    refused(lambda i: i.update({h["step"]: None}), "is an input of the definition, not 'step'", TypeError)
    other, oh = definition()
    refused(lambda i: i.update({oh["candidates"]: i.pop("candidates")}), "belongs to another definition")
    with pytest.raises(ValueError, match="binds no relation definition with inputs"):
        FlatRelationEncoder(table).encode(states, task_ids=ids, inputs={"trace": None})


@pytest.mark.parametrize("ring", [False, True])
def test_partial_batches_collate_to_one_encode_and_read_back(table, ring):
    """Collating the batches of slices of the rows gives the batch of all rows, collections and their fields
    included; from_arrays reads a batch back, checked against the schema's contract and size words."""
    spec, h = definition()
    encoder = FlatRelationEncoder(table, spec=spec)
    rows = random_rows(table, random.Random(4), 7, 4, 2, picks=False)
    states, ids = [r["state"] for r in rows], np.array([r["instance"] for r in rows], np.int32)

    def encode(a, b):
        return encoder.encode(states[a:b], task_ids=ids[a:b], inputs=call_inputs(h, rows[a:b], 4, 2, ring, table.words))

    whole = encode(0, 7)
    joined = collate([encode(0, 2), encode(2, 3), encode(3, 7)])
    expected, got = whole.as_dict(), joined.as_dict()
    assert sorted(expected) == sorted(got)
    for key, value in expected.items():
        assert np.array_equal(np.asarray(got[key]), np.asarray(value)), key
    assert decoded(joined) == oracle(rows)
    back = FlatBatch.from_arrays(encoder.schema, expected)
    for key, value in back.as_dict().items():
        assert np.array_equal(np.asarray(value), np.asarray(expected[key])), key
    changed = dict(expected, sizes=np.asarray(expected["sizes"]).copy())
    changed["sizes"][6] += 1
    with pytest.raises(ValueError, match="size words of the batch"):
        FlatBatch.from_arrays(encoder.schema, changed)
    shuffled = dict(expected, step_entity=np.asarray(expected["step_entity"])[::-1].copy())
    with pytest.raises(ValueError, match="step_entity of graph 0 does not list its entities in order"):
        FlatBatch.from_arrays(encoder.schema, shuffled)
    missing = {k: v for k, v in expected.items() if k != "step_dt"}
    with pytest.raises(ValueError, match="has no 'step_dt'"):
        FlatBatch.from_arrays(encoder.schema, missing)


@pytest.mark.parametrize("physical", [{}, {"layout": "relation", "index_dtype": "int64"}])
@pytest.mark.parametrize("ring", [False, True])
def test_a_definition_of_a_collection_alone_writes_its_entities_and_fields(table, physical, ring):
    """A definition without relations, its trace's retained items the entities of a collection: each graph has its
    objects and the collection's entities after them, with their fields, eagerly and within capacities."""
    spec = EncodingSpec()
    trace = spec.input.sequence("trace", keep_last=KEEP)
    spec.entities("step", each=trace, ref=trace.source_index, fields={"dt": trace.field("dt"), "act": trace.field("act")})
    custom = FlatRelationEncoder(table, spec=spec, **physical)
    rows = random_rows(table, random.Random(f"alone-{ring}"), 7, 5, 1, picks=False)
    words = np.zeros((len(rows), table.words), np.uint64)
    for g, row in enumerate(rows):
        state = np.asarray(row["state"].words)
        words[g, :len(state)] = state
    ids = np.array([r["instance"] for r in rows], np.int32)
    trace_input = call_inputs({"previous": None, "trace": trace}, rows, 5, 1, ring, table.words)[
        trace if ring else "trace"]
    expected = [{key: graph[key] for key in ("entities", "refs", "step", "dt", "act")} for graph in oracle(rows)]
    eager = custom.encode(words, ids, inputs={trace: trace_input})
    bounded = custom.encode(words, ids, inputs={trace: trace_input},
                            capacities={"graphs": 8, "entities": 400, "args": 4000, "collections": {"step": 30}})
    for batch in (eager, bounded):
        arrays = batch.as_dict("numpy")
        offsets = np.asarray(arrays["entity_offsets"]).astype(np.int64)
        refs = np.asarray(arrays["entity_ref"]).astype(np.int64)
        step = batch.collection("step").decode()
        got = [{"entities": int(offsets[g + 1] - offsets[g]), "refs": refs[step[g]["entity"]].tolist(),
                "step": (step[g]["entity"] - offsets[g]).tolist(), "dt": step[g]["dt"].tolist(),
                "act": step[g]["act"].tolist()} for g in range(len(rows))]
        assert got == expected
    assert any(graph["step"] for graph in expected)


def test_derived_and_static_facts_are_the_tuples_of_their_predicates():
    """The facts of a derived predicate (evaluated once per row, or the words a call supplies) and of static ones (the
    instance's rows, of arity four too) equal the tuples of the predicate's relation in the preset."""
    tasks = [mymyr.Task.from_pddl(PHILOSOPHERS / "domain.pddl", PHILOSOPHERS / p).frozen()
             for p in ("p03-phil4.pddl", "p03-phil4-one-blocked.pddl")]
    table = rl.TaskTable(tasks)
    spec = EncodingSpec()
    sources = {"blocked": spec.state.facts("blocked", arity=1, kind="derived"),
               "blocked-trans": spec.state.facts("blocked-trans", arity=2, kind="derived"),
               "trans": spec.state.facts("trans", arity=4, kind="static"),
               "is-a-process": spec.state.facts("is-a-process", arity=2),
               "enabled": spec.state.facts("enabled", arity=2)}
    for name, facts in sources.items():
        spec.relation(f"x_{name}", each=facts, slots=facts.objects)
    custom = FlatRelationEncoder(table, spec=spec)
    native = FlatRelationEncoder(table)
    assert custom.explain().derived_instances == 2
    words = []
    for index, task in enumerate(tasks):
        raw = np.asarray(task.encode(walk(task, steps=30, walks=3, seed=index)))
        padded = np.zeros((len(raw), table.words), np.uint64)
        padded[:, :raw.shape[1]] = raw
        words.append((padded, np.full(len(raw), index, np.int32)))
    rows = np.ascontiguousarray(np.concatenate([w for w, _ in words]))
    ids = np.concatenate([i for _, i in words])
    x = rl.expand(table, rows, ids, derived=True)
    succ, derived = np.asarray(x.succ), np.asarray(x.derived)
    succ_ids = np.repeat(ids, np.diff(np.asarray(x.offsets)))

    def local(batch, name):
        offsets = np.asarray(batch.entity_offsets).astype(np.int64)
        return [(t - offsets[g]).tolist() for g, t in enumerate(batch.relation(name).decode())]

    plain = native.encode(succ, task_ids=succ_ids)
    evaluated = custom.encode(succ, task_ids=succ_ids)
    supplied = custom.encode(succ, task_ids=succ_ids, derived=derived)
    for name in sources:
        assert local(evaluated, f"x_{name}") == local(plain, name) == local(supplied, f"x_{name}"), name
    assert any(local(evaluated, "x_blocked")) and any(local(evaluated, "x_blocked-trans"))
    cleared = custom.encode(succ, task_ids=succ_ids, derived=np.zeros_like(derived))
    assert not any(local(cleared, "x_blocked")) and not any(local(cleared, "x_blocked-trans"))
    assert any(local(cleared, "x_trans")) and local(cleared, "x_trans") == local(plain, "trans")


def prefixed(table, seed=11):
    """A definition of the collections `a` (its field `b_x`) and `a_b` (its field `y`), whose names prefix each
    other's arrays (a_b_x, a_b_offsets), and a call of four rows: (spec, (s1, s2), rows, inputs by handle, what each
    collection holds per graph)."""
    spec = EncodingSpec()
    s1, s2 = spec.input.sequence("s1", keep_last=3), spec.input.sequence("s2", keep_last=3)
    a = spec.entities("a", each=s1, ref=s1.source_index, fields={"b_x": s1.field("x")})
    ab = spec.entities("a_b", each=s2, ref=s2.source_index, fields={"y": s2.field("y")})
    spec.relation("r1", each=s1, slots=a[s1.item])
    spec.relation("r2", each=s2, slots=ab[s2.item])
    rows = random_rows(table, random.Random(seed), 4, 0, 0, picks=False)
    count1, x = np.array([1, 3, 0, 2], np.int32), np.array([[7, 8, 9], [1, 2, 3], [5, 5, 5], [6, 4, 0]], np.int32)
    count2, y = np.array([3, 0, 2, 1], np.int32), np.array([[4, 5, 6], [9, 9, 9], [10, 11, 12], [13, 0, 0]], np.int32)
    expected = {"a": {"b_x": [[7], [1, 2, 3], [], [6, 4]]}, "a_b": {"y": [[4, 5, 6], [], [10, 11], [13]]}}
    return spec, (s1, s2), rows, {s1: (count1, x), s2: (count2, y)}, expected


PREFIXED_ARRAYS = {"a_offsets", "a_entity", "a_b_x", "a_b_offsets", "a_b_entity", "a_b_y"}


def check_prefixed(batch, expected):
    """Each collection of `prefixed` reads its own arrays in `batch`: its entities and its field per graph, the
    entities in order after the graph's objects."""
    arrays = batch.as_dict()
    assert {k for k in arrays if k.startswith("a_")} == PREFIXED_ARRAYS
    offsets = np.asarray(arrays["entity_offsets"].cpu() if hasattr(arrays["entity_offsets"], "cpu")
                         else arrays["entity_offsets"]).astype(np.int64)
    for name, fields in expected.items():
        view = batch.collection(name)
        assert view.name == name and list(view.fields) == list(fields)
        graphs = view.decode()
        assert len(graphs) == len(offsets) - 1
        for field, values in fields.items():
            assert [graph[field].tolist() for graph in graphs] == values, (name, field)
            for g, graph in enumerate(graphs):
                entity = graph["entity"].tolist()
                assert len(entity) == len(values[g]) and all(offsets[g] <= e < offsets[g + 1] for e in entity)
                assert entity == sorted(entity)


def test_collections_whose_names_prefix_each_other_read_their_own_arrays(table):
    """The collections `a` (field `b_x`) and `a_b` (field `y`): eagerly, within capacities, collated and read back,
    each collection has its own entities and field, and the relation over each refers to its entities."""
    spec, (s1, s2), rows, inputs, expected = prefixed(table)
    encoder = FlatRelationEncoder(table, spec=spec)
    states, ids = [r["state"] for r in rows], np.array([r["instance"] for r in rows], np.int32)
    eager = encoder.encode(states, task_ids=ids, inputs=inputs)
    check_prefixed(eager, expected)
    caps = {"graphs": 6, "entities": 400, "args": 400, "collections": {"a": 9, "a_b": 8}}
    bounded = encoder.encode(states, task_ids=ids, inputs=inputs, capacities=caps)
    assert bounded.sizes["collections"] == {"a": 6, "a_b": 6} and not bounded.sizes["overflow"]
    for name in ("a", "a_b"):
        assert [g["entity"].tolist() for g in bounded.collection(name).decode()[:4]] == \
            [g["entity"].tolist() for g in eager.collection(name).decode()]
    for relation, collection in (("r1", "a"), ("r2", "a_b")):
        tuples = [t.reshape(-1).tolist() for t in eager.relation(relation).decode()]
        assert tuples == [g["entity"].tolist() for g in eager.collection(collection).decode()], relation

    def part(a, b):
        return encoder.encode(states[a:b], task_ids=ids[a:b],
                              inputs={k: tuple(v[a:b] for v in value) for k, value in inputs.items()})

    joined = collate([part(0, 1), part(1, 3), part(3, 4)])
    check_prefixed(joined, expected)
    whole = eager.as_dict()
    for key, value in joined.as_dict().items():
        assert np.array_equal(np.asarray(value), np.asarray(whole[key])), key
    back = FlatBatch.from_arrays(encoder.schema, whole)
    check_prefixed(back, expected)
    shuffled = dict(whole, a_b_entity=np.asarray(whole["a_b_entity"])[::-1].copy())
    with pytest.raises(ValueError, match="a_b_entity"):
        FlatBatch.from_arrays(encoder.schema, shuffled)


def initial_rows(task, graphs):
    words = np.zeros((graphs, task.words), np.uint64)
    initial = np.asarray(task.initial_state.words)
    words[:, :len(initial)] = initial
    return words


def same_arrays(a, b):
    a, b = a.as_dict("numpy"), b.as_dict("numpy")
    assert a.keys() == b.keys()
    for key, value in a.items():
        assert np.array_equal(np.asarray(value), np.asarray(b[key])), key


def test_a_horizon_encodes_alike_after_a_definition_with_a_collection_on_the_same_thread():
    """The encoders of a thread share its scratch: a horizon encodes the same batch before and after a definition
    whose sequence has a collection with a field encodes one row, and two."""
    task = mymyr.Task.from_pddl(BLOCKS / "domain.pddl", BLOCKS / "smedium.pddl").frozen()
    horizon = encoding.FlatHorizonEncoder(task, horizon_mode="full")
    view = encoding.horizon(task, [task.initial_state], depth=1)
    before = horizon.encode(view)
    spec = EncodingSpec()
    s = spec.input.sequence("s", keep_last=3)
    c = spec.entities("c", each=s, ref=s.source_index, fields={"x": s.field("x")})
    spec.relation("item", each=s, slots=c[s.item])
    custom = FlatRelationEncoder(task, spec=spec)
    for graphs in (1, 2, 1):
        batch = custom.encode(initial_rows(task, graphs),
                              inputs={s: {"count": np.full(graphs, 2, np.int32),
                                          "x": np.arange(3 * graphs, dtype=np.int32).reshape(graphs, 3)}})
        assert batch.as_dict("numpy")["c_offsets"].tolist() == list(range(0, 2 * graphs + 1, 2))
        same_arrays(horizon.encode(view), before)


@pytest.mark.parametrize("graphs", [1, 2])
@pytest.mark.parametrize("given", ["left out", "None", "without items"])
def test_a_sequence_without_field_arrays_gives_its_collection_no_entities(given, graphs):
    """An optional sequence left out, given as None, or given with counts and no items: its collection, whose field
    reads the sequence, has no entities, as when the sequence is given with counts of 0 and its fields."""
    task = mymyr.Task.from_pddl(BLOCKS / "domain.pddl", BLOCKS / "smedium.pddl").frozen()
    spec = EncodingSpec()
    s = spec.input.sequence("s", keep_last=4, optional=True)
    c = spec.entities("c", each=s, ref=s.source_index, fields={"x": s.field("dt")})
    spec.relation("item", each=s, slots=c[s.item])
    clear = spec.state.facts("clear", arity=1)
    spec.relation("clear", each=clear, slots=clear.objects)
    encoder = FlatRelationEncoder(task, spec=spec)
    rows = initial_rows(task, graphs)
    zero = np.zeros(graphs, np.int32)
    expected = encoder.encode(rows, inputs={s: {"count": zero, "dt": np.zeros((graphs, 4), np.int32)}})
    inputs = {"left out": {}, "None": {s: None},
              "without items": {s: {"count": zero, "dt": np.zeros((graphs, 0), np.int32)}}}[given]
    batch = encoder.encode(rows, inputs=inputs)
    same_arrays(batch, expected)
    assert batch.as_dict("numpy")["c_offsets"].tolist() == [0] * (graphs + 1)
    assert batch.relation("clear").counts().tolist() == expected.relation("clear").counts().tolist() != [0] * graphs
