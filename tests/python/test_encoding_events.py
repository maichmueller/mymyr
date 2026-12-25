"""An event log declared with the public recipe of the history relations (event_relations) under names of its own,
beside a preset's history in one batch: its relations are the history's over the same steps, a replay into the same
batch follows a changed stream, its definition round-trips through a record, it binds to a domain with another
vocabulary in a fresh process, and row streams own the events of their rows."""

import json
import re

import numpy as np
import pytest

from mymyr import encoding
from mymyr._core import _encoding
from mymyr.encoding import EncodingSpec, EventNames, FlatBatch, FlatRelationEncoder, _call, collate, event_relations

import encoding_fixtures as fixtures
from conftest import ROOT
from goal_nodes_reference import graphs_of
from python_children import run_python

OPTIONS = dict(history=True, history_actions=True, history_order=True, targets=("history",))


def names():
    return EventNames(literal=lambda p, sign: ("seen+" if sign > 0 else "seen-") + p.name,
                      action=lambda a: "did:" + a.qualified_name, group="event")


def declare(spec, keep_last):
    """The events: signed masks `seen`, tagged bindings `did` and a field `at` per item; a collection `moment` of the
    retained items and the event relations over it, each tuple with a target of the group `event`."""
    events = spec.input.rows("events", keep_last=keep_last)
    seen, did = events.signed_masks("seen"), events.bindings("did")
    moment = spec.entities("moment", events, fields={"at": events.field("at")})
    return event_relations(spec, moment, seen, did, names=names(), targets=True)


def walked(seed, steps):
    source = fixtures.task("blocks__probBLOCKS-8-0")
    rows, histories = fixtures.history_walk(source, seed=seed, steps=steps, with_actions=True)
    history = encoding.history_masks(FlatRelationEncoder(source, **OPTIONS), histories)
    return source, rows, history


def events_of(history):
    # copies: the events change apart from the history
    pos, neg, dt, count, derived_pos, derived_neg, schema, binding = (None if x is None else np.array(x) for x in history)
    return {"count": count, "at": dt,
            "seen": {"pos": pos, "neg": neg, "derived_pos": derived_pos, "derived_neg": derived_neg},
            "did": {"schema": schema, "binding": binding}}


def as_events(description):
    """The history relations of a description under the event names, their steps named as the moments."""
    renamed = {}
    for relation, tuples in description.relations.items():
        literal = re.fullmatch(r"\[([+-])\](.+)\[hist\]", relation)
        action = re.fullmatch(r"(.+)\[hist\]", relation)
        if literal:
            relation = f"seen{literal.group(1)}{literal.group(2)}"
        elif action:
            relation = f"did:{action.group(1)}"
        else:
            continue
        renamed[relation] = tuple(tuple(re.sub(r"history:-?\d+#(\d+)", r"moment#\1", n) for n in t) for t in tuples)
    return renamed


def event_relations_of(description):
    return {r: t for r, t in description.relations.items() if r.startswith(("seen+", "seen-", "did:"))}


def same_arrays(a, b):
    a, b = a.as_dict(), b.as_dict()
    assert sorted(a) == sorted(b)
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key
        assert np.asarray(a[key]).dtype == np.asarray(b[key]).dtype, key


def test_a_recipe_written_out_takes_its_names_from_event_names():
    """EventNames.literal and EventNames.action give the name templates of event_relations: the recipe written out with
    the names of EventNames.history() or of a caller's EventNames declares the definition event_relations declares."""
    source = fixtures.task("blocks__probBLOCKS-8-0")
    for event_names in (EventNames.history(), names()):
        recipe, by_hand = EncodingSpec(), EncodingSpec()
        handles = []
        for spec in (recipe, by_hand):
            events = spec.input.rows("events", keep_last=3)
            moment = spec.entities("moment", events)
            handles.append((events.signed_masks("seen"), events.bindings("did"), moment))
        seen, did, moment = handles[0]
        event_relations(recipe, moment, seen, did, names=event_names)
        seen, did, moment = handles[1]
        predicates = by_hand.each_domain_predicate()
        for sign in (+1, -1):
            rows = seen.facts(predicates, sign)
            by_hand.relation(event_names.literal(predicates, sign), rows, moment[rows.item] + rows.objects)
        actions = by_hand.each_normalized_action_family()
        rows = did.of(actions)
        by_hand.relation(event_names.action(actions), rows, moment[rows.item] + rows.objects)
        assert by_hand.canonical == recipe.canonical and by_hand == recipe
        schema = FlatRelationEncoder(source, spec=by_hand).schema
        assert schema.relation_names == FlatRelationEncoder(source, spec=recipe).schema.relation_names
        assert ("[+]clear[hist]" if event_names.group == "history" else "seen+clear") in schema.relation_names
    assert isinstance(EventNames.history().literal(predicates, -1), encoding.NameTemplate)
    with pytest.raises(ValueError, match="a literal's sign is \\+1 or -1, not 0"):
        EventNames.history().literal(predicates, 0)


def test_the_events_are_the_history_under_their_own_names():
    source, rows, history = walked(5, (4, 0, 2, 6))
    spec = EncodingSpec.preset(**OPTIONS)
    relations = declare(spec, keep_last=history[0].shape[1])
    encoder = FlatRelationEncoder(source, spec=spec)
    assert relations.action is not None and "seen+clear" in encoder.schema.relation_names
    batch = encoder.encode(rows, history=history, inputs={"events": events_of(history)})
    tuples = 0
    for g in range(len(rows)):
        description = encoder.describe(batch, g)
        events = event_relations_of(description)
        assert events == as_events(description)
        tuples += sum(len(t) for t in events.values())
    assert tuples > 10
    moments = batch.nodes("moment").decode()
    assert [list(m["at"]) for m in moments] == [list(history[2][g, :history[3][g]]) for g in range(len(rows))]
    # a batch of the definition reads back from its arrays (checked against the schema's contract), and collating
    # the batches of slices of the rows gives the batch of all of them
    same_arrays(FlatBatch.from_arrays(encoder.schema, batch.as_dict()), batch)
    parts = [encoder.encode(rows[a:b], history=tuple(None if x is None else x[a:b] for x in history),
                            inputs={"events": events_of(tuple(None if x is None else x[a:b] for x in history))})
             for a, b in ((0, 1), (1, 1), (1, 4))]
    same_arrays(collate(parts), batch)


def test_each_event_may_have_a_node_in_front_of_its_tuple():
    """With ``event`` the literals and actions of the log are the items of a node set, and the tuples of the events are
    those without it behind the node of their literal or action."""
    source, rows, history = walked(5, (4, 0, 2, 6))
    encoders = []
    for event in (None, "event"):
        spec = EncodingSpec()
        events = spec.input.rows("events", keep_last=3)
        moment = spec.entities("moment", events)
        relations = event_relations(spec, moment, events.signed_masks("seen"), events.bindings("did"), names=names(),
                                    event=event)
        assert (relations.nodes is None) == (event is None)
        if event:
            assert relations.nodes == spec.nodes["event"]
            spec.targets("event", relations.nodes)
        encoders.append(FlatRelationEncoder(source, spec=spec))
    given = {name: value for name, value in events_of(history).items() if name != "at"}
    plain, noded = (graphs_of(encoder.encode(rows, inputs={"events": given})) for encoder in encoders)
    tuples = 0
    for a, b in zip(plain, noded):
        nodes = [e for e, (role, _) in enumerate(b.entities) if role == "event"]
        assert b.targets == [(e, "event") for e in nodes]
        assert [entity for entity in b.entities if entity[0] != "event"] == a.entities
        # the nodes of the events come before those of the moments, by name
        before = {e: e - len(nodes) if nodes and e > nodes[-1] else e for e in range(len(b.entities))}
        rest = {name: [tuple(before[e] for e in t[1:]) for t in own] for name, own in b.relations.items()}
        assert rest == a.relations
        assert sorted(t[0] for own in b.relations.values() for t in own) == nodes
        tuples += len(nodes)
    assert tuples > 10
    with pytest.raises(ValueError, match="without `targets`"):
        spec = EncodingSpec()
        events = spec.input.rows("events")
        event_relations(spec, spec.entities("moment", events), events.signed_masks("seen"), names=names(),
                        event="event", targets=True)


def test_a_replay_into_the_batch_follows_a_changed_event_stream():
    source, rows, history = walked(7, (5, 3, 6))
    spec = EncodingSpec.preset(**OPTIONS)
    declare(spec, keep_last=4)
    encoder = FlatRelationEncoder(source, spec=spec)
    events = events_of(history)
    caps = {"graphs": 3, "entities": 400, "args": 4000, "targets": 400, "history": 64, "collections": {"moment": 32}}
    batch = encoder.encode(rows, history=history, inputs={"events": events}, capacities=caps)
    before = [encoder.describe(batch, g) for g in range(3)]
    # the stream changes in place: the newest item of row 0 observes and does nothing, row 1 drops its newest item,
    # and row 2 takes no action at its oldest retained item
    newest = int(events["count"][0]) - 1
    events["seen"]["pos"][0, newest] = 0
    events["seen"]["neg"][0, newest] = 0
    events["did"]["schema"][0, newest] = -1
    events["count"][1] -= 1
    events["did"]["schema"][2, int(events["count"][2]) - 4] = -1
    assert encoder.encode(rows, history=history, inputs={"events": events}, capacities=caps, into=batch) is batch
    fresh = encoder.encode(rows, history=history, inputs={"events": events}, capacities=caps)
    for g in range(3):
        after = encoder.describe(batch, g)
        assert after == encoder.describe(fresh, g)
        assert as_events(after) == as_events(before[g])  # the history is the same
        assert event_relations_of(after) != event_relations_of(before[g])
    assert batch.sizes["collections"] == fresh.sizes["collections"]


def as_ring(events, heads):
    """The events as a ring: row g's logical item j at slot (heads[g] + j) % H, with the heads."""
    def roll(a):
        if a is None:
            return None
        out = np.array(a)
        for g, h in enumerate(heads):
            out[g] = np.roll(a[g], h, axis=0)
        return out

    return {"count": events["count"], "head": np.asarray(heads, np.int32), "at": roll(events["at"]),
            "seen": {k: roll(v) for k, v in events["seen"].items()}, "did": {k: roll(v) for k, v in events["did"].items()}}


CALL_DTYPES = {"uint64": np.uint64, "int64": np.int64, "int32": np.int32, "uint8": np.uint8}


def host_call(encoder, slots, caps):
    """The results of the host call of the operands ``slots`` (mymyr.encoding._call.operands) by result name."""
    present = tuple(s is not None for s in slots)
    variant = _call.template(encoder).variant(present)
    arrays = [np.ascontiguousarray(slots[k], CALL_DTYPES[op["dtype"]])
              for op, k in zip(variant.signature["operands"], variant.slots, strict=True)]
    capacities = _call.capacities_of(encoder, caps)
    call = _encoding.HostCall(encoder, list(present[:-1]), "words", present[-1], [list(a.shape) for a in arrays],
                              list(capacities[:4]), list(capacities[4:]))
    results = [np.full(tuple(e), 0x5A, CALL_DTYPES[r[1]]) for e, r in zip(call.results, variant.results, strict=True)]
    call.encode([a.ctypes.data for a in arrays], [r.ctypes.data for r in results], 2)
    return dict(zip(variant.names, results, strict=True))


def same_call(got, want):
    """Every array of the batch ``want`` (as_dict) has the bytes of the call result ``got``'s entry."""
    for name, value in want.as_dict().items():
        if np.ndim(value):
            assert np.ascontiguousarray(got[name]).tobytes() == np.ascontiguousarray(value).tobytes(), name


@pytest.mark.parametrize("layout,index", [("graph", "int32"), ("relation", "int64")])
def test_the_call_of_the_events_takes_their_masks_and_bindings_as_operands_and_equals_the_executor(layout, index):
    source, rows, history = walked(5, (4, 0, 2, 6))
    spec = EncodingSpec.preset(**OPTIONS)
    declare(spec, keep_last=3)
    encoder = FlatRelationEncoder(source, spec=spec, layout=layout, index_dtype=index)
    operands = {op["name"]: op for op in encoder.signature["operands"]}
    assert {name: (op["dtype"], list(op["extents"]), op["optional"]) for name, op in operands.items()
            if name.startswith(("events.seen", "events.did"))} == {
        "events.seen.pos": ("uint64", ["G", "H[events]", "W"], False),
        "events.seen.neg": ("uint64", ["G", "H[events]", "W"], False),
        "events.seen.derived_pos": ("uint64", ["G", "H[events]", "D"], True),
        "events.seen.derived_neg": ("uint64", ["G", "H[events]", "D"], True),
        "events.did.schema": ("int32", ["G", "H[events]"], False),
        "events.did.binding": ("int32", ["G", "H[events]", "B[events.did]"], False)}
    caps = {"entities": 400, "args": 4000, "targets": 400, "history": 64, "collections": {"moment": 32}}
    events = events_of(history)
    H = events["at"].shape[1]
    for given in (events, as_ring(events, [g % H for g in range(len(rows))])):
        want = encoder.encode(rows, history=history, inputs={"events": given}, capacities={"graphs": len(rows), **caps})
        slots = _call.operands(encoder, rows, history=history, inputs={"events": given})
        same_call(host_call(encoder, slots, caps), want)
        # a binding of the input's arrays places them in the signature's order
        binding = _call.CallBinding(encoder, ["events"])
        assert binding.names == ("events.count", "events.head", "events.at", "events.did.schema", "events.did.binding",
                                 "events.seen.pos", "events.seen.neg", "events.seen.derived_pos",
                                 "events.seen.derived_neg")
    # the masks of a pair are given together and alike
    slots = _call.operands(encoder, rows, history=history, inputs={"events": events})
    neg = _call.template(encoder).index["events.seen.neg"]
    with pytest.raises(ValueError, match="are given together"):
        host_call(encoder, slots[:neg] + [None] + slots[neg + 1:], caps)
    with pytest.raises(ValueError, match="have different extents"):
        host_call(encoder, slots[:neg] + [np.concatenate([slots[neg], slots[neg]], axis=-1)] + slots[neg + 1:], caps)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_a_jitted_jax_encode_of_the_events_equals_the_executor(platform):
    jax = pytest.importorskip("jax")
    pytest.importorskip("mymyr.encoding.jax")
    from mymyr.encoding import jax as ej

    try:
        device = jax.devices("cpu" if platform == "cpu" else "gpu")[0]
    except RuntimeError:
        pytest.skip(f"no {platform} device for JAX")
    source, rows, history = walked(5, (4, 0, 2, 6))
    spec = EncodingSpec.preset(**OPTIONS)
    declare(spec, keep_last=3)
    encoder = FlatRelationEncoder(source, spec=spec)
    caps = {"graphs": len(rows), "entities": 400, "args": 4000, "targets": 400, "history": 64,
            "collections": {"moment": 32}}
    events = events_of(history)
    want = encoder.encode(rows, history=history, inputs={"events": events}, capacities=caps)

    def halves(a):  # u64 words as uint32 halves
        return None if a is None else (a.view(np.uint32) if a.dtype == np.uint64 else a)

    with jax.default_device(device):
        encode = jax.jit(lambda r, h, e: ej.encode(encoder, r, history=h, inputs={"events": e}, capacities=caps))
        got = encode(halves(rows), tuple(halves(a) for a in history),
                     jax.tree_util.tree_map(halves, events, is_leaf=lambda x: x is None))
    same_call(got.as_dict("numpy"), want)


CHILD = """
import json, sys
import numpy as np
import mymyr
from mymyr.encoding import EncodingSpec, FlatRelationEncoder

spec = EncodingSpec.from_dict(json.loads(open(sys.argv[1]).read()))
task = mymyr.Task.from_text(sys.argv[2])
encoder = FlatRelationEncoder(task, spec=spec)
masks = np.zeros((1, 1, task.words), np.uint64)
events = {"count": np.zeros(1, np.int32), "at": np.zeros((1, 1), np.int32), "seen": (masks, masks),
          "did": (np.full((1, 1), -1, np.int32), np.zeros((1, 1, 3), np.int32))}
batch = encoder.encode([task.initial_state], inputs={"events": events})
print(json.dumps({"fingerprint": spec.fingerprint, "names": encoder.schema.relation_names,
                  "graphs": int(batch.num_graphs)}))
"""


def test_the_recipe_round_trips_through_a_record_and_binds_to_another_vocabulary(tmp_path):
    spec = EncodingSpec()
    declare(spec, keep_last=3)
    record = json.loads(json.dumps(spec.to_dict()))
    restored = EncodingSpec.from_dict(record)
    assert restored.fingerprint == spec.fingerprint and restored.canonical == spec.canonical
    source, rows, history = walked(3, (3, 1))
    one, two = FlatRelationEncoder(source, spec=spec), FlatRelationEncoder(source, spec=restored)
    assert one.schema.schema_fingerprint == two.schema.schema_fingerprint
    same_arrays(one.encode(rows, inputs={"events": events_of(history)}),
                two.encode(rows, inputs={"events": events_of(history)}))
    (tmp_path / "spec.json").write_text(json.dumps(record))
    (tmp_path / "child.py").write_text(CHILD)
    gripper = ROOT / "tests" / "data" / "tasks" / "gripper__prob05.txt"
    child = run_python(tmp_path / "child.py", str(tmp_path / "spec.json"), str(gripper), capture_output=True)
    out = json.loads(child.stdout.strip().splitlines()[-1])
    assert out["fingerprint"] == spec.fingerprint and out["graphs"] == 1
    assert {"seen+at-robby", "seen-carry", "did:move", "did:pick"} <= set(out["names"])
    assert not any("clear" in name or "stack" in name for name in out["names"])


def ringed(events, head):
    """The events in the ring layout: the item at logical position p of row g in slot (head[g] + p) % H."""
    def roll(a):
        return None if a is None else np.stack([np.roll(a[g], int(head[g]), axis=0) for g in range(len(a))])
    return {"count": events["count"], "head": head, "at": roll(events["at"]),
            "seen": {k: roll(v) for k, v in events["seen"].items()},
            "did": {k: roll(v) for k, v in events["did"].items()}}


def rows_of_events(events, rows):
    """The events of the rows `rows` (a slice or a list of rows), as copies."""
    def take(a):
        return None if a is None else np.array(a[rows])
    return {k: ({f: take(a) for f, a in v.items()} if isinstance(v, dict) else take(v)) for k, v in events.items()}


def poison(events):
    for value in events.values():
        for array in value.values() if isinstance(value, dict) else (value,):
            if array is not None:
                array[...] = np.iinfo(array.dtype).max // 3


def test_streams_own_the_events_of_their_rows_and_capture_rings_in_logical_order():
    source, rows, history = walked(9, (5, 0, 3, 6, 2))
    spec = EncodingSpec.preset(**OPTIONS)
    declare(spec, keep_last=4)
    encoder = FlatRelationEncoder(source, spec=spec)
    events = events_of(history)
    direct = encoder.encode(rows, history=history, inputs={"events": events})
    head = ((np.arange(len(rows)) * 3 + 1) % events["at"].shape[1]).astype(np.int32)
    ring = ringed(events, head)
    same_arrays(encoder.encode(rows, history=history, inputs={"events": ring}), direct)

    def part(a, b):
        return {"states": rows[a:b], "history": tuple(None if x is None else x[a:b] for x in history)}

    # appends of slices of the ring, whose arrays are overwritten once appended; partial flushes collate to the
    # direct encode, and so does one flush of every row
    stream, parts = encoder.stream(), []
    for a, b, flush in ((0, 2, True), (2, 2, True), (2, 3, False), (3, 5, True)):
        chunk = rows_of_events(ring, slice(a, b))
        stream.append(**part(a, b), inputs={"events": chunk})
        poison(chunk)
        if flush:
            parts.append(stream.flush())
    same_arrays(collate(parts), direct)
    stream.append(rows, history=history, inputs={"events": ring})
    caps = {"graphs": 5, "entities": 600, "args": 6000, "targets": 600, "history": 64, "collections": {"moment": 32}}
    flushed = stream.flush(capacities=caps)
    same_arrays(flushed, encoder.encode(rows, history=history, inputs={"events": events}, capacities=caps))
    # every row of a stream gives the events; a call that raises appends nothing
    stream.append(**part(0, 1), inputs={"events": rows_of_events(events, slice(0, 1))})
    with pytest.raises(ValueError, match="the input 'events' is required"):
        stream.append(**part(1, 2))
    bad = rows_of_events(ring, slice(0, 2))
    bad["head"][1] = 99
    with pytest.raises(ValueError, match="the input 'events' of row 1 has the ring head 99"):
        stream.append(**part(0, 2), inputs={"events": bad})
    assert len(stream) == 1
    with pytest.raises(ValueError, match="binds no relation definition with inputs"):
        FlatRelationEncoder(source, **OPTIONS).stream().append(**part(0, 1), inputs={"events": events})

    # a mutable stream replaces and removes the events with their rows
    mutable = encoder.mutable_stream()
    mutable.append([8, 2, 0, 6, 4], rows, history=history, inputs={"events": ring})
    mutable.update(2, **part(3, 4), inputs={"events": rows_of_events(ring, slice(3, 4))})
    mutable.update([0, 4], **part(0, 2), inputs={"events": rows_of_events(events, slice(0, 2))})
    mutable.remove(6)
    order = [0, 3, 1, 0]  # the rows under the indices 0, 2, 4 and 8
    expected = encoder.encode(rows[order], history=tuple(None if x is None else x[order] for x in history),
                              inputs={"events": rows_of_events(events, order)})
    same_arrays(mutable.flush(), expected)
