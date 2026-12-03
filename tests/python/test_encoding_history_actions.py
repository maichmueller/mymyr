"""History steps that carry an action (``history_actions``) and the order of the steps (``history_order``) on the host:
the relations they add, the tuples of a step's action, the builder by name, Action and expansion row, steps of actions
alone, the newest steps, single rows against batches against streams, the Simple graph, the suite encoder, capacity
bounds, names, pickling, the errors and the invariance of every other schema."""

import pickle
import random

import numpy as np
import pytest

import mymyr
from mymyr import _pickle, encoding, rl
from conftest import text_task, walk
from test_encoding_simple import expect_simple_of

BLOCKS = "blocks__probBLOCKS-8-0"
HISTORY_TARGET_ROLE = 6
ARGUMENT_SLOT, HISTORY_TARGET_SLOT, HISTORY_SLOT = 0, 6, 7
LIGHTS = """(define (domain lights)
  (:requirements :typing :disjunctive-preconditions)
  (:types switch room)
  (:predicates (on) (lit) (bright) (hot ?r - room) (wired ?s - switch ?r - room))
  (:action press :parameters (?s - switch ?r - room) :precondition (on) :effect (lit))
  (:action reset :parameters () :precondition (lit) :effect (not (lit)))
  (:action flip :parameters (?a - room ?b - room) :precondition (or (hot ?a) (hot ?b)) :effect (bright))
  (:action wire :parameters (?s - switch ?r - room) :precondition (hot ?r) :effect (wired ?s ?r)))"""
LIGHTS_PROBLEM = """(define (problem p) (:domain lights)
  (:objects s1 s2 - switch r1 r2 r3 - room)
  (:init (on) (hot r2)) (:goal (and (lit) (bright))))"""


def make(task, **options):
    options = {"history": True, "history_actions": True, "target_sources": ("goal", "history"), **options}
    return encoding.FlatRelationEncoder(task, **options)


def lights(collapse=True):
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    return mymyr.Task(mymyr.Domain.from_string(LIGHTS).instantiate_string(
        LIGHTS_PROBLEM, collapse_unused_parameters=collapse))


def same(a, b):
    first, second = a.as_dict(), b.as_dict()
    assert first.keys() == second.keys()
    for key in first:
        assert np.array_equal(first[key], second[key]), key


def literal(atom, positive=True):
    text = f"({' '.join([atom.predicate.name, *(o.name for o in atom.objects)])})"
    return text if positive else f"(not {text})"


def walked_histories(task, rng, rows, steps):
    """Per row, a walk's state and the steps that led there: (dt, literals, action) with the action taken (None in
    about one step of five) and up to two literals of the state it was taken in (none in some steps)."""
    states, history = [], []
    for _ in range(rows):
        state, row = task.initial_state, []
        for k in range(rng.randrange(0, steps + 1)):
            successors = task.successors(state)
            if not successors:
                break
            action, after = rng.choice(successors)
            atoms = list(state.atoms())
            literals = [literal(a) for a in rng.sample(atoms, rng.randrange(0, min(3, len(atoms) + 1)))]
            row.append((k, literals, None if rng.random() < 0.2 else action))
            state = after
        states.append(state)
        history.append(row)
    return states, history


def relations_of(encoder, batch, graph=0):
    return encoder.describe(batch, graph).relations


# ------------------------------------------------------------------------------------------------ the catalog
def test_each_action_schema_has_a_history_relation_only_with_the_option():
    task = text_task(BLOCKS)
    plain = encoding.FlatRelationEncoder(task, history=True, target_sources=("history",))
    encoder = make(task)
    assert not any(n.endswith("[hist]") and not n.startswith("[") for n in plain.relation_names)
    assert plain.schema.schema_history_relations == []
    added = [n for n in encoder.relation_names if n not in plain.relation_names]
    assert sorted(added) == sorted(f"{s}[hist]" for s in rl.as_table(task).schema_names)
    roles = encoder.schema.relation_slot_roles
    for schema, relation in enumerate(encoder.schema.schema_history_relations):
        assert encoder.relation_names[relation] == f"{rl.as_table(task).schema_names[schema]}[hist]"
        arity = encoder.schema.relation_logical_arities[relation]
        # the history target, the step and the objects
        assert roles[relation] == [HISTORY_TARGET_SLOT, HISTORY_SLOT] + [ARGUMENT_SLOT] * arity
        assert encoder.schema.relation_lanes[relation] == "history"
    # the literal relations keep their order among themselves
    assert [n for n in encoder.relation_names if n in plain.relation_names] == list(plain.relation_names)
    assert encoder.options["history_actions"] and not encoder.options["history_order"]
    assert not plain.options["history_actions"] and not plain.options["history_order"]
    ordered = make(task, history_actions=False, history_order=True)
    assert [n for n in ordered.relation_names if n not in plain.relation_names] == ["_hist_next_"]
    fingerprints = {make(task, history_actions=a, history_order=o).schema_fingerprint
                    for a in (False, True) for o in (False, True)}
    assert len(fingerprints) == 4 and make(task, history_actions=False).schema_fingerprint in fingerprints
    for option in ("history_actions", "history_order"):
        with pytest.raises(ValueError, match=f"{option} needs history"):
            encoding.FlatRelationEncoder(task, **{option: True})
        with pytest.raises(ValueError, match=f"{option} needs history"):
            encoding.EncodingSchema(task, **{option: True})


@pytest.mark.parametrize("nullary", ["auxiliary", "arity0", "omit"])
def test_a_schema_without_parameters_is_encoded_as_a_nullary_predicate_is(nullary):
    task = lights()
    encoder = make(task, nullary=nullary)
    names = set(encoder.relation_names)
    for schema in ("press", "reset"):  # press: both parameters unused
        assert (f"{schema}[hist]" in names) == (nullary != "omit")
    assert "flip[hist]" in names and "wire[hist]" in names
    if nullary == "omit":
        return
    state = task.initial_state
    steps = [(-1, [], "(press s1 r1)"), (0, [], "(reset)")]
    batch = encoder.encode([state], history=encoding.history_masks(encoder, [steps]))
    relations = relations_of(encoder, batch)
    tail = ("auxiliary",) if nullary == "auxiliary" else ()
    assert relations["press[hist]"] == (("history:-1#0:(press)", "history:-1#0", *tail),)
    assert relations["reset[hist]"] == (("history:0#1:(reset)", "history:0#1", *tail),)


def test_the_binding_of_a_step_is_the_canonical_one_of_its_action_relation():
    """With the unused-parameter collapse a step's tuple drops the collapsed objects as the action relations do; without
    it the tuple holds them all."""
    for collapse, press in ((True, ()), (False, ("s1", "r3"))):
        task = lights(collapse)
        encoder = make(task, include_actions=True, target_sources=(), nullary="arity0")
        table = rl.as_table(task)
        expansion = rl.expand(table, [task.initial_state])
        row = next(j for j in range(len(expansion)) if str(expansion.action(j)).startswith("(press"))
        current = {a for a in relations_of(encoder, encoder.encode([task.initial_state], actions=expansion))["press"]}
        assert {len(t) for t in current} == {len(press) + 1}  # the action entity and the objects
        steps = [(0, [], "(press s1 r3)")]
        history = encoding.history_masks(encoder, [steps])
        assert history[7][0, 0, : len(press)].tolist() == [task.objects.index(o) for o in press] if press else True
        tuples = relations_of(encoder, encoder.encode([task.initial_state], history=history))["press[hist]"]
        assert tuples == (("history:0#0", *press),)
        # an Action of the expansion is canonical too
        by_row = encoding.history_masks(encoder, [[(0, [], (expansion, row))]])
        assert np.array_equal(by_row[6], [[expansion.schema[row]]])
        assert np.array_equal(by_row[7][0, 0], expansion.binding[row])


# ------------------------------------------------------------------------------------------------ tuples
def test_a_steps_action_is_a_tuple_of_its_target_step_and_objects():
    task = text_task(BLOCKS)
    state = task.initial_state
    encoder = make(task, history_order=True)
    action = state.applicable_actions()[0]
    objects = list(action.objects)
    held = literal(next(iter(state.atoms())))
    steps = [(-2, [held], action), (-1, [], None), (0, [], f"(put-down {objects[0]})")]
    batch = encoder.encode([state], history=encoding.history_masks(encoder, [steps]))
    relations = relations_of(encoder, batch)
    schema = action.name
    assert relations[f"{schema}[hist]"] == ((f"history:-2#0:({schema} {' '.join(objects)})", "history:-2#0",
                                             *objects),)
    assert relations["put-down[hist]"] == ((f"history:0#2:(put-down {objects[0]})", "history:0#2", objects[0]),)
    assert relations["_hist_next_"] == (("history:-2#0", "history:-1#1"), ("history:-1#1", "history:0#2"))
    names = encoder.entity_names(batch, 0)
    roles = batch.entity_role.tolist()
    assert sorted(n for n, r in zip(names, roles) if r == HISTORY_TARGET_ROLE) == sorted(
        [f"history:-2#0:[+]{held}", f"history:-2#0:({schema} {' '.join(objects)})",
         f"history:0#2:(put-down {objects[0]})"])
    # without targets a step's action is the step and the objects
    bare = make(task, target_sources=())
    tuples = relations_of(bare, bare.encode([state], history=encoding.history_masks(bare, [steps])))
    assert tuples[f"{schema}[hist]"] == (("history:-2#0", *objects),)


def test_the_order_relation_needs_two_steps():
    task = text_task(BLOCKS)
    states = walk(task, steps=3, walks=1)[:4]
    encoder = make(task, history_actions=False, history_order=True, target_sources=())
    history = [[], [(0, [])], [(-1, []), (0, [])], [(-2, []), (-1, []), (0, [])]]
    batch = encoder.encode(states, history=encoding.history_masks(encoder, history))
    relation = encoder.relation_names.index("_hist_next_")
    assert np.asarray(batch.relation_counts)[:, relation].tolist() == [0, 0, 1, 2]


def test_the_builder_takes_names_indices_actions_and_expansion_rows():
    task = text_task(BLOCKS)
    table = rl.as_table(task)
    state = task.initial_state
    encoder = make(task)
    expansion = rl.expand(table, [state])
    row = len(expansion) - 1
    action = expansion.action(row)
    schema = action.schema
    objects = list(action.objects)
    indices = [task.objects.index(o) for o in objects]
    forms = [action, f"({action.name} {' '.join(objects)})", (action.name, objects), (schema, indices),
             (action.name, indices), (expansion, row)]
    built = [encoding.history_masks(encoder, [[(0, [], form)]]) for form in forms]
    for history in built:
        assert len(history) == 8
        pos, neg, dt, count, derived_pos, derived_neg, action_schema, action_binding = history
        assert action_schema.dtype == np.int32 and action_binding.dtype == np.int32
        assert action_schema.tolist() == [[schema]]
        assert action_binding.shape == (1, 1, table.label_width)
        assert action_binding[0, 0].tolist() == expansion.binding[row].tolist()
        assert derived_pos is None and derived_neg is None
    # rows without steps and steps without actions are -1; the pairs of a call without triples stay pairs
    schema_ids, binding = encoding.history_masks(encoder, [[], [(-1, []), (0, [], action)]])[6:]
    assert schema_ids.tolist() == [[-1, -1], [-1, schema]]
    assert (binding[0] == -1).all() and (binding[1, 0] == -1).all()
    assert len(encoding.history_masks(encoder, [[(0, [])]])) == 4


def test_steps_of_actions_alone_need_no_masks():
    task = text_task(BLOCKS)
    rng = random.Random(5)
    states, history = walked_histories(task, rng, 6, 4)
    encoder = make(task)
    without = [[(dt, [], action) for dt, _, action in row] for row in history]
    pos, neg, dt, count, _, _, schema, binding = encoding.history_masks(encoder, without)
    expected = encoder.encode(states, history=(pos, neg, dt, count, None, None, schema, binding))
    alone = encoder.encode(states, history=(None, None, dt, count, None, None, schema, binding))
    same(alone, expected)
    # an int64 copy of the arrays reads the same
    wide = (None, None, dt.astype(np.int64), count, None, None, schema.astype(np.int64), binding.astype(np.int64))
    same(encoder.encode(states, history=wide), expected)


def test_only_the_newest_steps_and_their_actions_are_encoded():
    task = text_task(BLOCKS)
    state = task.initial_state
    actions = [a for a in state.applicable_actions()][:4]
    steps = [(k - 3, [], action) for k, action in enumerate(actions)]
    encoder = make(task, history_max_steps=2, target_sources=())
    batch = encoder.encode([state], history=encoding.history_masks(encoder, [steps]))
    assert batch.history_dt.tolist() == [-1, 0]
    described = relations_of(encoder, batch)
    held = sorted(t for name, tuples in described.items() if name.endswith("[hist]") for t in tuples)
    expected = sorted((f"history:{k - 3}#{k - 2}", *a.objects) for k, a in enumerate(actions) if k >= 2)
    assert held == expected


@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_single_rows_batches_and_streams_agree(layout):
    task = text_task(BLOCKS)
    encoder = make(task, layout=layout, history_order=True)
    states, history = walked_histories(task, random.Random(7), 20, 5)
    hist = encoding.history_masks(encoder, history)
    batch = encoder.encode(states, history=hist)
    assert int(np.asarray(batch.history_offsets)[-1]) == sum(len(r) for r in history) > 0
    for graph, state in enumerate(states):
        one = encoder.encode([state], history=encoding.history_masks(encoder, [history[graph]]))
        assert encoder.describe(one, 0).relations == encoder.describe(batch, graph).relations
        assert encoder.describe(one, 0).entities == encoder.describe(batch, graph).entities
    for threads in (2, 4):
        same(encoder.encode(states, history=hist, threads=threads), batch)
    stream = encoder.stream()
    mutable = encoder.mutable_stream()
    cuts = [0, 3, 4, 11, len(states)]
    for begin, end in zip(cuts, cuts[1:]):
        chunk = tuple(x if x is None else x[begin:end] for x in hist)
        stream.append(states[begin:end], history=chunk)
        mutable.append(list(range(begin, end)), states[begin:end], history=chunk)
    same(stream.flush(), batch)
    same(mutable.flush(), batch)
    # a stream pads rows of fewer steps; a row updated in place encodes its new history
    single = encoder.stream()
    for graph, state in enumerate(states):
        single.append([state], history=encoding.history_masks(encoder, [history[graph]]))
    same(single.flush(), batch)
    changed = encoder.mutable_stream()
    changed.append(list(range(len(states))), states, history=hist)
    changed.update([0], [states[0]], history=encoding.history_masks(encoder, [history[1]]))
    replaced = encoding.history_masks(encoder, [history[1]] + history[1:])
    same(changed.flush(), encoder.encode([states[0]] + states[1:], history=replaced))


def test_the_simple_graph_holds_the_action_tuples():
    task = text_task(BLOCKS)
    states, history = walked_histories(task, random.Random(3), 8, 4)
    options = {"history": True, "history_actions": True, "history_order": True, "target_sources": ("history",)}
    both = encoding.FlatRelationEncoder(task, outputs=("relations", "simple"), **options)
    simple = encoding.SimpleEncoder(task, **options)
    hist = encoding.history_masks(both, history)
    batch = both.encode(states, history=hist)
    expect_simple_of(batch)
    alone = simple.encode(states, history=hist)
    for name in ("node_offsets", "node_label", "edge_offsets", "edge_index", "edge_label"):
        assert np.array_equal(np.asarray(getattr(alone, name)), np.asarray(getattr(batch, name))), name


def test_the_suite_encoder_gives_each_domain_its_rows_history():
    task = text_task(BLOCKS)
    table = rl.as_table(task)
    states, history = walked_histories(task, random.Random(9), 6, 3)
    suite = rl.TaskSuite([table])
    options = {"history": True, "history_actions": True, "target_sources": ("history",)}
    encoder = encoding.SuiteEncoder(suite, **options)
    hist = encoding.history_masks(encoder.encoders[0], history)
    rows = np.asarray(task.encode(states))
    result = encoder.encode(rows, np.zeros(len(states), np.int32), history=hist)
    same(result.batches[0], encoder.encoders[0].encode(rows, history=hist))


def test_capacity_bounds_hold_the_action_steps():
    task = text_task(BLOCKS)
    table = rl.as_table(task)
    states, history = walked_histories(task, random.Random(13), 12, 4)
    for order in (False, True):
        encoder = make(task, history_order=order, history_max_steps=4)
        bounds = encoder.capacity_bounds(table, len(states), actions=False)
        batch = encoder.encode(states, history=encoding.history_masks(encoder, history))
        counts = np.asarray(batch.relation_counts).sum(axis=0)
        for name, count in zip(encoder.relation_names, counts.tolist()):
            assert count <= bounds.relation_tuples[name], name
            if bounds.relation_tuples[name] and (name.endswith("[hist]") or name == "_hist_next_"):
                assert not bounds.relation_exact[name], name
        assert bounds["history"] == 4 * len(states)
        caps = {k: v for k, v in bounds.items()}
        fixed = encoder.encode(states, history=encoding.history_masks(encoder, history), capacities=caps)
        assert not fixed.sizes["overflow"]
        for key in ("entities", "args", "targets", "history"):
            assert fixed.sizes[key] <= bounds[key], key
        # one step per row and an action of the widest schema in each: the args bound is reached by the actions
        one = encoder.capacity_bounds(table, 1, actions=False, history=1)
        plain = make(task, history_actions=False, history_order=order).capacity_bounds(table, 1, actions=False,
                                                                                        history=1)
        assert one["args"] - plain["args"] == 4  # the target, the step and two objects
        assert one["targets"] - plain["targets"] == 1 and one["entities"] - plain["entities"] == 1


# ------------------------------------------------------------------------------------------------ errors
def test_invalid_actions_are_refused():
    task = text_task(BLOCKS)
    state = task.initial_state
    encoder = make(task)
    action = state.applicable_actions()[0]
    with pytest.raises(KeyError, match="no schema named 'fly'"):
        encoding.history_masks(encoder, [[(0, [], "(fly o1)")]])
    with pytest.raises(KeyError, match="no object named"):
        encoding.history_masks(encoder, [[(0, [], "(pick-up nowhere)")]])
    with pytest.raises(ValueError, match="takes 1 objects"):
        encoding.history_masks(encoder, [[(0, [], "(pick-up o1 o2)")]])
    with pytest.raises(ValueError, match="out of range"):
        encoding.history_masks(encoder, [[(0, [], ("pick-up", [len(task.objects)]))]])
    with pytest.raises(ValueError, match="out of range"):
        encoding.history_masks(encoder, [[(0, [], (99, [0]))]])
    with pytest.raises(TypeError, match="triple"):
        encoding.history_masks(encoder, [[(0, [], action, 1)]])
    pos, neg, dt, count, dp, dn, schema, binding = encoding.history_masks(encoder, [[(-1, [], None), (0, [], action)]])

    def refused(match, **changes):
        arrays = {**dict(pos=pos, neg=neg, dt=dt, count=count, dp=dp, dn=dn, schema=schema, binding=binding),
                  **changes}
        with pytest.raises(ValueError, match=match):
            encoder.encode([state], history=tuple(arrays.values()))

    tables = rl.as_table(task)
    refused("is not one of the table's", schema=np.array([[-1, tables.num_schemas]], np.int32))
    refused("is not one of the table's", schema=np.array([[-1, -2]], np.int32))
    wrong = binding.copy()
    wrong[0, 1, : len(action.objects)] = -1
    refused("object -1 of the action is outside", binding=wrong)
    wrong = binding.copy()
    wrong[0, 1, 0] = len(task.objects)
    refused(f"object {len(task.objects)} of the action is outside the instance's", binding=wrong)
    wrong = binding.copy()
    wrong[0, 1, len(action.objects):] = 0
    if len(action.objects) < binding.shape[2]:
        refused("where -1 is expected", binding=wrong)
    refused("padding step 1", count=np.array([1], np.int32))
    refused("columns", binding=np.ascontiguousarray(binding[:, :, :1]))
    with pytest.raises(TypeError, match="not None"):
        encoder.encode([state], history=(pos, neg, dt, count, dp, dn, None, binding))
    with pytest.raises(ValueError, match="derived masks need"):
        encoder.encode([state], history=(None, None, dt, count, pos, neg, schema, binding))
    plain = make(task, history_actions=False)
    with pytest.raises(ValueError, match="history_actions"):
        plain.encode([state], history=(pos, neg, dt, count, dp, dn, schema, binding))
    # an action need not be applicable in the row's state
    blocked = next(a for a in walk(task, steps=6, walks=1)[-1].applicable_actions()
                   if a not in state.applicable_actions())
    encoder.encode([state], history=encoding.history_masks(encoder, [[(0, [], blocked)]]))


def test_the_masks_of_an_encoder_without_history_actions_refuse_a_step_with_an_action():
    task = text_task(BLOCKS)
    state = task.initial_state
    action = state.applicable_actions()[0]
    atom = str(next(iter(state.atoms())))
    plain = make(task, history_actions=False, target_sources=("goal",))
    with pytest.raises(ValueError, match=r"has an action, but the encoder has no history actions \(history_actions\)"):
        encoding.history_masks(plain, [[(-1, [atom], None), (0, [], action)]])
    # triples without actions are steps of literals: the form of pairs, which the encoder takes
    masks = encoding.history_masks(plain, [[(-1, [atom], None), (0, [], None)]])
    assert len(masks) == 4
    for got, expected in zip(masks, encoding.history_masks(plain, [[(-1, [atom]), (0, [])]])):
        np.testing.assert_array_equal(got, expected)
    plain.encode([state], history=masks)
    # a table or task as the source, and an encoder with the option, give the eight arrays of a triple
    for source in (task, rl.as_table(task), make(task)):
        assert len(encoding.history_masks(source, [[(-1, [atom], None), (0, [], action)]])) == 8


class _ShortList(list):
    """A list that reports one item fewer than it holds, as a list another thread appends to between a length and a
    read would."""

    def __len__(self):
        return max(super().__len__() - 1, 0)


def test_the_actions_of_the_steps_are_read_from_one_snapshot_of_the_rows():
    from mymyr._core import _encoding as core

    task = text_task(BLOCKS)
    encoder = make(task)
    actions = task.initial_state.applicable_actions()[:3]
    schema, binding = core._named_history_actions(encoder, [_ShortList(actions), _ShortList([None])], None)
    expected = encoding.history_masks(encoder, [[(0, [], a) for a in actions], [(0, [], None)]])
    np.testing.assert_array_equal(schema, expected[6])
    np.testing.assert_array_equal(binding, expected[7])


def test_streams_refuse_invalid_actions_and_keep_their_rows():
    task = text_task(BLOCKS)
    state = task.initial_state
    encoder = make(task)
    good = encoding.history_masks(encoder, [[(0, [], state.applicable_actions()[0])]])
    bad = good[:6] + (np.array([[99]], np.int32), good[7])
    stream = encoder.stream()
    stream.append([state], history=good)
    with pytest.raises(ValueError, match="is not one of the table's"):
        stream.append([state], history=bad)
    same(stream.flush(), encoder.encode([state], history=good))


# ------------------------------------------------------------------------------------------------ pickling
def test_a_pickled_encoder_keeps_the_options_and_an_older_pickle_loads():
    task = text_task(BLOCKS)
    states, history = walked_histories(task, random.Random(17), 5, 3)
    for cls in (encoding.FlatRelationEncoder, encoding.SimpleEncoder):
        encoder = cls(task, history=True, history_actions=True, history_order=True, target_sources=("history",))
        loaded = pickle.loads(pickle.dumps(encoder))
        assert loaded.options == encoder.options and loaded.schema_fingerprint == encoder.schema_fingerprint
        hist = encoding.history_masks(encoder, history)
        same(loaded.encode(states, history=hist), encoder.encode(states, history=hist))
    # the options of an encoder pickled without the history options of actions and order are those switched off
    plain = encoding.FlatRelationEncoder(task, history=True, target_sources=("history",))
    options = {k: v for k, v in plain.options.items() if k not in ("history_actions", "history_order")}
    restored = _pickle._restore_flat_encoder("FlatRelationEncoder", task, options, plain.schema_fingerprint)
    assert restored.options == plain.options
    # and an encoder pickles them only while they are on, so that a build without them loads its pickle
    assert plain.__reduce__()[1][2] == options
    ordered = encoding.FlatRelationEncoder(task, history=True, history_order=True)
    assert "history_actions" not in ordered.__reduce__()[1][2] and ordered.__reduce__()[1][2]["history_order"]
    assert pickle.loads(pickle.dumps(ordered)).options == ordered.options


def test_the_options_off_leave_the_schema_and_its_batches_unchanged():
    task = text_task(BLOCKS)
    states = walk(task, steps=4, walks=2)
    atoms = list(task.initial_state.atoms())
    history = [[(-1, [literal(atoms[k % len(atoms)])]), (0, [literal(atoms[(k + 1) % len(atoms)], False)])]
               for k in range(len(states))]
    for options in ({}, {"history": True}, {"history": True, "target_sources": ("history",)}):
        a = encoding.FlatRelationEncoder(task, **options)
        b = encoding.FlatRelationEncoder(task, **options, **({"history_actions": False, "history_order": False}
                                                              if options else {}))
        assert a.schema_fingerprint == b.schema_fingerprint and a.relation_names == b.relation_names
        args = {"history": encoding.history_masks(a, history)} if options else {}
        same(a.encode(states, **args), b.encode(states, **args))
