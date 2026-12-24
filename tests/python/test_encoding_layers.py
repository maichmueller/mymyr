"""Subgoal layers and history steps of an encoding: the masks built from literals, the entities and tuples they add,
the level subtraction, the truncation to the newest steps, single rows against batches against streams, capacities,
names, options, pickling and the errors."""

import pickle
import random

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, text_task, walk
from encoding_options import UNDIVIDED

BLOCKS = "blocks__probBLOCKS-8-0"
SUBGOAL_ROLE, HISTORY_ROLE, HISTORY_TARGET_ROLE = 3, 5, 6


def literal(atom, positive=True):
    text = f"({' '.join([atom.predicate.name, *(o.name for o in atom.objects)])})"
    return text if positive else f"(not {text})"


def signed(atom, positive=True):
    return f"[{'+' if positive else '-'}]{literal(atom)}"


def rows_of(rng, states, levels, steps):
    """Random subgoal layers and histories for ``states`` as lists of literal strings."""
    every = [a for s in states for a in s.atoms()]
    layers = [[[literal(a, rng.random() < 0.7) for a in rng.sample(every, rng.randrange(0, 5))]
               for _ in range(rng.randrange(0, levels + 1))] for _ in states]
    history = [[(-(steps - i), [literal(a, rng.random() < 0.7) for a in rng.sample(every, rng.randrange(0, 4))])
                for i in range(rng.randrange(0, steps + 1))] for _ in states]
    return layers, history


def make(task, **options):
    options = {"max_goal_level": 2, "history": True, "goal_derivations": ("plain", "satisfied"),
               "targets": ("goal", "subgoal", "history"), "goal_node_in": "plain", **options}
    return encoding.FlatRelationEncoder(task, **options)


def same(a, b):
    first, second = a.as_dict(), b.as_dict()
    assert first.keys() == second.keys()
    for key in first:
        assert np.array_equal(first[key], second[key]), key


def names_of(encoder, batch, role):
    out = []
    for graph in range(batch.num_graphs):
        begin, end = (int(x) for x in batch.entity_offsets[graph : graph + 2])
        names = encoder.entity_names(batch, graph)
        out.append([n for n, r in zip(names, batch.entity_role[begin:end].tolist()) if r == role])
    return out


@pytest.mark.parametrize("policy", [None, "every", "lowest", "highest"])
def test_repeated_layer_literals_follow_the_placement_policy(policy):
    task = text_task(BLOCKS)
    state = task.initial_state
    atoms = list(state.atoms())
    goal = {(x.positive, x.predicate.name, tuple(task.objects[o.index] for o in x.objects)) for x in task.encoding_goal}
    free = [a for a in atoms if (True, a.predicate.name, tuple(o.name for o in a.objects)) not in goal]
    a, b, c = free[:3]
    encoder = make(task, history=False, targets=("goal", "subgoal"), **UNDIVIDED,
                   **({"repeated_literals": policy} if policy is not None else {}))
    layers = [[[literal(a), literal(b)], [literal(b), literal(c), literal(a, False)]]]
    batch = encoder.encode([state], subgoals=encoding.subgoal_masks(encoder, layers))
    first = {f"{signed(x)}[sg]" for x in (a, b)}
    second = {f"{signed(c)}[ssg]", f"[-]{literal(a)}[ssg]"}
    if policy in (None, "every"):
        second.add(f"{signed(b)}[ssg]")
    elif policy == "highest":
        first.remove(f"{signed(b)}[sg]")
        second.add(f"{signed(b)}[ssg]")
    assert sorted(names_of(encoder, batch, SUBGOAL_ROLE)[0]) == sorted(first | second)


@pytest.mark.parametrize("policy", [None, "every", "lowest", "highest"])
def test_a_goal_literal_in_a_layer_follows_the_placement_policy(policy):
    task = text_task(BLOCKS)
    state = task.initial_state
    goal_atom = next(x for x in task.encoding_goal if x.positive)
    name = literal(goal_atom)
    encoder = make(task, history=False, targets=("goal", "subgoal"), **UNDIVIDED,
                   **({"repeated_literals": policy} if policy is not None else {}))
    other = next(a for a in state.atoms() if literal(a) != name)
    layers = [[[name, literal(other)]]]
    batch = encoder.encode([state], subgoals=encoding.subgoal_masks(encoder, layers))
    subgoals = {f"{signed(other)}[sg]"}
    if policy != "lowest":
        subgoals.add(f"[+]{name}[sg]")
    assert set(names_of(encoder, batch, SUBGOAL_ROLE)[0]) == subgoals
    assert (f"[+]{name}[g]" in names_of(encoder, batch, 2)[0]) == (policy != "highest")
    assert batch.goal_complete.tolist() == [int(task.encoding_goal_complete)]


def test_only_the_newest_steps_of_a_history_are_encoded():
    task = text_task(BLOCKS)
    state = task.initial_state
    atoms = list(state.atoms())
    steps = [(-3, [literal(atoms[0])]), (-2, [literal(atoms[1])]), (-1, [literal(atoms[2], False)]),
             (0, [literal(atoms[3])])]
    encoder = make(task, history_max_steps=2)
    batch = encoder.encode([state], history=encoding.history_masks(encoder, [steps]))
    assert batch.history_offsets.tolist() == [0, 2]
    assert batch.history_dt.tolist() == [-1, 0]
    assert names_of(encoder, batch, HISTORY_ROLE) == [["history:-1#0", "history:0#1"]]
    assert [sorted(n) for n in names_of(encoder, batch, HISTORY_TARGET_ROLE)] == [
        sorted([f"history:-1#0:{signed(atoms[2], False)}", f"history:0#1:{signed(atoms[3])}"])]
    unlimited = make(task)
    full = unlimited.encode([state], history=encoding.history_masks(unlimited, [steps]))
    assert full.history_dt.tolist() == [-3, -2, -1, 0]


def test_history_tuples_hold_their_target_step_and_objects():
    task = text_task(BLOCKS)
    state = task.initial_state
    on = next(a for a in state.atoms() if a.predicate.name == "on")
    encoder = make(task)
    steps = [(-1, [literal(on)]), (0, [literal(on, False)])]
    batch = encoder.encode([state], history=encoding.history_masks(encoder, [steps]))
    relations = encoder.describe(batch, 0).relations
    objects = tuple(o.name for o in on.objects)
    assert relations["[+]on[hist]"] == ((f"history:-1#0:{signed(on)}", "history:-1#0", *objects),)
    assert relations["[-]on[hist]"] == ((f"history:0#1:{signed(on, False)}", "history:0#1", *objects),)


def test_a_row_without_layers_or_steps_adds_nothing():
    task = text_task(BLOCKS)
    states = walk(task, steps=3, walks=1)
    encoder = make(task)
    batch = encoder.encode(states, subgoals=encoding.subgoal_masks(encoder, [[] for _ in states]),
                           history=encoding.history_masks(encoder, [[] for _ in states]))
    assert batch.history_offsets.tolist() == [0] * (len(states) + 1)
    for graph in range(len(states)):
        assert not names_of(encoder, batch, HISTORY_ROLE)[graph]
        assert not names_of(encoder, batch, SUBGOAL_ROLE)[graph]


@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_single_rows_batches_and_streams_agree(layout, policy):
    task = text_task(BLOCKS)
    encoder = make(task, layout=layout, repeated_literals=policy)
    states = walk(task, steps=10, walks=3)
    rng = random.Random(7)
    layers, history = rows_of(rng, states, 2, 4)
    sg = encoding.subgoal_masks(encoder, layers)
    hist = encoding.history_masks(encoder, history)
    batch = encoder.encode(states, subgoals=sg, history=hist)
    for graph, state in enumerate(states):
        one = encoder.encode([state], subgoals=encoding.subgoal_masks(encoder, [layers[graph]]),
                             history=encoding.history_masks(encoder, [history[graph]]))
        assert encoder.describe(one, 0).relations == encoder.describe(batch, graph).relations
        assert encoder.describe(one, 0).entities == encoder.describe(batch, graph).entities
    stream = encoder.stream()
    mutable = encoder.mutable_stream()
    cuts = [0, 3, 4, 11, len(states)]
    for begin, end in zip(cuts, cuts[1:]):
        chunk = {"subgoals": tuple(x[begin:end] for x in sg), "history": tuple(x[begin:end] for x in hist)}
        stream.append(states[begin:end], **chunk)
        mutable.append(list(range(begin, end)), states[begin:end], **chunk)
    same(stream.flush(), batch)
    same(mutable.flush(), batch)


def test_streams_pad_rows_with_fewer_layers_and_steps():
    task = text_task(BLOCKS)
    encoder = make(task)
    states = walk(task, steps=4, walks=1)[:4]
    atoms = list(states[0].atoms())
    layers = [[[literal(atoms[0])]], [[literal(atoms[1])], [literal(atoms[2])]], [], [[literal(atoms[3])]]]
    history = [[(-1, [literal(atoms[0])])], [], [(-2, [literal(atoms[1])]), (-1, [literal(atoms[2])])], []]
    expected = encoder.encode(states, subgoals=encoding.subgoal_masks(encoder, layers),
                              history=encoding.history_masks(encoder, history))
    stream = encoder.stream()
    for i, state in enumerate(states):
        stream.append([state], subgoals=encoding.subgoal_masks(encoder, [layers[i]]),
                      history=encoding.history_masks(encoder, [history[i]]))
    same(stream.flush(), expected)


def test_capacities_take_a_history_count():
    task = text_task(BLOCKS)
    encoder = make(task)
    states = walk(task, steps=4, walks=1)
    layers, history = rows_of(random.Random(3), states, 2, 3)
    args = dict(subgoals=encoding.subgoal_masks(encoder, layers), history=encoding.history_masks(encoder, history))
    exact = encoder.encode(states, **args)
    roomy = dict(graphs=64, entities=4096, args=16384, targets=1024, history=64)
    sizes = encoder.encode(states, capacities=roomy, **args).sizes
    assert sizes["history"] == len(exact.history_entity) > 0 and not sizes["overflow"]
    capacities = {"graphs": 64, **{k: sizes[k] for k in ("entities", "args", "targets", "history")}}
    fitted = encoder.encode(states, capacities=capacities, **args)
    assert fitted.sizes["history"] == sizes["history"] and not fitted.sizes["overflow"]
    assert fitted.history_entity[: sizes["history"]].tolist() == exact.history_entity.tolist()
    short = encoder.encode(states, capacities={**capacities, "history": sizes["history"] - 1}, **args)
    assert short.sizes["overflow"]
    with pytest.raises(ValueError, match="history"):
        encoder.encode(states, capacities={k: v for k, v in capacities.items() if k != "history"}, **args)


def test_the_arrays_of_a_batch_without_history_have_no_history():
    task = text_task(BLOCKS)
    encoder = make(task, history=False, targets=("goal", "subgoal"), **UNDIVIDED)
    batch = encoder.encode(walk(task, steps=2, walks=1))
    for name in ("history_offsets", "history_entity", "history_dt"):
        with pytest.raises(AttributeError, match=name):
            getattr(batch, name)
        assert name not in batch.as_dict()


def test_target_groups_and_entity_roles_of_a_layered_batch():
    task = text_task(BLOCKS)
    encoder = make(task)
    state = task.initial_state
    atoms = list(state.atoms())
    batch = encoder.encode([state], subgoals=encoding.subgoal_masks(encoder, [[[literal(atoms[0])]]]),
                           history=encoding.history_masks(encoder, [[(-1, [literal(atoms[1]), literal(atoms[2])])]]))
    groups = batch.target_group.tolist()
    assert groups == sorted(groups)
    assert set(groups) == {0, 1, 3}
    assert groups.count(3) == 2
    roles = batch.entity_role.tolist()
    assert roles == sorted(roles, key=lambda r: [0, 8, 2, 3, 4, 5, 6, 1].index(r))


def test_subgoal_and_history_masks_have_the_shape_of_their_rows():
    task = text_task(BLOCKS)
    encoder = make(task)
    atoms = list(task.initial_state.atoms())
    pos, neg = encoding.subgoal_masks(encoder, [[[literal(atoms[0])], [literal(atoms[1], False)]], []])
    assert pos.shape == neg.shape == (2, 2, task.words) and pos.dtype == np.uint64
    assert not pos[1].any() and not pos[0, 1].any() and not neg[0, 0].any() and neg[0, 1].any()
    pos, neg, dt, count = encoding.history_masks(encoder, [[(-2, [literal(atoms[0])]), (-1, [])], []])
    assert pos.shape == neg.shape == (2, 2, task.words)
    assert dt.dtype == np.int32 and count.dtype == np.int32
    assert dt.tolist() == [[-2, -1], [0, 0]] and count.tolist() == [2, 0]


def test_literals_without_a_slot_are_refused():
    gripper = text_task("gripper__prob05")
    encoder = make(gripper, targets=("goal",), **UNDIVIDED)
    static = next(iter(gripper.formalism.static_init))
    with pytest.raises(ValueError, match="static"):
        encoding.subgoal_masks(encoder, [[[literal(static)]]])
    with pytest.raises(ValueError, match="static"):
        encoding.history_masks(encoder, [[(0, [literal(static)])]])
    with pytest.raises(ValueError, match="variables"):
        encoding.subgoal_masks(encoder, [[["(at ?b ?r)"]]])
    with pytest.raises(TypeError):
        encoding.history_masks(encoder, [["(at-robby rooma)"]])
    with pytest.raises(TypeError):
        encoding.subgoal_masks(encoder, "(at-robby rooma)")


def test_a_table_of_several_instances_needs_task_ids_for_its_masks():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    blocks = ROOT / "tests/data/pddl/blocks"
    tasks = [mymyr.Task.from_pddl(blocks / "domain.pddl", blocks / f"{p}.pddl") for p in ("smedium", "probBLOCKS-8-0")]
    table = rl.TaskTable(tasks)
    encoder = encoding.FlatRelationEncoder(table, max_goal_level=1, history=True, goal_derivations=("plain",),
                                           targets=("goal", "subgoal"), goal_node_in="plain")
    with pytest.raises(ValueError, match="task_ids"):
        encoding.subgoal_masks(encoder, [[], []])
    with pytest.raises(ValueError, match="task_ids"):
        encoding.subgoal_masks(encoder, [[], []], task_ids=[0, 5])
    states = [t.initial_state for t in tasks]
    ids = np.array([0, 1], dtype=np.int32)
    layers = [[[literal(a) for a in s.atoms()]] for s in states]
    batch = encoder.encode(states, task_ids=ids, subgoals=encoding.subgoal_masks(encoder, layers, task_ids=ids))
    for graph, state in enumerate(states):
        held = {(True, a.predicate.name, tuple(o.name for o in a.objects)) for a in state.atoms()}
        assert len(names_of(encoder, batch, SUBGOAL_ROLE)[graph]) == len(held) > 0


def test_inputs_that_do_not_fit_the_encoder_are_refused():
    task = text_task(BLOCKS)
    state = task.initial_state
    atoms = list(state.atoms())
    full = make(task)
    sg = encoding.subgoal_masks(full, [[[literal(atoms[0])]]])
    hist = encoding.history_masks(full, [[(-1, [literal(atoms[0])])]])
    no_levels = make(task, max_goal_level=0, targets=("goal", "history"), **UNDIVIDED)
    with pytest.raises(ValueError, match="subgoal"):
        no_levels.encode([state], subgoals=sg)
    too_many = make(task, max_goal_level=1)
    with pytest.raises(ValueError, match="levels"):
        too_many.encode([state], subgoals=encoding.subgoal_masks(too_many, [[[], [literal(atoms[0])]]]))
    no_history = make(task, history=False, targets=("goal", "subgoal"), **UNDIVIDED)
    with pytest.raises(ValueError, match="history"):
        no_history.encode([state], history=hist)
    pos, neg, dt, count = hist
    with pytest.raises(ValueError, match="history count"):
        full.encode([state], history=(pos, neg, dt, np.array([5], dtype=np.int32)))
    with pytest.raises(ValueError, match="history count"):
        full.encode([state], history=(pos, neg, dt, np.array([-1], dtype=np.int32)))
    with pytest.raises(ValueError):
        full.encode([state, state], history=hist)
    wide = (np.ones_like(sg[0]) * np.uint64(0xFFFFFFFFFFFFFFFF), sg[1])
    with pytest.raises(ValueError, match="atom bit"):
        full.encode([state], subgoals=wide)


def test_the_history_options_are_validated_and_reported():
    task = text_task(BLOCKS)
    encoder = make(task, history_max_steps=3)
    assert encoder.options["history"] is True and encoder.options["history_max_steps"] == 3
    assert make(task, history=False, targets=("goal",), **UNDIVIDED).options["history"] is False
    with pytest.raises(ValueError, match="targets: 'history' needs history: write history=True"):
        make(task, history=False, targets=("goal", "history"), **UNDIVIDED)
    with pytest.raises(ValueError, match="history_max_steps needs history"):
        make(task, history=False, history_max_steps=2, targets=("goal",), **UNDIVIDED)
    assert make(task).options["history_max_steps"] is None
    with pytest.raises(ValueError, match="history_max_steps"):
        make(task, history_max_steps=0)
    other = make(task, history_max_steps=4)
    assert other.schema_fingerprint != encoder.schema_fingerprint
    assert make(task).schema_fingerprint == make(task).schema_fingerprint
    plain = encoding.FlatRelationEncoder(task)
    assert plain.schema_fingerprint == encoding.FlatRelationEncoder(task, history=False).schema_fingerprint


def test_a_pickled_encoder_encodes_layers_like_the_original():
    task = text_task(BLOCKS)
    encoder = make(task, history_max_steps=3)
    loaded = pickle.loads(pickle.dumps(encoder))
    states = walk(task, steps=6, walks=2)
    layers, history = rows_of(random.Random(11), states, 2, 5)
    args = dict(subgoals=encoding.subgoal_masks(encoder, layers), history=encoding.history_masks(encoder, history))
    same(encoder.encode(states, **args), loaded.encode(states, **args))
    assert loaded.options == encoder.options


@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("derived_layers", [False, True])
def test_signed_fluent_and_derived_levels_targets_and_satisfaction(policy, layout, shared, derived_layers):
    from test_encoding_goals import cells

    task = text_task("philosophers__p03-phil4")
    states = walk(task, steps=3, walks=1)
    state = states[0]
    fluent = next(iter(state.atoms()))
    derived = next(iter(state.derived_atoms()))
    other = next(a for a in state.atoms() if literal(a) != literal(fluent))
    goal = {literal(fluent), literal(fluent, False), literal(derived), literal(derived, False)}
    listed = goal if derived_layers else {literal(fluent), literal(fluent, False)}
    layers = [listed | {literal(other)}, set(), {literal(fluent), literal(other)} |
              ({literal(derived)} if derived_layers else set())]
    encoder = make(task, max_goal_level=3, history=False, layout=layout, repeated_literals=policy,
                   goal_derivations=("plain", "satisfied", "unsatisfied"), targets=("goal", "subgoal"),
                   goal_node_in="plain")
    goals = tuple(x[:, 0] for x in encoding.subgoal_masks(encoder, [[sorted(goal)]]))
    rows = [[sorted(layer) + sorted(layer) for layer in layers]] * (1 if shared else len(states))
    subgoals = encoding.subgoal_masks(encoder, rows)
    batch = encoder.encode(states, goals=goals, subgoals=subgoals)
    expected = [goal, *layers]
    placed = []
    for level, literals in enumerate(expected):
        excluded = set().union(*(expected[:level] if policy == "lowest" else
                                 expected[level + 1:] if policy == "highest" else []))
        placed.append(literals - excluded)
    suffixes = ["[g]", "[sg]", "[ssg]", "[sssg]"]
    atoms = {literal(a): a for a in (fluent, derived, other)}
    for graph, current in enumerate(states):
        actual = cells(batch, graph)
        refs = batch.entity_ref[int(batch.entity_offsets[graph]):int(batch.entity_offsets[graph + 1])]
        targets = []
        for level, literals in enumerate(placed):
            relations = {}
            for text in literals:
                positive = not text.startswith("(not ")
                name = text if positive else text[5:-1]
                atom = atoms[name]
                objects = tuple(o.name for o in atom.objects)
                base = f"[{'+' if positive else '-'}]{atom.predicate.name}{suffixes[level]}"
                relations.setdefault(base, set()).add(objects)
                holds = current.holds(text)
                relations.setdefault(base + ("[sat]" if holds else "[unsat]"), set()).add(objects)
            described = encoder.describe(batch, graph).relations
            for relation, lane, relation_level, derivation in zip(encoder.relation_names, encoder.relation_lanes,
                                                                encoder.relation_levels, encoder.relation_derivations):
                if lane not in ("goal", "goal_derivation", "subgoal", "subgoal_derivation") or relation_level != level:
                    continue
                tuples = described.get(relation, ())
                plain = derivation is None
                assert {tuple(t[1:] if plain else t) for t in tuples} == relations.get(relation, set()), relation
                if plain and relation in actual:
                    tuples_ids, tuple_indices = actual[relation]
                    for t, index in zip(tuples_ids, tuple_indices):
                        assert int(refs[t[0]]) == index
                        targets.append((level != 0, t[0]))
        begin, end = (int(x) for x in batch.target_offsets[graph:graph + 2])
        local = (batch.target_entity[begin:end] - batch.entity_offsets[graph]).tolist()
        assert list(zip(batch.target_group[begin:end].tolist(), local)) == sorted(targets)
        assert len(local) == sum(len(x) for x in placed)
    assert batch.goal_complete.tolist() == [1] * len(states)


@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
def test_repeated_literal_options_are_normalized_and_valid(policy):
    task = text_task(BLOCKS)
    for cls in (encoding.EncodingSchema, encoding.FlatRelationEncoder, encoding.SimpleEncoder,
                encoding.FlatHorizonEncoder, encoding.FlatRootedHorizonEncoder,
                encoding.FlatTransitionEncoder, encoding.FlatTransitionEffectsEncoder):
        for levels in (0, 1):
            kwargs = {"max_goal_level": levels}
            if cls is encoding.FlatHorizonEncoder:
                kwargs["horizon_mode"] = "full"
            assert cls(task, **kwargs).options["repeated_literals"] == "every"
            expected = policy if levels else "every"
            assert cls(task, repeated_literals=policy, **kwargs).options["repeated_literals"] == expected
    with pytest.raises(ValueError, match="repeated_literals"):
        encoding.FlatRelationEncoder(task, repeated_literals="invalid")
    with pytest.raises(TypeError, match="repeated_literals"):
        encoding.FlatRelationEncoder(task, repeated_literals=1)
    encoder = make(task, repeated_literals=policy)
    restored = pickle.loads(pickle.dumps(encoder))
    assert restored.options == encoder.options
    masks = encoding.subgoal_masks(encoder, [[[literal(task.encoding_goal[0])]]])
    same(encoder.encode([task.initial_state], subgoals=masks),
         restored.encode([task.initial_state], subgoals=masks))


@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("as_table", [False, True])
def test_literal_masks_for_a_task_without_fluent_atoms(layout, as_table):
    task = mymyr.Task.from_text(ROOT / "tests/data/numeric_tasks/cs-counters.txt")
    assert task.words == 0 and not list(task.initial_state.atoms())
    source = rl.as_table(task) if as_table else task
    encoder = encoding.FlatRelationEncoder(source, max_goal_level=1, layout=layout, history=True)
    rows = [task.initial_state]
    subgoals = encoding.subgoal_masks(encoder, [[[]]])
    assert all(mask.shape == (1, 1, 1) and not mask.any() for mask in subgoals)
    same(encoder.encode(rows, subgoals=subgoals), encoder.encode(rows))
    history = encoding.history_masks(encoder, [[(-1, [])]])
    assert all(mask.shape == (1, 1, 1) and not mask.any() for mask in history[:2])
    batch = encoder.encode(rows, subgoals=subgoals, history=history)
    assert batch.history_dt.tolist() == [-1]


@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
def test_layer_placement_keeps_constant_goal_literals(policy):
    from test_encoding_goals import goals_task

    task = goals_task("static_true")
    encoder = make(task, history=False, repeated_literals=policy, targets=("goal", "subgoal"), **UNDIVIDED)
    state = task.initial_state
    baseline = encoder.encode([state])
    fluent = [literal(a, a.positive) for a in task.encoding_goal if a.predicate.kind == "fluent"]
    batch = encoder.encode([state], subgoals=encoding.subgoal_masks(encoder, [[fluent]]))
    before = encoder.describe(baseline, 0).relations
    after = encoder.describe(batch, 0).relations
    static = {a.predicate.name for a in task.encoding_goal if a.predicate.kind == "static"}
    assert static and fluent
    for relation in before:
        if any(f"]{p}[g]" in relation for p in static):
            assert after[relation] == before[relation]
    assert batch.goal_complete.tolist() == baseline.goal_complete.tolist()


DEPOT_DOMAIN = """(define (domain depot) (:requirements :strips :negative-preconditions)
  (:predicates (at ?x) (heavy ?x) (ready) (closed) (busy))
  (:action move :parameters (?x) :precondition (ready) :effect (and (at ?x) (busy)))
  (:action drop :parameters (?x) :precondition (at ?x) :effect (not (at ?x))))"""
DEPOT_PROBLEM = """(define (problem depot) (:domain depot) (:objects a b c)
  (:init (ready) (heavy a) (heavy b)) (:goal (and (ready) (heavy a) (not (heavy c)) (at b))))"""
DEPOT_LAYERS = [[["(ready)", "(heavy a)", "(at a)"], ["(heavy a)", "(not (closed))", "(not (heavy b))", "(busy)"]],
                [["(closed)", "(heavy c)"]], [], [["(at c)"], ["(ready)"]]]
DEPOT_GOALS = [["(heavy a)", "(at c)", "(closed)"], [], ["(not (ready))"], ["(heavy b)", "(ready)"]]


def depot_task(tmp_path):
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    (tmp_path / "domain.pddl").write_text(DEPOT_DOMAIN)
    (tmp_path / "problem.pddl").write_text(DEPOT_PROBLEM)
    return mymyr.Task.from_pddl(tmp_path / "domain.pddl", tmp_path / "problem.pddl")


def placed(task, goal, layers, policy, nullary):
    """{(role, entity name)}: the goal and subgoal entities of a goal and its layers (lists of literals) under the
    placement policy; a nullary literal is left out with nullary='omit'."""
    levels = [goal, *layers]
    out = set()
    for level, literals in enumerate(levels):
        for text in literals:
            ground = task.literal(text)
            if nullary == "omit" and not ground.atom.objects:
                continue
            found = [k for k, other in enumerate(levels) if text in other]
            if (policy == "lowest" and level != found[0]) or (policy == "highest" and level != found[-1]):
                continue
            sign = "+" if ground.positive else "-"
            out.add((2 if level == 0 else SUBGOAL_ROLE, f"[{sign}]{ground.atom}[{'s' * level}g]"))
    return out


@pytest.mark.parametrize("nullary", ["auxiliary", "arity0", "omit"])
@pytest.mark.parametrize("policy", ["every", "lowest", "highest"])
def test_static_literals_of_layers_are_placed_and_satisfied_like_slotted_ones(tmp_path, policy, nullary):
    task = depot_task(tmp_path)
    state = task.initial_state
    encoder = make(task, history=False, nullary=nullary, repeated_literals=policy,
                   goal_derivations=("plain", "satisfied", "unsatisfied"), targets=("goal", "subgoal"),
                   goal_node_in="plain")
    instance_goal = [str(x) for x in task.encoding_goal]
    states = [state] * len(DEPOT_LAYERS)
    layers = encoding.subgoal_masks(encoder, DEPOT_LAYERS, fixed="encode")
    goals = encoding.goal_masks(encoder, DEPOT_GOALS, fixed="encode")
    true = {str(a) for a in [*state.atoms(), *task.formalism.static_init]}
    for given in (None, goals):
        batch = encoder.encode(states, goals=given, subgoals=layers)
        for graph in range(len(states)):
            goal = instance_goal if given is None else DEPOT_GOALS[graph]
            expected = placed(task, goal, DEPOT_LAYERS[graph], policy, nullary)
            names = encoder.entity_names(batch, graph)
            begin = int(batch.entity_offsets[graph])
            roles = batch.entity_role[begin:int(batch.entity_offsets[graph + 1])].tolist()
            assert {(r, n) for n, r in zip(names, roles) if r in (2, SUBGOAL_ROLE)} == expected
            relations = encoder.describe(batch, graph).relations
            for _, name in expected:
                sign, rest = name[1], name[3:]
                atom, level = rest[: rest.rindex("[")], rest[rest.rindex("[") :]
                holds = (atom in true) == (sign == "+")
                predicate = atom[1:-1].split()[0]
                derived = f"[{sign}]{predicate}{level}[{'sat' if holds else 'unsat'}]"
                assert any(row[0] == name for row in relations[f"[{sign}]{predicate}{level}"]), name
                assert relations[derived], derived
            if given is None:
                assert batch.goal_complete.tolist()[graph] == int(task.encoding_goal_complete)
        # single rows, a stream and a mutable stream give the batch
        for graph in range(len(states)):
            one = encoder.encode([state], goals=None if given is None else encoding.goal_masks(
                encoder, [DEPOT_GOALS[graph]], fixed="encode"),
                subgoals=encoding.subgoal_masks(encoder, [DEPOT_LAYERS[graph]], fixed="encode"))
            assert encoder.describe(one, 0).relations == encoder.describe(batch, graph).relations
        stream = encoder.stream()
        mutable = encoder.mutable_stream()
        for graph in range(len(states)):
            row = {"subgoals": encoding.subgoal_masks(encoder, [DEPOT_LAYERS[graph]], fixed="encode")}
            if given is not None:
                row["goals"] = encoding.goal_masks(encoder, [DEPOT_GOALS[graph]], fixed="encode")
            stream.append([state], **row)
            mutable.append([graph], [state], **row)
        same(stream.flush(), batch)
        same(mutable.flush(), batch)


def test_constant_literals_of_layers_beyond_the_levels_are_refused(tmp_path):
    task = depot_task(tmp_path)
    encoder = make(task, history=False, max_goal_level=1, targets=("subgoal",), **UNDIVIDED)
    within = encoding.subgoal_masks(encoder, [[["(at a)", "(heavy a)"]]], fixed="encode")
    names = encoder.entity_names(encoder.encode([task.initial_state], subgoals=within), 0)
    assert "[+](heavy a)[sg]" in names
    beyond = within.constants.copy()
    beyond[0, 0, 0] = 1
    masks = encoding.LayerMasks(within.pos, within.neg, None, None, within.unsatisfiable, constants=beyond)
    with pytest.raises(ValueError, match="subgoal layers of row 0: constant literal 0 has the layer 1, outside"):
        encoder.encode([task.initial_state], subgoals=masks)
