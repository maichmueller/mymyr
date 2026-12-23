"""What the goal nodes of a batch stand for: target_mask, goal_of_target, goal_masks_of, literal_keys and literal_text
against loops over the explicit arrays and against Task.literal, on NumPy, torch and JAX arrays in host memory, exact
and with capacities, over tables and suites; and the way of a goal from the policy that chooses it to the one that
reaches it. test_encoding_goal_helpers_device.py compares CUDA arrays with the host."""

import functools

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from mymyr.encoding import EncodingSpec, EventNames
from mymyr.encoding import _goals as goals_module
from conftest import text_task, walk
from goal_nodes_reference import graphs_of
from horizon_support import expand_horizons
from test_encoding_goal_nodes import FORMS, TASKS, Rows, rows_of  # noqa: F401

WITH_TARGETS = [form for form in FORMS if FORMS[form].get("targets")]


def numpy_of(value, kind=np.ndarray):
    assert isinstance(value, kind), type(value)
    return value.numpy() if hasattr(value, "detach") else np.asarray(value)


def capacities(batch, extra=7):
    """More than ``batch`` needs."""
    return dict(graphs=batch.num_graphs, entities=len(batch.entity_role) + extra,
                args=len(batch.relation_args) + 2 * extra, targets=len(batch.target_entity) + extra)


def groups_named(name, groups):
    """The target groups that hold the targets ``name``, by the words of their names."""
    kind, _, part = name.partition("_")
    return {group for group in groups if group.split("_")[0] == kind and part in ("", group.partition("_")[2])}


class Loops:
    """The answers of the helpers by loops over the graphs of a host batch, padded to ``graphs`` rows."""

    def __init__(self, batch, graphs=None):
        self.graphs = graphs_of(batch)
        self.names = batch.schema.options["targets"]
        self.groups = batch.schema.target_group_names
        self.rows = len(self.graphs) if graphs is None else graphs

    def mask(self, *names, targets=None):
        wanted = set().union(*(groups_named(name, self.groups) for name in names))
        out = [group in wanted for graph in self.graphs for _, group in graph.targets]
        return np.array(out + [False] * ((len(out) if targets is None else targets) - len(out)), bool)

    def key(self, graph, slot):
        if graph >= len(self.graphs) or not 0 <= slot < len(self.graphs[graph].targets):
            return -1
        entity, group = self.graphs[graph].targets[slot]
        return self.graphs[graph].entities[entity][1] if group.startswith(("goal", "subgoal")) else -1

    def questions(self):
        """Every slot of the graphs up to past the last, -1 and values outside every graph, as [G, K]."""
        most = max((len(graph.targets) for graph in self.graphs), default=0)
        return np.tile(np.concatenate([[-1, 1 << 30, -7], np.arange(most + 2)]), (self.rows, 1))

    def keys(self, slots):
        slots = np.asarray(slots)
        out = [self.key(g, int(slot)) for g, row in enumerate(slots) for slot in np.atleast_1d(row)]
        return np.array(out, np.int64).reshape(slots.shape)


@functools.cache
def mask_of(names):
    """target_mask of ``names`` as a function of the batch (one per names, which jax.jit compiles once)."""
    return lambda batch: encoding.target_mask(batch, *names)


def check(batch, loops, put=lambda x: x, kind=np.ndarray, wide=np.int64, call=lambda f, *a: f(*a), targets=None):
    """target_mask of every name and goal_of_target of every slot, as [G, K] and as [G]."""
    named = [(name,) for name in loops.names] + [tuple(loops.names)]
    named += [(kind_,) for kind_ in ("goal", "subgoal") if any(n.startswith(kind_ + "_") for n in loops.names)]
    for names in named:
        mask = numpy_of(call(mask_of(names), batch), kind)
        assert mask.dtype == bool
        np.testing.assert_array_equal(mask, loops.mask(*names, targets=targets), str(names))
    asked = loops.questions()
    for slots in (asked, *asked.T[::3]):
        keys = numpy_of(call(encoding.goal_of_target, batch, put(slots.copy())), kind)
        assert keys.dtype == wide
        np.testing.assert_array_equal(keys, loops.keys(slots))


# ----------------------------------------------------------------------------------------------- the targets of a batch


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("form", WITH_TARGETS)
def test_targets_are_picked_by_name_and_their_goals_by_key(rows_of, name, form):  # noqa: F811
    rows = rows_of(name)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    actions = ("actions",) if encoder.options["include_actions"] else ()
    for names in ((), ("goals", "subgoals", *actions)):
        inputs = rows.inputs(encoder, *names)
        batch = encoder.encode(rows.states, rows.task_ids, **inputs)
        loops = Loops(batch)
        check(batch, loops)
        assert loops.mask(*loops.names).all() == (not any(n.endswith("_plain") for n in loops.names))
        limits = capacities(batch)
        padded = encoder.encode(rows.states, rows.task_ids, capacities=limits, **inputs)
        check(padded, loops, targets=limits["targets"])


@pytest.mark.parametrize("form", ["every-target", "undivided"])
def test_batches_without_graphs_or_targets(rows_of, form):  # noqa: F811
    rows = rows_of("gripper__prob05")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    empty = encoder.encode(rows.states[:0])
    check(empty, Loops(empty))
    # rows with an empty goal have no goal targets
    goals = encoding.goal_masks(encoder, [[] for _ in rows.states])
    batch = encoder.encode(rows.states, goals=goals)
    assert not encoding.target_mask(batch, "goal", "subgoal").any() and len(batch.target_entity) == 0
    assert (encoding.goal_of_target(batch, np.zeros(len(rows.states), int)) == -1).all()
    padded = encoder.encode(rows.states, goals=goals, capacities=dict(
        graphs=len(rows.states), entities=len(batch.entity_role), args=len(batch.relation_args), targets=0))
    assert encoding.target_mask(padded, "goal").shape == (0,)
    assert (encoding.goal_of_target(padded, np.zeros((len(rows.states), 2), int)) == -1).all()


def test_the_targets_of_a_name_are_the_parts_together(rows_of):  # noqa: F811
    rows = rows_of("gripper__prob05")
    batch = encoding.FlatRelationEncoder(rows.table, targets=("goal", "action")).encode(rows.states, actions=True)
    satisfied, open_goals, goals, actions = (
        encoding.target_mask(batch, name) for name in ("goal_satisfied", "goal_unsatisfied", "goal", "action"))
    assert open_goals.any() and actions.any() and not (satisfied & open_goals).any()
    np.testing.assert_array_equal(goals, satisfied | open_goals)
    np.testing.assert_array_equal(encoding.target_mask(batch, "goal", "action"), goals | actions)
    assert (goals | actions).all()


@pytest.mark.parametrize("group", ["event", "history"])
def test_the_target_groups_of_a_definition(group):
    """The targets of a definition's relations, under a name of its own or as "history", beside those of a preset."""
    from test_encoding_events import event_relations, events_of, walked

    source, rows, history = walked(seed=2, steps=[0, 2, 3, 1])
    spec = EncodingSpec.preset(targets=("goal",))
    events = spec.input.sequence("events", keep_last=3)
    moment = spec.entities("moment", each=events, ref=events.source_index)
    event_relations(spec, moment, events.signed_atom_masks("seen"), events.tagged_bindings("did"),
                    names=EventNames(literal=lambda p, sign: f"seen{sign:+d}" + p.name,
                                     action=lambda a: "did:" + a.qualified_name, group=group), targets=True)
    encoder = encoding.FlatRelationEncoder(source, spec=spec)
    batch = encoder.encode(rows, inputs={"events": {k: v for k, v in events_of(history).items() if k != "at"}})
    groups = np.array(encoder.schema.target_group_names)[np.asarray(batch.target_group)]
    assert set(groups) == {"goal_satisfied", "goal_unsatisfied", group}
    np.testing.assert_array_equal(encoding.target_mask(batch, group), groups == group)
    np.testing.assert_array_equal(encoding.target_mask(batch, "goal"), groups != group)
    asked = Loops(batch).questions()
    keys, wanted = encoding.goal_of_target(batch, asked), Loops(batch).keys(asked)
    np.testing.assert_array_equal(keys, wanted)
    assert (keys[:, 3:] >= 0).sum() == (groups != group).sum(), "a target of the definition is no goal"
    with pytest.raises(ValueError, match=f"no targets 'marked': its targets are 'goal_satisfied', 'goal_unsatisfied', "
                                         f"'{group}'$"):
        encoding.target_mask(batch, "marked")


def test_the_targets_of_a_horizon_are_its_states():
    task = text_task("blocks__probBLOCKS-8-0")
    encoder = encoding.FlatHorizonEncoder(task, horizon_mode="full")
    roots = np.ascontiguousarray(np.asarray(task.encode(walk(task, steps=6, walks=2)[:3])))
    view = expand_horizons(rl.as_table(task), roots, depth=1)
    batch = encoder.encode(view)
    mask = encoding.target_mask(batch, "state")
    assert mask.all() and len(mask) == len(view.nodes)
    with pytest.raises(ValueError, match="no targets 'goal': its targets are 'state'"):
        encoding.target_mask(batch, "goal")
    with pytest.raises(ValueError, match="no goal targets: its schema's targets are none"):
        encoding.goal_of_target(batch, np.zeros(3, int))


def test_names_and_batches_that_are_refused(rows_of):  # noqa: F811
    rows = rows_of("gripper__prob05")
    slots = np.zeros(len(rows.states), int)

    def batch(**options):
        return encoding.FlatRelationEncoder(rows.table, **options).encode(rows.states)

    divided = batch(targets=("goal",))
    with pytest.raises(ValueError, match="^mymyr: encoding: target_mask: name at least one kind of target"):
        encoding.target_mask(divided)
    for name in ("subgoal", "action", "goals", "goal_open", "goal_plain", "goal_added_satisfied",
                 "goal_kept_unsatisfied", "state", ""):
        with pytest.raises(ValueError, match="no targets .*: its targets are 'goal_satisfied', 'goal_unsatisfied'$"):
            encoding.target_mask(divided, "goal", name)
    with pytest.raises(ValueError, match="'goal_satisfied' is a part of the goals, and the goals of this batch are one "
                                         "undivided group: name 'goal'"):
        encoding.target_mask(batch(targets=("goal",), goal_derivations=("plain", "satisfied")), "goal_satisfied")
    for names in (("goal", "action"), ["goal"], None, 0):
        with pytest.raises(TypeError, match=r"^mymyr: encoding: target_mask: the names are strings.*, not "
                                            rf"{type(names).__name__}: .* write target_mask\(batch, \*names\)$"):
            encoding.target_mask(divided, names)
    only = batch(targets=("goal_unsatisfied",))
    assert encoding.target_mask(only, "goal").all()
    for name in ("goal_satisfied", "goal_added_unsatisfied"):
        with pytest.raises(ValueError, match=f"no targets '{name}': its targets are 'goal_unsatisfied'$"):
            encoding.target_mask(only, name)

    with pytest.raises(ValueError, match="no targets"):
        encoding.target_mask(batch(), "goal")
    with pytest.raises(ValueError, match="no goal targets: its schema's targets are 'action'"):
        encoding.goal_of_target(batch(targets=("action",)), slots)
    with pytest.raises(ValueError, match="goal_node_in='plain'.*not a literal key: encode with goal_node_in='every'"):
        encoding.goal_of_target(batch(targets=("goal",), goal_node_in="plain", goal_derivations=("plain", "satisfied")),
                                slots)
    for wrong in (slots[:-1], slots[:, None, None], np.int64(0)):
        with pytest.raises(ValueError, match="slots must be"):
            encoding.goal_of_target(divided, wrong)


def test_the_codes_of_the_groups_are_those_of_the_schema():
    task = text_task("gripper__prob05")
    names = encoding.EncodingSchema(task, targets=("goal", "action")).target_group_names
    assert {name: names.index(name) for name in goals_module._CODES} == goals_module._CODES
    basic = encoding.EncodingSchema(task).target_group_names
    assert len(basic) == goals_module._BASIC_CODES and names[: len(basic)] == basic


# ------------------------------------------------------------------------------------------------ keys, literals, masks


def arrays_of(task, texts, width=3):
    """The literals ``texts`` as (predicates, objects, positive)."""
    names = rl.as_table(task).predicate_names
    literals = [task.literal(text) for text in texts]
    predicates = np.array([names.index(literal.atom.predicate.name) for literal in literals], np.int32)
    objects = np.full((len(texts), width), -1, np.int32)
    for row, literal in enumerate(literals):
        own = list(literal.atom.object_indices)
        objects[row, : len(own)] = own
    return predicates, objects, np.array([literal.positive for literal in literals], bool)


def key_by_hand(task, text, level=0):
    """The key of a literal from the slots that Task.literal gives; -1 without one."""
    literal = task.literal(text)
    derived = literal.atom.kind == "derived"
    slot = literal.atom.derived_slot if derived else literal.atom.slot
    return -1 if slot is None or slot < 0 else 16 * slot + 4 * level + 2 * derived + (not literal.positive)


def literals_of(rows, i=0):
    """Literals of instance ``i``: of its states and of the goals and layers of its rows, each with its negation."""
    texts = set()
    for goal, layers, task_id in zip(rows.goals, rows.layers, rows.task_ids):
        if task_id == i:
            texts.update(goal, *layers)
    texts |= {str(a) for state, t in zip(rows.states, rows.task_ids) if t == i
              for a in (*state.atoms(), *state.derived_atoms())}
    atoms = {text.removeprefix("(not ").replace("))", ")") for text in texts}
    atoms = sorted(a for a in atoms if not a.startswith(("(object ", "(number ")) and "@" not in a)
    if "blocked" in rows.table.predicate_names:
        atoms += ["(blocked o0)", "(blocked o1)"]  # derived
    return atoms + [f"(not {a})" for a in atoms]


@pytest.mark.parametrize("name", TASKS)
def test_keys_name_the_literals_of_a_task(rows_of, name):  # noqa: F811
    rows = rows_of(name)
    task, texts = rows.table.tasks[0], literals_of(rows)
    predicates, objects, positive = arrays_of(task, texts)
    encoder = encoding.FlatRelationEncoder(rows.table)
    for source in (task, rows.table, encoder):
        for level in range(4):
            keys = encoding.literal_keys(source, predicates, objects, positive, level)
            assert keys.dtype == np.int32
            assert keys.tolist() == [key_by_hand(task, text, level) for text in texts]
        levels = np.arange(len(texts)) % 4
        mixed = encoding.literal_keys(source, predicates, objects, positive, levels)
        assert mixed.tolist() == [key_by_hand(task, text, level) for text, level in zip(texts, levels)]
        # one sign for all
        assert (encoding.literal_keys(source, predicates, objects, False)
                == encoding.literal_keys(source, predicates, objects, np.zeros(len(texts), bool))).all()
        slotted = mixed >= 0
        written = encoding.literal_text(source, mixed)
        assert [text for text, has in zip(written, slotted) if has] == [
            str(task.literal(text)) for text, has in zip(texts, slotted) if has]
        assert not any(text for text, has in zip(written, slotted) if not has)
    assert slotted.any()


@pytest.mark.parametrize("name", TASKS)
def test_keys_of_goal_targets_are_the_keys_of_their_literals(rows_of, name):  # noqa: F811
    """The key of a goal target, its text and the mask of the text's literal are one literal, for goals of the
    instance, of rows and of layers, in every state."""
    rows = rows_of(name)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, targets=("goal", "subgoal"))
    for names in ((), ("goals", "subgoals")):
        batch = encoder.encode(rows.states, rows.task_ids, **rows.inputs(encoder, *names))
        loops = Loops(batch)
        asked = loops.questions()
        keys = encoding.goal_of_target(batch, asked)
        entities = np.asarray(batch.target_entity)
        seen = 0
        for g in range(batch.num_graphs):
            labels = encoder.entity_names(batch, g)
            own = keys[g][keys[g] >= 0]
            texts = encoding.literal_text(encoder, own)
            seen += len(texts)
            again = encoding.literal_keys(encoder, *arrays_of(rows.table.tasks[0], texts), level=(own >> 2) & 3)
            assert again.tolist() == own.tolist()
            place = {key: slot for slot, key in zip(asked[g], keys[g]) if key >= 0}
            for key, text in zip(own.tolist(), texts):
                label = labels[entities[batch.target_offsets[g] + place[key]] - batch.entity_offsets[g]]
                sign = "[-]" if text.startswith("(not ") else "[+]"
                assert label.startswith(sign + text.removeprefix("(not ").replace("))", ")") + "[")
        assert seen
        chosen = keys[:, 3:].T.reshape(-1)
        chosen = chosen[chosen >= 0]
        expected = encoding.goal_masks(encoder, [[t] for t in encoding.literal_text(encoder, chosen)])
        masks = encoding.goal_masks_of(encoder, chosen)
        for a, b in zip(masks, expected, strict=True):
            assert a.dtype == b.dtype and np.array_equal(a, b)
        assert not masks.unsatisfiable.any() and masks.status is None


def test_the_goal_targets_of_every_state_are_the_goal_of_the_instance(rows_of):  # noqa: F811
    for name in TASKS:
        rows = rows_of(name)
        task = rows.table.tasks[0]
        goal = [str(literal) for literal in task.encoding_goal if key_by_hand(task, str(literal)) >= 0]
        encoder = encoding.FlatRelationEncoder(rows.table, targets=("goal",))
        slots = np.tile(np.arange(len(task.encoding_goal)), (len(rows.states), 1))
        for keys in encoding.goal_of_target(encoder.encode(rows.states), slots):
            assert sorted(encoding.literal_text(encoder, keys[keys >= 0])) == sorted(goal)


def test_a_goal_that_one_policy_chooses_is_the_goal_of_another(rows_of):  # noqa: F811
    """An encoder shows the open goals as targets; the literal of a chosen one is the whole goal of a second encoder."""
    rows = rows_of("logistics00__probLOGISTICS-6-1")
    task = rows.table.tasks[0]
    high = encoding.FlatRelationEncoder(rows.table, targets=("goal_unsatisfied",))
    low = encoding.FlatRelationEncoder(rows.table, targets=("goal",))
    batch = high.encode(rows.states)
    count = batch.target_offsets[1:] - batch.target_offsets[:-1]
    assert (count > 0).all()
    slots = np.arange(len(count)) % count
    keys = encoding.goal_of_target(batch, slots)
    goals = encoding.goal_masks_of(low, keys)
    lower = low.encode(rows.states, goals=goals)
    np.testing.assert_array_equal(encoding.goal_of_target(lower, np.zeros(len(count), int)), keys)
    assert np.diff(lower.target_offsets).tolist() == [1] * len(count)
    for state, text, graph in zip(rows.states, encoding.literal_text(low, keys), graphs_of(lower)):
        assert not state.holds(task.literal(text))
        assert [group for _, group in graph.targets] == ["goal_unsatisfied"]


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_a_chosen_goal_is_the_goal_of_an_environment(rows_of, framework):  # noqa: F811
    """The masks of chosen goals reset environments with goals of their own, which their graphs then hold: three open
    goals, and a literal that already holds, whose environment is at its goal."""
    module = pytest.importorskip(f"mymyr.rl.{framework}")
    table = rows_of("gripper__prob05").table
    encoder = encoding.FlatRelationEncoder(table, targets=("goal",))
    held = int(encoding.literal_keys(encoder, *arrays_of(table.tasks[0], ["(at o2 o0)"]))[0])
    sizes = encoder.capacity_bounds(table, 4)

    def goals_for(batch, put):
        keys = encoding.goal_of_target(batch, put([0, 2, 5, -1]))  # -1: no target
        return encoding.goal_masks_of(table, keys + put([0, 0, 0, held + 1]), fluent_only=True)

    if framework == "torch":
        from torch import tensor as put

        env = module.BatchedEnv(table, 4, device="cpu", goals=True, observation=encoder, obs_capacities=sizes)
        goals = goals_for(env.observation().encoding, put)
        env.reset(goal_pos=goals.pos, goal_neg=goals.neg)
        graph, at_goal = env.observation().encoding, env.at_goal
    else:
        import jax
        from jax.numpy import asarray as put

        env = module.Env(table, device=jax.devices("cpu")[0], goals=True, observation=encoder, obs_capacities=sizes)
        ids = np.zeros(4, np.int32)
        _, seen = env.reset(0, ids)
        goals = goals_for(seen.encoding, put)
        _, seen = env.reset(0, ids, goal_pos=goals.pos, goal_neg=goals.neg)
        graph, at_goal = seen.encoding, seen.at_goal
    assert np.diff(np.asarray(graph.target_offsets)).tolist() == [1, 1, 1, 1]
    texts = encoding.literal_text(encoder, encoding.goal_of_target(graph, put([0, 0, 0, 0])))
    assert len(set(texts)) == 4 and all(text.startswith("(at o") for text in texts)
    assert np.asarray(at_goal).astype(bool).tolist() == [False, False, False, True]
    assert np.asarray(encoding.target_mask(graph, "goal_satisfied"))[:4].tolist() == [False, False, False, True]


def test_keys_without_a_goal_and_levels_give_the_same_masks(rows_of):  # noqa: F811
    rows = rows_of("philosophers__p03-phil4")  # with derived goals
    source, task = rows.table, rows.table.tasks[0]
    texts = [t for t in literals_of(rows) if key_by_hand(task, t) >= 0]
    assert {key_by_hand(task, t) & 2 for t in texts} == {0, 2}
    keys = np.array([key_by_hand(task, t) for t in texts])
    base = encoding.goal_masks_of(source, keys)
    for level in range(4):
        for a, b in zip(encoding.goal_masks_of(task, keys + 4 * level, np.zeros(len(keys), int)), base, strict=True):
            np.testing.assert_array_equal(a, b)
    mixed = np.where(np.arange(len(keys)) % 2, keys, -1)
    masks = encoding.goal_masks_of(source, mixed)
    for a, b in zip(masks, base, strict=True):
        np.testing.assert_array_equal(a, np.where((mixed >= 0)[:, None], b, 0))
    assert not masks.unsatisfiable.any()
    empty = encoding.goal_masks_of(source, np.zeros(0, np.int32), np.zeros(0, np.int32))
    assert [m.shape for m in empty] == [(0, m.shape[1]) for m in base] and encoding.literal_text(source, []) == []
    assert encoding.literal_keys(source, np.zeros(0, int), np.zeros((0, 3), int)).shape == (0,)


@pytest.mark.parametrize("framework", ["numpy", "torch", "jax"])
def test_the_goals_of_an_environment_are_refused_a_derived_literal(rows_of, framework):  # noqa: F811
    """Its masks have no bit for one: the fluent masks alone would be the empty goal, which every state satisfies."""
    rows = rows_of("philosophers__p03-phil4")
    encoder, task = encoding.FlatRelationEncoder(rows.table), rows.table.tasks[0]
    keys = np.array([key_by_hand(task, text) for text in literals_of(rows)])
    derived = (keys >= 0) & (keys >> 1 & 1 == 1)
    assert derived.any() and (~derived).any()
    put = np.asarray if framework == "numpy" else getattr(pytest.importorskip(
        {"torch": "torch", "jax": "jax.numpy"}[framework]), "asarray")
    masks = encoding.goal_masks_of(encoder, put(keys))
    assert not np.asarray(masks.pos)[derived].any() and not np.asarray(masks.neg)[derived].any()
    fluent = encoding.goal_masks_of(encoder, put(keys[~derived]), fluent_only=True)
    assert len(fluent) == 2 and fluent.derived_pos is None and fluent.derived_neg is None
    for a, b in zip(encoding.goal_masks_of(encoder, put(keys[~derived])), fluent):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    row, some = int(derived.argmax()), np.where(np.arange(len(keys)) < derived.argmax(), -1, keys)
    if framework == "jax":
        refused = encoding.goal_masks_of(encoder, put(some), fluent_only=True)
        assert int(fluent.status) == 0 and int(refused.status) == 4
        set_rows = (np.asarray(refused.pos) | np.asarray(refused.neg)).any(1)
        np.testing.assert_array_equal(set_rows, ~derived & (some >= 0))
        return
    with pytest.raises(ValueError, match=f"^mymyr: encoding: goal_masks_of: the key {keys[row]} of row {row} is a "
                                         "literal of a derived predicate"):
        encoding.goal_masks_of(encoder, put(some), fluent_only=True)


def test_invalid_keys_and_literals_are_refused(rows_of):  # noqa: F811
    rows = rows_of("philosophers__p03-phil4")
    source = encoding.FlatRelationEncoder(rows.table)
    slots, derived = source.table.words * 64, source.table.derived_words * 64
    for key, text in ((16 * slots, "fluent slots"), (16 * derived + 2, "derived slots")):
        with pytest.raises(ValueError, match=f"key {key} of row 1 names no literal: its slot .* {text} of the source"):
            encoding.goal_masks_of(source, [-1, key])
        with pytest.raises(ValueError, match=f"{text} of task 0"):
            encoding.goal_masks_of(source, [-1, key], [0, 0])
        with pytest.raises(ValueError, match="^mymyr: "):
            encoding.literal_text(source, [key])
    for helper in (encoding.goal_masks_of, encoding.literal_text):
        with pytest.raises(ValueError, match="-3 .*is a goal literal of fixed truth"):
            helper(source, [0, -3])
        with pytest.raises((TypeError, ValueError), match="keys"):
            helper(source, [0.5])
    for wrong in ("gripper", 0, [source], np.zeros(1, np.int32), Rows):
        with pytest.raises(TypeError, match="^mymyr: encoding: expected an encoder, a mymyr.rl.TaskTable, a Task or a "
                                            "TaskHandle, not "):
            encoding.goal_masks_of(wrong, [0])
    with pytest.raises(ValueError, match="task id 1 is not in"):
        encoding.goal_masks_of(source, [0], [1])
    with pytest.raises(ValueError, match=r"task_ids must be \[2\]"):
        encoding.goal_masks_of(source, [0, 0], [0])
    with pytest.raises(ValueError, match="keys"):
        encoding.goal_masks_of(source, [[0]])
    with pytest.raises(ValueError, match="task"):
        encoding.literal_text(source, [0], task=1)
    predicates, objects, positive = arrays_of(rows.table.tasks[0], literals_of(rows)[:3])
    for level in (-1, 4, [0, 1, 4]):
        with pytest.raises(ValueError, match="level must be 0 for the goal or 1 to 3"):
            encoding.literal_keys(source, predicates, objects, positive, level)
    with pytest.raises(ValueError, match="level must be an int or"):
        encoding.literal_keys(source, predicates, objects, positive, [0, 1])
    with pytest.raises(ValueError, match="positive must be a bool or"):
        encoding.literal_keys(source, predicates, objects, positive[:2])
    with pytest.raises(ValueError, match="predicate"):
        encoding.literal_keys(source, [10**6, *predicates[1:]], objects, positive)
    with pytest.raises(ValueError, match="object"):
        encoding.literal_keys(source, predicates, np.full_like(objects, 10**6), positive)


@pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")
def test_a_table_reads_each_key_in_its_own_instance():
    from conftest import BLOCKS

    tasks = [mymyr.Task.from_pddl(BLOCKS / "domain.pddl", BLOCKS / f"{name}.pddl")
             for name in ("smedium", "probBLOCKS-8-0")]
    rows = Rows(tasks, seed=5)
    encoder = encoding.FlatRelationEncoder(rows.table, targets=("goal",))
    batch = encoder.encode(rows.states, rows.task_ids)
    keys = encoding.goal_of_target(batch, np.zeros(len(rows.states), int))
    ids = np.array(rows.task_ids)
    masks = encoding.goal_masks_of(encoder, keys, ids)
    texts = [encoding.literal_text(encoder, keys[g:g + 1], ids[g])[0] for g in range(len(ids))]
    expected = encoding.goal_masks(encoder, [[text] for text in texts], ids)
    for a, b in zip(masks, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    for i, task in enumerate(tasks):
        own = [t for t in literals_of(rows, i) if key_by_hand(task, t) >= 0]
        predicates, objects, positive = arrays_of(task, own)
        assert encoding.literal_keys(encoder, predicates, objects, positive, 0,
                                     np.full(len(own), i)).tolist() == [key_by_hand(task, t) for t in own]
        # a slot that only the larger instance has
    small, large = np.argsort([task.num_atoms for task in tasks]) if hasattr(tasks[0], "num_atoms") else (0, 1)
    counts = goals_module._slots_of(encoder).counts[:, 0]
    key = 16 * int(counts.max() - 1)
    encoding.goal_masks_of(encoder, [key], [int(counts.argmax())])
    with pytest.raises(ValueError, match=f"slots of task {int(counts.argmin())}"):
        encoding.goal_masks_of(encoder, [key], [int(counts.argmin())])
    with pytest.raises(ValueError):
        encoding.literal_text(encoder, [key], int(counts.argmin()))


# ------------------------------------------------------------------------------------------------ suites


def suite_of(rows_of):  # noqa: F811
    names = ["philosophers__p03-phil4", "gripper__prob05"]
    return names, rl.TaskSuite([rows_of(name).table for name in names])


def suite_rows(rows_of, names, per=4):  # noqa: F811
    """Rows of the domains in turn."""
    states = [rows_of(name).states[k] for k in range(per) for name in names]
    return states, np.array([d for _ in range(per) for d in range(len(names))])


@pytest.mark.parametrize("framework", ["numpy", "torch", "jax"])
def test_a_suite_answers_by_row(rows_of, framework):  # noqa: F811
    if framework != "numpy":
        pytest.importorskip(framework)
    names, suite = suite_of(rows_of)
    states, ids = suite_rows(rows_of, names)
    encoder = encoding.SuiteEncoder(suite, targets=("goal", "action"))
    batch = encoder.encode(states, ids, actions=True, framework=framework)
    singles = [encoding.FlatRelationEncoder(table, targets=("goal", "action")) for table in suite.tables]
    parts = [singles[d].encode([s for s, i in zip(states, ids) if i == d], actions=True) for d in range(2)]
    slots = np.tile(np.arange(-1, 12), (len(ids), 1))
    keys = numpy_of(encoding.goal_of_target(batch, slots), object)
    masks = encoding.target_mask(batch, "goal_unsatisfied")
    assert isinstance(masks, dict)
    for d, part in enumerate(parts):
        np.testing.assert_array_equal(keys[ids == d], Loops(part).keys(slots[ids == d]))
        np.testing.assert_array_equal(numpy_of(list(masks.values())[d], object), Loops(part).mask("goal_unsatisfied"))
    if framework != "numpy":
        return
    chosen = keys[:, 1]
    assert (chosen >= 0).all()
    goals = encoding.goal_masks_of(encoder, chosen, ids)
    texts = [encoding.literal_text(encoder, [key], i)[0] for key, i in zip(chosen, ids)]
    assert texts == [encoding.literal_text(suite, [key], i)[0] for key, i in zip(chosen, ids)]
    for row, (text, i) in enumerate(zip(texts, ids)):
        for a, b in zip(goals, encoding.goal_masks(suite.tables[i], [[text]])):  # no derived masks without slots
            np.testing.assert_array_equal(a[row, : b.shape[1]], b[0])
            assert not a[row, b.shape[1]:].any()
    lower = encoder.encode(states, ids, goals=goals)
    np.testing.assert_array_equal(encoding.goal_of_target(lower, np.zeros(len(ids), int)), chosen)
    # the predicate ids are those of each row's domain
    arrays = [arrays_of(suite.tables[i].tasks[0], [text]) for text, i in zip(texts, ids)]
    predicates, objects, positive = (np.concatenate(part) for part in zip(*arrays))
    for source in (suite, encoder):
        np.testing.assert_array_equal(encoding.literal_keys(source, predicates, objects, positive, 0, ids), chosen)
    with pytest.raises(ValueError, match="task_ids are required for a suite"):
        encoding.literal_keys(suite, predicates, objects)
    with pytest.raises(ValueError, match=r"task_ids must be in \[0, 2\)"):
        encoding.literal_keys(suite, predicates, objects, positive, 0, ids + 1)
    with pytest.raises(ValueError, match=r"task 2 is not in \[0, 2\)"):
        encoding.literal_text(suite, [0], 2)


def test_a_suite_whose_goals_have_no_keys_is_refused(rows_of):  # noqa: F811
    names, suite = suite_of(rows_of)
    states, ids = suite_rows(rows_of, names)
    batch = encoding.SuiteEncoder(suite, targets=("action",)).encode(states, ids)
    with pytest.raises(ValueError, match="no goal targets"):
        encoding.goal_of_target(batch, np.zeros(len(ids), int))
    with pytest.raises(ValueError, match="no targets 'goal'"):
        encoding.target_mask(batch, "goal")


# ------------------------------------------------------------------------------------------------ torch and JAX


@pytest.mark.parametrize("form", ["every-target", "undivided", "relation-major"])
def test_torch_arrays_in_host_memory(rows_of, form):  # noqa: F811
    torch = pytest.importorskip("torch")
    rows = rows_of("philosophers__p03-phil4")
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, **FORMS[form])
    inputs = rows.inputs(encoder, "goals", "subgoals", "actions")
    loops = Loops(encoder.encode(rows.states, rows.task_ids, **inputs))
    batch = encoder.encode(rows.states, rows.task_ids, framework="torch", **inputs)
    check(batch, loops, put=torch.from_numpy, kind=torch.Tensor)

    task, texts = rows.table.tasks[0], literals_of(rows)
    predicates, objects, positive = arrays_of(task, texts)
    levels = np.arange(len(texts)) % 4
    wanted = encoding.literal_keys(encoder, predicates, objects, positive, levels)
    keys = encoding.literal_keys(encoder, *map(torch.from_numpy, (predicates, objects, positive, levels)))
    assert keys.dtype == torch.int32
    np.testing.assert_array_equal(keys.numpy(), wanted)
    assert encoding.literal_text(encoder, keys) == encoding.literal_text(encoder, wanted)
    for ids in (None, torch.zeros(len(texts), dtype=torch.int32)):
        host, masks = encoding.goal_masks_of(encoder, wanted), encoding.goal_masks_of(encoder, keys, ids)
        assert masks.status is None and masks.unsatisfiable.dtype == torch.bool
        for a, b in zip(host, masks, strict=True):
            assert b.dtype == torch.int64
            np.testing.assert_array_equal(a, b.numpy().view(np.uint64))
    with pytest.raises(ValueError, match="names no literal"):
        encoding.goal_masks_of(encoder, torch.tensor([1 << 28]))
    with pytest.raises(ValueError, match="keys must be integers"):
        encoding.goal_masks_of(encoder, torch.zeros(2))


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("jitted", [False, True])
@pytest.mark.parametrize("name", ["gripper__prob05", "philosophers__p03-phil4"])
def test_jax_arrays(rows_of, name, jitted, wide):  # noqa: F811
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    from mymyr.encoding.jax import JaxFlatBatch
    from test_encoding_action_maps import jax_batch

    rows = rows_of(name)
    encoder = encoding.FlatRelationEncoder(rows.table, max_goal_level=2, targets=("goal", "subgoal", "action"))
    host = encoder.encode(rows.states, rows.task_ids, **rows.inputs(encoder, "goals", "subgoals", "actions"))
    task, texts = rows.table.tasks[0], literals_of(rows)
    predicates, objects, positive = arrays_of(task, texts)
    levels = np.arange(len(texts)) % 4
    wanted = encoding.literal_keys(encoder, predicates, objects, positive, levels)
    kinds, slots = encoding.literal_slots(encoder, predicates, objects)
    old = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", wide)
    cached = functools.cache(jax.jit)
    call = (lambda f, *a: cached(f)(*a)) if jitted else (lambda f, *a: f(*a))
    masks_of = functools.partial(encoding.goal_masks_of, encoder)
    keys_of = functools.partial(encoding.literal_keys, encoder)
    try:
        for live in (None, 0, 3, len(rows.states)) if jitted else (3,):
            part = host if live is None else encoder.encode(
                rows.states[:live], rows.task_ids[:live], **rows_inputs(rows, encoder, live))
            limits = capacities(part)
            batch = jax_batch(JaxFlatBatch, encoder, part, len(rows.states), limits, live)
            check(batch, Loops(part, graphs=len(rows.states)), put=jnp.asarray, kind=jax.Array,
                  wide=jnp.result_type(int), targets=limits["targets"], call=call)

        literals = tuple(map(jnp.asarray, (predicates, objects, positive)))
        keys, status = call(keys_of, *literals, jnp.asarray(levels))
        assert keys.dtype == jnp.int32 and status.dtype == jnp.uint32 and int(status) == 0
        np.testing.assert_array_equal(keys, wanted)
        keys, status = call(functools.partial(keys_of, positive=False, level=2), *literals[:2])
        assert int(status) == 0
        np.testing.assert_array_equal(keys, encoding.literal_keys(encoder, predicates, objects, False, 2))
        found = call(functools.partial(encoding.literal_slots, encoder), *literals[:2])
        np.testing.assert_array_equal(found[0], kinds)
        np.testing.assert_array_equal(found[1], slots)

        expected = encoding.goal_masks_of(encoder, wanted)
        ids = jnp.zeros(len(texts), jnp.int32)
        for arguments in ((jnp.asarray(wanted),), (jnp.asarray(wanted), ids)):
            masks = call(masks_of, *arguments)
            assert masks.status.dtype == jnp.uint32 and int(masks.status) == 0
            for a, b in zip(expected, masks, strict=True):
                assert b.dtype == jnp.uint32
                np.testing.assert_array_equal(a, np.ascontiguousarray(b).view(np.uint64))
        # what no literal is becomes an empty goal and a status
        bad = np.array([wanted.max(), -1, 1 << 28, -5])
        masks = call(masks_of, jnp.asarray(bad))
        assert int(masks.status) == 4 and np.asarray(masks.pos)[1:].any() == np.False_
        assert int(call(masks_of, jnp.asarray(bad[:2])).status) == 0
        assert int(call(masks_of, jnp.asarray(bad[:1]), jnp.ones(1, jnp.int32)).status) == 4
        keys, status = call(keys_of, literals[0].at[0].set(10**6), *literals[1:], jnp.asarray(levels))
        assert int(status) == 4 and int(keys[0]) == -1
        np.testing.assert_array_equal(keys[1:], wanted[1:])
        keys, status = call(keys_of, *literals, jnp.asarray(np.where(levels == 3, 7, levels)))
        assert int(status) == 4
        np.testing.assert_array_equal(keys, np.where(levels == 3, -1, wanted))
        keys, status = call(keys_of, *(x[:0] for x in literals), jnp.asarray(levels[:0]))
        assert keys.shape == (0,) and int(status) == 0
        assert call(masks_of, keys).pos.shape == (0, 2 * rows.table.words)
    finally:
        jax.clear_caches()
        jax.config.update("jax_enable_x64", old)


def rows_inputs(rows, encoder, live):
    """The inputs of the first ``live`` rows."""
    part = Rows.__new__(Rows)
    part.table, part.states, part.task_ids = rows.table, rows.states[:live], rows.task_ids[:live]
    part.goals, part.layers, part.steps = rows.goals[:live], rows.layers[:live], rows.steps[:live]
    return part.inputs(encoder, "goals", "subgoals", "actions")


def test_jax_literals_of_every_encoder_and_of_a_suite(rows_of):  # noqa: F811
    """The lookup takes encoders that do not encode JAX arrays, and the rows of a suite."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    rows = rows_of("philosophers__p03-phil4")
    task, texts = rows.table.tasks[0], literals_of(rows)[::3]
    arrays = arrays_of(task, texts)
    wanted = [key_by_hand(task, text) for text in texts]
    for encoder in (encoding.SimpleEncoder(rows.table), encoding.FlatHorizonEncoder(rows.table, horizon_mode="full"),
                    encoding.FlatRelationEncoder(rows.table, statics="shared")):
        keys, status = encoding.literal_keys(encoder, *map(jnp.asarray, arrays))
        assert keys.tolist() == wanted and int(status) == 0
        masks = encoding.goal_masks_of(encoder, keys)
        for a, b in zip(encoding.goal_masks_of(encoder, np.array(wanted)), masks, strict=True):
            np.testing.assert_array_equal(a, np.ascontiguousarray(b).view(np.uint64))
    for source in (rows.table, task):
        with pytest.raises(TypeError, match="need an encoder"):
            encoding.literal_keys(source, *map(jnp.asarray, arrays))

    names, suite = suite_of(rows_of)
    encoder = encoding.SuiteEncoder(suite)
    parts = [arrays_of(suite.tables[i].tasks[0], literals_of(rows_of(name))[:6]) for i, name in enumerate(names)]
    predicates, objects, positive = (np.stack(part, 1).reshape(-1, *part[0].shape[1:]) for part in zip(*parts))
    ids = np.tile([0, 1], 6)
    wanted = encoding.literal_keys(suite, predicates, objects, positive, 1, ids)
    suite_keys = jax.jit(lambda p, o, s, i: encoding.literal_keys(encoder, p, o, s, 1, i))
    keys, status = suite_keys(*map(jnp.asarray, (predicates, objects, positive, ids)))
    np.testing.assert_array_equal(keys, wanted)
    assert int(status) == 0 and (wanted >= 0).any()
    keys, status = suite_keys(*map(jnp.asarray, (predicates, objects, positive, np.where(ids == 1, 2, ids))))
    np.testing.assert_array_equal(keys, np.where(ids == 1, -1, wanted))
    assert int(status) == 4
    masks = encoding.goal_masks_of(encoder, jnp.asarray(wanted), jnp.asarray(ids))
    assert int(masks.status) == 0
    for a, b in zip(encoding.goal_masks_of(encoder, wanted, ids), masks, strict=True):
        np.testing.assert_array_equal(a, np.ascontiguousarray(b).view(np.uint64))


def test_jax_chooses_a_goal_for_a_second_encoder(rows_of):  # noqa: F811
    """encode, choose, goal_masks_of and encode again in one compiled function."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    from mymyr.encoding.jax import encode

    rows = rows_of("logistics00__probLOGISTICS-6-1")
    high = encoding.FlatRelationEncoder(rows.table, targets=("goal_unsatisfied",))
    low = encoding.FlatRelationEncoder(rows.table, targets=("goal",))
    words = np.ascontiguousarray(np.asarray(rows.table.tasks[0].encode(rows.states)))
    halves = jnp.asarray(words.view(np.uint32))
    limits = [encoder.capacity_bounds(rows.table, len(words)) for encoder in (high, low)]
    limits = [{k: v for k, v in limit.items() if k in ("graphs", "entities", "args", "targets")} for limit in limits]

    def choose(states):
        batch = encode(high, states, capacities=limits[0])
        keys = encoding.goal_of_target(batch, jnp.zeros(len(words), jnp.int32))
        goals = encoding.goal_masks_of(low, keys)
        return keys, encode(low, states, goals=goals, capacities=limits[1]), goals.status

    keys, batch, status = jax.jit(choose)(halves)
    host = high.encode(rows.states)
    wanted = encoding.goal_of_target(host, np.zeros(len(words), int))
    np.testing.assert_array_equal(keys, wanted)
    assert int(status) == 0 and (wanted >= 0).all()
    np.testing.assert_array_equal(encoding.goal_of_target(batch, jnp.zeros(len(words), jnp.int32)), wanted)
    expected = low.encode(rows.states, goals=encoding.goal_masks_of(low, wanted))
    np.testing.assert_array_equal(np.asarray(batch.relation_counts), expected.relation_counts)
