"""Encoding the rows of a task suite: one encoder per domain, and a mixed batch encoded as a dictionary of batches per
domain together with each row's index in its batch."""

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import python_lines, text_task, walk
from test_encoding_pool import arrays_equal
from test_rl_table import gpu_device, sets  # noqa: F401  (sets, a fixture: the table instances of several domains)
from test_rl_task_suite import SUITES, suite_batch, suite_of  # noqa: F401
from encoding_options import UNDIVIDED

OPTIONS = dict(targets=("action", "goal"), **UNDIVIDED, predicate_virtual_nodes=True)


def encode_domain_alone(suite, d, states, ids, **extra):
    """What encoding the rows of domain `d` with that domain's encoder alone gives, rows in the order of the call."""
    table = suite.tables[d]
    rows = np.flatnonzero(np.asarray(suite.domain_of)[ids] == d)
    local = np.asarray(suite.local_ids, np.int32)[ids[rows]]
    own = np.ascontiguousarray(states[rows][:, : table.words])
    encoder = encoding.FlatRelationEncoder(table, **OPTIONS)
    return rows, local, own, encoder


@pytest.mark.parametrize("key", ["gripper+blocks", "four"])
@pytest.mark.parametrize("grouped", [False, True])
def test_a_mixed_batch_is_one_batch_per_domain_equal_to_encoding_each_domain_alone(sets, key, grouped):  # noqa: F811
    suite = suite_of(sets, key)
    states, ids = suite_batch(suite, grouped=grouped)
    suite_encoder = encoding.SuiteEncoder(suite, **OPTIONS)
    result = suite_encoder.encode(states, ids, actions=True)

    assert set(result) == set(np.asarray(suite.domain_of)[ids].tolist())
    assert result.num_rows == len(ids) and len(result) == len(result.batches)
    assert np.array_equal(result.task_ids, ids)
    for d in result:
        rows, local, own, encoder = encode_domain_alone(suite, d, states, ids)
        expansion = rl.expand(suite.tables[d], own, local)
        alone = encoder.encode(own, local, actions=expansion)
        arrays_equal(result[d], alone)
        assert np.array_equal(result.rows[d], rows)
        assert np.array_equal(np.asarray(result[d].task_ids), local)
        arrays_equal_expansions(result.expansions[d], expansion)
        assert result[d].schema.schema_fingerprint == suite_encoder.schemas[d].schema_fingerprint

    # each row's index in its batch: row i is graph index[i] of its domain's batch
    assert np.array_equal(result.domain, np.asarray(suite.domain_of)[ids])
    for i in range(result.num_rows):
        d, g = result.graph(i)
        assert d == result.domain[i] and result.rows[d][g] == i
        assert int(result[d].task_ids[g]) == int(suite.local_ids[int(ids[i])])
    counts = np.bincount(result.domain, minlength=suite.num_domains)
    for d in result:
        assert result[d].num_graphs == counts[d]
        assert sorted(result.index[result.domain == d]) == list(range(counts[d]))


def arrays_equal_expansions(a, b):
    for name in ("succ", "schema", "binding", "offsets", "parent"):
        assert np.array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name))), name


def test_row_indices_map_a_policys_choice_back_to_the_suite_row(sets):  # noqa: F811
    suite = suite_of(sets, "gripper+blocks")
    states, ids = suite_batch(suite)
    encoder = encoding.SuiteEncoder(suite, **OPTIONS)
    result = encoder.encode(states, ids, actions=True)
    for d in result:
        batch, expansion = result[d], result.expansions[d]
        entities = encoding.action_entities(batch)
        rows = encoding.action_rows(batch, expansion, entities)
        graphs = np.searchsorted(np.asarray(batch.entity_offsets), entities, side="right") - 1
        for g, row in zip(graphs.tolist(), rows.tolist()):
            suite_row = result.rows[d][g]
            # the action is a row of the expansion of the suite row's state
            assert expansion.offsets[g] <= row < expansion.offsets[g + 1]
            assert int(np.asarray(expansion.parent)[row]) == g
            assert result.domain[suite_row] == d


def test_inputs_per_row_are_split_by_domain(sets):  # noqa: F811
    suite = suite_of(sets, "four")
    states, ids = suite_batch(suite)
    goal_pos, goal_neg = (np.zeros((len(ids), suite.words), np.uint64) for _ in range(2))
    for i, g in enumerate(ids):  # one fluent goal literal per row: the first slot
        goal_pos[i, 0] = 1
    encoder = encoding.SuiteEncoder(suite, **OPTIONS)
    result = encoder.encode(states, ids, goals=(goal_pos, goal_neg), actions=False)
    shared = encoder.encode(states, ids, goals=(goal_pos[:1], goal_neg[:1]))
    for d in result:
        rows, local, own, domain_encoder = encode_domain_alone(suite, d, states, ids)
        alone = domain_encoder.encode(own, local, goals=(goal_pos[rows], goal_neg[rows]))
        arrays_equal(result[d], alone)
        arrays_equal(shared[d], domain_encoder.encode(own, local, goals=(goal_pos[:1], goal_neg[:1])))
    assert not result.expansions


def suite_definition():
    """A definition that binds to every domain: candidate objects and a trace of steps linked to their successors."""
    spec = encoding.EncodingSpec.preset(**OPTIONS)
    candidates = spec.input.object_rows("candidates", arity=1)
    spec.relation("candidate", each=candidates, slots=candidates.objects)
    trace = spec.input.sequence("trace", keep_last=3)
    step = spec.entities("step", each=trace, ref=trace.source_index, fields={"dt": trace.field("dt")})
    pair = trace.pairs(0, 1)
    spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    return spec


def definition_inputs(n, ring, seed=0):
    """Random arrays of suite_definition's inputs for n rows (objects 0 and 1, which every instance has), the trace in
    the ring layout or oldest first."""
    rng = np.random.default_rng(seed)
    count = rng.integers(0, 3, n).astype(np.int32)
    objects = rng.integers(0, 2, (n, 2, 1)).astype(np.int32)
    steps = rng.integers(0, 5, n).astype(np.int32)
    dt = rng.integers(0, 50, (n, 4)).astype(np.int32)
    head = rng.integers(0, 4, n).astype(np.int32)
    trace = encoding.SequenceRing(steps, head, dt=dt) if ring else {"count": steps, "dt": dt}
    return {"candidates": (count, objects), "trace": trace}


def rows_of(inputs, rows):
    out = {}
    for name, value in inputs.items():
        if isinstance(value, encoding.SequenceRing):
            out[name] = encoding.SequenceRing(value.count[rows], value.head[rows],
                                              **{k: v[rows] for k, v in value.fields.items()})
        elif isinstance(value, dict):
            out[name] = {k: v[rows] for k, v in value.items()}
        else:
            out[name] = tuple(v[rows] for v in value)
    return out


@pytest.mark.parametrize("ring", [False, True], ids=["plain", "ring"])
def test_definition_inputs_are_split_by_domain(sets, ring):  # noqa: F811
    """A suite of one definition per domain: each domain's batch is its encoder's encoding of its rows with their
    share of the inputs."""
    suite = suite_of(sets, "gripper+blocks")
    states, ids = suite_batch(suite)
    spec = suite_definition()
    encoder = encoding.SuiteEncoder(suite, spec=spec)
    inputs = definition_inputs(len(ids), ring)
    result = encoder.encode(states, ids, inputs=inputs)
    by_handle = encoder.encode(states, ids, inputs={spec.input[name]: value for name, value in inputs.items()})
    items = 0
    for d in result:
        rows, local, own, _ = encode_domain_alone(suite, d, states, ids)
        alone = encoder.encoders[d].encode(own, local, inputs=rows_of(inputs, rows))
        arrays_equal(result[d], alone)
        arrays_equal(by_handle[d], alone)
        items += len(alone.as_dict()["step_entity"])
    assert items
    with pytest.raises(TypeError, match="inputs must be a dict"):
        encoder.encode(states, ids, inputs=[inputs["trace"]])


def literal_mask_inputs(name, layout, shared):
    tasks = [text_task(name), text_task(name)]
    table = rl.TaskTable(tasks)
    encoder = encoding.SuiteEncoder(table, layout=layout, max_goal_level=1,
                                   targets=("goal", "subgoal"), **UNDIVIDED)
    ids = np.array([1, 0, 1], np.int32)
    states = np.asarray(table.initial_states())[ids]
    atoms = [str(a) for a in tasks[0].initial_state.atoms()]
    derived = [str(g) for g in tasks[0].encoding_goal if g.atom.kind == "derived"]
    rows = [[atoms[0], *derived], [f"(not {atoms[1]})"], [atoms[2]]]
    subgoals = [[[atoms[3]]], [[atoms[4], *derived]], [[f"(not {atoms[5]})"]]]
    mask_ids = ids[:1] if shared else ids
    goals = encoding.goal_masks(table, rows[:len(mask_ids)], mask_ids)
    layers = encoding.subgoal_masks(table, subgoals[:len(mask_ids)], mask_ids)
    return encoder, states, ids, goals, layers


@pytest.mark.parametrize("name", ["gripper__prob05", "philosophers__p03-phil4"])
@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("shared", [False, True])
def test_suite_accepts_literal_mask_objects(name, layout, shared):
    encoder, states, ids, goals, layers = literal_mask_inputs(name, layout, shared)
    actual = encoder.encode(states, ids, goals=goals, subgoals=layers)
    expected = encoder.encoders[0].encode(states, ids, goals=tuple(goals), subgoals=tuple(layers))
    arrays_equal(actual[0], expected)
    assert np.array_equal(actual.rows[0], np.arange(len(ids)))


def constant_mask_inputs(shared):
    """A suite encoder of two gripper instances, three rows and their goals and subgoal layers with constant literals
    (static literals that hold and fail), one row of masks for all with ``shared``."""
    tasks = [text_task("gripper__prob05"), text_task("gripper__prob05")]
    table = rl.TaskTable(tasks)
    encoder = encoding.SuiteEncoder(table, max_goal_level=1, targets=("goal", "subgoal"), **UNDIVIDED)
    ids = np.array([1, 0, 1], np.int32)
    states = np.asarray(table.initial_states())[ids]
    statics = [str(a) for a in tasks[0].formalism.static_init if a.predicate.name in ("ball", "room")]
    atoms = [str(a) for a in tasks[0].initial_state.atoms()]
    rows = [[atoms[0], statics[0]], [f"(not {statics[1]})"], []]
    subgoals = [[[statics[2]]], [[atoms[1]]], [[atoms[2], f"(not {statics[0]})"]]]
    mask_ids = ids[:1] if shared else ids
    goals = encoding.goal_masks(table, rows[:len(mask_ids)], mask_ids, fixed="encode")
    layers = encoding.subgoal_masks(table, subgoals[:len(mask_ids)], mask_ids, fixed="encode")
    return encoder, states, ids, goals, layers


@pytest.mark.parametrize("shared", [False, True])
def test_suite_keeps_the_constant_literals_of_mask_objects(shared):
    encoder, states, ids, goals, layers = constant_mask_inputs(shared)
    actual = encoder.encode(states, ids, goals=goals, subgoals=layers)
    arrays_equal(actual[0], encoder.encoders[0].encode(states, ids, goals=goals, subgoals=layers))
    without = encoder.encoders[0].encode(states, ids, goals=tuple(goals), subgoals=tuple(layers))
    assert len(actual[0].relation_args) > len(without.relation_args)


def test_expansions_that_are_given_are_used(sets):  # noqa: F811
    suite = suite_of(sets, "gripper+blocks")
    states, ids = suite_batch(suite)
    encoder = encoding.SuiteEncoder(suite, **OPTIONS)
    made = encoder.encode(states, ids, actions=True)
    given = encoder.encode(states, ids, actions=dict(made.expansions))
    for d in made:
        arrays_equal(made[d], given[d])
    only_first = encoder.encode(states, ids, actions={0: made.expansions[0]})
    assert set(only_first.expansions) == {0}
    assert only_first[0].as_dict()["relation_args"].shape == made[0].as_dict()["relation_args"].shape
    with pytest.raises(ValueError, match="actions name domain 5"):
        encoder.encode(states, ids, actions={5: made.expansions[0]})


def test_a_suite_of_one_domain_is_its_table(sets):  # noqa: F811
    table = rl.TaskTable(sets["gripper"])
    states = np.asarray(table.initial_states())
    ids = np.arange(len(table), dtype=np.int32)
    suite_result = encoding.SuiteEncoder(rl.TaskSuite([table]), **OPTIONS).encode(states, ids)
    alone = encoding.FlatRelationEncoder(table, **OPTIONS).encode(states, ids)
    assert list(suite_result) == [0] and np.array_equal(suite_result.index, np.arange(len(ids)))
    arrays_equal(suite_result[0], alone)
    from_table = encoding.SuiteEncoder(table, **OPTIONS)
    arrays_equal(from_table.encode(states, ids)[0], alone)


def test_a_list_of_states_is_grouped_by_domain_without_python_code_per_state(sets):  # noqa: F811
    suite = suite_of(sets, "gripper+blocks")
    states, ids = [], []
    for g in range(len(suite)):
        walked = walk(suite[g], steps=4, seed=g, walks=1)
        states += walked
        ids += [g] * len(walked)
    order = np.random.default_rng(0).permutation(len(ids))
    states, ids = [states[i] for i in order], np.asarray(ids, np.int32)[order]
    encoder = encoding.SuiteEncoder(suite, **OPTIONS)
    result = encoder.encode(states, ids)
    local = np.asarray(suite.local_ids, np.int32)
    for d in result:
        own = [states[i] for i in result.rows[d]]
        arrays_equal(result[d], encoder.encoders[d].encode(own, local[ids[result.rows[d]]]))
    many, many_ids = states * 8, np.tile(ids, 8)
    assert python_lines("encoding/_suite.py", lambda: encoder.encode(states, ids)) == python_lines(
        "encoding/_suite.py", lambda: encoder.encode(many, many_ids)
    )


def test_capacities_are_per_domain(sets):  # noqa: F811
    suite = suite_of(sets, "gripper+blocks")
    states, ids = suite_batch(suite)
    encoder = encoding.SuiteEncoder(suite, **OPTIONS)
    exact = encoder.encode(states, ids, actions=True)
    capacities = {d: dict(graphs=exact[d].num_graphs, entities=20000, args=200000, targets=10000) for d in exact}
    fixed = encoder.encode(states, ids, actions=True, capacities=capacities)
    for d in exact:
        assert fixed[d].relation_args.shape == (200000,) and not fixed[d].sizes["overflow"]
        assert np.array_equal(fixed[d].relation_args[: exact[d].relation_args.shape[0]], exact[d].relation_args)
    with pytest.raises(ValueError, match="no entry for domain 1"):
        encoder.encode(states, ids, capacities={0: capacities[0]})


def test_a_definition_batch_whose_expansion_overflows_is_all_zero_with_consistent_sizes(sets):  # noqa: F811
    """A definition that extends a preset with actions: an expansion past its successors bound gives each domain an
    overflowed batch whose sizes (each collection by name) and size words agree, as from_arrays requires."""
    suite = suite_of(sets, "gripper+blocks")
    states, ids = suite_batch(suite)
    spec = suite_definition()
    encoder = encoding.SuiteEncoder(suite, spec=spec)
    inputs = definition_inputs(len(ids), ring=False)
    capacities = {d: dict(graphs=len(ids), entities=20000, args=200000, targets=10000, collections={"step": 64},
                          successors=1) for d in range(suite.num_domains)}
    result = encoder.encode(states, ids, inputs=inputs, actions=True, capacities=capacities)
    for d in result:
        batch = result[d]
        sizes = batch.sizes
        assert sizes["overflow"] and sizes["capacity_overflow"] and not sizes["invalid_input"]
        assert sizes["collections"] == {"step": 0} and sizes["entities"] == 0
        arrays = batch.as_dict("numpy")
        assert arrays["sizes"].tolist() == [0, 0, 0, 0, 0, 1, 0]
        assert not any(value.any() for name, value in arrays.items() if isinstance(value, np.ndarray) and
                       name != "sizes")
        arrays_equal(encoding.FlatBatch.from_arrays(batch.schema, arrays, sizes=sizes), batch)


def test_suite_inputs_are_checked(sets):  # noqa: F811
    suite = suite_of(sets, "gripper+blocks")
    states, ids = suite_batch(suite)
    encoder = encoding.SuiteEncoder(suite)
    with pytest.raises(ValueError, match="task id"):
        encoder.encode(states, ids + 1000)
    with pytest.raises(ValueError, match="needs task_ids"):
        encoder.encode(states, None)
    with pytest.raises(TypeError, match="TaskSuite or a TaskTable"):
        encoding.SuiteEncoder([1, 2])


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["full", "rooted"])
def test_a_suite_of_horizon_encoders_is_encoded_by_domain(sets, dev, kind):  # noqa: F811
    """A suite call splits state rows by their domain, and a horizon encoder takes a HorizonView of one: the call says
    so for a view and for rows, and the encoder of a domain encodes its view."""
    suite = suite_of(sets, "gripper+blocks")
    states, ids = suite_batch(suite)
    roots, instances = np.asarray(suite.tables[0].initial_states(np.zeros(2, np.int32))), np.zeros(2, np.int32)
    if dev == "cuda":
        torch = pytest.importorskip("torch")
        device = gpu_device()
        states, roots = (torch.from_numpy(x.view(np.int64).copy()).to(device) for x in (states, roots))
        ids, instances = (torch.from_numpy(x).to(device) for x in (ids, instances))
    if kind == "full":
        encoder = encoding.SuiteEncoder(suite, encoding.FlatHorizonEncoder, horizon_mode="full")
    else:
        encoder = encoding.SuiteEncoder(suite, encoding.FlatRootedHorizonEncoder)
    view = encoding.horizon(suite.tables[0], roots, task_ids=instances)
    for argument in (view, states):
        with pytest.raises(ValueError, match="a suite call takes state rows, and .* encodes a HorizonView: .*encoders"):
            encoder.encode(argument, ids)
    assert encoder.encoders[0].encode(view).num_graphs == 2
    # an encoder of rows does not take a view
    for rows_encoder in (encoding.SuiteEncoder(suite), encoding.SuiteEncoder(suite, encoding.FlatTransitionEncoder)):
        with pytest.raises(TypeError, match="state rows.*HorizonView"):
            rows_encoder.encode(view, ids)


def test_horizon_encoders_work_per_domain(sets):  # noqa: F811
    suite = suite_of(sets, "gripper+blocks")
    states, ids = suite_batch(suite)
    encoder = encoding.SuiteEncoder(suite, encoding.FlatTransitionEncoder)
    result = encoder.encode(states, ids)
    for d in result:
        rows = result.rows[d]
        own = np.ascontiguousarray(states[rows][:, : suite.tables[d].words])
        local = np.asarray(suite.local_ids, np.int32)[ids[rows]]
        arrays_equal(result[d], encoding.FlatTransitionEncoder(suite.tables[d]).encode(own, local))


def test_a_suite_encoder_pickles_with_its_suite(sets):  # noqa: F811
    import pickle

    suite = suite_of(sets, "gripper+blocks")
    states, ids = suite_batch(suite)
    encoder = encoding.SuiteEncoder(suite, **OPTIONS)
    loaded = pickle.loads(pickle.dumps(encoder))
    first, second = encoder.encode(states, ids), loaded.encode(states, ids)
    assert list(first) == list(second)
    for d in first:
        arrays_equal(first[d], second[d])


def test_a_pool_over_a_suite_is_encoded_per_domain_and_stepped_with_the_mapped_actions(sets):  # noqa: F811
    suite = suite_of(sets, "gripper+blocks")
    pool = rl.CpuEnvPool(suite, num_envs=8, seed=0, max_steps=10, goals=True)
    encoder = encoding.SuiteEncoder(suite, **OPTIONS)
    step = pool.reset()
    for _ in range(5):
        goals = (step.goal_pos, step.goal_neg)
        result = encoder.encode(step.states, step.task_ids, goals=goals, actions=True)
        assert sorted(np.concatenate([result.rows[d] for d in result])) == list(range(8))
        indices = np.zeros(8, np.int32)
        rows_chosen = {}
        for d in result:
            batch, expansion = result[d], result.expansions[d]
            alone_rows, local, own, domain_encoder = encode_domain_alone(suite, d, np.asarray(step.states), np.asarray(step.task_ids))
            alone = domain_encoder.encode(
                own, local, goals=(np.asarray(step.goal_pos)[alone_rows], np.asarray(step.goal_neg)[alone_rows]),
                actions=rl.expand(suite.tables[d], own, local))
            arrays_equal(batch, alone)
            # the last action entity of every graph is the action each of its environments takes
            entities = encoding.action_entities(batch)
            owner = np.searchsorted(np.asarray(batch.entity_offsets), entities, side="right") - 1
            last = np.array([entities[owner == g][-1] for g in range(batch.num_graphs)])
            indices[result.rows[d]] = encoding.action_indices(batch, last)
            rows_chosen[d] = encoding.action_rows(batch, expansion, last)
        stepped = pool.step(step.env_ids, indices)
        assert not np.asarray(stepped.invalid).any()
        for d in result:
            successors = np.asarray(result.expansions[d].succ)[rows_chosen[d]]
            reached = np.asarray(stepped.final_states)[result.rows[d]][:, : successors.shape[1]]
            assert np.array_equal(reached, successors)
        step = stepped
