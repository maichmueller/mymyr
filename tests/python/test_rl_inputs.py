"""mymyr.rl input providers of relation definitions on the host: attachments of PreviousObservation,
TransitionRecorder and ExternalInput to a definition's inputs and their checks, and HostInputs over CpuEnvPool rollouts
against an independent model of the environment loop (Oracle, shared with the torch and JAX provider tests): random
actions with invalid indices, legal self-loops, stuck and absorbing states, terminal steps with autoreset, partial
resets with reassigned task ids, autoresets into another domain of a suite and rings that wrap."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl

ROLLOUT = Path(__file__).resolve().parents[2] / "tests/data/pddl/rollout"
GRIPPER = Path(__file__).resolve().parents[2] / "tests/data/benchmarks/small/gripper"


@pytest.fixture(scope="module")
def table():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    return rl.TaskTable.from_pddl(str(ROLLOUT / "domain.pddl"), [str(ROLLOUT / f"p0{k}.pddl") for k in (1, 2, 3)])


@pytest.fixture(scope="module")
def suite(table):
    gripper = rl.TaskTable.from_pddl(str(GRIPPER / "domain.pddl"), [str(GRIPPER / "test_problem4.pddl")])
    return rl.TaskSuite([table, gripper])


def definition(capacity=3, keep_last=2, words=True, action=True, external=False):
    """A definition with a previous-words input, a trace with the three clock fields and optionally candidates."""
    spec = encoding.EncodingSpec()
    previous = spec.input.state_words("previous")
    at = spec.state.facts("at", arity=1)
    moved = at - previous.facts("at", arity=1)
    spec.relation("arrived", each=moved, slots=moved.objects)
    trace = spec.input.sequence("trace", keep_last=keep_last)
    fields = {name: trace.field(name) for name in ("age", "clock", "stamp")}
    step = spec.entities("step", each=trace, ref=trace.source_index, fields=fields)
    pair = trace.pairs(0, 1)
    spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    if external:
        candidates = spec.input.object_rows("candidates", arity=1)
        spec.relation("candidate", each=candidates, slots=candidates.objects)
    spec.freeze()
    providers = {previous: rl.PreviousObservation(),
                 trace: rl.TransitionRecorder(capacity, fields={"age": "age", "clock": "clock", "stamp": "timestamp"},
                                              words=words, action=action)}
    return spec, providers


# ---------------------------------------------------------------------------------------------- the oracle


class Item(NamedTuple):
    words: tuple
    schema: int
    binding: tuple
    clock: int
    timestamp: int
    added: tuple = ()  # the transition's effects (with the reached words)
    removed: tuple = ()


class Oracle:
    """The providers' contract as a Python model of the environment loop, one list of executed transitions per
    environment: a step makes the pre-step words the previous ones, appends a transition when the emitted schema is not
    -1 (keeping the newest ``capacity``), snapshots the final observation, then starts the autoreset rows over."""

    def __init__(self, n, capacity, autoreset):
        self.capacity = capacity
        self.autoreset = autoreset
        self.items = [[] for _ in range(n)]
        self.executed = [0] * n
        self.previous = [None] * n

    def reset(self, rows, words):
        for k, i in enumerate(rows):
            self.items[i] = []
            self.executed[i] = 0
            self.previous[i] = tuple(int(w) for w in words[k])

    def step(self, rows, pre_words, pre_steps, schema, binding, done, post_words, reached=None):
        """``post_words`` the rows after the autoreset; ``reached`` the states the transitions reached (before the
        autoreset), which give their effects."""
        for k, i in enumerate(rows):
            self.previous[i] = tuple(int(w) for w in pre_words[k])
            if schema[k] >= 0:
                effects = () if reached is None else (
                    tuple(int(r) & ~int(p) & 0xFFFFFFFFFFFFFFFF for p, r in zip(pre_words[k], reached[k])),
                    tuple(int(p) & ~int(r) & 0xFFFFFFFFFFFFFFFF for p, r in zip(pre_words[k], reached[k])))
                self.items[i].append(Item(self.previous[i], int(schema[k]), tuple(int(b) for b in binding[k]),
                                          self.executed[i], int(pre_steps[k]), *effects))
                self.executed[i] += 1
                del self.items[i][: -self.capacity]
        final = self.snapshot(rows)
        if self.autoreset:
            ended = [k for k in range(len(rows)) if done[k]]
            self.reset([rows[k] for k in ended], [post_words[k] for k in ended])
        return final

    def snapshot(self, rows):
        return [(self.previous[i], list(self.items[i]), self.executed[i]) for i in rows]


def numpy_words(x):
    """State words as uint64 (from uint64, torch's int64 bit patterns or JAX's uint32 halves)."""
    a = np.asarray(x.cpu() if hasattr(x, "cpu") else x)
    if a.dtype == np.uint32:
        return np.ascontiguousarray(a).view(np.uint64)
    return a.view(np.uint64) if a.dtype == np.int64 else a.astype(np.uint64)


def host(x):
    return None if x is None else np.asarray(x.cpu() if hasattr(x, "cpu") else x)


def check(snapshot, inputs, capacity, words=True, action=True, label_width=None):
    """The providers' arrays ``inputs`` (previous, trace) equal the oracle's ``snapshot``, row by row."""
    previous = numpy_words(inputs["previous"])
    trace = inputs["trace"]
    count, head = host(trace.count), host(trace.head)
    fields = {name: host(value) for name, value in trace.fields.items()}
    tw = None if trace.words is None else numpy_words(trace.words)
    schema, binding = host(trace.schema), host(trace.binding)
    assert count.dtype == np.int32 and head.dtype == np.int32
    for k, (prev, items, executed) in enumerate(snapshot):
        W = len(prev)
        assert tuple(previous[k, :W]) == prev, k
        assert count[k] == len(items) and 0 <= head[k] < capacity, (k, count[k], head[k], len(items))
        for j, item in enumerate(items):
            slot = (head[k] + j) % capacity
            assert fields["clock"][k, slot] == item.clock
            assert fields["age"][k, slot] == executed - item.clock
            assert fields["stamp"][k, slot] == item.timestamp
            if words:
                assert tuple(tw[k, slot, :W]) == item.words
            if action:
                assert schema[k, slot] == item.schema
                L = len(item.binding) if label_width is None else label_width
                assert tuple(binding[k, slot, :L]) == item.binding[:L]


# ---------------------------------------------------------------------------------------------- attachments


def test_attachments_resolve_by_handle_and_declare_their_mapping(table):
    spec, providers = definition()
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    attachments = rl._inputs.attach(providers, [encoder])
    assert [a.name for a in attachments] == ["previous", "trace"]
    previous, trace = attachments
    assert (previous.kind, previous.rows, previous.task, previous.time) == ("state_words", "env", "row",
                                                                           "previous observation")
    assert dict(previous.dtypes) == {"previous": "uint64"}
    assert trace.time == "after the transition" and not trace.optional
    assert dict(trace.dtypes) == {"trace.count": "int32", "trace.head": "int32", "trace.age": "int32",
                                  "trace.clock": "int32", "trace.stamp": "int32", "trace.words": "uint64",
                                  "trace.schema": "int32", "trace.binding": "int32"}
    # without an encoder the handles' own definition
    assert rl._inputs.attach(providers, None) == attachments


def test_attachment_refusals(table):
    spec, providers = definition()
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    previous = spec.input["previous"]
    trace = spec.input["trace"]
    with pytest.raises(ValueError, match="required input 'trace'"):
        rl._inputs.attach({previous: rl.PreviousObservation()}, [encoder])
    with pytest.raises(ValueError, match="provides a sequence input"):
        rl._inputs.attach({previous: rl.TransitionRecorder(2), trace: providers[trace]}, [encoder])
    with pytest.raises(ValueError, match="provides a state_words input"):
        rl._inputs.attach({previous: rl.PreviousObservation(), trace: rl.PreviousObservation()}, [encoder])
    with pytest.raises(ValueError, match="declares"):
        rl._inputs.attach({previous: rl.PreviousObservation(), trace: rl.TransitionRecorder(2, fields={"age": "age"})},
                          [encoder])
    # an equal definition is the same one (equal fingerprints); another one is refused
    rl._inputs.attach(definition()[1], [encoder])
    other, other_providers = definition(keep_last=3)
    with pytest.raises(ValueError, match="another definition"):
        rl._inputs.attach(other_providers, [encoder])
    with pytest.raises(TypeError, match="input handles"):
        rl._inputs.attach({spec.relation("arrived"): rl.PreviousObservation()}, [encoder])
    with pytest.raises(TypeError, match="PreviousObservation, a TransitionRecorder or an ExternalInput"):
        rl._inputs.attach({previous: "previous", trace: providers[trace]}, [encoder])
    with pytest.raises(ValueError, match="capacity of at least 1"):
        rl.TransitionRecorder(0)
    with pytest.raises(ValueError, match="maps sequence fields"):
        rl.TransitionRecorder(2, fields={"dt": "steps"})
    # an encoder of keyword options has no inputs: handles of a definition do not belong to it
    with pytest.raises(ValueError, match="another definition"):
        rl._inputs.attach(providers, [encoding.FlatRelationEncoder(table)])


def gripper_trace(fields=("age",), optional=False, keep_last=2):
    """A definition over gripper's robot with a trace of the int32 fields ``fields`` (and nothing else)."""
    spec = encoding.EncodingSpec()
    trace = spec.input.sequence("trace", keep_last=keep_last, optional=optional)
    step = spec.entities("step", each=trace, ref=trace.source_index,
                         fields={name: trace.field(name) for name in fields})
    pair = trace.pairs(0, 1)
    spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    spec.freeze()
    return spec


def rollout_previous():
    """A definition over the rollout domain with the previous words alone."""
    spec = encoding.EncodingSpec()
    previous = spec.input.state_words("previous")
    at = spec.state.facts("at", arity=1)
    moved = at - previous.facts("at", arity=1)
    spec.relation("arrived", each=moved, slots=moved.objects)
    spec.freeze()
    return spec


def test_attachments_over_the_definitions_of_several_domains(suite):
    """Each domain's definition declares its own inputs: a provider serves every definition that declares its input
    with the same contract (kind, fields, arity), an input is required if any definition requires it, and the inputs
    of each domain's encoder are the attached ones its definition declares."""
    a, b = rollout_previous(), gripper_trace()
    encoders = [encoding.FlatRelationEncoder(suite.tables[0], spec=a),
                encoding.FlatRelationEncoder(suite.tables[1], spec=b)]
    providers = {a.input["previous"]: rl.PreviousObservation(), b.input["trace"]: rl.TransitionRecorder(3, fields={"age": "age"})}
    attachments = rl._inputs.attach(providers, encoders)
    assert [x.name for x in attachments] == ["previous", "trace"]
    # one provider for the trace of two definitions with the same fields (other windows)
    c = gripper_trace(keep_last=3)
    shared = [encoding.FlatRelationEncoder(suite.tables[0], spec=gripper_trace()),
              encoding.FlatRelationEncoder(suite.tables[1], spec=c)]
    shared_attachments = rl._inputs.attach({c.input["trace"]: rl.TransitionRecorder(2, fields={"age": "age"})},
                                           shared)
    # the same name with other fields, kinds or arities: no provider serves both
    mixed = [encoding.FlatRelationEncoder(suite.tables[1], spec=b),
             encoding.FlatRelationEncoder(suite.tables[0], spec=gripper_trace(fields=("age", "clock")))]
    with pytest.raises(ValueError, match="the input 'trace' is declared differently"):
        rl._inputs.attach({b.input["trace"]: rl.TransitionRecorder(3, fields={"age": "age"})}, mixed)
    rows = encoding.EncodingSpec()
    named = rows.input.object_rows("previous", arity=1)
    rows.relation("named", each=named, slots=named.objects)
    rows.freeze()
    mixed = [encoding.FlatRelationEncoder(suite.tables[0], spec=a), encoding.FlatRelationEncoder(suite.tables[1], spec=rows)]
    with pytest.raises(ValueError, match="'previous' is a state_words in one domain's definition and a object_rows"):
        rl._inputs.attach({a.input["previous"]: rl.PreviousObservation()}, mixed)
    pairs = []
    for arity in (1, 2):
        spec = encoding.EncodingSpec()
        candidates = spec.input.object_rows("candidates", arity=arity)
        spec.relation("candidate", each=candidates, slots=candidates.objects)
        spec.freeze()
        pairs.append(spec)
    mixed = [encoding.FlatRelationEncoder(t, spec=s) for t, s in zip(suite.tables, pairs)]
    with pytest.raises(ValueError, match="the input 'candidates' is declared differently"):
        rl._inputs.attach({pairs[0].input["candidates"]: rl.ExternalInput((np.zeros(2, np.int32),
                                                                          np.zeros((2, 1, 1), np.int32)))}, mixed)
    # required in either definition: an optional declaration first does not hide the required one
    for first, second in ((True, False), (False, True)):
        specs = [gripper_trace(optional=first), gripper_trace(keep_last=3, optional=second)]
        both = [encoding.FlatRelationEncoder(t, spec=s) for t, s in zip((suite.tables[1], suite.tables[1]), specs)]
        with pytest.raises(ValueError, match="required input 'trace'"):
            rl._inputs.attach({}, both)
        attached = rl._inputs.attach({specs[0].input["trace"]: rl.TransitionRecorder(2, fields={"age": "age"})}, both)
        assert not attached[0].optional
    optional = [encoding.FlatRelationEncoder(suite.tables[1], spec=gripper_trace(optional=True)),
                encoding.FlatRelationEncoder(suite.tables[1], spec=gripper_trace(keep_last=3, optional=True))]
    assert rl._inputs.attach({}, optional) == ()
    # each domain's encoder takes the attached inputs its definition declares
    assert rl._inputs.domain_inputs(attachments, encoders) == (("previous",), ("trace",))
    assert rl._inputs.domain_inputs(shared_attachments, shared) == (("trace",), ("trace",))


def test_recorder_bytes_per_env():
    full = rl.TransitionRecorder(16, fields={"a": "age", "t": "timestamp"}, words=True, action=True)
    assert full.bytes_per_env(words=3, label_width=2) == 12 + 16 * (8 * 3 + 4 * 3 + 4 + 4)
    assert rl.TransitionRecorder(5).bytes_per_env(words=3, label_width=2) == 12
    assert rl.TransitionRecorder(5, fields={"c": "clock"}).bytes_per_env(3, 2) == 12 + 5 * 4
    spec, providers = definition(capacity=7)
    attachments = rl._inputs.attach(providers, None)
    recorder = providers[spec.input["trace"]]
    # the ring, the owner task, the previous words and the pre-step timestamp
    assert rl.bytes_per_env(attachments, 3, 2) == recorder.bytes_per_env(3, 2) + 4 + 8 * 3 + 4


def test_trace_logical_order():
    trace = rl.Trace(np.array([3, 0], np.int32), np.array([2, 0], np.int32), {})
    column = np.array([[10, 11, 12, 13], [0, 1, 2, 3]], np.int32)
    assert trace.logical(column).tolist() == [[12, 13, 10, 11], [0, 1, 2, 3]]


# ---------------------------------------------------------------------------------------------- host rollouts


def host_rollout(table, n, steps, capacity, seed, *, autoreset=True, max_steps=7, reset_every=5, next_ids=None,
                 dead_end_terminal=False):
    """A CpuEnvPool rollout with HostInputs, checked against the Oracle after every reset and step (the final
    observations' arrays too)."""
    spec, providers = definition(capacity=capacity)
    pool = rl.CpuEnvPool(table, n, seed=seed, max_steps=max_steps, autoreset=autoreset,
                         dead_end_terminal=dead_end_terminal, sampler=None)
    inputs = rl.HostInputs(providers, num_envs=n, words=table.words, label_width=pool.label_width,
                           autoreset=autoreset)
    oracle = Oracle(n, capacity, autoreset)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(table), n).astype(np.int32)
    batch = pool.reset(task_ids=ids)
    inputs.reset(batch)
    words = lambda b: np.asarray(b.states)[:, : table.words]  # noqa: E731
    oracle.reset(range(n), words(batch))
    rows, steps_before = words(batch).copy(), np.asarray(batch.steps).copy()
    seen = dict(moved=0, still=0, wrapped=0, done=0)
    for t in range(steps):
        if t and t % reset_every == 0:  # a partial reset into other instances
            env_ids = np.flatnonzero(rng.random(n) < 0.3).astype(np.int32)
            new_ids = rng.integers(0, len(table), len(env_ids)).astype(np.int32)
            batch = pool.reset(env_ids=env_ids, task_ids=new_ids)
            inputs.reset(batch)
            oracle.reset(env_ids.tolist(), words(batch))
            rows[env_ids], steps_before[env_ids] = words(batch), np.asarray(batch.steps)
        actions = rng.integers(-1, 6, n)  # invalid indices included
        nxt = None if next_ids is None else next_ids(rng, n)
        batch = pool.step(actions=actions, next_task_ids=nxt)
        final = inputs.step(batch)
        schema = np.asarray(batch.schema)
        done = np.asarray(batch.terminated) | np.asarray(batch.truncated)
        expected = oracle.step(list(range(n)), rows, steps_before, schema, np.asarray(batch.binding), done,
                               words(batch))
        check(expected, final, capacity)
        check(oracle.snapshot(range(n)), inputs.arrays(), capacity)
        seen["moved"] += int((schema >= 0).sum())
        seen["still"] += int((schema < 0).sum())
        seen["done"] += int(done.sum())
        seen["wrapped"] += sum(oracle.executed[i] > capacity for i in range(n))
        rows, steps_before = words(batch).copy(), np.asarray(batch.steps).copy()
    return seen


def test_host_rollout_matches_the_oracle(table):
    seen = host_rollout(table, 12, 60, capacity=3, seed=1)
    assert all(seen[k] > 0 for k in seen), seen


def test_host_rollout_without_autoreset_and_terminal_pits(table):
    seen = host_rollout(table, 8, 40, capacity=4, seed=2, autoreset=False, dead_end_terminal=True)
    assert seen["moved"] and seen["still"], seen


def test_host_rollout_across_domains(suite):
    """Autoresets into instances of either domain of a suite (next_task_ids), with rows as wide as the suite's."""
    seen = host_rollout(suite, 10, 50, capacity=2, seed=3,
                        next_ids=lambda rng, n: rng.integers(0, len(suite), n).astype(np.int32))
    assert seen["done"] and seen["wrapped"], seen


# ---------------------------------------------------------------------------------------------- encoding


def explicit_inputs(spec, snapshot, capacity, words):
    """The oracle's ``snapshot`` as plain arrays of the definition's inputs: the previous words uint64 [N, words] and
    the trace oldest first (``{'count': count, field: [N, capacity]}``, no head)."""
    n = len(snapshot)
    previous = np.zeros((n, words), np.uint64)
    count = np.zeros(n, np.int32)
    fields = {name: np.zeros((n, capacity), np.int32) for name in ("age", "clock", "stamp")}
    for k, (prev, items, executed) in enumerate(snapshot):
        previous[k, : len(prev)] = prev
        count[k] = len(items)
        for j, item in enumerate(items):
            fields["clock"][k, j] = item.clock
            fields["age"][k, j] = executed - item.clock
            fields["stamp"][k, j] = item.timestamp
    return {spec.input["previous"]: previous, spec.input["trace"]: {"count": count, **fields}}


def assert_same_batch(got, want):
    """Two FlatBatches hold the same scalars and arrays (on the host)."""
    a, b = got.as_dict(framework="numpy"), want.as_dict(framework="numpy")
    assert a.keys() == b.keys()
    for key, value in a.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, b[key], err_msg=key)
        else:
            assert value == b[key], key


def encode_rollout(table, providers, steps, capacity, seed, observe):
    """A CpuEnvPool rollout with HostInputs that hands every observation (the final ones too) to ``observe(arrays,
    snapshot, rows, task_ids)``: the providers' arrays and the oracle's snapshot of the same window."""
    n = 6
    pool = rl.CpuEnvPool(table, n, seed=seed, max_steps=7, sampler=None)
    inputs = rl.HostInputs(providers, num_envs=n, words=table.words, label_width=pool.label_width, autoreset=True)
    oracle = Oracle(n, capacity, True)
    rng = np.random.default_rng(seed)
    batch = pool.reset(task_ids=rng.integers(0, len(table), n).astype(np.int32))
    inputs.reset(batch)
    words = lambda b: np.asarray(b.states)[:, : table.words].copy()  # noqa: E731
    oracle.reset(range(n), words(batch))
    observe(inputs.arrays(), oracle.snapshot(range(n)), words(batch), np.asarray(batch.task_ids))
    for _ in range(steps):
        pre, pre_steps = words(batch), np.asarray(batch.steps).copy()
        batch = pool.step(actions=rng.integers(-1, 6, n))
        final = inputs.step(batch)
        done = np.asarray(batch.terminated) | np.asarray(batch.truncated)
        expected = oracle.step(list(range(n)), pre, pre_steps, np.asarray(batch.schema), np.asarray(batch.binding),
                               done, words(batch))
        observe(final, expected, words(batch), np.asarray(batch.task_ids))
        observe(inputs.arrays(), oracle.snapshot(range(n)), words(batch), np.asarray(batch.task_ids))


def test_host_providers_encode_like_explicit_arrays(table):
    """An encoder reads the providers' arrays (the previous words, the trace's ring as a SequenceRing) as it reads the
    oracle's plain arrays of the same window, oldest first: every observation and every final one, with rings that
    wrap and windows longer than the definition's keep_last."""
    spec, providers = definition(capacity=3)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    seen = dict(wrapped=0, items=0)

    def observe(arrays, snapshot, rows, task_ids):
        got = encoder.encode(rows, task_ids, inputs=rl._inputs.encoder_inputs(encoder, arrays))
        want = encoder.encode(rows, task_ids, inputs=explicit_inputs(spec, snapshot, 3, table.words))
        assert_same_batch(got, want)
        seen["wrapped"] += int((np.asarray(arrays["trace"].head) > 0).sum())
        seen["items"] += sum(len(graph["entity"]) for graph in got.collection("step").decode())

    encode_rollout(table, providers, 30, 3, 5, observe)
    assert seen["wrapped"] and seen["items"], seen


def test_host_external_inputs_are_the_callers_arrays(table):
    spec, providers = definition(external=True)
    candidates = spec.input["candidates"]
    count = np.zeros(4, np.int32)
    objects = np.zeros((4, 3, 1), np.int32)
    providers[candidates] = rl.ExternalInput((count, objects))
    inputs = rl.HostInputs(providers, num_envs=4, words=table.words, label_width=2, autoreset=True)
    count[:] = [1, 2, 0, 3]
    got = inputs.arrays([1, 3])["candidates"]
    assert got[0].tolist() == [2, 3] and got[1].shape == (2, 3, 1)
    with pytest.raises(ValueError, match="lead with the 5 environments"):
        rl.HostInputs(providers, num_envs=5, words=table.words, label_width=2, autoreset=True)
    providers[candidates] = rl.ExternalInput()
    with pytest.raises(ValueError, match="needs its arrays"):
        rl.HostInputs(providers, num_envs=4, words=table.words, label_width=2, autoreset=True)


def allocated_per_env(inputs):
    """The bytes per environment of every array a HostInputs holds (its own and its rings')."""
    arrays = [v for v in vars(inputs).values() if isinstance(v, np.ndarray)]
    for ring in inputs.rings.values():
        arrays += [v for v in vars(ring).values() if isinstance(v, np.ndarray)]
    return sum(a.nbytes for a in arrays) // inputs.num_envs


def test_host_inputs_report_the_bytes_they_allocate(table):
    """``nbytes_per_env`` is the storage the providers allocate per environment, at least the providers' state that
    ``rl.bytes_per_env`` gives; a recorder of clocks alone keeps its rings and the task."""
    spec, full = definition(capacity=4)
    clocks = rl.TransitionRecorder(4, fields={"age": "age", "clock": "clock", "stamp": "clock"})
    for providers in ({spec.input["trace"]: clocks}, full,
                      {spec.input["previous"]: rl.PreviousObservation(), spec.input["trace"]: clocks},
                      {spec.input["previous"]: rl.PreviousObservation()}):
        inputs = rl.HostInputs(providers, num_envs=5, words=table.words, label_width=2, autoreset=True)
        assert inputs.nbytes_per_env == allocated_per_env(inputs)
        assert inputs.nbytes_per_env >= rl.bytes_per_env(inputs.attachments, table.words, 2)
    inputs = rl.HostInputs({spec.input["trace"]: clocks}, num_envs=5, words=table.words, label_width=2,
                           autoreset=True)
    assert inputs.nbytes_per_env == rl.bytes_per_env(inputs.attachments, table.words, 2) == 4 + 12 + 4 * 4


def test_saved_host_inputs_encode_offline_as_they_are(table):
    """The ``inputs`` of a host rollout (a recorder's Trace among them, by input name) go to an ordinary encode call as
    they are and give the batch of the oracle's plain arrays of the same window."""
    spec, providers = definition(capacity=3)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    seen = dict(items=0)

    def observe(arrays, snapshot, rows, task_ids):
        assert isinstance(arrays["trace"], rl.Trace)
        got = encoder.encode(rows, task_ids, inputs=arrays)
        assert_same_batch(got, encoder.encode(rows, task_ids, inputs=explicit_inputs(spec, snapshot, 3, table.words)))
        seen["items"] += sum(len(graph["entity"]) for graph in got.collection("step").decode())

    encode_rollout(table, providers, 12, 3, 6, observe)
    assert seen["items"]
