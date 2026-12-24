"""The previous states of encoders that compare the goals with them (``encoder.reads_previous``), which the environments
supply themselves: mymyr.rl.HostInputs over a CpuEnvPool, the Gymnasium environments, torch's BatchedEnv (eager,
compiled and captured) and JAX's Env (jitted, scanned, vmapped), across resets, partial resets, autoresets, steps that
do not move, rows of another instance, restored snapshots and rollouts. Every observation, the final ones too, equals
the host's encoding of its rows with the previous states of a model of the environment loop.

The device cases run on the GPU that CUDA_VISIBLE_DEVICES names:

    env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_previous.py
"""

import numpy as np
import pytest

import mymyr
import row_tasks
from mymyr import encoding, rl
from mymyr.rl._inputs import attach
from conftest import ROOT, no_host_waits
from test_rl_inputs_compiled import (
    assert_exact, assert_padded, exact, jax_devices, jax_or_skip, on_host, reassign, step_at, torch_device,
    torch_or_skip, words64,
)

pytestmark = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the PDDL front end")

FOUR = ("added_satisfied", "added_unsatisfied", "kept_satisfied", "kept_unsatisfied")
PARTS = dict(goal_derivations=("satisfied", *FOUR), targets=tuple(f"goal_{part}" for part in FOUR),
             include_actions=False, include_numeric=False)
NEWLY = ("[sat+]", "[sat-]")  # the relations of the added parts end with these
CAPS = {"entities": 512, "args": 4096, "targets": 512}
DEVICES = ["cpu", "cuda"]


@pytest.fixture(scope="module")
def parts():
    """Instances with numeric fluents and derived atoms, among the goals too, whose goal literals change with most of
    the actions."""
    return rl.TaskTable([row_tasks.parts_task(name, extra=5 * k)
                         for k, name in enumerate(("literals", "derived", "static", "numeric"))])


GOALS = ("(and (at c1) (marked c0))", "(and (at c2) (marked c0))", "(and (at c0) (marked c1))")


@pytest.fixture(scope="module")
def table():
    """Instances of the bitset kernels, whose goal literals a move or two satisfy or undo."""
    data = ROOT / "tests/data/pddl/rollout"
    domain = mymyr.Domain.from_file(data / "domain.pddl")
    tasks = []
    for k, goal in enumerate(GOALS, 1):
        problem = (data / f"p0{k}.pddl").read_text()
        head, _, _ = problem.partition("(:goal")
        tasks.append(mymyr.Task(domain.instantiate_string(f"{head}(:goal {goal}))")))
    return rl.TaskTable(tasks)


@pytest.fixture(scope="module")
def beacons():
    """Instances with axioms, whose goals have derived literals."""
    data = ROOT / "tests/data/pddl/beacons"
    return rl.TaskTable.from_pddl(str(data / "domain.pddl"), [str(data / f"p0{k}.pddl") for k in (1, 2)])


@pytest.fixture(scope="module")
def suite(table):
    data = ROOT / "tests/data/benchmarks/small/gripper"
    return rl.TaskSuite([table, rl.TaskTable.from_pddl(str(data / "domain.pddl"), [str(data / "test_problem4.pddl")])])


@pytest.fixture(params=["parts", "rollout"])
def source(request, parts, table):
    """A table with numeric fluents and axioms, or one of the bitset kernels."""
    return parts if request.param == "parts" else table


@pytest.fixture(params=["beacons", "rollout"])
def plain(request, beacons, table):
    """Tables without numeric fluents, which the encoder in JAX does not take: one with axioms."""
    return beacons if request.param == "beacons" else table


def preset(source, **options):
    return encoding.FlatRelationEncoder(source, **{**PARTS, **options})


def extension(source):
    """A definition that extends the preset and has another input: the previous words by a name of its own."""
    spec = encoding.EncodingSpec.preset(**PARTS)
    earlier = spec.input.state_words("earlier")
    name = next(name for name in ("marked", "on", "lit") if name in source.tasks[0].predicates)
    left = earlier.facts(name, arity=1) - spec.state.facts(name, arity=1)
    spec.relation("left", each=left, slots=left.objects)
    return encoding.FlatRelationEncoder(source, spec=spec), {earlier: rl.PreviousObservation()}


def encoder_of(form, source):
    """The encoder and the providers that the caller attaches."""
    return (preset(source), {}) if form == "preset" else extension(source)


class Loop:
    """The previous state of every environment by definition, whole rows: after a step the state before it; at a reset,
    an autoreset and a row that its caller moved to another instance the state itself."""

    def __init__(self, encoder, words, autoreset=True):
        self.encoder, self.words, self.autoreset = encoder, words, autoreset
        self.previous = None
        self.newly = 0  # the tuples of the added relations

    def reset(self, states, rows=slice(None)):
        states = states64(states)
        if self.previous is None:
            self.previous = states.copy()
        self.previous[rows] = states[rows]

    def step(self, before, states, done):
        """The previous states of the final observations; those of the next ones are kept."""
        before, states, done = states64(before), states64(states), np.asarray(on_host(done))
        self.previous = np.where(done[:, None], states, before) if self.autoreset else before
        return before

    def batch(self, states, task_ids, previous, goals=None, graphs=None, caps=CAPS):
        """The host's batch of rows, exact or with room for ``graphs`` rows."""
        given = {} if goals is None else {"goals": tuple(words64(x, self.words) for x in goals)}
        states = states64(states)
        if "earlier" in {record["name"] for record in self.encoder.spec.to_dict()["inputs"]}:
            given["inputs"] = {"earlier": previous[:, : self.words].copy()}
        out = self.encoder.encode(states, np.asarray(on_host(task_ids), np.int32), previous=previous, **given,
                                  capacities=None if graphs is None else {"graphs": graphs, **caps})
        names = self.encoder.relation_names
        counts = np.asarray(out.relation_counts).reshape(-1, len(names)).sum(axis=0)
        self.newly += int(sum(n for name, n in zip(names, counts) if name.endswith(NEWLY)))
        return out


def states64(states):
    """State rows as uint64 [N, row words]."""
    a = on_host(states)
    return np.ascontiguousarray(a).view(np.uint64).copy()


def same(got, want, where):
    (assert_exact if want.sizes is None or got.sizes == want.sizes else assert_padded)(got, want, where)


def check_inputs(inputs, previous, loop, where):
    np.testing.assert_array_equal(states64(inputs["previous"]), previous, err_msg=str(where))
    if "earlier" in inputs:
        np.testing.assert_array_equal(states64(inputs["earlier"]), previous[:, : loop.words], err_msg=str(where))


# ------------------------------------------------------------------------------------------------ the host


@pytest.mark.parametrize("form", ["preset", "extension"])
def test_a_pool_with_host_inputs(source, form):
    n = 7
    encoder, given = encoder_of(form, source)
    pool = rl.CpuEnvPool(source, n, seed=3, max_steps=9, sampler=None)
    inputs = rl.HostInputs(given or None, encoders=[encoder], num_envs=n, words=source.words,
                           numeric_words=source.numeric_words, label_width=pool.label_width, autoreset=True)
    attached = {a.name: a for a in inputs.attachments}
    assert attached["previous"].kind == "state_rows" and isinstance(attached["previous"].provider,
                                                                    rl.PreviousObservation)
    loop, rng = Loop(encoder, source.words), np.random.default_rng(3)
    rows = lambda batch: np.asarray(batch.states).copy()  # noqa: E731

    def observe(batch):
        arrays = inputs.arrays()
        check_inputs(arrays, loop.previous, loop, "obs")
        got = encoder.encode(rows(batch), np.asarray(batch.task_ids), **rl.encode_inputs(encoder, arrays))
        assert_exact(got, loop.batch(rows(batch), batch.task_ids, loop.previous), "obs")

    batch = pool.reset(task_ids=np.arange(n, dtype=np.int32) % len(source))
    inputs.reset(batch)
    loop.reset(rows(batch))
    observe(batch)
    assert loop.newly == 0
    saved = None
    for t in range(40):
        if t == 20:
            saved = pool.snapshot(), inputs.snapshot(), loop.previous.copy()
        if t and t % 7 == 0:
            some = np.flatnonzero(rng.random(n) < 0.5)
            part = pool.reset(some, task_ids=rng.integers(0, len(source), len(some)).astype(np.int32))
            inputs.reset(part)
            loop.previous[some] = rows(part)
            before = np.asarray(before)
            before[some] = rows(part)
        elif t == 0:
            before = rows(batch)
        batch = pool.step(actions=rng.integers(-1, 5, n))
        final = inputs.step(batch)
        done = np.asarray(batch.terminated) | np.asarray(batch.truncated)
        np.testing.assert_array_equal(states64(final["previous"]), loop.step(before, rows(batch), done))
        before = rows(batch)
        observe(batch)
    assert loop.newly
    batch = pool.restore(saved[0])
    inputs.restore(saved[1])
    loop.previous = saved[2]
    observe(batch)


def test_what_the_providers_report(parts):
    encoder = preset(parts)
    (a,) = attached = attach(None, [encoder])
    assert (a.name, a.kind, a.rows, a.task, a.time) == ("previous", "state_rows", "env", "row", "previous observation")
    assert a.dtypes == (("previous", "uint64"),)
    row = 8 * (parts.words + parts.numeric_words)
    assert rl.bytes_per_env(attached, parts.words, 2, parts.words + parts.numeric_words) == 4 + row
    assert attach(None, [encoding.FlatRelationEncoder(parts)]) == ()
    # no keywords without arrays, and the names of a definition's inputs as they are
    assert rl.encode_inputs(encoder, None) == rl.encode_inputs(encoder, {}) == {}
    words = np.zeros((1, 1), np.uint64)
    assert rl.encode_inputs(encoder, {"previous": words}) == {"previous": words}
    extended, _ = extension(parts)
    assert rl.encode_inputs(extended, {"previous": words, "earlier": words}) == {"previous": words,
                                                                                 "inputs": {"earlier": words}}
    free = encoding.EncodingSpec()
    handle = free.input.state_words("previous")
    facts = handle.facts("on", arity=1)
    free.relation("was_on", each=facts, slots=facts.objects)
    own = encoding.FlatRelationEncoder(parts, spec=free)
    assert rl.encode_inputs(own, {"previous": words}) == {"inputs": {"previous": words}}


def test_an_input_of_the_same_name_in_another_domain_is_refused(suite):
    spec = encoding.EncodingSpec()
    previous = spec.input.state_words("previous")
    at = previous.facts("at", arity=1)
    spec.relation("was_at", each=at, slots=at.objects)
    encoders = [encoding.FlatRelationEncoder(suite.tables[0], spec=spec), preset(suite.tables[1])]
    with pytest.raises(ValueError, match="the input 'previous' of one domain's definition has the name of the"):
        attach({previous: rl.PreviousObservation()}, encoders)


def test_replayed_transitions_and_relabelled_goals_keep_the_previous_states(table):
    """A buffer of rows with their previous states encodes to the observations; under a relabelled goal a literal is
    newly satisfied where it holds in the row and not in its previous state."""
    n, steps = 5, 12
    encoder = encoding.FlatRelationEncoder(table, goal_derivations=FOUR, include_actions=False)
    pool = rl.CpuEnvPool(table, n, seed=1, max_steps=5, sampler=None)
    inputs = rl.HostInputs(None, encoders=[encoder], num_envs=n, words=table.words, label_width=pool.label_width,
                           autoreset=True)
    batch = pool.reset(task_ids=np.arange(n, dtype=np.int32) % 2)
    inputs.reset(batch)
    stored = []
    for _ in range(steps):
        state, ids, previous = (np.array(batch.states), np.array(batch.task_ids), inputs.arrays()["previous"])
        batch = pool.step()
        final = inputs.step(batch)
        done = np.asarray(batch.terminated) | np.asarray(batch.truncated)
        reached = np.array(batch.final_states)
        np.testing.assert_array_equal(final["previous"], state)  # the state before the reached one is the source
        stored.append((state, ids, previous, reached, done))
    state, ids, previous, reached, done = (np.stack(column) for column in zip(*stored))
    relabelled = rl.her_relabel(reached, done, strategy="final", k=1)
    goal_pos = np.asarray(relabelled.goal).reshape(steps * n, -1)
    goal_neg = np.zeros_like(goal_pos)
    flat = lambda x: x.reshape(steps * n, *x.shape[2:])  # noqa: E731
    newly = 0
    for rows, before in ((state, previous), (reached, state)):
        out = encoder.encode(flat(rows), flat(ids), goals=(goal_pos, goal_neg), previous=flat(before))
        names, counts = encoder.relation_names, np.asarray(out.relation_counts)
        for part, (now, then) in {"[sat+]": (True, False), "[sat-]": (False, True), "[sat=]": (True, True),
                                  "[unsat=]": (False, False)}.items():
            holds = flat(rows) if now else ~flat(rows)
            held = flat(before) if then else ~flat(before)
            want = np.bitwise_count(goal_pos & holds & held).sum(axis=1)
            got = counts[:, [name.startswith("[+]") and name.endswith(part) for name in names]].sum(axis=1)
            np.testing.assert_array_equal(got, want, err_msg=part)
            newly += int(want.sum()) if now != then else 0
    assert newly


# ------------------------------------------------------------------------------------------------ Gymnasium


def assert_graph(obs, batch):
    for key, value in batch.as_dict().items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(obs[key], value, err_msg=key)


def test_a_gymnasium_environment(table):
    pytest.importorskip("gymnasium")
    from mymyr.rl import gym as mg

    env = mg.Env(table, observation="graph", graph_options=PARTS, max_steps=8)
    encoder = preset(table, emit_counts=False, entity_arrays="auto")
    rng, newly = np.random.default_rng(2), 0

    def words():
        out = np.zeros((1, table.words), np.uint64)
        own = np.asarray(table.tasks[env.task_id].encode([env.state]))
        out[0, : own.shape[1]] = own[0]
        return out

    obs, info = env.reset(seed=2)
    previous = words()
    for t in range(60):
        assert env.observation_space.contains(obs)
        want = encoder.encode(words(), [env.task_id], previous=previous)
        assert_graph(obs, want)
        newly += int((np.asarray(want.target_group) == encoder.schema.target_group_names.index(
            "goal_added_satisfied")).sum())
        if t == 30:
            saved, again, earlier = env.state_dict(), words(), previous
        if t == 45:
            obs, info = env.load_state_dict(saved)
            np.testing.assert_array_equal(words(), again)
            previous = earlier
            continue
        previous = words()
        obs, _, terminated, truncated, info = env.step(int(rng.integers(0, info["num_actions"] + 1)))
        if terminated or truncated:
            obs, info = env.reset()
            previous = words()
    assert newly


@pytest.mark.parametrize("mode", ["next_step", "same_step"])
def test_gymnasium_vector_environments(table, mode):
    pytest.importorskip("gymnasium")
    from mymyr.rl import gym as mg

    n = 6
    env = mg.VectorEnv(table, n, observation="graph", graph_options=PARTS, max_steps=6, autoreset_mode=mode)
    encoder = preset(table, emit_counts=False, entity_arrays="auto")
    loop, rng, finals = Loop(encoder, table.words, autoreset=mode == "same_step"), np.random.default_rng(4), 0

    def words(states=None, ids=None):
        states, ids = env.states() if states is None else states, env.task_ids if ids is None else ids
        out = np.zeros((len(states), table.words), np.uint64)
        for row, state, i in zip(out, states, ids, strict=True):
            own = np.asarray(table.tasks[i].encode([state]))[0]
            row[: len(own)] = own
        return out

    obs, info = env.reset(seed=4)
    loop.reset(words())
    over = np.zeros(n, np.bool_)
    for _ in range(40):
        assert env.observation_space.contains(obs)
        assert_graph(obs, encoder.encode(words(), env.task_ids, previous=loop.previous))
        before = words()
        obs, _, terminated, truncated, info = env.step(rng.integers(0, info["num_actions"] + 1))
        loop.step(before, words(), terminated | truncated)
        if mode == "next_step":  # a finished environment starts its next episode with the step after the last one
            loop.previous[over] = words()[over]
            over = terminated | truncated
        else:
            finals += int((terminated | truncated).sum())
    assert mode == "next_step" or finals


# ------------------------------------------------------------------------------------------------ torch


def torch_rollout(torch, rt, env, loop, step, steps, seed, caps):
    """Steps with random actions, partial resets and rows written with another instance; every observation is the
    host's."""
    n, rng, initial = env.num_envs, np.random.default_rng(seed), None
    graphs = None if caps is None else n
    first = env.observation(copy=True)
    loop.reset(first.states)
    same(first.encoding, loop.batch(first.states, first.task_ids, loop.previous, graphs=graphs), "first")
    for t in range(steps):
        if t and t % 5 == 0:
            before, ids = env.states.clone(), env.task_ids.clone()
            env.reset(torch.as_tensor(rng.random(n) < 0.3, device=env.device))
            fresh = on_host((env.states != before).any(1) | (env.steps == 0)) if n else np.zeros(0, np.bool_)
            loop.reset(env.states, fresh)
            ids = env.task_ids.clone()
            row, other = int(rng.integers(0, n)), int(rng.integers(0, env.num_instances))
            if initial is None:
                probe = rt.BatchedEnv(env.table, env.num_instances, device=env.device, sampler=None,
                                      task_ids=np.arange(env.num_instances, dtype=np.int32))
                initial = probe.states.clone()
            env.states[row] = initial[other]
            env.task_ids[row] = other
            env.refresh()
            if int(ids[row]) != other:
                loop.reset(env.states, [row])
            seen = env.observation()
            same(seen.encoding, loop.batch(seen.states, seen.task_ids, loop.previous, graphs=graphs), ("written", t))
        before, ids = env.states.clone(), env.task_ids.clone()
        r = step(torch.as_tensor(rng.integers(-1, 5, n), device=env.device))
        final = loop.step(before, r.states, r.terminated | r.truncated)
        check_inputs(r.inputs, loop.previous, loop, ("obs", t))
        check_inputs(r.final_inputs, final, loop, ("final", t))
        same(r.obs, loop.batch(r.states, r.task_ids, loop.previous, graphs=graphs), ("obs", t))
        same(r.final_obs, loop.batch(r.final_states, ids, final, graphs=graphs), ("final", t))


@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("form", ["preset", "extension"])
@pytest.mark.parametrize("dev", DEVICES)
def test_torch_observations(source, dev, form, capacities):
    torch, rt = torch_or_skip(dev)
    n = 9
    encoder, given = encoder_of(form, source)
    env = rt.BatchedEnv(source, n, device=torch_device(torch, dev), seed=3, sampler=None, max_steps=9,
                        observation=encoder, obs_inputs=given, obs_capacities=CAPS if capacities else None,
                        task_ids=np.arange(n, dtype=np.int32) % len(source))
    assert [(a.name, a.kind) for a in env.input_attachments][-1] == ("previous", "state_rows")
    assert env.observation().inputs["previous"].shape == (n, env.row_words)
    loop = Loop(encoder, env.words)
    torch_rollout(torch, rt, env, loop, lambda a: env.step(a, final=True), 26, 3, CAPS if capacities else None)
    assert loop.newly


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("dev, form", [("cpu", "extension"), ("cuda", "preset"), ("cuda", "extension")])
def test_compiled_torch_steps(source, dev, form):
    torch, rt = torch_or_skip(dev)
    n = 6
    encoder, given = encoder_of(form, source)
    env = rt.BatchedEnv(source, n, device=torch_device(torch, dev), seed=5, sampler=None, max_steps=7,
                        observation=encoder, obs_inputs=given, obs_capacities=CAPS,
                        task_ids=np.arange(n, dtype=np.int32) % len(source))
    torch._dynamo.reset()
    try:
        step = torch.compile(lambda a: env.step(a, final=True), fullgraph=True, backend="aot_eager")
        loop = Loop(encoder, env.words)
        torch_rollout(torch, rt, env, loop, step, 12, 5, CAPS)
        assert loop.newly
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("autoreset", [True, False])
@pytest.mark.parametrize("dev", DEVICES)
def test_torch_goals_of_the_environments(table, dev, autoreset):
    """With ``goals=True`` the literals of each environment's own goal are compared, and a goal given at a partial
    reset is compared from the state the environment starts from."""
    torch, rt = torch_or_skip(dev)
    n = 8
    encoder = preset(table)
    env = rt.BatchedEnv(table, n, device=torch_device(torch, dev), seed=6, sampler=None, max_steps=6, goals=True,
                        autoreset=autoreset, observation=encoder, obs_capacities=CAPS,
                        task_ids=np.arange(n, dtype=np.int32) % 2)
    loop, rng = Loop(encoder, env.words, autoreset=autoreset), np.random.default_rng(6)
    loop.reset(env.states)
    for t in range(24):
        if t % 6 == 3:  # the goals become states that other environments are in
            mask = rng.random(n) < 0.5
            wanted = env.states.roll(2 * int(rng.integers(0, n // 2)), 0).clone()  # of the same instance
            env.reset(torch.as_tensor(mask, device=env.device), goal_pos=wanted, goal_neg=torch.zeros_like(wanted))
            loop.reset(env.states, mask)
        before, ids, goals = env.states.clone(), env.task_ids.clone(), (env.goal_pos.clone(), env.goal_neg.clone())
        r = env.step(torch.as_tensor(rng.integers(-1, 5, n), device=env.device), final=True)
        final = loop.step(before, r.states, r.terminated | r.truncated)
        assert_padded(r.obs, loop.batch(r.states, r.task_ids, loop.previous, (env.goal_pos, env.goal_neg), n), t)
        assert_padded(r.final_obs, loop.batch(r.final_states, ids, final, goals, n), ("final", t))
    assert loop.newly


def suite_presets(suite, form):
    """An encoder per domain, the first of ``form``; the second one is a preset, or compares nothing."""
    first, given = encoder_of("preset" if form == "one domain" else form, suite.tables[0])
    options = {} if form == "one domain" else PARTS
    return [first, encoding.FlatRelationEncoder(suite.tables[1], **options)], given


def check_suite(suite, encoders, obs, states, ids, previous, where):
    """Every domain's batch is the host's of its rows with their previous states; returns the tuples of the added
    relations."""
    states, ids = states64(states), np.asarray(on_host(ids)).astype(np.int64)
    domain, local, newly = np.asarray(suite.domain_of)[ids], np.asarray(suite.local_ids, np.int32)[ids], 0
    for d, encoder in enumerate(encoders):
        rows, loop = np.flatnonzero(domain == d), Loop(encoder, suite.tables[d].words)
        own = states[rows, : loop.words]
        if encoder.reads_previous:
            want = loop.batch(own, local[rows], previous[rows, : loop.words])
        else:
            want = encoder.encode(own, local[rows])
        assert_exact(obs.batches[d], want, (where, d))
        newly += loop.newly
    return newly


@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("form", ["preset", "extension", "one domain"])
@pytest.mark.parametrize("dev", DEVICES)
def test_torch_suites(suite, dev, form, capacities):
    torch, rt = torch_or_skip(dev)
    n = 10
    encoders, given = suite_presets(suite, form)
    ids = np.random.default_rng(7).integers(0, len(suite), n).astype(np.int32)
    env = rt.BatchedEnv(suite, n, device=torch_device(torch, dev), seed=7, max_steps=5, observation=encoders,
                        obs_inputs=given, obs_capacities=[CAPS, CAPS] if capacities else None, task_ids=ids)
    loop, newly = Loop(encoders[0], env.words), 0
    loop.reset(env.states)
    encoder = None if form == "extension" else encoding.SuiteEncoder(suite, **PARTS)
    for t in range(16):
        next_ids = np.random.default_rng(t).integers(0, len(suite), n).astype(np.int32)
        before = env.states.clone()
        r = env.step(next_task_ids=torch.as_tensor(next_ids, device=env.device))
        loop.step(before, r.states, r.terminated | r.truncated)
        newly += check_suite(suite, encoders, r.obs, r.states, r.task_ids, loop.previous, t)
        if form == "preset":  # the rows of a call over all domains, with the inputs as the step gives them
            assert encoder.reads_previous
            batch = encoder.encode(r.states, r.task_ids, **rl.encode_inputs(encoder, r.inputs))
            rows = {d: on_host(x) for d, x in batch.rows.items()}
            for d, part in batch.batches.items():
                assert_exact(part, encoders[d].encode(
                    states64(r.states)[rows[d], : suite.tables[d].words],
                    np.asarray(suite.local_ids, np.int32)[on_host(r.task_ids)[rows[d]]],
                    previous=loop.previous[rows[d], : suite.tables[d].words]), (t, d))
    assert newly


@pytest.mark.parametrize("dev", DEVICES)
def test_torch_observations_with_the_actions_of_the_rows(plain, dev):
    """The expansion of an observation (``obs_actions``) is encoded beside the previous states."""
    torch, rt = torch_or_skip(dev)
    n = 6
    encoder = preset(plain, include_actions=True, targets=("goal_added_satisfied", "action"))
    env = rt.BatchedEnv(plain, n, device=torch_device(torch, dev), seed=8, max_steps=7, observation=encoder,
                        obs_actions=True, obs_capacities={**CAPS, "successors": 512})
    loop = Loop(encoder, env.words)
    loop.reset(env.states)
    for t in range(8):
        before = env.states.clone()
        r = env.step()
        loop.step(before, r.states, r.terminated | r.truncated)
        states, ids = states64(r.states), on_host(r.task_ids)
        want = encoder.encode(states, ids, previous=loop.previous, actions=rl.expand(plain, states, ids),
                              capacities={"graphs": n, **CAPS})
        assert_padded(r.obs, want, t)


@pytest.mark.parametrize("form", ["preset", "extension", "suite"])
def test_captured_torch_rollouts(plain, suite, form):
    """Replays give the observations of eager steps from the same state, which are the host's, without a wait."""
    torch, rt = torch_or_skip("cuda")
    n, K = 10, 4
    if form == "suite":
        if plain.derived_words:
            pytest.skip("the suite has a table of its own")
        encoders, given = suite_presets(suite, "extension")
        over, options = suite, dict(observation=encoders, obs_capacities=[CAPS, CAPS])
    else:
        encoder, given = encoder_of(form, plain)
        over, options = plain, dict(observation=encoder, obs_capacities=CAPS)
    ids = np.random.default_rng(9).integers(0, len(over), n).astype(np.int32)
    eager, captured = (rt.BatchedEnv(over, n, device=torch.device("cuda", 0), seed=9, sampler=None, max_steps=6,
                                     obs_inputs=given, task_ids=ids, **options) for _ in range(2))
    policy = lambda env, obs: torch.remainder(env.draws, 5) - 1  # noqa: E731 (invalid -1 included)
    rollout = captured.capture(K, policy, final=True)
    rngs, initial = [np.random.default_rng(6), np.random.default_rng(6)], [None, None]
    parts = lambda batch: batch.batches if form == "suite" else (batch,)  # noqa: E731
    newly = 0
    for replay in range(3):
        if replay:
            for k, env in enumerate((eager, captured)):
                initial[k] = reassign(torch, rt, env, rngs[k], initial[k])
        wanted = []
        for k in range(K):
            r = eager.step(policy(eager, None), final=True)
            if form == "suite":
                newly += check_suite(suite, encoders, r.obs, r.states, r.task_ids, states64(r.inputs["previous"]), k)
            else:
                loop = Loop(encoder, over.words)
                assert_padded(r.obs, loop.batch(r.states, r.task_ids, states64(r.inputs["previous"]), graphs=n), k)
                newly += loop.newly
            wanted.append(r)
        with no_host_waits():
            out = rollout.replay()
        torch.cuda.synchronize()
        for k, r in enumerate(wanted):
            for got, want in ((out.obs[k], r.obs), (out.final_obs[k], r.final_obs)):
                for a, b in zip(parts(got), parts(want), strict=True):
                    a, b = exact(a), exact(b)
                    assert all(a[key].tobytes() == b[key].tobytes() for key in b), (replay, k)
            assert torch.equal(out.inputs["previous"][k], r.inputs["previous"])
            assert torch.equal(out.final_inputs["previous"][k], r.final_inputs["previous"])
    assert newly


@pytest.mark.parametrize("dev", DEVICES)
def test_the_rows_of_a_torch_rollout_encode_again(source, dev):
    torch, rt = torch_or_skip(dev)
    n, steps = 5, 7
    encoder, given = extension(source)
    env = rt.BatchedEnv(source, n, device=torch_device(torch, dev), seed=2, max_steps=5, observation=encoder,
                        obs_inputs=given, obs_capacities=CAPS)
    out = env.rollout(steps, final=True)
    seen = out.observed()
    again = encoder.encode(seen.states, seen.task_ids, **rl.encode_inputs(encoder, seen.inputs))
    recorded = encoding.collate([out.initial.encoding, *out.obs[:-1]])
    assert_exact(again, encoder.encode(states64(seen.states), on_host(seen.task_ids),
                                       **rl.encode_inputs(encoder, {k: states64(v) for k, v in seen.inputs.items()})),
                 "observed")
    a, b = exact(again), exact(recorded)
    assert all(a[key].tobytes() == b[key].tobytes() for key in ("entity_role", "entity_ref", "relation_args"))
    assert torch.equal(out.final_inputs["previous"].flatten(0, 1), seen.states)  # before each reached state


# ------------------------------------------------------------------------------------------------ JAX


@pytest.mark.parametrize("form", ["preset", "extension"])
@pytest.mark.parametrize("dev", jax_devices())
def test_jax_observations(plain, dev, form):
    """Jitted steps, partial resets, rows of another instance, a restored state and a scan."""
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n = 6
    encoder, given = encoder_of(form, plain)
    env = rj.Env(plain, device=dev, sampler=None, max_steps=7, observation=encoder, obs_inputs=given,
                 obs_capacities=CAPS)
    state, obs = env.reset(jax.random.key(1), jnp.arange(n, dtype=jnp.int32) % len(plain))
    loop, rng = Loop(encoder, env.words), np.random.default_rng(1)
    loop.reset(obs.states)
    observe = lambda o, where: (check_inputs(o.inputs, loop.previous, loop, where), assert_padded(  # noqa: E731
        o.encoding, loop.batch(o.states, o.task_ids, loop.previous, graphs=n), where))
    observe(obs, "reset")
    assert loop.newly == 0
    step, reset, initial = jax.jit(env.step), jax.jit(env.reset_where), env.initial_states
    for t in range(14):
        if t and t % 5 == 0:
            mask, ids = rng.random(n) < 0.4, rng.integers(0, len(plain), n).astype(np.int32)
            state, obs = reset(state, jnp.asarray(mask), jnp.asarray(ids))
            loop.reset(obs.states, mask)
            observe(obs, ("reset", t))
            row, other = int(rng.integers(0, n)), int(rng.integers(0, len(plain)))
            moved = int(state.task_ids[row]) != other
            state = env.refresh(state._replace(states=state.states.at[row].set(jnp.asarray(initial[other])),
                                               task_ids=state.task_ids.at[row].set(other)))
            if moved:
                loop.reset(state.states, [row])
        before = state
        state, obs, _, terminated, truncated, info = step(jax.random.key(t), state,
                                                          jnp.asarray(rng.integers(-1, 5, n), jnp.int32))
        final = loop.step(before.states, obs.states, np.asarray(terminated | truncated))
        observe(obs, ("obs", t))
        check_inputs(info["final_inputs"], final, loop, ("final", t))
        assert_padded(info["final_obs"], loop.batch(info["final_states"], before.task_ids, final, graphs=n), t)
    assert loop.newly

    # the state is a tree of arrays: a scan carries it, and an old one continues
    def body(s, key):
        s2, o, *_ = env.step(key, s)
        return s2, (s.states, o)

    last, (sources, seen) = jax.jit(lambda s: jax.lax.scan(body, s, jax.random.split(jax.random.key(3), 4)))(state)
    for k in range(4):
        o = step_at(seen, k)
        assert_padded(o.encoding, loop.batch(o.states, o.task_ids, states64(o.inputs["previous"]), graphs=n), k)
    back = env.restore(last, state)
    np.testing.assert_array_equal(env.observation(back).inputs["previous"], obs.inputs["previous"])
    np.testing.assert_array_equal(np.asarray(step(jax.random.split(jax.random.key(3), 4)[0], back)[1].states),
                                  np.asarray(seen.states[0]))


@pytest.mark.parametrize("capacities", [False, True], ids=["exact", "capacities"])
@pytest.mark.parametrize("form", ["preset", "extension", "one domain"])
@pytest.mark.parametrize("dev", jax_devices())
def test_jax_suites(suite, dev, form, capacities):
    jax, rj = jax_or_skip(dev)
    n = 9
    encoders, given = suite_presets(suite, form)
    ids = np.random.default_rng(9).integers(0, len(suite), n).astype(np.int32)
    env = rj.Env(suite, device=dev, max_steps=5, observation=encoders, obs_inputs=given,
                 obs_capacities=[CAPS, CAPS] if capacities else None)
    state, obs = env.reset(jax.random.key(5), ids)
    loop, newly = Loop(encoders[0], env.words), 0
    loop.reset(obs.states)
    step = jax.jit(env.step) if capacities else env.step
    for t in range(10):
        before = state.states
        state, obs, _, terminated, truncated, _ = step(jax.random.key(t), state)
        loop.step(before, obs.states, np.asarray(terminated | truncated))
        newly += check_suite(suite, encoders, obs.encoding, obs.states, obs.task_ids, loop.previous, t)
    assert newly


@pytest.mark.parametrize("dev", jax_devices())
def test_jax_environments_under_vmap(beacons, dev):
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n, B = 5, 2
    encoder = preset(beacons)
    env = rj.Env(beacons, device=dev, sampler=None, max_steps=6, observation=encoder, obs_capacities=CAPS)
    starts = [env.reset(jax.random.key(b), jnp.asarray((np.arange(n) + b) % len(beacons), jnp.int32))[0]
              for b in range(B)]
    state = jax.tree.map(lambda *xs: jnp.stack(xs), *starts)
    step = jax.jit(jax.vmap(lambda s: env.step(jax.random.key(4), s)[:5]))
    for k in range(3):
        before = state.states
        state, obs, _, terminated, truncated = step(state)
        for b in range(B):
            o, loop = step_at(obs, b), Loop(encoder, env.words)
            loop.step(before[b], o.states, np.asarray(terminated[b] | truncated[b]))
            check_inputs(o.inputs, loop.previous, loop, (k, b))
            assert_padded(o.encoding, loop.batch(o.states, o.task_ids, loop.previous, graphs=n), (k, b))


@pytest.mark.parametrize("dev", jax_devices())
def test_jax_replay_transitions_hold_the_previous_states(plain, dev):
    """A transition's ``previous`` is the state before its ``state``; before its ``next_state`` is ``state``."""
    jax, rj = jax_or_skip(dev)
    import jax.numpy as jnp

    n = 5
    encoder = preset(plain)
    env = rj.Env(plain, device=dev, sampler=None, max_steps=6, observation=encoder, obs_capacities=CAPS)
    state, obs = env.reset(jax.random.key(1), jnp.arange(n, dtype=jnp.int32) % len(plain))
    spec = rj.transition_spec(env)
    assert spec["previous"].shape == (2 * env.row_words,)
    assert "previous" not in rj.transition_spec(rj.Env(plain, device=dev))
    loop, rng = Loop(encoder, env.words), np.random.default_rng(1)
    for t in range(6):
        action = jnp.asarray(rng.integers(0, 4, n), jnp.int32)
        out = env.step(jax.random.key(t), state, action)
        item = rj.transition_item(obs, action, out)
        assert {k: (v.shape[1:], v.dtype) for k, v in item.items()} == {k: (v.shape, v.dtype) for k, v in spec.items()}
        np.testing.assert_array_equal(np.asarray(item["previous"]), np.asarray(obs.inputs["previous"]))
        ids = item["task_id"]
        for rows, before, want in ((item["state"], item["previous"], obs.encoding),
                                   (item["next_state"], item["state"], out[5]["final_obs"])):
            assert_padded(want, loop.batch(rows, ids, states64(before), graphs=n), t)
        state, obs = out[0], out[1]
    assert loop.newly
