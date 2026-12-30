"""A bank of starts (``starts=``) in the environments of NumPy and torch, on the CPU and, with a visible GPU, on CUDA.

The reference of the NumPy pool is not an environment: the bank is kept by the test, every row that a reset starts is
decoded and compared with its entry, its successors are counted by ``Task.applicable_actions``, its goal is read as two
sets of atoms, and the entry is the draw of ``InstanceSampler``. The torch environments on the CPU are compared with the
pool, and the device paths with the CPU, byte for byte.

    env CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python -m pytest tests/python/test_rl_starts.py
"""

from typing import NamedTuple

import numpy as np
import pytest

import mymyr
from mymyr import rl
from conftest import cuda_graph, no_host_waits, text_task, walk
from numeric_levels_task import table as numeric_table
from test_rl_costs import lakes
from test_rl_table import SETS, gpu_device, sets  # noqa: F401

SEED = 7
CASES = ["blocks", "logistics", "conditional", "numeric", "suite", "axioms", "openstacks"]


def reach_tasks():
    """Two instances of different sizes whose actions need a recursive derived predicate; the goals are fluent atoms."""
    domain = mymyr.Domain.from_string("""(define (domain reach)
      (:requirements :strips :negative-preconditions :derived-predicates :existential-preconditions)
      (:predicates (on ?x ?y) (stackable ?x ?y) (clear ?x) (marked ?x) (above ?x ?y))
      (:derived (above ?x ?y) (on ?x ?y))
      (:derived (above ?x ?y) (exists (?z) (and (on ?x ?z) (above ?z ?y))))
      (:action stack :parameters (?x ?y) :precondition (and (stackable ?x ?y) (clear ?y))
        :effect (and (on ?x ?y) (not (clear ?y))))
      (:action unstack :parameters (?x ?y) :precondition (on ?x ?y) :effect (and (not (on ?x ?y)) (clear ?y)))
      (:action mark :parameters (?x ?y) :precondition (and (above ?x ?y) (not (marked ?x))) :effect (marked ?x)))""")

    def task(n):
        init = [f"(clear b{i})" for i in range(n)]
        init += [f"(stackable b{i} b{j})" for i in range(n) for j in range(i + 1, n)]
        return mymyr.Task(domain.instantiate_string(
            f"(define (problem p{n}) (:domain reach) (:objects {' '.join(f'b{i}' for i in range(n))})"
            f" (:init {' '.join(init)}) (:goal (and (marked b0) (marked b1))))"), atoms="dense")

    return [task(3), task(9)]


def conditional_tasks():
    """Two instances of miconic with conditional effects; their goals are conjunctions of atoms."""
    domain, problems = SETS["miconic-simpleadl"]
    domain = mymyr.Domain.from_file(domain)
    small, large = problems[0].read_text(), problems[1].read_text()
    goal = large[large.index("(:goal") :]
    large = large.replace(goal, "(:goal (and (served p0) (served p1))))")
    return [mymyr.Task(domain.instantiate_string(text), atoms="dense") for text in (small, large)]


class Case(NamedTuple):
    table: object  # a TaskTable or a TaskSuite
    tasks: list  # the task of each instance, in the order of the table's task ids


@pytest.fixture(scope="module")
def cases(sets):  # noqa: F811
    made = {}

    def case(name):
        if name in made:
            return made[name]
        if name == "numeric":
            t = numeric_table()
            made[name] = Case(t, [t.tasks[k] for k in range(len(t))])
        elif name == "suite":
            parts = [sets["blocks"][:2], sets["logistics"][:3]]
            made[name] = Case(rl.TaskSuite([rl.TaskTable(p) for p in parts]), [t for p in parts for t in p])
        elif name == "axioms":
            tasks = reach_tasks()
            made[name] = Case(rl.TaskTable(tasks), tasks)
        elif name == "openstacks":  # derived preconditions and conditional effects, a goal over fluent atoms
            tasks = [text_task("openstacks-opt08-adl__p03")]
            made[name] = Case(rl.TaskTable(tasks), tasks)
        elif name == "conditional":
            tasks = conditional_tasks()
            made[name] = Case(rl.TaskTable(tasks), tasks)
        else:
            tasks = sets[name][:4]
            made[name] = Case(rl.TaskTable(tasks), tasks)
        return made[name]

    return case


def row_of(case, task, state):
    """``state`` of instance ``task`` as a row of the table's width."""
    t = case.tasks[task]
    words = np.asarray(t.encode([state]))[0]
    row = np.zeros(case.table.row_words, np.uint64)
    row[: t.words] = words[: t.words]
    row[case.table.words : case.table.words + words.size - t.words] = words[t.words :]
    return row


def atoms_of(case, task, words):
    """The atoms of the set bits of ``words`` (the atom words of a row or a goal mask of the table's width)."""
    t = case.tasks[task]
    row = np.zeros(t.words + t.numeric_words, np.uint64)
    row[: t.words] = words[: t.words]
    return {str(a) for a in t.decode(row[None, :])[0].atoms()}


def state_of(case, task, row):
    t = case.tasks[task]
    own = np.concatenate([row[: t.words], row[case.table.words : case.table.words + t.numeric_words]])
    return t.decode(own[None, :])[0]


class Entry(NamedTuple):
    state: np.ndarray
    task: int
    goal_pos: np.ndarray
    goal_neg: np.ndarray
    length: int


class Bank:
    """What the bank of an environment should hold, kept by the test. It begins as the instances' own problems."""

    def __init__(self, case, B):
        self.case, self.B = case, B
        table = case.table
        initial = []
        for k, task in enumerate(case.tasks):
            pos, neg = np.zeros(table.words, np.uint64), np.zeros(table.words, np.uint64)
            own_pos, own_neg = task.goal_masks()
            pos[: len(own_pos)], neg[: len(own_neg)] = own_pos, own_neg
            initial.append(Entry(row_of(case, k, task.initial_state), k, pos, neg, 0))
        self.entries = [initial[k % len(initial)] for k in range(B)]

    def set(self, starts, mask=None):
        for k in range(self.B):
            if (starts.valid is None or starts.valid[k]) and (mask is None or mask[k]):
                length = 0 if starts.length is None else int(starts.length[k])
                self.entries[k] = Entry(starts.states[k].copy(), int(starts.task_ids[k]), starts.goal_pos[k].copy(),
                                        starts.goal_neg[k].copy(), length)


def make_starts(case, B, seed, *, length=True, valid=True):
    """B problems from walks of the instances: entry k starts in a state of a walk, and its goal holds (in part) in a
    later one; some goals hold at the start."""
    rng = np.random.default_rng(seed)
    table = case.table
    walks = [walk(t, steps=8, seed=seed + k, walks=1) for k, t in enumerate(case.tasks)]
    states = np.zeros((B, table.row_words), np.uint64)
    task_ids = np.zeros(B, np.int32)
    goal_pos, goal_neg = np.zeros((B, table.words), np.uint64), np.zeros((B, table.words), np.uint64)
    lengths = np.zeros(B, np.int32)
    for k in range(B):
        t = int(rng.integers(len(case.tasks)))
        a, b = sorted(int(x) for x in rng.integers(len(walks[t]), size=2))
        states[k] = row_of(case, t, walks[t][a])
        end = row_of(case, t, walks[t][b])
        keep = rng.integers(0, 2**64, table.words, dtype=np.uint64) | rng.integers(0, 2**64, table.words,
                                                                                    dtype=np.uint64)
        task_ids[k] = t
        goal_pos[k] = end[: table.words] & keep
        goal_neg[k] = states[k, : table.words] & ~end[: table.words] & keep
        lengths[k] = b - a
    return rl.Starts(states, task_ids, goal_pos, goal_neg, lengths if length else None,
                     rng.random(B) < 0.75 if valid else None)


def check_row(case, entry, states, task_ids, goal_pos, goal_neg, count, at_goal, length, i):
    """Row i of an environment that has just been reset into ``entry``."""
    np.testing.assert_array_equal(states[i], entry.state)
    assert task_ids[i] == entry.task
    np.testing.assert_array_equal(goal_pos[i], entry.goal_pos)
    np.testing.assert_array_equal(goal_neg[i], entry.goal_neg)
    assert length[i] == entry.length
    state = state_of(case, entry.task, entry.state)
    assert count[i] == len(case.tasks[entry.task].applicable_actions(state))
    atoms = {str(a) for a in state.atoms()}
    want = atoms_of(case, entry.task, entry.goal_pos) <= atoms
    assert bool(at_goal[i]) == (want and not atoms_of(case, entry.task, entry.goal_neg) & atoms)


def check_batch(case, bank, batch, starts_of_rows, rows):
    for i in rows:
        check_row(case, bank.entries[starts_of_rows[i]], batch.states, batch.task_ids, batch.goal_pos, batch.goal_neg,
                  batch.count, batch.at_goal, batch.start_length, i)


def uniform_or(weights, B):
    return rl.InstanceSampler(B) if weights is None else rl.InstanceSampler(B, weights)


def pool_weights(B):
    w = np.arange(B, dtype=np.float64)  # entry 0 is never drawn
    w[B // 2] = 0.0
    return w


# ------------------------------------------------------------------------------------------------ the NumPy pool


@pytest.mark.parametrize("name", CASES)
def test_a_pool_begins_its_episodes_from_the_entries(cases, name):
    case = cases(name)
    N, B = 24, 3 * len(case.tasks) + 2
    pool = rl.CpuEnvPool(case.table, N, goals=True, starts=B, seed=SEED, max_steps=3, threads=2)
    assert pool.num_starts == B
    bank, env_ids = Bank(case, B), np.arange(N)
    sampler, drawn_at_all = rl.InstanceSampler(B), set()

    counts = pool.state_dict()["reset_counts"]
    batch = pool.reset()
    np.testing.assert_array_equal(batch.start_ids, sampler.sample(SEED, env_ids, counts))
    check_batch(case, bank, batch, batch.start_ids, range(N))
    assert batch.final_start_ids is None or len(batch.final_start_ids) == 0

    ended = 0
    for step in range(14):
        if step in (1, 6):
            starts = make_starts(case, B, seed=step, length=step == 1)
            mask = None if step == 1 else np.arange(B) % 3 != 0
            running = pool.state_dict()
            wide = starts._replace(task_ids=starts.task_ids.astype(np.int64))  # ids and lengths of any integers
            pool.set_starts(wide if step == 6 else starts, mask)
            bank.set(starts, mask)
            for name_of_column, column in pool.state_dict().items():  # running episodes are untouched
                if not name_of_column.startswith("bank_") and name_of_column != "layout":
                    np.testing.assert_array_equal(column, running[name_of_column], err_msg=name_of_column)
        if step == 9:
            sampler = rl.InstanceSampler(B, pool_weights(B))
            pool.set_instance_weights(pool_weights(B))
        before = {k: np.array(getattr(batch, k)) for k in ("start_ids", "start_length", "goal_pos", "goal_neg",
                                                           "task_ids")}
        counts = pool.state_dict()["reset_counts"]
        batch = pool.step()
        np.testing.assert_array_equal(batch.final_start_ids, before["start_ids"])
        np.testing.assert_array_equal(batch.final_start_length, before["start_length"])
        np.testing.assert_array_equal(batch.final_task_ids, before["task_ids"])
        done = np.flatnonzero(batch.outcome)
        ended += len(done)
        drawn = sampler.sample(SEED, env_ids, counts)
        np.testing.assert_array_equal(batch.start_ids[done], drawn[done])
        check_batch(case, bank, batch, batch.start_ids, done)
        going = np.flatnonzero(batch.outcome == 0)
        for key, value in before.items():
            np.testing.assert_array_equal(getattr(batch, key)[going], value[going], err_msg=key)
        if step >= 9:
            assert not np.isin(batch.start_ids[done], [0, B // 2]).any()
        drawn_at_all.update(batch.start_ids[done].tolist())
    assert ended > N and len(drawn_at_all) > B // 2

    # named entries: at a reset, and for the autoresets of a step
    named = (env_ids * 5 + 1) % B
    batch = pool.reset(None, start_ids=named)
    np.testing.assert_array_equal(batch.start_ids, named)
    check_batch(case, bank, batch, named, range(N))
    for step in range(3):
        named = (env_ids + step) % B
        batch = pool.step(next_start_ids=named)
        done = np.flatnonzero(batch.outcome)
        np.testing.assert_array_equal(batch.start_ids[done], named[done])
        check_batch(case, bank, batch, named, done)


def test_a_pool_without_sampling_keeps_its_entries(cases):
    case = cases("blocks")
    B = 6
    pool = rl.CpuEnvPool(case.table, 4, goals=True, starts=B, sampler=None, max_steps=2)
    batch = pool.reset()
    np.testing.assert_array_equal(batch.start_ids, 0)
    pool.reset(None, start_ids=np.array([1, 2, 3, 4]))
    starts = make_starts(case, B, seed=3, valid=False)
    pool.set_starts(starts)
    pool.step()
    batch = pool.step()
    assert batch.truncated.all() or batch.terminated.any()
    bank = Bank(case, B)
    bank.set(starts)
    done = np.flatnonzero(batch.outcome)
    np.testing.assert_array_equal(batch.start_ids, [1, 2, 3, 4])
    check_batch(case, bank, batch, batch.start_ids, done)


def test_a_send_in_flight_keeps_its_bank(cases):
    case = cases("logistics")
    N, B = 64, 9
    pool = rl.CpuEnvPool(case.table, N, goals=True, starts=B, max_steps=1, threads=4, seed=SEED)
    bank = Bank(case, B)
    batch = pool.reset()
    for round_ in range(6):
        starts = make_starts(case, B, seed=round_, valid=False)
        pool.send()
        pool.set_starts(starts)  # no env has to be idle
        batch = pool.recv()
        check_batch(case, bank, batch, batch.start_ids, range(N))  # every env was reset: the bank of the send
        bank.set(starts)
    batch = pool.step()
    check_batch(case, bank, batch, batch.start_ids, range(N))


def test_a_pool_saves_and_loads_its_bank(cases):
    case = cases("conditional")
    N, B = 12, 7
    options = dict(goals=True, starts=B, max_steps=3)
    a = rl.CpuEnvPool(case.table, N, seed=SEED, **options)
    a.set_starts(make_starts(case, B, seed=1))
    a.set_instance_weights(pool_weights(B))
    for _ in range(4):
        a.step()
    state = a.state_dict()
    assert state["layout"]["starts"] == B
    b = rl.CpuEnvPool(case.table, N, seed=SEED + 1, **options)
    b.load_state_dict(state)
    for _ in range(6):
        x, y = a.step(), b.step()
        for field in ("states", "task_ids", "goal_pos", "goal_neg", "start_ids", "start_length", "outcome", "count"):
            np.testing.assert_array_equal(getattr(x, field), getattr(y, field), err_msg=field)

    # a snapshot holds the rows' entries, not the bank
    snapshot = a.snapshot()
    saved = a.state_dict()
    a.set_starts(make_starts(case, B, seed=2, valid=False))
    batch = a.restore(snapshot)
    np.testing.assert_array_equal(batch.start_ids, saved["start_ids"])
    np.testing.assert_array_equal(batch.start_length, saved["start_length"])
    np.testing.assert_array_equal(a.state_dict()["bank_states"], make_starts(case, B, seed=2, valid=False).states)

    # a state that is refused leaves the bank and the rows as they are
    before = b.state_dict()
    broken = dict(state, task_ids=np.full(N, len(case.tasks), np.int32))
    with pytest.raises(ValueError, match="mymyr: "):
        b.load_state_dict(broken)
    for name, column in b.state_dict().items():
        if name != "layout":
            np.testing.assert_array_equal(column, before[name], err_msg=name)
    with pytest.raises(ValueError, match="starts"):
        rl.CpuEnvPool(case.table, N, goals=True, max_steps=3).load_state_dict(state)


def test_a_pool_walks_paths_from_its_entries(cases):
    case = cases("blocks")
    N, B = 8, 5
    pool = rl.CpuEnvPool(case.table, N, goals=True, starts=B, seed=SEED, max_steps=2)
    bank = Bank(case, B)
    starts = make_starts(case, B, seed=4, valid=False)
    pool.set_starts(starts)
    bank.set(starts)
    batch = pool.reset()
    named = (np.arange(N) * 3) % B
    path = pool.step_path(None, None, np.zeros((N, 4), np.int64), np.full(N, 4, np.int32), next_start_ids=named,
                          final=True)
    np.testing.assert_array_equal(path.final_start_ids, batch.start_ids)
    np.testing.assert_array_equal(path.final_start_length, batch.start_length)
    observed = path.batch
    done = np.flatnonzero(path.terminated | path.truncated)
    assert len(done)
    np.testing.assert_array_equal(observed.start_ids[done], named[done])
    check_batch(case, bank, observed, named, done)


def test_a_bank_is_refused_where_it_does_not_fit(cases):
    case = cases("blocks")
    B = 4
    with pytest.raises(ValueError, match="mymyr: .*goals=True"):
        rl.CpuEnvPool(case.table, 4, starts=B)
    with pytest.raises(ValueError, match="mymyr: .*starts"):
        rl.CpuEnvPool(case.table, 4, goals=True, starts=0)
    with pytest.raises(ValueError, match="mymyr: evaluate: starts="):
        rl.evaluate(case.table, None, max_steps=3, goals=True, starts=B)

    pool = rl.CpuEnvPool(case.table, 4, goals=True, starts=B)
    ids = np.zeros(4, np.int32)
    with pytest.raises(ValueError, match="mymyr: .*start_ids"):
        pool.reset(None, ids)
    with pytest.raises(ValueError, match="mymyr: .*next_start_ids"):
        pool.step(next_task_ids=ids)
    with pytest.raises(ValueError, match="mymyr: start id 4 of row 1 is outside the bank's 4 entries"):
        pool.reset(None, start_ids=np.array([0, B, 1, 2]))

    good = make_starts(case, B, seed=5, valid=False)
    before = pool.state_dict()
    ids_past = good.task_ids.copy()
    ids_past[2] = len(case.tasks)
    foreign = good.states.copy()
    foreign[1, case.table.words - 1] |= np.uint64(1) << np.uint64(63)  # a slot that instance does not have
    goals = good.goal_pos.copy()
    goals[0, case.table.words - 1] |= np.uint64(1) << np.uint64(63)
    for bad in (good._replace(task_ids=ids_past), good._replace(states=foreign), good._replace(goal_pos=goals)):
        with pytest.raises(ValueError, match="mymyr: "):
            pool.set_starts(bad)
    with pytest.raises(ValueError, match="mymyr: "):
        pool.set_starts(good._replace(task_ids=good.task_ids[:-1]))
    with pytest.raises(TypeError, match="mymyr: "):
        pool.set_starts((good.states, good.task_ids))
    for name, column in pool.state_dict().items():
        if name.startswith("bank_"):
            np.testing.assert_array_equal(column, before[name], err_msg=name)

    plain = rl.CpuEnvPool(case.table, 4, goals=True)
    assert plain.num_starts == 0 and plain.reset().start_ids is None
    with pytest.raises(ValueError, match="mymyr: .*bank of starts"):
        plain.set_starts(good)
    with pytest.raises(ValueError, match="mymyr: start_ids"):
        plain.reset(None, start_ids=ids)
    with pytest.raises(ValueError, match="mymyr: next_start_ids"):
        plain.step(next_start_ids=ids)


# ------------------------------------------------------------------------------------------------ torch

FIELDS = ("states", "task_ids", "goal_pos", "goal_neg", "steps", "count", "at_goal", "start_ids", "start_length")
RESULTS = ("reward", "terminated", "truncated", "goal", "invalid", "count", "schema", "binding", "outcome",
           "final_states", "final_task_ids", "final_steps", "final_return", "final_start_ids", "final_start_length")
STEPS = 12


def host_array(x):
    a = np.array(x.cpu().numpy() if hasattr(x, "cpu") else x)
    return a.view(np.uint64) if a.dtype == np.int64 and a.ndim == 2 else a


def assert_rows(got, want, names, where):
    for name in names:
        x, y = getattr(got, name), getattr(want, name)
        if x is None and y is None:
            continue
        np.testing.assert_array_equal(host_array(x), host_array(y), err_msg=f"{name} {where}")


def tensors(starts, device):
    """``starts`` as tensors on ``device``."""
    import torch

    def one(x):
        if x is None:
            return None
        return torch.from_numpy(x.view(np.int64) if x.dtype == np.uint64 else x.copy()).to(device)

    return rl.Starts(*(one(x) for x in starts))


def banks(case, B):
    """What the environments' bank is changed to before some steps: (starts, mask) by step."""
    return {1: (make_starts(case, B, seed=1), None),
            5: (make_starts(case, B, seed=2, length=False), np.arange(B) % 3 != 0),
            8: (make_starts(case, B, seed=3, valid=False), None)}


def torch_env(case, device, N, B, **options):
    rt = pytest.importorskip("mymyr.rl.torch")
    options.setdefault("max_steps", 3)
    return rt.BatchedEnv(case.table, N, goals=True, starts=B, seed=SEED, device=device, **options)


@pytest.mark.parametrize("name", CASES)
def test_the_torch_environments_equal_the_pool(cases, name):
    torch = pytest.importorskip("torch")
    case = cases(name)
    N, B = 24, 3 * len(case.tasks) + 2
    env = torch_env(case, "cpu", N, B)
    pool = rl.CpuEnvPool(case.table, N, goals=True, starts=B, seed=SEED, max_steps=3, words=case.table.words)
    assert env.num_starts == B and env.sampler.num_instances == B
    batch = pool.reset()
    env.reset()
    assert_rows(env, batch, FIELDS, "after the reset")
    changes = banks(case, B)
    for step in range(STEPS):
        if step in changes:
            starts, mask = changes[step]
            env.set_starts(tensors(starts, "cpu"), None if mask is None else torch.from_numpy(mask))
            pool.set_starts(starts, mask)
        if step == 6:
            env.set_instance_weights(pool_weights(B))
            pool.set_instance_weights(pool_weights(B))
        if step == 9:
            named = (np.arange(N, dtype=np.int32) * 5) % B
            r, batch = env.step(next_start_ids=torch.from_numpy(named)), pool.step(next_start_ids=named)
        else:
            r, batch = env.step(), pool.step()
        assert_rows(r, batch, RESULTS, f"of step {step}")
        assert_rows(env, batch, FIELDS, f"after step {step}")
        if step == 7:  # a reset of some rows, drawn and named
            mask = np.arange(N) % 2 == 0
            env.reset(torch.from_numpy(mask))
            batch = pool.reset(np.flatnonzero(mask))
            np.testing.assert_array_equal(host_array(env.start_ids)[mask], batch.start_ids)
            named = (np.arange(N, dtype=np.int32) + 3) % B
            env.reset(torch.from_numpy(~mask), start_ids=torch.from_numpy(named))
            batch = pool.reset(np.flatnonzero(~mask), start_ids=named[~mask])
            np.testing.assert_array_equal(host_array(env.states)[~mask], batch.states)


def lockstep(envs, case, B, steps=STEPS):
    """Steps the environments (the first is the reference) through the same changes of their banks and compares."""
    torch = pytest.importorskip("torch")
    reference, others = envs[0], envs[1:]
    changes = banks(case, B)
    for env in envs:
        env.reset()
    for step in range(steps):
        if step in changes:
            starts, mask = changes[step]
            for env in envs:
                env.set_starts(tensors(starts, env.device),
                               None if mask is None else torch.from_numpy(mask).to(env.device))
        if step == 6:
            for env in envs:
                env.set_instance_weights(pool_weights(B))
        want = reference.step(final=True)
        for env in others:
            got = env.step(final=True)
            assert_rows(got, want, RESULTS, f"of step {step}")
            assert_rows(env, reference, FIELDS, f"after step {step}")
        if step == 7:
            mask = torch.arange(reference.num_envs) % 2 == 0
            named = (torch.arange(reference.num_envs, dtype=torch.int32) + 3) % B
            for env in envs:
                env.reset(mask.to(env.device))
                env.reset(~mask.to(env.device), start_ids=named.to(env.device))
            for env in others:
                assert_rows(env, reference, FIELDS, "after the resets")
    for env in envs:
        env.check_errors()


@pytest.mark.parametrize("name", CASES)
def test_the_device_environments_equal_the_host(cases, name):
    dev = gpu_device()
    rt = pytest.importorskip("mymyr.rl.torch")
    case = cases(name)
    N, B = 48, 3 * len(case.tasks) + 2
    paths = ["general"] + (["auto"] if rt.fast_unsupported(case.table) == "" else [])
    for path in paths:
        for launch in ("widest", "per_bucket"):
            env = torch_env(case, dev, N, B, path=path)
            env.set_launch(launch)
            assert env.core.fast == (path == "auto")
            lockstep([torch_env(case, "cpu", N, B, path=path), env], case, B)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_visited_tables_and_labels_with_a_bank(cases, dev):
    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    case = cases("logistics")
    N, B = 16, 8
    visited = torch_env(case, device, N, B, track_visited=True)
    reference = torch_env(case, "cpu", N, B, track_visited=True)
    visited.set_starts(tensors(make_starts(case, B, seed=1, valid=False), device))
    reference.set_starts(tensors(make_starts(case, B, seed=1, valid=False), "cpu"))
    visited.reset()
    reference.reset()
    for step in range(6):
        got, want = visited.step(), reference.step()
        assert_rows(got, want, (*RESULTS, "revisited"), f"of step {step}")
    np.testing.assert_array_equal(host_array(visited.visited_count), host_array(reference.visited_count))

    labelled = torch_env(case, device, N, B, actions="label")
    labelled.set_starts(tensors(make_starts(case, B, seed=2, valid=False), device))
    indexed = torch_env(case, "cpu", N, B)
    indexed.set_starts(tensors(make_starts(case, B, seed=2, valid=False), "cpu"))
    labelled.reset()
    indexed.reset()
    for step in range(5):
        want = indexed.step()  # the random policy; the labelled environments take its labels
        got = labelled.step((want.schema.to(device), want.binding.to(device)))
        assert_rows(got, want, ("reward", "terminated", "truncated", "final_states", "final_start_ids"), str(step))
        assert_rows(labelled, indexed, ("states", "start_ids", "start_length", "goal_pos"), str(step))


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_observations_with_the_goals_of_the_entries(cases, dev):
    torch = pytest.importorskip("torch")
    from mymyr import encoding
    from conftest import assert_same

    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    case = cases("logistics")
    N, B = 16, 8
    encoder = encoding.FlatRelationEncoder(case.table)
    env = torch_env(case, device, N, B, observation=encoder, obs_capacities=dict(entities=1 << 12, args=1 << 14))
    env.set_starts(tensors(make_starts(case, B, seed=6, valid=False), device))
    env.reset()

    def encoded(states, task_ids, goal_pos, goal_neg):
        return encoder.encode(host_array(states), np.ascontiguousarray(task_ids.cpu().numpy()),
                              goals=(np.ascontiguousarray(host_array(goal_pos)),
                                     np.ascontiguousarray(host_array(goal_neg))))

    ended = 0
    for _ in range(7):
        ids, pos, neg = env.task_ids.clone(), env.goal_pos.clone(), env.goal_neg.clone()
        r = env.step(final=True)
        assert_same(r.obs, encoded(r.states, r.task_ids, env.goal_pos, env.goal_neg))
        assert_same(r.final_obs, encoded(r.final_states, ids, pos, neg))
        ended += int((r.terminated | r.truncated).sum())
    assert ended


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_rollouts_and_paths_from_a_bank(cases, dev):
    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    case = cases("blocks")
    N, B, K = 16, 8, 5
    env, loop = torch_env(case, device, N, B), torch_env(case, device, N, B)
    for e in (env, loop):
        e.set_starts(tensors(make_starts(case, B, seed=4, valid=False), device))
        e.reset()
    named = ((torch.arange(N, dtype=torch.int32) + torch.arange(K, dtype=torch.int32)[:, None]) % B).to(device)
    for ids in (None, named[0], named):
        rollout = env.rollout(K, next_start_ids=ids, final=True)
        for k in range(K):
            step = loop.step(next_start_ids=ids if ids is None or ids.dim() == 1 else ids[k], final=True)
            for name in ("reward", "terminated", "truncated", "final_states", "final_start_ids", "final_start_length"):
                np.testing.assert_array_equal(host_array(getattr(rollout, name)[k]), host_array(getattr(step, name)),
                                              err_msg=f"{name} of step {k}")
        assert_rows(env, loop, FIELDS, "after the rollout")

    index = torch.zeros((N, 4), dtype=torch.int64, device=device)
    length = torch.full((N,), 4, dtype=torch.int32, device=device)
    start_ids, start_length = env.start_ids.clone(), env.start_length.clone()
    path = env.step_path(None, None, index, length, next_start_ids=named[1], final=True)
    ends = torch.zeros(N, dtype=torch.bool, device=device)
    final_ids, final_length = start_ids, start_length
    for k in range(4):
        step = loop.step(index[:, k], next_start_ids=named[1], final=True)
        final_ids = torch.where(ends, final_ids, step.final_start_ids)
        final_length = torch.where(ends, final_length, step.final_start_length)
        fresh = (step.terminated | step.truncated) & ~ends
        if k < 3 and bool(fresh.any()):
            loop_state = loop.snapshot()  # rows whose path ended stay where their autoreset put them
            for later in range(k + 1, 4):
                loop.step(index[:, later], next_start_ids=named[1])
            loop.restore(loop_state, mask=~fresh)
        ends |= fresh
        if bool(ends.all()):
            break
    np.testing.assert_array_equal(host_array(path.final_start_ids), host_array(final_ids))
    np.testing.assert_array_equal(host_array(path.final_start_length), host_array(final_length))
    for e in (env, loop):
        e.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_costs_beside_the_entries(dev):
    """Rollouts, captured ones on a device, of environments with costs and a bank against eager host steps."""
    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    table = lakes("static")  # steps of different costs
    case = Case(table, list(table.tasks))
    N, B, K = 24, 11, 6
    env, loop = torch_env(case, device, N, B, costs=True), torch_env(case, "cpu", N, B, costs=True)
    for e in (env, loop):
        e.reset()
    named = ((torch.arange(N, dtype=torch.int32) + torch.arange(K, dtype=torch.int32)[:, None]) % B)
    ids = named.to(device)
    captured = env.capture(K, next_start_ids=ids, final=True) if dev == "cuda" else None
    costs = set()
    for round_ in range(3):
        starts = make_starts(case, B, seed=4 + round_, valid=False)
        env.set_starts(tensors(starts, device))
        loop.set_starts(tensors(starts, "cpu"))
        rollout = captured.replay() if captured else env.rollout(K, next_start_ids=ids, final=True)
        for k in range(K):
            step = loop.step(next_start_ids=named[k], final=True)
            for name in ("reward", "cost", "final_cost", "final_return", "terminated", "truncated", "final_states",
                         "final_start_ids", "final_start_length"):
                np.testing.assert_array_equal(host_array(getattr(rollout, name)[k]), host_array(getattr(step, name)),
                                              err_msg=f"{name} of step {k}, round {round_}")
            costs.update(step.cost.tolist())
        assert_rows(env, loop, (*FIELDS, "episode_cost"), f"after round {round_}")
    assert len(costs) > 3
    env.check_errors()


@pytest.mark.parametrize("name", ["logistics", "suite"])
def test_a_large_bank_on_the_device(cases, name):
    """A bank of more entries than one chunk of the successor counts holds."""
    dev = gpu_device()
    torch = pytest.importorskip("torch")
    case = cases(name)
    N, B = 1500, 3000
    some = make_starts(case, 200, seed=1, valid=False)

    def large(seed):
        pick = np.random.default_rng(seed).integers(len(some.task_ids), size=B)
        return rl.Starts(*(None if x is None else x[pick] for x in some))

    env, host = torch_env(case, dev, N, B), torch_env(case, "cpu", N, B)
    for e in (env, host):
        e.reset()
    highest = 0
    for round_ in range(3):
        starts, mask = large(round_), torch.from_numpy(np.arange(B) % (round_ + 2) != 0)
        env.set_starts(tensors(starts, dev), mask.to(dev))
        host.set_starts(tensors(starts, "cpu"), mask)
        named = (2 * torch.arange(N, dtype=torch.int32) + round_) % B  # entries over the whole bank
        env.reset(start_ids=named.to(dev))
        host.reset(start_ids=named)
        assert_rows(env, host, FIELDS, f"after the reset of round {round_}")
        for step in range(4):
            got, want = env.step(final=True), host.step(final=True)
            assert_rows(got, want, RESULTS, f"of step {step}, round {round_}")
            assert_rows(env, host, FIELDS, f"after step {step}, round {round_}")
        highest = max(highest, int(env.start_ids.max()))
    assert highest >= 2048
    env.check_errors()


def test_a_replay_reads_the_bank_of_its_time(cases):
    dev = gpu_device()
    torch = pytest.importorskip("torch")
    case = cases("blocks")
    N, B, K = 64, 16, 5
    env, eager = torch_env(case, dev, N, B), torch_env(case, dev, N, B)
    for e in (env, eager):
        e.reset()
    named = torch.zeros(N, dtype=torch.int32, device=dev)
    captured = env.capture(K, next_start_ids=named, final=True)
    changes = [tensors(make_starts(case, B, seed=s), dev) for s in (1, 2, 3)]
    for replay, starts in enumerate(changes):
        with no_host_waits():
            env.set_starts(starts)
            named.copy_((torch.arange(N, device=dev) + replay) % B)
            rollout = captured.replay()
            eager.set_starts(starts)
            steps = [eager.step(next_start_ids=named, final=True) for _ in range(K)]
        for k, step in enumerate(steps):
            for name in ("reward", "terminated", "truncated", "final_states", "final_start_ids", "final_start_length"):
                np.testing.assert_array_equal(host_array(getattr(rollout, name)[k]), host_array(getattr(step, name)),
                                              err_msg=f"{name} of step {k}, replay {replay}")
        assert_rows(env, eager, FIELDS, f"after replay {replay}")
    env.check_errors()


def test_set_starts_in_a_graph(cases):
    """The bank is filled, the environments reset and stepped in one graph, from arrays that change between replays."""
    dev = gpu_device()
    torch = pytest.importorskip("torch")
    case = cases("logistics")
    N, B = 64, 16
    env, eager = torch_env(case, dev, N, B), torch_env(case, dev, N, B)
    for e in (env, eager):
        e.reset()
    source = tensors(make_starts(case, B, seed=1), dev)
    mask = torch.ones(B, dtype=torch.bool, device=dev)

    def round_(e):
        e.set_starts(source, mask)
        e.reset()
        return e.step(final=True)

    round_(env)  # allocates what a first call allocates
    round_(eager)
    graph = torch.cuda.CUDAGraph()
    with cuda_graph(graph):
        result = round_(env)
    for replay in range(3):
        other = tensors(make_starts(case, B, seed=2 + replay), dev)
        with no_host_waits():
            for x, y in zip(source, other):
                x.copy_(y)
            mask.copy_((torch.arange(B, device=dev) + replay) % 3 != 0)
            graph.replay()
            want = round_(eager)
        assert_rows(result, want, RESULTS, f"of replay {replay}")
        assert_rows(env, eager, FIELDS, f"after replay {replay}")
    env.check_errors()


@pytest.mark.torch_compile
@pytest.mark.needs_gil
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_bank_under_torch_compile(cases, dev):
    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    case = cases("blocks")
    N, B = 16, 8
    env, eager = (torch_env(case, device, N, B, max_steps=1) for _ in range(2))  # every step autoresets
    for e in (env, eager):
        e.reset()
    source = tensors(make_starts(case, B, seed=1, valid=False), device)

    def steps(e):
        def call():
            first = e.step()  # begins from the bank as it was
            held, lengths = e.states.clone(), e.start_length.clone()
            e.set_starts(source)
            second = e.step()  # and this one from the new entries
            return first.final_start_length, held, lengths, second.final_start_length, e.states.clone()
        return call

    compiled = torch.compile(steps(env), fullgraph=True, backend="aot_eager")
    for k in range(3):
        other = tensors(make_starts(case, B, seed=2 + k, valid=False), device)
        for x, y in zip(source, other):
            if x is not None:
                x.copy_(y)
        for got, want in zip(compiled(), steps(eager)()):
            np.testing.assert_array_equal(host_array(got), host_array(want), err_msg=f"call {k}")
        assert_rows(env, eager, FIELDS, f"after call {k}")
    wide = source._replace(length=source.length.to(torch.int64))  # values that a trace cannot check
    with pytest.raises(Exception, match="'length' must be int32"):
        torch.compile(lambda: env.set_starts(wide), fullgraph=True, backend="aot_eager")()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_batched_env_saves_and_loads_its_bank(cases, dev, tmp_path):
    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    case = cases("numeric")
    N, B = 16, 7
    a = torch_env(case, device, N, B)
    a.set_starts(tensors(make_starts(case, B, seed=1), device))
    a.set_instance_weights(pool_weights(B))
    a.reset()
    for _ in range(4):
        a.step()
    torch.save(a.state_dict(), tmp_path / "state.pt")
    state = torch.load(tmp_path / "state.pt", weights_only=True)
    assert state["layout"]["starts"] == B
    for target in [device, torch.device("cpu")]:
        b = torch_env(case, target, N, B)
        b.load_state_dict(state)
        twin = torch_env(case, target, N, B)
        twin.load_state_dict(a.state_dict())
        assert_rows(b, a, FIELDS, "after the load")
        for step in range(5):
            x, y = b.step(), twin.step()
            assert_rows(x, y, RESULTS, f"of step {step}")
            assert_rows(b, twin, FIELDS, f"after step {step}")
    other = torch_env(case, device, N, B)
    other.load_state_dict(state)
    for step in range(5):
        x, y = other.step(), a.step()
        assert_rows(x, y, RESULTS, f"of step {step}")

    # a snapshot holds the rows' entries, not the bank
    snapshot = a.snapshot()
    rows = {k: host_array(getattr(a, k)).copy() for k in ("states", "start_ids", "start_length", "goal_pos")}
    a.set_starts(tensors(make_starts(case, B, seed=9, valid=False), device))
    a.reset()
    a.restore(snapshot)
    for name, value in rows.items():
        np.testing.assert_array_equal(host_array(getattr(a, name)), value, err_msg=name)
    np.testing.assert_array_equal(host_array(a.state_dict()["bank_states"]),
                                  make_starts(case, B, seed=9, valid=False).states)

    rt = pytest.importorskip("mymyr.rl.torch")
    with pytest.raises(ValueError, match="starts"):
        rt.BatchedEnv(case.table, N, goals=True, max_steps=3, device=device).load_state_dict(state)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_batched_env_refuses_what_does_not_fit_its_bank(cases, dev):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    case = cases("blocks")
    N, B = 4, 4
    with pytest.raises(ValueError, match="mymyr: .*goals=True"):
        rt.BatchedEnv(case.table, N, starts=B, device=device)
    with pytest.raises(ValueError, match="mymyr: .*task_ids="):
        rt.BatchedEnv(case.table, N, goals=True, starts=B, task_ids=np.zeros(N, np.int32), device=device)
    with pytest.raises(ValueError, match="mymyr: evaluate: starts="):
        rt.evaluate(case.table, None, max_steps=3, goals=True, starts=B, device=device)
    env = torch_env(case, device, N, B)
    ids = torch.zeros(N, dtype=torch.int32, device=device)
    index = torch.zeros((N, 2), dtype=torch.int64, device=device)
    length = torch.ones(N, dtype=torch.int32, device=device)
    calls = [lambda: env.reset(task_ids=ids), lambda: env.step(next_task_ids=ids),
             lambda: env.rollout(2, next_task_ids=ids), lambda: env.step_path(None, None, index, length,
                                                                             next_task_ids=ids)]
    if dev == "cuda":
        calls.append(lambda: env.capture(2, next_task_ids=ids))
    for call in calls:
        with pytest.raises(ValueError, match="mymyr: .*start_ids"):
            call()
    with pytest.raises(ValueError, match="^mymyr: reset: start id 4 of row 0 is outside the bank's 4 entries$"):
        env.reset(start_ids=np.full(N, B, np.int32))

    good = tensors(make_starts(case, B, seed=5, valid=False), device)
    with pytest.raises(TypeError, match="mymyr: "):
        env.set_starts((good.states, good.task_ids))
    for bad in (good._replace(states=good.states[:, :0]), good._replace(task_ids=good.task_ids[:-1]),
                good._replace(goal_pos=good.goal_pos.to(torch.int32)), good._replace(valid=good.task_ids)):
        with pytest.raises(ValueError, match="mymyr: BatchedEnv.set_starts: "):
            env.set_starts(bad)

    plain = rt.BatchedEnv(case.table, N, goals=True, max_steps=3, device=device)
    assert plain.num_starts == 0 and plain.start_ids is None and plain.step().final_start_ids is None
    with pytest.raises(ValueError, match="mymyr: .*bank of starts"):
        plain.set_starts(good)
    calls = [lambda: plain.reset(start_ids=ids), lambda: plain.step(next_start_ids=ids),
             lambda: plain.rollout(2, next_start_ids=ids), lambda: plain.step_path(None, None, index, length,
                                                                                  next_start_ids=ids)]
    if dev == "cuda":
        calls.append(lambda: plain.capture(2, next_start_ids=ids))
    for call in calls:
        with pytest.raises(ValueError, match="mymyr: .*starts="):
            call()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_lengths_of_any_integers(cases, dev):
    """A batched env holds the lengths that the pool holds, and refuses what the pool refuses."""
    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    case = cases("blocks")
    B = 4
    good = make_starts(case, B, seed=5, valid=False)
    env = torch_env(case, device, B, B)
    pool = rl.CpuEnvPool(case.table, B, goals=True, starts=B)
    every = np.arange(B, dtype=np.int32)
    for value, dtype in ((-5, np.int64), (-(2**31), np.int64), (2**31 - 1, np.uint32), (7, np.uint64), (-3, np.int16),
                         (200, np.uint8), (-5, np.int32)):
        starts = good._replace(length=np.full(B, value, dtype))
        pool.set_starts(starts)
        env.set_starts(starts)
        env.reset(start_ids=every)
        np.testing.assert_array_equal(host_array(env.start_length), pool.reset(None, start_ids=every).start_length,
                                      err_msg=f"{value} {dtype.__name__}")
        assert env.start_length.tolist() == [value] * B
    for value, dtype in ((2**40, np.int64), (-(2**31) - 1, np.int64), (2**31, np.uint32), (2**64 - 1, np.uint64)):
        starts = good._replace(length=np.full(B, value, dtype))
        with pytest.raises(ValueError, match="^mymyr: 'length' has a value that int32 cannot hold$"):
            pool.set_starts(starts)
        with pytest.raises(ValueError, match="^mymyr: BatchedEnv.set_starts: 'length' has a value that int32 cannot"):
            env.set_starts(starts)
        np.testing.assert_array_equal(host_array(env.state_dict()["bank_length"]), [-5] * B)
    if dev == "cuda":  # a device tensor's values are not read
        on_device = tensors(good, device)
        with pytest.raises(ValueError, match="^mymyr: BatchedEnv.set_starts: 'length' must be int32"):
            env.set_starts(on_device._replace(length=on_device.length.to(torch.int64)))
    env.check_errors()


@pytest.mark.parametrize("framework", ["numpy", "torch"])
def test_a_sampler_or_weights_over_the_instances_are_refused_with_the_entries_named(cases, framework):
    case = cases("blocks")
    I, B = len(case.tasks), 9
    if framework == "torch":
        rt = pytest.importorskip("mymyr.rl.torch")
        make = lambda **options: rt.BatchedEnv(case.table, 4, goals=True, starts=B, device="cpu", **options)
    else:
        make = lambda **options: rl.CpuEnvPool(case.table, 4, goals=True, starts=B, **options)
    start = "^mymyr: with a bank of starts the "
    sampler = f"sampler is over its {B} entries, not the table's instances: "
    with pytest.raises(ValueError, match=start + sampler + rf"it must be an InstanceSampler\({B}\), not one over {I}$"):
        make(sampler=rl.InstanceSampler(I))
    weights = f"instance weights are over its {B} entries: one value per entry, "
    with pytest.raises(ValueError, match=start + weights + rf"shape \[{B}\], not \[{I}\]$"):
        make().set_instance_weights(np.ones(I))


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_an_entry_that_is_no_problem_stays_as_it_was(cases, dev):
    torch = pytest.importorskip("torch")
    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    case = cases("blocks")
    N, B = 4, 4
    good = make_starts(case, B, seed=5, valid=False)
    ids_past, foreign = good.task_ids.copy(), good.states.copy()
    ids_past[0] = len(case.tasks)
    foreign[1, case.table.words - 1] |= np.uint64(1) << np.uint64(63)  # a slot no instance has
    bank = Bank(case, B)
    for bad, row, message in ((good._replace(task_ids=ids_past), 0, "task id"),
                              (good._replace(states=foreign), 1, "slots")):
        env = torch_env(case, device, N, B)
        if dev == "cpu":
            with pytest.raises(ValueError, match="mymyr: .*" + message):
                env.set_starts(tensors(bad, device))
            expected = bank.entries
        else:
            env.set_starts(tensors(bad, device))
            state = env.state_dict()
            with pytest.raises(ValueError, match="mymyr: .*" + message):
                env.check_errors()
            expected = [bank.entries[k] if k == row else
                        Entry(bad.states[k], int(bad.task_ids[k]), bad.goal_pos[k], bad.goal_neg[k], 0)
                        for k in range(B)]
        state = env.state_dict()
        np.testing.assert_array_equal(host_array(state["bank_states"]), np.stack([e.state for e in expected]))
        np.testing.assert_array_equal(host_array(state["bank_task_ids"]), [e.task for e in expected])


@pytest.mark.needs_gil
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_planning_env_with_a_bank(cases, dev):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    pytest.importorskip("torchrl")
    from torchrl.envs.utils import check_env_specs

    device = torch.device("cpu") if dev == "cpu" else gpu_device()
    case = cases("blocks")
    N, B = 8, 6
    env = rt.PlanningEnv(case.table, N, device=device, goals=True, starts=B, max_steps=3, seed=SEED)
    check_env_specs(env, seed=SEED)
    env.batched.set_starts(tensors(make_starts(case, B, seed=2, valid=False), device))
    td = env.reset()
    np.testing.assert_array_equal(host_array(td["start_id"]), host_array(env.batched.start_ids))
    np.testing.assert_array_equal(host_array(td["start_length"]), host_array(env.batched.start_length))
    named = (torch.arange(N, device=device, dtype=torch.int64) + 1) % B
    td = env.reset(start_ids=named)
    np.testing.assert_array_equal(host_array(td["start_id"]), host_array(named))
    done = 0
    for _ in range(3):  # max_steps: every episode ends within three steps
        td["action"] = torch.zeros(N, dtype=torch.int64, device=device)
        step, td = env.step_and_maybe_reset(td)
        done += int(step["next", "done"].sum())
    assert done >= N
    td = env.rollout(8, break_when_any_done=False)
    assert bool((td["start_id"] < B).all())
