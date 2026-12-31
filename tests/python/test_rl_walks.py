"""Random walks as generated problems (``rl.RandomWalks``, ``mymyr.rl.torch.RandomWalks``, ``rl.predicate_atoms``).

What a walk gives is compared with what the task says: a goal of a valid row is found by breadth-first search over
``Task.successor_states`` from the row's start within the moves of the walk, and the atoms of a goal are counted on the
states that a pool's random policy reaches from the same seed. The torch walks on the CPU are compared with the NumPy
walks, and the device walks and their CUDA graphs with those, bit for bit.

    env CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python -m pytest tests/python/test_rl_walks.py
"""

import numpy as np
import pytest

import mymyr
from mymyr import rl
from conftest import cuda_graph, no_host_waits
from test_rl_starts import CASES, cases, state_of  # noqa: F401
from test_rl_table import gpu_device, sets  # noqa: F401

SEED = 11
N = 24  # walking rows
P, L = 3, 4  # max_prefix, max_length
FIELDS = rl.Starts._fields


def chain(n=4):
    """One instance whose only move goes on along c0 -> c1 -> ... and ends at the last cell, which no move leaves."""
    domain = mymyr.Domain.from_string("""(define (domain chain)
      (:requirements :strips)
      (:predicates (at ?x) (next ?x ?y) (seen ?x))
      (:action go :parameters (?x ?y) :precondition (and (at ?x) (next ?x ?y))
        :effect (and (at ?y) (not (at ?x)) (seen ?y))))""")
    cells = [f"c{i}" for i in range(n)]
    links = " ".join(f"(next {a} {b})" for a, b in zip(cells, cells[1:]))
    return mymyr.Task(domain.instantiate_string(
        f"(define (problem p) (:domain chain) (:objects {' '.join(cells)}) (:init (at c0) {links})"
        f" (:goal (at c1)))"))


def bits(words):
    """The bits of state words [..., W] as bool [..., 64 W]."""
    return np.unpackbits(np.ascontiguousarray(words).view(np.uint8), axis=-1, bitorder="little").astype(bool)


def atoms(case, task, words):
    """The atoms of the set bits of ``words`` (the atom words of a goal mask of the table's width)."""
    t = case.tasks[task]
    row = np.zeros((1, t.words + t.numeric_words), np.uint64)
    row[0, : t.words] = words[: t.words]
    return {str(a) for a in t.decode(row)[0].atoms()}


def holds(state):
    return {str(a) for a in state.atoms()}


def distance(task, state, done, most):
    """The fewest moves from ``state`` to a state for which ``done`` is true, or None within ``most`` moves."""
    if done(state):
        return 0
    frontier, seen = [state], {state}
    for d in range(1, most + 1):
        later = []
        for s in frontier:
            for t in task.successor_states(s):
                if t not in seen:
                    if done(t):
                        return d
                    seen.add(t)
                    later.append(t)
        frontier = later
    return None


def reference_pool(table):
    """A pool whose random policy moves as the walks of seed SEED do, and in which no episode ends."""
    pool = rl.CpuEnvPool(table, N, goals=True, seed=SEED, words=table.words, autoreset=False, dead_end="none",
                         sampler=None)
    never = np.zeros((N, table.words), np.uint64)
    never[:, 0] = 1
    return pool, never


def reference_walk(pool, never, ids):
    """(start, reached, moves made) of P then L moves of the pool's random policy."""
    batch = pool.reset(task_ids=ids, goal_pos=never, goal_neg=never)
    made = np.zeros(N, np.int32)
    for s in range(P + L):
        if s == P:
            start = np.array(batch.states)
        batch = pool.step()
        if s >= P:
            made += np.asarray(batch.schema) >= 0
    return start, np.array(batch.states), made


def fluent_predicate(table):
    """A fluent predicate that has atoms, of the first domain of a suite."""
    part = table.tables[0] if isinstance(table, rl.TaskSuite) else table
    pred = np.asarray(part.atom_metadata()["atom_pred"])
    return part.predicate_names[int(np.bincount(pred).argmax())]


@pytest.mark.parametrize("name", CASES)
def test_walks_are_random_walks_of_the_instances(cases, name):  # noqa: F811
    case = cases(name)
    table, W = case.table, case.table.words
    walks = rl.RandomWalks(table, N, P, L, seed=SEED)
    pool, never = reference_pool(table)
    ids = (np.arange(N) % len(table)).astype(np.int32)
    named = fluent_predicate(table)
    among = rl.predicate_atoms(table, [named], ids)
    valid = 0
    calls = [(2, None, True), (None, among, True), (3, None, False), (2, among[0], False)]
    for k, (count, mask, new) in enumerate(calls):
        got = walks(P, L, atoms=count, among=mask, new=new)
        start, reached, made = reference_walk(pool, never, ids)
        np.testing.assert_array_equal(got.states, start)
        np.testing.assert_array_equal(got.task_ids, ids)
        np.testing.assert_array_equal(got.length, made)
        assert not got.goal_neg.any() and got.goal_pos.shape == (N, W)
        assert [x.dtype for x in got] == [np.uint64, np.int32, np.uint64, np.uint64, np.int32, np.bool_]
        # the atoms a goal is made of: those of the reached state, of the named ones, new ones with new=True
        candidates = reached[:, :W] & (np.uint64(2**64 - 1) if mask is None else mask)
        if new:
            candidates = candidates & ~start[:, :W]
        assert not (got.goal_pos & ~candidates).any(), k
        chosen, offered = bits(got.goal_pos).sum(1), bits(candidates).sum(1)
        np.testing.assert_array_equal(chosen, offered if count is None else np.minimum(offered, count))
        np.testing.assert_array_equal(got.valid, (chosen > 0) & (got.goal_pos & ~start[:, :W]).any(1))
        valid += int(got.valid.sum())
        if mask is not None:  # (one mask for every row names slots, the predicate's in the instance it was made for)
            for r in range(N) if mask.ndim == 2 else np.flatnonzero(ids == ids[0]):
                assert all(a.strip("()").split()[0] == named for a in atoms(case, ids[r], got.goal_pos[r]))
        for r in np.flatnonzero(got.valid):
            goal, state = atoms(case, ids[r], got.goal_pos[r]), state_of(case, ids[r], got.states[r])
            d = distance(case.tasks[ids[r]], state, lambda s: goal <= holds(s), int(got.length[r]))
            assert d is not None and d >= 1, (k, r, goal)
    assert valid > N  # the case has goals to check


@pytest.mark.parametrize("name", ["logistics", "suite", "axioms"])
def test_moves_and_instances_per_row(cases, name):  # noqa: F811
    case = cases(name)
    table = case.table
    walks = rl.RandomWalks(table, N, P, L, seed=SEED)
    rng = np.random.default_rng(3)
    for _ in range(3):
        prefix, length = rng.integers(0, P + 1, N), rng.integers(0, L + 1, N)
        ids = rng.integers(0, len(table), N)
        got = walks(prefix, length, task_ids=ids)
        np.testing.assert_array_equal(got.task_ids, ids)
        assert (got.length <= length).all()
        assert not got.valid[length == 0].any()  # no move, no new atom
        for r in range(N):
            task = case.tasks[ids[r]]
            start = state_of(case, ids[r], got.states[r])
            assert distance(task, task.initial_state, lambda s: s == start, int(prefix[r])) is not None
            if got.valid[r]:
                goal = atoms(case, ids[r], got.goal_pos[r])
                assert goal and not goal <= holds(start)
                assert distance(task, start, lambda s: goal <= holds(s), int(got.length[r])) is not None


def test_a_walk_ends_at_a_dead_end():
    task = chain(4)
    walks = rl.RandomWalks(task, 4, 3, 3)
    got = walks(prefix=np.array([0, 1, 2, 3]), length=3)
    decoded = [{str(a) for a in s.atoms()} for s in task.decode(got.states)]
    assert [sorted(a for a in s if a.startswith("(at ")) for s in decoded] == [[f"(at c{i})"] for i in range(4)]
    assert got.length.tolist() == [3, 2, 1, 0]
    assert got.valid.tolist() == [True, True, True, False]
    goals = [{str(a) for a in s.atoms()} for s in task.decode(got.goal_pos)]
    assert goals[0] == {"(at c3)", "(seen c1)", "(seen c2)", "(seen c3)"}
    assert goals[2] == {"(at c3)", "(seen c3)"} and goals[3] == set()


def test_walkers_with_one_seed_agree_call_by_call(cases):  # noqa: F811
    table = cases("blocks").table
    a, b, c = (rl.RandomWalks(table, N, P, L, seed=seed) for seed in (SEED, SEED, SEED + 1))
    first = a(P, L, atoms=1)
    for x, y in zip(first, b(P, L, atoms=1)):
        np.testing.assert_array_equal(x, y)
    second = a(P, L, atoms=1)  # the next call draws other moves
    assert (first.states != second.states).any()
    for x, y in zip(second, b(P, L, atoms=1, task_ids=np.arange(N) % len(table))):
        np.testing.assert_array_equal(x, y)
    assert (c(P, L, atoms=1).states != first.states).any()


@pytest.mark.parametrize("name", ["blocks", "suite", "axioms", "numeric"])
def test_predicate_atoms_are_the_atoms_of_the_predicates(cases, name):  # noqa: F811
    case = cases(name)
    table = case.table
    parts = table.tables if isinstance(table, rl.TaskSuite) else [table]
    fluent = sorted({p for part in parts for p, kind in zip(part.predicate_names, part.predicate_kinds)
                     if kind == "fluent"})
    for names in ([fluent[0]], fluent):
        got = rl.predicate_atoms(table, names)
        assert got.dtype == np.uint64 and got.shape == (len(table), table.words)
        for g, task in enumerate(case.tasks):
            every = np.zeros(table.words, np.uint64)
            count = int(table.atom_metadata()["num_atoms"][g])
            every[: count // 64] = np.uint64(2**64 - 1)
            if count % 64:
                every[count // 64] = np.uint64(2 ** (count % 64) - 1)
            want = {a for a in atoms(case, g, every) if a.strip("()").split()[0] in names}
            assert atoms(case, g, got[g]) == want
            assert int(bits(got[g]).sum()) == len(want)
    ids = np.array([len(table) - 1, 0, len(table) - 1])
    np.testing.assert_array_equal(rl.predicate_atoms(table, fluent[0], ids),
                                  rl.predicate_atoms(table, [fluent[0]])[ids])


def test_predicate_atoms_takes_fluent_predicates(cases):  # noqa: F811
    with pytest.raises(ValueError, match="mymyr: predicate_atoms: there is no predicate 'onn'.*on"):
        rl.predicate_atoms(cases("blocks").table, ["on", "onn"])
    with pytest.raises(ValueError, match="'in-city' is a static predicate; only fluent atoms have bits"):
        rl.predicate_atoms(cases("logistics").table, "in-city")
    with pytest.raises(ValueError, match="'above' is a derived predicate"):
        rl.predicate_atoms(cases("axioms").table, "above")
    with pytest.raises(ValueError, match=r"task_ids must be in \[0, 2\)"):
        rl.predicate_atoms(cases("axioms").table, "on", [0, 2])


def test_walks_refuse_what_does_not_fit(cases):  # noqa: F811
    table = cases("blocks").table
    with pytest.raises(ValueError, match="mymyr: RandomWalks needs rows >= 1"):
        rl.RandomWalks(table, 0, P, L)
    with pytest.raises(ValueError, match="max_length >= 1"):
        rl.RandomWalks(table, N, P, 0)
    walks = rl.RandomWalks(table, N, P, L)
    before = rl.RandomWalks(table, N, P, L)(P, L)
    with pytest.raises(ValueError, match=rf"prefix must be in \[0, {P}\] \(max_prefix\), not {P + 1}"):
        walks(P + 1, L)
    with pytest.raises(ValueError, match=rf"length must be in \[0, {L}\] \(max_length\), not -1"):
        walks(P, np.full(N, -1))
    with pytest.raises(ValueError, match=rf"length must be an int or integers \[{N}\]"):
        walks(P, np.ones(N - 1, np.int32))
    with pytest.raises(ValueError, match="prefix must be an int or integers"):
        walks(1.5, L)
    with pytest.raises(ValueError, match="atoms must be None"):
        walks(P, L, atoms=0)
    with pytest.raises(ValueError, match="among must be 64-bit state words"):
        walks(P, L, among=np.zeros((N, table.words + 1), np.uint64))
    with pytest.raises(ValueError, match="among must be 64-bit state words"):
        walks(P, L, among=np.zeros(table.words, np.uint32))
    with pytest.raises(ValueError, match=rf"task_ids must have shape \[{N}\]"):
        walks(P, L, task_ids=[0])
    with pytest.raises(ValueError, match=r"task_ids must be in \[0, "):
        walks(P, L, task_ids=np.full(N, len(table)))
    for x, y in zip(walks(P, L), before):  # a refused call draws nothing
        np.testing.assert_array_equal(x, y)


def test_walks_need_atoms():
    domain = mymyr.Domain.from_string("""(define (domain count)
      (:requirements :strips :numeric-fluents) (:functions (x))
      (:action up :parameters () :precondition (< (x) 3) :effect (increase (x) 1)))""")
    task = mymyr.Task(domain.instantiate_string(
        "(define (problem p) (:domain count) (:objects a) (:init (= (x) 0)) (:goal (>= (x) 3)))"))
    with pytest.raises(ValueError, match="instance 0 has no fluent atoms"):
        rl.RandomWalks(task, 2, 1, 1)


def test_the_entries_of_walks_go_into_a_bank(cases):  # noqa: F811
    case = cases("logistics")
    table = case.table
    pool = rl.CpuEnvPool(table, 16, goals=True, starts=N, seed=SEED)
    got = rl.RandomWalks(table, N, P, L, seed=SEED)(P, L, atoms=2)
    pool.set_starts(got)
    batch = pool.reset(start_ids=np.flatnonzero(got.valid)[:16])
    entries = np.flatnonzero(got.valid)[:16]
    np.testing.assert_array_equal(batch.states, got.states[entries])
    np.testing.assert_array_equal(batch.goal_pos, got.goal_pos[entries])
    np.testing.assert_array_equal(batch.start_length, got.length[entries])
    assert not np.asarray(batch.goal).any()


# ------------------------------------------------------------------------------------------------ parts of a batch

# rows [a, b) of N held by walkers of their own: parts of one row, of many and of equal size
PARTS = [[(0, 1), (1, 9), (9, N)], [(0, 8), (8, 16), (16, N)]]


def part_of(given, a, b):
    """The arguments of the rows a .. b - 1 of a call over N rows."""
    return {key: v[a:b] if isinstance(v, np.ndarray) and (key in ("prefix", "length", "task_ids") or v.ndim == 2) else v
            for key, v in given.items()}


def joined(parts):
    """The Starts of the parts, one after the other, in host arrays."""
    return rl.Starts(*(np.concatenate([host(x) for x in column]) for column in zip(*parts)))


@pytest.mark.parametrize("bounds", PARTS)
@pytest.mark.parametrize("name", CASES)
def test_the_parts_of_a_batch_walk_as_one_walker(cases, name, bounds):  # noqa: F811
    table = cases(name).table
    whole = rl.RandomWalks(table, N, P, L, seed=SEED)
    parts = [(a, b, rl.RandomWalks(table, b - a, P, L, seed=SEED, first_row=a, total_rows=N)) for a, b in bounds]
    for k, given in enumerate([*arguments(table, np.random.default_rng(5)), dict(prefix=P, length=L)]):
        assert_walks(joined([walks(**part_of(given, a, b)) for a, b, walks in parts]), whole(**given), k)
    # one part of all rows is the walker without first_row and total_rows
    alone = rl.RandomWalks(table, N, P, L, seed=SEED, first_row=0, total_rows=N)
    assert_walks(alone(P, L, atoms=2), rl.RandomWalks(table, N, P, L, seed=SEED)(P, L, atoms=2))


def test_a_part_of_a_batch_walks_with_the_env_ids_of_its_rows(cases):  # noqa: F811
    """A part moves as a pool's environments with the same first_env, also the last rows that 32-bit ids have."""
    table = cases("logistics").table
    first = 2**32 - N
    pool = rl.CpuEnvPool(table, N, goals=True, seed=SEED, words=table.words, autoreset=False, dead_end="none",
                         sampler=None, first_env=first)
    never = np.zeros((N, table.words), np.uint64)
    never[:, 0] = 1
    walks = rl.RandomWalks(table, N, P, L, seed=SEED, first_row=first, total_rows=2**32)
    ids = (np.arange(first, 2**32) % len(table)).astype(np.int32)
    for _ in range(2):
        got = walks(P, L, atoms=2)
        start, reached, made = reference_walk(pool, never, ids)
        np.testing.assert_array_equal(got.task_ids, ids)
        np.testing.assert_array_equal(got.states, start)
        np.testing.assert_array_equal(got.length, made)
        assert not (got.goal_pos & ~(reached & ~start)).any() and got.valid.any()


def test_walks_refuse_a_part_that_is_none(cases):  # noqa: F811
    table = cases("blocks").table
    for first in (0, 3):
        with pytest.raises(ValueError, match="mymyr: RandomWalks: first_row= needs total_rows="):
            rl.RandomWalks(table, N, P, L, first_row=first)
    for first, total in [(-1, 2 * N), (N + 1, 2 * N), (0, N - 1), (0, 2**32 + 1)]:
        with pytest.raises(ValueError, match=r"mymyr: RandomWalks: the rows \[first_row, first_row \+ 24\) must lie"):
            rl.RandomWalks(table, N, P, L, first_row=first, total_rows=total)
    walks = rl.RandomWalks(table, N, P, L, first_row=N, total_rows=2 * N)
    assert (walks.first_row, walks.total_rows) == (N, 2 * N) and "first_row=24, total_rows=48" in repr(walks)
    assert "first_row" not in repr(rl.RandomWalks(table, N, P, L))


# ------------------------------------------------------------------------------------------------ torch


def host(x):
    """A tensor or array as NumPy, 64-bit words unsigned."""
    x = np.asarray(x.cpu() if hasattr(x, "cpu") else x)
    return x.view(np.uint64) if x.dtype == np.int64 else x


def assert_walks(got, want, where=None):
    for name, x, y in zip(FIELDS, got, want):
        x = host(x)
        assert x.dtype == y.dtype, (where, name, x.dtype, y.dtype)
        np.testing.assert_array_equal(x, y, err_msg=f"{where} {name}")


def arguments(table, rng):
    """The arguments of calls of walks of N rows, in host arrays."""
    ids = rng.integers(0, len(table), N)
    among = rl.predicate_atoms(table, [fluent_predicate(table)], ids)
    yield dict(prefix=P, length=L, atoms=2)
    yield dict(prefix=rng.integers(0, P + 1, N).astype(np.int32), length=rng.integers(0, L + 1, N).astype(np.int32),
               task_ids=ids.astype(np.int32), among=among)
    yield dict(prefix=0, length=L, atoms=1, new=False)
    yield dict(prefix=P, length=2, atoms=3, among=among[0], new=False, task_ids=ids.astype(np.int32))


@pytest.mark.parametrize("name", CASES)
def test_the_torch_walks_equal_the_numpy_walks(cases, name):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import RandomWalks

    table = cases(name).table
    reference = rl.RandomWalks(table, N, P, L, seed=SEED)
    walks = RandomWalks(table, N, P, L, seed=SEED, device="cpu")
    for k, given in enumerate(arguments(table, np.random.default_rng(5))):
        got = walks(**{key: torch.from_numpy(np.ascontiguousarray(v).view(np.int64) if key == "among" else v)
                       if isinstance(v, np.ndarray) else v for key, v in given.items()})
        assert all(x.device.type == "cpu" for x in got)
        assert_walks(got, reference(**given), k)


@pytest.mark.parametrize("name", CASES)
def test_the_device_walks_equal_the_numpy_walks(cases, name):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import RandomWalks

    device = gpu_device()
    table = cases(name).table
    reference = rl.RandomWalks(table, N, P, L, seed=SEED)
    walks = RandomWalks(table, N, P, L, seed=SEED, device=device)
    calls = list(arguments(table, np.random.default_rng(5)))
    tensors = [{key: torch.from_numpy(np.ascontiguousarray(v).view(np.int64) if key == "among" else v).to(device)
                if isinstance(v, np.ndarray) else v for key, v in given.items()} for given in calls]
    for k, given in enumerate(tensors):
        with no_host_waits(walks.env.capturable, first=k == 0):
            got = walks(**given)
        assert all(x.device == device for x in got)
        assert_walks(got, reference(**calls[k]), k)
    for k, given in enumerate(calls):  # host arguments, which the call checks and uploads
        assert_walks(walks(**given), reference(**given), k)
    outside = (torch.full((N,), n, dtype=torch.int32, device=device) for n in (-5, L + 90))
    assert_walks(walks(*outside), reference(0, L))  # the nearest numbers of moves in the range
    walks.check_errors()
    if walks.env.multi:  # a table of one reads no task ids
        with pytest.raises(ValueError, match="task id"):  # (the general path's steps wait, and raise at once)
            walks(P, L, task_ids=torch.full((N,), len(table), dtype=torch.int32, device=device))
            walks.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("name", CASES)
def test_the_torch_parts_of_a_batch_walk_as_one_walker(cases, name, dev):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import RandomWalks

    device = gpu_device() if dev == "cuda" else torch.device("cpu")
    table = cases(name).table
    whole = rl.RandomWalks(table, N, P, L, seed=SEED)
    parts = [(a, b, RandomWalks(table, b - a, P, L, seed=SEED, device=device, first_row=a, total_rows=N))
             for a, b in PARTS[0]]

    def on_device(given):
        return {key: torch.from_numpy(np.ascontiguousarray(v).view(np.int64) if key == "among" else
                                      np.ascontiguousarray(v)).to(device) if isinstance(v, np.ndarray) else v
                for key, v in given.items()}

    for k, given in enumerate([*arguments(table, np.random.default_rng(5)), dict(prefix=P, length=L)]):
        got = [walks(**on_device(part_of(given, a, b))) for a, b, walks in parts]
        assert_walks(joined(got), whole(**given), k)
    if dev == "cpu" or not parts[0][2].env.capturable:
        return
    captured = [walks.capture(P, L, atoms=2) for _, _, walks in parts]
    for k in range(3):  # the graph numbers its own calls, after the eager ones
        with no_host_waits():
            got = [graph.replay() for graph in captured]
        assert_walks(joined(got), whole(P, L, atoms=2), f"replay {k}")
    for _, _, walks in parts:
        walks.check_errors()


def test_torch_walks_of_the_last_rows_of_32_bit_ids(cases):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import RandomWalks

    table = cases("logistics").table
    first = 2**32 - N
    reference = rl.RandomWalks(table, N, P, L, seed=SEED, first_row=first, total_rows=2**32)
    devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
    walkers = [RandomWalks(table, N, P, L, seed=SEED, device=d, first_row=first, total_rows=2**32) for d in devices]
    for k in range(2):
        want = reference(P, L, atoms=2)
        for walks in walkers:
            assert_walks(walks(P, L, atoms=2), want, (walks.device, k))


@pytest.mark.parametrize("name", ["logistics", "suite", "numeric", "axioms", "conditional"])
def test_captured_walks_read_their_tensors_at_every_replay(cases, name):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import RandomWalks

    device = gpu_device()
    table = cases(name).table
    walks = RandomWalks(table, N, P, L, seed=SEED, device=device)
    if not walks.env.capturable:
        with pytest.raises(ValueError, match="mymyr: capture: these walks cannot be captured"):
            walks.capture(P, L)
        return
    reference = rl.RandomWalks(table, N, P, L, seed=SEED)
    calls = list(arguments(table, np.random.default_rng(5)))
    prefix = torch.zeros(N, dtype=torch.int32, device=device)
    length, ids = torch.zeros_like(prefix), torch.zeros_like(prefix)
    among = torch.zeros((N, table.words), dtype=torch.int64, device=device)
    captured = walks.capture(prefix, length, atoms=2, among=among, task_ids=ids)
    with no_host_waits():
        walks(P, L)  # an eager call between is the next call of the walks
    reference(P, L)
    for k, given in enumerate(calls[1:2] * 3):
        given = dict(given, prefix=np.roll(given["prefix"], k), task_ids=np.roll(given["task_ids"], k), atoms=2)
        among_host = np.roll(given["among"], k, axis=0)
        prefix.copy_(torch.from_numpy(given["prefix"]))
        length.copy_(torch.from_numpy(given["length"]))
        ids.copy_(torch.from_numpy(given["task_ids"]))
        among.copy_(torch.from_numpy(among_host.view(np.int64)))
        with no_host_waits():
            got = captured.replay()
        assert_walks(got, reference(**dict(given, among=among_host)), k)
    assert captured.result is got
    walks.check_errors()


def test_captured_walks_keep_the_arrays_they_read(cases):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import RandomWalks

    device = gpu_device()
    table, rows = cases("suite").table, 512
    walks = RandomWalks(table, rows, P, L, seed=SEED, device=device)
    reference = rl.RandomWalks(table, rows, P, L, seed=SEED)
    assert walks.env.capturable and walks.env.multi
    rng = np.random.default_rng(5)
    ids = rng.integers(0, len(table), rows).astype(np.int32)
    host_given = dict(prefix=rng.integers(1, P + 1, rows).astype(np.int32),
                      length=rng.integers(1, L + 1, rows).astype(np.int32), task_ids=ids,
                      among=rl.predicate_atoms(table, [fluent_predicate(table)], ids))
    uploaded = walks.capture(atoms=2, **host_given)
    # (tensors of the device that nobody but the graph holds)
    dropped = walks.capture(torch.full((rows,), P, dtype=torch.int32, device=device),
                            torch.full((rows,), L - 1, dtype=torch.int32, device=device))
    # what takes the memory of an array that was given away (many tensors: the allocator has other free blocks)
    other = [torch.full((n,), -1, dtype=torch.int32, device=device)
             for n in (rows, 2 * rows, 2 * rows * table.words) for _ in range(1024)]
    for k in range(2):
        assert_walks(dropped.replay(), reference(P, L - 1), k)
        assert_walks(uploaded.replay(), reference(atoms=2, **host_given), k)
    assert all(bool((x == -1).all()) for x in other)
    walks.check_errors()


@pytest.mark.parametrize("name", ["prefix", "length", "among", "task_ids"])
def test_a_host_argument_of_device_walks_waits_for_the_device(cases, name):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import RandomWalks

    device = gpu_device()
    from mymyr import cuda

    table = cases("suite").table
    walks = RandomWalks(table, N, P, L, seed=SEED, device=device)
    reference = rl.RandomWalks(table, N, P, L, seed=SEED)
    assert_walks(walks(P, L), reference(P, L))  # the first call uploads the tables of its stream
    ids = (np.arange(N) % len(table)).astype(np.int32)[::-1].copy()
    value = {"prefix": np.full(N, P - 1, np.int32), "length": np.full(N, L - 1, np.int32), "task_ids": ids,
             "among": rl.predicate_atoms(table, [fluent_predicate(table)], ids)}[name]
    tensor = torch.from_numpy(value.view(np.int64) if name == "among" else value)
    refusal = rf"mymyr: RandomWalks waits for the device \({name} in host memory\)"
    for given in (value, tensor):
        with cuda.sync_debug_mode("error"), pytest.raises(RuntimeError, match=refusal):
            walks(**dict(dict(prefix=P, length=L), **{name: given}))
    on_device = tensor.to(device)
    with no_host_waits(walks.env.capturable):  # ints and tensors of the device are not copied
        got = walks(**dict(dict(prefix=P, length=L), **{name: on_device}))
    assert_walks(got, reference(**dict(dict(prefix=P, length=L), **{name: value})))  # (the refused calls drew nothing)


def test_device_walks_of_a_table_of_one_name_its_instance(cases):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import RandomWalks

    device = gpu_device()
    table = rl.as_table(cases("blocks").tasks[0])
    walks = RandomWalks(table, N, P, L, seed=SEED, device=device)
    reference = rl.RandomWalks(table, N, P, L, seed=SEED)
    ids = torch.tensor([0, 9] * (N // 2), dtype=torch.int32, device=device)  # ids that are not read
    assert_walks(walks(P, L, task_ids=ids), reference(P, L))
    if walks.env.capturable:
        assert_walks(walks.capture(P, L, task_ids=ids).replay(), reference(P, L))
    walks.check_errors()


def test_walks_and_set_starts_in_one_graph(cases):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import BatchedEnv, RandomWalks

    device = gpu_device()
    table = cases("logistics").table
    walks = RandomWalks(table, N, P, L, seed=SEED, device=device)
    env = BatchedEnv(table, 16, device=device, goals=True, seed=SEED, starts=N)
    pool = rl.CpuEnvPool(table, 16, goals=True, starts=N, seed=SEED)
    reference = rl.RandomWalks(table, N, P, L, seed=SEED)
    length = torch.full((N,), 2, dtype=torch.int32, device=device)
    graph = torch.cuda.CUDAGraph()
    with cuda_graph(graph):
        env.set_starts(walks(P, length, atoms=2))
    for k in range(3):
        length.fill_(1 + k)
        with no_host_waits():
            graph.replay()
            env.reset()
        pool.set_starts(reference(P, 1 + k, atoms=2))
        batch = pool.reset()
        np.testing.assert_array_equal(host(env.states), batch.states)
        np.testing.assert_array_equal(host(env.goal_pos), batch.goal_pos)
        np.testing.assert_array_equal(host(env.start_length), batch.start_length)
    walks.check_errors()
    env.check_errors()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_torch_walks_refuse_what_does_not_fit(cases, dev):  # noqa: F811
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import RandomWalks

    if dev == "cuda":
        dev = gpu_device()
    table = cases("blocks").table
    walks = RandomWalks(table, N, P, L, device=dev)
    with pytest.raises(ValueError, match=rf"length must be in \[0, {L}\]"):
        walks(P, L + 1)
    with pytest.raises(ValueError, match=rf"prefix must be an int or int"):
        walks(torch.zeros(N + 1, dtype=torch.int32, device=walks.device), L)
    with pytest.raises(ValueError, match="among must be"):
        walks(P, L, among=torch.zeros((N, table.words), dtype=torch.int32, device=walks.device))
    with pytest.raises(ValueError, match="task_ids must"):
        walks(P, L, task_ids=torch.zeros(N - 1, dtype=torch.int32, device=walks.device))
    if walks.device.type == "cpu":
        with pytest.raises(ValueError, match="mymyr: capture: CUDA graphs capture device walks"):
            walks.capture(P, L)
    assert_walks(walks(P, L), rl.RandomWalks(table, N, P, L)(P, L))


@pytest.mark.needs_gil  # (a custom op under inference mode loads torch._dynamo)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_objects_go_between_inference_mode_and_outside_it(device):
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import BatchedEnv, EpisodeStats, RandomWalks

    d = "cpu" if device == "cpu" else gpu_device()
    table = rl.as_table(chain())

    def made():
        return RandomWalks(table, N, P, L, device=d), BatchedEnv(table, N, device=d, seed=SEED, max_steps=3), \
            EpisodeStats(1, device=d)

    def used(walks, env, stats):
        out = env.rollout(5)
        stats.update(out)
        return [x.cpu().numpy() for x in (*walks(P, L), env.states, env.episode_return, out.outcome, stats.table)]

    first = made()
    want = [used(*first), used(*first)]
    with torch.inference_mode():
        inside = made()
        got = [used(*inside)]
    got.append(used(*inside))  # outside of the mode that they were made in
    for a, b in zip(got, want):
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
