"""Functions of batches of state rows on the host (NumPy, torch on the CPU): goals, goal counts, statuses and the
instances' arrays."""

import re

import numpy as np
import pytest

import mymyr
from mymyr import rl, search
from conftest import ROOT, text_task, walk
from row_tasks import (GOALS, in_framework, marked_rows, open_literals, parts_task, random_masks, rows_of_every_goal,
                       rows_of_host_axioms)

FRAMEWORKS = ["numpy", "torch", "jax"]
UNDECIDED = [name for name, goal in GOALS.items() if goal.undecided]


def result(x, framework, dtype):
    """``x``, a result in ``framework`` with elements of ``dtype``, as a NumPy array."""
    module = type(x).__module__.partition(".")[0]
    assert module == {"numpy": "numpy", "torch": "torch", "jax": "jaxlib"}[framework]
    x = np.asarray(x)
    assert x.dtype == dtype and x.ndim == 1
    return x


# ------------------------------------------------------------------------------------------------ goals of rows
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_goals_of_rows_are_those_of_their_instances(framework):
    c = rows_of_every_goal()
    assert set(c.open) >= {0, 1, 2, 3}
    words, ids = in_framework(c.words, framework), in_framework(c.ids, framework)
    for table in (c.table, rl.TaskSuite([c.table])):
        for pool in (None, rl.ThreadPool(3)):
            count = rl.num_unsatisfied_goals(table, words, ids, pool=pool)
            assert np.array_equal(result(count, framework, np.int32), c.open)
            assert np.array_equal(result(rl.is_goal(table, words, ids, pool=pool), framework, np.bool_), c.open == 0)
        assert not result(rl.row_status(table, words, ids), framework, np.uint8).any()


def test_goals_of_states_and_of_one_task():
    c = rows_of_every_goal()
    assert np.array_equal(result(rl.num_unsatisfied_goals(c.table, c.states, c.ids), "numpy", np.int32), c.open)
    assert np.array_equal(rl.is_goal(c.table, c.states, c.ids.tolist()), c.open == 0)
    assert not rl.row_status(c.table, c.states, c.ids).any()
    for g, task in enumerate(c.table.tasks):
        own = [s for s, i in zip(c.states, c.ids) if i == g]
        assert np.array_equal(rl.is_goal(task, own), [task.is_goal(s) for s in own])
        assert rl.num_unsatisfied_goals(task, own).tolist() == [search.Heuristic(task, "goal_count")(s) for s in own]
        assert rl.is_goal(task, own[0]).tolist() == [task.is_goal(own[0])]
        assert np.array_equal(rl.num_unsatisfied_goals(task.local(), own), rl.num_unsatisfied_goals(task, own))
    with pytest.raises(ValueError, match="state 0 is not a state of instance"):
        rl.is_goal(c.table, c.states, (c.ids + 1) % len(c.table))
    with pytest.raises(ValueError, match="needs task ids"):
        rl.is_goal(c.table, c.states)


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("rows", ["one row", "a row per state"])
def test_masks_replace_the_whole_goal(framework, rows):
    c = rows_of_every_goal()
    rng = np.random.default_rng(1)
    W, N = c.table.words, len(c.ids)
    words, ids = in_framework(c.words, framework), in_framework(c.ids, framework)
    seen = set()
    for width in (1, W, W + 2):  # narrower and wider than the states
        pos, neg = random_masks(rng, c.table, c.ids, 1 if rows == "one row" else N, width)
        goals = in_framework(pos, framework), in_framework(neg, framework)
        want = open_literals(c.words[:, :W], pos, neg)
        for pool in (None, rl.ThreadPool(2)):
            got = rl.num_unsatisfied_goals(c.table, words, ids, goals=goals, pool=pool)
            assert np.array_equal(result(got, framework, np.int32), want)
            got = rl.is_goal(c.table, words, ids, goals=goals, pool=pool)
            assert np.array_equal(result(got, framework, np.bool_), want == 0)
        assert not np.asarray(rl.row_status(c.table, words, ids, goals=goals)).any()
        seen |= set(want.tolist())
    assert len(seen) > 2


def test_the_masks_of_the_instances_give_the_goals_of_the_instances():
    names = ("blocks__probBLOCKS-8-0", "logistics00__probLOGISTICS-6-1", "gripper__prob05")
    tasks = [text_task(name) for name in names]
    suite = rl.TaskSuite.group(tasks)
    states = [walk(t, steps=15, seed=k, walks=2) for k, t in enumerate(tasks)]
    ids = np.repeat(np.arange(3, dtype=np.int32), [len(s) for s in states])
    flat = [s for own in states for s in own]
    want = rl.num_unsatisfied_goals(suite, flat, ids)
    assert np.array_equal(rl.num_unsatisfied_goals(suite, flat, ids, goals=rl.goal_masks(suite, ids)), want)
    assert want.any() and np.array_equal(rl.is_goal(suite, flat, ids), want == 0)


# ------------------------------------------------------------------------------------------------ rows without a value
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_padding_rows_have_the_marker_values(framework):
    c = rows_of_every_goal()
    padding = np.arange(len(c.ids)) % 3 == 0
    ids = np.where(padding, -1, c.ids).astype(np.int32)
    words = c.words.copy()
    words[padding] = ~np.uint64(0)  # what a padding row holds is not read
    args = c.table, in_framework(words, framework), in_framework(ids, framework)
    masks = tuple(in_framework(np.where(padding[:, None], ~np.uint64(0), np.uint64(0)), framework) for _ in range(2))
    for pool in (None, rl.ThreadPool(2)):
        assert np.array_equal(np.asarray(rl.is_goal(*args, pool=pool)), ~padding & (c.open == 0))
        assert np.array_equal(np.asarray(rl.num_unsatisfied_goals(*args, pool=pool)), np.where(padding, -1, c.open))
        assert np.array_equal(np.asarray(rl.is_goal(*args, goals=masks, pool=pool)), ~padding)
        count = np.asarray(rl.num_unsatisfied_goals(*args, goals=masks, pool=pool))
        assert np.array_equal(count, np.where(padding, -1, 0))
    for goals in (None, masks):
        assert np.array_equal(np.asarray(rl.row_status(*args, goals=goals)), padding.astype(np.uint8))
    # ids of other kinds: a list, int64
    for kind in (ids.tolist(), ids.astype(np.int64)):
        assert np.array_equal(rl.is_goal(c.table, words, kind), ~padding & (c.open == 0))


def test_other_invalid_rows_raise_and_have_a_status():
    c = rows_of_every_goal()
    table, W, NN = c.table, c.table.words, c.table.numeric_words
    wide, narrow = len(table) - 1, 0
    slots = [t.num_atoms for t in table.tasks]
    assert slots[narrow] % 64 and table.tasks[wide].words == W > table.tasks[narrow].words
    row = {g: c.words[np.flatnonzero(c.ids == g)[0]] for g in (wide, narrow)}
    foreign = row[narrow].copy()
    foreign[slots[narrow] // 64] |= np.uint64(1) << np.uint64(slots[narrow] % 64)
    masks = np.zeros((2, 3, W), np.uint64)
    bit = slots[narrow]
    masks[1, 1, bit // 64] = np.uint64(1) << np.uint64(bit % 64)
    good = np.stack([row[narrow]] * 3)
    cases = [
        (good, [0, len(table), 0], None, 1, f"task id {len(table)}.*is outside the table"),
        (good, [0, -2, 0], None, 1, "task id -2.*is outside the table"),
        (np.stack([row[narrow], foreign, row[narrow]]), [0, 0, 0], None, 2,
         "row 1 sets atom slots its instance does not have"),
        (good, [0, 0, 0], tuple(masks), 32, "the goal masks of row 1 set bits that are no fluent slots of instance 0"),
        (np.stack([row[narrow], foreign, row[narrow]]), [0, 0, 0], tuple(masks), 34, "row 1 sets atom slots"),
    ]
    # rows without the last word of the widest instance
    cut = lambda x: np.concatenate([x[..., :W - 1], x[..., W:]], axis=-1)
    cases.append((cut(good), [0, wide, 0], None, 4,
                  f"rows of {W - 1} atom words; the states of instance {wide} have {W}"))
    for words, ids, goals, bits, message in cases:
        assert rl.row_status(table, words, np.array(ids), goals=goals).tolist() == [0, bits, 0]
        assert rl.row_status(table, words, np.array(ids, np.int32), goals=goals).tolist() == [0, bits, 0]
        for call in (rl.is_goal, rl.num_unsatisfied_goals):
            for pool in (None, rl.ThreadPool(2)):
                with pytest.raises(ValueError, match=message):
                    call(table, words, np.array(ids, np.int32), goals=goals, pool=pool)
    # one pair of masks for all rows, which fits the wide instance alone
    one = masks[0][:1], masks[1][1:2]
    both, ids = np.stack([row[wide], row[narrow]] * 2), np.array([wide, narrow] * 2, np.int32)
    assert rl.row_status(table, both, ids, goals=one).tolist() == [0, 32, 0, 32]
    with pytest.raises(ValueError, match="the goal masks of row 1 set bits that are no fluent slots of instance 0"):
        rl.is_goal(table, both, ids, goals=one)
    holds = [int(row[wide][bit // 64]) >> bit % 64 & 1 == 0] * 2  # the masks ask that the atom does not hold
    assert rl.is_goal(table, both[::2], ids[::2], goals=one).tolist() == holds
    # an id past int32 is outside every table
    assert rl.row_status(table, good, np.array([0, 2**40, -2**40])).tolist() == [0, 1, 1]
    with pytest.raises(ValueError, match="out of range|outside"):
        rl.is_goal(table, good, np.array([0, 2**40, 0]))


def test_the_status_of_many_invalid_rows():
    c = marked_rows()
    assert np.array_equal(rl.row_status(c.table, c.words, c.ids), c.status)
    good = c.status == 0
    assert np.array_equal(rl.num_unsatisfied_goals(c.table, c.words[good], c.ids[good]), c.open[good])


def test_goals_over_axioms_with_numeric_constraints():
    table, words, ids, open_ = rows_of_host_axioms()
    assert set(open_[ids == 1]) == {0, 1, 2}
    assert np.array_equal(rl.num_unsatisfied_goals(table, words, ids), open_)
    assert np.array_equal(rl.is_goal(table, words, ids), open_ == 0)


def test_arrays_of_the_wrong_shape_raise():
    c = rows_of_every_goal()
    table, W, NN, N = c.table, c.table.words, c.table.numeric_words, len(c.ids)
    zeros = np.zeros((N, W), np.uint64)
    for call in (rl.is_goal, rl.num_unsatisfied_goals, rl.row_status):
        with pytest.raises(ValueError, match="needs task ids"):
            call(table, c.words)
        with pytest.raises(ValueError, match="task_ids"):
            call(table, c.words, c.ids[1:])
        with pytest.raises(ValueError, match="masks have 2 rows for"):
            call(table, c.words, c.ids, goals=(zeros[:2], zeros[:2]))
        with pytest.raises(ValueError, match="different shapes"):
            call(table, c.words, c.ids, goals=(zeros, zeros[:1]))
        with pytest.raises(ValueError, match="different shapes"):
            call(table, c.words, c.ids, goals=(zeros, zeros[:, :1]))
        with pytest.raises(ValueError, match="pair"):
            call(table, c.words, c.ids, goals=(zeros, zeros, zeros))
        with pytest.raises((TypeError, ValueError)):
            call(table, c.words.astype(np.float64), c.ids)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_zero_rows(framework):
    c = rows_of_every_goal()
    none = in_framework(c.words[:0], framework)
    ids = in_framework(c.ids[:0], framework)
    masks = in_framework(np.zeros((0, c.table.words), np.uint64), framework)
    one = in_framework(np.zeros((1, c.table.words), np.uint64), framework)
    for task_ids in (ids, None):
        for goals in (None, (masks, masks), (one, one)):
            assert result(rl.is_goal(c.table, none, task_ids, goals=goals), framework, np.bool_).shape == (0,)
            count = rl.num_unsatisfied_goals(c.table, none, task_ids, goals=goals)
            assert result(count, framework, np.int32).shape == (0,)
            assert result(rl.row_status(c.table, none, task_ids, goals=goals), framework, np.uint8).shape == (0,)


@pytest.mark.parametrize("framework", ["numpy", "torch"])
def test_a_row_repeated_without_copies(framework):
    """np.broadcast_to and torch.expand give rows that share their memory."""
    c = rows_of_every_goal()
    at, n, W = int(np.flatnonzero(c.open == 2)[0]), 4, c.table.words
    ids = np.full(n, c.ids[at], np.int32)
    pos, neg = random_masks(np.random.default_rng(4), c.table, c.ids[at : at + 1], 1, W)
    row, pos, neg = (in_framework(x, framework) for x in (c.words[at : at + 1], pos, neg))
    if framework == "torch":
        repeated = lambda x: x.expand(n, -1)
    else:
        repeated = lambda x: np.broadcast_to(x, (n, x.shape[1]))
    assert np.asarray(rl.num_unsatisfied_goals(c.table, repeated(row), ids)).tolist() == [2] * n
    want = np.asarray(rl.num_unsatisfied_goals(c.table, repeated(row), ids, goals=(pos, neg)))
    got = rl.num_unsatisfied_goals(c.table, repeated(row), ids, goals=(repeated(pos), repeated(neg)))
    assert np.array_equal(np.asarray(got), want)
    assert rl.expand(c.table, repeated(row), ids).total == n * rl.expand(c.table, row, ids[:1]).total


def test_a_call_reads_what_was_written_in_place():
    c = rows_of_every_goal()
    words, ids = c.words.copy(), c.ids.copy()
    order = np.random.default_rng(5).permutation(len(ids))
    before = rl.num_unsatisfied_goals(c.table, words, ids)
    words[:], ids[:] = c.words[order], c.ids[order]
    after = rl.num_unsatisfied_goals(c.table, words, ids)
    assert np.array_equal(after, c.open[order]) and np.array_equal(before, c.open)


# ------------------------------------------------------------------------------------------------ goals as masks
@pytest.mark.parametrize("name", UNDECIDED)
def test_goal_masks_refuse_a_goal_that_they_do_not_decide(name):
    why = re.escape(GOALS[name].undecided)
    task = parts_task(name)
    table = rl.TaskTable([parts_task("literals"), task])
    with pytest.raises(ValueError, match=f"the goal has {why}; a mask test cannot decide it"):
        task.goal_masks()
    for source, instance in ((task, 0), (table, 1), (rl.TaskSuite([table]), 1)):
        message = f"the goal of instance {instance} has {why}; a mask test cannot decide it"
        with pytest.raises(ValueError, match=message):
            rl.goal_masks(source)
        with pytest.raises(ValueError, match=message):
            rl.goal_masks(source, np.zeros(2, np.int32))
        if source is not task:
            with pytest.raises(ValueError, match=message):
                source.goal_masks()


@pytest.mark.parametrize("name", UNDECIDED)
def test_environments_with_goals_of_their_own_refuse_such_an_instance(name):
    table = rl.TaskTable([parts_task("literals"), parts_task(name)])
    message = f"cannot express the goal of instance 1 \\(it has {re.escape(GOALS[name].undecided)}\\)"
    with pytest.raises(ValueError, match=message):
        rl.CpuEnvPool(table, num_envs=2, goals=True).reset()
    pytest.importorskip("torch")
    from mymyr.rl.torch import BatchedEnv

    with pytest.raises(ValueError, match=message):
        BatchedEnv(table, 2, goals=True).reset()


def test_an_episode_ends_where_the_whole_goal_holds():
    """The goal (and (on a) (>= (level a) 2) ...) needs a to be switched on twice; its atoms hold after the first."""
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import BatchedEnv

    task = parts_task("numeric")
    env = BatchedEnv(task, 1, actions="label", autoreset=False)
    env.reset()
    ended = []
    for schema, thing in (("switch-off", 2), ("switch-on", 1), ("switch-on", 0), ("switch-off", 0), ("switch-on", 0)):
        label = (torch.tensor([task.schemas.index(schema)], dtype=torch.int32),
                 torch.tensor([[thing, -1]], dtype=torch.int32))
        ended.append(bool(env.step(label).terminated))
    assert ended == [False, False, False, False, True]


# ---------------------------------------------------------------------------------------------- arrays of the instances
def suite_of_three():
    """A suite of three domains, one of them with two instances, whose rows differ in width and objects."""
    files = ("tasks/gripper__prob05", "tasks_iw/ipc__blocksworld-ipc__p20-easy", "tasks/logistics00__probLOGISTICS-6-1",
             "tasks_iw/ipc__blocksworld-ipc__p30-easy")
    suite = rl.TaskSuite.group([mymyr.Task.from_text(str(ROOT / "tests/data" / f"{name}.txt")) for name in files])
    assert suite.num_domains == 3 and len(suite.tables[1]) == 2 and len(set(suite.num_objects)) == 4
    return suite


def of_instances(source, ids):
    """name -> the array of each instance's row at ``ids`` by definition, with the marker for the id -1."""
    whole = {"initial_states": (np.asarray(source.initial_states()), 0),
             "goal_pos": (np.asarray(source.goal_masks()[0]), 0), "goal_neg": (np.asarray(source.goal_masks()[1]), 0),
             "objects": (np.asarray(source.num_objects, np.int32), 0),
             "domains": (np.asarray(getattr(source, "domain_of", np.zeros(len(source))), np.int32), -1)}
    out = {}
    for name, (values, marker) in whole.items():
        rows = values[ids].copy()
        rows[np.asarray(ids) == -1] = marker
        out[name] = rows
    objects = out.pop("objects")
    out["object_offsets"] = np.concatenate([[0], np.cumsum(objects)]).astype(np.int32)
    return out


def instance_arrays(source, ids):
    pos, neg = rl.goal_masks(source, ids)
    return {"initial_states": rl.initial_states(source, ids), "goal_pos": pos, "goal_neg": neg,
            "domains": rl.task_domains(source, ids), "object_offsets": rl.object_offsets(source, ids)}


def native(x):
    """An array of a framework as NumPy, its state words as uint64."""
    x = np.asarray(x)
    if x.ndim == 2 and x.dtype in (np.int64, np.uint32):
        return np.ascontiguousarray(x).view(np.uint64)
    return x


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_arrays_of_the_rows_instances(framework):
    suite = suite_of_three()
    ids = np.array([3, 0, -1, 2, 3, 1, -1], np.int32)
    for source, rows in ((suite, ids), (suite.tables[1], np.array([1, -1, 0], np.int32)),
                         (suite.tables[0].tasks[0], np.array([0, 0, -1], np.int32))):
        table = rl.as_table(source) if not isinstance(source, rl.TaskSuite) else source
        want = of_instances(table, rows)
        got = instance_arrays(source, in_framework(rows, framework))
        for name, array in got.items():
            assert type(array) is type(in_framework(rows, framework))
            assert np.array_equal(native(array), want[name]) and native(array).dtype == want[name].dtype, name
        assert got["initial_states"].shape[0] == len(rows)
        # rows of any ids are as wide as the source, and new arrays, which may be written
        assert native(got["initial_states"]).shape[1] == table.words + table.numeric_words
        if framework == "numpy":
            got["goal_pos"][:] = 0
            assert np.array_equal(rl.goal_masks(source, rows)[0], want["goal_pos"])
        if framework != "jax":  # (JAX has no int64 without jax_enable_x64)
            for name, array in instance_arrays(source, in_framework(rows.astype(np.int64), framework)).items():
                assert np.array_equal(native(array), want[name]), name
    for name, array in instance_arrays(suite, ids.tolist()).items():
        assert isinstance(array, np.ndarray) and np.array_equal(array, of_instances(suite, ids)[name]), name


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_ids_outside_the_table_raise(framework):
    suite = suite_of_three()
    for bad in ([0, 4], [-2, 0]):
        ids = in_framework(np.array(bad, np.int32), framework)
        worst = max(bad, key=abs)
        message = f"task id {worst} of row {bad.index(worst)} is outside the suite's 4 instances"
        for call in (rl.initial_states, rl.goal_masks, rl.object_offsets, rl.task_domains):
            with pytest.raises(ValueError, match=message):
                call(suite, ids)
    for ids in (in_framework(np.zeros((1, 2), np.int32), framework), in_framework(np.zeros(2, np.float32), framework)):
        for call in (rl.initial_states, rl.goal_masks, rl.object_offsets, rl.task_domains):
            with pytest.raises((TypeError, ValueError)):
                call(suite, ids)
    with pytest.raises(ValueError, match=r"'task_ids' must have shape \[N\], not \[\]"):
        rl.initial_states(suite, 0 if framework == "numpy" else in_framework(np.zeros((), np.int32), framework))


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_no_ids(framework):
    suite = suite_of_three()
    got = instance_arrays(suite, in_framework(np.zeros(0, np.int32), framework))
    assert {name: native(x).shape for name, x in got.items()} == {
        "initial_states": (0, suite.words), "goal_pos": (0, suite.words), "goal_neg": (0, suite.words),
        "domains": (0,), "object_offsets": (1,)}
    if framework == "numpy":
        assert rl.initial_states(suite, []).shape == (0, suite.words) and rl.object_offsets(suite, []).tolist() == [0]


def test_the_arrays_of_all_instances():
    suite = suite_of_three()
    for source in (suite, suite.tables[1]):
        rows = source.initial_states()
        assert rows.shape == (len(source), source.words + source.numeric_words) and not rows.flags.writeable
        assert np.array_equal(rows, rl.initial_states(source, np.arange(len(source), dtype=np.int32)))
        for given, whole in zip(rl.goal_masks(source), source.goal_masks(), strict=True):
            assert np.array_equal(given, whole) and not given.flags.writeable
        with pytest.raises(TypeError):
            source.initial_states(np.zeros(1, np.int32), "numpy")
    task = suite.tables[0].tasks[0]
    assert np.array_equal(rl.goal_masks(task)[0], [task.goal_masks()[0]])
    torch = pytest.importorskip("torch")
    for given, whole in zip(rl.goal_masks(suite, framework="torch"), suite.goal_masks(), strict=True):
        assert given.dtype == torch.int64 and np.array_equal(native(given), whole)
    for given, whole in zip(rl.goal_masks(suite, [1, -1], framework="torch"), suite.goal_masks(), strict=True):
        assert isinstance(given, torch.Tensor) and np.array_equal(native(given), [whole[1], np.zeros(suite.words)])


# ------------------------------------------------------------------------------------------------ numeric values
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_numeric_values_of_rows(framework):
    """The rows of instances with different numbers of slots: each one's values, NaN past them and in padding rows."""
    c = rows_of_every_goal()
    table, W = c.table, c.table.words
    slots = [t.numeric_slots for t in table.tasks]
    want = np.full((len(c.ids), max(slots)), np.nan)
    padding = np.arange(len(c.ids)) % 5 == 0
    for i, (g, state) in enumerate(zip(c.ids, c.states)):
        if not padding[i]:
            want[i, : slots[g]] = state.numeric_values()
    assert len(set(slots)) > 2 and np.isnan(want[~padding]).any()
    ids = in_framework(np.where(padding, -1, c.ids).astype(np.int32), framework)
    dtype = np.float32 if framework == "jax" else np.float64
    wide = np.concatenate([c.words[:, :W], np.zeros((len(c.ids), 3), np.uint64), c.words[:, W:]], axis=1)
    for words in (c.words, wide):
        got = np.asarray(rl.numeric_values(table, in_framework(words, framework), ids))
        assert got.dtype == dtype and np.array_equal(got, want.astype(dtype), equal_nan=True)
    assert rl.numeric_values(table, in_framework(c.words[:0], framework)).shape == (0, max(slots))


def test_numeric_values_refuse_what_is_no_row_of_the_table():
    c = rows_of_every_goal()
    table, W = c.table, c.table.words
    with pytest.raises(ValueError, match="needs task ids"):
        rl.numeric_values(table, c.words)
    with pytest.raises(ValueError, match="task id 99 of row 1 is outside"):
        rl.numeric_values(table, c.words[:2], [0, 99])
    wide = len(table) - 1
    rows = c.words[c.ids == wide]
    with pytest.raises(ValueError, match=f"rows of {W - 1} atom words"):
        rl.numeric_values(table, np.concatenate([rows[:, : W - 1], rows[:, W:]], axis=1), [wide] * len(rows))
    assert np.array_equal(rl.numeric_values(table, [c.states[0]], [int(c.ids[0])])[0][:3],
                          c.states[0].numeric_values()[:3])
