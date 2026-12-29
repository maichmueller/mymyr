"""mymyr.rl.jax: the successors of states and the actions of encodings inside ``jax.jit``, ``lax.scan`` and
``jax.vmap``: ``expand_flat`` and ``expand`` with a capacity, ``mymyr.encoding.jax.encode(actions=...)`` and the
observations of an ``Env`` with ``obs_actions``, against the host's expansions and encodings, bit for bit, on the CPU
and, with a visible GPU, on CUDA.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_jax_actions.py
"""

import functools
import os

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, assert_same, no_host_waits, text_task, walk
from encoding_options import THREE_GOALS
import numeric_levels_task
from python_children import run_code
from test_encoding_action_maps import TASKS, Loops, check, task_of
from test_rl_table import mixed_batch, sets  # noqa: F401

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from mymyr._core import _rl_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.rl.jax as rj  # noqa: E402
from mymyr.encoding import jax as ej  # noqa: E402

CASES = [*TASKS, "philosophers", "table"]
SOURCES = ("goal", "action")


def devices():
    out = ["cpu"]
    try:
        if jax.devices("gpu"):
            out.append("cuda")
    except RuntimeError:
        pass
    return out


def put(x, dev):
    return jax.device_put(x, jax.devices("gpu" if dev == "cuda" else dev)[0])


def settled(run, *args, when=True):
    """The result of a jitted call that waits for no device (``when`` it runs on one): after the runs that set it up,
    the first, which uploads the tables, and the second, in which XLA records its command buffers."""
    run(*args), run(*args)
    with no_host_waits(when):
        return jax.block_until_ready(run(*args))


def halves(x):
    """u64 words (or hashes) as uint32 halves, low half first."""
    x = np.ascontiguousarray(np.asarray(x, np.uint64))
    return x.view(np.uint32).reshape(*x.shape[:-1], 2 * x.shape[-1])


def digests(x):
    return np.ascontiguousarray(np.asarray(x, np.uint64)).view(np.uint32).reshape(-1, 2)


@functools.cache
def rows_of(name, count=9):
    """A table, state rows [N, W] and task ids of random walks."""
    if name == "table":
        if not hasattr(mymyr, "Domain"):
            pytest.skip("built without the PDDL front end")
        from test_rl_table import SETS

        domain, problems = SETS["gripper"]
        tasks = [mymyr.Task.from_pddl(domain, p, atoms="dense") for p in problems[:3]]
        table = rl.TaskTable(tasks)
        rows, ids = mixed_batch(table, tasks, per=4)
        return table, rows[:count], ids[:count]
    task = text_task("philosophers__p03-phil4") if name == "philosophers" else task_of(name)
    table = rl.TaskTable([task])
    rows = np.asarray(task.encode(walk(task, steps=count - 1, walks=1, seed=3)))[:count]
    return table, np.ascontiguousarray(rows), np.zeros(len(rows), np.int32)


FIELDS = {"succ": (halves, 0), "parent": (np.asarray, -1), "schema": (np.asarray, -1), "binding": (np.asarray, -1),
          "goal": (np.asarray, False), "derived": (halves, 0), "succ_hash": (digests, 0), "noop": (np.asarray, False),
          "index": (np.asarray, -1)}


def same_rows(got, want, rows, stored=True):
    """The first ``rows`` rows of a FlatExpansion are those of the host's expansion (with ``goal=True``) and the others
    are padding; ``stored``: with the successor rows."""
    for name, (words, fill) in FIELDS.items():
        a, b = getattr(got, name), getattr(want, name)
        if not stored and name in ("succ", "goal"):
            b = None
        assert (a is None) == (b is None), name
        if a is not None:
            a, b = np.asarray(a), words(b)
            if name == "succ":  # the host's rows are as wide as the widest instance among them
                assert not a[:, b.shape[1] :].any()
                a = a[:, : b.shape[1]]
            np.testing.assert_array_equal(a[:rows], b[:rows], err_msg=name)
            assert (a[rows:] == fill).all(), name


OPTIONS = [dict(), dict(derived=True, hashes=True, noops=True), dict(hashes=True, drop_noops=True),
           dict(witness_pruning=True, noops=True), dict(rows=False, hashes=True, drop_noops=True, witness_pruning=True)]


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("name", CASES)
def test_a_jitted_expansion_is_the_hosts(name, dev):
    table, states, ids = rows_of(name)
    x, i = put(halves(states), dev), put(ids, dev)
    for options in OPTIONS:
        want = rl.expand(table, states, ids, goal=True, **{k: v for k, v in options.items() if k != "rows"})
        total, generated = int(want.total), int(want.generated)
        # (the capacity, live rows): all of them with room, exactly, the first rows
        for capacity, live in ((generated + 7, None), (generated, None), (generated + 3, 4), (generated, 0)):
            run = jax.jit(lambda s, t, n: rj.expand_flat(table, s, t, capacity=capacity, live=n, device=dev, **options))
            n = None if live is None else put(np.int32(live), dev)
            witness = options.get("witness_pruning", False)
            got = settled(run, x, i, n, when=dev == "cuda" and not rj.expand_unsupported(
                table, len(states), device=dev, witness_pruning=witness))
            assert int(got.status[0]) == 0
            offsets = np.asarray(want.offsets)
            kept = total if live is None else int(offsets[live])
            np.testing.assert_array_equal(got.offsets, np.minimum(offsets, kept) if live is not None else offsets)
            same_rows(got, want, kept, options.get("rows", True))
            if live is None:
                assert int(got.generated) == generated


@pytest.mark.parametrize("dev", devices())
def test_an_expansion_in_any_order_has_the_same_successors(dev):
    table, states, ids = rows_of("gripper")
    want = rl.expand(table, states, ids, hashes=True)
    total = int(want.total)
    run = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=total, hashes=True, canonical_order=False,
                                              device=dev))
    got = run(put(halves(states), dev), put(ids, dev))
    np.testing.assert_array_equal(got.offsets, want.offsets)
    np.testing.assert_array_equal(got.parent, want.parent)
    np.testing.assert_array_equal(np.sort(rj.as_words(got.succ_hash).reshape(-1)), np.sort(want.succ_hash))


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("name", ["gripper", "table", "philosophers"])
def test_an_expansion_past_its_capacity_reports_it(name, dev):
    table, states, ids = rows_of(name)
    want = rl.expand(table, states, ids, goal=True, noops=True)
    total = int(want.total)
    x, i = put(halves(states), dev), put(ids, dev)
    for capacity in (0, 1, total - 1):
        run = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=capacity, noops=True, device=dev))
        got = run(x, i)
        assert int(got.status[0]) == 1 and int(got.generated) == total
        np.testing.assert_array_equal(got.offsets, want.offsets)  # what the batch needs
        same_rows(got, want, capacity)
        dropped = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=capacity, drop_noops=True,
                                                      device=dev))(x, i)
        assert int(dropped.status[0]) == 1 and (np.asarray(dropped.parent) == -1).all()
        assert int(dropped.offsets[-1]) == int(dropped.generated) == total
        padded = jax.jit(lambda s, t: rj.expand(table, s, 3, t, capacity=capacity, device=dev))(x, i)
        assert int(padded.status[0]) == 1
        assert int(padded.mask.sum()) <= capacity
        np.testing.assert_array_equal(padded.count, np.diff(np.asarray(want.offsets)))


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("name", ["gripper", "table"])
def test_an_invalid_row_is_reported_and_not_expanded(name, dev):
    table, states, ids = rows_of(name)
    run = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=400, hashes=True, device=dev))
    wrong = ids.copy()
    wrong[2] = len(table)
    beyond = states.copy()
    beyond[2, table.instance_words[ids[2]] - 1] |= np.uint64(1) << np.uint64(63)  # its instance has no such atom
    for rows, tasks in ((states, wrong), (states, np.full_like(ids, -1)), (beyond, ids)):
        with pytest.raises(ValueError):
            rl.expand(table, rows, tasks)
        got = run(put(halves(rows), dev), put(tasks, dev))
        assert int(got.status[0]) == 2 and int(got.generated) == 0
        assert not np.asarray(got.offsets).any()
        same_rows(got, rl.expand(table, states[:0], ids[:0], goal=True, hashes=True), 0)
    assert int(run(put(halves(states), dev), put(ids, dev)).status[0]) == 0
    # an id that int32 cannot hold is invalid too, not the instance that its low half names
    far = np.full(len(ids), 1 << 32, np.int64)
    assert int(rj.expand_flat(table, put(halves(states), dev), far, capacity=400).status[0]) == 2
    for unsigned in (np.uint8, np.uint32, np.uint64):
        x = put(halves(states), dev)
        want = rl.expand(table, states, ids, goal=True, hashes=True)
        same_rows(rj.expand_flat(table, x, ids.astype(unsigned), capacity=400, hashes=True), want, len(want.parent))
        if unsigned is not np.uint8:
            assert int(rj.expand_flat(table, x, np.full(len(ids), 1 << 31, unsigned), capacity=400).status[0]) == 2


@pytest.mark.parametrize("dev", devices())
def test_expansions_of_no_states_and_of_no_capacity(dev):
    table, states, ids = rows_of("table")
    for drop in (False, True):
        run = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=5, drop_noops=drop, hashes=True, device=dev))
        got = run(put(halves(states[:0]), dev), put(ids[:0], dev))
        assert got.offsets.shape == (1,) and int(got.offsets[0]) == 0 and int(got.status[0]) == 0
        assert (np.asarray(got.parent) == -1).all() and got.succ.shape == (5, 2 * table.words)
        none = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=0, drop_noops=drop, device=dev))(
            put(halves(states[:0]), dev), put(ids[:0], dev))
        assert none.succ.shape == (0, 2 * table.words) and int(none.status[0]) == 0


@pytest.mark.parametrize("dev", devices())
def test_expansions_under_scan_and_vmap(dev):
    table, states, ids = rows_of("table", 8)
    x, i = put(halves(states).reshape(2, 4, -1), dev), put(ids.reshape(2, 4), dev)

    def one(s, t):
        return rj.expand_flat(table, s, t, capacity=100, hashes=True, noops=True, device=dev)

    wanted = [rl.expand(table, states[k : k + 4], ids[k : k + 4], goal=True, hashes=True, noops=True) for k in (0, 4)]
    batched = jax.jit(jax.vmap(one))(x, i)
    _, scanned = jax.jit(lambda s, t: jax.lax.scan(lambda carry, row: (carry, one(*row)), 0, (s, t)))(x, i)
    for out in (batched, scanned):
        for k, want in enumerate(wanted):
            got = jax.tree.map(lambda a, k=k: a[k], out)
            assert int(got.status[0]) == 0
            np.testing.assert_array_equal(got.offsets, want.offsets)
            same_rows(got, want, int(want.total))


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("options", [{}, dict(canonical_order=False), dict(witness_pruning=True)], ids=str)
def test_an_environments_expansion_with_a_capacity_is_the_one_without(sets, dev, options):  # noqa: F811
    table = rl.TaskTable(sets["gripper"][:3])
    env = rj.Env(table, device=dev, max_steps=5, **options)
    state, obs = env.reset(jax.random.key(1), 6)
    state, obs, *_ = env.step(jax.random.key(2), state)
    k = int(state.count.max()) + 2
    for extra in ({}, dict(hashes=True, noops=True), dict(drop_noops=True, derived=True)):
        exact = env.expand(state.states, k, state.task_ids, **extra)
        run = jax.jit(lambda s, t: env.expand(s, k, t, capacity=300, **extra))
        bounded = settled(run, state.states, state.task_ids, when=dev == "cuda")
        assert exact._fields == bounded._fields
        for name, a, b in zip(exact._fields, exact, bounded):
            assert (a is None) == (b is None), name
            if a is not None:
                mask = np.asarray(exact.mask)
                a, b = np.asarray(a), np.asarray(b)
                assert a.shape == b.shape, name
                if a.shape[:2] == mask.shape:
                    a, b = a[mask], b[mask]
                np.testing.assert_array_equal(a, b, err_msg=name)
        flat = env.expand_flat(state.states, 300, state.task_ids, **extra)
        np.testing.assert_array_equal(np.diff(np.asarray(flat.offsets)), exact.count)
        np.testing.assert_array_equal(np.asarray(flat.schema)[: int(flat.offsets[-1])],
                                      np.asarray(exact.schema)[np.asarray(exact.mask)])


@pytest.mark.parametrize("dev", devices())
def test_expansions_of_no_states_need_no_task_ids(dev):
    """As ``rl.expand``, over a table of several instances, too."""
    table, states, ids = rows_of("table")
    x = put(halves(states[:0]), dev)
    env = rj.Env(table, device=dev)
    assert rl.expand(table, states[:0]).total == 0
    for call in (lambda s: rj.expand_flat(table, s, capacity=4), lambda s: env.expand_flat(s, 4)):
        for run in (call, jax.jit(call)):
            got = run(x)
            assert np.asarray(got.offsets).tolist() == [0] and np.asarray(got.status).tolist() == [0]
            assert (np.asarray(got.parent) == -1).all()
    for call in (lambda s: rj.expand(table, s, 3, capacity=4), lambda s: env.expand(s, 3),
                 lambda s: env.expand(s, 3, capacity=4)):
        for run in (call, jax.jit(call)):
            got = run(x)
            assert got.mask.shape == (0, 3) and got.count.shape == (0,) and np.asarray(got.status).tolist() == [0]
    one = put(halves(states[:1]), dev)
    for call in (lambda: rj.expand_flat(table, one, capacity=4), lambda: env.expand(one, 3)):
        with pytest.raises(ValueError, match="needs task ids"):
            call()


@pytest.mark.parametrize("dev", devices())
def test_a_number_of_live_states_is_clamped(dev):
    """Whatever integer type holds it: it is not narrowed to int32 first."""
    table, states, ids = rows_of("gripper")
    x, i = put(halves(states), dev), put(ids, dev)
    encoder = encoding.FlatRelationEncoder(table)
    caps = {"graphs": len(states), **capacities(encoder.encode(states, ids, actions=True))}
    offsets = np.asarray(rl.expand(table, states, ids).offsets)
    with jax.default_device(jax.devices("gpu" if dev == "cuda" else dev)[0]):
        every = len(states)
        for live, n in ((1 << 40, every), (np.int64(1 << 40), every), (np.uint64((1 << 63) + 5), every),
                        (jnp.uint32((1 << 31) + 1), every), (-(1 << 40), 0), (np.int8(-1), 0), (jnp.int32(-5), 0),
                        (np.uint8(3), 3), ([4], 4)):
            np.testing.assert_array_equal(rj.expand_flat(table, x, i, capacity=300, live=live).offsets,
                                          np.minimum(offsets, offsets[n]))
            assert ej.encode(encoder, x, i, actions=True, capacities=caps, live=live).num_graphs == n


def test_the_calls_take_every_argument_by_name():
    table, states, ids = rows_of("gripper")
    encoder = encoding.FlatRelationEncoder(table)
    x = halves(states)
    given = dict(states=x, task_ids=ids)
    for named, want in (
            (rj.expand_flat(table=table, capacity=300, **given), rj.expand_flat(table, x, ids, capacity=300)),
            (rj.expand(table=table, k=9, capacity=300, **given), rj.expand(table, x, 9, ids, capacity=300)),
            (ej.encode(encoder=encoder, actions=True, **given), ej.encode(encoder, x, ids, actions=True))):
        for a, b in zip(jax.tree.leaves(named), jax.tree.leaves(want), strict=True):
            np.testing.assert_array_equal(a, b)
    for call, name in ((rj.expand_flat, "table"), (rj.expand, "table"), (ej.encode, "encoder")):
        with pytest.raises(TypeError, match=f"{call.__name__}\\(\\) missing .*'{name}'"):
            call(states=x)


ON_ANOTHER_DEVICE = """
import jax, numpy as np
import mymyr.encoding.jax as ej
import mymyr.rl.jax as rj
from conftest import jax_operands, text_task
from mymyr import encoding, rl

first, second = jax.devices()
task = text_task("gripper__prob05")
table = rl.TaskTable([task])
words, ids = np.asarray(task.encode([task.initial_state] * 3)), np.zeros(3, np.int32)
rows = words.view(np.uint32)
spec = encoding.EncodingSpec.preset(targets=("action",))
events = spec.input.rows("events", keep_last=2)
spec.entities("moment", events, fields={"dt": events.field("dt")})
custom = encoding.FlatRelationEncoder(table, spec=spec)
encoder = encoding.FlatRelationEncoder(table, targets=("action",))
arrays = np.array([1, 2, 0], np.int32), np.array([1, 0, 0], np.int32), np.arange(6, dtype=np.int32).reshape(3, 2)
host = {"events": encoding.RowRing(arrays[0], arrays[1], dt=arrays[2])}
far = lambda x: jax.device_put(x, second)
ring = {"events": encoding.RowRing(far(arrays[0]), far(arrays[1]), dt=far(arrays[2]))}
caps = dict(graphs=3, entities=400, args=4000, targets=200)
more = dict(caps, collections={"moment": 9})
# (JAX's default device, where the arrays of the call are, the call of an array or an input there, both given as NumPy)
calls = [
    *((first, second, call, far(rows), rows) for call in (
        lambda x: rj.expand_flat(table, x, ids, capacity=99, live=2),
        lambda x: rj.expand(table, x, 9, ids, capacity=99),
        lambda x: ej.encode(encoder, x, ids, capacities=caps),
        lambda x: ej.encode(encoder, x, ids, actions=True, capacities=caps, live=2),
        lambda x: ej.encode(encoder, x, ids, actions=True),
        lambda x: ej.encode(custom, x, ids, inputs=host))),
    # arrays that only a sequence input or an expansion holds
    (first, second, lambda x: ej.encode(custom, rows, ids, inputs=x, capacities=more), ring, host),
    (first, second, lambda x: ej.encode(custom, rows, ids, actions=True, inputs=x), ring, host),
    (second, first, lambda x: ej.encode(encoder, rows, ids, actions=x, capacities=caps),
     rl.expand(table, words, framework="jax"), rl.expand(table, words)),
]
for k, (default, device, call, own, same) in enumerate(calls):
    with jax.default_device(default), jax_operands() as operands:
        got = call(own)
    assert operands == {device}, (k, operands)
    assert {d for x in jax.tree.leaves(got) for d in x.devices()} == {device}, k
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(call(same)), strict=True):
        np.testing.assert_array_equal(a, b)
print("ok")
"""


def test_the_arrays_of_a_call_are_made_where_it_runs():
    """Not on JAX's default device, from which they would have to be copied: the ids and counts from NumPy, and what
    the calls make themselves."""
    run = run_code(ON_ANOTHER_DEVICE, capture_output=True, check=False, timeout=600, env={
        **os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT / "tests/python"),
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2"})
    assert run.returncode == 0 and run.stdout.strip() == "ok", run.stderr[-4000:]


def test_expansions_refuse_what_they_cannot_take():
    table, states, ids = rows_of("table")
    x = jnp.asarray(halves(states))
    with pytest.raises(ValueError, match="needs its capacity"):
        rj.expand_flat(table, x, ids, capacity=None)
    with pytest.raises(ValueError, match="needs its capacity"):
        rj.expand_flat(table, x, ids, capacity=True)
    with pytest.raises(ValueError, match="needs task ids"):
        rj.expand_flat(table, x, capacity=4)
    with pytest.raises(ValueError, match="one per state"):
        rj.expand_flat(table, x, ids[:2], capacity=4)
    with pytest.raises(ValueError, match="uint32 columns"):
        rj.expand_flat(table, x[:, :-2], ids, capacity=4)
    with pytest.raises(ValueError, match="uint32 \\[N, 2 row_words\\]"):
        rj.expand_flat(table, x.astype(jnp.int32), ids, capacity=4)
    with pytest.raises(ValueError, match="require successor rows"):
        rj.expand_flat(table, x, ids, capacity=4, rows=False, derived=True)
    with pytest.raises(ValueError, match="k > 0"):
        rj.expand(table, x, 0, ids, capacity=4)


NUMERIC = ROOT / "tests/data/numeric_tasks"


def numeric_task():
    return mymyr.Task.from_text(str(sorted(NUMERIC.glob("*.txt"))[0]))


@pytest.mark.parametrize("dev", devices())
def test_the_reasons_of_an_expansion_that_waits(sets, dev):  # noqa: F811
    table, states, ids = rows_of("table")
    assert rj.expand_unsupported(table, len(states), device=dev) == ""
    suite = rl.TaskSuite([rl.TaskTable(sets["gripper"][:2]), rl.TaskTable(sets["blocks"][:2])])
    task = numeric_task()
    reasons = {"suite": rj.expand_unsupported(suite, 4, device=dev),
               "wide": rj.expand_unsupported(numeric_levels_task.task(70), 4, device=dev),
               "chunks": rj.expand_unsupported(table, 1 << 30, device=dev)}
    assert rj.expand_unsupported(task, 4, device=dev) == ""
    if dev == "cpu":
        assert set(reasons.values()) == {""}
    else:
        assert "domains" in reasons["suite"]
        assert "more than 64 words" in reasons["wide"]
        assert "chunks" in reasons["chunks"]
    # the expansion runs all the same
    own = [t.initial_state for t in (sets["gripper"][1], sets["blocks"][0])]
    rows = np.zeros((2, suite.words), np.uint64)
    for r, s in enumerate(own):
        rows[r, : len(s.words)] = s.words
    tasks = np.array([1, 2], np.int32)
    want = rl.expand(suite, rows, tasks, goal=True, hashes=True)
    got = jax.jit(lambda s, t: rj.expand_flat(suite, s, t, capacity=100, hashes=True, device=dev))(
        put(halves(rows), dev), put(tasks, dev))
    assert int(got.status[0]) == 0
    same_rows(got, want, int(want.total))
    row = np.ascontiguousarray(np.asarray(task.encode([task.initial_state])))
    want = rl.expand(task, row, hashes=True)
    got = jax.jit(lambda s: rj.expand_flat(task, s, capacity=100, hashes=True, device=dev))(put(halves(row), dev))
    np.testing.assert_array_equal(got.offsets, want.offsets)
    np.testing.assert_array_equal(got.succ_hash[: int(want.total)], digests(want.succ_hash))


def waiting_tables(sets):  # noqa: F811
    """Tables whose expansions wait on CUDA, each with rows and task ids: a suite of several domains, several instances
    with conditional effects, numeric state rows wider than the numeric kernels hold."""
    suite = rl.TaskSuite([rl.TaskTable(sets["gripper"][:2]), rl.TaskTable(sets["blocks"][:2])])
    rows = np.zeros((4, suite.words), np.uint64)
    for r, t in enumerate((*sets["gripper"][:2], *sets["blocks"][:2])):
        rows[r, : len(t.initial_state.words)] = t.initial_state.words
    yield suite, rows, np.arange(4, dtype=np.int32)
    adl = rl.TaskTable(sets["miconic-simpleadl"][:3])
    yield adl, *mixed_batch(adl, sets["miconic-simpleadl"][:3], per=2)
    task = numeric_levels_task.task(70)
    yield task, np.ascontiguousarray(np.asarray(task.encode([task.initial_state] * 2))), np.zeros(2, np.int32)


@pytest.mark.parametrize("default", devices())
@pytest.mark.parametrize("dev", devices())
def test_an_expansion_that_waits_runs_where_its_states_are(sets, dev, default):  # noqa: F811
    """JAX places a compiled function by its arguments, whatever its default device: the trace, which knows neither,
    holds for both platforms."""
    other = jax.devices("gpu" if default == "cuda" else default)[0]
    for table, states, ids in waiting_tables(sets):
        want = rl.expand(table, states, ids, goal=True, hashes=True)
        total, x, i = int(want.total), put(halves(states), dev), put(ids, dev)
        assert bool(rj.expand_unsupported(table, len(states), device=dev)) == (dev == "cuda")

        def expand(s, t, n=None):
            return rj.expand_flat(table, s, t, capacity=total + 3, hashes=True, live=n)

        with jax.default_device(other):
            live = put(np.int32(len(states)), dev)
            own = halves(states)  # a constant of the function, which does not place it
            calls = (jax.jit(expand)(x, i), expand(x, i), jax.jit(lambda n: expand(own, ids, n))(live),
                     jax.jit(lambda n: expand(x, i, n))(live))
        for got in calls:
            assert next(iter(got.offsets.devices())) == next(iter(x.devices()))
            assert int(got.status[0]) == 0
            np.testing.assert_array_equal(got.offsets, want.offsets)
            np.testing.assert_array_equal(got.schema[:total], want.schema)
            np.testing.assert_array_equal(got.succ_hash[:total], digests(want.succ_hash))


@pytest.mark.parametrize("default", devices())
@pytest.mark.parametrize("dev", devices())
def test_encoded_actions_whose_expansion_waits_run_where_their_states_are(sets, dev, default):  # noqa: F811
    tasks = sets["miconic-simpleadl"][:3]
    table = rl.TaskTable(tasks)
    states, ids = mixed_batch(table, tasks, per=2)
    encoder = encoding.FlatRelationEncoder(table, targets=("action",))
    exact = encoder.encode(states, ids, actions=True)
    caps = {"graphs": len(states), **capacities(exact)}
    want = encoder.encode(states, ids, actions=True, capacities=caps)
    x, i = put(halves(states), dev), put(ids, dev)
    with jax.default_device(jax.devices("gpu" if default == "cuda" else default)[0]):
        got = jax.jit(lambda s, t: ej.encode(encoder, s, t, actions=True, capacities=caps))(x, i)
        assert next(iter(got.entity_ref.devices())) == next(iter(x.devices()))
        same_batch(got, want)
        same_batch(ej.encode(encoder, x, i, actions=True), exact, sizes=False)


@pytest.mark.parametrize("default", devices())
@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("definition", [False, True])
def test_an_encoding_runs_where_its_rows_are(definition, dev, default):
    """Whatever JAX's default device: a call in a jitted function, an eager one and one mapped over batches."""
    table, states, ids = rows_of("table", 8)
    encoder = (definition_of(table, targets=SOURCES)[0] if definition else
               encoding.FlatRelationEncoder(table, targets=SOURCES))
    host = {"inputs": {"previous": states}} if definition else {}
    exact = encoder.encode(states, ids, actions=True, **host)
    caps = {"graphs": len(states), **capacities(exact)}
    want = encoder.encode(states, ids, actions=True, capacities=caps, **host)
    x, i = put(halves(states), dev), put(ids, dev)

    def encode(s, t, **sizes):
        inputs = {"inputs": {"previous": s}} if definition else {}
        return ej.encode(encoder, s, t, actions=True, **inputs, **sizes)

    with jax.default_device(jax.devices("gpu" if default == "cuda" else default)[0]):
        for batch in (jax.jit(lambda s, t: encode(s, t, capacities=caps))(x, i), encode(x, i, capacities=caps)):
            assert batch.entity_ref.devices() == x.devices()
            same_batch(batch, want)
        same_batch(encode(x, i), exact, sizes=False)
        half = {**caps, "graphs": 4}
        mapped = jax.vmap(lambda s, t: encode(s, t, capacities=half))(x.reshape(2, 4, -1), i.reshape(2, 4))
        assert mapped.entity_ref.devices() == x.devices()
        for k in range(2):
            part = slice(4 * k, 4 * k + 4)
            inputs = {"inputs": {"previous": states[part]}} if definition else {}
            one = encoder.encode(states[part], ids[part], actions=True, capacities=half, **inputs)
            same_batch(jax.tree_util.tree_map(lambda a: a[k], mapped), one)


def test_a_trace_for_the_cpu_names_its_remedy_on_cuda(sets):  # noqa: F811
    if "cuda" not in devices():
        pytest.skip("no visible CUDA device for JAX")
    for table, states, ids in waiting_tables(sets):
        run = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=200, device="cpu"))
        with pytest.raises(Exception, match="traced for the CPU and runs on CUDA, where it has to wait"):
            jax.block_until_ready(run(put(halves(states), "cuda"), put(ids, "cuda")))


def test_a_trace_for_the_cpu_asks_no_device():
    """The device of an environment, or ``device="cpu"``, keeps the table off a CUDA device that JAX also has."""
    from mymyr.rl.jax import _expand

    table, states, ids = rows_of("table")
    asked = []

    class Asked:
        numeric_words = 0

        def async_unsupported(self, rows, index, witness_pruning, words):
            asked.append(index)
            return "a reason"

    x, i = put(halves(states), "cpu"), put(ids, "cpu")
    rj.expand_flat(table, x, i, capacity=0)  # registers the targets
    traced = []

    def trace(device):
        jax.make_jaxpr(lambda *a: traced.append(_expand._waits(Asked(), a, device, False)))(x, i)
        return traced.pop()

    assert not _expand._waits(Asked(), (x, i), None, False) and not trace("cpu") and not asked
    assert trace(None) == ("cuda" in devices()) == bool(asked)


def test_an_expander_serves_its_table_while_it_lives():
    import gc

    from mymyr.rl.jax import _expand

    table, states, ids = rows_of("table")
    own = rl.TaskTable(list(table.tasks))
    x = _expand._expander(own)
    assert _expand._expander(own) is x and x.num_instances == len(table)
    before = x.cpu_calls
    run = jax.jit(lambda s, t: rj.expand_flat(own, s, t, capacity=9, device="cpu"))
    jax.block_until_ready(run(put(halves(states), "cpu"), put(ids, "cpu")))
    assert x.cpu_calls == before + 1
    count = len(_expand._expanders)
    del own, x, run
    jax.clear_caches()
    gc.collect()
    assert len(_expand._expanders) < count


# ------------------------------------------------------------------------------------------------ encodings


def capacities(batch, room=5):
    sizes = {k: v for k, v in batch.sizes.items()} if batch.sizes else None
    arrays = batch.as_dict("numpy")
    count = (lambda k, a: sizes[k]) if sizes else (lambda k, a: len(arrays[a]) if a in arrays else 0)
    return {"entities": count("entities", "entity_role") + room, "args": count("args", "relation_args") + room,
            "targets": count("targets", "target_entity") + room}


def same_batch(got, want, sizes=True):
    """Every array of two batches with the same capacities, the unused entries too."""
    a, b = got.as_dict("numpy"), want.as_dict("numpy")
    a.pop("sizes", None), b.pop("sizes", None)
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    if sizes:
        assert got.sizes == want.sizes


def same_labels(rows, want, encoder, entities):
    """The labels that a batch with an entity capacity keeps are those of the host's expansion, zero past them."""
    from mymyr.encoding._device_actions import action_capacity

    total = int(want.total)
    np.testing.assert_array_equal(rows.offsets, want.offsets)
    for name in ("parent", "schema", "binding", "index"):
        a, b = getattr(rows, name), getattr(want, name)
        assert (a is None) == (b is None), name
        if a is not None:
            assert a.shape[0] == action_capacity(encoder, entities)
            np.testing.assert_array_equal(a[:total], b)
            assert not np.asarray(a)[total:].any()


def definition_of(table, layout="graph", **options):
    """An encoder of a definition, a preset with relations of its own over the rows' previous states, and the handle of
    that input."""
    spec = encoding.EncodingSpec.preset(**options)
    previous = spec.input.state_words("previous")
    fluent = spec.each_domain_predicate(static=False, derived=False)
    kept = spec.state.facts(fluent) & previous.facts(fluent)
    spec.relation("kept_" + fluent.name, each=kept, slots=kept.objects)
    return encoding.FlatRelationEncoder(table, spec=spec, layout=layout), previous


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("name", CASES)
def test_encoded_actions_are_the_hosts(name, layout, dev):
    table, states, ids = rows_of(name)
    encoder = encoding.FlatRelationEncoder(table, layout=layout, targets=SOURCES)
    x, i = put(halves(states), dev), put(ids, dev)
    for options in (dict(), dict(drop_noops=True), dict(witness_pruning=True)):
        expansion = rl.expand(table, states, ids, **options)
        exact = encoder.encode(states, ids, actions=True, **options)
        caps = {"graphs": len(states), **capacities(exact, 9), "successors": int(expansion.generated) + 3}
        want = encoder.encode(states, ids, actions=True, capacities=caps, **options)
        assert not want.sizes["overflow"]
        run = jax.jit(lambda s, t: ej.encode(encoder, s, t, actions=True, capacities=caps, **options))
        with jax.default_device(jax.devices("gpu" if dev == "cuda" else dev)[0]):
            got = settled(run, x, i, when=dev == "cuda")
            same_batch(got, want)
            same_labels(got.action_rows, expansion, encoder, caps["entities"])
            np.testing.assert_array_equal(encoding.action_rows(got)[: want.sizes["targets"]],
                                          encoding.action_rows(want, expansion)[: want.sizes["targets"]])
            # the rows of an expansion that the caller made: the call's own, one with room, the host's
            rest = {k: v for k, v in caps.items() if k != "successors"}
            own = jax.jit(lambda s, t: rj.expand_flat(table, s, t, capacity=caps["successors"], rows=False, device=dev,
                                                      **options))(x, i)
            given = jax.jit(lambda s, t, a: ej.encode(encoder, s, t, actions=a, capacities=rest))
            for again in (given(x, i, got.action_rows), given(x, i, own),
                          ej.encode(encoder, x, i, actions=expansion, capacities=rest)):
                same_batch(again, want)
                assert again.action_rows is None
            # an eager call without capacities
            eager = ej.encode(encoder, x, i, actions=True, **options)
        same_batch(eager, exact, sizes=False)
        for name_ in ("parent", "schema", "binding", "offsets"):
            np.testing.assert_array_equal(getattr(eager.action_rows, name_), getattr(expansion, name_))
        assert int(eager.action_rows.status[0]) == 0


# actions beside goal nodes of both parts and of one, as targets of their parts, and actions without nodes of their own
GOAL_NODES = {
    "parts": {"targets": ("goal_unsatisfied", "action"), "nodes": ("object", "goal", "action")},
    "three relations": {"goal_derivations": THREE_GOALS, "targets": ("goal_satisfied", "action"), "layout": "relation"},
    "bare actions": {"targets": ("goal_unsatisfied",), "nodes": ("object", "goal_unsatisfied"), "layout": "relation"},
}


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("form", GOAL_NODES)
def test_encoded_actions_beside_goal_nodes_are_the_hosts(form, dev):
    from mymyr.encoding._device_actions import action_capacity, actions_bound

    table, states, ids = rows_of("table")
    encoder = encoding.FlatRelationEncoder(table, **GOAL_NODES[form])
    expansion = rl.expand(table, states, ids)
    exact = encoder.encode(states, ids, actions=True)
    caps = {"graphs": len(states), **capacities(exact, 9)}
    want = encoder.encode(states, ids, actions=True, capacities=caps)
    assert not want.sizes["overflow"] and want.sizes["targets"]
    x, i = put(halves(states), dev), put(ids, dev)
    with jax.default_device(jax.devices("gpu" if dev == "cuda" else dev)[0]):
        run = jax.jit(lambda s, t: ej.encode(encoder, s, t, actions=True, capacities=caps))
        got = settled(run, x, i, when=dev == "cuda")
        same_batch(got, want)
        most = actions_bound(encoder, caps)
        same_labels(got.action_rows, expansion, encoder, most)
        assert (most == caps["entities"]) == ("action" in encoder.options["nodes"])
        slots = np.zeros(len(states), np.int32)
        for helper in (encoding.target_tuples, encoding.target_graph, lambda b: encoding.goal_of_target(b, slots),
                       lambda b: encoding.target_mask(b, encoder.options["targets"][0])):
            np.testing.assert_array_equal(helper(got), helper(want))
        if "action" in encoder.options["nodes"]:
            np.testing.assert_array_equal(encoding.action_rows(got)[: want.sizes["targets"]],
                                          encoding.action_rows(want, expansion)[: want.sizes["targets"]])
        # one successor more than the actions of the arguments can stand for
        fewest = next(a for a in range(caps["args"]) if action_capacity(encoder, actions_bound(
            encoder, {**caps, "args": a, "entities": a})) >= int(expansion.total))
        for less in (0, 1):
            tight = {**caps, "args": fewest - less, "entities": fewest - less}
            wanted = encoder.encode(states, ids, actions=True, capacities=tight)
            batch = ej.encode(encoder, x, i, actions=True, capacities=tight)
            same_batch(batch, wanted)
            assert batch.sizes["capacity_overflow"] and int(batch.action_rows.status[0]) == less


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("layout", ["graph", "relation"])
@pytest.mark.parametrize("name", ["gripper", "split", "table"])
def test_encoded_actions_of_a_definition_are_the_hosts(name, layout, dev):
    table, states, ids = rows_of(name)
    encoder, _ = definition_of(table, layout, targets=SOURCES)
    assert encoder.options["layout"] == layout
    inputs = {"previous": states}
    exact = encoder.encode(states, ids, actions=True, inputs=inputs)
    caps = {"graphs": len(states), **capacities(exact)}
    want = encoder.encode(states, ids, actions=True, capacities=caps, inputs=inputs)
    x, i = put(halves(states), dev), put(ids, dev)
    with jax.default_device(jax.devices("gpu" if dev == "cuda" else dev)[0]):
        run = jax.jit(lambda s, t: ej.encode(encoder, s, t, actions=True, capacities=caps, inputs={"previous": s}))
        got = settled(run, x, i, when=dev == "cuda")
        same_batch(got, want)
        same_labels(got.action_rows, rl.expand(table, states, ids), encoder, caps["entities"])
        again = ej.encode(encoder, x, i, actions=got.action_rows, capacities=caps, inputs={"previous": x})
        same_batch(again, want)
        same_batch(ej.encode(encoder, x, i, actions=True, inputs={"previous": x}), exact, sizes=False)
        small = ej.encode(encoder, x, i, actions=True, capacities={**caps, "successors": 2}, inputs={"previous": x})
        assert small.sizes["capacity_overflow"] and not np.asarray(small.entity_offsets).any()


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("definition", [False, True])
def test_encoded_actions_of_label_arrays_are_those_of_their_action_rows(definition, dev):
    """``actions=(schema, binding, offsets)`` is the ActionRows of these arrays: eager, jitted, exact, with room."""
    table, states, ids = rows_of("table")
    encoder = (definition_of(table, targets=SOURCES)[0] if definition else
               encoding.FlatRelationEncoder(table, targets=SOURCES))
    host = {"inputs": {"previous": states}} if definition else {}
    exact = encoder.encode(states, ids, actions=True, **host)
    caps = {"graphs": len(states), **capacities(exact)}
    want = encoder.encode(states, ids, actions=True, capacities=caps, **host)
    x, i = put(halves(states), dev), put(ids, dev)
    with jax.default_device(jax.devices("gpu" if dev == "cuda" else dev)[0]):
        inputs = {"inputs": {"previous": x}} if definition else {}
        rows = rj.expand_flat(table, x, i, capacity=300, rows=False, device=dev)
        labels = rows.schema, rows.binding, rows.offsets
        run = jax.jit(lambda s, t, a: ej.encode(encoder, s, t, actions=a, capacities=caps, **inputs))
        expansion = rl.expand(table, states, ids)
        for actions in (labels, [*labels], (expansion.schema, expansion.binding, expansion.offsets)):
            for batch in (run(x, i, actions), ej.encode(encoder, x, i, actions=actions, capacities=caps, **inputs)):
                same_batch(batch, want)
                assert batch.action_rows is None
            same_batch(ej.encode(encoder, x, i, actions=actions, **inputs), exact, sizes=False)
        same_batch(run(x, i, encoding.jax.ActionRows(None, *labels)), want)
        with pytest.raises(ValueError, match="'actions.offsets' must be"):
            ej.encode(encoder, x, i, actions=(rows.schema, rows.binding, rows.offsets[1:]), capacities=caps, **inputs)


@pytest.mark.parametrize("dev", devices())
def test_encoded_actions_past_a_capacity_or_of_an_invalid_row(dev):
    table, states, ids = rows_of("table")
    encoder = encoding.FlatRelationEncoder(table, targets=SOURCES)
    exact = encoder.encode(states, ids, actions=True)
    caps = {"graphs": len(states), **capacities(exact)}
    total = int(rl.expand(table, states, ids).total)
    x, i = put(halves(states), dev), put(ids, dev)
    with jax.default_device(jax.devices("gpu" if dev == "cuda" else dev)[0]):
        for given in (dict(entities=total - 1), dict(successors=total - 1), dict(entities=0, args=0, targets=0),
                      dict(args=7)):
            own = {**caps, **given}
            want = encoder.encode(states, ids, actions=True, capacities=own)
            got = jax.jit(lambda s, t: ej.encode(encoder, s, t, actions=True, capacities=own))(x, i)
            assert got.sizes == want.sizes and got.sizes["capacity_overflow"]
            same_batch(got, want)
            if "args" not in given:  # the expansion did not fit: no rows
                assert int(got.action_rows.status[0]) == 1 and int(got.action_rows.offsets[-1]) == total
                assert not np.asarray(got.action_rows.binding).any()
                assert (np.asarray(encoding.action_rows(got)) == -1).all()
        wrong = ids.copy()
        wrong[3] = 99
        got = jax.jit(lambda s, t: ej.encode(encoder, s, t, actions=True, capacities=caps))(x, put(wrong, dev))
        assert got.sizes["invalid_input"] and not got.sizes["capacity_overflow"]
        assert int(got.action_rows.status[0]) == 2
        assert not any(np.asarray(a).any() for a in got._arrays.values())
        with pytest.raises(ValueError, match="a row is invalid"):
            ej.encode(encoder, x, put(wrong, dev), actions=True)
        # rows of an expansion that is not complete
        cut = rj.expand_flat(table, x, i, capacity=total - 1, device=dev)
        refused = ej.encode(encoder, x, i, actions=cut, capacities=caps)
        assert refused.sizes["capacity_overflow"] and refused.sizes["entities"] == 0
        with pytest.raises(ValueError, match="the expansion rows are not complete"):
            ej.encode(encoder, x, i, actions=cut)


@pytest.mark.parametrize("dev", devices())
def test_encoded_actions_of_live_rows_under_scan_and_vmap(dev):
    table, states, ids = rows_of("table", 8)
    encoder = encoding.FlatRelationEncoder(table, targets=SOURCES)
    exact = encoder.encode(states, ids, actions=True)
    caps = {"graphs": 8, **capacities(exact)}
    x, i = put(halves(states), dev), put(ids, dev)
    with jax.default_device(jax.devices("gpu" if dev == "cuda" else dev)[0]):
        live = jax.jit(lambda n: ej.encode(encoder, x, i, actions=True, capacities=caps, live=n))
        for n in (0, 3, 8, 11):
            got, k = live(jnp.int32(n)), min(n, 8)
            assert got.num_graphs == k and not got.sizes["overflow"]
            if k:
                want = encoder.encode(states[:k], ids[:k], actions=True, capacities={**caps, "graphs": k})
                assert got.sizes == want.sizes
                a, b = got.as_dict("numpy"), want.as_dict("numpy")
                for key in ("entity_role", "entity_ref", "relation_args", "target_entity", "entity_offsets"):
                    np.testing.assert_array_equal(a[key], b[key], err_msg=key)
            offsets = np.asarray(got.action_rows.offsets)
            np.testing.assert_array_equal(offsets, np.minimum(rl.expand(table, states, ids).offsets, offsets[-1]))

        def one(s, t):
            return ej.encode(encoder, s, t, actions=True, capacities={**caps, "graphs": 4})

        pair = (x.reshape(2, 4, -1), i.reshape(2, 4))
        batched = jax.jit(jax.vmap(one))(*pair)
        _, scanned = jax.jit(lambda p: jax.lax.scan(lambda c, r: (c, one(*r)), 0, p))(pair)
        for out in (batched, scanned):
            for k in range(2):
                part = slice(4 * k, 4 * k + 4)
                want = encoder.encode(states[part], ids[part], actions=True, capacities={**caps, "graphs": 4})
                same_batch(jax.tree.map(lambda a, k=k: a[k], out), want)


@pytest.mark.parametrize("dev", devices())
def test_the_maps_take_jitted_batches(dev):
    for name in ("split", "table"):
        table, states, ids = rows_of(name, 5)
        encoder = encoding.FlatRelationEncoder(table, targets=SOURCES)
        for drop in (False, True):
            host = encoder.encode(states, ids, actions=True, drop_noops=drop)
            caps = {"graphs": len(states), **capacities(host)}
            loops = Loops(host, graphs=len(states), targets=caps["targets"], args=caps["args"])
            jitted = functools.cache(jax.jit)
            with jax.default_device(jax.devices("gpu" if dev == "cuda" else dev)[0]):
                batch = jax.jit(lambda s, t: ej.encode(encoder, s, t, actions=True, drop_noops=drop, capacities=caps))(
                    put(halves(states), dev), put(ids, dev))
                check(batch, loops, put=jnp.asarray, kind=jax.Array, wide=jnp.result_type(int),
                      call=lambda function, *arguments: jitted(function)(*arguments))


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("definition", [False, True])
def test_encoded_actions_of_no_rows_need_no_task_ids(definition, dev):
    """Over a table of several instances, too, as the host's encode: exact and with capacities, eager and jitted."""
    table, states, _ = rows_of("table")
    encoder = (definition_of(table, targets=SOURCES)[0] if definition else
               encoding.FlatRelationEncoder(table, targets=SOURCES))
    caps = dict(graphs=0, entities=40, args=40, targets=4)
    x = put(halves(states[:0]), dev)
    with jax.default_device(jax.devices("gpu" if dev == "cuda" else dev)[0]):
        labels = rj.expand_flat(table, x, capacity=4)
        for given in (True, labels):
            same_batch(ej.encode(encoder, x, actions=given), encoder.encode(states[:0], actions=True), sizes=False)

            def encode(s, actions=given):
                return ej.encode(encoder, s, actions=actions, capacities=caps)

            for call in (encode, jax.jit(encode)):
                same_batch(call(x), encoder.encode(states[:0], actions=True, capacities=caps))
        with pytest.raises(ValueError, match="task_ids are required for a table of several instances"):
            ej.encode(encoder, put(halves(states[:1]), dev), actions=True, capacities=dict(caps, graphs=1))


def test_encodings_refuse_actions_they_cannot_take():
    table, states, ids = rows_of("table")
    x = jnp.asarray(halves(states))
    encoder = encoding.FlatRelationEncoder(table)
    plain = encoding.FlatRelationEncoder(table, include_actions=False)
    caps = {"graphs": len(states), "entities": 400, "args": 4000}
    with pytest.raises(ValueError, match="the schema has no action relations"):
        ej.encode(plain, x, ids, actions=True, capacities=caps)
    with pytest.raises(ValueError, match="drop_noops needs actions=True"):
        ej.encode(encoder, x, ids, drop_noops=True)
    with pytest.raises(ValueError, match="capacities are required under jax.jit"):
        jax.jit(lambda s: ej.encode(encoder, s, ids, actions=True))(x)
    with pytest.raises(ValueError, match="successors capacity must be an int"):
        ej.encode(encoder, x, ids, actions=True, capacities={**caps, "successors": -1})
    with pytest.raises(ValueError, match="unknown key 'successors'"):
        ej.encode(encoder, x, ids, capacities={**caps, "successors": 5})
    rows = rj.expand_flat(table, x, ids, capacity=200, rows=False)
    for actions in (3, "all", (rows.schema, rows.binding), dict(schema=rows.schema)):
        with pytest.raises(ValueError, match="actions must be True or the rows of an expansion"):
            ej.encode(encoder, x, ids, actions=actions, capacities=caps)
    for change, match in ((dict(offsets=rows.offsets[1:]), "one per state and one more"),
                          (dict(binding=rows.binding[:, :0]), "label width"),
                          (dict(binding=rows.binding[1:]), "'actions.binding' must be"),
                          (dict(parent=rows.parent[1:]), "one per expansion row"),
                          (dict(schema=rows.schema.astype(jnp.float32)), "must be integers"),
                          (dict(schema=None), "must be an array")):
        with pytest.raises(ValueError, match=match):
            ej.encode(encoder, x, ids, actions=rows._replace(**change), capacities=caps)


# ------------------------------------------------------------------------------------------------ observations


def words(x):
    return np.ascontiguousarray(rj.as_words(np.asarray(x)))


def observed(encoder, table, obs, batch, rows, drop, witness=False, env_rows=None, local=None):
    """An observation's batch and expansion rows against the host's of the same states."""
    states, ids = words(obs.states), np.ascontiguousarray(np.asarray(obs.task_ids))
    if env_rows is not None:
        states, ids = np.ascontiguousarray(states[env_rows][:, : table.words]), local
    want = rl.expand(table, states, ids, hashes=True, noops=True, drop_noops=drop, witness_pruning=witness)
    assert_same(batch, encoder.encode(states, ids, actions=want))
    total, n = int(want.total), len(states)
    np.testing.assert_array_equal(np.asarray(rows.offsets)[: n + 1], want.offsets)
    assert (np.asarray(rows.offsets)[n:] == total).all() and int(rows.status[0]) == 0
    for name in ("parent", "schema", "binding", "noop"):
        np.testing.assert_array_equal(getattr(rows, name)[:total], getattr(want, name), err_msg=name)
    np.testing.assert_array_equal(rows.succ_hash[:total], digests(want.succ_hash))
    assert (rows.index is None) == (not drop)
    if drop:
        np.testing.assert_array_equal(rows.index[:total], want.index)
    return want


@pytest.fixture(scope="module")
def gripper(sets):  # noqa: F811
    return rl.TaskTable(sets["gripper"][:3])


OBS_CAPS = dict(entities=4000, args=16000, targets=2000)


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize("witness", [False, True])
def test_observed_actions_are_the_expansion_of_the_states(gripper, dev, drop, witness):
    encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
    env = rj.Env(gripper, device=dev, max_steps=3, observation=encoder, obs_capacities=OBS_CAPS, obs_actions=True,
                 obs_drop_noops=drop, witness_pruning=witness)
    state, obs = env.reset(jax.random.key(0), 6)
    step = jax.jit(env.step)
    for t in range(5):
        observed(encoder, gripper, obs, obs.encoding, obs.actions, drop, witness)
        assert obs.action_visited is None
        with no_host_waits(dev == "cuda" and t > 1):  # the first two steps set the compiled function up
            state, obs, *_, info = step(jax.random.key(t), state)
    assert not info["final_obs"].sizes["overflow"]


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize("name", ["cs-drone", "cs-counters"])
def test_a_numeric_environment_observes_its_actions(dev, drop, name):
    """The observation of an environment over a numeric table has the numeric values and the expansion rows of the
    states, the numeric words of which the expansion keeps; the step of a numeric table waits for the device."""
    table = rl.TaskTable([mymyr.Task.from_text(str(NUMERIC / f"{name}.txt"))])
    encoder = encoding.FlatRelationEncoder(table, targets=("action",), goal_derivations=())
    caps = dict(OBS_CAPS, numeric=1000)
    env = rj.Env(table, device=dev, max_steps=3, observation=encoder, obs_capacities=caps, obs_actions=True,
                 obs_drop_noops=drop)
    state, obs = env.reset(jax.random.key(0), 5)
    step = jax.jit(env.step)
    for t in range(4):
        observed(encoder, table, obs, obs.encoding, obs.actions, drop)
        assert obs.encoding.numeric_values.shape == (caps["numeric"],)
        state, obs, *_, info = step(jax.random.key(t), state)
    assert not info["final_obs"].sizes["overflow"]


@pytest.mark.parametrize("dev", devices())
def test_exact_observed_actions(gripper, dev):
    encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
    env = rj.Env(gripper, device=dev, max_steps=3, observation=encoder, obs_actions=True, track_visited=True)
    state, obs = env.reset(jax.random.key(0), 5)
    for t in range(3):
        want = observed(encoder, gripper, obs, obs.encoding, obs.actions, False)
        assert obs.actions.parent.shape[0] == int(want.total)
        assert obs.action_visited.shape == obs.encoding.target_entity.shape
        state, obs, *_ = env.step(jax.random.key(t), state)


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("drop", [False, True])
def test_observed_actions_of_a_definition(gripper, dev, drop):
    """The observation of a definition passes the expansion rows and the providers' arrays in one call."""
    encoder, previous = definition_of(gripper, targets=("action",))
    env = rj.Env(gripper, device=dev, max_steps=3, observation=encoder, obs_capacities=OBS_CAPS, obs_actions=True,
                 obs_drop_noops=drop, obs_inputs={previous: rl.PreviousObservation()}, track_visited=True)
    state, obs = env.reset(jax.random.key(0), 6)
    step = jax.jit(env.step)
    for t in range(5):
        ids = np.ascontiguousarray(np.asarray(obs.task_ids))
        want = rl.expand(gripper, words(obs.states), ids, hashes=True, noops=True, drop_noops=drop)
        got = encoder.encode(words(obs.states), ids, actions=want, inputs={"previous": words(obs.inputs["previous"])},
                             capacities={"graphs": 6, **OBS_CAPS})
        same_batch(obs.encoding, got)
        same_labels(obs.actions, want, encoder, OBS_CAPS["entities"])
        row, known = np.asarray(encoding.action_rows(obs.encoding, obs.actions)), words(state.visited)
        for slot in range(got.sizes["targets"]):
            r = row[slot]
            assert obs.action_visited[slot] == (want.succ_hash[r] in known[int(want.parent[r])])
        with no_host_waits(dev == "cuda" and t > 1):
            state, obs, *_ = step(jax.random.key(t), state)


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("drop", [False, True])
def test_observed_actions_over_a_suite(sets, dev, exact, drop):  # noqa: F811
    suite = rl.TaskSuite([rl.TaskTable(sets["gripper"][:2]), rl.TaskTable(sets["blocks"][:2])])
    encoders = [encoding.FlatRelationEncoder(t, targets=("action",)) for t in suite.tables]
    env = rj.Env(suite, device=dev, max_steps=4, observation=encoders, obs_actions=True, obs_drop_noops=drop,
                 obs_capacities=None if exact else OBS_CAPS, track_visited=True)
    state, obs = env.reset(jax.random.key(0), jnp.asarray([0, 3, 1, 2, 0, 3], jnp.int32))
    step = env.step if exact else jax.jit(env.step)
    for t in range(2 if exact else 4):
        ids = np.asarray(obs.task_ids)
        domain, local = np.asarray(suite.domain_of)[ids], np.asarray(suite.local_ids, np.int32)[ids]
        for d, table in enumerate(suite.tables):
            mine = np.flatnonzero(domain == d)
            want = observed(encoders[d], table, obs, obs.encoding.batches[d], obs.actions[d], drop, env_rows=mine,
                            local=np.ascontiguousarray(local[mine]))
            assert obs.actions[d].offsets.shape == (7,)
            visited = np.asarray(obs.action_visited[d])
            row = np.asarray(encoding.action_rows(obs.encoding.batches[d], obs.actions[d]))
            hashes = np.asarray(want.succ_hash)
            tables = words(state.visited)
            for slot, r in enumerate(row):
                assert visited[slot] == (r >= 0 and hashes[r] in tables[mine[int(want.parent[r])]]), (t, d, slot)
        with no_host_waits(dev == "cuda" and not exact and t > 1):
            state, obs, *_ = step(jax.random.key(t), state)


@pytest.mark.parametrize("dev", devices())
def test_visited_targets_are_those_of_the_tables(gripper, dev):
    encoder = encoding.FlatRelationEncoder(gripper, targets=("goal", "action"))
    env = rj.Env(gripper, device=dev, max_steps=12, observation=encoder, obs_capacities=OBS_CAPS, obs_actions=True,
                 track_visited=32)
    plain = rj.Env(gripper, device=dev, max_steps=12, observation=encoding.FlatRelationEncoder(
        gripper, targets=("goal",)), obs_capacities=OBS_CAPS, obs_actions=True, track_visited=32)
    state, obs = env.reset(jax.random.key(3), 6)
    step, seen = jax.jit(env.step), 0
    for t in range(10):
        want = rl.expand(gripper, words(obs.states), np.ascontiguousarray(np.asarray(obs.task_ids)), hashes=True)
        known = rl.visited_mask(words(state.visited), np.asarray(state.visited_count), want.succ_hash, want.parent)
        row = np.asarray(encoding.action_rows(obs.encoding, obs.actions))
        np.testing.assert_array_equal(obs.action_visited, np.where(row >= 0, np.asarray(known)[row], False))
        seen += int(obs.action_visited.sum())
        state, obs, *_ = step(jax.random.key(t), state)
    assert seen
    _, other = plain.reset(jax.random.key(3), 6)
    assert other.action_visited.shape == other.encoding.target_entity.shape and not other.action_visited.any()


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("options", [{}, dict(obs_drop_noops=True), dict(witness_pruning=True)], ids=str)
def test_stepping_an_observed_action_reaches_its_successor(gripper, dev, options):
    encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
    env = rj.Env(gripper, device=dev, observation=encoder, obs_capacities=OBS_CAPS, obs_actions=True, autoreset=False,
                 **options)
    state, obs = env.reset(jax.random.key(0), 4)
    state, obs, *_ = env.step(jax.random.key(1), state)

    @jax.jit
    def take(slot):
        slots = jnp.full((4,), slot, jnp.int32)
        action = encoding.action_of_target(obs.encoding, slots)
        rows = encoding.action_rows(obs.encoding, obs.actions)
        wanted = rl.segment_take(rows, obs.encoding.target_offsets, slots, fill=-1)
        _, _, *_, info = env.step(jax.random.key(0), state, action)
        return action, wanted, info["invalid"], info["final_states"], info["schema"]

    most = int(np.diff(np.asarray(obs.encoding.target_offsets)[:5]).max())
    assert most > 1
    for slot in range(most):
        action, row, invalid, final, schema = map(np.asarray, take(slot))
        for g in range(4):
            if action[g] < 0:
                assert row[g] == -1
                continue
            assert not invalid[g]
            assert mymyr.hash_rows(words(final[g : g + 1]))[0] == rj.as_words(obs.actions.succ_hash[row[g]])[0]
            assert schema[g] == int(obs.actions.schema[row[g]])


@pytest.mark.parametrize("dev", devices())
def test_a_scanned_rollout_with_a_masked_policy_over_the_targets(gripper, dev):
    """Observe, encode, score, sample and step in one compiled loop of 64 steps, whose policy avoids visited states."""
    encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
    env = rj.Env(gripper, device=dev, max_steps=16, observation=encoder, obs_capacities=OBS_CAPS, obs_actions=True,
                 track_visited=True)
    key = jax.random.key(7)
    weight = jnp.asarray(np.linspace(-1, 1, len(gripper.schema_names)), jnp.float32)

    def body(carry, _):
        state, obs = carry
        batch = obs.encoding
        row = encoding.action_rows(batch, obs.actions)
        score = jnp.where(row >= 0, weight[obs.actions.schema[jnp.maximum(row, 0)]], 0) - 4.0 * obs.action_visited
        slot = rl.segment_sample(score, batch.target_offsets, seed=key, env_ids=state.env_ids, draws=state.draws)
        log_p = rl.segment_take(rl.segment_log_softmax(score, batch.target_offsets), batch.target_offsets, slot)
        state, obs, reward, *_, info = env.step(key, state, encoding.action_of_target(batch, slot))
        return (state, obs), (reward, log_p, info["invalid"], batch.overflow, info["revisited"])

    rollout = jax.jit(lambda carry: jax.lax.scan(body, carry, None, length=64))
    start = env.reset(key, 8)
    (state, _), (reward, log_p, invalid, overflow, revisited) = settled(rollout, start, when=dev == "cuda")
    assert not np.asarray(overflow).any() and not np.asarray(invalid).any()
    assert np.isfinite(np.asarray(log_p)).all() and (np.asarray(log_p) <= 0).all()
    assert int(state.steps.max()) <= 16


@pytest.mark.parametrize("dev", devices())
def test_a_loss_over_a_scanned_rollout_has_the_gradient_of_its_observations(gripper, dev):
    """Differentiated through the loop that acts, encodes and steps, a loss of the policy's log-probabilities has the
    gradient of the same loss over the observations and actions that the loop collected."""
    encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
    env = rj.Env(gripper, device=dev, max_steps=8, observation=encoder, obs_capacities=OBS_CAPS, obs_actions=True)
    key, steps = jax.random.key(2), 6

    def log_probs(weight, obs):
        row = encoding.action_rows(obs.encoding, obs.actions)
        score = jnp.where(row >= 0, weight[obs.actions.schema[jnp.maximum(row, 0)]], 0)
        return score, rl.segment_log_softmax(score, obs.encoding.target_offsets)

    def collected(weight, carry):
        def body(carry, _):
            state, obs = carry
            score, log_p = log_probs(weight, obs)
            offsets = obs.encoding.target_offsets
            slot = rl.segment_sample(score, offsets, seed=key, env_ids=state.env_ids, draws=state.draws)
            state, after, *_ = env.step(key, state, encoding.action_of_target(obs.encoding, slot))
            return (state, after), (rl.segment_take(log_p, offsets, slot), obs, slot)

        _, (chosen, observed, slots) = jax.lax.scan(body, carry, None, length=steps)
        return (chosen * factor).sum(), (observed, slots)

    def replayed(weight, observed, slots):
        def one(obs, slot):
            return rl.segment_take(log_probs(weight, obs)[1], obs.encoding.target_offsets, slot)

        return (jax.lax.map(lambda x: one(*x), (observed, slots)) * factor).sum()

    factor = jnp.asarray(np.linspace(-1, 1, 4 * steps).reshape(steps, 4), jnp.float32)
    weight = jnp.asarray(np.linspace(-1, 1, len(gripper.schema_names)), jnp.float32)
    grad, (observed, slots) = jax.jit(jax.grad(collected, has_aux=True))(weight, env.reset(key, 4))
    assert np.asarray(grad).any()
    np.testing.assert_allclose(grad, jax.jit(jax.grad(replayed))(weight, observed, slots), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dev", devices())
def test_a_search_with_a_prior_over_the_observed_actions(gripper, dev):
    """mctx's prior scores the action targets of a node's observation: the same search as with the scores of the
    actions' labels from an expansion."""
    mctx = pytest.importorskip("mctx")
    encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
    slots, key = 12, jax.random.key(0)
    weight = jnp.asarray(np.linspace(-1, 1, len(gripper.schema_names)), jnp.float32)
    plain = rj.Env(gripper, device=dev, autoreset=False)
    env = rj.Env(gripper, device=dev, autoreset=False, observation=encoder, obs_capacities=OBS_CAPS, obs_actions=True)
    value = rj.goal_count_value(gripper)

    def observed(params, obs):
        row = encoding.action_rows(obs.encoding, obs.actions)
        score = jnp.where(row >= 0, params[obs.actions.schema[jnp.maximum(row, 0)]], 0)
        first = obs.encoding.target_offsets[:-1, None]
        target = encoding.target_of_action(obs.encoding, jnp.broadcast_to(jnp.arange(slots), (first.shape[0], slots)))
        return jnp.where(target >= 0, score[first + jnp.maximum(target, 0)], -1e9)

    def expanded(params, obs):
        rows = plain.expand(obs.states, slots, obs.task_ids, capacity=200)
        return jnp.where(rows.mask, params[rows.schema], -1e9)

    def search(env, prior):
        state, _ = env.reset(None, jnp.arange(6, dtype=jnp.int32) % 3)
        recurrent = rj.mctx_recurrent_fn(env, value, prior, num_actions=slots)

        def run(state):
            root, invalid = rj.mctx_root(env, state, value, weight, prior, num_actions=slots)
            return mctx.muzero_policy(weight, key, root, recurrent, num_simulations=8, invalid_actions=invalid)

        out = jax.jit(run)(state)
        return np.asarray(out.action), np.asarray(out.action_weights), np.asarray(out.search_tree.children_prior_logits)

    for a, b in zip(search(env, observed), search(plain, expanded), strict=True):
        np.testing.assert_array_equal(a, b)


def test_cpu_and_cuda_observed_actions_are_equal(gripper):
    if "cuda" not in devices():
        pytest.skip("no visible CUDA device for JAX")
    encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
    out = []
    for dev in ("cpu", "cuda"):
        env = rj.Env(gripper, device=dev, max_steps=3, observation=encoder, obs_actions=True, obs_drop_noops=True,
                     obs_capacities=OBS_CAPS, track_visited=True)
        state, obs = env.reset(jax.random.key(6), 10)
        leaves = []
        for t in range(4):
            leaves += [np.asarray(x) for x in jax.tree_util.tree_leaves(obs)]
            state, obs, *_ = jax.jit(env.step)(jax.random.key(t), state)
        out.append(leaves)
    for a, b in zip(*out, strict=True):
        np.testing.assert_array_equal(a, b)


def test_environments_refuse_actions_they_cannot_observe(gripper):
    encoder = encoding.FlatRelationEncoder(gripper)
    make = functools.partial(rj.Env, gripper, device="cpu")
    with pytest.raises(ValueError, match="reads the actions"):
        make(observation=encoding.FlatRelationEncoder(gripper, include_actions=False), obs_actions=True)
    with pytest.raises(ValueError, match="not the index order"):
        make(observation=encoder, obs_actions=True, canonical_order=False)
    with pytest.raises(ValueError, match="obs_drop_noops needs obs_actions"):
        make(observation=encoder, obs_drop_noops=True)
    with pytest.raises(ValueError, match="bounds the expansion"):
        make(observation=encoder, obs_capacities={**OBS_CAPS, "successors": 9})
    with pytest.raises(ValueError, match="need an observation encoder"):
        make(obs_actions=True)
    env = make(observation=encoder, obs_actions=True, obs_capacities={**OBS_CAPS, "successors": 1})
    _, obs = env.reset(jax.random.key(0), 3)
    assert obs.encoding.sizes["capacity_overflow"] and int(obs.actions.status[0]) == 1


SECOND_BACKEND = """
import sys
import numpy as np
import jax
sys.path.insert(0, sys.argv[1])
from conftest import text_task, walk
from mymyr import encoding, rl
import mymyr.encoding.jax as ej
import mymyr.rl.jax as rj

assert jax.default_backend() == "cpu"
table = rl.TaskTable([text_task("gripper__prob05")])
rows = np.ascontiguousarray(np.asarray(table.tasks[0].encode(walk(table.tasks[0], steps=6)))).view(np.uint32)
encoder = encoding.FlatRelationEncoder(table, targets=("action",))
caps = dict(graphs=len(rows), entities=1000, args=4000, targets=800)
out = []
for device in (jax.devices("gpu")[0], jax.devices("cpu")[0]):
    states = jax.device_put(rows, device)
    flat = jax.jit(lambda s: rj.expand_flat(table, s, capacity=300))(states)
    batch = jax.jit(lambda s: ej.encode(encoder, s, actions=True, capacities=caps))(states)
    assert flat.offsets.devices() == batch.entity_ref.devices() == {device}
    out.append([np.asarray(a) for a in jax.tree_util.tree_leaves((flat, batch))])
assert all(np.array_equal(a, b) for a, b in zip(*out, strict=True))
print("ok")
"""


def test_a_cuda_backend_that_is_not_the_default_one_has_the_targets():
    import os

    from python_children import run_code

    if "cuda" not in devices():
        pytest.skip("no visible CUDA device for JAX")
    run = run_code(SECOND_BACKEND, str(ROOT / "tests/python"), env=dict(os.environ, JAX_PLATFORMS="cpu,cuda"),
                   timeout=None, capture_output=True, check=False)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    assert run.stdout.strip().endswith("ok")


COMMAND_BUFFERS = """
import sys
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, sys.argv[1])
from conftest import text_task, walk
from mymyr import cuda, encoding, rl
import mymyr.encoding.jax as ej
import mymyr.rl.jax as rj
from mymyr.rl.jax import _expand

table = rl.TaskTable([text_task("gripper__prob05")])
rows = np.ascontiguousarray(np.asarray(table.tasks[0].encode(walk(table.tasks[0], steps=30, walks=4)))).view(np.uint32)
steps = rows[:96].reshape(3, 32, -1)
encoder = encoding.FlatRelationEncoder(table, targets=("goal", "action"))
caps = dict(graphs=32, entities=4000, args=16000, targets=3000)
leaves = jax.tree_util.tree_leaves


def results(device):
    env = rj.Env(table, device=device, max_steps=7, observation=encoder, obs_actions=True, obs_drop_noops=True,
                 obs_capacities=caps, track_visited=True)

    @jax.jit
    def expansions(xs):
        return jax.lax.scan(lambda c, x: (c, rj.expand_flat(table, x, capacity=1500, hashes=True, noops=True,
                                                            device=device)), 0, xs)[1]

    @jax.jit
    def encodings(xs):
        return jax.lax.scan(lambda c, x: (c, ej.encode(encoder, x, actions=True, capacities=caps)), 0, xs)[1]

    @jax.jit
    def rollout(carry):
        def body(carry, _):
            state, obs = carry
            score = jnp.where(obs.action_visited, -5.0, 0.0)
            slot = rl.segment_sample(score, obs.encoding.target_offsets, seed=9, env_ids=state.env_ids,
                                     draws=state.draws)
            state, obs, reward, *_ = env.step(9, state, encoding.action_of_target(obs.encoding, slot))
            return (state, obs), (obs, reward)
        return jax.lax.scan(body, carry, None, length=5)

    with jax.default_device(device):
        xs, start = jax.device_put(steps, device), env.reset(9, 32)
        out = None
        for turn in range(4):  # traced into command buffers, then replayed
            if turn == 3 and device.platform != "cpu":
                with cuda.sync_debug_mode("error"):
                    out = expansions(xs), encodings(xs), rollout(start)
            else:
                out = expansions(xs), encodings(xs), rollout(start)
        jax.block_until_ready(out)
    # (the state's cached counts and views are the device's own)
    (state, obs), kept = out[2]
    return [np.asarray(x) for x in leaves((out[:2], obs, kept, state.states, state.steps, state.visited))]


host, device = results(jax.devices("cpu")[0]), results(jax.devices("gpu")[0])
assert len(host) == len(device) > 40
for k, (a, b) in enumerate(zip(host, device)):
    assert np.array_equal(a, b), k
x = _expand._expander(table)
print("captured", x.captured_calls, "of", x.cuda_calls)
assert bool(x.captured_calls) == (sys.argv[2] == "on")
print("ok")
"""


@pytest.mark.parametrize("mode", ["on", "off"])
def test_command_buffers_hold_the_expansions(mode):
    """Traced into XLA's command buffers and run without them, the expansions, the encodings of their rows and a loop
    of steps with observed actions give the CPU's arrays, and the replays wait for nothing."""
    import os

    from python_children import run_code

    if "cuda" not in devices():
        pytest.skip("no visible CUDA device for JAX")
    flags = ("--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL,WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1"
             if mode == "on" else "--xla_gpu_enable_command_buffer=")
    env = dict(os.environ, XLA_FLAGS=f"{os.environ.get('XLA_FLAGS', '')} {flags}".strip())
    run = run_code(COMMAND_BUFFERS, str(ROOT / "tests/python"), mode, env=env, timeout=None, capture_output=True,
                   check=False)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    assert run.stdout.strip().endswith("ok")
