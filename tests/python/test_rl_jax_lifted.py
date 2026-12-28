"""mymyr.rl.match_first and her_relabel_lifted of JAX arrays (mymyr.rl.jax): the XLA FFI targets mymyr_match_first and
mymyr_her_relabel_lifted give the arrays of the NumPy calls bit for bit on the CPU and (with a visible GPU) on CUDA,
eagerly, under jit, jax.vmap and lax.scan and in command buffers, and after the warm-up no call waits for the device.
The results are also checked against Task.bindings and the pure-Python relabelling of her_lifted_reference.py.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_jax_lifted.py
"""

import gc
import os
import weakref

import numpy as np
import pytest

import mymyr
from mymyr import rl
from conftest import ROOT, no_host_waits, text_task, walk

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from mymyr._core import _rl_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.rl.jax as rj  # noqa: E402
from mymyr.rl.jax import _lifted  # noqa: E402
from test_encoding_jax import PLATFORMS, halves, put, x64  # noqa: E402
from test_rl_her_lifted import (assert_match_oracle, assert_refine, match_literal_case, match_rows,  # noqa: E402
                                needs_frontend, toggle_window)
from test_rl_ops import trajectory  # noqa: E402

NAMES = ("blocks__probBLOCKS-8-0", "gripper__prob05", "philosophers__p03-phil4", "logistics00__probLOGISTICS-6-1")
REWARDS = dict(step_reward=-0.25, goal_reward=2.0)


def on(platform):
    if platform not in PLATFORMS:
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES) or a mymyr without the CUDA backend")


def moved(value, platform):
    """NumPy arguments as JAX arrays of the platform, words as halves."""
    if value is None:
        return None
    return put(halves(value) if value.dtype == np.uint64 else value, platform)


def as_host(result):
    """A result of a JAX call with the dtypes of the NumPy call: the halves as words and the status as int64."""
    out = []
    for name, x in zip(result._fields, result):
        x = np.asarray(x)
        if name == "status":
            assert x.dtype == np.int32
            x = x.astype(np.int64)
        elif x.dtype == np.uint32:
            x = np.ascontiguousarray(x).view(np.uint64)
        out.append(x)
    return type(result)(*out)


def same(host, traced):
    for name, want, got in zip(host._fields, host, as_host(traced)):
        assert got.dtype == np.asarray(want).dtype, name
        np.testing.assert_array_equal(got, want, err_msg=name)


def taken(tree, k):
    return jax.tree.map(lambda x: x[k], tree)


class Rows:
    """Rows of walked states of several instances of several domains, with their templates."""

    def __init__(self):
        self.tasks = [text_task(name) for name in NAMES]
        self.states = [(g, s) for g, task in enumerate(self.tasks) for s in walk(task, steps=15, walks=1, seed=g)]
        self.source, self.rows, self.ids, self.derived = match_rows(self.tasks, self.states)
        self.templates = rl.lifted_goal_templates(self.source)


@pytest.fixture(scope="module")
def rows():
    return Rows()


# ------------------------------------------------------------------------------------------------ matching


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
@pytest.mark.parametrize("first", [False, True])
def test_match_first_equals_numpy_and_the_bindings(platform, first, rows):
    on(platform)
    t = rows.templates
    want = rl.match_first(rows.rows, rows.ids, t, first=first, derived=rows.derived)
    assert want.count.max() >= (1 if first else 2) and len(set(rows.ids.tolist())) == len(NAMES)
    states, ids, derived = (moved(x, platform) for x in (rows.rows, rows.ids, rows.derived))
    got = rl.match_first(states, ids, t, first=first, derived=derived)
    same(want, got)
    assert got.count.devices() == states.devices()
    assert_match_oracle(rows.tasks, rows.states, t, as_host(got), first=first)

    call = jax.jit(lambda s, i, d: rl.match_first(s, i, t, first=first, derived=d))
    same(want, call(states, ids, derived))
    with no_host_waits(platform == "cuda"):
        out = call(states, ids, derived)
        eager = rj.match_first(states, ids, t, first=first, derived=derived)
    same(want, out)
    same(want, eager)

    # the rows the other way round, one batch after the other
    other = rl.match_first(rows.rows[::-1].copy(), rows.ids[::-1].copy(), t, first=first,
                           derived=rows.derived[::-1].copy())
    stacked = [jnp.stack((x, x[::-1])) for x in (states, ids, derived)]
    mapped = jax.vmap(call)(*stacked)
    _, scanned = jax.lax.scan(lambda carry, x: (carry, call(*x)), 0, tuple(stacked))
    for batches in (mapped, scanned):
        same(want, taken(batches, 0))
        same(other, taken(batches, 1))
    gradient = jax.grad(lambda w: w * call(states, ids, derived).count.sum())(1.0)
    assert float(gradient) == want.count.sum()


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
@pytest.mark.parametrize("first", [False, True])
def test_match_first_capacities_budgets_bad_ids_and_empty_batches(platform, first, rows):
    on(platform)
    t = rows.templates
    states, ids, derived = (moved(x, platform) for x in (rows.rows, rows.ids, rows.derived))
    bad = rows.ids.copy()
    bad[::5], bad[1::7] = -1, len(NAMES)
    cases = [dict(max_steps=0), dict(max_steps=3), dict(max_steps=None)]
    if not first:
        cases += [dict(capacity=0), dict(capacity=1), dict(capacity=t.capacity + 3)]
    seen = 0
    for options in cases:
        for given in (rows.ids, bad):
            want = rl.match_first(rows.rows, given, t, first=first, derived=rows.derived, **options)
            seen |= int(want.status)
            same(want, rl.match_first(states, moved(given, platform), t, first=first, derived=derived, **options))
    assert seen == (4 | 8 if first else 1 | 4 | 8)
    want = rl.match_first(rows.rows[:0], rows.ids[:0], t, first=first, derived=rows.derived[:0])
    got = rl.match_first(states[:0], ids[:0], t, first=first, derived=derived[:0])
    same(want, got)
    assert got.count.shape == (0,) and int(got.status) == 0
    # templates of an instance without any, and of no instance at all
    none = rl.GoalTemplates.from_conditions(rows.source, [[] for _ in NAMES])
    want = rl.match_first(rows.rows, rows.ids, none, first=first)
    same(want, rl.match_first(states, ids, none, first=first))
    assert not want.found.any() and not want.count.any()


@needs_frontend
@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_match_first_literal_kinds_and_tables_of_one_instance(platform):
    on(platform)
    tasks, states, rows, ids, derived, t = match_literal_case()
    x, d = moved(rows, platform), moved(derived, platform)
    for first in (False, True):
        want = rl.match_first(rows, None, t, first=first, derived=derived)
        got = rl.match_first(x, None, t, first=first, derived=d)
        same(want, got)
        assert_match_oracle(tasks, states, t, as_host(got), first=first)
        same(want, rl.match_first(x, moved(ids, platform), t, first=first, derived=d))


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_threads_give_the_same_arrays(platform, rows):
    on(platform)
    t = rows.templates
    states, ids, derived = (moved(x, platform) for x in (rows.rows, rows.ids, rows.derived))
    want = rl.match_first(rows.rows, rows.ids, t, derived=rows.derived)
    for threads in (0, 1, 3):
        same(want, rj.match_first(states, ids, t, derived=derived, threads=threads))
    task, t, prev, reached, done, _, _ = toggle_window()
    host = rl.her_relabel_lifted(reached, done, None, t, prev_states=prev, max_segments=8)
    for threads in (0, 3):
        same(host, rj.her_relabel_lifted(moved(reached, platform), moved(done, platform), None, t,
                                         prev_states=moved(prev, platform), max_segments=8, threads=threads))


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_words_under_x64_and_arrays_in_host_memory(platform, rows):
    on(platform)
    t = rows.templates
    want = rl.match_first(rows.rows, rows.ids, t, derived=rows.derived)
    with x64(True):
        states = put(rows.rows, platform)
        assert states.dtype == jnp.uint64
        ids = put(rows.ids.astype(np.int64), platform)
        got = rj.match_first(states, ids, t, derived=put(rows.derived, platform))
        same(want, got)
        assert got.binding.dtype == jnp.int32 and got.status.dtype == jnp.int32
    with jax.default_device(jax.devices("gpu" if platform == "cuda" else "cpu")[0]):
        same(want, rj.match_first(rows.rows, rows.ids, t, derived=rows.derived))


# ------------------------------------------------------------------------------------------------ relabelling


class Window:
    """Trajectory windows of several instances: a column per environment, its instance in `ids` [N], with episodes of at
    most `length` steps."""

    def __init__(self, names=NAMES, envs=3, steps=29, length=9, seed=13):
        self.tasks = [text_task(name) for name in names]
        suite = rl.TaskSuite.group(self.tasks)
        self.templates = rl.lifted_goal_templates(suite)
        reached, prev, done, self.previous, self.states, ids = [], [], [], [], [], []
        words = []
        for g, task in enumerate(self.tasks):
            p, r, d = trajectory(task, n=envs, steps=steps, seed=seed + g, max_steps=length)
            for rows, decoded in ((p, self.previous), (r, self.states)):
                states = task.decode(rows.reshape(steps * envs, -1))
                decoded.append([states[q * envs:(q + 1) * envs] for q in range(steps)])
                _, padded, _, derived = match_rows(self.tasks, [(g, s) for s in states])
                words.append((padded.reshape(steps, envs, -1), derived.reshape(steps, envs, -1)))
            done.append(d)
            ids += [g] * envs
        self.prev = np.ascontiguousarray(np.concatenate([w for w, _ in words[0::2]], axis=1))
        self.reached = np.ascontiguousarray(np.concatenate([w for w, _ in words[1::2]], axis=1))
        self.prev_derived = np.ascontiguousarray(np.concatenate([d for _, d in words[0::2]], axis=1))
        self.derived = np.ascontiguousarray(np.concatenate([d for _, d in words[1::2]], axis=1))
        self.done = np.concatenate(done, axis=1)
        self.ids = np.asarray(ids, np.int32)
        self.previous = [sum((part[q] for part in self.previous), []) for q in range(steps)]
        self.states = [sum((part[q] for part in self.states), []) for q in range(steps)]

    def given(self, platform):
        return (moved(self.reached, platform), moved(self.done, platform), moved(self.ids, platform),
                dict(prev_states=moved(self.prev, platform), derived=moved(self.derived, platform),
                     prev_derived=moved(self.prev_derived, platform)))

    def host(self, ids=None, **options):
        return rl.her_relabel_lifted(self.reached, self.done, self.ids if ids is None else ids, self.templates,
                                     prev_states=self.prev, derived=self.derived, prev_derived=self.prev_derived,
                                     **options)


@pytest.fixture(scope="module")
def window():
    return Window()


def segments_per_episode(done, result):
    """The most segments of one episode of the window."""
    most = 0
    for env in range(done.shape[1]):
        episode = np.concatenate(([0], np.cumsum(done[:-1, env])))
        inside = episode[result.seg_start[env][result.seg_valid[env]]]
        most = max([most, *np.bincount(inside).tolist()])
    return most


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_relabel_equals_numpy_and_the_reference(platform, window):
    on(platform)
    t = window.templates
    options = dict(max_segments=window.done.shape[0], **REWARDS)
    want = window.host(**options)
    assert segments_per_episode(window.done, want) > 1
    reached, done, ids, kwargs = window.given(platform)
    got = rl.her_relabel_lifted(reached, done, ids, t, **kwargs, **options)
    same(want, got)
    assert got.goal_pos.devices() == reached.devices() and got.goal_pos.dtype == jnp.uint32
    assert_refine(window.tasks, window.previous, window.states, window.done, window.ids, t, as_host(got))

    call = jax.jit(lambda x, d, i, k: rl.her_relabel_lifted(x, d, i, t, **k, **options))
    same(want, call(reached, done, ids, kwargs))
    with no_host_waits(platform == "cuda"):
        out = call(reached, done, ids, kwargs)
        eager = rj.her_relabel_lifted(reached, done, ids, t, **kwargs, **options)
    same(want, out)
    same(want, eager)

    # two windows: the second with the episodes cut at other steps
    other_done = window.done.copy()
    other_done[::5] = True
    other = rl.her_relabel_lifted(window.reached, other_done, window.ids, t, prev_states=window.prev,
                                  derived=window.derived, prev_derived=window.prev_derived, **options)
    stacked = jax.tree.map(lambda x: jnp.stack((x, x)), (reached, done, ids, kwargs))
    stacked = (stacked[0], stacked[1].at[1].set(moved(other_done, platform)), *stacked[2:])
    mapped = jax.vmap(call)(*stacked)
    _, scanned = jax.lax.scan(lambda carry, x: (carry, call(*x)), 0, stacked)
    for batches in (mapped, scanned):
        same(want, taken(batches, 0))
        same(other, taken(batches, 1))
    gradient = jax.grad(lambda w: (w * call(reached, done, ids, kwargs).reward).sum())(1.0)
    assert float(gradient) == want.reward.sum()


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_relabel_caps_budgets_bad_ids_and_instances_that_change(platform, window):
    on(platform)
    t = window.templates
    reached, done, ids, kwargs = window.given(platform)
    bad = window.ids.copy()
    bad[0], bad[-1] = -1, len(window.tasks)
    seen = 0
    for options, given in [(dict(max_segments=0), window.ids), (dict(max_segments=1), window.ids),
                           (dict(max_segments=2, max_generated=3), window.ids), (dict(max_segments=4, max_generated=0),
                                                                                 window.ids),
                           (dict(max_segments=8, max_steps=2), window.ids), (dict(max_segments=8), bad)]:
        want = window.host(ids=given, **options)
        seen |= int(want.status)
        same(want, rj.her_relabel_lifted(reached, done, moved(given, platform), t, **kwargs, **options))
    assert seen == 1 | 4 | 8
    # task_ids [T, N]: the columns change their instance at an episode boundary
    cut = window.done.copy()
    cut[14] = True
    per_step = np.tile(window.ids, (len(cut), 1))
    swapped = np.concatenate((window.ids[3:6], window.ids[:3], window.ids[6:]))  # blocks and gripper
    arrays = [x.copy() for x in (window.reached, window.prev, window.derived, window.prev_derived)]
    for x in arrays:
        x[15:, :3], x[15:, 3:6] = x[15:, 3:6].copy(), x[15:, :3].copy()
    per_step[15:] = swapped
    host = dict(prev_states=arrays[1], derived=arrays[2], prev_derived=arrays[3], max_segments=32)
    want = rl.her_relabel_lifted(arrays[0], cut, per_step, t, **host)
    assert int(want.status) == 0 and want.count.sum() > 0
    got = rl.her_relabel_lifted(moved(arrays[0], platform), moved(cut, platform), moved(per_step, platform), t,
                                prev_states=moved(arrays[1], platform), derived=moved(arrays[2], platform),
                                prev_derived=moved(arrays[3], platform), max_segments=32)
    same(want, got)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_relabel_without_matches_and_empty_windows(platform, window):
    on(platform)
    reached, done, ids, kwargs = window.given(platform)
    none = rl.GoalTemplates.from_conditions(window.templates.source, [[] for _ in window.tasks])
    want = rl.her_relabel_lifted(window.reached, window.done, window.ids, none, prev_states=window.prev,
                                 max_segments=4, words=window.templates.words)
    got = rl.her_relabel_lifted(reached, done, ids, none, prev_states=kwargs["prev_states"], max_segments=4,
                                words=window.templates.words)
    same(want, got)
    assert not np.asarray(got.count).any() and (np.asarray(got.segment) == -1).all() and int(got.status) == 0
    assert got.goal_pos_derived.shape == (len(window.ids), 4, 0)
    t = window.templates
    for steps, envs in [(0, 2), (8, 0), (0, 0)]:
        host = window.reached[:steps, :envs].copy(), window.done[:steps, :envs].copy()
        options = dict(max_segments=2)
        want = rl.her_relabel_lifted(*host, window.ids[:envs], t, prev_states=window.prev[:steps, :envs].copy(),
                                     derived=window.derived[:steps, :envs].copy(),
                                     prev_derived=window.prev_derived[:steps, :envs].copy(), **options)
        got = rl.her_relabel_lifted(
            reached[:steps, :envs], done[:steps, :envs], ids[:envs], t,
            prev_states=kwargs["prev_states"][:steps, :envs], derived=kwargs["derived"][:steps, :envs],
            prev_derived=kwargs["prev_derived"][:steps, :envs], **options)
        same(want, got)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
@pytest.mark.parametrize("cap", [None, 0, 3, 20])
def test_relabel_scripted_loops_equal_the_reference(platform, cap):
    on(platform)
    task, t, prev, reached, done, previous, states = toggle_window()
    got = rj.her_relabel_lifted(moved(reached, platform), moved(done, platform), None, t,
                                prev_states=moved(prev, platform), max_segments=8, max_generated=cap, **REWARDS)
    assert_refine([task], previous, states, done, np.zeros(2, np.int32), t, as_host(got), max_generated=cap)


# ------------------------------------------------------------------------------------------------ calls and refusals


def test_refusals_are_those_of_the_host(rows):
    t = rows.templates
    states, ids, derived = (moved(x, "cpu") for x in (rows.rows, rows.ids, rows.derived))
    for call, error in [
        (lambda: rl.match_first(states, None, t, derived=derived), "task_ids are required"),
        (lambda: rl.match_first(states[0], ids, t, derived=derived), r"rows must have shape \[N, RW\]"),
        (lambda: rl.match_first(states[:, :0], ids, t, derived=derived), "narrower"),
        (lambda: rl.match_first(states, ids[:3], t, derived=derived), "task_ids"),
        (lambda: rl.match_first(states, ids, t, derived=derived[:3]), "derived"),
        (lambda: rl.match_first(states, ids, t, derived=derived, capacity=-1), "capacity"),
        (lambda: rl.match_first(states, ids, t, derived=derived, capacity=2, first=True), "capacity"),
        (lambda: rl.match_first(states, ids, t, derived=derived, max_steps=-1), "max_steps"),
        (lambda: rj.match_first(states, ids, t, derived=derived, threads=-1), "threads"),
        (lambda: rl.match_first(states, ids, t, derived=derived, status=np.array(0)), "cannot be written"),
        (lambda: rl.match_first(states, ids, t, derived=derived, pool=rl.ThreadPool(2)), "pool= is for NumPy"),
    ]:
        with pytest.raises(ValueError, match=f"^mymyr: .*{error}"):
            call()
    with pytest.raises(TypeError, match="task_ids"):
        rl.match_first(states, ids.astype(jnp.float32), t, derived=derived)
    if t.needs_derived:
        with pytest.raises(ValueError, match="^mymyr: match_first: derived words are required"):
            rl.match_first(states, ids, t)
    task, t, prev, reached, done, _, _ = toggle_window()
    x, p, d = moved(reached, "cpu"), moved(prev, "cpu"), moved(done, "cpu")
    kwargs = dict(prev_states=p, max_segments=8)
    for changed, error in [
        (dict(max_segments=-1), "max_segments"), (dict(max_generated=-1), "max_generated"),
        (dict(max_steps=-1), "max_steps"), (dict(words=0), "widths"), (dict(prev_states=None), "prev_states"),
        (dict(prev_states=p[:1]), "prev_states"), (dict(derived=p), "derived and prev_derived"),
        (dict(status=np.array(0)), "cannot be written"), (dict(pool=rl.ThreadPool(2)), "pool= is for NumPy"),
    ]:
        with pytest.raises(ValueError, match=f"^mymyr: .*{error}"):
            rl.her_relabel_lifted(x, d, None, t, **{**kwargs, **changed})
    with pytest.raises(ValueError, match="done"):
        rl.her_relabel_lifted(x, d.astype(jnp.int32), None, t, **kwargs)
    with pytest.raises(ValueError, match=r"states must have shape \[T,N,RW\]"):
        rl.her_relabel_lifted(x[0], d, None, t, **kwargs)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_compiled_calls_outlive_their_templates_which_are_not_kept(platform):
    on(platform)
    task, t, prev, reached, done, _, _ = toggle_window()
    x, p, d = moved(reached, platform), moved(prev, platform), moved(done, platform)
    want = rl.her_relabel_lifted(reached, done, None, t, prev_states=prev, max_segments=8)
    found = rl.match_first(reached[0], None, t)
    call = jax.jit(lambda x, d, p: (rl.match_first(x[0], None, t), rl.her_relabel_lifted(x, d, None, t, prev_states=p,
                                                                                         max_segments=8)))
    first = call(x, d, p)
    same(found, first[0])
    same(want, first[1])
    gone = weakref.ref(t)
    native = _lifted._registered[t].native
    assert native.cpu_calls + native.cuda_calls >= 2
    assert native.devices == ([0] if platform == "cuda" else [])
    del t, native
    gc.collect()
    out = call(x, d, p)
    same(found, out[0])
    same(want, out[1])
    del call, first, out
    jax.clear_caches()
    gc.collect()
    assert gone() is None


COMMAND_BUFFERS = """
import sys
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, sys.argv[1])
from mymyr import cuda, rl
from mymyr.rl.jax import _lifted
from test_rl_her_lifted import toggle_window

task, t, prev, reached, done, _, _ = toggle_window()
want = rl.her_relabel_lifted(reached, done, None, t, prev_states=prev, max_segments=8)
found = rl.match_first(reached.reshape(16, -1), None, t)
gpu = jax.devices("gpu")[0]
given = (reached.view(np.uint32), done, prev.view(np.uint32))
xs = jax.device_put(tuple(np.stack((a, a, a)) for a in given), gpu)


@jax.jit
def relabel(xs):
    def body(carry, x):
        states, flags, previous = x
        out = rl.her_relabel_lifted(states, flags, None, t, prev_states=previous, max_segments=8)
        rows = states.reshape(16, -1)
        return carry + out.count.sum(), (out, rl.match_first(rows, None, t))
    return jax.lax.scan(body, 0, xs)


for turn in range(4):  # traced into command buffers, then replayed
    if turn == 3:
        with cuda.sync_debug_mode("error"):
            total, out = relabel(xs)
    else:
        total, out = relabel(xs)
assert int(total) == 3 * want.count.sum()
for k in range(3):
    for a, b in zip(want, out[0]):
        b = np.asarray(b[k])
        assert np.array_equal(a, b.view(np.uint64) if b.dtype == np.uint32 else b)
    for a, b in zip(found, out[1]):
        assert np.array_equal(a, np.asarray(b[k]))
native = _lifted._registered[t].native
print("captured", native.captured_calls, "of", native.cuda_calls)
assert bool(native.captured_calls) == (sys.argv[2] == "on")
if sys.argv[2] == "on":  # the replays enqueue nothing themselves
    assert native.captured_calls <= 2 * 2 * 4
print("ok")
"""


@pytest.mark.parametrize("mode", ["on", "off"])
def test_command_buffers_hold_the_templates(mode):
    """Traced into XLA's command buffers and run without them, a scan over matching and relabelling gives the host's
    arrays, and the replays wait for nothing."""
    from python_children import run_code

    on("cuda")
    flags = ("--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL,WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1"
             if mode == "on" else "--xla_gpu_enable_command_buffer=")
    env = dict(os.environ, XLA_FLAGS=f"{os.environ.get('XLA_FLAGS', '')} {flags}".strip())
    run = run_code(COMMAND_BUFFERS, str(ROOT / "tests/python"), mode, env=env, timeout=None, capture_output=True,
                   check=False)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    assert run.stdout.strip().endswith("ok") and "retained" not in run.stderr
