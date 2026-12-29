"""mymyr.rl.jax.BatchSearch: on the CPU and on CUDA, eager and compiled, the searches, arrays, results and plans of
mymyr.rl.BatchSearch, step for step; arrays that the loops update in place; steps and results without a wait for the
device; observations that do not fit, searches inside a training step and the tables whose expansion needs the host.
The CUDA cases skip without a device."""

import functools
import gc
import os
import re
import subprocess
import time

import numpy as np
import pytest

from mymyr import encoding, rl
from conftest import no_host_waits
from test_rl_batch_search import (blocks_table, gains_encoder, load, padded_by_a_larger_instance, past_int32,
                                  task_from_strings)
import numeric_levels_task

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from mymyr._core import _rl_jax, _rl_search_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.rl.jax as rj  # noqa: E402

DEVICES = ["cpu", "cuda"]
STEP_WORDS = slice(11, 14)  # batch_take, batch_begin and fail_next of a search's control words (rl::batch_search)
RESULT = ("status", "expanded", "generated", "evaluations", "reopened", "states", "goal_node", "_reason")


def device_of(name):
    if name == "cpu":
        return jax.devices("cpu")[0]
    try:
        found = jax.devices("gpu")
    except RuntimeError:
        pytest.skip("no visible CUDA device for JAX (set CUDA_VISIBLE_DEVICES and JAX_PLATFORMS)")
    mc = pytest.importorskip("mymyr.cuda", reason="mymyr was built without the CUDA backend", exc_type=ImportError)
    if not mc.available():
        pytest.skip("mymyr sees no CUDA device")
    return found[0]


def mixed(batch):
    """A value in [0, 2^24) per state of the batch (scores 'state') or per successor row, from the state, the schema and
    the binding: many ties once reduced, and nothing to do with the distance to a goal; and which rows a search
    reads."""
    u = jnp.uint32
    states = batch.states
    factors = jnp.arange(1, states.shape[1] + 1, dtype=u) * u(0x9E3779B1)
    h = (states * factors).sum(1, dtype=u)
    if batch.scores == "state":
        live = jnp.arange(len(states)) < batch.count
    else:
        actions = batch.actions
        binding = actions.binding.astype(u) + u(2)
        positions = jnp.arange(1, binding.shape[1] + 1, dtype=u) * u(0x85EBCA6B)
        parent = jnp.clip(actions.parent, 0, len(states) - 1)
        h = h[parent] + (actions.schema.astype(u) + u(1)) * u(0xC2B2AE35) + (binding * positions).sum(1, dtype=u)
        live = jnp.arange(len(h)) < actions.offsets[batch.count[0]]
    return (h >> 8) & u(0xFFFFFF), live


def hashed(batch):
    h, live = mixed(batch)
    if batch.scores == "policy":  # now and then an action of probability 0
        values = jnp.where(h % 11 == 3, -jnp.inf, -(h % 5).astype(jnp.float32) / 4)
    else:
        values = jnp.where(h % 29 == 3, jnp.inf, (h % 7).astype(jnp.float32))
    return jnp.where(live, values, jnp.nan)


def halves(a):
    """Words as the uint32 halves of JAX."""
    a = np.array(a)
    return a.view(np.uint32) if a.dtype == np.uint64 else a


def of_reference(batch):
    """The batch of a NumPy search as one of JAX arrays on the CPU."""
    with jax.default_device(jax.devices("cpu")[0]):
        actions = batch.actions
        if actions is not None:
            actions = rl.ActionRows(*(jnp.asarray(a) for a in (actions.parent, actions.schema, actions.binding,
                                                               actions.offsets)))
        return batch._replace(states=jnp.asarray(halves(batch.states)), count=jnp.asarray(batch.count), actions=actions)


def reference_values(fn):
    return lambda batch: np.asarray(fn(of_reference(batch)))


def snapshot(search):
    """The bytes of every array of a NumPy search."""
    return ({name: np.array(a) for name, a in search._search_arrays.items()},
            [{name: np.array(a) for name, a in part.set_arrays.items()} for part in search._parts],
            {name: np.array(a) for name, a in search._scratch.items()})


def assert_state(ref, search, state, where, idle=False, scratch=True):
    """The arrays of a state as those of the NumPy search. A JAX search also steps the sets whose searches have all
    ended, which rewrites the words of a step and empties their batch. A device fills its hash tables in another order
    and, with the values of states, leaves the rows of the expansion past its total. ``idle``: the state has stepped on
    after its last search ended, which rewrites the arrays of the steps. ``scratch``: the arrays that the domains share
    are those of the reference's last step (it does not step a domain whose searches have all ended)."""
    on_gpu = search.device.platform != "cpu"
    assert [d for d, _ in state.meta.parts] == [p.domain for p in ref._parts], where
    for i, part in enumerate(ref._parts):
        for (name, _, _), a in zip(search._layout["search"], state.trees[i]):
            if name == "table" and on_gpu:
                continue
            want, got = np.array(ref._search_arrays[name][part.begin:part.end]), np.array(a)
            assert got.nbytes == want.nbytes, (where, name)
            if name == "control" and not part.set_arrays["batch_control"][1]:
                want[:, STEP_WORDS] = got[:, STEP_WORDS] = 0
            assert got.tobytes() == want.tobytes(), (where, part.domain, name)
        if idle:
            continue
        for (name, _, _), a in zip(search._layout["set"], state.sets[i]):
            want, got = np.array(part.set_arrays[name]), np.array(a)
            if not part.set_arrays["batch_control"][1] and name in ("count", "batch_control"):
                want, got = want.copy(), got.copy()
                rows = slice(None) if name == "count" else 2  # the rows of the batch of a step
                want[rows] = got[rows] = 0
            assert got.tobytes() == want.tobytes(), (where, part.domain, name)
    if idle or not scratch:
        return
    scratch = {name: np.array(a) for (name, _, _), a in zip(search._layout["scratch"], state.scratch)}
    used = total = None
    if on_gpu and search.scores == "state":
        used = int(scratch["dev_words"][0])
        total = min(int(ref._scratch["offsets"][used]), search.successors)
    for name, want in ref._scratch.items():
        got = scratch[name].reshape(-1)
        want = np.ascontiguousarray(want)
        got = np.frombuffer(got.tobytes(), want.dtype).reshape(want.shape)
        if used is not None:
            if name.startswith("parent_"):
                want, got = want[:used], got[:used]
            elif name == "offsets":
                want, got = want[:used + 1], got[:used + 1]
            elif name.startswith("succ"):
                want, got = want[:total], got[:total]
        assert got.tobytes() == want.tobytes(), (where, name)


def assert_results(want, got, search):
    for name in RESULT:
        assert np.array_equal(getattr(want, name), np.array(getattr(got, name))), name
    assert np.array_equal(np.array(got.cost_bits).view(np.float64)[:, 0], want.cost)
    assert np.array_equal(np.array(got.cost), want.cost.astype(np.float32))
    assert got.plans() == want.plans()
    for a, b in zip(want.paths(40), got.paths(40)):
        assert np.array_equal(a, np.array(b))


def lockstep(table, algorithm, device, options, fn=hashed, start=None, jitted=False, expect=None, after=None):
    """Steps the NumPy search and the JAX search together: the same batches (of eager steps), arrays and results."""
    start = start or {}
    ref = rl.BatchSearch(table, algorithm, **options)
    search = rj.BatchSearch(table, algorithm, device=device, **options)
    assert (search.successors, search.evaluations) == (ref.successors, ref.evaluations) or device.platform != "cpu"
    ref.reset(**start)
    state = search.init(**start)
    assert_state(ref, search, state, "after init")
    compiled = jax.jit(lambda s: search.step(s, fn), donate_argnums=0) if jitted else None
    step = 0
    while ref.running:
        seen: dict = {}

        def of_numpy(batch, seen=seen):
            goals = None if batch.goals is None else [halves(g) for g in batch.goals]
            seen[batch.domain] = (halves(batch.states), np.array(batch.task_ids), goals)
            return reference_values(fn)(batch)

        def of_jax(batch, seen=seen, step=step):
            if batch.domain in seen:  # (the searches of the other domains have ended)
                states, task_ids, goals = seen.pop(batch.domain)
                where = (step, batch.domain)
                assert np.array(batch.states).tobytes() == states.tobytes(), where
                assert np.array_equal(np.array(batch.task_ids), task_ids), where
                if goals is not None:
                    for want, got in zip(goals, batch.goals):
                        assert np.array(got).tobytes() == want.tobytes(), where
            return fn(batch)

        last = bool(ref._parts[-1].set_arrays["batch_control"][1])  # the last domain steps
        ref.step(of_numpy)
        if jitted:
            state = compiled(state)
        else:
            state = search.step(state, of_jax)
            assert not seen, (step, "domains that the search did not value", sorted(seen))
        assert_state(ref, search, state, f"after step {step}", scratch=last)
        if after:
            after(ref)
        step += 1
        assert step < 3000
    assert int(search.running(state)) == 0
    want, got = ref.result(), search.result(state)
    assert_results(want, got, search)
    if expect:
        assert expect(want), want
    return ref, search, state


def ids(n, k):
    """The instances of n searches over k: all of them, several times, not in blocks."""
    return ((np.arange(n) * 7 + 1) % k).astype(np.int32)


CASES = [("beam", "state", {}), ("gbfs", "state", {}), ("astar", "state", {}),
         ("astar", "state", {"weight": 2.5, "reopen": False}), ("beam", "action", {}), ("gbfs", "action", {}),
         ("astar", "action", {}), ("beam", "policy", {}), ("gbfs", "policy", {})]


@pytest.mark.parametrize("algorithm, scores, extra", CASES)
@pytest.mark.parametrize("device", DEVICES)
def test_every_array_as_the_numpy_search_step_for_step(device, algorithm, scores, extra):
    device = device_of(device)
    table = blocks_table()
    start = {"task_ids": ids(6, 2)}
    lockstep(table, algorithm, device, dict(searches=6, width=4, max_states=150, scores=scores, **extra), start=start)
    # capacities that stop rounds in the middle, and every budget
    tight = dict(searches=6, width=3, max_states=40, scores=scores, parents=5, successors=40, **extra)
    if scores == "state":
        tight["evaluations"] = 11
    lockstep(table, algorithm, device, tight, start=start)
    lockstep(table, algorithm, device,
             dict(searches=6, width=4, max_states=300, max_expanded=7, scores=scores, **extra), start=start)


@pytest.mark.parametrize("algorithm, scores, extra", CASES)
@pytest.mark.parametrize("device", DEVICES)
def test_compiled_steps_and_loops_as_the_numpy_search(device, algorithm, scores, extra):
    device = device_of(device)
    table = blocks_table()
    options = dict(searches=5, width=3, max_states=150, scores=scores, **extra)
    start = {"task_ids": ids(5, 2)}
    ref, search, _ = lockstep(table, algorithm, device, options, start=start, jitted=True)
    want = ref.run(reference_values(hashed), **start)
    state = search.init(**start)
    assert_results(want, search.result(search.run(state, hashed)), search)
    # the steps after the last search ended change neither trees nor results
    scanned = search.run(state, hashed, max_steps=200)
    assert_state(ref, search, scanned, "after a scan", idle=True)
    assert_results(want, search.result(scanned), search)
    compiled = jax.jit(lambda s: search.result(search.run(s, hashed)))
    assert_results(want, compiled(state), search)
    # a state stays what it was: the functions worked on copies of its arrays
    assert int(search.running(state)) == 5


def tanks():
    """A numeric task with more numeric values than the counters have."""
    names = [f"t{i}" for i in range(7)]
    domain = """(define (domain tanks) (:requirements :strips :typing :negative-preconditions :numeric-fluents)
      (:types tank) (:predicates (open ?t - tank)) (:functions (level ?t - tank))
      (:action pour :parameters (?t - tank) :precondition (and (open ?t) (< (level ?t) 2))
        :effect (increase (level ?t) 1))
      (:action unlock :parameters (?t - tank) :precondition (not (open ?t)) :effect (open ?t)))"""
    problem = (f"(define (problem seven) (:domain tanks) (:objects {' '.join(names)} - tank) (:init "
               + " ".join(f"(= (level {t}) 0)" for t in names) + ") (:goal (and (>= (level t0) 2) (open t1))))")
    return task_from_strings(domain, problem)


def numeric_suite():
    """Numeric tables of two widths, and tables without numeric fluents."""
    tasks = [load("counters", "p02"), load("blocks", "probBLOCKS-8-0"), tanks(), load("gripper", "p02")]
    return rl.TaskSuite([rl.TaskTable([t]) for t in tasks])


@pytest.mark.parametrize("algorithm, scores", [("beam", "state"), ("astar", "state"), ("gbfs", "action"),
                                               ("beam", "policy")])
@pytest.mark.parametrize("device", DEVICES)
def test_a_suite_of_numeric_and_propositional_domains(device, algorithm, scores):
    device = device_of(device)
    suite = numeric_suite()
    options = dict(searches=9, width=4, max_states=120, scores=scores)
    start = {"task_ids": ids(9, 4)}
    ref, search, _ = lockstep(suite, algorithm, device, options, start=start)
    assert len(ref._parts) == 4
    # fewer domains in the same object
    for again in (start, {"task_ids": np.full(9, 2, np.int32)}):
        want = ref.run(reference_values(hashed), **again)
        state = search.init(jnp.asarray(again["task_ids"]))
        assert_results(want, search.result(search.run(state, hashed, max_steps=250)), search)


@pytest.mark.parametrize("algorithm", ["beam", "astar"])
@pytest.mark.parametrize("device", DEVICES)
def test_start_states_and_goal_masks(device, algorithm):
    device = device_of(device)
    task = load("blocks", "probBLOCKS-8-0")
    table = rl.TaskTable([task])
    starts = [task.initial_state]
    for i in range(5):
        actions = starts[-1].applicable_actions()
        starts.append(starts[-1].apply(actions[i % len(actions)]))
    rows = np.asarray(task.encode(starts), np.uint64)
    goal = [list(task.state([task.atom("on", a, b)]).words) for a, b in (("a", "b"), ("c", "d"), ("e", "f"))]
    pos = np.array([g + [0] * (table.words - len(g)) for g in goal] * 2, np.uint64)
    options = dict(searches=6, width=4, max_states=200)
    given = {"states": rows, "goals": (pos, np.zeros_like(pos))}
    ref, search, _ = lockstep(table, algorithm, device, options, start=given,
                              expect=lambda r: (r.status == rl.BatchSearchResult.SOLVED).any())
    want = ref.result()

    def results(state):
        return search.result(search.run(state, hashed))

    # the same starts as halves, as a list of States, and as arrays that a compiled function is given
    as_halves = jnp.asarray(halves(rows)), tuple(jnp.asarray(halves(g)) for g in given["goals"])
    assert_results(want, results(search.init(states=as_halves[0], goals=as_halves[1])), search)
    assert_results(want, results(search.init(states=starts, goals=given["goals"])), search)
    traced = jax.jit(lambda states, goals: search.result(search.run(search.init(states=states, goals=goals), hashed)))
    assert_results(want, traced(*jax.device_put(as_halves, device)), search)


@pytest.mark.parametrize("device", DEVICES)
def test_traced_calls_keep_the_whole_words_of_numpy_rows(device):
    """init with a traced input next to NumPy uint64 rows, whose atoms lie in both halves of a word."""
    device = device_of(device)
    task = load("blocks", "probBLOCKS-8-0")
    table = rl.TaskTable([task])
    starts = [task.initial_state]
    for i in range(3):
        actions = starts[-1].applicable_actions()
        starts.append(starts[-1].apply(actions[i % len(actions)]))
    rows = np.asarray(task.encode(starts), np.uint64)
    pos = np.tile(np.array(task.state([task.atom("on", "a", "b")]).words, np.uint64), (4, 1))
    neg = np.zeros_like(pos)
    high = np.uint64(32)
    assert (rows >> high).any() and (pos >> high).any()
    options = dict(searches=4, width=3, max_states=80)
    search = rj.BatchSearch(table, "gbfs", device=device, **options)
    want = rl.BatchSearch(table, "gbfs", **options).run(reference_values(hashed), states=rows, goals=(pos, neg))
    chosen = np.zeros(4, np.int32)

    def run(task_ids, states, goals):
        return search.result(search.run(search.init(task_ids, states, goals), hashed))

    traced_ids = jax.jit(lambda t: run(t, rows, (pos, neg)))
    assert_results(want, traced_ids(jax.device_put(chosen, device)), search)
    traced_states = jax.jit(lambda s: run(chosen, s, (pos, neg)))
    assert_results(want, traced_states(jax.device_put(halves(rows), device)), search)
    traced_goals = jax.jit(lambda g: run(chosen, rows, g))
    assert_results(want, traced_goals(jax.device_put((halves(pos), halves(neg)), device)), search)


@pytest.mark.parametrize("device", DEVICES)
def test_task_ids_of_one_table_may_be_traced(device):
    device = device_of(device)
    table = blocks_table()
    options = dict(searches=4, width=3, max_states=80)
    search = rj.BatchSearch(table, "gbfs", device=device, **options)
    run = jax.jit(lambda t: search.result(search.run(search.init(t), hashed)))
    for chosen in (ids(4, 2), np.ones(4, np.int32)):
        want = rl.BatchSearch(table, "gbfs", **options).run(reference_values(hashed), task_ids=chosen)
        assert_results(want, run(jax.device_put(chosen, device)), search)


def scored(weights, batch):
    """A value per state from parameters: whole numbers, so that every backend gets the same."""
    bits = (batch.states[:, :, None] >> jnp.arange(32, dtype=jnp.uint32)) & 1
    return jnp.abs(bits.astype(jnp.float32).reshape(len(batch.states), -1) @ weights)


@pytest.mark.parametrize("device", DEVICES)
def test_searches_inside_a_training_step_take_their_parameters(device):
    device = device_of(device)
    table = blocks_table()
    options = dict(searches=4, width=3, max_states=100)
    search = rj.BatchSearch(table, "beam", device=device, **options)
    reference = rl.BatchSearch(table, "beam", **options)
    width = 64 * table.words

    @jax.jit
    def train(weights, state):
        state = search.run(state, functools.partial(scored, weights))
        result = search.result(state)
        # what a training step takes from the searches, and the step of the parameters
        return weights + result.expanded.sum().astype(jnp.float32) * 0 + 1, result

    weights = jnp.asarray(np.random.default_rng(3).integers(-3, 4, width), jnp.float32)
    state = search.init(ids(4, 2))
    seen = []
    for _ in range(3):
        fn = functools.partial(scored, weights)
        want = reference.run(reference_values(fn), task_ids=ids(4, 2))
        weights, result = train(weights, state)
        assert_results(want, result, search)
        seen.append(result.expanded.tolist())
    assert any(a != seen[0] for a in seen[1:])


@pytest.mark.parametrize("max_steps", [None, 100])
@pytest.mark.parametrize("device", DEVICES)
def test_an_eager_run_inside_a_transformation_takes_its_parameters(device, max_steps):
    device = device_of(device)
    table = blocks_table()
    options = dict(searches=4, width=3, max_states=100)
    search = rj.BatchSearch(table, "beam", device=device, **options)
    weights = jnp.asarray(np.random.default_rng(3).integers(-3, 4, 64 * table.words), jnp.float32)
    state = search.init(ids(4, 2))
    want = rl.BatchSearch(table, "beam", **options).run(reference_values(functools.partial(scored, weights)),
                                                        task_ids=ids(4, 2))

    def loss(weights):
        result = search.result(search.run(state, functools.partial(scored, weights), max_steps=max_steps))
        return (weights ** 2).sum() + result.expanded.sum(), result

    (_, result), gradient = jax.value_and_grad(loss, has_aux=True)(weights)
    assert_results(want, result, search)
    assert np.array_equal(np.array(gradient), 2 * np.array(weights))


def device_mib():
    """The device memory of this process in MiB as nvidia-smi reports it; None where it reports none (under MPS)."""
    run = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=False)
    used = [int(mib) for pid, mib in (line.split(",") for line in run.stdout.splitlines() if "," in line)
            if pid.strip() == str(os.getpid()) and mib.strip().isdigit()]
    return sum(used) if used else None


@pytest.mark.parametrize("max_steps", [None, 20])
@pytest.mark.parametrize("device", DEVICES)
def test_searches_of_eager_loops_go_with_their_objects(device, max_steps):
    """Nothing that run compiles outlives the BatchSearch: neither its engines nor their device memory."""
    device = device_of(device)
    table = blocks_table()

    def search_once():
        search = rj.BatchSearch(table, "beam", device=device, searches=9, width=5, max_states=60)
        state = search.step(search.init(ids(9, 2)), hashed)
        search.result(search.run(state, hashed, max_steps=max_steps)).plans()

    def settled():
        gc.collect()
        time.sleep(0.5)  # a worker frees what was given up on a device
        return _rl_search_jax.live_searches(), None if device.platform == "cpu" else device_mib()

    search_once()
    live, memory = settled()
    for _ in range(8):
        search_once()
    live_after, memory_after = settled()
    assert live_after <= live
    if memory is not None and memory_after is not None:
        assert memory_after - memory < 100  # (the engines of one of these searches take about 30 MiB)


@pytest.mark.parametrize("scores", ["action", "policy"])
@pytest.mark.parametrize("domains", [("blocks",), ("gripper", "blocks", "counters")])
@pytest.mark.parametrize("device", DEVICES)
def test_observations_and_the_values_of_targets(device, domains, scores):
    """An encoder whose action labels read the successor states, over one table and over a suite."""
    device = device_of(device)
    problems = {"blocks": "probBLOCKS-8-0", "gripper": "p01", "counters": "p02"}
    tables = [rl.TaskTable([load(d, problems[d])]) for d in domains]
    table = tables[0] if len(tables) == 1 else rl.TaskSuite(tables)
    encoders = [gains_encoder(t) for t in tables]
    options = dict(searches=2 * len(tables), width=4, max_states=100, scores=scores,
                   observation=encoders[0] if len(tables) == 1 else encoders)

    def of_targets(batch):
        entity = batch.obs.target_entity
        slots = jnp.arange(len(entity))
        return ((slots * 7 + entity.astype(jnp.int32)) % 5).astype(jnp.float32) * (-0.25 if scores == "policy" else 1.0)

    def values(batch):
        return batch.scores_of_targets(of_targets(batch))

    ref = rl.BatchSearch(table, "gbfs", **options)
    search = rj.BatchSearch(table, "gbfs", device=device, **options)
    start = {"task_ids": ids(2 * len(tables), len(tables))}
    ref.reset(**start)
    state = search.init(**start)
    compiled = jax.jit(lambda s: search.step(s, values))
    reference, seen = {}, set()
    for step in range(12):
        if not ref.running:
            break

        def of_numpy(batch):
            # the NumPy search's own helper on the values of its observation
            with jax.default_device(jax.devices("cpu")[0]):
                entity = jnp.asarray(np.asarray(batch.obs.target_entity))
                slots = jnp.arange(len(entity))
                raw = np.array(((slots * 7 + entity) % 5).astype(jnp.float32)) * (-0.25 if scores == "policy" else 1.0)
            out = batch.scores_of_targets(raw.astype(np.float32))
            live = int(batch.actions.offsets[int(batch.count[0])])
            reference[batch.domain] = (np.array(batch.obs.relation_offsets), out[:live].copy())
            return out

        def of_jax(batch):
            if step == 0:
                with pytest.raises(ValueError, match="one value per target slot"):
                    batch.scores_of_targets(of_targets(batch)[:-1])
            out = values(batch)
            assert out.shape == batch.actions.schema.shape
            if batch.domain in reference:
                offsets, want = reference.pop(batch.domain)
                assert np.array_equal(np.array(batch.obs.relation_offsets), offsets), step
                assert np.array_equal(np.array(out)[:len(want)], want), step
                seen.add(batch.domain)
            return out

        last = bool(ref._parts[-1].set_arrays["batch_control"][1])
        ref.step(of_numpy)
        if step % 2:
            state = compiled(state)
            reference.clear()
        else:
            state = search.step(state, of_jax)
            assert not reference
        assert_state(ref, search, state, step, scratch=last)
    assert seen == set(range(len(tables)))


def counted_search(device, algorithm="beam", domains=("blocks",), **options):
    """A search of action values with observations, and a function of the observation's targets."""
    problems = {"blocks": "probBLOCKS-8-0", "gripper": "p01"}
    tables = [rl.TaskTable([load(d, problems[d])]) for d in domains]
    table = tables[0] if len(tables) == 1 else rl.TaskSuite(tables)
    encoders = [encoding.FlatRelationEncoder(t, targets=("action",)) for t in tables]
    options = {"searches": 4, "width": 3, "max_states": 120, "scores": "action", **options}
    search = rj.BatchSearch(table, algorithm, device=device,
                            observation=encoders[0] if len(tables) == 1 else encoders, **options)

    def fn(batch):
        entity = batch.obs.target_entity.astype(jnp.int32)
        slots = jnp.arange(len(entity))
        return batch.scores_of_targets(((slots * 5 + entity) % 7).astype(jnp.float32))

    return search, fn


def results_of(search, state):
    result = search.result(state)
    return [np.array(getattr(result, name)).tobytes() for name in (*RESULT, "cost_bits")], result.plans()


@pytest.mark.parametrize("domains", [("blocks",), ("blocks", "gripper")])
@pytest.mark.parametrize("device", DEVICES)
def test_an_observation_that_does_not_fit_halts_until_the_capacities_are_larger(device, domains):
    device = device_of(device)
    search, fn = counted_search(device, domains=domains)
    start = ids(4, len(domains))
    state = search.init(start)
    want = results_of(search, search.run(state, fn))
    large = search.obs_capacities
    small = tuple(dict(c, args=24) for c in ((large,) if len(domains) == 1 else large))
    search.obs_capacities = small
    message = r"mymyr: BatchSearch: an observation.* needs args=\d+ \(obs_capacities has 24\); set search\.obs"
    with pytest.raises(ValueError, match=message):
        search.run(state, fn)
    with pytest.raises(ValueError, match=message):
        search.run(state, fn, max_steps=3)
    halted = search.step(state, fn)  # a step raises nothing
    again = search.step(halted, fn)
    with pytest.raises(ValueError, match=message):
        search.running(halted)
    with pytest.raises(ValueError, match=message):
        search.result(again).check()
    # a compiled loop ends, with the halted searches still running
    compiled = jax.jit(lambda s: search.run(s, fn))
    out = compiled(state)
    assert (np.array(search.result(out).status) == rl.BatchSearchResult.RUNNING).all()
    assert int(jax.jit(search.running)(out)) == 0
    with pytest.raises(ValueError, match=message):
        search.result(out).check()
    search.obs_capacities = large
    resumed = search.resume(halted)
    assert results_of(search, search.run(resumed, fn)) == want
    assert results_of(search, compiled(search.resume(out))) == want
    assert results_of(search, search.run(state, fn)) == want


@pytest.mark.parametrize("domains", [("blocks",), ("blocks", "gripper")])
@pytest.mark.parametrize("device", DEVICES)
def test_the_loops_update_the_arrays_of_a_donated_state_in_place(device, domains):
    device = device_of(device)
    search, fn = counted_search(device, domains=domains)
    start = ids(4, len(domains))
    want = results_of(search, search.run(search.init(start), fn))
    for loop in (lambda s: search.run(s, fn), lambda s: search.run(s, fn, max_steps=100),
                 lambda s: search.step(search.step(s, fn), fn)):
        state = search.init(start)
        held = [a.unsafe_buffer_pointer() for a in (*state.trees, *state.sets, state.scratch) for a in a]
        out = jax.jit(loop, donate_argnums=0)(state)
        assert [a.unsafe_buffer_pointer() for a in (*out.trees, *out.sets, out.scratch) for a in a] == held
        if int(search.running(out)) == 0:
            assert results_of(search, out) == want


@pytest.mark.parametrize("device", DEVICES)
def test_a_batch_without_rows_fits_every_capacity(device):
    """Its rows are all padding, which here needs more than the searched instance does."""
    device = device_of(device)
    table, options, want = padded_by_a_larger_instance()
    search = rj.BatchSearch(table, "gbfs", device=device, **options)
    empty = []

    def atoms(batch):
        return jnp.bitwise_count(batch.states).sum(1).astype(jnp.float32)

    def counted(batch):
        empty.append(int(batch.count[0]) == 0)
        return atoms(batch)

    state = search.init([1])
    stepped = state
    while search.running(stepped):
        stepped = search.step(stepped, counted)
    assert any(empty)
    compiled = jax.jit(lambda s: search.run(s, atoms))
    for out in (stepped, search.run(state, atoms), search.run(state, atoms, max_steps=len(empty)), compiled(state)):
        result = search.result(out)
        result.check()
        assert_results(want, result, search)


def copied(loop, state, **jit):
    """The types of the arrays that the compiled program of loop(state) copies."""
    text = jax.jit(loop, **jit).lower(state).compile().as_text()
    return set(re.findall(r"= (\w+\[[0-9,]*\])\S* copy\(", text))


@pytest.mark.parametrize("scores", ["state", "action"])
@pytest.mark.parametrize("device", DEVICES)
def test_the_loops_copy_no_array_of_a_donated_state(device, scores):
    device = device_of(device)
    search = rj.BatchSearch(blocks_table(), "astar", device=device, searches=5, width=3, max_states=150,
                            scores=scores)
    state = search.init(ids(5, 2))
    kinds = {"uint32": "u32", "int32": "s32", "float32": "f32", "uint8": "u8"}
    arrays = {f"{kinds[a.dtype.name]}[{','.join(map(str, a.shape))}]"
              for a in jax.tree_util.tree_leaves((state.trees, state.sets, state.scratch)) if a.size >= 64}
    for loop in (lambda s: search.run(s, hashed), lambda s: search.run(s, hashed, max_steps=7)):
        assert arrays & copied(loop, state)  # a state that stays valid is copied, once
        assert not arrays & copied(loop, state, donate_argnums=0)


@pytest.mark.parametrize("algorithm, scores", [("beam", "state"), ("astar", "action")])
def test_compiled_steps_on_a_device_are_in_command_buffers(algorithm, scores):
    device = device_of("cuda")
    search = rj.BatchSearch(blocks_table(), algorithm, device=device, searches=4, width=3, max_states=100,
                            scores=scores)
    state = search.init(ids(4, 2))
    before = search._ffi.stats()
    search.run(state, hashed, max_steps=64)
    after = search._ffi.stats()
    assert after["captured_calls"] > before["captured_calls"]
    # a replay enqueues nothing: far fewer calls than steps
    assert after["cuda_calls"] - before["cuda_calls"] < 16


def loops(search, fn):
    """A compiled step, a compiled scan and a compiled while loop of a search. A compiled function waits when it first
    takes a device's command buffer, where it sizes its scratch: the second call of each."""
    return (jax.jit(lambda s: search.step(s, fn)), jax.jit(lambda s: search.run(s, fn, max_steps=60)),
            jax.jit(lambda s: search.run(s, fn)))


@pytest.mark.parametrize("algorithm, scores, extra", CASES)
def test_steps_results_and_paths_do_not_wait(algorithm, scores, extra):
    device = device_of("cuda")
    table = blocks_table()
    options = dict(searches=4, width=4, max_states=80, scores=scores, **extra)
    search = rj.BatchSearch(table, algorithm, device=device, **options)
    want = rl.BatchSearch(table, algorithm, **options).run(reference_values(hashed), task_ids=ids(4, 2))
    start = search.init(ids(4, 2))
    one, many, to_end = loops(search, hashed)
    with no_host_waits(first=True):
        search.step(start, hashed)
        for compiled in (one, many, to_end):
            jax.block_until_ready(compiled(compiled(start)).trees)
    before = search._ffi.stats()["captured_calls"]
    with no_host_waits():
        state = search.step(start, hashed)
        for _ in range(3):
            state = one(state)
        state = many(state)
        state = to_end(state)  # (XLA's loop reads its predicate; mymyr waits for nothing)
        result = search.result(state)
        paths = result.paths(40)
        assert repr(result).startswith("BatchSearchResult(4 searches")
        assert len(result) == 4
    assert search._ffi.stats()["captured_calls"] > before
    assert_results(want, result, search)
    for a, b in zip(want.paths(40), paths):
        assert np.array_equal(a, np.array(b))


def test_steps_with_an_observation_do_not_wait():
    device = device_of("cuda")
    search, fn = counted_search(device, domains=("blocks", "gripper"))
    start = search.init(ids(4, 2))
    want = results_of(search, search.run(start, fn))
    one, many, to_end = loops(search, fn)
    with no_host_waits(first=True):
        search.step(start, fn)
        for compiled in (one, many, to_end):
            jax.block_until_ready(compiled(compiled(start)).trees)
    with no_host_waits():
        state = search.step(start, fn)
        state = one(state)
        state = many(state)
        state = to_end(state)
        search.result(state)
    assert results_of(search, state) == want


def deep_condition():
    """A conditional effect whose condition has more free parameters than the device kernels take: the successors of its
    schema are built on the host."""
    domain = """(define (domain deep) (:requirements :strips :conditional-effects)
      (:predicates (p) (q) (r ?a ?b) (seen ?a))
      (:action mark :parameters () :precondition (q)
        :effect (forall (?a ?b ?c ?d ?e) (when (and (r ?a ?b) (r ?b ?c) (r ?c ?d) (r ?d ?e)) (and (seen ?a) (p)))))
      (:action first :parameters (?a) :precondition (and) :effect (q)))"""
    problem = ("(define (problem deep) (:domain deep) (:objects a b c d e) "
               "(:init (r a b) (r b c) (r c d) (r d e)) (:goal (p)))")
    return task_from_strings(domain, problem)


@pytest.mark.parametrize("algorithm, scores", [("beam", "state"), ("gbfs", "action"), ("astar", "state")])
def test_tables_whose_expansion_needs_the_host(algorithm, scores):
    device = device_of("cuda")
    table = rl.as_table(deep_condition())
    options = dict(searches=3, width=3, max_states=60, scores=scores)
    ref, search, _ = lockstep(table, algorithm, device, options)
    lockstep(table, algorithm, device, options, jitted=True)
    want = ref.run(reference_values(hashed))
    before = search._ffi.stats()
    assert_results(want, search.result(search.run(search.init(), hashed)), search)
    assert search._ffi.stats()["captured_calls"] == before["captured_calls"]


@pytest.mark.parametrize("algorithm, scores", [("beam", "state"), ("gbfs", "action"), ("astar", "state")])
@pytest.mark.parametrize("name", ["one", "several"])
def test_numeric_tables_step_without_a_wait(name, algorithm, scores):
    device = device_of("cuda")
    table = rl.as_table(tanks()) if name == "one" else numeric_levels_task.table((2, 4, 3), "f64")
    options = dict(searches=3, width=3, max_states=60, scores=scores, costs="unit")
    start = ids(3, len(table))
    lockstep(table, algorithm, device, options, start={"task_ids": start})
    lockstep(table, algorithm, device, options, start={"task_ids": start}, jitted=True)
    search = rj.BatchSearch(table, algorithm, device=device, **options)
    assert not search._waits
    want = rl.BatchSearch(table, algorithm, **options).run(reference_values(hashed), task_ids=start)
    state = search.init(start)
    one, many, to_end = loops(search, hashed)
    with no_host_waits(first=True):
        search.step(state, hashed)
        for compiled in (one, many, to_end):
            jax.block_until_ready(compiled(compiled(state)).trees)
    with no_host_waits():
        result = search.result(to_end(many(one(state))))
    assert_results(want, result, search)


@pytest.mark.parametrize("jitted", [False, True])
def test_a_value_past_int32_fails_the_search(jitted):
    device = device_of("cuda")
    table = rl.as_table(past_int32())
    search = rj.BatchSearch(table, "beam", device=device, searches=3, width=2, max_states=20)
    assert not search._waits
    run = functools.partial(search.run, fn=hashed)
    state = (jax.jit(run) if jitted else run)(search.init(ids(3, len(table))))
    result = search.result(state)
    assert np.all(np.asarray(result.status) == rl.BatchSearchResult.FAILED)
    with pytest.raises(OverflowError, match="not an int32"):
        result.check()


@pytest.mark.parametrize("scores", ["action", "policy"])
@pytest.mark.parametrize("device", DEVICES)
def test_searches_that_end_at_their_start(device, scores):
    # every state satisfies the empty goal, none a goal of every atom: every other search is solved by init, and
    # max_expanded=0 ends the others without a row, so that the NumPy search never takes a value
    device = device_of(device)
    table = blocks_table()
    atoms = table.tasks[0].num_atoms
    every = np.array([sum(1 << k for k in range(atoms) if k // 64 == w) for w in range(table.words)], np.uint64)
    goal = np.zeros((4, table.words), np.uint64)
    goal[1::2] = every
    start = {"task_ids": ids(4, 2), "goals": (goal, np.zeros_like(goal))}
    for max_expanded in (0, None):
        lockstep(table, "beam", device, dict(searches=4, width=3, max_states=40, scores=scores,
                                             max_expanded=max_expanded), start=start)


@pytest.mark.parametrize("device", DEVICES)
def test_vmap_is_refused(device):
    device = device_of(device)
    search = rj.BatchSearch(blocks_table(), "beam", device=device, searches=2, width=2, max_states=20)
    refused = pytest.raises(ValueError, match="mymyr: BatchSearch: the searches are already a batch")
    with refused:
        jax.vmap(search.init)(jnp.zeros((3, 2), jnp.int32))
    state = search.init([0, 1])
    stacked = jax.tree_util.tree_map(lambda x: jnp.stack((x, x)), state)
    with refused:
        jax.vmap(lambda s: search.step(s, hashed))(stacked)
    with refused:
        jax.vmap(lambda s: search.run(s, hashed, max_steps=2))(stacked)
    for max_steps in (None, 2):  # an eager run of one state whose function takes mapped parameters
        with refused:
            jax.vmap(lambda scale: search.run(state, lambda b: hashed(b) * scale, max_steps=max_steps))(jnp.ones(3))
    with refused:  # a batch of parameters for one state: its values are mapped
        jax.vmap(lambda scale: search.step(state, lambda b: hashed(b) * scale))(jnp.ones(3))


@pytest.mark.parametrize("device", DEVICES)
def test_arguments_and_values_are_checked(device):
    device = device_of(device)
    table = blocks_table()
    suite = rl.TaskSuite([rl.TaskTable([load("blocks", "probBLOCKS-8-0")]), rl.TaskTable([load("gripper", "p02")])])
    search = rj.BatchSearch(table, "beam", device=device, searches=2, width=2, max_states=20)
    other = rj.BatchSearch(table, "beam", device=device, searches=2, width=2, max_states=20)
    with pytest.raises(ValueError, match="mymyr: BatchSearch: a table of 2 instances needs task_ids"):
        search.init()
    with pytest.raises(ValueError, match=r"mymyr: BatchSearch: task_ids must be integers \[2\]"):
        search.init([0, 1, 1])
    with pytest.raises(ValueError, match="mymyr: BatchSearch: task id 2 of search 1 is outside"):
        search.init(jnp.asarray([0, 2]))
    with pytest.raises(ValueError, match="mymyr: BatchSearch: states must have one row per search"):
        search.init([0, 1], states=np.zeros((3, table.words), np.uint64))
    with pytest.raises(ValueError, match="mymyr: "):
        search.init([0, 1], states=np.zeros((2, table.words - 1), np.uint64))
    with pytest.raises(ValueError, match="mymyr: BatchSearch: goals must be a pair"):
        search.init([0, 1], goals=(np.zeros((2, table.words), np.uint64),))
    with pytest.raises(ValueError, match="mymyr: BatchSearch: a JAX search holds no searches"):
        search.reset([0, 1])
    state = search.init([0, 1])
    with pytest.raises(ValueError, match="mymyr: BatchSearch: the state is of another BatchSearch"):
        other.step(state, hashed)
    with pytest.raises(TypeError, match="mymyr: BatchSearch: the call takes the SearchState of init"):
        search.step(state.trees, hashed)
    with pytest.raises(ValueError, match="mymyr: BatchSearch: max_steps must be at least 0"):
        search.run(state, hashed, max_steps=-1)
    for bad in (jnp.zeros(search.evaluations + 1), jnp.zeros(search.evaluations, jnp.bool_),
                jnp.zeros(search.evaluations, jnp.complex64)):
        with pytest.raises(ValueError, match="mymyr: BatchSearch: the function must return numbers"):
            search.step(state, lambda batch, bad=bad: bad)
    # integers, a column and a NumPy array are values too
    search.step(state, lambda batch: jnp.ones((search.evaluations, 1), jnp.int32))
    search.step(state, lambda batch: np.ones(search.evaluations, np.float64))
    both = rj.BatchSearch(suite, "beam", device=device, searches=2, width=2, max_states=20)
    with pytest.raises(ValueError, match=r"mymyr: BatchSearch: .*task_ids must be concrete.*suite.tables\[d\]"):
        jax.jit(both.init)(jnp.asarray([0, 1]))
    with pytest.raises(ValueError, match="mymyr: BatchSearch: check.* outside of traced functions"):
        jax.jit(lambda s: search.result(s).plans())(state)
    if device.platform != "cpu":
        with pytest.raises(ValueError, match="mymyr: BatchSearch: pool runs the searches on the CPU"):
            rj.BatchSearch(table, "beam", device=device, searches=2, max_states=20, pool=rl.ThreadPool(2))


@pytest.mark.parametrize("device", DEVICES)
def test_values_on_another_device(device):
    """Committed there they are refused; uncommitted, as JAX makes them on its default device, they are moved."""
    device = device_of(device)
    other = device_of("cuda" if device.platform == "cpu" else "cpu")
    search = rj.BatchSearch(blocks_table(), "beam", device=device, searches=2, width=2, max_states=40)
    state = search.init([0, 1])
    values = np.arange(search.evaluations, dtype=np.float32) % 7
    there = jax.device_put(values, other)
    refused = pytest.raises(ValueError, match=re.escape(f"mymyr: BatchSearch: the function must return values on "
                                                        f"{device}, the search's device, not on {other}"))
    for call in (search.step, search.run, functools.partial(search.run, max_steps=3),
                 lambda s, fn: jax.jit(lambda s: search.step(s, fn))(s)):
        with refused:
            call(state, lambda batch: there)
    want = results_of(search, search.run(state, lambda batch: values))
    with jax.default_device(other):
        loose = jnp.asarray(values)
    assert not loose.committed and loose.devices() == {other}
    for given in (loose, jax.device_put(values, device)):
        assert results_of(search, search.run(state, lambda batch, given=given: given)) == want
        assert results_of(search, jax.jit(lambda s: search.run(s, lambda batch: given))(state)) == want


@pytest.mark.parametrize("dtype", [np.int64, np.uint64, np.float64])
@pytest.mark.parametrize("device", DEVICES)
def test_numpy_values_of_64_bits_are_read_as_the_numpy_search_reads_them(device, dtype):
    device = device_of(device)

    def wide_values(batch):
        h = np.array(mixed(batch)[0], dtype)
        return h % dtype(5) + (h % dtype(3)) * dtype(1 << 33)  # past 32 bits

    lockstep(blocks_table(), "beam", device, dict(searches=4, width=3, max_states=100), fn=wide_values,
             start={"task_ids": ids(4, 2)})


def test_states_and_results_are_pytrees():
    search = rj.BatchSearch(blocks_table(), "astar", device="cpu", searches=3, width=2, max_states=50)
    state = search.init(ids(3, 2))
    leaves, tree = jax.tree_util.tree_flatten(state)
    assert sum(a.nbytes for a in leaves) >= search.nbytes
    copied = jax.tree_util.tree_unflatten(tree, leaves)
    assert results_of(search, search.run(copied, hashed)) == results_of(search, search.run(state, hashed))
    assert "3 searches" in repr(state)
    result = search.result(search.run(state, hashed))
    doubled = jax.tree_util.tree_map(lambda x: x, result)
    assert doubled.plans() == result.plans() and repr(doubled) == repr(result)


def test_a_pool_runs_the_searches_of_the_cpu():
    table = blocks_table()
    options = dict(searches=5, width=3, max_states=100)
    plain = rj.BatchSearch(table, "beam", device="cpu", **options)
    pooled = rj.BatchSearch(table, "beam", device="cpu", pool=rl.ThreadPool(3), **options)
    assert results_of(pooled, pooled.run(pooled.init(ids(5, 2)), hashed)) == results_of(
        plain, plain.run(plain.init(ids(5, 2)), hashed))
