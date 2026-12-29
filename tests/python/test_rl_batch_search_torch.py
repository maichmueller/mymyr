"""mymyr.rl.torch.BatchSearch: on the CPU and on CUDA the searches, arrays, results and plans of mymyr.rl.BatchSearch,
step for step; on CUDA steps and results without a wait for the device, capture into CUDA graphs, observations that do
not fit and the tables whose expansion needs the host. The CUDA cases skip without a device."""

import random
import re

import numpy as np
import pytest

from mymyr import encoding, rl
from conftest import no_host_waits
from test_rl_batch_search import (blocks_table, gains_encoder, load, padded_by_a_larger_instance, past_int32,
                                  task_from_strings, travel, wide)
from test_rl_table import gpu_device
import numeric_levels_task

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")

DEVICES = ["cpu", "cuda"]
STEP_WORDS = slice(11, 14)  # batch_take, batch_begin and fail_next of a search's control words (rl::batch_search)
RESULT = ("status", "cost", "expanded", "generated", "evaluations", "reopened", "states", "goal_node", "_reason")


def device_of(name):
    return torch.device("cpu") if name == "cpu" else gpu_device()


def mixed(batch):
    """A value in [0, 2^24) per state of the batch (scores 'state') or per successor row, from the state, the schema and
    the binding: many ties once reduced, and nothing to do with the distance to a goal. In torch, so that it runs on the
    device of the batch without a wait; rows that no search reads get NaN."""
    states = batch.states
    factors = torch.arange(1, states.shape[1] + 1, device=states.device) * -7046029254386353131
    h = (states * factors).sum(1)
    if batch.scores == "state":
        live = torch.arange(len(states), device=states.device) < batch.count
    else:
        actions = batch.actions
        binding = actions.binding.long() + 2
        positions = torch.arange(1, binding.shape[1] + 1, device=states.device) * 6364136223846793005
        parent = actions.parent.long().clamp(0, len(states) - 1)
        h = h[parent] + (actions.schema.long() + 1) * 1442695040888963407 + (binding * positions).sum(1)
        rows = torch.arange(len(h), device=states.device)
        live = rows < actions.offsets.gather(0, batch.count.long())
    return (h >> 40) & 0xFFFFFF, live


def hashed(batch):
    h, live = mixed(batch)
    if batch.scores == "policy":  # now and then an action of probability 0
        values = torch.where(h % 11 == 3, -torch.inf, -(h % 5).to(torch.float32) / 4)
    else:
        values = torch.where(h % 29 == 3, torch.inf, (h % 7).to(torch.float32))
    return torch.where(live, values, torch.nan)


def on_host(batch):
    """The batch of a NumPy search as one of CPU tensors."""
    def tensor(a):
        a = np.array(a)
        return torch.from_numpy(a.view(np.int64) if a.dtype == np.uint64 else a)

    actions = batch.actions
    if actions is not None:
        actions = rl.ActionRows(*(tensor(a) for a in (actions.parent, actions.schema, actions.binding,
                                                      actions.offsets)))
    return batch._replace(states=tensor(batch.states), count=tensor(batch.count), actions=actions)


def snapshot(search):
    """The bytes of every array of a search, the device's own scratch aside."""
    own = {name for name, _, _ in getattr(search, "_device_scratch", ())}

    def host(a):
        return np.array(a.cpu().numpy() if isinstance(a, torch.Tensor) else a)

    scratch = {name: host(a) for name, a in search._scratch.items() if name not in own}
    return ({name: host(a) for name, a in search._search_arrays.items()},
            [{name: host(a) for name, a in part.set_arrays.items()} for part in search._parts], scratch)


def assert_scratch(want, got, search, where):
    """The scratch of a step. A device with the values of states leaves the rows of the expansion past its total."""
    used = total = None
    if search.device.type == "cuda" and search.scores == "state":
        used = int(search._scratch["dev_words"][0])
        total = min(int(want["offsets"][used]), search.successors)
    for name, a in want.items():
        b = got[name]
        if used is not None:
            if name.startswith("parent_"):
                a, b = a[:used], b[:used]
            elif name == "offsets":
                a, b = a[:used + 1], b[:used + 1]
            elif name.startswith("succ"):
                a, b = a[:total], b[:total]
        assert a.tobytes() == b.tobytes(), (where, name)


def assert_searches(ref, search, where):
    """The arrays per search; the hash tables only on the CPU, where the same engine fills them."""
    for name, a in ref._search_arrays.items():
        if name == "table" and search.device.type == "cuda":
            continue
        a, b = np.asarray(a), search._search_arrays[name].cpu().numpy()
        if name == "control" and search.device.type == "cuda":
            # a device also steps the sets whose searches have all ended, which rewrites the words of a step
            a, b = a.copy(), b.copy()
            for part in ref._parts:
                if not part.set_arrays["batch_control"][1]:
                    a[part.begin:part.end, STEP_WORDS] = b[part.begin:part.end, STEP_WORDS] = 0
        assert a.tobytes() == b.tobytes(), (where, name)


def lockstep(table, algorithm, device, options, fn=hashed, start=None, expect=None, after=None):
    """Steps the NumPy search and the torch search together: the same batches, arrays and results. ``after(ref)`` is
    called after every step."""
    start = start or {}
    ref = rl.BatchSearch(table, algorithm, **options)
    search = rt.BatchSearch(table, algorithm, device=device, **options)
    assert (search.parents, search.successors, search.evaluations) == (ref.parents, ref.successors, ref.evaluations) \
        or device.type == "cuda"
    ref.reset(**start)
    moved = {k: _to(v, device) for k, v in start.items()}
    search.reset(**moved)
    assert_searches(ref, search, "after reset")
    step = 0
    while ref.running:
        seen: dict = {}

        def of_reference(batch, seen=seen):
            seen[batch.domain] = (snapshot(ref), batch.states.copy(), np.array(batch.task_ids),
                                  None if batch.goals is None else [np.array(g) for g in batch.goals])
            return fn(on_host(batch)).numpy()

        def of_search(batch, seen=seen, step=step):
            values = fn(batch)
            if batch.domain in seen:  # (a device also calls for the domains whose searches ended)
                (_, sets, scratch), states, task_ids, goals = seen.pop(batch.domain)
                where = (step, batch.domain)
                assert batch.states.cpu().numpy().tobytes() == states.tobytes(), where
                assert np.array_equal(batch.task_ids.cpu().numpy(), task_ids), where
                if goals is not None:
                    for want, got in zip(goals, batch.goals):
                        assert got.cpu().numpy().tobytes() == want.tobytes(), where
                _, got_sets, got_scratch = snapshot(search)
                at = next(i for i, p in enumerate(search._parts) if p.domain == batch.domain)
                for name, a in sets[at].items():
                    assert a.tobytes() == got_sets[at][name].tobytes(), (where, name)
                assert_scratch(scratch, got_scratch, search, where)
            return values

        ref.step(of_reference)
        search.step(of_search)
        assert not seen, (step, "domains that the search did not value", sorted(seen))
        assert_searches(ref, search, f"after step {step}")
        if after:
            after(ref)
        step += 1
        assert step < 3000
    assert search.running == 0
    want, got = ref.result(), search.result()
    for name in RESULT[:-1]:
        assert np.array_equal(getattr(want, name), getattr(got, name).cpu().numpy()), name
    assert got.plans() == want.plans()
    for a, b in zip(want.paths(40), got.paths(40)):
        assert np.array_equal(a, b.cpu().numpy())
    if expect:
        assert expect(want), want
    return ref, search


def _to(value, device):
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_to(v, device) for v in value)
    value = np.asarray(value)
    return torch.from_numpy(value.view(np.int64) if value.dtype == np.uint64 else value).to(device)


def ids(n, k):
    """The instances of n searches over k: all of them, several times, not in blocks."""
    return ((np.arange(n) * 7 + 1) % k).astype(np.int32)


CASES = [("beam", "state", {}), ("gbfs", "state", {}), ("astar", "state", {}),
         ("astar", "state", {"weight": 2.5, "reopen": False}), ("beam", "action", {}), ("gbfs", "action", {}),
         ("astar", "action", {}), ("beam", "policy", {}), ("gbfs", "policy", {})]


@pytest.mark.parametrize("algorithm, scores, extra", CASES)
@pytest.mark.parametrize("device", DEVICES)
def test_every_array_as_the_numpy_search_step_for_step(device, algorithm, scores, extra):
    table = blocks_table()
    start = {"task_ids": ids(6, 2)}
    lockstep(table, algorithm, device_of(device), dict(searches=6, width=4, max_states=150, scores=scores, **extra),
             start=start)
    # capacities that stop rounds in the middle, and every budget
    tight = dict(searches=6, width=3, max_states=40, scores=scores, parents=5, successors=40, **extra)
    if scores == "state":
        tight["evaluations"] = 11
    lockstep(table, algorithm, device_of(device), tight, start=start)
    lockstep(table, algorithm, device_of(device),
             dict(searches=6, width=4, max_states=300, max_expanded=7, scores=scores, **extra), start=start)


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
    suite = rl.TaskSuite([rl.TaskTable([t]) for t in tasks])
    widths = [t.numeric_words for t in suite.tables]
    assert widths[1] == widths[3] == 0 < widths[0] < widths[2] == suite.numeric_words
    return suite


@pytest.mark.parametrize("algorithm, scores", [("beam", "state"), ("astar", "state"), ("gbfs", "action"),
                                               ("beam", "policy")])
@pytest.mark.parametrize("device", DEVICES)
def test_a_suite_of_numeric_and_propositional_domains(device, algorithm, scores):
    suite = numeric_suite()
    options = dict(searches=9, width=4, max_states=120, scores=scores)
    start = {"task_ids": ids(9, 4)}
    ref, search = lockstep(suite, algorithm, device_of(device), options, start=start)
    assert len(search._parts) == 4
    # the same searches again in the same arrays, then fewer domains
    for again in (start, {"task_ids": np.full(9, 2, np.int32)}):
        want = ref.run(lambda b: hashed(on_host(b)).numpy(), **again)
        got = search.run(hashed, task_ids=_to(again["task_ids"], device_of(device)), check_every=3)
        for name in RESULT[:-1]:
            assert np.array_equal(getattr(want, name), getattr(got, name).cpu().numpy()), name
        assert got.plans() == want.plans()


@pytest.mark.parametrize("algorithm", ["beam", "astar"])
@pytest.mark.parametrize("device", DEVICES)
def test_start_states_and_goal_masks_on_the_device(device, algorithm):
    task = load("blocks", "probBLOCKS-8-0")
    table = rl.TaskTable([task])
    starts = [task.initial_state]
    for i in range(5):
        actions = starts[-1].applicable_actions()
        starts.append(starts[-1].apply(actions[i % len(actions)]))
    rows = np.asarray(task.encode(starts), np.uint64)
    goal = [list(task.state([task.atom("on", a, b)]).words) for a, b in (("a", "b"), ("c", "d"), ("e", "f"))]
    pos = np.array([g + [0] * (table.words - len(g)) for g in goal] * 2, np.uint64)
    lockstep(table, algorithm, device_of(device), dict(searches=6, width=4, max_states=200),
             start={"states": rows, "goals": (pos, np.zeros_like(pos))},
             expect=lambda r: (r.status == rl.BatchSearchResult.SOLVED).any())


@pytest.mark.parametrize("scores", ["action", "policy"])
@pytest.mark.parametrize("domains", [("blocks",), ("gripper", "blocks", "counters")])
@pytest.mark.parametrize("device", DEVICES)
def test_observations_and_the_values_of_targets(device, domains, scores):
    """An encoder whose action labels read the successor states, over one table and over a suite."""
    problems = {"blocks": "probBLOCKS-8-0", "gripper": "p01", "counters": "p02"}
    tables = [rl.TaskTable([load(d, problems[d])]) for d in domains]
    table = tables[0] if len(tables) == 1 else rl.TaskSuite(tables)
    encoders = [gains_encoder(t) for t in tables]
    options = dict(searches=2 * len(tables), width=4, max_states=100, scores=scores,
                   observation=encoders[0] if len(tables) == 1 else encoders)
    device = device_of(device)
    reference, seen = {}, []

    def of_targets(batch):
        obs = batch.obs
        entity = obs.target_entity
        entity = torch.as_tensor(np.array(entity)) if isinstance(entity, np.ndarray) else entity
        slots = torch.arange(len(entity), device=entity.device)
        return ((slots * 7 + entity.long()) % 5).to(torch.float32) * (-0.25 if scores == "policy" else 1.0)

    ref = rl.BatchSearch(table, "gbfs", **options)
    search = rt.BatchSearch(table, "gbfs", device=device, **options)
    start = {"task_ids": ids(2 * len(tables), len(tables))}
    ref.reset(**start)
    search.reset(task_ids=_to(start["task_ids"], device))
    for step in range(12):
        if not ref.running:
            break

        def of_reference(batch):
            values = batch.scores_of_targets(of_targets(batch).numpy())
            live = int(batch.actions.offsets[int(batch.count[0])])
            reference[batch.domain] = (np.array(batch.obs.relation_offsets), np.array(batch.obs.target_entity),
                                       values[:live].copy())
            return values

        def of_search(batch):
            if not seen:
                with pytest.raises(ValueError, match="one value per target slot"):
                    batch.scores_of_targets(of_targets(batch)[:-1])
            values = batch.scores_of_targets(of_targets(batch))
            assert values.shape == batch.actions.schema.shape and values.device == batch.actions.schema.device
            if batch.domain in reference:
                offsets, entity, want = reference.pop(batch.domain)
                assert np.array_equal(batch.obs.relation_offsets.cpu().numpy(), offsets), step
                assert np.array_equal(batch.obs.target_entity.cpu().numpy()[:len(entity)], entity), step
                assert np.array_equal(values.cpu().numpy()[:len(want)], want), step
                seen.append(batch.domain)
            return values

        ref.step(of_reference)
        search.step(of_search)
        assert not reference
        assert_searches(ref, search, step)
    assert set(seen) == set(range(len(tables)))


class Network(torch.nn.Module):
    """A small relational network: a value per target of an observation. Its weights and every sum are multiples of a
    power of two that float32 holds exactly, so that its values do not depend on the order of the device's sums."""

    def __init__(self, relations, width=8, positions=8, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)

        def weights(*shape):
            return torch.nn.Parameter(torch.randint(-2, 3, shape, generator=generator).float() / 4)

        self.relation, self.read, self.write = weights(relations, width), weights(positions, width), weights(positions,
                                                                                                             width)
        self.out = weights(width)

    def forward(self, batch):
        obs = batch.obs
        columns = encoding.tuple_columns(obs)
        args = obs.relation_args.long()
        used = columns.live[:, None]
        entities = self.relation.new_zeros((obs.entity_role.shape[0], self.out.shape[0]))
        read = torch.where(used, self.read[columns.position] + self.relation[columns.relation], 0)
        tuples = args.shape[0] + obs.num_graphs * obs.num_relations
        messages = read.new_zeros((tuples, read.shape[1])).index_add(0, columns.tuple, read).clamp(-8, 8)
        answer = torch.where(used, messages[columns.tuple] * self.write[columns.position], 0)
        entities = entities.index_add(0, args, answer)
        values = entities[obs.target_entity.long()].matmul(self.out).clamp(-64, 64)
        values = values.abs() if batch.scores == "action" else -values.abs() / 64
        return batch.scores_of_targets(values)


def network_search(device, algorithm="beam", domains=("blocks",), **options):
    problems = {"blocks": "probBLOCKS-8-0", "gripper": "p01"}
    tables = [rl.TaskTable([load(d, problems[d])]) for d in domains]
    table = tables[0] if len(tables) == 1 else rl.TaskSuite(tables)
    encoders = [encoding.FlatRelationEncoder(t, targets=("action",)) for t in tables]
    options = {"searches": 4, "width": 3, "max_states": 120, "scores": "action", **options}
    search = rt.BatchSearch(table, algorithm, device=device,
                            observation=encoders[0] if len(tables) == 1 else encoders, **options)
    networks = [Network(len(e.relation_names), seed=i).to(device) for i, e in enumerate(encoders)]
    return search, lambda batch: networks[batch.domain](batch), networks


def results_of(search, result):
    return [getattr(result, name).cpu().numpy().tobytes() for name in RESULT], result.plans()


@pytest.mark.parametrize("domains", [("blocks",), ("blocks", "gripper")])
@pytest.mark.parametrize("algorithm", ["beam", "astar"])
def test_a_network_on_the_device_as_on_the_cpu(algorithm, domains):
    device = gpu_device()
    start = ids(4, len(domains))
    results = []
    for where in (torch.device("cpu"), device):
        search, fn, _ = network_search(where, algorithm, domains)
        results.append(results_of(search, search.run(fn, task_ids=torch.from_numpy(start).to(where))))
    assert results[0] == results[1]


def test_steps_results_and_paths_do_not_wait():
    device = gpu_device()
    table = blocks_table()
    alive = []  # (the end of a search waits for the device, which the guard counts)
    for algorithm, scores, extra in CASES:
        options = dict(searches=4, width=4, max_states=80, scores=scores, **extra)
        search = rt.BatchSearch(table, algorithm, device=device, **options)
        alive.append(search)
        ref = rl.BatchSearch(table, algorithm, **options)
        want = ref.run(lambda b: hashed(on_host(b)).numpy(), task_ids=ids(4, 2))
        search.reset(task_ids=ids(4, 2))
        with no_host_waits(first=True):
            search.step(hashed)
        with no_host_waits():
            for _ in range(200):
                search.step(hashed)
            result = search.result()
            paths = result.paths(40)
            alive.append(result)
            assert repr(result).startswith("BatchSearchResult(4 searches")
            assert len(result) == 4
        for name in RESULT[:-1]:
            assert np.array_equal(getattr(want, name), getattr(result, name).cpu().numpy()), (algorithm, scores, name)
        for a, b in zip(want.paths(40), paths):
            assert np.array_equal(a, b.cpu().numpy())


@pytest.mark.parametrize("domains", [("blocks",), ("blocks", "gripper")])
def test_steps_with_a_network_do_not_wait(domains):
    device = gpu_device()
    search, fn, _ = network_search(device, domains=domains)
    search.reset(task_ids=ids(4, len(domains)))
    with no_host_waits(first=True):
        search.step(fn)
    with no_host_waits():
        for _ in range(20):
            search.step(fn)
        search.result()


@pytest.mark.parametrize("device", DEVICES)
def test_stepping_after_an_exception_of_the_function(device):
    device = device_of(device)
    table = blocks_table()
    for scores in ("state", "action"):
        for algorithm in ("beam", "gbfs", "astar"):
            options = dict(searches=3, width=4, max_states=120, scores=scores, parents=5, successors=64)
            plain = rt.BatchSearch(table, algorithm, device=device, **options)
            want = results_of(plain, plain.run(hashed, task_ids=ids(3, 2)))
            search = rt.BatchSearch(table, algorithm, device=device, **options)
            search.reset(task_ids=ids(3, 2))
            calls = [0]

            def flaky(batch):
                calls[0] += 1
                if calls[0] % 3 == 2:
                    raise KeyError("not now")
                return hashed(batch)

            for _ in range(4000):
                if not search.running:
                    break
                try:
                    search.step(flaky)
                except KeyError:
                    pass
            assert results_of(search, search.result()) == want, (scores, algorithm)


@pytest.mark.jax_on_cpu
def test_an_encoder_of_successor_states_neither_waits_nor_needs_the_host_in_a_capture():
    device = gpu_device()
    tables = [rl.TaskTable([load("blocks", "probBLOCKS-8-0")]), rl.TaskTable([load("gripper", "p01")])]
    suite = rl.TaskSuite(tables)
    encoders = [gains_encoder(t) for t in tables]
    options = dict(searches=4, width=3, max_states=60, scores="action", observation=encoders)

    def fn(batch):
        entity = batch.obs.target_entity.long()
        slots = torch.arange(len(entity), device=entity.device)
        return batch.scores_of_targets(((slots * 7 + entity) % 5).to(torch.float32))

    start = torch.from_numpy(ids(4, 2)).to(device)
    eager = rt.BatchSearch(suite, "gbfs", device=device, **options)
    want = results_of(eager, eager.run(fn, task_ids=start))
    eager.reset(task_ids=start)
    with no_host_waits():
        for _ in range(5):
            eager.step(fn)
        eager.result()
    search = rt.BatchSearch(suite, "gbfs", device=device, **options)
    search.reset(task_ids=start)
    captured = search.capture(fn, steps=4)
    assert results_of(search, captured.run(task_ids=start)) == want


# ------------------------------------------------------------------------------------------------ capture


def captured_as_eager(device, make, start, steps=3, replays=4):
    """A captured search and an eager one side by side; returns the captured search and its graph."""
    search, fn = make()
    eager, eager_fn = make()
    search.reset(**start)
    eager.reset(**start)
    before = snapshot(search)
    captured = search.capture(fn, steps=steps)
    after = snapshot(search)
    for name, a in before[0].items():  # a capture changes no search
        assert a.tobytes() == after[0][name].tobytes(), name
    assert search.running == eager.running
    for k in range(replays):
        with no_host_waits():
            captured.replay()
            for _ in range(steps):
                eager.step(eager_fn)
        for name, a in eager._search_arrays.items():
            if name != "table":
                assert torch.equal(a, search._search_arrays[name]), (k, name)
    return search, captured


@pytest.mark.jax_on_cpu
@pytest.mark.parametrize("algorithm, scores", [("beam", "state"), ("astar", "state"), ("gbfs", "action"),
                                               ("beam", "policy")])
def test_captured_steps_equal_eager_steps(algorithm, scores):
    device = gpu_device()
    table = blocks_table()

    def make():
        return rt.BatchSearch(table, algorithm, device=device, searches=5, width=3, max_states=150,
                              scores=scores), hashed

    search, captured = captured_as_eager(device, make, {"task_ids": ids(5, 2)})
    ref = rl.BatchSearch(table, algorithm, searches=5, width=3, max_states=150, scores=scores)
    for again in (ids(5, 2), np.ones(5, np.int32)):
        want = ref.run(lambda b: hashed(on_host(b)).numpy(), task_ids=again)
        got = captured.run(task_ids=again)
        for name in RESULT[:-1]:
            assert np.array_equal(getattr(want, name), getattr(got, name).cpu().numpy()), name
        assert got.plans() == want.plans()


@pytest.mark.jax_on_cpu
@pytest.mark.parametrize("domains", [("blocks",), ("blocks", "gripper")])
def test_a_captured_network_reads_its_parameters_where_they_are(domains):
    device = gpu_device()
    start = torch.from_numpy(ids(4, len(domains))).to(device)
    search, fn, networks = network_search(device, domains=domains)
    eager, eager_fn, others = network_search(device, domains=domains)
    search.reset(task_ids=start)
    captured = search.capture(fn, steps=2)
    first = results_of(search, captured.run(task_ids=start, check_every=4))
    assert first == results_of(eager, eager.run(eager_fn, task_ids=start))
    with torch.no_grad():
        for network in (*networks, *others):
            for p in network.parameters():
                p.mul_(-1).add_(0.25)
    second = results_of(search, captured.run(task_ids=start))
    assert second == results_of(eager, eager.run(eager_fn, task_ids=start))
    assert second != first


@pytest.mark.jax_on_cpu
def test_a_capture_is_of_the_searches_that_it_was_made_for():
    device = gpu_device()
    suite = rl.TaskSuite([rl.TaskTable([load("blocks", "probBLOCKS-8-0")]), rl.TaskTable([load("gripper", "p02")])])
    search = rt.BatchSearch(suite, "beam", device=device, searches=4, width=3, max_states=80)
    with pytest.raises(ValueError, match="mymyr: BatchSearch: capture: reset the searches first"):
        search.capture(hashed)
    search.reset(task_ids=[0, 1, 0, 1])
    captured = search.capture(hashed, steps=2)
    captured.run(task_ids=[1, 0, 1, 0])
    for other in ({"task_ids": [0, 0, 0, 1]}, {"task_ids": [0, 1, 0, 1], "goals": (
            np.zeros((4, suite.words), np.uint64), np.zeros((4, suite.words), np.uint64))}):
        with pytest.raises(ValueError, match="mymyr: .*capture again"):
            captured.run(**other)
    search.reset(task_ids=[0, 1, 0, 1])
    captured.replay()
    # a table of one domain needs no reset before its capture
    alone = rt.BatchSearch(blocks_table(), "gbfs", device=device, searches=3, width=2, max_states=60)
    graph = alone.capture(hashed, steps=4)
    want = rl.BatchSearch(blocks_table(), "gbfs", searches=3, width=2, max_states=60).run(
        lambda b: hashed(on_host(b)).numpy(), task_ids=[0, 1, 1])
    got = graph.run(task_ids=[0, 1, 1])
    assert np.array_equal(want.expanded, got.expanded.cpu().numpy()) and got.plans() == want.plans()


@pytest.mark.parametrize("algorithm, scores", [("beam", "action"), ("gbfs", "action"), ("astar", "action"),
                                               ("beam", "policy")])
@pytest.mark.parametrize("device", DEVICES)
def test_searches_that_end_at_their_start(device, algorithm, scores):
    # every state satisfies the empty goal, none a goal of every atom: every other search is solved by the reset, and
    # max_expanded=0 ends the others without a row, so that the NumPy search never takes a value
    table = blocks_table()
    atoms = table.tasks[0].num_atoms
    every = np.array([sum(1 << k for k in range(atoms) if k // 64 == w) for w in range(table.words)], np.uint64)
    goal = np.zeros((4, table.words), np.uint64)
    goal[1::2] = every
    start = {"task_ids": ids(4, 2), "goals": (goal, np.zeros_like(goal))}
    for max_expanded in (0, None):
        lockstep(table, algorithm, device_of(device),
                 dict(searches=4, width=3, max_states=40, scores=scores, max_expanded=max_expanded), start=start)


@pytest.mark.parametrize("scores", ["state", "action", "policy"])
@pytest.mark.parametrize("algorithm", ["beam", "gbfs"])
@pytest.mark.parametrize("device", DEVICES)
def test_several_actions_between_two_states_on_the_device(device, algorithm, scores):
    # three actions of different costs lead from a place to its neighbour: the cost of a plan takes the cheapest, also
    # after the state got another parent
    table = rl.as_table(travel())
    for width in (3, 20):
        lockstep(table, algorithm, device_of(device), dict(searches=2, width=width, max_states=600, scores=scores))


def shortcuts(places, seed):
    """Places with a road between every two: the road to the next place costs 1, one that skips places costs less the
    later it starts and one back much more, so that A* lowers the cost of its open states again and again."""
    rng = random.Random(seed)
    names = [f"q{i}" for i in range(places)]
    facts = []
    for i in range(places):
        for j in range(places):
            if i != j:
                length = 1 if j == i + 1 else 1000 - 7 * i + rng.choice([0, 0, 1]) if j > i else 5000
                facts.append(f"(road {names[i]} {names[j]}) (= (length {names[i]} {names[j]}) {length})")
    domain = """(define (domain shortcuts) (:requirements :strips :action-costs)
      (:predicates (at ?l) (road ?a ?b) (never)) (:functions (total-cost) (length ?a ?b))
      (:action drive :parameters (?a ?b) :precondition (and (at ?a) (road ?a ?b))
        :effect (and (not (at ?a)) (at ?b) (increase (total-cost) (length ?a ?b))))
      (:action stay :parameters (?a) :precondition (and (at ?a) (never)) :effect (never)))"""
    problem = f"""(define (problem p) (:domain shortcuts) (:objects {' '.join(names)})
      (:init (at q0) (= (total-cost) 0) {' '.join(facts)}) (:goal (never)) (:metric minimize (total-cost)))"""
    return task_from_strings(domain, problem)


@pytest.mark.parametrize("width, max_expanded, parents", [(1, 16, None), (3, 20, 1)])
@pytest.mark.parametrize("device", DEVICES)
def test_a_full_array_of_replaced_open_list_entries(device, width, max_expanded, parents):
    # max_states=18 entries at most are kept of the open-list entries that cheaper paths replaced
    most = []
    stale = 14  # the control word of their number (rl::batch_search)
    lockstep(rl.as_table(shortcuts(16, 0)), "astar", device_of(device),
             dict(searches=2, width=width, max_states=18, max_expanded=max_expanded, parents=parents),
             after=lambda ref: most.append(int(ref._search_arrays["control"][:, stale].max())))
    assert max(most) == 18


@pytest.mark.parametrize("big, small, big_first", [(280, 300, True), (560, 10, False)])
def test_a_step_with_more_successors_than_int32_offsets_count(big, small, big_first):
    # 8 million successors per big state: the successors of the first step pass 2^31, where the int32 offsets turn
    # negative, and in the second case 2^32, where they saturate
    device = gpu_device()
    table = rl.TaskTable([wide("set", "(flag)", 2, arity=3), wide("set", "(flag)", 200, arity=3)])
    large = np.arange(big + small) < big if big_first else np.arange(big + small) >= small
    successors = 1 << 16
    search = rt.BatchSearch(table, "gbfs", device=device, searches=big + small, width=1, max_states=10,
                            parents=big + small, successors=successors)
    search.reset(task_ids=torch.from_numpy(large.astype(np.int32)).to(device))
    # the independent evaluation: the search of the small instance alone on the host
    alone = rl.BatchSearch(table, "gbfs", searches=1, width=1, max_states=10)
    alone.reset(task_ids=[0])

    def step_both():
        search.step(lambda batch: torch.zeros(len(batch.states), device=device))
        alone.step(lambda batch: np.zeros(len(batch.states), np.float32))

    step_both()  # the start states get their values
    step_both()  # the first expansion
    result, want = search.result(), alone.result()
    status, expanded = result.status.cpu().numpy(), result.expanded.cpu().numpy()
    failed = np.zeros(big + small, bool)
    if big_first:  # the first parent alone has more successors than a step takes, and no other fits behind it
        failed[0] = True
        assert not expanded.any()
    else:  # the small searches' parents come first and fit; the big ones wait
        assert not expanded[large].any() and want.expanded[0] == 1
        for name in ("expanded", "generated", "evaluations", "states"):
            assert (getattr(result, name).cpu().numpy()[~large] == getattr(want, name)[0]).all(), name
    assert (status == np.where(failed, result.FAILED, result.RUNNING)).all()
    if big_first:
        with pytest.raises(ValueError, match=f"mymyr: BatchSearch: .*successors={successors}"):
            result.check()


def test_more_parents_than_one_pass_of_the_expansion_wait_and_are_not_captured():
    device = gpu_device()
    table = blocks_table()

    def make(parents):
        search = rt.BatchSearch(table, "beam", device=device, searches=2, width=3, max_states=50, successors=1000,
                                parents=parents)
        search.reset(task_ids=[0, 1])
        return search

    search = make(3_000_000)
    assert search._parts[0].sync
    message = r"mymyr: BatchSearch: capture: .*chunks of views; give parents= at most (\d+); use run\(\)"
    with pytest.raises(ValueError, match=message) as refused:
        search.capture(hashed)
    most = int(re.search(message, str(refused.value)).group(1))
    assert not make(most)._parts[0].sync and make(most + 1)._parts[0].sync


# ------------------------------------------------------------------------------------------------ inference mode


@pytest.mark.needs_gil  # (a custom op under inference mode loads torch._dynamo)
@pytest.mark.parametrize("device", DEVICES)
def test_searches_go_between_inference_mode_and_outside_it(device):
    device = device_of(device)
    search, fn, _ = network_search(device)
    want = results_of(search, search.run(fn))
    # first stepped in inference mode; then made, and reset, in it
    first, _, _ = network_search(device)
    with torch.inference_mode():
        assert results_of(first, first.run(fn)) == want
        made, _, _ = network_search(device)
        made.reset()
    assert results_of(first, first.run(fn)) == want
    while made.running:
        made.step(fn)
    assert results_of(made, made.result()) == want
    with torch.inference_mode():
        assert results_of(made, made.run(fn)) == want


@pytest.mark.needs_gil  # (as above)
def test_captures_go_between_inference_mode_and_outside_it():
    device = gpu_device()
    search, fn, _ = network_search(device)
    want = results_of(search, search.run(fn))
    inner, _, _ = network_search(device)
    with torch.inference_mode():
        inner.reset()
        inside = inner.capture(fn, steps=2)
        assert results_of(inner, inside.run()) == want
    assert results_of(inner, inside.run()) == want
    outside = search.capture(fn, steps=2)
    with torch.inference_mode():
        assert results_of(search, outside.run()) == want


@pytest.mark.jax_on_cpu
def test_a_capture_leaves_the_generators_as_they_are():
    device = gpu_device()
    search = rt.BatchSearch(blocks_table(), "beam", device=device, searches=4, width=3, max_states=100)
    search.reset(task_ids=ids(4, 2))

    def noisy(batch):
        return hashed(batch) + torch.rand(len(batch.states), device=device) + torch.rand(()).item()

    torch.manual_seed(7)
    before = torch.get_rng_state(), torch.cuda.get_rng_state(device)
    search.capture(noisy, steps=2)
    assert torch.equal(torch.get_rng_state(), before[0])
    assert torch.equal(torch.cuda.get_rng_state(device), before[1])


@pytest.mark.jax_on_cpu
def test_a_capture_of_halted_searches_keeps_what_they_need():
    device = gpu_device()
    search, fn, _ = network_search(device)
    want = results_of(search, search.run(fn))
    large = search.obs_capacities
    search.obs_capacities = dict(large, args=24)
    search.reset()
    search.step(fn)
    with pytest.raises(ValueError, match=r"needs args=\d+ \(obs_capacities has 24\)") as before:
        search.running
    captured = search.capture(fn, steps=1)
    captured.replay()
    with pytest.raises(ValueError) as after:
        search.running
    assert str(after.value) == str(before.value)
    search.obs_capacities = large
    while search.running:
        search.step(fn)
    assert results_of(search, search.result()) == want


@pytest.mark.needs_gil  # (a default device loads torch._dynamo)
def test_an_observation_that_does_not_fit_on_the_cpu_under_another_default_device():
    search, fn, _ = network_search(torch.device("cpu"))
    search.obs_capacities = dict(search.obs_capacities, args=24)
    search.reset()
    # (tensors made without a device would be on the default device, here one without data)
    with torch.device("meta"), pytest.raises(ValueError, match=r"needs args=\d+ \(obs_capacities has 24\)"):
        while search.running:
            search.step(fn)
    assert int(search._parts[0].set_arrays["batch_control"][0])  # the halt word of the engine


# ------------------------------------------------------------------------------------------------ the host's tables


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
    device = gpu_device()
    table = rl.as_table(deep_condition())
    options = dict(searches=3, width=3, max_states=60, scores=scores)
    ref, search = lockstep(table, algorithm, device, options)
    assert search._parts[0].sync
    with pytest.raises(ValueError, match=r"mymyr: BatchSearch: capture: .*needs the host.*use run\(\)"):
        search.capture(hashed)


@pytest.mark.parametrize("algorithm, scores", [("beam", "state"), ("gbfs", "action"), ("astar", "state")])
@pytest.mark.parametrize("name", ["one", "several"])
def test_numeric_tables_step_without_a_wait_and_capture(name, algorithm, scores):
    device = gpu_device()
    table = rl.as_table(tanks()) if name == "one" else numeric_levels_task.table((2, 4, 3), "i32")
    options = dict(searches=3, width=3, max_states=60, scores=scores, costs="unit")
    start = {"task_ids": ids(3, len(table))}
    ref, search = lockstep(table, algorithm, device, options, start=start)
    assert not any(part.sync for part in search._parts)
    want = results_of(search, search.result())
    moved = {k: _to(v, device) for k, v in start.items()}
    search.reset(**moved)
    search.step(hashed)  # the first step on the stream uploads the tables
    with no_host_waits():
        search.step(hashed)
    captured = search.capture(hashed, steps=2)
    search.reset(**moved)
    with no_host_waits():
        captured.replay()
    assert results_of(search, captured.run(**moved)) == want


def test_a_value_past_int32_fails_the_search():
    device = gpu_device()
    table = rl.as_table(past_int32())
    search = rt.BatchSearch(table, "beam", device=device, searches=3, width=2, max_states=20)
    result = search.run(hashed)
    assert np.all(result.status.cpu().numpy() == rl.BatchSearchResult.FAILED)
    with pytest.raises(OverflowError, match="not an int32"):
        result.check()
    look = rt.IwLookahead(table, searches=3, max_nodes=10, device=device)
    with pytest.raises(OverflowError, match="not an int32"):
        look().check()


# ------------------------------------------------------------------------------------------------ observations


@pytest.mark.parametrize("device", DEVICES)
def test_an_observation_that_does_not_fit_halts_until_the_capacities_are_larger(device):
    device = device_of(device)
    search, fn, _ = network_search(device)
    want = results_of(search, search.run(fn))
    large = search.obs_capacities
    small = dict(large, args=24)
    search.obs_capacities = small
    message = r"mymyr: BatchSearch: an observation needs .*; set search.obs_capacities to larger ones"
    with pytest.raises(ValueError, match=message):
        search.run(fn)
    if device.type == "cuda":
        calls = []

        def counted(batch):
            calls.append(1)
            return fn(batch)

        with no_host_waits():  # halted searches step without a wait and stay as they are
            search.step(counted)
            search.step(counted)
        assert len(calls) == 2
    with pytest.raises(ValueError, match=message):
        search.step(fn)
        search.running
    search.obs_capacities = large
    while search.running:
        search.step(fn)
    assert results_of(search, search.result()) == want


@pytest.mark.parametrize("device", DEVICES)
def test_static_capacities_that_do_not_fit_are_named(device):
    """An observation with shared statics: the error names the capacity of the static blocks and the size needed."""
    device = device_of(device)
    table = rl.TaskTable([load("gripper", "p01")])  # (its statics are the types of its objects)
    search = rt.BatchSearch(table, "beam", device=device, searches=2, width=4, max_states=100,
                            observation=encoding.FlatRelationEncoder(table, statics="shared"))
    want = results_of(search, search.run(hashed))
    large = search.obs_capacities
    search.obs_capacities = dict(large, static_args=1)
    search.reset()
    with pytest.raises(ValueError, match=r"needs static_args=\d+ \(obs_capacities has 1\)"):
        while search.running:
            search.step(hashed)
    search.obs_capacities = large
    while search.running:
        search.step(hashed)
    assert results_of(search, search.result()) == want


@pytest.mark.parametrize("device", DEVICES)
def test_a_batch_without_rows_fits_every_capacity(device):
    """Its rows are all padding, which here needs more than the searched instance does."""
    device = device_of(device)
    table, options, want = padded_by_a_larger_instance()
    search = rt.BatchSearch(table, "gbfs", device=device, **options)
    empty = []

    def atoms(batch):
        return ((batch.states[:, :, None] >> torch.arange(64, device=device)) & 1).sum((1, 2)).to(torch.float32)

    def counted(batch):
        empty.append(int(batch.count[0]) == 0)
        return atoms(batch)

    def check(result):
        assert result.status.tolist() == want.status.tolist() and result.expanded.tolist() == want.expanded.tolist()
        assert result.plans() == want.plans()

    check(search.run(counted, task_ids=[1]))
    if device.type == "cuda":  # a CPU search does not call the function for a batch without rows
        assert any(empty)
        check(search.capture(atoms, steps=4).run(task_ids=[1]))  # (a later run replaces the earlier result's trees)


# ------------------------------------------------------------------------------------------------ ops and arguments


@pytest.mark.needs_gil  # (opcheck loads torch._dynamo)
@pytest.mark.parametrize("device", DEVICES)
def test_the_ops_pass_opcheck(device):
    device = device_of(device)
    search = rt.BatchSearch(blocks_table(), "astar", device=device, searches=2, width=2, max_states=20)
    search.reset(task_ids=[0, 1])
    handle, tensors = search._parts[0].arrays
    torch.library.opcheck(torch.ops.mymyr.batch_search_advance.default, (handle, tensors, False))
    values = torch.zeros(search.evaluations, device=device)
    torch.library.opcheck(torch.ops.mymyr.batch_search_supply.default, (handle, tensors, values))
    torch.library.opcheck(torch.ops.mymyr.batch_search_supply.default,
                          (handle, tensors, values, torch.zeros(1, dtype=torch.int64, device=device)))
    L = search._search_arrays["binding"].shape[2]

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.int32, device=device)

    torch.library.opcheck(torch.ops.mymyr.batch_search_paths.default,
                          (handle, tensors, zeros(2), zeros(2, 5), zeros(2, 5, L), zeros(2, 5), zeros(2), zeros(2, 5)))
    with pytest.raises(ValueError, match="the values must be a contiguous float32 tensor"):
        torch.ops.mymyr.batch_search_supply(handle, tensors, values[:-1])
    with pytest.raises(ValueError, match="takes the .* arrays of its searches"):
        torch.ops.mymyr.batch_search_advance(handle, tensors[:-1], False)


@pytest.mark.parametrize("device", DEVICES)
def test_arguments_and_values_are_checked(device):
    device = device_of(device)
    table = blocks_table()
    with pytest.raises(ValueError, match="mymyr: .*must be a CPU or a CUDA device"):
        rt.BatchSearch(table, "beam", device="meta", searches=2, max_states=20)
    search = rt.BatchSearch(table, "beam", device=device, searches=2, width=2, max_states=20)
    with pytest.raises(ValueError, match="mymyr: BatchSearch: .*reset"):
        search.step(hashed)
    search.reset(task_ids=[0, 1])
    for bad in (torch.zeros(search.evaluations + 1, device=device), np.zeros(search.evaluations, np.float32),
                torch.zeros(search.evaluations, dtype=torch.bool, device=device)):
        with pytest.raises(ValueError, match="mymyr: BatchSearch: the function must return a tensor"):
            search.step(lambda batch, bad=bad: bad)
    held = len(search._handles)
    for _ in range(3):  # starts that are refused leave nothing registered, and searches that start again
        with pytest.raises(ValueError, match="mymyr: "):
            search.reset(task_ids=[0, 1], states=np.zeros((2, table.words - 1), np.uint64))
        assert len(search._handles) <= held
    search.reset(task_ids=[0, 1])
    assert len(search._handles) == held
    # integers and a column are values too
    search.step(lambda batch: torch.ones((search.evaluations, 1), dtype=torch.int64, device=device))
    if device.type == "cpu":
        with pytest.raises(ValueError, match="mymyr: BatchSearch: capture: CUDA graphs capture searches on a CUDA"):
            search.capture(hashed)
    else:
        with pytest.raises(ValueError, match="mymyr: BatchSearch: pool runs the searches on the CPU"):
            rt.BatchSearch(table, "beam", device=device, searches=2, max_states=20, pool=rl.ThreadPool(2))


def test_a_pool_runs_the_searches_of_the_cpu():
    table = blocks_table()
    options = dict(searches=5, width=3, max_states=100)
    plain = rt.BatchSearch(table, "beam", device="cpu", **options)
    pooled = rt.BatchSearch(table, "beam", device="cpu", pool=rl.ThreadPool(3), **options)
    results = [s.run(hashed, task_ids=ids(5, 2)) for s in (plain, pooled)]
    assert results_of(plain, results[0]) == results_of(pooled, results[1])
    want = rl.BatchSearch(table, "beam", **options).run(lambda b: hashed(on_host(b)).numpy(), task_ids=ids(5, 2))
    assert results[0].plans() == want.plans()
