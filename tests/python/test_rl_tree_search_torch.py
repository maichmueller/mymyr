"""mymyr.rl.torch.TreeSearch: on the CPU and on CUDA the searches, arrays and results of mymyr.rl.TreeSearch, step for
step; on CUDA steps and results without a wait for the device, capture into CUDA graphs, observations that do not fit
and the tables whose expansion needs the host. The CUDA cases skip without a device."""

import math

import numpy as np
import pytest

from mymyr import encoding, rl
from conftest import no_host_waits
from test_rl_batch_search import past_int32
from test_rl_batch_search_torch import deep_condition, assert_scratch, assert_searches, device_of, mixed, on_host, snapshot
from test_rl_table import gpu_device
from test_rl_tree_search import (ROADS, TASKS, TOLLS, TOWNS, break_arrays, from_strings, graph, gripper, load, tower,
                                 two_counters)
import numeric_levels_task

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")

DEVICES = ["cpu", "cuda"]
FIELDS = ("action", "schema", "binding", "value", "raw_value", "offsets", "goal_node", "simulations", "status",
          "truncated")
ROW_FIELDS = ("policy", "visits", "q")


def hashed(batch, masks=False, dtype=None):
    """(logits, value) from the state and the action alone, in torch, so that they are made on the batch's device
    without a wait; rows that no search reads get NaN."""
    h, live = mixed(batch._replace(scores="policy"))
    logits = (h % 9).to(torch.float32) / 4 - 1
    if masks:
        logits = torch.where(h % 7 == 3, -torch.inf, logits)
    logits = torch.where(live, logits, torch.nan)
    factors = torch.arange(1, batch.states.shape[1] + 1, device=batch.states.device) * 6364136223846793005
    of_state = ((batch.states * factors).sum(1) >> 40) & 0xFFFFFF
    value = (of_state % 128).to(torch.float32) / 128  # exact on every device
    value = torch.where(torch.arange(len(value), device=value.device) < batch.count, value, torch.nan)
    return logits, value if dtype is None else value.to(dtype)


def numpy_of(fn):
    return lambda batch: tuple(x.numpy() for x in fn(on_host(batch)))


def assert_results(want, got, where=""):
    for name in FIELDS:
        a, b = getattr(want, name), getattr(got, name).cpu().numpy()
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), (where, name, a, b)
    M = int(want.offsets[-1])
    for name in ROW_FIELDS:
        a, b = getattr(want, name), getattr(got, name).cpu().numpy()
        assert a.tobytes() == b[:M].tobytes() and not b[M:].any(), (where, name)


def lockstep(table, device, options, fn=hashed, start=None, expect=None):
    """Steps the NumPy search and the torch search together: the same batches, arrays and results."""
    start = start or {}
    ref = rl.TreeSearch(table, **options)
    search = rt.TreeSearch(table, device=device, **options)
    assert (search.max_edges, search.successors) == (ref.max_edges, ref.successors)
    ref.reset(**start)
    search.reset(**start)
    host, mine = ref._engine, search._engine
    assert_searches(host, mine, "after reset")
    step = 0
    while ref.running:
        seen: dict = {}

        def of_reference(batch, seen=seen):
            seen[batch.domain] = (snapshot(host), batch.states.copy(), np.array(batch.task_ids))
            return numpy_of(fn)(batch)

        def of_search(batch, seen=seen, step=step):
            out = fn(batch)
            if batch.domain in seen:  # (a device also calls for the domains without a row)
                (_, sets, scratch), states, task_ids = seen.pop(batch.domain)
                where = (step, batch.domain)
                assert batch.states.cpu().numpy().tobytes() == states.tobytes(), where
                assert np.array_equal(batch.task_ids.cpu().numpy(), task_ids), where
                _, got_sets, got_scratch = snapshot(mine)
                at = next(i for i, p in enumerate(mine._parts) if p.domain == batch.domain)
                for name, a in sets[at].items():
                    assert a.tobytes() == got_sets[at][name].tobytes(), (where, name)
                assert_scratch(scratch, got_scratch, mine, where)
            return out

        ref.step(of_reference)
        search.step(of_search)
        assert not seen, (step, "domains that the search did not value", sorted(seen))
        assert_searches(host, mine, f"after step {step}")
        step += 1
        assert step < 2000
    assert search.running == 0
    want, got = ref.result(), search.result()
    assert_results(want, got)
    for a, b in zip(want.paths(8), got.paths(8)):
        assert a.tobytes() == b.cpu().numpy().tobytes()
    if expect is not None:
        assert expect <= set(want.status.tolist()), want.status
    return ref, search


def task_table(domain, problem):
    return rl.TaskTable([load(domain, problem)])


def two_domains():
    return rl.TaskSuite([task_table("blocks", "probBLOCKS-8-0"), task_table("gripper", "p02")])


@pytest.mark.parametrize("domain, problem", TASKS)
def test_every_domain_as_the_numpy_search(domain, problem):
    table = task_table(domain, problem)
    lockstep(table, gpu_device(), dict(searches=3, simulations=12, max_edges=4096),
             fn=lambda b: hashed(b, masks=True), start={"seed": 3})


@pytest.mark.parametrize("options", [
    dict(simulations=24, considered=3, gamma=0.9, step_reward=-0.1, goal_reward=2.0, dead_end_reward=-1.0),
    dict(simulations=24, revisits="keep", visit_offset=10.0, value_scale=1.0),
    dict(simulations=16, max_depth=2),
    dict(simulations=0),
    dict(simulations=16, cost_weight=0.25, gamma=1.0),
])
@pytest.mark.parametrize("device", DEVICES)
def test_options_as_the_numpy_search(device, options):
    lockstep(task_table("logistics00", "probLOGISTICS-6-1"), device_of(device), dict(searches=5, **options),
             start={"seed": 2**63 + 5, "env_ids": np.arange(5) * 7, "draws": np.full(5, 2**40)})


@pytest.mark.parametrize("name", [[("s", "a"), ("a", "s"), ("a", "b"), ("s", "s")],
                                  [("s", "a"), ("s", "d"), ("a", "g"), ("a", "s")]])
@pytest.mark.parametrize("revisits", ["mask", "keep"])
def test_dead_ends_and_cycles_as_the_numpy_search(name, revisits):
    lockstep(rl.TaskTable([graph(name)]), gpu_device(),
             dict(searches=4, simulations=16, revisits=revisits, dead_end_reward=-1.0), start={"seed": 1})


@pytest.mark.parametrize("device", DEVICES)
def test_a_suite_of_two_domains_as_the_numpy_search(device):
    suite = two_domains()
    lockstep(suite, device_of(device), dict(searches=6, simulations=12), start={"task_ids": [1, 0, 1, 1, 0, 0]})


@pytest.mark.parametrize("device", DEVICES)
def test_start_states_and_goal_masks_as_the_numpy_search(device):
    table = task_table("blocks", "probBLOCKS-8-0")
    B = 6
    ids = np.zeros(B, np.int32)
    states = table.initial_states()[ids]
    for _ in range(3):
        x = rl.expand(table, states, ids)
        states = x.succ[x.offsets[:-1] + np.arange(B) % np.diff(x.offsets)]
    # goals of one atom that some successor makes true, and a goal that the start satisfies
    pos = np.zeros((B, table.words), np.uint64)
    for b in range(B - 1):
        pos[b, 0] = np.uint64(1) << np.uint64(b)
    pos[B - 1] = states[B - 1, :table.words]
    ref, _ = lockstep(table, device_of(device), dict(searches=B, simulations=16),
                      start={"states": states, "goals": (pos, np.zeros_like(pos)), "noise": False})
    result = ref.result()
    assert result.status[B - 1] == result.SOLVED and result.action[B - 1] == -1


@pytest.mark.parametrize("device", DEVICES)
def test_capacities_that_are_too_small_end_as_the_numpy_search(device):
    table = task_table("gripper", "p02")
    device = device_of(device)
    # the edges of a later node do not fit; the start's own do not fit
    lockstep(table, device, dict(searches=3, simulations=16, max_edges=20), expect={rl.TreeSearchResult.OUT_OF_STATES})
    lockstep(table, device, dict(searches=3, simulations=16, max_edges=2), expect={rl.TreeSearchResult.FAILED})
    # rows of a step: what does not fit waits; a state with more successors than a step holds fails
    lockstep(table, device, dict(searches=7, simulations=12, successors=13))
    ref, search = lockstep(table, device, dict(searches=3, simulations=8, successors=3),
                           expect={rl.TreeSearchResult.FAILED})
    with pytest.raises(ValueError, match="mymyr: TreeSearch: .*successors=3"):
        search.result().check()


@pytest.mark.parametrize("bad", [(math.nan, 0.5), (math.inf, 0.5), (0.0, math.nan), (0.0, -math.inf)])
@pytest.mark.parametrize("device", DEVICES)
def test_bad_logits_and_values_fail_as_the_numpy_search(device, bad):
    def fn(batch):
        logits, value = hashed(batch)
        return (torch.where(logits > 0.5, bad[0], logits) if bad[0] else logits,
                torch.full_like(value, bad[1]) if bad[1] != 0.5 else value)

    _, search = lockstep(task_table("gripper", "p02"), device_of(device), dict(searches=2, simulations=6), fn=fn,
                         expect={rl.TreeSearchResult.FAILED})
    with pytest.raises(ValueError, match="mymyr: TreeSearch: search 0: the function returned"):
        search.result().check()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_values_of_other_precisions_count_as_in_the_numpy_search(dtype):
    device = gpu_device()
    table = task_table("blocks", "probBLOCKS-8-0")
    ref = rl.TreeSearch(table, searches=4, simulations=16)
    search = rt.TreeSearch(table, searches=4, simulations=16, device=device)

    def numpy(batch):
        logits, value = hashed(on_host(batch), dtype=dtype)
        if dtype == torch.bfloat16:  # NumPy has no such type of its own
            ml_dtypes = pytest.importorskip("ml_dtypes")
            return logits.numpy(), value.float().numpy().astype(ml_dtypes.bfloat16)
        return logits.numpy(), value.numpy()

    assert_results(ref.run(numpy, seed=4), search.run(lambda b: hashed(b, dtype=dtype), seed=4))
    assert_searches(ref._engine, search._engine, dtype)


@pytest.mark.parametrize("domain, problem", [("counters", "p02"), ("triage", "p01"), ("features", "p04")])
def test_numeric_tables_step_without_a_wait_and_capture(domain, problem):
    _compare_captured(task_table(domain, problem), gpu_device(), dict(searches=3, simulations=12, max_edges=4096))


def test_a_numeric_table_of_two_instances():
    table = numeric_levels_task.table((2, 4, 3), "i32")
    start = {"task_ids": [1, 0, 2, 1]}
    lockstep(table, gpu_device(), dict(searches=4, simulations=10), start=start)
    _compare_captured(table, gpu_device(), dict(searches=4, simulations=10), start=start)


def test_tables_whose_expansion_needs_the_host():
    table = rl.as_table(deep_condition())
    _, search = lockstep(table, gpu_device(), dict(searches=3, simulations=10))
    assert search._engine._parts[0].sync
    with pytest.raises(ValueError, match=r"mymyr: TreeSearch: capture: .*needs the host.*use run\(\)"):
        search.capture(hashed)


def test_a_value_past_int32_fails_the_search():
    search = rt.TreeSearch(rl.as_table(past_int32()), searches=3, simulations=4, device=gpu_device())
    result = search.run(hashed)
    assert (result.status.cpu().numpy() == result.FAILED).all()
    with pytest.raises(OverflowError, match="not an int32"):
        result.check()


# ------------------------------------------------------------------------------------------------ waits and graphs


def _compare_captured(table, device, options, start=None, steps=None, fn=hashed, check=no_host_waits, then=None):
    """Eager and captured searches against the NumPy search, from ``start`` and then from ``then`` (default: the same
    starts, another seed), which one capture replays."""
    start = start or {}
    eager = rt.TreeSearch(table, device=device, **options)
    other = rt.TreeSearch(table, device=device, **options)
    other.reset(**start)  # (a capture fixes the instances of each domain and whether goals are given)
    captured = other.capture(fn, steps=steps)
    ref = rl.TreeSearch(table, **options)
    for seed, begin in ((5, start), (6, start if then is None else then)):
        given = dict(begin, seed=seed)
        want = ref.run(numpy_of(fn), **given)
        assert_results(want, eager.run(fn, **given), seed)
        assert_results(want, captured.run(**given), seed)
        assert_searches(ref._engine, eager._engine, seed)
        assert_searches(ref._engine, other._engine, seed)
    other.reset(**(start if then is None else then), seed=6)
    with check(device):
        for _ in range(-(-(other.simulations + 1) // captured.steps)):
            captured.replay()
        result = other.result()
        result.paths(4)
    assert_results(want, result, "replay")
    return captured


def test_steps_and_results_do_not_wait():
    device = gpu_device()
    table = two_domains()
    search = rt.TreeSearch(table, searches=5, simulations=10, device=device)
    env_ids = torch.arange(5, device=device)
    draws = torch.full((5,), 3, device=device)
    search.reset(task_ids=[0, 1, 0, 1, 1], seed=9, env_ids=env_ids, draws=draws)
    with no_host_waits(device):
        for _ in range(11):
            search.step(hashed)
        result = search.result()
        result.paths(6)
        repr(result)
    want = rl.TreeSearch(table, searches=5, simulations=10).run(numpy_of(hashed), task_ids=[0, 1, 0, 1, 1], seed=9,
                                                                 draws=np.full(5, 3))
    assert_results(want, result)


@pytest.mark.parametrize("steps", [None, 1, 4])
def test_captured_steps_equal_eager_steps(steps):
    captured = _compare_captured(task_table("blocks", "probBLOCKS-8-0"), gpu_device(),
                                 dict(searches=5, simulations=12), steps=steps)
    assert captured.steps == (13 if steps is None else steps)


def test_a_capture_of_a_suite_and_of_searches_that_wait():
    device = gpu_device()
    _compare_captured(two_domains(), device, dict(searches=4, simulations=8), start={"task_ids": [1, 0, 0, 1]})
    table = task_table("gripper", "p02")
    options = dict(searches=7, simulations=8, successors=13)
    search = rt.TreeSearch(table, device=device, **options)
    captured = search.capture(hashed)
    assert_results(rl.TreeSearch(table, **options).run(numpy_of(hashed)), captured.run())
    with pytest.raises(ValueError, match="mymyr: TreeSearch: capture: reset the searches first"):
        rt.TreeSearch(two_domains(), searches=2, device=device).capture(hashed)
    with pytest.raises(ValueError, match="mymyr: TreeSearch: capture: .*CUDA"):
        rt.TreeSearch(table, searches=2, device="cpu").capture(hashed)


def network(table, device, searches):
    encoder = encoding.FlatRelationEncoder(table, targets=("action",))
    weight = torch.nn.Parameter(torch.tensor(0.3, device=device))

    def fn(batch):
        entity = batch.obs.target_entity
        scores = batch.scores_of_targets((entity % 5).to(torch.float32) * weight)
        value = weight * torch.arange(searches, device=entity.device, dtype=torch.float32) * 0.25
        return scores, value

    return encoder, fn, weight


def test_a_network_on_the_device_as_on_the_cpu_and_in_a_capture():
    device = gpu_device()
    table = task_table("blocks", "probBLOCKS-8-0")
    results = {}
    for name in ("cpu", "cuda"):
        encoder, fn, weight = network(table, device_of(name), 4)
        search = rt.TreeSearch(table, searches=4, simulations=10, observation=encoder, device=device_of(name))
        results[name] = search.run(fn, seed=2)
        if name == "cuda":
            captured = search.capture(fn)
            first = captured.run(seed=2)
            for field in FIELDS + ROW_FIELDS:
                assert torch.equal(getattr(first, field), getattr(results[name], field)), field
            with torch.no_grad():
                weight.fill_(-1.0)  # the graph reads the parameter where it is
            second, eager = captured.run(seed=2), search.run(fn, seed=2)
            assert not torch.equal(second.policy, first.policy)
            assert torch.equal(second.policy, eager.policy) and torch.equal(second.visits, eager.visits)
    for field in ("action", "offsets", "visits"):
        assert torch.equal(getattr(results["cpu"], field), getattr(results["cuda"], field).cpu()), field
    assert device.type == "cuda"


@pytest.mark.parametrize("device", DEVICES)
def test_an_observation_that_does_not_fit_stops_until_the_capacities_grow(device):
    device = device_of(device)
    table = task_table("blocks", "probBLOCKS-8-0")
    encoder, fn, _ = network(table, device, 3)
    options = dict(searches=3, simulations=8, observation=encoder, device=device)
    want = rt.TreeSearch(table, **options).run(fn, seed=1)
    search = rt.TreeSearch(table, **options)
    full = dict(search.obs_capacities)
    search.obs_capacities = dict(full, args=4)
    with pytest.raises(ValueError, match="mymyr: TreeSearch: an observation needs .*args="):
        search.run(fn, seed=1)
    search.obs_capacities = full
    while search.running:
        search.step(fn)
    got = search.result()
    for field in FIELDS + ROW_FIELDS:
        assert torch.equal(getattr(want, field), getattr(got, field)), field


def assert_cut(want, got, rows):
    """A result of ``rows`` rows against the NumPy result of the same searches: the searches whose successors end past
    the rows are marked and have no rows, the others are as in NumPy."""
    cut = want.offsets[1:] > rows
    assert len(got.policy) == len(got.visits) == len(got.q) == rows and cut.any() and not cut.all()
    assert np.array_equal(got.truncated.cpu().numpy(), cut)
    for name in FIELDS[:-1]:
        assert getattr(want, name).tobytes() == getattr(got, name).cpu().numpy().tobytes(), name
    kept = int(want.offsets[:-1][cut].min())
    for name in ROW_FIELDS:
        a, b = getattr(want, name), getattr(got, name).cpu().numpy()
        assert a[:kept].tobytes() == b[:kept].tobytes() and not b[kept:].any(), name


@pytest.mark.parametrize("device", DEVICES)
def test_rows_of_the_results_that_do_not_fit_are_marked(device):
    device = device_of(device)
    table = task_table("gripper", "p02")
    want = rl.TreeSearch(table, searches=3, simulations=2).run(numpy_of(hashed))
    rows = int(want.offsets[-1]) - 2
    search = rt.TreeSearch(table, searches=3, simulations=2, result_rows=rows, device=device)
    assert search.result_rows == rows
    with pytest.warns(RuntimeWarning, match="mymyr: TreeSearch: the starts have .* result_rows="):
        result = search.run(hashed)
    assert_cut(want, result, rows)
    with pytest.raises(ValueError, match="mymyr: TreeSearch: the starts have .* result_rows="):
        result.check()


@pytest.mark.parametrize("device", DEVICES)
def test_wider_states_than_the_initial_ones_are_marked_with_the_default_sizes(device):
    device = device_of(device)
    table, state = tower(24)
    B = 4096  # 24 successors from the state, 1 from the initial one: more rows than the default `successors`
    start = {"states": np.repeat(state, B, 0), "seed": 1}
    want = rl.TreeSearch(table, searches=B, simulations=1, max_edges=64).run(numpy_of(hashed), **start)
    search = rt.TreeSearch(table, searches=B, simulations=1, max_edges=64, device=device)
    assert search.result_rows == search.successors < int(want.offsets[-1]) and not want.truncated.any()
    search.reset(**start)
    for _ in range(2):
        search.step(hashed)
    if device.type == "cuda":
        with no_host_waits(device):
            result = search.result()  # marks them without a wait
    else:
        result = search.result()
    while search.running:
        search.step(hashed)
    result = search.result()
    assert_cut(want, result, search.result_rows)
    with pytest.warns(RuntimeWarning, match="result_rows="):
        search.run(hashed, **start)
    wide = rt.TreeSearch(table, searches=B, simulations=1, max_edges=64, result_rows=int(want.offsets[-1]),
                         device=device)
    result = wide.run(hashed, **start)
    result.check()
    assert_results(want, result)


@pytest.mark.parametrize("zeroed", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_arrays_that_hold_no_tree_fail_the_search(device, zeroed):
    search = rt.TreeSearch(task_table("blocks", "probBLOCKS-8-0"), searches=3, simulations=12, device=device_of(device))
    search.reset(seed=1)
    for _ in range(3):
        search.step(hashed)
    break_arrays(search._engine._search_arrays, zeroed, lambda a: a.zero_())
    search.result().paths(8)  # ends
    for _ in range(search.simulations + 1):
        search.step(hashed)
    assert search.running == 0
    result = search.result()
    assert (result.status.cpu().numpy() == result.FAILED).all()
    with pytest.raises(ValueError, match="mymyr: TreeSearch: search 0: the search's arrays hold no tree"):
        result.check()


def test_a_value_past_int32_of_one_instance_ends_every_search_of_the_step():
    device = gpu_device()
    search = rt.TreeSearch(two_counters(), searches=4, simulations=12, device=device)
    assert (search.run(hashed, [0, 0, 0, 0], seed=1).status.cpu().numpy() != rl.TreeSearchResult.FAILED).all()
    result = search.run(hashed, [0, 0, 0, 1], seed=1)
    assert (result.status.cpu().numpy() == result.FAILED).all()
    with pytest.raises(OverflowError, match="not an int32"):
        result.check()


def test_a_capture_replayed_from_other_states_instances_and_goals():
    device = gpu_device()
    suite = two_domains()
    ids = np.array([0, 1, 1, 0], np.int32)
    other_ids = np.array([1, 0, 0, 1], np.int32)

    def start(ids, steps):
        states = suite.initial_states()[ids]
        for k in range(steps):
            x = rl.expand(suite, states, ids)
            states = x.succ[x.offsets[:-1] + (np.arange(4) + k) % np.diff(x.offsets)]
        # a goal of one atom of a successor of the start
        x = rl.expand(suite, states, ids)
        made = x.succ[x.offsets[:-1], :1] & ~states[:, :1]
        pos = np.zeros_like(states[:, :suite.words])
        pos[:, :1] = made & (~made + 1)
        return {"task_ids": ids, "states": states, "goals": (pos, np.zeros_like(pos))}

    _compare_captured(suite, device, dict(searches=4, simulations=12), start=start(ids, 0), then=start(other_ids, 3))


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("device", DEVICES)
def test_the_ops_under_torch_compile(device):
    device = device_of(device)
    table = task_table("blocks", "probBLOCKS-8-0")
    options = dict(searches=3, simulations=6, device=device)
    want = rt.TreeSearch(table, **options).run(level, noise=False)
    search = rt.TreeSearch(table, **options)
    search.reset(noise=False)
    handle, tensors = search._engine._parts[0].arrays

    def step(logits, values):
        torch.ops.mymyr.batch_search_advance(handle, tensors, False)
        torch.ops.mymyr.tree_search_supply(handle, tensors, logits, values, 16)
        return logits.sum() + values.sum()

    torch._dynamo.reset()
    try:
        compiled = torch.compile(step, fullgraph=True, backend="aot_eager")
        logits = torch.zeros(search.successors, device=device)
        values = torch.full((3,), 0.5, device=device)
        for _ in range(search.simulations + 1):
            compiled(logits, values)
    finally:
        torch._dynamo.reset()
    assert search.running == 0
    got = search.result()
    for name in FIELDS + ROW_FIELDS:
        assert torch.equal(getattr(want, name), getattr(got, name)), name


def test_a_device_that_is_not_the_current_one():
    gpu_device()
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    device, table = torch.device("cuda:1"), task_table("blocks", "probBLOCKS-8-0")
    with torch.cuda.device(0):
        _, search = lockstep(table, device, dict(searches=3, simulations=10), start={"seed": 3})
        assert search.result().policy.device == device
        _compare_captured(table, device, dict(searches=3, simulations=10))
        assert torch.cuda.current_device() == 0


@pytest.mark.parametrize("device", DEVICES)
def test_the_arguments_and_outputs_are_checked(device):
    device = device_of(device)
    table = task_table("gripper", "p02")
    search = rt.TreeSearch(table, searches=2, simulations=4, device=device)
    with pytest.raises(ValueError, match="mymyr: TreeSearch: .*reset"):
        search.step(hashed)
    search.reset()
    M, P = search.successors, search.searches
    zeros = torch.zeros(M, device=device), torch.zeros(P, device=device)
    search.step(hashed)
    for bad, message in (((torch.zeros(M, device=device),), "return \\(logits, value\\)"),
                         ((zeros[0][:-1], zeros[1]), "logits must be a tensor"),
                         ((zeros[0], np.zeros(P, np.float32)), "value must be a tensor")):
        with pytest.raises(ValueError, match=f"mymyr: TreeSearch: .*{message}"):
            search.step(lambda batch, bad=bad: bad)
    with pytest.raises(ValueError, match="mymyr: TreeSearch: draws must be integers"):
        search.reset(draws=torch.zeros(2, device=device))
    with pytest.raises(TypeError, match="mymyr: TreeSearch: seed must be an int"):
        search.reset(seed=0.5)
    for noise in (None, torch.ones(2, dtype=torch.bool, device=device)):
        with pytest.raises(ValueError, match="mymyr: TreeSearch: noise must be one bool"):
            search.reset(noise=noise)
    if device.type == "cuda":
        with pytest.raises(ValueError, match="mymyr: TreeSearch: pool runs the searches on the CPU"):
            rt.TreeSearch(table, searches=2, device=device, pool=rl.ThreadPool(2))


@pytest.mark.parametrize("revisits", ["mask", "keep"])
def test_costs_as_the_numpy_search(revisits):
    places = sorted({p for edge in TOWNS for p in edge})
    facts = " ".join(f"(e {a} {b})" for a, b in TOWNS)
    problem = f"""(define (problem p) (:domain roads) (:objects {' '.join(places)})
      (:init (at s) (= (total-cost) 0) {facts}) (:goal (at g)) (:metric minimize (total-cost)))"""
    table = rl.TaskTable([from_strings(ROADS, problem)])
    lockstep(table, gpu_device(), dict(searches=4, simulations=40, cost_weight=0.1, revisits=revisits),
             start={"seed": 2})


def test_a_negative_cost_that_pays_as_in_the_numpy_search():
    problem = """(define (problem p) (:domain tolls) (:objects s a g)
      (:init (at s) (= (total-cost) 0) (e s a) (= (toll s a) 1) (e a s) (= (toll a s) -9) (e s g) (= (toll s g) 1))
      (:goal (at g)) (:metric minimize (total-cost)))"""
    table = rl.TaskTable([from_strings(TOLLS, problem)])
    _, search = lockstep(table, gpu_device(), dict(searches=2, simulations=16, cost_weight=1.0),
                         expect={rl.TreeSearchResult.FAILED}, start={"noise": False})
    with pytest.raises(ValueError, match="mymyr: TreeSearch: search 0: an action has a negative cost"):
        search.result().check()


@pytest.mark.parametrize("device", DEVICES)
def test_starts_that_end_at_once_as_the_numpy_search(device):
    device = device_of(device)
    goal = graph([("s", "a"), ("a", "s")], goal="s")
    for capacities in ({"max_edges": 1}, {"successors": 1}, {}):
        lockstep(rl.TaskTable([goal]), device, dict(searches=2, simulations=8, **capacities),
                 expect={rl.TreeSearchResult.SOLVED})
    lockstep(rl.TaskTable([graph([("a", "b")])]), device, dict(searches=1, simulations=8, dead_end_reward=-1.0),
             expect={rl.TreeSearchResult.UNSOLVABLE})
    lockstep(rl.TaskTable([graph([("s", "s")])]), device, dict(searches=2, simulations=8),
             expect={rl.TreeSearchResult.EXHAUSTED})
    lockstep(task_table("gripper", "p02"), device, dict(searches=2, simulations=16, max_depth=1, max_edges=64))


@pytest.mark.needs_gil  # (opcheck loads torch._dynamo)
@pytest.mark.parametrize("device", DEVICES)
def test_the_ops_pass_opcheck(device):
    device = device_of(device)
    search = rt.TreeSearch(task_table("blocks", "probBLOCKS-8-0"), searches=2, simulations=4, device=device)
    search.reset()
    handle, tensors = search._engine._parts[0].arrays
    search.step(hashed)
    torch.ops.mymyr.batch_search_advance(handle, tensors, False)
    logits, values = torch.zeros(search.successors, device=device), torch.zeros(2, device=device)
    torch.library.opcheck(torch.ops.mymyr.tree_search_supply.default, (handle, tensors, logits, values, 16))
    L = search._engine._search_arrays["binding"].shape[2]

    def zeros(dtype, *shape):
        return torch.zeros(shape, dtype=dtype, device=device)

    outputs = (zeros(torch.int64, 2), zeros(torch.int32, 2), zeros(torch.int32, 2), zeros(torch.int32, 2, L),
               zeros(torch.float32, 2), zeros(torch.float32, 2), zeros(torch.float32, 64), zeros(torch.int32, 64),
               zeros(torch.float32, 64))
    torch.library.opcheck(torch.ops.mymyr.tree_search_result.default, (handle, tensors, *outputs))
    with pytest.raises(ValueError, match="mymyr: TreeSearch: 'logits' must be a contiguous"):
        torch.ops.mymyr.tree_search_supply(handle, tensors, logits[:-1], values, 16)


@pytest.mark.needs_gil  # (a custom op under inference mode loads torch._dynamo)
@pytest.mark.parametrize("device", DEVICES)
def test_searches_go_between_inference_mode_and_outside_it(device):
    device = device_of(device)
    table = task_table("blocks", "probBLOCKS-8-0")
    options = dict(searches=3, simulations=6, device=device)
    want = rt.TreeSearch(table, **options).run(hashed, seed=1)
    first = rt.TreeSearch(table, **options)
    with torch.inference_mode():
        inside = first.run(hashed, seed=1)
        made = rt.TreeSearch(table, **options)
        made.reset(seed=1)
    after = first.run(hashed, seed=1)
    while made.running:
        made.step(hashed)
    for name in FIELDS + ROW_FIELDS:
        for got in (inside, after, made.result()):
            assert torch.equal(getattr(want, name), getattr(got, name)), name


def level(batch):
    """The same logit for every action and the same value for every state: every choice is between equal entries."""
    return (torch.zeros(len(batch.actions.schema), device=batch.states.device),
            torch.full((len(batch.states),), 0.5, device=batch.states.device))


@pytest.mark.parametrize("fn", [hashed, level])
@pytest.mark.parametrize("noise", [True, False])
def test_states_with_hundreds_of_successors_as_in_the_numpy_search(fn, noise):
    # (more successors than a warp has lanes, which share them on a device)
    table = rl.TaskTable([gripper(70)])
    lockstep(table, gpu_device(), dict(searches=5, simulations=24, considered=8), fn=fn,
             start={"seed": 11, "noise": noise})
