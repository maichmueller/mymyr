"""mymyr.rl.jax.TreeSearch: on the CPU and on CUDA, eager and compiled, the searches, arrays and results of
mymyr.rl.TreeSearch, step for step; traced seeds, counters and starts; steps and results without a wait for the device;
observations that do not fit and the tables whose expansion needs the host. The CUDA cases skip without a device."""

import functools
import math

import numpy as np
import pytest

from mymyr import encoding, rl
from conftest import no_host_waits
from test_rl_batch_search import past_int32
from test_rl_batch_search_jax import DEVICES, deep_condition, device_of, halves, mixed, of_reference
from test_rl_tree_search import TASKS, gripper, load, tower, two_counters
import numeric_levels_task

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from mymyr._core import _rl_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.rl.jax as rj  # noqa: E402

FIELDS = ("action", "schema", "binding", "value", "raw_value", "offsets", "goal_node", "simulations", "status",
          "truncated")
ROW_FIELDS = ("policy", "visits", "q")


def hashed(batch, masks=False, dtype=None):
    """(logits, value) from the state and the action alone, in jnp; rows that no search reads get NaN."""
    h, live = mixed(batch._replace(scores="policy"))
    logits = (h % 9).astype(jnp.float32) / 4 - 1
    if masks:
        logits = jnp.where(h % 7 == 3, -jnp.inf, logits)
    logits = jnp.where(live, logits, jnp.nan)
    factors = jnp.arange(1, batch.states.shape[1] + 1, dtype=jnp.uint32) * jnp.uint32(0x9E3779B1)
    of_state = (batch.states * factors).sum(1, dtype=jnp.uint32) >> 8
    value = (of_state % 128).astype(jnp.float32) / 128  # exact on every device
    value = jnp.where(jnp.arange(len(value)) < batch.count, value, jnp.nan)
    return logits, value if dtype is None else value.astype(dtype)


def numpy_of(fn):
    """``fn`` as the function of a NumPy search."""
    def of_numpy(batch):
        return tuple(np.asarray(x) for x in fn(of_reference(batch)))

    return of_numpy


def assert_results(want, got, note=""):
    """The fields of a NumPy result and of a JAX result, byte for byte: the JAX rows past ``offsets[-1]`` are 0."""
    for name in FIELDS:
        a, b = getattr(want, name), np.asarray(getattr(got, name))
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), (note, name, a, b)
    M = int(want.offsets[-1])
    for name in ROW_FIELDS:
        a, b = getattr(want, name), np.asarray(getattr(got, name))
        assert a.dtype == b.dtype and a.tobytes() == b[:M].tobytes() and not b[M:].any(), (note, name)


def assert_searches(ref, search, state, where):
    """The trees of a state as those of the NumPy search, byte for byte."""
    for i, part in enumerate(ref._parts):
        for (name, _, _), got in zip(search._engine._layout["search"], state.trees[i]):
            want = ref._search_arrays[name][part.begin:part.end]
            assert np.asarray(got).tobytes() == np.ascontiguousarray(want).tobytes(), (where, part.domain, name)


def lockstep(table, device, options, fn=hashed, start=None, jitted=False, expect=None):
    """Steps the NumPy search and the JAX search together: the same trees after every step, and the same results."""
    start = start or {}
    device = device_of(device)
    ref = rl.TreeSearch(table, **options)
    search = rj.TreeSearch(table, device=device, **options)
    ref.reset(**start)
    state = search.init(**start)
    assert_searches(ref._engine, search, state, "after init")
    compiled = jax.jit(lambda s: search.step(s, fn), donate_argnums=0) if jitted else None
    step = 0
    while ref.running:
        ref.step(numpy_of(fn))
        state = compiled(state) if jitted else search.step(state, fn)
        assert_searches(ref._engine, search, state, f"after step {step}")
        step += 1
        assert step < 2000
    assert int(search.running(state)) == 0
    want, got = ref.result(), search.result(state)
    assert_results(want, got)
    for a, b in zip(want.paths(8), got.paths(8)):
        assert a.tobytes() == np.asarray(b).tobytes()
    if expect is not None:
        assert expect <= set(want.status.tolist()), want.status
    return ref, search, state


def task_table(domain, problem):
    return rl.TaskTable([load(domain, problem)])


def two_domains():
    return rl.TaskSuite([task_table("blocks", "probBLOCKS-8-0"), task_table("gripper", "p02")])


@pytest.mark.parametrize("domain, problem", TASKS)
@pytest.mark.parametrize("device", DEVICES)
def test_every_domain_as_the_numpy_search(device, domain, problem):
    lockstep(task_table(domain, problem), device, dict(searches=3, simulations=12, max_edges=4096),
             fn=functools.partial(hashed, masks=True), start={"seed": 3})


@pytest.mark.parametrize("options", [
    dict(simulations=24, considered=3, gamma=0.9, step_reward=-0.1, goal_reward=2.0, dead_end_reward=-1.0),
    dict(simulations=24, revisits="keep", visit_offset=10.0, value_scale=1.0),
    dict(simulations=16, max_depth=2),
    dict(simulations=0),
    dict(simulations=16, cost_weight=0.25, gamma=1.0),
])
@pytest.mark.parametrize("device", DEVICES)
def test_options_as_the_numpy_search(device, options):
    lockstep(task_table("logistics00", "probLOGISTICS-6-1"), device, dict(searches=5, **options), jitted=True,
             start={"seed": 2**63 + 5, "env_ids": np.arange(5) * 7, "draws": np.full(5, 2**40)})


@pytest.mark.parametrize("device", DEVICES)
def test_a_suite_of_two_domains_as_the_numpy_search(device):
    lockstep(two_domains(), device, dict(searches=6, simulations=12), start={"task_ids": [1, 0, 1, 1, 0, 0]})


@pytest.mark.parametrize("device", DEVICES)
def test_start_states_and_goal_masks_as_the_numpy_search(device):
    table = task_table("blocks", "probBLOCKS-8-0")
    B = 6
    ids = np.zeros(B, np.int32)
    states = table.initial_states()[ids]
    for _ in range(3):
        x = rl.expand(table, states, ids)
        states = x.succ[x.offsets[:-1] + np.arange(B) % np.diff(x.offsets)]
    pos = np.zeros((B, table.words), np.uint64)
    for b in range(B - 1):
        pos[b, 0] = np.uint64(1) << np.uint64(b)
    pos[B - 1] = states[B - 1, :table.words]  # a goal that the start satisfies
    start = {"states": states, "goals": (pos, np.zeros_like(pos)), "noise": False}
    ref, search, _ = lockstep(table, device, dict(searches=B, simulations=16), start=start)
    want = ref.result()
    assert want.status[B - 1] == want.SOLVED and want.action[B - 1] == -1
    # the same starts given to a compiled function as halves
    given = jax.device_put((halves(states), halves(pos), halves(np.zeros_like(pos))), search.device)

    @jax.jit
    def whole(states, pos, neg):
        state = search.init(states=states, goals=(pos, neg), noise=False)
        return search.result(search.run(state, hashed, max_steps=17))

    assert_results(want, whole(*given))


@pytest.mark.parametrize("device", DEVICES)
def test_traced_seeds_and_counters_as_the_numpy_search(device):
    device = device_of(device)
    table = task_table("blocks", "probBLOCKS-8-0")
    search = rj.TreeSearch(table, searches=4, simulations=10, device=device)
    env_ids = np.array([5, 0, 9, 2], np.uint32)
    draws = np.array([[7, 0], [1, 0], [2, 3], [0, 0]], np.uint32)  # as an EnvState holds them: low, high
    want = rl.TreeSearch(table, searches=4, simulations=10).run(numpy_of(hashed), seed=11, env_ids=env_ids,
                                                                draws=draws.view(np.uint64)[:, 0])

    @jax.jit
    def whole(seed, env_ids, draws, noise):
        state = search.init(seed=seed, env_ids=env_ids, draws=draws, noise=noise)
        return search.result(search.run(state, hashed))

    given = jax.device_put((jnp.asarray(env_ids), jnp.asarray(draws)), device)
    for seed in (11, jax.random.key(11)):
        assert_results(want, whole(seed, *given, True), seed)
        assert_results(want, search.result(search.run(search.init(seed=seed, env_ids=env_ids, draws=draws), hashed)),
                       seed)
    quiet = rl.TreeSearch(table, searches=4, simulations=10).run(numpy_of(hashed), noise=False)
    assert_results(quiet, whole(3, *given, False))


@pytest.mark.parametrize("device", DEVICES)
def test_capacities_that_are_too_small_end_as_the_numpy_search(device):
    table = task_table("gripper", "p02")
    lockstep(table, device, dict(searches=3, simulations=16, max_edges=20), expect={rl.TreeSearchResult.OUT_OF_STATES})
    lockstep(table, device, dict(searches=3, simulations=16, max_edges=2), expect={rl.TreeSearchResult.FAILED})
    lockstep(table, device, dict(searches=7, simulations=12, successors=13), jitted=True)
    _, search, state = lockstep(table, device, dict(searches=3, simulations=8, successors=3),
                                expect={rl.TreeSearchResult.FAILED})
    with pytest.raises(ValueError, match="mymyr: TreeSearch: .*successors=3"):
        search.result(state).check()


@pytest.mark.parametrize("bad", [(math.nan, 0.5), (math.inf, 0.5), (0.0, math.nan), (0.0, -math.inf)])
@pytest.mark.parametrize("device", DEVICES)
def test_bad_logits_and_values_fail_as_the_numpy_search(device, bad):
    def fn(batch):
        logits, value = hashed(batch)
        return (jnp.where(logits > 0.5, bad[0], logits) if bad[0] else logits,
                jnp.full_like(value, bad[1]) if bad[1] != 0.5 else value)

    _, search, state = lockstep(task_table("gripper", "p02"), device, dict(searches=2, simulations=6), fn=fn,
                                expect={rl.TreeSearchResult.FAILED})
    with pytest.raises(ValueError, match="mymyr: TreeSearch: search 0: the function returned"):
        search.result(state).check()


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("device", DEVICES)
def test_values_of_half_precision_count_as_in_the_numpy_search(device, dtype):
    if dtype == "bfloat16":
        pytest.importorskip("ml_dtypes")
    table = task_table("blocks", "probBLOCKS-8-0")
    lockstep(table, device, dict(searches=4, simulations=16), fn=functools.partial(hashed, dtype=dtype),
             start={"seed": 4})


@pytest.mark.parametrize("name", ["one", "two_domains", "numeric"])
def test_steps_results_and_paths_do_not_wait(name):
    device = device_of("cuda")
    table = {"one": lambda: task_table("blocks", "probBLOCKS-8-0"), "two_domains": two_domains,
             "numeric": lambda: numeric_levels_task.table((2, 4, 3), "i32")}[name]()
    options = dict(searches=5, simulations=10)
    start = {} if name == "one" else {"task_ids": [0, 1, 0, 1, 1]}
    search = rj.TreeSearch(table, device=device, **options)
    want = rl.TreeSearch(table, **options).run(numpy_of(hashed), seed=9, **start)
    first = search.init(seed=9, **start)
    one = jax.jit(lambda s: search.step(s, hashed))
    many = jax.jit(lambda s: search.result(search.run(s, hashed, max_steps=11)))
    to_end = jax.jit(lambda s: search.run(s, hashed))
    with no_host_waits(first=True):
        search.step(first, hashed)
        search.result(first)
        for compiled in (one, many, to_end):
            jax.block_until_ready(compiled(compiled(first) if compiled is not many else first))
    before = search._engine._ffi.stats()["captured_calls"]
    with no_host_waits():
        state = search.step(first, hashed)
        for _ in range(10):
            state = one(state)
        stepped = search.result(state)
        scanned = many(first)
        looped = search.result(to_end(first))
        stepped.paths(6)
        assert repr(stepped).startswith("TreeSearchResult(5 searches on") and len(stepped) == 5
    assert search._engine._ffi.stats()["captured_calls"] > before
    for result in (stepped, scanned, looped):
        assert_results(want, result)


@pytest.mark.parametrize("device", DEVICES)
def test_numeric_tables_as_the_numpy_search(device):
    table = numeric_levels_task.table((2, 4, 3), "i32")
    lockstep(table, device, dict(searches=4, simulations=10), start={"task_ids": [1, 0, 2, 1]}, jitted=True)


def test_tables_whose_expansion_needs_the_host():
    device = device_of("cuda")
    table = rl.as_table(deep_condition())
    _, search, _ = lockstep(table, "cuda", dict(searches=3, simulations=10))
    assert search._engine._waits and search.device == device


@pytest.mark.parametrize("jitted", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_a_value_past_int32_fails_the_search(device, jitted):
    device = device_of(device)
    search = rj.TreeSearch(rl.as_table(past_int32()), searches=3, simulations=4, device=device)
    run = functools.partial(search.run, fn=hashed)
    run = jax.jit(run) if jitted else run
    other = rj.TreeSearch(two_counters(), searches=4, simulations=12, device=device)
    if device.platform == "cpu":  # the call raises, and there is no result
        for failing, start in ((run, search.init()),
                               (functools.partial(other.run, fn=hashed), other.init([0, 0, 0, 1], seed=1))):
            with pytest.raises(jax.errors.JaxRuntimeError, match="a numeric value is not an int32"):
                jax.block_until_ready(failing(start))
        return
    result = search.result(run(search.init()))
    assert np.all(np.asarray(result.status) == result.FAILED)
    with pytest.raises(OverflowError, match="not an int32"):
        result.check()
    result = other.result(other.run(other.init([0, 0, 0, 1], seed=1), hashed))
    assert np.all(np.asarray(result.status) == result.FAILED)


@pytest.mark.parametrize("device", DEVICES)
def test_rows_of_the_results_that_do_not_fit_are_marked(device):
    device = device_of(device)
    table = task_table("gripper", "p02")
    want = rl.TreeSearch(table, searches=3, simulations=2).run(numpy_of(hashed))
    rows = int(want.offsets[-1]) - 2
    search = rj.TreeSearch(table, searches=3, simulations=2, result_rows=rows, device=device)
    assert search.result_rows == rows
    result = search.result(search.run(search.init(), hashed))
    cut = want.offsets[1:] > rows
    assert len(result.policy) == len(result.visits) == len(result.q) == rows and cut.any() and not cut.all()
    assert np.array_equal(np.asarray(result.truncated), cut)
    for name in FIELDS[:-1]:
        assert getattr(want, name).tobytes() == np.asarray(getattr(result, name)).tobytes(), name
    kept = int(want.offsets[:-1][cut].min())
    for name in ROW_FIELDS:
        a, b = getattr(want, name), np.asarray(getattr(result, name))
        assert a[:kept].tobytes() == b[:kept].tobytes() and not b[kept:].any(), name
    with pytest.raises(ValueError, match="mymyr: TreeSearch: the starts have .* result_rows="):
        result.check()


@pytest.mark.parametrize("device", DEVICES)
def test_the_default_rows_hold_the_initial_states(device):
    """The default result_rows is at least searches times the successors of the widest initial state."""
    table, state = tower(24)
    search = rj.TreeSearch(table, searches=8, simulations=1, max_edges=64, device=device_of(device))
    assert search.result_rows == search.successors
    wide = rj.TreeSearch(task_table("gripper", "p02"), searches=20000, simulations=1, max_edges=64,
                         device=device_of(device))
    widest = len(rl.expand(wide.table, wide.table.initial_states(), np.zeros(1, np.int32)).succ)
    assert wide.result_rows == max(wide.successors, 20000 * widest)


def network(table, searches):
    encoder = encoding.FlatRelationEncoder(table, targets=("action",))

    def fn(weight, batch):
        entity = batch.obs.target_entity
        scores = batch.scores_of_targets((entity % 5).astype(jnp.float32) * weight)
        value = weight * jnp.arange(searches, dtype=jnp.float32) * 0.25
        return scores, value

    return encoder, fn


@pytest.mark.parametrize("device", DEVICES)
def test_a_network_with_parameters_in_a_compiled_search(device):
    device = device_of(device)
    table = task_table("blocks", "probBLOCKS-8-0")
    encoder, fn = network(table, 4)
    search = rj.TreeSearch(table, searches=4, simulations=10, observation=encoder, device=device)

    @jax.jit
    def whole(weight):
        state = search.init(seed=2)
        return search.result(search.run(state, functools.partial(fn, weight), max_steps=11))

    def eager(weight):
        return search.result(search.run(search.init(seed=2), functools.partial(fn, weight)))

    with jax.default_device(device):  # (the compiled function has no input on the search's device)
        first, second = whole(0.3), whole(-1.0)
    for got, weight in ((first, 0.3), (second, -1.0)):
        want = eager(weight)
        for name in FIELDS + ROW_FIELDS:
            assert np.asarray(getattr(got, name)).tobytes() == np.asarray(getattr(want, name)).tobytes(), name
    assert not np.array_equal(np.asarray(first.policy), np.asarray(second.policy))


@pytest.mark.parametrize("device", DEVICES)
def test_an_observation_that_does_not_fit_halts_until_the_capacities_grow(device):
    device = device_of(device)
    table = task_table("blocks", "probBLOCKS-8-0")
    encoder, fn = network(table, 3)
    fn = functools.partial(fn, 0.3)
    search = rj.TreeSearch(table, searches=3, simulations=8, observation=encoder, device=device)
    want = search.result(search.run(search.init(seed=1), fn))
    full = dict(search.obs_capacities)
    search.obs_capacities = dict(full, args=4)
    with pytest.raises(ValueError, match="mymyr: TreeSearch: an observation needs .*args="):
        search.run(search.init(seed=1), fn)
    state = jax.jit(lambda s: search.run(s, fn))(search.init(seed=1))
    with pytest.raises(ValueError, match="mymyr: TreeSearch: an observation needs .*state = search.resume"):
        search.result(state).check()
    search.obs_capacities = full
    got = search.result(search.run(search.resume(state), fn))
    for name in FIELDS + ROW_FIELDS:
        assert np.asarray(getattr(want, name)).tobytes() == np.asarray(getattr(got, name)).tobytes(), name


@pytest.mark.parametrize("device", DEVICES)
def test_vmap_is_refused(device):
    search = rj.TreeSearch(task_table("blocks", "probBLOCKS-8-0"), searches=2, simulations=4, device=device_of(device))
    refused = pytest.raises(ValueError, match="mymyr: TreeSearch: .*already a batch")
    with refused:
        jax.vmap(lambda seed: search.init(seed=seed))(jnp.arange(3))
    state = search.init()
    stacked = jax.tree_util.tree_map(lambda x: jnp.stack((x, x)), state)
    with refused:
        jax.vmap(lambda s: search.step(s, hashed))(stacked)
    with refused:
        jax.vmap(search.result)(stacked)


@pytest.mark.parametrize("message, table, start", [
    ("a table of 2 instances needs task_ids", "suite", {}),
    ("task_ids must be integers", "one", {"task_ids": [0.5, 0]}),
    ("task id 7 of search 1 is outside", "one", {"task_ids": [0, 7]}),
    ("goals must be a pair", "one", {"goals": 3}),
    ("each goal mask must be", "one", {"goals": (np.zeros(2, np.uint64), np.zeros(2, np.uint64))}),
    ("states must have one row per search", "one", {"states": np.zeros((3, 1), np.uint64)}),
    (r"states must be \[2, words\]", "one", {"states": np.zeros(2, np.uint64)}),
    ("noise must be one bool", "one", {"noise": None}),
    ("noise must be one bool", "one", {"noise": "no"}),
    ("noise must be one bool", "one", {"noise": np.array([True, False])}),
    ("noise must be one bool", "suite", {"task_ids": [0, 1], "noise": np.ones(3, np.bool_)}),
])
def test_a_refused_start_is_refused_as_by_the_numpy_search(message, table, start):
    table = two_domains() if table == "suite" else task_table("blocks", "probBLOCKS-8-0")
    options = dict(searches=2, simulations=2)
    with pytest.raises(ValueError, match=f"mymyr: TreeSearch: {message}"):
        rl.TreeSearch(table, **options).reset(**start)
    with pytest.raises(ValueError, match=f"mymyr: TreeSearch: {message}"):
        rj.TreeSearch(table, device="cpu", **options).init(**start)


def test_traced_starts_and_capacities_that_are_refused():
    suite = two_domains()
    search = rj.TreeSearch(suite, searches=2, simulations=2, device="cpu")
    with pytest.raises(ValueError, match="mymyr: TreeSearch: .*task_ids must be concrete"):
        jax.jit(search.init)(jnp.array([0, 1]))
    one = rj.TreeSearch(task_table("blocks", "probBLOCKS-8-0"), searches=2, simulations=2, device="cpu")
    with pytest.raises(ValueError, match="mymyr: TreeSearch: 'states' must be uint32"):
        jax.jit(lambda states: one.init(states=states))(jnp.zeros((2, 3), jnp.uint32))
    with pytest.raises(ValueError, match="mymyr: TreeSearch: noise must be one bool"):
        jax.jit(lambda noise: one.init(noise=noise))(jnp.ones(2, jnp.bool_))
    with pytest.raises(ValueError, match="mymyr: TreeSearch: obs_capacities needs an observation"):
        rj.TreeSearch(suite, searches=2, obs_capacities={}, device="cpu")


@pytest.mark.parametrize("noise", [0.5, 0, np.False_, np.float32(2)])
@pytest.mark.parametrize("device", DEVICES)
def test_noise_counts_by_its_truth_as_in_the_numpy_search(device, noise):
    table = task_table("blocks", "probBLOCKS-8-0")
    _, search, _ = lockstep(table, device, dict(searches=3, simulations=6), start={"seed": 5, "noise": noise})
    want = rl.TreeSearch(table, searches=3, simulations=6).run(numpy_of(hashed), seed=5, noise=bool(noise))

    @jax.jit
    def whole(noise):
        return search.result(search.run(search.init(seed=5, noise=noise), hashed))

    with jax.default_device(search.device):  # (the compiled function has no input on the search's device)
        assert_results(want, whole(jnp.asarray(noise)))


def test_arguments_and_values_are_checked():
    table = task_table("gripper", "p02")
    search = rj.TreeSearch(table, searches=2, simulations=4, device="cpu")
    other = rj.TreeSearch(table, searches=2, simulations=4, device="cpu")
    state = search.init()
    for given in ({"env_ids": [1]}, {"env_ids": [0.5, 1]}, {"draws": [1, 2, 3]},
                  {"env_ids": np.zeros((2, 2), np.uint32)}):
        with pytest.raises(ValueError, match=r"mymyr: TreeSearch: (env_ids|draws) must be integers \[2\]"):
            search.init(**given)
    with pytest.raises(TypeError, match="mymyr: TreeSearch: seed must be an int or a JAX key"):
        search.init(seed=0.5)
    with pytest.raises(ValueError, match="mymyr: TreeSearch: a JAX search holds no searches"):
        search.reset()
    with pytest.raises(ValueError, match="mymyr: TreeSearch: the state is of another TreeSearch"):
        other.step(state, hashed)
    with pytest.raises(TypeError, match="mymyr: TreeSearch: the call takes the SearchState of init"):
        search.result(state.trees)
    with pytest.raises(ValueError, match="mymyr: TreeSearch: max_steps must be at least 0"):
        search.run(state, hashed, max_steps=-1)
    for bad in (lambda b: jnp.zeros(search.successors), lambda b: (hashed(b)[0][:-1], hashed(b)[1]),
                lambda b: (hashed(b)[0], jnp.zeros(2, jnp.bool_))):
        with pytest.raises(ValueError, match="mymyr: TreeSearch: the function"):
            search.step(state, bad)
    with pytest.raises(ValueError, match="mymyr: TreeSearch: check.* outside of traced functions"):
        jax.jit(lambda s: search.result(s).check())(state)
    # columns, integers and NumPy arrays are values too
    search.step(state, lambda b: (np.zeros((search.successors, 1), np.float64), np.ones(2, np.int64)))


def test_states_and_results_are_pytrees():
    search = rj.TreeSearch(gripper(6), searches=3, simulations=6, device="cpu")
    state = search.init(seed=5)
    leaves, tree = jax.tree_util.tree_flatten(state)
    assert sum(a.nbytes for a in leaves) >= search.nbytes
    copied = jax.tree_util.tree_unflatten(tree, leaves)
    result = search.result(search.run(copied, hashed))
    doubled = jax.tree_util.tree_map(lambda x: x, result)
    assert repr(doubled) == repr(result) and len(doubled) == 3
    result.check()
    again = search.result(search.run(state, hashed))  # the state stays what it was
    assert np.asarray(again.policy).tobytes() == np.asarray(result.policy).tobytes()
