"""EpisodeStats: the sums over the finished episodes per instance, one table in NumPy, torch and JAX, against sums of
Python integers; in captured graphs, compiled functions, scans, sharded arrays and TorchRL's batches.

The CUDA cases run only when a GPU is made visible explicitly (conftest.py hides GPUs by default)."""

import math
import os
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import mymyr
from conftest import cuda_graph, no_host_waits
from mymyr import rl
from python_children import run_code
from test_rl_costs import lakes

BACKENDS = ["numpy", "torch-cpu", "torch-cuda", "jax-cpu", "jax-cuda"]
COLUMNS = ("outcome", "final_task_ids", "final_steps", "final_return", "final_cost")
needs_pddl = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the loki front end")


class Stats:
    """The EpisodeStats of a backend, its columns given and its table read as NumPy arrays."""

    def __init__(self, backend, instances):
        self.kind, _, self.device = backend.partition("-")
        if self.kind == "numpy":
            self.stats = rl.EpisodeStats(instances)
        elif self.kind == "torch":
            torch = pytest.importorskip("torch")
            if self.device == "cuda" and not torch.cuda.is_available():
                pytest.skip("no visible CUDA device")
            from mymyr.rl.torch import EpisodeStats

            self.stats = EpisodeStats(instances, device=self.device)
        else:
            jax = pytest.importorskip("jax")
            if self.device == "cuda" and jax.default_backend() == "cpu":
                pytest.skip("no visible CUDA device for JAX (set JAX_PLATFORMS)")
            from mymyr.rl.jax import EpisodeStats

            self.on = jax.devices(self.device)[0]
            self.stats = jax.device_put(EpisodeStats(instances), self.on)
            self.add = jax.jit(lambda stats, columns: stats.update(columns))

    def update(self, columns):
        if self.kind == "numpy":
            self.stats.update(columns)
        elif self.kind == "torch":
            import torch

            self.stats.update({k: torch.as_tensor(x, device=self.device) for k, x in columns.items()})
        else:
            import jax

            self.stats = self.add(self.stats, jax.device_put(columns, self.on))

    @property
    def table(self):
        if self.kind == "jax":
            return np.asarray(self.stats.table).copy().view(np.int64)[..., 0]
        return self.stats.table.copy() if self.kind == "numpy" else self.stats.table.cpu().numpy()

    @property
    def status(self):
        return int(np.asarray(self.stats.status if self.kind != "torch" else self.stats.status.cpu())[0])


def units(x):
    """The units of 2^-20 of a float32, in rational numbers; ``round`` is half to even."""
    x = float(np.float32(x))
    if math.isnan(x):
        return 0
    return round(max(min(Fraction(x) if math.isfinite(x) else Fraction(2) ** 40 * (1 if x > 0 else -1),
                         Fraction(2**31)), Fraction(-2**31)) * 2**20)


def table_of(columns, instances):
    """The table that the rows give, summed in Python."""
    table = np.zeros((instances, 3, 4), object)
    flat = {k: x.reshape(-1).tolist() for k, x in columns.items()}
    costs = flat.get("final_cost", [0.0] * len(flat["outcome"]))
    for outcome, i, steps, ret, cost in zip(*(flat[k] for k in COLUMNS[:4]), costs):
        if outcome:
            table[i, outcome - 1] += np.array([1, steps, units(ret), units(cost)], object)
    return table.astype(np.int64)


SPECIAL = np.array([0, -0.0, np.nan, np.inf, -np.inf, 2.0**31, -(2.0**31), 2.0**31 - 128, 128 - 2.0**31, 3e30, -3e9,
                    2.0**-21, 3 * 2.0**-21, 5 * 2.0**-21, -(2.0**-21), -3 * 2.0**-21, 2.0**-22, 3 * 2.0**-22, 1e-44, 2.0**11,
                    2.0**12 - 2.0**-12, 1 / 3], np.float32)


def random_columns(shape, instances, seed=0):
    rng = np.random.default_rng(seed)
    size = int(np.prod(shape))
    returns = (rng.normal(size=size) * 50).astype(np.float32)
    costs = rng.exponential(size=size).astype(np.float32)
    for x in (returns, costs):
        at = rng.integers(0, size, size // 4)
        x[at] = SPECIAL[rng.integers(0, len(SPECIAL), len(at))]
    columns = dict(outcome=rng.choice([0, 0, 0, 1, 2, 3], size).astype(np.uint8),
                   final_task_ids=rng.integers(0, instances, size).astype(np.int32),
                   final_steps=rng.integers(0, 2000, size).astype(np.int32), final_return=returns, final_cost=costs)
    return {k: x.reshape(shape) for k, x in columns.items()}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("costs", [True, False], ids=["costs", ""])
def test_the_table_is_the_sum_of_the_episodes(backend, costs):
    """Of a rollout at once, step by step and with its rows permuted, bit for bit; the rows of running episodes and,
    at the end, of no episodes add nothing."""
    columns = random_columns((40, 256), 37)
    if not costs:
        del columns["final_cost"]
    expected = table_of(columns, 37)
    whole, steps, permuted = (Stats(backend, 37) for _ in range(3))
    whole.update(columns)
    for k in range(40):
        steps.update({name: x[k] for name, x in columns.items()})
    order = np.random.default_rng(1).permutation(40 * 256)
    permuted.update({name: x.reshape(-1)[order] for name, x in columns.items()})
    for stats in (whole, steps, permuted):
        assert stats.table.dtype == np.int64 and stats.status == 0
        np.testing.assert_array_equal(stats.table, expected)
    assert (expected[..., 3] != 0).any() == costs
    whole.update({name: x[:0] for name, x in columns.items()})
    whole.update(columns | dict(outcome=np.zeros_like(columns["outcome"])))
    np.testing.assert_array_equal(whole.table, expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_returns_are_rounded_to_the_nearest_unit(backend):
    """Every exponent and sign, ties, NaN, infinities and what is beyond 2^31."""
    rng = np.random.default_rng(5)
    exponents = np.repeat(np.arange(256, dtype=np.uint32), 64)
    patterns = exponents << 23 | rng.integers(0, 2**23, len(exponents), np.uint32) | rng.integers(0, 2, len(exponents),
                                                                                                 np.uint32) << 31
    x = np.concatenate([patterns.view(np.float32), SPECIAL, (np.arange(-300, 300) * 2.0**-21).astype(np.float32)])
    stats = Stats(backend, len(x))
    n = len(x)
    stats.update(dict(outcome=np.ones(n, np.uint8), final_task_ids=np.arange(n, dtype=np.int32),
                      final_steps=np.zeros(n, np.int32), final_return=x, final_cost=x[::-1].copy()))
    expected = np.array([units(v) for v in x], np.int64)
    np.testing.assert_array_equal(stats.table[:, 0, 2], expected)
    np.testing.assert_array_equal(stats.table[:, 0, 3], expected[::-1])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bad", [dict(final_task_ids=-1), dict(final_task_ids=5), dict(final_task_ids=2**31 - 1),
                                 dict(outcome=4)], ids=lambda x: "-".join(map(str, *x.items())))
def test_an_episode_outside_the_table_is_not_counted(backend, bad):
    """NumPy and eager torch on the CPU raise before they add anything; elsewhere the row adds nothing, the others
    count, and the status says so until a reset. The instance of a running episode does not matter."""
    columns = random_columns((64,), 5)
    columns["outcome"][:3] = [0, 2, 1]
    running = {k: x.copy() for k, x in columns.items()}
    if "final_task_ids" in bad:
        running["final_task_ids"][0] = bad["final_task_ids"]
    stats = Stats(backend, 5)
    stats.update(running)
    expected = table_of(columns, 5)
    assert stats.status == 0
    np.testing.assert_array_equal(stats.table, expected)
    wrong = {k: x.copy() for k, x in columns.items()}
    for name, value in bad.items():
        wrong[name][1] = value
    if backend in ("numpy", "torch-cpu"):
        with pytest.raises(ValueError, match="^mymyr: EpisodeStats.update: .*outside the 5"):
            stats.update(wrong)
        np.testing.assert_array_equal(stats.table, expected)
        return
    stats.update(wrong)
    good = {k: x.copy() for k, x in columns.items()}
    good["outcome"][1] = 0
    np.testing.assert_array_equal(stats.table, expected + table_of(good, 5))
    assert stats.status == 1
    stats.update(columns)
    assert stats.status == 1
    reset = stats.stats.reset()
    if stats.kind == "jax":
        stats.stats = reset
    assert stats.status == 0 and not stats.table.any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_totals(backend):
    columns = random_columns((512,), 3)
    stats = Stats(backend, 3)
    stats.update(columns)
    table, totals = stats.table, stats.stats.totals()
    assert isinstance(totals, rl.EpisodeTotals) and stats.stats.num_instances == 3
    values = [x.cpu().numpy() if stats.kind == "torch" else np.asarray(x) for x in totals]
    wide = stats.kind != "jax"
    integers, floats = (np.int64, np.float64) if wide else (np.int32, np.float32)
    assert [x.dtype for x in values] == [integers, integers, floats, floats]
    np.testing.assert_array_equal(values[0], table[..., 0])
    np.testing.assert_array_equal(values[1], table[..., 1])
    for k in (2, 3):
        exact = table[..., k] / 2.0**20
        if wide:
            np.testing.assert_array_equal(values[k], exact)
        else:
            np.testing.assert_allclose(values[k], exact, rtol=2.0**-22)
    before = [x.copy() for x in values]
    stats.update(columns)  # the totals are values of their own
    for x, y in zip([x.cpu().numpy() if stats.kind == "torch" else np.asarray(x) for x in totals], before):
        np.testing.assert_array_equal(x, y)


def test_totals_of_jax_with_and_without_64_bits():
    jax = pytest.importorskip("jax")
    from mymyr.rl.jax import EpisodeStats

    table = np.zeros((2, 3, 4), np.int64)
    table[0, 0] = [2**33 + 1, 2**31, -3, -(2**52) - 1]
    table[1, 2] = [2**31 - 1, 7, 2**51, 2**33 + 5]
    stats = jax.tree.unflatten(jax.tree.structure(EpisodeStats(2)),
                               (table[..., None].view(np.uint32), np.zeros(1, np.int32)))
    old = jax.config.read("jax_enable_x64")
    try:
        jax.config.update("jax_enable_x64", False)
        episodes, steps, returns, costs = map(np.asarray, jax.jit(lambda s: s.totals())(stats))
        assert episodes[0, 0] == steps[0, 0] == episodes[1, 2] == 2**31 - 1 and steps[1, 2] == 7
        assert episodes.dtype == np.int32 and returns.dtype == np.float32
        assert returns[0, 0] == np.float32(-3 * 2.0**-20) and costs[0, 0] == -(2.0**32) and returns[1, 2] == 2.0**31
        jax.config.update("jax_enable_x64", True)
        totals = [np.asarray(x) for x in jax.jit(lambda s: s.totals())(stats)]
        assert [x.dtype for x in totals] == [np.int64] * 2 + [np.float64] * 2
        for k, x in enumerate(totals):
            np.testing.assert_array_equal(x, table[..., k] * (1 if k < 2 else 2.0**-20))
    finally:
        jax.config.update("jax_enable_x64", old)


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu", "jax-cpu"])
def test_what_an_update_refuses(backend):
    stats, columns = Stats(backend, 3), random_columns((8,), 3)
    if stats.kind == "jax":
        stats.add = lambda stats, columns: stats.update(columns)
    with pytest.raises(ValueError, match="^mymyr: EpisodeStats.update: the result has no outcome, final_steps"):
        stats.stats.update({k: x for k, x in columns.items() if k not in ("outcome", "final_steps")})
    with pytest.raises(ValueError, match=r"'final_return' has shape \[4\], 'outcome' \[8\]"):
        stats.update(columns | dict(final_return=columns["final_return"][:4]))
    assert not stats.table.any()
    for count in (0, -2):
        with pytest.raises(ValueError, match="^mymyr: EpisodeStats: num_instances must be at least 1"):
            type(stats.stats)(count)
    with pytest.raises(TypeError):
        type(stats.stats)(2.5)
    if stats.kind == "jax":
        import jax

        like = {k: jax.ShapeDtypeStruct((2**12, 2**12 + 1), x.dtype) for k, x in columns.items()}
        with pytest.raises(ValueError, match="more than the 16777216 of one update"):
            jax.eval_shape(stats.stats.update, like)


# ------------------------------------------------------------------------------------------------ the environments


def as_numpy(result):
    """The columns of a step's result or a rollout as NumPy arrays."""
    values = {name: getattr(result, name) for name in COLUMNS}
    return {k: x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x) for k, x in values.items()}


OPTIONS = dict(max_steps=[6, 8, 10], step_reward=-0.3, goal_reward=1.1, costs=True)


@needs_pddl
def test_statistics_of_a_pool():
    pool = rl.CpuEnvPool(lakes("sum"), 32, seed=3, **OPTIONS)
    stats, columns = rl.EpisodeStats(3), []
    batch = pool.reset()
    with pytest.raises(ValueError, match="the result has no outcome"):
        stats.update(batch)
    for _ in range(100):
        batch = pool.step()
        stats.update(batch)
        columns.append({k: x.copy() for k, x in as_numpy(batch).items()})
    expected = table_of({k: np.stack([c[k] for c in columns]) for k in COLUMNS}, 3)
    np.testing.assert_array_equal(stats.table, expected)
    totals = stats.totals()
    assert totals.episodes.sum() > 300 and (totals.costs.sum(1) > 0).all()
    assert (totals.episodes[:, [0, 2]] > 0).any(0).all() and not totals.episodes[:, 1].any()
    np.testing.assert_array_equal(totals.steps[:, 2], totals.episodes[:, 2] * [6, 8, 10])
    stats.reset()
    assert not stats.table.any()


def torch_envs(device, count):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no visible CUDA device")
    from mymyr.rl.torch import BatchedEnv, EpisodeStats

    return SimpleNamespace(torch=torch, envs=[BatchedEnv(lakes("sum"), 48, device=device, seed=3, **OPTIONS)
                                              for _ in range(count)],
                           stats=[EpisodeStats(3, device=device) for _ in range(count)])


@needs_pddl
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_statistics_of_steps_rollouts_and_captured_graphs(device):
    """One table from every step, from the rollout, from a replayed rollout and from inside a captured graph, without a
    wait on the device."""
    case = torch_envs(device, 4 if device == "cuda" else 2)
    torch, (steps, rollouts, *captured) = case.torch, case.envs
    stats = case.stats
    if captured:
        replayed, inside = captured
        rollout = replayed.capture(12)
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph):  # records the calls, runs nothing
            for _ in range(12):
                stats[3].update(inside.step())
    columns = []
    with no_host_waits(bool(captured)):
        for _ in range(5):
            for _ in range(12):
                result = steps.step()
                stats[0].update(result)
                columns.append(result)
            stats[1].update(rollouts.rollout(12))
            if captured:
                stats[2].update(rollout.replay())
                graph.replay()
    columns = [as_numpy(r) for r in columns]
    expected = table_of({k: np.stack([c[k] for c in columns]) for k in COLUMNS}, 3)
    assert expected[..., 0].sum() > 200
    for x in stats:
        np.testing.assert_array_equal(x.table.cpu().numpy(), expected)
        assert int(x.status) == 0


@needs_pddl
@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_updates_compile_without_graph_breaks(device):
    case = torch_envs(device, 2)
    torch, (a, b), (x, y) = case.torch, case.envs, case.stats

    def loop(env, stats):
        for _ in range(4):
            stats.update(env.step())
        return stats.totals().episodes

    compiled = torch.compile(loop, fullgraph=True, backend="aot_eager")
    for _ in range(4):
        assert torch.equal(compiled(a, x), loop(b, y))
        assert torch.equal(x.table, y.table) and int(x.status) == 0
    assert x.table[..., 0].sum() > 40


@needs_pddl
@pytest.mark.needs_gil
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_statistics_of_a_torchrl_batch(device):
    """The keys of ``td["next"]``, as the documentation gives them, against the plain sums."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchrl")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no visible CUDA device")
    from mymyr.rl.torch import EpisodeStats, PlanningEnv

    env = PlanningEnv(lakes("sum"), 8, device=device, max_actions=5, **OPTIONS)
    after = env.rollout(60, break_when_any_done=False)["next"]
    stats = EpisodeStats(3, device=device)
    columns = {"outcome": after["outcome"], "final_task_ids": after["task_id"], "final_steps": after["steps"],
               "final_return": after["episode_return"], "final_cost": after["episode_cost"]}
    stats.update(columns)
    expected = table_of({k: x.cpu().numpy() for k, x in columns.items()}, 3)
    np.testing.assert_array_equal(stats.table.cpu().numpy(), expected)
    assert expected[..., 0].sum() == int(after["done"].sum()) > 20
    env.close()


@needs_pddl
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_statistics_in_a_scan(device):
    """In the carry of a jitted ``lax.scan``, of the stacked infos, and per batch under ``vmap``: one table."""
    jax = pytest.importorskip("jax")
    if device == "cuda" and jax.default_backend() == "cpu":
        pytest.skip("no visible CUDA device for JAX (set JAX_PLATFORMS)")
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without XLA FFI headers")
    import mymyr.rl.jax as rj

    env = rj.Env(lakes("sum"), device=device, **OPTIONS)

    def body(carry, _):
        state, stats = carry
        state, _, _, _, _, info = env.step(0, state)
        return (state, stats.update(info)), {k: info[k] for k in COLUMNS}

    state, _ = env.reset(3, 48)
    (_, stats), infos = jax.jit(lambda carry: jax.lax.scan(body, carry, None, length=60))((state, rj.EpisodeStats(3)))
    expected = table_of({k: np.asarray(x) for k, x in infos.items()}, 3)
    assert expected[..., 0].sum() > 200

    def read(stats):
        return np.asarray(stats.table).copy().view(np.int64)[..., 0]

    np.testing.assert_array_equal(read(stats), expected)
    np.testing.assert_array_equal(read(jax.jit(rj.EpisodeStats(3).update)(infos)), expected)
    parts = {k: x.reshape(60, 2, 24).swapaxes(0, 1) for k, x in infos.items()}
    each = jax.vmap(rj.EpisodeStats(3).update)(parts)
    tables = read(each)
    np.testing.assert_array_equal(tables.sum(0), expected)
    np.testing.assert_array_equal(tables[1], table_of({k: np.asarray(x[1]) for k, x in parts.items()}, 3))


SHARDED = """
import jax
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec
from mymyr.rl.jax import EpisodeStats
from test_rl_episode_stats import random_columns, table_of

columns = random_columns((16, 64), 11)
mesh = jax.make_mesh((4,), ("rows",), axis_types=(jax.sharding.AxisType.Auto,))
rows = jax.device_put(columns, NamedSharding(mesh, PartitionSpec(None, "rows")))
stats = jax.device_put(EpisodeStats(11), NamedSharding(mesh, PartitionSpec()))
for _ in range(3):
    stats = jax.jit(EpisodeStats.update)(stats, rows)
assert len(rows["outcome"].sharding.device_set) == 4
np.testing.assert_array_equal(np.asarray(stats.table).copy().view(np.int64)[..., 0], 3 * table_of(columns, 11))
assert int(stats.status[0]) == 0
print("ok")
"""


def test_rows_sharded_among_devices():
    pytest.importorskip("jax")
    run = run_code(SHARDED, capture_output=True, check=False, timeout=600, env={
        **os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": os.pathsep.join([os.path.dirname(__file__), os.environ.get("PYTHONPATH", "")]),
        "XLA_FLAGS": "--xla_force_host_platform_device_count=4"})
    assert run.returncode == 0 and run.stdout.strip() == "ok", run.stderr[-4000:]


def test_columns_on_another_device_are_copied():
    """A result of the CPU given to the statistics on a device, and the reverse: the copy is announced as a wait."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no visible CUDA device")
    from mymyr import cuda
    from mymyr.rl.torch import EpisodeStats

    columns = {k: torch.as_tensor(x) for k, x in random_columns((64,), 5).items()}
    for device, source in (("cuda", columns), ("cpu", {k: x.cuda() for k, x in columns.items()})):
        stats = EpisodeStats(5, device=device)
        with cuda.sync_debug_mode("error"), pytest.raises(RuntimeError, match="EpisodeStats.update waits for"):
            stats.update(source)
        stats.update(source)
        np.testing.assert_array_equal(stats.table.cpu().numpy(),
                                      table_of({k: x.numpy() for k, x in columns.items()}, 5))


def test_the_statistics_are_public():
    assert {"EpisodeStats", "EpisodeTotals"} <= set(rl.__all__)
