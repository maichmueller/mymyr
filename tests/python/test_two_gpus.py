"""mymyr on the second of two GPUs: what runs on ``cuda:1`` while ``cuda:0`` is torch's current device gives the bytes
of ``cuda:0``, eagerly, captured and jitted, leaves its results on its own device and the current device as it was; and
two processes with a GPU each train as one process does. Skipped with fewer than two visible GPUs
(``CUDA_VISIBLE_DEVICES=0,1``); the programs of jax_shard_cases.py run over two GPUs in test_rl_jax_shards.py."""

import dataclasses
import subprocess
import sys

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import BLOCKS, ROOT, cuda_graph, text_task
from encoding_fixtures import batch_arrays

torch = pytest.importorskip("torch")
if torch.cuda.device_count() < 2:
    pytest.skip("fewer than two visible CUDA devices", allow_module_level=True)
cuda = pytest.importorskip("mymyr.cuda", reason="mymyr was built without the CUDA backend", exc_type=ImportError)
if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the loki front end", allow_module_level=True)

import mymyr.rl.torch as rt  # noqa: E402
from mymyr.encoding import wl  # noqa: E402
from test_rl_lookahead_torch import TREES, VIEW  # noqa: E402
from test_rl_previous import PARTS  # noqa: E402

N = 48
RESULT = ("status", "cost", "expanded", "generated", "evaluations", "reopened", "states", "goal_node")


@pytest.fixture(scope="module")
def table():
    return rl.TaskTable.from_pddl(BLOCKS / "domain.pddl", [BLOCKS / "probBLOCKS-8-0.pddl", BLOCKS / "smedium.pddl"])


def numeric_table():
    return rl.as_table(mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-counters.txt")))


def tensors_of(value, device, name=""):
    """The tensors in ``value`` by name, on the host; each must be on ``device``."""
    if isinstance(value, torch.Tensor):
        assert value.device == device, (name, value.device)
        return {name: value.detach().cpu().numpy().copy()}
    if hasattr(value, "as_dict"):  # an encoded batch
        for key, x in value.as_dict("torch").items():
            assert not isinstance(x, torch.Tensor) or x.device == device, (name, key, x.device)
        return {f"{name}.{key}": x for key, x in batch_arrays(value).items()}
    if dataclasses.is_dataclass(value):
        value = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    elif hasattr(value, "_asdict"):
        value = value._asdict()
    elif isinstance(value, (tuple, list)):
        value = dict(enumerate(value))
    if not isinstance(value, dict):
        return {} if value is None else {name: value}
    out = {}
    for key, x in value.items():
        out.update(tensors_of(x, device, f"{name}.{key}"))
    return out


def on_both(work):
    """``work(device)`` on ``cuda:0`` and on ``cuda:1``, with ``cuda:0`` current: the same bytes."""
    results = []
    with torch.cuda.device(0):
        for k in (1, 0):  # the second GPU first: nothing on the first has prepared anything
            device = torch.device("cuda", k)
            results.append(tensors_of(work(device), device))
            assert torch.cuda.current_device() == 0
    got, want = results
    assert got.keys() == want.keys() and any(isinstance(x, np.ndarray) and x.size for x in want.values())
    for name, x in want.items():
        y = got[name]
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), name
        else:
            assert x == y, name


def state_of(env):
    return {name: getattr(env, name) for name in ("states", "task_ids", "count", "draws", "steps", "episode_return")}


def modulo_policy(env, obs):
    return (obs.states[:, 0] % 7) % obs.count.clamp(min=1)


@pytest.mark.parametrize("capacities", [None, dict(entities=1 << 12, args=1 << 15, targets=1 << 12)])
def test_environments_of_a_suite(table, capacities):
    """The general path, and observations whose encoders read the previous states."""
    data = ROOT / "tests/data/probabilistic"
    other = mymyr.Task.from_pddl(data / "tires.pddl", data / "tires-p1.pddl").determinized()
    suite = rl.TaskSuite([table, rl.as_table(other)])
    encoders = [encoding.FlatRelationEncoder(x, **PARTS) for x in suite.tables]

    def work(device):
        env = rt.BatchedEnv(suite, N, device=device, seed=3, max_steps=9, track_visited=32, observation=encoders,
                            obs_capacities=capacities and [capacities, capacities])
        out = env.rollout(7)
        env.check_errors()
        seen = env.observation()
        return dict(state_of(env), action=out.action, reward=out.reward, previous=seen.inputs["previous"],
                    obs=seen.encoding.batches)

    on_both(work)


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize("captured", [False, True])
def test_environments(table, numeric, captured):
    tasks = numeric_table() if numeric else table

    def work(device):
        options = {} if numeric else dict(observation=encoding.FlatRelationEncoder(tasks), track_visited=32,
                                          obs_capacities=dict(entities=1 << 12, args=1 << 14))
        env = rt.BatchedEnv(tasks, N, device=device, seed=3, max_steps=9, **options)
        stats = rt.EpisodeStats(env.num_instances, device=device)
        rollout = env.capture(7, modulo_policy, final=True).replay if captured else None
        out = [rollout() if captured else env.rollout(7, modulo_policy, final=True) for _ in range(2)][-1]
        env.check_errors()
        stats.update(out)
        named = {name: getattr(out, name) for name in ("states", "count", "action", "reward", "terminated", "truncated",
                                                       "final_states")}
        random = env.rollout(3)
        return dict(state_of(env), out=named, stats=stats.table, random=random.action,
                    obs=None if numeric else env.observation().encoding)

    on_both(work)


@pytest.mark.needs_gil
@pytest.mark.parametrize("graph", [False, True])
def test_planning_env(table, graph):
    pytest.importorskip("torchrl")

    def work(device):
        env = rt.PlanningEnv(table, N, device=device, seed=5, max_steps=6, max_actions=4, graph=graph)
        assert env.graph == graph
        data = env.rollout(9, break_when_any_done=False)
        return dict(state_of(env.batched), **{"-".join(key) if isinstance(key, tuple) else key: x
                                              for key, x in data.items(True, True)})

    on_both(work)


@pytest.mark.parametrize("captured", [False, True])
def test_walks_and_a_bank_of_starts(table, captured):
    def work(device):
        walks = rt.RandomWalks(table, 32, 6, 5, seed=2, device=device, first_row=32, total_rows=96)
        env = rt.BatchedEnv(table, N, device=device, seed=1, goals=True, starts=32, max_steps=8)
        if captured:
            graph = walks.capture(4, 3, atoms=2)
            starts = [graph.replay() for _ in range(2)][-1]
        else:
            starts = [walks(4, 3, atoms=2) for _ in range(2)][-1]
        env.set_starts(starts)
        env.reset()
        out = env.capture(6).replay() if captured else env.rollout(6)
        walks.check_errors()
        env.check_errors()
        return dict(state_of(env), starts=tuple(starts), action=out.action, start_ids=env.start_ids)

    on_both(work)


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("algorithm", ["gbfs", "beam"])
def test_searches_of_a_batch(table, algorithm, captured):
    def value(batch):
        return (batch.states[:, 0] % 11).to(torch.float32)

    def work(device):
        search = rt.BatchSearch(table, algorithm, device=device, searches=6, width=3, max_states=80)
        ids = torch.arange(6, dtype=torch.int32, device=device) % 2
        result = search.capture(value, steps=4).run(task_ids=ids) if captured else search.run(value, task_ids=ids)
        assert result.status.device == device
        return {name: getattr(result, name) for name in RESULT}

    on_both(work)


@pytest.mark.parametrize("captured", [False, True])
def test_lookaheads(table, captured):
    def work(device):
        look = rt.IwLookahead(table, searches=4, max_nodes=50, device=device)
        ids = torch.arange(4, dtype=torch.int32, device=device) % 2
        trees = look.capture(task_ids=ids, steps=50)(task_ids=ids) if captured else look(task_ids=ids, steps=50)
        horizon = trees.horizon()
        paths = trees.paths(torch.ones(4, dtype=torch.int32, device=device), 3)
        return dict(trees={name: getattr(trees, name) for name in TREES}, paths=tuple(paths),
                    horizon={name: getattr(horizon, name) for name in VIEW})

    on_both(work)


@pytest.mark.parametrize("captured", [False, True])
def test_encoders_and_wl(table, captured):
    encoder = encoding.FlatRelationEncoder(table)
    capacities = dict(graphs=N, entities=1 << 12, args=1 << 14)

    def work(device):
        env = rt.BatchedEnv(table, N, device=device, seed=4)
        env.rollout(5)
        states, ids = env.states.clone(), env.task_ids.clone()

        def encoded():
            batch = encoder.encode(states, ids, capacities=capacities)
            return batch, wl.refine(batch, 2, max_entities=64)

        batch, colors = encoded()
        if captured:
            graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream(device)
            with torch.cuda.stream(stream):
                encoded()  # (the encoder's tables, on the stream of the capture)
            with torch.cuda.device(device), cuda_graph(graph, stream=stream):
                batch, colors = encoded()
            with torch.cuda.device(device):
                graph.replay()
                torch.cuda.synchronize()
        return dict(batch=batch, colors=tuple(colors) if isinstance(colors, tuple) else vars(colors))

    on_both(work)


@pytest.mark.parametrize("kind", ["add", "ff", "h2", "lmcut"])
def test_row_functions(table, kind):
    heuristic = rl.RowHeuristic(table, kind)

    def work(device):
        env = rt.BatchedEnv(table, N, device=device, seed=4)
        env.rollout(5)
        states, ids = env.states.clone(), env.task_ids.clone()
        value, status = heuristic(states, ids)
        expansion = rl.expand(table, states, ids, framework="torch")
        relabelled = rl.her_relabel(states[None], torch.ones(1, N, dtype=torch.bool, device=device), k=1, seed=3,
                                    env_ids=env.env_ids)
        return dict(value=value, status=status, goal=rl.is_goal(table, states, ids), relabelled=relabelled[0],
                    succ=torch.as_tensor(expansion.succ, device=device),
                    offsets=torch.as_tensor(expansion.offsets, device=device))

    on_both(work)


@pytest.mark.parametrize("name", ["blocks__probBLOCKS-8-0", "miconic-simpleadl__s10-2", "philosophers__p03-phil4"])
def test_device_searches_with_a_context_of_the_second_gpu(name):
    results = []
    for k in (1, 0):
        task = text_task(name)
        ctx = cuda.Context(k, max_bytes=1 << 30)
        layers = cuda.brfs(task, ctx=ctx, max_states=20_000)
        best = cuda.gbfs(task, heuristic="ff", ctx=ctx, max_expanded=2_000)
        climb = cuda.ehc(task, ctx=ctx, max_expanded=2_000, max_seconds=60)
        results.append([(str(r.status), [str(a) for a in r.plan], r.cost, r.stats.expanded, r.stats.generated)
                        for r in (layers, best, climb)])
        assert torch.cuda.current_device() == 0
    assert results[0] == results[1]


def test_a_state_space_on_the_second_gpu():
    def work(device):
        space = cuda.state_space(text_task("philosophers__p03-phil4"), device=device.index)
        return dict(space.arrays("torch"), states=torch.tensor(space.num_states, device=device))

    on_both(work)


def test_jax_environments_on_the_second_gpu(table):
    jax = pytest.importorskip("jax")
    import mymyr.rl.jax as rj

    devices = jax.devices("gpu")
    encoder = encoding.FlatRelationEncoder(table)
    results = []
    for device in (devices[1], devices[0]):
        env = rj.Env(table, device=device, max_steps=5, goals=True, observation=encoder,
                     obs_capacities=dict(entities=1 << 12, args=1 << 14))
        walks = rj.RandomWalks(table, 4, 4, device=device)
        state = env.reset(0, N)[0]

        @jax.jit
        def loop(state, env=env, walks=walks):  # the device's native objects are made in here, inside the scan
            state, out = env.rollout(1, state, 6)
            return state, out.action, out.reward, out.obs, walks(2, N, 3, 2)

        out = loop(state)
        env.check_errors()
        leaves = jax.tree_util.tree_leaves(out)
        assert all(x.devices() == {device} for x in leaves)
        results.append([np.asarray(x) for x in leaves])
    assert len(results[0]) == len(results[1])
    for k, (got, want) in enumerate(zip(*results)):
        assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes(), k


SECOND_ONLY = """
import sys, threading
import numpy as np, torch, mymyr, mymyr.cuda
import mymyr.rl.torch as rt
from mymyr import encoding, rl

task = mymyr.Task.from_pddl(*sys.argv[1:3])
table = rl.TaskTable([task])
x = rl.initial_states(table, np.zeros(3, np.int32)).view(np.int64)
want = rl.expand(table, x, np.zeros(3, np.int32))
t, ids = torch.from_numpy(x.copy()).to("cuda:1"), torch.zeros(3, dtype=torch.int32, device="cuda:1")


def calls():
    for stream in (None, torch.cuda.Stream(device=1)):
        got = rl.expand(table, t, ids, stream=stream)
        assert np.array_equal(got.succ.cpu().numpy().view(np.int64), np.asarray(want.succ).view(np.int64))
        torch.cuda.synchronize(1)
    device = mymyr.cuda.DeviceTask(task, mymyr.cuda.Context(1))
    assert not device.goal(t).any()
    encoding.FlatRelationEncoder(table).encode(t, ids)
    env = rt.BatchedEnv(table, 4, device="cuda:1", seed=1, max_steps=5)
    env.rollout(3)
    env.check_errors()


def checked():
    try:
        calls()
    except BaseException as e:
        errors.append(e)


errors = []
calls()
threads = [threading.Thread(target=checked) for _ in range(2)]
for th in threads:
    th.start()
for th in threads:
    th.join()
if errors:
    raise errors[0]
assert torch.cuda.current_device() == 0 and torch.cuda.memory_reserved(0) == 0
"""


def test_a_process_that_uses_the_second_gpu_only():
    """torch then selects a GPU in a variable of its own until something uses it."""
    domain = ROOT / "tests/data/benchmarks/small/gripper"
    paths = [str(domain / "domain.pddl"), str(domain / "test_problem.pddl")]
    done = subprocess.run([sys.executable, "-c", SECOND_ONLY, *paths], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
