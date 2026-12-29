"""``actions="label"`` in every environment: CpuEnvPool, the torch BatchedEnv and the JAX Env step the same labels and
give the same bytes, which are those of the index mode on the same walk; labels that name no applicable action do not
move and set ``invalid``. Also label mode in step paths, rollouts, evaluations, saved states, input providers and action
observations, and the action masks of mymyr.rl.jax, with which a policy chooses labels.

Without torch or JAX the cases of that environment are skipped. The GPU cases run only when a GPU is made visible
explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_rl_label_envs.py
"""

import os

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, assert_same, no_host_waits, text_task
from test_rl_evaluate import walks
import numeric_levels_task
from test_rl_inputs import table as rollout_table  # noqa: F401

# the fields of a step that the three environments report under one name
STEP = ("reward", "terminated", "truncated", "goal", "invalid", "revisited", "schema", "binding", "outcome",
        "final_task_ids", "final_steps", "final_return", "cost", "final_cost", "final_states")
STATE = ("states", "task_ids", "steps", "count", "at_goal")
BACKENDS = ["pool", "torch-cpu", "torch-cuda", "jax-cpu", "jax-cuda"]
NUMERIC = ROOT / "tests/data/numeric_tasks/cs-counters.txt"


def torch_of(device):
    torch = pytest.importorskip("torch")
    rt = pytest.importorskip("mymyr.rl.torch")
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
        torch.cuda.set_per_process_memory_fraction(0.1)
    return torch, rt


def jax_of(device):
    jax = pytest.importorskip("jax")
    rj = pytest.importorskip("mymyr.rl.jax")
    from mymyr._core import _rl_jax

    if not _rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    if device == "cuda":
        try:
            found = jax.devices("gpu")
        except RuntimeError:
            found = []
        if not found:
            pytest.skip("JAX sees no CUDA device")
    return jax, rj


def numeric_task():
    return mymyr.Task.from_text(str(NUMERIC))


def tables(name, n=12):
    """The table of a case and the instance of each of n environments."""
    if name.startswith("walks"):
        table = walks()  # one instance starts in its goal, one in a dead end, the others are a few steps from the goal
    elif name in ("suite", "sampled"):
        table = rl.TaskSuite.group([text_task("gripper__prob05"), text_task("blocks__probBLOCKS-8-0")])
    elif name in ("levels", "gauges"):
        table = numeric_levels_task.table() if name == "levels" else numeric_levels_task.gauges()
    else:
        table = rl.TaskTable([numeric_task() if name == "numeric" else text_task(name)])
    return table, (np.arange(n) % len(table)).astype(np.int32)


def host(x):
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x)


def normal(name, x):
    """One field as the NumPy array whose bytes the environments share."""
    a = np.ascontiguousarray(host(x))
    if name in ("states", "final_states"):
        return a.view(np.uint64)
    return a.astype(np.uint8) if a.dtype == bool else a


class Pool:
    def __init__(self, table, ids, seed=5, **options):
        self.env = rl.CpuEnvPool(table, len(ids), seed=seed, threads=3, **options)
        self.first = self.env.reset(task_ids=ids)

    def state(self):
        return {name: normal(name, getattr(self.first, name)) for name in STATE}

    def step(self, action, next_ids):
        batch = self.env.step(actions=action, next_task_ids=next_ids)
        return {name: normal(name, getattr(batch, name)) for name in STEP + STATE}


class Torch:
    def __init__(self, table, ids, device, seed=5, **options):
        self.torch, rt = torch_of(device)
        self.env = rt.BatchedEnv(table, len(ids), device=device, task_ids=self.torch.from_numpy(ids.copy()), seed=seed,
                                 **options)
        self.env.reset(task_ids=self.tensor(ids))  # a second reset, as the pool's: the sampling counters agree

    def tensor(self, x):
        return self.torch.from_numpy(np.ascontiguousarray(x, np.int32)).to(self.env.device)

    def state(self):
        obs = self.env.observation()
        return {name: normal(name, getattr(obs if hasattr(obs, name) else self.env, name)) for name in STATE}

    def step(self, action, next_ids):
        step = self.env.step(tuple(map(self.tensor, action)), final=True,
                             next_task_ids=None if next_ids is None else self.tensor(next_ids))
        return {**{name: normal(name, getattr(step, name)) for name in STEP},
                **{name: normal(name, getattr(step if hasattr(step, name) else self.env, name)) for name in STATE}}


class Jax:
    def __init__(self, table, ids, device, seed=5, **options):
        jax, rj = jax_of(device)
        self.env = rj.Env(table, device=device, **options)
        self.seed = seed
        self.now, _ = self.env.reset(seed, ids)
        # a second reset, as the pool's (which its constructor reset before): the sampling counters agree
        self.now, _ = self.env.reset_where(self.now, np.ones(len(ids), bool), ids)
        self._step = jax.jit(self.env.step, static_argnames=("final",))
        self.calls = 0

    def state(self):
        return {name: normal(name, getattr(self.now, name)) for name in STATE}

    def step(self, action, next_ids):
        with no_host_waits(self.env.device.platform != "cpu" and self.calls > 0):
            self.now, _, reward, terminated, truncated, info = self._step(self.seed, self.now, action,
                                                                          next_task_ids=next_ids, final=True)
        self.calls += 1
        fields = dict(info, reward=reward, terminated=terminated, truncated=truncated)
        return {**{name: normal(name, fields[name]) for name in STEP},
                **{name: normal(name, getattr(self.now, name)) for name in STATE}}


def make(backend, table, ids, **options):
    if backend == "pool":
        return Pool(table, ids, **options)
    kind, device = backend.split("-")
    return (Torch if kind == "torch" else Jax)(table, ids, device, **options)


def expansion(table, states, ids):
    return rl.expand(table, states, ids if len(table) > 1 else None, witness_pruning=False)


def choose(table, states, ids, previous, t):
    """For each row: the label (schema, binding with one column more than needed, its tail junk) of a successor that
    the state words choose, or a label that names no applicable action, and the successor index that does the same in
    index mode (-1: invalid)."""
    exp = expansion(table, states, ids)
    offsets = np.asarray(exp.offsets, np.int64)
    n, width = len(states), table.label_width
    schema = np.zeros(n, np.int32)
    binding = np.full((n, width + 1), 7, np.int32)
    index = np.full(n, -1, np.int64)

    def arity(row):
        return int((np.asarray(exp.binding[row]) >= 0).sum())

    for i in range(n):
        first, count = int(offsets[i]), int(offsets[i + 1] - offsets[i])
        if count:
            a = (int(np.bitwise_xor.reduce(states[i])) * 2654435761 + 7 * t + i) % count
            index[i] = a
            row = first + a
            schema[i] = exp.schema[row]
            binding[i, :arity(row)] = np.asarray(exp.binding[row])[:arity(row)]
        if t % 3 != 1 or i >= 6:
            continue
        index[i] = -1
        if i == 0:
            schema[i] = -1
        elif i == 1:
            schema[i] = 10**6
        elif i in (2, 3) and count and arity(first + 0):
            binding[i, 0] = -1 if i == 2 else 10**6
        elif i == 4 and previous is not None:  # the label of the step before: applicable again or not
            schema[i], binding[i] = previous[0][i], previous[1][i]
            for row in range(first, first + count):
                if exp.schema[row] == schema[i] and np.array_equal(exp.binding[row][:arity(row)],
                                                                   binding[i, :arity(row)]):
                    index[i] = row - first
        else:
            schema[i] = -7
    return (schema, binding), index


def walk_options(autoreset):
    return dict(max_steps=5, autoreset=autoreset, sampler=None, track_visited=True, costs=True, step_reward=-1.0,
                goal_reward=5.0, dead_end_reward=-3.0)


@pytest.mark.parametrize("autoreset", [False, True])
@pytest.mark.parametrize("name", ["gripper__prob05", "logistics00__probLOGISTICS-6-1", "suite", "sampled", "numeric",
                                  "levels", "gauges", "walks", "walks-stuck"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_one_walk_one_result(backend, name, autoreset):
    """A label-mode environment against an index-mode CpuEnvPool on the same walk, field by field, byte for byte.
    "sampled": the autoresets draw their instances. "numeric", "levels", "gauges": numeric values, with conditional
    effects and costs that depend on the state in the last two. "walks", "gauges": goals and dead ends are reached;
    "walks-stuck": the dead ends do not end their episodes."""
    table, ids = tables(name)
    options = walk_options(autoreset)
    if name == "sampled":
        options["sampler"] = "uniform"
    if name == "walks-stuck":
        options["dead_end_terminal"] = False
    reference = Pool(table, ids, **options)
    env = make(backend, table, ids, actions="label", **options)
    now, got = reference.state(), env.state()
    assert np.array_equal(got["count"], (now["count"] > 0).astype(np.int32))
    for name_ in ("states", "task_ids", "steps", "at_goal"):
        assert got[name_].tobytes() == now[name_].tobytes(), name_
    previous, seen = None, dict(invalid=0, truncated=0, moved=0, goal=0, terminated=0, dead_end=0, stuck=0)
    states, task_ids = now["states"], now["task_ids"]
    for t in range(24):
        labels, index = choose(table, states, task_ids, previous, t)
        next_ids = None if name == "sampled" else ((task_ids + t % 2) % len(table)).astype(np.int32)
        want = reference.step(index, next_ids)
        got = env.step(labels, next_ids)
        want["count"] = (want["count"] > 0).astype(np.int32)  # label mode: whether an applicable action exists
        for field in STEP + STATE:
            assert got[field].shape == want[field].shape, (t, field)
            assert got[field].dtype.itemsize == want[field].dtype.itemsize, (t, field)
            assert got[field].tobytes() == want[field].tobytes(), (t, field, got[field], want[field])
        previous, states, task_ids = labels, want["states"], want["task_ids"]
        for key in ("invalid", "truncated", "goal", "terminated"):
            seen[key] += int(want[key].sum())
        seen["moved"] += int((want["schema"] >= 0).sum())
        seen["dead_end"] += int((want["reward"] == options["step_reward"] + options["dead_end_reward"]).sum())
        seen["stuck"] += int((want["count"] == 0).sum())
    assert seen["invalid"] and seen["truncated"] and seen["moved"], seen
    if name.startswith("walks") or name == "gauges":  # (the other tables' goals are too far for this walk)
        assert seen["goal"] and seen["terminated"] and seen["dead_end"] and seen["stuck"], seen


@pytest.mark.parametrize("backend", BACKENDS)
def test_illegal_labels_do_not_move(backend):
    table, ids = tables("blocks__probBLOCKS-8-0", 6)
    env = make(backend, table, ids, actions="label", autoreset=False, step_reward=-3.0, sampler=None, costs=True)
    before = env.state()["states"]
    exp = expansion(table, before, ids)
    first = np.asarray(exp.offsets, np.int64)[:-1]
    schema = np.asarray(exp.schema)[first].astype(np.int32)
    binding = np.asarray(exp.binding)[first].astype(np.int32)
    names, objects = table.num_schemas, table.max_objects
    schema[0], schema[1] = -1, names
    binding[2, 0], binding[3, 0] = -1, objects
    schema[4] = np.iinfo(np.int32).min
    binding[5, 0] = np.iinfo(np.int32).max
    got = env.step((schema, binding), ids)
    assert got["invalid"].all() and not got["terminated"].any()
    assert got["states"].tobytes() == before.tobytes()
    assert (got["reward"] == -3.0).all() and (got["schema"] == -1).all() and (got["binding"] == -1).all()
    assert (got["count"] == 1).all() and (got["steps"] == 1).all()


INTEGERS = (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64)


@pytest.mark.parametrize("backend", ["pool", "jax-cpu", "jax-cuda"])  # (a BatchedEnv takes int32 tensors)
def test_labels_of_every_integer_dtype(backend):
    """step and step_path take labels of any integer dtype, NumPy or JAX arrays, as they take int32 ones; an unsigned or
    wider value beyond int32 names nothing, also where its low 32 bits would."""
    table, ids = tables("blocks__probBLOCKS-8-0", 3)
    env = make(backend, table, ids, actions="label", sampler=None, autoreset=False)
    start = env.state()["states"]
    exp = expansion(table, start, ids)
    first = np.asarray(exp.offsets, np.int64)[:-1]
    schema = np.asarray(exp.schema)[first].astype(np.int64)
    binding = np.maximum(np.asarray(exp.binding)[first], 0).astype(np.int64)  # (columns past the arity are not read)
    reached = np.asarray(exp.succ)[first]
    frameworks = [np.asarray]
    if backend != "pool":
        jax, _ = jax_of(backend.split("-")[1])
        frameworks.append(jax.numpy.asarray)

    def one_step(labels):
        if backend == "pool":
            env.env.reset(task_ids=ids)
            batch = env.env.step(actions=labels)
            return batch.states, batch.invalid
        _, _, _, _, _, info = env.env.step(5, env.now, labels, final=True)
        return info["final_states"], info["invalid"]

    def one_path(labels, length, T):
        paths = [a.reshape((3, 1) + a.shape[1:]).repeat(T, 1) for a in labels]
        if backend == "pool":
            env.env.reset(task_ids=ids)
            path = env.env.step_path(*paths, None, length, final=True)
        else:
            _, path = env.env.step_path(env.now, *paths, None, length, final=True)
        return path.final_states, path.invalid, path.steps

    for array in frameworks:
        for dtype in INTEGERS:
            if array is not np.asarray and np.dtype(dtype).itemsize == 8:  # JAX has none without x64
                continue
            labels = (array(schema.astype(dtype)), array(binding.astype(dtype)))
            states, invalid = one_step(labels)
            assert not host(invalid).any(), dtype
            assert normal("states", states).tobytes() == normal("states", reached).tobytes(), dtype
            # (a length in the labels' dtype, on paths longer than int8 reaches)
            states, invalid, steps = one_path(labels, array(np.ones(3, dtype)), 130)
            assert not host(invalid).any() and (host(steps) == 1).all(), dtype
            assert normal("states", states).tobytes() == normal("states", reached).tobytes(), dtype
    beyond = [schema.astype(np.uint32) + np.uint32(2**31), schema.astype(np.uint64) + np.uint64(2**32),
              schema + 2**32]
    for schemas in beyond:
        states, invalid = one_step((schemas, binding))
        assert host(invalid).all(), schemas
        assert normal("states", states).tobytes() == start.tobytes()
        assert host(one_path((schemas, binding), np.ones(3, np.int32), 1)[1]).all(), schemas


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_jax_indices_of_narrow_dtypes(dev):
    """Successor indices in int8 or int16 JAX arrays are the indices they hold."""
    jax, rj = jax_of(dev)
    env = rj.Env(text_task("blocks__probBLOCKS-8-0"), device=dev, sampler=None)
    state, _ = env.reset(0, 3)
    want = env.step(0, state, np.zeros(3, np.int32))
    for dtype in (np.int8, np.uint8, np.int16, np.uint16):
        for step in (env.step, jax.jit(env.step)):
            got = step(0, state, jax.numpy.asarray(np.zeros(3, dtype)))
            assert not np.asarray(got[5]["invalid"]).any(), dtype
            np.testing.assert_array_equal(np.asarray(got[0].states), np.asarray(want[0].states))


def test_pool_names_the_host_arrays_of_a_path():
    """The refusal of a device array lists the arrays that step_path reads."""
    class OnDevice:
        is_cuda = True

    for mode, listed in (("label", "'schema', 'binding' and 'length'"), ("index", "'index' and 'length'")):
        pool = rl.CpuEnvPool(text_task("blocks__probBLOCKS-8-0"), 2, actions=mode)
        pool.reset()
        with pytest.raises(TypeError, match=f"^mymyr: CpuEnvPool.step_path: {listed} must be host arrays"):
            pool.step_path(OnDevice(), OnDevice(), OnDevice(), OnDevice())


def test_pool_refusals():
    task = text_task("blocks__probBLOCKS-8-0")
    pool = rl.CpuEnvPool(task, 3, actions="label", autoreset=False)
    assert pool.actions == "label" and rl.CpuEnvPool(task, 1).actions == "index"
    pool.reset()
    schema, binding = np.zeros(3, np.int32), np.zeros((3, pool.label_width), np.int32)
    for action in (None, np.zeros(3, np.int64), [0, 0, 0], (schema,), (schema, binding, schema)):
        with pytest.raises((ValueError, TypeError), match="mymyr: "):
            pool.step(actions=action)
    with pytest.raises(ValueError, match="^mymyr: label mode requires action=\\(schema, binding\\)"):
        pool.step()
    with pytest.raises(ValueError, match="^mymyr: 'schema' must have shape \\[3\\]"):
        pool.step(actions=(schema[:2], binding))
    with pytest.raises(ValueError, match="^mymyr: 'binding' must have shape \\[3, L\\]"):
        pool.step(actions=(schema, binding[0]))
    with pytest.raises(ValueError, match="^mymyr: env: label binding stride is below"):
        pool.step(actions=(schema, binding[:, :0]))
    with pytest.raises(TypeError, match="^mymyr: 'schema' must hold integers"):
        pool.step(actions=(schema.astype(np.float32), binding))
    # values beyond int32 name nothing
    huge = np.full(3, 2**40, np.int64)
    assert pool.step(actions=(huge, binding)).invalid.all()
    with pytest.raises(ValueError, match="^mymyr: actions must be 'index' or 'label'"):
        rl.CpuEnvPool(task, 1, actions="ground")
    with pytest.raises(ValueError, match="^mymyr: label actions require actions='label'"):
        indexed = rl.CpuEnvPool(task, 3)
        indexed.reset()
        indexed.step(actions=(schema, binding))


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_jax_refusals(dev):
    jax, rj = jax_of(dev)
    task = text_task("blocks__probBLOCKS-8-0")
    env = rj.Env(task, device=dev, actions="label", sampler=None)
    state, _ = env.reset(0, 3)
    schema, binding = np.zeros(3, np.int32), np.zeros((3, env.label_width), np.int32)
    for action in (None, np.zeros(3, np.int32), (schema,), [schema, binding]):
        with pytest.raises(ValueError, match="^mymyr: label mode requires action=\\(schema, binding\\)"):
            env.step(0, state, action)
    with pytest.raises(ValueError, match="^mymyr: 'schema' must have shape \\[3\\]"):
        env.step(0, state, (schema[:2], binding))
    with pytest.raises(ValueError, match="^mymyr: 'binding' must have shape \\[3, L\\]"):
        env.step(0, state, (schema, binding[0]))
    with pytest.raises(ValueError, match="^mymyr: env: label binding stride is below"):
        env.step(0, state, (schema, binding[:, :0]))
    with pytest.raises(TypeError, match="^mymyr: 'binding' must hold integers"):
        env.step(0, state, (schema, binding.astype(np.float32)))
    with pytest.raises(ValueError, match="^mymyr: label mode has no random policy"):
        env.random_actions(0, state)
    with pytest.raises(ValueError, match="^mymyr: Env.rollout: label mode has no random policy"):
        env.rollout(0, state, 4)
    with pytest.raises(ValueError, match="^mymyr: Env.rollout: a label mode policy returns \\(schema, binding\\)"):
        env.rollout(0, state, 2, lambda obs, key: jax.numpy.zeros(3, jax.numpy.int32))
    with pytest.raises(ValueError, match="^mymyr: Env.rollout: the policy's binding must have at least the"):
        env.rollout(0, state, 2, lambda obs, key: (jax.numpy.zeros(3, jax.numpy.int32),
                                                   jax.numpy.zeros((3, 0), jax.numpy.int32)))
    step = env.step(0, state, (schema, binding), final=True)
    item = rj.transition_item(env.observation(state), (schema, binding), step)
    assert (np.asarray(item["action"]) == -1).all() and np.array_equal(item["schema"], step[5]["schema"])
    with pytest.raises(ValueError, match="^mymyr: the mctx adapter"):
        rj.mctx_recurrent_fn(env, lambda params, obs: obs, num_actions=4)
    indexed = rj.Env(task, device=dev, sampler=None)
    state, _ = indexed.reset(0, 3)
    with pytest.raises(ValueError, match="^mymyr: label actions require actions='label'"):
        indexed.step(0, state, (schema, binding))
    with pytest.raises(ValueError, match="^mymyr: actions must be 'index' or 'label'"):
        rj.Env(task, device=dev, actions="ground")
    if dev == "cuda":
        with pytest.raises(ValueError, match="^mymyr: device env: label actions run on the device's fast path only"):
            rj.Env(task, device=dev, actions="label", path="general")


def pick(mask, number):
    """The (number % count)-th set column of each row of a bool mask [N, C] in jnp (0 for an empty row)."""
    import jax.numpy as jnp

    count = mask.sum(axis=1)
    rank = number % jnp.maximum(count, 1)
    return jnp.argmax((jnp.cumsum(mask, axis=1) == rank[:, None] + 1) & mask, axis=1).astype(jnp.int32)


def arities(table):
    """[domains, S]: the schema arities of a table or suite (0 past a domain's schemas)."""
    domains = list(table.tables) if isinstance(table, rl.TaskSuite) else [table]
    out = np.zeros((len(domains), max(t.num_schemas for t in domains)), np.int32)
    for d, t in enumerate(domains):
        out[d, : t.num_schemas] = t.schema_arities
    return out


def with_argument(table, schema, task_ids, depth):
    """``schema`` where it names a schema with a parameter at ``depth``, else -1; NumPy or jnp arrays."""
    if isinstance(schema, np.ndarray):
        xp, of, domain = np, arities(table), rl.task_domains(table, task_ids)
    else:
        import jax.numpy as xp

        of, domain = xp.asarray(arities(table)), rl.task_domains(table, task_ids)
    return xp.where((schema >= 0) & (of[domain, xp.maximum(schema, 0)] > depth), schema, -1)


def mask_policy(rj, env):
    """A jittable label policy: schema and arguments chosen from the action masks, by a key."""
    import jax
    import jax.numpy as jnp

    width = env.label_width

    def policy(obs, key):
        states, ids = obs.states, obs.task_ids
        n = states.shape[0]
        numbers = jax.random.randint(key, (width + 1, n), 0, 1 << 30)
        applicable, _ = rj.applicable_schemas(env.table, states, ids)
        schema = jnp.where(applicable.any(axis=1), pick(applicable, numbers[0]), -1)
        binding = jnp.full((n, width), -1, jnp.int32)
        for depth in range(width):
            selected = with_argument(env.table, schema, ids, depth)
            objects, _ = rj.applicable_objects(env.table, states, selected, binding, depth, ids)
            binding = binding.at[:, depth].set(jnp.where(objects.any(axis=1), pick(objects, numbers[depth + 1]), -1))
        return (schema, binding), {"choices": applicable.sum(axis=1)}

    return policy


@pytest.mark.parametrize("name", ["gripper__prob05", "logistics00__probLOGISTICS-6-1", "suite", "numeric", "levels",
                                  "gauges"])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_jax_masks_equal_the_host(dev, name):
    """rl.jax.applicable_schemas / applicable_objects / is_applicable, eager and jitted, against rl's on host rows."""
    jax, rj = jax_of(dev)
    import jax.numpy as jnp

    table, ids = tables(name, 16)
    pool = Pool(table, ids, actions="label", sampler=None)
    states = pool.state()["states"]
    rng = np.random.default_rng(3)
    task_ids = ids if len(table) > 1 else None
    place = jax.devices("gpu" if dev == "cuda" else "cpu")[0]
    halves = jax.device_put(jnp.asarray(states.view(np.uint32)), place)
    jids = None if task_ids is None else jax.device_put(jnp.asarray(task_ids), place)
    schemas = jax.jit(lambda s, i: rj.applicable_schemas(table, s, i))
    objects = jax.jit(lambda s, a, p, i, depth: rj.applicable_objects(table, s, a, p, depth, i), static_argnums=(4,))
    check = jax.jit(lambda s, a, b, i: rj.is_applicable(table, s, a, b, i))
    host_schemas = rl.applicable_schemas(table, states, task_ids)
    for mask, status in (rj.applicable_schemas(table, halves, jids), schemas(halves, jids)):
        assert int(status) == 0
        np.testing.assert_array_equal(np.asarray(mask), host_schemas)
    width, asked = table.label_width, 0
    for trial in range(4):
        schema = np.array([rng.choice(np.flatnonzero(row)) if row.any() else -1 for row in host_schemas], np.int32)
        if trial == 3:
            schema[::3] = -1
        prefix = np.full((len(states), width), -1, np.int32)
        for depth in range(width):
            selected = with_argument(table, schema, ids, depth)
            want = rl.applicable_objects(table, states, selected, prefix, depth, task_ids)
            for mask, status in (rj.applicable_objects(table, halves, selected, prefix, depth, jids),
                                 objects(halves, selected, prefix, jids, depth)):
                assert int(status) == 0
                np.testing.assert_array_equal(np.asarray(mask), want)
            asked += int(want.sum())
            prefix[:, depth] = [rng.choice(np.flatnonzero(row)) if row.any() else -1 for row in want]
        want = rl.is_applicable(table, states, schema, prefix, task_ids)
        for mask, status in (rj.is_applicable(table, halves, schema, prefix, jids),
                             check(halves, schema, prefix, jids)):
            assert int(status) == 0
            np.testing.assert_array_equal(np.asarray(mask), want)
    assert asked or not width
    # vmap over batches of rows
    stacked = halves.reshape((4, 4, -1))
    stacked_ids = None if jids is None else jids.reshape((4, 4))
    mapped, status = jax.vmap(lambda s, i: rj.applicable_schemas(table, s, i))(stacked, stacked_ids)
    assert not np.asarray(status).any()
    np.testing.assert_array_equal(np.asarray(mapped).reshape(host_schemas.shape), host_schemas)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_jax_mask_refusals(dev):
    """A depth past a schema's arity: the host's error on the CPU, bit 8 of the status on a device."""
    jax, rj = jax_of(dev)
    import jax.numpy as jnp

    task = text_task("gripper__prob05")
    env = rj.Env(task, device=dev, actions="label")
    state, _ = env.reset(0, 3)
    depth = max(rl.as_table(task).schema_arities) - 1
    short = int(np.argmin(rl.as_table(task).schema_arities))
    prefix = jnp.zeros((3, env.label_width), jnp.int32)
    if dev == "cpu":
        with pytest.raises(Exception, match="mymyr: depth must be below the schema arity"):
            jax.block_until_ready(rj.applicable_objects(env.table, state.states, short, prefix, depth))
    else:
        _, status = rj.applicable_objects(env.table, state.states, short, prefix, depth)
        assert int(status) & 8
    with pytest.raises(ValueError, match="^mymyr: parameter_masks: prefix needs at least depth columns"):
        rj.applicable_objects(env.table, state.states, 0, prefix[:, :0], 1)
    with pytest.raises(ValueError, match="^mymyr: parameter_masks: num_objects is below"):
        rj.applicable_objects(env.table, state.states, 0, None, 0, num_objects=1)
    with pytest.raises(ValueError, match="^mymyr: 'binding' must have shape \\[3, L\\]"):
        rj.is_applicable(env.table, state.states, 0, prefix[0])
    with pytest.raises(TypeError, match="^mymyr: 'schema' must hold integers"):
        rj.is_applicable(env.table, state.states, np.zeros(3, np.float32), prefix)
    empty, status = rj.is_applicable(env.table, state.states[:0], 0, prefix[:0])
    assert empty.shape == (0,) and int(status) == 0


@pytest.mark.parametrize("name", ["gripper__prob05", "suite", "levels", "gauges"])
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_jax_rollout_with_mask_policy_equals_the_pool(dev, name):
    jax, rj = jax_of(dev)
    table, ids = tables(name, 8)
    options = walk_options(True)
    env = rj.Env(table, device=dev, actions="label", **options)
    state, _ = env.reset(5, ids)
    policy = mask_policy(rj, env)
    collect = jax.jit(lambda key, state: env.rollout(key, state, 12, policy, final=True))
    collect(jax.random.key(1), state)
    with no_host_waits(dev == "cuda"):
        state, out = collect(jax.random.key(1), state)
    assert out.action is None and out.action_schema.shape == (12, 8)
    assert out.action_binding.shape == (12, 8, env.label_width)
    pool = Pool(table, ids, actions="label", **options)
    for k in range(12):
        got = pool.step((np.asarray(out.action_schema[k]), np.asarray(out.action_binding[k])), None)
        for field in STEP:
            have = normal(field, getattr(out, field)[k])
            assert got[field].tobytes() == have.tobytes(), (k, field)
        assert got["states"].tobytes() == normal("states", out.states[k]).tobytes()
        assert np.array_equal(got["count"], np.asarray(out.count[k]))
    # the masks' labels are applicable wherever an action exists
    before = np.concatenate((np.ones((1, 8), np.int32), np.asarray(out.count[:-1])))
    assert not (np.asarray(out.invalid) & (before > 0)).any()
    assert (np.asarray(out.schema) >= 0).any()
    if name == "gauges":
        assert np.asarray(out.goal).any() and np.asarray(out.truncated).any() and (np.asarray(out.count) == 0).any()
    env.check_errors()


# A scan of label steps whose labels the masks choose, traced into XLA's command buffers (argv[2] "on") or run without
CAPTURED = """
import sys
sys.path.insert(0, sys.argv[1])
import jax
import jax.numpy as jnp
import numeric_levels_task
from conftest import text_task
from mymyr import cuda
from mymyr.rl import jax as rj
from mymyr.rl.jax._masks import _masks_of

table = numeric_levels_task.table() if sys.argv[3] == "levels" else text_task("blocks__probBLOCKS-8-0")
env = rj.Env(table, device="cuda", actions="label", max_steps=4, costs=True)
task = table[0] if sys.argv[3] == "levels" else table
arity = jnp.asarray([schema.arity for schema in task.formalism.schemas])
state, _ = env.reset(0, 8)


def first(mask):
    return jnp.where(mask.any(axis=1), mask.argmax(axis=1), -1).astype(jnp.int32)


@jax.jit
def steps(key, state):
    def body(state, key):
        ids = state.task_ids
        schemas, _ = rj.applicable_schemas(env.table, state.states, ids)
        schema = first(schemas)
        binding = jnp.full((8, env.label_width), -1, jnp.int32)
        for depth in range(env.label_width):
            selected = jnp.where(arity[schema] > depth, schema, -1)
            objects, _ = rj.applicable_objects(env.table, state.states, selected, binding, depth, ids)
            binding = binding.at[:, depth].set(first(objects))
        applicable, status = rj.is_applicable(env.table, state.states, schema, binding, ids)
        state, _, _, _, _, info = env.step(key, state, (schema, binding))
        return state, (applicable, info["invalid"], status)
    return jax.lax.scan(body, state, jax.random.split(key, 6))


for turn in range(4):
    if turn == 3:
        with cuda.sync_debug_mode("error"):
            state, out = steps(jax.random.key(turn), state)
    else:
        state, out = steps(jax.random.key(turn), state)
    applicable, invalid, status = out
    assert applicable.all() and not invalid.any() and not status.any()
env.check_errors()
native = _masks_of(env.table).native
print("captured", native.captured_calls, "of", native.cuda_calls)
assert bool(native.captured_calls) == (sys.argv[2] == "on")
print("ok")
"""


@pytest.mark.parametrize("name", ["blocks", "levels"])
@pytest.mark.parametrize("mode", ["on", "off"])
def test_command_buffers_hold_masks_and_label_steps(mode, name):
    """The masks and the label step run in XLA's command buffers, and the replays wait for nothing."""
    jax_of("cuda")
    from python_children import run_code

    flags = ("--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL,WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1"
             if mode == "on" else "--xla_gpu_enable_command_buffer=")
    env = dict(os.environ, XLA_FLAGS=f"{os.environ.get('XLA_FLAGS', '')} {flags}".strip())
    run = run_code(CAPTURED, str(ROOT / "tests/python"), mode, name, env=env, timeout=None, capture_output=True,
                   check=False)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    assert run.stdout.strip().endswith("ok")


def same_arrays(a, b, where):
    if a is None or b is None:
        assert a is None and b is None, where
    elif hasattr(a, "_fields"):
        for name in a._fields:
            same_arrays(getattr(a, name), getattr(b, name), f"{where} {name}")
    else:
        np.testing.assert_array_equal(host(a), host(b), err_msg=where)


def recording_definition():
    """Action targets, the previous state and a ring of the executed transitions with their labels."""
    spec = encoding.EncodingSpec.preset(targets=("action",))
    previous = spec.input.state_words("previous")
    at = spec.state.facts("at", arity=1)
    moved = at - previous.facts("at", arity=1)
    spec.relation("arrived", each=moved, slots=moved.objects)
    trace = spec.input.rows("trace", keep_last=2)
    fields = {name: trace.field(name) for name in ("age", "stamp")}
    step = spec.entities("step", trace, fields=fields)
    pair = trace.pairs(0, 1)
    spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    spec.freeze()
    providers = {previous: rl.PreviousObservation(),
                 trace: rl.TransitionRecorder(3, fields={"age": "age", "stamp": "timestamp"}, action=True)}
    return spec, providers


@pytest.mark.parametrize("backend", ["torch-cpu", "torch-cuda", "jax-cpu", "jax-cuda"])
def test_observations_are_those_of_the_index_mode(backend, rollout_table):
    """Encoded observations with action rows and input providers (the recorded labels among them): label mode's are
    index mode's on the same walk, whatever the order options of the environments."""
    kind, device = backend.split("-")
    if kind == "torch":
        torch, rt = torch_of(device)
    else:
        jax, rj = jax_of(device)
    spec, providers = recording_definition()
    encoder = encoding.FlatRelationEncoder(rollout_table, spec=spec)
    ids = (np.arange(6) % len(rollout_table)).astype(np.int32)
    options = dict(observation=encoder, obs_actions=True, obs_inputs=providers, max_steps=5, sampler=None)
    if kind == "torch":
        envs = [rt.BatchedEnv(rollout_table, 6, device=device, seed=5, task_ids=torch.from_numpy(ids.copy()),
                              actions=mode, **options) for mode in ("index", "label")]

        def tensor(x, dtype=np.int32):
            return torch.from_numpy(np.ascontiguousarray(x, dtype)).to(envs[0].device)

        now = [env.observation() for env in envs]
    else:
        options["obs_capacities"] = dict(entities=1 << 10, args=1 << 12, targets=1 << 8, collections={"step": 24})
        envs = [rj.Env(rollout_table, device=device, actions=mode, witness_pruning=mode == "label", **options)
                for mode in ("index", "label")]
        states, now = zip(*(env.reset(5, ids) for env in envs))
        states = list(states)
    listed = 0
    for t in range(12):
        words = normal("states", now[0].states)
        labels, index = choose(rollout_table, words, host(now[0].task_ids), None, t)
        if kind == "torch":
            results = [envs[0].step(tensor(index, np.int64), final=True),
                       envs[1].step((tensor(labels[0]), tensor(labels[1])), final=True)]
            now = [envs[0].observation(), envs[1].observation()]
            inputs = [None, None]
        else:
            out = [env.step(5, state, action, final=True)
                   for env, state, action in zip(envs, states, (index.astype(np.int32), labels))]
            states, now = [o[0] for o in out], [o[1] for o in out]
            results = [o[5] for o in out]
        final = [r.final_obs if kind == "torch" else r["final_obs"] for r in results]
        assert_same(now[1].encoding, now[0].encoding)
        assert_same(final[1], final[0])
        same_arrays(now[1].actions, now[0].actions, f"step {t}")
        listed += int(host(now[0].actions.offsets)[-1])
    assert listed


@pytest.mark.parametrize("backend", BACKENDS)
def test_saved_states_continue_in_label_mode(backend):
    table, ids = tables("suite", 8)
    options = dict(walk_options(True), actions="label")
    env, reference = make(backend, table, ids, **options), Pool(table, ids, **options)
    states, task_ids = reference.state()["states"], ids

    def walk(envs, start, states, task_ids, steps):
        for t in range(start, start + steps):
            labels, _ = choose(table, states, task_ids, None, t)
            results = [e.step(labels, task_ids.astype(np.int32)) for e in envs]
            for got in results[1:]:
                for field in STEP + STATE:
                    assert got[field].tobytes() == results[0][field].tobytes(), (t, field)
            states, task_ids = results[0]["states"], results[0]["task_ids"]
        return states, task_ids

    states, task_ids = walk([reference, env], 0, states, task_ids, 4)
    kind = backend.partition("-")[0]
    other, third = (make(backend, table, ids, **options) for _ in range(2))
    index = make(backend, table, ids, **walk_options(True))
    if kind == "jax":
        saved, kept = env.env.state_dict(env.now), env.now
        other.now = other.env.load_state_dict(saved)
        with pytest.raises(ValueError, match="^mymyr: .*actions"):
            index.env.load_state_dict(saved)
    else:
        saved, kept = env.env.state_dict(), env.env.snapshot()
        other.env.load_state_dict(saved)
        with pytest.raises(ValueError, match="^mymyr: .*actions"):
            index.env.load_state_dict(saved)
    later, later_ids = walk([reference, env, other], 4, states, task_ids, 3)
    # back to the kept state: the same labels give the same states again
    if kind == "jax":
        env.now = env.env.restore(env.now, kept)
        third.now = third.env.load_state_dict(saved)
    else:
        env.env.restore(kept)
        third.env.load_state_dict(saved)
    again, again_ids = walk([env, third], 4, states, task_ids, 3)
    assert again.tobytes() == later.tobytes() and np.array_equal(again_ids, later_ids)


def paths(table, states, ids, T):
    """T labels per row, those of a walk from ``states`` (a label past a dead end names nothing)."""
    pool = Pool(table, ids, actions="index", sampler=None, autoreset=False, dead_end="none")
    now = pool.state()["states"]
    assert now.tobytes() == states.tobytes()
    n = len(ids)
    schema = np.full((n, T), -1, np.int32)
    binding = np.full((n, T, table.label_width), -1, np.int32)
    for t in range(T):
        labels, index = choose(table, now, ids, None, 3 * t)
        out = pool.step(index, ids)
        schema[:, t] = labels[0]
        binding[:, t] = labels[1][:, : table.label_width]
        now = out["states"]
    return schema, binding


@pytest.mark.parametrize("name", ["suite", "levels"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_step_paths_of_labels(backend, name):
    table, ids = tables(name, 8)
    options = dict(walk_options(True), actions="label")
    env, single = make(backend, table, ids, **options), Pool(table, ids, **options)
    T = 9
    schema, binding = paths(table, single.state()["states"], ids, T)
    schema[1, 2] = -1  # an inapplicable label ends row 1's path
    length = np.array([T, T, 0, 3, T, 1, -2, T + 5], np.int32)
    kwargs = dict(gamma=0.5, final=True)
    if backend == "pool":
        path = env.env.step_path(schema, binding, None, length, next_task_ids=ids, **kwargs)
        states = host(env.env.step_path(schema, binding, None, 0 * length, **kwargs).final_states)
    elif backend.startswith("torch"):
        tensor = env.tensor
        path = env.env.step_path(tensor(schema), tensor(binding), None, tensor(length), next_task_ids=tensor(ids),
                                 **kwargs)
        states = host(env.env.states)
    else:
        now, path = env.env.step_path(env.now, schema, binding, None, length, next_task_ids=ids, **kwargs)
        states = host(now.states)
    want = dict(reward=np.zeros(8, np.float32), steps=np.zeros(8, np.int32), over=np.zeros(8, bool))
    reached = normal("states", single.state()["states"]).copy()
    for k in range(T):
        moving = ~want["over"] & (length > k)
        if not moving.any():
            break
        for i in np.flatnonzero(moving):
            got = single.env.step(env_ids=np.array([i], np.int32), actions=(schema[i:i + 1, k], binding[i:i + 1, k]),
                                  next_task_ids=ids[i:i + 1])
            want["reward"][i] += np.float32(got.reward[0]) * np.float32(0.5**k)
            want["steps"][i] += 1
            want["over"][i] = got.terminated[0] or got.truncated[0] or got.invalid[0]
            row = normal("states", got.states)[0]  # as wide as the instance's rows
            reached[i] = 0
            reached[i, : len(row)] = row
    np.testing.assert_array_equal(host(path.reward), want["reward"])
    np.testing.assert_array_equal(host(path.steps), want["steps"])
    assert normal("states", states).tobytes() == reached.tobytes()
    assert host(path.invalid)[1] and host(path.steps)[1] == 3
