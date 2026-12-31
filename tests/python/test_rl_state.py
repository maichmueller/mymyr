"""Saving, restoring and branching the environments: a run that goes back to a snapshot or continues from a state dict
repeats bit for bit, in every environment and on every device path; rows continue from any row of a snapshot.

The CUDA cases run only when a GPU is made visible explicitly (conftest.py hides GPUs by default)."""

import contextlib
import copy
import functools
import pathlib
import pickle
import warnings

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from mymyr.rl._inputs import attach
from conftest import cuda_graph, no_host_waits
import numeric_levels_task
from python_children import run_code
from test_rl_costs import lakes, suite
from test_rl_episodes import walks
from test_rl_inputs import definition

pytestmark = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the loki front end")

DATA = pathlib.Path(__file__).resolve().parents[1] / "data/pddl"
BACKENDS = ["pool-1", "pool-3", "torch-cpu", "torch-cuda-auto", "torch-cuda-general", "label-cpu", "label-cuda",
            "jax-cpu", "jax-cuda-auto", "jax-cuda-general"]
TORCH = [b for b in BACKENDS if b.startswith(("torch", "label"))]
JAX = [b for b in BACKENDS if b.startswith("jax")]
KEPT = ("env_ids", "sampling_seeds")  # columns of a JAX state that a restore leaves as they are
DEVICES = ["cpu", "cuda"]
RESULTS = ("reward", "terminated", "truncated", "goal", "invalid", "schema", "binding", "final_states", "outcome",
           "final_task_ids", "final_steps", "final_return", "cost", "final_cost", "count", "states", "task_ids",
           "at_goal", "revisited")
N = 12


# ------------------------------------------------------------------------------------------------ the environments


@functools.cache
def linking():
    """Three instances with axioms."""
    d = DATA / "linking"
    return rl.TaskTable([mymyr.Task.from_pddl(d / "domain.pddl", p, atoms="dense") for p in sorted(d.glob("p*.pddl"))])


@functools.cache
def moves():
    """The instances of the input providers' tests."""
    d = DATA / "rollout"
    return rl.TaskTable.from_pddl(str(d / "domain.pddl"), [str(d / f"p0{k}.pddl") for k in (1, 2, 3)])


CASES = {
    "walks": (walks, dict(max_steps=9)),
    "one instance": (lambda: walks().tasks[0], dict(max_steps=9)),
    "manual": (walks, dict(max_steps=4, autoreset=False)),
    "everything": (walks, dict(max_steps=[9, 4, 7], goals=True, track_visited=64, costs=True,
                               sampler=rl.InstanceSampler(3, [1, 3, 2]), step_reward=-0.1)),
    "axioms": (linking, dict(max_steps=7, track_visited=True)),
    "suite": (suite, dict(max_steps=8, costs=True, goals=True)),
    "numeric": (lambda: lakes("metric"), dict(max_steps=8, costs=True, track_visited=16)),
    "gauges": (numeric_levels_task.gauges, dict(max_steps=4, costs=True, track_visited=16, step_reward=-0.1,
                                                dead_end_reward=-0.5)),
    "history": (moves, dict(max_steps=6)),
    "previous": (linking, dict(max_steps=6)),
}


def observed(case, table):
    """The options of torch's and JAX's environments for the arrays of a case that its observations read: the providers
    of a definition's inputs, or an encoder that compares the goals with the previous states."""
    if case == "history":
        return dict(obs_inputs=definition()[1])
    if case == "previous":
        return dict(observation=comparing(table), obs_capacities={"entities": 1024, "args": 4096})
    return {}


@functools.cache
def comparing(table):
    return encoding.FlatRelationEncoder(table, goal_derivations=("added_satisfied", "kept_unsatisfied"),
                                        include_actions=False)


def host(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.array(x)


def equal(got, want, where=""):
    """The arrays of ``got`` have the bytes of those of ``want``, under the same names."""
    assert got.keys() == want.keys(), where
    different = [name for name in want if got[name].shape != want[name].shape or got[name].dtype != want[name].dtype
                 or np.ascontiguousarray(got[name]).tobytes() != np.ascontiguousarray(want[name]).tobytes()]
    assert different == [], where


def actions(t, n):
    """The actions of step t: the random policy's, and in every third step indices of which some are invalid."""
    return None if t % 3 else (np.arange(n) * 5 + t) % 6 - 1


class Pool:
    """A CpuEnvPool with the providers of its observations."""

    def __init__(self, case, n, *, threads, **more):
        table, options = CASES[case]
        self.n, self.table = n, table()
        self.env = rl.CpuEnvPool(self.table, n, threads=threads, **{"seed": 5, **options, **more})
        self.inputs = None
        if case in ("history", "previous"):
            given = attach(definition()[1], None) if case == "history" else attach(None, [comparing(self.table)])
            self.inputs = rl.HostInputs(given, num_envs=n, words=self.table.words, label_width=self.env.label_width,
                                        autoreset=self.env.autoreset)
            self.inputs.reset(self.env.reset())

    def step(self, t):
        batch = self.env.step(actions=actions(t, self.n))
        out = {name: host(getattr(batch, name)) for name in RESULTS if getattr(batch, name) is not None}
        if self.inputs is not None:
            self.inputs.step(batch)
        order = np.argsort(np.asarray(batch.env_ids))
        return {name: x[order] for name, x in out.items()}

    def snapshot(self):
        return self.env.snapshot(), None if self.inputs is None else self.inputs.snapshot()

    def restore(self, saved, index=None, mask=None, rng=True):
        envs = None
        if mask is not None:
            envs = np.flatnonzero(mask)
            index = envs if index is None else np.asarray(index)[envs]
        batch = self.env.restore(saved[0], envs, index=index, rng=rng)
        assert not batch.stepped and np.asarray(batch.count).min(initial=0) >= 0
        if self.inputs is not None:
            self.inputs.restore(saved[1], envs, index=index)

    def columns(self, order=True):
        saved, inputs = self.snapshot()
        return dict(saved.arrays) | ({} if inputs is None else dict(inputs.arrays))

    def state_dict(self):
        return self.env.state_dict()

    def load_state_dict(self, state):
        self.env.load_state_dict(state)
        assert self.env.seed == 5


class Torch:
    def __init__(self, case, n, *, device, path="auto", actions="index", **more):
        torch = pytest.importorskip("torch")
        rt = pytest.importorskip("mymyr.rl.torch")
        table, options = CASES[case]
        self.n, self.table = n, table()
        if device == "cuda" and actions == "label" and (why := rt.fast_unsupported(self.table, actions="label")):
            pytest.skip(why)
        inputs = observed(case, self.table)
        self.torch, self.env = torch, rt.BatchedEnv(
            self.table, n, device=device, path=path, actions=actions, **{"seed": 5, **options, **inputs, **more})

    def _action(self, t):
        if self.env.actions == "index":
            return None if (a := actions(t, self.n)) is None else self.torch.as_tensor(a)
        exp = rl.expand(self.table, self.env.states.cpu(), self.env.task_ids.cpu())
        first, last = exp.offsets[:-1].long(), exp.offsets[1:].long()
        row = first + (self.torch.arange(self.n) + t) % (last - first).clamp(min=1)
        row = row.clamp(max=max(0, exp.schema.shape[0] - 1))
        bad = (last == first) | (row % 7 == 3)  # labels that are not applicable
        schema = self.torch.where(bad, 0, exp.schema[row])
        binding = self.torch.where(bad[:, None], 0, exp.binding[row])
        return schema.to(self.env.device), binding.to(self.env.device)

    def step(self, t):
        action = self._action(t)
        if action is not None and not isinstance(action, tuple):
            action = action.to(self.env.device)
        result = self.env.step(action)
        return {name: host(getattr(result, name)) for name in RESULTS if getattr(result, name) is not None}

    def snapshot(self):
        return self.env.snapshot()

    def restore(self, saved, index=None, mask=None, rng=True):
        index, mask = (None if x is None else self.torch.as_tensor(x, device=self.env.device) for x in (index, mask))
        self.env.restore(saved, index=index, mask=mask, rng=rng)

    def columns(self, order=True):
        """The state by name; ``order=False`` without the launch order in the device's cache, and with 0 for the words
        of its views that the rows' instances do not have (nothing writes or reads them)."""
        saved = self.env.snapshot()
        out = {name: host(t) for name, t in saved.tensors.items()}
        if not order and self.env.multi and self.env.core.fast and self.env.actions == "index":
            out["counts"] = out["counts"][:, :-2]
            written = []
            for word in (0, -1):
                self.env.views.fill_(word)
                self.env.refresh()
                written.append(host(self.env.views).copy())
            out["views"] = np.where(written[0] == written[1], out["views"], 0)
            self.env.restore(saved)
        return out

    def refresh(self):
        self.env.refresh()

    def state_dict(self):
        return self.env.state_dict()

    def load_state_dict(self, state):
        self.env.load_state_dict(state)
        assert self.env.core.seed == 5


class Jax:
    def __init__(self, case, n, *, device, path="auto", seed=5, **more):
        jax = pytest.importorskip("jax")
        from mymyr._core import _rl_jax

        if not _rl_jax.has_ffi():
            pytest.skip("mymyr was built without XLA FFI headers")
        import mymyr.rl.jax as rj

        table, options = CASES[case]
        self.n, self.table = n, table()
        inputs = observed(case, self.table)
        self.env = rj.Env(self.table, device=device, path=path, **{**options, **inputs, **more})
        self.multi = self.env.num_instances > 1
        self.key, (self.state, _) = 5, self.env.reset(seed, n if self.multi else np.zeros(n, np.int32))
        self._step = jax.jit(functools.partial(self.env.step, final=True))

    def step(self, t):
        action = actions(t, self.n)
        self.state, obs, reward, terminated, truncated, info = self._step(
            self.key, self.state, None if action is None else action.astype(np.int32))
        out = info | dict(reward=reward, terminated=terminated, truncated=truncated, count=obs.count, states=obs.states,
                          task_ids=obs.task_ids, at_goal=obs.at_goal)
        return {name: host(out[name]) for name in RESULTS if name in out}

    def snapshot(self):
        return self.state

    def restore(self, saved, index=None, mask=None, rng=True):
        import jax

        self.state = jax.block_until_ready(self.env.restore(self.state, saved, index=index, mask=mask, rng=rng))

    def columns(self, order=True):
        out = {name: host(x) for name, x in self.env.state_dict(self.state).items() if name != "layout"}
        out |= {name: host(getattr(self.state, name)) for name in ("count", "at_goal", "counts", "views")}
        if not order and self.multi and out["counts"].size:
            import jax.numpy as jnp

            out["counts"] = out["counts"][:, :-2]
            written = [host(self.env.refresh(self.state._replace(views=jnp.full_like(self.state.views, word))).views)
                       for word in (0, 1)]
            out["views"] = np.where(written[0] == written[1], out["views"], 0)
        return out

    def refresh(self):
        self.state = self.env.refresh(self.state)

    def state_dict(self):
        return self.env.state_dict(self.state)

    def load_state_dict(self, state):
        self.state = self.env.load_state_dict(state)


def visible(device):
    if device == "cuda":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available() or not pytest.importorskip("mymyr.cuda", exc_type=ImportError).available():
            pytest.skip("no visible CUDA device")
    return device


def open_env(backend, case, n=N, **more):
    kind, *rest = backend.split("-")
    if kind == "pool":
        return Pool(case, n, threads=int(rest[0]), **more)
    path = dict(path=rest[1]) if len(rest) > 1 else {}
    if kind == "jax":
        if visible(rest[0]) == "cuda" and pytest.importorskip("jax").default_backend() == "cpu":
            pytest.skip("no visible CUDA device for JAX (set JAX_PLATFORMS)")
        return Jax(case, n, device=rest[0], **path, **more)
    return Torch(case, n, device=visible(rest[0]), actions="label" if kind == "label" else "index", **path, **more)


def run(env, first, last):
    """The results of the steps ``first`` to ``last``, one dict of arrays."""
    return {f"{t} {name}": x for t in range(first, last) for name, x in env.step(t).items()}


# ------------------------------------------------------------------------------------------------ one run, twice


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", CASES)
def test_a_run_goes_back_to_its_snapshot(case, backend):
    """The steps after a restore are those after the snapshot, and so is every byte of the state, whatever happened
    in between."""
    env = open_env(backend, case)
    run(env, 0, 40)
    saved, before = env.snapshot(), env.columns()
    want, after = run(env, 40, 70), env.columns()
    assert np.ascontiguousarray(after["states"]).tobytes() != before["states"].tobytes()
    for _ in range(2):
        env.restore(saved)
        equal(env.columns(), before)
        equal(run(env, 40, 70), want)
        equal(env.columns(), after)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", CASES)
def test_other_environments_continue_from_a_state_dict(case, backend):
    """Environments with another seed, in other states, continue a run; the cache they compute is the run's."""
    env = open_env(backend, case)
    run(env, 0, 40)
    state = env.state_dict()
    if case in ("history", "previous") and backend.startswith("pool"):
        pytest.skip("the providers of a pool have no state dict of their own")
    assert not {"count", "at_goal", "counts", "views"} & state.keys()
    want, after = run(env, 40, 70), env.columns(order=False)
    # (a JAX state has no distribution of the instances: it is an argument of the calls)
    weights = ({} if CASES[case][1].get("sampler") is None or backend in JAX
               else dict(sampler=rl.InstanceSampler(3)))
    other = open_env(backend, case, seed=99, **weights)
    run(other, 0, 7)
    other.load_state_dict(state)
    equal(run(other, 40, 70), want)
    equal(other.columns(order=False), after)


@pytest.mark.parametrize("backend", [b for b in TORCH if not b.startswith("label")])
@pytest.mark.parametrize("case", ["everything", "history", "previous", "manual"])
def test_a_snapshot_holds_every_tensor_of_the_environments(case, backend):
    """A tensor that an environment gets is a column of its snapshots or one of these."""
    env = open_env(backend, case).env
    torch = pytest.importorskip("torch")
    kept = {id(t) for t in (env.seed, env.env_ids, env._thresholds, env._no_goals)}  # what no step changes
    columns = env.snapshot().tensors
    owned = {name: t for name, t in vars(env).items() if isinstance(t, torch.Tensor)}
    if env._inputs is not None:
        owned.update({f"inputs.{name}": t for name, t in vars(env._inputs).items() if isinstance(t, torch.Tensor)})
        for name, ring in env._inputs.rings.items():
            owned.update({f"inputs.{name}.{k}": t for k, t in vars(ring).items() if isinstance(t, torch.Tensor)})
    assert {name for name, t in owned.items() if id(t) not in kept} == columns.keys()


# ------------------------------------------------------------------------------------------------ rows


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", CASES)
def test_rows_continue_from_the_rows_of_an_index(case, backend):
    """The selected rows take the columns of their source rows, the others keep theirs, and the steps that follow are
    those of environments that loaded these columns."""
    env, rng = open_env(backend, case), np.random.default_rng(3)
    run(env, 0, 25)
    saved, source = env.snapshot(), env.columns(order=False)
    run(env, 25, 40)
    for index, mask in ((rng.integers(0, N, N), None), (None, rng.random(N) < 0.5), (rng.integers(0, N, N),
                                                                                     rng.random(N) < 0.5)):
        own = env.columns(order=False)
        env.restore(saved, index=index, mask=mask)
        rows = np.arange(N) if index is None else index
        where = np.ones(N, np.bool_) if mask is None else mask
        want = {name: x if name in KEPT else np.where(where.reshape(-1, *[1] * (x.ndim - 1)), source[name][rows], x)
                for name, x in own.items()}
        equal(env.columns(order=False), want)
        if case in ("history", "previous") and backend.startswith("pool"):
            run(env, 40, 45)
            continue
        other = open_env(backend, case)
        other.load_state_dict({**env.state_dict(), **{k: v for k, v in want.items() if k in other.state_dict()}}
                              if backend.startswith("pool") else env.state_dict())
        equal(run(env, 40, 60), run(other, 40, 60), (index, mask))
        equal(env.columns(order=False), other.columns(order=False))


@pytest.mark.parametrize("backend", BACKENDS)
def test_branches_of_an_environment(backend):
    """K continuations of each of N environments in N * K others: they take their rows and draw their own random
    actions; without the counters each rollout from one snapshot is another one."""
    if backend.startswith("label"):
        pytest.skip("label mode has no random policy")
    n, k = 3, 4
    env, wide = open_env(backend, "everything", n), open_env(backend, "everything", n * k)
    run(env, 0, 10)
    saved = env.snapshot()
    source, index = env.columns(order=False), np.arange(n).repeat(k)

    def branches(**options):
        wide.restore(saved, index=index, **options)
        for name, x in wide.columns(order=False).items():
            if name not in KEPT and (options.get("rng", True) or name not in ("draws", "reset_counts")):
                np.testing.assert_array_equal(x, source[name][index], err_msg=name)
        return {f"{t} {name}": x for t in range(20) for name, x in wide.step(3 * t + 1).items()}

    first = branches()
    trajectory = np.stack([first[f"{t} schema"] for t in range(20)] + [first[f"{t} binding"].sum(1) for t in range(20)])
    for i in range(n):
        own = trajectory[:, i * k:(i + 1) * k]
        assert len({own[:, j].tobytes() for j in range(k)}) > 1  # by their env ids
    equal(branches(), first)
    kept = branches(rng=False)
    assert any(kept[name].tobytes() != x.tobytes() for name, x in first.items())
    assert any(branches(rng=False)[name].tobytes() != x.tobytes() for name, x in kept.items())
    assert np.array_equal(kept["0 task_ids"].shape, (n * k,))


@pytest.mark.parametrize("backend", ["torch-cuda-auto", "jax-cuda-auto"])
@pytest.mark.parametrize("case", ["walks", "everything", "suite", "axioms"])
def test_the_launch_order_is_made_anew(case, backend):
    """After rows of one source the device's order of the rows is one of this batch: a permutation sorted by the
    instances, as a refresh makes it."""
    env = open_env(backend, case)
    run(env, 0, 10)
    env.restore(env.snapshot(), index=np.array([3] * 5 + [1] * 5 + [2, 0]))
    order = env.columns()["counts"][:, -2:]
    assert any(np.array_equal(np.sort(order[:, k]), np.arange(N)) for k in range(2))
    env.refresh()
    np.testing.assert_array_equal(order, env.columns()["counts"][:, -2:])


@pytest.mark.parametrize("backend", TORCH + JAX)
def test_snapshots_of_other_sizes(backend):
    env, small, none = (open_env(backend, "everything", n) for n in (N, 5, 0))
    saved = small.snapshot()
    with pytest.raises(ValueError, match="5 rows needs an index"):
        env.restore(saved)
    with pytest.raises(ValueError, match="5 rows needs an index"):
        env.restore(saved, mask=np.zeros(N, np.bool_))
    env.restore(saved, index=np.arange(N) % 5)
    with pytest.raises(ValueError, match="no rows"):
        env.restore(none.snapshot(), index=np.zeros(N, np.int64))
    none.restore(none.snapshot())
    none.restore(none.snapshot(), index=np.zeros(0, np.int64), mask=np.zeros(0, np.bool_))
    none.restore(saved, index=np.zeros(0, np.int64))
    none.load_state_dict(none.state_dict())
    none.env.check_errors()


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.uint8, np.int64])
@pytest.mark.parametrize("backend", ["pool-1", "torch-cpu", "torch-cuda-auto", "jax-cpu", "jax-cuda-auto"])
def test_an_index_of_any_integer_type(backend, dtype):
    env, twin = (open_env(backend, "walks") for _ in range(2))
    saved = env.snapshot()
    run(env, 0, 5)
    index = np.arange(N)[::-1].copy()
    env.restore(saved, index=index.astype(dtype))
    twin.restore(saved, index=index)
    equal(env.columns(), twin.columns())
    for bad in (index.astype(np.float32), index > 3):
        with pytest.raises(TypeError, match="index must have integers"):
            env.restore(saved, index=bad)


@pytest.mark.parametrize("bad", [N, -1, 2**40])
@pytest.mark.parametrize("backend", BACKENDS)
def test_an_index_outside_the_snapshot(backend, bad):
    """ValueError on the host, where nothing changes; on a device the row stays as it is and check_errors reports it."""
    env = open_env(backend, "everything")
    saved = env.snapshot()
    run(env, 0, 6)
    before, index = env.columns(), np.arange(N)
    index[4] = bad
    if "cuda" not in backend:
        with pytest.raises((ValueError, RuntimeError), match="outside the 12 rows"):  # JAX's error is a RuntimeError
            env.restore(saved, index=index)
        equal(env.columns(), before)
    else:
        env.restore(saved, index=index)
        with pytest.raises(ValueError, match="restore index outside"):
            env.env.check_errors()
        env.env.check_errors()  # reported once
        now = env.columns(order=False)
        twin = open_env(backend, "everything")
        twin.restore(saved)
        source = twin.columns()
        for name, x in now.items():
            width = slice(None) if x.ndim == 1 else (slice(None), slice(0, x.shape[1]))
            np.testing.assert_array_equal(x[4], before[name][width][4], err_msg=name)
            np.testing.assert_array_equal(np.delete(x, 4, 0), np.delete(source[name][width], 4, 0), err_msg=name)
    env.restore(saved, index=index, mask=index == np.arange(N))  # rows that are not selected may have any index
    if hasattr(env.env, "check_errors"):
        env.env.check_errors()
    run(env, 0, 3)


# ------------------------------------------------------------------------------------------------ what a state fits


@pytest.mark.parametrize("backend", ["pool-1", "torch-cpu", "torch-cuda-auto"])
def test_states_of_other_environments_are_refused(backend):
    """The error names what differs, and the environments stay as they were."""
    env = open_env(backend, "walks")
    run(env, 0, 5)
    before = env.columns()
    others = {"table": ("one instance", {}), "goals": ("walks", dict(goals=True)),
              "track_visited": ("walks", dict(track_visited=32)), "autoreset": ("walks", dict(autoreset=False)),
              "costs": ("walks", dict(costs=True))}
    if backend != "pool-1":
        others["actions"] = ("walks", dict(actions="label"))
    for name, (case, options) in others.items():
        options = dict(options)
        label = options.pop("actions", None)
        other = open_env(backend if label is None else f"label-{backend.split('-')[1]}", case, **options)
        with pytest.raises(ValueError, match=f"other environments: '{name}'"):
            env.restore(other.snapshot())
        with pytest.raises(ValueError, match=f"other environments: '{name}'"):
            env.load_state_dict(other.state_dict())
        equal(env.columns(), before)
    few = open_env(backend, "walks", N - 1)
    with pytest.raises(ValueError, match="'num_envs' is 11 there and 12 here"):
        env.load_state_dict(few.state_dict())
    pruned = open_env(backend, "walks", witness_pruning=True)
    with pytest.raises(ValueError, match="'witness_pruning' is True there and False here; state_dict"):
        env.restore(pruned.snapshot())
    state = env.state_dict()
    for name in ("states", "layout", "seed", "instance_thresholds"):
        with pytest.raises(ValueError, match=f"'{name}'"):
            env.load_state_dict({k: v for k, v in state.items() if k != name})
    with pytest.raises(ValueError, match="'steps'"):
        env.load_state_dict({**state, "steps": state["steps"][:-1]})
    with pytest.raises(ValueError, match="layout"):
        env.load_state_dict({**state, "layout": None})
    for call, bad in ((env.env.load_state_dict, [1]), (env.env.restore, state)):
        with pytest.raises(TypeError, match="takes"):
            call(bad)
    equal(env.columns(), before)
    env.load_state_dict(pruned.state_dict())  # the counts are computed anew


@pytest.mark.parametrize("device", DEVICES)
def test_states_of_other_input_providers_are_refused(device):
    torch, rt = pytest.importorskip("torch"), pytest.importorskip("mymyr.rl.torch")
    visible(device)
    env = rt.BatchedEnv(moves(), 4, device=device, obs_inputs=definition()[1])
    for more, name in ((definition(capacity=4), "trace.capacity"), (definition(words=False), "trace.columns"),
                       (None, "trace")):
        other = rt.BatchedEnv(moves(), 4, device=device, obs_inputs=None if more is None else more[1])
        with pytest.raises(ValueError, match=rf"'obs_inputs\.({name}|previous)'"):
            env.restore(other.snapshot())
    assert torch.equal(env.snapshot().tensors["inputs.trace.count"], torch.zeros(4, dtype=torch.int32, device=device))
    inputs = rl.HostInputs(attach(definition()[1], None), num_envs=4, words=2, label_width=2, autoreset=True)
    other = rl.HostInputs(attach(definition(capacity=5)[1], None), num_envs=4, words=2, label_width=2, autoreset=True)
    with pytest.raises(ValueError, match=r"'obs_inputs.trace.capacity' is 5 there and 3 here"):
        inputs.restore(other.snapshot())
    for kwargs in (dict(index=[0, 1, 2, 4]), dict(env_ids=[4], index=[0]), dict(env_ids=[0, 1], index=[0])):
        with pytest.raises(ValueError, match="HostInputs.restore"):
            inputs.restore(inputs.snapshot(), **kwargs)


# ------------------------------------------------------------------------------------------------ the pool


@pytest.mark.parametrize("threads", [1, 3])
def test_a_pool_restores_idle_environments_only(threads):
    env = rl.CpuEnvPool(walks(), 6, threads=threads, seed=2, max_steps=9)
    env.step()
    saved, state = env.snapshot(), env.state_dict()
    env.send(env_ids=[1, 4])
    for call in (env.snapshot, env.state_dict, lambda: env.restore(saved), lambda: env.restore(saved, [4]),
                 lambda: env.load_state_dict(state)):
        with pytest.raises(ValueError, match="in flight"):
            call()
    batch = env.restore(saved, [5, 0], index=[1, 1])
    assert np.asarray(batch.env_ids).tolist() == [5, 0]
    np.testing.assert_array_equal(np.asarray(batch.task_ids), saved.arrays["task_ids"][[1, 1]])
    np.testing.assert_array_equal(np.asarray(batch.steps), saved.arrays["steps"][[1, 1]])
    env.recv(2)
    with pytest.raises(ValueError):
        env.restore(saved, [0, 0], index=[1, 2])
    with pytest.raises(ValueError, match="needs an index"):
        rl.CpuEnvPool(walks(), 4).restore(saved)
    equal(dict(env.restore(saved) and env.snapshot().arrays), saved.arrays)


def test_a_pool_checks_the_arrays_of_a_state():
    """A state of a file may hold anything: what is outside the instances raises before a row changes."""
    env = rl.CpuEnvPool(walks(), 4, seed=2, goals=True)
    env.step()
    state, before = env.state_dict(), env.snapshot().arrays
    high = np.uint64(1) << np.uint64(63)
    for name, value, message in (("task_ids", 3, "task id 3"), ("task_ids", -1, "task id -1"),
                                 ("states", high, "atom slots"), ("goal_neg", high, "fluent slots")):
        bad = state[name].copy()
        bad[(2,) + (0,) * (bad.ndim - 1)] = value
        with pytest.raises(ValueError, match=f"env 2: .*{message}"):
            env.load_state_dict({**state, name: bad})
        equal(env.snapshot().arrays, before)
    assert env.seed == 2


def test_a_pool_and_a_batched_environment_continue_each_others_states():
    torch, rt = pytest.importorskip("torch"), pytest.importorskip("mymyr.rl.torch")
    options = CASES["everything"][1]
    pool = rl.CpuEnvPool(walks(), N, seed=5, **options)
    batched = rt.BatchedEnv(walks(), N, seed=8, **options)
    for _ in range(12):
        pool.step()
    batched.load_state_dict(pool.state_dict())
    state = batched.state_dict()
    for _ in range(9):
        batch, result = pool.step(), batched.step()
        for name in ("reward", "final_task_ids", "final_return", "cost", "count"):
            np.testing.assert_array_equal(np.asarray(getattr(batch, name)), getattr(result, name).numpy())
    pool.load_state_dict({k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in state.items()})
    batched.load_state_dict(state)
    np.testing.assert_array_equal(np.asarray(pool.step().reward), batched.step().reward.numpy())


# ------------------------------------------------------------------------------------------------ torch


@pytest.mark.parametrize("backend", ["torch-cpu", "torch-cuda-auto", "torch-cuda-general"])
def test_a_snapshot_is_overwritten_in_place(backend):
    env = open_env(backend, "everything")
    out = env.env.snapshot()
    addresses = {name: t.data_ptr() for name, t in out.tensors.items()}
    run(env, 0, 5)
    assert env.env.snapshot(out) is out
    assert {name: t.data_ptr() for name, t in out.tensors.items()} == addresses
    equal({k: host(t) for k, t in out.tensors.items()}, env.columns())
    with pytest.raises(ValueError, match="out has 3 rows"):
        env.env.snapshot(open_env(backend, "everything", 3).env.snapshot())
    with pytest.raises(ValueError, match="own arrays"):
        env.env.restore(copy_of(out, env.env))


def copy_of(snapshot, env):
    """``snapshot`` with the environment's own states in place of its copy."""
    return type(snapshot)(snapshot.rows, {**snapshot.tensors, "states": env.states}, snapshot.layout)


@pytest.mark.parametrize("backend", ["torch-cpu", "torch-cuda-auto"])
def test_a_restore_is_a_write_for_autograd(backend):
    """The tensors that a restore writes in place count a version, so that a backward pass over them raises."""
    env = open_env(backend, "everything").env
    saved = env.snapshot()
    versions = {name: t._version for name, t in saved.tensors.items()}
    own = {name: getattr(env, name) for name in ("states", "episode_return", "visited")}
    before = {name: t._version for name, t in own.items()}
    env.restore(saved)
    assert all(t._version > before[name] for name, t in own.items())
    assert {name: t._version for name, t in saved.tensors.items()} == versions


def _branching(env):
    """A function of tensors that takes a snapshot, steps, goes back with an index and a mask, and steps again."""

    def body(index, mask):
        out = []
        saved = env.snapshot()
        for _ in range(2):
            out.append(env.step(copy=True).reward)
        env.restore(saved, index=index, mask=mask)
        out += [env.observation().states, env.step().states]
        env.restore(saved)
        out += [env.draws.clone() + index, env.step().states]
        return out

    return body


def _owned(env):
    """A function that returns what its steps own, of every step, and nothing that is computed from it."""

    def tensors(x):
        if hasattr(x, "detach"):
            return [x]
        items = x.values() if isinstance(x, dict) else x if isinstance(x, (tuple, list)) else ()
        return [t for item in items for t in tensors(item)]

    def body():
        out = tensors(env.observation())
        for _ in range(3):
            out += tensors(tuple(env.step()))
        return out + tensors(env.observation())

    return body


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("mode", ["aot_eager", "inductor"])
@pytest.mark.parametrize("case", ["walks", "one instance", "everything", "history"])
@pytest.mark.parametrize("device", DEVICES)
def test_compiled_steps_own_what_they_return(device, case, mode):
    """The states, counts, goals and inputs of each step of a compiled function are those of that step."""
    from test_rl_inputs_compiled import inductor_or_skip

    torch, rt = pytest.importorskip("torch"), pytest.importorskip("mymyr.rl.torch")
    visible(device)
    if mode == "inductor":
        inductor_or_skip(torch, device)
    table, options = CASES[case]
    inputs = dict(obs_inputs=definition()[1]) if case == "history" else {}
    envs = [rt.BatchedEnv(table(), N, device=device, seed=5, **options, **inputs) for _ in range(2)]
    torch._dynamo.reset()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the compiler's own
            compiled = torch.compile(_owned(envs[1]), backend=mode, fullgraph=True)
            for _ in range(3):
                want, got = _owned(envs[0])(), compiled()
                assert len(got) == len(want)
                assert [i for i, (a, b) in enumerate(zip(got, want)) if not torch.equal(a, b)] == []
    finally:
        torch._dynamo.reset()


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("mode", ["aot_eager", "inductor"])
@pytest.mark.parametrize("case", ["everything", "history"])
@pytest.mark.parametrize("device", DEVICES)
def test_snapshot_and_restore_compile(device, case, mode):
    """Between steps of a compiled function they read and write in their place."""
    from test_rl_inputs_compiled import inductor_or_skip

    torch, rt = pytest.importorskip("torch"), pytest.importorskip("mymyr.rl.torch")
    visible(device)
    if mode == "inductor":
        inductor_or_skip(torch, device)
    table, options = CASES[case]
    inputs = dict(obs_inputs=definition()[1]) if case == "history" else {}
    envs = [rt.BatchedEnv(table(), N, device=device, seed=5, **options, **inputs) for _ in range(2)]
    index = torch.as_tensor(np.random.default_rng(1).integers(0, N, N), device=device)
    mask = torch.arange(N, device=device) % 3 != 0
    torch._dynamo.reset()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the compiler's own
            compiled = torch.compile(_branching(envs[1]), backend=mode, fullgraph=True)
            for _ in range(3):
                want, got = _branching(envs[0])(index, mask), compiled(index, mask)
                assert [torch.equal(a, b) for a, b in zip(got, want, strict=True)] == [True] * len(want)
                equal(*({k: host(t) for k, t in env.snapshot().tensors.items()} for env in envs))
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("case", ["walks", "everything", "suite", "axioms", "history"])
def test_a_captured_graph_goes_back_and_branches(case):
    """A snapshot into fixed tensors, a rollout and restores in one CUDA graph, replayed."""
    visible("cuda")
    torch = pytest.importorskip("torch")
    env, twin = (open_env("torch-cuda-auto", case).env for _ in range(2))
    index = torch.as_tensor(np.random.default_rng(2).integers(0, N, N), device=env.device)
    mask = torch.arange(N, device=env.device) % 4 != 1

    def search(env, saved):
        env.snapshot(saved)
        first = env.rollout(3)
        env.restore(saved, index=index)
        second = env.rollout(2)
        env.restore(saved, mask=mask)
        third = env.step()
        return [first.reward, first.states, second.final_return, second.states, third.states, third.count]

    saved, others = env.snapshot(), twin.snapshot()
    graph = torch.cuda.CUDAGraph()
    with cuda_graph(graph):
        out = search(env, saved)
    for _ in range(3):
        graph.replay()
        want = search(twin, others)
        assert [torch.equal(a, b) for a, b in zip(out, want, strict=True)] == [True] * len(want)
        equal(*({k: host(t) for k, t in e.snapshot().tensors.items()} for e in (env, twin)))
    env.check_errors()


CHILD = """
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[4])
import test_rl_state as t
path, case, backend = sys.argv[1:4]
env = t.open_env(backend, case, seed=77)
env.load_state_dict(torch.load(path, weights_only=True))
torch.save({k: torch.from_numpy(v) for k, v in {**t.run(env, 30, 50), **env.columns(order=False)}.items()
            if k not in ("counts", "views")}, path)
"""


@pytest.mark.parametrize("source, target", [
    ("torch-cpu", "torch-cpu"), ("torch-cuda-auto", "torch-cpu"), ("torch-cpu", "torch-cuda-auto"),
    ("torch-cuda-auto", "torch-cuda-general")])
@pytest.mark.parametrize("case", ["everything", "history", "suite"])
def test_a_checkpoint_continues_in_another_process(tmp_path, case, source, target):
    """torch.save and torch.load with weights_only take a state dict from one device to another."""
    torch = pytest.importorskip("torch")
    for backend in (source, target):
        visible(backend.split("-")[1])
    env, path = open_env(source, case), tmp_path / "state.pt"
    run(env, 0, 30)
    torch.save(env.state_dict(), path)
    want = run(env, 30, 50) | {k: v for k, v in env.columns().items() if k not in ("counts", "views")}
    if "cuda" in source and "cuda" not in target:
        state = torch.load(path, weights_only=True, map_location="cpu")
        torch.save(state, path)
    run_code(CHILD, str(path), case, target, str(pathlib.Path(__file__).parent))
    equal({k: v.numpy() for k, v in torch.load(path, weights_only=True).items()}, want)


# ------------------------------------------------------------------------------------------------ TorchRL


@pytest.mark.needs_gil
@pytest.mark.parametrize("device", DEVICES)
def test_planning_environments_save_as_modules(device):
    """The state of a PlanningEnv is a part of the module that holds it."""
    torch, _ = pytest.importorskip("torch"), pytest.importorskip("torchrl")
    from mymyr.rl.torch import PlanningEnv

    visible(device)

    class Trainer(torch.nn.Module):
        def __init__(self, seed):
            super().__init__()
            self.env = PlanningEnv(walks(), 6, device=device, seed=seed, max_steps=5, costs=True, goals=True)
            self.policy = torch.nn.Linear(2, 2)

    def same(a, b):
        assert set(a.keys(True, True)) == set(b.keys(True, True))
        assert [k for k in a.keys(True, True) if not torch.equal(a[k], b[k])] == []

    a, b = Trainer(1), Trainer(2)
    td = a.env.rollout(8, break_when_any_done=False)[:, -1]["next"]
    state = pickle.loads(pickle.dumps({k: v.cpu() if isinstance(v, torch.Tensor) else v
                                       for k, v in a.state_dict().items()}))
    assert "env._extra_state" in state
    b.load_state_dict(state)
    same(b.env.observe(), td.exclude("reward"))
    more = [t.env.rollout(9, break_when_any_done=False, auto_reset=False, tensordict=t.env.observe()) for t in (a, b)]
    same(*more)
    # an episode that is over without a terminal state is reported so, until a reset or a restore
    saved, stay = a.env.batched.snapshot(), torch.full((6,), -1, device=device)
    end = a.env.rollout(5, lambda td: td.set("action", stay))[:, -1]["next"]
    assert end["truncated"].all() and not end["terminated"].any()
    same(a.env.observe(), end.exclude("reward"))
    a.env.batched.restore(saved)
    of_step = ("outcome", "cost")
    same(a.env.observe().exclude(*of_step), more[0][:, -1]["next"].exclude("reward", *of_step))
    with pytest.raises(ValueError, match="PlanningEnv.load_state_dict.*'num_envs'"):
        PlanningEnv(walks(), 5, device=device, costs=True, goals=True).load_state_dict(a.env.state_dict())


# ------------------------------------------------------------------------------------------------ Gymnasium


def _observed(value):
    """An observation or an info as nested plain values of bytes."""
    if isinstance(value, dict):
        return {k: _observed(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_observed(v) for v in value]
    if hasattr(value, "as_dict"):
        return _observed(value.as_dict("numpy"))
    return (value.shape, value.dtype.str, value.tobytes()) if isinstance(value, np.ndarray) and value.dtype != object \
        else [_observed(v) for v in value] if isinstance(value, np.ndarray) else value


@pytest.mark.parametrize("observation", ["bits", "symbolic", "graph"])
@pytest.mark.parametrize("mode", ["next_step", "same_step", "disabled"])
def test_vector_environments_continue_from_a_state_dict(mode, observation):
    """Saved after a step that ended an episode, in another environment before its first reset."""
    pytest.importorskip("gymnasium")
    import mymyr.rl.gym as mg

    n = 5
    extra = {}
    if observation == "graph":
        spec, providers = definition()
        extra = dict(graph_options={"spec": spec}, graph_inputs=providers)

    def make(**more):
        return mg.VectorEnv(moves(), n, observation=observation, autoreset_mode=mode, max_steps=4, costs=True,
                            sampler=rl.InstanceSampler(3, [1, 4, 2]), **extra, **more)

    env, rng = make(), np.random.default_rng(1)
    env.reset(seed=[3, 1, 4, 1, 5])
    env.set_next_task_ids([2, -1, -1, 0, 1])
    plan = rng.integers(0, 3, (30, n))
    saved, want = [], []
    for t, action in enumerate(plan):
        out = env.step(action)
        want.append(_observed(out))
        if len(saved) < 2 and (out[2] | out[3]).any():  # the ends are pending in the mode "next_step"
            saved.append((t, pickle.loads(pickle.dumps(env.state_dict())), _observed(out[0]), _observed(out[4])))
    assert len(saved) == 2
    for t, state, observed, info in saved:
        other = make()
        if t == saved[1][0]:
            other.reset(seed=8)
            other.set_instance_weights([0, 0, 1])
        obs, infos = other.load_state_dict(state)
        assert _observed(obs) == observed
        assert _observed(infos) == {k: v for k, v in info.items() if "final" not in k and "invalid" not in k}
        assert [_observed(other.step(action)) for action in plan[t + 1:]] == want[t + 1:]
    with pytest.raises(RuntimeError, match=r"before state_dict\(\)"):
        make().state_dict()
    different = {"next_step": "disabled", "same_step": "next_step", "disabled": "same_step"}[mode]
    with pytest.raises(ValueError, match="'autoreset_mode'"):
        mg.VectorEnv(moves(), n, observation=observation, autoreset_mode=different, costs=True,
                     **extra).load_state_dict(saved[0][1])


@pytest.mark.parametrize("observation", ["symbolic", "graph"])
def test_a_gymnasium_environment_continues_from_a_state_dict(observation):
    pytest.importorskip("gymnasium")
    import mymyr.rl.gym as mg

    extra = {}
    if observation == "graph":
        spec, providers = definition()
        extra = dict(graph_options={"spec": spec}, graph_inputs=providers)

    def make():
        return mg.Env(moves(), observation=observation, max_steps=5, costs=True, env_id=3, **extra)

    def play(env, first, last):
        out = []
        for t in range(first, last):
            result = env.step(t % 3)
            out.append(_observed(result))
            if result[2] or result[3]:
                out.append(_observed(env.reset()))
        return out

    env = make()
    env.reset(seed=11)
    play(env, 0, 17)
    state = copy.deepcopy(env.state_dict())
    want = play(env, 17, 40)
    other = make()
    obs, info = other.load_state_dict(state)
    assert info["steps"] == state["pool"]["steps"][0] and info["cost"] == state["cost"]
    assert play(other, 17, 40) == want
    fixed = make()
    fixed.fix_problem_index(1)
    fixed.reset(seed=1)
    other.load_state_dict(fixed.state_dict())
    assert {other.reset()[1]["task_id"] for _ in range(6)} == {1}
    with pytest.raises(RuntimeError, match=r"before state_dict\(\)"):
        make().state_dict()
    with pytest.raises(ValueError, match="'num_envs'"):
        other.load_state_dict(mg_vector_state(mg, observation, extra))


def mg_vector_state(mg, observation, extra):
    env = mg.VectorEnv(moves(), 2, observation=observation, costs=True, autoreset_mode="disabled", **extra)
    env.reset(seed=0)
    state = env.state_dict()
    state["layout"].pop("autoreset_mode")
    return state


@pytest.mark.parametrize("backend", ["torch-cuda-auto", "torch-cuda-general"])
def test_saving_and_restoring_wait_for_nothing(backend):
    """With tensors on the device; loading what lies on the host is announced once."""
    env = open_env(backend, "everything").env
    torch = pytest.importorskip("torch")
    from mymyr import cuda

    index = torch.arange(N, device=env.device).flip(0)
    with no_host_waits():
        saved = env.snapshot()
        env.snapshot(saved)
        env.restore(saved)
        env.restore(saved, index=index, mask=index > 4, rng=False)
        state = env.state_dict()
        with contextlib.nullcontext() if env.capturable else pytest.raises(RuntimeError, match="load_state_dict"):
            env.load_state_dict(state)
    with cuda.sync_debug_mode("error"), pytest.raises(RuntimeError, match="BatchedEnv.load_state_dict"):
        env.load_state_dict({k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in state.items()})


# ------------------------------------------------------------------------------------------------ JAX


@pytest.mark.parametrize("backend", JAX)
@pytest.mark.parametrize("case", ["everything", "suite", "history"])
def test_restores_under_jit_vmap_and_scan(case, backend):
    """The rows that a transformed restore gives are those of the plain one, and so are the steps after it."""
    env = open_env(backend, case)
    import jax
    import jax.numpy as jnp

    run(env, 0, 9)
    source = env.state
    run(env, 9, 14)
    state, rng = env.state, np.random.default_rng(4)
    index, mask = rng.integers(0, N, N, np.int32), rng.random(N) < 0.6

    def leaves(state):
        named = env.env.state_dict(state) | {"count": state.count, "at_goal": state.at_goal, "views": state.views}
        return {name: host(x) for name, x in named.items() if name != "layout"}

    def plain(**given):
        return env.env.step(5, env.env.restore(state, source, **given))[0]

    for given in (dict(index=index), dict(mask=mask), dict(index=index, mask=mask), {}):
        after = jax.jit(lambda state, source, given: env.env.step(5, env.env.restore(state, source, **given))[0])
        equal(leaves(after(state, source, given)), leaves(plain(**given)), given.keys())

    groups = np.stack([index, index[::-1]])
    mapped = jax.jit(jax.vmap(lambda index: env.env.step(5, env.env.restore(state, source, index=index))[0]))(groups)
    for g, index in enumerate(groups):
        equal(leaves(jax.tree.map(lambda x, g=g: x[g], mapped)), leaves(plain(index=jnp.asarray(index))))

    def body(carry, index):
        carry = env.env.step(5, env.env.restore(carry, source, index=index))[0]
        return carry, carry.steps

    last, steps = jax.jit(lambda: jax.lax.scan(body, state, groups))()
    carry = state
    for g, index in enumerate(groups):
        carry = body(carry, index)[0]
        np.testing.assert_array_equal(host(steps[g]), host(carry.steps))
    equal(leaves(last), leaves(carry))
    env.env.check_errors()


@pytest.mark.parametrize("backend", ["jax-cpu", "jax-cuda-auto"])
def test_a_compiled_restore_reports_an_index_outside_its_source(backend):
    """Also of environments without a cache, whose counts have no elements that a use of the check could be."""
    env = open_env(backend, "walks")
    import jax

    restore = jax.jit(lambda state, index: env.env.restore(state, state, index=index))
    index = np.arange(N, dtype=np.int32)
    jax.block_until_ready(restore(env.state, index))
    env.env.check_errors()
    index[7] = -3
    if backend == "jax-cpu":
        with pytest.raises(RuntimeError, match="index -3 of row 7 is outside the 12 rows"):
            jax.block_until_ready(restore(env.state, index))
    else:
        jax.block_until_ready(restore(env.state, index))
        with pytest.raises(ValueError, match="restore index outside"):
            env.env.check_errors()


@pytest.mark.parametrize("backend", ["jax-cpu", "jax-cuda-auto"])
def test_a_jax_state_of_other_environments_is_refused(backend):
    env = open_env(backend, "walks")
    for name, options in {"goals": dict(goals=True), "track_visited": dict(track_visited=32),
                          "autoreset": dict(autoreset=False), "costs": dict(costs=True)}.items():
        other = open_env(backend, "walks", **options)
        with pytest.raises(ValueError, match=f"Env.load_state_dict: the state is one of other environments: '{name}'"):
            env.load_state_dict(other.state_dict())
        if name != "autoreset":
            with pytest.raises(ValueError, match="the source is a state of other environments"):
                env.restore(other.snapshot())
    with pytest.raises(ValueError, match="'table'"):
        env.load_state_dict(open_env(backend, "one instance").state_dict())
    with pytest.raises(ValueError, match="other environments: it has"):
        env.restore(open_env(backend, "history").snapshot())
    state = env.state_dict()
    for name in ("states", "layout", "env_ids", "task_ids"):
        with pytest.raises(ValueError, match=f"'{name}'"):
            env.load_state_dict({k: v for k, v in state.items() if k != name})
    for name, value in (("steps", state["steps"][:-1]), ("steps", host(state["steps"]).astype(np.int64)),
                        ("states", state["states"][:, :-1]), ("task_ids", np.zeros((N, 1), np.int32)),
                        ("task_ids", np.full(N, 3, np.int32))):
        with pytest.raises(ValueError, match=name):
            env.load_state_dict({**state, name: value})
    for given in (dict(index=np.arange(N - 1)), dict(mask=np.ones(N + 1, np.bool_))):
        with pytest.raises(ValueError, match="must have shape"):
            env.restore(env.snapshot(), **given)
    few = open_env(backend, "walks", 5)
    env.load_state_dict(few.state_dict())  # a state brings its number of environments
    assert env.state.steps.shape == (5,)


@pytest.mark.parametrize("source, target", [("jax-cpu", "jax-cpu"), ("jax-cpu", "jax-cuda-auto"),
                                            ("jax-cuda-auto", "jax-cpu"), ("jax-cuda-auto", "jax-cuda-general")])
@pytest.mark.parametrize("case", ["everything", "history", "suite"])
def test_a_jax_state_moves_between_devices(tmp_path, case, source, target):
    """Through a file of NumPy arrays; the caches of the other path are computed."""
    env, other = open_env(source, case), open_env(target, case)
    run(env, 0, 30)
    state = env.state_dict()
    np.savez(tmp_path / "state.npz", **{k: host(v) for k, v in state.items() if k != "layout"})
    want = run(env, 30, 50) | {k: v for k, v in env.columns().items() if k not in ("counts", "views")}
    with np.load(tmp_path / "state.npz") as arrays:
        other.load_state_dict({**arrays, "layout": pickle.loads(pickle.dumps(state["layout"]))})
    got = run(other, 30, 50) | {k: v for k, v in other.columns().items() if k not in ("counts", "views")}
    equal(got, want)
