"""The record of an episode in every environment: how a step ended it, its instance, steps and return, and a step limit
per instance, against a plain Python loop that keeps its own ids, counters and sums.

The CUDA cases run only when a GPU is made visible explicitly (conftest.py hides GPUs by default)."""

import functools
from types import SimpleNamespace

import numpy as np
import pytest

import mymyr
from mymyr import rl

pytestmark = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the loki front end")

BACKENDS = ["pool-1", "pool-3", "torch-cpu", "torch-cuda-auto", "torch-cuda-general", "label-cpu", "label-cuda",
            "jax-cpu", "jax-cuda-auto", "jax-cuda-general"]
OUTPUTS = ("reward", "terminated", "truncated", "goal", "invalid", "schema", "outcome", "final_task_ids", "final_steps",
           "final_return")
CURRENT = ("task_ids", "steps", "episode_return", "count", "at_goal")
COSTS = ("cost", "final_cost")  # further outputs of environments with costs, which have the column episode_cost
REWARDS = dict(step_reward=-0.1, goal_reward=2.7, dead_end_reward=-0.3)
SEED = 5


# ------------------------------------------------------------------------------------------------ the tasks


@functools.cache
def walk_domain():
    return mymyr.Domain.from_string("""(define (domain walk) (:requirements :strips)
      (:predicates (at ?x) (road ?x ?y))
      (:action go :parameters (?x ?y) :precondition (and (at ?x) (road ?x ?y)) :effect (and (at ?y) (not (at ?x)))))""")


def walk_task(places, roads, goal):
    """A walk over ``places`` numbered places from place 0 to ``goal``."""
    init = " ".join(["(at l0)", *(f"(road l{a} l{b})" for a, b in roads)])
    return mymyr.Task(walk_domain().instantiate_string(
        f"(define (problem p) (:domain walk) (:objects {' '.join(f'l{i}' for i in range(places))}) (:init {init})"
        f" (:goal (at l{goal})))"), atoms="dense")


def ring(n):
    return [(i, (i + 1) % n) for i in range(n)] + [((i + 1) % n, i) for i in range(n)]


@functools.cache
def walks():
    """Three instances of 7, 5 and 9 places: rings with a goal and, in two of them, places that no road leaves."""
    return rl.TaskTable([walk_task(7, [*ring(6), (2, 6), (3, 6)], 5), walk_task(5, [*ring(4), (3, 4)], 2),
                         walk_task(9, ring(9), 5)])


@functools.cache
def ends():
    """Instance 0 starts in its goal, instance 1 in a dead end, instance 2 walks a ring that does not reach its goal."""
    return rl.TaskTable([walk_task(3, ring(3), 0), walk_task(2, [], 1), walk_task(6, ring(5), 5)])


@functools.cache
def rings():
    """Three rings of different sizes without a way to their goals: only the step limit ends an episode."""
    return rl.TaskTable([walk_task(n + 1, ring(n), n) for n in (3, 6, 4)])


# ------------------------------------------------------------------------------------------------ the environments


def fields(options):
    """The outputs of a step and the columns of the environments with ``options``."""
    return (OUTPUTS + COSTS, (*CURRENT, "episode_cost")) if options.get("costs") else (OUTPUTS, CURRENT)


class Pool:
    """A pool's batches in the order of the environments, and the states after its last reset or step."""

    def __init__(self, table, n, options, *, threads):
        self.table, self.env = table, rl.CpuEnvPool(table, n, threads=threads, seed=SEED, **options)
        self.outputs, self.columns = fields(options)
        self.rows = np.zeros((n, table.words + table.numeric_words), np.uint64)
        self.now = dict(task_ids=np.zeros(n, np.int32), steps=np.zeros(n, np.int32), count=np.zeros(n, np.int32),
                        episode_return=np.zeros(n, np.float32), at_goal=np.zeros(n, np.bool_), episode_over=None)
        if options.get("costs"):
            self.now["episode_cost"] = np.zeros(n, np.float32)

    def _follow(self, batch, outputs=()):
        rows = np.asarray(batch.env_ids)
        self.now = {k: v if v is None else v.copy() for k, v in self.now.items()}
        for field in self.columns:
            if field != "at_goal":
                self.now[field][rows] = np.asarray(getattr(batch, field))
        states = np.asarray(batch.states)
        self.rows[rows] = 0  # a batch is as wide as its widest instance
        self.rows[rows, :batch.words] = states[:, :batch.words]
        self.rows[rows, self.table.words:] = states[:, batch.words:]
        at_goal = rl.is_goal(self.table, states, np.asarray(batch.task_ids))
        self.now["at_goal"][rows] = np.asarray(at_goal)
        order = np.argsort(rows)
        return self.now | {f: np.asarray(getattr(batch, f))[order] for f in outputs}

    def reset(self, task_ids=None):
        return self._follow(self.env.reset(task_ids=task_ids))

    def reset_rows(self, mask):
        batch = self.env.reset(env_ids=np.flatnonzero(mask).astype(np.uint32))
        assert batch.outcome is batch.final_task_ids is batch.final_steps is batch.final_return is None
        return self._follow(batch)

    def step(self, action):
        return self._follow(self.env.step(actions=action), self.outputs)

    def states(self):
        """The state words [N, row_words], uint64."""
        return self.rows.copy()


class Torch:
    def __init__(self, table, n, options, *, device, path="auto", actions="index"):
        torch = pytest.importorskip("torch")
        rt = pytest.importorskip("mymyr.rl.torch")
        self.torch, self.table = torch, table
        self.outputs, self.columns = fields(options)
        self.env = rt.BatchedEnv(table, n, device=device, path=path, actions=actions, seed=SEED, **options)

    def _current(self):
        return {f: getattr(self.env, f).cpu().numpy().copy() for f in (*self.columns, "episode_over")}

    def states(self):
        return self.env.states.cpu().numpy().astype(np.uint64)

    def reset(self, task_ids=None):
        env = self.env
        env.reset(None if task_ids is None else self.torch.ones(env.num_envs, dtype=self.torch.bool, device=env.device),
                  task_ids=None if task_ids is None else self.torch.as_tensor(task_ids, device=env.device))
        return self._current()

    def reset_rows(self, mask):
        self.env.reset(self.torch.as_tensor(mask, device=self.env.device))
        return self._current()

    def _action(self, action):
        return self.torch.as_tensor(action, device=self.env.device)

    def step(self, action):
        r = self.env.step(self._action(action))
        return {f: getattr(r, f).cpu().numpy() for f in self.outputs} | self._current()


class Label(Torch):
    """The same actions as labels; one outside the successors is the label of a road that is not there. ``count`` is
    the number of successors, not label mode's 0 or 1."""

    def __init__(self, table, n, options, *, device):
        super().__init__(table, n, options, device=device, actions="label")

    def _current(self):
        now = super()._current()
        self.expansion = rl.expand(self.table, self.env.states.cpu(), self.env.task_ids.cpu())
        count = np.diff(self.expansion.offsets.numpy()).astype(np.int32)
        np.testing.assert_array_equal(now["count"], count > 0)
        return now | dict(count=count)

    def _action(self, action):
        exp = self.expansion
        first, last = exp.offsets[:-1].numpy(), exp.offsets[1:].numpy()
        schema = np.zeros(len(action), np.int32)
        binding = np.zeros((len(action), exp.binding.shape[1]), np.int32)
        for i, a in enumerate(action):
            if 0 <= a < last[i] - first[i]:
                schema[i], binding[i] = int(exp.schema[first[i] + a]), exp.binding[first[i] + a].numpy()
        return super()._action(schema), super()._action(binding)


class Jax:
    def __init__(self, table, n, options, *, device, path="auto"):
        self.jax = pytest.importorskip("jax")
        from mymyr._core import _rl_jax

        if not _rl_jax.has_ffi():
            pytest.skip("mymyr was built without XLA FFI headers")
        import mymyr.rl.jax as rj

        self.n, self.env = n, rj.Env(table, device=device, path=path, **options)
        self.outputs, self.columns = fields(options)
        self._step = self.jax.jit(self.env.step)
        self.state = None

    def _current(self):
        s = self.state
        return {f: np.asarray(getattr(s, f)) for f in (*self.columns, "episode_over")}

    def states(self):
        halves = np.asarray(self.state.states).astype(np.uint64)
        return halves[:, ::2] | halves[:, 1::2] << np.uint64(32)

    def reset(self, task_ids=None):
        self.state, _ = self.env.reset(SEED, self.n if task_ids is None else task_ids)
        # the instances' second draws, like those of the environments whose construction resets
        return self._current() if task_ids is not None else self.reset_rows(np.ones(self.n, np.bool_))

    def reset_rows(self, mask):
        self.state, _ = self.env.reset_where(self.state, mask)
        return self._current()

    def step(self, action):
        self.state, _, reward, terminated, truncated, info = self._step(0, self.state, action.astype(np.int32))
        out = dict(reward=reward, terminated=terminated, truncated=truncated, **{f: info[f] for f in self.outputs[3:]})
        return {f: np.asarray(x) for f, x in out.items()} | self._current()


def open_env(backend, table, n, **options):
    kind, *rest = backend.split("-")
    if "cuda" in rest:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available() or not pytest.importorskip("mymyr.cuda", exc_type=ImportError).available():
            pytest.skip("no visible CUDA device")
    if kind == "pool":
        return Pool(table, n, options, threads=int(rest[0]))
    if kind == "jax":
        jax = pytest.importorskip("jax")
        if rest[0] == "cuda" and jax.default_backend() == "cpu":
            pytest.skip("no visible CUDA device for JAX (set JAX_PLATFORMS)")
    return {"torch": Torch, "label": Label, "jax": Jax}[kind](
        table, n, options, device=rest[0], **(dict(path=rest[1]) if len(rest) > 1 else {}))


# ------------------------------------------------------------------------------------------------ the plain loop


class Loop:
    """The records of a batch, kept by hand."""

    def __init__(self, start, limits, *, autoreset=True, dead_end="no_successors", dead_end_terminal=True):
        self.limits, self.autoreset = np.asarray(limits), autoreset
        self.dead_ends = dead_end == "no_successors" and dead_end_terminal
        n = len(start["task_ids"])
        self.steps, self.sums = np.zeros(n, np.int64), np.zeros(n, np.float32)
        self.ended = np.zeros(n, np.bool_)
        self.follow(start)

    def follow(self, now, rows=slice(None)):
        """The states after a reset of ``rows`` or a step."""
        self.ids = now["task_ids"].copy()
        self.absorbing = now["at_goal"] | (self.dead_ends & (now["count"] == 0))
        self.steps[rows], self.sums[rows], self.ended[rows] = 0, 0, False

    def step(self, r, t):
        """Checks the outputs of step ``t`` and the columns after it."""
        self.steps += ~self.absorbing
        self.sums = np.where(self.ended, self.sums, self.sums + r["reward"])  # float32 sums, in the order of the steps
        assert self.sums.dtype == np.float32
        np.testing.assert_array_equal(r["truncated"], ~r["terminated"] & (self.steps >= self.limits[self.ids]), str(t))
        how = np.where(r["terminated"], np.where(r["goal"], rl.Outcome.GOAL, rl.Outcome.DEAD_END),
                       np.where(r["truncated"], rl.Outcome.STEP_LIMIT, rl.Outcome.ONGOING))
        expected = dict(outcome=np.where(self.ended, rl.Outcome.ONGOING, how).astype(np.uint8),
                        final_task_ids=self.ids.astype(np.int32), final_steps=self.steps.astype(np.int32),
                        final_return=self.sums)
        for field, x in expected.items():
            assert r[field].dtype == x.dtype, field
            np.testing.assert_array_equal(r[field], x, f"{field}, step {t}")
        done = r["terminated"] | r["truncated"]
        if self.autoreset:
            np.testing.assert_array_equal(r["outcome"] != 0, done)
            np.testing.assert_array_equal(r["task_ids"][~done], self.ids[~done])
            steps, sums = self.steps, self.sums
            self.follow(r, done)
            assert steps is self.steps and sums is self.sums
        else:
            self.ended |= expected["outcome"] != 0
            np.testing.assert_array_equal(r["task_ids"], self.ids)
            self.absorbing = r["at_goal"] | (self.dead_ends & (r["count"] == 0))
        np.testing.assert_array_equal(r["steps"], self.steps)
        np.testing.assert_array_equal(r["episode_return"], self.sums)
        if r["episode_over"] is not None:
            np.testing.assert_array_equal(r["episode_over"], self.ended)


def play(backend, table, n, steps, *, limits, resets=(), task_ids=None, **options):
    """``steps`` random steps (some actions invalid) of ``n`` environments, checked against the plain loop; the rows
    that are reset before the steps ``resets``. The outputs of every step, stacked."""
    env = open_env(backend, table, n, max_steps=limits if len(set(limits)) > 1 else limits[0], **REWARDS, **options)
    now = env.reset(task_ids)
    contract = {k: v for k, v in options.items() if k in ("autoreset", "dead_end", "dead_end_terminal")}
    loop = Loop(now, limits, **contract)
    rng = np.random.default_rng(3)
    out = []
    for t in range(steps):
        if t in resets:
            mask = rng.random(n) < 0.5
            now = env.reset_rows(mask)
            loop.follow(now, mask)
        now = env.step(rng.integers(0, now["count"] + 1))
        loop.step(now, t)
        out.append(now)
    return SimpleNamespace(env=env, **{f: np.stack([r[f] for r in out]) for f in (*OUTPUTS, "task_ids")})


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dead_end", ["terminal", "open", "none"])
@pytest.mark.parametrize("autoreset", [True, False], ids=["autoreset", "manual"])
def test_the_records_are_those_of_a_plain_loop(backend, autoreset, dead_end):
    """500 random steps over three instances: every episode's end, instance, steps and return, and the columns that
    keep the running ones, in every environment; the same episodes in all of them."""
    kind = dict(terminal={}, open=dict(dead_end_terminal=False), none=dict(dead_end="none"))[dead_end]
    n, steps = 24, 500
    run = play(backend, walks(), n, steps, limits=[9, 9, 9], resets=() if autoreset else range(7, steps, 12),
               autoreset=autoreset, **kind)
    seen = {rl.Outcome(int(o)) for o in np.unique(run.outcome)}
    assert seen == {o for o in rl.Outcome if o != rl.Outcome.DEAD_END or dead_end == "terminal"}
    assert run.invalid.any() and len(np.unique(run.final_task_ids)) == 3
    if autoreset:  # an episode's last step still names its own instance
        assert (run.final_task_ids != run.task_ids)[run.outcome != 0].any()
    reference = plain_pool_run(autoreset, dead_end)
    for field in OUTPUTS:
        np.testing.assert_array_equal(getattr(run, field), reference[field], field)


@functools.cache
def plain_pool_run(autoreset, dead_end):
    kind = dict(terminal={}, open=dict(dead_end_terminal=False), none=dict(dead_end="none"))[dead_end]
    run = play("pool-1", walks(), 24, 500, limits=[9, 9, 9], resets=() if autoreset else range(7, 500, 12),
               autoreset=autoreset, **kind)
    return {field: getattr(run, field) for field in OUTPUTS}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("limits", [[4, 4, 4], [2, 6, 5]], ids=["one-limit", "per-instance"])
def test_an_episode_without_autoreset_ends_once(backend, limits):
    """The step that ends an episode reports it, the steps after it do not, however long they go on: also for the
    episodes that start in a goal or in a dead end, which have no steps and no return."""
    ids = np.arange(9, dtype=np.int32) % 3
    run = play(backend, ends(), 9, 3 * max(limits), limits=limits, task_ids=ids, autoreset=False)
    assert np.array_equal(np.count_nonzero(run.outcome, axis=0), np.ones(9))
    at = np.argmax(run.outcome != 0, axis=0)
    rows = np.arange(9)
    outcomes = {0: rl.Outcome.GOAL, 1: rl.Outcome.DEAD_END, 2: rl.Outcome.STEP_LIMIT}
    assert run.outcome[at, rows].tolist() == [outcomes[i] for i in ids.tolist()]
    assert at.tolist() == [limits[2] - 1 if i == 2 else 0 for i in ids.tolist()]
    assert run.final_steps[at, rows].tolist() == [limits[2] if i == 2 else 0 for i in ids.tolist()]
    assert not run.final_return[:, ids != 2].any()
    # the return of an episode does not grow with the steps after its end; those steps go on reporting truncation
    for t in range(limits[2] - 1, len(run.outcome)):
        np.testing.assert_array_equal(run.final_return[t], run.final_return[limits[2] - 1])
        assert run.truncated[t][ids == 2].all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_every_episode_ends_at_the_limit_of_its_own_instance(backend):
    limits = [3, 7, 5]
    run = play(backend, rings(), 32, 120, limits=limits)
    ended = run.outcome != 0
    assert np.all(run.outcome[ended] == rl.Outcome.STEP_LIMIT)
    np.testing.assert_array_equal(run.final_steps[ended], np.asarray(limits)[run.final_task_ids[ended]])
    # from each instance into each other one
    changes = {(a, b) for a, b in zip(run.final_task_ids[ended].tolist(), run.task_ids[ended].tolist())}
    assert changes == {(a, b) for a in range(3) for b in range(3)}


# ------------------------------------------------------------------------------------------------ the limits


def constructors():
    """The constructors of the environments as (name, function of the table and options)."""
    from importlib.util import find_spec

    out = [("pool", lambda table, **kw: rl.CpuEnvPool(table, 2, **kw))]
    if find_spec("torch") is not None:
        from mymyr.rl.torch import BatchedEnv

        out.append(("torch", lambda table, **kw: BatchedEnv(table, 2, **kw)))
    if find_spec("jax") is not None:
        from mymyr._core import _rl_jax

        if _rl_jax.has_ffi():
            import mymyr.rl.jax as rj

            out.append(("jax", lambda table, **kw: rj.Env(table, device="cpu", **kw)))
    return out


def limits_of(env):
    owners = (env, getattr(env, "core", None), getattr(env, "native", None))
    return next(x for x in owners if hasattr(x, "max_steps")).max_steps


@pytest.mark.parametrize("name, make", constructors(), ids=lambda x: x if isinstance(x, str) else "")
def test_max_steps_is_one_limit_or_one_per_instance(name, make):
    assert limits_of(make(rings())) is None and limits_of(make(rings(), max_steps=None)) is None
    assert limits_of(make(rings(), max_steps=4)) == 4 and limits_of(make(rings(), max_steps=np.int64(4))) == 4
    for given in ([3, 7, 5], (3, 7, 5), np.array([3, 7, 5]), np.array([3, 7, 5], np.uint8)):
        limits = limits_of(make(rings(), max_steps=given))
        assert isinstance(limits, np.ndarray) and limits.dtype == np.int32 and limits.tolist() == [3, 7, 5]
    for given in ([3, 7], [3, 7, 5, 1], np.array([3])):
        with pytest.raises(ValueError, match=r"^mymyr: max_steps has \d limits? for 3 instances"):
            make(rings(), max_steps=given)
    for given in (0, -1, 2**31, [3, 0, 5], [3, 2**31, 5], np.array([3, -7, 5])):
        with pytest.raises(ValueError, match="^mymyr: .*max_steps"):
            make(rings(), max_steps=given)
    for given in (1.5, [3, 1.5, 5], np.array([3.0, 7.0, 5.0]), "7"):
        with pytest.raises(TypeError, match="^mymyr: .*max_steps"):
            make(rings(), max_steps=given)
    # an episode's table of visited states holds the longest episode
    capacity = {k: make(rings(), max_steps=k, track_visited=True).visited_capacity for k in (3, 100)}
    assert capacity[3] < capacity[100]
    assert make(rings(), max_steps=[3, 100, 5], track_visited=True).visited_capacity == capacity[100]


# ------------------------------------------------------------------------------------------------ Gymnasium, TorchRL


@pytest.mark.parametrize("mode", ["same_step", "next_step"])
def test_gymnasium_infos_hold_the_records(mode):
    """The infos have the episode's running return beside its steps, and ``final_info`` of ``same_step`` the ended
    episode's steps and return, against the sums of the rewards and the numbers of the steps."""
    pytest.importorskip("gymnasium")
    from mymyr.rl import gym as mg

    limits, n = [6, 8, 7], 6
    env = mg.VectorEnv(walks(), n, max_steps=limits, autoreset_mode=mode, **REWARDS)
    _, info = env.reset(seed=4)
    steps, sums, pending = np.zeros(n, np.int64), np.zeros(n, np.float32), np.zeros(n, np.bool_)
    rng = np.random.default_rng(8)
    ended = 0
    for _ in range(150):
        ids = info["task_id"].copy()
        _, reward, terminated, truncated, info = env.step(rng.integers(0, info["num_actions"] + 1))
        steps = np.where(pending, 0, steps + 1)
        sums = np.where(pending, np.float32(0), sums + reward.astype(np.float32))
        done = terminated | truncated
        assert np.array_equal(truncated, ~pending & ~terminated & (steps >= np.asarray(limits)[ids]))
        if mode == "same_step":
            assert ("final_info" in info) == done.any()
            if done.any():
                final = info["final_info"]
                assert np.array_equal(info["_final_info"], done)
                for key, values in (("task_id", ids), ("steps", steps), ("episode_return", sums)):
                    assert np.array_equal(final[key], np.where(done, values, 0)), key
                    assert np.array_equal(final["_" + key], done)
            steps[done], sums[done] = 0, 0
        else:
            pending = done
        assert np.array_equal(info["steps"], steps) and np.array_equal(info["episode_return"], sums)
        assert info["episode_return"].dtype == np.float32 and info["_episode_return"].all()
        ended += int(done.sum())
    assert ended > 20
    env.close()
    single = mg.Env(walks(), max_steps=limits, **REWARDS)
    _, info = single.reset(seed=4, options={"task_id": 2})
    assert info["episode_return"] == 0 and isinstance(info["episode_return"], float)
    total = np.float32(0)
    for t in range(7):
        _, reward, terminated, truncated, info = single.step(single.max_actions)  # no such action: the state stays
        total += np.float32(reward)
        assert info["episode_return"] == total and info["steps"] == t + 1 and truncated == (t == 6)


@pytest.mark.needs_gil
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torchrl_tensordicts_hold_the_records(device):
    """A rollout's ``next`` has the outcome, the instance, the steps and the return of the episode that a step ended;
    the rows that a reset starts have none of them."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchrl")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no visible CUDA device")
    from mymyr.rl.torch import PlanningEnv

    limits, n, steps = [6, 8, 7], 8, 120
    env = PlanningEnv(walks(), n, device=device, max_steps=limits, max_actions=4, **REWARDS)
    td = env.rollout(steps, break_when_any_done=False).cpu()
    now, after = td, td["next"]
    want = dict(outcome=torch.uint8, steps=torch.int64, episode_return=torch.float32, task_id=torch.int64)
    assert {k: after[k].dtype for k in want} == want and {k: now[k].dtype for k in want} == want
    done, terminated = after["done"].squeeze(-1), after["terminated"].squeeze(-1)
    assert torch.equal(after["outcome"] != 0, done) and torch.equal((after["outcome"] % 3 != 0), terminated)
    assert torch.equal(after["outcome"] == 3, after["truncated"].squeeze(-1))
    assert not now["outcome"].any() and set(after["outcome"].unique().tolist()) == {0, 1, 2, 3}
    sums = torch.zeros(n)
    count = torch.zeros(n, dtype=torch.int64)
    for t in range(steps):
        assert torch.equal(now["episode_return"][:, t], sums) and torch.equal(now["steps"][:, t], count)
        sums, count = sums + after["reward"][:, t, 0], count + 1
        assert torch.equal(after["episode_return"][:, t], sums) and torch.equal(after["steps"][:, t], count)
        assert torch.equal(after["task_id"][:, t], now["task_id"][:, t])
        sums[done[:, t]], count[done[:, t]] = 0, 0
    ended = after["outcome"] == 3
    assert torch.equal(after["steps"][ended], torch.tensor(limits)[after["task_id"][ended]])
    env.close()


# ------------------------------------------------------------------------------------------------ rollouts and graphs


def torch_env(device, table, n, **options):
    torch = pytest.importorskip("torch")
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("no visible CUDA device")
    from mymyr.rl.torch import BatchedEnv

    return BatchedEnv(table, n, device=device, seed=SEED, **options)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rollouts_and_captured_graphs_stack_the_records(device):
    options = dict(max_steps=[3, 7, 5], **REWARDS)
    env, rolled = (torch_env(device, walks(), 40, **options) for _ in range(2))
    captured = torch_env(device, walks(), 40, **options).capture(12) if device == "cuda" else None
    fields = ("outcome", "final_task_ids", "final_steps", "final_return")
    for _ in range(4):
        results = [env.step() for _ in range(12)]
        outs = [rolled.rollout(12)] + ([captured.replay()] if captured is not None else [])
        for out in outs:
            for field in fields:
                stacked = getattr(out, field)
                assert stacked.shape == (12, 40)
                for k, r in enumerate(results):
                    assert (stacked[k] == getattr(r, field)).all(), (field, k)


def test_the_outcomes_are_public():
    assert "Outcome" in rl.__all__
    assert [(o.name, int(o)) for o in rl.Outcome] == [("ONGOING", 0), ("GOAL", 1), ("DEAD_END", 2), ("STEP_LIMIT", 3)]
