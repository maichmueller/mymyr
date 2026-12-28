"""mymyr.rl.torch: rollouts with a policy. ``BatchedEnv.rollout`` equals the loop of eager steps with the observations
handed on, on the CPU and, with a visible GPU, on both device paths, and ``BatchedEnv.capture(...).replay()`` equals
``rollout`` on every field byte for byte: index and label mode, relational policies, input providers, axioms, visited
tables, per-env goals, a suite. The recorded rows and inputs encode again to the recorded observations, a policy network
computes the recorded log-probabilities again on them, the recorded sizes report every observation that did not fit,
building a capture changes nothing, and nothing waits for the device.

    env CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python -m pytest tests/python/test_rl_rollout.py
"""

import weakref

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, assert_same, no_host_waits
import numeric_levels_task
from test_rl_inputs import definition, table  # noqa: F401
from test_rl_table import gpu_device, sets  # noqa: F401

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")

DEVICES = ["cpu", "cuda"]
CAPS = dict(entities=1 << 12, args=1 << 14)
N, K = 12, 5


def device_of(name):
    return torch.device("cpu") if name == "cpu" else gpu_device()


# ------------------------------------------------------------------------------------------------ comparisons


def leaves(value, path=""):
    """{path: NumPy array, scalar or None} of a rollout or an observation, with every array of its batches."""
    if isinstance(value, torch.Tensor):
        return {path: value.cpu().numpy().copy()}
    if hasattr(value, "as_dict"):
        value = value.as_dict("numpy")
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        value = value._asdict()
    if isinstance(value, (tuple, list)):
        value = dict(enumerate(value))
    if isinstance(value, dict):
        return {k: v for name, x in value.items() for k, v in leaves(x, f"{path}.{name}").items()}
    return {path: value}


def assert_equal(got, want, where=""):
    a, b = leaves(got), leaves(want)
    assert a.keys() == b.keys(), where
    for key, value in b.items():
        if isinstance(value, np.ndarray):
            assert a[key].dtype == value.dtype and a[key].shape == value.shape, (where, key)
            assert a[key].tobytes() == value.tobytes(), (where, key)
        else:
            assert a[key] == value, (where, key)


def state_of(env):
    """Copies of every tensor an environment owns: its rows, counters, caches and tables, and the providers' buffers
    and external arrays."""
    out = [t.clone() for t in env._tensors()]
    if env._inputs is not None:
        out += [t.clone() for t in env._inputs.tensors()] + [env._inputs.arrays()]
    return out


def size_words(batch):
    """The words of ``DeviceFlatBatch.device_sizes`` from the ``sizes`` of a host or device batch."""
    s = batch.sizes
    flags = s["capacity_overflow"] + 2 * s["index_overflow"] + 4 * s["invalid_input"]
    words = [s["entities"], s["tuples"], s["args"], s["targets"], s.get("history", 0), flags,
             *s.get("collections", {}).values()]
    return words + ([s["numeric"]] if "numeric" in s else [])


def sizes_of(encodings, device):
    """``Rollout.obs_sizes`` of these encodings (None: exact ones, or no encoder)."""
    if hasattr(encodings[0], "batches"):
        columns = tuple(sizes_of(list(x), device) for x in zip(*(e.batches for e in encodings), strict=True))
        return None if columns[0] is None else columns
    if encodings[0] is None or encodings[0].sizes is None:
        return None
    return torch.tensor([size_words(batch) for batch in encodings], dtype=torch.int64, device=device)


def by_steps(env, steps, policy=None, *, next_task_ids=None, final=False, bootstrap=None):
    """The rollout as a loop of BatchedEnv.step, every observation handed to the policy, stacked afterwards."""
    fields = ("states", "task_ids", "count", "goal_pos", "goal_neg", "at_goal")
    initial = obs = env.observation()
    results, actions, extras = [], [], []
    for k in range(steps):
        action = None if policy is None else policy(env, obs)
        if isinstance(action, tuple) and isinstance(action[1], dict):
            extras.append(action[1])
            action = action[0]
        ids = next_task_ids if next_task_ids is None or next_task_ids.dim() == 1 else next_task_ids[k]
        r = env.step(action, next_task_ids=ids, final=final)
        obs = rt.Observation(*(getattr(r, f) for f in fields), r.obs, r.actions, r.action_visited, r.inputs)
        actions.append(action)
        results.append(r)

    def stack(items):
        if isinstance(items[0], torch.Tensor):
            return torch.stack(items)
        if isinstance(items[0], dict):
            return {name: stack([x[name] for x in items]) for name in items[0]}
        if isinstance(items[0], tuple) and hasattr(items[0], "_fields"):
            return type(items[0])(*(stack(list(x)) for x in zip(*items)))
        return tuple(stack(list(x)) for x in zip(*items)) if isinstance(items[0], tuple) else items[0]

    def kept(name):
        values = [getattr(r, name) for r in results]
        return None if values[0] is None else tuple(values)

    tensors = {f: None if getattr(results[0], f) is None else torch.stack([getattr(r, f) for r in results]) for f in
               ("reward", "terminated", "truncated", "goal", "invalid", "schema", "binding", "final_states", "outcome",
                "final_task_ids", "final_steps", "final_return", "cost", "final_cost", "count", "states", "task_ids",
                "goal_pos", "goal_neg", "at_goal", "revisited")}
    label = env.actions == "label"
    return rt.Rollout(
        action=None if policy is None or label else torch.stack(actions), **tensors, obs=kept("obs"),
        final_obs=kept("final_obs"), action_schema=torch.stack([a[0] for a in actions]) if label else None,
        action_binding=torch.stack([a[1] for a in actions]) if label else None, obs_actions=kept("actions"),
        action_visited=kept("action_visited"), initial=initial, inputs=stack([r.inputs for r in results]),
        final_inputs=stack([r.final_inputs for r in results]), extras=stack(extras) if extras else None,
        bootstrap=None if bootstrap is None else bootstrap(env, obs),
        obs_sizes=sizes_of([initial.encoding, *(r.obs for r in results)], env.device),
    )


# ------------------------------------------------------------------------------------------------ a policy network


def column(batch, name):
    value = getattr(batch, name)
    return value if isinstance(value, torch.Tensor) else torch.from_numpy(np.asarray(value))


class Net(torch.nn.Module):
    """A small relational actor-critic over a batch's arrays: a round of messages from the entities' roles and degrees,
    a readout per graph, and a score per action, of the action entities (with ``rows``) or of an index in [0, A).

    A device adds the terms of a scatter in any order, so the terms are integers (exact in float32), and a forward gives
    the same bits every time."""

    ROLES, A = 8, 48

    def __init__(self, relations, width=16):
        super().__init__()
        self.message = torch.nn.Linear(self.ROLES + 1, width)
        self.body = torch.nn.Linear(relations + width, width)
        self.score = torch.nn.Linear(2 * width, 1)
        self.pick = torch.nn.Linear(width, self.A)
        self.value = torch.nn.Linear(width, 1)

    def forward(self, batch, targets=False):
        counts, offsets = column(batch, "relation_counts").float(), column(batch, "entity_offsets").long()
        role, args = column(batch, "entity_role").long(), column(batch, "relation_args").long()
        n, entities = counts.shape[0], torch.arange(role.shape[0], device=role.device)
        graph = torch.searchsorted(offsets, entities, right=True) - 1  # n for the tail of a capacity batch
        live = torch.arange(args.shape[0], device=args.device) < column(batch, "relation_arg_offsets")[-1]
        degree = torch.zeros(role.shape[0], device=role.device).index_add_(0, args, live.float())
        x = torch.cat((torch.nn.functional.one_hot(role.clamp(0, self.ROLES - 1), self.ROLES).float(),
                       degree[:, None] / 64), 1)
        h = torch.tanh(self.message(x))
        rounded = (h * 256).round().float()  # under autocast, h has half the bits
        pooled = torch.zeros((n + 1, h.shape[1]), device=h.device).index_add_(0, graph, rounded)[:n] / 1024
        g = torch.tanh(self.body(torch.cat((counts / 64, pooled), 1)))
        value = self.value(g).squeeze(1).float()
        if not targets:
            return self.pick(g).float(), value
        target, ref = column(batch, "target_entity").long(), column(batch, "entity_ref").long()[None]
        at = graph[target]
        used = torch.arange(target.shape[0], device=target.device) < column(batch, "target_offsets")[-1]
        index = ref[0, target]
        slot = torch.where(used & (index >= 0) & (index < self.A), at * self.A + index, n * self.A)
        g = torch.cat((g, g[:1]))  # a row for the tail's graph
        scores = self.score(torch.cat((g[at], h[target]), 1)).squeeze(1).float()
        table = torch.full((n * self.A + 1,), -1e9, device=h.device).scatter(0, slot, scores)
        return table[: n * self.A].reshape(n, self.A), value

    def act(self, env, obs):
        """The masked logits' best action under a perturbation by the environments' draw counters."""
        logits, value = self(obs.encoding, obs.actions is not None)
        k = torch.arange(self.A, device=logits.device)
        logits = logits.masked_fill(k >= obs.count.clamp(min=1)[:, None], -1e9)
        log_probs = torch.log_softmax(logits, 1)
        noise = ((env.draws[:, None] * 37 + k * 101 + env.steps[:, None] * 13) % 211).float() / 53
        action = (log_probs + noise).argmax(1)
        return action, {"log_prob": log_probs.gather(1, action[:, None]).squeeze(1), "value": value,
                        "logits": log_probs}

    def critic(self, env, obs):
        return self(obs.encoding, obs.actions is not None)[1]

    @classmethod
    def seeded(cls, encoder, device, seed=0):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return cls(encoder.schema.num_relations).to(device)


def rotating(env, obs):
    """Actions of every kind (-1 and count: invalid) from the observation's rows alone, and extras of several shapes."""
    action = (obs.states.sum(1).abs() + env.draws) % (obs.count.to(torch.int64) + 2) - 1
    return action, {"seen": obs.states.clone(), "score": action.to(torch.float32) / 4, "solved": obs.at_goal.clone()}


def last_state(env, obs):
    """A bootstrap that returns the environments' own tensors."""
    return {"count": env.count, "states": (obs.states, env.states[:, 0])}


def label_policy(env, obs):
    """The label of a row of the observation's expansion, invalid (-1) where a state has no action."""
    rows = obs.actions
    offsets = rows.offsets.long()
    size = offsets[1:] - offsets[:-1]
    row = (offsets[:-1] + env.draws % size.clamp(min=1)).clamp(max=rows.schema.shape[0] - 1)
    binding = torch.full((env.num_envs, env.label_width), -1, dtype=torch.int32, device=env.device)
    binding[:, : rows.binding.shape[1]] = rows.binding[row]
    schema = torch.where(size > 0, rows.schema[row], -1).to(torch.int32)
    return (schema, binding), {"actions": size}


def suite_policy(env, obs):
    """An action from the relation counts of each row's graph in its domain's batch."""
    total = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
    for d, batch in enumerate(obs.encoding.batches):
        sums = column(batch, "relation_counts").sum(1).to(torch.int64)
        rows = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
        rows[: sums.shape[0]] = sums
        index = torch.where(obs.encoding.domain == d, obs.encoding.index, 0).long()
        total = total + torch.where(obs.encoding.domain == d, rows[index], 0)
    return (total + env.draws) % obs.count.clamp(min=1), {"tuples": total}


def supply(value):
    """A policy that produces the candidates of the next observation in place, as an external input's producer does."""
    count, objects = value

    def policy(env, obs):
        action, extras = rotating(env, obs)
        count.copy_(((env.draws + 1) % 4).to(torch.int32))
        objects.copy_(((env.draws[:, None, None] + torch.arange(3, device=env.device)[None, :, None]) % 2)
                      .to(torch.int32))
        return action, {**extras, "previous": obs.inputs["previous"].clone(), "age": obs.inputs["trace"].count.clone()}

    return policy


# ------------------------------------------------------------------------------------------------ the cases


@pytest.fixture(scope="module")
def gripper(sets):  # noqa: F811
    return rl.TaskTable(sets["gripper"][:3])


@pytest.fixture(scope="module")
def suite(sets):  # noqa: F811
    return rl.TaskSuite([rl.TaskTable(sets["gripper"][:2]), rl.TaskTable(sets["blocks"][:2])])


@pytest.fixture(scope="module")
def linking():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the loki front end")
    data = ROOT / "tests/data/pddl/linking"  # a universal precondition: axioms and derived preconditions
    return rl.TaskTable([mymyr.Task.from_pddl(data / "domain.pddl", data / f"p0{i}.pddl", atoms="dense")
                         for i in (1, 2, 3)])


CASES = ["states", "goals", "relations", "actions", "history", "axioms", "labels", "suite", "absorbing", "numeric",
         "numeric-labels"]


@pytest.fixture
def make(gripper, suite, linking, table):  # noqa: F811
    """make(case, device, count): ``count`` environments of a case at the same state, each with its policy, and the
    bootstrap: [(env, policy, bootstrap)]."""

    def one(case, device, path):
        options = dict(device=device, seed=3, max_steps=4, path=path)
        if case == "states":
            return rt.BatchedEnv(gripper, N, **options), rotating, last_state
        if case == "goals":
            return rt.BatchedEnv(gripper, N, goals=True, **options), rotating, last_state
        if case == "history":
            spec, providers = definition(external=True)
            value = (torch.ones(N, dtype=torch.int32, device=device),
                     torch.zeros((N, 3, 1), dtype=torch.int32, device=device))
            providers[spec.input["candidates"]] = rl.ExternalInput(value)
            encoder = encoding.FlatRelationEncoder(table, spec=spec)
            env = rt.BatchedEnv(table, N, observation=encoder, obs_inputs=providers,
                                obs_capacities=dict(CAPS, collections={"step": 64}), **options)
            return env, supply(value), last_state
        if case == "suite":
            encoders = [encoding.FlatRelationEncoder(t) for t in suite.tables]
            return (rt.BatchedEnv(suite, N, observation=encoders, obs_capacities=CAPS, **options), suite_policy,
                    lambda env, obs: obs.encoding.index)
        if case == "labels":
            encoder = encoding.FlatRelationEncoder(gripper)
            env = rt.BatchedEnv(gripper, N, observation=encoder, obs_actions=True, obs_capacities=CAPS,
                                actions="label", **options)
            return env, label_policy, last_state
        if case.startswith("numeric"):  # numeric goals, dead ends and costs that depend on the state
            source = numeric_levels_task.gauges()
            encoder = encoding.FlatRelationEncoder(source)
            labels = case == "numeric-labels"
            env = rt.BatchedEnv(source, N, observation=encoder, obs_actions=True,
                                obs_capacities=dict(CAPS, numeric=1 << 11), costs=True,
                                actions="label" if labels else "index", sampler="uniform", **options)
            return env, label_policy if labels else rotating, last_state
        source, extra = (linking, {}) if case == "axioms" else (gripper, {})
        encoder = encoding.FlatRelationEncoder(source, targets=("action",))
        if case != "relations":
            extra = dict(obs_actions=True, track_visited=True)
        if case == "absorbing":
            extra |= dict(autoreset=False)
        env = rt.BatchedEnv(source, N, observation=encoder, obs_capacities=dict(CAPS, targets=1 << 11),
                            **options, **extra)
        net = Net.seeded(encoder, device)
        return env, net.act, net.critic

    def build(case, device, count=1, path="auto"):
        return [one(case, device, path) for _ in range(count)]

    return build


# ------------------------------------------------------------------------------------------------ equality


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("case", CASES)
def test_rollout_equals_the_loop_of_steps(make, case, dev):
    (a, policy, bootstrap), (b, other, other_bootstrap) = make(case, device_of(dev), 2)
    done, goals, dead_ends, truncated = 0, 0, 0, 0
    for final in (False, True):  # the second one continues from the first
        out = a.rollout(K, policy, final=final, bootstrap=bootstrap)
        with torch.no_grad():
            want = by_steps(b, K, other, final=final, bootstrap=other_bootstrap)
        assert_equal(out, want, (case, final))
        assert_equal(state_of(a), state_of(b), (case, final))
        done += int((out.terminated | out.truncated).sum())
        goals += int(out.goal.sum())
        dead_ends += int((out.terminated & ~out.goal).sum())
        truncated += int(out.truncated.sum())
        assert (out.schema >= 0).any()
    assert done  # episodes ended within the rollouts
    if case.startswith("numeric"):
        assert goals and dead_ends and truncated, (goals, dead_ends, truncated)


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_a_replay_equals_the_rollout(make, case, final):
    device = gpu_device()
    (a, policy, bootstrap), (b, other, other_bootstrap) = make(case, device, 2)
    graph = a.capture(K, policy, final=final, bootstrap=bootstrap)
    for replay in range(3):
        out = graph.replay()
        assert_equal(out, b.rollout(K, other, final=final, bootstrap=other_bootstrap), (case, replay))
        assert_equal(state_of(a), state_of(b), (case, replay))
        assert out is graph.result
        if replay == 1:
            for env in (a, b):
                env.set_seed(9)
                env.reset(torch.arange(N, device=device) % 3 == 1)
    a.check_errors()


@pytest.mark.parametrize("dev", DEVICES)
def test_the_random_policy(gripper, dev):
    encoder = encoding.FlatRelationEncoder(gripper)
    a, b = (rt.BatchedEnv(gripper, N, device=device_of(dev), seed=6, max_steps=3, observation=encoder,
                          obs_capacities=CAPS) for _ in range(2))
    out = a.rollout(K)
    assert out.action is None and out.extras is None and out.bootstrap is None and out.inputs is None
    assert_equal(out, by_steps(b, K))
    if dev == "cuda":
        assert_equal(a.capture(K, bootstrap=last_state).replay(), b.rollout(K, bootstrap=last_state))


@pytest.mark.parametrize("dev", DEVICES)
def test_next_task_ids_of_every_step(gripper, dev):
    """[K, N] ids start the episodes that end in step k, in host and device form; a graph reads them at every replay."""
    device = device_of(dev)
    a, b = (rt.BatchedEnv(gripper, N, device=device, seed=2, max_steps=2) for _ in range(2))
    ids = (torch.arange(K * N, dtype=torch.int32) % 3).reshape(K, N)
    out = a.rollout(K, rotating, next_task_ids=ids.numpy(), final=True)
    assert_equal(out, by_steps(b, K, rotating, next_task_ids=ids, final=True))
    done = out.terminated | out.truncated
    assert done.any() and torch.equal(out.task_ids[done], ids.to(device)[done])
    with pytest.raises(ValueError, match="task id 9 of row"):
        a.rollout(K, rotating, next_task_ids=torch.full((K, N), 9))
    with pytest.raises(ValueError, match=r"rollout: next_task_ids must have shape \[12\] or \[5, 12\]"):
        a.rollout(K, rotating, next_task_ids=torch.zeros((N, K), dtype=torch.int32))
    assert_equal(state_of(a), state_of(b))  # refused before the first step
    if dev == "cuda":
        given = ids.to(device)
        graph = a.capture(K, rotating, next_task_ids=given)
        for shift in range(3):
            given.copy_((ids + shift) % 3)
            assert_equal(graph.replay(), b.rollout(K, rotating, next_task_ids=(ids + shift) % 3))
        with pytest.raises(ValueError, match="capture: next_task_ids must be a torch.int32 tensor"):
            a.capture(K, rotating, next_task_ids=given.long())


def test_the_paths_and_the_cpu_give_the_same_rollouts(gripper):
    """The general path runs rollouts eagerly (it cannot be captured), with the same bits as the fast path and the
    CPU."""
    device = gpu_device()
    encoder = encoding.FlatRelationEncoder(gripper)
    options = dict(seed=8, max_steps=3, goals=True, track_visited=True, observation=encoder, obs_actions=True,
                   obs_capacities=CAPS)
    general, fast = (rt.BatchedEnv(gripper, N, device=device, path=path, **options) for path in ("general", "auto"))
    cpu = rt.BatchedEnv(gripper, N, **options)
    want = fast.rollout(K, rotating, final=True, bootstrap=last_state)
    assert_equal(general.rollout(K, rotating, final=True, bootstrap=last_state), want)
    host = cpu.rollout(K, rotating, final=True, bootstrap=last_state)
    batches = ("obs", "final_obs", "initial", "obs_actions", "action_visited")
    assert_equal({k: v for k, v in host._asdict().items() if k not in batches},
                 {k: v for k, v in want._asdict().items() if k not in batches})
    for a, b in zip((*host.obs, *host.final_obs, host.initial.encoding), (*want.obs, *want.final_obs,
                                                                         want.initial.encoding), strict=True):
        assert_same(b, a)
    with pytest.raises(ValueError, match="mymyr: capture: .* general path"):
        general.capture(K, rotating)
    with pytest.raises(ValueError, match="mymyr: capture: .*CPU"):
        cpu.capture(K, rotating)


# ------------------------------------------------------------------------------------------------ the update


@pytest.mark.parametrize("dev", DEVICES)
def test_recorded_rows_and_inputs_encode_again_to_the_observations(make, dev):
    """The provider arrays of a rollout are each step's own: with the states they give its observations again, although
    the policy wrote the external input's arrays in every step."""
    device = device_of(dev)
    ((env, policy, _),) = make("history", device)
    encoder = env.observation_encoders[0]
    caps = dict(CAPS, collections={"step": 64})
    out = env.capture(K, policy, final=True).replay() if dev == "cuda" else env.rollout(K, policy, final=True)

    def at(value, k):
        if isinstance(value, torch.Tensor):
            return value[k]
        if isinstance(value, dict):
            return {name: at(x, k) for name, x in value.items()}
        if isinstance(value, tuple):
            items = [at(x, k) for x in value]
            return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
        return value

    def again(states, task_ids, inputs):
        return encoder.encode(states.contiguous(), task_ids.contiguous(), inputs=inputs,
                              capacities=dict(caps, graphs=N))

    windows = set()
    for k in range(K):
        assert_equal(again(out.states[k], out.task_ids[k], at(out.inputs, k)), out.obs[k], k)
        before = out.initial.task_ids if k == 0 else out.task_ids[k - 1]
        assert_equal(again(out.final_states[k], before, at(out.final_inputs, k)), out.final_obs[k], k)
        windows.add(out.inputs["candidates"][0][k].cpu().numpy().tobytes())
    assert_equal(again(out.initial.states, out.initial.task_ids, out.initial.inputs), out.initial.encoding)
    assert len(windows) > 1
    # what the policy acted on, in one batch of rows and as a minibatch
    seen = out.observed()
    collated = encoding.collate([out.initial.encoding, *out.obs[:-1]])
    assert_same(encoder.encode(seen.states, seen.task_ids, inputs=seen.inputs), collated)
    assert torch.equal(seen.states, out.extras["seen"].flatten(0, 1))
    assert torch.equal(seen.inputs["previous"], out.extras["previous"].flatten(0, 1))
    assert torch.equal(seen.inputs["trace"].count, out.extras["age"].flatten())
    rows = torch.tensor([3, N, 2 * N + 1, K * N - 1, 0], device=device)
    part = out.observed(rows)
    assert_equal(part, rt.Observation(*(None if x is None else x[rows] for x in seen[:6]), inputs=dict(
        previous=seen.inputs["previous"][rows], trace=type(seen.inputs["trace"])(*(
            {name: x[rows] for name, x in v.items()} if isinstance(v, dict) else v[rows]
            for v in seen.inputs["trace"])), candidates=tuple(x[rows] for x in seen.inputs["candidates"]))))
    assert part.encoding is None and torch.equal(out.observed(slice(0, N)).states, out.initial.states)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("case", ["relations", "actions", "axioms"])
def test_a_network_computes_its_recorded_outputs_again_for_the_update(make, case, dev):
    ((env, policy, bootstrap),) = make(case, device_of(dev))
    net = policy.__self__
    args = dict(final=True, bootstrap=bootstrap)
    out = env.capture(K, policy, **args).replay() if dev == "cuda" else env.rollout(K, policy, **args)
    assert not any(t.requires_grad for t in (*out.extras.values(), out.bootstrap, out.action))
    observed = [out.initial.encoding, *out.obs[:-1]]
    counts = torch.cat((out.initial.count[None], out.count[:-1]))
    losses = []
    for k in range(K):
        logits, value = net(observed[k], case != "relations")
        assert torch.equal(value, out.extras["value"][k])
        slots = torch.arange(net.A, device=env.device)
        log_probs = torch.log_softmax(logits.masked_fill(slots >= counts[k].clamp(min=1)[:, None], -1e9), 1)
        chosen = log_probs.gather(1, out.action[k][:, None]).squeeze(1)
        assert torch.equal(chosen, out.extras["log_prob"][k])
        losses.append(chosen.mean() + value.square().mean())
    assert torch.equal(net(out.obs[-1], case != "relations")[1], out.bootstrap)
    torch.stack(losses).sum().backward()
    assert net.body.weight.grad.abs().sum() > 0 and net.value.weight.grad.abs().sum() > 0
    # the same rows in one batch: the values up to the rounding of another batch size
    _, value = net(encoding.collate(observed), case != "relations")
    torch.testing.assert_close(value.detach(), out.extras["value"].flatten())


@pytest.mark.needs_gil
def test_a_graph_reads_the_parameters_that_an_optimizer_updates(make):
    (a, policy, bootstrap), (b, other, other_bootstrap) = make("relations", gpu_device(), 2)
    graph = a.capture(K, policy, bootstrap=bootstrap)
    nets = (policy.__self__, other.__self__)
    optimizers = [torch.optim.Adam(net.parameters(), lr=0.1) for net in nets]
    values = []
    for _ in range(3):
        outs = (graph.replay(), b.rollout(K, other, bootstrap=other_bootstrap))
        assert_equal(*outs)
        values.append(outs[0].extras["value"].clone())
        for net, optimizer, out in zip(nets, optimizers, outs, strict=True):
            optimizer.zero_grad()
            (net(out.obs[0])[1] - 1).square().mean().backward()
            optimizer.step()
    assert not torch.equal(values[0], values[1])


def test_a_capture_under_autocast_casts_the_weights_at_every_replay(make):
    """The casts that autocast caches in a region belong neither to the graph (weights as they were at the capture) nor
    to the region's later calls (the graph's memory)."""
    (a, policy, bootstrap), (b, other, other_bootstrap) = make("relations", gpu_device(), 2)
    nets = (policy.__self__, other.__self__)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            obs = b.observation()
            before = other(b, obs)
        graph = a.capture(K, policy, bootstrap=bootstrap)
        with torch.no_grad():
            assert_equal(policy(a, obs), before)
    with torch.no_grad():
        for net in nets:
            for p in net.parameters():
                p.mul_(-1.5)
    out = graph.replay()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert_equal(out, b.rollout(K, other, bootstrap=other_bootstrap))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("case", ["history", "actions", "labels"])
def test_rollouts_without_recorded_observations(make, case, dev):
    """``record_obs=False`` gives the same rollout without the encodings, and keeps one of them at a time."""
    (a, policy, bootstrap), (b, other, other_bootstrap) = make(case, device_of(dev), 2)
    alive, most = [], 0

    def watched(env, obs):
        nonlocal most
        if dev == "cuda":  # a batch of the host encoder takes no weak reference
            alive.append(weakref.ref(obs.encoding))
            most = max(most, len({id(ref()) for ref in alive if ref() is not None}))
        return policy(env, obs)

    args = dict(final=True, record_obs=False, bootstrap=bootstrap)
    out = a.capture(K, watched, **args).replay() if dev == "cuda" else a.rollout(K, watched, **args)
    want = b.rollout(K, other, final=True, bootstrap=other_bootstrap)
    dropped = dict(obs=None, final_obs=None, obs_actions=None, action_visited=None)
    initial = want.initial._replace(encoding=None, actions=None, action_visited=None)
    assert_equal(out, want._replace(initial=initial, **dropped))
    assert dev == "cpu" or most == 1
    assert_equal(state_of(a), state_of(b))


def test_unrecorded_observations_share_the_memory_of_one(gripper):
    device = gpu_device()
    encoder = encoding.FlatRelationEncoder(gripper)
    env = rt.BatchedEnv(gripper, N, device=device, seed=1, observation=encoder,
                        obs_capacities=dict(entities=1 << 18, args=1 << 20))
    size = env.encode_observation().nbytes

    def reserved(steps, record_obs):
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved(device)
        graph = env.capture(steps, lambda env, obs: obs.encoding.relation_counts.sum(1).long() % 2,
                            record_obs=record_obs)
        torch.cuda.empty_cache()
        grown = torch.cuda.memory_reserved(device) - before
        torch.cuda.synchronize(device)
        del graph
        return grown

    reserved(2, False)  # the native scratch
    assert reserved(12, False) - reserved(2, False) < size
    assert reserved(12, True) - reserved(2, True) >= 9 * size


def counting(env, obs):
    """``rotating`` with the tuples that the observation's encoding shows each environment as its only extra."""
    batches = obs.encoding.batches if hasattr(obs.encoding, "batches") else (obs.encoding,)
    tuples = sum(column(batch, "relation_counts").sum().to(torch.int64) for batch in batches)
    return rotating(env, obs)[0], {"tuples": tuples.expand(env.num_envs)}


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("over", ["table", "suite", "expansion"])
def test_the_sizes_of_a_rollout_report_the_observations_that_did_not_fit(gripper, suite, over, dev):
    """A policy reads zeros instead of an observation past the capacities, and with ``record_obs=False`` only
    ``obs_sizes`` tells: the needed sizes with the overflow flag (an expansion that does not fit: the flag alone)."""
    source = suite if over == "suite" else gripper
    encoder = [encoding.FlatRelationEncoder(t) for t in (suite.tables if over == "suite" else (gripper,))]
    options = dict(seed=3, max_steps=4, observation=encoder, obs_actions=over == "expansion")

    def run(device, record_obs, **caps):
        env = rt.BatchedEnv(source, N, device=device, obs_capacities=dict(CAPS, **caps), **options)
        args = dict(record_obs=record_obs, bootstrap=lambda env, obs: counting(env, obs)[1])
        out = env.rollout(K, counting, **args) if device.type == "cpu" else env.capture(K, counting, **args).replay()
        env.check_errors()  # an overflow is no error of the environments
        sizes = out.obs_sizes if over == "suite" else (out.obs_sizes,)
        return out, torch.stack(sizes), torch.cat((out.extras["tuples"][:, 0], out.bootstrap["tuples"][:1]))

    _, roomy, seen = run(device_of(dev), False)
    assert roomy.dtype == torch.int64 and roomy.shape == (len(encoder), K + 1, 6)
    assert not roomy[..., 5].any() and torch.equal(roomy[..., 1].sum(0), seen)
    name, at = ("entities", 0) if over == "expansion" else ("args", 2)
    limit = int(roomy[..., at].sort().values.flatten()[K // 2])
    fits = roomy[..., at] <= limit
    assert fits.any() and not fits.all()
    out, sizes, seen = run(device_of(dev), False, **{name: limit})
    assert out.obs is None and torch.equal(sizes[..., 5], (~fits).long())
    assert torch.equal(seen, torch.where(fits, roomy[..., 1], 0).sum(0))
    if over != "expansion":
        assert torch.equal(sizes[..., :5], roomy[..., :5])  # what the capacities would have to be
    assert torch.equal(run(device_of(dev), True, **{name: limit})[1], sizes)
    if dev == "cuda":
        assert torch.equal(run(torch.device("cpu"), False, **{name: limit})[1], sizes.cpu())


@pytest.mark.parametrize("dev", DEVICES)
def test_the_sizes_of_a_rollout_without_capacities_or_readers(gripper, dev):
    """Exact encodings have no size words, an observation that nothing reads is not encoded, and a numeric table adds
    its value count."""
    device = device_of(dev)
    encoder = encoding.FlatRelationEncoder(gripper)
    exact = rt.BatchedEnv(gripper, N, device=device, seed=1, observation=encoder)
    assert exact.rollout(2).obs_sizes is None and rt.BatchedEnv(gripper, N, device=device).rollout(2).obs_sizes is None
    env = rt.BatchedEnv(gripper, N, device=device, seed=1, observation=encoder, obs_capacities=CAPS)
    for args, encoded in ((dict(), [False] * 3), (dict(policy=rotating), [True, True, False]),
                          (dict(bootstrap=last_state), [False, False, True])):
        assert env.rollout(2, record_obs=False, **args).obs_sizes[:, 0].bool().tolist() == encoded
    counters = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-counters.txt"))
    env, twin = (rt.BatchedEnv(counters, N, device=device, seed=1, observation=encoding.FlatRelationEncoder(counters),
                               obs_capacities=dict(CAPS, numeric=1 << 12)) for _ in range(2))
    out = env.rollout(2)
    assert_equal(out, by_steps(twin, 2))
    assert out.obs_sizes.shape == (3, 7) and (out.obs_sizes[:, 6] > 0).all()


# ------------------------------------------------------------------------------------------------ building a capture


def test_building_a_capture_changes_nothing(make):
    """The warm-up calls the policy, which writes environment tensors, the external input's arrays and draws random
    numbers: all of it is put back, so a capture replays what the rollout gives from the same state."""
    device = gpu_device()
    (a, produce, _), (b, other, _) = make("history", device, 2)
    a.rollout(3, produce)
    b.rollout(3, other)

    def noisy(policy):
        def act(env, obs):
            action, extras = policy(env, obs)
            env.draws.add_(2)
            env.reset_counts.add_(1)
            noise = torch.rand(N, device=device)
            action = torch.where(noise < 0.5, action, torch.randint(0, 3, (N,), device=device))
            return action, {**extras, "noise": noise}

        return act

    torch.cuda.manual_seed(5)
    held, random = state_of(a), torch.cuda.get_rng_state(device)
    graph = a.capture(K, noisy(produce), final=True, bootstrap=last_state)
    assert_equal(state_of(a), held)
    assert torch.equal(torch.cuda.get_rng_state(device), random)
    outs = [leaves(graph.replay()) for _ in range(2)]
    torch.cuda.manual_seed(5)
    for out in outs:
        assert_equal(out, leaves(b.rollout(K, noisy(other), final=True, bootstrap=last_state)))
    assert_equal(state_of(a), state_of(b))
    with pytest.raises(ValueError, match="bootstrap must return a tensor"):  # after two calls of the policy
        a.capture(K, noisy(produce), bootstrap=lambda env, obs: None)
    assert_equal(state_of(a), state_of(b))


def test_a_capture_with_visited_tables_and_goals_changes_nothing(gripper):
    encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
    env = rt.BatchedEnv(gripper, N, device=gpu_device(), seed=1, goals=True, track_visited=True, max_steps=4,
                        observation=encoder, obs_actions=True, obs_capacities=dict(CAPS, targets=1 << 11))
    env.rollout(6)
    held = state_of(env)

    def clearing(env, obs):
        env.clear_visited()
        env.reset(obs.at_goal | (env.steps > 1))
        return env.random_actions()

    env.capture(2, clearing)
    assert_equal(state_of(env), held)


def test_building_a_capture_puts_back_an_external_row_that_the_environments_share(table):  # noqa: F811
    """The external arrays repeat one row over the environments (Tensor.expand), and the policy writes that row."""
    device = gpu_device()

    def make():
        spec, providers = definition(external=True)
        count, objects = (torch.ones(1, dtype=torch.int32, device=device),
                          torch.zeros((1, 3, 1), dtype=torch.int32, device=device))
        providers[spec.input["candidates"]] = rl.ExternalInput((count.expand(N), objects.expand(N, 3, 1)))

        def policy(env, obs):
            count.add_(1).remainder_(4)
            objects[0, 1] += 1
            objects.remainder_(2)
            return rotating(env, obs)[0], {"candidates": obs.inputs["candidates"][0].clone()}

        return rt.BatchedEnv(table, N, device=device, seed=4, obs_inputs=providers), policy

    (env, policy), (twin, other) = make(), make()
    held = state_of(env)
    graph = env.capture(3, policy)
    assert_equal(state_of(env), held)
    for _ in range(2):
        out = graph.replay()
        assert_equal(out, twin.rollout(3, other))
        assert_equal(state_of(env), state_of(twin))
        assert out.extras["candidates"].unique().numel() == 3  # the row changed in every step


def test_a_graph_keeps_python_values_and_reads_tensors(gripper):
    """A policy's Python value is the capture's in every replay; the one in a device tensor is read by each replay."""
    device = gpu_device()
    env = rt.BatchedEnv(gripper, N, device=device, seed=1)

    class Schedule:
        frozen, live = 0.25, torch.full((), 0.25, device=device)

        def __call__(self, env, obs):
            ones = torch.ones(N, device=device)
            return env.random_actions(), {"frozen": ones * self.frozen, "live": ones * self.live}

    policy = Schedule()
    graph = env.capture(2, policy)
    policy.frozen = 0.5
    policy.live.fill_(0.5)
    out = graph.replay()
    assert (out.extras["frozen"] == 0.25).all() and (out.extras["live"] == 0.5).all()
    assert (env.rollout(2, policy).extras["frozen"] == 0.5).all()


# ------------------------------------------------------------------------------------------------ rows and devices


@pytest.mark.parametrize("steps", [1, K])
@pytest.mark.parametrize("dev", DEVICES)
def test_observed_rows(make, steps, dev):
    """Every index picks the rows it picks of all K * N, also from the providers' arrays."""
    ((env, policy, _),) = make("history", device_of(dev))
    out = env.rollout(steps, policy)
    seen, rows = out.observed(), torch.arange(steps * N, device=env.device)
    picks = [rows.flip(0), torch.tensor([0, -1, N - 1, -N, -steps * N, 0], device=env.device), rows[:0], rows[::3] * 1,
             torch.stack((rows[:4], rows[-4:])), rows[-1], slice(None), slice(N // 2, None, 5), slice(-3, None),
             slice(4, 2)]
    for pick in picks:
        def take(value):
            if isinstance(value, torch.Tensor):
                return value[pick]
            return {k: take(v) for k, v in value.items()} if isinstance(value, dict) else [take(v) for v in value]

        part = out.observed(pick)
        assert part.states.shape[-1] == env.row_words
        for got, want in ((part[:6], seen[:6]), (part.inputs, seen.inputs)):
            assert_equal(got, take({k: v._asdict() if hasattr(v, "_asdict") else v for k, v in want.items()}
                                   if isinstance(want, dict) else want))
    if dev == "cpu":  # a device reports an index past the rows by an assertion in its kernel
        for bad in (steps * N, -steps * N - 1):
            with pytest.raises(IndexError):
                out.observed(torch.tensor([bad]))
    for bad in (torch.ones(steps * N, dtype=torch.bool, device=env.device), torch.zeros(2, device=env.device)):
        with pytest.raises(ValueError, match="mymyr: observed: rows must be int64 row numbers or a slice, not a torch"):
            out.observed(bad)


@pytest.mark.needs_gil
@pytest.mark.parametrize("case", ["states", "history"])
@pytest.mark.parametrize("rows", [torch.arange(8) * 3, slice(0, 24, 3)], ids=["tensor", "slice"])
def test_a_minibatch_costs_its_rows_whatever_the_length_of_the_rollout(make, case, rows):
    from torch.utils._python_dispatch import TorchDispatchMode

    ((env, policy, _),) = make(case, torch.device("cpu"))

    class Written(TorchDispatchMode):
        """The bytes of the tensors that the operations make (views have their argument's storage)."""

        bytes = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            given = {x.untyped_storage().data_ptr() for x in args if isinstance(x, torch.Tensor)}
            if isinstance(result, torch.Tensor) and result.untyped_storage().data_ptr() not in given:
                self.bytes += result.nbytes
            return result

    written = []
    for steps in (2, 64):
        out = env.rollout(steps, policy)
        with Written() as made:
            out.observed(rows)
        written.append(made.bytes)
    assert written[0] == written[1] > 0


def test_a_cpu_device_with_an_index(make):
    """``cpu:0`` is the device ``cpu``, as its tensors report it: a policy's outputs and an external input fit."""
    device = torch.device("cpu", 0)
    ((a, policy, _),), ((b, other, _),) = make("history", device), make("history", torch.device("cpu"))
    assert a.device == a.states.device == torch.device("cpu")
    assert_equal(a.rollout(K, policy, final=True), b.rollout(K, other, final=True))


@pytest.mark.parametrize("dev", DEVICES)
def test_no_environments(gripper, dev):
    """Rollouts and captures of zero environments, whose visited tables and expansions are empty."""
    encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
    env = rt.BatchedEnv(gripper, 0, device=device_of(dev), max_steps=3, observation=encoder, obs_actions=True,
                        track_visited=True, obs_capacities=dict(CAPS, targets=1 << 11))
    outs = [env.rollout(2, rotating, final=True)]
    if dev == "cuda":
        outs.append(env.capture(2, rotating, final=True).replay())
    for out in outs:
        assert out.reward.shape == out.action.shape == (2, 0) and out.observed().states.shape == (0, env.row_words)
        assert out.observed(torch.zeros(0, dtype=torch.int64, device=env.device)).states.shape == (0, env.row_words)
        assert [x.shape for x in out.action_visited] == [(1 << 11,)] * 2
        assert not torch.stack(out.action_visited).any() and not out.obs_sizes.any()
        assert_equal(out, outs[0])
    padding = torch.full((3,), -1, dtype=torch.int32, device=env.device)
    assert not rt._ops.visited_mask(env.visited, env.visited_count, padding.long(), padding).any()


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("actions", [False, True])
def test_a_suite_without_environments(suite, actions, dev):
    encoders = [encoding.FlatRelationEncoder(t) for t in suite.tables]
    env = rt.BatchedEnv(suite, 0, device=device_of(dev), max_steps=3, observation=encoders, obs_actions=actions,
                        obs_capacities=CAPS)
    outs = [env.rollout(2, rotating, final=True)]
    if dev == "cuda":
        outs.append(env.capture(2, rotating, final=True).replay())
    for out in outs:
        assert [batch.num_graphs for obs in (out.initial.encoding, *out.obs, *out.final_obs) for batch in obs.batches] \
            == [0] * 10
        assert [x.shape for x in out.obs_sizes] == [(3, 6)] * 2 and not torch.stack(out.obs_sizes).any()
        assert_equal(out, outs[0])


# ------------------------------------------------------------------------------------------------ synchronization


@pytest.mark.parametrize("case", ["relations", "actions", "history", "labels", "suite"])
def test_rollouts_and_replays_never_wait(make, case):
    from test_encoding_device_transitions import returns_before_the_device

    device = gpu_device()
    ((env, policy, bootstrap),) = make(case, device)
    rows = torch.tensor([0, N, -1], device=device)
    graph = env.capture(2, policy, final=True, bootstrap=bootstrap)
    env.rollout(2, policy, final=True, bootstrap=bootstrap)
    graph.replay()
    torch.cuda.synchronize(device)
    with no_host_waits():
        env.rollout(2, policy, final=True, bootstrap=bootstrap)
        graph.replay().observed()
        graph.result.observed(rows)
        graph.result.observed(slice(3, N))
    for call in (graph.replay, lambda: env.rollout(1, policy, bootstrap=bootstrap), graph.result.observed,
                 lambda: graph.result.observed(rows)):
        early, _ = returns_before_the_device(call)
        assert early


# ------------------------------------------------------------------------------------------------ refusals


def changing(first, then):
    """A policy whose extras are ``first(env)`` in its first call and ``then(env)`` afterwards."""
    calls = []

    def policy(env, obs):
        calls.append(None)
        return torch.zeros(N, dtype=torch.int64, device=env.device), (first if len(calls) == 1 else then)(env)

    return policy


def zeros(*shape, dtype=torch.float32):
    return lambda env: {"value": torch.zeros(shape, dtype=dtype, device=env.device)}


def action(*shape, dtype=torch.int64):
    return lambda env, obs: torch.zeros(shape, dtype=dtype, device=env.device)


def label(schema, binding):
    return lambda env, obs: (torch.zeros(schema, dtype=torch.int32, device=env.device),
                             torch.zeros(binding[0], dtype=binding[1], device=env.device))


REFUSED = {
    "dtype": ({}, lambda: action(N, dtype=torch.int32), r"the policy's action must be a torch.int64 tensor of shape "
                                                        r"\[12\] on .*, not a torch.int32 tensor of shape \[12\]"),
    "shape": ({}, lambda: action(N, 1), r"the policy's action must be .*, not a torch.int64 tensor of shape \[12, 1\]"),
    "none": ({}, lambda: lambda env, obs: None, "the policy's action must be .*, not None"),
    "pair": ({}, lambda: lambda env, obs: (env.draws, env.draws), "the policy returns its action, or .*extras"),
    "extra": ({}, lambda: lambda env, obs: (env.draws.clone(), {"value": 1.5}),
              "the policy's extra 'value' .*not float"),
    "rows": ({}, lambda: changing(zeros(N + 1), zeros(N + 1)), r"the policy's extra 'value' must be a tensor of shape "
                                                              r"\[12, ...\]"),
    "scalar": ({}, lambda: changing(zeros(), zeros()), r"the policy's extra 'value' .*of shape \[\]"),
    "changed shape": ({}, lambda: changing(zeros(N), zeros(N, 2)),
                      r"extras must keep their keys, shapes and dtypes: .*\[12\].*then .*\[12, 2\]"),
    "changed dtype": ({}, lambda: changing(zeros(N), zeros(N, dtype=torch.float64)), "extras must keep .*float64"),
    "changed keys": ({}, lambda: changing(zeros(N), lambda env: {}), "extras must keep .*then {}"),
    "schema alone": (dict(actions="label"), lambda: action(N, dtype=torch.int32), "a label mode policy returns "),
    "binding dtype": (dict(actions="label"), lambda: label(N, ((N, 4), torch.int64)), r"the policy's binding must be a "
                                                                                     r"torch.int32 .*\[12, L\]"),
    "binding columns": (dict(actions="label"), lambda: label(N, ((N, 1), torch.int32)), "at least the 3 columns"),
}


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", REFUSED)
def test_refused_policy_outputs(gripper, name, dev):
    options, policy, message = REFUSED[name]
    env = rt.BatchedEnv(gripper, N, device=device_of(dev), seed=1, **options)
    with pytest.raises(ValueError, match=f"mymyr: rollout: .*{message}"):
        env.rollout(K, policy())
    if dev == "cuda":
        held = state_of(env)
        with pytest.raises(ValueError, match=f"mymyr: capture: .*{message}"):
            env.capture(K, policy())
        assert_equal(state_of(env), held)


def test_label_bindings_keep_their_columns(gripper):
    env = rt.BatchedEnv(gripper, N, seed=1, actions="label")
    widths = iter((3, 3, 4))
    with pytest.raises(ValueError, match="binding must keep its columns: 3 at the first call, then 4"):
        env.rollout(K, lambda env, obs: label(N, ((N, next(widths)), torch.int32))(env, obs))


@pytest.mark.parametrize("dev", DEVICES)
def test_refused_arguments(gripper, dev):
    env = rt.BatchedEnv(gripper, N, device=device_of(dev), seed=1)
    labels = rt.BatchedEnv(gripper, N, device=device_of(dev), seed=1, actions="label")
    for what in ("rollout", "capture")[: 1 + (dev == "cuda")]:
        with pytest.raises(ValueError, match=f"mymyr: {what}: steps must be positive, not 0"):
            getattr(env, what)(0)
        with pytest.raises(ValueError, match=f"mymyr: {what}: label mode has no random policy"):
            getattr(labels, what)(2)
        with pytest.raises(ValueError, match=f"mymyr: {what}: bootstrap must return a tensor.*not float"):
            getattr(env, what)(2, bootstrap=lambda env, obs: 0.5)


def test_a_failed_capture_step_leaves_a_usable_environment(gripper):
    """A policy that changes its extras only after the warm-up fails while the graph is recorded."""
    device = gpu_device()
    a, b = (rt.BatchedEnv(gripper, N, device=device, seed=1) for _ in range(2))
    calls = []

    def late(env, obs):
        calls.append(None)
        return env.random_actions(), {"x": torch.zeros((N, 1 + (len(calls) > 3)), device=device)}

    with pytest.raises(ValueError, match="mymyr: capture: the policy's extras must keep"):
        a.capture(K, late)
    assert_equal(state_of(a), state_of(b))
    assert_equal(a.capture(K, rotating).replay(), b.rollout(K, rotating))
