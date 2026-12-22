"""mymyr.rl.torch: the input providers of BatchedEnv (``obs_inputs``) against the independent model of the
environment loop (test_rl_inputs.Oracle), on the CPU and, with a visible GPU, on the device, eagerly and captured
into CUDA graphs (a replay equals the eager steps byte for byte): invalid actions, legal self-loops, stuck and
absorbing states, terminal steps with autoreset, partial resets and refreshes with reassigned task ids, autoresets
into another domain, rings that wrap.

    env CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python -m pytest tests/python/test_rl_inputs_torch.py
"""

import numpy as np
import pytest

from mymyr import rl
from conftest import no_host_waits
from test_rl_inputs import Oracle, assert_same_batch, check, definition, suite, table  # noqa: F401
from test_rl_table import gpu_device

torch = pytest.importorskip("torch")
rt = pytest.importorskip("mymyr.rl.torch")


def device_of(name):
    return torch.device("cpu") if name == "cpu" else gpu_device()


def words_of(env, x):
    return x[:, : env.words].cpu().numpy().view(np.uint64).copy()  # a CPU tensor's numpy() shares its memory


def make(table, n, dev, capacity, seed, **options):
    spec, providers = definition(capacity=capacity)
    env = rt.BatchedEnv(table, n, device=device_of(dev), seed=seed, sampler=None, obs_inputs=providers,
                        task_ids=np.random.default_rng(seed).integers(0, len(table), n).astype(np.int32), **options)
    return env


def rollout(env, steps, capacity, seed, *, next_ids=None, partial=True):
    """Steps with random actions (invalid indices included), partial resets and refreshes with reassigned task ids,
    checking the providers' arrays of every observation (final ones too) against the Oracle."""
    n = env.num_envs
    instances = env.num_instances
    oracle = Oracle(n, capacity, env._autoreset)
    oracle.reset(range(n), words_of(env, env.states))
    check(oracle.snapshot(range(n)), env.observation().inputs, capacity)
    rng = np.random.default_rng(seed)
    seen = dict(moved=0, still=0, done=0, wrapped=0)
    initial = None
    for t in range(steps):
        if partial and t and t % 6 == 0:
            mask = torch.as_tensor(rng.random(n) < 0.3)
            ids = torch.as_tensor(rng.integers(0, instances, n).astype(np.int32))
            env.reset(mask, task_ids=ids)
            oracle.reset(np.flatnonzero(mask.numpy()).tolist(), words_of(env, env.states)[mask.numpy()])
        if partial and t and t % 9 == 0:  # the caller writes a row of another instance and refreshes
            if initial is None:
                probe = rt.BatchedEnv(env.table, instances, device=env.device, sampler=None,
                                      task_ids=np.arange(instances, dtype=np.int32))
                initial = probe.states.clone()
            row, other = int(rng.integers(0, n)), int(rng.integers(0, instances))
            changed = int(env.task_ids[row]) != other
            env.states[row] = initial[other]
            env.task_ids[row] = other
            env.refresh()
            if changed:
                oracle.reset([row], words_of(env, env.states)[row : row + 1])
        pre, pre_steps = words_of(env, env.states), env.steps.cpu().numpy().copy()
        actions = torch.as_tensor(rng.integers(-1, 6, n), device=env.device)
        nxt = None if next_ids is None else torch.as_tensor(next_ids(rng, n), device=env.device)
        r = env.step(actions, next_task_ids=nxt)
        schema = r.schema.cpu().numpy()
        done = (r.terminated | r.truncated).cpu().numpy()
        expected = oracle.step(list(range(n)), pre, pre_steps, schema, r.binding.cpu().numpy(), done,
                               words_of(env, env.states))
        check(expected, r.final_inputs, capacity)
        check(oracle.snapshot(range(n)), r.inputs, capacity)
        seen["moved"] += int((schema >= 0).sum())
        seen["still"] += int((schema < 0).sum())
        seen["done"] += int(done.sum())
        seen["wrapped"] += sum(e > capacity for e in oracle.executed)
    return seen


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_rollout_matches_the_oracle(table, dev):
    env = make(table, 12, dev, 3, seed=1, max_steps=7)
    seen = rollout(env, 50, 3, seed=1)
    assert all(seen.values()), seen


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_without_autoreset_absorbing_rows_keep_their_trace(table, dev):
    env = make(table, 8, dev, 4, seed=2, max_steps=6, autoreset=False, dead_end_terminal=True)
    seen = rollout(env, 30, 4, seed=2)
    assert seen["moved"] and seen["still"], seen


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_autoresets_into_another_domain(suite, dev):
    env = make(suite, 10, dev, 2, seed=3, max_steps=5)
    seen = rollout(env, 40, 2, seed=3, next_ids=lambda rng, n: rng.integers(0, len(suite), n).astype(np.int32))
    assert seen["done"] and seen["wrapped"], seen


def test_capture_equals_eager_steps(table):
    """A captured rollout of K steps, replayed, leaves the providers' buffers byte-equal to K eager steps from the
    same environments' state."""
    dev = gpu_device()
    n, K, capacity = 16, 5, 3
    eager = make(table, n, "cuda", capacity, seed=4, max_steps=4)
    captured = make(table, n, "cuda", capacity, seed=4, max_steps=4)
    policy = lambda env, obs: torch.remainder(env.draws, 5) - 1  # noqa: E731 (invalid -1 included)
    rollout = captured.capture(K, policy, final=True)
    buffers = lambda env: [t.clone() for t in env._inputs.tensors()]  # noqa: E731
    for _ in range(3):
        for _ in range(K):
            eager.step(policy(eager, None))
        with no_host_waits():
            rollout.replay()
        torch.cuda.synchronize(dev)
        for a, b in zip(buffers(eager), buffers(captured), strict=True):
            assert torch.equal(a, b)
        assert torch.equal(eager.states, captured.states)


def test_input_arrays_are_owned_or_borrowed(table):
    env = make(table, 4, "cpu", 2, seed=6)
    owned = env.observation().inputs
    borrowed = env.observation(copy=False).inputs
    assert borrowed["previous"] is env._inputs.previous
    assert owned["previous"] is not env._inputs.previous
    kept = sum(t[0].numel() * t.element_size() for t in env._inputs.tensors())
    assert env.input_bytes_per_env == kept > rl.bytes_per_env(env.input_attachments, env.words, env.label_width)
    assert [a.name for a in env.input_attachments] == ["previous", "trace"]


@pytest.mark.parametrize("form", ["tuple", "dict"])
def test_owned_inputs_copy_the_external_arrays(table, form):
    """``copy=True`` owns every array of the inputs, the external input's leaves too: a caller who writes its arrays
    in place for the next step leaves the returned inputs (and final inputs) as they were encoded, so that the stored
    observation encodes again to its batch. ``copy=False`` lends the caller's arrays."""
    from mymyr import encoding

    spec, providers = definition(external=True)
    count = torch.ones(4, dtype=torch.int32)
    objects = torch.zeros((4, 3, 1), dtype=torch.int32)
    value = (count, objects) if form == "tuple" else {"count": count, "objects": objects}
    providers[spec.input["candidates"]] = rl.ExternalInput(value)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    env = rt.BatchedEnv(table, 4, device=torch.device("cpu"), seed=6, sampler=None, max_steps=3, observation=encoder,
                        obs_inputs=providers, task_ids=np.zeros(4, np.int32))
    for t in range(4):
        r = env.step(copy=True)
        objects.fill_(t % 2)  # the caller's candidates of the next step, written in place
        count.fill_(1 + t % 3)
        for inputs, states, encoded in ((r.inputs, r.states, r.obs), (r.final_inputs, r.final_states, r.final_obs)):
            got = inputs["candidates"]
            got_count, got_objects = got if form == "tuple" else (got["count"], got["objects"])
            assert got_count is not count and got_objects is not objects
            assert got_count.tolist() == [1 + (t - 1) % 3 if t else 1] * 4
            again = encoder.encode(states[:, : env.words].numpy().view(np.uint64), r.task_ids.numpy(),
                                   inputs=rl._inputs.encoder_inputs(encoder, inputs))
            assert_same_batch(again, encoded)
    borrowed = env.step(copy=False).inputs["candidates"]
    assert (borrowed[0] if form == "tuple" else borrowed["count"]) is count


def test_refusals(table):
    spec, providers = definition()
    with pytest.raises(ValueError, match="another definition"):
        from mymyr import encoding

        rt.BatchedEnv(table, 2, observation=encoding.FlatRelationEncoder(table), obs_inputs=providers)
    candidates_spec, candidate_providers = definition(external=True)
    with pytest.raises(ValueError, match="needs its arrays"):
        candidate_providers[candidates_spec.input["candidates"]] = rl.ExternalInput()
        rt.BatchedEnv(table, 2, obs_inputs=candidate_providers)
    count = torch.zeros(3, dtype=torch.int32)
    with pytest.raises(ValueError, match="lead with the 2 environments"):
        candidate_providers[candidates_spec.input["candidates"]] = rl.ExternalInput((count,))
        rt.BatchedEnv(table, 2, obs_inputs=candidate_providers)


def test_cpu_observations_encode_the_providers_arrays(table):
    """A CPU BatchedEnv with an observation encoder of the providers' definition: every observation and every final
    observation equals the encoding of the same rows with the oracle's plain arrays of the window (oldest first), with
    rings that wrap past the definition's keep_last."""
    from mymyr import encoding
    from test_rl_inputs import assert_same_batch, explicit_inputs

    capacity, n = 3, 8
    spec, providers = definition(capacity=capacity)
    encoder = encoding.FlatRelationEncoder(table, spec=spec)
    # the instances whose initial states are not goals
    env = rt.BatchedEnv(table, n, device=torch.device("cpu"), seed=4, sampler=None, max_steps=8, observation=encoder,
                        obs_inputs=providers, task_ids=np.arange(n, dtype=np.int32) % 2)
    oracle = Oracle(n, capacity, True)
    oracle.reset(range(n), words_of(env, env.states))

    def explicit(snapshot, states, task_ids):
        return encoder.encode(states, task_ids, inputs=explicit_inputs(spec, snapshot, capacity, env.words))

    obs = env.observation()
    assert_same_batch(obs.encoding, explicit(oracle.snapshot(range(n)), obs.states, obs.task_ids))
    rng = np.random.default_rng(4)
    wrapped = items = 0
    for _ in range(40):
        pre, pre_steps = words_of(env, env.states), env.steps.numpy().copy()
        task_ids = env.task_ids.clone()
        r = env.step(torch.as_tensor(rng.integers(-1, 6, n)))
        done = (r.terminated | r.truncated).numpy()
        expected = oracle.step(list(range(n)), pre, pre_steps, r.schema.numpy(), r.binding.numpy(), done,
                               words_of(env, env.states))
        assert_same_batch(r.final_obs, explicit(expected, r.final_states, task_ids))
        assert_same_batch(r.obs, explicit(oracle.snapshot(range(n)), r.states, r.task_ids))
        wrapped += int((r.inputs["trace"].head > 0).sum())
        items += sum(len(graph["entity"]) for graph in r.obs.collection("step").decode())
    assert wrapped and items


def windows(inputs):
    """The providers' arrays on the host with each ring's live items in logical order (what an encoder reads)."""
    host = lambda t: t.cpu().numpy()  # noqa: E731
    trace = inputs["trace"]
    count, head = host(trace.count), host(trace.head)
    ring = rl.Trace(count, head, {})
    columns = dict(trace.fields, words=trace.words, schema=trace.schema, binding=trace.binding)
    live = {name: [row[:c] for row, c in zip(ring.logical(host(value)), count, strict=True)]
            for name, value in columns.items()}
    return host(inputs["previous"]), count, live


def assert_same_windows(a, b, where):
    (pa, ca, la), (pb, cb, lb) = windows(a), windows(b)
    np.testing.assert_array_equal(pa, pb, err_msg=where)
    np.testing.assert_array_equal(ca, cb, err_msg=where)
    for name in la:
        for x, y in zip(la[name], lb[name], strict=True):
            np.testing.assert_array_equal(x, y, err_msg=f"{where} {name}")


@pytest.mark.parametrize("copy", [True, False])
def test_device_providers_equal_the_cpu_ones(table, copy):
    """The providers of the device environment (updated by the step's kernel) and of the CPU environment (by its host
    loop): the same arrays of every observation and final observation over one rollout (partial resets, autoresets and
    wrapping rings)."""
    n, capacity = 16, 3
    envs = [make(table, n, dev, capacity, seed=5, max_steps=6) for dev in ("cpu", "cuda")]
    rng = np.random.default_rng(5)
    for t in range(40):
        if t and t % 7 == 0:
            mask = rng.random(n) < 0.3
            ids = rng.integers(0, len(table), n).astype(np.int32)
            for env in envs:
                env.reset(torch.as_tensor(mask, device=env.device), task_ids=torch.as_tensor(ids, device=env.device))
        actions = rng.integers(-1, 6, n)
        cpu = envs[0].step(torch.as_tensor(actions), copy=copy)
        on_device = torch.as_tensor(actions, device=envs[1].device)
        with no_host_waits():
            dev = envs[1].step(on_device, copy=copy)
        assert torch.equal(cpu.schema, dev.schema.cpu()) and torch.equal(cpu.states, dev.states.cpu())
        assert_same_windows(cpu.final_inputs, dev.final_inputs, f"final {t}")
        assert_same_windows(cpu.inputs, dev.inputs, f"step {t}")
    assert envs[1].input_bytes_per_env > rl.bytes_per_env(envs[1].input_attachments, envs[1].words,
                                                          envs[1].label_width)
