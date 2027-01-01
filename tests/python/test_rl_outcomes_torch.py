"""rl.outcomes and rl.outcome_mean on torch tensors, on the CPU and on a CUDA device: the same as in NumPy, eager,
compiled and captured; gradients."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import cuda_graph, no_host_waits  # noqa: E402
from outcome_cases import batch, det, expected, mymyr, rl, space, values_of  # noqa: E402
from test_rl_visited import gpu_device  # noqa: E402

from mymyr import datasets  # noqa: E402

import mymyr.rl.torch as rlt  # noqa: E402

DEVICES = ["cpu", "cuda"]


def on(device):
    return gpu_device() if device == "cuda" else torch.device("cpu")


def tensors(device, rows, ids):
    return torch.from_numpy(rows.view(np.int64)).to(device), torch.from_numpy(ids).to(device)


def check(o, q, want, total):
    """The first `total` rows of `o` and `q` are those of NumPy, the further ones padding."""
    x, theirs, mean = want
    np.testing.assert_array_equal(o.action_row.cpu().numpy()[:total], theirs.action_row[:total])
    np.testing.assert_array_equal(o.probability.cpu().numpy()[:total], theirs.probability[:total])
    np.testing.assert_array_equal(o.is_action.cpu().numpy()[:total], theirs.is_action[:total])
    np.testing.assert_allclose(q.detach().cpu().numpy()[:total], mean[:total], rtol=1e-6)
    assert (o.action_row.cpu()[total:] == -1).all() and (o.probability.cpu()[total:] == 0).all()
    assert (q.cpu()[total:] == -torch.inf).all()


def value_of(successors):
    """values_of in torch, for the rows of any expansion."""
    mixed = successors.sum(dim=1) * -7046029254386353131  # 0x9E3779B97F4A7C15 as int64
    return ((mixed >> 44) & (2**20 - 1)).float() / 2**20


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["table", "suite"])
def test_equal_to_numpy(device, kind):
    device = on(device)
    table, rows, ids = batch(kind)
    want = expected(table, rows, ids)
    states, task_ids = tensors(device, rows, ids)
    x = rl.expand(table, states, task_ids)
    o = rl.outcomes(table, x, task_ids)
    assert o.probability.dtype == torch.float64 and o.action_row.device == states.device
    q = rl.outcome_mean(value_of(x.succ), o)
    assert q.dtype == torch.float32
    check(o, q, want, len(want[0].parent))


@pytest.mark.parametrize("device", DEVICES)
def test_a_capacity_below_the_successors(device):
    device = on(device)
    table, rows, ids = batch("table")
    total = len(expected(table, rows, ids)[0].parent)
    want = expected(table, rows, ids, capacity=total // 2)
    states, task_ids = tensors(device, rows, ids)
    succ, parent, schema, binding, _, offsets, *_ = rlt.expand_flat(rlt.register(table), states, task_ids, total // 2)
    o = rl.OutcomeRows(*rlt.outcomes(rlt.register(table), parent, schema, binding, offsets, task_ids))
    assert o.probability.isnan().any()
    q = rl.outcome_mean(value_of(succ), o)
    np.testing.assert_array_equal(o.probability.cpu().numpy(), want[1].probability)
    np.testing.assert_array_equal(q.cpu().numpy(), want[2])


@pytest.mark.parametrize("device", DEVICES)
def test_gradients(device):
    device = on(device)
    task = det("tires")
    x = rl.expand(task, torch.from_numpy(np.array(space("tires").arrays()["state_words"])[:20].view(np.int64)).to(device))
    o = rl.outcomes(task, x)
    value = torch.linspace(0, 1, len(x.parent), dtype=torch.float32, device=device, requires_grad=True)
    q = rl.outcome_mean(value, o)
    q[o.is_action].sum().backward()
    np.testing.assert_allclose(value.grad.cpu().numpy(), o.probability.cpu().numpy(), rtol=1e-6)


@pytest.mark.torch_compile
@pytest.mark.needs_gil
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["table", "suite"])
def test_torch_compile_without_graph_breaks(device, kind):
    device = on(device)
    table, rows, ids = batch(kind)
    want = expected(table, rows, ids)
    total = len(want[0].parent)
    handle = rlt.register(table)
    states, task_ids = tensors(device, rows, ids)

    def step(states, task_ids):
        succ, parent, schema, binding, _, offsets, *_ = rlt.expand_flat(handle, states, task_ids, total + 7)
        o = rl.outcomes(table, _Rows(parent, schema, binding, offsets), task_ids)
        q = rl.outcome_mean(value_of(succ), o)
        return (*o, q, rl.segment_argmax(q, offsets))

    try:
        compiled = torch.compile(step, backend="aot_eager", fullgraph=True)(states, task_ids)
    finally:
        torch.compiler.reset()
    check(rl.OutcomeRows(*compiled[:3]), compiled[3], want, total)
    torch.testing.assert_close(compiled[4], step(states, task_ids)[4])


class _Rows:
    def __init__(self, parent, schema, binding, offsets):
        self.parent, self.schema, self.binding, self.offsets = parent, schema, binding, offsets


def test_captured_steps_replay_with_new_contents():
    device = gpu_device()
    table, rows, ids = batch("table")
    handle = rlt.register(table)
    capacity = 4000
    states, task_ids = tensors(device, rows, ids)
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))

    def step():
        succ, parent, schema, binding, _, offsets, *_ = rlt.expand_flat(handle, states, task_ids, capacity)
        o = rl.OutcomeRows(*rlt.outcomes(handle, parent, schema, binding, offsets, task_ids))
        return o, rl.outcome_mean(value_of(succ), o)

    with torch.cuda.stream(stream):
        step()  # the uploads
        graph = torch.cuda.CUDAGraph()
        with no_host_waits():
            with cuda_graph(graph, stream=stream):
                o, q = step()
    for seed in (0, 1):
        chosen = np.random.default_rng(seed).permutation(len(rows))
        with torch.cuda.stream(stream):
            states.copy_(torch.from_numpy(rows[chosen].view(np.int64)).to(device))
            with no_host_waits():
                graph.replay()
        stream.synchronize()
        want = expected(table, rows[chosen], ids)
        check(o, q, want, len(want[0].parent))


def test_eager_calls_wait_for_nothing():
    device = gpu_device()
    table, rows, ids = batch("suite")
    states, task_ids = tensors(device, rows, ids)
    x = rl.expand(table, states, task_ids)
    rl.outcomes(table, x, task_ids)  # the upload
    with no_host_waits():
        o = rl.outcomes(table, x, task_ids)
        q = rl.outcome_mean(value_of(x.succ), o)
    check(o, q, expected(table, rows, ids), len(x.parent))


def test_improved_policies_from_expected_values():
    task = det("courier")
    states = torch.from_numpy(np.array(space("courier").arrays()["state_words"])[:30].view(np.int64))
    x = rl.expand(task, states, goal=True)
    o = rl.outcomes(task, x)
    q = rl.outcome_mean(torch.where(x.goal, 1.0, 0.9 * value_of(x.succ)), o)
    # a logit of -inf in the rows of the further outcomes: the policy is one over the actions
    logits = torch.where(o.is_action, 0.0, -torch.inf)
    target = rl.segment_improve(logits, torch.where(o.is_action, q, 0.0), x.offsets)
    assert (target[~o.is_action] == -torch.inf).all()
    torch.testing.assert_close(rl.segment_logsumexp(target, x.offsets), torch.zeros(len(states)), atol=1e-5, rtol=0)


def test_action_values_of_a_device_space():
    gpu_device()
    for name in ("tires", "relay"):
        on_device = datasets.state_space(det(name), device=0, remove_if_unsolvable=False)
        got, want = datasets.action_values(on_device, discount=0.9), datasets.action_values(space(name), discount=0.9)
        np.testing.assert_array_equal(got.state, want.state)
        np.testing.assert_array_equal(got.action, want.action)


@pytest.mark.torch_compile
@pytest.mark.needs_gil
@pytest.mark.parametrize("device", DEVICES)
def test_compiled_steps_serve_batches_of_any_size(device):
    """Without a capacity the number of successors is a dynamic size of the trace."""
    device = on(device)
    table = rl.TaskTable([det("tires")])
    handle = rlt.register(table)
    states = torch.from_numpy(np.array(space("tires").arrays()["state_words"])[:20].view(np.int64)).to(device)

    def step(states):
        succ, parent, schema, binding, _, offsets, *_ = rlt.expand_flat(handle, states, None)
        o = rl.OutcomeRows(*rlt.outcomes(handle, parent, schema, binding, offsets))
        return rl.outcome_mean(value_of(succ), o)

    try:
        compiled = torch.compile(step, backend="aot_eager", fullgraph=True, dynamic=True)
        for n in (5, 9, 20, 0):
            torch.testing.assert_close(compiled(states[:n]), step(states[:n]), rtol=0, atol=0)
    finally:
        torch.compiler.reset()



@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["arms", "relay"])
def test_witness_pruned_expansions_are_complete(device, name):
    device = on(device)
    task = det(name)
    rows = np.array(space(name).arrays()["state_words"])[:100]
    want = rl.expand(task, rows, witness_pruning=True)
    theirs = rl.outcomes(task, want)
    states = torch.from_numpy(rows.view(np.int64)).to(device)
    handle = rlt.register(rl.TaskTable([task]))
    flat = rlt.expand_flat(handle, states, None, len(want.parent), witness_pruning=True)
    forms = (rl.outcomes(task, rl.expand(task, states, witness_pruning=True)),
             rl.OutcomeRows(*rlt.outcomes(handle, flat[1], flat[2], flat[3], flat[5])))
    for o in forms:
        assert not o.probability.isnan().any()
        np.testing.assert_array_equal(o.action_row.cpu().numpy(), theirs.action_row)
        np.testing.assert_array_equal(o.probability.cpu().numpy(), theirs.probability)
