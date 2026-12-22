"""Fake tensors given to the functions that read arrays. A fake tensor is what torch.compile and torch.export trace with:
it has a shape, a dtype and a device, but no memory (its data pointer is null, that of a slice a small offset). Each
function raises TypeError before it reads one; a fake tensor without elements is an empty array like any other. A CUDA
fake is refused the same way (GPU).

    env CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python -m pytest tests/python/test_fake_tensors.py
"""

from types import SimpleNamespace

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl, search
from conftest import text_task
from test_rl_table import gpu_device

torch = pytest.importorskip("torch")

MESSAGE = "elements but no memory"
N = 6


def words(array):
    return torch.from_numpy(np.asarray(array).view(np.int64).copy())


@pytest.fixture(scope="module")
def case():
    task = text_task("gripper__prob05")
    table = rl.TaskTable([task])
    spec = encoding.EncodingSpec()
    previous = spec.input.state_words("previous")
    at = previous.facts("at", arity=2)
    spec.relation("before", each=at, slots=at.objects)
    goals = [words(m) for m in rl.goal_masks(task, np.zeros(1, np.int32))]
    return SimpleNamespace(
        task=task, table=table, rows=words(task.encode([task.initial_state] * N)), pos=goals[0], neg=goals[1],
        ids=torch.zeros(N, dtype=torch.int32), encoder=encoding.FlatRelationEncoder(task),
        custom=encoding.FlatRelationEncoder(task, spec=spec),
        pool=rl.CpuEnvPool(table, N, threads=1, sampler=None, autoreset=False))


def whole(x):
    from torch._subclasses.fake_tensor import FakeTensorMode

    return FakeTensorMode().from_tensor(x)


def sliced(x):
    """The rows of a larger fake tensor: its data pointer is the offset of the rows, not null."""
    fake = whole(torch.cat([x, x]))
    with fake.fake_mode:
        return fake[x.shape[0]:]


def functional(x):
    """A wrapper of torch.func's functionalization: a plain torch.Tensor without memory of its own."""
    return torch._to_functional_tensor(x)


# Each reads one array through `f`, which makes it a tensor without memory: (c, f) -> the result.
CALLS = {
    "goal_test": lambda c, f: rl.goal_test(f(c.rows), c.pos, c.neg),
    "goal_test masks": lambda c, f: rl.goal_test(c.rows, f(c.pos), c.neg),
    "goal_count": lambda c, f: rl.goal_count(f(c.rows), c.pos, c.neg),
    "is_goal": lambda c, f: rl.is_goal(c.table, f(c.rows)),
    "is_goal task_ids": lambda c, f: rl.is_goal(c.table, c.rows, f(c.ids)),
    "numeric_values": lambda c, f: rl.numeric_values(c.table, f(c.rows)),
    "expand": lambda c, f: rl.expand(c.table, f(c.rows)),
    "expand task_ids": lambda c, f: rl.expand(c.table, c.rows, f(c.ids)),
    "expand_into succ": lambda c, f: rl.expand_into(
        c.table, c.rows, succ=f(torch.zeros((400, c.rows.shape[1]), dtype=torch.int64))),
    "applicable_schemas": lambda c, f: rl.applicable_schemas(c.table, f(c.rows)),
    "applicable_objects": lambda c, f: rl.applicable_objects(c.table, f(c.rows), c.ids,
                                                             torch.zeros((N, 0), dtype=torch.int32), 0),
    "is_applicable": lambda c, f: rl.is_applicable(c.table, c.rows, c.ids, f(torch.zeros((N, 3), dtype=torch.int32))),
    "rl.decode": lambda c, f: rl.decode(c.table, f(c.rows)),
    "Task.decode": lambda c, f: c.task.decode(f(c.rows)),
    "hash_rows": lambda c, f: mymyr.hash_rows(f(c.rows)),
    "horizon": lambda c, f: encoding.horizon(c.task, f(c.rows)),
    "encode": lambda c, f: c.encoder.encode(f(c.rows)),
    "encode task_ids": lambda c, f: c.encoder.encode(c.rows, f(c.ids)),
    "encode goals": lambda c, f: c.encoder.encode(c.rows, goals=(c.pos, f(c.neg))),
    "encode inputs": lambda c, f: c.custom.encode(c.rows, inputs={"previous": f(c.rows)}),
    "literal_slots": lambda c, f: encoding.literal_slots(c.table, f(c.ids), torch.zeros((N, 2), dtype=torch.int32)),
    "stream": lambda c, f: c.encoder.stream().append(f(c.rows)),
    "schema_masks": lambda c, f: rl.schema_masks(
        SimpleNamespace(offsets=torch.arange(N + 1, dtype=torch.int32), parent=c.ids, schema=f(c.ids), binding=None),
        num_schemas=3),
    "CpuEnvPool.step": lambda c, f: c.pool.step(f(c.ids)),
    "Python heuristic": lambda c, f: search.astar(
        c.task, heuristic=SimpleNamespace(evaluate_batch=lambda batch: f(torch.zeros(len(batch))))),
}


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("make", [whole, sliced, functional], ids=lambda f: f.__name__)
def test_a_tensor_without_memory_is_refused(case, make, call):
    with pytest.raises(TypeError, match=MESSAGE):
        CALLS[call](case, make)


@pytest.mark.parametrize("make", [whole, functional], ids=lambda f: f.__name__)
def test_without_elements_it_is_an_empty_array(case, make):
    c = case
    none = make(c.rows[:0])
    no_ids = make(c.ids[:0])
    assert rl.goal_test(none, c.pos, c.neg).shape == rl.goal_count(none, c.pos, c.neg).shape == (0,)
    assert rl.is_goal(c.table, none, no_ids).shape == (0,)
    assert rl.numeric_values(c.table, none).shape == (0, 0)
    assert rl.expand(c.table, none, no_ids).total == 0
    assert rl.applicable_schemas(c.table, none).shape == (0, 3)
    assert c.task.decode(none) == []
    assert c.encoder.encode(none, no_ids, goals=(none, none)).num_graphs == 0
    assert c.custom.encode(none, inputs={"previous": none}).num_graphs == 0


# Each reads one CUDA array through `whole`: (c, f, device rows, device ids) -> the result.
CUDA_CALLS = {
    "expand": lambda c, f, rows, ids: rl.expand(c.table, f(rows)),
    "expand task_ids": lambda c, f, rows, ids: rl.expand(c.table, rows, f(ids)),
    "applicable_schemas": lambda c, f, rows, ids: rl.applicable_schemas(c.table, f(rows)),
    "encode": lambda c, f, rows, ids: c.encoder.encode(f(rows)),
    "encode task_ids": lambda c, f, rows, ids: c.encoder.encode(rows, f(ids)),
    "encode goals": lambda c, f, rows, ids: c.encoder.encode(rows, goals=(rows[:1], f(rows[:1]))),
    "encode transitions": lambda c, f, rows, ids: encoding.FlatTransitionEncoder(c.task).encode(f(rows)),
    "suite": lambda c, f, rows, ids: encoding.SuiteEncoder(c.table).encode(f(rows), ids),
    "suite task_ids": lambda c, f, rows, ids: encoding.SuiteEncoder(c.table).encode(rows, f(ids)),
    "encode inputs": lambda c, f, rows, ids: c.custom.encode(rows, inputs={"previous": f(rows)}),
    "horizon": lambda c, f, rows, ids: encoding.horizon(c.task, f(rows)),
    "literal_slots": lambda c, f, rows, ids: encoding.literal_slots(
        c.encoder, f(ids), torch.zeros((N, 2), dtype=torch.int32, device=ids.device)),
}


@pytest.mark.parametrize("call", CUDA_CALLS)
def test_a_cuda_tensor_without_memory_is_refused(case, call):
    device = gpu_device()
    with pytest.raises(TypeError, match=MESSAGE):
        CUDA_CALLS[call](case, whole, case.rows.to(device), case.ids.to(device))
