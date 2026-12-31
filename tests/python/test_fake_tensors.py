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
from mymyr import datasets, encoding, rl, search
from conftest import text_task
from mymyr.encoding import wl
from test_rl_table import gpu_device
from wl_support import tensors_of

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.needs_gil  # torch's fake tensors import torch._dynamo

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
    rows, ids = words(task.encode([task.initial_state] * N)), torch.zeros(N, dtype=torch.int32)
    encoder, actions = encoding.FlatRelationEncoder(task), rl.expand(table, rows)
    static = next(str(atom) for atom in task.formalism.static_init)
    return SimpleNamespace(
        task=task, table=table, previous=previous, rows=rows, pos=goals[0], neg=goals[1], ids=ids, encoder=encoder,
        custom=encoding.FlatRelationEncoder(task, spec=spec), suite=encoding.SuiteEncoder(table),
        custom_suite=encoding.SuiteEncoder(table, spec=spec), actions=actions, states=[task.initial_state] * N,
        batch=encoder.encode(rows, actions=actions), data=datasets.StateRows(rows, ids),
        targets=encoding.FlatRelationEncoder(task, targets=("action",)).encode(rows, actions=actions),
        goals=encoding.FlatRelationEncoder(task, targets=("goal",)).encode(rows),
        numpy_goals=encoding.FlatRelationEncoder(task, targets=("goal",)).encode(rows, framework="numpy"),
        numpy_targets=encoding.FlatRelationEncoder(task, targets=("action",)).encode(rows, actions=actions,
                                                                                     framework="numpy"),
        literals=torch.from_numpy(encoding.goal_masks(task, [[static]] * N, fixed="encode").constants),
        pool=rl.CpuEnvPool(table, N, threads=1, sampler=None, autoreset=False))


def row_goals(rows, constants, unsatisfiable=None):
    """Row goals without fluent literals, with their constant literals."""
    none = torch.zeros_like(rows)
    return encoding.GoalMasks(none, none, None, None, unsatisfiable, constants=constants)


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


def action_ids(c):
    """An action entity of each graph of the batch."""
    return encoding.action_entities_of(c.batch, torch.zeros(N, dtype=torch.int64))


def keys_of(c, **given):
    """The keys of N literals of the first predicate, with the arrays ``given`` in place of its own."""
    own = {"predicates": c.ids, "objects": torch.zeros((N, 1), dtype=torch.int32),
           "positive": torch.ones(N, dtype=torch.bool), "level": c.ids, "task_ids": c.ids}
    return encoding.literal_keys(c.table, **{**own, **given})


def labels(c, f, name):
    """The labels of the rows' actions, with the array ``name`` through ``f``."""
    rows = c.encoder.encode(c.rows, actions=True).action_rows
    return rows._replace(**{name: f(getattr(rows, name))})


def colored(c, f, device="cpu"):
    """The batch of the rows as a DeviceFlatBatch, with its tuples through ``f``."""
    batch = tensors_of(c.encoder, c.encoder.encode(c.rows), torch.device(device))
    batch._arrays["relation_args"] = f(batch._arrays["relation_args"])
    return batch


def host_inputs(c):
    return rl.HostInputs({c.previous: rl.PreviousObservation()}, num_envs=N, words=c.table.words, label_width=3,
                         autoreset=True, encoders=[c.custom])


def rng():
    return pytest.importorskip("mymyr.rl.torch.rng")


# Each reads one array through `f`, which makes it a tensor without memory: (c, f) -> the result.
CALLS = {
    "goal_masks": lambda c, f: rl.goal_masks(c.table, f(c.ids), framework="numpy"),
    "expand": lambda c, f: rl.expand(c.table, f(c.rows)),
    "expand task_ids": lambda c, f: rl.expand(c.table, c.rows, f(c.ids)),
    "expand_into succ": lambda c, f: rl.expand_into(
        c.table, c.rows, succ=f(torch.zeros((400, c.rows.shape[1]), dtype=torch.int64))),
    "applicable_schemas": lambda c, f: rl.applicable_schemas(c.table, f(c.rows)),
    "applicable_objects": lambda c, f: rl.applicable_objects(c.table, f(c.rows), c.ids,
                                                             torch.zeros((N, 0), dtype=torch.int32), 0),
    "is_applicable": lambda c, f: rl.is_applicable(c.table, c.rows, c.ids, f(torch.zeros((N, 3), dtype=torch.int32))),
    "rl.decode": lambda c, f: rl.decode(c.table, f(c.rows)),
    "rl.decode task_ids": lambda c, f: rl.decode(c.table, c.rows, f(c.ids)),
    "Task.decode": lambda c, f: c.task.decode(f(c.rows)),
    "hash_rows": lambda c, f: mymyr.hash_rows(f(c.rows)),
    "horizon": lambda c, f: encoding.horizon(c.task, f(c.rows)),
    "encode": lambda c, f: c.encoder.encode(f(c.rows)),
    "encode task_ids": lambda c, f: c.encoder.encode(c.rows, f(c.ids)),
    "encode goals": lambda c, f: c.encoder.encode(c.rows, goals=(c.pos, f(c.neg))),
    "encode goal constants": lambda c, f: c.encoder.encode(c.rows, goals=row_goals(c.rows, f(c.literals))),
    "encode inputs": lambda c, f: c.custom.encode(c.rows, inputs={"previous": f(c.rows)}),
    "encode with actions": lambda c, f: c.encoder.encode(f(c.rows), actions=True),
    "encode with actions task_ids": lambda c, f: c.encoder.encode(c.states, f(c.ids), actions=True),
    "encode actions.offsets": lambda c, f: c.encoder.encode(c.rows, actions=labels(c, f, "offsets")),
    "encode actions.schema": lambda c, f: c.encoder.encode(c.rows, actions=labels(c, f, "schema")),
    "encode actions.binding": lambda c, f: c.encoder.encode(c.rows, actions=labels(c, f, "binding")),
    "encode actions.parent": lambda c, f: c.encoder.encode(c.rows, actions=labels(c, f, "parent")),
    "encode actions.status": lambda c, f: c.encoder.encode(c.rows, actions=labels(c, f, "status")),
    "encode label arrays": lambda c, f: c.encoder.encode(c.rows, actions=labels(c, f, "schema")[1:4]),
    "suite": lambda c, f: c.suite.encode(f(c.rows), c.ids),
    "suite task_ids": lambda c, f: c.suite.encode(c.rows, f(c.ids)),
    "suite actions": lambda c, f: c.suite.encode(c.rows, c.ids, actions={0: labels(c, f, "schema")}),
    "suite goals": lambda c, f: c.suite.encode(c.rows, c.ids, goals=(c.rows, f(c.rows))),
    "suite goal constants": lambda c, f: c.suite.encode(c.rows, c.ids, goals=row_goals(c.rows, f(c.literals))),
    "suite unsatisfiable": lambda c, f: c.suite.encode(
        c.rows, c.ids, goals=row_goals(c.rows, c.literals, f(torch.zeros(N, dtype=torch.bool)))),
    "suite inputs": lambda c, f: c.custom_suite.encode(c.rows, c.ids, inputs={"previous": f(c.rows)}),
    "action_entities_of": lambda c, f: encoding.action_entities_of(c.batch, f(c.ids)),
    "action_entities_of graphs": lambda c, f: encoding.action_entities_of(c.batch, c.ids, f(torch.arange(N))),
    "action_rows entities": lambda c, f: encoding.action_rows(c.batch, c.actions, f(action_ids(c))),
    "action_indices entities": lambda c, f: encoding.action_indices(c.batch, f(action_ids(c))),
    "action_of_target": lambda c, f: encoding.action_of_target(c.targets, f(c.ids)),
    "target_of_action": lambda c, f: encoding.target_of_action(c.targets, f(c.ids)),
    "action_of_target of a NumPy batch": lambda c, f: encoding.action_of_target(c.numpy_targets, f(c.ids)),
    "action_entities_of of a NumPy batch": lambda c, f: encoding.action_entities_of(c.numpy_targets, f(c.ids)),
    "goal_of_target": lambda c, f: encoding.goal_of_target(c.goals, f(c.ids)),
    "goal_of_target of a NumPy batch": lambda c, f: encoding.goal_of_target(c.numpy_goals, f(c.ids)),
    "goal_masks_of": lambda c, f: encoding.goal_masks_of(c.table, f(c.ids)),
    "goal_masks_of task_ids": lambda c, f: encoding.goal_masks_of(c.table, c.ids, f(c.ids)),
    "literal_keys predicates": lambda c, f: keys_of(c, predicates=f(c.ids)),
    "literal_keys objects": lambda c, f: keys_of(c, objects=f(torch.zeros((N, 1), dtype=torch.int32))),
    "literal_keys positive": lambda c, f: keys_of(c, positive=f(torch.ones(N, dtype=torch.bool))),
    "literal_keys level": lambda c, f: keys_of(c, level=f(c.ids)),
    "literal_keys task_ids": lambda c, f: keys_of(c, task_ids=f(c.ids)),
    "literal_text": lambda c, f: encoding.literal_text(c.table, f(c.ids)),
    "wl.hierarchy": lambda c, f: wl.hierarchy(colored(c, f)),
    "wl.hierarchy of several batches": lambda c, f: wl.hierarchy([colored(c, lambda x: x), colored(c, f)]),
    "wl.hierarchy labels": lambda c, f: wl.hierarchy(colored(c, lambda x: x), f(c.ids)),
    "wl.conflicts": lambda c, f: wl.conflicts(f(torch.ones(N, dtype=torch.int64)), c.ids),
    "wl.conflicts labels": lambda c, f: wl.conflicts(np.zeros(N, np.int32), f(c.ids)),
    "StateRows": lambda c, f: datasets.StateRows(f(c.rows)),
    "StateRows task_ids": lambda c, f: datasets.StateRows(c.rows, f(c.ids)),
    "StateRows labels": lambda c, f: datasets.StateRows(c.rows, c.ids, labels={"cost": f(c.ids)}),
    "StateRows goals": lambda c, f: datasets.StateRows(c.rows, c.ids, goals=(c.rows, f(c.rows))),
    "StateRows.take": lambda c, f: c.data.take(f(c.ids)),
    "rng.philox": lambda c, f: rng().philox(f(torch.zeros((2, 4), dtype=torch.int64)), 1),
    "rng.successor_indices": lambda c, f: rng().successor_indices(1, f(c.ids), c.ids, c.ids + 3),
    "literal_slots": lambda c, f: encoding.literal_slots(c.table, f(c.ids), torch.zeros((N, 2), dtype=torch.int32)),
    "stream": lambda c, f: c.encoder.stream().append(f(c.rows)),
    "schema_masks": lambda c, f: rl.schema_masks(
        SimpleNamespace(offsets=torch.arange(N + 1, dtype=torch.int32), parent=c.ids, schema=f(c.ids), binding=None),
        num_schemas=3),
    "prefix_masks": lambda c, f: rl.prefix_masks(
        SimpleNamespace(offsets=torch.arange(N + 1, dtype=torch.int32), parent=c.ids, schema=c.ids,
                        binding=torch.zeros((N, 3), dtype=torch.int32)), f(c.ids), None, 0, num_objects=7),
    "match_first": lambda c, f: rl.match_first(f(c.rows), None, rl.lifted_goal_templates(c.task)),
    "novelty_update": lambda c, f: rl.novelty_update(torch.zeros_like(c.rows), f(c.rows)),
    "her_relabel": lambda c, f: rl.her_relabel(f(c.rows.view(2, 3, -1)), torch.zeros((2, 3), dtype=torch.bool), k=2,
                                               seed=0),
    "InstanceSampler weights": lambda c, f: rl.InstanceSampler(N, f(torch.ones(N, dtype=torch.float64))),
    "HostInputs.arrays": lambda c, f: host_inputs(c).arrays(f(torch.arange(N))),
    "HostInputs.restore": lambda c, f: host_inputs(c).restore(host_inputs(c).snapshot(), index=f(torch.arange(N))),
    "HostInputs.restore env_ids": lambda c, f: host_inputs(c).restore(host_inputs(c).snapshot(), f(torch.arange(N))),
    "CpuEnvPool.step": lambda c, f: c.pool.step(f(torch.arange(N))),
    "CpuEnvPool.set_instance_weights": lambda c, f: rl.CpuEnvPool(c.table, 2).set_instance_weights(f(torch.ones(1))),
    "CpuEnvPool.restore": lambda c, f: c.pool.restore(c.pool.snapshot(), index=f(torch.arange(N))),
    "CpuEnvPool.restore env_ids": lambda c, f: c.pool.restore(c.pool.snapshot(), f(torch.arange(N))),
    "CpuEnvPool.load_state_dict": lambda c, f: c.pool.load_state_dict(
        c.pool.state_dict() | {"steps": f(torch.zeros(N, dtype=torch.int32))}),
    "EpisodeStats.update": lambda c, f: rl.EpisodeStats(1).update({
        "outcome": f(torch.ones(N, dtype=torch.uint8)), "final_task_ids": c.ids, "final_steps": c.ids,
        "final_return": torch.zeros(N)}),
    "Python heuristic": lambda c, f: search.astar(
        c.task, heuristic=SimpleNamespace(evaluate_batch=lambda batch: f(torch.zeros(len(batch))))),
}


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("make", [whole, sliced, functional], ids=lambda f: f.__name__)
def test_a_tensor_without_memory_is_refused(case, make, call):
    with pytest.raises(TypeError, match=MESSAGE):
        CALLS[call](case, make)


@pytest.mark.parametrize("call", ["rl.decode", "goal_masks", "suite goals", "StateRows labels", "rng.philox",
                                  "action_of_target of a NumPy batch"])
def test_what_vmap_maps_over_is_refused_where_it_is_read(case, call):
    """The tensor of a function under torch.func.vmap has no memory of its own. (The operations on tensors take it:
    test_encoding_action_maps.test_torch_func_transforms_the_maps.)"""
    def mapped(k):
        return CALLS[call](case, lambda x: x + k.to(x.dtype))

    with pytest.raises(TypeError, match=MESSAGE):
        torch.func.vmap(mapped)(torch.zeros(2, dtype=torch.int64))


# The same for the arrays that mymyr.encoding.jax.encode takes from host memory: (its module, c, f) -> the result.
JAX_CALLS = {
    "states": lambda ej, c, f: ej.encode(c.encoder, f(c.rows)),
    "task_ids": lambda ej, c, f: ej.encode(c.encoder, c.rows, f(c.ids)),
    "goals": lambda ej, c, f: ej.encode(c.encoder, c.rows, goals=(c.rows, f(c.rows))),
    "goal constants": lambda ej, c, f: ej.encode(c.encoder, c.rows, goals=row_goals(c.rows, f(c.literals))),
    "inputs": lambda ej, c, f: ej.encode(c.custom, c.rows, inputs={"previous": f(c.rows)}),
    "actions.offsets": lambda ej, c, f: ej.encode(c.encoder, c.rows, actions=labels(c, f, "offsets")),
    "actions.binding": lambda ej, c, f: ej.encode(c.encoder, c.rows, actions=labels(c, f, "binding")),
    "live": lambda ej, c, f: ej.encode(c.encoder, c.rows, capacities=JAX_CAPS, live=f(torch.tensor([3]))),
    "live of a definition": lambda ej, c, f: ej.encode(
        c.custom, c.rows, inputs={"previous": c.rows}, capacities=JAX_CAPS, live=f(torch.tensor([3]))),
    "live of the actions": lambda ej, c, f: ej.encode(
        c.encoder, c.rows, actions=True, capacities=JAX_CAPS, live=f(torch.tensor([3]))),
}
JAX_CAPS = dict(graphs=N, entities=400, args=4000)


@pytest.mark.parametrize("call", JAX_CALLS)
@pytest.mark.parametrize("make", [whole, sliced, functional], ids=lambda f: f.__name__)
def test_jax_refuses_a_tensor_without_memory(case, make, call):
    pytest.importorskip("jax")
    if not mymyr._core._rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    import mymyr.encoding.jax as ej

    JAX_CALLS[call](ej, case, lambda x: x.numpy())
    with pytest.raises(TypeError, match=MESSAGE):
        JAX_CALLS[call](ej, case, make)


@pytest.mark.parametrize("make", [whole, sliced, functional], ids=lambda f: f.__name__)
def test_the_host_arrays_of_jax_calls_need_memory(case, make):
    pytest.importorskip("jax")
    from mymyr.rl import jax as rl_jax

    halves = case.rows.view(torch.int32)
    assert (rl_jax.as_words(halves).view(np.int64) == case.rows.numpy()).all()
    for call in (lambda: rl_jax.as_words(make(halves)),
                 lambda: rl.goal_masks(case.table, make(case.ids), framework="jax")):
        with pytest.raises(TypeError, match=MESSAGE):
            call()


@pytest.mark.parametrize("make", [whole, sliced, functional], ids=lambda f: f.__name__)
def test_the_host_arrays_of_jax_expansions_need_memory(case, make):
    pytest.importorskip("jax")
    if not mymyr._core._rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    from mymyr.rl import jax as rl_jax

    env = rl_jax.Env(case.table, device="cpu")
    calls = (lambda f: rl_jax.expand_flat(case.table, f(case.rows).view(torch.uint32), case.ids, capacity=400),
             lambda f: rl_jax.expand_flat(case.table, case.rows.view(torch.uint32), f(case.ids), capacity=400),
             lambda f: rl_jax.expand(case.table, case.rows.view(torch.uint32), 32, f(case.ids), capacity=400),
             lambda f: rl_jax.expand_flat(case.table, case.rows.view(torch.uint32), case.ids, capacity=400,
                                          live=f(torch.tensor([3]))),
             lambda f: rl_jax.expand(case.table, case.rows.view(torch.uint32), 32, case.ids, capacity=400,
                                     live=f(torch.tensor([3]))),
             lambda f: env.expand(case.rows.view(torch.uint32).numpy(), 32, f(case.ids)),
             lambda f: env.expand_flat(case.rows.view(torch.uint32).numpy(), 400, f(case.ids)))
    for call in calls:
        assert int(call(lambda x: x).status[0]) == 0
        with pytest.raises(TypeError, match=MESSAGE):
            call(make)


@pytest.mark.parametrize("make", [whole, sliced, functional], ids=lambda f: f.__name__)
def test_the_host_arrays_of_jax_environments_need_memory(case, make):
    pytest.importorskip("jax")
    if not mymyr._core._rl_jax.has_ffi():
        pytest.skip("mymyr was built without the XLA FFI headers")
    from mymyr.rl import jax as rl_jax

    env = rl_jax.Env(case.table, device="cpu", max_steps=2)
    state, _ = env.reset(0, N)
    saved, info, rollout = env.state_dict(state), env.step(0, state)[-1], env.rollout(0, state, 2)[1]
    calls = (lambda f: env.instance_thresholds(f(torch.ones(1))),
             lambda f: env.restore(state, state, index=f(torch.arange(N))),
             lambda f: env.restore(state, state, mask=f(torch.ones(N, dtype=torch.bool))),
             lambda f: env.load_state_dict(saved | {"steps": f(case.ids)}),
             lambda f: env.rollout(0, state, 2, next_task_ids=f(case.ids)),
             lambda f: rollout.observed(f(torch.arange(N))),
             lambda f: rl_jax.EpisodeStats(1).update(info | {"final_steps": f(case.ids)}))
    for call in calls:
        call(lambda x: x)
        with pytest.raises(TypeError, match=MESSAGE):
            call(make)


@pytest.mark.parametrize("call", CALLS)
def test_the_same_calls_read_a_tensor_with_memory(case, call):
    CALLS[call](case, lambda x: x)


def zeros(*shape, dtype=torch.float32):
    return torch.zeros(shape, dtype=dtype)


OFFSETS = torch.arange(0, 2 * N + 1, 2, dtype=torch.int32)

# The helpers that are made of torch operations, and those that call their ops: (c, x) -> the result, of tensors given
# through `x`.
TRACED = {
    "is_goal": lambda c, x: rl.is_goal(c.table, x(c.rows)),
    "is_goal task_ids": lambda c, x: rl.is_goal(c.table, x(c.rows), x(c.ids)),
    "is_goal goals": lambda c, x: rl.is_goal(c.table, x(c.rows), goals=(x(c.pos), x(c.neg))),
    "num_unsatisfied_goals": lambda c, x: rl.num_unsatisfied_goals(c.table, x(c.rows)),
    "row_status": lambda c, x: rl.row_status(c.table, x(c.rows)),
    "initial_states": lambda c, x: rl.initial_states(c.table, x(c.ids)),
    "goal_masks": lambda c, x: rl.goal_masks(c.table, x(c.ids)),
    "numeric_values": lambda c, x: rl.numeric_values(c.table, x(c.rows)),
    "numeric_values task_ids": lambda c, x: rl.numeric_values(c.table, x(c.rows), x(c.ids)),
    "object_offsets": lambda c, x: rl.object_offsets(c.table, x(c.ids)),
    "task_domains": lambda c, x: rl.task_domains(c.table, x(c.ids)),
    "segment_unique": lambda c, x: rl.segment_unique(x(c.rows), x(torch.tensor([0, 2, N]))),
    "segment_improve": lambda c, x: rl.segment_improve(x(zeros(N)), x(zeros(N)), x(torch.tensor([0, 2, N]))),
    "popcount": lambda c, x: rl.popcount(x(c.rows)),
    "gae": lambda c, x: rl.gae(x(zeros(3, N)), x(zeros(3, N)), x(zeros(3, N, dtype=torch.bool)),
                               x(zeros(3, N, dtype=torch.bool)), x(zeros(3, N)), gamma=0.9, lam=0.9),
    "visited_mask": lambda c, x: rl.visited_mask(x(zeros(N, 8, dtype=torch.int64)), x(c.ids),
                                                 x(zeros(9, dtype=torch.int64)), x(zeros(9, dtype=torch.int32))),
    "segment_max": lambda c, x: rl.segment_max(x(zeros(2 * N)), x(OFFSETS)),
    "segment_logsumexp": lambda c, x: rl.segment_logsumexp(x(zeros(2 * N)), x(OFFSETS)),
    "segment_log_softmax": lambda c, x: rl.segment_log_softmax(x(zeros(2 * N)), x(OFFSETS)),
    "segment_entropy": lambda c, x: rl.segment_entropy(x(zeros(2 * N)), x(OFFSETS)),
    "segment_argmax": lambda c, x: rl.segment_argmax(x(zeros(2 * N)), x(OFFSETS)),
    "segment_topk": lambda c, x: rl.segment_topk(x(zeros(2 * N)), x(OFFSETS), 2),
    "segment_take": lambda c, x: rl.segment_take(x(zeros(2 * N)), x(OFFSETS), x(zeros(N, dtype=torch.int64))),
    "segment_pad": lambda c, x: rl.segment_pad(x(OFFSETS), 3),
    "segment_sample": lambda c, x: rl.segment_sample(x(zeros(2 * N)), x(OFFSETS), seed=0, env_ids=x(torch.arange(N)),
                                                     draws=x(torch.arange(N))),
}


@pytest.mark.parametrize("call", TRACED)
def test_the_helpers_made_of_operations_trace(case, call):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    def tensors(result):
        return result if isinstance(result, tuple) else (result,)

    want = tensors(TRACED[call](case, lambda x: x))
    mode = FakeTensorMode()
    with mode:
        got = tensors(TRACED[call](case, mode.from_tensor))
    assert all(isinstance(t, FakeTensor) for t in got)
    assert [(t.dtype, t.shape) for t in got] == [(t.dtype, t.shape) for t in want]


@pytest.mark.parametrize("make", [whole, functional], ids=lambda f: f.__name__)
def test_without_elements_it_is_an_empty_array(case, make):
    c = case
    none = make(c.rows[:0])
    no_ids = make(c.ids[:0])
    assert rl.is_goal(c.table, none).shape == rl.is_goal(c.table, none, goals=(none, none)).shape == (0,)
    assert rl.num_unsatisfied_goals(c.table, none, goals=(none, none)).shape == (0,)
    assert rl.row_status(c.table, none).shape == (0,)
    assert rl.numeric_values(c.table, none).shape == (0, 0)
    assert rl.expand(c.table, none, no_ids).total == 0
    assert rl.applicable_schemas(c.table, none).shape == (0, 3)
    assert c.task.decode(none) == []
    assert c.encoder.encode(none, no_ids, goals=(none, none)).num_graphs == 0
    assert c.custom.encode(none, inputs={"previous": none}).num_graphs == 0
    assert rl.decode(c.table, none, no_ids) == []
    assert len(datasets.StateRows(none, no_ids)) == len(c.data.take(no_ids)) == 0
    assert len(encoding.action_rows(c.batch, c.actions, no_ids)) == 0
    assert len(encoding.action_entities_of(c.numpy_targets, no_ids)) == 0
    assert encoding.goal_masks_of(c.table, no_ids, no_ids).pos.shape == (0, c.table.words)
    assert encoding.literal_text(c.table, no_ids) == []
    assert c.encoder.encode(none, no_ids, actions=True).num_graphs == 0
    assert rl.goal_masks(c.table, no_ids, framework="numpy")[0].shape == (0, c.table.words)
    assert wl.conflicts(no_ids, no_ids).shape == (0, 2)
    assert rng().successor_indices(1, no_ids, no_ids, no_ids).shape == (0,)
    assert sum(b.num_graphs for b in c.suite.encode(none, no_ids, goals=(none, none)).batches.values()) == 0


def expansion(c, rows, status):
    """The columns of a device expansion of the rows with the given status word."""
    out = rl.expand(c.table, rows)
    return SimpleNamespace(schema=out.schema, binding=out.binding, offsets=out.offsets, status=status)


# Each reads one CUDA array through `whole`: (c, f, device rows, device ids) -> the result.
CUDA_CALLS = {
    "expand": lambda c, f, rows, ids: rl.expand(c.table, f(rows)),
    "expand task_ids": lambda c, f, rows, ids: rl.expand(c.table, rows, f(ids)),
    "applicable_schemas": lambda c, f, rows, ids: rl.applicable_schemas(c.table, f(rows)),
    "encode": lambda c, f, rows, ids: c.encoder.encode(f(rows)),
    "encode task_ids": lambda c, f, rows, ids: c.encoder.encode(rows, f(ids)),
    "encode goals": lambda c, f, rows, ids: c.encoder.encode(rows, goals=(rows[:1], f(rows[:1]))),
    "encode goal constants": lambda c, f, rows, ids: c.encoder.encode(
        rows, goals=row_goals(rows, f(c.literals.to(rows.device)))),
    "encode actions.status": lambda c, f, rows, ids: c.encoder.encode(
        rows, actions=expansion(c, rows, f(torch.zeros(1, dtype=torch.int64, device=rows.device)))),
    "encode actions.schema": lambda c, f, rows, ids: c.encoder.encode(
        rows, actions=rl.ActionRows(*(None if a is None else a.to(rows.device) for a in labels(c, f, "schema")))),
    "encode transitions": lambda c, f, rows, ids: encoding.FlatTransitionEncoder(c.task).encode(f(rows)),
    "suite": lambda c, f, rows, ids: c.suite.encode(f(rows), ids),
    "suite task_ids": lambda c, f, rows, ids: c.suite.encode(rows, f(ids)),
    "suite goal constants": lambda c, f, rows, ids: c.suite.encode(
        rows, ids, goals=row_goals(rows, f(c.literals.to(rows.device)))),
    "StateRows": lambda c, f, rows, ids: datasets.StateRows(f(rows)),
    "StateRows task_ids": lambda c, f, rows, ids: datasets.StateRows(rows, f(ids)),
    "encode inputs": lambda c, f, rows, ids: c.custom.encode(rows, inputs={"previous": f(rows)}),
    "horizon": lambda c, f, rows, ids: encoding.horizon(c.task, f(rows)),
    "wl.hierarchy": lambda c, f, rows, ids: wl.hierarchy(colored(c, f, rows.device)),
    "wl.conflicts labels": lambda c, f, rows, ids: wl.conflicts(np.zeros(N, np.int32), f(ids)),
    "literal_slots": lambda c, f, rows, ids: encoding.literal_slots(
        c.encoder, f(ids), torch.zeros((N, 2), dtype=torch.int32, device=ids.device)),
    "goal_masks_of": lambda c, f, rows, ids: encoding.goal_masks_of(c.encoder, f(ids)),
    "goal_masks_of task_ids": lambda c, f, rows, ids: encoding.goal_masks_of(c.encoder, ids, f(ids)),
    "literal_keys positive": lambda c, f, rows, ids: encoding.literal_keys(
        c.encoder, ids, torch.zeros((N, 1), dtype=torch.int32, device=ids.device), f(ids == 0)),
    "literal_text": lambda c, f, rows, ids: encoding.literal_text(c.encoder, f(ids)),
}


@pytest.mark.parametrize("call", CUDA_CALLS)
def test_a_cuda_tensor_without_memory_is_refused(case, call):
    device = gpu_device()
    CUDA_CALLS[call](case, lambda x: x, case.rows.to(device), case.ids.to(device))
    with pytest.raises(TypeError, match=MESSAGE):
        CUDA_CALLS[call](case, whole, case.rows.to(device), case.ids.to(device))
