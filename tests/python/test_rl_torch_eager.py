"""Eager custom-op entry points keep compiler modules unloaded in a fresh interpreter."""

import inspect

import pytest

from conftest import TASKS
from python_children import run_code


def _exercise_ops(task_path, traced=None):
    import sys
    import sysconfig

    import numpy as np
    import torch

    import mymyr
    from encoding_options import UNDIVIDED
    from mymyr import encoding, rl
    from mymyr.encoding import _call
    from mymyr.rl import torch as rt
    from mymyr.rl.torch import _masks, _ops

    def check_imports():
        if traced is not None:
            return
        assert not {"torch._dynamo", "torch._inductor", "triton"}.intersection(sys.modules)
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            assert not sys._is_gil_enabled()

    def tensors(inputs, convert):
        return tuple(convert(x) if isinstance(x, torch.Tensor) else tensors(x, convert) if isinstance(x, list) else x
                     for x in inputs)

    check_imports()
    registered = {name.split("::")[1] for name in torch._C._dispatch_get_all_op_names()
                  if name.startswith("mymyr::")}
    task = mymyr.Task.from_text(task_path)
    table = rl.TaskTable([task])
    encoder = encoding.FlatRelationEncoder(table, targets=("action", "goal"), **UNDIVIDED)
    templates = rl.lifted_goal_templates(task)
    handles = [rt.register(obj) for obj in (table, encoder, templates)]
    table_handle, encoder_handle, template_handle = handles
    devices = ["cpu"]
    if torch.cuda.is_available() and hasattr(mymyr._core, "_cuda"):
        torch.cuda.set_per_process_memory_fraction(4 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
        devices.append("cuda:0")
    cuda_only = {"encode_flat", "literal_slots", "literal_masks", "batch_search_start"}
    try:
        for device in devices:
            if device != "cpu":
                template_handle = rt.register(templates.to(device))
                handles.append(template_handle)
            env = rt.BatchedEnv(table, 2, device=device, track_visited=32, observation=encoder, obs_actions=True,
                                obs_capacities=dict(entities=256, args=1024, targets=256), costs=True)
            banked = rt.BatchedEnv(table, 2, device=device, goals=True, starts=2)
            states = env.states
            no_goal = torch.zeros_like(banked.goal_pos)
            starts = (banked.handle, banked.start_ids, states, banked.task_ids.clone(), no_goal, no_goal.clone(), None,
                      None, None)
            schema = torch.zeros(2, dtype=torch.int32, device=device)
            binding = torch.zeros((2, table.label_width), dtype=torch.int32, device=device)
            refresh = (env.handle, states, None, env.counts, env.views, None, None, env.count, env.at_goal)
            step = (env.handle, states, None, env.steps, env.episode_return, env.episode_cost, env.episode_over,
                    env.draws, env.counts, env.views, env.count, env.at_goal, None, None, None, None, 0, True, [])
            hashes = torch.ones(2, dtype=torch.int64, device=device)
            parents = torch.arange(2, dtype=torch.int32, device=device)
            predicates = torch.zeros(2, dtype=torch.int32, device=device)
            objects = torch.zeros((2, 2), dtype=torch.int32, device=device)
            positive = torch.ones(2, dtype=torch.bool, device=device)
            call = _call.template(encoder)
            operands = [None] * (len(call.names) + 1)
            operands[call.index["states"]] = states
            search = rt.BatchSearch(table, "beam", device=device, searches=2, width=2, max_states=20)
            search.reset(task_ids=[0, 0])
            searching = search._parts[0].arrays  # (the handle of the engine and its arrays)
            lookahead = rt.IwLookahead(table, device=device, searches=2, max_nodes=20)
            lookahead()
            starting = lookahead._engine._parts[0].arrays
            values = torch.zeros(search.evaluations, device=device)
            label_width = table.label_width
            tree = rt.TreeSearch(table, device=device, searches=2, simulations=4)
            tree.reset(task_ids=[0, 0])
            planting = tree._engine._parts[0].arrays
            floats = torch.zeros(2, device=device)

            def numbers(*shape, device=device):
                return torch.zeros(shape, dtype=torch.int32, device=device)

            args = {
                "batch_search_start": (*starting, None, None, 0, None, None),
                "batch_search_advance": (*searching, False),
                "batch_search_advance_sync": (*searching, False),
                "batch_search_supply": (*searching, values, None),
                "batch_search_paths": (*searching, numbers(2), numbers(2, 5), numbers(2, 5, label_width),
                                       numbers(2, 5), numbers(2), numbers(2, 5)),
                "tree_search_supply": (*planting, torch.zeros(tree.successors, device=device), floats, 16, None),
                "tree_search_result": (*planting, torch.zeros(2, dtype=torch.int64, device=device), numbers(2),
                                       numbers(2), numbers(2, label_width), floats.clone(), floats.clone(),
                                       torch.zeros(64, device=device), numbers(64),
                                       torch.zeros(64, device=device)),
                "reset": (env.handle, states, None, env.steps, env.episode_return, env.episode_cost, env.episode_over,
                          env.counts, env.views, None, None, env.count, env.at_goal, None, False, env.visited,
                          env.visited_count, env.visited_status),
                "set_instance_weights": (env.handle, torch.ones(1, device=device),
                                         torch.zeros(1, dtype=torch.int32, device=device)),
                "restore": (env.handle, [env.task_ids, env.counts, env.steps],
                            [env.task_ids.clone(), env.counts.clone(), env.steps.clone()],
                            torch.tensor([1, 0], device=device), positive),
                "owned_copy": (states,),
                "refresh": refresh,
                "refresh_sync": refresh,
                "step": step,
                "step_sync": step,
                "random_actions": (env.handle, env.draws, env.count, 0, None),
                "set_starts": starts,
                "set_starts_sync": starts,
                "clear_visited": (env.handle, states, None, env.visited, env.visited_count,
                                  env.visited_status, None),
                "visited_mask": (env.visited, env.visited_count, hashes, parents),
                "target_visited": (torch.zeros(2, dtype=torch.int32, device=device),
                                   torch.zeros(2, dtype=torch.uint8, device=device), parents,
                                   torch.tensor([0, 1, 2], dtype=torch.int32, device=device), None,
                                   torch.tensor([0, 1, 2], dtype=torch.int32, device=device), None,
                                   hashes, None, env.visited, env.visited_count, None),
                "expand_flat": (table_handle, states, None, 64),
                "expand": (table_handle, states, None, 32),
                "applicable_schemas": (table_handle, states),
                "applicable_objects": (table_handle, states, schema, None, 0),
                "is_applicable": (table_handle, states, schema, binding),
                "outcomes": (table_handle, parents, schema, binding,
                             torch.tensor([0, 1, 2], dtype=torch.int32, device=device), None),
                "match_first": (template_handle, states),
                "her_relabel_lifted": (template_handle, states.unsqueeze(0),
                                       torch.zeros((1, 2), dtype=torch.bool, device=device),
                                       None, states.clone().unsqueeze(0), 2),
                "bounded_actions": (encoder_handle, states, None, 256),
                "encode_flat": (encoder_handle, states, *([None] * 16), 2, 256, 1024, 256, 0),
                "encode_flat_v2": (encoder_handle, operands, [256, 1024, 256, 0]),
                "literal_slots": (encoder_handle, predicates, objects),
                "goal_masks_of": (table_handle, torch.tensor([0, -1], device=device), parents.new_zeros(2)),
                "literal_masks": (encoder_handle, predicates, objects, positive, parents, 2),
            }
            assert set(args) == registered, (registered - args.keys(), args.keys() - registered)
            for name, inputs in args.items():
                if device == "cpu" and name in cuda_only:
                    continue
                op = getattr(rt, name, None) or getattr(_ops, name, None) or getattr(_masks, name)
                assert isinstance(op, torch.library.CustomOpDef), name
                if traced is None:
                    result = op(*inputs)
                else:
                    from torch._subclasses.fake_tensor import FakeTensorMode

                    with FakeTensorMode() as fake_mode:
                        fake_inputs = tensors(inputs, fake_mode.from_tensor)
                        fake = op(*fake_inputs)
                    op(*fake_inputs)
                    if name == "applicable_schemas":
                        op(table=inputs[0], states=fake_inputs[1])
                    meta_inputs = tensors(inputs, lambda x: torch.empty_like(x, device="meta"))
                    meta = op(*meta_inputs)
                    if traced == "compile":
                        torch.compiler.reset()
                        result = torch.compile(op, fullgraph=True, backend="aot_eager")(*inputs)
                    else:
                        result = op(*inputs)
                        if name in {"applicable_schemas", "her_relabel_lifted", "encode_flat_v2"}:
                            checked = torch.library.opcheck(op, inputs)
                            assert set(checked.values()) == {"SUCCESS"}, checked
                    fake = () if fake is None else (fake,) if isinstance(fake, torch.Tensor) else fake
                    meta = () if meta is None else (meta,) if isinstance(meta, torch.Tensor) else meta
                    actual = () if result is None else (result,) if isinstance(result, torch.Tensor) else result
                    assert [(x.shape, x.dtype, x.device) for x in fake] == [
                        (x.shape, x.dtype, x.device) for x in actual
                    ], name
                    assert [(x.shape, x.dtype) for x in meta] == [(x.shape, x.dtype) for x in actual], name
                assert result is None or isinstance(result, (torch.Tensor, tuple, list)), name
                check_imports()
            # Exercise the environment and framework-level entry points as well as the registered ops.
            env.reset()
            env.refresh()
            env.random_actions()
            env.step()
            env.clear_visited()
            rl.visited_mask(env.visited, env.visited_count, hashes, parents)
            seen = torch.zeros_like(states)
            rl.novelty_update(seen, states)
            check_imports()
            if device != "cpu":
                torch.cuda.synchronize()
            env.close()
            banked.close()
    finally:
        for handle in handles:
            rt.unregister(handle)
    check_imports()


def _run_ops(traced=None):
    """Runs _exercise_ops in a fresh interpreter: eagerly (None), on fake and meta tensors and under opcheck ("fake"),
    or compiled into one graph ("compile")."""
    pytest.importorskip("torch", exc_type=ImportError)
    call = f"\n_exercise_ops({str(TASKS / 'gripper__prob05.txt')!r}, traced={traced!r})\n"
    result = run_code(inspect.getsource(_exercise_ops) + call, timeout=None, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_eager_ops_leave_compiler_modules_unloaded():
    _run_ops()


@pytest.mark.needs_gil
def test_op_entry_points_support_fake_and_meta_tensors():
    _run_ops("fake")


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_op_entry_points_compile_into_one_graph():
    _run_ops("compile")
