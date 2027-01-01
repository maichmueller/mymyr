"""``BatchedEnv.step_path``: steps along a path of actions, over the step, snapshot and restore of the environments."""

from typing import TYPE_CHECKING, Any, Optional

import torch

from mymyr._waits import as_tensor, to_device
from mymyr.rl._paths import PathStep, check_gamma, factor, path_length

from . import _ops

if TYPE_CHECKING:
    from ._batched import BatchedEnv

__all__: list[str] = []


def step_path(env: "BatchedEnv", schema: Any, binding: Any, index: Any, length: Any, gamma: Any,
              next_ids: Optional[torch.Tensor], final: bool) -> PathStep:
    """The body of :meth:`BatchedEnv.step_path`; ``next_ids``: what ``BatchedEnv._next_ids`` gave."""
    call = "BatchedEnv.step_path"
    gamma, final = check_gamma(call, gamma), bool(final)
    labels, n, device = env.actions == "label", env.num_envs, env.device
    schema, binding, index, length = (None if a is None else as_tensor(a) for a in (schema, binding, index, length))
    T = path_length(call, n, labels, schema, binding, index, length)
    length = to_device(call, "length", length, device, torch.int64)
    if labels:
        schema = to_device(call, "schema", schema, device, torch.int32)
        binding = to_device(call, "binding", binding, device, torch.int32)
    else:
        index = to_device(call, "index", index, device, torch.int64)

    def zeros(dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(n, dtype=dtype, device=device)

    reward, steps, stopped = zeros(torch.float32), zeros(torch.int32), zeros(torch.bool)
    terminated, truncated, goal, invalid = (zeros(torch.bool) for _ in range(4))
    outcome, task_ids = zeros(torch.uint8), env.task_ids.clone()
    episode_steps, returns = env.steps.clone(), env.episode_return.clone()
    cost, episode_cost = (zeros(torch.float32), env.episode_cost.clone()) if env.costs else (None, None)
    final_states = env.states.clone() if final else None
    banked = env.num_starts > 0
    start_ids, start_length = (env.start_ids.clone(), env.start_length.clone()) if banked else (None, None)
    # on the CPU, reading whether a row still moves costs nothing
    reads = device.type == "cpu" and not torch.compiler.is_compiling()
    drawn = None
    if env.probabilistic:
        if not labels and T > 1:  # an index would name a successor of a state that chance decides
            raise ValueError(f"mymyr: {call}: the tasks are probabilistic: a path of successor indices has one step "
                             "(T = 1); actions='label' takes the actions of longer paths")
        drawn = torch.full((n,), -1, dtype=torch.int32, device=device)
    kept = None
    for k in range(T):
        moving = ~stopped & (length > k)
        if reads and not bool(moving.any()):
            break
        # one step of every environment; those whose path is over continue from the copy of their state
        kept = env.snapshot(kept)
        if labels:
            action = (torch.where(moving, schema[:, k], -1), binding[:, k])
        else:
            action = torch.where(moving, index[:, k], -1)
        args = env._step_args(action, next_ids, final)
        (r_reward, r_terminated, r_truncated, r_goal, r_invalid, _, _, r_final_states, r_outcome, r_task_ids, r_steps,
         r_return, r_cost, r_final_cost, r_start_ids, r_start_length, r_drawn) = (
            _ops.step if env.capturable else _ops.step_sync)(*args)  # fmt: skip
        env.restore(kept, mask=~moving)

        term = r_reward * factor(gamma, k)
        reward = torch.where(moving, reward + term, reward)
        steps = steps + moving
        terminated = torch.where(moving, r_terminated, terminated)
        truncated = torch.where(moving, r_truncated, truncated)
        goal = torch.where(moving, r_goal, goal)
        invalid = torch.where(moving, r_invalid, invalid)
        stopped = stopped | (moving & (r_terminated | r_truncated | r_invalid))
        outcome = torch.where(moving, r_outcome, outcome)
        if drawn is not None:
            drawn = torch.where(moving, r_drawn, drawn)
        task_ids = torch.where(moving, r_task_ids, task_ids)
        if banked:
            start_ids = torch.where(moving, r_start_ids, start_ids)
            start_length = torch.where(moving, r_start_length, start_length)
        episode_steps = torch.where(moving, r_steps, episode_steps)
        returns = torch.where(moving, r_return, returns)
        if env.costs:
            cost = torch.where(moving, cost + r_cost, cost)
            episode_cost = torch.where(moving, r_final_cost, episode_cost)
        if final:
            final_states = torch.where(moving[:, None], r_final_states, final_states)
    return PathStep(reward, steps, terminated, truncated, goal, invalid, final_states, cost, outcome, task_ids,
                    episode_steps, returns, episode_cost, None, start_ids, start_length, drawn)
