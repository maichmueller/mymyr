"""Evaluating a policy in BatchedEnv environments: chunks of steps without a host wait, one read per chunk."""

import contextlib
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from mymyr._waits import first_upload, to_numpy, wait_scope
from mymyr.rl import _evaluate as core

from ._batched import BatchedEnv
from ._graph import _Policy

if TYPE_CHECKING:
    from ._batched import Observation

__all__ = ["evaluate"]


def evaluate(table: Any, policy: Optional[Callable[[BatchedEnv, "Observation"], Any]], *, episodes: int = 1,
             max_steps: Any, num_envs: Optional[int] = None, seed: int = 0, observation: Any = None,
             chunk: int = 32, costs: bool = True, part: Optional[tuple[int, int]] = None,
             **options: Any) -> core.Evaluation:
    """:func:`mymyr.rl.evaluate` in the environments of a :class:`BatchedEnv`, on the CPU or a CUDA device
    (``device=``): every pair (instance, episode) exactly once.

    ``policy(env, obs)`` is that of :meth:`BatchedEnv.rollout`: it returns the actions, or in label mode
    (``actions="label"``) the labels, with or without extras (ignored); ``None`` is the random policy. It runs under
    ``torch.no_grad()``. ``observation``, ``obs_capacities``, ``obs_actions`` and the other ``options`` are those of
    :class:`BatchedEnv`. The loop takes ``chunk`` steps at a time without a host wait and then reads the device once, to
    see whether all pairs have ended; up to ``chunk - 1`` steps run past the last end. At the end it reads the
    environments' errors (:meth:`BatchedEnv.check_errors`), so that it raises OverflowError for a numeric value that is
    not an int32 on a device as on the CPU. With encoded observations on a device, ``obs_capacities`` keeps the steps
    free of waits, and an observation that exceeds them raises ValueError. ``part=(r, R)`` runs one part of the
    evaluation, as in :func:`mymyr.rl.evaluate`; with one process per device each passes its own part and
    :meth:`mymyr.rl.Evaluation.merge` joins the results.
    """
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError(f"mymyr: evaluate: chunk must be at least 1, not {chunk}")
    pairs = core.Pairs(table, episodes, max_steps, num_envs, costs, options, part)
    n = pairs.num_envs
    options = {**options, "first_env": pairs.first_env}
    env = BatchedEnv(pairs.table, n, task_ids=pairs.first_ids, sampler=None, autoreset=False, max_steps=max_steps,
                     seed=seed, observation=observation, costs=costs, **options)
    device, observer = env.device, env._observer
    streams = None
    if pairs.chance:  # probabilistic: every pair's own env id and draws (core.Pairs.streams)
        streams = first_upload(pairs.streams(pairs.first).view("int32"), device).clone()
        env.core._set_env_ids(streams.data_ptr())
        env.env_ids.copy_(streams.to(torch.int64) & 0xFFFFFFFF)
    waits: Any = contextlib.nullcontext()
    if device.type == "cuda":
        waits = wait_scope("rl.torch.evaluate", "whether every episode has ended, once per chunk of steps")
    try:
        with waits, torch.no_grad():
            calls = None if policy is None else _Policy(env, policy, "evaluate")
            instance_of = first_upload(pairs.instance_of, device)
            pair = first_upload(pairs.first, device).clone()
            # the next pair that waits for an environment
            waiting = torch.full((), min(n, pairs.count), dtype=torch.int64, device=device)
            obs = env.observation()
            width = core.COLUMNS + env.label_width + int(pairs.chance)
            while not pairs.done:
                records = torch.zeros((chunk, n, width), dtype=torch.int32, device=device)
                for k in range(chunk):
                    record = records[k]
                    if observer is not None and observer.capacities is not None:
                        overflow = torch.stack([words[5] != 0 for words in observer.size_words(obs.encoding)]).any()
                        record[:, core.OVERFLOW] = overflow.to(torch.int32)
                    action = None if calls is None else calls(obs)[0]
                    obs = None  # the encoding is freed before the next one is made
                    step = env._step(action, None, False, False, encode=False)
                    record[:, core.PAIR] = pair
                    record[:, core.OUTCOME] = step.outcome
                    record[:, core.SCHEMA] = step.schema
                    record[:, core.STEPS] = step.final_steps
                    record[:, core.RETURN] = step.final_return.view(torch.int32)
                    if costs:
                        record[:, core.COST] = step.cost.view(torch.int32)
                    record[:, core.COLUMNS:core.COLUMNS + env.label_width] = step.binding
                    if streams is not None:
                        record[:, -1] = step.drawn
                    # ended environments take the next pairs, in environment order
                    ended = (step.outcome != 0) & (pair >= 0)
                    number = waiting + ended.cumsum(0) - 1
                    fresh = ended & (number < pairs.count)
                    pair = torch.where(fresh, number, torch.where(ended, -1, pair))
                    waiting = waiting + ended.sum()
                    if streams is not None:
                        ids = (pairs.base + pairs.part[0] + pair * pairs.part[1]).to(torch.int32)
                        streams.copy_(torch.where(fresh, ids, streams))
                        env.env_ids.copy_(streams.to(torch.int64) & 0xFFFFFFFF)
                        env.draws.copy_(torch.where(fresh, 0, env.draws))
                    env.reset(fresh, task_ids=instance_of[pair.clamp(min=0)])
                    obs = env.observation()
                pairs.add(to_numpy("rl.torch.evaluate", "whether every episode has ended", records))
            env.check_errors()  # what the steps on a device only mark, a numeric value that is not an int32 among it
            return pairs.result(env.label_width, seed)
    finally:
        env.close()
