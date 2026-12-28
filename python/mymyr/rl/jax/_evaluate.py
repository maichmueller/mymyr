"""Evaluating a policy in the functional environment: a compiled chunk of steps, read once per call."""

import contextlib
from collections.abc import Callable
from typing import Any, Optional

import jax
import jax.numpy as jnp

from mymyr._waits import to_numpy, wait_scope
from mymyr.rl import _evaluate as core

from ._env import Env, Observation
from ._rollout import _acted, _policy_key, _sizes

__all__ = ["evaluate"]


def evaluate(table: Any, policy: Optional[Callable[[Observation, Any], Any]], *, episodes: int = 1,
             max_steps: Any, num_envs: Optional[int] = None, seed: int = 0, observation: Any = None,
             chunk: int = 32, costs: bool = True, inputs: Any = None, **options: Any) -> core.Evaluation:
    """:func:`mymyr.rl.evaluate` in the functional environment :class:`Env`, on the CPU or a CUDA device (``device=``):
    every pair (instance, episode) exactly once.

    ``policy(obs, key)`` is that of :meth:`Env.rollout`: it returns the actions, with ``actions="label"`` the labels
    (schema, binding), with or without extras (ignored); ``None`` is the random policy (not with labels). The key of
    step t is ``fold_in(key(seed), t)``. ``observation``, ``obs_capacities``
    (required with an observation: the steps are compiled), ``obs_actions`` and the other ``options`` are those of
    :class:`Env`, and ``first_env`` that of :meth:`Env.reset`. ``inputs`` holds the arrays of external inputs, those of
    :meth:`Env.rollout`: the same in every step, row ``i`` for environment ``i`` whatever pair it runs. ``chunk`` steps
    are one compiled function, compiled once per call, and the loop reads the device once after it, to see whether all
    pairs have ended; up to ``chunk - 1`` steps run past the last end. An observation that exceeds ``obs_capacities``
    raises ValueError.
    """
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError(f"mymyr: evaluate: chunk must be at least 1, not {chunk}")
    if "labels" in options:
        raise ValueError("mymyr: evaluate: the result records the labels of the actions and takes no labels=; leave "
                         "it out")
    first_env = options.pop("first_env", 0)
    pairs = core.Pairs(table, episodes, max_steps, num_envs, costs, options)
    n = pairs.num_envs
    env = Env(pairs.table, sampler=None, autoreset=False, max_steps=max_steps, observation=observation, costs=costs,
              **options)
    if env.observation_encoders is not None and env.obs_capacities is None:
        raise ValueError("mymyr: evaluate: encoded observations need obs_capacities (the steps are compiled)")
    seed = int(seed)
    waits: Any = contextlib.nullcontext()
    if env.device.platform != "cpu":
        waits = wait_scope("rl.jax.evaluate", "whether every episode has ended, once per chunk of steps")
    with waits, env._dev():
        instance_of = jax.device_put(pairs.instance_of, env.device)
        policy_key = _policy_key(seed)

        def step(carry: Any, t: Any, given: Any) -> tuple[Any, Any]:
            state, obs, pair, waiting = carry
            overflow = jnp.int32(0)
            if env.observation_encoders is not None:
                overflow = jnp.stack([words[5, 0] != 0 for words in _sizes(obs.encoding)]).any().astype(jnp.int32)
            action = None
            if policy is not None:
                action = _acted(env, policy(obs, jax.random.fold_in(policy_key, t)), n, "evaluate")[0]
            state, _, _, _, _, info = env._step(seed, state, action, None, None, given, False, False, False)
            record = jnp.stack([
                pair, info["outcome"].astype(jnp.int32), info["schema"], info["final_steps"],
                jax.lax.bitcast_convert_type(info["final_return"], jnp.int32),
                jax.lax.bitcast_convert_type(info["cost"], jnp.int32) if costs else jnp.zeros(n, jnp.int32),
                jnp.broadcast_to(overflow, (n,)),
            ], axis=1)
            record = jnp.concatenate((record, info["binding"]), axis=1)
            # ended environments take the next pairs, in environment order
            ended = (info["outcome"] != 0) & (pair >= 0)
            number = waiting + jnp.cumsum(ended.astype(jnp.int32)) - 1
            fresh = ended & (number < pairs.count)
            pair = jnp.where(fresh, number, jnp.where(ended, -1, pair))
            waiting = waiting + ended.sum(dtype=jnp.int32)
            state, obs = env.reset_where(state, fresh, instance_of[jnp.maximum(pair, 0)], inputs=given)
            return (state, obs, pair, waiting), record

        @jax.jit
        def steps(carry: Any, start: Any, given: Any) -> tuple[Any, Any]:
            return jax.lax.scan(lambda c, t: step(c, t, given), carry, start + jnp.arange(chunk))

        state, obs = env.reset(seed, pairs.first_ids, first_env=first_env, inputs=inputs)
        carry = (state, obs, jax.device_put(pairs.first.astype("int32"), env.device),
                 jax.device_put(jnp.int32(min(n, pairs.count)), env.device))
        start = 0
        while not pairs.done:
            carry, records = steps(carry, jnp.int32(start), inputs)
            pairs.add(to_numpy("rl.jax.evaluate", "whether every episode has ended", records))
            start += chunk
    return pairs.result(env.label_width)
