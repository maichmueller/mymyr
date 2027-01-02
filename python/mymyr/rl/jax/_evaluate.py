"""Evaluating a policy in the functional environment: a compiled chunk of steps, read once per call."""

import contextlib
import functools
import time
from collections.abc import Callable
from typing import Any, Optional

import jax
import jax.numpy as jnp

from mymyr._waits import to_numpy, wait_scope
from mymyr.rl import _evaluate as core

from ._env import Env, Observation
from ._rollout import _acted, _policy_key, _sizes

__all__ = ["Evaluator", "evaluate"]


class Evaluator:
    """:func:`evaluate` built once and called often, for a policy that is evaluated as it is trained::

        evaluator = mymyr.rl.jax.Evaluator(table, policy, max_steps=100, episodes=4)
        for update in range(updates):
            params = learn(params)
            if update % 100 == 0:
                print(evaluator(params).coverage)

    ``policy(params, obs, key)`` gets the pytree ``params`` of the call, the :class:`Observation` and the key of the
    step (that of :func:`evaluate`), and returns what the policy of :func:`evaluate` returns; ``None`` is the random
    policy, which reads no parameters. The other arguments are those of :func:`evaluate`.

    ``evaluator(params, *, seed=0, inputs=None)`` runs every pair (instance, episode) once and returns their
    :class:`mymyr.rl.Evaluation`: the result of ``evaluate`` with that ``seed``, ``inputs`` and a policy
    ``lambda obs, key: policy(params, obs, key)``. ``params`` is any pytree that a jitted function takes (None for a
    policy without parameters); it is moved to the environments' device if it is elsewhere.

    The chunk of steps is one jitted function of the evaluator, compiled by its first call. Later calls with parameters
    and inputs of the same pytree structure, shapes and dtypes compile nothing, whatever their values and the seed. The
    policy's Python code runs while JAX traces it, so what it reads besides its arguments (globals, the closure) is
    frozen then: pass what changes in ``params``."""

    def __init__(self, table: Any, policy: Optional[Callable[[Any, Observation, Any], Any]], *, episodes: int = 1,
                 max_steps: Any, num_envs: Optional[int] = None, observation: Any = None, chunk: int = 32,
                 costs: bool = True, part: Optional[tuple[int, int]] = None, **options: Any) -> None:
        chunk = int(chunk)
        if chunk < 1:
            raise ValueError(f"mymyr: evaluate: chunk must be at least 1, not {chunk}")
        if "labels" in options:
            raise ValueError("mymyr: evaluate: the result records the labels of the actions and takes no labels=; "
                             "leave it out")
        pairs = core.Pairs(table, episodes, max_steps, num_envs, costs, options, part)
        n, count = pairs.num_envs, pairs.count
        r, parts = pairs.part
        given = dict(options)  # (with first_env, which the calls' pairs take too)
        options.pop("first_env", None)  # an argument of the reset
        env = Env(pairs.table, sampler=None, autoreset=False, max_steps=max_steps, observation=observation,
                  costs=costs, **options)
        if env.observation_encoders is not None and env.obs_capacities is None:
            raise ValueError("mymyr: evaluate: encoded observations need obs_capacities (the steps are compiled)")
        self._env, self._first_env, self._chunk = env, pairs.first_env, chunk
        chance, base = pairs.chance, pairs.base
        # the records of one call
        self._pairs = functools.partial(core.Pairs, pairs.table, episodes, max_steps, n, costs, given, part)
        with env._dev():
            instance_of = jax.device_put(pairs.instance_of, env.device)

        def step(params: Any, key: Any, carry: Any, t: Any, given: Any) -> tuple[Any, Any]:
            state, obs, pair, waiting = carry
            overflow = jnp.int32(0)
            if env.observation_encoders is not None:
                overflow = jnp.stack([words[5, 0] != 0 for words in _sizes(obs.encoding)]).any().astype(jnp.int32)
            action = None
            if policy is not None:
                noise = jax.random.fold_in(key, t)
                if parts > 1:  # the observations have no environment ids: the key is what keeps the parts' draws apart
                    noise = jax.random.fold_in(noise, r)
                action = _acted(env, policy(params, obs, noise), n, "evaluate")[0]
            state, _, _, _, _, info = env._step(key, state, action, None, None, given, False, False, False)
            record = jnp.stack([
                pair, info["outcome"].astype(jnp.int32), info["schema"], info["final_steps"],
                jax.lax.bitcast_convert_type(info["final_return"], jnp.int32),
                jax.lax.bitcast_convert_type(info["cost"], jnp.int32) if costs else jnp.zeros(n, jnp.int32),
                jnp.broadcast_to(overflow, (n,)),
            ], axis=1)
            record = jnp.concatenate((record, info["binding"]) + ((info["drawn"][:, None],) if chance else ()), axis=1)
            # ended environments take the next pairs, in environment order
            ended = (info["outcome"] != 0) & (pair >= 0)
            number = waiting + jnp.cumsum(ended.astype(jnp.int32)) - 1
            fresh = ended & (number < count)
            pair = jnp.where(fresh, number, jnp.where(ended, -1, pair))
            waiting = waiting + ended.sum(dtype=jnp.int32)
            if chance:  # the new pairs' own env ids (core.Pairs.streams), their draws from 0
                ids = jnp.uint32(base + r) + pair.astype(jnp.uint32) * jnp.uint32(parts)
                state = state._replace(env_ids=jnp.where(fresh, ids, state.env_ids),
                                       draws=jnp.where(fresh[:, None], 0, state.draws))
            state, obs = env.reset_where(state, fresh, instance_of[jnp.maximum(pair, 0)], inputs=given)
            return (state, obs, pair, waiting), record

        @jax.jit
        def steps(params: Any, key: Any, carry: Any, start: Any, given: Any) -> tuple[Any, Any]:
            return jax.lax.scan(lambda c, t: step(params, key, c, t, given), carry, start + jnp.arange(chunk))

        self._steps = steps

    def __call__(self, params: Any, *, seed: int = 0, inputs: Any = None) -> core.Evaluation:
        """The evaluation of the policy with the parameters ``params``; see the class."""
        return self._run(params, seed, inputs, time.perf_counter())

    def _run(self, params: Any, seed: int, inputs: Any, start_time: float) -> core.Evaluation:
        """A call whose ``seconds`` count from ``start_time``."""
        env, pairs = self._env, self._pairs()
        pairs.start = start_time
        seed = int(seed)
        waits: Any = contextlib.nullcontext()
        if env.device.platform != "cpu":
            waits = wait_scope("rl.jax.evaluate", "whether every episode has ended, once per chunk of steps")
        with waits, env._dev():
            key = _policy_key(seed)  # the steps' seed too: the key's seed is `seed`
            params = jax.device_put(params, env.device)
            state, obs = env.reset(key, pairs.first_ids, first_env=self._first_env, inputs=inputs)
            if pairs.chance:
                ids = jax.device_put(pairs.streams(pairs.first), env.device)
                state = state._replace(env_ids=ids)
            carry = (state, obs, jax.device_put(pairs.first.astype("int32"), env.device),
                     jax.device_put(jnp.int32(min(pairs.num_envs, pairs.count)), env.device))
            start = 0
            try:
                while not pairs.done:
                    carry, records = self._steps(params, key, carry, jnp.int32(start), inputs)
                    pairs.add(to_numpy("rl.jax.evaluate", "whether every episode has ended", records))
                    start += self._chunk
            finally:
                # what the steps on a device only mark, a numeric value that is not an int32 among it; read by the call
                # that met it, also one that raises, as the environments keep it until it is read
                env.check_errors()
        return pairs.result(env.label_width, seed)


def evaluate(table: Any, policy: Optional[Callable[[Observation, Any], Any]], *, episodes: int = 1,
             max_steps: Any, num_envs: Optional[int] = None, seed: int = 0, observation: Any = None,
             chunk: int = 32, costs: bool = True, inputs: Any = None, **options: Any) -> core.Evaluation:
    """:func:`mymyr.rl.evaluate` in the functional environment :class:`Env`, on the CPU or a CUDA device (``device=``):
    every pair (instance, episode) exactly once.

    ``policy(obs, key)`` is that of :meth:`Env.rollout`: it returns the actions, with ``actions="label"`` the labels
    (schema, binding), with or without extras (ignored); ``None`` is the random policy (not with labels). The key of
    step t is ``fold_in(key(seed), t)``, and in part r of R > 1 parts ``fold_in(fold_in(key(seed), t), r)``, so that
    a policy that draws from it draws differently in every part. ``observation``, ``obs_capacities`` (required with an
    observation: the steps are compiled), ``obs_actions`` and the other ``options`` are those of :class:`Env`, and
    ``first_env`` that of :meth:`Env.reset`. ``inputs`` holds the arrays of external inputs, those of
    :meth:`Env.rollout`: the same in every step, row ``i`` for environment ``i`` whatever pair it runs. ``chunk`` steps
    are one compiled function, and the loop reads the device once after it, to see whether all pairs have ended; up to
    ``chunk - 1`` steps run past the last end. At the end it reads the environments' errors
    (:meth:`Env.check_errors`), so that it raises OverflowError for a numeric value that is not an int32 on a CUDA
    device (JAX's own error type on the CPU). An observation that exceeds ``obs_capacities`` raises ValueError.
    ``part=(r, R)`` runs one part of the evaluation, as in :func:`mymyr.rl.evaluate`, and
    :meth:`mymyr.rl.Evaluation.merge` joins the parts.

    Every call compiles its steps: :class:`Evaluator` compiles them once, for a policy that takes its parameters as an
    argument.
    """
    start = time.perf_counter()
    acting = None if policy is None else (lambda params, obs, key: policy(obs, key))
    evaluator = Evaluator(table, acting, episodes=episodes, max_steps=max_steps, num_envs=num_envs,
                          observation=observation, chunk=chunk, costs=costs, **options)
    return evaluator._run(None, seed, inputs, start)
