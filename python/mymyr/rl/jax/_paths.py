"""``Env.step_path``: steps along a path of actions, over the step and restore of the environments."""

from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from mymyr.rl._labels import NARROW_BINDING
from mymyr.rl._ops import host_array
from mymyr.rl._paths import PathStep, check_gamma, factor, path_length

from . import _state
from ._varying import varying

if TYPE_CHECKING:
    from ._env import Env, EnvState

__all__: list[str] = []


def step_path(env: "Env", state: "EnvState", schema: Any, binding: Any, index: Any, length: Any, gamma: Any,
              next_ids: Any, instance_thresholds: Any, final: bool, bank: Any, name: str, key: Any
              ) -> tuple["EnvState", PathStep]:
    """The body of :meth:`Env.step_path`; ``next_ids`` (the argument ``name``) and ``bank`` as for ``Env._step``."""
    from ._env import _actions

    call = "Env.step_path"
    gamma, final = check_gamma(call, gamma), bool(final)
    n = state.task_ids.shape[0]
    labelled = env.actions == "label"
    if labelled:  # the arrays of the other mode are not read
        index = None
    else:
        schema = binding = None
    schema, binding, index, length = (x if x is None or isinstance(x, jax.Array) else host_array(x, name)
                                      for x, name in ((schema, "schema"), (binding, "binding"), (index, "index"),
                                                      (length, "length")))
    T = path_length(call, n, labelled, schema, binding, index, length)
    if labelled and binding.shape[2] < env.label_width:
        raise ValueError(NARROW_BINDING)
    env._one_of(instance_thresholds, next_ids, name)
    if env.probabilistic and not labelled and T > 1:  # an index would name a successor of a state that chance decides
        raise ValueError(f"mymyr: {call}: the tasks are probabilistic: a path of successor indices has one step "
                         "(T = 1); actions='label' takes the actions of longer paths")
    if env.probabilistic and key is None:
        raise ValueError(f"mymyr: {call}: the tasks are probabilistic: the steps draw outcomes under key=")
    traced = any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(
        (state, schema, binding, index, length, next_ids, instance_thresholds, bank, key)))
    with env._dev():
        if labelled:
            schema, binding = _actions(schema, "schema"), _actions(binding, "binding")
        else:
            index = _actions(index)
        if isinstance(length, np.ndarray):
            length = np.clip(length, 0, T).astype(np.int32)
        length = jnp.asarray(length)
        if length.dtype.itemsize < 4:
            length = length.astype(jnp.int32)  # (clipped in a narrower dtype, T could wrap)
        length = jnp.clip(length, 0, T).astype(jnp.int32)
        if next_ids is not None:
            next_ids = env._checked(next_ids, name, starts=env.num_starts > 0)
        factors = jnp.asarray(np.array([factor(gamma, k) for k in range(T)], np.float32))

        def zeros(dtype: Any) -> jax.Array:
            return jnp.zeros(n, dtype)

        sums = {
            "reward": zeros(jnp.float32), "steps": zeros(jnp.int32), "over": zeros(jnp.bool_),
            **{name: zeros(jnp.bool_) for name in ("terminated", "truncated", "goal", "invalid")},
            "outcome": zeros(jnp.uint8), "final_task_ids": state.task_ids, "final_steps": state.steps,
            "final_return": state.episode_return,
        }  # fmt: skip
        if env.costs:
            sums.update(cost=zeros(jnp.float32), final_cost=state.episode_cost)
        if env.num_starts:
            sums.update(final_start_ids=state.start_ids, final_start_length=state.start_length)
        if env.probabilistic:
            sums["drawn"] = jnp.full(n, -1, jnp.int32)
        if final:
            sums["final_states"] = state.states

        def one(carry: tuple, k: Any) -> tuple:
            """One step of every environment; those whose path is over keep their rows."""
            state, sums = carry
            moving = ~sums["over"] & (length > k)
            if labelled:
                action = (jnp.where(moving, schema[:, k], -1), binding[:, k])
            else:
                action = jnp.where(moving, index[:, k], -1)
            stepped, _, reward, terminated, truncated, info = env._step(
                0 if key is None else key, state, action, next_ids, instance_thresholds, None, final,
                encode=False, encode_final=False, observe=False, bank=bank, name=name)  # (with given actions the key
                # draws nothing but the outcomes)
            state = _state.restore(env, stepped, state, None, ~moving, True)

            def took(name: str, value: jax.Array) -> jax.Array:
                old = sums[name]
                return jnp.where(moving.reshape((n,) + (1,) * (old.ndim - 1)), value, old)

            new = {
                # (the barrier keeps XLA from fusing the product and the sum into one rounding)
                "reward": took("reward", sums["reward"] + jax.lax.optimization_barrier(reward * factors[k])),
                "steps": sums["steps"] + moving,
                "over": sums["over"] | (moving & (terminated | truncated | info["invalid"])),
                "terminated": took("terminated", terminated), "truncated": took("truncated", truncated),
                **{name: took(name, info[name]) for name in (
                    "goal", "invalid", "outcome", "final_task_ids", "final_steps", "final_return")},
            }  # fmt: skip
            if env.costs:
                new.update(cost=took("cost", sums["cost"] + info["cost"]), final_cost=took("final_cost",
                                                                                            info["final_cost"]))
            if env.num_starts:
                new.update({key: took(key, info[key]) for key in ("final_start_ids", "final_start_length")})
            if env.probabilistic:
                new["drawn"] = took("drawn", info["drawn"])
            if final:
                new["final_states"] = took("final_states", info["final_states"])
            return (state, new), None

        # in shard_map: the carry varies over all axes that the paths do
        carry = varying((state, sums), schema, binding, index, length, next_ids, instance_thresholds, bank, key)
        if traced:
            carry, _ = jax.lax.scan(one, carry, jnp.arange(T))
        else:  # a scan of this function would be compiled anew in every call
            for k in range(T):
                carry, _ = one(carry, k)
    state, sums = carry
    return state, PathStep(**{name: sums.get(name) for name in PathStep._fields})
