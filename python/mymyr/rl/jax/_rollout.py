"""Rollouts of the functional environment: K steps with a policy as one ``lax.scan``, the body of ``Env.rollout``."""

import operator
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr.rl._ops import host_array

from ._expand import where_its_arrays_are
from ._varying import renews_empty_results, varying

if TYPE_CHECKING:
    from ._env import Env, EnvState, Observation

__all__ = ["Rollout"]


class Rollout(NamedTuple):
    """The outputs of the K steps of ``Env.rollout``, stacked over the steps ([K, N, ...]): a pytree with the field
    names of ``mymyr.rl.torch.Rollout``.

    Step k acts on the observation after step k - 1 (``initial`` for k = 0): ``action[k]`` and ``extras[...][k]`` belong
    to that observation, every other field to the transition and the observation after it. :meth:`observed` lines the
    observations up with the actions.

    With an observation encoder, ``obs`` holds the encodings of the observations after the K steps and ``final_obs``
    those of the reached states before the autoreset (with ``final=True``): a ``JaxFlatBatch`` (over a suite of several
    domains a ``SuiteObservation``) whose arrays all lead with K; ``jax.tree.map(lambda x: x[k], rollout.obs)`` is step
    k's. With ``obs_actions``, ``obs_actions`` holds likewise the expansion rows of the action entities of ``obs`` and
    with visited tables ``action_visited`` which targets were visited. With ``record_obs=False`` these four are None,
    and so is ``initial.encoding``: ``states``, ``task_ids``, the goal masks and ``inputs`` encode again to the same
    arrays.

    With ``actions="label"`` the policy's labels are ``action_schema`` and ``action_binding`` (with as many columns as
    the policy returns) and ``action`` is None; ``schema`` and ``binding`` are those of the steps taken.

    With an observation encoder, ``obs_sizes`` holds the size words of the K + 1 observations' encodings, recorded or
    not, as ``JaxFlatBatch.device_sizes`` has them: row 0 for ``initial``, row k + 1 for the observation after step k.
    ``obs_sizes[:, 5, 0]`` are the overflow flags: a nonzero one says that the policy (or ``bootstrap``) saw an all-zero
    batch. The row of an observation that neither of them reads and that is not recorded is zero."""

    action: Any  # int32 [K, N]: the policy's actions (None: the random policy, or label mode)
    reward: Any  # float32 [K, N]
    terminated: Any  # bool [K, N]
    truncated: Any  # bool [K, N]
    goal: Any  # bool [K, N]
    invalid: Any  # bool [K, N]
    schema: Any  # int32 [K, N]
    binding: Any  # int32 [K, N, label_width] (labels=True, else None)
    final_states: Any  # uint32 [K, N, 2 row_words] with final=True, else None
    outcome: Any  # uint8 [K, N]: how each step ended its episode (rl.Outcome), 0: not
    final_task_ids: Any  # int32 [K, N]: the instance each step was taken in
    final_steps: Any  # int32 [K, N]: the episode's steps up to each step, before its autoreset
    final_return: Any  # float32 [K, N]: the sum of the episode's rewards up to each step, before its autoreset
    cost: Any  # float32 [K, N]: the cost of each step's action (costs=True, else None)
    final_cost: Any  # float32 [K, N]: the sum of the episode's costs up to each step (likewise)
    count: Any  # int32 [K, N]: successors after each step
    states: Any  # uint32 [K, N, 2 row_words]
    task_ids: Any  # int32 [K, N]
    goal_pos: Any  # uint32 [K, N, 2 words] with goals=True, else [K, N, 0]
    goal_neg: Any
    at_goal: Any  # bool [K, N]: the observed state after each step is a goal
    obs: Any = None  # the encoded observations after the steps
    final_obs: Any = None  # the encoded final observations (final=True)
    revisited: Any = None  # bool [K, N]: false when visit tracking is disabled
    action_schema: Any = None  # int32 [K, N]: the policy's labels in label mode
    action_binding: Any = None  # int32 [K, N, L]: their bindings (L: the policy's binding columns)
    obs_actions: Any = None  # the observations' action rows (obs_actions=True)
    action_visited: Any = None  # Observation.action_visited after each step (track_visited, obs_actions)
    initial: Any = None  # the Observation before step 0
    inputs: Any = None  # the input providers' arrays [K, N, ...] of the K observations (obs_inputs)
    final_inputs: Any = None  # those of the final observations (obs_inputs, final=True)
    extras: Any = None  # the policy's extras, {name: [K, N, ...]} (None: it returns none)
    bootstrap: Any = None  # what ``bootstrap`` returned for the observation after the last step
    obs_sizes: Any = None  # uint32 [K + 1, 6 + ..., 2]: the observations' size words (a tuple per domain of a suite)
    final_start_ids: Any = None  # int32 [K, N]: the bank entry each step's episode began from (starts=, else None)
    final_start_length: Any = None  # int32 [K, N]: that entry's length (likewise)
    drawn: Any = None  # int32 [K, N]: the drawn outcomes (probabilistic tasks, else None; -1: no move)

    @renews_empty_results
    @where_its_arrays_are
    def observed(self, rows: Any = None) -> "Observation":
        """The K observations that the policy acted on (``initial``, then those after steps 0 .. K - 2) as one
        Observation of K * N rows in step order: row ``k * N + i`` is environment i before step k, the row of
        ``action.reshape(-1)`` and of every extra. ``rows`` (integers, a negative one counting from the end, or a slice)
        takes a minibatch, whose cost does not depend on the length of the rollout; under ``jit`` too. ``encoding``,
        ``actions`` and ``action_visited`` are None: encode ``states``, ``task_ids``, the goal masks and ``inputs``."""
        from ._env import Observation

        steps, n = self.reward.shape
        if rows is not None:
            rows = jnp.arange(steps * n)[rows] if isinstance(rows, slice) else jnp.asarray(
                rows if isinstance(rows, jax.Array) else host_array(rows, "rows"))
            if not jnp.issubdtype(rows.dtype, jnp.integer):
                raise ValueError(f"mymyr: observed: rows must be integers or a slice, not {rows.dtype}")
            rows = jnp.where(rows < 0, rows + steps * n, rows)

        def take(first: Any, later: Any) -> Any:
            if rows is None:
                return jnp.concatenate((first[None], later[:-1])).reshape((steps * n, *first.shape[1:]))
            if steps == 1:
                return first[rows]
            at = rows - n
            where = (at < 0).reshape(rows.shape + (1,) * (first.ndim - 1))
            return jnp.where(where, first[jnp.minimum(rows, n - 1)], later[jnp.maximum(at, 0) // n, rows % n])

        start = self.initial
        fields = ("states", "count", "task_ids", "goal_pos", "goal_neg", "at_goal")
        return Observation(*(take(getattr(start, name), getattr(self, name)) for name in fields),
                           inputs=None if self.inputs is None else jax.tree.map(take, start.inputs, self.inputs))


def _policy_key(key: Any) -> Any:
    """The key that a policy's keys are folded from: ``key`` of the steps, for a seed the key with that seed."""
    from ._env import key_seed

    if isinstance(key, (int, np.integer)) or (jnp.ndim(key) == 0 and jnp.issubdtype(key.dtype, jnp.integer)):
        return jax.random.wrap_key_data(key_seed(key)[::-1], impl="threefry2x32")
    key = jnp.asarray(key)
    if key.ndim != (0 if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else 1):
        raise ValueError(f"mymyr: Env.rollout: a policy needs one key, not keys of shape {list(key.shape)}")
    return key


def _described(value: Any) -> str:
    shape = getattr(value, "shape", None)
    return type(value).__name__ if shape is None else f"{value.dtype} {list(shape)}"


def _acted(env: "Env", acted: Any, n: int, call: str) -> tuple[Any, Optional[dict]]:
    """The actions (int32 [N]; in label mode the labels (schema [N], binding [N, L])) and the extras (None: none) that
    a policy returned, checked."""
    from ._env import _actions

    action, extras = acted, {}
    if isinstance(acted, tuple) and len(acted) == 2 and isinstance(acted[1], Mapping):
        action, extras = acted
    if env.actions == "label":
        if not isinstance(action, tuple) or len(action) != 2:
            raise ValueError(f"mymyr: {call}: a label mode policy returns (schema, binding), or ((schema, binding), "
                             f"extras) with a dict of extras, not {_described(action)}")
        schema, binding = _actions(action[0], "schema"), _actions(action[1], "binding")
        if schema.shape != (n,):
            raise ValueError(f"mymyr: {call}: the policy's schema must have shape [{n}], not {list(schema.shape)}")
        if binding.ndim != 2 or binding.shape[0] != n:
            raise ValueError(f"mymyr: {call}: the policy's binding must have shape [{n}, L], not {list(binding.shape)}")
        if binding.shape[1] < env.label_width:
            raise ValueError(f"mymyr: {call}: the policy's binding must have at least the {env.label_width} columns of "
                             f"the largest schema arity, not {binding.shape[1]}")
        action = (schema, binding)
    else:
        if isinstance(action, (tuple, list, Mapping)) or action is None:
            raise ValueError(f"mymyr: {call}: the policy returns its actions, or (actions, extras) with a dict of "
                             f"extras, not {_described(action)}")
        action = _actions(action)
        if action.shape != (n,):
            raise ValueError(f"mymyr: {call}: the policy's actions must have shape [{n}], not {list(action.shape)}")
    for name, value in extras.items():
        if jnp.shape(value)[:1] != (n,):
            raise ValueError(f"mymyr: {call}: the policy's extra {name!r} must be an array of shape [{n}, ...], "
                             f"not {_described(value)}")
    return action, {name: jnp.asarray(value) for name, value in extras.items()} or None


def _sizes(encoding: Any) -> tuple:
    """The size words of the batches of an observation."""
    return tuple(batch.device_sizes for batch in getattr(encoding, "batches", (encoding,)))


def rollout(env: "Env", key: Any, state: "EnvState", steps: int, policy: Optional[Callable], next_ids: Any,
            instance_thresholds: Any, inputs: Any, final: bool, record_obs: bool, bootstrap: Optional[Callable],
            bank: Any, name: str) -> tuple["EnvState", Rollout]:
    """The body of :meth:`Env.rollout`; ``next_ids`` (the argument ``name``) and ``bank`` as for ``Env._step``."""
    call = "Env.rollout"
    steps = operator.index(steps)
    if steps <= 0:
        raise ValueError(f"mymyr: {call}: steps must be positive, not {steps}")
    env._one_of(instance_thresholds, next_ids, name)
    acting, n = policy is not None, state.task_ids.shape[0]
    labels = env.actions == "label"
    if labels and not acting:
        raise ValueError(f"mymyr: {call}: label mode has no random policy; pass a policy returning (schema, binding)")
    encoders = env.observation_encoders
    if encoders is not None and env.obs_capacities is None and (record_obs or acting or bootstrap is not None):
        raise ValueError(f"mymyr: {call}: encoded observations need obs_capacities (a scan has arrays of fixed shapes)")
    with env._reading(call, key, state, next_ids, instance_thresholds, inputs, bank), env._dev():
        ids = None if next_ids is None else env._checked(next_ids, name, starts=env.num_starts > 0)
        if ids is not None and ids.shape not in ((n,), (steps, n)):
            raise ValueError(f"mymyr: {call}: {name} must have shape [{n}] or [{steps}, {n}], not {list(ids.shape)}")
        policy_key = _policy_key(key) if acting else None
        # in shard_map: the scan's state varies over all axes that the state or a per-device argument does
        state = varying(state, key, ids, instance_thresholds, inputs, bank)
        encode = record_obs or acting  # in every step; without either only what bootstrap reads
        first = env._observed(state, inputs, encode)
        ids_of_steps = ids if ids is not None and ids.ndim == 2 else None

        def body(carry: Any, x: Any) -> tuple[Any, Any]:
            state, obs = carry
            k, own_ids = x
            action = extras = None
            if acting:
                action, extras = _acted(env, policy(obs, jax.random.fold_in(policy_key, k)), n, call)
            if ids_of_steps is None:
                own_ids = ids
            state, obs, reward, terminated, truncated, info = env._step(
                key, state, action, own_ids, instance_thresholds, inputs, final, encode, encode_final=record_obs,
                bank=bank, name=name)
            out = dict(info, action=None if labels else action, extras=extras, reward=reward, terminated=terminated,
                       truncated=truncated)
            if labels:
                out["action_schema"], out["action_binding"] = action
            out["observation"] = obs if record_obs else obs._replace(encoding=None, actions=None, action_visited=None)
            if encode and encoders is not None:
                out["sizes"] = _sizes(obs.encoding)
            return (state, obs if acting else None), out

        (state, last), out = jax.lax.scan(body, (state, first if acting else None), (jnp.arange(steps), ids_of_steps))
        obs = out["observation"]
        value = None
        if bootstrap is not None:
            if not acting:
                last = jax.tree.map(lambda x: x[-1], obs) if record_obs else env._observed(state, inputs)
            value = bootstrap(last)
        sizes: Any = None
        if encoders is not None and env.obs_capacities is not None:
            from mymyr.encoding._device import size_width

            def row(encoding: Any) -> tuple:
                """The size words of one observation, zero for one that is not encoded."""
                if encoding is None:
                    return tuple(jnp.zeros((1, size_width(e), 2), jnp.uint32) for e in encoders)
                return tuple(words[None] for words in _sizes(encoding))

            between = (tuple(words[:-1] for words in out["sizes"]) if encode else
                       tuple(jnp.zeros((steps - 1, size_width(e), 2), jnp.uint32) for e in encoders))
            end = (tuple(words[-1:] for words in out["sizes"]) if record_obs
                   else row(None if bootstrap is None else last.encoding))
            sizes = tuple(jnp.concatenate(parts) for parts in zip(row(first.encoding), between, end, strict=True))
            sizes = sizes if len(encoders) > 1 else sizes[0]
        if not record_obs:
            first = first._replace(encoding=None, actions=None, action_visited=None)
    fields = ("reward", "terminated", "truncated", "goal", "invalid", "schema", "binding", "final_states", "outcome",
              "final_task_ids", "final_steps", "final_return", "cost", "final_cost")
    return state, Rollout(
        out["action"], *(out.get(name) for name in fields), obs.count, obs.states, obs.task_ids, obs.goal_pos,
        obs.goal_neg, obs.at_goal, obs.encoding, out.get("final_obs"), out["revisited"], out.get("action_schema"),
        out.get("action_binding"), obs.actions, obs.action_visited, first, obs.inputs, out.get("final_inputs"),
        out["extras"], value, sizes, out.get("final_start_ids"), out.get("final_start_length"), out.get("drawn"),
    )  # fmt: skip
