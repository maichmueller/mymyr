"""Environments that continue from saved states: the bodies of ``Env.restore``, ``Env.state_dict`` and
``Env.load_state_dict``. An :class:`~mymyr.rl.jax.EnvState` is a pytree of arrays that nothing changes: keeping one is
a snapshot."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr.rl._inputs import inputs_layout
from mymyr.rl._ops import host_array
from mymyr.rl._state import DERIVED, check_layout, check_rows, layout_of, saved_columns

from . import _ffi
from ._varying import varying

if TYPE_CHECKING:
    from ._env import Env, EnvState

_COUNTERS = ("draws", "reset_counts")


def _named(env: "Env", state: "EnvState") -> tuple[dict[str, Any], Any]:
    """The arrays of ``state`` by column name, the providers' as ``inputs.<...>`` like those of the other backends, and
    the structure to put them together again."""
    recorders = () if env._inputs is None else tuple(a.name for a in env._inputs.recorders)
    leaves, structure = jax.tree_util.tree_flatten_with_path(state)

    def name(path: tuple) -> str:
        parts = [k.name if not isinstance(k, jax.tree_util.SequenceKey) else
                 recorders[k.idx] if k.idx < len(recorders) else str(k.idx) for k in path]
        return ".".join(part for part in parts if part != "rings")

    return {name(path): leaf for path, leaf in leaves}, structure


def _described(x: Any) -> str:
    return f"{x.dtype} [{', '.join(('N', *map(str, x.shape[1:])))}]"


def _index(index: Any, n: int, m: int) -> tuple[Any, Any, Any]:
    """The rows ``index`` of ``m`` to continue ``n`` environments from: int32 within the rows, which of them were, and
    all of them as the uint32 halves of int64 values."""
    if not isinstance(index, jax.Array):
        index = host_array(index, "index")
    if not (np.issubdtype(index.dtype, np.integer) or not index.size):
        raise TypeError(f"mymyr: index must have integers, the rows to continue from, not {index.dtype}")
    if index.shape != (n,):
        raise ValueError(f"mymyr: Env.restore: index must have shape [{n}], not {list(index.shape)}")
    if isinstance(index, np.ndarray):
        index = index.astype(np.int64)
        halves = np.stack([index & 0xFFFFFFFF, (index >> 32) & 0xFFFFFFFF], -1).astype(np.uint32)
        inside = (index >= 0) & (index < m)
        return jnp.asarray(np.where(inside, index, 0).astype(np.int32)), jnp.asarray(inside), jnp.asarray(halves)
    negative = index < 0
    high = ((index >> 32).astype(jnp.uint32) if index.dtype.itemsize == 8
            else jnp.where(negative, jnp.uint32(0xFFFFFFFF), jnp.uint32(0)))
    inside = ~negative & (index < m if m <= jnp.iinfo(index.dtype).max else jnp.ones_like(negative))
    return (jnp.where(inside, index, 0).astype(jnp.int32), inside, jnp.stack([index.astype(jnp.uint32), high], -1))


def restore(env: "Env", state: "EnvState", source: "EnvState", index: Any, mask: Any, rng: bool) -> "EnvState":
    """The body of :meth:`Env.restore`."""
    call = "Env.restore"
    own, structure = _named(env, state)
    saved, other = _named(env, source)
    if structure != other:
        raise ValueError(f"mymyr: {call}: the source is a state of other environments: it has {sorted(saved)}, not "
                         f"{sorted(own)}")
    for name, x in own.items():
        if (there := _described(saved[name])) != (here := _described(x)):
            raise ValueError(f"mymyr: {call}: the source is a state of other environments: '{name}' is {there} there "
                             f"and {here} here")
    n, m = state.task_ids.shape[0], source.task_ids.shape[0]
    check_rows(call, m, n, index is not None)
    kept = {"env_ids", "sampling_seeds", *(() if rng else _COUNTERS)}
    with env._dev():
        if mask is not None:
            mask = jnp.asarray(mask if isinstance(mask, jax.Array) else host_array(mask, "mask"), jnp.bool_)
            if mask.shape != (n,):
                raise ValueError(f"mymyr: {call}: mask must have shape [{n}], not {list(mask.shape)}")
        rows, halves = None, jnp.zeros((0, 2), jnp.uint32)
        taken = mask
        if index is not None:
            rows, taken, halves = _index(index, n, m)
            if mask is not None:
                taken = taken & mask
        if n == 0:
            return state
        if taken is None:
            new = {name: x if name in kept else saved[name] for name, x in own.items()}
            return varying(jax.tree_util.tree_unflatten(structure, new.values()))

        def row(x: Any, there: Any) -> Any:
            return jnp.where(taken.reshape((n,) + (1,) * (x.ndim - 1)), there if rows is None else there[rows], x)

        new = {name: x if name in kept else row(x, saved[name]) for name, x in own.items()}
        # the launch order in the cache of a table of several instances is that of the rows' new places
        if index is not None or (env.num_instances > 1 and _ffi._fast(state.counts)):
            new["task_ids"], new["counts"] = _ffi.env_restored(
                env.handle, new["task_ids"], new["counts"], halves,
                jnp.ones(n, jnp.bool_) if mask is None else mask, m)
        return varying(jax.tree_util.tree_unflatten(structure, new.values()))


def _layout(env: "Env") -> dict[str, Any]:
    return layout_of(env.native, goals=env.goals, actions=env.actions, visited=env.visited_capacity,
                     inputs=inputs_layout(env.input_attachments))


def state_dict(env: "Env", state: "EnvState") -> dict[str, Any]:
    """The body of :meth:`Env.state_dict`."""
    columns, _ = _named(env, state)
    return {**{name: x for name, x in columns.items() if name not in DERIVED}, "layout": _layout(env)}


def load_state_dict(env: "Env", saved: Mapping[str, Any]) -> "EnvState":
    """The body of :meth:`Env.load_state_dict`."""
    call = "Env.load_state_dict"
    check_layout(call, saved_columns(call, saved, ["layout"])["layout"], _layout(env))
    ids = saved_columns(call, saved, ["task_ids"])["task_ids"]
    if len(np.shape(ids)) != 1:
        raise ValueError(f"mymyr: {call}: 'task_ids' must be int32 [N], not of shape {list(np.shape(ids))}")
    n = np.shape(ids)[0]
    like: Any = jax.eval_shape(lambda ids: env._initial(None, ids, 0, bank=env._initial_bank),
                               jax.ShapeDtypeStruct((n,), jnp.int32))
    expected, structure = _named(env, like)
    names = [name for name in expected if name not in DERIVED]
    values = saved_columns(call, saved, names)
    columns: dict[str, Optional[Any]] = dict.fromkeys(expected)
    for name in names:
        x = values[name] if isinstance(values[name], jax.Array) else host_array(values[name], name)
        if x.dtype != expected[name].dtype or x.shape != expected[name].shape:
            raise ValueError(f"mymyr: {call}: '{name}' must be {expected[name].dtype} {list(expected[name].shape)}, "
                             f"not {x.dtype} {list(x.shape)}")
        columns[name] = x
    env._checked(columns["task_ids"], "task_ids")
    if env.num_starts:
        env._checked(columns["start_ids"], "start_ids", starts=True)
    env._reads(call, columns)
    with env._dev():
        for name in names:
            columns[name] = env._placed(columns[name])
        for name in ("counts", "views"):
            columns[name] = jnp.zeros(expected[name].shape, expected[name].dtype)
        # not refresh(): the providers' columns are those of the state
        columns["count"], columns["counts"], columns["views"], columns["at_goal"] = _ffi.env_refresh(
            env.handle, *(columns[name] for name in ("states", "task_ids", "counts", "views", "goal_pos", "goal_neg")))
    return jax.tree_util.tree_unflatten(structure, columns.values())
