"""Saved states of environments: their columns by name, and the layout, which says what environments they fit.

The columns have the names of the environments' arrays (``states``, ``task_ids``, ``steps``, ``draws``, ...) on every
backend, those of the input providers ``inputs.task``, ``inputs.<input name>.count`` and so on. A snapshot holds all of
them; a state dict leaves out those that follow from the others (:data:`DERIVED`) and has the seed, the distribution of
the instances and the layout beside them, so that it can be loaded on another device.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from mymyr._waits import on_device
from mymyr.rl._ops import host_array

__all__ = ["EnvSnapshot"]

#: The columns that an environment recomputes from the others: successor counts, goal flags and the device's cache.
DERIVED = ("count", "at_goal", "counts", "views")


@dataclass(frozen=True, eq=False, repr=False)
class EnvSnapshot:
    """A copy of the state of environments in NumPy arrays, which ``CpuEnvPool.snapshot`` makes and
    ``CpuEnvPool.restore`` continues from (``HostInputs.snapshot`` and ``restore`` for its providers)."""

    rows: int  #: the number of environments
    arrays: dict[str, np.ndarray]  #: the columns by name, each [rows, ...]
    layout: dict[str, Any]  #: what the environments have in common that the rows fit

    def __repr__(self) -> str:
        return f"EnvSnapshot(rows={self.rows}, arrays={sorted(self.arrays)})"


def layout_of(env: Any, *, goals: bool, actions: str, visited: int,
              inputs: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """The layout of the states of ``env`` (a native environment or a pool) with the providers' ``inputs``
    (``mymyr.rl._inputs.inputs_layout``): plain values. Rewards, step limits and dead-end options are not in it: they do
    not change what a state means."""
    starts = getattr(env, "num_starts", 0)  # a bank of starts, where the environments have one
    return {
        "table": env.fingerprint, "words": env.row_words - env.numeric_words, "numeric_words": env.numeric_words,
        "goals": bool(goals), "track_visited": int(visited), "actions": actions, "autoreset": env.autoreset,
        "costs": env.costs, "obs_inputs": dict(inputs or {}), **({"starts": int(starts)} if starts else {}),
    }


def _difference(saved: Mapping[str, Any], own: Mapping[str, Any], prefix: str = "") -> Optional[str]:
    """The first entry of a layout in which ``saved`` differs from ``own``, with both values; None: they agree."""
    for name in [*own, *(name for name in saved if name not in own)]:
        there, here = saved.get(name), own.get(name)
        if there == here:
            continue
        if isinstance(there, Mapping) and isinstance(here, Mapping):
            return _difference(there, here, f"{prefix}{name}.")
        what = " (the fingerprint of the tasks)" if name == "table" else ""
        return f"'{prefix}{name}'{what} is {there!r} there and {here!r} here"
    return None


def check_layout(call: str, saved: Any, own: Mapping[str, Any], *, cache: Optional[Mapping[str, Any]] = None,
                 other: str = "") -> None:
    """ValueError that names the first difference between the layout ``saved`` of a state given to ``call`` and the
    environment's ``own``. ``cache``: of a state that holds the derived columns, what they depend on (the entry
    ``cache`` of its layout); ``other`` says what carries a state over to environments that differ in it."""
    if not isinstance(saved, Mapping):
        raise ValueError(f"mymyr: {call}: the state has no layout, a dict (it is no state of an environment)")
    saved = dict(saved)
    kept = saved.pop("cache", None)
    if difference := _difference(saved, own):
        raise ValueError(f"mymyr: {call}: the state is one of other environments: {difference}")
    if cache is not None and (difference := _difference(kept or {}, cache)):
        raise ValueError(f"mymyr: {call}: the state has the successor counts and caches of other environments: "
                         f"{difference}{other}")


def saved_columns(call: str, state: Any, names: list[str]) -> dict[str, Any]:
    """The columns ``names`` of the state dict ``state``; ValueError for one that is missing."""
    if not isinstance(state, Mapping):
        raise TypeError(f"mymyr: {call} takes the dict of a state_dict(), not {type(state).__name__}")
    if missing := [name for name in names if name not in state]:
        raise ValueError(f"mymyr: {call}: the state has no {', '.join(map(repr, missing))}")
    return {name: state[name] for name in names}


def check_rows(call: str, rows: int, num_envs: int, indexed: bool, envs: str = "environments") -> None:
    """ValueError unless ``num_envs`` environments can continue from the ``rows`` rows of a snapshot: by an index
    (``indexed``) from any number of rows, else row by row."""
    if not indexed and rows != num_envs:
        raise ValueError(f"mymyr: {call}: a snapshot of {rows} rows needs an index [{num_envs}], the row that each of "
                         f"the {num_envs} {envs} continues from")
    if num_envs and not rows:
        raise ValueError(f"mymyr: {call}: the snapshot has no rows to continue {num_envs} {envs} from")


def row_index(index: Any) -> Optional[np.ndarray]:
    """The argument ``index`` of a host restore as int64 (None: none); TypeError for other values than integers
    and for an array on a device."""
    if index is None:
        return None
    if on_device(index):
        raise TypeError("mymyr: 'index' must be a host array, as the snapshot's arrays")
    rows = host_array(index, "index")
    if rows.size and rows.dtype.kind not in "iu":
        raise TypeError(f"mymyr: index must have integers, the rows to continue from, not {rows.dtype}")
    return rows.astype(np.int64)


# ------------------------------------------------------------------------------------------------ CpuEnvPool


def _pool_layout(pool: Any) -> dict[str, Any]:
    return layout_of(pool, goals=pool.goals, actions=pool.actions, visited=pool.visited_capacity)


def _pool_cache(pool: Any) -> dict[str, Any]:
    return {"witness_pruning": pool.witness_pruning}  # it decides the successor counts


def pool_snapshot(pool: Any) -> EnvSnapshot:
    """``CpuEnvPool.snapshot``."""
    return EnvSnapshot(pool.num_envs, pool._save(), {**_pool_layout(pool), "cache": _pool_cache(pool)})


def pool_restore(pool: Any, snapshot: Any, env_ids: Any, index: Any, rng: bool) -> Any:
    """``CpuEnvPool.restore``."""
    call = "CpuEnvPool.restore"
    if not isinstance(snapshot, EnvSnapshot):
        raise TypeError(f"mymyr: {call} takes a mymyr.rl.EnvSnapshot, not {type(snapshot).__name__}")
    check_layout(call, snapshot.layout, _pool_layout(pool), cache=_pool_cache(pool),
                 other="; state_dict() and load_state_dict() continue a state there")
    rows = row_index(index)
    envs = pool.num_envs if env_ids is None or rows is None else len(rows)
    check_rows(call, snapshot.rows, envs, rows is not None)
    return pool._restore(snapshot.arrays, env_ids, rows, bool(rng))


def pool_state_dict(pool: Any) -> dict[str, Any]:
    """``CpuEnvPool.state_dict``."""
    columns = {name: array for name, array in pool._save().items() if name not in DERIVED}
    return {**columns, **pool._save_starts(), "seed": pool.seed, "instance_thresholds": pool._thresholds(),
            "layout": {"num_envs": pool.num_envs, **_pool_layout(pool)}}


def pool_load_state_dict(pool: Any, state: Any) -> Any:
    """``CpuEnvPool.load_state_dict``."""
    call = "CpuEnvPool.load_state_dict"
    saved = saved_columns(call, state, ["layout", "seed", "instance_thresholds"])
    check_layout(call, saved["layout"], {"num_envs": pool.num_envs, **_pool_layout(pool)})
    columns = {name: value for name, value in state.items() if name not in saved and name not in DERIVED}
    return pool._load(columns, saved["seed"], saved["instance_thresholds"])
