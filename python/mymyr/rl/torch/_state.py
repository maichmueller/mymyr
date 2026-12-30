"""Saved states of a BatchedEnv: its columns, :class:`EnvSnapshot`, and the bodies of its ``snapshot``, ``restore``,
``state_dict`` and ``load_state_dict``."""

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch import Tensor

from mymyr._waits import as_tensor, to_device, wait_scope
from mymyr.rl._inputs import inputs_layout
from mymyr.rl._starts import Starts
from mymyr.rl._state import DERIVED, check_layout, check_rows, layout_of, saved_columns

from . import _ops

if TYPE_CHECKING:
    from ._batched import BatchedEnv

__all__ = ["EnvSnapshot"]

_COUNTERS = ("draws", "reset_counts")
_SIGNED = {torch.uint64: torch.int64, torch.uint32: torch.int32}  # NumPy environments keep the same bits unsigned


@dataclass(frozen=True, eq=False, repr=False)
class EnvSnapshot:
    """A copy of the state of a batch's environments, on their device: what :meth:`BatchedEnv.snapshot` makes and
    :meth:`BatchedEnv.restore` continues from."""

    rows: int  #: the number of environments
    tensors: dict[str, Tensor]  #: the columns by name, each [rows, ...]
    layout: dict[str, Any]  #: what the environments have in common that the rows fit

    def __repr__(self) -> str:
        return f"EnvSnapshot(rows={self.rows}, tensors={sorted(self.tensors)})"


def columns(env: "BatchedEnv") -> dict[str, Tensor]:
    """The state of ``env`` by column name: its own tensors, ``task_ids`` and ``counts`` first (``mymyr::restore``)."""
    out = {name: getattr(env, name) for name in (
        "task_ids", "counts", "views", "states", "steps", "draws", "reset_counts", "episode_return", "episode_over",
        "count", "at_goal")}
    if env.num_starts:
        out.update(start_ids=env.start_ids, start_length=env.start_length)
    if env.costs:
        out["episode_cost"] = env.episode_cost
    if env.goals:
        out.update(goal_pos=env.goal_pos, goal_neg=env.goal_neg)
    if env.visited_capacity:
        out.update(visited=env.visited, visited_count=env.visited_count, visited_status=env.visited_status)
    if env._inputs is not None:
        out.update(env._inputs.columns())
    return out


def layout(env: "BatchedEnv") -> dict[str, Any]:
    """The layout of the states of ``env``."""
    return layout_of(env.core, goals=env.goals, actions=env.actions, visited=env.visited_capacity,
                     inputs=inputs_layout(env.input_attachments))


def cache_layout(env: "BatchedEnv") -> dict[str, Any]:
    """What the derived columns of ``env`` (``mymyr.rl._state.DERIVED``) depend on beside its :func:`layout`."""
    core = env.core
    return {"path": "host" if core.device is None else "fast" if core.fast else "general",
            "witness_pruning": core.witness_pruning, "canonical_order": core.canonical_order,
            "schemas": core.cache_schemas, "view_words": core.cache_view_words}


def _fits(call: str, env: "BatchedEnv", snapshot: Any) -> None:
    if not isinstance(snapshot, EnvSnapshot):
        raise TypeError(f"mymyr: {call} takes a mymyr.rl.torch.EnvSnapshot, not {type(snapshot).__name__}")
    check_layout(call, snapshot.layout, env._layout, cache=env._cache_layout,
                 other="; state_dict() and load_state_dict() continue a state there")


def snapshot(env: "BatchedEnv", out: Optional[EnvSnapshot]) -> EnvSnapshot:
    """The body of :meth:`BatchedEnv.snapshot`."""
    own = columns(env)
    if out is None:
        out = EnvSnapshot(env.num_envs, {name: torch.empty_like(t) for name, t in own.items()},
                          {**env._layout, "cache": env._cache_layout})
    else:
        _fits("BatchedEnv.snapshot", env, out)
        if out.rows != env.num_envs:
            raise ValueError(f"mymyr: BatchedEnv.snapshot: out has {out.rows} rows for {env.num_envs} environments")
    _ops.restore(env.handle, [out.tensors[name] for name in own], list(own.values()), None, None)
    return out


def restore(env: "BatchedEnv", snapshot: EnvSnapshot, index: Any, mask: Any, rng: bool) -> None:
    """The body of :meth:`BatchedEnv.restore`."""
    call, n = "BatchedEnv.restore", env.num_envs
    _fits(call, env, snapshot)
    check_rows(call, snapshot.rows, n, index is not None)
    if index is not None:
        index = as_tensor(index)
        if index.dtype.is_floating_point or index.dtype.is_complex or index.dtype == torch.bool:
            raise TypeError(f"mymyr: index must have integers, the rows to continue from, not {index.dtype}")
        index = to_device(call, "an index", index.reshape(n), env.device, torch.int64).contiguous()
    if mask is not None:
        mask = env._mask(call, as_tensor(mask))
    own = {name: t for name, t in columns(env).items() if rng or name not in _COUNTERS}
    saved = [snapshot.tensors[name] for name in own]
    if saved[0].device != env.device:
        saved = [to_device(call, "a snapshot", t, env.device) for t in saved]
    _ops.restore(env.handle, list(own.values()), saved, index, mask)


def _bank(env: "BatchedEnv", fill: bool) -> dict[str, Tensor]:
    """New tensors for the columns of the bank of starts of a state dict (none without a bank), with ``fill`` its
    entries, copied in stream order."""
    if not env.num_starts:
        return {}
    B, d = env.num_starts, env.device
    out = {"bank_states": env.states.new_empty((B, env.row_words)), "bank_task_ids": env.task_ids.new_empty(B),
           "bank_goal_pos": env.states.new_empty((B, env.words)), "bank_goal_neg": env.states.new_empty((B, env.words)),
           "bank_length": env.task_ids.new_empty(B)}
    if fill:
        stream = torch.cuda.current_stream(d) if d.type == "cuda" else None
        env.core.copy_starts(*out.values(), stream=stream)
    return out


def state_dict(env: "BatchedEnv", **more: Tensor) -> dict[str, Any]:
    """The body of :meth:`BatchedEnv.state_dict`; ``more``: further tensors by name."""
    out: dict[str, Any] = {name: t.clone() for name, t in (columns(env) | more).items() if name not in DERIVED}
    out.update(_bank(env, fill=True))
    thresholds = env._distribution()
    out.update(seed=env.core.seed, instance_thresholds=None if thresholds is None else thresholds.clone(),
               layout={"num_envs": env.num_envs, **env._layout})
    return out


def _column(call: str, name: str, value: Any, like: Tensor) -> Tensor:
    """The saved ``value`` of the column ``name`` as a tensor of ``like``'s dtype and shape, else ValueError."""
    tensor = as_tensor(value)
    if tensor.dtype in _SIGNED:
        tensor = tensor.view(_SIGNED[tensor.dtype])
    if tensor.dtype != like.dtype or tensor.shape != like.shape:
        raise ValueError(f"mymyr: {call}: '{name}' must be a {like.dtype} tensor of shape {list(like.shape)}, not a "
                         f"{tensor.dtype} tensor of shape {list(tensor.shape)}")
    return tensor


def load_state_dict(env: "BatchedEnv", state: Mapping[str, Any], call: str = "BatchedEnv.load_state_dict",
                    **more: Tensor) -> None:
    """The body of :meth:`BatchedEnv.load_state_dict`; ``more``: the further tensors of :func:`state_dict`."""
    own: dict[str, Tensor] = {name: t for name, t in (columns(env) | more).items() if name not in DERIVED}
    saved = saved_columns(call, state, ["layout", "seed", "instance_thresholds"])
    check_layout(call, saved["layout"], {"num_envs": env.num_envs, **env._layout})
    values = saved_columns(call, state, list(own))
    bank = _bank(env, fill=False)
    saved_bank = saved_columns(call, state, list(bank))
    if env._distribution() is not None and saved["instance_thresholds"] is not None:
        own["instance_thresholds"], values["instance_thresholds"] = env._distribution(), saved["instance_thresholds"]
    values = {name: _column(call, name, value, own[name]) for name, value in values.items()}
    saved_bank = {name: _column(call, name, value, bank[name]) for name, value in saved_bank.items()}
    waits: Any = nullcontext()
    if env.device.type == "cuda" and (not env.capturable or any(
            t.device.type != "cuda" for t in (*values.values(), *saved_bank.values()))):
        waits = wait_scope(call, "the upload of the state, and on the general path its successor counts")
    with waits:
        if saved_bank:
            env.set_starts(Starts(*(saved_bank[name] for name in (
                "bank_states", "bank_task_ids", "bank_goal_pos", "bank_goal_neg", "bank_length"))))
        env.set_seed(saved["seed"])  # before the counters, which it starts over
        for name, value in values.items():
            own[name].copy_(to_device(call, "a state", value, env.device))
        env._refresh_rows()  # not refresh(): the providers' columns are those of the state
