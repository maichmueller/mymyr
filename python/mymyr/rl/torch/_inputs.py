"""The rollout input providers of a BatchedEnv: their state per environment in tensors on the environments' device at
fixed addresses, which the environment's step takes and updates natively within its own call (a host loop on the CPU,
one kernel after the step on CUDA, captured with it). Resets and refreshes update them with torch operations in place
(no host synchronization)."""

from collections.abc import Callable, Mapping
from typing import Any, Optional

import torch
from torch import Tensor

from mymyr.encoding import RowRing
from mymyr.rl._inputs import (
    Attachment,
    ExternalInput,
    PreviousObservation,
    Trace,
    TransitionRecorder,
    check_external,
    state_width,
)

from . import _ops

__all__ = ["TorchInputs", "map_arrays"]

# the most recorders an environment's step serves
_MAX_RINGS = 4
# the buffers of a ring in the order in which an environment registers them
_RING_COLUMNS = ("count", "head", "executed", "final_count", "final_head", "clock", "age", "timestamp", "words",
                 "schema", "binding", "added", "removed")


def _rows_where(mask: Tensor, new: Tensor, old: Tensor) -> None:
    """old[i] = new[i] where mask[i], in place (no host synchronization)."""
    torch.where(mask.reshape((-1,) + (1,) * (old.dim() - 1)), new, old, out=old)


class _Ring:
    """One recorder's ring over N environments (see TransitionRecorder): count, head and the episode's executed
    transitions [N], what the final observation sees of count and head (with autoreset), and the recorded columns
    [N, H, ...] (None when not recorded): ``clock`` (a field reads it), ``age`` (a field reads it), ``timestamp``,
    ``words``, ``schema``, ``binding``, and the effects ``added`` and ``removed``."""

    def __init__(self, recorder: TransitionRecorder, n: int, words: int, label_width: int, autoreset: bool,
                 device: torch.device) -> None:
        H = recorder.capacity
        self.recorder = recorder
        i32 = dict(dtype=torch.int32, device=device)
        reads = lambda column: any(c == column for _, c in recorder.fields)  # noqa: E731
        self.count = torch.zeros(n, **i32)
        self.head = torch.zeros(n, **i32)
        self.executed = torch.zeros(n, **i32)
        self.final_count = torch.zeros(n, **i32) if autoreset else None
        self.final_head = torch.zeros(n, **i32) if autoreset else None
        self.clock = torch.zeros((n, H), **i32) if reads("clock") else None
        self.age = torch.zeros((n, H), **i32) if reads("age") else None
        self.timestamp = torch.zeros((n, H), **i32) if recorder.timestamp else None
        self.words = torch.zeros((n, H, words), dtype=torch.int64, device=device) if recorder.words else None
        self.schema = torch.zeros((n, H), **i32) if recorder.action else None
        self.binding = torch.zeros((n, H, label_width), **i32) if recorder.action else None
        masks = lambda: torch.zeros((n, H, words), dtype=torch.int64, device=device)  # noqa: E731
        self.added = masks() if recorder.effects else None
        self.removed = masks() if recorder.effects else None

    def columns(self) -> list[Optional[Tensor]]:
        """The :data:`_RING_COLUMNS` (None: not kept)."""
        return [getattr(self, name) for name in _RING_COLUMNS]

    def clear(self, mask: Optional[Tensor]) -> None:
        for t in (self.count, self.head, self.executed):
            if mask is None:
                t.zero_()
            else:
                t.masked_fill_(mask, 0)

    def trace(self, final: bool) -> Trace:
        columns = dict(clock=self.clock, age=self.age, timestamp=self.timestamp, words=self.words, added=self.added,
                       removed=self.removed, schema=self.schema, binding=self.binding)
        return Trace(self.final_count if final else self.count, self.final_head if final else self.head,
                     self.recorder.trace_fields(columns), self.words, self.schema, self.binding)


class TorchInputs:
    """The providers attached to a BatchedEnv (``env``: its operation handle), updated by the environment's step
    itself, which takes their buffers (:meth:`tensors`): after the step it appends the executed transitions from the
    pre-step columns staged by the step before (or by a reset or refresh), writes the final observation's views, starts
    the autoreset rows over and stages the reached rows for the next step.

    ``task`` [N] the task each row's provider state is numbered by, ``stage`` [N, state words] and ``pre_steps`` [N]
    the staged pre-step columns, ``previous`` [N, state words] the previous observations' states, ``final_previous``
    the final observation's (with autoreset), and one ring per recorder. The state words are the atom words, or whole
    rows for an encoder that compares the goals with the previous state. :meth:`clear` serves resets and :meth:`refresh`
    rows whose task id the caller changed."""

    def __init__(self, attachments: tuple[Attachment, ...], num_envs: int, words: int, label_width: int,
                 device: torch.device, env: int, row_words: int, autoreset: bool) -> None:
        n = num_envs
        self.attachments = attachments
        self.words = words
        self.state_words = state_width(attachments, words, row_words)
        self.label_width = label_width
        recorders = [a for a in attachments if isinstance(a.provider, TransitionRecorder)]
        if len(recorders) > _MAX_RINGS:
            raise ValueError(f"mymyr: an environment records at most {_MAX_RINGS} inputs of rows")
        has_previous = any(isinstance(a.provider, PreviousObservation) for a in attachments)
        i64 = dict(dtype=torch.int64, device=device)
        self.task = torch.full((n,), -1, dtype=torch.int32, device=device)
        self.stage = (torch.zeros((n, self.state_words), **i64)
                      if has_previous or any(a.provider.words or a.provider.effects for a in recorders) else None)
        self.pre_steps = (torch.zeros(n, dtype=torch.int32, device=device)
                          if any(a.provider.timestamp for a in recorders) else None)
        self.previous = torch.zeros((n, self.state_words), **i64) if has_previous else None
        self.final_previous = torch.zeros((n, self.state_words), **i64) if has_previous and autoreset else None
        self.rings = {a.name: _Ring(a.provider, n, words, label_width, autoreset, device) for a in recorders}
        for a in attachments:
            if isinstance(a.provider, ExternalInput):
                check_external(a, n, lambda t: isinstance(t, Tensor) and t.device == device)
        names = ["task", "stage", "pre_steps", "previous", "final_previous"]
        columns = [getattr(self, name) for name in names]
        for name, ring in self.rings.items():
            names += [f"{name}.{column}" for column in _RING_COLUMNS]
            columns += ring.columns()
        self._columns = {f"inputs.{name}": t for name, t in zip(names, columns) if t is not None}
        self.env = env
        _ops.set_inputs(env, n, words, row_words, self.state_words, label_width, autoreset,
                        [ring.recorder.capacity for ring in self.rings.values()], columns)
        self._views = {final: self._arrays(final) for final in (False, True)}

    @property
    def nbytes_per_env(self) -> int:
        """The bytes per environment of these buffers: the task, the staged pre-step words and step counter, the
        previous words and the final observation's (with autoreset), and per ring its counters (and the final
        observation's, with autoreset) and recorded columns."""
        return sum(t[0].numel() * t.element_size() for t in self.tensors())

    def tensors(self) -> list[Tensor]:
        """The tensors the updates write in place (``inputs`` of ``mymyr::step``)."""
        return list(self._columns.values())

    def columns(self) -> dict[str, Tensor]:
        """:meth:`tensors` by column name, as in a saved state."""
        return dict(self._columns)

    def close(self) -> None:
        """Unregisters the providers from the environment."""
        _ops.clear_inputs(self.env)

    def clear(self, mask: Optional[Tensor], states: Tensor, task_ids: Tensor, steps: Optional[Tensor] = None) -> None:
        """The rows with ``mask`` (None: every row) start over: ``previous`` = their states, empty rings, their states
        and step counters (``steps``) staged; every row takes its task id."""
        words = states[:, : self.state_words]
        for t, new in ((self.previous, words), (self.stage, words), (self.pre_steps, steps)):
            if t is None:
                continue
            if mask is None:
                t.copy_(new)
            else:
                _rows_where(mask, new, t)
        for ring in self.rings.values():
            ring.clear(mask)
        self.task.copy_(task_ids)

    def refresh(self, states: Tensor, task_ids: Tensor, steps: Optional[Tensor] = None) -> None:
        """The rows whose task id differs from the one their provider state is numbered by start over; every row
        stages its state (the caller may have written any row)."""
        changed = self.task != task_ids
        if self.previous is not None:
            _rows_where(changed, states[:, : self.state_words], self.previous)
        for ring in self.rings.values():
            ring.clear(changed)
        self.task.copy_(task_ids)
        if self.stage is not None:
            self.stage.copy_(states[:, : self.state_words])
        if self.pre_steps is not None:
            self.pre_steps.copy_(steps)

    def _arrays(self, final: bool) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for a in self.attachments:
            if isinstance(a.provider, PreviousObservation):
                previous = self.final_previous if final else self.previous
                whole = a.kind == "state_rows" or previous is None or self.state_words == self.words
                out[a.name] = previous if whole else previous[:, : self.words]
            elif isinstance(a.provider, TransitionRecorder):
                out[a.name] = self.rings[a.name].trace(final)
            else:
                out[a.name] = a.provider.value
        return out

    def arrays(self, copy: bool = True, final: bool = False) -> dict[str, Any]:
        """The inputs of the current observations (``final``: of the last step's final observations, which the
        autoreset rows' next observations do not share): ``{input name: arrays}``, owned copies of every array (the
        providers' and an external input's); ``copy=False`` borrows the buffers (valid until the next step, reset or
        refresh) and the external arrays."""
        views = self._views[final]
        if not copy:
            return dict(views)
        return map_arrays(_ops.owned, views)


def map_arrays(fn: Callable[..., Any], value: Any, *others: Any) -> Any:
    """``value`` with ``fn(tensor, *tensors)`` in place of every tensor, in the containers an input takes: tuples (named
    ones, a Trace among them), lists, mappings and a RowRing. ``others`` have the same structure: ``fn`` gets their
    tensors at the same place."""
    if isinstance(value, Tensor):
        return fn(value, *others)
    if isinstance(value, RowRing):
        return RowRing(map_arrays(fn, value.count, *(o.count for o in others)),
                       map_arrays(fn, value.head, *(o.head for o in others)),
                       map_arrays(fn, value.first, *(o.first for o in others)),
                       **map_arrays(fn, value.fields, *(o.fields for o in others)))
    if isinstance(value, Mapping):
        return {k: map_arrays(fn, v, *(o[k] for o in others)) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        items = [map_arrays(fn, *at) for at in zip(value, *others, strict=True)]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    return value
