"""The rollout input providers of a BatchedEnv: their state per environment in tensors on the environments' device,
updated in place around every reset and step with torch operations (no host synchronization, fixed addresses, so the
updates capture into CUDA graphs with the steps)."""

from typing import Any, Optional

import torch
from torch import Tensor

from mymyr.rl._inputs import (
    Attachment,
    ExternalInput,
    PreviousObservation,
    Trace,
    TransitionRecorder,
    bytes_per_env,
    check_external,
)

__all__ = ["TorchInputs"]


def _rows_where(mask: Tensor, new: Tensor, old: Tensor) -> None:
    """old[i] = new[i] where mask[i], in place (no host synchronization)."""
    torch.where(mask.reshape((-1,) + (1,) * (old.dim() - 1)), new, old, out=old)


class _Ring:
    """One recorder's ring over N environments (see TransitionRecorder): count, head and the episode's executed
    transitions [N], and the declared columns [N, H, ...]."""

    def __init__(self, recorder: TransitionRecorder, n: int, words: int, label_width: int, device: torch.device) -> None:
        H = recorder.capacity
        self.recorder = recorder
        i32 = dict(dtype=torch.int32, device=device)
        self.count = torch.zeros(n, **i32)
        self.head = torch.zeros(n, **i32)
        self.executed = torch.zeros(n, **i32)
        self.clock = torch.zeros((n, H), **i32) if recorder.clock else None
        self.timestamp = torch.zeros((n, H), **i32) if recorder.timestamp else None
        self.words = torch.zeros((n, H, words), dtype=torch.int64, device=device) if recorder.words else None
        self.schema = torch.zeros((n, H), **i32) if recorder.action else None
        self.binding = torch.zeros((n, H, label_width), **i32) if recorder.action else None
        # the flat index of row i's slot 0 in the columns viewed as [N * H, ...]
        self.base = torch.arange(n, dtype=torch.int64, device=device) * H

    def tensors(self) -> list[Tensor]:
        return [t for t in (self.count, self.head, self.executed, self.clock, self.timestamp, self.words, self.schema,
                            self.binding) if t is not None]

    def append(self, moved: Tensor, pre_words: Optional[Tensor], pre_steps: Optional[Tensor], schema: Tensor,
               binding: Tensor) -> None:
        """Appends the transitions of the rows with ``moved`` (the others keep their rings)."""
        H = self.recorder.capacity
        n = moved.shape[0]
        slot = (self.head + self.count).remainder_(H)
        flat = self.base + slot
        columns = ((self.clock, self.executed), (self.timestamp, pre_steps), (self.words, pre_words),
                   (self.schema, schema), (self.binding, binding))
        for column, value in columns:
            if column is None:
                continue
            cells = column.view(n * H, *column.shape[2:])
            old = cells.index_select(0, flat)
            cells.index_copy_(0, flat, torch.where(moved.reshape((n,) + (1,) * (old.dim() - 1)), value, old))
        full = self.count == H
        _rows_where(moved & full, (self.head + 1).remainder_(H), self.head)
        self.count.add_((moved & ~full).to(torch.int32))
        self.executed.add_(moved.to(torch.int32))

    def clear(self, mask: Optional[Tensor]) -> None:
        for t in (self.count, self.head, self.executed):
            if mask is None:
                t.zero_()
            else:
                t.masked_fill_(mask, 0)

    def trace(self, copy: bool) -> Trace:
        keep = (lambda t: t.clone()) if copy else (lambda t: t)
        fields = {}
        for name, column in self.recorder.fields:
            if column == "age":
                fields[name] = self.executed[:, None] - self.clock
            else:
                fields[name] = keep(self.clock if column == "clock" else self.timestamp)
        return Trace(keep(self.count), keep(self.head), fields,
                     None if self.words is None else keep(self.words),
                     None if self.schema is None else keep(self.schema),
                     None if self.binding is None else keep(self.binding))


class TorchInputs:
    """The providers attached to a BatchedEnv: ``task`` [N] the task each row's provider state is numbered by,
    ``previous`` [N, words] int64 the previous observations' state words (also the pre-step words a recorder appends),
    ``pre_steps`` [N] the episode step counters before the step (with a timestamp column) and one ring per recorder.

    Around a step: :meth:`before_step` snapshots the pre-step columns before the mutating step; :meth:`commit`
    appends the executed transitions by the emitted labels; the final observation reads the arrays then;
    :meth:`finish` clears the autoreset rows and takes the rows' task ids. :meth:`clear` serves resets and
    :meth:`refresh` rows whose task id the caller changed."""

    def __init__(self, attachments: tuple[Attachment, ...], num_envs: int, words: int, label_width: int,
                 device: torch.device) -> None:
        n = num_envs
        self.attachments = attachments
        self.words = words
        self.label_width = label_width
        self.task = torch.full((n,), -1, dtype=torch.int32, device=device)
        recorders = [a for a in attachments if isinstance(a.provider, TransitionRecorder)]
        self.previous = None
        if any(isinstance(a.provider, PreviousObservation) for a in attachments) or any(
                a.provider.words for a in recorders):
            self.previous = torch.zeros((n, words), dtype=torch.int64, device=device)
        self.pre_steps = None
        if any(a.provider.timestamp for a in recorders):
            self.pre_steps = torch.zeros(n, dtype=torch.int32, device=device)
        self.rings = {a.name: _Ring(a.provider, n, words, label_width, device) for a in recorders}
        for a in attachments:
            if isinstance(a.provider, ExternalInput):
                check_external(a, n, lambda t: isinstance(t, Tensor) and t.device == device)

    @property
    def nbytes_per_env(self) -> int:
        """The providers' bytes per environment (``mymyr.rl.bytes_per_env``)."""
        return bytes_per_env(self.attachments, self.words, self.label_width)

    def tensors(self) -> list[Tensor]:
        """The tensors the updates write in place."""
        out = [self.task] + [t for t in (self.previous, self.pre_steps) if t is not None]
        return out + [t for ring in self.rings.values() for t in ring.tensors()]

    def before_step(self, states: Tensor, steps: Tensor) -> None:
        if self.previous is not None:
            self.previous.copy_(states[:, : self.words])
        if self.pre_steps is not None:
            self.pre_steps.copy_(steps)

    def commit(self, schema: Tensor, binding: Tensor) -> None:
        if not self.rings:
            return
        moved = schema >= 0
        for ring in self.rings.values():
            ring.append(moved, self.previous, self.pre_steps, schema, binding)

    def clear(self, mask: Optional[Tensor], states: Tensor, task_ids: Tensor) -> None:
        """The rows with ``mask`` (None: every row) start over: ``previous`` = their states, empty rings; every row
        takes its task id."""
        if self.previous is not None:
            if mask is None:
                self.previous.copy_(states[:, : self.words])
            else:
                _rows_where(mask, states[:, : self.words], self.previous)
        for ring in self.rings.values():
            ring.clear(mask)
        self.task.copy_(task_ids)

    def finish(self, done: Optional[Tensor], states: Tensor, task_ids: Tensor) -> None:
        """After a step and its final observation: the rows ``done`` (autoreset; None: none) start over."""
        if done is None:
            self.task.copy_(task_ids)
        else:
            self.clear(done, states, task_ids)

    def refresh(self, states: Tensor, task_ids: Tensor) -> None:
        """The rows whose task id differs from the one their provider state is numbered by start over."""
        self.clear(self.task != task_ids, states, task_ids)

    def arrays(self, copy: bool = True) -> dict[str, Any]:
        """The inputs of the current observations: ``{input name: arrays}`` (``copy=False`` borrows the live buffers;
        a recorder's ``age`` fields are new tensors either way)."""
        out: dict[str, Any] = {}
        for a in self.attachments:
            if isinstance(a.provider, PreviousObservation):
                out[a.name] = self.previous.clone() if copy else self.previous
            elif isinstance(a.provider, TransitionRecorder):
                out[a.name] = self.rings[a.name].trace(copy)
            else:
                out[a.name] = a.provider.value
        return out
