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

__all__ = ["NativeInputs", "TorchInputs"]


def _rows_where(mask: Tensor, new: Tensor, old: Tensor) -> None:
    """old[i] = new[i] where mask[i], in place (no host synchronization)."""
    torch.where(mask.reshape((-1,) + (1,) * (old.dim() - 1)), new, old, out=old)


class _Ring:
    """One recorder's ring over N environments (see TransitionRecorder): count, head and the episode's executed
    transitions [N], and the declared columns [N, H, ...].

    Each column is the first N * H rows of a buffer of N * H + 1 rows (``cells``); an append writes every
    environment's item with one ``index_copy_`` per column, the rows that do not move into the spare last row."""

    def __init__(self, recorder: TransitionRecorder, n: int, words: int, label_width: int, device: torch.device) -> None:
        H = recorder.capacity
        self.recorder = recorder
        i32 = dict(dtype=torch.int32, device=device)
        self.count = torch.zeros(n, **i32)
        self.head = torch.zeros(n, **i32)
        self.executed = torch.zeros(n, **i32)
        self.cells: dict[str, Tensor] = {}

        def column(name: str, wanted: bool, *shape: int, dtype: torch.dtype = torch.int32) -> Optional[Tensor]:
            if not wanted:
                return None
            self.cells[name] = torch.zeros((n * H + 1, *shape), dtype=dtype, device=device)
            return self.cells[name][: n * H].view(n, H, *shape)

        self.clock = column("clock", recorder.clock)
        self.timestamp = column("timestamp", recorder.timestamp)
        self.words = column("words", recorder.words, words, dtype=torch.int64)
        self.schema = column("schema", recorder.action)
        self.binding = column("binding", recorder.action, label_width)
        # the flat index of row i's slot 0 in ``cells``, and the spare row
        self.base = torch.arange(n, dtype=torch.int64, device=device) * H
        self.spare = n * H

    def tensors(self) -> list[Tensor]:
        return [self.count, self.head, self.executed, *self.cells.values()]

    def append(self, moved: Tensor, pre_words: Optional[Tensor], pre_steps: Optional[Tensor], schema: Tensor,
               binding: Tensor) -> None:
        """Appends the transitions of the rows with ``moved`` (the others keep their rings)."""
        H = self.recorder.capacity
        flat = torch.where(moved, self.base + (self.head + self.count).remainder_(H), self.spare)
        values = dict(clock=self.executed, timestamp=pre_steps, words=pre_words, schema=schema, binding=binding)
        for name, cells in self.cells.items():
            cells.index_copy_(0, flat, values[name])
        self.head.add_(moved & (self.count == H)).remainder_(H)
        self.count.add_(moved).clamp_(max=H)
        self.executed.add_(moved)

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

    native = False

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

    def clear(self, mask: Optional[Tensor], states: Tensor, task_ids: Tensor, steps: Optional[Tensor] = None) -> None:
        """The rows with ``mask`` (None: every row) start over: ``previous`` = their states, empty rings; every row
        takes its task id (``steps``: the rows' step counters, which a step's snapshot takes anyway)."""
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

    def refresh(self, states: Tensor, task_ids: Tensor, steps: Optional[Tensor] = None) -> None:
        """The rows whose task id differs from the one their provider state is numbered by start over."""
        self.clear(self.task != task_ids, states, task_ids, steps)

    def arrays(self, copy: bool = True, final: bool = False) -> dict[str, Any]:
        """The inputs of the current observations: ``{input name: arrays}`` (``copy=False`` borrows the live buffers;
        a recorder's ``age`` fields are new tensors either way). Between :meth:`commit` and :meth:`finish` they are the
        final observation's (``final`` is the same)."""
        out: dict[str, Any] = {}
        for a in self.attachments:
            if isinstance(a.provider, PreviousObservation):
                out[a.name] = self.previous.clone() if copy else self.previous
            elif isinstance(a.provider, TransitionRecorder):
                out[a.name] = self.rings[a.name].trace(copy)
            else:
                out[a.name] = a.provider.value
        return out


class NativeInputs(TorchInputs):
    """The providers of a device environment, updated by the environment's step itself: the step launches one kernel
    after its own (registered with the environment, so it is captured with the step) that appends the executed
    transitions from the pre-step columns staged by the step before (or by a reset or refresh), writes the final
    observation's views, starts the autoreset rows over and stages the reached rows for the next step. Resets and
    refreshes run as torch operations.

    Beside :class:`TorchInputs`' buffers: ``stage`` [N, words] and ``pre_steps`` [N] the staged pre-step columns,
    ``final_previous`` and per ring ``final_count`` and ``final_head`` the final observation's views, and per ring an
    ``age`` column [N, H] that the kernel keeps (live items only)."""

    native = True

    def __init__(self, attachments: tuple[Attachment, ...], num_envs: int, words: int, label_width: int,
                 device: torch.device, core: Any, row_words: int, autoreset: bool, task_ids: Tensor) -> None:
        super().__init__(attachments, num_envs, words, label_width, device)
        n = num_envs
        i32 = dict(dtype=torch.int32, device=device)
        has_previous = any(isinstance(a.provider, PreviousObservation) for a in attachments)
        self.stage = self.previous
        self.previous = torch.zeros((n, words), dtype=torch.int64, device=device) if has_previous else None
        self.final_previous = (torch.zeros((n, words), dtype=torch.int64, device=device)
                               if has_previous and autoreset else None)
        for ring in self.rings.values():
            H = ring.recorder.capacity
            ring.age = (torch.zeros((n, H), **i32) if any(c == "age" for _, c in ring.recorder.fields) else None)
            if not any(c == "clock" for _, c in ring.recorder.fields):  # the kernel keeps the ages itself
                ring.cells.pop("clock", None)
                ring.clock = None
            ring.final_count = torch.zeros(n, **i32) if autoreset else None
            ring.final_head = torch.zeros(n, **i32) if autoreset else None
        if len(self.rings) > 4:
            raise ValueError("mymyr: a device environment records at most 4 sequence inputs")
        ptr = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
        env = [ptr(t) for t in (self.task, self.stage, self.pre_steps, self.previous, self.final_previous, task_ids)]
        rings = [[ring.recorder.capacity] + [ptr(t) for t in (
            ring.count, ring.head, ring.executed, ring.final_count, ring.final_head, ring.clock, ring.age,
            ring.timestamp, ring.words, ring.schema, ring.binding)] for ring in self.rings.values()]  # fmt: skip
        self.core = core
        core._set_inputs(n, words, row_words, label_width, autoreset, env, rings)
        self._views = {final: self._arrays(final) for final in (False, True)}

    @property
    def nbytes_per_env(self) -> int:
        """The bytes per environment of these buffers: :func:`mymyr.rl.bytes_per_env`'s, plus the staged pre-step
        words, the final observation's previous words and ring counters (with autoreset), and an ``age`` column in
        place of the clock column when no field reads the clock."""
        views = [self.task, self.stage, self.pre_steps, self.previous, self.final_previous]
        for ring in self.rings.values():
            views += [ring.count, ring.head, ring.executed, ring.final_count, ring.final_head, ring.clock, ring.age,
                      ring.timestamp, ring.words, ring.schema, ring.binding]
        return sum(t[0].numel() * t.element_size() for t in views if t is not None)

    def tensors(self) -> list[Tensor]:
        out = [t for t in (self.task, self.stage, self.pre_steps, self.previous, self.final_previous) if t is not None]
        for ring in self.rings.values():
            out += ring.tensors() + [t for t in (ring.age, ring.final_count, ring.final_head) if t is not None]
        return out

    def before_step(self, states: Tensor, steps: Tensor) -> None:
        pass  # the step's kernel stages the reached rows; resets and refreshes stage theirs

    def commit(self, schema: Tensor, binding: Tensor) -> None:
        pass

    def finish(self, done: Optional[Tensor], states: Tensor, task_ids: Tensor) -> None:
        pass

    def clear(self, mask: Optional[Tensor], states: Tensor, task_ids: Tensor, steps: Optional[Tensor] = None) -> None:
        super().clear(mask, states, task_ids)
        self._stage(mask, states, steps)

    def refresh(self, states: Tensor, task_ids: Tensor, steps: Optional[Tensor] = None) -> None:
        super().clear(self.task != task_ids, states, task_ids)
        self._stage(None, states, steps)  # the caller may have written any row

    def _stage(self, mask: Optional[Tensor], states: Tensor, steps: Optional[Tensor]) -> None:
        if self.stage is not None:
            if mask is None:
                self.stage.copy_(states[:, : self.words])
            else:
                _rows_where(mask, states[:, : self.words], self.stage)
        if self.pre_steps is not None:
            if mask is None:
                self.pre_steps.copy_(steps)
            else:
                _rows_where(mask, steps, self.pre_steps)

    def _arrays(self, final: bool) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for a in self.attachments:
            if isinstance(a.provider, PreviousObservation):
                out[a.name] = self.final_previous if final else self.previous
            elif isinstance(a.provider, TransitionRecorder):
                ring = self.rings[a.name]
                columns = dict(age=ring.age, clock=ring.clock, timestamp=ring.timestamp)
                out[a.name] = Trace(ring.final_count if final else ring.count, ring.final_head if final else ring.head,
                                    {name: columns[column] for name, column in a.provider.fields}, ring.words,
                                    ring.schema, ring.binding)
            else:
                out[a.name] = a.provider.value
        return out

    def arrays(self, copy: bool = True, final: bool = False) -> dict[str, Any]:
        """The inputs of the current observations (``final``: of the last step's final observations, which the
        autoreset rows' next observations do not share): ``copy=False`` borrows the buffers, valid until the next step,
        reset or refresh."""
        views = self._views[final]
        if not copy:
            return dict(views)
        clone = lambda t: None if t is None else t.clone()  # noqa: E731
        out: dict[str, Any] = {}
        for a in self.attachments:
            value = views[a.name]
            if isinstance(a.provider, PreviousObservation):
                value = clone(value)
            elif isinstance(a.provider, TransitionRecorder):
                value = Trace(clone(value.count), clone(value.head), {k: clone(v) for k, v in value.fields.items()},
                              clone(value.words), clone(value.schema), clone(value.binding))
            out[a.name] = value
        return out
