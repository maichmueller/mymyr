"""The rollout input providers of the functional JAX environment: their state is a pytree of arrays in
``EnvState.inputs`` (every array leading with the environments), and every update returns new arrays, so replay,
buffer donation, branching from a saved state, ``jit``, ``scan`` and ``vmap`` treat them like the other leaves."""

from typing import Any, NamedTuple, Optional

import jax.numpy as jnp

from mymyr.rl._inputs import (
    Attachment,
    ExternalInput,
    PreviousObservation,
    Trace,
    TransitionRecorder,
    bytes_per_env,
)

__all__ = ["InputState", "RingState"]


class RingState(NamedTuple):
    """One recorder's ring (see ``mymyr.rl.TransitionRecorder``): ``count``, ``head`` and the episode's executed
    transitions ``executed`` int32 [N], and the declared columns: ``clock`` / ``timestamp`` int32 [N, H], ``words``
    uint32 [N, H, 2 words] (low/high halves), ``schema`` int32 [N, H] and ``binding`` int32 [N, H, L] (None when not
    declared)."""

    count: Any
    head: Any
    executed: Any
    clock: Any = None
    timestamp: Any = None
    words: Any = None
    schema: Any = None
    binding: Any = None


class InputState(NamedTuple):
    """The providers' state of N environments (``EnvState.inputs``): ``task`` int32 [N], the task each row's state is
    numbered by; ``previous`` uint32 [N, 2 words], the previous observations' state words (None without a
    PreviousObservation or a recorder of words); ``rings``, one :class:`RingState` per recorder in input-name
    order."""

    task: Any
    previous: Any
    rings: tuple


def _where_rows(mask: Any, new: Any, old: Any) -> Any:
    return jnp.where(mask.reshape(mask.shape + (1,) * (old.ndim - 1)), new, old)


class JaxInputs:
    """The functional updates of an Env's providers: :meth:`init` (a reset of every row), :meth:`clear` (a partial
    reset), :meth:`commit` (a step's executed transitions, before its autoreset), :meth:`refresh` and
    :meth:`arrays`."""

    def __init__(self, attachments: tuple[Attachment, ...], words: int, label_width: int) -> None:
        self.attachments = attachments
        self.words = words
        self.label_width = label_width
        self.recorders = [a for a in attachments if isinstance(a.provider, TransitionRecorder)]
        self.has_previous = any(isinstance(a.provider, PreviousObservation) for a in attachments) or any(
            a.provider.words for a in self.recorders)
        for a in attachments:
            if isinstance(a.provider, ExternalInput) and a.provider.value is not None:
                raise ValueError(f"mymyr: the JAX environment takes the arrays of the external input '{a.name}' with "
                                 "each call (inputs=); attach ExternalInput() without arrays")

    @property
    def nbytes_per_env(self) -> int:
        return bytes_per_env(self.attachments, self.words, self.label_width)

    def _words(self, states: Any) -> Any:
        return states[..., : 2 * self.words]

    @staticmethod
    def _tasks(task_ids: Any) -> Any:
        # a buffer of its own: a state whose leaves share a buffer cannot be donated
        return jnp.array(task_ids, jnp.int32, copy=True)

    def init(self, states: Any, task_ids: Any) -> InputState:
        n = states.shape[0]
        rings = []
        for a in self.recorders:
            r, H = a.provider, a.provider.capacity
            zeros = lambda *shape, dtype=jnp.int32: jnp.zeros((n, *shape), dtype)  # noqa: E731
            rings.append(RingState(
                zeros(), zeros(), zeros(), zeros(H) if r.clock else None, zeros(H) if r.timestamp else None,
                zeros(H, 2 * self.words, dtype=jnp.uint32) if r.words else None,
                zeros(H) if r.action else None, zeros(H, self.label_width) if r.action else None,
            ))  # fmt: skip
        previous = jnp.array(self._words(states), copy=True) if self.has_previous else None
        return InputState(self._tasks(task_ids), previous, tuple(rings))

    def clear(self, p: InputState, mask: Any, states: Any, task_ids: Any) -> InputState:
        """The rows with ``mask`` start over (previous = their states, empty rings); every row takes its task id."""
        previous = p.previous
        if previous is not None:
            previous = _where_rows(mask, self._words(states), previous)
        zero = jnp.int32(0)
        rings = tuple(r._replace(count=jnp.where(mask, zero, r.count), head=jnp.where(mask, zero, r.head),
                                 executed=jnp.where(mask, zero, r.executed)) for r in p.rings)
        return InputState(self._tasks(task_ids), previous, rings)

    def refresh(self, p: InputState, states: Any, task_ids: Any) -> InputState:
        """The rows whose task id differs from their provider state's start over."""
        return self.clear(p, p.task != jnp.asarray(task_ids, jnp.int32), states, task_ids)

    def commit(self, p: InputState, pre_states: Any, pre_steps: Any, schema: Any, binding: Any) -> InputState:
        """A step's transitions s -> s': the pre-step states become the previous observations, and the executed
        transitions (schema >= 0) are appended to the rings."""
        pre_words = self._words(pre_states)
        moved = schema >= 0
        n = moved.shape[0]
        rows = jnp.arange(n)
        rings = []
        for a, r in zip(self.recorders, p.rings, strict=True):
            H = a.provider.capacity
            slot = (r.head + r.count) % H

            def put(column: Any, value: Any) -> Any:
                if column is None:
                    return None
                old = column[rows, slot]
                return column.at[rows, slot].set(_where_rows(moved, value, old))

            full = r.count == H
            rings.append(RingState(
                jnp.where(moved & ~full, r.count + 1, r.count), jnp.where(moved & full, (r.head + 1) % H, r.head),
                r.executed + moved.astype(jnp.int32), put(r.clock, r.executed), put(r.timestamp, pre_steps),
                put(r.words, pre_words), put(r.schema, schema),
                None if r.binding is None else put(r.binding, binding[:, : self.label_width]),
            ))  # fmt: skip
        return InputState(p.task, pre_words if p.previous is not None else None, tuple(rings))

    def arrays(self, p: InputState, external: Optional[dict] = None) -> dict[str, Any]:
        """The inputs of the observations: ``{input name: arrays}`` (state words as uint32 halves [N, 2 words], a
        recorder's Trace, an external input's arrays of ``external``)."""
        out: dict[str, Any] = {}
        rings = dict(zip((a.name for a in self.recorders), p.rings, strict=True))
        for a in self.attachments:
            if isinstance(a.provider, PreviousObservation):
                out[a.name] = p.previous
            elif isinstance(a.provider, TransitionRecorder):
                r = rings[a.name]
                fields = {name: (r.executed[:, None] - r.clock if column == "age" else
                                 r.clock if column == "clock" else r.timestamp)
                          for name, column in a.provider.fields}
                out[a.name] = Trace(r.count, r.head, fields, r.words, r.schema, r.binding)
            else:
                value = None if external is None else external.get(a.name)
                if value is None:
                    if not a.optional:
                        raise ValueError(f"mymyr: the required external input '{a.name}' needs its arrays: pass "
                                         "inputs={handle: arrays} to this call")
                    continue
                out[a.name] = value
        return out


def external_inputs(inputs: Any) -> Optional[dict]:
    """A call's ``inputs`` ({input handle or name: arrays}) keyed by input name."""
    if inputs is None:
        return None
    return {(key if isinstance(key, str) else key.key): value for key, value in dict(inputs).items()}
