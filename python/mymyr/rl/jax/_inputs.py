"""The rollout input providers of the functional JAX environment: their state is a pytree of arrays in
``EnvState.inputs`` (every array leading with the environments). The environment's step updates them natively within
its own call (they are operands and aliased results of the step's FFI call: one host loop on the CPU, one kernel after
the step on CUDA); resets and refreshes update them with array operations. Every update returns new arrays, so replay,
buffer donation, branching from a saved state, ``jit``, ``scan`` and ``vmap`` treat them like the other leaves."""

from collections.abc import Mapping
from typing import Any, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr.rl._inputs import (
    Attachment,
    ExternalInput,
    PreviousObservation,
    Trace,
    TransitionRecorder,
)

__all__ = ["InputState", "RingState"]

# the most recorders an environment's step serves
_MAX_RINGS = 4


class RingState(NamedTuple):
    """One recorder's ring (see ``mymyr.rl.TransitionRecorder``): ``count``, ``head`` and the episode's executed
    transitions ``executed`` int32 [N], and the recorded columns (None when not recorded): ``clock`` int32 [N, H] (a
    field reads the clock), ``age`` int32 [N, H] (a field reads the age: the executed transitions from the item to the
    observation, 1 for the newest), ``timestamp`` int32 [N, H], ``words`` uint32 [N, H, 2 words] (low/high halves),
    ``schema`` int32 [N, H], ``binding`` int32 [N, H, L], and the transition's effects ``added`` and ``removed``
    uint32 [N, H, 2 words]. Slots outside a row's live items are unspecified."""

    count: Any
    head: Any
    executed: Any
    clock: Any = None
    age: Any = None
    timestamp: Any = None
    words: Any = None
    schema: Any = None
    binding: Any = None
    added: Any = None
    removed: Any = None


class InputState(NamedTuple):
    """The providers' state of N environments (``EnvState.inputs``): ``task`` int32 [N], the task each row's state is
    numbered by; ``stage`` uint32 [N, 2 words] and ``stage_steps`` int32 [N], the current states' words and step
    counters that the next step records as its pre-step columns (None when nothing reads them); ``previous`` uint32
    [N, 2 words], the previous observations' state words (None without a PreviousObservation); ``rings``, one
    :class:`RingState` per recorder in input-name order."""

    task: Any
    stage: Any
    stage_steps: Any
    previous: Any
    rings: tuple


class FinalViews(NamedTuple):
    """What a step's final observations see beside the rings' columns: ``previous`` (the pre-step words) and per ring
    ``(count, head)`` with the step's transition appended."""

    previous: Any
    rings: tuple


# the FFI operands of an InputState in order, and their dtypes (an absent leaf is an empty array)
_ENV_DTYPES = (jnp.int32, jnp.uint32, jnp.int32, jnp.uint32)
_RING_DTYPES = (jnp.int32,) * 6 + (jnp.uint32, jnp.int32, jnp.int32, jnp.uint32, jnp.uint32)


def _where_rows(mask: Any, new: Any, old: Any) -> Any:
    return jnp.where(mask.reshape(mask.shape + (1,) * (old.ndim - 1)), new, old)


def _own(x: Any, dtype: Any = None) -> Any:
    # a buffer of its own: a state whose leaves share a buffer cannot be donated
    return jnp.array(x, dtype, copy=True)


class JaxInputs:
    """The providers of an Env: :meth:`init` (a reset of every row), :meth:`clear` (a partial reset), :meth:`refresh`,
    the operands and results of the step's FFI call (:meth:`operands`, :meth:`results`, :meth:`unpack`) and
    :meth:`arrays`."""

    def __init__(self, attachments: tuple[Attachment, ...], words: int, label_width: int,
                 row_words: Optional[int] = None) -> None:
        from mymyr.rl._inputs import state_width

        self.attachments = attachments
        self.words = words
        # the words kept of a state row: the atom words, or the whole row (the numeric words too) for an encoder that
        # compares the goals with the previous states
        self.state_words = state_width(attachments, words, words if row_words is None else row_words)
        self.label_width = label_width
        self.recorders = [a for a in attachments if isinstance(a.provider, TransitionRecorder)]
        if len(self.recorders) > _MAX_RINGS:
            raise ValueError(f"mymyr: a JAX environment records at most {_MAX_RINGS} inputs of rows")
        self.previous = any(isinstance(a.provider, PreviousObservation) for a in attachments)
        self.stage = self.previous or any(a.provider.words or a.provider.effects for a in self.recorders)
        self.stage_steps = any(a.provider.timestamp for a in self.recorders)
        self.capacities = np.array([a.provider.capacity for a in self.recorders], np.int64)
        for a in attachments:
            if isinstance(a.provider, ExternalInput) and a.provider.value is not None:
                raise ValueError(f"mymyr: the JAX environment takes the arrays of the external input '{a.name}' with "
                                 "each call (inputs=); attach ExternalInput() without arrays")

    @staticmethod
    def _reads(recorder: TransitionRecorder, column: str) -> bool:
        return any(c == column for _, c in recorder.fields)

    @property
    def nbytes_per_env(self) -> int:
        """The bytes of an environment's InputState: the task (4), the staged words (``8 * state_words``) and step counter
        (4), the previous words (``8 * state_words``) and per recorder ``12 + H * (4 [clock] + 4 [age] + 4 [timestamp] +
        8 * words [words] + 16 * words [effects] + 4 * (1 + label_width) [action])``."""
        w = 8 * self.words
        total = 4 + 8 * self.state_words * (self.stage + self.previous) + 4 * self.stage_steps
        for a in self.recorders:
            r = a.provider
            item = 4 * (self._reads(r, "clock") + self._reads(r, "age") + r.timestamp) + w * (r.words + 2 * r.effects)
            total += 12 + r.capacity * (item + 4 * (1 + self.label_width) * r.action)
        return total

    def _words(self, states: Any) -> Any:
        return states[..., : 2 * self.state_words]

    def init(self, states: Any, steps: Any, task_ids: Any) -> InputState:
        n = states.shape[0]
        words = self._words(states)
        rings = []
        for a in self.recorders:
            r, H = a.provider, a.provider.capacity
            zeros = lambda *shape, dtype=jnp.int32: jnp.zeros((n, *shape), dtype)  # noqa: E731
            rings.append(RingState(
                zeros(), zeros(), zeros(), zeros(H) if self._reads(r, "clock") else None,
                zeros(H) if self._reads(r, "age") else None, zeros(H) if r.timestamp else None,
                zeros(H, 2 * self.words, dtype=jnp.uint32) if r.words else None,
                zeros(H) if r.action else None, zeros(H, self.label_width) if r.action else None,
                zeros(H, 2 * self.words, dtype=jnp.uint32) if r.effects else None,
                zeros(H, 2 * self.words, dtype=jnp.uint32) if r.effects else None,
            ))  # fmt: skip
        return InputState(
            _own(task_ids, jnp.int32), _own(words) if self.stage else None,
            _own(steps, jnp.int32) if self.stage_steps else None, _own(words) if self.previous else None, tuple(rings),
        )  # fmt: skip

    def clear(self, p: InputState, mask: Any, states: Any, steps: Any, task_ids: Any) -> InputState:
        """The rows with ``mask`` start over (previous = their states, empty rings) and stage their states; every row
        takes its task id."""
        words = self._words(states)
        zero = jnp.int32(0)
        rings = tuple(r._replace(count=jnp.where(mask, zero, r.count), head=jnp.where(mask, zero, r.head),
                                 executed=jnp.where(mask, zero, r.executed)) for r in p.rings)
        return InputState(
            _own(task_ids, jnp.int32), None if p.stage is None else _where_rows(mask, words, p.stage),
            None if p.stage_steps is None else jnp.where(mask, jnp.asarray(steps, jnp.int32), p.stage_steps),
            None if p.previous is None else _where_rows(mask, words, p.previous), rings,
        )  # fmt: skip

    def refresh(self, p: InputState, states: Any, steps: Any, task_ids: Any) -> InputState:
        """The rows whose task id differs from their provider state's start over; every row stages its state (the
        caller may have written any row)."""
        q = self.clear(p, p.task != jnp.asarray(task_ids, jnp.int32), states, steps, task_ids)
        return q._replace(stage=None if q.stage is None else _own(self._words(states)),
                          stage_steps=None if q.stage_steps is None else _own(steps, jnp.int32))

    def operands(self, p: InputState) -> list:
        """The step's operands: task, stage, stage_steps, previous, then per ring count, head, executed, clock, age,
        timestamp, words, schema, binding, added, removed (an empty array for an absent leaf)."""
        leaves = [(p.task, p.stage, p.stage_steps, p.previous), *p.rings]
        out = []
        for group, dtypes in zip(leaves, (_ENV_DTYPES, *([_RING_DTYPES] * len(p.rings))), strict=True):
            out += [jnp.zeros((0,), d) if x is None else x for x, d in zip(group, dtypes, strict=True)]
        return out

    def results(self, n: tuple, finals: bool) -> list:
        """The shapes of the step's further results after the aliased operands: the final observations' previous
        words, then per ring their count and head (empty unless ``finals``: a step with autoreset that returns its
        final states)."""
        i32 = lambda shape: jax.ShapeDtypeStruct(shape, jnp.int32)  # noqa: E731
        out = [jax.ShapeDtypeStruct((*n, 2 * self.state_words) if finals and self.previous else (0,), jnp.uint32)]
        for _ in self.recorders:
            out += [i32(n if finals else (0,)), i32(n if finals else (0,))]
        return out

    def unpack(self, p: InputState, results: list, finals: bool) -> tuple[InputState, Optional[FinalViews]]:
        """The InputState after the step (from its aliased results) and the final observations' views (None unless
        ``finals``)."""
        it = iter(results)

        def take(old: Any) -> Any:
            new = next(it)
            return None if old is None else new

        task, stage, stage_steps, previous = (take(x) for x in (p.task, p.stage, p.stage_steps, p.previous))
        rings = tuple(RingState(*(take(x) for x in r)) for r in p.rings)
        state = InputState(task, stage, stage_steps, previous, rings)
        final_previous = next(it)
        final_rings = tuple((next(it), next(it)) for _ in p.rings)
        if not finals:
            return state, None
        return state, FinalViews(final_previous if self.previous else None, final_rings)

    def arrays(self, p: InputState, external: Optional[dict] = None, final: Optional[FinalViews] = None
               ) -> dict[str, Any]:
        """The inputs of the observations (``final``: of the final observations): ``{input name: arrays}`` (state
        words as uint32 halves [N, 2 words], a recorder's Trace, an external input's arrays of ``external``)."""
        out: dict[str, Any] = {}
        rings = dict(zip((a.name for a in self.recorders), range(len(self.recorders)), strict=True))
        for a in self.attachments:
            if isinstance(a.provider, PreviousObservation):
                previous = p.previous if final is None else final.previous
                whole = a.kind == "state_rows" or previous is None or self.state_words == self.words
                out[a.name] = previous if whole else previous[..., : 2 * self.words]
            elif isinstance(a.provider, TransitionRecorder):
                k = rings[a.name]
                r = p.rings[k]
                count, head = (r.count, r.head) if final is None else final.rings[k]
                columns = dict(clock=r.clock, age=r.age, timestamp=r.timestamp, words=r.words, added=r.added,
                               removed=r.removed, schema=r.schema, binding=r.binding)
                out[a.name] = Trace(count, head, a.provider.trace_fields(columns), r.words, r.schema, r.binding)
            else:
                value = None if external is None else external.get(a.name)
                if value is None:
                    if not a.optional:
                        raise ValueError(f"mymyr: the required external input '{a.name}' needs its arrays: pass "
                                         "inputs={handle: arrays} to this call")
                    continue
                out[a.name] = value
        return out


def external_keys(obs_inputs: Any, encoders: Optional[list]) -> tuple[frozenset, frozenset]:
    """The definitions (fingerprints) and the input names that a call's external arrays may name: the observation
    encoders' definitions, or without encoders the definition of the attached handles."""
    specs = [e.spec for e in encoders] if encoders else [handle.spec for handle in (obs_inputs or {})][:1]
    return (frozenset(spec.fingerprint for spec in specs),
            frozenset(record["name"] for spec in specs for record in spec.to_dict()["inputs"]))


def external_inputs(attachments: tuple, definitions: frozenset, declared: frozenset, inputs: Any) -> Optional[dict]:
    """A call's ``inputs`` ({input handle or name: arrays}) keyed by input name, resolved against the attachments: a
    key names an input attached with an ExternalInput, by name or by its handle of one of the environment's
    ``definitions``. Raises TypeError for a key that is neither and ValueError for a handle of another definition, an
    input without an external provider (``declared``: the definitions' inputs), an unknown name and two keys of one
    input."""
    if inputs is None:
        return None
    if not isinstance(inputs, Mapping):
        raise TypeError("mymyr: inputs= is a dict {input handle or name: arrays}")
    from mymyr.encoding import SpecHandle

    external = {a.name for a in attachments if isinstance(a.provider, ExternalInput)}
    out: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(key, SpecHandle) and key.kind == "input":
            if key.spec.fingerprint not in definitions:
                raise ValueError(f"mymyr: the input handle '{key.key}' belongs to another definition than the "
                                 "observation encoder's")
            name = key.key
        elif isinstance(key, str):
            name = key
        else:
            what = f"a handle of a {key.kind}" if isinstance(key, SpecHandle) else type(key).__name__
            raise TypeError(f"mymyr: inputs= keys are input handles of the observation encoder's definition or input "
                            f"names, not {what}")
        if name not in external:
            if name in declared:
                raise ValueError(f"mymyr: the input '{name}' has no external provider: inputs= takes the arrays of the "
                                 "inputs attached with ExternalInput()")
            raise ValueError(f"mymyr: the observation encoder's definition has no input '{name}'")
        if name in out:
            raise ValueError(f"mymyr: inputs= has two arrays for the input '{name}' (by handle and by name)")
        out[name] = value
    return out
