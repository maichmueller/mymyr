"""Rollout inputs of relation definitions: providers that an environment attaches to the inputs of an encoder's
definition (``mymyr.encoding.EncodingSpec``), and their host implementation over CpuEnvPool batches.

A definition can read inputs beside the states: state words aligned with the row's task, and rows with
columns. In a rollout an environment supplies them through providers attached once, by input handle, when
the environment (its observer) is built:

- :class:`PreviousObservation` for a ``state_words`` input: each environment's previous observed state. An environment
  attaches one itself, under the name ``previous``, for an encoder that compares the goals with a previous state
  (``encoder.reads_previous``: the added and kept parts of the goals);
- :class:`TransitionRecorder` for a ``rows`` input: a ring of each environment's executed transitions;
- :class:`ExternalInput` for any input: arrays that the caller produces.

The environments (``mymyr.rl.torch.BatchedEnv``, ``mymyr.rl.jax.Env``, the Gymnasium environments and
:class:`HostInputs` over a ``CpuEnvPool``) keep the providers' state per environment, update it with fixed array
operations at every reset and step (no per-fact or per-step callback) and give the encoder ready arrays. The same
definition accepts explicit arrays in an offline call, such as the arrays an observation's ``inputs`` holds.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import numpy as np

from mymyr.encoding._spec import RowRing
from mymyr.rl._ops import host_array
from mymyr.rl._state import EnvSnapshot, check_layout, check_rows, row_index

__all__ = [
    "Attachment",
    "ExternalInput",
    "HostInputs",
    "PreviousObservation",
    "Trace",
    "TransitionRecorder",
    "attach",
    "encode_inputs",
]

# The name of the attachment that an encoder with added or kept parts of the goals reads.
PREVIOUS = "previous"

# The int32 columns a recorder can give a field of the rows.
FIELD_COLUMNS = ("age", "clock", "timestamp")
# The columns a recorder can give another column of the rows, by its type: the transition's effects for signed atom
# masks, its label for tagged bindings, the state before it for states.
ITEM_COLUMNS = {"effects": "signed_atom_masks", "action": "tagged_binding", "state": "states"}


@dataclass(frozen=True)
class PreviousObservation:
    """The provider of a ``state_words`` input: per environment, the state words of its previous observation, numbered
    by the environment's task.

    A step makes the observed state the previous one (its pre-step state), whether it moves or not: after a step that
    does not move (an invalid action, a stuck or an absorbing state) ``previous`` equals the current state. A reset (a
    partial one, an autoreset, one into another instance or domain) sets ``previous`` to the new state, so that the
    first observation of an episode has no newly true facts; so does a refresh of a row whose task id changed. The
    final observation of an autoresetting step sees the pre-step state of its episode.

    An encoder that compares the goals with a previous state (``encoder.reads_previous``) needs no attachment from the
    caller: the environment attaches this provider as ``previous`` itself, with whole state rows (their numeric words
    too), which the encoder takes as ``encode(previous=)``."""


@dataclass(frozen=True, init=False)
class TransitionRecorder:
    """The provider of a ``rows`` input: per environment a ring of its last ``capacity`` executed transitions in
    the current episode, oldest first.

    A step appends exactly the transitions it executes: those whose emitted label (the step's ``schema``) is not -1.
    A legal action that leaves the state unchanged is a transition; an invalid action, a stuck state and an absorbing
    goal or dead end are not and leave the ring as it is. For the transition from ``s_t`` to ``s_{t+1}`` the recorder
    samples the pre-step state and the chosen action, appends them, and the successor is encoded against the resulting
    window: a terminal observation sees its terminal transition, and the observation after an autoreset sees an empty
    ring, also when both come from one step. Resets (partial ones, autoresets, refreshes of rows whose task id changed)
    clear the rings of their rows only. A full ring overwrites its oldest item.

    The ring stores only the declared columns:

    - ``fields`` maps each column of the rows to one of the recorder. An int32 column takes one of the clocks:
      ``"clock"`` is the transition's index among the episode's executed transitions (the default age clock),
      ``"age"`` the executed transitions from it to the observation (1 for the newest item), ``"timestamp"`` the
      episode's step counter when the transition was taken (``steps`` before the step: invalid actions count,
      absorbing steps do not). A column of signed masks takes ``"effects"``: ``pos`` the atoms the transition made
      true, ``neg`` those it made false (state words on the environment's task; no derived masks). A column of
      bindings takes ``"action"``: the transition's label. A column of states takes ``"state"``: the state before the
      transition;
    - ``words=True`` the pre-step state words of each transition (on the environment's task). A field mapped to
      ``"state"`` stores them as well;
    - ``action=True`` the transition's label: its schema id (of the environment's domain) and its binding
      (instance-local objects, -1 past the schema's arity), as the step emits them. A field mapped to ``"action"``
      stores it as well.

    Its arrays are in the ring layout: ``count`` [N] items (at most ``capacity``), ``head`` [N] the physical slot of
    the oldest one, and per column ``[N, capacity, ...]`` physical slots; logical item ``j`` (0 the oldest) of row
    ``i`` is at slot ``(head[i] + j) % capacity``. An encoder numbers the items by their logical positions (an item of
    ``batch.nodes(name)`` is a position in this window), never by physical slots.
    """

    capacity: int
    fields: tuple[tuple[str, str], ...]
    words: bool
    action: bool

    def __init__(self, capacity: int, *, fields: Optional[Mapping[str, str]] = None, words: bool = False,
                 action: bool = False) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 1:
            raise ValueError(f"mymyr: a TransitionRecorder needs a capacity of at least 1, not {capacity!r}")
        pairs = []
        for name, column in dict(fields or {}).items():
            if not isinstance(name, str) or (column not in FIELD_COLUMNS and column not in ITEM_COLUMNS):
                raise ValueError(f"mymyr: a TransitionRecorder maps the columns of the rows to one of "
                                 f"{FIELD_COLUMNS + tuple(ITEM_COLUMNS)}, not {name!r}: {column!r}")
            pairs.append((name, column))
        object.__setattr__(self, "capacity", int(capacity))
        object.__setattr__(self, "fields", tuple(sorted(pairs)))
        object.__setattr__(self, "words", bool(words) or any(c == "state" for _, c in pairs))
        object.__setattr__(self, "action", bool(action) or any(c == "action" for _, c in pairs))

    @property
    def clock(self) -> bool:
        """Whether the ring stores the clock column (a field maps to ``"clock"`` or ``"age"``)."""
        return any(c in ("clock", "age") for _, c in self.fields)

    @property
    def timestamp(self) -> bool:
        """Whether the ring stores the timestamp column."""
        return any(c == "timestamp" for _, c in self.fields)

    @property
    def effects(self) -> bool:
        """Whether the ring stores the effects columns (a field maps to ``"effects"``)."""
        return any(c == "effects" for _, c in self.fields)

    def bytes_per_env(self, words: int, label_width: int) -> int:
        """The bytes of one environment's ring: ``12 + capacity * (8 * words [words=True] + 16 * words [effects] +
        4 * (1 + label_width) [action] + 4 [clock] + 4 [timestamp])`` (``count``, ``head`` and the episode's executed
        transitions, then the columns; ``words`` atom words of a state row, ``label_width`` binding columns of a
        label)."""
        w = int(words)
        item = (8 * w * self.words + 16 * w * self.effects + 4 * (1 + int(label_width)) * self.action
                + 4 * self.clock + 4 * self.timestamp)
        return 12 + self.capacity * item

    def trace_fields(self, columns: Mapping[str, Any]) -> dict[str, Any]:
        """The columns of the rows from those of the ring (``clock``, ``age``, ``timestamp``, ``words``, ``added``,
        ``removed``, ``schema``, ``binding``): an int32 field its column, states ``words``, signed masks ``{"pos":
        added, "neg": removed}``, tagged bindings ``{"schema": schema, "binding": binding}``."""
        out: dict[str, Any] = {}
        for name, column in self.fields:
            if column == "effects":
                out[name] = {"pos": columns["added"], "neg": columns["removed"]}
            elif column == "action":
                out[name] = {"schema": columns["schema"], "binding": columns["binding"]}
            elif column == "state":
                out[name] = columns["words"]
            else:
                out[name] = columns[column]
        return out


@dataclass(frozen=True, eq=False)
class ExternalInput:
    """An input that the caller produces: ``value`` holds its arrays in the form the encoder takes for the input
    (state words [N, W]; rows ``{"count": [N], column: [N, K, ...], ...}``, or for one column of objects ``(count [N],
    objects [N, K, arity])``, or a ``RowRing``, with signed masks as ``{"pos", "neg", "derived_pos", "derived_neg"}``
    of ``[N, K, words]`` and bindings as ``{"schema": [N, K], "binding": [N, K, B]}``, or a :class:`Trace`), row ``i``
    for environment ``i`` (rows by offsets have no row per environment: pass the padded ones of
    ``mymyr.encoding.pad_rows``).

    The torch and host environments read ``value`` at every observation, so the producer writes into these arrays in
    place before each step (on a device on the environments' stream: the encoding depends on the producer's work in
    stream order and captures with it). The JAX environment is functional: it takes the arrays with each call
    (``inputs=``), and ``value`` stays None there."""

    value: Any = None


class Trace(NamedTuple):
    """The arrays of a :class:`TransitionRecorder` at an observation, in the ring layout: ``count`` int32 [N] items,
    ``head`` int32 [N] the physical slot of the oldest one (0 for an empty ring), ``fields`` the declared fields (an
    int32 field ``[N, H]``, states ``[N, H, W]``, signed masks ``{"pos", "neg"}`` of ``[N, H, W]`` words, tagged
    bindings ``{"schema", "binding"}`` of int32 ``[N, H]`` and ``[N, H, L]``), and with ``words=True`` / ``action=True``
    the columns ``words`` [N, H, W] (the framework's word form), ``schema`` int32 [N, H] and ``binding`` int32 [N, H, L].
    Physical slots outside a row's live items are unspecified."""

    count: Any
    head: Any
    fields: dict
    words: Any = None
    schema: Any = None
    binding: Any = None

    def logical(self, column: Any) -> Any:
        """A column [N, H, ...] in logical order, oldest item first (a NumPy copy; slots past a row's count hold its
        physical slots past the window)."""
        array = host_array(column, "column")
        n, h = array.shape[:2]
        if h == 0:
            return array.copy()
        slots = (host_array(self.head, "head")[:, None].astype(np.int64) + np.arange(h)) % h
        return np.take_along_axis(array, slots.reshape(n, h, *([1] * (array.ndim - 2))), axis=1)


class Attachment(NamedTuple):
    """A provider attached to an input of a definition, resolved once when the environment is built.

    ``kind`` is the input's kind (``"state_words"``, ``"rows"``), or ``"state_rows"`` for the
    previous states ``previous`` that the environment attaches itself for an encoder that compares the goals with them.
    ``rows`` and ``task`` give the row and task mapping (row ``i`` of every array is environment ``i``, numbered by
    the environment's task), ``dtypes`` the arrays and their dtypes, ``device`` where they live, ``time`` when the
    arrays are taken: ``"previous observation"``, ``"after the transition"`` (the recorder's window includes the
    transition that led to the observation) or ``"caller"`` (an external producer's arrays as they are)."""

    name: str
    kind: str
    provider: Any
    optional: bool
    record: dict
    rows: str
    task: str
    dtypes: tuple
    device: str
    time: str


_KINDS = {PreviousObservation: ("state_words",), TransitionRecorder: ("rows",)}
_TIME = {PreviousObservation: "previous observation", TransitionRecorder: "after the transition", ExternalInput: "caller"}


def _input_records(spec: Any) -> dict[str, dict]:
    """The record of each input of a definition by name, with the kind ``state_words`` or ``rows`` and per column of
    rows its name, type and, for objects, arity, whichever form the definition is written in."""
    out = {}
    for record in spec.to_dict()["inputs"]:
        if record["kind"] == "object_rows":
            record = {**record, "kind": "rows", "fields": [{"name": "objects", "type": "objects",
                                                            "arity": record["arity"]}]}
        elif record["kind"] == "sequence":
            record = {**record, "kind": "rows"}
        out[record["name"]] = record
    return out


def object_list(record: dict) -> bool:
    """Whether the rows of ``record`` have the column of objects ``objects`` alone."""
    return [(f["name"], f["type"]) for f in record.get("fields", ())] == [("objects", "objects")]


def declared_inputs(encoder: Any) -> frozenset:
    """The names of the provided arrays that ``encoder`` reads: the inputs of its definition, and :data:`PREVIOUS` where
    it compares the goals with a previous state."""
    return frozenset(_input_records(encoder.spec)) | ({PREVIOUS} if encoder.reads_previous else set())


def _contract(record: dict) -> dict:
    """What the arrays of an input are: the record without its name, requiredness and window (a provider serves the
    declarations of one contract, whatever window each of them reads)."""
    return {key: value for key, value in record.items() if key not in ("name", "optional", "keep_last")}


def _dtypes(record: dict, provider: Any, words_dtype: str) -> tuple:
    """The arrays of an input and their dtypes: the operands of its call (``<input>.<field>.pos`` ... of signed
    masks, ``<input>.<field>.schema`` and ``.binding`` of tagged bindings; a recorder gives no derived masks), then a
    recorder's words and label columns."""
    kind, name = record["kind"], record["name"]
    if kind in ("state_words", "state_rows"):
        return ((name, words_dtype),)
    if object_list(record):
        return ((name + ".count", "int32"), (name + ".objects", "int32"))
    recorded = isinstance(provider, TransitionRecorder)
    out = [(name + ".count", "int32"), (name + ".head", "int32")]
    for f in record.get("fields", ()):
        field = f"{name}.{f['name']}"
        if f["type"] == "signed_atom_masks":
            parts = ("pos", "neg") if recorded else ("pos", "neg", "derived_pos", "derived_neg")
            out += [(f"{field}.{p}", words_dtype) for p in parts]
        elif f["type"] == "tagged_binding":
            out += [(field + ".schema", "int32"), (field + ".binding", "int32")]
        elif f["type"] == "states":
            out += [(field, words_dtype)] if recorded else [(field, words_dtype), (field + ".derived", words_dtype)]
        else:
            out.append((field, "int32"))
    if recorded:
        if provider.words:
            out.append((record["name"] + ".words", words_dtype))
        if provider.action:
            out += [(record["name"] + ".schema", "int32"), (record["name"] + ".binding", "int32")]
    return tuple(out)


def attach(inputs: Optional[Mapping[Any, Any]], encoders: Optional[list], *, device: str = "cpu",
           words_dtype: str = "uint64") -> tuple[Attachment, ...]:
    """Resolves ``inputs`` ({input handle: provider}) against the definitions of ``encoders`` (one per domain; None:
    the handles' own definition) into attachments sorted by input name.

    The definitions of several domains may declare an input of one name: one provider serves them when they declare
    it alike (its kind, fields and their types, arity and dtype; the windows may differ), and the input is required
    when any of them requires it. Encoders that compare the goals with a previous state (``reads_previous``) add the
    attachment ``previous`` of the kind ``state_rows``.

    Raises TypeError for a key that is no input handle or a value that is no provider, and ValueError for a handle of
    another definition, an input that the definitions declare differently, a provider of another input kind, a
    recorder whose fields do not cover the columns of the rows exactly, and, given encoders, a required input of their
    definitions without a provider."""
    inputs = {} if inputs is None else inputs
    if not isinstance(inputs, Mapping):
        raise TypeError("mymyr: obs_inputs must be a dict {input handle: provider}")
    from mymyr.encoding import SpecHandle

    specs = [] if not encoders else [e.spec for e in encoders]
    fingerprints = {s.fingerprint for s in specs}
    declared: dict[str, dict] = {}
    required: set[str] = set()
    for spec in specs:
        for name, record in _input_records(spec).items():
            other = declared.setdefault(name, record)
            if other["kind"] != record["kind"]:
                raise ValueError(f"mymyr: the input '{name}' is {other['kind']} in one domain's definition and "
                                 f"{record['kind']} in another")
            if _contract(other) != _contract(record):
                raise ValueError(f"mymyr: the input '{name}' is declared differently in the definitions of two domains "
                                 f"({_contract(other)} and {_contract(record)}): one provider cannot serve both "
                                 "(give the inputs other names)")
            if not record["optional"]:
                required.add(name)
    out: dict[str, Attachment] = {}
    own = None
    for handle, provider in inputs.items():
        if not isinstance(handle, SpecHandle) or handle.kind != "input":
            raise TypeError(f"mymyr: obs_inputs keys are input handles of a definition (spec.input.state_words, "
                            f"spec.input.rows), not {type(handle).__name__}")
        if not isinstance(provider, (PreviousObservation, TransitionRecorder, ExternalInput)):
            raise TypeError(f"mymyr: the provider of the input '{handle.key}' is a PreviousObservation, a "
                            f"TransitionRecorder or an ExternalInput, not {type(provider).__name__}")
        spec = handle.spec
        if specs:
            if spec.fingerprint not in fingerprints:
                raise ValueError(f"mymyr: the input handle '{handle.key}' belongs to another definition than the "
                                 "observation encoder's")
        elif own is None:
            own = spec.fingerprint
        elif spec.fingerprint != own:
            raise ValueError("mymyr: the obs_inputs handles belong to different definitions")
        record = _input_records(spec)[handle.key]
        name, kind = record["name"], record["kind"]
        if name in out:
            raise ValueError(f"mymyr: the input '{name}' has two providers")
        allowed = _KINDS.get(type(provider))
        if allowed is not None and kind not in allowed:
            raise ValueError(f"mymyr: a {type(provider).__name__} provides a {allowed[0]} input; '{name}' is {kind}")
        if isinstance(provider, TransitionRecorder):
            types = {f["name"]: f["type"] for f in record.get("fields", ())}
            mapped = sorted(f for f, _ in provider.fields)
            if sorted(types) != mapped:
                raise ValueError(f"mymyr: the recorder of the rows '{name}' maps the columns {mapped}; the rows "
                                 f"declare {sorted(types)} (each column needs one of the recorder)")
            for field, column in provider.fields:
                want = ITEM_COLUMNS.get(column, "int32")
                if types[field] != want:
                    allowed = [c for c, t in ITEM_COLUMNS.items() if t == types[field]] or list(FIELD_COLUMNS)
                    raise ValueError(f"mymyr: the column '{field}' of the rows '{name}' is {types[field]}: a "
                                     f"recorder gives it {' or '.join(repr(c) for c in allowed)}, not {column!r}")
        optional = name not in required if specs else bool(record["optional"])
        out[name] = Attachment(name, kind, provider, optional, record, "env", "row",
                               _dtypes(record, provider, words_dtype), device, _TIME[type(provider)])
    for name in declared:
        if name in required and name not in out:
            raise ValueError(f"mymyr: the required input '{name}' of the observation encoder's definition has no "
                             "provider: attach one with obs_inputs={handle: provider} (PreviousObservation, "
                             "TransitionRecorder or ExternalInput)")
    if encoders and any(e.reads_previous for e in encoders):
        if PREVIOUS in declared:  # a definition with such goals declares no input of this name: another domain's does
            raise ValueError(f"mymyr: the input '{PREVIOUS}' of one domain's definition has the name of the previous "
                             "states that another domain's encoder compares the goals with: name the input otherwise")
        record = {"name": PREVIOUS, "kind": "state_rows", "optional": False}
        out[PREVIOUS] = Attachment(PREVIOUS, "state_rows", PreviousObservation(), False, record, "env", "row",
                                   _dtypes(record, None, words_dtype), device, _TIME[PreviousObservation])
    return tuple(out[name] for name in sorted(out))


def domain_inputs(attachments: tuple[Attachment, ...], encoders: list) -> tuple[tuple[str, ...], ...]:
    """Per encoder (one per domain) the names of the attached inputs it reads (:func:`declared_inputs`): the inputs its
    rows are encoded with."""
    names = [a.name for a in attachments]
    out = []
    for encoder in encoders:
        declared = declared_inputs(encoder)
        out.append(tuple(name for name in names if name in declared))
    return tuple(out)


def state_width(attachments: tuple[Attachment, ...], words: int, row_words: int) -> int:
    """The words that the providers keep of a state row: its atom words ``words``, or all ``row_words`` for an encoder
    that takes the previous states as rows (the numeric words decide derived atoms)."""
    return int(row_words if any(a.kind == "state_rows" for a in attachments) else words)


def bytes_per_env(attachments: tuple[Attachment, ...], words: int, label_width: int,
                  row_words: Optional[int] = None) -> int:
    """The bytes that the providers of ``attachments`` keep per environment: the recorders' rings
    (:meth:`TransitionRecorder.bytes_per_env`), the owner task (4), the previous words (``8 * words``, with a
    PreviousObservation or a recorder of words or effects; ``8 * row_words``, the numeric words too, for an encoder that
    compares the goals with the previous state) and the pre-step timestamp (4, with a timestamp column). External
    arrays are the caller's and not counted. ``row_words``: default ``words``."""
    if not attachments:
        return 0
    recorders = [a.provider for a in attachments if isinstance(a.provider, TransitionRecorder)]
    total = 4 + sum(r.bytes_per_env(words, label_width) for r in recorders)
    if any(isinstance(a.provider, PreviousObservation) for a in attachments) or any(
            r.words or r.effects for r in recorders):
        total += 8 * state_width(attachments, words, words if row_words is None else row_words)
    if any(r.timestamp for r in recorders):
        total += 4
    return total


def inputs_layout(attachments: tuple) -> dict[str, Any]:
    """What the providers of ``attachments`` keep per environment, by input name. The arrays of an external input are
    the caller's and no state of the environments."""
    out: dict[str, Any] = {}
    for a in attachments:
        if isinstance(a.provider, PreviousObservation):
            out[a.name] = {"provider": "PreviousObservation", **({"rows": "state"} if a.kind == "state_rows" else {})}
        elif isinstance(a.provider, TransitionRecorder):
            r = a.provider
            recorded = {column for _, column in r.fields}
            recorded |= {name for name, kept in (("words", r.words), ("action", r.action)) if kept}
            out[a.name] = {"provider": "TransitionRecorder", "capacity": r.capacity, "columns": sorted(recorded)}
    return out


def needs_labels(attachments: tuple[Attachment, ...]) -> bool:
    """Whether a recorder stores the actions' bindings (the step must emit them)."""
    return any(isinstance(a.provider, TransitionRecorder) and a.provider.action for a in attachments)


def check_external(attachment: Attachment, rows: int, device_ok: Any) -> None:
    """Checks the arrays of an ExternalInput: every array leads with the environment rows and lives where
    ``device_ok(array)`` says (ValueError otherwise)."""

    def leaves(value: Any) -> list:
        if isinstance(value, RowRing):
            return leaves((value.count, value.head, value.first, value.fields))
        if isinstance(value, Mapping):
            return [x for v in value.values() for x in leaves(v)]
        if isinstance(value, (tuple, list)):
            return [x for v in value for x in leaves(v)]
        return [value]

    value = attachment.provider.value
    if value is None:
        raise ValueError(f"mymyr: the ExternalInput of '{attachment.name}' needs its arrays (ExternalInput(value)) in "
                         "an environment that reads them at every observation")
    for array in leaves(value):
        if array is None:
            continue
        shape = getattr(array, "shape", None)
        if shape is None or len(shape) == 0 or shape[0] != rows:
            raise ValueError(f"mymyr: the arrays of the external input '{attachment.name}' lead with the {rows} "
                             f"environments, not shape {shape}")
        if not device_ok(array):
            raise ValueError(f"mymyr: the arrays of the external input '{attachment.name}' live on "
                             f"{getattr(array, 'device', 'the host')}, not on the environments' device "
                             f"{attachment.device}")


# ---------------------------------------------------------------------------------------------- the host providers


class _HostRing:
    """One recorder's ring over N environments in NumPy arrays (updated in place)."""

    def __init__(self, recorder: TransitionRecorder, n: int, words: int, label_width: int) -> None:
        H = recorder.capacity
        self.recorder = recorder
        self.count = np.zeros(n, np.int32)
        self.head = np.zeros(n, np.int32)
        self.executed = np.zeros(n, np.int32)
        self.clock = np.zeros((n, H), np.int32) if recorder.clock else None
        self.timestamp = np.zeros((n, H), np.int32) if recorder.timestamp else None
        self.words = np.zeros((n, H, words), np.uint64) if recorder.words else None
        self.schema = np.zeros((n, H), np.int32) if recorder.action else None
        self.binding = np.zeros((n, H, label_width), np.int32) if recorder.action else None
        self.added = np.zeros((n, H, words), np.uint64) if recorder.effects else None
        self.removed = np.zeros((n, H, words), np.uint64) if recorder.effects else None

    def append(self, rows: np.ndarray, moved: np.ndarray, pre_words: np.ndarray, post_words: np.ndarray,
               pre_steps: np.ndarray, schema: np.ndarray, binding: np.ndarray) -> None:
        """Appends the executed transitions (``moved``) of ``rows``: from ``pre_words`` to ``post_words``."""
        rows = rows[moved]
        if not len(rows):
            return
        H = self.recorder.capacity
        count, head = self.count[rows], self.head[rows]
        slot = (head + count) % H
        if self.clock is not None:
            self.clock[rows, slot] = self.executed[rows]
        if self.timestamp is not None:
            self.timestamp[rows, slot] = pre_steps[moved]
        if self.words is not None:
            self.words[rows, slot] = pre_words[moved]
        if self.added is not None:
            pre, post = pre_words[moved], post_words[moved]
            self.added[rows, slot] = post & ~pre
            self.removed[rows, slot] = pre & ~post
        if self.schema is not None:
            self.schema[rows, slot] = schema[moved]
            width = min(binding.shape[1], self.binding.shape[2])
            self.binding[rows, slot] = -1
            self.binding[rows, slot, :width] = binding[moved][:, :width]
        full = count == H
        self.head[rows] = np.where(full, (head + 1) % H, head)
        self.count[rows] = np.where(full, count, count + 1)
        self.executed[rows] += 1

    def columns(self) -> dict[str, Optional[np.ndarray]]:
        """The ring's arrays by name (None: not recorded)."""
        return {name: array for name, array in vars(self).items() if name != "recorder"}

    def clear(self, rows: np.ndarray) -> None:
        self.count[rows] = 0
        self.head[rows] = 0
        self.executed[rows] = 0

    def trace(self, rows: Any) -> Trace:
        take = lambda a: None if a is None else a[rows].copy()  # noqa: E731
        columns = dict(clock=take(self.clock), timestamp=take(self.timestamp), words=take(self.words),
                       added=take(self.added), removed=take(self.removed), schema=take(self.schema),
                       binding=take(self.binding))
        if self.clock is not None:
            columns["age"] = self.executed[rows][:, None] - columns["clock"]
        fields = self.recorder.trace_fields(columns)
        return Trace(self.count[rows].copy(), self.head[rows].copy(), fields,
                     None if self.words is None else self.words[rows].copy(),
                     None if self.schema is None else self.schema[rows].copy(),
                     None if self.binding is None else self.binding[rows].copy())


class HostInputs:
    """The providers of host environments: the attached providers' state for ``num_envs`` environments of a
    ``CpuEnvPool`` (or any host environment) in NumPy arrays, fed with the pool's batches.

    ``reset(batch)`` and ``step(batch)`` take the ``PoolBatch`` of a reset or a step (of any subset of the
    environments, in the order of their env ids; a batch's rows may be narrower than ``words``). A step takes the
    pre-step state and episode step counter of each of its environments from the batch before (the providers keep the
    current rows), appends its executed transitions, returns the inputs of its final observations (the reached
    states before an autoreset, with the transition appended) and then clears the rows that the pool autoreset.
    ``arrays(env_ids)`` gives the inputs of the current observations: ``{input name: arrays}`` in the form the encoder
    takes (state words uint64 [B, words], a recorder's :class:`Trace`, an external input's value), owned copies.

    ``attachments``: :func:`attach`'s result, or a dict {input handle: provider} with ``encoders`` (one per domain)
    to check it against (None: the encoders need no provider but the previous states, which are attached here).
    ``words``: the atom words of a row (the table's or suite's ``words``); ``numeric_words``: its numeric words, needed
    with an encoder that compares the goals with the previous state over tasks that have them; ``label_width``: the
    pool's; ``autoreset``: whether the pool autoresets finished environments within the step."""

    def __init__(self, attachments: Any, *, num_envs: int, words: int, label_width: int, autoreset: bool,
                 encoders: Optional[list] = None, numeric_words: int = 0) -> None:
        if not isinstance(attachments, tuple):
            attachments = attach(attachments, encoders)
        n = int(num_envs)
        self.attachments = attachments
        self.num_envs = n
        self.words = int(words)
        self.state_words = state_width(attachments, self.words, self.words + int(numeric_words))
        self.label_width = int(label_width)
        self.autoreset = bool(autoreset)
        self.task = np.full(n, -1, np.int32)
        recorders = [a for a in attachments if isinstance(a.provider, TransitionRecorder)]
        # the previous words, and the current ones a step takes them from, when a provider reads them
        self.previous = self.current = None
        if any(isinstance(a.provider, PreviousObservation) for a in attachments) or any(
                a.provider.words or a.provider.effects for a in recorders):
            self.previous = np.zeros((n, self.state_words), np.uint64)
            self.current = np.zeros((n, self.state_words), np.uint64)
        # the episode step counter of the current observation, when a recorder stamps its items with it
        self.steps = np.zeros(n, np.int32) if any(a.provider.timestamp for a in recorders) else None
        self.rings = {a.name: _HostRing(a.provider, n, self.words, self.label_width) for a in recorders}
        for a in attachments:
            if isinstance(a.provider, ExternalInput):
                check_external(a, n, lambda array: isinstance(array, np.ndarray))

    @property
    def nbytes_per_env(self) -> int:
        """The bytes these providers allocate per environment: the state :func:`bytes_per_env` counts and, beside
        the previous words, the current ones a step takes them from."""
        return sum(array.nbytes for array in self._columns().values()) // max(self.num_envs, 1)

    def _rows(self, batch: Any) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(batch.env_ids, np.int64), self._state_rows(batch, batch.states)

    def _state_rows(self, batch: Any, states: Any) -> np.ndarray:
        """``states`` (rows of ``batch``) as wide as the kept rows: the atom words, then the numeric ones if kept."""
        states = np.asarray(states)
        out = np.zeros((len(states), self.state_words), np.uint64)
        w = min(int(batch.words), self.words)
        out[:, :w] = states[:, :w]
        if self.state_words > self.words:
            out[:, self.words:] = states[:, int(batch.words):]
        return out

    def reset(self, batch: Any) -> None:
        """Takes a reset's batch: its environments start with ``previous`` = their states and empty rings."""
        ids, words = self._rows(batch)
        self._start(ids, words, np.asarray(batch.task_ids), np.asarray(batch.steps))

    def _start(self, ids: np.ndarray, words: np.ndarray, task_ids: np.ndarray, steps: np.ndarray) -> None:
        if self.previous is not None:
            self.current[ids] = words
            self.previous[ids] = words
        for ring in self.rings.values():
            ring.clear(ids)
        self.task[ids] = task_ids
        if self.steps is not None:
            self.steps[ids] = steps

    def step(self, batch: Any) -> dict[str, Any]:
        """Takes a step's batch and returns the inputs of its final observations (the reached states before the
        autoreset, in the batch's rows); then the autoreset rows start empty."""
        if not batch.stepped:
            raise ValueError("mymyr: HostInputs.step takes a step's batch (use reset for a reset's)")
        ids, words = self._rows(batch)
        pre = None if self.current is None else self.current[ids]
        # the reached states before the autoreset
        post = None if pre is None else self._state_rows(batch, batch.final_states)
        schema = np.asarray(batch.schema)
        moved = schema >= 0
        pre_steps = None if self.steps is None else self.steps[ids]
        for ring in self.rings.values():
            ring.append(ids, moved, None if pre is None else pre[:, : self.words],
                        None if post is None else post[:, : self.words], pre_steps, schema, np.asarray(batch.binding))
        if self.previous is not None:
            self.previous[ids] = pre
        final = self.arrays(ids)
        task_ids, steps = np.asarray(batch.task_ids), np.asarray(batch.steps)
        if self.current is not None:
            self.current[ids] = words
        if self.steps is not None:
            self.steps[ids] = steps
        self.task[ids] = task_ids
        if self.autoreset:
            done = np.asarray(batch.terminated) | np.asarray(batch.truncated)
            self._start(ids[done], words[done], task_ids[done], steps[done])
        return final

    def _columns(self) -> dict[str, np.ndarray]:
        """The providers' state by column name, each [num_envs, ...]."""
        columns = {"task": self.task, "stage": self.current, "pre_steps": self.steps, "previous": self.previous}
        for name, ring in self.rings.items():
            columns.update({f"{name}.{column}": array for column, array in ring.columns().items()})
        return {f"inputs.{name}": array for name, array in columns.items() if array is not None}

    def _layout(self) -> dict[str, Any]:
        return {"words": self.words, "label_width": self.label_width, "obs_inputs": inputs_layout(self.attachments)}

    def snapshot(self) -> EnvSnapshot:
        """A copy of the providers' state (:class:`mymyr.rl.EnvSnapshot`), to be taken with the pool's snapshot. The
        arrays of external inputs are the caller's and not in it."""
        return EnvSnapshot(self.num_envs, {name: array.copy() for name, array in self._columns().items()},
                           self._layout())

    def restore(self, snapshot: EnvSnapshot, env_ids: Any = None, *, index: Any = None) -> None:
        """The environments ``env_ids`` (None: every one) continue from the rows ``index`` of ``snapshot`` (None:
        environment ``e`` from row ``e``), as those of the pool's ``restore`` with the same arguments: after it, in
        place of ``reset`` with its batch."""
        call = "HostInputs.restore"
        if not isinstance(snapshot, EnvSnapshot):
            raise TypeError(f"mymyr: {call} takes a mymyr.rl.EnvSnapshot, not {type(snapshot).__name__}")
        check_layout(call, snapshot.layout, self._layout())
        envs = np.arange(self.num_envs) if env_ids is None else host_array(env_ids, "env_ids", np.int64)
        rows = row_index(index)
        check_rows(call, snapshot.rows, self.num_envs if rows is None else len(envs), rows is not None)
        rows = envs if rows is None else rows
        if rows.shape != envs.shape:
            raise ValueError(f"mymyr: {call}: index has {len(rows)} rows for {len(envs)} environments")
        for what, ids, end in (("env_ids", envs, self.num_envs), ("index", rows, snapshot.rows)):
            if len(ids) and (ids.min() < 0 or ids.max() >= end):
                raise ValueError(f"mymyr: {call}: {what} must be in [0, {end})")
        for name, array in self._columns().items():
            array[envs] = snapshot.arrays[name][rows]

    def arrays(self, env_ids: Any = None) -> dict[str, Any]:
        """The inputs of the current observations of ``env_ids`` (None: every environment, in env order)."""
        rows = np.arange(self.num_envs) if env_ids is None else host_array(env_ids, "env_ids", np.int64)
        out: dict[str, Any] = {}
        for a in self.attachments:
            if isinstance(a.provider, PreviousObservation):
                out[a.name] = (self.previous if a.kind == "state_rows" else self.previous[:, : self.words])[rows].copy()
            elif isinstance(a.provider, TransitionRecorder):
                out[a.name] = self.rings[a.name].trace(rows)
            else:
                out[a.name] = _take(a.provider.value, rows)
        return out


def _ring_of(ring: RowRing, take: Any) -> RowRing:
    """``take`` of every array of a RowRing."""
    return RowRing(take(ring.count), take(ring.head), take(ring.first), **take(ring.fields))


def _take(value: Any, rows: np.ndarray) -> Any:
    """The rows of an external value (arrays, tuples, dicts and Traces of them)."""
    if isinstance(value, Trace):
        return Trace(*(_take(v, rows) for v in value))
    if isinstance(value, RowRing):
        return _ring_of(value, lambda v: _take(v, rows))
    if isinstance(value, Mapping):
        return {k: _take(v, rows) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_take(v, rows) for v in value)
    if value is None:
        return None
    return np.asarray(value)[rows].copy()


def take_rows(inputs: Mapping[str, Any], rows: Any) -> dict[str, Any]:
    """The rows ``rows`` of every array of ``inputs`` (NumPy arrays or torch tensors; Traces, dicts and tuples of
    them), as new arrays."""

    def take(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, Trace):
            return Trace(take(value.count), take(value.head), take(value.fields), take(value.words),
                         take(value.schema), take(value.binding))
        if isinstance(value, RowRing):
            return _ring_of(value, take)
        if isinstance(value, Mapping):
            return {k: take(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(take(v) for v in value)
        return value[rows]

    return {name: take(value) for name, value in inputs.items()}


def encode_inputs(encoder: Any, inputs: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The keywords with which ``encoder`` encodes the rows of ``inputs`` ({input name: arrays}, what an environment's
    observation, step or rollout holds as ``inputs``): ``encoder.encode(states, task_ids, **encode_inputs(encoder,
    inputs))``, the same for ``mymyr.encoding.jax.encode`` and, over a suite, for a ``SuiteEncoder``.

    ``previous`` are the previous states of an encoder that compares the goals with them (``encoder.reads_previous``),
    ``inputs`` the arrays of its definition's inputs by name (an encode call reads a recorder's :class:`Trace` as it
    reads a ``RowRing``, the logical window oldest first). Empty (None or no arrays): no keywords."""
    given = dict(inputs or {})
    out: dict[str, Any] = {}
    if encoder.reads_previous and PREVIOUS in given:
        out[PREVIOUS] = given.pop(PREVIOUS)
    if given:
        out["inputs"] = given
    return out


def probe_inputs(attachments: tuple[Attachment, ...], words: np.ndarray) -> dict[str, Any]:
    """The inputs of the first observation of an episode whose state words are ``words`` [B, W]: previous = the
    words, empty rings, and the external arrays' first B rows."""
    b = words.shape[0]
    out: dict[str, Any] = {}
    for a in attachments:
        provider = a.provider
        if isinstance(provider, PreviousObservation):
            out[a.name] = words.copy()
        elif isinstance(provider, TransitionRecorder):
            H = provider.capacity
            zeros = lambda *shape: np.zeros((b, *shape), np.int32)  # noqa: E731
            masks = np.zeros((b, H, words.shape[1]), np.uint64)
            columns = dict(clock=zeros(H), age=zeros(H), timestamp=zeros(H), words=masks, added=masks,
                           removed=masks, schema=zeros(H), binding=zeros(H, 1))
            out[a.name] = Trace(zeros(), zeros(), provider.trace_fields(columns), masks if provider.words else None,
                                zeros(H) if provider.action else None, zeros(H, 1) if provider.action else None)
        elif provider.value is not None:
            out[a.name] = take_rows({a.name: provider.value}, slice(0, b))[a.name]
    return out
