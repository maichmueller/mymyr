"""The framework calls of an encoder: the operands of an encode as one positional list and its arrays as one result
list (the call signature, version 2), shared by the torch operator ``mymyr::encode_flat_v2`` (``mymyr.rl.torch``) and
the XLA FFI target ``mymyr_encode_flat_v2`` (``mymyr.encoding.jax``).

The positional list has one slot per operand of the encoder's logical signature (``encoder.signature["operands"]``:
the states, task ids, derived words, the goal, subgoal, history and expansion arrays the schema has, the previous states
and their derived words where it compares the goals with them, the constant literals of the goals and the subgoal
layers, then the definition's inputs by name: state words as one array, rows as ``<name>.count``, ``<name>.head``
(``<name>.first`` for rows that columns refer to) and the arrays of each column by name, ``<name>.<column>`` or
``<name>.<column>.<part>``), then one slot for the live rows; None marks an absent operand. Which slots are given (the
presence bitmap) selects the variant: a present operand may be empty (extent 0), and changing the bitmap selects another
variant. The results are the arrays the schema stores
in the order of the flat batch, then each collection's offsets, entity ids and fields, then ``sizes``.

:func:`operands` binds the arguments of ``FlatRelationEncoder.encode`` to the slots by input handle or name once per
call; a :class:`CallBinding` binds a fixed set of them once and places positional arrays in a tight loop.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Mapping
from typing import Any, Optional

from mymyr._core import _encoding
from mymyr.encoding._device import _BINDING_PARTS, _MASK_PARTS, _definition, _field_parts, _need_previous
from mymyr.encoding._spec import call_inputs

__all__ = ["CallBinding", "Template", "capacities_of", "operands", "template"]


def _error(message: str) -> ValueError:
    return ValueError(f"mymyr: encoding: {message}")


def _eval(extent: str, values: Mapping[str, int]) -> int:
    """The value of a symbolic extent: a sum of products of decimal constants and symbols."""
    total = 0
    for term in extent.split("+"):
        value = 1
        for factor in term.split("*"):
            value *= int(factor) if factor.isdigit() else values[factor]
        total += value
    return total


class Variant:
    """One variant of an encoder's call: its operands (the present slots) and results with dtypes and symbolic
    extents (``signature``), for a word form."""

    __slots__ = ("signature", "slots", "results", "names", "words", "live")

    def __init__(self, signature: dict, live: bool) -> None:
        self.signature = signature
        # the slot of each passed operand (the live rows: the last slot)
        self.slots = tuple(op["logical"] if op["logical"] >= 0 else -1 for op in signature["operands"])
        self.results = tuple((r["name"], r["dtype"], r["extents"]) for r in signature["results"])
        self.names = tuple(r["name"] for r in signature["results"])
        self.words = tuple(bool(w) for w in signature["words"])
        self.live = live

    def result_shapes(self, values: Mapping[str, int]) -> list[tuple[int, ...]]:
        return [tuple(_eval(e, values) for e in extents) for _, _, extents in self.results]


class Template:
    """What the calls of an encoder share: its logical operands, the slots of its inputs and collections, and its
    variants by presence bitmap and form."""

    __slots__ = ("encoder", "names", "index", "inputs", "input_index", "groups", "required", "collections", "relations",
                 "reads_previous", "variants", "lock", "__weakref__")

    def __init__(self, encoder: Any) -> None:
        signature = encoder.signature
        if signature is None:
            raise _error("a horizon schema has no call signature")
        self.encoder = weakref.ref(encoder)
        self.names = tuple(op["name"] for op in signature["operands"])
        self.index = {name: k for k, name in enumerate(self.names)}
        if encoder.custom:
            inputs, self.collections = _definition(encoder)
            # per input its name, kind, arity and its columns (name, type)
            self.inputs = inputs
        else:
            self.inputs, self.collections = (), ()
        self.input_index = {entry[0]: k for k, entry in enumerate(self.inputs)}
        self.groups = frozenset(name[:k] for name, *_ in self.inputs for k, c in enumerate(name) if c == ".")
        # per required input the slots of its arrays, and the slot, dtype and shape over no rows of those it must have
        self.required = []
        given = signature["operands"]
        for name, kind, _, fields in self.inputs:
            slots = [self.index[part] for part in _field_names(name, kind, fields) if part in self.index]
            arrays = [(k, given[k]["dtype"], tuple(int(e) if e.isdigit() else 0 for e in given[k]["extents"]))
                      for k in slots if not given[k]["optional"]]
            if arrays:
                self.required.append((slots, arrays))
        self.relations = encoder.num_relations
        self.reads_previous = bool(encoder.reads_previous)
        self.variants: dict = {}
        self.lock = threading.Lock()

    def variant(self, present: tuple[bool, ...], words: str = "words", sizes: str = "words",
                scratch: bool = False) -> Variant:
        """The variant of the slots `present` (one per logical operand, then the live rows)."""
        key = (present, words, sizes, scratch)
        v = self.variants.get(key)
        if v is None:
            encoder = self.encoder()
            signature = _encoding.call_signature(encoder, list(present[:-1]), words, sizes, present[-1], scratch)
            v = Variant(signature, present[-1])
            with self.lock:
                self.variants.setdefault(key, v)
        return v

    def complete(self, slots: list, graphs: Any, empty: Callable[[tuple[int, ...], str], Any]) -> None:
        """Fills the slots of the required inputs that a call without rows leaves out with arrays without elements
        (``empty(shape, dtype)``): the call reads no input, and every variant of the signature has its required ones."""
        missing = [arrays for own, arrays in self.required if all(slots[k] is None for k in own)]
        if missing and graphs == 0:  # `graphs` may be symbolic: it is only compared where the answer matters
            for arrays in missing:
                for k, dtype, shape in arrays:
                    slots[k] = empty(shape, dtype)

    def values(self, graphs: int, capacities: tuple[int, ...]) -> dict[str, int]:
        """The values of the result symbols for `graphs` rows and the capacities (entities, args, targets, history,
        then one per collection)."""
        values = {"G": graphs, "R": self.relations, "E": capacities[0], "A": capacities[1], "T": capacities[2],
                  "S": capacities[3], "Z": 0}
        for collection, c in zip(self.collections, capacities[4:], strict=True):
            values[f"C[{collection.name}]"] = c
        return values


_templates: "weakref.WeakKeyDictionary[Any, Template]" = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def template(encoder: Any) -> Template:
    with _lock:
        t = _templates.get(encoder)
        if t is None:
            t = _templates[encoder] = Template(encoder)
        return t


def capacities_of(encoder: Any, capacities: Mapping[str, Any]) -> tuple[int, ...]:
    """The capacities of a call: (entities, args, targets, history, then one per collection of the definition in its
    order) from a ``capacities`` dict (``collections``: a dict by collection name or handle, or a sequence in
    definition order)."""
    t = template(encoder)
    if not isinstance(capacities, Mapping):
        raise _error(f"capacities must be a dict, not {type(capacities).__name__}")
    unknown = set(capacities) - {"graphs", "entities", "args", "targets", "history", "collections"}
    if unknown:
        raise _error(f"capacities of a call take 'graphs', 'entities', 'args', 'targets', 'history' and "
                     f"'collections', not '{sorted(unknown, key=str)[0]}'")
    out = []
    for key in ("entities", "args", "targets", "history"):
        n = capacities.get(key, 0)
        if isinstance(n, bool) or not hasattr(n, "__index__") or n.__index__() < 0:
            raise _error(f"capacities['{key}'] must be an int of at least 0, not {n!r}")
        out.append(n.__index__())
    given = capacities.get("collections")
    if not t.collections:
        if given:
            raise _error("the schema has no collections: capacities takes no 'collections'")
        return tuple(out)
    if given is None:
        raise _error("the definition has collections: capacities needs 'collections', each collection's capacity by "
                     "name or handle")
    per = [None] * len(t.collections)
    if isinstance(given, Mapping):
        encoder = t.encoder()
        for key, n in given.items():
            per[_encoding.definition_index(encoder, key, True)] = n
    else:
        per = list(given)
    if len(per) != len(t.collections) or any(n is None for n in per):
        raise _error(f"capacities['collections'] needs the capacity of each of the {len(t.collections)} collections")
    return (*out, *(int(n) for n in per))


# The arrays of a column that has several, by the type of the column.
_PARTS = {"signed_atom_masks": tuple(f".{p}" for p in _MASK_PARTS),
          "tagged_binding": tuple(f".{p}" for p in _BINDING_PARTS), "states": ("", ".derived")}


def _field_names(name: str, kind: str, fields: tuple) -> list[str]:
    """The operand names of one input: its words, its count and objects, or its count, head and first (an operand of
    rows that columns refer to alone) and the arrays of its columns (_PARTS)."""
    if kind == "state_words":
        return [name]
    if kind == "objects":
        return [f"{name}.count", f"{name}.first", f"{name}.objects"]
    out = [f"{name}.count", f"{name}.head"]
    if all(field != "first" for field, _ in fields):  # an older definition can have a column of that name
        out.append(f"{name}.first")
    for field, kind in fields:
        out += [f"{name}.{field}{p}" for p in _PARTS.get(kind, ("",))]
    return out


def _input_parts(name: str, kind: str, fields: tuple, value: Any) -> dict[str, Any]:
    """The arrays of one input's value by part: ``{"": words}``, ``{"count", "objects"}`` or ``{"count", "head",
    "first", <column>...}``, with ``<column>.pos`` ... for a column of several arrays (_PARTS)."""
    if kind == "state_words":
        return {"": value}
    if kind == "objects":
        if isinstance(value, Mapping) and set(value) <= {"count", "objects", "first"}:
            return {"count": value.get("count"), "objects": value.get("objects"), "first": value.get("first")}
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return {"count": value[0], "objects": value[1]}
        raise _error(f"the input '{name}' is rows of objects, in a framework call (count, objects) or {{'count': "
                     "count, 'objects': objects} with an optional 'first', count int32 [N] and objects int32 "
                     "[N, K, arity]; rows without padding (offsets) are padded by mymyr.encoding.pad_rows")
    if isinstance(getattr(value, "fields", None), Mapping) and hasattr(value, "count") and hasattr(value, "head"):
        count, head, named = value.count, value.head, dict(value.fields)  # a RowRing or a recorder's Trace
        first = getattr(value, "first", None)
    elif isinstance(value, Mapping):
        if "offsets" in value:
            raise _error(f"the input '{name}' is rows without padding (offsets), which a framework call does not take: "
                         "pass padded rows (mymyr.encoding.pad_rows)")
        controls = ("count", "head") if any(f == "first" for f, _ in fields) else ("count", "head", "first")
        count, head, first = value.get("count"), value.get("head"), value.get("first") if len(controls) == 3 else None
        named = {k: v for k, v in value.items() if k not in controls}
    elif isinstance(value, (tuple, list)) and len(value) == 1 + len(fields):
        count, head, first, named = value[0], None, None, dict(zip((f for f, _ in fields), value[1:], strict=True))
    else:
        raise _error(f"the input '{name}' is rows, in a framework call (count, *columns) with its columns in name "
                     "order, {'count': count, '<column>': values, ...} with an optional 'head' and 'first', or a "
                     "mymyr.encoding.RowRing or a mymyr.rl.Trace; count int32 [N], a column [N, K, ...]")
    derived = {f: named.pop(f"{f}.derived") for f, kind in fields if kind == "states" and f"{f}.derived" in named}
    for f, dtype in fields:  # the arrays of a column by name: `<column>.<part>` for {<column>: {<part>: ...}}
        parts = {"signed_atom_masks": _MASK_PARTS, "tagged_binding": _BINDING_PARTS}.get(dtype, ())
        if f not in named and (given := {p: named.pop(f"{f}.{p}") for p in parts if f"{f}.{p}" in named}):
            named[f] = given
    unknown = set(named) - {f for f, _ in fields}
    if unknown:
        raise _error(f"the input '{name}' has no column {sorted(unknown, key=str)[0]!r}")
    missing = [f for f, _ in fields if f not in named]
    if missing:
        raise _error(f"the column '{missing[0]}' of the input '{name}' is missing")
    out = {"count": count, "head": head}
    if first is not None:
        out["first"] = first
    for field, dtype in fields:
        if dtype in ("signed_atom_masks", "tagged_binding"):
            parts = _MASK_PARTS if dtype == "signed_atom_masks" else _BINDING_PARTS
            out.update(zip((f"{field}.{p}" for p in parts), _field_parts(named[field], name, field, parts, 2)))
        else:
            out[field] = named[field]
            if field in derived:
                out[f"{field}.derived"] = derived[field]
    return out


def _every_row(value: Any, states: Any) -> Any:
    """The goal array ``value`` with a row for each row of ``states``: one row stands for all."""
    shape = getattr(value, "shape", ())
    if not len(shape) or shape[0] != 1 or states.shape[0] == 1:
        return value
    if hasattr(value, "expand"):  # a torch tensor
        return value.expand(states.shape[0], *shape[1:])
    return value.repeat(states.shape[0], axis=0)


_GOALS = ("goal_pos", "goal_neg", "goal_derived_pos", "goal_derived_neg")
_SUBGOALS = ("subgoal_pos", "subgoal_neg", "subgoal_derived_pos", "subgoal_derived_neg")
_HISTORY = ("history_pos", "history_neg", "history_dt", "history_count", "history_derived_pos", "history_derived_neg",
            "history_action_schema", "history_action_binding")


def operands(encoder: Any, states: Any, task_ids: Any = None, *, derived: Any = None, goals: Any = None,
             subgoals: Any = None, history: Any = None, actions: Any = None, inputs: Any = None,
             live: Any = None, of: Optional[Template] = None, previous: Any = None,
             previous_derived: Any = None) -> list:
    """The positional slots of one call: the arguments of ``FlatRelationEncoder.encode`` placed in the encoder's
    logical operand order (None: absent), the live rows last. ``goals`` (pos, neg) or all four masks, with the
    constant literals of a ``GoalMasks`` (``constants``), one row of either for all states or one each; ``subgoals``
    likewise; ``history`` the 3-, 4-, 6- or 8-array forms; ``actions`` an expansion (offsets, schema, binding and
    optional parent, index, status); ``inputs`` {input handle or name: value}; ``previous`` the previous states, for an
    encoder that ``reads_previous``, and ``previous_derived`` their derived words. With the encoder's template ``of``
    and inputs by name, the placement calls nothing native (it traces under torch.compile)."""
    t = template(encoder) if of is None else of
    if inputs and t.groups and any(isinstance(key, str) and key in t.groups for key in inputs):
        states, task_ids, inputs = call_inputs(states, task_ids, inputs, tuple(t.input_index))
    slots: list = [None] * (len(t.names) + 1)
    _need_previous(t, previous is not None, previous_derived is not None)

    def put(name: str, value: Any) -> None:
        if value is None:
            return
        k = t.index.get(name)
        if k is None:
            raise _error(f"the schema has no operand '{name}'")
        slots[k] = value

    put("states", states)
    put("task_ids", task_ids)
    put("derived", derived)
    put("previous", previous)
    put("previous_derived", previous_derived)
    for names, given, what in ((_GOALS, goals, "goals"), (_SUBGOALS, subgoals, "subgoals")):
        if given is None:
            continue
        if isinstance(given, str) or not hasattr(given, "__len__") or len(given) not in (2, 4):
            raise _error(f"{what} must be (pos, neg) or (pos, neg, derived_pos, derived_neg)")
        for name, value in zip(names, given):
            put(name, _every_row(value, states))
        put(f"{what[:-1]}_constants", _every_row(getattr(given, "constants", None), states))
    if history is not None:
        if isinstance(history, str) or not hasattr(history, "__len__") or len(history) not in (3, 4, 6, 8):
            raise _error("history must be (pos, neg, dt), (pos, neg, dt, count), (pos, neg, dt, count, derived_pos, "
                         "derived_neg) or (pos, neg, dt, count, derived_pos, derived_neg, action_schema, "
                         "action_binding)")
        for name, value in zip(_HISTORY, history):
            put(name, value)
    if actions is not None:
        for part in ("offsets", "schema", "binding", "parent", "index", "status"):
            put(f"action_{part}", getattr(actions, part, None))
        if "action_succ" in t.index:  # the definition reads the states that the actions lead to
            if getattr(actions, "succ", None) is None:
                raise _error("the definition reads the states that the actions lead to: pass the expansion with its "
                             "successor states (mymyr.rl.expand), not its labels alone")
            put("action_succ", actions.succ)
            put("action_succ_derived", getattr(actions, "derived", None))
    if inputs:
        if not t.inputs:
            raise _error("inputs are given, but the encoder's schema binds no relation definition with inputs")
        given_inputs = set()
        for key, value in inputs.items():
            k = t.input_index.get(key) if isinstance(key, str) else None
            if k is None:  # a handle, or a name the definition does not have: the encoder's lookup and its errors
                owner = encoder if encoder is not None else t.encoder()
                if owner is None:
                    raise _error("the encoder of the call's template was collected")
                k = _encoding.definition_index(owner, key, False)
            if k in given_inputs:
                raise _error(f"inputs gives the input '{t.inputs[k][0]}' twice")
            given_inputs.add(k)
            if value is None:
                continue
            name, kind, _, fields = t.inputs[k]
            for part, array in _input_parts(name, kind, fields, value).items():
                if part == "first" and f"{name}.first" not in t.index:
                    continue  # the serial numbers of rows that nothing refers to
                put(f"{name}.{part}" if part else name, array)
    slots[-1] = live
    return slots


class CallBinding:
    """A prepared positional binding: the slots of a fixed set of operands, resolved once, for calls that pass their
    arrays positionally in a tight loop (``place``). ``names`` are logical operand names (``"states"``,
    ``"task_ids"``, ``"<input>.count"``, ...) or input handles / names (all of an input's arrays, in its signature
    order); ``live`` adds the live rows last."""

    __slots__ = ("size", "slots", "names")

    def __init__(self, encoder: Any, names: Any, live: bool = False) -> None:
        t = template(encoder)
        slots: list[int] = []
        resolved: list[str] = []
        for key in names:
            if isinstance(key, str) and key in t.index:
                slots.append(t.index[key])
                resolved.append(key)
                continue
            k = _encoding.definition_index(encoder, key, False)
            name, kind, _, fields = t.inputs[k]
            for part in _field_names(name, kind, fields):
                if part not in t.index:
                    continue
                slots.append(t.index[part])
                resolved.append(part)
        if live:
            slots.append(len(t.names))
            resolved.append("live")
        if len(set(slots)) != len(slots):
            raise _error("a call binding names an operand twice")
        self.size = len(t.names) + 1
        self.slots = tuple(slots)
        self.names = tuple(resolved)

    def place(self, *arrays: Any) -> list:
        """The slots of a call whose arrays are ``arrays``, in the binding's order (None: absent)."""
        if len(arrays) != len(self.slots):
            raise _error(f"the binding takes {len(self.slots)} arrays ({', '.join(self.names)}), not {len(arrays)}")
        out: list = [None] * self.size
        for k, a in zip(self.slots, arrays):
            out[k] = a
        return out
