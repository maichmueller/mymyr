"""Golden fixtures of the flat relational encoder: the complete outputs of a fixed, seeded set of encodings, and their
comparison with what the build that imports ``mymyr`` gives, byte for byte.

    python tests/python/encoding_fixtures.py write [--groups G,...] [--directory DIR] [--cases SUBSTRING]
    python tests/python/encoding_fixtures.py check [--groups G,...] [--directory DIR] [--cases SUBSTRING] [--require]
    python tests/python/encoding_fixtures.py list

A case encodes small tasks of tests/data with some options and inputs and records every output: each array of each
batch with its dtype and shape, ``sizes`` and the device status words, the entity names and described relations of
every graph, the schema record, fingerprints and catalog, capacity bounds, and the encoder's pickle with what loading
it gives. A call that raises records the exception's type and message instead. ``write`` stores the inputs of every
case and its outputs (with ``--cases`` those of the named cases beside the stored others); ``check`` encodes the stored
inputs again and compares the outputs. Inputs that a literal helper builds (``goal_masks``, ``subgoal_masks``,
``history_masks``) are rebuilt from their stored literals as well and compared with the stored masks; states come from
seeded walks and are only stored.

Groups, one file each under tests/data/encoding-fixtures (``<group>.fixtures.xz``):

- ``cpu``: the host encoder, streams and collation;
- ``jax``: ``mymyr.encoding.jax`` on the CPU, eager and under ``jax.jit``;
- ``cuda``: the device encoder on CUDA device 0: eager exact and capacity calls, captured replay, rings, collation;
- ``jax-cuda``: ``mymyr.encoding.jax`` on CUDA device 0.

``check`` prints one line per difference and exits 1 if there is any, 0 otherwise; a group that cannot run here (no
JAX, no visible GPU, a build without the CUDA backend or the XLA FFI target) is named as skipped, and with ``--require``
a skipped group exits 3. Rings leave variable output tails unwritten, so their batches record the live arrays only.

File format: an xz stream of an 8-byte little-endian header length, the header (UTF-8 JSON, sorted keys) and a blob
area. The header maps each case to its inputs and outputs; an array is ``{"a": [dtype, shape, offset]}`` (a NumPy
dtype string, C order), bytes are ``{"b": [offset, length]}``, a value of JSON types is ``{"v": value}``, and inputs
nest tuples ``{"t": [...]}``, lists ``{"l": [...]}``, dicts ``{"d": {...}}`` and literal masks
``{"m": [class, [pos, neg, derived_pos, derived_neg, unsatisfiable, constants]]}``. Encoders pickle with protocol 5;
the pickle of a task holds its texts, not its path. A pickle is compared by the object tree it describes (each call
of a global as ``{"call": "module.name", "args": [...]}``), which does not depend on how an interpreter memoizes equal
strings; its stored bytes are an input, and checking loads them and encodes with the encoder they give.

The cases beside those of divided goals (``split/...``, ``cuda/split/...``) have ``goal_derivations=("plain",
"satisfied")`` unless a case says otherwise, and their stored options, records and pickles are of the options form 1,
which names the targets ``target_sources``: what a build writes is compared in that form where the form can say it
(``in_form_1``).
"""

import argparse
import contextlib
import hashlib
import io
import json
import lzma
import os
import pickle
import random
import struct
import sys
import traceback
from pathlib import Path

import numpy as np
from encoding_options import UNDIVIDED

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "tests/data/encoding-fixtures"
GROUPS = ("cpu", "jax", "cuda", "jax-cuda")
FORMAT = 1
PICKLE_PROTOCOL = 5

# A domain with a nullary action schema (reset), one whose parameters the unused-parameter collapse removes (press),
# a disjunctive precondition that splits one name into schemas of the same arity (flip) and of two arities (go#1 and
# go#2, from the existential), and equality.
LIGHTS_DOMAIN = """(define (domain lights)
  (:requirements :typing :disjunctive-preconditions :existential-preconditions :negative-preconditions :equality)
  (:types switch room)
  (:predicates (on) (lit) (bright) (hot ?r - room) (wired ?s - switch ?r - room))
  (:action press :parameters (?s - switch ?r - room) :precondition (on) :effect (lit))
  (:action reset :parameters () :precondition (lit) :effect (not (lit)))
  (:action flip :parameters (?a - room ?b - room) :precondition (or (hot ?a) (hot ?b)) :effect (bright))
  (:action go :parameters (?a - room) :precondition (or (hot ?a) (exists (?s - switch) (wired ?s ?a)))
    :effect (and (hot ?a) (not (bright))))
  (:action wire :parameters (?s - switch ?r - room) :precondition (and (hot ?r) (not (= ?s ?r)))
    :effect (wired ?s ?r)))"""
LIGHTS_PROBLEM = """(define (problem p) (:domain lights)
  (:objects s1 s2 - switch r1 r2 r3 - room)
  (:init (on) (hot r2)) (:goal (and (lit) (bright) (wired s1 r1))))"""


# ------------------------------------------------------------------------------------------------ tasks and inputs


_TASKS = {}


def task(name):
    """The fixture tasks, loaded from their texts (so that they pickle without a path): text-format tasks of
    tests/data/tasks, the lights domain above and the blocks domain of tests/data/pddl/blocks."""
    if name not in _TASKS:
        import mymyr

        if name == "lights":
            _TASKS[name] = mymyr.Task(mymyr.Domain.from_string(LIGHTS_DOMAIN).instantiate_string(LIGHTS_PROBLEM))
        elif name.startswith("pddl-blocks-"):
            blocks = ROOT / "tests/data/pddl/blocks"
            domain = mymyr.Domain.from_string((blocks / "domain.pddl").read_text())
            problem = (blocks / f"{name.removeprefix('pddl-blocks-')}.pddl").read_text()
            _TASKS[name] = mymyr.Task(domain.instantiate_string(problem))
        else:
            _TASKS[name] = mymyr.Task.from_text(str(ROOT / "tests/data/tasks" / f"{name}.txt"))
    return _TASKS[name]


def needs_frontend(name):
    return name == "lights" or name.startswith("pddl-")


def walk_states(source, count, seed):
    """`count` states of a seeded random walk from the initial state that restarts at dead ends and on one draw in
    five."""
    rng = random.Random(seed)
    state, out = source.initial_state, []
    while len(out) < count:
        out.append(state)
        successors = source.successor_states(state)
        state = source.initial_state if not successors or rng.random() < 0.2 else rng.choice(successors)
    return out


def rows_of(tasks, states_per_task, words=None):
    """The u64 rows of the states (one list per task) in task order, padded to `words`, and their task ids."""
    blocks, ids = [], []
    for index, (source, states) in enumerate(zip(tasks, states_per_task)):
        block = np.asarray(source.encode(states), dtype=np.uint64).reshape(len(states), -1)
        if words is not None:
            block = np.pad(block, ((0, 0), (0, words - block.shape[1])))
        blocks.append(block)
        ids += [index] * len(states)
    return np.ascontiguousarray(np.concatenate(blocks)), np.asarray(ids, dtype=np.int32)


def literal(atom, positive=True):
    text = f"({' '.join([atom.predicate.name, *(o.name for o in atom.objects)])})"
    return text if positive else f"(not {text})"


def walked_history(source, rng, steps, with_actions, action_share=0.8):
    """One row: a walk of `steps` transitions from the initial state and its steps (dt, literals[, action]), dt counting
    down to 0 at the newest step, literals up to two atoms of the state the step leaves (some negated), the action
    as text in `action_share` of the steps. Returns (state, steps)."""
    state, out = source.initial_state, []
    for k in range(steps):
        successors = source.successors(state)
        if not successors:
            break
        action, after = rng.choice(successors)
        atoms = sorted(state.atoms(), key=str)
        chosen = rng.sample(atoms, rng.randrange(0, min(3, len(atoms) + 1)))
        literals = [literal(a, rng.random() < 0.7) for a in chosen]
        step = [k - steps + 1, literals]
        if with_actions:
            step.append(str(action) if rng.random() < action_share else None)
        out.append(step)
        state = after
    return state, out


# ------------------------------------------------------------------------------------------------ the stored form


def _encode_tree(value, blobs):
    from mymyr.encoding import GoalMasks, LayerMasks

    if isinstance(value, (GoalMasks, LayerMasks)):
        parts = [value.pos, value.neg, value.derived_pos, value.derived_neg, value.unsatisfiable, value.constants]
        return {"m": [type(value).__name__, [_encode_tree(p, blobs) for p in parts]]}
    if isinstance(value, np.ndarray):
        return _encode_array(value, blobs)
    if isinstance(value, bytes):
        offset = len(blobs)
        blobs += value
        return {"b": [offset, len(value)]}
    if isinstance(value, tuple):
        return {"t": [_encode_tree(v, blobs) for v in value]}
    if isinstance(value, list) and any(isinstance(v, (np.ndarray, tuple)) for v in value):
        return {"l": [_encode_tree(v, blobs) for v in value]}
    if isinstance(value, dict) and any(isinstance(v, (np.ndarray, tuple, bytes)) for v in value.values()):
        return {"d": {k: _encode_tree(v, blobs) for k, v in value.items()}}
    return {"v": _plain(value)}


def _encode_array(array, blobs):
    offset = len(blobs)
    blobs += array.tobytes()  # C order
    return {"a": [array.dtype.str, list(array.shape), offset]}


def _decode_tree(entry, blobs):
    from mymyr.encoding import GoalMasks, LayerMasks

    if "a" in entry:
        dtype, shape, offset = entry["a"]
        dtype = np.dtype(dtype)
        count = int(np.prod(shape, dtype=np.int64))
        return np.frombuffer(blobs, dtype, count, offset).reshape(shape).copy()
    if "b" in entry:
        offset, length = entry["b"]
        return bytes(blobs[offset:offset + length])
    if "t" in entry:
        return tuple(_decode_tree(v, blobs) for v in entry["t"])
    if "l" in entry:
        return [_decode_tree(v, blobs) for v in entry["l"]]
    if "d" in entry:
        return {k: _decode_tree(v, blobs) for k, v in entry["d"].items()}
    if "m" in entry:
        kind, parts = entry["m"]
        pos, neg, dpos, dneg, unsat, constants = (_decode_tree(p, blobs) for p in parts)
        return {"GoalMasks": GoalMasks, "LayerMasks": LayerMasks}[kind](pos, neg, dpos, dneg, unsat, None, constants)
    return entry["v"]


def _plain(value):
    """A JSON value of `value`: tuples become lists, NumPy scalars Python numbers."""
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def dump(cases, path):
    """Writes {case: {"inputs": {...}, "outputs": {...}}} to `path` in the format of the module."""
    blobs = bytearray()
    header = {"format": FORMAT, "cases": {}}
    for name in sorted(cases):
        record = cases[name]
        header["cases"][name] = {part: {key: _encode_tree(value, blobs) for key, value in record[part].items()}
                                 for part in ("inputs", "outputs")}
    text = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    payload = struct.pack("<Q", len(text)) + text + bytes(blobs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(lzma.compress(payload, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=9))


def load(path):
    """The cases stored at `path`: {case: {"inputs": {...}, "outputs": {...}}} with arrays, bytes and values."""
    payload = lzma.decompress(path.read_bytes())
    (length,) = struct.unpack_from("<Q", payload)
    header = json.loads(payload[8:8 + length])
    if header.get("format") != FORMAT:
        raise ValueError(f"{path}: fixture format {header.get('format')}, this reader reads {FORMAT}")
    blobs = memoryview(payload)[8 + length:]
    return {
        name: {part: {k: _decode_tree(v, blobs) for k, v in entries[part].items()} for part in ("inputs", "outputs")}
        for name, entries in header["cases"].items()
    }


# ------------------------------------------------------------------------------------------------ comparison


def _show(value, limit=160):
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _first_difference(a, b):
    """The first index (in order) where two sequences differ, or the shorter length."""
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return min(len(a), len(b))


def value_differences(expected, actual, where):
    """The differences of two stored values (arrays by dtype, shape and bytes, bytes, JSON values), as lines."""
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
        if not (isinstance(expected, np.ndarray) and isinstance(actual, np.ndarray)):
            return [f"{where}: expected {_show(expected)}, got {_show(actual)}"]
        if expected.dtype.str != actual.dtype.str:
            return [f"{where}: dtype {expected.dtype.str}, got {actual.dtype.str}"]
        if expected.shape != actual.shape:
            return [f"{where}: shape {expected.shape}, got {actual.shape}"]
        if expected.tobytes() != actual.tobytes():
            flat_e, flat_a = expected.reshape(-1), actual.reshape(-1)
            bits = np.dtype(f"u{expected.dtype.itemsize}")
            differ = np.flatnonzero(flat_e.view(bits) != flat_a.view(bits))
            index = int(differ[0])
            return [f"{where}: {differ.size} of {flat_e.size} elements differ, first at flat index {index}: "
                    f"{flat_e[index]!r}, got {flat_a[index]!r}"]
        return []
    if isinstance(expected, bytes) or isinstance(actual, bytes):
        if expected == actual:
            return []
        if not (isinstance(expected, bytes) and isinstance(actual, bytes)):
            return [f"{where}: expected {_show(expected)}, got {_show(actual)}"]
        return [f"{where}: {len(expected)} bytes, got {len(actual)}, first difference at byte "
                f"{_first_difference(expected, actual)}"]
    if isinstance(expected, (tuple, list)) and isinstance(actual, (tuple, list)) and len(expected) == len(actual) \
            and any(isinstance(v, (np.ndarray, tuple, list)) for v in expected):
        return [line for i, (e, a) in enumerate(zip(expected, actual))
                for line in value_differences(e, a, f"{where}[{i}]")]
    if _plain(expected) != _plain(actual):
        return [f"{where}: expected {_show(expected)}, got {_show(actual)}"]
    return []


def case_differences(name, expected, actual):
    """The differences between the stored outputs of a case and those of this run, as lines."""
    lines = []
    for key in sorted(set(expected) | set(actual)):
        where = f"{name}: {key}"
        if key not in actual:
            lines.append(f"{where}: missing (expected {_show(expected[key])})")
        elif key not in expected:
            lines.append(f"{where}: unexpected output {_show(actual[key])}")
        else:
            lines += value_differences(expected[key], actual[key], where)
    return lines


# ------------------------------------------------------------------------------------------------ recording


class Recorder:
    """The inputs and outputs of one case. Writing, an input comes from its factory; checking, from the stored case,
    and an input made by a literal helper (`rebuilt=True`) is made again and compared with the stored one."""

    def __init__(self, stored=None):
        self.stored = stored
        self.inputs, self.outputs, self.differences = {}, {}, []

    def input(self, name, make, *, rebuilt=False):
        if name in self.inputs:
            raise KeyError(f"input {name} recorded twice")
        if self.stored is None:
            value = make()
        else:
            value = self.stored["inputs"][name]
            if rebuilt:
                self.differences += value_differences(value, _normalized(make()), f"input {name} rebuilt")
        value = _normalized(value)
        self.inputs[name] = value
        return value

    def out(self, key, value):
        if key in self.outputs:
            raise KeyError(f"output {key} recorded twice")
        self.outputs[key] = _normalized(value)


def _normalized(value):
    """Inputs and outputs as they are stored: tuples of arrays stay tuples, NumPy scalars become Python numbers."""
    from mymyr.encoding import GoalMasks, LayerMasks

    if isinstance(value, (GoalMasks, LayerMasks)):
        return value
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, tuple):
        return tuple(_normalized(v) for v in value)
    if isinstance(value, list):
        return [_normalized(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _normalized(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def error_of(exc):
    return {"raises": type(exc).__name__, "message": str(exc)}


def attempt(rec, key, call):
    """`call()`, or None after recording the exception it raises under `key`."""
    try:
        return call()
    except (ValueError, TypeError, OverflowError, IndexError, KeyError, RuntimeError) as exc:
        rec.out(key, error_of(exc))
        return None


def host(value):
    """A NumPy array of a NumPy, torch or JAX array (torch int64 words stay int64)."""
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def batch_arrays(batch, framework="numpy"):
    """The arrays and scalars of a batch's as_dict, NumPy arrays and Python scalars."""
    out = {}
    for key, value in batch.as_dict(framework).items():
        out[key] = host(value) if not isinstance(value, (int, float, str, bool)) else value
    return out


def digest(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        value = arrays[key]
        h.update(key.encode())
        if isinstance(value, np.ndarray):
            h.update(f"{value.dtype.str}{value.shape}".encode())
            h.update(np.ascontiguousarray(value).tobytes())
        else:
            h.update(repr(value).encode())
    return h.hexdigest()


def record_batch(rec, key, encoder, batch, *, names=True, arrays=None):
    """Every array and scalar of `batch` under key/array/<name> and key/value/<name>, its sizes, and per graph the
    entity names and the described entities and relations (in catalog order)."""
    arrays = batch_arrays(batch) if arrays is None else arrays
    for name, value in arrays.items():
        rec.out(f"{key}/{'array' if isinstance(value, np.ndarray) else 'value'}/{name}", value)
    sizes = batch.sizes
    rec.out(f"{key}/sizes", None if sizes is None else dict(sizes))
    if not names:
        return
    graphs = int(arrays["num_graphs"]) if "num_graphs" in arrays else batch.num_graphs
    for g in range(graphs):
        names_of = attempt(rec, f"{key}/names/{g}", lambda: encoder.entity_names(batch, g))
        if names_of is None:
            return
        rec.out(f"{key}/names/{g}", list(names_of))
        description = encoder.describe(batch, g)
        rec.out(f"{key}/describe/{g}/entities", [list(e) for e in description.entities])
        rec.out(f"{key}/describe/{g}/relations", [[name, [list(t) for t in tuples]]
                                                  for name, tuples in description.relations.items()])
        rec.out(f"{key}/describe/{g}/text", str(description))


def in_form_1(options, *, stored):
    """The options of a schema by the names of the options form 1, unless its goal nodes are in more than the plain
    relations, which that form does not say; `stored`: as a record or a pickle of the form holds them, without the
    history actions and order that are off."""
    if options["goal_node_in"] == "every" and any("goal" in name for name in options["nodes"]):
        return dict(options)
    out = {}
    for name, value in options.items():
        if name in ("nodes", "targets", "goal_node_in", "unsatisfied_at"):
            continue
        if stored and name in ("history_actions", "history_order") and not value:
            continue
        out[name] = value
        if name == "include_actions":
            out["target_sources"] = options["targets"]
    return out


SCHEMA_PROPERTIES = (
    "version", "num_relations", "schema_fingerprint", "relation_names", "relation_arities", "relation_logical_arities",
    "relation_lanes", "relation_signs", "relation_levels", "relation_derivations", "relation_predicates",
    "relation_compiled", "relation_schemas", "relation_slot_roles", "schema_relations", "schema_history_relations",
    "slot_role_names", "entity_role_names", "target_group_names", "simple_label_names", "simple_edge_label_names",
    "simple_constants", "implicit_entities", "outputs", "options",
)


def record_schema(rec, key, encoder):
    """The catalog and every property of the encoder's schema, its record as JSON text and the table's fingerprint."""
    from mymyr import encoding

    schema = encoder.schema
    for name in SCHEMA_PROPERTIES:
        value = getattr(schema, name)
        rec.out(f"{key}/{name}", _plain(in_form_1(value, stored=False) if name == "options" else value))
    record = encoding.schema_to_dict(schema)
    if "options" in record:
        record["options"] = in_form_1(record["options"], stored=True)
    rec.out(f"{key}/record", json.dumps(record))
    rec.out(f"{key}/table_fingerprint", encoder.table_fingerprint)
    rec.out(f"{key}/encoder_fingerprint", encoder.schema_fingerprint)


class _TreeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return lambda *args: {"call": f"{module}.{name}", "args": list(args)}


def _tree(value):
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, (list, tuple)):
        return [_tree(v) for v in value]
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: _tree(v) for k, v in value.items()}
        return {"items": [[_tree(k), _tree(v)] for k, v in value.items()]}
    return value


def pickle_tree(data):
    """The object tree of a pickle, read without importing what it names: each call of a global is
    ``{"call": "module.name", "args": [...]}``, bytes are ``{"bytes": hex}`` and tuples are lists."""
    return _tree(_TreeUnpickler(io.BytesIO(data)).load())


def record_pickle(rec, key, encoder, encode):
    """The object tree of the encoder's pickle, the schema fingerprint of the encoder it loads as and whether that
    encodes as the original does (`encode(encoder)` gives a batch), and whether the stored pickle bytes load as an
    encoder that encodes the same."""
    data = pickle.dumps(encoder, protocol=PICKLE_PROTOCOL)
    tree = pickle_tree(data)
    options = tree["args"][2]  # of _restore_flat_encoder(name, table, options, fingerprint)
    if "targets" in options:
        tree["args"][2] = in_form_1(options, stored=True)
    rec.out(f"{key}/tree", tree)
    expected = digest(batch_arrays(encode(encoder)))
    loaded = pickle.loads(data)
    rec.out(f"{key}/loaded_fingerprint", loaded.schema_fingerprint)
    rec.out(f"{key}/loaded_encodes_alike", digest(batch_arrays(encode(loaded))) == expected)
    stored = rec.input(f"{key}/bytes", lambda: data)
    restored = attempt(rec, f"{key}/stored_loads_alike", lambda: pickle.loads(stored))
    if restored is not None:
        rec.out(f"{key}/stored_loads_alike", digest(batch_arrays(encode(restored))) == expected)


def record_bounds(rec, key, encoder, table, graphs, **kwargs):
    bounds = attempt(rec, key, lambda: encoder.capacity_bounds(table, graphs, **kwargs))
    if bounds is not None:
        rec.out(key, {"capacities": dict(bounds), "relation_tuples": _plain(bounds.relation_tuples),
                      "exact": _plain(bounds.exact)})


def record_encode(rec, key, encoder, call, **names):
    """Runs `call()` (an encode) and records its batch, or the exception it raises."""
    batch = attempt(rec, f"{key}/error", call)
    if batch is not None:
        record_batch(rec, key, encoder, batch, **names)
    return batch


# ------------------------------------------------------------------------------------------------ cases


CASES = {}


def case(group, name, *, frontend=False):
    def register(function):
        if name in CASES:
            raise ValueError(f"case {name} registered twice")
        CASES[name] = (group, function, frontend)
        return function

    return register


def register(group, name, function, *, frontend=False):
    case(group, name, frontend=frontend)(function)


def encoder_of(source, **options):
    from mymyr import encoding

    return encoding.FlatRelationEncoder(source, **{"goal_derivations": UNDIVIDED["goal_derivations"], **options})


def standard(rec, encoder, source, rows, *, task_ids=None, bounds=True, pickles=True, **inputs):
    """The schema, the exact encode of `rows` with `inputs`, its pickle and capacity bounds: the record every option
    case makes."""
    from mymyr import rl

    record_schema(rec, "schema", encoder)
    call = lambda e: e.encode(rows, task_ids, **inputs)
    record_encode(rec, "exact", encoder, lambda: call(encoder))
    if pickles:
        record_pickle(rec, "pickle", encoder, call)
    if bounds:
        record_bounds(rec, "bounds", encoder, rl.as_table(source), len(rows),
                      actions="actions" in inputs, history=_steps_of(inputs.get("history")))


def _steps_of(history):
    if history is None:
        return 0
    dt = history[2]
    return int(dt.shape[1])


def walk_rows(rec, name, source, count, seed):
    return rec.input(name, lambda: rows_of([source], [walk_states(source, count, seed)])[0])


# --- options of the host encoder


OPTION_CASES = {
    "default": {},
    "no-static-no-derived-omit": {"include_static": False, "include_derived": False, "nullary": "omit"},
    "goal-derivations-targets": {"goal_derivations": ("plain", "satisfied", "unsatisfied"),
                                 "targets": ("goal",), "goal_node_in": "plain"},
    "predicate-virtual-nodes": {"predicate_virtual_nodes": True, "targets": ("goal",), **UNDIVIDED},
    "nullary-arity0": {"nullary": "arity0", "goal_derivations": ("plain",)},
    "no-counts-auto-entities": {"emit_counts": False, "entity_arrays": "auto", "goal_derivations": ()},
    "no-actions": {"include_actions": False, "goal_derivations": ()},
}


def options_case(rec, task_name, options):
    source = task(task_name)
    encoder = encoder_of(source, **options)
    rows = walk_rows(rec, "rows", source, 4, seed=11)
    standard(rec, encoder, source, rows)


for _task_name in ("blocks__probBLOCKS-8-0", "gripper__prob05"):
    for _label, _options in OPTION_CASES.items():
        register("cpu", f"options/{_task_name}/{_label}",
                 lambda rec, t=_task_name, o=_options: options_case(rec, t, o))


def history_walk(source, *, seed, steps, with_actions, action_share=0.8):
    """Rows reached by seeded walks and the history steps that led there: the u64 rows [len(steps), W] and per row
    its steps [dt, literals(, action)] (`steps`: the walk length of each row)."""
    rng = random.Random(seed)
    states, histories = [], []
    for count in steps:
        state, row = walked_history(source, rng, count, with_actions, action_share)
        states.append(state)
        histories.append(row)
    return rows_of([source], [states])[0], histories


def layouts_case(rec, layout, index_dtype):
    """Both layouts and index types with goals, actions, targets and history on one batch."""
    from mymyr import encoding, rl

    source = task("blocks__probBLOCKS-8-0")
    options = dict(layout=layout, index_dtype=index_dtype, targets=("goal", "action", "history"), **UNDIVIDED,
                   history=True, history_actions=True, history_order=True)
    encoder = encoder_of(source, **options)
    rows, steps = rec.input("walk", lambda: history_walk(source, seed=5, steps=(4, 0, 2), with_actions=True))
    history = rec.input("history", lambda: encoding.history_masks(encoder, steps), rebuilt=True)
    actions = rl.expand(rl.as_table(source), rows)
    standard(rec, encoder, source, rows, history=history, actions=actions)


for _layout in ("graph", "relation"):
    for _dtype in ("int32", "int64"):
        register("cpu", f"layouts/{_layout}/{_dtype}", lambda rec, l=_layout, d=_dtype: layouts_case(rec, l, d))


# --- derived atoms, goals and subgoals


@case("cpu", "derived/evaluated-and-supplied")
def derived_case(rec):
    """Derived relations evaluated by the encoder and from supplied words (the successors of an expansion), with
    derived goal literals; include_derived False and 'domain'."""
    from mymyr import rl

    source = task("philosophers__p03-phil4")
    states = walk_rows(rec, "states", source, 3, seed=3)
    expansion = rl.expand(rl.as_table(source), states, derived=True)
    rows = np.ascontiguousarray(np.asarray(expansion.succ)[:6])
    derived = np.ascontiguousarray(np.asarray(expansion.derived)[:6])
    encoder = encoder_of(source, goal_derivations=("plain", "satisfied", "unsatisfied"), targets=("goal",),
                         goal_node_in="plain")
    standard(rec, encoder, source, rows)
    record_encode(rec, "supplied", encoder, lambda: encoder.encode(rows, derived=derived))
    for label, value in (("none", False), ("domain", "domain")):
        other = encoder_of(source, include_derived=value)
        record_schema(rec, f"include_derived/{label}/schema", other)
        record_encode(rec, f"include_derived/{label}", other, lambda: other.encode(rows))


def _goal_literals(source, rng, rows, size):
    """Per row, `size` literals over the atoms of seeded walk states (some negated)."""
    states = walk_states(source, 12, seed=rng.randrange(1 << 30))
    atoms = sorted({str(a): a for s in states for a in s.atoms()}.items())
    return [[literal(atom, rng.random() < 0.7) for _, atom in rng.sample(atoms, size)] for _ in range(rows)]


@case("cpu", "goals/row-goals")
def goals_case(rec):
    """Row goals as masks (fixed literals decided, and encoded as constants), with every goal derivation and goal
    targets, and one goal shared by every row."""
    from mymyr import encoding

    source = task("blocks__probBLOCKS-8-0")
    encoder = encoder_of(source, goal_derivations=("plain", "satisfied", "unsatisfied"), targets=("goal",),
                         goal_node_in="plain")
    rows = walk_rows(rec, "rows", source, 3, seed=21)
    goals = rec.input("goal_literals", lambda: _goal_literals(source, random.Random(21), 3, 3))
    decided = rec.input("goals", lambda: encoding.goal_masks(encoder, goals), rebuilt=True)
    standard(rec, encoder, source, rows, goals=decided)
    encoded = rec.input("goals_encoded", lambda: encoding.goal_masks(encoder, goals, fixed="encode",
                                                                     instance_constants=True), rebuilt=True)
    record_encode(rec, "constants", encoder, lambda: encoder.encode(rows, goals=encoded))
    single = (decided.pos[:1], decided.neg[:1])
    record_encode(rec, "shared_goal", encoder, lambda: encoder.encode(rows, goals=single))


@case("cpu", "goals/derived")
def derived_goals_case(rec):
    from mymyr import encoding

    source = task("philosophers__p03-phil4")
    encoder = encoder_of(source, goal_derivations=("plain", "satisfied", "unsatisfied"), targets=("goal",),
                         goal_node_in="plain")
    rows = walk_rows(rec, "rows", source, 3, seed=22)
    goals = rec.input("goal_literals", lambda: _goal_literals(source, random.Random(22), 3, 2))
    masks = rec.input("goals", lambda: encoding.goal_masks(encoder, goals), rebuilt=True)
    standard(rec, encoder, source, rows, goals=masks, pickles=False)


@case("cpu", "subgoals/levels-targets")
def subgoals_case(rec):
    """Two subgoal levels with goal and subgoal targets under each placement of repeated literals."""
    from mymyr import encoding

    source = task("gripper__prob05")
    rows = walk_rows(rec, "rows", source, 3, seed=31)
    layers = rec.input("layer_literals",
                       lambda: [_goal_literals(source, random.Random(31 + r), 2, 2) for r in range(3)])
    for placement in ("every", "lowest", "highest"):
        encoder = encoder_of(source, max_goal_level=2, repeated_literals=placement,
                             targets=("goal", "subgoal"), **UNDIVIDED)
        masks = rec.input(f"subgoals/{placement}", lambda: encoding.subgoal_masks(encoder, layers), rebuilt=True)
        record_schema(rec, f"{placement}/schema", encoder)
        record_encode(rec, f"{placement}/exact", encoder, lambda: encoder.encode(rows, subgoals=masks))
    record_pickle(rec, "pickle", encoder, lambda e: e.encode(rows, subgoals=masks))


# --- divided goals


SPLIT_FORMS = {
    "default": {},
    "targets": {"targets": ("goal", "subgoal", "action")},
    "open-goals": {"nodes": ("object", "goal_unsatisfied", "subgoal"), "targets": ("goal_unsatisfied",)},
    "all-relations": {"goal_derivations": ("plain", "satisfied", "unsatisfied"),
                      "targets": ("goal_satisfied", "subgoal_unsatisfied"), "layout": "relation"},
    "undivided": {"goal_derivations": ("plain", "satisfied"), "targets": ("goal", "subgoal")},
}


def split_inputs(rec, source, options):
    """The encoder of a form of divided goals, rows of a walk, and row goals with constants and subgoal layers."""
    from mymyr import encoding

    encoder = encoding.FlatRelationEncoder(source, max_goal_level=2, **options)
    rows = walk_rows(rec, "rows", source, 4, seed=121)
    goals = rec.input("goal_literals", lambda: _goal_literals(source, random.Random(122), 4, 3))
    layers = rec.input("layer_literals",
                       lambda: [_goal_literals(source, random.Random(123 + r), 2, 2) for r in range(4)])
    masks = rec.input("goals", lambda: encoding.goal_masks(encoder, goals, fixed="encode", instance_constants=True),
                      rebuilt=True)
    subgoals = rec.input("subgoals", lambda: encoding.subgoal_masks(encoder, layers), rebuilt=True)
    return encoder, rows, masks, subgoals


def split_case(rec, task_name, options):
    """The instance's goal, row goals with constants and subgoal layers, their literals in parts with nodes of their
    own."""
    from mymyr import rl

    source = task(task_name)
    encoder, rows, masks, subgoals = split_inputs(rec, source, options)
    actions = rl.expand(rl.as_table(source), rows)
    standard(rec, encoder, source, rows, actions=actions)
    record_encode(rec, "own", encoder, lambda: encoder.encode(rows, goals=masks, subgoals=subgoals, actions=actions))


for _task_name in ("blocks__probBLOCKS-8-0", "philosophers__p03-phil4"):
    for _label, _options in SPLIT_FORMS.items():
        register("cpu", f"split/{_task_name}/{_label}",
                 lambda rec, t=_task_name, o=_options: split_case(rec, t, o))


HORIZON_VIEW = ("nodes", "node_offsets", "edge_offsets", "edge_src", "edge_dst", "edge_schema", "edge_binding")


def split_horizon_case(rec, unsatisfied_at):
    """Full horizons with the unsatisfied goals at the root and at every node, for each root policy."""
    from mymyr import encoding

    source = task("blocks__probBLOCKS-8-0")
    roots = walk_rows(rec, "roots", source, 3, seed=131)
    built = rec.input("view", lambda: tuple(np.asarray(getattr(encoding.horizon(source, roots, 2), name))
                                            for name in HORIZON_VIEW))
    view = encoding.HorizonView(**dict(zip(HORIZON_VIEW, built)))
    for policy in ("include", "encode_only", "exclude"):
        encoder = encoding.FlatHorizonEncoder(source, horizon_mode="full", root_policy=policy,
                                              unsatisfied_at=unsatisfied_at)
        rec.out(f"{policy}/relation_names", list(encoder.relation_names))
        rec.out(f"{policy}/encoder_fingerprint", encoder.schema_fingerprint)
        record_encode(rec, policy, encoder, lambda: encoder.encode(view))


for _where in ("root", "states"):
    register("cpu", f"split/horizon/{_where}", lambda rec, w=_where: split_horizon_case(rec, w))


# --- history


def history_encoder(source, **options):
    return encoder_of(source, **{"history": True, **options})


@case("cpu", "history/forms")
def history_forms_case(rec):
    """Every accepted form of history= on one walk: (pos, neg, dt), with count, with the derived masks None, the eight
    arrays with actions, and actions alone with None masks."""
    from mymyr import encoding

    source = task("blocks__probBLOCKS-8-0")
    rows, steps = rec.input("walk", lambda: history_walk(source, seed=41, steps=(3, 1, 4, 0), with_actions=True))
    plain = history_encoder(source, targets=("history",))
    literal_steps = [[step[:2] for step in row] for row in steps]
    four = rec.input("history4", lambda: encoding.history_masks(plain, literal_steps), rebuilt=True)
    pos, neg, dt, count = four
    record_schema(rec, "plain/schema", plain)
    full = np.full(len(rows), dt.shape[1], np.int32)
    keep = np.flatnonzero(count == dt.shape[1])
    record_encode(rec, "three", plain, lambda: plain.encode(rows[keep], history=(pos[keep], neg[keep], dt[keep])))
    record_encode(rec, "three_all_rows", plain, lambda: plain.encode(rows, history=(pos, neg, dt)))
    record_encode(rec, "four", plain, lambda: plain.encode(rows, history=four))
    record_encode(rec, "four_full_count", plain,
                  lambda: plain.encode(rows[keep], history=(pos[keep], neg[keep], dt[keep], full[keep])))
    record_encode(rec, "four_none_count", plain, lambda: plain.encode(rows, history=(pos, neg, dt, None)))
    record_encode(rec, "six_without_derived", plain, lambda: plain.encode(rows, history=(*four, None, None)))
    acting = history_encoder(source, history_actions=True, targets=("history",))
    eight = rec.input("history8", lambda: encoding.history_masks(acting, steps), rebuilt=True)
    record_schema(rec, "acting/schema", acting)
    record_encode(rec, "eight", acting, lambda: acting.encode(rows, history=eight))
    alone = (None, None, *eight[2:4], None, None, *eight[6:])
    record_encode(rec, "actions_alone", acting, lambda: acting.encode(rows, history=alone))
    record_encode(rec, "four_on_acting", acting, lambda: acting.encode(rows, history=four))
    record_pickle(rec, "pickle", acting, lambda e: e.encode(rows, history=eight))
    record_bounds(rec, "bounds", acting, acting.table, len(rows), actions=False, history=int(dt.shape[1]))


@case("cpu", "history/derived-masks")
def history_derived_case(rec):
    """The six-array form with derived masks on a task with axioms."""
    from mymyr import encoding

    source = task("philosophers__p03-phil4")
    rows, steps = rec.input("walk", lambda: history_walk(source, seed=42, steps=(2, 3, 0), with_actions=False))
    encoder = history_encoder(source, targets=("history",))
    six = rec.input("history6", lambda: encoding.history_masks(encoder, steps), rebuilt=True)
    standard(rec, encoder, source, rows, history=six)


@case("cpu", "history/max-steps")
def history_max_steps_case(rec):
    """history_max_steps of 1, 2 and 4 on rows with 0, 1, 2, 3 and 5 valid steps: truncation on both sides of the
    limit, the step entity_ref counted among the valid steps."""
    from mymyr import encoding

    source = task("gripper__prob05")
    rows, steps = rec.input("walk", lambda: history_walk(source, seed=43, steps=(0, 1, 2, 3, 5), with_actions=True))
    for limit in (1, 2, 4):
        encoder = history_encoder(source, history_max_steps=limit, history_actions=True, history_order=True,
                                  targets=("history",))
        history = rec.input(f"history/{limit}", lambda: encoding.history_masks(encoder, steps), rebuilt=True)
        record_schema(rec, f"{limit}/schema", encoder)
        record_encode(rec, f"{limit}/exact", encoder, lambda: encoder.encode(rows, history=history))
    record_pickle(rec, "pickle", encoder, lambda e: e.encode(rows, history=history))


@case("cpu", "history/order-and-targets")
def history_order_case(rec):
    """history_order with no targets, history targets, and goal, subgoal and history targets together."""
    from mymyr import encoding

    source = task("blocks__probBLOCKS-8-0")
    rows, steps = rec.input("walk", lambda: history_walk(source, seed=44, steps=(3, 2), with_actions=False))
    layers = rec.input("layer_literals",
                       lambda: [_goal_literals(source, random.Random(44 + r), 1, 2) for r in range(2)])
    choices = (("none", ()), ("history", ("history",)), ("subgoal-history", ("goal", "subgoal", "history")))
    for label, targets in choices:
        encoder = history_encoder(source, history_order=True, max_goal_level=1, targets=targets, goal_node_in="plain")
        history = rec.input(f"history/{label}", lambda: encoding.history_masks(encoder, steps), rebuilt=True)
        subgoals = rec.input(f"subgoals/{label}", lambda: encoding.subgoal_masks(encoder, layers), rebuilt=True)
        record_schema(rec, f"{label}/schema", encoder)
        record_encode(rec, f"{label}/exact", encoder, lambda: encoder.encode(rows, history=history, subgoals=subgoals))


def lights_steps(table):
    """Steps of the lights task that exercise every action relation: the nullary reset, the collapsed press, the
    split flip and both arities of go (the second by schema index), with and without literals."""
    go2 = next(i for i, (n, a) in enumerate(zip(table.schema_names, table.schema_arities)) if n == "go" and a == 2)
    return [[[-3, ["(lit)"], "(press s1 r1)"], [-2, [], "(reset)"], [-1, ["(not (lit))"], "(go r2)"],
             [0, ["(hot r2)"], "(flip r1 r2)"]],
            [[-1, [], [go2, ["r1", "s1"]]], [0, ["(bright)"], "(wire s2 r1)"]],
            [[0, [], None]]]


def as_steps(steps):
    """Stored history steps as history_masks takes them: an action [schema, objects] as a tuple."""
    return [[[*step[:2], tuple(step[2])] if len(step) > 2 and isinstance(step[2], list) else step for step in row]
            for row in steps]


def lights_case(rec, nullary):
    from mymyr import encoding, rl

    source = task("lights")
    encoder = history_encoder(source, history_actions=True, history_order=True, nullary=nullary,
                              targets=("goal", "history"), **UNDIVIDED, include_actions=True, equality=True)
    steps = rec.input("steps", lambda: lights_steps(rl.as_table(source)))
    rows = rec.input("rows", lambda: rows_of([source], [walk_states(source, 3, seed=51)])[0])
    history = rec.input("history", lambda: encoding.history_masks(encoder, as_steps(steps)), rebuilt=True)
    actions = rl.expand(rl.as_table(source), rows)
    standard(rec, encoder, source, rows, history=history, actions=actions)


for _nullary in ("auxiliary", "arity0", "omit"):
    register("cpu", f"history/actions/lights/{_nullary}", lambda rec, n=_nullary: lights_case(rec, n), frontend=True)


def empty_history(rows, label_width, steps):
    """The eight history arrays of `steps` padding steps per row: no literals, dt 0, count 0, no action."""
    n, w = rows.shape
    return (np.zeros((n, steps, w), np.uint64), np.zeros((n, steps, w), np.uint64), np.zeros((n, steps), np.int32),
            np.zeros(n, np.int32), None, None, np.full((n, steps), -1, np.int32),
            np.full((n, steps, label_width), -1, np.int32))


@case("cpu", "history/lengths-and-padding")
def history_lengths_case(rec):
    """Histories of H = 0 and H = 1 steps, a count of 0 under poisoned unused steps (bits, dt and bindings past the
    count are padding and not read), and the refused inputs: an action on a padding step, an object out of range, a
    count past H."""
    source = task("blocks__probBLOCKS-8-0")
    rows = walk_rows(rec, "rows", source, 3, seed=45)
    from mymyr import rl
    encoder = history_encoder(source, history_actions=True, history_order=True, targets=("history",))
    width = encoder.table.label_width
    pair = list(rl.as_table(source).schema_arities).index(2)  # a schema of two parameters
    record_encode(rec, "H0", encoder, lambda: encoder.encode(rows, history=empty_history(rows, width, 0)))
    one = empty_history(rows, width, 1)
    one[0][:, 0] = rows
    one[2][:] = -1
    one[3][:] = 1
    one[6][1, 0] = pair
    one[7][1, 0, :2] = [0, 1]
    record_encode(rec, "H1", encoder, lambda: encoder.encode(rows, history=one))
    poisoned = empty_history(rows, width, 3)
    poisoned[0][:] = rows[:, None]
    poisoned[1][:] = ~rows[:, None]
    poisoned[2][:] = 99
    poisoned[7][:] = 7
    record_encode(rec, "count0_poisoned", encoder, lambda: encoder.encode(rows, history=poisoned))
    padded_action = empty_history(rows, width, 3)
    padded_action[3][:] = 1
    padded_action[6][0, 2] = pair
    padded_action[7][0, 2, :2] = [0, 1]
    record_encode(rec, "action_on_padding", encoder, lambda: encoder.encode(rows, history=padded_action))
    invalid_object = empty_history(rows, width, 1)
    invalid_object[3][:] = 1
    invalid_object[6][0, 0] = pair
    invalid_object[7][0, 0, :2] = [0, 99]
    record_encode(rec, "action_object_out_of_range", encoder, lambda: encoder.encode(rows, history=invalid_object))
    over_count = empty_history(rows, width, 2)
    over_count[3][:] = 3
    record_encode(rec, "count_past_steps", encoder, lambda: encoder.encode(rows, history=over_count))


# --- capacities, empty and invalid batches


@case("cpu", "capacity/status-and-tails")
def capacity_case(rec):
    """Capacity calls: a fit (unused tails zero), each too-small capacity (every array zero, the flags set), the
    graph capacity exceeded and a missing capacity (refused before encoding), with history and targets."""
    from mymyr import encoding

    source = task("blocks__probBLOCKS-8-0")
    encoder = history_encoder(source, targets=("goal", "history"), **UNDIVIDED)
    rows, steps = rec.input("walk", lambda: history_walk(source, seed=61, steps=(2, 3, 1), with_actions=False))
    history = rec.input("history", lambda: encoding.history_masks(encoder, steps), rebuilt=True)
    exact = encoder.encode(rows, history=history)
    sizes = dict(graphs=4, entities=int(exact.entity_offsets[-1]) + 5, args=int(exact.relation_arg_offsets[-1]) + 7,
                 targets=int(exact.target_offsets[-1]) + 3, history=int(exact.history_offsets[-1]) + 2)
    rec.out("capacities", sizes)
    record_encode(rec, "fits", encoder, lambda: encoder.encode(rows, history=history, capacities=sizes))
    for key in ("entities", "args", "targets", "history"):
        small = dict(sizes, **{key: 1})
        record_encode(rec, f"short_{key}", encoder, lambda: encoder.encode(rows, history=history, capacities=small))
    record_encode(rec, "short_graphs", encoder,
                  lambda: encoder.encode(rows, history=history, capacities=dict(sizes, graphs=2)))
    record_encode(rec, "missing_history_capacity", encoder,
                  lambda: encoder.encode(rows, history=history,
                                         capacities={k: v for k, v in sizes.items() if k != "history"}))


@case("cpu", "batches/no-graphs")
def no_graphs_case(rec):
    """A call of zero rows, exact and with capacities, with and without history."""
    source = task("gripper__prob05")
    encoder = history_encoder(source, history_actions=True, targets=("history",))
    rows = np.zeros((0, encoder.table.words), np.uint64)
    history = empty_history(rows, encoder.table.label_width, 2)
    record_encode(rec, "exact", encoder, lambda: encoder.encode(rows))
    record_encode(rec, "exact_history", encoder, lambda: encoder.encode(rows, history=history))
    caps = dict(graphs=2, entities=8, args=8, targets=4, history=4)
    record_encode(rec, "capacity", encoder, lambda: encoder.encode(rows, history=history, capacities=caps))


@case("cpu", "batches/invalid-rows")
def invalid_rows_case(rec):
    """Rows the host refuses (a task id out of range, an atom bit the instance does not have, a row narrower than its
    instance), rows given as u32 halves, and a batch that repeats a row."""
    source = task("gripper__prob05")
    encoder = encoder_of(source)
    rows = walk_rows(rec, "rows", source, 2, seed=71)
    record_encode(rec, "task_id", encoder, lambda: encoder.encode(rows, np.array([0, 3], np.int32)))
    stray = rows.copy()
    stray[1, -1] |= np.uint64(1) << np.uint64(63)
    record_encode(rec, "stray_bit", encoder, lambda: encoder.encode(stray))
    record_encode(rec, "narrow", encoder, lambda: encoder.encode(np.ascontiguousarray(rows[:, :-1])))
    halves = np.ascontiguousarray(rows.view(np.uint32))
    record_encode(rec, "u32_halves", encoder, lambda: encoder.encode(halves))
    record_encode(rec, "repeated_row", encoder, lambda: encoder.encode(np.ascontiguousarray(rows[[0, 0, 1, 0]])))


@case("cpu", "batches/two-instances", frontend=True)
def two_instances_case(rec):
    """A table of two blocks instances of different sizes, rows of both interleaved, with history and goal targets."""
    from mymyr import encoding, rl

    tasks = [task("pddl-blocks-smedium"), task("pddl-blocks-probBLOCKS-8-0")]
    table = rl.TaskTable(tasks)
    encoder = history_encoder(table, targets=("goal", "history"), **UNDIVIDED, history_order=True)
    rows, ids = rec.input("rows", lambda: rows_of(tasks, [walk_states(t, 2, seed=81 + i) for i, t in enumerate(tasks)],
                                                  table.words))
    order = np.array([0, 2, 1, 3])
    rows, ids = np.ascontiguousarray(rows[order]), np.ascontiguousarray(ids[order])
    steps = rec.input("steps", lambda: [[[-1, []], [0, []]], [[0, []]], [], [[-2, []], [-1, []], [0, []]]])
    history = rec.input("history", lambda: encoding.history_masks(encoder, steps, task_ids=ids), rebuilt=True)
    standard(rec, encoder, table, rows, task_ids=ids, history=history)


@case("cpu", "outputs/simple")
def simple_case(rec):
    source = task("blocks__probBLOCKS-8-0")
    encoder = encoder_of(source, outputs=("relations", "simple"))
    rows = walk_rows(rec, "rows", source, 2, seed=91)
    standard(rec, encoder, source, rows, bounds=False)


# --- streams and collation


def _raises(call):
    try:
        call()
    except Exception as exc:  # noqa: BLE001 - the exception is the recorded output
        return error_of(exc)
    return None


@case("cpu", "streams/append-and-mutable")
def streams_case(rec):
    """An append-only stream (two appends of rows with histories of different lengths, flushed exact and with
    capacities, then empty) and a mutable stream (append, update, remove; flushes keep the rows)."""
    from mymyr import encoding

    source = task("blocks__probBLOCKS-8-0")
    encoder = history_encoder(source, history_actions=True, history_order=True, targets=("history",))
    rows, steps = rec.input("walk", lambda: history_walk(source, seed=101, steps=(2, 0, 3, 1), with_actions=True))
    parts = [rec.input(f"history/{a}-{b}", lambda: encoding.history_masks(encoder, steps[a:b]), rebuilt=True)
             for a, b in ((0, 2), (2, 4), (0, 3), (3, 4))]
    stream = encoder.stream()
    stream.append(rows[:2], history=parts[0])
    stream.append(rows[2:], history=parts[1])
    rec.out("append/length", len(stream))
    record_encode(rec, "append/flush", encoder, stream.flush)
    rec.out("append/length_after", len(stream))
    stream.append(rows[2:], history=parts[1])
    stream.append(rows[:1])
    caps = dict(graphs=4, entities=96, args=512, targets=32, history=8)
    record_encode(rec, "append/flush_capacity", encoder, lambda: stream.flush(capacities=caps))
    record_encode(rec, "append/flush_empty", encoder, stream.flush)
    mutable = encoder.mutable_stream()
    mutable.append([7, 3, -2], rows[:3], history=parts[2])
    mutable.update(3, rows[3:4], history=parts[3])
    record_encode(rec, "mutable/flush", encoder, mutable.flush)
    mutable.remove(7)
    rec.out("mutable/indices", [int(i) for i in mutable.indices()])
    record_encode(rec, "mutable/flush_after_remove", encoder, mutable.flush)
    rec.out("mutable/repeated_index", _raises(lambda: mutable.append([5, 5], rows[:2])))
    rec.out("mutable/unknown_index", _raises(lambda: mutable.update(11, rows[:1])))


@case("cpu", "collate/partial-batches")
def collate_case(rec):
    """Collation of slices of one call (an empty slice among them) in both layouts with history and targets, and
    whether it equals the direct encode of all rows."""
    from mymyr import encoding

    source = task("blocks__probBLOCKS-8-0")
    rows, steps = rec.input("walk", lambda: history_walk(source, seed=111, steps=(1, 3, 0, 2, 2), with_actions=True))
    for layout in ("graph", "relation"):
        encoder = history_encoder(source, layout=layout, history_actions=True, history_order=True,
                                  targets=("goal", "history"), **UNDIVIDED)
        history = rec.input(f"history/{layout}", lambda: encoding.history_masks(encoder, steps), rebuilt=True)
        cut = lambda a, b: tuple(None if x is None else x[a:b] for x in history)
        batches = [encoder.encode(rows[a:b], history=cut(a, b)) for a, b in ((0, 2), (2, 2), (2, 5))]
        collated = record_encode(rec, f"{layout}/collated", encoder, lambda: encoding.collate(batches))
        direct = encoder.encode(rows, history=history)
        rec.out(f"{layout}/equals_direct", digest(batch_arrays(collated)) == digest(batch_arrays(direct)))


# --- shared by the device and JAX cases


ARRAY_NAMES = ("task_ids", "num_objects", "entity_offsets", "entity_role", "entity_ref", "relation_counts",
               "relation_offsets", "relation_arg_offsets", "relation_args", "goal_complete", "target_offsets",
               "target_entity", "target_group", "history_offsets", "history_entity", "history_dt")
PER_GRAPH = ("task_ids", "num_objects", "entity_offsets", "relation_counts", "relation_offsets",
             "relation_arg_offsets", "goal_complete", "target_offsets", "history_offsets")


def capacities_of(batch, slack):
    """Capacities `slack` above the sizes of an exact host batch, one key per array family it has."""
    arrays = batch.as_dict()
    caps = dict(graphs=batch.num_graphs + slack, entities=int(batch.entity_offsets[-1]) + slack,
                args=int(batch.relation_arg_offsets[-1]) + slack)
    if "target_offsets" in arrays:
        caps["targets"] = int(batch.target_offsets[-1]) + slack
    if "history_offsets" in arrays:
        caps["history"] = int(batch.history_offsets[-1]) + slack
    return caps


def cut(history, a, b):
    return tuple(None if x is None else x[a:b] for x in history)


def acting_inputs(rec, source, encoder, seed, steps):
    """Rows reached by walks, their eight history arrays and capacities 3 above the exact host sizes."""
    from mymyr import encoding

    rows, walked = rec.input("walk", lambda: history_walk(source, seed=seed, steps=steps, with_actions=True))
    history = rec.input("history8", lambda: encoding.history_masks(encoder, walked), rebuilt=True)
    caps = rec.input("capacities", lambda: capacities_of(encoder.encode(rows, history=history), 3))
    return rows, history, caps


def with_padding_action(history):
    """A copy of eight history arrays with an action on the last (padding) step of row 0, whose count is below H."""
    arrays = [None if x is None else x.copy() for x in history]
    steps = arrays[2].shape[1]
    row, step = np.argwhere(arrays[6] >= 0)[0]  # an action of the history, valid in every row's instance
    arrays[3][0] = min(arrays[3][0], steps - 1)
    arrays[6][0, steps - 1] = arrays[6][row, step]
    arrays[7][0, steps - 1] = arrays[7][row, step]
    return tuple(arrays)


# --- the device encoder (torch, CUDA device 0)


def on_device(value):
    """NumPy inputs as CUDA tensors of device 0 (u64 words as int64), through tuples; None stays None."""
    import torch

    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(on_device(v) for v in value)
    value = np.ascontiguousarray(value)
    if value.dtype == np.uint64:
        value = value.view(np.int64)
    return torch.as_tensor(value).to("cuda:0")


def on_device_masks(masks):
    """GoalMasks or LayerMasks with their masks and constant literals on CUDA device 0."""
    arrays = (masks.pos, masks.neg, masks.derived_pos, masks.derived_neg)
    return type(masks)(*(None if x is None else on_device(x) for x in arrays), masks.unsatisfiable,
                       constants=None if masks.constants is None else on_device(masks.constants))


def record_device_batch(rec, key, encoder, batch, *, names=True):
    """A device batch as record_batch records a host one, with its device sizes words."""
    sizes = batch.device_sizes
    if sizes is not None:
        rec.out(f"{key}/device_sizes", host(sizes))
    record_batch(rec, key, encoder, batch, names=names)


def device_encode(rec, key, encoder, call, *, names=True):
    batch = attempt(rec, f"{key}/error", call)
    if batch is not None:
        record_device_batch(rec, key, encoder, batch, names=names)
    return batch


@case("cuda", "cuda/eager")
def device_eager_case(rec):
    """Eager device calls: exact and capacity, both layouts and index types, history with actions, order and targets,
    a call of no rows, and the status of each failure (a capacity too small, an action on a padding step, a task id
    out of range): every array zero, the status word set."""
    source = task("blocks__probBLOCKS-8-0")
    options = dict(history_actions=True, history_order=True, targets=("goal", "history"), **UNDIVIDED)
    encoder = history_encoder(source, **options)
    rows, history, caps = acting_inputs(rec, source, encoder, seed=301, steps=(3, 0, 2, 4))
    d_rows, d_history = on_device(rows), on_device(history)
    for layout in ("graph", "relation"):
        for index_dtype in ("int32", "int64"):
            other = history_encoder(source, layout=layout, index_dtype=index_dtype, **options)
            prefix = f"{layout}/{index_dtype}"
            device_encode(rec, f"{prefix}/exact", other, lambda: other.encode(d_rows, history=d_history))
            device_encode(rec, f"{prefix}/capacity", other,
                          lambda: other.encode(d_rows, history=d_history, capacities=caps))
    device_encode(rec, "plain_exact", encoder, lambda: encoder.encode(d_rows))
    over = list(history)
    over[3] = over[3].copy()
    over[3][1] = over[2].shape[1] + 1
    over = on_device(tuple(over))
    device_encode(rec, "count_past_steps", encoder, lambda: encoder.encode(d_rows, history=over, capacities=caps),
                  names=False)
    short = dict(caps, entities=1)
    device_encode(rec, "short_entities", encoder, lambda: encoder.encode(d_rows, history=d_history, capacities=short),
                  names=False)
    padded = on_device(with_padding_action(history))
    device_encode(rec, "action_on_padding", encoder, lambda: encoder.encode(d_rows, history=padded, capacities=caps),
                  names=False)
    device_encode(rec, "action_on_padding_exact", encoder, lambda: encoder.encode(d_rows, history=padded))
    import torch

    ids = torch.tensor([0, 0, 3, 0], dtype=torch.int32, device="cuda:0")
    device_encode(rec, "task_id", encoder, lambda: encoder.encode(d_rows, ids, history=d_history, capacities=caps),
                  names=False)
    empty = on_device(np.zeros((0, rows.shape[1]), np.uint64))
    device_encode(rec, "no_rows_exact", encoder, lambda: encoder.encode(empty))
    device_encode(rec, "no_rows_capacity", encoder, lambda: encoder.encode(empty, capacities=caps))


@case("cuda", "cuda/derived")
def device_derived_case(rec):
    """Derived relations on the device: evaluated, and from supplied words."""
    from mymyr import rl

    source = task("philosophers__p03-phil4")
    states = walk_rows(rec, "states", source, 3, seed=303)
    expansion = rl.expand(rl.as_table(source), states, derived=True)
    rows = np.ascontiguousarray(np.asarray(expansion.succ)[:6])
    derived = np.ascontiguousarray(np.asarray(expansion.derived)[:6])
    encoder = encoder_of(source, goal_derivations=("plain", "satisfied", "unsatisfied"), targets=("goal",),
                         goal_node_in="plain")
    caps = capacities_of(encoder.encode(rows), 2)
    device_encode(rec, "evaluated", encoder, lambda: encoder.encode(on_device(rows), capacities=caps))
    device_encode(rec, "supplied", encoder,
                  lambda: encoder.encode(on_device(rows), derived=on_device(derived), capacities=caps))


def device_split_case(rec, options):
    """Divided goals on the device: the instance's goal with the actions of an expansion, and row goals with constants
    and subgoal layers, exact, with capacities and with one entity too few."""
    from mymyr import rl

    source = task("philosophers__p03-phil4")
    encoder, rows, masks, subgoals = split_inputs(rec, source, options)
    d_rows = on_device(rows)
    d_masks, d_subgoals = on_device_masks(masks), on_device_masks(subgoals)
    device_encode(rec, "exact", encoder, lambda: encoder.encode(d_rows, actions=True))
    device_encode(rec, "own", encoder, lambda: encoder.encode(d_rows, goals=d_masks, subgoals=d_subgoals))
    caps = rec.input("capacities", lambda: capacities_of(
        encoder.encode(rows, goals=masks, subgoals=subgoals, actions=rl.expand(rl.as_table(source), rows)), 3))
    call = lambda caps: encoder.encode(d_rows, goals=d_masks, subgoals=d_subgoals, actions=True,  # noqa: E731
                                       capacities=caps)
    device_encode(rec, "capacity", encoder, lambda: call(caps))
    device_encode(rec, "short_entities", encoder, lambda: call(dict(caps, entities=caps["entities"] - 4)), names=False)


for _label, _options in SPLIT_FORMS.items():
    register("cuda", f"cuda/split/{_label}", lambda rec, o=_options: device_split_case(rec, o))


@case("cuda", "cuda/captured-replay")
def device_replay_case(rec):
    """One capacity encode captured into a CUDA graph and replayed, before and after the inputs change in place (rows
    and history reversed), and the eager capacity call on the changed inputs."""
    import torch

    source = task("blocks__probBLOCKS-8-0")
    encoder = history_encoder(source, history_actions=True, history_order=True, targets=("goal", "history"),
                              **UNDIVIDED)
    rows, history, caps = acting_inputs(rec, source, encoder, seed=311, steps=(2, 4, 1, 3))
    d_rows, d_history = on_device(rows), on_device(history)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        encoder.encode(d_rows, history=d_history, capacities=caps)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    # thread_local: JAX on the GPU (the jax-cuda group) synchronizes its own streams from its own threads, which a
    # global capture forbids (tests/python/conftest.py, cuda_graph)
    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
        captured = encoder.encode(d_rows, history=d_history, capacities=caps)
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    record_device_batch(rec, "replay", encoder, captured)
    with torch.cuda.stream(stream):
        for tensor in (d_rows, *(t for t in d_history if t is not None)):
            tensor.copy_(tensor.flip(0))
        graph.replay()
    stream.synchronize()
    record_device_batch(rec, "replay_changed", encoder, captured)
    with torch.cuda.stream(stream):
        eager = encoder.encode(d_rows, history=d_history, capacities=caps)
    stream.synchronize()
    rec.out("replay_changed_equals_eager", digest(batch_arrays(captured)) == digest(batch_arrays(eager)))
    del graph


def record_ring(rec, key, encoder, ring, batch):
    """A flushed ring batch: its live arrays (the variable tails of a ring are unwritten), only the per-graph arrays
    after an overflow, its sizes words, and the ring's status words after the flush."""
    rec.out(f"{key}/ring_status", host(ring.device_status))
    rec.out(f"{key}/device_sizes", host(batch.device_sizes))
    sizes = batch.sizes
    arrays = batch_arrays(batch)
    if sizes["overflow"]:
        arrays = {k: v for k, v in arrays.items() if not isinstance(v, np.ndarray) or k in PER_GRAPH}
    record_batch(rec, key, encoder, batch, arrays=arrays, names=not sizes["overflow"])


@case("cuda", "cuda/ring")
def device_ring_case(rec):
    """Device rings. With history steps: two appends and a flush, a second flush of a refilled ring, an append past
    the ring's capacity (a sticky overflow) and two flushes that report it, clear, and a row of a task id out of range.
    Without history: an append past the capacity, two flushes that report it, clear and a flush."""
    import torch

    source = task("blocks__probBLOCKS-8-0")
    encoder = history_encoder(source, history_actions=True, history_order=True, targets=("history",))
    rows, history, caps = acting_inputs(rec, source, encoder, seed=321, steps=(3, 1, 0, 2))
    steps = history[2].shape[1]
    caps = dict(caps, graphs=6)
    d_rows, d_history = on_device(rows), on_device(history)
    ring = encoder.device_stream(6, device=0, history=steps)
    ring.append(d_rows[:3], history=cut(d_history, 0, 3))
    ring.append(d_rows[3:], history=cut(d_history, 3, 4))
    record_ring(rec, "flush", encoder, ring, ring.flush(capacities=caps))
    ring.append(d_rows[1:3], history=cut(d_history, 1, 3))
    ring.append(d_rows[:1])
    record_ring(rec, "refilled", encoder, ring, ring.flush(capacities=caps))
    ring.append(d_rows, history=d_history)
    ring.append(d_rows, history=d_history)
    rec.out("overflowed_status", host(ring.device_status))
    record_ring(rec, "overflow", encoder, ring, ring.flush(capacities=caps))
    record_ring(rec, "overflow_again", encoder, ring, ring.flush(capacities=caps))
    ring.clear()
    rec.out("cleared_status", host(ring.device_status))
    ids = torch.tensor([0, 2], dtype=torch.int32, device="cuda:0")
    ring.append(d_rows[:2], ids, history=cut(d_history, 0, 2))
    record_ring(rec, "task_id", encoder, ring, ring.flush(capacities=caps))
    plain = encoder_of(source)
    plain_caps = dict(graphs=6, entities=caps["entities"], args=caps["args"])
    ring = plain.device_stream(6, device=0)
    ring.append(d_rows)
    ring.append(d_rows)
    rec.out("plain/overflowed_status", host(ring.device_status))
    record_ring(rec, "plain/overflow", plain, ring, ring.flush(capacities=plain_caps))
    record_ring(rec, "plain/overflow_again", plain, ring, ring.flush(capacities=plain_caps))
    ring.clear()
    ring.append(d_rows[:2])
    record_ring(rec, "plain/cleared", plain, ring, ring.flush(capacities=plain_caps))
    torch.cuda.synchronize()


@case("cuda", "cuda/collate")
def device_collate_case(rec):
    """Device collation of capacity slices (an empty one among them) with history, by collate and by a prepared
    DeviceCollator, and of exact slices."""
    from mymyr import encoding

    source = task("blocks__probBLOCKS-8-0")
    encoder = history_encoder(source, history_actions=True, history_order=True, targets=("goal", "history"),
                              **UNDIVIDED)
    rows, history, caps = acting_inputs(rec, source, encoder, seed=331, steps=(1, 3, 0, 2, 2))
    d_rows, d_history = on_device(rows), on_device(history)
    pieces = ((0, 2), (2, 2), (2, 5))
    sliced = [encoder.encode(d_rows[a:b], history=cut(d_history, a, b), capacities=dict(caps, graphs=max(b - a, 1)))
              for a, b in pieces]
    device_encode(rec, "capacity", encoder, lambda: encoding.collate(sliced, capacities=caps))
    collator = encoding.DeviceCollator(sliced)
    device_encode(rec, "collator", encoder, lambda: collator.encode(capacities=caps))
    exact = [encoder.encode(d_rows[a:b], history=cut(d_history, a, b)) for a, b in pieces]
    device_encode(rec, "exact", encoder, lambda: encoding.collate(exact))


# --- mymyr.encoding.jax


def jax_device(platform):
    import jax

    return jax.devices("cpu" if platform == "cpu" else "gpu")[0]


def to_jax(value, device):
    """NumPy inputs as JAX arrays on `device` (u64 words as u32 halves), through tuples; None stays None."""
    import jax

    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(to_jax(v, device) for v in value)
    value = np.ascontiguousarray(value)
    if value.dtype == np.uint64:
        value = value.view(np.uint32)
    return jax.device_put(value, device)


def record_jax_batch(rec, key, batch):
    """Every array of a JaxFlatBatch at its full (capacity) extent and, encoded with capacities, its size words, live
    graph count, overflow flag and sizes."""
    for name in ARRAY_NAMES:
        try:
            value = getattr(batch, name)
        except AttributeError:
            continue
        rec.out(f"{key}/array/{name}", np.asarray(value))
    rec.out(f"{key}/num_graphs", batch.num_graphs)
    if batch.device_sizes is not None:
        rec.out(f"{key}/device_sizes", np.asarray(batch.device_sizes))
        rec.out(f"{key}/overflow", int(np.asarray(batch.overflow)))
        rec.out(f"{key}/sizes", dict(batch.sizes))
    if batch.device_graphs is not None:
        rec.out(f"{key}/device_graphs", np.asarray(batch.device_graphs))


def jax_encode(rec, key, call):
    batch = attempt(rec, f"{key}/error", call)
    if batch is not None:
        record_jax_batch(rec, key, batch)
    return batch


def jax_case(rec, platform):
    """mymyr.encoding.jax with history: under jax.jit with capacities for the four-array, eight-array and
    actions-alone forms, a live prefix (an invalid row past it), a capacity too small, an invalid live row (an
    action on a padding step), no history; eager exact calls."""
    import jax
    import mymyr.encoding.jax as ej

    device = jax_device(platform)
    source = task("blocks__probBLOCKS-8-0")
    encoder = history_encoder(source, history_actions=True, history_order=True, targets=("goal", "history"),
                              **UNDIVIDED)
    rows, history, caps = acting_inputs(rec, source, encoder, seed=401, steps=(3, 0, 2, 4))
    j_rows, j_history = to_jax(rows, device), to_jax(history, device)
    four = j_history[:4]
    alone = (None, None, *j_history[2:4], None, None, *j_history[6:])
    jitted = jax.jit(lambda r, h: ej.encode(encoder, r, history=h, capacities=caps))
    jax_encode(rec, "jit/eight", lambda: jitted(j_rows, j_history))
    jax_encode(rec, "jit/four", lambda: jitted(j_rows, four))
    jax_encode(rec, "jit/actions_alone", lambda: jitted(j_rows, alone))
    plain = jax.jit(lambda r: ej.encode(encoder, r, capacities=caps))
    jax_encode(rec, "jit/no_history", lambda: plain(j_rows))
    padded = to_jax(with_padding_action(history), device)
    reversed_rows = to_jax(np.ascontiguousarray(rows[::-1]), device)
    reversed_padded = to_jax(tuple(None if x is None else np.ascontiguousarray(x[::-1])
                                   for x in with_padding_action(history)), device)
    live = jax.jit(lambda r, h, n: ej.encode(encoder, r, history=h, capacities=caps, live=n))
    jax_encode(rec, "jit/live2", lambda: live(j_rows, j_history, 2))
    jax_encode(rec, "jit/live3_invalid_past", lambda: live(reversed_rows, reversed_padded, 3))
    jax_encode(rec, "jit/invalid_live_row", lambda: jitted(j_rows, padded))
    short = jax.jit(lambda r, h: ej.encode(encoder, r, history=h, capacities=dict(caps, args=4)))
    jax_encode(rec, "jit/short_args", lambda: short(j_rows, j_history))
    jax_encode(rec, "eager/exact", lambda: ej.encode(encoder, j_rows, history=j_history))
    jax_encode(rec, "eager/exact_invalid", lambda: ej.encode(encoder, j_rows, history=padded))
    jax_encode(rec, "eager/capacity", lambda: ej.encode(encoder, j_rows, history=j_history, capacities=caps))


register("jax", "jax/history", lambda rec: jax_case(rec, "cpu"))
register("jax-cuda", "jax-cuda/history", lambda rec: jax_case(rec, "cuda"))


def jax_split_case(rec, platform, options):
    """mymyr.encoding.jax with divided goals: the instance's goal, and row goals with constants and subgoal layers,
    under jax.jit with capacities, with one entity too few, and an eager exact call."""
    import jax
    import mymyr.encoding.jax as ej

    device = jax_device(platform)
    encoder, rows, masks, subgoals = split_inputs(rec, task("philosophers__p03-phil4"), options)
    j_rows = to_jax(rows, device)
    j_masks, j_subgoals = (jax.tree_util.tree_map(lambda x: to_jax(x, device), m) for m in (masks, subgoals))
    caps = rec.input("capacities", lambda: capacities_of(encoder.encode(rows, goals=masks, subgoals=subgoals), 3))
    own = lambda caps: jax.jit(lambda r, g, s: ej.encode(encoder, r, goals=g, subgoals=s,  # noqa: E731
                                                         capacities=caps))(j_rows, j_masks, j_subgoals)
    jax_encode(rec, "jit/instance", lambda: jax.jit(lambda r: ej.encode(encoder, r, capacities=caps))(j_rows))
    jax_encode(rec, "jit/own", lambda: own(caps))
    jax_encode(rec, "jit/short_entities", lambda: own(dict(caps, entities=caps["entities"] - 4)))
    jax_encode(rec, "eager/exact", lambda: ej.encode(encoder, j_rows, goals=j_masks, subgoals=j_subgoals))


for _label, _options in SPLIT_FORMS.items():
    register("jax", f"jax/split/{_label}", lambda rec, o=_options: jax_split_case(rec, "cpu", o))
    register("jax-cuda", f"jax-cuda/split/{_label}", lambda rec, o=_options: jax_split_case(rec, "cuda", o))


# ------------------------------------------------------------------------------------------------ running


def unavailable(group):
    """Why `group` cannot run in this process, or None."""
    if group not in GROUPS:
        return f"no group {group}"
    if group in ("jax", "jax-cuda"):
        try:
            import jax  # noqa: F401
            from mymyr._core import _rl_jax
        except ImportError:
            return "JAX is not installed"
        if not _rl_jax.has_ffi():
            return "this mymyr build has no XLA FFI target"
    if group in ("cuda", "jax-cuda"):
        try:
            import mymyr.cuda as mc
        except ImportError:
            return "this mymyr build has no CUDA backend"
        if not mc.available():
            return "mymyr sees no CUDA device"
    if group == "cuda":
        try:
            import torch
        except ImportError:
            return "torch is not installed"
        if not torch.cuda.is_available():
            return "torch sees no CUDA device"
    if group == "jax-cuda":
        import jax

        if not any(d.platform == "gpu" for d in jax.devices()):
            return "JAX sees no GPU (JAX_PLATFORMS)"
        from mymyr._core import _encoding_jax

        if not _encoding_jax.has_cuda():
            return "the encoding FFI target has no CUDA handler"
    return None


def without_frontend():
    """Whether this build lacks the PDDL front end, which the cases over PDDL texts need."""
    import mymyr

    return not hasattr(mymyr, "Domain")


def run_case(name, stored=None):
    """The record of case `name`: its inputs, outputs and (checking) the differences of its rebuilt inputs."""
    rec = Recorder(stored)
    CASES[name][1](rec)
    return rec


def fixture_path(directory, group):
    return Path(directory) / f"{group}.fixtures.xz"


def write(directory=DIRECTORY, groups=GROUPS, *, cases=None):
    """Runs every case of `groups` and stores the fixtures; with `cases` the cases whose name contains it, beside the
    stored ones. Returns {group: path} of the written files."""
    written = {}
    for group in groups:
        reason = unavailable(group) or (without_frontend() and "this mymyr build has no PDDL front end")
        if reason:
            raise RuntimeError(f"cannot write the {group} fixtures: {reason}")
        path = fixture_path(directory, group)
        records = load(path) if cases is not None else {}
        for name, (case_group, _, _) in CASES.items():
            if case_group == group and (cases is None or cases in name):
                rec = run_case(name)
                records[name] = {"inputs": rec.inputs, "outputs": rec.outputs}
        dump(records, path)
        check_round_trip(records, path)
        written[group] = path
    return written


def check_round_trip(records, path):
    """Loading a written file gives back the records it stores."""
    loaded = load(path)
    lines = []
    for name, record in records.items():
        lines += case_differences(name, record["outputs"], loaded[name]["outputs"])
        lines += case_differences(name, record["inputs"], loaded[name]["inputs"])
    if lines:
        raise RuntimeError(f"{path} does not read back as written:\n" + "\n".join(lines[:20]))


def check(directory=DIRECTORY, groups=GROUPS, *, cases=None, stored=None):
    """Encodes the stored inputs of every case of `groups` (whose name contains `cases`) with this build and
    compares the outputs. `stored` maps a group to its loaded fixtures (default: the files under `directory`).
    Returns (differences, skipped): the lines of every difference and {group or case: reason} of the groups that
    cannot run here and of the cases over PDDL texts in a build without the PDDL front end."""
    lines, skipped = [], {}
    frontend_missing = without_frontend()
    for group in groups:
        reason = unavailable(group)
        if reason:
            skipped[group] = reason
            continue
        fixtures = stored[group] if stored is not None else load(fixture_path(directory, group))
        names = sorted(n for n, (g, _, _) in CASES.items() if g == group and (cases is None or cases in n))
        missing = sorted(n for n in fixtures if n not in CASES)
        lines += [f"{name}: a stored case this module does not define" for name in missing]
        for name in names:
            if name not in fixtures:
                lines.append(f"{name}: no stored fixture")
                continue
            if CASES[name][2] and frontend_missing:
                skipped[name] = "this mymyr build has no PDDL front end"
                continue
            try:
                rec = run_case(name, fixtures[name])
            except Exception:  # noqa: BLE001 - a case that fails is a difference, reported with its traceback
                lines.append(f"{name}: raised\n{traceback.format_exc()}")
                continue
            lines += [f"{name}: {line}" for line in rec.differences]
            lines += case_differences(name, fixtures[name]["outputs"], rec.outputs)
    return lines, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("write", "check", "list"))
    parser.add_argument("--groups", default=",".join(GROUPS), help="comma-separated groups (default: all)")
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--cases", help="write or check only the cases whose name contains this text")
    parser.add_argument("--require", action="store_true", help="a group that cannot run here is an error (exit 3)")
    args = parser.parse_args(argv)
    groups = [g for g in args.groups.split(",") if g]
    if unknown := sorted(set(groups) - set(GROUPS)):
        parser.error(f"unknown groups {unknown}; choose from {list(GROUPS)}")
    if args.command == "list":
        for name, (group, _, _) in CASES.items():
            if group in groups:
                print(f"{group} {name}")
        return 0
    if args.command == "write":
        for group, path in write(args.directory, groups, cases=args.cases).items():
            print(f"{group}: {path} ({path.stat().st_size} bytes)")
        return 0
    lines, skipped = check(args.directory, groups, cases=args.cases)
    for group, reason in skipped.items():
        print(f"skipped {group}: {reason}")
    for line in lines:
        print(line)
    checked = [g for g in groups if g not in skipped]
    print(f"checked {', '.join(checked) or 'nothing'}: {len(lines)} difference{'s' if len(lines) != 1 else ''}")
    if lines:
        return 1
    return 3 if args.require and any(g in skipped for g in groups) else 0


if __name__ == "__main__":
    sys.exit(main())
