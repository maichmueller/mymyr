"""Stored encoders of the options form 1 and definition format 1 (schema records, pickles and definition texts whose
options name ``target_sources``), with the encodings they stand for, and their comparison with what the build that
imports ``mymyr`` reads from them.

    python tests/python/encoding_stored_forms.py check [--cases SUBSTRING]
    python tests/python/encoding_stored_forms.py write [--path PATH]
    python tests/python/encoding_stored_forms.py list

A stored encoder keeps its meaning: read by any later build it has the fingerprint, the relation names and the arrays
it was stored with. A case holds the bytes of an encoder's pickle, the JSON text of its schema record, the canonical
text and the pickle of its definition (encoders made from one), its fingerprints, the inputs of an encode call and a
digest of every array of the batch. ``check`` loads each stored form, encodes the stored inputs with it and prints one
line per difference (exit status 1 if there is any). ``write`` needs a build whose encoders take ``target_sources=`` and
so write this form; the inputs come from seeded walks over tasks of tests/data.

The file is tests/data/encoding-stored-forms/form-1.xz, in the format of encoding_fixtures.py."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np

import encoding_fixtures as fixtures

PATH = fixtures.ROOT / "tests/data/encoding-stored-forms/form-1.xz"
BLOCKS, GRIPPER, PHILOSOPHERS = "blocks__probBLOCKS-8-0", "gripper__prob05", "philosophers__p03-phil4"
THREE = ("plain", "satisfied", "unsatisfied")
SPLIT = ("satisfied", "unsatisfied")

# FlatRelationEncoder: (task, options, the inputs beside the states)
FLAT = {
    "default": (BLOCKS, {}, ()),
    "default/derived": (PHILOSOPHERS, {}, ()),
    "no-goals": (BLOCKS, dict(goal_derivations=()), ()),
    "plain": (GRIPPER, dict(goal_derivations=("plain",)), ()),
    "split": (BLOCKS, dict(goal_derivations=SPLIT), ("actions",)),
    "split/no-actions": (PHILOSOPHERS, dict(goal_derivations=SPLIT, include_actions=False), ()),
    "all-derivations/row-goals": (BLOCKS, dict(goal_derivations=THREE), ("goals", "actions")),
    "targets/goal": (BLOCKS, dict(target_sources=("goal",)), ("actions",)),
    "targets/goal/row-goals": (BLOCKS, dict(target_sources=("goal",), goal_derivations=THREE), ("goals",)),
    "targets/goal/derived": (PHILOSOPHERS, dict(target_sources=("goal",), goal_derivations=THREE), ("goals",)),
    "targets/action": (GRIPPER, dict(target_sources=("action",)), ("actions",)),
    "targets/goal-action": (GRIPPER, dict(target_sources=("action", "goal")), ("actions", "goals")),
    "targets/subgoal": (GRIPPER, dict(max_goal_level=2, target_sources=("subgoal",)), ("subgoals",)),
    "targets/goal-subgoal/lowest": (GRIPPER, dict(max_goal_level=2, repeated_literals="lowest", goal_derivations=THREE,
                                                  target_sources=("goal", "subgoal")), ("subgoals", "goals")),
    "subgoals/highest": (BLOCKS, dict(max_goal_level=2, repeated_literals="highest", goal_derivations=SPLIT),
                         ("subgoals",)),
    "targets/history": (BLOCKS, dict(history=True, target_sources=("history",)), ("history",)),
    "history/actions-order": (BLOCKS, dict(history=True, history_actions=True, history_order=True, history_max_steps=3),
                              ("history", "actions")),
    "targets/all": (GRIPPER, dict(history=True, history_actions=True, max_goal_level=2, layout="relation",
                                  index_dtype="int64", target_sources=("goal", "subgoal", "action", "history")),
                    ("history", "actions", "goals", "subgoals")),
    "predicate-nodes": (GRIPPER, dict(predicate_virtual_nodes=True, target_sources=("goal",)), ()),
    "no-static-omit-equality": (BLOCKS, dict(include_static=False, include_derived=False, nullary="omit",
                                             equality=True), ()),
    "statics-shared": (GRIPPER, dict(statics="shared", target_sources=("goal",)), ("actions",)),
    "nullary-arity0-auto": (GRIPPER, dict(nullary="arity0", entity_arrays="auto", emit_counts=False), ()),
    "simple-graphs": (BLOCKS, dict(outputs=("relations", "simple")), ("actions",)),
    "simple-graphs/targets": (GRIPPER, dict(outputs=("simple",), target_sources=("goal", "action")), ("actions",)),
}
# SimpleEncoder takes the options of FlatRelationEncoder but outputs
SIMPLE = {
    "default": (BLOCKS, {}, ()),
    "targets": (GRIPPER, dict(target_sources=("goal", "action")), ("actions",)),
}
# the encoders of horizons and transitions: (class, task, depth of the horizons, options)
HORIZONS = {
    "full": ("FlatHorizonEncoder", BLOCKS, 2, dict(horizon_mode="full")),
    "full/unsatisfied": ("FlatHorizonEncoder", BLOCKS, 2, dict(horizon_mode="full", goal_derivations=THREE)),
    "full/split-exclude": ("FlatHorizonEncoder", PHILOSOPHERS, 1,
                           dict(horizon_mode="full", goal_derivations=SPLIT, root_policy="exclude")),
    "full/encode-only-parent": ("FlatHorizonEncoder", GRIPPER, 2,
                                dict(horizon_mode="full", root_policy="encode_only", parent_relation=True)),
    "delta": ("FlatHorizonEncoder", GRIPPER, 1,
              dict(horizon_mode="delta", goal_derivations=("added_satisfied", "added_unsatisfied", "plain"))),
    "action": ("FlatHorizonEncoder", BLOCKS, 2, dict(horizon_mode="action")),
    "rooted/full": ("FlatRootedHorizonEncoder", BLOCKS, 2, dict(horizon_mode="full", goal_derivations=THREE)),
    "rooted/action": ("FlatRootedHorizonEncoder", GRIPPER, 1, dict(horizon_mode="action", sibling_relation=True)),
    "transition": ("FlatTransitionEncoder", BLOCKS, None, {}),
    "transition/unsatisfied": ("FlatTransitionEncoder", PHILOSOPHERS, None, dict(goal_derivations=THREE)),
    "transition-effects": ("FlatTransitionEffectsEncoder", GRIPPER, None,
                           dict(goal_derivations=("added_satisfied", "added_unsatisfied"))),
}
# schema records alone: options whose encodings other cases cover
RECORDS = {
    "repeated-lowest": dict(max_goal_level=1, repeated_literals="lowest"),
    "goal-levels": dict(max_goal_level=3),
    "no-static": dict(include_static=False),
    "derived-domain": dict(include_derived="domain"),
    "history-steps": dict(history=True, history_max_steps=3),
    "targets/history-actions": dict(history=True, history_actions=True, target_sources=("history", "action")),
    "targets/subgoal-relation": dict(max_goal_level=1, target_sources=("subgoal",), layout="relation"),
    "horizon/full": dict(horizon_mode="full"),
    "horizon/full-split": dict(horizon_mode="full", goal_derivations=SPLIT),
    "horizon/full-split-exclude": dict(horizon_mode="full", goal_derivations=SPLIT, root_policy="exclude"),
    "horizon/delta": dict(horizon_mode="delta", goal_derivations=("added_satisfied",), predicate_virtual_nodes=True),
    "horizon/action": dict(horizon_mode="action", root_policy="encode_only"),
}


# ------------------------------------------------------------------------------------------------ definitions


def _added_facts(spec, arity=2, predicate="on"):
    """The facts of `predicate` that hold in the state and not in the input state words `before`."""
    now = spec.state.facts(predicate, arity=arity)
    added = now - spec.input.state_words("before").facts(predicate, arity=arity)
    return spec.relation("added", each=added, slots=added.objects)


def _definition_without_preset(encoding):
    spec = encoding.EncodingSpec()
    _added_facts(spec)
    trace = spec.input.sequence("trace", keep_last=3)
    step = spec.entities("step", each=trace, ref=trace.source_index, fields={"dt": trace.field("dt")})
    pair = trace.pairs(0, 1)
    spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    return spec


def _preset(encoding, **options):
    spec = encoding.EncodingSpec.preset(**options)
    _added_facts(spec)
    return spec


def _events(encoding, **options):
    """Literals and actions of the items of a sequence, each tuple with a target of the group `event`."""
    spec = encoding.EncodingSpec.preset(**options)
    events = spec.input.sequence("events", keep_last=3)
    seen, did = events.signed_atom_masks("seen"), events.tagged_bindings("did")
    moment = spec.entities("moment", each=events, ref=events.source_index, fields={"at": events.field("at")})
    names = encoding.EventNames(literal=lambda p, sign: ("seen+" if sign > 0 else "seen-") + p.name,
                                action=lambda a: "did:" + a.qualified_name, group="event")
    encoding.event_relations(spec, moment, seen, did, names=names, targets=True)
    return spec


# (task, the definition from the module mymyr.encoding, physical options, the inputs beside the states)
DEFINITIONS = {
    "no-preset": (BLOCKS, _definition_without_preset, dict(layout="relation"), ("before", "trace")),
    "preset/default": (BLOCKS, lambda e: e.EncodingSpec.preset(), {}, ()),
    "preset/targets": (GRIPPER, lambda e: e.EncodingSpec.preset(target_sources=("goal", "action"),
                                                                goal_derivations=THREE), {}, ("actions",)),
    "preset/split": (GRIPPER, lambda e: e.EncodingSpec.preset(goal_derivations=SPLIT, predicate_virtual_nodes=True),
                     {}, ()),
    "extended": (BLOCKS, _preset, {}, ("before",)),
    "extended/goal-targets": (BLOCKS, lambda e: _preset(e, target_sources=("goal",)), dict(index_dtype="int64"),
                              ("before", "actions")),
    "extended/tuple-targets": (BLOCKS, lambda e: _events(e, target_sources=("goal", "action")), {},
                               ("events", "actions")),
    "extended/subgoals": (BLOCKS, lambda e: _preset(e, max_goal_level=2, target_sources=("subgoal",)), {},
                          ("before", "subgoals")),
    "extended/history": (BLOCKS, lambda e: _preset(e, history=True, history_actions=True, target_sources=("history",)),
                         {}, ("before", "history")),
}


# ------------------------------------------------------------------------------------------------ inputs


def _literals(source, rng, rows, size):
    states = fixtures.walk_states(source, 12, seed=rng.randrange(1 << 30))
    atoms = sorted({str(a): a for s in states for a in s.atoms()}.items())
    return [[fixtures.literal(atom, rng.random() < 0.7) for _, atom in rng.sample(atoms, size)] for _ in range(rows)]


def _inputs(encoder, source, names, seed):
    """Four rows of a seeded walk and the operands `names`, as encode() takes them."""
    from mymyr import encoding

    rng = random.Random(seed)
    walks = [fixtures.walked_history(source, rng, steps, True) for steps in (4, 0, 2, 3)]
    out = {"states": fixtures.rows_of([source], [[state for state, _ in walks]])[0]}
    if "goals" in names:
        literals = _literals(source, rng, 4, 3)
        out["goals"] = encoding.goal_masks(encoder, literals, fixed="encode", instance_constants=True)
    if "subgoals" in names:
        out["subgoals"] = encoding.subgoal_masks(encoder, [_literals(source, rng, 2, 2) for _ in range(4)])
    if "history" in names:
        steps = [row if encoder.options["history_actions"] else [step[:2] for step in row] for _, row in walks]
        out["history"] = encoding.history_masks(encoder, steps)
    if "before" in names:
        out["before"] = fixtures.rows_of([source], [fixtures.walk_states(source, 4, seed=seed + 1)])[0]
    if "events" in names:
        steps = [row for _, row in walks]
        masks = encoding.history_masks(encoding.FlatRelationEncoder(source, history=True, history_actions=True), steps)
        pos, neg, at, count, derived_pos, derived_neg, schema, binding = masks
        out["events"] = {"count": count, "at": at, "did": {"schema": schema, "binding": binding},
                         "seen": {"pos": pos, "neg": neg, "derived_pos": derived_pos, "derived_neg": derived_neg}}
    if "trace" in names:
        out["trace"] = {"count": np.asarray([0, 1, 5, 3], np.int32),
                        "dt": np.asarray([[rng.randrange(9) for _ in range(5)] for _ in range(4)], np.int32)}
    if "actions" in names:
        out["actions"] = True
    return out


def _encode(encoder, inputs):
    """The batch of the stored inputs of a FlatRelationEncoder or SimpleEncoder."""
    from mymyr import rl

    inputs = dict(inputs)
    states = inputs.pop("states")
    named = {name: inputs.pop(name) for name in ("before", "trace", "events") if name in inputs}
    if named:
        inputs["inputs"] = named
    if inputs.pop("actions", False):
        inputs["actions"] = rl.expand(rl.as_table(encoder.table), states)
    return encoder.encode(states, **inputs)


VIEW = ("nodes", "node_offsets", "edge_offsets", "edge_src", "edge_dst", "edge_schema", "edge_binding",
        "parent_offsets", "parent_edges")


def _encode_horizon(encoder, inputs):
    from mymyr import encoding

    if "view" in inputs:
        return encoder.encode(encoding.HorizonView(**inputs["view"]))
    return encoder.encode(inputs["states"])


def digests(batch):
    """The dtype, shape and hash of every array of a batch, and its scalars, by name."""
    out = {}
    for name, value in fixtures.batch_arrays(batch).items():
        if isinstance(value, np.ndarray):
            bytes_of = np.ascontiguousarray(value).tobytes()
            value = f"{value.dtype.str}{list(value.shape)} {hashlib.sha256(bytes_of).hexdigest()[:24]}"
        out[name] = value
    return out


# ------------------------------------------------------------------------------------------------ cases


def _identity(encoder):
    schema = encoder.schema
    return {"schema_fingerprint": schema.schema_fingerprint, "encoder_fingerprint": encoder.schema_fingerprint,
            "table_fingerprint": encoder.table_fingerprint, "relation_names": list(schema.relation_names),
            "relation_slot_roles": fixtures._plain(schema.relation_slot_roles),
            "entity_role_names": list(schema.entity_role_names), "slot_role_names": list(schema.slot_role_names),
            "target_group_names": list(schema.target_group_names)}


def case_names():
    return [*(f"flat/{n}" for n in FLAT), *(f"simple/{n}" for n in SIMPLE), *(f"horizon/{n}" for n in HORIZONS),
            *(f"record/{n}" for n in RECORDS), *(f"definition/{n}" for n in DEFINITIONS)]


def write(path=PATH):
    """Builds every case with the options of this module and stores it at `path`."""
    from mymyr import encoding

    cases = {}

    def store(name, encoder, inputs, encode, spec=None):
        forms = {"pickle": pickle.dumps(encoder, protocol=fixtures.PICKLE_PROTOCOL),
                 "record": json.dumps(encoding.schema_to_dict(encoder.schema))}
        if spec is not None:
            forms |= {"definition": spec.canonical, "definition_dict": json.dumps(spec.to_dict()),
                      "definition_pickle": pickle.dumps(spec, protocol=fixtures.PICKLE_PROTOCOL)}
        cases[name] = {"inputs": {**forms, **{f"call/{key}": value for key, value in inputs.items()}},
                       "outputs": {"identity": _identity(encoder), "batch": digests(encode(encoder, inputs))}}

    for seed, (name, (task, options, names)) in enumerate(FLAT.items()):
        encoder = encoding.FlatRelationEncoder(fixtures.task(task), **options)
        store(f"flat/{name}", encoder, _inputs(encoder, fixtures.task(task), names, 100 + seed), _encode)
    for seed, (name, (task, options, names)) in enumerate(SIMPLE.items()):
        encoder = encoding.SimpleEncoder(fixtures.task(task), **options)
        store(f"simple/{name}", encoder, _inputs(encoder, fixtures.task(task), names, 200 + seed), _encode)
    for seed, (name, (kind, task, depth, options)) in enumerate(HORIZONS.items()):
        source = fixtures.task(task)
        encoder = getattr(encoding, kind)(source, **options)
        rows = fixtures.rows_of([source], [fixtures.walk_states(source, 2, seed=300 + seed)])[0]
        inputs = {"states": rows}
        if depth is not None:
            view = encoding.horizon(source, rows, depth)
            inputs = {"view": {key: np.asarray(getattr(view, key)) for key in VIEW}}
        store(f"horizon/{name}", encoder, inputs, _encode_horizon)
    for name, options in RECORDS.items():
        schema = encoding.EncodingSchema(fixtures.task(PHILOSOPHERS), **options)
        cases[f"record/{name}"] = {"inputs": {"record": json.dumps(encoding.schema_to_dict(schema))},
                                   "outputs": {"schema_fingerprint": schema.schema_fingerprint,
                                               "relation_names": list(schema.relation_names)}}
    for seed, (name, (task, make, physical, names)) in enumerate(DEFINITIONS.items()):
        spec = make(encoding)
        encoder = encoding.FlatRelationEncoder(fixtures.task(task), spec=spec, **physical)
        store(f"definition/{name}", encoder, _inputs(encoder, fixtures.task(task), names, 400 + seed), _encode, spec)
    fixtures.dump(cases, Path(path))
    lines, count = check(path)
    if lines:
        raise RuntimeError(f"{path} does not read back as written:\n" + "\n".join(lines[:20]))
    return count


# ------------------------------------------------------------------------------------------------ reading them


def _table_of(name):
    kind, case = name.split("/", 1)
    if kind == "record":
        return fixtures.task(PHILOSOPHERS)
    entry = {"flat": FLAT, "simple": SIMPLE, "horizon": HORIZONS, "definition": DEFINITIONS}[kind][case]
    return fixtures.task(entry[1] if kind == "horizon" else entry[0])


def _differences(where, expected, actual):
    return [f"{where}: {key}: expected {fixtures._show(expected.get(key))}, got {fixtures._show(actual.get(key))}"
            for key in sorted(set(expected) | set(actual)) if expected.get(key) != actual.get(key)]


def check_case(name, stored):
    """The differences between a stored case and what this build reads from its forms, as lines."""
    from mymyr import encoding

    inputs, outputs = stored["inputs"], stored["outputs"]
    table = _table_of(name)
    record = json.loads(inputs["record"])
    schema = encoding.schema_from_dict(record, table)
    if "pickle" not in inputs:
        return _differences(f"{name}: record", outputs, {"schema_fingerprint": schema.schema_fingerprint,
                                                         "relation_names": list(schema.relation_names)})
    call = {key.removeprefix("call/"): value for key, value in inputs.items() if key.startswith("call/")}
    encode = _encode_horizon if name.startswith("horizon/") else _encode
    encoder = pickle.loads(inputs["pickle"])
    lines = _differences(f"{name}: pickle", outputs["identity"], _identity(encoder))
    lines += _differences(f"{name}: pickle: batch", outputs["batch"], digests(encode(encoder, call)))
    if schema.schema_fingerprint != outputs["identity"]["schema_fingerprint"]:
        lines.append(f"{name}: record: another fingerprint")
    if schema.options != encoder.schema.options:
        lines += _differences(f"{name}: record: options", schema.options, encoder.schema.options)
    if "definition" in inputs:
        texts = {"text": encoding.EncodingSpec.from_dict(json.loads(inputs["definition"])),
                 "pickle": pickle.loads(inputs["definition_pickle"]),
                 "dict": encoding.EncodingSpec.from_dict(json.loads(inputs["definition_dict"]))}
        physical = DEFINITIONS[name.removeprefix("definition/")][2]
        for form, spec in texts.items():
            if spec.canonical != inputs["definition"]:
                lines.append(f"{name}: definition {form}: written as another text")
            read = encoding.EncodingSchema(table, spec=spec, **physical)
            if read.schema_fingerprint != outputs["identity"]["schema_fingerprint"]:
                lines.append(f"{name}: definition {form}: another fingerprint")
    return lines


def check(path=PATH, cases=None):
    """The differences of every stored case whose name contains `cases`, and the number of cases read."""
    stored = fixtures.load(Path(path))
    lines = [f"{name}: a stored case this module does not define" for name in sorted(set(stored) - set(case_names()))]
    names = [name for name in case_names() if cases is None or cases in name]
    for name in names:
        lines += check_case(name, stored[name]) if name in stored else [f"{name}: not stored"]
    return lines, len(names)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "write", "list"))
    parser.add_argument("--path", type=Path, default=PATH)
    parser.add_argument("--cases", help="check only the cases whose name contains this text")
    args = parser.parse_args(argv)
    if args.command == "list":
        print("\n".join(case_names()))
        return 0
    if args.command == "write":
        print(f"{args.path}: {write(args.path)} cases ({args.path.stat().st_size} bytes)")
        return 0
    lines, count = check(args.path, args.cases)
    print("\n".join([*lines, f"checked {count} cases: {len(lines)} difference{'s' if len(lines) != 1 else ''}"]))
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main())
