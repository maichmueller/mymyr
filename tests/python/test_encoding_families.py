"""Relation definitions over predicate families: the facts of every fluent predicate newly true, kept and no longer
true against the previous state words, and the facts of every predicate, declared once over families. Bound to a
domain, the family definition is the definition of its members declared one by one: the same relation names and
slots, and batches with the same bytes (all but the schema fingerprint) on the CPU executor (with and without a
preset), the torch op, the JAX target and device calls, for one row and for batches, on domains with a nullary
predicate (blocks), static predicates (gripper) and derived ones (philosophers). Its record binds to another domain
in a fresh process.

The device tests run only when a GPU is made visible explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_families.py
"""

import json
import random

import numpy as np
import pytest

import mymyr
from mymyr import rl
from mymyr.encoding import EncodingSpec, FlatRelationEncoder, _call

from conftest import ROOT, walk
from python_children import run_python
from test_rl_inputs_compiled import assert_padded, gpu_visible, jax_devices, jax_or_skip, torch_or_skip

DOMAINS = ("blocks__probBLOCKS-8-0", "gripper__prob05", "philosophers__p03-phil4")
PHYSICAL = [("graph", "int32"), ("graph", "int64"), ("relation", "int32"), ("relation", "int64")]
CAPS = {"entities": 2048, "args": 16384}


def snapshot(spec, family, table=None):
    """The snapshot relations in `spec`: per fluent predicate p `added_p`, `kept_p` (the objects twice) and `gone_p`
    (the previous words' objects), and per predicate p of arity k `now_p_k`; over two families with `family`,
    otherwise for each domain predicate of `table` the families select (all but equality and the top types)."""
    previous = spec.input.state_words("previous")
    if family:
        fluent = spec.each_domain_predicate(static=False, derived=False)
        now, before = spec.state.facts(fluent), previous.facts(fluent)
        added, kept, gone = now - before, now & before, before - now
        spec.relation("added_" + fluent.name, each=added, slots=added.objects)
        spec.relation("kept_" + fluent.name, each=kept, slots=(kept.objects, kept.objects))
        spec.relation("gone_" + fluent.name, each=gone, slots=before.objects)
        every = spec.each_domain_predicate()
        facts = spec.state.facts(every)
        spec.relation("now_" + every.name + "_" + every.arity, each=facts, slots=facts.objects)
        return spec
    count = table.num_domain_predicates
    for name, arity, kind in zip(table.predicate_names[:count], table.predicate_arities[:count],
                                 table.predicate_kinds[:count]):
        if name in ("=", "object", "number"):
            continue
        facts = spec.state.facts(name, arity=arity)
        spec.relation(f"now_{name}_{arity}", each=facts, slots=facts.objects)
        if kind != "fluent":
            continue
        now, before = spec.state.facts(name, arity=arity), previous.facts(name, arity=arity)
        added, kept, gone = now - before, now & before, before - now
        spec.relation(f"added_{name}", each=added, slots=added.objects)
        spec.relation(f"kept_{name}", each=kept, slots=(kept.objects, kept.objects))
        spec.relation(f"gone_{name}", each=gone, slots=before.objects)
    return spec


@pytest.fixture(scope="module", params=DOMAINS)
def table(request):
    return rl.TaskTable([mymyr.Task.from_text(str(ROOT / "tests" / "data" / "tasks" / f"{request.param}.txt"))])


def encoders(table, preset=False, **physical):
    """The encoders of the family definition and of its members declared one by one."""
    def spec():
        return EncodingSpec.preset() if preset else EncodingSpec()
    return (FlatRelationEncoder(table, spec=snapshot(spec(), True), **physical),
            FlatRelationEncoder(table, spec=snapshot(spec(), False, table), **physical))


def rows_of(table, graphs, seed):
    """`graphs` states of random walks and as their previous words other states of the walks: uint64 [G, W] each."""
    task = table.tasks[0]
    states = walk(task, steps=12, seed=seed, walks=3)
    words = np.zeros((len(states), table.words), np.uint64)
    raw = np.asarray(task.encode(states), np.uint64)
    words[:, :raw.shape[1]] = raw
    rng = random.Random(seed)
    picks = [rng.randrange(len(states)) for _ in range(graphs)]
    before = [max(p - rng.randrange(3), 0) for p in picks]
    return (np.ascontiguousarray(words[picks]), np.zeros(graphs, np.int32), np.ascontiguousarray(words[before]))


def same_bytes(a, b):
    """Two batches (host or device) hold the same arrays and scalars, the schema fingerprint aside."""
    x, y = a.as_dict("numpy"), b.as_dict("numpy")
    assert x.keys() == y.keys()
    for key in x:
        if key == "schema_fingerprint":
            continue
        p, q = np.asarray(x[key]), np.asarray(y[key])
        assert p.dtype == q.dtype and p.shape == q.shape and p.tobytes() == q.tobytes(), key


def test_a_family_binds_to_the_relations_of_its_members(table):
    family, each = encoders(table)
    assert family.relation_names == each.relation_names
    assert family.schema.schema_fingerprint != each.schema.schema_fingerprint
    names = set(family.relation_names)
    fluent = [n for n, k in zip(table.predicate_names, table.predicate_kinds) if k == "fluent"]
    assert {f"added_{p}" for p in fluent} <= names and not any(n.startswith("now_=") for n in names)
    for name in family.relation_names:
        assert family.explain().relation(name).max_tuples == each.explain().relation(name).max_tuples, name


@pytest.mark.parametrize("preset", [False, True], ids=["definition", "preset"])
@pytest.mark.parametrize("layout,index", PHYSICAL)
def test_the_cpu_executor_encodes_a_family_as_its_members(table, preset, layout, index):
    family, each = encoders(table, preset, layout=layout, index_dtype=index)
    tuples = 0
    for graphs, seed in ((1, 1), (9, 2), (33, 3)):
        states, ids, previous = rows_of(table, graphs, seed)
        want = each.encode(states, ids, inputs={"previous": previous})
        same_bytes(family.encode(states, ids, inputs={"previous": previous}), want)
        caps = {"graphs": graphs + 2, **CAPS}
        same_bytes(family.encode(states, ids, inputs={"previous": previous}, capacities=caps),
                   each.encode(states, ids, inputs={"previous": previous}, capacities=caps))
        tuples += sum(int(want.relation(n).counts().sum()) for n in each.relation_names if n.startswith("added_"))
    assert tuples


def operands(torch, encoder, states, ids, previous, device):
    slots = _call.operands(encoder, states, ids, inputs={"previous": previous})
    return [None if s is None else torch.from_numpy(np.ascontiguousarray(s).view(np.int64) if s.dtype == np.uint64
                                                    else np.ascontiguousarray(s)).to(device) for s in slots]


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_the_torch_op_encodes_a_family_as_its_members(table, dev):
    torch, rt = torch_or_skip(dev)
    from mymyr.encoding import DeviceFlatBatch

    family, each = encoders(table)
    device = torch.device("cuda", 0) if dev == "cuda" else torch.device("cpu")
    handle = rt.register(family)
    capacities = list(_call.capacities_of(family, CAPS))
    try:
        for graphs, seed in ((1, 4), (12, 5)):
            states, ids, previous = rows_of(table, graphs, seed)
            out = rt.encode_flat_v2(handle, operands(torch, family, states, ids, previous, device), capacities)
            batch = DeviceFlatBatch.from_call(family, out, capacities[0])
            want = each.encode(states, ids, inputs={"previous": previous}, capacities={"graphs": graphs, **CAPS})
            assert_padded(batch, want, (dev, graphs))
    finally:
        rt.unregister(handle)


@pytest.mark.parametrize("dev", jax_devices())
def test_the_jax_target_encodes_a_family_as_its_members(table, dev):
    jax, _ = jax_or_skip(dev)
    from mymyr.encoding import jax as ej

    family, each = encoders(table)
    for graphs, seed in ((1, 6), (12, 7)):
        states, ids, previous = rows_of(table, graphs, seed)
        caps = {"graphs": graphs, **CAPS}
        with jax.default_device(jax.devices("cpu" if dev == "cpu" else "gpu")[0]):
            got = jax.jit(lambda s, i, p: ej.encode(family, s, i, inputs={"previous": p}, capacities=caps))(
                states.view(np.uint32), ids, previous.view(np.uint32))
        assert_padded(got, each.encode(states, ids, inputs={"previous": previous}, capacities=caps), (dev, graphs))


@pytest.mark.parametrize("layout,index", PHYSICAL)
def test_device_calls_encode_a_family_as_its_members(table, layout, index):
    torch, _ = torch_or_skip("cuda")
    from test_encoding_cuda import gpu, same_batch

    device = gpu()
    family, each = encoders(table, layout=layout, index_dtype=index)
    for graphs, seed in ((1, 8), (21, 9)):
        states, ids, previous = rows_of(table, graphs, seed)
        rows = torch.from_numpy(states.view(np.int64)).to(device)
        task_ids = torch.from_numpy(ids).to(device)
        before = torch.from_numpy(previous.view(np.int64)).to(device)
        got = family.encode(rows, task_ids, inputs={"previous": before})
        same_batch(family.encode(states, ids, inputs={"previous": previous}), got)
        same_bytes(got, each.encode(states, ids, inputs={"previous": previous}))
        caps = {"graphs": graphs + 3, **CAPS}
        assert_padded(family.encode(rows, task_ids, inputs={"previous": before}, capacities=caps),
                      each.encode(states, ids, inputs={"previous": previous}, capacities=caps), (layout, index, graphs))


CHILD = """
import json, sys
import numpy as np
import mymyr
from mymyr import rl
from mymyr.encoding import EncodingSpec, FlatRelationEncoder

spec = EncodingSpec.from_dict(json.loads(open(sys.argv[1]).read()))
task = mymyr.Task.from_text(sys.argv[2])
table = rl.TaskTable([task])
encoder = FlatRelationEncoder(table, spec=spec)
raw = np.asarray(task.encode([task.initial_state] * 2), np.uint64)
rows = np.zeros((2, table.words), np.uint64)
rows[:, :raw.shape[1]] = raw
batch = encoder.encode(rows, np.zeros(2, np.int32), inputs={"previous": np.zeros_like(rows)})
print(json.dumps({"fingerprint": spec.fingerprint, "names": encoder.relation_names,
                  "added": [int(batch.relation(n).counts().sum()) for n in encoder.relation_names
                            if n.startswith("added_")]}))
"""


def test_the_record_of_a_family_binds_to_another_vocabulary_in_a_fresh_process(tmp_path):
    spec = snapshot(EncodingSpec(), True)
    record = json.loads(json.dumps(spec.to_dict()))
    restored = EncodingSpec.from_dict(record)
    assert restored.fingerprint == spec.fingerprint and restored.canonical == spec.canonical
    assert '"on"' not in json.dumps(record)  # the declaration, not its members
    (tmp_path / "spec.json").write_text(json.dumps(record))
    (tmp_path / "child.py").write_text(CHILD)
    for name in DOMAINS[1:]:
        path = ROOT / "tests" / "data" / "tasks" / f"{name}.txt"
        child = run_python(tmp_path / "child.py", str(tmp_path / "spec.json"), str(path), capture_output=True)
        out = json.loads(child.stdout.strip().splitlines()[-1])
        table = rl.TaskTable([mymyr.Task.from_text(str(path))])
        assert out["fingerprint"] == spec.fingerprint
        assert out["names"] == FlatRelationEncoder(table, spec=snapshot(EncodingSpec(), False, table)).relation_names
        assert sum(out["added"]) > 0  # against all-zero previous words every fact of the initial state is new
