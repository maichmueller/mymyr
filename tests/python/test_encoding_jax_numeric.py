"""Tables with numeric functions in JAX, on the CPU and on CUDA: the target mymyr_encode_flat gives the host encoder's
batches bit for bit, `numeric_values` and the numeric word of the size words included, for every numeric task, both
layouts, index types and value dtypes, exact and with capacities (a numeric capacity that is too short alone overflows),
for values that float32 rounds and values that are undefined, with live rows, goals, subgoal layers, history, previous
states and relation definitions, eagerly, under jit, in lax.scan and under jax.vmap.

The CUDA cases run only when a GPU is made visible explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_jax_numeric.py
"""

import itertools

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from mymyr.encoding import EncodingSpec
from conftest import ROOT, no_host_waits
from test_encoding_numeric import MIX_DOMAIN, MIX_PROBLEMS, build_cases
from test_encoding_numeric import Case as WalkedCase

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from mymyr._core import _rl_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.encoding.jax as ej  # noqa: E402
from test_encoding_jax import (  # noqa: E402, F401
    PLATFORMS,
    Case,
    exact_capacities,
    fluent_goals,
    halves,
    host_encode,
    jax_encode,
    layered_kwargs,
    put,
    release_encoders,
    same_sizes,
    x64,
)

NUMERIC = ROOT / "tests/data/numeric_tasks"
COMBOS = list(itertools.product(("graph", "relation"), ("int32", "int64"), ("float32", "float64")))


def rows_of(walked):
    """The rows of the states of a walked case: the atom words, then the numeric words, as uint64."""
    table = walked.table
    out = np.zeros((len(walked.states), table.words + table.numeric_words), np.uint64)
    for i, state in enumerate(walked.states):
        out[i, : state.num_words] = state.words
        out[i, table.words : table.words + len(state.numeric_words)] = state.numeric_words
    return out


def rows_case(walked):
    """The rows in the form of test_encoding_jax.Case: a table with its rows [N, W + numeric words] and instances."""
    case = Case.__new__(Case)
    case.source = case.table = walked.table
    case.tasks = list(walked.table.tasks)
    case.rows, case.ids, case.derived = rows_of(walked), walked.ids, None
    case.name = walked.name
    if walked.table.derived_words:
        # the rows of a table with derived atoms come with their derived words, which rl.expand gives for successors
        x = rl.expand(case.table, case.rows, case.ids, derived=True)
        derived = np.zeros((len(x.succ), case.table.derived_words), np.uint64)
        derived[:, : x.derived.shape[1]] = x.derived
        rows = np.zeros((len(x.succ), case.rows.shape[1]), np.uint64)
        rows[:, : x.succ.shape[1]] = x.succ
        case.rows, case.ids, case.derived = rows, np.ascontiguousarray(case.ids[np.asarray(x.parent)]), derived
    return case


def atoms_only(case):
    """The rows without their numeric words, whose shape the helpers for goal and layer masks take."""
    only = Case.__new__(Case)
    only.__dict__.update(case.__dict__, rows=np.ascontiguousarray(case.rows[:, : case.table.words]))
    return only


@pytest.fixture(scope="module")
def cases():
    walked = {case.name: case for case in build_cases()}
    for path in sorted(NUMERIC.glob("*.txt")):
        if path.stem not in walked:
            walked[path.stem] = WalkedCase(path.stem, rl.TaskTable([mymyr.Task.from_text(str(path))]))
    if hasattr(mymyr, "Domain"):
        domain = mymyr.Domain.from_string(MIX_DOMAIN)
        walked["mixed"] = WalkedCase("mixed", rl.TaskTable([mymyr.Task(domain.instantiate_string(p))
                                                            for p in MIX_PROBLEMS]))
    return {name: rows_case(case) for name, case in walked.items()}


def numeric_capacities(host, extra=0):
    """Exact capacities of a host batch, with room for `extra` more of everything."""
    caps = exact_capacities(host)
    if hasattr(host, "numeric_values"):
        caps["numeric"] = len(host.numeric_values)
    return {k: v + extra for k, v in caps.items()}


def options_of(layout="graph", index="int32", dtype="float32", **more):
    return dict(layout=layout, index_dtype=index, numeric_dtype=dtype, goal_derivations=(), **more)


def wide(index, dtype):
    return x64(index == "int64" or dtype == "float64")


def same_batch(host, batch):
    """The arrays and scalars of two batches: the same names, dtypes and bytes (NaN equals NaN with the same bits)."""
    h, d = host.as_dict(), batch.as_dict("numpy")
    assert h.keys() == d.keys()
    for key in h:
        a, b = np.asarray(h[key]), np.asarray(d[key])
        assert a.dtype == b.dtype and a.shape == b.shape, key
        assert a.tobytes() == b.tobytes(), key
    assert host.num_graphs == batch.num_graphs and host.num_relations == batch.num_relations


def same_numeric(host, batch, count=None):
    """The batches are equal, and a batch that stores values has them in the dtype and count of the host's (a task
    without fluent numeric functions has the rows' numeric words but no values)."""
    same_batch(host, batch)
    if not hasattr(host, "numeric_values"):
        assert not hasattr(batch, "numeric_values")
        return
    assert batch.numeric_values.dtype == (jnp.float64 if host.numeric_values.dtype == np.float64 else jnp.float32)
    if count is not None:
        assert batch.sizes["numeric"] == count


NAMES = sorted(p.stem for p in NUMERIC.glob("*.txt"))


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("name", NAMES)
def test_every_numeric_task_equals_the_host(cases, name, platform):
    """A walk through each task, with two of the eight combinations of layout, index type and value dtype (every
    combination is among the tasks), exact under jit and without capacities."""
    case = cases[name]
    for step in (0, 3):
        layout, index, dtype = COMBOS[(NAMES.index(name) + step) % len(COMBOS)]
        with wide(index, dtype):
            encoder = encoding.FlatRelationEncoder(case.table, **options_of(layout, index, dtype))
            exact = host_encode(encoder, case)
            caps = numeric_capacities(exact)
            batch = jax_encode(encoder, case, platform, capacities=caps)
            same_numeric(host_encode(encoder, case, capacities=caps), batch, getattr(exact, "numeric_values", [None]).__len__()
                         if hasattr(exact, "numeric_values") else None)
            same_sizes(host_encode(encoder, case, capacities=caps), batch)
            eager = jax_encode(encoder, case, platform, jit=False)
            same_numeric(exact, eager)
            assert eager.sizes is None and eager.device_sizes is None


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("name", ["counters_i32", "counters_f64", "cs-drone", "mixed"])
@pytest.mark.parametrize("layout,index,dtype", COMBOS)
def test_the_combinations_of_layout_index_and_dtype_equal_the_host(cases, name, layout, index, dtype, platform):
    if name not in cases:
        pytest.skip("PDDL front end required")
    case = cases[name]
    with wide(index, dtype):
        encoder = encoding.FlatRelationEncoder(case.table, **options_of(layout, index, dtype))
        exact = host_encode(encoder, case)
        for extra in (0, 3):
            caps = numeric_capacities(exact, extra)
            host = host_encode(encoder, case, capacities=caps)
            batch = jax_encode(encoder, case, platform, capacities=caps)
            same_numeric(host, batch, len(exact.numeric_values))
            same_sizes(host, batch)
            assert batch.numeric_values.shape == (caps["numeric"],)
            assert not np.asarray(batch.numeric_values)[len(exact.numeric_values) :].any()
        assert batch.as_dict()["numeric_dtype"] == int(dtype == "float64")
        assert batch.as_dict()["numeric_relations"] == exact.as_dict()["numeric_relations"]


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_a_numeric_capacity_that_is_too_short_overflows_alone(cases, layout, platform):
    case = cases["counters_f64"]
    encoder = encoding.FlatRelationEncoder(case.table, **options_of(layout))
    exact = host_encode(encoder, case)
    count = len(exact.numeric_values)
    full = numeric_capacities(exact)
    for numeric in (count - 1, 0):
        caps = {**full, "numeric": numeric}
        host = host_encode(encoder, case, capacities=caps)
        assert host.sizes["capacity_overflow"]
        for jit in (True, False):
            batch = jax_encode(encoder, case, platform, capacities=caps, jit=jit)
            same_batch(host, batch)
            same_sizes(host, batch)
            assert batch.sizes["capacity_overflow"] and int(batch.overflow) == 1
            assert batch.sizes["numeric"] == host.sizes["numeric"]
            assert not any(np.asarray(a).any() for a in batch._arrays.values())
    assert not host_encode(encoder, case, capacities=full).sizes["overflow"]
    with pytest.raises(ValueError, match="capacities needs the key 'numeric'"):
        jax_encode(encoder, case, platform, capacities={k: v for k, v in full.items() if k != "numeric"})


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_values_that_round_and_undefined_values_equal_the_host(cases, dtype, platform):
    """Numbers that float32 rounds to even, subnormal ones (which XLA's CPU threads read as zero), signed zeros,
    infinities and NaN, of the numeric words of the rows."""
    table = cases["counters_f64"].table
    ids = np.zeros(8, np.int32)
    rows = rl.initial_states(table, ids)
    values = np.array([1 + 2**-24, 1 + 3 * 2**-24, -(1 + 2**-24), 2**-149, 2**-150, -0.0, float("nan"), 16777217.0,
                       -16777217.0, 0.0, 2**-126 * (1 - 2**-24), 3.4028235e38 * 1.0000001, float("inf"), -float("inf"),
                       1e-310, 0.1], np.float64)
    for g in range(len(rows)):
        rows[g, table.words :] = np.resize(values[2 * g : 2 * g + 2].view(np.uint64), table.numeric_words)
    case = Case.__new__(Case)
    case.source, case.table, case.tasks, case.rows, case.ids, case.derived = table, table, list(table.tasks), rows, ids, None
    for layout in ("graph", "relation"):
        with wide("int32", dtype):
            encoder = encoding.FlatRelationEncoder(table, **options_of(layout, "int32", dtype))
            exact = host_encode(encoder, case)
            assert np.isnan(exact.numeric_values).any()
            caps = numeric_capacities(exact, 2)
            host = host_encode(encoder, case, capacities=caps)
            for jit in (True, False):
                batch = jax_encode(encoder, case, platform, capacities=caps, jit=jit)
                same_numeric(host, batch)
                assert (np.asarray(batch.numeric_values).view(np.uint32 if dtype == "float32" else np.uint64)
                        == host.numeric_values.view(np.uint32 if dtype == "float32" else np.uint64)).all()
            same_numeric(exact, jax_encode(encoder, case, platform, jit=False))


@pytest.mark.parametrize("platform", PLATFORMS)
def test_nullary_functions_and_undefined_values_equal_the_host(cases, platform):
    """The tasks that have nullary numeric functions, and states whose functions nothing has assigned."""
    for name in ("cs-counters", "m-fo-counters", "cs-farmland"):
        case = cases[name]
        encoder = encoding.FlatRelationEncoder(case.table, **options_of())
        host = host_encode(encoder, case)
        undefined = np.isnan(host.numeric_values)
        caps = numeric_capacities(host)
        same_numeric(host_encode(encoder, case, capacities=caps), jax_encode(encoder, case, platform, capacities=caps))
        assert undefined.any() or not np.isnan(np.asarray(jax_encode(encoder, case, platform, jit=False).numeric_values)).any()


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_live_rows_goals_layers_history_and_previous_states_equal_the_host(cases, layout, platform):
    case = cases["counters_f64"]
    atoms = atoms_only(case)
    n = len(case.rows)
    options = {"max_goal_level": 2, "history": True, "targets": ("goal", "subgoal", "history"),
               "goal_node_in": "plain", "predicate_virtual_nodes": True}
    encoder = encoding.FlatRelationEncoder(case.table, **{**options_of(layout), **options,
                                                          "goal_derivations": ("plain", "satisfied")})
    layered = layered_kwargs(atoms, options)
    goals = fluent_goals(atoms)
    kwargs = dict(goals=goals, **layered)
    exact = host_encode(encoder, case, **kwargs)
    caps = numeric_capacities(exact, 2)
    host = host_encode(encoder, case, capacities=caps, **kwargs)
    same_numeric(host, jax_encode(encoder, case, platform, capacities=caps, **kwargs))
    same_numeric(exact, jax_encode(encoder, case, platform, jit=False, **kwargs))
    # a live prefix
    rows, ids = put(halves(case.rows), platform), put(case.ids, platform)
    for count in (0, 3, n):
        live = jax.jit(lambda r, i, k: ej.encode(encoder, r, i, capacities=caps, live=k))(
            rows, ids, put(np.asarray(count, np.int32), platform))
        want = encoder.encode(case.rows[:count], case.ids[:count], capacities=caps)
        same_batch(want, live)
        same_sizes(want, live)
    # the previous states
    previous = np.roll(case.rows, 1, axis=0)
    changing = encoding.FlatRelationEncoder(case.table, **{**options_of(layout), "targets": ("goal_added_satisfied",),
                                                           "goal_derivations": ("plain", "added_satisfied")})
    want = changing.encode(case.rows, case.ids, previous=previous)
    caps = numeric_capacities(want, 1)
    batch = jax.jit(lambda r, i, p: ej.encode(changing, r, i, previous=p, capacities=caps))(
        rows, ids, put(halves(previous), platform))
    same_numeric(changing.encode(case.rows, case.ids, previous=previous, capacities=caps), batch)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("layout", ["graph", "relation"])
def test_a_table_without_numeric_relations_takes_numeric_rows(cases, layout, platform):
    """include_numeric=False leaves the values out of the batch but the rows keep their numeric words."""
    case = cases["cs-drone"]
    encoder = encoding.FlatRelationEncoder(case.table, **options_of(layout), include_numeric=False)
    host = host_encode(encoder, case)
    assert not hasattr(host, "numeric_values")
    caps = exact_capacities(host, 2)
    batch = jax_encode(encoder, case, platform, capacities=caps)
    same_batch(host_encode(encoder, case, capacities=caps), batch)
    assert batch.device_sizes.shape == (len(ej._SIZE_FIELDS), 2)
    with pytest.raises(AttributeError, match="this batch has no numeric_values"):
        batch.numeric_values
    same_batch(host, jax_encode(encoder, case, platform, jit=False))


@pytest.mark.parametrize("platform", PLATFORMS)
def test_relation_definitions_over_a_numeric_table_equal_the_host(cases, platform):
    """The target of a definition (mymyr_encode_flat_v2) over rows with numeric words."""
    case = cases["cs-drone"]
    spec = EncodingSpec.preset(include_numeric=False)
    trace = spec.input.rows("trace", keep_last=2)
    spec.entities("step", trace, fields={"dt": trace.field("dt")})
    encoder = encoding.FlatRelationEncoder(case.table, spec=spec)
    assert encoder.custom
    n = len(case.rows)
    given = {trace: {"count": (np.arange(n) % 3).astype(np.int32),
                     "dt": np.arange(2 * n, dtype=np.int32).reshape(n, 2)}}
    host = encoder.encode(case.rows, case.ids, inputs=given)
    on = {trace: {k: put(v, platform) for k, v in given[trace].items()}}
    rows, ids = put(halves(case.rows), platform), put(case.ids, platform)
    same_batch(host, ej.encode(encoder, rows, ids, inputs=on))
    caps = {**exact_capacities(host, 3), "collections": {"step": 2 * n + 3}}
    want = encoder.encode(case.rows, case.ids, inputs=given, capacities=caps)
    batch = jax.jit(lambda r, i, x: ej.encode(encoder, r, i, inputs=x, capacities=caps))(rows, ids, on)
    same_batch(want, batch)
    same_sizes(want, batch)
    with pytest.raises(ValueError, match=f"fewer than the {case.table.numeric_words} numeric words"):
        ej.encode(encoder, rows[:, : 2 * case.table.words], ids, inputs=on)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_scan_and_vmap_encode_numeric_rows(cases, platform):
    case = cases["counters_f64"]
    encoder = encoding.FlatRelationEncoder(case.table, **options_of())
    steps, per = 3, 5
    rows = case.rows[: steps * per]
    ids = case.ids[: steps * per]
    exact = encoder.encode(rows[:per], ids[:per])
    caps = numeric_capacities(exact, 40)
    caps["graphs"] = per
    wanted = [encoder.encode(rows[k * per : (k + 1) * per], ids[k * per : (k + 1) * per], capacities=caps)
              for k in range(steps)]
    x = put(halves(rows).reshape(steps, per, -1), platform)
    t = put(ids.reshape(steps, per), platform)
    _, scanned = jax.jit(lambda r, i: jax.lax.scan(
        lambda carry, xs: (carry, ej.encode(encoder, xs[0], xs[1], capacities=caps)), 0, (r, i)))(x, t)
    mapped = jax.jit(jax.vmap(lambda r, i: ej.encode(encoder, r, i, capacities=caps)))(x, t)
    for stacked in (scanned, mapped):
        assert stacked.numeric_values.shape == (steps, caps["numeric"])
        for k, want in enumerate(wanted):
            same_batch(want, jax.tree_util.tree_map(lambda a, k=k: a[k], stacked))
        counts = stacked.sizes["numeric"]
        assert counts.tolist() == [w.sizes["numeric"] for w in wanted]


@pytest.mark.parametrize("platform", PLATFORMS)
def test_eager_calls_hold_the_numeric_capacity(cases, platform):
    """Without capacities an eager call counts the numeric values, then reuses the capacity held for its row count."""
    case = cases["counters_f64"]
    encoder = encoding.FlatRelationEncoder(case.table, **options_of())
    registration = ej._registration(encoder)[1]
    first = jax_encode(encoder, case, platform, jit=False)
    n = len(case.rows)
    held = registration.held[n]
    assert held[4] >= len(first.numeric_values) and len(held) == 5
    again = jax_encode(encoder, case, platform, jit=False)
    assert registration.held[n] == held
    same_batch(first, again)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_a_numeric_batch_exports_and_reads_back(cases, platform):
    case = cases["cs-drone"]
    encoder = encoding.FlatRelationEncoder(case.table, **options_of("relation"))
    exact = host_encode(encoder, case)
    caps = numeric_capacities(exact)
    batch = jax_encode(encoder, case, platform, capacities=caps)
    assert batch.nbytes_by_array["numeric_values"] == batch.numeric_values.nbytes == 4 * caps["numeric"]
    leaves, tree = jax.tree_util.tree_flatten(batch)
    again = jax.tree_util.tree_unflatten(tree, leaves)
    same_batch(host_encode(encoder, case, capacities=caps), again)
    arrays = batch.as_dict("numpy")
    back = encoding.FlatBatch.from_arrays(batch.schema, arrays)
    assert back.numeric_values.tobytes() == np.asarray(batch.numeric_values).tobytes()
    dlpack = batch.as_dict("dlpack")
    assert dlpack["numeric_values"].dtype == jnp.float32 and dlpack["numeric_dtype"] == 0
    assert batch.sizes["numeric"] == len(exact.numeric_values) and batch.device_sizes.shape == (7, 2)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_a_call_with_numeric_values_waits_for_nothing_on_cuda(cases, platform):
    case = cases["counters_f64"]
    encoder = encoding.FlatRelationEncoder(case.table, **options_of())
    caps = numeric_capacities(host_encode(encoder, case), 2)
    rows, ids = put(halves(case.rows), platform), put(case.ids, platform)
    encode = jax.jit(lambda r, i: ej.encode(encoder, r, i, capacities=caps))
    first = encode(rows, ids)
    jax.block_until_ready(first)
    with no_host_waits(platform == "cuda"):
        out = encode(rows, ids)
    same_batch(host_encode(encoder, case, capacities=caps), out)


def test_what_a_numeric_call_refuses_says_what_to_do(cases):
    case = cases["counters_f64"]
    table = case.table
    with x64(False):
        encoder = encoding.FlatRelationEncoder(table, **options_of(dtype="float64"))
        caps = dict(graphs=2, entities=64, args=64, targets=0, numeric=8)
        with pytest.raises(ValueError, match=r"^mymyr: encoding: numeric_dtype='float64' needs 64-bit JAX arrays: "
                                             r"enable jax_enable_x64, or encode with numeric_dtype='float32'"):
            ej.encode(encoder, halves(case.rows[:2]), case.ids[:2], capacities=caps)
        encoder = encoding.FlatRelationEncoder(table, **options_of())
        with pytest.raises(ValueError, match=f"^mymyr: encoding: the rows have 1 words, fewer than the "
                                             f"{table.numeric_words} numeric words"):
            ej.encode(encoder, np.zeros((2, 2), np.uint32), case.ids[:2], capacities=caps)
        short = {k: v for k, v in caps.items() if k != "numeric"}
        with pytest.raises(ValueError, match="the schema has numeric values: capacities needs the key 'numeric'"):
            ej.encode(encoder, halves(case.rows[:2]), case.ids[:2], capacities=short)
        with pytest.raises(ValueError, match=r"capacities\['numeric'\] must be at least 0"):
            ej.encode(encoder, halves(case.rows[:2]), case.ids[:2], capacities={**caps, "numeric": -1})


def test_an_invalid_row_gives_the_same_size_words_on_every_platform(cases):
    """The sizes of the valid rows with the input flag, the numeric count among them, on the CPU and on CUDA."""
    case = cases["counters_f64"]
    encoder = encoding.FlatRelationEncoder(case.table, **options_of())
    ids = case.ids.copy()
    ids[2] = len(case.table.tasks) + 3  # a task that the table does not have
    valid = ids != ids[2]
    exact = encoder.encode(case.rows[valid], ids[valid])
    count = len(exact.numeric_values)
    caps = numeric_capacities(exact, 8)
    caps["graphs"] = len(ids)
    words = {}
    for platform in PLATFORMS:
        rows, given = put(halves(case.rows), platform), put(ids, platform)
        batch = ej.encode(encoder, rows, given, capacities=caps)
        assert batch.sizes["invalid_input"] and not batch.sizes["capacity_overflow"]
        assert not any(np.asarray(a).any() for a in batch._arrays.values())
        assert batch.sizes["numeric"] == count and batch.sizes["args"] == int(exact.relation_arg_offsets[-1])
        # the numeric count of the valid rows counts against its capacity as well
        short = ej.encode(encoder, rows, given, capacities={**caps, "numeric": count - 1})
        assert short.sizes["invalid_input"] and short.sizes["capacity_overflow"]
        words[platform] = (np.asarray(batch.device_sizes), np.asarray(short.device_sizes))
    for platform in PLATFORMS[1:]:
        for a, b in zip(words["cpu"], words[platform], strict=True):
            assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="a row is invalid"):
        ej.encode(encoder, halves(case.rows), ids)


# ----------------------------------------------------------------------------------------------- expansion rows


def action_case(cases, name, steps=3):
    """The first rows of a case (the successors with their derived words for a task with axioms that read numeric
    values, which the device does not evaluate), and the encoder with action targets."""
    case = cases[name]
    n = min(len(case.rows), 6)
    rows, ids = np.ascontiguousarray(case.rows[:n]), np.ascontiguousarray(case.ids[:n])
    derived = None if case.derived is None else np.ascontiguousarray(case.derived[:n])
    return case, rows, ids, derived


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("name", NAMES)
def test_every_numeric_task_encodes_its_expansion_rows_as_the_host(cases, name, platform):
    """The labels of the expansion of the states (``actions=True``, or the rows of ``expand_flat``) with and without
    capacities, jitted and eager, equal the host's encoding, in two of the eight combinations of layout, index type and
    value dtype."""
    import mymyr.rl.jax as rj

    case, rows, ids, derived = action_case(cases, name)
    given = {} if derived is None else dict(derived=derived)
    for step in (1, 4):
        layout, index, dtype = COMBOS[(NAMES.index(name) + step) % len(COMBOS)]
        with wide(index, dtype):
            encoder = encoding.FlatRelationEncoder(case.table, **options_of(layout, index, dtype, targets=("action",)))
            host = rl.expand(case.table, rows, ids)
            exact = encoder.encode(rows, ids, actions=host, **given)
            caps = numeric_capacities(exact, 3)
            caps["successors"] = int(host.total) + 3
            x, i = put(halves(rows), platform), put(ids, platform)
            kwargs = {} if derived is None else dict(derived=put(halves(derived), platform))
            labels = rj.expand_flat(case.table, x, i, capacity=int(host.total) + 3, device=platform)
            plain = {k: v for k, v in caps.items() if k != "successors"}
            want = encoder.encode(rows, ids, actions=host, **given, capacities=plain)
            for actions in (True, labels):
                same_numeric(want, ej.encode(encoder, x, i, actions=actions, capacities=caps if actions is True else plain,
                                             **kwargs))
                same_numeric(exact, ej.encode(encoder, x, i, actions=actions, **kwargs))
            jitted = jax.jit(lambda s, t, d=None: ej.encode(encoder, s, t, actions=True, capacities=caps,
                                                            **({} if d is None else dict(derived=d))))
            same_numeric(want, jitted(x, i, *(() if derived is None else (kwargs["derived"],))))
            # labels that the caller expanded are encoded without waiting for the device
            plain = {k: v for k, v in caps.items() if k != "successors"}
            labelled = jax.jit(lambda s, t, a, d=None: ej.encode(encoder, s, t, actions=a, capacities=plain,
                                                                 **({} if d is None else dict(derived=d))))
            args = (x, i, labels, *(() if derived is None else (kwargs["derived"],)))
            labelled(*args), labelled(*args)
            with no_host_waits(platform == "cuda"):
                again = jax.block_until_ready(labelled(*args))
            same_numeric(want, again)


def after_definition(table):
    """A definition with a relation of its own over the atoms that each action adds."""
    spec = EncodingSpec.preset(targets=("action",), goal_derivations=(), include_numeric=False)
    p, after = spec.each_domain_predicate(static=False), spec.actions.after
    added = after.facts(p) - spec.state.facts(p)
    spec.relation("added_" + p.name, added, added.objects)
    return encoding.FlatRelationEncoder(table, spec=spec)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("name", [*NAMES, "axiom"])
def test_definitions_read_the_numeric_states_after_the_actions(cases, name, platform):
    """The states after the actions are rows with numeric words. Their derived atoms are evaluated by the device where
    no axiom reads a number, and given with the expansion (derived=True) where one does."""
    import mymyr.rl.jax as rj

    if name == "axiom":
        import numeric_axiom_task as mix

        table = mix.table()
        rows, ids = mix.rows()
        derived = None
    else:
        _, rows, ids, derived = action_case(cases, name)
        table = cases[name].table
    encoder = after_definition(table)
    given = {} if derived is None else dict(derived=derived)
    x, i = put(halves(rows), platform), put(ids, platform)
    kwargs = {} if derived is None else dict(derived=put(halves(derived), platform))
    full = rl.expand(table, rows, ids, derived=True)
    exact = encoder.encode(rows, ids, actions=full, **given)
    caps = {**numeric_capacities(exact, 3), "successors": int(full.total) + 3}
    plain = {k: v for k, v in caps.items() if k != "successors"}
    want = encoder.encode(rows, ids, actions=full, **given, capacities=plain)
    labels = rj.expand_flat(table, x, i, capacity=int(full.total) + 3, device=platform, derived=True)
    for actions, capacities in ((True, caps), (labels, plain)):
        same_numeric(want, ej.encode(encoder, x, i, actions=actions, capacities=capacities, **kwargs))
    if name == "axiom":
        # without the derived words of the successors: the device evaluates them (the host's batch is the same)
        bare = rj.expand_flat(table, x, i, capacity=int(full.total) + 3, device=platform)
        same_numeric(want, ej.encode(encoder, x, i, actions=bare, capacities=plain))
    if name == "cs-block-grouping" and platform == "cuda":
        # the rows of an expansion without the derived words of the successors, whose atoms depend on numbers
        bare = rj.expand_flat(table, x, i, capacity=int(full.total) + 3, device=platform)
        with pytest.raises(Exception, match="the states after the actions have no numeric values, which the derived "
                                            "atoms of this table depend on: give their derived words"):
            ej.encode(encoder, x, i, actions=bare, capacities=plain, **kwargs).as_dict("numpy")
