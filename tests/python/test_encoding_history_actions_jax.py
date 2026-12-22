"""History steps that carry an action (``history_actions``) and the order of the steps (``history_order``) through the
XLA FFI target mymyr_encode_flat: on the CPU and (with a visible GPU) on CUDA, literal and action steps, steps of actions
alone, rows of different step counts and the newest steps give the host encoder's arrays bit for bit, eager and under
jit; invalid actions are invalid input, int64 actions are taken where int32 holds them, and a schema without
``history_actions`` refuses them.

The CUDA cases run only when a GPU is made visible explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_history_actions_jax.py
"""

import contextlib
import gc
import random

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, no_host_waits, text_task
from encoding_options import UNDIVIDED
from test_encoding_history_actions import BLOCKS, walked_histories

jax = pytest.importorskip("jax")
from mymyr._core import _encoding_jax, _rl_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)

import mymyr.encoding.jax as ej  # noqa: E402

PDDL = ROOT / "tests/data/pddl"
OPTION_SETS = {
    "actions": {"history_actions": True, "targets": ("history",)},
    "actions_order_goal_targets": {"history_actions": True, "history_order": True, "targets": ("goal", "history"),
                                   **UNDIVIDED},
    "actions_divided_goals": {"history_actions": True, "history_order": True, "targets": ("goal", "history")},
    "newest_relation_major_int64": {"history_actions": True, "history_order": True, "history_max_steps": 2,
                                    "layout": "relation", "index_dtype": "int64"},
    "order_of_literal_steps": {"history_order": True, "nullary": "arity0"},
}


def platforms():
    out = ["cpu"]
    try:
        if jax.devices("gpu") and _encoding_jax.has_cuda():
            out.append("cuda")
    except RuntimeError:
        pass
    return out


PLATFORMS = platforms()


@pytest.fixture(autouse=True)
def release_encoders():
    before = set(ej._registrations)
    yield
    for handle in set(ej._registrations) - before:
        ej.unregister(handle)
    jax.clear_caches()
    gc.collect()


@contextlib.contextmanager
def x64(on):
    old = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", on)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", old)


def put(array, platform):
    if array is None:
        return None
    array = np.ascontiguousarray(array)
    if array.dtype == np.uint64:
        array = array.view(np.uint32)  # the u64 words as the uint32 halves JAX takes
    return jax.device_put(array, jax.devices("gpu" if platform == "cuda" else "cpu")[0])


class Case:
    """Rows of the walks of one task or a table of tasks, each with the steps that led to it (walked_histories)."""

    def __init__(self, source, tasks, seed=7, rows=9, steps=5):
        rng = random.Random(seed)
        self.source, self.table = source, rl.as_table(source)
        words, ids, self.steps = [], [], []
        for index, task in enumerate(tasks):
            states, history = walked_histories(task, rng, rows, steps)
            raw = np.asarray(task.encode(states))
            padded = np.zeros((len(states), self.table.words), np.uint64)
            padded[:, : raw.shape[1]] = raw
            words.append(padded)
            ids += [index] * len(states)
            self.steps += history
        self.rows = np.ascontiguousarray(np.concatenate(words))
        self.ids = np.asarray(ids, np.int32) if len(tasks) > 1 else None

    def history(self, encoder, literals=True):
        actions = encoder.options["history_actions"]
        steps = [[(dt, lits if literals else [], action) if actions else (dt, lits) for dt, lits, action in row]
                 for row in self.steps]
        history = encoding.history_masks(encoder, steps, self.ids)
        if not literals:
            history = (None, None, history[2], history[3], None, None, *history[6:])
        return history


@pytest.fixture(scope="module")
def cases():
    out = {"blocks": Case(text_task(BLOCKS), [text_task(BLOCKS)])}
    if hasattr(mymyr, "Domain"):
        blocks = [mymyr.Task.from_pddl(PDDL / "blocks/domain.pddl", PDDL / f"blocks/{p}.pddl", atoms="dense")
                  for p in ("probBLOCKS-8-0", "smedium")]
        out["blocks_table"] = Case(rl.TaskTable(blocks), blocks, seed=11)
    return out


def same_batch(host, batch):
    h, d = host.as_dict(), batch.as_dict("numpy")
    assert h.keys() == d.keys()
    for key in h:
        a, b = np.asarray(h[key]), np.asarray(d[key])
        assert a.dtype == b.dtype and a.shape == b.shape, key
        assert np.array_equal(a, b), key


def capacities(host, factor=2):
    caps = {"graphs": host.num_graphs, "entities": int(host.entity_offsets[-1]) * factor,
            "args": int(host.relation_arg_offsets[-1]) * factor, "history": int(host.history_offsets[-1]) * factor}
    caps["targets"] = int(host.target_offsets[-1]) * factor if hasattr(host, "target_offsets") else 0
    return caps


def jax_encode(encoder, case, platform, history, jit=True, **kwargs):
    rows, ids = put(case.rows, platform), put(case.ids, platform)
    steps = tuple(put(x, platform) for x in history)

    def f(rows, ids, steps):
        return ej.encode(encoder, rows, ids, history=steps, **kwargs)

    return (jax.jit(f) if jit else f)(rows, ids, steps)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("options", list(OPTION_SETS))
@pytest.mark.parametrize("name", ["blocks", "blocks_table"])
def test_the_ffi_target_equals_the_host_encoder(cases, name, options, platform):
    if name not in cases:
        pytest.skip("built without the PDDL front end")
    case = cases[name]
    encoder = encoding.FlatRelationEncoder(case.source, history=True, **OPTION_SETS[options])
    forms = (True, False) if encoder.options["history_actions"] else (True,)
    with x64(encoder.options["index_dtype"] == "int64"):
        for literals in forms:
            history = case.history(encoder, literals)
            caps = capacities(encoder.encode(case.rows, case.ids, history=history))
            host = encoder.encode(case.rows, case.ids, history=history, capacities=caps)
            for jit in (True, False):
                with no_host_waits(platform == "cuda" and not jit):  # the jitted call has uploaded the encoder
                    batch = jax_encode(encoder, case, platform, history, jit=jit, capacities=caps)
                same_batch(host, batch)
                assert not batch.sizes["overflow"]


@pytest.mark.parametrize("platform", PLATFORMS)
def test_invalid_actions_are_invalid_input_of_the_ffi_target(cases, platform):
    case = cases["blocks"]
    encoder = encoding.FlatRelationEncoder(case.source, history=True, history_actions=True)
    history = case.history(encoder)
    caps = capacities(encoder.encode(case.rows, history=history))
    row = next(r for r, steps in enumerate(case.steps) if any(a is not None for _, _, a in steps))
    step = next(k for k, (_, _, a) in enumerate(case.steps[row]) if a is not None)
    schema, binding = history[6].copy(), history[7].copy()
    binding[row, step, 0] = 10_000
    batch = jax_encode(encoder, case, platform, (*history[:6], schema, binding), capacities=caps)
    assert batch.sizes["overflow"] and batch.sizes["invalid_input"]
    # int64 actions whose values int32 holds are taken as they are
    wide = (*history[:6], history[6].astype(np.int64), history[7].astype(np.int64))
    with x64(True):
        same_batch(encoder.encode(case.rows, history=history, capacities=caps),
                   jax_encode(encoder, case, platform, wide, jit=False, capacities=caps))
    plain = encoding.FlatRelationEncoder(case.source, history=True)
    with pytest.raises(ValueError, match="history_actions"):
        jax_encode(plain, case, platform, history, jit=False, capacities=caps)
