"""The flat encoder's outputs equal the golden fixtures under tests/data/encoding-fixtures byte for byte (arrays with
their dtypes and shapes, sizes and status words, names, described relations, schema records, fingerprints, catalogs,
capacity bounds and pickles; encoding_fixtures.py says what each case covers), checked in a fresh process per group:
the host encoder always, mymyr.encoding.jax on the CPU where JAX and the XLA FFI target are available, and the device
encoder and JAX on CUDA device 0 where a GPU is made visible explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        .venv-rl/bin/python -m pytest tests/python/test_encoding_fixtures.py

The comparison itself reports a stored batch with two tuples of a cell swapped, a target entity with another
reference, and a history step whose literal changed sign."""

import copy
import importlib.util
import os

import numpy as np
import pytest

import encoding_fixtures as fixtures
from python_children import run_python

NOT_RUNNABLE = 3  # the exit status of `check --require` for a group that cannot run in the child


def check_in_child(group, env=None, history="native"):
    child = run_python(fixtures.__file__, "check", "--groups", group, "--require", "--history", history,
                       capture_output=True, check=False, env=env, timeout=None)
    if child.returncode == NOT_RUNNABLE:
        pytest.skip(child.stdout.strip().splitlines()[0])
    assert child.returncode == 0, f"{child.stdout[-6000:]}\n{child.stderr[-3000:]}"
    assert f"checked {group}: 0 differences" in child.stdout


def gpu_visible():
    return os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")


def test_the_host_encoder_gives_the_fixtures_in_a_fresh_process():
    check_in_child("cpu")


def test_the_host_encoder_gives_the_fixtures_with_the_history_as_declarations():
    check_in_child("cpu", history="declarations")


def test_jax_on_the_cpu_gives_the_fixtures_in_a_fresh_process():
    if importlib.util.find_spec("jax") is None:
        pytest.skip("JAX is not installed")
    check_in_child("jax", env={**os.environ, "JAX_PLATFORMS": "cpu"})


def test_the_device_encoder_gives_the_fixtures_in_a_fresh_process():
    if not gpu_visible() or importlib.util.find_spec("torch") is None:
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES) or no torch")
    check_in_child("cuda", env={**os.environ, "JAX_PLATFORMS": "cpu"})


def test_the_device_encoder_gives_the_fixtures_with_the_history_as_declarations():
    if not gpu_visible() or importlib.util.find_spec("torch") is None:
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES) or no torch")
    check_in_child("cuda", env={**os.environ, "JAX_PLATFORMS": "cpu"}, history="declarations")


def test_jax_on_the_gpu_gives_the_fixtures_in_a_fresh_process():
    if not gpu_visible() or importlib.util.find_spec("jax") is None:
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES) or no JAX")
    check_in_child("jax-cuda", env={**os.environ, "JAX_PLATFORMS": "cuda,cpu",
                                    "XLA_PYTHON_CLIENT_PREALLOCATE": "false"})


def test_an_invalid_live_row_keeps_the_sizes_of_the_valid_rows_on_both_jax_targets():
    """Both JAX targets report a batch with an invalid row as the device encoder does: the valid rows' sizes (the
    invalid row an empty graph) with the flag 4, and every array zero."""
    cpu = fixtures.load(fixtures.fixture_path(fixtures.DIRECTORY, "jax"))["jax/history"]["outputs"]
    cuda = fixtures.load(fixtures.fixture_path(fixtures.DIRECTORY, "jax-cuda"))["jax-cuda/history"]["outputs"]
    words = np.asarray(cpu["jit/invalid_live_row/device_sizes"])
    assert words.tolist() == [[68, 0], [104, 0], [201, 0], [35, 0], [6, 0], [4, 0]]
    assert np.array_equal(words, np.asarray(cuda["jit/invalid_live_row/device_sizes"]))
    assert cpu["jit/invalid_live_row/sizes"] == cuda["jit/invalid_live_row/sizes"]
    assert cpu["jit/invalid_live_row/sizes"]["invalid_input"] and not cpu["jit/invalid_live_row/sizes"]["capacity_overflow"]
    for key, value in cpu.items():
        if key.startswith("jit/invalid_live_row/array/"):
            assert not np.asarray(value).any(), key


# ------------------------------------------------------------------------------------------------ the comparison


@pytest.fixture(scope="module")
def stored():
    return fixtures.load(fixtures.fixture_path(fixtures.DIRECTORY, "cpu"))


def swap_two_tuples(outputs, key):
    """Swaps the first two tuples of the first cell that has two different ones."""
    counts = outputs[f"{key}/array/relation_counts"].reshape(-1)
    offsets = outputs[f"{key}/array/relation_arg_offsets"]
    args = outputs[f"{key}/array/relation_args"]
    for cell in range(counts.size):
        if counts[cell] >= 2:
            begin, end = int(offsets[cell]), int(offsets[cell + 1])
            width = (end - begin) // int(counts[cell])
            first, second = args[begin:begin + width].copy(), args[begin + width:begin + 2 * width].copy()
            if width and not np.array_equal(first, second):
                args[begin:begin + width], args[begin + width:begin + 2 * width] = second, first
                return
    raise AssertionError("no cell with two different tuples")


def change_target_ref(outputs, key):
    """Gives the first target entity another reference."""
    target = int(outputs[f"{key}/array/target_entity"][0])
    outputs[f"{key}/array/entity_ref"][target] += 1


def flip_input_sign(inputs, name):
    """Moves a literal of the first history step that has one to the other sign."""
    pos, neg, *rest = inputs[name]
    row, step, word = np.argwhere(pos != 0)[0]
    value = pos[row, step, word]
    bit = value & (~value + np.uint64(1))  # the lowest set bit
    pos[row, step, word] ^= bit
    neg[row, step, word] |= bit
    inputs[name] = (pos, neg, *rest)


CHANGES = {
    "tuple_order": ("options/blocks__probBLOCKS-8-0/default", lambda case: swap_two_tuples(case["outputs"], "exact"),
                    "exact/array/relation_args"),
    "target_ref": ("options/blocks__probBLOCKS-8-0/goal-derivations-targets",
                   lambda case: change_target_ref(case["outputs"], "exact"), "exact/array/entity_ref"),
    "input_sign": ("history/forms", lambda case: flip_input_sign(case["inputs"], "history4"),
                   "four/array/relation_counts"),
}


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_the_comparison_reports_a_changed_fixture(stored, change):
    name, mutate, key = CHANGES[change]
    unchanged, _ = fixtures.check(groups=("cpu",), cases=name, stored={"cpu": {name: stored[name]}})
    assert unchanged == []
    changed = copy.deepcopy(stored[name])
    mutate(changed)
    lines, _ = fixtures.check(groups=("cpu",), cases=name, stored={"cpu": {name: changed}})
    assert any(f"{name}: {key}:" in line for line in lines), lines
