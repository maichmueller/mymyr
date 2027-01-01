"""mymyr.rl.jax on several devices, with the programs of jax_shard_cases.py in child processes: in ``jax.shard_map``
over four CPU devices, with JAX's default partitioner and type check, the environments, encoders, walks, searches and
row functions give the arrays of one device bit for bit; two processes joined by ``jax.distributed`` train as one
device does. With visible GPUs the programs also run in a ``shard_map`` over one and over two of them, and with one XLA
compiles sharded rollouts and searches for two.
"""

import concurrent.futures
import os
import socket

import pytest

import mymyr
from conftest import ROOT
from python_children import run_python

pytest.importorskip("jax")
from mymyr._core import _rl_jax  # noqa: E402

if not _rl_jax.has_ffi():
    pytest.skip("mymyr was built without the XLA FFI headers", allow_module_level=True)
if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the loki front end", allow_module_level=True)

CASES = ROOT / "tests/python/jax_shard_cases.py"
GROUPS = {
    "env": ("env_steps", "env_reset", "env_rollout", "env_visited_costs_goals", "env_numeric",
            "env_paths_and_expansions", "env_labels", "env_probabilistic", "handed_on", "without_jit", "own_policy",
            "devices"),
    "starts": ("bank_and_walks", "walks"),
    "encoders": ("encoder_relations", "encoder_actions", "encoder_graphs", "encoder_call", "wl"),
    "rows": ("rows", "relabelling", "lifted"),
    "searches": ("search_best_first", "search_astar", "search_beam", "tree_search", "lookahead"),
    "training": ("episode_stats", "episode_stats_carries", "one_process_training"),
}


def environment(**set_):
    return dict(os.environ, OMP_NUM_THREADS="2", **set_)


def cpu_devices(count):
    return environment(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="",
                       XLA_FLAGS=f"--xla_force_host_platform_device_count={count}")


def child(*args, env, timeout=600):
    done = run_python(CASES, *args, env=env, timeout=timeout, capture_output=True, check=False)
    assert done.returncode == 0, f"exit code {done.returncode} of {args}\n{done.stdout}\n{done.stderr[-4000:]}"
    return done.stdout


@pytest.mark.parametrize("group", GROUPS)
def test_shard_map_gives_the_arrays_of_one_device(group):
    out = child(*GROUPS[group], env=cpu_devices(4))
    assert [line.split()[1] for line in out.splitlines() if line.startswith("passed ")] == list(GROUPS[group])


def test_two_processes_train_as_one_device():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        processes = [pool.submit(child, "distributed", str(k), str(port), env=cpu_devices(2), timeout=180)
                     for k in range(2)]
        for process in processes:
            assert "passed distributed" in process.result()


def need_gpu():
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    jax = pytest.importorskip("jax")
    try:
        jax.devices("gpu")
    except RuntimeError:
        pytest.skip("JAX has no GPU here")


def gpu(**set_):
    return environment(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", **set_)


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("group", GROUPS)
def test_shard_map_on_gpus(group, count):
    need_gpu()
    names = [name for name in GROUPS[group] if name != "devices"]
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(visible) < count:
        pytest.skip("fewer than two visible GPUs")
    out = child(*names, env=gpu(MYMYR_TEST_SHARDS=str(count), CUDA_VISIBLE_DEVICES=",".join(visible[:count])))
    assert [line.split()[1] for line in out.splitlines() if line.startswith("passed ")] == names


def test_sharded_loops_compile_for_two_gpus():
    need_gpu()
    # (without the flag XLA's compiler waits for the second GPU that it was told of)
    env = gpu(XLA_FLAGS="--xla_gpu_shard_autotuning=false",
              CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
    assert "passed gpu_compile" in child("gpu_compile", env=env, timeout=300)
