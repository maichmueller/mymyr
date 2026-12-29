"""The CUDA backend: device contexts, device task uploads, device arenas, DLPack for
device memory, the device BrFS, the device path of ``rl.expand`` / ``rl.expand_into``, device IW, heuristics and
searches, and device state spaces.

Only in CUDA builds of mymyr (``CMAKE_ARGS="-DMYMYR_CUDA=ON"``); importing this module otherwise raises ImportError.

- :class:`Context`: a user-owned device context (device, its own stream-ordered memory pool capped by ``max_bytes``,
  a compute stream and a copy stream). No global state: device tasks and arrays keep their context alive.
- :class:`DeviceTask`: ``task.device_arrays()`` (version 2) uploaded once; shareable across streams and threads.
  ``arrays(framework)`` exposes the uploaded arrays zero-copy; ``download()`` is the round-trip check;
  ``validate``, ``applicable``, ``apply`` and ``goal`` are smoke-test kernels.
- :class:`StateArena`: an append-only device array of state rows with a pinned host mirror kept in sync by tail
  copies on the copy stream.
- :func:`to_memory`: a copy of a CPU array in device, managed or pinned-host memory.
- :func:`brfs`: the layer-synchronous device BrFS. Its ids equal the CPU BrFS's deterministic ids
  (``mymyr.search.brfs`` at any thread count; ``fingerprint=True`` hashes them), whatever the chunk size; the result's
  ``state_words()`` / ``nodes()`` are the state space on the device, ``stats`` the per-phase device times.
- ``mymyr.rl.expand`` / ``mymyr.rl.expand_into`` take CUDA device arrays (torch CUDA tensors, JAX GPU arrays,
  DLArrays): the expansion runs on the device, byte-equal to the CPU's, and the outputs (a :class:`DeviceExpansion`,
  or the caller's device destinations) are device arrays in the input's framework. ``stream=`` picks the stream (None:
  the context's), ``ctx=`` the context (None: the task's default context on the input's device). Host inputs take the
  CPU path unchanged. ``expand_into(..., status=, stream=)`` leaves the total, the overflow and the validation on the
  device and does not wait for it; it runs on ``stream`` (required with ``status``), the stream that reads its outputs.
- :func:`liw`: landmark-restricted IW (LIW(1), and LIW(2) with ``max_width=2``) from each start, with a shared graph
  or one per search and the CPU's grouping options; search i equals ``mymyr.search.liw``. ``rollouts(...,
  landmarks=...)`` runs randomized LIW.
- :func:`multi_iw`, :func:`rollouts`, :func:`batched_iw1`: many IW searches at once on the device. Search i of
  ``multi_iw`` equals ``mymyr.search.iw`` from ``starts[i]`` (status, plan, goal state, per-pass counts) whatever the
  group and chunk sizes (exact batch novelty); ``rollouts`` are the CPU's randomized rollouts of the same seeds,
  reached atoms included; ``batched_iw1`` runs optimized IW(1) from host states or from CUDA word arrays read in
  place. All return an :class:`IwBatch`. A search that reaches a pass whose novelty table exceeds ``table_bytes``
  (or what the context can still allocate) reports ``FAILED`` with the reason in ``IwBatch.message``; when no search
  can run its width-1 pass within ``table_bytes``, the call raises ValueError (``unfit_tables="fail"``: the searches
  fail there instead). Over a TaskSuite (``multi_iw``, ``batched_iw1``, ``liw``) a domain whose width-1 table does
  not fit fails its searches, and the call raises only when no domain fits.
  Goals may be ground conjunctions of fluent/derived literals and numeric constraints, one per start; rollouts share
  one conjunction across their seeds. Callable goals and any-of alternatives within one search require CPU search.
- :func:`astar`, :func:`gbfs`: A* and GBFS with batched expansion and batched grounded heuristics on the device (a
  :class:`DeviceSearchResult`: with 'max', 'h2', 'lmcut' or 'blind' the plan cost of ``mymyr.search.astar``), also
  weighted (``weight=``) and under a cost bound (``cost_bound=``).
- :func:`anytime_astar`: ``mymyr.search.anytime_astar``'s schedule of weighted A* on the device (a
  :class:`DeviceAnytimeResult`).
- :func:`ehc`: ``mymyr.search.ehc`` with its lookaheads expanded and evaluated in batches on the device, with the same
  plan and counts (a :class:`DeviceEhcResult`).
  Heuristic values of state rows on the device are :class:`mymyr.rl.RowHeuristic`'s.
- :func:`state_space`, :func:`state_spaces`, :func:`generate_state_space`, :func:`generate_state_spaces`:
  ``mymyr.datasets``' state spaces generated on the device, for one task or for every instance of a
  ``mymyr.rl.TaskTable`` in one pipeline (waves bound the device memory). A :class:`DeviceStateSpace` holds the
  arrays of ``mymyr.datasets.StateSpace`` (the same ids, transitions, reverse CSR, goal distances, flags) in device
  memory: ``arrays(framework)`` exports them zero-copy, ``to_host()`` is the ``StateSpace``, and
  ``mymyr.datasets.StateSpaceSampler`` samples it. ``mymyr.datasets.state_space(task, device=0)`` dispatches here.
  ``multi_iw``, ``liw`` and ``batched_iw1`` take a TaskTable with ``task_ids`` (search i on instance
  ``task_ids[i]``).
- Over a ``mymyr.rl.TaskSuite`` (several domains, global task ids) ``multi_iw``, ``liw`` and ``batched_iw1`` run each
  domain's searches on its table and return a :class:`SuiteIwBatch` (an IwBatch per domain, indexed in search order),
  and ``state_spaces`` / ``generate_state_spaces`` each domain's instances in one pipeline, in global order.
- :func:`sync_debug_mode`: warns of the host waits of mymyr's calls in this thread, or refuses them (the calls that the
  documentation says do not wait then prove it); :func:`sync_count` counts them.

Arrays cross the boundary through DLPack without copies, in both directions, with the array API's stream semantics:
device outputs are produced on the operation's stream (``stream=None``: the context's stream; an int is a
``cudaStream_t``, 1 / 2 the legacy / per-thread default stream; ``torch.cuda.Stream`` objects are accepted), and a
consumer's ``__dlpack__(stream=s)`` makes ``s`` wait for them; device inputs are imported with
``__dlpack__(stream=<the operation's stream>)`` and read in place.

Operations of the host alone (``rl.decode``, ``Task.encode``, ...) read pinned-host and managed CUDA memory in place and
reject device memory with a TypeError.
"""

import contextlib
import functools
import warnings
from collections.abc import Iterator
from typing import Any, Literal

from mymyr import _suite
from mymyr._core import Task, TaskHandle
from mymyr._core._rl import TaskSuite, TaskTable

try:
    # CPU builds have no mymyr._core._cuda, nor its stub
    from mymyr._core import _cuda as _impl  # type: ignore[attr-defined, unused-ignore]
except ImportError as e:  # pragma: no cover - depends on the build
    raise ImportError(
        "mymyr.cuda: this mymyr was built without the CUDA backend (rebuild with CMAKE_ARGS=\"-DMYMYR_CUDA=ON "
        "-DCMAKE_CUDA_COMPILER=/path/to/nvcc\", CUDA 13.4 or newer)"
    ) from e

Context = _impl.Context
DeviceTask = _impl.DeviceTask
StateArena = _impl.StateArena
BrfsResult = _impl.BrfsResult
DeviceExpansion = _impl.DeviceExpansion
DevicePaddedExpansion = _impl.DevicePaddedExpansion
brfs = _impl.brfs
to_memory = _impl.to_memory
available = _impl.available
device_count = _impl.device_count
IwBatch = _impl.IwBatch
SuiteIwBatch = _suite.SuiteIwBatch
rollouts = _impl.rollouts
DeviceSearchResult = _impl.DeviceSearchResult
DeviceAnytimeResult = _impl.DeviceAnytimeResult
DeviceEhcResult = _impl.DeviceEhcResult
astar = _impl.astar
anytime_astar = _impl.anytime_astar
ehc = _impl.ehc
gbfs = _impl.gbfs
DeviceStateSpace = _impl.DeviceStateSpace
DeviceGenerationResult = _impl.DeviceGenerationResult
generate_state_space = _impl.generate_state_space
state_space = _impl.state_space
sync_count = _impl.sync_count

Tasks = TaskSuite | TaskTable | Task | TaskHandle


# Over a TaskSuite the five below split by domain (mymyr._suite); a table or a task goes straight to the binding,
# whose signature and docstring they carry.
@functools.wraps(_impl.multi_iw)
def multi_iw(task: Tasks, starts: Any, **kwargs: Any) -> IwBatch | SuiteIwBatch:
    return _suite.multi_iw(_impl.multi_iw, task, starts, **kwargs)


@functools.wraps(_impl.liw)
def liw(task: Tasks, starts: Any, **kwargs: Any) -> IwBatch | SuiteIwBatch:
    return _suite.liw(_impl.liw, task, starts, **kwargs)


@functools.wraps(_impl.batched_iw1)
def batched_iw1(task: Tasks, starts: Any, **kwargs: Any) -> IwBatch | SuiteIwBatch:
    return _suite.batched_iw1(_impl.batched_iw1, task, starts, **kwargs)


@functools.wraps(_impl.state_spaces)
def state_spaces(table: Tasks, **kwargs: Any) -> list[DeviceStateSpace | None]:
    return _suite.state_spaces(_impl.state_spaces, table, **kwargs)


@functools.wraps(_impl.generate_state_spaces)
def generate_state_spaces(table: Tasks, **kwargs: Any) -> list[DeviceGenerationResult]:
    return _suite.generate_state_spaces(_impl.generate_state_spaces, table, **kwargs)


_SYNC_MODES = ("default", "warn", "error")


@contextlib.contextmanager
def sync_debug_mode(mode: Literal["default", "warn", "error"], *, torch: bool = False) -> Iterator[None]:
    """What mymyr does before it makes this thread wait for a device, in a ``with`` block.

    - ``"error"``: raises ``RuntimeError("mymyr: <call> waits for the device (<reason>)")`` instead of waiting. The
      refused call can be repeated: a call that always waits has done nothing, and one that finds out on the way has
      changed none of its objects (its outputs are undefined).
    - ``"warn"``: a ``RuntimeWarning`` at the line that called mymyr, then the wait (Python shows it once per line).
    - ``"default"``: waits.

    The mode is the calling thread's; the threads that a call starts (``threads=``) take it over, other threads keep
    theirs. Blocks nest. :func:`sync_count` counts in every mode. The construction and destruction of a
    :class:`Context`, a table, an encoder or a ``BatchedEnv`` is counted, never reported or
    refused, and so is the first use of a table or an encoder on a device, which uploads it. What is built from arrays
    that are on a device (``encoding.hgraph(batch)``, ``datasets.StateSpaceSampler(space)``, a ``DeviceCollator`` over
    capacity batches with ``device_graphs``) reads them, and is reported and refused like any call that waits.

    ``torch=True`` also sets torch's mode for its own waits (``tensor.item()``, ``tensor.cpu()``, ...:
    ``torch.cuda.set_sync_debug_mode``), which is one mode for the whole process, and restores it; without a visible
    device there is no such mode, and torch is left as it is. JAX's own waits (``block_until_ready``,
    ``np.asarray(array)``) are not seen. See docs/cuda.md, "Host waits"."""
    if mode not in _SYNC_MODES:
        raise ValueError(f"mymyr: sync_debug_mode: mode must be 'default', 'warn' or 'error', not {mode!r}")
    torch_previous = _set_torch_mode(_SYNC_MODES.index(mode)) if torch and _torch_sees_a_device() else None
    previous = _impl._sync_mode()
    try:
        _impl._set_sync_mode(_SYNC_MODES.index(mode))
        yield
    finally:
        _impl._set_sync_mode(previous)
        if torch_previous is not None:
            _set_torch_mode(torch_previous)


def _torch_sees_a_device() -> bool:
    import torch

    return torch.cuda.is_available()


def _set_torch_mode(mode: int) -> int:
    """Sets torch's mode for its own waits; returns the one before."""
    import torch

    previous = torch.cuda.get_sync_debug_mode()
    with warnings.catch_warnings():
        # torch announces a prototype whenever a mode other than its default is set
        warnings.filterwarnings("ignore", message="Synchronization debug mode is a prototype", category=UserWarning)
        torch.cuda.set_sync_debug_mode(mode)
    return previous


__all__ = [
    "BrfsResult",
    "Context",
    "DeviceAnytimeResult",
    "DeviceEhcResult",
    "DeviceExpansion",
    "DeviceGenerationResult",
    "DevicePaddedExpansion",
    "DeviceSearchResult",
    "DeviceStateSpace",
    "DeviceTask",
    "IwBatch",
    "StateArena",
    "SuiteIwBatch",
    "anytime_astar",
    "astar",
    "available",
    "batched_iw1",
    "brfs",
    "device_count",
    "ehc",
    "gbfs",
    "generate_state_space",
    "generate_state_spaces",
    "liw",
    "multi_iw",
    "rollouts",
    "state_space",
    "state_spaces",
    "sync_count",
    "sync_debug_mode",
    "to_memory",
]
