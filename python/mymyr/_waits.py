"""The host waits that mymyr's Python code makes for a CUDA device: announced to the guard of the CUDA backend
(``mymyr.cuda.sync_debug_mode``) before they begin, and the warnings of that guard. In a build without the CUDA backend
nothing is announced.

- :func:`host_wait`: a wait that the caller makes next; :func:`wait_scope`: a call that waits, announced as a whole;
  :class:`read_scope`: a call that waits if it is given device arrays;
- :func:`to_numpy`: a read of an array on the host (``mymyr.rl._ops.host_array`` reads the arguments of a call);
  :func:`to_device`: a torch copy between host and device memory. Every read and copy of mymyr's Python code goes
  through them or follows a ``host_wait``. :func:`as_numpy` and :func:`as_tensor` are their conversions, which copy
  between no memories;
- :func:`passive_waits` and :func:`first_upload`: the waits of a construction or of a first use, which are counted and
  neither reported nor refused;
- :func:`capturing_on`: whether a CUDA graph is being captured, asked of the device that the work goes to.
"""

import contextlib
import os
import pathlib
import sys
import warnings
from typing import Any

import numpy as np

try:
    from mymyr._core import _cuda  # type: ignore[attr-defined, unused-ignore]
except ImportError:
    _cuda = None

__all__ = ["as_numpy", "as_tensor", "capturing_on", "first_upload", "host_wait", "on_device", "passive_waits",
           "read_scope", "to_device", "to_numpy", "wait_scope"]


def host_wait(call: str, why: str, *arrays: Any) -> None:
    """Announces that ``call`` waits for the device next (``why``), if one of ``arrays`` (torch tensors, JAX arrays) is
    on a CUDA device; without ``arrays`` it waits. Several reads that one call makes in a row are one wait."""
    if _cuda is not None and (not arrays or any(on_device(a) for a in arrays)):
        _cuda._host_wait(call, why)


def wait_scope(call: str, why: str) -> contextlib.AbstractContextManager[None]:
    """A ``with`` block of ``call``, which waits for the device (``why``): announced as a whole on entry, before it
    changes anything; the waits in the block are then only counted."""
    return contextlib.nullcontext() if _cuda is None else _cuda._WaitScope(call, why)


class read_scope:
    """A ``with`` block of ``call``, which reads those of ``arrays`` that are on a CUDA device (``why``), if one is: a
    :func:`host_wait` on entry. What the calls in the block announce is then only counted, so that a call that passes
    its arrays on to others is reported once, by its name."""

    def __init__(self, call: str, why: str, *arrays: Any) -> None:
        self._given = call, why
        self._scope = wait_scope(call, why) if any(on_device(a) for a in arrays) else None

    def __enter__(self) -> None:
        if self._scope is not None:
            self._scope.__enter__()
            host_wait(*self._given)

    def __exit__(self, *error: Any) -> None:
        if self._scope is not None:
            self._scope.__exit__(*error)


def passive_waits() -> contextlib.AbstractContextManager[None]:
    """A ``with`` block whose waits are counted and neither reported nor refused: a construction."""
    return contextlib.nullcontext() if _cuda is None else _cuda._PassiveWaits()


def on_device(array: Any) -> bool:
    """Whether ``array`` is a torch tensor or a JAX array (no tracer) on a CUDA device."""
    cuda = getattr(array, "is_cuda", None)
    if cuda is not None:
        return bool(cuda)
    jax = sys.modules.get("jax")
    if jax is None or not isinstance(array, jax.Array) or isinstance(array, jax.core.Tracer):
        return False
    return any(d.platform == "gpu" for d in array.devices())


def as_numpy(array: Any, dtype: Any = None) -> np.ndarray:
    """``np.asarray(array, dtype)``, also of an array that offers only DLPack (which NumPy takes for one object)."""
    if not hasattr(array, "__array__") and hasattr(array, "__dlpack__"):
        array = np.from_dlpack(array)
    return np.asarray(array, dtype)


def as_tensor(value: Any, dtype: Any = None) -> Any:
    """``torch.as_tensor(value, dtype=dtype)``, of a copy if ``value`` is a NumPy array that torch does not take as it
    is: it warns about read-only memory and refuses negative strides. (The uint64 arrays of the native module have C's
    unsigned long long, a type that torch does not know by its name.)"""
    import torch

    if not torch.compiler.is_compiling() and isinstance(value, np.ndarray) and (
            not value.flags.writeable or any(stride < 0 for stride in value.strides)):
        value = value.copy()
    if isinstance(value, np.ndarray) and value.dtype.char == "Q":
        value = value.view(np.uint64)
    return torch.as_tensor(value, dtype=dtype)


def to_numpy(call: str, why: str, array: Any) -> np.ndarray:
    """``array`` (a torch tensor, a JAX array, or what NumPy converts) as a NumPy array. The read of a device array is
    announced as a wait of ``call`` for ``why``."""
    host_wait(call, why, array)
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return as_numpy(array)


def to_device(call: str, what: str, value: Any, device: Any, dtype: Any = None) -> Any:
    """``value`` (a torch tensor, or what torch converts to one) as a tensor on ``device``, of ``dtype`` if given. torch
    waits for the GPU when it copies between it and host memory: such a copy of ``what`` is announced as a wait of
    ``call`` (not under torch.compile, whose trace copies nothing)."""
    import torch

    tensor = value if isinstance(value, torch.Tensor) else as_tensor(value)
    if not torch.compiler.is_compiling() and tensor.numel():
        source, target = tensor.device.type, torch.device(device).type
        if source != target and "cuda" in (source, target):
            host_wait(call, f"{what} in {'device' if source == 'cuda' else 'host'} memory")
    return tensor.to(device=device, dtype=dtype)


def capturing_on(device: Any) -> bool:
    """Whether a CUDA graph capture is underway on the current stream of ``device`` (a torch CUDA device), which need
    not be torch's current device: the work of an environment or an encoder goes to its own device's stream. Without a
    device (None, the CPU) and under torch.compile the current device is asked."""
    import torch

    if (device is None or torch.compiler.is_compiling() or device.type != "cuda" or device.index is None
            or device.index == torch.cuda.current_device()):
        return torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def first_upload(value: Any, device: Any, dtype: Any = None) -> Any:
    """:func:`to_device` for a construction or the first use of an object on a device: the wait is only counted."""
    with passive_waits():
        return to_device("a first use on a device", "its tables", value, device, dtype)


def _prefixes() -> tuple[str, ...]:
    """The directories of the frames that a warning passes over: mymyr's and those of the frameworks that call it. Each
    ends with the separator, so that it is not a prefix of its neighbours (``torch`` of ``torch_geometric``)."""
    paths = [pathlib.Path(__file__).parent]
    for name in ("torch", "jax"):
        file = getattr(sys.modules.get(name), "__file__", None)
        if file is not None:
            paths.append(pathlib.Path(file).parent)
    return tuple(f"{p}{os.sep}" for p in paths)


def _warn(message: str) -> None:
    """The backend's report of a wait in the mode 'warn': a RuntimeWarning at the line that called mymyr."""
    warnings.warn(message, RuntimeWarning, skip_file_prefixes=_prefixes())
