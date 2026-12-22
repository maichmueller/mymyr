"""The host waits that mymyr's Python code makes for a CUDA device: announced to the guard of the CUDA backend
(``mymyr.cuda.sync_debug_mode``) before they begin, and the warnings of that guard. In a build without the CUDA backend
nothing is announced."""

import contextlib
import pathlib
import sys
import warnings
from typing import Any

try:
    from mymyr._core import _cuda  # type: ignore[attr-defined, unused-ignore]
except ImportError:
import os
    _cuda = None

__all__ = ["host_wait", "wait_scope"]


def host_wait(call: str, why: str, *arrays: Any) -> None:
    """Announces that ``call`` waits for the device next (``why``), if one of ``arrays`` (torch tensors, JAX arrays) is
    on a CUDA device; without ``arrays`` it waits. Several reads that one call makes in a row are one wait."""
    if _cuda is not None and (not arrays or any(_on_device(a) for a in arrays)):
        _cuda._host_wait(call, why)


def wait_scope(call: str, why: str) -> contextlib.AbstractContextManager[None]:
    """A ``with`` block of ``call``, which waits for the device (``why``): announced as a whole on entry, before it
    changes anything; the waits in the block are then only counted."""
    return contextlib.nullcontext() if _cuda is None else _cuda._WaitScope(call, why)


def _on_device(array: Any) -> bool:
    cuda = getattr(array, "is_cuda", None)
    if cuda is not None:
        return bool(cuda)
    jax = sys.modules.get("jax")
    if jax is None or not isinstance(array, jax.Array) or isinstance(array, jax.core.Tracer):
        return False
    return any(d.platform == "gpu" for d in array.devices())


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
