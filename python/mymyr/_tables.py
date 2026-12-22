"""The host arrays of an immutable object (a table, a suite, a sampler) on a CUDA device, for torch code that reads them
at device indices: uploaded by the first use on a device, which waits, and read from then on without a wait."""

import threading
import weakref
from collections.abc import Callable
from typing import Any

from mymyr._waits import first_upload

__all__ = ["device_tables"]

_uploaded: "weakref.WeakKeyDictionary[Any, dict[tuple, tuple]]" = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def device_tables(source: Any, call: str, make: Callable[[], tuple], like: Any) -> tuple:
    """The arrays ``make()`` of ``source`` (NumPy arrays or CPU tensors; the ones that ``call`` reads) as tensors on the
    device of the torch tensor ``like``. A CUDA device keeps them while ``source`` lives, for the streams of all
    threads. A CUDA graph capture reads tables that an earlier call has uploaded, and its replays need ``source``; the
    first use in a capture raises ValueError. In a trace of torch.compile or of fake tensors the arrays are constants."""
    import torch

    device = like.device
    if device.type != "cuda" or torch.compiler.is_compiling() or hasattr(like, "fake_mode"):  # (a FakeTensor)
        return tuple(torch.as_tensor(a, device=device) for a in make())
    key = (call, device)
    with _lock:
        tables = _uploaded.setdefault(source, {}).get(key)
    if tables is None:
        if torch.cuda.is_current_stream_capturing():
            raise ValueError(f"mymyr: {call}: the first call on a device uploads tables: make one before the CUDA "
                             "graph capture")
        tables = tuple(first_upload(a, device) for a in make())
        with _lock:
            tables = _uploaded.setdefault(source, {}).setdefault(key, tables)
    stream = torch.cuda.current_stream(device)
    for t in tables:
        t.record_stream(stream)  # freed after the work that reads them, whichever stream it is on
    return tables
