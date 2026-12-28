"""Actions given as labels (``actions="label"``): the refusals that the environments share, and the checks of the
labels of the CPU pool."""

from typing import Any

import numpy as np

from mymyr._waits import on_device
from mymyr.rl._ops import host_array

NEEDS_LABELS = "mymyr: label mode requires action=(schema, binding); the random policy is unavailable"
NEEDS_LABEL_MODE = "mymyr: label actions require actions='label'"
NO_RANDOM_POLICY = "mymyr: label mode has no random policy"
NARROW_BINDING = "mymyr: env: label binding stride is below the suite's largest schema arity"


def is_label_pair(action: Any) -> bool:
    """Whether ``action`` is a label (a tuple of two arrays) and not a sequence of successor indices."""
    return (isinstance(action, tuple) and len(action) == 2
            and all(getattr(x, "ndim", 0) > 0 or isinstance(x, (list, tuple)) for x in action))


def int32_labels(array: Any, name: str) -> np.ndarray:
    """The host integer array ``name`` as a contiguous int32 array; a value outside int32 becomes -1, which names no
    schema and no object."""
    if on_device(array):
        raise TypeError(f"mymyr: '{name}' must be a host array (the pool runs on the CPU)")
    a = host_array(array, name)
    if a.dtype.kind not in "iu" and a.size:
        raise TypeError(f"mymyr: '{name}' must hold integers, not {a.dtype}")
    if a.dtype != np.int32:
        out = a.astype(np.int32)
        out[(a < -(2**31)) | (a >= 2**31)] = -1  # (marked afterwards: an unsigned dtype has no -1)
        a = out
    return np.ascontiguousarray(a, np.int32)


def pool_labels(action: Any, n: int, label_width: int) -> tuple[np.ndarray, np.ndarray]:
    """The label of a step of ``n`` environments of a pool: int32 ``schema`` [n] and ``binding`` [n, L] with L at least
    ``label_width``."""
    if not isinstance(action, tuple) or len(action) != 2:
        raise ValueError(NEEDS_LABELS)
    schema, binding = int32_labels(action[0], "schema"), int32_labels(action[1], "binding")
    if schema.shape != (n,):
        raise ValueError(f"mymyr: 'schema' must have shape [{n}], not {list(schema.shape)}")
    if binding.ndim != 2 or binding.shape[0] != n:
        raise ValueError(f"mymyr: 'binding' must have shape [{n}, L], not {list(binding.shape)}")
    if binding.shape[1] < label_width:
        raise ValueError(NARROW_BINDING)
    return schema, binding
