"""Steps along a path of actions: what ``step_path`` of the environments returns, and the checks of its arguments."""

import numbers
from typing import Any, NamedTuple

import numpy as np

from mymyr._waits import on_device
from mymyr.rl._ops import host_array

__all__ = ["PathStep"]


class PathStep(NamedTuple):
    """What ``step_path`` of the environments returns: each row's steps along its path, summed up. Every field has a row
    per environment, in the environments' framework and on their device.

    Row i makes at most ``min(length[i], T)`` steps and stops after the step that ends its episode or got an
    inapplicable action. ``terminated``, ``truncated``, ``goal``, ``invalid``, ``final_states`` and the episode's record
    (``outcome``, ``final_task_ids``, ``final_steps``, ``final_return``, ``final_cost``) are those of the last step that
    the row made, as that step returns them. A row that makes no step reports False, ``outcome`` 0, its current state and
    the record of its running episode. An episode ends at most once along a path, so ``EpisodeStats.update`` takes a
    PathStep as it takes the result of a step.
    """

    reward: Any  #: float32: the sum of gamma^k times the reward of step k (k = 0, 1, ...)
    steps: Any  #: int32: the steps made; gamma^steps is the factor of a value of the state reached
    terminated: Any  #: bool
    truncated: Any  #: bool
    goal: Any  #: bool: the reached state is a goal
    invalid: Any  #: bool: the last step got an inapplicable action, and the rest of the path was not played
    final_states: Any  #: state rows: the reached states before any autoreset (None without final=True)
    cost: Any  #: float32: the sum of the steps' costs, not discounted (None without costs=True)
    outcome: Any  #: uint8: how the path ended the episode (:class:`mymyr.rl.Outcome`), 0: not
    final_task_ids: Any  #: int32: the instance of the episode, before the autoreset
    final_steps: Any  #: int32: the episode's steps, before the autoreset
    final_return: Any  #: float32: the sum of the episode's rewards (not discounted), before the autoreset
    final_cost: Any  #: float32: the sum of the episode's step costs, before the autoreset (None without costs=True)
    batch: Any = None  #: CpuEnvPool: the observations after the paths, a PoolBatch (None elsewhere)


def check_gamma(call: str, gamma: Any) -> float:
    """``gamma`` as a float; TypeError for another value than a Python or NumPy number. A tensor or a JAX array is
    none: reading it would wait for its device, and a traced value has no number yet."""
    if isinstance(gamma, numbers.Real) or (isinstance(gamma, np.ndarray) and gamma.ndim == 0
                                           and gamma.dtype.kind in "iuf"):
        return float(gamma)
    raise TypeError(f"mymyr: {call}: gamma must be a number that is static under jit and torch.compile, not "
                    f"{type(gamma).__name__}")


def factor(gamma: float, k: int) -> float:
    """gamma^k rounded to float32, the factor of the reward of step k on every backend."""
    return float(np.float32(gamma**k))


def _integers(dtype: Any) -> bool:
    kind = getattr(dtype, "kind", None)  # NumPy's and JAX's dtypes
    if kind is not None:
        return kind in "iu"
    return not (dtype.is_floating_point or dtype.is_complex or str(dtype) == "torch.bool")  # torch's


def path_length(call: str, n: int, labels: bool, schema: Any, binding: Any, index: Any, length: Any) -> int:
    """The length T of the paths of ``n`` environments, whose actions are labels (``labels``: ``schema`` [n, T] and
    ``binding`` [n, T, L]) or successor indices (``index`` [n, T]), with ``length`` [n]: ValueError for a missing array
    or another shape, TypeError for other values than integers."""
    given = {"schema": schema, "binding": binding} if labels else {"index": index}
    given["length"] = length
    for name, array in given.items():
        if array is None:
            mode = "labels" if labels else "successor indices"
            raise ValueError(f"mymyr: {call}: the actions of these environments are {mode}, so '{name}' is needed")
        if not _integers(array.dtype):
            raise TypeError(f"mymyr: {call}: '{name}' must have integers, not {array.dtype}")
    if tuple(length.shape) != (n,):
        raise ValueError(f"mymyr: {call}: 'length' must have shape [{n}], not {list(length.shape)}")
    name, actions = ("schema", schema) if labels else ("index", index)
    if actions.ndim != 2 or actions.shape[0] != n:
        raise ValueError(f"mymyr: {call}: '{name}' must have shape [{n}, T], not {list(actions.shape)}")
    T = int(actions.shape[1])
    if labels and (binding.ndim != 3 or tuple(binding.shape[:2]) != (n, T)):
        raise ValueError(f"mymyr: {call}: 'binding' must have shape [{n}, {T}, L], not {list(binding.shape)}")
    return T


def pool_paths(rows: int, index: Any, length: Any, gamma: Any, num_envs: int,
               inputs: Any) -> tuple[np.ndarray, np.ndarray, float]:
    """``index`` [rows, T] and ``length`` [rows] of ``CpuEnvPool.step_path`` as contiguous int64 NumPy arrays and
    ``gamma`` as a float, after a check of them and of its providers ``inputs``."""
    call = "CpuEnvPool.step_path"
    gamma = check_gamma(call, gamma)
    if inputs is not None and inputs.num_envs != num_envs:
        raise ValueError(f"mymyr: {call}: 'inputs' keeps {inputs.num_envs} environments, the pool has {num_envs}")
    if on_device(index) or on_device(length):
        raise TypeError(f"mymyr: {call}: 'index' and 'length' must be host arrays")
    index = None if index is None else host_array(index, "index")
    length = None if length is None else host_array(length, "length")
    path_length(call, rows, False, None, None, index, length)
    return np.ascontiguousarray(index, np.int64), np.ascontiguousarray(length, np.int64), gamma
