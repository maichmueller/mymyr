"""The rows of an expansion that the action entities of an encoding stand for, in any array framework."""

from typing import Any, NamedTuple, Optional

import numpy as np

from mymyr._waits import as_tensor
from mymyr.rl._ops import host_array

__all__ = ["ActionRows"]


class ActionRows(NamedTuple):
    """The expansion rows that the action entities of an encoded observation (``Observation.actions``,
    ``StepResult.actions``) or of a batch of ``encode(actions=True)`` (``batch.action_rows``) stand for: the
    successors of the N states, as ``mymyr.rl.expand`` lists them with the environment's (or the call's)
    ``witness_pruning``, labels only, as arrays of the batch's framework (NumPy, torch or JAX) on its device.

    The successors of state ``i`` are the rows ``[offsets[i], offsets[i + 1])``; ``mymyr.encoding.action_rows(obs,
    actions, entities)`` gives the row of an action entity. ``succ_hash[row]`` is the hash of the successor the action
    reaches (``State.hash()``, as ``mymyr.hash_rows`` gives it: a uint64, an int64 bit pattern in torch, uint32 halves
    ``[M, 2]`` in JAX, low half first), ``noop[row]`` whether that successor equals its state; an environment gives
    both, ``encode(actions=True)`` leaves out what it did not compute (None). With ``obs_drop_noops`` (or
    ``drop_noops``) the no-op rows are dropped (unless every successor of the state is one) and ``index[row]`` is the
    row's position in the environment's full successor order, the action it takes (None without the drop: the position
    is ``row - offsets[parent[row]]``).

    Of probabilistic tasks the rows are the actions and hold their labels alone, as chance decides the state that an
    action leads to: ``succ_hash`` and ``noop`` are None, and dropping no-op rows is refused.

    ``offsets`` has N + 1 entries (N the states; over a suite the entries past the graphs of a domain batch of an
    environment repeat its total), on the CPU and on a device alike. With capacities (``obs_capacities``,
    ``capacities``) the row arrays have, on the CPU and on a device alike, the rows that the most actions of the batch
    can stand for (``entities`` action entities, or for actions without nodes as many as ``args`` has arguments for,
    times the largest number of schemas that share an action relation), every array zero past ``offsets[-1]``;
    ``status`` bit 0 reports more kept rows than that or more successors before the drop than the capacity
    ``successors`` (default: the same rows), bit 1 an invalid row (a device's and JAX's; the host raises), and the
    batch's overflow flags report them too. A batch whose expansion overflowed is all zero and so are its sizes
    (the encoding did not run); the rows and ``offsets`` are then unspecified (``offsets[-1]`` is at least the kept
    rows). Without capacities the arrays have exactly the rows and ``status`` is 0. Over a suite of several domains an
    environment's ``actions`` is a tuple of these, one per domain batch.
    """

    parent: Any  # int32 [M]: the observed state (row of the observation) of each successor
    schema: Any  # int32 [M]
    binding: Any  # int32 [M, label_width]: the action's objects (-1 padding)
    offsets: Any  # int32 [N + 1]
    succ_hash: Any = None  # [M]: uint64 (torch: int64; JAX: uint32 [M, 2])
    noop: Any = None  # bool [M]
    index: Any = None  # int32 [M] when no-op rows were dropped, else None
    status: Any = None  # int32 [1]


def _in(framework: str, array: np.ndarray) -> Any:
    """``array`` (owned here) in ``framework``, in host memory."""
    if framework == "torch":
        return as_tensor(array.view(np.int64) if array.dtype == np.uint64 else array)
    if framework == "jax":
        import jax

        halves = array.view(np.uint32).reshape(-1, 2) if array.dtype == np.uint64 else array
        return jax.device_put(halves, jax.local_devices(backend="cpu")[0])
    return array


def host_rows(expansion: Any, framework: str, drop: bool, rows: Optional[int] = None, status: int = 0) -> ActionRows:
    """The labels of an ``Expansion`` in host memory in arrays of their own (they do not keep its successor rows);
    ``rows`` pads (or cuts) the row arrays to that many rows, zero past its own."""

    def take(name: str) -> Any:
        array = getattr(expansion, name)
        if array is None:
            return None
        array = np.array(host_array(array, f"actions.{name}"))
        if name == "succ_hash":  # signed in torch, halves in JAX
            array = np.ascontiguousarray(array).view(np.uint64).reshape(-1)
        if rows is not None and name != "offsets":
            out = np.zeros((rows, *array.shape[1:]), array.dtype)
            out[: len(array)] = array[:rows]
            array = out
        return _in(framework, array)

    return ActionRows(take("parent"), take("schema"), take("binding"), take("offsets"), take("succ_hash"), take("noop"),
                      take("index") if drop else None, _in(framework, np.full(1, status, np.int32)))
