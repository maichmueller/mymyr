"""Heuristics of state rows: :class:`RowHeuristic` (use it through :mod:`mymyr.rl`)."""

import threading
import weakref
from collections.abc import Iterable
from typing import Any, NamedTuple, Optional

import numpy as np

from mymyr._core import _rl_rows
from mymyr._core._datasets import KnowledgeBase
from mymyr._core._search import Status
from mymyr._core._rl import ThreadPool

from ._rows import TableLike, _framework_of, _goal_pair, _in_jax, num_unsatisfied_goals, row_status

__all__ = ["HeuristicValues", "RowHeuristic"]

_RELAXATION = ("max", "add", "ff", "set_additive", "h2", "lmcut")
_COUNTING = ("blind", "goal_count")


class HeuristicValues(NamedTuple):
    """The values of a batch of rows and why a row has none.

    ``value`` is float32 [N], in the framework of the rows: NaN for a row without a value and +inf for a dead end of
    the relaxation (the perfect heuristic: a state from which no goal is reachable). ``status`` is uint8 [N]: 0 for a
    row with a value or a dead end, else the bits of :func:`mymyr.rl.row_status` and 64 for a state or goal outside the
    relaxed grounding of its instance, or for the perfect heuristic a state that its instance's state space does not
    hold and an instance without a space."""

    value: Any
    status: Any


class RowHeuristic:
    """A heuristic over the rows of a table or suite, many instances at once.

    ``kind`` is ``"max"``, ``"add"``, ``"ff"``, ``"set_additive"``, ``"h2"`` or ``"lmcut"``, the delete-relaxation
    heuristics of :class:`mymyr.search.Heuristic` with their values, or ``"goal_count"``
    (:func:`mymyr.rl.num_unsatisfied_goals` as float) or ``"blind"`` (0). ``"lmcount"``, the landmark count, depends on
    the path to a state and raises ValueError here. ``costs`` is ``"auto"``, ``"unit"`` or ``"real"`` as there.
    :meth:`RowHeuristic.perfect` makes the heuristic of goal distances in state spaces.

    Row i is valued under the goal of instance ``task_ids[i]`` (a source of one instance needs no ids), or under goal
    masks given to the call. LM-cut breaks ties by the order of the goal's atoms: under the instances' own goals a row
    has the value of :class:`mymyr.search.Heuristic`, under goal masks that of the same goal listed with its atoms in
    ascending order, so ``goals=`` can give another ``"lmcut"`` value for an instance's own goal. A row with task id -1
    is padding. The grounding of every instance happens here, in
    parallel on ``pool`` (a :class:`mymyr.rl.ThreadPool`, which the calls use too; None: the calling thread), and
    raises ValueError for an instance beyond ``max_operators`` relaxed operators (default 5 000 000) and for costs or
    kinds that the relaxation cannot count; the message names the instance. ``max_scratch_bytes`` bounds the global
    memory that a call on a device uses.

    A call takes the rows of ``states`` as :func:`mymyr.rl.is_goal` does: NumPy arrays, States, torch tensors on the
    CPU and on CUDA, JAX arrays on the CPU and on a GPU, and traced torch and JAX calls (``torch.compile``, ``vmap``,
    ``jax.jit``, ``lax.scan``). Rows on a CUDA device are valued there with the host's values: the first call uploads
    the groundings and waits, later calls wait for nothing and capture into CUDA graphs and XLA's command buffers.
    Where an invalid row raises ValueError in host memory, on a device and in a trace its value is NaN and its status
    says why. An object may be called from several threads at once. ``counters`` tells what was grounded.

    An object pickles by its arguments without ``pool``: unpickling grounds again, on the calling thread."""

    def __init__(self, table: TableLike, kind: str = "ff", *, costs: str = "auto", pool: Optional[ThreadPool] = None,
                 max_operators: Optional[int] = None, max_scratch_bytes: int = 512 << 20) -> None:
        if kind == "lmcount":
            raise ValueError("mymyr: RowHeuristic: the landmark count depends on the path to a state, so rows have no "
                             "value of it; use mymyr.search.Heuristic")
        if kind == "perfect":
            raise ValueError("mymyr: RowHeuristic: the perfect heuristic needs state spaces; make it with "
                             "RowHeuristic.perfect(table, spaces)")
        if kind not in _RELAXATION + _COUNTING:
            raise ValueError(f"mymyr: RowHeuristic: unknown heuristic {kind!r} (one of "
                             f"{', '.join(_RELAXATION + _COUNTING)})")
        self._table, self._kind = table, kind
        self._options = {"costs": costs, "max_operators": max_operators, "max_scratch_bytes": max_scratch_bytes}
        self._native = None
        if kind in _RELAXATION:
            self._native = _rl_rows.RowHeuristic(table, kind, costs=costs, max_operators=max_operators,
                                                 max_scratch_bytes=max_scratch_bytes, pool=pool)
        elif costs not in ("auto", "unit", "real"):
            raise ValueError("mymyr: RowHeuristic: costs must be 'auto', 'unit' or 'real'")
        self._init_registrations()

    def _init_registrations(self) -> None:
        self._registrations: dict[str, Any] = {}
        self._lock = threading.Lock()
        weakref.finalize(self, _release, self._registrations)

    @classmethod
    def perfect(cls, table: TableLike, spaces: Any, *, costs: str = "auto",
                pool: Optional[ThreadPool] = None) -> "RowHeuristic":
        """The perfect heuristic: the value of a row is the goal distance of its state in the state space of its
        instance, that of :meth:`mymyr.search.Heuristic.perfect` in float32 (+inf: no goal is reachable from it).

        ``spaces`` holds one :class:`mymyr.datasets.StateSpace` or :class:`mymyr.cuda.DeviceStateSpace` per instance of
        ``table``, or None for an instance without one, whose rows then get NaN and status 64. A single space serves a
        table of one instance; a :class:`mymyr.datasets.KnowledgeBase` gives every instance the space it has of its
        task. The results of :func:`mymyr.datasets.generate_many` (and of :func:`mymyr.cuda.generate_state_spaces`) are
        taken too: a generation that ran out of states or time raises ValueError, an unsolvable one that left no space
        counts as None. A space must be of its instance's task, or of an equal task with the same atom encoding, and
        the message of the ValueError names the instances whose spaces are not. An instance whose initial state cannot
        reach a goal has a space only if it was generated with ``remove_if_unsolvable=False``; the states of a space
        from which no goal is reachable are in it either way. A state that is not in the space gets NaN and status 64.

        ``costs`` chooses the distances: ``"real"`` the cost distances, ``"unit"`` the numbers of actions, ``"auto"``
        (default) the former unless a space has unit costs. The distances are those to the goals of the instances'
        tasks, so a call takes no goal masks. The object is called like the other heuristics, on every framework and
        device; the first use on a CUDA device builds a hash table over the rows of the spaces there (device spaces are
        not copied through the host). Rows in host memory read host copies of device spaces, downloaded once."""
        if costs not in ("auto", "unit", "real"):
            raise ValueError("mymyr: RowHeuristic: costs must be 'auto', 'unit' or 'real'")
        spaces = _spaces_of(spaces)
        self = cls.__new__(cls)
        self._table, self._kind = table, "perfect"
        self._options = {"costs": costs}
        self._native = _rl_rows.RowHeuristic.perfect(table, spaces, costs=costs, pool=pool)
        self._spaces = spaces
        self._init_registrations()
        return self

    @property
    def kind(self) -> str:
        """The heuristic's name."""
        return self._kind

    @property
    def table(self) -> TableLike:
        """The table or suite whose rows it values."""
        return self._table

    @property
    def counters(self) -> dict[str, float]:
        """What the grounding built, summed over the instances: ``instances``, ``propositions``, ``operators``,
        ``ground_actions``, ``grounding_seconds``, and what the first use on a CUDA device made: ``launch_classes``
        and ``device_bytes``, the bytes of its tables on all devices (all but ``instances`` 0 for ``goal_count`` and
        ``blind``)."""
        n = self._native
        return {
            "instances": _rl_rows.row_info(self._table).instances,
            "propositions": 0 if n is None else n.propositions,
            "operators": 0 if n is None else n.operators,
            "ground_actions": 0 if n is None else n.ground_actions,
            "grounding_seconds": 0.0 if n is None else n.grounding_seconds,
            "launch_classes": 0 if n is None else n.launch_classes,
            "device_bytes": 0 if n is None else n.device_bytes,
        }

    def __reduce__(self) -> Any:
        if self._kind == "perfect":
            spaces = self._spaces
            if isinstance(spaces, list):  # a device space pickles as its host copy, once for all its instances
                hosts = {id(s): s.to_host() for s in spaces if hasattr(s, "to_host")}
                spaces = [hosts.get(id(s), s) for s in spaces]
            return (_remake_perfect, (type(self), self._table, spaces, self._options))
        return (_remake, (type(self), self._table, self._kind, self._options))

    def __repr__(self) -> str:
        return f"RowHeuristic({self._kind!r}, instances={self.counters['instances']})"

    def __call__(self, states: Any, task_ids: Optional[Any] = None, *,
                 goals: Optional[tuple[Any, Any]] = None) -> HeuristicValues:
        """The values and the status of the rows ``states`` (see :class:`RowHeuristic` and :class:`HeuristicValues`).

        ``goals=(goal_pos, goal_neg)`` are the masks of :func:`mymyr.rl.is_goal`, which replace the instances' goals."""
        if self._native is None:
            return self._counting(states, task_ids, goals)
        if goals is not None and self._kind == "perfect":
            raise ValueError("mymyr: RowHeuristic: the perfect heuristic knows the distances to the goals of the "
                             "instances' tasks only; it takes no goal masks")
        masks = tuple(goals) if isinstance(goals, (tuple, list)) else ()
        if _framework_of(states) == "torch":
            from mymyr.rl.torch import _rows as ops

            if not ops.plain(states, task_ids, *masks):
                pos, neg = _goal_pair(goals)
                return HeuristicValues(*ops.row_heuristic(ops.heuristic_handle(self), states, task_ids, pos, neg))
            if states.is_cuda:
                return HeuristicValues(*ops.heuristic_on_device(self._native, states, task_ids, *_goal_pair(goals)))
        elif _in_jax(states, task_ids, *masks):
            from mymyr.rl.jax import _rows

            return HeuristicValues(*_rows.heuristic(self, self._native, states, task_ids, *_goal_pair(goals)))
        return HeuristicValues(*self._native(states, task_ids, goals))

    def _handle(self, what: str) -> int:
        """The torch op handle of the native object, registered on first use and released with this object."""
        from mymyr.rl.torch import _ops

        with self._lock:
            if what not in self._registrations:
                self._registrations[what] = _ops.register(self._native)
        return self._registrations[what]

    def _counting(self, states: Any, task_ids: Any, goals: Any) -> HeuristicValues:
        """``goal_count`` and ``blind``: the goal count, or 0, of the valid rows."""
        status = row_status(self._table, states, task_ids, goals=goals)
        count = None
        if self._kind == "goal_count":
            count = num_unsatisfied_goals(self._table, states, task_ids, goals=goals)
        return HeuristicValues(*_float_values(count, status == 0, status))


def _remake(cls: type, table: TableLike, kind: str, options: dict[str, Any]) -> "RowHeuristic":
    """The RowHeuristic that a pickle names."""
    return cls(table, kind, **options)


def _remake_perfect(cls: type, table: TableLike, spaces: Any, options: dict[str, Any]) -> "RowHeuristic":
    """The perfect heuristic that a pickle names."""
    return cls.perfect(table, spaces, **options)


def _spaces_of(spaces: Any) -> Any:
    """The spaces of RowHeuristic.perfect as a KnowledgeBase or a list of one space or None per instance."""
    if isinstance(spaces, KnowledgeBase):
        return spaces
    if hasattr(spaces, "num_states"):  # a single space
        return [spaces]
    if isinstance(spaces, str) or not isinstance(spaces, Iterable):
        raise TypeError("mymyr: RowHeuristic: spaces must be a KnowledgeBase, a state space, or a sequence of one "
                        "state space (or None) per instance")
    out, cut = [], []
    for g, space in enumerate(spaces):
        if hasattr(space, "status"):  # a generation's result
            found = space.space if space.space is not None else getattr(space, "host", None)
            if found is None and space.status not in (Status.EXHAUSTED, Status.UNSOLVABLE):
                cut.append((g, space.status.name.lower()))
            space = found
        out.append(space)
    if cut:
        named = ", ".join(f"{g} ({status})" for g, status in cut)
        raise ValueError(f"mymyr: RowHeuristic: the state spaces of the instances {named} are not complete: their "
                         "generations were cut off")
    return out


def _float_values(count: Any, valid: Any, status: Any) -> tuple[Any, Any]:
    """float32 values of the rows' counts (0 for ``count`` None), NaN where ``valid`` is False."""
    fw = _framework_of(status)
    if fw == "torch":
        import torch

        zero = torch.zeros(status.shape, dtype=torch.float32, device=status.device)
        value = zero if count is None else count.to(torch.float32)
        return torch.where(valid, value, torch.full_like(zero, float("nan"))), status
    if fw == "jax" or _in_jax(status):
        import jax.numpy as jnp

        value = jnp.zeros(status.shape, jnp.float32) if count is None else count.astype(jnp.float32)
        return jnp.where(valid, value, jnp.float32(np.nan)), status
    value = np.zeros(status.shape, np.float32) if count is None else count.astype(np.float32)
    return np.where(valid, value, np.float32(np.nan)), status


def _release(registrations: dict[str, Any]) -> None:
    """Unregisters what a RowHeuristic registered for the torch ops."""
    if registrations:
        from mymyr.rl.torch import _ops

        for handle in registrations.values():
            _ops.unregister(handle)
        registrations.clear()
