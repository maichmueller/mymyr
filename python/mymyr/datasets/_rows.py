"""State rows as a training dataset, encoded when a batch is loaded."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from operator import attrgetter, itemgetter
from typing import TYPE_CHECKING, Any

import numpy as np

from mymyr._waits import as_tensor, to_device
from mymyr.rl._ops import host_array, is_probabilistic, require_deterministic, require_memory

if TYPE_CHECKING:
    from mymyr._core._datasets import KnowledgeBase, StateSpace
    from mymyr._typing import SupportsDLPack
    from mymyr.datasets._plans import PlanRows
    from mymyr.encoding import DeviceFlatBatch, FlatBatch, SuiteBatch, SuiteEncoder
    from mymyr.rl import ActionRows, Expansion, ThreadPool

__all__ = ["EncodedRows", "EncodingCollate", "StateRow", "StateRows"]

_DEFAULT_LABELS = ("unit_goal_distances",)


@dataclass(frozen=True)
class StateRow:
    """One item of a ``StateRows`` dataset: a state's row of atom words ``[W]`` (uint64), the instance it belongs to,
    its labels (name to value) and, for a dataset with goals, the goal masks ``(positive, negative)`` of the row."""

    row: SupportsDLPack
    task_id: int | SupportsDLPack
    labels: dict[str, Any] = field(default_factory=dict)
    goal: tuple[SupportsDLPack, SupportsDLPack] | None = None


@dataclass(frozen=True)
class EncodedRows:
    """The encoded form of a batch of dataset rows, as ``EncodingCollate`` makes it:

    - ``graphs``: the ``FlatBatch`` or ``DeviceFlatBatch`` of the rows, one graph per row (a ``SuiteBatch`` for a
      ``SuiteEncoder``: one batch per domain);
    - ``task_ids``: int32 ``[N]``, the rows' instances;
    - ``labels``: the stacked labels, name to array ``[N, ...]``;
    - ``actions``: the expansion the action relations were encoded from (``None`` without ``actions=True``): the
      ``rl.Expansion`` of rows in host memory, with their successors, or the labels ``mymyr.rl.ActionRows`` of CUDA
      rows; ``graphs.action_rows`` has the labels of either. For a ``SuiteEncoder`` the expansions are in
      ``graphs.expansions``.
    """

    graphs: FlatBatch | DeviceFlatBatch | SuiteBatch
    task_ids: SupportsDLPack
    labels: dict[str, SupportsDLPack]
    actions: Expansion | ActionRows | None = None

    @property
    def nbytes_by_array(self) -> dict[str, int]:
        """Payload bytes of the graphs, task ids and labels, including capacity and device counters; never waits.
        Names are ``graphs.<array>``, ``task_ids`` and ``labels.<name>``. Aliases are counted by name;
        input action expansions, allocator overhead, schema and scratch are excluded."""
        out = {f"graphs.{name}": size for name, size in self.graphs.nbytes_by_array.items()}
        out["task_ids"] = int(self.task_ids.nbytes)
        out.update({f"labels.{name}": int(array.nbytes) for name, array in self.labels.items()})
        return out

    @property
    def nbytes(self) -> int:
        """The sum of ``nbytes_by_array``."""
        return sum(self.nbytes_by_array.values())


def _on_device(value: Any) -> bool:
    """Whether a DLPack array resides on a CUDA device."""
    return hasattr(value, "__dlpack_device__") and value.__dlpack_device__()[0] == 2


def _device_array(value: Any, name: str, device: Any, dtype: Any = None, *, call: str = "StateRows") -> Any:
    """``value`` (the argument ``name`` of ``call``) as a torch tensor on ``device`` (None: on its own). Its copy from
    host memory waits for the device."""
    import torch

    require_memory(value, name)
    if hasattr(value, "__dlpack__") and not isinstance(value, (np.ndarray, torch.Tensor)):
        value = torch.from_dlpack(value)
    if device is None:
        return as_tensor(value, dtype)
    return to_device(call, name, value, device, dtype)


def _words(values: Any, what: str) -> Any:
    """Contiguous 64-bit words [N, W]: uint64 on the host, an int64 view on CUDA."""
    if _on_device(values):
        import torch

        array = _device_array(values, what, None)
        if array.ndim != 2 or array.dtype not in (torch.uint64, torch.int64):
            raise ValueError(f"mymyr: datasets: StateRows takes {what} as a 64-bit word array [N, W]")
        return array.contiguous().view(torch.int64)
    array = host_array(values, what)
    if array.ndim != 2 or array.dtype not in (np.uint64, np.int64):
        raise ValueError(f"mymyr: datasets: StateRows takes {what} as a 64-bit word array [N, W]")
    return np.ascontiguousarray(array).view(np.uint64)


class StateRows:
    """A map-style dataset of state rows: ``dataset[i]`` is a ``StateRow`` and ``len(dataset)`` the number of rows, so it
    works with ``torch.utils.data.DataLoader`` (and anything else that takes ``__len__`` and ``__getitem__``). A
    batch is fetched whole: ``dataset.__getitems__(indices)`` is ``dataset.take(indices)``, which a ``DataLoader``
    calls once per batch, so its ``collate_fn`` receives a ``StateRows``.

    A dataset stores what the state spaces hold: the rows of atom words and the instance of each row, never an encoding.
    The encoding happens when a batch is loaded: ``EncodingCollate(encoder)`` is the ``collate_fn`` that turns the
    items of a batch into an ``EncodedRows``, so an encoder (and its options) can change without touching the data.

    CUDA DLPack rows are retained as torch int64 word views. Task ids, labels and goals stay on the same device;
    a device ``StateRow.task_id`` is a scalar tensor. ``EncodingCollate`` with a ``FlatRelationEncoder`` or
    ``SuiteEncoder`` encodes the stored rows without downloading them. Suite capacity calls need capacities for every
    domain and graph capacity covering the entire input batch.

    ``StateRows(rows, task_ids=None, *, labels=None, goals=None)``: ``rows`` a ``uint64`` array ``[N, W]`` of state
    words of one table's instances (rows of instances with fewer words are padded with zeros), ``task_ids`` the
    instance of each row (int32 ``[N]``; ``None``: all rows are instance 0), ``labels`` a mapping from a name to an
    array whose first dimension is ``N``, ``goals`` the goal masks ``(positive, negative)`` of every row, each
    ``[N, W]`` (``None``: each row's goal is its instance's).
    """

    def __init__(
        self,
        rows: SupportsDLPack,
        task_ids: SupportsDLPack | Sequence[int] | None = None,
        *,
        labels: Mapping[str, SupportsDLPack] | None = None,
        goals: tuple[SupportsDLPack, SupportsDLPack] | None = None,
    ) -> None:
        self.rows = _words(rows, "rows")
        n = len(self.rows)
        if _on_device(self.rows):
            self._init_device(task_ids, labels, goals)
            return
        self.task_ids = (
            np.zeros(n, np.int32) if task_ids is None
            else np.ascontiguousarray(host_array(task_ids, "task_ids", np.int32))
        )
        if self.task_ids.shape != (n,):
            raise ValueError(f"mymyr: datasets: {self.task_ids.shape} task ids for {n} rows")
        self.labels = {name: host_array(values, f"labels.{name}") for name, values in (labels or {}).items()}
        for name, values in self.labels.items():
            if len(values) != n:
                raise ValueError(f"mymyr: datasets: label '{name}' has {len(values)} entries for {n} rows")
        self.goals = None
        if goals is not None:
            positive, negative = (_words(g, "goals") for g in goals)
            if positive.shape != negative.shape or len(positive) != n:
                raise ValueError("mymyr: datasets: goals must be two arrays [N, W] of goal masks, one row per state row")
            self.goals = (positive, negative)

    def _init_device(self, task_ids: Any, labels: Any, goals: Any) -> None:
        import torch

        n, device = len(self.rows), self.rows.device
        self.task_ids = (torch.zeros(n, dtype=torch.int32, device=device) if task_ids is None
                         else _device_array(task_ids, "task_ids", device, torch.int32).contiguous())
        if self.task_ids.shape != (n,):
            raise ValueError(f"mymyr: datasets: {self.task_ids.shape} task ids for {n} rows")
        self.labels = {name: _device_array(values, f"labels.{name}", device)
                       for name, values in (labels or {}).items()}
        for name, values in self.labels.items():
            if values.ndim == 0 or len(values) != n:
                raise ValueError(f"mymyr: datasets: label '{name}' must have {n} entries")
        self.goals = None
        if goals is not None:
            positive, negative = (_words(_device_array(g, "goals", device), "goals") for g in goals)
            if positive.shape != negative.shape or len(positive) != n:
                raise ValueError("mymyr: datasets: goals must be two arrays [N, W] of goal masks, one row per state row")
            self.goals = (positive, negative)

    @classmethod
    def from_state_space(
        cls,
        space: StateSpace,
        ids: SupportsDLPack | Sequence[int] | None = None,
        *,
        task_id: int = 0,
        labels: Sequence[str] = _DEFAULT_LABELS,
    ) -> StateRows:
        """The rows of the states ``ids`` of a state space (``None``: all, in id order), all of instance ``task_id``,
        with the arrays of ``space.arrays()`` named by ``labels`` (per-state arrays such as ``unit_goal_distances``,
        ``cost_goal_distances``, ``goal``, ``unsolvable``) as labels. A space of a task with lazy atom slots has no rows
        and is refused."""
        arrays = space.arrays()
        if "state_words" not in arrays:
            raise ValueError("mymyr: datasets: the state space has no rows (its task has lazy atom slots)")
        if _on_device(arrays["state_words"]):
            import torch

            rows = _words(arrays["state_words"], "rows")
            picked = slice(None) if ids is None else _device_array(ids, "ids", rows.device, torch.int64,
                                                                   call="StateRows.from_state_space")
            selected = rows[picked]
            return cls(selected, torch.full((len(selected),), task_id, dtype=torch.int32, device=rows.device),
                       labels={name: _device_array(arrays[name], name, rows.device)[picked] for name in labels})
        picked = np.arange(len(arrays["state_words"])) if ids is None else host_array(ids, "ids", np.int64)
        rows = np.asarray(arrays["state_words"])[picked]
        return cls(
            rows,
            np.full(len(picked), task_id, np.int32),
            labels={name: np.asarray(arrays[name])[picked] for name in labels},
        )

    @classmethod
    def from_knowledge_base(cls, kb: KnowledgeBase, *, labels: Sequence[str] = _DEFAULT_LABELS) -> StateRows:
        """The rows of every state of every state space of a knowledge base, space after space, each of the instance
        the base's ``task_indices`` give (its index in ``kb.tasks``). The rows are as wide as the widest space's. Encode
        them with an encoder over ``kb.tasks``."""
        parts = [
            cls.from_state_space(space, task_id=int(index), labels=labels)
            for space, index in zip(kb.state_spaces, kb.task_indices)
        ]
        if not parts:
            raise ValueError("mymyr: datasets: the knowledge base has no state spaces")
        width = max(part.rows.shape[1] for part in parts)
        rows = np.concatenate([np.pad(part.rows, ((0, 0), (0, width - part.rows.shape[1]))) for part in parts])
        return cls(
            rows,
            np.concatenate([part.task_ids for part in parts]),
            labels={name: np.concatenate([part.labels[name] for part in parts]) for name in labels},
        )

    @classmethod
    def from_plans(cls, plans: Sequence[PlanRows], *, device: Any = None) -> StateRows:
        """The rows of plans replayed by ``datasets.plan_rows``, plan after plan, each of its plan's ``task_id``, with
        the step labels behaviour cloning trains on:

        - ``action``: int32 ``[N]``, the step's canonical successor index (``PlanRows.index``);
        - ``schema``: int32 ``[N]`` and ``binding``: int32 ``[N, B]`` (-1 padded), the step's action label;
        - ``noop``: bool ``[N]``, the step's action is a no-op;
        - ``equivalent_actions``: bool ``[N, A]``, the multi-hot ``PlanRows.equivalent_actions`` over the canonical
          successor positions (``A`` the most actions of any row's state), when every plan has ``equivalent``.

        A plan replayed with ``goal_state=True`` adds its last state, with ``action``, ``schema`` and ``binding`` -1 and
        no equivalent action. The plans must be of one source (one table's or suite's instances, or one Task and its
        handles; ValueError otherwise); the rows are as wide as the widest plan's. ``device`` (a torch device) places
        the dataset on that device, where ``EncodingCollate`` encodes it without a host copy."""
        from mymyr.datasets._plans import same_source

        if not plans:
            raise ValueError("mymyr: datasets: from_plans needs at least one plan")
        for k, p in enumerate(plans):
            if not same_source(p.source, plans[0].source):
                raise ValueError(f"mymyr: datasets: from_plans takes plans of one source; plan {k} was replayed on "
                                 "another source than plan 0")
        with_equivalent = [p.equivalent is not None for p in plans]
        if any(with_equivalent) and not all(with_equivalent):
            raise ValueError("mymyr: datasets: some plans have equivalent actions and some do not")
        width = max(p.rows.shape[1] for p in plans)
        label_width = max(p.binding.shape[1] for p in plans)
        rows = np.concatenate([np.pad(p.rows, ((0, 0), (0, width - p.rows.shape[1]))) for p in plans])
        task_ids = np.concatenate([np.full(len(p.rows), p.task_id, np.int32) for p in plans])

        def per_row(p: PlanRows, values: np.ndarray, fill: Any) -> np.ndarray:
            extra = len(p.rows) - len(values)
            return np.concatenate([values, np.full((extra, *values.shape[1:]), fill, values.dtype)])

        labels: dict[str, np.ndarray] = {
            "action": np.concatenate([per_row(p, p.index, -1) for p in plans]),
            "schema": np.concatenate([per_row(p, p.schema, -1) for p in plans]),
            "binding": np.concatenate(
                [per_row(p, np.pad(p.binding, ((0, 0), (0, label_width - p.binding.shape[1])), constant_values=-1), -1)
                 for p in plans]),
            "noop": np.concatenate([per_row(p, p.noop, False) for p in plans]),
        }
        if all(with_equivalent):
            most = max(int(p.num_actions.max(initial=0)) for p in plans)
            labels["equivalent_actions"] = np.concatenate([p.equivalent_actions(most) for p in plans])
        if device is None:
            return cls(rows, task_ids, labels=labels)

        def placed(values: np.ndarray) -> Any:
            return to_device("StateRows.from_plans", "the plans' rows", values, device)

        return cls(placed(rows.view(np.int64)), placed(task_ids),
                   labels={name: placed(values) for name, values in labels.items()})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> StateRow:
        n = len(self.rows)
        if not isinstance(i, (int, np.integer)):
            raise TypeError("mymyr: datasets: a StateRows is indexed by an integer (take(indices) selects several rows)")
        if not -n <= i < n:
            raise IndexError(f"mymyr: datasets: row {i} of a dataset of {n} rows")
        i %= n
        goal = None if self.goals is None else (self.goals[0][i], self.goals[1][i])
        task_id = self.task_ids[i] if _on_device(self.rows) else int(self.task_ids[i])
        return StateRow(self.rows[i], task_id, {name: v[i] for name, v in self.labels.items()}, goal)

    def take(self, indices: SupportsDLPack | Sequence[int]) -> StateRows:
        """The dataset of the rows ``indices`` (any order, repeats allowed), as a copy: a batch loaded whole instead
        of as ``len(indices)`` single items."""
        if _on_device(self.rows):
            import torch

            picked = _device_array(indices, "indices", self.rows.device, torch.int64, call="StateRows.take")
        else:
            picked = host_array(indices, "indices", np.int64)
        return StateRows(
            self.rows[picked],
            self.task_ids[picked],
            labels={name: v[picked] for name, v in self.labels.items()},
            goals=None if self.goals is None else (self.goals[0][picked], self.goals[1][picked]),
        )

    def __getitems__(self, indices: Sequence[int]) -> StateRows:
        """``take(indices)``: ``torch.utils.data.DataLoader`` fetches each batch of its sampler with one call of this
        instead of one ``dataset[i]`` per row, and hands the result to its ``collate_fn`` as it is."""
        return self.take(indices)

    def __repr__(self) -> str:
        return f"StateRows({len(self)} rows of {self.rows.shape[1]} words, labels {sorted(self.labels)})"


_ROW, _TASK_ID, _LABELS, _GOAL = attrgetter("row"), attrgetter("task_id"), attrgetter("labels"), attrgetter("goal")
_FIRST, _SECOND = itemgetter(0), itemgetter(1)


def _pack(
    items: Sequence[StateRow],
) -> tuple[Any, Any, dict[str, Any], tuple[Any, Any] | None]:
    """The rows, task ids, labels and goals of a list of items, stacked on their device. Host fields are gathered by
    ``map`` and stacked by ``np.array``, which iterate in C without Python code per item."""
    n = len(items)
    if n == 0:
        raise ValueError("mymyr: datasets: cannot encode an empty batch of rows")
    if _on_device(items[0].row):
        import torch

        rows = torch.stack(list(map(_ROW, items)))
        # a Python integer fills its element on the device: a copy of it would wait
        task_ids = torch.stack([
            torch.full((), int(i.task_id), dtype=torch.int32, device=rows.device)
            if isinstance(i.task_id, (int, np.integer))
            else _device_array(i.task_id, "task_ids", rows.device, torch.int32, call="EncodingCollate")
            for i in items])
        labels = {name: torch.stack([i.labels[name] for i in items]) for name in items[0].labels}
        pairs = list(map(_GOAL, items))
        if any(g is None for g in pairs) and not all(g is None for g in pairs):
            raise ValueError("mymyr: datasets: some rows of the batch have a goal and some do not")
        goals = None if pairs[0] is None else (torch.stack(list(map(_FIRST, pairs))),
                                             torch.stack(list(map(_SECOND, pairs))))
        return rows, task_ids, labels, goals
    rows = np.array(list(map(_ROW, items)), np.uint64)
    task_ids = np.fromiter(map(_TASK_ID, items), np.int32, count=n)
    label_maps = list(map(_LABELS, items))
    labels = {name: np.array(list(map(itemgetter(name), label_maps))) for name in label_maps[0]}
    goal_pairs = list(map(_GOAL, items))
    without = goal_pairs.count(None)
    if 0 < without < n:
        raise ValueError("mymyr: datasets: some rows of the batch have a goal and some do not")
    goals = None
    if without == 0:
        goals = (np.array(list(map(_FIRST, goal_pairs)), np.uint64), np.array(list(map(_SECOND, goal_pairs)), np.uint64))
    return rows, task_ids, labels, goals


class EncodingCollate:
    """The ``collate_fn`` of a data loader that encodes the loaded rows: ``EncodingCollate(encoder)(items)`` takes the
    items of one batch (a ``StateRows``, as a data loader fetches it, or a list of ``StateRow``) and returns their
    ``EncodedRows``.

    ``encoder`` is a ``FlatRelationEncoder`` over the table whose instances the rows' ``task_id`` number, or a
    ``SuiteEncoder`` when the rows are of the instances of a suite (global ids; the graphs are then one batch per domain).
    ``actions=True`` expands the rows' states and encodes their actions (the expansion is in the result);
    ``drop_noops=True`` (with ``actions``) leaves out the actions whose successor equals the state, unless every
    successor of the state is one (``rl.expand(..., drop_noops=True)``: the action entities keep their canonical
    successor index as ``entity_ref``), and ``witness_pruning=True`` lists the actions of an environment with that
    option. ``framework``, ``threads`` and ``pool`` are as in ``encoder.encode``. Rows with their own goal (a dataset
    made with ``goals``) are encoded with it. CUDA rows stay on the device with either encoder. ``capacities``
    optionally supplies output capacities: the arrays are allocated at them, the expansion is bounded by them
    (``encode(actions=True, capacities=...)``, with the optional key ``successors``) and nothing waits for the device;
    for a suite it maps every domain to capacities with ``graphs >= N``. Every batch goes through ``encoder.encode``
    (that of a subclass, too), called with ``capacities``, ``drop_noops`` and ``witness_pruning`` only where they are
    given.
    The collate function is a plain callable object: it pickles with its encoder, so it works with data loader worker
    processes.
    """

    def __init__(
        self,
        encoder: Any,
        *,
        actions: bool = False,
        framework: str | None = None,
        threads: int = 1,
        pool: ThreadPool | None = None,
        capacities: Mapping[str, int] | Mapping[int, Mapping[str, int]] | None = None,
        drop_noops: bool = False,
        witness_pruning: bool = False,
    ) -> None:
        for name, given in (("drop_noops", drop_noops), ("witness_pruning", witness_pruning)):
            if given and not actions:
                raise ValueError(f"mymyr: datasets: {name} needs actions=True")
        self.encoder = encoder
        self.actions = actions
        self.drop_noops = drop_noops
        self.witness_pruning = witness_pruning
        self.framework = framework
        self.threads = threads
        self.pool = pool
        self.capacities = capacities

    def __call__(self, items: StateRows | Sequence[StateRow]) -> EncodedRows:
        from mymyr import rl
        from mymyr.encoding import FlatRelationEncoder, SuiteEncoder
        from mymyr.encoding._flat import bounded_batch, split_successors

        if isinstance(items, StateRows):
            rows, task_ids, labels, goals = items.rows, items.task_ids, items.labels, items.goals
        else:
            rows, task_ids, labels, goals = _pack(items)
        encoder, capacities = self.encoder, self.capacities
        inputs: dict[str, Any] = dict(goals=goals, framework=self.framework, threads=self.threads, pool=self.pool)
        if capacities is not None:  # left out otherwise, as the options below: not every encoder takes them
            inputs["capacities"] = capacities
        if not self.actions:
            return EncodedRows(encoder.encode(rows, task_ids, **inputs), task_ids, labels)
        options = {name: True for name in ("drop_noops", "witness_pruning") if getattr(self, name)}
        if isinstance(encoder, SuiteEncoder):
            return EncodedRows(encoder.encode(rows, task_ids, actions=True, **inputs, **options), task_ids, labels)
        relational = isinstance(encoder, FlatRelationEncoder)  # else an encoder of transitions: it reads the successors
        if not relational:
            require_deterministic(encoder.table, f"{type(encoder).__name__}.encode")
        # probabilistic: the encoder lists the actions itself, as rl.expand refuses these tasks
        if _on_device(rows) or (relational and is_probabilistic(encoder.table)):
            if relational:
                graphs = encoder.encode(rows, task_ids, actions=True, **inputs, **options)
                return EncodedRows(graphs, task_ids, labels, graphs.action_rows)
            expansion = rl.expand(encoder.table, rows, task_ids, **options)
            return EncodedRows(encoder.encode(rows, task_ids, actions=expansion, **inputs), task_ids, labels, expansion)
        # expanded here, for the item's successor rows, and bounded as encode(actions=True) bounds it
        expansion = rl.expand(encoder.table, rows, task_ids, threads=self.threads, pool=self.pool, **options)
        successors = None
        if relational and capacities is not None:
            inputs["capacities"], successors = split_successors(capacities)
        graphs = encoder.encode(rows, task_ids, actions=expansion, **inputs)
        if relational:
            graphs = bounded_batch(encoder, graphs, expansion, inputs.get("capacities"), successors, self.drop_noops)
        return EncodedRows(graphs, task_ids, labels, expansion)
