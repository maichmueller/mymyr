"""Searches of a batch with torch, on the CPU and on CUDA: :class:`BatchSearch` and :class:`CapturedBatchSearch` (use
them through :mod:`mymyr.rl.torch`)."""

import weakref
from collections.abc import Callable
from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor

import mymyr.rl
from mymyr._core import _rl_search
from mymyr._waits import host_wait, to_device, to_numpy, wait_scope
from mymyr.rl import _search as base
from mymyr.rl._actions import ActionRows
from mymyr.rl._search import BatchPaths, BatchSearchResult, SearchBatch, _error, _whole

from . import _ops, _search_ops

__all__ = ["BatchSearch", "CapturedBatchSearch"]

_OVERFLOW_WORD = 5  # the overflow flags among the size words (base._size_names)


def scores_of_targets(batch: SearchBatch, values: Any) -> Tensor:
    """:meth:`mymyr.rl.SearchBatch.scores_of_targets` of a batch of tensors, without a wait."""
    from mymyr import encoding

    rows = encoding.action_rows(batch.obs, batch.actions).reshape(-1)
    M = batch.actions.schema.shape[0]
    if not isinstance(values, Tensor) or values.device != rows.device:
        raise _error(f"scores_of_targets takes a tensor on {rows.device}, one value per target slot")
    if values.dim() == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if tuple(values.shape) != tuple(rows.shape):
        raise _error(f"scores_of_targets takes one value per target slot, [{rows.shape[0]}], not {list(values.shape)}")
    out = torch.full((M + 1,), -torch.inf if batch.scores == "policy" else torch.inf, dtype=torch.float32,
                     device=rows.device)
    # the slots without a row write past the rows
    out = out.scatter(0, torch.where((rows >= 0) & (rows < M), rows, M), values.to(torch.float32))
    return out[:M]


class BatchSearch(base.BatchSearch):
    """:class:`mymyr.rl.BatchSearch` with torch tensors, on the CPU or a CUDA device (``device``, default ``"cuda"``)::

        search = mymyr.rl.torch.BatchSearch(table, "beam", searches=256, width=16, observation=encoder, scores="action")
        result = search.run(lambda batch: batch.scores_of_targets(policy(batch.obs)), task_ids=ids)

    Every argument of :class:`mymyr.rl.BatchSearch` means what it means there, and from the same values the searches,
    their results and their plans are the same, byte for byte, on every device. A network's values can differ in the
    last bits between devices and batch shapes; then ties can be broken differently, and the plans stay valid. The
    function sees a :class:`mymyr.rl.SearchBatch` of tensors on the device (``obs`` as the encoder gives it there) and
    returns a tensor of values there; it runs under ``torch.no_grad``. The tensors of a batch are the search's memory,
    which the next step overwrites.

    On a CUDA device the searches and their trees stay on the device and :meth:`step` waits for nothing: it calls the
    function on every step, once per domain, also when no search has rows to value (``count`` is 0), and it raises
    nothing when an observation does not fit ``obs_capacities``: those searches halt, and :attr:`running` and
    :meth:`run` raise the ValueError. ``reset`` waits (it checks its inputs on the host), ``running`` reads the device,
    ``run`` reads it every ``check_every`` steps, and ``result()`` and its ``paths`` do not wait; ``plans()`` and
    ``check()`` do. A table whose expansion needs the host (CPU-fallback schemas, axioms with numeric comparisons,
    numeric rows of more than 64 words, numeric instances of more than 512 objects) is stepped with a wait for the
    number of successors in each step. The default
    ``parents`` is cut to what one pass of the expansion takes; with a larger ``parents`` every step waits as well,
    and :meth:`capture` is refused. ``pool`` applies to ``device="cpu"`` only. :meth:`capture` captures steps into a
    CUDA graph."""

    _name = "BatchSearch"  # the class in the messages of waits
    _rows_option = "parents"  # the option that bounds the rows of one expansion

    def __init__(self, table: Any, algorithm: str, *, device: Any = "cuda", **options: Any) -> None:
        self._place(device, options.get("pool"))
        super().__init__(table, algorithm, **options)

    def _place(self, device: Any, pool: Any) -> None:
        """The device of the searches, before their arrays are made."""
        device = torch.device(device)
        if device.type == "cuda":
            if not hasattr(_rl_search, "DeviceBatchSearch"):
                raise self._error("this build of mymyr has no CUDA backend; use device=\"cpu\"")
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            if pool is not None:
                raise self._error("pool runs the searches on the CPU; leave it out on a device")
        elif device.type != "cpu":
            raise self._error(f"device must be a CPU or a CUDA device, not {device}")
        self.device = device
        self._cuda = device.type == "cuda"
        self._handles: set[int] = set()
        weakref.finalize(self, _unregister, self._handles)

    # ------------------------------------------------------------------------------------------ the engines

    def _native(self, arguments: tuple, domain: int) -> Any:
        return _rl_search.DeviceBatchSearch(*arguments, domain, self.device.index)

    def _fit_parents(self, table: Any, algorithm: str, scores: str, searches: int, width: int, max_states: int,
                     parents: int, options: tuple) -> int:
        if not self._cuda:
            return parents
        arguments = (table, algorithm, scores, searches, width, max_states, parents, parents, parents, *options)
        domains = len(table.tables) if isinstance(table, mymyr.rl.TaskSuite) else 1
        return min(self._native(arguments, d).chunk_rows(parents) for d in range(domains))

    def _make_engine(self, arguments: tuple, pool: Any) -> None:
        self._arguments = arguments
        if not self._cuda:
            super()._make_engine(arguments, pool)
            return
        table = arguments[0]
        domains = len(table.tables) if isinstance(table, mymyr.rl.TaskSuite) else 1
        self._natives = [self._native(arguments, d) for d in range(domains)]
        self._engine = self._natives[0]  # (its layout is every domain's)

    def _allocate(self) -> None:
        # no inference tensors, also for a search made in inference mode: steps outside it write these arrays
        with torch.inference_mode(False):
            self._allocate_tensors()

    def _allocate_tensors(self) -> None:
        layout = [(name, dtype, tuple(shape), scope) for name, dtype, shape, scope in self._engine.layout()]
        if self._cuda:  # the scratch of the device's kernels, the largest of every domain's
            extra: dict[str, tuple] = {}
            for native in self._natives:
                for name, dtype, shape, scope in native.scratch_layout():
                    if name not in extra or np.prod(shape) > np.prod(extra[name][1]):
                        extra[name] = (dtype, tuple(shape), scope)
            self._device_scratch = [(name, dtype, shape) for name, (dtype, shape, _) in extra.items()]
        else:
            self._device_scratch = []

        def zeros(dtype: str, shape: tuple) -> Tensor:
            return torch.zeros(shape, dtype=_search_ops.DTYPES[dtype], device=self.device)

        self._specs = {name: (dtype, shape) for name, dtype, shape, _ in layout}
        self._search_arrays = {name: zeros(dtype, shape) for name, dtype, shape, scope in layout if scope == "search"}
        self._scratch = {name: zeros(dtype, shape) for name, dtype, shape, scope in layout if scope == "scratch"}
        for name, dtype, shape in self._device_scratch:
            self._specs[name] = (dtype, shape)
            self._scratch[name] = zeros(dtype, shape)
        for part in self._domains:
            part.set_arrays = {name: zeros(dtype, shape) for name, dtype, shape, scope in layout if scope == "set"}
            # the size words of the first observation that did not fit: a step on a device does not read them
            part.kept_sizes = (torch.zeros(len(base._size_names(part.encoder)), dtype=torch.int64, device=self.device)
                               if self._cuda and part.encoder is not None else None)
        if isinstance(self.table, mymyr.rl.TaskSuite):
            self._local_ids = to_device("BatchSearch", "the suite's local ids",
                                        np.asarray(self.table.local_ids, np.int32), self.device)
        self._order_tensor = torch.arange(self.searches, device=self.device)
        self._places_tensor = torch.arange(self.searches, device=self.device)
        self._capacities_set = 0

    def _bind(self, part: Any, order: np.ndarray, engine: Any = None) -> tuple:
        """(the handle of the engine and arrays of a domain's searches, its tensors)."""
        if engine is None:
            engine = self._natives[part.domain] if self._cuda else self._engine
        tensors, specs = [], []
        with torch.inference_mode(False):  # (a view made in inference mode is an inference tensor)
            for name, tensor in self._search_arrays.items():
                tensors.append(tensor[part.begin:part.end])
        for name, tensor in (*part.set_arrays.items(), *self._scratch.items()):
            tensors.append(tensor)
        for name, tensor in zip((*self._search_arrays, *part.set_arrays, *self._scratch), tensors):
            specs.append((name, self._specs[name][0], tuple(tensor.shape)))
        per_state = "batch_states" in self._specs  # (a lookahead has no batch of states)
        bound = _search_ops.Bound(engine, specs, part.end - part.begin, part.pad, self.device, per_state)
        handle = _ops._register_owned(bound)
        self._handles.add(handle)
        return handle, tensors

    def _init(self, part: Any, arrays: tuple, ids: np.ndarray, states: Any, goals: Optional[tuple]) -> None:
        handle, tensors = arrays
        bound = _ops.lookup(handle)
        if part.arrays is not None and part.arrays[0] != handle:
            _ops.unregister(part.arrays[0])
            self._handles.discard(part.arrays[0])
        if self._cuda:
            bound.engine.init(bound.arrays(tensors), ids, states, goals, _ops._stream(self.device))
        else:
            bound.engine.init(bound.arrays(tensors), ids, states, goals)
        part.sync = self._cuda and bool(bound.engine.async_unsupported(self.parents))
        if part.kept_sizes is not None:
            part.kept_sizes.zero_()

    def _resume(self, part: Any) -> None:
        super()._resume(part)
        if part.kept_sizes is not None:
            part.kept_sizes.zero_()
        self._capacities_set += 1

    def _reset(self, task_ids: Any, states: Any, goals: Any) -> None:
        call = f"{self._name}.reset"
        with wait_scope(call, "the start states"):
            def host(value: Any) -> Any:
                return to_numpy(call, "the start states", value) if isinstance(value, Tensor) else value

            if isinstance(goals, (list, tuple)):
                goals = tuple(host(g) for g in goals)
            before = set(self._handles)
            try:
                super()._reset(host(task_ids), host(states), goals)
            except BaseException:  # the arrays bound for a start that failed
                for handle in self._handles - before:
                    _ops.unregister(handle)
                self._handles &= before
                raise
            self._order_tensor = to_device(call, "the order of the searches", np.asarray(self._order, np.int64),
                                           self.device)
            self._places_tensor = to_device(call, "the order of the searches", np.asarray(self._places, np.int64),
                                            self.device)

    # ------------------------------------------------------------------------------------------ steps

    @property
    def running(self) -> int:
        """The number of searches that run (on a device: read from it, a wait). ValueError on a device when the
        searches of a domain halted because an observation did not fit ``obs_capacities``."""
        self._started()
        call = f"{self._name}.running"
        words = torch.cat([part.set_arrays["batch_control"][:2] for part in self._parts])
        read = to_numpy(call, "the number of searches that run", words).reshape(-1, 2)
        for part, (halted, _) in zip(self._parts, read):
            if halted and self._cuda:
                sizes = to_numpy(call, "the sizes of an observation", part.kept_sizes)
                sizes = dict(zip(base._size_names(part.encoder), (int(x) for x in sizes)))
                sizes["overflow"] = bool(sizes["overflow"])
                raise ValueError(self._too_small(part, sizes))
        return int(read[:, 1].sum())

    def step(self, fn: Callable[[SearchBatch], Any]) -> None:
        """One step of every running search: expands states, calls ``fn(batch)`` (once per domain of a suite) and takes
        its values. On the CPU: not at all without rows to value, and ValueError when an observation does not fit
        ``obs_capacities``. On a device: on every step, without a wait; see the class."""
        with self._exclusive():
            self._started()
            for part in self._parts:
                if self._cuda:
                    self._step_part(part, fn, part.arrays)
                elif part.halted is None and int(part.set_arrays["batch_control"][base._RUNNING]):
                    self._step_part(part, fn, part.arrays)
            for part in self._parts:
                if part.halted is not None:
                    raise ValueError(part.halted)

    def _step_part(self, part: Any, fn: Callable[[SearchBatch], Any], arrays: tuple) -> None:
        handle, tensors = arrays
        advance = _search_ops.batch_search_advance_sync if part.sync else _search_ops.batch_search_advance
        advance(handle, tensors, self._has_goals)
        if not self._cuda and not int(part.set_arrays["count"][0]):
            return
        batch = self._batch(part)
        if batch is None:  # the observation did not fit (CPU)
            size = self.evaluations if self.scores == "state" else self.successors
            _search_ops.batch_search_supply(handle, tensors,
                                            torch.zeros(size, dtype=torch.float32, device=self.device),
                                            torch.ones(1, dtype=torch.int64, device=self.device))
            return
        with torch.no_grad():
            values = self._values(fn(batch))
        sizes, overflow = self._device_sizes(part, batch)
        _search_ops.batch_search_supply(handle, tensors, values, overflow)
        self._keep_sizes(part, sizes)

    def _device_sizes(self, part: Any, batch: SearchBatch) -> tuple:
        """(the size words of a batch's observation on a device, its overflow word); (None, None) without one."""
        if not self._cuda or batch.obs is None:
            return None, None
        sizes = batch.obs.device_sizes[:_OVERFLOW_WORD + 1]
        if batch.obs.device_static_sizes is not None:
            sizes = torch.cat((sizes, batch.obs.device_static_sizes))
        # a batch without rows is all padding, whose instance may be larger than the searched ones: it fits
        sizes = torch.where(part.set_arrays["count"][:1] > 0, sizes, 0)
        return sizes, sizes[_OVERFLOW_WORD:_OVERFLOW_WORD + 1]

    def _keep_sizes(self, part: Any, sizes: Optional[Tensor]) -> None:
        """Keeps the sizes of the first observation that did not fit."""
        if sizes is not None:
            part.kept_sizes.copy_(torch.where(part.kept_sizes[_OVERFLOW_WORD:_OVERFLOW_WORD + 1] != 0,
                                              part.kept_sizes, sizes))

    def _values(self, values: Any) -> Tensor:
        size = self.evaluations if self.scores == "state" else self.successors
        what = "state" if self.scores == "state" else "successor row"
        if not isinstance(values, Tensor) or values.device != self.device or values.is_complex() \
                or values.dtype == torch.bool or tuple(values.shape) not in ((size,), (size, 1)):
            got = (f"a {values.dtype} tensor of shape {list(values.shape)} on {values.device}"
                   if isinstance(values, Tensor) else type(values).__name__)
            raise _error(f"the function must return a tensor of numbers [{size}] on {self.device}, one per {what}, not "
                         f"{got}")
        return values.detach().to(torch.float32).reshape(size).contiguous()

    def _domain_rows(self, part: Any, rows: Tensor) -> Tensor:
        """The rows [..., R] of the suite's width as rows of the domain's table."""
        suite_words = rows.shape[-1] - self.table.numeric_words
        words, numeric = part.table.words, part.table.numeric_words
        if words == suite_words and numeric == self.table.numeric_words:
            return rows
        return torch.cat((rows[..., :words], rows[..., suite_words:suite_words + numeric]), dim=-1)

    def _batch(self, part: Any) -> Optional[SearchBatch]:
        state = self.scores == "state"
        arrays = part.set_arrays if state else self._scratch
        rows = arrays["batch_states" if state else "parent_states"]
        ids = arrays["batch_task_ids" if state else "parent_ids"]
        search = arrays["batch_search" if state else "parent_search"]
        states = self._domain_rows(part, rows)
        if isinstance(self.table, mymyr.rl.TaskSuite):
            ids = self._local_ids.index_select(0, ids.long())
        goals = None
        if self._has_goals:
            of_search = search.clamp(min=0).long()
            goals = []
            for name in ("goal_pos", "goal_neg"):
                masks = self._search_arrays[name][part.begin:part.end].index_select(0, of_search)
                goals.append(torch.where(search[:, None] >= 0, masks, 0)[:, :part.table.words].contiguous())
            goals = tuple(goals)
        actions = None
        if not state:
            actions = ActionRows(self._scratch["succ_parent"], self._scratch["succ_schema"],
                                 self._scratch["succ_binding"], self._scratch["offsets"])
        obs = None
        encoder = part.encoder
        if encoder is not None:
            options: dict[str, Any] = {"capacities": part.capacities}
            if goals is not None and encoder.reads_goals:
                options["goals"] = goals
            if not state:
                # the encoder must not expand the rows itself: rows past the count and parents that wait have no actions
                options["actions"] = (base._WithSuccessors(actions.parent, actions.schema, actions.binding,
                                                           actions.offsets,
                                                           self._domain_rows(part, self._scratch["succ"]))
                                      if part.reads_after else actions)
            obs = encoder.encode(states, ids, **options)
            if not self._cuda:
                sizes = obs.sizes
                if sizes["overflow"]:
                    part.halted = self._too_small(part, sizes)
                    return None
        return SearchBatch(obs, states, ids, part.set_arrays["count"], actions, goals, part.domain, self.scores)

    def run(self, fn: Callable[[SearchBatch], Any], task_ids: Any = None, states: Any = None, goals: Any = None,
            check_every: int = 8) -> BatchSearchResult:
        """``reset(task_ids, states, goals)``, then ``step(fn)`` until no search runs, then ``result()``. On a device
        the loop reads every ``check_every`` steps whether searches still run (a wait)."""
        check_every = _whole(check_every, "check_every", 1)
        self.reset(task_ids, states, goals)
        steps = check_every if self._cuda else 1
        while self.running:
            for _ in range(steps):
                self.step(fn)
        return self.result()

    # ------------------------------------------------------------------------------------------ results

    def result(self) -> "BatchSearchResult":
        """The results so far (searches that still run have status RUNNING): tensors on the device, without a wait."""
        with self._exclusive():
            self._started()
            control = self._search_arrays["control"]
            status = control[:, base._STATUS]
            solved = status == BatchSearchResult.SOLVED
            goal = torch.where(solved, control[:, base._GOAL_NODE], -1)
            costs = self._search_arrays.get("path_cost", self._search_arrays["g"])
            cost = torch.where(solved, costs.gather(1, goal.clamp(min=0).long()[:, None])[:, 0], 0.0)
            places = self._places_tensor

            def column(word: int) -> Tensor:
                return control[:, word].index_select(0, places)

            return _TorchResult(self, status.index_select(0, places).to(torch.uint8), cost.index_select(0, places),
                                column(base._EXPANDED), column(base._GENERATED), column(base._EVALUATIONS),
                                column(base._REOPENED), column(base._NODES), goal.index_select(0, places),
                                column(base._REASON))

    def _part_paths(self, nodes: Tensor, steps: int) -> tuple:
        """schema, binding, index [B, steps, ...], length [B] and replaced [B, steps] (the actions that plans take
        instead) of the paths to ``nodes`` [B], in the arrays' order."""
        B, L = self.searches, self._search_arrays["binding"].shape[2]
        schema = torch.zeros((B, steps), dtype=torch.int32, device=self.device)
        index = torch.zeros((B, steps), dtype=torch.int32, device=self.device)
        binding = torch.zeros((B, steps, L), dtype=torch.int32, device=self.device)
        length = torch.zeros(B, dtype=torch.int32, device=self.device)
        replaced = torch.zeros((B, steps), dtype=torch.int32, device=self.device)
        for part in self._parts:
            handle, tensors = part.arrays
            block = slice(part.begin, part.end)
            _search_ops.batch_search_paths(handle, tensors, nodes[block].contiguous(), schema[block], binding[block],
                                           index[block], length[block], replaced[block])
        return schema, binding, index, length, replaced

    def _paths(self, goal_node: Tensor, steps: int) -> BatchPaths:
        with self._exclusive():
            nodes = goal_node.index_select(0, self._order_tensor).to(torch.int32)
            schema, binding, index, length, _ = self._part_paths(nodes, steps)
            places = self._places_tensor
            return BatchPaths(*(a.index_select(0, places) for a in (schema, binding, index, length)))

    def _plans(self, status: np.ndarray) -> list:
        if not self._cuda:
            with self._exclusive():
                out: list = []
                for i in range(self.searches):
                    if status[i] != BatchSearchResult.SOLVED:
                        out.append([])
                        continue
                    place = int(self._places[i])
                    part = self._part_of(place)
                    handle, tensors = part.arrays
                    out.append(self._engine.plan(_ops.lookup(handle).arrays(tensors), place - part.begin))
                return out
        call, why = "BatchSearchResult.plans", "the searches' trees"
        with self._exclusive(), wait_scope(call, why):
            control = self._search_arrays["control"]
            solved = control[:, base._STATUS] == BatchSearchResult.SOLVED
            nodes = torch.where(solved, control[:, base._GOAL_NODE], -1)
            length = self._part_paths(nodes, 0)[3]
            steps = int(to_numpy(call, why, length.max()))
            schema, binding, _, length, replaced = (to_numpy(call, why, a) for a in self._part_paths(nodes, steps))
            starts = to_numpy(call, why, self._search_arrays["states"][:, 0]).astype(np.uint64)
            costs = self._search_arrays.get("path_cost")
            start_costs = None if costs is None else to_numpy(call, why, costs[:, 0])
            ids = to_numpy(call, why, self._search_arrays["task_ids"])
            out = []
            for i in range(self.searches):
                if status[i] != BatchSearchResult.SOLVED:
                    out.append([])
                    continue
                place = int(self._places[i])
                n = int(length[place])
                native = self._natives[self._part_of(place).domain]
                out.append(native.plan(int(ids[place]), np.ascontiguousarray(starts[place]),
                                       0.0 if start_costs is None else float(start_costs[place]),
                                       np.ascontiguousarray(schema[place, :n]),
                                       np.ascontiguousarray(binding[place, :n]),
                                       np.ascontiguousarray(replaced[place, :n])))
            return out

    # ------------------------------------------------------------------------------------------ capture

    def capture(self, fn: Callable[[SearchBatch], Any], steps: int = 8) -> "CapturedBatchSearch":
        """``steps`` steps with ``fn`` captured into one CUDA graph (:class:`CapturedBatchSearch`), whose
        ``run(task_ids)`` gives what :meth:`run` gives. ``fn`` and the encoder must be capturable: torch operations on
        the device without host synchronization, of fixed shapes. They run twice on a side stream before the capture to
        warm up; the searches and torch's random number generators stay as they are. A suite needs a :meth:`reset`
        first, which fixes the number of searches of each domain. ValueError on the CPU and for a table whose expansion
        needs the host, or a ``parents`` above what one pass of the expansion takes."""
        if not self._cuda:
            raise self._error("capture: CUDA graphs capture searches on a CUDA device, and this one runs on the CPU; "
                              "run() runs the same steps")
        steps = _whole(steps, "steps", 1, of=self._name)
        with self._exclusive():
            parts = self._parts
            if not parts:
                if isinstance(self.table, mymyr.rl.TaskSuite):
                    raise self._error("capture: reset the searches first: a capture holds the searches of each domain")
                parts = self._domains[:1]
                parts[0].begin, parts[0].end, parts[0].sync = 0, self.searches, False
            for part in parts:
                why = self._natives[part.domain].async_unsupported(self.parents)
                if why:
                    most = min(self._natives[p.domain].chunk_rows(self.parents) for p in parts)
                    if most < self.parents and not any(self._natives[p.domain].async_unsupported(most) for p in parts):
                        why += f"; give {self._rows_option}= at most {most}"
                    raise self._error(f"capture: a step of these searches needs the host: {why}; use run(), which steps "
                                 "them with a wait in each step")
            # engines of the graph's own, whose scratch no eager step moves
            natives = [self._native(self._arguments, part.domain) for part in parts]
            bound = [self._bind(part, self._order, native) for part, native in zip(parts, natives)]
            try:
                return CapturedBatchSearch(self, fn, steps, parts, natives, bound)
            finally:  # (the graph keeps the engines; only the calls under capture looked the handles up)
                for handle, _ in bound:
                    _ops.unregister(handle)
                    self._handles.discard(handle)

    def _signature(self, parts: list) -> tuple:
        """What a captured graph fixes of the searches."""
        return (tuple((p.domain, p.begin, p.end) for p in parts), self._has_goals, self._capacities_set)


def _unregister(handles: set) -> None:
    for handle in handles:
        _ops.unregister(handle)


class _TorchResult(BatchSearchResult):
    """:class:`mymyr.rl.BatchSearchResult` of tensors on the searches' device."""

    def __repr__(self) -> str:
        if self._search.device.type == "cuda":  # reads nothing
            return f"BatchSearchResult({len(self)} searches on {self._search.device})"
        return repr(self._host())

    def _host(self) -> BatchSearchResult:
        call, why = "BatchSearchResult", "the statuses"
        with wait_scope(call, why):
            status, reason = (to_numpy(call, why, x) for x in (self.status, self._reason))
        return BatchSearchResult(self._search, status, status, status, status, status, status, status, status, reason)

    def check(self) -> None:
        """ValueError for the first search with status ``FAILED``, saying why (on a device: a wait)."""
        self._host().check()

    def plans(self) -> list:
        """The plan of every search (:meth:`mymyr.rl.BatchSearchResult.plans`); on a device: a wait."""
        self._current("plans")
        return self._search._plans(self._host().status)


class CapturedBatchSearch:
    """``steps`` steps of a :class:`BatchSearch` with a function, captured into one CUDA graph; made by
    :meth:`BatchSearch.capture`.

    :meth:`replay` continues the searches from where they are by ``steps`` steps with one launch, which waits for
    nothing; the results equal those of the same :meth:`BatchSearch.step` calls. The graph reads the parameters of the
    function where they are (an optimizer's in-place updates act on the next replay); Python values and branches are
    those of the capture. It holds the search and its arrays. A capture stays valid while the searches that a reset
    starts have the same number of instances of each domain and goals given or not, and until ``obs_capacities`` are
    set."""

    def __init__(self, search: BatchSearch, fn: Callable[[SearchBatch], Any], steps: int, parts: list, natives: list,
                 bound: list) -> None:
        host_wait(f"{search._name}.capture", "a CUDA graph capture begins with an idle device")
        self.search, self.fn, self.steps = search, fn, steps
        self._signature = search._signature(parts)
        device = search.device
        current = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device)
        side.wait_stream(current)
        self.graph = torch.cuda.CUDAGraph()
        # the function may draw numbers, in the warm-up and while the graph is recorded
        with torch.random.fork_rng(devices=[device.index], device_type="cuda"):
            try:
                with torch.no_grad():
                    with torch.cuda.stream(side):
                        # warm-up: with no search running, a step sizes what it uses and changes nothing but these words
                        control = search._search_arrays["control"]
                        saved = control.clone(), [
                            (p.set_arrays["batch_control"].clone(),
                             None if p.kept_sizes is None else p.kept_sizes.clone()) for p in parts]
                        control[:, base._STATUS] = 1
                        for p in parts:
                            p.set_arrays["batch_control"].zero_()
                        try:
                            for _ in range(2):
                                for part, arrays in zip(parts, bound):
                                    search._step_part(part, fn, arrays)
                        finally:
                            control.copy_(saved[0])
                            for p, (words, sizes) in zip(parts, saved[1]):
                                p.set_arrays["batch_control"].copy_(words)
                                if sizes is not None:
                                    p.kept_sizes.copy_(sizes)
            finally:
                current.wait_stream(side)
            # under a caller's autocast the graph casts the weights itself, at every replay
            torch.clear_autocast_cache()
            try:
                # thread_local: CUDA work of the process's other threads cannot invalidate the capture
                # (the searches' device is made current: torch.cuda.graph synchronizes the current device)
                with torch.cuda.device(search.device), torch.no_grad(), torch.cuda.graph(
                        self.graph, stream=side, capture_error_mode="thread_local"):
                    for _ in range(steps):
                        for part, arrays in zip(parts, bound):
                            search._step_part(part, fn, arrays)
                    for native in natives:
                        native.retain(side.cuda_stream)
            finally:
                torch.clear_autocast_cache()
        written = [*search._search_arrays.values(), *search._scratch.values()]
        for p in parts:
            written += p.set_arrays.values()
            if p.kept_sizes is not None:
                written.append(p.kept_sizes)
        self._written = written

    def _current(self) -> None:
        if self.search._signature(self.search._parts) != self._signature:
            raise self.search._error("the searches changed since the capture (the instances of each domain, whether "
                                     "goals were given, or obs_capacities): capture again")

    def replay(self) -> None:
        """Runs the captured steps on torch's current stream of the searches' device."""
        with self.search._exclusive():
            self.search._started()
            self._current()
            torch.autograd.graph.increment_version(self._written)
            with torch.cuda.device(self.search.device):
                self.graph.replay()

    def run(self, task_ids: Any = None, states: Any = None, goals: Any = None,
            check_every: Optional[int] = None) -> BatchSearchResult:
        """``search.reset(task_ids, states, goals)``, then :meth:`replay` until no search runs, then ``result()``.
        ``check_every``: the steps after which the loop reads whether searches still run (a wait; default: every
        replay)."""
        check_every = self.steps if check_every is None else _whole(check_every, "check_every", 1)
        self.search.reset(task_ids, states, goals)
        self._current()
        replays = -(-check_every // self.steps)
        while self.search.running:
            for _ in range(replays):
                self.replay()
        return self.search.result()

    def __repr__(self) -> str:
        return f"CapturedBatchSearch(steps={self.steps}, search={self.search!r})"
