"""IW(1) lookaheads with torch, on the CPU and on CUDA: :class:`IwLookahead` and :class:`CapturedIwLookahead` (use them
through :mod:`mymyr.rl.torch`)."""

from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from mymyr._core._rl import TaskSuite, ThreadPool
from mymyr._waits import capturing_on, host_wait, to_device, to_numpy, wait_scope
from mymyr.rl import _lookahead as base
from mymyr.rl._lookahead import _error, _number
from mymyr.rl._search import BatchPaths, BatchSearchResult, _Part

from . import _ops, _search, _search_ops

__all__ = ["CapturedIwLookahead", "IwLookahead"]

_READ_EVERY = 4  # the steps after which a loop on a device reads whether trees still run


class _Engine(_search.BatchSearch, base._Engine):
    """The searches of a lookahead with torch tensors."""

    _name = "IwLookahead"

    def _allocate_tensors(self) -> None:
        super()._allocate_tensors()
        self._identity = torch.arange(self.searches, device=self.device)

    def _release(self, handle: int) -> None:
        _ops.unregister(handle)
        self._handles.discard(handle)


class IwTrees(base.IwTrees):
    """:class:`mymyr.rl.IwTrees` of tensors on the lookahead's device (``states`` int64, the words' bits). On a CUDA
    device :meth:`paths` and :meth:`horizon` wait for nothing and capture into CUDA graphs; :meth:`check` waits."""

    def __repr__(self) -> str:
        if self._look.device.type == "cuda":  # reads nothing
            return f"IwTrees({len(self)} trees on {self._look.device})"
        return super().__repr__()

    def check(self) -> None:
        call, why = "IwTrees.check", "the statuses"
        with wait_scope(call, why):
            self._raise_failed(*(to_numpy(call, why, x) for x in (self.status, self._reason, self.search)))

    def paths(self, node: Any, max_length: int) -> BatchPaths:
        self._current("paths")
        steps = _number(max_length, "max_length", 0)
        device = self._look.device
        B = len(self)
        if not isinstance(node, Tensor) or node.device != device or tuple(node.shape) != (B,) \
                or node.is_floating_point() or node.is_complex() or node.dtype == torch.bool:
            raise _error(f"node must be a tensor of integers [{B}] on {device}, one per tree")
        L = self.binding.shape[2]
        nodes = (node.clamp(-1, 0x7FFFFFFF) if node.dtype == torch.int64 else node).to(torch.int32)
        engine = self._look._engine
        with engine._exclusive():
            schema = torch.zeros((B, steps), dtype=torch.int32, device=device)
            index = torch.zeros_like(schema)
            replaced = torch.zeros_like(schema)
            binding = torch.zeros((B, steps, L), dtype=torch.int32, device=device)
            length = torch.zeros(B, dtype=torch.int32, device=device)
            handle, tensors = self._part.arrays
            _search_ops.batch_search_paths(handle, tensors, nodes.contiguous(), schema, binding, index,
                                           length, replaced)
        return BatchPaths(schema, binding, index, length)

    def horizon(self) -> Any:
        from mymyr.encoding import HorizonView

        self._current("horizon")
        self._numeric_refused()
        device = self.parent.device
        B, N = self.parent.shape
        M, L = B * N, self.binding.shape[2]
        node_offsets = functional.pad(torch.cumsum(self.count, 0, dtype=torch.int32), (1, 0))
        edge_offsets = node_offsets - torch.arange(B + 1, dtype=torch.int32, device=device)
        rows = torch.arange(M, dtype=torch.int32, device=device)

        def graphs(offsets: Tensor) -> Tensor:
            return torch.searchsorted(offsets[1:].contiguous(), rows, right=True).clamp(max=B - 1)

        g = graphs(node_offsets)
        k = torch.where(rows < node_offsets[B], rows - node_offsets.index_select(0, g), 0)
        nodes = self.states.reshape(M, self.states.shape[2]).index_select(0, g * N + k)
        eg = graphs(edge_offsets)
        live = rows < edge_offsets[B]
        dst = torch.where(live, rows - edge_offsets.index_select(0, eg) + 1, 0)
        at = eg * N + dst
        if device.type == "cpu":  # (the host encoders take edge arrays of exactly the live edges)
            count = int(edge_offsets[B])
            live, dst, at = live[:count], dst[:count], at[:count]
        return HorizonView(
            nodes, node_offsets, edge_offsets,
            torch.where(live, self.parent.reshape(M).index_select(0, at), 0),
            dst,
            torch.where(live, self.schema.reshape(M).index_select(0, at), 0),
            torch.where(live[:, None], self.binding.reshape(M, L).index_select(0, at), 0),
            self.task_ids.to(torch.int32).contiguous(),
            self._truncated().to(torch.uint8))


class IwLookahead(base.IwLookahead):
    """:class:`mymyr.rl.IwLookahead` with torch tensors, on the CPU or a CUDA device (``device``, default ``"cuda"``)::

        look = mymyr.rl.torch.IwLookahead(table, searches=1024, max_nodes=256)
        trees = look(states, task_ids, steps=64)
        view = trees.horizon()

    The arguments, the trees and their paths are those of the NumPy lookahead, byte for byte, on every device. On a CUDA
    device, with ``states``, ``task_ids`` and ``goals`` tensors there (or None), a lookahead of a table or of a suite of
    one domain waits for nothing: with ``steps`` it captures into a CUDA graph, without it the loop reads every few steps
    whether trees still run. A start whose instance is unknown, or whose state or goal mask sets atoms that its instance
    does not have, then has status FAILED (:meth:`mymyr.rl.IwTrees.check`). Host inputs, and a suite of several domains,
    are checked and split on the host, with a wait. A table whose expansion needs the host (CPU-fallback schemas, axioms
    with numeric comparisons, numeric rows of more than 64 words, numeric instances of more than 512 objects) is stepped
    with a wait in each step; ``pool`` applies to ``device="cpu"`` only.

    A call under a CUDA graph capture of your own needs ``steps``, one call before the capture (which sizes the scratch)
    and the lookahead alive as long as the graph; :meth:`capture` does all of it."""

    _engine_class = _Engine

    def __init__(self, table: Any, *, searches: int = 1024, max_nodes: int = 1024, root_successors: bool = True,
                 stop_at_goal: bool = True, max_depth: Optional[int] = None, parents: Optional[int] = None,
                 successors: Optional[int] = None, pool: Optional[ThreadPool] = None, device: Any = "cuda") -> None:
        self._engine = self._engine_class(table, "iw", device=device, searches=searches, max_nodes=max_nodes,
                                          root_successors=root_successors, stop_at_goal=stop_at_goal,
                                          max_depth=max_depth, parents=parents, successors=successors, pool=pool)

    device = property(lambda self: self._engine.device)

    # ------------------------------------------------------------------------------------------ calls

    def __call__(self, states: Any = None, task_ids: Any = None, goals: Any = None, *,
                 steps: Optional[int] = None) -> Any:
        if steps is not None:
            steps = _number(steps, "steps", 0)
        engine = self._engine
        capturing = engine._cuda and capturing_on(engine.device)
        if capturing and steps is None:
            raise _error("under a CUDA graph capture give steps=: a loop until no tree runs reads the device")
        with engine._exclusive():
            why = self._host_reason(states, task_ids, goals)
            if why is None:
                self._start_device(*self._prepared(states, task_ids, goals))
            elif capturing:
                raise _error(f"under a CUDA graph capture a lookahead starts on the device, but {why}")
            else:
                engine._reset(task_ids, states, goals)
            self._loop(steps)
            return self._result(engine._parts, engine._order_tensor, engine._has_goals)

    def _host_reason(self, states: Any, task_ids: Any, goals: Any) -> Optional[str]:
        """Why the starts go through the host; None: they are read on the device."""
        engine = self._engine
        if not engine._cuda:
            return "it runs on the CPU"
        if len(engine._domains) > 1:
            return ("a suite of several domains splits the starts on the host; use capture(), or one lookahead per "
                    "domain")
        for name, value in (("states", states), ("task_ids", task_ids), ("goals", goals)):
            values = value if name == "goals" and isinstance(value, (list, tuple)) else (value,)
            if any(v is not None and not (isinstance(v, Tensor) and v.device == engine.device) for v in values):
                return f"{name} is not a tensor on {engine.device}"
        return engine._natives[0].start_unsupported(goals is not None) or None

    def _words(self, value: Any, name: str, width: Optional[int]) -> Tensor:
        """Rows of 64-bit words [B, width] from int64 rows, or int32 halves [B, 2 width]."""
        B = self.searches
        if isinstance(value, Tensor) and value.dim() == 2 and value.shape[0] == B:
            if value.dtype == torch.int32 and value.shape[1] % 2 == 0:
                value = value.contiguous().view(torch.int64)
            if value.dtype == torch.int64 and width in (None, value.shape[1]):
                return value.contiguous()
        shape = f"[{B}, words]" if width is None else f"[{B}, {width}]"
        got = f"{value.dtype} {list(value.shape)}" if isinstance(value, Tensor) else type(value).__name__
        raise _error(f"{name} must be a tensor of state words {shape} (int64, or int32 halves), not {got}")

    def _prepared(self, states: Any, task_ids: Any, goals: Any) -> tuple:
        """The device inputs of a start as the engine reads them: (ids int32 [B], states, goal_pos, goal_neg)."""
        engine = self._engine
        table = engine.table
        B = self.searches
        ids = None
        if task_ids is None:
            if len(table) != 1:
                raise _error(f"a table of {len(table)} instances needs task_ids, one per search")
        else:
            if not isinstance(task_ids, Tensor) or tuple(task_ids.shape) != (B,) or task_ids.is_floating_point() \
                    or task_ids.is_complex() or task_ids.dtype == torch.bool:
                raise _error(f"task_ids must be integers [{B}], one per search")
            # (widened first: -1 wraps in an unsigned type. An id that int32 does not hold stays unknown.)
            ids = task_ids.to(torch.int64).clamp(-1, len(table)).to(torch.int32).contiguous()
        rows = None if states is None else self._words(states, "states", engine._search_arrays["states"].shape[2])
        pos = neg = None
        if goals is not None:
            if not isinstance(goals, (list, tuple)) or len(goals) != 2:
                raise _error("goals must be a pair (goal_pos, goal_neg) of masks over the fluent atoms")
            pos = self._words(goals[0], "goal_pos", None)
            neg = self._words(goals[1], "goal_neg", pos.shape[1])
        return ids, rows, pos, neg

    def _start_device(self, ids: Optional[Tensor], rows: Optional[Tensor], pos: Optional[Tensor],
                      neg: Optional[Tensor]) -> None:
        """Starts the searches of a table (or of a suite of one domain) from device memory, without a wait."""
        engine = self._engine
        part = engine._domains[0]
        B = self.searches
        if part.arrays is None or (part.begin, part.end) != (0, B):
            old = part.arrays
            part.begin, part.end = 0, B
            part.arrays = engine._bind(part, np.arange(B))
            if old is not None:
                engine._release(old[0])
        part.sync = bool(engine._natives[0].async_unsupported(engine.parents))
        engine._generation += 1
        engine._parts, engine._order, engine._places = [part], np.arange(B), np.arange(B)
        engine._order_tensor = engine._places_tensor = engine._identity
        engine._has_goals = pos is not None
        # copies: an input can be a view of the trees of an earlier call, which the start clears before it reads
        rows, pos, neg = (None if x is None else x.clone() for x in (rows, pos, neg))
        self._start_part(part, ids, rows, pos, neg)

    def _start_part(self, part: Any, ids: Optional[Tensor], rows: Optional[Tensor], pos: Optional[Tensor],
                    neg: Optional[Tensor]) -> None:
        handle, tensors = part.arrays
        words = 0 if rows is None else rows.shape[1] - self._engine.table.numeric_words
        _search_ops.batch_search_start(handle, tensors, ids, rows, words, pos, neg)

    def _step(self, parts: list, has_goals: bool) -> None:
        for part in parts:
            handle, tensors = part.arrays
            advance = _search_ops.batch_search_advance_sync if part.sync else _search_ops.batch_search_advance
            advance(handle, tensors, has_goals)

    def _loop(self, steps: Optional[int]) -> None:
        engine = self._engine
        parts, goals = engine._parts, engine._has_goals
        if steps is not None:
            for _ in range(steps):
                self._step(parts, goals)
            return
        while engine.running:
            for _ in range(_READ_EVERY if engine._cuda else 1):
                self._step(parts, goals)

    def _result(self, parts: list, order: Tensor, has_goals: bool) -> Any:
        by_domain = {part.domain: self._trees(part, order, has_goals) for part in parts}
        domains = len(self._engine._domains)
        if domains == 1:
            return by_domain[0]
        return tuple(by_domain.get(d) for d in range(domains))

    def _trees(self, part: Any, order: Tensor, has_goals: bool) -> IwTrees:
        engine = self._engine
        block = slice(part.begin, part.end)
        arrays = {name: a[block] for name, a in engine._search_arrays.items()}
        control, flags = arrays["control"], arrays["flags"]
        ids = arrays["task_ids"]
        ids = (engine._local_ids.index_select(0, ids.long()) if isinstance(engine.table, TaskSuite) else ids.clone())
        words = part.table.words
        goals = tuple(arrays[name][:, :words].clone() for name in ("goal_pos", "goal_neg")) if has_goals else None
        return IwTrees(self, part, {
            "states": engine._domain_rows(part, arrays["states"]), "parent": arrays["parent"],
            "schema": arrays["schema"], "binding": arrays["binding"], "index": arrays["index"],
            "depth": arrays["depth"], "flags": flags, "goal": ((flags & base._GOAL_FLAG) != 0).to(torch.uint8),
            "count": control[:, base._NODES].clone(), "status": control[:, base._STATUS].to(torch.uint8),
            "expanded": control[:, base._EXPANDED].clone(), "generated": control[:, base._GENERATED].clone(),
            "reason": control[:, base._REASON].clone(), "task_ids": ids, "goals": goals,
            "search": order[block].to(torch.int32),
        })

    # ------------------------------------------------------------------------------------------ capture

    def capture(self, states: Any = None, task_ids: Any = None, goals: Any = None, *,
                steps: int) -> "CapturedIwLookahead":
        """A lookahead of ``steps`` steps as one CUDA graph (:class:`CapturedIwLookahead`), whose calls take the inputs
        that are given here (None where they are None here), as tensors on the device of the same shapes, and wait for
        nothing. A suite of several domains needs ``task_ids``, which fix how many searches each domain has; a later
        start of an instance of another domain's block has status FAILED. ValueError on the CPU and for a table whose
        expansion or goals need the host."""
        engine = self._engine
        if not engine._cuda:
            raise _error("capture: CUDA graphs capture lookaheads on a CUDA device, and this one runs on the CPU")
        steps = _number(steps, "steps", 0)
        if capturing_on(engine.device):
            raise _error("capture: a graph is being captured already; call the lookahead with steps= in it")
        with engine._exclusive():
            return CapturedIwLookahead(self, states, task_ids, goals, steps)


class CapturedIwLookahead:
    """A lookahead of a fixed number of steps captured into one CUDA graph, made by :meth:`IwLookahead.capture`.

    A call copies its inputs into the graph's buffers and launches it on torch's current stream, without a wait. It
    returns the same :class:`IwTrees` every time, whose tensors the graph writes. It holds the lookahead."""

    def __init__(self, look: IwLookahead, states: Any, task_ids: Any, goals: Any, steps: int) -> None:
        engine = look._engine
        self.look, self.steps = look, steps
        device, B = engine.device, look.searches
        table = engine.table
        several = len(engine._domains) > 1
        given = [states, task_ids] + list(goals if isinstance(goals, (list, tuple)) else (goals,))
        if any(v is not None and not (isinstance(v, Tensor) and v.device == device) for v in given):
            raise _error(f"capture: states, task_ids and goals must be tensors on {device}, or None")
        if several and task_ids is None:
            raise _error("capture: a suite of several domains needs task_ids, which fix the searches of each domain")
        inputs = look._prepared(states, task_ids, goals)
        # the input buffers: what the graph reads
        self._inputs = tuple(None if x is None else x.clone() for x in inputs)
        parts = []
        if several:
            call, why = "IwLookahead.capture", "the domains of the starts"
            with wait_scope(call, why):
                ids = to_numpy(call, why, task_ids).reshape(B)
                if ids.min(initial=0) < 0 or ids.max(initial=0) >= len(table):
                    raise _error(f"capture: task_ids must be in [0, {len(table)})")
                domain_of = np.asarray(table.domain_of, np.int64)
                counts = np.bincount(domain_of[ids], minlength=len(engine._domains))
                domain_of = to_device(call, why, domain_of, device)
        else:
            domain_of, counts = None, [B]
        begin = 0
        for part, count in zip(engine._domains, counts):
            if not count:
                continue
            own = _Part(part.domain, part.table, None)
            own.pad, own.set_arrays = part.pad, part.set_arrays
            own.begin, own.end = begin, begin + int(count)
            begin = own.end
            parts.append(own)
        # engines of the graph's own, whose scratch no eager call moves
        self._natives = [engine._native(engine._arguments, part.domain) for part in parts]
        for part, native in zip(parts, self._natives):
            why = native.async_unsupported(engine.parents) or native.start_unsupported(goals is not None)
            if why:
                raise _error(f"capture: these lookaheads need the host: {why}; call the lookahead itself")
            part.sync = False
            part.arrays = engine._bind(part, np.arange(B), native)  # (the handles stay, for paths())
        self._parts, self._domain_of = parts, domain_of
        self._shapes = self._signature(inputs)

        host_wait("IwLookahead.capture", "a CUDA graph capture begins with an idle device")
        current = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device)
        side.wait_stream(current)
        engine._generation += 1  # (the arrays of earlier trees are written)
        try:
            with torch.no_grad(), torch.cuda.stream(side):
                for _ in range(2):  # warm-up: sizes what the steps use
                    self._body()
        finally:
            current.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        # thread_local: CUDA work of the process's other threads cannot invalidate the capture
        with torch.cuda.device(device), torch.no_grad():  # (torch.cuda.graph synchronizes the current device)
            with torch.cuda.graph(self.graph, stream=side, capture_error_mode="thread_local"):
                self.trees = self._body()
                for native in self._natives:
                    native.retain(side.cuda_stream)
        each = self.trees if isinstance(self.trees, tuple) else (self.trees,)
        written = [*engine._search_arrays.values(), *engine._scratch.values(), *(x for x in self._inputs
                                                                                if x is not None)]
        for part in parts:
            written += part.set_arrays.values()
        for trees in (t for t in each if t is not None):
            written += [trees.goal, trees.count, trees.status, trees.expanded, trees.generated, trees.task_ids,
                        trees.search, *(trees.goals or ())]
        self._written = written
        self._trees_each = [t for t in each if t is not None]

    def _body(self) -> Any:
        """The captured work: the start from the buffers, the steps and the trees."""
        look, engine = self.look, self.look._engine
        ids, rows, pos, neg = self._inputs
        B = look.searches
        order = engine._identity
        if self._domain_of is not None:  # the searches by domain, stably
            domain = self._domain_of.index_select(0, ids.long().clamp(0, len(engine.table) - 1))
            places = torch.zeros(B, dtype=torch.int64, device=engine.device)
            offset = torch.zeros((), dtype=torch.int64, device=engine.device)
            for d in range(len(engine._domains)):
                mine = domain == d
                places = torch.where(mine, offset + torch.cumsum(mine, 0) - 1, places)
                offset = offset + mine.sum()
            order = torch.zeros(B, dtype=torch.int64, device=engine.device).scatter(0, places, engine._identity)
        for part in self._parts:
            def take(x: Optional[Tensor], part: Any = part) -> Optional[Tensor]:
                if x is None or self._domain_of is None:
                    return x
                return x.index_select(0, order[part.begin:part.end]).contiguous()

            look._start_part(part, take(ids), take(rows), take(pos), take(neg))
        for _ in range(self.steps):
            look._step(self._parts, pos is not None)
        return look._result(self._parts, order, pos is not None)

    @staticmethod
    def _signature(inputs: tuple) -> tuple:
        return tuple(None if x is None else tuple(x.shape) for x in inputs)

    def __call__(self, states: Any = None, task_ids: Any = None, goals: Any = None) -> Any:
        look, engine = self.look, self.look._engine
        inputs = look._prepared(states, task_ids, goals)
        if self._signature(inputs) != self._shapes:
            raise _error("a captured lookahead takes the inputs of its capture: states, task_ids and goals given where "
                         "they were given there, with the same shapes")
        with engine._exclusive():
            for buffer, value in zip(self._inputs, inputs):
                if buffer is not None:
                    buffer.copy_(value)
            torch.autograd.graph.increment_version(self._written)
            engine._generation += 1
            with torch.cuda.device(engine.device):
                self.graph.replay()
            for trees in self._trees_each:
                trees._generation = engine._generation
        return self.trees

    def __repr__(self) -> str:
        return f"CapturedIwLookahead(steps={self.steps}, look={self.look!r})"
