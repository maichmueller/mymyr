"""IW(1) lookaheads of a batch of states: :class:`IwLookahead` (use it through :mod:`mymyr.rl`)."""

from typing import Any, Optional

import numpy as np

from mymyr._core._rl import TaskSuite, ThreadPool
from mymyr.rl._ops import require_deterministic
from mymyr.rl._search import (_LEAST_SUCCESSORS, _MOST, _NOT_INT32, _NOT_INT32_MESSAGE, _PARENTS,
                              _SUCCESSORS_PER_PARENT, BatchPaths, BatchSearch, BatchSearchResult, _Part, _readonly,
                              _whole)

__all__ = ["IwLookahead", "IwTrees"]

# rl::batch_search::Control
_STATUS, _NODES, _EXPANDED, _GENERATED, _REASON = 0, 1, 5, 6, 15
# why a search failed (rl::batch_search::Failure)
_SUCCESSORS, _TABLE, _START = 2, 3, 5
_GOAL_FLAG = 2  # search::TreeNodeFlag::Goal
_WIDEST = 1024  # the most parents of one tree in one step


def _error(message: str) -> ValueError:
    return ValueError(f"mymyr: IwLookahead: {message}")


def _number(value: Any, name: str, least: int, most: int = _MOST) -> int:
    return _whole(value, name, least, most, of="IwLookahead")


def failure(reason: int, successors: int, max_nodes: int) -> str:
    """Why a lookahead has status FAILED."""
    return {
        _SUCCESSORS: f"a state has more than successors={successors} successors; pass a larger successors=",
        _TABLE: (f"the start has more successors than the table of a tree of max_nodes={max_nodes} has room for; pass "
                 "a larger max_nodes=, or root_successors=False"),
        _START: ("the start state or its task id is invalid: a task id outside the table or of another domain than at "
                 "the capture, or atoms that its instance does not have"),
    }[reason]


class _Engine(BatchSearch):
    """The searches of a lookahead: those of :class:`mymyr.rl.BatchSearch` with its IW rule, which takes no values."""

    _error = staticmethod(_error)

    def __init__(self, table: Any, algorithm: str = "iw", *, searches: int = 1024, max_nodes: int = 1024,
                 root_successors: bool = True, stop_at_goal: bool = True, max_depth: Optional[int] = None,
                 parents: Optional[int] = None, successors: Optional[int] = None,
                 pool: Optional[ThreadPool] = None) -> None:
        from mymyr import rl

        searches = _number(searches, "searches", 1)
        max_nodes = _number(max_nodes, "max_nodes", 1)
        if searches * max_nodes > _MOST:
            raise _error(f"searches * max_nodes must be at most 2**31 - 1, not {searches * max_nodes}")
        if max_depth is not None:
            max_depth = _number(max_depth, "max_depth", 0)
        if not isinstance(table, (rl.TaskSuite, rl.TaskTable)):
            table = rl.as_table(table)
        require_deterministic(table, "IwLookahead")
        options = (1.0, True, None, max_depth, True, bool(root_successors), bool(stop_at_goal))
        most = min(_WIDEST, max_nodes)  # the parents of one tree in one step

        def width(parents: int) -> int:
            return min(most, max(1, parents // searches))

        if parents is None:
            # (a tree takes at most `most` of them)
            parents = min(searches * min(16, most), _PARENTS)
            parents = self._fit_parents(table, algorithm, "state", searches, width(parents), max_nodes, parents,
                                        options)
        else:
            parents = _number(parents, "parents", 1)
        successors = (min(max(_SUCCESSORS_PER_PARENT * parents, _LEAST_SUCCESSORS), _MOST) if successors is None
                      else _number(successors, "successors", 1))

        self.table = table
        self.algorithm, self.scores = algorithm, "state"
        self.searches, self.width, self.max_states = searches, width(parents), max_nodes
        self.parents, self.successors, self.evaluations = parents, successors, parents
        self.root_successors, self.stop_at_goal, self.max_depth = bool(root_successors), bool(stop_at_goal), max_depth
        self._rows = 1
        arguments = (table, algorithm, "state", searches, self.width, max_nodes, parents, successors, parents,
                     *options)
        self._setup(arguments, pool, None, None)


class IwTrees:
    """The trees of an :class:`IwLookahead`, one per start: B trees of N = ``max_nodes`` rows. Node 0 is the start, node
    ids are the order in which the nodes entered the tree, and the rows past ``count`` are zero with parent -1.

    - ``states``: the state rows [B, N, W] (the table's atom words, then its numeric words).
    - ``parent``, ``schema``, ``index``, ``depth``: int32 [B, N], and ``binding``: int32 [B, N, L]: the node that a node
      was reached from, and the action that reached it (its schema, objects and position among the parent's successors).
    - ``goal``: uint8 [B, N], whether the node satisfies the goal; ``flags``: uint8 [B, N], the bits of
      :class:`mymyr.search.TreeNodeFlag`.
    - ``count`` int32 [B]: the nodes of each tree; ``status`` uint8 [B], a status of
      :class:`mymyr.rl.BatchSearchResult`: SOLVED, EXHAUSTED (the tree is complete), OUT_OF_STATES (the tree is full),
      UNSOLVABLE, FAILED, or RUNNING after a lookahead of a fixed number of steps that did not finish; SOLVED and
      UNSOLVABLE occur only with ``stop_at_goal``: a tree is SOLVED once the nodes before its first goal node are
      expanded (``goal`` tells the goal nodes whatever the status); ``expanded``, ``generated`` int32 [B].
    - ``task_ids`` int32 [B]: the instance of each tree; ``goals``: the masks ``(goal_pos, goal_neg)`` [B, words] that
      the lookahead was given, else None; ``search`` int32 [B]: the position of each tree's start in the call's batch.

    The arrays of nodes are views of the lookahead's memory, which its next call overwrites: copy what is kept. The
    arrays of the trees and ``goals`` are copies."""

    def __init__(self, look: Any, part: _Part, fields: dict) -> None:
        self._look, self._part = look, part
        self._generation = look._engine._generation
        self._reason = fields.pop("reason")
        for name, value in fields.items():
            setattr(self, name, value)

    def __len__(self) -> int:
        return len(self.parent)

    @property
    def domain(self) -> int:
        """The domain of the trees' instances in a suite (``suite.tables[domain]``), 0 for a table."""
        return self._part.domain

    def __repr__(self) -> str:
        counts = {name: int((self.status == getattr(BatchSearchResult, name)).sum())
                  for name in ("RUNNING", "SOLVED", "EXHAUSTED", "OUT_OF_STATES", "FAILED", "UNSOLVABLE")}
        shown = ", ".join(f"{name.lower()}={n}" for name, n in counts.items() if n)
        return f"IwTrees({len(self)} trees of {int(self.count.sum())} nodes: {shown})"

    def _current(self, what: str) -> None:
        if self._generation != self._look._engine._generation:
            raise _error(f"{what} reads the lookahead's memory, which a later call has replaced; call it before")

    def _raise_failed(self, status: np.ndarray, reason: np.ndarray, search: np.ndarray) -> None:
        failed = np.flatnonzero(status == BatchSearchResult.FAILED)
        if len(failed):
            i = int(failed[0])
            if int(reason[i]) == _NOT_INT32:
                raise OverflowError(_NOT_INT32_MESSAGE)
            why = failure(int(reason[i]), self._look.successors, self._look.max_nodes)
            raise _error(f"search {int(search[i])}: {why}")

    def check(self) -> None:
        """ValueError for the first tree with status ``FAILED``, saying why; OverflowError if a numeric value of a
        successor was not an int32 (on the CPU and on a waiting step, the call itself raises it)."""
        self._raise_failed(self.status, self._reason, self.search)

    def paths(self, node: Any, max_length: int) -> BatchPaths:
        """The actions from each start to ``node`` [B] of its tree (-1: no move) as arrays of ``max_length`` steps
        (:class:`mymyr.rl.BatchPaths`), for ``BatchedEnv.step_path``. A longer path gives its first ``max_length``
        actions; ``length`` is that of the whole path."""
        self._current("paths")
        steps = _number(max_length, "max_length", 0)
        node = np.asarray(node)
        B = len(self)
        if node.shape != (B,) or node.dtype.kind not in "iu":
            raise _error(f"node must be integers [{B}], one per tree, not {node.dtype} {list(node.shape)}")
        engine = self._look._engine
        with engine._exclusive():
            L = self.binding.shape[2]
            schema, index = np.zeros((B, steps), np.int32), np.zeros((B, steps), np.int32)
            binding, length = np.zeros((B, steps, L), np.int32), np.zeros(B, np.int32)
            nodes = np.ascontiguousarray(np.clip(node, -1, 0x7FFFFFFF), np.int32)
            engine._engine.paths(self._part.arrays, nodes, schema, binding, index, length, steps)
        return BatchPaths(schema, binding, index, length)

    def horizon(self) -> Any:
        """The trees as a :class:`mymyr.encoding.HorizonView`, one horizon per tree, for a ``FlatHorizonEncoder`` (with
        ``goals=trees.goals`` when the lookahead was given goals): node k of graph g is node k of tree g, with an edge
        from its parent and the schema and objects of the action. The nodes of all trees are packed into rows of
        capacity B * N, which ``node_offsets`` delimits; ``edge_offsets`` delimits the edges."""
        from mymyr.encoding import HorizonView

        self._current("horizon")
        self._numeric_refused()
        B, N = self.parent.shape
        M, L = B * N, self.binding.shape[2]
        node_offsets = np.zeros(B + 1, np.int32)
        np.cumsum(self.count, out=node_offsets[1:])
        edge_offsets = node_offsets - np.arange(B + 1, dtype=np.int32)
        rows = np.arange(M)
        g = np.minimum(np.searchsorted(node_offsets[1:], rows, side="right"), B - 1)
        k = np.where(rows < node_offsets[B], rows - node_offsets[g], 0)
        nodes = self.states.reshape(M, -1)[g * N + k]
        eg = np.minimum(np.searchsorted(edge_offsets[1:], rows, side="right"), B - 1)
        live = rows < edge_offsets[B]
        dst = np.where(live, rows - edge_offsets[eg] + 1, 0)
        at = (eg * N + dst)[:int(edge_offsets[B])]  # (the host encoders take edge arrays of exactly the live edges)
        return HorizonView(
            nodes, node_offsets, edge_offsets,
            self.parent.reshape(M)[at].astype(np.int32),
            dst[:len(at)].astype(np.int32),
            self.schema.reshape(M)[at].astype(np.int32),
            self.binding.reshape(M, L)[at].astype(np.int32),
            np.array(self.task_ids, np.int32),
            self._truncated().astype(np.uint8))

    def _truncated(self) -> Any:
        """The trees that are not complete."""
        status = self.status
        return ((status == BatchSearchResult.OUT_OF_STATES) | (status == BatchSearchResult.RUNNING)
                | (status == BatchSearchResult.FAILED))

    def _numeric_refused(self) -> None:
        if self._part.table.numeric_words:
            raise ValueError("mymyr: encoding: horizon encodings do not encode numeric state rows")


class IwLookahead:
    """IW(1) from B states at once: from each start a tree of at most ``max_nodes`` states, breadth first, that keeps a
    successor only if it has an atom that no state of the tree has had::

        look = mymyr.rl.IwLookahead(table, searches=1024, max_nodes=256)
        trees = look(states, task_ids)
        path = trees.paths(node, max_length=16)

    Each tree is that of ``search.iw(max_width=1, tree="nodes")`` from its start, node for node: every distinct
    successor of the start enters the tree, and those without a new atom are not expanded. With
    ``root_successors=False`` it is that of ``search.iw_pass(1, tree="nodes")``: the start's successors are filtered as
    all others. ``stop_at_goal`` (default) ends a tree once the nodes before its first goal node are expanded;
    ``max_depth`` bounds the depth of the expanded nodes. A tree that fills ends with OUT_OF_STATES.

    ``table``: a ``TaskTable``, a ``TaskSuite`` or a ``Task``; ``searches``: B. A step expands at most ``parents`` nodes
    (default min(16 * searches, 65536)) and ``successors`` successor rows (default max(16 * parents, 65536)), shared
    over the trees; a tree takes at most min(1024, max_nodes, parents // searches) of them. These capacities change how
    many steps a lookahead takes and nothing about its trees. ``pool`` (a ``rl.ThreadPool``) runs the searches of a step
    in parallel. An object is used from one thread at a time."""

    _engine_class = _Engine

    def __init__(self, table: Any, *, searches: int = 1024, max_nodes: int = 1024, root_successors: bool = True,
                 stop_at_goal: bool = True, max_depth: Optional[int] = None, parents: Optional[int] = None,
                 successors: Optional[int] = None, pool: Optional[ThreadPool] = None) -> None:
        self._engine = self._engine_class(table, searches=searches, max_nodes=max_nodes,
                                          root_successors=root_successors, stop_at_goal=stop_at_goal,
                                          max_depth=max_depth, parents=parents, successors=successors, pool=pool)

    table = property(lambda self: self._engine.table)
    searches = property(lambda self: self._engine.searches, doc="B.")
    max_nodes = property(lambda self: self._engine.max_states, doc="N, the most nodes of a tree.")
    root_successors = property(lambda self: self._engine.root_successors)
    stop_at_goal = property(lambda self: self._engine.stop_at_goal)
    max_depth = property(lambda self: self._engine.max_depth)
    parents = property(lambda self: self._engine.parents, doc="The most nodes that one step expands.")
    successors = property(lambda self: self._engine.successors, doc="The most successor rows of one step.")
    width = property(lambda self: self._engine.width, doc="The most nodes of one tree that a step expands.")
    nbytes = property(lambda self: self._engine.nbytes, doc="The bytes of the arrays of the trees and of the steps.")

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(searches={self.searches}, max_nodes={self.max_nodes}, "
                f"root_successors={self.root_successors}, stop_at_goal={self.stop_at_goal}, parents={self.parents})")

    def __call__(self, states: Any = None, task_ids: Any = None, goals: Any = None, *,
                 steps: Optional[int] = None) -> Any:
        """The trees of the B starts ``states`` (state rows [B, W] or B States; default: the initial states) of the
        instances ``task_ids`` (int [B]; None for a table of one instance), to the goal masks
        ``(goals[0][i], goals[1][i])`` (default: the instances' goals, derived ones included): an :class:`IwTrees`, and
        for a suite of several domains a tuple of one per domain (None for a domain without a start).

        It steps until no tree runs; ``steps`` runs exactly that many steps, after which a tree that has not ended has
        status RUNNING and is a prefix of its full tree."""
        if steps is not None:
            steps = _number(steps, "steps", 0)
        engine = self._engine
        with engine._exclusive():
            engine._reset(task_ids, states, goals)
            if steps is None:
                while engine.running:
                    self._step()
            else:
                for _ in range(steps):
                    self._step()
            return self._result()

    def _step(self) -> None:
        for part in self._engine._parts:
            self._engine._engine.advance(part.arrays)

    def _result(self) -> Any:
        engine = self._engine
        by_domain = {part.domain: self._trees(part) for part in engine._parts}
        if len(engine._domains) == 1:
            return by_domain[0]
        return tuple(by_domain.get(d) for d in range(len(engine._domains)))

    def _trees(self, part: _Part) -> IwTrees:
        engine = self._engine
        block = slice(part.begin, part.end)

        def view(name: str) -> np.ndarray:
            return _readonly(engine._search_arrays[name][block])

        control = engine._search_arrays["control"][block]
        flags = view("flags")
        ids = engine._search_arrays["task_ids"][block]
        ids = np.asarray(engine.table.local_ids, np.int32)[ids] if isinstance(engine.table, TaskSuite) else ids.copy()
        goals = None
        if engine._has_goals:
            goals = tuple(engine._search_arrays[name][block, :part.table.words].copy()
                          for name in ("goal_pos", "goal_neg"))
        return IwTrees(self, part, {
            "states": engine._domain_rows(part, engine._search_arrays["states"][block]),
            "parent": view("parent"), "schema": view("schema"), "binding": view("binding"), "index": view("index"),
            "depth": view("depth"), "flags": flags, "goal": ((flags & _GOAL_FLAG) != 0).astype(np.uint8),
            "count": control[:, _NODES].astype(np.int32), "status": control[:, _STATUS].astype(np.uint8),
            "expanded": control[:, _EXPANDED].astype(np.int32),
            "generated": control[:, _GENERATED].astype(np.int32), "reason": control[:, _REASON].copy(),
            "task_ids": ids, "goals": goals, "search": np.array(engine._order[block], np.int32),
        })
