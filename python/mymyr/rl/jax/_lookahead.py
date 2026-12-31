"""IW(1) lookaheads with JAX, on the CPU and on CUDA: :class:`IwLookahead` and :class:`IwTrees` (use them through
:mod:`mymyr.rl.jax`)."""

from collections.abc import Callable
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

import mymyr.rl
from mymyr._core._rl import TaskSuite, ThreadPool
from mymyr._waits import to_numpy, wait_scope
from mymyr.rl import _lookahead as base
from mymyr.rl import _search as base_search
from mymyr.rl._lookahead import _error, _number
from mymyr.rl._search import BatchPaths, BatchSearchResult

from . import _search
from ._search import _halves, _traced
from ._varying import renews_empty_arrays, varying

__all__ = ["IwLookahead", "IwTrees"]


def _unbatched(function: Callable[..., Any]) -> Callable[..., Any]:
    """``function``, a lookahead over arrays, which ``jax.vmap`` cannot map."""
    mapped = jax.custom_batching.custom_vmap(function)

    @mapped.def_vmap
    def _(size: int, in_batched: Any, *args: Any) -> Any:
        raise _error("the lookahead is already a batch (searches=B): jax.vmap does not map it; make an IwLookahead with "
                     "more searches")

    return mapped


class _Engine(_search.BatchSearch, base._Engine):
    """The searches of a lookahead with JAX arrays."""

    _whole_step = True


class IwTrees:
    """:class:`mymyr.rl.IwTrees` of JAX arrays on the lookahead's device, a pytree. ``states`` and ``goals`` are uint32
    halves (``states`` [B, N, 2 W], low first). The arrays are values: a later call leaves them as they are.
    :meth:`tree` gives the trees as the input of a horizon encoder."""

    __slots__ = ("_look", "domain", "_has_goals", "_arrays", "search")

    def __init__(self, look: "IwLookahead", domain: int, has_goals: bool, arrays: tuple, search: Any) -> None:
        self._look, self.domain, self._has_goals = look, domain, has_goals
        self._arrays = arrays  # the engine's arrays of the trees
        self.search = search

    def _array(self, name: str) -> jax.Array:
        return self._arrays[self._look._engine._places_of["search"][name]]

    def __len__(self) -> int:
        return self._array("parent").shape[0]

    def __repr__(self) -> str:
        return f"IwTrees({len(self)} trees on {self._look.device})"

    parent = property(lambda self: self._array("parent"))
    schema = property(lambda self: self._array("schema"))
    binding = property(lambda self: self._array("binding"))
    index = property(lambda self: self._array("index"))
    depth = property(lambda self: self._array("depth"))
    flags = property(lambda self: self._array("flags"))
    goal = property(lambda self: ((self.flags & base._GOAL_FLAG) != 0).astype(jnp.uint8))
    count = property(lambda self: self._array("control")[:, base._NODES].astype(jnp.int32))
    status = property(lambda self: self._array("control")[:, base._STATUS].astype(jnp.uint8))
    expanded = property(lambda self: self._array("control")[:, base._EXPANDED].astype(jnp.int32))
    generated = property(lambda self: self._array("control")[:, base._GENERATED].astype(jnp.int32))

    @property
    def states(self) -> jax.Array:
        """uint32 [B, N, 2 W]: the state rows (the table's atom words, then its numeric words)."""
        engine = self._look._engine
        rows = self._array("states")  # [B, N, R, 2]
        table, own = engine.table, engine._domains[self.domain].table
        if isinstance(table, TaskSuite):
            suite_words = rows.shape[2] - table.numeric_words
            words, numeric = own.words, own.numeric_words
            if words != suite_words or numeric != table.numeric_words:
                rows = jnp.concatenate((rows[:, :, :words], rows[:, :, suite_words:suite_words + numeric]), axis=2)
        return rows.reshape(rows.shape[0], rows.shape[1], 2 * rows.shape[2])

    @property
    def task_ids(self) -> jax.Array:
        engine = self._look._engine
        ids = self._array("task_ids")
        if isinstance(engine.table, TaskSuite):
            ids = jnp.asarray(engine.table.local_ids, jnp.int32)[ids]
        return ids

    @property
    def goals(self) -> Optional[tuple]:
        if not self._has_goals:
            return None
        words = self._look._engine._domains[self.domain].table.words
        return tuple(x[:, :words].reshape(x.shape[0], 2 * words)
                     for x in (self._array("goal_pos"), self._array("goal_neg")))

    def check(self) -> None:
        """ValueError for the first tree with status ``FAILED``, saying why (on a device: a wait); OverflowError if a
        numeric value of a successor was not an int32."""
        status, reason = self.status, self._array("control")[:, base._REASON]
        if _traced(status):
            raise _error("check() reads the trees on the host; call it outside of traced functions")
        call, why = "IwTrees.check", "the statuses"
        with wait_scope(call, why):
            status, reason, search = (to_numpy(call, why, x) for x in (status, reason, self.search))
        failed = np.flatnonzero(status == BatchSearchResult.FAILED)
        if len(failed):
            i = int(failed[0])
            if int(reason[i]) == base._NOT_INT32:
                raise OverflowError(base._NOT_INT32_MESSAGE)
            raise _error(f"search {int(search[i])}: "
                         f"{base.failure(int(reason[i]), self._look.successors, self._look.max_nodes)}")

    def paths(self, node: Any, max_length: int) -> BatchPaths:
        """:meth:`mymyr.rl.IwTrees.paths` as JAX arrays, without a wait: the actions from each start to ``node`` [B] of
        its tree (-1: no move)."""
        steps = _number(max_length, "max_length", 0)
        node = jnp.asarray(node)
        B = len(self)
        if node.shape != (B,) or not jnp.issubdtype(node.dtype, jnp.integer):
            raise _error(f"node must be integers [{B}], one per tree, not {node.dtype} {list(node.shape)}")
        run = self._look._engine._paths_call(self.domain, B, steps)
        schema, binding, index, length, _ = run(*self._arrays, jnp.clip(node, -1, 0x7FFFFFFF).astype(jnp.int32))
        return BatchPaths(schema, binding, index, length)

    def tree(self, most: Optional[int] = None) -> dict:
        """The trees as the ``tree`` input of a horizon encoder (``mymyr.encoding.jax.encode(encoder, task_ids=
        trees.task_ids, inputs={"tree": trees.tree()})``), with room for ``most`` nodes (default ``max_nodes``) and
        ``most - 1`` edges per tree: node k of graph g is node k of tree g, with an edge from its parent and the schema
        and objects of the action. A tree with more nodes has count -1: it is invalid for the encoder (the batch's
        ``invalid_input``)."""
        engine = self._look._engine
        if engine._domains[self.domain].table.numeric_words:
            raise ValueError("mymyr: encoding: horizon encodings do not encode numeric state rows")
        N = self.parent.shape[1]
        most = N if most is None else _number(most, "most", 1, N)
        count = self.count
        fits = count <= most
        edges = jnp.where(fits, count - 1, -1)
        k = jnp.arange(1, most, dtype=jnp.int32)
        live = k < count[:, None]
        B = count.shape[0]
        return {
            "nodes": {"count": jnp.where(fits, count, -1), "state": self.states[:, :most]},
            "edges": {"count": edges, "src": jnp.where(live, self.parent[:, 1:most], 0),
                      "dst": jnp.broadcast_to(k, (B, most - 1)),
                      "actions": {"schema": jnp.where(live, self.schema[:, 1:most], 0),
                                  "binding": jnp.where(live[:, :, None], self.binding[:, 1:most], 0)}},
        }


jax.tree_util.register_pytree_node(
    IwTrees,
    lambda t: ((t._arrays, t.search), (t._look, t.domain, t._has_goals)),
    lambda aux, children: IwTrees(*aux, *children),
)


class IwLookahead:
    """:class:`mymyr.rl.IwLookahead` as a function of JAX arrays, on the CPU or a CUDA device (``device``, None: JAX's
    default device)::

        look = mymyr.rl.jax.IwLookahead(table, searches=256, max_nodes=128)
        trees = look(states, task_ids, steps=64)       # also under jax.jit and in a lax.scan
        tree = trees.tree()

    The arguments, the trees and their paths are those of the NumPy lookahead, byte for byte, on every device; ``states``
    are uint32 halves [B, 2 W] (low first), NumPy uint64 rows [B, W] or B States, and each goal mask halves or uint64
    rows. Without ``steps`` the call is a ``lax.while_loop``, in which XLA reads in every step whether trees still run;
    with ``steps`` a ``lax.scan``, which reads nothing. On a CUDA device a call waits for nothing, except for a table
    whose expansion or goals need the host and for the task ids of a suite of several domains, which split the trees by
    domain and must be concrete under ``jax.jit``. JAX arrays on a GPU and traced inputs are not read: a start whose
    instance is unknown, or whose state or goal mask sets atoms that its instance does not have, has status FAILED
    (:meth:`IwTrees.check`). NumPy ``task_ids`` are always checked (ValueError), NumPy states and goals when no input is
    such an array. ``jax.vmap`` is refused. ``pool`` applies to the CPU only."""

    _engine_class = _Engine

    def __init__(self, table: Any, *, searches: int = 1024, max_nodes: int = 1024, root_successors: bool = True,
                 stop_at_goal: bool = True, max_depth: Optional[int] = None, parents: Optional[int] = None,
                 successors: Optional[int] = None, pool: Optional[ThreadPool] = None, device: Any = None) -> None:
        self._engine = self._engine_class(table, "iw", device=device, searches=searches, max_nodes=max_nodes,
                                          root_successors=root_successors, stop_at_goal=stop_at_goal,
                                          max_depth=max_depth, parents=parents, successors=successors, pool=pool)
        self._compiled: dict[tuple, Callable[..., Any]] = {}

    device = property(lambda self: self._engine.device)
    table = base.IwLookahead.table
    searches = base.IwLookahead.searches
    max_nodes = base.IwLookahead.max_nodes
    root_successors = base.IwLookahead.root_successors
    stop_at_goal = base.IwLookahead.stop_at_goal
    max_depth = base.IwLookahead.max_depth
    parents = base.IwLookahead.parents
    successors = base.IwLookahead.successors
    width = base.IwLookahead.width
    __repr__ = base.IwLookahead.__repr__

    @property
    def nbytes(self) -> int:
        """The bytes of the arrays of one call (over a suite with searches of one domain)."""
        return self._engine.nbytes

    @renews_empty_arrays
    def __call__(self, states: Any = None, task_ids: Any = None, goals: Any = None, *,
                 steps: Optional[int] = None) -> Any:
        if steps is not None:
            steps = _number(steps, "steps", 0)
        engine = self._engine
        ids, rows, pos, neg = self._inputs(states, task_ids, goals)
        several = len(engine._domains) > 1
        if several:
            if _traced(ids):
                raise _error("the trees of a suite are split by domain, so task_ids must be concrete under jax.jit and "
                             "other transformations; look ahead over suite.tables[d] for one domain")
            call, why = "IwLookahead", "the domains of the starts"
            if isinstance(ids, jax.Array):
                with wait_scope(call, why):
                    host_ids = to_numpy(call, why, ids)
            else:
                host_ids = np.asarray(ids)
            if host_ids.min(initial=0) < 0 or host_ids.max(initial=0) >= len(engine.table):
                raise _error(f"task_ids must be in [0, {len(engine.table)})")
            domain = np.asarray(engine.table.domain_of, np.int64)[host_ids]
        else:
            domain = np.zeros(self.searches, np.int64)
        order = np.argsort(domain, kind="stable")
        parts = tuple((part.domain, int((domain == part.domain).sum())) for part in engine._domains
                      if (domain == part.domain).any())
        ids = ids if isinstance(ids, jax.Array) else engine._placed(np.asarray(ids, np.int32))
        rows, pos, neg = (None if x is None else engine._placed(x) for x in (rows, pos, neg))
        none = engine._placed(np.zeros(0, np.uint32))
        operands, begin = [], 0
        for _, n in parts:
            index = jnp.asarray(order[begin:begin + n]) if several else None
            begin += n
            operands += [none if x is None else x if index is None else x[index] for x in (ids, rows, pos, neg)]
        arrays = self._core(parts, pos is not None, steps)(*operands)

        out: dict = {}
        begin = 0
        for (d, n), own in zip(parts, arrays):
            trees = tuple(a for a, (scope, _) in zip(own, engine._engine_order) if scope == "search")
            search = engine._placed(np.ascontiguousarray(order[begin:begin + n], np.int32))
            begin += n
            out[d] = IwTrees(self, d, pos is not None, trees, search)
        if not several:
            return out[parts[0][0]]
        return tuple(out.get(d) for d in range(len(engine._domains)))

    def _inputs(self, states: Any, task_ids: Any, goals: Any) -> tuple:
        """(task ids, state halves, goal_pos halves, goal_neg halves) of a call, checked where they are host data."""
        engine = self._engine
        table, B = engine.table, self.searches
        call, why = "IwLookahead", "the start states"
        if task_ids is None:
            if len(table) != 1:
                raise _error(f"a table of {len(table)} instances needs task_ids, one per search")
            task_ids = np.zeros(B, np.int32)
        elif not isinstance(task_ids, jax.Array):
            task_ids = np.asarray(task_ids)
        if task_ids.shape != (B,) or not np.issubdtype(task_ids.dtype, np.integer):
            raise _error(f"task_ids must be integers [{B}], one per search, not {task_ids.dtype} "
                         f"{list(task_ids.shape)}")

        def checked(ids: np.ndarray) -> np.ndarray:
            bad = np.flatnonzero((ids < 0) | (ids >= len(table)))
            if len(bad):
                raise _error(f"task id {int(ids[bad[0]])} of search {int(bad[0])} is outside the table's {len(table)} "
                             "instances")
            return ids.astype(np.int32)  # (a copy: the host checks take writable arrays)

        if not isinstance(task_ids, jax.Array):  # (checked before the cast to int32, whatever the other inputs are)
            task_ids = checked(task_ids)
        if goals is not None:
            if not isinstance(goals, (list, tuple)) or len(goals) != 2:
                raise _error("goals must be a pair (goal_pos, goal_neg) of masks over the fluent atoms")
            goals = tuple(goals)
            if any(np.ndim(g) != 2 or len(g) != B for g in goals):
                raise _error(f"each goal mask must be [{B}, words]")
        listed = isinstance(states, (list, tuple))
        if states is not None and len(states) != B:
            raise _error(f"states must have one row per search, {B}, not {len(states)}")

        given = (task_ids, None if listed else states, goals)
        # arrays of a GPU and tracers are not read; host data, and JAX arrays of the CPU, are checked here
        unread = _traced(given) or (engine._index is not None and any(
            isinstance(x, jax.Array) for x in jax.tree_util.tree_leaves(given)))
        if unread:
            if listed:
                raise _error("states as a list of States need task_ids and goals in host memory; pass rows")
            if isinstance(task_ids, jax.Array):
                # (narrow types do not hold every bound, and -1 wraps in an unsigned one. An id that int32 does not
                # hold stays unknown.)
                if task_ids.dtype.itemsize < 4:
                    task_ids = task_ids.astype(jnp.int32)
                least = None if jnp.issubdtype(task_ids.dtype, jnp.unsignedinteger) else -1
                task_ids = jnp.clip(task_ids, least, len(table)).astype(jnp.int32)
            rows = None if states is None else engine._words(states, "states")
            width = 2 * (table.words + table.numeric_words)
            if rows is not None and rows.shape[1] != width:
                raise _error(f"states must be uint32 [{B}, {width}], not {list(rows.shape)}")
            pos = neg = None
            if goals is not None:
                pos, neg = (engine._words(g, name) for g, name in zip(goals, ("goal_pos", "goal_neg")))
                if pos.shape != neg.shape:
                    raise _error("goals are a pair of masks of one shape")
            return task_ids, rows, pos, neg

        ids = checked(to_numpy(call, why, task_ids)) if isinstance(task_ids, jax.Array) else task_ids
        if states is not None and not listed:
            states = engine._host(call, why, states, "states")
        if goals is not None:
            goals = tuple(engine._host(call, why, g, name) for g, name in zip(goals, ("goal_pos", "goal_neg")))
        rows = np.zeros((B, table.words + table.numeric_words), np.uint64)
        engine._engine.start_rows(ids, states, goals, rows)
        pos = neg = None
        if goals is not None:
            pos, neg = (_halves(g) for g in goals)
        return ids, None if states is None else _halves(rows), pos, neg

    def _core(self, parts: tuple, goals: bool, steps: Optional[int]) -> Callable[..., Any]:
        """The compiled lookahead of the parts (domain, searches): from each part's (task ids, states, goal_pos,
        goal_neg) to its arrays after the steps."""
        key = (parts, goals, steps)
        run = self._compiled.get(key)
        if run is None:
            engine = self._engine
            # (the function holds the calls, not the lookahead: JAX keeps compiled programs)
            starts = [engine._init_call(d, n, goals) for d, n in parts]
            advances = [engine._advance_call(d, goals) for d, _ in parts]
            control = engine._engine_order.index(("set", "batch_control"))

            def step(carry: tuple) -> tuple:
                return tuple(advance(*arrays) for advance, arrays in zip(advances, carry))

            def alive(carry: tuple) -> jax.Array:
                return sum(arrays[control][base_search._RUNNING].astype(jnp.int32) for arrays in carry) > 0

            def core(*operands: Any) -> tuple:
                # in shard_map: the loops' carry varies over all axes that an argument does
                carry = varying(tuple(start(*operands[4 * i:4 * i + 4]) for i, start in enumerate(starts)), operands)
                if steps is None:
                    return jax.lax.while_loop(alive, step, carry)
                return jax.lax.scan(lambda c, _: (step(c), None), carry, None, length=steps)[0]

            run = self._compiled[key] = jax.jit(_unbatched(core))
        return run
