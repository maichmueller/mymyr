"""Searches of a batch with JAX, on the CPU and on CUDA: :class:`BatchSearch` and :class:`SearchState` (use them through
:mod:`mymyr.rl.jax`)."""

import itertools
import operator
from collections.abc import Callable
from typing import Any, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

import mymyr.rl
from mymyr._core import _rl_search, _rl_search_jax
from mymyr._waits import to_numpy, wait_scope
from mymyr.rl import _search as base
from mymyr.rl._actions import ActionRows
from mymyr.rl._search import BatchPaths, BatchSearchResult, SearchBatch, _error, _whole

from . import _ffi
from ._expand import _cuda_index, _device_of
from ._varying import in_trace, renews_empty_arrays, varying

__all__ = ["BatchSearch", "SearchState"]

_OVERFLOW_WORD = 5  # the overflow flags among the size words (base._size_names)
# the arrays whose elements are 64 bits: uint32 pairs (low word first), as the JAX environment holds them
_HALVES = ("uint64", "float64")
_DTYPES = {"uint8": jnp.uint8, "int32": jnp.int32, "uint32": jnp.uint32, "float32": jnp.float32,
           "uint64": jnp.uint32, "float64": jnp.uint32}
_ids = itertools.count()


def _shape(dtype: str, shape: tuple) -> tuple:
    return (*shape, 2) if dtype in _HALVES else tuple(shape)


def _traced(*values: Any) -> bool:
    return any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(values))


def _unbatched(function: Callable[..., Any], error: Callable[[str], ValueError]) -> Callable[..., Any]:
    """``function``, a call of searches over arrays, which ``jax.vmap`` cannot map; ``error`` makes the searches'
    ValueError."""
    mapped = jax.custom_batching.custom_vmap(function)

    @mapped.def_vmap
    def _(size: int, in_batched: Any, *args: Any) -> Any:
        raise error("the searches are already a batch (searches=B): jax.vmap does not map them; make the search with "
                    "more searches")

    return mapped


class _Meta(NamedTuple):
    """What a state fixes of its searches (static under jax.jit)."""

    search: int  # the BatchSearch that made the state
    parts: tuple  # per domain with searches: (domain, its searches)
    goals: bool  # init was given goal masks
    capacities: int  # counts the changes of obs_capacities: a state of another count is traced anew


class SearchState:
    """The searches of a :class:`BatchSearch`: their trees and the arrays of their steps, a pytree of arrays. It goes
    through ``jax.jit``, ``lax.scan`` and ``lax.while_loop``; only its BatchSearch reads it."""

    __slots__ = ("trees", "sets", "scratch", "sizes", "order", "places", "meta")

    def __init__(self, trees: tuple, sets: tuple, scratch: tuple, sizes: tuple, order: Any, places: Any,
                 meta: _Meta) -> None:
        self.trees = trees  # per domain: the arrays of its searches, one row per search
        self.sets = sets  # per domain: the arrays of its set of searches
        self.scratch = scratch  # the arrays of a step, shared by the domains
        self.sizes = sizes  # per domain: uint32 [words, 2], the sizes of the first observation that did not fit
        self.order = order  # int32 [B]: the search of each place in the trees
        self.places = places  # int32 [B]: the place of each search
        self.meta = meta

    def _replace(self, **changes: Any) -> "SearchState":
        given = {name: getattr(self, name) for name in self.__slots__}
        given.update(changes)
        return SearchState(**given)

    def __repr__(self) -> str:
        size = sum(a.nbytes for a in jax.tree_util.tree_leaves(self))
        return f"SearchState({self.order.shape[0]} searches, {size} bytes)"


jax.tree_util.register_pytree_node(
    SearchState,
    lambda s: ((s.trees, s.sets, s.scratch, s.sizes, s.order, s.places), s.meta),
    lambda meta, children: SearchState(*children, meta),
)


class _JaxSearchBatch(SearchBatch):
    """:class:`mymyr.rl.SearchBatch` of JAX arrays: a pytree, so that the function can pass it to ``jax.jit``."""

    __slots__ = ()

    def scores_of_targets(self, values: Any) -> jax.Array:
        from mymyr import encoding

        if self.actions is None or self.obs is None:
            raise _error("scores_of_targets takes the values of the targets of an observation with actions: it needs "
                         "scores='action' or 'policy' and an observation")
        rows = encoding.action_rows(self.obs, self.actions).reshape(-1)
        values = jnp.asarray(values)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.shape != rows.shape:
            raise _error(f"scores_of_targets takes one value per target slot, [{rows.shape[0]}], not "
                         f"{list(values.shape)}")
        M = self.actions.schema.shape[0]
        out = jnp.full(M + 1, -jnp.inf if self.scores == "policy" else jnp.inf, jnp.float32)
        # the slots without a row write past the rows
        return out.at[jnp.where((rows >= 0) & (rows < M), rows, M)].set(values.astype(jnp.float32))[:M]


jax.tree_util.register_pytree_node(
    _JaxSearchBatch,
    lambda b: ((b.obs, b.states, b.task_ids, b.count, b.actions, b.goals), (b.domain, b.scores)),
    lambda aux, children: _JaxSearchBatch(*children, *aux),
)


def _halves(rows: np.ndarray) -> np.ndarray:
    """Rows of u64 words [B, W] as their uint32 halves [B, 2 W]."""
    return np.ascontiguousarray(rows, np.uint64).view(np.uint32)


class BatchSearch(base.BatchSearch):
    """:class:`mymyr.rl.BatchSearch` as functions of a state, with JAX arrays on the CPU or a CUDA device (``device``,
    None: JAX's default device)::

        search = mymyr.rl.jax.BatchSearch(table, "beam", searches=256, width=16, observation=encoder, scores="action")

        def fn(batch):
            return batch.scores_of_targets(apply(params, batch.obs))

        state = search.init(task_ids)
        state = search.run(state, fn)                    # or: state = search.step(state, fn)
        result = search.result(state)

    Every argument of :class:`mymyr.rl.BatchSearch` means what it means there, and from the same values the searches,
    their results and their plans are the same, byte for byte, on every device. A network's values can differ in the
    last bits between devices and batch shapes; then ties can be broken differently, and the plans stay valid. The
    function sees a :class:`mymyr.rl.SearchBatch` of JAX arrays (``states`` uint32 halves ``[rows, 2 W]``, low first; a
    pytree) and returns an array of values; it is called in every step, once per domain, also when no search has rows to
    value (``count`` is 0). The values are a NumPy array or a JAX array; a JAX array that is committed to another device
    than the search's is refused. No gradient passes through the values.

    The object holds no searches: :meth:`init` returns their :class:`SearchState`, a pytree, and :meth:`step`,
    :meth:`run`, :meth:`running` and :meth:`result` take it, inside ``jax.jit`` too, where ``fn`` and ``init``'s
    ``states`` and ``goals`` may be traced. ``task_ids`` over a suite must be concrete: they split the searches by
    domain. ``jax.vmap`` is refused; ``searches`` is the batch.

    Memory and waits: the loop of :meth:`run` updates the arrays of the state in place. A state passed to a compiled
    function stays valid, so the function works on a copy of its arrays; ``jax.jit(..., donate_argnums=...)`` gives them
    up and updates them in place. An eager :meth:`step` copies as well. Outside of a compiled function :meth:`run`
    compiles its loop on every call: wrap it in ``jax.jit`` to run it repeatedly. JAX keeps the program of an eager
    ``lax.scan`` or ``lax.while_loop`` of your own over :meth:`step`, and with it the engines of the searches and their
    device memory, until ``jax.clear_caches()``: compile such a loop with ``jax.jit``. The first runs of a compiled
    function on a CUDA device wait, once, for a device engine of its own. On a CUDA device :meth:`step` waits for
    nothing; :meth:`run` without ``max_steps`` is a ``lax.while_loop``, in which XLA reads in every iteration whether
    searches still run, and with ``max_steps`` a ``lax.scan`` of that many steps, which reads nothing. A table whose
    expansion needs the host (CPU-fallback schemas, axioms with numeric comparisons, numeric rows of more than 64 words,
    numeric instances of more than 512 objects) is stepped with a wait for the number of successors in each step. The
    default ``parents`` is cut to what one pass of the expansion takes. :meth:`init` waits (it computes the start states
    on the host). ``pool`` applies to the CPU only.

    When an observation does not fit ``obs_capacities``, the searches of its domain halt: eager :meth:`running` and
    :meth:`run` raise ValueError, and so does ``result(state).check()``. Set larger ``obs_capacities``, call
    :meth:`resume` on the state and step on."""

    _whole_step = False  # whether a step is the advance call alone
    _name = "BatchSearch"  # in messages

    def __init__(self, table: Any, algorithm: str, *, device: Any = None, **options: Any) -> None:
        self._place(device, options.get("pool"))
        super().__init__(table, algorithm, **options)

    def _place(self, device: Any, pool: Any) -> None:
        """What the construction of the searches needs of their device."""
        _ffi.register()
        place = _device_of(device)
        index = _cuda_index(place)
        if index is None and place.platform != "cpu":
            raise self._error(f"device must be a CPU or a CUDA device, not {place}")
        if index is not None:
            if not _ffi.on_cuda() or not hasattr(_rl_search, "DeviceBatchSearch"):
                raise self._error("this build of mymyr has no CUDA backend for JAX; use device=\"cpu\"")
            if pool is not None:
                raise self._error("pool runs the searches on the CPU; leave it out on a device")
        self.device = place
        self._index = index
        self._id = next(_ids)
        self._version = 0
        self._compiled: dict[tuple, Callable[..., Any]] = {}

    # ------------------------------------------------------------------------------------------ construction

    def _domain_parts(self, table: Any, observation: Any) -> list:
        parts = super()._domain_parts(table, observation)
        if self.scores != "state":  # their observations hold the actions of the rows
            for part in parts:
                if part.encoder is not None:
                    from mymyr.encoding import jax as encoding_jax  # (it imports this package)

                    encoding_jax._check_search_actions(part.encoder, self.scores)
        return parts

    def _fit_parents(self, table: Any, algorithm: str, scores: str, searches: int, width: int, max_states: int,
                     parents: int, options: tuple) -> int:
        if self._index is None:
            return parents
        arguments = (table, algorithm, scores, searches, width, max_states, parents, parents, parents, *options, None)
        return _rl_search_jax.Search(_rl_search.BatchSearch(*arguments)).chunk_rows(self._index, parents)

    def _make_engine(self, arguments: tuple, pool: Any) -> None:
        super()._make_engine(arguments, pool)
        self._ffi = _rl_search_jax.Search(self._engine)

    def _allocate(self) -> None:
        layout = [(name, dtype, tuple(shape), scope) for name, dtype, shape, scope in self._engine.layout()]
        self._layout = {scope: [(name, dtype, shape) for name, dtype, shape, s in layout if s == scope]
                        for scope in ("search", "set", "scratch")}
        if self._index is not None:
            self._layout["scratch"] += [(name, dtype, tuple(shape))
                                        for name, dtype, shape in self._ffi.scratch_layout(self._index)]
        self._places_of = {scope: {name: i for i, (name, _, _) in enumerate(arrays)}
                           for scope, arrays in self._layout.items()}
        self._waits = self._index is not None and bool(self._ffi.async_unsupported(self._index))

    @property
    def nbytes(self) -> int:
        """The bytes of the arrays of a state (over a suite with searches of every domain)."""
        def size(dtype: str, shape: tuple) -> int:
            return int(np.prod(_shape(dtype, shape), dtype=np.int64)) * np.dtype(_DTYPES[dtype]).itemsize

        search, per_set, scratch = (sum(size(d, s) for _, d, s in self._layout[k])
                                    for k in ("search", "set", "scratch"))
        return search + per_set * len(self._domains) + scratch

    def _resume(self, part: Any) -> None:
        part.halted = None
        self._version += 1

    # ------------------------------------------------------------------------------------------ the arrays

    def _array(self, scope: str, arrays: tuple, name: str) -> jax.Array:
        return arrays[self._places_of[scope][name]]

    def _placed(self, x: Any) -> Any:
        """``x`` (a host array, or a JAX array) on the search's device."""
        if isinstance(x, jax.core.Tracer):
            return x
        if isinstance(x, jax.Array):
            return x if x.devices() == {self.device} else jax.device_put(x, self.device)
        if isinstance(x, np.ndarray) and x.dtype == np.uint64:
            x = np.ascontiguousarray(x).view(np.uint32).reshape(*x.shape, 2)
        if not np.size(x) and in_trace():
            return jnp.zeros(np.shape(x), x.dtype)  # (made in the trace: see mymyr.rl.jax._varying)
        if self.device == _device_of(None):
            with jax.default_device(self.device):
                return jnp.asarray(x)
        return jax.device_put(x, self.device)

    def _host(self, call: str, why: str, x: Any, name: str) -> np.ndarray:
        """A concrete array in host memory; uint32 halves [..., 2] of rows as uint64 words."""
        if isinstance(x, jax.Array):
            x = to_numpy(call, why, x)
        x = np.asarray(x)
        if x.ndim == 2 and x.dtype in (np.uint32, np.int32):
            if x.shape[1] % 2:
                raise self._error(f"'{name}' must be uint32 [B, 2 W], the halves of rows of u64 words, not "
                                  f"{list(x.shape)}")
            x = np.ascontiguousarray(x).view(np.uint64)
        return x

    def _words(self, x: Any, name: str) -> Any:
        """Rows of u64 words as their halves uint32 [B, 2 W], JAX arrays (for a call with traced inputs)."""
        if not isinstance(x, jax.Array):
            x = np.asarray(x)
            # split here: without x64, jnp.asarray keeps only the low half of each word
            if x.ndim == 2 and x.dtype in (np.uint64, np.int64):
                x = _halves(x)
        if x.ndim == 2 and x.dtype in (jnp.uint64, jnp.int64):
            return jax.lax.bitcast_convert_type(x, jnp.uint32).reshape(x.shape[0], 2 * x.shape[1])
        if x.ndim != 2 or x.dtype not in (jnp.uint32, jnp.int32) or x.shape[1] % 2:
            raise self._error(f"'{name}' must be uint32 [B, 2 W], the halves of rows of u64 words, not {x.dtype} "
                              f"{list(x.shape)}")
        return jnp.asarray(x).astype(jnp.uint32)

    # ------------------------------------------------------------------------------------------ init

    def reset(self, *args: Any, **kwargs: Any) -> None:
        raise self._error("a JAX search holds no searches: use state = search.init(task_ids, ...)")

    @renews_empty_arrays
    def init(self, task_ids: Any = None, states: Any = None, goals: Any = None) -> SearchState:
        """The state of B started searches: search i on instance ``task_ids[i]`` (int [B]; None for a table of one
        instance), from ``states[i]`` (uint32 halves [B, 2 W], NumPy uint64 rows [B, W] or B States; default: the
        initial states), to the goal masks ``(goals[0][i], goals[1][i])`` (default: the instances' goals, derived ones
        included)."""
        B, table = self.searches, self.table
        suite = isinstance(table, mymyr.rl.TaskSuite)
        call, why = f"{self._name}.init", "the start states"
        if task_ids is None:
            if len(table) != 1:
                raise self._error(f"a table of {len(table)} instances needs task_ids, one per search")
            task_ids = np.zeros(B, np.int32)
        if not isinstance(task_ids, jax.Array):
            task_ids = np.asarray(task_ids)
        if task_ids.shape != (B,) or task_ids.dtype.kind not in "iu":
            raise self._error(f"task_ids must be integers [{B}], one per search, not {task_ids.dtype} "
                              f"{list(task_ids.shape)}")
        if goals is not None:
            if not isinstance(goals, (list, tuple)) or len(goals) != 2:
                raise self._error("goals must be a pair (goal_pos, goal_neg) of masks over the fluent atoms")
            goals = tuple(goals)
        listed = isinstance(states, (list, tuple))
        if states is not None and len(states) != B:
            raise self._error(f"states must have one row per search, {B}, not {len(states)}")
        if goals is not None and any(np.ndim(g) != 2 or len(g) != B for g in goals):
            raise self._error(f"each goal mask must be [{B}, words]")
        if suite and _traced(task_ids):
            raise self._error("the searches of a suite are split by domain, so task_ids must be concrete under "
                              "jax.jit and other transformations; search over suite.tables[d] for one domain")

        given = (task_ids, None if listed else states, goals)
        ids = None
        if not _traced(task_ids):
            ids = np.asarray(to_numpy(call, why, task_ids) if isinstance(task_ids, jax.Array) else task_ids)
            bad = np.flatnonzero((ids < 0) | (ids >= len(table)))
            if len(bad):
                raise self._error(f"task id {int(ids[bad[0]])} of search {int(bad[0])} is outside the table's "
                                  f"{len(table)} instances")
            ids = ids.astype(np.int32)
        if ids is not None and not _traced(given):
            # concrete inputs are checked here, where a bad one is a ValueError
            if states is not None and not listed:
                states = self._host(call, why, states, "states")
                if states.dtype != object and states.ndim != 2:
                    raise self._error(f"states must be [{B}, words], not {list(states.shape)}")
            if goals is not None:
                goals = tuple(self._host(call, why, g, name) for g, name in zip(goals, ("goal_pos", "goal_neg")))
            rows = np.zeros((B, table.words + table.numeric_words), np.uint64)
            self._engine.start_rows(np.ascontiguousarray(ids), states, goals, rows)
            states = None if states is None else _halves(rows)
            goals = None if goals is None else tuple(_halves(g) for g in goals)
        else:
            if listed:
                raise self._error("states as a list of States need concrete task_ids and goals; pass rows")
            if states is not None:
                states = self._words(states, "states")
            if goals is not None:
                goals = tuple(self._words(g, name) for g, name in zip(goals, ("goal_pos", "goal_neg")))

        domain = np.asarray(table.domain_of, np.int64)[ids] if suite else np.zeros(B, np.int64)
        order = np.argsort(domain, kind="stable")
        parts = tuple((part.domain, int((domain == part.domain).sum())) for part in self._domains
                      if (domain == part.domain).any())
        meta = _Meta(self._id, parts, goals is not None, self._version)

        none = self._placed(np.zeros(0, np.uint32))
        trees, sets, sizes, scratch, begin = [], [], [], (), 0
        for d, n in parts:
            index = order[begin:begin + n]
            begin += n

            def of_part(x: Any) -> Any:
                if x is None:
                    return none
                if not suite:
                    return self._placed(x)
                if isinstance(x, jax.core.Tracer):
                    return x[jnp.asarray(index)]
                return self._placed(np.ascontiguousarray(np.asarray(x)[index]))

            if ids is None:
                own_ids = jnp.asarray(task_ids).astype(jnp.int32)
            else:
                own_ids = self._placed(np.ascontiguousarray(ids[index]))
            operands = (own_ids, of_part(states), of_part(None if goals is None else goals[0]),
                        of_part(None if goals is None else goals[1]))
            arrays = self._init_call(d, n, goals is not None)(*operands)
            S, T = len(self._layout["search"]), len(self._layout["set"])
            layout = self._engine_order
            own = dict(zip(layout, arrays))
            trees.append(tuple(own["search", name] for name, _, _ in self._layout["search"]))
            sets.append(tuple(own["set", name] for name, _, _ in self._layout["set"]))
            scratch = tuple(own["scratch", name] for name, _, _ in self._layout["scratch"])
            sizes.append(self._placed(np.zeros((len(base._size_names(self._domains[d].encoder)), 2), np.uint32)))
        places = np.argsort(order, kind="stable")
        # in shard_map: every array of the state varies over what any does, so that a loop over steps type checks
        return varying(SearchState(tuple(trees), tuple(sets), scratch, tuple(sizes),
                                   self._placed(order.astype(np.int32)), self._placed(places.astype(np.int32)), meta))

    # ------------------------------------------------------------------------------------------ calls

    @property
    def _engine_order(self) -> list:
        """(scope, name) of the arrays in the order of the targets: the engine's layout, then the device scratch."""
        order = self._compiled.get("order")
        if order is None:
            order = [(scope, name) for name, _, _, scope in self._engine.layout()]
            if self._index is not None:
                order += [("scratch", name) for name, _, _ in self._ffi.scratch_layout(self._index)]
            self._compiled["order"] = order
        return order

    def _shapes(self, searches: int) -> list:
        """The array of each of the targets' arrays, for a set of ``searches`` searches."""
        specs = {(scope, name): (dtype, shape) for scope, arrays in self._layout.items()
                 for name, dtype, shape in arrays}
        out = []
        for scope, name in self._engine_order:
            dtype, shape = specs[scope, name]
            if scope == "search":
                shape = (searches, *shape[1:])
            out.append(jax.ShapeDtypeStruct(_shape(dtype, shape), _DTYPES[dtype]))
        return out

    def _attributes(self, domain: int, goals: bool) -> dict:
        return {"handle": np.int64(self._ffi.handle), "domain": np.int64(domain),
                "pad": np.int64(self._domains[domain].pad), "goals": bool(goals)}

    def _init_call(self, domain: int, searches: int, goals: bool) -> Callable[..., Any]:
        key = ("init", domain, searches, goals)
        run = self._compiled.get(key)
        if run is None:
            shapes, attributes = self._shapes(searches), self._attributes(domain, goals)

            def call(*operands: Any) -> Any:
                return tuple(_ffi.search_init(shapes, attributes, *operands))

            run = self._compiled[key] = jax.jit(_unbatched(call, self._error))
        return run

    def _advance_call(self, domain: int, goals: bool) -> Callable[..., Any]:
        key = ("advance", domain, goals)
        run = self._compiled.get(key)
        if run is None:
            attributes, waits, whole_step = self._attributes(domain, goals), self._waits, self._whole_step

            def call(*arrays: Any) -> Any:
                return tuple(_ffi.search_advance(attributes, arrays, waits, whole_step))

            run = self._compiled[key] = jax.jit(_unbatched(call, self._error))
        return run

    def _supply_call(self, domain: int, goals: bool, static: tuple) -> Callable[..., Any]:
        key = ("supply", domain, goals, static)
        run = self._compiled.get(key)
        if run is None:
            attributes, target = self._attributes(domain, goals), self._supply_target

            def call(*operands: Any) -> Any:
                return tuple(target(attributes, operands, static))

            unbatched = _unbatched(call, self._error)

            def split(trees: tuple, rest: tuple, *given_values: Any) -> tuple:
                order = self._engine_order
                given = {"search": trees, "set": rest[0], "scratch": rest[1]}
                arrays = [self._array(scope, given[scope], name) for scope, name in order]
                out = dict(zip(order, unbatched(*arrays, *given_values)))
                return tuple(tuple(out[scope, name] for name, _, _ in self._layout[scope])
                             for scope in ("search", "set", "scratch"))

            # the trees are given up, so that they are updated in place: the function never sees them
            run = self._compiled[key] = jax.jit(split, donate_argnums=(0,))
        return run

    def _supply_target(self, attributes: dict, operands: tuple, static: tuple) -> Any:
        """The call that takes what the function returned: operands are the arrays, its values and the overflow word."""
        return _ffi.search_supply(attributes, operands[:-2], *operands[-2:])

    # ------------------------------------------------------------------------------------------ steps

    def _check_state(self, state: Any) -> None:
        if not isinstance(state, SearchState):
            raise TypeError(f"mymyr: {self._name}: the call takes the SearchState of init, not {type(state).__name__}")
        if state.meta.search != self._id:
            raise self._error(f"the state is of another {self._name}")

    @renews_empty_arrays
    def resume(self, state: SearchState) -> SearchState:
        """``state`` with the searches that halted (an observation did not fit ``obs_capacities``) going on, after
        larger ``obs_capacities`` were set; the next steps take the object's current ``obs_capacities``."""
        self._check_state(state)
        k = self._places_of["set"]["batch_control"]
        sets = tuple((*s[:k], s[k].at[base._HALTED].set(0), *s[k + 1:]) for s in state.sets)
        sizes = tuple(jnp.zeros_like(x) for x in state.sizes)
        return state._replace(sets=sets, sizes=sizes, meta=state.meta._replace(capacities=self._version))

    @renews_empty_arrays
    def step(self, state: SearchState, fn: Callable[[SearchBatch], Any]) -> SearchState:
        """``state`` after one step of every running search: expands states, calls ``fn(batch)`` (once per domain of a
        suite, on every step) and takes its values. It raises nothing when an observation does not fit
        ``obs_capacities``: those searches halt (see the class)."""
        self._check_state(state)
        for i in range(len(state.meta.parts)):
            state = self._step_part(state, i, fn)
        return state

    def _step_part(self, state: SearchState, i: int, fn: Callable[[SearchBatch], Any]) -> SearchState:
        domain, _ = state.meta.parts[i]
        part, goals = self._domains[domain], state.meta.goals
        order = self._engine_order
        given = {"search": state.trees[i], "set": state.sets[i], "scratch": state.scratch}
        arrays = self._advance_call(domain, goals)(*(self._array(scope, given[scope], name) for scope, name in order))
        own = dict(zip(order, arrays))
        trees, sets, scratch = (tuple(own[scope, name] for name, _, _ in self._layout[scope])
                                for scope in ("search", "set", "scratch"))
        batch = self._batch(part, goals, trees, sets, scratch)
        values, static = self._values(fn(batch))
        overflow = self._placed(np.zeros(0, np.uint32))
        sizes = state.sizes
        if batch.obs is not None:
            # a batch without rows is all padding, whose instance may be larger than the searched ones: it fits
            live = batch.count[0] > 0
            overflow = jnp.stack([jnp.where(live, batch.obs.overflow, 0), jnp.zeros((), jnp.uint32)])
            found = batch.obs.device_sizes[:_OVERFLOW_WORD + 1]
            if batch.obs.device_static_sizes is not None:
                found = jnp.concatenate([found, batch.obs.device_static_sizes])
            kept = jnp.where(sizes[i][_OVERFLOW_WORD, 0] != 0, sizes[i], found)
            kept = jnp.where(live & (found[_OVERFLOW_WORD, 0] != 0), kept, sizes[i])
            sizes = (*sizes[:i], kept, *sizes[i + 1:])
        trees, sets, scratch = self._supply_call(domain, goals, static)(trees, (sets, scratch), *values, overflow)
        return state._replace(trees=(*state.trees[:i], trees, *state.trees[i + 1:]),
                              sets=(*state.sets[:i], sets, *state.sets[i + 1:]), scratch=scratch, sizes=sizes)

    def _values(self, values: Any) -> tuple:
        """(the arrays that the supply call takes, what else it is compiled for) from what the function returned."""
        size = self.evaluations if self.scores == "state" else self.successors
        what = "state" if self.scores == "state" else "successor row"
        if not isinstance(values, jax.Array):
            values = np.asarray(values)
        if values.shape not in ((size,), (size, 1)) or not (jnp.issubdtype(values.dtype, jnp.integer)
                                                            or jnp.issubdtype(values.dtype, jnp.floating)):
            raise self._error(f"the function must return numbers [{size}], one per {what}, not {values.dtype} "
                              f"{list(values.shape)}")
        if not isinstance(values, jax.Array):
            # cast on the host, as mymyr.rl.BatchSearch does: without x64, jnp.asarray cuts 64-bit numbers
            values = values.astype(np.float32)
        elif not isinstance(values, jax.core.Tracer) and values.committed and values.devices() != {self.device}:
            found = ", ".join(sorted(str(d) for d in values.devices()))
            raise self._error(f"the function must return values on {self.device}, the search's device, not on {found}")
        return (jax.lax.stop_gradient(self._placed(values).reshape(size).astype(jnp.float32)),), ()

    def _domain_rows(self, part: Any, rows: Any) -> Any:
        """Rows [n, R, 2] of the suite's width as halves [n, 2 RW] of the domain's table."""
        n, R = rows.shape[0], rows.shape[1]
        if isinstance(self.table, mymyr.rl.TaskSuite):
            suite_words = R - self.table.numeric_words
            words, numeric = part.table.words, part.table.numeric_words
            if words != suite_words or numeric != self.table.numeric_words:
                rows = jnp.concatenate((rows[:, :words], rows[:, suite_words:suite_words + numeric]), axis=1)
        return rows.reshape(n, 2 * rows.shape[1])

    def _batch(self, part: Any, has_goals: bool, trees: tuple, sets: tuple, scratch: tuple) -> _JaxSearchBatch:
        state = self.scores == "state"
        scope, arrays = ("set", sets) if state else ("scratch", scratch)

        def get(name: str) -> jax.Array:
            return self._array(scope, arrays, name)

        rows = get("batch_states" if state else "parent_states")
        ids = get("batch_task_ids" if state else "parent_ids")
        search = get("batch_search" if state else "parent_search")
        states = self._domain_rows(part, rows)
        if isinstance(self.table, mymyr.rl.TaskSuite):
            ids = self._placed(np.asarray(self.table.local_ids, np.int32))[ids]
        goals = None
        if has_goals:
            goals = []
            for name in ("goal_pos", "goal_neg"):
                masks = self._array("search", trees, name)[jnp.maximum(search, 0)]
                masks = jnp.where(search[:, None, None] >= 0, masks, jnp.uint32(0))[:, :part.table.words]
                goals.append(masks.reshape(masks.shape[0], 2 * part.table.words))
            goals = tuple(goals)
        actions = None
        if not state:
            actions = ActionRows(*(self._array("scratch", scratch, name)
                                   for name in ("succ_parent", "succ_schema", "succ_binding", "offsets")))
        obs = None
        encoder = part.encoder
        if encoder is not None:
            from mymyr.encoding import jax as encoding_jax

            options: dict[str, Any] = {"capacities": part.capacities}
            if goals is not None and encoder.reads_goals:
                options["goals"] = goals
            if not state:
                # the encoder must not expand the rows itself: rows past the count and parents that wait have no actions
                given = actions
                if part.reads_after:
                    succ = self._domain_rows(part, self._array("scratch", scratch, "succ"))
                    given = base._WithSuccessors(actions.parent, actions.schema, actions.binding, actions.offsets, succ)
                options["actions"] = given
            obs = encoding_jax.encode(encoder, states, ids, **options)
        return _JaxSearchBatch(obs, states, ids, self._array("set", sets, "count"), actions, goals, part.domain,
                               self.scores)

    def _alive(self, state: SearchState) -> jax.Array:
        """The searches that can step: those that run in domains that did not halt."""
        total = jnp.int32(0)
        for sets in state.sets:
            words = self._array("set", sets, "batch_control")
            total += jnp.where(words[base._HALTED] != 0, 0, words[base._RUNNING]).astype(jnp.int32)
        return total

    def _raise_halted(self, call: str, state: SearchState) -> int:
        """Reads the control words of a concrete state (a wait): ValueError when searches halted, else the number of
        searches that run."""
        why = "the number of searches that run"
        words = jnp.stack([self._array("set", sets, "batch_control")[:2] for sets in state.sets])
        read = to_numpy(call, why, words)
        for i, (halted, _) in enumerate(read):
            if halted:
                domain = state.meta.parts[i][0]
                sizes = to_numpy(call, "the sizes of an observation", state.sizes[i])
                sizes = dict(zip(base._size_names(self._domains[domain].encoder), (int(x) for x in sizes[:, 0])))
                sizes["overflow"] = bool(sizes["overflow"])
                text = self._too_small(self._domains[domain], sizes)
                raise ValueError(text.replace("set search.obs_capacities to larger ones and call step again",
                                              "set search.obs_capacities to larger ones, call "
                                              "state = search.resume(state) and step again"))
        return int(read[:, 1].sum())

    def running(self, state: SearchState) -> Any:
        """The number of searches of ``state`` that run: an int (a wait on a device), and ValueError when searches
        halted because an observation did not fit ``obs_capacities``. In a traced function an int32 scalar of the
        searches that can step, which leaves the halted ones out."""
        self._check_state(state)
        if _traced(state.sets):
            return self._alive(state)
        return self._raise_halted(f"{self._name}.running", state)

    @renews_empty_arrays
    def run(self, state: SearchState, fn: Callable[[SearchBatch], Any], max_steps: Optional[int] = None) -> SearchState:
        """``state`` after ``step(fn)`` until no search runs (a ``lax.while_loop``), or with ``max_steps`` after that
        many steps (a ``lax.scan``, whose steps after the last search ended change no result). Outside of traced
        functions ValueError when an observation did not fit ``obs_capacities``."""
        self._check_state(state)
        if max_steps is None:
            def loop(start: SearchState) -> SearchState:
                return jax.lax.while_loop(lambda s: self._alive(s) > 0, lambda s: self.step(s, fn), start)
        else:
            steps = operator.index(max_steps)
            if steps < 0:
                raise self._error(f"max_steps must be at least 0, not {steps}")

            def loop(start: SearchState) -> SearchState:
                return jax.lax.scan(lambda s, _: (self.step(s, fn), None), start, None, length=steps)[0]
        if not _traced(state):
            # compiled for this call and gone with it: JAX keeps the program of an eager lax loop, and with it the
            # engines of the searches and their device memory
            loop = jax.jit(loop)
        out = loop(varying(state))
        if not _traced(out.sets) and any(part.encoder is not None for part in self._domains):
            self._raise_halted(f"{self._name}.run", out)
        return out

    # ------------------------------------------------------------------------------------------ results

    @renews_empty_arrays
    def result(self, state: SearchState) -> "BatchSearchResult":
        """The results of ``state`` (searches that still run have status RUNNING): JAX arrays, without a wait. ``cost``
        is float32, with the exact float64 bits in ``cost_bits`` (uint32 [B, 2], low word first)."""
        from ._rows import f64_bits_to_f32  # (it imports mymyr.encoding.jax, which imports this package)

        self._check_state(state)
        columns: list[list] = [[] for _ in range(5)]
        for trees, sets in zip(state.trees, state.sets):
            control = self._array("search", trees, "control")
            status = control[:, base._STATUS]
            solved = status == BatchSearchResult.SOLVED
            goal = jnp.where(solved, control[:, base._GOAL_NODE].astype(jnp.int32), -1)
            costs = self._array("search", trees, "path_cost" if "path_cost" in self._places_of["search"] else "g")
            picked = jnp.take_along_axis(costs, jnp.maximum(goal, 0)[:, None, None], axis=1)[:, 0]
            halted = self._array("set", sets, "batch_control")[base._HALTED] != 0
            for column, value in zip(columns, (control, goal, jnp.where(solved[:, None], picked, 0), status,
                                               jnp.broadcast_to(halted, status.shape))):
                column.append(value)
        control, goal, bits, status, halted = (jnp.concatenate(c)[state.places] for c in columns)

        def word(i: int) -> jax.Array:
            return control[:, i].astype(jnp.int32)

        return _JaxResult(self, state, status.astype(jnp.uint8), f64_bits_to_f32(bits[:, 0], bits[:, 1]), bits,
                          word(base._EXPANDED), word(base._GENERATED), word(base._EVALUATIONS), word(base._REOPENED),
                          word(base._NODES), goal, control[:, base._REASON],
                          halted & (status == BatchSearchResult.RUNNING))

    def _paths_call(self, domain: int, searches: int, steps: int) -> Callable[..., Any]:
        key = ("paths", domain, searches, steps)
        run = self._compiled.get(key)
        if run is None:
            attributes = self._attributes(domain, False)
            L = self._layout["search"][self._places_of["search"]["binding"]][2][2]
            shapes = [jax.ShapeDtypeStruct(shape, jnp.int32) for shape in (
                (searches, steps), (searches, steps, L), (searches, steps), (searches,), (searches, steps))]

            def call(*operands: Any) -> Any:
                return tuple(_ffi.search_paths(attributes, shapes, operands))

            run = self._compiled[key] = jax.jit(_unbatched(call, self._error))
        return run

    def _part_paths(self, state: SearchState, nodes: Any, steps: int) -> list:
        """schema, binding, index [B, steps, ...], length [B] and replaced [B, steps] (the actions that plans take
        instead) of the paths to ``nodes`` [B], in the arrays' order."""
        outputs, begin = [], 0
        search = [(scope, name) for scope, name in self._engine_order if scope == "search"]
        for (domain, n), trees in zip(state.meta.parts, state.trees):
            operands = [self._array(scope, trees, name) for scope, name in search]
            outputs.append(self._paths_call(domain, n, steps)(*operands, nodes[begin:begin + n]))
            begin += n
        return [jnp.concatenate(columns) if len(columns) > 1 else columns[0] for columns in zip(*outputs)]

    def _paths(self, state: SearchState, goal_node: Any, steps: int) -> BatchPaths:
        schema, binding, index, length, _ = self._part_paths(state, goal_node[state.order], steps)
        return BatchPaths(*(a[state.places] for a in (schema, binding, index, length)))

    def _plans(self, state: SearchState, status: np.ndarray) -> list:
        call, why = "BatchSearchResult.plans", "the searches' trees"
        with wait_scope(call, why):
            control = jnp.concatenate([self._array("search", t, "control") for t in state.trees])
            solved = control[:, base._STATUS] == BatchSearchResult.SOLVED
            nodes = jnp.where(solved, control[:, base._GOAL_NODE].astype(jnp.int32), -1)
            length = self._part_paths(state, nodes, 0)[3]
            steps = int(to_numpy(call, why, length).max(initial=0))
            schema, binding, _, length, replaced = (to_numpy(call, why, a)
                                                    for a in self._part_paths(state, nodes, steps))
            starts, start_costs, ids = [], [], []
            for trees in state.trees:
                rows = to_numpy(call, why, self._array("search", trees, "states")[:, 0])
                starts.append(np.ascontiguousarray(rows).view(np.uint64).reshape(rows.shape[0], -1))
                if "path_cost" in self._places_of["search"]:
                    costs = to_numpy(call, why, self._array("search", trees, "path_cost")[:, 0])
                    start_costs.append(np.ascontiguousarray(costs).view(np.float64).reshape(-1))
                ids.append(to_numpy(call, why, self._array("search", trees, "task_ids")))
            places = to_numpy(call, why, state.places)
        starts, ids = np.concatenate(starts), np.concatenate(ids)
        start_costs = np.concatenate(start_costs) if start_costs else None
        out: list = []
        for i in range(self.searches):
            if status[i] != BatchSearchResult.SOLVED:
                out.append([])
                continue
            place = int(places[i])
            n = int(length[place])
            # copies: the arrays read from JAX are read-only, which the engine's arguments are not
            out.append(self._engine.finish_plan(int(ids[place]), np.array(starts[place]),
                                                0.0 if start_costs is None else float(start_costs[place]),
                                                np.array(schema[place, :n]), np.array(binding[place, :n]),
                                                np.array(replaced[place, :n])))
        return out


_RESULT_FIELDS = ("status", "cost", "cost_bits", "expanded", "generated", "evaluations", "reopened", "states",
                  "goal_node", "_reason", "_halted")


class _JaxResult(BatchSearchResult):
    """:class:`mymyr.rl.BatchSearchResult` of JAX arrays on the searches' device, a pytree. ``cost`` is float32 and
    ``cost_bits`` (uint32 [B, 2], low word first) the float64 cost."""

    def __init__(self, search: BatchSearch, state: SearchState, *arrays: Any) -> None:
        self._search, self._state = search, state
        for name, value in zip(_RESULT_FIELDS, arrays, strict=True):
            setattr(self, name, value)

    def __repr__(self) -> str:
        if self._search.device.platform != "cpu" or _traced(self.status):
            return f"BatchSearchResult({self.status.shape[-1]} searches on {self._search.device})"
        return repr(self._host())

    def _host(self) -> BatchSearchResult:
        if _traced(self.status):
            raise _error("check() and plans() read the results on the host; call them outside of traced functions")
        call, why = "BatchSearchResult", "the statuses"
        with wait_scope(call, why):
            status, reason = (to_numpy(call, why, x) for x in (self.status, self._reason))
        out = BatchSearchResult.__new__(BatchSearchResult)
        out._search, out.status, out._reason = self._search, status, reason
        return out

    def check(self) -> None:
        """ValueError for the first search with status ``FAILED``, saying why, and for searches that halted because an
        observation did not fit ``obs_capacities`` (on a device: a wait)."""
        host = self._host()
        if bool(to_numpy("BatchSearchResult.check", "the halted searches", self._halted).any()):
            self._search._raise_halted("BatchSearchResult.check", self._state)
        host.check()

    def plans(self) -> list:
        """The plan of every search (:meth:`mymyr.rl.BatchSearchResult.plans`); on a device: a wait."""
        return self._search._plans(self._state, self._host().status)

    def paths(self, max_length: int) -> BatchPaths:
        """:meth:`mymyr.rl.BatchSearchResult.paths` as JAX arrays, without a wait."""
        return self._search._paths(self._state, self.goal_node, _whole(max_length, "max_length", 0))


def _unflatten_result(search: BatchSearch, children: tuple) -> _JaxResult:
    state, *arrays = children
    return _JaxResult(search, state, *arrays)


jax.tree_util.register_pytree_node(
    _JaxResult,
    lambda r: ((r._state, *(getattr(r, name) for name in _RESULT_FIELDS)), r._search),
    _unflatten_result,
)
