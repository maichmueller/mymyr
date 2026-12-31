"""Monte Carlo tree searches with JAX, on the CPU and on CUDA: :class:`TreeSearch` (use it through
:mod:`mymyr.rl.jax`)."""

from collections.abc import Callable
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr._core._rl import ThreadPool
from mymyr._waits import to_numpy, wait_scope
from mymyr.rl import _search as base_search
from mymyr.rl import _tree as base
from mymyr.rl._search import _MOST, BatchPaths, SearchBatch, _whole
from mymyr.rl._tree import _error, _flag

from . import _ffi, _search
from ._env import key_seed
from ._search import SearchState, _traced, _unbatched
from ._segments import _halves as _counter_halves
from ._varying import renews_empty_arrays, varying

__all__ = ["TreeSearch"]

# the arrays of a TreeSearchResult, and why its searches failed
_FIELDS = ("action", "schema", "binding", "value", "raw_value", "offsets", "policy", "visits", "q", "truncated",
           "goal_node", "simulations", "status", "_reason")


class _Engine(_search.BatchSearch, base._Engine):
    """The searches of a :class:`TreeSearch` with JAX arrays."""

    _name = "TreeSearch"

    def __init__(self, table: Any, *, device: Any = None, **options: Any) -> None:
        self._place(device, options["pool"])
        base._Engine.__init__(self, table, **options)
        # the rows of the results over the successors of the starts, whose number a device does not know beforehand
        if self.result_rows is None:
            self.result_rows = min(max(self.successors, self.searches * base._widest_start(self.table)), _MOST)

    # ------------------------------------------------------------------------------------------ init

    def _counters(self, value: Any, name: str, pairs: bool) -> Any:
        """``env_ids`` or ``draws`` as uint32 [B, 2] (low, high); with ``pairs`` such halves are taken as they are."""
        B = self.searches
        if not isinstance(value, jax.Array):
            value = np.asarray(value)
        integer = jnp.issubdtype(value.dtype, jnp.integer)
        shape = tuple(value.shape)
        if not integer or not (shape == (B,) or (pairs and shape == (B, 2))):
            raise _error(f"{name} must be integers [{B}], one per search, not {value.dtype} {list(shape)}")
        if isinstance(value, jax.Array):
            return self._placed(_counter_halves(value).astype(jnp.uint32))
        if value.ndim == 2:
            return self._placed(np.ascontiguousarray(value, np.uint32))
        # split here: without x64, jnp.asarray keeps only the low half of each counter
        return self._placed(np.ascontiguousarray(value.astype(np.uint64)).view(np.uint32).reshape(B, 2))

    def _noise_flag(self, noise: Any) -> Any:
        """``noise`` as uint32 0 or 1 (traced when it is)."""
        if not isinstance(noise, jax.Array):
            return self._placed(np.asarray(_flag(noise), np.uint32))
        if noise.shape != () or not any(jnp.issubdtype(noise.dtype, kind) for kind in (jnp.bool_, jnp.integer,
                                                                                       jnp.floating)):
            raise _error(f"noise must be one bool, not {noise.dtype} {list(noise.shape)}")
        return self._placed((noise != 0).astype(jnp.uint32))

    def init(self, task_ids: Any = None, states: Any = None, goals: Any = None, *, seed: Any = 0, env_ids: Any = None,
             draws: Any = None, noise: Any = True) -> SearchState:
        try:
            words = key_seed(seed)
        except (TypeError, ValueError):
            raise TypeError(f"mymyr: TreeSearch: seed must be an int or a JAX key, not {type(seed).__name__}") from None
        if words.shape != (2,):
            raise _error("seed must be one int or one JAX key")
        B = self.searches
        env_ids = (self._placed(np.stack((np.arange(B, dtype=np.uint32), np.zeros(B, np.uint32)), axis=1))
                   if env_ids is None else self._counters(env_ids, "env_ids", False))
        draws = self._placed(np.zeros((B, 2), np.uint32)) if draws is None else self._counters(draws, "draws", True)
        words, noise = self._placed(words), self._noise_flag(noise)
        words, env_ids, draws, noise = _unbatched(lambda *given: given, self._error)(words, env_ids, draws, noise)
        state = super().init(task_ids, states, goals)
        env_ids, draws = env_ids[state.order], draws[state.order]  # in the order of the arrays
        places = self._places_of["search"]
        trees, begin = [], 0
        for (_, n), own in zip(state.meta.parts, state.trees):
            own = list(own)
            own[places["seeds"]] = jnp.broadcast_to(words, (n, 2))
            own[places["env_ids"]] = env_ids[begin:begin + n]
            own[places["draws"]] = draws[begin:begin + n]
            own[places["noise"]] = jnp.broadcast_to(noise, (n,))
            trees.append(tuple(own))
            begin += n
        return varying(state._replace(trees=tuple(trees)), words, env_ids, draws, noise)

    # ------------------------------------------------------------------------------------------ steps

    def _values(self, out: Any) -> tuple:
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise _error("the function must return (logits, value)")
        value = out[1] if isinstance(out[1], jax.Array) else np.asarray(out[1])
        exponent = base._HALF_EXPONENTS.get(value.dtype.name, base._FLAT_EXPONENT)
        given = []
        for name, x, size, per in (("logits", out[0], self.successors, "successor row"),
                                   ("value", value, self.parents, "state")):
            if not isinstance(x, jax.Array):
                x = np.asarray(x)
            if x.shape not in ((size,), (size, 1)) or not (jnp.issubdtype(x.dtype, jnp.integer)
                                                           or jnp.issubdtype(x.dtype, jnp.floating)):
                raise _error(f"the function's {name} must be numbers [{size}], one per {per}, not {x.dtype} "
                             f"{list(x.shape)}")
            if not isinstance(x, jax.Array):
                with np.errstate(over="ignore"):  # cast on the host, as mymyr.rl.TreeSearch does
                    x = x.astype(np.float32)
            elif not isinstance(x, jax.core.Tracer) and x.committed and x.devices() != {self.device}:
                found = ", ".join(sorted(str(d) for d in x.devices()))
                raise _error(f"the function's {name} must be on {self.device}, the search's device, not on {found}")
            given.append(jax.lax.stop_gradient(self._placed(x).reshape(size).astype(jnp.float32)))
        return tuple(given), (exponent,)

    def _supply_target(self, attributes: dict, operands: tuple, static: tuple) -> Any:
        return _ffi.search_supply_tree(attributes, operands[:-3], *operands[-3:], static[0])

    # ------------------------------------------------------------------------------------------ results

    def _result_call(self, parts: tuple) -> Callable[..., Any]:
        """The compiled result of searches in the parts (domain, searches): from their places and the arrays of their
        trees to the fields."""
        key = ("result", parts)
        run = self._compiled.get(key)
        if run is None:
            rows, places_of = self.result_rows, self._places_of["search"]
            L = self._layout["search"][places_of["binding"]][2][2]
            calls = []
            for domain, n in parts:
                shapes = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in (
                    ((n,), jnp.int32), ((n,), jnp.int32), ((n, L), jnp.int32), ((n,), jnp.float32),
                    ((n,), jnp.float32))]
                calls.append((self._attributes(domain, False), shapes, n))

            def core(order: Any, places: Any, *trees: tuple) -> tuple:
                control = jnp.concatenate([t[places_of["control"]] for t in trees])[places]
                counts = jnp.concatenate([t[places_of["num_edges"]][:, 0] for t in trees])
                ends = jnp.cumsum(counts.astype(jnp.uint32)[places], dtype=jnp.uint32)
                offsets = jnp.concatenate((jnp.zeros(1, jnp.uint32), ends))
                begin = offsets[:-1][order]  # where the search of each place writes
                edges = (jnp.zeros(rows, jnp.float32), jnp.zeros(rows, jnp.int32), jnp.zeros(rows, jnp.float32))
                columns, first = [], 0
                for (attributes, shapes, n), own in zip(calls, trees):
                    block = begin[first:first + n]
                    block = jnp.stack((block, jnp.zeros_like(block)), axis=1)
                    out = _ffi.search_tree_result(attributes, shapes, own, block, edges)
                    columns.append(out[:5])
                    edges = tuple(out[5:])
                    first += n
                action, schema, binding, value, raw = (jnp.concatenate(c)[places] for c in zip(*columns))
                # a search whose rows end past the arrays gets none of them: offsets do not decrease, so all that lies
                # past the last search that fits belongs to such searches
                truncated = (offsets[1:] > rows) & (offsets[1:] > offsets[:-1])
                tail = jnp.arange(rows, dtype=jnp.uint32) >= jnp.where(offsets <= rows, offsets, 0).max()
                policy, visits, q = (jnp.where(tail, 0, x) for x in edges)
                status = control[:, base._STATUS]
                goal = jnp.where(status == base.TreeSearchResult.FAILED, -1,
                                 control[:, base._GOAL_NODE].astype(jnp.int32))
                return (action, schema, binding, value, raw, jnp.minimum(offsets, _MOST).astype(jnp.int32), policy,
                        visits, q, truncated, goal, control[:, base._SIMULATIONS].astype(jnp.int32),
                        status.astype(jnp.uint8), control[:, base._REASON])

            run = self._compiled[key] = jax.jit(_unbatched(core, self._error))
        return run

    def tree_result(self, state: SearchState) -> "_JaxResult":
        self._check_state(state)
        run = self._result_call(state.meta.parts)
        return _JaxResult(self, state, *run(state.order, state.places, *state.trees))


class _JaxResult(base.TreeSearchResult):
    """:class:`mymyr.rl.TreeSearchResult` of JAX arrays on the searches' device, a pytree. ``policy``, ``visits`` and
    ``q`` have a fixed number of rows (``result_rows``): entries past ``offsets[-1]`` are 0, and so are the rows of the
    searches that ``truncated`` marks."""

    def __init__(self, engine: _Engine, state: SearchState, *arrays: Any) -> None:
        self._engine, self._state = engine, state
        for name, value in zip(_FIELDS, arrays, strict=True):
            setattr(self, name, value)

    def __len__(self) -> int:
        return self.status.shape[-1]

    def __repr__(self) -> str:
        if self._engine.device.platform != "cpu" or _traced(self.status):  # reads nothing
            return f"TreeSearchResult({len(self)} searches on {self._engine.device})"
        return repr(self._host())

    def _host(self) -> base.TreeSearchResult:
        if _traced(self.status):
            raise _error("check() reads the results on the host; call it outside of traced functions")
        call, why = "TreeSearchResult", "the statuses"
        with wait_scope(call, why):
            fields = {name: to_numpy(call, why, getattr(self, name)) for name in ("status", "simulations", "offsets")}
            fields["reason"] = to_numpy(call, why, self._reason)
        return base.TreeSearchResult(self._engine, fields)

    def check(self) -> None:
        """:meth:`mymyr.rl.TreeSearchResult.check` (on a device: a wait). ValueError as well for searches that halted
        because an observation did not fit ``obs_capacities``, and when the successors of a start did not fit the rows of
        ``policy``, ``visits`` and ``q`` (``truncated``)."""
        host = self._host()
        engine = self._engine
        if any(part.encoder is not None for part in engine._domains):
            engine._raise_halted("TreeSearchResult.check", self._state)
        host.check()
        total, rows = int(host.offsets[-1]), self.policy.shape[0]
        if total > rows:
            raise _error(f"the starts have {total} successors in all, more than the {rows} rows of policy, visits and "
                         "q, which hold 0 for the searches that truncated marks; pass a larger result_rows=")

    def paths(self, max_length: int) -> BatchPaths:
        """:meth:`mymyr.rl.TreeSearchResult.paths` as JAX arrays, without a wait."""
        return self._engine._paths(self._state, self.goal_node, _whole(max_length, "max_length", 0, of="TreeSearch"))


jax.tree_util.register_pytree_node(
    _JaxResult,
    lambda r: ((r._state, *(getattr(r, name) for name in _FIELDS)), r._engine),
    lambda engine, children: _JaxResult(engine, *children),
)


class TreeSearch(base.TreeSearch):
    """:class:`mymyr.rl.TreeSearch` as functions of a state, with JAX arrays on the CPU or a CUDA device (``device``,
    None: JAX's default device)::

        search = mymyr.rl.jax.TreeSearch(table, searches=1024, simulations=32, observation=encoder)

        def fn(params, batch):
            scores, value = apply(params, batch.obs)
            return batch.scores_of_targets(scores), value

        state = search.init(task_ids, states, seed=key, env_ids=env_ids, draws=draws)
        state = search.run(state, functools.partial(fn, params), max_steps=search.simulations + 1)
        result = search.result(state)

    Every argument of :class:`mymyr.rl.TreeSearch` means what it means there, and from the same logits and values the
    searches and their results are the same, byte for byte, on every device. ``seed`` is an int or a JAX key (the seed
    of an environment with that key). The object holds no searches: :meth:`init` returns their
    :class:`~mymyr.rl.jax.SearchState`, a pytree, and :meth:`step`, :meth:`run`, :meth:`running` and :meth:`result`
    take it, inside ``jax.jit`` too, as those of :class:`mymyr.rl.jax.BatchSearch`. The function gets an
    :class:`mymyr.rl.SearchBatch` of JAX arrays and returns ``(logits, value)``; it is called in every step, once per
    domain. No gradient passes through what it returns.

    The fields of a result are JAX arrays; ``policy``, ``visits`` and ``q`` have a fixed number of rows,
    ``result_rows`` (default: ``successors``, and at least ``searches`` times the most successors of an initial state),
    as those of :class:`mymyr.rl.torch.TreeSearch`: ``truncated`` marks the searches that have no rows.

    In ``jax.shard_map`` each device has searches of its own: make the object with ``searches`` equal to the rows of
    one device and pass ``env_ids``, whose default counts from 0 on every device. ``jax.vmap`` is refused; ``searches``
    is the batch."""

    _engine_class = _Engine

    def __init__(self, table: Any, *, searches: int = 1024, simulations: int = 32, considered: int = 16,
                 gamma: float = 0.99, step_reward: float = 0.0, goal_reward: float = 1.0,
                 dead_end_reward: float = 0.0, cost_weight: float = 0.0, revisits: str = "mask",
                 visit_offset: float = 50.0, value_scale: float = 0.1, max_depth: Optional[int] = None,
                 observation: Any = None, obs_capacities: Any = None, max_edges: Optional[int] = None,
                 successors: Optional[int] = None, result_rows: Optional[int] = None,
                 pool: Optional[ThreadPool] = None, device: Any = None) -> None:
        self._engine = self._engine_class(
            table, device=device, searches=searches, simulations=simulations, considered=considered, gamma=gamma,
            step_reward=step_reward, goal_reward=goal_reward, dead_end_reward=dead_end_reward,
            cost_weight=cost_weight, revisits=revisits, visit_offset=visit_offset, value_scale=value_scale,
            max_depth=max_depth, observation=observation, obs_capacities=obs_capacities, max_edges=max_edges,
            successors=successors, result_rows=result_rows, pool=pool)

    device = property(lambda self: self._engine.device)
    result_rows = property(lambda self: self._engine.result_rows, doc="The rows of policy, visits and q.")

    def reset(self, *args: Any, **kwargs: Any) -> None:
        raise _error("a JAX search holds no searches: use state = search.init(task_ids, ...)")

    @renews_empty_arrays
    def init(self, task_ids: Any = None, states: Any = None, goals: Any = None, *, seed: Any = 0, env_ids: Any = None,
             draws: Any = None, noise: Any = True) -> SearchState:
        """The state of B started searches. ``task_ids``, ``states`` and ``goals`` as for
        :meth:`mymyr.rl.jax.BatchSearch.init`; ``seed``, ``env_ids``, ``draws`` and ``noise`` as for
        :meth:`mymyr.rl.TreeSearch.reset`, where ``seed`` can be a JAX key and ``draws`` uint32 halves [B, 2] (low
        first), as an :class:`~mymyr.rl.jax.EnvState` holds them. All can be traced."""
        return self._engine.init(task_ids, states, goals, seed=seed, env_ids=env_ids, draws=draws, noise=noise)

    @renews_empty_arrays
    def step(self, state: SearchState, fn: Callable[[SearchBatch], Any]) -> SearchState:
        """``state`` after one step of every running search: at most one simulation each, and ``fn(batch)`` once per
        domain. As :meth:`mymyr.rl.jax.BatchSearch.step`."""
        return self._engine.step(state, fn)

    @renews_empty_arrays
    def run(self, state: SearchState, fn: Callable[[SearchBatch], Any],
            max_steps: Optional[int] = None) -> SearchState:
        """``state`` after ``step(fn)`` until no search runs (a ``lax.while_loop``), or with ``max_steps`` after that
        many steps (a ``lax.scan``, which reads nothing). ``max_steps=simulations + 1`` is a whole search where no
        search waits for room in ``successors``; searches that wait are RUNNING after it."""
        return self._engine.run(state, fn, max_steps)

    def running(self, state: SearchState) -> Any:
        """The number of searches of ``state`` that run, as :meth:`mymyr.rl.jax.BatchSearch.running`."""
        return self._engine.running(state)

    @renews_empty_arrays
    def resume(self, state: SearchState) -> SearchState:
        """``state`` with the searches that halted (an observation did not fit ``obs_capacities``) going on, after
        larger ``obs_capacities`` were set."""
        return self._engine.resume(state)

    @renews_empty_arrays
    def result(self, state: SearchState) -> base.TreeSearchResult:
        """The results of ``state`` (searches that still run have status RUNNING and the policy of their simulations):
        JAX arrays, without a wait."""
        return self._engine.tree_result(state)
