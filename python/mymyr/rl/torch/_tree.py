"""Monte Carlo tree searches with torch, on the CPU and on CUDA: :class:`TreeSearch` and :class:`CapturedTreeSearch`
(use them through :mod:`mymyr.rl.torch`)."""

import warnings
from collections.abc import Callable
from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor

from mymyr._core import _rl_search
from mymyr._core._rl import ThreadPool
from mymyr._waits import to_device, to_numpy, wait_scope
from mymyr.rl import _tree as base
from mymyr.rl._search import _MOST, SearchBatch, _whole
from mymyr.rl._tree import _error, _number

from . import _search, _search_ops

__all__ = ["CapturedTreeSearch", "TreeSearch"]


class _Engine(_search.BatchSearch, base._Engine):
    """The searches of a :class:`TreeSearch` with torch tensors."""

    _name = "TreeSearch"
    _rows_option = "searches"

    def __init__(self, table: Any, *, device: Any = "cuda", **options: Any) -> None:
        self._place(device, options["pool"])
        base._Engine.__init__(self, table, **options)
        # the rows of the results over the successors of the starts, whose number a device does not know beforehand
        if self.result_rows is None:
            self.result_rows = min(max(self.successors, self.searches * base._widest_start(self.table)), _MOST)

    def _native(self, arguments: tuple, domain: int) -> Any:
        return _rl_search.DeviceBatchSearch.tree(*arguments, domain, self.device.index)

    # ------------------------------------------------------------------------------------------ the noise

    def _draw_inputs(self, env_ids: Any, draws: Any) -> tuple:
        B = self.searches

        def ids(value: Any, name: str) -> Optional[Tensor]:
            if value is None:
                return None
            if not isinstance(value, Tensor):
                value = np.asarray(value)
                if value.dtype.kind == "u":  # (torch takes the bits as int64)
                    value = value.astype(np.uint64).view(np.int64)
                if value.dtype.kind != "i":
                    raise _error(f"{name} must be integers [{B}], one per search, not {value.dtype} "
                                 f"{list(value.shape)}")
                value = torch.from_numpy(np.ascontiguousarray(value))
            if tuple(value.shape) != (B,) or value.is_floating_point() or value.is_complex() \
                    or value.dtype == torch.bool:
                raise _error(f"{name} must be integers [{B}], one per search, not {value.dtype} {list(value.shape)}")
            return to_device("TreeSearch.reset", "the draws of the searches", value, self.device, torch.int64)

        env_ids, draws = ids(env_ids, "env_ids"), ids(draws, "draws")
        if env_ids is None:
            env_ids = torch.arange(B, device=self.device)
        if draws is None:
            draws = torch.zeros(B, dtype=torch.int64, device=self.device)
        return env_ids, draws

    def _set_draws(self, seed: int, given: tuple, noise: bool) -> None:
        env_ids, draws = given
        arrays = self._search_arrays
        arrays["seeds"].fill_(seed - (1 << 64) if seed >= 1 << 63 else seed)
        arrays["env_ids"].copy_(env_ids.index_select(0, self._order_tensor))
        arrays["draws"].copy_(draws.index_select(0, self._order_tensor))
        arrays["noise"].fill_(int(noise))

    # ------------------------------------------------------------------------------------------ steps

    def _step_part(self, part: Any, fn: Callable[[SearchBatch], Any], arrays: tuple) -> None:
        handle, tensors = arrays
        advance = _search_ops.batch_search_advance_sync if part.sync else _search_ops.batch_search_advance
        advance(handle, tensors, self._has_goals)
        if not self._cuda and not int(part.set_arrays["count"][0]):
            return
        batch = self._batch(part)
        M, P = self.successors, self.parents
        if batch is None:  # the observation did not fit (CPU)
            _search_ops.tree_search_supply(handle, tensors, torch.zeros(M, device=self.device),
                                           torch.zeros(P, device=self.device), base._FLAT_EXPONENT,
                                           torch.ones(1, dtype=torch.int64, device=self.device))
            return
        with torch.no_grad():
            logits, value, exponent = self._outputs(fn(batch))
        sizes, overflow = self._device_sizes(part, batch)
        _search_ops.tree_search_supply(handle, tensors, logits, value, exponent, overflow)
        self._keep_sizes(part, sizes)

    def _outputs(self, out: Any) -> tuple:
        """(logits [M], values [P], the exponent of the flat range) from what the function returned."""
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise _error("the function must return (logits, value)")
        given = []
        for name, x, size, per in (("logits", out[0], self.successors, "successor row"),
                                   ("value", out[1], self.parents, "state")):
            if not isinstance(x, Tensor) or x.device != self.device or x.is_complex() or x.dtype == torch.bool \
                    or tuple(x.shape) not in ((size,), (size, 1)):
                got = (f"a {x.dtype} tensor of shape {list(x.shape)} on {x.device}" if isinstance(x, Tensor)
                       else type(x).__name__)
                raise _error(f"the function's {name} must be a tensor of numbers [{size}] on {self.device}, one per "
                             f"{per}, not {got}")
            given.append(x.detach().to(torch.float32).reshape(size).contiguous())
        exponent = base._HALF_EXPONENTS.get(str(out[1].dtype).removeprefix("torch."), base._FLAT_EXPONENT)
        return given[0], given[1], exponent

    # ------------------------------------------------------------------------------------------ the results

    def _tree_result(self) -> "_TorchResult":
        with self._exclusive():
            self._started()
            B, L = self.searches, self._search_arrays["binding"].shape[2]
            control = self._search_arrays["control"]
            places, order = self._places_tensor, self._order_tensor
            counts = self._search_arrays["num_edges"][:, 0]  # in the order of the arrays
            offsets = torch.zeros(B + 1, dtype=torch.int64, device=self.device)
            offsets[1:] = torch.cumsum(counts.index_select(0, places), 0)
            begin = offsets[:-1].index_select(0, order)  # where the search of each place writes

            def zeros(dtype: torch.dtype, *shape: int) -> Tensor:
                return torch.zeros(shape, dtype=dtype, device=self.device)

            action, schema = zeros(torch.int32, B), zeros(torch.int32, B)
            binding = zeros(torch.int32, B, L)
            value, raw = zeros(torch.float32, B), zeros(torch.float32, B)
            rows = self.result_rows
            policy, visits, q = zeros(torch.float32, rows), zeros(torch.int32, rows), zeros(torch.float32, rows)
            for part in self._parts:
                handle, tensors = part.arrays
                block = slice(part.begin, part.end)
                _search_ops.tree_search_result(handle, tensors, begin[block].contiguous(), action[block],
                                               schema[block], binding[block], value[block], raw[block], policy,
                                               visits, q)
            # a search whose rows end past the arrays gets none of them: offsets do not decrease, so all that lies past
            # the last search that fits belongs to such searches
            truncated = (offsets[1:] > rows) & (offsets[1:] > offsets[:-1])
            tail = torch.arange(rows, device=self.device) >= torch.where(offsets <= rows, offsets, 0).max()
            for edges in (policy, visits, q):
                edges.masked_fill_(tail, 0)

            def column(word: int) -> Tensor:
                return control[:, word].index_select(0, places)

            status = column(base._STATUS)
            goal = torch.where(status == base.TreeSearchResult.FAILED, -1, column(base._GOAL_NODE))
            return _TorchResult(self, {
                "action": action.index_select(0, places), "schema": schema.index_select(0, places),
                "binding": binding.index_select(0, places), "value": value.index_select(0, places),
                "raw_value": raw.index_select(0, places), "offsets": offsets.clamp(max=_MOST).to(torch.int32),
                "policy": policy, "visits": visits, "q": q, "truncated": truncated, "goal_node": goal,
                "simulations": column(base._SIMULATIONS), "status": status.to(torch.uint8),
                "reason": column(base._REASON),
            })


class _TorchResult(base.TreeSearchResult):
    """:class:`mymyr.rl.TreeSearchResult` of tensors on the searches' device. ``policy``, ``visits`` and ``q`` have a
    fixed number of rows (``result_rows``): entries past ``offsets[-1]`` are 0, and so are the rows of the searches
    that ``truncated`` marks."""

    def __repr__(self) -> str:
        if self._engine.device.type == "cuda":  # reads nothing
            return f"TreeSearchResult({len(self)} searches on {self._engine.device})"
        return repr(self._host())

    def _host(self) -> base.TreeSearchResult:
        call, why = "TreeSearchResult", "the statuses"
        with wait_scope(call, why):
            fields = {name: to_numpy(call, why, getattr(self, name)) for name in ("status", "simulations", "offsets")}
            fields["reason"] = to_numpy(call, why, self._reason)
        return base.TreeSearchResult(self._engine, fields)

    def check(self) -> None:
        """:meth:`mymyr.rl.TreeSearchResult.check` (on a device: a wait). ValueError as well when the successors of a
        start did not fit the rows of ``policy``, ``visits`` and ``q`` (``truncated``)."""
        host = self._host()
        host.check()
        total, rows = int(host.offsets[-1]), len(self.policy)
        if total > rows:
            raise _error(_cut(total, rows))


def _cut(total: int, rows: int) -> str:
    return (f"the starts have {total} successors in all, more than the {rows} rows of policy, visits and q, which hold "
            "0 for the searches that truncated marks; pass a larger result_rows=")


def _warn_cut(search: "TreeSearch", result: Any) -> None:
    """A RuntimeWarning after a ``run``, which waits anyway, when results were cut."""
    call, why = "TreeSearch.run", "whether the results of searches were cut"
    with wait_scope(call, why):
        total = int(to_numpy(call, why, result.offsets[-1]))
    if total > search.result_rows:
        warnings.warn(f"mymyr: TreeSearch: {_cut(total, search.result_rows)}", RuntimeWarning, stacklevel=3)


class TreeSearch(base.TreeSearch):
    """:class:`mymyr.rl.TreeSearch` with torch tensors, on the CPU or a CUDA device (``device``, default ``"cuda"``)::

        search = mymyr.rl.torch.TreeSearch(table, searches=1024, simulations=32, observation=encoder)
        result = search.run(lambda batch: (batch.scores_of_targets(scores), value), task_ids=ids, states=states,
                            seed=env.seed, env_ids=env.env_ids, draws=env.draws)

    Every argument of :class:`mymyr.rl.TreeSearch` means what it means there, and from the same logits and values the
    searches and their results are the same, byte for byte, on every device. The function gets an
    :class:`mymyr.rl.SearchBatch` of tensors on the device and returns ``(logits, value)`` there; it runs under
    ``torch.no_grad``. The fields of the result are tensors on the device; ``policy``, ``visits`` and ``q`` have a
    fixed number of rows, ``result_rows`` (default: ``successors``, and at least ``searches`` times the most successors
    of an initial state), those past ``offsets[-1]`` all 0. Starts given by ``states=`` can be wider than the initial
    states: a search whose successors end past the rows has 0 there and True in ``truncated``; leave it out of a
    training batch, or pass a larger ``result_rows``. :meth:`run` warns about such searches (RuntimeWarning) and
    ``result().check()`` raises.

    On a CUDA device the trees stay on the device, and :meth:`step`, :meth:`result` and its ``paths`` wait for nothing.
    :meth:`step` calls the function on every step, once per domain, and raises nothing when an observation does not fit
    ``obs_capacities``: those searches halt, and :attr:`running` and :meth:`run` raise the ValueError. ``reset`` waits
    (``env_ids`` and ``draws`` tensors on the device are taken as they are), :attr:`running` reads the device, and
    ``result().check()`` waits. A table whose expansion needs the host is stepped with a wait in each step.
    :meth:`capture` captures the steps of a search into one CUDA graph."""

    _engine_class = _Engine

    def __init__(self, table: Any, *, searches: int = 1024, simulations: int = 32, considered: int = 16,
                 gamma: float = 0.99, step_reward: float = 0.0, goal_reward: float = 1.0,
                 dead_end_reward: float = 0.0, cost_weight: float = 0.0, revisits: str = "mask",
                 visit_offset: float = 50.0, value_scale: float = 0.1, max_depth: Optional[int] = None,
                 observation: Any = None, obs_capacities: Any = None, max_edges: Optional[int] = None,
                 successors: Optional[int] = None, result_rows: Optional[int] = None,
                 pool: Optional[ThreadPool] = None, device: Any = "cuda") -> None:
        self._engine = self._engine_class(
            table, device=device, searches=searches, simulations=simulations, considered=considered, gamma=gamma,
            step_reward=step_reward, goal_reward=goal_reward, dead_end_reward=dead_end_reward,
            cost_weight=cost_weight, revisits=revisits, visit_offset=visit_offset, value_scale=value_scale,
            max_depth=max_depth, observation=observation, obs_capacities=obs_capacities, max_edges=max_edges,
            successors=successors, result_rows=result_rows, pool=pool)

    device = property(lambda self: self._engine.device)
    result_rows = property(lambda self: self._engine.result_rows, doc="The rows of policy, visits and q.")

    def run(self, fn: Callable[[SearchBatch], Any], task_ids: Any = None, states: Any = None, goals: Any = None, *,
            seed: Any = 0, env_ids: Any = None, draws: Any = None, noise: bool = True,
            check_every: int = 8) -> base.TreeSearchResult:
        """:meth:`reset`, then :meth:`step` until no search runs, then :meth:`result`. On a CUDA device the
        ``simulations + 1`` steps of a search that never waits run without a read; after them the loop reads every
        ``check_every`` steps whether searches still run (a wait)."""
        check_every = _whole(check_every, "check_every", 1, of="TreeSearch")
        self.reset(task_ids, states, goals, seed=seed, env_ids=env_ids, draws=draws, noise=noise)
        cuda = self._engine.device.type == "cuda"
        if cuda:
            for _ in range(self.simulations + 1):
                self.step(fn)
        while self.running:
            for _ in range(check_every if cuda else 1):
                self.step(fn)
        result = self.result()
        _warn_cut(self, result)
        return result

    def result(self) -> base.TreeSearchResult:
        """The results so far (searches that still run have status RUNNING and the policy of their simulations):
        tensors on the device, without a wait."""
        return self._engine._tree_result()

    def capture(self, fn: Callable[[SearchBatch], Any], steps: Optional[int] = None) -> "CapturedTreeSearch":
        """``steps`` steps with ``fn`` (default: the ``simulations + 1`` of a whole search) captured into one CUDA graph
        (:class:`CapturedTreeSearch`), whose ``run(task_ids)`` gives what :meth:`run` gives. ``fn`` and the encoder must
        be capturable, as for :meth:`mymyr.rl.torch.BatchSearch.capture`. A suite needs a :meth:`reset` first. ValueError
        on the CPU and for a table whose expansion needs the host."""
        steps = self.simulations + 1 if steps is None else _number(steps, "steps", 1)
        return CapturedTreeSearch(self, self._engine.capture(fn, steps))


class CapturedTreeSearch:
    """Steps of a :class:`TreeSearch` with a function, captured into one CUDA graph; made by
    :meth:`TreeSearch.capture`.

    :meth:`replay` continues the searches from where they are by ``steps`` steps with one launch, which waits for
    nothing. What a capture reads and how long it stays valid is as for :class:`mymyr.rl.torch.CapturedBatchSearch`."""

    def __init__(self, search: TreeSearch, graph: Any) -> None:
        self.search, self._graph = search, graph

    steps = property(lambda self: self._graph.steps)
    fn = property(lambda self: self._graph.fn)

    def replay(self) -> None:
        """Runs the captured steps on torch's current stream of the searches' device."""
        self._graph.replay()

    def run(self, task_ids: Any = None, states: Any = None, goals: Any = None, *, seed: Any = 0, env_ids: Any = None,
            draws: Any = None, noise: bool = True) -> base.TreeSearchResult:
        """``search.reset(...)``, then replays until the ``simulations + 1`` steps of a search that never waits are
        done, then as long as searches still run (a wait per replay to read it), then ``search.result()``."""
        search = self.search
        search.reset(task_ids, states, goals, seed=seed, env_ids=env_ids, draws=draws, noise=noise)
        for _ in range(-(-(search.simulations + 1) // self.steps)):
            self.replay()
        while search.running:
            self.replay()
        result = search.result()
        _warn_cut(search, result)
        return result

    def __repr__(self) -> str:
        return f"CapturedTreeSearch(steps={self.steps}, search={self.search!r})"
