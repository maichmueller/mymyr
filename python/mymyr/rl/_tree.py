"""Monte Carlo tree searches of a batch with a caller's function: :class:`TreeSearch` (use it through
:mod:`mymyr.rl`)."""

import math
import numbers
import warnings
from collections.abc import Callable
from typing import Any, Optional

import numpy as np

from mymyr._core import _rl_search
from mymyr._core._rl import TaskSuite, ThreadPool
from mymyr.rl._ops import require_deterministic
from mymyr.rl._search import (_LEAST_SUCCESSORS, _MOST, _NEGATIVE_COST, _NOT_INT32, _NOT_INT32_MESSAGE,
                              _SUCCESSORS_PER_PARENT, BatchPaths, BatchSearch, BatchSearchResult, SearchBatch, _Part,
                              _whole)

__all__ = ["TreeSearch", "TreeSearchResult"]

_MOST_EDGES = 2**23  # rl::tree_search::k_max_edges
# rl::batch_search::Control, and rl::tree_search::control
_STATUS, _SIMULATIONS, _GOAL_NODE, _REASON = 0, 3, 9, 15
# why a search failed (rl::batch_search::Failure)
_VALUE, _SUCCESSORS, _EDGES, _INCONSISTENT = 1, 2, 7, 8
_HALTED, _RUNNING = 0, 1
# the exponent of the range below which values count as equal (rl::tree_search::k_flat_exponent), and the last places
# of the half precision types
_FLAT_EXPONENT = 16
_HALF_EXPONENTS = {"float16": 10, "bfloat16": 7}
# the least default max_edges, per simulation and in all, and the initial states expanded at a time to find the widest
_EDGES_PER_NODE, _LEAST_EDGES, _INITIAL_CHUNK = 16, 1024, 256


def _error(message: str) -> ValueError:
    return ValueError(f"mymyr: TreeSearch: {message}")


def _flag(noise: Any) -> bool:
    """``noise`` as a bool: one bool or number, also as an array or tensor without dimensions."""
    if isinstance(noise, (numbers.Real, np.bool_)):
        return bool(noise)
    if getattr(noise, "shape", None) == ():
        dtype = noise.dtype  # (of NumPy or torch: the latter has no kind)
        if getattr(dtype, "kind", "f") in "biuf" and not getattr(dtype, "is_complex", False):
            return bool(noise != 0)
    got = f"{noise.dtype} {list(noise.shape)}" if hasattr(noise, "shape") else type(noise).__name__
    raise _error(f"noise must be one bool, not {got}")


def _number(value: Any, name: str, least: int, most: int = _MOST) -> int:
    return _whole(value, name, least, most, of="TreeSearch")


def _real(value: Any, name: str, least: float = -math.inf, most: float = math.inf) -> float:
    if not isinstance(value, numbers.Real):
        raise TypeError(f"mymyr: TreeSearch: {name} must be a number, not {type(value).__name__}")
    value = float(value)
    if not (math.isfinite(value) and least <= value <= most):
        bounds = "" if math.isinf(least) else f" of at least {least:g}" if math.isinf(most) else (
            f" in [{least:g}, {most:g}]")
        raise _error(f"{name} must be a finite number{bounds}, not {value}")
    return value


def _widest_start(table: Any) -> int:
    """The most successors that an initial state of the table's instances has."""
    from mymyr import rl

    rows = np.asarray(table.initial_states())

    def widest(begin: int, end: int) -> int:
        try:
            offsets = rl.expand(table, rows[begin:end], np.arange(begin, end, dtype=np.int32)).offsets
        except OverflowError:  # a successor's value is not an int32: a search from such a start fails when it steps
            return max((widest(i, i + 1) for i in range(begin, end)), default=0) if end - begin > 1 else 0
        return int(np.diff(np.asarray(offsets)).max())

    return max(widest(begin, min(begin + _INITIAL_CHUNK, len(rows))) for begin in range(0, len(rows), _INITIAL_CHUNK))


class _Engine(BatchSearch):
    """The searches of a :class:`TreeSearch`: those of :class:`mymyr.rl.BatchSearch` with its tree rule."""

    _error = staticmethod(_error)
    _values_actions = "a tree search"
    algorithm, scores = "tree", "policy"

    def __init__(self, table: Any, *, searches: int, simulations: int, considered: int, gamma: float,
                 step_reward: float, goal_reward: float, dead_end_reward: float, cost_weight: float, revisits: str,
                 visit_offset: float, value_scale: float, max_depth: Optional[int], observation: Any,
                 obs_capacities: Any, max_edges: Optional[int], successors: Optional[int],
                 result_rows: Optional[int], pool: Optional[ThreadPool]) -> None:
        from mymyr import rl

        searches = _number(searches, "searches", 1)
        simulations = _number(simulations, "simulations", 0, _MOST - 1)
        if searches * (simulations + 1) > _MOST:
            raise _error(f"searches * (simulations + 1) must be at most 2**31 - 1, not {searches * (simulations + 1)}")
        considered = _number(considered, "considered", 1)
        if revisits not in ("mask", "keep"):
            raise _error(f"revisits must be 'mask' or 'keep', not {revisits!r}")
        gamma = _real(gamma, "gamma", 0, 1)
        step_reward, goal_reward = _real(step_reward, "step_reward"), _real(goal_reward, "goal_reward")
        dead_end_reward = _real(dead_end_reward, "dead_end_reward")
        cost_weight = _real(cost_weight, "cost_weight", 0)
        visit_offset, value_scale = _real(visit_offset, "visit_offset", 0), _real(value_scale, "value_scale", 0)
        if max_depth is not None:
            max_depth = _number(max_depth, "max_depth", 1)
        if not isinstance(table, (rl.TaskSuite, rl.TaskTable)):
            table = rl.as_table(table)
        require_deterministic(table, "TreeSearch")
        if max_edges is None:
            nodes = simulations + 1
            wanted = max(_EDGES_PER_NODE * nodes, _LEAST_EDGES, _widest_start(table) * nodes)
            max_edges = max(min(wanted, _MOST_EDGES, _MOST // searches), 1)
        else:
            max_edges = _number(max_edges, "max_edges", 1, _MOST_EDGES)
        if searches * max_edges > _MOST:
            raise _error(f"searches * max_edges must be at most 2**31 - 1, not {searches * max_edges}")
        successors = (min(max(_SUCCESSORS_PER_PARENT * searches, _LEAST_SUCCESSORS), _MOST) if successors is None
                      else _number(successors, "successors", 1))
        if result_rows is not None:
            result_rows = _number(result_rows, "result_rows", 1)
        self.result_rows = result_rows  # (None: on a device chosen from the initial states; not used here)

        self.table = table
        self.searches, self.simulations, self.considered = searches, simulations, considered
        self.gamma, self.step_reward, self.goal_reward = gamma, step_reward, goal_reward
        self.dead_end_reward, self.cost_weight, self.revisits = dead_end_reward, cost_weight, revisits
        self.visit_offset, self.value_scale, self.max_depth = visit_offset, value_scale, max_depth
        self.max_edges, self.successors = max_edges, successors
        self.width, self.max_states = 1, simulations + 1
        self.parents = self.evaluations = self._rows = searches  # one row of a batch per search
        arguments = (table, searches, max_edges, successors, simulations, considered, gamma, step_reward, goal_reward,
                     dead_end_reward, cost_weight, visit_offset, value_scale, revisits == "mask", max_depth)
        self._setup(arguments, pool, observation, obs_capacities)

    def _make_engine(self, arguments: tuple, pool: Any) -> None:
        self._engine = _rl_search.BatchSearch.tree(*arguments, pool)

    def _draw_inputs(self, env_ids: Any, draws: Any) -> tuple:
        """env_ids and draws of a reset, checked, search by search."""
        B = self.searches

        def ids(value: Any, name: str, default: np.ndarray) -> np.ndarray:
            if value is None:
                return default
            value = np.asarray(value)
            if value.shape != (B,) or value.dtype.kind not in "iu":
                raise _error(f"{name} must be integers [{B}], one per search, not {value.dtype} {list(value.shape)}")
            return value.astype(np.uint64)

        return ids(env_ids, "env_ids", np.arange(B, dtype=np.uint64)), ids(draws, "draws", np.zeros(B, np.uint64))

    def _set_draws(self, seed: int, given: tuple, noise: bool) -> None:
        """Where the noise of the started searches comes from."""
        env_ids, draws = given
        for part in self._parts:
            index = self._order[part.begin:part.end]
            self._engine.draws(part.arrays, seed, np.ascontiguousarray(env_ids[index]),
                               np.ascontiguousarray(draws[index]), noise)

    def _step_part(self, part: _Part, fn: Callable[[SearchBatch], Any]) -> None:
        self._engine.advance(part.arrays)
        if not part.set_arrays["count"][0]:
            return
        M, P = self.successors, self.parents
        batch = self._batch(part)
        if batch is None:  # the observation did not fit
            self._engine.supply_tree(part.arrays, np.zeros(M, np.float32), np.zeros(P, np.float32), _FLAT_EXPONENT,
                                     True)
            return
        out = fn(batch)
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise _error("the function must return (logits, value)")
        logits, value = np.asarray(out[0]), np.asarray(out[1])
        exponent = _HALF_EXPONENTS.get(value.dtype.name, _FLAT_EXPONENT)
        given = []
        for name, x, size, per in (("logits", logits, M, "successor row"), ("value", value, P, "state")):
            if x.shape not in ((size,), (size, 1)) or (x.dtype.kind not in "fiu" and x.dtype.name != "bfloat16"):
                raise _error(f"the function's {name} must be numbers [{size}], one per {per}, not {x.dtype} "
                             f"{list(x.shape)}")
            with np.errstate(over="ignore"):
                given.append(np.array(x.reshape(size), np.float32))
        self._engine.supply_tree(part.arrays, given[0], given[1], exponent, False)


class TreeSearchResult:
    """The results of a :class:`TreeSearch`, search by search in the order of ``task_ids``: NumPy arrays.

    - ``action`` int32 [B]: the position of the chosen action among the successors of the start, in the order of
      ``rl.expand`` (what an environment with ``actions="index"`` takes); -1 without one. ``schema`` int32 [B] and
      ``binding`` int32 [B, L]: its label, -1 without one.
    - ``value`` float32 [B]: the value of the start after the search (the mixed value of equation 33), 0 for a start
      that satisfies the goal and ``dead_end_reward`` for one without successors; ``raw_value``: the function's.
    - ``offsets`` int32 [B + 1], ``policy`` float32 [M], ``visits`` int32 [M], ``q`` float32 [M]: over the successors of
      the starts, the actions of search i in ``[offsets[i], offsets[i + 1])``, the rows of
      ``rl.expand(table, states, task_ids)`` in the same order: the improved policy (probabilities: the policy to
      learn), the visit counts of the actions and their completed values (equation 10). An action of probability 0 (a
      logit of -inf, or a state that the path already has) has 0 in all three, and a start that satisfies the goal and a
      failed search have 0 everywhere.
    - ``truncated`` bool [B]: the successors of the start did not fit the rows of ``policy``, ``visits`` and ``q``, which
      hold 0 for this search (``offsets`` stay exact). Only the results of :class:`mymyr.rl.torch.TreeSearch` and
      :class:`mymyr.rl.jax.TreeSearch` have a fixed number of rows (``result_rows``); here it is all False.
    - ``goal_node`` int32 [B]: the node of the first goal in the search's tree (0: the start), -1 without one;
      ``simulations`` int32 [B]: the simulations done.
    - ``status`` uint8 [B], with the constants of :class:`mymyr.rl.BatchSearchResult`: SOLVED (all simulations done and a
      goal in the tree, or the start is one), EXHAUSTED (done, no goal; also a start whose actions all have probability
      0), UNSOLVABLE (the start has no successor), OUT_OF_STATES (a state's successors did not fit ``max_edges``: the
      result of the simulations done; :meth:`check` warns), FAILED (:meth:`check`), RUNNING (a result of fewer simulations)."""

    RUNNING = BatchSearchResult.RUNNING
    SOLVED = BatchSearchResult.SOLVED
    EXHAUSTED = BatchSearchResult.EXHAUSTED
    OUT_OF_STATES = BatchSearchResult.OUT_OF_STATES
    FAILED = BatchSearchResult.FAILED
    UNSOLVABLE = BatchSearchResult.UNSOLVABLE

    def __init__(self, engine: _Engine, fields: dict) -> None:
        self._engine, self._generation = engine, engine._generation
        self._reason = fields.pop("reason")
        for name, value in fields.items():
            setattr(self, name, value)

    def __len__(self) -> int:
        return len(self.status)

    def __repr__(self) -> str:
        counts = {name: int((self.status == getattr(self, name)).sum())
                  for name in ("RUNNING", "SOLVED", "EXHAUSTED", "OUT_OF_STATES", "FAILED", "UNSOLVABLE")}
        shown = ", ".join(f"{name.lower()}={n}" for name, n in counts.items() if n)
        return f"TreeSearchResult({len(self)} searches: {shown})"

    def check(self) -> None:
        """ValueError for the first search with status ``FAILED``, saying why; OverflowError if a numeric value of a
        successor was not an int32. A RuntimeWarning if searches are ``OUT_OF_STATES``: they did fewer simulations than
        asked, and their policy rests on those alone."""
        short = np.flatnonzero(self.status == self.OUT_OF_STATES)
        if len(short):
            warnings.warn(f"mymyr: TreeSearch: {len(short)} of {len(self)} searches ran out of "
                          f"max_edges={self._engine.max_edges} after as few as {int(self.simulations[short].min())} of "
                          f"{self._engine.simulations} simulations; pass a larger max_edges=",
                          RuntimeWarning, stacklevel=2)
        failed = np.flatnonzero(self.status == self.FAILED)
        if not len(failed):
            return
        i, engine = int(failed[0]), self._engine
        reason = int(self._reason[i])
        if reason == _NOT_INT32:
            raise OverflowError(_NOT_INT32_MESSAGE)
        why = {
            _VALUE: "the function returned a logit of NaN or +inf, or a value that is not finite",
            _SUCCESSORS: f"a state has more than successors={engine.successors} successors; pass a larger successors=",
            _NEGATIVE_COST: ('an action has a negative cost, which makes its reward positive and a loop pay, so '
                             'actions back to a state of the path cannot be masked; use revisits="keep" or '
                             'cost_weight=0'),
            _EDGES: (f"the start has more successors than max_edges={engine.max_edges}; pass a larger max_edges="),
            _INCONSISTENT: ("the search's arrays hold no tree: they were written from outside, or a step did not wait "
                            "for the reset on another stream (torch.cuda.Stream.wait_stream)"),
        }[reason]
        raise _error(f"search {i}: {why}")

    def paths(self, max_length: int) -> BatchPaths:
        """The actions to the first goal of each search's tree as arrays of ``max_length`` steps
        (:class:`mymyr.rl.BatchPaths`), for ``BatchedEnv.step_path``. A search without a goal has length 0."""
        if self._generation != self._engine._generation:
            raise _error("paths reads the search's trees, which a later reset has replaced; call it before")
        return self._engine._paths(self.goal_node, _number(max_length, "max_length", 0))


class TreeSearch:
    """B Monte Carlo tree searches over the instances of a table, run together with one function for their policy and
    values: Gumbel MuZero (Danihelka, Guez, Schrittwieser, Silver, "Policy improvement by planning with Gumbel", ICLR
    2022) with the planning task itself as the model::

        search = mymyr.rl.TreeSearch(table, searches=1024, simulations=32, observation=encoder)
        result = search.run(fn, task_ids=ids, states=states, seed=0, draws=draws)
        action, target = result.action, result.policy      # the move, and the policy to learn

    At the start, ``considered`` actions are drawn without replacement by Gumbel noise plus logits and get the
    ``simulations`` by sequential halving; below it each node takes the action whose visits lag behind its improved
    policy the most (equation 14). A simulation ends at a new state, which the function values, or at a goal, a dead end
    or a node without an action of nonzero probability.

    ``fn(batch)`` gets an :class:`mymyr.rl.SearchBatch`, as :class:`mymyr.rl.BatchSearch` with ``scores="policy"``
    gives it, of one state per search at most, and returns ``(logits, value)``: float32 [M], a score per action row of
    ``batch.actions``, of any scale, -inf for an action of probability 0 (``batch.scores_of_targets`` maps the targets
    of an observation to rows), and float32 [P], the expected discounted return from each state.

    The reward of an action is ``step_reward``, plus ``goal_reward`` into a goal (which ends the path), plus
    ``dead_end_reward`` into a state without successors (which ends it too), minus ``cost_weight`` times the action's
    cost, as the environments give them; returns are discounted by ``gamma``. ``revisits="mask"`` (default) gives an
    action back to a state of the path probability 0, which needs ``step_reward <= 0`` and, with a ``cost_weight``, no
    action whose negative cost makes its reward positive (that fails the search); ``"keep"`` searches such states as new
    ones. ``visit_offset`` and ``value_scale`` scale the values against the logits as in
    :func:`mymyr.rl.segment_improve`. ``max_depth`` bounds the depth that is searched.

    ``table``: a ``TaskTable``, a ``TaskSuite`` or a ``Task``; ``searches``: B. ``observation`` and
    ``obs_capacities`` as for :class:`mymyr.rl.BatchSearch`. ``max_edges`` is the most successors that the expanded
    states of one search have in all. A search never runs out of them with ``max_edges >= (simulations + 1) * A``, A the
    most successors of a state; the default is that for the A of the widest initial state of the table (and at least
    max(16 * (simulations + 1), 1024)), so check ``status`` where later states are wider. ``successors`` (default max(16 *
    searches, 65536)) the most successor rows of one step, shared by the searches: what does not fit waits for the next
    step. All arrays are allocated here (:attr:`nbytes`). ``result_rows`` is the number of rows of ``policy``,
    ``visits`` and ``q`` of the results of :class:`mymyr.rl.torch.TreeSearch` and :class:`mymyr.rl.jax.TreeSearch`,
    which wait for nothing to learn it; the
    results here have exactly ``offsets[-1]`` rows. ``pool`` (a ``rl.ThreadPool``) runs the searches of a step in
    parallel. An object is used from one thread at a time."""

    _engine_class = _Engine

    def __init__(self, table: Any, *, searches: int = 1024, simulations: int = 32, considered: int = 16,
                 gamma: float = 0.99, step_reward: float = 0.0, goal_reward: float = 1.0,
                 dead_end_reward: float = 0.0, cost_weight: float = 0.0, revisits: str = "mask",
                 visit_offset: float = 50.0, value_scale: float = 0.1, max_depth: Optional[int] = None,
                 observation: Any = None, obs_capacities: Any = None, max_edges: Optional[int] = None,
                 successors: Optional[int] = None, result_rows: Optional[int] = None,
                 pool: Optional[ThreadPool] = None) -> None:
        self._engine = self._engine_class(
            table, searches=searches, simulations=simulations, considered=considered, gamma=gamma,
            step_reward=step_reward, goal_reward=goal_reward, dead_end_reward=dead_end_reward,
            cost_weight=cost_weight, revisits=revisits, visit_offset=visit_offset, value_scale=value_scale,
            max_depth=max_depth, observation=observation, obs_capacities=obs_capacities, max_edges=max_edges,
            successors=successors, result_rows=result_rows, pool=pool)

    table = property(lambda self: self._engine.table)
    searches = property(lambda self: self._engine.searches, doc="B.")
    simulations = property(lambda self: self._engine.simulations, doc="The leaves of a search after its start.")
    considered = property(lambda self: self._engine.considered)
    gamma = property(lambda self: self._engine.gamma)
    step_reward = property(lambda self: self._engine.step_reward)
    goal_reward = property(lambda self: self._engine.goal_reward)
    dead_end_reward = property(lambda self: self._engine.dead_end_reward)
    cost_weight = property(lambda self: self._engine.cost_weight)
    revisits = property(lambda self: self._engine.revisits)
    visit_offset = property(lambda self: self._engine.visit_offset)
    value_scale = property(lambda self: self._engine.value_scale)
    max_depth = property(lambda self: self._engine.max_depth)
    max_edges = property(lambda self: self._engine.max_edges, doc="The most successors of the nodes of one search.")
    successors = property(lambda self: self._engine.successors, doc="The most successor rows of one step.")
    nbytes = property(lambda self: self._engine.nbytes, doc="The bytes of the arrays of the searches and their steps.")
    running = property(lambda self: self._engine.running, doc="The number of searches that run.")

    @property
    def obs_capacities(self) -> Any:
        """The capacities of the observations, as :attr:`mymyr.rl.BatchSearch.obs_capacities`."""
        return self._engine.obs_capacities

    @obs_capacities.setter
    def obs_capacities(self, given: Any) -> None:
        self._engine.obs_capacities = given

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(searches={self.searches}, simulations={self.simulations}, "
                f"considered={self.considered}, revisits={self.revisits!r}, max_edges={self.max_edges})")

    def reset(self, task_ids: Any = None, states: Any = None, goals: Any = None, *, seed: Any = 0,
              env_ids: Any = None, draws: Any = None, noise: bool = True) -> None:
        """Starts the B searches: search i on instance ``task_ids[i]`` (int [B]; None for a table of one instance), from
        ``states[i]`` (state rows [B, W] or B States; default: the initial states), to the goal masks
        ``(goals[0][i], goals[1][i])`` (default: the instances' goals, derived ones included).

        The noise of search i is a function of ``seed`` (an int), ``env_ids[i]`` (int [B]; default i) and ``draws[i]``
        (int [B]; default 0) and of the action, as :func:`mymyr.rl.segment_sample` names them: in a loop over
        environments pass their seed, env ids and draw counters. ``noise=False`` searches without noise."""
        engine = self._engine
        try:
            seed = int(seed.__index__())
        except AttributeError:
            raise TypeError(f"mymyr: TreeSearch: seed must be an int, not {type(seed).__name__}") from None
        noise = _flag(noise)
        with engine._exclusive():
            given = engine._draw_inputs(env_ids, draws)
            engine._reset(task_ids, states, goals)
            engine._set_draws(seed & 0xFFFFFFFFFFFFFFFF, given, noise)

    def step(self, fn: Callable[[SearchBatch], Any]) -> None:
        """One step of every running search: at most one simulation each, and ``fn(batch)`` once per domain of a suite
        for the states that a step expands (not at all without one). ValueError when an observation does not fit
        ``obs_capacities``: the searches go on once larger capacities are set."""
        self._engine.step(fn)

    def run(self, fn: Callable[[SearchBatch], Any], task_ids: Any = None, states: Any = None, goals: Any = None, *,
            seed: Any = 0, env_ids: Any = None, draws: Any = None, noise: bool = True,
            check_every: int = 8) -> TreeSearchResult:
        """:meth:`reset`, then :meth:`step` until no search runs (``simulations + 1`` steps, more if searches wait for
        room in ``successors``), then :meth:`result`. ``check_every`` is how often a loop on a device reads whether
        searches still run after those steps; here every step knows it."""
        _number(check_every, "check_every", 1)
        self.reset(task_ids, states, goals, seed=seed, env_ids=env_ids, draws=draws, noise=noise)
        while self.running:
            self.step(fn)
        return self.result()

    def result(self) -> TreeSearchResult:
        """The results so far (searches that still run have status RUNNING and the policy of their simulations)."""
        engine = self._engine
        with engine._exclusive():
            engine._started()
            arrays, places = engine._search_arrays, engine._places
            B, L = engine.searches, arrays["binding"].shape[2]
            control = arrays["control"][places]
            counts = arrays["num_edges"][:, 0]  # in the order of the arrays
            offsets = np.zeros(B + 1, np.int64)
            np.cumsum(counts[places], out=offsets[1:])
            M = int(offsets[-1])
            if M > _MOST:
                raise _error(f"the starts have {M} successors in all, more than int32 offsets hold")
            begin = offsets[:-1][engine._order].copy()  # where the search of each place writes
            action, schema = np.zeros(B, np.int32), np.zeros(B, np.int32)
            binding = np.zeros((B, L), np.int32)
            value, raw = np.zeros(B, np.float32), np.zeros(B, np.float32)
            policy, visits, q = np.zeros(M, np.float32), np.zeros(M, np.int32), np.zeros(M, np.float32)
            for part in engine._parts:
                block = slice(part.begin, part.end)
                engine._engine.tree_result(part.arrays, begin[block], action[block], schema[block], binding[block],
                                           value[block], raw[block], policy, visits, q)
            goal = control[:, _GOAL_NODE].view(np.int32)
            status = control[:, _STATUS].astype(np.uint8)
            return TreeSearchResult(engine, {
                "action": action[places], "schema": schema[places], "binding": binding[places],
                "value": value[places], "raw_value": raw[places], "offsets": offsets.astype(np.int32),
                "policy": policy, "visits": visits, "q": q, "truncated": np.zeros(B, bool),
                "goal_node": np.where(status == TreeSearchResult.FAILED, -1, goal).astype(np.int32),
                "simulations": control[:, _SIMULATIONS].astype(np.int32), "status": status,
                "reason": control[:, _REASON].copy(),
            })
