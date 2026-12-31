"""Searches of a batch with a caller's function: :class:`BatchSearch` (use it through :mod:`mymyr.rl`)."""

import contextlib
import math
import operator
import threading
import types
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple, Optional

import numpy as np

from mymyr._core import Action, _rl_search
from mymyr._core._rl import TaskSuite, ThreadPool
from mymyr.rl._actions import ActionRows
from mymyr.rl._evaluate import _checked_encoders

__all__ = ["BatchPaths", "BatchSearch", "BatchSearchResult", "SearchBatch"]

_ALGORITHMS = ("beam", "gbfs", "astar")
_SCORES = ("state", "action", "policy")
_MOST = 2**31 - 1
_PARENTS = 65536  # the default parents of one step are at most these, and so are the default evaluations
_SUCCESSORS_PER_PARENT = 16
_LEAST_SUCCESSORS = 65536  # the default successor rows of one step are at least these
# the control words of a search and of a set of searches (rl::batch_search::Control, BatchControl)
_STATUS, _NODES, _EXPANDED, _GENERATED, _EVALUATIONS, _REOPENED, _GOAL_NODE, _REASON = 0, 1, 5, 6, 7, 8, 9, 15
_HALTED, _RUNNING = 0, 1
# why a search failed (rl::batch_search::Failure)
_VALUE, _SUCCESSORS, _TABLE, _NEGATIVE_COST = 1, 2, 3, 4
_NOT_INT32 = 6  # a numeric value of a successor, found by a step on a device
# the exact calls' OverflowError of that value (rl.expand, a waiting step)
_NOT_INT32_MESSAGE = "mymyr: a numeric value is not an int32; build the task with 64-bit float numeric storage"


def _error(message: str) -> ValueError:
    return ValueError(f"mymyr: BatchSearch: {message}")


def _whole(value: Any, name: str, least: int, most: int = _MOST, of: str = "BatchSearch") -> int:
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"mymyr: {of}: {name} must be an int, not {type(value).__name__}") from None
    if not least <= number <= most:
        raise ValueError(f"mymyr: {of}: {name} must be in [{least}, {most}], not {number}")
    return number


def _readonly(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view


class _WithSuccessors(NamedTuple):
    """The rows of a step's expansion with their successor states, for an encoder that reads those."""

    parent: np.ndarray
    schema: np.ndarray
    binding: np.ndarray
    offsets: np.ndarray
    succ: np.ndarray
    index: None = None  # every row of the expansion is kept (without the field, `index` is the method of tuples)


class SearchBatch(NamedTuple):
    """What the function of a :class:`BatchSearch` sees: the rows to value in one step. The arrays have the same shapes
    on every call and are read-only views of the search's memory, which the next call overwrites: copy what is kept.
    With :class:`mymyr.rl.torch.BatchSearch` they are torch tensors on its device (``states`` int64, the words' bits),
    also views of the search's memory: read them only.

    With ``scores="state"`` the rows are the E states that wait for a value: ``obs`` is their encoding (None without an
    ``observation``), ``states`` the state words [E, W], ``task_ids`` their instances (int32 [E]) and ``actions`` None;
    the function returns float32 [E], the heuristic value of each state. With ``"action"`` and ``"policy"`` the rows are
    the P parents that the step expands: ``obs`` is their encoding with their actions, ``states`` [P, W], ``task_ids``
    [P] and ``actions`` the expansion (:class:`mymyr.rl.ActionRows` with M rows, ``offsets`` [P + 1]: the actions of
    parent i are the rows ``[offsets[i], offsets[i + 1])``); the function returns float32 [M], one value per row.

    Only the first ``count[0]`` rows (int32 [1]) are live. The others hold the initial state of an instance, with no
    action rows, so that every encoder takes them; what the function returns for them is ignored.

    ``goals`` is None, or the masks ``(goal_pos, goal_neg)`` of each row when the search was given goals (what
    :class:`mymyr.rl.RowHeuristic` takes as ``goals=``). Over a suite the function is called for one domain at a time:
    ``domain`` names it, and ``states``, ``task_ids``, ``goals`` and ``actions`` are those of its table,
    ``suite.tables[domain]``. ``scores`` is the search's."""

    obs: Any
    states: np.ndarray
    task_ids: np.ndarray
    count: np.ndarray
    actions: Optional[ActionRows] = None
    goals: Optional[tuple] = None
    domain: int = 0
    scores: str = "state"

    def scores_of_targets(self, values: Any) -> np.ndarray:
        """float32 [M], the value of each row of ``actions``, from ``values`` [T] (or [T, 1]), one per target slot of
        ``obs``: an encoder with ``targets=("action",)`` and the policy head over its targets give such values. A row
        without a target gets ``inf`` (``-inf`` for a policy); such a row repeats an action of the same parent, so its
        successor repeats one of an earlier row and its value is never read."""
        from mymyr import encoding

        if self.actions is None or self.obs is None:
            raise _error("scores_of_targets takes the values of the targets of an observation with actions: it needs "
                         "scores='action' or 'policy' and an observation")
        if not isinstance(self.states, np.ndarray):
            from mymyr.rl.torch._search import scores_of_targets

            return scores_of_targets(self, values)
        rows = np.asarray(encoding.action_rows(self.obs, self.actions)).reshape(-1)
        values = np.asarray(values)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.shape != rows.shape:
            raise _error(f"scores_of_targets takes one value per target slot, [{len(rows)}], not {list(values.shape)}")
        out = np.full(len(self.actions.schema), -np.inf if self.scores == "policy" else np.inf, np.float32)
        named = (rows >= 0) & (rows < len(out))
        out[rows[named]] = values[named]
        return out


class BatchPaths(NamedTuple):
    """The actions to the goal of each search as arrays (:meth:`BatchSearchResult.paths`): ``schema`` int32 [B, T],
    ``binding`` int32 [B, T, L] and ``index`` int32 [B, T] (the action's position among the successors of the state it
    is taken in), -1 past the end, and ``length`` int32 [B], the number of actions of the whole path. A path longer than
    T gives its first T actions. An unsolved search has length 0."""

    schema: np.ndarray
    binding: np.ndarray
    index: np.ndarray
    length: np.ndarray


def _size_names(encoder: Any) -> tuple:
    """The names of the size words that a search on a device keeps of the observations of ``encoder`` (None: no
    observation): those of ``device_sizes`` and, with shared statics, of ``device_static_sizes``."""
    names = ("entities", "tuples", "args", "targets", "history", "overflow")
    if encoder is None or encoder.options["statics"] != "shared":
        return names
    return (*names, "static_instances", "static_tuples", "static_args")


class BatchSearchResult:
    """The results of a :class:`BatchSearch`, search by search in the order of ``task_ids``: NumPy arrays [B].

    ``status`` is uint8: ``RUNNING`` (0) while a search runs, else ``1 + status`` of :class:`mymyr.search.Status`, with
    the named constants below. ``cost`` (float64) is the cost of the plan as :mod:`mymyr.search` reports it, 0 without
    one. ``expanded``, ``generated``, ``evaluations`` (the states or parents that the function valued), ``reopened`` and
    ``states`` (stored states, the start included) are int32, ``goal_node`` the node of the goal in its search's tree
    (int32, -1 unless solved)."""

    RUNNING = 0
    SOLVED = 1
    EXHAUSTED = 2
    OUT_OF_STATES = 3
    OUT_OF_TIME = 4
    CANCELLED = 5
    FAILED = 6
    UNSOLVABLE = 7
    OUT_OF_MEMORY = 8

    def __init__(self, search: "BatchSearch", status: np.ndarray, cost: np.ndarray, expanded: np.ndarray,
                 generated: np.ndarray, evaluations: np.ndarray, reopened: np.ndarray, states: np.ndarray,
                 goal_node: np.ndarray, reason: np.ndarray) -> None:
        self._search, self._generation = search, search._generation
        self.status, self.cost = status, cost
        self.expanded, self.generated, self.evaluations, self.reopened = expanded, generated, evaluations, reopened
        self.states, self.goal_node = states, goal_node
        self._reason = reason

    def __len__(self) -> int:
        return len(self.status)

    def __repr__(self) -> str:
        counts = {name: int((self.status == getattr(self, name)).sum())
                  for name in ("RUNNING", "SOLVED", "EXHAUSTED", "OUT_OF_STATES", "FAILED", "UNSOLVABLE")}
        shown = ", ".join(f"{name.lower()}={n}" for name, n in counts.items() if n)
        return f"BatchSearchResult({len(self)} searches: {shown})"

    def _current(self, what: str) -> None:
        if self._generation != self._search._generation:
            raise _error(f"{what} reads the search's trees, which a later reset has replaced; call it before")

    def check(self) -> None:
        """ValueError for the first search with status ``FAILED``, saying why; OverflowError if a numeric value of a
        successor was not an int32 (on the CPU and on a waiting step, the step itself raises it)."""
        failed = np.flatnonzero(self.status == self.FAILED)
        if not len(failed):
            return
        i, search = int(failed[0]), self._search
        if int(self._reason[i]) == _NOT_INT32:
            raise OverflowError(_NOT_INT32_MESSAGE)
        why = {
            _VALUE: ("the function returned NaN or a value above 1e-5 (policy scores are log-probabilities)"
                     if search.scores == "policy" else "the function returned NaN or a negative value"),
            _SUCCESSORS: f"a state has more than successors={search.successors} successors; pass a larger successors=",
            _TABLE: (f"a state has more successors than the table of a search of max_states={search.max_states} has "
                     "room for; pass a larger max_states="),
            _NEGATIVE_COST: "an action has a negative cost, which A* does not take",
        }[int(self._reason[i])]
        raise _error(f"search {i}: {why}")

    def plans(self) -> list[list[Action]]:
        """The plan of every search as a list of actions, empty where the search did not solve its instance (and where
        the start is a goal). Beam search and GBFS report each step as the cheapest action between its two states, as
        :mod:`mymyr.search` does; with a policy, as the cheapest one of nonzero probability."""
        self._current("plans")
        return self._search._plans(self.status)

    def paths(self, max_length: int) -> BatchPaths:
        """The actions to the goals as arrays of ``max_length`` steps (:class:`BatchPaths`), for ``BatchedEnv``: the
        actions that the search took, where :meth:`plans` of a beam search or GBFS may name a cheaper action between the
        same two states."""
        self._current("paths")
        return self._search._paths(self.goal_node, _whole(max_length, "max_length", 0))


class _Part:
    """The searches of one domain: a block of the search arrays and the arrays of their steps."""

    def __init__(self, domain: int, table: Any, encoder: Any) -> None:
        self.domain, self.table, self.encoder = domain, table, encoder
        self.pad = 0  # the instance of the suite whose initial state fills the unused rows of a batch
        self.capacities: Optional[dict] = None
        self.reads_after = False  # the encoder reads successor states, which ActionRows does not carry
        self.begin = self.end = 0  # its searches in the arrays
        self.set_arrays: dict[str, np.ndarray] = {}
        self.arrays: Any = None
        self.halted: Optional[str] = None


class BatchSearch:
    """B independent searches over the instances of a table, run together with one function for their values::

        search = mymyr.rl.BatchSearch(table, "beam", searches=1024, width=64, max_states=32768, observation=encoder)
        result = search.run(lambda batch: model(batch.obs), task_ids=ids)
        plans = result.plans()

    ``table``: a ``TaskTable``, a ``TaskSuite`` or a ``Task``. ``algorithm``: ``"beam"``, ``"gbfs"`` or ``"astar"``.
    ``searches``: B. ``width``: the beam width of a beam search, the ``expansion_batch`` of GBFS and A* (1 to 1024).
    ``max_states``: the states that one search stores, the start included. ``weight`` (at least 1) and ``reopen`` are
    those of A*; ``max_expanded`` bounds the expansions of each search and ``max_depth`` (beam search and GBFS) the
    depth of the expanded states. ``costs``: ``"auto"`` (default) and ``"real"`` take the task's action costs,
    ``"unit"`` counts actions; negative action costs and costs that depend on the state are refused, except with
    ``"unit"``.

    ``scores`` says what the function returns (:class:`SearchBatch`):

    * ``"state"`` (default): the heuristic value of each new state, as an evaluator of :mod:`mymyr.search` gives it
      (smaller is better, ``inf`` is a dead end). A search then returns the status, plan, cost and counts of
      ``search.beam(beam_width=width)``, ``search.gbfs(lazy=False, expansion_batch=width)`` or
      ``search.astar(lazy=False, weight=weight, expansion_batch=width, reopen=reopen)`` with ``max_states``.
    * ``"action"``: one value per successor of each expanded state, taken as the heuristic value of the state it leads
      to; a state keeps the value of the action that reached it first. One call values a whole expansion.
    * ``"policy"``: one log-probability per successor (at most 0; values up to 1e-5 count as 0). The search minimizes
      the sum of ``-log p`` along a path: beam search keeps the ``width`` most probable paths, ``"gbfs"`` expands the
      most probable open state first. Action costs are only added up for ``result.cost``. A* needs a cost-to-go and is
      refused. A value of ``-inf`` masks an action: an action of probability 0 is never taken. A state that only such
      actions lead to is not reached, a goal included; it is not stored, and a later action of nonzero probability
      reaches it as a new state. No plan contains such an action.

    A NaN or negative value ends the search that got it with status ``FAILED`` (:meth:`BatchSearchResult.check`). With
    ``scores="state"`` the states of a round are valued once all its parents are expanded, as :mod:`mymyr.search` does:
    nothing is asked, and no value can fail a search, in a round that ends with a goal of beam search, a full store or
    ``max_expanded``, and GBFS values only the states that it generated before its goal. With state and action values a
    goal of beam search and GBFS counts as reached whatever the value of the action that leads to it, ``inf`` included,
    while other states that such an action reaches are not expanded.

    With ``max_expanded``, A* keeps up to ``max_states`` open-list entries that a cheaper path replaced, which count
    against the budget as in ``search.astar``; beyond that it gives up those of the largest g, and can then go on where
    ``search.astar`` ends with ``OUT_OF_STATES``.

    ``observation``: an encoder of the table (a ``FlatRelationEncoder``; over a suite a sequence of one per domain, or a
    ``SuiteEncoder``) for ``batch.obs``; ``scores="action"`` and ``"policy"`` need one that reads actions, or none.
    ``obs_capacities`` (default ``encoder.capacity_bounds`` for the rows of a batch) fixes the shapes of its arrays.

    A step expands at most ``parents`` states (default min(searches * width, 65536)) and ``successors`` successor rows
    (default max(16 * parents, 65536)) and values at most ``evaluations`` states (default min(16 * parents, 65536)); a
    search whose state has more than ``successors`` successors fails. These capacities and the number and order of the
    searches change how many steps a search takes and nothing about its result, ``evaluations`` included, for a function
    that gives a row the same value in every batch. ``pool`` (a ``rl.ThreadPool``) runs the searches of a step in
    parallel. An object is used from one thread at a time."""

    _error = staticmethod(_error)  # the ValueError of this class
    _values_actions = property(lambda self: f"scores={self.scores!r}")  # what needs an encoder of actions

    def __init__(self, table: Any, algorithm: str, *, searches: int = 1024, width: int = 64, max_states: int = 32768,
                 scores: str = "state", weight: float = 1.0, reopen: bool = True, max_expanded: Optional[int] = None,
                 max_depth: Optional[int] = None, costs: str = "auto", observation: Any = None,
                 obs_capacities: Any = None, parents: Optional[int] = None, successors: Optional[int] = None,
                 evaluations: Optional[int] = None, pool: Optional[ThreadPool] = None) -> None:
        from mymyr import rl

        if algorithm not in _ALGORITHMS:
            raise _error(f"algorithm must be 'beam', 'gbfs' or 'astar', not {algorithm!r}")
        if scores not in _SCORES:
            raise _error(f"scores must be 'state', 'action' or 'policy', not {scores!r}")
        if costs not in ("auto", "unit", "real"):
            raise _error(f"costs must be 'auto', 'unit' or 'real', not {costs!r}")
        if algorithm == "astar" and scores == "policy":
            raise _error("a policy gives no cost-to-go; use \"gbfs\", or \"beam\", or scores=\"action\"")
        searches = _whole(searches, "searches", 1)
        width = _whole(width, "width", 1, 1024)
        max_states = _whole(max_states, "max_states", 1)
        if searches * max_states > _MOST:
            raise _error(f"searches * max_states must be at most 2**31 - 1, not {searches * max_states}")
        weight = float(weight)
        if not (math.isfinite(weight) and weight >= 1):
            raise _error(f"weight must be finite and at least 1, not {weight}")
        if algorithm != "astar" and (weight != 1 or not reopen):
            raise _error("weight and reopen apply to \"astar\" only")
        if max_depth is not None:
            if algorithm == "astar":
                raise _error("max_depth applies to \"beam\" and \"gbfs\" only; use max_expanded or max_states")
            max_depth = _whole(max_depth, "max_depth", 0)
        if max_expanded is not None:
            max_expanded = _whole(max_expanded, "max_expanded", 0, 2**63 - 1)
        if not isinstance(table, (rl.TaskSuite, rl.TaskTable)):
            table = rl.as_table(table)
        options = (weight, bool(reopen), max_expanded, max_depth, costs == "unit", True, True)
        if parents is None:
            parents = self._fit_parents(table, algorithm, scores, searches, width, max_states,
                                        min(searches * width, _PARENTS), options)
        else:
            parents = _whole(parents, "parents", 1)
        most_values = min(_SUCCESSORS_PER_PARENT * parents, _PARENTS)
        successors = (min(max(_SUCCESSORS_PER_PARENT * parents, _LEAST_SUCCESSORS), _MOST) if successors is None
                      else _whole(successors, "successors", 1))
        if scores == "state":
            evaluations = (min(most_values, successors) if evaluations is None
                           else _whole(evaluations, "evaluations", 1))
        elif evaluations is not None:
            raise _error("evaluations applies to scores='state' only; a step of action or policy scores values the "
                         "successors of its parents")
        else:
            evaluations = parents

        self.table = table
        self.algorithm, self.scores, self.searches, self.width, self.max_states = (algorithm, scores, searches, width,
                                                                                  max_states)
        self.parents, self.successors, self.evaluations = parents, successors, evaluations
        self._rows = evaluations if scores == "state" else parents  # the rows of a batch
        arguments = (table, algorithm, scores, searches, width, max_states, parents, successors, evaluations,
                     *options)
        self._setup(arguments, pool, observation, obs_capacities)

    def _setup(self, arguments: tuple, pool: Any, observation: Any, obs_capacities: Any) -> None:
        """The engine, its arrays and the domains' parts, from checked options (the arguments of the engine)."""
        table = arguments[0]
        self._make_engine(arguments, pool)
        self._domains = self._domain_parts(table, observation)
        self._default_capacities(obs_capacities)
        self._allocate()
        self._parts: list[_Part] = []  # the domains that the current searches have instances of
        self._order = np.arange(self.searches)  # the search of each place in the arrays
        self._places = np.arange(self.searches)  # and the place of each search
        self._has_goals = False
        self._generation = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------------------------------ the arrays
    # What a class over other arrays (mymyr.rl.torch.BatchSearch) replaces.

    def _fit_parents(self, table: Any, algorithm: str, scores: str, searches: int, width: int, max_states: int,
                     parents: int, options: tuple) -> int:
        """The default parents of a step, at most ``parents``."""
        return parents

    def _make_engine(self, arguments: tuple, pool: Any) -> None:
        self._engine = _rl_search.BatchSearch(*arguments, pool)

    def _allocate(self) -> None:
        layout = self._engine.layout()
        self._search_arrays = {name: np.zeros(shape, dtype)
                               for name, dtype, shape, scope in layout if scope == "search"}
        self._scratch = {name: np.zeros(shape, dtype) for name, dtype, shape, scope in layout if scope == "scratch"}
        for part in self._domains:
            part.set_arrays = {name: np.zeros(shape, dtype) for name, dtype, shape, scope in layout if scope == "set"}

    def _bind(self, part: _Part, order: np.ndarray) -> Any:
        """The engine's arrays of a domain whose searches are order[part.begin:part.end]."""
        arrays = {name: a[part.begin:part.end] for name, a in self._search_arrays.items()}
        arrays.update(part.set_arrays)
        arrays.update(self._scratch)
        return self._engine.arrays(arrays, part.end - part.begin, part.pad)

    def _init(self, part: _Part, arrays: Any, ids: np.ndarray, states: Any, goals: Optional[tuple]) -> None:
        self._engine.init(arrays, ids, states, goals)

    def _resume(self, part: _Part) -> None:
        """Lets the searches of a domain whose observation did not fit go on."""
        part.halted = None
        part.set_arrays["batch_control"][_HALTED] = 0

    # ------------------------------------------------------------------------------------------ construction

    def _domain_parts(self, table: Any, observation: Any) -> list[_Part]:
        suite = isinstance(table, TaskSuite)
        tables = list(table.tables) if suite else [table]
        encoders: list = [None] * len(tables)
        if observation is not None:
            if isinstance(observation, (list, tuple)):
                observation = types.SimpleNamespace(encoders=list(observation))
            encoders = _checked_encoders(table, observation, False)
        parts = [_Part(d, t, e) for d, (t, e) in enumerate(zip(tables, encoders, strict=True))]
        for part in parts:
            if suite:
                part.pad = int(np.flatnonzero(np.asarray(table.domain_of) == part.domain)[0])
            encoder = part.encoder
            if encoder is None:
                continue
            signature = encoder.signature
            if signature["inputs"]:
                raise self._error("the encoder takes inputs beside the states, which a search does not have; use an encoder "
                             "of the states, their goals and their actions")
            if encoder.reads_previous:
                raise self._error("the encoder reads the state before each state, which a search does not give")
            if self.scores != "state":
                if not encoder.reads_actions:
                    raise self._error(f"{self._values_actions} values actions, so the observation needs an encoder "
                                      "that reads them (include_actions=True)")
                part.reads_after = any(o["name"] == "action_succ" for o in signature["operands"])
        return parts

    def _default_capacities(self, given: Any) -> None:
        parts = self._domains
        if given is not None and self._domains[0].encoder is None:
            raise self._error("obs_capacities needs an observation")
        if given is None:
            given = [None] * len(parts)
        elif isinstance(given, Mapping):
            given = [given]
        if len(given) != len(parts):
            raise self._error(f"obs_capacities needs one dict per domain, {len(parts)}, not {len(given)}")
        for part, own in zip(parts, given, strict=True):
            if part.encoder is None:
                continue
            if own is None:
                options = {"actions": True} if self.scores != "state" else {}
                own = part.encoder.capacity_bounds(part.table, self._rows, **options)
            own = dict(own)
            if own.setdefault("graphs", self._rows) < self._rows:
                raise self._error(f"obs_capacities['graphs'] must be at least the {self._rows} rows of a batch, not "
                                  f"{own['graphs']}")
            part.capacities = own

    @property
    def obs_capacities(self) -> Any:
        """The capacities of the observations: a dict, over a suite of several domains a tuple of one per domain, or
        None without an observation. Setting them (larger, after an observation did not fit) lets the searches go on
        where they stopped."""
        if self._domains[0].encoder is None:
            return None
        out = tuple(dict(p.capacities) for p in self._domains)
        return out[0] if len(out) == 1 else out

    @obs_capacities.setter
    def obs_capacities(self, given: Any) -> None:
        with self._exclusive():
            self._default_capacities(given)
            for part in self._domains:
                self._resume(part)

    @property
    def nbytes(self) -> int:
        """The bytes of the arrays of the searches and of their steps, which the constructor allocates."""
        arrays = [*self._search_arrays.values(), *self._scratch.values()]
        for part in self._domains:
            arrays += part.set_arrays.values()
        return sum(a.nbytes for a in arrays)

    @contextlib.contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise self._error("the object is in use (by another thread, or by the function of a step)")
        try:
            yield
        finally:
            self._lock.release()

    def reset(self, task_ids: Any = None, states: Any = None, goals: Any = None) -> None:
        """Starts the B searches: search i on instance ``task_ids[i]`` (int [B]; None for a table of one instance), from
        ``states[i]`` (state rows [B, W] or B States; default: the initial states), to the goal masks
        ``(goals[0][i], goals[1][i])`` (default: the instances' goals, derived ones included)."""
        with self._exclusive():
            self._reset(task_ids, states, goals)

    def _reset(self, task_ids: Any, states: Any, goals: Any) -> None:
        B = self.searches
        if task_ids is None:
            if len(self.table) != 1:
                raise self._error(f"a table of {len(self.table)} instances needs task_ids, one per search")
            ids = np.zeros(B, np.int32)
        else:
            ids = np.asarray(task_ids)
            if ids.shape != (B,) or ids.dtype.kind not in "iu":
                raise self._error(f"task_ids must be integers [{B}], one per search, not {ids.dtype} "
                                  f"{list(ids.shape)}")
            bad = np.flatnonzero((ids < 0) | (ids >= len(self.table)))
            if len(bad):
                raise self._error(f"task id {int(ids[bad[0]])} of search {int(bad[0])} is outside the table's "
                                  f"{len(self.table)} instances")
            ids = ids.astype(np.int32)
        if states is not None:
            if not isinstance(states, (list, tuple)):
                states = np.asarray(states)
            if len(states) != B:
                raise self._error(f"states must have one row per search, {B}, not {len(states)}")
            if isinstance(states, np.ndarray) and states.dtype != object and states.ndim != 2:
                raise self._error(f"states must be [{B}, words], not {list(states.shape)}")
        if goals is not None:
            if not isinstance(goals, (list, tuple)) or len(goals) != 2:
                raise self._error("goals must be a pair (goal_pos, goal_neg) of masks over the fluent atoms")
            goals = tuple(np.asarray(g) for g in goals)
            for g in goals:
                if g.ndim != 2 or len(g) != B:
                    raise self._error(f"each goal mask must be [{B}, words], not {list(g.shape)}")

        suite = isinstance(self.table, TaskSuite)
        domain = np.asarray(self.table.domain_of, np.int64)[ids] if suite else np.zeros(B, np.int64)
        order = np.argsort(domain, kind="stable")
        parts, begin = [], 0
        for part in self._domains:
            count = int((domain == part.domain).sum())
            if not count:
                continue
            part.begin, part.end = begin, begin + count
            begin += count
            parts.append(part)
        # the arguments of every domain are prepared before the first search is started
        prepared = []
        for part in parts:
            idx = order[part.begin:part.end]
            own = None
            if states is not None:
                own = ([states[i] for i in idx] if isinstance(states, (list, tuple))
                       else np.ascontiguousarray(states[idx]))
            masks = None if goals is None else tuple(np.ascontiguousarray(g[idx]) for g in goals)
            prepared.append((part, self._bind(part, order), ids[idx], own, masks))

        self._generation += 1
        self._parts = []  # nothing to step unless every part starts
        for part, arrays, own_ids, own_states, masks in prepared:
            self._init(part, arrays, np.ascontiguousarray(own_ids), own_states, masks)
            part.arrays, part.halted = arrays, None
        self._parts, self._order = parts, order
        self._places = np.argsort(order, kind="stable")
        self._has_goals = goals is not None

    def _started(self) -> None:
        if not self._parts:
            raise self._error("no searches were started: call reset or run first")

    @property
    def running(self) -> int:
        """The number of searches that run."""
        return sum(int(p.set_arrays["batch_control"][_RUNNING]) for p in self._parts)

    def step(self, fn: Callable[[SearchBatch], Any]) -> None:
        """One step of every running search: expands states, calls ``fn(batch)`` (once per domain of a suite, not at all
        without rows to value) and takes its values. ValueError when an observation does not fit ``obs_capacities``: the
        step's rows stay, and the searches go on once larger capacities are set."""
        with self._exclusive():
            self._started()
            for part in self._parts:
                if part.halted is None and part.set_arrays["batch_control"][_RUNNING]:
                    self._step_part(part, fn)
            for part in self._parts:
                if part.halted is not None:
                    raise ValueError(part.halted)

    def _step_part(self, part: _Part, fn: Callable[[SearchBatch], Any]) -> None:
        self._engine.advance(part.arrays)
        if not part.set_arrays["count"][0]:
            return
        batch = self._batch(part)
        size = self.evaluations if self.scores == "state" else self.successors
        if batch is None:  # the observation did not fit
            self._engine.supply(part.arrays, np.zeros(size, np.float32), True)
            return
        values = np.asarray(fn(batch))
        if values.shape not in ((size,), (size, 1)) or values.dtype.kind not in "fiu":
            raise _error(f"the function must return numbers [{size}], one per "
                         f"{'state' if self.scores == 'state' else 'successor row'}, not {values.dtype} "
                         f"{list(values.shape)}")
        self._engine.supply(part.arrays, np.array(values.reshape(size), np.float32), False)

    def _domain_rows(self, part: _Part, rows: np.ndarray) -> np.ndarray:
        """The rows [..., R] of the suite's width as rows of the domain's table."""
        suite_words = rows.shape[-1] - self.table.numeric_words
        words, numeric = part.table.words, part.table.numeric_words
        if words == suite_words and numeric == self.table.numeric_words:
            return _readonly(rows)
        return _readonly(np.concatenate([rows[..., :words], rows[..., suite_words:suite_words + numeric]], axis=-1))

    def _batch(self, part: _Part) -> Optional[SearchBatch]:
        """The batch of the part's step; None when its observation did not fit (part.halted says why)."""
        state = self.scores == "state"
        arrays = part.set_arrays if state else self._scratch
        rows = arrays["batch_states" if state else "parent_states"]
        ids = arrays["batch_task_ids" if state else "parent_ids"]
        search = arrays["batch_search" if state else "parent_search"]
        states = self._domain_rows(part, rows)
        if isinstance(self.table, TaskSuite):
            ids = np.asarray(self.table.local_ids, np.int32)[ids]
        ids = _readonly(ids)
        goals = None
        if self._has_goals:
            goals = []
            for name in ("goal_pos", "goal_neg"):
                masks = self._search_arrays[name][part.begin:part.end][np.maximum(search, 0), :part.table.words]
                masks[search < 0] = 0
                goals.append(_readonly(masks))
            goals = tuple(goals)
        actions = None
        if not state:
            actions = ActionRows(_readonly(self._scratch["succ_parent"]), _readonly(self._scratch["succ_schema"]),
                                 _readonly(self._scratch["succ_binding"]), _readonly(self._scratch["offsets"]))
        obs = None
        encoder = part.encoder
        if encoder is not None:
            options: dict[str, Any] = {"capacities": part.capacities}
            if goals is not None and encoder.reads_goals:
                options["goals"] = goals
            if not state:
                # the encoder must not expand the rows itself: rows past the count and parents that wait have no actions
                options["actions"] = (_WithSuccessors(actions.parent, actions.schema, actions.binding, actions.offsets,
                                                      self._domain_rows(part, self._scratch["succ"]))
                                      if part.reads_after else actions)
            obs = encoder.encode(states, ids, **options)
            sizes = obs.sizes
            if sizes["overflow"]:
                part.halted = self._too_small(part, sizes)
                return None
        return SearchBatch(obs, states, ids, _readonly(part.set_arrays["count"]), actions, goals, part.domain,
                           self.scores)

    def _too_small(self, part: _Part, sizes: Mapping[str, Any]) -> str:
        over = [f"{key}={sizes[key]} (obs_capacities has {part.capacities[key]})"
                for key in ("entities", "tuples", "args", "targets", "static_instances", "static_args")
                if isinstance(part.capacities.get(key), int) and sizes[key] > part.capacities[key]]
        what = ", ".join(over) if over else f"more than obs_capacities allows (sizes {dict(sizes)})"
        where = f" of domain {part.domain}" if len(self._domains) > 1 else ""
        return str(self._error(f"an observation{where} needs {what}; set search.obs_capacities to larger ones and call "
                               "step again"))

    def run(self, fn: Callable[[SearchBatch], Any], task_ids: Any = None, states: Any = None, goals: Any = None,
            check_every: int = 8) -> BatchSearchResult:
        """``reset(task_ids, states, goals)``, then ``step(fn)`` until no search runs, then ``result()``.
        ``check_every`` is how often a loop on a device reads whether searches still run; here every step knows it."""
        _whole(check_every, "check_every", 1)
        self.reset(task_ids, states, goals)
        while self.running:
            self.step(fn)
        return self.result()

    def result(self) -> BatchSearchResult:
        """The results so far (searches that still run have status RUNNING)."""
        with self._exclusive():
            self._started()
            control = self._search_arrays["control"]
            status = control[:, _STATUS]
            solved = status == BatchSearchResult.SOLVED
            goal = np.where(solved, control[:, _GOAL_NODE].view(np.int32), -1).astype(np.int32)
            costs = self._search_arrays.get("path_cost", self._search_arrays["g"])
            cost = np.where(solved, costs[np.arange(self.searches), np.maximum(goal, 0)], 0.0)
            places = self._places

            def column(word: int) -> np.ndarray:
                return control[places, word].astype(np.int32)

            return BatchSearchResult(self, status[places].astype(np.uint8), cost[places], column(_EXPANDED),
                                     column(_GENERATED), column(_EVALUATIONS), column(_REOPENED), column(_NODES),
                                     goal[places], control[places, _REASON].copy())

    def _part_of(self, place: int) -> _Part:
        return next(p for p in self._parts if p.begin <= place < p.end)

    def _plans(self, status: np.ndarray) -> list:
        with self._exclusive():
            out: list = []
            for i in range(self.searches):
                if status[i] != BatchSearchResult.SOLVED:
                    out.append([])
                    continue
                place = int(self._places[i])
                part = self._part_of(place)
                out.append(self._engine.plan(part.arrays, place - part.begin))
            return out

    def _paths(self, goal_node: np.ndarray, steps: int) -> BatchPaths:
        with self._exclusive():
            B, L = self.searches, self._search_arrays["binding"].shape[2]
            schema, index = np.zeros((B, steps), np.int32), np.zeros((B, steps), np.int32)
            binding, length = np.zeros((B, steps, L), np.int32), np.zeros(B, np.int32)
            nodes = np.ascontiguousarray(goal_node[self._order], np.int32)
            for part in self._parts:
                block = slice(part.begin, part.end)
                self._engine.paths(part.arrays, nodes[block], schema[block], binding[block], index[block],
                                   length[block], steps)
            places = self._places
            return BatchPaths(schema[places], binding[places], index[places], length[places])
