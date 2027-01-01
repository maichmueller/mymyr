"""Random walks as generated problems: starts and goals for a bank (``starts=``), made by the instances' own moves.

:class:`RandomWalks` walks in NumPy; ``mymyr.rl.torch.RandomWalks`` and ``mymyr.rl.jax.RandomWalks`` are the same walk
on the other backends, bit for bit.
"""

import operator
from typing import Any, Optional

import numpy as np

from mymyr._core._rl import CpuEnvPool, TaskSuite, _random_successors

from ._ops import her_relabel, host_array
from ._starts import Starts

__all__ = ["RandomWalks", "predicate_atoms"]


def walk_table(table: Any) -> Any:
    """The TaskSuite or TaskTable whose instances are walked (of a Task or a TaskHandle: its table of one)."""
    from mymyr.rl import as_table

    return table if isinstance(table, TaskSuite) else as_table(table)


def walker_table(table: Any) -> Any:
    """:func:`walk_table` of a walker: ValueError for probabilistic tasks, whose walks the walkers do not make."""
    table = walk_table(table)
    if table.probabilistic:
        raise ValueError("mymyr: RandomWalks: the tasks are probabilistic: walk in task.determinized(), whose states "
                         "are those that some outcomes reach, or step the environments with their random policy")
    return table


def predicate_atoms(table: Any, predicates: Any, task_ids: Optional[Any] = None) -> np.ndarray:
    """The atoms of the named fluent ``predicates`` as masks over the state words: uint64 [n, words], row i those of
    instance ``task_ids[i]`` (None: of every instance of ``table``, row g instance g). ``table``: a TaskTable, a
    TaskSuite or a Task; ``predicates``: one name or a sequence of names. It restricts the goals of
    :class:`RandomWalks` (``among=``)::

        task_ids = np.arange(rows) % len(table)  # the instance of each walking row
        among = mymyr.rl.predicate_atoms(table, ["on"], task_ids)

    ValueError for a name that no instance has as a fluent predicate: static and derived atoms have no state bit."""
    table = walk_table(table)
    names = [predicates] if isinstance(predicates, str) else [str(name) for name in predicates]
    suite = isinstance(table, TaskSuite)
    parts = list(table.tables) if suite else [table]
    kinds: dict[str, set] = {}
    for part in parts:
        for name, kind in zip(part.predicate_names, part.predicate_kinds):
            kinds.setdefault(name, set()).add(kind)
    for name in names:
        if "fluent" in kinds.get(name, ()):
            continue
        fluent = ", ".join(sorted(n for n, k in kinds.items() if "fluent" in k))
        what = f"'{name}' is a {min(kinds[name])} predicate" if name in kinds else f"there is no predicate '{name}'"
        raise ValueError(f"mymyr: predicate_atoms: {what}; only fluent atoms have bits, name one of: {fluent}")
    ids = np.arange(len(table), dtype=np.int64)
    if task_ids is not None:
        ids = _instance_ids("predicate_atoms", task_ids, len(table))
    out = np.zeros((len(ids), table.words), np.uint64)
    if not suite:
        out[:] = _table_atoms(table, names, ids)
        return out
    domain, local = np.asarray(table.domain_of)[ids], np.asarray(table.local_ids)[ids]
    for d, part in enumerate(parts):
        rows = np.flatnonzero(domain == d)
        out[rows, : part.words] = _table_atoms(part, names, local[rows])
    return out


def _table_atoms(table: Any, names: list, ids: np.ndarray) -> np.ndarray:
    """:func:`predicate_atoms` of one TaskTable: uint64 [len(ids), table.words]."""
    meta = table.atom_metadata()
    offsets, pred = np.asarray(meta["atom_offsets"]), np.asarray(meta["atom_pred"])
    chosen = np.isin(pred, [p for p, name in enumerate(table.predicate_names) if name in names])
    instances, row_of = np.unique(ids, return_inverse=True)
    masks = np.zeros((len(instances), table.words), np.uint64)
    for mask, g in zip(masks, instances):
        slots = np.flatnonzero(chosen[offsets[g] : offsets[g + 1]])
        np.bitwise_or.at(mask, slots >> 6, np.uint64(1) << (slots & 63).astype(np.uint64))
    return masks[row_of.reshape(-1)]


def _instance_ids(call: str, task_ids: Any, instances: int, rows: Optional[int] = None) -> np.ndarray:
    """A host argument ``task_ids`` as int64 [rows] (None: any length); TypeError or ValueError for what is none."""
    ids = host_array(task_ids, "task_ids")
    if ids.ndim != 1 or (rows is not None and len(ids) != rows):
        expected = "one dimension" if rows is None else f"shape [{rows}]"
        raise ValueError(f"mymyr: {call}: task_ids must have {expected}, not {list(ids.shape)}")
    if ids.size and ids.dtype.kind not in "iu":
        raise TypeError(f"mymyr: {call}: task_ids must be integers, not {ids.dtype}")
    ids = ids.astype(np.int64)
    if ids.size and (ids.min() < 0 or ids.max() >= instances):
        raise ValueError(f"mymyr: {call}: task_ids must be in [0, {instances})")
    return ids


def walk_sizes(rows: Any, max_prefix: Any, max_length: Any) -> tuple[int, int, int]:
    """The constructor arguments every backend's walks have."""
    rows, max_prefix, max_length = operator.index(rows), operator.index(max_prefix), operator.index(max_length)
    if rows < 1 or max_prefix < 0 or max_length < 1:
        raise ValueError("mymyr: RandomWalks needs rows >= 1, max_prefix >= 0 and max_length >= 1, not "
                         f"rows={rows}, max_prefix={max_prefix}, max_length={max_length}")
    return rows, max_prefix, max_length


def walk_part(first_row: Any, total_rows: Any, rows: int) -> tuple[int, int]:
    """``first_row`` and ``total_rows`` of walks of ``rows`` rows as ints, checked: the rows ``first_row ..
    first_row + rows - 1`` of the ``total_rows`` rows of one walker (None and None: its only part)."""
    if total_rows is None:
        if first_row is not None:
            raise ValueError("mymyr: RandomWalks: first_row= needs total_rows=, the rows of all parts together")
        return 0, rows
    first, total = 0 if first_row is None else operator.index(first_row), operator.index(total_rows)
    if not (0 <= first <= total - rows and total <= 2**32):
        raise ValueError(f"mymyr: RandomWalks: the rows [first_row, first_row + {rows}) must lie in "
                         f"[0, total_rows), with total_rows at most 2**32, not first_row={first}, "
                         f"total_rows={total}")
    return first, total


def walk_atoms(atoms: Any) -> Optional[int]:
    """The argument ``atoms`` of a walk: None (all atoms of the reached state) or at least 1."""
    if atoms is None:
        return None
    atoms = operator.index(atoms)
    if atoms < 1:
        raise ValueError(f"mymyr: RandomWalks: atoms must be None (all of them) or at least 1, not {atoms}")
    return atoms


def walk_moves(name: str, value: Any, rows: int, most: int) -> Any:
    """A ``prefix`` or ``length`` in host memory: an int, or int32 [rows] (a scalar array is an int); ValueError for a
    number of moves outside [0, most]."""
    moves = host_array(value, name)
    if moves.dtype.kind not in "iu" or moves.shape not in ((), (rows,)):
        raise ValueError(f"mymyr: RandomWalks: {name} must be an int or integers [{rows}], not {moves.dtype} "
                         f"{list(moves.shape)}")
    if moves.min() < 0 or moves.max() > most:
        raise ValueError(f"mymyr: RandomWalks: {name} must be in [0, {most}] (max_{name}), not "
                         f"{int(moves.min() if moves.min() < 0 else moves.max())}")
    return int(moves) if moves.ndim == 0 else moves.astype(np.int32)


def walk_among(among: Any, rows: int, words: int) -> np.ndarray:
    """A host argument ``among`` as uint64 [rows, words]."""
    masks = host_array(among, "among")
    if masks.dtype not in (np.uint64, np.int64) or masks.shape not in ((words,), (1, words), (rows, words)):
        raise ValueError(f"mymyr: RandomWalks: among must be 64-bit state words of shape [{words}] or "
                         f"[{rows}, {words}] (mymyr.rl.predicate_atoms), not {masks.dtype} {list(masks.shape)}")
    return np.broadcast_to(masks.view(np.uint64), (rows, words))


def check_atom_slots(table: Any) -> None:
    """ValueError for a table with an instance without fluent atoms: the walks' goals are atoms."""
    counts = np.asarray(table.atom_metadata()["num_atoms"])
    if counts.size and counts.min() < 1:
        raise ValueError(f"mymyr: RandomWalks: instance {int(np.argmin(counts))} has no fluent atoms, and the goals of "
                         "the walks are atoms; leave it out of the table")


class RandomWalks:
    """Random walks in the instances of ``table`` (a TaskTable, a TaskSuite or a Task) that give :class:`Starts` for a
    bank of starts: ``rows`` walks at once, each of at most ``max_prefix`` moves from the instance's initial state to
    the start and at most ``max_length`` further moves to the state the goal is taken from::

        walks = mymyr.rl.RandomWalks(table, 1024, max_prefix=32, max_length=16, seed=7)
        pool = mymyr.rl.CpuEnvPool(table, num_envs=64, goals=True, starts=1024)
        pool.set_starts(walks(prefix=8, length=4, atoms=2))

    ``walks(prefix, length, atoms=None, among=None, task_ids=None, new=True)``:

    ``prefix`` and ``length`` are the moves of the two parts, an int or int32 [rows]. Each move is one of the state's
    successors, drawn uniformly. Row r walks in instance ``task_ids[r]`` (None: ``r % len(table)``). The goal is made
    of atoms of the reached state: all of them (``atoms=None``) or ``atoms`` of them, drawn without replacement, all
    when there are fewer. ``among`` (words [words] or [rows, words], :func:`predicate_atoms`) restricts them. With
    ``new=True`` only atoms that do not hold in the start are taken; ``new=False`` takes the others too.

    The result holds the start states, their instances, the goals (``goal_neg`` is zero), ``length``, the moves made
    towards the goal (fewer than asked for when the walk meets a dead end), and ``valid``: the goal is not empty and
    does not hold in the start. ``set_starts`` leaves the entries of invalid rows as they are.

    A plan of ``length`` moves reaches the goal of a valid row from its start. That is an upper bound of the distance
    and often a loose one: walks undo their own moves and a goal of few atoms holds in many states, so the shortest plan
    is often much shorter. :class:`RowHeuristic` gives a closer value.

    The moves and the choice of atoms are draws of ``seed``, the row and the number of the call, so two walkers with the
    same arguments give the same results call by call, on every backend. One walker is for one thread.

    A walker of the rows ``a .. a + rows - 1`` of a larger batch, ``first_row=a, total_rows=N``, walks what these rows
    of one walker over all ``N`` rows walk, call by call: ``rows`` is its own number, row r of it is row ``a + r`` of
    the batch (so the default instance is ``(a + r) % len(table)``), and arrays of arguments hold its rows. So processes
    with one part each, on several GPUs for example, walk together as one walker does. ``first_row`` needs
    ``total_rows``; without them a walker is the only part of its rows.
    """

    def __init__(self, table: Any, rows: int, max_prefix: int, max_length: int, seed: int = 7, *,
                 threads: int = 1, first_row: Optional[int] = None, total_rows: Optional[int] = None) -> None:
        self.table = walker_table(table)
        self.rows, self.max_prefix, self.max_length = walk_sizes(rows, max_prefix, max_length)
        self.first_row, self.total_rows = walk_part(first_row, total_rows, self.rows)
        self.seed = operator.index(seed)
        self._calls = 0  # the calls made, which number the draws of the next one
        check_atom_slots(self.table)
        # no episode of the walkers ends: no autoreset, a dead end is only a state without moves, and the goal (the same
        # bit set in both masks) holds nowhere
        self._pool = CpuEnvPool(self.table, self.rows, goals=True, seed=self.seed, words=self.table.words,
                                autoreset=False, dead_end="none", sampler=None, threads=threads)
        self._never = np.zeros((self.rows, self.table.words), np.uint64)
        self._never[:, 0] = 1

    def __call__(self, prefix: Any, length: Any, atoms: Optional[int] = None, among: Optional[Any] = None,
                 task_ids: Optional[Any] = None, new: bool = True) -> Starts:
        """One walk of every row; see the class."""
        rows, words, pool = self.rows, self.table.words, self._pool
        prefix = walk_moves("prefix", prefix, rows, self.max_prefix)
        length = walk_moves("length", length, rows, self.max_length)
        atoms = walk_atoms(atoms)
        if among is not None:
            among = walk_among(among, rows, words)
        instances = len(self.table)
        first, total = self.first_row, self.total_rows
        ids = (np.arange(first, first + rows) % instances if task_ids is None else
               _instance_ids("RandomWalks", task_ids, instances, rows)).astype(np.int32)
        batch = pool.reset(task_ids=ids, goal_pos=self._never, goal_neg=self._never)
        made = np.zeros(rows, np.int32)
        actions = np.empty(rows, np.int64)
        steps = self.max_prefix + self.max_length  # always all of them: every step takes one draw of every row
        for s in range(steps):
            if s == self.max_prefix:
                start = np.array(batch.states)
            walking = s >= self.max_prefix
            moving = (s - self.max_prefix < length) if walking else (s < prefix)
            _random_successors(self.seed, self._calls * steps + s, np.asarray(batch.count), actions, first)
            actions[~np.broadcast_to(moving, rows)] = -1
            batch = pool.step(actions=actions)
            if walking:
                made += np.asarray(batch.schema) >= 0
        goal_atoms = among
        if new:
            goal_atoms = ~start[:, :words] if among is None else among & ~start[:, :words]
        elif among is not None:
            goal_atoms = np.ascontiguousarray(among)
        # the ids of the rows' draws of atoms: row r of all parts together has id calls * total_rows + r, mod 2**32
        offset = (self._calls * total + first) & 0xFFFFFFFF
        row_ids = ((offset + np.arange(rows, dtype=np.uint64)) & 0xFFFFFFFF).astype(np.uint32)
        her = her_relabel(np.array(batch.states)[None], np.ones((1, rows), bool), prev_states=start[None],
                          strategy="final", k=1, subset=atoms, seed=self.seed, goal_atoms=goal_atoms, env_ids=row_ids,
                          words=words)
        self._calls += 1
        goal = her.goal[0, :, 0]
        return Starts(start, ids, goal, np.zeros_like(goal), made, her.valid[0, :, 0])

    def __repr__(self) -> str:
        return (f"RandomWalks(rows={self.rows}, max_prefix={self.max_prefix}, max_length={self.max_length}, "
                f"seed={self.seed}{part_repr(self.first_row, self.total_rows, self.rows)})")


def part_repr(first_row: int, total_rows: int, rows: int) -> str:
    """The part of a larger batch in the repr of walks (nothing for walks that are no part)."""
    return "" if total_rows == rows else f", first_row={first_row}, total_rows={total_rows}"
