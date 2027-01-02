"""Random walks as generated problems (:mod:`mymyr.rl._walks`) on JAX arrays, under ``jit`` and ``scan``."""

import functools
import operator
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr.rl._starts import Starts
from mymyr.rl._walks import (
    check_atom_slots,
    walk_among,
    walk_atoms,
    walk_moves,
    walk_part,
    walk_sizes,
    walk_table,
)

from . import rng
from ._env import Env, key_seed
from ._ops import her_relabel
from ._varying import renews_empty_arrays, varying

__all__ = ["RandomWalks"]


class RandomWalks:
    """:class:`mymyr.rl.RandomWalks` as a pure function of JAX arrays: the same walks, bit for bit, as
    :class:`~mymyr.rl.Starts` that :meth:`Env.make_starts` takes::

        env = mymyr.rl.jax.Env(table, goals=True, starts=8192, max_steps=64)
        walks = mymyr.rl.jax.RandomWalks(table, max_prefix=32, max_length=16)
        bank = env.make_starts(walks(key, 8192, prefix=8, length=4, atoms=2))

        @jax.jit
        def refill(key, bank, length):
            return env.make_starts(walks(key, 8192, prefix=8, length=length, atoms=2), bank)

    ``walks(key, task_ids, prefix, length, atoms=None, among=None, new=True, call=0, first_row=None,
    total_rows=None)``:

    ``key`` is a JAX key, raw key data or an integer seed (:func:`key_seed`); the same key and ``call`` give the same
    walks, so a loop gives every iteration a key of its own. ``task_ids`` is int32 [rows], the instance of each walking
    row, or an int, the number of rows (row r walks in instance ``r % len(table)``). ``call`` (an int or a traced
    uint32) numbers further walks under one key: call c with the seed s is the (c + 1)-th call of an ``rl.RandomWalks``
    of as many rows with ``seed=s``. The other arguments are those of :meth:`mymyr.rl.RandomWalks.__call__`; ``prefix``,
    ``length`` and ``among`` may be JAX arrays, and traced (``among`` then as uint32 halves, [2 words] or
    [rows, 2 words]). A number of moves outside its range in a JAX array walks as the nearest number in it, and a task
    id outside the table is an error of the call on the CPU and one that :meth:`check_errors` reports on a CUDA device
    (a table of one instance reads no task ids of a JAX array: every row walks in instance 0, and the result says so).
    ``atoms`` and ``new`` are Python values, static under ``jit``.

    ``first_row=a, total_rows=N`` make the rows of the call the rows ``a .. a + rows - 1`` of a batch of ``N``, as for
    :class:`mymyr.rl.RandomWalks`: the parts of a batch together walk what one call over all ``N`` rows walks, and an
    int ``task_ids`` puts row r into instance ``(a + r) % len(table)``. Both may be JAX arrays, and traced; values in a
    JAX array are not checked.

    The result is a :class:`~mymyr.rl.Starts` of JAX arrays: ``states`` uint32 [rows, 2 row_words], ``task_ids`` and
    ``length`` int32, ``goal_pos`` and ``goal_neg`` uint32 [rows, 2 words], ``valid`` bool.

    On a CUDA device a call waits for nothing on the fast path of the environments' steps. ``device``, ``path`` and
    ``ctx`` are those of :class:`Env`, whose steps the walks are."""

    def __init__(self, table: Any, max_prefix: int = 32, max_length: int = 16, device: Any = None, *,
                 path: str = "auto", ctx: Any = None) -> None:
        self.table = walk_table(table)
        _, self.max_prefix, self.max_length = walk_sizes(1, max_prefix, max_length)
        check_atom_slots(self.table)
        # no episode of the walkers ends: no autoreset, a dead end is only a state without moves, and the goal (the same
        # bit set in both masks) holds nowhere
        self.env = Env(self.table, device=device, goals=True, sampler=None, autoreset=False, dead_end="none",
                       path=path, ctx=ctx)
        # (of the environments and the sizes only: a jitted method would keep the walker alive in a reference cycle)
        self._walk = jax.jit(functools.partial(_walked, self.env, self.max_prefix, self.max_length),
                             static_argnums=(8, 9))

    @property
    def device(self) -> jax.Device:
        """The device of the walks and of their results."""
        return self.env.device

    @renews_empty_arrays
    def __call__(self, key: Any, task_ids: Any, prefix: Any, length: Any, atoms: Optional[int] = None,
                 among: Optional[Any] = None, new: bool = True, *, call: Any = 0, first_row: Any = None,
                 total_rows: Any = None) -> Starts:
        """One walk of every row; see the class."""
        env = self.env
        with env._reading("RandomWalks", key, task_ids, prefix, length, among, call, first_row, total_rows), env._dev():
            seed = key_seed(key)
            if seed.shape != (2,):
                raise ValueError(f"mymyr: RandomWalks: a walk takes one key, not keys of shape {list(seed.shape[:-1])}")
            numbered = isinstance(task_ids, (int, np.integer))  # the number of rows
            ids = None if numbered else self._ids(task_ids)
            rows = operator.index(task_ids) if numbered else ids.shape[0]
            if rows < 1:
                raise ValueError(f"mymyr: RandomWalks: task_ids must name at least one row, not {rows}")
            first, total = self._part(first_row, total_rows, rows)
            if ids is None:  # row r walks in instance (first_row + r) % len(table)
                ids = ((jnp.arange(rows, dtype=jnp.uint32) + first) % len(self.table)).astype(jnp.int32)
            arguments = (seed, ids, self._moves("prefix", prefix, rows, self.max_prefix),
                         self._moves("length", length, rows, self.max_length), self._among(among, rows),
                         self._call(call), first, total)
            placed = (None if x is None else env._placed(x) for x in arguments)
            return self._walk(*placed, walk_atoms(atoms), bool(new))

    def check_errors(self) -> None:
        """Waits for the device and raises what the walks' steps on it only marked, a task id outside the table among
        it (:meth:`Env.check_errors`)."""
        self.env.check_errors()

    def _part(self, first_row: Any, total_rows: Any, rows: int) -> tuple[jax.Array, jax.Array]:
        """``first_row`` and ``total_rows`` as uint32 scalars (of 2**32 rows in all, total_rows wraps to 0, as the ids
        it multiplies do); host values are checked."""
        given = {"first_row": first_row, "total_rows": total_rows}
        arrays = {name: x for name, x in given.items() if isinstance(x, jax.Array)}
        if not arrays or total_rows is None:
            first, total = walk_part(first_row, total_rows, rows)
            return jnp.uint32(first), jnp.uint32(total & 0xFFFFFFFF)
        out = []
        for name, value in given.items():
            if name in arrays:
                if not jnp.issubdtype(value.dtype, jnp.integer) or value.shape:
                    raise ValueError(f"mymyr: RandomWalks: {name} must be one integer, not {value.dtype} "
                                     f"{list(value.shape)}")
                out.append(value.astype(jnp.uint32))
                continue
            value = 0 if value is None else operator.index(value)
            low, high = (0, 2**32 - rows) if name == "first_row" else (rows, 2**32)
            if not low <= value <= high:
                raise ValueError(f"mymyr: RandomWalks: {name} must be in [{low}, {high}] for walks of {rows} rows, not "
                                 f"{value}")
            out.append(jnp.uint32(value & 0xFFFFFFFF))
        return out[0], out[1]

    def _ids(self, task_ids: Any) -> jax.Array:
        """``task_ids`` as int32 [rows]; host values are checked."""
        ids = self.env._checked(task_ids, "task_ids")
        if ids.ndim != 1 or not ids.shape[0]:
            raise ValueError(f"mymyr: RandomWalks: task_ids must be int32 [rows], not of shape {list(ids.shape)}")
        return ids

    def _moves(self, name: str, value: Any, rows: int, most: int) -> jax.Array:
        """A ``prefix`` or ``length`` as int32 [] or [rows]."""
        if not isinstance(value, jax.Array):
            return jnp.asarray(walk_moves(name, value, rows, most), jnp.int32)
        if not jnp.issubdtype(value.dtype, jnp.integer) or value.shape not in ((), (rows,)):
            raise ValueError(f"mymyr: RandomWalks: {name} must be an int or integers [{rows}], not {value.dtype} "
                             f"{list(value.shape)}")
        if value.dtype.itemsize < 4:  # (clipped in a narrower dtype, the bound could wrap)
            value = value.astype(jnp.int32)
        return jnp.clip(value, 0, most).astype(jnp.int32)

    def _among(self, among: Any, rows: int) -> Optional[jax.Array]:
        """``among`` as uint32 [rows, 2 words] (None: every atom)."""
        if among is None:
            return None
        words = self.table.words
        if not isinstance(among, jax.Array):
            masks = np.ascontiguousarray(walk_among(among, rows, words))
            return jnp.asarray(masks.view(np.uint32).reshape(rows, 2 * words))
        if among.dtype != jnp.uint32 or among.shape not in ((2 * words,), (1, 2 * words), (rows, 2 * words)):
            raise ValueError("mymyr: RandomWalks: among must be uint32 halves of state words of shape "
                             f"[{2 * words}] or [{rows}, {2 * words}], not {among.dtype} {list(among.shape)}")
        return jnp.broadcast_to(among, (rows, 2 * words))

    def _call(self, call: Any) -> jax.Array:
        """``call`` as a uint32 scalar."""
        if not isinstance(call, jax.Array):
            call = operator.index(call)
            if not 0 <= call <= 0xFFFFFFFF:
                raise ValueError(f"mymyr: RandomWalks: call must be in [0, 2**32), not {call}")
            return jnp.uint32(call)
        if not jnp.issubdtype(call.dtype, jnp.integer) or call.shape:
            raise ValueError(f"mymyr: RandomWalks: call must be one integer, not {call.dtype} {list(call.shape)}")
        return call.astype(jnp.uint32)

    def __repr__(self) -> str:
        return (f"RandomWalks(max_prefix={self.max_prefix}, max_length={self.max_length}, "
                f"device={self.env.device})")


def _walked(env: Env, max_prefix: int, max_length: int, seed: Any, ids: Any, prefix: Any, length: Any, among: Any,
            call: Any, first: Any, total: Any, atoms: Optional[int], new: bool) -> Starts:
    """One walk in the environments ``env``, of the arguments as :meth:`RandomWalks.__call__` gives them."""
    rows, words = ids.shape[0], env.words
    never = jnp.zeros((rows, 2 * words), jnp.uint32).at[:, 0].set(1)
    state = env._initial(None, ids, 0, never, never)
    # walker r's s-th step is draw call * (max_prefix + max_length) + s of the environments' random policy, and
    # every step takes one draw of every row
    high, low = rng.mulhilo32(call, jnp.uint32(max_prefix + max_length))
    state = state._replace(draws=jnp.broadcast_to(jnp.stack([low, high]), (rows, 2)),
                           env_ids=first + jnp.arange(rows, dtype=jnp.uint32))
    # in shard_map: the scans' carries vary over all axes that an argument of the walk varies over
    state, none = varying((state, jnp.zeros(rows, jnp.int32)), seed, ids, prefix, length, among, call, first)

    unroll = env.device.platform in ("gpu", "cuda")  # (a loop of rounds would be most of a step's time there)

    def scan(state: Any, made: Any, moves: Any, steps: int) -> tuple[Any, Any]:
        def body(carry: tuple, s: Any) -> tuple[tuple, None]:
            state, made = carry
            low, high = rng.bits64(seed, state.env_ids, state.draws, rng.PURPOSE_SUCCESSOR, unroll=unroll)
            pick = rng.below(low, high, jnp.maximum(state.count, 1).astype(jnp.uint32)).astype(jnp.int32)
            action = jnp.where((s < moves) & (state.count > 0), pick, -1)
            # the step's key draws the outcomes of a probabilistic task (other tasks read none)
            key = seed[::-1] if env.probabilistic else 0
            state, _, _, _, _, info = env._step(key, state, action, None, None, None, False, encode=False,
                                                encode_final=False, observe=False)
            return (state, made + (info["schema"] >= 0).astype(jnp.int32)), None

        (state, made), _ = jax.lax.scan(body, (state, made), jnp.arange(steps, dtype=jnp.int32))
        return state, made

    state, _ = scan(state, none, prefix, max_prefix)
    start = state.states
    state, made = scan(state, none, length, max_length)
    begun = start[:, : 2 * words]
    goal_atoms = among
    if new:
        goal_atoms = ~begun if among is None else among & ~begun
    relabelled = her_relabel(state.states[None], jnp.ones((1, rows), jnp.bool_), seed[::-1],
                             prev_states=start[None], strategy="final", k=1, subset=atoms, goal_atoms=goal_atoms,
                             env_ids=call * total + state.env_ids, words=words)
    goal = relabelled.goal[0, :, 0]
    # a table of one reads no task ids, so an array of the caller's may hold any: the rows walked in instance 0
    made_in = state.task_ids if env.num_instances > 1 else jnp.zeros_like(state.task_ids)
    return Starts(start, made_in, goal, jnp.zeros_like(goal), made, relabelled.valid[0, :, 0])
