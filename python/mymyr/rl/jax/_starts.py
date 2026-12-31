"""The bank of starts of the functional environments (``Env(starts=B)``): the pytree that the calls take, and the
arrays that fill it from a :class:`mymyr.rl.Starts`."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mymyr.rl._ops import host_array

__all__ = ["StartBank"]


class StartBank(NamedTuple):
    """A bank of B starts as the calls of an environment made with ``starts=B`` take it (``starts=``): a pytree of
    arrays that :meth:`Env.make_starts` makes. The first five fields are those of a :class:`mymyr.rl.Starts`, the others
    follow from the states. ``rl.Starts(*bank[:5])`` carries a bank to another environment, which computes the rest."""

    states: Any  #: uint32 [B, 2 row_words]: the start states
    task_ids: Any  #: int32 [B]: their instances
    goal_pos: Any  #: uint32 [B, 2 words]: the atoms of each goal
    goal_neg: Any  #: uint32 [B, 2 words]: the atoms that must not hold
    length: Any  #: int32 [B]: the moves of a plan that is known to exist
    counts: Any  #: uint32 [B]: the successors of each start
    hashes: Any  #: uint32 [B, 2]: the states' hashes (visited tables)
    cache: Any  #: uint32 [B, C]: the device fast path's caches of the states ([B, 0] elsewhere)
    views: Any  #: uint32 [B, V]: likewise


def bank_shapes(entries: int, row_words: int, words: int, cache: int, views: int) -> tuple:
    """The (shape, dtype) of the fields of a bank of ``entries``: ``cache`` uint32 and ``views`` u64 columns."""
    return (
        ((entries, 2 * row_words), jnp.uint32),
        ((entries,), jnp.int32),
        ((entries, 2 * words), jnp.uint32),
        ((entries, 2 * words), jnp.uint32),
        ((entries,), jnp.int32),
        ((entries,), jnp.uint32),
        ((entries, 2), jnp.uint32),
        ((entries, cache), jnp.uint32),
        ((entries, 2 * views), jnp.uint32),
    )


def checked_bank(call: str, name: str, bank: Any, own: StartBank) -> StartBank:
    """The argument ``name`` of ``call``, a bank that fits environments whose banks have the shapes of ``own``."""
    if not isinstance(bank, StartBank):
        raise ValueError(f"mymyr: {call}: {name} must be a bank of starts (a mymyr.rl.jax.StartBank that "
                         f"Env.make_starts made), not {type(bank).__name__}")
    for field, x, like in zip(StartBank._fields, bank, own):
        if getattr(x, "shape", None) != like.shape or x.dtype != like.dtype:
            described = f"{x.dtype} {list(x.shape)}" if hasattr(x, "shape") else type(x).__name__
            raise ValueError(f"mymyr: {call}: {name} is a bank of other environments: '{field}' is {described} there "
                             f"and {like.dtype} {list(like.shape)} here; make this environment's from "
                             "rl.Starts(*bank[:5]) with Env.make_starts")
    return bank


def word_field(call: str, name: str, value: Any, rows: int, words: int) -> Any:
    """A field of 64-bit words of a Starts as uint32 [rows, 2 words] halves: a JAX array of halves, or a host array of
    halves or of the 64-bit words themselves."""
    if not isinstance(value, jax.Array):
        value = host_array(value, name)
        if value.dtype in (np.uint64, np.int64) and value.shape == (rows, words):
            value = np.ascontiguousarray(value).view(np.uint32).reshape(rows, 2 * words)  # the low halves first
    if value.dtype != jnp.uint32 or value.shape != (rows, 2 * words):
        raise ValueError(f"mymyr: {call}: '{name}' must be uint32 [{rows}, {2 * words}] (the halves of the 64-bit "
                         f"words), not {value.dtype} {list(value.shape)}")
    return jnp.asarray(value)


def flag_field(call: str, name: str, value: Any, rows: int) -> Any:
    """``value`` as bool [rows] (None: an empty array, every row)."""
    if value is None:
        return jnp.zeros((0,), jnp.bool_)
    if not isinstance(value, jax.Array):
        value = host_array(value, name)
    if value.dtype != jnp.bool_ or value.shape != (rows,):
        raise ValueError(f"mymyr: {call}: '{name}' must be bool [{rows}], not {value.dtype} {list(value.shape)}")
    return jnp.asarray(value)


def integer_field(call: str, name: str, value: Any, rows: int) -> Any:
    """The integers [rows] of a Starts: a host array, or a JAX array as it is."""
    if not isinstance(value, jax.Array):
        value = host_array(value, name)
    if not jnp.issubdtype(value.dtype, jnp.integer) or value.shape != (rows,):
        raise ValueError(f"mymyr: {call}: '{name}' must have integers and shape [{rows}], not {value.dtype} "
                         f"{list(value.shape)}")
    return value


def length_field(call: str, value: Any, rows: int) -> Any:
    """``Starts.length`` as int32 [rows] (None: an empty array, zeros). A type that may not fit int32 is checked in host
    memory; a JAX array of one is refused."""
    if value is None:
        return jnp.zeros((0,), jnp.int32)
    value = integer_field(call, "length", value, rows)
    if value.dtype not in (np.int32, np.int16, np.int8, np.uint16, np.uint8):
        if isinstance(value, jax.Array):
            raise ValueError(f"mymyr: {call}: 'length' must be int32 as a JAX array, whose values are not read: convert "
                             "it with .astype(jnp.int32)")
        if ((value < np.iinfo(np.int32).min) | (value > np.iinfo(np.int32).max)).any():
            raise ValueError(f"mymyr: {call}: 'length' has a value that int32 cannot hold")
    return jnp.asarray(value.astype(np.int32))
