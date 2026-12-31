"""The statistics of finished episodes as a pytree."""

from typing import Any

import jax
import jax.numpy as jnp

from .._episodes import ENDS, EpisodeTotals, columns, instances
from .._ops import host_array
from ._expand import where_its_arrays_are

__all__ = ["EpisodeStats"]

_ROWS = 2**24  # of one update: the sum of as many bytes fits in 32 bits


def _units(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The units of 2^-20 of float32 values as int64 in two uint32, the low words first: |x| rounded to the nearest
    unit, half to even, at most 2^31, and 0 for NaN. Integer arithmetic on the bits of x: it needs no float64 and keeps
    what XLA flushes to zero."""
    u = jnp.uint32
    bits = jax.lax.bitcast_convert_type(x, u)
    exponent, fraction = ((bits >> 23) & u(255)).astype(jnp.int32), bits & u(0x7FFFFF)
    mantissa = jnp.where(exponent == 0, fraction, fraction | u(0x800000))
    shift = jnp.maximum(exponent, 1) - 130  # |x| is mantissa * 2^shift units
    left = jnp.clip(shift, 0, 31).astype(u)
    low, high = mantissa << left, jnp.where(left == 0, u(0), mantissa >> (u(32) - jnp.maximum(left, u(1))))
    right = jnp.clip(-shift, 1, 31).astype(u)
    whole, rest, half = mantissa >> right, mantissa & ((u(1) << right) - u(1)), u(1) << (right - u(1))
    whole += ((rest > half) | ((rest == half) & (whole & u(1) == 1))).astype(u)
    whole = jnp.where(shift < -25, u(0), whole)
    low, high = jnp.where(shift >= 0, low, whole), jnp.where(shift >= 0, high, u(0))
    large, nan = exponent >= 158, (exponent == 255) & (fraction != 0)  # |x| >= 2^31, 2^51 units
    low, high = jnp.where(large, u(0), low), jnp.where(nan, u(0), jnp.where(large, u(1 << 19), high))
    return _negated_where(bits >> 31 == 1, low, high)


def _negated_where(negative: jax.Array, low: jax.Array, high: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The two words of an int64, negated in the rows ``negative``."""
    other = ~low + jnp.uint32(1)
    return jnp.where(negative, other, low), jnp.where(negative, ~high + (other == 0).astype(jnp.uint32), high)


def _bytes(low: jax.Array, high: jax.Array) -> jax.Array:
    """The eight bytes of int64 values given as words, uint32 [..., 8], the lowest first: 32 bits hold the sum of up to
    2^24 of each."""
    u = jnp.uint32
    return jnp.stack([(word >> u(8 * k)) & u(255) for word in (low, high) for k in range(4)], -1)


def _carried(sums: jax.Array) -> list:
    """The low and high words of the int64 values whose bytes add up to ``sums`` [..., 8]: the carries."""
    u = jnp.uint32
    carry = jnp.zeros_like(sums[..., 0])
    words = [carry, carry]
    for k in range(8):
        total = sums[..., k] + carry
        words[k // 4] |= (total & u(255)) << u(8 * (k % 4))
        carry = total >> u(8)
    return words


def _add(table: jax.Array, at: tuple[jax.Array, jax.Array], low: jax.Array, high: jax.Array) -> jax.Array:
    """The int64 of ``table`` [I, 3, 4, 2] plus the rows (low, high) [..., 4] at the entries ``at`` (instances and
    ends [...]): sums of bytes and then the carries."""
    u = jnp.uint32
    words = _carried(jnp.zeros((*table.shape[:-1], 8), u).at[at].add(_bytes(low, high)))
    first = table[..., 0] + words[0]
    return jnp.stack([first, table[..., 1] + words[1] + (first < words[0]).astype(u)], -1)


@jax.tree_util.register_pytree_node_class
class EpisodeStats:
    """Statistics of the finished episodes per instance, a pytree for the carry of ``lax.scan``: ``update`` returns the
    new ones::

        def body(carry, _):
            state, stats = carry
            state, obs, reward, terminated, truncated, info = env.step(key, state)
            return (state, stats.update(info)), reward

        stats = EpisodeStats(env.num_instances)
        (state, stats), rewards = jax.lax.scan(body, (state, stats), None, length=128)
        episodes = stats.totals().episodes                      # [num_instances, 3]
        success = episodes[:, 0] / episodes.sum(1).clip(1)      # the success rate per instance

    ``table`` is uint32 ``[num_instances, 3, 4, 2]``: the int64 table of ``mymyr.rl.EpisodeStats``, bit for bit, as
    pairs of words with the low one first (JAX has no int64 unless ``jax_enable_x64`` is on), so
    ``np.asarray(stats.table).view(np.int64)[..., 0]`` is that table. ``status`` is int32 [1]: bit 0 says that an
    update had an episode of an instance outside the table, which was not counted.

    ``update`` runs in ``jit``, ``vmap``, ``scan`` and ``shard_map``, and over rows that are sharded among devices along
    a mesh axis of the type ``jax.sharding.AxisType.Auto`` (JAX has no scatter over explicit axes). Devices that keep a
    table each (in ``shard_map``) add them up with :meth:`sum`; a sum of the ``table`` arrays has no carries."""

    table: jax.Array
    status: jax.Array

    def __init__(self, num_instances: int) -> None:
        self.table = jnp.zeros((instances(num_instances), ENDS, 4, 2), jnp.uint32)
        self.status = jnp.zeros(1, jnp.int32)

    @classmethod
    def _of(cls, table: Any, status: Any) -> "EpisodeStats":
        stats = object.__new__(cls)
        stats.table, stats.status = table, status
        return stats

    def tree_flatten(self) -> tuple[tuple[Any, Any], None]:
        return (self.table, self.status), None

    @classmethod
    def tree_unflatten(cls, _: None, children: Any) -> "EpisodeStats":
        return cls._of(*children)

    @property
    def num_instances(self) -> int:
        """The instances of the table."""
        return self.table.shape[0]

    @where_its_arrays_are
    def update(self, result: Any) -> "EpisodeStats":
        """The statistics with the episodes that ended in ``result`` (``outcome != 0``): the ``info`` of ``Env.step``,
        that of all steps of a ``scan``, or another mapping of the columns ``outcome``, ``final_task_ids``,
        ``final_steps``, ``final_return`` and, where the environment has costs, ``final_cost``, arrays of one shape,
        whatever it is, with at most 2^24 rows."""
        outcome, ids, steps, returns, costs = columns(
            result, lambda name, x: jnp.asarray(x if isinstance(x, jax.Array) else host_array(x, name)))
        if outcome.size > _ROWS:
            raise ValueError(f"mymyr: EpisodeStats.update: {outcome.size} rows, more than the {_ROWS} of one update")
        end = outcome.astype(jnp.int32) - 1
        counted = (ids >= 0) & (ids < self.num_instances) & (end >= 0) & (end < ENDS)
        steps, returns = steps.astype(jnp.int32), _units(returns.astype(jnp.float32))
        zeros = jnp.zeros(outcome.shape, jnp.uint32)
        costs = (zeros, zeros) if costs is None else _units(costs.astype(jnp.float32))
        only = counted[..., None].astype(jnp.uint32)
        low = jnp.stack([zeros + 1, steps.astype(jnp.uint32), returns[0], costs[0]], -1) * only
        high = jnp.stack([zeros, (steps >> 31).astype(jnp.uint32), returns[1], costs[1]], -1) * only
        # a row without an ended episode adds zeros to the first entry
        at = jnp.where(counted, ids.astype(jnp.int32), 0), jnp.where(counted, end, 0)
        lost = ((outcome != 0) & ~counted).any().astype(jnp.int32)
        return self._of(_add(self.table, at, low, high), self.status | lost)

    @where_its_arrays_are
    def sum(self, axis_name: Any) -> "EpisodeStats":
        """The statistics of the episodes of every device along the mesh axis ``axis_name`` of ``jax.shard_map`` (or
        the axis of ``jax.pmap`` or ``jax.vmap`` of that name), each of which has a table of its own: the exact int64
        sums, the same on every device, like ``jax.lax.psum``. A tuple of names sums over several axes.

        Sum statistics that hold different episodes on every device, those of one update for example::

            table = EpisodeStats(env.num_instances).update(rollout).sum("rows").table

        A table that the devices hold in copy would be counted once per device."""
        low, high = self.table[..., 0], self.table[..., 1]
        words = _carried(jax.lax.psum(_bytes(low, high), axis_name))
        return self._of(jnp.stack(words, -1), jax.lax.pmax(self.status, axis_name))

    @where_its_arrays_are
    def totals(self) -> EpisodeTotals:
        """The sums so far: int64 and float64 with ``jax_enable_x64``, else int32, at most 2^31 - 1, and float32."""
        low, high = self.table[..., 0], self.table[..., 1]
        negative = high >> 31 == 1
        if jax.config.jax_enable_x64:
            integers = jax.lax.bitcast_convert_type(high.astype(jnp.uint64) << 32 | low.astype(jnp.uint64), jnp.int64)
            episodes, steps = integers[..., 0], integers[..., 1]
            sums = integers[..., 2:].astype(jnp.float64) * 2.0**-20
        else:
            counts = jnp.where((high == 0) & (low >> 31 == 0), low, 2**31 - 1).astype(jnp.int32)
            episodes, steps = counts[..., 0], counts[..., 1]
            low, high = _negated_where(negative, low, high)
            sums = high.astype(jnp.float32) * 2.0**12 + low.astype(jnp.float32) * 2.0**-20
            sums = jnp.where(negative, -sums, sums)[..., 2:]
        return EpisodeTotals(episodes, steps, sums[..., 0], sums[..., 1])

    def reset(self) -> "EpisodeStats":
        """The statistics of no episodes, in arrays of the same shapes."""
        return self._of(jnp.zeros_like(self.table), jnp.zeros_like(self.status))
