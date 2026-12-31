"""The policy helpers of :mod:`mymyr.rl` (``mymyr.rl._segments``) on JAX arrays.

Pure jnp functions: they run inside ``jax.jit``, ``jax.vmap`` and ``lax.scan`` on any JAX device, with and without
x64 (indices are int32 without it), and differentiate where the NumPy docstrings say so."""

import math
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from mymyr.rl._segments import CUTOFF, EXP2, FRACTION_BITS, SCALE

from . import rng
from ._env import key_seed

_INF = math.inf


def _index(x: Any) -> Any:
    return x.astype(jax.dtypes.canonicalize_dtype(np.int64))


def _reduce(how: Any, x: Any, owner: Any, segments: int) -> Any:
    return how(x, owner, num_segments=segments, indices_are_sorted=True)


def _single(x: Any) -> Any:
    return x.astype(jnp.float32) if x.dtype.itemsize == 2 else x


def _segments(values: Any, offsets: Any) -> tuple[Any, Any]:
    """The segments of all entries, those outside every segment included: offsets [G + 3] of the entries before the
    first segment, the G segments and the entries after the last one, and the segment of each entry among them."""
    size = values.shape[0]
    cut = jnp.clip(offsets, 0, size)
    closed = jnp.concatenate((jnp.zeros(1, cut.dtype), cut, jnp.full(1, size, cut.dtype)))
    segments = closed.shape[0] - 1
    return closed, jnp.repeat(jnp.arange(segments), jnp.diff(closed), total_repeat_length=size)


def _normalized(values: Any, offsets: Any) -> tuple[Any, ...]:
    """The parts of a softmax over the segments of ``_segments``: the segment of each entry, each entry's distance to
    the largest value of its segment (-inf outside the G segments), that value (0 where it is not finite), the logarithm
    of the sum of the exponentials of the distances (0 for a segment without mass), and which segments have no mass."""
    x = _single(values)
    closed, owner = _segments(x, offsets)
    segments = closed.shape[0] - 1
    x = jnp.where((owner == 0) | (owner == segments - 1), -_INF, x)
    top = _reduce(jax.ops.segment_max, jax.lax.stop_gradient(x), owner, segments)
    top = jnp.where(jnp.isfinite(top), top, 0.0)
    distance = x - top[owner]
    mass = _reduce(jax.ops.segment_sum, jnp.exp(distance), owner, segments)
    empty = mass == 0
    return owner, distance, top, jnp.log(jnp.where(empty, 1.0, mass)), empty


def segment_max(values: Any, offsets: Any) -> Any:
    # at least float32: the gradient counts the equal maxima, and the count of a half-precision sum stops at 256 or 2048
    closed, owner = _segments(values, offsets)
    return _reduce(jax.ops.segment_max, _single(values), owner, closed.shape[0] - 1)[1:-1].astype(values.dtype)


def segment_logsumexp(values: Any, offsets: Any) -> Any:
    *_, top, log_mass, empty = _normalized(values, offsets)
    return jnp.where(empty, -_INF, top + log_mass)[1:-1]


def segment_log_softmax(values: Any, offsets: Any) -> Any:
    owner, distance, _, log_mass, _ = _normalized(values, offsets)
    return distance - log_mass[owner]


def segment_entropy(logits: Any, offsets: Any) -> Any:
    owner, distance, _, log_mass, _ = _normalized(logits, offsets)
    log_p = distance - log_mass[owner]
    log_p = jnp.where(log_p == -_INF, 0.0, log_p)
    return _reduce(jax.ops.segment_sum, -log_p * jnp.exp(log_p), owner, offsets.shape[0] + 1)[1:-1]


def segment_improve(logits: Any, q: Any, offsets: Any, visits: Any, value: Any, visit_offset: float,
                    value_scale: float, flat_range: float) -> Any:
    dtype = jnp.result_type(logits, q, jnp.float32, *(() if value is None else (value,)))
    prior, completed = (jax.lax.stop_gradient(x).astype(dtype) for x in (logits, q))
    closed, owner = _segments(prior, offsets)
    segments = closed.shape[0] - 1
    live = (owner != 0) & (owner != segments - 1) & (prior != -_INF)

    def reduce(how: Any, x: Any) -> Any:
        return _reduce(how, x, owner, segments)

    most: Any = 1.0
    if visits is not None:
        count = jnp.where(live, jnp.maximum(visits, 0).astype(dtype), 0.0)
        seen = count > 0
        total = reduce(jax.ops.segment_sum, count)
        most = jnp.maximum(reduce(jax.ops.segment_max, count), 0.0)[owner]
        top = reduce(jax.ops.segment_max, jnp.where(seen, prior, -_INF))
        weight = jnp.where(seen, jnp.exp(prior - top[owner]), 0.0)
        least = reduce(jax.ops.segment_min, jnp.where(seen, completed, _INF))
        above = jnp.where(seen, completed - least[owner], 0.0)
        mean = least + reduce(jax.ops.segment_sum, weight * above) / reduce(jax.ops.segment_sum, weight)
        value = jax.lax.stop_gradient(value).astype(dtype)
        value = jnp.concatenate((jnp.zeros(1, dtype), value, jnp.zeros(1, dtype)))  # by the segments of _segments
        mixed = jnp.where(total > 0, (value + total * mean) / (1 + total), value)
        completed = jnp.where(seen, completed, mixed[owner])
    low = reduce(jax.ops.segment_min, jnp.where(live, completed, _INF))
    high = reduce(jax.ops.segment_max, jnp.where(live, completed, -_INF))
    span = high - low
    flat = span <= flat_range * jnp.maximum(jnp.abs(low), jnp.abs(high))
    span, flat, low = span[owner], flat[owner], low[owner]
    scaled = jnp.where(span < _INF, jnp.where(flat, 0.0, (completed - low) / span), math.nan)
    sigma = (visit_offset + most) * value_scale * scaled
    return segment_log_softmax(jnp.where(live, jnp.where(prior == _INF, math.nan, prior + sigma), -_INF), offsets)


def segment_argmax(values: Any, offsets: Any) -> Any:
    size = values.shape[0]
    closed, owner = _segments(values, offsets)
    segments = closed.shape[0] - 1
    keys = _descending(_single(jax.lax.stop_gradient(values)))
    least = _reduce(jax.ops.segment_min, keys, owner, segments)
    slots = jnp.where(keys == least[owner], jnp.arange(size), size)
    first = _reduce(jax.ops.segment_min, slots, owner, segments)
    nan, minus_inf = _descending(jnp.array([math.nan, -_INF], _single(values).dtype))
    return _index(jnp.where((nan < least) & (least < minus_inf), first - closed[:-1], -1)[1:-1])


def _descending(x: Any) -> Any:
    """Integers in the opposite order of the float32 or float64 x: equal for the two zeros, and least for a NaN. They
    come from the bits alone, as XLA's float operations on the CPU take subnormal numbers for zeros."""
    kind, bits, infinity = (jnp.int32, 32, 0xFF << 23) if x.dtype == jnp.float32 else (jnp.int64, 64, 0x7FF << 52)
    largest = kind((1 << (bits - 1)) - 1)
    raw = jax.lax.bitcast_convert_type(x, kind)
    magnitude = raw & largest
    raw = jnp.where(magnitude == 0, kind(0), raw ^ ((raw >> (bits - 1)) & largest))
    return ~jnp.where(magnitude > infinity, largest, raw)


def segment_topk(values: Any, offsets: Any, k: int) -> tuple[Any, Any]:
    size = values.shape[0]
    closed, owner = _segments(values, offsets)
    keys = _descending(jax.lax.stop_gradient(_single(values)))
    order = jax.lax.sort((owner, keys, jnp.arange(size)), num_keys=3)[2]
    # a further entry of -inf stands for the slots that a segment does not fill
    order = jnp.concatenate((order, jnp.full(1, size, order.dtype)))
    values = jnp.concatenate((values, jnp.full(1, -_INF, values.dtype)))
    starts = closed[1:-2, None]
    inside = jnp.arange(k) < (closed[2:-1, None] - starts)
    slots = order[jnp.where(inside, starts + jnp.arange(k), size)]
    best = values[slots]
    return best, _index(jnp.where(best > -_INF, slots - starts, -1))


def segment_take(values: Any, offsets: Any, index: Any, fill: float) -> Any:
    size = values.shape[0]
    cut = jnp.clip(offsets, 0, size)
    starts, lengths = cut[:-1], jnp.diff(cut)
    if index.ndim == 2:
        starts, lengths = starts[:, None], lengths[:, None]
    if size == 0:  # an entry for the filled rows to point at
        values = jnp.zeros((1, *values.shape[1:]), values.dtype)
    inside = (index >= 0) & (index < lengths)
    taken = values[jnp.where(inside, starts + index, 0)]
    return jnp.where(inside.reshape(*index.shape, *(1,) * (values.ndim - 1)), taken, jnp.array(fill, values.dtype))


def segment_unique(keys: Any, offsets: Any) -> tuple[Any, Any]:
    size = keys.shape[0]
    closed, owner = _segments(keys, offsets)
    slots = jnp.arange(size)
    columns = (keys,) if keys.ndim == 1 else tuple(keys[:, i] for i in range(keys.shape[1]))
    *ordered, order = jax.lax.sort((owner, *columns, slots), num_keys=len(columns) + 2)
    new = jnp.zeros(size, bool)
    for column in ordered:
        new = new | (column != jnp.roll(column, 1))
    starts = jax.lax.cummax(jnp.where(new, slots, 0))  # the first run starts at 0 whatever new[0] is
    first = jnp.zeros_like(order).at[order].set(order[starts], unique_indices=True)
    inside = (owner > 0) & (owner < closed.shape[0] - 2)
    return _index(jnp.where(inside, first - closed[owner], -1)), inside & (first == slots)


def segment_pad(offsets: Any, width: int, size: Optional[int]) -> tuple[Any, Any, Any]:
    cut = offsets if size is None else jnp.clip(offsets, 0, size)
    slots = jnp.arange(width)
    lengths = jnp.diff(cut)
    mask = slots < lengths[:, None]
    return _index(jnp.where(mask, cut[:-1, None] + slots, 0)), mask, jnp.diff(offsets) > jnp.minimum(lengths, width)


# ------------------------------------------------------------------------------------------------ sampling

# 64-bit integers are pairs of uint32 words (high, low), as JAX has no uint64 without x64.


def _add(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    low = a[1] + b[1]
    return a[0] + b[0] + (low < a[1]).astype(jnp.uint32), low


def _draw_weights(level: Any) -> Any:
    """``mymyr.rl._segments.draw_weights`` of uint32 levels."""
    fraction = (level & jnp.uint32((1 << FRACTION_BITS) - 1)) << (32 - FRACTION_BITS)
    weight = jnp.uint32(EXP2[-1])
    for c in reversed(EXP2[:-1]):
        weight = jnp.uint32(c) - rng.mulhilo32(weight, fraction)[0]
    shift = level >> FRACTION_BITS
    return jnp.where(shift < 32, weight >> (shift & 31), jnp.uint32(0))


def _through(weights: Any) -> tuple[Any, int]:
    """Cumulative sums of uint32 weights [T], from 0, as uint32 [T + 1, D] of their D digits, and the bits of a digit:
    as many as keep a sum of T digits below 2**32."""
    bits = 32 - max(weights.shape[0] - 1, 0).bit_length()
    digits = jnp.stack([(weights >> s) & jnp.uint32((1 << bits) - 1) if bits < 32 else weights
                        for s in range(0, 32, bits)], axis=1)
    return jnp.concatenate((jnp.zeros((1, digits.shape[1]), jnp.uint32), jnp.cumsum(digits, axis=0))), bits


def _pair(digits: Any, bits: int) -> tuple[Any, Any]:
    """The 64-bit value of digit sums [..., D]."""
    total = (jnp.uint32(0), digits[..., 0])
    for d in range(1, digits.shape[-1]):
        shift = d * bits
        total = _add(total, (digits[..., d] >> (32 - shift), digits[..., d] << shift))
    return total


def _halves(draws: Any) -> Any:
    """Integer draw counters [G] as uint32 [G, 2] (low, high); [G, 2] ones as they are."""
    if draws.ndim == 2:
        return draws
    shift = 32 if draws.dtype.itemsize == 8 else 31  # the sign of a signed 32-bit counter
    high = jnp.zeros_like(draws) if draws.dtype == jnp.uint32 else draws >> shift
    return jnp.stack((draws.astype(jnp.uint32), high.astype(jnp.uint32)), axis=-1)


def segment_sample(logits: Any, offsets: Any, seed: Any, env_ids: Any, draws: Any) -> Any:
    x = _single(jax.lax.stop_gradient(logits))
    closed, owner = _segments(x, offsets)
    segments = closed.shape[0] - 1
    distance = _reduce(jax.ops.segment_max, x, owner, segments)[owner] - x
    distance = jnp.where(distance < CUTOFF, distance, CUTOFF)  # a NaN too
    through, bits = _through(_draw_weights((distance * SCALE).astype(jnp.uint32)))
    before = through[closed[:-1]]
    total = _pair(through[closed[1:]] - before, bits)
    word = rng.block(key_seed(seed), env_ids.astype(jnp.uint32), _halves(draws), rng.PURPOSE_POLICY)[0]
    word = jnp.concatenate((jnp.zeros(1, jnp.uint32), word, jnp.zeros(1, jnp.uint32)))
    # floor(word * total / 2**32)
    target = _add(rng.mulhilo32(word, total[0]), (jnp.uint32(0), rng.mulhilo32(word, total[1])[0]))
    high, low = _pair(through[1:] - before[owner], bits)
    skipped = (high < target[0][owner]) | ((high == target[0][owner]) & (low <= target[1][owner]))
    chosen = _reduce(jax.ops.segment_sum, skipped.astype(jnp.int32), owner, segments)
    return _index(jnp.where((total[0] | total[1]) > 0, chosen, -1)[1:-1])


# ------------------------------------------------------------------------------------------------ advantages, popcount


def gae(rewards: Any, values: Any, terminated: Any, truncated: Any, final_values: Any, gamma: float,
        lam: float) -> tuple[Any, Any]:
    dtype = jnp.result_type(rewards, values, final_values, jnp.float32)
    rewards, values, final_values = (x.astype(dtype) for x in (rewards, values, final_values))
    following = jnp.where(truncated, final_values, jnp.concatenate((values[1:], final_values[-1:])))
    advantages = rewards + gamma * jnp.where(terminated, 0.0, following) - values
    carry = (gamma * lam) * (~(terminated | truncated))[:-1].astype(dtype)
    # row t holds the terms of the rows from t to t + span - 1 and carry[t] is the factor of row t + span, so a doubling
    # of the span takes the place of a loop over the steps
    span = 1
    while span < rewards.shape[0]:
        if span > 1:
            carry = carry[: -(span // 2)] * carry[span // 2 :]
        advantages = jnp.concatenate((advantages[:-span] + carry * advantages[span:], advantages[-span:]))
        span *= 2
    return advantages, advantages + values


def popcount(x: Any) -> Any:
    return jax.lax.population_count(x).astype(jnp.int32)
