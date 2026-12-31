"""Policy helpers over ragged action sets: segment reductions, improved policies, counter-based sampling, padding,
advantages, popcount.

The states of a batch have different numbers of actions, so a policy's scores are one flat array ``values`` [T] with
CSR ``offsets`` [G + 1]: state g owns ``values[offsets[g]:offsets[g + 1]]``. NumPy arrays run here, torch tensors in
:mod:`mymyr.rl.torch._segments` and JAX arrays in :mod:`mymyr.rl.jax._segments`; the indices are equal in all of them,
the floats up to rounding.
"""

import math
import numbers
import sys
from typing import Any, NamedTuple, Optional

import numpy as np

from mymyr.rl._ops import _framework

__all__ = ["PaddedSegments", "UniqueEntries", "gae", "popcount", "segment_argmax", "segment_entropy", "segment_improve",
           "segment_log_softmax", "segment_logsumexp", "segment_max", "segment_pad", "segment_sample", "segment_take",
           "segment_topk", "segment_unique"]

_FLOATS = ("float16", "bfloat16", "float32", "float64")
_OFFSETS = ("int32", "int64")
_IDS = ("int32", "int64", "uint32", "uint64")
_WORDS = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
_ENTRIES = (*_FLOATS, *_WORDS, "bool")


class PaddedSegments(NamedTuple):
    """The entries of each segment as a row of ``width`` slots: ``index`` int64 [G, W], the position of the entry in
    the flat arrays (0 where ``mask`` is False), ``mask`` bool [G, W], and ``overflow`` bool [G], the segments that are
    not listed as a whole: of more than W entries, or with entries that the flat arrays do not hold."""

    index: Any
    mask: Any
    overflow: Any


class UniqueEntries(NamedTuple):
    """The entries of each segment without repeated keys: ``index`` int64 [T], the position within the segment of the
    first entry with the key of this one (its own position if it is the first, -1 outside every segment), and ``mask``
    bool [T], the entries that are the first with their key."""

    index: Any
    mask: Any


# ------------------------------------------------------------------------------------------------ arguments


def _dtype(x: Any) -> str:
    return str(x.dtype).removeprefix("torch.")


def _same_framework(function: str, fw: str, like: str, x: Any, **arrays: Any) -> None:
    for name, a in arrays.items():
        if _framework(a) != fw:
            raise TypeError(f"mymyr: {function}: '{name}' must be an array of the framework of '{like}' ({fw}), not "
                            f"{type(a).__name__}")
        if fw == "torch" and a.device != x.device:
            raise ValueError(f"mymyr: {function}: '{name}' is on {a.device}, '{like}' on {x.device}")


def _typed(function: str, name: str, x: Any, dtypes: tuple[str, ...], fits: bool, shape: str, *sizes: Any) -> None:
    """ValueError unless x has one of the dtypes and ``fits`` ``shape``, whose ``{}`` stand for ``sizes``: they are
    formatted for the error only, as torch.compile traces no text of a dynamic size."""
    if not fits or _dtype(x) not in dtypes:
        raise ValueError(f"mymyr: {function}: '{name}' must be {' / '.join(dtypes)} {shape.format(*sizes)}, not "
                         f"{_dtype(x)} {list(x.shape)}")


def _check(function: str, values: Any, offsets: Any, name: str = "values") -> str:
    """The framework of flat ``values`` [T] and ``offsets`` [G + 1], checked."""
    fw = _framework(values)
    _same_framework(function, fw, name, values, offsets=offsets)
    _typed(function, name, values, _FLOATS, values.ndim == 1, "[T]")
    _check_offsets(function, offsets)
    return fw


def _check_offsets(function: str, offsets: Any) -> None:
    _typed(function, "offsets", offsets, _OFFSETS, offsets.ndim == 1 and offsets.shape[0] >= 1, "[G + 1]")


def _integer(function: str, name: str, value: Any) -> int:
    """``value`` as an int. An array is refused, because to read one from a device would wait for it."""
    if isinstance(value, np.integer):
        return int(value)
    if not isinstance(value, int):
        raise TypeError(f"mymyr: {function}: {name} must be an int, not {type(value).__name__}")
    return value


def _count(function: str, name: str, value: Any, least: int = 1) -> int:
    torch = sys.modules.get("torch")
    if torch is None or not isinstance(value, torch.SymInt):  # a dynamic size of a traced tensor stays one
        value = _integer(function, name, value)
    if value < least:
        raise ValueError(f"mymyr: {function}: {name} must be at least {least}, not {value}")
    return value


def _number(function: str, name: str, value: Any) -> float:
    if not isinstance(value, numbers.Real):
        raise TypeError(f"mymyr: {function}: {name} must be a number, not {type(value).__name__}")
    return float(value)


def _module(fw: str) -> Any:
    if fw == "torch":
        from mymyr.rl.torch import _segments
    else:
        from mymyr.rl.jax import _segments
    return _segments


# ------------------------------------------------------------------------------------------------ NumPy segments


def _cut(offsets: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(offsets, lengths) int64 of the segments inside an array of ``size`` entries."""
    cut = np.clip(offsets.astype(np.int64), 0, size)
    lengths = np.diff(cut)
    if (lengths < 0).any():
        raise ValueError("mymyr: 'offsets' must not decrease")
    return cut, lengths


def _reduce(ufunc: np.ufunc, x: np.ndarray, cut: np.ndarray, lengths: np.ndarray, empty: float) -> np.ndarray:
    out = np.full(len(lengths), empty, x.dtype)
    some = lengths > 0
    if some.any():
        out[some] = ufunc.reduceat(x[: cut[-1]], cut[:-1][some])
    return out


def _owner(lengths: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(lengths)), lengths)


def _single(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) if x.dtype == np.float16 else x


def _normalized(values: np.ndarray, offsets: np.ndarray) -> tuple:
    """The parts of a softmax: the offsets and lengths, each entry's distance to its segment's largest value (entries
    of the segments only), that value (0 where it is not finite) and the logarithm of the sum of the exponentials of
    the distances (0 for a segment without mass), and which segments have no mass."""
    x = _single(values)
    cut, lengths = _cut(offsets, len(x))
    top = _reduce(np.maximum, x, cut, lengths, -math.inf)
    top = np.where(np.isfinite(top), top, x.dtype.type(0))
    distance = x[cut[0] : cut[-1]] - top[_owner(lengths)]
    mass = _reduce(np.add, np.exp(distance), cut - cut[0], lengths, 0.0)
    empty = mass == 0
    return cut, lengths, distance, top, np.log(np.where(empty, x.dtype.type(1), mass)), empty


def segment_max(values: Any, offsets: Any) -> Any:
    """The largest value of each segment [G], -inf for an empty one. Differentiable: entries that share the largest
    value share the gradient equally."""
    fw = _check("segment_max", values, offsets)
    if fw != "numpy":
        return _module(fw).segment_max(values, offsets)
    return _reduce(np.maximum, values, *_cut(offsets, len(values)), -math.inf)


def segment_logsumexp(values: Any, offsets: Any) -> Any:
    """``log(sum(exp(values)))`` of each segment [G], -inf for one that is empty or all -inf. Differentiable (the
    gradient is the segment's softmax). Half-precision values are summed and returned as float32."""
    fw = _check("segment_logsumexp", values, offsets)
    if fw != "numpy":
        return _module(fw).segment_logsumexp(values, offsets)
    with np.errstate(all="ignore"):
        *_, top, log_mass, empty = _normalized(values, offsets)
        return np.where(empty, top.dtype.type(-math.inf), top + log_mass)


def segment_log_softmax(values: Any, offsets: Any) -> Any:
    """The log-probabilities [T] of the softmax over each segment. An entry of -inf has log-probability -inf, also when
    its whole segment has none above; so do the entries outside every segment. Differentiable, with zero gradient for
    the entries outside. Half-precision values are normalized and returned as float32."""
    fw = _check("segment_log_softmax", values, offsets)
    if fw != "numpy":
        return _module(fw).segment_log_softmax(values, offsets)
    with np.errstate(all="ignore"):
        cut, lengths, distance, _, log_mass, _ = _normalized(values, offsets)
        out = np.full(len(values), -math.inf, distance.dtype)
        out[cut[0] : cut[-1]] = distance - log_mass[_owner(lengths)]
    return out


def segment_entropy(logits: Any, offsets: Any) -> Any:
    """The entropy (in nats) of the softmax over each segment [G]; 0 for a segment that is empty or all -inf.
    Differentiable. Half-precision logits give float32."""
    fw = _check("segment_entropy", logits, offsets, "logits")
    if fw != "numpy":
        return _module(fw).segment_entropy(logits, offsets)
    with np.errstate(all="ignore"):
        cut, lengths, distance, _, log_mass, _ = _normalized(logits, offsets)
        log_p = distance - log_mass[_owner(lengths)]
        log_p = np.where(log_p == -math.inf, log_p.dtype.type(0), log_p)
        return _reduce(np.add, -log_p * np.exp(log_p), cut - cut[0], lengths, 0.0)


def segment_argmax(values: Any, offsets: Any) -> Any:
    """The position of the largest value within each segment, int64 [G]: the lowest one on ties, and -1 for a segment
    that is empty, all -inf or holds a NaN."""
    fw = _check("segment_argmax", values, offsets)
    if fw != "numpy":
        return _module(fw).segment_argmax(values, offsets)
    cut, lengths = _cut(offsets, len(values))
    top = _reduce(np.maximum, values, cut, lengths, -math.inf)
    x = values[cut[0] : cut[-1]]
    slots = np.where(x == top[_owner(lengths)], np.arange(len(x)), len(x))
    first = np.full(len(lengths), 0, np.int64)
    some = lengths > 0
    if some.any():
        first[some] = np.minimum.reduceat(slots, (cut[:-1] - cut[0])[some])
    return np.where(top > -math.inf, first - (cut[:-1] - cut[0]), -1)


def segment_topk(values: Any, offsets: Any, k: int) -> tuple[Any, Any]:
    """The ``k`` largest values of each segment in descending order: ``(values [G, k], index int64 [G, k])``, with the
    positions within the segment. Ties are in ascending position, a NaN comes before every number. Slots past the
    segment's entries hold -inf; the index of a value of -inf or NaN is -1. The values are differentiable."""
    fw = _check("segment_topk", values, offsets)
    k = _count("segment_topk", "k", k)
    if fw != "numpy":
        return _module(fw).segment_topk(values, offsets, k)
    cut, lengths = _cut(offsets, len(values))
    x = values[cut[0] : cut[-1]]
    order = np.lexsort((-x, ~np.isnan(x), _owner(lengths)))
    starts = cut[:-1, None] - cut[0]
    at = starts + np.arange(k)
    inside = np.arange(k) < lengths[:, None]
    slots = np.append(order, 0)[np.where(inside, at, 0)]
    best = np.where(inside, np.append(x, x.dtype.type(0))[slots], x.dtype.type(-math.inf))
    return best, np.where(best > -math.inf, slots - starts, -1)


def _fill(dtype: str, fill: Any) -> float:
    if dtype in _FLOATS:
        return _number("segment_take", "fill", fill)
    fill = _integer("segment_take", "fill", fill)
    bits = 1 if dtype == "bool" else int(dtype.lstrip("uint"))
    least, most = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if dtype.startswith("int") else (0, (1 << bits) - 1)
    if not least <= fill <= most:
        raise ValueError(f"mymyr: segment_take: fill must be in [{least}, {most}] for {dtype} values, not {fill}")
    return fill


def segment_take(values: Any, offsets: Any, index: Any, fill: float = 0) -> Any:
    """The entries of ``values`` [T, ...] at positions within the segments, ``values[offsets[g] + index[g]]``: [G, ...]
    for an ``index`` [G] as :func:`segment_sample` and :func:`segment_argmax` return it, [G, K, ...] for one [G, K] as
    :func:`segment_topk` returns it (int32 or int64).

    ``fill`` stands where a segment has no such entry: the index is negative, or past the entries that the segment has
    in ``values``. So every index gives a result, also for states without actions, for ``values`` without entries and
    for offsets past their end, and none reads an entry of another segment. ``values`` are floats, integers or bools
    (for the last two ``fill`` is an int of their range). Differentiable in ``values``; a filled row has no gradient."""
    fw = _framework(values)
    _same_framework("segment_take", fw, "values", values, offsets=offsets, index=index)
    _typed("segment_take", "values", values, _ENTRIES, values.ndim >= 1, "[T, ...]")
    _check_offsets("segment_take", offsets)
    g = offsets.shape[0] - 1
    _typed("segment_take", "index", index, _OFFSETS, index.ndim in (1, 2) and index.shape[0] == g, "[{0}] or [{0}, K]",
           g)
    fill = _fill(_dtype(values), fill)
    if fw != "numpy":
        return _module(fw).segment_take(values, offsets, index, fill)
    cut, lengths = _cut(offsets, len(values))
    if index.ndim == 2:
        cut, lengths = cut[:, None], lengths[:, None]
    inside = (index >= 0) & (index < lengths)
    out = np.full((*index.shape, *values.shape[1:]), fill, values.dtype)
    out[inside] = values[(cut[:-1] + index)[inside]]
    return out


def segment_unique(keys: Any, offsets: Any) -> UniqueEntries:
    """The entries of each segment that repeat the key of an earlier one: ``(index int64 [T], mask bool [T])``
    (:class:`UniqueEntries`). ``index`` is the position within the segment of the first entry with the same key, and
    ``mask`` marks these first entries, one for each key of a segment. Entries outside every segment have -1 and False.

    ``keys`` are integers [T], or [T, K] for keys of K words: the colours of :mod:`mymyr.encoding.wl`, successor rows,
    labels. With the colours of the actions, ``mask`` keeps one of the actions that the refinement does not tell
    apart, and ``segment_take(index, offsets, at)`` is the one that stands for the entry at position ``at`` of a
    segment of ``keys`` (over the targets of an encoding a target slot, not the index that ``step`` takes)."""
    fw = _framework(keys)
    _same_framework("segment_unique", fw, "keys", keys, offsets=offsets)
    _typed("segment_unique", "keys", keys, _WORDS, keys.ndim == 1 or (keys.ndim == 2 and keys.shape[1] >= 1),
           "[T] or [T, K]")
    _check_offsets("segment_unique", offsets)
    if fw != "numpy":
        return UniqueEntries(*_module(fw).segment_unique(keys, offsets))
    cut, lengths = _cut(offsets, len(keys))
    x = keys[cut[0] : cut[-1]].reshape(-1, 1 if keys.ndim == 1 else keys.shape[1])
    owner = _owner(lengths)
    order = np.lexsort((*x.T[::-1], owner))
    new = np.ones(len(x), bool)
    new[1:] = (owner[order[1:]] != owner[order[:-1]]) | (x[order[1:]] != x[order[:-1]]).any(1)
    first = np.empty(len(x), np.int64)
    first[order] = order[np.maximum.accumulate(np.where(new, np.arange(len(x)), 0))]
    index, mask = np.full(len(keys), -1, np.int64), np.zeros(len(keys), bool)
    index[cut[0] : cut[-1]] = first - (cut[:-1] - cut[0])[owner]
    mask[cut[0] : cut[-1]] = first == np.arange(len(x))
    return UniqueEntries(index, mask)


def segment_pad(offsets: Any, width: int, *, size: Optional[int] = None) -> PaddedSegments:
    """The segments as rows of ``width`` slots, for models that need a rectangular batch: ``(index int64 [G, W], mask
    bool [G, W], overflow bool [G])`` (:class:`PaddedSegments`). ``x[index]`` is [G, W, ...] for flat arrays x [T, ...]
    with at least one entry; mask what ``mask`` does not cover. ``size`` is the number of entries the flat arrays hold:
    offsets past it are cut to it, so the index of an overflowed expansion stays inside its arrays. ``overflow`` marks
    every segment with fewer slots in use than the offsets count entries, because of the width or of the size."""
    fw = _framework(offsets)
    _check_offsets("segment_pad", offsets)
    width = _count("segment_pad", "width", width)
    if size is not None:
        size = _count("segment_pad", "size", size, 0)
    if fw != "numpy":
        return PaddedSegments(*_module(fw).segment_pad(offsets, width, size))
    cut, lengths = _cut(offsets, np.iinfo(np.int64).max if size is None else size)
    slots = np.arange(width)
    mask = slots < lengths[:, None]
    listed = np.minimum(lengths, width)
    return PaddedSegments(np.where(mask, cut[:-1, None] + slots, 0), mask, np.diff(offsets.astype(np.int64)) > listed)


# ------------------------------------------------------------------------------------------------ improved policies

# Q values of a segment whose range is at most this share of their larger magnitude count as equal: rounding errors
# must not be scaled up to a preference. For half precision it is one unit in the last place of the type
FLAT_RANGE = 2.0**-16
HALF_EPS = {"float16": 2.0**-10, "bfloat16": 2.0**-7}


def _flat_range(*arrays: Any) -> float:
    """The share of FLAT_RANGE for values that come from these arrays: by their dtypes alone, so nothing is read."""
    return max([FLAT_RANGE, *(HALF_EPS.get(_dtype(x), 0.0) for x in arrays if x is not None)])


def segment_improve(logits: Any, q: Any, offsets: Any, visits: Any = None, value: Any = None, *,
                    visit_offset: float = 50.0, value_scale: float = 0.1) -> Any:
    """The improved policy of Gumbel MuZero over each segment, as log-probabilities [T]: the softmax of
    ``logits + sigma(completed q)`` (Danihelka, Guez, Schrittwieser, Silver: "Policy improvement by planning with
    Gumbel", ICLR 2022, equations 8, 10, 11 and 33).

    ``logits`` [T] are the prior policy's scores and ``q`` [T] the values of the actions. ``visits`` int [T] (int32 or
    int64) says how often each action was tried; None means once each, so that ``q`` holds a value for every action.
    A negative count counts as 0. With ``visits`` the float array ``value`` [G], the value of each state itself, is
    needed, and an action without a visit is completed with the mixed value (``value`` plus the number of the
    segment's visits times the mean ``q`` of its visited actions, weighted by their prior probabilities), divided by
    1 + that number; its own ``q`` is not read.
    The completed values of a segment are scaled to [0, 1] by their smallest and largest, and count as equal (all 0)
    when their range is at most 2**-16 of their larger magnitude, so that equal values leave the prior as it is. Where
    ``q`` or ``value`` is half precision, that share is one unit in the last place of the type (2**-10 for float16,
    2**-7 for bfloat16): compute them in float32 to keep finer differences.
    ``sigma`` multiplies them by ``(visit_offset + the largest visit count of the segment) * value_scale``.

    An entry whose logit is -inf is masked: neither its ``q`` nor its visits are read, and its log-probability is -inf,
    as is that of every entry outside every segment. A NaN or infinite value that is read (a logit of NaN or +inf, a
    ``q`` or a ``value`` that is not finite) makes its segment NaN. The result is in the widest dtype of ``logits``,
    ``q`` and ``value`` (at least float32). It is a training target and has no gradient."""
    function = "segment_improve"
    fw = _check(function, logits, offsets, "logits")
    _same_framework(function, fw, "logits", logits, q=q)
    t, g = logits.shape[0], offsets.shape[0] - 1
    _typed(function, "q", q, _FLOATS, q.ndim == 1 and q.shape[0] == t, "[{}]", t)
    if visits is None:
        if value is not None:
            raise ValueError(f"mymyr: {function}: 'value' completes the actions without a visit: pass 'visits' too, "
                             "or leave 'value' out")
    else:
        if value is None:
            raise ValueError(f"mymyr: {function}: pass 'value' with 'visits', the value [G] of each segment's state")
        _same_framework(function, fw, "logits", logits, visits=visits, value=value)
        _typed(function, "visits", visits, _OFFSETS, visits.ndim == 1 and visits.shape[0] == t, "[{}]", t)
        _typed(function, "value", value, _FLOATS, value.ndim == 1 and value.shape[0] == g, "[{}]", g)
    visit_offset = _number(function, "visit_offset", visit_offset)
    value_scale = _number(function, "value_scale", value_scale)
    for name, x in (("visit_offset", visit_offset), ("value_scale", value_scale)):
        if not 0.0 <= x < math.inf:
            raise ValueError(f"mymyr: {function}: {name} must be finite and at least 0, not {x}")
    flat_range = _flat_range(q, value)
    if fw != "numpy":
        return _module(fw).segment_improve(logits, q, offsets, visits, value, visit_offset, value_scale, flat_range)
    dtype = np.result_type(logits.dtype, q.dtype, np.float32, *([] if value is None else [value.dtype]))
    cut, lengths = _cut(offsets, t)
    owner, starts = _owner(lengths), cut - cut[0]
    held = slice(cut[0], cut[-1])
    prior, completed = logits[held].astype(dtype), q[held].astype(dtype)
    live = prior != -math.inf
    out = np.full(t, -math.inf, dtype)

    def reduce(ufunc: np.ufunc, x: np.ndarray, empty: float) -> np.ndarray:
        return _reduce(ufunc, x, starts, lengths, empty)

    with np.errstate(all="ignore"):
        most: Any = 1.0
        if visits is not None:
            count = np.where(live, np.maximum(visits[held], 0).astype(dtype), dtype.type(0))
            seen = count > 0
            total, most = reduce(np.add, count, 0.0), reduce(np.maximum, count, 0.0)[owner]
            top = reduce(np.maximum, np.where(seen, prior, -math.inf), -math.inf)
            weight = np.where(seen, np.exp(prior - top[owner]), dtype.type(0))
            # as a distance from the smallest, so that the rounding of a long sum is small against the range
            least = reduce(np.minimum, np.where(seen, completed, math.inf), math.inf)
            above = np.where(seen, completed - least[owner], 0)
            mean = least + reduce(np.add, weight * above, 0.0) / reduce(np.add, weight, 0.0)
            value = value.astype(dtype)
            mixed = np.where(total > 0, (value + total * mean) / (1 + total), value)
            completed = np.where(seen, completed, mixed[owner])
        low = reduce(np.minimum, np.where(live, completed, math.inf), math.inf)
        high = reduce(np.maximum, np.where(live, completed, -math.inf), -math.inf)
        span = high - low
        flat = span <= dtype.type(flat_range) * np.maximum(np.abs(low), np.abs(high))
        span, flat, low = span[owner], flat[owner], low[owner]
        scaled = np.where(span < math.inf, np.where(flat, 0, (completed - low) / span), math.nan)
        sigma = (dtype.type(visit_offset) + most) * dtype.type(value_scale) * scaled
        out[held] = np.where(live, np.where(prior == math.inf, math.nan, prior + sigma), -math.inf)
    return segment_log_softmax(out, offsets)


# ------------------------------------------------------------------------------------------------ sampling

# A draw picks an entry by inverting the cumulative sum of integer weights, so that every framework and device picks
# the same one: the only float operations are the distance of a logit to the largest of its segment, its product with
# SCALE and the truncation to an integer, each of them exactly rounded everywhere. With x = distance * log2(e) in units
# of 2**-25, the weight is 2**31 * 2**-x, by the polynomial EXP2 for the fraction of x (relative error below 1e-7) and a
# shift by its integer part, in integers rounded down.
SCALE = 48408812.0  # log2(e) * 2**25 as a float32
CUTOFF = 32.0  # the weight of a distance of 32 is 0
FRACTION_BITS = 25
EXP2 = (2147483648, 1488514807, 515782929, 118750173, 19769301, 2029165)
WORD = 0xFFFFFFFF
PURPOSE_POLICY = 3  # rl::rng::k_policy


def draw_weights(level: Any) -> Any:
    """The weights below 2**31 + 1 of int64 ``level`` = x * 2**25 >= 0 (NumPy arrays and torch tensors)."""
    fraction = level & ((1 << FRACTION_BITS) - 1)
    weight = EXP2[-1]
    for c in reversed(EXP2[:-1]):
        weight = c - ((weight * fraction) >> FRACTION_BITS)
    return weight >> (level >> FRACTION_BITS)


def draw_below(bits: Any, total: Any) -> Any:
    """``floor(bits * total / 2**32)`` of int64 ``bits`` in [0, 2**32) and ``total`` in [0, 2**63): below ``total``."""
    return bits * (total >> 32) + (((bits * (total & WORD)) >> 32) & WORD)


def segment_sample(logits: Any, offsets: Any, *, seed: Any, env_ids: Any, draws: Any) -> Any:
    """One draw per segment from the softmax of its logits: the drawn position within the segment, int64 [G]; -1 for a
    segment without a distribution (empty, all -inf, or with a NaN or +inf). An entry of -inf is never drawn.

    The random bits of segment g are the counter-based RNG's (Philox) at (``seed``, ``env_ids[g]``, ``draws[g]``) with a
    purpose of their own, so a draw does not depend on the batch around it and never shares its bits with an
    environment's draws under the same seed. A policy passes the seed, the env ids and the draw counters of its
    environments (``BatchedEnv.seed`` and ``draws``; the key and ``EnvState.draws``), whose steps advance the counters;
    the same (seed, env id, draw) gives the same bits again. ``seed`` is an int; in torch also a 0-d int64 tensor on the
    device of the logits, and in JAX also a key, as ``Env.step`` takes it. A CUDA graph and a compiled function keep an
    int as a constant and read a tensor on every run, so a captured policy with the seed of its environment follows
    ``BatchedEnv.set_seed``. ``env_ids`` is an integer array [G] of 32-bit ids, ``draws`` an integer array [G] (JAX: or
    uint32 [G, 2], low and high halves).

    The result is the same on NumPy, on torch and JAX and on every device for the same logits. Each entry is drawn with
    its softmax probability up to the rounding of float32 logits: entries less likely than about 2**-31 times the
    segment's most likely one are never drawn. Not differentiable."""
    fw = _check("segment_sample", logits, offsets, "logits")
    _same_framework("segment_sample", fw, "logits", logits, env_ids=env_ids, draws=draws)
    g = offsets.shape[0] - 1
    _typed("segment_sample", "env_ids", env_ids, _IDS, tuple(env_ids.shape) == (g,), "[{}]", g)
    if fw == "jax" and draws.ndim == 2:
        _typed("segment_sample", "draws", draws, ("uint32",), tuple(draws.shape) == (g, 2), "[{}, 2]", g)
    else:
        _typed("segment_sample", "draws", draws, _IDS, tuple(draws.shape) == (g,), "[{}]", g)
    if fw == "torch" and isinstance(seed, sys.modules["torch"].Tensor):
        _same_framework("segment_sample", fw, "logits", logits, seed=seed)
        _typed("segment_sample", "seed", seed, ("int64",), seed.ndim == 0, "[]")
    elif fw != "jax":
        seed = _integer("segment_sample", "seed", seed)
    if fw != "numpy":
        return _module(fw).segment_sample(logits, offsets, seed, env_ids, draws)
    x = _single(logits)
    cut, lengths = _cut(offsets, len(x))
    top = _reduce(np.maximum, x, cut, lengths, -math.inf)
    x = x[cut[0] : cut[-1]]
    starts = cut - cut[0]
    with np.errstate(all="ignore"):
        distance = np.fmin(top[_owner(lengths)] - x, x.dtype.type(CUTOFF))
    through = np.concatenate([np.zeros(1, np.int64), np.cumsum(draw_weights((distance * SCALE).astype(np.int64)))])
    before = through[starts[:-1]]
    total = through[starts[1:]] - before
    chosen = np.searchsorted(through[1:], before + draw_below(_policy_bits(seed, env_ids, draws), total), side="right")
    return np.where(total > 0, chosen - starts[:-1], -1)


def _policy_bits(seed: int, env_ids: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """The first Philox word of each policy draw, as int64."""
    from mymyr._core import _rl_torch  # the native host generator

    env, draw = env_ids.astype(np.uint64), draws.astype(np.uint64)
    counters = np.stack([draw & WORD, draw >> np.uint64(32), env & WORD, np.full_like(env, PURPOSE_POLICY)], axis=1)
    return np.asarray(_rl_torch.philox(counters.astype(np.uint32), seed & 0xFFFFFFFFFFFFFFFF))[:, 0].astype(np.int64)


# ------------------------------------------------------------------------------------------------ advantages


def gae(rewards: Any, values: Any, terminated: Any, truncated: Any, final_values: Any, *, gamma: float,
        lam: float) -> tuple[Any, Any]:
    """Generalized advantage estimates (Schulman et al. 2016) of K steps of N environments that restart within the
    step: ``(advantages, returns)``, both [K, N], with ``returns = advantages + values``.

    ``values`` [K, N] are the values of the states the steps started from, ``final_values`` [K, N] the values of the
    states the steps reached, before an autoreset (``StepResult.final_states``). A step that ended its episode by
    truncation bootstraps from its final value, a terminated step from nothing; any other step from the next row of
    ``values``, and in the last row from its final value. So ``final_values`` is read where ``truncated`` is set and in
    the whole last row, where the rows of episodes that go on hold the values of the observations after the last step.
    ``terminated`` and ``truncated`` are bool [K, N]; where both are set the step is terminated.

    The result is in the widest dtype of the float arguments (at least float32) and differentiable: for a policy
    gradient, call it without gradients. ``lam=1`` gives the discounted returns, ``lam=0`` the one-step targets."""
    fw = _framework(rewards)
    _same_framework("gae", fw, "rewards", rewards, values=values, terminated=terminated, truncated=truncated,
                    final_values=final_values)
    _typed("gae", "rewards", rewards, _FLOATS, rewards.ndim == 2, "[K, N]")
    shape = tuple(rewards.shape)
    for name, x in (("values", values), ("final_values", final_values)):
        _typed("gae", name, x, _FLOATS, tuple(x.shape) == shape, "[{}, {}]", *shape)
    for name, x in (("terminated", terminated), ("truncated", truncated)):
        _typed("gae", name, x, ("bool",), tuple(x.shape) == shape, "[{}, {}]", *shape)
    gamma, lam = _number("gae", "gamma", gamma), _number("gae", "lam", lam)
    for name, x in (("gamma", gamma), ("lam", lam)):
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"mymyr: gae: {name} must be in [0, 1], not {x}")
    if fw != "numpy":
        return _module(fw).gae(rewards, values, terminated, truncated, final_values, gamma, lam)
    dtype = np.result_type(rewards.dtype, values.dtype, final_values.dtype, np.float32)
    following = np.concatenate([values[1:], final_values[-1:]]).astype(dtype)
    following = np.where(terminated, dtype.type(0), np.where(truncated, final_values.astype(dtype), following))
    advantages = rewards + gamma * following - values
    carry = np.where(terminated | truncated, dtype.type(0), dtype.type(gamma * lam))
    for t in range(shape[0] - 2, -1, -1):
        advantages[t] += carry[t] * advantages[t + 1]
    return advantages, advantages + values


# ------------------------------------------------------------------------------------------------ popcount


def popcount(x: Any) -> Any:
    """The number of set bits of each integer of ``x``, int32 in the shape of x: of its two's complement for a signed
    dtype, so state words count alike as uint64 (NumPy), int64 (torch) and uint32 halves (JAX).
    ``popcount(states & goal_pos).sum(-1)`` is the number of positive goal atoms that hold."""
    fw = _framework(x)
    _typed("popcount", "x", x, _WORDS, True, "[...]")
    if fw != "numpy":
        return _module(fw).popcount(x)
    return np.bitwise_count(x.view(x.dtype.str.replace("i", "u"))).astype(np.int32)
