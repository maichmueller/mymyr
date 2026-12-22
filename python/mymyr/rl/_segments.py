"""Policy helpers over ragged action sets: segment reductions, counter-based sampling, padding, advantages, popcount.

The states of a batch have different numbers of actions, so a policy's scores are one flat array ``values`` [T] with
CSR ``offsets`` [G + 1]: state g owns ``values[offsets[g]:offsets[g + 1]]``. NumPy arrays run here, torch tensors in
:mod:`mymyr.rl.torch._segments` and JAX arrays in :mod:`mymyr.rl.jax._segments`; the indices are equal in all of them,
the floats up to rounding.
"""

import math
import operator
from typing import Any, NamedTuple, Optional

import numpy as np

from mymyr.rl._ops import _framework

__all__ = ["PaddedSegments", "gae", "popcount", "segment_argmax", "segment_entropy", "segment_log_softmax",
           "segment_logsumexp", "segment_max", "segment_pad", "segment_sample", "segment_topk"]

_FLOATS = ("float16", "bfloat16", "float32", "float64")
_OFFSETS = ("int32", "int64")
_IDS = ("int32", "int64", "uint32", "uint64")
_WORDS = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")


class PaddedSegments(NamedTuple):
    """The entries of each segment as a row of ``width`` slots: ``index`` int64 [G, W], the position of the entry in
    the flat arrays (0 where ``mask`` is False), ``mask`` bool [G, W], and ``overflow`` bool [G], the segments with
    more than W entries, whose first W are listed."""

    index: Any
    mask: Any
    overflow: Any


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


def _typed(function: str, name: str, x: Any, dtypes: tuple[str, ...], shape: str, fits: bool) -> None:
    if not fits or _dtype(x) not in dtypes:
        raise ValueError(f"mymyr: {function}: '{name}' must be {' / '.join(dtypes)} {shape}, not {_dtype(x)} "
                         f"{list(x.shape)}")


def _check(function: str, values: Any, offsets: Any, name: str = "values") -> str:
    """The framework of flat ``values`` [T] and ``offsets`` [G + 1], checked."""
    fw = _framework(values)
    _same_framework(function, fw, name, values, offsets=offsets)
    _typed(function, name, values, _FLOATS, "[T]", values.ndim == 1)
    _typed(function, "offsets", offsets, _OFFSETS, "[G + 1]", offsets.ndim == 1 and offsets.shape[0] >= 1)
    return fw


def _count(function: str, name: str, value: Any, least: int = 1) -> int:
    try:
        n = operator.index(value)
    except TypeError:
        raise TypeError(f"mymyr: {function}: {name} must be an int, not {type(value).__name__}") from None
    if n < least:
        raise ValueError(f"mymyr: {function}: {name} must be at least {least}, not {n}")
    return n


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


def segment_pad(offsets: Any, width: int, *, size: Optional[int] = None) -> PaddedSegments:
    """The segments as rows of ``width`` slots, for models that need a rectangular batch: ``(index int64 [G, W], mask
    bool [G, W], overflow bool [G])`` (:class:`PaddedSegments`). ``x[index]`` is [G, W, ...] for flat arrays x [T, ...]
    with at least one entry; mask what ``mask`` does not cover. ``size`` is the number of entries the flat arrays hold:
    offsets past it are cut to it, so the index of an overflowed expansion stays inside its arrays."""
    fw = _framework(offsets)
    _typed("segment_pad", "offsets", offsets, _OFFSETS, "[G + 1]", offsets.ndim == 1 and offsets.shape[0] >= 1)
    width = _count("segment_pad", "width", width)
    if size is not None:
        size = _count("segment_pad", "size", size, 0)
    if fw != "numpy":
        return PaddedSegments(*_module(fw).segment_pad(offsets, width, size))
    cut, lengths = _cut(offsets, np.iinfo(np.int64).max if size is None else size)
    slots = np.arange(width)
    mask = slots < lengths[:, None]
    return PaddedSegments(np.where(mask, cut[:-1, None] + slots, 0), mask, lengths > width)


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
    environments (``BatchedEnv.draws``; ``EnvState.draws``), whose steps advance the counters; the same (seed, env id,
    draw) gives the same bits again. ``seed`` is an int (JAX: or a key, as ``Env.step`` takes it), ``env_ids`` an
    integer array [G] of 32-bit ids, ``draws`` an integer array [G] (JAX: or uint32 [G, 2], low and high halves).

    The result is the same on NumPy, on torch and JAX and on every device for the same logits. Each entry is drawn with
    its softmax probability up to the rounding of float32 logits: entries less likely than about 2**-31 times the
    segment's most likely one are never drawn. Not differentiable."""
    fw = _check("segment_sample", logits, offsets, "logits")
    _same_framework("segment_sample", fw, "logits", logits, env_ids=env_ids, draws=draws)
    g = offsets.shape[0] - 1
    _typed("segment_sample", "env_ids", env_ids, _IDS, f"[{g}]", tuple(env_ids.shape) == (g,))
    if fw == "jax" and draws.ndim == 2:
        _typed("segment_sample", "draws", draws, ("uint32",), f"[{g}, 2]", tuple(draws.shape) == (g, 2))
    else:
        _typed("segment_sample", "draws", draws, _IDS, f"[{g}]", tuple(draws.shape) == (g,))
    if fw == "jax":
        return _module(fw).segment_sample(logits, offsets, seed, env_ids, draws)
    try:
        seed = operator.index(seed) & 0xFFFFFFFFFFFFFFFF
    except TypeError:
        raise TypeError(f"mymyr: segment_sample: seed must be an int, not {type(seed).__name__}") from None
    if fw == "torch":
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
    return np.asarray(_rl_torch.philox(counters.astype(np.uint32), seed))[:, 0].astype(np.int64)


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
    _typed("gae", "rewards", rewards, _FLOATS, "[K, N]", rewards.ndim == 2)
    shape = tuple(rewards.shape)
    for name, x in (("values", values), ("final_values", final_values)):
        _typed("gae", name, x, _FLOATS, str(list(shape)), tuple(x.shape) == shape)
    for name, x in (("terminated", terminated), ("truncated", truncated)):
        _typed("gae", name, x, ("bool",), str(list(shape)), tuple(x.shape) == shape)
    gamma, lam = float(gamma), float(lam)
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
    _typed("popcount", "x", x, _WORDS, "[...]", True)
    if fw != "numpy":
        return _module(fw).popcount(x)
    return np.bitwise_count(x.view(x.dtype.str.replace("i", "u"))).astype(np.int32)
