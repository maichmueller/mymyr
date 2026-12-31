"""The policy helpers of :mod:`mymyr.rl` (``mymyr.rl._segments``) on torch tensors.

They are compositions of torch operations on the tensors' device: they differentiate, trace under ``torch.compile``
and capture into CUDA graphs. None of them waits for the device, and whatever the offsets hold, no index leaves its
tensor. Segments are reduced by ``torch.segment_reduce``, which needs no segment ids and, unlike a scatter, does not
contend for the elements of long segments.
"""

import math

import torch
from torch import Tensor

from mymyr.rl._segments import CUTOFF, SCALE, draw_below, draw_weights

from .rng import PURPOSE_POLICY, block

_INF = math.inf
_BITS = {torch.int8: 8, torch.uint8: 8, torch.int16: 16, torch.uint16: 16, torch.int32: 32, torch.uint32: 32}
_SIGNED = {torch.uint16: torch.int16, torch.uint32: torch.int32, torch.uint64: torch.int64}


def _reduce(x: Tensor, how: str, offsets: Tensor) -> Tensor:
    return torch.segment_reduce(x, how, offsets=offsets)


def _single(x: Tensor) -> Tensor:
    return x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x


def _segments(values: Tensor, offsets: Tensor) -> tuple[Tensor, Tensor]:
    """The segments of all entries, those outside every segment included: offsets [G + 3] of the entries before the
    first segment, the G segments and the entries after the last one, and the segment of each entry among them."""
    size = values.shape[0]
    cut = offsets.clamp(0, size)
    closed = torch.cat((cut.new_zeros(1), cut, cut.new_full((1,), size)))
    if cut.device.type == "cpu":
        return closed, torch.repeat_interleave(closed.diff(), output_size=size)
    slots = torch.arange(size, dtype=cut.dtype, device=cut.device)
    return closed, torch.searchsorted(closed[1:-1], slots, right=True)


def _normalized(values: Tensor, offsets: Tensor) -> tuple[Tensor, ...]:
    """The parts of a softmax over the segments of ``_segments``: their offsets and the segment of each entry, each
    entry's distance to the largest value of its segment (-inf outside the G segments), that value (0 where it is not
    finite), the logarithm of the sum of the exponentials of the distances (0 for a segment without mass), and which
    segments have no mass."""
    x = _single(values)
    closed, owner = _segments(x, offsets)
    x = torch.where(owner % offsets.shape[0] == 0, -_INF, x)
    top = _reduce(x.detach(), "max", closed).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    distance = x - top[owner]
    mass = _reduce(distance.exp(), "sum", closed)
    empty = mass == 0
    return closed, owner, distance, top, torch.where(empty, 1.0, mass).log(), empty


def segment_max(values: Tensor, offsets: Tensor) -> Tensor:
    if not values.requires_grad:
        return _reduce(values, "max", offsets.clamp(0, values.shape[0]))
    # torch.segment_reduce divides only positive gradients among equal maxima, so the gradient takes a way of its own: a
    # sum of zeros that every largest entry of a segment is part of
    x = values.detach()
    closed, owner = _segments(x, offsets)
    top = _reduce(x, "max", closed)
    largest = (x == top[owner]) & x.isfinite()
    # at least float32: the count of a half-precision sum stops at 256 or 2048
    values = _single(values)
    count = _reduce(largest.to(values.dtype), "sum", closed).clamp(min=1.0)
    zeros = torch.where(largest, values - values.detach(), 0.0) / count[owner]
    return (top + _reduce(zeros, "sum", closed).to(top.dtype))[1:-1]


def segment_logsumexp(values: Tensor, offsets: Tensor) -> Tensor:
    *_, top, log_mass, empty = _normalized(values, offsets)
    return torch.where(empty, -_INF, top + log_mass)[1:-1]


def segment_log_softmax(values: Tensor, offsets: Tensor) -> Tensor:
    _, owner, distance, _, log_mass, _ = _normalized(values, offsets)
    return distance - log_mass[owner]


def segment_entropy(logits: Tensor, offsets: Tensor) -> Tensor:
    closed, owner, distance, _, log_mass, _ = _normalized(logits, offsets)
    log_p = distance - log_mass[owner]
    log_p = log_p.masked_fill(log_p == -_INF, 0.0)
    return _reduce(-log_p * log_p.exp(), "sum", closed[1:-1])


def segment_improve(logits: Tensor, q: Tensor, offsets: Tensor, visits: Tensor | None, value: Tensor | None,
                    visit_offset: float, value_scale: float, flat_range: float) -> Tensor:
    dtype = _promoted(logits, q, *(() if value is None else (value,)))
    prior, completed = logits.detach().to(dtype), q.detach().to(dtype)
    closed, owner = _segments(prior, offsets)
    inside = owner % offsets.shape[0] != 0
    live = inside & (prior != -_INF)
    most = 1.0
    if visits is not None:
        count = torch.where(live, visits.clamp(min=0).to(dtype), 0.0)
        seen = count > 0
        total = _reduce(count, "sum", closed)
        most = _reduce(count, "max", closed).clamp(min=0.0)[owner]
        top = _reduce(torch.where(seen, prior, -_INF), "max", closed)
        weight = torch.where(seen, (prior - top[owner]).exp(), 0.0)
        least = _reduce(torch.where(seen, completed, _INF), "min", closed)
        above = torch.where(seen, completed - least[owner], 0.0)
        mean = least + _reduce(weight * above, "sum", closed) / _reduce(weight, "sum", closed)
        value = value.detach().to(dtype)
        value = torch.cat((value.new_zeros(1), value, value.new_zeros(1)))  # by the segments of _segments
        mixed = torch.where(total > 0, (value + total * mean) / (1 + total), value)
        completed = torch.where(seen, completed, mixed[owner])
    low = _reduce(torch.where(live, completed, _INF), "min", closed)
    high = _reduce(torch.where(live, completed, -_INF), "max", closed)
    span = high - low
    flat = span <= flat_range * torch.maximum(low.abs(), high.abs())
    span, flat, low = span[owner], flat[owner], low[owner]
    scaled = torch.where(span < _INF, torch.where(flat, 0.0, (completed - low) / span), math.nan)
    sigma = (visit_offset + most) * value_scale * scaled
    return segment_log_softmax(torch.where(live, torch.where(prior == _INF, math.nan, prior + sigma), -_INF), offsets)


def segment_argmax(values: Tensor, offsets: Tensor) -> Tensor:
    values = values.detach()
    closed, owner = _segments(values, offsets)
    top = _reduce(values, "max", closed)
    slots = torch.arange(values.shape[0], dtype=torch.float64, device=values.device)  # segment_reduce takes floats only
    first = _reduce(torch.where(values == top[owner], slots, _INF), "min", closed)
    return torch.where(top > -_INF, first - closed[:-1], -1.0)[1:-1].to(torch.int64)


def _descending(x: Tensor) -> Tensor:
    """Integers in the opposite order of the float32 or float64 x: equal for the two zeros, and least for a NaN."""
    kind, bits = (torch.int32, 32) if x.dtype == torch.float32 else (torch.int64, 64)
    largest = (1 << (bits - 1)) - 1
    raw = x.view(kind)
    raw = raw ^ ((raw >> (bits - 1)) & largest)
    raw = torch.where(x == 0, 0, raw)
    return ~torch.where(x.isnan(), largest, raw)


def segment_topk(values: Tensor, offsets: Tensor, k: int) -> tuple[Tensor, Tensor]:
    closed, owner = _segments(values, offsets)
    keys = _descending(_single(values.detach()))
    if keys.dtype == torch.int32:
        order = torch.sort((owner.to(torch.int64) << 32) + keys, stable=True).indices
    else:
        order = torch.sort(keys, stable=True).indices
        order = order[torch.sort(owner[order], stable=True).indices]
    # a further entry of -inf stands for the slots that a segment does not fill
    size = values.shape[0]
    order = torch.cat((order, order.new_full((1,), size)))
    values = torch.cat((values, values.new_full((1,), -_INF)))
    starts = closed[1:-2, None].to(torch.int64)
    at = starts + torch.arange(k, device=values.device)
    slots = order[torch.where(at < closed[2:-1, None], at, size)]
    best = values[slots]
    return best, torch.where(best > -_INF, slots - starts, -1)


def segment_take(values: Tensor, offsets: Tensor, index: Tensor, fill: float) -> Tensor:
    signed = _SIGNED.get(values.dtype)
    if signed is not None:  # torch does not index these on CUDA
        bits = 8 * values.dtype.itemsize
        fill = fill - ((fill >> (bits - 1)) << bits)  # the signed number of the same bits
        return segment_take(values.view(signed), offsets, index, fill).view(values.dtype)
    size = values.shape[0]
    cut = offsets.to(torch.int64).clamp(0, size)
    starts, lengths = cut[:-1], cut.diff()
    if index.ndim == 2:
        starts, lengths = starts[:, None], lengths[:, None]
    if size == 0:  # an entry for the filled rows to point at
        values = torch.cat((values, values.new_zeros((1, *values.shape[1:]))))
    inside = (index >= 0) & (index < lengths)
    taken = values[torch.where(inside, starts + index, 0)]
    return torch.where(inside.reshape(*index.shape, *(1,) * (values.ndim - 1)), taken, values.new_full((), fill))


def segment_unique(keys: Tensor, offsets: Tensor) -> tuple[Tensor, Tensor]:
    if keys.dtype in _SIGNED:  # torch does not sort these on CUDA
        keys = keys.view(_SIGNED[keys.dtype])
    size = keys.shape[0]
    closed, owner = _segments(keys, offsets)
    slots = torch.arange(size, device=keys.device)
    order = slots
    columns = (keys,) if keys.ndim == 1 else keys.unbind(1)
    for column in (*reversed(columns), owner):
        order = order[torch.sort(column[order], stable=True).indices]
    new = torch.zeros(size, dtype=torch.bool, device=keys.device)
    for column in (owner, *columns):
        ordered = column[order]
        new = new | (ordered != ordered.roll(1))
    starts = torch.where(new, slots, 0).cummax(0).values  # the first run starts at 0 whatever new[0] is
    first = torch.empty_like(order).scatter(0, order, order[starts])
    inside = (owner > 0) & (owner < closed.shape[0] - 2)
    return torch.where(inside, first - closed[owner], -1), inside & (first == slots)


def segment_pad(offsets: Tensor, width: int, size: int | None) -> tuple[Tensor, Tensor, Tensor]:
    offsets = offsets.to(torch.int64)
    cut = offsets if size is None else offsets.clamp(0, size)
    slots = torch.arange(width, device=cut.device)
    lengths = cut.diff()
    mask = slots < lengths[:, None]
    return torch.where(mask, cut[:-1, None] + slots, 0), mask, offsets.diff() > lengths.clamp(max=width)


def segment_sample(logits: Tensor, offsets: Tensor, seed: int | Tensor, env_ids: Tensor, draws: Tensor) -> Tensor:
    x = _single(logits.detach())
    closed, owner = _segments(x, offsets)
    distance = _reduce(x, "max", closed)[owner] - x
    distance = torch.where(distance < CUTOFF, distance, CUTOFF)  # a NaN too
    weights = draw_weights((distance * SCALE).to(torch.int64))
    through = torch.cat((weights.new_zeros(1), weights.cumsum(0)))
    starts = closed[1:-1]
    before = through[starts]
    before, total = before[:-1], before.diff()
    bits = block(seed, env_ids, draws, PURPOSE_POLICY)[0]
    chosen = torch.searchsorted(through[1:], before + draw_below(bits, total), right=True)
    return torch.where(total > 0, chosen - starts[:-1], -1)


def gae(rewards: Tensor, values: Tensor, terminated: Tensor, truncated: Tensor, final_values: Tensor, gamma: float,
        lam: float) -> tuple[Tensor, Tensor]:
    dtype = _promoted(rewards, values, final_values)
    rewards, values, final_values = rewards.to(dtype), values.to(dtype), final_values.to(dtype)
    following = torch.where(truncated, final_values, torch.cat((values[1:], final_values[-1:])))
    advantages = rewards + gamma * following.masked_fill(terminated, 0.0) - values
    carry = (gamma * lam) * (~(terminated | truncated))[:-1].to(dtype)
    # row t holds the terms of the rows from t to t + span - 1 and carry[t] is the factor of row t + span, so a doubling
    # of the span takes the place of a loop over the steps
    span = 1
    while span < rewards.shape[0]:
        if span > 1:
            carry = carry[: -(span // 2)] * carry[span // 2 :]
        advantages = torch.cat((torch.addcmul(advantages[:-span], carry, advantages[span:]), advantages[-span:]))
        span *= 2
    return advantages, advantages + values


def _promoted(*tensors: Tensor) -> torch.dtype:
    dtype = torch.float32
    for x in tensors:
        dtype = torch.promote_types(dtype, x.dtype)
    return dtype


def popcount(x: Tensor) -> Tensor:
    bits = _BITS.get(x.dtype)
    if bits is None:
        x = x.view(torch.int64)
    else:
        x = x.to(torch.int64) & ((1 << bits) - 1)
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return ((x * 0x0101010101010101) >> 56).to(torch.int32)
