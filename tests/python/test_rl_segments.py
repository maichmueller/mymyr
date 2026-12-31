"""The policy helpers over ragged action sets (mymyr.rl.segment_*, gae, popcount): NumPy, torch on the CPU and on a
CUDA device, and JAX against loops over the segments; equal draws everywhere; gradients; compiled, jitted and captured
use."""

import math
from pathlib import Path

import numpy as np
import pytest

import mymyr
from mymyr import datasets, rl
from conftest import cuda_graph, no_host_waits, text_task, walk
from test_rl_visited import gpu_device

INF = math.inf
NAN = math.nan
SLEEP_CYCLES = 200_000_000  # about 100 ms of device time, far longer than the host side of a call

BACKENDS = ["numpy", "torch", "cuda", "jax"]


class Backend:
    """Arrays of one framework: ``to`` makes them of NumPy arrays, ``back`` makes NumPy arrays of them."""

    def __init__(self, name):
        self.name = name
        if name in ("torch", "cuda"):
            self.torch = pytest.importorskip("torch")
            self.device = gpu_device() if name == "cuda" else self.torch.device("cpu")
        elif name == "jax":
            self.jax = pytest.importorskip("jax")

    def to(self, x):
        x = np.asarray(x)
        if self.name == "numpy":
            return x
        if self.name == "jax":
            return self.jax.numpy.asarray(x)
        return self.torch.from_numpy(x).to(self.device)

    def back(self, x):
        if isinstance(x, tuple):
            return tuple(self.back(y) for y in x)
        return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)

    def ints(self, x):
        """int64 counters: JAX takes them as uint32 (low, high) halves."""
        x = np.asarray(x, np.int64)
        if self.name == "jax":
            return self.jax.numpy.asarray(np.ascontiguousarray(x).view(np.uint32).reshape(-1, 2))
        return self.to(x)

    def sample(self, logits, offsets, seed, env_ids, draws):
        got = rl.segment_sample(self.to(logits), self.to(offsets), seed=seed, env_ids=self.to(env_ids),
                                draws=self.ints(draws))
        return self.back(got)


@pytest.fixture(params=BACKENDS)
def backend(request):
    return Backend(request.param)


@pytest.fixture(params=BACKENDS[1:])
def other(request):
    return Backend(request.param)


def segments_of(lengths, lead=0, dtype=np.int32):
    return lead + np.concatenate([[0], np.cumsum(np.asarray(lengths, np.int64))]).astype(dtype)


def random_batch(seed, ties=False, minus_inf=0.0, lead=0, tail=3, segments=24, longest=9, dtype=np.float32):
    """Values and offsets with empty and one-element segments, NaN in the entries outside every segment."""
    r = np.random.default_rng(seed)
    lengths = r.integers(1, longest, segments)
    lengths[r.random(segments) < 0.25] = 0
    lengths[r.random(segments) < 0.2] = 1
    offsets = segments_of(lengths, lead)
    values = r.standard_normal(offsets[-1] + tail) * 4
    if ties:
        values = np.round(values / 2) + 0.0
        values[r.random(len(values)) < 0.1] = -0.0
    values[r.random(len(values)) < minus_inf] = -INF
    values[:lead] = values[offsets[-1] :] = NAN
    return values.astype(dtype), offsets


def rows_of(values, offsets):
    return [[float(x) for x in values[a:b]] for a, b in zip(offsets[:-1], offsets[1:])]


def reference(name, values, offsets):
    """The helper by a loop over the segments, in Python floats."""
    out = []
    for g, row in enumerate(rows_of(values, offsets)):
        live = [x for x in row if x > -INF]
        top = max(live, default=-INF)
        log_mass = top + math.log(math.fsum(math.exp(x - top) for x in live)) if live else -INF
        log_p = [x - log_mass if x > -INF else -INF for x in row]
        if name == "segment_max":
            out.append(top)
        elif name == "segment_logsumexp":
            out.append(log_mass)
        elif name == "segment_log_softmax":
            out.extend(log_p)
        elif name == "segment_entropy":
            out.append(-math.fsum(math.exp(p) * p for p in log_p if p > -INF))
        else:
            out.append(row.index(top) if live else -1)
    if name == "segment_log_softmax":
        out = [-INF] * int(offsets[0]) + out + [-INF] * (len(values) - int(offsets[-1]))
    return np.array(out)


REDUCTIONS = ["segment_max", "segment_logsumexp", "segment_log_softmax", "segment_entropy", "segment_argmax"]
BATCHES = [dict(), dict(ties=True), dict(minus_inf=0.5), dict(lead=2, tail=5), dict(tail=0),
           dict(ties=True, minus_inf=0.3)]


@pytest.mark.parametrize("name", REDUCTIONS)
@pytest.mark.parametrize("options", BATCHES, ids=str)
def test_reductions_equal_a_loop_over_the_segments(backend, name, options):
    for seed in range(4):
        values, offsets = random_batch(seed, **options)
        got = backend.back(getattr(rl, name)(backend.to(values), backend.to(offsets)))
        want = reference(name, values, offsets)
        assert got.shape == want.shape
        if name in ("segment_max", "segment_argmax"):
            np.testing.assert_array_equal(got, want)
            index = np.int32 if backend.name == "jax" else np.int64
            assert got.dtype == (np.float32 if name == "segment_max" else index)
        else:
            assert got.dtype == np.float32
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", REDUCTIONS)
def test_reductions_of_double_precision_and_int64_offsets(backend, name):
    if backend.name == "jax":
        pytest.skip("float64 needs JAX x64")
    values, offsets = random_batch(7, minus_inf=0.1, dtype=np.float64)
    got = backend.back(getattr(rl, name)(backend.to(values), backend.to(offsets.astype(np.int64))))
    np.testing.assert_allclose(got, reference(name, values, offsets), rtol=1e-14, atol=1e-14)


def test_batches_without_segments_or_entries(backend):
    for size, g in ((0, 0), (3, 0), (0, 3), (3, 3)):
        values, offsets = np.full(size, NAN, np.float32), np.zeros(g + 1, np.int32)
        v, o = backend.to(values), backend.to(offsets)
        for name in REDUCTIONS:
            np.testing.assert_array_equal(backend.back(getattr(rl, name)(v, o)), reference(name, values, offsets), name)
        best, index = backend.back(rl.segment_topk(v, o, 2))
        assert best.shape == index.shape == (g, 2) and (best == -INF).all() and (index == -1).all()
        index, mask, overflow = backend.back(tuple(rl.segment_pad(o, 2)))
        assert index.shape == mask.shape == (g, 2) and not index.any() and not mask.any() and not overflow.any()
        envs = backend.to(np.arange(g, dtype=np.int32))
        got = backend.back(rl.segment_sample(v, o, seed=0, env_ids=envs, draws=envs))
        assert got.tolist() == [-1] * g


def test_large_logits_one_element_and_all_minus_inf(backend):
    huge = np.array([1e6, 1e6 - 1, 3e38, -3e38, 12.5, -INF, -INF, 0.0, -INF, -1e30, -1e30], np.float32)
    offsets = np.array([0, 2, 4, 5, 7, 9, 11], np.int32)
    v, o = backend.to(huge), backend.to(offsets)
    half = math.log(0.5)
    low = math.log(1 + math.exp(-1))
    log_p = backend.back(rl.segment_log_softmax(v, o))
    np.testing.assert_allclose(log_p, [-low, -1 - low, 0, -INF, 0, -INF, -INF, 0, -INF, half, half], rtol=1e-6)
    assert log_p[4] == 0 and log_p[7] == 0
    entropy = backend.back(rl.segment_entropy(v, o))
    p = math.exp(-low)
    np.testing.assert_allclose(entropy, [p * low + (1 - p) * (1 + low), 0, 0, 0, 0, math.log(2)], rtol=1e-6)
    assert not entropy[1:5].any()
    np.testing.assert_allclose(backend.back(rl.segment_logsumexp(v, o)),
                               [1e6 + low, 3e38, 12.5, -INF, 0, -1e30], rtol=1e-6)
    assert backend.back(rl.segment_argmax(v, o)).tolist() == [0, 0, 0, -1, 0, 0]
    assert backend.sample(huge, offsets, 3, np.arange(6, dtype=np.int32), np.zeros(6))[1:5].tolist() == [0, 0, -1, 0]


def test_nan_and_infinite_values_reach_the_floats_and_no_index(backend):
    values = np.array([1, NAN, 2, INF, 0, INF, 5, -NAN], np.float32)
    offsets = np.array([0, 3, 5, 7, 8], np.int32)
    v, o = backend.to(values), backend.to(offsets)
    np.testing.assert_array_equal(backend.back(rl.segment_max(v, o)), [NAN, INF, INF, NAN])
    np.testing.assert_array_equal(backend.back(rl.segment_logsumexp(v, o)), [NAN, INF, INF, NAN])
    log_p = backend.back(rl.segment_log_softmax(v, o))
    assert np.isnan(log_p[[0, 1, 2, 3, 5, 7]]).all()
    assert np.isnan(backend.back(rl.segment_entropy(v, o))).all()
    assert backend.back(rl.segment_argmax(v, o)).tolist() == [-1, 0, 0, -1]
    best, index = backend.back(rl.segment_topk(v, o, 2))
    np.testing.assert_array_equal(best, [[NAN, 2], [INF, 0], [INF, 5], [NAN, -INF]])
    assert index.tolist() == [[-1, 2], [0, 1], [0, 1], [-1, -1]]
    assert backend.sample(values, offsets, 0, np.arange(4, dtype=np.int32), np.zeros(4)).tolist() == [-1] * 4


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_is_normalized_in_single_precision(backend, dtype):
    values, offsets = random_batch(3, ties=True, minus_inf=0.2)
    o = backend.to(offsets)
    if backend.name == "numpy":
        if dtype == "bfloat16":
            pytest.skip("NumPy has no bfloat16")
        half, single, dtypes = values.astype(np.float16), values, (np.float16, np.float32)
    else:
        lib = backend.jax.numpy if backend.name == "jax" else backend.torch
        cast = (lambda x, t: x.astype(t)) if backend.name == "jax" else (lambda x, t: x.to(t))
        dtypes = (getattr(lib, dtype), lib.float32)
        half, single = cast(backend.to(values), dtypes[0]), backend.to(values)
    assert rl.segment_max(half, o).dtype == rl.segment_topk(half, o, 2)[0].dtype == dtypes[0]
    for name in ("segment_logsumexp", "segment_log_softmax", "segment_entropy", "segment_argmax"):
        got, want = getattr(rl, name)(half, o), getattr(rl, name)(single, o)
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(backend.back(got), backend.back(want))
    counters = backend.to(np.arange(24, dtype=np.int32))
    keys = dict(seed=5, env_ids=counters, draws=counters)
    np.testing.assert_array_equal(backend.back(rl.segment_sample(half, o, **keys)),
                                  backend.back(rl.segment_sample(single, o, **keys)))


@pytest.mark.parametrize("k", [1, 3, 12])
@pytest.mark.parametrize("options", BATCHES, ids=str)
def test_topk_lists_the_largest_values_first(backend, k, options):
    values, offsets = random_batch(11, **options)
    best, index = backend.back(rl.segment_topk(backend.to(values), backend.to(offsets), k))
    assert best.dtype == np.float32
    for g, row in enumerate(rows_of(values, offsets)):
        order = sorted(range(len(row)), key=lambda i: (-row[i], i))[:k]
        want = [row[i] for i in order] + [-INF] * (k - len(order))
        assert best[g].tolist() == want
        assert index[g].tolist() == [i if row[i] > -INF else -1 for i in order] + [-1] * (k - len(order))
    np.testing.assert_array_equal(index[:, 0], backend.back(rl.segment_argmax(backend.to(values), backend.to(offsets))))


def test_topk_of_double_precision(backend):
    if backend.name == "jax":
        pytest.skip("float64 needs JAX x64")
    values = np.array([1.0, 1.0 + 1e-12, 1.0, -0.0, 0.0, NAN, 1e300], np.float64)
    best, index = backend.back(rl.segment_topk(backend.to(values), backend.to(np.array([0, 3, 7])), 3))
    np.testing.assert_array_equal(best, [[1.0 + 1e-12, 1.0, 1.0], [NAN, 1e300, 0.0]])
    assert index.tolist() == [[1, 0, 2], [-1, 3, 0]]


def test_pad_lists_the_entries_of_each_segment(backend):
    offsets = np.array([2, 2, 5, 6, 11], np.int32)
    index, mask, overflow = backend.back(tuple(rl.segment_pad(backend.to(offsets), 3)))
    assert index.tolist() == [[0, 0, 0], [2, 3, 4], [5, 0, 0], [6, 7, 8]]
    assert mask.tolist() == [[False] * 3, [True] * 3, [True, False, False], [True] * 3]
    assert overflow.tolist() == [False, False, False, True]
    assert index.dtype == (np.int32 if backend.name == "jax" else np.int64)
    padded = rl.segment_pad(backend.to(offsets), 5, size=8)
    assert isinstance(padded, rl.PaddedSegments)
    assert backend.back(padded.index).tolist() == [[0] * 5, [2, 3, 4, 0, 0], [5, 0, 0, 0, 0], [6, 7, 0, 0, 0]]
    assert backend.back(padded.overflow).tolist() == [False, False, False, True]


def test_pad_flags_every_segment_that_is_not_listed_as_a_whole(backend):
    offsets = np.array([0, 3, 9, 9, 12], np.int32)
    for width, size, listed, overflow in ((6, None, [3, 6, 0, 3], [0, 0, 0, 0]), (4, None, [3, 4, 0, 3], [0, 1, 0, 0]),
                                          (4, 12, [3, 4, 0, 3], [0, 1, 0, 0]), (4, 5, [3, 2, 0, 0], [0, 1, 0, 1]),
                                          (2, 5, [2, 2, 0, 0], [1, 1, 0, 1]), (4, 0, [0] * 4, [1, 1, 0, 1])):
        pad = rl.segment_pad(backend.to(offsets), width, size=size)
        assert backend.back(pad.mask).sum(1).tolist() == listed
        assert backend.back(pad.overflow).tolist() == [bool(x) for x in overflow]


def taken(values, offsets, index, fill):
    """segment_take by a loop: rows of the segments' entries that ``values`` holds."""
    out = []
    for g, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        held = values[a : max(a, min(b, len(values)))]
        missing = np.full(values.shape[1:], fill, values.dtype)
        out.append([held[i] if 0 <= i < len(held) else missing for i in np.ravel(index[g])])
    return np.array(out, values.dtype).reshape(*index.shape, *values.shape[1:])


def test_take_reads_entries_of_the_own_segment_only(backend):
    """Empty segments at the front, in the middle and at the end, offsets past the values, and values without entries:
    -1 and positions past a segment's entries give the fill."""
    offsets = np.array([1, 1, 3, 3, 6, 6, 6], np.int32)
    index = np.array([-1, 1, -1, 2, 0, -1])
    values = np.arange(1, 8, dtype=np.float32)
    got = rl.segment_take(backend.to(values), backend.to(offsets), backend.to(index))
    assert backend.back(got).tolist() == [0, 3, 0, 6, 0, 0] and backend.back(got).dtype == np.float32
    for size in (7, 6, 5, 2, 1, 0):
        x = values[:size]
        for o in (offsets, offsets.astype(np.int64)):
            for i in (index, index.astype(np.int32), index[:, None], np.array([[0, 5, -1], [1, 2, -7]] * 3),
                      np.full(6, np.iinfo(np.int32).max, np.int32), np.zeros((6, 0), np.int64)):
                got = backend.back(rl.segment_take(backend.to(x), backend.to(o), backend.to(i), fill=-INF))
                np.testing.assert_array_equal(got, taken(x, o, i, -INF))
    none = rl.segment_take(backend.to(values), backend.to(offsets[:1]), backend.to(index[:0]))
    assert backend.back(none).shape == (0,)
    noise = np.where(np.isin(np.arange(7), [2, 5]), values, NAN).astype(np.float32)  # what no index names is not read
    assert backend.back(rl.segment_take(backend.to(noise), backend.to(offsets), backend.to(index))).tolist() \
        == [0, 3, 0, 6, 0, 0]


@pytest.mark.parametrize("dtype", ["float16", "float64", "bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
                                   "int64", "uint64"])
def test_take_of_rows_keeps_every_dtype(backend, dtype):
    if backend.name == "jax" and dtype.endswith("64"):
        pytest.skip("64-bit types need JAX x64")
    offsets, index = np.array([0, 2, 2, 5, 9], np.int32), np.array([1, -1, 2, 1])
    if dtype.startswith("float"):
        fills = -INF, 0.5
    else:
        fills = (0, 1) if dtype == "bool" else (0, 7, int(np.iinfo(dtype).min), int(np.iinfo(dtype).max))
    for size in (9, 4, 0):
        values = np.arange(9 * 6).reshape(9, 3, 2).astype(dtype)[:size]
        for fill in fills:
            got = rl.segment_take(backend.to(values), backend.to(offsets), backend.to(index), fill=fill)
            assert backend.back(got).dtype == values.dtype
            np.testing.assert_array_equal(backend.back(got), taken(values, offsets, index, fill))
    if not dtype.startswith("float"):
        for fill in (min(fills) - 1, max(fills) + 1):
            with pytest.raises(ValueError, match=rf"segment_take: fill must be in \[.*\] for {dtype} values, not"):
                rl.segment_take(backend.to(values), backend.to(offsets), backend.to(index), fill=fill)


def test_take_reads_what_the_index_helpers_name(backend):
    values, offsets = random_batch(12, minus_inf=0.3, lead=1)
    v, o = backend.to(values), backend.to(offsets)
    top = backend.back(rl.segment_take(v, o, rl.segment_argmax(v, o), fill=-INF))
    np.testing.assert_array_equal(top, backend.back(rl.segment_max(v, o)))
    best, index = rl.segment_topk(v, o, 3)
    np.testing.assert_array_equal(backend.back(rl.segment_take(v, o, index, fill=-INF)), backend.back(best))


def test_indices_of_subnormal_values(backend):
    """The order of numbers that XLA's float operations on the CPU take for zeros."""
    offsets = backend.to(np.array([0, 3, 6, 6], np.int32))
    for sign, first, order in ((1, [1, 2, -1], [[1, 0, 2], [2, 0, 1], [-1] * 3]),
                               (-1, [2, 0, -1], [[2, 0, 1], [0, 1, 2], [-1] * 3])):
        values = backend.to(sign * np.array([1e-40, 2e-40, -1e-40, 0, -0.0, 3e-42], np.float32))
        assert backend.back(rl.segment_argmax(values, offsets)).tolist() == first
        assert backend.back(rl.segment_topk(values, offsets, 3)[1]).tolist() == order


def test_offsets_past_the_values_are_cut_to_them(backend):
    """The offsets of an overflowed expansion count rows that its arrays do not hold."""
    values = np.array([1, 3, 2, 5, 4], np.float32)
    v, o, cut = backend.to(values), backend.to(np.array([0, 2, 7, 9], np.int32)), np.array([0, 2, 5, 5], np.int32)
    for name in REDUCTIONS:
        np.testing.assert_allclose(backend.back(getattr(rl, name)(v, o)), reference(name, values, cut), rtol=1e-6)
    index = rl.segment_topk(v, o, 2)[1]
    assert backend.back(index).tolist() == [[1, 0], [1, 2], [-1, -1]]
    assert backend.back(rl.segment_take(v, o, index)).tolist() == [[3, 1], [5, 4], [0, 0]]
    ids = np.arange(3, dtype=np.int32)
    np.testing.assert_array_equal(backend.sample(values, np.array([0, 2, 7, 9], np.int32), 1, ids, ids),
                                  rl.segment_sample(values, cut, seed=1, env_ids=ids, draws=ids))


# ------------------------------------------------------------------------------------------------ sampling


def many_draws(seed=0, segments=5000, scale=4.0):
    r = np.random.default_rng(seed)
    lengths = r.integers(0, 40, segments)
    offsets = segments_of(lengths)
    logits = (r.standard_normal(offsets[-1] + 7) * scale).astype(np.float32)
    logits[r.random(len(logits)) < 0.1] = -INF
    return logits, offsets, r.integers(0, 2**31, segments).astype(np.int32), r.integers(0, 2**40, segments)


@pytest.mark.parametrize("seed", [0, 2**63 + 12345])
@pytest.mark.parametrize("scale", [0.01, 4.0, 60.0])
def test_draws_are_equal_in_every_framework(other, seed, scale):
    logits, offsets, envs, draws = many_draws(1, scale=scale)
    want = rl.segment_sample(logits, offsets, seed=seed, env_ids=envs, draws=draws)
    assert want.dtype == np.int64
    np.testing.assert_array_equal(other.sample(logits, offsets, seed, envs, draws), want)
    # a few long segments: the cumulative weights pass 32 bits and the JAX sums use more digits
    long = np.array([0, 100_000, 100_001, 300_000], np.int32)
    logits = (np.random.default_rng(2).standard_normal(300_000) * scale).astype(np.float32)
    for draw in range(5):
        args = logits, long, seed, np.arange(3, dtype=np.int32), np.full(3, draw)
        np.testing.assert_array_equal(other.sample(*args), Backend("numpy").sample(*args))


def test_double_precision_draws_are_equal(other):
    if other.name == "jax":
        pytest.skip("float64 needs JAX x64")
    logits, offsets, envs, draws = many_draws(3)
    logits = logits.astype(np.float64) * 1.1
    want = rl.segment_sample(logits, offsets, seed=2, env_ids=envs, draws=draws)
    np.testing.assert_array_equal(other.sample(logits, offsets, 2, envs, draws), want)


def test_draws_are_a_fixed_function_of_the_counters(backend):
    logits = np.tile(np.array([0.5, -1.0, 2.0, 0.0, -INF, 1.5], np.float32), 12)
    offsets = np.arange(0, 73, 6, np.int32)
    envs = np.arange(100, 112, dtype=np.int32)
    got = backend.sample(logits, offsets, 2**40 + 7, envs, np.arange(12) * 2**33 + 3)
    assert got.tolist() == [5, 5, 2, 2, 2, 0, 3, 2, 2, 2, 2, 2]


def test_draws_do_not_depend_on_the_batch(backend):
    logits, offsets, envs, draws = many_draws(4, segments=600)
    whole = backend.sample(logits, offsets, 9, envs, draws)
    parts = [backend.sample(logits[offsets[a] : offsets[b]], offsets[a : b + 1] - offsets[a], 9, envs[a:b], draws[a:b])
             for a, b in ((0, 300), (300, 600))]
    np.testing.assert_array_equal(whole, np.concatenate(parts))
    # the same through slices of the offsets
    np.testing.assert_array_equal(whole[300:], backend.sample(logits, offsets[300:], 9, envs[300:], draws[300:]))


def test_the_weights_of_a_draw_are_exponentials_in_integers():
    from mymyr.rl import _segments as s

    distance = np.linspace(0, 40, 200_001, dtype=np.float32)
    level = (np.minimum(distance, s.CUTOFF).astype(np.float32) * np.float32(s.SCALE)).astype(np.int64)
    weights = s.draw_weights(level)
    assert float(np.float32(s.SCALE)) == s.SCALE  # exact as a float32
    assert weights[0] == 2**31 and weights.min() == 0
    np.testing.assert_allclose(weights / 2**31, np.exp(-distance.astype(np.float64)), rtol=0, atol=2e-7)
    r = np.random.default_rng(0)
    bits, total = r.integers(0, 2**32, 2000), r.integers(0, 2**62, 2000)
    bits[:4], total[:4] = 2**32 - 1, [1, 2**31, 2**62, 2**32 - 1]
    assert s.draw_below(bits, total).tolist() == [int(b) * int(t) >> 32 for b, t in zip(bits, total)]


def test_draws_follow_the_softmax(backend):
    """Chi-square tests at a fixed seed: over environments at one draw counter, and over the counters of one."""
    logits = np.array([0.0, 1.0, -2.0, 0.5, -INF, 3.0, -1.0], np.float32)
    n = 60_000
    p = np.exp(logits.astype(np.float64))
    p /= p.sum()
    flat, offsets = np.tile(logits, n), np.arange(0, 7 * n + 1, 7, np.int32)
    count = np.arange(n, dtype=np.int32)
    seen = p > 0
    for envs, draws in ((count, np.zeros(n)), (np.full(n, 5, np.int32), count)):
        got = np.bincount(backend.sample(flat, offsets, 17, envs, draws), minlength=7)
        assert got[~seen].sum() == 0
        statistic = ((got[seen] - n * p[seen]) ** 2 / (n * p[seen])).sum()
        assert statistic < 20.5  # the 0.999 quantile at 5 degrees of freedom


def test_policy_draws_are_not_the_environments_draws():
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import rng

    n = 40_000
    envs, draws = torch.arange(n), torch.arange(n) % 97
    offsets = torch.arange(0, 4 * n + 1, 4)
    policy = rl.segment_sample(torch.zeros(4 * n), offsets, seed=3, env_ids=envs, draws=draws)
    random = rng.successor_indices(3, envs, draws, 4)
    assert abs(float((policy == random).double().mean()) - 0.25) < 0.01


@pytest.mark.parametrize("device", ["torch", "cuda"])
def test_device_random_blocks_equal_the_host_generator(device):
    backend = Backend(device)
    torch = backend.torch
    from mymyr.rl.torch import rng

    r = np.random.default_rng(5)
    env, draw = r.integers(0, 2**32, 500), r.integers(-(2**63), 2**63, 500)
    for seed in (0, 1, 2**64 - 1, 0x0123456789ABCDEF):
        for purpose in (rng.PURPOSE_SUCCESSOR, rng.PURPOSE_HER, rng.PURPOSE_POLICY):
            counters = np.stack([draw & 0xFFFFFFFF, (draw >> 32) & 0xFFFFFFFF, env, np.full(500, purpose)], axis=1)
            got = torch.stack(rng.block(seed, backend.to(env), backend.to(draw), purpose), dim=1)
            assert got.device == backend.device and torch.equal(got.cpu(), rng.philox(counters, seed))
            signed = seed - (seed >> 63 << 64)  # the same 64 bits in an int64 tensor
            of_tensor = rng.block(backend.to(np.array(signed)), backend.to(env), backend.to(draw), purpose)
            assert torch.equal(torch.stack(of_tensor, dim=1), got)
    assert [w.shape for w in rng.block(1, backend.to(env[:0]), backend.to(draw[:0]), 0)] == [(0,)] * 4


@pytest.mark.parametrize("device", ["torch", "cuda"])
def test_device_random_blocks_broadcast(device):
    backend = Backend(device)
    torch = backend.torch
    from mymyr.rl.torch import rng

    env, draw = np.arange(3), np.arange(6).reshape(2, 3) + 2**33
    two, seven = np.array(2), np.array(7)
    for e, d in ((env, draw), (env, draw[0]), (draw, env), (env[:2, None], draw), (env, seven), (two, env),
                 (two, seven), (draw[:, :0], env[:0])):
        full_e, full_d = np.broadcast_arrays(e, d)
        got = rng.block(3, backend.to(e), backend.to(d), 3)
        flat = [full_d & 0xFFFFFFFF, full_d >> 32, full_e & 0xFFFFFFFF, np.full(full_e.shape, 3)]
        want = rng.philox(np.stack([x.ravel() for x in flat], axis=1), 3)
        assert all(w.shape == full_e.shape and w.device == backend.device for w in got)
        assert torch.equal(torch.stack([w.reshape(-1) for w in got], dim=1).cpu(), want)
    ints = backend.to(env)
    with pytest.raises(ValueError, match="block: 'draw' must be an integer tensor, not torch.float32"):
        rng.block(0, ints, ints.float(), 0)
    for seed in (ints, ints[0].int()):
        with pytest.raises(ValueError, match=r"block: 'seed' must be an int or an int64 tensor \[\] on"):
            rng.block(seed, ints, ints, 0)


def test_jax_and_torch_purposes_agree():
    pytest.importorskip("torch")
    pytest.importorskip("jax")
    from mymyr.rl import _segments
    from mymyr.rl.jax import rng as jax_rng
    from mymyr.rl.torch import rng as torch_rng

    for name in ("PURPOSE_SUCCESSOR", "PURPOSE_HER", "PURPOSE_POLICY"):
        assert getattr(jax_rng, name) == getattr(torch_rng, name)
    assert _segments.PURPOSE_POLICY == torch_rng.PURPOSE_POLICY


def test_the_seed_of_an_environment_is_a_tensor():
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import BatchedEnv

    env = BatchedEnv(text_task("gripper__prob05"), 3, seed=2**64 - 5)
    ids, tensor = torch.arange(3), env.seed
    logits, offsets = torch.linspace(-1, 1, 30), torch.tensor([0, 10, 20, 30])
    for seed in (2**64 - 5, 0, 77, 2**63):
        env.set_seed(seed)
        assert env.seed is tensor and tensor.dtype == torch.int64 and int(tensor) % 2**64 == env.core.seed == seed
        got, want = (rl.segment_sample(logits, offsets, seed=s, env_ids=ids, draws=ids) for s in (env.seed, seed))
        assert torch.equal(got, want)


def scores_of(succ_hash):
    """Float32 scores of successors, exact on every device."""
    return (succ_hash % 61).float() / 8


def sampled_rollout(task, envs, first_env, steps, device):
    import torch
    from mymyr.rl.torch import BatchedEnv, expand_flat, register

    env = BatchedEnv(task, envs, seed=21, max_steps=5, first_env=first_env, device=device)
    ids = torch.arange(first_env, first_env + envs, device=env.device)
    handle, out = register(task), []
    for _ in range(steps):
        exp = expand_flat(handle, env.states, env.task_ids, 64 * envs, rows=False, hashes=True)
        action = rl.segment_sample(scores_of(exp[7]), exp[5], seed=21, env_ids=ids, draws=env.draws)
        step = env.step(action)
        assert not step.invalid.any()
        out.append((action, step.reward, env.states.clone()))
    return [torch.stack(x).cpu() for x in zip(*out)]


@pytest.mark.parametrize("device", ["torch", "cuda"])
def test_a_sampled_rollout_does_not_depend_on_the_batch_or_the_device(device):
    backend = Backend(device)
    torch, task = backend.torch, text_task("gripper__prob05")
    whole = sampled_rollout(task, 6, 0, 8, "cpu")
    halves = [sampled_rollout(task, 3, first, 8, backend.device) for first in (0, 3)]
    for a, *b in zip(whole, *halves):
        assert torch.equal(a, torch.cat(b, dim=1))
    assert len(torch.unique(whole[0])) > 1


# ------------------------------------------------------------------------------------------------ improved policies


def improved(logits, q, offsets, visits=None, value=None, visit_offset=50.0, value_scale=0.1):
    """segment_improve by equations 8, 10, 11 and 33 of the paper, segment by segment in Python floats."""
    out = [-INF] * len(logits)
    for g, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        held = range(a, max(a, min(b, len(logits))))
        live = [i for i in held if float(logits[i]) != -INF]
        if not live:
            continue
        n = {i: 1 if visits is None else max(int(visits[i]), 0) for i in live}
        top = max(float(logits[i]) for i in live)
        prior = {i: math.exp(float(logits[i]) - top) for i in live}
        total = sum(n.values())
        visited = [i for i in live if n[i] > 0]
        completed = {i: float(q[i]) for i in visited}
        if len(visited) < len(live):  # equation 33, then 10
            mixed = float(value[g])
            if visited:
                best = max(float(logits[i]) for i in visited)
                weight = {i: math.exp(float(logits[i]) - best) for i in visited}
                mean = math.fsum(weight[i] * completed[i] for i in visited) / math.fsum(weight.values())
                mixed = (mixed + total * mean) / (1 + total)
            completed.update({i: mixed for i in live if n[i] == 0})
        low, high = min(completed.values()), max(completed.values())
        flat = high - low <= 2.0**-16 * max(abs(low), abs(high))
        factor = (visit_offset + max(n.values())) * value_scale  # equation 8
        sigma = {i: factor * (0 if flat else (completed[i] - low) / (high - low)) for i in live}
        x = {i: float(logits[i]) + sigma[i] for i in live}  # equation 11
        largest = max(x.values())
        log_mass = largest + math.log(math.fsum(math.exp(v - largest) for v in x.values()))
        for i in live:
            out[i] = x[i] - log_mass
    return np.array(out)


def visited_batch(seed, size, offsets, dtype=np.float32):
    """q, visits and value for a batch: some segments without a visit, some with all, the unread q NaN."""
    r = np.random.default_rng(seed + 100)
    g = len(offsets) - 1
    q = (r.standard_normal(size) * 0.5).astype(dtype)
    visits = r.integers(0, 4, size).astype(np.int32)
    for a, b, kind in zip(offsets[:-1], offsets[1:], r.integers(0, 4, g)):
        if kind == 0:
            visits[a:b] = 0
        elif kind == 1:
            visits[a:b] += 1
    return q, visits, r.standard_normal(g).astype(dtype)


@pytest.mark.parametrize("options", BATCHES, ids=str)
def test_improved_policies_equal_the_paper(backend, options):
    for seed in range(4):
        logits, offsets = random_batch(seed, **options)
        q, visits, value = visited_batch(seed, len(logits), offsets)
        outside = np.ones(len(logits), bool)
        outside[offsets[0] : offsets[-1]] = False
        q[outside | (logits == -INF)] = NAN  # not read
        v, o = backend.to(logits), backend.to(offsets)
        got = backend.back(rl.segment_improve(v, backend.to(q), o))
        assert got.dtype == np.float32 and got.shape == logits.shape
        np.testing.assert_allclose(got, improved(logits, q, offsets), rtol=2e-5, atol=2e-5)
        unread = np.where(visits > 0, q, NAN).astype(np.float32)
        got = backend.back(rl.segment_improve(v, backend.to(unread), o, backend.to(visits), backend.to(value)))
        np.testing.assert_allclose(got, improved(logits, q, offsets, visits, value), rtol=2e-5, atol=2e-5)
        got = backend.back(rl.segment_improve(v, backend.to(q), o, visit_offset=10, value_scale=1.0))
        np.testing.assert_allclose(got, improved(logits, q, offsets, visit_offset=10, value_scale=1.0), rtol=2e-5,
                                   atol=2e-5)


def test_improved_policies_of_double_precision(backend):
    if backend.name == "jax":
        pytest.skip("float64 needs JAX x64")
    logits, offsets = random_batch(8, minus_inf=0.2, dtype=np.float64)
    q, visits, value = visited_batch(8, len(logits), offsets, np.float64)
    args = [backend.to(x) for x in (logits, q, offsets.astype(np.int64), visits.astype(np.int64), value)]
    got = backend.back(rl.segment_improve(*args))
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, improved(logits, q, offsets, visits, value), rtol=1e-13, atol=1e-13)
    # the widest dtype of the float arguments
    single = backend.to(logits.astype(np.float32))
    assert backend.back(rl.segment_improve(single, args[1], args[2])).dtype == np.float64
    assert backend.back(rl.segment_improve(single, backend.to(q.astype(np.float32)), args[2], args[3],
                                           args[4])).dtype == np.float64


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_improved_policies_of_half_precision(backend, dtype):
    logits, offsets = random_batch(3, ties=True, minus_inf=0.2)
    o = backend.to(offsets)
    q = np.round(np.nan_to_num(logits[::-1].copy(), nan=0.0, neginf=-1.0))
    logits, q = np.round(logits), q.astype(np.float32)  # values that half precision holds
    if backend.name == "numpy":
        if dtype == "bfloat16":
            pytest.skip("NumPy has no bfloat16")
        half = logits.astype(np.float16), q.astype(np.float16)
    else:
        lib = backend.jax.numpy if backend.name == "jax" else backend.torch
        cast = (lambda x, t: x.astype(t)) if backend.name == "jax" else (lambda x, t: x.to(t))
        half = tuple(cast(backend.to(x), getattr(lib, dtype)) for x in (logits, q))
    got = backend.back(rl.segment_improve(*half, o))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, backend.back(rl.segment_improve(backend.to(logits), backend.to(q), o)))


def test_equal_values_leave_the_prior(backend):
    """Equal q values, also up to rounding, are not scaled up to a preference."""
    logits, offsets = random_batch(2, minus_inf=0.2, tail=3)
    v, o = backend.to(logits), backend.to(offsets)
    want = backend.back(rl.segment_log_softmax(v, o))
    r = np.random.default_rng(0)
    for level in (0.0, -3.0, 1e6):
        q = np.full(len(logits), level, np.float32)
        near = (q * (1 + r.integers(-20, 20, len(q)).astype(np.float32) * 2.0**-23)).astype(np.float32)
        for values in (q, near):
            np.testing.assert_array_equal(backend.back(rl.segment_improve(v, backend.to(values), o)), want)
        visits, value = backend.to((r.random(len(q)) < 0.5).astype(np.int32)), backend.to(np.full(24, level,
                                                                                              np.float32))
        got = rl.segment_improve(v, backend.to(q), o, visits, value)
        np.testing.assert_array_equal(backend.back(got), want)
    # a range just past rounding does count
    offsets, q = np.array([0, 2], np.int32), np.array([1, 1 + 2.0**-15], np.float32)
    got = backend.back(rl.segment_improve(backend.to(np.zeros(2, np.float32)), backend.to(q), backend.to(offsets)))
    np.testing.assert_allclose(got[1] - got[0], 5.1, rtol=1e-4)


@pytest.mark.parametrize("level", [0.1, 0.3, 0.9])
def test_equal_values_of_a_long_segment_leave_the_prior(backend, level):
    """The mean over thousands of visited actions does not drift away from their equal q values."""
    n = 10_000
    o = backend.to(np.array([0, n], np.int32))
    v, q = backend.to(np.zeros(n, np.float32)), backend.to(np.full(n, level, np.float32))
    visits = np.ones(n, np.int32)
    visits[-1] = 0
    got = rl.segment_improve(v, q, o, backend.to(visits), backend.to(np.full(1, level, np.float32)))
    np.testing.assert_array_equal(backend.back(got), backend.back(rl.segment_log_softmax(v, o)))


def test_negative_visit_counts_count_as_none(backend):
    logits, q = np.array([0.5, 0.0, -0.5], np.float32), np.array([9.0, 1.0, 2.0], np.float32)
    offsets, value = np.array([0, 3], np.int32), np.array([1.5], np.float32)
    visits = np.array([-3, 2, 1], np.int32)
    args = [backend.to(x) for x in (logits, q, offsets)]
    got = backend.back(rl.segment_improve(*args, backend.to(visits), backend.to(value)))
    np.testing.assert_allclose(got, improved(logits, q, offsets, visits, value), rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(
        got, backend.back(rl.segment_improve(*args, backend.to(np.maximum(visits, 0)), backend.to(value))))


def test_improved_policies_with_visits_to_unlikely_actions_only(backend):
    """The weights of the mixed value are relative to the likeliest visited action: a float32 prior of -200 is 0."""
    logits, q = np.array([0.0, -200.0, -201.0], np.float32), np.array([0.0, 1.0, 3.0], np.float32)
    offsets, value = np.array([0, 3], np.int32), np.array([0.5], np.float32)
    visits = np.array([0, 1, 1], np.int32)
    got = backend.back(rl.segment_improve(backend.to(logits), backend.to(q), backend.to(offsets), backend.to(visits),
                                          backend.to(value)))
    np.testing.assert_allclose(got, improved(logits, q, offsets, visits, value), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_one_unit_in_the_last_place_of_half_precision_is_no_preference(backend, dtype):
    if backend.name == "numpy":
        if dtype == "bfloat16":
            pytest.skip("NumPy has no bfloat16")

        def half(x):
            return np.asarray(x, np.float16)
    else:
        lib = backend.jax.numpy if backend.name == "jax" else backend.torch

        def half(x):
            values = backend.to(np.asarray(x, np.float32))
            kind = getattr(lib, dtype)
            return values.astype(kind) if backend.name == "jax" else values.to(kind)

    ulp = 2.0**-11 if dtype == "float16" else 2.0**-8  # just above 0.5
    logits, offsets = backend.to(np.zeros(2, np.float32)), backend.to(np.array([0, 2], np.int32))
    prior = backend.back(rl.segment_log_softmax(logits, offsets))
    np.testing.assert_array_equal(backend.back(rl.segment_improve(logits, half([0.5, 0.5 + ulp]), offsets)), prior)
    # the same where only the value is of half precision: it completes the action without a visit
    visits = backend.to(np.array([1, 0], np.int32))
    q = backend.to(np.array([0.5, 0.0], np.float32))
    np.testing.assert_array_equal(
        backend.back(rl.segment_improve(logits, q, offsets, visits, half([0.5 + ulp]))), prior)
    # a difference that the type resolves well counts
    got = backend.back(rl.segment_improve(logits, half([0.5, 0.53125]), offsets))
    np.testing.assert_allclose(got[1] - got[0], 5.1, rtol=1e-4)


def test_improved_policies_of_an_infinite_logit(backend):
    offsets = backend.to(np.array([0, 3, 5], np.int32))
    logits = backend.to(np.array([INF, -INF, 1, 0, 0], np.float32))
    got = backend.back(rl.segment_improve(logits, backend.to(np.arange(5, dtype=np.float32)), offsets))
    assert np.isnan(got[:3]).all() and np.isfinite(got[3:]).all()


def test_improved_policies_of_values_that_are_not_finite(backend):
    """NaN and infinity that are read make their segment NaN and no other; those not read change nothing."""
    offsets = backend.to(np.array([0, 2, 4, 6, 8, 9, 9], np.int32))
    logits = np.array([0, 1, NAN, 0, 0, 0, 0, 0, 2], np.float32)
    q = np.array([1, 2, 1, 2, INF, 1, -INF, -INF, NAN], np.float32)
    got = backend.back(rl.segment_improve(backend.to(logits), backend.to(q), offsets))
    assert np.isfinite(got[:2]).all() and np.isnan(got[2:]).all()
    visits = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0], np.int32)
    value = np.array([NAN, 0, 0, 0, INF, NAN], np.float32)
    logits[2] = -INF
    got = backend.back(rl.segment_improve(backend.to(logits), backend.to(q), offsets, backend.to(visits),
                                          backend.to(value)))
    # segment 0: all visited, the NaN value is not read; 1: the NaN logit's place is masked; 2: the infinite q is not
    # visited; 3: nothing is visited and the value completes both; 4: an infinite value is read
    assert np.isfinite(got[[0, 1, 3, 4, 5, 6, 7]]).all() and got[2] == -INF and np.isnan(got[8])


def test_improved_policies_without_segments_or_entries(backend):
    for size, g in ((0, 0), (3, 0), (0, 3), (3, 3)):
        x = backend.to(np.full(size, NAN, np.float32))
        o = backend.to(np.zeros(g + 1, np.int32))
        visits, value = backend.to(np.ones(size, np.int32)), backend.to(np.zeros(g, np.float32))
        for got in (rl.segment_improve(x, x, o), rl.segment_improve(x, x, o, visits, value)):
            assert backend.back(got).tolist() == [-INF] * size
    # offsets past the end are cut to the values
    logits = backend.to(np.array([1, 3, 2, 5, 4], np.float32))
    past, cut = (backend.to(np.array(o, np.int32)) for o in ([0, 2, 7, 9], [0, 2, 5, 5]))
    np.testing.assert_array_equal(backend.back(rl.segment_improve(logits, logits, past)),
                                  backend.back(rl.segment_improve(logits, logits, cut)))


def test_improved_policy_arguments_are_checked(backend):
    v, o = backend.to(np.zeros(4, np.float32)), backend.to(np.array([0, 1, 4], np.int32))
    ints, value = backend.to(np.zeros(4, np.int32)), backend.to(np.zeros(2, np.float32))
    for bad, match in (((ints, v, o), r"'logits' must be .* \[T\], not int32 \[4\]"),
                       ((v, ints, o), r"'q' must be .* \[4\], not int32 \[4\]"),
                       ((v, value, o), r"'q' must be .* \[4\], not float32 \[2\]"),
                       ((v, v, v), r"'offsets' must be int32 / int64 \[G \+ 1\]"),
                       ((v, v, o, v, value), r"'visits' must be int32 / int64 \[4\], not float32 \[4\]"),
                       ((v, v, o, o, value), r"'visits' must be int32 / int64 \[4\], not int32 \[3\]"),
                       ((v, v, o, ints, v), r"'value' must be .* \[2\], not float32 \[4\]"),
                       ((v, v, o, ints), "pass 'value' with 'visits'"),
                       ((v, v, o, None, value), "'value' completes the actions without a visit: pass 'visits' too")):
        with pytest.raises(ValueError, match=f"mymyr: segment_improve: {match}"):
            rl.segment_improve(*bad)
    for name, number in (("visit_offset", -1), ("value_scale", NAN), ("value_scale", INF)):
        with pytest.raises(ValueError, match=f"segment_improve: {name} must be finite and at least 0"):
            rl.segment_improve(v, v, o, **{name: number})
    with pytest.raises(TypeError, match="segment_improve: value_scale must be a number"):
        rl.segment_improve(v, v, o, value_scale=backend.to(np.array(1.0, np.float32)) if backend.name != "numpy"
                           else "1")
    if backend.name != "numpy":
        with pytest.raises(TypeError, match="segment_improve: 'q' must be an array of the framework of 'logits'"):
            rl.segment_improve(v, np.zeros(4, np.float32), o)


def test_improved_policies_have_no_gradient(other):
    logits, offsets = random_batch(5, tail=0)
    q = np.linspace(-1, 1, len(logits), dtype=np.float32)
    x, y, o = other.to(logits), other.to(q), other.to(offsets)
    if other.name == "jax":
        def loss(x, y):
            out = rl.segment_improve(x, y, o)
            return other.jax.numpy.where(out > -INF, out, 0).sum()

        for got in other.jax.grad(loss, argnums=(0, 1))(x, y):
            assert not other.back(got).any()
        return
    assert not rl.segment_improve(x.requires_grad_(), y.requires_grad_(), o).requires_grad


@pytest.mark.parametrize("name", ["gripper__prob05", "blocks__probBLOCKS-8-0", "logistics00__probLOGISTICS-6-1"])
def test_one_step_with_exact_values_improves_the_policy(name):
    """With the exact values of a state space the improved policy is at least as good as its prior at every state
    (appendix C of the paper)."""
    task = text_task(name)
    space = datasets.state_space(task)
    perfect = rl.RowHeuristic.perfect(task, space)
    states = np.array(task.encode(walk(task, 60, seed=3)))
    rows = rl.expand(task, states)
    distance, status = perfect(rows.succ, np.zeros(len(rows.succ), np.int32))
    assert not status.any()
    q = np.float32(0.97) ** np.asarray(distance)  # 0 for a successor that no goal is reached from
    offsets = np.asarray(rows.offsets)
    r = np.random.default_rng(0)
    better = 0
    for scale in (0.0, 1.0, 4.0):
        logits = (r.standard_normal(len(q)) * scale).astype(np.float32)
        expected = []
        for log_p in (rl.segment_log_softmax(logits, offsets), rl.segment_improve(logits, q, offsets)):
            expected.append(np.add.reduceat(np.exp(log_p.astype(np.float64)) * q, offsets[:-1]))
        prior, new = expected
        assert (new >= prior - 1e-6).all()
        better += int((new > prior + 1e-3).sum())
    assert better > 30


def test_improved_policies_match_mctx():
    """The completed Q values of mctx, for action sets that fill its slots (there is no padding to enter them)."""
    jax = pytest.importorskip("jax")
    mctx = pytest.importorskip("mctx")
    from types import SimpleNamespace

    jnp = jax.numpy
    r = np.random.default_rng(1)
    for k in (2, 7, 16):
        for trial in range(20):
            logits, q = ((r.standard_normal(k) * scale).astype(np.float32) for scale in (3.0, 0.5))
            visits = r.integers(0, 5, k).astype(np.int32) * (trial % 3 > 0)
            value = np.float32(r.standard_normal())
            tree = SimpleNamespace(qvalues=lambda node: jnp.asarray(q), children_visits=jnp.asarray(visits)[None],
                                   raw_values=jnp.asarray(value)[None], children_prior_logits=jnp.asarray(logits)[None])
            completed = mctx.qtransform_completed_by_mix_value(tree, 0)
            want = jax.nn.log_softmax(jnp.asarray(logits) + completed)
            got = rl.segment_improve(logits, q, np.array([0, k]), visits, np.array([value]))
            np.testing.assert_allclose(got, np.asarray(want), rtol=1e-4, atol=1e-4)


# ------------------------------------------------------------------------------------------------ gradients

DIFFERENTIABLE = ["segment_max", "segment_logsumexp", "segment_log_softmax", "segment_entropy"]


@pytest.mark.parametrize("device", ["torch", "cuda"])
@pytest.mark.parametrize("name", [*DIFFERENTIABLE, "segment_topk"])
def test_torch_gradients_equal_finite_differences(device, name):
    backend = Backend(device)
    torch = backend.torch
    values, offsets = random_batch(5, tail=0, segments=10, dtype=np.float64)
    v, o = backend.to(values).requires_grad_(), backend.to(offsets)

    def call(x):
        if name == "segment_topk":
            best = rl.segment_topk(x, o, 2)[0]
        else:
            best = getattr(rl, name)(x, o)
        return best[best > -INF]

    assert torch.autograd.gradcheck(call, (v,))


def gradient(backend, name, values, offsets, weight):
    """The gradient of sum(weight * f(values)) over the finite results."""
    if backend.name == "jax":
        jnp = backend.jax.numpy
        o, w = backend.to(offsets), backend.to(weight)

        def loss(x):
            y = getattr(rl, name)(x, o)
            return jnp.where(y > -INF, w[: y.shape[0]] * y, 0).sum()

        return backend.back(backend.jax.jit(backend.jax.grad(loss))(backend.to(values)))
    x = backend.to(values).requires_grad_()
    y = getattr(rl, name)(x, backend.to(offsets))
    backend.torch.where(y > -INF, backend.to(weight)[: y.shape[0]] * y, 0).sum().backward()
    return backend.back(x.grad)


@pytest.mark.parametrize("name", DIFFERENTIABLE)
def test_gradients_are_finite_zero_outside_the_segments_and_equal(other, name):
    """Empty and all -inf segments, masked entries and NaN outside the segments leave no NaN in a gradient."""
    values, offsets = random_batch(6, ties=True, minus_inf=0.4, lead=2, tail=4)
    weight = np.random.default_rng(0).standard_normal(len(values)).astype(np.float32)
    got = gradient(other, name, values, offsets, weight)
    assert np.isfinite(got).all()
    assert not got[:2].any() and not got[offsets[-1] :].any()
    want = np.zeros(len(values))
    for g, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        row = values[a:b].astype(np.float64)
        if a == b or row.max() == -INF:
            continue
        p = np.exp(row - row.max())
        p /= p.sum()
        log_p = np.where(p > 0, np.log(np.where(p > 0, p, 1)), 0)
        if name == "segment_max":  # ties share the gradient
            want[a:b] = weight[g] * (row == row.max()) / (row == row.max()).sum()
        elif name == "segment_logsumexp":
            want[a:b] = weight[g] * p
        elif name == "segment_entropy":
            want[a:b] = -weight[g] * p * (log_p - (p * log_p).sum())
        else:
            w = np.where(row > -INF, weight[a:b], 0)
            want[a:b] = w - w.sum() * p
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", DIFFERENTIABLE)
def test_batches_without_mass_have_zero_gradients(other, name):
    offsets = np.array([0, 0, 3, 3], np.int32)
    values = np.array([-INF, -INF, -INF, NAN], np.float32)
    got = gradient(other, name, values, offsets, np.ones(4, np.float32))
    np.testing.assert_array_equal(got, np.zeros(4))


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_many_half_precision_ties_share_one_gradient(other, dtype):
    """A segment of the equal scores of a new network, more than a half-precision sum can count."""
    values, offsets = np.zeros(5000, np.float32), np.array([0, 4000, 4000, 5000], np.int32)
    if other.name == "jax":
        jax = other.jax
        x, o = other.to(values).astype(dtype), other.to(offsets)
        got = jax.grad(lambda x: rl.segment_max(x, o)[jax.numpy.array([0, 2])].sum())(x)
    else:
        x = other.to(values).to(getattr(other.torch, dtype)).requires_grad_()
        rl.segment_max(x, other.to(offsets))[[0, 2]].sum().backward()
        got = x.grad.float()
    assert str(got.dtype).removeprefix("torch.") == (dtype if other.name == "jax" else "float32")
    got = other.back(got.astype(np.float32) if other.name == "jax" else got)
    np.testing.assert_allclose(got, np.repeat([1 / 4000, 1 / 1000], [4000, 1000]), rtol=5e-3)


@pytest.mark.parametrize("size", [9, 5, 0])
def test_take_has_no_gradient_for_missing_entries(other, size):
    """A state without actions adds nothing to the gradient of its neighbours, also through a function whose derivative
    at the fill is infinite."""
    offsets, index = np.array([0, 2, 2, 5, 9, 9], np.int32), np.array([1, -1, 2, 3, -1])
    values, weight = np.arange(1, size + 1, dtype=np.float32), np.arange(1, 6, dtype=np.float32)
    want = np.zeros(size)
    for g, i in enumerate(index):
        if i >= 0 and offsets[g] + i < size:
            want[offsets[g] + i] = weight[g] / 2 / np.sqrt(values[offsets[g] + i])
    if other.name == "jax":
        loss = lambda x: (other.jax.numpy.sqrt(rl.segment_take(x, other.to(offsets), other.to(index)))  # noqa: E731
                          * other.to(weight)).sum()
        got = other.jax.grad(loss)(other.to(values))
    else:
        x = other.to(values).requires_grad_()
        (rl.segment_take(x, other.to(offsets), other.to(index)).sqrt() * other.to(weight)).sum().backward()
        got = x.grad
    np.testing.assert_allclose(other.back(got), want, rtol=1e-6)


@pytest.mark.parametrize("options", [dict(dead_end_terminal=False), dict(autoreset=False)], ids=str)
def test_states_without_actions_leave_the_loss_of_a_rollout(options):
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import BatchedEnv

    task = text_task("pegsol-08-strips__p22")
    env, ids = BatchedEnv(task, 8, seed=3, max_steps=60, **options), torch.arange(8)
    stuck = 0
    for _ in range(40):
        rows = rl.expand(task, env.states.clone())
        logits = torch.arange(len(rows.schema), dtype=torch.float32).remainder(5).requires_grad_()
        action = rl.segment_sample(logits, rows.offsets, seed=env.seed, env_ids=ids, draws=env.draws)
        none = rows.offsets.diff() == 0
        assert torch.equal(action < 0, none)
        log_p = rl.segment_take(rl.segment_log_softmax(logits, rows.offsets), rows.offsets, action)
        assert torch.equal(log_p == 0, none | (rows.offsets.diff() == 1))
        log_p[none].sum().backward()
        assert not logits.grad.any()
        assert not env.step(action).invalid.any()  # no move is asked of a state that has one
        stuck += int(none.sum())
    assert stuck > 0


# ------------------------------------------------------------------------------------------------ advantages


def reference_gae(rewards, values, terminated, truncated, final_values, gamma, lam):
    steps, envs = rewards.shape
    advantages = np.zeros((steps, envs))
    for i in range(envs):
        following = 0.0
        for t in reversed(range(steps)):
            if terminated[t, i]:
                value = 0.0
            elif truncated[t, i] or t == steps - 1:
                value = float(final_values[t, i])
            else:
                value = float(values[t + 1, i])
            delta = float(rewards[t, i]) + gamma * value - float(values[t, i])
            done = terminated[t, i] or truncated[t, i]
            following = delta + (0.0 if done else gamma * lam * following)
            advantages[t, i] = following
    return advantages, advantages + values


def window(steps, envs, seed=0, dtype=np.float32):
    r = np.random.default_rng(seed)
    rewards, values, final = (r.standard_normal((steps, envs)).astype(dtype) for _ in range(3))
    terminated, truncated = r.random((steps, envs)) < 0.15, r.random((steps, envs)) < 0.15
    unread = ~truncated & ~terminated
    unread[-1:] = False
    final[unread | terminated] = NAN  # read where an episode was cut and in the last row only
    return rewards, values, terminated, truncated, final


@pytest.mark.parametrize("steps", [0, 1, 2, 3, 8, 33])
@pytest.mark.parametrize("gamma, lam", [(0.99, 0.95), (1.0, 1.0), (0.9, 0.0), (0.0, 0.5)])
def test_gae_equals_a_scalar_recursion(backend, steps, gamma, lam):
    data = window(steps, 6, seed=steps)
    got = backend.back(rl.gae(*map(backend.to, data), gamma=gamma, lam=lam))
    for a, b in zip(got, reference_gae(*data, gamma, lam)):
        assert a.dtype == np.float32 and a.shape == (steps, 6)
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def test_gae_limits():
    """Without a termination, lam = 1 sums the discounted rewards and lam = 0 is the one-step error."""
    rewards = np.arange(1, 5, dtype=np.float32)[:, None]
    values = np.full((4, 1), 0.5, np.float32)
    never, final = np.zeros((4, 1), bool), np.full((4, 1), 8.0, np.float32)
    _, returns = rl.gae(rewards, values, never, never, final, gamma=0.5, lam=1.0)
    want = [1 + 2 / 2 + 3 / 4 + 4 / 8 + 8 / 16, 2 + 3 / 2 + 4 / 4 + 8 / 8, 3 + 4 / 2 + 8 / 4, 4 + 8 / 2]
    np.testing.assert_allclose(returns[:, 0], want)
    advantages, _ = rl.gae(rewards, values, never, never, final, gamma=0.5, lam=0.0)
    np.testing.assert_allclose(advantages[:, 0], [0.75, 1.75, 2.75, 7.5])
    both = np.ones((4, 1), bool)  # a step that did both terminated
    np.testing.assert_allclose(rl.gae(rewards, values, both, both, final, gamma=0.5, lam=1.0)[1], rewards)


def test_gae_promotes_and_differentiates(other):
    if other.name == "jax":
        jax = other.jax
        data = [other.to(x) for x in window(5, 3)]
        got = jax.grad(lambda v: jax.numpy.square(rl.gae(data[0], v, *data[2:], gamma=0.9, lam=0.8)[0]).sum())(data[1])
        assert np.isfinite(other.back(got)).all()
        half = rl.gae(data[0].astype(jax.numpy.float16), data[1].astype(jax.numpy.float16), *data[2:4],
                      data[4].astype(jax.numpy.float16), gamma=0.9, lam=0.8)
        assert half[0].dtype == np.float32
        return
    torch = other.torch
    data = [other.to(x) for x in window(5, 3, dtype=np.float64)]
    final = torch.nan_to_num(data[4])
    assert torch.autograd.gradcheck(lambda r, v, f: rl.gae(r, v, *data[2:4], f, gamma=0.9, lam=0.8),
                                    (data[0].requires_grad_(), data[1].requires_grad_(), final.requires_grad_()))
    assert rl.gae(data[0].float(), data[1], *data[2:], gamma=0.9, lam=0.8)[0].dtype == torch.float64
    half = rl.gae(data[0].bfloat16(), data[1].half(), *data[2:4], final.half(), gamma=0.9, lam=0.8)
    assert half[1].dtype == torch.float32


# ------------------------------------------------------------------------------------------------ repeated entries


def first_of_key(keys, offsets):
    """(index, mask) of segment_unique by a loop over all pairs of a segment."""
    index, mask = np.full(len(keys), -1), np.zeros(len(keys), bool)
    cut = np.clip(offsets, 0, len(keys))
    for start, end in zip(cut, cut[1:]):
        for i in range(start, end):
            first = next(j for j in range(start, end) if np.array_equal(keys[j], keys[i]))
            index[i], mask[i] = first - start, first == i
    return index, mask


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"])
def test_unique_entries_equal_a_loop_over_the_segments(backend, dtype):
    if backend.name.startswith("jax") and dtype.endswith("64"):
        pytest.skip("JAX has no 64-bit integers without x64")
    for seed, options in enumerate(BATCHES):
        values, offsets = random_batch(seed, **options)
        few = np.random.default_rng(seed).integers(0, 3, (len(values), 3))
        # keys that differ in their highest or lowest bit alone, of one word and of three
        words = few.astype(dtype) * np.array(1 << (np.dtype(dtype).itemsize * 8 - 2), dtype)
        for keys in (words[:, 0], words, few.astype(dtype)):
            got = rl.segment_unique(backend.to(keys), backend.to(offsets))
            for a, b in zip(got, first_of_key(keys, offsets), strict=True):
                np.testing.assert_array_equal(backend.back(a), b)
            index = "int32" if backend.name.startswith("jax") else "int64"
            assert [str(a.dtype).removeprefix("torch.") for a in got] == [index, "bool"]


def test_unique_entries_at_the_edges(backend):
    for keys, offsets in ((np.zeros(0, np.int32), [0]), (np.zeros(0, np.int32), [0, 0, 0]),
                          (np.zeros(3, np.int32), [2]), (np.zeros((0, 2), np.int32), [0, 0]),
                          (np.zeros(3, np.int32), [1, 1, 3]),
                          (np.array([5, 5, 5], np.int32), [0, 2, 7]), (np.arange(3, dtype=np.int32), [4, 5])):
        offsets = np.array(offsets, np.int32)
        got = rl.segment_unique(backend.to(keys), backend.to(offsets))
        for a, b in zip(got, first_of_key(keys, offsets), strict=True):
            np.testing.assert_array_equal(backend.back(a), b)
    offsets = backend.to(np.array([0, 2], np.int32))
    for keys in (np.zeros(2, np.float32), np.zeros(2, bool), np.zeros((2, 0), np.int32), np.zeros((2, 1, 1), np.int32)):
        with pytest.raises(ValueError, match=r"segment_unique: 'keys' must be .* \[T\] or \[T, K\]"):
            rl.segment_unique(backend.to(keys), offsets)


@pytest.mark.parametrize("name", ["gripper/p02", "gripper/test_problem", "delivery/test_problem",
                                  "visitall/test_problem"])
def test_actions_of_equal_colour_are_equally_good(name):
    from mymyr import encoding
    from mymyr.encoding import wl
    folder, problem = name.split("/")
    data = Path(__file__).parents[1] / "data/pddl" / folder
    task = mymyr.Task.from_pddl(data / "domain.pddl", data / f"{problem}.pddl")
    table = rl.as_table(task)
    states = [np.array(rl.CpuEnvPool(task, num_envs=1, seed=0).reset().states)]
    seen = {states[0].tobytes()}
    while len(states[-1]):
        succ = np.unique(np.asarray(rl.expand(table, states[-1]).succ), axis=0)
        new = np.array([row.tobytes() not in seen for row in succ], bool)
        seen.update(row.tobytes() for row in succ[new])
        states.append(succ[new])
    states = np.concatenate(states)
    x = rl.expand(table, states, goal=True)
    where = {row.tobytes(): i for i, row in enumerate(states)}
    after = np.array([where[row.tobytes()] for row in np.asarray(x.succ)])
    source = np.repeat(np.arange(len(states)), np.diff(x.offsets))
    distance = np.full(len(states), len(states))
    distance[after[np.asarray(x.goal)]] = 0
    for _ in range(len(states)):
        np.minimum.at(distance, source, distance[after] + 1)

    encoder = encoding.FlatRelationEncoder(task, targets=("action",))
    batch = encoder.encode(states, actions=x)
    by_target = rl.segment_unique(wl.stable(batch).entity[batch.target_entity], batch.target_offsets)
    q = distance[after[encoding.action_rows(batch, x)]]
    start = np.repeat(batch.target_offsets[:-1], np.diff(batch.target_offsets))
    np.testing.assert_array_equal(q, q[start + by_target.index])
    assert by_target.mask.sum() < len(q)

    graphs = wl.stable(encoding.FlatRelationEncoder(task, include_actions=False).encode(np.asarray(x.succ))).graph
    by_successor = rl.segment_unique(graphs, x.offsets)
    q = distance[after]
    np.testing.assert_array_equal(q, q[np.asarray(x.offsets)[source] + by_successor.index])
    assert by_successor.mask.sum() < len(q)


def test_merged_actions_shrink_a_search():
    from mymyr import encoding
    from mymyr.encoding import wl
    data = Path(__file__).parents[1] / "data/pddl/gripper"
    task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p02.pddl")
    encoder = encoding.FlatRelationEncoder(task, targets=("action",))

    def run(merge):
        def scores(batch):
            mask = np.ones(len(batch.obs.target_entity), bool)
            if merge:
                colors = wl.stable(batch.obs, tuples=False).entity
                mask = rl.segment_unique(colors[batch.obs.target_entity], batch.obs.target_offsets).mask
            logits = batch.scores_of_targets(np.where(mask, 0, -INF).astype(np.float32))
            return rl.segment_log_softmax(logits, batch.actions.offsets)

        search = rl.BatchSearch(rl.as_table(task), "beam", searches=1, width=64, max_states=2000, scores="policy",
                                observation=encoder)
        result = search.run(scores)
        assert result.status[0] == result.SOLVED
        return len(result.plans()[0]), int(result.states[0])

    (length, states), (merged_length, merged_states) = run(False), run(True)
    assert merged_length == length and merged_states < states


# ------------------------------------------------------------------------------------------------ popcount


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"])
def test_popcount_counts_the_bits_of_every_integer_type(backend, dtype):
    if backend.name == "jax" and dtype.endswith("64"):
        pytest.skip("64-bit integers need JAX x64")
    info, r = np.iinfo(dtype), np.random.default_rng(1)
    x = r.integers(info.min, info.max, (7, 5), dtype=dtype, endpoint=True)
    x[0] = [0, 1, info.min, info.max, info.max - 1]
    got = backend.back(rl.popcount(backend.to(x)))
    mask = (1 << info.bits) - 1
    assert got.dtype == np.int32
    assert got.tolist() == [[(int(v) & mask).bit_count() for v in row] for row in x]


def test_popcount_counts_goal_atoms(backend):
    task = text_task("gripper__prob05")
    states = np.array(task.encode([task.initial_state, *task.successor_states(task.initial_state)]))
    gpos, _ = rl.goal_masks(task)
    want = [sum(int(w).bit_count() for w in row & np.asarray(gpos)[0]) for row in states]
    rows, goal = states, np.array(gpos)
    if backend.name == "jax":
        rows, goal = rows.view(np.uint32), goal.view(np.uint32)
    elif backend.name != "numpy":
        rows, goal = rows.view(np.int64), goal.view(np.int64)
    assert backend.back(rl.popcount(backend.to(rows) & backend.to(goal)).sum(-1)).tolist() == want


# ------------------------------------------------------------------------------------------------ errors


def test_arguments_are_checked(backend):
    v, o = backend.to(np.zeros(4, np.float32)), backend.to(np.array([0, 1, 4], np.int32))
    ints, matrix = backend.to(np.zeros(4, np.int32)), backend.to(np.zeros((2, 2), np.float32))
    ids = backend.to(np.arange(2, dtype=np.int32))
    with pytest.raises(ValueError, match=r"mymyr: segment_max: 'values' must be float16 / bfloat16 / float32 / float64 "
                                         r"\[T\], not int32 \[4\]"):
        rl.segment_max(ints, o)
    with pytest.raises(ValueError, match=r"segment_entropy: 'logits' must be .* \[T\], not float32 \[2, 2\]"):
        rl.segment_entropy(matrix, o)
    for bad in (v, matrix, backend.to(np.zeros(0, np.int32)), backend.to(np.zeros(3, np.int16))):
        with pytest.raises(ValueError, match=r"'offsets' must be int32 / int64 \[G \+ 1\]"):
            rl.segment_log_softmax(v, bad)
        with pytest.raises(ValueError, match=r"segment_pad: 'offsets' must be int32 / int64 \[G \+ 1\]"):
            rl.segment_pad(bad, 2)
    with pytest.raises(ValueError, match="segment_topk: k must be at least 1, not 0"):
        rl.segment_topk(v, o, 0)
    with pytest.raises(TypeError, match="segment_pad: width must be an int, not float"):
        rl.segment_pad(o, 2.0)
    with pytest.raises(ValueError, match="segment_pad: size must be at least 0, not -1"):
        rl.segment_pad(o, 2, size=-1)
    with pytest.raises(ValueError, match=r"segment_sample: 'env_ids' must be int32 / int64 / uint32 / uint64 \[2\], "
                                         r"not int32 \[4\]"):
        rl.segment_sample(v, o, seed=0, env_ids=ints, draws=ids)
    with pytest.raises(ValueError, match=r"segment_sample: 'draws' must be .* \[2\], not float32 \[4\]"):
        rl.segment_sample(v, o, seed=0, env_ids=ids, draws=v)
    with pytest.raises(TypeError):
        rl.segment_sample(v, o, seed=0.5, env_ids=ids, draws=ids)
    with pytest.raises(ValueError, match=r"segment_take: 'index' must be int32 / int64 \[2\] or \[2, K\], not int32 "
                                         r"\[4\]"):
        rl.segment_take(v, o, ints)
    with pytest.raises(ValueError, match=r"segment_take: 'index' must be int32 / int64 .*, not float32 \[4\]"):
        rl.segment_take(v, o, v)
    with pytest.raises(ValueError, match=r"segment_take: 'offsets' must be int32 / int64 \[G \+ 1\]"):
        rl.segment_take(v, v, ids)
    with pytest.raises(ValueError, match=r"segment_take: 'values' must be .* \[T, ...\], not float32 \[\]"):
        rl.segment_take(backend.to(np.array(1, np.float32)), o, ids)
    with pytest.raises(TypeError, match="segment_take: fill must be an int, not float"):
        rl.segment_take(ints, o, ids, fill=0.5)
    with pytest.raises(TypeError, match="segment_take: fill must be a number, not str"):
        rl.segment_take(v, o, ids, fill="0")
    with pytest.raises(ValueError, match="popcount: 'x' must be"):
        rl.popcount(v)
    flags = backend.to(np.zeros((2, 2), bool))
    with pytest.raises(ValueError, match=r"gae: 'terminated' must be bool \[2, 2\], not float32 \[2, 2\]"):
        rl.gae(matrix, matrix, matrix, flags, matrix, gamma=0.9, lam=0.9)
    with pytest.raises(ValueError, match=r"gae: 'rewards' must be .* \[K, N\], not float32 \[4\]"):
        rl.gae(v, v, flags, flags, v, gamma=0.9, lam=0.9)
    with pytest.raises(ValueError, match=r"gae: 'final_values' must be .* \[2, 2\], not float32 \[4\]"):
        rl.gae(matrix, matrix, flags, flags, v, gamma=0.9, lam=0.9)
    with pytest.raises(ValueError, match=r"gae: lam must be in \[0, 1\], not 1.5"):
        rl.gae(matrix, matrix, flags, flags, matrix, gamma=0.9, lam=1.5)


def test_arrays_in_the_place_of_python_numbers_are_refused(other):
    """To read the number of a device array would wait for the device."""
    v, o, ids = other.to(np.zeros(4, np.float32)), other.to(np.array([0, 1, 4])), other.to(np.arange(2))
    two, matrix, flags = other.to(np.array(2)), other.to(np.zeros((2, 2), np.float32)), other.to(np.zeros((2, 2), bool))
    steps = (matrix, matrix, flags, flags, matrix)
    for name, call in (("k must be an int", lambda: rl.segment_topk(v, o, two)),
                       ("width must be an int", lambda: rl.segment_pad(o, two)),
                       ("size must be an int", lambda: rl.segment_pad(o, 2, size=two)),
                       ("fill must be a number", lambda: rl.segment_take(v, o, ids, fill=two)),
                       ("gamma must be a number", lambda: rl.gae(*steps, gamma=two, lam=1)),
                       ("lam must be a number", lambda: rl.gae(*steps, gamma=1, lam=two))):
        with pytest.raises(TypeError, match=name):
            call()
    if other.name == "jax":
        return
    for bad in (two.int(), two.double(), two[None]):
        with pytest.raises(ValueError, match=r"segment_sample: 'seed' must be int64 \[\], not"):
            rl.segment_sample(v, o, seed=bad, env_ids=ids, draws=ids)
    with pytest.raises(TypeError, match="segment_sample: seed must be an int, not Tensor"):
        rl.segment_sample(np.zeros(4, np.float32), np.array([0, 4]), seed=two, env_ids=np.arange(1), draws=np.arange(1))


def test_arrays_of_other_frameworks_and_lists_are_refused(other):
    v, o = np.zeros(4, np.float32), np.array([0, 4], np.int32)
    with pytest.raises(TypeError, match="segment_max: 'offsets' must be an array of the framework of 'values'"):
        rl.segment_max(other.to(v), o)
    with pytest.raises(TypeError, match="expected a NumPy array, a torch tensor or a JAX array, not list"):
        rl.segment_max([0.0], o)


def test_tensors_on_two_devices_are_refused():
    torch = pytest.importorskip("torch")
    device = gpu_device()
    from mymyr.rl.torch import rng

    with pytest.raises(ValueError, match="segment_max: 'offsets' is on cpu, 'values' on cuda:0"):
        rl.segment_max(torch.zeros(3, device=device), torch.tensor([0, 3]))
    ids = torch.zeros(1, dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="segment_sample: 'seed' is on cpu, 'logits' on cuda:0"):
        rl.segment_sample(torch.zeros(3, device=device), torch.tensor([0, 3], device=device), seed=torch.tensor(1),
                          env_ids=ids, draws=ids)
    with pytest.raises(ValueError, match="block: 'seed' must be an int or an int64 tensor .* on cuda:0, not .* on cpu"):
        rng.block(torch.tensor(1), ids, ids, 0)


@pytest.mark.parametrize("name", ["segment_max", "segment_argmax", "segment_log_softmax"])
def test_decreasing_offsets_raise_in_numpy(name):
    with pytest.raises(ValueError, match="'offsets' must not decrease"):
        getattr(rl, name)(np.zeros(4, np.float32), np.array([0, 3, 2, 4]))


# ------------------------------------------------------------------------------------------------ compiled and captured


SEED = 2**35 + 1


def everything(rl_logits, offsets, envs, draws, seed=SEED):
    """Every helper of a policy step."""
    x = rl_logits
    slot = rl.segment_sample(x, offsets, seed=seed, env_ids=envs, draws=draws)
    index, mask, overflow = rl.segment_pad(offsets, 4, size=x.shape[0])
    best, order = rl.segment_topk(x, offsets, 3)
    value = rl.segment_entropy(x, offsets)  # the logits serve as q values too
    keys = rl.segment_unique((x > 0) * 1, offsets)
    return (*keys, rl.segment_improve(x, x, offsets), rl.segment_improve(x, x, offsets, (x > 0) * 3, value),
            slot, rl.segment_argmax(x, offsets), best, order, index, mask, overflow,
            rl.segment_take(x, offsets, slot), rl.segment_take(x, offsets, order, fill=-INF),
            rl.segment_take(x > 0, offsets, slot, fill=1),
            rl.segment_max(x, offsets), rl.segment_logsumexp(x, offsets), rl.segment_log_softmax(x, offsets),
            rl.segment_entropy(x, offsets))


def same_step(got, want):
    for a, b in zip(got, want, strict=True):
        a, b = np.asarray(a), np.asarray(b)
        if np.issubdtype(b.dtype, np.floating):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
        else:
            np.testing.assert_array_equal(a, b)


def step_inputs(seed):
    logits, offsets = random_batch(seed, minus_inf=0.2)
    r = np.random.default_rng(seed)
    return logits, offsets, np.arange(24, dtype=np.int32), r.integers(0, 2**31, 24).astype(np.int32)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("device", ["torch", "cuda"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_torch_compile_traces_without_graph_breaks(device, dynamic):
    backend = Backend(device)
    torch = backend.torch
    try:
        run = torch.compile(everything, backend="aot_eager", fullgraph=True, dynamic=dynamic)
        for seed in range(2):
            inputs = step_inputs(seed)
            same_step(map(backend.back, run(*map(backend.to, inputs))), everything(*inputs))

        def loss(logits, offsets, rewards, values, terminated, truncated, final, words):
            advantages, _ = rl.gae(rewards, values, terminated, truncated, final, gamma=0.9, lam=0.8)
            log_p = rl.segment_log_softmax(logits, offsets)
            chosen = rl.segment_take(log_p, offsets, rl.segment_argmax(logits, offsets))
            top, entropy = rl.segment_max(logits, offsets), rl.segment_entropy(logits, offsets)
            return ((chosen.nan_to_num(neginf=0.0) + top.nan_to_num(neginf=0.0) + entropy) * advantages[0]).sum() \
                + rl.popcount(words).sum()

        logits, offsets = random_batch(1, tail=2)
        data = [backend.to(x) for x in (offsets, *window(6, 24), np.arange(10))]
        a, b = (backend.to(logits).requires_grad_() for _ in range(2))
        eager, compiled = loss(a, *data), torch.compile(loss, backend="aot_eager", fullgraph=True)(b, *data)
        eager.backward()
        compiled.backward()
        torch.testing.assert_close(compiled, eager)
        torch.testing.assert_close(b.grad, a.grad)
    finally:
        torch.compiler.reset()


@pytest.mark.needs_gil
@pytest.mark.torch_compile
@pytest.mark.parametrize("device", ["torch", "cuda"])
@pytest.mark.parametrize("dynamic", [None, True])
def test_compiled_helpers_serve_batches_of_any_size(device, dynamic):
    """The numbers of entries and environments of a batch are dynamic: after two batches nothing compiles again, and the
    seed of the environments is an input."""
    backend = Backend(device)
    torch = backend.torch

    def policy(logits, offsets, envs, draws, seed, rewards, values, terminated, truncated, final):
        return (*everything(logits, offsets, envs, draws, seed),
                *rl.gae(rewards, values, terminated, truncated, final, gamma=0.9, lam=0.8))

    try:
        run = torch.compile(policy, backend="aot_eager", fullgraph=True, dynamic=dynamic)
        for batch in range(12):  # torch compiles a function for at most 8 shapes
            segments = 20 + batch
            logits, offsets = random_batch(batch, minus_inf=0.2, segments=segments, longest=9 + batch)
            counters = np.arange(segments, dtype=np.int32) * (batch + 1)
            data = window(6 + batch % 3, segments, seed=batch)
            inputs = logits, offsets, counters, counters[::-1].copy()
            tensors = [backend.to(x) for x in (*inputs, np.array(batch), *data)]
            with torch.compiler.set_stance("default" if batch < 2 else "fail_on_recompile"):
                got = run(*tensors)
            same_step(map(backend.back, got), policy(*inputs, batch, *data))
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("device", ["torch", "cuda"])
def test_autocast_does_not_change_the_results(device):
    """A policy calls the helpers inside the autocast region of its network."""
    backend = Backend(device)
    torch = backend.torch
    inputs = [backend.to(x) for x in step_inputs(9)]
    data = [backend.to(x) for x in window(12, 5)]
    want = [*everything(*inputs), *rl.gae(*data, gamma=0.9, lam=0.8)]
    with torch.autocast(backend.device.type, dtype=torch.bfloat16):
        got = [*everything(*inputs), *rl.gae(*data, gamma=0.9, lam=0.8)]
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


def test_device_helpers_do_not_wait():
    """Forward and backward return while the device still sleeps, and torch counts no synchronization."""
    torch = pytest.importorskip("torch")
    device = gpu_device()
    backend = Backend("cuda")
    inputs = [backend.to(x) for x in step_inputs(3)]
    data = [backend.to(x) for x in window(12, 5)]
    words, seed = torch.arange(100, device=device), torch.tensor(SEED, device=device)

    def call():
        x = inputs[0].clone().requires_grad_()
        out = everything(x, *inputs[1:], seed)
        sum(torch.where(y.isfinite(), y, 0).sum() for y in out if y.requires_grad).backward()
        return [y.detach() for y in out] + [x.grad, *rl.gae(*data, gamma=0.9, lam=0.8), rl.popcount(words)]

    for _ in range(2):  # torch's allocator
        want = call()
    torch.cuda.synchronize()
    torch.cuda._sleep(SLEEP_CYCLES)
    sentinel = torch.cuda.Event()
    sentinel.record()
    got = call()
    early = not sentinel.query()
    torch.cuda.synchronize()
    assert early, "a policy helper waited for the device"
    same_step(map(backend.back, got), map(backend.back, want))
    with no_host_waits():
        call()


def test_captured_steps_replay_with_new_contents():
    torch = pytest.importorskip("torch")
    gpu_device()
    backend = Backend("cuda")
    first, second = step_inputs(4), step_inputs(5)
    size = max(len(first[0]), len(second[0]))
    first, second = (((np.append(x[0], np.full(size - len(x[0]), NAN, np.float32))), *x[1:]) for x in (first, second))
    live = [backend.to(x) for x in (*first, np.array(SEED))]
    data = [backend.to(x) for x in window(9, 24)]

    def step():
        advantages, returns = rl.gae(*data, gamma=0.9, lam=0.8)
        return (*everything(*live), advantages, returns, rl.popcount(live[3]))

    step()
    graph = torch.cuda.CUDAGraph()
    with cuda_graph(graph):
        out = step()
    for inputs in ((*second, np.array(7)), (*first, np.array(SEED)), (*second, np.array(8))):
        for x, new in zip(live, inputs):
            x.copy_(backend.to(new))
        graph.replay()
        got = [backend.back(x) for x in out]
        same_step(got[: len(got) - 3], everything(*inputs[:-1], int(inputs[-1])))
        eager = [backend.back(x) for x in step()]
        for a, b in zip(got, eager):
            np.testing.assert_array_equal(a, b)


def test_a_captured_rollout_draws_with_the_environments_counters():
    torch = pytest.importorskip("torch")
    device = gpu_device()
    from mymyr.rl.torch import BatchedEnv, expand_flat, register

    task = text_task("gripper__prob05")
    handle = register(task)
    ids = torch.arange(6, device=device)

    def policy(env, *_):
        exp = expand_flat(handle, env.states, env.task_ids, 64 * 6, rows=False, hashes=True)
        return rl.segment_sample(scores_of(exp[7]), exp[5], seed=21, env_ids=ids, draws=env.draws)

    env = BatchedEnv(task, 6, seed=21, max_steps=5, device=device)
    rollout = env.capture(4, policy)
    env.reset()
    env.set_seed(21)
    want = sampled_rollout(task, 6, 0, 8, "cpu")
    states = []
    for part in range(2):
        rollout.replay()
        states.append(env.states.cpu())
    assert torch.equal(states[0], want[2][3]) and torch.equal(states[1], want[2][7])


def test_a_captured_policy_follows_the_seed_of_its_environments():
    torch = pytest.importorskip("torch")
    device = gpu_device()
    from mymyr.rl.torch import BatchedEnv, expand_flat, register

    task = text_task("gripper__prob05")
    handle = register(task)

    def policy(env, *_):
        exp = expand_flat(handle, env.states, env.task_ids, 64 * 6, rows=False, hashes=True)
        ids = torch.arange(6, device=env.device)
        return rl.segment_sample(scores_of(exp[7]), exp[5], seed=env.seed, env_ids=ids, draws=env.draws)

    env, twin = (BatchedEnv(task, 6, seed=21, max_steps=50, device=d) for d in (device, "cpu"))
    rollout = env.capture(8, policy)
    reached = []
    for seed in (21, 1234, 2**63 + 9):
        for e in (env, twin):
            e.reset()
            e.set_seed(seed)
        rollout.replay()
        for _ in range(8):
            twin.step(policy(twin))
        assert torch.equal(env.states.cpu(), twin.states)
        reached.append(twin.states.clone())
    assert not torch.equal(reached[0], reached[1])


def test_a_captured_step_reads_no_entry_past_an_overflowed_expansion():
    """The offsets of an expansion with more rows than its capacity count the missing ones: the graph sets the status
    and gives the states whose entries are not there the fill."""
    torch = pytest.importorskip("torch")
    device = gpu_device()
    from mymyr.rl.torch import BatchedEnv, expand_flat, register

    task = text_task("gripper__prob05")
    handle, ids = register(task), torch.arange(6, device=device)
    env = BatchedEnv(task, 6, seed=1, device=device)
    full = expand_flat(handle, env.states, env.task_ids, 64 * 6, rows=False)[5].tolist()

    def step(capacity):
        exp = expand_flat(handle, env.states, env.task_ids, capacity, rows=False)
        offsets, logits = exp[5], exp[2].float()
        action = rl.segment_sample(logits, offsets, seed=env.seed, env_ids=ids, draws=env.draws)
        taken = rl.segment_take(rl.segment_log_softmax(logits, offsets), offsets, action, fill=1.0)
        return exp[10], action, taken, *rl.segment_pad(offsets, 8, size=capacity)

    capacity = full[2] + 1
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):  # a capture takes the expansions that its stream has run before
        step(capacity)
    with cuda_graph(graph, stream=stream):
        out = step(capacity)
    graph.replay()
    status, action, taken, index, mask, overflow = (x.cpu() for x in out)
    held = np.diff(np.minimum(full, capacity)).tolist()
    assert int(status) == 1 and held[-1] == 0 < full[-1] - full[-2]
    assert (action >= 0).tolist() == (taken <= 0).tolist() == [n > 0 for n in held] and (taken[action < 0] == 1).all()
    assert mask.sum(1).tolist() == [min(n, 8) for n in held] and int(index.max()) < capacity
    assert overflow.tolist() == [min(n, 8) < m for n, m in zip(held, np.diff(full))]


# ------------------------------------------------------------------------------------------------ JAX transformations


def test_jit_vmap_and_scan():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    inputs = step_inputs(6)
    want = everything(*inputs)
    arrays = [jnp.asarray(x) for x in inputs]
    same_step(jax.jit(everything)(*arrays), want)
    others = step_inputs(6)[0][::-1].copy()  # NaN of the tail moves into the first segments
    others = np.nan_to_num(others, nan=1.0)
    batch = jax.jit(jax.vmap(everything, in_axes=(0, None, None, 0)))(
        jnp.stack([arrays[0], jnp.asarray(others)]), arrays[1], arrays[2], jnp.stack([arrays[3], arrays[3] + 1]))
    same_step([x[0] for x in batch], want)
    same_step([x[1] for x in batch], everything(others, inputs[1], inputs[2], inputs[3] + 1))

    def body(draws, _):
        return draws + 1, rl.segment_sample(arrays[0], arrays[1], seed=2, env_ids=arrays[2], draws=draws)

    _, slots = jax.lax.scan(body, arrays[3], None, length=5)
    for t in range(5):
        np.testing.assert_array_equal(slots[t], rl.segment_sample(inputs[0], inputs[1], seed=2, env_ids=inputs[2],
                                                                  draws=inputs[3] + t))


def test_jax_keys_and_state_counters_draw_like_a_seed():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    logits, offsets, envs, draws = step_inputs(8)
    v, o, e = jnp.asarray(logits), jnp.asarray(offsets), jnp.asarray(envs)
    want = rl.segment_sample(logits, offsets, seed=77, env_ids=envs, draws=draws)
    for seed in (77, jax.random.key(77), jax.random.PRNGKey(77)):
        for d in (jnp.asarray(draws), jnp.asarray(draws.astype(np.uint32)),
                  jnp.asarray(draws.astype(np.int64).view(np.uint32).reshape(-1, 2))):
            got = jax.jit(lambda s, d: rl.segment_sample(v, o, seed=s, env_ids=e.astype(jnp.uint32), draws=d))(seed, d)
            np.testing.assert_array_equal(got, want)
    want = rl.segment_sample(logits, offsets, seed=-5, env_ids=envs, draws=draws)
    for seed in (jnp.int32(-5), jnp.int16(-5)):  # and a seed below 0
        got = jax.jit(lambda s: rl.segment_sample(v, o, seed=s, env_ids=e, draws=jnp.asarray(draws)))(seed)
        np.testing.assert_array_equal(got, want)
    negative = -draws.astype(np.int64) - 1  # a counter below 0 has the bits of its two's complement
    got = rl.segment_sample(v, o, seed=1, env_ids=e, draws=jnp.asarray(negative.astype(np.int32)))
    np.testing.assert_array_equal(got, rl.segment_sample(logits, offsets, seed=1, env_ids=envs, draws=negative))


def test_jax_double_precision():
    jax = pytest.importorskip("jax")
    values, offsets = random_batch(9, ties=True, minus_inf=0.2, dtype=np.float64)
    values = values * 1.1
    ids = np.arange(24, dtype=np.int64)
    with jax.enable_x64(True):
        v, o, e = (jax.numpy.asarray(x) for x in (values, offsets.astype(np.int64), ids))
        for name in REDUCTIONS:
            got = getattr(rl, name)(v, o)
            assert got.dtype == (np.int64 if name == "segment_argmax" else np.float64)
            np.testing.assert_allclose(got, reference(name, values, offsets), rtol=1e-14, atol=1e-14)
        for a, b in zip(rl.segment_topk(v, o, 3), rl.segment_topk(values, offsets, 3)):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(rl.segment_sample(v, o, seed=4, env_ids=e, draws=e),
                                      rl.segment_sample(values, offsets, seed=4, env_ids=ids, draws=ids))
        words = np.array([-1, 0, 5], np.int64)
        assert rl.popcount(jax.numpy.asarray(words)).tolist() == [64, 0, 2]
