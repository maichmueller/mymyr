#pragma once
// Counter-based instance sampling, the draws of mymyr.rl.InstanceSampler bit for bit: an environment's k-th sampled
// instance is a function of (seed, env id, k) and the distribution alone, not of the batch, the thread, the device or
// the action RNG.
//
// A distribution over I instances is one table T of I u32: T_i / 2^32 is the share of the instances 0 .. i. The table
// of the weights w_0 .. w_{I-1} (finite, not negative, not all zero):
//
//   E    with 2^(E-1) <= max w < 2^E
//   q_i  = floor(w_i * 2^(32 - E))
//   C_i  = q_0 + ... + q_i                              exact in u64: C_{I-1} < 2^63
//   T_i  = min(ceil(C_i * 2^32 / C_{I-1}), 2^32 - 1)
//   draw = the first i with T_i > min(bits, 2^32 - 2)   bits: the 32-bit hash of rng::instance_bits
//
// It is computed with integers from the weights' bit patterns, so every backend and both float types give the same
// table, whatever the floating-point mode. Equal weights draw floor(bits * I / 2^32). An instance with a weight below
// about 2^-32 of the largest is never drawn, as one with weight 0.
//
// The environments draw inside reset and step (rl/env.hpp: EnvConfig::instance_thresholds,
// EnvBatch::instance_thresholds, EnvBatch::reset_counts): the host env, the device env, the CPU pool, and the torch and
// JAX environments built on them.

#include "mymyr/core/types.hpp"
#include "mymyr/rl/rng.hpp"

#if !defined(__CUDA_ARCH__)
#include <bit>
#endif
#include <vector>

namespace mymyr::rl
{
/// The magnitude of a weight, given by the bit pattern of a double (f64) or a float (its low 32 bits), as mantissa *
/// 2^exponent. False for a negative, an infinite and a NaN weight.
MYMYR_HD bool weight_parts(u64 bits, bool f64, u64& mantissa, i32& exponent)
{
    const u32 digits = f64 ? 52 : 23;  // of the stored mantissa
    const u32 special = f64 ? 0x7FF : 0xFF;
    const u64 stored = bits & ((u64{1} << digits) - 1);
    const u32 e = static_cast<u32>(bits >> digits) & special;
    const bool negative = (bits >> (f64 ? 63 : 31)) & 1;
    if (e == special || (negative && (e || stored)))
        return false;
    mantissa = e ? stored | (u64{1} << digits) : stored;
    exponent = static_cast<i32>(e ? e : 1) - (f64 ? 1075 : 150);
    return true;
}

/// The E of one weight, mantissa > 0: 2^(E-1) <= mantissa * 2^exponent < 2^E.
MYMYR_HD i32 weight_top(u64 mantissa, i32 exponent)
{
#if defined(__CUDA_ARCH__)
    return exponent + 64 - __clzll(mantissa);
#else
    return exponent + static_cast<i32>(std::bit_width(mantissa));
#endif
}

/// q of a weight: floor(mantissa * 2^(32 - top + exponent)), top = E of the largest weight.
MYMYR_HD u32 weight_units(u64 mantissa, i32 exponent, i32 top)
{
    const i32 shift = 32 - top + exponent;
    if (!mantissa || shift <= -64)
        return 0;
    return static_cast<u32>(shift >= 0 ? mantissa << shift : mantissa >> -shift);
}

/// T of a prefix sum: min(ceil(sum * 2^32 / total), 2^32 - 1), for sum <= total and 0 < total < 2^63.
MYMYR_HD u32 threshold(u64 sum, u64 total)
{
    if (sum == total)
        return 0xFFFFFFFFu;
    u64 rest = sum;
    u32 t = 0;
    for (int bit = 0; bit < 32; ++bit)  // the 32 fraction bits of sum / total; rest < total
    {
        rest <<= 1;
        t <<= 1;
        if (rest >= total)
        {
            rest -= total;
            t |= 1;
        }
    }
    return t + (rest && t != 0xFFFFFFFFu ? 1 : 0);
}

/// The table [n] of the weights [n], doubles (f64) or floats. Throws std::invalid_argument for a negative or non-finite
/// weight and for weights that are all zero; `out` is then unchanged.
void instance_thresholds(const void* weights, bool f64, u32 n, u32* out);
[[nodiscard]] std::vector<u32> instance_thresholds(const std::vector<double>& weights);
/// The table of `instances` equal weights.
[[nodiscard]] std::vector<u32> uniform_thresholds(u32 instances);
}  // namespace mymyr::rl
