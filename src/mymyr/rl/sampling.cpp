// The table of an instance distribution from its weights (include/mymyr/rl/sampling.hpp).

#include "mymyr/rl/sampling.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace mymyr::rl
{
void instance_thresholds(const void* weights, bool f64, u32 n, u32* out)
{
    const auto parts = [&](u32 i, u64& mantissa, i32& exponent)
    {
        u64 bits = 0;
        if (f64)
            std::memcpy(&bits, static_cast<const double*>(weights) + i, 8);
        else
        {
            u32 low;
            std::memcpy(&low, static_cast<const float*>(weights) + i, 4);
            bits = low;
        }
        return weight_parts(bits, f64, mantissa, exponent);
    };
    constexpr i32 none = std::numeric_limits<i32>::min();
    i32 top = none;
    for (u32 i = 0; i < n; ++i)
    {
        u64 m = 0;
        i32 e = 0;
        if (!parts(i, m, e))
            throw std::invalid_argument("mymyr: instance weights must be finite and not negative (instance " +
                                        std::to_string(i) + ")");
        if (m)
            top = std::max(top, weight_top(m, e));
    }
    if (top == none)
        throw std::invalid_argument("mymyr: instance weights must not be all zero");
    std::vector<u64> sums(n);
    u64 sum = 0;
    for (u32 i = 0; i < n; ++i)
    {
        u64 m = 0;
        i32 e = 0;
        parts(i, m, e);
        sums[i] = sum += weight_units(m, e, top);
    }
    for (u32 i = 0; i < n; ++i)
        out[i] = threshold(sums[i], sum);
}

std::vector<u32> instance_thresholds(const std::vector<double>& weights)
{
    std::vector<u32> out(weights.size());
    instance_thresholds(weights.data(), true, static_cast<u32>(weights.size()), out.data());
    return out;
}

std::vector<u32> uniform_thresholds(u32 instances)
{
    std::vector<u32> out(instances);
    for (u32 i = 0; i < instances; ++i)
        out[i] = threshold(u64{i} + 1, instances);
    return out;
}
}  // namespace mymyr::rl
