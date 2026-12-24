// Instance distributions (rl/sampling.hpp): the table of weights against exact arithmetic, for doubles and floats over
// their whole range; the draws of equal weights are the scaled hash; draws at the thresholds; invalid weights.

#include "mymyr/rl/rng.hpp"
#include "mymyr/rl/sampling.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace mymyr;

namespace
{
/// The table by its definition: exact scaling of doubles, 128-bit integers for the quotients.
std::vector<u32> exact(const std::vector<double>& w)
{
    int E = 0;
    (void)std::frexp(*std::max_element(w.begin(), w.end()), &E);
    std::vector<u128> sums;
    u128 sum = 0;
    for (const double x : w)
        sums.push_back(sum += static_cast<u64>(std::floor(std::ldexp(x, 32 - E))));
    std::vector<u32> t;
    for (const u128 c : sums)
        t.push_back(static_cast<u32>(std::min<u128>(((c << 32) + sum - 1) / sum, 0xFFFFFFFFu)));
    return t;
}

std::vector<std::vector<double>> weights()
{
    std::mt19937_64 gen(7);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::normal_distribution<double> normal(0.0, 8.0);
    std::vector<std::vector<double>> out;
    for (const u32 n : {1u, 2u, 3u, 7u, 64u, 1000u, 4096u})
        for (int kind = 0; kind < 6; ++kind)
        {
            std::vector<double> w(n);
            for (double& x : w)
                x = kind == 0   ? unit(gen)
                    : kind == 1 ? std::exp(normal(gen))
                    : kind == 2 ? 1.0 / 3.0
                    : kind == 3 ? (unit(gen) < 0.8 ? 0.0 : unit(gen))                             // mostly zeros
                    : kind == 4 ? std::ldexp(1.0, static_cast<int>(gen() % 2097) - 1074)          // the whole range
                                : 5e-324 * static_cast<double>(gen() % 9);                        // subnormal
            if (*std::max_element(w.begin(), w.end()) == 0)
                w[gen() % n] = kind == 5 ? 5e-324 : 1.0;
            out.push_back(std::move(w));
        }
    return out;
}
}  // namespace

TEST(InstanceSampling, TablesEqualExactArithmetic)
{
    for (const std::vector<double>& w : weights())
    {
        const u32 n = static_cast<u32>(w.size());
        const std::vector<u32> t = rl::instance_thresholds(w);
        ASSERT_EQ(t, exact(w)) << n;
        EXPECT_TRUE(std::is_sorted(t.begin(), t.end()));
        EXPECT_EQ(t.back(), 0xFFFFFFFFu);
        for (u32 i = 0; i < n; ++i)
            if (w[i] == 0)
            {
                EXPECT_EQ(t[i], i ? t[i - 1] : 0u);
            }
        // floats: the table of the same values as doubles
        std::vector<float> f(n);
        std::vector<double> wide(n);
        for (u32 i = 0; i < n; ++i)
            wide[i] = f[i] = static_cast<float>(std::min(w[i], 3e38));
        if (*std::max_element(f.begin(), f.end()) == 0)
            continue;
        std::vector<u32> of_floats(n);
        rl::instance_thresholds(f.data(), false, n, of_floats.data());
        EXPECT_EQ(of_floats, exact(wide)) << n;
    }
}

TEST(InstanceSampling, EqualWeightsDrawTheScaledHash)
{
    for (const u32 n : {1u, 2u, 3u, 5u, 7u, 1000u, 4096u, 65537u})
    {
        const std::vector<u32> t = rl::uniform_thresholds(n);
        EXPECT_EQ(t, rl::instance_thresholds(std::vector<double>(n, 0.1)));
        const auto expect = [&](u32 bits)
        {
            const i32 scaled = static_cast<i32>((u64{bits} * n) >> 32);
            ASSERT_EQ(rl::rng::pick_instance(bits, n, t.data()), scaled) << n << " " << bits;
        };
        for (const u32 at : t)
            for (const u32 bits : {at - 1, at, at + 1})
                expect(bits);
        for (u32 k = 0; k < 4096; ++k)
            expect(rl::rng::instance_bits(17, k, k % 5));
    }
}

TEST(InstanceSampling, DrawsAreTheFirstInstanceAboveTheHash)
{
    for (const std::vector<double>& w : weights())
    {
        const u32 n = static_cast<u32>(w.size());
        if (n > 64)
            continue;
        const std::vector<u32> t = rl::instance_thresholds(w);
        std::vector<u32> hashes{0u, 0xFFFFFFFEu, 0xFFFFFFFFu};
        for (const u32 at : t)
            for (const u32 bits : {at - 1, at, at + 1})
                hashes.push_back(bits);
        for (u32 k = 0; k < 256; ++k)
            hashes.push_back(rl::rng::instance_bits(~u64{0} - k, k, k));
        for (const u32 bits : hashes)
        {
            u32 want = 0;
            while (t[want] <= std::min(bits, 0xFFFFFFFEu))
                ++want;
            const i32 got = rl::rng::pick_instance(bits, n, t.data());
            ASSERT_EQ(got, static_cast<i32>(want)) << bits;
            ASSERT_GT(w[static_cast<u32>(got)], 0.0);
        }
        EXPECT_EQ(rl::rng::instance_draw(3, 4, 5, n, t.data()),
                  rl::rng::pick_instance(rl::rng::instance_bits(3, 4, 5), n, t.data()));
    }
    // no table draws outside the instances
    const std::vector<std::vector<u32>> any{std::vector<u32>(5, 0u), std::vector<u32>(5, 0xFFFFFFFFu), {9, 3, 7, 1, 0}};
    for (const std::vector<u32>& t : any)
        for (const u32 bits : {0u, 5u, 0xFFFFFFFFu})
        {
            const i32 got = rl::rng::pick_instance(bits, 5, t.data());
            EXPECT_TRUE(got >= 0 && got < 5);
        }
}

TEST(InstanceSampling, InvalidWeightsThrow)
{
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<std::vector<double>> invalid{{1, -1},   {-1e-40, 1}, {nan, 1}, {1, inf},
                                                   {-inf, 1}, {0, 0},      {-0.0},   {}};
    for (const std::vector<double>& w : invalid)
    {
        std::vector<u32> t(w.size(), 77u);
        const u32 n = static_cast<u32>(w.size());
        EXPECT_THROW(rl::instance_thresholds(w.data(), true, n, t.data()), std::invalid_argument);
        EXPECT_EQ(t, std::vector<u32>(w.size(), 77u));
        std::vector<float> f(w.begin(), w.end());
        EXPECT_THROW(rl::instance_thresholds(f.data(), false, n, t.data()), std::invalid_argument);
        EXPECT_EQ(t, std::vector<u32>(w.size(), 77u));
    }
    EXPECT_EQ(rl::instance_thresholds(std::vector<double>{-0.0, 1.0}), (std::vector<u32>{0u, 0xFFFFFFFFu}));
}
