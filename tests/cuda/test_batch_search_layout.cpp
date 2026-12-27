// The header of the layout of the searches of a batch (rl/batch_search_layout.hpp) compiles as device code, and its
// keys, hashes and status codes are the same on the device as on the host.

#include "batch_search_layout.hpp"

#include "mymyr/core/random.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <vector>

using namespace mymyr;
namespace bs = mymyr::rl::batch_search;

namespace
{
template<class T>
struct Pinned
{
    T* data = nullptr;
    explicit Pinned(usize n)
    {
        EXPECT_EQ(cudaHostAlloc(reinterpret_cast<void**>(&data), n * sizeof(T), cudaHostAllocDefault), cudaSuccess);
        for (usize i = 0; i < n; ++i)
            data[i] = T{};
    }
    ~Pinned() { cudaFreeHost(data); }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
};
}  // namespace

TEST(BatchSearchLayout, TheDeviceOrdersStatesAsTheHost)
{
    constexpr u32 n = 4096, searches = 3;
    constexpr f64 doubles[] = {0.0, -0.0, 1.0, -1.0, 0.5, 1e9, 1e-300, std::numeric_limits<f64>::infinity()};
    Pinned<test::KeyCase> cases(n);
    SplitMix64 rng(5);
    for (u32 i = 0; i < n; ++i)
    {
        test::KeyCase& c = cases.data[i];
        c.g = i % 3 ? static_cast<f64>(rng.bounded(1000)) / 8 : doubles[rng.bounded(8)];
        c.g0 = static_cast<f64>(rng.bounded(3));
        c.weight = 1.0 + static_cast<f64>(rng.bounded(4)) / 4;
        c.h = i % 5 ? static_cast<f32>(rng.bounded(100)) / 4 : static_cast<f32>(doubles[rng.bounded(8)]);
        c.seq = static_cast<u32>(rng.bounded(1u << 20));
        c.goal = static_cast<u32>(rng.bounded(2));
        for (u64& w : c.row)
            w = rng.bounded(~u64{0});
    }
    Pinned<test::KeyValues> out(n);
    Pinned<u32> control(usize{searches} * bs::k_control_words);
    rl::BatchSearchArrays arrays;
    arrays.searches = searches;
    arrays.control = control.data;
    ASSERT_EQ(test::launch_batch_search_layout(cases.data, n, out.data, arrays, nullptr), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (u32 i = 0; i < n; ++i)
        ASSERT_EQ(out.data[i], test::key_values(cases.data[i])) << "case " << i;
    for (u32 b = 0; b < searches; ++b)
        EXPECT_EQ(control.data[usize{b} * bs::k_control_words + bs::k_status],
                  bs::status_code(search::SearchStatus::Solved));
}
