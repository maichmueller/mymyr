// Freeing a search's large structures off the caller's thread (src/mymyr/core/background_free.hpp):
//   - dispose() leaves structures below the threshold with the caller and hands larger ones to a background thread;
//   - while one background free runs, the next large bundle is freed on the caller's thread before dispose() returns;
//   - the objects of one dispose() are one bundle, freed together by one thread;
//   - DisposeOnExit disposes of its objects however its scope ends, an exception included.

#include "../../../src/mymyr/core/background_free.hpp"
#include "../../../src/mymyr/search/node_store.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace mymyr;
using mymyr::detail::BackgroundFree;
using mymyr::detail::dispose;
using mymyr::detail::DisposeOnExit;
using mymyr::detail::k_background_free_bytes;

namespace
{
/// Waits (up to a few seconds) until no background free runs.
bool background_idle()
{
    for (int i = 0; i < 5000 && BackgroundFree::busy(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return !BackgroundFree::busy();
}

/// Reports the thread that destroys it (when it still owns something), after waiting for `gate` if one is set.
struct Probe
{
    std::atomic<std::thread::id>* freed_by = nullptr;
    const std::atomic<bool>* gate = nullptr;
    u64 held = 0;

    Probe(std::atomic<std::thread::id>* f, u64 bytes, const std::atomic<bool>* g = nullptr) : freed_by(f), gate(g), held(bytes) {}
    Probe(Probe&& o) noexcept
        : freed_by(std::exchange(o.freed_by, nullptr)), gate(std::exchange(o.gate, nullptr)), held(std::exchange(o.held, 0))
    {
    }
    Probe& operator=(Probe&&) = delete;
    ~Probe()
    {
        if (!freed_by)
            return;
        while (gate && !gate->load())
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        freed_by->store(std::this_thread::get_id());
    }
    [[nodiscard]] u64 bytes() const noexcept { return held; }
};
}  // namespace

TEST(BackgroundFree, LargeBundlesAreFreedOffThreadSmallOnesStayWithTheCaller)
{
    ASSERT_TRUE(background_idle());
    const u64 w[1] = {1};
    search::detail::NodeStore small(1, 1, 0, 0), large(1, 1, 0, 0);
    small.push(w, 1, ~u32{0}, ~u32{0}, nullptr, 0, 0, false);
    large.push(w, 1, ~u32{0}, ~u32{0}, nullptr, 0, 0, false);
    EXPECT_FALSE(dispose(small.bytes(), std::move(small)));
    EXPECT_EQ(small.size(), 1u);  // below the threshold: the caller frees it
    EXPECT_TRUE(dispose(k_background_free_bytes, std::move(large)));
    EXPECT_EQ(large.size(), 0u);  // handed to the background thread
    EXPECT_TRUE(background_idle());

    std::atomic<std::thread::id> freed_by{};
    {
        Probe p(&freed_by, k_background_free_bytes);
        EXPECT_TRUE(dispose(p.bytes(), std::move(p)));
    }
    EXPECT_TRUE(background_idle());
    EXPECT_NE(freed_by.load(), std::thread::id{});
    EXPECT_NE(freed_by.load(), std::this_thread::get_id());
}

TEST(BackgroundFree, AtMostOneFreeInFlight)
{
    ASSERT_TRUE(background_idle());
    // a background free that cannot finish until the gate opens
    std::atomic<bool> gate{false};
    std::atomic<std::thread::id> first{}, second{}, third{};
    EXPECT_TRUE(dispose(k_background_free_bytes, Probe(&first, 0, &gate)));
    EXPECT_TRUE(BackgroundFree::busy());
    // the next large bundle is freed on this thread, before dispose() returns
    std::vector<u64> v(1000, 7);
    EXPECT_FALSE(dispose(k_background_free_bytes, Probe(&second, 0), std::move(v)));
    EXPECT_EQ(second.load(), std::this_thread::get_id());
    EXPECT_TRUE(v.empty());  // nothing is left with the caller
    EXPECT_EQ(first.load(), std::thread::id{});
    gate = true;
    ASSERT_TRUE(background_idle());
    EXPECT_NE(first.load(), std::this_thread::get_id());
    // once the slot is free again, the next large bundle goes to the background
    EXPECT_TRUE(dispose(k_background_free_bytes, Probe(&third, 0)));
    EXPECT_TRUE(background_idle());
    EXPECT_NE(third.load(), std::this_thread::get_id());
}

TEST(BackgroundFree, TheObjectsOfOneDisposeAreFreedTogether)
{
    ASSERT_TRUE(background_idle());
    std::atomic<std::thread::id> a{}, b{};
    std::vector<u64> words(1 << 16, 1);
    EXPECT_TRUE(dispose(k_background_free_bytes, Probe(&a, 0), std::move(words), Probe(&b, 0)));
    EXPECT_TRUE(words.empty());
    ASSERT_TRUE(background_idle());
    EXPECT_NE(a.load(), std::this_thread::get_id());
    EXPECT_EQ(a.load(), b.load());
}

TEST(BackgroundFree, DisposeOnExitDisposesHoweverTheScopeEnds)
{
    ASSERT_TRUE(background_idle());
    std::atomic<std::thread::id> large{}, small{};
    try
    {
        Probe p(&large, k_background_free_bytes);
        std::vector<u64> v(16, 1);
        const DisposeOnExit drop(p, v);
        throw std::runtime_error("the scope ends early");
    }
    catch (const std::runtime_error&)
    {
    }
    ASSERT_TRUE(background_idle());
    EXPECT_NE(large.load(), std::thread::id{});
    EXPECT_NE(large.load(), std::this_thread::get_id());
    {
        Probe p(&small, 1024);  // below the threshold: freed where it goes out of scope
        const DisposeOnExit drop(p);
    }
    EXPECT_EQ(small.load(), std::this_thread::get_id());
}
