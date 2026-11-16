// The node store of the IW-family passes (src/mymyr/search/node_store.hpp):
//   - a row never moves once pushed, however far the tree grows;
//   - a wider row widens the stride without touching the rows before it, which keep their own width and read back
//     zero-padded;
//   - numeric words, bindings, plans and flags round-trip;
//   - dispose() hands a large store to a background thread and leaves a small one with the caller; while one
//     background free runs, a second large store is freed on the caller's thread.

#include "../../../src/mymyr/search/node_store.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <thread>
#include <vector>

using namespace mymyr;
using namespace mymyr::search::detail;

namespace
{
std::vector<u64> row_of(u32 id, u32 n)
{
    std::vector<u64> w(n);
    for (u32 i = 0; i < n; ++i)
        w[i] = (u64{id} << 32) | (i + 1);
    return w;
}
}  // namespace

TEST(NodeStore, RowsNeverMoveWhileTheTreeGrows)
{
    constexpr u32 W = 300, N = 20000;  // ~48 MB of rows: many segments past the first
    NodeStore t(W, W, 0, 2);
    std::vector<const u64*> at;
    for (u32 i = 0; i < N; ++i)
    {
        const auto w = row_of(i, W);
        const ObjectId b[2] = {ObjectId{i}, ObjectId{i + 1}};
        t.push(w.data(), W, i ? i - 1 : ~u32{0}, i ? 7 : ~u32{0}, b, i ? 2 : 0, i, false);
        if (i % 97 == 0)
            at.push_back(t.view(i).w);
    }
    ASSERT_EQ(t.size(), N);
    for (u32 k = 0; k < at.size(); ++k)
    {
        const u32 id = k * 97;
        EXPECT_EQ(t.view(id).w, at[k]) << id;
        const auto w = row_of(id, W);
        EXPECT_TRUE(std::equal(w.begin(), w.end(), t.view(id).w)) << id;
    }
    EXPECT_GE(t.bytes(), u64{N} * W * sizeof(u64));
}

TEST(NodeStore, WideningKeepsEarlierRowsInPlace)
{
    NodeStore t(2, 64, 0, 1);
    const auto narrow = row_of(1, 2), wide = row_of(2, 40);
    t.push(narrow.data(), 2, ~u32{0}, ~u32{0}, nullptr, 0, 0, false);
    const u64* before = t.view(0).w;
    t.push(wide.data(), 40, 0, 3, nullptr, 0, 1, false);
    EXPECT_EQ(t.stride(), 40u);
    EXPECT_EQ(t.view(0).w, before);
    EXPECT_EQ(t.view(0).nw, 2u);
    EXPECT_EQ(t.view(1).nw, 40u);

    std::vector<u64> out;
    t.copy_words(0, out);
    ASSERT_EQ(out.size(), 40u);
    EXPECT_EQ(out[0], narrow[0]);
    EXPECT_EQ(out[1], narrow[1]);
    for (u32 i = 2; i < 40; ++i)
        EXPECT_EQ(out[i], 0u) << i;

    // equality ignores trailing zero words, so a narrow row equals its padded copy
    EXPECT_TRUE(t.view(0) == (StateView{out.data(), 40, nullptr, 0}));
    EXPECT_FALSE(t.view(0) == t.view(1));
}

TEST(NodeStore, NumericWordsFollowEachRow)
{
    NodeStore t(1, 8, 2, 0);
    const u64 a[1] = {0b101}, b[3] = {0b1, 0, 0b10};
    const u64 na[2] = {11, 12}, nb[2] = {21, 22};
    t.push(a, 1, na, ~u32{0}, ~u32{0}, nullptr, 0, 0, false);
    t.push(b, 3, nb, 0, 0, nullptr, 0, 1, false);
    EXPECT_EQ(t.stride(), 3u);
    const StateView v0 = t.view(0);
    ASSERT_EQ(v0.nnum, 2u);
    EXPECT_EQ(v0.num[0], 11u);
    EXPECT_EQ(v0.num[1], 12u);

    std::vector<u64> out;
    t.copy_row(0, out);  // [3 fluent words | 2 numeric words]
    EXPECT_EQ(out, (std::vector<u64>{0b101, 0, 0, 11, 12}));
    t.copy_row(1, out);
    EXPECT_EQ(out, (std::vector<u64>{0b1, 0, 0b10, 21, 22}));
}

TEST(NodeStore, PlansBindingsAndFlags)
{
    NodeStore t(1, 1, 0, 3);
    const u64 w[1] = {1};
    const ObjectId b1[3] = {ObjectId{4}, ObjectId{5}, ObjectId{6}}, b2[1] = {ObjectId{9}};
    t.push(w, 1, ~u32{0}, ~u32{0}, nullptr, 0, 0, false);
    t.push(w, 1, 0, 2, b1, 3, 1, true);
    t.push(w, 1, 1, 5, b2, 1, 2, false);
    t.push(w, 1, 2, 1, nullptr, 0, 3, false);  // a 0-ary action

    const auto plan = t.plan(3);
    ASSERT_EQ(plan.size(), 3u);
    EXPECT_EQ(plan[0], Action(SchemaId{2}, {ObjectId{4}, ObjectId{5}, ObjectId{6}}));
    EXPECT_EQ(plan[1], Action(SchemaId{5}, {ObjectId{9}}));
    EXPECT_EQ(plan[2], Action(SchemaId{1}, {}));
    EXPECT_TRUE(t.plan(0).empty());
    EXPECT_EQ(t.parent(3), 2u);
    EXPECT_EQ(t.depth(3), 3u);

    EXPECT_TRUE(t.skip(1));
    EXPECT_FALSE(t.skip(2));
    t.close(1);
    EXPECT_TRUE(t.closed(1));
    EXPECT_TRUE(t.skip(1));
    t.set_skip(1, false);
    EXPECT_FALSE(t.skip(1));
    EXPECT_TRUE(t.closed(1));
}

namespace
{
/// Waits (up to a few seconds) until no background free runs.
bool background_idle()
{
    for (int i = 0; i < 5000 && BackgroundFree::busy(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return !BackgroundFree::busy();
}
}  // namespace

TEST(NodeStore, DisposeFreesLargeStoresOffThread)
{
    ASSERT_TRUE(background_idle());
    const u64 w[1] = {1};
    NodeStore small(1, 1, 0, 0), large(1, 1, 0, 0);
    small.push(w, 1, ~u32{0}, ~u32{0}, nullptr, 0, 0, false);
    large.push(w, 1, ~u32{0}, ~u32{0}, nullptr, 0, 0, false);
    EXPECT_FALSE(dispose(std::move(small)));
    EXPECT_EQ(small.size(), 1u);  // below the threshold: the caller frees it
    EXPECT_TRUE(dispose(std::move(large), 0));
    EXPECT_EQ(large.size(), 0u);  // handed to the background thread
    EXPECT_TRUE(background_idle());
}

TEST(NodeStore, AtMostOneBackgroundFreeInFlight)
{
    ASSERT_TRUE(background_idle());
    const u64 w[1] = {1};
    // another free holds the slot: a large store is freed inline, before dispose() returns
    ASSERT_TRUE(BackgroundFree::try_begin());
    EXPECT_FALSE(BackgroundFree::try_begin());
    NodeStore a(1, 1, 0, 0);
    a.push(w, 1, ~u32{0}, ~u32{0}, nullptr, 0, 0, false);
    EXPECT_FALSE(dispose(std::move(a), 0));
    EXPECT_EQ(a.size(), 0u);
    EXPECT_EQ(a.bytes(), 0u);  // nothing is left with the caller
    EXPECT_TRUE(BackgroundFree::busy());
    BackgroundFree::end();

    // once the slot is free again, the next large store goes to the background
    NodeStore b(1, 1, 0, 0);
    b.push(w, 1, ~u32{0}, ~u32{0}, nullptr, 0, 0, false);
    EXPECT_TRUE(dispose(std::move(b), 0));
    EXPECT_EQ(b.size(), 0u);
    EXPECT_TRUE(background_idle());
}
