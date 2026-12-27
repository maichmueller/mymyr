#pragma once
// Test support of the perfect heuristic of state rows: a small suite (a STRIPS domain with two instances and a numeric
// one with action costs), their state spaces, and rows of all their states with the values that the spaces give them,
// with states that no space holds, padding and invalid rows between them.

#include "mymyr/core/random.hpp"
#include "mymyr/datasets/state_space.hpp"
#include "mymyr/frontend/domain.hpp"
#include "mymyr/rl/row_goals.hpp"
#include "mymyr/rl/row_status.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <bit>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace mymyr::test::distances
{
inline TaskPtr pddl_task(const std::string& dir, const std::string& problem)
{
    const std::filesystem::path d = std::filesystem::path(MYMYR_SOURCE_DIR) / "tests/data/pddl" / dir;
    TaskOptions o;
    o.atoms = TaskOptions::Atoms::Dense;
    return Task::create(*frontend::load_task(d / "domain.pddl", d / problem), o);
}

struct Rows
{
    rl::TaskSuitePtr suite;
    std::vector<datasets::StateSpacePtr> spaces;
    std::vector<u64> words;
    std::vector<i32> ids;
    u32 W = 0, NN = 0, stride = 0;
    [[nodiscard]] u64 size() const { return ids.size(); }
    [[nodiscard]] rl::StateBatchView view() const { return {words.data(), size(), W, stride, NN}; }

    /// The rows with `extra` atom words more, set to `fill`: padding, which changes no value.
    [[nodiscard]] Rows padded(u32 extra, u64 fill = 0x5A5A5A5A5A5A5A5Au) const
    {
        Rows r;
        r.suite = suite;
        r.spaces = spaces;
        r.ids = ids;
        r.W = W + extra;
        r.NN = NN;
        r.stride = r.W + NN;
        for (u64 i = 0; i < size(); ++i)
        {
            const u64* row = words.data() + i * stride;
            r.words.insert(r.words.end(), row, row + W);
            r.words.insert(r.words.end(), extra, fill);
            r.words.insert(r.words.end(), row + W, row + stride);
        }
        return r;
    }

    /// (value bits, status) of row i under the spaces `with` (null: none for that instance), real or unit distances.
    [[nodiscard]] std::pair<u32, u8> expected(u64 i, const std::vector<datasets::StateSpacePtr>& with,
                                              int costs = 0) const
    {
        const u32 nan = 0x7FC00000u;
        const i32 g = ids[i];
        if (g < 0 || g >= static_cast<i32>(suite->size()))
            return {nan, rl::k_row_task_id};
        const Task& t = *suite->task(static_cast<u32>(g));
        const u64* row = words.data() + i * stride;
        const datasets::StateSpace* space = with[static_cast<usize>(g)].get();
        if (!space)
            return {nan, rl::k_row_outside};
        const u32 atom_words = std::min(W, t.words());  // the words past the instance's are padding
        for (u32 s = 0; s < space->num_states(); ++s)
        {
            const u64* have = space->state_words().data() + u64{s} * space->row_words();
            bool same = true;
            for (u32 w = 0; w < atom_words; ++w)
                same = same && row[w] == (w < space->words() ? have[w] : 0);
            for (u32 w = 0; w < t.numeric_words(); ++w)
                same = same && row[W + w] == have[space->words() + w];
            if (!same)
                continue;
            const bool real = costs == 2 || (costs == 0 && !space->unit_costs());
            const i32 unit = space->unit_goal_distances()[s];
            const f32 v = real ? static_cast<f32>(space->cost_goal_distances()[s])
                               : (unit < 0 ? std::numeric_limits<f32>::infinity() : static_cast<f32>(unit));
            return {std::bit_cast<u32>(v), u8{0}};
        }
        return {nan, rl::k_row_outside};
    }
};

/// Every state of every space in a random order, then `spoiled` rows: a state with one bit of an atom word or of a
/// numeric word changed, or an instance id -1 or past the suite.
inline Rows rows(u64 spoiled = 300, u64 seed = 7)
{
    Rows r;
    r.suite = rl::TaskSuite::group({pddl_task("gripper", "p01.pddl"), pddl_task("counters", "p01.pddl"),
                                    pddl_task("gripper", "p02.pddl")});
    r.W = r.suite->words();
    r.NN = r.suite->numeric_words();
    r.stride = r.W + r.NN;
    std::vector<std::vector<u64>> all;
    std::vector<i32> ids;
    for (u32 g = 0; g < r.suite->size(); ++g)
    {
        datasets::StateSpaceOptions o;
        o.remove_if_unsolvable = false;
        r.spaces.push_back(datasets::generate_state_space(r.suite->task(g), o).space);
        const datasets::StateSpace& s = *r.spaces.back();
        for (u32 v = 0; v < s.num_states(); ++v)
        {
            const u64* have = s.state_words().data() + u64{v} * s.row_words();
            std::vector<u64> row(r.stride, 0);
            std::copy_n(have, s.words(), row.begin());
            std::copy_n(have + s.words(), s.numeric_words(), row.begin() + r.W);
            all.push_back(std::move(row));
            ids.push_back(static_cast<i32>(g));
        }
    }
    SplitMix64 rng(seed);
    const usize states = all.size();
    for (u64 k = 0; k < spoiled; ++k)
    {
        const usize i = rng.bounded(states);
        std::vector<u64> row = all[i];
        i32 id = ids[i];
        const Task& t = *r.suite->task(static_cast<u32>(id));
        if (k % 8 == 0)
            id = k % 16 == 0 ? -1 : static_cast<i32>(r.suite->size());
        else if (k % 2 && t.numeric_words())
            row[r.W + rng.bounded(t.numeric_words())] ^= u64{1} << 40;
        else
        {
            const u64 slot = rng.bounded(t.atoms().fluent_slots());
            row[slot / 64] ^= u64{1} << (slot % 64);
        }
        all.push_back(std::move(row));
        ids.push_back(id);
    }
    std::vector<usize> order(all.size());
    for (usize i = 0; i < order.size(); ++i)
        order[i] = i;
    for (usize i = order.size(); i > 1; --i)
        std::swap(order[i - 1], order[rng.bounded(i)]);
    for (const usize i : order)
    {
        r.words.insert(r.words.end(), all[i].begin(), all[i].end());
        r.ids.push_back(ids[i]);
    }
    return r;
}
}  // namespace mymyr::test::distances
