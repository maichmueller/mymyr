#pragma once
// Goals of state rows as flat arrays (rl/row_goal_arrays.hpp builds them), and the functions that test a row against
// them. The arrays are in host memory or in a copy of it on a device; the same code reads both.
//
// Device-code subset: included by .cu files compiled by nvcc as C++23.

#include "mymyr/core/bitset.hpp"
#include "mymyr/core/types.hpp"
#include "mymyr/rl/numeric_arrays_view.hpp"

namespace mymyr::rl::dev
{
/// An instance of a table or suite. Its goal has the entries of RowGoalView from its offsets up to those of the record
/// after it.
struct RowGoalInstance
{
    u32 words = 0, slots = 0;              // the atom words and fluent slots of its states
    u32 fluent = 0, derived = 0;           // its first entries in RowGoalView::fluent and derived
    u32 checks = 0;                        // its first numeric constraint in RowGoalView::numeric
    u32 open = 0;                          // the parts of its goal that hold in no state (GoalMasks::open)
    u32 storage = 0, tolerant = 0;         // of its numeric values and constraints (NumericView)
};

/// The goal literals over the slots of one state word.
struct GoalWord
{
    u64 pos = 0, neg = 0;  // the slots that must be set, and those that must not
    u32 word = 0;
    u32 unused = 0;
};

struct RowGoalView
{
    const RowGoalInstance* instances = nullptr;  // [count + 1]
    const GoalWord* fluent = nullptr;
    const GoalWord* derived = nullptr;
    NumericView numeric;  // code, consts and checks: the ground programs of all instances' numeric constraints
    u32 count = 0;        // instances
};

/// The literals of a goal given as masks of `goal_words` words that do not hold in a state of `words` words (its
/// missing words are zero); with Stop, any positive number for a goal that does not hold.
template<bool Stop>
[[nodiscard]] MYMYR_HD i32 open_literals(const u64* state, u32 words, const u64* pos, const u64* neg, u32 goal_words)
{
    i32 n = 0;
    for (u32 w = 0; w < goal_words; ++w)
    {
        const u64 x = w < words ? state[w] : 0;
        const u64 open = (pos[w] & ~x) | (neg[w] & x);
        if (Stop && open)
            return 1;
        n += bits::popcount64(open);
    }
    return n;
}

/// The same for the entries [begin, end) of a list of goal words, which the state has.
template<bool Stop>
[[nodiscard]] MYMYR_HD i32 open_literals(const u64* state, const GoalWord* goal, u32 begin, u32 end)
{
    i32 n = 0;
    for (u32 i = begin; i < end; ++i)
    {
        const u64 x = state[goal[i].word];
        const u64 open = (goal[i].pos & ~x) | (goal[i].neg & x);
        if (Stop && open)
            return 1;
        n += bits::popcount64(open);
    }
    return n;
}

/// The parts of the goal of instance g that do not hold in `row`, a valid row (rl::row_status) of `words` atom words
/// followed by its numeric words: rl::Successors::unsatisfied_goals. `derived`: the state's derived words, read only
/// for an instance whose goal has derived literals. With Stop, any positive number for a goal that does not hold.
template<bool Stop>
[[nodiscard]] MYMYR_HD i32 open_parts(const RowGoalView& v, u32 g, const u64* row, u32 words, const u64* derived)
{
    const RowGoalInstance at = v.instances[g];
    const RowGoalInstance& next = v.instances[g + 1];
    i32 n = static_cast<i32>(at.open);
    if (Stop && n)
        return n;
    n += open_literals<Stop>(row, v.fluent, at.fluent, next.fluent);
    if (Stop && n)
        return n;
    n += open_literals<Stop>(derived, v.derived, at.derived, next.derived);
    if ((Stop && n) || at.checks == next.checks)
        return n;
    NumericView numeric = v.numeric;
    numeric.tolerant = at.tolerant;
    const RowNumbers values{row + words, at.storage};
    for (u32 i = at.checks; i < next.checks; ++i)
        if (!numeric_holds(numeric, i, values, nullptr, 0))
        {
            ++n;
            if (Stop)
                return n;
        }
    return n;
}
}  // namespace mymyr::rl::dev
