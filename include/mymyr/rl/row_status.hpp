#pragma once
// The status of a state row: why a function of rows (rl/row_goals.hpp) has no value for it. One definition for the host
// and for devices.
//
// Device-code subset: included by .cu files compiled by nvcc as C++23.

#include "mymyr/core/types.hpp"
#include "mymyr/rl/goal_masks.hpp"

namespace mymyr::rl
{
/// The bits of a row's status; 0: a valid row. The action masks OR the first three over the rows of a batch and use 8
/// and 16 for the arguments of their own (cuda/mask_kernels.hpp).
enum RowStatus : u8
{
    k_row_task_id = 1,  // the task id names no instance (-1: a padding row)
    k_row_slots = 2,    // the row sets an atom slot that its instance does not have
    k_row_narrow = 4,   // the rows have fewer atom words than the instance
    k_row_goal = 32,    // a goal mask sets a bit that is no fluent slot of the instance
    k_row_outside = 64,  // a heuristic's row lies outside the relaxed grounding of its instance (it has no value)
};

/// Whether a row of `words` atom words sets bits past its instance's `slots` fluent slots, in the word of the last slot
/// (the words after it are padding, which nothing reads).
[[nodiscard]] MYMYR_HD bool foreign_slots(const u64* row, u32 words, u32 slots)
{
    return (slots & 63) && (slots >> 6) < words && (row[slots >> 6] >> (slots & 63));
}

/// The status of a row of `words` atom words, of an instance (which its task id names) with `instance_words` atom words
/// and `slots` fluent slots. `goal_pos` and `goal_neg`: the row's goal masks of `goal_words` words, or null.
[[nodiscard]] MYMYR_HD u8 row_status(const u64* row, u32 words, u32 instance_words, u32 slots, const u64* goal_pos,
                                     const u64* goal_neg, u32 goal_words)
{
    u8 status = 0;
    if (words < instance_words)
        status |= k_row_narrow;
    if (foreign_slots(row, words, slots))
        status |= k_row_slots;
    if (goal_pos && !goal_masks_fit(goal_pos, goal_neg, goal_words, slots))
        status |= k_row_goal;
    return status;
}

/// The value of a heuristic's integer cost `h` in units of 1 / `scale` (0xFFFFFFFF: a dead end): +inf for a dead end,
/// else h / scale rounded once to float32.
[[nodiscard]] MYMYR_HD f32 row_value(u32 h, f64 scale)
{
    return h == 0xFFFFFFFFu ? __builtin_huge_valf() : static_cast<f32>(static_cast<f64>(h) / scale);
}

/// The marker of a row without a value: the float32 NaN with the bits 0x7FC00000.
[[nodiscard]] MYMYR_HD f32 row_nan() { return __builtin_bit_cast(f32, u32{0x7FC00000u}); }
}  // namespace mymyr::rl
