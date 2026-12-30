#pragma once
// A bank of starts: B problems that the environments' resets and autoresets begin from instead of the instances' initial
// states (rl::EnvConfig::starts). An entry is a start state, its instance, its goal as masks and a length (the moves of
// a plan that the caller knows, or 0). The sampler draws an entry where it draws an instance without a bank, with the
// distribution over the B entries, and a caller that names instances names entries instead.

#include "mymyr/core/types.hpp"

#include <vector>

namespace mymyr::rl
{
/// Starts to write into a bank (rl::HostEnv, rl::CpuEnvPool and cuda::DeviceEnv::set_starts): `rows` entries, one per
/// entry of the bank. Caller-owned arrays (device memory for the device env).
struct StartsView
{
    const u64* states = nullptr;    // [rows, words + numeric_words]
    const i32* task_ids = nullptr;  // [rows] the (global) instance of each start
    const u64* goal_pos = nullptr;  // [rows, words] its goal
    const u64* goal_neg = nullptr;  // [rows, words]
    const i32* length = nullptr;    // [rows] (null: 0)
    const u8* valid = nullptr;      // [rows] entry b is written where valid[b] != 0 (null: every entry)
    u64 rows = 0;
    u32 words = 0;  // atom words per state and goal row (at least the suite's words())
};

/// Where copy_starts() writes the entries of a bank: caller-owned arrays of `rows` entries (the bank's size).
struct StartsOut
{
    u64* states = nullptr;  // [rows, words + numeric_words]
    i32* task_ids = nullptr;
    u64* goal_pos = nullptr;  // [rows, words]
    u64* goal_neg = nullptr;
    i32* length = nullptr;
    u64 rows = 0;
    u32 words = 0;  // atom words per state and goal row (at least the suite's words())
};

/// A bank on the host. The rows are as wide as the suite's widest instance.
struct StartBank
{
    u32 words = 0, numeric_words = 0;  // TaskSuite::words(), numeric_words()
    std::vector<u64> states;              // [B, words + numeric_words]
    std::vector<i32> task_ids;            // [B]
    std::vector<u64> goal_pos, goal_neg;  // [B, words]
    std::vector<i32> length;              // [B]
    // what follows from the states
    std::vector<u32> counts;  // [B] their successors (Label: 0/1)
    std::vector<u64> hashes;  // [B] their State::hash (the visited tables' key)

    [[nodiscard]] u64 size() const noexcept { return task_ids.size(); }
};
}  // namespace mymyr::rl
