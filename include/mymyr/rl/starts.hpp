#pragma once
// A bank of starts: B problems that the environments' resets and autoresets begin from instead of the instances'
// initial states (rl::EnvConfig::starts). An entry is a start state, its instance, its goal as masks and a length (the
// moves of a plan that the caller knows, or 0). The sampler draws an entry where it draws an instance without a bank,
// with the distribution over the B entries, and a caller that names instances names entries instead. An environment has
// a bank of its own; a batch may name another one of the same size and widths (rl::EnvBatch::bank).

#include "mymyr/core/types.hpp"

#include <type_traits>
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

/// The arrays of a bank of B entries, not owned: host memory for the host env, device memory for the device env. The
/// successor counts and hashes follow from the states, as do the device env's caches of them: write_starts() of an env
/// of the same configuration fills them.
template<bool Const>
struct BankArrays
{
    template<class T>
    using Array = std::conditional_t<Const, const T*, T*>;

    u64 entries = 0;                     // B; 0: no bank
    u32 words = 0, numeric_words = 0;    // of a state row (TaskSuite::words(), numeric_words()); words of a goal row
    Array<u64> states = nullptr;         // [B, words + numeric_words]
    Array<i32> task_ids = nullptr;       // [B]
    Array<u64> goal_pos = nullptr;       // [B, words]
    Array<u64> goal_neg = nullptr;       // [B, words]
    Array<i32> length = nullptr;         // [B]
    Array<u32> counts = nullptr;         // [B] the successors of the states (Label: 0/1)
    Array<u64> hashes = nullptr;         // [B] the states' State::hash (the visited tables' key)
    // the device env's caches of the states, on its fast path only (else null, with 0 columns)
    u64 cache_words = 0, view_words = 0;
    Array<u32> cache = nullptr;          // [B, cache_words] the successor count cache
    Array<u64> views = nullptr;          // [B, view_words] the views

    /// The same arrays to read.
    [[nodiscard]] operator BankArrays<true>() const noexcept
        requires(!Const)
    {
        return {entries, words,  numeric_words, states,      task_ids,   goal_pos, goal_neg,
                length,  counts, hashes,        cache_words, view_words, cache,    views};
    }
};

/// A bank as resets and autoresets read it.
using BankView = BankArrays<true>;
/// A bank as write_starts() writes it.
using BankOut = BankArrays<false>;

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
    /// Its arrays, to read and to write. Resizing a vector invalidates them.
    [[nodiscard]] BankView view() const noexcept
    {
        return {size(),       words,          numeric_words, states.data(), task_ids.data(), goal_pos.data(),
                goal_neg.data(), length.data(), counts.data(), hashes.data()};
    }
    [[nodiscard]] BankOut out() noexcept
    {
        return {size(),       words,          numeric_words, states.data(), task_ids.data(), goal_pos.data(),
                goal_neg.data(), length.data(), counts.data(), hashes.data()};
    }
};
}  // namespace mymyr::rl
