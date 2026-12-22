#pragma once

// The number that names a goal literal of an instance in every state: the entity_ref of a goal or subgoal node. Part of
// the device-code subset (detail/lanes.hpp).

#include "mymyr/core/types.hpp"

namespace mymyr::encoding
{
/// The most fluent (and derived) atom slots an instance can have for its literal keys to fit an i32.
inline constexpr u32 k_max_key_slots = u32{1} << 27;

/// The key of a literal over the fluent or derived slot `slot` (literals.hpp) of an instance: listed at goal level
/// `level` (0: the goal, 1 to 3: the subgoal levels), negative or not. It does not depend on the state, on the rest of
/// the goal or on the options. A literal without a slot, whose truth no state changes, has no key.
MYMYR_HD constexpr i32 literal_key(u32 slot, u32 level, bool derived, bool negative)
{
    return static_cast<i32>(slot * 16u + level * 4u + (derived ? 2u : 0u) + (negative ? 1u : 0u));
}

/// The parts of a literal key.
struct LiteralKey
{
    u32 slot = 0;
    u8 level = 0;
    bool derived = false;
    bool negative = false;

    [[nodiscard]] friend constexpr bool operator==(const LiteralKey&, const LiteralKey&) noexcept = default;
};

/// The literal a key names; `key` must not be negative.
MYMYR_HD constexpr LiteralKey parse_literal_key(i32 key)
{
    const u32 k = static_cast<u32>(key);
    return {k >> 4, static_cast<u8>((k >> 2) & 3u), (k & 2u) != 0, (k & 1u) != 0};
}
}  // namespace mymyr::encoding
