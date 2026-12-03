#pragma once

// The hash of the encoding's fingerprints: FNV-1a over a canonical byte stream, finished by a 64-bit mix. Not part of
// the interface.

#include "mymyr/core/hash.hpp"
#include "mymyr/core/types.hpp"

#include <string_view>

namespace mymyr::encoding
{
/// FNV-1a over a canonical byte stream: integers as 8 little-endian bytes, strings with their length in front.
class Hasher
{
public:
    void bytes(const void* data, usize size)
    {
        const auto* p = static_cast<const unsigned char*>(data);
        for (usize i = 0; i < size; ++i)
        {
            m_state ^= p[i];
            m_state *= 0x100000001b3ULL;
        }
    }
    void integer(u64 value)
    {
        unsigned char b[8];
        for (u32 i = 0; i < 8; ++i)
            b[i] = static_cast<unsigned char>(value >> (8 * i));
        bytes(b, 8);
    }
    void text(std::string_view value)
    {
        integer(value.size());
        bytes(value.data(), value.size());
    }
    [[nodiscard]] u64 value() const { return hash::mix64(m_state); }

private:
    u64 m_state = 0xcbf29ce484222325ULL;
};
}
