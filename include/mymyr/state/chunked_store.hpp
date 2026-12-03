#pragma once
// ChunkedStateStore: the default store above W = 8 words.
//   - a chunk is CW = 8 words (512 atoms, 64 B), interned by content in its own open-addressing table;
//   - a state is its vector of NC = W / CW chunk ids, deduplicated by a second table over the id vectors;
//   - a successor re-interns only the chunks its delta touches (insert_successor) and copies the other ids from
//     its parent, so dedup hashes NC ids instead of W words;
//   - wider states (lazy slots) extend every stored state with the id of the all-zero chunk (widen);
//   - numeric tasks: the numeric words are cut into chunks of their own (never mixed with bit words), which
//     follow the bit chunks in a state's id vector. A transition changes 1 to 3 slots, so a successor re-interns only
//     the numeric chunks whose content changed.
// Chunks and id vectors live in segments that double and never move, so a growing store never copies what it holds
// (a doubling copy of many gigabytes needs both copies at once and, past a memory limit, swaps for minutes without
// a check of the time or the token). The state table keeps each entry's full hash, so growing it moves entries
// without reading the id vectors again.
// Single-threaded, but for the read-only find_successor.

#include "mymyr/core/arena.hpp"
#include "mymyr/core/bitset.hpp"
#include "mymyr/core/hash.hpp"
#include "mymyr/core/ids.hpp"
#include "mymyr/core/types.hpp"
#include "mymyr/state/state.hpp"
#include "mymyr/successor/action.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mymyr
{
class ChunkedStateStore
{
public:
    static constexpr u32 k_chunk_words = 8;
    static constexpr u32 k_none = ~u32{0};

    explicit ChunkedStateStore(u32 words = k_chunk_words, u32 numeric_words = 0)
        : m_nc(std::max<u32>(1, (words + k_chunk_words - 1) / k_chunk_words)),
          m_nn(numeric_words),
          m_nnc((numeric_words + k_chunk_words - 1) / k_chunk_words),
          m_cslot(1u << 16, 0),
          m_cmask((1u << 16) - 1),
          m_ids(m_nc + m_nnc),
          m_sslot(1u << 16, 0),
          m_shash(1u << 16, 0),
          m_smask((1u << 16) - 1)
    {
    }

    /// Words per decoded state (a multiple of the chunk size).
    [[nodiscard]] u32 words() const noexcept { return m_nc * k_chunk_words; }
    [[nodiscard]] u32 numeric_words() const noexcept { return m_nn; }
    /// Chunk ids per state: bit chunks, then numeric chunks.
    [[nodiscard]] u32 chunks_per_state() const noexcept { return m_nc + m_nnc; }
    [[nodiscard]] u32 size() const noexcept { return m_count; }
    [[nodiscard]] u32 num_chunks() const noexcept { return m_nchunks; }
    /// Bytes the store has filled: the interned chunks, the two hash tables and the id rows of the stored states (a
    /// segment of chunks or id rows is counted as it fills, not when it is reserved).
    [[nodiscard]] u64 bytes() const noexcept
    {
        return m_chunks.size() * sizeof(Chunk) + m_cslot.size() * sizeof(u32) + m_ids.bytes() +
               m_sslot.size() * (sizeof(u32) + sizeof(u64));
    }

    [[nodiscard]] const u64* chunk(u32 c) const noexcept { return m_chunks[c].w; }
    [[nodiscard]] const u32* ids(StateId id) const noexcept { return m_ids.row(id.v); }

    /// Interns one chunk (k_chunk_words words).
    u32 intern_chunk(const u64* w)
    {
        if ((static_cast<u64>(m_nchunks) + 1) * 10 > m_cslot.size() * 7)
        {
            std::vector<u32> ns(m_cslot.size() * 2, 0);
            const u64 m = ns.size() - 1;
            for (u32 c = 0; c < m_nchunks; ++c)
            {
                u64 j = hash::words(chunk(c), k_chunk_words) & m;
                while (ns[j])
                    j = (j + 1) & m;
                ns[j] = c + 1;
            }
            m_cslot.swap(ns);
            m_cmask = m;
        }
        for (u64 j = hash::words(w, k_chunk_words) & m_cmask;; j = (j + 1) & m_cmask)
        {
            const u32 v = m_cslot[j];
            if (!v)
            {
                m_cslot[j] = m_nchunks + 1;
                std::memcpy(m_chunks[m_chunks.alloc_contiguous(1)].w, w, sizeof(Chunk));
                return m_nchunks++;
            }
            if (std::memcmp(chunk(v - 1), w, k_chunk_words * sizeof(u64)) == 0)
                return v - 1;
        }
    }

    /// Inserts a state given as chunks_per_state() chunk ids.
    std::pair<StateId, bool> insert_ids(const u32* x)
    {
        const u32 nc = chunks_per_state();  // every id of the state
        if ((static_cast<u64>(m_count) + 1) * 10 > m_sslot.size() * 7)
            grow_states();
        const u64 h = hash_ids(x, nc);
        for (u64 j = h & m_smask;; j = (j + 1) & m_smask)
        {
            const u32 v = m_sslot[j];
            if (!v)
            {
                if (m_count == ~u32{0} - 1)
                    throw std::length_error("ChunkedStateStore: more than 2^32 - 2 states");
                m_sslot[j] = m_count + 1;
                m_shash[j] = h;
                std::memcpy(m_ids.append(), x, nc * sizeof(u32));
                return {StateId{m_count++}, true};
            }
            if (m_shash[j] == h && std::memcmp(ids(StateId{v - 1}), x, nc * sizeof(u32)) == 0)
                return {StateId{v - 1}, false};
        }
    }

    /// Inserts a state given as words (any length; missing words are zero) and, numeric tasks, its numeric words,
    /// interning every chunk.
    std::pair<StateId, bool> insert(const u64* w, u32 n, const u64* num = nullptr)
    {
        n = bits::trimmed_size(w, n);
        if (n > words())
            widen(n);
        m_scratch_w.assign(words() + m_nnc * k_chunk_words, 0);
        if (n)
            std::memcpy(m_scratch_w.data(), w, n * sizeof(u64));
        if (m_nn && num)
            std::memcpy(m_scratch_w.data() + words(), num, m_nn * sizeof(u64));
        m_scratch_ids.resize(m_nc + m_nnc);
        for (u32 c = 0; c < m_nc + m_nnc; ++c)
            m_scratch_ids[c] = intern_chunk(m_scratch_w.data() + static_cast<usize>(c) * k_chunk_words);
        return insert_ids(m_scratch_ids.data());
    }
    std::pair<StateId, bool> insert(StateView s) { return insert(s.w, s.nw, s.num); }

    /// Inserts `next` (words() words), the successor of stored state `parent` whose decoded words are `cur`, under
    /// delta d: only the chunks the delta touches are compared and re-interned. The caller widens first if an added
    /// slot lies beyond words().
    std::pair<StateId, bool> insert_successor(StateId parent, const u64* cur, const u64* next, const Delta& d)
    {
        m_scratch_ids.assign(ids(parent), ids(parent) + m_nc + m_nnc);
        auto touch = [&](u32 slot)
        {
            const u32 ci = slot / (64 * k_chunk_words);
            if (m_scratch_ids[ci] != k_none &&
                std::memcmp(cur + static_cast<usize>(ci) * k_chunk_words, next + static_cast<usize>(ci) * k_chunk_words,
                            k_chunk_words * sizeof(u64)) != 0)
                m_scratch_ids[ci] = k_none;  // re-interned below
        };
        for (SlotId x : d.del)
            if (x.v < words() * 64)
                touch(x.v);
        for (SlotId x : d.add)
            touch(x.v);
        for (u32 ci = 0; ci < m_nc; ++ci)
            if (m_scratch_ids[ci] == k_none)
                m_scratch_ids[ci] = intern_chunk(next + static_cast<usize>(ci) * k_chunk_words);
        if (m_nnc && d.num)
        {
            // numeric chunks: re-intern the ones whose words changed (the parent's are decoded from its ids)
            u64 buf[k_chunk_words];
            for (u32 c = 0; c < m_nnc; ++c)
            {
                const u32 lo = c * k_chunk_words, len = std::min(k_chunk_words, m_nn - lo);
                const u64* pc = chunk(m_scratch_ids[m_nc + c]);
                if (std::memcmp(pc, d.num + lo, len * sizeof(u64)) == 0)
                    continue;
                std::memset(buf, 0, sizeof(buf));
                std::memcpy(buf, d.num + lo, len * sizeof(u64));
                m_scratch_ids[m_nc + c] = intern_chunk(buf);
            }
        }
        return insert_ids(m_scratch_ids.data());
    }

    /// The id of `next` (its first n words; the rest are zero), the successor of stored state `parent` whose decoded
    /// words are `cur` (words() words), under delta d, or an invalid id if it is not stored. Read-only: calls from
    /// several threads are safe while nothing is inserted. `x` is scratch of chunks_per_state() ids.
    [[nodiscard]] StateId find_successor(StateId parent, const u64* cur, const u64* next, u32 n, const Delta& d, u32* x) const
    {
        if (bits::trimmed_size(next, n) > words())
            return StateId{};
        const u32 nc = m_nc + m_nnc;
        std::memcpy(x, ids(parent), nc * sizeof(u32));
        u64 buf[k_chunk_words];
        auto touch = [&](u32 slot)
        {
            const u32 ci = slot / (64 * k_chunk_words);
            if (ci >= m_nc || x[ci] == k_none)
                return;
            const u32 lo = ci * k_chunk_words;
            std::memset(buf, 0, sizeof(buf));
            if (lo < n)
                std::memcpy(buf, next + lo, std::min(k_chunk_words, n - lo) * sizeof(u64));
            if (std::memcmp(cur + lo, buf, sizeof(buf)) != 0)
                x[ci] = k_none;  // looked up below
        };
        for (SlotId s : d.del)
            touch(s.v);
        for (SlotId s : d.add)
            touch(s.v);
        for (u32 ci = 0; ci < m_nc; ++ci)
            if (x[ci] == k_none)
            {
                const u32 lo = ci * k_chunk_words;
                std::memset(buf, 0, sizeof(buf));
                if (lo < n)
                    std::memcpy(buf, next + lo, std::min(k_chunk_words, n - lo) * sizeof(u64));
                x[ci] = find_chunk(buf);
                if (x[ci] == k_none)
                    return StateId{};  // a new chunk: a new state
            }
        if (m_nnc && d.num)
            for (u32 c = 0; c < m_nnc; ++c)
            {
                const u32 lo = c * k_chunk_words, len = std::min(k_chunk_words, m_nn - lo);
                if (std::memcmp(chunk(x[m_nc + c]), d.num + lo, len * sizeof(u64)) == 0)
                    continue;
                std::memset(buf, 0, sizeof(buf));
                std::memcpy(buf, d.num + lo, len * sizeof(u64));
                x[m_nc + c] = find_chunk(buf);
                if (x[m_nc + c] == k_none)
                    return StateId{};
            }
        const u64 h = hash_ids(x, nc);
        for (u64 j = h & m_smask;; j = (j + 1) & m_smask)
        {
            const u32 v = m_sslot[j];
            if (!v)
                return StateId{};
            if (m_shash[j] == h && std::memcmp(ids(StateId{v - 1}), x, nc * sizeof(u32)) == 0)
                return StateId{v - 1};
        }
    }

    /// Writes the words() words of a state and, numeric tasks, its numeric_words() numeric words into `num`.
    void decode(StateId id, u64* out, u64* num = nullptr) const
    {
        const u32* x = ids(id);
        for (u32 c = 0; c < m_nc; ++c)
            std::memcpy(out + static_cast<usize>(c) * k_chunk_words, chunk(x[c]), k_chunk_words * sizeof(u64));
        if (num)
            for (u32 c = 0; c < m_nnc; ++c)
            {
                const u32 lo = c * k_chunk_words;
                std::memcpy(num + lo, chunk(x[m_nc + c]), std::min(k_chunk_words, m_nn - lo) * sizeof(u64));
            }
    }
    [[nodiscard]] State state(StateId id) const
    {
        std::vector<u64> w(words()), num(m_nn);
        decode(id, w.data(), num.data());
        return State(w.data(), words(), num.data(), m_nn);
    }

    /// Makes room for states of at least `nw` words: every stored state gets zero chunks appended.
    void widen(u32 nw)
    {
        const u32 nnc = (nw + k_chunk_words - 1) / k_chunk_words;
        if (nnc <= m_nc)
            return;
        const u64 zero[k_chunk_words] = {};
        const u32 z = intern_chunk(zero);
        Rows nids(nnc + m_nnc);
        for (u32 i = 0; i < m_count; ++i)
        {
            u32* row = nids.append();
            std::memcpy(row, ids(StateId{i}), m_nc * sizeof(u32));
            std::fill(row + m_nc, row + nnc, z);
            if (m_nnc)
                std::memcpy(row + nnc, ids(StateId{i}) + m_nc, m_nnc * sizeof(u32));
        }
        m_ids = std::move(nids);
        m_nc = nnc;
        rehash_states();
    }

private:
    struct Chunk
    {
        u64 w[k_chunk_words];
    };

    /// Rows of `width` u32 at stable addresses: segment k holds 2^(k_base_log + k) rows, allocated when first
    /// needed, so appending never moves a row.
    class Rows
    {
    public:
        explicit Rows(u32 width) : m_width(width) {}
        [[nodiscard]] u32* row(u32 i) const noexcept
        {
            const u64 j = (u64{i} >> k_base_log) + 1;
            const u32 k = static_cast<u32>(63 - std::countl_zero(j));
            return m_seg[k].get() + (u64{i} - (((u64{1} << k) - 1) << k_base_log)) * m_width;
        }
        /// The next row, uninitialized.
        [[nodiscard]] u32* append()
        {
            const u32 k = static_cast<u32>(63 - std::countl_zero((m_size >> k_base_log) + 1));
            if (!m_seg[k])
                m_seg[k] = std::make_unique_for_overwrite<u32[]>((u64{1} << (k_base_log + k)) * m_width);
            return row(static_cast<u32>(m_size++));
        }
        /// Bytes of the appended rows.
        [[nodiscard]] u64 bytes() const noexcept { return m_size * m_width * sizeof(u32); }

    private:
        static constexpr u32 k_base_log = 10;
        static constexpr u32 k_segments = 33 - k_base_log;  // 2^32 rows
        std::array<std::unique_ptr<u32[]>, k_segments> m_seg;
        u64 m_size = 0;
        u32 m_width;
    };

    [[nodiscard]] u32 find_chunk(const u64* w) const noexcept
    {
        for (u64 j = hash::words(w, k_chunk_words) & m_cmask;; j = (j + 1) & m_cmask)
        {
            const u32 v = m_cslot[j];
            if (!v)
                return k_none;
            if (std::memcmp(chunk(v - 1), w, k_chunk_words * sizeof(u64)) == 0)
                return v - 1;
        }
    }
    static u64 hash_ids(const u32* x, u32 n)
    {
        u64 h = 0x9E3779B97F4A7C15ULL ^ n;
        for (u32 i = 0; i < n; ++i)
        {
            h ^= x[i];
            h *= 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 31;
        }
        return h ^ (h >> 29);
    }
    /// Doubles the state table, moving each entry by its kept hash.
    void grow_states()
    {
        std::vector<u32> slot(m_sslot.size() * 2, 0);
        std::vector<u64> hash(slot.size());
        const u64 m = slot.size() - 1;
        for (usize i = 0; i < m_sslot.size(); ++i)
            if (m_sslot[i])
            {
                u64 j = m_shash[i] & m;
                while (slot[j])
                    j = (j + 1) & m;
                slot[j] = m_sslot[i];
                hash[j] = m_shash[i];
            }
        m_sslot.swap(slot);
        m_shash.swap(hash);
        m_smask = m;
    }
    /// Rebuilds the state table from the id vectors (after widen changed them).
    void rehash_states()
    {
        std::fill(m_sslot.begin(), m_sslot.end(), 0);
        const u64 m = m_sslot.size() - 1;
        for (u32 i = 0; i < m_count; ++i)
        {
            const u64 h = hash_ids(ids(StateId{i}), m_nc + m_nnc);
            u64 j = h & m;
            while (m_sslot[j])
                j = (j + 1) & m;
            m_sslot[j] = i + 1;
            m_shash[j] = h;
        }
        m_smask = m;
    }

    u32 m_nc;
    u32 m_nn = 0;   // numeric words
    u32 m_nnc = 0;  // numeric chunks
    SegmentedArena<Chunk> m_chunks;  // chunk arena
    std::vector<u32> m_cslot;        // open addressing: chunk id + 1
    u64 m_cmask;
    u32 m_nchunks = 0;
    Rows m_ids;                  // state arena: chunks_per_state() chunk ids per state
    std::vector<u32> m_sslot;    // open addressing: state id + 1
    std::vector<u64> m_shash;    // the hash of the state in each slot
    u64 m_smask;
    u32 m_count = 0;
    std::vector<u64> m_scratch_w;
    std::vector<u32> m_scratch_ids;
};
}  // namespace mymyr
