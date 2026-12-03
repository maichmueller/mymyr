#pragma once
// SeenStates: states of a NodeStore tree that a pass deduplicates by content (the successors of the root, which width
// 0 and the optimized IW(1) root rule admit once each, and the candidates of a survivors-only beam).
//
// A root can have tens of millions of successors (one per way to apply a schema with many bindings), so the set keeps
// no node per state: open addressing over (hash, id) entries in one array. A lookup compares a candidate with the
// stored record in place (NodeStore::equals), without decoding a compact row. The pass disposes of the set together
// with its tree (core/background_free.hpp): dropping it is one free of one array, off the caller's thread when large.

#include "node_store.hpp"

#include "../core/background_free.hpp"

#include "mymyr/core/types.hpp"
#include "mymyr/state/state.hpp"

#include <algorithm>
#include <vector>

namespace mymyr::search::detail
{
class SeenStates
{
public:
    static constexpr u32 k_none = ~u32{0};

    /// The id of an earlier state equal to s (StateView equality: trailing zero words and stored widths do not
    /// matter), or k_none.
    [[nodiscard]] u32 find(const NodeStore& tree, StateView s) const
    {
        if (m_slots.empty())
            return k_none;
        const u64 h = s.hash();
        for (usize i = h & m_mask;; i = (i + 1) & m_mask)
        {
            const Entry& e = m_slots[i];
            if (e.id == k_none)
                return k_none;
            if (e.hash == h && tree.equals(e.id, s))
                return e.id;
        }
    }
    [[nodiscard]] u32 find(const NodeStore& tree, const u64* w, u32 n) const { return find(tree, StateView{w, n, nullptr, 0}); }

    /// Records that node `id` holds s (not looked up: the caller found no equal state first).
    void insert(StateView s, u32 id)
    {
        if ((m_size + 1) * 10 > m_slots.size() * 7)
            grow();
        const u64 h = s.hash();
        usize i = h & m_mask;
        while (m_slots[i].id != k_none)
            i = (i + 1) & m_mask;
        m_slots[i] = Entry{h, id};
        ++m_size;
    }
    void insert(const u64* w, u32 n, u32 id) { insert(StateView{w, n, nullptr, 0}, id); }

    [[nodiscard]] usize size() const noexcept { return m_size; }
    /// Bytes of the entry array.
    [[nodiscard]] u64 bytes() const noexcept { return m_slots.capacity() * sizeof(Entry); }

private:
    struct Entry
    {
        u64 hash = 0;
        u32 id = k_none;
    };

    void grow()
    {
        std::vector<Entry> t(std::max<usize>(64, m_slots.size() * 2));
        const usize mask = t.size() - 1;
        for (const Entry& e : m_slots)
        {
            if (e.id == k_none)
                continue;
            usize i = e.hash & mask;
            while (t[i].id != k_none)
                i = (i + 1) & mask;
            t[i] = e;
        }
        m_slots.swap(t);
        m_mask = mask;
    }

    std::vector<Entry> m_slots;
    usize m_mask = 0;
    usize m_size = 0;
};
}  // namespace mymyr::search::detail
