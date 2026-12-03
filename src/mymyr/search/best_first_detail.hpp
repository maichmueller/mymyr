#pragma once
// Internals of the best-first searches (astar.cpp, gbfs.cpp, beam.cpp): open lists, store adapters, SoA search nodes
// and the context every search shares (heuristic, action costs, goal test, blocked states, budgets, observer, plans).

#include "../core/background_free.hpp"

#include "mymyr/core/arena.hpp"
#include "mymyr/core/bitset.hpp"
#include "mymyr/core/hash.hpp"
#include "mymyr/heuristics/action_costs.hpp"
#include "mymyr/search/best_first.hpp"
#include "mymyr/state/chunked_store.hpp"
#include "mymyr/state/compact_store.hpp"
#include "mymyr/state/flat_store.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mymyr::search::bf
{
using Clock = std::chrono::steady_clock;
inline constexpr u32 k_none = ~u32{0};

[[nodiscard]] inline double seconds_since(Clock::time_point t0)
{
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ================================================================================================ open lists
/// Binary min-heap over (p, s, insertion order). The order is total, so pops do not depend on the standard library.
class HeapQueue
{
public:
    static constexpr const char* k_name = "heap";
    HeapQueue() = default;
    explicit HeapQueue(bool /*fallback*/) {}
    /// The key of a value: its IEEE-754 bit pattern mapped so that unsigned order is the order of the values (g can
    /// decrease on numeric tasks whose total-cost effects decrease it); -0 and +0 share a key.
    [[nodiscard]] static u64 key(f64 v) noexcept
    {
        const u64 b = std::bit_cast<u64>(v + 0.0);
        return (b >> 63) ? ~b : (b | (u64{1} << 63));
    }
    /// The value of a key (the inverse of key).
    [[nodiscard]] static f64 value(u64 k) noexcept { return std::bit_cast<f64>((k >> 63) ? (k & ~(u64{1} << 63)) : ~k); }
    [[nodiscard]] const char* name() const noexcept { return k_name; }

    void push(u64 p, u64 s, u32 ref)
    {
        m_h.push_back({p, s, m_seq++, ref});
        usize i = m_h.size() - 1;
        const Entry e = m_h[i];
        while (i > 0)
        {
            const usize q = (i - 1) / 2;
            if (!less(e, m_h[q]))
                break;
            m_h[i] = m_h[q];
            i = q;
        }
        m_h[i] = e;
    }
    [[nodiscard]] bool empty() const noexcept { return m_h.empty(); }
    [[nodiscard]] usize size() const noexcept { return m_h.size(); }
    [[nodiscard]] u64 top_key() noexcept { return m_h.front().p; }
    u32 pop(u64& p)
    {
        const Entry top = m_h.front();
        const Entry e = m_h.back();
        m_h.pop_back();
        const usize n = m_h.size();
        if (n > 0)
        {
            usize i = 0;
            for (;;)
            {
                usize c = 2 * i + 1;
                if (c >= n)
                    break;
                if (c + 1 < n && less(m_h[c + 1], m_h[c]))
                    ++c;
                if (!less(m_h[c], e))
                    break;
                m_h[i] = m_h[c];
                i = c;
            }
            m_h[i] = e;
        }
        p = top.p;
        return top.ref;
    }
    [[nodiscard]] u64 bytes() const noexcept { return m_h.capacity() * sizeof(Entry); }

private:
    struct Entry
    {
        u64 p, s, seq;
        u32 ref;
    };
    [[nodiscard]] static bool less(const Entry& a, const Entry& b) noexcept
    {
        if (a.p != b.p)
            return a.p < b.p;
        if (a.s != b.s)
            return a.s < b.s;
        return a.seq < b.seq;
    }
    std::vector<Entry> m_h;
    u64 m_seq = 0;
};

/// Two-level bucket queue over keys (p, s) whose values are small non-negative integers, first in first out within a
/// bucket: the same order as HeapQueue. Keys are HeapQueue keys, so lists of both kinds compare their keys.
///
/// A key whose value is not an integer in [0, k_max_key) cannot be bucketed. With `fallback` (Queue::Auto) the queue
/// then moves every entry into a HeapQueue, each bucket in its order, and is a heap from then on: the order of pops
/// stays exactly that of a heap used from the start. Without it (Queue::Bucket) push throws BucketKeyError.
class BucketQueue
{
public:
    static constexpr const char* k_name = "bucket";
    static constexpr u64 k_max_key = u64{1} << 22;
    BucketQueue() = default;
    explicit BucketQueue(bool fallback) : m_fallback(fallback) {}
    [[nodiscard]] static u64 key(f64 v) noexcept { return HeapQueue::key(v); }
    /// "bucket", or "heap" once the entries moved into a heap.
    [[nodiscard]] const char* name() const noexcept { return m_on_heap ? HeapQueue::k_name : k_name; }

    void push(u64 pk, u64 sk, u32 ref)
    {
        u64 p = 0, s = 0;
        if (!m_on_heap && !(bucket(pk, p) && bucket(sk, s)))
            to_heap(bucket(pk, p) ? sk : pk);
        if (m_on_heap)
        {
            m_heap.push(pk, sk, ref);
            return;
        }
        if (p >= m_outer.size())
            m_outer.resize(p + 1);
        Inner& in = m_outer[p];
        if (s >= in.fifo.size())
            in.fifo.resize(s + 1);
        in.fifo[s].v.push_back(ref);
        if (in.count++ == 0 || s < in.cur)
            in.cur = s;
        if (m_count++ == 0 || p < m_cur)
            m_cur = p;
    }
    [[nodiscard]] bool empty() const noexcept { return m_on_heap ? m_heap.empty() : m_count == 0; }
    [[nodiscard]] usize size() const noexcept { return m_on_heap ? m_heap.size() : m_count; }
    [[nodiscard]] u64 top_key() noexcept
    {
        if (m_on_heap)
            return m_heap.top_key();
        return key(static_cast<f64>(top_bucket()));
    }
    u32 pop(u64& p)
    {
        if (m_on_heap)
            return m_heap.pop(p);
        p = key(static_cast<f64>(top_bucket()));
        Inner& in = m_outer[m_cur];
        while (in.fifo[in.cur].head == in.fifo[in.cur].v.size())
            ++in.cur;
        Fifo& f = in.fifo[in.cur];
        const u32 r = f.v[f.head++];
        if (f.head == f.v.size())
        {
            f.v.clear();
            f.head = 0;
        }
        else if (f.head >= 4096 && 2 * static_cast<usize>(f.head) >= f.v.size())
        {
            f.v.erase(f.v.begin(), f.v.begin() + f.head);
            f.head = 0;
        }
        --in.count;
        --m_count;
        return r;
    }
    [[nodiscard]] u64 bytes() const noexcept
    {
        u64 b = m_heap.bytes() + m_outer.capacity() * sizeof(Inner);
        for (const Inner& in : m_outer)
        {
            b += in.fifo.capacity() * sizeof(Fifo);
            for (const Fifo& f : in.fifo)
                b += f.v.capacity() * sizeof(u32);
        }
        return b;
    }

private:
    struct Fifo
    {
        std::vector<u32> v;
        u32 head = 0;
    };
    struct Inner
    {
        std::vector<Fifo> fifo;
        u64 cur = 0;
        u64 count = 0;
    };
    /// The bucket of key k: false when its value is not an integer in [0, k_max_key).
    [[nodiscard]] static bool bucket(u64 k, u64& b) noexcept
    {
        const f64 v = HeapQueue::value(k);
        if (!(v >= 0 && v < static_cast<f64>(k_max_key)) || v != std::floor(v))
            return false;
        b = static_cast<u64>(v);
        return true;
    }
    [[nodiscard]] u64 top_bucket() noexcept
    {
        while (m_outer[m_cur].count == 0)
            ++m_cur;
        return m_cur;
    }
    /// Moves the entries into m_heap (bucket by bucket, each in its first-in-first-out order), or throws BucketKeyError
    /// without `fallback`; `bad` is the key that cannot be bucketed.
    void to_heap(u64 bad)
    {
        if (!m_fallback)
            throw BucketKeyError(std::format("mymyr best-first search: the bucket queue takes small non-negative "
                                             "integral keys (g, h and f values below {}), and the search produced {} "
                                             "(use Queue::Heap or Queue::Auto)",
                                             k_max_key, HeapQueue::value(bad)));
        for (usize p = 0; p < m_outer.size(); ++p)
            for (usize s = 0; s < m_outer[p].fifo.size(); ++s)
            {
                const Fifo& f = m_outer[p].fifo[s];
                for (usize i = f.head; i < f.v.size(); ++i)
                    m_heap.push(key(static_cast<f64>(p)), key(static_cast<f64>(s)), f.v[i]);
            }
        m_outer = {};
        m_count = 0;
        m_cur = 0;
        m_on_heap = true;
    }
    std::vector<Inner> m_outer;
    u64 m_cur = 0;
    u64 m_count = 0;
    HeapQueue m_heap;
    bool m_fallback = false;
    bool m_on_heap = false;
};

/// An alternating open list over a preferred (0) and a standard (1) list: up to `weight` pops from the current
/// list, then the next non-empty one.
template<class Q>
class Alternating
{
public:
    Alternating(u32 preferred_weight, u32 standard_weight, bool fallback)
        : m_q{Q(fallback), Q(fallback)}, m_w{preferred_weight, standard_weight}
    {
    }
    /// The name of the lists' kind: HeapQueue's once either list moved into a heap.
    [[nodiscard]] const char* name() const noexcept
    {
        return m_q[0].name() != Q::k_name ? m_q[0].name() : m_q[1].name();
    }
    [[nodiscard]] Q& list(u32 i) noexcept { return m_q[i]; }
    [[nodiscard]] bool empty() const noexcept { return m_q[0].empty() && m_q[1].empty(); }
    [[nodiscard]] usize size() const noexcept { return m_q[0].size() + m_q[1].size(); }
    /// Pops the next entry; `from` is the list it came from.
    u32 pop(u64& p, u32& from)
    {
        if (m_q[m_pos].empty() || m_count >= m_w[m_pos])
        {
            do
                m_pos ^= 1;
            while (m_q[m_pos].empty());
            m_count = 0;
        }
        ++m_count;
        from = m_pos;
        return m_q[m_pos].pop(p);
    }
    /// Smallest key over both lists (not empty).
    [[nodiscard]] u64 min_key()
    {
        if (m_q[0].empty())
            return m_q[1].top_key();
        if (m_q[1].empty())
            return m_q[0].top_key();
        return std::min(m_q[0].top_key(), m_q[1].top_key());
    }
    [[nodiscard]] u64 bytes() const noexcept { return m_q[0].bytes() + m_q[1].bytes(); }

private:
    Q m_q[2];
    u32 m_w[2];
    u32 m_pos = 0;
    u32 m_count = 0;
};

// ================================================================================================ store adapters
/// The state being expanded: its fluent words (trimmed length n) and, numeric tasks, its numeric words.
struct Cur
{
    std::vector<u64> w, num;
    u32 n = 0;
    [[nodiscard]] StateView view() const noexcept
    {
        return {w.data(), n, num.empty() ? nullptr : num.data(), static_cast<u32>(num.size())};
    }
};

// A search refers to open states by a u32 `ref`: the state id for Flat and Chunked, an open-list record (the state's
// words) for Compact. Ids are dense and assigned in insertion order by every adapter (the start state is 0). Numeric
// tasks: every state also carries the task's numeric words (states that differ only in their values are distinct).
//
//   insert(s)                             -> {id, new}      a state given by its view (the start state)
//   load(ref, cur)                        -> id             the words of an open state into cur
//   release(ref)                                            the open entry is done (Compact frees the record)
//   make_ref(id, s)                       -> ref            an open entry for state id with view s
//   successor(cur, d, next, succ)         -> nn             the successor's fluent words under delta d into next
//   insert_successor(parent, cur, next, nn, d) -> {id, new} (the successor's numeric words are d.num)

class FlatAdapter
{
public:
    static constexpr const char* k_name = "flat";
    static constexpr bool k_needs_words = false;
    explicit FlatAdapter(const Task& task) : m_store(std::max<u32>(1, task.words()), 16, task.numeric_words()) {}

    std::pair<u32, bool> insert(StateView s)
    {
        const auto [id, fresh] = m_store.insert(s.w, s.nw, s.num);
        return {id.v, fresh};
    }
    [[nodiscard]] u32 id_of(u32 ref) const noexcept { return ref; }
    u32 load(u32 ref, Cur& cur)
    {
        const u32 W = m_store.stride();
        const u64* rec = m_store.words(StateId{ref});
        cur.w.assign(rec, rec + W);  // the arena may move while the state is expanded
        cur.num.assign(rec + W, rec + W + m_store.numeric_words());
        cur.n = bits::trimmed_size(cur.w.data(), W);
        return ref;
    }
    void release(u32) noexcept {}
    u32 make_ref(u32 id, StateView) noexcept { return id; }
    u32 successor(Cur& cur, const Delta& d, std::vector<u64>& next, Successors&)
    {
        return apply_delta(cur.w.data(), cur.n, d, next);
    }
    std::pair<u32, bool> insert_successor(u32, const Cur&, const u64* next, u32 nn, const Delta& d)
    {
        const auto [id, fresh] = m_store.insert(next, nn, d.num);
        return {id.v, fresh};
    }
    [[nodiscard]] u32 size() const noexcept { return m_store.size(); }
    [[nodiscard]] u64 bytes() const noexcept { return m_store.bytes(); }

private:
    FlatStateStore m_store;
};

class ChunkedAdapter
{
public:
    static constexpr const char* k_name = "chunked";
    static constexpr bool k_needs_words = false;
    explicit ChunkedAdapter(const Task& task) : m_store(std::max<u32>(1, task.words()), task.numeric_words()) {}

    std::pair<u32, bool> insert(StateView s)
    {
        const auto [id, fresh] = m_store.insert(s.w, s.nw, s.num);
        return {id.v, fresh};
    }
    [[nodiscard]] u32 id_of(u32 ref) const noexcept { return ref; }
    u32 load(u32 ref, Cur& cur)
    {
        const u32 W = m_store.words();
        cur.w.assign(W, 0);
        cur.num.assign(m_store.numeric_words(), 0);
        m_store.decode(StateId{ref}, cur.w.data(), cur.num.data());
        cur.n = bits::trimmed_size(cur.w.data(), W);
        return ref;
    }
    void release(u32) noexcept {}
    u32 make_ref(u32 id, StateView) noexcept { return id; }
    u32 successor(Cur& cur, const Delta& d, std::vector<u64>& next, Successors& succ)
    {
        u32 W = m_store.words();
        u32 need = 0;
        MYMYR_NOVECTOR
        for (SlotId a : d.add)
            need = std::max<u32>(need, bits::word_of(a.v) + 1);
        if (need > W || cur.w.size() < W)
        {
            // more atoms were interned (lazy slots): extend every state with zero chunks
            if (need > W)
                m_store.widen(std::max(W * 2, need));
            W = m_store.words();
            cur.w.resize(W, 0);
            succ.engine().set_state(cur.w.data(), cur.n);  // cur may have moved; the view is unchanged
        }
        next.resize(W);
        std::memcpy(next.data(), cur.w.data(), W * sizeof(u64));
        for (SlotId x : d.del)
            if (bits::word_of(x.v) < W)
                bits::reset(next.data(), x.v);
        for (SlotId x : d.add)
            bits::set(next.data(), x.v);
        return W;
    }
    std::pair<u32, bool> insert_successor(u32 parent, const Cur& cur, const u64* next, u32, const Delta& d)
    {
        const auto [id, fresh] = m_store.insert_successor(StateId{parent}, cur.w.data(), next, d);
        return {id.v, fresh};
    }
    [[nodiscard]] u32 size() const noexcept { return m_store.size(); }
    [[nodiscard]] u64 bytes() const noexcept { return m_store.bytes(); }

private:
    ChunkedStateStore m_store;
};

/// Fingerprint -> dense id (open addressing over (a, b, id)); the fingerprint (0, 0) is kept aside.
class FingerprintMap
{
public:
    FingerprintMap() : m_a(1u << 16, 0), m_b(1u << 16, 0), m_id(1u << 16, 0), m_mask((1u << 16) - 1) {}

    std::pair<u32, bool> insert(Fingerprint128 f)
    {
        if (f.a == 0 && f.b == 0)
        {
            if (m_zero != k_none)
                return {m_zero, false};
            m_zero = m_count++;
            return {m_zero, true};
        }
        if ((m_used + 1) * 10 > m_a.size() * 7)
            grow();
        for (u64 j = hash::mix64(f.a) & m_mask;; j = (j + 1) & m_mask)
        {
            if (!(m_a[j] | m_b[j]))
            {
                if (m_count == k_none - 1)
                    throw std::length_error("mymyr best-first search: more than 2^32 - 2 states");
                m_a[j] = f.a;
                m_b[j] = f.b;
                m_id[j] = m_count;
                ++m_used;
                return {m_count++, true};
            }
            if (m_a[j] == f.a && m_b[j] == f.b)
                return {m_id[j], false};
        }
    }
    [[nodiscard]] u32 size() const noexcept { return m_count; }
    [[nodiscard]] u64 bytes() const noexcept { return m_a.capacity() * 16 + m_id.capacity() * 4; }

private:
    void grow()
    {
        const usize n = m_a.size() * 2;
        std::vector<u64> na(n, 0), nb(n, 0);
        std::vector<u32> ni(n, 0);
        const u64 mask = n - 1;
        for (usize i = 0; i < m_a.size(); ++i)
            if (m_a[i] | m_b[i])
            {
                u64 j = hash::mix64(m_a[i]) & mask;
                while (na[j] | nb[j])
                    j = (j + 1) & mask;
                na[j] = m_a[i];
                nb[j] = m_b[i];
                ni[j] = m_id[i];
            }
        m_a.swap(na);
        m_b.swap(nb);
        m_id.swap(ni);
        m_mask = mask;
    }
    std::vector<u64> m_a, m_b;
    std::vector<u32> m_id;
    u64 m_mask;
    u64 m_used = 0;
    u32 m_count = 0;
    u32 m_zero = k_none;
};

/// Closed states as 128-bit Zobrist fingerprints (keys from canonical atom ids, as the compact BrFS; numeric tasks also
/// mix in a hash of the numeric words); every open-list entry owns a record with its state's words.
class CompactAdapter
{
public:
    static constexpr const char* k_name = "compact";
    static constexpr bool k_needs_words = true;
    explicit CompactAdapter(const Task& task)
        : m_atoms(task.atoms()), m_w(std::max<u32>(1, task.words())), m_nn(task.numeric_words())
    {
        ensure_keys();
    }

    std::pair<u32, bool> insert(StateView s) { return m_map.insert(with_numeric(fingerprint(s.w, s.nw), s.num)); }
    [[nodiscard]] u32 id_of(u32 ref) const noexcept { return static_cast<u32>(m_rec[static_cast<usize>(ref) * stride()]); }
    u32 load(u32 ref, Cur& cur)
    {
        const u64* r = m_rec.data() + static_cast<usize>(ref) * stride();
        cur.w.assign(r + 1, r + 1 + m_w);
        cur.num.assign(r + 1 + m_w, r + 1 + m_w + m_nn);
        cur.n = bits::trimmed_size(cur.w.data(), m_w);
        m_cur_fp = fingerprint(cur.w.data(), cur.n);
        return static_cast<u32>(r[0]);
    }
    void release(u32 ref) { m_free.push_back(ref); }
    u32 make_ref(u32 id, StateView s)
    {
        const u32 n = bits::trimmed_size(s.w, s.nw);
        if (n > m_w)
            widen(std::max(m_w * 2, n));
        u32 ref;
        if (!m_free.empty())
        {
            ref = m_free.back();
            m_free.pop_back();
        }
        else
        {
            ref = m_records++;
            m_rec.resize(static_cast<usize>(m_records) * stride(), 0);
        }
        u64* r = m_rec.data() + static_cast<usize>(ref) * stride();
        r[0] = id;
        std::copy_n(s.w, n, r + 1);
        std::fill(r + 1 + n, r + 1 + m_w, u64{0});
        if (m_nn)
            std::memcpy(r + 1 + m_w, s.num, m_nn * sizeof(u64));
        return ref;
    }
    u32 successor(Cur& cur, const Delta& d, std::vector<u64>& next, Successors&)
    {
        const u32 n = cur.n;
        const u32 nn = apply_delta(cur.w.data(), n, d, next);
        ensure_keys();
        Fingerprint128 f = m_cur_fp;
        const u32 tw = std::max(n, nn);
        if (m_tog.size() < tw)
            m_tog.resize(tw, 0);
        m_changed.clear();
        auto toggle = [&](u32 slot)
        {
            // each atom whose truth value changes, once (the lists may repeat slots)
            if (bits::test(cur.w.data(), n, slot) != bits::test(next.data(), nn, slot) && !bits::test(m_tog.data(), tw, slot))
            {
                bits::set(m_tog.data(), slot);
                f.toggle(m_keys[slot]);
                m_changed.push_back(slot);
            }
        };
        for (SlotId x : d.del)
            toggle(x.v);
        for (SlotId x : d.add)
            toggle(x.v);
        for (u32 slot : m_changed)
            bits::reset(m_tog.data(), slot);
        m_next_fp = with_numeric(f, d.num);
        return nn;
    }
    std::pair<u32, bool> insert_successor(u32, const Cur&, const u64*, u32, const Delta&) { return m_map.insert(m_next_fp); }
    [[nodiscard]] u32 size() const noexcept { return m_map.size(); }
    [[nodiscard]] u64 bytes() const noexcept { return m_map.bytes() + m_rec.capacity() * sizeof(u64); }

private:
    [[nodiscard]] usize stride() const noexcept { return static_cast<usize>(m_w) + 1 + m_nn; }
    void ensure_keys()
    {
        const u32 slots = m_atoms.fluent_slots();
        while (m_keys.size() < slots)
        {
            const u64 c = m_atoms.canonical(AtomKind::Fluent, static_cast<u32>(m_keys.size()));
            m_keys.push_back({hash::mix64(2 * c + 1 + 0x9E3779B97F4A7C15ULL), hash::mix64(2 * c + 2 + 0x9E3779B97F4A7C15ULL)});
        }
    }
    Fingerprint128 fingerprint(const u64* w, u32 n)
    {
        ensure_keys();
        Fingerprint128 f;
        bits::for_each(w, n, [&](u64 slot) { f.toggle(m_keys[slot]); });
        return f;
    }
    /// The fingerprint of a state with atom fingerprint f and numeric words num (as the compact BrFS).
    [[nodiscard]] Fingerprint128 with_numeric(Fingerprint128 f, const u64* num) const noexcept
    {
        if (m_nn)
        {
            f.a ^= hash::words(num, m_nn, 0x3c6ef372fe94f82bULL);
            f.b ^= hash::words(num, m_nn, 0xa54ff53a5f1d36f1ULL);
        }
        return f;
    }
    void widen(u32 nw)
    {
        const usize ns = static_cast<usize>(nw) + 1 + m_nn;
        std::vector<u64> nr(static_cast<usize>(m_records) * ns, 0);
        for (usize i = 0; i < m_records; ++i)
        {
            const u64* r = m_rec.data() + i * stride();
            u64* o = nr.data() + i * ns;
            std::memcpy(o, r, (static_cast<usize>(m_w) + 1) * sizeof(u64));
            if (m_nn)
                std::memcpy(o + 1 + nw, r + 1 + m_w, m_nn * sizeof(u64));
        }
        m_rec.swap(nr);
        m_w = nw;
    }

    const AtomIndex& m_atoms;
    u32 m_w;
    u32 m_nn;  // numeric words per state
    std::vector<Fingerprint128> m_keys;
    FingerprintMap m_map;
    std::vector<u64> m_rec;  // records: [id, words (m_w), numeric words (m_nn)]
    u32 m_records = 0;
    std::vector<u32> m_free;
    Fingerprint128 m_cur_fp, m_next_fp;  // m_cur_fp covers the atoms only (updated per transition)
    std::vector<u64> m_tog;
    std::vector<u32> m_changed;
};

// ================================================================================================ search nodes
/// SoA search nodes keyed by state id.
struct Nodes
{
    enum : u8
    {
        New = 0,       // generated, never opened (beam: not retained)
        Open = 1,
        Closed = 2,
        DeadEnd = 3,
        StatusMask = 3,
        Goal = 4,       // a goal state (tested once, when first generated)
        Evaluated = 8,  // h holds the state's value
        Candidate = 16, // beam: in the current candidate list
    };

    std::vector<u32> parent, schema;
    std::vector<u64> offset;
    std::vector<ObjectId> binding;
    std::vector<f64> g, h;
    std::vector<u8> flags;
    std::vector<u32> depth;  // only with a depth budget
    bool track_depth = false;
    std::vector<u64> path_status;  // path-dependent heuristics: path_words words per node (Heuristic::progress)
    u32 path_words = 0;

    void add(u32 p, u32 s, const ObjectId* b, u32 arity, f64 gv)
    {
        parent.push_back(p);
        schema.push_back(s);
        offset.push_back(binding.size());
        binding.insert(binding.end(), b, b + arity);
        g.push_back(gv);
        h.push_back(0);
        flags.push_back(New);
        if (track_depth)
            depth.push_back(p == k_none ? 0 : depth[p] + 1);
        if (path_words)
            path_status.resize(path_status.size() + path_words, 0);
    }
    [[nodiscard]] std::span<u64> path_of(u32 id) noexcept
    {
        return {path_status.data() + static_cast<usize>(id) * path_words, path_words};
    }
    [[nodiscard]] std::span<const u64> path_of(u32 id) const noexcept
    {
        return {path_status.data() + static_cast<usize>(id) * path_words, path_words};
    }
    void relink(u32 id, u32 p, u32 s, const ObjectId* b, u32 arity, f64 gv)
    {
        parent[id] = p;
        schema[id] = s;
        offset[id] = binding.size();
        binding.insert(binding.end(), b, b + arity);
        g[id] = gv;
        if (track_depth)
            depth[id] = depth[p] + 1;
    }
    [[nodiscard]] u8 status(u32 id) const noexcept { return flags[id] & StatusMask; }
    void set_status(u32 id, u8 st) noexcept { flags[id] = static_cast<u8>((flags[id] & ~StatusMask) | st); }
    [[nodiscard]] bool has(u32 id, u8 f) const noexcept { return (flags[id] & f) != 0; }
    void set(u32 id, u8 f) noexcept { flags[id] = static_cast<u8>(flags[id] | f); }
    void unset(u32 id, u8 f) noexcept { flags[id] = static_cast<u8>(flags[id] & ~f); }

    [[nodiscard]] std::vector<Action> plan(u32 id, Successors& succ) const
    {
        std::vector<Action> out;
        for (u32 v = id; parent[v] != k_none; v = parent[v])
        {
            const u32 s = schema[v];
            const ObjectId* b = binding.data() + offset[v];
            out.emplace_back(SchemaId{s}, std::vector<ObjectId>(b, b + succ.arity(s)));
        }
        std::reverse(out.begin(), out.end());
        return out;
    }
    [[nodiscard]] u64 bytes() const noexcept
    {
        return parent.capacity() * 4 + schema.capacity() * 4 + offset.capacity() * 8 + binding.capacity() * 4 +
               g.capacity() * 8 + h.capacity() * 8 + flags.capacity() + depth.capacity() * 4 + path_status.capacity() * 8;
    }
};

/// The transitions of one expansion, buffered while the successor generator runs (goal tests and evaluations need
/// the engine afterwards). A kept state is its trimmed fluent words followed by `nn` numeric words. An expansion can
/// have tens of millions of transitions, so the buffers live in segments that never move (a doubling vector would copy
/// all of them, between two checks of the time and the token, each time it grows); clear() keeps the segments for the
/// next expansion.
class Transitions
{
public:
    struct T
    {
        u64 boff;  // binding in the binding arena (k_absent: arity 0)
        u64 woff;  // words in the word arena (k_absent: not kept)
        f64 g;     // g of the child through this transition
        u32 schema;
        u32 child;
        u32 nw;  // fluent words kept (0: none, or not kept)
        bool fresh;
        bool preferred;
    };

    /// Buffers for the transitions of `task`'s states (a kept state is at most max_words() + numeric_words() words).
    explicit Transitions(const Task& task)
        : m_t(10), m_bind(12), m_words(std::max<u32>(12, std::bit_width(u64{task.max_words()} + task.numeric_words())))
    {
    }

    /// Empties the buffers; kept states will carry `numeric_words` numeric words.
    void clear(u32 numeric_words) noexcept
    {
        m_t.clear();
        m_bind.clear();
        m_words.clear();
        m_nn = numeric_words;
    }
    /// Appends a transition by (schema, b) to `child`, keeping the state when `keep`: its fluent words w[0, nw)
    /// (trimmed) and numeric_words numeric words num.
    void push(u32 schema, const ObjectId* b, u32 arity, u32 child, f64 g, bool fresh, bool preferred, bool keep,
              const u64* w, u32 nw, const u64* num)
    {
        T t{k_absent, k_absent, g, schema, child, 0, fresh, preferred};
        if (arity)
        {
            t.boff = m_bind.alloc_contiguous(arity);
            std::memcpy(static_cast<void*>(m_bind.ptr(t.boff)), b, usize{arity} * sizeof(ObjectId));
        }
        if (keep)
        {
            t.nw = nw;
            t.woff = m_words.alloc_contiguous(u64{nw} + m_nn);  // the empty state of a classical task: no words
            u64* dst = m_words.ptr(t.woff);
            if (nw != 0)
                std::memcpy(dst, w, usize{nw} * sizeof(u64));
            if (m_nn != 0 && num != nullptr)
                std::memcpy(dst + nw, num, usize{m_nn} * sizeof(u64));
        }
        m_t.push_back(t);
    }

    [[nodiscard]] usize size() const noexcept { return m_t.size(); }
    [[nodiscard]] const T& operator[](usize i) const noexcept { return m_t[i]; }
    [[nodiscard]] const ObjectId* binding(const T& x) const noexcept
    {
        return x.boff == k_absent ? nullptr : m_bind.ptr(x.boff);
    }
    /// The kept state of x (empty when x keeps none).
    [[nodiscard]] StateView view(const T& x) const noexcept
    {
        if (x.woff == k_absent)
            return {nullptr, 0, nullptr, 0};
        const u64* w = m_words.ptr(x.woff);
        return {w, x.nw, m_nn ? w + x.nw : nullptr, m_nn};
    }
    /// Bytes the buffers hold: the most each has been filled with, by this expansion or an earlier one (clear() keeps
    /// the segments, whose filled pages stay resident).
    [[nodiscard]] u64 bytes() const noexcept
    {
        return m_t.touched() * sizeof(T) + m_bind.touched() * sizeof(ObjectId) + m_words.touched() * sizeof(u64);
    }

    class Iterator
    {
    public:
        Iterator(const Transitions& tr, usize i) noexcept : m_tr(&tr), m_i(i) {}
        const T& operator*() const noexcept { return (*m_tr)[m_i]; }
        Iterator& operator++() noexcept
        {
            ++m_i;
            return *this;
        }
        bool operator==(const Iterator&) const noexcept = default;

    private:
        const Transitions* m_tr;
        usize m_i;
    };
    [[nodiscard]] Iterator begin() const noexcept { return {*this, 0}; }
    [[nodiscard]] Iterator end() const noexcept { return {*this, size()}; }

private:
    static constexpr u64 k_absent = ~u64{0};

    SegmentedArena<T> m_t;
    SegmentedArena<ObjectId> m_bind;
    SegmentedArena<u64> m_words;
    u32 m_nn = 0;  // numeric words per kept state
};

// ================================================================================================ context
/// Everything a best-first search shares: heuristic, costs, goal test, blocked states, budgets, observer, result.
class Context
{
public:
    Context(const Task& task, const BestFirstOptions& o, BestFirstResult& r, const char* algorithm);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    /// False when the search cannot run (r.status and r.message are set).
    [[nodiscard]] bool ok() const noexcept { return m_ok; }

    const Task& task;
    const BestFirstOptions& o;
    BestFirstResult& r;
    WorkspaceLease lease;
    Successors& succ;
    heuristics::Heuristic* h = nullptr;
    const heuristics::ActionCosts* costs = nullptr;
    State start;
    f64 g0 = 0;
    SearchObserver* obs = nullptr;
    bool witness = false, canonical = true;
    bool batched = false;         // the heuristic evaluates batches (Heuristic::batched)
    bool goal_view = false;       // a GoalSpec::AnyOf goal reads derived atoms: is_goal prepares the state
    bool path_dependent = false;  // the heuristic keeps a status per node (Heuristic::path_dependent)
    u32 status_words = 0;         // words of a node's status
    u32 nn = 0;                   // numeric words per state
    u64 max_states = ~u64{0};
    f64 weight = 1;               // f = g + weight * h (A*)
    f64 bound = std::numeric_limits<f64>::infinity();  // plans cost less (A*)
    bool bounded = false;         // the bound is finite
    bool bound_with_h = false;    // the bound prunes by g + h (an admissible heuristic of the task's goal)
    /// A*: g must not decrease along a transition (A*'s termination with reopening and its optimality rest on
    /// non-negative costs); a transition that lowers g makes the search fail, as under a finite bound.
    bool nonnegative = false;
    bool lowered_g = false;       // a transition lowered g (expand stops; the search fails)
    bool queue_fallback = false;  // Queue::Auto: a bucket queue moves into a heap at a key it cannot bucket
    /// h = +inf proves a dead end only when the heuristic estimates the goal the search tests (GoalSpec::Task or
    /// AnyOf). Under GoalSpec::Custom it estimates the task's goal, which the search does not test: its values then
    /// only order the states, and a state with h = +inf stays in the search, after every state with a finite value.
    bool inf_is_dead_end = true;
    /// Whether h proves the state a dead end (see inf_is_dead_end).
    [[nodiscard]] bool dead_end(f64 hv) const noexcept
    {
        return inf_is_dead_end && hv == std::numeric_limits<f64>::infinity();
    }
    f64 lowered_from = 0, lowered_to = 0;  // the metric values of the first such transition

    /// Whether a state with metric value g and heuristic value h (0 when not evaluated) cannot lie on a plan cheaper
    /// than the cost bound.
    [[nodiscard]] bool beyond_bound(f64 g, f64 h) const noexcept { return g >= bound || (bound_with_h && g + h >= bound); }

    /// g of the successor under delta d of a state whose g is gp: the metric value of the successor (total-cost
    /// effects applied to gp, or the metric of the successor's numeric values).
    [[nodiscard]] f64 g_next(f64 gp, const Delta& d) const { return costs->next(gp, d); }
    f64 evaluate(StateView s);
    /// h of node id with state s: with its status for a path-dependent heuristic.
    f64 evaluate(StateView s, const Nodes& nodes, u32 id);
    /// Path-dependent heuristics: the status of the start node id with state s.
    void start_status(Nodes& nodes, u32 id, StateView s)
    {
        if (path_dependent)
            h->initial_status(s, nodes.path_of(id));
    }
    /// Path-dependent heuristics: the status of node `child` (state cs) through the transition from node `parent` (state
    /// ps) by action (schema, b): its status when the child is new (`fresh`), else merged into the status it has.
    void progress(Nodes& nodes, u32 parent, StateView ps, u32 schema, const ObjectId* b, u32 child, StateView cs, bool fresh)
    {
        if (!path_dependent)
            return;
        const ActionLabel a{SchemaId{schema}, std::span<const ObjectId>(b, succ.arity(schema))};
        if (fresh)
        {
            h->progress(nodes.path_of(parent), ps, a, cs, nodes.path_of(child));
            return;
        }
        m_status.resize(status_words);
        h->progress(nodes.path_of(parent), ps, a, cs, m_status);
        (void)h->merge(nodes.path_of(child), m_status);
    }
    /// Batched evaluators: h of each state of `states` into `out`, in one call of the heuristic (one per state for
    /// GoalSpec::AnyOf).
    void evaluate(std::span<const StateView> states, std::span<f64> out);
    /// Batched evaluators: goal-tests the fresh transitions of tr in order (stopping after the first goal state when
    /// `stop_at_goal`, where GBFS ends the search) and evaluates in one call the fresh ones up to that point
    /// (`goals_too`: goal states as well, as A* does), into fresh_goal and fresh_h (indexed like tr).
    void evaluate_fresh(const Transitions& tr, bool stop_at_goal, bool goals_too);
    std::vector<u8> fresh_goal;
    std::vector<f64> fresh_h;
    bool is_goal(StateView s);
    [[nodiscard]] bool blocked(const u64* w, u32 n, const u64* num) const
    {
        return m_has_blocked && m_blocked.find({w, n, num, nn}).valid();
    }
    /// The bytes the running search holds (Budget::max_bytes; the search's memory_bytes): set by each search once its
    /// store, nodes and open lists exist, and reset before they go. The budget and memory_bytes add the context's own
    /// buffers (buffer_bytes()).
    std::function<u64()> held;
    /// Bytes of the buffers of batched evaluation (evaluate_fresh: the goals and values of an expansion's fresh
    /// transitions and the batch handed to the heuristic), which keep their capacity from one expansion to the next.
    [[nodiscard]] u64 buffer_bytes() const noexcept
    {
        return fresh_goal.capacity() + (fresh_h.capacity() + m_batch_h.capacity()) * sizeof(f64) +
               m_batch.capacity() * sizeof(StateView) + m_batch_index.capacity() * sizeof(u32) +
               m_status.capacity() * sizeof(u64);
    }
    /// Budget, memory, time, cancellation and progress, once per expansion. False (and r.status set) to stop.
    bool keep_going();
    /// Inside an expansion, before a transition: the time, the cancellation and the memory every k_check_transitions
    /// transitions. False (and r.status set) to stop.
    bool keep_generating()
    {
        if (++m_transitions != k_check_transitions) [[likely]]
            return true;
        m_transitions = 0;
        return check_time_and_token() && check_memory();
    }
    /// The task's goal has a false static literal.
    [[nodiscard]] bool unsolvable() const;
    void begin_search();
    /// Status Solved with the plan to `id` (nodes) and the goal state. `cheapest`: rewrite each step to the
    /// cheapest action between its two states.
    void solved(const Nodes& nodes, u32 id, StateView goal, bool cheapest);
    /// Status Solved with `plan`, whose goal state `goal` has metric value g.
    void solved(std::vector<Action> plan, f64 g, StateView goal, bool cheapest);
    /// Final bookkeeping: statistics, heuristic statistics, observer on_end.
    void finish(u64 states, u64 bytes);
    [[nodiscard]] Action action(u32 schema, const ObjectId* b) const
    {
        return Action(SchemaId{schema}, std::vector<ObjectId>(b, b + succ.arity(schema)));
    }

    /// Runs the successor generator on the prepared state; emit returns false to stop. False (and r.status set) when
    /// the time or the token stopped it while it buffered a schema's bindings for the canonical order.
    template<class Emit>
    bool generate(Emit&& emit)
    {
        bool stopped = false;
        succ.generate_polled<true>(emit, [&] { return stopped = !check_time_and_token(); }, witness, canonical);
        return !stopped;
    }

private:
    bool check_time_and_token();
    bool check_memory();

    std::unique_ptr<heuristics::Heuristic> m_owned;
    std::unique_ptr<heuristics::ActionCosts> m_costs;
    FlatStateStore m_blocked;
    bool m_has_blocked = false;
    bool m_ok = true;
    Clock::time_point m_t0, m_search_t0, m_deadline;
    bool m_timed = false;
    u64 m_tick = 0;
    u32 m_transitions = 0;
    u64 m_next_progress = 0;
    std::vector<u64> m_status;  // a status through another path, before the merge
    std::vector<StateView> m_batch;
    std::vector<u32> m_batch_index;
    std::vector<f64> m_batch_h;
};

/// Points Context::held at a search's memory while the search runs.
class HeldScope
{
public:
    HeldScope(Context& c, std::function<u64()> held) : m_c(c) { m_c.held = std::move(held); }
    ~HeldScope() { m_c.held = nullptr; }
    HeldScope(const HeldScope&) = delete;
    HeldScope& operator=(const HeldScope&) = delete;

private:
    Context& m_c;
};

/// A metric value for an error message (shortest round-trip form).
inline std::string format_g(f64 g) { return std::format("{}", g); }

/// Generates the transitions of state `id` (cur) into tr, in generation order: blocked successors are dropped
/// (pruned, on_prune), the others are inserted into the store; a new state gets its search node (parent id, g through
/// this transition), and a path-dependent heuristic's status is progressed along every transition (merged into the
/// status of a state reached before). Words are kept for new states, and for all when the store needs them (Compact),
/// an observer is set, the heuristic is path-dependent or a cost bound is set. `preferred`: record whether each action
/// is a preferred operator of the last evaluation. False (and r.status set) when the search stops inside the
/// expansion: a new state filled the store (max_states: OutOfStates), or the time or the cancellation; the observer
/// then gets on_generate for the transitions generated so far (otherwise the caller sends them). Throws
/// std::invalid_argument when a transition lowers g under a cost bound.
template<class S>
bool expand(Context& c, S& store, Nodes& nodes, u32 id, Cur& cur, std::vector<u64>& next, Transitions& tr, bool preferred)
{
    tr.clear(c.nn);
    if (store.size() >= c.max_states)  // the start state alone fills the store
    {
        c.r.status = SearchStatus::OutOfStates;
        return false;
    }
    c.succ.prepare(cur.view());
    const f64 gp = nodes.g[id];
    // path-dependent: A* re-evaluates on reopening; a cost bound: A* evaluates a state it pruned when it reaches it again
    const bool keep_all = S::k_needs_words || c.obs != nullptr || c.path_dependent || c.bounded;
    bool stop = false;
    const bool generated = c.generate(
        [&](u32 s, const ObjectId* b, const Delta& d) -> bool
        {
            if (!c.keep_generating())
            {
                stop = true;
                return false;
            }
            ++c.r.stats.generated;
            const u32 nn = store.successor(cur, d, next, c.succ);
            if (c.blocked(next.data(), nn, d.num))
            {
                ++c.r.stats.pruned;
                if (c.obs)
                {
                    const Action a = c.action(s, b);
                    const StateView v{next.data(), nn, d.num, c.nn};
                    c.obs->on_generate(id, a, ~u64{0}, v, false);
                    c.obs->on_prune(id, a, v);
                }
                return true;
            }
            const f64 g = c.g_next(gp, d);
            if ((c.bounded || c.nonnegative) && g < gp)  // A* and the bound need non-decreasing g
            {
                c.lowered_g = true;
                c.lowered_from = gp;
                c.lowered_to = g;
                stop = true;
                return false;
            }
            const auto [cid, fresh] = store.insert_successor(id, cur, next.data(), nn, d);
            const u32 arity = c.succ.arity(s);
            if (fresh)
                nodes.add(id, s, b, arity, g);
            c.progress(nodes, id, cur.view(), s, b, cid, {next.data(), nn, d.num, c.nn}, fresh);
            const bool pref = preferred && c.h->preferred(ActionLabel{SchemaId{s}, std::span<const ObjectId>(b, arity)});
            const bool keep = fresh || keep_all;
            tr.push(s, b, arity, cid, g, fresh, pref, keep, next.data(), keep ? bits::trimmed_size(next.data(), nn) : 0,
                    d.num);
            if (fresh && store.size() >= c.max_states)
            {
                c.r.status = SearchStatus::OutOfStates;
                stop = true;
                return false;
            }
            return true;
        });
    stop = stop || !generated;
    if (c.lowered_g)
        throw std::invalid_argument("mymyr " + c.r.algorithm + ": " +
                                    (c.nonnegative ? "A* needs non-negative action costs"
                                                   : "a cost bound needs non-negative action costs") +
                                    ", and a transition lowered the metric value from " + format_g(c.lowered_from) +
                                    " to " + format_g(c.lowered_to) + " (a negative action cost)");
    if (stop && c.obs)  // the search ends inside the expansion: the transitions generated so far still get their event
        for (const Transitions::T& t : tr)
            c.obs->on_generate(id, c.action(t.schema, tr.binding(t)), t.child, tr.view(t), t.fresh);
    return !stop;
}

/// The observer of a search that runs inside another one (the fallback of enforced hill-climbing, the iterations of the
/// anytime search): forwards the per-state events and on_progress to the outer search's observer, which sends
/// on_start, on_pass, on_solution and on_end itself.
class InnerObserver final : public SearchObserver
{
public:
    explicit InnerObserver(SearchObserver& outer) : m_outer(outer) {}
    void on_expand(u64 id, StateView s) override { m_outer.on_expand(id, s); }
    void on_generate(u64 parent, const Action& a, u64 child, StateView s, bool is_new) override
    {
        m_outer.on_generate(parent, a, child, s, is_new);
    }
    void on_prune(u64 parent, const Action& a, StateView s) override { m_outer.on_prune(parent, a, s); }
    bool on_progress(const SearchStatistics& so_far) override { return m_outer.on_progress(so_far); }
    void on_transition(u64 parent, const Action& a, u64 child, StateView s, TransitionOutcome outcome) override
    {
        m_outer.on_transition(parent, a, child, s, outcome);
    }

private:
    SearchObserver& m_outer;
};

/// The kind two open lists ended as: "heap" once either moved into a heap.
template<class L, class M>
[[nodiscard]] const char* queue_name(const L& a, const M& b) noexcept
{
    return std::string_view(a.name()) == HeapQueue::k_name ? a.name() : b.name();
}

/// The queue kind for the options (Auto: buckets for small integral costs).
[[nodiscard]] bool use_buckets(const Context& c);
/// The store kind for the options (Auto: Flat for W <= 8 words, Chunked above).
[[nodiscard]] BestFirstOptions::Store store_kind(const Context& c);

/// Instantiates `Run<Store, Queue>{}(c)` for the store and queue the options select.
template<template<class, class> class Run>
void dispatch(Context& c)
{
    const bool buckets = use_buckets(c);
    c.queue_fallback = c.o.queue == BestFirstOptions::Queue::Auto;
    switch (store_kind(c))
    {
        case BestFirstOptions::Store::Chunked:
            buckets ? Run<ChunkedAdapter, BucketQueue>{}(c) : Run<ChunkedAdapter, HeapQueue>{}(c);
            break;
        case BestFirstOptions::Store::Compact:
            buckets ? Run<CompactAdapter, BucketQueue>{}(c) : Run<CompactAdapter, HeapQueue>{}(c);
            break;
        default: buckets ? Run<FlatAdapter, BucketQueue>{}(c) : Run<FlatAdapter, HeapQueue>{}(c); break;
    }
}

/// The status of a search whose heuristic was interrupted (deadline or cancellation).
[[nodiscard]] inline SearchStatus interrupted_status(const SearchControl& control)
{
    return control.cancel.requested() ? SearchStatus::Cancelled : SearchStatus::OutOfTime;
}

/// The heuristic a search builds for itself from `ho`: its grounding stays within the time left of control's budget
/// (counted from t0) and stops on control's token; beyond the grounding budget the lifted fallback takes over. Throws
/// heuristics::Interrupted when the time ran out or the token was requested while it was built.
std::unique_ptr<heuristics::Heuristic> own_heuristic(const Task& task, heuristics::Options ho, const SearchControl& control,
                                                     Clock::time_point t0);

/// Throws std::invalid_argument for option values the search does not take (`astar`: A*, which takes a weight and a
/// cost bound).
void check_options(const BestFirstOptions& o, const char* algorithm, bool astar);

/// Runs a search: checks the options (std::invalid_argument), builds the context, checks for an unsolvable goal,
/// dispatches, catches errors (status Failed).
template<template<class, class> class Run>
BestFirstResult run(const Task& task, const BestFirstOptions& o, const char* algorithm, bool astar = false)
{
    check_options(o, algorithm, astar);
    BestFirstResult r;
    std::unique_ptr<Context> c;
    try
    {
        c = std::make_unique<Context>(task, o, r, algorithm);
        if (!c->ok())
            return r;
        c->nonnegative = astar;
        dispatch<Run>(*c);
    }
    catch (const BucketKeyError&)
    {
        throw;  // a misuse of Queue::Bucket, like the option checks above
    }
    catch (const heuristics::Interrupted&)
    {
        // a long evaluation (the lifted fallback) ran past the deadline or was cancelled; the context exists unless
        // its construction was interrupted
        r.status = interrupted_status(o.control);
        if (c)
            c->finish(r.stats.states, r.stats.memory_bytes);
    }
    catch (const std::exception& e)
    {
        r.status = SearchStatus::Failed;
        r.message = e.what();
        r.plan.clear();
        r.goal_state.reset();
    }
    r.fluent_slots = task.atoms().fluent_slots();
    return r;
}
}  // namespace mymyr::search::bf
