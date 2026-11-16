#pragma once
// NodeStore: the nodes of one search tree (the IW, LIW and ordered-IW passes), in storage that never moves.
//
// A tree is append-only, it is read by id while it grows, and its rows can be wide (a dense task's state is a few
// thousand words). So the store neither relocates nor re-lays out:
//   - a doubling std::vector would copy the whole tree each time it grows, in one memmove that polls no deadline or
//     cancel; past a memory limit that copy runs at swap speed;
//   - a fixed stride would have to re-lay out every row when lazy slots widen the states.
// Instead each record is allocated contiguously in a SegmentedArena (segments double, nothing moves), at its own
// size: [numeric words | binding | fluent part].
//
// The fluent part of a record is stored in whichever of two forms is smaller, chosen per record:
//   - dense: the fluent words as pushed;
//   - compact: the sorted true atoms, delta coded in u16 units: the atom count (two units, low first), then per atom
//     its distance to the previous one (the first atom's distance is from 0); a distance of 0xFFFF or more is the
//     escape unit 0xFFFF followed by the distance in two units. A dense task with few true atoms per state (a state
//     of 600 atoms among 200,000 has 3,100 dense words) needs about a twentieth of the dense size.
// Numeric words and bindings are always stored as they are.
//
// Readers: copy_words() and copy_row() decode into the caller's buffer, padded to the current stride(); view() hands
// out a dense row in place and decodes a compact one into the caller's scratch buffer, so threads reading the store
// at once each pass their own scratch; equals() compares a record with a state without decoding it. Rows pushed
// before a widening keep their own width: view() reports a row at the width it was pushed with (StateView equality
// and hashing ignore trailing zero words).

#include "tree_sink.hpp"

#include "mymyr/core/arena.hpp"
#include "mymyr/core/bitset.hpp"
#include "mymyr/state/state.hpp"
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

namespace mymyr::search::detail
{
class NodeStore
{
public:
    /// words: the initial fluent stride; max_words: the widest fluent row a push may bring (Task::max_words);
    /// max_arity: the largest action arity.
    NodeStore(u32 words, u32 max_words, u32 numeric_words, u32 max_arity)
        : m_W(std::max<u32>(1, words)), m_NN(numeric_words),
          m_rows(base_log(u64{std::max(m_W, max_words)} + numeric_words + binding_words(max_arity)))
    {
    }
    /// A store for the passes over `task`, rooted at a state of root_words fluent words.
    static NodeStore for_task(const Task& task, u32 root_words, u32 numeric_words = 0)
    {
        u32 arity = 0;
        for (const auto& schema : task.data().schemas)
            arity = std::max<u32>(arity, schema.arity());
        return NodeStore(std::max(task.words(), root_words), task.max_words(), numeric_words, arity);
    }

    [[nodiscard]] u32 size() const noexcept { return static_cast<u32>(m_nodes.size()); }
    /// The widest fluent row so far (at least the initial stride).
    [[nodiscard]] u32 stride() const noexcept { return m_W; }
    [[nodiscard]] u32 numeric_words() const noexcept { return m_NN; }
    /// The fluent words node id was pushed with.
    [[nodiscard]] u32 width(u32 id) const noexcept { return m_nodes[id].n; }
    /// Whether node id's fluent part is stored compact (see the file comment).
    [[nodiscard]] bool compact(u32 id) const noexcept { return (m_nodes[id].flags & k_compact) != 0; }

    /// The state of node id, at the width it was pushed with: a dense row in place, a compact one decoded into
    /// `scratch` (valid until scratch changes).
    [[nodiscard]] StateView view(u32 id, std::vector<u64>& scratch) const
    {
        const Node& x = m_nodes[id];
        const u64* r = m_rows.ptr(x.at);
        const u64* f = r + fluent_offset(x);
        if (x.flags & k_compact)
        {
            scratch.assign(x.n, 0);
            decode(f, scratch.data());
            f = scratch.data();
        }
        return {f, x.n, m_NN ? r : nullptr, m_NN};
    }
    /// Whether node id holds state s (fluent words compared with missing words as zero, numeric words bitwise).
    [[nodiscard]] bool equals(u32 id, StateView s) const noexcept
    {
        const Node& x = m_nodes[id];
        const u64* r = m_rows.ptr(x.at);
        if (s.nnum != m_NN || !std::equal(r, r + m_NN, s.num))
            return false;
        const u64* f = r + fluent_offset(x);
        if (!(x.flags & k_compact))
            return bits::equal(f, x.n, s.w, s.nw);
        if (bits::count(s.w, s.nw) != count(f))
            return false;
        bool all = true;
        for_each_atom(f, [&](u32 a) { all = all && bits::test(s.w, s.nw, a); });
        return all;
    }
    /// out = the fluent words of node id, zero-padded to stride().
    void copy_words(u32 id, std::vector<u64>& out) const
    {
        const Node& x = m_nodes[id];
        out.assign(m_W, 0);
        fluent_into(x, m_rows.ptr(x.at), out.data());
    }
    /// out = [fluent words zero-padded to stride() | numeric words].
    void copy_row(u32 id, std::vector<u64>& out) const
    {
        const Node& x = m_nodes[id];
        const u64* r = m_rows.ptr(x.at);
        out.assign(usize{m_W} + m_NN, 0);
        fluent_into(x, r, out.data());
        if (m_NN)
            std::memcpy(out.data() + m_W, r, usize{m_NN} * sizeof(u64));
    }

    [[nodiscard]] u32 parent(u32 id) const noexcept { return static_cast<u32>(m_nodes[id].parent); }
    [[nodiscard]] u32 depth(u32 id) const noexcept { return static_cast<u32>(m_nodes[id].depth); }
    [[nodiscard]] bool skip(u32 id) const noexcept { return (m_nodes[id].flags & k_skip) != 0; }
    void set_skip(u32 id, bool skip) noexcept
    {
        u8& f = m_nodes[id].flags;
        f = static_cast<u8>(skip ? f | k_skip : f & ~k_skip);
    }
    [[nodiscard]] bool closed(u32 id) const noexcept { return (m_nodes[id].flags & k_closed) != 0; }
    void close(u32 id) noexcept { m_nodes[id].flags |= k_closed; }

    /// Appends a node (parent ~0u for the root); num holds numeric_words() words.
    void push(const u64* w, u32 n, const u64* num, u32 parent, u32 schema, const ObjectId* binding, u32 arity, u32 depth,
              bool skip)
    {
        const u32 bw = binding_words(arity);
        const u32 cw = encode(w, n);  // 0: dense
        const u32 fw = cw ? cw : n;
        const u64 at = m_rows.alloc_contiguous(std::max<u64>(1, u64{m_NN} + bw + fw));
        u64* dst = m_rows.ptr(at);
        MYMYR_NOVECTOR
        for (u32 i = 0; i < m_NN; ++i)
            dst[i] = num[i];
        if (bw)
        {
            dst[m_NN + bw - 1] = 0;
            std::memcpy(dst + m_NN, binding, usize{arity} * sizeof(ObjectId));
        }
        u64* f = dst + m_NN + bw;
        if (cw)
        {
            f[cw - 1] = 0;
            std::memcpy(f, m_enc.data(), m_enc.size() * sizeof(u16));
        }
        else
        {
            MYMYR_NOVECTOR
            for (u32 i = 0; i < n; ++i)
                f[i] = w[i];
        }
        u8 flags = skip ? k_skip : 0;
        if (cw)
            flags |= k_compact;
        m_nodes.push_back(Node{at, static_cast<i32>(parent), static_cast<i32>(schema), static_cast<i32>(depth), n,
                               static_cast<u16>(arity), flags});
        m_W = std::max(m_W, n);
    }
    void push(const u64* w, u32 n, u32 parent, u32 schema, const ObjectId* binding, u32 arity, u32 depth, bool skip)
    {
        push(w, n, nullptr, parent, schema, binding, arity, depth, skip);
    }

    /// The action that generated node id (not the root).
    [[nodiscard]] Action action(u32 id) const
    {
        const Node& x = m_nodes[id];
        std::vector<ObjectId> b(x.arity);
        if (x.arity)
            std::memcpy(static_cast<void*>(b.data()), m_rows.ptr(x.at) + m_NN, usize{x.arity} * sizeof(ObjectId));
        return Action(SchemaId{static_cast<u32>(x.schema)}, std::move(b));
    }
    [[nodiscard]] std::vector<Action> plan(u32 id) const
    {
        std::vector<Action> out;
        for (u32 v = id; m_nodes[v].parent != -1; v = parent(v))
            out.push_back(action(v));
        std::reverse(out.begin(), out.end());
        return out;
    }

    /// Bytes the store holds: the records and the node table up to their ends. Arena segments are allocated ahead
    /// (each as large as all before it) but their pages are only touched as records fill them, so the untouched rest
    /// of the last segment is not counted.
    [[nodiscard]] u64 bytes() const noexcept { return m_rows.size() * sizeof(u64) + m_nodes.size() * sizeof(Node); }

    /// Hands the tree to the recorder, flattened to [stride() words | numeric words] rows.
    void release(TreeSink& sink) const
    {
        const usize N = size(), R = usize{m_W} + m_NN;
        std::vector<u64> rows(N * R, 0), boff(N);
        std::vector<i32> parent(N), depth(N), schema(N);
        std::vector<ObjectId> binding;
        for (usize i = 0; i < N; ++i)
        {
            const Node& x = m_nodes[i];
            const u64* r = m_rows.ptr(x.at);
            fluent_into(x, r, rows.data() + i * R);
            if (m_NN)
                std::memcpy(rows.data() + i * R + m_W, r, usize{m_NN} * sizeof(u64));
            parent[i] = x.parent;
            depth[i] = x.depth;
            schema[i] = x.schema;
            boff[i] = binding.size();
            binding.resize(binding.size() + x.arity);
            if (x.arity)
                std::memcpy(static_cast<void*>(binding.data() + boff[i]), r + m_NN, usize{x.arity} * sizeof(ObjectId));
        }
        sink.nodes(std::move(rows), m_W, std::move(parent), std::move(depth), std::move(schema), boff, binding);
    }

private:
    static constexpr u8 k_skip = 1, k_closed = 2, k_compact = 4;
    static constexpr u32 k_escape = 0xFFFF;

    struct Node
    {
        u64 at;  // the record's first word in m_rows
        i32 parent, schema, depth;
        u32 n;  // fluent words as pushed
        u16 arity;
        u8 flags;
    };

    static u32 binding_words(u32 arity) noexcept { return static_cast<u32>((usize{arity} * sizeof(ObjectId) + 7) / 8); }
    /// A base segment of at least twice the widest record, and at least 2^16 words.
    static u32 base_log(u64 max_record) noexcept { return std::max<u32>(16, static_cast<u32>(std::bit_width(max_record)) + 1); }
    [[nodiscard]] u32 fluent_offset(const Node& x) const noexcept { return m_NN + binding_words(x.arity); }

    /// The u16 unit i of a compact fluent part.
    static u32 unit(const u64* f, usize i) noexcept
    {
        u16 v;
        std::memcpy(&v, reinterpret_cast<const unsigned char*>(f) + i * sizeof(u16), sizeof(u16));
        return v;
    }
    static u32 count(const u64* f) noexcept { return unit(f, 0) | (unit(f, 1) << 16); }
    /// Calls fn(atom) for the atoms of a compact fluent part, in increasing order.
    template<class Fn>
    static void for_each_atom(const u64* f, Fn&& fn)
    {
        const u32 k = count(f);
        usize i = 2;
        u32 a = 0;
        for (u32 j = 0; j < k; ++j)
        {
            u32 d = unit(f, i++);
            if (d == k_escape)
            {
                d = unit(f, i) | (unit(f, i + 1) << 16);
                i += 2;
            }
            a += d;
            fn(a);
        }
    }
    /// Sets the atoms of a compact fluent part in out (zeroed, wide enough).
    static void decode(const u64* f, u64* out) noexcept
    {
        for_each_atom(f, [out](u32 a) { out[a >> 6] |= u64{1} << (a & 63); });
    }
    /// Writes node x's fluent words (record r) into out, which is zeroed and at least x.n words wide.
    void fluent_into(const Node& x, const u64* r, u64* out) const noexcept
    {
        const u64* f = r + fluent_offset(x);
        if (x.flags & k_compact)
            decode(f, out);
        else
            std::memcpy(out, f, usize{x.n} * sizeof(u64));
    }
    /// The compact form of w[0, n) into m_enc; returns its words, or 0 when it is not smaller than the n dense words.
    u32 encode(const u64* w, u32 n)
    {
        if (n < 2)
            return 0;
        const usize limit = usize{n - 1} * 4;  // units that fit in fewer words than the dense form
        m_enc.resize(2);
        u32 prev = 0, k = 0;
        for (u32 i = 0; i < n; ++i)
            for (u64 x = w[i]; x; x &= x - 1)
            {
                const u32 a = i * 64 + static_cast<u32>(std::countr_zero(x));
                const u32 d = a - prev;
                prev = a;
                ++k;
                if (d < k_escape)
                    m_enc.push_back(static_cast<u16>(d));
                else
                {
                    m_enc.push_back(static_cast<u16>(k_escape));
                    m_enc.push_back(static_cast<u16>(d & 0xFFFF));
                    m_enc.push_back(static_cast<u16>(d >> 16));
                }
                if (m_enc.size() > limit)
                    return 0;
            }
        m_enc[0] = static_cast<u16>(k & 0xFFFF);
        m_enc[1] = static_cast<u16>(k >> 16);
        return static_cast<u32>((m_enc.size() + 3) / 4);
    }

    u32 m_W;
    u32 m_NN;
    SegmentedArena<u64> m_rows;
    SegmentedArena<Node> m_nodes{12};
    std::vector<u16> m_enc;  // push()'s scratch
};

/// Stores of at least this many bytes are freed off the caller's thread by dispose().
inline constexpr u64 k_background_free_bytes = u64{256} << 20;

/// The one background free a process runs at a time (dispose()).
class BackgroundFree
{
public:
    /// Claims the slot; false while another background free holds it.
    [[nodiscard]] static bool try_begin() noexcept
    {
        bool expected = false;
        return flag().compare_exchange_strong(expected, true, std::memory_order_acq_rel);
    }
    /// Releases the slot.
    static void end() noexcept { flag().store(false, std::memory_order_release); }
    /// Whether a background free is running.
    [[nodiscard]] static bool busy() noexcept { return flag().load(std::memory_order_acquire); }

private:
    static std::atomic<bool>& flag() noexcept
    {
        static std::atomic<bool> f{false};
        return f;
    }
};

/// Drops `store`. Returning a large tree's pages to the system (and, past a memory limit, its swap slots) takes
/// seconds per tens of GB after the search has already stopped, so a store of at least `background_from` bytes is
/// freed on a detached thread and the caller returns at once. At most one such free runs per process: a store that
/// finds one in flight (or for which no thread could be started) is freed here, on the caller's thread, before
/// dispose() returns, so back-to-back searches never stack the memory of several trees on top of a running search.
/// A smaller store stays with the caller and is freed when it goes out of scope. Returns whether the store went to a
/// background thread.
inline bool dispose(NodeStore&& store, u64 background_from = k_background_free_bytes) noexcept
{
    if (store.bytes() < background_from)
        return false;
    if (BackgroundFree::try_begin())
    {
        NodeStore* owned = nullptr;
        try
        {
            owned = new NodeStore(std::move(store));
            std::thread(
                [owned]
                {
                    delete owned;
                    BackgroundFree::end();
                })
                .detach();
            return true;
        }
        catch (...)
        {
            delete owned;
            BackgroundFree::end();
            return false;
        }
    }
    NodeStore dropped(std::move(store));  // freed here, as this scope ends
    return false;
}
}  // namespace mymyr::search::detail
