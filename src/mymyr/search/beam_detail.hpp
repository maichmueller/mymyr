#pragma once
// The parallel layer step of a beam search (search/layer_ordering.hpp, "Threads"), shared by search::iw (iw.cpp),
// search::brfs (brfs.cpp) and the engine of the IW family variants (novelty_brfs.hpp).
//
// A layer's states are expanded in two phases: the members of a Team generate the successors of the states, each
// state by one member, into that member's Candidates (with whatever the engine computes from a successor alone: the
// read-only novelty test, the score); then the calling thread walks the states in layer order and replays the
// engine's serial step over the recorded transitions. Which member expands which state depends on the timing, but
// every state's record is the same, so the result does not.

#include "mymyr/core/team.hpp"
#include "mymyr/core/threads.hpp"
#include "mymyr/core/types.hpp"
#include "mymyr/search/control.hpp"
#include "mymyr/successor/action.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <span>
#include <thread>
#include <vector>

namespace mymyr::search::detail
{
/// The transitions one member recorded, as structure of arrays: per transition its index among its state's
/// transitions (seq), schema, binding, added atoms (true in the successor, false in the state; each once), the
/// delta's add and delete slots when the engine needs them, the successor's words (trimmed) and numeric words, and
/// two engine-defined values. On cache lines of its own: each member of a layer step appends to its Candidates.
class alignas(64) Candidates
{
public:
    void clear()
    {
        m_seq.clear();
        m_schema.clear();
        m_value.clear();
        m_flag.clear();
        m_boff.clear();
        m_binding.clear();
        m_aoff.clear();
        m_add.clear();
        m_doff.clear();
        m_dadd.clear();
        m_ddel.clear();
        m_woff.clear();
        m_words.clear();
        m_num.clear();
        m_boff.push_back(0);
        m_aoff.push_back(0);
        m_doff.push_back(0);
        m_doff.push_back(0);
        m_woff.push_back(0);
    }
    [[nodiscard]] u32 size() const noexcept { return static_cast<u32>(m_seq.size()); }
    /// Bytes the buffers hold: their capacities, which clear() keeps for the next layer step.
    [[nodiscard]] u64 bytes() const noexcept
    {
        return (m_seq.capacity() + m_schema.capacity() + m_value.capacity() + m_add.capacity()) * sizeof(u32) +
               m_flag.capacity() + (m_boff.capacity() + m_aoff.capacity() + m_doff.capacity() + m_woff.capacity()) * sizeof(u64) +
               m_binding.capacity() * sizeof(ObjectId) + (m_dadd.capacity() + m_ddel.capacity()) * sizeof(SlotId) +
               (m_words.capacity() + m_num.capacity()) * sizeof(u64);
    }

    /// Records a transition; returns its index. `words` may be null (nn = 0) when the engine needs no successor.
    u32 push(u32 seq, u32 schema, const ObjectId* binding, u32 arity, std::span<const u32> add, const Delta* delta,
             const u64* words, u32 nn, const u64* num, u32 nnum, u32 value = 0, u8 flag = 0)
    {
        m_seq.push_back(seq);
        m_schema.push_back(schema);
        m_value.push_back(value);
        m_flag.push_back(flag);
        m_binding.insert(m_binding.end(), binding, binding + arity);
        m_boff.push_back(m_binding.size());
        m_add.insert(m_add.end(), add.begin(), add.end());
        m_aoff.push_back(m_add.size());
        if (delta)
        {
            m_dadd.insert(m_dadd.end(), delta->add.begin(), delta->add.end());
            m_ddel.insert(m_ddel.end(), delta->del.begin(), delta->del.end());
        }
        m_doff.push_back(m_dadd.size());
        m_doff.push_back(m_ddel.size());
        m_words.insert(m_words.end(), words, words + nn);
        m_woff.push_back(m_words.size());
        if (nnum)
            m_num.insert(m_num.end(), num, num + nnum);
        return size() - 1;
    }

    [[nodiscard]] u32 seq(u32 i) const noexcept { return m_seq[i]; }
    [[nodiscard]] u32 schema(u32 i) const noexcept { return m_schema[i]; }
    [[nodiscard]] u32 value(u32 i) const noexcept { return m_value[i]; }
    void set_value(u32 i, u32 v) noexcept { m_value[i] = v; }
    [[nodiscard]] u8 flag(u32 i) const noexcept { return m_flag[i]; }
    [[nodiscard]] const ObjectId* binding(u32 i) const noexcept { return m_binding.data() + m_boff[i]; }
    [[nodiscard]] std::span<const u32> add(u32 i) const noexcept { return {m_add.data() + m_aoff[i], m_aoff[i + 1] - m_aoff[i]}; }
    /// The delta of transition i (its add and delete slots; numeric words as num()), when it was recorded.
    [[nodiscard]] Delta delta(u32 i, u32 nnum) const noexcept
    {
        const u64 a0 = m_doff[2 * i], d0 = m_doff[2 * i + 1], a1 = m_doff[2 * i + 2], d1 = m_doff[2 * i + 3];
        return {{m_dadd.data() + a0, a1 - a0}, {m_ddel.data() + d0, d1 - d0}, num(i, nnum), nnum, {}, {}};
    }
    [[nodiscard]] const u64* words(u32 i) const noexcept { return m_words.data() + m_woff[i]; }
    [[nodiscard]] u32 nwords(u32 i) const noexcept { return static_cast<u32>(m_woff[i + 1] - m_woff[i]); }
    /// The numeric words of transition i (nnum per transition, in push order).
    [[nodiscard]] const u64* num(u32 i, u32 nnum) const noexcept { return nnum ? m_num.data() + static_cast<usize>(i) * nnum : nullptr; }

private:
    std::vector<u32> m_seq, m_schema, m_value;
    std::vector<u8> m_flag;
    std::vector<u64> m_boff, m_aoff, m_doff, m_woff;
    std::vector<ObjectId> m_binding;
    std::vector<u32> m_add;
    std::vector<SlotId> m_dadd, m_ddel;  // m_doff: (add, delete) offsets per transition
    std::vector<u64> m_words, m_num;
};

/// What one member recorded for one state of the layer.
struct Expansion
{
    u32 member = 0;       // whose Candidates hold its transitions
    u32 first = 0;        // its transitions: [first, first + count) of that member's Candidates
    u32 count = 0;
    u32 transitions = 0;  // all transitions generated (recorded or not)
    u8 goal = 0;          // the goal test, when the engine runs it in parallel
    u8 expanded = 0;      // 1: the successors were generated
    u8 interrupted = 0;   // 1: the deadline, the token or the memory budget stopped the generation (incomplete)
};

/// The members of a parallel layer step: a Team and each member's successor generator (its own workspace; member 0
/// is the calling thread) and Candidates.
///
/// The memory budget (Budget::max_bytes) while the members fill their Candidates: budget() sets what the search holds
/// besides them for the next for_each calls, and a member asks out_of_memory() where it checks the deadline
/// (check_due()), adding what its own Candidates grew by since it last asked to a total the members share. A member
/// so sees every member's Candidates as of that member's last check: at most k_check_transitions transitions per
/// member are buffered between two checks, as in the serial passes.
class BeamTeam
{
public:
    BeamTeam(const Task& task, u32 threads)
        : m_team(threads), m_leases(m_team.size()), m_succ(m_team.size()), m_cands(m_team.size()),
          m_members(m_team.size())
    {
        m_team.run(
            [&](u32 t)
            {
                m_leases[t] = task.workspace();
                m_succ[t] = &m_leases[t]->successors();
            });
    }

    [[nodiscard]] u32 size() const noexcept { return m_team.size(); }
    [[nodiscard]] Successors& succ(u32 t) noexcept { return *m_succ[t]; }
    [[nodiscard]] Candidates& candidates(u32 t) noexcept { return m_cands[t]; }
    [[nodiscard]] const Candidates& candidates(u32 t) const noexcept { return m_cands[t]; }
    /// Bytes the members' Candidates hold. Not while a for_each runs.
    [[nodiscard]] u64 bytes() const noexcept
    {
        u64 b = 0;
        for (const Candidates& c : m_cands)
            b += c.bytes();
        return b;
    }

    /// The memory budget of the next for_each calls: the search holds `others` bytes besides the members' Candidates,
    /// and stops at max_bytes (the largest u64: no budget).
    void budget(u64 others, u64 max_bytes) noexcept
    {
        m_others = others;
        m_max_bytes = max_bytes;
    }
    /// On member t, once per transition it generates: true every k_check_transitions transitions of the member
    /// (across the states it expands in a for_each), where the deadline, the token and the memory are checked.
    [[nodiscard]] bool check_due(u32 t) noexcept
    {
        Member& m = m_members[t];
        if (++m.transitions != k_check_transitions) [[likely]]
            return false;
        m.transitions = 0;
        return true;
    }
    /// On member t inside a for_each: whether the search holds max_bytes or more (budget()), with every member's
    /// Candidates as of that member's last call.
    [[nodiscard]] bool out_of_memory(u32 t) noexcept
    {
        if (m_max_bytes == std::numeric_limits<u64>::max())
            return false;
        Member& m = m_members[t];
        const u64 now = m_cands[t].bytes();  // capacities only grow
        m_filled.fetch_add(now - m.reported, std::memory_order_relaxed);
        m.reported = now;
        return m_others + m_filled.load(std::memory_order_relaxed) >= m_max_bytes;
    }

    /// Clears every member's Candidates, then calls f(t, i) for every i in [0, n) on the members (t: the member),
    /// handing out `grain` consecutive indices at a time. f may write only to what belongs to i or to member t.
    template<class F>
    void for_each(usize n, usize grain, F&& f)
    {
        u64 filled = 0;
        for (u32 t = 0; t < m_cands.size(); ++t)
        {
            m_cands[t].clear();
            m_members[t] = Member{.reported = m_cands[t].bytes(), .transitions = 0};
            filled += m_members[t].reported;
        }
        m_filled.store(filled, std::memory_order_relaxed);
        std::atomic<usize> next{0};
        m_team.run(
            [&](u32 t)
            {
                for (;;)
                {
                    const usize a = next.fetch_add(grain, std::memory_order_relaxed);
                    if (a >= n)
                        break;
                    const usize b = std::min(n, a + grain);
                    for (usize i = a; i < b; ++i)
                        f(t, i);
                }
            });
    }

    /// Calls f(t) on every member at once.
    template<class F>
    void run(F&& f)
    {
        m_team.run([&](u32 t) { f(t); });
    }

private:
    /// A member's own counters, on a cache line of its own.
    struct alignas(64) Member
    {
        u64 reported = 0;      // the bytes of its Candidates it last added to m_filled
        u32 transitions = 0;   // since its last check
    };

    Team m_team;
    std::vector<WorkspaceLease> m_leases;
    std::vector<Successors*> m_succ;
    std::vector<Candidates> m_cands;
    std::vector<Member> m_members;
    std::atomic<u64> m_filled{0};  // the members' Candidates, as they last reported them
    u64 m_others = 0;
    u64 m_max_bytes = std::numeric_limits<u64>::max();
};
}  // namespace mymyr::search::detail
