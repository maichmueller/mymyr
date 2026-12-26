#pragma once
// Internal: pieces shared by the grounded relaxation heuristics (heuristics.cpp, h2.cpp): saturating costs, the
// monotone priority queue of the explorations and the mapping of a state to the propositions of a RelaxedTask.

#include "mymyr/core/bitset.hpp"
#include "mymyr/heuristics/grounded.hpp"
#include "mymyr/heuristics/heuristic.hpp"
#include "mymyr/heuristics/relaxed_task.hpp"
#include "mymyr/search/control.hpp"
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <bit>
#include <functional>
#include <tuple>
#include <utility>
#include <vector>

namespace mymyr::heuristics::detail
{
inline constexpr u32 k_inf = ~u32{0};
inline constexpr u32 k_none = ~u32{0};

[[nodiscard]] inline u32 sat_add(u32 a, u32 b) noexcept
{
    const u64 s = static_cast<u64>(a) + b;
    return s >= k_inf ? k_inf - 1 : static_cast<u32>(s);
}
/// The heuristic value of an integer cost h (k_inf: a dead end) in units of 1 / scale.
[[nodiscard]] inline Value to_value(u64 h, f64 scale = 1) noexcept
{
    return h >= k_inf ? k_dead_end : scale == 1 ? static_cast<Value>(h) : static_cast<Value>(h) / scale;
}

/// The bytes of the elements of some vectors.
template<class... T>
[[nodiscard]] u64 bytes_of(const std::vector<T>&... v) noexcept
{
    return (u64{0} + ... + (u64{v.size()} * sizeof(T)));
}

/// Monotone priority queue of the relaxed exploration: buckets for small keys, a binary heap beyond.
class RelaxedQueue
{
public:
    static constexpr u32 k_buckets = 1024;

    RelaxedQueue() : m_b(k_buckets) {}
    /// The bytes of the empty queue.
    [[nodiscard]] u64 bytes() const noexcept { return bytes_of(m_b); }
    void clear()
    {
        if (m_size)
            for (u32 i = m_cur; i <= m_top; ++i)
                m_b[i].clear();
        m_cur = 0;
        m_top = 0;
        m_size = 0;
        m_heap.clear();
    }
    void push(u32 key, u32 x)
    {
        if (key < k_buckets)
        {
            m_b[key].push_back(x);
            m_top = std::max(m_top, key);
            m_cur = std::min(m_cur, key);
            ++m_size;
        }
        else
        {
            m_heap.push_back((static_cast<u64>(key) << 32) | x);
            std::push_heap(m_heap.begin(), m_heap.end(), std::greater<u64>());
        }
    }
    bool pop(u32& key, u32& x)
    {
        if (m_size)
        {
            while (m_b[m_cur].empty())
                ++m_cur;
            x = m_b[m_cur].back();
            m_b[m_cur].pop_back();
            key = m_cur;
            --m_size;
            return true;
        }
        if (m_heap.empty())
            return false;
        std::pop_heap(m_heap.begin(), m_heap.end(), std::greater<u64>());
        key = static_cast<u32>(m_heap.back() >> 32);
        x = static_cast<u32>(m_heap.back());
        m_heap.pop_back();
        return true;
    }

private:
    std::vector<std::vector<u32>> m_b;
    u32 m_cur = 0, m_top = 0;
    u64 m_size = 0;
    std::vector<u64> m_heap;
};

/// Monotone priority queue of the exploration that ranks propositions by (cost, level): a bucket for each small cost,
/// and a binary heap of (cost, level, proposition) beyond. A bucket is a plain stack while its entries share one level
/// (all of them, for uniform costs). When the exploration reaches a bucket with several levels, its entries move to one
/// list per level, which the exploration then empties in ascending level: no entry of the cost being settled has a level
/// below the one just popped.
class LeveledQueue
{
public:
    static constexpr u32 k_buckets = RelaxedQueue::k_buckets;

    LeveledQueue() : m_b(k_buckets), m_level(k_buckets, 0), m_mixed(k_buckets, 0) {}
    /// The bytes of the empty queue.
    [[nodiscard]] u64 bytes() const noexcept { return bytes_of(m_b, m_level, m_mixed); }
    void clear()
    {
        if (m_size)
            for (u32 i = m_cur; i <= m_top; ++i)
                m_b[i].clear();
        if (m_leveled)
            for (u32 l = m_lcur; l <= m_ltop; ++l)
                m_lists[l].clear();
        m_leveled = false;
        m_cur = 0;
        m_top = 0;
        m_size = 0;
        m_heap.clear();
    }
    void push(u32 cost, u32 level, u32 x)
    {
        if (cost >= k_buckets)
        {
            m_heap.push_back({cost, level, x});
            std::push_heap(m_heap.begin(), m_heap.end(), std::greater<Entry>());
            return;
        }
        ++m_size;
        if (m_leveled && cost == m_cur)
        {
            // above the level being popped: m_lcur stays
            if (level >= m_lists.size()) [[unlikely]]
                m_lists.resize(level + 1);
            m_lists[level].push_back(x);
            m_ltop = std::max(m_ltop, level);
            ++m_lcount;
            return;
        }
        auto& b = m_b[cost];
        if (b.empty())
        {
            m_level[cost] = level;
            m_mixed[cost] = 0;
        }
        else if (level != m_level[cost])
            m_mixed[cost] = 1;
        b.push_back((static_cast<u64>(level) << 32) | x);
        m_top = std::max(m_top, cost);
        m_cur = std::min(m_cur, cost);
    }
    bool pop(u32& cost, u32& level, u32& x)
    {
        if (m_size)
        {
            if (m_leveled && m_lcount == 0)
                m_leveled = false;
            if (!m_leveled)
            {
                while (m_b[m_cur].empty())
                    ++m_cur;
                auto& b = m_b[m_cur];
                if (m_mixed[m_cur]) [[unlikely]]
                {
                    begin_levels(b);
                    b.clear();
                }
                else
                {
                    level = static_cast<u32>(b.back() >> 32);
                    x = static_cast<u32>(b.back());
                    b.pop_back();
                    cost = m_cur;
                    --m_size;
                    return true;
                }
            }
            while (m_lists[m_lcur].empty())
                ++m_lcur;
            auto& list = m_lists[m_lcur];
            level = m_lcur;
            x = list.back();
            list.pop_back();
            cost = m_cur;
            --m_size;
            --m_lcount;
            return true;
        }
        if (m_heap.empty())
            return false;
        std::pop_heap(m_heap.begin(), m_heap.end(), std::greater<Entry>());
        cost = m_heap.back().cost;
        level = m_heap.back().level;
        x = m_heap.back().x;
        m_heap.pop_back();
        return true;
    }

private:
    struct Entry
    {
        u32 cost, level, x;
        friend bool operator>(const Entry& a, const Entry& b) noexcept
        {
            return std::tie(a.cost, a.level, a.x) > std::tie(b.cost, b.level, b.x);
        }
    };

    void add_to_list(u32 level, u32 x)
    {
        if (level >= m_lists.size())
            m_lists.resize(level + 1);
        m_lists[level].push_back(x);
        m_lcur = std::min(m_lcur, level);
        m_ltop = std::max(m_ltop, level);
        ++m_lcount;
    }
    void begin_levels(const std::vector<u64>& b)
    {
        m_leveled = true;
        m_lcur = ~u32{0};
        m_ltop = 0;
        m_lcount = 0;
        for (u64 e : b)
            add_to_list(static_cast<u32>(e >> 32), static_cast<u32>(e));
    }

    std::vector<std::vector<u64>> m_b;
    std::vector<u32> m_level;  // the level of a plain bucket
    std::vector<u8> m_mixed;   // the bucket has several levels
    u32 m_cur = 0, m_top = 0;
    u64 m_size = 0;
    std::vector<Entry> m_heap;
    // the bucket of cost m_cur, by level
    std::vector<std::vector<u32>> m_lists;
    u32 m_lcur = 0, m_ltop = 0;
    u64 m_lcount = 0;
    bool m_leveled = false;
};

/// The propositions of a state: its fluent atoms' "true" propositions (pos) and the "false" propositions of those of
/// its atoms that have one (neg: these do not hold), in ascending canonical id of the atoms, so that the exploration's
/// ties (and the heuristic values they decide) do not depend on the slot numbering. Caches the slot -> proposition
/// mapping.
class StateProps
{
public:
    std::vector<u32> pos, neg;

    /// False if an atom of `s` lies outside the grounded relaxation.
    bool convert(const Task& task, const RelaxedTask& R, StateView s)
    {
        const AtomIndex& A = task.atoms();
        pos.clear();
        neg.clear();
        bool ok = true;
        const auto visit = [&](u64 slot)
        {
            if (!ok)
                return;
            if (slot >= m_slot_pos.size())
            {
                m_slot_pos.resize(slot + 1, k_unknown);
                m_slot_neg.resize(slot + 1, k_unknown);
            }
            if (m_slot_pos[slot] == k_unknown)
            {
                const auto [pp, np] = R.fluent_props(A.canonical(AtomKind::Fluent, static_cast<u32>(slot)));
                m_slot_pos[slot] = pp;
                m_slot_neg[slot] = np;
            }
            const u32 p = m_slot_pos[slot];
            if (p == k_none)
            {
                ok = false;
                return;
            }
            pos.push_back(p);
            if (m_slot_neg[slot] != k_none)
                neg.push_back(m_slot_neg[slot]);
        };
        // fixed slots ascend with the canonical id; lazy ones follow the order in which searches met the atoms
        if (A.frozen())
            bits::for_each(s.w, s.nw, visit);
        else
        {
            m_order.clear();
            bits::for_each(s.w, s.nw, [&](u64 slot) { m_order.push_back({A.canonical(AtomKind::Fluent, static_cast<u32>(slot)), slot}); });
            std::sort(m_order.begin(), m_order.end());
            for (const auto& [c, slot] : m_order)
                visit(slot);
        }
        return ok;
    }

private:
    static constexpr u32 k_unknown = ~u32{0} - 1;
    std::vector<u32> m_slot_pos, m_slot_neg;
    std::vector<std::pair<CanonicalAtom, u64>> m_order;  // lazy slots: (canonical id, slot) of the state's atoms
};
/// The "true" propositions of the positive derived atoms of an atom goal, appended to out; negated derived atoms are
/// left out, as in the task's goal (RelaxedTask::goal). False when one is outside R (it is never reachable).
inline bool derived_goal_props(const RelaxedTask& R, const search::GoalSpec::AtomGoal& g, std::vector<u32>& out)
{
    bool reachable = true;
    for (CanonicalAtom c : g.derived_positive)
    {
        const u32 pp = R.fluent_props(c).first;
        if (pp == RelaxedTask::k_none)
            reachable = false;
        else
            out.push_back(pp);
    }
    return reachable;
}

/// The propositions of a goal given as slot masks (SlotGoal) into out. `dead` is set when a positive atom is outside
/// the relaxation (never reachable). A negative literal that holds in `s` needs its atom's "false" proposition; false
/// when there is none (the goal lies outside the grounding). A negative literal that does not hold is skipped, or with
/// `pairs` (h2, which values pairs with it) given its proposition where there is one.
inline bool slot_goal_props(const Task& task, const RelaxedTask& R, StateView s, const SlotGoal& goal, bool pairs,
                            std::vector<u32>& out, bool& dead)
{
    const AtomIndex& A = task.atoms();
    dead = false;
    for (u32 w = 0; w < goal.words; ++w)
        for (u64 bits = goal.pos[w]; bits; bits &= bits - 1)
        {
            const u32 slot = w * 64 + static_cast<u32>(std::countr_zero(bits));
            const u32 pp = R.fluent_props(A.canonical(AtomKind::Fluent, slot)).first;
            if (pp == RelaxedTask::k_none)
                dead = true;
            else
                out.push_back(pp);
        }
    for (u32 w = 0; w < goal.words; ++w)
        for (u64 bits = goal.neg[w]; bits; bits &= bits - 1)
        {
            const u32 slot = w * 64 + static_cast<u32>(std::countr_zero(bits));
            const bool holds = s.contains(SlotId{slot});
            if (!holds && !pairs)
                continue;
            const u32 np = R.fluent_props(A.canonical(AtomKind::Fluent, slot)).second;
            if (np != RelaxedTask::k_none)
                out.push_back(np);
            else if (holds)
                return false;
        }
    return true;
}
}  // namespace mymyr::heuristics::detail
