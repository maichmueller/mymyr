#pragma once

// The levels 2 and 3 of the Weisfeiler-Leman hierarchy (wl.hpp, which has the formulas): the bodies that the host loops
// and a device kernel run for one graph. They are templates over the level, the index type, the lanes that share the
// graph, the memory operations of those lanes and the fold of the folklore variant, allocate nothing and throw nothing.
//
// A graph of n entities has N = n^k k-tuples, numbered row by row. A body takes the graph up in three parts: its cells
// (list_cells), the numbers 0 to n - 1 of its entities that are there with their first colours (number_entities), and a
// TupleScratch.
//
// Whether a round gave a graph more colours is decided class by class: every k-tuple knows one member of its class, and
// a class whose members all have the member's new colour did not split. Only the k-tuples of the split classes go
// through a table.

#include "mymyr/encoding/detail/lanes.hpp"
#include "mymyr/encoding/wl.hpp"

#include <type_traits>

namespace mymyr::encoding::wl
{
/// The number of an entity that is not there.
inline constexpr u32 k_no_entity = ~u32{0};

/// Numbers the entities of a graph that are there, those e of [0, range) with a colour raw[e] != 0, in order:
/// number[e], k_no_entity for the others, and label[number[e]] = color(raw[e]). Returns their count on every lane. It
/// ends with a sync(), so that the lanes may read the arrays.
template<class Group, class Color>
MYMYR_HD u32 number_entities(const Group& grp, u32 range, const u64* raw, const Color& color, u32* number, u64* label)
{
    u32 n = 0;
    for (u32 base = 0; base < range; base += grp.size())
    {
        const u32 e = base + grp.lane();
        const bool there = e < range && raw[e] != 0;
        u32 more = 0;
        const u32 at = n + grp.exclusive_scan(there ? 1u : 0u, more);
        if (there)
            label[at] = color(raw[e]);
        if (e < range)
            number[e] = there ? at : k_no_entity;
        n += more;
    }
    grp.sync();
    return n;
}

/// A graph of a batch as the levels 2 and 3 read it.
template<class I>
struct TupleGraph
{
    u64 graph = 0;                  // of the batch
    const Cell<I>* cell = nullptr;  // [cells] what list_cells lists
    u32 cells = 0;
    u32 entities = 0;             // n
    const u32* number = nullptr;  // [the entities of the graph in the batch]
    const u64* label = nullptr;   // [n] refine_tuples: the labels; stable_tuples: the stable colours of level 1
};

/// The scratch of one graph with N k-tuples of the highest level that is run, which needs no clearing but `slot`, once
/// before its first use.
struct TupleScratch
{
    u64* color = nullptr;  // [N]
    u64* heard = nullptr;  // [N]
    u64* work = nullptr;   // [work_extent(k, variant, n)]
    // stable_tuples
    u32* member = nullptr;  // [N]
    u64* pairs = nullptr;   // [n * n] at level 3
    // Neighbors::Set, with t the largest_cell of the graph, or the graph's arguments, which are no fewer
    u64* message = nullptr;  // [t]
    u64* slot = nullptr;     // [slots], slots >= 2 * t: entries of earlier epochs are free
    u64 slots = 0;
    u32 epoch = 1;  // the first epoch that no entry of `slot` has; left at the first unused one, on every lane
};

[[nodiscard]] MYMYR_HD constexpr u64 tuples_of(u32 k, u64 n) { return k == 2 ? n * n : n * n * n; }
/// The tuples of the largest of the listed cells whose relation has places.
template<class I>
[[nodiscard]] MYMYR_HD u64 largest_cell(const RuleView& rule, const Cell<I>* cell, u32 cells)
{
    u64 largest = 0;
    for (u32 c = 0; c < cells; ++c)
        if (rule.arity[cell[c].relation] != 0 && cell[c].tuples > largest)
            largest = cell[c].tuples;
    return largest;
}
/// The words of TupleScratch::work for a graph of n entities and the steps up to level k: the table of 2 * N slots and
/// the sums of the oblivious variant behind it, or k copies of the colours for the folklore one.
[[nodiscard]] MYMYR_HD constexpr u64 work_extent(u32 k, Variant variant, u64 n)
{
    const u64 lines = k == 2 ? n : n * n, oblivious = 2 * lines * n + k * lines, folklore = k * lines * n;
    return variant == Variant::Folklore && folklore > oblivious ? folklore : oblivious;
}

/// `f(u, entry)` for this lane's share of the k-tuples of n entities: u the number of the k-tuple, entry its entities.
template<u32 K, class Group, class F>
MYMYR_HD void each_k_tuple(const Group& grp, u32 n, const F& f)
{
    if constexpr (std::is_same_v<Group, detail::SoloGroup>)
    {
        u32 entry[3] = {};
        u64 u = 0;
        for (entry[0] = 0; entry[0] < n; ++entry[0])
            for (entry[1] = 0; entry[1] < n; ++entry[1])
                if constexpr (K == 2)
                    f(u++, entry);
                else
                    for (entry[2] = 0; entry[2] < n; ++entry[2])
                        f(u++, entry);
    }
    else
        for (u64 u = grp.lane(); u < tuples_of(K, n); u += grp.size())
        {
            const u32 at = static_cast<u32>(u), row = at / n;
            u32 entry[3] = {};
            if constexpr (K == 2)
            {
                entry[0] = row;
                entry[1] = at - row * n;
            }
            else
            {
                entry[0] = row / n;
                entry[1] = row - entry[0] * n;
                entry[2] = at - row * n;
            }
            f(u, entry);
        }
}

/// `f(u, place)` for the places of a tuple of `arity` entities at level K: u the number of the k-tuple that `entity(p)`
/// for its positions p make, and i(q) of the formulas.
template<u32 K, class Entity, class F>
MYMYR_HD void each_place(const Entity& entity, u32 arity, u64 n, const F& f)
{
    for (u32 p = 0; p < arity; ++p)
    {
        const u64 row = entity(p) * n;
        for (u32 q = 0; q < arity; ++q)
        {
            const u64 u = row + entity(q);
            if constexpr (K == 2)
                f(u, p << 8 | q);
            else
                for (u32 r = 0; r < arity; ++r)
                    f(u * n + entity(r), (p << 8 | q) << 8 | r);
        }
    }
}

/// The sum of term(w) for w in [0, n), each distinct one once, over the lanes that share the line: `equal(w, other)`
/// says whether two are one. Equal ones have equal terms. `slot` has 2 * n words.
template<class Line, class Memory, class Term, class Equal>
MYMYR_HD u64 sum_distinct(const Line& line, const Memory& memory, u32 n, u64* slot, const Term& term,
                          const Equal& equal)
{
    const u64 size = 2 * u64{n};
    for (u64 at = line.lane(); at < size; at += line.size())
        slot[at] = 0;
    line.sync();
    u64 sum = 0;
    for (u64 w = line.lane(); w < n; w += line.size())
    {
        const u64 x = term(static_cast<u32>(w)), entry = x << 32 | (w + 1);
        if (enter(
                memory, slot, size, slot_of(x, size), entry, [](u64 held) { return held == 0; },
                [&](u64 held) {
                    return ((held ^ entry) >> 32) == 0 && equal(static_cast<u32>(w), static_cast<u32>(held) - 1);
                }) == entry)
            sum += x;
    }
    line.sync();
    return line.sum(sum);
}

/// The fold of the folklore variant, line by line. A fold is what every lane of a graph calls as
///
///   fold.template add<K>(set, n, mixed, into)
///
/// with mixed[j * N + u] = mix(c(u) ^ Hj): it adds F(u) to into[u] for every k-tuple u. The lanes are in step before it
/// and synced after it. Here the k-tuples are shared out among `lines` groups `line` of lanes, this one the `first`.
template<class Line, class Memory>
struct LineFold
{
    const Line& line;
    const Memory& memory;
    u64 first = 0;
    u64 lines = 1;
    u64* slot = nullptr;  // [2 * n] of the group, for Neighbors::Set

    template<u32 K>
    MYMYR_HD void add(bool set, u32 n, const u64* mixed, u64* into) const
    {
        const u64 size = tuples_of(K, n), row = n;
        for (u64 u = first; u < size; u += lines)
        {
            const u64 last = u % row, above = u / row;
            // what stands for w in the j-th colour: at + w * by
            u64 at[3] = {}, by[3] = {};
            if constexpr (K == 2)
            {
                at[0] = above * row, by[0] = 1;
                at[1] = size + last, by[1] = row;
            }
            else
            {
                const u64 mid = above % row, top = above / row;
                at[0] = mid * row + last, by[0] = row * row;
                at[1] = size + top * row * row + last, by[1] = row;
                at[2] = 2 * size + above * row, by[2] = 1;
            }
            const auto term = [&](u32 w)
            {
                if constexpr (K == 2)
                    return mixed[at[0] + w * by[0]] * mixed[at[1] + w * by[1]];
                else
                    return hash::mix64(mixed[at[0] + w * by[0]] + mixed[at[1] + w * by[1]] + mixed[at[2] + w * by[2]]);
            };
            u64 sum = 0;
            if (set)
                sum = sum_distinct(line, memory, n, slot, term,
                                   [&](u32 w, u32 other)
                                   {
                                       bool same = true;
                                       for (u32 j = 0; j < K; ++j)
                                           same = same && mixed[at[j] + w * by[j]] == mixed[at[j] + other * by[j]];
                                       return same;
                                   });
            else
            {
                for (u64 w = line.lane(); w < n; w += line.size())
                    sum += term(static_cast<u32>(w));
                sum = line.sum(sum);
            }
            if (line.lane() == 0)
                into[u] += sum;
        }
    }
};

/// The colours of level K of one graph, held in its scratch. Every lane of the group makes one and calls the same
/// functions in the same order.
template<u32 K, class I, class Group, class Memory, class Fold>
class TupleColors
{
    static_assert(K == 2 || K == 3);

public:
    MYMYR_HD TupleColors(const RuleView& rule, const BatchView<I>& batch, const TupleGraph<I>& graph, const Group& grp,
                         const Memory& memory, const Fold& fold, TupleScratch& scratch)
        : m_rule(rule), m_names(rule.levels[K - 2]), m_batch(batch), m_graph(graph), m_grp(grp), m_memory(memory),
          m_fold(fold), m_scratch(scratch), m_n(graph.entities), m_lines(K == 2 ? m_n : u64{m_n} * m_n),
          m_size(m_lines * m_n)
    {
    }

    /// The first colours from x[j] = labels[u_j].
    MYMYR_HD void start(const u64* labels) const
    {
        const u64* read = read_first(labels, m_n);
        each_k_tuple<K>(m_grp, m_n,
                        [&](u64 u, const u32* entry)
                        {
                            u64 sum = m_names.equal[equal_entries(entry)];
                            for (u32 j = 0; j < K; ++j)
                                sum += read[u64{j} * m_n + entry[j]];
                            m_scratch.color[u] = hash::mix64(sum);
                        });
        m_grp.sync();
    }

    /// The first colours of level 3 from x[j] = the colours of the pairs (1, 2), (1, 3) and (2, 3) of the entities.
    MYMYR_HD void start_pairs(const u64* pairs) const
        requires(K == 3)
    {
        const u64 n = m_n;
        const u64* read = read_first(pairs, m_lines);
        each_k_tuple<K>(m_grp, m_n,
                        [&](u64 u, const u32* entry)
                        {
                            m_scratch.color[u] = hash::mix64(m_names.equal[equal_entries(entry)] +
                                                             read[entry[0] * n + entry[1]] +
                                                             read[m_lines + entry[0] * n + entry[2]] +
                                                             read[2 * m_lines + entry[1] * n + entry[2]]);
                        });
        m_grp.sync();
    }

    /// Computes the colours of the graph's tuples over the present ones. With `send` the k-tuples are sent their
    /// messages; with `all` every tuple of this lane is reported, `report(cell, i, color)` for the i-th of its cell.
    template<class Report>
    MYMYR_HD void tuples(bool send, bool all, const Report& report) const
    {
        const u32 lanes = m_grp.size();
        u32 skew = m_grp.lane();
        for (u32 c = 0; c < m_graph.cells; ++c)
        {
            const Cell<I> cell = m_graph.cell[c];
            const u32 arity = m_rule.arity[cell.relation];
            if (arity != 0 || all)
            {
                const CellArgs<I> of(m_rule, m_batch, m_batch.first_entity(m_graph.graph), cell);
                const bool defer = send && m_rule.set && can_repeat(m_rule, cell);
                for (u32 i = skew; i < cell.tuples; i += lanes)
                {
                    const auto entity = entities_of(of, arity, i);
                    u64 sum = tuple_salt(m_rule, m_batch, m_graph.graph, cell, i) + m_names.level;
                    each_place<K>(entity, arity, m_n, [&](u64 u, u32 place)
                                  { sum += hash::mix64(m_scratch.color[u] ^ read_name(place)); });
                    const u64 color = hash::mix64(sum);
                    if (all)
                        report(cell, i, color);
                    if (defer)
                        m_scratch.message[i] = color;
                    else if (send)
                        each_place<K>(entity, arity, m_n, [&](u64 u, u32 place)
                                      { m_memory.add(m_scratch.heard[u], hash::mix64(color + send_name(place))); });
                }
                if (defer)
                    send_distinct(of, cell, skew);
            }
            skew = (skew + lanes - cell.tuples % lanes) % lanes;
        }
    }

    /// One round.
    MYMYR_HD void step(Variant variant) const
    {
        const u32 lanes = m_grp.size(), lane = m_grp.lane();
        u64 *color = m_scratch.color, *heard = m_scratch.heard;
        for (u64 u = lane; u < m_size; u += lanes)
            heard[u] = 0;
        m_grp.sync();
        tuples(true, false, [](const Cell<I>&, u32, u64) {});
        m_grp.sync();
        if (variant == Variant::Folklore)
        {
            u64* mixed = m_scratch.work;
            for (u32 j = 0; j < K; ++j)
                for (u64 u = lane; u < m_size; u += lanes)
                    mixed[j * m_size + u] = hash::mix64(color[u] ^ m_names.fold[j]);
            for (u64 u = lane; u < m_size; u += lanes)
                color[u] = hash::mix64(color[u] * k_carry + heard[u]) * k_carry;
            m_grp.sync();
            m_fold.template add<K>(m_rule.set, m_n, mixed, color);
            m_grp.sync();
            for (u64 u = lane; u < m_size; u += lanes)
                color[u] = hash::mix64(color[u]);
        }
        else
        {
            u64* sums = m_scratch.work + 2 * m_size;
            sum_lines(sums);
            each_k_tuple<K>(m_grp, m_n,
                            [&](u64 u, const u32* entry)
                            {
                                u64 sum = hash::mix64(color[u] * k_carry + heard[u]) * k_carry;
                                for (u32 j = 0; j < K; ++j)
                                    sum += sums[j * m_lines + line_of(j, entry)];
                                color[u] = hash::mix64(sum);
                            });
        }
        m_grp.sync();
    }

    /// The colour of the graph over the present colours, on every lane.
    [[nodiscard]] MYMYR_HD u64 graph() const
    {
        const u32 lanes = m_grp.size();
        u64 sum = 0;
        for (u64 u = m_grp.lane(); u < m_size; u += lanes)
            sum += hash::mix64(m_scratch.color[u] + m_rule.node);
        u32 skew = m_grp.lane();
        for (u32 c = 0; c < m_graph.cells; ++c)
        {
            const Cell<I> cell = m_graph.cell[c];
            if (m_rule.arity[cell.relation] != 0)
                continue;
            for (u32 i = skew; i < cell.tuples; i += lanes)
                sum += hash::mix64(hash::mix64(tuple_salt(m_rule, m_batch, m_graph.graph, cell, i)) + m_rule.tuple);
            skew = (skew + lanes - cell.tuples % lanes) % lanes;
        }
        return hash::mix64(m_names.graph + m_grp.sum(sum));
    }

    /// The classes of the colours that start(labels) made: two pairs are in one if their entries have equal labels and
    /// both or neither hold an entity twice. So a member of each is found from one for each label and another one.
    MYMYR_HD void classify(const u64* labels) const
        requires(K == 2)
    {
        const u32 lanes = m_grp.size(), lane = m_grp.lane();
        const u64 n = m_n, size = 2 * n;
        u64 *slots = m_scratch.work, *one = slots + size, *another = one + n;
        for (u64 at = lane; at < size + 2 * n; at += lanes)
            slots[at] = 0;
        m_grp.sync();
        for (u64 e = lane; e < n; e += lanes)
        {
            const u64 entry = labels[e] << 32 | (e + 1);
            const u64 held = enter(
                m_memory, slots, size, slot_of(labels[e], size), entry, [](u64 other) { return other == 0; },
                [&](u64 other)
                { return ((other ^ entry) >> 32) == 0 && labels[static_cast<u32>(other) - 1] == labels[e]; });
            one[e] = static_cast<u32>(held) - 1;
            if (one[e] != e)
                (void)m_memory.exchange(another[one[e]], 0, e + 1);
        }
        m_grp.sync();
        each_k_tuple<K>(m_grp, m_n,
                        [&](u64 u, const u32* entry)
                        {
                            const u64 a = one[entry[0]], b = one[entry[1]];
                            const u64 second = a != b || entry[0] == entry[1] ? b : another[a] - 1;
                            m_scratch.member[u] = static_cast<u32>(a * n + second);
                        });
        m_grp.sync();
    }
    /// The classes of any first colours.
    MYMYR_HD void classify() const
    {
        for (u64 u = m_grp.lane(); u < m_size; u += m_grp.size())
            m_scratch.member[u] = 0;
        m_grp.sync();
        (void)split();
    }

    /// Splits the classes by the present colours. Returns whether there are more of them now, on every lane.
    [[nodiscard]] MYMYR_HD bool split() const
    {
        constexpr u64 k_marked = ~u64{0};
        const u32 lanes = m_grp.size(), lane = m_grp.lane();
        const u64* color = m_scratch.color;
        u64 *found = m_scratch.heard, *slots = m_scratch.work;
        u32* member = m_scratch.member;
        u64 marked = 0;
        for (u64 u = lane; u < m_size; u += lanes)
        {
            const bool stays = color[u] == color[member[u]];
            found[u] = stays ? member[u] : k_marked;
            marked += stays ? 0 : 1;
        }
        marked = m_grp.sum(marked);
        if (marked == 0)
            return false;
        const u64 size = 2 * marked;
        for (u64 at = lane; at < size; at += lanes)
            slots[at] = 0;
        m_grp.sync();
        for (u64 u = lane; u < m_size; u += lanes)
        {
            if (found[u] != k_marked)
                continue;
            const u64 entry = color[u] << 32 | (u + 1);
            const u64 held = enter(
                m_memory, slots, size, slot_of(color[u], size), entry, [](u64 other) { return other == 0; },
                [&](u64 other)
                {
                    const u32 v = static_cast<u32>(other) - 1;
                    return ((other ^ entry) >> 32) == 0 && color[v] == color[u] && member[v] == member[u];
                });
            found[u] = static_cast<u32>(held) - 1;
        }
        m_grp.sync();
        for (u64 u = lane; u < m_size; u += lanes)
            member[u] = static_cast<u32>(found[u]);
        m_grp.sync();
        return true;
    }

    /// Whether the entities, that is the k-tuples (e, .., e), are all in classes of their own, on every lane. It takes
    /// the messages of the next round out of the scratch.
    [[nodiscard]] MYMYR_HD bool settled() const
    {
        const u32 lanes = m_grp.size(), lane = m_grp.lane();
        for (u64 u = lane; u < m_size; u += lanes)
            m_scratch.heard[u] = 0;
        m_grp.sync();
        u32 first = 0;
        for (u64 e = lane; e < m_n; e += lanes)
            first += m_memory.exchange(m_scratch.heard[m_scratch.member[diagonal(e)]], 0, 1) == 0 ? 1 : 0;
        m_grp.sync();
        return m_grp.sum(first) == m_n;
    }

    /// `report(e, color)` for the entities of this lane of the graph's `range` in the batch, by graph-local id; the
    /// colour 0 is that of an entity that is not there.
    template<class Report>
    MYMYR_HD void entities(u32 range, const Report& report) const
    {
        for (u32 e = m_grp.lane(); e < range; e += m_grp.size())
        {
            const u32 number = m_graph.number[e];
            report(e, number == k_no_entity ? 0 : m_scratch.color[diagonal(number)]);
        }
    }

    /// The colours of the pairs of a graph of colour S as x[j] of level 3, mix(S * k_carry + c).
    MYMYR_HD void pairs(u64 graph, u64* out) const
        requires(K == 2)
    {
        for (u64 u = m_grp.lane(); u < m_size; u += m_grp.size())
            out[u] = hash::mix64(graph * k_carry + m_scratch.color[u]);
        m_grp.sync();
    }

private:
    [[nodiscard]] static MYMYR_HD u32 equal_entries(const u32* entry)
    {
        const u32 first = entry[0] == entry[1] ? 1 : 0;
        if constexpr (K == 2)
            return first;
        else
            return first << 2 | (entry[0] == entry[2] ? 2u : 0u) | (entry[1] == entry[2] ? 1u : 0u);
    }
    /// x[j] as the first colours read it for j < K, count values each: in the part `work` of the scratch.
    [[nodiscard]] MYMYR_HD const u64* read_first(const u64* x, u64 count) const
    {
        u64* read = m_scratch.work;
        for (u32 j = 0; j < K; ++j)
        {
            const u64 name = hash::mix64((j + 1) * k_golden);
            for (u64 i = m_grp.lane(); i < count; i += m_grp.size())
                read[j * count + i] = hash::mix64(x[i] ^ name);
        }
        m_grp.sync();
        return read;
    }

    [[nodiscard]] static MYMYR_HD u64 read_name(u32 place) { return hash::mix64(k_golden * (place + k_places)); }
    [[nodiscard]] static MYMYR_HD u64 send_name(u32 place) { return hash::mix64(k_golden * (place + 2 * k_places)); }

    [[nodiscard]] MYMYR_HD u64 diagonal(u64 e) const
    {
        const u64 pair = e * m_n + e;
        return K == 2 ? pair : pair * m_n + e;
    }
    /// The line of a k-tuple in the direction j: the number of its other entries.
    [[nodiscard]] MYMYR_HD u64 line_of(u32 j, const u32* entry) const
    {
        if constexpr (K == 2)
            return entry[1 - j];
        else
            return u64{entry[j == 0 ? 1 : 0]} * m_n + entry[j == 2 ? 1 : 2];
    }

    /// The numbers of the entities of the i-th tuple of a cell, by position.
    [[nodiscard]] MYMYR_HD auto entities_of(const CellArgs<I>& of, u32 arity, u32 i) const
    {
        return [&of, number = m_graph.number, tuple = of.args + u64{i} * arity](u32 p) -> u64
        { return number[of.entity(tuple, p)]; };
    }

    /// Sends the tuple colours that tuples() left in `message`: a colour once to each k-tuple that holds it in a place.
    MYMYR_HD void send_distinct(const CellArgs<I>& of, const Cell<I>& cell, u32 skew) const
    {
        const u32 arity = m_rule.arity[cell.relation], lanes = m_grp.size();
        const bool distinct = (m_rule.flags[cell.relation] & k_relation_distinct) != 0;
        const u64* message = m_scratch.message;
        const u64 size = 2 * u64{cell.tuples};
        for (u32 p = 0; p < arity; ++p)
            for (u32 q = 0; q < arity; ++q)
                for (u32 r = 0; r < (K == 2 ? 1 : arity); ++r)
                {
                    const u32 place = K == 2 ? p << 8 | q : (p << 8 | q) << 8 | r;
                    const auto held_by = [&](u32 i)
                    {
                        const auto entity = entities_of(of, arity, i);
                        const u64 pair = entity(p) * m_n + entity(q);
                        return K == 2 ? pair : pair * m_n + entity(r);
                    };
                    const u64 name = send_name(place);
                    if (distinct && has_every_position(arity, p, q, r))
                    {
                        // the k-tuple names the tuple
                        for (u32 i = skew; i < cell.tuples; i += lanes)
                            m_memory.add(m_scratch.heard[held_by(i)], hash::mix64(message[i] + name));
                        continue;
                    }
                    m_grp.sync();
                    const u32 epoch = next_epoch(m_grp, m_scratch);
                    for (u32 i = skew; i < cell.tuples; i += lanes)
                    {
                        const u64 u = held_by(i), entry = u64{epoch} << 32 | i;
                        if (enter(
                                m_memory, m_scratch.slot, size, slot_of(hash::mix64(message[i] + u), size), entry,
                                [&](u64 held) { return (held >> 32) != epoch; },
                                [&](u64 held)
                                {
                                    const u32 other = static_cast<u32>(held);
                                    return message[other] == message[i] && held_by(other) == u;
                                }) == entry)
                            m_memory.add(m_scratch.heard[u], hash::mix64(message[i] + name));
                    }
                }
        m_grp.sync();
    }

    [[nodiscard]] static MYMYR_HD bool has_every_position(u32 arity, u32 p, u32 q, u32 r)
    {
        if (arity > K)
            return false;
        const u32 held = 1u << p | 1u << q | (K == 2 ? 0u : 1u << r);
        return held == (1u << arity) - 1;
    }

    /// The K sums of the oblivious fold for every line, mixed with the names of their places. The lanes are in step
    /// before it and after it.
    MYMYR_HD void sum_lines(u64* sums) const
    {
        const u32 lanes = m_grp.size(), lane = m_grp.lane();
        const u64* color = m_scratch.color;
        for (u64 at = lane; at < K * m_lines; at += lanes)
            sums[at] = 0;
        m_grp.sync();
        if (m_rule.set)
        {
            // a table of 2 * n slots for every line of the direction j
            u64* slots = m_scratch.work;
            const u64 size = 2 * u64{m_n};
            for (u32 j = 0; j < K; ++j)
            {
                const u64 stride = j + 1 == K ? 1 : j + 2 == K ? u64{m_n} : m_lines;  // from w to w + 1 in place j
                for (u64 at = lane; at < 2 * m_size; at += lanes)
                    slots[at] = 0;
                m_grp.sync();
                each_k_tuple<K>(
                    m_grp, m_n,
                    [&](u64 u, const u32* entry)
                    {
                        const u64 line = line_of(j, entry), first = u - entry[j] * stride;
                        const u64 mine = color[u] << 32 | (entry[j] + 1);
                        if (enter(
                                m_memory, slots + line * size, size, slot_of(color[u], size), mine,
                                [](u64 held) { return held == 0; },
                                [&](u64 held)
                                {
                                    return ((held ^ mine) >> 32) == 0 &&
                                           color[first + (static_cast<u32>(held) - 1) * stride] == color[u];
                                }) == mine)
                            m_memory.add(sums[j * m_lines + line], hash::mix64(color[u] + m_rule.node));
                    });
                m_grp.sync();
            }
        }
        else if constexpr (std::is_same_v<Group, detail::SoloGroup>)
            sum_rows(sums);
        else
            each_k_tuple<K>(m_grp, m_n,
                            [&](u64 u, const u32* entry)
                            {
                                const u64 x = hash::mix64(color[u] + m_rule.node);
                                for (u32 j = 0; j < K; ++j)
                                    m_memory.add(sums[j * m_lines + line_of(j, entry)], x);
                            });
        m_grp.sync();
        for (u32 j = 0; j < K; ++j)
            for (u64 at = lane; at < m_lines; at += lanes)
                sums[j * m_lines + at] = hash::mix64(sums[j * m_lines + at] ^ m_names.place[j]);
        m_grp.sync();
    }

    /// The sums of the lines by one lane, over sums of 0: those along the last place are whole after a row.
    MYMYR_HD void sum_rows(u64* sums) const
    {
        const u64 n = m_n;
        for (u64 row = 0; row < m_lines; ++row)
        {
            const u64* __restrict color = m_scratch.color + row * n;
            u64* __restrict first = sums + (K == 2 ? 0 : row % n * n);
            u64* __restrict second = K == 2 ? nullptr : sums + m_lines + row / n * n;
            u64 own = 0;
            for (u64 w = 0; w < n; ++w)
            {
                const u64 x = hash::mix64(color[w] + m_rule.node);
                own += x;
                first[w] += x;
                if constexpr (K == 3)
                    second[w] += x;
            }
            sums[(K - 1) * m_lines + row] = own;
        }
    }

    static constexpr u32 k_places = K == 2 ? u32{1} << 20 : u32{1} << 26;  // B

    const RuleView& m_rule;
    const LevelNames& m_names;
    const BatchView<I>& m_batch;
    const TupleGraph<I>& m_graph;
    const Group& m_grp;
    const Memory& m_memory;
    const Fold& m_fold;
    TupleScratch& m_scratch;
    u32 m_n;
    u64 m_lines, m_size;
};

/// The colours of a graph after 0, 1, .., rounds rounds of level K. They go to `sink` as those of refine_graph do.
template<u32 K, class I, class Group, class Memory, class Fold, class Sink>
MYMYR_HD void refine_tuples(const RuleView& rule, const BatchView<I>& batch, const TupleGraph<I>& graph,
                            Variant variant, u32 rounds, bool tuples, const Group& grp, const Memory& memory,
                            const Fold& fold, TupleScratch& scratch, Sink& sink)
{
    const u64 base = static_cast<u64>(batch.entity_offsets[graph.graph]);
    const u32 range = static_cast<u32>(static_cast<u64>(batch.entity_offsets[graph.graph + 1]) - base);
    const TupleColors<K, I, Group, Memory, Fold> colors(rule, batch, graph, grp, memory, fold, scratch);
    colors.start(graph.label);
    for (u32 round = 0;; ++round)
    {
        const u64 color = colors.graph();
        if (grp.lane() == 0)
            sink.graph(round, color);
        colors.entities(range, [&](u32 e, u64 c) { sink.entity(round, base + e, c); });
        if (tuples)
            colors.tuples(false, true, [&](const Cell<I>& cell, u32 i, u64 c)
                          {
                              if (!cell.fixed)
                                  sink.tuple(round, static_cast<u64>(cell.tuple) + i, c);
                          });
        if (round == rounds)
            break;
        colors.step(variant);
    }
}

/// The steps of level K of the stable colours over the first colours and classes that `colors` has, up to the step
/// `asked`.
template<u32 K, class I, class Group, class Memory, class Fold, class Sink>
MYMYR_HD Outcome stable_steps(const TupleColors<K, I, Group, Memory, Fold>& colors, const RuleView& rule,
                              const BatchView<I>& batch, u64 graph, u32 asked, u32 max_rounds, bool tuples,
                              const Group& grp, Sink& sink)
{
    const u64 base = static_cast<u64>(batch.entity_offsets[graph]);
    const u32 range = static_cast<u32>(static_cast<u64>(batch.entity_offsets[graph + 1]) - base);
    for (u32 step = step_of(K, Variant::Oblivious); step <= step_of(K, Variant::Folklore); ++step)
    {
        const Variant variant = step == step_of(K, Variant::Folklore) ? Variant::Folklore : Variant::Oblivious;
        u32 round = 0;
        for (;; ++round)
        {
            if (round == max_rounds)
            {
                if (grp.lane() == 0)
                    sink.graph(u64{0}, -1, false);
                return Outcome::Cut;
            }
            colors.step(variant);
            if (!colors.split())
                break;
        }
        const bool settled = colors.settled();
        if (step != asked && !settled)
            continue;
        const StableNames named(rule, colors.graph(), step, asked);
        if (grp.lane() == 0)
            sink.graph(named.graph(), step == asked ? static_cast<i32>(round) : 0, settled);
        colors.entities(range, [&](u32 e, u64 c) { sink.entity(base + e, c == 0 ? 0 : named(c)); });
        if (tuples)
            colors.tuples(false, true, [&](const Cell<I>& cell, u32 i, u64 c)
                          {
                              if (!cell.fixed)
                                  sink.tuple(static_cast<u64>(cell.tuple) + i, named(c));
                          });
        return Outcome::Stable;
    }
    return Outcome::Open;
}

/// The stable colours at the step `asked` (step_of) of a graph that stable_graph left Open, whose steps each take at
/// most `max_rounds` rounds (at least 1). They go to `sink` as those of stable_graph do. K is the highest level that is
/// run: with K = 2 and a step of level 3, a graph that is not settled at level 2 stays Open. The outcome is the same on
/// every lane.
template<u32 K, class I, class Group, class Memory, class Fold, class Sink>
MYMYR_HD Outcome stable_tuples(const RuleView& rule, const BatchView<I>& batch, const TupleGraph<I>& graph, u32 asked,
                               u32 max_rounds, bool tuples, const Group& grp, const Memory& memory, const Fold& fold,
                               TupleScratch& scratch, Sink& sink)
{
    const TupleColors<2, I, Group, Memory, Fold> pairs(rule, batch, graph, grp, memory, fold, scratch);
    pairs.start(graph.label);
    pairs.classify(graph.label);
    const Outcome outcome = stable_steps(pairs, rule, batch, graph.graph, asked, max_rounds, tuples, grp, sink);
    if constexpr (K == 2)
        return outcome;
    else
    {
        if (outcome != Outcome::Open)
            return outcome;
        const u32 step = step_of(2, Variant::Folklore);
        pairs.pairs(StableNames(rule, pairs.graph(), step, step).graph(), scratch.pairs);
        const TupleColors<3, I, Group, Memory, Fold> triples(rule, batch, graph, grp, memory, fold, scratch);
        triples.start_pairs(scratch.pairs);
        triples.classify();
        return stable_steps(triples, rule, batch, graph.graph, asked, max_rounds, tuples, grp, sink);
    }
}
}  // namespace mymyr::encoding::wl
