#include "mymyr/encoding/wl.hpp"

#include "encode_pass.hpp"
#include "wl_host.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <compare>
#include <mutex>
#include <numeric>
#include <utility>

namespace mymyr::encoding::wl
{
namespace
{
using encoding::detail::SoloGroup;
using host::invalid;
using host::MemberScratch;
using host::Outputs;
using host::with_view;

constexpr u64 k_nowhere = ~u64{0};
/// The rows of w that the fold of level 2 goes through at a time, so that they stay in the cache for every u.
constexpr u64 k_fold_block = 64;

/// One graph apart from its batch, and where its entities and tuples are in it.
struct LocalGraph
{
    Structure graph;
    std::vector<u64> there;   // [n] the entity of the batch
    std::vector<u64> place;   // per block: its first tuple in the batch, k_nowhere for the tuples of a static block
    std::vector<u32> number;  // per entity of the graph in the batch: its number among those that are there
};

/// Reads graph g into `out`, with the labels of level 1.
template<class I>
void read_graph(const RuleView& rule, const BatchView<I>& batch, u64 g, MemberScratch<I>& scratch, LocalGraph& out)
{
    static constexpr SoloGroup k_solo{};
    static constexpr SoloMemory k_memory{};
    Scratch<I>& s = scratch.for_rounds(rule, batch, g, 0);
    const GraphColors<I, SoloGroup, SoloMemory> colors(rule, batch, g, k_solo, k_memory, s);
    const I first = batch.entity_offsets[g];
    Structure& graph = out.graph;
    graph.label.clear();
    graph.blocks.clear();
    graph.salt.clear();
    graph.args.clear();
    out.there.clear();
    out.place.clear();
    out.number.clear();
    colors.entities(
        [&](u32 e, u64 color)
        {
            out.number.push_back(static_cast<u32>(graph.label.size()));
            if (color == 0)
                return;
            graph.label.push_back(color);
            out.there.push_back(static_cast<u64>(first) + e);
        });
    for (u32 c = 0; c < colors.cells(); ++c)
    {
        const Cell<I>& cell = s.cells[c];
        const u32 arity = rule.arity[cell.relation];
        const CellArgs<I> of(rule, batch, cell, first);
        graph.blocks.push_back({arity, cell.tuples, graph.salt.size(), graph.args.size()});
        out.place.push_back(cell.fixed ? k_nowhere : static_cast<u64>(cell.tuple));
        for (u32 i = 0; i < cell.tuples; ++i)
        {
            graph.salt.push_back(tuple_salt(rule, batch, g, cell, i));
            for (u32 p = 0; p < arity; ++p)
                graph.args.push_back(out.number[of.entity(of.args + u64{i} * arity, p)]);
        }
    }
}

/// The constants of level K.
template<u32 K>
struct LevelNames
{
    static constexpr u64 k_places = K == 2 ? u64{1} << 20 : u64{1} << 26;  // B
    static constexpr u32 k_pairs = K == 2 ? 1 : 3;

    std::array<u64, usize{1} << k_pairs> equal;
    std::array<u64, K> fold;
    u64 level, graph, stable, settled;

    LevelNames()
    {
        const std::string k = std::to_string(K);
        for (u32 code = 0; code < equal.size(); ++code)
            equal[code] = name_color("equal", k + " " + std::to_string(code));
        for (u32 j = 0; j < K; ++j)
            fold[j] = name_color("fold", k + " " + std::to_string(j));
        level = name_color("level", k);
        graph = name_color("graph", k);
        stable = name_color("stable", k);
        settled = name_color("settled", k);
    }
    static const LevelNames& get()
    {
        static const LevelNames names;
        return names;
    }
    static u64 read(u64 place) { return hash::mix64(k_golden * (place + k_places)); }
    static u64 send(u64 place) { return hash::mix64(k_golden * (place + 2 * k_places)); }
};

/// `f(u, i)` for the K places of a tuple's entities `args`: u the K-tuple that they hold and i their number.
template<u32 K, class F>
void each_place(const u32* args, u32 arity, u64 n, const F& f)
{
    for (u64 p = 0; p < arity; ++p)
        for (u64 q = 0; q < arity; ++q)
        {
            const u64 u = args[p] * n + args[q], i = p << 8 | q;
            if constexpr (K == 2)
                f(u, i);
            else
                for (u64 r = 0; r < arity; ++r)
                    f(u * n + args[r], i << 8 | r);
        }
}

/// The colours of the K-tuples of one graph at a time. A pool member keeps one for all its graphs.
template<u32 K>
class Tables
{
public:
    /// Takes the graph up. It has to stay as it is until the next one.
    void begin(const Structure& graph)
    {
        m_graph = &graph;
        m_n = graph.label.size();
        // the extents of the tables of larger graphs do not fit 64 bits
        if (m_n >= u64{1} << (K == 2 ? 29 : 19))
            throw std::length_error("mymyr: wl: a graph of " + std::to_string(m_n) + " entities is too large for k=" +
                                    std::to_string(K));
        m_size = K == 2 ? m_n * m_n : m_n * m_n * m_n;
        if (m_size > m_color.size())
        {
            m_color.resize(m_size);
            m_heard.resize(m_size);
            m_fold.resize(m_size);
            m_work.resize(K * m_size);
        }
    }

    /// The first colours from x[j] = labels[u_j].
    void start(const u64* labels)
    {
        const std::array<u64, 3> read = {hash::mix64(k_golden), hash::mix64(2 * k_golden), hash::mix64(3 * k_golden)};
        u64* c = m_color.data();
        for (u64 u = 0; u < m_n; ++u)
            for (u64 v = 0; v < m_n; ++v)
            {
                const u64 sum = hash::mix64(labels[u] ^ read[0]) + hash::mix64(labels[v] ^ read[1]);
                if constexpr (K == 2)
                    *c++ = hash::mix64(m_names.equal[u == v] + sum);
                else
                    for (u64 x = 0; x < m_n; ++x)
                        *c++ = hash::mix64(m_names.equal[equal(u, v, x)] + sum + hash::mix64(labels[x] ^ read[2]));
            }
    }

    /// The first colours of level 3 from x[j] = the colours of the pairs (1, 2), (1, 3) and (2, 3) of the entities.
    void start_pairs(const u64* pairs)
        requires(K == 3)
    {
        const std::array<u64, 3> read = {hash::mix64(k_golden), hash::mix64(2 * k_golden), hash::mix64(3 * k_golden)};
        u64* c = m_color.data();
        for (u64 u = 0; u < m_n; ++u)
            for (u64 v = 0; v < m_n; ++v)
            {
                const u64 uv = hash::mix64(pairs[u * m_n + v] ^ read[0]);
                for (u64 x = 0; x < m_n; ++x)
                    *c++ = hash::mix64(m_names.equal[equal(u, v, x)] + uv + hash::mix64(pairs[u * m_n + x] ^ read[1]) +
                                       hash::mix64(pairs[v * m_n + x] ^ read[2]));
            }
    }

    /// The colours of the graph's tuples over the present colours: `report(block, i, color)` for the i-th of a block.
    template<class Report>
    void tuples(const Report& report) const
    {
        const Structure& graph = *m_graph;
        for (usize b = 0; b < graph.blocks.size(); ++b)
        {
            const Structure::Block& block = graph.blocks[b];
            for (u32 i = 0; i < block.tuples; ++i)
                report(b, i, tuple(block, i));
        }
    }

    /// One round.
    void step()
    {
        const Structure& graph = *m_graph;
        std::fill_n(m_heard.data(), m_size, u64{0});
        for (const Structure::Block& block : graph.blocks)
            for (u32 i = 0; i < block.tuples; ++i)
            {
                const u64 color = tuple(block, i);
                each_place<K>(graph.args.data() + block.arg + u64{i} * block.arity, block.arity, m_n,
                              [&](u64 u, u64 place) { m_heard[u] += hash::mix64(color + m_names.send(place)); });
            }
        std::fill_n(m_fold.data(), m_size, u64{0});
        fold();
        for (u64 u = 0; u < m_size; ++u)
            m_color[u] = hash::mix64(hash::mix64(m_color[u] * k_carry + m_heard[u]) * k_carry + m_fold[u]);
    }

    /// The colour of the graph over the present colours.
    [[nodiscard]] u64 graph(const RuleView& rule) const
    {
        u64 sum = m_names.graph;
        for (u64 u = 0; u < m_size; ++u)
            sum += hash::mix64(m_color[u] + rule.node);
        for (const Structure::Block& block : m_graph->blocks)
            if (block.arity == 0)
                for (u32 i = 0; i < block.tuples; ++i)
                    sum += hash::mix64(hash::mix64(m_graph->salt[block.salt + i]) + rule.tuple);
        return hash::mix64(sum);
    }

    /// The number of different colours of the K-tuples.
    [[nodiscard]] u64 distinct()
    {
        const u64 slots = 2 * m_size;
        std::fill_n(m_work.data(), slots, u64{0});
        u64 count = 0;
        for (u64 u = 0; u < m_size; ++u)
            count += enter(m_color[u], slots);
        return count;
    }

    /// Refines until a round gives no more colours, which it still takes.
    void run()
    {
        for (u64 classes = distinct();;)
        {
            step();
            const u64 now = distinct();
            if (now == classes)
                return;
            classes = now;
        }
    }

    /// The present colour of (e, .., e).
    [[nodiscard]] u64 diagonal(u64 e) const { return m_color[K == 2 ? e * m_n + e : (e * m_n + e) * m_n + e]; }
    [[nodiscard]] std::span<u64> colors() { return {m_color.data(), m_size}; }

private:
    static u32 equal(u64 u, u64 v, u64 x) { return u32{u == v} << 2 | u32{u == x} << 1 | u32{v == x}; }

    [[nodiscard]] u64 tuple(const Structure::Block& block, u32 i) const
    {
        u64 sum = m_graph->salt[block.salt + i] + m_names.level;
        each_place<K>(m_graph->args.data() + block.arg + u64{i} * block.arity, block.arity, m_n,
                      [&](u64 u, u64 place) { sum += hash::mix64(m_color[u] ^ m_names.read(place)); });
        return hash::mix64(sum);
    }

    /// Enters a colour into the open-addressing table of `slots` slots in m_work; 1 if it was not there. The colour 0
    /// marks a free slot.
    u64 enter(u64 color, u64 slots)
    {
        u64* table = m_work.data();
        u64 at = static_cast<u64>((static_cast<u128>(color) * slots) >> 64);
        while (table[at] != 0)
        {
            if (table[at] == color)
                return 0;
            at = at + 1 == slots ? 0 : at + 1;
        }
        table[at] = color;
        return 1;
    }

    void fold()
        requires(K == 2)
    {
        const u64 n = m_n;
        u64 *left = m_work.data(), *right = left + m_size, *out = m_fold.data();
        for (u64 u = 0; u < m_size; ++u)
        {
            left[u] = hash::mix64(m_color[u] ^ m_names.fold[0]);
            right[u] = hash::mix64(m_color[u] ^ m_names.fold[1]);
        }
        for (u64 lo = 0; lo < n; lo += k_fold_block)
        {
            const u64 hi = std::min(n, lo + k_fold_block);
            for (u64 u = 0; u < n; ++u)
            {
                const u64* l = left + u * n;
                u64* __restrict f = out + u * n;
                u64 w = lo;
                for (; w + 4 <= hi; w += 4)
                {
                    const u64 *r0 = right + w * n, *r1 = r0 + n, *r2 = r1 + n, *r3 = r2 + n;
                    const u64 l0 = l[w], l1 = l[w + 1], l2 = l[w + 2], l3 = l[w + 3];
                    for (u64 v = 0; v < n; ++v)
                        f[v] += l0 * r0[v] + l1 * r1[v] + l2 * r2[v] + l3 * r3[v];
                }
                for (; w < hi; ++w)
                    for (u64 v = 0; v < n; ++v)
                        f[v] += l[w] * right[w * n + v];
            }
        }
    }

    void fold()
        requires(K == 3)
    {
        const u64 n = m_n;
        std::array<u64*, 3> x;
        for (u32 j = 0; j < 3; ++j)
        {
            x[j] = m_work.data() + j * m_size;
            for (u64 u = 0; u < m_size; ++u)
                x[j][u] = hash::mix64(m_color[u] ^ m_names.fold[j]);
        }
        for (u64 u = 0; u < n; ++u)
            for (u64 v = 0; v < n; ++v)
            {
                u64* __restrict f = m_fold.data() + (u * n + v) * n;
                for (u64 w = 0; w < n; ++w)
                {
                    const u64 *a = x[0] + (w * n + v) * n, *b = x[1] + (u * n + w) * n;
                    const u64 d = x[2][(u * n + v) * n + w];
                    for (u64 y = 0; y < n; ++y)
                        f[y] += hash::mix64(a[y] + b[y] + d);
                }
            }
    }

    const LevelNames<K>& m_names = LevelNames<K>::get();
    const Structure* m_graph = nullptr;
    u64 m_n = 0, m_size = 0;
    std::vector<u64> m_color, m_heard, m_fold, m_work;
};

/// The most entities of a graph that level k refines.
u64 entity_limit(u32 k, u64 max_entities) { return max_entities != 0 ? max_entities : k == 2 ? 512 : 64; }
static_assert(512 * 512 == k_max_node_tuples && 64 * 64 * 64 == k_max_node_tuples);

/// The graphs of a call, handed to the pool members a few at a time, because the work per graph differs by powers of
/// its size. The graph with the smallest index that is too large is the one that the call names.
class Graphs
{
public:
    Graphs(u64 graphs, u32 members) : m_graphs(graphs), m_chunk(std::clamp<u64>(graphs / (u64{members} * 16), 1, 64)) {}

    /// `f(g)` for the graphs that this member takes.
    template<class F>
    void each(const F& f)
    {
        for (;;)
        {
            const u64 lo = m_next.fetch_add(m_chunk, std::memory_order_relaxed);
            if (lo >= m_graphs)
                return;
            for (u64 g = lo; g < std::min(m_graphs, lo + m_chunk); ++g)
            {
                if (g > m_failed.load(std::memory_order_relaxed))
                    return;
                f(g);
            }
        }
    }

    /// Whether level k takes graph g of n entities; notes the graph otherwise.
    bool takes(u64 g, u32 k, u64 n, u64 limit)
    {
        if (n <= limit)
            return true;
        const std::lock_guard lock(m_mutex);
        if (g < m_failed.load(std::memory_order_relaxed))
        {
            m_failed.store(g, std::memory_order_relaxed);
            m_level = k;
            m_entities = n;
            m_limit = limit;
        }
        return false;
    }

    /// Throws if a graph was too large.
    void check() const
    {
        if (m_failed.load() != k_nowhere)
            invalid("graph " + std::to_string(m_failed.load()) + " has " + std::to_string(m_entities) +
                    " entities, k=" + std::to_string(m_level) + " takes graphs of up to " + std::to_string(m_limit) +
                    ": take a smaller k, leave relations out with ignore=, or raise max_entities=");
    }

private:
    u64 m_graphs, m_chunk;
    std::atomic<u64> m_next = 0, m_failed = k_nowhere;
    std::mutex m_mutex;
    u32 m_level = 0;
    u64 m_entities = 0, m_limit = 0;
};

/// `f(view, scratch, graphs)` on each member of the pool that the batch keeps busy.
template<class F>
void each_member(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, const F& f)
{
    const u32 members = threads_for(k, batch.graphs, pool.size());
    Graphs graphs(batch.graphs, members);
    with_view(batch,
              [&]<class I>(const BatchView<I>& view)
              {
                  encoding::detail::run(pool, members,
                                        [&](u32)
                                        {
                                            MemberScratch<I> scratch(rule.view(), view);
                                            f(view, scratch, graphs);
                                        });
              });
    graphs.check();
}

template<u32 K>
void refine_level(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 rounds, u64 max_entities,
                  const Outputs& out)
{
    const u64 limit = entity_limit(K, max_entities);
    each_member(rule, batch, pool, K,
                [&]<class I>(const BatchView<I>& view, MemberScratch<I>& scratch, Graphs& graphs)
                {
                    LocalGraph local;
                    Tables<K> tables;
                    graphs.each(
                        [&](u64 g)
                        {
                            read_graph(rule.view(), view, g, scratch, local);
                            const u64 n = local.there.size();
                            if (!graphs.takes(g, K, n, limit))
                                return;
                            tables.begin(local.graph);
                            tables.start(local.graph.label.data());
                            for (u64 round = 0;; ++round)
                            {
                                if (out.graph)
                                    out.graph[round * out.graphs + g] = tables.graph(rule.view());
                                if (out.entity)
                                    for (u64 e = 0; e < n; ++e)
                                        out.entity[round * out.entities + local.there[e]] = tables.diagonal(e);
                                if (out.tuple)
                                    tables.tuples(
                                        [&](usize block, u32 i, u64 color)
                                        {
                                            if (local.place[block] != k_nowhere)
                                                out.tuple[round * out.tuples + local.place[block] + i] = color;
                                        });
                                if (round == rounds)
                                    break;
                                tables.step();
                            }
                        });
                });
}

/// The stable colours of one graph from level to level: those of the level below in the outputs and in `entity`.
struct StableColors
{
    const Outputs& out;
    u64 g;
    u64 first;  // the graph's first entity
    std::vector<u64>& entity;

    u64 color = 0;
    bool settled = false;

    void graph(u64 stable, i32, bool all_differ)
    {
        color = stable;
        settled = all_differ;
        write();
    }
    void entity_color(u64 e, u64 c)
    {
        entity[e - first] = c;
        if (out.entity)
            out.entity[e] = c;
    }
    void write() const
    {
        if (out.graph)
            out.graph[g] = color;
    }
};

/// The sink of stable_graph for level 1.
struct FirstLevel
{
    StableColors& colors;

    void graph(u64 color, i32 round, bool settled) const { colors.graph(color, round, settled); }
    void entity(u64 e, u64 color) const { colors.entity_color(e, color); }
    void tuple(u64 t, u64 color) const { colors.out.tuple[t] = color; }
};

/// The stable colours of level K from those of the level below, for a graph that is not settled there. `below` are the
/// entities' colours for K = 2 and the pairs' for K = 3, and `pairs` is where level 2 leaves those of the pairs.
template<u32 K>
void stable_level(const RuleView& rule, const LocalGraph& local, Tables<K>& tables, const u64* below,
                  std::vector<u64>* pairs, StableColors& colors)
{
    const LevelNames<K>& names = LevelNames<K>::get();
    tables.begin(local.graph);
    if constexpr (K == 2)
        tables.start(below);
    else
        tables.start_pairs(below);
    tables.run();
    const u64 stable = colors.color = hash::mix64(tables.graph(rule) * k_carry + names.stable);
    colors.write();
    const auto own = [&](u64 color) { return hash::mix64(stable * k_carry + color); };
    const u64 n = local.there.size();
    std::vector<u64>& seen = colors.entity;
    seen.resize(n);
    for (u64 e = 0; e < n; ++e)
    {
        seen[e] = own(tables.diagonal(e));
        if (colors.out.entity)
            colors.out.entity[local.there[e]] = seen[e];
    }
    if (colors.out.tuple)
        tables.tuples(
            [&](usize block, u32 i, u64 color)
            {
                if (local.place[block] != k_nowhere)
                    colors.out.tuple[local.place[block] + i] = own(color);
            });
    if (pairs)
    {
        pairs->resize(tables.colors().size());
        std::ranges::transform(tables.colors(), pairs->begin(), own);
    }
    std::ranges::sort(seen);
    colors.settled = std::ranges::adjacent_find(seen) == seen.end();
}

/// The colours of a level above one where the graph is settled.
template<class I>
void rename_level(const RuleView& rule, const BatchView<I>& batch, u64 g, u64 settled, StableColors& colors)
{
    const Outputs& out = colors.out;
    colors.color = hash::mix64(colors.color * k_carry + settled);
    colors.write();
    const auto rename = [&](u64* c, u64 begin, u64 end)
    {
        for (u64 i = begin; i < end; ++i)
            if (c[i] != 0)
                c[i] = hash::mix64(colors.color * k_carry + c[i]);
    };
    if (out.entity)
        rename(out.entity, static_cast<u64>(batch.entity_offsets[g]), static_cast<u64>(batch.entity_offsets[g + 1]));
    if (out.tuple)
        for (u32 r = 0; r < batch.relations; ++r)
            if ((rule.flags[r] & k_relation_used) != 0)
            {
                const u64 s = batch.segment(g, r);
                rename(out.tuple, static_cast<u64>(batch.relation_offsets[s]),
                       static_cast<u64>(batch.relation_offsets[s + 1]));
            }
}

u64 settled_name(u32 k) { return k == 2 ? LevelNames<2>::get().settled : LevelNames<3>::get().settled; }
}  // namespace

namespace host
{
void refine_tuples(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, u32 rounds, u64 max_entities,
                   const Outputs& out)
{
    if (k == 2)
        refine_level<2>(rule, batch, pool, rounds, max_entities, out);
    else
        refine_level<3>(rule, batch, pool, rounds, max_entities, out);
}

void stable_tuples(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, u64 max_entities,
                   std::span<const u8> asked, const Outputs& out)
{
    each_member(rule, batch, pool, k,
                [&]<class I>(const BatchView<I>& view, MemberScratch<I>& scratch, Graphs& graphs)
                {
                    const RuleView& r = rule.view();
                    LocalGraph local;
                    Tables<2> second;
                    Tables<3> third;
                    std::vector<u64> entity, labels, pairs;
                    graphs.each(
                        [&](u64 g)
                        {
                            if (!asked.empty() && asked[g] == 0)
                                return;
                            const u64 first = static_cast<u64>(view.entity_offsets[g]);
                            entity.resize(static_cast<usize>(view.entity_offsets[g + 1]) - first);
                            StableColors colors{out, g, first, entity};
                            FirstLevel sink{colors};
                            stable_graph(r, view, g, ~u32{0}, out.tuple != nullptr, SoloGroup{}, SoloMemory{},
                                         scratch.for_stable(r, view, g, ~u32{0}), sink);
                            if (!colors.settled)
                            {
                                read_graph(r, view, g, scratch, local);
                                const u64 n = local.there.size();
                                if (!graphs.takes(g, 2, n, entity_limit(2, max_entities)))
                                    return;
                                labels.resize(n);
                                for (u64 e = 0; e < n; ++e)
                                    labels[e] = entity[local.there[e] - first];
                                stable_level(r, local, second, labels.data(), k == 3 ? &pairs : nullptr, colors);
                            }
                            else
                                rename_level(r, view, g, settled_name(2), colors);
                            if (k == 2)
                                return;
                            if (colors.settled)
                                rename_level(r, view, g, settled_name(3), colors);
                            else if (graphs.takes(g, 3, local.there.size(), entity_limit(3, max_entities)))
                                stable_level(r, local, third, pairs.data(), nullptr, colors);
                        });
                });
}
}  // namespace host

// ------------------------------------------------------------------------------------------------ one graph up to
// names

namespace
{
/// The mark of an asked entity or tuple, and of an entity that same_graph takes apart from those of its colour.
u64 mark() { return name_color("part", "mark"); }

/// The 64-bit words of the colours that the search of same_graph holds at most.
constexpr usize k_held_colors = usize{1} << 23;

/// Two graphs whose entities are to be matched.
class Match
{
public:
    Match(const Structure& a, const Structure& b) : m_a(a), m_b(b), m_n(a.label.size()), m_mark(mark())
    {
        const u32 places = std::max(widest(a), widest(b));
        for (u64 p = 0; p < places; ++p)
        {
            m_read.push_back(hash::mix64(k_golden * (p + 1)));
            m_send.push_back(hash::mix64(k_golden * (p + 257)));
        }
    }

    [[nodiscard]] i32 run(u64 budget)
    {
        if (m_a.label.size() != m_b.label.size() || sorted_salts(m_a) != sorted_salts(m_b))
            return 0;
        // a node of the search has the colours of both graphs, its class to split and the next entity of b to try
        struct Node
        {
            std::vector<u64> a, b;
            std::vector<u32> tries;
            usize next = 0;
        };
        std::vector<Node> path;
        const usize depth = std::max<usize>(1, k_held_colors / (2 * std::max<usize>(1, m_n)));
        // what the colours after a refinement say: 0 the two differ here, 1 they are one, 2 a class has to be split
        const auto look = [&](Node& node, u32& pick)
        {
            m_order_a = sorted(node.a);
            m_order_b = sorted(node.b);
            for (usize i = 0; i < m_n; ++i)
                if (node.a[m_order_a[i]] != node.b[m_order_b[i]])
                    return 0;
            usize best = 0, size = 0;
            for (usize i = 0, end = 0; i < m_n; i = end)
            {
                while (end < m_n && node.a[m_order_a[end]] == node.a[m_order_a[i]])
                    ++end;
                if (end - i > 1 && (size == 0 || end - i < size))
                {
                    best = i;
                    size = end - i;
                }
            }
            if (size == 0)
                return equal_graphs() ? 1 : 0;
            pick = m_order_a[best];
            node.tries.assign(m_order_b.begin() + static_cast<std::ptrdiff_t>(best),
                              m_order_b.begin() + static_cast<std::ptrdiff_t>(best + size));
            return 2;
        };

        if (budget-- == 0)
            return -1;
        Node root{m_a.label, m_b.label, {}, 0};
        refine(m_a, root.a);
        refine(m_b, root.b);
        u32 pick = 0;
        const i32 start = look(root, pick);
        if (start != 2)
            return start;
        // the colours of a with the picked entity marked are the same for every entity of b
        const auto split = [&](Node& node)
        {
            node.a[pick] = hash::mix64(node.a[pick] ^ m_mark);
            refine(m_a, node.a);
        };
        split(root);
        path.push_back(std::move(root));
        while (!path.empty())
        {
            Node& node = path.back();
            if (node.next == node.tries.size())
            {
                path.pop_back();
                continue;
            }
            if (budget == 0)
                return -1;
            --budget;
            Node child{node.a, node.b, {}, 0};
            u64& picked = child.b[node.tries[node.next++]];
            picked = hash::mix64(picked ^ m_mark);
            refine(m_b, child.b);
            const i32 found = look(child, pick);
            if (found == 1)
                return 1;
            if (found == 0)
                continue;
            if (path.size() >= depth)
                return -1;
            split(child);
            path.push_back(std::move(child));
        }
        return 0;
    }

private:
    static u32 widest(const Structure& graph)
    {
        u32 places = 0;
        for (const Structure::Block& block : graph.blocks)
            places = std::max(places, block.arity);
        return places;
    }

    static std::vector<u64> sorted_salts(const Structure& graph)
    {
        std::vector<u64> salts = graph.salt;
        std::ranges::sort(salts);
        return salts;
    }

    static std::vector<u32> sorted(const std::vector<u64>& color)
    {
        std::vector<u32> order(color.size());
        std::iota(order.begin(), order.end(), u32{0});
        std::ranges::sort(order, {}, [&](u32 e) { return std::pair(color[e], e); });
        return order;
    }

    usize classes(const std::vector<u64>& color)
    {
        m_sorted = color;
        std::ranges::sort(m_sorted);
        const auto rest = std::ranges::unique(m_sorted);
        return static_cast<usize>(rest.begin() - m_sorted.begin());
    }

    /// Colour refinement to the final classes, which take one round more.
    void refine(const Structure& graph, std::vector<u64>& color)
    {
        for (usize count = classes(color);;)
        {
            m_heard.assign(m_n, 0);
            for (const Structure::Block& block : graph.blocks)
                for (u32 i = 0; i < block.tuples; ++i)
                {
                    const u32* args = graph.args.data() + block.arg + u64{i} * block.arity;
                    u64 sum = graph.salt[block.salt + i];
                    for (u32 p = 0; p < block.arity; ++p)
                        sum += hash::mix64(color[args[p]] ^ m_read[p]);
                    const u64 tuple = hash::mix64(sum);
                    for (u32 p = 0; p < block.arity; ++p)
                        m_heard[args[p]] += hash::mix64(tuple + m_send[p]);
                }
            for (usize e = 0; e < m_n; ++e)
                color[e] = hash::mix64(color[e] * k_carry + m_heard[e]);
            const usize now = classes(color);
            if (now == count)
                return;
            count = now;
        }
    }

    /// The labels of a graph and its tuples, an entity named by its rank in `order`.
    struct Named
    {
        std::vector<u64> label;
        std::vector<u32> args;
        struct Row
        {
            u64 salt;
            u32 arity;
            usize arg;
        };
        std::vector<Row> rows;

        Named(const Structure& graph, const std::vector<u32>& order)
        {
            std::vector<u32> rank(order.size());
            for (u32 i = 0; i < order.size(); ++i)
            {
                rank[order[i]] = i;
                label.push_back(graph.label[order[i]]);
            }
            args.reserve(graph.args.size());
            for (const u32 e : graph.args)
                args.push_back(rank[e]);
            rows.reserve(graph.salt.size());
            for (const Structure::Block& block : graph.blocks)
                for (u32 i = 0; i < block.tuples; ++i)
                    rows.push_back({graph.salt[block.salt + i], block.arity, block.arg + usize{i} * block.arity});
            std::ranges::sort(rows, [&](const Row& x, const Row& y) { return compare(x, *this, y) < 0; });
        }

        [[nodiscard]] std::strong_ordering compare(const Row& x, const Named& other, const Row& y) const
        {
            if (x.salt != y.salt)
                return x.salt <=> y.salt;
            if (x.arity != y.arity)
                return x.arity <=> y.arity;
            const u32 *a = args.data() + x.arg, *b = other.args.data() + y.arg;
            return std::lexicographical_compare_three_way(a, a + x.arity, b, b + y.arity);
        }
    };

    /// Whether the entities of the two graphs in the orders m_order_a and m_order_b have the same labels and tuples.
    [[nodiscard]] bool equal_graphs() const
    {
        const Named a(m_a, m_order_a), b(m_b, m_order_b);
        if (a.label != b.label || a.rows.size() != b.rows.size())
            return false;
        for (usize i = 0; i < a.rows.size(); ++i)
            if (a.compare(a.rows[i], b, b.rows[i]) != 0)
                return false;
        return true;
    }

    const Structure& m_a;
    const Structure& m_b;
    usize m_n;
    u64 m_mark;
    std::vector<u64> m_read, m_send, m_heard, m_sorted;
    std::vector<u32> m_order_a, m_order_b;
};
}  // namespace

Structure structure_of(const Rule& rule, const BatchArrays& batch, Item item)
{
    if (item.graph >= batch.graphs)
        invalid("the batch has no graph " + std::to_string(item.graph));
    return with_view(
        batch,
        [&]<class I>(const BatchView<I>& view)
        {
            MemberScratch<I> scratch(rule.view(), view);
            LocalGraph local;
            read_graph(rule.view(), view, item.graph, scratch, local);
            if (item.kind == Item::Kind::Entity)
            {
                const auto at = std::ranges::find(local.there, item.node);
                if (at == local.there.end())
                    invalid("entity " + std::to_string(item.node) + " takes no part in graph " +
                            std::to_string(item.graph));
                u64& label = local.graph.label[static_cast<usize>(at - local.there.begin())];
                label = hash::mix64(label ^ mark());
            }
            if (item.kind == Item::Kind::Tuple)
            {
                bool found = false;
                for (usize b = 0; b < local.place.size() && !found; ++b)
                    if (const u64 place = local.place[b];
                        place != k_nowhere && item.node >= place && item.node - place < local.graph.blocks[b].tuples)
                    {
                        u64& salt = local.graph.salt[local.graph.blocks[b].salt + (item.node - place)];
                        salt = hash::mix64(salt ^ mark());
                        found = true;
                    }
                if (!found)
                    invalid("tuple " + std::to_string(item.node) + " takes no part in graph " +
                            std::to_string(item.graph));
            }
            return std::move(local.graph);
        });
}

i32 same_graph(const Structure& a, const Structure& b, u64 budget) { return Match(a, b).run(budget); }

i32 same_graph(const Rule& rule, const BatchArrays& a, Item x, const BatchArrays& b, Item y, u64 budget)
{
    return same_graph(structure_of(rule, a, x), structure_of(rule, b, y), budget);
}
}  // namespace mymyr::encoding::wl
