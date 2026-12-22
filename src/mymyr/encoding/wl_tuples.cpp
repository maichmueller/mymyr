#include "mymyr/encoding/wl_tuples.hpp"

#include "encode_pass.hpp"
#include "wl_host.hpp"

#include <algorithm>
#include <atomic>
#include <compare>
#include <memory>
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
constexpr SoloGroup k_solo{};
constexpr SoloMemory k_memory{};

/// The fold of the folklore variant for one thread.
struct HostFold
{
    /// The rows of w that the fold of level 2 goes through at a time, so that they stay in the cache for every u.
    static constexpr u64 k_block = 64;

    u64* slot = nullptr;  // [2 * n], for Neighbors::Set

    template<u32 K>
    void add(bool set, u32 entities, const u64* mixed, u64* into) const
    {
        const u64 n = entities, size = tuples_of(K, n);
        if (set)
            LineFold<SoloGroup, SoloMemory>{k_solo, k_memory, 0, 1, slot}.add<K>(true, entities, mixed, into);
        else if constexpr (K == 2)
        {
            const u64 *left = mixed, *right = mixed + size;
            for (u64 lo = 0; lo < n; lo += k_block)
            {
                const u64 hi = std::min(n, lo + k_block);
                for (u64 u = 0; u < n; ++u)
                {
                    const u64* l = left + u * n;
                    u64* __restrict f = into + u * n;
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
        else
            for (u64 u = 0; u < n; ++u)
                for (u64 v = 0; v < n; ++v)
                {
                    u64* __restrict f = into + (u * n + v) * n;
                    for (u64 w = 0; w < n; ++w)
                    {
                        const u64 *a = mixed + (w * n + v) * n, *b = mixed + size + (u * n + w) * n;
                        const u64 d = mixed[2 * size + (u * n + v) * n + w];
                        for (u64 y = 0; y < n; ++y)
                            f[y] += hash::mix64(a[y] + b[y] + d);
                    }
                }
    }
};

/// An array that a pool member keeps and that grows to what its graphs need, without the values it had.
template<class T>
class Buffer
{
public:
    /// At least `extent` entries, which are not set.
    T* of(u64 extent)
    {
        if (extent > m_extent)
        {
            m_extent = 0;
            m_data.reset();
            m_data = std::make_unique_for_overwrite<T[]>(extent);
            m_extent = extent;
        }
        return m_data.get();
    }

private:
    std::unique_ptr<T[]> m_data;
    u64 m_extent = 0;
};

/// The scratch of the levels 2 and 3 of one pool member.
class TupleMember
{
public:
    /// Takes up graph g, of which the scratch of level 1 has the colours of the entities and lists `cells` cells:
    /// numbers the entities that are there and labels them with color(..) of theirs.
    template<class I, class Color>
    [[nodiscard]] TupleGraph<I> take(const BatchView<I>& batch, u64 g, const Scratch<I>& below, u32 cells,
                                     const Color& color)
    {
        const u32 range = static_cast<u32>(batch.entity_offsets[g + 1] - batch.entity_offsets[g]);
        u32* number = m_number.of(range);
        u64* label = m_label.of(range);
        const u32 n = number_entities(k_solo, range, below.color, color, number, label);
        return {g, below.cells, cells, n, number, label};
    }

    /// The scratch of the graph for the steps up to the variant of level k.
    template<class I>
    [[nodiscard]] TupleScratch& scratch(const RuleView& rule, const TupleGraph<I>& graph, u32 k, Variant variant)
    {
        const u64 n = graph.entities, size = tuples_of(k, n);
        m_scratch.color = m_color.of(size);
        m_scratch.heard = m_heard.of(size);
        m_scratch.work = m_work.of(work_extent(k, variant, n));
        m_scratch.member = m_members.of(size);
        if (k == 3)
            m_scratch.pairs = m_pairs.of(n * n);
        if (rule.set)
        {
            u64 largest = 0;
            for (u32 c = 0; c < graph.cells; ++c)
                largest = std::max<u64>(largest, graph.cell[c].tuples);
            m_scratch.message = m_message.of(largest);
            if (2 * largest > m_scratch.slots)
            {
                m_scratch.slot = m_slot.of(2 * largest);
                m_scratch.slots = 2 * largest;
                m_scratch.epoch = 1;
                std::fill_n(m_scratch.slot, m_scratch.slots, u64{0});
            }
            m_fold.slot = m_line.of(2 * n);
        }
        return m_scratch;
    }
    [[nodiscard]] const HostFold& fold() const { return m_fold; }

private:
    Buffer<u32> m_number, m_members;
    Buffer<u64> m_label, m_color, m_heard, m_work, m_pairs, m_message, m_slot, m_line;
    TupleScratch m_scratch;
    HostFold m_fold;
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

}  // namespace

namespace host
{
void refine_level(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, Variant variant, u32 rounds,
                  u64 max_entities, const Outputs& out)
{
    const u64 limit = entity_limit(k, max_entities);
    each_member(rule, batch, pool, k,
                [&]<class I>(const BatchView<I>& view, MemberScratch<I>& scratch, Graphs& graphs)
                {
                    const RuleView& r = rule.view();
                    TupleMember member;
                    graphs.each(
                        [&](u64 g)
                        {
                            Scratch<I>& below = scratch.for_rounds(r, view, g, 0);
                            const GraphColors<I, SoloGroup, SoloMemory> labels(r, view, g, k_solo, k_memory, below);
                            const TupleGraph<I> graph =
                                member.take(view, g, below, labels.cells(), [](u64 color) { return color; });
                            if (!graphs.takes(g, k, graph.entities, limit))
                                return;
                            TupleScratch& own = member.scratch(r, graph, k, variant);
                            RowSink sink{out, g};
                            if (k == 2)
                                refine_tuples<2>(r, view, graph, variant, rounds, out.tuple != nullptr, k_solo,
                                                 k_memory, member.fold(), own, sink);
                            else
                                refine_tuples<3>(r, view, graph, variant, rounds, out.tuple != nullptr, k_solo,
                                                 k_memory, member.fold(), own, sink);
                        });
                });
}

u32 stable_level(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, Variant variant, u32 max_rounds,
                 u64 max_entities, std::span<const u8> asked, const Outputs& out)
{
    const u32 step = step_of(k, variant);
    const bool tuples = out.tuple != nullptr;
    std::atomic<u32> status = 0;
    each_member(rule, batch, pool, k,
                [&]<class I>(const BatchView<I>& view, MemberScratch<I>& scratch, Graphs& graphs)
                {
                    const RuleView& r = rule.view();
                    TupleMember member;
                    graphs.each(
                        [&](u64 g)
                        {
                            if (!asked.empty() && asked[g] == 0)
                                return;
                            StableSink sink{out, g};
                            Scratch<I>& below = scratch.for_stable(r, view, g, max_rounds);
                            const StableResult first =
                                stable_graph(r, view, g, step, max_rounds, tuples, k_solo, k_memory, below, sink);
                            Outcome outcome = first.outcome;
                            if (outcome == Outcome::Open)
                            {
                                const TupleGraph<I> graph =
                                    member.take(view, g, below, first.cells, [&](u64 color)
                                                { return hash::mix64(first.color * k_carry + color); });
                                const u64 n = graph.entities;
                                if (!graphs.takes(g, 2, n, entity_limit(2, max_entities)))
                                    return;
                                // a graph too large for level 3 may still be settled at level 2
                                const bool triples = k == 3 && n <= entity_limit(3, max_entities);
                                TupleScratch& own =
                                    member.scratch(r, graph, triples ? 3 : 2, k == 3 ? Variant::Folklore : variant);
                                outcome = triples ? stable_tuples<3>(r, view, graph, step, max_rounds, tuples, k_solo,
                                                                     k_memory, member.fold(), own, sink)
                                                  : stable_tuples<2>(r, view, graph, step, max_rounds, tuples, k_solo,
                                                                     k_memory, member.fold(), own, sink);
                                if (outcome == Outcome::Open)
                                    (void)graphs.takes(g, 3, n, entity_limit(3, max_entities));
                            }
                            if (outcome == Outcome::Cut)
                                status.fetch_or(k_cut_rounds, std::memory_order_relaxed);
                        });
                });
    return status.load();
}
}  // namespace host

// ------------------------------------------------------------------------------------------ one graph up to names

namespace
{
/// One graph apart from its batch, and where its entities and tuples are in it.
struct LocalGraph
{
    Structure graph;
    std::vector<u64> there;  // [n] the entity of the batch
    std::vector<u64> place;  // per block: its first tuple in the batch, k_nowhere for the tuples of a static block
};

/// Graph g with the labels of level 1.
template<class I>
LocalGraph read_graph(const RuleView& rule, const BatchView<I>& batch, u64 g)
{
    MemberScratch<I> scratch(rule, batch);
    Scratch<I>& s = scratch.for_rounds(rule, batch, g, 0);
    const GraphColors<I, SoloGroup, SoloMemory> colors(rule, batch, g, k_solo, k_memory, s);
    LocalGraph out;
    Structure& graph = out.graph;
    std::vector<u32> number;
    colors.entities(
        [&](u32 e, u64 color)
        {
            number.push_back(static_cast<u32>(graph.label.size()));
            if (color == 0)
                return;
            graph.label.push_back(color);
            out.there.push_back(static_cast<u64>(batch.entity_offsets[g]) + e);
        });
    for (u32 c = 0; c < colors.cells(); ++c)
    {
        const Cell<I>& cell = s.cells[c];
        const u32 arity = rule.arity[cell.relation];
        const CellArgs<I> of(rule, batch, batch.first_entity(g), cell);
        graph.blocks.push_back({arity, cell.tuples, graph.salt.size(), graph.args.size()});
        out.place.push_back(cell.fixed ? k_nowhere : static_cast<u64>(cell.tuple));
        for (u32 i = 0; i < cell.tuples; ++i)
        {
            graph.salt.push_back(tuple_salt(rule, batch, g, cell, i));
            for (u32 p = 0; p < arity; ++p)
                graph.args.push_back(number[of.entity(of.args + u64{i} * arity, p)]);
        }
    }
    return out;
}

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
            LocalGraph local = read_graph(rule.view(), view, item.graph);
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
