// The Weisfeiler-Leman hierarchy of encoded batches. The reference is refinement with a dictionary: a colour is an id
// of its whole content (the relation, the value and the colours of a tuple's places; a k-tuple's colour, the multiset
// or set of what it hears, and what its neighbours hold), so two nodes share an id exactly when the refinement cannot
// tell them apart. The 64-bit colours must give the same classes for every option of the encoder, in both layouts and
// index types, with shared statics and for several lanes per graph.

#include "matrix.hpp"

#include "mymyr/encoding/detail/lanes.hpp"
#include "mymyr/encoding/schema.hpp"
#include "mymyr/encoding/spec.hpp"
#include "mymyr/encoding/wl.hpp"
#include "mymyr/frontend/domain.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <functional>
#include <map>
#include <set>
#include <thread>

using namespace mymyr;
using namespace mymyr::encoding;
namespace em = mymyr::test::encoding_matrix;

namespace
{
using Words = std::vector<u64>;

std::vector<i64> ints(const rl::ArrayBundle& bundle, const char* name)
{
    const rl::ArrayInfo* info = bundle.find(name);
    std::vector<i64> out;
    if (!info)
        return out;
    const std::byte* at = static_cast<const std::byte*>(bundle.data(*info));
    const auto read = [&]<class T>(T v, u64 i)
    {
        std::memcpy(&v, at + i * sizeof(T), sizeof(T));
        out.push_back(static_cast<i64>(v));
    };
    for (u64 i = 0; i < info->elements(); ++i)
        switch (info->dtype)
        {
            case rl::DType::U8: read(u8{}, i); break;
            case rl::DType::I32: read(i32{}, i); break;
            case rl::DType::I64: read(i64{}, i); break;
            default: ADD_FAILURE() << "unexpected dtype of " << name;
        }
    return out;
}

/// The numbers of a value array, 0 and -0 as one.
std::vector<f64> numbers(const rl::ArrayBundle& bundle, const char* name)
{
    const rl::ArrayInfo* info = bundle.find(name);
    std::vector<f64> out;
    for (u64 i = 0; info && i < info->elements(); ++i)
        out.push_back(0.0 + (info->dtype == rl::DType::F64 ? static_cast<const f64*>(bundle.data(*info))[i]
                                                           : static_cast<const f32*>(bundle.data(*info))[i]));
    return out;
}

/// The graphs of a batch as plain lists.
struct Model
{
    struct Tuple
    {
        u32 relation;
        f64 value;
        std::vector<u64> args;  // the entities of the batch
        u64 at;                 // where its colour is stored
    };
    u64 graphs = 0, entities = 0, tuples = 0;  // the tuples with those of the static blocks
    u64 stored = 0;                            // the tuples of the batch's own arrays
    std::vector<u64> role, first;              // per entity; per graph, with the end
    std::vector<i64> dt;                       // per entity: the dt of a history step
    std::vector<std::vector<Tuple>> cells;     // per graph, relation after relation

    Model(const rl::ArrayBundle& b, const EncodingSchema& schema)
    {
        const auto entity_offsets = ints(b, "entity_offsets"), objects = ints(b, "num_objects");
        const auto roles = ints(b, "entity_role"), refs = ints(b, "entity_ref");
        const auto offsets = ints(b, "relation_offsets"), arg_offsets = ints(b, "relation_arg_offsets");
        const auto args = ints(b, "relation_args");
        const auto statics = ints(b, "static_relations"), static_ids = ints(b, "static_task_ids");
        const auto static_offsets = ints(b, "static_offsets"), static_args = ints(b, "static_args");
        const auto static_arg_offsets = ints(b, "static_arg_offsets"), task_ids = ints(b, "task_ids");
        const auto step = ints(b, "history_entity"), step_dt = ints(b, "history_dt");
        const auto values = numbers(b, "numeric_values");
        const u64 R = schema.num_relations();
        graphs = objects.size();
        entities = static_cast<u64>(entity_offsets.back());
        stored = tuples = static_cast<u64>(offsets[graphs * R]);
        cells.resize(graphs);
        first.assign(entity_offsets.begin(), entity_offsets.end());
        dt.assign(entities, 0);
        for (u64 i = 0; i < step.size(); ++i)
            dt[static_cast<u64>(step[i])] = step_dt[i];
        // the values are in the order in which the numeric tuples appear in relation_args
        std::map<u64, usize> value;
        for (u64 s = 0; s < graphs * R; ++s)
            if ((schema.options().layout == Layout::Relation ? s / graphs : s % R) >= schema.first_numeric_relation())
                for (i64 t = offsets[s]; t < offsets[s + 1]; ++t)
                    value.emplace(static_cast<u64>(t), value.size());
        for (u64 g = 0; g < graphs; ++g)
        {
            for (u64 e = first[g]; e < first[g + 1]; ++e)
                role.push_back(!roles.empty()                                ? static_cast<u64>(roles[e])
                               : e - first[g] < static_cast<u64>(objects[g]) ? 0
                                                                             : 8);
            std::vector<std::vector<Tuple>> of(R);
            for (u32 r = 0; r < R; ++r)
            {
                const u32 arity = schema.relation(r).arity;
                const u64 s = schema.options().layout == Layout::Relation ? u64{r} * graphs + g : g * R + r;
                for (u64 t = static_cast<u64>(offsets[s]), a = static_cast<u64>(arg_offsets[s]);
                     t < static_cast<u64>(offsets[s + 1]); ++t, a += arity)
                    of[r].push_back({r, value.contains(t) ? values.at(value.at(t)) : 0.0,
                                     {args.begin() + static_cast<i64>(a), args.begin() + static_cast<i64>(a + arity)},
                                     t});
            }
            if (!statics.empty())
            {
                const u64 block = static_cast<u64>(std::ranges::find(static_ids, task_ids[g]) - static_ids.begin());
                for (u64 k = 0; k < statics.size(); ++k)
                {
                    const u32 r = static_cast<u32>(statics[k]);
                    const auto slots = schema.slot_roles(r);
                    const u64 s = block * statics.size() + k;
                    u64 a = static_cast<u64>(static_arg_offsets[s]);
                    for (i64 t = static_offsets[s]; t < static_offsets[s + 1]; ++t)
                    {
                        Tuple tuple{r, 0.0, {}, tuples++};
                        for (const SlotRole slot : slots)
                        {
                            const i64 local = static_args[a++];
                            u64 e = first[g] + static_cast<u64>(local);
                            if (slot == SlotRole::Predicate)
                                for (e = first[g]; roles[e] != wl::k_virtual_role || refs[e] != local;)
                                    ++e;
                            tuple.args.push_back(e);
                        }
                        of[r].push_back(tuple);
                    }
                }
            }
            for (const auto& cell : of)
                cells[g].insert(cells[g].end(), cell.begin(), cell.end());
        }
    }
};

/// The rows of a call: per round the colours of the graphs, entities and tuples.
struct Rows
{
    std::vector<Words> graph, entity, tuple;
};

/// Refinement with a dictionary, of all graphs of a batch.
class Exact
{
public:
    Exact(const Model& model, const EncodingSchema& schema, const wl::Options& options) : m(model)
    {
        for (const Relation& r : schema.relations())
        {
            const bool lane = std::ranges::contains(options.ignore, "lane:" + std::string(to_string(r.lane)));
            m_used.push_back(!lane && !std::ranges::contains(options.ignore, r.name));
        }
        m_set = options.neighbors == wl::Neighbors::Set;
        const bool history = !std::ranges::contains(options.ignore, std::string("lane:history"));
        const bool dt = !std::ranges::contains(options.ignore, std::string("history_dt"));
        // objects, steps and states are there by themselves, the other entities with a tuple of theirs
        m_there.assign(m.entities, false);
        for (u64 e = 0; e < m.entities; ++e)
            m_there[e] = m.role[e] == 0 || m.role[e] == 7 || (m.role[e] == 5 && history);
        for (const auto& cell : m.cells)
            for (const Model::Tuple& t : cell)
                for (const u64 e : t.args)
                    m_there[e] = m_there[e] || m_used[t.relation];
        m_label.assign(m.entities, 0);
        for (u64 e = 0; e < m.entities; ++e)
            if (m_there[e])
                m_label[e] = id({0, m.role[e], m.role[e] == 5 && dt ? static_cast<u64>(m.dt[e]) : 0});
    }

    /// The rows of level k after 0 .. rounds rounds. Fewer rounds (`rounds` empty): until no graph gets a new colour,
    /// and one more.
    Rows refine(u32 k, std::optional<u32> rounds)
    {
        Rows out;
        std::vector<Graph> graphs;
        for (u64 g = 0; g < m.graphs; ++g)
            graphs.push_back(graph(g, k));
        for (u32 round = 0;; ++round)
        {
            row(graphs, k, out);
            if (rounds && round == *rounds)
                return out;
            bool more = false;
            for (Graph& g : graphs)
            {
                const usize before = std::set(g.color.begin(), g.color.end()).size();
                step(g, k);
                more |= std::set(g.color.begin(), g.color.end()).size() != before;
            }
            if (!rounds && !more)
                rounds = round + 1;
        }
    }

    [[nodiscard]] u64 size(u64 g) const
    {
        return static_cast<u64>(std::count(m_there.begin() + static_cast<i64>(m.first[g]),
                                           m_there.begin() + static_cast<i64>(m.first[g + 1]), true));
    }

private:
    struct Graph
    {
        const std::vector<Model::Tuple>* tuples;
        std::vector<u64> there;
        std::map<u64, u64> number;
        Words color;  // of the k-tuples
    };

    u64 id(const Words& content) { return m_ids.try_emplace(content, m_ids.size() + 1).first->second; }

    Graph graph(u64 g, u32 k)
    {
        Graph out{&m.cells[g], {}, {}, {}};
        for (u64 e = m.first[g]; e < m.first[g + 1]; ++e)
            if (m_there[e])
            {
                out.number[e] = out.there.size();
                out.there.push_back(e);
            }
        const u64 n = out.there.size();
        each(n, k,
             [&](const Words& u)
             {
                 Words content{1, k};
                 for (u32 i = 0; i < k; ++i)
                     for (u32 j = i + 1; j < k; ++j)
                         content.push_back(u[i] == u[j]);
                 for (const u64 e : u)
                     content.push_back(m_label[out.there[e]]);
                 out.color.push_back(id(content));
             });
        return out;
    }

    /// `f(u)` for the k-tuples over 0 .. n - 1 in lexicographic order.
    static void each(u64 n, u32 k, const std::function<void(const Words&)>& f)
    {
        if (n == 0)
            return;
        Words u(k, 0);
        for (;;)
        {
            f(u);
            u32 i = k;
            while (i > 0 && u[i - 1] + 1 == n)
                u[--i] = 0;
            if (i == 0)
                return;
            ++u[i - 1];
        }
    }

    static u64 index(const Words& u, u64 n)
    {
        u64 at = 0;
        for (const u64 e : u)
            at = at * n + e;
        return at;
    }

    u64 tuple_color(const Graph& g, u32 k, const Model::Tuple& t)
    {
        Words content{2, k, t.relation, std::bit_cast<u64>(t.value)};
        each(t.args.size(), k, [&](const Words& q) { content.push_back(g.color[place(g, t, q)]); });
        return id(content);
    }

    static u64 place(const Graph& g, const Model::Tuple& t, const Words& q)
    {
        Words u;
        for (const u64 p : q)
            u.push_back(g.number.at(t.args[p]));
        return index(u, g.there.size());
    }

    void step(Graph& g, u32 k)
    {
        const u64 n = g.there.size();
        std::vector<std::vector<std::pair<u64, u64>>> heard(g.color.size());
        for (const Model::Tuple& t : *g.tuples)
        {
            if (!m_used[t.relation])
                continue;
            const u64 color = tuple_color(g, k, t);
            each(t.args.size(), k,
                 [&](const Words& q) { heard[place(g, t, q)].emplace_back(color, index(q, 256)); });
        }
        Words next;
        each(n, k,
             [&](const Words& u)
             {
                 auto& of = heard[index(u, n)];
                 std::ranges::sort(of);
                 if (m_set)
                     of.erase(std::ranges::unique(of).begin(), of.end());
                 Words content{3, k, g.color[index(u, n)], of.size()};
                 for (const auto& [color, q] : of)
                     content.insert(content.end(), {color, q});
                 if (k > 1)
                 {
                     std::vector<Words> fold;
                     for (u64 w = 0; w < n; ++w)
                     {
                         Words seen;
                         for (u32 j = 0; j < k; ++j)
                         {
                             Words v = u;
                             v[j] = w;
                             seen.push_back(g.color[index(v, n)]);
                         }
                         fold.push_back(seen);
                     }
                     std::ranges::sort(fold);
                     for (const Words& seen : fold)
                         content.insert(content.end(), seen.begin(), seen.end());
                 }
                 next.push_back(id(content));
             });
        g.color = next;
    }

    void row(const std::vector<Graph>& graphs, u32 k, Rows& out)
    {
        Words graph, entity(m.entities, 0), tuple(m.tuples, 0);
        for (const Graph& g : graphs)
        {
            Words nodes = g.color, loose;
            const u64 n = g.there.size();
            for (u64 e = 0; e < n; ++e)
                entity[g.there[e]] = g.color[index(Words(k, e), n)];
            for (const Model::Tuple& t : *g.tuples)
                if (m_used[t.relation])
                {
                    tuple[t.at] = tuple_color(g, k, t);
                    if (t.args.empty())
                        loose.push_back(tuple[t.at]);
                }
            std::ranges::sort(nodes);
            std::ranges::sort(loose);
            nodes.insert(nodes.begin(), {4, k, nodes.size()});
            nodes.insert(nodes.end(), loose.begin(), loose.end());
            graph.push_back(id(nodes));
        }
        out.graph.push_back(graph);
        out.entity.push_back(entity);
        out.tuple.push_back(tuple);
    }

    const Model& m;
    bool m_set = false;
    std::vector<bool> m_used, m_there;
    Words m_label;
    std::map<Words, u64> m_ids;
};

/// Whether two labellings put the same nodes together, 0 with 0.
bool same_classes(std::span<const u64> a, std::span<const u64> b)
{
    std::map<u64, u64> forth{{0, 0}}, back{{0, 0}};
    if (a.size() != b.size())
        return false;
    for (usize i = 0; i < a.size(); ++i)
        if (forth.try_emplace(a[i], b[i]).first->second != b[i] || back.try_emplace(b[i], a[i]).first->second != a[i])
            return false;
    return true;
}

Rows refine(const wl::Rule& rule, const wl::BatchArrays& batch, ThreadPool& pool, u32 k, u32 rounds,
            const wl::Limits& limits = {})
{
    // what the call leaves unwritten would stay 7
    Words graph((rounds + 1) * batch.graph_extent, 7), entity((rounds + 1) * batch.entities, 7),
        tuple((rounds + 1) * batch.tuples, 7);
    wl::refine(rule, batch, pool, k, rounds, limits, graph.data(), entity.data(), tuple.data());
    Rows out;
    const auto cut = [&](const Words& all, u64 extent)
    {
        std::vector<Words> rows;
        for (u64 i = 0; i <= rounds; ++i)
            rows.emplace_back(all.begin() + static_cast<i64>(i * extent),
                              all.begin() + static_cast<i64>((i + 1) * extent));
        return rows;
    };
    out.graph = cut(graph, batch.graph_extent);
    out.entity = cut(entity, batch.entities);
    out.tuple = cut(tuple, batch.tuples);
    return out;
}

struct Stable
{
    Words graph, entity, tuple;
    std::vector<i32> round;
    bool operator==(const Stable&) const = default;
};

Stable stable(const wl::Rule& rule, const wl::BatchArrays& batch, ThreadPool& pool, u32 k,
              const wl::Limits& limits = {}, std::span<const u8> graphs = {})
{
    Stable out{Words(batch.graph_extent, 7), Words(batch.entities, 7), Words(batch.tuples, 7),
               std::vector<i32>(k == 1 ? batch.graph_extent : 0, 7)};
    wl::stable(rule, batch, pool, k, limits, graphs, out.graph.data(), out.entity.data(), out.tuple.data(),
               k == 1 ? out.round.data() : nullptr);
    return out;
}

wl::Options ignoring(std::vector<std::string> names, wl::Neighbors neighbors = wl::Neighbors::Multiset)
{
    return {std::move(names), neighbors};
}

void expect_invalid(const std::function<void()>& call, const std::string& fragment)
{
    try
    {
        call();
        ADD_FAILURE() << "accepted, expected: " << fragment;
    }
    catch (const std::invalid_argument& error)
    {
        const std::string what = error.what();
        EXPECT_TRUE(what.starts_with("mymyr: wl: ")) << what;
        EXPECT_NE(what.find(fragment), std::string::npos) << what;
    }
}

// ------------------------------------------------------------------------------------------------ the hash

/// The graph of the facts of `on` in the initial state of a task, a definition with this relation alone.
struct OnGraph
{
    std::shared_ptr<const rl::TaskTable> table;
    std::shared_ptr<const FlatEncoder> encoder;
    std::shared_ptr<const rl::ArrayBundle> bundle;
    wl::BatchArrays batch;
    std::shared_ptr<const wl::Rule> rule;

    explicit OnGraph(const std::string& init, const std::string& objects = "a b")
    {
        const auto domain = frontend::Domain::from_string(
            "(define (domain d) (:requirements :strips) (:predicates (on ?x ?y)) (:action flip :parameters (?x ?y)"
            " :precondition (on ?x ?y) :effect (and (not (on ?x ?y)) (on ?y ?x))))");
        const auto task = Task::create(*domain->instantiate_string(
            "(define (problem p) (:domain d) (:objects " + objects + ") (:init " + init + ") (:goal (on b a)))"));
        EncodingSpec spec;
        const Facts on = spec.facts({"on", 2});
        spec.relation("on", on, on.objects());
        table = rl::TaskTable::single(task);
        encoder = FlatEncoder::create(table, spec);
        bundle = encoder->encode(em::input_of(test::random_walk(*table, 0, 1, 0)));
        batch = wl::BatchArrays::of(*bundle, encoder->schema());
        rule = wl::Rule::create(encoder->schema());
    }
};

TEST(Wl, TheHashIsVersionOne)
{
    EXPECT_EQ(wl::k_hash_version, 1u);
    EXPECT_EQ(wl::name_color("role", "object"), 0x564239df43e7de64u);
    EXPECT_EQ(wl::name_color("relation", "on"), 0xb58022e181d192a6u);
    ThreadPool pool(1);
    const OnGraph one("(on a b)");
    const Rows first = refine(*one.rule, one.batch, pool, 1, 1);
    EXPECT_EQ(first.graph, (std::vector<Words>{{0xc6302bfaefa08879}, {0x61ae2e54d83a4091}}));
    EXPECT_EQ(first.entity, (std::vector<Words>{{0x564239df43e7de64, 0x564239df43e7de64},
                                                {0x336d4d940a123d50, 0x0d28586e4ff78d2d}}));
    EXPECT_EQ(first.tuple, (std::vector<Words>{{0x3a9c28c5ab9e8a5c}, {0xb879b51f2e848088}}));
    const Rows second = refine(*one.rule, one.batch, pool, 2, 1);
    EXPECT_EQ(second.graph, (std::vector<Words>{{0x5f55b67483bf6ee0}, {0x3daca7d9eb34dc13}}));
    EXPECT_EQ(second.entity, (std::vector<Words>{{0xf45d96e52205f81c, 0xf45d96e52205f81c},
                                                 {0x95707265cec131ad, 0x73321e2b31a4324e}}));
    EXPECT_EQ(second.tuple, (std::vector<Words>{{0x410c1e1c45298b52}, {0x0cdad97b7b2362e5}}));
    EXPECT_EQ(stable(*one.rule, one.batch, pool, 1),
              (Stable{{0xbe624de0fabce9b7}, {0x0e375b3b65046df7, 0xac8986f685db93b2}, {0x2fd7378f622e416b}, {1}}));
    EXPECT_EQ(stable(*one.rule, one.batch, pool, 2),
              (Stable{{0xd66e03c4f8378681}, {0x82d6a025565156ba, 0x886de2f62a1f1379}, {0xbfeba223527a3cba}, {}}));
    EXPECT_EQ(stable(*one.rule, one.batch, pool, 3),
              (Stable{{0x2de3c30d71d08d04}, {0xefc1249c3e583f2d, 0x9ac0380dc4a2955d}, {0x0820eec9535bef83}, {}}));
    // two entities that no level tells apart
    const OnGraph loop("(on a b) (on b a)");
    EXPECT_EQ(stable(*loop.rule, loop.batch, pool, 2),
              (Stable{{0x10708d0716958b43}, Words(2, 0x5642c615f2277666), Words(2, 0xc1ce62b238651809), {}}));
    EXPECT_EQ(stable(*loop.rule, loop.batch, pool, 3),
              (Stable{{0xff406c297fa795d5}, Words(2, 0x54d95d8a9d8d7b61), Words(2, 0x6eca3cca91b5d8ea), {}}));
}

// ------------------------------------------------------------------------------------------------ level 1

/// Every configuration of the matrix over every table of the corpus.
void for_each_batch(const std::function<void(const em::Corpus&, const em::Batch&, const em::Config&)>& f)
{
    for (const auto& c : em::corpus())
    {
        const bool wide = std::string_view(c.name) == "wide";
        auto batch = em::make_batch(c.table, wide ? 6 : 20, c.walk, 13);
        em::add_layered_rows(batch, 3, 4, 14);
        for (const em::Config& config : em::configs())
            f(c, batch, config);
        for (em::Config config : em::layered_configs())
        {
            config.inputs.constants = false;
            f(c, batch, config);
        }
    }
}

/// The colours of the batch's own tuples: those of the static blocks have no place in a call's rows.
void drop_static(const Model& model, std::vector<Words>& tuple)
{
    for (Words& row : tuple)
        row.resize(model.stored);
}

void expect_same(const Rows& a, const Rows& b)
{
    ASSERT_EQ(a.graph.size(), b.graph.size());
    for (usize i = 0; i < a.graph.size(); ++i)
    {
        ASSERT_TRUE(same_classes(a.graph[i], b.graph[i])) << "graphs, round " << i;
        ASSERT_TRUE(same_classes(a.entity[i], b.entity[i])) << "entities, round " << i;
        ASSERT_TRUE(same_classes(a.tuple[i], b.tuple[i])) << "tuples, round " << i;
    }
}

/// Compares refine and stable of level k with the dictionary.
void compare(const rl::ArrayBundle& bundle, const EncodingSchema& schema, const wl::Options& options, u32 k, u32 rounds,
             ThreadPool& pool)
{
    const Model model(bundle, schema);
    const auto batch = wl::BatchArrays::of(bundle, schema);
    const auto rule = wl::Rule::create(schema, options);
    Exact exact(model, schema, options);
    Rows reference = exact.refine(k, rounds);
    drop_static(model, reference.tuple);
    expect_same(refine(*rule, batch, pool, k, rounds), reference);
    // a stable colour holds that of the graph
    Rows last = exact.refine(k, std::nullopt);
    drop_static(model, last.tuple);
    const Stable got = stable(*rule, batch, pool, k);
    ASSERT_TRUE(same_classes(got.graph, last.graph.back()));
    std::map<std::pair<u64, u64>, u64> joined;
    const auto own = [&](Words colors, const std::function<u64(u64)>& graph_of)
    {
        const Words& graph = last.graph.back();
        for (u64 i = 0; i < colors.size(); ++i)
            if (colors[i] != 0)
                colors[i] = joined.try_emplace({graph[graph_of(i)], colors[i]}, joined.size() + 1).first->second;
        return colors;
    };
    std::vector<u64> tuple_graph(model.stored);
    for (u64 g = 0; g < model.graphs; ++g)
        for (const Model::Tuple& t : model.cells[g])
            if (t.at < model.stored)
                tuple_graph[t.at] = g;
    ASSERT_TRUE(same_classes(got.entity, own(last.entity.back(),
                                             [&](u64 e)
                                             {
                                                 return static_cast<u64>(std::ranges::upper_bound(model.first, e) -
                                                                         model.first.begin() - 1);
                                             })));
    ASSERT_TRUE(same_classes(got.tuple, own(last.tuple.back(), [&](u64 t) { return tuple_graph[t]; })));
    if (k > 1)
        return;
    for (u64 g = 0; g < model.graphs; ++g)
    {
        // the first round with as many colours in the graph as in the end
        const auto count = [&](u64 round)
        {
            return std::set(last.entity[round].begin() + static_cast<i64>(model.first[g]),
                            last.entity[round].begin() + static_cast<i64>(model.first[g + 1]))
                .size();
        };
        i32 round = 0;
        while (count(static_cast<u64>(round)) != count(last.entity.size() - 1))
            ++round;
        ASSERT_EQ(got.round[g], round) << "graph " << g;
    }
}

TEST(Wl, TheFirstLevelHasTheClassesOfExactRefinement)
{
    ThreadPool pool(1);
    u64 compared = 0;
    for_each_batch(
        [&](const em::Corpus& c, const em::Batch& rows, const em::Config& config)
        {
            FlatOptions options = config.options;
            options.include_actions = compared % 3 == 0;  // the relations of the actions without tuples change nothing
            const auto encoder = FlatEncoder::create(rows.table, options);
            const auto batch = encoder->encode(em::host_input(rows, rows.count, config.inputs));
            for (const auto neighbors : {wl::Neighbors::Multiset, wl::Neighbors::Set})
                for (const std::vector<std::string>& ignore :
                     {std::vector<std::string>{}, {"lane:static", "lane:goal"}, {"lane:history"}, {"history_dt"}})
                {
                    if (!options.history && !ignore.empty() && ignore[0].contains("history"))
                        continue;
                    SCOPED_TRACE(::testing::Message() << c.name << " " << config.name << " " << to_string(neighbors)
                                                      << (ignore.empty() ? "" : " without " + ignore[0]));
                    compare(*batch, encoder->schema(), ignoring(ignore, neighbors), 1, 3, pool);
                    if (::testing::Test::HasFatalFailure())
                        return;
                    ++compared;
                }
        });
    EXPECT_GT(compared, 400u);
}

TEST(Wl, ValuesOfNumericTuplesAreSeen)
{
    ThreadPool pool(1);
    for (const auto& c : em::numeric_corpus())
        for (const auto layout : {Layout::Graph, Layout::Relation})
        {
            SCOPED_TRACE(::testing::Message() << c.name << " " << to_string(layout));
            FlatOptions options = test::encoder_options();
            options.layout = layout;
            const auto encoder = FlatEncoder::create(c.table, options);
            const auto rows = em::walk_rows(*c.table, 8, 3);
            const auto bundle = encoder->encode(em::input_of(rows));
            ASSERT_LT(encoder->schema().first_numeric_relation(), encoder->schema().num_relations());
            compare(*bundle, encoder->schema(), {}, 1, 3, pool);
            const auto batch = wl::BatchArrays::of(*bundle, encoder->schema());
            const auto without = wl::Rule::create(encoder->schema(), ignoring({"numeric_values"}));
            const Stable seen = stable(*wl::Rule::create(encoder->schema()), batch, pool, 1);
            const Stable blind = stable(*without, batch, pool, 1);
            EXPECT_GT(std::set(seen.graph.begin(), seen.graph.end()).size(),
                      std::set(blind.graph.begin(), blind.graph.end()).size());
        }
}

/// The colours of each graph's tuples in graph-major order, for batches that store them in another order.
Words in_graph_order(const Model& m, const Words& colors)
{
    Words out;
    for (const auto& cell : m.cells)
        for (const Model::Tuple& t : cell)
            if (t.at < m.stored)
                out.push_back(colors[t.at]);
    return out;
}

TEST(Wl, ColorsDoNotDependOnHowABatchIsStored)
{
    ThreadPool pool(1);
    for_each_batch(
        [&](const em::Corpus& c, const em::Batch& rows, const em::Config& config)
        {
            for (const auto neighbors : {wl::Neighbors::Multiset, wl::Neighbors::Set})
            {
                std::map<Statics, std::vector<Words>> tuples;
                std::vector<Words> reference;
                for (const auto statics : {Statics::Repeat, Statics::Shared})
                    for (const auto layout : {Layout::Graph, Layout::Relation})
                        for (const auto index : {IndexType::I32, IndexType::I64})
                        {
                            FlatOptions options = em::with(config.options, layout, index);
                            options.statics = statics;
                            SCOPED_TRACE(::testing::Message() << c.name << " " << config.name << " "
                                                              << to_string(neighbors) << " " << to_string(layout)
                                                              << " " << to_string(index) << " "
                                                              << to_string(statics));
                            const auto encoder = FlatEncoder::create(rows.table, options);
                            const auto bundle = encoder->encode(em::host_input(rows, rows.count, config.inputs));
                            const auto batch = wl::BatchArrays::of(*bundle, encoder->schema());
                            const auto rule = wl::Rule::create(encoder->schema(), ignoring({}, neighbors));
                            const Rows rounds = refine(*rule, batch, pool, 1, 2);
                            const Stable last = stable(*rule, batch, pool, 1);
                            const Model model(*bundle, encoder->schema());
                            std::vector<Words> got = rounds.graph, own;
                            got.insert(got.end(), rounds.entity.begin(), rounds.entity.end());
                            got.push_back(last.graph);
                            got.push_back(last.entity);
                            for (const Words& row : rounds.tuple)
                                own.push_back(in_graph_order(model, row));
                            own.push_back(in_graph_order(model, last.tuple));
                            if (reference.empty())
                                reference = got;
                            ASSERT_EQ(got, reference);
                            ASSERT_EQ(own, tuples.try_emplace(statics, own).first->second);
                        }
            }
        });
}

// The lanes of a group as threads: what a device runs, with the group functions made of a barrier.
struct Crew
{
    explicit Crew(u32 lanes) : barrier(lanes), values(lanes, 0) {}
    std::barrier<> barrier;
    Words values;
};
struct CrewGroup
{
    Crew* crew;
    u32 mine;
    u32 lane() const { return mine; }
    u32 size() const { return static_cast<u32>(crew->values.size()); }
    void sync() const { crew->barrier.arrive_and_wait(); }
    template<class T>
    T sum(T x) const
    {
        T total = 0;
        (void)exclusive_scan(x, total);
        return total;
    }
    template<class T>
    T exclusive_scan(T x, T& total) const
    {
        crew->values[mine] = x;
        sync();
        T before = 0;
        total = 0;
        for (u32 k = 0; k < size(); ++k)
        {
            before += k < mine ? static_cast<T>(crew->values[k]) : T{0};
            total += static_cast<T>(crew->values[k]);
        }
        sync();
        return before;
    }
};
struct AtomicMemory
{
    void add(u64& at, u64 x) const { std::atomic_ref(at).fetch_add(x, std::memory_order_relaxed); }
    void mark(u64& at, u64 bits) const { std::atomic_ref(at).fetch_or(bits, std::memory_order_relaxed); }
    u64 load(u64& at) const { return std::atomic_ref(at).load(std::memory_order_relaxed); }
    u64 exchange(u64& at, u64 expected, u64 value) const
    {
        std::atomic_ref(at).compare_exchange_strong(expected, value);
        return expected;
    }
};

/// Adds the colours up, so that a node that two lanes report has the sum of two colours.
struct AddingSink
{
    const wl::BatchArrays& batch;
    Rows& rows;
    Stable& last;
    u64 g;

    static void put(u64& at, u64 color) { std::atomic_ref(at).fetch_add(color, std::memory_order_relaxed); }
    void graph(u32 round, u64 color) const { put(rows.graph[round][g], color); }
    void entity(u32 round, u64 e, u64 color) const { put(rows.entity[round][e], color); }
    void tuple(u32 round, u64 t, u64 color) const { put(rows.tuple[round][t], color); }
};
struct AddingStableSink
{
    Stable& last;
    u64 g;

    void graph(u64 color, i32 round, bool) const
    {
        AddingSink::put(last.graph[g], color);
        std::atomic_ref(last.round[g]).fetch_add(round);
    }
    void entity(u64 e, u64 color) const { AddingSink::put(last.entity[e], color); }
    void tuple(u64 t, u64 color) const { AddingSink::put(last.tuple[t], color); }
};

TEST(Wl, SeveralLanesPerGraphGiveTheColorsOfOne)
{
    ThreadPool pool(1);
    for (const auto& c : em::corpus())
    {
        const bool wide = std::string_view(c.name) == "wide";
        auto rows = em::make_batch(c.table, wide ? 4 : 10, c.walk, 5);
        em::add_layered_rows(rows, 3, 4, 6);
        auto configs = em::layered_configs();
        configs.push_back(em::configs()[4]);
        for (const em::Config& config : configs)
        {
            FlatOptions options = config.options;
            if (config.options.history_max_steps)
                options.statics = Statics::Shared;
            em::Inputs inputs = config.inputs;
            inputs.constants = false;
            const auto encoder = FlatEncoder::create(rows.table, options);
            const auto bundle = encoder->encode(em::host_input(rows, rows.count, inputs));
            const auto batch = wl::BatchArrays::of(*bundle, encoder->schema());
            const auto& view = batch.narrow;
            for (const auto neighbors : {wl::Neighbors::Multiset, wl::Neighbors::Set})
            {
                const auto rule = wl::Rule::create(encoder->schema(), ignoring({}, neighbors));
                const Rows reference = refine(*rule, batch, pool, 1, 2);
                const Stable final_reference = stable(*rule, batch, pool, 1);
                for (const u32 lanes : {3u, 8u})
                {
                    SCOPED_TRACE(::testing::Message() << c.name << " " << config.name << " " << to_string(neighbors)
                                                      << " lanes " << lanes);
                    const u64 E = batch.entities;
                    const u64 args = bundle->find("relation_args")->elements() +
                                     (bundle->find("static_args") ? bundle->find("static_args")->elements() : 0);
                    std::vector<wl::Cell<i32>> cells(view.relations + view.static_relations);
                    Words color(E), next(E), message(args), slot(2 * std::max(args, E), 0);
                    Rows got{std::vector(3, Words(batch.graphs, 0)), std::vector(3, Words(E, 0)),
                             std::vector(3, Words(batch.tuples, 0))};
                    Stable last{Words(batch.graphs, 0), Words(E, 0), Words(batch.tuples, 0),
                                std::vector<i32>(batch.graphs, 0)};
                    Crew crew(lanes);
                    std::vector<std::jthread> threads;
                    for (u32 lane = 0; lane < lanes; ++lane)
                        threads.emplace_back(
                            [&, lane]
                            {
                                const CrewGroup group{&crew, lane};
                                // the epochs go on from graph to graph
                                wl::Scratch<i32> scratch{cells.data(),   color.data(), next.data(),
                                                         message.data(), slot.data(),  1};
                                for (u64 g = 0; g < batch.graphs; ++g)
                                {
                                    AddingSink sink{batch, got, last, g};
                                    wl::refine_graph(rule->view(), view, g, 2, true, group, AtomicMemory{}, scratch,
                                                     sink);
                                    group.sync();
                                    AddingStableSink stable_sink{last, g};
                                    wl::stable_graph(rule->view(), view, g, ~u32{0}, true, group, AtomicMemory{},
                                                     scratch, stable_sink);
                                    group.sync();
                                }
                            });
                    threads.clear();
                    ASSERT_EQ(got.graph, reference.graph);
                    ASSERT_EQ(got.entity, reference.entity);
                    ASSERT_EQ(got.tuple, reference.tuple);
                    ASSERT_EQ(last, final_reference);
                }
            }
        }
    }
}

TEST(Wl, TooFewRoundsGiveNoColors)
{
    ThreadPool pool(1);
    const auto rows = em::make_batch(em::table_of("blocks", {"smedium", "probBLOCKS-8-0"}), 40, true, 3);
    const auto encoder = FlatEncoder::create(rows.table, test::encoder_options());
    const auto bundle = encoder->encode(em::host_input(rows, rows.count, {}));
    const auto batch = wl::BatchArrays::of(*bundle, encoder->schema());
    const auto rule = wl::Rule::create(encoder->schema());
    const Model model(*bundle, encoder->schema());
    const Stable all = stable(*rule, batch, pool, 1);
    const i32 most = *std::ranges::max_element(all.round);
    ASSERT_GT(most, 1);
    for (u32 rounds = 1; rounds <= static_cast<u32>(most) + 1; ++rounds)
    {
        const Stable got = stable(*rule, batch, pool, 1, {rounds, 0});
        for (u64 g = 0; g < batch.graphs; ++g)
        {
            const bool found = all.round[g] + 1 <= static_cast<i32>(rounds);
            EXPECT_EQ(got.graph[g], found ? all.graph[g] : 0);
            EXPECT_EQ(got.round[g], found ? all.round[g] : -1);
            for (u64 e = model.first[g]; e < model.first[g + 1]; ++e)
                ASSERT_EQ(got.entity[e], found ? all.entity[e] : 0);
            for (const Model::Tuple& t : model.cells[g])
                ASSERT_EQ(got.tuple[t.at], found ? all.tuple[t.at] : 0);
        }
    }
}

TEST(Wl, UnusedCapacityHasNoColor)
{
    // the arrays of a batch with capacities: 3 live graphs, the offsets past them and the tails as a buffer leaves them
    ThreadPool pool(1);
    auto rows = em::make_batch(em::table_of("blocks", {"smedium", "probBLOCKS-8-0"}), 3, true, 3);
    const auto encoder = FlatEncoder::create(rows.table, test::encoder_options());
    const auto bundle = encoder->encode(em::host_input(rows, rows.count, {}));
    const u64 E = bundle->find("entity_role")->elements(), R = encoder->schema().num_relations();
    rl::ArrayBundle::Builder build;
    const auto grown = [&](const char* name, u64 extent, i32 tail)
    {
        std::vector<i32> out;
        for (const i64 v : ints(*bundle, name))
            out.push_back(static_cast<i32>(v));
        out.resize(extent, tail);
        return out;
    };
    build.add("num_objects", rl::DType::I32, {5}, grown("num_objects", 5, 0));
    build.add("entity_offsets", rl::DType::I32, {6}, grown("entity_offsets", 6, 0));
    std::vector<u8> role(E + 9, 0xa5);
    for (u64 e = 0; e < E; ++e)
        role[e] = static_cast<u8>(ints(*bundle, "entity_role")[e]);
    build.add("entity_role", rl::DType::U8, {static_cast<i64>(E + 9)}, role);
    build.add("entity_ref", rl::DType::I32, {static_cast<i64>(E + 9)}, grown("entity_ref", E + 9, 0x7a7a7a7a));
    build.add("relation_offsets", rl::DType::I32, {static_cast<i64>(5 * R + 1)},
              grown("relation_offsets", 5 * R + 1, 0));
    build.add("relation_arg_offsets", rl::DType::I32, {static_cast<i64>(5 * R + 1)},
              grown("relation_arg_offsets", 5 * R + 1, 0));
    const u64 A = bundle->find("relation_args")->elements();
    build.add("relation_args", rl::DType::I32, {static_cast<i64>(A + 40)}, grown("relation_args", A + 40, 0x7a7a7a7a));
    build.scalar("num_graphs", 3);
    const auto padded = build.build();
    const auto live = wl::BatchArrays::of(*bundle, encoder->schema());
    const auto batch = wl::BatchArrays::of(padded, encoder->schema());
    EXPECT_EQ(batch.graphs, 3u);
    EXPECT_EQ(batch.graph_extent, 5u);
    EXPECT_EQ(batch.entities, E + 9);
    EXPECT_EQ(batch.tuples, live.tuples);
    for (const u32 k : {1u, 2u})
    {
        const auto rule = wl::Rule::create(encoder->schema());
        Stable expected = stable(*rule, live, pool, k);
        expected.graph.resize(5, 0);
        expected.entity.resize(E + 9, 0);
        expected.round.resize(k == 1 ? 5 : 0, -1);
        EXPECT_EQ(stable(*rule, batch, pool, k), expected);
        Rows rounds = refine(*rule, live, pool, k, 2);
        for (Words& row : rounds.graph)
            row.resize(5, 0);
        for (Words& row : rounds.entity)
            row.resize(E + 9, 0);
        const Rows got = refine(*rule, batch, pool, k, 2);
        EXPECT_EQ(got.graph, rounds.graph);
        EXPECT_EQ(got.entity, rounds.entity);
        EXPECT_EQ(got.tuple, rounds.tuple);
    }
}

// ------------------------------------------------------------------------------------------------ levels 2 and 3

TEST(WlTuples, TheUpperLevelsHaveTheClassesOfExactRefinement)
{
    ThreadPool pool(1);
    u64 compared = 0;
    for (const auto& [name, problems] : std::vector<std::pair<std::string, std::vector<std::string>>>{
             {"features", {"p01", "p02", "p03", "p04"}},
             {"goals", {"conjunctive", "forall", "or"}},
             {"gripper", {"p01"}}})
    {
        auto rows = em::make_batch(em::table_of(name, problems), 8, true, 13);
        em::add_layered_rows(rows, 1, 2, 14);
        auto configs = em::configs();
        for (const em::Config& config : em::layered_configs())
            if (config.options.max_goal_level <= 1)
                configs.push_back(config);
        for (const em::Config& config : configs)
            for (const auto statics : {Statics::Repeat, Statics::Shared})
            {
                FlatOptions options = config.options;
                options.statics = statics;
                em::Inputs inputs = config.inputs;
                inputs.constants = false;
                const auto encoder = FlatEncoder::create(rows.table, options);
                const auto batch = encoder->encode(em::host_input(rows, rows.count, inputs));
                const Model model(*batch, encoder->schema());
                u64 largest = 0;
                for (u64 g = 0; g < model.graphs; ++g)
                    largest = std::max(largest, model.first[g + 1] - model.first[g]);
                for (const u32 k : {2u, 3u})
                {
                    if (largest > (k == 2 ? 24u : 9u))
                        continue;
                    SCOPED_TRACE(::testing::Message() << name << " " << config.name << " " << to_string(statics)
                                                      << " k=" << k);
                    compare(*batch, encoder->schema(), {}, k, 2, pool);
                    if (HasFatalFailure())
                        return;
                    ++compared;
                }
            }
    }
    EXPECT_GT(compared, 60u);
}

TEST(WlTuples, OnlyTheGraphsAskedForAreRefined)
{
    ThreadPool pool(1);
    const auto rows = em::make_batch(em::table_of("gripper", {"p01", "p02"}), 12, true, 3);
    const auto encoder = FlatEncoder::create(rows.table, test::encoder_options());
    const auto bundle = encoder->encode(em::host_input(rows, rows.count, {}));
    const auto batch = wl::BatchArrays::of(*bundle, encoder->schema());
    const auto rule = wl::Rule::create(encoder->schema());
    const Model model(*bundle, encoder->schema());
    std::vector<u8> asked(batch.graphs);
    for (u64 g = 0; g < batch.graphs; ++g)
        asked[g] = g % 3 == 1;
    for (const u32 k : {1u, 2u})
    {
        const Stable all = stable(*rule, batch, pool, k), some = stable(*rule, batch, pool, k, {}, asked);
        for (u64 g = 0; g < batch.graphs; ++g)
        {
            EXPECT_EQ(some.graph[g], asked[g] ? all.graph[g] : 0);
            if (k == 1)
            {
                EXPECT_EQ(some.round[g], asked[g] ? all.round[g] : -1);
            }
            for (u64 e = model.first[g]; e < model.first[g + 1]; ++e)
                EXPECT_EQ(some.entity[e], asked[g] ? all.entity[e] : 0);
            for (const Model::Tuple& t : model.cells[g])
                EXPECT_EQ(some.tuple[t.at], asked[g] ? all.tuple[t.at] : 0);
        }
    }
    asked.pop_back();
    expect_invalid([&] { (void)stable(*rule, batch, pool, 1, {}, asked); }, "11 flags for 12 graphs");
}

TEST(WlTuples, AGraphAboveTheLimitIsNamed)
{
    ThreadPool one(1), four(4);
    const auto rows = em::make_batch(em::table_of("gripper", {"p01", "p02"}), 60, true, 3);
    const auto encoder = FlatEncoder::create(rows.table, test::encoder_options());
    const auto bundle = encoder->encode(em::host_input(rows, rows.count, {}));
    const auto batch = wl::BatchArrays::of(*bundle, encoder->schema());
    const auto rule = wl::Rule::create(encoder->schema());
    const Model model(*bundle, encoder->schema());
    const u64 small = model.first[1] - model.first[0];
    u64 g = 0;
    while (model.first[g + 1] - model.first[g] <= small)
        ++g;
    const u64 n = model.first[g + 1] - model.first[g];
    const std::string why = "graph " + std::to_string(g) + " has " + std::to_string(n) +
                            " entities, k=2 takes graphs of up to " + std::to_string(small) +
                            ": take a smaller k, leave relations out with ignore=, or raise max_entities=";
    for (ThreadPool* pool : {&one, &four})
    {
        expect_invalid([&] { (void)refine(*rule, batch, *pool, 2, 1, {{}, small}); }, why);
        expect_invalid([&] { (void)stable(*rule, batch, *pool, 2, {{}, small}); }, why);
    }
    EXPECT_NO_THROW((void)stable(*rule, batch, four, 2, {{}, n}));
    // a graph whose entities all differ below the level is of any size
    const OnGraph settled("(on a b)"), loop("(on a b) (on b a)");
    EXPECT_NO_THROW((void)stable(*settled.rule, settled.batch, one, 3, {{}, 1}));
    expect_invalid([&] { (void)stable(*loop.rule, loop.batch, one, 3, {{}, 1}); }, "graph 0 has 2 entities, k=2 takes");
    expect_invalid([&] { (void)refine(*settled.rule, settled.batch, one, 3, 1, {{}, 1}); },
                   "graph 0 has 2 entities, k=3 takes");
}

TEST(Wl, ThreadsGiveTheResultsOfOne)
{
    ThreadPool one(1), four(4);
    const auto rows = em::make_batch(em::table_of("gripper", {"p01", "p02"}), 3000, true, 3);
    const auto encoder = FlatEncoder::create(rows.table, test::encoder_options());
    const auto bundle = encoder->encode(em::host_input(rows, rows.count, {}));
    const auto batch = wl::BatchArrays::of(*bundle, encoder->schema());
    for (const auto neighbors : {wl::Neighbors::Multiset, wl::Neighbors::Set})
        for (const u32 k : {1u, 2u})
        {
            if (k > 1 && neighbors == wl::Neighbors::Set)
                continue;
            const auto rule = wl::Rule::create(encoder->schema(), ignoring({}, neighbors));
            EXPECT_EQ(stable(*rule, batch, one, k), stable(*rule, batch, four, k));
            const Rows a = refine(*rule, batch, one, k, 2), b = refine(*rule, batch, four, k, 2);
            EXPECT_EQ(a.graph, b.graph);
            EXPECT_EQ(a.entity, b.entity);
            EXPECT_EQ(a.tuple, b.tuple);
        }
    EXPECT_EQ(wl::threads_for(1, 256, 8), 1u);
    EXPECT_EQ(wl::threads_for(1, 257, 8), 2u);
    EXPECT_EQ(wl::threads_for(2, 3, 8), 3u);
    EXPECT_EQ(wl::threads_for(3, 0, 8), 1u);
}

TEST(Wl, CallsRefuseWhatNoLevelReads)
{
    ThreadPool pool(1);
    const OnGraph on("(on a b)");
    const auto set = wl::Rule::create(on.encoder->schema(), ignoring({}, wl::Neighbors::Set));
    for (const u32 k : {0u, 4u})
        expect_invalid([&] { (void)refine(*on.rule, on.batch, pool, k, 1); },
                       "k must be 1, 2 or 3, got " + std::to_string(k));
    expect_invalid([&] { (void)refine(*set, on.batch, pool, 2, 1); }, "neighbors='set' is for k=1, got k=2");
    expect_invalid([&] { (void)stable(*set, on.batch, pool, 3); }, "neighbors='set' is for k=1, got k=3");
    expect_invalid([&] { (void)stable(*on.rule, on.batch, pool, 2, {4, 0}); }, "max_rounds is for k=1, got k=2");
    expect_invalid([&] { (void)stable(*on.rule, on.batch, pool, 1, {0, 0}); }, "max_rounds must be at least 1");
}

// ------------------------------------------------------------------------------------------------ one graph up to
// names

TEST(WlSameGraph, TwoGraphsAreOneExactlyIfAMappingMakesThemSo)
{
    ThreadPool pool(1);
    const auto rows = em::make_batch(em::table_of("blocks", {"smedium"}), 60, true, 3);
    FlatOptions options = test::encoder_options();
    options.goal_derivations = {GoalDerivation::Plain};
    const auto encoder = FlatEncoder::create(rows.table, options);
    const auto bundle = encoder->encode(em::host_input(rows, rows.count, {}));
    const auto batch = wl::BatchArrays::of(*bundle, encoder->schema());
    const auto rule = wl::Rule::create(encoder->schema());
    const Stable first = stable(*rule, batch, pool, 1);
    using Kind = wl::Item::Kind;
    u64 one = 0, two = 0;
    for (u64 g = 0; g < batch.graphs; ++g)
        for (u64 h = 0; h < batch.graphs; ++h)
        {
            const i32 same = wl::same_graph(*rule, batch, {g, Kind::Graph, 0}, batch, {h, Kind::Graph, 0});
            ASSERT_NE(same, -1);
            if (same == 1)
            {
                ASSERT_EQ(first.graph[g], first.graph[h]);
            }
            (same ? one : two) += 1;
        }
    EXPECT_GT(one, batch.graphs);
    EXPECT_GT(two, 0u);

    // the entities of a loop are one up to names, those of an arrow are not
    const OnGraph loop("(on a b) (on b a)"), arrow("(on a b)");
    EXPECT_EQ(wl::same_graph(*loop.rule, loop.batch, {0, Kind::Entity, 0}, loop.batch, {0, Kind::Entity, 1}), 1);
    EXPECT_EQ(wl::same_graph(*loop.rule, loop.batch, {0, Kind::Tuple, 0}, loop.batch, {0, Kind::Tuple, 1}), 1);
    EXPECT_EQ(wl::same_graph(*arrow.rule, arrow.batch, {0, Kind::Entity, 0}, arrow.batch, {0, Kind::Entity, 1}), 0);
    EXPECT_EQ(wl::same_graph(*arrow.rule, arrow.batch, {0, Kind::Entity, 0}, arrow.batch, {0, Kind::Entity, 0}), 1);
    EXPECT_EQ(wl::same_graph(*loop.rule, loop.batch, {}, arrow.batch, {}), 0);
    // two cycles in one graph: refinement tells none of their entities and tuples apart, but their places differ
    const OnGraph cycles("(on a b) (on b c) (on c a) (on d e) (on e f) (on f g) (on g d)", "a b c d e f g");
    const Stable look = stable(*cycles.rule, cycles.batch, pool, 1);
    ASSERT_EQ(std::set(look.tuple.begin(), look.tuple.end()).size(), 1u);
    const std::vector<std::tuple<u64, u64, i32>> places{{0, 2, 1}, {3, 6, 1}, {0, 3, 0}, {6, 2, 0}};
    for (const Kind kind : {Kind::Entity, Kind::Tuple})
        for (const auto& [x, y, same] : places)
            EXPECT_EQ(wl::same_graph(*cycles.rule, cycles.batch, {0, kind, x}, cycles.batch, {0, kind, y}), same)
                << x << " and " << y;
    // a refinement does not tell the loop from itself, it takes one more
    EXPECT_EQ(wl::same_graph(*loop.rule, loop.batch, {}, loop.batch, {}, 1), -1);
    EXPECT_EQ(wl::same_graph(*loop.rule, loop.batch, {}, loop.batch, {}, 2), 1);
    EXPECT_EQ(wl::same_graph(*arrow.rule, arrow.batch, {}, arrow.batch, {}, 1), 1);
    EXPECT_EQ(wl::same_graph(*arrow.rule, arrow.batch, {}, arrow.batch, {}, 0), -1);
    expect_invalid([&] { (void)wl::structure_of(*loop.rule, loop.batch, {1, Kind::Graph, 0}); },
                   "the batch has no graph 1");
    expect_invalid([&] { (void)wl::structure_of(*loop.rule, loop.batch, {0, Kind::Entity, 2}); },
                   "entity 2 takes no part in graph 0");
    expect_invalid([&] { (void)wl::structure_of(*loop.rule, loop.batch, {0, Kind::Tuple, 2}); },
                   "tuple 2 takes no part in graph 0");
}

TEST(WlSameGraph, ASearchThatNeedsTooMuchMemoryIsUndecided)
{
    // every entity looks like every other one, so that the search takes them apart one after the other
    const auto alike = [](usize entities) { return wl::Structure{Words(entities, 1), {}, {}, {}}; };
    EXPECT_EQ(wl::same_graph(alike(300), alike(300)), 1);
    EXPECT_EQ(wl::same_graph(alike(16000), alike(16000), ~u64{0}), -1);
}

// ------------------------------------------------------------------------------------------------ rules

const std::string k_domain = "(define (domain d) (:requirements :strips) (:constants k l)"
                             " (:predicates (at ?x) (goal ?x) (link ?x ?y) (on))"
                             " (:action go :parameters (?x ?y) :precondition (and (at ?x) (link ?x ?y))"
                             " :effect (and (at ?y) (goal ?y) (on) (not (at ?x)))))";
const std::string k_problem = "(define (problem p) (:domain d) (:objects a b) (:init (at a) (link a b) (link b k))"
                              " (:goal (and (at b) (on))))";

std::shared_ptr<const EncodingSchema> schema_of(const std::function<void(FlatOptions&)>& change = {})
{
    const auto task = Task::create(*frontend::Domain::from_string(k_domain)->instantiate_string(k_problem));
    FlatOptions options = test::encoder_options();
    options.goal_derivations = {GoalDerivation::Plain, GoalDerivation::Satisfied};
    if (change)
        change(options);
    return EncodingSchema::create(*rl::TaskTable::single(task), options);
}

TEST(WlRule, NamesSelectLanesGroupsRelationsAndValues)
{
    const auto schema = schema_of(
        [](FlatOptions& o)
        {
            o.max_goal_level = 1;
            o.history = true;
        });
    using Names = std::set<std::string>;
    const auto left_out = [&](std::vector<std::string> ignore)
    {
        Names out;
        const auto rule = wl::Rule::create(*schema, ignoring(std::move(ignore)));
        for (u32 r = 0; r < schema->num_relations(); ++r)
            if ((rule->view().flags[r] & wl::k_relation_used) == 0)
                out.insert(schema->relation(r).name);
        return out;
    };
    EXPECT_TRUE(left_out({}).empty());
    EXPECT_EQ(left_out({"static", "action"}), (Names{"go", "link", "number", "object"}));
    // the goal of level 0 in any form; the subgoal relations stay
    const Names goals = left_out({"goals"});
    EXPECT_FALSE(goals.empty());
    for (const auto& r : schema->relations())
        EXPECT_EQ(goals.contains(r.name), r.name.contains("[g]")) << r.name;
    EXPECT_EQ(left_out({"[+]at[g]", "link"}), (Names{"[+]at[g]", "link"}));
    // 'goal' is a lane and a predicate of the domain
    expect_invalid([&] { (void)left_out({"goal"}); },
                   "ignore names 'goal', which is a lane and a relation: write 'lane:goal' or 'relation:goal'");
    EXPECT_EQ(left_out({"relation:goal"}), (Names{"goal"}));
    EXPECT_FALSE(left_out({"lane:goal"}).contains("goal"));
    // a lane without a relation in the schema is no mistake
    EXPECT_TRUE(left_out({"parent"}).empty());
    for (const auto& [name, fragment] : std::map<std::string, std::string>{
             {"links", "ignore names 'links', which is neither a lane nor a relation or a value array of the schema; "
                       "the lanes are 'goals', 'fluent', "},
             {"numeric_values", "the value arrays 'history_dt'"},
             {"lane:link", "which is no lane;"},
             {"value:link", "which is no value array of the schema;"},
             {"relation:static", "which is no relation of the schema;"}})
        expect_invalid([&] { (void)left_out({name}); }, fragment);
    expect_invalid([&] { (void)wl::Rule::create(*schema_of(), ignoring({"links"})); },
                   "and the schema has no value arrays");
    // the values and the steps of a history
    const auto view_of = [&](std::vector<std::string> ignore)
    { return wl::Rule::create(*schema, ignoring(std::move(ignore))); };
    const u8 history = static_cast<u8>(EntityRole::History);
    EXPECT_EQ(view_of({})->view().role_flags[history], wl::k_role_valued);
    EXPECT_EQ(view_of({"history_dt"})->view().role_flags[history], 0);
    EXPECT_EQ(view_of({"value:history_dt"})->view().field[0], 0u);
    EXPECT_EQ(view_of({"history"})->view().role_flags[history], wl::k_role_of_tuples | wl::k_role_valued);
}

TEST(WlRule, ALaneThatADefinitionDoesNotUseIsRefused)
{
    const OnGraph on("(on a b)");
    const auto rule = [&](const char* name) { return wl::Rule::create(on.encoder->schema(), ignoring({name})); };
    for (const std::string name : {"goals", "goal", "lane:static", "history"})
        expect_invalid([&] { (void)rule(name.c_str()); },
                       "ignore names '" + name + "', a lane that no relation of the definition is in: those that it "
                       "declares are in the lane 'custom', name them one by one: 'on'");
    for (const char* name : {"custom", "lane:custom", "on"})
        EXPECT_EQ(rule(name)->view().flags[0] & wl::k_relation_used, 0) << name;
    // the lanes of a preset keep their relations in a definition that extends it
    FlatOptions options = test::encoder_options();
    options.goal_derivations = {GoalDerivation::Plain};
    EncodingSpec extended = EncodingSpec::preset(options);
    const Facts facts = extended.facts({"on", 2});
    extended.relation("again", facts, facts.objects());
    const auto encoder = FlatEncoder::create(on.table, extended);
    const auto without = wl::Rule::create(encoder->schema(), ignoring({"goals"}));
    for (u32 r = 0; r < encoder->schema().num_relations(); ++r)
        EXPECT_EQ((without->view().flags[r] & wl::k_relation_used) == 0,
                  encoder->schema().relation(r).name.contains("[g]"));
}

TEST(WlRule, ConstantsLookLikeOtherObjectsUnlessTheSchemaLabelsThem)
{
    EXPECT_EQ(wl::Rule::create(*schema_of())->view().constants, 0u);
    const auto labelled = wl::Rule::create(*schema_of(
        [](FlatOptions& o)
        {
            o.outputs = {Output::Relations, Output::Simple};
            o.constant_labels = true;
        }));
    ASSERT_EQ(labelled->view().constants, 2u);
    EXPECT_EQ(labelled->view().constant[0], wl::name_color("constant", "k"));
    EXPECT_EQ(labelled->view().constant[1], wl::name_color("constant", "l"));
}
}  // namespace
