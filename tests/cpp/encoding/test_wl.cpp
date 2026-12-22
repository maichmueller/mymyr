// The Weisfeiler-Leman hierarchy of encoded batches. The reference is refinement with a dictionary: a colour is an id
// of its whole content (the relation, the value and the colours of a tuple's places; a k-tuple's colour, the multiset
// or set of what it hears, and what the k-tuples that differ from it in one place hold), so two nodes share an id
// exactly when the refinement cannot tell them apart. The 64-bit colours must give the same classes for every option of
// the encoder, in both layouts and index types, with shared statics and for several lanes per graph.

#include "matrix.hpp"

#include "mymyr/encoding/detail/lanes.hpp"
#include "mymyr/encoding/schema.hpp"
#include "mymyr/encoding/spec.hpp"
#include "mymyr/encoding/wl_tuples.hpp"
#include "mymyr/frontend/domain.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <thread>

using namespace mymyr;
using namespace mymyr::encoding;
namespace em = mymyr::test::encoding_matrix;

namespace
{
using Words = std::vector<u64>;
using wl::Neighbors;
using wl::Variant;

/// The steps of the stable colours in order.
constexpr std::array<std::pair<u32, Variant>, wl::k_steps> k_all_steps = {
    {{1, Variant::Folklore}, {2, Variant::Oblivious}, {2, Variant::Folklore}, {3, Variant::Oblivious},
     {3, Variant::Folklore}}};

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
    Exact(const Model& model, const EncodingSchema& schema, const wl::Options& options, Variant variant)
        : m(model), m_variant(variant)
    {
        for (const Relation& r : schema.relations())
        {
            const bool lane = std::ranges::contains(options.ignore, "lane:" + std::string(to_string(r.lane)));
            m_used.push_back(!lane && !std::ranges::contains(options.ignore, r.name));
        }
        m_set = options.neighbors == Neighbors::Set;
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
                     // folklore: for every w the k colours together; oblivious: for every place the colours alone
                     std::vector<std::vector<Words>> folds(m_variant == Variant::Folklore ? 1 : k);
                     for (u64 w = 0; w < n; ++w)
                     {
                         Words seen;
                         for (u32 j = 0; j < k; ++j)
                         {
                             Words v = u;
                             v[j] = w;
                             seen.push_back(g.color[index(v, n)]);
                             if (m_variant == Variant::Oblivious)
                                 folds[j].push_back({seen.back()});
                         }
                         if (m_variant == Variant::Folklore)
                             folds[0].push_back(seen);
                     }
                     for (std::vector<Words>& fold : folds)
                     {
                         std::ranges::sort(fold);
                         if (m_set)
                             fold.erase(std::ranges::unique(fold).begin(), fold.end());
                         content.push_back(fold.size());
                         for (const Words& seen : fold)
                             content.insert(content.end(), seen.begin(), seen.end());
                     }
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
    Variant m_variant;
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
            const wl::Limits& limits = {}, Variant variant = Variant::Folklore)
{
    // what the call leaves unwritten would stay 7
    Words graph((rounds + 1) * batch.graph_extent, 7), entity((rounds + 1) * batch.entities, 7),
        tuple((rounds + 1) * batch.tuples, 7);
    EXPECT_EQ(wl::refine(rule, batch, pool, k, variant, rounds, limits, graph.data(), entity.data(), tuple.data()), 0u);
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
    u32 status = 0;
    std::vector<u8> settled = {};
    bool operator==(const Stable&) const = default;
};

Stable stable(const wl::Rule& rule, const wl::BatchArrays& batch, ThreadPool& pool, u32 k,
              const wl::Limits& limits = {}, std::span<const u8> graphs = {}, Variant variant = Variant::Folklore)
{
    Stable out{Words(batch.graph_extent, 7), Words(batch.entities, 7), Words(batch.tuples, 7),
               std::vector<i32>(batch.graph_extent, 7), 0, std::vector<u8>(batch.graph_extent, 7)};
    out.status = wl::stable(rule, batch, pool, k, variant, limits, graphs, out.graph.data(), out.entity.data(),
                            out.tuple.data(), out.round.data(), out.settled.data());
    return out;
}
Stable stable(const wl::Rule& rule, const wl::BatchArrays& batch, ThreadPool& pool, u32 k, Variant variant)
{
    return stable(rule, batch, pool, k, {}, {}, variant);
}

wl::Options ignoring(std::vector<std::string> names, Neighbors neighbors = Neighbors::Multiset)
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
    // two entities that level 1 tells apart: the steps above only rename them
    const auto steps_of = [&](const OnGraph& on, Neighbors neighbors, bool settled, std::vector<Stable> expected)
    {
        const auto rule = wl::Rule::create(on.encoder->schema(), ignoring({}, neighbors));
        for (usize step = 0; step < expected.size(); ++step)
        {
            expected[step].settled = {settled ? u8{1} : u8{0}};
            EXPECT_EQ(stable(*rule, on.batch, pool, k_all_steps[step].first, k_all_steps[step].second), expected[step])
                << to_string(neighbors) << " step " << step;
        }
    };
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
        steps_of(one, neighbors, true,
                 {{{0xbe624de0fabce9b7}, {0x0e375b3b65046df7, 0xac8986f685db93b2}, {0x2fd7378f622e416b}, {1}},
                  {{0x824ac9663a4ef495}, {0x11f81437ddc9aa6d, 0x6937fae16785e234}, {0x395c0d48b0139b2f}, {0}},
                  {{0x5a0ccae5bb4b62bf}, {0x42fc6fc87def9cb1, 0x42ee51d9d1a1cf05}, {0x9e9d2b954af59e66}, {0}},
                  {{0x2935aeb7a6ab0dd1}, {0x634337cc9c958147, 0x58b2d1c18c3fdf1a}, {0x83921b90a8a445be}, {0}},
                  {{0x5b5bf7242765f3b0}, {0x10f99b0582de2f5b, 0xd8ae17623e390c2a}, {0x858ec39ff885fc37}, {0}}});
    // two entities that no level tells apart
    const OnGraph loop("(on a b) (on b a)");
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
        steps_of(loop, neighbors, false,
                 {{{0xb769c5c938a28838}, Words(2, 0x7fd16a3e7fa68187), Words(2, 0x20ec116588de6a83), {0}},
                  {{0x498a431c20c9138b}, Words(2, 0x7229aef0c173d71f), Words(2, 0x3479687ddee4b0b7), {0}},
                  {{0x28595781c902d8e2}, Words(2, 0x3360553918481483), Words(2, 0x7926d9b982b3e494), {0}},
                  {{0x91c5778acef5bd41}, Words(2, 0x42c5c96c59a14fc6), Words(2, 0xa1e060e9faee1272), {0}},
                  {{0x0d25d877c5966337}, Words(2, 0x343cfb76550e814a), Words(2, 0xbb5ce25c4f6bee8e), {0}}});
    // two entities alike, whose messages count twice in a multiset and once in a set
    const OnGraph fork("(on a b) (on a c)", "a b c");
    const auto two = [](u64 graph, u64 a, u64 b, u64 t, i32 round)
    { return Stable{{graph}, {a, b, b}, {t, t}, {round}}; };
    steps_of(fork, Neighbors::Multiset, false,
             {two(0x8573fd8c2482fce8, 0x8d47670b68814e9e, 0x078e07622a584b8f, 0x5c152989f839f675, 1),
              two(0xb96b44b31e1c8abf, 0x76a88643144f5ddb, 0x912e46101bcf3120, 0xa514ff9ec559e550, 0),
              two(0x7a54806948734a00, 0x1d79896921cf6b68, 0xf8e738c78a303bfa, 0x69847eb41f691843, 0),
              two(0x33371a18c351dd1e, 0xe705482d3233ac45, 0x51f0b8a3875ffbfd, 0x152fde287dc35eae, 0),
              two(0xbfbdb7811f76162e, 0x8c955e7f846a0cc2, 0x0e5bc210ee90b749, 0x4e67dcbcc21e38f1, 0)});
    steps_of(fork, Neighbors::Set, false,
             {two(0x48e88daea14f0017, 0xc3bca12344711afd, 0x0083785ce1d42a16, 0xc81fdca477eeabd3, 1),
              two(0xf9a8781af5c88d4b, 0x36b4b43d48f9074c, 0xd9ee339de0278b2a, 0x34c3f4a66ad422ab, 0),
              two(0x26d830dc4402ca4d, 0x3ad90cc9b72d087a, 0x934809155fc28482, 0x21306f07f58a4388, 0),
              two(0xaae20f1348e398bd, 0xdbf43b14a46ee797, 0x9d994abcf08118eb, 0x8e32e830c6d0caf3, 0),
              two(0xdf9bb6f0b4fa2233, 0x31074d67ca05a6c1, 0x0a69f26155b639e1, 0x44f5d9218fc5693d, 0)});
}

TEST(WlTuples, TheRoundsOfTheHashAreVersionOne)
{
    ThreadPool pool(1);
    // the second row; the first one has the labels in both variants and for both kinds of neighbours
    const auto expect = [&](const OnGraph& on, Neighbors neighbors, u32 k, Variant variant, const Stable& row)
    {
        const auto rule = wl::Rule::create(on.encoder->schema(), ignoring({}, neighbors));
        const Rows got = refine(*rule, on.batch, pool, k, 1, {}, variant);
        EXPECT_EQ(got.graph[1], row.graph) << k << " " << to_string(variant) << " " << to_string(neighbors);
        EXPECT_EQ(got.entity[1], row.entity) << k << " " << to_string(variant) << " " << to_string(neighbors);
        EXPECT_EQ(got.tuple[1], row.tuple) << k << " " << to_string(variant) << " " << to_string(neighbors);
    };
    const OnGraph one("(on a b)"), loop("(on a b) (on b a)"), fork("(on a b) (on a c)", "a b c");
    const Rows labels = refine(*one.rule, one.batch, pool, 3, 0);
    EXPECT_EQ(labels.graph[0], (Words{0x3299370c38625a91}));
    EXPECT_EQ(labels.entity[0], Words(2, 0xc377b043e2024a51));
    EXPECT_EQ(labels.tuple[0], (Words{0x63dbbeb4b6e848ac}));
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
    {
        expect(one, neighbors, 2, Variant::Oblivious,
               {{0xb62583f734eb7538}, {0x9b1dabf47c549c29, 0x39a667ea5409edb7}, {0x2fcd994c3ab3d165}, {}});
        expect(one, neighbors, 3, Variant::Oblivious,
               {{0x907e1ff38a55d848}, {0x63491277b8ee72fc, 0x5c01d955c813a00d}, {0x244e5a81ce3865cd}, {}});
        expect(one, neighbors, 3, Variant::Folklore,
               {{0x91673c10d41c20c6}, {0xf5d71659f3a04148, 0xf478b875972c50c4}, {0x339d52de62ab2daf}, {}});
        expect(loop, neighbors, 2, Variant::Oblivious,
               {{0xe0590764a1df04a7}, Words(2, 0xfe19fd876cf0b299), Words(2, 0x8ddc6919b2cf192a), {}});
        expect(loop, neighbors, 2, Variant::Folklore,
               {{0xdb07614f96b9d517}, Words(2, 0x562557ef2f4800c5), Words(2, 0xf31041bbf935b33a), {}});
        expect(loop, neighbors, 3, Variant::Oblivious,
               {{0xd51c568c4d00c953}, Words(2, 0xda8ea97b84ef89d3), Words(2, 0xac95f4f4e37572e0), {}});
        expect(loop, neighbors, 3, Variant::Folklore,
               {{0xff3ec124267ddbf7}, Words(2, 0xec168c4e6134776b), Words(2, 0xf4498b6f57a10ee0), {}});
    }
    const auto row = [](u64 graph, u64 a, u64 b, u64 t) { return Stable{{graph}, {a, b, b}, {t, t}, {}}; };
    expect(fork, Neighbors::Multiset, 2, Variant::Oblivious,
           row(0x9e0998784d28d981, 0x56cf189075c6d383, 0x0b7aa1bbad7889a9, 0x0f1fab3f9559a73a));
    expect(fork, Neighbors::Multiset, 2, Variant::Folklore,
           row(0x9c767d2692f8473f, 0x923515fd58fe3625, 0x13dc9968391ecc4f, 0x58945c2b0145829c));
    expect(fork, Neighbors::Multiset, 3, Variant::Oblivious,
           row(0xbc99bf7d5fc38271, 0x75a8b861d5d5054a, 0x081dd26d95e38408, 0xcaecc24ebc7cd1e5));
    expect(fork, Neighbors::Multiset, 3, Variant::Folklore,
           row(0xaf44effd57b78ab2, 0xb4702f8a02c8310d, 0x4523e4cb28722ae1, 0x035f2d254436f53d));
    expect(fork, Neighbors::Set, 2, Variant::Oblivious,
           row(0x98cc9355bd976d3e, 0x9b1dabf47c549c29, 0x39a667ea5409edb7, 0x2fcd994c3ab3d165));
    expect(fork, Neighbors::Set, 2, Variant::Folklore,
           row(0xbb623cb3a4647f34, 0x95707265cec131ad, 0x73321e2b31a4324e, 0x0c83d7937f3e084c));
    expect(fork, Neighbors::Set, 3, Variant::Oblivious,
           row(0x3da4d1b944bf5912, 0x63491277b8ee72fc, 0x5c01d955c813a00d, 0x9526fc772c889c1e));
    expect(fork, Neighbors::Set, 3, Variant::Folklore,
           row(0x2c45edebc0ea795d, 0xf5d71659f3a04148, 0xf478b875972c50c4, 0x964f56adc7dc79d5));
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

/// Compares refine and stable of level k with the dictionary, which refines from the labels alone: the stable colours
/// of the steps below may only save rounds.
void compare(const rl::ArrayBundle& bundle, const EncodingSchema& schema, const wl::Options& options, u32 k,
             Variant variant, u32 rounds, ThreadPool& pool)
{
    const Model model(bundle, schema);
    const auto batch = wl::BatchArrays::of(bundle, schema);
    const auto rule = wl::Rule::create(schema, options);
    Exact exact(model, schema, options, variant);
    Rows reference = exact.refine(k, rounds);
    drop_static(model, reference.tuple);
    expect_same(refine(*rule, batch, pool, k, rounds, {}, variant), reference);
    // a stable colour holds that of the graph
    Rows last = exact.refine(k, std::nullopt);
    drop_static(model, last.tuple);
    const Stable got = stable(*rule, batch, pool, k, variant);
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
    for (u64 g = 0; g < model.graphs; ++g)
    {
        // a graph is settled if the entities that are there all differ
        Words there(last.entity.back().begin() + static_cast<i64>(model.first[g]),
                    last.entity.back().begin() + static_cast<i64>(model.first[g + 1]));
        std::erase(there, u64{0});
        ASSERT_EQ(got.settled[g], std::set(there.begin(), there.end()).size() == there.size() ? 1 : 0) << "graph " << g;
    }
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
            for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
                for (const std::vector<std::string>& ignore :
                     {std::vector<std::string>{}, {"lane:static", "lane:goal"}, {"lane:history"}, {"history_dt"}})
                {
                    if (!options.history && !ignore.empty() && ignore[0].contains("history"))
                        continue;
                    SCOPED_TRACE(::testing::Message() << c.name << " " << config.name << " " << to_string(neighbors)
                                                      << (ignore.empty() ? "" : " without " + ignore[0]));
                    compare(*batch, encoder->schema(), ignoring(ignore, neighbors), 1, Variant::Folklore, 3, pool);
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
            compare(*bundle, encoder->schema(), {}, 1, Variant::Folklore, 3, pool);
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
            for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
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

// The lanes of a group as threads, with a group and memories that promise what a device's do and no more: sync() orders
// the memory of the lanes, while the sums and scans bring them together and order nothing.
struct Crew
{
    /// `on_sync` runs when all lanes have come to a sync().
    explicit Crew(u32 lanes, std::function<void()> on_sync = [] {})
        : barrier(lanes, {std::move(on_sync)}), calls(lanes, 0), halves(4 * usize{lanes})
    {
    }
    struct Completion
    {
        std::function<void()> on_sync;
        void operator()() noexcept { on_sync(); }
    };
    std::barrier<Completion> barrier;
    std::vector<u32> calls;                // of each lane, its sums and scans
    std::vector<std::atomic<u64>> halves;  // what each lane puts in: 32 bits of it below the call that they are for
};
struct CrewGroup
{
    Crew* crew;
    u32 mine;
    u32 lane() const { return mine; }
    u32 size() const { return static_cast<u32>(crew->calls.size()); }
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
        // a lane is at most one call ahead of the others, so that the halves of two calls are enough
        const u32 call = ++crew->calls[mine];
        const auto half = [&](u32 k, u32 i) -> std::atomic<u64>& { return crew->halves[4 * k + 2 * (call % 2) + i]; };
        for (const u32 i : {0u, 1u})
            half(mine, i).store(u64{call} << 32 | static_cast<u32>(u64{x} >> 32 * i), std::memory_order_relaxed);
        T before = 0;
        total = 0;
        for (u32 k = 0; k < size(); ++k)
        {
            u64 word = 0;
            for (const u32 i : {0u, 1u})
            {
                u64 held = 0;
                while (((held = half(k, i).load(std::memory_order_relaxed)) >> 32) != call)
                    std::this_thread::yield();
                word |= (held & ~u32{0}) << 32 * i;
            }
            before += k < mine ? static_cast<T>(word) : T{0};
            total += static_cast<T>(word);
        }
        return before;
    }
};
/// The operations as atomics that order nothing, which a race detector follows.
struct AtomicMemory
{
    void add(u64& at, u64 x) const { std::atomic_ref(at).fetch_add(x, std::memory_order_relaxed); }
    void mark(u64& at, u64 bits) const { std::atomic_ref(at).fetch_or(bits, std::memory_order_relaxed); }
    u64 load(u64& at) const { return std::atomic_ref(at).load(std::memory_order_relaxed); }
    u64 exchange(u64& at, u64 expected, u64 value) const
    {
        std::atomic_ref(at).compare_exchange_strong(expected, value, std::memory_order_relaxed);
        return expected;
    }
    void land() const {}
    void tarry(u32) const {}
};
/// Writes as late as a device may make them. The lanes see what the operations wrote through the operations alone until
/// land(), the next sync(), and a lane other than the first takes its time before it writes a label.
struct LateMemory
{
    struct Writes
    {
        std::mutex mutex;
        std::map<u64*, u64> words;
    };
    Writes* writes;

    void add(u64& at, u64 x) const
    {
        const std::lock_guard lock(writes->mutex);
        held(at) += x;
    }
    void mark(u64& at, u64 bits) const
    {
        const std::lock_guard lock(writes->mutex);
        held(at) |= bits;
    }
    u64 load(u64& at) const
    {
        const std::lock_guard lock(writes->mutex);
        const auto found = writes->words.find(&at);
        return found == writes->words.end() ? at : found->second;
    }
    u64 exchange(u64& at, u64 expected, u64 value) const
    {
        const std::lock_guard lock(writes->mutex);
        return wl::SoloMemory{}.exchange(held(at), expected, value);
    }
    void land() const
    {
        const std::lock_guard lock(writes->mutex);
        for (const auto& [at, word] : writes->words)
            *at = word;
        writes->words.clear();
    }
    void tarry(u32 lane) const
    {
        if (lane != 0)
            std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

private:
    u64& held(u64& at) const { return writes->words.try_emplace(&at, at).first->second; }
};

/// Adds the colours up, so that a node that two lanes report has the sum of two colours.
struct AddingSink
{
    Rows& rows;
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

    void graph(u64 color, i32 round, bool settled) const
    {
        AddingSink::put(last.graph[g], color);
        std::atomic_ref(last.round[g]).fetch_add(round);
        std::atomic_ref(last.settled[g]).fetch_add(settled ? 1 : 0);
    }
    void entity(u64 e, u64 color) const { AddingSink::put(last.entity[e], color); }
    void tuple(u64 t, u64 color) const { AddingSink::put(last.tuple[t], color); }
};

/// The scratch of level 1 for each graph of a batch, no larger than the largest one needs. From another first epoch
/// than 1 on, its slots hold entries of earlier ones that no graph has.
template<class I>
struct Below
{
    Below(const wl::RuleView& rule, const wl::BatchView<I>& view, u32 first_epoch = 1)
        : cells(view.relations + view.static_relations), epoch(first_epoch)
    {
        for (u64 g = 0; g < view.graphs; ++g)
        {
            entities = std::max(entities, static_cast<u64>(view.entity_offsets[g + 1] - view.entity_offsets[g]));
            arguments = std::max(arguments, wl::arguments_of(rule, view, g));
        }
        color.resize(entities);
        next.resize(entities);
        message.resize(rule.set ? arguments : 0);
        slot.resize(wl::slot_extent(rule, entities, arguments), 0);
        leave_entries(slot, first_epoch);
    }
    static void leave_entries(Words& slots, u32 first_epoch)
    {
        for (usize at = 0; first_epoch != 1 && at < slots.size(); ++at)
            slots[at] = u64{at % 5 + 1} << 32 | ~u32{0};
    }
    wl::Scratch<I> of_lane()
    {
        return {cells.data(), color.data(), next.data(), message.data(), slot.data(), slot.size(), epoch};
    }

    u64 entities = 0, arguments = 0;  // of the largest graph
    std::vector<wl::Cell<I>> cells;
    Words color, next, message, slot;
    u32 epoch;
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
            for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
            {
                const auto rule = wl::Rule::create(encoder->schema(), ignoring({}, neighbors));
                const Rows reference = refine(*rule, batch, pool, 1, 2);
                const Stable final_reference = stable(*rule, batch, pool, 1);
                for (const u32 lanes : {3u, 8u})
                {
                    SCOPED_TRACE(::testing::Message() << c.name << " " << config.name << " " << to_string(neighbors)
                                                      << " lanes " << lanes);
                    const u64 E = batch.entities;
                    Below<i32> below(rule->view(), view);
                    Rows got{std::vector(3, Words(batch.graphs, 0)), std::vector(3, Words(E, 0)),
                             std::vector(3, Words(batch.tuples, 0))};
                    Stable last{Words(batch.graphs, 0), Words(E, 0), Words(batch.tuples, 0),
                                std::vector<i32>(batch.graphs, 0), 0, std::vector<u8>(batch.graphs, 0)};
                    Crew crew(lanes);
                    std::vector<std::jthread> threads;
                    for (u32 lane = 0; lane < lanes; ++lane)
                        threads.emplace_back(
                            [&, lane]
                            {
                                const CrewGroup group{&crew, lane};
                                // the epochs go on from graph to graph
                                wl::Scratch<i32> scratch = below.of_lane();
                                for (u64 g = 0; g < batch.graphs; ++g)
                                {
                                    AddingSink sink{got, g};
                                    wl::refine_graph(rule->view(), view, g, 2, true, group, AtomicMemory{}, scratch,
                                                     sink);
                                    AddingStableSink stable_sink{last, g};
                                    const auto found = wl::stable_graph(rule->view(), view, g, 0, ~u32{0}, true, group,
                                                                        AtomicMemory{}, scratch, stable_sink);
                                    EXPECT_EQ(found.outcome, wl::Outcome::Stable);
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

TEST(Wl, AViewReadsNoArray)
{
    // the arrays at addresses that nothing is at, as those of a device are to the host
    constexpr std::ptrdiff_t k_away = std::ptrdiff_t{1} << 62;
    u64 fields = 0, numeric = 0, statics = 0;
    const auto check = [&](const FlatEncoder& encoder, const rl::ArrayBundle& bundle)
    {
        const EncodingSchema& schema = encoder.schema();
        const auto batch = wl::BatchArrays::of(bundle, schema);
        const auto away = [](const auto* at) { return reinterpret_cast<std::uintptr_t>(at) + (at ? k_away : 0); };
        const auto find = [&](std::string_view name) -> std::optional<wl::ArrayRef>
        {
            const rl::ArrayInfo* a = bundle.find(name);
            if (!a)
                return std::nullopt;
            return wl::ArrayRef{reinterpret_cast<const void*>(away(bundle.data(*a))), a->dtype, a->elements()};
        };
        const auto compare = [&]<class I>(const wl::BatchView<I>& here)
        {
            const auto [view, fields_of_view] = wl::view_of<I>(schema, batch.graphs, find);
            const auto same = [&](const auto* there, const auto* at)
            { EXPECT_EQ(reinterpret_cast<std::uintptr_t>(there), away(at)); };
            EXPECT_EQ(view.graphs, here.graphs);
            EXPECT_EQ(view.relations, here.relations);
            EXPECT_EQ(view.relation_major, here.relation_major);
            EXPECT_EQ(view.simple, here.simple);
            EXPECT_EQ(view.first_label, here.first_label);
            EXPECT_EQ(view.numeric.type, here.numeric.type);
            EXPECT_EQ(view.static_relations, here.static_relations);
            EXPECT_EQ(view.static_instances, here.static_instances);
            same(view.num_objects, here.num_objects);
            same(view.entity_offsets, here.entity_offsets);
            same(view.entity_role, here.entity_role);
            same(view.entity_ref, here.entity_ref);
            same(view.relation_offsets, here.relation_offsets);
            same(view.relation_arg_offsets, here.relation_arg_offsets);
            same(view.relation_args, here.relation_args);
            same(view.node_offsets, here.node_offsets);
            same(view.node_label, here.node_label);
            same(view.edge_offsets, here.edge_offsets);
            same(view.numeric.data, here.numeric.data);
            same(view.task_ids, here.task_ids);
            same(view.static_task_ids, here.static_task_ids);
            same(view.static_relation, here.static_relation);
            same(view.static_offsets, here.static_offsets);
            same(view.static_arg_offsets, here.static_arg_offsets);
            same(view.static_args, here.static_args);
            // what is left to the caller
            EXPECT_EQ(view.fields, nullptr);
            EXPECT_EQ(view.numeric_skip, nullptr);
            EXPECT_EQ(here.numeric_skip != nullptr, schema.has_numeric() && !here.simple && !here.relation_major);
            for (usize f = 0; f < fields_of_view.size(); ++f)
            {
                same(fields_of_view[f].offsets, here.fields[f].offsets);
                same(fields_of_view[f].entity, here.fields[f].entity);
                same(fields_of_view[f].values.data, here.fields[f].values.data);
                EXPECT_EQ(fields_of_view[f].values.type, here.fields[f].values.type);
            }
            EXPECT_EQ(fields_of_view.size(), wl::Rule::create(schema)->view().fields);
            fields += fields_of_view.size();
            numeric += here.numeric_skip != nullptr;
            statics += here.static_relations;
        };
        batch.index == IndexType::I64 ? compare(batch.wide) : compare(batch.narrow);
        const auto nothing = [](std::string_view) { return std::optional<wl::ArrayRef>(); };
        expect_invalid([&] { (void)wl::view_of<i32>(schema, 1, nothing); }, "the batch has no num_objects");
        const auto bytes = [&](std::string_view name)
        {
            auto found = find(name);
            if (found && name == "history_dt")
                found->dtype = rl::DType::U8;
            return found;
        };
        if (schema.has_history())
            expect_invalid([&] { (void)wl::view_of<i32>(schema, 1, bytes); }, "the values of history_dt are neither");
    };
    std::vector<rl::TaskTablePtr> tables = {em::table_of("gripper", {"p01", "p02"})};
    for (const auto& c : em::numeric_corpus())
        tables.push_back(c.table);
    for (const auto& table : tables)
    {
        const auto states = em::walk_rows(*table, 3, 7);
        for (const auto layout : {Layout::Graph, Layout::Relation})
            for (const auto statics_of : {Statics::Repeat, Statics::Shared})
            {
                FlatOptions options = em::with(test::encoder_options(), layout, IndexType::I64);
                options.statics = statics_of;
                const auto encoder = FlatEncoder::create(table, options);
                check(*encoder, *encoder->encode(em::input_of(states)));
            }
        FlatOptions options = test::encoder_options();
        options.outputs = {Output::Simple};
        const auto encoder = FlatEncoder::create(table, options);
        check(*encoder, *encoder->encode(em::input_of(states)));
    }
    auto rows = em::make_batch(tables[0], 3, true, 3);
    em::add_layered_rows(rows, 3, 4, 14);
    for (em::Config config : em::layered_configs())
        if (config.options.history)
        {
            config.inputs.constants = false;
            const auto encoder = FlatEncoder::create(rows.table, config.options);
            check(*encoder, *encoder->encode(em::host_input(rows, rows.count, config.inputs)));
        }
    EXPECT_GT(fields, 0u);
    EXPECT_GT(numeric, 0u);
    EXPECT_GT(statics, 0u);
}

TEST(Wl, TheArgumentsOfAGraphAreThoseOfItsTuples)
{
    for_each_batch(
        [&](const em::Corpus& c, const em::Batch& rows, const em::Config& config)
        {
            for (const auto statics : {Statics::Repeat, Statics::Shared})
                for (const auto layout : {Layout::Graph, Layout::Relation})
                {
                    SCOPED_TRACE(::testing::Message() << c.name << " " << config.name << " " << to_string(layout) << " "
                                                      << to_string(statics));
                    FlatOptions options = em::with(config.options, layout, IndexType::I32);
                    options.statics = statics;
                    const auto encoder = FlatEncoder::create(rows.table, options);
                    const auto bundle = encoder->encode(em::host_input(rows, rows.count, config.inputs));
                    const Model model(*bundle, encoder->schema());
                    const auto batch = wl::BatchArrays::of(*bundle, encoder->schema());
                    const auto rule = wl::Rule::create(encoder->schema());
                    std::vector<wl::Cell<i32>> cells(batch.narrow.relations + batch.narrow.static_relations);
                    for (u64 g = 0; g < model.graphs; ++g)
                    {
                        u64 arguments = 0, largest = 0;
                        std::map<u32, u64> tuples;
                        for (const Model::Tuple& t : model.cells[g])
                        {
                            arguments += t.args.size();
                            if (!t.args.empty())
                                largest = std::max(largest, ++tuples[t.relation]);
                        }
                        ASSERT_EQ(wl::arguments_of(rule->view(), batch.narrow, g), arguments) << "graph " << g;
                        const u32 listed = wl::list_cells(rule->view(), batch.narrow, g, encoding::detail::SoloGroup{},
                                                          cells.data());
                        ASSERT_EQ(wl::largest_cell(rule->view(), cells.data(), listed), largest) << "graph " << g;
                    }
                }
        });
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
    for (const auto& [k, variant] : std::span(k_all_steps).first(3))
    {
        const auto rule = wl::Rule::create(encoder->schema());
        Stable expected = stable(*rule, live, pool, k, variant);
        expected.graph.resize(5, 0);
        expected.entity.resize(E + 9, 0);
        expected.round.resize(5, -1);
        expected.settled = {expected.settled[0], expected.settled[1], expected.settled[2], 0, 0};
        EXPECT_EQ(stable(*rule, batch, pool, k, variant), expected);
        Rows rounds = refine(*rule, live, pool, k, 2, {}, variant);
        for (Words& row : rounds.graph)
            row.resize(5, 0);
        for (Words& row : rounds.entity)
            row.resize(E + 9, 0);
        const Rows got = refine(*rule, batch, pool, k, 2, {}, variant);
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
                for (const auto& [k, variant] : std::span(k_all_steps).subspan(1))
                {
                    if (largest > (k == 2 ? 24u : 9u))
                        continue;
                    const Neighbors neighbors = compared++ % 2 == 0 ? Neighbors::Multiset : Neighbors::Set;
                    SCOPED_TRACE(::testing::Message()
                                 << name << " " << config.name << " " << to_string(statics) << " k=" << k << " "
                                 << to_string(variant) << " " << to_string(neighbors));
                    compare(*batch, encoder->schema(), ignoring({}, neighbors), k, variant, 2, pool);
                    if (HasFatalFailure())
                        return;
                }
            }
    }
    EXPECT_GT(compared, 120u);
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
    for (const auto& [k, variant] : std::span(k_all_steps).first(3))
    {
        const Stable all = stable(*rule, batch, pool, k, variant);
        const Stable some = stable(*rule, batch, pool, k, {}, asked, variant);
        for (u64 g = 0; g < batch.graphs; ++g)
        {
            EXPECT_EQ(some.graph[g], asked[g] ? all.graph[g] : 0);
            EXPECT_EQ(some.round[g], asked[g] ? all.round[g] : -1);
            EXPECT_EQ(some.settled[g], asked[g] ? all.settled[g] : 0);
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
        for (const auto variant : {Variant::Folklore, Variant::Oblivious})
        {
            expect_invalid([&] { (void)refine(*rule, batch, *pool, 2, 1, {{}, small}, variant); }, why);
            expect_invalid([&] { (void)stable(*rule, batch, *pool, 2, {{}, small}, {}, variant); }, why);
        }
    EXPECT_NO_THROW((void)stable(*rule, batch, four, 2, {{}, n}));
    // a graph whose entities all differ below the level is of any size
    const OnGraph settled("(on a b)"), loop("(on a b) (on b a)");
    EXPECT_NO_THROW((void)stable(*settled.rule, settled.batch, one, 3, {{}, 1}));
    expect_invalid([&] { (void)stable(*loop.rule, loop.batch, one, 2, {{}, 1}); }, "graph 0 has 2 entities, k=2 takes");
    expect_invalid([&] { (void)stable(*loop.rule, loop.batch, one, 3, {{}, 1}); }, "graph 0 has 2 entities, k=3 takes");
    expect_invalid([&] { (void)refine(*settled.rule, settled.batch, one, 3, 1, {{}, 1}); },
                   "graph 0 has 2 entities, k=3 takes");
    // the k-tuples are numbered in 32 bits
    for (const auto& [k, most] : {std::pair<u32, u64>{2, 65'535}, {3, 1'625}})
    {
        const std::string bound =
            "max_entities must be at most " + std::to_string(most) + " for k=" + std::to_string(k);
        expect_invalid([&] { (void)refine(*settled.rule, settled.batch, one, k, 1, {{}, most + 1}); }, bound);
        expect_invalid([&] { (void)stable(*settled.rule, settled.batch, one, k, {{}, most + 1}); }, bound);
        EXPECT_NO_THROW((void)stable(*loop.rule, loop.batch, one, k, {{}, most}));
    }
}

TEST(Wl, ThreadsGiveTheResultsOfOne)
{
    ThreadPool one(1), four(4);
    const auto rows = em::make_batch(em::table_of("gripper", {"p01", "p02"}), 3000, true, 3);
    const auto encoder = FlatEncoder::create(rows.table, test::encoder_options());
    const auto bundle = encoder->encode(em::host_input(rows, rows.count, {}));
    const auto batch = wl::BatchArrays::of(*bundle, encoder->schema());
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
        for (const auto& [k, variant] : std::span(k_all_steps).first(3))
        {
            const auto rule = wl::Rule::create(encoder->schema(), ignoring({}, neighbors));
            EXPECT_EQ(stable(*rule, batch, one, k, variant), stable(*rule, batch, four, k, variant));
            const Rows a = refine(*rule, batch, one, k, 2, {}, variant);
            const Rows b = refine(*rule, batch, four, k, 2, {}, variant);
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
    for (const u32 k : {0u, 4u})
        expect_invalid([&] { (void)refine(*on.rule, on.batch, pool, k, 1); },
                       "k must be 1, 2 or 3, got " + std::to_string(k));
    for (const u32 k : {1u, 2u, 3u})
        expect_invalid([&] { (void)stable(*on.rule, on.batch, pool, k, {0, 0}); }, "max_rounds must be at least 1");
    expect_invalid([&] { (void)refine(*on.rule, on.batch, pool, 2, 1, {4, 0}); },
                   "max_rounds is for the stable colours");
}

/// Graphs with any tuples, as a batch of the relations p and q of two places, r and s of three, u of one and z of none.
struct Drawn
{
    enum Relation : u32
    {
        P,
        Q,
        R,
        S,
        U,
        Z,
    };
    struct Graph
    {
        u32 entities = 0;
        std::vector<std::pair<Relation, std::vector<i32>>> tuples;
    };
    std::shared_ptr<const EncodingSchema> schema;
    std::shared_ptr<const rl::ArrayBundle> bundle;
    wl::BatchArrays batch;

    explicit Drawn(const std::vector<Graph>& graphs) : schema(schema_of_relations())
    {
        const u32 relations = schema->num_relations();
        std::vector<i32> objects, entities{0}, offsets{0}, arg_offsets{0}, args;
        for (const Graph& graph : graphs)
        {
            objects.push_back(static_cast<i32>(graph.entities));
            for (u32 r = 0; r < relations; ++r)
            {
                i32 tuples = 0;
                for (const auto& [relation, of] : graph.tuples)
                    if (relation == r)
                    {
                        ++tuples;
                        for (const i32 e : of)
                            args.push_back(e + entities.back());
                    }
                offsets.push_back(offsets.back() + tuples);
                arg_offsets.push_back(static_cast<i32>(args.size()));
            }
            entities.push_back(entities.back() + static_cast<i32>(graph.entities));
        }
        rl::ArrayBundle::Builder build;
        const auto add = [&](const char* name, std::vector<i32> values)
        {
            const i64 extent = static_cast<i64>(values.size());
            build.add(name, rl::DType::I32, {extent}, std::move(values));
        };
        const i64 all = entities.back();
        add("num_objects", std::move(objects));
        add("entity_offsets", std::move(entities));
        add("relation_offsets", std::move(offsets));
        add("relation_arg_offsets", std::move(arg_offsets));
        add("relation_args", std::move(args));
        build.add("entity_role", rl::DType::U8, {all}, std::vector<u8>(static_cast<usize>(all), 0));
        add("entity_ref", std::vector<i32>(static_cast<usize>(all), 0));
        build.scalar("num_graphs", static_cast<i64>(graphs.size()));
        bundle = std::make_shared<const rl::ArrayBundle>(build.build());
        batch = wl::BatchArrays::of(*bundle, *schema);
    }

    [[nodiscard]] std::shared_ptr<const wl::Rule> rule(Neighbors neighbors = Neighbors::Multiset) const
    {
        return wl::Rule::create(*schema, ignoring({}, neighbors));
    }

private:
    static std::shared_ptr<const EncodingSchema> schema_of_relations()
    {
        const auto domain = frontend::Domain::from_string(
            "(define (domain d) (:requirements :strips)"
            " (:predicates (p ?x ?y) (q ?x ?y) (r ?x ?y ?z) (s ?x ?y ?z) (u ?x) (z))"
            " (:action a :parameters (?x) :precondition (u ?x) :effect (not (u ?x))))");
        const auto task = Task::create(
            *domain->instantiate_string("(define (problem p) (:domain d) (:objects a) (:init (z)) (:goal (z)))"));
        EncodingSpec spec;
        for (const auto& [name, arity] : std::vector<std::pair<std::string, u32>>{
                 {"p", 2}, {"q", 2}, {"r", 3}, {"s", 3}, {"u", 1}, {"z", 0}})
        {
            const Facts facts = spec.facts({name, arity});
            spec.relation(name, facts, facts.objects());
        }
        return FlatEncoder::create(rl::TaskTable::single(task), spec)->schema_ptr();
    }
};

/// Cycles of the given lengths under one relation.
Drawn::Graph cycles(const std::vector<u32>& lengths, Drawn::Relation relation = Drawn::P)
{
    Drawn::Graph out;
    for (const u32 length : lengths)
    {
        for (u32 e = 0; e < length; ++e)
            out.tuples.push_back({relation,
                                  {static_cast<i32>(out.entities + e),
                                   static_cast<i32>(out.entities + (e + 1) % length)}});
        out.entities += length;
    }
    return out;
}

/// Graphs of up to `most` entities with many that look alike: a few tuples of one or two relations, some of them twice,
/// and unions of cycles.
std::vector<Drawn::Graph> drawn_graphs(u32 count, u32 most, u32 seed)
{
    std::mt19937 rng(seed);
    const auto below = [&](u32 n) { return static_cast<u32>(rng() % n); };
    constexpr std::array<u32, 6> k_arity = {2, 2, 3, 3, 1, 0};
    std::vector<Drawn::Graph> out;
    while (out.size() < count)
    {
        Drawn::Graph graph{below(most + 1), {}};
        if (graph.entities > 1 && below(3) == 0)
        {
            const u32 n = graph.entities;
            for (const Drawn::Relation relation : {Drawn::P, below(2) == 0 ? Drawn::P : Drawn::Q})
            {
                std::vector<i32> to(n);
                std::iota(to.begin(), to.end(), 0);
                std::ranges::shuffle(to, rng);
                for (u32 e = 0; e < n; ++e)
                    graph.tuples.push_back({relation, {static_cast<i32>(e), to[e]}});
            }
        }
        else
        {
            const std::array<u32, 2> relations = {below(6), below(6)};
            for (u32 i = below(7); i > 0; --i)
            {
                const u32 r = relations[below(2)];
                std::vector<i32> args;
                for (u32 p = 0; p < k_arity[r] && graph.entities != 0; ++p)
                    args.push_back(static_cast<i32>(below(graph.entities)));
                if (args.size() == k_arity[r])
                    graph.tuples.push_back({static_cast<Drawn::Relation>(r), args});
            }
            if (!graph.tuples.empty() && below(3) == 0)
                graph.tuples.push_back(graph.tuples[below(static_cast<u32>(graph.tuples.size()))]);
        }
        out.push_back(graph);
    }
    return out;
}

TEST(WlTuples, AnyTuplesHaveTheClassesOfExactRefinement)
{
    ThreadPool pool(1);
    const Drawn drawn(drawn_graphs(120, 4, 1));
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
        for (const auto& [k, variant] : k_all_steps)
        {
            SCOPED_TRACE(::testing::Message() << "k=" << k << " " << to_string(variant) << " " << to_string(neighbors));
            compare(*drawn.bundle, *drawn.schema, ignoring({}, neighbors), k, variant, 2, pool);
        }
}

TEST(WlTuples, EachStepTellsMoreApart)
{
    ThreadPool pool(1);
    using Tuples = std::vector<std::pair<Drawn::Relation, std::vector<i32>>>;
    using enum Drawn::Relation;
    // the triples (x, 2 + y, 4 + z) of an even sum under r, and those of a given parity under s; u tells the pairs of
    // entities apart that are alike
    const auto parity = [](i32 odd)
    {
        Drawn::Graph out{6, {{U, {0}}, {U, {1}}, {Q, {2, 3}}, {Q, {3, 2}}}};
        for (i32 i = 0; i < 8; ++i)
        {
            const std::vector<i32> args = {i >> 2, 2 + (i >> 1 & 1), 4 + (i & 1)};
            const i32 sum = (i >> 2) + (i >> 1 & 1) + (i & 1);
            if (sum % 2 == 0)
                out.tuples.push_back({R, args});
            if (sum % 2 == odd)
                out.tuples.push_back({S, args});
        }
        return out;
    };
    // two strongly regular graphs of 16 entities
    const auto regular = [](bool shrikhande)
    {
        Drawn::Graph out{16, {}};
        for (i32 a = 0; a < 16; ++a)
            for (i32 b = 0; b < 16; ++b)
            {
                const i32 x = (a / 4 - b / 4 + 4) % 4, y = (a % 4 - b % 4 + 4) % 4;
                const bool one_step = x * y == 0 && x + y != 0 && x + y != 2, corner = x == y && x % 2 == 1;
                if (shrikhande ? one_step || corner : a != b && x * y == 0)
                    out.tuples.push_back({P, {a, b}});
            }
        return out;
    };
    // the two graphs, and the first step that tells them apart
    const std::vector<std::tuple<Drawn::Graph, Drawn::Graph, usize>> pairs = {
        {{2, Tuples{{P, {0, 0}}, {P, {1, 1}}}}, {2, Tuples{{P, {0, 1}}, {P, {1, 0}}}}, 1},
        {{4, Tuples{{P, {0, 1}}, {Q, {0, 1}}, {P, {2, 3}}, {Q, {2, 3}}}},
         {4, Tuples{{P, {0, 1}}, {Q, {0, 3}}, {P, {2, 3}}, {Q, {2, 1}}}},
         1},
        {cycles({6}), cycles({3, 3}), 2},
        {parity(0), parity(1), 3},
        {regular(false), regular(true), 4}};
    for (usize i = 0; i < pairs.size(); ++i)
    {
        const auto& [a, b, first] = pairs[i];
        const Drawn drawn({a, b});
        for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
            for (usize step = 0; step < k_all_steps.size(); ++step)
            {
                const auto& [k, variant] = k_all_steps[step];
                const Stable got = stable(*drawn.rule(neighbors), drawn.batch, pool, k, variant);
                EXPECT_EQ(got.graph[0] != got.graph[1], step >= first)
                    << "pair " << i << " k=" << k << " " << to_string(variant) << " " << to_string(neighbors);
            }
    }
}

/// The colours of a call by the bodies of wl.hpp and wl_tuples.hpp as a device runs them: `lanes` threads to a graph,
/// `wide` of them to a line of the folklore fold, which go on from graph to graph without a sync() of their own. The
/// scratch begins at `epoch`, with entries of earlier ones in its slots.
template<class I, class Memory = AtomicMemory>
std::pair<Rows, Stable> by_lanes(const wl::Rule& rule, const wl::BatchArrays& batch, const wl::BatchView<I>& view,
                                 u32 k, Variant variant, u32 rounds, u32 lanes, u32 wide, u32 epoch = 1,
                                 const Memory& memory = {})
{
    const u64 G = batch.graphs, E = batch.entities, T = batch.tuples;
    Below<I> below(rule.view(), view, epoch);
    const u64 most = below.entities, size = wl::tuples_of(k, most), args = rule.view().set ? below.arguments : 0;
    std::vector<u32> number(most), member(size);
    Words label(most), color(size), heard(size), work(wl::work_extent(k, variant, most)),
        pairs(k == 3 ? most * most : 0), message(args), slot(2 * args, 0), lines(u64{lanes / wide} * 2 * most);
    below.leave_entries(slot, epoch);
    Rows rows{std::vector(rounds + 1, Words(G, 0)), std::vector(rounds + 1, Words(E, 0)),
              std::vector(rounds + 1, Words(T, 0))};
    Stable last{Words(G, 0), Words(E, 0), Words(T, 0), std::vector<i32>(G, 0), 0, std::vector<u8>(G, 0)};
    const auto crew_of = [&](u32 members) { return std::make_unique<Crew>(members, [&memory] { memory.land(); }); };
    const std::unique_ptr<Crew> crew = crew_of(lanes);
    std::vector<std::unique_ptr<Crew>> line_crews;
    for (u32 i = 0; i < lanes / wide; ++i)
        line_crews.push_back(crew_of(wide));
    std::vector<std::jthread> threads;
    for (u32 lane = 0; lane < lanes; ++lane)
        threads.emplace_back(
            [&, lane]
            {
                const CrewGroup group{crew.get(), lane}, line{line_crews[lane / wide].get(), lane % wide};
                const wl::LineFold<CrewGroup, Memory> fold{line, memory, lane / wide, lanes / wide,
                                                           lines.data() + u64{lane / wide} * 2 * most};
                wl::Scratch<I> first_level = below.of_lane();
                wl::TupleScratch own{color.data(), heard.data(),   work.data(), member.data(), pairs.data(),
                                     message.data(), slot.data(), slot.size(), epoch};
                for (u64 g = 0; g < G; ++g)
                {
                    const u32 range = static_cast<u32>(view.entity_offsets[g + 1] - view.entity_offsets[g]);
                    wl::TupleGraph<I> graph{g, below.cells.data(), 0, 0, number.data(), label.data()};
                    {
                        const wl::GraphColors<I, CrewGroup, Memory> labels(rule.view(), view, g, group, memory,
                                                                           first_level);
                        graph.cells = labels.cells();
                        const auto label_of = [&](u64 c)
                        {
                            memory.tarry(lane);
                            return c;
                        };
                        graph.entities = wl::number_entities(group, range, below.color.data(), label_of, number.data(),
                                                             label.data());
                    }
                    AddingSink sink{rows, g};
                    if (k == 2)
                        wl::refine_tuples<2>(rule.view(), view, graph, variant, rounds, true, group, memory, fold, own,
                                             sink);
                    else
                        wl::refine_tuples<3>(rule.view(), view, graph, variant, rounds, true, group, memory, fold, own,
                                             sink);
                    AddingStableSink stable_sink{last, g};
                    const u32 step = wl::step_of(k, variant);
                    const auto first = wl::stable_graph(rule.view(), view, g, step, ~u32{0}, true, group, memory,
                                                        first_level, stable_sink);
                    if (first.outcome != wl::Outcome::Open)
                        continue;
                    graph.cells = first.cells;
                    graph.entities = wl::number_entities(
                        group, range, below.color.data(), [&](u64 c) { return first.label(c); }, number.data(),
                        label.data());
                    const wl::Outcome outcome =
                        k == 2 ? wl::stable_tuples<2>(rule.view(), view, graph, step, ~u32{0}, true, group, memory,
                                                      fold, own, stable_sink)
                               : wl::stable_tuples<3>(rule.view(), view, graph, step, ~u32{0}, true, group, memory,
                                                      fold, own, stable_sink);
                    EXPECT_EQ(outcome, wl::Outcome::Stable);
                }
            });
    threads.clear();
    memory.land();  // what the lanes wrote after their last sync()
    return {rows, last};
}

TEST(WlTuples, SeveralLanesPerGraphGiveTheColorsOfOne)
{
    ThreadPool pool(1);
    const auto expect_same_bits = [&](const wl::Rule& rule, const wl::BatchArrays& batch, const auto& view, u32 k,
                                      Variant variant, u32 lanes, u32 wide)
    {
        SCOPED_TRACE(::testing::Message() << "k=" << k << " " << to_string(variant) << " lanes " << lanes << "/"
                                          << wide);
        const auto [rows, last] = by_lanes(rule, batch, view, k, variant, 1, lanes, wide);
        const Rows reference = refine(rule, batch, pool, k, 1, {}, variant);
        EXPECT_EQ(rows.graph, reference.graph);
        EXPECT_EQ(rows.entity, reference.entity);
        EXPECT_EQ(rows.tuple, reference.tuple);
        EXPECT_EQ(last, stable(rule, batch, pool, k, variant));
    };
    const Drawn small(drawn_graphs(12, 4, 2)), wide(drawn_graphs(6, 7, 3));
    // the relations of a preset have no tuple twice, so that some places need no table
    const auto rows = em::make_batch(em::table_of("gripper", {"p01"}), 2, true, 3);
    FlatOptions options = test::encoder_options();
    options.statics = Statics::Shared;
    options.index = IndexType::I64;
    const auto encoder = FlatEncoder::create(rows.table, options);
    const auto bundle = encoder->encode(em::host_input(rows, rows.count, {}));
    const auto preset = wl::BatchArrays::of(*bundle, encoder->schema());
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
    {
        SCOPED_TRACE(to_string(neighbors));
        for (const auto& [k, variant] : std::span(k_all_steps).subspan(1))
        {
            expect_same_bits(*small.rule(neighbors), small.batch, small.batch.narrow, k, variant, 6, 3);
            if (k == 2)
                expect_same_bits(*wide.rule(neighbors), wide.batch, wide.batch.narrow, k, variant, 8, 1);
            if (k == 2)
                expect_same_bits(*wl::Rule::create(encoder->schema(), ignoring({}, neighbors)), preset, preset.wide, k,
                                 variant, 4, 2);
        }
    }
}

TEST(WlTuples, AWriteMayReachTheOtherLanesAsLateAsTheNextSync)
{
    ThreadPool pool(1);
    LateMemory::Writes writes;
    const auto check = [&](const wl::Rule& rule, const wl::BatchArrays& batch, u32 k, Variant variant)
    {
        SCOPED_TRACE(::testing::Message() << "k=" << k << " " << to_string(variant));
        const auto [rows, last] = by_lanes(rule, batch, batch.narrow, k, variant, 1, 4, 2, 1, LateMemory{&writes});
        const Rows reference = refine(rule, batch, pool, k, 1, {}, variant);
        EXPECT_EQ(rows.graph, reference.graph);
        EXPECT_EQ(rows.entity, reference.entity);
        EXPECT_EQ(rows.tuple, reference.tuple);
        EXPECT_EQ(last, stable(rule, batch, pool, k, variant));
    };
    const Drawn drawn(drawn_graphs(10, 4, 8));
    // without the goals, the entities of the history follow entities that are not there
    auto rows = em::make_batch(em::table_of("gripper", {"p01"}), 2, true, 3);
    em::add_layered_rows(rows, 3, 4, 6);
    em::Config config;
    for (const em::Config& each : em::layered_configs())
        if (std::string_view(each.name) == "history_targets_with_goal_targets_virtual")
            config = each;
    config.inputs.constants = false;
    const auto encoder = FlatEncoder::create(rows.table, config.options);
    const auto bundle = encoder->encode(em::host_input(rows, rows.count, config.inputs));
    const auto history = wl::BatchArrays::of(*bundle, encoder->schema());
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
    {
        SCOPED_TRACE(to_string(neighbors));
        for (const auto& [k, variant] : std::span(k_all_steps).subspan(1))
            check(*drawn.rule(neighbors), drawn.batch, k, variant);
        const auto without = wl::Rule::create(encoder->schema(), ignoring({"goals"}, neighbors));
        const Words labels = refine(*without, history, pool, 1, 0).entity[0];
        const std::span first(labels.data(), static_cast<usize>(history.narrow.entity_offsets[1]));
        ASSERT_TRUE(std::any_of(std::ranges::find(first, u64{0}), first.end(), [](u64 color) { return color != 0; }));
        for (const auto variant : {Variant::Oblivious, Variant::Folklore})
            check(*without, history, 2, variant);
    }
}

/// The colours of level K of a graph without tuples, set by hand.
template<u32 K>
struct HeldColors
{
    using Fold = wl::LineFold<CrewGroup, AtomicMemory>;
    using Colors = wl::TupleColors<K, i32, CrewGroup, AtomicMemory, Fold>;

    HeldColors(u32 entities, u32 lanes)
        : color(wl::tuples_of(K, entities)), heard(color.size()),
          work(wl::work_extent(K, Variant::Oblivious, entities)), member(color.size()), crew(lanes)
    {
        graph.entities = entities;
    }

    /// The answer of `call(colors)`, which every lane gives.
    bool on_lanes(const auto& call)
    {
        std::vector<u8> answers(crew.calls.size());
        std::vector<std::jthread> threads;
        for (u32 lane = 0; lane < answers.size(); ++lane)
            threads.emplace_back(
                [&, lane]
                {
                    const CrewGroup group{&crew, lane};
                    const AtomicMemory memory;
                    const Fold fold{group, memory};
                    wl::TupleScratch scratch;
                    scratch.color = color.data();
                    scratch.heard = heard.data();
                    scratch.work = work.data();
                    scratch.member = member.data();
                    answers[lane] = call(Colors(rule, batch, graph, group, memory, fold, scratch)) ? 1 : 0;
                });
        threads.clear();
        EXPECT_EQ(answers, std::vector<u8>(answers.size(), answers[0]));
        return answers[0] != 0;
    }

    Words color, heard, work;
    std::vector<u32> member;
    wl::RuleView rule;
    wl::BatchView<i32> batch;
    wl::TupleGraph<i32> graph;
    Crew crew;
};

/// One of a few colours that all begin at the first slot of a table and mostly have the same low half.
u64 close_color(std::mt19937& random) { return u64{random() % 4} << 32 | (1 + random() % 2); }

/// How often TupleColors gave each of its answers.
struct Answers
{
    u32 split = 0, kept = 0, settled = 0, open = 0;
};

/// The classes that TupleColors keeps over colours that are close to each other, against classes by (class before,
/// colour).
template<u32 K>
void expect_splits(u32 entities, u32 lanes, u32 seed, Answers& seen)
{
    SCOPED_TRACE(::testing::Message() << "k=" << K << " lanes " << lanes << " seed " << seed);
    using Colors = HeldColors<K>::Colors;
    HeldColors<K> held(entities, lanes);
    std::mt19937 random(seed);
    const u64 size = held.color.size();
    Words classes(size, 1);
    usize count = 1;
    for (u32 round = 0; round < 12; ++round)
    {
        // every third round gives a class one colour, which other classes may have too, and the others few k-tuples a
        // colour of their own
        std::map<u64, u64> of_class;
        for (u64 u = 0; u < size; ++u)
        {
            held.color[u] = of_class.try_emplace(classes[u], close_color(random)).first->second;
            if (round % 3 != 2 && random() % 4 == 0)
                held.color[u] = close_color(random);
        }
        std::map<std::pair<u64, u64>, u64> ids;
        for (u64 u = 0; u < size; ++u)
            classes[u] = ids.try_emplace({classes[u], held.color[u]}, ids.size() + 1).first->second;
        const bool more = held.on_lanes(
            [&](const Colors& colors)
            {
                if (round != 0)
                    return colors.split();
                colors.classify();
                return true;
            });
        if (round != 0)
        {
            EXPECT_EQ(more, ids.size() > count) << "round " << round;
            ++(more ? seen.split : seen.kept);
        }
        count = ids.size();
        Words members(held.member.begin(), held.member.end());
        for (u64& of : members)
            ++of;
        EXPECT_TRUE(same_classes(members, classes)) << "round " << round;
        for (u64 u = 0; u < size; ++u)
            ASSERT_EQ(classes[held.member[u]], classes[u]);
        std::set<u64> alone;
        for (u64 e = 0; e < entities; ++e)
            alone.insert(classes[K == 2 ? e * entities + e : (e * entities + e) * entities + e]);
        const bool all_differ = alone.size() == entities;
        EXPECT_EQ(held.on_lanes([](const Colors& colors) { return colors.settled(); }), all_differ)
            << "round " << round;
        ++(all_differ ? seen.settled : seen.open);
    }
}

TEST(WlTuples, AClassIsSplitByItsOwnColorsAlone)
{
    Answers pairs, triples;
    for (const u32 lanes : {1u, 3u})
        for (u32 seed = 0; seed < 4; ++seed)
        {
            expect_splits<2>(6, lanes, seed, pairs);
            expect_splits<3>(4, lanes, seed, triples);
        }
    for (const Answers& seen : {pairs, triples})
        for (const u32 count : {seen.split, seen.kept, seen.settled, seen.open})
            EXPECT_GT(count, 4u);
}

/// The folklore fold over the set of two terms that differ in the j-th of their K colours alone, whose hashes are
/// different but have one low half and begin at one slot.
template<u32 K>
void expect_whole_terms()
{
    constexpr u32 n = 2;
    const auto entry_of = [](u64 hash) { return std::pair(static_cast<u32>(hash), wl::slot_of(hash, 2 * n)); };
    std::array<u64, 2> words = {1, u64{1} << 32 | 1};  // of the product, each with a word 1
    if (K == 3)
    {
        std::map<std::pair<u32, u64>, u64> seen;
        u64 word = 0;
        while (seen.try_emplace(entry_of(hash::mix64(word)), word).second)
            ++word;
        words = {seen.at(entry_of(hash::mix64(word))), word};
    }
    const auto hash_of = [](u64 word) { return K == 2 ? word : hash::mix64(word); };
    ASSERT_NE(hash_of(words[0]), hash_of(words[1]));
    ASSERT_EQ(entry_of(hash_of(words[0])), entry_of(hash_of(words[1])));
    const u64 size = wl::tuples_of(K, n);
    // from w to w + 1 among the k-tuples whose j-th colours the first k-tuple reads
    const std::array<u64, 3> stride = K == 2 ? std::array<u64, 3>{1, n, 0} : std::array<u64, 3>{n * n, n, 1};
    for (u32 j = 0; j < K; ++j)
    {
        Words mixed(K * size, K == 2 ? 1 : 0), into(size, 0), slot(2 * n);
        for (u64 w = 0; w < n; ++w)
            mixed[j * size + w * stride[j]] = words[w];
        const encoding::detail::SoloGroup solo;
        const wl::SoloMemory memory;
        wl::LineFold<encoding::detail::SoloGroup, wl::SoloMemory>{solo, memory, 0, 1, slot.data()}.template add<K>(
            true, n, mixed.data(), into.data());
        EXPECT_EQ(into[0], hash_of(words[0]) + hash_of(words[1])) << "k=" << K << " place " << j;
    }
}

/// One round of the oblivious variant over sets, against the sets of the colours that each k-tuple has in its lines.
template<u32 K>
void expect_sets_of_lines(u32 entities, u32 lanes, u32 seed)
{
    SCOPED_TRACE(::testing::Message() << "k=" << K << " lanes " << lanes << " seed " << seed);
    HeldColors<K> held(entities, lanes);
    held.rule.set = true;
    for (u32 j = 0; j < K; ++j)
        held.rule.levels[K - 2].place[j] = j + 1;
    std::mt19937 random(seed);
    std::ranges::generate(held.color, [&] { return close_color(random); });
    std::map<std::pair<u64, std::vector<std::set<u64>>>, u64> ids;
    Words wanted;
    for (u64 u = 0; u < held.color.size(); ++u)
    {
        std::vector<std::set<u64>> lines;
        for (u64 stride = 1; stride < held.color.size(); stride *= entities)
        {
            lines.emplace_back();
            for (u64 w = 0; w < entities; ++w)
                lines.back().insert(held.color[u - u / stride % entities * stride + w * stride]);
        }
        wanted.push_back(ids.try_emplace({held.color[u], lines}, ids.size() + 1).first->second);
    }
    (void)held.on_lanes(
        [](const HeldColors<K>::Colors& colors)
        {
            colors.step(Variant::Oblivious);
            return true;
        });
    EXPECT_TRUE(same_classes(held.color, wanted));
    EXPECT_GT(ids.size(), 8u);
}

TEST(WlTuples, SetsHoldWholeColors)
{
    expect_whole_terms<2>();
    expect_whole_terms<3>();
    for (const u32 lanes : {1u, 3u})
        for (u32 seed = 0; seed < 6; ++seed)
        {
            expect_sets_of_lines<2>(5, lanes, seed);
            expect_sets_of_lines<3>(3, lanes, seed);
            constexpr u32 n = 9;
            std::mt19937 random(seed);
            Words terms(n), slot(2 * n), sums(lanes);
            std::ranges::generate(terms, [&] { return close_color(random); });
            Crew crew(lanes);
            {
                std::vector<std::jthread> threads;
                for (u32 lane = 0; lane < lanes; ++lane)
                    threads.emplace_back(
                        [&, lane]
                        {
                            sums[lane] = wl::sum_distinct(
                                CrewGroup{&crew, lane}, AtomicMemory{}, n, slot.data(), [&](u32 w) { return terms[w]; },
                                [&](u32 w, u32 other) { return terms[w] == terms[other]; });
                        });
            }
            const std::set<u64> distinct(terms.begin(), terms.end());
            EXPECT_EQ(sums, Words(lanes, std::accumulate(distinct.begin(), distinct.end(), u64{0})));
            EXPECT_LT(distinct.size(), terms.size());
        }
}

TEST(WlTuples, TheFoldsAgreeForEverySize)
{
    // the host folds a graph in blocks of 64 entities, four at a time
    ThreadPool pool(1);
    std::vector<Drawn::Graph> graphs;
    for (const u32 n : {0u, 1u, 2u, 3u, 5u, 31u, 32u, 33u, 64u, 65u, 127u})
    {
        graphs.push_back(n == 0 ? Drawn::Graph{} : cycles({n}));
        if (n != 0)
            graphs.back().tuples.push_back({Drawn::Q, {0, static_cast<i32>(n / 2)}});
    }
    const Drawn drawn(graphs), few({graphs.begin(), graphs.begin() + 6});
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
    {
        const auto rule = drawn.rule(neighbors);
        const Rows reference = refine(*rule, drawn.batch, pool, 2, 1);
        EXPECT_EQ(by_lanes(*rule, drawn.batch, drawn.batch.narrow, 2, Variant::Folklore, 1, 1, 1).first.graph,
                  reference.graph);
        const Rows triples = refine(*rule, few.batch, pool, 3, 1);
        EXPECT_EQ(by_lanes(*rule, few.batch, few.batch.narrow, 3, Variant::Folklore, 1, 1, 1).first.graph,
                  triples.graph);
    }
}

TEST(WlTuples, TheTablesOfAScratchStartAgainWhenItsEpochsEnd)
{
    ThreadPool pool(1);
    const Drawn drawn(drawn_graphs(20, 4, 5));
    const auto rule = drawn.rule(Neighbors::Set);
    for (const auto& [k, variant] : std::span(k_all_steps).subspan(1))
    {
        const Rows reference = refine(*rule, drawn.batch, pool, k, 1, {}, variant);
        const Stable final_reference = stable(*rule, drawn.batch, pool, k, variant);
        // the epochs end at another place of the call each time
        for (u32 before = 1; before <= 40; ++before)
        {
            const auto [rows, last] =
                by_lanes(*rule, drawn.batch, drawn.batch.narrow, k, variant, 1, 2, 1, ~u32{0} - before);
            ASSERT_EQ(rows.graph, reference.graph) << before;
            ASSERT_EQ(last, final_reference) << before;
        }
    }
}

TEST(Wl, TooFewRoundsGiveNoColors)
{
    ThreadPool pool(1);
    const auto rows = em::make_batch(em::table_of("blocks", {"smedium", "probBLOCKS-8-0"}), 40, true, 3);
    const auto encoder = FlatEncoder::create(rows.table, test::encoder_options());
    const auto bundle = encoder->encode(em::host_input(rows, rows.count, {}));
    const Model blocks(*bundle, encoder->schema());
    // paths of different lengths, a two-sided one, and cycles, which only a folklore step tells apart
    std::vector<Drawn::Graph> graphs = {cycles({6}), cycles({3, 3}), cycles({3, 4}), cycles({4, 4, 4})};
    for (i32 n = 2; n < 12; ++n)
    {
        Drawn::Graph path{static_cast<u32>(2 * n), {}};
        for (i32 e = 0; e + 1 < n; ++e)
            for (const i32 side : {0, n})
                path.tuples.push_back({Drawn::P, {side + e, side + e + 1}});
        graphs.push_back(path);
    }
    const Drawn drawn(graphs);
    const Model model(*drawn.bundle, *drawn.schema);
    const auto check = [&](const wl::Rule& rule, const wl::BatchArrays& batch, const Model& of, usize step)
    {
        const auto& [k, variant] = k_all_steps[step];
        // every step on the way needs its last round and one more
        std::vector<Stable> steps;
        for (usize i = 0; i <= step; ++i)
            steps.push_back(stable(rule, batch, pool, k_all_steps[i].first, k_all_steps[i].second));
        const Stable& all = steps.back();
        EXPECT_EQ(all.status, 0u);
        i32 most = 0;
        for (const Stable& each : steps)
            most = std::max(most, *std::ranges::max_element(each.round));
        for (u32 rounds = 1; rounds <= static_cast<u32>(most) + 1; ++rounds)
        {
            SCOPED_TRACE(::testing::Message() << "k=" << k << " " << to_string(variant) << " rounds " << rounds);
            const Stable got = stable(rule, batch, pool, k, {rounds, 0}, {}, variant);
            bool cut = false;
            for (u64 g = 0; g < batch.graphs; ++g)
            {
                const bool found = std::ranges::all_of(
                    steps, [&](const Stable& each) { return each.round[g] + 1 <= static_cast<i32>(rounds); });
                cut |= !found;
                EXPECT_EQ(got.graph[g], found ? all.graph[g] : 0);
                EXPECT_EQ(got.round[g], found ? all.round[g] : -1);
                EXPECT_EQ(got.settled[g], found ? all.settled[g] : 0);
                for (u64 e = of.first[g]; e < of.first[g + 1]; ++e)
                    EXPECT_EQ(got.entity[e], found ? all.entity[e] : 0);
                for (const Model::Tuple& t : of.cells[g])
                    EXPECT_EQ(got.tuple[t.at], found ? all.tuple[t.at] : 0);
            }
            EXPECT_EQ(got.status, cut ? wl::k_cut_rounds : 0u);
            EXPECT_EQ(cut, rounds <= static_cast<u32>(most));
        }
        return most;
    };
    EXPECT_GT(check(*wl::Rule::create(encoder->schema()), wl::BatchArrays::of(*bundle, encoder->schema()), blocks, 0),
              1);
    for (usize step = 0; step < k_all_steps.size(); ++step)
        EXPECT_GT(check(*drawn.rule(), drawn.batch, model, step), 1);
}

/// Layers of three entities, each joined to the next one by p. Under q the first layer keeps its entity 0 and swaps the
/// other two, the second one keeps 2 and swaps 0 and 1: level 1 sees the layers alone, and the pairs that have both
/// relations tell all entities apart.
Drawn::Graph braid(i32 layers)
{
    Drawn::Graph out{static_cast<u32>(3 * layers), {}};
    for (i32 e = 0; e + 3 < 3 * layers; ++e)
        out.tuples.push_back({Drawn::P, {e, e + 3}});
    for (const auto& [from, to] : {std::pair{0, 3}, {1, 5}, {2, 4}, {3, 7}, {4, 6}, {5, 8}})
        out.tuples.push_back({Drawn::Q, {from, to}});
    return out;
}

TEST(WlTuples, ALargeGraphNeedsTheThirdLevelOnlyIfTheSecondDoesNotSettleIt)
{
    EXPECT_EQ(wl::entity_limit(2, 2, 0), 512u);
    EXPECT_EQ(wl::entity_limit(3, 3, 0), 64u);
    EXPECT_EQ(wl::entity_limit(2, 2, 7), 7u);
    EXPECT_EQ(wl::entity_limit(3, 3, 7), 7u);
    EXPECT_EQ(wl::entity_limit(2, 3, 7), 512u);
    EXPECT_EQ(wl::entity_limit(2, 3, 700), 700u);
    ThreadPool pool(1);
    const Drawn apart({braid(24)}), alike({cycles({36, 36})});  // 72 entities, more than level 3 takes by default
    // three layers and a path, whose entities level 1 tells apart: one entity more than level 2 takes
    Drawn::Graph layers_and_path = braid(3);
    layers_and_path.entities = 513;
    for (i32 e = 9; e + 1 < 513; ++e)
        layers_and_path.tuples.push_back({Drawn::P, {e, e + 1}});
    const Drawn large({layers_and_path});
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
    {
        const auto rule = apart.rule(neighbors);
        const auto classes = [](const Stable& got) { return std::set(got.entity.begin(), got.entity.end()).size(); };
        EXPECT_EQ(classes(stable(*rule, apart.batch, pool, 1)), 24u);
        const Stable second = stable(*rule, apart.batch, pool, 2, Variant::Oblivious);
        EXPECT_EQ(classes(second), 72u);
        EXPECT_GT(second.round[0], 0);
        for (const auto& [k, variant] : std::span(k_all_steps).subspan(2))
        {
            const Stable got = stable(*rule, apart.batch, pool, k, variant);
            EXPECT_EQ(classes(got), 72u);
            EXPECT_EQ(got.round, (std::vector<i32>{0}));
            EXPECT_NE(got.graph, second.graph);
        }
        for (const auto variant : {Variant::Oblivious, Variant::Folklore})
        {
            expect_invalid([&] { (void)stable(*rule, alike.batch, pool, 3, variant); },
                           "graph 0 has 72 entities, k=3 takes graphs of up to 64");
            // a limit is that of level 3: level 2 takes what it takes without one, or more if level 3 does
            for (const u64 limit : {1u, 71u})
            {
                expect_invalid([&] { (void)stable(*rule, alike.batch, pool, 3, {{}, limit}, {}, variant); },
                               "graph 0 has 72 entities, k=3 takes graphs of up to " + std::to_string(limit));
                EXPECT_EQ(stable(*rule, apart.batch, pool, 3, {{}, limit}, {}, variant),
                          stable(*rule, apart.batch, pool, 3, variant));
            }
            for (const u64 limit : {0u, 80u})
                expect_invalid([&] { (void)stable(*rule, large.batch, pool, 3, {{}, limit}, {}, variant); },
                               "graph 0 has 513 entities, k=2 takes graphs of up to 512");
        }
        expect_invalid([&] { (void)stable(*rule, large.batch, pool, 2); },
                       "graph 0 has 513 entities, k=2 takes graphs of up to 512");
        EXPECT_EQ(classes(stable(*rule, large.batch, pool, 1)), 507u);
        EXPECT_EQ(classes(stable(*rule, large.batch, pool, 3, {{}, 513})), 513u);
    }
}

/// The stable colours of level 1 by `lanes` lanes to a graph, all but the first of which take their time to report a
/// tuple.
template<class I>
Stable with_late_lanes(const wl::Rule& rule, const wl::BatchArrays& batch, const wl::BatchView<I>& view, u32 lanes)
{
    struct LateSink : AddingStableSink
    {
        bool late;
        void tuple(u64 t, u64 color) const
        {
            if (late)
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            AddingStableSink::tuple(t, color);
        }
    };
    const u64 G = batch.graphs;
    Below<I> below(rule.view(), view);
    Stable last{Words(G, 0), Words(batch.entities, 0), Words(batch.tuples, 0), std::vector<i32>(G, 0), 0,
                std::vector<u8>(G, 0)};
    Crew crew(lanes);
    std::vector<std::jthread> threads;
    for (u32 lane = 0; lane < lanes; ++lane)
        threads.emplace_back(
            [&, lane]
            {
                wl::Scratch<I> scratch = below.of_lane();
                for (u64 g = 0; g < G; ++g)
                {
                    LateSink sink{{last, g}, lane != 0};
                    (void)wl::stable_graph(rule.view(), view, g, 0, ~u32{0}, true, CrewGroup{&crew, lane},
                                           AtomicMemory{}, scratch, sink);
                }
            });
    threads.clear();
    return last;
}

TEST(Wl, ABatchOfTheSimpleGraphAloneHasTheColorsOfItsRelations)
{
    ThreadPool pool(1);
    u64 numeric = 0;
    std::vector<std::pair<std::string, rl::TaskTablePtr>> tables = {
        {"gripper", em::table_of("gripper", {"p01", "p02"})}, {"goals", em::table_of("goals", {"conjunctive"})}};
    for (const auto& c : em::numeric_corpus())
        tables.emplace_back(c.name, c.table);
    for (const auto& [name, table] : tables)
        for (const auto index : {IndexType::I32, IndexType::I64})
        {
            SCOPED_TRACE(::testing::Message() << name << " " << to_string(index));
            FlatOptions options = test::encoder_options();
            options.index = index;
            options.layout = Layout::Graph;
            const auto states = em::walk_rows(*table, 6, 7);
            const auto relations = FlatEncoder::create(table, options);
            options.outputs = {Output::Simple};
            const auto simple = FlatEncoder::create(table, options);
            numeric += simple->schema().has_numeric();
            const auto input = em::input_of(states);
            const auto wanted = relations->encode(input), given = simple->encode(input);
            ASSERT_EQ(given->find("relation_offsets"), nullptr);
            const auto a = wl::BatchArrays::of(*wanted, relations->schema());
            const auto b = wl::BatchArrays::of(*given, simple->schema());
            EXPECT_EQ(a.tuples, b.tuples);
            for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
                for (const std::vector<std::string>& ignore :
                     {std::vector<std::string>{}, std::vector<std::string>{"lane:static"}})
                    for (const auto& [k, variant] : std::span(k_all_steps).first(3))
                    {
                        const auto x = wl::Rule::create(relations->schema(), ignoring(ignore, neighbors));
                        const auto y = wl::Rule::create(simple->schema(), ignoring(ignore, neighbors));
                        const Rows r = refine(*x, a, pool, k, 1, {}, variant);
                        const Rows s = refine(*y, b, pool, k, 1, {}, variant);
                        EXPECT_EQ(r.graph, s.graph);
                        EXPECT_EQ(r.entity, s.entity);
                        EXPECT_EQ(r.tuple, s.tuple);
                        EXPECT_EQ(stable(*x, a, pool, k, variant), stable(*y, b, pool, k, variant));
                    }
            // the lanes of a graph list its cells together, however late one of them is with the graph before
            const auto rule = wl::Rule::create(simple->schema());
            const auto expect_stable = [&](const auto& view)
            {
                EXPECT_EQ(with_late_lanes(*rule, b, view, 3), stable(*rule, b, pool, 1));
            };
            index == IndexType::I64 ? expect_stable(b.wide) : expect_stable(b.narrow);
            const auto [rows, last] = index == IndexType::I64
                                          ? by_lanes(*rule, b, b.wide, 2, Variant::Oblivious, 1, 3, 1)
                                          : by_lanes(*rule, b, b.narrow, 2, Variant::Oblivious, 1, 3, 1);
            EXPECT_EQ(rows.graph, refine(*rule, b, pool, 2, 1, {}, Variant::Oblivious).graph);
            EXPECT_EQ(last, stable(*rule, b, pool, 2, Variant::Oblivious));
        }
    EXPECT_GT(numeric, 0u);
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

/// Everything that the refinement reads of a rule.
Words contents(const wl::Rule& rule, const EncodingSchema& schema)
{
    const wl::RuleView& v = rule.view();
    EXPECT_EQ(v.roles, schema.entity_role_names().size());
    Words out{v.relations, v.constants, v.max_arity, v.roles, v.fields, v.first_numeric, v.set, v.statics,
              v.numeric,   v.graph,     v.node,      v.tuple};
    const auto add = [&](const auto* values, usize count)
    {
        out.push_back(count);
        for (usize i = 0; i < count; ++i)
            out.push_back(static_cast<u64>(values[i]));
    };
    add(v.role, v.roles);
    add(v.role_flags, v.roles);
    add(v.constant, v.constants);
    add(v.relation, v.relations);
    add(v.flags, v.relations);
    add(v.arity, v.relations);
    add(v.key_position, v.relations);
    add(v.field, v.fields);
    add(v.read, v.max_arity);
    add(v.send, v.max_arity);
    add(v.stable, wl::k_steps);
    add(v.settled, wl::k_steps);
    for (const wl::LevelNames& level : v.levels)
    {
        add(level.equal, 8);
        add(level.fold, 3);
        add(level.place, 3);
        add(&level.level, 1);
        add(&level.graph, 1);
    }
    return out;
}

TEST(WlRule, SchemasOfOneFingerprintGiveOneRule)
{
    // presets over several domains and problems, with their physical options, and the definitions that extend them
    std::map<u64, std::vector<std::shared_ptr<const EncodingSchema>>> schemas;
    u64 made = 0;
    const auto take = [&](std::shared_ptr<const EncodingSchema> schema)
    {
        ++made;
        schemas[schema->fingerprint()].push_back(std::move(schema));
    };
    auto configs = em::configs();
    for (const em::Config& config : em::layered_configs())
        configs.push_back(config);
    for (const auto& [name, problem, predicate] :
         {std::array{"blocks", "smedium", "on"}, std::array{"blocks", "probBLOCKS-8-0", "on"},
          std::array{"gripper", "p01", "at"}, std::array{"gripper", "p02", "at"}})
    {
        const auto table = em::table_of(name, {problem});
        for (const em::Config& config : configs)
            for (const auto layout : {Layout::Graph, Layout::Relation})
                for (const auto statics : {Statics::Repeat, Statics::Shared})
                {
                    FlatOptions options = em::with(config.options, layout, IndexType::I32);
                    options.statics = statics;
                    take(FlatEncoder::create(table, options)->schema_ptr());
                    options.include_actions = true;
                    take(FlatEncoder::create(table, options)->schema_ptr());
                    if (statics == Statics::Shared)
                        continue;
                    for (const std::string again : {"again", "more"})
                    {
                        EncodingSpec spec = EncodingSpec::preset(with_physical(config.options, {}));
                        const Facts facts = spec.facts({predicate, 2});
                        spec.relation(again, facts, facts.objects());
                        PhysicalOptions physical;
                        physical.layout = layout;
                        take(FlatEncoder::create(table, spec, physical)->schema_ptr());
                    }
                }
    }
    for (const bool labels : {false, true})
        for (const Output output : {Output::Relations, Output::Simple})
            for (u32 twice = 0; twice < 2; ++twice)
                take(schema_of(
                    [&](FlatOptions& o)
                    {
                        o.outputs = output == Output::Simple ? Outputs{Output::Relations, output} : Outputs{output};
                        o.constant_labels = labels && output == Output::Simple;
                        o.history = true;
                    }));
    const std::vector<std::vector<std::string>> ignores = {{}, {"goals"}, {"lane:static"}, {"value:history_dt"}};
    // no words for a schema that has nothing of such a name
    const auto rule_of = [](const EncodingSchema& schema, const wl::Options& options) -> Words
    {
        try
        {
            return contents(*wl::Rule::create(schema, options), schema);
        }
        catch (const std::invalid_argument&)
        {
            return {};
        }
    };
    u64 compared = 0;
    std::set<Words> rules;
    for (const auto& [fingerprint, same] : schemas)
        for (const auto& ignore : ignores)
            for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
            {
                const Words first = rule_of(*same[0], ignoring(ignore, neighbors));
                EXPECT_FALSE(ignore.empty() && first.empty());
                rules.insert(first);
                for (const auto& schema : std::span(same).subspan(1))
                {
                    ASSERT_EQ(rule_of(*schema, ignoring(ignore, neighbors)), first) << fingerprint;
                    ++compared;
                }
            }
    EXPECT_GT(schemas.size(), 50u);
    EXPECT_GT(made, schemas.size() + 50);
    EXPECT_GT(compared, 300u);
    EXPECT_GT(rules.size(), 50u);
}
}  // namespace
