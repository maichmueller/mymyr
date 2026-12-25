#pragma once
// What the tests of the Weisfeiler-Leman refinement share: the host's calls with their results as rows, graphs with any
// tuples as a batch, and the lanes of a device as threads.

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
#include <thread>

namespace mymyr::test::wl_calls
{
using namespace mymyr::encoding;
using Words = std::vector<u64>;
using wl::Neighbors;
using wl::Variant;

/// The steps of the stable colours in order.
inline constexpr std::array<std::pair<u32, Variant>, wl::k_steps> k_all_steps = {
    {{1, Variant::Folklore}, {2, Variant::Oblivious}, {2, Variant::Folklore}, {3, Variant::Oblivious},
     {3, Variant::Folklore}}};

/// The rows of a call: per round the colours of the graphs, entities and tuples.
struct RoundRows
{
    std::vector<Words> graph, entity, tuple;
};

inline RoundRows refine(const wl::Rule& rule, const wl::BatchArrays& batch, ThreadPool& pool, u32 k, u32 rounds,
            const wl::Limits& limits = {}, Variant variant = Variant::Folklore)
{
    // what the call leaves unwritten would stay 7
    Words graph((rounds + 1) * batch.graph_extent, 7), entity((rounds + 1) * batch.entities, 7),
        tuple((rounds + 1) * batch.tuples, 7);
    EXPECT_EQ(wl::refine(rule, batch, pool, k, variant, rounds, limits, graph.data(), entity.data(), tuple.data()), 0u);
    RoundRows out;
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

inline Stable stable(const wl::Rule& rule, const wl::BatchArrays& batch, ThreadPool& pool, u32 k,
              const wl::Limits& limits = {}, std::span<const u8> graphs = {}, Variant variant = Variant::Folklore)
{
    Stable out{Words(batch.graph_extent, 7), Words(batch.entities, 7), Words(batch.tuples, 7),
               std::vector<i32>(batch.graph_extent, 7), 0, std::vector<u8>(batch.graph_extent, 7)};
    out.status = wl::stable(rule, batch, pool, k, variant, limits, graphs, out.graph.data(), out.entity.data(),
                            out.tuple.data(), out.round.data(), out.settled.data());
    return out;
}
inline Stable stable(const wl::Rule& rule, const wl::BatchArrays& batch, ThreadPool& pool, u32 k, Variant variant)
{
    return stable(rule, batch, pool, k, {}, {}, variant);
}

inline wl::Options ignoring(std::vector<std::string> names, Neighbors neighbors = Neighbors::Multiset)
{
    return {std::move(names), neighbors};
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
    template<class T>
    T take(T& at, T n) const
    {
        return std::atomic_ref(at).fetch_add(n, std::memory_order_relaxed);
    }
    void least(u64& at, u64 x) const
    {
        for (u64 was = load(at); x < was;)
            was = exchange(at, was, x);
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
    template<class T>
    T take(T& at, T n) const
    {
        return AtomicMemory{}.take(at, n);
    }
    void least(u64& at, u64 x) const { AtomicMemory{}.least(at, x); }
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
inline Drawn::Graph cycles(const std::vector<u32>& lengths, Drawn::Relation relation = Drawn::P)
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
inline std::vector<Drawn::Graph> drawn_graphs(u32 count, u32 most, u32 seed)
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
}  // namespace mymyr::test::wl_calls
