// Device environments of probabilistic tasks (GPU 0; they skip without a device): the device step (cuda::DeviceEnv,
// fast and general path) draws the outcomes of the host step (rl::HostEnv, which the Python tests compare with the
// task), bit for bit, over indices (out of range ones among them), labels (of no action among them), the random policy,
// one instance, tables of several and suites with deterministic domains.

#include "env_harness.hpp"
#include "mymyr/cuda/anytime.hpp"
#include "mymyr/cuda/astar.hpp"
#include "mymyr/cuda/batch_search.hpp"
#include "mymyr/cuda/brfs.hpp"
#include "mymyr/cuda/device_task.hpp"
#include "mymyr/cuda/ehc.hpp"
#include "mymyr/cuda/env_kernels.hpp"
#include "mymyr/cuda/expand.hpp"
#include "mymyr/cuda/gbfs.hpp"
#include "mymyr/cuda/heuristics.hpp"
#include "mymyr/cuda/multi_iw.hpp"
#include "mymyr/cuda/rollouts.hpp"
#include "mymyr/cuda/state_space.hpp"
#include "mymyr/cuda/suite_expand.hpp"
#include "mymyr/frontend/domain.hpp"
#include "mymyr/rl/expand.hpp"

#include <fstream>
#include <iterator>

using namespace mymyr;
using namespace mymyr::test;

namespace
{
TaskPtr probabilistic(const std::string& name)
{
    const auto dir = std::filesystem::path(MYMYR_TEST_DATA_DIR) / "probabilistic";
    TaskOptions o;
    o.atoms = TaskOptions::Atoms::Dense;
    const auto domain = frontend::Domain::from_file(dir / (name + ".pddl"));
    return Task::create(*domain->instantiate_file(dir / (name + "-p1.pddl")), o);
}

/// The all-outcomes determinization of a probabilistic task: a deterministic domain beside the probabilistic ones.
TaskPtr determinized(const Task& task)
{
    formalism::TaskData data = task.data();
    data.determinized = true;
    TaskOptions o;
    o.atoms = TaskOptions::Atoms::Dense;
    return Task::create(data, o);
}

TaskPtr parsed(const std::string& domain, const std::string& problem)
{
    TaskOptions o;
    o.atoms = TaskOptions::Atoms::Dense;
    return Task::create(*frontend::Domain::from_string(domain)->instantiate_string(problem), o);
}

std::string names(char prefix, u32 n)
{
    std::string out;
    for (u32 i = 0; i < n; ++i)
        out += " " + std::string(1, prefix) + std::to_string(i);
    return out;
}

/// An instance of the tires domain over n places: a ring of roads with chords, a spare at every second place.
TaskPtr tires(u32 n)
{
    const auto place = [n](u32 i) { return "l" + std::to_string(i % n); };
    std::string init = "(at l0)";
    for (u32 i = 0; i < n; ++i)
    {
        init += " (road " + place(i) + " " + place(i + 1) + ") (road " + place(i) + " " + place(i + 3) + ")";
        if (i % 2 == 0)
            init += " (spare " + place(i) + ")";
    }
    std::ifstream file(std::filesystem::path(MYMYR_TEST_DATA_DIR) / "probabilistic" / "tires.pddl");
    const std::string domain{std::istreambuf_iterator<char>(file), {}};
    return parsed(domain, "(define (problem t) (:domain tires) (:objects" + names('l', n) + " - place) (:init " + init +
                              ") (:goal (at " + place(n - 1) + ")))");
}

/// Many parameters over dynamic atoms (forward checking, sorted segments) and a parameter that only some outcomes name.
TaskPtr haul(u32 n)
{
    const std::string domain = R"((define (domain haul) (:requirements :typing :negative-preconditions :probabilistic-effects :equality)
 (:types box place cart)
 (:predicates (on ?b - box ?p - place) (near ?a ?b - place) (docked ?c - cart ?p - place) (in ?b - box ?c - cart)
              (hot ?b - box) (dented ?c - cart) (link ?x ?y - box))
 (:action tie :parameters (?x ?y ?z - box ?p ?q - place)
   :precondition (and (on ?x ?p) (on ?y ?p) (on ?z ?q) (near ?p ?q) (not (= ?x ?y)) (not (hot ?z)))
   :effect (probabilistic 1/5 (link ?x ?y) 1/5 (and (hot ?z) (not (link ?x ?y))) 1/5 (link ?y ?x) 1/10 (hot ?x)))
 (:action pick :parameters (?b - box ?c - cart ?p - place) :precondition (and (on ?b ?p) (docked ?c ?p))
   :effect (and (not (on ?b ?p)) (probabilistic 3/4 (in ?b ?c) 1/4 (and (on ?b ?p) (dented ?c)))))
 (:action drop :parameters (?b - box ?c - cart ?p - place) :precondition (and (in ?b ?c) (docked ?c ?p))
   :effect (and (not (in ?b ?c)) (on ?b ?p) (probabilistic 1/3 (not (hot ?b)))))
 (:action go :parameters (?c - cart ?p ?q - place) :precondition (and (docked ?c ?p) (near ?p ?q))
   :effect (and (not (docked ?c ?p)) (docked ?c ?q)))
 (:action cool :parameters (?x ?y - box ?c ?d - cart) :precondition (and (link ?x ?y) (in ?x ?c) (in ?y ?d))
   :effect (and (not (hot ?x)) (probabilistic 0.5 (not (link ?x ?y)) 0.25 (dented ?d))))))";
    const u32 places = std::max<u32>(2, n / 2), carts = std::max<u32>(1, n / 3);
    std::string init;
    for (u32 b = 0; b < n; ++b)
        init += " (on b" + std::to_string(b) + " p" + std::to_string(b % places) + ")";
    for (u32 c = 0; c < carts; ++c)
        init += " (docked c" + std::to_string(c) + " p" + std::to_string((c + 1) % places) + ")";
    for (u32 x = 0; x < places; ++x)
        for (u32 y = 0; y < places; ++y)
            if (x != y)
                init += " (near p" + std::to_string(x) + " p" + std::to_string(y) + ")";
    return parsed(domain, "(define (problem t) (:domain haul) (:objects" + names('b', n) + " - box" + names('p', places) +
                              " - place" + names('c', carts) + " - cart) (:init" + init +
                              ") (:goal (and (in b0 c0) (link b0 b1))))");
}

/// A domain with derived atoms and no schema that the device leaves to the host.
TaskPtr wire(u32 n)
{
    const std::string domain = R"((define (domain wire)
 (:requirements :typing :negative-preconditions :disjunctive-preconditions :existential-preconditions
                :derived-predicates :probabilistic-effects)
 (:types node)
 (:predicates (link ?a ?b - node) (up ?a - node) (source ?a - node) (powered ?a - node) (broken ?a - node))
 (:derived (powered ?a - node) (and (up ?a) (or (source ?a) (exists (?b - node) (and (link ?b ?a) (powered ?b))))))
 (:action switch :parameters (?a - node) :precondition (and (not (up ?a)) (not (broken ?a)))
   :effect (probabilistic 3/4 (up ?a) 1/8 (broken ?a)))
 (:action cut :parameters (?a ?b - node) :precondition (and (powered ?a) (link ?a ?b))
   :effect (probabilistic 0.5 (not (up ?a))))))";
    std::string init = "(source n0)";
    for (u32 i = 0; i + 1 < n; ++i)
        init += " (link n" + std::to_string(i) + " n" + std::to_string(i + 1) + ")";
    return parsed(domain, "(define (problem t) (:domain wire) (:objects" + names('n', n) + " - node) (:init " + init +
                              ") (:goal (powered n" + std::to_string(n - 1) + ")))");
}

/// A numeric domain beside two instances each of two propositional ones, one of them with derived atoms.
std::vector<TaskPtr> numeric_mixed() { return {tires(4), wire(3), probabilistic("pump"), tires(9), wire(5)}; }

/// Several domains that the fast path runs, with several instances of different sizes.
bool on_the_fast_path(const std::string& name) { return name == "haul_sizes" || name == "fast_mixed"; }

/// One instance of a domain, a table of several (the same instance, over the multi-instance kernels), tables and suites
/// of instances of different sizes.
rl::TaskSuitePtr suite_of(const std::string& name)
{
    if (name == "haul_sizes")
        return rl::TaskSuite::of(rl::TaskTable::create({haul(4), haul(7), haul(5)}));
    if (name == "fast_mixed")
        return rl::TaskSuite::group({tires(4), haul(4), tires(11), determinized(*tires(5)), haul(6)});
    if (name == "numeric_mixed")
        return rl::TaskSuite::group(numeric_mixed());
    if (name == "suite")
    {
        const auto courier = probabilistic("courier");
        return rl::TaskSuite::group({probabilistic("tires"), determinized(*courier), probabilistic("relay"), courier});
    }
    if (const auto at = name.find("_table"); at != std::string::npos)
    {
        const auto task = probabilistic(name.substr(0, at));
        return rl::TaskSuite::of(rl::TaskTable::create({task, task, task}));
    }
    return rl::TaskSuite::of(rl::TaskTable::single(probabilistic(name)));
}

constexpr u64 k_envs = 192;
constexpr int k_steps = 48;

struct Drawn
{
    std::vector<i32> host;
    cuda::DeviceBuffer device;

    Drawn(const cuda::ContextPtr& ctx, u64 n, cudaStream_t s) : host(n, -7), device(ctx, n * 4, s) {}
    void expect_equal_to_host(cudaStream_t s, int t) const
    {
        ASSERT_EQ(to_host<i32>(device.data(), host.size(), s), host) << "drawn, step " << t;
    }
};

class DeviceProbabilisticEnv : public ::testing::TestWithParam<std::string>
{
};

/// Index actions and the random policy; every fifth step on rows whose caches hold garbage until refresh().
TEST_P(DeviceProbabilisticEnv, StepsEqualHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto suite = suite_of(GetParam());
    const u32 I = suite->size();
    std::vector<i32> ids(k_envs);
    for (u64 i = 0; i < k_envs; ++i)
        ids[i] = static_cast<i32>((i * 7 + i / 5) % I);
    for (const auto& [autoreset, witness] :
         {std::pair{true, false}, std::pair{false, false}, std::pair{true, true}})
    {
        if (witness && !on_the_fast_path(GetParam()))
            continue;
        rl::EnvConfig cfg = config(0x1234567890ull);
        cfg.witness_pruning = witness;
        cfg.autoreset = autoreset;
        cfg.costs = has_step_costs(suite);
        const std::string why = cuda::DeviceEnv::fast_unsupported(*suite, cfg);
        std::vector<cuda::DeviceEnv::Path> paths{cuda::DeviceEnv::Path::General};
        if (why.empty())
            paths.push_back(cuda::DeviceEnv::Path::Fast);
        if (on_the_fast_path(GetParam()))
        {
            ASSERT_EQ(why, "");
        }
        RecordProperty("fast", why.empty() ? "yes" : why);
        for (const auto path : paths)
        {
            SCOPED_TRACE(std::string(path == cuda::DeviceEnv::Path::Fast ? "fast" : "general") +
                         (autoreset ? "" : ", no autoreset") + (witness ? ", witness pruning" : ""));
            cuda::DeviceEnv env(ctx, suite, cfg, path);
            rl::HostEnv host(suite, cfg);
            HostEnvs h(*suite, ids, false, cfg.costs);
            DeviceEnvs d(ctx, env, ids, false);
            Drawn drawn(ctx, k_envs, d.s);
            h.out.drawn = drawn.host.data();
            d.out.drawn = static_cast<i32*>(drawn.device.data());
            host.reset(h.b, nullptr, h.out.count);
            env.reset(d.b, nullptr, d.out.count);
            u64 other = 0;
            for (int t = 0; t < k_steps; ++t)
            {
                if (t % 5 == 4)
                {
                    cuda::check(cudaMemsetAsync(d.counts.data(), 0x5a, d.counts.size(), d.s), "memset");
                    env.refresh(d.b, d.out.count);
                    host.count(h.b, h.out.count);
                    ASSERT_EQ(to_host<i32>(d.count.data(), k_envs, d.s), h.v.count) << "refresh " << t;
                }
                const bool given = t % 3 == 2;
                const std::vector<i64> act = actions(h.v.count, t);
                if (given)
                    upload(d.action.data(), act, d.s);
                env.step(d.b, d.out, rl::Actions{given ? static_cast<const i64*>(d.action.data()) : nullptr});
                host.step(h.b, h.out, rl::Actions{given ? act.data() : nullptr});
                expect_equal(d.snapshot(), h.v, t);
                drawn.expect_equal_to_host(d.s, t);
                if (::testing::Test::HasFatalFailure())
                    return;
                other += static_cast<u64>(std::ranges::count_if(drawn.host, [](i32 x) { return x > 0; }));
            }
            EXPECT_NO_THROW(env.check_errors());
            EXPECT_GT(other, 0u) << "no step drew an outcome other than the first";
        }
    }
}

/// Labels: those the host's random step of a copy of the rows takes, some replaced by an outcome's schema, by a schema
/// outside the table or by another binding.
TEST_P(DeviceProbabilisticEnv, LabelStepsEqualHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto suite = suite_of(GetParam());
    rl::EnvConfig cfg = config(0x77);
    cfg.costs = has_step_costs(suite);
    cfg.actions = rl::ActionSpace::Label;
    if (const std::string why = cuda::DeviceEnv::fast_unsupported(*suite, cfg); !why.empty())
    {
        EXPECT_THROW(cuda::DeviceEnv(ctx, suite, cfg), std::invalid_argument);
        GTEST_SKIP() << why;
    }
    const u32 I = suite->size(), L = suite->label_width();
    std::vector<i32> ids(k_envs);
    for (u64 i = 0; i < k_envs; ++i)
        ids[i] = static_cast<i32>((i * 5 + i / 7) % I);
    cuda::DeviceEnv env(ctx, suite, cfg);
    rl::HostEnv host(suite, cfg);
    rl::EnvConfig index = cfg;
    index.actions = rl::ActionSpace::Index;
    rl::HostEnv shadow(suite, index);
    HostEnvs h(*suite, ids, false, cfg.costs);
    DeviceEnvs d(ctx, env, ids, false);
    Drawn drawn(ctx, k_envs, d.s);
    h.out.drawn = drawn.host.data();
    d.out.drawn = static_cast<i32*>(drawn.device.data());
    host.reset(h.b, nullptr, h.out.count);
    env.reset(d.b, nullptr, d.out.count);
    cuda::DeviceBuffer d_schema(ctx, k_envs * 4, d.s), d_binding(ctx, std::max<u64>(k_envs * L, 1) * 4, d.s);
    u64 other = 0, invalid = 0;
    for (int t = 0; t < k_steps; ++t)
    {
        HostEnvs walk(*suite, ids, false);
        walk.v.states = h.v.states;
        walk.v.task_ids = h.v.task_ids;
        walk.v.at_goal = h.v.at_goal;
        for (u64 i = 0; i < k_envs; ++i)
            walk.v.draws[i] = 1000 + static_cast<u64>(t);
        shadow.step(walk.b, walk.out, rl::Actions{});
        std::vector<i32> schema = walk.v.schema, binding = walk.v.binding;
        for (u64 i = 0; i < k_envs; ++i)
        {
            const u64 x = hash::mix64((static_cast<u64>(t) << 32) ^ i);
            if (x % 11 == 0)
                schema[i] = static_cast<i32>(suite->table_of(static_cast<u32>(h.v.task_ids[i])).num_actions());
            else if (x % 13 == 0)
                schema[i] = x % 2 ? -3 : 1000000;
            else if (x % 7 == 0 && L)
                binding[i * L] = 0;
        }
        upload(d_schema.data(), schema, d.s);
        upload(d_binding.data(), binding, d.s);
        env.step(d.b, d.out,
                 rl::Labels{static_cast<const i32*>(d_schema.data()), static_cast<const i32*>(d_binding.data()), L});
        host.step(h.b, h.out, rl::Labels{schema.data(), binding.data(), L});
        expect_equal(d.snapshot(), h.v, t);
        drawn.expect_equal_to_host(d.s, t);
        if (::testing::Test::HasFatalFailure())
            return;
        other += static_cast<u64>(std::ranges::count_if(drawn.host, [](i32 x) { return x > 0; }));
        invalid += static_cast<u64>(std::ranges::count(h.v.invalid, u8{1}));
    }
    EXPECT_NO_THROW(env.check_errors());
    EXPECT_GT(other, 0u);
    EXPECT_GT(invalid, 0u);
}

INSTANTIATE_TEST_SUITE_P(Domains, DeviceProbabilisticEnv,
                         ::testing::Values("tires", "arms", "courier", "relay", "pump", "tires_table", "pump_table",
                                           "suite", "haul_sizes", "fast_mixed", "numeric_mixed"),
                         [](const auto& info) { return info.param; });

/// What plans or enumerates over successors refuses the task: its rows would be outcomes, not actions.
TEST(DeviceEnvDrawn, SearchAndExpansionRefuse)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto task = probabilistic("tires");
    const auto table = rl::TaskTable::create({task, task});
    const auto suite = rl::TaskSuite::of(table);
    const std::vector<State> starts{task->initial_state()};
    const std::vector<u32> ids{0};
    const auto refused = [](const char* call, auto&& f)
    {
        SCOPED_TRACE(call);
        try
        {
            f();
            ADD_FAILURE() << "ran";
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find("probabilistic"), std::string::npos) << e.what();
        }
    };
    refused("brfs", [&] { (void)cuda::brfs(ctx, task); });
    refused("astar", [&] { (void)cuda::astar(ctx, task); });
    refused("gbfs", [&] { (void)cuda::gbfs(ctx, task); });
    refused("anytime_astar", [&] { (void)cuda::anytime_astar(ctx, task); });
    refused("ehc", [&] { (void)cuda::ehc(ctx, task); });
    refused("DeviceHeuristic", [&] { const cuda::DeviceHeuristic h(ctx, task); });
    refused("DeviceTask", [&] { (void)cuda::DeviceTask::upload(ctx, *task); });
    refused("DeviceMultiIw", [&] { const cuda::DeviceMultiIw iw(ctx, task); });
    refused("multi_iw", [&] { (void)cuda::multi_iw(ctx, task, starts); });
    refused("DeviceRollouts", [&] { const cuda::DeviceRollouts r(ctx, task); });
    refused("DeviceTableIw", [&] { const cuda::DeviceTableIw iw(ctx, table); });
    refused("multi_iw over a table", [&] { (void)cuda::multi_iw(ctx, table, ids, starts); });
    refused("state_space", [&] { (void)cuda::state_space(ctx, task); });
    refused("state_spaces", [&] { (void)cuda::state_spaces(ctx, table); });
    refused("state_spaces of one", [&] { (void)cuda::state_spaces(ctx, rl::TaskTable::single(task)); });
    EXPECT_NE(cuda::state_space_unsupported(*task).find("probabilistic"), std::string::npos);
    refused("DeviceBatchSearch", [&] { const cuda::DeviceBatchSearch b(ctx, suite, 0, rl::BatchSearchConfig{}); });
    cuda::DeviceExpander x(ctx, rl::TaskTable::single(task));
    const std::vector<u64> row(task->initial_state().words().begin(), task->initial_state().words().end());
    const cuda::DeviceBuffer d = to_device(ctx, row, x.stream());
    const rl::StateBatchView batch{static_cast<const u64*>(d.data()), 1, static_cast<u32>(row.size()),
                                   static_cast<u32>(row.size()), 0};
    rl::Expansion out;
    refused("DeviceExpander", [&] { x.expand(batch, nullptr, out); });
    cuda::SuiteExpander sx(ctx, suite);
    refused("SuiteExpander", [&] { sx.expand(batch, nullptr, out); });
}

/// A suite of numeric and propositional domains: the propositional successors go into the suite's rows, which hold
/// numeric words behind the atom words.
TEST(DeviceEnvDrawn, ExpansionOfNumericAndPropositionalDomains)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    std::vector<TaskPtr> tasks;
    for (const TaskPtr& t : numeric_mixed())
        tasks.push_back(determinized(*t));
    const auto suite = rl::TaskSuite::group(tasks);
    ASSERT_GT(suite->numeric_words(), 0u);
    const u32 W = suite->words(), NN = suite->numeric_words(), RW = W + NN, L = suite->label_width();
    std::vector<i32> ids(40);
    for (u64 i = 0; i < ids.size(); ++i)
        ids[i] = static_cast<i32>(i % suite->size());
    const u64 n = ids.size();
    HostEnvs h(*suite, ids, false);
    rl::HostEnv host(suite, config(3));
    host.reset(h.b, nullptr, h.out.count);
    cuda::SuiteExpander x(ctx, suite);
    for (int t = 0; t < 5; ++t)
    {
        const u64 cap = 4096;
        std::vector<u64> succ(cap * RW, 0);
        std::vector<i32> offsets(n + 1), schema(cap);
        std::vector<u8> goal(cap);
        rl::Expansion want;
        want.capacity = cap;
        want.words = W;
        want.numeric_words = NN;
        want.label_width = L;
        want.succ = succ.data();
        want.offsets = offsets.data();
        want.schema = schema.data();
        want.goal = goal.data();
        rl::expand(*suite, rl::StateBatchView{h.v.states.data(), n, W, RW, NN}, ids.data(), want);
        ASSERT_LE(want.total, cap);
        const cudaStream_t s = x.stream();
        const cuda::DeviceBuffer rows = to_device(ctx, h.v.states, s), d_ids = to_device(ctx, ids, s);
        cuda::DeviceBuffer d_succ(ctx, cap * RW * 8, s), d_offsets(ctx, (n + 1) * 4, s), d_schema(ctx, cap * 4, s),
            d_goal(ctx, cap, s);
        rl::Expansion got = want;
        got.succ = static_cast<u64*>(d_succ.data());
        got.offsets = static_cast<i32*>(d_offsets.data());
        got.schema = static_cast<i32*>(d_schema.data());
        got.goal = static_cast<u8*>(d_goal.data());
        x.expand(rl::StateBatchView{static_cast<const u64*>(rows.data()), n, W, RW, NN},
                 static_cast<const i32*>(d_ids.data()), got);
        ASSERT_EQ(got.total, want.total) << t;
        ASSERT_EQ(to_host<i32>(d_offsets.data(), n + 1, s), offsets) << t;
        succ.resize(want.total * RW);
        schema.resize(want.total);
        goal.resize(want.total);
        ASSERT_EQ(to_host<u64>(d_succ.data(), want.total * RW, s), succ) << t;
        ASSERT_EQ(to_host<i32>(d_schema.data(), want.total, s), schema) << t;
        ASSERT_EQ(to_host<u8>(d_goal.data(), want.total, s), goal) << t;
        host.step(h.b, h.out, rl::Actions{});
    }
}

/// A task id outside the suite, or of a domain with fewer actions, written without refresh(): the draw stays within the
/// outcome tables, and check_errors() reports the ids outside the suite.
TEST(DeviceEnvDrawn, TaskIdsChangedWithoutRefresh)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto one = parsed("(define (domain one) (:requirements :strips :probabilistic-effects) (:predicates (p) (q))"
                            " (:action a :parameters () :precondition (p) :effect (probabilistic 0.5 (q))))",
                            "(define (problem t) (:domain one) (:init (p)) (:goal (q)))");
    const auto suite = rl::TaskSuite::group({one, determinized(*probabilistic("tires"))});
    const std::vector<i32> ids(k_envs, 1);
    for (const auto path : {cuda::DeviceEnv::Path::Fast, cuda::DeviceEnv::Path::General})
        for (const i32 bad : {7, -1, 0})
        {
            SCOPED_TRACE("task id " + std::to_string(bad) + (path == cuda::DeviceEnv::Path::Fast ? ", fast" : ", general"));
            cuda::DeviceEnv env(ctx, suite, config(11), path);
            DeviceEnvs d(ctx, env, ids, false);
            Drawn drawn(ctx, k_envs, d.s);
            d.out.drawn = static_cast<i32*>(drawn.device.data());
            env.reset(d.b, nullptr, d.out.count);
            env.step(d.b, d.out);
            upload(d.task_ids.data(), std::vector<i32>(k_envs, bad), d.s);
            // an id outside the suite is reported: by the step itself (the general path expands it) or check_errors().
            // The other domain's id is not an error here, though its cached counts are not the row's (check_errors()
            // may say so).
            bool reported = false;
            try
            {
                for (int t = 0; t < 12; ++t)
                {
                    env.step(d.b, d.out);
                    for (const i32 x : to_host<i32>(drawn.device.data(), k_envs, d.s))
                    {
                        ASSERT_GE(x, -1);
                        ASSERT_LE(x, 1);
                    }
                }
                env.check_errors();
            }
            catch (const std::invalid_argument&)
            {
                reported = true;
            }
            catch (const std::logic_error&)
            {
                EXPECT_EQ(bad, 0);
            }
            EXPECT_EQ(reported, bad != 0);
        }
}

/// drawn of deterministic tasks: 0 for a move, -1 without one, as on the host.
TEST(DeviceEnvDrawn, DeterministicTasks)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto suite = rl::TaskSuite::of(rl::TaskTable::single(determinized(*probabilistic("tires"))));
    const rl::EnvConfig cfg = config(5);
    const std::vector<i32> ids(k_envs, 0);
    for (const auto path : {cuda::DeviceEnv::Path::Fast, cuda::DeviceEnv::Path::General})
    {
        cuda::DeviceEnv env(ctx, suite, cfg, path);
        rl::HostEnv host(suite, cfg);
        HostEnvs h(*suite, ids, false);
        DeviceEnvs d(ctx, env, ids, false);
        Drawn drawn(ctx, k_envs, d.s);
        h.out.drawn = drawn.host.data();
        d.out.drawn = static_cast<i32*>(drawn.device.data());
        host.reset(h.b, nullptr, h.out.count);
        env.reset(d.b, nullptr, d.out.count);
        for (int t = 0; t < 12; ++t)
        {
            env.step(d.b, d.out);
            host.step(h.b, h.out, rl::Actions{});
            expect_equal(d.snapshot(), h.v, t);
            drawn.expect_equal_to_host(d.s, t);
        }
    }
}
}  // namespace
