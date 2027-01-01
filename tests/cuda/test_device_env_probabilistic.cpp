// Device environments of probabilistic tasks (GPU 0; they skip without a device): the device step (cuda::DeviceEnv,
// fast and general path) draws the outcomes of the host step (rl::HostEnv, which the Python tests compare with the
// task), bit for bit, over indices (out of range ones among them), labels (of no action among them), the random policy,
// one instance, tables of several and suites with deterministic domains.

#include "env_harness.hpp"
#include "mymyr/cuda/brfs.hpp"
#include "mymyr/cuda/expand.hpp"
#include "mymyr/cuda/env_kernels.hpp"
#include "mymyr/frontend/domain.hpp"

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

/// One instance of a domain, a table of several (the same instance, over the multi-instance kernels), a suite.
rl::TaskSuitePtr suite_of(const std::string& name)
{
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
    for (const bool autoreset : {true, false})
    {
        rl::EnvConfig cfg = config(0x1234567890ull);
        cfg.autoreset = autoreset;
        cfg.costs = has_step_costs(suite);
        const std::string why = cuda::DeviceEnv::fast_unsupported(*suite, cfg);
        std::vector<cuda::DeviceEnv::Path> paths{cuda::DeviceEnv::Path::General};
        if (why.empty())
            paths.push_back(cuda::DeviceEnv::Path::Fast);
        RecordProperty("fast", why.empty() ? "yes" : why);
        for (const auto path : paths)
        {
            SCOPED_TRACE(std::string(path == cuda::DeviceEnv::Path::Fast ? "fast" : "general") +
                         (autoreset ? "" : ", no autoreset"));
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
                                           "suite"),
                         [](const auto& info) { return info.param; });

/// What plans or enumerates over successors refuses the task: its rows would be outcomes, not actions.
TEST(DeviceEnvDrawn, SearchAndExpansionRefuse)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto task = probabilistic("tires");
    EXPECT_THROW((void)cuda::brfs(ctx, task), std::invalid_argument);
    cuda::DeviceExpander x(ctx, rl::TaskTable::single(task));
    const std::vector<u64> row(task->initial_state().words().begin(), task->initial_state().words().end());
    const cuda::DeviceBuffer d = to_device(ctx, row, x.stream());
    rl::Expansion out;
    EXPECT_THROW(x.expand(rl::StateBatchView{static_cast<const u64*>(d.data()), 1, static_cast<u32>(row.size()),
                                             static_cast<u32>(row.size()), 0},
                          nullptr, out),
                 std::invalid_argument);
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
