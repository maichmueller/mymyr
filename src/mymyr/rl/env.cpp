// Batched planning environments on the host (include/mymyr/rl/env.hpp).

#include "mymyr/rl/env.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/rl/goal_masks.hpp"
#include "mymyr/rl/rng.hpp"
#include "mymyr/rl/step_costs.hpp"
#include "mymyr/rl/visited.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mymyr::rl
{
namespace
{
enum Status : u8
{
    k_ok = 0,
    k_stuck = 1,    // no successors: no move
    k_invalid = 2,  // the given action is out of range: no move
    k_goal = 3,
};

/// Writes the successor of cur (nw <= W words) under d into dst: W atom words (the row is wide enough for every
/// state of the instance), then the instance's numeric words, then zeros up to NN.
inline void write_row(u64* dst, u32 W, u32 NN, const u64* cur, u32 nw, const Delta& d)
{
    u32 i = 0;
    MYMYR_NOVECTOR
    for (; i < nw; ++i)
        dst[i] = cur[i];
    MYMYR_NOVECTOR
    for (; i < W; ++i)
        dst[i] = 0;
    for (SlotId x : d.del)
        bits::reset(dst, x.v);
    for (SlotId x : d.add)
        bits::set(dst, x.v);
    u32 k = 0;
    for (; k < d.nnum; ++k)
        dst[W + k] = d.num[k];
    for (; k < NN; ++k)
        dst[W + k] = 0;
}

/// The mask goal test over W words.
inline bool mask_goal(const u64* s, const u64* gpos, const u64* gneg, u32 W)
{
    for (u32 w = 0; w < W; ++w)
        if ((s[w] & gpos[w]) != gpos[w] || (s[w] & gneg[w]) != 0)
            return false;
    return true;
}

/// Successors of the prepared state of `succ` under the schemas below `actions` (of a probabilistic task its actions; an
/// action is applicable whatever its outcome).
inline u32 count_prepared(Successors& succ, const EnvConfig& c, u32 actions)
{
    if (c.actions == ActionSpace::Label)
        return succ.any() ? 1 : 0;
    u32 n = 0;
    succ.generate<false>(
        [&](u32, const ObjectId*, const Delta&) -> bool
        {
            ++n;
            return true;
        },
        c.witness_pruning, c.canonical_order, 0, actions);
    return n;
}

void check_start_ids(const i32* ids, u64 n, u64 entries)
{
    for (u64 i = 0; i < n; ++i)
        if (ids[i] < 0 || static_cast<u64>(ids[i]) >= entries)
            throw std::invalid_argument("mymyr: env: start id " + std::to_string(ids[i]) + " of row " +
                                        std::to_string(i) + " is outside the bank of " + std::to_string(entries) +
                                        " starts");
}

StateView view_of(const u64* row, u32 W, u32 nn) { return StateView{row, bits::trimmed_size(row, W), nn ? row + W : nullptr, nn}; }

/// Row i of b as a state of `task`: the task's own atom words (the words past them are padding) and its numeric words.
StateView row_view(const EnvBatch& b, u64 i, const Task& task)
{
    const u64* row = b.states + i * b.row_words();
    const u32 nn = task.numeric_words();
    return StateView{row, bits::trimmed_size(row, std::min(b.words, task.words())), nn ? row + b.words : nullptr, nn};
}

void check_goals(const TaskSuite& suite, const EnvBatch& b, const u8* mask = nullptr)
{
    if (!b.goals())
        return;
    for (u64 i = 0; i < b.rows; ++i)
        if ((!mask || mask[i]) &&
            !goal_masks_fit(b.goal_pos + i * b.words, b.goal_neg + i * b.words, b.words,
                            suite.task(b.instance(i))->atoms().fluent_slots()))
            throw std::invalid_argument("mymyr: env: goal masks in row " + std::to_string(i) +
                                        " set fluent slots its instance does not have; supply goals for the written instance");
}
}  // namespace

void check_env(const TaskSuite& table, const EnvBatch& b, const StepOutputs* out)
{
    if (b.visited_capacity && (b.visited_capacity < 2 || b.visited_capacity > (1u << 20) ||
                               (b.visited_capacity & (b.visited_capacity - 1))))
        throw std::invalid_argument("mymyr: env: visited capacity must be a power of two in [2, 2^20]");
    if (b.visited_capacity && b.rows && (!b.visited || !b.visited_count || !b.visited_status))
        throw std::invalid_argument("mymyr: env: visited tracking needs table, count and status arrays");
    if (b.rows && !b.states)
        throw std::invalid_argument("mymyr: env: null state array");
    if (b.rows > static_cast<u64>(std::numeric_limits<i32>::max()))
        throw std::invalid_argument("mymyr: env: more than 2^31 - 1 environments in one batch");
    if (b.words < table.words())
        throw std::invalid_argument("mymyr: env: state rows of " + std::to_string(b.words) + " words; the " +
                                    table.noun() + " needs " + std::to_string(table.words()) +
                                    " (its widest instance's words)");
    if (b.numeric_words != table.numeric_words())
        throw std::invalid_argument("mymyr: env: rows carry " + std::to_string(b.numeric_words) + " numeric words, the " +
                                    table.noun() + " has " + std::to_string(table.numeric_words()));
    if ((b.goal_pos == nullptr) != (b.goal_neg == nullptr))
        throw std::invalid_argument("mymyr: env: per-env goals need both goal_pos and goal_neg");
    if (b.goals())
        for (u32 i = 0; i < table.size(); ++i)
            if (const std::string& why = table.instance(i).goal_undecided; !why.empty())
                throw std::invalid_argument("mymyr: env: per-env goal masks cannot express the goal of instance " +
                                            std::to_string(i) + " (it has " + why +
                                            "); use the instances' goal tests (no goal masks)");
    if (!b.task_ids && b.rows && table.size() > 1)
        throw std::invalid_argument(std::string("mymyr: env: a batch over a ") + table.noun() + " of " +
                                    std::to_string(table.size()) + " instances needs task ids");
    if (out && out->binding && out->label_width < table.label_width())
        throw std::invalid_argument("mymyr: env: label width " + std::to_string(out->label_width) +
                                    " is below the largest schema arity " + std::to_string(table.label_width()));
}

void check_bank_batch(const EnvBatch& b)
{
    if (!b.goals() && b.rows)
        throw std::invalid_argument("mymyr: env: a bank of starts needs per-env goal masks (goals=True): every start "
                                    "has its own goal");
    if (b.rows && (!b.start_ids || !b.start_length))
        throw std::invalid_argument("mymyr: env: a bank of starts needs the start_ids and start_length arrays");
}

void check_bank(const TaskSuite& suite, const EnvConfig& config, const BankView& bank)
{
    if (!bank.entries)
        return;
    if (!config.starts)
        throw std::invalid_argument("mymyr: env: a bank of starts for an environment made without one "
                                    "(EnvConfig::starts is 0)");
    if (bank.entries != config.starts)
        throw std::invalid_argument("mymyr: env: a bank of " + std::to_string(bank.entries) +
                                    " starts for an environment made for " + std::to_string(config.starts) +
                                    " (EnvConfig::starts)");
    const u32 words = std::max(suite.words(), 1u), numeric = suite.numeric_words();
    if (bank.words != words || bank.numeric_words != numeric)
        throw std::invalid_argument("mymyr: env: a bank with rows of " + std::to_string(bank.words) + " + " +
                                    std::to_string(bank.numeric_words) + " words; the " + suite.noun() + " takes " +
                                    std::to_string(words) + " + " + std::to_string(numeric));
    if (!bank.states || !bank.task_ids || !bank.goal_pos || !bank.goal_neg || !bank.length || !bank.counts ||
        !bank.hashes)
        throw std::invalid_argument("mymyr: env: a bank of starts needs its states, task_ids, goal_pos, goal_neg, "
                                    "length, counts and hashes arrays");
}

void check_starts(const TaskSuite& suite, const StartsView& s, u64 entries)
{
    if (s.rows != entries)
        throw std::invalid_argument("mymyr: env: " + std::to_string(s.rows) + " starts for a bank of " +
                                    std::to_string(entries));
    if (s.words < suite.words())
        throw std::invalid_argument("mymyr: env: start rows of " + std::to_string(s.words) + " words; the " +
                                    suite.noun() + " needs " + std::to_string(suite.words()));
    if (s.rows && (!s.states || !s.task_ids || !s.goal_pos || !s.goal_neg))
        throw std::invalid_argument("mymyr: env: starts need states, task_ids, goal_pos and goal_neg");
}

void check_records(const EnvConfig& config, const EnvBatch& b, const StepOutputs& out)
{
    if (!b.rows)
        return;
    if (config.largest_limit() && !b.steps)
        throw std::invalid_argument("mymyr: env: truncation (max_steps) needs the step counters");
    if (out.final_steps && !b.steps)
        throw std::invalid_argument("mymyr: env: final_steps needs the step counters");
    if (out.final_return && !b.episode_return)
        throw std::invalid_argument("mymyr: env: final_return needs the episodes' running returns (episode_return)");
    if (!config.autoreset && !b.episode_over)
        throw std::invalid_argument("mymyr: env: steps without autoreset need the episodes' ends (episode_over)");
    if ((out.cost || out.final_cost) && !config.costs)
        throw std::invalid_argument("mymyr: env: the steps have no costs (EnvConfig::costs)");
    if (out.final_cost && !b.episode_cost)
        throw std::invalid_argument("mymyr: env: final_cost needs the episodes' running costs (episode_cost)");
}

void check_restore(std::span<const RestoreColumn> columns, u64 rows, u64 source_rows, bool indexed)
{
    if (rows && !indexed && source_rows != rows)
        throw std::invalid_argument("mymyr: env: restoring " + std::to_string(rows) + " environments from " +
                                    std::to_string(source_rows) + " rows needs an index");
    if (rows && !source_rows)
        throw std::invalid_argument("mymyr: env: restoring " + std::to_string(rows) + " environments from no rows");
    for (const RestoreColumn& c : columns)
    {
        if (!c.bytes || !rows)
            continue;
        if (!c.dst || !c.src)
            throw std::invalid_argument("mymyr: env: a restored array is missing");
        const auto dst = reinterpret_cast<std::uintptr_t>(c.dst), src = reinterpret_cast<std::uintptr_t>(c.src);
        if (dst < src + source_rows * c.bytes && src < dst + rows * c.bytes)
            throw std::invalid_argument("mymyr: env: the rows to restore from are the environments' own arrays");
    }
}

void restore_rows(std::span<const RestoreColumn> columns, u64 rows, u64 source_rows, const i64* index, const u8* mask)
{
    check_restore(columns, rows, source_rows, index != nullptr);
    if (index)
        for (u64 i = 0; i < rows; ++i)
            if ((!mask || mask[i]) && (index[i] < 0 || static_cast<u64>(index[i]) >= source_rows))
                throw std::invalid_argument("mymyr: env: restore: index " + std::to_string(index[i]) + " of row " +
                                            std::to_string(i) + " is outside the " + std::to_string(source_rows) +
                                            " rows to restore from");
    for (const RestoreColumn& c : columns)
    {
        if (!c.bytes || !rows)
            continue;
        auto* dst = static_cast<u8*>(c.dst);
        const auto* src = static_cast<const u8*>(c.src);
        if (!index && !mask)
        {
            std::memcpy(dst, src, rows * c.bytes);
            continue;
        }
        for (u64 i = 0; i < rows; ++i)
            if (!mask || mask[i])
                std::memcpy(dst + i * c.bytes, src + (index ? static_cast<u64>(index[i]) : i) * c.bytes, c.bytes);
    }
}

HostEnv::HostEnv(TaskSuitePtr suite, const EnvConfig& config) : m_suite(std::move(suite)), m_config(config)
{
    if (!m_suite)
        throw std::invalid_argument("mymyr: HostEnv: null task suite");
    if (!m_config.canonical_order && m_suite->probabilistic())
        throw std::invalid_argument("mymyr: env: canonical_order=False is not available for probabilistic tasks (an "
                                    "action's index means the same in every outcome of the task): leave it True");
    if (m_config.starts > static_cast<u32>(std::numeric_limits<i32>::max()))
        throw std::invalid_argument("mymyr: env: a bank of more than 2^31 - 1 starts");
    const usize want = m_config.starts ? m_config.starts : m_suite->size();
    if (const usize given = m_config.instance_thresholds.size(); given && given != want)
        throw std::invalid_argument("mymyr: env: instance thresholds for " + std::to_string(given) + " instances; " +
                                    (m_config.starts ? "the bank has " + std::to_string(want) + " starts"
                                                     : "the " + std::string(m_suite->noun()) + " has " +
                                                           std::to_string(want)));
    if (const usize given = m_config.max_steps.size(); given > 1 && given != m_suite->size())
        throw std::invalid_argument("mymyr: env: step limits (max_steps) for " + std::to_string(given) +
                                    " instances; the " + m_suite->noun() + " has " + std::to_string(m_suite->size()));
    if (m_config.largest_limit() > static_cast<u32>(std::numeric_limits<i32>::max()))
        throw std::invalid_argument("mymyr: env: a step limit (max_steps) above 2^31 - 1");
    m_init_count.resize(m_suite->size());
    m_init_goal.resize(m_suite->size());
    m_init_hash.resize(m_suite->size());
    m_tasks.resize(m_suite->size());
    m_actions.assign(m_suite->size(), ~u32{0});
    m_probabilistic.assign(m_suite->size(), nullptr);
    m_label_width = m_suite->label_width();
    if (m_config.costs)
        m_costs = std::make_unique<const StepCosts>(m_suite);
    for (u32 i = 0; i < m_suite->size(); ++i)
    {
        const Task& task = *m_suite->task(i);
        m_tasks[i] = &task;
        if (const TaskTable& table = m_suite->table_of(i); table.probabilistic())
        {
            m_actions[i] = table.num_actions();
            m_probabilistic[i] = &table;
        }
        const WorkspaceLease lease = task.workspace();
        Successors& succ = lease->successors();
        succ.prepare(view_of(m_suite->instance(i).init.data(), m_suite->table_of(i).words(), task.numeric_words()));
        m_init_hash[i] = view_of(m_suite->instance(i).init.data(), m_suite->table_of(i).words(), task.numeric_words()).hash();
        m_init_count[i] = count_prepared(succ, m_config, m_actions[i]);
        m_init_goal[i] = succ.goal_holds() ? 1 : 0;
    }
    if (!m_config.starts)
        return;
    // the bank begins with the instances' own problems
    const u32 B = m_config.starts, I = m_suite->size();
    const u32 W = std::max(m_suite->words(), 1u), NN = m_suite->numeric_words();
    m_bank = std::make_shared<StartBank>();
    StartBank& bank = *m_bank;
    bank.words = W;
    bank.numeric_words = NN;
    bank.states.assign(u64{B} * (W + NN), 0);
    bank.task_ids.resize(B);
    bank.goal_pos.assign(u64{B} * W, 0);
    bank.goal_neg.assign(u64{B} * W, 0);
    bank.length.assign(B, 0);
    bank.counts.resize(B);
    bank.hashes.resize(B);
    for (u32 k = 0; k < B; ++k)
    {
        const u32 g = k % I;
        const TaskTable::Instance& in = m_suite->table_of(g).instance(m_suite->local_id(g));
        m_suite->initial_row(g, bank.states.data() + u64{k} * (W + NN), W, NN);
        bank.task_ids[k] = static_cast<i32>(g);
        std::copy_n(in.goal_pos.begin(), in.words, bank.goal_pos.begin() + static_cast<std::ptrdiff_t>(u64{k} * W));
        std::copy_n(in.goal_neg.begin(), in.words, bank.goal_neg.begin() + static_cast<std::ptrdiff_t>(u64{k} * W));
        bank.counts[k] = m_init_count[g];
        bank.hashes[k] = m_init_hash[g];
    }
}

void HostEnv::write_starts(const BankOut& bank, const StartsView& s, const u8* mask, ThreadPool* pool) const
{
    if (!m_config.starts || !bank.entries)
        throw std::invalid_argument("mymyr: env: write_starts needs a bank of starts (starts=)");
    check_bank(*m_suite, m_config, bank);
    check_starts(*m_suite, s, bank.entries);
    const u32 W = bank.words, NN = bank.numeric_words, RW = W + NN, SW = s.words + NN;
    const auto written = [&](u64 k) { return (!s.valid || s.valid[k]) && (!mask || mask[k]); };
    // every written row is checked before the first one is written
    for (u64 k = 0; k < s.rows; ++k)
    {
        if (!written(k))
            continue;
        const i32 g = s.task_ids[k];
        if (g < 0 || static_cast<u32>(g) >= m_suite->size())
            throw std::invalid_argument("mymyr: env: start " + std::to_string(k) + ": task id " + std::to_string(g) +
                                        " is outside the " + m_suite->noun() + "'s " + std::to_string(m_suite->size()) +
                                        " instances");
        const u32 slots = m_suite->task(static_cast<u32>(g))->atoms().fluent_slots();
        const u64* state = s.states + k * SW;
        if (!goal_masks_fit(state, state, s.words, slots))
            throw std::invalid_argument("mymyr: env: start " + std::to_string(k) +
                                        ": the state sets fluent slots its instance does not have");
        if (!goal_masks_fit(s.goal_pos + k * s.words, s.goal_neg + k * s.words, s.words, slots))
            throw std::invalid_argument("mymyr: env: start " + std::to_string(k) +
                                        ": the goal masks set fluent slots its instance does not have");
    }
    auto rows = [&](u64 lo, u64 hi)
    {
        for (u64 k = lo; k < hi; ++k)
        {
            if (!written(k))
                continue;
            const u32 g = static_cast<u32>(s.task_ids[k]);
            const Task& task = *m_tasks[g];
            const u32 w = m_suite->instance(g).words, nn = task.numeric_words();
            const u64* from = s.states + k * SW;
            u64* to = bank.states + k * RW;
            std::fill_n(to, RW, u64{0});
            std::copy_n(from, w, to);
            std::copy_n(from + s.words, nn, to + W);
            std::fill_n(bank.goal_pos + k * W, W, u64{0});
            std::fill_n(bank.goal_neg + k * W, W, u64{0});
            std::copy_n(s.goal_pos + k * s.words, w, bank.goal_pos + k * W);
            std::copy_n(s.goal_neg + k * s.words, w, bank.goal_neg + k * W);
            bank.task_ids[k] = s.task_ids[k];
            bank.length[k] = s.length ? s.length[k] : 0;
            const StateView state{to, bits::trimmed_size(to, w), nn ? to + W : nullptr, nn};
            const WorkspaceLease lease = task.workspace();
            Successors& succ = lease->successors();
            succ.prepare(state);
            bank.counts[k] = count_prepared(succ, m_config, m_actions[g]);
            bank.hashes[k] = state.hash();
        }
    };
    if (!pool || pool->size() == 1)
        rows(0, s.rows);
    else
        pool->run(
            [&](u32 t)
            {
                const auto [lo, hi] = ThreadPool::slice(s.rows, t, pool->size());
                rows(lo, hi);
            });
}

void HostEnv::set_starts(const StartsView& starts, const u8* mask, ThreadPool* pool)
{
    if (!m_bank)
        throw std::invalid_argument("mymyr: env: set_starts needs an environment with a bank of starts (starts=)");
    write_starts(m_bank->out(), starts, mask, pool);
}

void HostEnv::copy_starts(const BankView& bank, const StartsOut& out)
{
    const u32 W = bank.words, NN = bank.numeric_words;
    if (out.rows != bank.entries || out.words < W ||
        (out.rows && (!out.states || !out.task_ids || !out.goal_pos || !out.goal_neg || !out.length)))
        throw std::invalid_argument("mymyr: env: copy_starts: arrays that do not fit the bank of " +
                                    std::to_string(bank.entries) + " starts");
    for (u64 k = 0; k < out.rows; ++k)
    {
        u64* state = out.states + k * (out.words + NN);
        std::copy_n(bank.states + k * (W + NN), W, state);
        std::fill(state + W, state + out.words, u64{0});
        std::copy_n(bank.states + k * (W + NN) + W, NN, state + out.words);
        for (auto [from, to] : {std::pair{bank.goal_pos, out.goal_pos}, std::pair{bank.goal_neg, out.goal_neg}})
        {
            std::copy_n(from + k * W, W, to + k * out.words);
            std::fill_n(to + k * out.words + W, out.words - W, u64{0});
        }
        out.task_ids[k] = bank.task_ids[k];
        out.length[k] = bank.length[k];
    }
}

HostEnv::~HostEnv() = default;

u32 HostEnv::reset_row(EnvBatch& b, u64 i, u32 next, bool keep_goals, u32 dirty) const
{
    const BankView bank = bank_of(b);
    const bool banked = bank.entries != 0;
    const u32 instance = banked ? static_cast<u32>(bank.task_ids[next]) : next;
    if (banked)
    {
        const u32 W = bank.words, w = m_suite->instance(instance).words;
        const u64* from = bank.states + u64{next} * (W + bank.numeric_words);
        u64* row = b.states + i * b.row_words();
        std::copy_n(from, w, row);
        std::fill(row + w, row + std::min(b.words, std::max(w, dirty)), u64{0});
        std::copy_n(from + W, b.numeric_words, row + b.words);
        b.start_ids[i] = static_cast<i32>(next);
        b.start_length[i] = bank.length[next];
    }
    else
        m_suite->initial_row(instance, b.states + i * b.row_words(), b.words, b.numeric_words, dirty);
    if (b.task_ids)
        b.task_ids[i] = static_cast<i32>(instance);
    if (b.steps)
        b.steps[i] = 0;
    if (b.episode_return)
        b.episode_return[i] = 0.0f;
    if (b.episode_cost)
        b.episode_cost[i] = 0.0f;
    if (b.episode_over)
        b.episode_over[i] = 0;
    if (b.goals() && !keep_goals)
    {
        const TaskTable& t = m_suite->table_of(instance);
        const TaskTable::Instance& in = t.instance(m_suite->local_id(instance));
        const u32 w = in.words, z = std::min(b.words, std::max(w, dirty));
        u64* gp = b.goal_pos + i * b.words;
        u64* gn = b.goal_neg + i * b.words;
        std::copy_n(banked ? bank.goal_pos + u64{next} * bank.words : in.goal_pos.data(), w, gp);
        std::fill(gp + w, gp + z, u64{0});
        std::copy_n(banked ? bank.goal_neg + u64{next} * bank.words : in.goal_neg.data(), w, gn);
        std::fill(gn + w, gn + z, u64{0});
    }
    if (b.visited_capacity)
    {
        u64* table = b.visited + i * b.visited_capacity;
        visited_clear(table, b.visited_capacity, b.visited_count[i]);
        visited_insert(table, b.visited_capacity, b.visited_count[i],
                       banked ? bank.hashes[next] : m_init_hash[instance]);
    }
    return banked ? bank.counts[next] : m_init_count[instance];
}

void HostEnv::set_instance_weights(const void* weights, bool f64, u32* thresholds)
{
    if (!weights)
        throw std::invalid_argument("mymyr: env: the instance weights are missing");
    if (!thresholds)
    {
        if (m_config.instance_thresholds.empty())
            throw std::invalid_argument("mymyr: env: instance weights need a distribution of the instances to replace");
        thresholds = m_config.instance_thresholds.data();
    }
    instance_thresholds(weights, f64, m_config.starts ? m_config.starts : m_suite->size(), thresholds);
}

void HostEnv::clear_visited(EnvBatch& b, const u8* mask) const
{
    check_env(*m_suite, b, nullptr);
    if (!b.visited_capacity)
        return;
    for (u64 i = 0; i < b.rows; ++i)
    {
        if (mask && !mask[i])
            continue;
        m_suite->check_task_ids(b.task_ids ? b.task_ids + i : nullptr, 1);
        u64* table = b.visited + i * b.visited_capacity;
        visited_clear(table, b.visited_capacity, b.visited_count[i]);
        visited_insert(table, b.visited_capacity, b.visited_count[i], row_view(b, i, *m_tasks[b.instance(i)]).hash());
    }
}

void HostEnv::reset(EnvBatch& b, const u8* mask, i32* count, bool keep_goals, bool sample) const
{
    check_env(*m_suite, b, nullptr);
    if (sample && !thresholds_of(b))
        throw std::invalid_argument("mymyr: env: a sampling reset needs a distribution of the instances");
    if (sample && b.rows && !b.reset_counts)
        throw std::invalid_argument("mymyr: env: a sampling reset needs the reset counters");
    check_bank(*m_suite, m_config, b.bank);
    const BankView bank = bank_of(b);
    const bool banked = bank.entries != 0;
    if (banked)
        check_bank_batch(b);
    // the rows' instances (with a bank: its entries) after the reset, checked (with given goals) before any row changes
    std::vector<i32> drawn, instances;
    EnvBatch after = b;
    const i32* chosen = banked ? b.start_ids : b.task_ids;
    if (sample && chosen)
    {
        drawn.assign(chosen, chosen + b.rows);
        for (u64 i = 0; i < b.rows; ++i)
            if (!mask || mask[i])
                drawn[i] = sample_row(b, i);
        chosen = drawn.data();
        if (!banked)
            after.task_ids = drawn.data();
    }
    if (banked)
    {
        check_start_ids(chosen, b.rows, bank.entries);
        instances.resize(b.rows);
        for (u64 i = 0; i < b.rows; ++i)
            instances[i] = !mask || mask[i] ? bank.task_ids[static_cast<u32>(chosen[i])]
                                            : static_cast<i32>(b.instance(i));
        after.task_ids = instances.data();
    }
    m_suite->check_task_ids(after.task_ids, b.rows);
    if (keep_goals)
        check_goals(*m_suite, after, mask);
    for (u64 i = 0; i < b.rows; ++i)
    {
        if (mask && !mask[i])
            continue;
        const u32 next = banked ? static_cast<u32>(chosen[i]) : after.instance(i);
        const u32 c = reset_row(b, i, next, keep_goals, b.words);  // what the row held: unknown
        if (count)
            count[i] = static_cast<i32>(c);
        if (b.at_goal)
            b.at_goal[i] = reset_goal(b, i, b.instance(i)) ? 1 : 0;
        if (b.reset_counts)
            ++b.reset_counts[i];
    }
}

bool HostEnv::goal_row(const EnvBatch& b, u64 i) const
{
    const Task& task = *m_tasks[b.instance(i)];
    if (b.goals())
        return mask_goal(b.states + i * b.row_words(), b.goal_pos + i * b.words, b.goal_neg + i * b.words,
                         std::min(b.words, task.words()));
    return task.is_goal(row_view(b, i, task));
}

bool HostEnv::reset_goal(const EnvBatch& b, u64 i, u32 instance) const
{
    return b.goals() ? goal_row(b, i) : m_init_goal[instance] != 0;
}

void HostEnv::goal(const EnvBatch& b, u8* goal) const
{
    if (b.rows && !goal)
        throw std::invalid_argument("mymyr: env: goal query needs an output array");
    check_env(*m_suite, b, nullptr);
    m_suite->check_task_ids(b.task_ids, b.rows);
    check_goals(*m_suite, b);
    for (u64 row = 0; row < b.rows; ++row)
        goal[row] = goal_row(b, row) ? 1 : 0;
}

void HostEnv::refresh(EnvBatch& b, i32* count, ThreadPool* pool)
{
    check_env(*m_suite, b, nullptr);
    m_suite->check_task_ids(b.task_ids, b.rows);
    check_goals(*m_suite, b);
    if (count)
        this->count(b, count, pool);
    if (b.at_goal)
        for (u64 i = 0; i < b.rows; ++i)
            b.at_goal[i] = goal_row(b, i) ? 1 : 0;
}

u32 HostEnv::count_row(const EnvBatch& b, u64 i) const
{
    const Task& task = *m_tasks[b.instance(i)];
    const WorkspaceLease lease = task.workspace();
    Successors& succ = lease->successors();
    succ.prepare(row_view(b, i, task));
    return count_prepared(succ, m_config, m_actions[b.instance(i)]);
}

void HostEnv::count(const EnvBatch& b, i32* count, ThreadPool* pool)
{
    check_env(*m_suite, b, nullptr);
    m_suite->check_task_ids(b.task_ids, b.rows);
    auto rows = [&](u64 lo, u64 hi)
    {
        for (u64 i = lo; i < hi; ++i)
            count[i] = static_cast<i32>(count_row(b, i));
    };
    if (!pool || pool->size() == 1)
        rows(0, b.rows);
    else
        pool->run(
            [&](u32 t)
            {
                const auto [lo, hi] = ThreadPool::slice(b.rows, t, pool->size());
                rows(lo, hi);
            });
}

void HostEnv::check_step(const EnvBatch& b, const StepOutputs& out, Actions action, const i32* next_task_ids) const
{
    check_env(*m_suite, b, &out);
    m_suite->check_task_ids(b.task_ids, b.rows);
    if (action.v64 && action.v32)
        throw std::invalid_argument("mymyr: env: actions given as int64 and as int32");
    if (m_config.actions == ActionSpace::Index && !action.given() && b.rows && !b.draws)
        throw std::invalid_argument("mymyr: env: the random policy needs the draw counters");
    if (m_suite->probabilistic() && b.rows && !b.draws)
        throw std::invalid_argument("mymyr: env: the steps of a probabilistic task draw outcomes: they need the draw "
                                    "counters");
    check_records(m_config, b, out);
    check_bank(*m_suite, m_config, b.bank);
    if (const BankView bank = bank_of(b); bank.entries)
    {
        check_bank_batch(b);
        check_start_ids(b.start_ids, b.rows, bank.entries);
        if (next_task_ids)
            check_start_ids(next_task_ids, b.rows, bank.entries);
    }
    else
        m_suite->check_task_ids(next_task_ids, b.rows);
    if (out.final_states && out.words && out.words < m_suite->words())
        for (u64 i = 0; i < b.rows; ++i)
            if (out.words < m_suite->instance(b.instance(i)).words)
                throw std::invalid_argument("mymyr: env: final state rows of " + std::to_string(out.words) +
                                            " words; instance " + std::to_string(b.instance(i)) + " has " +
                                            std::to_string(m_suite->instance(b.instance(i)).words));
}

void HostEnv::step_row(EnvBatch& b, u64 i, const StepOutputs& out, u64 o, i64 action, bool random,
                       i32 next_instance, Scratch& S) const
{
    if (m_config.actions != ActionSpace::Index)
        throw std::invalid_argument("mymyr: env: label mode requires explicit labels");
    step_row_impl(b, i, out, o, action, random, next_instance, S, nullptr);
}

void HostEnv::step_row(EnvBatch& b, u64 i, const StepOutputs& out, u64 o, i32 schema, const i32* binding,
                       i32 next_instance, Scratch& S) const
{
    if (m_config.actions != ActionSpace::Label)
        throw std::invalid_argument("mymyr: env: explicit labels require actions=Label");
    const RowLabel label{schema, binding};
    step_row_impl(b, i, out, o, 0, false, next_instance, S, &label);
}

void HostEnv::step_row_impl(EnvBatch& b, u64 i, const StepOutputs& out, u64 o, i64 action, bool random,
                            i32 next_instance, Scratch& S, const RowLabel* given) const
{
    const u32 inst = b.instance(i);
    const Task& task = *m_tasks[inst];
    // w: the instance's own words, all a step reads or writes of the row (the rest is padding); successors are kept
    // in scratch rows of w + NN words
    const u32 W = b.words, NN = b.numeric_words, RW = W + NN, nn = task.numeric_words();
    const u32 w = std::min(W, task.words()), SW = w + NN;
    const u32 FW = out.words ? out.words : W;
    const u32 L = m_label_width;
    u64* row = b.states + i * RW;
    const WorkspaceLease lease = task.workspace();
    Successors& succ = lease->successors();

    // 1. the chosen label's successor, or the current state's indexed successors
    const u32 nw = bits::trimmed_size(row, w);
    succ.prepare(StateView{row, nw, nn ? row + W : nullptr, nn});
    const bool already_goal = b.at_goal ? b.at_goal[i] != 0
                              : b.goals() ? mask_goal(row, b.goal_pos + i * W, b.goal_neg + i * W, w)
                                          : succ.goal_holds();
    S.succ.clear();
    S.schema.clear();
    S.binding.clear();
    const u32 actions = m_actions[inst];
    const TaskTable* const chance = m_probabilistic[inst];
    u32 c = 0;
    if (given)
    {
        c = count_prepared(succ, m_config, actions);
        const i32 schema = given->schema;
        if (!already_goal && c && schema >= 0 && static_cast<u32>(schema) < std::min(actions, succ.num_schemas()))
        {
            const u32 arity = succ.arity(static_cast<u32>(schema));
            S.label.resize(arity);
            for (u32 k = 0; k < arity; ++k)
                S.label[k] = ObjectId{static_cast<u32>(given->binding[k])};
            const ActionLabel label{SchemaId{static_cast<u32>(schema)}, S.label};
            const StateView current{row, nw, nn ? row + W : nullptr, nn};
            if (succ.is_applicable(current, label))
            {
                const Delta d = succ.apply_with_delta(current, label, S.next);
                S.succ.resize(SW);
                write_row(S.succ.data(), w, NN, row, nw, d);
                S.schema.push_back(schema);
                for (u32 k = 0; k < L; ++k)
                    S.binding.push_back(k < arity ? static_cast<i32>(S.label[k].v) : -1);
            }
        }
    }
    else if (!already_goal)
    {
        succ.generate<false>(
            [&](u32 schema, const ObjectId* binding, const Delta& d) -> bool
            {
                const usize at = S.succ.size();
                S.succ.resize(at + SW);
                write_row(S.succ.data() + at, w, NN, row, nw, d);
                S.schema.push_back(static_cast<i32>(schema));
                const u32 arity = succ.arity(schema);
                for (u32 k = 0; k < L; ++k)
                    S.binding.push_back(k < arity ? static_cast<i32>(binding[k].v) : -1);
                ++c;
                return true;
            },
            m_config.witness_pruning, m_config.canonical_order, 0, actions);
    }

    // 2. the choice
    u8 st = already_goal ? k_goal : k_ok;
    u64 a = 0;
    if (already_goal && !given)
        c = count_prepared(succ, m_config, actions);
    else if (!already_goal && c == 0)
        st = k_stuck;
    else if (!already_goal && given)
    {
        if (S.schema.empty())
            st = k_invalid;
    }
    else if (!already_goal && !random)
    {
        if (action < 0 || static_cast<u64>(action) >= c)
            st = k_invalid;
        else
            a = static_cast<u64>(action);
    }
    else if (!already_goal)
        a = rng::successor_index(b.seeds ? b.seeds[i] : m_config.seed, b.env_ids ? u64{b.env_ids[i]} : b.first_env + i,
                                 b.draws[i], c);
    // the action's schema, the schema of the drawn outcome, and that outcome's successor (the binding is the action's)
    const i32 chosen = st == k_ok ? S.schema[a] : -1;
    i32 applied = chosen, drawn = st == k_ok ? 0 : -1;
    if (chance && st == k_ok)
    {
        const u32 action_schema = static_cast<u32>(chosen);
        drawn = static_cast<i32>(rng::outcome_draw(b.seeds ? b.seeds[i] : m_config.seed,
                                                   b.env_ids ? u64{b.env_ids[i]} : b.first_env + i, b.draws[i],
                                                   chance->outcome_thresholds(action_schema),
                                                   chance->num_outcomes(action_schema)));
        if (drawn)
        {
            applied = static_cast<i32>(chance->outcome_schemas(action_schema)[drawn]);
            S.label.resize(succ.arity(static_cast<u32>(applied)));
            for (usize k = 0; k < S.label.size(); ++k)
                S.label[k] = ObjectId{static_cast<u32>(S.binding[a * L + k])};
            const StateView current{row, nw, nn ? row + W : nullptr, nn};
            const Delta d = succ.apply_with_delta(
                current, ActionLabel{SchemaId{static_cast<u32>(applied)}, S.label}, S.next);
            write_row(S.succ.data() + a * SW, w, NN, row, nw, d);
        }
    }
    if (b.draws)
        ++b.draws[i];
    if (out.schema)
        out.schema[o] = chosen;
    if (out.drawn)
        out.drawn[o] = drawn;
    if (out.binding)
    {
        i32* dst = out.binding + o * out.label_width;
        for (u32 k = 0; k < out.label_width; ++k)
            dst[k] = st == k_ok && k < L ? S.binding[a * L + k] : -1;
    }
    if (out.invalid)
        out.invalid[o] = st == k_invalid ? 1 : 0;
    const f32 cost = m_costs && st == k_ok
                         ? m_costs->step(inst, row, W, applied, S.binding.data() + a * L, succ, S.label, S.next)
                         : 0.0f;

    // 3. goal and successor count of the reached state (s' = s without a move): its w atom words at s2, its numeric
    // words at s2n
    const u64* s2 = st == k_ok ? S.succ.data() + a * SW : row;
    const u64* s2n = st == k_ok ? s2 + w : row + W;
    bool g = already_goal;
    u32 c2 = c;
    if (st == k_ok)
    {
        succ.prepare(StateView{s2, bits::trimmed_size(s2, w), nn ? s2n : nullptr, nn});
        g = b.goals() ? mask_goal(s2, b.goal_pos + i * W, b.goal_neg + i * W, w) : succ.goal_holds();
        c2 = count_prepared(succ, m_config, actions);
    }

    // 4. rewards, termination, truncation, the episode's record
    const bool dead = m_config.dead_end == DeadEnd::NoSuccessors && !g && ((st == k_ok && c2 == 0) || st == k_stuck);
    const bool term = g || (dead && m_config.dead_end_terminal);
    const bool absorbed = already_goal || (st == k_stuck && dead && m_config.dead_end_terminal);
    const i32 t2 = b.steps ? b.steps[i] + (absorbed ? 0 : 1) : 0;
    const u32 limit = m_config.limit(inst);
    const bool trunc = !term && limit && t2 >= static_cast<i32>(limit);
    const f32 reward = absorbed ? 0.0f
                                : m_config.step_reward + (g ? m_config.goal_reward : 0.0f) +
                                      (dead ? m_config.dead_end_reward : 0.0f);
    const bool over = !m_config.autoreset && b.episode_over[i];  // an earlier step ended the episode
    const Outcome outcome = outcome_of(over, term, g, trunc);
    auto sum = [&](const f32* running, f32 x) { return !running ? 0.0f : over ? running[i] : running[i] + x; };
    const f32 total = sum(b.episode_return, reward), total_cost = sum(b.episode_cost, cost);
    if (out.reward)
        out.reward[o] = reward;
    if (out.terminated)
        out.terminated[o] = term ? 1 : 0;
    if (out.truncated)
        out.truncated[o] = trunc ? 1 : 0;
    if (out.goal)
        out.goal[o] = g ? 1 : 0;
    if (out.outcome)
        out.outcome[o] = static_cast<u8>(outcome);
    if (out.final_task_ids)
        out.final_task_ids[o] = static_cast<i32>(inst);
    if (out.final_steps)
        out.final_steps[o] = t2;
    if (out.final_return)
        out.final_return[o] = total;
    const bool banked = m_config.starts != 0;
    if (banked && out.final_start_ids)
        out.final_start_ids[o] = b.start_ids[i];
    if (banked && out.final_start_length)
        out.final_start_length[o] = b.start_length[i];
    if (out.cost)
        out.cost[o] = cost;
    if (out.final_cost)
        out.final_cost[o] = total_cost;
    if (out.final_states)
    {
        u64* f = out.final_states + o * (FW + NN);
        std::copy_n(s2, w, f);
        std::fill(f + w, f + FW, u64{0});
        std::copy_n(s2n, NN, f + FW);
    }

    bool revisited = false;
    const bool idle = !m_config.autoreset && (over || absorbed);  // the episode is over: its table stays
    if (b.visited_capacity && !idle)
    {
        const u32 H = b.visited_capacity;
        revisited = visited_insert(b.visited + i * H, H, b.visited_count[i],
                                   StateView{s2, bits::trimmed_size(s2, w), nn ? s2n : nullptr, nn}.hash());
        if (b.visited_count[i] == static_cast<i32>(H))
            std::atomic_ref<i32>(b.visited_status[i]).fetch_or(1, std::memory_order_relaxed);  // read while steps run
    }
    if (out.revisited)
        out.revisited[o] = revisited ? 1 : 0;

    // 5. the move, or the autoreset
    if (m_config.autoreset && (term || trunc))
    {
        const u32 next = next_instance >= 0 ? static_cast<u32>(next_instance)
                         : b.reset_counts && thresholds_of(b) ? static_cast<u32>(sample_row(b, i))
                         : banked                             ? static_cast<u32>(b.start_ids[i])
                                                              : inst;
        if (b.reset_counts)
            ++b.reset_counts[i];
        const u32 n0 = reset_row(b, i, next, false, w);
        if (out.count)
            out.count[o] = static_cast<i32>(n0);
        if (b.at_goal)
            b.at_goal[i] = reset_goal(b, i, b.instance(i)) ? 1 : 0;
        return;
    }
    if (b.at_goal)
        b.at_goal[i] = g ? 1 : 0;
    if (st == k_ok)
    {
        std::copy_n(s2, w, row);
        std::copy_n(s2n, NN, row + W);
    }
    if (b.steps)
        b.steps[i] = t2;
    if (b.episode_return)
        b.episode_return[i] = total;
    if (b.episode_cost)
        b.episode_cost[i] = total_cost;
    if (!m_config.autoreset)
        b.episode_over[i] = over || outcome != Outcome::Ongoing ? 1 : 0;
    if (out.count)
        out.count[o] = static_cast<i32>(c2);
}

void HostEnv::step(EnvBatch& b, const StepOutputs& out, Actions action, const i32* next_task_ids, ThreadPool* pool)
{
    if (m_config.actions != ActionSpace::Index)
        throw std::invalid_argument("mymyr: env: label mode requires explicit labels; the random policy is unavailable");
    check_step(b, out, action, next_task_ids);
    step_impl(b, out, action, nullptr, next_task_ids, pool);
}

void HostEnv::step(EnvBatch& b, const StepOutputs& out, Labels labels, const i32* next_task_ids, ThreadPool* pool)
{
    if (m_config.actions != ActionSpace::Label)
        throw std::invalid_argument("mymyr: env: explicit labels require actions=Label");
    check_step(b, out, {}, next_task_ids);
    if (b.rows && (!labels.schema || (m_suite->label_width() && !labels.binding)))
        throw std::invalid_argument("mymyr: env: label mode needs schema and binding arrays");
    if (labels.stride < m_suite->label_width())
        throw std::invalid_argument("mymyr: env: label binding stride is below the suite's largest schema arity");
    step_impl(b, out, {}, &labels, next_task_ids, pool);
}

void HostEnv::step_impl(EnvBatch& b, const StepOutputs& out, Actions action, const Labels* labels,
                        const i32* next_task_ids, ThreadPool* pool)
{
    const bool random = !labels && !action.given();
    const u32 T = pool ? pool->size() : 1;
    if (m_scratch.size() < T)
        m_scratch.resize(T);
    auto rows = [&](u64 lo, u64 hi, Scratch& S)
    {
        for (u64 i = lo; i < hi; ++i)
        {
            RowLabel given{-1, nullptr};
            if (labels)
                given = {labels->schema[i], labels->binding ? labels->binding + i * labels->stride : nullptr};
            step_row_impl(b, i, out, i, labels || random ? 0 : action.at(i), random,
                          next_task_ids ? next_task_ids[i] : -1, S, labels ? &given : nullptr);
        }
    };
    if (T == 1 || b.rows < 2)
        rows(0, b.rows, m_scratch[0]);
    else
        pool->run(
            [&](u32 t)
            {
                const auto [lo, hi] = ThreadPool::slice(b.rows, t, T);
                rows(lo, hi, m_scratch[t]);
            });
}
}  // namespace mymyr::rl
