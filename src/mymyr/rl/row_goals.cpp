#include "mymyr/rl/row_goals.hpp"

#include "mymyr/rl/task_suite.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <stdexcept>
#include <string>
#include <vector>

namespace mymyr::rl
{
namespace
{
constexpr u64 k_chunk = 256;  // rows a member takes at a time

/// Calls f(begin, end) on chunks of [0, rows): the pool's members share them, or the calling thread takes all.
template<class F>
void each_chunk(u64 rows, ThreadPool* pool, F&& f)
{
    if (!pool || pool->size() == 1 || rows <= k_chunk)
    {
        if (rows)
            f(u64{0}, rows);
        return;
    }
    std::atomic<u64> next{0};
    pool->run(
        [&](u32)
        {
            for (u64 begin; (begin = next.fetch_add(k_chunk, std::memory_order_relaxed)) < rows;)
                f(begin, std::min(rows, begin + k_chunk));
        });
}

/// What the rows of an instance are checked and tested with.
struct Instance
{
    i32 id = -1;
    const Task* task = nullptr;
    u32 words = 0, slots = 0;                  // its atom words and fluent slots
    const u64 *pos = nullptr, *neg = nullptr;  // its goal as masks of `words` words; null: masks do not decide it
    u8 goals_status = 0;                       // k_row_goal: the one pair of goal masks of all rows does not fit it
};

/// The checked arguments of a call.
class Batch
{
public:
    /// Throws std::invalid_argument for arrays of the wrong shapes.
    Batch(const TaskSuite& s, StateBatchView states, const i32* task_ids, const RowGoalMasks* masks, const char* what)
        : suite(s), in(states), ids(task_ids), goals(masks), m_call(std::string("mymyr: ") + what)
    {
        check_shapes();
        if (suite.size() > in.rows)
            return;
        m_instances.reserve(suite.size());
        for (u32 g = 0; g < suite.size(); ++g)
            m_instances.push_back(instance(g));
    }

    const TaskSuite& suite;
    const StateBatchView in;
    const i32* const ids;
    const RowGoalMasks* const goals;

    [[nodiscard]] i32 id(u64 i) const noexcept { return ids ? ids[i] : 0; }
    [[nodiscard]] const u64* pos(u64 i) const noexcept { return goals->pos.row(goals->pos.rows == 1 ? 0 : i); }
    [[nodiscard]] const u64* neg(u64 i) const noexcept { return goals->neg.row(goals->neg.rows == 1 ? 0 : i); }

    /// The instance of row i, or null if the row's task id names none. `own` holds it in a batch of fewer rows than
    /// instances.
    [[nodiscard]] const Instance* find(u64 i, Instance& own) const
    {
        const i32 g = id(i);
        if (g < 0 || static_cast<u32>(g) >= suite.size())
            return nullptr;
        if (!m_instances.empty())
            return &m_instances[static_cast<u32>(g)];
        own = instance(static_cast<u32>(g));
        return &own;
    }

    /// The status of row i, of the instance that find() gave.
    [[nodiscard]] u8 status(u64 i, const Instance* at) const
    {
        if (!at)
            return k_row_task_id;
        const bool own = goals && goals->pos.rows != 1;
        return at->goals_status | row_status(in.row(i), in.words, at->words, at->slots, own ? pos(i) : nullptr,
                                             own ? neg(i) : nullptr, own ? goals->pos.words : 0);
    }

    /// Throws for the first invalid row that is no padding row.
    void check_rows(ThreadPool* pool) const
    {
        std::atomic<u64> first{in.rows};
        each_chunk(in.rows, pool,
                   [&](u64 begin, u64 end)
                   {
                       Instance own;
                       for (u64 i = begin; i < end; ++i)
                       {
                           if (!status(i, find(i, own)) || id(i) == -1)
                               continue;
                           u64 seen = first.load(std::memory_order_relaxed);
                           while (i < seen && !first.compare_exchange_weak(seen, i, std::memory_order_relaxed))
                           {
                           }
                           return;
                       }
                   });
        const u64 i = first.load(std::memory_order_relaxed);
        if (i == in.rows)
            return;
        Instance own;
        const Instance* at = find(i, own);
        const u8 bits = status(i, at);
        const std::string row = std::to_string(i), instance = std::to_string(id(i));
        if (bits & k_row_task_id)
            throw std::invalid_argument(m_call + ": task id " + instance + " of row " + row + " is outside the " +
                                        suite.noun() + "'s " + std::to_string(suite.size()) +
                                        " instances (-1 names a padding row)");
        if (bits & k_row_narrow)
            throw std::invalid_argument(m_call + ": state rows of " + std::to_string(in.words) +
                                        " atom words; the states of instance " + instance + " have " +
                                        std::to_string(at->words));
        if (bits & k_row_slots)
            throw std::invalid_argument(m_call + ": state row " + row +
                                        " sets atom slots its instance does not have (a state of another task?)");
        throw std::invalid_argument(m_call + ": the goal masks of row " + row +
                                    " set bits that are no fluent slots of instance " + instance);
    }

private:
    [[nodiscard]] Instance instance(u32 g) const
    {
        const TaskTable::Instance& of = suite.instance(g);
        const bool masks = of.goal_undecided.empty();
        Instance out{.id = static_cast<i32>(g), .task = of.task.get(), .words = of.task->words(),
                     .slots = of.task->atoms().fluent_slots(), .pos = masks ? of.goal_pos.data() : nullptr,
                     .neg = masks ? of.goal_neg.data() : nullptr};
        if (goals && goals->pos.rows == 1 && !goal_masks_fit(pos(0), neg(0), goals->pos.words, out.slots))
            out.goals_status = k_row_goal;
        return out;
    }

    void check_shapes() const
    {
        if (in.rows && !in.data)
            throw std::invalid_argument(m_call + ": null state buffer");
        if (in.stride && in.stride < u64{in.words} + in.numeric_words)
            throw std::invalid_argument(m_call + ": row stride smaller than the row width");
        if (in.numeric_words != suite.numeric_words())
            throw std::invalid_argument(m_call + ": the states carry " + std::to_string(in.numeric_words) +
                                        " numeric words per row, the " + suite.noun() + " has " +
                                        std::to_string(suite.numeric_words()));
        if (!ids && in.rows && suite.size() > 1)
            throw std::invalid_argument(m_call + ": a batch over a " + suite.noun() + " of " +
                                        std::to_string(suite.size()) + " instances needs task ids");
        if (!goals)
            return;
        const StateBatchView &p = goals->pos, &n = goals->neg;
        if (p.rows != n.rows || p.words != n.words)
            throw std::invalid_argument(m_call + ": the goal masks have different shapes, [" + std::to_string(p.rows) +
                                        ", " + std::to_string(p.words) + "] and [" + std::to_string(n.rows) + ", " +
                                        std::to_string(n.words) + "] words");
        if (p.rows != 1 && p.rows != in.rows)
            throw std::invalid_argument(m_call + ": the goal masks have " + std::to_string(p.rows) + " rows for " +
                                        std::to_string(in.rows) + " states; they need one row, or one per state");
        if (p.rows && p.words && (!p.data || !n.data))
            throw std::invalid_argument(m_call + ": null goal masks");
    }

    std::string m_call;                 // the start of the messages
    std::vector<Instance> m_instances;  // of a batch with a row for each: all of them
};

/// The literals of a goal given as masks that do not hold in a state of `words` words; with Stop, any positive number
/// for a goal that does not hold.
template<bool Stop>
i32 open_literals(const u64* s, u32 words, const u64* pos, const u64* neg, u32 goal_words)
{
    i32 n = 0;
    for (u32 w = 0; w < goal_words; ++w)
    {
        const u64 x = w < words ? s[w] : 0;
        const u64 open = (pos[w] & ~x) | (neg[w] & x);
        if (Stop && open)
            return 1;
        n += std::popcount(open);
    }
    return n;
}

/// The goals of the rows of a batch, for one thread. It holds the workspace of the last instance whose goal needs one
/// (derived literals, numeric constraints), which its next rows share.
class RowGoals
{
public:
    explicit RowGoals(const Batch& batch) : m_batch(batch) {}

    /// The parts of the goal of row i, a valid row of instance `at`, that do not hold; with Stop, any positive number
    /// for a goal that does not hold.
    template<bool Stop>
    [[nodiscard]] i32 open(u64 i, const Instance& at)
    {
        const StateBatchView& in = m_batch.in;
        const u64* row = in.row(i);
        if (m_batch.goals)
            return open_literals<Stop>(row, in.words, m_batch.pos(i), m_batch.neg(i), m_batch.goals->pos.words);
        if (at.pos)
            return open_literals<Stop>(row, at.words, at.pos, at.neg, at.words);
        if (at.id != m_instance)
        {
            m_ws = at.task->workspace();
            m_instance = at.id;
        }
        const StateView state{row, at.words, in.numeric_words ? row + in.words : nullptr, at.task->numeric_words()};
        Successors& succ = m_ws->successors();
        return Stop ? !succ.is_goal(state) : static_cast<i32>(succ.unsatisfied_goals(state));
    }

private:
    const Batch& m_batch;
    WorkspaceLease m_ws;
    i32 m_instance = -1;
};
}  // namespace

void check_rows(const TaskSuite& suite, StateBatchView in, const i32* task_ids, const char* what)
{
    Batch(suite, in, task_ids, nullptr, what).check_rows(nullptr);
}

void row_goals(const TaskSuite& suite, StateBatchView in, const i32* task_ids, const RowGoalMasks* goals,
               const RowGoalOutputs& out, Invalid invalid, ThreadPool* pool, const char* what)
{
    const Batch batch(suite, in, task_ids, goals, what);
    if (invalid == Invalid::Throw)
        batch.check_rows(pool);
    each_chunk(in.rows, pool,
               [&](u64 begin, u64 end)
               {
                   Instance own;
                   RowGoals counter(batch);
                   for (u64 i = begin; i < end; ++i)
                   {
                       const Instance* at = batch.find(i, own);
                       // after check_rows, padding rows alone have no value
                       const u8 status = invalid == Invalid::Mark || !at ? batch.status(i, at) : u8{0};
                       if (out.status)
                           out.status[i] = status;
                       if (!out.holds && !out.count)
                           continue;
                       const i32 open = status      ? -1
                                        : out.count ? counter.open<false>(i, *at)
                                                    : counter.open<true>(i, *at);
                       if (out.holds)
                           out.holds[i] = open == 0;
                       if (out.count)
                           out.count[i] = open;
                   }
               });
}
}  // namespace mymyr::rl
