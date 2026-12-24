#include "mymyr/rl/row_goal_arrays.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/rl/task_arrays.hpp"

#include <limits>
#include <span>
#include <stdexcept>

namespace mymyr::rl
{
namespace
{
u32 offset(usize n)
{
    if (n > std::numeric_limits<u32>::max())
        throw std::length_error("mymyr: the goals of a suite exceed 2^32 - 1 entries");
    return static_cast<u32>(n);
}

/// The words of a goal's masks that have a literal.
void add_words(std::vector<dev::GoalWord>& out, std::span<const u64> pos, std::span<const u64> neg)
{
    for (usize w = 0; w < pos.size(); ++w)
        if (pos[w] | neg[w])
            out.push_back({.pos = pos[w], .neg = neg[w], .word = static_cast<u32>(w)});
}

/// The masks over `slots` slots of literals given as slots.
std::vector<u64> mask_of(const std::vector<u32>& literals, u32 slots)
{
    std::vector<u64> mask(bits::words_for(slots));
    for (const u32 s : literals)
        bits::set(mask.data(), s);
    return mask;
}
}  // namespace

RowGoalArrays::RowGoalArrays(const TaskSuite& suite)
{
    // the ground programs of the goals' numeric constraints, instance after instance: loads of slots, constants (their
    // indices move) and arithmetic
    const auto program = [&](const plan::Numeric& n, plan::NumProg p)
    {
        const u32 begin = offset(code.size() / 4);
        for (u32 i = p.begin; i < p.end; ++i)
        {
            const plan::NumIns& in = n.code[i];
            u32 a = in.a;
            switch (in.op)
            {
                case plan::NumOp::Const:
                    a = offset(consts.size());
                    consts.push_back(n.consts[in.a]);
                    break;
                case plan::NumOp::LoadF64:
                case plan::NumOp::LoadI32:
                case plan::NumOp::LoadStatic:
                    throw std::logic_error("mymyr: a numeric goal constraint has a parameter (internal error)");
                default: break;
            }
            code.insert(code.end(), {static_cast<u32>(in.op), in.ar, a, in.b});
        }
        checks.insert(checks.end(), {begin, offset(code.size() / 4)});
    };
    const auto begin = [&]
    {
        dev::RowGoalInstance& at = instances.emplace_back();
        at.fluent = offset(fluent.size());
        at.derived = offset(derived.size());
        at.checks = offset(checks.size() / 5);
        return &at;
    };
    instances.reserve(suite.size() + usize{1});
    for (u32 g = 0; g < suite.size(); ++g)
    {
        const Task& task = *suite.task(g);
        const plan::Numeric& numeric = task.compiled().num;
        const GoalMasks goal = goal_masks(task);
        dev::RowGoalInstance& at = *begin();
        at.words = task.words();
        at.slots = task.atoms().fluent_slots();
        at.open = goal.open;
        at.storage = numeric.storage == NumericStorage::I32 ? 1 : 0;
        at.tolerant = numeric.tolerant ? 1 : 0;
        add_words(fluent, goal.pos, goal.neg);
        const u32 slots = task.atoms().derived_slots();
        add_words(derived, mask_of(goal.derived_pos, slots), mask_of(goal.derived_neg, slots));
        for (const plan::NumCheck& c : numeric.goal)
        {
            checks.push_back(static_cast<u32>(c.cmp));
            program(numeric, c.lhs);
            program(numeric, c.rhs);
        }
    }
    begin();
}

dev::RowGoalView RowGoalArrays::view() const noexcept
{
    dev::RowGoalView v;
    v.instances = instances.data();
    v.fluent = fluent.data();
    v.derived = derived.data();
    v.numeric.code = code.data();
    v.numeric.consts = consts.data();
    v.numeric.checks = checks.data();
    v.count = static_cast<u32>(instances.size() - 1);
    return v;
}
}  // namespace mymyr::rl
