#include "mymyr/encoding/context.hpp"

#include "lean.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/encoding/detail/horizon.hpp"
#include "mymyr/encoding/detail/node_bounds.hpp"
#include "mymyr/encoding/detail/literals.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <string>

namespace mymyr::encoding
{
namespace
{
using detail::Cell;
using detail::CellOp;

bool is_state_relation(const Relation& relation)
{
    const bool state_lane = relation.lane == Lane::Fluent || relation.lane == Lane::Static || relation.lane == Lane::Derived;
    return state_lane && relation.sign == 0 && !relation.level && !relation.derivation && !relation.state_anchored &&
           relation.predicate >= 0;
}

/// Whether the first slot of relation `id` has role `role` (a relation of arity 0 has no slot).
bool leads_with(const EncodingSchema& schema, u32 id, SlotRole role)
{
    const auto roles = schema.slot_roles(id);
    return !roles.empty() && roles.front() == role;
}

std::span<const i32> ints(const rl::ArrayBundle& bundle, const char* name)
{
    const rl::ArrayInfo* info = bundle.find(name);
    return {static_cast<const i32*>(bundle.data(*info)), info->elements()};
}

/// The parts of the goal literals that can have relations of their own: the values of GoalDerivation.
constexpr u32 k_num_goal_parts = static_cast<u32>(GoalDerivation::KeptUnsatisfied) + 1u;

/// The goal relations of the schema: for every domain predicate, the relation of its goal literals of each sign
/// (positive, negative) of each part (GoalDerivation; -1: the schema has none).
struct GoalRelations
{
    std::vector<i32> id;   // [predicate, sign, part]
    std::vector<u8> node;  // [relation]: its tuples start with a goal node

    [[nodiscard]] i32 at(u32 predicate, u32 sign, u32 part) const
    {
        return id[(u64{predicate} * 2 + sign) * k_num_goal_parts + part];
    }
    /// Whether the schema has a relation of a part from `first` on: 0 any, 1 one that depends on the state.
    [[nodiscard]] bool any(u32 predicate, u32 sign, u32 first) const
    {
        for (u32 part = first; part < k_num_goal_parts; ++part)
            if (at(predicate, sign, part) >= 0)
                return true;
        return false;
    }
};

/// The subgoal and history relations of the schema, by predicate: for each of the levels 1 to 3 the relations of the
/// goal parts of each sign (GoalDerivation), and the history relation of each sign (-1: the schema has none).
struct LayerRelations
{
    std::vector<i32> subgoal;  // [level - 1, predicate, sign, part]
    std::vector<i32> history;  // [predicate, sign]
    std::vector<u8> node;      // [relation]: its tuples start with a subgoal or history node

    [[nodiscard]] i32 subgoal_at(u32 level, u32 predicate, u32 sign, u32 part) const
    {
        const u64 per_level = subgoal.size() / 3;
        return subgoal[u64{level - 1} * per_level + (u64{predicate} * 2 + sign) * k_num_goal_parts + part];
    }
    [[nodiscard]] i32 history_at(u32 predicate, u32 sign) const { return history[u64{predicate} * 2 + sign]; }
};

/// The nodes of the literals of the goal, or of the subgoal levels, in the cells of every instance.
struct LevelNodes
{
    bool listed = false;    // node cells list the literals that have nodes
    u32 own = 0;            // Cell::node of the plain cells whose tuples make the nodes (GoalMode::PlainNode)
    GoalClasses classes = k_all_goals;  // the node cells: the literals that have nodes
    u32 codes = 0;          // the node cells: detail::node_codes, with a previous state the part of each class
    bool classified = false;  // the role or the target group of a node depends on the class of its literal
};

/// The goal and subgoal nodes of a schema.
struct GoalNodeCells
{
    std::array<LevelNodes, 2> levels;  // of the goal, of the subgoal levels

    [[nodiscard]] const LevelNodes& at(u32 level) const { return levels[level == 0 ? 0 : 1]; }
};

/// The nodes that the options of `schema` give the literals of its goal levels; `previous`: the rows of the context
/// have a previous state.
GoalNodeCells describe_goal_nodes(const EncodingSchema& schema, bool previous)
{
    GoalNodeCells out;
    for (const bool subgoal : {false, true})
    {
        const GoalNodes goals = goal_nodes(schema.options(), subgoal ? NodeKind::Subgoal : NodeKind::Goal);
        LevelNodes& level = out.levels[subgoal ? 1 : 0];
        if (goals.nodes == 0)
            continue;
        if (!schema.has_goal_nodes())
        {
            level.own = goals.targets != 0 ? detail::k_own_target : detail::k_own_node;
            continue;
        }
        level.listed = true;
        level.classes = goals.nodes;
        if (previous)
        {
            const auto code = [](GoalClasses classes, const auto& parts, u32 cls)
            { return ((classes >> cls) & 1u) != 0 ? static_cast<u32>(parts[cls]) : detail::k_no_part; };
            for (u32 cls = 0; cls < k_num_goal_classes; ++cls)
            {
                const u32 role = code(goals.nodes, goals.node_part, cls);
                const u32 group = code(goals.targets, goals.target_part, cls);
                level.codes |= (role << (4u * cls)) | (group << (16u + 4u * cls));
                level.classified = level.classified || role != detail::class_role_part(level.codes, 0) ||
                                   group != detail::class_group_part(level.codes, 0);
            }
            continue;
        }
        const auto pick = [](bool parts, bool satisfied, auto whole, auto sat, auto unsat)
        { return static_cast<u32>(!parts ? whole : satisfied ? sat : unsat); };
        std::array<u32, 2> role, group;
        for (const bool satisfied : {false, true})
        {
            const GoalClasses part = satisfied ? k_satisfied_goals : k_unsatisfied_goals;
            const u32 role_code =
                subgoal ? pick(goals.node_parts, satisfied, EntityRole::Subgoal, EntityRole::SubgoalSatisfied,
                               EntityRole::SubgoalUnsatisfied)
                        : pick(goals.node_parts, satisfied, EntityRole::Goal, EntityRole::GoalSatisfied,
                               EntityRole::GoalUnsatisfied);
            const u32 group_code =
                subgoal ? pick(goals.target_parts, satisfied, TargetGroup::Subgoal, TargetGroup::SubgoalSatisfied,
                               TargetGroup::SubgoalUnsatisfied)
                        : pick(goals.target_parts, satisfied, TargetGroup::Goal, TargetGroup::GoalSatisfied,
                               TargetGroup::GoalUnsatisfied);
            role[satisfied ? 1 : 0] = (goals.nodes & part) != 0 ? role_code : detail::k_no_code;
            group[satisfied ? 1 : 0] = (goals.targets & part) != 0 ? group_code : detail::k_no_code;
        }
        level.codes = detail::node_codes(role[0], role[1], group[0], group[1]);
        level.classified = goals.nodes != k_all_goals || role[0] != role[1] || group[0] != group[1];
    }
    return out;
}

/// A cell of relation `relation` (its slots counted in 16 bits: EncodingContext::build checks them) over [a, b).
Cell make_cell(u32 id, u32 op, u32 a, u32 b, const Relation& relation, u32 node = 0)
{
    Cell cell;
    cell.relation = id;
    cell.op = op;
    cell.a = a;
    cell.b = b;
    cell.arity = static_cast<u16>(relation.arity);
    cell.logical_arity = static_cast<u16>(relation.logical_arity);
    cell.node = node;
    return cell;
}

/// Links the goal cells of a list to its node cells, which it returns. While a list is built, Cell::node of a node cell
/// and of the goal cells whose literals it lists is a key they share; it becomes the index of the node cell and what
/// the cell's count adds to the nodes (detail::NodeLink). `cells` are sorted by relation, so the cells of a key are the
/// relations of one predicate, sign and level, side by side: the plain one and those of the parts. The literals of two
/// parts are disjoint, or those of one are among those of the other. The node cells of the goal precede those of the
/// subgoal levels, each in the order of the relations; a node cell without a goal cell has no literal in this list and
/// is left out. `previous`: the schema compares with a previous state.
std::vector<Cell> link_nodes(std::vector<Cell>& cells, const std::vector<Cell>& nodes, bool previous)
{
    std::map<u32, std::vector<Cell*>> runs;
    for (Cell& cell : cells)
        if (detail::carries_goal_node(cell))
            runs[cell.node].push_back(&cell);
    std::vector<std::pair<std::span<Cell* const>, const Cell*>> order;
    for (const Cell& node : nodes)
        if (const auto run = runs.find(node.node); run != runs.end())
            order.emplace_back(run->second, &node);
    if (order.size() != runs.size())
        throw std::logic_error("mymyr: encoding: a goal relation has no node cell");
    std::ranges::sort(order, {}, [](const auto& entry)
                      { return std::pair(detail::goal_op_level(entry.second->op) != 0, entry.first.back()); });
    std::vector<Cell> out;
    for (const auto& [run, node] : order)
    {
        const u32 at = static_cast<u32>(out.size()) + 1u;
        if (at > detail::k_node_index)
            throw std::invalid_argument("mymyr: encoding: too many goal relations for goal nodes");
        for (Cell* cell : run)
            cell->node = at;
        // the largest cells within `classes`: each of the literals they list is in one of them
        const auto cover = [&run](u32 classes)
        {
            std::pair<std::vector<Cell*>, u32> found;
            for (Cell* cell : run)
            {
                const u32 own = detail::listed_classes(cell->op);
                const auto holds_it = [&](const Cell* other)
                {
                    const u32 its = detail::listed_classes(other->op);
                    return (its & ~classes) == 0 && its != own && (own & ~its) == 0;
                };
                if ((own & ~classes) != 0 || std::ranges::any_of(run, holds_it))
                    continue;
                found.first.push_back(cell);
                found.second |= own;
            }
            return found;
        };
        const auto [largest, listed] = cover(detail::k_all_classes);
        for (Cell* cell : largest)
            cell->node |= detail::k_node_counts;
        // the targets: the literals of the cells within them, or those of the plain cell less the cells of the others
        const bool holding = !previous && detail::node_group(node->relation, true) != detail::k_no_code;
        const bool failing = !previous && detail::node_group(node->relation, false) != detail::k_no_code;
        const u32 targets = (previous ? detail::target_classes(node->relation)
                                      : (holding ? k_satisfied_goals : 0u) | (failing ? k_unsatisfied_goals : 0u)) &
                            listed;
        const auto [within, reached] = cover(targets);
        const auto [others, rest] = cover(listed & ~targets);
        if (reached == targets)
            for (Cell* cell : within)
                cell->node |= detail::k_node_targets;
        else if ((rest | targets) == listed)
        {
            for (Cell* cell : largest)
                cell->node |= detail::k_node_targets;
            for (Cell* cell : others)
                cell->node |= detail::k_node_targets_less;
        }
        else
            largest.front()->node |= holding ? detail::k_node_targets_satisfied : detail::k_node_targets_unsatisfied;
        run.back()->node |= detail::k_node_last;
        out.push_back(*node);
        out.back().node = at;
    }
    return out;
}

/// Links the goal cells of a list of a horizon, sorted by relation, to its node cells, which it returns: Cell::node of
/// a goal cell becomes 1 + the index of the node cell with its key, those of the goal before those of the subgoal
/// levels, each in the order of the relations. The key of a node cell is in Cell::node while a list is built; a node
/// cell without a goal cell has no literal in this list and is left out.
std::vector<Cell> link_horizon_nodes(std::vector<Cell>& cells, const std::vector<Cell>& nodes)
{
    std::vector<Cell> out;
    for (const bool subgoal : {false, true})
        for (Cell& cell : cells)
        {
            if (!detail::horizon_carries_node(cell) ||
                (detail::goal_op_level(detail::horizon_low(cell.op)) != 0) != subgoal)
                continue;
            const auto key = std::ranges::find(nodes, cell.node, &Cell::node);
            if (key == nodes.end())
                throw std::logic_error("mymyr: encoding: a goal relation has no node cell");
            // the relations of one predicate, sign and level are side by side
            if (out.empty() || out.back().node != key->node)
                out.push_back(*key);
            if (out.size() > detail::k_node_index)
                throw std::invalid_argument("mymyr: encoding: too many goal relations for goal nodes");
            cell.node = static_cast<u32>(out.size());
        }
    for (usize k = 0; k < out.size(); ++k)
        out[k].node = static_cast<u32>(k) + 1u;
    return out;
}

/// What one relation of a horizon schema lists, for the relations of a predicate.
struct HorizonRelation
{
    u32 relation;
    detail::HorizonKind kind;
    detail::HorizonScope scope;
    bool lead;      // each tuple starts with the entity of its state node
    bool minus;     // Delta: the atoms the node deletes; Added: the literals it falsifies
    bool negative;  // Goal, Sat, Added: the negative literals
    u32 level;      // Goal, Sat, Added: the goal level
    Lane lane;
    detail::GoalMode mode;  // Goal, Sat, Added: the goal op's mode
    bool node = false;      // Goal, Sat, Added: each tuple has the node of its literal before the objects
};

/// The horizon relations of a schema's predicates (by domain predicate id), and the cells of its edge relations.
struct HorizonRelations
{
    std::vector<std::vector<HorizonRelation>> by_predicate;
    std::vector<u8> goal;  // [predicate, sign]: some relation lists literals of the goal (level 0) for them
    std::vector<Cell> edge_cells;
};

/// The relation `id` of a horizon schema as its cells are made; none for the edge relations.
std::optional<HorizonRelation> describe_horizon(const EncodingSchema& schema, u32 id)
{
    using detail::HorizonKind;
    using detail::HorizonScope;
    const Relation& r = schema.relation(id);
    const FlatOptions& o = schema.options();
    if (r.predicate < 0)
        return std::nullopt;
    const bool split = o.horizon.mode == HorizonMode::Full && o.horizon.root == RootPolicy::Exclude;
    const bool nodes_too = o.horizon.mode == HorizonMode::Full && !split;
    const auto roles = schema.slot_roles(id);
    HorizonRelation d{id, HorizonKind::Facts, HorizonScope::Root, !roles.empty() && roles.front() == SlotRole::State,
                      false, r.sign < 0, r.level.value_or(0), r.lane, detail::GoalMode::Plain,
                      std::ranges::contains(roles, SlotRole::GoalTarget) ||
                          std::ranges::contains(roles, SlotRole::SubgoalTarget)};
    switch (r.lane)
    {
    case Lane::Fluent:
    case Lane::Static:
    case Lane::Derived:
        if (r.sign != 0)
        {
            d.kind = HorizonKind::Delta;
            d.scope = HorizonScope::Nodes;
            d.minus = r.sign < 0;
        }
        else if (r.state_anchored)
            d.scope = HorizonScope::Nodes;
        else if (nodes_too && r.lane != Lane::Static)
            d.scope = HorizonScope::All;
        return d;
    case Lane::Goal:
        d.kind = HorizonKind::Goal;
        return d;
    case Lane::GoalSatisfaction:
        if (*r.derivation == GoalDerivation::Satisfied || *r.derivation == GoalDerivation::Unsatisfied)
        {
            d.kind = HorizonKind::Sat;
            d.mode = *r.derivation == GoalDerivation::Satisfied ? detail::GoalMode::Satisfied
                                                                  : detail::GoalMode::Unsatisfied;
            // the root alone lists the goals that do not hold, unless the options ask for them at every state
            const bool root_only =
                *r.derivation == GoalDerivation::Unsatisfied && o.horizon.unsatisfied_at == UnsatisfiedAt::Root;
            d.scope = r.state_anchored           ? HorizonScope::Nodes
                      : nodes_too && !root_only ? HorizonScope::All
                                                : HorizonScope::Root;
        }
        else
        {
            d.kind = HorizonKind::Added;
            d.scope = HorizonScope::Nodes;
            d.minus = *r.derivation == GoalDerivation::AddedUnsatisfied;
        }
        return d;
    default:
        return std::nullopt;
    }
}

/// Bits of the per-instance flags that tell whether the derived atoms of a row are needed.
constexpr u8 k_needs_state = detail::k_needs_state_derived;
constexpr u8 k_needs_instance_goal = detail::k_needs_goal_derived;
constexpr u8 k_needs_row_goal = detail::k_needs_row_goal_derived;

/// What one instance contributes to the arrays.
struct InstanceRows
{
    std::vector<Cell> cells;      // with the instance's goal: the goal cells that can hold a tuple, narrowed
    std::vector<Cell> row_cells;  // with the goals of a row: the goal cells of every predicate that has slots
    std::vector<Cell> plain_cells, plain_row_cells;  // the same two lists without the action cells
    std::array<std::vector<Cell>, 12> extended;      // the four lists with the cells of subgoal layers, of history
                                                     // steps, and of both: index (e - 1) * 4 + k for e (1: layers,
                                                     // 2: history, 3: both) and the list k of {cells, row_cells,
                                                     // plain_cells, plain_row_cells}
    std::array<std::vector<Cell>, 16> fixed;         // the 16 lists for rows with constant literals: index e * 4 + k,
                                                     // the list k (e 0) or the extended list, with the goal cells of
                                                     // the predicates without slots (detail::cell_list)
    std::array<std::vector<Cell>, 32> nodes;         // the node cells of the 32 lists (in the order of lists_of)
    std::vector<i32> slot_args, derived_args, static_args;  // rows of max_arity objects, -1 padded
    std::vector<i32> numeric_args;                          // the same for the numeric slots
    std::vector<Cell> numeric_cells;                        // one per numeric function that has slots
    u64 numeric_tuples = 0;
    std::vector<u64> goal_words;                            // goal masks: pos, neg (words each), derived pos, neg
    std::vector<i32> goal_constants;  // the constant goal literals, rows of detail::k_constant_objects + max_arity,
                                      // then the rows of the goal cells (InstanceView::goal_constants)
    u64 goal_constant_count = 0;      // the constant goal literals
    std::vector<u32> literal_ranges;                        // [domain predicates, detail::k_literal_columns]
    u64 num_objects = 0, words = 0, fluent_slots = 0, derived_words = 0, derived_slots = 0;
    u64 fingerprint = 0;
    u64 goal_complete = 1;
    u8 needs = 0;
};

/// The 32 lists of an instance: the four base lists, the extended ones, the fixed ones.
template<class Rows>
auto lists_of(Rows& rows)
{
    std::array<decltype(&rows.cells), 32> lists{&rows.cells, &rows.row_cells, &rows.plain_cells, &rows.plain_row_cells};
    for (usize k = 0; k < rows.extended.size(); ++k)
        lists[4 + k] = &rows.extended[k];
    for (usize k = 0; k < rows.fixed.size(); ++k)
        lists[16 + k] = &rows.fixed[k];
    return lists;
}

/// A goal literal whose truth no state changes: over a static predicate, or over an atom that has no slot.
struct ConstantLiteral
{
    std::vector<i32> objects;
    bool holds;
};

bool before(const std::vector<i32>& a, const std::vector<i32>& b)
{
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
}

/// Narrows the slot range [begin, end) to the slots from the first to the last set bit of `mask` in it ([0, 0) if there
/// is none).
void narrow_to_set_bits(const u64* mask, u32& begin, u32& end)
{
    u32 first = end, last = begin;
    for (u32 w = begin >> 6; begin < end && w <= ((end - 1) >> 6); ++w)
    {
        const u64 bits = detail::range_word(mask, w, begin, end);
        if (!bits)
            continue;
        if (first == end)
            first = w * 64u + detail::lowest_bit64(bits);
        last = w * 64u + static_cast<u32>(std::bit_width(bits));
    }
    if (first == end)
        begin = end = 0;
    else
    {
        begin = first;
        end = last;
    }
}

/// The objects of every slot of `pred` / `padded`, as rows of max_arity entries.
void append_slot_rows(std::vector<i32>& to, std::span<const i32> pred, std::span<const i32> padded, u32 width,
                      std::span<const i32> arity, u32 max_arity)
{
    for (u64 slot = 0; slot < pred.size(); ++slot)
    {
        const u32 logical = static_cast<u32>(arity[static_cast<u32>(pred[slot])]);
        for (u32 k = 0; k < max_arity; ++k)
            to.push_back(k < logical ? padded[slot * width + k] : -1);
    }
}

/// The slot of the atom `objects` among the slots [begin, end) of `padded` (rows of `width` objects, ascending), if any.
std::optional<u32> find_slot(std::span<const i32> padded, u32 width, u32 begin, u32 end, const std::vector<i32>& objects)
{
    const u32 arity = static_cast<u32>(objects.size());
    u32 lo = begin, hi = end;
    while (lo < hi)
    {
        const u32 mid = lo + (hi - lo) / 2;
        const i32* row = padded.data() + static_cast<u64>(mid) * width;
        if (std::lexicographical_compare(row, row + arity, objects.begin(), objects.end()))
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < end && std::equal(objects.begin(), objects.end(), padded.data() + static_cast<u64>(lo) * width))
        return lo;
    return std::nullopt;
}

/// The cells of an instance's numeric slots, one per numeric relation of the schema whose function has slots in the
/// instance, and the objects of every slot as rows of `max_arity` entries into `numeric_args`. The slots of a function
/// are consecutive and ascend in their objects.
void build_numeric_cells(const Task& task, const EncodingSchema& schema, u32 max_arity, std::vector<Cell>& cells,
                         std::vector<i32>& numeric_args)
{
    const plan::Numeric& numeric = task.numeric();
    if (!schema.has_numeric() || numeric.slots == 0)
        return;
    auto broken = [&](const std::string& what)
    { throw std::logic_error("mymyr: encoding: the numeric slots of the task are not in function order: " + what); };
    for (u32 slot = 0; slot < numeric.slots; ++slot)
    {
        const u32 begin = numeric.slot_args_begin[slot], end = numeric.slot_args_begin[slot + 1];
        for (u32 k = 0; k < max_arity; ++k)
            numeric_args.push_back(k < end - begin ? static_cast<i32>(numeric.slot_args[begin + k].v) : -1);
    }
    for (u32 id = schema.first_numeric_relation(); id < schema.num_relations(); ++id)
    {
        const Relation& relation = schema.relation(id);
        const u32 function = static_cast<u32>(relation.function);
        u32 first = numeric.slots, last = numeric.slots;
        for (u32 slot = 0; slot < numeric.slots; ++slot)
            if (numeric.slot_function[slot] == function)
            {
                if (first == numeric.slots)
                    first = slot;
                else if (last != slot)
                    broken(relation.name);
                last = slot + 1;
            }
        if (first == numeric.slots)
            continue;
        for (u32 slot = first + 1; slot < last; ++slot)
        {
            const i32* a = numeric_args.data() + u64{slot - 1} * max_arity;
            const i32* b = numeric_args.data() + u64{slot} * max_arity;
            if (!std::lexicographical_compare(a, a + relation.logical_arity, b, b + relation.logical_arity))
                broken(relation.name);
        }
        cells.push_back(make_cell(id, static_cast<u32>(CellOp::Numeric), first, last, relation));
    }
}

InstanceRows build_instance(const rl::TaskTable& table, u32 index, const std::vector<i32>& state_relation,
                            const GoalRelations& goal_relations, const LayerRelations& layer_relations,
                            const std::vector<Cell>& action_cells, const std::vector<Cell>& step_cells,
                            const EncodingSchema& schema, const GoalNodeCells& goal_nodes, bool previous,
                            const std::vector<u8>& goal_reads, bool reads_layers, u32 max_arity,
                            const HorizonRelations* horizon)
{
    const rl::TaskTable::Instance& instance = table.instance(index);
    const Task& task = *instance.task;
    const rl::ArrayBundle meta = rl::atom_metadata(task);
    const auto atom_pred = ints(meta, "atom_pred");
    const auto atom_padded = ints(meta, "atom_args_padded");
    const auto derived_pred = ints(meta, "derived_pred");
    const auto derived_padded = ints(meta, "derived_args_padded");
    const auto fluent_offsets = ints(meta, "pred_slot_offsets");
    const auto derived_offsets = ints(meta, "derived_pred_slot_offsets");
    const auto static_pred = ints(meta, "static_pred");
    const auto static_padded = ints(meta, "static_args_padded");
    const auto arity = ints(meta, "pred_arity");
    const auto kind = ints(meta, "pred_kind");
    const u32 predicates = static_cast<u32>(arity.size());
    auto width_of = [](std::span<const i32> pred, std::span<const i32> padded)
    { return static_cast<u32>(pred.empty() ? 0 : padded.size() / pred.size()); };
    const u32 fluent_width = width_of(atom_pred, atom_padded);
    const u32 derived_width = width_of(derived_pred, derived_padded);
    const u32 static_width = width_of(static_pred, static_padded);

    InstanceRows out;
    out.num_objects = instance.num_objects;
    out.words = instance.words;
    out.fluent_slots = task.atoms().fluent_slots();
    out.derived_slots = task.atoms().derived_slots();
    out.derived_words = bits::words_for(out.derived_slots);
    out.fingerprint = task.encoding_fingerprint();
    u32 static_rows = 0;
    // the sorted, deduplicated static tuples of predicate `ip`, appended to the instance's static rows: [first, last)
    auto append_static_rows = [&](u32 ip, u32 logical)
    {
        std::vector<std::vector<i32>> rows;
        for (u64 s = 0; s < static_pred.size(); ++s)
            if (static_cast<u32>(static_pred[s]) == ip)
                rows.emplace_back(static_padded.begin() + static_cast<std::ptrdiff_t>(s * static_width),
                                  static_padded.begin() + static_cast<std::ptrdiff_t>(s * static_width + logical));
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        const u32 first = static_rows;
        for (const std::vector<i32>& row : rows)
        {
            for (u32 k = 0; k < max_arity; ++k)
                out.static_args.push_back(k < logical ? row[k] : -1);
            ++static_rows;
        }
        return std::pair{first, static_rows};
    };
    // the static rows of each predicate, appended once: the cells and the literal section share them
    std::vector<std::optional<std::pair<u32, u32>>> static_ranges(predicates);
    auto static_rows_of = [&](u32 ip, u32 logical)
    {
        if (!static_ranges[ip])
            static_ranges[ip] = append_static_rows(ip, logical);
        return *static_ranges[ip];
    };
    // The literal section: where the atoms of every domain predicate are, whatever the options leave out of the cells.
    auto fill_literal_ranges = [&]
    { out.literal_ranges = detail::build_literal_ranges(table, index, meta, static_rows_of); };
    for (u32 ip = 0; ip < predicates && !horizon; ++ip)
    {
        const u32 tp = instance.pred_map[ip];
        if (tp >= table.num_domain_predicates() || state_relation[tp] < 0)
            continue;
        const u32 relation_id = static_cast<u32>(state_relation[tp]);
        const Relation& relation = schema.relation(relation_id);
        const u32 logical = static_cast<u32>(arity[ip]);
        const Lane lane = kind[ip] == rl::k_pred_static ? Lane::Static : kind[ip] == rl::k_pred_fluent ? Lane::Fluent : Lane::Derived;
        const u32 arguments = logical != 0 || schema.options().nullary == Nullary::Auxiliary ? std::max(logical, 1u) : 0u;
        if (relation.lane != lane || relation.logical_arity != logical ||
            relation.arity != arguments + (schema.options().predicate_virtual_nodes ? 1u : 0u))
            throw std::logic_error("mymyr: encoding: the relation " + relation.name + " does not match its predicate");
        Cell cell = make_cell(relation_id, 0, 0, 0, relation);
        if (lane == Lane::Fluent)
        {
            cell.op = static_cast<u32>(CellOp::Fluent);
            cell.a = static_cast<u32>(fluent_offsets[ip]);
            cell.b = static_cast<u32>(fluent_offsets[ip + 1]);
            detail::check_slot_range(atom_pred, atom_padded, fluent_width, cell.a, cell.b, ip, logical, relation.name);
        }
        else if (lane == Lane::Derived)
        {
            cell.op = static_cast<u32>(CellOp::Derived);
            cell.a = static_cast<u32>(derived_offsets[ip]);
            cell.b = static_cast<u32>(derived_offsets[ip + 1]);
            detail::check_slot_range(derived_pred, derived_padded, derived_width, cell.a, cell.b, ip, logical, relation.name);
        }
        else
        {
            cell.op = static_cast<u32>(CellOp::Static);
            std::tie(cell.a, cell.b) = static_rows_of(ip, logical);
            if (schema.shared_statics())
            {
                // the tuples go to the static block of the batch: the cell has no row in a graph
                cell.c = cell.a;
                cell.d = cell.b;
                cell.a = cell.b = 0;
            }
        }
        if (cell.a != cell.b || cell.c != cell.d)
            out.cells.push_back(cell);
    }
    for (const Cell& cell : out.cells)
        if (cell.op == static_cast<u32>(CellOp::Derived))
            out.needs |= k_needs_state;

    // The goal: masks over the slots of the goal's atoms, and the literals whose truth is fixed as constant tuples.
    out.goal_complete = task.encoding_goal_complete() ? 1 : 0;
    const u32 W = static_cast<u32>(out.words), D = static_cast<u32>(out.derived_words);
    out.goal_words.assign(u64{2} * W + u64{2} * D, 0);
    u64* masks[2][2] = {{out.goal_words.data(), out.goal_words.data() + W},
                        {out.goal_words.data() + 2 * u64{W}, out.goal_words.data() + 2 * u64{W} + D}};  // [derived][sign]
    std::map<std::pair<u32, u32>, std::vector<ConstantLiteral>> constants;  // (predicate, sign)
    std::vector<std::vector<std::vector<i32>>> static_atoms;
    auto static_holds = [&](u32 ip, const std::vector<i32>& objects)
    {
        if (static_atoms.empty())
        {
            static_atoms.resize(predicates);
            for (u64 s = 0; s < static_pred.size(); ++s)
            {
                const u32 p = static_cast<u32>(static_pred[s]);
                static_atoms[p].emplace_back(static_padded.begin() + static_cast<std::ptrdiff_t>(s * static_width),
                                            static_padded.begin() + static_cast<std::ptrdiff_t>(s * static_width + arity[p]));
            }
            for (auto& rows : static_atoms)
            {
                std::sort(rows.begin(), rows.end());
                rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            }
        }
        return std::binary_search(static_atoms[ip].begin(), static_atoms[ip].end(), objects);
    };
    const formalism::TaskData& data = task.data();
    for (const formalism::Literal& literal : task.encoding_goal())
    {
        const u32 ip = literal.pred.v;
        // A literal the encoding leaves out (a predicate without a goal relation: nullary and equality predicates can
        // be left out) makes the goal incomplete, unless its truth is fixed (a static predicate).
        if (ip >= predicates || instance.pred_map[ip] >= table.num_domain_predicates())
        {
            out.goal_complete = 0;
            continue;
        }
        const u32 tp = instance.pred_map[ip];
        const u32 sign = literal.positive ? 0 : 1;
        const bool has_goal_relation = horizon ? horizon->goal[u64{tp} * 2 + sign] != 0
                                               : goal_relations.any(tp, sign, 0) || goal_reads[u64{tp} * 2 + sign] != 0;
        if (!has_goal_relation && kind[ip] != rl::k_pred_static)
            out.goal_complete = 0;
        // Without a relation a literal has no tuple. The goal of a definition that reads literals still has it, as a
        // row's own goal does: a literal of fixed truth counts among the constant literals, whose references are their
        // places, and a literal of the goal may be left out of the subgoals (or the other way round) as a repeated one.
        if (!has_goal_relation && !reads_layers)
            continue;
        std::vector<i32> objects;
        for (formalism::Term term : data.terms_of(literal))
            objects.push_back(static_cast<i32>(formalism::term_object(term).v));
        const bool derived = kind[ip] == rl::k_pred_derived;
        bool holds = false, slotted = false;
        if (kind[ip] == rl::k_pred_static)
            holds = static_holds(ip, objects) == literal.positive;
        else
        {
            const auto slot = derived ? find_slot(derived_padded, derived_width, static_cast<u32>(derived_offsets[ip]),
                                                  static_cast<u32>(derived_offsets[ip + 1]), objects)
                                      : find_slot(atom_padded, fluent_width, static_cast<u32>(fluent_offsets[ip]),
                                                  static_cast<u32>(fluent_offsets[ip + 1]), objects);
            if (slot)
            {
                masks[derived ? 1 : 0][sign][*slot >> 6] |= u64{1} << (*slot & 63u);
                slotted = true;
                if (!horizon && derived &&
                    (goal_relations.any(tp, sign, 1) || goal_nodes.at(0).classified))
                    out.needs |= k_needs_instance_goal;
            }
            else
                holds = !literal.positive;  // an atom no state has is false
        }
        if (!slotted)
            constants[{ip, sign}].push_back({std::move(objects), holds});
    }
    for (auto& entry : constants)
    {
        auto& rows = entry.second;
        std::sort(rows.begin(), rows.end(),
                  [](const ConstantLiteral& x, const ConstantLiteral& y) { return before(x.objects, y.objects); });
        rows.erase(std::unique(rows.begin(), rows.end(),
                               [](const ConstantLiteral& x, const ConstantLiteral& y) { return x.objects == y.objects; }),
                   rows.end());
    }
    // the rows of the literals of each (table predicate, sign) in the constant part
    std::map<std::pair<u32, u32>, std::pair<u32, u32>> constant_runs;
    {
        // the constant part as constant literals of layer 0, sorted by table predicate, sign and objects
        std::vector<std::vector<i32>> literals;
        for (const auto& [key, rows] : constants)
            for (const ConstantLiteral& row : rows)
            {
                std::vector<i32> literal{0, static_cast<i32>(instance.pred_map[key.first]), static_cast<i32>(key.second)};
                for (u32 k = 0; k < max_arity; ++k)
                    literal.push_back(k < row.objects.size() ? row.objects[k] : -1);
                literals.push_back(std::move(literal));
            }
        std::sort(literals.begin(), literals.end());
        for (const std::vector<i32>& literal : literals)
        {
            const u32 at = static_cast<u32>(out.goal_constant_count++);
            const std::pair key{static_cast<u32>(literal[detail::k_constant_predicate]),
                                static_cast<u32>(literal[detail::k_constant_negative])};
            constant_runs.try_emplace(key, at, at).first->second.second = at + 1;
            out.goal_constants.insert(out.goal_constants.end(), literal.begin(), literal.end());
        }
    }
    // Gives the goal cell `cell` of level 0 of the instance's lists the rows [c, d) of the constant literals of
    // (ip, sign) of the instance's goal that are in its `classes` (their truth never changes), appended to the
    // instance's goal_constants; returns whether it lists one.
    const u32 constant_width = detail::k_constant_objects + max_arity;
    auto list_constants = [&](Cell& cell, u32 ip, u32 sign, GoalClasses classes)
    {
        cell.c = cell.d = static_cast<u32>(out.goal_constants.size() / constant_width);
        const auto found = constants.find({ip, sign});
        if (found == constants.end())
            return false;
        for (const ConstantLiteral& row : found->second)
        {
            if (((classes >> detail::goal_class(row.holds, false)) & 1u) == 0)
                continue;
            out.goal_constants.insert(out.goal_constants.end(),
                                      {0, static_cast<i32>(instance.pred_map[ip]), static_cast<i32>(sign)});
            for (u32 k = 0; k < max_arity; ++k)
                out.goal_constants.push_back(k < row.objects.size() ? row.objects[k] : -1);
            ++cell.d;
        }
        return cell.c != cell.d;
    };
    if (horizon)
    {
        // The cells of a horizon graph. The instance's own goal narrows the slot range of a goal cell of level 0 to the
        // literals of its mask and adds the cell's constant tuples; the cells of row goals and of the subgoal levels
        // span the predicate's slots.
        // the goal and satisfaction cells of the predicates without slots: of level 0 (row goals) and of the subgoal
        // levels, for the fixed lists
        std::vector<Cell> fixed_goal, fixed_levels;
        // the node cells of the instance's goal, and those of a row's goal and of the subgoal levels over all slots of
        // their predicates (of predicates without slots too); the key of a level, predicate and sign links the goal
        // cells to them
        std::vector<Cell> own_nodes, row_nodes;
        const auto node_key = [&](u32 level, u32 tp, u32 sign)
        { return (level * table.num_domain_predicates() + tp) * 2u + sign + 1u; };
        for (u32 ip = 0; ip < predicates; ++ip)
        {
            const u32 tp = instance.pred_map[ip];
            if (tp >= table.num_domain_predicates())
                continue;
            const bool derived = kind[ip] == rl::k_pred_derived, fixed = kind[ip] == rl::k_pred_static;
            const u32 logical = static_cast<u32>(arity[ip]);
            for (u32 level = 0; level <= schema.options().max_goal_level; ++level)
                for (u32 sign = 0; sign < 2 && goal_nodes.at(level).listed; ++sign)
                {
                    const LevelNodes& nodes = goal_nodes.at(level);
                    Cell cell;
                    cell.relation = nodes.codes;
                    cell.op = detail::goal_op_of(derived, sign == 1, nodes.classes, level);
                    cell.a = fixed ? 0u : static_cast<u32>(derived ? derived_offsets[ip] : fluent_offsets[ip]);
                    cell.b = fixed ? 0u : static_cast<u32>(derived ? derived_offsets[ip + 1] : fluent_offsets[ip + 1]);
                    cell.arity = 0;
                    cell.logical_arity = static_cast<u16>(logical);
                    cell.node = node_key(level, tp, sign);
                    cell.c = tp;
                    row_nodes.push_back(cell);
                    if (derived && cell.a != cell.b && nodes.classified)
                        out.needs |= k_needs_state;
                    if (level == 0)
                    {
                        if (cell.a != cell.b)
                            narrow_to_set_bits(masks[derived ? 1 : 0][sign], cell.a, cell.b);
                        const auto run = constant_runs.find({tp, sign});
                        std::tie(cell.c, cell.d) = run == constant_runs.end() ? std::pair{0u, 0u} : run->second;
                    }
                    own_nodes.push_back(cell);
                }
            const Lane lane = fixed ? Lane::Static : derived ? Lane::Derived : Lane::Fluent;
            const u32 slot_begin = static_cast<u32>(derived ? derived_offsets[ip] : fluent_offsets[ip]);
            const u32 slot_end = static_cast<u32>(derived ? derived_offsets[ip + 1] : fluent_offsets[ip + 1]);
            for (const HorizonRelation& d : horizon->by_predicate[tp])
            {
                const Relation& relation = schema.relation(d.relation);
                if ((d.kind == detail::HorizonKind::Facts || d.kind == detail::HorizonKind::Delta) && d.lane != lane)
                    throw std::logic_error("mymyr: encoding: the relation " + relation.name + " does not match its predicate");
                if (relation.logical_arity != logical)
                    throw std::logic_error("mymyr: encoding: the relation " + relation.name + " does not match its predicate");
                Cell cell = make_cell(d.relation, 0, 0, 0, relation);
                const u32 sign = d.negative ? 1 : 0;
                switch (d.kind)
                {
                case detail::HorizonKind::Facts:
                    if (fixed)
                    {
                        std::tie(cell.a, cell.b) = static_rows_of(ip, logical);
                        cell.op = detail::horizon_op(d.kind, d.scope, d.lead, false, static_cast<u32>(CellOp::Static));
                    }
                    else
                    {
                        cell.a = slot_begin;
                        cell.b = slot_end;
                        cell.op = detail::horizon_op(d.kind, d.scope, d.lead, false,
                                                     static_cast<u32>(derived ? CellOp::Derived : CellOp::Fluent));
                        if (derived)
                            out.needs |= k_needs_state;
                    }
                    break;
                case detail::HorizonKind::Delta:
                    cell.a = slot_begin;
                    cell.b = slot_end;
                    cell.op = detail::horizon_op(d.kind, d.scope, d.lead, d.minus,
                                                 static_cast<u32>(derived ? CellOp::Derived : CellOp::Fluent));
                    if (derived && cell.a != cell.b)
                        out.needs |= k_needs_state;
                    break;
                default:
                {
                    // Goal, Sat, Added
                    if (!fixed)
                    {
                        cell.a = slot_begin;
                        cell.b = slot_end;
                    }
                    cell.c = tp;
                    cell.op = detail::horizon_op(d.kind, d.scope, d.lead, d.minus,
                                                 detail::goal_op(derived, d.negative, d.mode, d.level));
                    cell.node = d.node ? node_key(d.level, tp, sign) : 0u;
                    if (derived && cell.a != cell.b && d.kind != detail::HorizonKind::Goal)
                        out.needs |= k_needs_state;
                    break;
                }
                }
                const bool goal_cell = d.kind == detail::HorizonKind::Goal || d.kind == detail::HorizonKind::Sat ||
                                       d.kind == detail::HorizonKind::Added;
                if (!goal_cell)
                {
                    if (cell.a != cell.b)
                    {
                        out.cells.push_back(cell);
                        out.row_cells.push_back(cell);
                    }
                    continue;
                }
                // a constant literal holds or fails at every node: an added-satisfaction cell never lists one
                const bool constant_part = d.kind != detail::HorizonKind::Added;
                const GoalClasses classes = d.mode == detail::GoalMode::Satisfied     ? k_satisfied_goals
                                            : d.mode == detail::GoalMode::Unsatisfied ? k_unsatisfied_goals
                                                                                      : k_all_goals;
                if (cell.a != cell.b)
                {
                    out.row_cells.push_back(cell);
                    if (d.level == 0)
                        narrow_to_set_bits(masks[derived ? 1 : 0][sign], cell.a, cell.b);
                }
                else if (constant_part)
                    (d.level == 0 ? fixed_goal : fixed_levels).push_back(cell);
                bool listed = false;
                if (d.level == 0)
                {
                    listed = constant_part && list_constants(cell, ip, sign, classes);
                    if (!constant_part)
                        cell.c = cell.d = 0;
                }
                if (cell.a == cell.b && !listed)
                    continue;  // the instance's goal has no tuple here
                out.cells.push_back(cell);
            }
        }
        for (std::vector<Cell>* list : {&out.cells, &out.row_cells})
        {
            list->insert(list->end(), horizon->edge_cells.begin(), horizon->edge_cells.end());
            std::sort(list->begin(), list->end(), [](const Cell& x, const Cell& y) { return x.relation < y.relation; });
        }
        // the rows of a horizon graph are all of one kind: the other lists are the two lists again
        out.plain_cells = out.cells;
        out.plain_row_cells = out.row_cells;
        {
            const std::array<const std::vector<Cell>*, 4> bases = {&out.cells, &out.row_cells, &out.plain_cells,
                                                                   &out.plain_row_cells};
            for (usize k = 0; k < out.extended.size(); ++k)
                out.extended[k] = *bases[k % 4];
            for (usize k = 0; k < out.fixed.size(); ++k)
            {
                std::vector<Cell>& list = out.fixed[k];
                list = *bases[k % 4];
                if (k % 2 == 1)
                    list.insert(list.end(), fixed_goal.begin(), fixed_goal.end());
                list.insert(list.end(), fixed_levels.begin(), fixed_levels.end());
                std::sort(list.begin(), list.end(), [](const Cell& x, const Cell& y) { return x.relation < y.relation; });
            }
        }
        if (schema.has_goal_nodes())
        {
            const auto lists = lists_of(out);
            for (usize k = 0; k < lists.size(); ++k)
                out.nodes[k] = link_horizon_nodes(*lists[k], k % 2 == 1 ? row_nodes : own_nodes);
        }
        append_slot_rows(out.slot_args, atom_pred, atom_padded, fluent_width, arity, max_arity);
        append_slot_rows(out.derived_args, derived_pred, derived_padded, derived_width, arity, max_arity);
        fill_literal_ranges();
        return out;
    }
    out.row_cells = out.cells;
    // The goal cells of a level and the node cells of their literals share a key in Cell::node until link_nodes.
    const auto node_key = [&](u32 level, u32 tp, u32 sign)
    { return (level * table.num_domain_predicates() + tp) * 2u + sign + 1u; };
    // The cell of the goal relation `id` of a level: the literals of (tp, sign) of `part`, in the slots [a, b).
    const auto goal_cell = [&](u32 id, bool node, u32 level, u32 tp, u32 sign, u32 part, bool derived, u32 a, u32 b)
    {
        const LevelNodes& nodes = goal_nodes.at(level);
        const bool own = node && !nodes.listed;
        const GoalClasses classes = goal_classes(static_cast<GoalDerivation>(part));
        const u32 op = own ? detail::goal_op(derived, sign == 1, detail::GoalMode::PlainNode, level)
                           : detail::goal_op_of(derived, sign == 1, classes, level);
        Cell cell = make_cell(id, op, a, b, schema.relation(id),
                              own ? nodes.own : node ? node_key(level, tp, sign) : 0u);
        cell.c = tp;
        return cell;
    };
    // The node cell of the literals of (tp, sign) of a level, over the slots [a, b).
    const auto node_cell = [&](u32 level, u32 tp, u32 sign, bool derived, u32 a, u32 b)
    {
        const LevelNodes& nodes = goal_nodes.at(level);
        Cell cell;
        cell.relation = nodes.codes;
        cell.op = detail::goal_op_of(derived, sign == 1, nodes.classes, level);
        cell.a = a;
        cell.b = b;
        cell.arity = 0;
        cell.logical_arity = static_cast<u16>(table.predicate_arities()[tp]);
        cell.node = node_key(level, tp, sign);
        cell.c = tp;
        return cell;
    };
    // The node cells of the lists: of the instance's goal, of a row's goal, of the subgoal levels, and of the
    // predicates without slots in a row's goal and in the subgoal levels.
    std::vector<Cell> own_nodes, row_nodes, layer_nodes, fixed_goal_nodes, fixed_level_nodes;
    std::vector<Cell> fixed_goal;  // the goal cells of the predicates without slots, for the fixed lists of row goals
    for (u32 ip = 0; ip < predicates; ++ip)
    {
        const u32 tp = instance.pred_map[ip];
        if (tp >= table.num_domain_predicates())
            continue;
        const bool derived = kind[ip] == rl::k_pred_derived, fixed = kind[ip] == rl::k_pred_static;
        const u32 a = fixed ? 0 : static_cast<u32>(derived ? derived_offsets[ip] : fluent_offsets[ip]);
        const u32 b = fixed ? 0 : static_cast<u32>(derived ? derived_offsets[ip + 1] : fluent_offsets[ip + 1]);
        for (u32 sign = 0; sign < 2; ++sign)
        {
            const auto run = constant_runs.find({tp, sign});
            bool any = false;
            for (u32 part = 0; part < k_num_goal_parts; ++part)
            {
                const i32 id = goal_relations.at(tp, sign, part);
                if (id < 0)
                    continue;
                any = true;
                const bool node = goal_relations.node[static_cast<u32>(id)] != 0;
                Cell cell = goal_cell(static_cast<u32>(id), node, 0, tp, sign, part, derived, a, b);
                if (a != b)
                {
                    // the goals of a row have masks over the predicate's whole slot range
                    out.row_cells.push_back(cell);
                    if (derived && part > 0)
                        out.needs |= k_needs_row_goal;
                    narrow_to_set_bits(masks[derived ? 1 : 0][sign], cell.a, cell.b);
                }
                else
                    fixed_goal.push_back(cell);
                if (!list_constants(cell, ip, sign, goal_classes(static_cast<GoalDerivation>(part))) &&
                    cell.a == cell.b)
                    continue;  // the instance's goal has no tuple here
                out.cells.push_back(cell);
            }
            if (!any || !goal_nodes.at(0).listed)
                continue;
            Cell nodes = node_cell(0, tp, sign, derived, a, b);
            (a != b ? row_nodes : fixed_goal_nodes).push_back(nodes);
            if (a != b)
            {
                if (derived && goal_nodes.at(0).classified)
                    out.needs |= k_needs_row_goal;
                narrow_to_set_bits(masks[derived ? 1 : 0][sign], nodes.a, nodes.b);
            }
            std::tie(nodes.c, nodes.d) = run == constant_runs.end() ? std::pair{0u, 0u} : run->second;
            if (nodes.a != nodes.b || nodes.c != nodes.d)
                own_nodes.push_back(nodes);
        }
    }
    build_numeric_cells(task, schema, max_arity, out.numeric_cells, out.numeric_args);
    out.numeric_tuples = out.numeric_args.size() / max_arity;
    for (std::vector<Cell>* list : {&out.cells, &out.row_cells})
    {
        list->insert(list->end(), action_cells.begin(), action_cells.end());
        list->insert(list->end(), out.numeric_cells.begin(), out.numeric_cells.end());
        std::sort(list->begin(), list->end(), [](const Cell& x, const Cell& y) { return x.relation < y.relation; });
    }
    for (const auto& [list, plain] :
         {std::pair{&out.cells, &out.plain_cells}, std::pair{&out.row_cells, &out.plain_row_cells}})
        std::ranges::copy_if(*list, std::back_inserter(*plain),
                             [](const Cell& c) { return !detail::is_action_op(c.op); });
    // The cells of subgoal layers and history steps: one per relation of a predicate that has slots, over all of its
    // slots, and the cells of the history actions and of the steps' order (`step_cells`, the same in every instance);
    // they come from the rows, so every graph that has such rows uses them whichever goal it has.
    // The fixed lists also have the cells of the subgoal levels of the predicates without slots (fixed_levels).
    std::vector<Cell> layer_cells, history_cells(step_cells), fixed_levels;
    for (u32 ip = 0; ip < predicates; ++ip)
    {
        const u32 tp = instance.pred_map[ip];
        if (tp >= table.num_domain_predicates())
            continue;
        const bool derived = kind[ip] == rl::k_pred_derived;
        const bool slotted = kind[ip] != rl::k_pred_static;
        const u32 a = slotted ? static_cast<u32>(derived ? derived_offsets[ip] : fluent_offsets[ip]) : 0;
        const u32 b = slotted ? static_cast<u32>(derived ? derived_offsets[ip + 1] : fluent_offsets[ip + 1]) : 0;
        for (u32 level = 1; level <= schema.options().max_goal_level; ++level)
            for (u32 sign = 0; sign < 2; ++sign)
            {
                bool any = false;
                for (u32 part = 0; part < k_num_goal_parts; ++part)
                {
                    const i32 id = layer_relations.subgoal_at(level, tp, sign, part);
                    if (id < 0)
                        continue;
                    any = true;
                    const bool node = layer_relations.node[static_cast<u32>(id)] != 0;
                    (a == b ? fixed_levels : layer_cells)
                        .push_back(goal_cell(static_cast<u32>(id), node, level, tp, sign, part, derived, a, b));
                    if (derived && a != b && part > 0)
                        out.needs |= k_needs_row_goal;
                }
                if (!any || !goal_nodes.at(level).listed)
                    continue;
                (a == b ? fixed_level_nodes : layer_nodes).push_back(node_cell(level, tp, sign, derived, a, b));
                if (derived && a != b && goal_nodes.at(level).classified)
                    out.needs |= k_needs_row_goal;
            }
        if (schema.options().history && a != b)
            for (u32 sign = 0; sign < 2; ++sign)
            {
                const i32 id = layer_relations.history_at(tp, sign);
                if (id < 0)
                    continue;
                const Relation& relation = schema.relation(static_cast<u32>(id));
                history_cells.push_back(make_cell(static_cast<u32>(id), detail::history_op(derived, sign == 1), a, b,
                                                  relation, layer_relations.node[static_cast<u32>(id)]));
            }
    }
    {
        const std::array<const std::vector<Cell>*, 4> bases = {&out.cells, &out.row_cells, &out.plain_cells,
                                                               &out.plain_row_cells};
        for (u32 extension = 1; extension <= 3; ++extension)
            for (u32 k = 0; k < 4; ++k)
            {
                std::vector<Cell>& list = out.extended[(extension - 1) * 4 + k];
                list = *bases[k];
                if (extension & 1u)
                    list.insert(list.end(), layer_cells.begin(), layer_cells.end());
                if (extension & 2u)
                    list.insert(list.end(), history_cells.begin(), history_cells.end());
                std::sort(list.begin(), list.end(),
                          [](const Cell& x, const Cell& y) { return x.relation < y.relation; });
            }
        for (u32 extension = 0; extension <= 3; ++extension)
            for (u32 k = 0; k < 4; ++k)
            {
                std::vector<Cell>& list = out.fixed[extension * 4 + k];
                list = extension == 0 ? *bases[k] : out.extended[(extension - 1) * 4 + k];
                if (k % 2 == 1)
                    list.insert(list.end(), fixed_goal.begin(), fixed_goal.end());
                if (extension & 1u)
                    list.insert(list.end(), fixed_levels.begin(), fixed_levels.end());
                std::sort(list.begin(), list.end(),
                          [](const Cell& x, const Cell& y) { return x.relation < y.relation; });
            }
    }
    if (schema.has_goal_nodes())
    {
        // the node cells of each list: those of its goal cells
        const auto lists = lists_of(out);
        for (usize k = 0; k < lists.size(); ++k)
        {
            const bool with_fixed = k >= 16, row_goals = k % 2 == 1;
            const bool subgoals = ((k < 4 ? 0 : with_fixed ? (k - 16) / 4 : (k - 4) / 4 + 1) & 1u) != 0;
            std::vector<Cell> nodes = row_goals ? row_nodes : own_nodes;
            const auto append = [&nodes](const std::vector<Cell>& more)
            { nodes.insert(nodes.end(), more.begin(), more.end()); };
            if (subgoals)
                append(layer_nodes);
            if (with_fixed && row_goals)
                append(fixed_goal_nodes);
            if (with_fixed && subgoals)
                append(fixed_level_nodes);
            out.nodes[k] = link_nodes(*lists[k], nodes, previous);
        }
    }
    append_slot_rows(out.slot_args, atom_pred, atom_padded, fluent_width, arity, max_arity);
    append_slot_rows(out.derived_args, derived_pred, derived_padded, derived_width, arity, max_arity);
    fill_literal_ranges();
    return out;
}
/// The custom cells of one instance of a custom schema, and the traversals of its native lists merged with them.
struct CustomRows
{
    std::vector<detail::CustomCell> cells;  // ascending relation id
    std::vector<u32> traversal;            // the distinct traversals, one after the other
    std::array<std::pair<u32, u32>, detail::k_traversal_lists> lists{};  // (offset into traversal, count)
    bool needs_derived = false;
    bool needs_previous_derived = false;
};

/// The derived words that expression `e` reads, if the instance has slots of its predicate.
void add_needs(CustomRows& out, const detail::MaskExpression& e)
{
    if ((e.flags & detail::k_mask_derived) == 0)
        return;
    for (u32 k = 0; k < e.num_terms; ++k)
    {
        const auto source = static_cast<detail::MaskSource>(e.terms[k] & 7u);
        out.needs_derived = out.needs_derived || source == detail::MaskSource::State;
        out.needs_previous_derived = out.needs_previous_derived || source == detail::MaskSource::Previous;
    }
}

PredicateKind custom_kind(const detail::MaskExpression& e)
{
    return (e.flags & detail::k_mask_static) != 0    ? PredicateKind::Static
           : (e.flags & detail::k_mask_derived) != 0 ? PredicateKind::Derived
                                                     : PredicateKind::Fluent;
}

/// The kind of an input as the executors tell them apart (detail::k_input_*).
u32 input_kind(const SpecProgram::Input& input)
{
    return input.kind == InputKind::StateWords ? detail::k_input_words
           : input.list_arity() != 0           ? detail::k_input_rows
                                               : detail::k_input_sequence;
}

/// The columns of the inputs of `program` for the executors (detail::LinkColumn), input after input; `nodes`: its
/// cells.
std::vector<detail::LinkColumn> link_columns(const SpecProgram& program, const BoundNodes& nodes)
{
    static_assert(static_cast<u32>(FieldType::Objects) == detail::k_column_objects &&
                  static_cast<u32>(FieldType::Ref) == detail::k_column_ref &&
                  static_cast<u32>(RefTarget::Nodes) == detail::k_ref_nodes);
    std::vector<detail::LinkColumn> out;
    for (const SpecProgram::Input& input : program.inputs)
        for (const SpecProgram::Field& field : input.fields)
        {
            detail::LinkColumn column{static_cast<u32>(field.type), 0u, 0u, 0u, 0u, field.arity};
            if (field.type == FieldType::Ref)
            {
                column.flags = static_cast<u32>(field.target) | (field.optional ? detail::k_ref_optional : 0u);
                column.to = field.to;
                column.of = field.from;
            }
            if (field.type == FieldType::Ref && field.target == RefTarget::Nodes)
            {
                column.of = 0;
                for (u32 k = 0; k < nodes.cells.size(); ++k)
                {
                    const detail::NodeCell& cell = nodes.cells[k];
                    const auto block = static_cast<detail::NodeBlock>(cell.block);
                    if (field.preset ? cell.collection != detail::k_no_node_input ||
                                           block != (*field.preset == NodeKind::Goal ? detail::NodeBlock::Goal
                                                                                     : detail::NodeBlock::Subgoal)
                                     : cell.collection != field.to)
                        continue;
                    if (column.of++ == 0)
                        column.to = k;
                    if (cell.kind == static_cast<u32>(detail::NodeCellKind::Facts) &&
                        detail::literal_level(nodes.expressions[nodes.parts[cell.first_part].expression]) >= 0)
                        column.literals = 1;
                }
                // the nodes of a goal are those of literals also in a domain where none has one
                if (field.preset)
                    column.literals = 1;
            }
            out.push_back(column);
        }
    return out;
}

/// The tables of the expressions and node cells of `nodes` (detail::node_tables). `links`: with what the executor of
/// row links reads, the families of the action schemas `schemas`, the named nodes and the columns of the inputs.
std::vector<u32> node_words(const SpecProgram& program, const BoundNodes& nodes, const rl::TaskTable& table, bool links)
{
    std::vector<u32> words(detail::k_node_header, 0);
    const auto append = [&words]<class T>(const std::vector<T>& rows)
    {
        const u32 at = static_cast<u32>(words.size());
        words.resize(at + rows.size() * (sizeof(T) / sizeof(u32)));
        if (!rows.empty())
            std::memcpy(words.data() + at, rows.data(), rows.size() * sizeof(T));
        return at;
    };
    append(nodes.expressions);
    const u32 at[] = {append(nodes.cells), append(nodes.parts), append(nodes.targets), append(nodes.schemas)};
    words[detail::k_node_num_expressions] = static_cast<u32>(nodes.expressions.size());
    words[detail::k_node_num_cells] = static_cast<u32>(nodes.cells.size());
    words[detail::k_node_cells_at] = at[0];
    words[detail::k_node_parts_at] = at[1];
    words[detail::k_node_targets_at] = at[2];
    words[detail::k_node_schemas_at] = at[3];
    if (!links)
        return words;
    std::vector<u32> families(table.num_actions());
    for (u32 s = 0; s < families.size(); ++s)
    {
        families[s] = s;
        for (u32 t = 0; t < s && families[s] == s; ++t)
            if (table.schema_arities()[t] == table.schema_arities()[s] &&
                table.schema_names()[t] == table.schema_names()[s])
                families[s] = t;
    }
    words[detail::k_node_families_at] = append(families);
    // where the names and each input's columns are, relative to the table
    const u32 start = append(std::vector<u32>(program.inputs.size() + 1, 0));
    words[detail::k_node_links_at] = start;
    words[start] = append(nodes.links) - start;
    u32 next = append(link_columns(program, nodes)) - start;
    for (usize k = 0; k < program.inputs.size(); ++k)
    {
        words[start + 1 + k] = next;
        next += static_cast<u32>(program.inputs[k].fields.size() * (sizeof(detail::LinkColumn) / sizeof(u32)));
    }
    return words;
}

/// The word source of a facts operator in instance-independent form (detail::k_words_*).
u32 word_source(const SpecProgram::Operator& op, const ResolvedFacts& resolved)
{
    if (op.op == SpecOp::InputFacts)
        return detail::k_words_input + op.input;
    return resolved.kind == PredicateKind::Derived ? detail::k_words_derived : detail::k_words_fluent;
}

/// The relations a context executes as custom cells: per public relation id its CustomRelation (null for a native
/// one), the program, and the resolution of its facts operators (a custom schema's; null for a preset's history).
struct Executed
{
    const SpecProgram* program = nullptr;
    const EncodingSchema* resolver = nullptr;
    std::vector<const CustomRelation*> relations;
    std::vector<u32> projection_of;   // per relation: its first row of the slot table
    std::vector<u32> schemas_of;      // per relation: its first entry of the schema table (ItemActions, Actions)
    std::vector<u32> schema_arities;  // per action schema of the table
};

/// The custom cells of instance `rows` (its literal section filled) under `executed` (bound to the table's own domain:
/// its predicate ids are the table's), and its traversals.
CustomRows build_custom(const Executed& executed, const InstanceRows& rows,
                        const std::array<const std::vector<Cell>*, 32>& lists)
{
    using detail::CustomOp;
    const SpecProgram& program = *executed.program;
    CustomRows out;
    for (u32 id = 0; id < executed.relations.size(); ++id)
    {
        const CustomRelation* custom = executed.relations[id];
        if (!custom)
            continue;
        const SpecProgram::Operator& op = program.operators[custom->producer];
        detail::CustomCell cell{id, 0, 0, 0, 0, 0, executed.projection_of[id], static_cast<u32>(custom->slots.size())};
        const auto predicate_range = [&](i32 predicate, PredicateKind kind) -> std::pair<u32, u32>
        {
            const u32* columns = rows.literal_ranges.data() + (u64{static_cast<u32>(predicate)}) * detail::k_literal_columns;
            if (columns[detail::k_literal_predicate_kind] == detail::k_literal_absent_predicate)
                return {0, 0};
            if (kind == PredicateKind::Static)
                return {columns[detail::k_literal_static_begin], columns[detail::k_literal_static_end]};
            if (kind == PredicateKind::Derived)
                return {columns[detail::k_literal_derived_begin], columns[detail::k_literal_derived_end]};
            return {columns[detail::k_literal_fluent_begin], columns[detail::k_literal_fluent_end]};
        };
        // the predicate and kind of facts operator `index`: a family member's are its relation's own, and every
        // operand of its difference or intersection reads that predicate
        const auto resolution = [&](u32 index) -> ResolvedFacts
        {
            if (op.family != SpecProgram::k_none)
                return {custom->predicate, custom->kind};
            return executed.resolver->resolved_operators()[index];
        };
        if (custom->expression != ~u32{0})
        {
            // an instance without an atom of the predicate can have goal literals of it
            std::tie(cell.a, cell.b) = predicate_range(static_cast<i32>(
                                                           executed.resolver->nodes().expressions[custom->expression].predicate),
                                                       custom_kind(executed.resolver->nodes().expressions[custom->expression]));
            cell.op = static_cast<u32>(CustomOp::Expression);
            cell.operand = custom->expression;
            out.cells.push_back(cell);
            continue;
        }
        switch (op.op)
        {
        case SpecOp::ItemLiterals:
            // the literals of a static predicate have no slot: no mask holds them
            if (custom->kind == PredicateKind::Static)
                continue;
            std::tie(cell.a, cell.b) = predicate_range(custom->predicate, custom->kind);
            if (cell.a == cell.b)
                continue;
            cell.op = static_cast<u32>(CustomOp::ItemLiterals);
            cell.operand = op.input;
            cell.operand2 = (op.sign < 0 ? detail::k_item_mask_negative : 0u) |
                            (custom->kind == PredicateKind::Derived ? detail::k_item_mask_derived : 0u);
            break;
        case SpecOp::Expression: break;  // above
        case SpecOp::Actions:
            cell.op = static_cast<u32>(CustomOp::Actions);
            cell.operand = executed.schema_arities[custom->schemas.front()];
            cell.a = executed.schemas_of[id];
            cell.b = cell.a + static_cast<u32>(custom->schemas.size());
            break;
        case SpecOp::ItemActions:
            cell.op = static_cast<u32>(CustomOp::ItemActions);
            cell.operand = op.input;
            cell.operand2 = op.from;
            cell.a = executed.schemas_of[id];
            cell.b = cell.a + static_cast<u32>(custom->schemas.size());
            break;
        case SpecOp::DistinctActions:
        {
            const SpecProgram::Operator& of = program.operators[op.a];
            cell.op = static_cast<u32>(CustomOp::DistinctActions);
            cell.operand = of.input;
            cell.operand2 = of.from | op.field << detail::k_view_start_bits;
            cell.a = executed.schemas_of[id];
            cell.b = cell.a + static_cast<u32>(custom->schemas.size());
            break;
        }
        case SpecOp::Distinct:
        case SpecOp::Siblings:
        case SpecOp::Cousins:
        {
            const SpecProgram::Operator& of = op.op == SpecOp::Distinct ? op : program.operators[op.a];
            cell.op = static_cast<u32>(op.op == SpecOp::Distinct   ? CustomOp::Distinct
                                       : op.op == SpecOp::Siblings ? CustomOp::Siblings
                                                                   : CustomOp::Cousins);
            cell.operand = of.input;
            cell.operand2 = of.from;
            cell.a = of.left;
            cell.b = of.right;
            break;
        }
        case SpecOp::StateFacts:
        case SpecOp::InputFacts:
        case SpecOp::Difference:
        case SpecOp::Intersection:
        {
            const bool binary = op.op == SpecOp::Difference || op.op == SpecOp::Intersection;
            const ResolvedFacts first = resolution(binary ? op.a : custom->producer);
            const ResolvedFacts resolved = resolution(custom->producer);
            std::tie(cell.a, cell.b) = predicate_range(first.predicate, first.kind);
            if (cell.a == cell.b)
                continue;  // the instance has no slot (static row) of the predicate: the relation is empty in it
            if (op.op == SpecOp::StateFacts)
                cell.op = static_cast<u32>(resolved.kind == PredicateKind::Static    ? CustomOp::StaticFacts
                                           : resolved.kind == PredicateKind::Derived ? CustomOp::DerivedFacts
                                                                                     : CustomOp::FluentFacts);
            else if (op.op == SpecOp::InputFacts)
                cell.op = static_cast<u32>(CustomOp::InputFacts);
            else
                cell.op = static_cast<u32>(op.op == SpecOp::Difference ? CustomOp::Difference : CustomOp::Intersection);
            if (!binary)
                cell.operand = word_source(op, resolved);
            else
            {
                cell.operand = word_source(program.operators[op.a], resolution(op.a));
                cell.operand2 = word_source(program.operators[op.b], resolution(op.b));
            }
            out.needs_derived = out.needs_derived || cell.operand == detail::k_words_derived ||
                                (binary && cell.operand2 == detail::k_words_derived);
            break;
        }
        case SpecOp::Rows:
            cell.op = static_cast<u32>(CustomOp::Rows);
            cell.operand = op.input;
            break;
        case SpecOp::Items:
            cell.op = static_cast<u32>(CustomOp::Items);
            cell.operand = op.input;
            cell.operand2 = op.from;
            break;
        case SpecOp::Pairs:
            cell.op = static_cast<u32>(CustomOp::Pairs);
            cell.operand = op.input;
            cell.operand2 = op.from;
            cell.a = op.left;
            cell.b = op.right;
            break;
        }
        out.cells.push_back(cell);
    }
    if (executed.resolver)
        for (const detail::MaskExpression& e : executed.resolver->nodes().expressions)
        {
            const u32* columns = rows.literal_ranges.data() + u64{e.predicate} * detail::k_literal_columns;
            if (columns[detail::k_literal_derived_begin] != columns[detail::k_literal_derived_end])
                add_needs(out, e);
        }
    // one traversal per native list: the list's cells and the custom cells, merged by relation id
    std::vector<std::vector<u32>> distinct;
    for (u32 k = 0; k < detail::k_traversal_lists; ++k)
    {
        const std::vector<Cell>& native = *lists[k];
        std::vector<u32> merged;
        merged.reserve(native.size() + out.cells.size());
        u32 n = 0, c = 0;
        while (n < native.size() || c < out.cells.size())
        {
            if (c == out.cells.size() || (n < native.size() && native[n].relation < out.cells[c].relation))
                merged.push_back(n++);
            else
                merged.push_back(detail::k_custom_ref | c++);
        }
        usize same = 0;
        while (same < distinct.size() && distinct[same] != merged)
            ++same;
        if (same == distinct.size())
            distinct.push_back(std::move(merged));
        u32 offset = 0;
        for (usize d = 0; d < same; ++d)
            offset += static_cast<u32>(distinct[d].size());
        out.lists[k] = {offset, static_cast<u32>(distinct[same].size())};
    }
    for (const std::vector<u32>& traversal : distinct)
        out.traversal.insert(out.traversal.end(), traversal.begin(), traversal.end());
    return out;
}

}  // namespace

std::shared_ptr<const EncodingContext> EncodingContext::create(rl::TaskTablePtr table,
                                                              std::shared_ptr<const EncodingSchema> schema)
{
    return build(std::move(table), std::move(schema), false);
}

std::shared_ptr<const EncodingContext> EncodingContext::for_device(const std::shared_ptr<const EncodingContext>& context)
{
    if (!context)
        throw std::invalid_argument("mymyr: encoding: a device context needs a host context");
    if (!context->m_declarable || context->m_declares_history)
        return context;
    std::call_once(context->m_device_once,
                   [&] { context->m_device = build(context->m_table, context->m_schema, true); });
    return context->m_device;
}

std::shared_ptr<const EncodingContext> EncodingContext::build(rl::TaskTablePtr table,
                                                             std::shared_ptr<const EncodingSchema> schema,
                                                             bool declare)
{
    if (!table || !schema)
        throw std::invalid_argument("mymyr: encoding: a context needs a table and a schema");
    // The schema of the table's own domain. Relation ids follow the sorted names, so they agree with the passed schema
    // when the fingerprints are equal, but a relation's predicate id follows the table's declaration order, which the
    // fingerprint ignores: predicates are mapped to relations through this schema only. A custom schema is rebound to
    // the table's domain (`bound`, its resolution of the definition's predicates is the table's) and its native cells
    // are those of its preset's schema (`own`), whose relation ids are mapped to the custom schema's.
    std::shared_ptr<const EncodingSchema> own, bound;
    if (schema->custom())
    {
        const DomainSignature domain = DomainSignature::of(*table);
        bound = schema->rebind(domain);
        if (bound->fingerprint() != schema->fingerprint())
            throw std::invalid_argument("mymyr: encoding: the schema is not the schema of the table's domain");
        own = schema->has_preset() ? EncodingSchema::create(domain, schema->options())
                                   : EncodingSchema::empty(domain, schema->physical());
    }
    else
    {
        own = EncodingSchema::create(*table, schema->options());
        if (own->fingerprint() != schema->fingerprint())
            throw std::invalid_argument("mymyr: encoding: the schema is not the schema of the table's domain");
    }
    // The relation of each domain predicate's state atoms.
    std::vector<i32> state_relation(table->num_domain_predicates(), -1);
    // The rows of the object arrays are as wide as the widest domain predicate (or numeric function): a state or goal
    // cell reads a row of its predicate's arity, and the literal section resolves the atoms of every domain predicate,
    // whether the schema has relations of it or not. (An action relation reads the expansion's bindings and no row.)
    u32 max_arity = 1;
    for (u32 tp = 0; tp < table->num_domain_predicates(); ++tp)
        max_arity = std::max(max_arity, table->predicate_arities()[tp]);
    for (u32 id = 0; id < own->num_relations(); ++id)
    {
        const Relation& relation = own->relation(id);
        if (relation.lane == Lane::Numeric)
            max_arity = std::max(max_arity, relation.logical_arity);
        if (!is_state_relation(relation))
            continue;
        state_relation.at(static_cast<u32>(relation.predicate)) = static_cast<i32>(id);
        max_arity = std::max(max_arity, relation.logical_arity);
    }
    for (u32 id = 0; id < own->num_relations(); ++id)
        if (own->relation(id).arity > detail::k_max_cell_arity)
            throw std::invalid_argument("mymyr: encoding: the relation " + own->relation(id).name + " has " +
                                        std::to_string(own->relation(id).arity) + " slots, more than the " +
                                        std::to_string(detail::k_max_cell_arity) + " of an encoded relation");
    // The subgoal and history relations: cells over a predicate's slots read rows of the predicate's arity too.
    LayerRelations layer_relations;
    layer_relations.subgoal.assign(u64{3} * table->num_domain_predicates() * 2 * k_num_goal_parts, -1);
    layer_relations.history.assign(u64{table->num_domain_predicates()} * 2, -1);
    layer_relations.node.assign(own->num_relations(), 0);
    const FlatOptions& options = own->options();
    const u8 history_node = static_cast<u8>(names_target(options, NodeKind::History) ? detail::k_own_target
                                                                                     : detail::k_own_node);
    for (u32 id = 0; id < own->num_relations(); ++id)
    {
        const Relation& relation = own->relation(id);
        const u32 sign = relation.sign > 0 ? 0 : 1;
        if (relation.lane == Lane::History)
        {
            // the relations of the history actions and of the steps' order have no predicate (their cells follow)
            if (!options.history || relation.predicate < 0)
                continue;
            max_arity = std::max(max_arity, relation.logical_arity);
            layer_relations.history[u64{static_cast<u32>(relation.predicate)} * 2 + sign] = static_cast<i32>(id);
            if (leads_with(*own, id, SlotRole::HistoryTarget))
                layer_relations.node[id] = history_node;
            continue;
        }
        const bool plain = relation.lane == Lane::Goal && !relation.derivation;
        const bool derivation = relation.lane == Lane::GoalDerivation && relation.derivation.has_value();
        if (relation.level.value_or(0) == 0 || !(plain || derivation))
            continue;
        max_arity = std::max(max_arity, relation.logical_arity);
        const u32 part = plain ? 0 : static_cast<u32>(*relation.derivation);
        const u32 level = *relation.level;
        const u64 per_level = u64{table->num_domain_predicates()} * 2 * k_num_goal_parts;
        const u64 predicate = static_cast<u32>(relation.predicate);
        layer_relations.subgoal[(level - 1) * per_level + (predicate * 2 + sign) * k_num_goal_parts + part] =
            static_cast<i32>(id);
        if (leads_with(*own, id, SlotRole::SubgoalTarget))
            layer_relations.node[id] = 1;
    }
    GoalRelations goal_relations;
    goal_relations.id.assign(u64{table->num_domain_predicates()} * 2 * k_num_goal_parts, -1);
    goal_relations.node.assign(own->num_relations(), 0);
    for (u32 id = 0; id < own->num_relations(); ++id)
    {
        const Relation& relation = own->relation(id);
        const bool plain = relation.lane == Lane::Goal && !relation.derivation;
        const bool derivation = relation.lane == Lane::GoalDerivation && relation.derivation.has_value();
        if (relation.level.value_or(1) != 0 || !(plain || derivation))
            continue;
        max_arity = std::max(max_arity, relation.logical_arity);
        const u32 part = plain ? 0 : static_cast<u32>(*relation.derivation);
        const u32 sign = relation.sign > 0 ? 0 : 1;
        goal_relations.id[(u64{static_cast<u32>(relation.predicate)} * 2 + sign) * k_num_goal_parts + part] =
            static_cast<i32>(id);
        if (leads_with(*own, id, SlotRole::GoalTarget))
            goal_relations.node[id] = 1;
    }
    // The relations of a horizon: what each lists, and the cells of the edge relations (every instance has them).
    const bool horizon = options.horizon.mode != HorizonMode::None;
    // The preset's history as declarations, where the device's executor of relation definitions encodes the schema's
    // batches (for_device): flat, the relation arrays only, repeated statics and no numeric relation. A declared
    // relation has history nodes for its targets alone.
    bool declarable = !schema->custom() && options.history && !horizon &&
                      options.outputs == Outputs{Output::Relations} && options.statics == Statics::Repeat &&
                      names_node(options, NodeKind::History) == names_target(options, NodeKind::History);
    for (u32 id = 0; id < own->num_relations() && declarable; ++id)
        declarable = own->relation(id).lane != Lane::Numeric;
    const bool declares = declare && declarable;
    HorizonRelations horizon_relations;
    if (horizon)
    {
        horizon_relations.by_predicate.resize(table->num_domain_predicates());
        horizon_relations.goal.assign(u64{table->num_domain_predicates()} * 2, 0);
        for (u32 id = 0; id < own->num_relations(); ++id)
        {
            const Relation& relation = own->relation(id);
            if (relation.lane == Lane::Action)
            {
                const u32 op =
                    detail::horizon_op(detail::HorizonKind::Action, detail::HorizonScope::All, true, false, 0);
                horizon_relations.edge_cells.push_back(make_cell(id, op, 0, 0, relation));
            }
            else if (relation.lane == Lane::Parent || relation.lane == Lane::Sibling || relation.lane == Lane::Cousin)
            {
                const detail::HorizonKind kind = relation.lane == Lane::Parent    ? detail::HorizonKind::Parent
                                                 : relation.lane == Lane::Sibling ? detail::HorizonKind::Sibling
                                                                                  : detail::HorizonKind::Cousin;
                horizon_relations.edge_cells.push_back(
                    make_cell(id, detail::horizon_op(kind, detail::HorizonScope::All, true, false, 0), 0, 0, relation));
            }
            if (relation.predicate >= 0)
                max_arity = std::max(max_arity, relation.logical_arity);
            const auto described = describe_horizon(*own, id);
            if (!described)
                continue;
            const u32 predicate = static_cast<u32>(relation.predicate);
            horizon_relations.by_predicate[predicate].push_back(*described);
            if (described->level == 0 && (described->kind == detail::HorizonKind::Goal ||
                                          described->kind == detail::HorizonKind::Sat ||
                                          described->kind == detail::HorizonKind::Added))
                horizon_relations.goal[u64{predicate} * 2 + (described->negative ? 1 : 0)] = 1;
        }
    }
    // The action relations: the schemas of each, and one cell per relation in every instance (the domain's schemas are
    // the instances'). A horizon's action relations list its edges instead.
    std::vector<u32> action_schemas, schema_arity(table->schema_arities().begin(),
                                                   table->schema_arities().begin() + table->num_actions());
    std::vector<Cell> action_cells;
    for (u32 id = 0; id < own->num_relations() && options.include_actions && !horizon; ++id)
    {
        const Relation& relation = own->relation(id);
        if (relation.lane != Lane::Action)
            continue;
        const u32 begin = static_cast<u32>(action_schemas.size());
        for (u32 s = 0; s < own->schema_relations().size(); ++s)
            if (own->schema_relations()[s] == static_cast<i32>(id))
            {
                if (schema_arity[s] != relation.logical_arity)
                    throw std::logic_error("mymyr: encoding: the action relation " + relation.name + " does not match its schema");
                action_schemas.push_back(s);
            }
        const u32 end = static_cast<u32>(action_schemas.size());
        const u32 node = names_target(options, NodeKind::Action) ? detail::k_own_target
                         : names_node(options, NodeKind::Action) ? detail::k_own_node
                                                                 : 0u;
        action_cells.push_back(make_cell(id, static_cast<u32>(CellOp::Action), begin, end, relation, node));
    }
    // The history relations of actions, whose schemas follow those of the action relations in the list, and the
    // relation of the steps' order: one cell each in every instance, among the cells of the history steps.
    std::vector<Cell> step_cells;
    for (u32 id = 0; id < own->num_relations() && options.history; ++id)
    {
        const Relation& relation = own->relation(id);
        if (relation.lane != Lane::History || relation.predicate >= 0)
            continue;
        if (relation.schema < 0)
        {
            step_cells.push_back(make_cell(id, static_cast<u32>(CellOp::HistoryOrder), 0, 0, relation));
            continue;
        }
        const u32 begin = static_cast<u32>(action_schemas.size());
        for (u32 s = 0; s < own->schema_history_relations().size(); ++s)
            if (own->schema_history_relations()[s] == static_cast<i32>(id))
            {
                if (schema_arity[s] != relation.logical_arity)
                    throw std::logic_error("mymyr: encoding: the history relation " + relation.name +
                                           " does not match its schema");
                action_schemas.push_back(s);
            }
        const u32 end = static_cast<u32>(action_schemas.size());
        const u32 node = leads_with(*own, id, SlotRole::HistoryTarget) ? history_node : 0u;
        step_cells.push_back(make_cell(id, static_cast<u32>(CellOp::HistoryAction), begin, end, relation, node));
    }
    // The predicate virtual nodes: the virtual index of every relation's predicate (its rank by predicate name) and
    // the key relation of every virtual index.
    std::vector<u32> relation_virtual, virtual_relation;
    if (options.predicate_virtual_nodes)
    {
        virtual_relation.assign(own->num_virtual_predicates(), 0);
        for (u32 id = 0; id < own->num_relations(); ++id)
        {
            const i32 rank = own->virtual_rank(id);
            relation_virtual.push_back(rank < 0 ? detail::k_no_virtual : static_cast<u32>(rank));
            if (rank >= 0)
                virtual_relation[static_cast<u32>(rank)] = static_cast<u32>(own->virtual_key(id));
        }
    }
    // the goal literals that the expressions of a definition read, by predicate and sign
    std::vector<u8> goal_reads(u64{table->num_domain_predicates()} * 2, 0);
    bool reads_layers = false;  // literals of the goal or of a subgoal
    if (bound)
        for (const detail::MaskExpression& e : bound->nodes().expressions)
            for (u32 k = 0; k < e.num_terms; ++k)
                if (static_cast<detail::MaskSource>(e.terms[k] & 7u) == detail::MaskSource::Goal)
                {
                    reads_layers = true;
                    if (e.terms[k] >> detail::k_term_index_shift == 0)
                        goal_reads[u64{e.predicate} * 2 + ((e.flags & detail::k_mask_negative) != 0 ? 1 : 0)] = 1;
                }
    const GoalNodeCells goal_nodes = describe_goal_nodes(*own, schema->reads_previous());
    std::vector<InstanceRows> instances;
    instances.reserve(table->size());
    for (u32 i = 0; i < table->size(); ++i)
    {
        instances.push_back(build_instance(*table, i, state_relation, goal_relations, layer_relations, action_cells,
                                           step_cells, *own, goal_nodes, schema->reads_previous(), goal_reads,
                                           reads_layers, max_arity, horizon ? &horizon_relations : nullptr));
        const u64 slots = std::max(instances.back().fluent_slots, instances.back().derived_slots);
        if ((own->has_goal_nodes() || (bound && !bound->nodes().cells.empty())) && slots >= k_max_key_slots)
            throw std::invalid_argument("mymyr: encoding: instance " + std::to_string(i) + " has " +
                                        std::to_string(slots) + " atom slots, and the references of its goal and "
                                        "atom nodes count " + std::to_string(k_max_key_slots) + ": encode it without them");
    }
    // A custom schema: the native cells get the custom schema's relation ids (a monotone map, both catalogs being
    // sorted by name), and every instance its custom cells and traversals. A schema whose history runs as
    // declarations: the custom cells of its history relations in place of the built-in ones.
    std::vector<CustomRows> custom;
    std::vector<detail::CustomSlot> custom_slots;
    std::vector<u32> custom_schemas;
    Executed executed;
    executed.schema_arities.assign(table->schema_arities().begin(),
                                   table->schema_arities().begin() + table->num_actions());
    std::vector<CustomCollection> collections;
    std::shared_ptr<const SpecProgram> history_program;
    std::vector<BoundRelation> history_relations;
    if (bound)
    {
        std::vector<u32> to_public(own->num_relations());
        for (u32 id = 0; id < own->num_relations(); ++id)
            to_public[id] = *schema->find(own->relation(id).name);
        const auto remap = [&](std::vector<Cell>& cells)
        {
            for (Cell& cell : cells)
                cell.relation = to_public[cell.relation];
        };
        for (InstanceRows& rows : instances)
        {
            for (std::vector<Cell>* list : lists_of(rows))
                remap(*list);
            remap(rows.numeric_cells);
        }
        // the predicates of the custom schema's own relations have virtual nodes too: its ranks cover both kinds
        if (!relation_virtual.empty())
        {
            relation_virtual.clear();
            virtual_relation.assign(bound->num_virtual_predicates(), 0);
            for (u32 id = 0; id < bound->num_relations(); ++id)
            {
                const i32 rank = bound->virtual_rank(id);
                relation_virtual.push_back(rank < 0 ? detail::k_no_virtual : static_cast<u32>(rank));
                if (rank >= 0)
                    virtual_relation[static_cast<u32>(rank)] = static_cast<u32>(bound->virtual_key(id));
            }
        }
        executed.program = bound->spec().get();
        executed.resolver = bound.get();
        executed.relations.assign(schema->num_relations(), nullptr);
        for (u32 id = 0; id < schema->num_relations(); ++id)
            executed.relations[id] = bound->custom_relation(id);
        collections.assign(bound->custom_collections().begin(), bound->custom_collections().end());
    }
    else if (declares)
    {
        // the history relations of the preset as declarations: bound like a definition's, they must be the catalog's
        // history relations, whose built-in cells they replace
        history_program = EncodingSpec::preset_history(options).program();
        for (u32 c = 0; c < history_program->collections.size(); ++c)
            collections.push_back(
                {c, static_cast<u8>(EntityRole::History), static_cast<u8>(SlotRole::History)});
        const DomainSignature domain = DomainSignature::of(*table);
        history_relations = bind_relations(domain, *history_program, options, *own, collections);
        executed.program = history_program.get();
        executed.relations.assign(own->num_relations(), nullptr);
        for (const BoundRelation& b : history_relations)
        {
            const std::optional<u32> id = own->find(b.relation.name);
            const std::span<const SlotRole> roles = id ? own->slot_roles(*id) : std::span<const SlotRole>{};
            if (!id || !std::ranges::equal(roles, b.roles))
                throw std::logic_error("mymyr: encoding: the declared history relation " + b.relation.name +
                                       " is not a history relation of the catalog");
            executed.relations[*id] = &b.custom;
        }
        // the built-in history cells stay in the lists of rows with history steps, which a declared history's rows
        // never use (their layers have no history), and keep the capacity bounds of the built-in history
    }
    if (executed.program)
    {
        // the slot table and the action schemas of the custom relations
        executed.projection_of.assign(executed.relations.size(), 0);
        executed.schemas_of.assign(executed.relations.size(), 0);
        for (u32 id = 0; id < executed.relations.size(); ++id)
        {
            const CustomRelation* relation = executed.relations[id];
            if (!relation)
                continue;
            executed.projection_of[id] = static_cast<u32>(custom_slots.size());
            custom_slots.insert(custom_slots.end(), relation->slots.begin(), relation->slots.end());
            executed.schemas_of[id] = static_cast<u32>(custom_schemas.size());
            custom_schemas.insert(custom_schemas.end(), relation->schemas.begin(), relation->schemas.end());
        }
        for (InstanceRows& rows : instances)
        {
            custom.push_back(build_custom(executed, rows, lists_of(std::as_const(rows))));
            if (custom.back().needs_derived)
                rows.needs |= k_needs_state;
            if (custom.back().needs_previous_derived)
                rows.needs |= detail::k_needs_previous_derived;
        }
    }

    auto context = std::shared_ptr<EncodingContext>(new EncodingContext());
    context->m_max_arity = max_arity;
    context->m_declarable = declarable;
    std::vector<u64> inst;
    std::vector<u32> cells;
    std::vector<i32> slot_args, derived_args, static_args, goal_constants, numeric_args;
    std::vector<u32> literal_ranges;
    std::vector<u64> goal_words;
    for (u32 i = 0; i < instances.size(); ++i)
    {
        const InstanceRows& rows = instances[i];
        u64 columns[detail::k_instance_columns] = {};
        columns[detail::k_num_objects] = rows.num_objects;
        columns[detail::k_words] = rows.words;
        columns[detail::k_fluent_slots] = rows.fluent_slots;
        columns[detail::k_derived_words] = rows.derived_words;
        columns[detail::k_derived_slots] = rows.derived_slots;
        // each list of cells is stored once: a list equal to an earlier one of the instance shares its rows
        const auto same_cells = [](const std::vector<Cell>& x, const std::vector<Cell>& y)
        {
            return x.size() == y.size() &&
                   (x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(Cell)) == 0);
        };
        const auto lists = lists_of(rows);
        constexpr std::array<std::pair<detail::InstanceColumn, detail::InstanceColumn>, 4> list_columns = {
            std::pair{detail::k_num_cells, detail::k_cell_offset},
            std::pair{detail::k_num_row_cells, detail::k_row_cell_offset},
            std::pair{detail::k_num_plain_cells, detail::k_plain_cell_offset},
            std::pair{detail::k_num_plain_row_cells, detail::k_plain_row_cell_offset}};
        std::array<u64, 32> list_offset{};
        u64 next_offset = cells.size() / 8;
        for (usize k = 0; k < lists.size(); ++k)
        {
            usize same = 0;
            while (same < k && !(same_cells(*lists[same], *lists[k]) && same_cells(rows.nodes[same], rows.nodes[k])))
                ++same;
            if (same < k)
                list_offset[k] = list_offset[same];
            else
            {
                list_offset[k] = next_offset;
                // the node cells of a list follow its cells
                next_offset += lists[k]->size() + rows.nodes[k].size();
                for (const std::vector<Cell>* part : {lists[k], &rows.nodes[k]})
                    for (const Cell& cell : *part)
                        std::ranges::copy(std::bit_cast<std::array<u32, 8>>(cell), std::back_inserter(cells));
            }
            const u64 size = lists[k]->size() | (u64{rows.nodes[k].size()} << 32);
            if (k < 4)
            {
                columns[list_columns[k].first] = size;
                columns[list_columns[k].second] = list_offset[k];
            }
            else if (k < 16)
            {
                columns[detail::k_ext_lists + 2 * (k - 4)] = size;
                columns[detail::k_ext_lists + 2 * (k - 4) + 1] = list_offset[k];
            }
            else
            {
                columns[detail::k_fixed_lists + 2 * (k - 16)] = size;
                columns[detail::k_fixed_lists + 2 * (k - 16) + 1] = list_offset[k];
            }
        }
        columns[detail::k_slot_args_offset] = slot_args.size() / max_arity;
        columns[detail::k_derived_args_offset] = derived_args.size() / max_arity;
        columns[detail::k_static_args_offset] = static_args.size() / max_arity;
        columns[detail::k_numeric_args_offset] = numeric_args.size() / max_arity;
        columns[detail::k_numeric_tuples] = rows.numeric_tuples;
        columns[detail::k_encoding_fingerprint] = rows.fingerprint;
        columns[detail::k_goal_offset] = goal_words.size();
        columns[detail::k_goal_constants_offset] = goal_constants.size() / (detail::k_constant_objects + max_arity);
        columns[detail::k_goal_constant_count] = rows.goal_constant_count;
        columns[detail::k_goal_complete] = rows.goal_complete;
        columns[detail::k_needs_derived] = rows.needs;
        inst.insert(inst.end(), std::begin(columns), std::end(columns));
        if (rows.needs != 0)
            context->m_max_derived_words = std::max(context->m_max_derived_words, static_cast<u32>(rows.derived_words));
        for (const auto& stratum : table->instance(i).task->compiled().strata)
            for (const auto& axiom : stratum.axioms)
                context->m_numeric_axioms =
                    context->m_numeric_axioms || !axiom.body.npre.empty() || !axiom.body.nchecks.empty();
        slot_args.insert(slot_args.end(), rows.slot_args.begin(), rows.slot_args.end());
        derived_args.insert(derived_args.end(), rows.derived_args.begin(), rows.derived_args.end());
        static_args.insert(static_args.end(), rows.static_args.begin(), rows.static_args.end());
        numeric_args.insert(numeric_args.end(), rows.numeric_args.begin(), rows.numeric_args.end());
        goal_words.insert(goal_words.end(), rows.goal_words.begin(), rows.goal_words.end());
        goal_constants.insert(goal_constants.end(), rows.goal_constants.begin(), rows.goal_constants.end());
        literal_ranges.insert(literal_ranges.end(), rows.literal_ranges.begin(), rows.literal_ranges.end());
    }
    // the helpers that include_derived='domain' leaves out: a row's literal over one has no relation to go to
    if (options.include_derived == DerivedRelations::Domain)
    {
        const u32 P = table->num_domain_predicates();
        for (u32 tp = 0; tp < P; ++tp)
        {
            if (table->predicate_compiled()[tp] == 0)
                continue;
            context->m_omits_derived = true;
            for (u32 i = 0; i < instances.size(); ++i)
                literal_ranges[(u64{i} * P + tp) * detail::k_literal_columns + detail::k_literal_omitted] = 1;
        }
    }
    auto shape = [&](const std::vector<i32>& rows) { return std::vector<i64>{static_cast<i64>(rows.size() / max_arity), max_arity}; };
    rl::ArrayBundle::Builder builder;
    builder.add("inst", rl::DType::U64, {static_cast<i64>(instances.size()), detail::k_instance_columns}, inst);
    builder.add("cell", rl::DType::U32, {static_cast<i64>(cells.size() / 8), 8}, cells);
    builder.add("slot_args", rl::DType::I32, shape(slot_args), slot_args);
    builder.add("derived_args", rl::DType::I32, shape(derived_args), derived_args);
    builder.add("static_args", rl::DType::I32, shape(static_args), static_args);
    builder.add("goal_words", rl::DType::U64, {static_cast<i64>(goal_words.size())}, goal_words);
    builder.add("goal_constants", rl::DType::I32,
                {static_cast<i64>(goal_constants.size() / (detail::k_constant_objects + max_arity)),
                 static_cast<i64>(detail::k_constant_objects + max_arity)},
                goal_constants);
    builder.add("action_schemas", rl::DType::U32, {static_cast<i64>(action_schemas.size())}, action_schemas);
    builder.add("schema_arity", rl::DType::U32, {static_cast<i64>(schema_arity.size())}, schema_arity);
    builder.add("relation_virtual", rl::DType::U32, {static_cast<i64>(relation_virtual.size())}, relation_virtual);
    builder.add("virtual_relation", rl::DType::U32, {static_cast<i64>(virtual_relation.size())}, virtual_relation);
    std::vector<u32> relation_arity;
    for (u32 id = 0; id < schema->num_relations(); ++id)
        relation_arity.push_back(schema->relation(id).arity);
    builder.add("relation_arity", rl::DType::U32, {static_cast<i64>(relation_arity.size())}, relation_arity);
    builder.add("static_relations", rl::DType::U32, {static_cast<i64>(schema->static_relations().size())},
                std::vector<u32>(schema->static_relations().begin(), schema->static_relations().end()));
    builder.add("numeric_args", rl::DType::I32, shape(numeric_args), numeric_args);
    builder.add("literal_ranges", rl::DType::U32,
                {static_cast<i64>(instances.size()), static_cast<i64>(table->num_domain_predicates()),
                 detail::k_literal_columns},
                literal_ranges);
    if (executed.program)
    {
        std::vector<u32> custom_inst, custom_cells, cell_info, traversal;
        for (const CustomRows& rows : custom)
        {
            const u64 first = custom_cells.size() / 8;
            custom_inst.push_back(static_cast<u32>(first));
            custom_inst.push_back(static_cast<u32>(rows.cells.size()));
            custom_inst.push_back(rows.needs_derived ? 1u : 0u);
            for (const auto& [offset, count] : rows.lists)
            {
                custom_inst.push_back(static_cast<u32>(traversal.size()) + offset);
                custom_inst.push_back(count);
            }
            for (const detail::CustomCell& cell : rows.cells)
            {
                custom_cells.insert(custom_cells.end(), {cell.relation, cell.op, cell.operand, cell.operand2, cell.a,
                                                         cell.b, cell.projection, cell.arity});
                const detail::CustomCellInfo info =
                    detail::custom_cell_info(custom_slots.data() + cell.projection, cell.arity, cell.op);
                cell_info.insert(cell_info.end(), {info.target_group, info.flags, info.collection, info.objects});
            }
            traversal.insert(traversal.end(), rows.traversal.begin(), rows.traversal.end());
        }
        std::vector<u32> slots;
        for (const detail::CustomSlot& slot : custom_slots)
            slots.insert(slots.end(), {slot.kind, slot.column, slot.collection, slot.position});
        builder.add("custom_inst", rl::DType::U32,
                    {static_cast<i64>(instances.size()), static_cast<i64>(detail::k_custom_columns)}, custom_inst);
        builder.add("custom_cells", rl::DType::U32, {static_cast<i64>(custom_cells.size() / 8), 8}, custom_cells);
        builder.add("custom_slots", rl::DType::U32, {static_cast<i64>(slots.size() / 4), 4}, slots);
        builder.add("custom_traversal", rl::DType::U32, {static_cast<i64>(traversal.size())}, traversal);
        context->m_program = bound ? bound->spec() : history_program;
        context->m_collections = std::move(collections);
        context->m_declares_history = declares;
        context->m_history_blocks =
            !declares && std::ranges::any_of(context->m_program->relations,
                                             [](const SpecProgram::Relation& r) { return r.target == "history"; });
        // the definition's inputs and collections, as a device executor reads them
        const SpecProgram& program = *context->m_program;
        std::vector<u32> input_table, collection_table, field_table;
        for (const SpecProgram::Input& input : program.inputs)
        {
            u32 masks = detail::k_no_field, binding = detail::k_no_field;
            for (usize f = 0; f < input.fields.size(); ++f)
                if (input.fields[f].type == FieldType::SignedMasks)
                    masks = static_cast<u32>(f);
                else if (input.fields[f].type == FieldType::TaggedBinding)
                    binding = static_cast<u32>(f);
            input_table.insert(input_table.end(), {input_kind(input), input.list_arity(), input.keep_last,
                                                   static_cast<u32>(input.fields.size()), masks, binding});
        }
        for (usize k = 0; k < program.collections.size(); ++k)
        {
            const SpecProgram::Collection& collection = program.collections[k];
            collection_table.insert(collection_table.end(),
                                    {collection.input, context->m_collections[k].entity_role,
                                     static_cast<u32>(collection.fields.size()), static_cast<u32>(field_table.size()),
                                     collection.history ? 1u : 0u});
            for (const SpecProgram::CollectionField& field : collection.fields)
                field_table.push_back(field.field);
        }
        builder.add("custom_inputs", rl::DType::U32,
                    {static_cast<i64>(program.inputs.size()), static_cast<i64>(detail::k_input_columns)}, input_table);
        builder.add("custom_collections", rl::DType::U32,
                    {static_cast<i64>(program.collections.size()), static_cast<i64>(detail::k_collection_columns)},
                    collection_table);
        builder.add("custom_fields", rl::DType::U32, {static_cast<i64>(field_table.size())}, field_table);
        // ... and as the CPU passes read them
        context->m_collection_fields = field_table;
        for (usize k = 0, at = 0; k < program.collections.size(); ++k)
        {
            const SpecProgram::Collection& collection = program.collections[k];
            context->m_collection_views.push_back({collection.input, context->m_collections[k].entity_role,
                                                   static_cast<u32>(collection.fields.size()),
                                                   context->m_collection_fields.data() + at,
                                                   collection.history ? 1u : 0u});
            at += collection.fields.size();
        }
        // a relation of actions is a general cell, also in a definition without expressions and node sets
        const BoundNodes* nodes =
            bound && (!bound->nodes().empty() || program.reads_actions() || program.has_links()) ? &bound->nodes()
                                                                                                 : nullptr;
        context->m_input_driven = !nodes && std::ranges::all_of(program.relations, [&program](const SpecProgram::Relation& r)
        {
            const SpecOp op = program.operators[r.producer].op;
            return op == SpecOp::Rows || op == SpecOp::Items || op == SpecOp::Pairs || op == SpecOp::ItemLiterals ||
                   op == SpecOp::ItemActions;
        });
        builder.add("custom_schemas", rl::DType::U32, {static_cast<i64>(custom_schemas.size())}, custom_schemas);
        builder.add("custom_cell_info", rl::DType::U32, {static_cast<i64>(cell_info.size() / 4), 4}, cell_info);
        if (nodes)
        {
            const std::vector<u32> words = node_words(program, *nodes, *table, program.has_links());
            builder.add("custom_nodes", rl::DType::U32, {static_cast<i64>(words.size())}, words);
        }
        if (bound && !program.has_links() &&
            std::ranges::any_of(program.inputs, [](const SpecProgram::Input& x) { return x.kind == InputKind::Rows; }))
            context->m_link_words = node_words(program, bound->nodes(), *table, true);
    }
    context->m_num_virtual = static_cast<u32>(virtual_relation.size());
    context->m_arrays = builder.build();
    context->m_table = std::move(table);
    context->m_schema = std::move(schema);
    context->m_view = context->make_view(context->m_arrays.block());
    context->m_custom_view = context->make_custom_view(context->m_arrays.block());
    context->m_link_view = context->m_custom_view;
    if (!context->m_link_words.empty())
    {
        context->m_link_view.nodes = context->m_link_words.data();
        context->m_link_view.num_node_cells = context->m_link_words[detail::k_node_num_cells];
    }
    if (context->m_program)
        context->m_lean = detail::build_lean_program(*context);
    context->m_counter_bounds = counter_bounds_of(*context);
    return context;
}

namespace
{
u64 saturated_add(u64 a, u64 b) { return a > ~u64{0} - b ? ~u64{0} : a + b; }
u64 saturated_mul(u64 a, u64 b) { return a != 0 && b > ~u64{0} / a ? ~u64{0} : a * b; }
}  // namespace

detail::CounterBounds EncodingContext::counter_bounds_of(const EncodingContext& context)
{
    namespace ed = detail;
    ed::CounterBounds out;
    const ed::ContextView v = context.view();
    const EncodingSchema& schema = context.schema();
    if (schema.has_horizon())
        return out;
    const bool levels = schema.has_subgoals(), history = schema.has_history();
    const bool actions = schema.options().include_actions;
    const ed::CustomView custom = context.custom_view();
    const std::span<const ed::NodeCell> node_cells = schema.nodes().cells;
    out.item_entities.assign(custom.num_inputs, 0);
    u64 own_constants = 0, action_facts = 0;
    {
        // a constant literal has at most one node in each set, and so has an expansion row
        std::map<std::tuple<i32, u32, u32>, u64> literals;
        std::map<std::string_view, u64> rows;
        for (usize k = 0; k < node_cells.size(); ++k)
        {
            const ed::NodeCell& cell = node_cells[k];
            if (cell.block != static_cast<u32>(ed::NodeBlock::Own))
                continue;
            if (cell.kind == static_cast<u32>(ed::NodeCellKind::Actions))
                out.row_entities = std::max(out.row_entities, ++rows[schema.nodes().names[k]]);
            if (cell.kind != static_cast<u32>(ed::NodeCellKind::Facts))
                continue;
            const ed::MaskExpression& e = schema.nodes().expressions[schema.nodes().parts[cell.first_part].expression];
            if (const i32 level = ed::literal_level(e); level >= 0)
                own_constants = std::max(own_constants, ++literals[{level, e.predicate, e.flags & ed::k_mask_negative}]);
        }
    }
    for (u32 i = 0; i < context.table().size(); ++i)
    {
        const ed::InstanceView inst = ed::instance_view(v, i);
        // the nodes of the definition's sets: those of a graph, and those of an item of an input
        u64 own_entities = 0;
        std::vector<u64> per_item(custom.num_inputs, 0);
        u64 per_action = 0;  // those of the facts of an expansion row
        std::vector<ed::InputView> one(custom.num_inputs, ed::InputView{});
        for (ed::InputView& input : one)
            input.extent = input.keep_last = 1;
        for (const ed::NodeCell& cell : node_cells)
        {
            if (cell.block != static_cast<u32>(ed::NodeBlock::Own))
                continue;
            const u64 n = ed::node_cell_bound(custom, inst, cell, one.data(), false, [](const u32*, u32) { return 0u; });
            u64& total = cell.input == ed::k_no_node_input  ? own_entities
                         : cell.input == ed::k_action_input ? per_action
                                                            : per_item[cell.input];
            total = saturated_add(total, n);
        }
        action_facts = std::max(action_facts, per_action);
        for (usize k = 0; k < per_item.size(); ++k)
            out.item_entities[k] = std::max(out.item_entities[k], per_item[k]);
        // every list a graph of the instance may use: with the instance's goal or its row's, with or without constant
        // literals of the row
        for (const bool row_goals : {false, true})
            for (const bool fixed : {false, true})
            {
                const ed::CellList list = ed::cell_list(inst, row_goals, actions, levels, history, fixed);
                u64 goal_entities = 0, step_nodes = 0;
                bool action_nodes = false;
                for (u32 c = 0; c < list.count; ++c)
                {
                    const ed::Cell& cell = list.cells[c];
                    if (ed::is_history_action_op(cell.op))
                    {
                        // a step has at most one action: one tuple of one of the cells
                        action_nodes = action_nodes || (cell.a < cell.b && ed::history_cell_nodes(cell));
                        out.step_cell = std::max<u64>(out.step_cell, 1);
                        continue;
                    }
                    if (ed::is_history_order_op(cell.op))
                    {
                        out.step_cell = std::max<u64>(out.step_cell, 1);
                        continue;
                    }
                    if (ed::is_history_op(cell.op))
                    {
                        // a tuple per slot of the cell and step
                        const u64 n = cell.b - cell.a;
                        out.step_cell = std::max(out.step_cell, n);
                        if (ed::history_cell_nodes(cell))
                            step_nodes += n;
                        continue;
                    }
                    if (ed::is_action_op(cell.op) || ed::is_horizon_op(cell.op) || !ed::is_goal_op(cell.op) ||
                        ed::goal_op_mode(cell.op) != ed::GoalMode::PlainNode)
                        continue;
                    // a goal cell of the instance's goal also holds the rows of the constant literals it lists
                    const bool instance_goal = !row_goals && ed::goal_op_level(cell.op) == 0;
                    goal_entities += u64{cell.b - cell.a} + (instance_goal ? cell.d - cell.c : 0u);
                    // a constant literal of the row goes to the one plain cell of its predicate, sign and level
                    if (!instance_goal)
                        out.constant_entities = 1;
                }
                // the nodes that node cells list: one per literal, whichever relations carry it
                const ed::CellList nodes = ed::node_cells(inst, row_goals, actions, levels, history, fixed);
                for (u32 c = 0; c < nodes.count; ++c)
                {
                    const ed::Cell& cell = nodes.cells[c];
                    const bool instance_goal = !row_goals && ed::goal_op_level(cell.op) == 0;
                    goal_entities += u64{cell.b - cell.a} + (instance_goal ? cell.d - cell.c : 0u);
                    if (!instance_goal)
                        out.constant_entities = 1;
                }
                // the objects, the auxiliary entity (counted whether or not a graph has a nullary tuple), the goal
                // nodes and the predicate virtual nodes
                out.entities =
                    std::max(out.entities, saturated_add(u64{inst.num_objects} + 1u + goal_entities + inst.num_virtual,
                                                         own_entities));
                if (history)
                    out.step_entities = std::max(out.step_entities, 1u + step_nodes + (action_nodes ? 1u : 0u));
            }
    }
    out.constant_entities += own_constants;
    out.row_entities = saturated_add(out.row_entities, action_facts);
    // the item cells of a definition: the slots of a cell of literals, one action of an ItemActions cell, per item
    out.item_cell.assign(custom.num_inputs, 0);
    for (u32 i = 0; context.program() && i < context.table().size(); ++i)
    {
        const ed::CustomCells cells = ed::custom_cells(custom, i);
        for (u32 c = 0; c < cells.count; ++c)
        {
            const ed::CustomCell& cell = cells.cells[c];
            if (cell.op == static_cast<u32>(ed::CustomOp::ItemLiterals))
                out.item_cell[cell.operand] = std::max<u64>(out.item_cell[cell.operand], cell.b - cell.a);
            else if (cell.op == static_cast<u32>(ed::CustomOp::Expression))
            {
                if (const u32 input = schema.nodes().expressions[cell.operand].input; input == ed::k_action_input)
                    out.row_cell = std::max<u64>(out.row_cell, cell.b - cell.a);
                else if (input != ed::k_no_node_input)
                    out.item_cell[input] = std::max<u64>(out.item_cell[input], cell.b - cell.a);
            }
            else if (cell.op == static_cast<u32>(ed::CustomOp::ItemActions))
                out.item_cell[cell.operand] = std::max<u64>(out.item_cell[cell.operand], 1);
        }
    }
    return out;
}

void EncodingContext::check_counters(u64 steps, u64 literals, u64 actions, std::span<const u64> items) const
{
    constexpr u64 limit = std::numeric_limits<u32>::max();
    const detail::CounterBounds& b = m_counter_bounds;
    const auto bits = [] { return std::string(" than 32 bits count"); };  // built for a message only
    if (steps != 0 && saturated_mul(steps, b.step_cell) > limit)
        throw std::invalid_argument("mymyr: encoding: " + std::to_string(steps) + " history steps of up to " +
                                    std::to_string(b.step_cell) + " tuples of one relation each give a graph more "
                                    "tuples of that relation" + bits() + ": give fewer steps (history_max_steps)");
    for (usize k = 0; k < items.size() && k < b.item_cell.size(); ++k)
        if (items[k] != 0 && saturated_mul(items[k], b.item_cell[k]) > limit)
            throw std::invalid_argument("mymyr: encoding: the input '" + m_program->inputs[k].name + "' retains up to " +
                                        std::to_string(items[k]) + " items of up to " +
                                        std::to_string(b.item_cell[k]) + " tuples of one relation each, more tuples of "
                                        "that relation in a graph" + bits() + ": give fewer items or a smaller "
                                        "keep_last");
    // the expansion rows of a graph: its offsets are int32
    const u64 rows = std::min<u64>(actions, std::numeric_limits<i32>::max());
    if (saturated_mul(rows, b.row_cell) > limit)
        throw std::invalid_argument("mymyr: encoding: " + std::to_string(rows) + " expansion rows of up to " +
                                    std::to_string(b.row_cell) + " facts of the state after each give a graph more "
                                    "tuples of one relation" + bits() + ": give fewer rows");
    const u64 row_nodes = 1u + b.row_entities;
    u64 item_nodes = 0;
    for (usize k = 0; k < items.size() && k < b.item_entities.size(); ++k)
        item_nodes = saturated_add(item_nodes, saturated_mul(items[k], b.item_entities[k]));
    const u64 entities =
        saturated_add(saturated_add(saturated_add(b.entities, saturated_mul(rows, row_nodes)),
                                    saturated_mul(literals, b.constant_entities)),
                      saturated_add(saturated_mul(steps, b.step_entities), item_nodes));
    if (entities > limit)
        throw std::invalid_argument(
            "mymyr: encoding: a graph could have more entities" + bits() + ": " + std::to_string(b.entities) +
            " of its instance, " + std::to_string(rows) + " expansion rows of up to " + std::to_string(row_nodes) +
            " nodes each, " + std::to_string(item_nodes) + " nodes of the inputs' items, " + std::to_string(literals) +
            " constant literals of up to " + std::to_string(b.constant_entities) + " nodes each and " +
            std::to_string(steps) + " history steps of up to " + std::to_string(b.step_entities) +
            " entities each: give fewer steps, literals, rows or items");
}

detail::CustomView EncodingContext::make_custom_view(const std::byte* block) const noexcept
{
    detail::CustomView v;
    if (!m_program)
        return v;
    // the custom arrays follow the 15 arrays of view()
    const std::byte* base = block ? block : m_arrays.block();
    const auto& arrays = m_arrays.arrays();
    auto at = [&](usize k) { return base + arrays[k].offset; };
    v.inst = reinterpret_cast<const u32*>(at(15));
    v.cells = reinterpret_cast<const detail::CustomCell*>(at(16));
    v.slots = reinterpret_cast<const detail::CustomSlot*>(at(17));
    v.traversal = reinterpret_cast<const u32*>(at(18));
    v.inputs = reinterpret_cast<const u32*>(at(19));
    v.collections = reinterpret_cast<const u32*>(at(20));
    v.fields = reinterpret_cast<const u32*>(at(21));
    v.num_instances = m_table->size();
    v.num_inputs = static_cast<u32>(arrays[19].elements() / detail::k_input_columns);
    v.num_collections = static_cast<u32>(arrays[20].elements() / detail::k_collection_columns);
    v.schemas = reinterpret_cast<const u32*>(at(22));
    v.info = reinterpret_cast<const detail::CustomCellInfo*>(at(23));
    if (arrays.size() > 24)
    {
        v.nodes = reinterpret_cast<const u32*>(at(24));
        v.num_node_cells = reinterpret_cast<const u32*>(m_arrays.block() + arrays[24].offset)[detail::k_node_num_cells];
    }
    return v;
}

detail::ContextView EncodingContext::make_view(const std::byte* block) const noexcept
{
    const std::byte* base = block ? block : m_arrays.block();
    // the arrays are in the order create() adds them: inst, cell, slot_args, derived_args, static_args, goal_words,
    // goal_constants, action_schemas, schema_arity, relation_virtual, virtual_relation, relation_arity, static_relations,
    // numeric_args, literal_ranges
    const auto& arrays = m_arrays.arrays();
    auto at = [&](usize k) { return base + arrays[k].offset; };
    detail::ContextView v;
    v.inst = reinterpret_cast<const u64*>(at(0));
    v.num_instances = m_table->size();
    v.cells = reinterpret_cast<const Cell*>(at(1));
    v.slot_args = reinterpret_cast<const i32*>(at(2));
    v.derived_args = reinterpret_cast<const i32*>(at(3));
    v.static_args = reinterpret_cast<const i32*>(at(4));
    v.goal_words = reinterpret_cast<const u64*>(at(5));
    v.goal_constants = reinterpret_cast<const i32*>(at(6));
    v.action_schemas = reinterpret_cast<const u32*>(at(7));
    v.schema_arity = reinterpret_cast<const u32*>(at(8));
    v.num_schemas = m_table->num_actions();
    if (m_schema->options().predicate_virtual_nodes)
    {
        v.relation_virtual = reinterpret_cast<const u32*>(at(9));
        v.virtual_relation = reinterpret_cast<const u32*>(at(10));
        v.num_virtual = m_num_virtual;
    }
    v.relation_arity = reinterpret_cast<const u32*>(at(11));
    v.static_relations = reinterpret_cast<const u32*>(at(12));
    v.num_static = static_cast<u32>(m_schema->static_relations().size());
    v.numeric_args = reinterpret_cast<const i32*>(at(13));
    v.numeric_storage = m_table->numeric() && m_table->numeric_storage() == NumericStorage::I32
                            ? detail::k_numeric_storage_i32
                            : detail::k_numeric_storage_f64;
    v.literal_ranges = reinterpret_cast<const u32*>(at(14));
    v.num_predicates = m_table->num_domain_predicates();
    v.omits_derived = m_omits_derived;
    v.max_arity = m_max_arity;
    v.num_relations = m_schema->num_relations();
    v.repeated_literals = m_schema->options().repeated_literals;
    v.nullary_auxiliary = m_schema->options().nullary != Nullary::Arity0;
    v.goal_nodes = m_schema->has_goal_nodes();
    v.previous = m_schema->reads_previous();
    // the target groups of the kinds whose cells make nodes that are no targets
    constexpr std::array kinds = {std::pair{NodeKind::Goal, detail::k_target_group_goal},
                                  std::pair{NodeKind::Subgoal, detail::k_target_group_subgoal},
                                  std::pair{NodeKind::Action, detail::k_target_group_action},
                                  std::pair{NodeKind::History, detail::k_target_group_history}};
    for (const auto& [kind, group] : kinds)
        if (names_node(m_schema->options(), kind) && !names_target(m_schema->options(), kind))
            v.untargeted |= 1u << group;
    return v;
}
}
