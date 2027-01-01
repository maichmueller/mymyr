#include "capture_scope.hpp"
#include "mymyr/cuda/encoding.hpp"

#include "axiom_reads.hpp"
#include "encoding_kernels.hpp"
#include "encoding_scratch.hpp"
#include "mymyr/encoding/detail/goal_bounds.hpp"
#include "mymyr/encoding/detail/horizon.hpp"
#include "mymyr/encoding/detail/node_bounds.hpp"
#include "mymyr/cuda/lifted.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/rl/task_arrays.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace mymyr::cuda
{
void literal_slots(const EncodingAcquisition& context, cudaStream_t stream, const DeviceLiteralInput& input, u8* kinds,
                   i32* slots, u64* status)
{
    check(detail::launch_literal_slots(context.view, input, kinds, slots, status, stream), "literal slot lookup");
}

void literal_slots(const EncodingAcquisition& context, const DeviceLiteralInput& input, u8* kinds, i32* slots,
                   u64* status)
{
    literal_slots(context, context.stream(), input, kinds, slots, status);
}

void literal_masks(const EncodingAcquisition& context, const DeviceLiteralInput& input,
                   const DeviceLiteralPlacement& placement, const DeviceLiteralMasks& output)
{
    check(detail::launch_literal_masks(context.view, input, placement, output, context.stream()),
          "literal masks");
}

namespace
{
u64 add(u64 a, u64 b)
{
    if (b > std::numeric_limits<u64>::max() - a)
        throw std::overflow_error("mymyr: encoding: byte size overflow");
    return a + b;
}
u64 mul(u64 a, u64 b)
{
    if (b && a > std::numeric_limits<u64>::max() / b)
        throw std::overflow_error("mymyr: encoding: size product overflow");
    return a * b;
}
u64 round_up(u64 n) { return add(n, 63) & ~u64{63}; }
/// The flags at the front of the scratch, cleared with the scanned totals before each batch.
constexpr u64 k_flag_bytes = 64;

void finish_use(const std::shared_ptr<LastUse>& last, cudaStream_t stream) noexcept
{
    if (!last)
        return;
    try { last->record(stream); }
    catch (...) { cleanup_wait(stream); }
}

void refuse_capture(cudaStream_t stream)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &status), "cudaStreamIsCapturing");
    if (status != cudaStreamCaptureStatusNone)
        throw std::invalid_argument(
            "mymyr: encoding: acquire outside a stream capture and hold the acquisition through the last replay");
}

/// Throws std::invalid_argument for an encoder whose batches the device does not encode: a schema it does not encode
/// (DeviceEncoder::check_schema).
void check_encodes(const encoding::FlatEncoder& encoder)
{
    DeviceEncoder::check_schema(encoder.schema());
}

[[noreturn]] void not_an_extension(const std::string& why)
{
    throw std::invalid_argument("mymyr: encoding: the grown context is not an extension of the uploaded one: " + why);
}
void check_extension(const encoding::EncodingContext& current, const encoding::EncodingContext& grown)
{
    if (grown.schema().fingerprint() != current.schema().fingerprint())
        not_an_extension("the schema differs");
    if (grown.max_arity() != current.max_arity())
        not_an_extension("the widest relation differs");
    if (grown.table().size() < current.table().size())
        not_an_extension("it has fewer instances");
    for (const rl::ArrayInfo& a : current.arrays().arrays())
    {
        const rl::ArrayInfo* b = grown.arrays().find(a.name);
        if (!b || b->dtype != a.dtype || b->elements() < a.elements())
            not_an_extension("the array " + a.name.str() + " is missing or shorter");
        if (std::memcmp(current.arrays().data(a), grown.arrays().data(*b), mul(a.elements(), rl::dtype_bytes(a.dtype))))
            not_an_extension("the array " + a.name.str() + " differs in the rows of the uploaded instances");
    }
}

/// The facts of a context that its calls with links need (EncodingFacts::linked), and for a definition whose every call
/// is one, those of its inputs and collections. Adds the evaluation mode of the states it reads derived atoms of to the
/// `modes` of the instances.
void link_facts(const encoding::EncodingContext& host, detail::EncodingFacts& facts, std::vector<u32>& modes)
{
    namespace ed = encoding::detail;
    const encoding::SpecProgram& program = *host.program();
    const ed::CustomView view = host.link_view();
    facts.link_row_words.assign(view.num_inputs, 0);
    if (!program.has_links() && host.link_words().empty())
        return;
    GraphBounds& bounds = facts.bounds;
    const ed::NodeTables tables = ed::node_tables(view);
    // LinkLayout, and at most link_words() of the parts of a graph
    facts.link_graph_words = tables.num_cells + view.num_inputs + 3u + 3u;
    facts.link_action_words = 3u;
    for (u32 k = 0; k < tables.num_cells; ++k)
    {
        const ed::NodeCell& cell = tables.cells[k];
        if (cell.kind != static_cast<u32>(ed::NodeCellKind::Facts) || cell.input == ed::k_no_node_input)
            continue;
        ++facts.link_graph_words;
        ++(cell.input == ed::k_action_input ? facts.link_action_words : facts.link_row_words[cell.input]);
    }
    for (u32 k = 0; k < view.num_inputs; ++k)
        if (std::ranges::any_of(program.inputs[k].fields, [](const encoding::SpecProgram::Field& f)
                                { return f.type == encoding::FieldType::TaggedBinding; }))
            facts.link_row_words[k] += 2u;
    // the distinct rows of an input, and the kin arrays over them and over the rows they name
    u64 sorted = 0;
    const ed::CustomCells cells = ed::custom_cells(view, 0);
    for (u32 c = 0; c < cells.count; ++c)
    {
        const ed::CustomCell& cell = cells.cells[c];
        const auto op = static_cast<ed::CustomOp>(cell.op);
        const bool kin = op == ed::CustomOp::Siblings || op == ed::CustomOp::Cousins;
        if (kin || op == ed::CustomOp::Distinct || op == ed::CustomOp::DistinctActions)
            sorted |= u64{1} << cell.operand;
        if (kin)
            facts.kin_nodes |= u64{1} << tables.columns(cell.operand)[cell.a].to;
    }
    for (u32 k = 0; k < view.num_inputs; ++k)
        facts.link_row_words[k] += ((sorted >> k) & 1u ? 3u : 0u) + ((facts.kin_nodes >> k) & 1u ? 5u : 0u);
    for (const ed::MaskExpression& e : host.schema().nodes().expressions)
        for (u32 t = 0; t < e.num_terms && (e.flags & ed::k_mask_derived) != 0; ++t)
        {
            const auto source = static_cast<ed::MaskSource>(e.terms[t] & 7u);
            const u32 index = e.terms[t] >> ed::k_term_index_shift, low = (1u << ed::k_term_column_bits) - 1u;
            if (source == ed::MaskSource::States)
                facts.state_columns.emplace_back(index & low, (index >> ed::k_term_column_bits) & low);
            facts.after_derived = facts.after_derived || source == ed::MaskSource::After;
        }
    std::ranges::sort(facts.state_columns);
    facts.state_columns.erase(std::ranges::unique(facts.state_columns).begin(), facts.state_columns.end());
    if (!facts.state_columns.empty() || facts.after_derived)
        for (u32 i = 0; i < modes.size(); ++i)
            if (const u32 words = ed::instance_view(host.view(), i).derived_words)
            {
                // the context has their width only when the encoded states need theirs
                facts.derived_words = std::max(facts.derived_words, words);
                modes[i] |= 1u << detail::k_link_evaluation_mode;
            }
    if (!program.has_links())
        return;
    bounds.custom = bounds.custom_inputs = true;
    bounds.collections = view.num_collections;
    bounds.node_cells = view.num_node_cells;
    for (u32 i = 0; i < modes.size(); ++i)
        bounds.custom_cells = std::max<u64>(bounds.custom_cells, ed::custom_cells(view, i).count);
    for (u32 k = 0; k < view.num_inputs; ++k)
    {
        const u32* row = view.inputs + u64{k} * ed::k_input_columns;
        ed::InputView in{};
        in.kind = row[ed::k_input_kind];
        in.arity = row[ed::k_input_arity];
        in.keep_last = row[ed::k_input_keep_last];
        in.num_fields = row[ed::k_input_fields];
        facts.inputs.push_back(in);
    }
}

/// The facts of a context (detail::EncodingFacts). With `ctx`, the axioms of the instances whose graphs read derived
/// atoms are exported and uploaded, those of `previous` (the facts of a context this one extends) reused; without it
/// only their sizes are computed, which needs no export.
std::shared_ptr<detail::EncodingFacts> context_facts(const encoding::EncodingContext& host, const ContextPtr& ctx = {},
                                                     const detail::EncodingFacts* previous = nullptr)
{
    namespace ed = encoding::detail;
    const auto v = host.view();
    const encoding::EncodingSchema& schema = host.schema();
    auto out = std::make_shared<detail::EncodingFacts>();
    detail::EncodingFacts& facts = *out;
    facts.derived_words = host.max_derived_words();
    facts.label_width = host.table().label_width();
    facts.numeric_table = host.table().numeric();
    facts.numeric_axioms = host.numeric_axioms();
    GraphBounds& bounds = facts.bounds;
    const bool levels = schema.has_subgoals();
    const bool history = schema.has_history();
    bounds.levels = levels ? schema.options().max_goal_level +
                               (schema.options().repeated_literals == encoding::RepeatedLiterals::Highest ? 1u : 0u)
                           : 0;
    bounds.history = history;
    bounds.numeric_words = host.table().numeric_words();
    bounds.schemas = v.num_schemas;
    bounds.variable_inputs = schema.reads_actions() || schema.has_horizon();
    const u32 instances = host.table().size();
    std::vector<u32> modes(instances, 0);
    for (u32 i = 0; i < instances; ++i)
    {
        const ed::InstanceView inst = ed::instance_view(v, i);
        facts.widths.push_back(schema.has_horizon() ? ed::GraphWidth{} : ed::graph_width(inst));
        bounds.cells = std::max<u64>(bounds.cells, std::max(inst.num_cells, inst.num_row_cells));
        if (schema.stores_numeric_values())
            bounds.numeric = std::max<u64>(bounds.numeric, ed::numeric_slot_count(inst));
        bounds.words = std::max<u64>(bounds.words, std::max(inst.words, inst.derived_words));
        bounds.state_words = std::max<u64>(bounds.state_words, inst.words);
        bounds.derived_words = std::max<u64>(bounds.derived_words, inst.derived_words);
        // subgoal layers over derived slots read derived atoms under every goal mode (evaluation modes 3 to 5)
        const bool layer_reads = levels && (inst.needs_derived & ed::k_needs_row_goal_derived) != 0;
        facts.reads_derived_layers = facts.reads_derived_layers || layer_reads;
        if (v.previous)
        {
            facts.reads_previous_derived_layers =
                facts.reads_previous_derived_layers || (levels && ed::reads_previous_derived(inst, true, false, true));
            for (u32 m = 0; m < 3; ++m)
                facts.reads_previous_derived[m] =
                    facts.reads_previous_derived[m] || ed::reads_previous_derived(inst, m != 0, m == 2, false);
        }
        for (u32 m = 0; m < 3; ++m)
        {
            const bool goal_reads = ed::reads_derived(inst, m != 0, m == 2);
            facts.reads_derived[m] = facts.reads_derived[m] || goal_reads;
            // the axioms of an instance whose definition reads derived atoms of the previous state alone, too
            const bool evaluated =
                goal_reads || (v.previous && ed::reads_previous_derived(inst, m != 0, m == 2, false));
            if (evaluated)
                modes[i] |= 1u << m;
            if (evaluated || layer_reads)
                modes[i] |= 1u << (m + 3);
        }
        // Cell scratch covers every optional lane combination. Fixed-row output bounds omit expansion tuples,
        // whose count belongs to the input, and the constant literals of the rows (bounded per literal below).
        const bool actions = schema.options().include_actions;
        for (const auto& [row_goals, fixed] :
             {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}, std::pair{true, true}})
        {
            const ed::CellList list = ed::cell_list(inst, row_goals, actions, levels, history, fixed);
            const ed::GoalBounds goals = ed::goal_bounds(schema, inst, row_goals, actions, levels, history, fixed);
            u64 tuples = goals.graph.tuples, args = goals.graph.args;
            u64 step_nodes = 0, step_tuples = 0, step_args = 0, step_targets = 0;
            u64 action_arity = 0;  // the widest history action cell
            u32 action_node = 0;   // what the tuples of such a cell start with (Cell::node)
            bool nullary = goals.graph.nullary;
            for (u32 c = 0; c < list.count; ++c)
            {
                const ed::Cell& cell = list.cells[c];
                if (ed::is_history_action_op(cell.op))
                {
                    // a step has at most one action, in one of the cells: the widest bounds it (after the loop)
                    if (cell.a < cell.b)
                    {
                        action_arity = std::max<u64>(action_arity, cell.arity);
                        action_node = std::max(action_node, cell.node);
                        nullary = nullary || cell.logical_arity == 0;
                    }
                    continue;
                }
                if (ed::is_history_order_op(cell.op))
                {
                    // a pair of steps per step after the first, without a target
                    step_tuples = add(step_tuples, 1);
                    step_args = add(step_args, cell.arity);
                    continue;
                }
                if (ed::is_history_op(cell.op))
                {
                    // every step of a row may have a tuple for each slot of the cell
                    const u64 n = cell.b - cell.a;
                    step_tuples = add(step_tuples, n);
                    step_args = add(step_args, mul(n, cell.arity));
                    step_nodes = add(step_nodes, ed::history_cell_nodes(cell) ? n : 0);
                    step_targets = add(step_targets, cell.node == ed::k_own_target ? n : 0);
                    nullary = nullary || (ed::cell_present(cell, static_cast<u32>(n)) && cell.logical_arity == 0);
                    continue;
                }
                if (ed::is_action_op(cell.op))
                {
                    // the ground actions without parameters are over the auxiliary entity when they have no node
                    nullary = nullary || (cell.node == 0 && cell.logical_arity == 0);
                    continue;
                }
                if (ed::is_goal_op(cell.op) || ed::is_horizon_op(cell.op))
                    continue;
                const u64 n = cell.b - cell.a;
                tuples = add(tuples, n);
                args = add(args, mul(n, cell.arity));
                nullary = nullary || (ed::cell_present(cell, static_cast<u32>(n)) && cell.logical_arity == 0);
            }
            if (action_arity != 0)
            {
                step_nodes = add(step_nodes, action_node != 0 ? 1 : 0);
                step_tuples = add(step_tuples, 1);
                step_args = add(step_args, action_arity);
                step_targets = add(step_targets, action_node == ed::k_own_target ? 1 : 0);
            }
            // objects, the auxiliary entity, one entity per goal or subgoal node and one per predicate virtual node
            const u64 entities = add(add(inst.num_objects, nullary && inst.nullary_auxiliary ? 1 : 0),
                                     add(goals.graph.nodes, inst.num_virtual));
            bounds.entities = std::max(bounds.entities, entities);
            bounds.tuples = std::max(bounds.tuples, tuples);
            bounds.args = std::max(bounds.args, args);
            bounds.targets = std::max(bounds.targets, goals.graph.targets);
            bounds.cells = std::max<u64>(bounds.cells, list.count);
            // a history step has an entity, and one more per tuple of a history cell with nodes
            bounds.step_entities = std::max(bounds.step_entities, add(history ? 1 : 0, step_nodes));
            bounds.step_tuples = std::max(bounds.step_tuples, step_tuples);
            bounds.step_args = std::max(bounds.step_args, step_args);
            bounds.step_targets = std::max(bounds.step_targets, step_targets);
            // a constant literal goes to the goal cells of its predicate, sign and level
            bounds.constant_entities = std::max(bounds.constant_entities, goals.literal.nodes);
            bounds.constant_tuples = std::max(bounds.constant_tuples, goals.literal.tuples);
            bounds.constant_args = std::max(bounds.constant_args, goals.literal.args);
            bounds.constant_targets = std::max(bounds.constant_targets, goals.literal.targets);
            bounds.constant_auxiliary = bounds.constant_auxiliary || (goals.literal.nullary && inst.nullary_auxiliary);
        }
    }
    // a custom schema's definition, or a preset's history run as declarations: its cells over the facts of an instance
    // are bounded by the instance's slot ranges and static rows, its cells over inputs and its collections by a call's
    // inputs. The totals of a call with links are 64-bit: its cells have no bounds here
    if (host.program())
        link_facts(host, facts, modes);
    if (host.program() && !host.program()->has_links())
    {
        const ed::CustomView custom = host.custom_view();
        facts.declared = host.declares_history();
        bounds.custom = true;
        bounds.collections = custom.num_collections;
        facts.item_tuples.assign(custom.num_inputs, 0);
        facts.item_args.assign(custom.num_inputs, 0);
        facts.item_targets.assign(custom.num_inputs, 0);
        facts.item_nodes.assign(custom.num_inputs, 0);
        facts.item_node_targets.assign(custom.num_inputs, 0);
        std::vector<u64> item_tuples(custom.num_inputs), item_args(custom.num_inputs), item_targets(custom.num_inputs);
        // the expressions and node cells of a definition: the bound of an item is that of one item of each input
        const ed::NodeTables tables = custom.nodes ? ed::node_tables(custom) : ed::NodeTables{};
        std::vector<ed::InputView> one(custom.num_inputs, ed::InputView{});
        for (ed::InputView& input : one)
            input.extent = input.keep_last = 1;
        const auto one_action = [](const u32*, u32) { return u64{0}; };  // counted in 64 bits (variable_inputs)
        bounds.node_cells = custom.num_node_cells;
        // the entries of the totals that a constant literal of a row adds, by its level, predicate and sign
        std::map<std::tuple<i32, u32, u32>, u64> constants;
        const auto constant = [&constants](const ed::MaskExpression& e, u64 entries)
        {
            if (const i32 level = ed::literal_level(e); level >= 0)
            {
                u64& total = constants[{level, e.predicate, e.flags & ed::k_mask_negative}];
                total = add(total, entries);
            }
        };
        for (u32 k = 0; k < tables.num_cells; ++k)
        {
            const ed::NodeCell& cell = tables.cells[k];
            // a node is an entity and an entry of its set
            if (cell.kind == static_cast<u32>(ed::NodeCellKind::Facts))
                constant(tables.expressions[tables.parts[cell.first_part].expression],
                         (cell.block == static_cast<u32>(ed::NodeBlock::Own) ? 2u : 0u) +
                             (cell.targets != 0 ? 1u : 0u));
        }
        for (u32 i = 0; i < instances; ++i)
        {
            const ed::CustomCells cells = ed::custom_cells(custom, i);
            bounds.custom_cells = std::max<u64>(bounds.custom_cells, cells.count);
            u64 tuples = 0, args = 0;
            std::ranges::fill(item_tuples, 0);
            std::ranges::fill(item_args, 0);
            std::ranges::fill(item_targets, 0);
            for (u32 c = 0; c < cells.count; ++c)
            {
                const ed::CustomCell& cell = cells.cells[c];
                const auto op = static_cast<ed::CustomOp>(cell.op);
                if (op == ed::CustomOp::Actions)
                    continue;
                if (op == ed::CustomOp::Expression)
                {
                    const ed::MaskExpression& e = tables.expressions[cell.operand];
                    const u64 n = ed::expression_bound(ed::instance_view(v, i), e, false);
                    u64& to = e.input == ed::k_no_node_input ? tuples : item_tuples[e.input];
                    u64& to_args = e.input == ed::k_no_node_input ? args : item_args[e.input];
                    to = add(to, n);
                    to_args = add(to_args, mul(n, cell.arity));
                    if (i == 0)
                        constant(e, 1 + u64{cell.arity});
                    continue;
                }
                if (op == ed::CustomOp::Rows || op == ed::CustomOp::Items || op == ed::CustomOp::Pairs)
                {
                    if (i == 0)
                        facts.input_cells.push_back(cell);
                    continue;
                }
                if (ed::is_item_op(cell.op))
                {
                    // per retained item: the literals of the cell's slot range, or one action
                    const u64 n = op == ed::CustomOp::ItemLiterals ? cell.b - cell.a : 1u;
                    item_tuples[cell.operand] = add(item_tuples[cell.operand], n);
                    item_args[cell.operand] = add(item_args[cell.operand], mul(n, cell.arity));
                    if (ed::cell_info(custom, cell).target_group != ed::k_no_target_group)
                        item_targets[cell.operand] = add(item_targets[cell.operand], n);
                    continue;
                }
                tuples = add(tuples, cell.b - cell.a);
                args = add(args, mul(cell.b - cell.a, cell.arity));
            }
            u64 nodes = 0, targets = 0;
            std::vector<u64> item_nodes(custom.num_inputs, 0), item_node_targets(custom.num_inputs, 0);
            for (u32 k = 0; k < tables.num_cells; ++k)
            {
                const ed::NodeCell& cell = tables.cells[k];
                const u64 n = ed::node_cell_bound(custom, ed::instance_view(v, i), cell, one.data(), false, one_action);
                const bool graph = cell.input == ed::k_no_node_input;
                u64& of_nodes = graph ? nodes : item_nodes[cell.input];
                u64& of_targets = graph ? targets : item_node_targets[cell.input];
                of_nodes = add(of_nodes, cell.block == static_cast<u32>(ed::NodeBlock::Own) ? n : 0);
                of_targets = add(of_targets, cell.targets != 0 ? n : 0);
            }
            bounds.custom_nodes = std::max(bounds.custom_nodes, nodes);
            bounds.custom_targets = std::max(bounds.custom_targets, targets);
            for (u32 k = 0; k < custom.num_inputs; ++k)
            {
                facts.item_nodes[k] = std::max(facts.item_nodes[k], item_nodes[k]);
                facts.item_node_targets[k] = std::max(facts.item_node_targets[k], item_node_targets[k]);
                facts.item_tuples[k] = std::max(facts.item_tuples[k], item_tuples[k]);
                facts.item_args[k] = std::max(facts.item_args[k], item_args[k]);
                facts.item_targets[k] = std::max(facts.item_targets[k], item_targets[k]);
            }
            bounds.custom_tuples = std::max(bounds.custom_tuples, tuples);
            bounds.custom_args = std::max(bounds.custom_args, args);
        }
        for (u32 k = 0; k < custom.num_inputs; ++k)
        {
            const u32* row = custom.inputs + u64{k} * ed::k_input_columns;
            ed::InputView in{};
            in.kind = row[ed::k_input_kind];
            in.arity = row[ed::k_input_arity];
            in.keep_last = row[ed::k_input_keep_last];
            in.num_fields = row[ed::k_input_fields];
            facts.inputs.push_back(in);
        }
        for (u32 k = 0; k < custom.num_collections; ++k)
            facts.collection_inputs.push_back(
                custom.collections[u64{k} * ed::k_collection_columns + ed::k_collection_input]);
        const auto counted = [](u64 n) { return n != 0; };
        bounds.custom_inputs =
            !facts.input_cells.empty() ||
            std::ranges::any_of(facts.collection_inputs, [](u32 input) { return input != ed::k_no_node_input; }) ||
            std::ranges::any_of(facts.item_tuples, counted) || std::ranges::any_of(facts.item_nodes, counted) ||
            std::ranges::any_of(facts.item_node_targets, counted);
        for (const auto& [key, entries] : constants)
            bounds.constant_custom = std::max(bounds.constant_custom, entries);
    }
    if (!facts.derived_words ||
        std::ranges::all_of(modes, [](u32 evaluated) { return evaluated == 0; }))
        return out;
    facts.axioms.resize(instances);
    for (u32 i = 0; i < instances; ++i)
    {
        auto& axioms = facts.axioms[i];
        axioms.modes = modes[i];
        if (!axioms.modes)
            continue;
        if (previous && i < previous->axioms.size() && previous->axioms[i].modes == axioms.modes &&
            (previous->axioms[i].task || !previous->axioms[i].refusal.empty() || !ctx))
        {
            axioms = previous->axioms[i];
            if (axioms.refusal.empty())
                facts.axiom_view_words = std::max(facts.axiom_view_words, axioms.view_words);
            continue;
        }
        const Task& task = *host.table().instance(i).task;
        for (const auto& st : task.compiled().strata)
            for (const auto& a : st.axioms)
                if (!a.body.npre.empty() || !a.body.nchecks.empty())
                    axioms.refusal = "an axiom reads numeric values, which the device does not evaluate: pass derived "
                                     "words";
                else if (a.body.total > lifted::k_max_depth || a.body.steps.size() > lifted::k_max_depth)
                    axioms.refusal = "the axiom body exceeds the device matcher limits: pass derived words";
        axioms.ow = host.table().instance(i).ow;
        if (!(axioms.ow <= 8 || axioms.ow == 12 || axioms.ow == 16 || axioms.ow == 24 || axioms.ow == 32))
            axioms.refusal = "the axiom object bitsets exceed the device limits: pass derived words";
        if (!axioms.refusal.empty())
            continue;
        axioms.view_words = mul(rl::device_view_rows(task), axioms.ow);
        facts.axiom_view_words = std::max(facts.axiom_view_words, axioms.view_words);
        if (!ctx)
            continue;
        auto bundle = std::make_shared<const rl::ArrayBundle>(rl::device_table_arrays(task));
        const auto view = rl::task_view(*bundle);
        if (view.ow != axioms.ow || mul(view.view_rows, view.ow) != axioms.view_words)
            throw std::logic_error("mymyr: encoding: an instance's exported view differs from its sizing");
        for (u32 a = 0; a < view.n_axioms; ++a)
            axioms.fc = axioms.fc || rl::dev::device_fc(rl::dev::axiom_matcher_flags(view, a), rl::dev::MatchOrder::Free);
        axioms.fc = axioms.fc && axioms.ow <= lifted::k_max_fc_ow;
        axioms.reads = detail::axiom_reads(task.compiled());
        axioms.task = DeviceTask::upload(ctx, std::move(bundle));
    }
    // the launches of each evaluation mode: one per object-bitset width of its evaluated instances, and one that only
    // flags the rows of refused instances when there is none
    for (u32 m = 0; m < detail::k_evaluation_modes; ++m)
    {
        bool refused = false;
        for (const auto& axioms : facts.axioms)
        {
            if (!((axioms.modes >> m) & 1u))
                continue;
            if (!axioms.refusal.empty())
            {
                refused = true;
                continue;
            }
            const auto it = std::ranges::find(facts.class_ow[m], axioms.ow);
            if (it == facts.class_ow[m].end())
            {
                facts.class_ow[m].push_back(axioms.ow);
                facts.class_fc[m].push_back(axioms.fc ? 1 : 0);
            }
            else if (axioms.fc)
                facts.class_fc[m][static_cast<usize>(it - facts.class_ow[m].begin())] = 1;
        }
        if (refused && facts.class_ow[m].empty())
        {
            facts.class_ow[m].push_back(1);
            facts.class_fc[m].push_back(0);
        }
    }
    return out;
}

/// The instances' lifted::EncodingAxiomInstance records followed by their reads, as uploaded: the bytes into `staging`
/// (null: only the size) with the reads at device address `device`.
u64 axiom_records(const detail::EncodingFacts& facts, std::byte* staging, const std::byte* device)
{
    const u64 head = round_up(mul(facts.axioms.size(), sizeof(lifted::EncodingAxiomInstance)));
    u64 at = head;
    for (u64 i = 0; i < facts.axioms.size(); ++i)
    {
        const auto& axioms = facts.axioms[i];
        lifted::EncodingAxiomInstance record;
        record.modes = axioms.modes;
        record.refused = axioms.modes && !axioms.refusal.empty() ? 1 : 0;
        if (axioms.task)
        {
            record.view = axioms.task->view();
            if (!axioms.reads.empty())
            {
                record.reads = reinterpret_cast<const u64*>(device + at);
                if (staging)
                    std::memcpy(staging + at, axioms.reads.data(), axioms.reads.size() * sizeof(u64));
                at = add(at, mul(axioms.reads.size(), sizeof(u64)));
            }
        }
        if (staging)
            std::memcpy(staging + i * sizeof(record), &record, sizeof(record));
    }
    return at;
}
/// The steps of a row's history a worst case allows: those of the longest history given, at most history_max_steps.
/// With `strict`, a schema that encodes every step needs the longest history.
u64 history_steps_of(const encoding::EncodingSchema& schema, u64 history_steps, bool strict)
{
    if (!schema.has_history())
        return 0;
    const std::optional<u32> limit = schema.options().history_max_steps;
    if (limit)
        return history_steps ? std::min<u64>(history_steps, *limit) : *limit;
    if (history_steps == 0 && strict)
        throw std::invalid_argument(
            "mymyr: encoding: the schema encodes every history step: give the most steps one row's history has");
    return history_steps;
}
BatchShape worst_shape(u64 graphs, const GraphBounds& bounds, u64 steps, u64 constants = 0)
{
    const u64 constant_entities =
        constants ? add(mul(constants, bounds.constant_entities), bounds.constant_auxiliary ? 1 : 0) : 0;
    return {graphs,
            mul(graphs, add(add(bounds.entities, mul(steps, bounds.step_entities)), constant_entities)),
            mul(graphs, add(add(bounds.args, mul(steps, bounds.step_args)), mul(constants, bounds.constant_args))),
            mul(graphs, add(add(bounds.targets, mul(steps, bounds.step_targets)),
                            mul(constants, bounds.constant_targets))),
            mul(graphs, steps), mul(graphs, bounds.numeric)};
}
}  // namespace

EncodingAcquisition::EncodingAcquisition(encoding::detail::ContextView v, std::shared_ptr<const DeviceBuffer> gen,
                                         u64 n, std::shared_ptr<LastUse> last, cudaStream_t stream)
    : view(v), generation(std::move(gen)), number(n), m_last(std::move(last)), m_stream(stream)
{
}
EncodingAcquisition::EncodingAcquisition(EncodingAcquisition&& other) noexcept
    : view(other.view), generation(std::move(other.generation)), number(other.number),
      m_facts(std::move(other.m_facts)), m_owner(other.m_owner), m_last(std::move(other.m_last)), m_stream(other.m_stream)
{
}
EncodingAcquisition::~EncodingAcquisition()
{
    finish_use(m_last, m_stream);
    if (m_facts)
        for (const auto& axioms : m_facts->axioms)
            if (axioms.task)
                try { axioms.task->release(m_stream, m_last); }
                catch (...) { cleanup_wait(m_stream); }
}

std::shared_ptr<DeviceEncodingContext> DeviceEncodingContext::upload(ContextPtr ctx,
    std::shared_ptr<const encoding::EncodingContext> host, cudaStream_t stream)
{
    if (!ctx || !host)
        throw std::invalid_argument("mymyr: encoding: a device context needs a device context and a host context");
    return create(std::move(ctx), std::move(host), false, stream);
}
std::shared_ptr<DeviceEncodingContext> DeviceEncodingContext::create(ContextPtr ctx,
    std::shared_ptr<const encoding::EncodingContext> host, bool facts, cudaStream_t stream)
{
    DeviceGuard guard(ctx->device());
    auto out = std::shared_ptr<DeviceEncodingContext>(new DeviceEncodingContext(std::move(ctx), host));
    out->copy(host, stream ? stream : out->m_ctx->stream(), facts);
    return out;
}
DeviceEncodingContext::DeviceEncodingContext(ContextPtr ctx, std::shared_ptr<const encoding::EncodingContext> host)
    : m_ctx(std::move(ctx)), m_host(std::move(host))
{
}
DeviceEncodingContext::~DeviceEncodingContext()
{
    detail::RelaxedCaptureScope capture_mode;
    if (m_generation)
    {
        cleanup_wait(m_staging.ready);
        for (const Staging& x : m_retired)
            cleanup_wait(x.ready);
    }
}
void DeviceEncodingContext::copy(const std::shared_ptr<const encoding::EncodingContext>& host, cudaStream_t stream,
                                 bool with_facts)
{
    std::erase_if(m_retired, [](const Staging& x) { return x.ready.done(); });
    m_retired.reserve(m_retired.size() + 1);
    // the instances a refresh adds are exported and uploaded; the others keep their uploads
    std::shared_ptr<detail::EncodingFacts> facts = with_facts ? context_facts(*host, m_ctx, m_facts.get()) : nullptr;
    const u64 context_bytes = host->arrays().bytes();
    const u64 records_at = round_up(context_bytes);
    const u64 axiom_bytes = facts && !facts->axioms.empty() ? round_up(axiom_records(*facts, nullptr, nullptr)) : 0;
    const u64 relation_bytes = facts ? mul(host->schema().schema_relations().size(), sizeof(i32)) : 0;
    const u64 links_at = round_up(add(axiom_bytes, relation_bytes));
    const u64 link_bytes = facts ? host->link_words().size_bytes() : 0;
    const u64 record_bytes = link_bytes ? add(links_at, link_bytes) : add(axiom_bytes, relation_bytes);
    auto staging = m_ctx->lease_pinned(1, record_bytes ? add(records_at, record_bytes) : context_bytes);
    std::memcpy(staging.data(0), host->arrays().block(), context_bytes);
    auto block = std::make_shared<DeviceBuffer>(m_ctx, context_bytes);
    if (record_bytes)
    {
        facts->axiom_block = std::make_shared<DeviceBuffer>(m_ctx, record_bytes);
        if (axiom_bytes)
            (void)axiom_records(*facts, static_cast<std::byte*>(staging.data(0)) + records_at,
                                static_cast<const std::byte*>(facts->axiom_block->data()));
        if (relation_bytes)
        {
            std::memcpy(static_cast<std::byte*>(staging.data(0)) + records_at + axiom_bytes,
                        host->schema().schema_relations().data(), relation_bytes);
            facts->schema_relations = reinterpret_cast<const i32*>(
                static_cast<const std::byte*>(facts->axiom_block->data()) + axiom_bytes);
        }
        if (link_bytes)
            std::memcpy(static_cast<std::byte*>(staging.data(0)) + records_at + links_at, host->link_words().data(),
                        link_bytes);
    }
    Event allocated;
    allocated.record(m_ctx->stream());
    allocated.wait_on(stream);
    auto last = std::make_shared<LastUse>(m_ctx->device());
    block->track(last);
    if (record_bytes)
        facts->axiom_block->track(last);
    Event ready;
    try
    {
        copy_pinned(block->data(), staging.data(0), block->size(), cudaMemcpyHostToDevice, stream);
        if (record_bytes)
            copy_pinned(facts->axiom_block->data(), static_cast<std::byte*>(staging.data(0)) + records_at, record_bytes,
                        cudaMemcpyHostToDevice, stream);
        last->record(stream);
        ready.record(stream);
    }
    catch (...)
    {
        cleanup_wait(stream);
        throw;
    }
    m_view = host->view(static_cast<const std::byte*>(block->data()));
    if (facts)
    {
        facts->custom = host->custom_view(static_cast<const std::byte*>(block->data()));
        facts->linked = facts->custom;
        if (link_bytes)
        {
            facts->linked.nodes =
                reinterpret_cast<const u32*>(static_cast<const std::byte*>(facts->axiom_block->data()) + links_at);
            facts->linked.num_node_cells = host->link_view().num_node_cells;
        }
    }
    m_block = std::move(block);
    if (m_generation)
        m_retired.push_back(std::move(m_staging));
    m_staging = {std::move(ready), std::move(staging)};
    m_host = host;
    m_facts = std::move(facts);
    m_uses.clear();
    ++m_generation;
}
bool DeviceEncodingContext::refresh(std::shared_ptr<const encoding::EncodingContext> grown, cudaStream_t stream)
{
    if (!grown)
        throw std::invalid_argument("mymyr: encoding: a refresh needs a host context");
    std::lock_guard lock(m_mutex);
    check_extension(*m_host, *grown);
    if (grown->table().size() == m_host->table().size())
        return false;
    DeviceGuard guard(m_ctx->device());
    copy(grown, stream ? stream : m_ctx->stream(), m_facts != nullptr);
    return true;
}
std::shared_ptr<const encoding::EncodingContext> DeviceEncodingContext::host() const
{
    std::lock_guard lock(m_mutex);
    return m_host;
}
u32 DeviceEncodingContext::num_instances() const
{
    std::lock_guard lock(m_mutex);
    return m_host->table().size();
}
u64 DeviceEncodingContext::bytes() const
{
    std::lock_guard lock(m_mutex);
    return m_block->size();
}
u64 DeviceEncodingContext::generation() const
{
    std::lock_guard lock(m_mutex);
    return m_generation;
}
EncodingAcquisition DeviceEncodingContext::acquire(cudaStream_t stream, std::shared_ptr<LastUse> use) const
{
    std::lock_guard lock(m_mutex);
    DeviceGuard guard(m_ctx->device());
    if (!stream)
        stream = m_ctx->stream();
    refuse_capture(stream);
    m_staging.ready.wait_on(stream);
    auto& last = m_uses[stream];
    if (use ? last != use : !last)
    {
        last = use ? std::move(use) : std::make_shared<LastUse>(m_ctx->device());
        m_block->track(last);
        if (m_facts && m_facts->axiom_block)
            m_facts->axiom_block->track(last);
    }
    EncodingAcquisition held(m_view, m_block, m_generation, last, stream);
    held.m_facts = m_facts;
    held.m_owner = this;
    if (m_facts)
        for (const auto& axioms : m_facts->axioms)
            if (axioms.task)
                (void)axioms.task->acquire(stream);
    return held;
}
void DeviceEncodingContext::release(cudaStream_t stream) const
{
    std::lock_guard lock(m_mutex);
    m_uses.erase(stream ? stream : m_ctx->stream());
}
std::vector<std::byte> DeviceEncodingContext::download(cudaStream_t stream) const
{
    const WaitScope scope("DeviceEncodingContext::download");
    auto lease = acquire(stream);
    DeviceGuard guard(m_ctx->device());
    if (!stream)
        stream = m_ctx->stream();
    std::vector<std::byte> out(lease.generation->size());
    auto staging = m_ctx->lease_pinned(1, out.size());
    copy_pinned(staging.data(0), lease.generation->data(), out.size(), cudaMemcpyDeviceToHost, stream);
    wait(stream, "the encoding context's arrays");
    std::memcpy(out.data(), staging.data(0), out.size());
    return out;
}

DeviceCollationBatch collation_batch(const encoding::FlatEncoder& encoder, const encoding::FlatBuffers& arrays,
                                     const encoding::FlatSizes* sizes, u64 graphs,
                                     const encoding::StaticSizes* static_sizes, const encoding::StaticShape& statics)
{
    check_encodes(encoder);
    const auto& schema = encoder.schema();
    DeviceCollationBatch batch;
    batch.arrays = arrays;
    batch.sizes = sizes;
    batch.static_sizes = static_sizes;
    batch.static_capacities = statics;
    batch.graphs = graphs;
    batch.relations = schema.num_relations();
    batch.schema_fingerprint = schema.fingerprint();
    batch.table_fingerprint = encoder.table_fingerprint();
    batch.layout = schema.options().layout;
    batch.index = schema.options().index;
    batch.shared_statics = schema.shared_statics();
    batch.static_relations = schema.static_relations().size();
    batch.instances = encoder.table().size();
    batch.stored = output_arrays(schema);
    batch.max_goal_level = schema.options().max_goal_level;
    batch.history = schema.options().history;
    batch.numeric_relations = schema.has_numeric() ? schema.num_relations() - schema.first_numeric_relation() : 0;
    if (schema.custom() && !schema.spec()->collections.empty())
        batch.program = schema.spec().get();
    return batch;
}

OutputArrays output_arrays(const encoding::EncodingSchema& schema)
{
    OutputArrays arrays;
    arrays.entity_arrays = !schema.implicit_entity_arrays();
    arrays.counts = schema.emits_relations() && schema.emits_counts();
    arrays.goal_complete = schema.has_goal_complete();
    arrays.targets = schema.has_targets();
    arrays.history = schema.has_history();
    arrays.numeric = schema.stores_numeric_values();
    arrays.numeric_dtype = arrays.numeric ? schema.options().numeric_dtype : encoding::NumericDtype::F32;
    arrays.relations = schema.emits_relations();
    arrays.simple = schema.emits_simple();
    arrays.shared_statics = schema.shared_statics();
    arrays.static_relations = schema.shared_statics() ? schema.static_relations().size() : 0;
    arrays.argumentless_relations = schema.argumentless_relations();
    return arrays;
}

OutputLayout output_layout(const BatchShape& shape, encoding::IndexType index, u64 relations, const OutputArrays& arrays,
                           const encoding::StaticShape& statics)
{
    const u64 I = index == encoding::IndexType::I32 ? 4 : 8;
    const u64 G = shape.graphs, E = shape.entities, A = shape.args, T = shape.targets, S = shape.history,
              GR = mul(G, relations);
    OutputLayout out;
    out.arrays = arrays;
    out.static_capacities = statics;
    u64 at = 0;
    auto place = [&](u64& offset, u64 bytes)
    {
        offset = at;
        at = add(at, round_up(bytes));
    };
    place(out.task_ids, mul(4, G));
    place(out.num_objects, mul(I, G));
    place(out.entity_offsets, mul(I, add(G, 1)));
    place(out.entity_role, arrays.entity_arrays ? E : 0);
    place(out.entity_ref, arrays.entity_arrays ? mul(I, E) : 0);
    place(out.relation_counts, arrays.counts ? mul(I, GR) : 0);
    place(out.relation_offsets, mul(I, add(GR, 1)));
    place(out.relation_arg_offsets, mul(I, add(GR, 1)));
    place(out.relation_args, mul(I, A));
    place(out.goal_complete, arrays.goal_complete ? G : 0);
    place(out.target_offsets, arrays.targets ? mul(I, add(G, 1)) : 0);
    place(out.target_entity, arrays.targets ? mul(I, T) : 0);
    place(out.target_group, arrays.targets ? T : 0);
    place(out.history_offsets, arrays.history ? mul(I, add(G, 1)) : 0);
    place(out.history_entity, arrays.history ? mul(I, S) : 0);
    place(out.history_dt, arrays.history ? mul(4, S) : 0);
    place(out.node_offsets, arrays.simple ? mul(I, add(G, 1)) : 0);
    place(out.node_label, arrays.simple ? mul(4, add(add(E, A), mul(G, arrays.argumentless_relations))) : 0);
    place(out.edge_offsets, arrays.simple ? mul(I, add(G, 1)) : 0);
    place(out.edge_index, arrays.simple ? mul(I, mul(4, A)) : 0);
    place(out.edge_label, arrays.simple ? mul(4, mul(2, A)) : 0);
    place(out.numeric_values, arrays.numeric
        ? mul(shape.numeric, arrays.numeric_dtype == encoding::NumericDtype::F64 ? 8 : 4) : 0);
    place(out.numeric_size, arrays.numeric ? sizeof(u64) : 0);
    if (arrays.shared_statics)
    {
        const u64 cells = add(mul(statics.instances, arrays.static_relations), 1);
        place(out.static_task_ids, mul(4, statics.instances));
        place(out.static_offsets, mul(I, cells));
        place(out.static_arg_offsets, mul(I, cells));
        place(out.static_args, mul(I, statics.args));
        place(out.static_relations, mul(I, arrays.static_relations));
        place(out.static_sizes, sizeof(encoding::StaticSizes));
    }
    place(out.sizes, sizeof(encoding::FlatSizes));
    out.bytes = at;
    return out;
}
DeviceOutput output_of(const OutputLayout& layout, const BatchShape& shape, void* block)
{
    auto* base = static_cast<std::byte*>(block);
    auto at = [&](u64 offset, bool present) -> void* { return present ? base + offset : nullptr; };
    const OutputArrays& a = layout.arrays;
    DeviceOutput out;
    encoding::FlatBuffers& b = out.arrays;
    b.task_ids = static_cast<i32*>(at(layout.task_ids, true));
    b.num_objects = at(layout.num_objects, true);
    b.entity_offsets = at(layout.entity_offsets, true);
    b.entity_role = static_cast<u8*>(at(layout.entity_role, a.entity_arrays));
    b.entity_ref = at(layout.entity_ref, a.entity_arrays);
    b.relation_counts = at(layout.relation_counts, a.counts);
    b.relation_offsets = at(layout.relation_offsets, a.relations);
    b.relation_arg_offsets = at(layout.relation_arg_offsets, a.relations);
    b.relation_args = at(layout.relation_args, a.relations);
    out.scratch_relation_offsets = at(layout.relation_offsets, !a.relations);
    out.scratch_relation_arg_offsets = at(layout.relation_arg_offsets, !a.relations);
    out.scratch_relation_args = at(layout.relation_args, !a.relations);
    b.goal_complete = static_cast<u8*>(at(layout.goal_complete, a.goal_complete));
    b.target_offsets = at(layout.target_offsets, a.targets);
    b.target_entity = at(layout.target_entity, a.targets);
    b.target_group = static_cast<u8*>(at(layout.target_group, a.targets));
    b.history_offsets = at(layout.history_offsets, a.history);
    b.history_entity = at(layout.history_entity, a.history);
    b.history_dt = static_cast<i32*>(at(layout.history_dt, a.history));
    b.node_offsets = at(layout.node_offsets, a.simple);
    b.node_label = static_cast<i32*>(at(layout.node_label, a.simple));
    b.edge_offsets = at(layout.edge_offsets, a.simple);
    b.edge_index = at(layout.edge_index, a.simple);
    b.edge_stride = a.simple ? mul(2, shape.args) : 0;
    b.edge_label = static_cast<i32*>(at(layout.edge_label, a.simple));
    b.numeric_values = at(layout.numeric_values, a.numeric);
    out.numeric_size = static_cast<u64*>(at(layout.numeric_size, a.numeric));
    if (a.shared_statics)
    {
        b.static_task_ids = static_cast<i32*>(at(layout.static_task_ids, true));
        b.static_offsets = at(layout.static_offsets, true);
        b.static_arg_offsets = at(layout.static_arg_offsets, true);
        b.static_args = at(layout.static_args, true);
        b.static_relations = at(layout.static_relations, true);
        out.static_sizes = static_cast<encoding::StaticSizes*>(at(layout.static_sizes, true));
        out.static_capacities = layout.static_capacities;
    }
    out.capacities = shape;
    out.sizes = static_cast<encoding::FlatSizes*>(at(layout.sizes, true));
    return out;
}

namespace detail
{
/// The rows of the scanned array of `layout` for `graphs` graphs, checked against u64 overflow first (the largest
/// term bounds every other).
ScanRows rows_of(const ScratchLayout& layout, u64 graphs)
{
    const u64 rows = add(add(6, layout.collections), add(mul(graphs, layout.relations), 1));
    (void)mul(add(graphs, 1), rows);
    return scan_rows(graphs, layout.relation_major, layout.relations, layout.history, layout.numeric,
                     layout.collections);
}
/// The addresses of a call's inputs and collections that one launch of a custom schema passes (CustomBlock).
u32 custom_addresses(const encoding::SpecProgram& program)
{
    u32 n = 0;
    for (const encoding::SpecProgram::Input& input : program.inputs)
        if (input.kind == encoding::InputKind::StateWords)
            n += 1u;
        else if (input.list_arity() != 0)
            n += 2u;
        else
        {
            n += 2u;
            for (const encoding::SpecProgram::Field& field : input.fields)
                n += field_addresses(field.type);
        }
    for (const encoding::SpecProgram::Collection& collection : program.collections)
        n += 2u + static_cast<u32>(collection.fields.size());
    return n;
}

u32 item_inputs(const encoding::SpecProgram& program)
{
    u32 n = 0;
    for (const encoding::SpecProgram::Input& input : program.inputs)
        if (std::ranges::any_of(input.fields,
                                [](const encoding::SpecProgram::Field& f)
                                {
                                    return f.type == encoding::FieldType::SignedMasks ||
                                           f.type == encoding::FieldType::TaggedBinding;
                                }))
            ++n;
    return n;
}

bool linked_call(const encoding::SpecProgram& program, const DeviceEncodeInput& in)
{
    return program.has_links() ||
           (in.inputs && std::any_of(in.inputs, in.inputs + in.num_inputs, [](const encoding::InputArrays& a)
                                     { return a.linked(); }));
}

LinkScratch link_scratch(const encoding::SpecProgram& program, const EncodingFacts& facts, const DeviceEncodeInput& in)
{
    LinkScratch out;
    if (!linked_call(program, in) || in.num_inputs != program.inputs.size())
        return out;
    // the inputs of a circular view have the rows of its ring
    const u64 rows_of_arrays = in.row_start ? in.row_capacity : in.graphs;
    const auto rows = [&](const encoding::InputArrays& a, u64 graphs)
    { return a.offsets ? a.items : a.count ? mul(graphs, a.items) : 0; };
    out.words = mul(in.graphs, facts.link_graph_words);
    if (in.actions.offsets)
        out.words = add(out.words, mul(in.actions.capacity, facts.link_action_words));
    for (u32 k = 0; k < in.num_inputs; ++k)
    {
        encoding::InputArrays a = in.inputs[k];
        if (program.inputs[k].list_arity() != 0)
            a.items = a.rows;
        if (program.inputs[k].fields.empty() && ((facts.kin_nodes >> k) & 1u) && (a.count || a.offsets))
            throw std::invalid_argument("mymyr: encoding: siblings or cousins are found among the rows of the input '" +
                                        program.inputs[k].name +
                                        "', which has no column whose extent bounds their number: give it one");
        if (facts.link_row_words[k] != 0)
            out.words = add(out.words, mul(rows(a, in.graphs), facts.link_row_words[k]));
    }
    const auto evaluate = [&](u64 count)
    {
        out.rows = std::max(out.rows, count);
        out.derived = add(out.derived, mul(count, facts.derived_words));
    };
    if (facts.derived_words != 0)
    {
        for (const auto& [k, f] : facts.state_columns)
            if (const encoding::InputArrays& a = in.inputs[k]; a.states && !a.states[f].derived)
                evaluate(rows(a, rows_of_arrays));
        if (facts.after_derived && in.actions.offsets && !in.after.derived)
            evaluate(in.actions.capacity);
    }
    return out;
}

u32 link_block_words(const encoding::SpecProgram& program)
{
    u32 n = 0;
    for (const encoding::SpecProgram::Input& input : program.inputs)
    {
        n += input.kind == encoding::InputKind::StateWords ? k_link_words_input : k_link_rows;
        for (const encoding::SpecProgram::Field& field : input.fields)
            n += link_column_words(static_cast<u32>(field.type));
    }
    for (const encoding::SpecProgram::Collection& collection : program.collections)
        n += 2u + static_cast<u32>(collection.fields.size());
    return n;
}

void check_counters(const encoding::EncodingContext& host, const EncodingFacts& facts,
                    const encoding::FlatOptions& options, const DeviceEncodeInput& in, std::span<const u64> extents)
{
    const u32 keep = options.history_max_steps.value_or(0);
    const u64 layers = in.history.masks.layers;
    const u64 literals = u64{in.goal_constants.rows ? in.goal_constants.capacity : 0u} +
                         (in.subgoal_constants.rows ? in.subgoal_constants.capacity : 0u);
    std::vector<u64> items(extents.size());
    for (usize k = 0; k < extents.size() && k < facts.inputs.size(); ++k)
        items[k] = std::min<u64>(extents[k], facts.inputs[k].keep_last);
    host.check_counters(keep != 0 ? std::min<u64>(layers, keep) : layers, literals,
                        in.actions.capacity, items);
}

bool constants_fit(const GraphBounds& bounds, const ScratchLayout& layout, u64 graphs, u64 literals)
{
    if (layout.wide)
        return true;
    u64 literal = add(add(bounds.constant_entities, bounds.constant_targets), bounds.constant_tuples);
    if (!layout.relation_major)
        literal = add(literal, bounds.constant_args);
    literal = add(literal, bounds.constant_custom);
    return mul(graphs, add(add(layout.graph_scan, mul(literals, literal)), bounds.constant_auxiliary ? 1 : 0)) <=
           std::numeric_limits<u32>::max();
}

u64 ScratchLayout::history_at(u64 graphs) const { return rows_of(*this, graphs).history_at; }
u64 ScratchLayout::numeric_at(u64 graphs) const { return rows_of(*this, graphs).numeric_at; }
u64 ScratchLayout::collection_at(u64 graphs) const { return rows_of(*this, graphs).collection_at; }
u64 ScratchLayout::scanned(u64 graphs) const { return rows_of(*this, graphs).length; }
ScratchLayout scratch_layout(const BatchShape& shape, const GraphBounds& bounds, encoding::Layout layout, u64 relations,
                             const CustomGraphBound* custom)
{
    ScratchLayout out;
    out.relation_major = layout == encoding::Layout::Relation;
    out.relations = relations;
    out.history = bounds.history;
    out.numeric = bounds.numeric != 0;
    out.collections = bounds.collections;
    const u64 G = shape.graphs;
    // the largest value of the scan: the sum of the totals of every row (the argument row only graph-major), of one
    // graph and then of the batch
    u64 graph = add(add(bounds.entities, bounds.targets), bounds.tuples);
    if (!out.relation_major)
        graph = add(graph, bounds.args);
    graph = add(graph, bounds.numeric);
    // a definition's tuples and arguments, and its collections' entities, in the entity row and in their own rows
    bool unbounded = false;
    if (bounds.custom)
    {
        const CustomGraphBound part = custom ? *custom : CustomGraphBound{bounds.custom_tuples, bounds.custom_args,
                                                                            bounds.custom_nodes, bounds.custom_targets};
        graph = add(graph, add(add(part.tuples, mul(2, part.entities)), part.targets));
        if (!out.relation_major)
            graph = add(graph, part.args);
        unbounded = bounds.custom_inputs && !custom;
    }
    out.graph_scan = graph;
    const u64 scanned = mul(G, graph);
    // the steps of a history are not bounded by the schema
    out.wide = bounds.variable_inputs || bounds.history || unbounded || scanned > std::numeric_limits<u32>::max();
    out.scan_length = out.scanned(G);
    out.flags = 0;
    out.totals = k_flag_bytes;
    out.cell_counts = round_up(add(k_flag_bytes, mul(out.wide ? 8 : 4, out.scan_length)));
    // a graph's native cell counts, then (a custom schema) its custom cell counts: relation-major, for the structured
    // kernels alone, which also encode the subgoal layers and the history steps of a live row count
    // (and the two words of each of its node cells)
    out.cell_stride = add(add(bounds.cells, bounds.custom_cells), mul(2, bounds.node_cells));
    const bool counts =
        !out.relation_major || bounds.variable_inputs || bounds.custom || bounds.levels || bounds.history;
    out.cell_entries = counts ? mul(G, out.cell_stride) : 0;
    // the levels of the subgoal layers of a graph: the plain mask of each level, sign and slot kind, over the instance's
    // words (and its derived words), and a last word for which of them have literals
    out.level_stride =
        bounds.levels ? add(mul(mul(bounds.levels, 2), add(bounds.state_words, bounds.derived_words)), 1) : 0;
    out.level_storage = add(out.cell_counts, round_up(mul(4, out.cell_entries)));
    out.action_storage = add(out.level_storage, round_up(mul(8, mul(G, out.level_stride))));
    // Independent cursors per graph: the action merge is serial within a graph.
    out.action_stride = bounds.variable_inputs ? add(mul(2, bounds.schemas), 3) : 0;
    out.node_first = add(out.action_storage, round_up(mul(4, mul(G, out.action_stride))));
    out.scan_temp = add(out.node_first, round_up(mul(8, mul(G, bounds.node_cells))));
    out.scan_temp_bytes = totals_scan_temp_bytes(out.scan_length, out.wide);
    out.bytes = add(out.scan_temp, round_up(out.scan_temp_bytes));
    return out;
}

CustomGraphBound custom_graph_bound(const EncodingFacts& facts, const u64* extents)
{
    CustomGraphBound out{facts.bounds.custom_tuples, facts.bounds.custom_args, facts.bounds.custom_nodes,
                         facts.bounds.custom_targets};
    std::vector<encoding::detail::InputView> inputs = facts.inputs;
    for (usize k = 0; k < inputs.size(); ++k)
        inputs[k].extent = extents[k];
    for (const encoding::detail::CustomCell& cell : facts.input_cells)
    {
        const u64 n = encoding::detail::custom_cell_bound(cell, inputs.data());
        out.tuples = add(out.tuples, n);
        out.args = add(out.args, mul(n, cell.arity));
    }
    for (const u32 input : facts.collection_inputs)
        if (input != encoding::detail::k_no_node_input)
            out.entities = add(out.entities, std::min<u64>(extents[input], inputs[input].keep_last));
    // the item cells per retained item, their per-tuple targets with the entities (they are entities and targets)
    for (usize k = 0; k < inputs.size(); ++k)
    {
        const u64 used = std::min<u64>(extents[k], inputs[k].keep_last);
        out.tuples = add(out.tuples, mul(used, facts.item_tuples[k]));
        out.args = add(out.args, mul(used, facts.item_args[k]));
        out.entities = add(out.entities, mul(used, facts.item_targets[k]));
        const u64 rows = encoding::detail::used_items(inputs[k]);
        out.entities = add(out.entities, mul(rows, facts.item_nodes[k]));
        out.targets = add(out.targets, mul(rows, facts.item_node_targets[k]));
    }
    return out;
}

ScratchLayout encoding_scratch_layout(const BatchShape& shape, const EncodingFacts& facts, encoding::Layout layout,
                                      u64 relations, const CustomGraphBound* custom, const LinkScratch& links)
{
    auto out = scratch_layout(shape, facts.bounds, layout, relations, custom);
    if (links != LinkScratch{})
    {
        out.links = out.bytes;
        out.link_ids = add(out.links, round_up(mul(links.words, sizeof(u32))));
        out.link_derived = add(out.link_ids, round_up(mul(links.rows, sizeof(i32))));
        out.link_views = add(out.link_derived, round_up(mul(links.derived, sizeof(u64))));
        out.bytes = add(out.link_views, round_up(mul(mul(links.rows, facts.axiom_view_words), sizeof(u64))));
    }
    if (!facts.axioms.empty())
    {
        out.derived = out.bytes;
        out.axiom_views = add(out.derived, round_up(mul(mul(shape.graphs, facts.derived_words), sizeof(u64))));
        out.bytes = add(out.axiom_views, round_up(mul(mul(shape.graphs, facts.axiom_view_words), sizeof(u64))));
        if (std::ranges::contains(facts.reads_previous_derived, true) || facts.reads_previous_derived_layers)
        {
            out.previous_derived = out.bytes;
            out.bytes = add(out.bytes, round_up(mul(mul(shape.graphs, facts.derived_words), sizeof(u64))));
        }
    }
    return out;
}

u64 required_bytes(const ScratchLayout& layout, bool evaluate) noexcept
{
    return evaluate || !layout.derived ? layout.bytes : layout.derived;
}

ScratchView scratch_view(const ScratchLayout& layout, void* block) noexcept
{
    auto* base = static_cast<std::byte*>(block);
    ScratchView out;
    out.flags = reinterpret_cast<u32*>(base + layout.flags);
    out.totals = base + layout.totals;
    out.cell_counts = reinterpret_cast<u32*>(base + layout.cell_counts);
    out.cell_stride = layout.cell_stride;
    out.level_storage = reinterpret_cast<u64*>(base + layout.level_storage);
    out.level_stride = layout.level_stride;
    out.action_storage = reinterpret_cast<u32*>(base + layout.action_storage);
    out.action_stride = layout.action_stride;
    out.node_first = reinterpret_cast<u64*>(base + layout.node_first);
    out.scan_temp = base + layout.scan_temp;
    out.scan_temp_bytes = layout.scan_temp_bytes;
    out.wide = layout.wide;
    return out;
}

}

cudaStream_t EncodingWorkspace::stream() const noexcept { return m_state->context.stream(); }
const encoding::detail::ContextView& EncodingWorkspace::view() const noexcept { return m_state->context.view; }
u64 EncodingWorkspace::generation() const noexcept { return m_state->context.number; }
BatchShape EncodingWorkspace::shape() const noexcept { return m_state->shape; }
u64 EncodingWorkspace::scratch_bytes() const noexcept { return m_state->layout.bytes; }

struct DeviceEncoder::Workspace
{
    BatchShape shape;
    LinkScratch links;
    detail::ScratchLayout layout;
    std::shared_ptr<DeviceBuffer> scratch;
    std::shared_ptr<LastUse> last;
    Event ready;
    std::mutex mutex;
};

void DeviceEncoder::check_schema(const encoding::EncodingSchema& schema)
{
    auto refuse = [](const std::string& what)
    { throw std::invalid_argument("mymyr: encoding: the device does not encode " + what); };
    if (schema.stores_node_value()) refuse("Simple with numeric relations");
    // the nodes and edges of a horizon are encoded into relations only
    if (schema.has_horizon() && schema.emits_simple()) refuse("Simple horizons");
    if (schema.custom())
    {
        if (schema.spec()->has_links())
        {
            const encoding::SpecProgram& program = *schema.spec();
            if (const u32 n = detail::link_block_words(program); n > detail::LinkBlock::k_words)
                throw std::invalid_argument(
                    "mymyr: encoding: the inputs and collections of the definition take " + std::to_string(n) +
                    " words of a launch, whose rows refer to each other, more than the " +
                    std::to_string(detail::LinkBlock::k_words) + " that one passes");
            if (program.inputs.size() > detail::k_custom_inputs ||
                program.collections.size() > detail::k_custom_collections)
                refuse("a definition of more than " + std::to_string(detail::k_custom_inputs) + " inputs or " +
                       std::to_string(detail::k_custom_collections) + " collections");
            return;
        }
        if (const u32 n = detail::custom_addresses(*schema.spec()); n > detail::k_custom_addresses)
            throw std::invalid_argument("mymyr: encoding: the inputs and collections of the definition have " +
                                        std::to_string(n) + " arrays, more than the " +
                                        std::to_string(detail::k_custom_addresses) +
                                        " one device launch passes (DeviceEncoder::address_limit)");
        if (const u32 n = detail::item_inputs(*schema.spec()); n > detail::k_custom_item_inputs)
            throw std::invalid_argument("mymyr: encoding: the definition has " + std::to_string(n) +
                                        " inputs with signed masks or tagged bindings, more than the " +
                                        std::to_string(detail::k_custom_item_inputs) + " one device launch passes");
    }
}

DeviceEncoder::DeviceEncoder(ContextPtr ctx, std::shared_ptr<const encoding::FlatEncoder> encoder)
    : m_ctx(std::move(ctx)), m_encoder(std::move(encoder))
{
    if (!m_ctx || !m_encoder)
        throw std::invalid_argument("mymyr: encoding: a device encoder needs a device context and an encoder");
    m_schema = m_encoder->schema_ptr();
    check_encodes(*m_encoder);
    m_context = DeviceEncodingContext::create(
        m_ctx, encoding::EncodingContext::for_device(m_encoder->context_ptr()), true, nullptr);
    m_bounds = m_context->m_facts->bounds;
}
std::shared_ptr<const encoding::FlatEncoder> DeviceEncoder::encoder() const
{
    std::shared_lock lock(m_state_mutex);
    return m_encoder;
}
GraphBounds DeviceEncoder::bounds() const
{
    std::shared_lock lock(m_state_mutex);
    return m_bounds;
}
BatchShape DeviceEncoder::worst_case(u64 graphs, u64 history_steps, u64 constant_literals) const
{
    return worst_shape(graphs, bounds(), history_steps_of(schema(), history_steps, true), constant_literals);
}
OutputLayout DeviceEncoder::output_layout(const BatchShape& shape) const
{
    encoding::StaticShape statics{};
    if (schema().shared_statics())
    {
        const auto host = m_context->host();
        const auto view = host->view();
        statics.instances = view.num_instances;
        for (u32 i = 0; i < view.num_instances; ++i)
            statics.args = add(statics.args, encoding::detail::static_block_totals(
                encoding::detail::instance_view(view, i)).args);
    }
    return cuda::output_layout(shape, options().index, schema().num_relations(), output_arrays(schema()), statics);
}
LinkScratch DeviceEncoder::link_scratch(const DeviceEncodeInput& in) const
{
    std::shared_lock lock(m_state_mutex);
    return schema().custom() ? detail::link_scratch(*schema().spec(), *m_context->m_facts, in) : LinkScratch{};
}
LinkScratch DeviceEncoder::link_scratch(const encoding::FlatEncoder& encoder, const DeviceEncodeInput& in)
{
    if (!encoder.schema().custom())
        return {};
    const auto facts = context_facts(*encoding::EncodingContext::for_device(encoder.context_ptr()));
    return detail::link_scratch(*encoder.schema().spec(), *facts, in);
}
u64 DeviceEncoder::scratch_bytes(const BatchShape& shape, DerivedWords derived, const LinkScratch& links) const
{
    std::shared_lock lock(m_state_mutex);
    DeviceGuard guard(m_ctx->device());
    return detail::required_bytes(
        detail::encoding_scratch_layout(shape, *m_context->m_facts, options().layout, schema().num_relations(), nullptr,
                                        links),
        derived == DerivedWords::Evaluated);
}
u64 DeviceEncoder::scratch_bytes(const encoding::FlatEncoder& encoder, const BatchShape& shape, DerivedWords derived,
                                 const LinkScratch& links)
{
    const auto facts = context_facts(*encoding::EncodingContext::for_device(encoder.context_ptr()));
    return detail::required_bytes(detail::encoding_scratch_layout(shape, *facts, encoder.schema().options().layout,
                                                                  encoder.schema().num_relations(), nullptr, links),
                                  derived == DerivedWords::Evaluated);
}
u64 DeviceEncoder::scratch_bytes(const EncodingAcquisition& context, const BatchShape& shape, DerivedWords derived,
                                 const LinkScratch& links) const
{
    if (context.m_owner != m_context.get() || !context.m_facts)
        throw std::invalid_argument("mymyr: encoding: acquire the context from this device encoder");
    DeviceGuard guard(m_ctx->device());
    return detail::required_bytes(
        detail::encoding_scratch_layout(shape, *context.m_facts, options().layout, schema().num_relations(), nullptr,
                                        links),
        derived == DerivedWords::Evaluated);
}
bool DeviceEncoder::needs_derived(const encoding::FlatEncoder& encoder, bool goal_masks, bool derived_goal_masks,
                                  bool derived_layer_masks)
{
    const auto facts = context_facts(encoder.context());
    // the evaluation mode of an encode (as in run): the goal mode, plus 3 with derived subgoal masks
    const u32 mode = (goal_masks ? (derived_goal_masks ? 2 : 1) : 0) + (derived_layer_masks ? 3 : 0);
    return std::ranges::any_of(facts->axioms, [&](const detail::EncodingFacts::Axioms& axioms) {
        return ((axioms.modes >> mode) & 1u) && !axioms.refusal.empty();
    });
}
u64 DeviceEncoder::bytes_needed(const BatchShape& shape) const
{
    std::shared_lock lock(m_state_mutex);
    DeviceGuard guard(m_ctx->device());
    const auto output = output_layout(shape);
    return add(detail::encoding_scratch_layout(shape, *m_context->m_facts, options().layout, schema().num_relations()).bytes, output.bytes);
}
u64 DeviceEncoder::bytes_needed(u64 graphs, u64 history_steps, u64 constant_literals) const
{
    std::shared_lock lock(m_state_mutex);
    DeviceGuard guard(m_ctx->device());
    const auto shape =
        worst_shape(graphs, m_bounds, history_steps_of(schema(), history_steps, true), constant_literals);
    return add(detail::encoding_scratch_layout(shape, *m_context->m_facts, options().layout, schema().num_relations()).bytes,
               output_layout(shape).bytes);
}

std::shared_ptr<DeviceEncoder::Workspace> DeviceEncoder::workspace(cudaStream_t stream) const
{
    std::lock_guard lock(m_workspace_mutex);
    const auto it = m_workspaces.find(stream);
    return it == m_workspaces.end() ? nullptr : it->second;
}
void DeviceEncoder::reserve_workspace(Workspace& work, const BatchShape& shape, const LinkScratch& links)
{
    std::lock_guard lock(work.mutex);
    const BatchShape want{std::max(shape.graphs, work.shape.graphs), std::max(shape.entities, work.shape.entities),
                          std::max(shape.args, work.shape.args), std::max(shape.targets, work.shape.targets),
                          std::max(shape.history, work.shape.history), std::max(shape.numeric, work.shape.numeric)};
    const LinkScratch want_links = LinkScratch::max(links, work.links);
    (void)output_layout(want);
    const auto layout = detail::encoding_scratch_layout(want, *m_context->m_facts, options().layout,
                                                        schema().num_relations(), nullptr, want_links);
    if (!work.scratch || layout != work.layout)
    {
        auto scratch = std::make_shared<DeviceBuffer>(m_ctx, layout.bytes);
        auto last = std::make_shared<LastUse>(m_ctx->device());
        scratch->track(last);
        work.ready.record(m_ctx->stream());
        work.scratch = std::move(scratch);
        work.last = std::move(last);
    }
    work.shape = want;
    work.links = want_links;
    work.layout = layout;
}
void DeviceEncoder::reserve_locked(const BatchShape& shape, cudaStream_t stream, const LinkScratch& links)
{
    if (!stream)
        stream = m_ctx->stream();
    // Validate output sizes as well, before any device allocation.
    (void)output_layout(shape);
    auto work = workspace(stream);
    if (!work)
    {
        // The stream gains an entry only once its first reservation succeeded.
        auto fresh = std::make_shared<Workspace>();
        reserve_workspace(*fresh, shape, links);
        std::lock_guard map_lock(m_workspace_mutex);
        work = m_workspaces.try_emplace(stream, fresh).first->second;
        if (work != fresh)
            reserve_workspace(*work, shape, links);
    }
    else
        reserve_workspace(*work, shape, links);
    std::lock_guard work_lock(work->mutex);
    work->ready.wait_on(stream);
}
void DeviceEncoder::reserve(const BatchShape& shape, cudaStream_t stream, const LinkScratch& links)
{
    std::shared_lock lock(m_state_mutex);
    DeviceGuard guard(m_ctx->device());
    reserve_locked(shape, stream, links);
}
void DeviceEncoder::reserve(u64 graphs, cudaStream_t stream)
{
    std::shared_lock lock(m_state_mutex);
    DeviceGuard guard(m_ctx->device());
    reserve_locked(worst_shape(graphs, m_bounds, history_steps_of(schema(), 0, false)), stream, {});
}
BatchShape DeviceEncoder::reserved(cudaStream_t stream) const
{
    auto work = workspace(stream ? stream : m_ctx->stream());
    if (!work)
        return {};
    std::lock_guard lock(work->mutex);
    return work->shape;
}
u64 DeviceEncoder::reserved_bytes(cudaStream_t stream) const
{
    auto work = workspace(stream ? stream : m_ctx->stream());
    if (!work)
        return 0;
    std::lock_guard lock(work->mutex);
    return work->scratch ? work->scratch->size() : 0;
}
OutputLayout DeviceEncoder::reserved_layout(cudaStream_t stream) const { return output_layout(reserved(stream)); }
EncodingWorkspace DeviceEncoder::acquire(cudaStream_t stream) const
{
    std::shared_lock lock(m_state_mutex);
    DeviceGuard guard(m_ctx->device());
    if (!stream)
        stream = m_ctx->stream();
    refuse_capture(stream);
    auto work = workspace(stream);
    if (!work)
        throw std::invalid_argument("mymyr: encoding: reserve scratch on this stream before acquire");
    std::lock_guard work_lock(work->mutex);
    const auto needed = detail::encoding_scratch_layout(work->shape, *m_context->m_facts, options().layout,
                                                        schema().num_relations(), nullptr, work->links);
    if (!work->scratch || needed != work->layout)
        throw std::invalid_argument("mymyr: encoding: reserve scratch again after a failed refresh");
    work->ready.wait_on(stream);
    return EncodingWorkspace(std::make_shared<detail::EncodingWorkspaceState>(
        work->scratch, m_context->acquire(stream, work->last), work->shape, work->layout));
}
void DeviceEncoder::release(cudaStream_t stream)
{
    std::shared_lock lock(m_state_mutex);
    DeviceGuard guard(m_ctx->device());
    if (!stream)
        stream = m_ctx->stream();
    std::shared_ptr<Workspace> dropped;
    {
        std::lock_guard map_lock(m_workspace_mutex);
        const auto it = m_workspaces.find(stream);
        if (it != m_workspaces.end())
        {
            dropped = std::move(it->second);
            m_workspaces.erase(it);
        }
    }
    m_context->release(stream);
}
bool DeviceEncoder::refresh(std::shared_ptr<const encoding::FlatEncoder> grown, cudaStream_t stream)
{
    if (!grown)
        throw std::invalid_argument("mymyr: encoding: a refresh needs an encoder");
    std::unique_lock lock(m_state_mutex);
    if (grown->schema().fingerprint() != m_schema->fingerprint())
        throw std::invalid_argument("mymyr: encoding: the grown encoder has another schema or options");
    check_encoder(*grown);
    const bool copied = m_context->refresh(encoding::EncodingContext::for_device(grown->context_ptr()), stream);
    m_encoder = std::move(grown);
    m_bounds = m_context->facts()->bounds;
    std::vector<std::shared_ptr<Workspace>> workspaces;
    {
        std::lock_guard map_lock(m_workspace_mutex);
        for (const auto& [s, work] : m_workspaces)
            workspaces.push_back(work);
    }
    DeviceGuard guard(m_ctx->device());
    for (const auto& work : workspaces)
        reserve_workspace(*work, {}, {});
    return copied;
}

namespace
{
[[noreturn]] void invalid(const std::string& why) { throw std::invalid_argument("mymyr: encoding: " + why); }

/// The count kernel's lanes per graph, the fill classes (bit c: the lanes detail::k_fill_classes[c] per graph) that
/// the first `instances` instances of `widths` launch with, and the fewest lanes of a class (EncodeParams::fill_floor).
/// Throws std::invalid_argument when the shared memory of a block does not hold what a kernel needs.
struct LaunchPlan
{
    u32 lanes;
    u32 fill_mask;
    u32 fill_floor;
};
LaunchPlan plan_launch(const encoding::detail::ContextView& context, u64 relations, bool relation_major, bool index64,
                       bool layered, const std::vector<encoding::detail::GraphWidth>& widths, u64 instances,
                       const LaunchConfig& launch)
{
    const u32 virtual_nodes = context.num_virtual;
    const detail::KernelFamily family = detail::kernel_family(context);
    u32 lanes = launch.count_lanes ? launch.count_lanes : 4;
    if (!launch.count_lanes)
        for (const u32 candidate : {4u, 8u, 32u})
            if (detail::count_shared_required(virtual_nodes, candidate, family) <= detail::k_shared_limit)
            {
                lanes = candidate;
                break;
            }
    if (detail::count_shared_required(virtual_nodes, lanes, family) > detail::k_shared_limit)
        invalid("the schema has too many predicate virtual nodes for the count kernel");
    auto fits = [&](u32 fill_lanes)
    {
        return detail::fill_shared_required(virtual_nodes, static_cast<u32>(relations), fill_lanes, relation_major,
                                            index64, family) <= detail::k_shared_limit;
    };
    // more lanes per graph keep fewer graphs' scratch in a block
    u32 floor = 1;
    while (launch.fill == FillMode::Auto && floor < 32 && !fits(floor))
        floor = floor == 1 ? 8u : 32u;
    u32 fill_mask = 0;
    for (u64 instance = 0; instance < std::min<u64>(instances, widths.size()); ++instance)
    {
        const u32 fill_lanes = launch.fill == FillMode::Thread ? 1u
                               : launch.fill == FillMode::Group ? 8u
                               : launch.fill == FillMode::Warp  ? 32u
                                                                : detail::fill_lanes_for(widths[instance], layered, floor);
        if (!fits(fill_lanes))
            invalid("the schema has too many predicate virtual nodes or relations for the fill kernel");
        fill_mask |= 1u << detail::fill_class_of(fill_lanes);
    }
    return {lanes, fill_mask ? fill_mask : 1u, floor};
}

/// The extents of a call's inputs (one per input of the definition: its words W, rows K or items H).
std::vector<u64> input_extents(const encoding::SpecProgram& program, const DeviceEncodeInput& in)
{
    std::vector<u64> extents(in.num_inputs);
    for (u32 k = 0; k < in.num_inputs; ++k)
    {
        const encoding::InputArrays& a = in.inputs[k];
        const encoding::SpecProgram::Input& input = program.inputs[k];
        // the rows of a graph of ragged ones are not known here: the count checks its 32-bit counters itself
        extents[k] = input.kind == encoding::InputKind::StateWords ? a.width
                     : a.offsets                                   ? 0
                     : input.list_arity() != 0                     ? a.rows
                                                                   : a.items;
    }
    return extents;
}

/// The launch parameters of a preset's history run as declarations (`program`: EncodingSpec::preset_history): its
/// sequence `history` over the call's history steps (every step valid without counts), its collection of the steps
/// the batch's history arrays. The steps are checked in the count like the built-in steps.
detail::CustomBlock declared_block(const encoding::SpecProgram& program, const detail::EncodingFacts& facts,
                                   const DeviceEncodeInput& in, const DeviceOutput& out, bool count_only)
{
    if (in.inputs || in.num_inputs)
        invalid("inputs are given, but the schema binds no relation definition with inputs");
    if (out.arrays.collections || out.collection_capacities)
        invalid("the schema has no definition with collections: the output takes no collection arrays");
    const encoding::HistoryInput& h = in.history;
    detail::CustomBlock block;
    detail::CustomFixed& f = block.fixed;
    f.custom = facts.custom;
    f.custom_counts = static_cast<u32>(facts.bounds.cells);
    f.addresses = detail::custom_addresses(program);
    f.declared = 1;
    f.extent[0] = h.masks.layers;
    f.stride[0] = h.masks.stride;
    f.items[0] = {h.masks.derived_stride, h.masks.words, h.masks.derived_words, h.action_width};
    u32 at = 0, input_fields = 0;
    block.address[at++] = h.count;
    block.address[at++] = nullptr;
    for (const encoding::SpecProgram::Field& field : program.inputs.front().fields)
    {
        switch (field.type)
        {
        case encoding::FieldType::I32: block.address[at++] = h.dt; break;
        case encoding::FieldType::SignedMasks:
            block.address[at++] = h.masks.pos;
            block.address[at++] = h.masks.neg;
            block.address[at++] = h.masks.derived_pos;
            block.address[at++] = h.masks.derived_neg;
            break;
        case encoding::FieldType::TaggedBinding:
            block.address[at++] = h.action_schema;
            block.address[at++] = h.action_binding;
            break;
        default: break;  // no other column (EncodingSpec::preset_history)
        }
        ++input_fields;
    }
    // the steps' collection: the history arrays, whose sizes the batch's sizes hold
    const u32 C = static_cast<u32>(program.collections.size());
    u32 collection_fields = 0;
    for (u32 k = 0; k < C; ++k)
    {
        const u32 fields = static_cast<u32>(program.collections[k].fields.size());
        collection_fields += fields;
        f.capacity[k] = count_only ? std::numeric_limits<u64>::max() : out.capacities.history;
        block.address[at++] = count_only ? nullptr : out.arrays.history_offsets;
        block.address[at++] = count_only ? nullptr : out.arrays.history_entity;
        for (u32 j = 0; j < fields; ++j)
            block.address[at++] = count_only ? nullptr : out.arrays.history_dt;
    }
    f.shared_bytes = detail::custom_shared_bytes(static_cast<u32>(program.inputs.size()), input_fields, C,
                                                 collection_fields);
    return block;
}

/// The launch parameters of the inputs and collections of a call of a definition (`count_only`: a count, which writes
/// no collection and checks no capacity), a custom schema's or (`declared`) a preset's history run as declarations
/// (declared_block). Throws std::invalid_argument for arrays that do not match the definition or more addresses than one
/// launch passes (k_custom_addresses).
detail::CustomBlock custom_block(const encoding::SpecProgram& program, const detail::EncodingFacts& facts,
                                 const DeviceEncodeInput& in, const DeviceOutput& out, bool count_only, bool declared)
{
    if (declared)
        return declared_block(program, facts, in, out, count_only);
    const u32 n = static_cast<u32>(program.inputs.size());
    const u32 C = static_cast<u32>(program.collections.size());
    const u32 addresses = detail::custom_addresses(program);
    if (addresses > detail::k_custom_addresses)
        invalid("the inputs and collections of the definition have " + std::to_string(addresses) +
                " arrays, more than the " + std::to_string(detail::k_custom_addresses) + " one launch passes");
    if (in.num_inputs != n || (n != 0 && !in.inputs))
        invalid("the definition has " + std::to_string(n) + " inputs, the call gives " + std::to_string(in.num_inputs));
    const bool rows = in.graphs != 0;
    detail::CustomBlock block;
    detail::CustomFixed& f = block.fixed;
    f.custom = facts.custom;
    f.custom_counts = static_cast<u32>(facts.bounds.cells);
    f.addresses = addresses;
    if (const u32 items = detail::item_inputs(program); items > detail::k_custom_item_inputs)
        invalid("the definition has " + std::to_string(items) + " inputs with signed masks or tagged bindings, more "
                "than the " + std::to_string(detail::k_custom_item_inputs) + " one launch passes");
    u32 at = 0, item = 0, input_fields = 0, collection_fields = 0;
    for (u32 k = 0; k < n; ++k)
    {
        const encoding::SpecProgram::Input& input = program.inputs[k];
        const encoding::InputArrays& a = in.inputs[k];
        const std::string name = "the input '" + input.name + "'";
        const bool present = input.kind == encoding::InputKind::StateWords ? a.words != nullptr : a.count != nullptr;
        // an empty batch reads no input, whose arrays may then have no data
        if (!present && !input.optional && rows)
            invalid(name + " is required: the call does not give it");
        if (input.kind == encoding::InputKind::StateWords)
        {
            if (a.count || a.objects || a.head || a.fields)
                invalid(name + " is state words: it takes words, not counts, objects, heads or fields");
            if (present && a.stride < a.width)
                invalid("the row stride of " + name + " is smaller than its width");
            f.extent[k] = a.width;
            f.stride[k] = a.stride;
            block.address[at++] = a.words;
        }
        else if (input.list_arity() != 0)
        {
            if (a.words || a.head || a.fields)
                invalid(name + " is a list of objects: it takes a count and objects");
            if (present && rows && a.rows != 0 && !a.objects)
                invalid(name + " has " + std::to_string(a.rows) + " rows but no objects");
            f.extent[k] = a.rows;
            block.address[at++] = present ? a.count : nullptr;
            block.address[at++] = present ? a.objects : nullptr;
        }
        else
        {
            if (a.words || a.objects)
                invalid(name + " is rows: it takes a count, its columns and optionally ring heads");
            const auto i32_field = [](const encoding::SpecProgram::Field& field)
            { return field.type == encoding::FieldType::I32; };
            // the items of a batch with rows are read
            const bool live = present && rows && a.items != 0;
            if (live && !a.fields && std::ranges::any_of(input.fields, i32_field))
                invalid(name + " has " + std::to_string(a.items) + " rows but no columns");
            f.extent[k] = a.items;
            block.address[at++] = present ? a.count : nullptr;
            block.address[at++] = present ? a.head : nullptr;
            detail::CustomItemInput* items = std::ranges::all_of(input.fields, i32_field) ? nullptr : &f.items[item++];
            for (usize j = 0; j < input.fields.size(); ++j)
            {
                const std::string field = "the column '" + input.fields[j].name + "' of " + name;
                switch (input.fields[j].type)
                {
                case encoding::FieldType::I32:
                {
                    const i32* array = present && a.fields ? a.fields[j] : nullptr;
                    if (live && !array)
                        invalid(field + " is null");
                    block.address[at++] = array;
                    break;
                }
                case encoding::FieldType::SignedMasks:
                {
                    const encoding::LayerInput& m = a.masks;
                    if (live)
                    {
                        if (!m.pos || !m.neg)
                            invalid(field + " needs its positive and negative masks");
                        if ((m.derived_pos == nullptr) != (m.derived_neg == nullptr))
                            invalid(field + " needs both derived masks or neither");
                        if (m.stride < a.items * m.words || (m.derived_pos && m.derived_stride < a.items * m.derived_words))
                            invalid("the row stride of " + field + " is smaller than its items' words");
                    }
                    block.address[at++] = live ? m.pos : nullptr;
                    block.address[at++] = live ? m.neg : nullptr;
                    block.address[at++] = live ? m.derived_pos : nullptr;
                    block.address[at++] = live ? m.derived_neg : nullptr;
                    if (live)
                    {
                        f.stride[k] = m.stride;
                        items->words = m.words;
                        items->derived_words = m.derived_words;
                        items->derived_stride = m.derived_stride;
                    }
                    break;
                }
                case encoding::FieldType::TaggedBinding:
                    if (live && (!a.schema || (!a.binding && a.binding_width != 0)))
                        invalid(field + " needs its schemas and bindings");
                    block.address[at++] = live ? a.schema : nullptr;
                    block.address[at++] = live ? a.binding : nullptr;
                    if (live)
                        items->binding_width = a.binding_width;
                    break;
                default: break;  // check_schema refuses every other column
                }
            }
            input_fields += static_cast<u32>(input.fields.size());
        }
    }
    if (C && !count_only && (!out.arrays.collections || !out.collection_capacities))
        invalid("the output needs the arrays and capacities of the definition's " + std::to_string(C) + " collections");
    if (!C && (out.arrays.collections || out.collection_capacities))
        invalid("the definition has no collection: the output takes no collection arrays");
    for (u32 k = 0; k < C; ++k)
    {
        const encoding::SpecProgram::Collection& collection = program.collections[k];
        const u32 fields = static_cast<u32>(collection.fields.size());
        collection_fields += fields;
        if (count_only)
        {
            f.capacity[k] = std::numeric_limits<u64>::max();
            at += 2 + fields;
            continue;
        }
        const encoding::CollectionBuffers& c = out.arrays.collections[k];
        const u64 capacity = out.collection_capacities[k];
        if (!c.offsets || (capacity && (!c.entity || (fields && !c.fields))))
            invalid("the arrays of the collection '" + collection.name + "' are null");
        f.capacity[k] = capacity;
        block.address[at++] = c.offsets;
        block.address[at++] = c.entity;
        for (u32 j = 0; j < fields; ++j)
        {
            if (capacity && !c.fields[j])
                invalid("the field '" + collection.fields[j].name + "' of the collection '" + collection.name +
                        "' is null");
            block.address[at++] = c.fields ? c.fields[j] : nullptr;
        }
    }
    f.shared_bytes = detail::custom_shared_bytes(n, input_fields, C, collection_fields);
    return block;
}
}  // namespace

namespace
{
/// The launch parameters of the inputs and collections of a call with links, checked like custom_block's. The caller
/// sets the scratch, and the derived words that it evaluates: `state_words` gets the entry of LinkBlock::word that each
/// column of states of each input begins at.
detail::LinkBlock link_block(const encoding::SpecProgram& program, const detail::EncodingFacts& facts,
                             const DeviceEncodeInput& in, const DeviceOutput& out, bool count_only, bool reads_after,
                             std::vector<std::vector<u32>>& state_words)
{
    if (!facts.linked.nodes)
        invalid("the device context has no tables for ragged rows of this definition");
    if (const u32 n = detail::link_block_words(program); n > detail::LinkBlock::k_words)
        invalid("the inputs and collections of the definition take " + std::to_string(n) +
                " words of a launch over ragged rows, more than the " + std::to_string(detail::LinkBlock::k_words) +
                " that one passes");
    encoding::EncodeInput call;
    call.states.rows = in.graphs;
    call.inputs = in.inputs;
    call.num_inputs = in.num_inputs;
    std::vector<encoding::detail::InputView> views;
    encoding::detail::bind_input_views(program, call, views);
    detail::LinkBlock block;
    detail::LinkFixed& f = block.fixed;
    f.custom = facts.linked;
    f.custom_counts = static_cast<u32>(facts.bounds.cells);
    f.graph_words = facts.link_graph_words;
    f.action_words = facts.link_action_words;
    u32 at = 0, input_fields = 0, collection_fields = 0;
    const auto put = [&](u64 word) { block.word[at++] = word; };
    const auto address = [&](const void* array) { put(reinterpret_cast<std::uintptr_t>(array)); };
    const auto pair = [&](u32 low, u32 high) { put(u64{low} | (u64{high} << 32)); };
    state_words.assign(views.size(), {});
    for (usize k = 0; k < views.size(); ++k)
    {
        const encoding::SpecProgram::Input& input = program.inputs[k];
        const encoding::detail::InputView& v = views[k];
        if (input.kind == encoding::InputKind::StateWords)
        {
            address(v.words);
            put(v.extent);
            put(v.stride);
            continue;
        }
        if (in.row_start && v.offsets)
            invalid("the input '" + input.name + "' has offsets: the rows of a circular view are padded");
        address(v.count);
        address(v.head);
        address(v.first);
        address(v.offsets);
        put(v.extent);
        put(facts.link_row_words[k]);
        state_words[k].assign(input.fields.size(), 0);
        for (usize j = 0; j < input.fields.size(); ++j)
            switch (input.fields[j].type)
            {
            case encoding::FieldType::SignedMasks:
                address(v.masks.pos);
                address(v.masks.neg);
                address(v.masks.derived_pos);
                address(v.masks.derived_neg);
                put(v.masks.stride);
                put(v.masks.derived_stride);
                pair(v.masks.words, v.masks.derived_words);
                break;
            case encoding::FieldType::TaggedBinding:
                address(v.schema);
                address(v.binding);
                put(v.binding_width);
                break;
            case encoding::FieldType::States:
            {
                state_words[k][j] = at;
                const encoding::StateColumn s = v.states ? v.states[j] : encoding::StateColumn{};
                address(s.words);
                address(s.derived);
                put(s.stride);
                put(s.derived_stride);
                pair(s.width, s.derived_width);
                break;
            }
            default: address(v.objects ? v.objects : v.fields ? v.fields[j] : nullptr); break;
            }
        input_fields += static_cast<u32>(input.fields.size());
    }
    const u32 C = static_cast<u32>(program.collections.size());
    if (C && !count_only && (!out.arrays.collections || !out.collection_capacities))
        invalid("the output needs the arrays and capacities of the definition's " + std::to_string(C) + " collections");
    if (!C && (out.arrays.collections || out.collection_capacities))
        invalid("the definition has no collection: the output takes no collection arrays");
    for (u32 k = 0; k < C; ++k)
    {
        const encoding::SpecProgram::Collection& collection = program.collections[k];
        const u32 fields = static_cast<u32>(collection.fields.size());
        collection_fields += fields;
        if (count_only)
        {
            f.capacity[k] = std::numeric_limits<u64>::max();
            at += 2 + fields;
            continue;
        }
        const encoding::CollectionBuffers& c = out.arrays.collections[k];
        const u64 capacity = out.collection_capacities[k];
        if (!c.offsets || (capacity && (!c.entity || (fields && !c.fields))))
            invalid("the arrays of the collection '" + collection.name + "' are null");
        f.capacity[k] = capacity;
        address(c.offsets);
        address(c.entity);
        for (u32 j = 0; j < fields; ++j)
        {
            if (capacity && !c.fields[j])
                invalid("the field '" + collection.fields[j].name + "' of the collection '" + collection.name +
                        "' is null");
            address(c.fields ? c.fields[j] : nullptr);
        }
    }
    f.shared_bytes =
        detail::custom_shared_bytes(static_cast<u32>(views.size()), input_fields, C, collection_fields, true);
    if (reads_after && in.actions.offsets)
    {
        const DeviceAfterInput& after = in.after;
        if (!after.succ && in.actions.capacity)
            invalid("the definition reads the states that the actions lead to: the expansion rows need their successor "
                    "states (succ)");
        if (after.succ && after.stride < after.words)
            invalid("the row stride of the states after the actions is smaller than their width");
        if (after.derived && after.derived_stride < facts.derived_words)
            invalid("the derived row stride of the states after the actions is smaller than the derived words of an "
                    "instance");
        f.succ = after.succ;
        f.succ_stride = after.stride;
        f.succ_words = after.words;
        f.succ_derived = after.derived;
        f.succ_derived_stride = after.derived_stride;
    }
    return block;
}
}  // namespace

u32 DeviceEncoder::address_limit() noexcept { return detail::k_custom_addresses; }

void DeviceEncoder::check_encoder(const encoding::FlatEncoder& encoder)
{
    check_encodes(encoder);
    if (device_count() == 0)  // the shared memory of the kernels is read from the device
        return;
    const auto host = encoding::EncodingContext::for_device(encoder.context_ptr());
    const auto facts = context_facts(*host);
    const auto& options = encoder.schema().options();
    (void)plan_launch(host->view(), encoder.schema().num_relations(),
                      options.layout == encoding::Layout::Relation, options.index == encoding::IndexType::I64, false,
                      facts->widths, facts->widths.size(), {});
}

void DeviceEncoder::run(Phase phase, const detail::EncodingExecution& execution, const DeviceEncodeInput& in,
                        const DeviceOutput& out, const LaunchConfig& launch) const
{
    const auto& [context, block, bytes, scratch_shape, given_layout, stream, prepared] = execution;
    DeviceGuard guard(m_ctx->device());
    if (context.m_owner != m_context.get() || !context.m_facts)
        invalid("acquire the context from this device encoder");
    const auto& facts = *context.m_facts;
    const encoding::EncodingSchema& schema = *m_schema;
    const encoding::FlatOptions& opts = schema.options();
    // a custom schema's inputs and collections, and its scratch laid out for the extents of the call's inputs (the
    // bytes of a layout without them, whose totals are 64-bit, hold it)
    std::optional<detail::CustomBlock> custom;
    std::optional<detail::LinkBlock> links;  // of a call with links
    std::vector<std::vector<u32>> state_words;
    detail::Definition definition;
    std::optional<detail::ScratchLayout> call_layout;
    // a preset's history runs as declarations when the call gives a history (without one, the declarations of the
    // history have no tuples and a graph has the native cells only)
    const bool declared = facts.declared && (in.history.masks.layers != 0 || in.history.count != nullptr);
    const std::shared_ptr<const encoding::EncodingContext> host = declared ? m_context->host() : nullptr;
    const encoding::SpecProgram* program = schema.custom() ? schema.spec().get()
                                           : declared      ? host->program().get()
                                                           : nullptr;
    if (program)
    {
        if (!declared && detail::linked_call(*program, in))
        {
            links = link_block(*program, facts, in, out, phase == Phase::Count, schema.reads_after(), state_words);
            definition.links = &*links;
        }
        else
        {
            custom = custom_block(*program, facts, in, out, phase == Phase::Count, declared);
            definition.plain = &*custom;
        }
        if (!detail::custom_launch_fits(context.view.num_virtual, static_cast<u32>(schema.num_relations()),
                                        opts.layout == encoding::Layout::Relation,
                                        opts.index == encoding::IndexType::I64, definition.shared_bytes(),
                                        detail::kernel_family(context.view, definition.custom(), links.has_value())))
            invalid("the definition's " + std::to_string(program->inputs.size()) + " inputs and " +
                    std::to_string(program->collections.size()) + " collections, " +
                    std::to_string(schema.num_relations()) + " relations and " +
                    std::to_string(context.view.num_virtual) +
                    " predicate virtual nodes need more shared memory than a block has");
        if (!prepared)
        {
            // a prepared encode checked the extents it is laid out for when it was prepared
            const std::vector<u64> extents =
                declared ? std::vector<u64>{in.history.masks.layers} : input_extents(*program, in);
            detail::check_counters(*m_context->host(), facts, opts, in, extents);
            if (links)
                call_layout = detail::encoding_scratch_layout(scratch_shape, facts, opts.layout, schema.num_relations(),
                                                              nullptr, detail::link_scratch(*program, facts, in));
            else if (facts.bounds.custom_inputs)
            {
                const detail::CustomGraphBound bound = detail::custom_graph_bound(facts, extents.data());
                call_layout = detail::encoding_scratch_layout(scratch_shape, facts, opts.layout,
                                                              schema.num_relations(), &bound);
            }
        }
    }
    else if (in.inputs || in.num_inputs || out.arrays.collections || out.collection_capacities)
        invalid("the schema has no definition: the call takes no inputs and the output no collections");
    else if (!prepared)
        detail::check_counters(*m_context->host(), facts, opts, in, {});
    const detail::ScratchLayout& layout = call_layout ? *call_layout : given_layout;
    const u64 graphs = in.graphs;
    const u64 R = schema.num_relations();
    const bool relation_major = opts.layout == encoding::Layout::Relation;
    const encoding::LayerInput& sub = in.subgoals;
    const encoding::HistoryInput& hist = in.history;
    const u32 goal_mode = in.goal_pos ? (in.goal_derived_pos ? 2 : 1) : 0;
    const bool layer_derived = sub.layers != 0 && sub.derived_pos;
    const u32 mode = goal_mode + (layer_derived ? 3 : 0);
    const bool evaluate =
        graphs && !in.derived && (facts.reads_derived[goal_mode] || (layer_derived && facts.reads_derived_layers));
    const bool evaluate_previous = graphs && !in.previous_derived &&
                                   (facts.reads_previous_derived[goal_mode] ||
                                    (layer_derived && facts.reads_previous_derived_layers));
    const bool horizon = schema.has_horizon();
    if (horizon || in.actions.offsets)
    {
        if (opts.outputs != encoding::Outputs{encoding::Output::Relations})
            invalid("device action rows and horizons require relational output");
        if (horizon && facts.numeric_table)
            invalid("device horizons do not encode numeric state rows: encode the states of a numeric table without a "
                    "horizon schema");
    }
    const u64 input_rows = horizon ? in.horizon.nodes : graphs;
    const bool live = in.graphs_device || in.row_start || in.dropped || out.graphs;

    if (!block || reinterpret_cast<std::uintptr_t>(block) % 256 || bytes < detail::required_bytes(layout, false))
        invalid("the scratch is null, too small, or not aligned to 256 bytes");
    if ((evaluate || evaluate_previous) && (!layout.derived || !layout.axiom_views || bytes < layout.bytes))
        invalid("the scratch has no room to evaluate the derived atoms the graphs read: pass derived words, or size the "
                "scratch with DerivedWords::Evaluated");

    // what can be checked without reading device memory
    if (graphs > scratch_shape.graphs)
        invalid("the batch has " + std::to_string(graphs) + " graphs, more than the " +
                std::to_string(scratch_shape.graphs) + " the workspace was reserved for");
    if (input_rows > scratch_shape.graphs)
        invalid("reserve scratch for every horizon node row");
    if (horizon != (in.horizon.node_offsets != nullptr))
        invalid("a horizon schema requires a device horizon view");
    if (horizon)
    {
        if (in.horizon.nodes > 0x7fffffffull || in.horizon.edges > 0x7fffffffull || graphs > 0x7fffffffull)
            invalid("device horizon node and edge capacities must fit int32 offsets");
        if (in.actions.offsets || hist.masks.layers || live)
            invalid("a device horizon takes edges, no expansion rows, history or live row view");
        if (!in.horizon.edge_offsets || !in.horizon.scratch ||
            in.horizon.scratch_words < horizon_scratch_words(graphs, in.horizon.nodes, in.horizon.edges))
            invalid("the device horizon needs edge offsets and canonical-edge scratch");
        const bool edges = opts.include_actions || opts.horizon.parent_relation || opts.horizon.sibling_relation ||
                           opts.horizon.cousin_relation;
        if (in.horizon.edges && edges && (!in.horizon.src || !in.horizon.dst))
            invalid("the device horizon needs edge endpoints");
        if (in.horizon.edges && opts.include_actions &&
            (!in.horizon.schema || (in.horizon.label_width && !in.horizon.binding)))
            invalid("the device horizon needs action labels");
        if (opts.include_actions && in.horizon.label_width < facts.label_width)
            invalid("the horizon label width is narrower than the table's");
    }
    if (in.actions.offsets)
    {
        if (!schema.reads_actions())
            invalid("device expansion rows require action relations, or a definition that reads the actions");
        if ((in.actions.capacity && !in.actions.schema) ||
            (in.actions.capacity && in.actions.label_width && !in.actions.binding))
            invalid("the device expansion needs schema and binding arrays");
        if (in.actions.label_width < facts.label_width)
            invalid("the action label width is narrower than the table's");
    }
    if (graphs > out.capacities.graphs)
        invalid("the batch has more graphs than the output capacity");
    if (layout.relation_major != relation_major || layout.relations != R)
        invalid("the workspace does not belong to this encoder");
    if (in.row_start && !in.row_capacity)
        invalid("a circular row view needs a positive capacity");
    if (live && launch.order)
        invalid("a launch order needs the graph count on the host: it cannot order a live row count");
    if (graphs && in.state_words && !in.states)
        invalid("the state buffer is null");
    if (in.numeric_words != facts.bounds.numeric_words)
        invalid("the numeric word width differs from the table");
    if (in.state_stride < u64{in.state_words} + in.numeric_words)
        invalid("the state row stride is smaller than its width");
    if (in.derived && in.derived_stride < facts.derived_words)
        invalid("the derived row stride is smaller than the derived words of an instance");
    if (schema.reads_previous())
    {
        if (graphs && in.state_words && !in.previous)
            invalid("this schema compares with a previous state, which the call does not give: at the first state of "
                    "an episode it is the state itself");
        if (in.previous && in.previous_stride < u64{in.state_words} + in.numeric_words)
            invalid("the row stride of the previous states is smaller than the states' width");
        if (in.previous_derived && in.previous_derived_stride < facts.derived_words)
            invalid("the derived row stride of the previous states is smaller than the derived words of an instance");
    }
    else if (in.previous || in.previous_derived)
        invalid("previous states are given, but no part of the goals in the schema compares with them");
    if (in.goal_pos && !schema.has_goal_complete())
        invalid("goals are given, but the schema has no goal relations");
    if ((in.goal_pos == nullptr) != (in.goal_neg == nullptr))
        invalid("the goal needs both goal_pos and goal_neg");
    if ((in.goal_derived_pos == nullptr) != (in.goal_derived_neg == nullptr))
        invalid("the derived goal needs both goal_derived_pos and goal_derived_neg");
    if (in.goal_pos && in.goal_stride && in.goal_stride < in.goal_words)
        invalid("the goal row stride is smaller than its width");
    if (in.goal_derived_pos && in.goal_derived_stride && in.goal_derived_stride < in.goal_derived_words)
        invalid("the derived goal row stride is smaller than its width");
    if (in.goal_derived_pos && !in.goal_pos)
        invalid("the derived goal masks need the goal masks over the fluent slots");
    // a literal has a column for each object of the widest predicate
    const u32 constant_width = encoding::detail::k_constant_objects + m_encoder->context().max_arity();
    const auto check_constants = [constant_width](const encoding::ConstantInput& c, const char* what, bool masks)
    {
        if (!c.rows)
            return;
        if (!masks)
            invalid(std::string("the constant literals of the ") + what + " need the " + what + " masks");
        if (c.width < constant_width)
            invalid(std::string("the constant literals of the ") + what + " have " + std::to_string(c.width) +
                    " columns, at least " + std::to_string(constant_width) +
                    " are needed (3 + the widest predicate's arity)");
        if (c.stride != 0 && c.stride < u64{c.capacity} * c.width)
            invalid(std::string("the row stride of the constant literals of the ") + what +
                    " is smaller than their literals");
    };
    check_constants(in.goal_constants, "goals", in.goal_pos != nullptr);
    check_constants(in.subgoal_constants, "subgoal layers", sub.layers != 0);
    if (const u64 literals = add(in.goal_constants.rows ? in.goal_constants.capacity : 0u,
                                 in.subgoal_constants.rows ? in.subgoal_constants.capacity : 0u);
        literals && !detail::constants_fit(facts.bounds, layout, graphs, literals))
        invalid("the constant literals of the rows could take the sizes past the 32-bit totals of the scratch: "
                "give fewer literals per row or fewer rows");
    // the masks of an empty batch may be null (an empty tensor has no data pointer), but not only one of them
    const auto check_layers = [graphs](const encoding::LayerInput& l, const char* what, bool rows_share)
    {
        if (l.layers == 0)
            return;
        if ((l.pos == nullptr) != (l.neg == nullptr) || (graphs != 0 && !l.pos))
            invalid(std::string(what) + " need both their positive and negative masks");
        if ((l.derived_pos == nullptr) != (l.derived_neg == nullptr))
            invalid(std::string(what) + " need both their positive and negative derived masks");
        if (l.stride < u64{l.layers} * l.words && !(rows_share && l.stride == 0))
            invalid(std::string("the row stride of the ") + what + " is smaller than their layers");
        if (l.derived_pos && l.derived_stride < u64{l.layers} * l.derived_words &&
            !(rows_share && l.derived_stride == 0))
            invalid(std::string("the derived row stride of the ") + what + " is smaller than their layers");
    };
    if (sub.layers != 0)
    {
        if (!schema.has_subgoals())
            invalid("subgoal layers are given, but the schema has no subgoal relations");
        if (sub.layers > opts.max_goal_level)
            invalid(std::to_string(sub.layers) + " subgoal layers are given, the schema has " +
                    std::to_string(opts.max_goal_level) + " levels");
        check_layers(sub, "subgoal layers", true);
    }
    // a count without steps (H = 0) is checked against zero steps whether or not the schema has history, as the host
    // encoder does
    if (hist.action_schema && !opts.history_actions)
        invalid("history actions are given, but the schema has no history actions (history_actions)");
    if (hist.masks.layers != 0 || hist.count)
    {
        if (hist.masks.layers != 0 && !schema.has_history())
            invalid("history steps are given, but the schema has no history relations");
        if (hist.masks.layers != 0 && graphs != 0 && !hist.dt)
            invalid("the history steps need their dt");
        if (hist.masks.layers == 0 && (hist.masks.pos || hist.masks.neg || hist.dt || hist.action_schema))
            invalid("history masks, dt or actions are given without steps");
        // steps of actions alone have no masks
        if (hist.action_schema && !hist.masks.pos && !hist.masks.neg && !hist.masks.derived_pos &&
            !hist.masks.derived_neg)
        {
            if (hist.masks.words != 0 || hist.masks.derived_words != 0)
                invalid("history steps without masks must have 0 words");
        }
        else
            check_layers(hist.masks, "history steps", false);
    }
    if (hist.action_schema || hist.action_binding)
    {
        if (graphs != 0 && hist.masks.layers != 0 && !hist.action_schema)
            invalid("the history actions need their schemas");
        if (hist.action_width < facts.label_width)
            invalid("the history actions have bindings of " + std::to_string(hist.action_width) +
                    " columns, below the table's largest action arity " + std::to_string(facts.label_width));
        if (hist.action_width != 0 && graphs != 0 && hist.masks.layers != 0 && !hist.action_binding)
            invalid("the history actions need their bindings");
    }
    // the rows of a batch without task ids are instance 0's: a refusal of its axioms refuses the call; otherwise the
    // rows of a refused instance are invalid rows (the input flag)
    if (evaluate && !in.task_ids && !facts.axioms.empty() && ((facts.axioms[0].modes >> mode) & 1u) &&
        !facts.axioms[0].refusal.empty())
        invalid(facts.axioms[0].refusal);
    const OutputArrays arrays = output_arrays(schema);
    const encoding::FlatBuffers& a = out.arrays;
    if (!out.sizes)
        invalid("the output needs sizes");
    if (phase != Phase::Count)
    {
        if ((graphs && (!a.task_ids || !a.num_objects)) || !a.entity_offsets ||
            (arrays.relations ? (!a.relation_offsets || !a.relation_arg_offsets)
                              : (!out.scratch_relation_offsets || !out.scratch_relation_arg_offsets)))
            invalid("the output needs task_ids, num_objects, entity_offsets, relation_offsets, relation_arg_offsets and sizes");
        // an array without entries may be null, so a batch of rows without objects needs no entity arrays
        const bool entity_given = (a.entity_role != nullptr) || (a.entity_ref != nullptr);
        if (!arrays.entity_arrays ? entity_given
                                  : (out.capacities.entities && (!a.entity_role || !a.entity_ref)))
            invalid("entity_role and entity_ref must be given iff the schema stores entity arrays");
        if (arrays.counts ? (graphs && R && !a.relation_counts) : a.relation_counts != nullptr)
            invalid("relation_counts must be given iff the schema stores counts");
        if (arrays.goal_complete ? (graphs && !a.goal_complete) : a.goal_complete != nullptr)
            invalid("goal_complete must be given iff the schema has goal relations");
        if ((a.target_offsets != nullptr) != arrays.targets ||
            (!arrays.targets && (a.target_entity != nullptr || a.target_group != nullptr)))
            invalid("the target arrays must be given iff the schema has targets");
        if (out.capacities.args && !(arrays.relations ? a.relation_args : out.scratch_relation_args))
            invalid("relation arguments are null");
        if (!arrays.relations && (a.relation_offsets || a.relation_arg_offsets || a.relation_args))
            invalid("the schema does not store relation arrays");
        if (arrays.simple)
        {
            const u64 nodes = encoding::simple_node_capacity(out.capacities.graphs, out.capacities,
                                                             arrays.argumentless_relations);
            if (!a.node_offsets || !a.edge_offsets || (nodes && !a.node_label) ||
                (out.capacities.args && (!a.edge_index || !a.edge_label)) ||
                a.edge_stride < mul(2, out.capacities.args))
                invalid("the Simple arrays must hold the node and edge capacities");
        }
        else if (a.node_offsets || a.node_label || a.edge_offsets || a.edge_index || a.edge_label)
            invalid("the schema does not store Simple arrays");
        if (arrays.targets && out.capacities.targets && (!a.target_entity || !a.target_group))
            invalid("the target arrays are null");
        if ((a.history_offsets != nullptr) != arrays.history ||
            (!arrays.history && (a.history_entity != nullptr || a.history_dt != nullptr)))
            invalid("the history arrays must be given iff the schema has history");
        if (arrays.history && out.capacities.history && (!a.history_entity || !a.history_dt))
            invalid("the history arrays are null");
        if (arrays.numeric ? (out.capacities.numeric && !a.numeric_values) : a.numeric_values != nullptr)
            invalid("numeric_values must be given iff the schema stores numeric values");
    }
    if (schema.shared_statics())
    {
        if (!out.static_sizes)
            invalid("shared statics need device static sizes");
        if (phase != Phase::Count &&
            (!a.static_offsets || !a.static_arg_offsets ||
             (context.view.num_static && !a.static_relations) ||
             (out.static_capacities.instances && !a.static_task_ids) ||
             (out.static_capacities.args && !a.static_args)))
            invalid("shared statics need the static block output arrays");
    }
    else if (out.static_sizes || out.static_capacities.instances || out.static_capacities.args || a.static_task_ids ||
             a.static_offsets || a.static_arg_offsets || a.static_args || a.static_relations)
        invalid("repeated statics take no static block outputs");
    if (launch.count_lanes != 0 && launch.count_lanes != 4 && launch.count_lanes != 8 && launch.count_lanes != 32)
        invalid("the count kernel runs 4, 8 or 32 lanes per graph");

    // how it is launched
    const u64 launched_instances = in.task_ids ? facts.widths.size() : std::min<usize>(1, facts.widths.size());
    encoding::detail::LayerSource layers{sub, hist, opts.history_max_steps.value_or(0)};
    if (sub.layers != 0)
        layers.constants = in.subgoal_constants;
    const auto [lanes, fill_mask, fill_floor] =
        plan_launch(context.view, R, relation_major, opts.index == encoding::IndexType::I64,
                    layers.layered(), facts.widths, launched_instances, launch);

    const detail::ScratchView scratch = detail::scratch_view(layout, block);
    const encoding::IndexType index = opts.index;
    const u64 limit = index == encoding::IndexType::I64 ? static_cast<u64>(std::numeric_limits<i64>::max())
                                                       : static_cast<u64>(std::numeric_limits<i32>::max());
    detail::EncodeParams p;
    p.context = context.view;
    p.simple = schema.emits_simple();
    p.simple_params = {schema.num_relations(), schema.simple_max_arity(), schema.simple_constants(),
                       schema.simple_roles()};
    p.core = out.arrays;
    if (!arrays.relations)
    {
        p.core.relation_offsets = out.scratch_relation_offsets;
        p.core.relation_arg_offsets = out.scratch_relation_arg_offsets;
        p.core.relation_args = out.scratch_relation_args;
    }
    p.graphs = graphs;
    p.states = in.states;
    p.state_stride = in.state_stride;
    p.state_words = in.state_words;
    p.numeric_words = in.numeric_words;
    p.first_numeric = schema.first_numeric_relation();
    p.numeric_f64 = opts.numeric_dtype == encoding::NumericDtype::F64;
    p.numeric_size = out.numeric_size;
    p.task_ids = in.task_ids;
    p.derived = in.derived;
    p.derived_stride = in.derived_stride;
    p.previous = in.previous;
    p.previous_stride = in.previous_stride;
    p.previous_derived = in.previous_derived;
    p.previous_derived_stride = in.previous_derived_stride;
    p.goal_pos = in.goal_pos;
    p.goal_neg = in.goal_neg;
    p.goal_stride = in.goal_stride;
    p.goal_words = in.goal_words;
    p.goal_derived_pos = in.goal_derived_pos;
    p.goal_derived_neg = in.goal_derived_neg;
    p.goal_derived_stride = in.goal_derived_stride;
    p.goal_derived_words = in.goal_derived_words;
    if (in.goal_pos)
        p.goal_constants = in.goal_constants;
    p.actions = in.actions;
    p.horizon = in.horizon;
    p.schema_relations = facts.schema_relations;
    p.action_storage = scratch.action_storage;
    p.action_stride = scratch.action_stride;
    p.horizon_mode = horizon;
    p.horizon_actions = opts.include_actions;
    p.horizon_parents = opts.horizon.parent_relation || opts.horizon.sibling_relation || opts.horizon.cousin_relation;
    p.horizon_kin = opts.horizon.sibling_relation || opts.horizon.cousin_relation;
    p.horizon_cousins = opts.horizon.cousin_relation;
    p.horizon_exclude = opts.horizon.root == encoding::RootPolicy::Exclude;
    p.horizon_root_target = opts.horizon.root == encoding::RootPolicy::Include;
    p.horizon_state_targets = encoding::names_target(opts, encoding::NodeKind::State);
    p.layers = layers;
    p.layered = layers.layered();
    if (declared)
    {
        // the rows have no history steps: they are the definition's sequence `history`
        p.declared_history = hist;
        p.layers.history = {};
    }
    p.fill_floor = fill_floor;
    if (custom)
        custom->fixed.node_first = scratch.node_first;
    if (links)
    {
        links->fixed.node_first = scratch.node_first;
        links->fixed.links = reinterpret_cast<u32*>(static_cast<std::byte*>(block) + layout.links);
    }
    p.level_storage = scratch.level_storage;
    p.level_stride = scratch.level_stride;
    p.order = launch.order;
    p.sizes = out.sizes;
    if (phase == Phase::Count)
    {
        // counting reports the sizes against no capacity
        constexpr u64 unbounded = std::numeric_limits<u64>::max();
        p.capacities = {graphs, unbounded, unbounded, unbounded, unbounded, unbounded};
    }
    else
    {
        p.out = out.arrays;
        p.capacities = out.capacities;
        p.node_capacity =
            encoding::simple_node_capacity(out.capacities.graphs, out.capacities, schema.argumentless_relations());
    }
    p.index64 = index == encoding::IndexType::I64;
    p.zero_unused = out.zero_unused;
    p.relation_major = relation_major;
    if (mul(graphs, R) >= limit || graphs >= limit)
        p.static_overflow |= encoding::k_overflow_index;
    p.totals = scratch.totals;
    p.wide = scratch.wide;
    p.segments = mul(2, add(graphs, 1));
    p.history_at = layout.history_at(graphs);
    p.numeric_at = layout.numeric_at(graphs);
    p.shared_statics = schema.shared_statics();
    p.static_capacities = phase == Phase::Count ? encoding::StaticShape{~u64{0}, ~u64{0}} : out.static_capacities;
    p.static_sizes = out.static_sizes;
    p.static_totals = reinterpret_cast<encoding::StaticSizes*>(scratch.flags + 2);
    p.flags = scratch.flags;
    p.cell_counts = scratch.cell_counts;
    p.cell_stride = scratch.cell_stride;

    detail::LaunchShape shape;
    shape.lanes = lanes;
    shape.fill_mask = fill_mask;
    shape.scan_length = layout.scanned(graphs);
    shape.scan_temp = scratch.scan_temp;
    shape.scan_temp_bytes = scratch.scan_temp_bytes;
    shape.zero_begin = scratch.flags;
    shape.live = live;
    if (custom)
        shape.custom_lanes =
            detail::custom_fill_lanes(graphs, detail::custom_graph_bound(facts, custom->fixed.extent).tuples);
    // An unassigned graph in an invalid launch order contributes zero totals. A live count writes all of its totals.
    const u64 entry = layout.wide ? 8 : 4;
    shape.zero_bytes = live ? k_flag_bytes : add(k_flag_bytes, mul(entry, shape.scan_length));
    if (live)
    {
        p.graphs_device = in.graphs_device;
        p.row_start = in.row_start;
        p.row_capacity = in.row_capacity;
        p.rows_overflow = in.dropped;
        p.output_graphs = out.graphs;
        p.scan_state = scratch.scan_temp;
        p.scan_tiles = detail::live_scan_tiles(shape.scan_length);
    }
    if (links && phase != Phase::Fill)
    {
        // the tables of the graphs are placed by the offsets of their rows, which are checked before any is written
        if (!shape.cleared)
            check(detail::launch_clear(shape, stream), "encoding kernels (clear)");
        shape.cleared = true;
        if (graphs)
            check(detail::launch_check_offsets(p, *links, stream), "encoding kernels (offsets)");
    }
    if (links && layout.link_derived != layout.link_views)
    {
        // evaluates the derived words of rows, or of the states after the actions, that the call does not give: at
        // `at` in their part of the scratch, by the instance of the graph that each row belongs to
        auto* base = static_cast<std::byte*>(block);
        auto* ids = reinterpret_cast<i32*>(base + layout.link_ids);
        auto* derived_words = reinterpret_cast<u64*>(base + layout.link_derived);
        const auto evaluate_rows = [&](const detail::RowInstances& rows, u64 total, const u64* states, u64 stride,
                                       u32 words) -> const u64*
        {
            const u64* out_words = derived_words;
            const std::vector<u32>& classes = facts.class_ow[detail::k_link_evaluation_mode];
            if (total != 0 && phase != Phase::Fill && !classes.empty())
            {
                check(detail::launch_row_instances(p, rows, total, ids, stream), "encoding kernels (row instances)");
                lifted::EncodingAxioms ax;
                ax.instances = static_cast<const lifted::EncodingAxiomInstance*>(facts.axiom_block->data());
                ax.count = static_cast<u32>(facts.axioms.size());
                ax.states = states;
                ax.stride = stride;
                ax.words = words;
                ax.rows = total;
                ax.task_ids = ids;
                ax.mode = detail::k_link_evaluation_mode;
                ax.views = reinterpret_cast<u64*>(base + layout.link_views);
                ax.view_words = facts.axiom_view_words;
                ax.derived = derived_words;
                ax.derived_words = facts.derived_words;
                ax.invalid = scratch.flags;
                ax.class_ow = classes.data();
                ax.class_fc = facts.class_fc[detail::k_link_evaluation_mode].data();
                ax.launches = static_cast<u32>(classes.size());
                check(lifted::launch_encoding_axioms(ax, stream), "encoding axiom kernels");
            }
            derived_words += total * facts.derived_words;
            return out_words;
        };
        // the device evaluates the derived atoms of these states from their atom words alone, which is exact unless an
        // axiom of the table reads a numeric value: then their derived words are given
        const auto refuse_numeric = [&](const std::string& what)
        {
            if (facts.numeric_axioms)
                invalid(what + " have no numeric values, which the derived atoms of this table depend on: give their "
                               "derived words");
        };
        const u64 array_rows = in.row_start ? in.row_capacity : graphs;
        for (const auto& [k, f] : facts.state_columns)
        {
            const encoding::InputArrays& a = in.inputs[k];
            if (!a.states || a.states[f].derived)
                continue;
            refuse_numeric("the states of the column '" + program->inputs[k].fields[f].name + "' of the input '" +
                           program->inputs[k].name + "'");
            const u64 total = a.offsets ? a.items : a.count ? array_rows * a.items : 0;
            const u64* derived = evaluate_rows({a.count, a.head, a.offsets, a.items, false}, total, a.states[f].words,
                                               a.states[f].stride, a.states[f].width);
            u64* word = links->word + state_words[k][f];
            word[1] = reinterpret_cast<std::uintptr_t>(derived);
            word[3] = facts.derived_words;
            word[4] = u64{a.states[f].width} | (u64{encoding::detail::k_evaluated_width} << 32);
        }
        if (links->fixed.succ && facts.after_derived && !in.after.derived)
        {
            refuse_numeric("the states after the actions");
            links->fixed.succ_derived = evaluate_rows({nullptr, nullptr, nullptr, in.actions.capacity, true},
                                                      in.actions.capacity, in.after.succ, in.after.stride,
                                                      in.after.words);
            links->fixed.succ_derived_stride = facts.derived_words;
        }
    }
    if (evaluate || evaluate_previous)
    {
        auto* base = static_cast<std::byte*>(block);
        // evaluates the derived words of the rows of `states` (the states or their previous states) into the scratch
        // at `at`; the views of the evaluation are free again when its kernels are done, in stream order
        const auto evaluate_rows = [&](const u64* states, u64 stride, u64 at)
        {
            if (phase == Phase::Fill || facts.class_ow[mode].empty())
                return;
            // the evaluation flags the rows of instances it cannot evaluate: the clear goes first
            if (!shape.cleared)
                check(detail::launch_clear(shape, stream), "encoding kernels (clear)");
            shape.cleared = true;
            lifted::EncodingAxioms ax;
            ax.instances = static_cast<const lifted::EncodingAxiomInstance*>(facts.axiom_block->data());
            ax.count = static_cast<u32>(facts.axioms.size());
            ax.states = states;
            ax.stride = stride;
            ax.words = in.state_words;
            ax.rows = input_rows;
            ax.task_ids = in.task_ids;
            if (horizon)
            {
                // The cursor region is no longer needed after horizon instance mapping; the per-node ids survive
                // until evaluation completes on this stream.
                auto* node_ids = reinterpret_cast<i32*>(scratch.action_storage) + 2;
                check(detail::launch_horizon_instances(p, node_ids, stream), "horizon node instances");
                ax.task_ids = node_ids;
            }
            ax.mode = mode;
            ax.views = reinterpret_cast<u64*>(base + layout.axiom_views);
            ax.view_words = facts.axiom_view_words;
            ax.derived = reinterpret_cast<u64*>(base + at);
            ax.derived_words = facts.derived_words;
            ax.invalid = scratch.flags;
            ax.live = horizon ? reinterpret_cast<const i64*>(scratch.action_storage) : in.graphs_device;
            ax.row_start = in.row_start;
            ax.row_capacity = in.row_capacity;
            ax.class_ow = facts.class_ow[mode].data();
            ax.class_fc = facts.class_fc[mode].data();
            ax.launches = static_cast<u32>(facts.class_ow[mode].size());
            check(lifted::launch_encoding_axioms(ax, stream), "encoding axiom kernels");
        };
        if (evaluate)
        {
            p.derived = reinterpret_cast<u64*>(base + layout.derived);
            p.derived_stride = facts.derived_words;
            p.derived_logical = true;
            evaluate_rows(in.states, in.state_stride, layout.derived);
        }
        if (evaluate_previous)
        {
            p.previous_derived = reinterpret_cast<u64*>(base + layout.previous_derived);
            p.previous_derived_stride = facts.derived_words;
            p.previous_derived_logical = true;
            evaluate_rows(in.previous, in.previous_stride, layout.previous_derived);
        }
    }
    switch (phase)
    {
    case Phase::Whole: check(detail::launch_encode(p, shape, stream, definition), "encoding kernels"); break;
    case Phase::Count:
        check(detail::launch_count_sizes(p, shape, stream, definition), "encoding kernels (count)");
        break;
    case Phase::Fill: check(detail::launch_fill(p, shape, stream, definition), "encoding kernels (fill)"); break;
    }
}
void DeviceEncoder::encode(const EncodingWorkspace& work, const DeviceEncodeInput& in, const DeviceOutput& out,
                           const LaunchConfig& launch) const
{
    const auto& s = *work.m_state;
    run(Phase::Whole, {s.context, s.scratch->data(), s.layout.bytes, s.shape, s.layout, s.context.stream()}, in, out,
        launch);
}
void DeviceEncoder::count(const EncodingWorkspace& work, const DeviceEncodeInput& in, const DeviceOutput& out,
                          const LaunchConfig& launch) const
{
    const auto& s = *work.m_state;
    run(Phase::Count, {s.context, s.scratch->data(), s.layout.bytes, s.shape, s.layout, s.context.stream()}, in, out,
        launch);
}
void DeviceEncoder::fill(const EncodingWorkspace& work, const DeviceEncodeInput& in, const DeviceOutput& out,
                         const LaunchConfig& launch) const
{
    const auto& s = *work.m_state;
    run(Phase::Fill, {s.context, s.scratch->data(), s.layout.bytes, s.shape, s.layout, s.context.stream()}, in, out,
        launch);
}

void DeviceEncoder::encode(const DeviceEncodeInput& in, const DeviceOutput& out, cudaStream_t stream,
                           const LaunchConfig& launch) const
{
    const EncodingWorkspace work = acquire(stream);
    encode(work, in, out, launch);
}
void DeviceEncoder::encode(const EncodingAcquisition& context, void* scratch, u64 bytes, const BatchShape& shape,
                          const DeviceEncodeInput& in, const DeviceOutput& out, const LaunchConfig& launch) const
{
    DeviceGuard guard(m_ctx->device());
    if (context.m_owner != m_context.get() || !context.m_facts)
        invalid("acquire the context from this device encoder");
    const auto layout = detail::encoding_scratch_layout(shape, *context.m_facts, options().layout, schema().num_relations());
    run(Phase::Whole, {context, scratch, bytes, shape, layout, context.stream()}, in, out, launch);
}
void DeviceEncoder::encode(const EncodingAcquisition& context, cudaStream_t stream, void* scratch, u64 bytes,
                           const BatchShape& shape, const DeviceEncodeInput& in, const DeviceOutput& out,
                           const LaunchConfig& launch) const
{
    DeviceGuard guard(m_ctx->device());
    if (context.m_owner != m_context.get() || !context.m_facts)
        invalid("acquire the context from this device encoder");
    const auto layout = detail::encoding_scratch_layout(shape, *context.m_facts, options().layout, schema().num_relations());
    run(Phase::Whole, {context, scratch, bytes, shape, layout, stream}, in, out, launch);
}
void DeviceEncoder::count(const EncodingAcquisition& context, void* scratch, u64 bytes, const BatchShape& shape,
                          const DeviceEncodeInput& in, const DeviceOutput& out, const LaunchConfig& launch) const
{
    DeviceGuard guard(m_ctx->device());
    if (context.m_owner != m_context.get() || !context.m_facts)
        invalid("acquire the context from this device encoder");
    const auto layout = detail::encoding_scratch_layout(shape, *context.m_facts, options().layout, schema().num_relations());
    run(Phase::Count, {context, scratch, bytes, shape, layout, context.stream()}, in, out, launch);
}
void DeviceEncoder::fill(const EncodingAcquisition& context, void* scratch, u64 bytes, const BatchShape& shape,
                          const DeviceEncodeInput& in, const DeviceOutput& out, const LaunchConfig& launch) const
{
    DeviceGuard guard(m_ctx->device());
    if (context.m_owner != m_context.get() || !context.m_facts)
        invalid("acquire the context from this device encoder");
    const auto layout = detail::encoding_scratch_layout(shape, *context.m_facts, options().layout, schema().num_relations());
    run(Phase::Fill, {context, scratch, bytes, shape, layout, context.stream()}, in, out, launch);
}
}  // namespace mymyr::cuda

namespace mymyr::cuda
{
u64 space_horizon_scratch_bytes(u32 states, u64 edges, u32 graphs)
{
    if (states > 0x7fffffffu || graphs > 0x7fffffffu || (graphs && edges > 0x7fffffffull / graphs))
        invalid("state-space horizon capacities must fit int32 offsets");
    return detail::space_horizon_builder_scratch_bytes(states, edges, graphs);
}

void build_space_horizons(const DeviceHorizonSpace& space, const DeviceSpaceHorizonBuild& output, cudaStream_t stream)
{
    const u64 limit = output.limit ? std::min(output.limit, space.states) : space.states;
    if (u64(output.graphs) * limit > 0x7fffffffull ||
        (output.graphs && space.edges > 0x7fffffffull / output.graphs) || space.states > 0x7fffffffu)
        invalid("state-space horizon capacities must fit int32 offsets");
    if (!output.node_offsets || !output.edge_offsets ||
        (output.graphs && (!space.states || !output.roots || !output.scratch || !space.offsets ||
                          (space.words && (!space.rows || !output.nodes)) ||
                          (space.edges && (!space.targets || !space.schemas || !output.src || !output.dst ||
                                           !output.schema || (space.label_width && (!space.bindings || !output.binding)))))))
        invalid("state-space horizons need recorded rows, CSR, labels, roots and output storage");
    if (output.graphs && (reinterpret_cast<std::uintptr_t>(output.scratch) % 256 ||
        output.scratch_bytes < space_horizon_scratch_bytes(space.states, space.edges, output.graphs)))
        invalid("state-space horizon scratch must be 256-byte aligned and hold space_horizon_scratch_bytes bytes");
    check(detail::launch_space_horizons(space, output, stream), "state-space horizon builder");
}

void build_depth_one_horizon(const DeviceEncodeInput& parents, const u64* children, u64 child_stride,
                             const DeviceHorizonBuild& output, cudaStream_t stream)
{
    if ((parents.graphs && parents.state_words && !parents.states) || parents.state_stride < parents.state_words ||
        !parents.actions.offsets || !output.node_offsets ||
        (parents.actions.capacity && (!parents.actions.schema ||
                                     (parents.actions.label_width && !parents.actions.binding))) ||
        ((parents.graphs + parents.actions.capacity) && parents.state_words && !output.nodes) ||
        (parents.actions.capacity && (!children || !output.src || !output.dst || !output.schema ||
                                     (parents.actions.label_width && !output.binding))) || child_stride < parents.state_words)
        throw std::invalid_argument("mymyr: encoding: depth-one builder needs parent rows, child rows, offsets and output storage");
    if (parents.graphs + parents.actions.capacity > 0x7fffffffull)
        throw std::invalid_argument("mymyr: encoding: depth-one horizon node capacity exceeds int32");
    if (!output.scratch || reinterpret_cast<std::uintptr_t>(output.scratch) % 256 ||
        output.scratch_bytes < detail::horizon_builder_scratch_bytes(parents.actions.capacity, output.merge))
        throw std::invalid_argument("mymyr: encoding: the depth-one builder's scratch is null, too small, or not aligned "
                                    "to 256 bytes");
    check(detail::launch_horizon_builder(parents, children, child_stride, output, stream), "depth-one horizon builder");
}

u64 depth_one_horizon_scratch_bytes(u64 capacity, bool merge)
{
    return detail::horizon_builder_scratch_bytes(capacity, merge);
}
}

namespace mymyr::cuda::detail
{
u64 totals_scan_temp_bytes(u64 length, bool wide) { return bytes_of(query_totals_scan_temp_bytes(length, wide)); }
u64 count_shared_required(u32 virtual_nodes, u32 lanes, KernelFamily family)
{
    return bytes_of(query_count_shared_required(virtual_nodes, lanes, family));
}
u64 fill_shared_required(u32 virtual_nodes, u32 relations, u32 lanes, bool relation_major, bool index64,
                         KernelFamily family)
{
    return bytes_of(query_fill_shared_required(virtual_nodes, relations, lanes, relation_major, index64, family));
}
bool custom_launch_fits(u32 virtual_nodes, u32 relations, bool relation_major, bool index64, u64 views,
                        KernelFamily family)
{
    return bytes_of(query_custom_launch_fits(virtual_nodes, relations, relation_major, index64, views, family)) != 0;
}
u64 horizon_builder_scratch_bytes(u64 capacity, bool merge)
{
    return bytes_of(query_horizon_builder_scratch_bytes(capacity, merge));
}
u64 space_horizon_builder_scratch_bytes(u32 states, u64 edges, u32 graphs)
{
    return bytes_of(query_space_horizon_builder_scratch_bytes(states, edges, graphs));
}
}  // namespace mymyr::cuda::detail
