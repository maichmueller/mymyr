#pragma once

// The two passes of a flat call over the graphs of a pool member, shared by the encoder of native schemas
// (encoder.cpp) and the executor of a schema's relation definition (encode_custom.hpp). The executor has its own
// translation units, so that the passes of native schemas are compiled without its code. Not part of the interface.

#include "encode_pass.hpp"
#include "lean.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <string>
#include <type_traits>
#include <vector>

namespace mymyr::encoding::detail
{
/// What the two passes of a flat call share.
struct FlatPass
{
    const EncodeInput& in;
    EncodeScratch::Impl& s;
    const EncodingContext& context;
    detail::ContextView view;
    u64 graphs;
    u32 members;
    u32 R;
    bool relation_major;
    bool evaluate;  // the derived words of the rows are evaluated here, into s.derived
    bool evaluate_previous;  // those of their previous states, into s.previous_derived
    u64 starts_stride;  // the words of run starts of one graph: num_schemas + 1 with expansion rows, else 0
    // the subgoal layers and history of the call, as the lanes read them
    detail::LayerSource source = {in.subgoals, in.history, context.schema().options().history_max_steps.value_or(0),
                                  in.subgoal_constants};
    // some row may have subgoal layers or history steps, or a definition with its own history targets uses their blocks
    bool layered = source.layered() || context.history_blocks();
    // the batch stores the Simple graph, which follows the fill of each graph with its cells' counts
    bool simple = context.schema().emits_simple();
    // some lane beyond the relation arrays is present: the Simple graph or numeric rows. The passes are instantiated
    // without these lanes for the batches without them, which are the hot ones.
    bool lanes = simple || in.states.numeric_words != 0;
    // the dtype of the batch's numeric values
    NumericDtype numeric_dtype = context.schema().options().numeric_dtype;
    detail::SimpleParams simple_params{R, context.schema().simple_max_arity(), context.schema().simple_constants(),
                                       context.schema().simple_roles()};
    // a custom schema: its definition's cells, inputs and collections
    bool custom = context.schema().custom();
    const detail::SpecCall& call = s.call;
    // the call is encoded by the executor of row links (detail/row_links.hpp)
    bool links = custom && s.links;
    // the definition has node cells or general cells: the words of their counts of one graph, behind its cells' counts
    bool sets = custom && call.custom.nodes != nullptr;
    u32 set_counts = sets ? 2u * call.custom.num_node_cells : 0u;
    // a custom schema whose graphs have no native part beyond their objects (EncodingContext::lean_program) in a call
    // that gives them none (lean_custom): the passes count and fill each graph's objects, collections and custom cells
    // alone, by the cells of the lean program (count_lean_range, fill_lean_range)
    const detail::LeanProgram* lean = custom && lean_custom(*this) ? context.lean_program() : nullptr;
    [[nodiscard]] static bool lean_custom(const FlatPass& p);

    [[nodiscard]] u32 instance_of(u64 g) const noexcept { return in.task_ids ? static_cast<u32>(in.task_ids[g]) : 0; }

    [[nodiscard]] SlotMapView map_of(u64 g) const noexcept
    {
        return in.slot_maps ? in.slot_maps[g] : SlotMapView{in.slot_map, in.slot_map_size};
    }

    [[nodiscard]] const u64* derived_of(u64 g, const detail::InstanceView& v) const noexcept
    {
        if (!detail::reads_derived(v, in.goal_pos != nullptr, in.goal_derived_pos != nullptr,
                                   in.subgoals.layers != 0 && in.subgoals.derived_pos != nullptr))
            return nullptr;
        return in.derived ? in.derived + g * s.derived_stride : s.derived.get() + g * s.derived_stride;
    }

    /// The derived words of the previous state of graph g (null if not read).
    [[nodiscard]] const u64* previous_derived_of(u64 g, const detail::InstanceView& v) const noexcept
    {
        if (!detail::reads_previous_derived(v, in.goal_pos != nullptr, in.goal_derived_pos != nullptr,
                                            in.subgoals.layers != 0 && in.subgoals.derived_pos != nullptr))
            return nullptr;
        return (in.previous_derived ? in.previous_derived : s.previous_derived.get()) + g * s.previous_derived_stride;
    }

    /// Gives `linked`, a member's copy of the call, room for the tables of graph g (SpecCall::links). False if they
    /// pass 32 bits.
    bool bind_link_tables(detail::SpecCall& linked, u64 g, Member& m) const
    {
        const u64 words = detail::link_words(call, detail::reference_rows(in.actions, g), g);
        if (words > std::numeric_limits<u32>::max())
            return false;
        if (m.links.size() < words)
            m.links.resize(words);
        linked.links = m.links.data();
        return true;
    }

    /// Calls `fn` with what the passes are instantiated for: the RowParts of the call's rows, the lanes beyond the
    /// relation arrays and the shared goal nodes, as integral constants.
    template<class Fn>
    void dispatch(Fn&& fn) const;

    /// What the lanes read for graph g of `instance`: the state row, its derived words (null if not needed) and the
    /// goal masks of the row (null: the instance's goal).
    /// Whether graph g has expansion rows.
    [[nodiscard]] bool has_actions(u64 g) const noexcept
    {
        return in.actions && in.actions->offsets[g + 1] > in.actions->offsets[g];
    }

    /// How many of the newest valid history steps of graph g its native cells encode.
    [[nodiscard]] u32 history_used(u64 g) const noexcept { return detail::history_used(source, g); }

    /// Whether graph g has constant literals (of its own goal, of its subgoal layers): its cells are a fixed list.
    template<u32 Rows>
    [[nodiscard]] bool has_constants(u64 g) const noexcept
    {
        return (in.goal_pos && in.goal_constants.rows && detail::constant_rows(in.goal_constants, g).count != 0) ||
               (has_layers(Rows) && in.subgoals.layers != 0 && in.subgoal_constants.rows &&
                detail::constant_rows(in.subgoal_constants, g).count != 0);
    }

    /// The cells of graph g of `v`'s instance (detail::cell_list of its row).
    template<u32 Rows>
    [[nodiscard]] detail::CellList cells_of(const detail::InstanceView& v, u64 g) const noexcept
    {
        if (!has_layers(Rows))
            return has_constants<Rows>(g) ? detail::cell_list(v, true, has_actions(g), false, false, true)
                                           : detail::cell_list(v, in.goal_pos != nullptr, has_actions(g));
        return detail::cell_list(v, in.goal_pos != nullptr, has_actions(g), in.subgoals.layers != 0,
                                 history_used(g) != 0, has_constants<Rows>(g));
    }

    /// Gives `row` the subgoal layers and history steps of graph g, stored in `layers`, when it has any. Out of line:
    /// rows without layers are the hot ones.
    [[gnu::noinline]] void attach_layers(u64 g, detail::RowLayers& layers, detail::RowInput& row) const noexcept
    {
        if (detail::bind_layers(source, g, layers))
            row.layers = &layers;
    }

    /// Computes the subgoal levels of a row that has subgoal layers, into `storage`; the state words, and so the
    /// derived words of the row, are final. Out of line, like attach_layers.
    [[gnu::noinline]] void bind_levels(const detail::InstanceView& v, const detail::RowInput& row,
                                       detail::RowLayers& layers, std::vector<u64>& storage) const noexcept
    {
        if (layers.subgoals.layers == 0)
            return;
        storage.resize(detail::effective_layer_words(v, layers.subgoals));
        detail::bind_levels(detail::SoloGroup{}, v, row, layers, storage.data());
    }

    /// The input of graph g; `layers` is the storage of its subgoal layers and history steps (the row refers to it iff
    /// it has any). `Lanes`: the batch has numeric rows.
    template<u32 Rows, bool Lanes>
    [[nodiscard]] detail::RowInput row_input(u64 g, const detail::InstanceView& v, u32* starts, u32* cursors,
                                             detail::RowLayers& layers, std::vector<u64>& mapped) const
    {
        detail::RowInput row{in.states.row(g), derived_of(g, v)};
        if (const SlotMapView map = map_of(g); map.data)
        {
            mapped.resize(u64{v.words} * (has_previous(Rows) ? 2u : 1u));
            const u32 slots = context.table().task(instance_of(g))->atoms().fluent_slots();
            map_fluent_words(map, {row.atoms, in.states.words}, {mapped.data(), v.words}, slots);
            row.atoms = mapped.data();
            if (has_previous(Rows) && in.previous.data)
            {
                map_fluent_words(map, {in.previous.row(g), in.previous.words}, {mapped.data() + v.words, v.words},
                                 slots);
                row.previous = mapped.data() + v.words;
            }
        }
        else if (has_previous(Rows) && in.previous.data)
            row.previous = in.previous.row(g);
        if (has_previous(Rows) && in.previous.data)
            row.previous_derived = previous_derived_of(g, v);
        if constexpr (Lanes)
            if (in.states.numeric_words != 0)
                row.numeric = in.states.row(g) + in.states.words;
        if (in.goal_pos)
        {
            row.goal_pos = in.goal_pos + g * in.goal_stride;
            row.goal_neg = in.goal_neg + g * in.goal_stride;
        }
        if (in.goal_derived_pos)
        {
            row.goal_derived_pos = in.goal_derived_pos + g * in.goal_derived_stride;
            row.goal_derived_neg = in.goal_derived_neg + g * in.goal_derived_stride;
        }
        if (in.goal_pos && in.goal_constants.rows)
            row.goal_constants = detail::constant_rows(in.goal_constants, g);
        if (in.actions)
        {
            const rl::Expansion& x = *in.actions;
            const u64 first = static_cast<u64>(x.offsets[g]);
            row.actions = {x.schema + first,
                           x.binding + first * x.label_width,
                           x.parent ? x.parent + first : nullptr,
                           x.label_width,
                           static_cast<u32>(x.offsets[g + 1] - x.offsets[g]),
                           g,
                           starts,
                           cursors,
                           x.index ? x.index + first : nullptr};
        }
        if constexpr (has_layers(Rows))
            attach_layers(g, layers, row);
        return row;
    }

    /// Whether the expansion rows of graph g are a slice of the expansion: ascending offsets inside the rows written.
    [[nodiscard]] bool action_slice_valid(u64 g) const noexcept
    {
        const rl::Expansion& x = *in.actions;
        return x.offsets[g] >= 0 && x.offsets[g] <= x.offsets[g + 1] && static_cast<u64>(x.offsets[g + 1]) <= x.capacity;
    }
};

/// Whether the subgoal layers or history steps of graph g cannot be encoded for its instance (`v`): a history count
/// outside [0, H], or masks narrower than the instance. The first graph of each kind is recorded in the member.
[[gnu::noinline]] inline bool refuse_layers(const FlatPass& p, Member& m, const detail::InstanceView& v, u64 g)
{
    switch (detail::layer_validity(v, p.source, g))
    {
        case detail::LayerValidity::Valid: return false;
        case detail::LayerValidity::BadHistoryCount: m.bad_history_count = std::min(m.bad_history_count, g); break;
        case detail::LayerValidity::NarrowSubgoals: m.narrow_subgoals = std::min(m.narrow_subgoals, g); break;
        case detail::LayerValidity::NarrowHistory: m.narrow_history = std::min(m.narrow_history, g); break;
        case detail::LayerValidity::BadHistoryAction:
            m.bad_history_action = std::min(m.bad_history_action, g);
            break;
    }
    return true;
}

/// The view of one instance, kept across the graphs of a range: consecutive graphs mostly share their instance.
class InstanceViews
{
public:
    explicit InstanceViews(const detail::ContextView& view) noexcept : m_view(view) {}

    [[nodiscard]] const detail::InstanceView& of(u32 instance) noexcept
    {
        if (instance != m_instance)
        {
            m_v = detail::instance_view(m_view, instance);
            m_instance = instance;
        }
        return m_v;
    }

private:
    const detail::ContextView& m_view;
    u32 m_instance = ~u32{0};
    detail::InstanceView m_v{};
};

/// Whether an input of the call's definition cannot be read in graph g of instance `v` (detail::input_fault).
inline bool refuse_inputs(const detail::SpecCall& call, const detail::InstanceView& v, u64 g)
{
    u64 row = 0;
    u32 column = 0;
    for (u32 k = 0; k < call.num_inputs; ++k)
        if (detail::input_fault(call.inputs[k], v, g, row, column) != detail::InputFault::Valid)
            return true;
    return false;
}

/// Calls `fn` with a std::bool_constant for each of the flags: the flags of a pass as template arguments of its range
/// functions.
template<class Fn>
void with_flags(Fn&& fn)
{
    fn();
}
template<class Fn, class... Flags>
void with_flags(Fn&& fn, bool flag, Flags... flags)
{
    const auto bind = [&](auto first)
    { with_flags([&](auto... others) { fn(first, others...); }, flags...); };
    flag ? bind(std::true_type{}) : bind(std::false_type{});
}

template<class Fn>
void FlatPass::dispatch(Fn&& fn) const
{
    if (view.previous)  // one pair of passes, for rows with and without layers and for contexts with and without nodes
        return with_flags(
            [&](auto with_lanes)
            {
                fn(std::integral_constant<u32, detail::k_row_layers | detail::k_row_previous>{}, with_lanes,
                   std::true_type{});
            },
            lanes);
    with_flags(
        [&](auto with_layers, auto with_lanes, auto nodes)
        { fn(std::integral_constant<u32, with_layers ? detail::k_row_layers : 0u>{}, with_lanes, nodes); },
        layered, lanes, view.goal_nodes);
}

/// Pass one of a member: validates its graphs, evaluates their derived words, counts them, and (relation-major) tallies
/// the tuples per relation. An invalid graph is recorded by kind and counts as empty. `Nodes`: the goal cells of the
/// context share nodes (ContextView::goal_nodes). `Custom`: the schema binds a definition, whose inputs are checked
/// before anything is read from them and whose custom cells and collections are counted beside the native cells.
/// `Sets`: the definition has node cells or general cells (FlatPass::sets).
template<u32 Rows, bool Lanes, bool Nodes, bool Custom = false, bool Sets = false>
void count_range(const FlatPass& p, u32 t)
{
    const auto [lo, hi] = ThreadPool::slice(p.graphs, t, p.members);
    const rl::TaskTable& table = p.context.table();
    Member& m = p.s.members[t];
    m.totals.assign(hi - lo, detail::GraphTotals{});
    m.entities = m.tuples = m.args = m.targets = m.history = m.numeric = 0;
    m.bad_id = m.narrow = m.bad_bits = m.narrow_goal = m.bad_goal_bits = m.bad_constants = k_none;
    m.narrow_subgoals = m.bad_subgoal_bits = m.narrow_history = m.bad_history_bits = m.bad_history_count = k_none;
    m.bad_history_action = k_none;
    m.bad_slice = m.bad_action_order = m.bad_action_label = m.omitted = k_none;
    m.virtual_scratch.resize(p.view.num_virtual);
    const bool keep_counts = Custom || p.relation_major || p.view.num_virtual != 0 || p.view.goal_nodes || p.layered ||
                             p.simple;
    if constexpr (Custom)
    {
        m.custom_totals.assign(hi - lo, detail::CustomTotals{0, 0, 0, 0, 0});
        m.collection_totals.assign(p.call.num_collections, 0);
        m.bad_input = m.too_many = k_none;
    }
    [[maybe_unused]] detail::SpecCall linked = p.call;
    const detail::SpecCall& call = has_links(Rows) ? linked : p.call;
    if (p.starts_stride)
    {
        m.action_starts.resize((hi - lo) * p.starts_stride);
        m.action_cursors.resize(p.view.num_schemas);
    }
    if (p.relation_major)
        m.tally.assign(p.R, 0);
    m.cell_counts.clear();
    InstanceViews views(p.view);
    for (u64 g = lo; g < hi; ++g)
    {
        const i32 id = p.in.task_ids ? p.in.task_ids[g] : 0;
        if (id < 0 || static_cast<u32>(id) >= p.view.num_instances)
        {
            m.bad_id = std::min(m.bad_id, g);
            continue;
        }
        const u32 instance = static_cast<u32>(id);
        const detail::InstanceView& v = views.of(instance);
        if (const auto validity = detail::row_validity(v, p.map_of(g).data ? v.words : p.in.states.words,
                                                       p.in.goal_pos != nullptr, p.in.goal_words,
                                                       p.in.goal_derived_pos != nullptr, p.in.goal_derived_words);
            validity != detail::RowValidity::Valid)
        {
            u64& bad = validity == detail::RowValidity::NarrowState ? m.narrow : m.narrow_goal;
            bad = std::min(bad, g);
            continue;
        }
        if (p.in.actions && !p.action_slice_valid(g))
        {
            m.bad_slice = std::min(m.bad_slice, g);
            continue;
        }
        if (has_layers(Rows) && refuse_layers(p, m, v, g))
            continue;
        if constexpr (Custom)
        {
            if (has_links(Rows) ? refuse_links(p.call, v, p.in.actions, g) : refuse_inputs(p.call, v, g))
            {
                m.bad_input = std::min(m.bad_input, g);
                continue;
            }
            if constexpr (has_links(Rows))
                if (!p.bind_link_tables(linked, g, m))
                {
                    m.too_many = std::min(m.too_many, g);
                    continue;
                }
        }
        detail::RowLayers layers;
        const detail::RowInput input = p.row_input<Rows, Lanes>(
            g, v, p.starts_stride ? m.action_starts.data() + (g - lo) * p.starts_stride : nullptr,
            m.action_cursors.data(), layers, m.mapped_state);
        const auto evaluate = [&](const u64* row, const u64* numeric, u64* dst, u64 stride)
        {
            std::fill_n(dst, stride, u64{0});
            if (detail::has_foreign_atom_bits(v, row))
                return;  // the row is refused after the pass
            const Task& task = *table.instance(instance).task;
            const WorkspaceLease workspace = task.workspace();
            auto& engine = workspace->engine();
            engine.set_state(row, v.words);
            engine.set_numeric(numeric);
            engine.build_view();
            workspace->axioms().evaluate();
            std::copy_n(engine.derived(), bits::words_for(task.atoms().derived_slots()), dst);
        };
        if (input.derived && p.evaluate)
            evaluate(input.atoms, input.numeric, p.s.derived.get() + g * p.s.derived_stride, p.s.derived_stride);
        if constexpr (has_previous(Rows))
            if (input.previous_derived && p.evaluate_previous)
                evaluate(input.previous,
                         p.in.previous.numeric_words != 0 ? p.in.previous.row(g) + p.in.previous.words : nullptr,
                         p.s.previous_derived.get() + g * p.s.previous_derived_stride, p.s.previous_derived_stride);
        if constexpr (has_links(Rows))
        {
            const u64 atoms = bits::words_for(v.derived_slots);
            for (const auto& [k, f, derived] : p.s.evaluated)
            {
                const detail::InputView& rows = p.call.inputs[k];
                const StateColumn& column = rows.states[f];
                for (u32 r = 0, count = atoms != 0 ? detail::link_count(rows, g) : 0u; r < count; ++r)
                {
                    const u64 at = detail::link_row(rows, g, r);
                    evaluate(column.words + at * column.stride, nullptr, derived + at * column.derived_stride,
                             column.derived_stride);
                }
            }
            if (p.s.evaluate_after && atoms != 0)
                for (i32 r = p.in.actions->offsets[g]; r < p.in.actions->offsets[g + 1]; ++r)
                {
                    const u64* state = p.call.succ + static_cast<u64>(r) * p.call.succ_stride;
                    const u64 stride = p.call.succ_derived_stride;
                    evaluate(state, p.in.actions->numeric_words != 0 ? state + p.in.actions->words : nullptr,
                             p.s.after_derived.data() + static_cast<u64>(r) * stride, stride);
                }
        }
        if (has_layers(Rows) && input.layers)
            p.bind_levels(v, input, layers, m.effective);
        const detail::CellList cells = detail::cell_list<Rows>(v, input);
        // a custom schema's graph: the custom cells' counts follow the native ones (none with empty inputs: such a
        // graph has no custom part)
        [[maybe_unused]] bool custom_empty = false;
        [[maybe_unused]] detail::CustomCells custom{nullptr, 0u, 0u};
        if constexpr (Custom)
        {
            custom_empty = detail::custom_graph_empty(p.call, g);
            if (!custom_empty)
                custom = detail::custom_cells(p.call.custom, instance);
        }
        u32* cell_counts = nullptr;
        if (keep_counts)
        {
            const usize at = m.cell_counts.size();
            m.cell_counts.resize(at + cells.count + custom.count + (Sets && !custom_empty ? p.set_counts : 0u));
            cell_counts = m.cell_counts.data() + at;
        }
        detail::GraphTotals& totals = m.totals[g - lo];
        totals = detail::count_graph<Rows, Nodes>(v, input, cell_counts, m.virtual_scratch.data());
        if constexpr (Custom)
        {
            // the custom cells and collections, and what they add to the native blocks
            if (!custom_empty)
            {
                u32* counts = cell_counts + cells.count;
                detail::BoundItems bound;
                bound.input = detail::k_unbound;
                m.custom_totals[g - lo] = detail::count_custom_graph<Rows, Sets>(
                    totals, call, instance, v, input, g, counts, m.virtual_scratch.data(), bound);
            }
        }
        if (has_links(Rows) && (totals.flags & detail::k_graph_too_many_pairs) != 0u)
        {
            m.too_many = std::min(m.too_many, g);
            continue;
        }
        if (totals.flags & (detail::k_graph_bad_row | detail::k_graph_bad_goal | detail::k_graph_bad_action_order |
                            detail::k_graph_bad_action_label | detail::k_graph_bad_layers |
                            detail::k_graph_bad_history | detail::k_graph_bad_constants |
                            detail::k_graph_omitted_literal))
        {
            if (totals.flags & detail::k_graph_bad_row)
                m.bad_bits = std::min(m.bad_bits, g);
            else if (totals.flags & detail::k_graph_bad_goal)
                m.bad_goal_bits = std::min(m.bad_goal_bits, g);
            else if (totals.flags & detail::k_graph_bad_constants)
                m.bad_constants = std::min(m.bad_constants, g);
            else if (totals.flags & detail::k_graph_bad_layers)
                m.bad_subgoal_bits = std::min(m.bad_subgoal_bits, g);
            else if (totals.flags & detail::k_graph_bad_history)
                m.bad_history_bits = std::min(m.bad_history_bits, g);
            else if (totals.flags & detail::k_graph_bad_action_label)
                m.bad_action_label = std::min(m.bad_action_label, g);
            else if (totals.flags & detail::k_graph_omitted_literal)
            {
                if (g < m.omitted)
                {
                    m.omitted = g;
                    m.omitted_fault = detail::omitted_input_fault(p.context, instance, input, "row " + std::to_string(g));
                }
            }
            else
                m.bad_action_order = std::min(m.bad_action_order, g);
            continue;
        }
        m.entities += totals.entities;
        m.tuples += totals.tuples;
        m.args += totals.args;
        m.targets += totals.targets;
        m.history += totals.history_steps;
        if constexpr (Lanes)
            m.numeric += detail::numeric_slot_count(v);
        if (p.relation_major)
            for (u32 i = 0; i < cells.count; ++i)
                m.tally[cells.cells[i].relation] += cell_counts[i];
        if constexpr (Custom)
        {
            if (custom_empty)
                continue;
            const detail::CustomTotals& sizes = m.custom_totals[g - lo];
            m.entities = detail::add_saturated(m.entities, sizes.entities);
            m.tuples = detail::add_saturated(m.tuples, sizes.tuples);
            m.args = detail::add_saturated(m.args, sizes.args);
            m.targets += sizes.targets;
            if constexpr (Sets)
                for (u32 k = 0; k < p.call.custom.num_node_cells; ++k)
                    if (const detail::NodeCell& cell = detail::node_tables(p.call.custom).cells[k];
                        cell.block == static_cast<u32>(detail::NodeBlock::Own))
                        m.collection_totals[cell.collection] += cell_counts[cells.count + custom.count + 2 * k];
            for (u32 k = 0; k < p.call.num_collections; ++k)
                if (!Sets || p.call.collections[k].input != detail::k_no_node_input)
                    m.collection_totals[k] += detail::collection_rows<Rows>(p.call, k, g);
            if (p.relation_major)
                for (u32 i = 0; i < custom.count; ++i)
                    m.tally[custom.cells[i].relation] += cell_counts[cells.count + i];
        }
    }
}

/// The views of a custom schema's inputs for a call (s.inputs) and the call (s.call). Throws for an
/// input list that is not the definition's, a missing required input and arrays that do not fit their input's kind.
void bind_inputs(const EncodingContext& context, const EncodeInput& in, EncodeScratch::Impl& s);

/// Pass one of member t for a custom schema: count_range with the definition's inputs, cells and collections.
void count_custom_range(const FlatPass& p, u32 t);
/// The passes of a lean custom schema (FlatPass::lean, encode_lean.cpp). The count: per graph the checks of
/// count_range, its tuples and arguments and the counts of the relations that keep them (LeanRelation::stored), with
/// the Member's totals and tallies; the native totals are not kept, a graph's native part being its objects. The fill:
/// the objects and collections of each graph, then each relation over all of them by its routine.
void count_lean_range(const FlatPass& p, u32 t);
template<class I>
void fill_lean_range(const FlatPass& p, const FlatBuffers& b, const CollectionOut<I>* collections, u32 t);

/// Pass two of a custom schema over the members of `pool`: each graph's native and custom cells in one traversal into
/// the relation arrays of `work`, and the collections' entities and arrays of `out`.
void fill_custom(const FlatPass& p, const FlatBuffers& work, const FlatBuffers& out, IndexType index, ThreadPool& pool);

/// A call of one graph that the lean program encodes (applies), without the passes: one setup binds the call, count
/// validates and counts the graph into the object, and fill writes it from the same bindings and counts. Both layouts
/// place the cells of one graph alike (segment r). A graph that count finds invalid goes to the passes, whose count
/// names its fault.
class LeanSingle
{
public:
    /// The most inputs and collections of a definition that this form binds (more: the passes).
    static constexpr u32 k_inputs = 16;
    static constexpr u32 k_collections = 8;
    /// The cell counts held in the object (more: in the scratch).
    static constexpr u32 k_counts = 64;

    /// Whether `in` is a call of one graph of `context`'s lean program (FlatPass::lean_custom) that this form binds:
    /// one state row with no numeric words, the derived words given or not read, and none of the lanes of goals,
    /// subgoals, history, actions, slot maps or horizons, whose checks in FlatEncoder::count all pass.
    [[nodiscard]] static bool applies(const EncodingContext& context, const EncodeInput& in) noexcept;

    /// Binds the call: throws for its inputs as FlatEncoder::count does (bind_inputs, check_counters). `s` keeps the
    /// views of the inputs.
    LeanSingle(const EncodingContext& context, const EncodeInput& in, EncodeScratch::Impl& s);
    LeanSingle(const LeanSingle&) = delete;
    LeanSingle& operator=(const LeanSingle&) = delete;

    /// Validates and counts the graph: false, with nothing counted, for one that FlatEncoder::count refuses.
    [[nodiscard]] bool count();
    /// The sizes of the counted graph; k_overflow_index set where one does not fit the index type.
    [[nodiscard]] const FlatSizes& sizes() const noexcept { return m_sizes; }
    /// The entities of each collection (SpecProgram::collections order).
    [[nodiscard]] std::span<const u64> collections() const noexcept { return {m_collection_sizes, m_num_collections}; }
    /// Writes the counted graph into `out` (arrays with room for its sizes, as FlatEncoder::fill takes them).
    template<class I>
    void fill(const FlatBuffers& out) const;

private:
    const EncodingContext& m_context;
    const EncodeInput& m_in;
    EncodeScratch::Impl& m_s;
    const LeanProgram& m_lean;
    InstanceView m_v;
    u32 m_instance = 0;
    u32 m_num_collections = 0;
    bool m_present = false;  // the graph has a custom part (CustomTotals::present)
    FlatSizes m_sizes{};
    const u64* m_atoms = nullptr;
    const u64* m_derived = nullptr;
    u32* m_counts = nullptr;  // [cells of the instance]
    u32 m_local[k_counts];
    const u64* m_sources[k_words_input + k_inputs];  // the word sources (LeanGraph::sources)
    u32 m_items[k_inputs];                            // LeanGraph::items
    const i32* m_rows[k_inputs];                      // LeanGraph::rows
    u64 m_collection_sizes[k_collections];
};
}  // namespace mymyr::encoding::detail
