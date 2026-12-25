#include "mymyr/encoding/encoder.hpp"

#include "encode_range.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/encoding/detail/node_bounds.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

namespace mymyr::encoding
{
namespace
{
using detail::has_layers;
using detail::k_none;
using detail::Member;
using detail::members_for;
using detail::run;

[[nodiscard]] u64 index_limit(IndexType index)
{
    return static_cast<u64>(index == IndexType::I64 ? std::numeric_limits<i64>::max()
                                                    : std::numeric_limits<i32>::max());
}

[[noreturn]] void invalid(const std::string& why) { throw std::invalid_argument("mymyr: encoding: " + why); }
}  // namespace

namespace detail
{
void check_index_range(u64 value, IndexType index, const char* what)
{
    const bool wide = index == IndexType::I64;
    if (value <= index_limit(index))
        return;
    throw std::overflow_error("mymyr: encoding: the batch needs " + std::to_string(value) + " " + what + ", more than " +
                              (wide ? "int64" : "int32") + " indices hold" + (wide ? "" : "; use index_dtype='int64'"));
}
}  // namespace detail

namespace
{
rl::ArrayShape shape1(u64 n) { return {static_cast<i64>(n)}; }
rl::ArrayShape shape2(u64 n, u64 m) { return {static_cast<i64>(n), static_cast<i64>(m)}; }

}  // namespace

EncodeScratch::EncodeScratch() : m_impl(std::make_unique<Impl>()) {}
EncodeScratch::~EncodeScratch() = default;


EncodeScratch& EncodeScratch::of_this_thread()
{
    thread_local EncodeScratch scratch;
    return scratch;
}

namespace
{
using detail::count_range;
using detail::FlatPass;
using detail::InstanceViews;
using Scratch = EncodeScratch::Impl;

/// Drops the count of a scratch when a call that counts and writes a batch itself (encode, encode_into,
/// encode_capacity) returns or throws: fill() takes only the count of the count() call just before it.
struct DropCount
{
    Scratch& s;
    ~DropCount() { s.counted = false; }
};

/// Whether two inputs read the same buffers with the same shape: every pointer, stride and width equal.
bool same_input(const EncodeInput& a, const EncodeInput& b)
{
    const auto same_layers = [](const LayerInput& x, const LayerInput& y)
    {
        return x.pos == y.pos && x.neg == y.neg && x.stride == y.stride && x.layers == y.layers && x.words == y.words &&
               x.derived_pos == y.derived_pos && x.derived_neg == y.derived_neg &&
               x.derived_stride == y.derived_stride && x.derived_words == y.derived_words;
    };
    const auto same_constants = [](const ConstantInput& x, const ConstantInput& y)
    { return x.rows == y.rows && x.stride == y.stride && x.capacity == y.capacity && x.width == y.width; };
    const auto& ha = a.horizon;
    const auto& hb = b.horizon;
    return ha.nodes.data == hb.nodes.data && ha.nodes.rows == hb.nodes.rows && ha.nodes.words == hb.nodes.words &&
           ha.nodes.stride == hb.nodes.stride && ha.nodes.numeric_words == hb.nodes.numeric_words &&
           ha.graphs == hb.graphs && ha.node_offsets == hb.node_offsets && ha.edge_offsets == hb.edge_offsets &&
           ha.edge_src == hb.edge_src && ha.edge_dst == hb.edge_dst && ha.edge_schema == hb.edge_schema &&
           ha.edge_binding == hb.edge_binding && ha.label_width == hb.label_width &&
           same_layers(a.subgoals, b.subgoals) && same_layers(a.history.masks, b.history.masks) &&
           a.history.dt == b.history.dt && a.history.count == b.history.count &&
           a.history.action_schema == b.history.action_schema && a.history.action_binding == b.history.action_binding &&
           a.history.action_width == b.history.action_width && a.states.data == b.states.data &&
           a.states.rows == b.states.rows && a.states.words == b.states.words &&
           a.states.stride == b.states.stride && a.states.numeric_words == b.states.numeric_words &&
           a.previous.data == b.previous.data && a.previous.rows == b.previous.rows &&
           a.previous.words == b.previous.words && a.previous.stride == b.previous.stride &&
           a.previous.numeric_words == b.previous.numeric_words && a.previous_derived == b.previous_derived &&
           a.previous_derived_stride == b.previous_derived_stride &&
           a.slot_map == b.slot_map && a.slot_map_size == b.slot_map_size && a.slot_maps == b.slot_maps &&
           a.task_ids == b.task_ids && a.derived == b.derived && a.derived_stride == b.derived_stride &&
           a.goal_pos == b.goal_pos && a.goal_neg == b.goal_neg && a.goal_stride == b.goal_stride &&
           a.goal_words == b.goal_words && a.goal_derived_pos == b.goal_derived_pos &&
           a.goal_derived_neg == b.goal_derived_neg && a.goal_derived_stride == b.goal_derived_stride &&
           a.goal_derived_words == b.goal_derived_words && a.actions == b.actions &&
           same_constants(a.goal_constants, b.goal_constants) && same_constants(a.subgoal_constants, b.subgoal_constants) &&
           a.inputs == b.inputs && a.num_inputs == b.num_inputs;
}

/// Pass two of a member: the positions (relation-major) and the contents of its graphs. `Nodes` as in count_range.
template<class I, u32 Rows, bool Lanes, bool Nodes>
void fill_range(const FlatPass& p, const FlatBuffers& b, u32 t)
{
    const auto [lo, hi] = ThreadPool::slice(p.graphs, t, p.members);
    const detail::GraphOut<I> out{p.graphs,
                                  static_cast<I*>(b.num_objects),
                                  static_cast<I*>(b.relation_counts),
                                  static_cast<I*>(b.relation_offsets),
                                  static_cast<I*>(b.relation_arg_offsets),
                                  static_cast<I*>(b.relation_args),
                                  b.entity_role,
                                  static_cast<I*>(b.entity_ref),
                                  b.goal_complete,
                                  static_cast<I*>(b.target_offsets),
                                  static_cast<I*>(b.target_entity),
                                  b.target_group,
                                  static_cast<I*>(b.history_offsets),
                                  static_cast<I*>(b.history_entity),
                                  b.history_dt,
                                  p.numeric_dtype == NumericDtype::F32 ? static_cast<f32*>(b.numeric_values) : nullptr,
                                  p.numeric_dtype == NumericDtype::F64 ? static_cast<f64*>(b.numeric_values) : nullptr,
                                  p.s.sizes.tuples - p.s.numeric_total};
    const detail::SimpleOut<I> simple{static_cast<I*>(b.node_offsets), static_cast<I*>(b.edge_offsets), b.node_label,
                                      static_cast<I*>(b.edge_index),
                                      b.edge_index ? static_cast<I*>(b.edge_index) + b.edge_stride : nullptr,
                                      b.edge_label, b.node_value};
    I* entity_offsets = static_cast<I*>(b.entity_offsets);
    Member& m = p.s.members[t];
    u64 entity = m.entity_start, tuple = m.tuple_start, arg = m.arg_start, target = m.target_start,
        history = m.history_start, numeric = m.numeric_start;
    u32* virtual_scratch = m.virtual_scratch.empty() ? nullptr : m.virtual_scratch.data();
    InstanceViews views(p.view);
    // fills graph g; `graph_counts` are its cell counts (null unless the pass kept them)
    auto fill_one = [&](u64 g, const u32* graph_counts)
    {
        const u32 instance = p.instance_of(g);
        const detail::InstanceView& v = views.of(instance);
        const detail::GraphTotals& totals = m.totals[g - lo];
        detail::RowLayers layers;
        const detail::RowInput row = p.row_input<Rows, Lanes>(
            g, v, p.starts_stride ? m.action_starts.data() + (g - lo) * p.starts_stride : nullptr,
            m.action_cursors.data(), layers, m.mapped_state);
        if (has_layers(Rows) && row.layers)
            p.bind_levels(v, row, layers, m.effective);
        entity_offsets[g] = static_cast<I>(entity);
        b.task_ids[g] = p.in.task_ids ? p.in.task_ids[g] : 0;
        if (p.relation_major)
            detail::fill_graph_relation_major<I, Rows, Nodes>(v, row, g, entity, totals, out, target,
                                                              virtual_scratch, graph_counts, history);
        else
            detail::fill_graph<I, Rows, true, Nodes>(v, row, g, tuple, arg, entity, totals, out, target,
                                                     virtual_scratch, graph_counts, history, numeric);
        if constexpr (Lanes)
            if (p.simple)
                detail::simple_fill_graph<I>(p.simple_params, simple, out, p.cells_of<Rows>(v, g), graph_counts,
                                             p.relation_major, g,
                                             {entity, totals.entities, tuple, totals.tuples, arg, totals.args,
                                              row.numeric, v.numeric_storage});
        entity += totals.entities;
        tuple += totals.tuples;
        arg += totals.args;
        target += totals.targets;
        if constexpr (Lanes)
            numeric += detail::numeric_slot_count(v);
        if constexpr (has_layers(Rows))
            history += totals.history_steps;
    };
    const auto cells_of = [&](u64 g) { return p.cells_of<Rows>(views.of(p.instance_of(g)), g); };
    detail::fill_member<I>(m, {p.graphs, p.R, p.relation_major, p.s.arity.data()}, lo, hi, out.relation_offsets,
                           out.relation_arg_offsets, fill_one, cells_of);
}

/// Throws unless the static capacities and sizes are given exactly when the schema shares its statics.
void check_static_arguments(const EncodingSchema& schema, const StaticShape* capacities, const ExtraSizes* extra)
{
    if (schema.shared_statics() && (!capacities || !extra))
        invalid("the schema shares its statics: the capacity form needs the capacities and the sizes of the static blocks");
    if (!schema.shared_statics() && capacities)
        invalid("the schema repeats its statics: the capacity form takes no capacities of static blocks");
}

/// Whether the batch of `sizes` and `extra` exceeds the capacities.
bool exceeds_capacity(const EncodingSchema& schema, const FlatSizes& sizes, const ExtraSizes& extra,
                      const BatchShape& capacities, const StaticShape* static_capacities,
                      std::span<const u64> collection_capacities)
{
    for (usize k = 0; k < extra.collections.size(); ++k)
        if (extra.collections[k] > collection_capacities[k])
            return true;
    return sizes.entities > capacities.entities || sizes.args > capacities.args || sizes.targets > capacities.targets ||
           sizes.history > capacities.history ||
           (schema.stores_numeric_values() && extra.numeric > capacities.numeric) ||
           (static_capacities && (extra.statics.instances > static_capacities->instances ||
                                  extra.statics.args > static_capacities->args));
}

/// Throws unless `collection_capacities` has one entry per collection of the schema's definition.
void check_collection_capacities(const EncodingSchema& schema, std::span<const u64> collection_capacities)
{
    const usize n = schema.spec() ? schema.spec()->collections.size() : 0;
    if (collection_capacities.size() != n)
        invalid("the schema's definition has " + std::to_string(n) + " collections, " +
                std::to_string(collection_capacities.size()) + " collection capacities are given");
}

/// The distinct instances of the rows of a call, ascending, into s.present.
void collect_instances(const EncodeInput& in, u32 instances, Scratch& s)
{
    s.present.clear();
    const u64 rows = in.states.rows;
    if (rows == 0)
        return;
    if (!in.task_ids)
    {
        s.present.push_back(0);
        return;
    }
    if (s.seen.size() < instances)
        s.seen.assign(instances, 0);
    i32 previous = -1;
    for (u64 g = 0; g < rows; ++g)
    {
        const i32 id = in.task_ids[g];
        if (id == previous)
            continue;
        previous = id;
        if (!s.seen[static_cast<u32>(id)])
        {
            s.seen[static_cast<u32>(id)] = 1;
            s.present.push_back(static_cast<u32>(id));
        }
    }
    std::ranges::sort(s.present);
    for (const u32 id : s.present)
        s.seen[id] = 0;
}

/// Writes the static blocks of the instances in s.present: the arrays of `out` from `static_task_ids` to
/// `static_relations`.
template<class I>
void write_static_blocks(const EncodingSchema& schema, const detail::ContextView& view, const Scratch& s,
                         const FlatBuffers& out)
{
    const std::span<const u32> relations = schema.static_relations();
    const u64 Rs = relations.size();
    I* offsets = static_cast<I*>(out.static_offsets);
    I* arg_offsets = static_cast<I*>(out.static_arg_offsets);
    I* args = static_cast<I*>(out.static_args);
    u64 tuples = 0, positions = 0, block = 0;
    for (const u32 id : s.present)
    {
        const detail::InstanceView v = detail::instance_view(view, id);
        out.static_task_ids[block] = static_cast<i32>(id);
        detail::fill_static_block<I>(v, view.static_relations, view.num_static, block * Rs, tuples, positions, offsets,
                                     arg_offsets, args);
        const detail::StaticTotals totals = detail::static_block_totals(v);
        tuples += totals.tuples;
        positions += totals.args;
        ++block;
    }
    offsets[block * Rs] = static_cast<I>(tuples);
    arg_offsets[block * Rs] = static_cast<I>(positions);
    for (u64 k = 0; k < Rs; ++k)
        static_cast<I*>(out.static_relations)[k] = static_cast<I>(relations[k]);
}
}  // namespace

FlatEncoder::FlatEncoder()
{
    static std::atomic<u64> next{1};
    m_id = next.fetch_add(1, std::memory_order_relaxed);
}

std::shared_ptr<const FlatEncoder> FlatEncoder::create(rl::TaskTablePtr table, const FlatOptions& options)
{
    if (!table)
        invalid("an encoder needs a task table");
    auto encoder = std::shared_ptr<FlatEncoder>(new FlatEncoder());
    encoder->m_schema = EncodingSchema::create(*table, options);
    encoder->m_table_fingerprint = table->fingerprint();
    encoder->m_context = EncodingContext::create(std::move(table), encoder->m_schema);
    return encoder;
}

std::shared_ptr<const FlatEncoder> FlatEncoder::create(TaskPtr task, const FlatOptions& options)
{
    if (task && !task->atoms().frozen() && options.horizon.mode == HorizonMode::None)
        task = task->frozen();
    return create(rl::TaskTable::single(std::move(task)), options);
}

std::shared_ptr<const FlatEncoder> FlatEncoder::create(rl::TaskTablePtr table, const EncodingSpec& spec,
                                                       const PhysicalOptions& physical)
{
    if (!table)
        invalid("an encoder needs a task table");
    const std::shared_ptr<const SpecProgram>& program = spec.program();
    if (program->is_preset())
        return create(std::move(table), with_physical(*program->preset, physical));
    auto encoder = std::shared_ptr<FlatEncoder>(new FlatEncoder());
    encoder->m_schema = EncodingSchema::create(*table, spec, physical);
    encoder->m_table_fingerprint = table->fingerprint();
    encoder->m_context = EncodingContext::create(std::move(table), encoder->m_schema);
    return encoder;
}

std::shared_ptr<const FlatEncoder> FlatEncoder::create(TaskPtr task, const EncodingSpec& spec,
                                                       const PhysicalOptions& physical)
{
    if (task && !task->atoms().frozen())
        task = task->frozen();
    return create(rl::TaskTable::single(std::move(task)), spec, physical);
}

void FlatEncoder::check_layer_inputs(const EncodeInput& in) const
{
    // a literal has a column for each object of the widest predicate
    const u32 width = detail::k_constant_objects + m_context->max_arity();
    const auto check_constants = [width](const ConstantInput& c, const char* what, bool masks)
    {
        if (!c.rows)
            return;
        if (!masks)
            invalid(std::string("the constant literals of the ") + what + " need the " + what + " masks");
        if (c.width < width)
            invalid(std::string("the constant literals of the ") + what + " have " + std::to_string(c.width) +
                    " columns, at least " + std::to_string(width) + " are needed (3 + the widest predicate's arity)");
        if (c.stride != 0 && c.stride < u64{c.capacity} * c.width)
            invalid(std::string("the row stride of the constant literals of the ") + what +
                    " is smaller than their rows");
    };
    check_constants(in.goal_constants, "goals", in.goal_pos != nullptr);
    check_constants(in.subgoal_constants, "subgoal layers", in.subgoals.layers != 0);
    const auto check_layers = [](const LayerInput& l, const char* what, bool rows_share)
    {
        if (l.layers == 0)
            return;
        if (!l.pos || !l.neg)
            invalid(std::string(what) + " need both their positive and negative masks");
        if ((l.derived_pos == nullptr) != (l.derived_neg == nullptr))
            invalid(std::string(what) + " need both their positive and negative derived masks");
        if (l.stride < u64{l.layers} * l.words && !(rows_share && l.stride == 0))
            invalid(std::string("the row stride of the ") + what + " is smaller than their layers");
        if (l.derived_pos && l.derived_stride < u64{l.layers} * l.derived_words &&
            !(rows_share && l.derived_stride == 0))
            invalid(std::string("the derived row stride of the ") + what + " is smaller than their layers");
    };
    if (in.subgoals.layers != 0)
    {
        if (!m_schema->has_subgoals())
            invalid("subgoal layers are given, but the schema has no subgoal relations");
        if (in.subgoals.layers > m_schema->options().max_goal_level)
            invalid(std::to_string(in.subgoals.layers) + " subgoal layers are given, the schema has " +
                    std::to_string(m_schema->options().max_goal_level) + " levels");
        check_layers(in.subgoals, "subgoal layers", true);
    }
    const HistoryInput& h = in.history;
    if (h.action_schema && !m_schema->options().history_actions)
        invalid("history actions are given, but the schema has no history actions (history_actions)");
    if (h.masks.layers != 0)
    {
        if (!m_schema->has_history())
            invalid("history steps are given, but the schema has no history relations");
        if (!h.dt)
            invalid("the history steps need their dt");
        // steps of actions alone have no masks
        if (h.action_schema && !h.masks.pos && !h.masks.neg && !h.masks.derived_pos && !h.masks.derived_neg)
        {
            if (h.masks.words != 0 || h.masks.derived_words != 0)
                invalid("history steps without masks must have 0 words");
        }
        else
            check_layers(h.masks, "history steps", false);
    }
    if (h.action_schema)
    {
        const u32 width = m_context->table().label_width();
        if (h.action_width < width)
            invalid("the history actions have bindings of " + std::to_string(h.action_width) +
                    " columns, below the table's largest action arity " + std::to_string(width));
        if (h.action_width != 0 && !h.action_binding)
            invalid("the history actions need their bindings");
    }
}

namespace
{
/// The most rows of a graph with the offsets `offsets` (those that decrease are refused later).
u64 most_rows(const i32* offsets, u64 graphs)
{
    i64 most = 0;
    for (u64 g = 0; g < graphs; ++g)
        most = std::max(most, i64{offsets[g + 1]} - offsets[g]);
    return static_cast<u64>(most);
}
}  // namespace

u64 FlatEncoder::graphs_of(const EncodeInput& in) const noexcept
{
    return m_schema->has_horizon() ? in.horizon.graphs : in.states.rows;
}

FlatSizes FlatEncoder::count(const EncodeInput& in, ThreadPool& pool, EncodeScratch& scratch, ExtraSizes* extra) const
{
    const EncodingContext& context = *m_context;
    Scratch& s = scratch.impl();
    // what fill() reads of a count, reset for every schema kind: the counts of an earlier call never outlive this one
    s.counted = false;
    s.numeric_total = 0;
    s.static_sizes = {};
    s.collection_sizes.clear();
    if (extra)
        *extra = {};
    if (m_schema->has_horizon() && (in.slot_map || in.slot_maps))
        invalid("slot-mapped states require an encoder without a horizon");
    if ((in.inputs || in.num_inputs) && !m_schema->custom())
        invalid("inputs are given, but the schema binds no relation definition with inputs");
    if (m_schema->has_horizon())
        return count_horizon(in, pool, scratch);
    if (in.horizon.graphs != 0 || in.horizon.node_offsets || in.horizon.nodes.rows != 0)
        invalid("a horizon is given, but the schema has no horizon mode");
    const bool relation_major = m_schema->options().layout == Layout::Relation;
    const u64 graphs = in.states.rows;
    const u32 R = static_cast<u32>(m_schema->num_relations());
    const rl::StateBatchView& states = in.states;

    // 1. check what does not depend on a row
    if (states.numeric_words != table().numeric_words())
        invalid("the state rows have " + std::to_string(states.numeric_words) + " numeric words, the table's rows have " +
                std::to_string(table().numeric_words()));
    if (graphs && !states.data)
        invalid("the state buffer is null");
    if (states.stride && states.stride < u64{states.words} + states.numeric_words)
        invalid("the state row stride is smaller than its width");
    if (in.derived && in.derived_stride < context.max_derived_words())
        invalid("the derived row stride is smaller than the derived words of an instance");
    if (m_schema->reads_previous())
    {
        const rl::StateBatchView& previous = in.previous;
        if (graphs && states.words + states.numeric_words && !previous.data)
            invalid("this schema compares with a previous state, which the call does not give: at the first state of "
                    "an episode it is the state itself");
        if (graphs && (previous.rows != graphs || previous.words != states.words ||
                       previous.numeric_words != states.numeric_words))
            invalid("the previous states are " + std::to_string(previous.rows) + " rows of " +
                    std::to_string(previous.words + previous.numeric_words) + " words, the states " +
                    std::to_string(graphs) + " rows of " + std::to_string(states.words + states.numeric_words));
        if (previous.stride && previous.stride < u64{previous.words} + previous.numeric_words)
            invalid("the row stride of the previous states is smaller than their width");
        if (in.previous_derived && in.previous_derived_stride < context.max_derived_words())
            invalid("the derived row stride of the previous states is smaller than the derived words of an instance");
    }
    else if (in.previous.data || in.previous_derived)
        invalid("previous states are given, but no part of the goals in the schema compares with them");
    if (in.goal_pos && !m_schema->has_goal_complete())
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
    check_layer_inputs(in);
    if (const rl::Expansion* x = in.actions)
    {
        if (!m_schema->reads_actions())
            invalid("actions are given, but the schema has no action relations");
        if (!x->offsets || !x->schema || !x->binding)
            invalid("the action expansion needs its offsets, schema and binding arrays");
        if (x->overflow())
            invalid("the action expansion overflowed: it has " + std::to_string(x->total) + " rows for a capacity of " +
                    std::to_string(x->capacity) + " and rows of " + std::to_string(x->words) + " words (" +
                    std::to_string(x->words_needed) + " needed)");
        if (x->label_width < context.table().label_width())
            invalid("the action expansion's label width " + std::to_string(x->label_width) +
                    " is below the table's largest action arity " + std::to_string(context.table().label_width()));
    }
    if (R && graphs > std::numeric_limits<u64>::max() / R - 1)
        throw std::overflow_error("mymyr: encoding: the batch has too many cells");
    if (m_schema->custom())
        detail::bind_inputs(context, in, s);
    {
        // the 32-bit counters of a graph: its entities and the tuples of each cell, which the inputs' extents bound
        const u32 keep = m_schema->options().history_max_steps.value_or(0);
        const u64 steps = keep != 0 ? std::min<u64>(in.history.masks.layers, keep) : in.history.masks.layers;
        const u64 literals = u64{in.goal_constants.rows ? in.goal_constants.capacity : 0u} +
                             (in.subgoal_constants.rows ? in.subgoal_constants.capacity : 0u);
        std::vector<u64> items;
        if (m_schema->custom())
            for (const detail::InputView& v : s.inputs)
                items.push_back(v.offsets ? std::min<u64>(most_rows(v.offsets, graphs), v.keep_last)
                                          : detail::used_items(v));
        context.check_counters(steps, literals, in.actions ? in.actions->capacity : 0, items);
    }
    const bool evaluate = !in.derived && context.max_derived_words() > 0;
    s.derived_stride = in.derived ? in.derived_stride : context.max_derived_words();
    if (evaluate && graphs * s.derived_stride > s.derived_capacity)
    {
        s.derived_capacity = graphs * s.derived_stride;
        s.derived = std::make_unique_for_overwrite<u64[]>(s.derived_capacity);
    }
    const bool evaluate_previous =
        m_schema->reads_previous() && !in.previous_derived && context.max_derived_words() > 0;
    s.previous_derived_stride = in.previous_derived ? in.previous_derived_stride : context.max_derived_words();
    if (evaluate_previous && graphs * s.previous_derived_stride > s.previous_derived_capacity)
    {
        s.previous_derived_capacity = graphs * s.previous_derived_stride;
        s.previous_derived = std::make_unique_for_overwrite<u64[]>(s.previous_derived_capacity);
    }
    const u32 members = members_for(graphs, pool);
    s.members.resize(members);

    // 2. validate, evaluate and count, in parallel over the graphs
    const detail::ContextView view = context.view();
    const FlatPass pass{in, s, context, view, graphs, members, R, relation_major, evaluate, evaluate_previous,
                    in.actions ? u64{view.num_schemas} + 1 : 0};
    run(pool, members,
        [&pass](u32 t)
        {
            if (pass.custom)
                detail::count_custom_range(pass, t);
            else
                pass.dispatch([&](auto rows, auto lanes, auto nodes) { count_range<rows, lanes, nodes>(pass, t); });
        });
    u64 bad_id = k_none, narrow = k_none, bad_bits = k_none, narrow_goal = k_none, bad_goal_bits = k_none;
    u64 bad_slice = k_none, bad_action_order = k_none, bad_action_label = k_none, bad_constants = k_none;
    u64 narrow_subgoals = k_none, bad_subgoal_bits = k_none, narrow_history = k_none, bad_history_bits = k_none,
        bad_history_count = k_none, bad_history_action = k_none, omitted = k_none, bad_input = k_none,
        too_many = k_none;
    const std::string* omitted_fault = nullptr;
    for (const Member& m : s.members)
    {
        if (m.omitted < omitted)
        {
            omitted = m.omitted;
            omitted_fault = &m.omitted_fault;
        }
        narrow_subgoals = std::min(narrow_subgoals, m.narrow_subgoals);
        bad_subgoal_bits = std::min(bad_subgoal_bits, m.bad_subgoal_bits);
        narrow_history = std::min(narrow_history, m.narrow_history);
        bad_history_bits = std::min(bad_history_bits, m.bad_history_bits);
        bad_history_count = std::min(bad_history_count, m.bad_history_count);
        bad_history_action = std::min(bad_history_action, m.bad_history_action);
        bad_slice = std::min(bad_slice, m.bad_slice);
        bad_action_order = std::min(bad_action_order, m.bad_action_order);
        bad_action_label = std::min(bad_action_label, m.bad_action_label);
        bad_id = std::min(bad_id, m.bad_id);
        narrow = std::min(narrow, m.narrow);
        bad_bits = std::min(bad_bits, m.bad_bits);
        narrow_goal = std::min(narrow_goal, m.narrow_goal);
        bad_goal_bits = std::min(bad_goal_bits, m.bad_goal_bits);
        bad_constants = std::min(bad_constants, m.bad_constants);
        if (pass.custom)
        {
            bad_input = std::min(bad_input, m.bad_input);
            too_many = std::min(too_many, m.too_many);
        }
    }
    const rl::TaskTable& table = this->table();
    if (bad_id != k_none)
        invalid("task id " + std::to_string(in.task_ids[bad_id]) + " of row " + std::to_string(bad_id) +
                " is outside the table's " + std::to_string(table.size()) + " instances");
    if (narrow != k_none)
        invalid("row " + std::to_string(narrow) + " has " + std::to_string(states.words) +
                " words, its instance needs " + std::to_string(table.instance(pass.instance_of(narrow)).words));
    if (narrow_goal != k_none)
    {
        const detail::InstanceView v = detail::instance_view(pass.view, pass.instance_of(narrow_goal));
        invalid("the goal masks of row " + std::to_string(narrow_goal) + " are narrower than its instance needs (" +
                std::to_string(v.words) + " words, " + std::to_string(v.derived_words) + " derived words)");
    }
    if (narrow_subgoals != k_none)
    {
        const detail::InstanceView v = detail::instance_view(pass.view, pass.instance_of(narrow_subgoals));
        invalid("the subgoal layers of row " + std::to_string(narrow_subgoals) +
                " are narrower than its instance needs (" + std::to_string(v.words) + " words, " +
                std::to_string(v.derived_words) + " derived words)");
    }
    if (narrow_history != k_none)
    {
        const detail::InstanceView v = detail::instance_view(pass.view, pass.instance_of(narrow_history));
        invalid("the history steps of row " + std::to_string(narrow_history) +
                " are narrower than its instance needs (" + std::to_string(v.words) + " words, " +
                std::to_string(v.derived_words) + " derived words)");
    }
    if (bad_history_count != k_none)
        invalid("the history count of row " + std::to_string(bad_history_count) + " is " +
                std::to_string(in.history.count[bad_history_count]) + ", outside [0, " +
                std::to_string(in.history.masks.layers) + "]");
    if (bad_history_action != k_none)
        invalid(history_action_fault(pass.view, pass.source, pass.instance_of(bad_history_action), bad_history_action,
                                     "the history of row " + std::to_string(bad_history_action)));
    if (bad_input != k_none && pass.links)
        invalid(detail::link_input_fault_text(*context.program(), s.call,
                                              detail::instance_view(pass.view, pass.instance_of(bad_input)), in.actions,
                                              bad_input, graphs));
    if (too_many != k_none)
        invalid("row " + std::to_string(too_many) +
                " has more siblings, cousins or rows of an input than 32 bits count: give fewer rows");
    if (bad_input != k_none)
        invalid(detail::input_fault_text(*context.program(), s.call,
                                         detail::instance_view(pass.view, pass.instance_of(bad_input)), bad_input));
    if (bad_bits != k_none && pass.view.previous)
    {
        const detail::InstanceView v = detail::instance_view(pass.view, pass.instance_of(bad_bits));
        const bool mapped = pass.map_of(bad_bits).data != nullptr;
        if (mapped || (!detail::has_foreign_atom_bits(v, states.row(bad_bits)) &&
                       (!in.derived || !detail::any_bit_from(in.derived + bad_bits * in.derived_stride,
                                                             v.derived_words, v.derived_slots))))
            invalid("the previous state of row " + std::to_string(bad_bits) +
                    " sets an atom bit its instance does not have");
    }
    if (bad_bits != k_none)
        invalid("row " + std::to_string(bad_bits) + " sets an atom bit its instance does not have");
    if (bad_subgoal_bits != k_none)
        invalid("the subgoal layers of row " + std::to_string(bad_subgoal_bits) +
                " set an atom bit its instance does not have");
    if (bad_history_bits != k_none)
        invalid("the history steps of row " + std::to_string(bad_history_bits) +
                " set an atom bit its instance does not have");
    if (bad_goal_bits != k_none)
        invalid("the goal of row " + std::to_string(bad_goal_bits) + " sets an atom bit its instance does not have");
    if (bad_constants != k_none)
        invalid(detail::constant_input_fault(context, in, pass.instance_of(bad_constants), bad_constants,
                                             "row " + std::to_string(bad_constants)));
    if (omitted != k_none)
        invalid(*omitted_fault);
    if (bad_slice != k_none)
        invalid("the offsets of the action expansion do not give state " + std::to_string(bad_slice) +
                " a slice of its rows");
    if (bad_action_label != k_none)
        invalid("the action rows of state " + std::to_string(bad_action_label) +
                " have a schema or an object its instance does not have, or belong to another state");
    if (bad_action_order != k_none)
        invalid("the action rows of state " + std::to_string(bad_action_order) +
                " are not in canonical order: strictly ascending in (schema, binding), and in index (from 0) "
                "for an expansion with an index");

    // 3. scan the members, in u64: where each starts in the batch and, relation-major, in every relation
    FlatSizes sizes = detail::scan_members(s, *m_schema, graphs);
    // the static blocks of the instances present
    StaticSizes statics;
    if (m_schema->shared_statics())
    {
        const u64 limit = index_limit(m_schema->options().index);
        collect_instances(in, view.num_instances, s);
        statics.instances = s.present.size();
        for (const u32 id : s.present)
        {
            const detail::StaticTotals totals = detail::static_block_totals(detail::instance_view(view, id));
            statics.tuples += totals.tuples;
            statics.args += totals.args;
        }
        if (statics.tuples > limit || statics.args > limit ||
            statics.instances * m_schema->static_relations().size() + 1 > limit)
            sizes.overflow |= k_overflow_index;
    }
    s.static_sizes = statics;
    // the collections of a custom schema: where each member starts in each, and their sizes; a schema without a
    // definition has none
    if (pass.custom)
    {
        s.collection_sizes.assign(s.call.num_collections, 0);
        for (Member& m : s.members)
        {
            m.collection_start.assign(s.collection_sizes.size(), 0);
            for (usize k = 0; k < s.collection_sizes.size(); ++k)
            {
                m.collection_start[k] = s.collection_sizes[k];
                s.collection_sizes[k] += m.collection_totals[k];
            }
        }
        for (const u64 size : s.collection_sizes)
            if (size > index_limit(m_schema->options().index))
                sizes.overflow |= k_overflow_index;
    }
    if (extra)
    {
        extra->numeric = s.numeric_total;
        extra->statics = statics;
        extra->collections = s.collection_sizes;
    }

    s.sizes = sizes;
    s.counted = true;
    s.counted_by = m_id;
    s.counted_input = in;
    return sizes;
}

void FlatEncoder::check_buffers(const FlatBuffers& out, const FlatSizes& sizes, u64 numeric, const StaticSizes& statics,
                                std::span<const u64> collection_sizes) const
{
    const EncodingSchema& schema = *m_schema;
    const FlatOptions& options = schema.options();
    const bool relations = schema.emits_relations();
    if (!out.task_ids || !out.num_objects || !out.entity_offsets)
        invalid("a destination array of the batch is null");
    if (relations)
    {
        if (!out.relation_offsets || !out.relation_arg_offsets)
            invalid("a destination array of the batch is null");
        if (sizes.args > 0 && !out.relation_args)
            invalid("relation_args is null, the batch has tuple arguments");
        if ((out.relation_counts != nullptr) != options.emit_counts)
            invalid(options.emit_counts ? "relation_counts is null, the schema stores it"
                                        : "relation_counts must be null, the schema omits it");
    }
    else if (out.relation_offsets || out.relation_arg_offsets || out.relation_args || out.relation_counts)
        invalid("the relation arrays must be null, the schema does not store them");
    if (schema.emits_simple())
    {
        if (!out.node_offsets || !out.edge_offsets)
            invalid("node_offsets or edge_offsets is null, the schema stores the Simple graph");
        if (sizes.entities + sizes.tuples > 0 && !out.node_label)
            invalid("node_label is null, the batch has nodes");
        if (sizes.args > 0 && (!out.edge_index || !out.edge_label))
            invalid("edge_index or edge_label is null, the batch has edges");
        if (out.edge_stride < 2 * sizes.args)
            invalid("edge_stride is below the batch's edges");
    }
    else if (out.node_offsets || out.node_label || out.edge_offsets || out.edge_index || out.edge_label)
        invalid("the Simple arrays must be null, the schema does not store them");
    if ((out.entity_role != nullptr) != !schema.implicit_entity_arrays() ||
        (out.entity_ref != nullptr) != !schema.implicit_entity_arrays())
        invalid(schema.implicit_entity_arrays() ? "entity_role and entity_ref must be null, the schema omits them"
                                                : "entity_role and entity_ref are null, the schema stores them");
    if ((out.goal_complete != nullptr) != schema.has_goal_complete())
        invalid(schema.has_goal_complete() ? "goal_complete is null, the schema stores it"
                                           : "goal_complete must be null, the schema has no goal relations");
    if ((out.target_offsets != nullptr) != schema.has_targets() ||
        (!schema.has_targets() && (out.target_entity != nullptr || out.target_group != nullptr)) ||
        (sizes.targets > 0 && (!out.target_entity || !out.target_group)))
        invalid(schema.has_targets() ? "a target array is null, the schema stores them"
                                     : "the target arrays must be null, the schema has no targets");
    if ((out.history_offsets != nullptr) != schema.has_history() ||
        (!schema.has_history() && (out.history_entity != nullptr || out.history_dt != nullptr)) ||
        (sizes.history > 0 && (!out.history_entity || !out.history_dt)))
        invalid(schema.has_history() ? "a history array is null, the schema stores them"
                                     : "the history arrays must be null, the schema has no history");
    if (schema.stores_numeric_values() ? (numeric > 0 && !out.numeric_values) : out.numeric_values != nullptr)
        invalid(schema.stores_numeric_values() ? "numeric_values is null, the batch has numeric tuples"
                                               : "numeric_values must be null, the schema does not store it");
    if (schema.stores_node_value() ? (sizes.entities + sizes.tuples > 0 && !out.node_value) : out.node_value != nullptr)
        invalid(schema.stores_node_value() ? "node_value is null, the batch has nodes"
                                           : "node_value must be null, the schema does not store it");
    const bool shared = schema.shared_statics();
    if (shared)
    {
        if (!out.static_offsets || !out.static_arg_offsets || (statics.instances > 0 && !out.static_task_ids) ||
            (statics.args > 0 && !out.static_args) || (!schema.static_relations().empty() && !out.static_relations))
            invalid("a static block array is null, the schema shares its statics");
    }
    else if (out.static_task_ids || out.static_offsets || out.static_arg_offsets || out.static_args ||
             out.static_relations)
        invalid("the static block arrays must be null, the schema repeats its statics");
    const u32 num_collections = static_cast<u32>(collection_sizes.size());
    if (num_collections == 0 ? out.collections != nullptr : out.collections == nullptr)
        invalid(num_collections == 0 ? "the collection arrays must be null, the schema has no collections"
                                     : "the collection arrays are null, the schema's definition has collections");
    for (u32 k = 0; k < num_collections; ++k)
    {
        const CollectionBuffers& c = out.collections[k];
        const SpecProgram::Collection& collection = schema.spec()->collections[k];
        if (!c.offsets)
            invalid("the offsets of the collection '" + collection.name + "' are null");
        if (collection_sizes[k] == 0)
            continue;
        if (!c.entity || (!collection.fields.empty() && !c.fields))
            invalid("an array of the collection '" + collection.name + "' is null, the batch has its entities");
        for (const SpecProgram::CollectionField& field : collection.fields)
            if (!c.fields[&field - collection.fields.data()])
                invalid("the field '" + field.name + "' of the collection '" + collection.name +
                        "' is null, the batch has its entities");
    }
}

void FlatEncoder::fill(const EncodeInput& in, const FlatSizes& sizes, const FlatBuffers& out, ThreadPool& pool,
                       EncodeScratch& scratch) const
{
    Scratch& s = scratch.impl();
    if (!s.counted || s.counted_by != m_id || !same_input(s.counted_input, in) || s.sizes.entities != sizes.entities ||
        s.sizes.tuples != sizes.tuples || s.sizes.args != sizes.args || s.sizes.targets != sizes.targets ||
        s.sizes.history != sizes.history)
        invalid("fill needs the scratch and the sizes of count() of this encoder on the same input");
    if (sizes.overflow != 0)
        invalid("the batch does not fit: its sizes overflow");
    const u32 members = static_cast<u32>(s.members.size());
    if (pool.size() < members)
        invalid("fill needs the thread pool of count()");
    const EncodingSchema& schema = *m_schema;
    const FlatOptions& options = schema.options();
    const u64 graphs = graphs_of(in);
    const bool relations = schema.emits_relations();
    check_buffers(out, sizes, s.numeric_total, s.static_sizes, s.collection_sizes);
    const bool shared = schema.shared_statics();
    const u32 num_collections = static_cast<u32>(s.collection_sizes.size());
    const u64 cells = graphs * schema.num_relations();
    // an encoding without the relation arrays writes its tuples into scratch, from which the Simple graph is built
    FlatBuffers work = out;
    const usize index_bytes = options.index == IndexType::I64 ? 8 : 4;
    if (!relations)
    {
        const u64 bytes = (2 * (cells + 1) + sizes.args) * index_bytes;
        if (bytes > s.relation_scratch_bytes)
        {
            s.relation_scratch = std::make_unique_for_overwrite<std::byte[]>(bytes);
            s.relation_scratch_bytes = bytes;
        }
        work.relation_offsets = s.relation_scratch.get();
        work.relation_arg_offsets = s.relation_scratch.get() + (cells + 1) * index_bytes;
        work.relation_args = s.relation_scratch.get() + 2 * (cells + 1) * index_bytes;
    }
    if (schema.has_horizon())
        fill_horizon(in, sizes, work, pool, scratch);
    else
    {
        const bool evaluate = !in.derived && m_context->max_derived_words() > 0;
        const bool evaluate_previous =
            schema.reads_previous() && !in.previous_derived && m_context->max_derived_words() > 0;
        const detail::ContextView view = m_context->view();
        const FlatPass pass{in,
                        s,
                        *m_context,
                        view,
                        graphs,
                        members,
                        static_cast<u32>(schema.num_relations()),
                        options.layout == Layout::Relation,
                        evaluate,
                        evaluate_previous,
                        in.actions ? u64{view.num_schemas} + 1 : 0};
        if (pass.custom)
            detail::fill_custom(pass, work, out, options.index, pool);
        else
            run(pool, members,
                [&pass, &work, wide = options.index == IndexType::I64](u32 t)
                {
                    pass.dispatch(
                        [&](auto rows, auto lanes, auto nodes)
                        {
                            wide ? fill_range<i64, rows, lanes, nodes>(pass, work, t)
                                 : fill_range<i32, rows, lanes, nodes>(pass, work, t);
                        });
                });
    }
    auto close = [&]<class I>(I)
    {
        static_cast<I*>(out.entity_offsets)[graphs] = static_cast<I>(sizes.entities);
        if (out.target_offsets)
            static_cast<I*>(out.target_offsets)[graphs] = static_cast<I>(sizes.targets);
        if (out.history_offsets)
            static_cast<I*>(out.history_offsets)[graphs] = static_cast<I>(sizes.history);
        static_cast<I*>(work.relation_offsets)[cells] = static_cast<I>(sizes.tuples);
        static_cast<I*>(work.relation_arg_offsets)[cells] = static_cast<I>(sizes.args);
        if (out.node_offsets)
        {
            static_cast<I*>(out.node_offsets)[graphs] = static_cast<I>(sizes.entities + sizes.tuples);
            static_cast<I*>(out.edge_offsets)[graphs] = static_cast<I>(2 * sizes.args);
        }
        for (u32 k = 0; k < num_collections; ++k)
            static_cast<I*>(out.collections[k].offsets)[graphs] = static_cast<I>(s.collection_sizes[k]);
    };
    if (options.index == IndexType::I64)
        close(i64{});
    else
        close(i32{});
    if (shared)
    {
        const detail::ContextView view = m_context->view();
        if (options.index == IndexType::I64)
            write_static_blocks<i64>(schema, view, s, out);
        else
            write_static_blocks<i32>(schema, view, s, out);
    }
}

FlatSizes FlatEncoder::encode_into(const EncodeInput& in, const BatchShape& capacities, const FlatBuffers& out,
                                   ThreadPool& pool, EncodeScratch& scratch, const StaticShape* static_capacities,
                                   ExtraSizes* extra, std::span<const u64> collection_capacities) const
{
    const DropCount drop{scratch.impl()};
    check_static_arguments(*m_schema, static_capacities, extra);
    check_collection_capacities(*m_schema, collection_capacities);
    if (graphs_of(in) > capacities.graphs)
        invalid("the batch has more graphs than the output capacity");
    if (detail::LeanSingle::applies(*m_context, in))
    {
        detail::LeanSingle one(*m_context, in, scratch.impl());
        if (one.count())
        {
            FlatSizes sizes = one.sizes();
            if (extra)
            {
                extra->numeric = 0;
                extra->statics = {};
                extra->collections.assign(one.collections().begin(), one.collections().end());
            }
            if (sizes.entities > capacities.entities || sizes.args > capacities.args)
                sizes.overflow |= k_overflow_capacity;
            for (usize k = 0; k < one.collections().size(); ++k)
                if (one.collections()[k] > collection_capacities[k])
                    sizes.overflow |= k_overflow_capacity;
            if (!sizes.overflowed())
            {
                check_buffers(out, sizes, 0, {}, one.collections());
                if (m_schema->options().index == IndexType::I64)
                    one.fill<i64>(out);
                else
                    one.fill<i32>(out);
            }
            return sizes;
        }
    }
    ExtraSizes own;
    ExtraSizes& true_extra = extra ? *extra : own;
    FlatSizes sizes = count(in, pool, scratch, &true_extra);
    if (exceeds_capacity(*m_schema, sizes, true_extra, capacities, static_capacities, collection_capacities))
        sizes.overflow |= k_overflow_capacity;
    if (!sizes.overflowed())
        fill(in, sizes, out, pool, scratch);
    return sizes;
}

std::shared_ptr<const rl::ArrayBundle> FlatEncoder::encode(const EncodeInput& in) const
{
    ThreadPool pool(1);
    EncodeScratch scratch;
    return encode(in, pool, scratch);
}

FlatEncoder::Allocation FlatEncoder::allocate(u64 graphs, u64 entities, u64 args, u64 targets, u64 history,
                                              u64 numeric, u64 nodes, u64 edges, const StaticShape& statics,
                                              std::span<const u64> collections) const
{
    const IndexType index = m_schema->options().index;
    const u64 R = m_schema->num_relations();
    const rl::DType itype = index == IndexType::I64 ? rl::DType::I64 : rl::DType::I32;
    constexpr usize absent = std::numeric_limits<usize>::max();
    rl::ArrayBundle::Builder builder;
    usize count = 0;
    u64 bytes = 0;  // saturated: a batch past the address space is refused before anything is allocated
    auto reserve = [&](const rl::ArrayName& name, rl::DType dtype, const rl::ArrayShape& shape)
    {
        u64 elements = 1;
        for (usize d = 0; d < shape.size(); ++d)
            elements = detail::mul_saturated(elements, static_cast<u64>(shape[d]));
        bytes = detail::add_saturated(bytes, detail::add_saturated(detail::mul_saturated(elements, rl::dtype_bytes(dtype)), 63));
        builder.add_uninitialized(name, dtype, shape);
        return count++;
    };
    const usize task_ids = reserve("task_ids", rl::DType::I32, shape1(graphs));
    const usize num_objects = reserve("num_objects", itype, shape1(graphs));
    const usize entity_offsets = reserve("entity_offsets", itype, shape1(graphs + 1));
    usize entity_role = absent, entity_ref = absent, relation_counts = absent, goal_complete = absent,
          target_offsets = absent, target_entity = absent, target_group = absent, history_offsets = absent,
          history_entity = absent, history_dt = absent, relation_offsets = absent, relation_arg_offsets = absent,
          relation_args = absent, node_offsets = absent, node_label = absent, edge_offsets = absent,
          edge_index = absent, edge_label = absent, numeric_values = absent, node_value = absent,
          static_task_ids = absent, static_offsets = absent, static_arg_offsets = absent, static_args = absent,
          static_relations = absent;
    const bool relations = m_schema->emits_relations(), simple = m_schema->emits_simple();
    if (!m_schema->implicit_entity_arrays())
    {
        entity_role = reserve("entity_role", rl::DType::U8, shape1(entities));
        entity_ref = reserve("entity_ref", itype, shape1(entities));
    }
    if (relations)
    {
        if (m_schema->emits_counts())
            relation_counts = reserve("relation_counts", itype, shape2(graphs, R));
        relation_offsets = reserve("relation_offsets", itype, shape1(graphs * R + 1));
        relation_arg_offsets = reserve("relation_arg_offsets", itype, shape1(graphs * R + 1));
        relation_args = reserve("relation_args", itype, shape1(args));
    }
    if (m_schema->has_goal_complete())
        goal_complete = reserve("goal_complete", rl::DType::U8, shape1(graphs));
    if (m_schema->has_targets())
    {
        target_offsets = reserve("target_offsets", itype, shape1(graphs + 1));
        target_entity = reserve("target_entity", itype, shape1(targets));
        target_group = reserve("target_group", rl::DType::U8, shape1(targets));
    }
    if (m_schema->has_history())
    {
        history_offsets = reserve("history_offsets", itype, shape1(graphs + 1));
        history_entity = reserve("history_entity", itype, shape1(history));
        history_dt = reserve("history_dt", rl::DType::I32, shape1(history));
    }
    if (simple)
    {
        node_offsets = reserve("node_offsets", itype, shape1(graphs + 1));
        node_label = reserve("node_label", rl::DType::I32, shape1(nodes));
        edge_offsets = reserve("edge_offsets", itype, shape1(graphs + 1));
        edge_index = reserve("edge_index", itype, shape2(2, edges));
        edge_label = reserve("edge_label", rl::DType::I32, shape1(edges));
    }
    const bool wide_values = m_schema->options().numeric_dtype == NumericDtype::F64;
    if (m_schema->stores_numeric_values())
        numeric_values = reserve("numeric_values", wide_values ? rl::DType::F64 : rl::DType::F32, shape1(numeric));
    if (m_schema->stores_node_value())
        node_value = reserve("node_value", rl::DType::F32, shape1(nodes));
    if (m_schema->shared_statics())
    {
        const u64 Rs = m_schema->static_relations().size();
        static_task_ids = reserve("static_task_ids", rl::DType::I32, shape1(statics.instances));
        static_offsets = reserve("static_offsets", itype, shape1(statics.instances * Rs + 1));
        static_arg_offsets = reserve("static_arg_offsets", itype, shape1(statics.instances * Rs + 1));
        static_args = reserve("static_args", itype, shape1(statics.args));
        static_relations = reserve("static_relations", itype, shape1(Rs));
    }
    // a custom schema: the arrays of its collections, then its size words (logical_signature)
    const SpecProgram* program = m_schema->custom() ? m_schema->spec().get() : nullptr;
    std::vector<usize> collection_arrays;
    usize size_words = absent;
    if (program)
    {
        for (usize k = 0; k < program->collections.size(); ++k)
        {
            const SpecProgram::Collection& c = program->collections[k];
            collection_arrays.push_back(reserve(rl::ArrayName(c.name + "_offsets"), itype, shape1(graphs + 1)));
            collection_arrays.push_back(reserve(rl::ArrayName(c.name + "_entity"), itype, shape1(collections[k])));
            for (const SpecProgram::CollectionField& f : c.fields)
                collection_arrays.push_back(
                    reserve(rl::ArrayName(c.name + "_" + f.name), rl::DType::I32, shape1(collections[k])));
        }
        size_words = reserve("sizes", rl::DType::U64, shape1(6 + program->collections.size()));
    }
    if (bytes == ~u64{0} || bytes > static_cast<u64>(std::numeric_limits<i64>::max()))
        throw std::overflow_error("mymyr: encoding: the arrays of the batch exceed the address space");
    builder.scalar("version", program ? 2 : 1);
    builder.scalar("num_graphs", static_cast<i64>(graphs));
    builder.scalar("num_relations", static_cast<i64>(R));
    builder.scalar("layout", m_schema->options().layout == Layout::Relation ? 1 : 0);
    builder.scalar("index_dtype", index == IndexType::I64 ? 1 : 0);
    builder.scalar("schema_fingerprint", std::bit_cast<i64>(m_schema->fingerprint()));
    builder.scalar("table_fingerprint", std::bit_cast<i64>(m_table_fingerprint));
    builder.scalar("statics", m_schema->shared_statics() ? 1 : 0);
    if (m_schema->stores_numeric_values())
    {
        builder.scalar("numeric_dtype", wide_values ? 1 : 0);
        builder.scalar("numeric_relations", static_cast<i64>(R - m_schema->first_numeric_relation()));
    }
    if (simple)
    {
        builder.scalar("simple_node_labels", m_schema->simple_node_labels());
        builder.scalar("simple_edge_labels", m_schema->simple_edge_labels());
    }
    Allocation allocation;
    allocation.bundle = std::make_shared<rl::ArrayBundle>(builder.build());
    rl::ArrayBundle& bundle = *allocation.bundle;
    auto at = [&](usize i) -> void* { return i == absent ? nullptr : bundle.mutable_data(bundle.arrays()[i]); };
    FlatBuffers& out = allocation.buffers;
    out.task_ids = static_cast<i32*>(at(task_ids));
    out.num_objects = at(num_objects);
    out.entity_offsets = at(entity_offsets);
    out.entity_role = static_cast<u8*>(at(entity_role));
    out.entity_ref = at(entity_ref);
    out.relation_counts = at(relation_counts);
    out.relation_offsets = at(relation_offsets);
    out.relation_arg_offsets = at(relation_arg_offsets);
    out.relation_args = at(relation_args);
    out.goal_complete = static_cast<u8*>(at(goal_complete));
    out.target_offsets = at(target_offsets);
    out.target_entity = at(target_entity);
    out.target_group = static_cast<u8*>(at(target_group));
    out.history_offsets = at(history_offsets);
    out.history_entity = at(history_entity);
    out.history_dt = static_cast<i32*>(at(history_dt));
    out.node_offsets = at(node_offsets);
    out.node_label = static_cast<i32*>(at(node_label));
    out.edge_offsets = at(edge_offsets);
    out.edge_index = at(edge_index);
    out.edge_stride = edges;
    out.edge_label = static_cast<i32*>(at(edge_label));
    out.numeric_values = at(numeric_values);
    out.node_value = static_cast<f32*>(at(node_value));
    out.static_task_ids = static_cast<i32*>(at(static_task_ids));
    out.static_offsets = at(static_offsets);
    out.static_arg_offsets = at(static_arg_offsets);
    out.static_args = at(static_args);
    out.static_relations = at(static_relations);
    if (program)
    {
        usize next = 0;
        allocation.collections.resize(program->collections.size());
        usize num_fields = 0;
        for (const SpecProgram::Collection& c : program->collections)
            num_fields += c.fields.size();
        allocation.fields.resize(num_fields);
        usize field = 0;
        for (usize k = 0; k < program->collections.size(); ++k)
        {
            CollectionBuffers& c = allocation.collections[k];
            c.offsets = at(collection_arrays[next++]);
            c.entity = at(collection_arrays[next++]);
            c.fields = allocation.fields.data() + field;
            for (usize f = 0; f < program->collections[k].fields.size(); ++f)
                allocation.fields[field++] = static_cast<i32*>(at(collection_arrays[next++]));
        }
        out.collections = allocation.collections.empty() ? nullptr : allocation.collections.data();
        allocation.size_words = static_cast<u64*>(at(size_words));
    }
    return allocation;
}

void FlatEncoder::throw_index_overflow(u64 graphs, const FlatSizes& sizes, const StaticSizes& statics,
                                       std::span<const u64> collections) const
{
    const IndexType index = m_schema->options().index;
    const u64 R = m_schema->num_relations();
    detail::check_index_range(sizes.entities, index, "entities");
    detail::check_index_range(sizes.tuples, index, "tuples");
    detail::check_index_range(sizes.args, index, "tuple arguments");
    detail::check_index_range(sizes.targets, index, "targets");
    detail::check_index_range(sizes.history, index, "history steps");
    detail::check_index_range(graphs * R + 1, index, "relation cells");
    detail::check_index_range(graphs + 1, index, "graphs");
    if (m_schema->emits_simple())
    {
        detail::check_index_range(sizes.entities + sizes.tuples, index, "nodes");
        detail::check_index_range(2 * sizes.args, index, "edges");
    }
    detail::check_index_range(statics.tuples, index, "static tuples");
    detail::check_index_range(statics.args, index, "static tuple arguments");
    detail::check_index_range(statics.instances * m_schema->static_relations().size() + 1, index,
                              "static block cells");
    for (const u64 size : collections)
        detail::check_index_range(size, index, "collection entities");
}

std::shared_ptr<const rl::ArrayBundle> FlatEncoder::encode(const EncodeInput& in, ThreadPool& pool,
                                                           EncodeScratch& scratch) const
{
    const DropCount drop{scratch.impl()};
    if (detail::LeanSingle::applies(*m_context, in))
    {
        detail::LeanSingle one(*m_context, in, scratch.impl());
        if (one.count())
        {
            const FlatSizes& sizes = one.sizes();
            if (sizes.overflow & k_overflow_index)
                throw_index_overflow(1, sizes, {}, one.collections());
            Allocation allocation = allocate(1, sizes.entities, sizes.args, 0, 0, 0, sizes.entities + sizes.tuples,
                                             2 * sizes.args, {}, one.collections());
            if (m_schema->options().index == IndexType::I64)
                one.fill<i64>(allocation.buffers);
            else
                one.fill<i32>(allocation.buffers);
            if (allocation.size_words)
            {
                ExtraSizes extra;
                extra.collections.assign(one.collections().begin(), one.collections().end());
                write_size_words(allocation.size_words, sizes, extra);
            }
            return std::move(allocation.bundle);
        }
    }
    ExtraSizes extra;
    const FlatSizes sizes = count(in, pool, scratch, &extra);
    const StaticSizes& statics = extra.statics;
    if (sizes.overflow & k_overflow_index)
        throw_index_overflow(graphs_of(in), sizes, statics, extra.collections);
    Allocation allocation = allocate(graphs_of(in), sizes.entities, sizes.args, sizes.targets, sizes.history,
                                     extra.numeric, sizes.entities + sizes.tuples, 2 * sizes.args,
                                     {statics.instances, statics.args}, extra.collections);
    fill(in, sizes, allocation.buffers, pool, scratch);
    if (allocation.size_words)
        write_size_words(allocation.size_words, sizes, extra);
    return std::move(allocation.bundle);
}

void FlatEncoder::clear_capacity_tails(const FlatBuffers& out, const FlatSizes& sizes, const ExtraSizes& extra,
                                       u64 graphs, const BatchShape& capacities, const StaticShape& static_capacities,
                                       std::span<const u64> collection_capacities) const
{
    const usize index_bytes = m_schema->options().index == IndexType::I64 ? 8 : 4;
    const StaticSizes& statics = extra.statics;
    auto zero = [](void* data, u64 from, u64 to, usize width)
    { std::memset(static_cast<std::byte*>(data) + from * width, 0, (to - from) * width); };
    if (out.relation_args)
        zero(out.relation_args, sizes.args, capacities.args, index_bytes);
    if (out.numeric_values)
        zero(out.numeric_values, extra.numeric, capacities.numeric,
             m_schema->options().numeric_dtype == NumericDtype::F64 ? 8 : 4);
    const u64 nodes = simple_node_capacity(graphs, capacities, m_schema->argumentless_relations());
    if (out.node_value)
        zero(out.node_value, sizes.entities + sizes.tuples, nodes, 4);
    if (out.node_label)
    {
        zero(out.node_label, sizes.entities + sizes.tuples, nodes, 4);
        zero(out.edge_label, 2 * sizes.args, 2 * capacities.args, 4);
        zero(out.edge_index, 2 * sizes.args, 2 * capacities.args, index_bytes);
        zero(static_cast<std::byte*>(out.edge_index) + out.edge_stride * index_bytes, 2 * sizes.args,
             2 * capacities.args, index_bytes);
    }
    if (out.entity_role)
    {
        zero(out.entity_role, sizes.entities, capacities.entities, 1);
        zero(out.entity_ref, sizes.entities, capacities.entities, index_bytes);
    }
    if (out.target_entity)
    {
        zero(out.target_entity, sizes.targets, capacities.targets, index_bytes);
        zero(out.target_group, sizes.targets, capacities.targets, 1);
    }
    if (out.history_entity)
    {
        zero(out.history_entity, sizes.history, capacities.history, index_bytes);
        zero(out.history_dt, sizes.history, capacities.history, 4);
    }
    if (out.collections)
        for (usize k = 0; k < extra.collections.size(); ++k)
        {
            const CollectionBuffers& c = out.collections[k];
            const u64 size = extra.collections[k], capacity = collection_capacities[k];
            zero(c.entity, size, capacity, index_bytes);
            for (usize f = 0; f < m_schema->spec()->collections[k].fields.size(); ++f)
                zero(c.fields[f], size, capacity, 4);
        }
    if (out.static_task_ids)
    {
        zero(out.static_task_ids, statics.instances, static_capacities.instances, 4);
        zero(out.static_args, statics.args, static_capacities.args, index_bytes);
        // the blocks past the batch's are empty: their offsets repeat the last entry
        const u64 Rs = m_schema->static_relations().size();
        auto repeat_last = [&]<class I>(void* offsets, I)
        {
            I* data = static_cast<I*>(offsets);
            std::fill(data + statics.instances * Rs + 1, data + static_capacities.instances * Rs + 1,
                      data[statics.instances * Rs]);
        };
        for (void* offsets : {out.static_offsets, out.static_arg_offsets})
            if (m_schema->options().index == IndexType::I64)
                repeat_last(offsets, i64{});
            else
                repeat_last(offsets, i32{});
    }
}

std::shared_ptr<const rl::ArrayBundle> FlatEncoder::encode_capacity(const EncodeInput& in,
                                                                    const BatchShape& capacities, ThreadPool& pool,
                                                                    EncodeScratch& scratch, FlatSizes& sizes,
                                                                    const StaticShape* static_capacities,
                                                                    ExtraSizes* extra,
                                                                    std::span<const u64> collection_capacities) const
{
    const DropCount drop{scratch.impl()};
    check_static_arguments(*m_schema, static_capacities, extra);
    check_collection_capacities(*m_schema, collection_capacities);
    if (graphs_of(in) > capacities.graphs)
        invalid("the batch has more graphs than the output capacity");
    if (detail::LeanSingle::applies(*m_context, in))
    {
        detail::LeanSingle one(*m_context, in, scratch.impl());
        if (one.count())
        {
            sizes = one.sizes();
            ExtraSizes true_extra;
            true_extra.collections.assign(one.collections().begin(), one.collections().end());
            if (extra)
                *extra = true_extra;
            if (exceeds_capacity(*m_schema, sizes, true_extra, capacities, nullptr, collection_capacities))
                sizes.overflow |= k_overflow_capacity;
            Allocation allocation = allocate(1, capacities.entities, capacities.args, capacities.targets,
                                             capacities.history, capacities.numeric,
                                             simple_node_capacity(1, capacities, m_schema->argumentless_relations()),
                                             2 * capacities.args, {}, collection_capacities);
            const std::shared_ptr<rl::ArrayBundle>& bundle = allocation.bundle;
            if (!sizes.overflowed())
            {
                if (m_schema->options().index == IndexType::I64)
                    one.fill<i64>(allocation.buffers);
                else
                    one.fill<i32>(allocation.buffers);
                clear_capacity_tails(allocation.buffers, sizes, true_extra, 1, capacities, {}, collection_capacities);
            }
            else
                for (const rl::ArrayInfo& info : bundle->arrays())
                    std::memset(bundle->mutable_data(info), 0, info.elements() * rl::dtype_bytes(info.dtype));
            if (allocation.size_words)
                write_size_words(allocation.size_words, sizes, true_extra);
            return bundle;
        }
    }
    ExtraSizes true_extra;
    sizes = count(in, pool, scratch, &true_extra);
    if (extra)
        *extra = true_extra;
    if (exceeds_capacity(*m_schema, sizes, true_extra, capacities, static_capacities, collection_capacities))
        sizes.overflow |= k_overflow_capacity;
    const u64 graphs = graphs_of(in);
    const bool fits = !sizes.overflowed();
    const StaticShape static_shape = static_capacities ? *static_capacities : StaticShape{};
    Allocation allocation = allocate(graphs, capacities.entities, capacities.args, capacities.targets,
                                     capacities.history, capacities.numeric,
                                     simple_node_capacity(graphs, capacities, m_schema->argumentless_relations()),
                                     2 * capacities.args, static_shape, collection_capacities);
    const FlatBuffers out = allocation.buffers;
    const std::shared_ptr<rl::ArrayBundle>& bundle = allocation.bundle;
    if (fits)
    {
        fill(in, sizes, out, pool, scratch);
        clear_capacity_tails(out, sizes, true_extra, graphs, capacities, static_shape, collection_capacities);
    }
    else
        for (const rl::ArrayInfo& info : bundle->arrays())
            std::memset(bundle->mutable_data(info), 0, info.elements() * rl::dtype_bytes(info.dtype));
    // the size words hold the true sizes and the status, whether the batch fits or not
    if (allocation.size_words)
        write_size_words(allocation.size_words, sizes, true_extra);
    return bundle;
}

void write_size_words(u64* out, const FlatSizes& sizes, const ExtraSizes& extra)
{
    out[0] = sizes.entities;
    out[1] = sizes.tuples;
    out[2] = sizes.args;
    out[3] = sizes.targets;
    out[4] = sizes.history;
    out[5] = sizes.overflow;
    for (usize k = 0; k < extra.collections.size(); ++k)
        out[6 + k] = extra.collections[k];
}
}  // namespace mymyr::encoding
