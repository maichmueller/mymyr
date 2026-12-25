#pragma once

// What the two parallel passes of the encoder share, for flat batches (encoder.cpp) and horizon batches (horizon.cpp):
// the state of one pool member, the scratch of a call, and the loop of the fill pass over a member's graphs in either
// layout. Not part of the interface.

#include "lean.hpp"

#include "mymyr/encoding/detail/horizon.hpp"
#include "mymyr/encoding/detail/relations.hpp"
#include "mymyr/encoding/encoder.hpp"
#include "mymyr/encoding/literals.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace mymyr::encoding
{
namespace detail
{
inline constexpr usize k_cache_line = 64;
// Graphs per tile of the relation-major scan: it runs over the tile's graphs one relation at a time, so that the
// strided writes (G entries apart) fill whole cache lines.
inline constexpr u64 k_scan_tile = 128;
inline constexpr u64 k_none = std::numeric_limits<u64>::max();

/// Why the constant literals of graph g of `in` (of `instance`, named `graph` in the message) cannot be encoded: those
/// of its goal, else those of its subgoal layers.
inline std::string constant_input_fault(const EncodingContext& context, const EncodeInput& in, u32 instance, u64 g,
                                        const std::string& graph)
{
    if (in.goal_pos && in.goal_constants.rows)
        if (std::string why = constant_fault_text(context, instance, constant_rows(in.goal_constants, g), 1);
            !why.empty())
            return "the goal of " + graph + ": " + why;
    return "the subgoal layers of " + graph + ": " +
           constant_fault_text(context, instance, constant_rows(in.subgoal_constants, g),
                               std::min(in.subgoals.layers, k_max_subgoal_levels));
}

/// Which literal of the derived part of graph g's own goal, subgoal layers or history steps (`in`, of `instance`, named
/// `graph` in the message) is over a predicate that the encoding leaves out (k_graph_omitted_literal).
inline std::string omitted_input_fault(const EncodingContext& context, u32 instance, const RowInput& in,
                                       const std::string& graph)
{
    std::string where = "the goal of ";
    std::string literal = in.goal_pos ? omitted_literal(context, instance, in.goal_derived_pos, in.goal_derived_neg)
                                      : std::string();
    auto scan = [&](const MaskLayers& layers, const std::string& name, u32 first)
    {
        for (u32 l = 0; l < layers.layers && literal.empty(); ++l)
        {
            const u64 at = u64{l} * layers.derived_words;
            literal = omitted_literal(context, instance, layers.derived_pos ? layers.derived_pos + at : nullptr,
                                      layers.derived_neg ? layers.derived_neg + at : nullptr);
            where = name + " " + std::to_string(first + l) + " of ";
        }
    };
    if (literal.empty() && in.layers)
        scan(in.layers->subgoals, "subgoal layer", 0);
    if (literal.empty() && in.layers)
        scan(in.layers->history.masks, "history step", in.layers->history.first);
    return where + graph + " lists the literal " + literal + ", which " + k_omitted_literal_reason;
}

/// Why the actions of graph g's history steps (`in.history`, of `instance`, named `what` in the message) cannot be
/// encoded (history_actions_valid): the first step at fault and what is wrong with it.
inline std::string history_action_fault(const ContextView& view, const LayerSource& source, u32 instance, u64 g,
                                        const std::string& what)
{
    const HistoryInput& h = source.history;
    const InstanceView v = instance_view(view, instance);
    const u32 steps = h.masks.layers, valid = history_valid(source, g), used = history_used(source, g);
    const i32* schema = h.action_schema + g * steps;
    for (u32 k = valid; k < steps; ++k)
        if (schema[k] != -1)
            return what + " has an action on its padding step " + std::to_string(k) + " (its valid steps are " +
                   std::to_string(valid) + ")";
    for (u32 k = valid - used; k < valid; ++k)
    {
        const std::string step = what + ", step " + std::to_string(k) + ": ";
        const i32 a = schema[k];
        if (a == -1)
            continue;
        if (a < 0 || static_cast<u32>(a) >= v.num_schemas)
            return step + "schema " + std::to_string(a) + " is not one of the table's " + std::to_string(v.num_schemas) +
                   " action schemas";
        const u32 arity = v.schema_arity[a];
        if (arity > h.action_width)
            return step + "the action's schema has " + std::to_string(arity) + " parameters, the bindings have " +
                   std::to_string(h.action_width) + " columns";
        const i32* binding = h.action_binding + (g * steps + k) * h.action_width;
        for (u32 j = 0; j < h.action_width; ++j)
        {
            if (j < arity && (binding[j] < 0 || static_cast<u32>(binding[j]) >= v.num_objects))
                return step + "object " + std::to_string(binding[j]) + " of the action is outside the instance's " +
                       std::to_string(v.num_objects) + " objects";
            if (j >= arity && binding[j] != -1)
                return step + "the binding has " + std::to_string(binding[j]) + " past the schema's " +
                       std::to_string(arity) + " parameters, where -1 is expected";
        }
    }
    return what + ": an action is invalid";
}

/// The kin scratch of the graphs of a member's slice (horizon relations _sibling_ and _cousin_): per graph, the words
/// of kin_words followed by its far lists, from the count to the fill. Made when the schema needs it, behind a
/// pointer so that the members of the other schemas stay small.
struct KinStore
{
    std::vector<u32> words;
    std::vector<u64> at;    // [slice graphs] where the words of each graph start
    u64 overflow = k_none;  // the first graph with more far list entries or tuples than 32 bits count
};

/// The state of one pool member: it counts a contiguous slice of the graphs and later fills the same slice, so that the
/// per-graph data of the slice stays with the member. Aligned so that members never share a cache line.
struct alignas(k_cache_line) Member
{
    // pass one
    std::vector<GraphTotals> totals;  // the slice's graphs
    std::vector<u32> cell_counts;     // the slice's cells, graph after graph, in cell order (relation-major or
                                      // with predicate virtual nodes or layers); a custom schema's graph has its
                                      // custom cells' counts after the native ones, in custom_cells order (none when
                                      // its custom part is empty: CustomTotals::present)
    std::vector<u32> action_starts;   // [slice graphs, starts_stride] the run starts of each graph's rows
    std::vector<u32> action_cursors;  // [num_schemas] the cursors of the merge of one action relation's runs
    std::vector<u64> tally;           // [R] tuples per relation in the slice (relation-major)
    u64 entities = 0, tuples = 0, args = 0, targets = 0, history = 0;  // the slice's sizes
    u64 numeric = 0;  // the slice's numeric tuples (the entries of its numeric values)
    u64 bad_id = k_none, narrow = k_none, bad_bits = k_none;  // the first row of each kind of invalid input
    u64 narrow_goal = k_none, bad_goal_bits = k_none, bad_constants = k_none;
    u64 narrow_subgoals = k_none, bad_subgoal_bits = k_none;
    u64 narrow_history = k_none, bad_history_bits = k_none, bad_history_count = k_none, bad_history_action = k_none;
    u64 bad_slice = k_none, bad_action_order = k_none, bad_action_label = k_none;
    u64 bad_edge = k_none;  // horizon: the first graph with an invalid edge
    u64 omitted = k_none;   // the first graph whose masks list a literal the encoding leaves out
    std::string omitted_fault;  // why (omitted_input_fault)
    std::vector<u64> effective;        // the subgoal levels of the row being counted or filled (effective_layers)
    std::vector<u64> mapped_state;     // one destination-width atom row, reused for count and fill
    std::vector<u32> virtual_scratch;  // [predicates] the virtual ranks of one graph
    // between the passes
    u64 entity_start = 0, tuple_start = 0, arg_start = 0, target_start = 0, history_start = 0;  // where the slice
                                                                                                // starts in the batch
    u64 numeric_start = 0;
    std::vector<u64> start_tuples, start_args;  // [R] where the slice starts in each relation (relation-major)
    // pass two
    std::vector<u64> run_tuples, run_args;  // [R] the running positions
    std::vector<u32> tile_counts;           // [R, k_scan_tile] the counts of the tile being scanned
    std::unique_ptr<KinStore> kin;          // horizon: the kinship of the slice's graphs, made when the schema needs it
    // a custom schema (its definition's cells and collections)
    std::vector<CustomTotals> custom_totals;  // the slice's graphs
    std::vector<u64> collection_totals;       // [collections] the slice's entities of each collection
    std::vector<u64> collection_start;        // [collections] where the slice starts in each collection
    std::vector<u64> collection_run;          // [collections] the running positions of the fill
    std::vector<u64> collection_base;         // [collections] the first entity of each in the graph being filled
    std::vector<u64> node_first;              // [node cells] the first entity of each in the graph being filled
    std::vector<u32> links;                   // the tables of the graph being counted or filled (SpecCall::links)
    u64 bad_input = k_none;                   // the first graph with an input that input_fault refuses
    u64 too_many = k_none;                    // the first graph with more pairs than 32 bits count
    // the lean passes (lean.hpp): the word sources of the graph being counted (k_words_*), the live rows of each
    // object-rows input and the retained items of each sequence in it, the objects of the rows of each object-rows
    // input with counts, and the inputs these change with the graph (the state-words inputs given and the object-rows
    // and sequence inputs with counts)
    std::vector<const u64*> lean_sources;
    std::vector<u32> lean_items;
    std::vector<const i32*> lean_rows;
    std::vector<LeanWords> lean_words;
    std::vector<LeanCounted> lean_counted;
    // from the count to the fill: the kept counts (LeanProgram::kept, relation after relation over the slice's graphs),
    // the tuples and arguments of each graph, and the items of each input summed over the slice
    std::vector<u32> lean_counts;
    std::vector<u64> lean_tuples, lean_args;
    std::vector<u64> lean_item_sums;
    // the targets of each graph, and the counts of one graph's event group (LeanProgram::events)
    std::vector<u64> lean_targets;
    std::vector<u32> lean_event_counts;
    std::vector<u8> lean_auxiliary;  // [slice] whether each graph has the auxiliary entity
    // the fill: the first entity of each graph and of each of its collections, the next tuple and argument of each
    // graph (graph-major), and the entity and position of each graph's first target
    std::vector<u64> lean_entity, lean_collection_base, lean_next_tuple, lean_next_arg;
    std::vector<u64> lean_target_entity, lean_target_at;
    // the fill of the event groups (EventCursors): per member its next argument and next target, per other relation
    // of the span its first tuple and argument in each graph
    std::vector<u64> lean_event_next, lean_event_target, lean_other_tuple, lean_other_arg;
};
}  // namespace detail

struct EncodeScratch::Impl
{
    // The encoder and the input of count(), so that fill() can refuse another encoder's count or another input.
    bool counted = false;
    u64 counted_by = 0;  // FlatEncoder::m_id
    EncodeInput counted_input;
    FlatSizes sizes;
    u64 numeric_total = 0;  // the numeric tuples of the counted batch

    std::vector<u32> arity;          // [R] the arguments per tuple of each relation
    std::unique_ptr<std::byte[]> relation_scratch;  // the relation arrays of an encoding that does not store them
    u64 relation_scratch_bytes = 0;
    // shared statics: the distinct instances of the counted rows, ascending, and the sizes of their static blocks;
    // `seen` marks an instance while the rows are scanned and is all zero between calls
    std::vector<u32> present;
    std::vector<u8> seen;
    StaticSizes static_sizes;
    std::unique_ptr<u64[]> derived;  // [rows, derived_stride] when the rows' derived words are evaluated here
    u64 derived_capacity = 0;
    u64 derived_stride = 0;
    std::unique_ptr<u64[]> previous_derived;  // the same for the previous states of the rows
    u64 previous_derived_capacity = 0;
    u64 previous_derived_stride = 0;
    std::vector<u64> bounds;  // horizon: the first graph of each member, and the graphs (members + 1 entries)
    std::vector<u32> edge_order;  // horizon: the canonical edge lists of every graph (horizon_order_words per graph)
    std::vector<detail::Member> members;
    // a custom schema: the call's inputs as the custom cells read them (SpecCall, with the context's collections), and
    // the entities of each collection in the counted batch
    std::vector<detail::InputView> inputs;
    detail::SpecCall call{};
    // a call with links: copies of the columns of states with the derived words evaluated here, the columns these are
    // of, and those of the states after the actions
    bool links = false;
    bool evaluate_after = false;
    struct EvaluatedColumn
    {
        u32 input, field;
        u64* derived;
    };
    std::vector<EvaluatedColumn> evaluated;
    std::vector<std::vector<StateColumn>> state_columns;
    std::vector<std::vector<u64>> column_derived;
    std::vector<u64> after_derived;
    std::vector<u64> collection_sizes;
    std::vector<u32> single_counts;  // the cell counts of a call of one graph (detail::LeanSingle) that has many cells
};

namespace detail
{
/// The views of the inputs `in` gives a custom schema's definition `program` (`views`, one per SpecProgram::inputs
/// entry). Throws std::invalid_argument for an input list that is not the definition's, a missing required input and
/// arrays that do not fit their input's kind.
void bind_input_views(const SpecProgram& program, const EncodeInput& in, std::vector<InputView>& views);

/// Why the inputs of graph g (of instance `v`) cannot be read: the first fault (input_fault) of the first input.
std::string input_fault_text(const SpecProgram& program, const SpecCall& call, const InstanceView& v, u64 g);

/// The expansion rows of graph g of `x` (null: none) as the references to them are checked: their number and index.
[[nodiscard]] inline ActionRows reference_rows(const rl::Expansion* x, u64 g) noexcept
{
    ActionRows out{};
    if (x)
    {
        out.count = static_cast<u32>(x->offsets[g + 1] - x->offsets[g]);
        out.index = x->index ? x->index + x->offsets[g] : nullptr;
    }
    return out;
}

/// Whether graph g (of instance `v`) of a call with links cannot be encoded: the first fault of its inputs
/// (link_fault), or a state after an action (SpecCall::succ, those of `x`) that is not one of the instance.
[[nodiscard]] inline bool refuse_links(const SpecCall& call, const InstanceView& v, const rl::Expansion* x, u64 g)
{
    const ActionRows actions = reference_rows(x, g);
    u64 row = 0;
    u32 field = 0, column = 0;
    for (u32 k = 0; k < call.num_inputs; ++k)
        if (link_fault(call, v, actions, g, k, row, field, column) != InputFault::Valid)
            return true;
    if (!call.succ)
        return false;
    if (actions.count != 0 && x->words < v.words)
        return true;
    for (i32 r = x->offsets[g]; r < x->offsets[g + 1]; ++r)
        if (has_foreign_atom_bits(v, call.succ + static_cast<u64>(r) * call.succ_stride))
            return true;
    return false;
}

/// Why refuse_links refuses graph g of a call of `graphs` graphs.
std::string link_input_fault_text(const SpecProgram& program, const SpecCall& call, const InstanceView& v,
                                  const rl::Expansion* x, u64 g, u64 graphs);

/// The members that encode a batch of `graphs` graphs (a horizon batch: of nodes): all of the pool for a large batch,
/// fewer for a small one, one (the calling thread) for a batch under the grain.
[[nodiscard]] inline u32 members_for(u64 graphs, const ThreadPool& pool) noexcept
{
    const u64 wanted = std::max<u64>(1, (graphs + k_graphs_per_member - 1) / k_graphs_per_member);
    return static_cast<u32>(std::min<u64>(pool.size(), wanted));
}

/// Runs `f(t)` for the members [0, members) without allocating a closure: inline for one member, on the pool otherwise
/// (a pool member beyond `members` has nothing to do).
template<class F>
void run(ThreadPool& pool, u32 members, const F& f)
{
    if (members == 1)
    {
        f(0);
        return;
    }
    const std::function<void(u32)> job = [&f, members](u32 t)
    {
        if (t < members)
            f(t);
    };
    pool.run(job);
}

/// What the relation-major scan and the fills of a member's graphs need to know about the batch.
struct FillShape
{
    u64 graphs;
    u32 relations;
    bool relation_major;
    const u32* arity;  // [R] the arguments per tuple of each relation (relation-major)
};

/// The fill pass of the graphs [lo, hi) of member `m`. `cells_of(g)` is the CellList of graph g and `fill_one(g,
/// graph_counts)` fills it, where `graph_counts` are the graph's cell counts from pass one (null unless the pass kept
/// them). Graph-major, the graphs are filled in order. Relation-major, the offsets of every segment are scanned first,
/// a tile of graphs at a time, and the graphs are filled after the scan of their tile.
template<class I, class FillOne, class CellsOf>
void fill_member(Member& m, const FillShape& shape, u64 lo, u64 hi, I* relation_offsets, I* relation_arg_offsets,
                 const FillOne& fill_one, const CellsOf& cells_of)
{
    if (!shape.relation_major)
    {
        const u32* graph_counts = m.cell_counts.empty() ? nullptr : m.cell_counts.data();
        for (u64 g = lo; g < hi; ++g)
        {
            fill_one(g, graph_counts);
            if (graph_counts)
                graph_counts += cells_of(g).count;
        }
        return;
    }
    const u32 R = shape.relations;
    m.run_tuples = m.start_tuples;
    m.run_args = m.start_args;
    m.tile_counts.resize(R * k_scan_tile);
    const u32* cell_counts = m.cell_counts.data();
    for (u64 first = lo; first < hi; first += k_scan_tile)
    {
        const u64 width = std::min(k_scan_tile, hi - first);
        // the tile's counts, relation by relation (a relation without a cell in a graph has count 0)
        std::fill(m.tile_counts.begin(), m.tile_counts.end(), 0u);
        const u32* next = cell_counts;
        for (u64 j = 0; j < width; ++j)
        {
            const CellList cells = cells_of(first + j);
            for (u32 i = 0; i < cells.count; ++i)
                m.tile_counts[cells.cells[i].relation * k_scan_tile + j] = next[i];
            next += cells.count;
        }
        // the exclusive scan in segment order r * G + g, written in runs of `width` per relation
        for (u32 r = 0; r < R; ++r)
        {
            I* offsets = relation_offsets + r * shape.graphs + first;
            I* arg_offsets = relation_arg_offsets + r * shape.graphs + first;
            const u32* counts = m.tile_counts.data() + r * k_scan_tile;
            const u64 arity = shape.arity[r];
            u64 tuples = m.run_tuples[r];
            u64 args = m.run_args[r];
            if (m.tally[r] == 0)  // no graph of the slice has a tuple of the relation: the offsets do not advance
            {
                std::fill_n(offsets, width, static_cast<I>(tuples));
                std::fill_n(arg_offsets, width, static_cast<I>(args));
                continue;
            }
            for (u64 j = 0; j < width; ++j)
            {
                offsets[j] = static_cast<I>(tuples);
                arg_offsets[j] = static_cast<I>(args);
                tuples += counts[j];
                args += counts[j] * arity;
            }
            m.run_tuples[r] = tuples;
            m.run_args[r] = args;
        }
        const u32* graph_counts = cell_counts;
        for (u64 j = 0; j < width; ++j)
        {
            fill_one(first + j, graph_counts);
            graph_counts += cells_of(first + j).count;
        }
        cell_counts = next;
    }
}

/// a + b, or the largest u64 when the sum does not fit: a saturated size exceeds every index type.
[[nodiscard]] inline u64 add_saturated(u64 a, u64 b) noexcept { return a > ~u64{0} - b ? ~u64{0} : a + b; }

/// a * b, saturated like add_saturated.
[[nodiscard]] inline u64 mul_saturated(u64 a, u64 b) noexcept
{
    return b != 0 && a > ~u64{0} / b ? ~u64{0} : a * b;
}

/// Step three of count(): the members' sizes scanned in u64 (where each starts in the batch and, relation-major, in
/// every relation) and the batch's sizes, with k_overflow_index set when one does not fit the index type.
inline FlatSizes scan_members(EncodeScratch::Impl& s, const EncodingSchema& schema, u64 graphs)
{
    const u32 R = static_cast<u32>(schema.num_relations());
    u64 entities = 0, tuples = 0, args = 0, targets = 0, history = 0, numeric = 0;
    for (Member& m : s.members)
    {
        m.numeric_start = numeric;
        numeric += m.numeric;
        m.entity_start = entities;
        m.tuple_start = tuples;
        m.arg_start = args;
        m.target_start = targets;
        m.history_start = history;
        entities = add_saturated(entities, m.entities);
        tuples = add_saturated(tuples, m.tuples);
        args = add_saturated(args, m.args);
        targets += m.targets;
        history += m.history;
    }
    if (schema.options().layout == Layout::Relation)
    {
        for (Member& m : s.members)
        {
            m.start_tuples.resize(R);
            m.start_args.resize(R);
        }
        s.arity.resize(R);
        u64 tuple_position = 0, arg_position = 0;
        for (u32 r = 0; r < R; ++r)
        {
            s.arity[r] = schema.relation(r).arity;
            for (Member& m : s.members)
            {
                m.start_tuples[r] = tuple_position;
                m.start_args[r] = arg_position;
                tuple_position = add_saturated(tuple_position, m.tally[r]);
                arg_position = add_saturated(arg_position, mul_saturated(m.tally[r], s.arity[r]));
            }
        }
    }
    s.numeric_total = numeric;
    FlatSizes sizes;
    sizes.entities = entities;
    sizes.tuples = tuples;
    sizes.args = args;
    sizes.targets = targets;
    sizes.history = history;
    const u64 limit = static_cast<u64>(schema.options().index == IndexType::I64 ? std::numeric_limits<i64>::max()
                                                                                 : std::numeric_limits<i32>::max());
    if (entities > limit || tuples > limit || args > limit || targets > limit || history > limit ||
        graphs * R + 1 > limit || graphs + 1 > limit)
        sizes.overflow |= k_overflow_index;
    if (schema.emits_simple() && (entities + tuples > limit || 2 * args > limit))
        sizes.overflow |= k_overflow_index;
    return sizes;
}
}  // namespace detail
}  // namespace mymyr::encoding
