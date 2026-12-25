#pragma once

// The relations of a definition whose rows refer to each other (SpecProgram::has_links): reference columns, states of
// rows and after actions, views, distinct pairs of rows and their kin, and nodes of other rows, actions and literals in
// a tuple. Written once for the host and for device kernels, under the rules of the device-code subset (lanes.hpp);
// relations.hpp includes this header after node_sets.hpp. A call with ragged rows uses it for every definition.
//
// A row is told by its source index p: its place among the rows of its input in its graph, oldest first, or among the
// graph's expansion rows. Several expansion rows can have one ground action (split schemas); the first of them stands
// for it, and the others have no items.
//
// A tuple exists exactly when every node it names exists. The place of a node in its cell is looked up, not counted
// along: the tables of the graph (LinkLayout) have, for each cell of facts of rows, the nodes before each row, and for
// each row with an action the cell and place of the action's node. Within a row the place of a fact is the number of
// facts with smaller objects.

namespace mymyr::encoding::detail
{
// ------------------------------------------------------------------------------------------------ rows

/// The rows of input `in` in graph g.
MYMYR_HD u32 link_count(const InputView& in, u64 g)
{
    return in.offsets ? static_cast<u32>(in.offsets[g + 1u] - in.offsets[g]) : input_items(in, g);
}

/// The row of the arrays of `in` that has row `p` of graph g.
MYMYR_HD u64 link_row(const InputView& in, u64 g, u32 p)
{
    return in.offsets ? static_cast<u64>(in.offsets[g]) + p : g * in.extent + item_slot(in, g, p);
}

/// Source indices [begin, end).
struct RowWindow
{
    u32 begin;
    u32 end;

    [[nodiscard]] MYMYR_HD bool has(u32 p) const { return p >= begin && p < end; }
    [[nodiscard]] MYMYR_HD u32 size() const { return end - begin; }
};

/// The retained rows of `in` in graph g but the first `from`.
MYMYR_HD RowWindow link_window(const InputView& in, u64 g, u32 from)
{
    const u32 count = link_count(in, g);
    const u32 used = count < in.keep_last ? count : in.keep_last;
    return {count - used + (from < used ? from : used), count};
}

inline constexpr u32 k_no_row = ~u32{0};

// ------------------------------------------------------------------------------------------------ references

/// Finds the row that the value `value` of a reference column `column` names in graph g: a row of its input, or one of
/// the `actions` expansion rows. Returns false for a value outside them; `p` is k_no_row for one that names nothing
/// (the -1 of an optional column, a row that the ring has dropped, or an action that the expansion left out). A named
/// row may be outside the column's view (LinkColumn::of).
MYMYR_HD bool named_row(const InputView* inputs, u64 g, const LinkColumn& column, const ActionRows& actions, i32 value,
                        u32& p)
{
    p = k_no_row;
    if (value == -1 && (column.flags & k_ref_optional) != 0)
        return true;
    if ((column.flags & k_ref_target_mask) == 0)
    {
        const InputView& to = inputs[column.to];
        const i64 at = i64{value} - (to.first ? to.first[g] : 0);
        if (value < 0 || at >= i64{link_count(to, g)})
            return false;
        if (at >= 0)  // else a row that the ring has dropped
            p = static_cast<u32>(at);
        return true;
    }
    if (value < 0)
        return false;
    if (!actions.index)
    {
        if (static_cast<u32>(value) >= actions.count)
            return false;
        p = static_cast<u32>(value);
        return true;
    }
    u32 lo = 0, hi = actions.count;
    while (lo < hi)
    {
        const u32 mid = lo + (hi - lo) / 2u;
        if (actions.index[mid] < value)
            lo = mid + 1u;
        else
            hi = mid;
    }
    if (lo < actions.count && actions.index[lo] == value)
        p = lo;
    return true;
}

/// Whether the value of a reference column to nodes is the key of a literal of instance `v`, or of an atom.
MYMYR_HD bool names_literal(const InstanceView& v, const LinkColumn& column, i32 value)
{
    if (value == -1 && (column.flags & k_ref_optional) != 0)
        return true;
    if (value < 0)
        return false;
    const LiteralKey key = parse_literal_key(value);
    return key.slot < (key.derived ? v.derived_slots : v.fluent_slots) &&
           (column.literals != 0 || (key.level == 0 && !key.negative));
}

/// The value of reference column `field` in row `p` of input `input`.
MYMYR_HD i32 ref_value(const NodeCall& n, u32 input, u32 field, u32 p)
{
    const InputView& in = n.call.inputs[input];
    return in.fields[field][link_row(in, n.g, p)];
}

/// The row that reference column `field` of row `p` of input `input` names (a valid value), k_no_row for none; an
/// action's is the first row of its ground action. `view`: a row outside the column's view is none.
MYMYR_HD u32 ref_row(const NodeCall& n, u32 input, u32 field, u32 p, bool view);

// ------------------------------------------------------------------------------------------------ validation

/// The derived_width of a column of states whose derived words the encoder writes itself, after the checks.
inline constexpr u32 k_evaluated_width = ~0u;

/// The first fault of input `k` in graph g: input_fault's in the forms of a call with links, then those of its columns
/// of objects, references and states. `row` locates it, `field` the column and `column` the object. `actions`: the
/// graph's expansion rows.
MYMYR_NOINLINE inline InputFault link_fault(const SpecCall& call, const InstanceView& v, const ActionRows& actions,
                                            u64 g, u32 k, u64& row, u32& field, u32& column)
{
    const InputView& in = call.inputs[k];
    if (in.kind == k_input_words)
        return input_fault(in, v, g, row, column);
    if (in.offsets)
    {
        if (in.offsets[g] < 0 || in.offsets[g + 1u] < in.offsets[g] || static_cast<u64>(in.offsets[g + 1u]) > in.extent)
            return InputFault::BadOffsets;
    }
    else if (!in.count)
        return InputFault::Valid;
    else if (in.count[g] < 0 || static_cast<u64>(in.count[g]) > in.extent)
        return InputFault::BadCount;
    if (in.head && in.extent > 0 && (in.head[g] < 0 || static_cast<u64>(in.head[g]) >= in.extent))
        return InputFault::BadHead;
    if (in.first && in.first[g] < 0)
        return InputFault::BadFirst;
    const u32 count = link_count(in, g);
    if (count == 0)
        return InputFault::Valid;
    const RowWindow used = link_window(in, g, 0);
    const LayerInput& m = in.masks;
    if (((m.pos || m.neg) && m.words < v.words) ||
        ((m.derived_pos || m.derived_neg) && m.derived_words < v.derived_words))
        return InputFault::NarrowMasks;
    const LinkColumn* columns = node_tables(call.custom).columns(k);
    for (field = 0; field < in.num_fields; ++field)
        if (in.states && in.states[field].words &&
            (in.states[field].width < v.words ||
             (in.states[field].derived && in.states[field].derived_width < v.derived_words)))
            return InputFault::NarrowStates;
    for (u32 p = 0; p < count; ++p)
    {
        row = p;
        const u64 at = link_row(in, g, p);
        // a reference can name the state of any row, the other columns are read in the retained ones
        for (field = 0; in.states && field < in.num_fields; ++field)
        {
            const StateColumn& s = in.states[field];
            if ((s.words && any_bit_from(s.words + at * s.stride, v.words, v.fluent_slots)) ||
                (s.derived && s.derived_width != k_evaluated_width &&
                 any_bit_from(s.derived + at * s.derived_stride, v.derived_words, v.derived_slots)))
                return InputFault::ForeignStates;
        }
        if (p < used.begin)
            continue;
        const u64 base = in.offsets ? 0u : g * m.stride, derived_base = in.offsets ? 0u : g * m.derived_stride;
        const u64 slot = in.offsets ? at : item_slot(in, g, p);
        if (const InputFault fault =
                item_row_fault(in, v, base + slot * m.words, derived_base + slot * m.derived_words, at);
            fault != InputFault::Valid)
            return fault;
        for (field = 0; field < in.num_fields; ++field)
        {
            const LinkColumn& c = columns[field];
            const i32* values = in.fields ? in.fields[field] : nullptr;
            if (c.type == k_column_objects)
            {
                for (column = 0; column < c.arity; ++column)
                {
                    const i32 o = values[at * c.arity + column];
                    if (o < 0 || static_cast<u32>(o) >= v.num_objects)
                        return InputFault::BadObject;
                }
                continue;
            }
            if (c.type != k_column_ref)
                continue;
            if ((c.flags & k_ref_target_mask) == k_ref_nodes)
            {
                if (!names_literal(v, c, values[at]))
                    return InputFault::BadKey;
                continue;
            }
            if ((c.flags & k_ref_target_mask) == 0)
            {
                // a target whose own rows are at fault says so itself
                const InputView& to = call.inputs[c.to];
                const bool counted =
                    to.offsets ? to.offsets[g] >= 0 && to.offsets[g + 1u] >= to.offsets[g]
                               : !to.count || (to.count[g] >= 0 && static_cast<u64>(to.count[g]) <= to.extent);
                if (!counted)
                    continue;
            }
            u32 named = 0;
            if (!named_row(call.inputs, g, c, actions, values[at], named))
                return InputFault::BadRef;
        }
    }
    return InputFault::Valid;
}

// ------------------------------------------------------------------------------------------------ the tables of a
// graph

/// Where the tables of a graph are in SpecCall::links, whose first words are the offsets of the tables (0: none): per
/// node cell of facts of rows the nodes before each row (k_no_row for a row without nodes) and their number behind
/// them; per input with actions, and for the expansion rows (behind the inputs), the node cell of each row's action and
/// the node's place in it; the first row of the ground action of each expansion row; and scratch.
struct LinkLayout
{
    u32 cells;
    u32 inputs;

    [[nodiscard]] MYMYR_HD u32 before(u32 cell) const { return cell; }
    [[nodiscard]] MYMYR_HD u32 actions(u32 input) const { return cells + (input == k_action_input ? inputs : input); }
    [[nodiscard]] MYMYR_HD u32 firsts() const { return cells + inputs + 1u; }
    [[nodiscard]] MYMYR_HD u32 scratch() const { return cells + inputs + 2u; }
    [[nodiscard]] MYMYR_HD u32 header() const { return cells + inputs + 3u; }
};

MYMYR_HD LinkLayout link_layout(const SpecCall& call) { return {call.custom.num_node_cells, call.num_inputs}; }

/// The rows of input `input`, or the expansion rows, in the graph.
MYMYR_HD u32 link_rows_of(const SpecCall& call, const ActionRows& actions, u32 input, u64 g)
{
    return input == k_action_input ? actions.count : link_count(call.inputs[input], g);
}

/// The words of the tables of graph g, whose inputs link_fault found valid.
MYMYR_HD u64 link_words(const SpecCall& call, const ActionRows& actions, u64 g)
{
    const LinkLayout at = link_layout(call);
    const NodeTables tables = node_tables(call.custom);
    u64 words = at.header() + 3u * u64{actions.count};
    for (u32 k = 0; k < tables.num_cells; ++k)
        if (tables.cells[k].kind == static_cast<u32>(NodeCellKind::Facts) && tables.cells[k].input != k_no_node_input)
            words += u64{link_rows_of(call, actions, tables.cells[k].input, g)} + 1u;
    u32 most = 0;
    for (u32 k = 0; k < call.num_inputs; ++k)
    {
        const InputView& in = call.inputs[k];
        if (in.kind == k_input_words)
            continue;
        const u32 rows = link_count(in, g);
        words += in.schema ? 2u * u64{rows} : 0u;
        most = rows > most ? rows : most;
    }
    return words + kin_words(most, most) + most;
}

MYMYR_HD const u32* link_table(const NodeCall& n, u32 entry) { return n.call.links + n.call.links[entry]; }

/// The first row of the ground action of expansion row `p`.
MYMYR_HD u32 first_action_row(const NodeCall& n, u32 p) { return link_table(n, link_layout(n.call).firsts())[p]; }

MYMYR_HD u32 ref_row(const NodeCall& n, u32 input, u32 field, u32 p, bool view)
{
    const LinkColumn& column = n.tables.columns(input)[field];
    u32 row = 0;
    if (!named_row(n.call.inputs, n.g, column, n.in.actions, ref_value(n, input, field, p), row) || row == k_no_row)
        return k_no_row;
    if ((column.flags & k_ref_target_mask) != 0)
        return first_action_row(n, row);
    return view && !link_window(n.call.inputs[column.to], n.g, column.of).has(row) ? k_no_row : row;
}

/// The rows of input `input` (k_action_input: the expansion rows) with items in a view from `from` on.
MYMYR_HD RowWindow item_window(const NodeCall& n, u32 input, u32 from)
{
    return input == k_action_input ? RowWindow{0u, n.in.actions.count} : link_window(n.call.inputs[input], n.g, from);
}

/// Whether row `p` has items: an expansion row whose ground action an earlier row has does not.
MYMYR_HD bool has_items(const NodeCall& n, u32 input, u32 p)
{
    return input != k_action_input || first_action_row(n, p) == p;
}

template<u32 Rows, u32 N>
MYMYR_HD void FactSet<Rows, N>::enter(u32 p)
{
    for (u32 k = 0; k < count; ++k)
    {
        const MaskExpression& e = *expressions[k];
        const bool derived = (e.flags & k_mask_derived) != 0, negative = (e.flags & k_mask_negative) != 0;
        for (u32 t = 0; t < e.num_terms; ++t)
        {
            const u32 index = e.terms[t] >> k_term_index_shift;
            const MaskSource source = static_cast<MaskSource>(e.terms[t] & 7u);
            if (source == MaskSource::Items)
            {
                const InputView& in = n.call.inputs[e.input];
                const LayerInput& m = in.masks;
                const u64* words = derived ? (negative ? m.derived_neg : m.derived_pos) : negative ? m.neg : m.pos;
                const u64 base = in.offsets ? 0u : n.g * (derived ? m.derived_stride : m.stride);
                const u64 slot = in.offsets ? link_row(in, n.g, p) : item_slot(in, n.g, p);
                masks[k].words[t] = words ? words + base + slot * (derived ? m.derived_words : m.words) : nullptr;
            }
            else if (source == MaskSource::States)
            {
                const u32 low = (1u << k_term_column_bits) - 1u;
                const u32 input = index & low, field = (index >> k_term_column_bits) & low,
                          ref = index >> (2u * k_term_column_bits);
                const u32 row = ref == 0 ? p : ref_row(n, e.input, ref - 1u, p, false);
                const InputView& in = n.call.inputs[input];
                const StateColumn* s = in.states ? in.states + field : nullptr;
                const u64* words = s ? (derived ? s->derived : s->words) : nullptr;
                masks[k].words[t] = words && row != k_no_row
                                        ? words + link_row(in, n.g, row) * (derived ? s->derived_stride : s->stride)
                                        : nullptr;
            }
            else if (source == MaskSource::After)
            {
                const u64* words = derived ? n.call.succ_derived : n.call.succ;
                const i32* offsets = n.call.action_offsets;
                const u64 row = static_cast<u64>(offsets ? offsets[n.in.actions.state] : 0) + p;
                masks[k].words[t] =
                    words ? words + row * (derived ? n.call.succ_derived_stride : n.call.succ_stride) : nullptr;
            }
        }
    }
}

/// Fills the tables of the graph (SpecCall::links, link_words of them).
template<u32 Rows>
MYMYR_NOINLINE void link_tables(const NodeCall& n)
{
    const LinkLayout at = link_layout(n.call);
    const NodeTables& tables = n.tables;
    const ActionRows& a = n.in.actions;
    u32* links = n.call.links;
    u32 end = at.header();
    const auto open = [&](u32 entry, u32 words)
    {
        links[entry] = end;
        end += words;
        return links + links[entry];
    };
    for (u32 k = 0; k < at.header(); ++k)
        links[k] = 0;
    // the first row of each ground action: rows are sorted by schema and binding, and a family's schemas ascend
    u32* first = open(at.firsts(), a.count);
    for (u32 p = 0; p < a.count; ++p)
    {
        first[p] = p;
        const u32 schema = static_cast<u32>(a.schema[p]), family = tables.families[schema];
        const i32* binding = a.binding + static_cast<u64>(p) * a.label_width;
        for (u32 s = family; s < schema; ++s)
        {
            if (tables.families[s] != family)
                continue;
            u32 row = 0;
            if (find_literal_row(a.binding, a.label_width, a.starts[s], a.starts[s + 1u], binding, n.v.schema_arity[s],
                                 row))
            {
                first[p] = row;
                break;
            }
        }
    }
    // the nodes of the actions
    const auto place = [&](u32 input, u32 rows)
    {
        u32* t = open(at.actions(input), 2u * rows);
        for (u32 p = 0; p < rows; ++p)
            t[2u * p] = k_no_row;
        const u32 own = input == k_action_input ? k_no_node_input : input;
        const NodeCellKind kind = input == k_action_input ? NodeCellKind::Actions : NodeCellKind::ItemActions;
        for (u32 k = 0; k < tables.num_cells; ++k)
        {
            const NodeCell& c = tables.cells[k];
            if (c.kind != static_cast<u32>(kind) || c.input != own || rows == 0)
                continue;
            u32 placed = 0;
            const auto put = [&](u32 p)
            {
                t[2u * p] = k;
                t[2u * p + 1u] = placed++;
            };
            if (input == k_action_input)
            {
                ActionRuns runs = schema_runs(n, tables.schemas + c.a, c.b - c.a, c.arity);
                for (u32 row = 0; action_runs_next(runs, row);)
                    put(row);
                continue;
            }
            const InputView& in = n.call.inputs[input];
            const RowWindow w = link_window(in, n.g, c.from);
            for (u32 p = w.begin; p < w.end; ++p)
                if (schema_in(tables.schemas + c.a, c.b - c.a, in.schema[link_row(in, n.g, p)]))
                    put(p);
        }
    };
    place(k_action_input, a.count);
    for (u32 k = 0; k < n.call.num_inputs; ++k)
        if (n.call.inputs[k].kind != k_input_words && n.call.inputs[k].schema)
            place(k, link_count(n.call.inputs[k], n.g));
    // the nodes before each row
    for (u32 k = 0; k < tables.num_cells; ++k)
    {
        const NodeCell& c = tables.cells[k];
        if (c.kind != static_cast<u32>(NodeCellKind::Facts) || c.input == k_no_node_input)
            continue;
        const u32 rows = link_rows_of(n.call, a, c.input, n.g);
        const RowWindow w = item_window(n, c.input, c.from);
        u32* t = open(at.before(k), rows + 1u);
        FactSet<Rows, k_max_node_parts> nodes(n, tables.parts + c.first_part, c.parts);
        u32 total = 0;
        for (u32 p = 0; p < rows; ++p)
        {
            const bool items = p >= w.begin && has_items(n, c.input, p);
            t[p] = items ? total : k_no_row;
            if (!items)
                continue;
            nodes.enter(p);
            total += nodes.size(0);
        }
        t[rows] = total;
    }
    links[at.scratch()] = end;
}

// ------------------------------------------------------------------------------------------------ the items

/// An item of a relation with links.
struct LinkItem
{
    u32 row = k_no_row;               // its row, or its expansion row
    u32 left = k_no_row, right = k_no_row;  // the rows of a pair; `left` the named row of a distinct action
    bool fixed = false;               // a fact: whether it has no slot, and its slot or its place among such facts
    u32 index = 0;
    const i32* objects = nullptr;     // of a fact, of an action, or of a row of a plain list
};

/// Orders rows of an input by the rows that two reference columns name.
struct NamedPairBefore
{
    const NodeCall* n;
    u32 input, left, right;
    MYMYR_HD bool operator()(u32 a, u32 b) const
    {
        const u32 x = ref_row(*n, input, left, a, true), y = ref_row(*n, input, left, b, true);
        return x != y ? x < y : ref_row(*n, input, right, a, true) < ref_row(*n, input, right, b, true);
    }
};

/// Orders rows of an input by the row that a reference column names and the binding of their action.
struct NamedActionBefore
{
    const NodeCall* n;
    u32 input, field, arity;
    MYMYR_HD bool operator()(u32 a, u32 b) const
    {
        const u32 x = ref_row(*n, input, field, a, true), y = ref_row(*n, input, field, b, true);
        if (x != y)
            return x < y;
        const InputView& in = n->call.inputs[input];
        return tuple_before(in.binding + link_row(in, n->g, a) * in.binding_width,
                            in.binding + link_row(in, n->g, b) * in.binding_width, arity);
    }
};

/// Calls emit(item) for each item of the relation of custom cell `c`, in order.
template<u32 Rows, class Emit>
MYMYR_HD void each_link_item(const NodeCall& n, const CustomCell& c, const Emit& emit)
{
    const CustomOp op = static_cast<CustomOp>(c.op);
    if (op == CustomOp::Expression)
    {
        FactSet<Rows, 1> facts(n, c.operand);
        const MaskExpression& e = *facts.expressions[0];
        const RowWindow w =
            facts.per_item ? item_window(n, e.input, e.flags >> k_mask_from_shift) : RowWindow{0u, 1u};
        for (u32 p = w.begin; p < w.end; ++p)
        {
            if (facts.per_item)
            {
                if (!has_items(n, e.input, p))
                    continue;
                facts.enter(p);
            }
            LinkItem x;
            x.row = facts.per_item ? p : k_no_row;
            facts.each(0, [&](bool fixed, u32 index, const i32* objects)
                       {
                           x.fixed = fixed;
                           x.index = index;
                           x.objects = objects;
                           emit(x);
                       });
        }
        return;
    }
    const u32* schemas = n.call.custom.schemas + c.a;
    if (op == CustomOp::Actions)
    {
        const ActionRows& a = n.in.actions;
        if (a.count == 0)
            return;
        ActionRuns runs = schema_runs(n, schemas, c.b - c.a, c.operand);
        LinkItem x;
        for (u32 row = 0; action_runs_next(runs, row);)
        {
            x.row = row;
            x.objects = a.binding + static_cast<u64>(row) * a.label_width;
            emit(x);
        }
        return;
    }
    const InputView& in = n.call.inputs[c.operand];
    const RowWindow w = link_window(in, n.g, op == CustomOp::Rows || op == CustomOp::ItemLiterals
                                                 ? 0u
                                                 : c.operand2 & k_view_start_mask);
    u32* scratch = n.call.links + n.call.links[link_layout(n.call).scratch()];
    switch (op)
    {
    case CustomOp::Rows:
    case CustomOp::Items:
    {
        LinkItem x;
        for (u32 p = w.begin; p < w.end; ++p)
        {
            x.row = p;
            x.objects = in.objects ? in.objects + link_row(in, n.g, p) * in.arity : nullptr;
            emit(x);
        }
        return;
    }
    case CustomOp::Pairs:
    {
        LinkItem x;
        for (u32 j = 0, pairs = pair_count(w.size(), c.a, c.b); j < pairs; ++j)
        {
            x.left = w.begin + j + c.a;
            x.right = w.begin + j + c.b;
            emit(x);
        }
        return;
    }
    case CustomOp::ItemLiterals:
    {
        const bool derived = (c.operand2 & k_item_mask_derived) != 0,
                   negative = (c.operand2 & k_item_mask_negative) != 0;
        const LayerInput& m = in.masks;
        const u64* words = derived ? (negative ? m.derived_neg : m.derived_pos) : negative ? m.neg : m.pos;
        if (!words || c.a >= c.b)
            return;
        const i32* table = derived ? n.v.derived_args : n.v.slot_args;
        const u64 base = in.offsets ? 0u : n.g * (derived ? m.derived_stride : m.stride);
        LinkItem x;
        for (u32 p = w.begin; p < w.end; ++p)
        {
            const u64 slot = in.offsets ? link_row(in, n.g, p) : item_slot(in, n.g, p);
            const u64* item = words + base + slot * (derived ? m.derived_words : m.words);
            x.row = p;
            for (u32 s = c.a; s < c.b; ++s)
                if ((item[s >> 6] >> (s & 63u)) & 1u)
                {
                    x.index = s;
                    x.objects = table + static_cast<u64>(s) * n.v.max_arity;
                    emit(x);
                }
        }
        return;
    }
    case CustomOp::ItemActions:
    {
        LinkItem x;
        for (u32 p = w.begin; in.schema && p < w.end; ++p)
        {
            const u64 row = link_row(in, n.g, p);
            if (!schema_in(schemas, c.b - c.a, in.schema[row]))
                continue;
            x.row = p;
            x.objects = in.binding + row * in.binding_width;
            emit(x);
        }
        return;
    }
    case CustomOp::DistinctActions:
    {
        const u32 field = c.operand2 >> k_view_start_bits;
        u32 rows = 0;
        for (u32 p = w.begin; in.schema && p < w.end; ++p)
            if (schema_in(schemas, c.b - c.a, in.schema[link_row(in, n.g, p)]) &&
                ref_row(n, c.operand, field, p, true) != k_no_row)
                scratch[rows++] = p;
        if (rows == 0)
            return;
        // the schemas of a family have one arity
        rows = sort_unique(scratch, rows, NamedActionBefore{&n, c.operand, field, n.v.schema_arity[schemas[0]]});
        LinkItem x;
        for (u32 k = 0; k < rows; ++k)
        {
            x.row = scratch[k];
            x.left = ref_row(n, c.operand, field, x.row, true);
            x.objects = in.binding + link_row(in, n.g, x.row) * in.binding_width;
            emit(x);
        }
        return;
    }
    case CustomOp::Distinct:
    case CustomOp::Siblings:
    case CustomOp::Cousins:
    {
        u32 rows = 0;
        for (u32 p = w.begin; p < w.end; ++p)
            if (ref_row(n, c.operand, c.a, p, true) != k_no_row && ref_row(n, c.operand, c.b, p, true) != k_no_row)
                scratch[rows++] = p;
        rows = sort_unique(scratch, rows, NamedPairBefore{&n, c.operand, c.a, c.b});
        const auto each = [&](const auto& sink)
        {
            for (u32 k = 0; k < rows; ++k)
                sink(ref_row(n, c.operand, c.a, scratch[k], true), ref_row(n, c.operand, c.b, scratch[k], true));
        };
        const auto put = [&](u32 left, u32 right)
        {
            LinkItem x;
            x.left = left;
            x.right = right;
            emit(x);
        };
        if (op == CustomOp::Distinct)
            return each(put);
        struct Out
        {
            const decltype(put)& sink;
            MYMYR_HD void put_pair(u32 a, u32 b) { sink(a, b); }
        } out{put};
        // two columns of rows of one input
        const u32 nodes = link_count(n.call.inputs[n.tables.columns(c.operand)[c.a].to], n.g);
        const KinView kin = kin_view(scratch + rows, nodes, rows, nullptr);
        (void)kin_prepare(kin, each, false);
        kin_emit(kin, op == CustomOp::Cousins, out);
        return;
    }
    default: return;
    }
}

// ------------------------------------------------------------------------------------------------ the nodes

inline constexpr u64 k_no_node = ~u64{0};

/// The facts of a node cell in the row entered last, kept for the next lookup.
template<u32 Rows>
struct CellFacts
{
    using Set = FactSet<Rows, k_max_node_parts>;
    alignas(Set) unsigned char bytes[sizeof(Set)];
    u32 cell = k_no_row;
    u32 row = k_no_row;

    MYMYR_HD Set& of(const NodeCall& n, u32 k)
    {
        if (cell != k)
        {
            const NodeCell& c = n.tables.cells[k];
            ::new (static_cast<void*>(bytes)) Set(n, n.tables.parts + c.first_part, c.parts);
            cell = k;
            row = k_no_row;
        }
        return *reinterpret_cast<Set*>(bytes);
    }
};

/// Finds the nodes that the slots of a relation's tuples name. `node_first` null: only whether they exist.
template<u32 Rows>
struct LinkNodes
{
    const NodeCall& n;
    const u64* node_first;
    const u64* collection_base;
    CellFacts<Rows> facts[4];  // of the cells used last
    u32 next = 0;

    MYMYR_HD LinkNodes(const NodeCall& call, const u64* first, const u64* base)
        : n(call), node_first(first), collection_base(base)
    {
    }

    [[nodiscard]] MYMYR_HD u64 first_of(u32 cell) const { return node_first ? node_first[cell] : 0u; }

    /// The node of the fact in node cell `k`, over the graph or over row `p`.
    MYMYR_HD u64 fact_node(u32 k, u32 p, bool fixed, u32 index, const i32* objects)
    {
        const NodeCell& c = n.tables.cells[k];
        u64 before = 0;
        if (c.input != k_no_node_input)
        {
            const u32 at = p == k_no_row ? k_no_row : link_table(n, link_layout(n.call).before(k))[p];
            if (at == k_no_row)
                return k_no_node;
            before = at;
        }
        u32 held = 0;
        while (held < 4u && facts[held].cell != k)
            ++held;
        if (held == 4u)
        {
            held = next;
            next = (next + 1u) % 4u;
        }
        FactSet<Rows, k_max_node_parts>& set = facts[held].of(n, k);
        if (c.input != k_no_node_input && facts[held].row != p)
        {
            set.enter(p);
            facts[held].row = p;
        }
        u32 slots = index;
        if (fixed)
        {
            if (set.fixed_part(objects) == set.count)
                return k_no_node;
            slots = set.lo;
            if (set.lo < set.hi)
                (void)find_literal_row(set.table, n.v.max_arity, set.lo, set.hi, objects, set.arity, slots);
        }
        else if (index < set.lo || index >= set.hi || set.slot_part(index, 0) == set.count)
            return k_no_node;
        for (u32 w = set.first_word(); w < (slots >> 6); ++w)
            before += popcount64(set.word(w, 0));
        const u64 below = (u64{1} << (slots & 63u)) - 1u;
        if (below != 0 && slots > set.lo)
            before += popcount64(set.word(slots >> 6, 0) & below);
        for (u32 q = 0; q < set.fixed.count && tuple_before(set.fixed.row(q), objects, set.arity); ++q)
            before += set.fixed_part(set.fixed.row(q)) != set.count ? 1u : 0u;
        return first_of(k) + before;
    }

    /// The node of the action of row `p` of `input` in the node cells [first, first + cells).
    MYMYR_HD u64 action_node(u32 input, u32 p, u32 first, u32 cells) const
    {
        const u32* t = link_table(n, link_layout(n.call).actions(input)) + 2u * u64{p};
        return t[0] == k_no_row || t[0] < first || t[0] - first >= cells ? k_no_node : first_of(t[0]) + t[1];
    }

    /// The node of row `p` of input `input` in the set whose rows begin with the retained row `from`.
    MYMYR_HD u64 row_node(u64 base, u32 input, u32 from, u32 p) const
    {
        const RowWindow w = link_window(n.call.inputs[input], n.g, from);
        return w.has(p) ? base + (p - w.begin) : k_no_node;
    }

    /// The node of the literal with the key `value` in the node cells [first, first + cells).
    MYMYR_HD u64 key_node(i32 value, u32 first, u32 cells)
    {
        if (value < 0)
            return k_no_node;
        const LiteralKey key = parse_literal_key(value);
        const i32* objects =
            (key.derived ? n.v.derived_args : n.v.slot_args) + static_cast<u64>(key.slot) * n.v.max_arity;
        for (u32 k = first; k < first + cells; ++k)
        {
            const MaskExpression& e = n.tables.expressions[n.tables.parts[n.tables.cells[k].first_part].expression];
            if (((e.flags & k_mask_derived) != 0) != key.derived)
                continue;
            // what the nodes of the cell are: the literals of their lowest goal level, or atoms
            u32 level = 0;
            bool negative = false;
            for (u32 t = 0; t < e.num_terms; ++t)
                if ((e.terms[t] & k_term_holds) != 0 && static_cast<MaskSource>(e.terms[t] & 7u) == MaskSource::Goal)
                {
                    level = e.terms[t] >> k_term_index_shift;
                    negative = (e.flags & k_mask_negative) != 0;
                    break;
                }
            if (level != key.level || negative != key.negative)
                continue;
            if (const u64 node = fact_node(k, k_no_row, false, key.slot, objects); node != k_no_node)
                return node;
        }
        return k_no_node;
    }

    /// The node that `name` names for item `x`, an item of the rows of `input`.
    MYMYR_HD u64 named(const NodeName& name, u32 input, const LinkItem& x)
    {
        if (name.what == k_name_key)
            return key_node(ref_value(n, input, name.field, x.row), name.first_cell, name.cells);
        u32 p = k_no_row;
        switch (name.where)
        {
        case k_at_item: p = x.row; break;
        case k_at_left: p = x.left; break;
        case k_at_right: p = x.right; break;
        case k_at_ref: p = ref_row(n, input, name.field, x.row, true); break;
        default:
            if (const RowWindow w = link_window(n.call.inputs[name.input], n.g, name.from); w.size() != 0)
                p = name.where == k_at_first ? w.begin : w.end - 1u;
        }
        if (p == k_no_row)
            return k_no_node;
        if (name.what == k_name_fact)
            return fact_node(name.cell, p, x.fixed, x.index, x.objects);
        if (name.collection != k_no_node_input)
            return row_node(collection_base ? collection_base[name.collection] : 0u, name.input, 0u, p);
        if (name.cell != k_no_node_input)
            return row_node(first_of(name.cell), name.input, n.tables.cells[name.cell].from, p);
        return action_node(name.input, p, name.first_cell, name.cells);
    }
};

/// The input whose rows the items of custom cell `c` are of.
MYMYR_HD u32 link_input(const NodeCall& n, const CustomCell& c)
{
    if (c.op == static_cast<u32>(CustomOp::Expression))
        return n.tables.expressions[c.operand].input;
    return c.op == static_cast<u32>(CustomOp::Actions) ? k_action_input : c.operand;
}

/// Whether the custom cell is counted and written by the functions here: every one but those of plain masks.
MYMYR_HD bool is_link_cell(const CustomCell& c, const CustomCellInfo& info)
{
    return c.op >= static_cast<u32>(CustomOp::Rows) || (info.flags & k_cell_general) != 0u;
}

/// The tuples of custom cell `c` with the slots `slots`.
template<u32 Rows>
MYMYR_NOINLINE u64 count_link_cell(const NodeCall& n, const CustomCell& c, const CustomSlot* slots)
{
    LinkNodes<Rows> nodes(n, nullptr, nullptr);
    const u32 input = link_input(n, c);
    u64 tuples = 0;
    each_link_item<Rows>(n, c, [&](const LinkItem& x)
                         {
                             for (u32 s = 0; s < c.arity; ++s)
                                 if (slots[s].kind == k_slot_named &&
                                     nodes.named(n.tables.name(slots[s].column), input, x) == k_no_node)
                                     return;
                             ++tuples;
                         });
    return tuples;
}

/// Writes these tuples, `tuples` of them, to `dst`: the nodes of node cell k start at entity node_first[k].
template<class I, u32 Rows>
MYMYR_NOINLINE void fill_link_cell(const NodeCall& n, const CustomCell& c, const CustomSlot* slots,
                                   const ItemEntities& e, const u64* node_first, u64 tuples, I* dst)
{
    LinkNodes<Rows> nodes(n, node_first, e.collection_base);
    const u32 input = link_input(n, c);
    u64 tuple = 0;
    each_link_item<Rows>(
        n, c,
        [&](const LinkItem& x)
        {
            // behind the last tuple are items without their nodes alone
            if (tuple == tuples)
                return;
            for (u32 s = 0; s < c.arity; ++s)
            {
                const CustomSlot& slot = slots[s];
                const u32 p = slot.position == 1u ? x.left : slot.position == 2u ? x.right : x.row;
                u64 entity = 0;
                switch (slot.kind)
                {
                case k_slot_object: entity = e.entity_base + static_cast<u64>(x.objects[slot.column]); break;
                case k_slot_row_object:
                {
                    const InputView& in = n.call.inputs[input];
                    const i32* objects = in.fields[slot.collection] + link_row(in, n.g, x.row) * slot.position;
                    entity = e.entity_base + static_cast<u64>(objects[slot.column]);
                    break;
                }
                case k_slot_entity:
                    entity = nodes.row_node(e.collection_base[slot.collection], input, 0u, p);
                    break;
                case k_slot_row_node:
                    entity = nodes.row_node(node_first[slot.column], input, n.tables.cells[slot.column].from, p);
                    break;
                case k_slot_node:
                    entity = n.tables.cells[slot.column].kind == static_cast<u32>(NodeCellKind::Facts)
                                 ? nodes.fact_node(slot.column, x.row, x.fixed, x.index, x.objects)
                                 : nodes.action_node(input, x.row, slot.column, 1u);
                    break;
                case k_slot_named: entity = nodes.named(n.tables.name(slot.column), input, x); break;
                case k_slot_predicate: entity = e.predicate; break;
                case k_slot_auxiliary: entity = e.auxiliary; break;
                default: entity = e.first_target + tuple; break;
                }
                // a tuple whose node is missing is written over by the next one
                if (entity == k_no_node)
                    return;
                dst[tuple * c.arity + s] = static_cast<I>(entity);
            }
            ++tuple;
        });
}

/// Whether the nodes of row `p` can be targets by entry `target` of node cell `c`: targets can be the items of a view.
MYMYR_HD bool lists_row(const NodeCall& n, const NodeCell& c, const NodePart& target, u32 p)
{
    const bool facts = c.kind == static_cast<u32>(NodeCellKind::Facts);
    const u32 from = facts ? n.tables.expressions[target.expression].flags >> k_mask_from_shift
                     : target.expression == k_no_node_input ? 0u
                                                            : target.expression;
    return p >= item_window(n, c.input, from).begin;
}

/// The nodes and targets of node cell `k`: count_node_cell in a call with links.
template<u32 Rows>
MYMYR_NOINLINE NodeCounts count_link_node_cell(const NodeCall& n, u32 k)
{
    const NodeCell& c = n.tables.cells[k];
    if (c.input == k_no_node_input)
        return count_node_cell<Rows>(n, c);
    NodeCounts out;
    const RowWindow w = item_window(n, c.input, c.from);
    if (c.kind == static_cast<u32>(NodeCellKind::Facts))
    {
        out.nodes = link_table(n, link_layout(n.call).before(k))[link_rows_of(n.call, n.in.actions, c.input, n.g)];
        if (c.targets == 0)
            return out;
        const FactSet<Rows, k_max_node_parts> nodes(n, n.tables.parts + c.first_part, c.parts);
        FactSet<Rows, k_max_node_parts> targets = target_facts<Rows>(n, c, nodes);
        for (u32 p = w.begin; p < w.end; ++p)
            if (has_items(n, c.input, p))
            {
                targets.enter(p);
                targets.each(0,
                             [&](bool fixed, u32 at, const i32* objects)
                             {
                                 const u32 q = fixed ? targets.fixed_part(objects) : targets.slot_part(at, 0);
                                 out.targets += lists_row(n, c, n.tables.targets[c.first_target + q], p) ? 1u : 0u;
                             });
            }
        return out;
    }
    const bool rows = c.kind == static_cast<u32>(NodeCellKind::Rows);
    if (!rows && !n.call.inputs[c.input].schema)
        return out;
    const u32* t = rows ? nullptr : link_table(n, link_layout(n.call).actions(c.input));
    for (u32 p = w.begin; p < w.end; ++p)
        if (rows || t[2u * p] == k)
        {
            ++out.nodes;
            out.targets += c.targets != 0 && lists_row(n, c, n.tables.targets[c.first_target], p) ? 1u : 0u;
        }
    return out;
}

/// fill_node_cell in a call with links, of node cell `k`.
template<class I, u32 Rows>
MYMYR_NOINLINE void fill_link_node_cell(const NodeCall& n, u32 k, u64 first, I* entity, u64 position, u64 target_at,
                                        const GraphOut<I>& out)
{
    const NodeCell& c = n.tables.cells[k];
    if (c.input == k_no_node_input)
        return fill_node_cell<I, Rows>(n, c, first, entity, position, target_at, out);
    const bool own = c.block == static_cast<u32>(NodeBlock::Own);
    const NodePart* parts = n.tables.parts + c.first_part;
    const NodePart* targets = n.tables.targets + c.first_target;
    u32 q = 0, t = 0;
    const auto node = [&](u32 part, u32 target, i32 ref)
    {
        const u64 id = first + q;
        if (own)
        {
            if (out.entity_role)
            {
                out.entity_role[id] = static_cast<u8>(parts[part].code);
                out.entity_ref[id] = static_cast<I>(ref);
            }
            entity[position + q] = static_cast<I>(id);
        }
        if (target < c.targets && out.target_entity)
        {
            out.target_entity[target_at + t] = static_cast<I>(id);
            out.target_group[target_at + t] = static_cast<u8>(targets[target].code);
            ++t;
        }
        ++q;
    };
    const RowWindow w = item_window(n, c.input, c.from);
    if (c.kind == static_cast<u32>(NodeCellKind::Facts))
    {
        const i32* index = c.input == k_action_input ? n.in.actions.index : nullptr;
        FactSet<Rows, k_max_node_parts> nodes(n, parts, c.parts);
        const bool lists = c.targets != 0;
        FactSet<Rows, k_max_node_parts> listed(n, lists ? targets : parts, lists ? c.targets : 1u);
        listed.fixed = nodes.fixed;
        for (u32 p = w.begin; p < w.end; ++p)
        {
            if (!has_items(n, c.input, p))
                continue;
            nodes.enter(p);
            listed.enter(p);
            nodes.each(0, [&](bool fixed, u32 at, const i32* objects)
                       {
                           const auto part_in = [&](const auto& set)
                           { return fixed ? set.fixed_part(objects) : set.slot_part(at, 0); };
                           u32 target = lists ? part_in(listed) : 0u;
                           if (target < c.targets && !lists_row(n, c, targets[target], p))
                               target = c.targets;
                           node(part_in(nodes), target, index ? index[p] : static_cast<i32>(p));
                       });
        }
        return;
    }
    const bool rows = c.kind == static_cast<u32>(NodeCellKind::Rows);
    if (!rows && !n.call.inputs[c.input].schema)
        return;
    const u32* of = rows ? nullptr : link_table(n, link_layout(n.call).actions(c.input));
    for (u32 p = w.begin; p < w.end; ++p)
        if (rows || of[2u * p] == k)
            node(0, c.targets != 0 && !lists_row(n, c, targets[0], p) ? c.targets : 0u, static_cast<i32>(p));
}

/// fill_collection in a call with links.
template<class I>
MYMYR_HD u32 fill_link_collection(const SpecCall& call, u32 k, u64 g, u64 base, u64 position, u8* entity_role,
                                  I* entity_ref, I* entity_out, i32* const* field_out)
{
    const CollectionView& collection = call.collections[k];
    const InputView& in = call.inputs[collection.input];
    const RowWindow w = link_window(in, g, 0);
    for (u32 p = w.begin, j = 0; p < w.end; ++p, ++j)
    {
        if (entity_role)
        {
            entity_role[base + j] = static_cast<u8>(collection.role);
            entity_ref[base + j] = static_cast<I>(p);
        }
        entity_out[position + j] = static_cast<I>(base + j);
        for (u32 f = 0; f < collection.num_fields; ++f)
            field_out[f][position + j] = in.fields[collection.fields[f]][link_row(in, g, p)];
    }
    return w.size();
}

/// The rows of collection `k`, a set over one input, in graph g.
template<u32 Rows>
MYMYR_HD u32 collection_rows(const SpecCall& call, u32 k, u64 g)
{
    const InputView& in = call.inputs[call.collections[k].input];
    if constexpr (has_links(Rows))
        return link_window(in, g, 0).size();
    else
        return sequence_window(in, g).used;
}
}  // namespace mymyr::encoding::detail
