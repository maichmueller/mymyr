#pragma once

// The conjunctions of masks, node sets and target groups of a definition in one graph (custom_cells.hpp:
// MaskExpression, NodeCell), written once for the host and for device kernels. relations.hpp includes this header in
// its middle: it uses the inputs and items of that header, and count_custom_graph and fill_graph_custom use the
// functions here. The rules of the device-code subset hold.
//
// The facts of an expression in one graph, or in one retained item of a sequence, are in the order of their objects.
// Those of the predicate's slots are the set bits of one word at a time. The others have no slot, because no state
// changes their truth: the constant literals of a goal, and the atoms of a static predicate. They are few, and are
// merged into the bits.
//
// The place of a node follows from masks and counts alone: the first node of its cell, plus the facts of the cell in
// the items before, plus those with smaller objects in its own item (NodeRank). So node cells, relations and target
// lists are written in any order. The nodes of a row, an action or an item of a sequence are placed by its position.

namespace mymyr::encoding::detail
{
/// What the functions of one graph read: the call and its tables, the instance, the row, and the items of the sequence
/// read last. `g` is the graph's row of the call's inputs.
struct NodeCall
{
    const SpecCall& call;
    const InstanceView& v;
    const RowInput& in;
    u64 g;
    NodeTables tables;
    GoalWords goal;
    BoundItems& bound;
};

MYMYR_HD NodeCall node_call(const SpecCall& call, const InstanceView& v, const RowInput& in, u64 g, BoundItems& bound)
{
    return {call, v, in, g, node_tables(call.custom), goal_words(v, in), bound};
}

MYMYR_HD const u32* literal_columns(const InstanceView& v, u32 predicate)
{
    return v.literal_ranges + static_cast<u64>(predicate) * k_literal_columns;
}

/// The run of the constant literals of one layer, predicate and sign in `rows`: [first, last).
MYMYR_HD void literal_run(const ConstantRows& rows, i32 layer, u32 predicate, bool negative, u32& first, u32& last)
{
    first = last = 0;
    if (rows.count == 0)
        return;
    const i32 key[k_constant_objects] = {layer, static_cast<i32>(predicate), negative ? 1 : 0};
    first = constant_lower_bound(rows, key, k_constant_objects);
    last = first;
    while (last < rows.count && compare_constant(rows.row(last), key, 0) == 0)
        ++last;
}

/// The constant literals that hold goal level `level`, and its layer among them.
template<u32 Rows>
MYMYR_HD ConstantRows level_constants(const NodeCall& n, u32 level, i32& layer)
{
    layer = level == 0 ? 0 : static_cast<i32>(level - 1u);
    if (level == 0)
        return n.goal.constants;
    if (has_layers(Rows) && n.in.layers && n.in.layers->subgoals.layers != 0)
        return n.in.layers->constants;
    return {};
}

/// Whether goal level `level` has, as given, the constant literal of the predicate, the sign and the `arity` objects.
template<u32 Rows>
MYMYR_HD bool level_has_constant(const NodeCall& n, u32 level, u32 predicate, bool negative, const i32* objects, u32 arity)
{
    i32 layer = 0;
    const ConstantRows rows = level_constants<Rows>(n, level, layer);
    u32 first = 0, last = 0, at = 0;
    literal_run(rows, layer, predicate, negative, first, last);
    return first != last && find_literal_row(rows.rows + k_constant_objects, rows.width, first, last, objects, arity, at);
}

/// Whether goal level `level` lists that constant literal: it has it, and the placement of repeated literals
/// (FlatOptions::repeated_literals) leaves it there.
template<u32 Rows>
MYMYR_HD bool level_lists_constant(const NodeCall& n, u32 level, u32 predicate, bool negative, const i32* objects,
                                   u32 arity)
{
    if (!level_has_constant<Rows>(n, level, predicate, negative, objects, arity))
        return false;
    if (!placement_applies<Rows>(n.v, n.in))
        return true;
    const bool lowest = n.v.repeated_literals == RepeatedLiterals::Lowest;
    const u32 begin = lowest ? 0u : level + 1u;
    const u32 end = lowest ? level : level_count(n.in.layers->subgoals) + 1u;
    for (u32 l = begin; l < end; ++l)
        if (level_has_constant<Rows>(n, l, predicate, negative, objects, arity))
            return false;
    return true;
}

/// Whether the mask is a state of the call, of a row or after an action, which all have the same static atoms.
template<u32 Rows>
MYMYR_HD bool is_state_source(MaskSource source)
{
    return source == MaskSource::State || source == MaskSource::Previous ||
           (has_links(Rows) && (source == MaskSource::States || source == MaskSource::After));
}

/// Whether the fact of the `arity` objects `objects`, which has no slot, is one of expression `e`. A static predicate's
/// atoms have the same truth in every state; any other atom without a slot is in no state, and none is in a state-words
/// input or in the masks of an item.
template<u32 Rows>
MYMYR_HD bool fixed_fact(const NodeCall& n, const MaskExpression& e, const i32* objects, u32 arity)
{
    for (u32 k = 0; k < e.num_terms; ++k)
    {
        const u32 code = e.terms[k];
        const MaskSource source = static_cast<MaskSource>(code & 7u);
        bool has = false;
        if (source == MaskSource::Goal)
            has = level_lists_constant<Rows>(n, code >> k_term_index_shift, e.predicate, (e.flags & k_mask_negative) != 0,
                                             objects, arity);
        else if (is_state_source<Rows>(source) && (e.flags & k_mask_static) != 0)
        {
            const u32* r = literal_columns(n.v, e.predicate);
            u32 at = 0;
            has = r[k_literal_predicate_kind] == k_literal_static_predicate &&
                  find_literal_row(n.v.static_args, n.v.max_arity, r[k_literal_static_begin], r[k_literal_static_end],
                                   objects, arity, at);
        }
        if (has != ((code & k_term_holds) != 0))
            return false;
    }
    return true;
}

/// The facts without a slot that an expression can have, in the order of their objects: the constant literals of its
/// lowest goal level, the static rows of an expression over atoms, or none.
struct FixedFacts
{
    const i32* objects = nullptr;
    u32 width = 0;
    u32 count = 0;
    bool constants = false;
    u32 first_ref = 0;  // the reference of the first one: its row among the constant literals of its level, or the
                        // instance's static rows

    [[nodiscard]] MYMYR_HD const i32* row(u32 k) const { return objects + static_cast<u64>(k) * width; }
    /// The entity_ref of the node of fact k.
    [[nodiscard]] MYMYR_HD i32 ref(u32 k) const
    {
        const i32 at = static_cast<i32>(first_ref + k);
        return constants ? -2 - at : at;
    }
};

template<u32 Rows>
MYMYR_HD FixedFacts fixed_facts(const NodeCall& n, const MaskExpression& e)
{
    for (u32 k = 0; k < e.num_terms; ++k)
    {
        const u32 code = e.terms[k];
        const MaskSource source = static_cast<MaskSource>(code & 7u);
        if ((code & k_term_holds) == 0 || (source != MaskSource::Goal && source != MaskSource::Items))
            continue;
        if (source == MaskSource::Items)
            return {};
        // the terms are sorted: this is the lowest level
        i32 layer = 0;
        const ConstantRows rows = level_constants<Rows>(n, code >> k_term_index_shift, layer);
        u32 first = 0, last = 0;
        literal_run(rows, layer, e.predicate, (e.flags & k_mask_negative) != 0, first, last);
        if (first == last)
            return {};
        const u32 layer_row = layer == 0 ? 0u : constant_lower_bound(rows, &layer, 1);
        return {rows.row(first) + k_constant_objects, rows.width, last - first, true, first - layer_row};
    }
    const u32* r = literal_columns(n.v, e.predicate);
    if ((e.flags & k_mask_static) == 0 || r[k_literal_predicate_kind] != k_literal_static_predicate)
        return {};
    const u32 begin = r[k_literal_static_begin];
    return {n.v.static_args + static_cast<u64>(begin) * n.v.max_arity, n.v.max_arity, r[k_literal_static_end] - begin,
            false, begin};
}

/// The masks of an expression in one graph.
struct ExpressionMasks
{
    const u64* words[k_max_terms_of_expression];  // null: no bit is set
    u64 strides[k_max_terms_of_expression];       // the words from one item of the sequence to the next, 0 for a mask
                                                  // of the graph
    u32 holds;                                    // bit k: the facts are in mask k
    u32 count;

    /// Word `w` of the facts of the item in physical slot `item`.
    [[nodiscard]] MYMYR_HD_HOT u64 word(u32 w, u64 item) const
    {
        u64 x = ~u64{0};
        for (u32 k = 0; k < count; ++k)
        {
            const u64 bits = words[k] ? words[k][item * strides[k] + w] : u64{0};
            x &= ((holds >> k) & 1u) != 0 ? bits : ~bits;
        }
        return x;
    }
};

template<u32 Rows>
MYMYR_HD ExpressionMasks expression_masks(const NodeCall& n, const MaskExpression& e)
{
    ExpressionMasks out{};
    out.count = e.num_terms;
    const bool derived = (e.flags & k_mask_derived) != 0, negative = (e.flags & k_mask_negative) != 0;
    for (u32 k = 0; k < e.num_terms; ++k)
    {
        const u32 code = e.terms[k], index = code >> k_term_index_shift;
        out.holds |= (code & k_term_holds) != 0 ? 1u << k : 0u;
        switch (static_cast<MaskSource>(code & 7u))
        {
        case MaskSource::State: out.words[k] = derived ? n.in.derived : n.in.atoms; break;
        case MaskSource::Previous: out.words[k] = derived ? n.in.previous_derived : n.in.previous; break;
        case MaskSource::Words:
        {
            const InputView& input = n.call.inputs[index];
            out.words[k] = input.words && !derived ? input.words + n.g * input.stride : nullptr;
            break;
        }
        case MaskSource::Goal:
        {
            Cell c{};
            c.op = goal_op(derived, negative, GoalMode::Plain, index);
            out.words[k] = goal_cell_mask<Rows>(c, n.goal, n.in);
            break;
        }
        case MaskSource::States:
        case MaskSource::After: break;  // FactSet::enter
        case MaskSource::Items:
        {
            if constexpr (has_links(Rows))
                break;
            const BoundItems& items = bound_items(n.bound, n.call.inputs[e.input], e.input, n.g);
            out.words[k] = items.masks[(negative ? k_item_mask_negative : 0u) | (derived ? k_item_mask_derived : 0u)];
            out.strides[k] = items.strides[derived ? 1 : 0];
            break;
        }
        }
    }
    return out;
}

/// The facts of up to N expressions over one predicate that have one home and share no fact: a source of a relation
/// (N 1), the parts of a node cell, or the targets among them.
template<u32 Rows, u32 N>
struct FactSet
{
    const NodeCall& n;
    const MaskExpression* expressions[N];
    ExpressionMasks masks[N];
    u32 count;
    u32 lo, hi;  // the slots of the predicate
    u32 arity;
    const i32* table;  // the objects of the slots
    FixedFacts fixed;
    u32 whole;      // the expression that has every fact of `fixed`, `count` if they have to be looked at one by one
    bool per_item;  // the facts are of the items of a sequence

    /// The facts of the expressions that `expression(k)` numbers, k below `size`.
    MYMYR_HD FactSet(const NodeCall& call, const NodePart* parts, u32 size) : n(call), count(size)
    {
        for (u32 k = 0; k < size; ++k)
            bind(k, n.tables.expressions[parts[k].expression]);
        finish();
    }
    MYMYR_HD FactSet(const NodeCall& call, u32 expression) : n(call), count(1)
    {
        bind(0, n.tables.expressions[expression]);
        finish();
    }

    /// Word `w` of the slots of the facts of an item (0 for a graph), and of those of expression k alone.
    [[nodiscard]] MYMYR_HD_HOT u64 word(u32 w, u64 item) const
    {
        u64 x = masks[0].word(w, item);
        if constexpr (N > 1)
            for (u32 k = 1; k < count; ++k)
                x |= masks[k].word(w, item);
        return x & range(w);
    }
    [[nodiscard]] MYMYR_HD u32 first_word() const { return lo >> 6; }
    [[nodiscard]] MYMYR_HD u32 end_word() const { return lo < hi ? ((hi - 1u) >> 6) + 1u : lo >> 6; }

    /// The expression that has the fact without a slot with the objects `objects`, `count` for none.
    [[nodiscard]] MYMYR_HD u32 fixed_part(const i32* objects) const
    {
        if (whole != count)
            return whole;
        for (u32 k = 0; k < count; ++k)
            if (fixed_fact<Rows>(n, *expressions[k], objects, arity))
                return k;
        return count;
    }
    /// The expression that has the fact of slot `slot`, `count` for none.
    [[nodiscard]] MYMYR_HD u32 slot_part(u32 slot, u64 item) const
    {
        for (u32 k = 0; k < count; ++k)
            if ((masks[k].word(slot >> 6, item) >> (slot & 63u)) & 1u)
                return k;
        return count;
    }

    /// The facts of an item.
    [[nodiscard]] MYMYR_HD u32 size(u64 item) const
    {
        u32 total = 0;
        for (u32 w = first_word(); w < end_word(); ++w)
            total += popcount64(word(w, item));
        if (whole != count)
            return total + fixed.count;
        for (u32 k = 0; k < fixed.count; ++k)
            total += fixed_part(fixed.row(k)) != count ? 1u : 0u;
        return total;
    }

    /// Calls emit(fixed, index, objects) for each fact of an item in the order of their objects: `index` its slot, or
    /// with `fixed` its position among the facts without a slot.
    template<class Emit>
    MYMYR_HD void each(u64 item, const Emit& emit) const
    {
        // one call of emit: a kernel has its code once
        u32 k = next_fixed(0), w = first_word();
        const u32 end = end_word();
        u64 bits = w < end ? word(w, item) : 0u;
        for (;;)
        {
            while (bits == 0u && ++w < end)
                bits = word(w, item);
            u32 index = k;
            const i32* objects = nullptr;
            if (bits != 0u)
            {
                index = w * 64u + lowest_bit64(bits);
                objects = table + static_cast<u64>(index) * n.v.max_arity;
            }
            const bool without_slot =
                k < fixed.count && (bits == 0u || tuple_before(fixed.row(k), objects, arity));
            if (without_slot)
            {
                index = k;
                objects = fixed.row(k);
                k = next_fixed(k + 1u);
            }
            else if (bits != 0u)
                bits &= bits - 1u;
            else
                return;
            emit(without_slot, index, objects);
        }
    }

    /// With links (row_links.hpp): the facts are now those of row `p` of the expressions' input, read as item 0.
    MYMYR_HD void enter(u32 p);

private:
    MYMYR_HD void bind(u32 k, const MaskExpression& e)
    {
        expressions[k] = &e;
        masks[k] = expression_masks<Rows>(n, e);
    }
    MYMYR_HD void finish()
    {
        const MaskExpression& e = *expressions[0];
        const u32* r = literal_columns(n.v, e.predicate);
        const u32 kind = r[k_literal_predicate_kind];
        const bool derived = (e.flags & k_mask_derived) != 0;
        lo = hi = 0;
        if (kind == k_literal_fluent_predicate && !derived)
        {
            lo = r[k_literal_fluent_begin];
            hi = r[k_literal_fluent_end];
        }
        else if (kind == k_literal_derived_predicate && derived)
        {
            lo = r[k_literal_derived_begin];
            hi = r[k_literal_derived_end];
        }
        arity = r[k_literal_arity];
        table = derived ? n.v.derived_args : n.v.slot_args;
        fixed = fixed_facts<Rows>(n, e);
        // a static atom holds in every state
        whole = count;
        for (u32 k = 0; k < count && fixed.count != 0 && !fixed.constants; ++k)
        {
            bool states = true;
            for (u32 t = 0; t < expressions[k]->num_terms; ++t)
            {
                const u32 code = expressions[k]->terms[t];
                const MaskSource source = static_cast<MaskSource>(code & 7u);
                states = states && (code & k_term_holds) != 0 && is_state_source<Rows>(source);
            }
            if (states)
                whole = k;
        }
        per_item = e.input != k_no_node_input;
    }
    /// The bits of word `w` in the predicate's slots.
    [[nodiscard]] MYMYR_HD u64 range(u32 w) const
    {
        u64 x = ~u64{0};
        if (w == (lo >> 6))
            x &= ~u64{0} << (lo & 63u);
        if (w == ((hi - 1u) >> 6))
            x &= ~u64{0} >> (63u - ((hi - 1u) & 63u));
        return x;
    }
    [[nodiscard]] MYMYR_HD u32 next_fixed(u32 k) const
    {
        while (k < fixed.count && fixed_part(fixed.row(k)) == count)
            ++k;
        return k;
    }
};

/// The retained items that a fact set is read in: those of its sequence, or one for the facts of a graph.
template<u32 Rows, u32 N>
MYMYR_HD ItemRun fact_items(const FactSet<Rows, N>& set)
{
    if (!set.per_item)
        return {1u, 0u, 1u};
    const u32 input = set.expressions[0]->input;
    return bound_items(set.n.bound, set.n.call.inputs[input], input, set.n.g).run;
}

/// The place of facts among the nodes of a facts cell, asked for in ascending order within an item and item by item.
template<u32 Rows>
struct NodeRank
{
    FactSet<Rows, k_max_node_parts> nodes;
    u64 item = 0;
    u32 before = 0;    // the nodes of the items before
    u32 in_words = 0;  // those of the item in the words before `w`
    u32 w = 0;
    u32 in_fixed = 0;  // those without a slot before fact `next` of them
    u32 next = 0;

    MYMYR_HD NodeRank(const NodeCall& n, const NodeCell& c) : nodes(n, n.tables.parts + c.first_part, c.parts) {}

    /// The next item is the one in physical slot `at`. A set with nodes for the facts of a graph starts again in each
    /// item of a relation.
    MYMYR_HD void begin(u32 j, u64 at)
    {
        if (nodes.per_item && j != 0)
            before += nodes.size(item);
        item = nodes.per_item ? at : 0u;
        in_words = in_fixed = next = 0;
        w = nodes.first_word();
    }
    /// The nodes with smaller objects than the fact of slot `slot`, which has the objects `objects`.
    [[nodiscard]] MYMYR_HD u32 of_slot(u32 slot, const i32* objects)
    {
        return before + slots_before(slot) + fixed_before(objects);
    }
    /// The same for a fact without a slot.
    [[nodiscard]] MYMYR_HD u32 of_fixed(const i32* objects)
    {
        u32 end = nodes.lo;
        if (nodes.lo < nodes.hi)
            (void)find_literal_row(nodes.table, nodes.n.v.max_arity, nodes.lo, nodes.hi, objects, nodes.arity, end);
        return before + slots_before(end) + fixed_before(objects);
    }

private:
    /// The nodes of the item in the slots of the predicate below `end`.
    [[nodiscard]] MYMYR_HD u32 slots_before(u32 end)
    {
        for (; w < (end >> 6); ++w)
            in_words += popcount64(nodes.word(w, item));
        const u64 below = (u64{1} << (end & 63u)) - 1u;
        // the word past the last one of the predicate is not read
        return in_words + (below != 0 && end > nodes.lo ? popcount64(nodes.word(end >> 6, item) & below) : 0u);
    }
    [[nodiscard]] MYMYR_HD u32 fixed_before(const i32* objects)
    {
        for (; next < nodes.fixed.count && tuple_before(nodes.fixed.row(next), objects, nodes.arity); ++next)
            in_fixed += nodes.fixed_part(nodes.fixed.row(next)) != nodes.count ? 1u : 0u;
        return in_fixed;
    }
};

/// The runs of the graph's expansion rows of the schemas `schemas` (`count` of them), of `arity` parameters.
MYMYR_HD ActionRuns schema_runs(const NodeCall& n, const u32* schemas, u32 count, u32 arity)
{
    Cell c{};
    c.a = 0;
    c.b = count;
    c.logical_arity = static_cast<u16>(arity);
    ActionRuns runs;
    action_runs_begin(runs, c, schemas, n.in.actions);
    return runs;
}

/// The distinct ground actions of those schemas in the graph.
MYMYR_HD u32 schema_action_count(const NodeCall& n, const u32* schemas, u32 count, u32 arity)
{
    if (n.in.actions.count == 0)
        return 0;
    if (count == 1u)
        return n.in.actions.starts[schemas[0] + 1u] - n.in.actions.starts[schemas[0]];
    ActionRuns runs = schema_runs(n, schemas, count, arity);
    u32 total = 0, row = 0;
    while (action_runs_next(runs, row))
        ++total;
    return total;
}

/// The nodes and targets of a node cell in a graph.
struct NodeCounts
{
    u32 nodes = 0;
    u32 targets = 0;
};

/// The nodes of a cell of another kind than Facts.
MYMYR_HD u32 position_count(const NodeCall& n, const NodeCell& c)
{
    const u32* schemas = n.tables.schemas + c.a;
    switch (static_cast<NodeCellKind>(c.kind))
    {
    case NodeCellKind::Facts: break;
    case NodeCellKind::Actions: return schema_action_count(n, schemas, c.b - c.a, c.arity);
    case NodeCellKind::Rows:
    {
        const InputView& in = n.call.inputs[c.input];
        return in.kind == k_input_sequence ? sequence_window(in, n.g).used : input_items(in, n.g);
    }
    case NodeCellKind::ItemActions:
    {
        const BoundItems& items = bound_items(n.bound, n.call.inputs[c.input], c.input, n.g);
        u32 total = 0;
        for (u32 j = 0; items.schema && j < items.run.used; ++j)
            total += schema_in(schemas, c.b - c.a, items.schema[item_slot(items.run, j)]) ? 1u : 0u;
        return total;
    }
    }
    return 0;
}

/// The facts of the targets of a facts cell, whose facts without a slot are those of its nodes.
template<u32 Rows>
MYMYR_HD FactSet<Rows, k_max_node_parts> target_facts(const NodeCall& n, const NodeCell& c,
                                                      const FactSet<Rows, k_max_node_parts>& nodes)
{
    FactSet<Rows, k_max_node_parts> targets(n, n.tables.targets + c.first_target, c.targets);
    targets.fixed = nodes.fixed;
    return targets;
}

template<u32 Rows>
MYMYR_NOINLINE NodeCounts count_node_cell(const NodeCall& n, const NodeCell& c)
{
    NodeCounts out;
    if (c.kind != static_cast<u32>(NodeCellKind::Facts))
    {
        out.nodes = position_count(n, c);
        out.targets = c.targets != 0 ? out.nodes : 0u;
        return out;
    }
    const FactSet<Rows, k_max_node_parts> nodes(n, n.tables.parts + c.first_part, c.parts);
    const ItemRun run = fact_items(nodes);
    for (u32 j = 0; j < run.used; ++j)
        out.nodes += nodes.size(item_slot(run, j));
    if (c.targets == 0)
        return out;
    const FactSet<Rows, k_max_node_parts> targets = target_facts<Rows>(n, c, nodes);
    const ItemRun own = fact_items(targets);
    for (u32 j = 0; j < own.used; ++j)
        out.targets += targets.size(item_slot(own, j));
    return out;
}

/// Writes the nodes of a node cell from entity `first` on, unless its block is another's: their roles, their references
/// (the literal key, the row of a fact without a slot, the canonical successor index of an action, the row of an item)
/// and their entries of the set's `entity` array from `position` on. Writes its targets from `target_at` on.
template<class I, u32 Rows>
MYMYR_NOINLINE void fill_node_cell(const NodeCall& n, const NodeCell& c, u64 first, I* entity, u64 position,
                                   u64 target_at, const GraphOut<I>& out)
{
    const bool own = c.block == static_cast<u32>(NodeBlock::Own);
    const NodePart* parts = n.tables.parts + c.first_part;
    const NodePart* targets = n.tables.targets + c.first_target;
    u32 k = 0, t = 0;  // the nodes and the targets so far
    const auto node = [&](u32 part, u32 target, i32 ref)
    {
        const u64 id = first + k;
        if (own)
        {
            if (out.entity_role)
            {
                out.entity_role[id] = static_cast<u8>(parts[part].code);
                out.entity_ref[id] = static_cast<I>(ref);
            }
            entity[position + k] = static_cast<I>(id);
        }
        if (target < c.targets && out.target_entity)
        {
            out.target_entity[target_at + t] = static_cast<I>(id);
            out.target_group[target_at + t] = static_cast<u8>(targets[target].code);
            ++t;
        }
        ++k;
    };
    if (c.kind == static_cast<u32>(NodeCellKind::Facts))
    {
        const FactSet<Rows, k_max_node_parts> nodes(n, parts, c.parts);
        const MaskExpression& e = *nodes.expressions[0];
        const bool derived = (e.flags & k_mask_derived) != 0;
        // the literal that a key names: of the lowest goal level that the facts are in, or the atom
        u32 level = 0;
        bool negative = false;
        for (u32 q = 0; q < e.num_terms; ++q)
            if ((e.terms[q] & k_term_holds) != 0 && static_cast<MaskSource>(e.terms[q] & 7u) == MaskSource::Goal)
            {
                level = e.terms[q] >> k_term_index_shift;
                negative = (e.flags & k_mask_negative) != 0;
                break;
            }
        const u32 start = nodes.per_item ? sequence_window(n.call.inputs[e.input], n.g).start : 0u;
        // without targets the parts stand for them: `node` lists none
        const bool lists = c.targets != 0;
        FactSet<Rows, k_max_node_parts> listed(n, lists ? targets : parts, lists ? c.targets : 1u);
        listed.fixed = nodes.fixed;
        const ItemRun run = fact_items(nodes);
        for (u32 j = 0; j < run.used; ++j)
        {
            const u64 item = item_slot(run, j);
            nodes.each(item,
                       [&](bool fixed, u32 index, const i32* objects)
                       {
                           const i32 ref = nodes.per_item ? static_cast<i32>(start + j)
                                           : fixed        ? nodes.fixed.ref(index)
                                                          : literal_key(index, level, derived, negative);
                           const auto part_in = [&](const auto& set)
                           { return fixed ? set.fixed_part(objects) : set.slot_part(index, item); };
                           node(part_in(nodes), lists ? part_in(listed) : 0u, ref);
                       });
        }
        return;
    }
    const u32* schemas = n.tables.schemas + c.a;
    if (c.kind == static_cast<u32>(NodeCellKind::Actions))
    {
        const ActionRows& a = n.in.actions;
        if (a.count == 0)
            return;
        ActionRuns runs = schema_runs(n, schemas, c.b - c.a, c.arity);
        for (u32 row = 0; action_runs_next(runs, row);)
            node(0, 0, a.index ? a.index[row] : static_cast<i32>(row));
        return;
    }
    if (c.kind == static_cast<u32>(NodeCellKind::ItemActions))
    {
        const BoundItems& items = bound_items(n.bound, n.call.inputs[c.input], c.input, n.g);
        const u32 start = sequence_window(n.call.inputs[c.input], n.g).start;
        for (u32 j = 0; items.schema && j < items.run.used; ++j)
            if (schema_in(schemas, c.b - c.a, items.schema[item_slot(items.run, j)]))
                node(0, 0, static_cast<i32>(start + j));
        return;
    }
    const InputView& in = n.call.inputs[c.input];
    const u32 start = in.kind == k_input_sequence ? sequence_window(in, n.g).start : 0u;
    for (u32 j = 0, rows = position_count(n, c); j < rows; ++j)
        node(0, 0, static_cast<i32>(start + j));
}

/// The tuples of a general custom cell (k_cell_general) in the graph.
template<u32 Rows>
MYMYR_NOINLINE u32 count_general_cell(const NodeCall& n, const CustomCell& c)
{
    switch (static_cast<CustomOp>(c.op))
    {
    case CustomOp::Expression:
    {
        const FactSet<Rows, 1> facts(n, c.operand);
        const ItemRun run = fact_items(facts);
        u32 total = 0;
        for (u32 j = 0; j < run.used; ++j)
            total += facts.size(item_slot(run, j));
        return total;
    }
    case CustomOp::Actions:
        return schema_action_count(n, n.call.custom.schemas + c.a, c.b - c.a, c.operand);
    case CustomOp::ItemLiterals:
    case CustomOp::ItemActions:
        return item_cell_count(c, n.call.custom, bound_items(n.bound, n.call.inputs[c.operand], c.operand, n.g));
    default: return custom_cell_count(c, n.in, n.call.inputs, n.g);
    }
}

/// Calls begin(j, item) for each retained item j that the tuples of a general cell are read in (the graph itself: item
/// 0) and emit(t, j, fixed, index, objects) for each tuple t of it, in order. The objects are those of the fact, the
/// action or the row (null for the items and pairs of a sequence); `fixed` and `index` tell which fact it is.
template<u32 Rows, class Begin, class Emit>
MYMYR_HD void each_general_tuple(const NodeCall& n, const CustomCell& c, const Begin& begin, const Emit& emit)
{
    u32 t = 0;
    switch (static_cast<CustomOp>(c.op))
    {
    case CustomOp::Expression:
    {
        const FactSet<Rows, 1> facts(n, c.operand);
        const ItemRun run = fact_items(facts);
        for (u32 j = 0; j < run.used; ++j)
        {
            const u64 item = item_slot(run, j);
            begin(j, item);
            facts.each(item, [&](bool fixed, u32 index, const i32* objects) { emit(t++, j, fixed, index, objects); });
        }
        return;
    }
    case CustomOp::Actions:
    {
        const ActionRows& a = n.in.actions;
        if (a.count == 0)
            return;
        ActionRuns runs = schema_runs(n, n.call.custom.schemas + c.a, c.b - c.a, c.operand);
        for (u32 row = 0; action_runs_next(runs, row); ++t)
            emit(t, 0u, false, 0u, a.binding + static_cast<u64>(row) * a.label_width);
        return;
    }
    case CustomOp::ItemActions:
    case CustomOp::ItemLiterals:
        for_each_item_tuple(c, n.v, n.call.custom, bound_items(n.bound, n.call.inputs[c.operand], c.operand, n.g),
                            [&](u32 j, const i32* objects) { emit(t++, j, false, 0u, objects); });
        return;
    case CustomOp::Rows:
    {
        const InputView& in = n.call.inputs[c.operand];
        const u32 rows = input_items(in, n.g);
        const i32* objects = rows != 0 ? in.objects + n.g * in.extent * in.arity : nullptr;
        for (; t < rows; ++t)
            emit(t, t, false, 0u, objects + static_cast<u64>(t) * in.arity);
        return;
    }
    default:
    {
        const u32 items = custom_cell_count(c, n.in, n.call.inputs, n.g);
        for (; t < items; ++t)
            emit(t, t, false, 0u, nullptr);
    }
    }
}

/// Writes the tuples of general cell `c` with the slots `slots` to `dst`, one column after the other: the nodes of node
/// cell k start at entity node_first[k]. The lanes of `grp` take the columns of a graph's cells in turns, `column_at`
/// counting them.
template<class I, u32 Rows, class Group>
MYMYR_NOINLINE void fill_general_cell(const Group& grp, u32& column_at, const NodeCall& n, const CustomCell& c,
                                      const CustomSlot* slots, const ItemEntities& e, const u64* node_first, I* dst)
{
    const bool pairs = c.op == static_cast<u32>(CustomOp::Pairs);
    const u32 left = pairs ? c.a : 0u, right = pairs ? c.b : 0u, arity = c.arity;
    for (u32 s = 0; s < arity; ++s)
    {
        if (column_at++ % grp.size() != grp.lane())
            continue;
        const CustomSlot& slot = slots[s];
        const NodeCell* cell = slot.kind == k_slot_node ? n.tables.cells + slot.column : nullptr;
        if (cell && cell->kind == static_cast<u32>(NodeCellKind::Facts))
        {
            const u64 first = node_first[slot.column];
            NodeRank<Rows> rank(n, *cell);
            each_general_tuple<Rows>(n, c, [&](u32 j, u64 item) { rank.begin(j, item); },
                                     [&](u32 t, u32, bool fixed, u32 index, const i32* objects)
                                     {
                                         const u32 at = fixed ? rank.of_fixed(objects) : rank.of_slot(index, objects);
                                         dst[static_cast<u64>(t) * arity + s] = static_cast<I>(first + at);
                                     });
            continue;
        }
        // the entity of a tuple: `base`, plus the tuple's ordinal, the place of its item or one of its objects
        u64 base = 0;
        switch (slot.kind)
        {
        case k_slot_object: base = e.entity_base; break;
        case k_slot_entity: base = e.collection_base[slot.collection]; break;
        case k_slot_node:  // the items of the relation are those of the node cell, in one order
        case k_slot_row_node: base = node_first[slot.column]; break;
        case k_slot_predicate: base = e.predicate; break;
        case k_slot_auxiliary: base = e.auxiliary; break;
        default: break;
        }
        const u32 shift = slot.position == 1u ? left : slot.position == 2u ? right : 0u;
        const bool places = slot.kind == k_slot_entity || slot.kind == k_slot_row_node;
        each_general_tuple<Rows>(n, c, [](u32, u64) {},
                                 [&](u32 t, u32 j, bool, u32, const i32* objects)
                                 {
                                     const u64 at = slot.kind == k_slot_object ? static_cast<u64>(objects[slot.column])
                                                    : places                   ? u64{j} + shift
                                                    : cell                     ? u64{t}
                                                                               : u64{0};
                                     dst[static_cast<u64>(t) * arity + s] = static_cast<I>(base + at);
                                 });
    }
}
}  // namespace mymyr::encoding::detail
