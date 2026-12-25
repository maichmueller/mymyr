#pragma once
// What the expressions and node cells of a definition add to a graph's sizes at most (host only): the part of the
// bounds that capacity_bounds, the counters of a context and the device encoder's bounds share.

#include "mymyr/encoding/detail/lanes.hpp"
#include "mymyr/encoding/detail/relations.hpp"
#include "mymyr/encoding/schema.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <tuple>

namespace mymyr::encoding::detail
{
/// The items of input `in` that a graph uses at most: the retained ones, or the rows of a plain list. Of ragged rows
/// one graph can have all.
inline u64 used_items(const InputView& in)
{
    return in.kind == k_input_sequence ? std::min<u64>(in.extent, in.keep_last) : in.extent;
}

/// The facts of an expression in one graph of an instance at most, or in one item of its sequence: the slots of its
/// predicate, or the rows of a static one, and with the instance's goal (row_goals false) its literals of fixed truth.
inline u64 expression_bound(const InstanceView& v, const MaskExpression& e, bool row_goals)
{
    const u32* r = literal_columns(v, e.predicate);
    const bool derived = (e.flags & k_mask_derived) != 0;
    u64 out = 0;
    if (r[k_literal_predicate_kind] == k_literal_fluent_predicate && !derived)
        out = r[k_literal_fluent_end] - r[k_literal_fluent_begin];
    else if (r[k_literal_predicate_kind] == k_literal_derived_predicate && derived)
        out = r[k_literal_derived_end] - r[k_literal_derived_begin];
    for (u32 k = 0; k < e.num_terms; ++k)
    {
        const MaskSource source = static_cast<MaskSource>(e.terms[k] & 7u);
        if ((e.terms[k] & k_term_holds) == 0 || (source != MaskSource::Goal && source != MaskSource::Items))
            continue;
        if (source == MaskSource::Goal && (e.terms[k] >> k_term_index_shift) == 0 && !row_goals)
        {
            const RowInput row{nullptr, nullptr};
            u32 first = 0, last = 0;
            literal_run(goal_words(v, row).constants, 0, e.predicate, (e.flags & k_mask_negative) != 0, first, last);
            out += last - first;
        }
        return out;
    }
    if ((e.flags & k_mask_static) != 0 && r[k_literal_predicate_kind] == k_literal_static_predicate)
        out += r[k_literal_static_end] - r[k_literal_static_begin];
    return out;
}

/// The goal level whose literals an expression lists, and so the constant literals of a row that can be among them; -1
/// for an expression over atoms or items.
inline i32 literal_level(const MaskExpression& e)
{
    for (u32 k = 0; k < e.num_terms; ++k)
        if ((e.terms[k] & k_term_holds) != 0 && static_cast<MaskSource>(e.terms[k] & 7u) == MaskSource::Goal)
            return static_cast<i32>(e.terms[k] >> k_term_index_shift);
    return -1;
}

/// The nodes of a node cell in one graph of an instance at most. `actions(schemas, count)` gives the ground actions of
/// schemas, `inputs` the declared extents of the definition's inputs, and `expansion_rows` the rows whose states the
/// nodes of facts after actions are of.
inline u64 node_cell_bound(const CustomView& custom, const InstanceView& v, const NodeCell& c, const InputView* inputs,
                           bool row_goals, const std::function<u64(const u32*, u32)>& actions,
                           u64 expansion_rows = 1)
{
    const NodeTables tables = node_tables(custom);
    const u64 items = c.input == k_no_node_input  ? 1u
                      : c.input == k_action_input ? expansion_rows
                                                  : used_items(inputs[c.input]);
    switch (static_cast<NodeCellKind>(c.kind))
    {
    case NodeCellKind::Facts:
    {
        const u64 facts = expression_bound(v, tables.expressions[tables.parts[c.first_part].expression], row_goals);
        return facts != 0 && items > ~u64{0} / facts ? ~u64{0} : facts * items;
    }
    case NodeCellKind::Actions: return actions(tables.schemas + c.a, c.b - c.a);
    case NodeCellKind::Rows:
    case NodeCellKind::ItemActions: return items;
    }
    return 0;
}
}  // namespace mymyr::encoding::detail
