#pragma once

// The cells of a horizon batch. A horizon graph is a root state and the nodes below it, all of one instance; its
// relations hold facts of the nodes (anchored by a state entity), goal literals of the root, the satisfaction of the
// goal at the nodes, what a node adds to or deletes from its root, and the edges between the nodes. The cells of a
// horizon instance are `Cell`s (lanes.hpp) whose op is a horizon op: an op of at least k_horizon_op_base, which no
// flat code reads, built from
//   - a kind: what the tuples are (HorizonKind);
//   - a scope: the nodes whose tuples the cell lists (HorizonScope);
//   - lead: whether each tuple starts with the entity of its state node;
//   - minus: the deleting variant of a delta cell, the falsifying variant of an added-satisfaction cell;
//   - low: the flat op that says where the tuple's atoms come from: a CellOp for the cells of facts and delta, the goal
//     op (goal_op, lanes.hpp) for the cells of goal literals.
// Cell::a and b are the slot range (or static rows) as in the flat cells, c the table predicate of a goal cell.
//
// The per-graph rules are written once for the host and for device kernels, like those of lanes.hpp, and this header is
// part of the same device-code subset: a graph is a HorizonGraph (POD views of the nodes, the edges and the graph's
// instance), its cells are counted by horizon_cell_count and filled by fill_horizon_cell, its entities laid out by
// horizon_entities and written by fill_horizon_entities, and positions come from the counts, exactly as for the flat
// cells. The one thing a graph needs between its count and its fill is the canonical form of its edges
// (canonical_horizon_edges): the action tuples are unique per (destination, action relation, objects) and ordered by
// them, the `_parent_` tuples unique per (source, destination) and ordered by them, whatever the order and multiplicity
// of the edges given. Edges that come ordered by (destination, schema, objects), as the horizon builder writes them,
// are canonicalized in one pass each; any other order is sorted (the action edges are grouped by destination by a
// counting pass and only the edges of one group are sorted; the parent pairs are bucketed by source after a counting
// pass by destination), so the cost is linear in the edges for graphs of a bounded degree either way. The canonical
// lists are written into `HorizonGraph::order`, a scratch of the caller's of `horizon_order_words(nodes, edges)` words
// per graph that must survive from the count to the fill.
//
// Goal nodes. The literals of the goal and of the subgoal levels can have nodes, one for the whole graph whichever state
// nodes list them. The node cells that follow a list's cells (node_cells, lanes.hpp) are those of the flat encoding,
// read at the root: a part of the goals is the one at the root. The functions with the template argument `Nodes` write
// and count them; without it their code is left out. A tuple of a goal cell that carries nodes (horizon_carries_node)
// is [state]? + [literal] + [predicate]? + objects.
//
// The relations `_sibling_` and `_cousin_` are read from the same canonical parent edges (the ones the root policy keeps,
// without the self-loops): a graph's kinship (horizon_kin_prepare, horizon_kin_fill_far) is built into
// `HorizonGraph::kin`, a scratch of `kin_words(nodes, edges)` words, and, for cousins, `HorizonGraph::far`, a
// scratch of as many words as horizon_kin_prepare returns; both must survive from the count to the fill like `order`.

#include "mymyr/encoding/detail/kin.hpp"
#include "mymyr/encoding/detail/lanes.hpp"

namespace mymyr::encoding::detail
{
/// The role of a state entity and the group of the targets that are state entities (EntityRole::State and
/// TargetGroup::State in schema.hpp).
inline constexpr u8 k_role_state = 7;
inline constexpr u8 k_target_group_state = 4;

/// A graph whose edges are not valid: an endpoint outside the graph's nodes, a schema outside the table's, an object
/// outside the instance's.
inline constexpr u32 k_graph_bad_edge = 128u;

/// What the tuples of a horizon cell are.
enum class HorizonKind : u32
{
    Facts = 1,   // the atoms of a predicate at the nodes of the scope (low: Fluent, Derived or Static)
    Delta = 2,   // the atoms a node adds (deletes with `minus`) relative to the root (low: Fluent or Derived)
    Goal = 3,    // the plain goal literals of the root (low: a goal op of mode Plain)
    Sat = 4,     // the goal literals that hold / do not hold at the nodes of the scope (low: goal op, Satisfied / Unsatisfied)
    Added = 5,   // the goal literals a node newly satisfies (falsifies with `minus`): the literals whose atom the node adds or
                 // deletes (low: a goal op of mode Plain)
    Action = 6,  // one tuple per edge whose schema belongs to the relation: (destination, objects)
    Parent = 7,  // one tuple per edge: (source, destination)
    Sibling = 8, // the pairs of nodes that share a parent, both orders, ascending (kin_row)
    Cousin = 9,  // the pairs of nodes whose parents are siblings, both orders, ascending (kin_row)
};

/// Which nodes of a graph a cell lists: the root alone, the nodes below it, or all of them.
enum class HorizonScope : u32
{
    Root = 0,
    Nodes = 1,
    All = 2,
};

inline constexpr u32 k_horizon_op_base = 1u << 8;
static_assert(goal_op(true, true, GoalMode::Unsatisfied, k_max_subgoal_levels) < k_horizon_op_base);

MYMYR_HD constexpr u32 horizon_op(HorizonKind kind, HorizonScope scope, bool lead, bool minus, u32 low)
{
    return (static_cast<u32>(kind) << 8) | (static_cast<u32>(scope) << 12) | (lead ? 1u << 14 : 0u) |
           (minus ? 1u << 15 : 0u) | low;
}
/// Horizon ops have a HorizonKind, which begins with 1; the class bits of a goal op are above the ones that hold it.
MYMYR_HD constexpr bool is_horizon_op(u32 op) { return ((op >> 8) & 15u) != 0; }
MYMYR_HD constexpr HorizonKind horizon_kind(u32 op) { return static_cast<HorizonKind>((op >> 8) & 15u); }
MYMYR_HD constexpr HorizonScope horizon_scope(u32 op) { return static_cast<HorizonScope>((op >> 12) & 3u); }
MYMYR_HD constexpr bool horizon_lead(u32 op) { return ((op >> 14) & 1u) != 0; }
MYMYR_HD constexpr bool horizon_minus(u32 op) { return ((op >> 15) & 1u) != 0; }
MYMYR_HD constexpr u32 horizon_low(u32 op) { return op & 255u; }

/// Whether `c` is a goal cell whose tuples have the node of their literal before the objects (Cell::node: 1 + the index
/// of the node cell among those of its list).
MYMYR_HD constexpr bool horizon_carries_node(const Cell& c)
{
    const HorizonKind kind = horizon_kind(c.op);
    return c.node != 0 && (kind == HorizonKind::Goal || kind == HorizonKind::Sat || kind == HorizonKind::Added);
}

/// Everything the cells of one horizon graph read. `order` is the graph's scratch for the canonical edge lists (null for
/// a graph without edges); it is written by canonical_horizon_edges.
struct HorizonGraph
{
    const InstanceView* v;
    GoalWords goal;
    RowInput row;  // the graph's goal and subgoal layers; atoms and derived of a node are given by horizon_node_input
    const u64* nodes;
    u64 node_stride;
    const u64* derived;  // the first node's derived words (null: not read)
    u64 derived_stride;
    u32 count;  // the nodes
    u32 edges;
    const i32* src;
    const i32* dst;
    const i32* schema;
    const i32* binding;
    u32 label_width;
    const i32* schema_relation;  // [schemas] the relation of each action schema (-1: none)
    u32* order;                  // horizon_order_words(count, edges) words
    u32* kin;                    // kin_words(count, edges) words (null without sibling or cousin relations)
    u32* far;                    // the far lists of the cousins (null: gather cousin rows on demand)
    bool use_actions;            // the schema has action relations: the edges' schemas and bindings are read
    bool one_schema_per_relation;  // no two schemas share an action relation
    bool use_parents;            // the canonical parent edges are needed: the schema has a parent, sibling or cousin relation
    bool use_cousins;            // the schema has the cousin relation
    bool exclude;                // the root has no entity
    bool root_target;            // the root is a target
    bool state_targets;          // the state nodes are targets
    const i32* parent_edges = nullptr;  // optional canonical pairs, graph-local edge indices
    u32 parent_pairs = 0;
};

/// The words of the scratch `HorizonGraph::order` of a graph with `nodes` nodes and `edges` edges: the number of action
/// edges and of parent pairs, the action edges, the destinations of the parent pairs, the offsets and fill counts of
/// the parent lists of the nodes, and the scratch of the sorts (a count per node and a list of the edges).
inline constexpr u64 k_order_words_per_graph = 3, k_order_words_per_edge = 3, k_order_words_per_node = 3;
MYMYR_HD constexpr u64 horizon_order_words(u32 nodes, u32 edges)
{
    return k_order_words_per_graph + k_order_words_per_edge * u64{edges} + k_order_words_per_node * u64{nodes};
}

MYMYR_HD const u64* horizon_atoms(const HorizonGraph& h, u32 node) { return h.nodes + u64{node} * h.node_stride; }
MYMYR_HD const u64* horizon_derived(const HorizonGraph& h, u32 node)
{
    return h.derived ? h.derived + u64{node} * h.derived_stride : nullptr;
}

/// The row of the node as the flat lanes read a state: the graph's goals with the node's atoms and derived words.
MYMYR_HD RowInput horizon_node_input(const HorizonGraph& h, u32 node)
{
    RowInput row = h.row;
    row.atoms = horizon_atoms(h, node);
    row.derived = horizon_derived(h, node);
    return row;
}

/// The node cells of the list `list` of a horizon graph (cell_list with the graph's goal and constant literals).
MYMYR_HD CellList horizon_node_cells(const InstanceView& v, const HorizonGraph& h, const CellList& list)
{
    return CellList{list.cells + list.count,
                    node_cells(v, h.row.goal_pos != nullptr, true, false, false, has_row_constants<true>(h.row)).count};
}

/// The nodes [first, last) a cell lists.
struct HorizonNodes
{
    u32 first, last;
};

MYMYR_HD HorizonNodes horizon_nodes(const Cell& c, u32 count)
{
    switch (horizon_scope(c.op))
    {
        case HorizonScope::Root: return {0, 1};
        case HorizonScope::Nodes: return {1, count};
        default: return {0, count};
    }
}

/// Whether a cell's tuples of a nullary predicate are over the auxiliary entity: the cell is of a nullary predicate and
/// the context gives nullary tuples the auxiliary slot.
MYMYR_HD bool horizon_over_auxiliary(const InstanceView& v, const Cell& c)
{
    const HorizonKind kind = horizon_kind(c.op);
    return v.nullary_auxiliary && c.logical_arity == 0 && kind != HorizonKind::Action && kind != HorizonKind::Parent &&
           kind != HorizonKind::Sibling && kind != HorizonKind::Cousin;
}

/// The state entities of a graph of `nodes` nodes, and its candidates.
MYMYR_HD u32 horizon_states(u32 nodes, bool exclude) { return nodes - (exclude ? 1u : 0u); }
MYMYR_HD u32 horizon_targets(u32 nodes, bool root_target) { return nodes - (root_target ? 0u : 1u); }

// ---------------------------------------------------------------------------------------------------------------------
// The edges. The action tuples of a graph are the distinct (destination, relation, objects) of its edges, the parent
// tuples the distinct (source, destination); under the root policy `exclude` the root has no entity, so an edge into the
// root has no action tuple and an edge that touches it no parent tuple.

MYMYR_HD i32 horizon_edge_relation(const HorizonGraph& h, u32 e) { return h.schema_relation[h.schema[e]]; }

/// Whether edge a's action tuple is strictly before edge b's: ordered by destination, relation, then objects.
struct HorizonActionBefore
{
    const HorizonGraph* h;
    MYMYR_HD bool operator()(u32 a, u32 b) const
    {
        if (h->dst[a] != h->dst[b])
            return h->dst[a] < h->dst[b];
        const i32 ra = horizon_edge_relation(*h, a), rb = horizon_edge_relation(*h, b);
        if (ra != rb)
            return ra < rb;
        return tuple_before(h->binding + u64{a} * h->label_width, h->binding + u64{b} * h->label_width,
                            h->v->schema_arity[h->schema[a]]);
    }
};

/// The edges `kept` accepts, sorted by `before` without repeats, written to `out`; returns their number. `kept.key` is the
/// leading part of `before` (a node below `nodes`): the edges are grouped by it first, in place if they come grouped
/// already (as the horizon builder writes the action edges) and otherwise by a stable counting pass over `counts[nodes]`,
/// and then every group is sorted on its own.
template<class Edges, class Before>
MYMYR_HD u32 horizon_canonical_list(u32* out, u32 edges, u32 nodes, u32* counts, const Edges& kept, const Before& before)
{
    bool grouped = true;
    u32 last = 0;
    for (u32 e = 0; e < edges && grouped; ++e)
        if (kept(e))
        {
            const u32 k = kept.key(e);
            grouped = k >= last;
            last = k;
        }
    u32 n = 0;
    if (grouped)
    {
        for (u32 e = 0; e < edges; ++e)
            if (kept(e))
                out[n++] = e;
    }
    else
    {
        for (u32 k = 0; k < nodes; ++k)
            counts[k] = 0;
        for (u32 e = 0; e < edges; ++e)
            if (kept(e))
                ++counts[kept.key(e)];
        for (u32 k = 0; k < nodes; ++k)
        {
            const u32 c = counts[k];
            counts[k] = n;
            n += c;
        }
        for (u32 e = 0; e < edges; ++e)
            if (kept(e))
                out[counts[kept.key(e)]++] = e;
    }
    u32 w = 0;
    for (u32 i = 0; i < n;)
    {
        const u32 k = kept.key(out[i]);
        u32 j = i + 1u;
        while (j < n && kept.key(out[j]) == k)
            ++j;
        const u32 m = sort_unique(out + i, j - i, before);
        if (w != i)
            for (u32 t = 0; t < m; ++t)
                out[w + t] = out[i + t];
        w += m;
        i = j;
    }
    return w;
}

/// The edges whose action tuples exist: under `exclude` those into the root do not, and they are grouped by destination.
struct HorizonActionEdges
{
    const HorizonGraph* h;
    MYMYR_HD bool operator()(u32 e) const { return !(h->exclude && h->dst[e] == 0); }
    MYMYR_HD u32 key(u32 e) const { return static_cast<u32>(h->dst[e]); }
};

/// The parent pairs of a graph, the distinct (source, destination) of its edges: for each source, in `dst` from
/// `begin[source]` on, its `fill[source]` destinations in ascending order. The pairs in the order of their sources are
/// the canonical parent tuples.
struct HorizonParents
{
    const u32* dst;
    const u32* begin;
    const u32* fill;
};

MYMYR_HD HorizonParents horizon_parents(const HorizonGraph& h)
{
    const u32* dst = h.order + 2u + h.edges;
    return {dst, dst + h.edges, dst + h.edges + (h.count + 1u)};
}

/// Visits canonical parent pairs in source/destination order, with the root policy applied.
template<class Sink>
MYMYR_HD void horizon_each_parent(const HorizonGraph& h, const Sink& sink)
{
    if (h.parent_edges)
    {
        for (u32 i = 0; i < h.parent_pairs; ++i)
        {
            const u32 e = static_cast<u32>(h.parent_edges[i]);
            if (!h.exclude || (h.src[e] != 0 && h.dst[e] != 0))
                sink(static_cast<u32>(h.src[e]), static_cast<u32>(h.dst[e]));
        }
    }
    else if (h.order)
    {
        const HorizonParents pairs = horizon_parents(h);
        for (u32 src = 0; src < h.count; ++src)
            for (u32 i = 0; i < pairs.fill[src]; ++i)
                sink(src, pairs.dst[pairs.begin[src] + i]);
    }
}

/// The parent pairs of the graph, written into its order scratch (horizon_parents); returns their number. Under `exclude`
/// the edges that touch the root are left out. The edges are taken in the order of their destinations, so that the
/// destinations of one source come out ascending and a repeated pair is the last one of its source: an edge list that is
/// ordered by destination (as the horizon builder writes it) is read as it is, any other is first ordered by destination
/// by a stable counting pass over `counts[nodes]` and `tmp[edges]`. The cost is linear in the edges and nodes.
MYMYR_HD u32 horizon_canonical_parents(const HorizonGraph& h, u32* counts, u32* tmp)
{
    const u32 nodes = h.count;
    u32* dst_of = h.order + 2u + h.edges;
    u32* begin = dst_of + h.edges;
    u32* fill = begin + (nodes + 1u);
    const auto kept = [&](u32 e) { return !(h.exclude && (h.src[e] == 0 || h.dst[e] == 0)); };
    for (u32 k = 0; k < nodes; ++k)
        fill[k] = 0;
    bool by_destination = true;
    i32 last = 0;
    for (u32 e = 0; e < h.edges; ++e)
        if (kept(e))
        {
            by_destination = by_destination && h.dst[e] >= last;
            last = h.dst[e];
            ++fill[h.src[e]];
        }
    u32 count = 0;
    const u32* order = nullptr;  // the kept edges by destination (null: the edges themselves)
    u32 listed = 0;
    if (!by_destination)
    {
        for (u32 k = 0; k < nodes; ++k)
            counts[k] = 0;
        for (u32 e = 0; e < h.edges; ++e)
            if (kept(e))
                ++counts[h.dst[e]];
        u32 at = 0;
        for (u32 k = 0; k < nodes; ++k)
        {
            const u32 c = counts[k];
            counts[k] = at;
            at += c;
        }
        for (u32 e = 0; e < h.edges; ++e)
            if (kept(e))
                tmp[counts[h.dst[e]]++] = e;
        order = tmp;
        listed = at;
    }
    u32 at = 0;
    for (u32 k = 0; k < nodes; ++k)
    {
        begin[k] = at;
        at += fill[k];
        fill[k] = 0;
    }
    begin[nodes] = at;
    // a repeated pair is written over the slot after its source's last one and not counted (without a branch: whether an
    // edge repeats its predecessor is data dependent)
    const auto add = [&](u32 e)
    {
        const u32 src = static_cast<u32>(h.src[e]), dst = static_cast<u32>(h.dst[e]);
        const u32 f = fill[src];
        u32* slot = dst_of + begin[src] + f;
        const u32 again = static_cast<u32>(f != 0 && slot[-1] == dst);
        *slot = dst;
        fill[src] = f + 1u - again;
        count += 1u - again;
    };
    if (order)
        for (u32 i = 0; i < listed; ++i)
            add(order[i]);
    else
        for (u32 e = 0; e < h.edges; ++e)
            if (kept(e))
                add(e);
    return count;
}

/// The action edges of the graph in the canonical order of each action relation (ascending destination, then objects,
/// without repeats), written to `out`; returns their number. Edges that come ordered by (destination, schema, objects)
/// are taken in one pass, repeated tuples dropped: with one schema per action relation the edges of each relation are
/// then in the canonical order. Any other order is sorted by horizon_canonical_list.
MYMYR_HD u32 horizon_canonical_actions(const HorizonGraph& h, u32* out, u32* counts)
{
    if (h.one_schema_per_relation)
    {
        u32 n = 0;
        u32 last = 0;
        bool ordered = true;
        for (u32 e = 0; e < h.edges && ordered; ++e)
        {
            const i32 dst = h.dst[e];
            if (h.exclude && dst == 0)
                continue;
            if (n != 0)
            {
                const i32 last_dst = h.dst[last];
                if (dst != last_dst)
                    ordered = dst > last_dst;
                else
                {
                    const i32 schema = h.schema[e], last_schema = h.schema[last];
                    if (schema != last_schema)
                        ordered = schema > last_schema;
                    else
                    {
                        const i32* a = h.binding + u64{last} * h.label_width;
                        const i32* b = h.binding + u64{e} * h.label_width;
                        const u32 arity = h.v->schema_arity[schema];
                        if (!tuple_before(a, b, arity))
                        {
                            ordered = !tuple_before(b, a, arity);  // equal: the same tuple again
                            continue;
                        }
                    }
                }
            }
            out[n++] = e;
            last = e;
        }
        if (ordered)
            return n;
    }
    return horizon_canonical_list(out, h.edges, h.count, counts, HorizonActionEdges{&h}, HorizonActionBefore{&h});
}

/// The action edges (`order[2, 2 + order[0])`) and the parent pairs (horizon_parents, `order[1]` of them) of the graph,
/// canonical: the action edges of each relation strictly ascending in their action tuples, the pairs strictly ascending.
/// The edges' ends, schemas and bindings must be valid.
MYMYR_HD void canonical_horizon_edges(const HorizonGraph& h)
{
    if (!h.order)
        return;
    h.order[0] = h.order[1] = 0;
    u32* actions = h.order + 2;
    u32* counts = actions + 2u * u64{h.edges} + (2u * u64{h.count} + 1u);
    if (h.use_actions)
        h.order[0] = horizon_canonical_actions(h, actions, counts);
    if (h.use_parents)
    {
        if (h.parent_edges)
        {
            if (!h.exclude)
                h.order[1] = h.parent_pairs;
            else
            {
                for (u32 i = 0; i < h.parent_pairs; ++i)
                {
                    const u32 e = static_cast<u32>(h.parent_edges[i]);
                    h.order[1] += static_cast<u32>(h.src[e] != 0 && h.dst[e] != 0);
                }
            }
        }
        else
            h.order[1] = horizon_canonical_parents(h, counts, counts + h.count);
    }
}

/// The tuples of the action cell of `relation` in the graph.
MYMYR_HD u32 horizon_action_count(const HorizonGraph& h, u32 relation)
{
    u32 n = 0;
    if (h.order)
    {
        const u32* actions = h.order + 2;
        for (u32 i = 0; i < h.order[0]; ++i)
            n += static_cast<u32>(horizon_edge_relation(h, actions[i])) == relation ? 1u : 0u;
    }
    return n;
}

// ---------------------------------------------------------------------------------------------------------------------
// The kinship (kin.hpp) of the state nodes by the canonical parent edges of the graph: under the root policy `exclude`
// the root has no such edge, so it is nobody's parent and nobody's child.

MYMYR_HD KinView horizon_kin_view(const HorizonGraph& h) { return kin_view(h.kin, h.count, h.edges, h.far); }

/// kin_prepare over the canonical parent edges (canonical_horizon_edges must have run), with the far lists for a cousin
/// relation; HorizonGraph::far holds them.
MYMYR_HD u64 horizon_kin_prepare(const HorizonGraph& h)
{
    return kin_prepare(horizon_kin_view(h), [&](const auto& sink) { horizon_each_parent(h, sink); }, h.use_cousins);
}

// ---------------------------------------------------------------------------------------------------------------------
// The slot based cells.

/// Word `w` of the slots [lo, hi) of the word `x` (the word of index w), the others cleared.
MYMYR_HD u64 horizon_clip_word(u64 x, u32 w, u32 lo, u32 hi)
{
    if (w == (lo >> 6))
        x &= ~u64{0} << (lo & 63u);
    if (w == ((hi - 1u) >> 6))
        x &= ~u64{0} >> (63u - ((hi - 1u) & 63u));
    return x;
}

/// Word `w` of the goal tuples a goal cell takes from its slot range at a node: the cell's mask word (positive or
/// negative literals, fluent or derived), for the satisfied and unsatisfied variants masked by the node's state word: a
/// positive literal holds iff its bit is set, a negative one iff it is clear. A cell of a subgoal level (1 to 3) takes
/// the mask of the row's layer of that level (none: no tuples). The placement policy filters each level, the goal
/// included, against the other listing levels. The row is the graph's goals and layers with the node's atoms and
/// derived words; unlike the flat graphs, whose satisfaction masks of the levels are worked out once for their one state, every node has its own.
MYMYR_HD u64 horizon_goal_word(const Cell& c, const GoalWords& g, const RowInput& in, u32 w,
                               RepeatedLiterals policy)
{
    const bool derived = goal_op_derived(c.op);
    const bool negative = goal_op_negative(c.op);
    const GoalMode mode = goal_op_mode(c.op);
    const u32 level = goal_op_level(c.op);
    const u64* mask = derived ? (negative ? g.derived_neg : g.derived_pos) : (negative ? g.neg : g.pos);
    const MaskLayers layers = in.layers ? in.layers->subgoals : MaskLayers{};
    if (level > layers.layers)
        return 0;
    const u64* base = derived ? (negative ? layers.derived_neg : layers.derived_pos) : (negative ? layers.neg : layers.pos);
    const u32 stride = derived ? layers.derived_words : layers.words;
    const u64 m = horizon_clip_word(placed_level_word(policy, base, stride, level_count(layers), level, mask, w),
                                    w, c.a, c.b);
    if (mode == GoalMode::Plain || mode == GoalMode::PlainNode)
        return m;
    const u64* x = derived ? in.derived : in.atoms;
    const u64 xw = x ? x[w] : u64{0};
    const bool wants_set = (mode == GoalMode::Satisfied) != negative;
    return m & (wants_set ? xw : ~xw);
}

/// The slot literals of a node cell at the root, for GoalNodeWalk.
struct HorizonGoalWords
{
    const HorizonGraph* h;
    const Cell* cell;
    RowInput row;  // the root
    bool mask;     // the cell has slots
    u32 first_word, last_word;

    MYMYR_HD HorizonGoalWords(const HorizonGraph& graph, const Cell& c)
        : h(&graph), cell(&c), row(horizon_node_input(graph, 0)), mask(c.a < c.b), first_word(c.a >> 6),
          last_word(mask ? (c.b - 1u) >> 6 : 0u)
    {
    }
    MYMYR_HD u64 word(u32 w) const { return horizon_goal_word(*cell, h->goal, row, w, h->v->repeated_literals); }
};

/// The literals of a node cell at the root.
MYMYR_HD u32 horizon_literals(const InstanceView& v, const HorizonGraph& h, const Cell& c)
{
    const HorizonGoalWords words(h, c);
    u32 n = constant_count<true, true>(v, c, h.goal, words.row);
    if (words.mask)
        for (u32 w = words.first_word; w <= words.last_word; ++w)
            n += popcount64(words.word(w));
    return n;
}

/// Word `w` of the slots of cell `c` that are tuples at `node` (the cell is slot based: not static facts, not an edge
/// cell).
MYMYR_HD u64 horizon_cell_word(const Cell& c, const HorizonGraph& h, u32 node, u32 w)
{
    const u32 low = horizon_low(c.op);
    switch (horizon_kind(c.op))
    {
        case HorizonKind::Facts:
        {
            const u64* x = low == static_cast<u32>(CellOp::Derived) ? horizon_derived(h, node) : horizon_atoms(h, node);
            return x ? range_word(x, w, c.a, c.b) : 0;
        }
        case HorizonKind::Delta:
        {
            const bool derived = low == static_cast<u32>(CellOp::Derived);
            const u64* x = derived ? horizon_derived(h, node) : horizon_atoms(h, node);
            const u64* root = derived ? horizon_derived(h, 0) : horizon_atoms(h, 0);
            if (!x || !root)
                return 0;
            return horizon_clip_word(horizon_minus(c.op) ? root[w] & ~x[w] : x[w] & ~root[w], w, c.a, c.b);
        }
        case HorizonKind::Goal:
        case HorizonKind::Sat:
        {
            Cell flat = c;
            flat.op = low;
            return horizon_goal_word(flat, h.goal, horizon_node_input(h, node), w, h.v->repeated_literals);
        }
        case HorizonKind::Added:
        {
            const bool derived = goal_op_derived(low);
            const u64* x = derived ? horizon_derived(h, node) : horizon_atoms(h, node);
            const u64* root = derived ? horizon_derived(h, 0) : horizon_atoms(h, 0);
            if (!x || !root)
                return 0;
            // a positive literal is newly satisfied by an atom the node adds and newly falsified by one it deletes; a
            // negative literal the other way round. The atoms the node changes come first: most nodes change few.
            const bool added = horizon_minus(c.op) == goal_op_negative(low);
            const u64 changed = horizon_clip_word(added ? x[w] & ~root[w] : root[w] & ~x[w], w, c.a, c.b);
            if (!changed)
                return 0;
            Cell flat = c;
            flat.op = low;
            return changed & horizon_goal_word(flat, h.goal, h.row, w, h.v->repeated_literals);
        }
        default: return 0;
    }
}

/// Whether the cell has no tuple at any node: an added-satisfaction cell whose slots hold no literal of the goal.
MYMYR_HD bool horizon_cell_empty(const Cell& c, const HorizonGraph& h)
{
    if (horizon_kind(c.op) != HorizonKind::Added)
        return false;
    Cell flat = c;
    flat.op = horizon_low(c.op);
    for (u32 w = c.a >> 6; c.a < c.b && w <= ((c.b - 1u) >> 6); ++w)
        if (horizon_goal_word(flat, h.goal, h.row, w, h.v->repeated_literals) != 0)
            return false;
    return true;
}

/// The tuples of cell `c` in the graph.
MYMYR_HD u32 horizon_cell_count(const Cell& c, const HorizonGraph& h)
{
    const HorizonKind kind = horizon_kind(c.op);
    if (kind == HorizonKind::Action)
        return horizon_action_count(h, c.relation);
    if (kind == HorizonKind::Parent)
        return h.order ? h.order[1] : 0u;
    if (kind == HorizonKind::Sibling || kind == HorizonKind::Cousin)
        return h.kin ? kin_count(horizon_kin_view(h), kind == HorizonKind::Cousin) : 0u;
    const HorizonNodes nodes = horizon_nodes(c, h.count);
    if (kind == HorizonKind::Facts && horizon_low(c.op) == static_cast<u32>(CellOp::Static))
        return (nodes.last - nodes.first) * (c.b - c.a);
    if (horizon_cell_empty(c, h))
        return 0;
    // the constant literals are the same at every node: their truth is fixed
    u32 constants = 0;
    if (kind == HorizonKind::Goal || kind == HorizonKind::Sat)
    {
        Cell flat = c;
        flat.op = horizon_low(c.op);
        constants = constant_count<true>(*h.v, flat, h.goal, h.row);
    }
    u32 n = 0;
    for (u32 node = nodes.first; node < nodes.last; ++node)
    {
        n += constants;
        if (c.a < c.b)
            for (u32 w = c.a >> 6; w <= ((c.b - 1u) >> 6); ++w)
                n += popcount64(horizon_cell_word(c, h, node, w));
    }
    return n;
}

/// The numbers of the literals of a node cell among its nodes, for the tuples of a goal cell that carries them. Slots
/// are asked for in ascending order.
struct HorizonNodeRanks
{
    const HorizonGraph& h;
    Cell cell;     // the node cell
    RowInput row;  // the root
    ConstantRange constants;
    u32 word = 0;
    u32 before = 0;     // the nodes over the slots of the words before `word`
    u64 bits = 0;       // those of `word`
    u32 constant = 0;   // the next constant literal of the cell, and the nodes among those before it
    u32 constant_nodes = 0;

    MYMYR_HD HorizonNodeRanks(const HorizonGraph& graph, const Cell& nodes)
        : h(graph), cell(nodes), row(horizon_node_input(graph, 0)),
          constants(constant_range<true, true>(nodes, graph.goal, row)), word(nodes.a >> 6), constant(constants.first)
    {
        if (cell.a < cell.b)
            bits = node_word(word);
    }

    MYMYR_HD u64 node_word(u32 w) const { return horizon_goal_word(cell, h.goal, row, w, h.v->repeated_literals); }
    MYMYR_HD const i32* objects(u32 slot) const
    {
        return (goal_op_derived(cell.op) ? h.v->derived_args : h.v->slot_args) + u64{slot} * h.v->max_arity;
    }

    /// The constant literals with nodes that come before the literal with these objects.
    MYMYR_HD u32 constants_before(const i32* row_objects)
    {
        for (; constant < constants.last; ++constant)
        {
            const i32* own = constants.rows.row(constant);
            if (!tuple_before(own + k_constant_objects, row_objects, cell.logical_arity))
                break;
            constant_nodes += constant_listed<true>(*h.v, cell, h.goal, row, own) ? 1u : 0u;
        }
        return constant_nodes;
    }

    MYMYR_HD u32 of_slot(u32 slot, const i32* row_objects)
    {
        for (; word < (slot >> 6); bits = node_word(++word))
            before += popcount64(bits);
        const u32 own = before + popcount64(bits & ((u64{1} << (slot & 63u)) - 1u));
        return constants.first == constants.last ? own : own + constants_before(row_objects);
    }

    /// The number of the constant literal with these objects.
    MYMYR_HD u32 of_constant(const i32* row_objects)
    {
        u32 lo = cell.a, hi = cell.b;
        while (lo < hi)
        {
            const u32 mid = lo + (hi - lo) / 2u;
            if (tuple_before(objects(mid), row_objects, cell.logical_arity))
                lo = mid + 1u;
            else
                hi = mid;
        }
        u32 n = constants_before(row_objects);
        for (u32 w = cell.a >> 6; cell.a < lo && w <= ((lo - 1u) >> 6); ++w)
            n += popcount64(horizon_clip_word(node_word(w), w, cell.a, lo));
        return n;
    }
};

/// Calls out.put(node, objects) for the tuples of a slot based cell at `node`, in the order of the cell: the cell's
/// slots in ascending order, with the constant literals the cell lists merged in. With `Nodes` the cell carries the
/// nodes of node cell `nodes`: out.put(node, objects, number of the literal among them).
template<bool Nodes = false, class Out>
MYMYR_HD void horizon_emit_node(const Cell& c, const HorizonGraph& h, u32 node, Out& out, const Cell* nodes = nullptr)
{
    const InstanceView& v = *h.v;
    const HorizonKind kind = horizon_kind(c.op);
    const u32 low = horizon_low(c.op);
    const bool derived = (kind == HorizonKind::Facts || kind == HorizonKind::Delta)
                             ? low == static_cast<u32>(CellOp::Derived)
                             : goal_op_derived(low);
    const i32* rows = derived ? v.derived_args : v.slot_args;
    const u32 stride = v.max_arity;
    Cell flat = c;
    flat.op = low;
    ConstantRange r{};
    if (kind == HorizonKind::Goal || kind == HorizonKind::Sat)
        r = constant_range<true>(flat, h.goal, h.row);
    const ConstantRows& constants = r.rows;
    u32 k = r.first;
    const u32 end = r.last;
    const bool check = !r.listed || placement_applies<true>(v, h.row);
    // the next constant literal the cell lists (k == end: none is left)
    auto next_constant = [&]
    {
        if (check)
            while (k < end && !range_listed<true>(v, flat, h.goal, h.row, r, k))
                ++k;
    };
    next_constant();
    const auto emit = [&](auto& ranks)
    {
        const auto put_constant = [&]
        {
            const i32* objects = constants.row(k++) + k_constant_objects;
            if constexpr (Nodes)
                out.put(node, objects, ranks.of_constant(objects));
            else
                out.put(node, objects);
        };
        if (c.a < c.b)
            for (u32 w = c.a >> 6; w <= ((c.b - 1u) >> 6); ++w)
            {
                u64 bits = horizon_cell_word(c, h, node, w);
                while (bits)
                {
                    const u32 slot = w * 64u + lowest_bit64(bits);
                    bits &= bits - 1;
                    const i32* objects = rows + u64{slot} * stride;
                    while (k < end && tuple_before(constants.row(k) + k_constant_objects, objects, c.logical_arity))
                    {
                        put_constant();
                        next_constant();
                    }
                    if constexpr (Nodes)
                        out.put(node, objects, ranks.of_slot(slot, objects));
                    else
                        out.put(node, objects);
                }
            }
        while (k < end)
        {
            put_constant();
            next_constant();
        }
    };
    if constexpr (Nodes)
    {
        HorizonNodeRanks ranks(h, *nodes);
        emit(ranks);
    }
    else
    {
        u32 none = 0;
        emit(none);
    }
}

/// Calls out.put(node, objects) / out.put_pair(src, dst) for the tuples of cell `c`, in order (`Nodes`: a goal cell that
/// carries the nodes of `nodes`, see horizon_emit_node).
template<bool Nodes = false, class Out>
MYMYR_HD void horizon_emit_cell(const Cell& c, const HorizonGraph& h, Out& out, const Cell* literals = nullptr)
{
    if constexpr (Nodes)
    {
        const HorizonNodes states = horizon_nodes(c, h.count);
        if (!horizon_cell_empty(c, h))
            for (u32 node = states.first; node < states.last; ++node)
                horizon_emit_node<true>(c, h, node, out, literals);
        return;
    }

    const HorizonKind kind = horizon_kind(c.op);
    if (kind == HorizonKind::Action)
    {
        if (h.order)
        {
            const u32* actions = h.order + 2;
            for (u32 i = 0; i < h.order[0]; ++i)
            {
                const u32 e = actions[i];
                if (static_cast<u32>(horizon_edge_relation(h, e)) == c.relation)
                    out.put(static_cast<u32>(h.dst[e]), h.binding + u64{e} * h.label_width);
            }
        }
        return;
    }
    if (kind == HorizonKind::Parent)
    {
        horizon_each_parent(h, [&](u32 src, u32 dst) { out.put_pair(src, dst); });
        return;
    }
    if (kind == HorizonKind::Sibling || kind == HorizonKind::Cousin)
    {
        if (h.kin)
            kin_emit(horizon_kin_view(h), kind == HorizonKind::Cousin, out);
        return;
    }
    const HorizonNodes nodes = horizon_nodes(c, h.count);
    const bool statics = kind == HorizonKind::Facts && horizon_low(c.op) == static_cast<u32>(CellOp::Static);
    if (!statics && horizon_cell_empty(c, h))
        return;
    for (u32 node = nodes.first; node < nodes.last; ++node)
    {
        if (statics)
            for (u32 row = c.a; row < c.b; ++row)
                out.put(node, h.v->static_args + u64{row} * h.v->max_arity);
        else
            horizon_emit_node(c, h, node, out);
    }
}

/// The state nodes among the graph's targets.
MYMYR_HD u32 horizon_state_targets(const HorizonGraph& h)
{
    return h.state_targets ? horizon_targets(h.count, h.root_target) : 0u;
}

/// Adds the nodes of the goal literals and the targets among them to the graph's sizes.
MYMYR_HD void horizon_count_nodes(const InstanceView& v, const HorizonGraph& h, const CellList& list,
                                  GraphTotals& totals)
{
    const CellList nodes = horizon_node_cells(v, h, list);
    for (u32 i = 0; i < nodes.count; ++i)
    {
        const Cell& c = nodes.cells[i];
        const u32 n = horizon_literals(v, h, c);
        (goal_op_level(c.op) != 0 ? totals.subgoal_entities : totals.goal_entities) += n;
        const u32 unsatisfied = node_group(c.relation, false), satisfied = node_group(c.relation, true);
        if (unsatisfied == k_no_code && satisfied == k_no_code)
            continue;
        if (unsatisfied != k_no_code && satisfied != k_no_code)
            totals.targets += n;
        else if (goal_op_mode(c.op) != GoalMode::Plain)
            totals.targets += n;  // the nodes are of one part, which is listed
        else
            totals.targets += horizon_literals(
                v, h, with_goal_mode(c, satisfied != k_no_code ? GoalMode::Satisfied : GoalMode::Unsatisfied));
    }
}

/// The sizes of one graph: its tuples, arguments, entities, targets and the predicates that have a tuple, with
/// `sink(i, cell, n)` called for the n tuples of each cell i of `list`. `used` is a scratch of v.num_virtual words (null
/// without predicate virtual nodes). The graph's canonical edges must be computed (canonical_horizon_edges). `Nodes`: the
/// list has node cells.
template<bool Nodes = false, class Sink>
MYMYR_HD GraphTotals horizon_count_graph(const InstanceView& v, const HorizonGraph& h, const CellList& list,
                                         u32* used, Sink& sink)
{
    GraphTotals totals = empty_totals();
    for (u32 q = 0; q < v.num_virtual; ++q)
        used[q] = 0;
    for (u32 i = 0; i < list.count; ++i)
    {
        const Cell& c = list.cells[i];
        const u32 n = horizon_cell_count(c, h);
        sink(i, c, n);
        totals.tuples += n;
        totals.args += u64{n} * c.arity;
        if (n && horizon_over_auxiliary(v, c))
            totals.flags |= k_graph_auxiliary;
        if (n && v.num_virtual != 0 && v.relation_virtual[c.relation] != k_no_virtual)
            used[v.relation_virtual[c.relation]] = 1;
    }
    for (u32 q = 0; q < v.num_virtual; ++q)
        totals.virtuals += used[q];
    totals.targets = horizon_state_targets(h);
    if constexpr (Nodes)
        horizon_count_nodes(v, h, list, totals);
    totals.entities = v.num_objects + ((totals.flags & k_graph_auxiliary) ? 1u : 0u) +
                      horizon_states(h.count, h.exclude) + totals.goal_entities + totals.subgoal_entities +
                      totals.virtuals;
    return totals;
}

// ---------------------------------------------------------------------------------------------------------------------
// The entities. A horizon graph has, in this order, its objects, the auxiliary entity (iff some nullary tuple exists), an
// entity per literal of the goal that has a node, then of the subgoal levels, a state entity per node (all but the root
// under `exclude`) and the predicate virtual nodes. The targets are in the order of their entities.

/// The first entity of each block of a graph (batch-global ids), and how many nodes have none.
struct HorizonEntities
{
    u64 objects;    // the first object
    u64 auxiliary;  // the auxiliary entity, if the graph has one
    u64 literals;   // the entity of the first goal literal that has one
    u64 state;      // the entity of the first node that has one
    u64 virtuals;   // the first virtual entity
    u32 skip;       // the nodes before the first that has an entity
    u32 states;     // the state entities
    bool has_auxiliary;
};

MYMYR_HD HorizonEntities horizon_entities(const InstanceView& v, const HorizonGraph& h, const GraphTotals& totals,
                                          u64 entity_base)
{
    HorizonEntities e;
    e.objects = entity_base;
    e.auxiliary = entity_base + v.num_objects;
    e.has_auxiliary = (totals.flags & k_graph_auxiliary) != 0;
    e.literals = e.auxiliary + (e.has_auxiliary ? 1u : 0u);
    e.state = e.literals + totals.goal_entities + totals.subgoal_entities;
    e.skip = h.exclude ? 1u : 0u;
    e.states = horizon_states(h.count, h.exclude);
    e.virtuals = e.state + e.states;
    return e;
}

/// Writes the entities of the goal literals with their roles, literal keys and targets, the first target at
/// `target_at`.
template<class I>
MYMYR_HD void fill_horizon_goal_nodes(const InstanceView& v, const HorizonGraph& h, const HorizonEntities& e,
                                      const CellList& list, u64 target_at, const GraphOut<I>& out)
{
    const RowInput root = horizon_node_input(h, 0);
    const CellList nodes = horizon_node_cells(v, h, list);
    u64 entity = e.literals;
    for (u32 i = 0; i < nodes.count; ++i)
    {
        const Cell& c = nodes.cells[i];
        const u32 codes = c.relation;
        for (GoalNodeWalk<true, HorizonGoalWords> node(v, c, root, HorizonGoalWords(h, c)); node.step(); ++entity)
        {
            if (out.entity_role)
            {
                out.entity_role[entity] = static_cast<u8>(node_role(codes, node.satisfied));
                out.entity_ref[entity] = static_cast<I>(node.ref);
            }
            const u32 group = node_group(codes, node.satisfied);
            if (group == k_no_code || !out.target_entity)
                continue;
            out.target_entity[target_at] = static_cast<I>(entity);
            out.target_group[target_at++] = static_cast<u8>(group);
        }
    }
}

/// The entity of the first literal of each node cell of a list, asked for in the order of the goal cells: the node cells
/// of the goal and those of the subgoal levels are each in that order.
struct HorizonNodeFirsts
{
    u32 cell[2] = {0, 0};  // of the goal, of the subgoal levels: the node cell reached
    u64 first[2] = {0, 0};
    bool started = false;

    MYMYR_HD u64 of(const InstanceView& v, const HorizonGraph& h, const HorizonEntities& e, const CellList& nodes,
                    u32 index)
    {
        if (!started)
        {
            started = true;
            first[0] = first[1] = e.literals;
        }
        u32& at = cell[goal_op_level(nodes.cells[index].op) != 0 ? 1 : 0];
        u64& entity = first[goal_op_level(nodes.cells[index].op) != 0 ? 1 : 0];
        if (index < at)
        {
            at = 0;
            entity = e.literals;
        }
        for (; at < index; ++at)
            entity += horizon_literals(v, h, nodes.cells[at]);
        return entity;
    }
};

/// Writes the graph's header, its objects, the auxiliary entity and the state entities with their roles, node references
/// and targets (the virtual entities are written by fill_virtual_entities). `target_base` is the batch position of the
/// graph's first target, `goal_targets` the number of the goal literals among its targets, which come first.
template<class I>
MYMYR_HD void fill_horizon_entities(const InstanceView& v, const HorizonGraph& h, const HorizonEntities& e, u64 g,
                                    u64 target_base, u32 goal_targets, const GraphOut<I>& out)
{
    fill_graph_header<I>(v, h.row, g, target_base, out);
    fill_objects<I>(0, v.num_objects, e.objects, out);
    if (e.has_auxiliary)
        fill_auxiliary_entity<I>(v.num_objects, e.objects, out);
    if (out.entity_role)
        for (u32 k = 0; k < e.states; ++k)
        {
            out.entity_role[e.state + k] = k_role_state;
            out.entity_ref[e.state + k] = static_cast<I>(k + e.skip);
        }
    if (out.target_entity && h.state_targets)
    {
        const u32 first = h.root_target ? 0u : 1u;
        target_base += goal_targets;
        for (u32 k = first; k < h.count; ++k)
        {
            out.target_entity[target_base + k - first] = static_cast<I>(e.state + k - e.skip);
            out.target_group[target_base + k - first] = k_target_group_state;
        }
    }
}

/// The virtual rank of every predicate in the graph, as virtual_ranks (lanes.hpp) over `cell_counts` (one per cell of
/// `list`).
MYMYR_HD u32 horizon_virtual_ranks(const InstanceView& v, const CellList& list, const u32* cell_counts, u32* rank)
{
    for (u32 q = 0; q < v.num_virtual; ++q)
        rank[q] = 0;
    for (u32 i = 0; i < list.count; ++i)
    {
        const u32 q = v.relation_virtual[list.cells[i].relation];
        if (q != k_no_virtual && cell_counts[i] != 0)
            rank[q] = 1;
    }
    u32 used = 0;
    for (u32 q = 0; q < v.num_virtual; ++q)
    {
        const u32 flag = rank[q];
        rank[q] = flag ? used : k_no_virtual;
        used += flag;
    }
    return used;
}

/// Writes the entity ids of a cell's tuples, for the cell's emit.
template<class I>
struct HorizonWriter
{
    I* dst;
    u64 object_base;
    u64 auxiliary;
    u64 state_first;  // the entity of the first node that has one
    u32 skip;         // the nodes before it
    u64 predicate;    // the predicate entity of the cell (k_no_entity: none)
    bool lead;
    bool nullary;  // a nullary predicate over the auxiliary entity: it is its only argument
    u32 objects;
    u32 tuples;       // the tuples written
    u64 literal = 0;  // the entity of the first literal of the cell's node cell

    MYMYR_HD void put(u32 node, const i32* row, u32 number)
    {
        if (lead)
            *dst++ = static_cast<I>(state(node));
        *dst++ = static_cast<I>(literal + number);
        arguments(row);
    }
    MYMYR_HD u64 state(u32 node) const { return state_first + node - skip; }
    MYMYR_HD void put(u32 node, const i32* row)
    {
        if (lead)
            *dst++ = static_cast<I>(state(node));
        arguments(row);
    }
    MYMYR_HD void arguments(const i32* row)
    {
        if (predicate != k_no_entity)
            *dst++ = static_cast<I>(predicate);
        if (nullary)
            *dst++ = static_cast<I>(auxiliary);
        else
            for (u32 k = 0; k < objects; ++k)
                *dst++ = static_cast<I>(object_base + static_cast<u64>(row[k]));
        ++tuples;
    }
    MYMYR_HD void put_pair(u32 a, u32 b)
    {
        *dst++ = static_cast<I>(state(a));
        *dst++ = static_cast<I>(state(b));
        ++tuples;
    }
};

/// Writes the tuples of cell `c` to `dst` (the entity ids; `predicate` is the cell's virtual entity or k_no_entity) and
/// returns how many. A tuple of a nullary predicate holds the auxiliary entity, or no argument when the context gives
/// nullary tuples none. `Nodes`: a cell that carries the nodes of node cell `nodes`, the first of them the entity
/// `literal`.
template<class I, bool Nodes = false>
MYMYR_HD u32 fill_horizon_cell(const Cell& c, const HorizonGraph& h, const HorizonEntities& e, u64 predicate, I* dst,
                               const Cell* nodes = nullptr, u64 literal = 0)
{
    const HorizonKind kind = horizon_kind(c.op);
    HorizonWriter<I> writer{dst,
                            e.objects,
                            e.auxiliary,
                            e.state,
                            e.skip,
                            predicate,
                            horizon_lead(c.op),
                            horizon_over_auxiliary(*h.v, c),
                            kind == HorizonKind::Parent || kind == HorizonKind::Sibling || kind == HorizonKind::Cousin
                                ? 0u
                                : c.logical_arity,
                            0u,
                            literal};
    horizon_emit_cell<Nodes>(c, h, writer, nodes);
    return writer.tuples;
}
}  // namespace mymyr::encoding::detail
