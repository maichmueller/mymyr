#pragma once

// The kinship of the nodes of a graph with parent edges: the state nodes of a horizon, or the rows that two reference
// columns of a relation definition name. Written once for the host and for device kernels, under the rules of the
// device-code subset (lanes.hpp).
//
// The parents of a node x are the nodes with a parent edge to x, self-loops left out (a node is not its own parent).
// Two nodes are siblings iff they differ and have a parent in common, and cousins iff they differ and a parent
// of the one and a parent of the other are different siblings. A relation lists each pair in both orders, by node
// and then by the other node, ascending.
//
// The data a node's relatives are read from, in the kin scratch:
//   - children(p) and parents(q): ascending, distinct (the children of p are the destinations of its edges,
//     the parents of q the transpose);
//   - far(p), for cousins: the children of the siblings of p, ascending, distinct. The cousins of a node n are the
//     union of far(p) over the parents p of n, without n.
// A node with one parent has the list of that parent as its relatives; a node with several gets their union, which
// is gathered with a stamp per node and sorted in place.

#include "mymyr/encoding/detail/lanes.hpp"

namespace mymyr::encoding::detail
{
/// Restores the max-heap of `idx[0, n)` below `root` (heap sort: no allocation, no recursion).
template<class Before>
MYMYR_HD void sift_down(u32* idx, u32 root, u32 n, const Before& before)
{
    for (;;)
    {
        u32 child = 2u * root + 1u;
        if (child >= n)
            return;
        if (child + 1u < n && before(idx[child], idx[child + 1u]))
            ++child;
        if (!before(idx[root], idx[child]))
            return;
        const u32 t = idx[root];
        idx[root] = idx[child];
        idx[child] = t;
        root = child;
    }
}

/// Sorts the n indices by `before` and drops the ones equal to their predecessor; returns what is left. Indices in
/// strictly ascending order are left as they are; small runs are sorted by insertion, large ones by heap sort.
template<class Before>
MYMYR_HD u32 sort_unique(u32* idx, u32 n, const Before& before)
{
    bool ascending = true;
    for (u32 i = 1; i < n && ascending; ++i)
        ascending = before(idx[i - 1u], idx[i]);
    if (ascending)
        return n;
    if (n <= 16u)
    {
        for (u32 i = 1; i < n; ++i)
        {
            const u32 x = idx[i];
            u32 j = i;
            for (; j > 0 && before(x, idx[j - 1u]); --j)
                idx[j] = idx[j - 1u];
            idx[j] = x;
        }
    }
    else
    {
        for (u32 i = n / 2u; i-- > 0;)
            sift_down(idx, i, n, before);
        for (u32 end = n; end-- > 1;)
        {
            const u32 t = idx[0];
            idx[0] = idx[end];
            idx[end] = t;
            sift_down(idx, 0, end, before);
        }
    }
    u32 m = 0;
    for (u32 i = 0; i < n; ++i)
        if (m == 0 || before(idx[m - 1u], idx[i]))
            idx[m++] = idx[i];
    return m;
}

/// The words of the kin scratch of a graph of `nodes` nodes and `edges` edges.
MYMYR_HD constexpr u64 kin_words(u32 nodes, u32 edges) { return 5u * u64{nodes} + 3u + 2u * u64{edges}; }

/// The arrays of the kin scratch: the offsets are `nodes + 1` words, `stamp` and `row` `nodes` words each, children
/// and parents one word per edge.
struct KinView
{
    u32 nodes;
    u32* child_offsets;
    u32* parent_offsets;
    u32* far_offsets;
    u32* stamp;
    u32* row;
    u32* children;
    u32* parents;
    u32* far;
};

/// The arrays in the kin_words(nodes, edges) words `kin`, with the far lists in `far` (null: none are stored).
MYMYR_HD KinView kin_view(u32* kin, u32 nodes, u32 edges, u32* far)
{
    const u64 n = nodes;
    KinView k;
    k.nodes = nodes;
    k.child_offsets = kin;
    k.parent_offsets = kin + (n + 1u);
    k.far_offsets = kin + 2u * (n + 1u);
    k.stamp = kin + 3u * (n + 1u);
    k.row = k.stamp + n;
    k.children = k.row + n;
    k.parents = k.children + edges;
    k.far = far;
    return k;
}

/// Calls visit(x) for every node x of far(p) with repeats: the children of the siblings of p.
template<class Visit>
MYMYR_HD void kin_visit_far(const KinView& k, u32 p, Visit&& visit)
{
    for (u32 i = k.parent_offsets[p]; i < k.parent_offsets[p + 1u]; ++i)
    {
        const u32 g = k.parents[i];
        for (u32 j = k.child_offsets[g]; j < k.child_offsets[g + 1u]; ++j)
        {
            const u32 s = k.children[j];
            if (s == p)
                continue;
            for (u32 c = k.child_offsets[s]; c < k.child_offsets[s + 1u]; ++c)
                visit(k.children[c]);
        }
    }
}

struct ValueBefore
{
    MYMYR_HD bool operator()(u32 a, u32 b) const { return a < b; }
};

MYMYR_HD void kin_clear_stamps(const KinView& k)
{
    for (u32 i = 0; i < k.nodes; ++i)
        k.stamp[i] = 0;
}

/// Builds the children and parents lists from the parent edges that `each_parent(sink)` passes to sink(parent, child),
/// distinct and ascending, and with `far` the offsets of the far lists. Returns the entries of the far lists, which the
/// caller makes room for in KinView::far before calling kin_fill_far; they number at most the square of the nodes and
/// may not fit the offsets' 32 bits, which the caller must check before reading them.
template<class Each>
MYMYR_HD u64 kin_prepare(const KinView& k, const Each& each_parent, bool far)
{
    const u32 n = k.nodes;
    for (u32 i = 0; i <= n; ++i)
        k.child_offsets[i] = k.parent_offsets[i] = k.far_offsets[i] = 0;
    u32 total = 0;
    each_parent([&](u32 src, u32 dst)
    {
        if (src == dst)
            return;
        k.children[total++] = dst;
        ++k.child_offsets[src + 1u];
        ++k.parent_offsets[dst + 1u];
    });
    for (u32 i = 0; i < n; ++i)
    {
        k.child_offsets[i + 1u] += k.child_offsets[i];
        k.parent_offsets[i + 1u] += k.parent_offsets[i];
    }
    for (u32 i = 0; i < n; ++i)
        k.row[i] = k.parent_offsets[i];
    for (u32 p = 0; p < n; ++p)
        for (u32 j = k.child_offsets[p]; j < k.child_offsets[p + 1u]; ++j)
            k.parents[k.row[k.children[j]]++] = p;
    if (!far)
        return 0;
    kin_clear_stamps(k);
    u64 far_total = 0;
    for (u32 p = 0; p < n; ++p)
    {
        u32 count = 0;
        kin_visit_far(k, p,
                      [&](u32 x)
                      {
                          if (k.stamp[x] != p + 1u)
                          {
                              k.stamp[x] = p + 1u;
                              ++count;
                          }
                      });
        far_total += count;
        k.far_offsets[p + 1u] = static_cast<u32>(far_total);
    }
    return far_total;
}

/// Writes the far lists, after kin_prepare and with KinView::far holding the entries it returned.
MYMYR_HD void kin_fill_far(const KinView& k)
{
    kin_clear_stamps(k);
    for (u32 p = 0; p < k.nodes; ++p)
    {
        u32* out = k.far + k.far_offsets[p];
        u32 count = 0;
        kin_visit_far(k, p,
                      [&](u32 x)
                      {
                          if (k.stamp[x] != p + 1u)
                          {
                              k.stamp[x] = p + 1u;
                              out[count++] = x;
                          }
                      });
        sort_unique(out, count, ValueBefore{});
    }
}

/// The list the relatives of a node come from through its parent: the children of the parent for a sibling, its far
/// list for a cousin. The list of a sibling includes the node itself.
MYMYR_HD const u32* kin_parent_list(const KinView& k, bool cousin, u32 parent, u32& size)
{
    const u32* offsets = cousin ? k.far_offsets : k.child_offsets;
    size = offsets[parent + 1u] - offsets[parent];
    return (cousin ? k.far : k.children) + offsets[parent];
}

MYMYR_HD bool kin_contains(const u32* list, u32 size, u32 value)
{
    u32 lo = 0, hi = size;
    while (lo < hi)
    {
        const u32 mid = lo + (hi - lo) / 2u;
        if (list[mid] < value)
            lo = mid + 1u;
        else
            hi = mid;
    }
    return lo < size && list[lo] == value;
}

/// The relatives of node `n` as an ascending list that may contain `n` (to be skipped): the list of its only parent
/// as it is, the union of its parents' lists gathered into the scratch otherwise (the gather marks with n + 1, so the
/// stamps are cleared before the first node of a pass).
MYMYR_HD const u32* kin_relatives(const KinView& k, bool cousin, u32 n, u32& size)
{
    const u32 first = k.parent_offsets[n], last = k.parent_offsets[n + 1u];
    if (last == first)
    {
        size = 0;
        return k.row;
    }
    if (last - first == 1u)
        return kin_parent_list(k, cousin, k.parents[first], size);
    u32 count = 0;
    for (u32 i = first; i < last; ++i)
    {
        u32 m;
        const u32* list = kin_parent_list(k, cousin, k.parents[i], m);
        for (u32 j = 0; j < m; ++j)
            if (k.stamp[list[j]] != n + 1u)
            {
                k.stamp[list[j]] = n + 1u;
                k.row[count++] = list[j];
            }
    }
    size = sort_unique(k.row, count, ValueBefore{});
    return k.row;
}

/// Gathers one cousin row through recorded parent and child lists, using one stamp and row entry per node.
MYMYR_HD const u32* kin_cousin_row(const KinView& k, u32 n, u32& size)
{
    u32 count = 0;
    for (u32 i = k.parent_offsets[n]; i < k.parent_offsets[n + 1u]; ++i)
        kin_visit_far(k, k.parents[i], [&](u32 x)
        {
            if (x != n && k.stamp[x] != n + 1u)
            {
                k.stamp[x] = n + 1u;
                k.row[count++] = x;
            }
        });
    size = sort_unique(k.row, count, ValueBefore{});
    return k.row;
}

/// The tuples of a sibling or cousin cell, saturated at the largest u32. Without stored far lists, cousins use
/// linear scratch by gathering each node's row on demand.
MYMYR_HD u32 kin_count(const KinView& k, bool cousin)
{
    kin_clear_stamps(k);
    u64 total = 0;
    for (u32 n = 0; n < k.nodes; ++n)
    {
        if (cousin && !k.far)
        {
            u32 size;
            kin_cousin_row(k, n, size);
            total += size;
            continue;
        }
        const u32 first = k.parent_offsets[n], last = k.parent_offsets[n + 1u];
        if (last == first)
            continue;
        if (last - first == 1u)
        {
            u32 size;
            const u32* list = kin_parent_list(k, cousin, k.parents[first], size);
            total += size - (kin_contains(list, size, n) ? 1u : 0u);
            continue;
        }
        for (u32 i = first; i < last; ++i)
        {
            u32 m;
            const u32* list = kin_parent_list(k, cousin, k.parents[i], m);
            for (u32 j = 0; j < m; ++j)
                if (list[j] != n && k.stamp[list[j]] != n + 1u)
                {
                    k.stamp[list[j]] = n + 1u;
                    ++total;
                }
        }
    }
    return total > 0xffffffffull ? 0xffffffffu : static_cast<u32>(total);
}

/// Calls out.put_pair(n, relative) for the tuples of a sibling or cousin cell, in order.
template<class Out>
MYMYR_HD void kin_emit(const KinView& k, bool cousin, Out& out)
{
    kin_clear_stamps(k);
    for (u32 n = 0; n < k.nodes; ++n)
    {
        u32 size;
        const u32* list = cousin && !k.far ? kin_cousin_row(k, n, size) : kin_relatives(k, cousin, n, size);
        for (u32 i = 0; i < size; ++i)
            if (list[i] != n)
                out.put_pair(n, list[i]);
    }
}
}  // namespace mymyr::encoding::detail
