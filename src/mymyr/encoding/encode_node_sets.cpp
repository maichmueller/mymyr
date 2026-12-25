// The passes of relation definitions with node cells or general cells on the CPU: nodes of facts, literals, actions and
// rows, and the relations over conjunctions of masks and over actions; and the passes of the calls with links
// (detail/row_links.hpp), one pair for all their rows.

#include "encode_custom.hpp"

namespace mymyr::encoding::detail
{
void count_node_set_range(const FlatPass& p, u32 t)
{
    p.dispatch([&](auto rows, auto lanes, auto nodes) { count_range<rows, lanes, nodes, true, true>(p, t); });
}

void count_link_range(const FlatPass& p, u32 t) { count_range<k_link_rows, true, true, true, true>(p, t); }

template<class I>
void fill_link_range(const FlatPass& p, const FlatBuffers& b, const CollectionOut<I>* collections, u32 t)
{
    fill_custom_range<I, k_link_rows, true, true, true>(p, b, collections, t);
}

template void fill_link_range<i32>(const FlatPass&, const FlatBuffers&, const CollectionOut<i32>*, u32);
template void fill_link_range<i64>(const FlatPass&, const FlatBuffers&, const CollectionOut<i64>*, u32);

template<class I>
void fill_node_set_range(const FlatPass& p, const FlatBuffers& b, const CollectionOut<I>* collections, u32 t)
{
    p.dispatch([&](auto rows, auto lanes, auto nodes)
               { fill_custom_range<I, rows, lanes, nodes, true>(p, b, collections, t); });
}

template void fill_node_set_range<i32>(const FlatPass&, const FlatBuffers&, const CollectionOut<i32>*, u32);
template void fill_node_set_range<i64>(const FlatPass&, const FlatBuffers&, const CollectionOut<i64>*, u32);
}  // namespace mymyr::encoding::detail
