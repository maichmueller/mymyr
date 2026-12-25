// Serial graph operations share the host's canonical merges while independent graphs run in parallel: a thread per
// graph (EncodeParams::structured_lanes 1), or one lane of every 4, 8 or 32 when the shared memory of a block holds the
// predicate scratch of fewer graphs. The fill of a custom launch writes a graph with a group of lanes
// (LaunchShape::custom_lanes, raised to what the scratch needs).
// Included inside encoding_lanes.cuh's implementation namespace, after its scan and output helpers.

/// row_of with the graph's expansion rows, or its horizon (in the families of k_horizons).
template<KernelFamily Family>
__device__ bool structured_row(const EncodeParams& p, u64 g, RowView& r, ed::HorizonGraph& h)
{
    if (!row_of<true, launch_rows<Family>(true)>(p, g, r))
        return false;
    const bool horizon = Family == KernelFamily::HorizonNodes || (k_horizons<Family> && p.horizon_mode);
    if (!horizon && !p.actions.offsets)
        return true;
    if (!horizon)
    {
        const auto& a = p.actions;
        const i32 first = a.offsets[g], last = a.offsets[g + 1];
        if (a.offsets[0] != 0 || first < 0 || last < first || u64(last) > a.capacity ||
            (a.status && *a.status))
            return false;
        r.in.actions = {a.schema ? a.schema + first : nullptr,
                        a.binding ? a.binding + u64(first) * a.label_width : a.schema,
                        a.parent ? a.parent + first : nullptr, a.label_width, u32(last - first), g,
                        p.action_storage + g * p.action_stride,
                        p.action_storage + g * p.action_stride + r.v.num_schemas + 1,
                        a.index ? a.index + first : nullptr};
        return true;
    }
    const auto& hz = p.horizon;
    const i32 n0 = hz.node_offsets[g], n1 = hz.node_offsets[g + 1];
    const i32 e0 = hz.edge_offsets[g], e1 = hz.edge_offsets[g + 1];
    if (hz.node_offsets[0] != 0 || hz.edge_offsets[0] != 0 || n0 < 0 || n1 <= n0 || u64(n1) > hz.nodes ||
        e0 < 0 || e1 < e0 || u64(e1) > hz.edges)
        return false;
    r.in.atoms = p.states + u64(n0) * p.state_stride;
    r.in.derived = p.derived ? p.derived + u64(n0) * p.derived_stride : nullptr;
    h = {};
    h.v = &r.v;
    h.row = r.in;
    h.goal = ed::goal_words(r.v, h.row);
    h.nodes = r.in.atoms;
    h.node_stride = p.state_stride;
    h.derived = r.in.derived;
    h.derived_stride = p.derived_stride;
    h.count = u32(n1 - n0);
    h.edges = u32(e1 - e0);
    h.src = hz.src ? hz.src + e0 : nullptr;
    h.dst = hz.dst ? hz.dst + e0 : nullptr;
    h.schema = hz.schema ? hz.schema + e0 : nullptr;
    h.binding = hz.binding ? hz.binding + u64(e0) * hz.label_width : nullptr;
    h.label_width = hz.label_width;
    h.schema_relation = p.schema_relations;
    h.order = hz.scratch + 3 * g + 3 * u64(n0) + 3 * u64(e0);
    const u64 order_words = 3 * p.graphs + 3 * hz.nodes + 3 * hz.edges;
    h.kin = p.horizon_kin ? hz.scratch + order_words + 3 * g + 5 * u64(n0) + 2 * u64(e0) : nullptr;
    h.use_actions = p.horizon_actions;
    h.one_schema_per_relation = false;
    h.use_parents = p.horizon_parents;
    h.use_cousins = p.horizon_cousins;
    h.exclude = p.horizon_exclude;
    h.root_target = p.horizon_root_target;
    h.state_targets = p.horizon_state_targets;
    if (h.src)
        for (u32 e = 0; e < h.edges; ++e)
        {
            if (u32(h.src[e]) >= h.count || !h.dst || u32(h.dst[e]) >= h.count)
                return false;
            if (!h.use_actions)
                continue;
            const i32 s = h.schema[e];
            if (s < 0 || u32(s) >= r.v.num_schemas || h.schema_relation[s] < 0 ||
                r.v.schema_arity[s] > h.label_width)
                return false;
            for (u32 k = 0; k < r.v.schema_arity[s]; ++k)
                if (u32(h.binding[u64(e) * h.label_width + k]) >= r.v.num_objects)
                    return false;
        }
    for (u32 n = 0; n < h.count; ++n)
        if (ed::has_foreign_atom_bits(r.v, ed::horizon_atoms(h, n)) ||
            (h.derived && ed::has_foreign_derived_bits(r.v, ed::horizon_derived(h, n))))
            return false;
    if (ed::has_foreign_goal_bits(r.v, r.in) ||
        (r.in.layers && ed::has_foreign_layer_bits(r.v, r.in.layers->subgoals)) ||
        ed::has_omitted_bits(r.v, r.in, r.in.layers ? &r.in.layers->subgoals : nullptr, nullptr))
        return false;
    return !(ed::has_row_constants<true>(r.in) && ed::has_bad_constants<true>(r.v, r.in));
}

/// The block of the launches of a definition by the kernels of `Family`.
template<KernelFamily Family>
using BlockOf = std::conditional_t<Family == KernelFamily::Links, LinkBlock, CustomBlock>;

/// The views of a custom launch's inputs and collections (a SpecCall and the collections' outputs), which thread 0 of a
/// block builds in the block's shared memory (custom_shared_bytes of it) from the launch's fixed parameters and
/// address block (CustomBlock): every thread of the block takes part, and none reads them before the block's barrier.
template<class I>
struct CustomCall
{
    ed::SpecCall call;
    const ed::CollectionOut<I>* collections;
};

template<class I>
__device__ CustomCall<I> custom_call(const CustomBlock& c, unsigned char* shared)
{
    const ed::CustomView& d = c.fixed.custom;
    auto* inputs = reinterpret_cast<ed::InputView*>(shared);
    auto* collections = reinterpret_cast<ed::CollectionView*>(inputs + d.num_inputs);
    auto* outs = reinterpret_cast<ed::CollectionOut<I>*>(collections + d.num_collections);
    auto* input_fields = reinterpret_cast<const i32**>(outs + d.num_collections);
    if (threadIdx.x == 0)
    {
        u32 at = 0, field = 0, item = 0;
        const auto words = [&] { return static_cast<const u64*>(c.address[at++]); };
        const auto ints = [&] { return static_cast<const i32*>(c.address[at++]); };
        for (u32 k = 0; k < d.num_inputs; ++k)
        {
            const u32* row = d.inputs + u64{k} * ed::k_input_columns;
            ed::InputView v{};
            v.kind = row[ed::k_input_kind];
            v.arity = row[ed::k_input_arity];
            v.keep_last = row[ed::k_input_keep_last];
            v.num_fields = row[ed::k_input_fields];
            v.extent = c.fixed.extent[k];
            v.stride = c.fixed.stride[k];
            if (v.kind == ed::k_input_words)
                v.words = words();
            else
            {
                v.count = ints();
                if (v.kind == ed::k_input_rows)
                    v.objects = ints();
                else
                {
                    v.head = ints();
                    v.all_items = c.fixed.declared && k == 0 && !v.count ? 1u : 0u;
                    // the int32 fields by field index; the signed masks and the tagged binding have arrays of their own
                    const u32 masks = row[ed::k_input_masks], binding = row[ed::k_input_binding];
                    v.fields = input_fields + field;
                    for (u32 f = 0; f < v.num_fields; ++f)
                    {
                        const i32* array = nullptr;
                        if (f == masks)
                        {
                            v.masks.pos = words();
                            v.masks.neg = words();
                            v.masks.derived_pos = words();
                            v.masks.derived_neg = words();
                        }
                        else if (f == binding)
                        {
                            v.schema = ints();
                            v.binding = ints();
                        }
                        else
                            array = ints();
                        input_fields[field++] = array;
                    }
                    if (masks != ed::k_no_field || binding != ed::k_no_field)
                    {
                        const CustomItemInput& items = c.fixed.items[item++];
                        v.masks.stride = v.stride;
                        v.masks.layers = static_cast<u32>(v.extent);
                        v.masks.words = items.words;
                        v.masks.derived_words = items.derived_words;
                        v.masks.derived_stride = items.derived_stride;
                        v.binding_width = items.binding_width;
                        v.stride = 0;
                    }
                }
            }
            inputs[k] = v;
        }
        auto* output_fields = static_cast<i32**>(static_cast<void*>(input_fields + field));
        u32 output = 0;
        for (u32 k = 0; k < d.num_collections; ++k)
        {
            const u32* row = d.collections + u64{k} * ed::k_collection_columns;
            const u32 fields = row[ed::k_collection_fields];
            collections[k] = {row[ed::k_collection_input], row[ed::k_collection_role], fields,
                              d.fields + row[ed::k_collection_first], row[ed::k_collection_history]};
            ed::CollectionOut<I> o;
            o.offsets = static_cast<I*>(const_cast<void*>(c.address[at++]));
            o.entity = static_cast<I*>(const_cast<void*>(c.address[at++]));
            o.fields = output_fields + output;
            for (u32 f = 0; f < fields; ++f)
                output_fields[output++] = static_cast<i32*>(const_cast<void*>(c.address[at++]));
            outs[k] = o;
        }
    }
    __syncthreads();
    // a graph whose inputs are empty is written like any other, with no custom tuple: input_driven stays 0
    return {{d, inputs, d.num_inputs, collections, d.num_collections, 0u}, outs};
}

/// custom_call for a definition with links, from the entries of its LinkBlock.
template<class I>
__device__ CustomCall<I> custom_call(const LinkBlock& c, unsigned char* shared)
{
    const ed::CustomView& d = c.fixed.custom;
    auto* inputs = reinterpret_cast<ed::InputView*>(shared);
    auto* collections = reinterpret_cast<ed::CollectionView*>(inputs + d.num_inputs);
    auto* outs = reinterpret_cast<ed::CollectionOut<I>*>(collections + d.num_collections);
    auto* states = reinterpret_cast<enc::StateColumn*>(outs + d.num_collections);
    if (threadIdx.x == 0)
    {
        u32 at = 0, fields = 0;
        for (u32 k = 0; k < d.num_inputs; ++k)
            fields += d.inputs[u64{k} * ed::k_input_columns + ed::k_input_fields];
        auto* input_fields = reinterpret_cast<const i32**>(states + fields);
        const auto word = [&] { return c.word[at++]; };
        const auto words = [&] { return reinterpret_cast<const u64*>(word()); };
        const auto ints = [&] { return reinterpret_cast<const i32*>(word()); };
        const ed::NodeTables tables = ed::node_tables(d);
        u32 field = 0;
        for (u32 k = 0; k < d.num_inputs; ++k)
        {
            const u32* row = d.inputs + u64{k} * ed::k_input_columns;
            ed::InputView v{};
            v.kind = row[ed::k_input_kind];
            v.arity = row[ed::k_input_arity];
            v.keep_last = row[ed::k_input_keep_last];
            v.num_fields = row[ed::k_input_fields];
            if (v.kind == ed::k_input_words)
            {
                v.words = words();
                v.extent = word();
                v.stride = word();
                inputs[k] = v;
                continue;
            }
            v.count = ints();
            v.head = ints();
            v.first = ints();
            v.offsets = ints();
            v.extent = word();
            (void)word();  // the words of a row's tables (link_tables_at)
            v.fields = input_fields + field;
            v.states = states + field;
            const ed::LinkColumn* columns = tables.columns(k);
            for (u32 f = 0; f < v.num_fields; ++f)
            {
                const i32* array = nullptr;
                enc::StateColumn s{};
                switch (columns[f].type)
                {
                case ed::k_column_masks:
                {
                    v.masks.pos = words();
                    v.masks.neg = words();
                    v.masks.derived_pos = words();
                    v.masks.derived_neg = words();
                    v.masks.stride = word();
                    v.masks.derived_stride = word();
                    const u64 widths = word();
                    v.masks.layers = static_cast<u32>(v.extent);
                    v.masks.words = static_cast<u32>(widths);
                    v.masks.derived_words = static_cast<u32>(widths >> 32);
                    break;
                }
                case ed::k_column_binding:
                    v.schema = ints();
                    v.binding = ints();
                    v.binding_width = static_cast<u32>(word());
                    break;
                case ed::k_column_states:
                {
                    s.words = words();
                    s.derived = words();
                    s.stride = word();
                    s.derived_stride = word();
                    const u64 widths = word();
                    s.width = static_cast<u32>(widths);
                    s.derived_width = static_cast<u32>(widths >> 32);
                    break;
                }
                default: array = ints(); break;
                }
                states[field] = s;
                input_fields[field++] = array;
            }
            if (v.kind == ed::k_input_rows)
            {
                v.objects = v.fields[0];
                v.states = nullptr;
            }
            inputs[k] = v;
        }
        auto* output_fields = static_cast<i32**>(static_cast<void*>(input_fields + field));
        u32 output = 0;
        for (u32 k = 0; k < d.num_collections; ++k)
        {
            const u32* row = d.collections + u64{k} * ed::k_collection_columns;
            const u32 exported = row[ed::k_collection_fields];
            collections[k] = {row[ed::k_collection_input], row[ed::k_collection_role], exported,
                              d.fields + row[ed::k_collection_first], row[ed::k_collection_history]};
            ed::CollectionOut<I> o;
            o.offsets = reinterpret_cast<I*>(word());
            o.entity = reinterpret_cast<I*>(word());
            o.fields = output_fields + output;
            for (u32 f = 0; f < exported; ++f)
                output_fields[output++] = reinterpret_cast<i32*>(word());
            outs[k] = o;
        }
    }
    __syncthreads();
    ed::SpecCall call{d, inputs, d.num_inputs, collections, d.num_collections, 0u};
    call.succ = c.fixed.succ;
    call.succ_derived = c.fixed.succ_derived;
    call.succ_stride = c.fixed.succ_stride;
    call.succ_derived_stride = c.fixed.succ_derived_stride;
    return {call, outs};
}

/// The tables of graph g (LinkFixed::links) in a launch whose offsets are valid (launch_check_offsets): behind those of
/// the graphs before it, by the rows that these can have.
__device__ u32* link_tables_at(const EncodeParams& p, const LinkFixed& c, const u64* word, u64 g)
{
    const ed::CustomView& d = c.custom;
    u64 at = g * c.graph_words;
    if (p.actions.offsets)
        at += u64(p.actions.offsets[g]) * c.action_words;
    const ed::NodeTables tables = ed::node_tables(d);
    for (u32 k = 0; k < d.num_inputs; ++k)
    {
        const u32* row = d.inputs + u64{k} * ed::k_input_columns;
        if (row[ed::k_input_kind] == ed::k_input_words)
        {
            word += k_link_words_input;
            continue;
        }
        const auto* offsets = reinterpret_cast<const i32*>(word[3]);
        at += (offsets ? u64(offsets[g]) : g * word[4]) * word[5];
        word += k_link_rows;
        const ed::LinkColumn* columns = tables.columns(k);
        for (u32 f = 0; f < row[ed::k_input_fields]; ++f)
            word += link_column_words(columns[f].type);
    }
    return c.links + at;
}

/// The first entry of the collection rows of a custom launch's scanned array, for its (live) graphs (scan_rows).
template<class Fixed>
__device__ u64 collection_rows(const EncodeParams& p, const Fixed& c)
{
    return scan_rows(p.graphs, p.relation_major, p.context.num_relations, p.history_at != 0, p.numeric_at != 0,
                     c.custom.num_collections)
        .collection_at;
}

/// Whether every input of a custom launch can be read in graph g of instance `v` (encoding::detail::input_fault): the
/// counts, the objects of live rows, the ring heads and the words, before any address is computed from them.
__device__ bool inputs_valid(const ed::SpecCall& call, const ed::InstanceView& v, u64 g)
{
    u64 row = 0;
    u32 column = 0;
    for (u32 k = 0; k < call.num_inputs; ++k)
        if (ed::input_fault(call.inputs[k], v, g, row, column) != ed::InputFault::Valid)
            return false;
    return true;
}

/// Whether every input of a launch with links, and every state after an action, can be read in graph g (`source`: its
/// row of the inputs) of instance `v`, before any address is computed from them.
__device__ bool links_valid(const ed::SpecCall& call, const LinkFixed& c, const ed::InstanceView& v,
                            const ed::ActionRows& actions, const i32* action_offsets, u64 source)
{
    u64 row = 0;
    u32 field = 0, column = 0;
    for (u32 k = 0; k < call.num_inputs; ++k)
        if (ed::link_fault(call, v, actions, source, k, row, field, column) != ed::InputFault::Valid)
            return false;
    if (!call.succ || actions.count == 0)
        return true;
    if (c.succ_words < v.words)
        return false;
    const u64 first = u64(action_offsets[actions.state]);
    for (u32 r = 0; r < actions.count; ++r)
        if (ed::has_foreign_atom_bits(v, call.succ + (first + r) * call.succ_stride))
            return false;
    return true;
}

/// The entities of each collection of a custom launch, from its scanned rows: the capacity and index flags of their
/// arrays into `sizes`, and (`words`) the entities into the size words after the FlatSizes.
template<class Fixed>
__device__ void collection_sizes(const EncodeParams& p, const Fixed& c, const Totals& totals, u64 collection_at,
                                 enc::FlatSizes& sizes, u64* words)
{
    const u64 row = p.graphs + 1;
    const u64 limit = p.index64 ? u64{0x7fffffffffffffffull} : u64{0x7fffffffu};
    for (u32 k = 0; k < c.custom.num_collections; ++k)
    {
        if (c.declared)
            continue;
        const u64 at = collection_at + k * row;
        const u64 n = totals.get(at + p.graphs) - totals.get(at);
        if (n > c.capacity[k])
            sizes.overflow |= enc::k_overflow_capacity;
        if (n > limit)
            sizes.overflow |= enc::k_overflow_index;
        if (words)
            words[k] = n;
    }
}

/// The unused entries of the collections' arrays: past a live batch's graphs the offsets, and with zero_unused the
/// entity and field arrays past each collection's entities; on overflow every entry, as zero_unused clears the base
/// arrays.
template<class I, class Fixed>
__device__ void zero_collections(const EncodeParams& p, const Fixed& c, const CustomCall<I>& custom,
                                 const enc::FlatSizes& sizes, const u64* words, u64 stride)
{
    const bool overflow = sizes.overflow != 0;
    const u64 cap = p.capacities.graphs;
    for (u32 k = 0; k < c.custom.num_collections && !c.declared; ++k)
    {
        const ed::CollectionOut<I>& o = custom.collections[k];
        if (p.graphs_device || overflow)
            zero_range(o.offsets, overflow ? 0 : p.graphs + 1, cap + 1, stride);
        if (!p.zero_unused)
            continue;
        const u64 used = overflow ? 0 : words[k];
        zero_range(o.entity, used, c.capacity[k], stride);
        for (u32 f = 0; f < custom.call.collections[k].num_fields; ++f)
            zero_range(o.fields[f], used, c.capacity[k], stride);
    }
}

/// The cells of a horizon graph: a fixed list for a graph with constant literals.
__device__ ed::CellList horizon_cells(const RowView& r)
{
    return ed::cell_list(r.v, r.in.goal_pos != nullptr, true, false, false, ed::has_row_constants<true>(r.in));
}

/// The count of the structured kernels. `Custom`: a custom launch, whose graphs also count their inputs' validity, their
/// custom cells (after the native ones in the graph's cell counts, at CustomFixed::custom_counts) and their collections'
/// entities (the collection rows from `collection_at`).
template<KernelFamily Family, bool Custom, class Block>
__device__ __forceinline__ void structured_count(const EncodeParams& p, const Block* b, const ed::SpecCall* call,
                                                 u64 collection_at, unsigned char* shared_bytes)
{
    const auto* c = b ? &b->fixed : nullptr;
    constexpr bool Nodes = k_goal_nodes<Family>;
    constexpr u32 Rows = launch_rows<Family>(true);
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        if ((p.actions.offsets && p.actions.offsets[0] != 0) ||
            (p.horizon_mode && (p.horizon.node_offsets[0] != 0 || p.horizon.edge_offsets[0] != 0)))
            atomicOr(p.flags, 1u);
    }
    const u32 lanes = p.structured_lanes;
    if (threadIdx.x % lanes)
        return;
    const u64 gi = (u64(blockIdx.x) * k_block + threadIdx.x) / lanes;
    if (gi >= p.graphs)
        return;
    const u64 g = p.order ? p.order[gi] : gi;
    if (g >= p.graphs)
    {
        atomicOr(p.flags, 1u);
        return;
    }
    u32* rank = reinterpret_cast<u32*>(shared_bytes) + (threadIdx.x / lanes) * p.context.num_virtual;
    RowView r;
    ed::HorizonGraph h;
    ed::GraphTotals t = ed::empty_totals();
    bool ok = structured_row<Family>(p, g, r, h);
    u32* counts = p.cell_counts + g * p.cell_stride;
    ed::CustomTotals custom{0, 0, 0, 0, 0};
    [[maybe_unused]] ed::SpecCall linked;
    if constexpr (Custom && Family == KernelFamily::Links)
    {
        // the tables of the graphs are placed by offsets, which are valid unless the flag is set (launch_check_offsets)
        ok = ok && *p.flags == 0;
        linked = *call;
        linked.action_offsets = p.actions.offsets;
        call = &linked;
        if (ok)
        {
            linked.links = link_tables_at(p, *c, b->word, g);
            ok = links_valid(*call, *c, r.v, r.in.actions, p.actions.offsets, r.source);
        }
    }
    else if constexpr (Custom)
    {
        // a declared history's steps are checked like the built-in ones (their bits after the count)
        if (c->declared)
            ok = ok && ed::layer_validity(r.v, ed::LayerSource{{}, p.declared_history, p.layers.history_max_steps, {}},
                                          r.source) == ed::LayerValidity::Valid;
        else
            ok = ok && inputs_valid(*call, r.v, r.source);
    }
    const bool counted = ok;  // a relation-major count writes the graph's cell segments
    if (ok)
    {
        if (Family == KernelFamily::HorizonNodes || (k_horizons<Family> && p.horizon_mode))
        {
            ed::canonical_horizon_edges(h);
            if (h.kin)
            {
                auto prepared = h;
                prepared.use_cousins = false;  // Cousin rows are gathered into linear scratch on demand.
                ed::horizon_kin_prepare(prepared);
            }
            const ed::CellList list = horizon_cells(r);
            auto sink = [&](u32 i, const ed::Cell& c, u32 n)
            {
                counts[i] = n;
                if (n == 0xffffffffu)
                    ok = false;
                if (p.relation_major)
                    Totals{p.totals, p.wide}.set(p.segments + 1 + ed::cell_segment(true, g, c.relation,
                                                                                 p.graphs, r.v.num_relations), n);
            };
            if (ok)
                t = ed::horizon_count_graph<Nodes>(r.v, h, list, rank, sink);
        }
        else
        {
            count_levels(ed::SoloGroup{}, p, r, g);
            t = ed::count_graph<Rows, Nodes>(r.v, r.in, counts, rank);
            if (p.relation_major)
            {
                const ed::CellList list = ed::cell_list<Rows>(r.v, r.in);
                for (u32 i = 0; i < list.count; ++i)
                    Totals{p.totals, p.wide}.set(p.segments + 1 + ed::cell_segment(true, g, list.cells[i].relation,
                                                                                 p.graphs, r.v.num_relations), counts[i]);
            }
            ok = (t.flags & ~ed::k_graph_auxiliary) == 0;
            if constexpr (Custom)
                if (ok)
                {
                    u32* custom_counts = counts + c->custom_counts;
                    ed::BoundItems bound;
                    bound.input = ed::k_unbound;
                    custom = ed::count_custom_graph<Rows, writes_node_sets(Family)>(
                        t, *call, r.instance, r.v, r.in, r.source, custom_counts, rank, bound);
                    // the steps of a declared history (its only input) are checked like the built-in ones
                    if (c->declared)
                        t.flags |= ed::item_mask_flags(r.v, ed::bound_items(bound, call->inputs[0], 0, r.source));
                    ok = (t.flags & ~ed::k_graph_auxiliary) == 0;
                    if (p.relation_major)
                    {
                        const ed::CustomCells cells = ed::custom_cells(call->custom, r.instance);
                        for (u32 i = 0; i < cells.count; ++i)
                            Totals{p.totals, p.wide}.set(p.segments + 1 + ed::cell_segment(true, g, cells.cells[i].relation,
                                                                                         p.graphs, r.v.num_relations),
                                                         custom_counts[i]);
                    }
                }
        }
    }
    const Totals totals{p.totals, p.wide};
    if (!ok)
    {
        atomicOr(p.flags, 1u);
        t = ed::empty_totals();
        custom = {0, 0, 0, 0, 0};
        // a graph found invalid after its count is an empty graph in the cell segments too
        if (counted && p.relation_major)
            for (u32 relation = 0; relation < p.context.num_relations; ++relation)
                totals.set(p.segments + 1 + ed::cell_segment(true, g, relation, p.graphs, p.context.num_relations), 0);
    }
    const u64 row = p.graphs + 1;
    totals.set(1 + g, t.entities + custom.entities);
    totals.set(row + 1 + g, t.targets + custom.targets);
    if (!p.relation_major)
    {
        totals.set(2 * row + 1 + g, t.tuples + custom.tuples);
        totals.set(3 * row + 1 + g, t.args + custom.args);
    }
    if (p.history_at)
        totals.set(p.history_at + 1 + g, t.history_steps);
    if (p.numeric_at)
        totals.set(p.numeric_at + 1 + g, ok ? ed::numeric_slot_count(r.v) : 0);
    if constexpr (Custom && writes_node_sets(Family))
    {
        if (ok)
            ed::for_each_collection_size<Rows>(*call, r.instance, r.source, counts + c->custom_counts, [&](u32 k, u32 n)
                                               { totals.set(collection_at + k * row + 1 + g, n); });
        else
            for (u32 k = 0; k < call->num_collections; ++k)
                totals.set(collection_at + k * row + 1 + g, 0);
    }
    else if constexpr (Custom)
        for (u32 k = 0; k < call->num_collections; ++k)
            totals.set(collection_at + k * row + 1 + g,
                       ok ? ed::sequence_window(call->inputs[call->collections[k].input], r.source).used : 0u);
}

template<KernelFamily Family>
__global__ void structured_count_kernel(const EncodeParams params)
{
    extern __shared__ __align__(8) unsigned char shared_bytes[];
    structured_count<Family, false>(live_params(params), static_cast<const CustomBlock*>(nullptr), nullptr, 0,
                                    shared_bytes);
}

/// The count of a custom launch: the views of its inputs first, in the block's shared memory before the predicate
/// scratch.
template<KernelFamily Family>
__global__ void custom_count_kernel(const EncodeParams params, const __grid_constant__ BlockOf<Family> c)
{
    extern __shared__ __align__(8) unsigned char shared_bytes[];
    const CustomCall<i32> custom = custom_call<i32>(c, shared_bytes);
    const EncodeParams p = live_params(params);
    structured_count<Family, true>(p, &c, &custom.call, collection_rows(p, c.fixed),
                                  shared_bytes + c.fixed.shared_bytes);
}

/// The fill of the structured kernels: the sizes (with the rows a live launch's ring dropped before it), the tails, and
/// the graphs. `Custom`: a custom launch, whose graphs are written with their custom cells in one traversal in
/// relation order (encoding::detail::fill_graph_custom) by a group of `Lanes` lanes (p.structured_lanes; never with
/// expansion rows) or by the first of its lanes (Lanes 1), and whose collections' entities, arrays and size words are
/// written beside; any other graph is written by its first lane.
template<class I, KernelFamily Family, bool Custom, u32 Lanes = 1, class Block>
__device__ __forceinline__ void structured_fill(const EncodeParams& p, const Block* b, const CustomCall<I>* custom,
                                                u64 collection_at, unsigned char* shared_bytes)
{
    const auto* c = b ? &b->fixed : nullptr;
    constexpr bool Nodes = k_goal_nodes<Family>;
    constexpr u32 Rows = launch_rows<Family>(true);
    const Totals totals{p.totals, p.wide};
    u64 base = 0;
    auto* first = reinterpret_cast<u64*>(shared_bytes);
    enc::FlatSizes sizes = p.relation_major ? batch_sizes<true, true>(p, totals, first, base)
                                            : batch_sizes<false, true>(p, totals, first, base);
    u64 words[Custom ? k_custom_collections : 1];
    if constexpr (Custom)
        collection_sizes(p, *c, totals, collection_at, sizes, words);
    if (!blockIdx.x && !threadIdx.x)
    {
        *p.sizes = sizes;
        if constexpr (Custom)
            for (u32 k = 0; k < c->custom.num_collections && !c->declared; ++k)
                reinterpret_cast<u64*>(p.sizes)[6 + k] = words[k];
        if (p.output_graphs)
            *p.output_graphs = p.graphs;
        if (p.numeric_size)
            *p.numeric_size = p.numeric_at ? totals.get(p.numeric_at + p.graphs) - totals.get(p.numeric_at) : 0;
    }
    if (p.graphs_device)
        zero_unused_live<I>(p, sizes, u64(gridDim.x) * blockDim.x);
    else if (p.zero_unused)
        zero_unused<I>(p, sizes);
    if constexpr (Custom)
        zero_collections<I>(p, *c, *custom, sizes, words, u64(gridDim.x) * blockDim.x);
    if (sizes.overflow)
        return;
    const ed::GraphOut<I> out = graph_out<I>(p);
    auto* entity_offsets = static_cast<I*>(p.out.entity_offsets);
    const u64 G = p.graphs, R = p.context.num_relations, row = G + 1;
    ScanPositions positions{totals, p.segments, base, first, p.context.relation_arity};
    if (!blockIdx.x && !threadIdx.x)
    {
        entity_offsets[G] = I(sizes.entities);
        if (out.target_offsets)
            out.target_offsets[G] = I(sizes.targets);
        if (out.history_offsets)
            out.history_offsets[G] = I(sizes.history);
        out.relation_offsets[G * R] = I(sizes.tuples);
        out.relation_arg_offsets[G * R] = I(sizes.args);
        if (p.simple)
        {
            static_cast<I*>(p.out.node_offsets)[G] = I(sizes.entities + sizes.tuples);
            static_cast<I*>(p.out.edge_offsets)[G] = I(2 * sizes.args);
        }
        if constexpr (Custom)
            for (u32 k = 0; k < c->custom.num_collections && !c->declared; ++k)
                custom->collections[k].offsets[G] = I(words[k]);
    }
    if (p.relation_major)
        for (u64 s = u64(blockIdx.x) * k_block + threadIdx.x; s < G * R; s += u64(gridDim.x) * k_block)
        {
            out.relation_offsets[s] = I(positions.tuples_before(s));
            out.relation_arg_offsets[s] = I(positions.args(s, u32(s / G)));
        }
    const u32 lanes = p.structured_lanes;
    const bool first_lane = threadIdx.x % lanes == 0;
    if ((!Custom || Lanes == 1) && !first_lane)
        return;
    const u64 gi = (u64(blockIdx.x) * k_block + threadIdx.x) / lanes;
    if (gi >= G)
        return;
    const u64 g = p.order ? p.order[gi] : gi;
    RowView r;
    ed::HorizonGraph h;
    if (!structured_row<Family>(p, g, r, h))
        return;
    u32* rank = reinterpret_cast<u32*>(shared_bytes + (p.relation_major ? align8(R * 8) : 0)) +
                (threadIdx.x / lanes) * p.context.num_virtual;
    const u32* counts = p.cell_counts + g * p.cell_stride;
    const u64 entity = totals.get(g), target = totals.get(row + g) - totals.get(row);
    if (first_lane)
    {
        p.out.task_ids[g] = i32(r.instance);
        entity_offsets[g] = I(entity);
    }
    const u64 tuple = p.relation_major ? 0 : totals.get(2 * row + g) - totals.get(2 * row);
    const u64 arg = p.relation_major ? 0 : totals.get(3 * row + g) - totals.get(3 * row);
    if constexpr (Custom)
    {
        // the graph's first entry in each collection's arrays: its collection row less the row's sentinel
        u64 collection_positions[k_custom_collections], collection_base[k_custom_collections];
        for (u32 k = 0; k < c->custom.num_collections; ++k)
        {
            const u64 at = collection_at + k * row;
            collection_positions[k] = totals.get(at + g) - totals.get(at);
        }
        fill_levels(p, r, g);
        const ed::SpecCall* call = &custom->call;
        [[maybe_unused]] ed::SpecCall linked;
        if constexpr (Family == KernelFamily::Links)
        {
            linked = *call;
            linked.action_offsets = p.actions.offsets;
            linked.links = link_tables_at(p, *c, b->word, g);
            call = &linked;
        }
        const u32* custom_counts = counts + c->custom_counts;
        ed::GraphTotals t =
            ed::totals_from_counts<Rows, Nodes>(r.v, r.in, [&](u32 i, const ed::Cell&) { return counts[i]; });
        constexpr bool Sets = writes_node_sets(Family);
        u64* node_first = Sets ? c->node_first + g * c->custom.num_node_cells : nullptr;
        const ed::CustomTotals own =
            ed::custom_totals_from_counts<Rows, Sets>(t, *call, r.instance, r.source, custom_counts);
        // the graph's native entities, before its collections' and own targets (the entity row counts all of them)
        t.entities = totals.get(g + 1) - entity - own.entities;
        const u64 history = p.history_at ? totals.get(p.history_at + g) - totals.get(p.history_at) : 0;
        // direct calls: a generic lambda around them keeps the frames of both layouts apart (twice the stack)
        using Group = std::conditional_t<(Lanes > 1), LaneGroup<Lanes>, ed::SoloGroup>;
        if (p.relation_major)
            ed::fill_graph_custom<I, Rows, true, Nodes, Sets>(
                Group{}, r.v, r.in, *call, r.instance, g, r.source, 0, 0, entity, t, out, custom->collections,
                collection_positions, collection_base, target, rank, counts, custom_counts, history, positions,
                node_first);
        else
            ed::fill_graph_custom<I, Rows, false, Nodes, Sets>(
                Group{}, r.v, r.in, *call, r.instance, g, r.source, tuple, arg, entity, t, out,
                custom->collections, collection_positions, collection_base, target, rank, counts, custom_counts,
                history, ed::ArrayArgPositions<I>{out}, node_first);
        return;
    }
    if (Family != KernelFamily::HorizonNodes && (!k_horizons<Family> || !p.horizon_mode))
    {
        fill_levels(p, r, g);
        const ed::GraphTotals t =
            ed::totals_from_counts<Rows, Nodes>(r.v, r.in, [&](u32 i, const ed::Cell&) { return counts[i]; });
        const u64 history = p.history_at ? totals.get(p.history_at + g) - totals.get(p.history_at) : 0;
        const u64 numeric = p.numeric_at ? totals.get(p.numeric_at + g) - totals.get(p.numeric_at) : 0;
        if (p.relation_major)
            ed::fill_graph_positioned<I, ScanPositions, Rows, Nodes>(r.v, r.in, g, entity, t, out, positions, target,
                                                                     rank, counts, history);
        else
            ed::fill_graph<I, Rows, true, Nodes>(r.v, r.in, g, tuple, arg, entity, t, out, target, rank, counts,
                                                 history, numeric);
        if (p.simple)
        {
            if (p.relation_major)
                fill_simple<I, true, Rows>(ed::SoloGroup{}, p, r, g, t, out, positions, entity, tuple, arg, counts);
            else
                fill_simple<I, false, Rows>(ed::SoloGroup{}, p, r, g, t, out, positions, entity, tuple, arg, counts);
        }
        return;
    }
    const ed::CellList list = horizon_cells(r);
    auto sink = [](u32, const ed::Cell&, u32) {};
    const ed::GraphTotals t = ed::horizon_count_graph<Nodes>(r.v, h, list, rank, sink);
    const ed::HorizonEntities entities = ed::horizon_entities(r.v, h, t, entity);
    ed::fill_horizon_entities<I>(r.v, h, entities, g, target, u32(t.targets) - ed::horizon_state_targets(h), out);
    [[maybe_unused]] ed::CellList nodes{};
    [[maybe_unused]] ed::HorizonNodeFirsts literals;
    if constexpr (Nodes)
    {
        nodes = ed::horizon_node_cells(r.v, h, list);
        ed::fill_horizon_goal_nodes<I>(r.v, h, entities, list, target, out);
    }
    if (r.v.num_virtual)
    {
        ed::horizon_virtual_ranks(r.v, list, counts, rank);
        ed::fill_virtual_entities<I>(r.v, ed::EntityBlocks{0, 0, 0, 0, 0, entities.virtuals}, rank, out);
    }
    u64 tuples = tuple, args = arg;
    u32 cell = 0;
    for (u32 relation = 0; relation < R; ++relation)
    {
        const u64 segment = ed::cell_segment(p.relation_major, g, relation, G, u32(R));
        if (!p.relation_major)
        {
            out.relation_offsets[segment] = I(tuples);
            out.relation_arg_offsets[segment] = I(args);
        }
        u32 n = 0;
        if (cell < list.count && list.cells[cell].relation == relation)
        {
            const ed::Cell& c = list.cells[cell++];
            u64 predicate = ed::k_no_entity;
            if (r.v.num_virtual)
            {
                const u32 q = r.v.relation_virtual[relation];
                if (q != ed::k_no_virtual && rank[q] != ed::k_no_virtual)
                    predicate = entities.virtuals + rank[q];
            }
            const u64 at = p.relation_major ? positions.args(segment, relation) : args;
            I* const dst = out.relation_args + at;
            if (Nodes && ed::horizon_carries_node(c))
            {
                if constexpr (Nodes)
                    n = ed::fill_horizon_cell<I, true>(c, h, entities, predicate, dst, &nodes.cells[c.node - 1u],
                                                       literals.of(r.v, h, entities, nodes, c.node - 1u));
            }
            else
                n = ed::fill_horizon_cell<I>(c, h, entities, predicate, dst);
            tuples += n;
            args += u64(n) * c.arity;
        }
        if (out.relation_counts)
            out.relation_counts[g * R + relation] = I(n);
    }
}

template<class I, KernelFamily Family>
__global__ void structured_fill_kernel(const EncodeParams params)
{
    extern __shared__ __align__(8) unsigned char shared_bytes[];
    structured_fill<I, Family, false>(live_params(params), static_cast<const CustomBlock*>(nullptr), nullptr, 0,
                                      shared_bytes);
}

/// The fill of a custom launch: the views of its inputs and collections first, in the block's shared memory before the
/// argument table and the predicate scratch; each graph by a group of `Lanes` lanes.
template<class I, u32 Lanes, KernelFamily Family>
__global__ void custom_fill_kernel(const EncodeParams params, const __grid_constant__ BlockOf<Family> c)
{
    extern __shared__ __align__(8) unsigned char shared_bytes[];
    const CustomCall<I> custom = custom_call<I>(c, shared_bytes);
    const EncodeParams p = live_params(params);
    structured_fill<I, Family, true, Lanes>(p, &c, &custom, collection_rows(p, c.fixed),
                                    shared_bytes + c.fixed.shared_bytes);
}
