#include "capture_scope.hpp"
#include "encoding_collate.hpp"
#include "kernel_library.hpp"
#include "mymyr/cuda/encoding.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/encoding/spec.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace mymyr::cuda
{
namespace
{
[[noreturn]] void invalid(const char* message) { throw std::invalid_argument(std::string("mymyr: encoding: ") + message); }
u64 add(u64 a, u64 b)
{
    if (b > std::numeric_limits<u64>::max() - a)
        throw std::overflow_error("mymyr: encoding: device collation size overflow");
    return a + b;
}
u64 mul(u64 a, u64 b)
{
    if (b && a > std::numeric_limits<u64>::max() / b)
        throw std::overflow_error("mymyr: encoding: device collation size overflow");
    return a * b;
}
u64 aligned(u64 bytes) { return add(bytes, 255) & ~u64{255}; }
/// Resident blocks of the grid-stride count and fill per multiprocessor.
constexpr u32 k_blocks_per_sm = 8;
}
struct DeviceCollator::Impl
{
    ContextPtr context;
    cudaStream_t stream;
    detail::CollationParams params;
    OutputArrays stored;
    DeviceBuffer slices;  // the slices, then each slice's group of collection arrays
    PinnedLease staging;
    Event uploaded;
    bool has_upload = false;
    u64 total_bytes = 0, cell_offset = 0, bad_offset = 0, base_offset = 0, temp_offset = 0;

    Impl(ContextPtr ctx, std::vector<DeviceCollationBatch> batches, cudaStream_t s)
        : context(std::move(ctx)), stream(s ? s : context->stream())
    {
        cudaStreamCaptureStatus capture;
        check(cudaStreamIsCapturing(stream, &capture), "query collation capture");
        if (capture != cudaStreamCaptureStatusNone) invalid("prepare the device collator outside capture");
        if (batches.empty()) invalid("collate needs at least one batch");
        const auto& first = batches.front();
        int sms = 0;
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, context->device()),
              "query the multiprocessors");
        params.grid = static_cast<u32>(std::max(sms, 1)) * k_blocks_per_sm;
        stored = first.stored;
        params.relations = first.relations;
        params.relations_stored = stored.relations;
        params.simple = stored.simple;
        params.index64 = first.index == encoding::IndexType::I64;
        params.relation_major = first.layout == encoding::Layout::Relation;
        params.batches = batches.size();
        params.numeric_relations = first.numeric_relations;
        params.numeric_f64 = stored.numeric_dtype == encoding::NumericDtype::F64;
        params.shared_statics = first.shared_statics;
        params.static_relations = first.static_relations;
        params.instances = first.instances;
        u32 width = 0;  // the arrays of a group of collection arrays
        if (first.program)
        {
            const auto& collections = first.program->collections;
            if (collections.size() > detail::k_collation_collections)
                invalid("collation passes at most 32 collections of a definition");
            params.collections = static_cast<u32>(collections.size());
            for (u32 k = 0; k < params.collections; ++k)
            {
                params.collection_first[k] = width;
                width += 2 + static_cast<u32>(std::min<usize>(collections[k].fields.size(), detail::k_collation_arrays));
                if (width > detail::k_collation_arrays)
                    invalid("collation passes at most 64 arrays of a definition's collections");
            }
            params.collection_first[params.collections] = width;
        }
        const u64 slice_bytes = aligned(mul(batches.size(), sizeof(detail::CollationSlice)));
        const u64 upload_bytes = add(slice_bytes, mul(mul(batches.size(), width), sizeof(const void*)));
        staging = context->lease_pinned(1, upload_bytes);
        auto* host = static_cast<detail::CollationSlice*>(staging.data(0));
        auto* sources = reinterpret_cast<const void**>(static_cast<std::byte*>(staging.data(0)) + slice_bytes);
        for (u64 i = 0; i < batches.size(); ++i)
        {
            const auto& b = batches[i];
            if (b.layout != first.layout) invalid("collate received mixed layouts");
            if (b.index != first.index) invalid("collate received mixed index types");
            if (b.shared_statics != first.shared_statics) invalid("collate received mixed statics");
            if (b.schema_fingerprint != first.schema_fingerprint) invalid("collate received mixed schemas");
            if (b.table_fingerprint != first.table_fingerprint)
                invalid("collate received batches of different tables: their task ids name different instances");
            if (b.stored.numeric != (b.numeric_relations != 0))
                invalid("collate received inconsistent numeric metadata");
            if (b.numeric_relations != first.numeric_relations || b.numeric_relations > b.relations)
                invalid("collate received different numeric_relations");
            if (b.static_relations != first.static_relations || b.instances != first.instances)
                invalid("collate received different static catalogs");
            if (b.shared_statics && (!b.static_sizes || !b.arrays.static_offsets || !b.arrays.static_arg_offsets ||
                (b.static_capacities.instances && !b.arrays.static_task_ids) ||
                (b.static_capacities.args && !b.arrays.static_args) ||
                (b.static_relations && !b.arrays.static_relations)))
                invalid("shared collation needs the source static blocks and their sizes");
            if (b.max_goal_level != first.max_goal_level || b.history != first.history)
                invalid("collate received mixed schemas");
            if (b.stored.history && b.graphs && !b.arrays.history_offsets)
                invalid("collation needs the source history offsets");
            if (!b.stored.history && (b.arrays.history_offsets || b.arrays.history_entity || b.arrays.history_dt))
                invalid("collation history arrays do not match the schema");
            if (b.relations != first.relations || b.stored != first.stored) invalid("collate received different stored arrays");
            if ((b.program != nullptr) != (first.program != nullptr)) invalid("collate received mixed schemas");
            if (b.program && !b.arrays.collections)
                invalid("collation needs the source arrays of the definition's collections");
            for (u32 k = 0; k < params.collections; ++k)
            {
                const encoding::CollectionBuffers& c = b.arrays.collections[k];
                const u32 at = params.collection_first[k], fields = params.collection_first[k + 1] - at - 2;
                if (!c.offsets || (fields && !c.fields))
                    invalid("collation needs the source offsets and fields of every collection of the definition");
                sources[i * width + at] = c.offsets;
                sources[i * width + at + 1] = c.entity;
                for (u32 f = 0; f < fields; ++f)
                    sources[i * width + at + 2 + f] = c.fields[f];
            }
            host[i] = {b, params.graphs};
            params.graphs = add(params.graphs, b.graphs);
        }
        params.cells = stored.relations ? mul(params.graphs, params.relations) : 0;
        (void)add(params.cells, 1);
        cell_offset = aligned(mul(add(params.graphs, 1), sizeof(detail::GraphCounts)));
        bad_offset = add(cell_offset, aligned(mul(add(params.cells, 1), sizeof(detail::CellCounts))));
        base_offset = add(bad_offset, aligned(sizeof(u64) + sizeof(encoding::StaticSizes)));
        temp_offset = add(base_offset, aligned(mul(mul(params.collections, add(batches.size(), 1)), sizeof(u64))));
        params.temp_bytes = detail::collation_scan_bytes(params.graphs, params.cells);
        total_bytes = add(temp_offset, params.temp_bytes);
        slices = DeviceBuffer(context, upload_bytes, stream);
        params.slices = static_cast<const detail::CollationSlice*>(slices.data());
        if (width)
            params.collection_sources =
                reinterpret_cast<const void* const*>(static_cast<std::byte*>(slices.data()) + slice_bytes);
        try
        {
            copy_pinned(slices.data(), host, slices.size(), cudaMemcpyHostToDevice, stream);
            uploaded.record(stream);
            has_upload = true;
        }
        catch (...)
        {
            // Do not recycle pinned staging while a descriptor copy is outstanding.
            cleanup_wait(stream);
            throw;
        }
    }

    ~Impl()
    {
        detail::RelaxedCaptureScope capture_mode;
        // Staging may be recycled only after the descriptor copy has finished.
        if (has_upload)
            cleanup_wait(uploaded);
    }

    void run(int phase, void* scratch, u64 bytes, const DeviceOutput& output) const
    {
        DeviceGuard guard(context->device());
        if (!scratch || bytes < total_bytes || reinterpret_cast<std::uintptr_t>(scratch) % 256)
            invalid("device collation scratch is null, too small, or not aligned to 256 bytes");
        if (!output.sizes) invalid("device collation needs output sizes");
        if (params.shared_statics && !output.static_sizes)
            invalid("shared collation needs output static sizes");
        const auto& static_arrays = output.arrays;
        if (!params.shared_statics &&
            (output.static_sizes || output.static_capacities.instances || output.static_capacities.args ||
             static_arrays.static_task_ids || static_arrays.static_offsets || static_arrays.static_arg_offsets ||
             static_arrays.static_args || static_arrays.static_relations))
            invalid("repeated statics take no static block outputs");
        if (phase != 1)
        {
            const auto& a = output.arrays;
            if (output.capacities.graphs < params.graphs) invalid("collated graphs exceed the output capacity");
            if (!a.entity_offsets || (stored.relations && (!a.relation_offsets || !a.relation_arg_offsets)) ||
                (params.graphs && (!a.task_ids || !a.num_objects)))
                invalid("device collation needs the batch output arrays");
            if (stored.entity_arrays ? (output.capacities.entities && (!a.entity_role || !a.entity_ref))
                                     : (a.entity_role || a.entity_ref))
                invalid("collation entity arrays do not match the schema");
            if (stored.counts ? (params.graphs && params.relations && !a.relation_counts) : bool(a.relation_counts))
                invalid("collation counts do not match the schema");
            if (stored.goal_complete ? (params.graphs && !a.goal_complete) : bool(a.goal_complete))
                invalid("collation goal flags do not match the schema");
            if (bool(a.target_offsets) != stored.targets ||
                (stored.targets ? (output.capacities.targets && (!a.target_entity || !a.target_group))
                                : (a.target_entity || a.target_group)))
                invalid("collation target arrays do not match the schema");
            if (stored.relations && output.capacities.args && !a.relation_args) invalid("collation arguments are null");
            const u64 nodes = encoding::simple_node_capacity(output.capacities.graphs, output.capacities,
                                                             stored.argumentless_relations);
            if (stored.simple && (!a.node_offsets || !a.edge_offsets || (nodes && !a.node_label) ||
                (output.capacities.args && (!a.edge_index || !a.edge_label)) ||
                a.edge_stride < mul(2, output.capacities.args)))
                invalid("collation Simple arrays do not hold the capacities");
            if (stored.numeric ? (output.capacities.numeric && !a.numeric_values) : a.numeric_values != nullptr)
                invalid("collation numeric values do not match the schema");
            if (params.shared_statics && (!a.static_offsets || !a.static_arg_offsets ||
                (output.static_capacities.instances && !a.static_task_ids) ||
                (output.static_capacities.args && !a.static_args) ||
                (params.static_relations && !a.static_relations)))
                invalid("shared collation needs the static output arrays");
            if (bool(a.history_offsets) != stored.history ||
                (stored.history ? (output.capacities.history && (!a.history_entity || !a.history_dt))
                                : (a.history_entity || a.history_dt)))
                invalid("collation history arrays do not match the schema");
            if (params.collections && (!a.collections || !output.collection_capacities))
                invalid("collating a definition's collections needs their output arrays and capacities");
            if (!params.collections && (a.collections || output.collection_capacities))
                invalid("the schema's definition has no collections: collation takes no collection arrays");
        }
        auto p = params;
        auto* base = static_cast<std::byte*>(scratch);
        p.graph_counts = reinterpret_cast<detail::GraphCounts*>(base);
        p.cell_counts = reinterpret_cast<detail::CellCounts*>(base + cell_offset);
        p.bad = reinterpret_cast<u64*>(base + bad_offset);
        p.static_totals = reinterpret_cast<encoding::StaticSizes*>(base + bad_offset + sizeof(u64));
        p.collection_base = reinterpret_cast<u64*>(base + base_offset);
        p.temp = base + temp_offset;
        p.output = output;
        for (u32 k = 0; k < p.collections; ++k)
        {
            p.collection_capacity[k] = ~u64{0};
            if (phase == 1)
                continue;
            const encoding::CollectionBuffers& c = output.arrays.collections[k];
            const u32 at = p.collection_first[k], fields = p.collection_first[k + 1] - at - 2;
            p.collection_capacity[k] = output.collection_capacities[k];
            if (!c.offsets || (p.collection_capacity[k] && (!c.entity || (fields && !c.fields))))
                invalid("collation collection arrays do not hold the capacities");
            p.collection_out[at] = c.offsets;
            p.collection_out[at + 1] = c.entity;
            for (u32 f = 0; f < fields; ++f)
            {
                p.collection_out[at + 2 + f] = c.fields ? c.fields[f] : nullptr;
                if (p.collection_capacity[k] && !c.fields[f])
                    invalid("collation collection arrays do not hold the capacities");
            }
        }
        p.node_capacity = encoding::simple_node_capacity(output.capacities.graphs, output.capacities,
                                                         stored.argumentless_relations);
        check(detail::launch_collation(p, phase, stream), "device collation kernels");
    }
};

DeviceCollator::DeviceCollator(ContextPtr ctx, std::vector<DeviceCollationBatch> batches, cudaStream_t stream)
{
    if (!ctx) invalid("device collate needs a context");
    DeviceGuard guard(ctx->device());
    m_impl = std::make_unique<Impl>(std::move(ctx), std::move(batches), stream);
}
DeviceCollator::~DeviceCollator() = default;
u64 DeviceCollator::graphs() const noexcept { return m_impl->params.graphs; }
u64 DeviceCollator::scratch_bytes() const noexcept { return m_impl->total_bytes; }
void DeviceCollator::encode(void* scratch, u64 bytes, const DeviceOutput& out) const { m_impl->run(0, scratch, bytes, out); }
void DeviceCollator::count(void* scratch, u64 bytes, encoding::FlatSizes* sizes, u64* numeric_size,
                           encoding::StaticSizes* statics) const
{
    DeviceOutput out;
    out.sizes = sizes;
    out.numeric_size = numeric_size;
    out.static_sizes = statics;
    if (m_impl->params.shared_statics)
        out.static_capacities = {~u64{0}, ~u64{0}};
    out.capacities = {graphs(), ~u64{0}, ~u64{0}, ~u64{0}, ~u64{0}, ~u64{0}};
    m_impl->run(1, scratch, bytes, out);
}
void DeviceCollator::fill(void* scratch, u64 bytes, const DeviceOutput& out) const { m_impl->run(2, scratch, bytes, out); }
}

namespace mymyr::cuda::detail
{
u64 collation_scan_bytes(u64 graphs, u64 cells) { return bytes_of(query_collation_scan_bytes(graphs, cells)); }
}  // namespace mymyr::cuda::detail
