// mymyr._core._encoding.DeviceEncoder (CUDA builds only): the native side of mymyr.encoding's device path
// (mymyr/encoding/_device.py), which encodes rows in CUDA memory into torch tensors. The class wraps a
// cuda::DeviceEncoder and its context upload for one FlatRelationEncoder on one device, and runs it on raw device
// pointers that the Python side has checked (dtype, shape, device, contiguity) and keeps alive, on a stream the caller
// names (torch's current stream): in stream order, like torch's own kernels, and without the DLPack imports.
//
// Each stream holds a context acquisition through release(). Capacity calls take caller-owned scratch, which can
// belong to a graph's private allocator pool. Exact calls reuse a workspace and pinned sizes staging per stream.
//
//   encode:        everything on the stream, outputs sized by the capacities: no host synchronization, capturable.
//   encode_exact:  counts, copies the sizes to the host and waits (the one synchronization), has `allocate` make the
//                  outputs of exactly that size, and fills them.

#include "arrays.hpp"
#include "cuda_stream.hpp"
#include "dlpack.hpp"
#include "encoding_call.hpp"
#include "typing.hpp"

#include "mymyr/cuda/encoding.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/encoding/encoder.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace mymyr::python
{
using namespace nb::literals;

std::shared_ptr<const encoding::FlatEncoder> flat_encoder_of(nb::handle obj);  // encoding_bindings.cpp
cuda::ContextPtr any_table_device_context(nb::handle table, nb::handle ctx, int device);  // cuda_bindings.cpp

namespace
{
[[noreturn]] void refuse(const std::string& why) { throw nb::value_error(("mymyr: encoding: " + why).c_str()); }

/// The device pointers and strides of one call's rows, in the order of the tuple that the Python side passes.
struct Rows
{
    u64 graphs = 0;
    std::uintptr_t states = 0;
    u64 state_stride = 0;
    u32 state_words = 0;
    std::uintptr_t task_ids = 0, derived = 0;
    u64 derived_stride = 0;
    std::uintptr_t goal_pos = 0, goal_neg = 0;
    u64 goal_stride = 0;
    u32 goal_words = 0;
    std::uintptr_t goal_derived_pos = 0, goal_derived_neg = 0;
    u64 goal_derived_stride = 0;
    u32 goal_derived_words = 0;
    // the subgoal layers, then the masks of the history: pos, neg, stride, layers, words, derived pos, derived neg,
    // derived stride, derived words; then the history's dt and count
    std::array<std::uintptr_t, 9> subgoals{}, history{};
    std::uintptr_t history_dt = 0, history_count = 0;
    // the expansion rows: offsets, schema, binding, parent, capacity, label width, status, canonical index
    std::array<std::uintptr_t, 8> actions{};
    // the horizon view: node offsets, edge offsets, src, dst, schema, binding, nodes, edges, label width, scratch,
    // scratch words, status (mymyr.encoding._device._ROW_HORIZON and after)
    std::array<std::uintptr_t, 12> horizon{};
    static constexpr usize k_horizon_nodes = 6;
    // the constant literals of the goals, then of the subgoal layers: rows, row stride, capacity, width
    // (mymyr.encoding._device._ROW_CONSTANTS and after)
    std::array<std::uintptr_t, 4> goal_constants{}, subgoal_constants{};
    // the actions of the history steps: schema, binding, binding width (mymyr.encoding._device._ROW_HISTORY_ACTIONS)
    std::uintptr_t history_action_schema = 0, history_action_binding = 0, history_action_width = 0;
    // the previous states, then their derived words (mymyr.encoding._device._ROW_PREVIOUS and after); the previous
    // states are as wide as the states
    std::uintptr_t previous = 0;
    u64 previous_stride = 0;
    std::uintptr_t previous_derived = 0;
    u64 previous_derived_stride = 0;
    // the states that the expansion rows lead to: words, stride, width, derived words, their stride
    // (mymyr.encoding._device._ROW_AFTER)
    std::array<std::uintptr_t, 5> after{};
    // the rows the scratch covers: the graphs, or every node of a horizon view
    [[nodiscard]] u64 input_rows() const noexcept
    {
        return horizon[0] ? std::max<u64>(graphs, horizon[k_horizon_nodes]) : graphs;
    }
};
constexpr usize k_row_fields = 75;

Rows rows_of(const std::vector<std::uintptr_t>& v)
{
    if (v.size() != k_row_fields)
        throw nb::value_error(("mymyr: expected " + std::to_string(k_row_fields) + " row fields").c_str());
    Rows r;
    usize i = 0;
    r.graphs = v[i++];
    r.states = v[i++];
    r.state_stride = v[i++];
    r.state_words = static_cast<u32>(v[i++]);
    r.task_ids = v[i++];
    r.derived = v[i++];
    r.derived_stride = v[i++];
    r.goal_pos = v[i++];
    r.goal_neg = v[i++];
    r.goal_stride = v[i++];
    r.goal_words = static_cast<u32>(v[i++]);
    r.goal_derived_pos = v[i++];
    r.goal_derived_neg = v[i++];
    r.goal_derived_stride = v[i++];
    r.goal_derived_words = static_cast<u32>(v[i++]);
    for (auto* layers : {&r.subgoals, &r.history})
        for (std::uintptr_t& field : *layers)
            field = v[i++];
    r.history_dt = v[i++];
    r.history_count = v[i++];
    for (auto& field : r.actions)
        field = v[i++];
    for (auto& field : r.horizon)
        field = v[i++];
    for (auto* constants : {&r.goal_constants, &r.subgoal_constants})
        for (std::uintptr_t& field : *constants)
            field = v[i++];
    r.history_action_schema = v[i++];
    r.history_action_binding = v[i++];
    r.history_action_width = v[i++];
    r.previous = v[i++];
    r.previous_stride = v[i++];
    r.previous_derived = v[i++];
    r.previous_derived_stride = v[i++];
    for (auto& field : r.after)
        field = v[i++];
    return r;
}

template<class T>
T* ptr(std::uintptr_t p)
{
    return reinterpret_cast<T*>(p);
}

encoding::ConstantInput constants_of(const std::array<std::uintptr_t, 4>& f)
{
    return {ptr<const i32>(f[0]), f[1], static_cast<u32>(f[2]), static_cast<u32>(f[3])};
}

encoding::LayerInput layers_of(const std::array<std::uintptr_t, 9>& f)
{
    encoding::LayerInput l;
    l.pos = ptr<const u64>(f[0]);
    l.neg = ptr<const u64>(f[1]);
    l.stride = f[2];
    l.layers = static_cast<u32>(f[3]);
    l.words = static_cast<u32>(f[4]);
    l.derived_pos = ptr<const u64>(f[5]);
    l.derived_neg = ptr<const u64>(f[6]);
    l.derived_stride = f[7];
    l.derived_words = static_cast<u32>(f[8]);
    return l;
}

cuda::DeviceEncodeInput input_of(const Rows& r, u32 numeric_words = 0)
{
    cuda::DeviceEncodeInput in;
    in.graphs = r.graphs;
    in.states = ptr<const u64>(r.states);
    in.state_stride = r.state_stride;
    if (r.state_words < numeric_words) refuse("the state row is narrower than its numeric words");
    in.state_words = r.state_words - numeric_words;
    in.numeric_words = numeric_words;
    in.task_ids = ptr<const i32>(r.task_ids);
    in.derived = ptr<const u64>(r.derived);
    in.derived_stride = r.derived_stride;
    in.previous = ptr<const u64>(r.previous);
    in.previous_stride = r.previous_stride;
    in.previous_derived = ptr<const u64>(r.previous_derived);
    in.previous_derived_stride = r.previous_derived_stride;
    in.goal_pos = ptr<const u64>(r.goal_pos);
    in.goal_neg = ptr<const u64>(r.goal_neg);
    in.goal_stride = r.goal_stride;
    in.goal_words = r.goal_words;
    in.goal_derived_pos = ptr<const u64>(r.goal_derived_pos);
    in.goal_derived_neg = ptr<const u64>(r.goal_derived_neg);
    in.goal_derived_stride = r.goal_derived_stride;
    in.goal_derived_words = r.goal_derived_words;
    in.goal_constants = constants_of(r.goal_constants);
    in.subgoals = layers_of(r.subgoals);
    in.subgoal_constants = constants_of(r.subgoal_constants);
    in.history.masks = layers_of(r.history);
    in.history.dt = ptr<const i32>(r.history_dt);
    in.history.count = ptr<const i32>(r.history_count);
    in.history.action_schema = ptr<const i32>(r.history_action_schema);
    in.history.action_binding = ptr<const i32>(r.history_action_binding);
    in.history.action_width = static_cast<u32>(r.history_action_width);
    const auto& a = r.actions;
    in.actions = {ptr<const i32>(a[0]), ptr<const i32>(a[1]), ptr<const i32>(a[2]), ptr<const i32>(a[3]),
                  a[4], static_cast<u32>(a[5]), ptr<const u32>(a[6]), ptr<const i32>(a[7])};
    const auto& after = r.after;
    in.after = {ptr<const u64>(after[0]), after[1], static_cast<u32>(after[2]), ptr<const u64>(after[3]), after[4]};
    const auto& h = r.horizon;
    in.horizon = {ptr<const i32>(h[0]), ptr<const i32>(h[1]), ptr<const i32>(h[2]), ptr<const i32>(h[3]),
                  ptr<const i32>(h[4]), ptr<const i32>(h[5]), h[6], h[7], static_cast<u32>(h[8]),
                  ptr<u32>(h[9]), h[10], ptr<const u32>(h[11])};
    return in;
}

/// The destination arrays, in the order of encoding._device: task_ids, num_objects, entity_offsets, entity_role,
/// entity_ref, relation_counts, relation_offsets, relation_arg_offsets, relation_args, goal_complete, target_offsets,
/// target_entity, target_group, history_offsets, history_entity, history_dt, the five Simple arrays (node_offsets,
/// node_label, edge_offsets, edge_index, edge_label), numeric_values, the five static arrays (static_task_ids,
/// static_offsets, static_arg_offsets, static_args, static_relations), static_sizes, sizes, then the three private
/// relation arrays of a Simple-only fill and the edge_index row stride (0: the array is absent or has no entries). With
/// numeric values the sizes are followed by the numeric value count.
constexpr usize k_output_fields = 33;

/// The inputs of a custom schema's definition (`program`) from the device arrays of a call, one list per input: its
/// words, width, count, objects, rows, head, items, offsets and first, then per column of rows its parts: the array of
/// a column of int32 values, references or objects, signed masks as their positive, negative, derived positive and
/// derived negative masks (0: none) and the words of an item's masks and derived masks, a tagged binding as its
/// schemas, bindings and binding width, states as their words, derived words (0: none) and the widths of both. An input that is
/// not given and a plain list of objects have their nine entries alone. Rows given by their offsets (int32 [N + 1])
/// have the rows of all graphs as `rows` or `items`.
constexpr usize k_input_fields = 9;
struct SpecInputs
{
    std::vector<encoding::InputArrays> inputs;
    std::vector<std::vector<const i32*>> fields;
    std::vector<std::vector<encoding::StateColumn>> states;
};
SpecInputs spec_inputs_of(const encoding::SpecProgram* program, const std::vector<std::vector<std::uintptr_t>>& v)
{
    SpecInputs out;
    out.inputs.resize(v.size());
    out.fields.resize(v.size());
    out.states.resize(v.size());
    for (usize k = 0; k < v.size(); ++k)
    {
        const std::vector<std::uintptr_t>& f = v[k];
        if (f.size() < k_input_fields)
            refuse("expected " + std::to_string(k_input_fields) + " fields per input of the definition");
        encoding::InputArrays& a = out.inputs[k];
        a.words = ptr<const u64>(f[0]);
        a.width = static_cast<u32>(f[1]);
        a.stride = f[1];
        a.count = ptr<const i32>(f[2]);
        a.objects = ptr<const i32>(f[3]);
        a.rows = f[4];
        a.head = ptr<const i32>(f[5]);
        a.items = f[6];
        a.offsets = ptr<const i32>(f[7]);
        a.first = ptr<const i32>(f[8]);
        if (f.size() == k_input_fields)
            continue;
        if (!program || k >= program->inputs.size())
            refuse("expected the columns of rows of the definition");
        usize at = k_input_fields;
        const auto next = [&]
        {
            if (at >= f.size())
                refuse("expected the parts of every column of rows of the definition");
            return f[at++];
        };
        for (const encoding::SpecProgram::Field& field : program->inputs[k].fields)
            switch (field.type)
            {
            case encoding::FieldType::I32:
            case encoding::FieldType::Ref:
            case encoding::FieldType::Objects: out.fields[k].push_back(ptr<const i32>(next())); break;
            case encoding::FieldType::States:
            {
                out.fields[k].push_back(nullptr);
                out.states[k].resize(program->inputs[k].fields.size());
                encoding::StateColumn& c = out.states[k][out.fields[k].size() - 1];
                c.words = ptr<const u64>(next());
                c.derived = ptr<const u64>(next());
                c.width = static_cast<u32>(next());
                c.stride = c.width;
                c.derived_width = static_cast<u32>(next());
                c.derived_stride = c.derived_width;
                break;
            }
            case encoding::FieldType::SignedMasks:
                out.fields[k].push_back(nullptr);
                a.masks.pos = ptr<const u64>(next());
                a.masks.neg = ptr<const u64>(next());
                a.masks.derived_pos = ptr<const u64>(next());
                a.masks.derived_neg = ptr<const u64>(next());
                a.masks.words = static_cast<u32>(next());
                a.masks.derived_words = static_cast<u32>(next());
                a.masks.layers = static_cast<u32>(a.items);
                a.masks.stride = a.items * a.masks.words;
                a.masks.derived_stride = a.items * a.masks.derived_words;
                break;
            case encoding::FieldType::TaggedBinding:
                out.fields[k].push_back(nullptr);
                a.schema = ptr<const i32>(next());
                a.binding = ptr<const i32>(next());
                a.binding_width = static_cast<u32>(next());
                break;
            }
        if (at != f.size())
            refuse("expected the parts of every column of rows of the definition");
        if (!out.fields[k].empty())
            a.fields = out.fields[k].data();
        if (!out.states[k].empty())
            a.states = out.states[k].data();
    }
    return out;
}

/// The collections of a custom schema's definition in the outputs of a call, one list per collection: its offsets and
/// entity arrays, then its fields, with the capacity of each collection.
struct SpecCollections
{
    std::vector<encoding::CollectionBuffers> buffers;
    std::vector<std::vector<i32*>> fields;
    std::vector<u64> capacities;
};
SpecCollections spec_collections_of(const std::vector<std::vector<std::uintptr_t>>& v, std::vector<u64> capacities)
{
    if (capacities.size() != v.size())
        refuse("expected a capacity per collection of the definition");
    SpecCollections out;
    out.buffers.resize(v.size());
    out.fields.resize(v.size());
    out.capacities = std::move(capacities);
    for (usize k = 0; k < v.size(); ++k)
    {
        const std::vector<std::uintptr_t>& f = v[k];
        if (f.size() < 2)
            refuse("expected the offsets and entity of each collection of the definition");
        out.buffers[k].offsets = ptr<void>(f[0]);
        out.buffers[k].entity = ptr<void>(f[1]);
        for (usize j = 2; j < f.size(); ++j)
            out.fields[k].push_back(ptr<i32>(f[j]));
        out.buffers[k].fields = out.fields[k].data();
    }
    return out;
}

/// Binds the definition's inputs and collections of a call to `in` and `out`, the numeric size word (if any) after the
/// collections' size words.
void bind_spec(cuda::DeviceEncodeInput& in, cuda::DeviceOutput& out, const SpecInputs& inputs,
               const SpecCollections* collections)
{
    if (!inputs.inputs.empty())
    {
        in.inputs = inputs.inputs.data();
        in.num_inputs = static_cast<u32>(inputs.inputs.size());
    }
    if (collections && !collections->buffers.empty())
    {
        out.arrays.collections = collections->buffers.data();
        out.collection_capacities = collections->capacities.data();
        if (out.numeric_size)
            out.numeric_size = reinterpret_cast<u64*>(out.sizes + 1) + collections->buffers.size();
    }
}
/// The counts an exact encoding or collation reads back in one transfer.
struct CountedSizes
{
    encoding::FlatSizes flat;
    u64 numeric = 0;
    encoding::StaticSizes statics;
};
/// allocate(entities, tuples, args, targets, history, numeric, flags, static_instances, static_tuples, static_args,
/// collections) with the collections' entities; the returned outputs end with each collection's arrays (offsets, entity
/// and fields)
using ExactAllocation = std::function<std::vector<std::uintptr_t>(u64, u64, u64, u64, u64, u64, u32, u64, u64, u64,
                                                                  std::vector<u64>)>;
/// The arrays of each collection of `program` (none: no collections) in `outputs` from entry `at` on: per collection
/// its offsets, entity and fields.
std::vector<std::vector<std::uintptr_t>> collection_arrays(const encoding::SpecProgram* program,
                                                           const std::vector<std::uintptr_t>& outputs, usize at)
{
    std::vector<std::vector<std::uintptr_t>> collections;
    for (usize k = 0; program && k < program->collections.size(); ++k)
    {
        const usize width = 2 + program->collections[k].fields.size();
        if (outputs.size() < at + width)
            refuse("expected the arrays of every collection of the definition");
        collections.emplace_back(outputs.begin() + static_cast<std::ptrdiff_t>(at),
                                 outputs.begin() + static_cast<std::ptrdiff_t>(at + width));
        at += width;
    }
    return collections;
}
/// The definition of a custom schema whose definition has collections, else null.
const encoding::SpecProgram* collections_program(const encoding::EncodingSchema& schema)
{
    return schema.custom() && !schema.spec()->collections.empty() ? schema.spec().get() : nullptr;
}

cuda::DeviceOutput output_of(const std::vector<std::uintptr_t>& v, const encoding::BatchShape& capacities,
                              bool numeric = false, const encoding::StaticShape& statics = {})
{
    if (v.size() != k_output_fields)
        throw nb::value_error(("mymyr: expected " + std::to_string(k_output_fields) + " output fields").c_str());
    cuda::DeviceOutput out;
    encoding::FlatBuffers& a = out.arrays;
    a.task_ids = ptr<i32>(v[0]);
    a.num_objects = ptr<void>(v[1]);
    a.entity_offsets = ptr<void>(v[2]);
    a.entity_role = ptr<u8>(v[3]);
    a.entity_ref = ptr<void>(v[4]);
    a.relation_counts = ptr<void>(v[5]);
    a.relation_offsets = ptr<void>(v[6]);
    a.relation_arg_offsets = ptr<void>(v[7]);
    a.relation_args = ptr<void>(v[8]);
    a.goal_complete = ptr<u8>(v[9]);
    a.target_offsets = ptr<void>(v[10]);
    a.target_entity = ptr<void>(v[11]);
    a.target_group = ptr<u8>(v[12]);
    a.history_offsets = ptr<void>(v[13]);
    a.history_entity = ptr<void>(v[14]);
    a.history_dt = ptr<i32>(v[15]);
    a.node_offsets = ptr<void>(v[16]);
    a.node_label = ptr<i32>(v[17]);
    a.edge_offsets = ptr<void>(v[18]);
    a.edge_index = ptr<void>(v[19]);
    a.edge_label = ptr<i32>(v[20]);
    a.numeric_values = ptr<void>(v[21]);
    a.static_task_ids = ptr<i32>(v[22]);
    a.static_offsets = ptr<void>(v[23]);
    a.static_arg_offsets = ptr<void>(v[24]);
    a.static_args = ptr<void>(v[25]);
    a.static_relations = ptr<void>(v[26]);
    out.static_sizes = ptr<encoding::StaticSizes>(v[27]);
    out.static_capacities = statics;
    out.sizes = ptr<encoding::FlatSizes>(v[28]);
    if (numeric && out.sizes) out.numeric_size = reinterpret_cast<u64*>(out.sizes + 1);
    out.scratch_relation_offsets = ptr<void>(v[29]);
    out.scratch_relation_arg_offsets = ptr<void>(v[30]);
    out.scratch_relation_args = ptr<void>(v[31]);
    a.edge_stride = v[32];
    out.capacities = capacities;
    return out;
}

bool capturing(int device, cudaStream_t stream)
{
    cuda::DeviceGuard guard(device);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cuda::check(cudaStreamIsCapturing(stream, &status), "cudaStreamIsCapturing");
    return status != cudaStreamCaptureStatusNone;
}

/// What the encoder keeps for one stream.
struct StreamSlot
{
    std::mutex mutex;  // one call at a time: the calls share the scratch (and count and fill share its totals)
    std::optional<cuda::EncodingAcquisition> context;
    std::optional<cuda::EncodingWorkspace> held;
    std::shared_ptr<cuda::DeviceBuffer> sizes;  // the FlatSizes of a count
    cuda::PinnedLease staging;                  // its host copy
    cuda::LinkScratch links;                    // what `held` has beside its shape
    u64 reservations = 0;
    u64 syncs = 0;
};

class DeviceEncoderHandle
{
public:
    DeviceEncoderHandle(nb::handle encoder, int device, nb::handle ctx) : m_device(device)
    {
        m_encoder = flat_encoder_of(encoder);
        m_instances = m_encoder->table().size();
        cuda::ContextPtr c = any_table_device_context(nb::getattr(encoder, "table"), ctx, device);
        if (c->device() != device)
            refuse("the context is on cuda:" + std::to_string(c->device()) + ", not cuda:" + std::to_string(device));
        nb::gil_scoped_release release;
        m_device_encoder = std::make_unique<cuda::DeviceEncoder>(std::move(c), m_encoder);
    }
    ~DeviceEncoderHandle()
    {
        try
        {
            m_slots.clear();
        }
        catch (...)
        {
        }
    }
    DeviceEncoderHandle(const DeviceEncoderHandle&) = delete;
    DeviceEncoderHandle& operator=(const DeviceEncoderHandle&) = delete;

    [[nodiscard]] int device() const noexcept { return m_device; }

    void build_space_horizons(std::intptr_t stream, const std::vector<std::uintptr_t>& inputs,
                              const std::vector<std::uintptr_t>& outputs, u32 states, u64 edges, u32 words,
                              u32 label_width, u32 graphs, u32 depth, u32 limit, bool truncate, u64 scratch_bytes)
    {
        if (inputs.size() != 6 || outputs.size() != 9)
            refuse("the state-space horizon builder needs six input arrays and nine output arrays");
        const cuda::DeviceHorizonSpace space{ptr<const u64>(inputs[0]), ptr<const u64>(inputs[1]),
            ptr<const u32>(inputs[2]), ptr<const u32>(inputs[3]), ptr<const u32>(inputs[4]), states, words, label_width, edges};
        const cuda::DeviceSpaceHorizonBuild out{ptr<const i32>(inputs[5]), graphs, depth, limit, truncate,
            ptr<u64>(outputs[0]), ptr<i32>(outputs[1]), ptr<i32>(outputs[2]), ptr<i32>(outputs[3]),
            ptr<i32>(outputs[4]), ptr<i32>(outputs[5]), ptr<i32>(outputs[6]), ptr<void>(outputs[7]), scratch_bytes, ptr<u8>(outputs[8])};
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        cuda::build_space_horizons(space, out, cuda_stream(stream));
    }

    void build_horizon(std::intptr_t stream, const std::vector<std::uintptr_t>& row_fields,
                       std::uintptr_t children, u64 child_stride, const std::vector<std::uintptr_t>& outputs,
                       bool merge, std::uintptr_t scratch, u64 scratch_bytes)
    {
        if (outputs.size() != 6)
            refuse("the horizon builder needs nodes, node offsets, sources, destinations, schemas and bindings");
        const auto in = input_of(rows_of(row_fields));
        const cuda::DeviceHorizonBuild out{ptr<u64>(outputs[0]), ptr<i32>(outputs[1]), ptr<i32>(outputs[2]),
                                            ptr<i32>(outputs[3]), merge,              ptr<i32>(outputs[4]),
                                            ptr<i32>(outputs[5]), ptr<void>(scratch), scratch_bytes};
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        cuda::build_depth_one_horizon(in, ptr<const u64>(children), child_stride, out, cuda_stream(stream));
    }

    void append(std::intptr_t stream, const std::vector<std::uintptr_t>& source,
                const std::vector<std::uintptr_t>& ring, std::uintptr_t status)
    {
        const auto in = input_of(rows_of(source), m_encoder->table().numeric_words());
        const auto dst = input_of(rows_of(ring), m_encoder->table().numeric_words());
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        check_rows(rows_of(source));
        cuda::append_rows(in, dst, ptr<u64>(status), cuda_stream(stream));
    }

    void clear(std::intptr_t stream, std::uintptr_t status, u64 capacity)
    {
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        cuda::clear_rows(ptr<u64>(status), capacity, cuda_stream(stream));
    }

    /// `inputs`: the ring's arrays of the inputs of a custom schema's definition, read at each live row's ring row;
    /// `collections` and the capacities after the eight: the output arrays and capacity of each of its collections.
    void flush(std::intptr_t stream, const std::vector<std::uintptr_t>& ring, std::uintptr_t status,
               const std::vector<std::uintptr_t>& outputs, const std::vector<u64>& capacities,
               std::uintptr_t graphs, std::uintptr_t scratch, u64 bytes, bool zero_unused,
               const std::vector<std::vector<std::uintptr_t>>& inputs,
               const std::vector<std::vector<std::uintptr_t>>& collections)
    {
        if (capacities.size() != 8 + collections.size())
            refuse("expected eight capacities and one per collection");
        const SpecInputs spec_inputs = spec_inputs_of(m_encoder->schema().spec().get(), inputs);
        const SpecCollections spec_collections =
            spec_collections_of(collections, std::vector<u64>(capacities.begin() + 8, capacities.end()));
        auto in = input_of(rows_of(ring), m_encoder->table().numeric_words());
        in.graphs_device = ptr<const i64>(status) + 1;
        in.row_start = ptr<const u64>(status);
        in.dropped = ptr<const u64>(status) + 2;
        in.row_capacity = in.graphs;
        auto out = output_of(outputs, {capacities[0], capacities[1], capacities[2], capacities[3], capacities[4], capacities[5]},
                             numeric(), {capacities[6], capacities[7]});
        out.graphs = ptr<u64>(graphs);
        out.zero_unused = zero_unused;
        bind_spec(in, out, spec_inputs, &spec_collections);
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        const auto slot = slot_of(stream);
        std::lock_guard lock(slot->mutex);
        ensure_context(*slot, cuda_stream(stream));
        m_device_encoder->encode(*slot->context, ptr<void>(scratch), bytes, {in.graphs, 0, 0, 0}, in, out);
        cuda::finish_rows(ptr<u64>(status), in.graphs, cuda_stream(stream));
    }

    /// Makes the stream's workspace hold batches of up to `graphs` graphs. Not during a capture.
    void reserve(std::intptr_t stream, u64 graphs)
    {
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        const auto slot = slot_of(stream);
        std::lock_guard lock(slot->mutex);
        ensure(*slot, cuda_stream(stream), graphs, {});
    }

    /// Frees the exact workspace and acquisition of `stream`, or of every stream when absent.
    void release(std::optional<std::intptr_t> stream)
    {
        nb::gil_scoped_release release;
        std::map<cudaStream_t, std::shared_ptr<StreamSlot>> dropped;
        {
            std::lock_guard lock(m_mutex);
            if (stream)
            {
                const auto it = m_slots.find(cuda_stream(*stream));
                if (it != m_slots.end())
                {
                    dropped.emplace(it->first, std::move(it->second));
                    m_slots.erase(it);
                }
            }
            else
                dropped.swap(m_slots);
        }
        for (auto& [s, slot] : dropped)
        {
            std::lock_guard lock(slot->mutex);
            slot->held.reset();
            slot->links = {};
            m_device_encoder->release(s);
        }
    }

    /// The graphs reserved on a stream, the bytes of its scratch, the reservations made and the host waits so far.
    [[nodiscard]] std::vector<u64> state(std::intptr_t stream) const
    {
        nb::gil_scoped_release release;  // an exact encode allocates its arrays in Python under the slot's lock
        std::shared_ptr<StreamSlot> slot;
        {
            std::lock_guard lock(m_mutex);
            const auto it = m_slots.find(cuda_stream(stream));
            if (it != m_slots.end())
                slot = it->second;
        }
        if (!slot)
            return {0, 0, 0, 0};
        std::lock_guard lock(slot->mutex);
        return {slot->held ? slot->held->shape().graphs : 0, slot->held ? slot->held->scratch_bytes() : 0, slot->reservations,
                slot->syncs};
    }

    void literal_slots(std::intptr_t stream, u64 count, u32 width,
                       const std::vector<std::uintptr_t>& inputs, const std::vector<std::uintptr_t>& outputs)
    {
        if (inputs.size() != 3 || outputs.size() != 3) refuse("expected three literal inputs and outputs");
        const cuda::DeviceLiteralInput in{count, width, ptr<const i32>(inputs[0]), ptr<const i32>(inputs[1]),
                                          ptr<const i32>(inputs[2])};
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        const auto slot = slot_of(stream);
        std::lock_guard lock(slot->mutex);
        ensure_context(*slot, cuda_stream(stream));
        cuda::literal_slots(*slot->context, in, ptr<u8>(outputs[0]), ptr<i32>(outputs[1]), ptr<u64>(outputs[2]));
    }

    void literal_masks(std::intptr_t stream, u64 count, u32 width, u32 rows, u32 layers,
                       const std::vector<std::uintptr_t>& inputs, const std::vector<std::uintptr_t>& outputs)
    {
        if (inputs.size() != 6 || outputs.size() != 6) refuse("expected six literal inputs and outputs");
        const cuda::DeviceLiteralInput in{count, width, ptr<const i32>(inputs[0]), ptr<const i32>(inputs[1]),
                                          ptr<const i32>(inputs[2])};
        const cuda::DeviceLiteralPlacement placement{ptr<const u8>(inputs[3]), ptr<const i32>(inputs[4]),
                                                     ptr<const i32>(inputs[5]), rows, layers};
        const cuda::DeviceLiteralMasks out{ptr<u64>(outputs[0]), ptr<u64>(outputs[1]), ptr<u64>(outputs[2]),
                                          ptr<u64>(outputs[3]), ptr<u32>(outputs[4]), ptr<u64>(outputs[5]),
                                          m_encoder->table().words(), m_encoder->table().derived_words()};
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        const auto slot = slot_of(stream);
        std::lock_guard lock(slot->mutex);
        ensure_context(*slot, cuda_stream(stream));
        cuda::literal_masks(*slot->context, in, placement, out);
    }

    /// Scratch bytes for these rows and this stream's acquired generation. No workspace reservation. `row_fields` and
    /// `inputs`: the call (or the ring) that the scratch is for, of a schema whose definition has inputs or reads the
    /// states after the actions (empty: another).
    u64 scratch_bytes(std::intptr_t stream, u64 graphs, bool derived, const std::vector<std::uintptr_t>& row_fields,
                      const std::vector<std::vector<std::uintptr_t>>& inputs)
    {
        cuda::LinkScratch links;
        if (!row_fields.empty())
        {
            const SpecInputs spec_inputs = spec_inputs_of(m_encoder->schema().spec().get(), inputs);
            links = links_of(rows_of(row_fields), spec_inputs);
        }
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        const auto slot = slot_of(stream);
        std::lock_guard lock(slot->mutex);
        ensure_context(*slot, cuda_stream(stream));
        return m_device_encoder->scratch_bytes(*slot->context, cuda::BatchShape{graphs, 0, 0, 0, 0},
                                               derived ? cuda::DerivedWords::Supplied : cuda::DerivedWords::Evaluated,
                                               links);
    }

    /// Encodes with caller-owned scratch. Its owner keeps it alive until the stream or captured graph is done.
    void encode(std::intptr_t stream, const std::vector<std::uintptr_t>& row_fields,
                const std::vector<std::uintptr_t>& outputs, const std::vector<u64>& capacities,
                std::uintptr_t scratch, u64 bytes, std::uintptr_t graph_count,
                const std::vector<std::vector<std::uintptr_t>>& inputs,
                const std::vector<std::vector<std::uintptr_t>>& collections)
    {
        if (capacities.size() != 8 + collections.size())
            throw nb::value_error("mymyr: expected eight capacities and one per collection");
        const Rows rows = rows_of(row_fields);
        const encoding::BatchShape caps{capacities[0], capacities[1], capacities[2], capacities[3], capacities[4], capacities[5]};
        cuda::DeviceOutput out = output_of(outputs, caps, numeric(), {capacities[6], capacities[7]});
        out.zero_unused = true;
        out.graphs = ptr<u64>(graph_count);
        auto in = input_of(rows, m_encoder->table().numeric_words());
        in.graphs_device = ptr<const i64>(graph_count);
        const SpecInputs spec_inputs = spec_inputs_of(m_encoder->schema().spec().get(), inputs);
        const SpecCollections spec_collections =
            spec_collections_of(collections, std::vector<u64>(capacities.begin() + 8, capacities.end()));
        bind_spec(in, out, spec_inputs, &spec_collections);
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        const cuda::CallScope scope("encode");
        const auto slot = slot_of(stream);
        std::lock_guard lock(slot->mutex);
        ensure_context(*slot, cuda_stream(stream));
        check_rows(rows);
        m_device_encoder->encode(*slot->context, ptr<void>(scratch), bytes,
                                 cuda::BatchShape{rows.input_rows(), 0, 0, 0, 0, 0},
                                 in, out);
    }

    /// Counts, waits once for the dynamic, numeric and static sizes, and calls `allocate(entities, tuples, args,
    /// targets, history, numeric, flags, static_instances, static_tuples, static_args)` to check the flags and return the
    /// graph extent and output pointers (the sizes pointer ignored), then fills them.
    void encode_exact(std::intptr_t stream, const std::vector<std::uintptr_t>& row_fields,
                      const ExactAllocation& allocate, const std::vector<std::vector<std::uintptr_t>>& inputs)
    {
        const Rows rows = rows_of(row_fields);
        const SpecInputs spec_inputs = spec_inputs_of(m_encoder->schema().spec().get(), inputs);
        // the size words of a count: the batch's, one per collection, the numeric size and the static sizes
        const usize K = m_device_encoder->schema().custom() ? m_device_encoder->schema().spec()->collections.size() : 0;
        const u64 counted_bytes = sizeof(CountedSizes) + 8 * K;
        std::vector<std::uintptr_t> outputs;
        {
            nb::gil_scoped_release release;
            const cudaStream_t s = cuda_stream(stream);
            if (capturing(m_device, s))
                refuse("an encode without capacities waits for the batch's sizes and cannot be captured in a CUDA graph: "
                       "pass capacities");
            const cuda::WaitScope scope("encode without capacities", "the batch's sizes");
            const auto slot = slot_of(stream);
            std::lock_guard lock(slot->mutex);
            ensure(*slot, s, rows.input_rows(), links_of(rows, spec_inputs));
            if (!slot->sizes)
            {
                slot->sizes = std::make_shared<cuda::DeviceBuffer>(m_device_encoder->context().context(),
                                                                 counted_bytes, s);
                slot->staging = m_device_encoder->context().context()->lease_pinned(1, counted_bytes);
            }
            check_rows(rows);
            cuda::DeviceEncodeInput in = input_of(rows, m_encoder->table().numeric_words());
            auto* device_sizes = static_cast<encoding::FlatSizes*>(slot->sizes->data());
            auto* device_words = reinterpret_cast<u64*>(device_sizes);
            cuda::DeviceOutput counted;
            counted.capacities.graphs = rows.graphs;
            counted.sizes = device_sizes;
            counted.numeric_size = device_words + 6 + K;
            if (m_device_encoder->schema().shared_statics())
                counted.static_sizes = reinterpret_cast<encoding::StaticSizes*>(device_words + 7 + K);
            bind_spec(in, counted, spec_inputs, nullptr);
            m_device_encoder->count(*slot->held, in, counted);
            cuda::DeviceGuard guard(m_device);
            cuda::copy_to_host(slot->staging.data(0), device_sizes, counted_bytes, s, "the batch's sizes");
            ++slot->syncs;
            const auto* words = static_cast<const u64*>(slot->staging.data(0));
            const encoding::FlatSizes sizes = *static_cast<const encoding::FlatSizes*>(slot->staging.data(0));
            std::vector<u64> entities(words + 6, words + 6 + K);
            const u64 n = words[6 + K];
            encoding::StaticSizes statics{};
            if (m_device_encoder->schema().shared_statics())
                statics = {words[7 + K], words[8 + K], words[9 + K]};
            outputs = allocate(sizes.entities, sizes.tuples, sizes.args, sizes.targets, sizes.history, n, sizes.overflow,
                               statics.instances, statics.tuples, statics.args, entities);
            if (outputs.size() < k_output_fields + 1)
                refuse("expected the output graph extent and " + std::to_string(k_output_fields) + " output fields");
            const encoding::BatchShape caps{outputs.front(), sizes.entities, sizes.args, sizes.targets, sizes.history, n};
            const std::vector<std::vector<std::uintptr_t>> collections =
                collection_arrays(K ? m_device_encoder->schema().spec().get() : nullptr, outputs, 1 + k_output_fields);
            outputs.resize(1 + k_output_fields);
            outputs.erase(outputs.begin());
            cuda::DeviceOutput out = output_of(outputs, caps, numeric(), {statics.instances, statics.args});
            out.sizes = device_sizes;
            const SpecCollections spec_collections = spec_collections_of(collections, entities);
            bind_spec(in, out, spec_inputs, &spec_collections);
            m_device_encoder->fill(*slot->held, in, out);
        }
    }

    [[nodiscard]] const std::shared_ptr<const encoding::FlatEncoder>& encoder() const noexcept { return m_encoder; }
    [[nodiscard]] const cuda::DeviceEncoder& device_encoder() const noexcept { return *m_device_encoder; }

    /// Enqueues a prepared encode on `stream` with the stream's context acquisition (acquired on first use, outside
    /// a capture), which must hold the generation it was prepared on.
    void encode_prepared(const cuda::PreparedEncode& prepared, std::intptr_t stream, std::span<const void* const> ops,
                         std::span<void* const> rets, void* scratch, u64 bytes, const i64* live)
    {
        const cuda::CallScope scope("encode");
        const auto slot = slot_of(stream);
        std::lock_guard lock(slot->mutex);
        ensure_context(*slot, cuda_stream(stream));
        cuda::DeviceGuard guard(m_device);
        prepared.encode(*slot->context, cuda_stream(stream), scratch, bytes, ops, rets, live);
    }

private:
    bool numeric() const { return m_encoder->schema().stores_numeric_values(); }
    std::shared_ptr<StreamSlot> slot_of(std::intptr_t stream)
    {
        std::lock_guard lock(m_mutex);
        auto& slot = m_slots[cuda_stream(stream)];
        if (!slot)
            slot = std::make_shared<StreamSlot>();
        return slot;
    }

    /// A context acquisition is independent of the scratch size and survives workspace growth.
    void ensure_context(StreamSlot& slot, cudaStream_t stream)
    {
        if (slot.context)
            return;
        if (capturing(m_device, stream))
            refuse("warm the encoder on the capture stream before capture to acquire its uploaded context");
        slot.context.emplace(m_device_encoder->context().acquire(stream));
    }

    /// What a call needs of the scratch beside its rows (DeviceEncoder::link_scratch).
    [[nodiscard]] cuda::LinkScratch links_of(const Rows& rows, const SpecInputs& inputs) const
    {
        if (!m_encoder->schema().custom())
            return {};
        cuda::DeviceEncodeInput in = input_of(rows, m_encoder->table().numeric_words());
        in.inputs = inputs.inputs.data();
        in.num_inputs = static_cast<u32>(inputs.inputs.size());
        return m_device_encoder->link_scratch(in);
    }

    /// The reusable exact workspace holds at least `graphs` rows and `links`; exact calls cannot be captured.
    void ensure(StreamSlot& slot, cudaStream_t stream, u64 graphs, const cuda::LinkScratch& links)
    {
        if (slot.held && slot.held->shape().graphs >= graphs &&
            cuda::LinkScratch::max(slot.links, links) == slot.links)
            return;
        if (capturing(m_device, stream))
            refuse("cannot reserve an exact workspace during CUDA graph capture");
        // sized to a power of two so that batches that grow a little reserve again rarely
        const u64 want = std::bit_ceil(std::max<u64>(graphs, 1024));
        const auto room = [](u64 n) { return n ? std::bit_ceil(n) : 0; };
        const cuda::LinkScratch want_links =
            cuda::LinkScratch::max(slot.links, {room(links.words), room(links.rows), room(links.derived)});
        cuda::DeviceGuard guard(m_device);
        m_device_encoder->reserve(cuda::BatchShape{want, 0, 0, 0, 0}, stream, want_links);
        slot.links = want_links;
        slot.held.reset();
        slot.held.emplace(m_device_encoder->acquire(stream));
        ++slot.reservations;
    }

    /// What the host can check about the rows without reading device memory.
    void check_rows(const Rows& r) const
    {
        if (r.graphs && !r.task_ids && m_instances > 1)
            refuse("task_ids are required for a table of several instances");
    }

    int m_device;
    std::shared_ptr<const encoding::FlatEncoder> m_encoder;
    u32 m_instances = 1;
    std::unique_ptr<cuda::DeviceEncoder> m_device_encoder;
    mutable std::mutex m_mutex;
    std::map<cudaStream_t, std::shared_ptr<StreamSlot>> m_slots;
};

/// A variant of the encoder's call (encoding::call_signature, 64-bit words) prepared for one shape on the device
/// (cuda::PreparedEncode): the device side of mymyr::encode_flat_v2 on CUDA tensors.
class PreparedCallHandle
{
public:
    PreparedCallHandle(DeviceEncoderHandle& owner, const std::vector<bool>& present, bool live,
                       const std::vector<std::vector<u64>>& extents, const std::vector<u64>& capacities,
                       const std::vector<u64>& collections)
        : m_owner(&owner)
    {
        if (capacities.size() != 4)
            refuse("a prepared call takes the capacities entities, args, targets, history");
        const encoding::EncodingSchema& schema = owner.encoder()->schema();
        std::vector<u8> bits(present.begin(), present.end());
        encoding::CallForm form;
        form.live = live;
        m_signature = encoding::call_signature(schema, bits, form);
        m_shape.extents = extents;
        m_shape.capacities = {0, capacities[0], capacities[1], capacities[2], capacities[3], 0};
        m_shape.collections = collections;
        const encoding::CallExtents resolved(m_signature, schema, m_shape);
        m_results = resolved.results();
        const cuda::PreparedShape shape = prepared_shape(m_signature, resolved, m_shape);
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(owner.device());
        m_prepared.emplace(owner.device_encoder().prepare(shape));
    }

    [[nodiscard]] std::vector<std::vector<u64>> results() const { return m_results; }
    [[nodiscard]] u64 scratch_bytes() const { return m_prepared->scratch_bytes(); }
    [[nodiscard]] u64 generation() const { return m_prepared->generation(); }
    [[nodiscard]] u32 addresses() const { return m_prepared->addresses(); }

    void encode(std::intptr_t stream, const std::vector<std::uintptr_t>& operands,
                const std::vector<std::uintptr_t>& results, std::uintptr_t scratch, u64 bytes)
    {
        if (operands.size() != m_signature.operands.size() || results.size() != m_signature.results.size())
            refuse("the call gives " + std::to_string(operands.size()) + " operands and " +
                   std::to_string(results.size()) + " results, the variant has " +
                   std::to_string(m_signature.operands.size()) + " and " + std::to_string(m_signature.results.size()));
        std::vector<const void*> passed(operands.size());
        for (usize i = 0; i < operands.size(); ++i)
            passed[i] = reinterpret_cast<const void*>(operands[i]);
        const i64* live = nullptr;
        const std::vector<const void*> all = logical_operands(m_signature, passed, live);
        std::vector<void*> rets(results.size());
        for (usize i = 0; i < results.size(); ++i)
            rets[i] = reinterpret_cast<void*>(results[i]);
        nb::gil_scoped_release release;
        m_owner->encode_prepared(*m_prepared, stream, all, rets, reinterpret_cast<void*>(scratch), bytes, live);
    }

private:
    DeviceEncoderHandle* m_owner;
    encoding::CallSignature m_signature;
    encoding::CallShape m_shape;
    std::vector<std::vector<u64>> m_results;
    std::optional<cuda::PreparedEncode> m_prepared;
};

class DeviceCollatorHandle
{
public:
    /// `collections`: per batch the arrays of each collection of the definition (offsets, entity, fields), empty for a
    /// schema without collections.
    DeviceCollatorHandle(const std::vector<nb::handle>& encoders, int device, std::intptr_t stream,
                         const std::vector<std::vector<std::uintptr_t>>& inputs, const std::vector<std::vector<u64>>& shapes,
                         const std::vector<std::vector<std::vector<std::uintptr_t>>>& collections)
        : m_device(device), m_stream(cuda_stream(stream))
    {
        if (inputs.size() != shapes.size() || inputs.size() != encoders.size() || inputs.size() != collections.size() ||
            encoders.empty())
            refuse("collation needs one encoder, one graph count and the collections of each batch");
        m_context = any_table_device_context(nb::getattr(encoders.front(), "table"), nb::none(), device);
        m_numeric = flat_encoder_of(encoders.front())->schema().stores_numeric_values();
        m_program = collections_program(flat_encoder_of(encoders.front())->schema());
        std::vector<cuda::DeviceCollationBatch> batches;
        std::vector<SpecCollections> sources;  // the collection arrays of each batch, read by the construction
        sources.reserve(inputs.size());
        for (usize i = 0; i < inputs.size(); ++i)
        {
            const auto output = output_of(inputs[i], {}, m_numeric);
            if (shapes[i].size() != 3) refuse("collation needs graph and static capacities for every batch");
            auto batch = cuda::collation_batch(*flat_encoder_of(encoders[i]), output.arrays, output.sizes, shapes[i][0]);
            batch.static_capacities = {shapes[i][1], shapes[i][2]};
            batch.static_sizes = output.static_sizes;
            if (batch.program)
            {
                if (collections[i].size() != batch.program->collections.size())
                    refuse("expected the arrays of every collection of the definition");
                for (usize k = 0; k < collections[i].size(); ++k)
                    if (collections[i][k].size() != 2 + batch.program->collections[k].fields.size())
                        refuse("expected the offsets, entity and fields of every collection of the definition");
                sources.push_back(spec_collections_of(collections[i], std::vector<u64>(collections[i].size(), 0)));
                batch.arrays.collections = sources.back().buffers.data();
            }
            batches.push_back(batch);
        }
        m_shared = batches.front().shared_statics;
        nb::gil_scoped_release release;
        m_collator = std::make_unique<cuda::DeviceCollator>(m_context, std::move(batches), m_stream);
    }
    u64 scratch_bytes() const { return m_collator->scratch_bytes(); }
    /// `capacities`: the eight of a batch, then one per collection of the definition; `collections`: the output arrays
    /// of each collection (offsets, entity, fields).
    void encode(const std::vector<std::uintptr_t>& outputs, const std::vector<u64>& capacities,
                std::uintptr_t scratch, u64 bytes, const std::vector<std::vector<std::uintptr_t>>& collections)
    {
        const usize K = collections_of();
        if (capacities.size() != 8 + K) refuse("expected eight capacities and one per collection");
        auto out = output_of(outputs, {capacities[0], capacities[1], capacities[2], capacities[3], capacities[4], capacities[5]},
                             numeric(), {capacities[6], capacities[7]});
        out.zero_unused = true;
        const SpecCollections spec_collections =
            spec_collections_of(collections, std::vector<u64>(capacities.begin() + 8, capacities.end()));
        bind_spec_collections(out, spec_collections);
        nb::gil_scoped_release release;
        const cuda::CallScope scope("collate");
        m_collator->encode(ptr<void>(scratch), bytes, out);
    }
    /// Counts, waits once for the sizes, and calls `allocate` (ExactAllocation) for the output pointers and the arrays
    /// of each collection, then fills them.
    void encode_exact(std::uintptr_t scratch, u64 bytes, const ExactAllocation& allocate)
    {
        nb::gil_scoped_release release;
        cuda::DeviceGuard guard(m_device);
        if (capturing(m_device, m_stream)) refuse("exact collation cannot be captured: pass capacities");
        const cuda::WaitScope scope("collate without capacities", "the batch's sizes");
        std::lock_guard lock(m_mutex);
        // the size words of a count: the batch's, one per collection, the numeric size and the static sizes
        const usize K = collections_of();
        const u64 counted_bytes = sizeof(CountedSizes) + 8 * K;
        if (!m_sizes)
        {
            m_sizes = std::make_unique<cuda::DeviceBuffer>(m_context, counted_bytes, m_stream);
            m_staging = m_context->lease_pinned(1, counted_bytes);
        }
        auto* sizes = static_cast<encoding::FlatSizes*>(m_sizes->data());
        auto* words = reinterpret_cast<u64*>(sizes);
        m_collator->count(ptr<void>(scratch), bytes, sizes, words + 6 + K,
                          m_shared ? reinterpret_cast<encoding::StaticSizes*>(words + 7 + K) : nullptr);
        cuda::copy_to_host(m_staging.data(0), sizes, counted_bytes, m_stream, "the batch's sizes");
        const auto* counts = static_cast<const u64*>(m_staging.data(0));
        const auto counted = *static_cast<const encoding::FlatSizes*>(m_staging.data(0));
        const u64 n = counts[6 + K];
        const auto statics =
            m_shared ? encoding::StaticSizes{counts[7 + K], counts[8 + K], counts[9 + K]} : encoding::StaticSizes{};
        std::vector<u64> entities(counts + 6, counts + 6 + K);
        std::vector<std::uintptr_t> outputs =
            allocate(counted.entities, counted.tuples, counted.args, counted.targets, counted.history, n,
                     counted.overflow, statics.instances, statics.tuples, statics.args, entities);
        const std::vector<std::vector<std::uintptr_t>> collections =
            collection_arrays(m_program, outputs, k_output_fields);
        outputs.resize(std::min<usize>(outputs.size(), k_output_fields));
        auto out = output_of(outputs, {m_collator->graphs(), counted.entities, counted.args, counted.targets,
                                       counted.history, n}, m_numeric, {statics.instances, statics.args});
        out.sizes = sizes;
        const SpecCollections spec_collections = spec_collections_of(collections, entities);
        bind_spec_collections(out, spec_collections);
        m_collator->fill(ptr<void>(scratch), bytes, out);
    }
private:
    bool numeric() const { return m_numeric; }
    usize collections_of() const { return m_program ? m_program->collections.size() : 0; }
    static void bind_spec_collections(cuda::DeviceOutput& out, const SpecCollections& collections)
    {
        if (collections.buffers.empty())
            return;
        out.arrays.collections = collections.buffers.data();
        out.collection_capacities = collections.capacities.data();
    }
    bool m_numeric = false;
    const encoding::SpecProgram* m_program = nullptr;  // the definition, if it has collections
    int m_device;
    bool m_shared = false;
    cudaStream_t m_stream;
    cuda::ContextPtr m_context;
    std::unique_ptr<cuda::DeviceCollator> m_collator;
    std::unique_ptr<cuda::DeviceBuffer> m_sizes;
    cuda::PinnedLease m_staging;
    std::mutex m_mutex;
};
}  // namespace

void bind_encoding_device(nb::module_& parent)
{
    nb::module_ module = nb::borrow<nb::module_>(parent.attr("_encoding"));
    nb::class_<DeviceEncoderHandle>(
        module, "DeviceEncoder",
        "The device side of a FlatRelationEncoder on one CUDA device (mymyr.encoding keeps one per encoder and device). "
        "It runs on raw device pointers that its caller has checked, on the stream the caller names; not part of the "
        "public API.")
        .def(
            "__init__",
            [](DeviceEncoderHandle* self, Arg<ann::Any> encoder, int device, Arg<ann::Any> ctx)
            { new (self) DeviceEncoderHandle(encoder, device, ctx); },
            "encoder"_a, "device"_a, "ctx"_a = nb::none(),
             "Uploads the encoder's context to `device` (on `ctx`, a mymyr.cuda.Context, or the table's default context). "
             "Raises ValueError for options the device does not encode.")
        .def_prop_ro("device", &DeviceEncoderHandle::device, "The CUDA device index.")
        .def("literal_slots", &DeviceEncoderHandle::literal_slots, "stream"_a, "count"_a, "width"_a,
             "inputs"_a, "outputs"_a,
             "Resolves device literals into kinds, slots and status on the named stream; no host wait.")
        .def("literal_masks", &DeviceEncoderHandle::literal_masks, "stream"_a, "count"_a, "width"_a,
             "rows"_a, "layers"_a, "inputs"_a, "outputs"_a,
             "ORs literal bits into zeroed masks and flags fixed false literals and invalid inputs; no host wait.")
        .def("build_space_horizons", &DeviceEncoderHandle::build_space_horizons, "stream"_a, "inputs"_a,
             "outputs"_a, "states"_a, "edges"_a, "words"_a, "label_width"_a, "graphs"_a, "depth"_a,
             "limit"_a, "truncate"_a, "scratch_bytes"_a, "Traverses recorded state ids into compact device horizon slices on the stream.")
        .def_static("space_horizon_scratch_bytes", &cuda::space_horizon_scratch_bytes, "states"_a, "edges"_a, "graphs"_a,
                    "The scratch bytes for independent traversals of recorded state ids.")
        .def("build_horizon", &DeviceEncoderHandle::build_horizon, "stream"_a, "rows"_a, "children"_a,
             "child_stride"_a, "outputs"_a, "merge"_a, "scratch"_a, "scratch_bytes"_a,
             "Builds compact depth-one node slices from a device expansion without a host wait.")
        .def_static("horizon_scratch_bytes", &cuda::depth_one_horizon_scratch_bytes, "capacity"_a, "merge"_a,
                    "The scratch bytes of build_horizon over an expansion of `capacity` rows.")
        .def("append", &DeviceEncoderHandle::append, "stream"_a, "source"_a, "ring"_a, "status"_a,
             "Copies source rows into the device ring, then advances its tail.")
        .def("clear", &DeviceEncoderHandle::clear, "stream"_a, "status"_a, "capacity"_a,
             "Empties the ring and clears its overflow flag on the stream.")
        .def("flush", &DeviceEncoderHandle::flush, "stream"_a, "ring"_a, "status"_a, "outputs"_a,
             "capacities"_a, "graphs"_a, "scratch"_a, "bytes"_a, "zero_unused"_a = false,
             "inputs"_a = std::vector<std::vector<std::uintptr_t>>{},
             "collections"_a = std::vector<std::vector<std::uintptr_t>>{},
             "Encodes the live ring and empties it on the stream (`inputs`: the ring's arrays of a definition's inputs; "
             "`collections`: the output arrays of its collections, whose capacities follow the eight).")
        .def("reserve", &DeviceEncoderHandle::reserve, "stream"_a, "graphs"_a,
             "Makes the workspace of `stream` (a cudaStream_t, 0: the default stream) hold at least `graphs` graphs. "
             "Not during a capture.")
        .def("release", &DeviceEncoderHandle::release, "stream"_a = nb::none(),
             "Frees the workspace of `stream`, or of every stream.")
        .def("state", &DeviceEncoderHandle::state, "stream"_a,
             "[graphs reserved, scratch bytes, reservations made, host waits made] of a stream.")
        .def("scratch_bytes", &DeviceEncoderHandle::scratch_bytes, "stream"_a, "graphs"_a, "derived"_a = false,
             "rows"_a = std::vector<std::uintptr_t>{}, "inputs"_a = std::vector<std::vector<std::uintptr_t>>{},
             "Scratch bytes for this stream's acquired context and graph count; `derived`: for rows whose derived "
             "words are given; `rows` and `inputs`: the arrays of the encode or the ring that the scratch is for, "
             "which a schema whose definition has inputs or reads the states after the actions needs.")
        .def_static("check_stream_schema",
                    [](Arg<ann::Any> encoder) { cuda::check_stream_schema(flat_encoder_of(encoder)->schema()); }, "encoder"_a,
                    "Raises ValueError for an encoder whose schema a device stream cannot carry (subgoal layers, "
                    "history steps).")
        .def("encode", &DeviceEncoderHandle::encode, "stream"_a, "rows"_a, "outputs"_a, "capacities"_a,
             "scratch"_a, "bytes"_a, "graph_count"_a = 0, "inputs"_a = std::vector<std::vector<std::uintptr_t>>{},
             "collections"_a = std::vector<std::vector<std::uintptr_t>>{},
             "Encodes the rows (75 integers: the graphs, then the pointers and strides of the arrays) into the 33 "
             "output arrays and their private storage, with the capacities (graphs, entities, args, targets, history, "
             "numeric, static_instances, static_args, then one per collection of the definition), on `stream`. `inputs`: per "
             "input of a custom schema's definition its words, width, count, objects, rows, head, items, offsets, "
             "first and field pointers; `collections`: per collection its offsets, entity and field pointers (the size "
             "words then hold one word per collection before the numeric size). Optional graph_count is the pointer to an "
             "int64 device scalar counting the live prefix, clamped to [0, rows] (a negative count encodes no rows); the clamped "
             "count is written back to that scalar. Per-graph tails are zeroed. No host wait.")
        .def(
            "prepare_call",
            [](DeviceEncoderHandle& self, const std::vector<bool>& present, bool live,
               const std::vector<std::vector<u64>>& extents, const std::vector<u64>& capacities,
               const std::vector<u64>& collections)
            { return std::make_unique<PreparedCallHandle>(self, present, live, extents, capacities, collections); },
            nb::keep_alive<0, 1>(), "present"_a, "live"_a, "extents"_a, "capacities"_a, "collections"_a,
            "A variant of the call (encoding call signature with 64-bit words) prepared for these operand extents and "
            "capacities (entities, args, targets, history; one per collection) on the current context generation.")
        .def("encode_exact", &DeviceEncoderHandle::encode_exact, "stream"_a, "rows"_a, "allocate"_a,
             "inputs"_a = std::vector<std::vector<std::uintptr_t>>{},
             "Counts the rows, waits once for their sizes, calls allocate(entities, tuples, args, targets, history, numeric, "
             "flags, static_instances, static_tuples, static_args, collections) to check the flags and return the graph "
             "extent, the output fields and each collection's arrays, then fills them on `stream`.");

    nb::class_<PreparedCallHandle>(module, "PreparedCall",
                                   "A variant of a device encoder's call prepared for one shape (mymyr::encode_flat_v2 "
                                   "on CUDA tensors); not part of the public API.")
        .def_prop_ro("results", &PreparedCallHandle::results, "The extents of each result.")
        .def_prop_ro("scratch_bytes", &PreparedCallHandle::scratch_bytes,
                     "The scratch bytes of a call (its address aligned to 256 bytes).")
        .def_prop_ro("generation", &PreparedCallHandle::generation, "The context generation it was prepared on.")
        .def_prop_ro("addresses", &PreparedCallHandle::addresses,
                     "The input and collection arrays each launch passes by value.")
        .def("encode", &PreparedCallHandle::encode, "stream"_a, "operands"_a, "results"_a, "scratch"_a, "bytes"_a,
             "Enqueues the encode on `stream` (device addresses in signature order); capturable.");

    nb::class_<DeviceCollatorHandle>(module, "DeviceCollator", "An uploaded list of device batch views.")
        .def("__init__", [](DeviceCollatorHandle* self, const std::vector<nb::handle>& encoders, int device, std::intptr_t stream,
                            const std::vector<std::vector<std::uintptr_t>>& inputs, const std::vector<std::vector<u64>>& shapes,
                            const std::vector<std::vector<std::vector<std::uintptr_t>>>& collections)
             { new (self) DeviceCollatorHandle(encoders, device, stream, inputs, shapes, collections); },
             "encoders"_a, "device"_a, "stream"_a, "inputs"_a, "shapes"_a, "collections"_a)
        .def_prop_ro("scratch_bytes", &DeviceCollatorHandle::scratch_bytes)
        .def("encode", &DeviceCollatorHandle::encode, "outputs"_a, "capacities"_a, "scratch"_a, "bytes"_a,
             "collections"_a)
        .def("encode_exact", &DeviceCollatorHandle::encode_exact, "scratch"_a, "bytes"_a, "allocate"_a);
}
}  // namespace mymyr::python
