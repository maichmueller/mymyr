// The device executor of relation definitions against the host executor, byte for byte: the worked row and randomized
// batches of mixed instances with native and custom relations interleaved, in both layouts and index types, eager and
// prepared; captured encodes replayed after in-place changes of their inputs; the capacity, index and input statuses;
// collections of live row counts; the address limit of a launch; refreshes across the 32-bit totals; definitions over
// derived atoms; prepared encodes of expansion rows and shared static blocks, with and without a definition; nodes of
// facts, goal literals and actions in one definition; and rows that name each other, with their states and those after
// the actions, prepared, captured and around a ring. Every device array has slack after it, so a read past an input
// stays inside its buffer.

#include "../cpp/encoding/matrix.hpp"
#include "../cpp/encoding/relations_support.hpp"
#include "../../cuda/src/encoding_kernels.hpp"
#include "../../cuda/src/encoding_scratch.hpp"
#include "mymyr/core/thread_pool.hpp"
#include "mymyr/cuda/encoding.hpp"
#include "mymyr/encoding/encoder.hpp"
#include "mymyr/encoding/signature.hpp"
#include "mymyr/frontend/domain.hpp"
#include "mymyr/rl/expand.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

using namespace mymyr;
using namespace mymyr::test::relations;

#define SKIP_WITHOUT_GPU()                                                                                             \
    do                                                                                                                 \
    {                                                                                                                  \
        if (cuda::device_count() == 0)                                                                                 \
            GTEST_SKIP() << "no CUDA device";                                                                          \
    } while (0)

namespace
{
cuda::ContextPtr device_context()
{
    cuda::ContextOptions o;
    o.max_bytes = u64{1} << 30;  // the GPU is shared
    return cuda::DeviceContext::create(0, o);
}

/// The bytes after every device array.
constexpr u64 k_slack = u64{1} << 16;

// ------------------------------------------------------------------------------------------------ host calls

/// One operand of a call: its bytes and its extents along the axes of its signature entry.
struct Operand
{
    std::vector<std::byte> bytes;
    std::vector<u64> extents;
};
using Operands = std::map<std::string, Operand>;

template<class T>
Operand operand(const T* data, std::vector<u64> extents)
{
    u64 n = 1;
    for (const u64 e : extents)
        n *= e;
    Operand o;
    o.extents = std::move(extents);
    o.bytes.resize(n * sizeof(T));
    if (n)
        std::memcpy(o.bytes.data(), data, n * sizeof(T));
    return o;
}

/// The operands of a host call by signature name: the states, task ids and derived words, the goals over fluent atoms
/// with their constant literals, the expansion rows, and the definition's inputs.
Operands operands_of(const EncodingSchema& schema, const EncodeInput& in)
{
    Operands out;
    const u64 G = in.states.rows;
    out["states"] = operand(in.states.data, {G, u64{in.states.words} + in.states.numeric_words});
    if (in.task_ids)
        out["task_ids"] = operand(in.task_ids, {G});
    if (in.derived)
        out["derived"] = operand(in.derived, {G, in.derived_stride});
    if (in.goal_pos)
    {
        out["goal_pos"] = operand(in.goal_pos, {G, in.goal_stride});
        out["goal_neg"] = operand(in.goal_neg, {G, in.goal_stride});
    }
    if (const ConstantInput& c = in.goal_constants; c.rows)
        out["goal_constants"] = operand(c.rows, {G, c.capacity, c.width});
    if (const rl::Expansion* x = in.actions)
    {
        out["action_offsets"] = operand(x->offsets, {G + 1});
        out["action_schema"] = operand(x->schema, {x->capacity});
        out["action_binding"] = operand(x->binding, {x->capacity, x->label_width});
        if (x->parent)
            out["action_parent"] = operand(x->parent, {x->capacity});
        if (x->index)
            out["action_index"] = operand(x->index, {x->capacity});
        if (x->succ && schema.reads_after())
            out["action_succ"] = operand(x->succ, {x->capacity, x->words});
    }
    if (!schema.spec())
        return out;
    const std::vector<SpecProgram::Input>& inputs = schema.spec()->inputs;
    for (usize k = 0; k < inputs.size(); ++k)
    {
        const SpecProgram::Input& input = inputs[k];
        const InputArrays& a = in.inputs[k];
        switch (input.kind)
        {
        case InputKind::StateWords:
            if (a.words)
                out[input.name] = operand(a.words, {G, a.width});
            break;
        case InputKind::Rows:
            if (a.count && input.list_arity() != 0)
            {
                out[input.name + ".count"] = operand(a.count, {G});
                out[input.name + ".objects"] = operand(a.objects, {G, a.rows, input.list_arity()});
            }
            else if (a.count)
            {
                out[input.name + ".count"] = operand(a.count, {G});
                if (a.head)
                    out[input.name + ".head"] = operand(a.head, {G});
                if (a.first)
                    out[input.name + ".first"] = operand(a.first, {G});
                for (usize f = 0; f < input.fields.size(); ++f)
                    if (a.states && a.states[f].words)
                        out[input.name + "." + input.fields[f].name] =
                            operand(a.states[f].words, {G, a.items, a.states[f].width});
                    else
                        out[input.name + "." + input.fields[f].name] = operand(a.fields[f], {G, a.items});
            }
            break;
        }
    }
    return out;
}

/// The capacities of the results: the batch's, each collection's and the static blocks'.
struct Capacities
{
    BatchShape shape;
    std::vector<u64> collections;
    StaticShape statics{};
};

/// The capacities of a host batch's true sizes (its size words), plus `extra` entries each.
Capacities capacities_of(const rl::ArrayBundle& host, u64 extra = 0)
{
    const rl::ArrayInfo* info = host.find("sizes");
    const auto* words = static_cast<const u64*>(host.data(*info));
    Capacities c;
    c.shape = {static_cast<u64>(host.scalar("num_graphs")), words[0] + extra, words[2] + extra, words[3] + extra,
               words[4] + extra, 0};
    for (u64 k = 6; k < info->elements(); ++k)
        c.collections.push_back(words[k] + extra);
    return c;
}

/// The capacities of the true sizes of the host encode of `in` (FlatEncoder::count), plus `extra` entries each.
Capacities capacities_of(const FlatEncoder& encoder, const EncodeInput& in, u64 extra = 0)
{
    ThreadPool pool(1);
    EncodeScratch scratch;
    ExtraSizes more;
    const FlatSizes s = encoder.count(in, pool, scratch, &more);
    EXPECT_FALSE(s.overflowed());
    Capacities c;
    c.shape = {in.states.rows, s.entities + extra, s.args + extra, s.targets + extra, s.history + extra, 0};
    for (const u64 n : more.collections)
        c.collections.push_back(n + extra);
    if (encoder.schema().shared_statics())
        c.statics = {more.statics.instances + extra, more.statics.args + extra};
    return c;
}

u64 dtype_bytes(const std::string& dtype)
{
    return dtype == "uint64" || dtype == "int64" || dtype == "float64" ? 8 : dtype == "uint8" ? 1 : 4;
}

/// The value of a symbolic result extent (a sum of products of symbols and constants) for capacities `c`.
u64 extent_of(const std::string& symbol, const EncodingSchema& schema, const Capacities& c)
{
    u64 sum = 0;
    usize at = 0;
    while (at <= symbol.size())
    {
        const usize plus = std::min(symbol.find('+', at), symbol.size());
        const std::string term = symbol.substr(at, plus - at);
        u64 product = 1;
        usize f = 0;
        while (f <= term.size())
        {
            const usize star = std::min(term.find('*', f), term.size());
            const std::string factor = term.substr(f, star - f);
            u64 v = 0;
            if (factor.find_first_not_of("0123456789") == std::string::npos)
                v = std::stoull(factor);
            else if (factor == "G")
                v = c.shape.graphs;
            else if (factor == "R")
                v = schema.num_relations();
            else if (factor == "E")
                v = c.shape.entities;
            else if (factor == "A")
                v = c.shape.args;
            else if (factor == "T")
                v = c.shape.targets;
            else if (factor == "S")
                v = c.shape.history;
            else if (factor == "N")
                v = c.shape.numeric;
            else if (factor == "I")
                v = c.statics.instances;
            else if (factor == "Rs")
                v = schema.static_relations().size();
            else if (factor == "As")
                v = c.statics.args;
            else if (factor.rfind("C[", 0) == 0)
            {
                const std::string name = factor.substr(2, factor.size() - 3);
                for (usize k = 0; k < schema.spec()->collections.size(); ++k)
                    if (schema.spec()->collections[k].name == name)
                        v = c.collections[k];
            }
            else
                ADD_FAILURE() << "the extent " << symbol;
            product *= v;
            f = star + 1;
        }
        sum += product;
        at = plus + 1;
    }
    return sum;
}

// ------------------------------------------------------------------------------------------------ device calls

cuda::DeviceBuffer upload(const cuda::ContextPtr& ctx, cudaStream_t stream, const std::vector<std::byte>& bytes)
{
    cuda::DeviceBuffer buffer(ctx, bytes.size() + k_slack, stream);
    cuda::check(cudaMemsetAsync(buffer.data(), 0, buffer.size(), stream), "clear an operand");
    if (!bytes.empty())
        cuda::check(cudaMemcpyAsync(buffer.data(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream),
                    "upload an operand");
    return buffer;
}

/// The device arrays of one call in signature order: the operands uploaded (null: absent) and the results allocated
/// for the capacities and cleared.
struct Call
{
    std::vector<std::shared_ptr<cuda::DeviceBuffer>> operands, results;
    std::vector<const void*> in;
    std::vector<void*> out;
    std::vector<u64> result_bytes;
};

Call device_call(const cuda::ContextPtr& ctx, cudaStream_t stream, const EncodingSchema& schema,
                 const LogicalSignature& signature, const Operands& operands, const Capacities& caps)
{
    Call call;
    for (const SignatureArray& a : signature.operands)
    {
        const auto it = operands.find(a.name);
        if (it == operands.end())
        {
            call.operands.push_back(nullptr);
            call.in.push_back(nullptr);
            continue;
        }
        call.operands.push_back(std::make_shared<cuda::DeviceBuffer>(upload(ctx, stream, it->second.bytes)));
        call.in.push_back(call.operands.back()->data());
    }
    for (const SignatureArray& r : signature.results)
    {
        u64 n = 1;
        for (const std::string& e : r.extents)
            n *= extent_of(e, schema, caps);
        call.result_bytes.push_back(n * dtype_bytes(r.dtype));
        call.results.push_back(std::make_shared<cuda::DeviceBuffer>(ctx, call.result_bytes.back() + k_slack, stream));
        cuda::check(cudaMemsetAsync(call.results.back()->data(), 0, call.results.back()->size(), stream),
                    "clear a result");
        call.out.push_back(call.results.back()->data());
    }
    return call;
}

/// Writes new bytes into the operand `name` of a call in place.
void rewrite(const Call& call, const LogicalSignature& signature, cudaStream_t stream, const std::string& name,
             const Operand& o)
{
    for (usize i = 0; i < signature.operands.size(); ++i)
        if (signature.operands[i].name == name)
        {
            ASSERT_LE(o.bytes.size(), call.operands[i]->size() - k_slack) << name;
            cuda::check(cudaMemcpyAsync(call.operands[i]->data(), o.bytes.data(), o.bytes.size(),
                                        cudaMemcpyHostToDevice, stream),
                        "rewrite an operand");
            return;
        }
    ADD_FAILURE() << "no operand " << name;
}

using Results = std::map<std::string, std::vector<std::byte>>;

Results download(const Call& call, const LogicalSignature& signature, cudaStream_t stream)
{
    Results out;
    for (usize i = 0; i < signature.results.size(); ++i)
    {
        std::vector<std::byte>& bytes = out[signature.results[i].name];
        bytes.resize(call.result_bytes[i]);
        if (!bytes.empty())
            cuda::check(cudaMemcpyAsync(bytes.data(), call.out[i], bytes.size(), cudaMemcpyDeviceToHost, stream),
                        "download a result");
    }
    cuda::check(cudaStreamSynchronize(stream), "download the results");
    return out;
}

const u64* size_words(const Results& r) { return reinterpret_cast<const u64*>(r.at("sizes").data()); }

/// Every array of the host batch equals the first bytes of the device result of its name.
void expect_host_bytes(const rl::ArrayBundle& host, const Results& device)
{
    for (const rl::ArrayInfo& info : host.arrays())
    {
        const auto it = device.find(info.name.str());
        ASSERT_NE(it, device.end()) << info.name;
        const u64 bytes = info.elements() * rl::dtype_bytes(info.dtype);
        ASSERT_LE(bytes, it->second.size()) << info.name;
        EXPECT_EQ(std::memcmp(it->second.data(), host.data(info), bytes), 0) << info.name;
    }
}

cuda::PreparedShape prepared_shape(const LogicalSignature& signature, const Operands& operands, u64 graphs,
                                   const Capacities& caps)
{
    cuda::PreparedShape shape;
    shape.graphs = graphs;
    shape.capacities = caps.shape;
    shape.collections = caps.collections;
    shape.statics = caps.statics;
    for (const SignatureArray& a : signature.operands)
    {
        const auto it = operands.find(a.name);
        shape.operands.push_back(it == operands.end() ? cuda::OperandShape{} : cuda::OperandShape{true, it->second.extents});
    }
    return shape;
}

/// The eager form of a call: its arrays bound by name to a DeviceEncodeInput and a DeviceOutput.
struct Eager
{
    cuda::DeviceEncodeInput in;
    cuda::DeviceOutput out;
    std::vector<InputArrays> inputs;
    std::vector<std::vector<const i32*>> input_fields;
    std::vector<std::vector<StateColumn>> input_states;
    std::vector<CollectionBuffers> collections;
    std::vector<std::vector<i32*>> collection_fields;
    std::vector<u64> capacities;
};

std::unique_ptr<Eager> eager_of(const EncodingSchema& schema, const LogicalSignature& signature,
                                const Operands& operands, const Call& call, const Capacities& caps, u64 graphs,
                                u32 numeric_words = 0)
{
    auto e = std::make_unique<Eager>();
    const SpecProgram* program = schema.spec().get();
    const usize n = program ? program->inputs.size() : 0, C = program ? program->collections.size() : 0;
    e->inputs.resize(n);
    e->input_fields.resize(n);
    e->input_states.resize(n);
    for (usize k = 0; k < n; ++k)
    {
        e->input_fields[k].resize(program->inputs[k].fields.size());
        e->input_states[k].resize(program->inputs[k].fields.size());
    }
    e->collections.resize(C);
    e->collection_fields.resize(C);
    for (usize k = 0; k < C; ++k)
        e->collection_fields[k].resize(program->collections[k].fields.size());
    cuda::DeviceEncodeInput& in = e->in;
    in.graphs = graphs;
    in.numeric_words = numeric_words;
    for (usize i = 0; i < signature.operands.size(); ++i)
    {
        const std::string& name = signature.operands[i].name;
        const void* p = call.in[i];
        if (!p)
            continue;
        const std::vector<u64>& x = operands.at(name).extents;
        const auto* words = static_cast<const u64*>(p);
        const auto* ints = static_cast<const i32*>(p);
        if (name == "states")
        {
            in.states = words;
            in.state_stride = x[1];
            in.state_words = static_cast<u32>(x[1] - numeric_words);
        }
        else if (name == "task_ids")
            in.task_ids = ints;
        else if (name == "derived")
        {
            in.derived = words;
            in.derived_stride = x[1];
        }
        else if (name == "goal_pos" || name == "goal_neg")
        {
            (name == "goal_pos" ? in.goal_pos : in.goal_neg) = words;
            in.goal_stride = x[1];
            in.goal_words = static_cast<u32>(x[1]);
        }
        else if (name == "goal_constants")
            in.goal_constants = {ints, x[1] * x[2], static_cast<u32>(x[1]), static_cast<u32>(x[2])};
        else if (name == "action_offsets")
            in.actions.offsets = ints;
        else if (name == "action_schema")
        {
            in.actions.schema = ints;
            in.actions.capacity = x[0];
        }
        else if (name == "action_binding")
        {
            in.actions.binding = ints;
            in.actions.label_width = static_cast<u32>(x[1]);
        }
        else if (name == "action_parent")
            in.actions.parent = ints;
        else if (name == "action_index")
            in.actions.index = ints;
        else if (name == "action_succ")
        {
            in.after.succ = words;
            in.after.stride = x[1];
            in.after.words = static_cast<u32>(x[1]);
        }
        else if (name == "action_status")
            in.actions.status = static_cast<const u32*>(p);
        else
            for (usize k = 0; k < n; ++k)
            {
                const SpecProgram::Input& input = program->inputs[k];
                InputArrays& a = e->inputs[k];
                if (name == input.name)
                {
                    a.words = words;
                    a.width = static_cast<u32>(x[1]);
                    a.stride = x[1];
                }
                else if (name == input.name + ".count")
                    a.count = ints;
                else if (name == input.name + ".objects")
                {
                    a.objects = ints;
                    a.rows = x[1];
                }
                else if (name == input.name + ".head")
                    a.head = ints;
                else if (name == input.name + ".first")
                    a.first = ints;
                else
                    for (usize f = 0; f < input.fields.size(); ++f)
                        if (name == input.name + "." + input.fields[f].name &&
                            input.fields[f].type == FieldType::States)
                        {
                            e->input_states[k][f] = {.words = words, .stride = x[2], .width = static_cast<u32>(x[2])};
                            a.states = e->input_states[k].data();
                            a.items = x[1];
                        }
                        else if (name == input.name + "." + input.fields[f].name)
                        {
                            e->input_fields[k][f] = ints;
                            a.fields = e->input_fields[k].data();
                            a.items = x[1];
                        }
            }
    }
    for (usize k = 0; k < n; ++k)
        if (program->inputs[k].kind == InputKind::Rows && program->inputs[k].fields.empty() && e->inputs[k].count)
            e->inputs[k].items = 0x7fffffffu;
    if (n)
    {
        in.inputs = e->inputs.data();
        in.num_inputs = static_cast<u32>(n);
    }
    cuda::DeviceOutput& out = e->out;
    out.capacities = caps.shape;
    out.static_capacities = caps.statics;
    FlatBuffers& o = out.arrays;
    for (usize i = 0; i < signature.results.size(); ++i)
    {
        const std::string& name = signature.results[i].name;
        void* p = call.out[i];
#define MYMYR_BIND(field, type)                                                                                        \
    if (name == #field)                                                                                                \
    {                                                                                                                  \
        o.field = static_cast<type>(p);                                                                                \
        continue;                                                                                                      \
    }
        MYMYR_BIND(task_ids, i32*)
        MYMYR_BIND(num_objects, void*)
        MYMYR_BIND(entity_offsets, void*)
        MYMYR_BIND(entity_role, u8*)
        MYMYR_BIND(entity_ref, void*)
        MYMYR_BIND(relation_counts, void*)
        MYMYR_BIND(relation_offsets, void*)
        MYMYR_BIND(relation_arg_offsets, void*)
        MYMYR_BIND(relation_args, void*)
        MYMYR_BIND(goal_complete, u8*)
        MYMYR_BIND(target_offsets, void*)
        MYMYR_BIND(target_entity, void*)
        MYMYR_BIND(target_group, u8*)
        MYMYR_BIND(history_offsets, void*)
        MYMYR_BIND(history_entity, void*)
        MYMYR_BIND(history_dt, i32*)
        MYMYR_BIND(numeric_values, void*)
        MYMYR_BIND(static_task_ids, i32*)
        MYMYR_BIND(static_offsets, void*)
        MYMYR_BIND(static_arg_offsets, void*)
        MYMYR_BIND(static_args, void*)
        MYMYR_BIND(static_relations, void*)
#undef MYMYR_BIND
        if (name == "sizes")
        {
            out.sizes = static_cast<FlatSizes*>(p);
            continue;
        }
        if (name == "static_sizes")
        {
            out.static_sizes = static_cast<StaticSizes*>(p);
            continue;
        }
        for (usize k = 0; k < C; ++k)
        {
            const SpecProgram::Collection& c = program->collections[k];
            if (name == c.name + "_offsets")
                e->collections[k].offsets = p;
            else if (name == c.name + "_entity")
                e->collections[k].entity = p;
            else
                for (usize f = 0; f < c.fields.size(); ++f)
                    if (name == c.name + "_" + c.fields[f].name)
                        e->collection_fields[k][f] = static_cast<i32*>(p);
        }
    }
    for (usize k = 0; k < C; ++k)
        e->collections[k].fields = e->collection_fields[k].data();
    e->capacities = caps.collections;
    if (C)
    {
        o.collections = e->collections.data();
        out.collection_capacities = e->capacities.data();
    }
    return e;
}

/// The prepared and eager encodes of the operands on the device equal the host batch, and each other in every byte of
/// every result, with the capacities `caps`.
void expect_device_equals_host(const cuda::ContextPtr& ctx, cudaStream_t stream, const cuda::DeviceEncoder& device,
                               const rl::ArrayBundle& host, const Operands& operands, const Capacities& caps)
{
    const EncodingSchema& schema = device.schema();
    const LogicalSignature signature = logical_signature(schema);
    const u64 G = static_cast<u64>(host.scalar("num_graphs"));
    Results prepared_results;
    {
        SCOPED_TRACE("prepared");
        const cuda::PreparedEncode prepared = device.prepare(prepared_shape(signature, operands, G, caps));
        const Call call = device_call(ctx, stream, schema, signature, operands, caps);
        cuda::DeviceBuffer scratch(ctx, std::max<u64>(prepared.scratch_bytes(), 256), stream);
        const cuda::EncodingAcquisition context = device.context().acquire(stream);
        prepared.encode(context, stream, scratch.data(), scratch.size(), call.in, call.out);
        prepared_results = download(call, signature, stream);
        expect_host_bytes(host, prepared_results);
    }
    {
        SCOPED_TRACE("eager");
        const Call call = device_call(ctx, stream, schema, signature, operands, caps);
        const auto eager = eager_of(schema, signature, operands, call, caps, G);
        device.encode(eager->in, eager->out, stream);
        const Results eager_results = download(call, signature, stream);
        expect_host_bytes(host, eager_results);
        for (const auto& [name, bytes] : eager_results)
            EXPECT_TRUE(bytes == prepared_results.at(name)) << "the prepared and eager " << name << " differ";
    }
}

/// The same with the exact capacities of the host batch (its size words).
void expect_device_equals_host(const cuda::ContextPtr& ctx, cudaStream_t stream, const cuda::DeviceEncoder& device,
                               const rl::ArrayBundle& host, const Operands& operands)
{
    expect_device_equals_host(ctx, stream, device, host, operands, capacities_of(host));
}

struct NodeCounts
{
    u32 kernels = 0, memsets = 0, copies = 0, others = 0;
};
NodeCounts count_nodes(cudaGraph_t graph)
{
    size_t count = 0;
    cuda::check(cudaGraphGetNodes(graph, nullptr, &count), "cudaGraphGetNodes");
    std::vector<cudaGraphNode_t> nodes(count);
    cuda::check(cudaGraphGetNodes(graph, nodes.data(), &count), "cudaGraphGetNodes");
    NodeCounts counts;
    for (const cudaGraphNode_t node : nodes)
    {
        cudaGraphNodeType type;
        cuda::check(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType");
        (type == cudaGraphNodeTypeKernel   ? counts.kernels
         : type == cudaGraphNodeTypeMemset ? counts.memsets
         : type == cudaGraphNodeTypeMemcpy ? counts.copies
                                           : counts.others) += 1;
    }
    return counts;
}

/// A captured stream: the graph of what `enqueue` enqueues on `stream`, instantiated.
struct Captured
{
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    NodeCounts nodes;
    ~Captured()
    {
        if (exec)
            (void)cudaGraphExecDestroy(exec);
        if (graph)
            (void)cudaGraphDestroy(graph);
    }
};
template<class F>
std::unique_ptr<Captured> capture(cudaStream_t stream, F&& enqueue)
{
    auto c = std::make_unique<Captured>();
    cuda::check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    std::exception_ptr error;
    try
    {
        enqueue();
    }
    catch (...)
    {
        error = std::current_exception();
    }
    cuda::check(cudaStreamEndCapture(stream, &c->graph), "end capture");
    if (error)
        std::rethrow_exception(error);
    c->nodes = count_nodes(c->graph);
    cuda::check(cudaGraphInstantiate(&c->exec, c->graph, 0), "instantiate");
    return c;
}

std::vector<std::pair<Layout, IndexType>> physical_modes()
{
    return {{Layout::Graph, IndexType::I32},
            {Layout::Graph, IndexType::I64},
            {Layout::Relation, IndexType::I32},
            {Layout::Relation, IndexType::I64}};
}

PhysicalOptions physical_of(Layout layout, IndexType index)
{
    PhysicalOptions p;
    p.layout = layout;
    p.index = index;
    return p;
}

// ------------------------------------------------------------------------------------------------ randomized rows

/// A definition with native and custom relations interleaved: the preset relations with goal targets (and with
/// `actions` the action relations and action targets), a relation sorted before them over an optional object-rows
/// input, one between them over state words, and two after them over a sequence with a collection.
EncodingSpec interleaved_definition(bool actions = false)
{
    FlatOptions options = test::encoder_options();
    options.goal_derivations = {GoalDerivation::Plain};
    options.targets = {NodeKind::Goal};
    options.goal_node_in = GoalNodeIn::Plain;
    if (actions)
        options.targets = {NodeKind::Goal, NodeKind::Action};
    options.include_actions = actions;
    EncodingSpec spec = EncodingSpec::preset(options);
    const Rows extra = spec.rows("extra", k_keep_all, true);
    const Slots extra_objects = extra.objects("objects", 1);
    spec.relation("A_first", extra, extra_objects);
    const StateWords previous = spec.state_words("previous");
    const Facts on = spec.facts({"on", 2});
    const Facts new_on = on - previous.facts({"on", 2});
    spec.relation("on_new", new_on, new_on.objects());
    const Rows trace = spec.rows("trace", 3);
    const NodeSet step = spec.entities("step", {trace}, {{"dt", trace.field("dt")}});
    spec.relation("zzz_steps", trace, step[trace.item()]);
    const Ends pair = trace.pairs(0, 1);
    spec.relation("zzz_next", pair, step[pair.left()] + step[pair.right()]);
    return spec;
}

/// Randomized rows of the interleaved definition: a walk over mixed instances, each row's previous words those of an
/// earlier row of its instance, random extra rows (`extra`: the optional input given), and a trace of random length
/// and dt (`ring`: in the ring layout with random heads).
struct RandomRows
{
    test::encoding_matrix::Batch batch;
    std::vector<u64> previous;
    std::vector<i32> extra_count, extra_objects, trace_count, dt, head;
    const i32* fields[1] = {nullptr};
    InputArrays inputs[3];
    EncodeInput in;
};

std::unique_ptr<RandomRows> random_rows(const rl::TaskTablePtr& table, u64 G, u64 seed, bool extra, bool ring)
{
    auto r = std::make_unique<RandomRows>();
    r->batch = test::encoding_matrix::make_batch(table, G, true, seed);
    const test::encoding_matrix::Batch& b = r->batch;
    std::mt19937_64 rng(seed);
    const u32 W = b.words;
    r->previous.assign(G * W, 0);
    for (u64 g = 0; g < G; ++g)
        for (u64 h = g; h-- > 0;)
            if (b.task_ids[h] == b.task_ids[g])
            {
                if (rng() % 4)
                    std::copy_n(b.states.begin() + h * W, W, r->previous.begin() + g * W);
                break;
            }
    const u64 K = 3, H = 5;
    r->extra_count.resize(G);
    r->extra_objects.assign(G * K, -77);
    r->trace_count.resize(G);
    r->dt.assign(G * H, -77);
    r->head.resize(G);
    for (u64 g = 0; g < G; ++g)
    {
        const u64 objects = table->task(static_cast<u32>(b.task_ids[g]))->data().objects.size();
        r->extra_count[g] = static_cast<i32>(rng() % (K + 1));
        for (i32 k = 0; k < r->extra_count[g]; ++k)
            r->extra_objects[g * K + k] = static_cast<i32>(rng() % objects);
        r->trace_count[g] = static_cast<i32>(rng() % (H + 1));
        r->head[g] = ring ? static_cast<i32>(rng() % H) : 0;
        for (i32 p = 0; p < r->trace_count[g]; ++p)
            r->dt[g * H + (r->head[g] + p) % H] = static_cast<i32>(rng() % 1000);
    }
    r->fields[0] = r->dt.data();
    if (extra)
    {
        r->inputs[0].count = r->extra_count.data();
        r->inputs[0].objects = r->extra_objects.data();
        r->inputs[0].rows = K;
    }
    r->inputs[1].words = r->previous.data();
    r->inputs[1].width = W;
    r->inputs[1].stride = W;
    r->inputs[2].count = r->trace_count.data();
    r->inputs[2].fields = r->fields;
    r->inputs[2].items = H;
    r->inputs[2].head = ring ? r->head.data() : nullptr;
    r->in.states = {b.states.data(), G, W, 0, 0};
    r->in.task_ids = b.task_ids.data();
    r->in.inputs = r->inputs;
    r->in.num_inputs = 3;
    return r;
}

// ------------------------------------------------------------------------------------------------ tests

TEST(DeviceRelations, TheWorkedRowEqualsTheHostInEveryLayoutIndexTypeAndRingLayoutEagerAndPrepared)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    for (const auto& [layout, index] : physical_modes())
        for (const bool ring : {false, true})
        {
            SCOPED_TRACE(std::string(layout == Layout::Graph ? "graph-major " : "relation-major ") +
                         (index == IndexType::I32 ? "int32" : "int64") + (ring ? " ring" : ""));
            const auto encoder = FlatEncoder::create(table, def.spec, physical_of(layout, index));
            cuda::DeviceEncoder device(ctx, encoder);
            device.reserve(cuda::BatchShape{3, 0, 0, 0}, stream);
            WorkedRows w;
            make_worked_rows(*table, w, ring);
            const EncodeInput in = input_of(w);
            expect_device_equals_host(ctx, stream, device, *encoder->encode(in), operands_of(encoder->schema(), in));
        }
}

TEST(DeviceRelations, APredicateFamilyEncodesTheBytesOfItsMembersDeclaredOneByOne)
{
    // the snapshot definition over predicate families on the device against the host batch of its members declared
    // one by one: blocks (a nullary predicate), gripper (static ones) and the philosophers (derived ones), with and
    // without a preset, in every layout and index type, for one row and for batches, exact and with capacities
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    for (const rl::TaskTablePtr& table : snapshot_tables())
    {
        const DomainSignature domain = DomainSignature::of(*table);
        const u32 words = table->words();
        for (const bool preset : {false, true})
            for (const auto& [layout, index] : physical_modes())
            {
                const auto family =
                    FlatEncoder::create(table, snapshot_definition(domain, true, preset), physical_of(layout, index));
                const auto each =
                    FlatEncoder::create(table, snapshot_definition(domain, false, preset), physical_of(layout, index));
                cuda::DeviceEncoder device(ctx, family);
                device.reserve(cuda::BatchShape{64, 0, 0, 0}, stream);
                for (const u64 n : {u64{1}, u64{2}, u64{64}})
                {
                    SCOPED_TRACE(domain.predicates.front().name + (preset ? " preset " : " ") +
                                 (layout == Layout::Graph ? "graph" : "relation") +
                                 (index == IndexType::I64 ? " int64 " : " int32 ") + std::to_string(n) + " rows");
                    const test::Rows rows = test::random_walk(*table, 0, n, 5 * n + 3);
                    const std::vector<u64> previous = test::random_walk(*table, 0, n, 5 * n + 4).data;
                    InputArrays words_of{};
                    words_of.words = previous.data();
                    words_of.stride = words;
                    words_of.width = words;
                    EncodeInput in;
                    in.states = rows.view();
                    in.task_ids = rows.task_ids.data();
                    in.inputs = &words_of;
                    in.num_inputs = 1;
                    const auto host = each->encode(in);
                    const Operands operands = operands_of(family->schema(), in);
                    expect_device_equals_host(ctx, stream, device, *host, operands);
                    expect_device_equals_host(ctx, stream, device, *host, operands, capacities_of(*host, 5));
                    if (::testing::Test::HasFailure())
                        return;
                }
            }
    }
}

TEST(DeviceRelations, InterleavedNativeAndCustomRelationsEqualTheHostOnRandomizedMixedBatches)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = test::encoding_matrix::table_of("blocks", {"smedium", "probBLOCKS-8-0"});
    const EncodingSpec spec = interleaved_definition();
    u64 seed = 11;
    for (const auto& [layout, index] : physical_modes())
    {
        const auto encoder = FlatEncoder::create(table, spec, physical_of(layout, index));
        const EncodingSchema& schema = encoder->schema();
        ASSERT_EQ(schema.find("A_first"), std::optional<u32>(0u));
        ASSERT_EQ(schema.find("zzz_steps"), std::optional<u32>(schema.num_relations() - 1));
        ASSERT_TRUE(schema.has_targets());
        cuda::DeviceEncoder device(ctx, encoder);
        device.reserve(cuda::BatchShape{300, 0, 0, 0}, stream);
        for (const u64 G : {1u, 37u, 300u})
            for (const bool ring : {false, true})
            {
                const bool extra = (seed % 3) != 0;
                SCOPED_TRACE(std::string(layout == Layout::Graph ? "graph-major " : "relation-major ") +
                             (index == IndexType::I32 ? "int32 " : "int64 ") + std::to_string(G) + " rows" +
                             (ring ? " ring" : "") + (extra ? " with extra rows" : ""));
                const auto rows = random_rows(table, G, ++seed, extra, ring);
                expect_device_equals_host(ctx, stream, device, *encoder->encode(rows->in),
                                          operands_of(schema, rows->in));
                if (::testing::Test::HasFailure())
                    return;
            }
    }
}

TEST(DeviceRelations, ACapturedPreparedEncodeReplaysChangesOfItsInputsInPlace)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    for (const Layout layout : {Layout::Graph, Layout::Relation})
    {
        const auto encoder = FlatEncoder::create(table, def.spec, physical_of(layout, IndexType::I32));
        const EncodingSchema& schema = encoder->schema();
        const LogicalSignature signature = logical_signature(schema);
        cuda::DeviceEncoder device(ctx, encoder);
        WorkedRows w;
        make_worked_rows(*table, w, true);
        Operands operands = operands_of(schema, input_of(w));
        // room for every change below
        const Capacities caps = capacities_of(*encoder->encode(input_of(w)), 32);
        const cuda::PreparedEncode prepared = device.prepare(prepared_shape(signature, operands, 3, caps));
        EXPECT_EQ(prepared.addresses(), 1u + 2u + 3u + 3u);
        const Call call = device_call(ctx, stream, schema, signature, operands, caps);
        cuda::DeviceBuffer scratch(ctx, prepared.scratch_bytes(), stream);
        const cuda::EncodingAcquisition context = device.context().acquire(stream);
        const auto graph = capture(stream, [&]
                                   { prepared.encode(context, stream, scratch.data(), scratch.size(), call.in, call.out); });
        EXPECT_EQ(graph->nodes.copies, 0u) << "a copy between the host and the device";
        EXPECT_EQ(graph->nodes.others, 0u) << "an allocation or another node";
        const auto replay = [&](const char* what)
        {
            SCOPED_TRACE(what);
            const Operands now = operands_of(schema, input_of(w));
            for (const auto& [name, o] : now)
                rewrite(call, signature, stream, name, o);
            cuda::check(cudaGraphLaunch(graph->exec, stream), "replay");
            expect_host_bytes(*encoder->encode(input_of(w)), download(call, signature, stream));
        };
        replay("as captured");
        auto& o = w.object;
        // masks: a fact of on in row 2 and none of row 0's previous words
        const Task& task = *table->task(0);
        const u32 slot = test::atom_slot(task, AtomKind::Fluent, "on", {o["c"], o["d"]});
        w.rows.data[2 * w.rows.words + (slot >> 6)] |= u64{1} << (slot & 63);
        std::fill(w.previous.begin(), w.previous.begin() + w.rows.words, 0);
        replay("masks");
        w.candidate_count = {3, 1, 0};
        w.candidate_objects[4] = static_cast<i32>(o["c"]);
        w.candidate_objects[5] = static_cast<i32>(o["d"]);
        w.candidate_objects[6] = static_cast<i32>(o["b"]);
        w.candidate_objects[7] = static_cast<i32>(o["a"]);
        replay("counts");
        w.candidate_objects[0] = static_cast<i32>(o["h"]);
        w.candidate_objects[6] = static_cast<i32>(o["g"]);
        replay("object ids");
        w.trace_count = {6, 2, 0};
        for (u64 g = 0; g < 3; ++g)
            for (i32 p = 0; p < w.trace_count[g]; ++p)
                w.ring_dt[g * 6 + (w.head[g] + p) % 6] = 100 * static_cast<i32>(g) + p;
        replay("window lengths");
        std::vector<i32> logical(18);
        for (u64 g = 0; g < 3; ++g)
            for (i32 p = 0; p < 6; ++p)
                logical[g * 6 + p] = w.ring_dt[g * 6 + (w.head[g] + p) % 6];
        w.head = {0, 2, 5};
        for (u64 g = 0; g < 3; ++g)
            for (i32 p = 0; p < 6; ++p)
                w.ring_dt[g * 6 + (w.head[g] + p) % 6] = logical[g * 6 + p];
        replay("ring heads");
    }
}

TEST(DeviceRelations, OneLessUnitOfEachCapacityIsACapacityOverflowWithTheTrueSizes)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    for (const auto& [layout, index] : physical_modes())
    {
        const auto encoder = FlatEncoder::create(table, def.spec, physical_of(layout, index));
        const EncodingSchema& schema = encoder->schema();
        const LogicalSignature signature = logical_signature(schema);
        cuda::DeviceEncoder device(ctx, encoder);
        device.reserve(cuda::BatchShape{3, 0, 0, 0}, stream);
        WorkedRows w;
        make_worked_rows(*table, w, false);
        const Operands operands = operands_of(schema, input_of(w));
        const auto host = encoder->encode(input_of(w));
        const Capacities exact = capacities_of(*host);
        const u64* want = static_cast<const u64*>(host->data(*host->find("sizes")));
        const auto refused = [&](Capacities caps, const char* what)
        {
            SCOPED_TRACE(what);
            const cuda::PreparedEncode prepared = device.prepare(prepared_shape(signature, operands, 3, caps));
            const Call call = device_call(ctx, stream, schema, signature, operands, caps);
            cuda::DeviceBuffer scratch(ctx, prepared.scratch_bytes(), stream);
            const cuda::EncodingAcquisition context = device.context().acquire(stream);
            prepared.encode(context, stream, scratch.data(), scratch.size(), call.in, call.out);
            const Results got = download(call, signature, stream);
            const u64* words = size_words(got);
            EXPECT_EQ(words[5], u64{k_overflow_capacity});
            for (const u32 k : {0u, 1u, 2u, 6u})
                EXPECT_EQ(words[k], want[k]) << "size word " << k;
            const Call eager_call = device_call(ctx, stream, schema, signature, operands, caps);
            const auto eager = eager_of(schema, signature, operands, eager_call, caps, 3);
            device.encode(eager->in, eager->out, stream);
            EXPECT_EQ(std::memcmp(size_words(download(eager_call, signature, stream)), words, 7 * sizeof(u64)), 0);
        };
        Capacities less = exact;
        --less.shape.entities;
        refused(less, "entities");
        less = exact;
        --less.shape.args;
        refused(less, "args");
        less = exact;
        --less.collections[0];
        refused(less, "collection");
    }
}

TEST(DeviceRelations, MalformedInputsSetTheInputStatusAndWriteNothing)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    for (const Layout layout : {Layout::Graph, Layout::Relation})
    {
        const auto encoder = FlatEncoder::create(table, def.spec, physical_of(layout, IndexType::I32));
        const EncodingSchema& schema = encoder->schema();
        const LogicalSignature signature = logical_signature(schema);
        cuda::DeviceEncoder device(ctx, encoder);
        device.reserve(cuda::BatchShape{3, 0, 0, 0}, stream);
        WorkedRows valid;
        make_worked_rows(*table, valid, true);
        const Capacities caps = capacities_of(*encoder->encode(input_of(valid)), 8);
        const auto malformed = [&](auto edit, const char* what)
        {
            SCOPED_TRACE(what);
            WorkedRows w;
            make_worked_rows(*table, w, true);
            edit(w);
            const Operands operands = operands_of(schema, input_of(w));
            for (const bool prepared_form : {true, false})
            {
                const Call call = device_call(ctx, stream, schema, signature, operands, caps);
                if (prepared_form)
                {
                    const cuda::PreparedEncode prepared = device.prepare(prepared_shape(signature, operands, 3, caps));
                    cuda::DeviceBuffer scratch(ctx, prepared.scratch_bytes(), stream);
                    const cuda::EncodingAcquisition context = device.context().acquire(stream);
                    prepared.encode(context, stream, scratch.data(), scratch.size(), call.in, call.out);
                }
                else
                {
                    const auto eager = eager_of(schema, signature, operands, call, caps, 3);
                    device.encode(eager->in, eager->out, stream);
                }
                const Results got = download(call, signature, stream);
                EXPECT_NE(size_words(got)[5] & k_overflow_input, 0u);
                for (const char* name : {"relation_args", "entity_role", "step_entity", "step_dt"})
                    for (const std::byte b : got.at(name))
                        ASSERT_EQ(b, std::byte{0}) << name;
            }
        };
        malformed([](WorkedRows& w) { w.trace_count[1] = -1; }, "a negative count");
        malformed([](WorkedRows& w) { w.trace_count[2] = 7; }, "a count past the items");
        malformed([](WorkedRows& w) { w.candidate_count[0] = 4; }, "a count past the rows");
        malformed([](WorkedRows& w) { w.candidate_objects[3] = 8; }, "an object past the instance");
        malformed([](WorkedRows& w) { w.candidate_objects[12] = -1; }, "a negative object");
        malformed([](WorkedRows& w) { w.head[0] = 6; }, "a ring head past the items");
        malformed([](WorkedRows& w) { w.head[1] = -2; }, "a negative ring head");
    }
}

/// Two sequences, each with a collection, and relations over both.
EncodingSpec two_collections()
{
    EncodingSpec spec;
    const Rows alpha = spec.rows("alpha", 3);
    const Rows beta = spec.rows("beta", 2);
    const NodeSet a = spec.entities("a", {alpha}, {{"value", alpha.field("value")}});
    const NodeSet b = spec.entities("b", {beta});
    spec.relation("alpha_items", alpha, a[alpha.item()]);
    const Ends pair = beta.pairs(0, 1);
    spec.relation("beta_next", pair, b[pair.left()] + b[pair.right()]);
    return spec;
}

TEST(DeviceRelations, TwoCollectionsOfLiveRowCountsEqualTheHostAndFollowSwappedInputsOnReplay)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    const EncodingSpec spec = two_collections();
    const u64 G = 40, H = 4;
    const test::Rows rows = test::random_walk(*table, 0, G, 5);
    std::mt19937_64 rng(17);
    std::vector<i32> alpha_count(G), beta_count(G), value(G * H);
    for (u64 g = 0; g < G; ++g)
    {
        alpha_count[g] = static_cast<i32>(rng() % (H + 1));
        beta_count[g] = static_cast<i32>(rng() % (H + 1));
        for (u64 j = 0; j < H; ++j)
            value[g * H + j] = static_cast<i32>(rng() % 100);
    }
    const i32* fields[1] = {value.data()};
    InputArrays inputs[2];
    inputs[0].count = alpha_count.data();
    inputs[0].fields = fields;
    inputs[0].items = H;
    inputs[1].count = beta_count.data();
    inputs[1].items = H;
    EncodeInput in;
    in.states = rows.view();
    in.task_ids = rows.task_ids.data();
    in.inputs = inputs;
    in.num_inputs = 2;
    // the host batch of the first `live` rows
    const auto host_of = [&](const FlatEncoder& encoder, u64 live)
    {
        EncodeInput first = in;
        first.states.rows = live;
        return encoder.encode(first);
    };
    for (const auto& [layout, index] : physical_modes())
    {
        SCOPED_TRACE(std::string(layout == Layout::Graph ? "graph-major " : "relation-major ") +
                     (index == IndexType::I32 ? "int32" : "int64"));
        const auto encoder = FlatEncoder::create(table, spec, physical_of(layout, index));
        const EncodingSchema& schema = encoder->schema();
        const LogicalSignature signature = logical_signature(schema);
        cuda::DeviceEncoder device(ctx, encoder);
        const Capacities caps = capacities_of(*host_of(*encoder, G));
        const Operands operands = operands_of(schema, in);
        const Call call = device_call(ctx, stream, schema, signature, operands, caps);
        const auto eager = eager_of(schema, signature, operands, call, caps, G);
        cuda::DeviceBuffer live(ctx, sizeof(u64), stream);
        eager->in.graphs_device = static_cast<const i64*>(live.data());
        const cuda::BatchShape shape{G, 0, 0, 0};
        cuda::DeviceBuffer scratch(ctx, device.scratch_bytes(shape), stream);
        const cuda::EncodingAcquisition context = device.context().acquire(stream);
        const auto graph = capture(stream, [&]
                                   { device.encode(context, stream, scratch.data(), scratch.size(), shape, eager->in,
                                                   eager->out); });
        EXPECT_EQ(graph->nodes.copies, 0u);
        const auto replay = [&](u64 n)
        {
            SCOPED_TRACE(std::to_string(n) + " live rows");
            cuda::check(cudaMemcpyAsync(live.data(), &n, sizeof n, cudaMemcpyHostToDevice, stream), "the live rows");
            cuda::check(cudaGraphLaunch(graph->exec, stream), "replay");
            const Results got = download(call, signature, stream);
            const auto host = host_of(*encoder, n);
            const u64* want = static_cast<const u64*>(host->data(*host->find("sizes")));
            EXPECT_EQ(std::memcmp(size_words(got), want, 8 * sizeof(u64)), 0);
            for (const char* name : {"entity_offsets", "entity_role", "entity_ref", "relation_args", "a_offsets",
                                     "a_entity", "a_value", "b_offsets", "b_entity"})
            {
                const rl::ArrayInfo& info = *host->find(name);
                const u64 bytes = info.elements() * rl::dtype_bytes(info.dtype);
                EXPECT_EQ(std::memcmp(got.at(name).data(), host->data(info), bytes), 0) << name;
            }
        };
        replay(0);
        replay(G / 3);
        replay(G);
        // the inputs swapped in place: the counts of alpha and beta exchanged
        std::swap_ranges(alpha_count.begin(), alpha_count.end(), beta_count.begin());
        rewrite(call, signature, stream, "alpha.count", operand(alpha_count.data(), {G}));
        rewrite(call, signature, stream, "beta.count", operand(beta_count.data(), {G}));
        replay(G / 2);
        std::swap_ranges(alpha_count.begin(), alpha_count.end(), beta_count.begin());
        if (::testing::Test::HasFailure())
            return;
    }
}

TEST(DeviceRelations, APreparedEncodeOfLiveRowsEqualsTheEagerEncodeAndZerosItsTailsAsIt)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    const EncodingSpec spec = two_collections();
    const u64 G = 24, H = 4;
    const test::Rows rows = test::random_walk(*table, 0, G, 5);
    std::mt19937_64 rng(29);
    std::vector<i32> alpha_count(G), beta_count(G), value(G * H);
    for (u64 g = 0; g < G; ++g)
    {
        alpha_count[g] = static_cast<i32>(rng() % (H + 1));
        beta_count[g] = static_cast<i32>(rng() % (H + 1));
        for (u64 j = 0; j < H; ++j)
            value[g * H + j] = static_cast<i32>(rng() % 100);
    }
    const i32* fields[1] = {value.data()};
    InputArrays inputs[2];
    inputs[0].count = alpha_count.data();
    inputs[0].fields = fields;
    inputs[0].items = H;
    inputs[1].count = beta_count.data();
    inputs[1].items = H;
    EncodeInput in;
    in.states = rows.view();
    in.task_ids = rows.task_ids.data();
    in.inputs = inputs;
    in.num_inputs = 2;
    const auto host_of = [&](const FlatEncoder& encoder, u64 live)
    {
        EncodeInput first = in;
        first.states.rows = live;
        return encoder.encode(first);
    };
    for (const auto& [layout, index] : physical_modes())
    {
        SCOPED_TRACE(std::string(layout == Layout::Graph ? "graph-major " : "relation-major ") +
                     (index == IndexType::I32 ? "int32" : "int64"));
        const auto encoder = FlatEncoder::create(table, spec, physical_of(layout, index));
        const EncodingSchema& schema = encoder->schema();
        const LogicalSignature signature = logical_signature(schema);
        cuda::DeviceEncoder device(ctx, encoder);
        const Capacities caps = capacities_of(*host_of(*encoder, G));
        const Operands operands = operands_of(schema, in);
        cuda::DeviceBuffer live(ctx, 2 * sizeof(u64), stream);
        const auto* live_rows = static_cast<const i64*>(live.data());
        const cuda::EncodingAcquisition context = device.context().acquire(stream);
        for (const bool zero_unused : {false, true})
        {
            SCOPED_TRACE(zero_unused ? "zero_unused" : "tails unwritten");
            cuda::PreparedShape shape = prepared_shape(signature, operands, G, caps);
            shape.zero_unused = zero_unused;
            const cuda::PreparedEncode prepared = device.prepare(shape);
            const Call call = device_call(ctx, stream, schema, signature, operands, caps);
            cuda::DeviceBuffer scratch(ctx, std::max<u64>(prepared.scratch_bytes(), 256), stream);
            EXPECT_THROW(prepared.encode(context, stream, scratch.data(), scratch.size(), call.in, call.out,
                                         reinterpret_cast<const i64*>(reinterpret_cast<const std::byte*>(live_rows) + 4)),
                         std::invalid_argument);
            const auto graph = capture(stream, [&]
                                       { prepared.encode(context, stream, scratch.data(), scratch.size(), call.in,
                                                         call.out, live_rows); });
            EXPECT_EQ(graph->nodes.copies, 0u);
            // the eager encode of the same live rows into results of its own
            const Call eager_call = device_call(ctx, stream, schema, signature, operands, caps);
            const auto eager = eager_of(schema, signature, operands, eager_call, caps, G);
            eager->in.graphs_device = live_rows;
            eager->out.zero_unused = zero_unused;
            const cuda::BatchShape eager_shape{G, 0, 0, 0};
            cuda::DeviceBuffer eager_scratch(ctx, device.scratch_bytes(eager_shape), stream);
            // the count clamped to [0, G]: a negative count encodes no rows, one past the rows all of them
            const i64 rows_count = static_cast<i64>(G);
            for (const i64 n : {rows_count, i64{0}, i64{-1}, rows_count / 3, std::numeric_limits<i64>::min(),
                                rows_count - 1, rows_count + 7, rows_count})
            {
                SCOPED_TRACE(std::to_string(n) + " live rows");
                cuda::check(cudaMemcpyAsync(live.data(), &n, sizeof n, cudaMemcpyHostToDevice, stream),
                            "the live rows");
                cuda::check(cudaGraphLaunch(graph->exec, stream), "replay");
                device.encode(context, stream, eager_scratch.data(), eager_scratch.size(), eager_shape, eager->in,
                              eager->out);
                const Results got = download(call, signature, stream);
                const Results eager_got = download(eager_call, signature, stream);
                const auto host = host_of(*encoder, static_cast<u64>(std::clamp<i64>(n, 0, rows_count)));
                for (const char* name : {"sizes", "entity_offsets", "entity_role", "entity_ref", "relation_args",
                                         "a_offsets", "a_entity", "a_value", "b_offsets", "b_entity"})
                {
                    const rl::ArrayInfo& info = *host->find(name);
                    const u64 size = info.elements() * rl::dtype_bytes(info.dtype);
                    for (const Results* r : {&got, &eager_got})
                    {
                        const std::vector<std::byte>& bytes = r->at(name);
                        ASSERT_LE(size, bytes.size()) << info.name;
                        EXPECT_TRUE(size == 0 || std::memcmp(bytes.data(), host->data(info), size) == 0)
                            << info.name << (r == &got ? " prepared" : " eager");
                        // the per-graph arrays are zero past the live rows; the variable arrays past their sizes
                        // with zero_unused (else not written)
                        if (zero_unused || std::string_view(name).ends_with("_offsets"))
                        {
                            EXPECT_TRUE(std::all_of(bytes.begin() + static_cast<std::ptrdiff_t>(size), bytes.end(),
                                                    [](std::byte b) { return b == std::byte{0}; }))
                                << info.name << " past the batch" << (r == &got ? " prepared" : " eager");
                        }
                    }
                }
                if (zero_unused)
                {
                    for (const auto& [name, bytes] : got)
                        EXPECT_TRUE(bytes == eager_got.at(name)) << "the prepared and eager " << name << " differ";
                }
            }
        }
        if (::testing::Test::HasFailure())
            return;
    }
}

TEST(DeviceRelations, SizesPastThirtyTwoBitsAreCountedExactlyWithoutTheirArrays)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    // two collections of 2^31 - 1 retained items per graph: their entities, and the arguments of an arity-4 relation
    // over their pairs, are past 2^32; only the counts are read
    const auto table = eight_blocks();
    EncodingSpec spec;
    const u32 big = 0x7fffffffu;
    const Rows left = spec.rows("left", big);
    const Rows right = spec.rows("right", big);
    const NodeSet l = spec.entities("l", {left});
    spec.entities("r", {right});
    const Ends pair = left.pairs(0, 1);
    spec.relation("quad", pair, l[pair.left()] + l[pair.right()] + l[pair.left()] + l[pair.right()]);
    for (const IndexType index : {IndexType::I32, IndexType::I64})
    {
        const auto encoder = FlatEncoder::create(table, spec, physical_of(Layout::Graph, index));
        const EncodingSchema& schema = encoder->schema();
        const LogicalSignature signature = logical_signature(schema);
        cuda::DeviceEncoder device(ctx, encoder);
        test::Rows rows = test::random_walk(*table, 0, 2, 3);
        std::vector<i32> count{static_cast<i32>(big), static_cast<i32>(big)};
        Operands operands;
        operands["states"] = operand(rows.data.data(), {2, rows.words});
        operands["left.count"] = operand(count.data(), {2});
        operands["right.count"] = operand(count.data(), {2});
        Capacities caps{{2, 64, 64, 0, 0, 0}, {16, 16}};
        const cuda::PreparedEncode prepared = device.prepare(prepared_shape(signature, operands, 2, caps));
        EXPECT_TRUE(prepared.wide());
        const Call call = device_call(ctx, stream, schema, signature, operands, caps);
        cuda::DeviceBuffer scratch(ctx, prepared.scratch_bytes(), stream);
        const cuda::EncodingAcquisition context = device.context().acquire(stream);
        prepared.encode(context, stream, scratch.data(), scratch.size(), call.in, call.out);
        const Results got = download(call, signature, stream);
        const u64* words = size_words(got);
        EXPECT_EQ(words[0], 2 * (8 + 2 * u64{big}));
        EXPECT_EQ(words[1], 2 * (u64{big} - 1));
        EXPECT_EQ(words[2], 8 * (u64{big} - 1));
        EXPECT_EQ(words[5], k_overflow_capacity | (index == IndexType::I32 ? k_overflow_index : 0u));
        EXPECT_EQ(words[6], 2 * u64{big});
        EXPECT_EQ(words[7], 2 * u64{big});
    }
}

TEST(DeviceRelations, TheTotalsAreNarrowExactlyWhereEveryIntermediateFitsAndPrepareRefusesWhatOverflows)
{
    SKIP_WITHOUT_GPU();
    // the bounds of a batch at the 32-bit limit of its scanned totals, and one graph past it
    cuda::GraphBounds bounds;
    bounds.entities = 10;
    bounds.tuples = 20;
    bounds.args = 30;
    bounds.custom = true;
    bounds.collections = 2;
    const cuda::detail::CustomGraphBound part{5, 7, 3};
    const u64 per_graph = 10 + 20 + 30 + 5 + 2 * 3 + 7;
    const u64 fits = std::numeric_limits<u32>::max() / per_graph;
    const auto layout = [&](u64 graphs, Layout l)
    { return cuda::detail::scratch_layout(cuda::BatchShape{graphs, 0, 0, 0}, bounds, l, 4, &part); };
    EXPECT_FALSE(layout(fits, Layout::Graph).wide);
    EXPECT_TRUE(layout(fits + 1, Layout::Graph).wide);
    // the collection rows: G + 1 entries each, after the base rows
    const cuda::detail::ScratchLayout rows = layout(7, Layout::Graph);
    EXPECT_EQ(rows.collection_at(7), 4 * 8u);
    EXPECT_EQ(rows.scanned(7), 4 * 8u + 2 * 8u);
    const cuda::detail::ScratchLayout major = layout(7, Layout::Relation);
    EXPECT_EQ(major.collection_at(7), 2 * 8u + 7 * 4 + 1);
    EXPECT_EQ(major.scanned(7), 2 * 8u + 7 * 4 + 1 + 2 * 8u);
    // a scanned array past 64 bits refuses the layout
    EXPECT_THROW((void)layout(u64{1} << 62, Layout::Relation), std::overflow_error);

    // a prepared encode whose inputs' bounds pass 64 bits is refused when it is prepared
    const auto ctx = device_context();
    const auto table = eight_blocks();
    EncodingSpec spec;
    const Rows wide = spec.rows("wide");
    const Slots wide_objects = wide.objects("objects", 3);
    spec.relation("rows", wide, wide_objects);
    const auto encoder = FlatEncoder::create(table, spec);
    cuda::DeviceEncoder device(ctx, encoder);
    const LogicalSignature signature = logical_signature(encoder->schema());
    Operands operands;
    operands["states"] = Operand{{}, {4, table->words()}};
    operands["wide.count"] = Operand{{}, {4}};
    operands["wide.objects"] = Operand{{}, {4, u64{1} << 61, 3}};
    EXPECT_THROW((void)device.prepare(prepared_shape(signature, operands, 4, Capacities{{4, 1, 1, 0, 0, 0}, {}})),
                 std::overflow_error);
    operands["wide.objects"] = Operand{{}, {4, u64{1} << 30, 3}};
    const cuda::PreparedEncode wider = device.prepare(prepared_shape(signature, operands, 4, Capacities{{4, 1, 1, 0, 0, 0}, {}}));
    EXPECT_TRUE(wider.wide());
    operands["wide.objects"] = Operand{{}, {4, 5, 3}};
    EXPECT_FALSE(device.prepare(prepared_shape(signature, operands, 4, Capacities{{4, 1, 1, 0, 0, 0}, {}})).wide());
}

/// Runs `run`, which must throw std::invalid_argument whose message has `part`.
template<class F>
void expect_invalid(F&& run, std::string_view part)
{
    try
    {
        run();
        ADD_FAILURE() << "no exception, expected one with: " << part;
    }
    catch (const std::invalid_argument& x)
    {
        EXPECT_NE(std::string_view(x.what()).find(part), std::string_view::npos) << x.what();
    }
}

TEST(DeviceRelations, ACallWhoseItemsCouldCountPastThirtyTwoBitsInOneRelationIsRefusedPreparedAndEager)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    // the literals of `on` observed at each retained item: one tuple per slot and item, in one relation, whose count
    // is 32 bits wide
    const auto table = eight_blocks();
    EncodingSpec spec;
    const Rows seen = spec.rows("seen", 0x7fffffffu);
    const Facts on = seen.signed_masks("observed").facts({"on", 2}, +1);
    const NodeSet step = spec.entities("step", {seen});
    spec.relation("seen_on", on, step[on.item()] + on.objects());
    const auto encoder = FlatEncoder::create(table, spec);
    cuda::DeviceEncoder device(ctx, encoder);
    const EncodingSchema& schema = encoder->schema();
    const LogicalSignature signature = logical_signature(schema);
    const u64 cell = encoder->context().counter_bounds().item_cell.at(0);
    const u64 fits = std::numeric_limits<u32>::max() / cell;
    const u64 W = table->words();
    // prepared: only the extents, no arrays
    Operands shapes;
    shapes["states"] = Operand{{}, {2, W}};
    shapes["seen.count"] = Operand{{}, {2}};
    const auto prepare = [&](u64 items)
    {
        shapes["seen.observed.pos"] = Operand{{}, {2, items, W}};
        shapes["seen.observed.neg"] = Operand{{}, {2, items, W}};
        return device.prepare(prepared_shape(signature, shapes, 2, Capacities{{2, 64, 64, 0, 0, 0}, {16}}));
    };
    EXPECT_TRUE(prepare(fits).wide());
    expect_invalid([&] { (void)prepare(fits + 1); },
                   "the input 'seen' retains up to " + std::to_string(fits + 1) + " items of up to " +
                       std::to_string(cell) + " tuples of one relation each");

    // eager: a call that claims that many items is refused before anything is launched
    test::Rows rows = test::random_walk(*table, 0, 1, 3);
    const std::vector<i32> count{1};
    const std::vector<u64> masks(W, 0);
    Operands operands;
    operands["states"] = operand(rows.data.data(), {1, rows.words});
    operands["seen.count"] = operand(count.data(), {1});
    operands["seen.observed.pos"] = operand(masks.data(), {1, 1, W});
    operands["seen.observed.neg"] = operand(masks.data(), {1, 1, W});
    const Capacities caps{{1, 64, 64, 0, 0, 0}, {16}};
    const Call call = device_call(ctx, stream, schema, signature, operands, caps);
    const auto eager = eager_of(schema, signature, operands, call, caps, 1);
    InputArrays& input = eager->inputs.at(0);
    for (usize i = 0; i < signature.operands.size(); ++i)
        if (signature.operands[i].name == "seen.observed.pos")
            input.masks.pos = static_cast<const u64*>(call.in[i]);
        else if (signature.operands[i].name == "seen.observed.neg")
            input.masks.neg = static_cast<const u64*>(call.in[i]);
    input.masks.words = static_cast<u32>(W);
    input.items = fits + 1;
    input.masks.stride = input.items * W;
    device.reserve(cuda::BatchShape{1, 0, 0, 0}, stream);
    expect_invalid([&] { device.encode(eager->in, eager->out, stream); }, "the input 'seen' retains up to");
    cuda::check(cudaStreamSynchronize(stream), "the refused call");
}

TEST(DeviceRelations, TheConstantLiteralsOfARowKeepEverySegmentOfTheScanWithin32Bits)
{
    SKIP_WITHOUT_GPU();
    // a graph's native rows, its definition's custom part (rows of an input) and its constant literals: the narrow
    // totals hold the sum of all three
    cuda::GraphBounds bounds;
    bounds.entities = 10;
    bounds.tuples = 20;
    bounds.args = 30;
    bounds.custom = true;
    bounds.constant_entities = 1;
    bounds.constant_targets = 1;
    bounds.constant_tuples = 2;
    bounds.constant_args = 3;
    const cuda::detail::CustomGraphBound part{1000, 3000, 0}, none{};
    const auto layout = [&](Layout l, const cuda::detail::CustomGraphBound& p)
    { return cuda::detail::scratch_layout(cuda::BatchShape{1, 0, 0, 0}, bounds, l, 4, &p); };
    constexpr u64 limit = std::numeric_limits<u32>::max();
    for (const Layout l : {Layout::Graph, Layout::Relation})
    {
        const bool graph_major = l == Layout::Graph;
        const cuda::detail::ScratchLayout native = layout(l, none), custom = layout(l, part);
        ASSERT_FALSE(custom.wide);
        EXPECT_EQ(native.graph_scan, graph_major ? 60u : 30u);
        EXPECT_EQ(custom.graph_scan, graph_major ? 60u + 4000 : 30u + 1000);
        // a literal: its entity, its target, its tuples and, graph-major, its arguments
        const u64 literal = graph_major ? 7 : 4;
        const u64 literals = (limit - native.graph_scan) / literal;
        EXPECT_TRUE(cuda::detail::constants_fit(bounds, native, 1, literals));
        EXPECT_FALSE(cuda::detail::constants_fit(bounds, native, 1, literals + 1));
        EXPECT_FALSE(cuda::detail::constants_fit(bounds, custom, 1, literals));
        EXPECT_TRUE(cuda::detail::constants_fit(bounds, custom, 1, (limit - custom.graph_scan) / literal));
        EXPECT_FALSE(cuda::detail::constants_fit(bounds, custom, 2, (limit - custom.graph_scan) / literal));
    }
    // wide totals hold any count
    bounds.history = true;
    EXPECT_TRUE(cuda::detail::constants_fit(bounds, layout(Layout::Graph, part), 1, limit));
}

/// A definition of `addresses` launch addresses: a sequence of (addresses - 4) / 2 fields and a collection exporting
/// them, and for an odd count state words.
EncodingSpec addresses_definition(u32 addresses)
{
    EncodingSpec spec;
    const Rows s = spec.rows("s", 2);
    std::vector<std::pair<std::string, Field>> fields;
    for (u32 f = 0; f < (addresses - 4) / 2; ++f)
    {
        const std::string name = "f" + std::string(f < 10 ? "0" : "") + std::to_string(f);
        fields.emplace_back(name, s.field(name));
    }
    const NodeSet c = spec.entities("c", {s}, fields);
    spec.relation("items", s, c[s.item()]);
    if (addresses % 2)
    {
        const StateWords words = spec.state_words("words");
        const Facts on = spec.facts({"on", 2});
        const Facts kept = on - words.facts({"on", 2});
        spec.relation("kept", kept, kept.objects());
    }
    return spec;
}

TEST(DeviceRelations, ADefinitionOfTheAddressLimitEncodesAndOneMoreAddressIsRefused)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    const u32 L = cuda::DeviceEncoder::address_limit();
    const u64 fixed = sizeof(cuda::detail::EncodeParams) + sizeof(cuda::detail::CustomFixed);
    EXPECT_EQ(L, std::min<u64>(64, (4096 - (fixed + alignof(void*) - 1) / alignof(void*) * alignof(void*)) /
                                       sizeof(void*)));
    ASSERT_EQ(L % 2, 0u);
    static_assert(sizeof(cuda::detail::EncodeParams) + sizeof(cuda::detail::CustomBlock) <= 4096);
    const auto at_limit = FlatEncoder::create(table, addresses_definition(L));
    cuda::DeviceEncoder device(ctx, at_limit);
    device.reserve(cuda::BatchShape{4, 0, 0, 0}, stream);
    const EncodingSchema& schema = at_limit->schema();
    const SpecProgram& program = *schema.spec();
    ASSERT_EQ(2 + program.inputs[0].fields.size() + 2 + program.collections[0].fields.size(), L);
    const u64 G = 4, H = 2, F = program.inputs[0].fields.size();
    const test::Rows rows = test::random_walk(*table, 0, G, 9);
    std::vector<i32> count{0, 1, 2, 2}, values(F * G * H);
    for (u64 k = 0; k < values.size(); ++k)
        values[k] = static_cast<i32>(k);
    std::vector<const i32*> fields(F);
    for (u64 f = 0; f < F; ++f)
        fields[f] = values.data() + f * G * H;
    InputArrays input;
    input.count = count.data();
    input.fields = fields.data();
    input.items = H;
    EncodeInput in;
    in.states = rows.view();
    in.task_ids = rows.task_ids.data();
    in.inputs = &input;
    in.num_inputs = 1;
    expect_device_equals_host(ctx, stream, device, *at_limit->encode(in), operands_of(schema, in));
    const auto past = FlatEncoder::create(table, addresses_definition(L + 1));
    EXPECT_THROW(cuda::DeviceEncoder(ctx, past), std::invalid_argument);
}

TEST(DeviceRelations, ARefreshAcrossThe32BitTotalsKeepsTheGenerationOfAnOldReplay)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto small = test::encoding_matrix::table_of("blocks", {"smedium"});
    const auto grown = test::encoding_matrix::table_of("blocks", {"smedium", "probBLOCKS-8-0"});
    const EncodingSpec spec = interleaved_definition();
    const auto before = FlatEncoder::create(small, spec);
    const auto after = FlatEncoder::create(grown, spec);
    cuda::DeviceEncoder device(ctx, before);
    const LogicalSignature signature = logical_signature(before->schema());
    const auto rows = random_rows(small, 24, 3, true, true);
    const Operands operands = operands_of(before->schema(), rows->in);
    const auto old_host = before->encode(rows->in);
    const Capacities caps = capacities_of(*old_host, 16);
    // the graphs at which the totals of the old generation become 64-bit (prepared, never allocated)
    const auto wide_at = [&](u64 graphs)
    {
        Operands big;
        for (const auto& [name, o] : operands)
        {
            big[name].extents = o.extents;
            big[name].extents[0] = graphs;
        }
        Capacities c = caps;
        c.shape.graphs = graphs;
        return device.prepare(prepared_shape(signature, big, graphs, c)).wide();
    };
    u64 lo = 1, hi = u64{1} << 26;  // wide well before the scratch sizes leave 64 bits
    ASSERT_TRUE(wide_at(hi));
    while (lo + 1 < hi)
        (wide_at((lo + hi) / 2) ? hi : lo) = (lo + hi) / 2;
    const u64 narrow_graphs = lo;
    EXPECT_FALSE(wide_at(narrow_graphs));
    EXPECT_TRUE(wide_at(narrow_graphs + 1));

    // an encode prepared and captured on the old generation
    const cuda::PreparedEncode prepared = device.prepare(prepared_shape(signature, operands, 24, caps));
    EXPECT_FALSE(prepared.wide());
    const Call call = device_call(ctx, stream, before->schema(), signature, operands, caps);
    cuda::DeviceBuffer scratch(ctx, prepared.scratch_bytes(), stream);
    const cuda::EncodingAcquisition old_context = device.context().acquire(stream);
    const auto graph = capture(stream, [&]
                               { prepared.encode(old_context, stream, scratch.data(), scratch.size(), call.in,
                                                 call.out); });
    ASSERT_TRUE(device.refresh(after));
    // the grown table's bounds make the same shape 64-bit
    EXPECT_TRUE(wide_at(narrow_graphs));
    cuda::check(cudaGraphLaunch(graph->exec, stream), "replay");
    expect_host_bytes(*old_host, download(call, signature, stream));
    {
        const cuda::EncodingAcquisition new_context = device.context().acquire(stream);
        EXPECT_THROW(prepared.encode(new_context, stream, scratch.data(), scratch.size(), call.in, call.out),
                     std::invalid_argument);
    }
    device.reserve(cuda::BatchShape{24, 0, 0, 0}, stream);
    expect_device_equals_host(ctx, stream, device, *after->encode(rows->in), operands);
}

TEST(DeviceRelations, DerivedRelationsAreEqualSuppliedOrEvaluatedAndAFluentDefinitionEvaluatesNothing)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto c = test::encoding_matrix::corpus()[1];  // features: available is derived
    ASSERT_GT(c.table->derived_words(), 0u);
    const u64 G = 16;
    const test::encoding_matrix::Batch batch = test::encoding_matrix::make_batch(c.table, G, true, 31);
    // kernel nodes of the captured eager encode without and with supplied derived words
    const auto kernels = [&](const cuda::DeviceEncoder& device, const Operands& operands, const Capacities& caps)
    {
        const EncodingSchema& schema = device.schema();
        const LogicalSignature signature = logical_signature(schema);
        const Call call = device_call(ctx, stream, schema, signature, operands, caps);
        const auto eager = eager_of(schema, signature, operands, call, caps, G);
        const cuda::BatchShape shape{G, 0, 0, 0};
        cuda::DeviceBuffer scratch(ctx, device.scratch_bytes(shape), stream);
        const cuda::EncodingAcquisition context = device.context().acquire(stream);
        const auto graph = capture(stream, [&]
                                   { device.encode(context, stream, scratch.data(), scratch.size(), shape,
                                                   eager->in, eager->out); });
        return graph->nodes.kernels;
    };
    for (const bool derived : {true, false})
    {
        SCOPED_TRACE(derived ? "derived" : "fluent");
        EncodingSpec spec;
        const Facts facts = derived ? spec.facts({"available", 1}, PredicateKind::Derived)
                                    : spec.facts({"flag", 1}, PredicateKind::Fluent);
        spec.relation("chosen", facts, facts.objects());
        const auto encoder = FlatEncoder::create(c.table, spec);
        cuda::DeviceEncoder device(ctx, encoder);
        device.reserve(cuda::BatchShape{G, 0, 0, 0}, stream);
        EncodeInput in;
        in.states = {batch.states.data(), G, batch.words, 0, 0};
        in.task_ids = batch.task_ids.data();
        const auto host = encoder->encode(in);
        const Operands evaluated = operands_of(encoder->schema(), in);
        expect_device_equals_host(ctx, stream, device, *host, evaluated);
        EncodeInput supplied_in = in;
        supplied_in.derived = batch.derived.data();
        supplied_in.derived_stride = batch.derived_words;
        const Operands supplied = operands_of(encoder->schema(), supplied_in);
        expect_device_equals_host(ctx, stream, device, *encoder->encode(supplied_in), supplied);
        const Capacities caps = capacities_of(*host);
        const u32 without = kernels(device, evaluated, caps), with = kernels(device, supplied, caps);
        if (derived)
            EXPECT_GT(without, with) << "the evaluation of the axioms";
        else
            EXPECT_EQ(without, with) << "an evaluation of the axioms that nothing reads";
    }
}

/// An instance of `objects` objects of a domain with one axiom (`q` holds where `p` does).
TaskPtr gated_task(u32 objects)
{
    static const auto domain = frontend::Domain::from_string(
        "(define (domain gated) (:requirements :strips :derived-predicates) (:predicates (p ?x) (q ?x))"
        " (:derived (q ?x) (p ?x))"
        " (:action set :parameters (?x) :precondition (and) :effect (p ?x)))");
    std::string names;
    for (u32 i = 0; i < objects; ++i)
        names += " o" + std::to_string(i);
    const std::string problem = "(define (problem g" + std::to_string(objects) + ") (:domain gated) (:objects" + names +
                                ") (:init (p o0)) (:goal (and (q o1))))";
    return Task::create(*domain->instantiate_string(problem));
}

TEST(DeviceRelations, ADerivedRelationOfAnInstanceTheDeviceCannotEvaluateTakesTheSuppliedDerivedWords)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    // 2100 objects need more object words than the device evaluates the axioms with
    const auto table = rl::TaskTable::create({gated_task(3), gated_task(2100)});
    EncodingSpec spec;
    const Facts held = spec.facts({"q", 1}, PredicateKind::Derived);
    spec.relation("held", held, held.objects());
    const auto encoder = FlatEncoder::create(table, spec);
    EXPECT_TRUE(cuda::DeviceEncoder::needs_derived(*encoder, false, false, false));
    const EncodingSchema& schema = encoder->schema();
    const LogicalSignature signature = logical_signature(schema);
    cuda::DeviceEncoder device(ctx, encoder);
    const u64 G = 16;
    device.reserve(cuda::BatchShape{G, 0, 0, 0}, stream);
    const test::encoding_matrix::Batch batch = test::encoding_matrix::make_batch(table, G, true, 47);
    ASSERT_TRUE(std::ranges::count(batch.task_ids, 1) > 0);
    EncodeInput in;
    in.states = {batch.states.data(), G, batch.words, 0, 0};
    in.task_ids = batch.task_ids.data();
    in.derived = batch.derived.data();
    in.derived_stride = batch.derived_words;
    const auto host = encoder->encode(in);
    ASSERT_GT(host->scalar("num_graphs"), 0);
    // with the derived words, prepared and eager encodes equal the host
    expect_device_equals_host(ctx, stream, device, *host, operands_of(schema, in));
    // without them the rows of that instance are invalid input
    EncodeInput evaluated = in;
    evaluated.derived = nullptr;
    evaluated.derived_stride = 0;
    const Operands operands = operands_of(schema, evaluated);
    const Capacities caps = capacities_of(*host, 8);
    for (const bool prepared_form : {true, false})
    {
        SCOPED_TRACE(prepared_form ? "prepared" : "eager");
        const Call call = device_call(ctx, stream, schema, signature, operands, caps);
        if (prepared_form)
        {
            const cuda::PreparedEncode prepared = device.prepare(prepared_shape(signature, operands, G, caps));
            cuda::DeviceBuffer scratch(ctx, std::max<u64>(prepared.scratch_bytes(), 256), stream);
            const cuda::EncodingAcquisition context = device.context().acquire(stream);
            prepared.encode(context, stream, scratch.data(), scratch.size(), call.in, call.out);
        }
        else
        {
            const auto eager = eager_of(schema, signature, operands, call, caps, G);
            device.encode(eager->in, eager->out, stream);
        }
        const Results got = download(call, signature, stream);
        EXPECT_NE(size_words(got)[5] & k_overflow_input, 0u);
    }
}

// ------------------------------------------------------------------------------------- expansion rows and static blocks

/// The preset of the expansion and static block tests: goal and action targets over the action relations, and with
/// `shared` the static tuples once per instance.
FlatOptions action_options(Layout layout, IndexType index, bool shared)
{
    FlatOptions o = test::encoder_options();
    o.goal_derivations = {GoalDerivation::Plain};
    o.targets = {NodeKind::Goal, NodeKind::Action};
    o.goal_node_in = GoalNodeIn::Plain;
    o.include_actions = true;
    o.statics = shared ? Statics::Shared : Statics::Repeat;
    o.layout = layout;
    o.index = index;
    return o;
}

/// The labels of the expansion of a batch's rows into `capacity` rows (more than their successors), with (`parent`) each
/// row's parent and (`index`) with no-op rows dropped and the canonical index of each kept row. The rows past the
/// expansion's hold labels that no graph has.
struct Labels
{
    std::vector<i32> parent, schema, binding, offsets, index;
    rl::Expansion x;
};

std::unique_ptr<Labels> labels_of(const rl::TaskTable& table, const EncodeInput& in, u64 capacity, bool parent,
                                  bool index)
{
    auto l = std::make_unique<Labels>();
    const u32 L = table.label_width();
    l->schema.assign(capacity, 1 << 20);
    l->binding.assign(capacity * L, 1 << 20);
    l->offsets.assign(in.states.rows + 1, 0);
    rl::Expansion& x = l->x;
    x.capacity = capacity;
    x.words = in.states.words;
    x.label_width = L;
    x.schema = l->schema.data();
    x.binding = l->binding.data();
    x.offsets = l->offsets.data();
    if (parent)
    {
        l->parent.assign(capacity, -1);
        x.parent = l->parent.data();
    }
    rl::ExpandOptions options;
    if (index)
    {
        l->index.assign(capacity, -1);
        x.index = l->index.data();
        options.drop_noops = true;
    }
    rl::expand(table, in.states, in.task_ids, x, options);
    EXPECT_FALSE(x.overflow());
    return l;
}

/// The rows of a preset: the states and task ids of the randomized rows, without the definition's inputs.
EncodeInput preset_input(const RandomRows& rows)
{
    EncodeInput in = rows.in;
    in.inputs = nullptr;
    in.num_inputs = 0;
    return in;
}

TEST(DeviceRelations, PreparedEncodesOfExpansionRowsEqualTheHostAndTheEagerEncodesWithAndWithoutADefinition)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = test::encoding_matrix::table_of("blocks", {"smedium", "probBLOCKS-8-0"});
    u64 seed = 101;
    for (const bool custom : {false, true})
        for (const auto& [layout, index] : physical_modes())
        {
            const auto encoder = custom
                                     ? FlatEncoder::create(table, interleaved_definition(true), physical_of(layout, index))
                                     : FlatEncoder::create(table, action_options(layout, index, false));
            const EncodingSchema& schema = encoder->schema();
            ASSERT_TRUE(schema.options().include_actions);
            ASSERT_EQ(schema.custom(), custom);
            cuda::DeviceEncoder device(ctx, encoder);
            device.reserve(cuda::BatchShape{37, 0, 0, 0}, stream);
            for (const u64 G : {1u, 37u})
                for (const int labels : {0, 1, 2})
                {
                    const bool ring = (++seed % 2) != 0;
                    SCOPED_TRACE(std::string(custom ? "definition " : "preset ") +
                                 (layout == Layout::Graph ? "graph-major " : "relation-major ") +
                                 (index == IndexType::I32 ? "int32 " : "int64 ") + std::to_string(G) + " rows" +
                                 (labels == 0   ? " without expansion rows"
                                  : labels == 1 ? " with the parents of the expansion rows"
                                                : " with the canonical indices of the expansion rows"));
                    const auto rows = random_rows(table, G, seed, true, ring);
                    EncodeInput in = custom ? rows->in : preset_input(*rows);
                    std::unique_ptr<Labels> l;
                    if (labels)
                    {
                        l = labels_of(*table, in, 16 * G + 5, labels == 1, labels == 2);
                        if (G > 1)  // a single row may have no successor
                        {
                            ASSERT_GT(l->offsets[G], 0);
                        }
                        in.actions = &l->x;
                    }
                    expect_device_equals_host(ctx, stream, device, *encoder->encode(in), operands_of(schema, in),
                                              capacities_of(*encoder, in));
                    if (::testing::Test::HasFailure())
                        return;
                }
        }
}

TEST(DeviceRelations, PreparedEncodesOfSharedStaticBlocksEqualTheHostAndTheEagerEncodes)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = test::encoding_matrix::table_of("blocks", {"smedium", "probBLOCKS-8-0"});
    u64 seed = 201;
    for (const auto& [layout, index] : physical_modes())
    {
        const auto encoder = FlatEncoder::create(table, action_options(layout, index, true));
        const EncodingSchema& schema = encoder->schema();
        ASSERT_TRUE(schema.shared_statics());
        ASSERT_FALSE(schema.static_relations().empty());
        cuda::DeviceEncoder device(ctx, encoder);
        device.reserve(cuda::BatchShape{37, 0, 0, 0}, stream);
        for (const u64 G : {1u, 37u})
            for (const u64 extra : {0u, 3u})
                for (const bool labels : {false, true})
                {
                    SCOPED_TRACE(std::string(layout == Layout::Graph ? "graph-major " : "relation-major ") +
                                 (index == IndexType::I32 ? "int32 " : "int64 ") + std::to_string(G) + " rows, " +
                                 std::to_string(extra) + " entries of room" + (labels ? ", expansion rows" : ""));
                    const auto rows = random_rows(table, G, ++seed, false, false);
                    EncodeInput in = preset_input(*rows);
                    std::unique_ptr<Labels> l;
                    if (labels)
                    {
                        l = labels_of(*table, in, 16 * G, true, false);
                        in.actions = &l->x;
                    }
                    const Capacities caps = capacities_of(*encoder, in, extra);
                    EXPECT_EQ(caps.statics.instances, std::min<u64>(G, 2) + extra);
                    expect_device_equals_host(ctx, stream, device, *encoder->encode(in), operands_of(schema, in), caps);
                    if (::testing::Test::HasFailure())
                        return;
                }
    }
}

/// Gripper with one node per fact, goal literal and applicable action: a relation over the literals that hold takes the
/// node of the fact and that of the literal, the actions are nodes of one set although their schemas differ, and goals
/// over a static predicate are nodes beside those over fluent ones.
EncodingSpec node_definition()
{
    EncodingSpec spec(Nullary::Arity0);
    const Facts held = spec.state().facts({"at", 2}), want = spec.goal().facts({"at", 2}, 1);
    const Facts free = spec.state().facts({"free", 1});
    const auto [done, todo] = spec.goal().split(spec.state());
    const BindingItems pick = spec.actions().of("pick", 3), move = spec.actions().of("move", 2);
    const NodeSet fact = spec.entities("fact", {held, free});
    const NodeSet goal = spec.entities("goal", {{"done", done}, {"todo", todo}});
    const NodeSet act = spec.entities("act", {pick, move});
    const Facts both = want & held, open = want - held, balls = spec.goal().facts({"ball", 1}, 1);
    spec.relation("meets", both, both.objects() + fact[both] + goal[both] + both.objects());
    spec.relation("open", open, goal[open] + open.objects());
    spec.relation("balls", balls, goal[balls] + balls.objects());
    spec.relation("free", free, fact[free] + free.objects());
    spec.relation("pick", pick, act[pick] + pick.objects());
    spec.relation("move", move, act[move] + move.objects());
    spec.targets("open", goal[todo]);
    spec.targets("act", act);
    return spec;
}

/// Rows of the node definition: a batch with goals, their constant literals and the actions of each state.
struct NodeRows
{
    test::encoding_matrix::Batch batch;
    std::unique_ptr<Labels> labels;
    EncodeInput in;
};

std::unique_ptr<NodeRows> node_rows(const FlatEncoder& encoder, u64 G, u64 capacity, u64 seed)
{
    const rl::TaskTablePtr& table = encoder.context().table_ptr();
    auto rows = std::make_unique<NodeRows>();
    rows->batch = test::encoding_matrix::make_batch(table, G, true, seed);
    test::encoding_matrix::add_constant_rows(rows->batch, encoder.context(), 0, 5, seed + 1);
    test::encoding_matrix::Inputs inputs;
    inputs.row_goals = inputs.constants = true;
    rows->in = test::encoding_matrix::host_input(rows->batch, G, inputs);
    rows->labels = labels_of(*table, rows->in, capacity, true, false);
    rows->in.actions = &rows->labels->x;
    return rows;
}

TEST(DeviceRelations, NodesOfFactsGoalLiteralsAndActionsEqualTheHostEagerAndPrepared)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = test::encoding_matrix::corpus()[4].table;  // gripper
    u64 seed = 211;
    for (const auto& [layout, index] : physical_modes())
    {
        const auto encoder = FlatEncoder::create(table, node_definition(), physical_of(layout, index));
        cuda::DeviceEncoder device(ctx, encoder);
        device.reserve(cuda::BatchShape{41, 0, 0, 0}, stream);
        for (const u64 G : {1u, 41u})
            for (const u64 extra : {0u, 19u})
            {
                SCOPED_TRACE(std::to_string(G) + " rows, " + std::to_string(extra) + " spare entries");
                const auto rows = node_rows(*encoder, G, 24 * G, ++seed);
                expect_device_equals_host(ctx, stream, device, *encoder->encode(rows->in),
                                          operands_of(encoder->schema(), rows->in),
                                          capacities_of(*encoder, rows->in, extra));
                if (::testing::Test::HasFailure())
                    return;
            }
    }
}

TEST(DeviceRelations, ACapturedEncodeOfGoalAndActionNodesReplaysNewRows)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = test::encoding_matrix::corpus()[4].table;  // gripper
    const u64 G = 23, capacity = 24 * G;
    const auto encoder = FlatEncoder::create(table, node_definition(), physical_of(Layout::Graph, IndexType::I32));
    const EncodingSchema& schema = encoder->schema();
    const LogicalSignature signature = logical_signature(schema);
    cuda::DeviceEncoder device(ctx, encoder);
    std::vector<std::unique_ptr<NodeRows>> rows;
    for (const u64 seed : {301u, 302u, 303u})
        rows.push_back(node_rows(*encoder, G, capacity, seed));
    Capacities caps = capacities_of(*encoder, rows[0]->in, 3);
    for (const auto& r : rows)
    {
        const Capacities c = capacities_of(*encoder, r->in, 3);
        caps.shape.entities = std::max(caps.shape.entities, c.shape.entities);
        caps.shape.args = std::max(caps.shape.args, c.shape.args);
        caps.shape.targets = std::max(caps.shape.targets, c.shape.targets);
        for (usize k = 0; k < c.collections.size(); ++k)
            caps.collections[k] = std::max(caps.collections[k], c.collections[k]);
    }
    const Operands operands = operands_of(schema, rows[0]->in);
    const cuda::PreparedEncode prepared = device.prepare(prepared_shape(signature, operands, G, caps));
    const Call call = device_call(ctx, stream, schema, signature, operands, caps);
    cuda::DeviceBuffer scratch(ctx, prepared.scratch_bytes(), stream);
    const cuda::EncodingAcquisition context = device.context().acquire(stream);
    const auto graph = capture(stream, [&]
                               { prepared.encode(context, stream, scratch.data(), scratch.size(), call.in, call.out); });
    EXPECT_EQ(graph->nodes.copies, 0u) << "a copy between the host and the device";
    EXPECT_EQ(graph->nodes.others, 0u) << "an allocation or another node";
    for (const auto& r : rows)
    {
        for (const auto& [name, o] : operands_of(schema, r->in))
            rewrite(call, signature, stream, name, o);
        cuda::check(cudaGraphLaunch(graph->exec, stream), "replay");
        expect_host_bytes(*encoder->encode(r->in), download(call, signature, stream));
    }
}

TEST(DeviceRelations, ACapturedPreparedEncodeReplaysNewExpansionRowsStaticBlocksAndStatusWords)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = test::encoding_matrix::table_of("blocks", {"smedium", "probBLOCKS-8-0"});
    const u64 G = 24, X = 16 * G;
    for (const Layout layout : {Layout::Graph, Layout::Relation})
    {
        SCOPED_TRACE(layout == Layout::Graph ? "graph-major" : "relation-major");
        const auto encoder = FlatEncoder::create(table, action_options(layout, IndexType::I32, true));
        const EncodingSchema& schema = encoder->schema();
        const LogicalSignature signature = logical_signature(schema);
        cuda::DeviceEncoder device(ctx, encoder);
        // the rows of four calls of one shape: randomized mixed rows, and rows of the first instance alone (one static
        // block), each with the labels of its expansion into X rows
        std::vector<std::unique_ptr<RandomRows>> rows;
        std::vector<std::unique_ptr<Labels>> labels;
        std::vector<EncodeInput> inputs;
        for (u64 v = 0; v < 4; ++v)
        {
            rows.push_back(random_rows(table, G, 300 + v, false, false));
            test::encoding_matrix::Batch& b = rows.back()->batch;
            if (v == 2)
                for (u64 g = 0; g < G; ++g)
                    if (b.task_ids[g] != 0)
                    {
                        const u64 first = static_cast<u64>(std::ranges::find(b.task_ids, 0) - b.task_ids.begin());
                        std::copy_n(b.states.begin() + first * b.words, b.words, b.states.begin() + g * b.words);
                        b.task_ids[g] = 0;
                    }
            inputs.push_back(preset_input(*rows.back()));
            labels.push_back(labels_of(*table, inputs.back(), X, true, true));
            inputs.back().actions = &labels.back()->x;
        }
        Capacities caps = capacities_of(*encoder, inputs[0]);
        for (const EncodeInput& in : inputs)
        {
            const Capacities c = capacities_of(*encoder, in);
            caps.shape.entities = std::max(caps.shape.entities, c.shape.entities);
            caps.shape.args = std::max(caps.shape.args, c.shape.args);
            caps.shape.targets = std::max(caps.shape.targets, c.shape.targets);
            caps.statics.instances = std::max(caps.statics.instances, c.statics.instances);
            caps.statics.args = std::max(caps.statics.args, c.statics.args);
        }
        const u32 clear = 0;
        const auto operands = [&](u64 v, u32 status)
        {
            Operands o = operands_of(schema, inputs[v]);
            o["action_status"] = operand(&status, {1});
            return o;
        };
        const cuda::PreparedEncode prepared = device.prepare(prepared_shape(signature, operands(0, clear), G, caps));
        const Call call = device_call(ctx, stream, schema, signature, operands(0, clear), caps);
        cuda::DeviceBuffer scratch(ctx, prepared.scratch_bytes(), stream);
        const cuda::EncodingAcquisition context = device.context().acquire(stream);
        const auto graph = capture(stream, [&]
                                   { prepared.encode(context, stream, scratch.data(), scratch.size(), call.in,
                                                     call.out); });
        EXPECT_EQ(graph->nodes.copies, 0u) << "a copy between the host and the device";
        EXPECT_EQ(graph->nodes.others, 0u) << "an allocation or another node";
        const auto replay = [&](u64 v, u32 status)
        {
            for (const auto& [name, o] : operands(v, status))
                rewrite(call, signature, stream, name, o);
            cuda::check(cudaGraphLaunch(graph->exec, stream), "replay");
            return download(call, signature, stream);
        };
        for (const u64 v : {0u, 1u, 2u, 3u, 0u})
        {
            SCOPED_TRACE("rows " + std::to_string(v));
            const Results r = replay(v, clear);
            expect_host_bytes(*encoder->encode(inputs[v]), r);
            ThreadPool pool(1);
            EncodeScratch counted;
            ExtraSizes more;
            const FlatSizes sizes = encoder->count(inputs[v], pool, counted, &more);
            EXPECT_EQ(std::memcmp(r.at("sizes").data(), &sizes, sizeof(FlatSizes)), 0);
            const auto* statics = reinterpret_cast<const StaticSizes*>(r.at("static_sizes").data());
            EXPECT_EQ(statics->instances, more.statics.instances);
            EXPECT_EQ(statics->tuples, more.statics.tuples);
            EXPECT_EQ(statics->args, more.statics.args);
            EXPECT_EQ(statics->instances, v == 2 ? 1u : 2u);
        }
        // the expansion's status word: more successors than its rows, then an invalid row, then none again
        EXPECT_EQ(size_words(replay(1, 1))[5], u64{k_overflow_capacity});
        EXPECT_NE(size_words(replay(1, 2))[5] & k_overflow_input, 0u);
        expect_host_bytes(*encoder->encode(inputs[1]), replay(1, clear));
    }
}

TEST(DeviceRelations, PrepareRefusesExpansionRowsInPartAndStaticCapacitiesOfRepeatedStatics)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    const auto table = test::encoding_matrix::table_of("blocks", {"smedium", "probBLOCKS-8-0"});
    const auto rows = random_rows(table, 4, 7, false, false);
    for (const bool shared : {false, true})
    {
        const auto encoder = FlatEncoder::create(table, action_options(Layout::Graph, IndexType::I32, shared));
        const EncodingSchema& schema = encoder->schema();
        const LogicalSignature signature = logical_signature(schema);
        cuda::DeviceEncoder device(ctx, encoder);
        EncodeInput in = preset_input(*rows);
        const auto l = labels_of(*table, in, 64, true, false);
        in.actions = &l->x;
        const Operands full = operands_of(schema, in);
        const Capacities caps = capacities_of(*encoder, in);
        const auto refused = [&](const Operands& operands, const Capacities& c, const std::string& why)
        {
            try
            {
                (void)device.prepare(prepared_shape(signature, operands, 4, c));
                ADD_FAILURE() << "prepared, not refused: " << why;
            }
            catch (const std::invalid_argument& e)
            {
                EXPECT_NE(std::string(e.what()).find(why), std::string::npos) << e.what();
            }
        };
        EXPECT_NO_THROW((void)device.prepare(prepared_shape(signature, full, 4, caps)));
        for (const char* part : {"action_offsets", "action_schema", "action_binding"})
        {
            Operands o = full;
            o.erase(part);
            refused(o, caps, "the expansion rows are given with their offsets, schema and binding together");
        }
        Operands parent = operands_of(schema, preset_input(*rows));
        parent["action_parent"] = full.at("action_parent");
        refused(parent, caps, "the operand 'action_parent' is given without the expansion rows");
        Operands narrow = full;
        narrow["action_binding"].extents[1] = table->label_width() - 1;
        refused(narrow, caps, "fewer than the table's label width");
        Operands rows_apart = full;
        rows_apart["action_schema"].extents[0] = 63;
        refused(rows_apart, caps, "along X, which is 63");
        Capacities statics = caps;
        statics.statics = {2, 8};
        if (!shared)
            refused(full, statics, "repeats its static tuples in every graph");
    }
}

/// The device input of rows [a, b) of `e`: its states, task ids and inputs from row a on (`inputs` and `fields` hold the
/// moved input arrays).
cuda::DeviceEncodeInput rows_of(const Eager& e, const SpecProgram& program, u64 a, u64 b, std::vector<InputArrays>& inputs,
                                std::vector<std::vector<const i32*>>& fields)
{
    cuda::DeviceEncodeInput in = e.in;
    in.graphs = b - a;
    in.states += a * in.state_stride;
    in.task_ids += a;
    inputs = e.inputs;
    fields = e.input_fields;
    for (usize k = 0; k < inputs.size(); ++k)
    {
        InputArrays& x = inputs[k];
        if (x.words)
            x.words += a * x.stride;
        if (x.count)
            x.count += a;
        if (x.objects)
            x.objects += a * x.rows * program.inputs[k].list_arity();
        if (x.head)
            x.head += a;
        for (const i32*& f : fields[k])
            if (f)
                f += a * x.items;
        x.fields = program.inputs[k].list_arity() == 0 ? fields[k].data() : nullptr;
    }
    in.inputs = inputs.data();
    return in;
}

TEST(DeviceRowStream, TheInputsOfADefinitionTravelWithTheirRowsAroundTheRingAndEqualTheHost)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = test::encoding_matrix::table_of("blocks", {"smedium", "probBLOCKS-8-0"});
    const EncodingSpec spec = interleaved_definition();
    u64 seed = 71;
    for (const auto& [layout, index] : physical_modes())
        for (const bool heads : {false, true})
        {
            SCOPED_TRACE(std::string(layout == Layout::Graph ? "graph-major " : "relation-major ") +
                         (index == IndexType::I32 ? "int32" : "int64") + (heads ? " ring heads" : ""));
            const auto encoder = FlatEncoder::create(table, spec, physical_of(layout, index));
            const EncodingSchema& schema = encoder->schema();
            const SpecProgram& program = *schema.spec();
            const LogicalSignature signature = logical_signature(schema);
            const u64 G = 9;
            const auto rows = random_rows(table, G, ++seed, true, heads);
            const auto host = encoder->encode(rows->in);
            const Operands operands = operands_of(schema, rows->in);
            const Capacities caps = capacities_of(*host);
            const Call call = device_call(ctx, stream, schema, signature, operands, caps);
            const auto eager = eager_of(schema, signature, operands, call, caps, G);
            std::vector<InputArrays> inputs;
            std::vector<std::vector<const i32*>> fields;
            // the extra rows (3), the previous words and the trace (5 items); the rows wrap around the ring's end
            cuda::DeviceRowStream ring(ctx, encoder, G, stream, false, false, false, 0, {}, {3, 0, 5});
            ring.append(rows_of(*eager, program, 0, 5, inputs, fields));
            ring.clear();
            ring.append(rows_of(*eager, program, 0, 4, inputs, fields));
            cuda::DeviceEncodeInput rest = rows_of(*eager, program, 4, G, inputs, fields);
            ring.append(rest);
            ring.flush(eager->out);
            expect_host_bytes(*host, download(call, signature, stream));
            // the extents the ring holds bound the appended inputs
            EXPECT_THROW(cuda::DeviceRowStream(ctx, encoder, G, stream), std::invalid_argument);
            cuda::DeviceRowStream short_trace(ctx, encoder, G, stream, false, false, false, 0, {}, {3, 0, 4});
            EXPECT_THROW(short_trace.append(rest), std::invalid_argument);
            InputArrays missing = inputs[1];
            inputs[1] = InputArrays{};
            EXPECT_THROW(ring.append(rest), std::invalid_argument);
            inputs[1] = missing;
            if (::testing::Test::HasFailure())
                return;
        }
}

/// The operands of the host call `in` in signature order, taken by their roles in the signature and never by their
/// names: the states, the task ids and the arrays of each given input. An absent operand is empty; `in` has no
/// optional core operand.
std::vector<std::optional<Operand>> positional_operands(const EncodingSchema& schema,
                                                        const LogicalSignature& signature, const EncodeInput& in)
{
    std::vector<std::optional<Operand>> out(signature.operands.size());
    const u64 G = in.states.rows;
    for (usize i = 0; i < signature.operands.size(); ++i)
    {
        const SignatureArray& a = signature.operands[i];
        const InputArrays* x = a.input == SignatureArray::k_none ? nullptr : &in.inputs[a.input];
        switch (a.role)
        {
        case OperandRole::States: out[i] = operand(in.states.data, {G, u64{in.states.words}}); break;
        case OperandRole::TaskIds: out[i] = operand(in.task_ids, {G}); break;
        case OperandRole::InputWords:
            if (x->words)
                out[i] = operand(x->words, {G, x->width});
            break;
        case OperandRole::InputCount:
            if (x->count)
                out[i] = operand(x->count, {G});
            break;
        case OperandRole::InputHead:
            if (x->head)
                out[i] = operand(x->head, {G});
            break;
        case OperandRole::InputObjects:
            if (x->count)
                out[i] = operand(x->objects, {G, x->rows, schema.spec()->inputs[a.input].list_arity()});
            break;
        case OperandRole::InputField:
            if (x->count)
                out[i] = operand(x->fields[a.field], {G, x->items});
            break;
        default:  // the optional core operands (derived words, goals, history, expansion rows) stay absent
            if (!a.optional)
                ADD_FAILURE() << "no operand of role " << static_cast<int>(a.role) << " in this test";
            break;
        }
    }
    return out;
}

TEST(DeviceRelations, InputsNamedLikeCoreOperandsAreBoundByTheirRolesAndAnAbsentSequenceStaysAbsent)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    // the worked row's inputs under names that begin like core operands or are the live operand's (in the same order
    // by name), and an optional sequence with fields (one named like a derived mask) that a call leaves out or gives
    // without items
    EncodingSpec spec;
    const Rows candidates = spec.rows("action_log");
    const Slots candidates_objects = candidates.objects("objects", 2);
    (void)spec.relation("proposed_support", candidates, candidates_objects);
    const StateWords previous = spec.state_words("history_previous_pos");
    const Facts new_on = spec.facts({"on", 2}) - previous.facts({"on", 2});
    (void)spec.relation("added_on", new_on, new_on.objects());
    const Rows trace = spec.rows("live", 4);
    const NodeSet step = spec.entities("step", {trace}, {{"dt", trace.field("dt")}});
    const Ends pair = trace.pairs(0, 1);
    (void)spec.relation("next_step", pair, step[pair.left()] + step[pair.right()]);
    const Rows extra = spec.rows("subgoal_log", 2, true);
    const NodeSet late = spec.entities("late", {extra},
                                          {{"at", extra.field("at")}, {"derived_pos", extra.field("derived_pos")}});
    (void)spec.relation("late_item", extra, late[extra.item()]);
    for (const auto& [layout, index] : physical_modes())
    {
        SCOPED_TRACE(std::string(layout == Layout::Graph ? "graph-major " : "relation-major ") +
                     (index == IndexType::I32 ? "int32" : "int64"));
        const auto encoder = FlatEncoder::create(table, spec, physical_of(layout, index));
        const EncodingSchema& schema = encoder->schema();
        ASSERT_EQ(schema.spec()->inputs.size(), 4u);
        ASSERT_EQ(schema.spec()->inputs[1].name, "history_previous_pos");
        cuda::DeviceEncoder device(ctx, encoder);
        device.reserve(cuda::BatchShape{3, 0, 0, 0}, stream);
        const LogicalSignature signature = logical_signature(schema);
        WorkedRows w;
        make_worked_rows(*table, w, false);
        const std::vector<i32> no_items(3, 0);
        const i32* no_fields[2] = {nullptr, nullptr};
        for (const bool given : {false, true})
        {
            SCOPED_TRACE(given ? "the optional sequence without items" : "the optional sequence absent");
            InputArrays inputs[4] = {w.inputs[0], w.inputs[1], w.inputs[2], InputArrays{}};
            if (given)
            {
                inputs[3].count = no_items.data();
                inputs[3].fields = no_fields;
                inputs[3].items = 0;
            }
            EncodeInput in = input_of(w);
            in.inputs = inputs;
            in.num_inputs = 4;
            const auto host = encoder->encode(in);
            const auto operands = positional_operands(schema, signature, in);
            Capacities caps = capacities_of(*host);
            cuda::PreparedShape shape;
            shape.graphs = 3;
            shape.capacities = caps.shape;
            shape.collections = caps.collections;
            Call call;
            for (const std::optional<Operand>& o : operands)
            {
                shape.operands.push_back(o ? cuda::OperandShape{true, o->extents} : cuda::OperandShape{});
                call.operands.push_back(o ? std::make_shared<cuda::DeviceBuffer>(upload(ctx, stream, o->bytes))
                                          : nullptr);
                call.in.push_back(o ? call.operands.back()->data() : nullptr);
            }
            for (const SignatureArray& r : signature.results)
            {
                u64 n = 1;
                for (const std::string& e : r.extents)
                    n *= extent_of(e, schema, caps);
                call.result_bytes.push_back(n * dtype_bytes(r.dtype));
                call.results.push_back(
                    std::make_shared<cuda::DeviceBuffer>(ctx, call.result_bytes.back() + k_slack, stream));
                cuda::check(cudaMemsetAsync(call.results.back()->data(), 0, call.results.back()->size(), stream),
                            "clear a result");
                call.out.push_back(call.results.back()->data());
            }
            const cuda::PreparedEncode prepared = device.prepare(shape);
            if (given)  // a field named like a derived mask is an array of its sequence like any other: not optional
            {
                const u32 field = schema.spec()->find_field(3, "derived_pos");
                usize refused = 0;
                for (usize i = 0; i < signature.operands.size(); ++i)
                    if (signature.operands[i].role == OperandRole::InputField && signature.operands[i].input == 3 &&
                        signature.operands[i].field == field)
                    {
                        cuda::PreparedShape part = shape;
                        part.operands[i] = cuda::OperandShape{};
                        EXPECT_THROW((void)device.prepare(part), std::invalid_argument);
                        ++refused;
                    }
                EXPECT_EQ(refused, 1u);
            }
            cuda::DeviceBuffer scratch(ctx, std::max<u64>(prepared.scratch_bytes(), 256), stream);
            const cuda::EncodingAcquisition context = device.context().acquire(stream);
            prepared.encode(context, stream, scratch.data(), scratch.size(), call.in, call.out);
            const Results got = download(call, signature, stream);
            expect_host_bytes(*host, got);
            for (usize k = 0; k < schema.spec()->collections.size(); ++k)
                if (schema.spec()->collections[k].name == "late")
                {
                    EXPECT_EQ(size_words(got)[6 + k], 0u);  // the optional sequence has no entities
                }
            if (::testing::Test::HasFailure())
                return;
        }
    }
}
}  // namespace

/// Rows of states and rows that name two of them, in rings that start anywhere, with the actions of the states and the
/// states they lead to.
struct Linked
{
    static constexpr u64 k_nodes = 4, k_edges = 3;  // the capacities of a row
    std::vector<i32> node_count, node_head, node_first, edge_count, edge_head, src, dst;
    std::vector<u64> state, succ;
    std::unique_ptr<Labels> labels;
    StateColumn column;
    const i32* fields[2] = {nullptr, nullptr};
    InputArrays inputs[2];  // edges, nodes: in the order of their names
    EncodeInput in;
};

EncodingSpec linked_definition()
{
    EncodingSpec spec;
    const encoding::Rows nodes = spec.rows("nodes"), edges = spec.rows("edges");
    const StateSource state = nodes.states("state");
    const RefColumn src = edges.ref("src", nodes), dst = edges.ref("dst", nodes);
    const Ends pairs = edges.distinct(src, dst), siblings = pairs.siblings(), cousins = pairs.cousins();
    const Facts held = state.facts({"on", 2});
    const Facts added = state[dst].facts({"on", 2}) - state[src].facts({"on", 2});
    const NodeSet fact = spec.entities("fact", {held}), step = spec.entities("step", {nodes});
    spec.relation("in", held, fact[held] + step[held] + held.objects());
    spec.relation("edge", pairs, step[pairs.left()] + step[pairs.right()]);
    spec.relation("siblings", siblings, step[siblings.left()] + step[siblings.right()]);
    spec.relation("cousins", cousins, step[cousins.left()] + step[cousins.right()]);
    spec.relation("added", added, step[src] + fact.at(dst, added) + added.objects());
    const Facts gain = spec.goal().facts({"on", 2}, 1).false_in(spec.state()).true_in(spec.actions().after());
    const NodeSet move = spec.entities("move", {spec.actions().of(spec.each_normalized_action_family())});
    spec.relation("gain", gain, move[gain] + gain.objects());
    return spec;
}

std::unique_ptr<Linked> linked_rows(const rl::TaskTable& table, const test::Rows& rows, u64 seed)
{
    auto w = std::make_unique<Linked>();
    std::mt19937_64 rng(seed);
    const u64 G = rows.task_ids.size(), R = Linked::k_nodes, E = Linked::k_edges;
    const u32 words = table.words();
    const test::Rows states = test::random_walk(table, 0, G * R, seed + 1);
    w->state = states.data;
    w->src.assign(G * E, -77);  // padding is never read
    w->dst.assign(G * E, -77);
    for (u64 g = 0; g < G; ++g)
    {
        const u64 n = rng() % (R + 1), m = n == 0 ? 0 : rng() % (E + 1);
        w->node_count.push_back(static_cast<i32>(n));
        w->node_head.push_back(static_cast<i32>(rng() % R));
        w->node_first.push_back(static_cast<i32>(rng() % 1000));
        w->edge_count.push_back(static_cast<i32>(m));
        w->edge_head.push_back(static_cast<i32>(rng() % E));
        for (u64 r = 0; r < m; ++r)
            for (std::vector<i32>* ends : {&w->src, &w->dst})
                (*ends)[g * E + (static_cast<u64>(w->edge_head[g]) + r) % E] =
                    w->node_first[g] + static_cast<i32>(rng() % n);
    }
    w->fields[0] = w->dst.data();
    w->fields[1] = w->src.data();
    w->column = {.words = w->state.data(), .stride = words, .width = words};
    InputArrays& edges = w->inputs[0];
    InputArrays& nodes = w->inputs[1];
    edges.count = w->edge_count.data();
    edges.head = w->edge_head.data();
    edges.fields = w->fields;
    edges.items = E;
    nodes.count = w->node_count.data();
    nodes.head = w->node_head.data();
    nodes.first = w->node_first.data();
    nodes.states = &w->column;
    nodes.items = R;
    w->in.states = rows.view();
    w->in.task_ids = rows.task_ids.data();
    w->in.inputs = w->inputs;
    w->in.num_inputs = 2;
    const u64 capacity = G * 40;
    w->succ.assign(capacity * words, ~u64{0});
    w->labels = labels_of(table, w->in, capacity, true, false);
    w->labels->x.succ = w->succ.data();
    rl::expand(table, w->in.states, w->in.task_ids, w->labels->x, {});
    w->in.actions = &w->labels->x;
    return w;
}

TEST(DeviceRelations, RowsThatNameEachOtherAndTheStatesAfterTheActionsEqualTheHostEagerAndPrepared)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    u64 seed = 5;
    for (const auto& [layout, index] : physical_modes())
        for (const u64 G : {1u, 33u})
        {
            SCOPED_TRACE(std::string(layout == Layout::Graph ? "graph-major " : "relation-major ") +
                         (index == IndexType::I32 ? "int32 " : "int64 ") + std::to_string(G) + " rows");
            const auto encoder = FlatEncoder::create(table, linked_definition(), physical_of(layout, index));
            const EncodingSchema& schema = encoder->schema();
            const LogicalSignature signature = logical_signature(schema);
            cuda::DeviceEncoder device(ctx, encoder);
            const test::Rows rows = test::random_walk(*table, 0, G, ++seed);
            const auto w = linked_rows(*table, rows, seed);
            const auto host = encoder->encode(w->in);
            const Operands operands = operands_of(schema, w->in);
            {
                // the scratch of a call whose rows name each other depends on their number
                const Capacities caps = capacities_of(*host);
                const Call call = device_call(ctx, stream, schema, signature, operands, caps);
                const auto eager = eager_of(schema, signature, operands, call, caps, G);
                device.reserve(cuda::BatchShape{G, 0, 0, 0}, stream, device.link_scratch(eager->in));
            }
            expect_device_equals_host(ctx, stream, device, *host, operands);
            expect_device_equals_host(ctx, stream, device, *host, operands, capacities_of(*host, 3));
            if (::testing::Test::HasFailure())
                return;
        }
}

TEST(DeviceRelations, ACapturedEncodeOfRowsThatNameEachOtherReplaysNewRowsAndCounts)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    const auto encoder = FlatEncoder::create(table, linked_definition());
    const EncodingSchema& schema = encoder->schema();
    const LogicalSignature signature = logical_signature(schema);
    const cuda::DeviceEncoder device(ctx, encoder);
    const u64 G = 24;
    const test::Rows rows = test::random_walk(*table, 0, G, 3);
    auto w = linked_rows(*table, rows, 11);
    const auto other = linked_rows(*table, rows, 12);
    const Operands operands = operands_of(schema, w->in);
    const Capacities caps = capacities_of(*encoder->encode(w->in), 4096);
    const Call call = device_call(ctx, stream, schema, signature, operands, caps);
    const cuda::PreparedEncode prepared = device.prepare(prepared_shape(signature, operands, G, caps));
    cuda::DeviceBuffer scratch(ctx, prepared.scratch_bytes(), stream), live(ctx, sizeof(u64), stream);
    const cuda::EncodingAcquisition context = device.context().acquire(stream);
    const auto graph = capture(stream, [&]
                               { prepared.encode(context, stream, scratch.data(), scratch.size(), call.in, call.out,
                                                 static_cast<const i64*>(live.data())); });
    EXPECT_EQ(graph->nodes.copies, 0u);
    const auto replay = [&](u64 n)
    {
        cuda::check(cudaMemcpyAsync(live.data(), &n, sizeof n, cudaMemcpyHostToDevice, stream), "the live rows");
        cuda::check(cudaGraphLaunch(graph->exec, stream), "replay");
        return download(call, signature, stream);
    };
    const auto expect_replay = [&](u64 n)
    {
        SCOPED_TRACE(std::to_string(n) + " live rows");
        const Results got = replay(n);
        EncodeInput first = w->in;
        first.states.rows = n;
        rl::Expansion x = *w->in.actions;
        x.total = static_cast<u64>(x.offsets[n]);
        first.actions = &x;
        const auto host = encoder->encode(first);
        for (const char* name : {"sizes", "entity_offsets", "entity_ref", "relation_args", "fact_entity", "step_entity",
                                 "move_entity"})
        {
            const rl::ArrayInfo& info = *host->find(name);
            const u64 bytes = info.elements() * rl::dtype_bytes(info.dtype);
            ASSERT_LE(bytes, got.at(name).size());
            EXPECT_TRUE(bytes == 0 || std::memcmp(got.at(name).data(), host->data(info), bytes) == 0) << name;
        }
    };
    expect_replay(G);
    expect_replay(0);
    expect_replay(G / 3);
    // new rows in place: other counts, ring heads, serial numbers, references and states
    std::swap(w->node_count, other->node_count);
    std::swap(w->node_head, other->node_head);
    std::swap(w->node_first, other->node_first);
    std::swap(w->edge_count, other->edge_count);
    std::swap(w->edge_head, other->edge_head);
    std::swap(w->src, other->src);
    std::swap(w->dst, other->dst);
    std::swap(w->state, other->state);
    w->fields[0] = w->dst.data();
    w->fields[1] = w->src.data();
    w->column.words = w->state.data();
    w->inputs[0].count = w->edge_count.data();
    w->inputs[0].head = w->edge_head.data();
    w->inputs[1].count = w->node_count.data();
    w->inputs[1].head = w->node_head.data();
    w->inputs[1].first = w->node_first.data();
    const Operands swapped = operands_of(schema, w->in);
    for (const char* name : {"nodes.count", "nodes.head", "nodes.first", "nodes.state", "edges.count", "edges.head",
                             "edges.src", "edges.dst"})
        rewrite(call, signature, stream, name, swapped.at(name));
    expect_replay(G);
    // a reference to a row past those of its graph sets the input status, and nothing is written
    const auto g = static_cast<u64>(std::ranges::find_if(w->edge_count, [](i32 n) { return n != 0; }) -
                                    w->edge_count.begin());
    ASSERT_LT(g, G);
    i32& src = w->src[g * Linked::k_edges + static_cast<u64>(w->edge_head[g])];
    for (const i32 wrong : {w->node_first[g] + w->node_count[g], -1, std::numeric_limits<i32>::max(),
                            std::numeric_limits<i32>::min()})
    {
        SCOPED_TRACE(wrong);
        const i32 kept = std::exchange(src, wrong);
        rewrite(call, signature, stream, "edges.src", operands_of(schema, w->in).at("edges.src"));
        const Results got = replay(G);
        EXPECT_NE(size_words(got)[5] & k_overflow_input, 0u);
        EXPECT_TRUE(std::ranges::all_of(got.at("relation_offsets"), [](std::byte b) { return b == std::byte{0}; }));
        src = kept;
    }
    // a serial number below the first is a row that the ring has dropped: the row of the reference has no tuple
    ASSERT_GT(w->node_first[g], 0);
    src = w->node_first[g] - 1;
    rewrite(call, signature, stream, "edges.src", operands_of(schema, w->in).at("edges.src"));
    expect_replay(G);
}

TEST(DeviceRowStream, RowsThatNameEachOtherKeepTheirNamesAroundTheRingAndEqualTheHost)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = eight_blocks();
    for (const auto& [layout, index] : physical_modes())
    {
        const auto encoder = FlatEncoder::create(table, linked_definition(), physical_of(layout, index));
        const EncodingSchema& schema = encoder->schema();
        const LogicalSignature signature = logical_signature(schema);
        const u64 G = 9;
        const test::Rows rows = test::random_walk(*table, 0, G, 21);
        const auto w = linked_rows(*table, rows, 22);
        const auto host = encoder->encode(w->in);
        const Operands operands = operands_of(schema, w->in);
        const Capacities caps = capacities_of(*host);
        const Call call = device_call(ctx, stream, schema, signature, operands, caps);
        const auto eager = eager_of(schema, signature, operands, call, caps, G);
        // rows [a, b) with their inputs and expansion rows
        std::vector<cuda::DeviceBuffer> offsets;
        std::vector<InputArrays> inputs;
        std::vector<std::vector<const i32*>> fields;
        std::vector<std::vector<StateColumn>> states;
        const auto part = [&](u64 a, u64 b)
        {
            cuda::DeviceEncodeInput in = rows_of(*eager, *schema.spec(), a, b, inputs, fields);
            states = eager->input_states;
            for (usize k = 0; k < inputs.size(); ++k)
            {
                InputArrays& y = inputs[k];
                if (y.first)
                    y.first += a;
                for (StateColumn& column : states[k])
                    if (column.words)
                        column.words += a * y.items * column.stride;
                y.states = y.states ? states[k].data() : nullptr;
                if (y.states)
                    y.fields = nullptr;
            }
            // the expansion rows of these rows alone: their offsets start at 0, and they name no parents
            const rl::Expansion& x = w->labels->x;
            const i32 base = x.offsets[a];
            std::vector<i32> own(x.offsets + a, x.offsets + b + 1);
            for (i32& end : own)
                end -= base;
            Operand moved = operand(own.data(), {own.size()});
            offsets.push_back(upload(ctx, stream, moved.bytes));
            in.actions.offsets = static_cast<const i32*>(offsets.back().data());
            in.actions.schema += base;
            in.actions.binding += static_cast<u64>(base) * in.actions.label_width;
            in.actions.parent = nullptr;
            in.actions.capacity = static_cast<u64>(own.back());
            in.after.succ += static_cast<u64>(base) * in.after.stride;
            return in;
        };
        cuda::DeviceRowStream ring(ctx, encoder, G, stream, false, false, false, 0, {},
                                   {Linked::k_edges, Linked::k_nodes}, {}, w->labels->x.capacity);
        ring.append(part(0, 5));
        ring.clear();
        ring.append(part(0, 4));
        ring.append(part(4, G));
        ring.flush(eager->out);
        expect_host_bytes(*host, download(call, signature, stream));
        if (::testing::Test::HasFailure())
            return;
    }
}
