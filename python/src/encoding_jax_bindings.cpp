// mymyr._core._encoding_jax: the native side of mymyr.encoding.jax.
//   register(encoder, literals_only) -> handle
//                                enters a FlatRelationEncoder into the FFI handle registry (ffi_registry.hpp), where
//                                it stays until unregister(handle) (mymyr.encoding.jax: when the encoder is collected)
//   info(handle), scratch_bytes(handle, graphs, device, derived, args), call_scratch_bytes(handle, present, extents,
//   capacities, device), prepare(handle, device), leaked_devices(),
//   calls(handle)
//   ffi_targets(), ffi_types()   the XLA FFI handlers and the state types, for jax.ffi.register_ffi_target and
//                                jax.ffi.register_ffi_type (empty without the XLA FFI headers)
//
// The target mymyr_encode_flat (typed XLA FFI; CPU: FlatEncoder::encode_into, CUDA: cuda::DeviceEncoder on XLA's
// stream with XLA's scratch). Every array is XLA's: the handlers allocate no output.
//   operands    states uint32 [N, 2 W] (the u64 words of each row as uint32 halves, low word first; the rows of a table
//               with numeric functions are the W0 words of the atoms followed by the table's numeric words, W = W0 +
//               numeric words); task_ids int32 [N]
//               (or [0]: every row is instance 0); derived uint32 [N, 2 D] (or [0]: none); goal_pos and goal_neg
//               uint32 [M, 2 GW] and goal_derived_pos and goal_derived_neg uint32 [M, 2 GD] (or [0]: none), M = N or
//               M = 1 (one goal for every row); subgoal_pos and subgoal_neg uint32 [M, L, 2 SW] and subgoal_derived_pos
//               and subgoal_derived_neg uint32 [M, L, 2 SD] (or [0]: none), the L subgoal layers of each row (M = 1:
//               of every row); history_pos and history_neg uint32 [N, H, 2 HW], history_dt int32 [N, H],
//               history_count int32 [N] (or [0]: every step valid) and history_derived_pos and history_derived_neg
//               uint32 [N, H, 2 HD] (or [0]: none), the H history steps of each row, oldest first (the layouts and
//               rules of encoding::LayerInput and encoding::HistoryInput); live uint32 [2] (an int64 as halves, low
//               first; or [0]: every row), the live rows: only the first live_graphs(live, N) rows (the count clamped
//               to [0, N]) are graphs, the per-graph and per-cell arrays keep the entries of N graphs and are zero
//               past the live ones; goal_constants and
//               subgoal_constants int32 [M, K, C] (or [0]: none), the constant literals of the goals and of the
//               subgoal layers (encoding::ConstantInput; M = 1: of every row); history_action_schema int32 [N, H] and
//               history_action_binding int32 [N, H, B] (or [0]: none), the action of each history step (-1: none),
//               with which the history masks may be [0] (steps of actions alone); action_offsets int32 [N + 1],
//               action_schema int32 [M], action_binding int32 [M, B], action_parent and action_index int32 [M] and
//               action_status int32 [1] (or [0]: none; offsets, schema and binding come together): the rows of an
//               expansion of the states, for a schema with action relations. Rows whose status is not 0 are not encoded
//               (encoding::refused_actions); previous uint32 [N, 2 W], the state before each row, for a schema that
//               compares with it (EncodingSchema::reads_previous), and for no other ([0]), and previous_derived uint32
//               [N, 2 D] (or [0]: evaluated like the derived words of the states), its derived words
//   attributes  args, entities, targets, history, numeric: the capacities of relation_args, of the entity arrays, of
//               the target arrays, of the history step arrays and of numeric_values; handle: the registry handle;
//               threads: the CPU target's worker threads (0: one per hardware thread; the CUDA target ignores it)
//   results     the 17 arrays of a batch in the order of mymyr.encoding.jax._ARRAYS (an array the
//               schema does not store is [0]): the per-graph and per-cell arrays sized by N, the variable-size ones by
//               the capacities, numeric_values (float32 or float64 as the schema's numeric_dtype says) last; then
//               sizes uint32 [S, 2] (the S 64-bit words of encoding::FlatSizes as uint32 halves, low half first, in
//               the field order of the struct, the overflow flags among them, and for a schema that stores
//               numeric_values one word more: the true number of numeric values); then, required on CUDA and ignored
//               on the CPU, a uint8 scratch of at least scratch_bytes(handle, N, device, derived) + 255 bytes
// Both targets give the capacity form's result: the arrays hold the batch and are zero past its sizes, or are all
// zero when a flag is set (1: a capacity, 2: the index type, 4: an invalid row). A batch with an invalid row reports the
// sizes of its valid rows on both targets (an invalid row counts as an empty graph), with the flag 4 and the flags of
// those sizes. A schema with relation definitions has no call of this target.
//
// The target mymyr_encode_flat_blocks: mymyr_encode_flat for the schemas that have arrays beyond its results, those
// with the Simple graph or with shared statics, which only this target takes.
//   operands    those of mymyr_encode_flat
//   attributes  those of mymyr_encode_flat, and static_instances and static_args, the capacities of the static blocks
//               (0 unless the schema shares its statics)
//   results     the 27 arrays of mymyr.encoding.jax._ARRAYS in their order (an array the schema does not store is
//               [0]): those of mymyr_encode_flat with node_offsets, node_label, edge_offsets, edge_index [2, 2 args] and
//               edge_label before numeric_values (node_label sized by encoding::simple_node_capacity) and
//               static_task_ids, static_offsets, static_arg_offsets, static_args and static_relations after it; then
//               sizes uint32 [S, 2], which with shared statics end with the three words of encoding::StaticSizes
//               (instances, tuples, args); then the scratch, which on CUDA takes scratch_bytes(handle, N, device,
//               derived, args) + 255 bytes (a Simple graph without relations fills its relation arrays there)
//
// The target mymyr_encode_flat_v2: the encoder's call signature (mymyr/encoding/call.hpp, version 2) with the u64 words
// of its word operands and its size words as uint32 halves (low half first), for every flat schema with relational
// output, relation definitions included.
//   attributes  handle; present int64 [operands + 1] (1 for each operand of the logical signature that the call
//               passes, then 1 for the live rows: the variant); capacities int64 [4 + collections] (entities, args,
//               targets, history, then one per collection of the definition); threads (the CPU target's workers)
//   operands    the variant's operands; results: the variant's results, then, required on CUDA and ignored on the CPU,
//               a uint8 scratch of at least call_scratch_bytes(...) + 255 bytes
// Every call checks the types, ranks and extents of its buffers against the variant, which its first call binds for
// their shape (on CUDA the initialize stage: the encode is prepared there).
//
// The target mymyr_literal_slots: the lookup of literals (encoding::resolve_literals, cuda::literal_slots).
//   attributes  handle
//   operands    predicates int32 [N] (table predicate ids), objects int32 [N, k] (instance-local ids, padded with -1),
//               task_ids int32 [N] (or [0]: every literal is of instance 0)
//   results     kinds uint8 [N] (encoding::LiteralKind), slots int32 [N] (-1 without a slot), status uint32 [2] (a u64
//               as halves, low half first: 4 if a literal is invalid, else 0)
//
// State and lifetime: the instantiate stage looks the handle up once and keeps the encoder's entry as the call's
// state, which XLA destroys with the executable; the registry and every executable that calls the encoder keep it
// alive, so a compiled function keeps working after unregister(). On CUDA the initialize stage (before XLA runs a call
// or traces it into a command buffer) uploads the encoder's context to the call's device once and holds an
// acquisition of it for the entry's and executable's lifetimes. The execute stage uses XLA's stream and scratch. Non-captured calls record completion events; captured calls enqueue only memsets and
// kernels, so the target is command-buffer compatible. Device retirement waits on the completion events in its own
// stream and releases its owners on a host worker.

#include "ffi_registry.hpp"
#include "typing.hpp"

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/core/threads.hpp"
#include "mymyr/encoding/call.hpp"
#include "mymyr/encoding/encoder.hpp"
#include "mymyr/encoding/literals.hpp"

#if defined(MYMYR_HAS_CUDA)
#include "capture_scope.hpp"
#include "encoding_call.hpp"
#include "deferred_release.hpp"
#include "mymyr/cuda/encoding.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/waits.hpp"
#endif

#if defined(MYMYR_HAS_XLA_FFI)
#include "ffi_handlers.hpp"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mymyr::python
{
using namespace nb::literals;

std::shared_ptr<const encoding::FlatEncoder> flat_encoder_of(nb::handle obj);  // encoding_bindings.cpp

namespace
{
/// A registered encoder: the encoder, the CPU target's pool and scratch, and per CUDA device the uploaded context.
struct EncoderEntry : FfiEntry
{
    std::shared_ptr<const encoding::FlatEncoder> encoder;

    // The CPU target: one call at a time (the scratch), on the pool of the call's thread count. The pools stay, so
    // that calls alternating between thread counts build none after the first of each.
    std::mutex host_mutex;
    encoding::EncodeScratch scratch;
    std::map<u32, std::shared_ptr<ThreadPool>> pools;
    static constexpr usize k_max_pools = 4;

    std::atomic<u64> cpu_calls{0}, cuda_calls{0}, captured_calls{0}, pools_built{0};

    explicit EncoderEntry(std::shared_ptr<const encoding::FlatEncoder> e) : encoder(std::move(e)) {}

    /// The pool of `threads` workers (the caller holds host_mutex).
    ThreadPool& pool_of(u32 threads)
    {
        auto it = pools.find(threads);
        if (it == pools.end())
        {
            if (pools.size() >= k_max_pools)
                pools.clear();
            it = pools.emplace(threads, std::make_shared<ThreadPool>(threads)).first;
            ++pools_built;
        }
        return *it->second;
    }

#if defined(MYMYR_HAS_CUDA)
    /// The encoder on one device: its own device context, the uploaded encoding context and an acquisition of it that
    /// every call of the device uses.
    struct Device
    {
        int ordinal = 0;
        cuda::ContextPtr ctx;
        std::unique_ptr<cuda::DeviceEncoder> encoder;
        std::optional<cuda::EncodingAcquisition> held;

        Device() = default;
        Device(const Device&) = delete;
        Device& operator=(const Device&) = delete;
        std::mutex uses_mutex;
        std::vector<std::unique_ptr<cuda::Event>> last_uses;
        std::atomic<bool> failed{false};

        void record(cudaStream_t stream)
        {
            std::lock_guard lock(uses_mutex);
            cuda::detail::RelaxedCaptureScope capture_mode;
            std::erase_if(last_uses, [](const auto& event) { return event->done(); });
            auto ready = std::make_unique<cuda::Event>();
            ready->record(stream);
            last_uses.push_back(std::move(ready));
        }

        ~Device()
        {
            if (!ctx)
                return;
            struct Resources
            {
                cuda::ContextPtr ctx;
                std::unique_ptr<cuda::DeviceEncoder> encoder;
                std::optional<cuda::EncodingAcquisition> held;
            };
            const Detached detached;
            cuda::detail::RelaxedCaptureScope capture_mode;
            std::shared_ptr<Resources> retiring;
            try
            {
                cuda::DeviceGuard guard(ordinal);
                // Executables retain captured calls. Events cover eager calls even if XLA destroys their streams.
                if (failed.load())
                    throw std::runtime_error("mymyr: encoding: device execution failed");
                for (const auto& ready : last_uses)
                    ready->wait_on(ctx->stream());
                retiring = std::make_shared<Resources>();
                retiring->ctx = ctx;
                retiring->encoder = std::move(encoder);
                if (held)
                {
                    retiring->held.emplace(std::move(*held));
                    held.reset();
                }
                cuda::detail::release_after(ctx, retiring, []() noexcept { ++leaked_devices; });
            }
            catch (...)
            {
                // A failed device may still read its generation; keep it until driver teardown.
                if (!retiring)
                    retiring = std::make_shared<Resources>(Resources{std::move(ctx), std::move(encoder), std::move(held)});
                (void)new std::shared_ptr<Resources>(std::move(retiring));
                ++leaked_devices;
            }
        }
    };
    static inline std::atomic<u64> leaked_devices{0};
    std::mutex devices_mutex;
    std::map<int, std::shared_ptr<Device>> devices;

    /// The encoder on device `ordinal`, uploaded and acquired on first use (allocates and waits for the upload, so it
    /// runs outside a capture: in the initialize stage).
    std::shared_ptr<Device> device(int ordinal, bool create)
    {
        std::lock_guard lock(devices_mutex);
        std::shared_ptr<Device>& d = devices[ordinal];
        if (!d && create)
        {
            const cuda::PassiveWaits constructing;
            auto made = std::make_shared<Device>();
            made->ordinal = ordinal;
            made->ctx = cuda::DeviceContext::create(ordinal);
            made->encoder = std::make_unique<cuda::DeviceEncoder>(made->ctx, encoder);
            made->held.emplace(made->encoder->context().acquire());
            cuda::DeviceGuard guard(ordinal);
            cuda::wait(made->held->stream(), "the upload of the encoding context");
            d = std::move(made);
        }
        return d;
    }
#endif
};
using EntryPtr = std::shared_ptr<EncoderEntry>;

EntryPtr entry_of(i64 handle)
{
    EntryPtr e = ffi_registry().find_as<EncoderEntry>(handle);
    if (!e)
        throw nb::value_error(("mymyr: encoding: no encoder is registered under handle " + std::to_string(handle)).c_str());
    return e;
}

// ------------------------------------------------------------------------------------------------ FFI handlers

#if defined(MYMYR_HAS_XLA_FFI)
namespace ffi = xla::ffi;

/// The state of one mymyr_encode_flat call site of an executable: the encoder's entry. Each platform's XLA runtime
/// keeps a type registry of its own (the CUDA one is a plugin library) and assigns its own type id, so each platform
/// has its own state type: 0 the CPU, 1 CUDA.
template<int Platform>
struct EncodeCall
{
    static ffi::TypeId id;
    EntryPtr entry;
#if defined(MYMYR_HAS_CUDA)
    std::mutex devices_mutex;
    std::map<int, std::shared_ptr<EncoderEntry::Device>> devices;

    std::shared_ptr<EncoderEntry::Device> device(int ordinal, bool create)
    {
        std::lock_guard lock(devices_mutex);
        auto& d = devices[ordinal];
        if (!d)
            d = entry->device(ordinal, create);
        return d;
    }
#endif
};
template<int Platform>
ffi::TypeId EncodeCall<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_encode_call_info = ffi::MakeTypeInfo<EncodeCall<Platform>>();
using CpuCall = EncodeCall<0>;
using CudaCall = EncodeCall<1>;

[[noreturn]] void fail(const std::string& msg) { throw FfiFailure("mymyr: encoding: " + msg); }

/// The arrays of a batch in the order of mymyr.encoding.jax._ARRAYS: the results of mymyr_encode_flat_blocks.
namespace array
{
enum : usize
{
    task_ids,
    num_objects,
    entity_offsets,
    entity_role,
    entity_ref,
    relation_counts,
    relation_offsets,
    relation_arg_offsets,
    relation_args,
    goal_complete,
    target_offsets,
    target_entity,
    target_group,
    history_offsets,
    history_entity,
    history_dt,
    node_offsets,
    node_label,
    edge_offsets,
    edge_index,
    edge_label,
    numeric_values,
    static_task_ids,
    static_offsets,
    static_arg_offsets,
    static_args,
    static_relations,
    count
};
constexpr const char* names[count] = {
    "task_ids",        "num_objects",      "entity_offsets",       "entity_role",     "entity_ref",
    "relation_counts", "relation_offsets", "relation_arg_offsets", "relation_args",   "goal_complete",
    "target_offsets",  "target_entity",    "target_group",         "history_offsets", "history_entity",
    "history_dt",      "node_offsets",     "node_label",           "edge_offsets",    "edge_index",
    "edge_label",      "numeric_values",   "static_task_ids",      "static_offsets",  "static_arg_offsets",
    "static_args",     "static_relations"};
}  // namespace array

/// The results of mymyr_encode_flat before the sizes and the scratch: the arrays without those of the Simple graph and
/// of the static blocks.
constexpr usize k_flat_results = 17;
/// The array of result `k` of mymyr_encode_flat (`blocks` false) or of mymyr_encode_flat_blocks.
constexpr usize array_of(usize k, bool blocks) { return blocks || k < array::node_offsets ? k : array::numeric_values; }

/// A pair of row inputs as u64 words: rows and words per row (uint32 [rows, 2 words], or [0]: absent).
struct Words
{
    const u64* data = nullptr;
    u64 rows = 0;
    u32 words = 0;
};

Words words_of(const ffi::AnyBuffer& b, const char* name)
{
    if (b.element_type() != ffi::DataType::U32)
        fail(std::string("'") + name + "' must be uint32 (the u64 words as halves)");
    Words w;
    if (b.element_count() == 0)
        return w;
    const auto dims = b.dimensions();
    if (dims.size() != 2 || dims[1] % 2 != 0)
        fail(std::string("'") + name + "' must be [rows, 2 words] uint32");
    if (reinterpret_cast<std::uintptr_t>(b.untyped_data()) % 8 != 0)
        fail(std::string("'") + name + "' is not 8-byte aligned");
    w.data = static_cast<const u64*>(b.untyped_data());
    w.rows = static_cast<u64>(dims[0]);
    w.words = static_cast<u32>(dims[1] / 2);
    return w;
}

/// A set of mask layers per row as u64 words: rows, layers and words per layer (uint32 [rows, layers, 2 words], or
/// [0]: absent). `data` is null when the array has no entries.
struct Layers
{
    const u64* data = nullptr;
    u64 rows = 0;
    u32 layers = 0;
    u32 words = 0;
    bool given = false;
};

Layers layers_of(const ffi::AnyBuffer& b, const char* name)
{
    if (b.element_type() != ffi::DataType::U32)
        fail(std::string("'") + name + "' must be uint32 (the u64 words as halves)");
    const auto dims = b.dimensions();
    Layers l;
    if (dims.size() == 1 && dims[0] == 0)
        return l;
    if (dims.size() != 3 || dims[2] % 2 != 0)
        fail(std::string("'") + name + "' must be [rows, layers, 2 words] uint32");
    l.given = true;
    l.rows = static_cast<u64>(dims[0]);
    l.layers = static_cast<u32>(dims[1]);
    l.words = static_cast<u32>(dims[2] / 2);
    if (b.element_count() == 0)
        return l;
    if (reinterpret_cast<std::uintptr_t>(b.untyped_data()) % 8 != 0)
        fail(std::string("'") + name + "' is not 8-byte aligned");
    l.data = static_cast<const u64*>(b.untyped_data());
    return l;
}

/// The operands of mymyr_encode_flat, in order.
namespace operand
{
enum : usize
{
    states,
    task_ids,
    derived,
    goal_pos,
    goal_neg,
    goal_derived_pos,
    goal_derived_neg,
    subgoal_pos,
    subgoal_neg,
    subgoal_derived_pos,
    subgoal_derived_neg,
    history_pos,
    history_neg,
    history_dt,
    history_count,
    history_derived_pos,
    history_derived_neg,
    live,
    goal_constants,
    subgoal_constants,
    history_action_schema,
    history_action_binding,
    action_offsets,
    action_schema,
    action_binding,
    action_parent,
    action_index,
    action_status,
    previous,
    previous_derived,
    count
};
constexpr const char* names[count] = {
    "states",          "task_ids",          "derived",           "goal_pos",           "goal_neg",
    "goal_derived_pos", "goal_derived_neg", "subgoal_pos",       "subgoal_neg",        "subgoal_derived_pos",
    "subgoal_derived_neg", "history_pos",   "history_neg",       "history_dt",         "history_count",
    "history_derived_pos", "history_derived_neg", "live", "goal_constants", "subgoal_constants",
    "history_action_schema", "history_action_binding", "action_offsets", "action_schema", "action_binding",
    "action_parent", "action_index", "action_status", "previous", "previous_derived"};
}  // namespace operand

/// One call's inputs and destinations, checked against the encoder (shapes and dtypes; the rows' contents are the
/// targets' to check).
struct Call
{
    u64 graphs = 0;
    Words states;
    const i32* task_ids = nullptr;
    Words derived, goal_pos, goal_neg, goal_derived_pos, goal_derived_neg;
    Words previous, previous_derived;
    encoding::LayerInput subgoals{};
    encoding::HistoryInput history{};
    encoding::ConstantInput goal_constants{}, subgoal_constants{};
    rl::Expansion actions;  // offsets: null without expansion rows
    const i32* action_status = nullptr;
    const i64* live = nullptr;  // the live rows, or null: every row
    encoding::BatchShape capacities;
    encoding::StaticShape statics{};             // the capacities of the static blocks
    std::array<void*, array::count> arrays{};    // null: absent or without entries
    std::array<u64, array::count> bytes{};
    encoding::FlatSizes* sizes = nullptr;
    u64* numeric_size = nullptr;  // the word after the sizes: the numeric values of a schema that stores them
    encoding::StaticSizes* static_sizes = nullptr;  // the words after those: the static blocks of shared statics
    u64 size_words = 0;
    u32 numeric_words = 0;        // the numeric words at the end of each state row (the table's)
    bool stores_numeric = false;
    void* scratch = nullptr;
    u64 scratch_bytes = 0;
};

u64 index_bytes(const encoding::FlatEncoder& enc)
{
    return enc.schema().options().index == encoding::IndexType::I64 ? 8 : 4;
}

/// The masks `p` and `n` (checked to be a pair) as the fluent or the derived masks of `l`; one row for every graph
/// has a stride of 0.
void set_layers(const Call& c, const Layers& p, const Layers& n, encoding::LayerInput& l, bool derived)
{
    const u64 stride = p.rows == 1 && c.graphs != 1 ? 0 : u64{p.layers} * p.words;
    if (derived)
    {
        l.derived_pos = p.data;
        l.derived_neg = n.data;
        l.derived_stride = stride;
        l.derived_words = p.words;
    }
    else
    {
        l.pos = p.data;
        l.neg = n.data;
        l.stride = stride;
        l.layers = p.layers;
        l.words = p.words;
    }
}

/// The expansion rows of a call: an operand [0] is absent (an expansion without rows keeps its offsets [N + 1] and a
/// binding [0, B]).
void set_actions(const EncoderEntry& e, const std::array<ffi::AnyBuffer, operand::count>& buffers, Call& c)
{
    static constexpr i32 none = 0;
    auto ints = [&](usize k) -> i32* {
        const ffi::AnyBuffer& b = buffers[k];
        if (b.element_type() != ffi::DataType::S32)
            fail(std::string("'") + operand::names[k] + "' must be int32");
        return b.element_count() ? static_cast<i32*>(b.untyped_data()) : nullptr;
    };
    rl::Expansion& x = c.actions;
    x.offsets = ints(operand::action_offsets);
    x.schema = ints(operand::action_schema);
    x.binding = ints(operand::action_binding);
    x.parent = ints(operand::action_parent);
    x.index = ints(operand::action_index);
    c.action_status = ints(operand::action_status);
    if (!x.offsets)
    {
        if (x.schema || x.binding || x.parent || x.index || c.action_status)
            fail("expansion rows need their offsets");
        return;
    }
    if (!e.encoder->schema().reads_actions())
        fail("actions are given, but the schema has no action relations");
    if (buffers[operand::action_offsets].element_count() != c.graphs + 1)
        fail("'action_offsets' must have one entry per state and one more");
    if (c.action_status && buffers[operand::action_status].element_count() != 1)
        fail("'action_status' is one word");
    x.capacity = buffers[operand::action_schema].element_count();
    const auto dims = buffers[operand::action_binding].dimensions();
    if (dims.size() != 2 || static_cast<u64>(dims[0]) != x.capacity)
        fail("'action_binding' must be int32 [rows, objects] with as many rows as 'action_schema'");
    x.label_width = static_cast<u32>(dims[1]);
    if (x.label_width < e.encoder->table().label_width())
        fail("the expansion rows have bindings of " + std::to_string(x.label_width) +
             " objects, fewer than the table's label width " + std::to_string(e.encoder->table().label_width()));
    for (const usize k : {operand::action_parent, operand::action_index})
        if (buffers[k].element_count() != 0 && buffers[k].element_count() != x.capacity)
            fail(std::string("'") + operand::names[k] + "' must have one entry per expansion row");
    // rows without entries (the encoders take a null array for a missing one)
    if (!x.schema)
        x.schema = const_cast<i32*>(&none);
    if (!x.binding)
        x.binding = const_cast<i32*>(&none);
}

/// The attributes of a call: the capacities, and whether it is one of mymyr_encode_flat_blocks.
struct Attributes
{
    i64 args = 0, entities = 0, history = 0, numeric = 0, targets = 0, static_instances = 0, static_args = 0;
    bool blocks = false;
};

Call call_of(const EncoderEntry& e, const Attributes& at, const ffi::RemainingArgs& ops, const ffi::RemainingRets& rets,
             bool scratch_required)
{
    const auto [args, entities, history, numeric, targets, static_instances, static_args, blocks] = at;
    const char* target = blocks ? "mymyr_encode_flat_blocks" : "mymyr_encode_flat";
    const encoding::FlatEncoder& enc = *e.encoder;
    const encoding::EncodingSchema& schema = enc.schema();
    Call c;
    if (schema.custom())
        fail("the schema binds relation definitions: its calls are those of mymyr_encode_flat_v2");
    if (args < 0 || entities < 0 || targets < 0 || history < 0 || numeric < 0 || static_instances < 0 || static_args < 0)
        fail("the capacities must be at least 0");
    const bool simple = schema.emits_simple(), shared = schema.shared_statics();
    if (blocks != (simple || shared))
        fail(blocks ? "the schema has neither the Simple graph nor shared statics: its calls are those of "
                      "mymyr_encode_flat"
                    : "the schema has the Simple graph or shared statics: its calls are those of "
                      "mymyr_encode_flat_blocks");
    if (!shared && (static_instances != 0 || static_args != 0))
        fail("repeated statics take no static capacities");
    c.stores_numeric = schema.stores_numeric_values();
    if (numeric != 0 && !c.stores_numeric)
        fail("the schema stores no numeric values, so its numeric capacity is 0");
    if (ops.size() != operand::count)
        fail(std::string(target) + " has " + std::to_string(operand::count) + " operands, not " +
             std::to_string(ops.size()));
    std::array<ffi::AnyBuffer, operand::count> buffers = [&]<usize... K>(std::index_sequence<K...>) {
        auto one = [&](usize k) {
            auto b = ops.get<ffi::AnyBuffer>(k);
            if (!b.has_value())
                fail(std::string("the operand '") + operand::names[k] + "' must be a buffer");
            return *b;
        };
        return std::array<ffi::AnyBuffer, operand::count>{one(K)...};
    }(std::make_index_sequence<operand::count>{});
    const ffi::AnyBuffer& states = buffers[operand::states];
    const ffi::AnyBuffer& task_ids = buffers[operand::task_ids];
    if (states.element_type() != ffi::DataType::U32)
        fail("'states' must be uint32 (the u64 words as halves)");
    const auto sdims = states.dimensions();
    if (sdims.size() != 2 || sdims[1] % 2 != 0)
        fail("'states' must be [N, 2 W] uint32");
    c.graphs = static_cast<u64>(sdims[0]);
    if (c.graphs && reinterpret_cast<std::uintptr_t>(states.untyped_data()) % 8 != 0)
        fail("'states' is not 8-byte aligned");
    c.states = {c.graphs ? static_cast<const u64*>(states.untyped_data()) : nullptr, c.graphs,
                static_cast<u32>(sdims[1] / 2)};
    c.numeric_words = enc.table().numeric_words();
    if (c.states.words < c.numeric_words)
        fail("'states' has " + std::to_string(c.states.words) + " words per row, fewer than the " +
             std::to_string(c.numeric_words) + " numeric words that the rows of the table end with");
    if (task_ids.element_type() != ffi::DataType::S32)
        fail("'task_ids' must be int32");
    if (task_ids.element_count() != 0 && task_ids.element_count() != c.graphs)
        fail("'task_ids' must have one entry per row");
    if (task_ids.element_count() == 0 && c.graphs && enc.table().size() > 1)
        fail("task_ids are required for a table of several instances");
    c.task_ids = task_ids.element_count() ? static_cast<const i32*>(task_ids.untyped_data()) : nullptr;
    c.derived = words_of(buffers[operand::derived], "derived");
    if (c.derived.data && c.derived.rows != c.graphs)
        fail("'derived' must have one row per state");
    if (c.derived.data && c.derived.words < enc.context().max_derived_words())
        fail("'derived' needs " + std::to_string(enc.context().max_derived_words()) + " words per row");
    const ffi::AnyBuffer& previous = buffers[operand::previous];
    c.previous = words_of(previous, "previous");
    c.previous_derived = words_of(buffers[operand::previous_derived], "previous_derived");
    const bool given = previous.dimensions().size() == 2;  // also without entries: no rows, or states without words
    if (given != schema.reads_previous())
        fail(given ? "previous states are given, but no part of the goals in the schema compares with them"
                   : "this schema compares with a previous state: pass previous=, at the first state of an episode the "
                     "states themselves");
    if (given && !std::ranges::equal(previous.dimensions(), sdims))
        fail("'previous' must have the shape of 'states'");
    if (c.previous_derived.data && !given)
        fail("'previous_derived' is given without 'previous'");
    if (c.previous_derived.data && (c.previous_derived.rows != c.graphs ||
                                    c.previous_derived.words < enc.context().max_derived_words()))
        fail("'previous_derived' needs one row per state of " + std::to_string(enc.context().max_derived_words()) +
             " words");
    c.goal_pos = words_of(buffers[operand::goal_pos], "goal_pos");
    c.goal_neg = words_of(buffers[operand::goal_neg], "goal_neg");
    c.goal_derived_pos = words_of(buffers[operand::goal_derived_pos], "goal_derived_pos");
    c.goal_derived_neg = words_of(buffers[operand::goal_derived_neg], "goal_derived_neg");
    auto pair = [&](const Words& p, const Words& n, const char* what) {
        if ((p.data == nullptr) != (n.data == nullptr) || p.rows != n.rows || p.words != n.words)
            fail(std::string(what) + " are two masks of the same shape");
        if (p.data && p.rows != c.graphs && p.rows != 1)
            fail(std::string(what) + " have one row per state or one row for all");
    };
    pair(c.goal_pos, c.goal_neg, "goal_pos and goal_neg");
    pair(c.goal_derived_pos, c.goal_derived_neg, "goal_derived_pos and goal_derived_neg");
    if (c.goal_derived_pos.data && !c.goal_pos.data)
        fail("the derived goal masks need the goal masks over the fluent slots");
    if (c.goal_pos.data && !schema.has_goal_complete())
        fail("goals are given, but the schema has no goal relations");

    // the subgoal layers and the history steps
    std::array<Layers, operand::count> layers{};
    for (const usize k : {operand::subgoal_pos, operand::subgoal_neg, operand::subgoal_derived_pos,
                          operand::subgoal_derived_neg, operand::history_pos, operand::history_neg,
                          operand::history_derived_pos, operand::history_derived_neg})
        layers[k] = layers_of(buffers[k], operand::names[k]);
    auto layer_pair = [&](usize at, bool may_share) {
        const Layers &p = layers[at], &n = layers[at + 1];
        const std::string what = std::string(operand::names[at]) + " and " + operand::names[at + 1];
        if (p.given != n.given || p.rows != n.rows || p.layers != n.layers || p.words != n.words)
            fail(what + " are two arrays of masks of the same shape");
        if (p.given && p.rows != c.graphs && !(may_share && p.rows == 1))
            fail(what + (may_share ? " have one row per state or one row for all" : " have one row per state"));
    };
    layer_pair(operand::subgoal_pos, true);
    layer_pair(operand::subgoal_derived_pos, true);
    layer_pair(operand::history_pos, false);
    layer_pair(operand::history_derived_pos, false);
    const Layers& sub = layers[operand::subgoal_pos];
    Layers steps = layers[operand::history_pos];
    // the actions of the history steps: int32 [N, H] and [N, H, B], or [0]; with them the masks may be [0] (steps of
    // actions alone, as many as the schema array has)
    const ffi::AnyBuffer& action_schema = buffers[operand::history_action_schema];
    const ffi::AnyBuffer& action_binding = buffers[operand::history_action_binding];
    const auto schema_dims = action_schema.dimensions(), binding_dims = action_binding.dimensions();
    const bool actions = !(schema_dims.size() == 1 && schema_dims[0] == 0);
    if (action_schema.element_type() != ffi::DataType::S32 || action_binding.element_type() != ffi::DataType::S32)
        fail("'history_action_schema' and 'history_action_binding' must be int32");
    if (actions != !(binding_dims.size() == 1 && binding_dims[0] == 0))
        fail("the history actions need both their schema and their binding");
    if (actions)
    {
        if (!schema.options().history_actions)
            fail("history actions are given, but the schema has no history actions (history_actions)");
        if (schema_dims.size() != 2 || binding_dims.size() != 3)
            fail("'history_action_schema' and 'history_action_binding' must be int32 [N, H] and [N, H, B]");
        if (!steps.given)
        {
            steps.given = true;
            steps.rows = c.graphs;
            steps.layers = static_cast<u32>(schema_dims[1]);
        }
        if (static_cast<u64>(schema_dims[0]) != c.graphs || static_cast<u64>(schema_dims[1]) != steps.layers ||
            binding_dims[0] != schema_dims[0] || binding_dims[1] != schema_dims[1])
            fail("'history_action_schema' and 'history_action_binding' must have a row per state and an entry per "
                 "history step");
        if (static_cast<u64>(binding_dims[2]) < enc.table().label_width())
            fail("the history actions have bindings of " + std::to_string(binding_dims[2]) +
                 " columns, below the table's largest action arity " + std::to_string(enc.table().label_width()));
        if (action_schema.element_count())
        {
            c.history.action_schema = static_cast<const i32*>(action_schema.untyped_data());
            c.history.action_binding =
                action_binding.element_count() ? static_cast<const i32*>(action_binding.untyped_data()) : nullptr;
        }
        c.history.action_width = static_cast<u32>(binding_dims[2]);
    }
    if (layers[operand::subgoal_derived_pos].given &&
        (!sub.given || layers[operand::subgoal_derived_pos].layers != sub.layers))
        fail("the derived subgoal masks need the subgoal masks over the fluent slots, with as many layers");
    if (layers[operand::history_derived_pos].given &&
        (!steps.given || layers[operand::history_derived_pos].layers != steps.layers))
        fail("the derived history masks need the history masks over the fluent slots, with as many steps");
    if (sub.layers != 0 && !schema.has_subgoals())
        fail("subgoal layers are given, but the schema has no subgoal relations");
    if (sub.layers > schema.options().max_goal_level)
        fail(std::to_string(sub.layers) + " subgoal layers are given, the schema has " +
             std::to_string(schema.options().max_goal_level) + " levels");
    if (steps.layers != 0 && !schema.has_history())
        fail("history steps are given, but the schema has no history relations");
    // dt [N, H] and count [N] of the history, or [0]: absent
    auto ints = [&](usize k, std::initializer_list<u64> shape) -> const i32* {
        const ffi::AnyBuffer& b = buffers[k];
        const auto dims = b.dimensions();
        std::string want = "[";
        for (const u64 d : shape)
            want += (want.size() > 1 ? ", " : "") + std::to_string(d);
        want += "]";
        if (b.element_type() != ffi::DataType::S32)
            fail(std::string("'") + operand::names[k] + "' must be int32 " + want);
        if (dims.size() == 1 && dims[0] == 0)
            return nullptr;
        if (!steps.given)
            fail(std::string("'") + operand::names[k] + "' is given without the history masks");
        bool same = dims.size() == shape.size();
        for (usize d = 0; same && d < shape.size(); ++d)
            same = static_cast<u64>(dims[d]) == shape.begin()[d];
        if (!same)
            fail(std::string("'") + operand::names[k] + "' must be int32 " + want);
        return b.element_count() ? static_cast<const i32*>(b.untyped_data()) : nullptr;
    };
    c.history.dt = ints(operand::history_dt, {c.graphs, steps.layers});
    c.history.count = ints(operand::history_count, {c.graphs});
    if (steps.layers != 0 && c.graphs != 0 && !c.history.dt)
        fail("the history steps need their dt");
    set_layers(c, sub, layers[operand::subgoal_neg], c.subgoals, false);
    set_layers(c, layers[operand::subgoal_derived_pos], layers[operand::subgoal_derived_neg], c.subgoals, true);
    set_layers(c, steps, layers[operand::history_neg], c.history.masks, false);
    set_layers(c, layers[operand::history_derived_pos], layers[operand::history_derived_neg], c.history.masks, true);
    const ffi::AnyBuffer& live = buffers[operand::live];
    if (live.element_type() != ffi::DataType::U32 || (live.element_count() != 0 && live.element_count() != 2))
        fail("'live' must be uint32 [2] (the live rows as an int64) or [0]");
    if (live.element_count())
    {
        if (reinterpret_cast<std::uintptr_t>(live.untyped_data()) % 8 != 0)
            fail("'live' is not 8-byte aligned");
        c.live = static_cast<const i64*>(live.untyped_data());
    }
    // the constant literals: int32 [M, K, C] (M = N, or 1 for every row) or [0]
    auto constants = [&](usize k, bool masks) -> encoding::ConstantInput {
        const ffi::AnyBuffer& b = buffers[k];
        const auto dims = b.dimensions();
        if (b.element_type() != ffi::DataType::S32 || !(dims.size() == 3 || (dims.size() == 1 && dims[0] == 0)))
            fail(std::string("'") + operand::names[k] + "' must be int32 [rows, literals, columns] or [0]");
        if (dims.size() == 1 || b.element_count() == 0)
            return {};
        if (!masks)
            fail(std::string("'") + operand::names[k] + "' is given without their masks");
        const u64 rows = static_cast<u64>(dims[0]);
        if (rows != c.graphs && rows != 1)
            fail(std::string("'") + operand::names[k] + "' must have one row per state or one row for all");
        const u32 capacity = static_cast<u32>(dims[1]), width = static_cast<u32>(dims[2]);
        if (const u32 need = encoding::detail::k_constant_objects + enc.context().max_arity(); width < need)
            fail(std::string("'") + operand::names[k] + "' has " + std::to_string(width) + " columns, at least " +
                 std::to_string(need) + " are needed (3 + the widest predicate's arity)");
        return {static_cast<const i32*>(b.untyped_data()), rows == 1 && c.graphs != 1 ? 0 : u64{capacity} * width,
                capacity, width};
    };
    c.goal_constants = constants(operand::goal_constants, c.goal_pos.data != nullptr || c.goal_pos.rows != 0);
    c.subgoal_constants = constants(operand::subgoal_constants, sub.layers != 0);
    set_actions(e, buffers, c);
    c.capacities = {c.graphs, static_cast<u64>(entities), static_cast<u64>(args), static_cast<u64>(targets),
                    static_cast<u64>(history), static_cast<u64>(numeric)};

    c.statics = {static_cast<u64>(static_instances), static_cast<u64>(static_args)};

    const usize results = blocks ? array::count : k_flat_results;
    const usize expected = results + 1 + (scratch_required ? 1 : 0);
    if (rets.size() != expected && !(rets.size() == results + 2 && !scratch_required))
        fail(std::string(target) + " has " + std::to_string(expected) + " results here, not " +
             std::to_string(rets.size()));
    const u64 I = index_bytes(enc);
    const u64 G = c.graphs, R = schema.num_relations(), Rs = schema.static_relations().size();
    const bool entity_arrays = !schema.implicit_entity_arrays();
    const bool relations = schema.emits_relations();
    const bool counts = relations && schema.emits_counts();
    const bool goal = schema.has_goal_complete();
    const bool has_targets = schema.has_targets();
    const bool has_history = schema.has_history();
    const u64 nodes = encoding::simple_node_capacity(G, c.capacities, schema.argumentless_relations());
    const u64 blocks_cells = c.statics.instances * Rs + 1;
    // the elements and element size of every array (0 elements: absent)
    const std::array<std::pair<u64, u64>, array::count> want = {{
        {G, 4},
        {G, I},
        {G + 1, I},
        {entity_arrays ? c.capacities.entities : 0, 1},
        {entity_arrays ? c.capacities.entities : 0, I},
        {counts ? G * R : 0, I},
        {relations ? G * R + 1 : 0, I},
        {relations ? G * R + 1 : 0, I},
        {relations ? c.capacities.args : 0, I},
        {goal ? G : 0, 1},
        {has_targets ? G + 1 : 0, I},
        {has_targets ? c.capacities.targets : 0, I},
        {has_targets ? c.capacities.targets : 0, 1},
        {has_history ? G + 1 : 0, I},
        {has_history ? c.capacities.history : 0, I},
        {has_history ? c.capacities.history : 0, 4},
        {simple ? G + 1 : 0, I},
        {simple ? nodes : 0, 4},
        {simple ? G + 1 : 0, I},
        {simple ? 4 * c.capacities.args : 0, I},
        {simple ? 2 * c.capacities.args : 0, 4},
        {c.stores_numeric ? c.capacities.numeric : 0,
         schema.options().numeric_dtype == encoding::NumericDtype::F64 ? 8u : 4u},
        {shared ? c.statics.instances : 0, 4},
        {shared ? blocks_cells : 0, I},
        {shared ? blocks_cells : 0, I},
        {shared ? c.statics.args : 0, I},
        {shared ? Rs : 0, I},
    }};
    for (usize k = 0; k < results; ++k)
    {
        const usize a = array_of(k, blocks);
        auto r = rets.get<ffi::AnyBuffer>(k);
        if (!r.has_value())
            fail(std::string("the result '") + array::names[a] + "' must be a buffer");
        const ffi::AnyBuffer& b = **r;
        const auto [n, size] = want[a];
        if (b.element_count() != n || (n && ffi::ByteWidth(b.element_type()) != size))
            fail(std::string("the result '") + array::names[a] + "' must have " + std::to_string(n) +
                 " elements of " + std::to_string(size) + " bytes");
        c.arrays[a] = n ? b.untyped_data() : nullptr;
        c.bytes[a] = n * size;
    }
    auto s = rets.get<ffi::AnyBuffer>(results);
    const u64 base_words = sizeof(encoding::FlatSizes) / 8 + (c.stores_numeric ? 1 : 0);
    c.size_words = base_words + (shared ? sizeof(encoding::StaticSizes) / 8 : 0);
    if (!s.has_value() || (**s).size_bytes() != c.size_words * 8)
        fail("the result 'sizes' must be uint32 [" + std::to_string(c.size_words) + ", 2]");
    c.sizes = static_cast<encoding::FlatSizes*>((**s).untyped_data());
    if (c.stores_numeric)
        c.numeric_size = reinterpret_cast<u64*>(c.sizes + 1);
    if (shared)
        c.static_sizes = reinterpret_cast<encoding::StaticSizes*>(reinterpret_cast<u64*>(c.sizes) + base_words);
    if (rets.size() == results + 2)
    {
        auto x = rets.get<ffi::AnyBuffer>(results + 1);
        if (!x.has_value() || (**x).element_type() != ffi::DataType::U8)
            fail("the result 'scratch' must be uint8");
        c.scratch = (**x).untyped_data();
        c.scratch_bytes = (**x).size_bytes();
    }
    return c;
}

/// A goal mask pair as the encoders take it: a stride of 0 makes one row serve every graph.
template<class Input>
void set_goal(const Call& c, const Words& p, const Words& n, Input& in, bool derived)
{
    const u64 stride = p.rows == 1 && c.graphs != 1 ? 0 : p.words;
    if (derived)
    {
        in.goal_derived_pos = p.data;
        in.goal_derived_neg = n.data;
        in.goal_derived_stride = stride;
        in.goal_derived_words = p.words;
    }
    else
    {
        in.goal_pos = p.data;
        in.goal_neg = n.data;
        in.goal_stride = stride;
        in.goal_words = p.words;
    }
}

encoding::FlatBuffers buffers_of(const Call& c)
{
    const auto& a = c.arrays;
    encoding::FlatBuffers b;
    b.task_ids = static_cast<i32*>(a[array::task_ids]);
    b.num_objects = a[array::num_objects];
    b.entity_offsets = a[array::entity_offsets];
    b.entity_role = static_cast<u8*>(a[array::entity_role]);
    b.entity_ref = a[array::entity_ref];
    b.relation_counts = a[array::relation_counts];
    b.relation_offsets = a[array::relation_offsets];
    b.relation_arg_offsets = a[array::relation_arg_offsets];
    b.relation_args = a[array::relation_args];
    b.goal_complete = static_cast<u8*>(a[array::goal_complete]);
    b.target_offsets = a[array::target_offsets];
    b.target_entity = a[array::target_entity];
    b.target_group = static_cast<u8*>(a[array::target_group]);
    b.history_offsets = a[array::history_offsets];
    b.history_entity = a[array::history_entity];
    b.history_dt = static_cast<i32*>(a[array::history_dt]);
    b.node_offsets = a[array::node_offsets];
    b.node_label = static_cast<i32*>(a[array::node_label]);
    b.edge_offsets = a[array::edge_offsets];
    b.edge_index = a[array::edge_index];
    b.edge_label = static_cast<i32*>(a[array::edge_label]);
    b.edge_stride = a[array::edge_index] ? 2 * c.capacities.args : 0;
    b.numeric_values = a[array::numeric_values];
    b.static_task_ids = static_cast<i32*>(a[array::static_task_ids]);
    b.static_offsets = a[array::static_offsets];
    b.static_arg_offsets = a[array::static_arg_offsets];
    b.static_args = a[array::static_args];
    b.static_relations = a[array::static_relations];
    return b;
}

template<class Call>
Call* state_of(Call* call)
{
    if (!call || !call->entry)
        fail("the call has no encoder (its instantiate stage did not run)");
    return call;
}

template<class Call>
ffi::ErrorOr<std::unique_ptr<Call>> encode_instantiate(ffi::Dictionary attrs)
{
    const auto attr = attrs.get<i64>("handle");
    if (!attr.has_value())
        return ffi::Error::InvalidArgument("mymyr: encoding: a call without its 'handle' attribute");
    const i64 handle = attr.value();
    EntryPtr e = ffi_registry().find_as<EncoderEntry>(handle);
    if (!e)
        return ffi::Error::InvalidArgument("mymyr: encoding: no encoder is registered under handle " +
                                           std::to_string(handle) + " (see mymyr.encoding.jax.register)");
    auto call = std::make_unique<Call>();
    call->entry = std::move(e);
    return call;
}

// ---- CPU

void encode_host(EncoderEntry& e, const Call& c, i64 threads)
{
    ++e.cpu_calls;
    const encoding::EncodingSchema& schema = e.encoder->schema();
    const bool shared = schema.shared_statics();
    const u64 graphs = c.live ? encoding::live_graphs(*c.live, c.graphs) : c.graphs;
    const u32 refused =
        c.actions.offsets && c.graphs ? encoding::refused_actions(c.actions.offsets, c.action_status) : 0;
    if (graphs == 0 || refused)  // the empty batch: zero offsets and sizes
    {
        for (usize k = 0; k < array::count; ++k)
            if (c.arrays[k])
                std::memset(c.arrays[k], 0, c.bytes[k]);
        std::memset(c.sizes, 0, c.size_words * 8);
        c.sizes->overflow = refused;
        if (shared)
        {
            // as on the device: the blocks' sizes of the live rows, and the static relations of a batch without error
            *c.static_sizes = encoding::static_block_sizes(*e.encoder, c.task_ids, graphs);
            if (!refused && c.arrays[array::static_relations])
            {
                const auto relations = schema.static_relations();
                for (usize s = 0; s < relations.size(); ++s)
                    if (schema.options().index == encoding::IndexType::I64)
                        static_cast<i64*>(c.arrays[array::static_relations])[s] = relations[s];
                    else
                        static_cast<i32*>(c.arrays[array::static_relations])[s] = static_cast<i32>(relations[s]);
            }
        }
        return;
    }
    encoding::EncodeInput in;
    in.states = rl::StateBatchView{c.states.data, graphs, c.states.words - c.numeric_words, c.states.words,
                                   c.numeric_words};
    in.task_ids = c.task_ids;
    in.derived = c.derived.data;
    in.derived_stride = c.derived.words;
    if (schema.reads_previous())
        in.previous = {c.previous.data, graphs, c.states.words - c.numeric_words, c.states.words, c.numeric_words};
    in.previous_derived = c.previous_derived.data;
    in.previous_derived_stride = c.previous_derived.words;
    set_goal(c, c.goal_pos, c.goal_neg, in, false);
    set_goal(c, c.goal_derived_pos, c.goal_derived_neg, in, true);
    in.goal_constants = c.goal_constants;
    in.subgoals = c.subgoals;
    in.subgoal_constants = c.subgoal_constants;
    in.history = c.history;
    in.actions = c.actions.offsets ? &c.actions : nullptr;
    const encoding::FlatBuffers out = buffers_of(c);
    const encoding::StaticShape* statics = shared ? &c.statics : nullptr;
    encoding::FlatSizes sizes;
    encoding::ExtraSizes extra;
    {
        std::lock_guard lock(e.host_mutex);
        ThreadPool& pool = e.pool_of(resolve_threads(static_cast<u64>(std::max<i64>(threads, 0))));
        try
        {
            sizes = e.encoder->encode_into(in, c.capacities, out, pool, e.scratch, statics, &extra);
        }
        catch (const std::invalid_argument&)
        {
            // the rows' contents (a task id outside the table, a row, goal mask, subgoal layer or history step
            // narrower than its instance, a bit its instance has no atom for, a history count outside the row's
            // steps, a derived literal over a predicate the encoding leaves out, offsets that give it no slice of
            // the expansion rows): as on the device, the sizes of the valid rows with the input flag
            sizes = encoding::invalid_batch_sizes(*e.encoder, in, c.capacities, {}, pool, e.scratch, &extra, statics);
        }
    }
    if (sizes.overflow)
    {
        for (usize k = 0; k < array::count; ++k)
            if (c.arrays[k])
                std::memset(c.arrays[k], 0, c.bytes[k]);
    }
    else
    {
        e.encoder->clear_capacity_tails(out, sizes, extra, c.graphs, c.capacities, c.statics);
        if (graphs < c.graphs)  // the per-graph and per-cell entries past the live graphs
        {
            const u64 I = index_bytes(*e.encoder);
            const u64 R = schema.num_relations();
            auto zero_from = [&](usize k, u64 from, u64 size) {
                if (c.arrays[k] && from * size < c.bytes[k])
                    std::memset(static_cast<std::byte*>(c.arrays[k]) + from * size, 0, c.bytes[k] - from * size);
            };
            zero_from(array::task_ids, graphs, 4);
            zero_from(array::num_objects, graphs, I);
            zero_from(array::entity_offsets, graphs + 1, I);
            zero_from(array::relation_counts, graphs * R, I);
            zero_from(array::relation_offsets, graphs * R + 1, I);
            zero_from(array::relation_arg_offsets, graphs * R + 1, I);
            zero_from(array::goal_complete, graphs, 1);
            zero_from(array::target_offsets, graphs + 1, I);
            zero_from(array::history_offsets, graphs + 1, I);
            zero_from(array::node_offsets, graphs + 1, I);
            zero_from(array::edge_offsets, graphs + 1, I);
        }
    }
    std::memcpy(c.sizes, &sizes, sizeof sizes);
    if (c.numeric_size)
        *c.numeric_size = extra.numeric;
    if (c.static_sizes)
        *c.static_sizes = extra.statics;
}

ffi::Error encode_cpu(CpuCall* call, i64 args, i64 entities, i64 /*handle*/, i64 history, i64 numeric, i64 targets,
                      i64 threads, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded([&] {
        EncoderEntry& e = *state_of(call)->entry;
        encode_host(e, call_of(e, {args, entities, history, numeric, targets, 0, 0, false}, ops, rets, false), threads);
    });
}

ffi::Error encode_blocks_cpu(CpuCall* call, i64 args, i64 entities, i64 /*handle*/, i64 history, i64 numeric,
                             i64 static_args, i64 static_instances, i64 targets, i64 threads, ffi::RemainingArgs ops,
                             ffi::RemainingRets rets)
{
    return guarded([&] {
        EncoderEntry& e = *state_of(call)->entry;
        encode_host(e,
                    call_of(e, {args, entities, history, numeric, targets, static_instances, static_args, true}, ops,
                            rets, false),
                    threads);
    });
}

#define MYMYR_ENCODE_ATTRS                                                                                              \
    .Attr<i64>("args")                                                                                                  \
        .Attr<i64>("entities")                                                                                          \
        .Attr<i64>("handle")                                                                                            \
        .Attr<i64>("history")                                                                                           \
        .Attr<i64>("numeric")                                                                                           \
        .Attr<i64>("targets")                                                                                           \
        .Attr<i64>("threads")
#define MYMYR_ENCODE_BLOCKS_ATTRS                                                                                       \
    .Attr<i64>("args")                                                                                                  \
        .Attr<i64>("entities")                                                                                          \
        .Attr<i64>("handle")                                                                                            \
        .Attr<i64>("history")                                                                                           \
        .Attr<i64>("numeric")                                                                                           \
        .Attr<i64>("static_args")                                                                                       \
        .Attr<i64>("static_instances")                                                                                  \
        .Attr<i64>("targets")                                                                                           \
        .Attr<i64>("threads")
// the operands of `operand` (checked by call_of), then the results
#define MYMYR_ENCODE_OPERANDS .RemainingArgs().RemainingRets()

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_encode_instantiate_cpu, encode_instantiate<CpuCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_encode_cpu, encode_cpu,
                              ffi::Ffi::Bind().Ctx<ffi::State<CpuCall>>() MYMYR_ENCODE_ATTRS MYMYR_ENCODE_OPERANDS);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_encode_blocks_cpu, encode_blocks_cpu,
                              ffi::Ffi::Bind().Ctx<ffi::State<CpuCall>>()
                                  MYMYR_ENCODE_BLOCKS_ATTRS MYMYR_ENCODE_OPERANDS);

// ---- CUDA

#if defined(MYMYR_HAS_CUDA)
/// Scratch addresses are aligned to this many bytes (DeviceEncoder's requirement); the scratch result has this much
/// slack.
constexpr u64 k_scratch_align = 256;

/// The relation arrays that a fill of the Simple graph without relation outputs keeps in the scratch: the bytes of each
/// of the two offset arrays ([graphs * relations + 1]) and of the arguments, all 0 for any other schema.
struct RelationScratch
{
    u64 offsets = 0;
    u64 args = 0;
    [[nodiscard]] u64 bytes() const noexcept { return 2 * offsets + args; }
};

RelationScratch relation_scratch(const encoding::FlatEncoder& enc, u64 graphs, u64 args)
{
    const encoding::EncodingSchema& schema = enc.schema();
    if (!schema.emits_simple() || schema.emits_relations())
        return {};
    auto aligned = [](u64 bytes) { return (bytes + k_scratch_align - 1) / k_scratch_align * k_scratch_align; };
    return {aligned((graphs * schema.num_relations() + 1) * index_bytes(enc)), aligned(args * index_bytes(enc))};
}

void encode_device(cudaStream_t st, i32 ordinal, CudaCall* call, const Attributes& attributes,
                   const ffi::RemainingArgs& ops, const ffi::RemainingRets& rets)
{
    const cuda::CallScope scope("encode");
    EncoderEntry& e = *call->entry;
    const Call c = call_of(e, attributes, ops, rets, true);
    cuda::DeviceGuard guard(ordinal);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cuda::check(cudaStreamIsCapturing(st, &status), "cudaStreamIsCapturing");
    const bool capturing = status != cudaStreamCaptureStatusNone;
    auto d = call->device(ordinal, !capturing);
    if (!d)
        fail("the encoder's context is not on cuda:" + std::to_string(ordinal) + " (the initialize stage uploads it)");
    struct Completion
    {
        EncoderEntry::Device& device;
        cudaStream_t stream;
        bool capturing;
        bool complete = false;
        ~Completion()
        {
            if (!complete)
            {
                if (!capturing)
                    try { device.record(stream); } catch (...) { device.failed.store(true); }
            }
        }
    } completion{*d, st, capturing};
    ++e.cuda_calls;
    if (capturing)
        ++e.captured_calls;
    if (c.graphs == 0)  // the empty batch: zero arrays and sizes
    {
        for (usize k = 0; k < array::count; ++k)
            if (c.arrays[k])
                cuda::check(cudaMemsetAsync(c.arrays[k], 0, c.bytes[k], st), "cudaMemsetAsync");
        cuda::check(cudaMemsetAsync(c.sizes, 0, c.size_words * 8, st), "cudaMemsetAsync");
        // the static relations of the schema, which every batch without error holds: the nonzero bytes of the ids
        // over the zeros above, by memsets, which command buffers take
        if (c.arrays[array::static_relations])
        {
            const auto relations = e.encoder->schema().static_relations();
            const u64 I = index_bytes(*e.encoder);
            auto* at = static_cast<std::byte*>(c.arrays[array::static_relations]);
            for (usize s = 0; s < relations.size(); ++s)
                for (u32 b = 0; b < 4; ++b)
                    if (const u32 byte = (relations[s] >> (8 * b)) & 0xffu; byte != 0)
                        cuda::check(cudaMemsetAsync(at + s * I + b, static_cast<int>(byte), 1, st), "cudaMemsetAsync");
        }
        if (!capturing)
            d->record(st);
        completion.complete = true;
        return;
    }
    const encoding::BatchShape shape = c.capacities;
    const cuda::DerivedWords derived = c.derived.data && (c.previous_derived.data || !c.previous.data)
                                           ? cuda::DerivedWords::Supplied
                                           : cuda::DerivedWords::Evaluated;
    const RelationScratch relations = relation_scratch(*e.encoder, c.graphs, shape.args);
    const u64 need = relations.bytes() + d->encoder->scratch_bytes(*d->held, shape, derived);
    const auto base = reinterpret_cast<std::uintptr_t>(c.scratch);
    const u64 pad = (k_scratch_align - base % k_scratch_align) % k_scratch_align;
    if (!c.scratch || c.scratch_bytes < pad || c.scratch_bytes - pad < need)
        fail("the scratch result has " + std::to_string(c.scratch_bytes) + " bytes; the batch needs " +
             std::to_string(need + k_scratch_align - 1));
    cuda::DeviceEncodeInput in;
    in.graphs = c.graphs;
    in.states = c.states.data;
    in.state_stride = c.states.words;
    in.state_words = c.states.words - c.numeric_words;
    in.numeric_words = c.numeric_words;
    in.task_ids = c.task_ids;
    in.derived = c.derived.data;
    in.derived_stride = c.derived.words;
    in.previous = c.previous.data;
    in.previous_stride = c.previous.words;
    in.previous_derived = c.previous_derived.data;
    in.previous_derived_stride = c.previous_derived.words;
    set_goal(c, c.goal_pos, c.goal_neg, in, false);
    set_goal(c, c.goal_derived_pos, c.goal_derived_neg, in, true);
    in.goal_constants = c.goal_constants;
    in.subgoals = c.subgoals;
    in.subgoal_constants = c.subgoal_constants;
    in.history = c.history;
    in.graphs_device = c.live;
    if (const rl::Expansion& x = c.actions; x.offsets)
    {
        in.actions.offsets = x.offsets;
        in.actions.schema = x.capacity ? x.schema : nullptr;
        in.actions.binding = x.capacity && x.label_width ? x.binding : nullptr;
        in.actions.parent = x.parent;
        in.actions.index = x.index;
        in.actions.capacity = x.capacity;
        in.actions.label_width = x.label_width;
        in.actions.status = reinterpret_cast<const u32*>(c.action_status);
    }
    cuda::DeviceOutput out;
    out.arrays = buffers_of(c);
    out.capacities = shape;
    out.sizes = c.sizes;
    out.numeric_size = c.numeric_size;
    out.zero_unused = true;
    out.static_capacities = c.statics;
    out.static_sizes = c.static_sizes;
    auto* temporary = reinterpret_cast<std::byte*>(base + pad);
    if (relations.bytes())
    {
        out.scratch_relation_offsets = temporary;
        out.scratch_relation_arg_offsets = temporary + relations.offsets;
        out.scratch_relation_args = relations.args ? temporary + 2 * relations.offsets : nullptr;
    }
    d->encoder->encode(*d->held, st, temporary + relations.bytes(), c.scratch_bytes - pad - relations.bytes(), shape,
                       in, out);
    if (!capturing)
        d->record(st);
    completion.complete = true;
}

ffi::Error encode_cuda(cudaStream_t st, i32 ordinal, CudaCall* call, i64 args, i64 entities, i64 /*handle*/,
                       i64 history, i64 numeric, i64 targets, i64 /*threads*/, ffi::RemainingArgs ops,
                       ffi::RemainingRets rets)
{
    return guarded([&] {
        encode_device(st, ordinal, state_of(call), {args, entities, history, numeric, targets, 0, 0, false}, ops, rets);
    });
}

ffi::Error encode_blocks_cuda(cudaStream_t st, i32 ordinal, CudaCall* call, i64 args, i64 entities, i64 /*handle*/,
                              i64 history, i64 numeric, i64 static_args, i64 static_instances, i64 targets,
                              i64 /*threads*/, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded([&] {
        encode_device(st, ordinal, state_of(call),
                      {args, entities, history, numeric, targets, static_instances, static_args, true}, ops, rets);
    });
}

/// The initialize stage: uploads the encoder's context to the call's device (once per entry and device), so that the
/// execute stage, which XLA may trace into a command buffer, allocates nothing.
ffi::Error encode_initialize_cuda(i32 ordinal, CudaCall* call, ffi::Dictionary, ffi::RemainingArgs, ffi::RemainingRets)
{
    return guarded([&] { state_of(call)->device(ordinal, true); });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_encode_instantiate_cuda, encode_instantiate<CudaCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_encode_initialize_cuda, encode_initialize_cuda,
                              ffi::Ffi::BindInitialize()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaCall>>()
                                  .Attrs()
                                  .RemainingArgs()
                                  .RemainingRets());
// Memsets and the encoding kernels on XLA's stream, with XLA's scratch: compatible with command buffers.
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_encode_cuda, encode_cuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaCall>>() MYMYR_ENCODE_ATTRS MYMYR_ENCODE_OPERANDS,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_encode_blocks_cuda, encode_blocks_cuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaCall>>() MYMYR_ENCODE_BLOCKS_ATTRS MYMYR_ENCODE_OPERANDS,
                              {ffi::Traits::kCmdBufferCompatible});
#endif  // MYMYR_HAS_CUDA

// ---- the lookup of literals: mymyr_literal_slots

/// The checked buffers of a mymyr_literal_slots call.
struct LiteralCall
{
    u64 count = 0;
    u32 width = 0;
    const i32 *predicates = nullptr, *objects = nullptr, *task_ids = nullptr;
    u8* kinds = nullptr;
    i32* slots = nullptr;
    u64* status = nullptr;
};

LiteralCall literal_call(const EncoderEntry& e, const ffi::AnyBuffer& predicates, const ffi::AnyBuffer& objects,
                         const ffi::AnyBuffer& task_ids, const ffi::AnyBuffer& kinds, const ffi::AnyBuffer& slots,
                         const ffi::AnyBuffer& status)
{
    const auto check = [](const ffi::AnyBuffer& b, const char* name, ffi::DataType dtype, usize rank, i64 rows)
    {
        if (b.element_type() != dtype || b.dimensions().size() != rank || (rows >= 0 && b.dimensions()[0] != rows))
            fail(std::string("'") + name + "' of mymyr_literal_slots has another type or shape than the literals need");
    };
    check(predicates, "predicates", ffi::DataType::S32, 1, -1);
    const i64 n = predicates.dimensions()[0];
    check(objects, "objects", ffi::DataType::S32, 2, n);
    check(task_ids, "task_ids", ffi::DataType::S32, 1, task_ids.element_count() ? n : 0);
    check(kinds, "kinds", ffi::DataType::U8, 1, n);
    check(slots, "slots", ffi::DataType::S32, 1, n);
    check(status, "status", ffi::DataType::U32, 1, 2);
    if (n && !task_ids.element_count() && e.encoder->table().size() != 1)
        fail("task_ids are required for a table of several instances");
    if (reinterpret_cast<std::uintptr_t>(status.untyped_data()) % 8 != 0)
        fail("'status' is not 8-byte aligned");
    LiteralCall c;
    c.count = static_cast<u64>(n);
    c.width = static_cast<u32>(objects.dimensions()[1]);
    c.predicates = static_cast<const i32*>(predicates.untyped_data());
    c.objects = static_cast<const i32*>(objects.untyped_data());
    c.task_ids = task_ids.element_count() ? static_cast<const i32*>(task_ids.untyped_data()) : nullptr;
    c.kinds = static_cast<u8*>(kinds.untyped_data());
    c.slots = static_cast<i32*>(slots.untyped_data());
    c.status = static_cast<u64*>(status.untyped_data());
    return c;
}

ffi::Error literals_cpu(CpuCall* call, ffi::AnyBuffer predicates, ffi::AnyBuffer objects, ffi::AnyBuffer task_ids,
                        ffi::Result<ffi::AnyBuffer> kinds, ffi::Result<ffi::AnyBuffer> slots,
                        ffi::Result<ffi::AnyBuffer> status, i64 /*handle*/)
{
    return guarded([&] {
        const EncoderEntry& e = *state_of(call)->entry;
        const LiteralCall c = literal_call(e, predicates, objects, task_ids, *kinds, *slots, *status);
        const encoding::LiteralArrays literals{{c.predicates, c.count}, {c.objects, c.count * c.width}, c.width};
        std::vector<encoding::LiteralKind> found(c.count);
        encoding::resolve_literals(e.encoder->context(), literals,
                                   c.task_ids ? std::span<const i32>(c.task_ids, c.count) : std::span<const i32>{},
                                   found, {c.slots, c.count});
        u64 invalid = 0;
        for (u64 i = 0; i < c.count; ++i)
        {
            c.kinds[i] = static_cast<u8>(found[i]);
            invalid |= found[i] == encoding::LiteralKind::Invalid ? 4u : 0u;
        }
        *c.status = invalid;
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_literals_cpu, literals_cpu,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::State<CpuCall>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<i64>("handle"));

#if defined(MYMYR_HAS_CUDA)
ffi::Error literals_cuda(cudaStream_t st, i32 ordinal, CudaCall* call, ffi::AnyBuffer predicates,
                         ffi::AnyBuffer objects, ffi::AnyBuffer task_ids, ffi::Result<ffi::AnyBuffer> kinds,
                         ffi::Result<ffi::AnyBuffer> slots, ffi::Result<ffi::AnyBuffer> status, i64 /*handle*/)
{
    return guarded([&] {
        const EncoderEntry& e = *state_of(call)->entry;
        const LiteralCall c = literal_call(e, predicates, objects, task_ids, *kinds, *slots, *status);
        cuda::DeviceGuard guard(ordinal);
        cudaStreamCaptureStatus mode = cudaStreamCaptureStatusNone;
        cuda::check(cudaStreamIsCapturing(st, &mode), "cudaStreamIsCapturing");
        const bool capturing = mode != cudaStreamCaptureStatusNone;
        const auto d = call->device(ordinal, !capturing);
        if (!d)
            fail("the encoder's context is not on cuda:" + std::to_string(ordinal) +
                 " (the initialize stage uploads it)");
        const auto launch = [&]
        {
            cuda::check(cudaMemsetAsync(c.status, 0, sizeof(u64), st), "cudaMemsetAsync");
            cuda::literal_slots(*d->held, st,
                                cuda::DeviceLiteralInput{c.count, c.width, c.predicates, c.objects, c.task_ids},
                                c.kinds, c.slots, c.status);
        };
        if (capturing)
            return launch();
        try
        {
            launch();
        }
        catch (...)
        {
            try { d->record(st); } catch (...) { d->failed.store(true); }
            throw;
        }
        d->record(st);
    });
}

// A memset and a kernel on XLA's stream: compatible with command buffers.
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_literals_cuda, literals_cuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaCall>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<i64>("handle"),
                              {ffi::Traits::kCmdBufferCompatible});
#endif  // MYMYR_HAS_CUDA

// ---- the call signature: mymyr_encode_flat_v2

/// The state of one mymyr_encode_flat_v2 call site: the encoder's entry, the variant's call signature (instantiate) and
/// the call bound for the shape of its buffers (the first call; on CUDA the initialize stage): a host call on the CPU,
/// a prepared encode on the device. Each platform has its own state type, as EncodeCall.
template<int Platform>
struct CallState
{
    static ffi::TypeId id;
    EntryPtr entry;
    encoding::CallSignature signature;
    encoding::BatchShape capacities;
    std::vector<u64> collections;
    std::mutex mutex;
    std::vector<std::vector<u64>> extents;  // of the bound shape
    std::vector<std::vector<u64>> results;  // the extents of its results
    std::unique_ptr<encoding::HostCall> host;
#if defined(MYMYR_HAS_CUDA)
    std::shared_ptr<EncoderEntry::Device> device;
    std::optional<cuda::PreparedEncode> prepared;
#endif
};
template<int Platform>
ffi::TypeId CallState<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_call_state_info = ffi::MakeTypeInfo<CallState<Platform>>();
using CpuCallState = CallState<0>;
using CudaCallState = CallState<1>;

ffi::DataType call_dtype(const std::string& dtype)
{
    if (dtype == "uint32")
        return ffi::DataType::U32;
    if (dtype == "int32")
        return ffi::DataType::S32;
    if (dtype == "int64")
        return ffi::DataType::S64;
    if (dtype == "uint64")
        return ffi::DataType::U64;
    if (dtype == "uint8")
        return ffi::DataType::U8;
    fail("a call array of type " + dtype + " has no XLA type here");
}

/// The extents of the operand buffers (checked against the signature's types and ranks) and their addresses.
std::vector<std::vector<u64>> call_operands(const ffi::RemainingArgs& ops, const encoding::CallSignature& s,
                                            std::vector<const void*>& addresses)
{
    if (ops.size() != s.operands.size())
        fail("the variant of mymyr_encode_flat_v2 has " + std::to_string(s.operands.size()) + " operands, not " +
             std::to_string(ops.size()));
    std::vector<std::vector<u64>> extents(ops.size());
    addresses.assign(ops.size(), nullptr);
    for (usize i = 0; i < ops.size(); ++i)
    {
        const encoding::SignatureArray& a = s.operands[i];
        auto b = ops.get<ffi::AnyBuffer>(i);
        if (!b.has_value() || b->element_type() != call_dtype(a.dtype) || b->dimensions().size() != a.extents.size())
            fail("the operand '" + a.name + "' must be " + a.dtype + " of rank " + std::to_string(a.extents.size()));
        for (const i64 d : b->dimensions())
            extents[i].push_back(static_cast<u64>(d));
        addresses[i] = b->untyped_data();
    }
    return extents;
}

/// The addresses of the result buffers, checked against the variant's types and the bound extents; the scratch result
/// (CallForm::scratch) goes to `scratch` and `scratch_bytes`. A CPU call may carry one too, which it does not use.
std::vector<void*> call_results(const ffi::RemainingRets& rets, const encoding::CallSignature& s,
                                const std::vector<std::vector<u64>>& want, void** scratch, u64* scratch_bytes)
{
    const usize arrays = s.results.size() - (s.form.scratch ? 1 : 0);
    if (rets.size() != s.results.size() && !(rets.size() == arrays + 1 && !s.form.scratch))
        fail("the variant of mymyr_encode_flat_v2 has " + std::to_string(s.results.size()) + " results, not " +
             std::to_string(rets.size()));
    std::vector<void*> out(arrays, nullptr);
    for (usize i = 0; i < s.results.size(); ++i)
    {
        const encoding::SignatureArray& a = s.results[i];
        auto r = rets.get<ffi::AnyBuffer>(i);
        if (!r.has_value() || (**r).element_type() != call_dtype(a.dtype))
            fail("the result '" + a.name + "' must be " + a.dtype);
        const ffi::AnyBuffer& b = **r;
        if (i == arrays)
        {
            *scratch = b.untyped_data();
            *scratch_bytes = b.size_bytes();
            continue;
        }
        const auto dims = b.dimensions();
        bool same = dims.size() == want[i].size();
        for (usize k = 0; same && k < dims.size(); ++k)
            same = static_cast<u64>(dims[k]) == want[i][k];
        if (!same)
        {
            std::string shape;
            for (const u64 d : want[i])
                shape += (shape.empty() ? "" : ", ") + std::to_string(d);
            fail("the result '" + a.name + "' must be [" + shape + "]");
        }
        out[i] = b.untyped_data();
    }
    return out;
}

template<class State>
ffi::ErrorOr<std::unique_ptr<State>> call_instantiate(ffi::Dictionary attrs)
{
    try
    {
        const auto handle = attrs.get<i64>("handle");
        const auto present = attrs.get<ffi::Span<const i64>>("present");
        const auto capacities = attrs.get<ffi::Span<const i64>>("capacities");
        if (!handle.has_value() || !present.has_value() || !capacities.has_value())
            fail("a call of mymyr_encode_flat_v2 needs its 'handle', 'present' and 'capacities' attributes");
        EntryPtr e = ffi_registry().find_as<EncoderEntry>(handle.value());
        if (!e)
            fail("no encoder is registered under handle " + std::to_string(handle.value()) +
                 " (see mymyr.encoding.jax.register)");
        const ffi::Span<const i64> bits = present.value();
        const ffi::Span<const i64> caps = capacities.value();
        if (bits.size() < 1 || caps.size() < 4)
            fail("'present' marks each logical operand and the live rows; 'capacities' has at least four entries");
        auto state = std::make_unique<State>();
        std::vector<u8> marks;
        for (usize i = 0; i + 1 < bits.size(); ++i)
            marks.push_back(bits[i] != 0);
        encoding::CallForm form;
        form.words = encoding::WordForm::Halves;
        form.sizes = encoding::WordForm::Halves;
        form.live = bits[bits.size() - 1] != 0;
        form.scratch = std::is_same_v<State, CallState<1>>;
        state->signature = encoding::call_signature(e->encoder->schema(), marks, form);
        for (const i64 c : caps)
            if (c < 0)
                fail("the capacities must be at least 0");
        state->capacities = {0, static_cast<u64>(caps[0]), static_cast<u64>(caps[1]), static_cast<u64>(caps[2]),
                             static_cast<u64>(caps[3]), 0};
        for (usize i = 4; i < caps.size(); ++i)
            state->collections.push_back(static_cast<u64>(caps[i]));
        state->entry = std::move(e);
        return state;
    }
    catch (const std::exception& x)
    {
        return ffi::Error::InvalidArgument(x.what());
    }
}

ffi::Error call_cpu(CpuCallState* state, ffi::Span<const i64> /*capacities*/, i64 /*handle*/,
                    ffi::Span<const i64> /*present*/, i64 threads, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded([&] {
        CpuCallState& c = *state_of(state);
        std::vector<const void*> in;
        const auto extents = call_operands(ops, c.signature, in);
        std::lock_guard bound(c.mutex);
        if (!c.host || c.extents != extents)
        {
            c.host = std::make_unique<encoding::HostCall>(
                c.entry->encoder, c.signature, encoding::CallShape{extents, c.capacities, c.collections});
            c.extents = extents;
            c.results = c.host->result_extents();
        }
        const std::vector<void*> out = call_results(rets, c.signature, c.results, nullptr, nullptr);
        EncoderEntry& e = *c.entry;
        ++e.cpu_calls;
        std::lock_guard lock(e.host_mutex);
        c.host->encode(in, out, e.pool_of(resolve_threads(static_cast<u64>(std::max<i64>(threads, 0)))), e.scratch);
    });
}

#define MYMYR_CALL_ATTRS                                                                                                \
    .Attr<ffi::Span<const i64>>("capacities")                                                                          \
        .Attr<i64>("handle")                                                                                            \
        .Attr<ffi::Span<const i64>>("present")                                                                          \
        .Attr<i64>("threads")

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_call_instantiate_cpu, call_instantiate<CpuCallState>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_call_cpu, call_cpu,
                              ffi::Ffi::Bind().Ctx<ffi::State<CpuCallState>>() MYMYR_CALL_ATTRS
                                  .RemainingArgs()
                                  .RemainingRets());

#if defined(MYMYR_HAS_CUDA)
/// Binds the call for `extents` on device `ordinal`: the encoder's context there (uploaded on first use) and an encode
/// prepared for the shape on its held generation (the caller holds the state's mutex; outside a capture).
void bind_device(CudaCallState& c, i32 ordinal, const std::vector<std::vector<u64>>& extents)
{
    if (c.prepared && c.extents == extents && c.device && c.device->ordinal == ordinal)
        return;
    auto d = c.entry->device(ordinal, true);
    const encoding::CallShape shape{extents, c.capacities, c.collections};
    const encoding::CallExtents resolved(c.signature, c.entry->encoder->schema(), shape);
    cuda::DeviceGuard guard(ordinal);
    c.prepared.emplace(d->encoder->prepare(prepared_shape(c.signature, resolved, shape)));
    c.results = resolved.results();
    c.extents = extents;
    c.device = std::move(d);
}

ffi::Error call_cuda(cudaStream_t st, i32 ordinal, CudaCallState* state, ffi::Span<const i64> /*capacities*/,
                     i64 /*handle*/, ffi::Span<const i64> /*present*/, i64 /*threads*/, ffi::RemainingArgs ops,
                     ffi::RemainingRets rets)
{
    return guarded([&] {
        CudaCallState& c = *state_of(state);
        std::vector<const void*> in;
        const auto extents = call_operands(ops, c.signature, in);
        cuda::DeviceGuard guard(ordinal);
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        cuda::check(cudaStreamIsCapturing(st, &status), "cudaStreamIsCapturing");
        const bool capturing = status != cudaStreamCaptureStatusNone;
        std::lock_guard bound(c.mutex);
        if (!c.prepared || c.extents != extents || !c.device || c.device->ordinal != ordinal)
        {
            if (capturing)
                fail("the call is not bound on cuda:" + std::to_string(ordinal) + " for its shape (the initialize "
                     "stage binds it)");
            bind_device(c, ordinal, extents);
        }
        void* scratch = nullptr;
        u64 bytes = 0;
        const std::vector<void*> out = call_results(rets, c.signature, c.results, &scratch, &bytes);
        const auto base = reinterpret_cast<std::uintptr_t>(scratch);
        const u64 pad = (k_scratch_align - base % k_scratch_align) % k_scratch_align;
        const u64 need = c.prepared->scratch_bytes();
        if (!scratch || bytes < pad || bytes - pad < need)
            fail("the scratch result has " + std::to_string(bytes) + " bytes; the call needs " +
                 std::to_string(need + k_scratch_align - 1));
        const i64* live = nullptr;
        const std::vector<const void*> all = logical_operands(c.signature, in, live);
        EncoderEntry::Device& d = *c.device;
        ++c.entry->cuda_calls;
        if (capturing)
            ++c.entry->captured_calls;
        try
        {
            c.prepared->encode(*d.held, st, reinterpret_cast<void*>(base + pad), bytes - pad, all, out, live);
        }
        catch (...)
        {
            if (!capturing)
                try { d.record(st); } catch (...) { d.failed.store(true); }
            throw;
        }
        if (!capturing)
            d.record(st);
    });
}

/// The initialize stage: binds the call for its buffers' shape (uploads the encoder's context to the device once and
/// prepares the encode), so that the execute stage, which XLA may trace into a command buffer, allocates nothing.
ffi::Error call_initialize_cuda(i32 ordinal, CudaCallState* state, ffi::Dictionary, ffi::RemainingArgs ops,
                                ffi::RemainingRets)
{
    return guarded([&] {
        CudaCallState& c = *state_of(state);
        std::vector<const void*> in;
        const auto extents = call_operands(ops, c.signature, in);
        std::lock_guard bound(c.mutex);
        bind_device(c, ordinal, extents);
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_call_instantiate_cuda, call_instantiate<CudaCallState>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_call_initialize_cuda, call_initialize_cuda,
                              ffi::Ffi::BindInitialize()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaCallState>>()
                                  .Attrs()
                                  .RemainingArgs()
                                  .RemainingRets());
// The prepared encode's kernels on XLA's stream, with XLA's scratch: compatible with command buffers.
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_call_cuda, call_cuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaCallState>>() MYMYR_CALL_ATTRS
                                  .RemainingArgs()
                                  .RemainingRets(),
                              {ffi::Traits::kCmdBufferCompatible});
#endif  // MYMYR_HAS_CUDA
#undef MYMYR_CALL_ATTRS
#undef MYMYR_ENCODE_ATTRS
#undef MYMYR_ENCODE_OPERANDS
#endif  // MYMYR_HAS_XLA_FFI

/// A target: its name, platform, handlers per execution stage and whether XLA may trace its calls into command buffers
/// (as rl_jax_bindings.cpp's ffi_targets()).
using Target = std::tuple<std::string, std::string, std::map<std::string, nb::capsule>, bool>;

std::vector<Target> ffi_targets()
{
    std::vector<Target> out;
#if defined(MYMYR_HAS_XLA_FFI)
    auto capsule = [](XLA_FFI_Handler* h) { return nb::capsule(reinterpret_cast<void*>(h)); };
    {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", capsule(mymyr_ffi_encode_instantiate_cpu));
        stages.emplace("execute", capsule(mymyr_ffi_encode_cpu));
        out.emplace_back("mymyr_encode_flat", "cpu", std::move(stages), false);
    }
    {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", capsule(mymyr_ffi_encode_instantiate_cpu));
        stages.emplace("execute", capsule(mymyr_ffi_encode_blocks_cpu));
        out.emplace_back("mymyr_encode_flat_blocks", "cpu", std::move(stages), false);
    }
    {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", capsule(mymyr_ffi_call_instantiate_cpu));
        stages.emplace("execute", capsule(mymyr_ffi_call_cpu));
        out.emplace_back("mymyr_encode_flat_v2", "cpu", std::move(stages), false);
    }
    {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", capsule(mymyr_ffi_encode_instantiate_cpu));
        stages.emplace("execute", capsule(mymyr_ffi_literals_cpu));
        out.emplace_back("mymyr_literal_slots", "cpu", std::move(stages), false);
    }
#if defined(MYMYR_HAS_CUDA)
    {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", capsule(mymyr_ffi_encode_instantiate_cuda));
        stages.emplace("initialize", capsule(mymyr_ffi_encode_initialize_cuda));
        stages.emplace("execute", capsule(mymyr_ffi_encode_cuda));
        out.emplace_back("mymyr_encode_flat", "CUDA", std::move(stages), true);
    }
    {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", capsule(mymyr_ffi_encode_instantiate_cuda));
        stages.emplace("initialize", capsule(mymyr_ffi_encode_initialize_cuda));
        stages.emplace("execute", capsule(mymyr_ffi_encode_blocks_cuda));
        out.emplace_back("mymyr_encode_flat_blocks", "CUDA", std::move(stages), true);
    }
    {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", capsule(mymyr_ffi_call_instantiate_cuda));
        stages.emplace("initialize", capsule(mymyr_ffi_call_initialize_cuda));
        stages.emplace("execute", capsule(mymyr_ffi_call_cuda));
        out.emplace_back("mymyr_encode_flat_v2", "CUDA", std::move(stages), true);
    }
    {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", capsule(mymyr_ffi_encode_instantiate_cuda));
        stages.emplace("initialize", capsule(mymyr_ffi_encode_initialize_cuda));
        stages.emplace("execute", capsule(mymyr_ffi_literals_cuda));
        out.emplace_back("mymyr_literal_slots", "CUDA", std::move(stages), true);
    }
#endif
#endif
    return out;
}

/// The FFI state types: (name, platform, {"type_id": capsule, "type_info": capsule}) for jax.ffi.register_ffi_type.
using TypeRegistration = std::tuple<std::string, std::string, std::map<std::string, nb::capsule>>;
std::vector<TypeRegistration> ffi_types()
{
    std::vector<TypeRegistration> out;
#if defined(MYMYR_HAS_XLA_FFI)
    auto add = [&](const char* name, const char* platform, ffi::TypeId* id, const ffi::TypeInfo* info) {
        std::map<std::string, nb::capsule> reg;
        reg.emplace("type_id", nb::capsule(static_cast<void*>(id)));
        reg.emplace("type_info", nb::capsule(const_cast<void*>(static_cast<const void*>(info))));
        out.emplace_back(name, platform, std::move(reg));
    };
    add("mymyr_encode_flat_call", "cpu", &CpuCall::id, &k_encode_call_info<0>);
    add("mymyr_encode_flat_v2_call", "cpu", &CpuCallState::id, &k_call_state_info<0>);
#if defined(MYMYR_HAS_CUDA)
    add("mymyr_encode_flat_call", "CUDA", &CudaCall::id, &k_encode_call_info<1>);
    add("mymyr_encode_flat_v2_call", "CUDA", &CudaCallState::id, &k_call_state_info<1>);
#endif
#endif
    return out;
}
}  // namespace

void bind_encoding_jax(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_encoding_jax", "The XLA FFI target of the relational encoder "
                                                          "(mymyr.encoding.jax)");
    m.def(
        "register",
        [](Arg<ann::Any> encoder, bool literals_only) {
            auto flat = flat_encoder_of(encoder);
            if (literals_only)
                return ffi_registry().add(std::make_shared<EncoderEntry>(std::move(flat)));
            if (flat->schema().shared_statics())
                throw nb::value_error("mymyr: encoding: the JAX FFI does not encode shared statics: "
                                      "its fixed result layout has no static block arrays "
                                      "(statics='repeat' is what it encodes)");
            auto e = std::make_shared<EncoderEntry>(std::move(flat));
            return ffi_registry().add(std::move(e));
        },
        "encoder"_a, "literals_only"_a = false,
        "Enters a FlatRelationEncoder into the FFI handle registry and returns its handle (a new one per call). The "
        "registry keeps the encoder until unregister(handle) (mymyr.encoding.jax calls it when the encoder is "
        "collected). literals_only: for mymyr_literal_slots alone, which takes any flat encoder; without it an encoder "
        "that the encode targets do not take raises ValueError.");
    m.def(
        "unregister",
        [](i64 handle) {
            nb::gil_scoped_release release;  // the last reference retires the entry and its devices
            ffi_registry().remove(handle);
        },
        "handle"_a,
        "Drops the registry's reference: calls traced afterwards fail; executables already compiled keep the encoder.");
    m.def(
        "info",
        [](i64 handle) {
            const EntryPtr e = entry_of(handle);
            const encoding::FlatEncoder& enc = *e->encoder;
            nb::dict d;
            d["instances"] = enc.table().size();
            d["derived_words"] = enc.context().max_derived_words();
            d["numeric_words"] = enc.table().numeric_words();
            d["constant_width"] = encoding::detail::k_constant_objects + enc.context().max_arity();
#if defined(MYMYR_HAS_CUDA)
            try
            {
                cuda::DeviceEncoder::check_encoder(enc);
                d["device_refusal"] = nb::none();
            }
            catch (const std::invalid_argument& x)
            {
                d["device_refusal"] = std::string(x.what());
            }
            nb::list needs;
            for (const bool layer_masks : {false, true})
                for (const auto& [goal_masks, derived_goal_masks] : {std::pair{false, false}, {true, false}, {true, true}})
                    needs.append(cuda::DeviceEncoder::needs_derived(enc, goal_masks, derived_goal_masks, layer_masks));
            d["needs_derived"] = nb::tuple(needs);
            d["cuda"] = true;
#else
            d["device_refusal"] = nb::none();
            d["needs_derived"] = nb::none();
            d["cuda"] = false;
#endif
            return d;
        },
        "handle"_a,
        "What the Python side checks at trace time: instances, derived_words (the widest instance's), numeric_words (the "
        "table's: the words that end each state row), constant_width "
        "(the columns a constant literal needs at least), device_refusal "
        "(why the device does not encode the schema, or None), needs_derived (whether the device needs the rows' "
        "derived words without goal masks, with fluent goal masks, with derived goal masks too, then the same three "
        "with derived subgoal masks; None without the CUDA backend) and cuda (whether the CUDA target exists).");
    m.def(
        "scratch_bytes",
        [](i64 handle, u64 graphs, int device, bool derived, u64 args) -> u64 {
#if defined(MYMYR_HAS_CUDA)
            const EntryPtr e = entry_of(handle);
            nb::gil_scoped_release release;
            cuda::DeviceGuard guard(device);
            return relation_scratch(*e->encoder, graphs, args).bytes() +
                   cuda::DeviceEncoder::scratch_bytes(
                       *e->encoder, encoding::BatchShape{graphs, 0, 0, 0, 0},
                       derived ? cuda::DerivedWords::Supplied : cuda::DerivedWords::Evaluated);
#else
            (void)handle;
            (void)graphs;
            (void)device;
            (void)derived;
            (void)args;
            throw nb::value_error("mymyr: encoding: this mymyr was built without the CUDA backend");
#endif
        },
        "handle"_a, "graphs"_a, "device"_a, "derived"_a, "args"_a = 0,
        "The device scratch of a batch of `graphs` rows on CUDA device `device`, for a call that passes its derived words "
        "(`derived`) or lets the device evaluate them (the result 'scratch' adds 255 bytes of alignment slack). `args`: "
        "the capacity of the relation arguments, which a Simple graph without relation arrays keeps there.");
    m.def(
        "call_scratch_bytes",
        [](i64 handle, const std::vector<bool>& present, const std::vector<std::vector<u64>>& extents,
           const std::vector<u64>& capacities, int device) -> u64 {
#if defined(MYMYR_HAS_CUDA)
            const EntryPtr e = entry_of(handle);
            if (present.empty() || capacities.size() < 4)
                throw nb::value_error("mymyr: encoding: 'present' marks each logical operand and the live rows; "
                                      "'capacities' has at least four entries");
            std::vector<u8> marks(present.begin(), present.end() - 1);
            encoding::CallForm form;
            form.words = encoding::WordForm::Halves;
            form.sizes = encoding::WordForm::Halves;
            form.live = present.back();
            form.scratch = true;
            const encoding::CallSignature signature = encoding::call_signature(e->encoder->schema(), marks, form);
            const encoding::CallShape shape{extents,
                                            {0, capacities[0], capacities[1], capacities[2], capacities[3], 0},
                                            {capacities.begin() + 4, capacities.end()}};
            const encoding::CallExtents resolved(signature, e->encoder->schema(), shape);
            nb::gil_scoped_release release;
            const auto d = e->device(device, true);
            cuda::DeviceGuard guard(device);
            return d->encoder->prepare(prepared_shape(signature, resolved, shape)).scratch_bytes();
#else
            (void)handle;
            (void)present;
            (void)extents;
            (void)capacities;
            (void)device;
            throw nb::value_error("mymyr: encoding: this mymyr was built without the CUDA backend");
#endif
        },
        "handle"_a, "present"_a, "extents"_a, "capacities"_a, "device"_a,
        "The device scratch of a call of mymyr_encode_flat_v2 on CUDA device `device`: the variant `present` (each "
        "logical operand, then the live rows), the extents of its operands and the capacities (entities, args, "
        "targets, history, then one per collection); the scratch result adds 255 bytes of alignment slack.");
    m.def(
        "prepare",
        [](i64 handle, int device) {
#if defined(MYMYR_HAS_CUDA)
            const EntryPtr e = entry_of(handle);
            nb::gil_scoped_release release;
            (void)e->device(device, true);
#else
            (void)handle;
            (void)device;
            throw nb::value_error("mymyr: encoding: this mymyr was built without the CUDA backend");
#endif
        },
        "handle"_a, "device"_a,
        "Uploads the encoder's context to CUDA device `device` now, as the first call of a compiled function on it "
        "does, and holds it for the encoder's lifetime.");
    m.def(
        "leaked_devices",
#if defined(MYMYR_HAS_CUDA)
        [] { return EncoderEntry::leaked_devices.load(); },
#else
        [] { return u64{0}; },
#endif
        "How many encoder slots on a failed device were retained because their stream-ordered retirement failed.");
    m.def(
        "calls",
        [](i64 handle) {
            const EntryPtr e = entry_of(handle);
            nb::dict d;
            d["cpu"] = e->cpu_calls.load();
            d["cuda"] = e->cuda_calls.load();
            d["captured"] = e->captured_calls.load();
            d["pools"] = e->pools_built.load();
            return d;
        },
        "handle"_a,
        "How often the targets ran for this encoder: 'cpu', 'cuda' and 'captured' (CUDA calls traced into a command "
        "buffer, which XLA then replays without calling the target), and the worker pools the CPU target built "
        "('pools': one per thread count it ran with).");
    m.def(
        "has_cuda",
        [] {
#if defined(MYMYR_HAS_CUDA) && defined(MYMYR_HAS_XLA_FFI)
            return true;
#else
            return false;
#endif
        },
        "Whether the target has its CUDA handler (a CUDA build with the XLA FFI headers).");
    m.def("ffi_targets", &ffi_targets,
          "The XLA FFI handlers as (target name, platform, {stage: capsule}, command-buffer compatible) for "
          "jax.ffi.register_ffi_target; empty without the XLA FFI headers.");
    m.def("ffi_types", &ffi_types,
          "The FFI state types as (name, platform, {'type_id': capsule, 'type_info': capsule}) for "
          "jax.ffi.register_ffi_type.");
}
}  // namespace mymyr::python
