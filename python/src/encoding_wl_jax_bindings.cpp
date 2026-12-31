// The XLA FFI targets of the Weisfeiler-Leman refinement, in mymyr._core._encoding_wl (mymyr/encoding/_wl_jax.py):
// mymyr_wl_refine and mymyr_wl_stable: Rule.run (the CPU) and enqueue (CUDA, on XLA's stream) for the arrays of XLA.
//
//   attributes  handle (register_rule), k, oblivious, rounds (refine: the rounds; stable: the most rounds of a step),
//               max_entities (0: the default of the level), entity_capacity (the extent of the entities), entities and
//               tuples (whether their colours are asked for) and threads (of the CPU; 0: one per hardware thread), all
//               int64
//   operands    the arrays that the rule names; live uint32 [2], the live graphs as the halves of an int64, the low one
//               first, or [0]: all; sizes uint32 [S, 2], the size words of a batch encoded with capacities, or [0];
//               stable also graphs uint8 [G], the graphs asked for, or [0]: all
//   results     colours as uint32 halves [.., 2], the low one first. refine: graph [rounds + 1, G, 2], entity
//               [rounds + 1, E, 2], tuple [rounds + 1, T, 2] and status [2, 2]. stable: graph [G, 2], entity [E, 2],
//               tuple [T, 2], round int32 [G], settled uint8 [G] and status [2, 2]. E and T are 0 without the colours
//               of the entities and of the tuples. The status is that of Rule.run. Then, required on CUDA and ignored
//               on the CPU, uint8 scratch of at least scratch_bytes(..) + 255 bytes
//
// The instantiate stage looks the rule up, which the registry keeps for good, as the uploaded copies of it are. On CUDA
// the initialize stage uploads the rule to the device of the call at its first use there. The execute stage enqueues
// kernels alone and takes its memory from XLA, so that XLA may trace it into a command buffer.

#include "encoding_wl.hpp"
#include "ffi_registry.hpp"
#include "mymyr/encoding/schema.hpp"

#if defined(MYMYR_HAS_CUDA)
#include "encoding_wl_device.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/waits.hpp"
#endif

#if defined(MYMYR_HAS_XLA_FFI)
#include "ffi_handlers.hpp"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mymyr::python
{
namespace nb = nanobind;

namespace
{
namespace wl = encoding::wl;
using namespace nb::literals;

/// A rule under a handle, and how often the targets ran for it.
struct WlEntry : FfiEntry
{
    PyWlRule rule;
    std::atomic<u64> cpu_calls{0}, cuda_calls{0}, captured_calls{0};

    explicit WlEntry(PyWlRule r) : rule(std::move(r)) {}
};

#if defined(MYMYR_HAS_XLA_FFI)
namespace ffi = xla::ffi;

/// The state of a call site of an executable. Each platform's XLA runtime has a type registry of its own, so each has
/// its own state type: 0 the CPU, 1 CUDA.
template<int Platform>
struct WlState
{
    static ffi::TypeId id;
    std::shared_ptr<WlEntry> entry;
};
template<int Platform>
ffi::TypeId WlState<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_wl_state_info = ffi::MakeTypeInfo<WlState<Platform>>();

[[noreturn]] void fail(const std::string& why) { throw std::invalid_argument("mymyr: wl: " + why); }

/// The attributes of a call.
struct Attributes
{
    bool stable = false;
    i64 entities = 0, entity_capacity = 0, k = 0, max_entities = 0, oblivious = 0, rounds = 0, threads = 0, tuples = 0;

    [[nodiscard]] wl::Request request() const
    {
        if (k < 1 || k > wl::k_max_level || entity_capacity < 0 || max_entities < 0 || rounds < 0 || rounds > ~u32{0} ||
            threads < 0 || threads > ~u32{0})
            fail("an attribute of the call is out of range");
        return {stable, static_cast<u32>(k), oblivious != 0 ? wl::Variant::Oblivious : wl::Variant::Folklore,
                static_cast<u32>(rounds), static_cast<u64>(max_entities), tuples != 0};
    }
};

/// The arrays of a call by their addresses.
struct Buffers
{
    WlArraysArg arrays;
    WlExtentsArg extents;
    WlCountsArg counts;
    WlResultsArg results;
    void* scratch = nullptr;
    u64 scratch_bytes = 0;
};

ffi::DataType xla_dtype(rl::DType dtype)
{
    switch (dtype)
    {
        case rl::DType::U8: return ffi::DataType::U8;
        case rl::DType::I32: return ffi::DataType::S32;
        case rl::DType::I64: return ffi::DataType::S64;
        case rl::DType::F32: return ffi::DataType::F32;
        case rl::DType::F64: return ffi::DataType::F64;
        default: fail("an array of the rule has a type without an XLA type here");
    }
}

std::uintptr_t address(const ffi::AnyBuffer& b) { return reinterpret_cast<std::uintptr_t>(b.untyped_data()); }

/// The address of a buffer of `extents`, 0 for one without entries.
std::uintptr_t checked(const ffi::AnyBuffer& b, const std::string& name, ffi::DataType dtype,
                       const std::vector<u64>& extents)
{
    const auto dims = b.dimensions();
    bool same = b.element_type() == dtype && dims.size() == extents.size();
    for (usize i = 0; same && i < extents.size(); ++i)
        same = static_cast<u64>(dims[i]) == extents[i];
    if (!same)
    {
        std::string shape;
        for (const u64 extent : extents)
            shape += (shape.empty() ? "" : ", ") + std::to_string(extent);
        fail("the call takes other extents or another type for " + name + ", of extents [" + shape + "]");
    }
    if (b.element_count() == 0)
        return 0;
    if (dtype == ffi::DataType::U32 && address(b) % alignof(u64) != 0)
        fail(name + " is not aligned to 8 bytes");
    return address(b);
}

Buffers buffers_of(const PyWlRule& rule, const Attributes& attributes, ffi::RemainingArgs ops, ffi::RemainingRets rets,
                   bool scratch)
{
    const auto operand = [&](usize i, const std::string& name)
    {
        const auto b = ops.get<ffi::AnyBuffer>(i);
        if (!b.has_value())
            fail("the call has no array for " + name);
        return *b;
    };
    const auto result = [&](usize i)
    {
        const auto b = rets.get<ffi::AnyBuffer>(i);
        if (!b.has_value())
            fail("the call has no array for its result " + std::to_string(i));
        return **b;
    };
    const usize arrays = rule.arrays.size(), given = arrays + (attributes.stable ? 3 : 2),
                written = attributes.stable ? 6 : 4;
    if (ops.size() != given || (rets.size() != written + 1 && (scratch || rets.size() != written)))
        fail("the call has " + std::to_string(ops.size()) + " operands and " + std::to_string(rets.size()) +
             " results");
    Buffers out;
    for (usize i = 0; i < arrays; ++i)
    {
        const auto& [name, dtype] = rule.arrays[i];
        const ffi::AnyBuffer b = operand(i, name);
        const u64 count = static_cast<u64>(b.element_count());
        out.arrays.emplace_back(checked(b, name, xla_dtype(dtype), {count}), count);
    }
    const u64 graphs = wl_extent(rule, out.arrays, "num_objects"),
              entities = static_cast<u64>(attributes.entity_capacity);
    const wl::RuleView& view = rule.rule->view();
    const u64 argumentless = static_cast<u64>(std::count(view.arity, view.arity + view.relations, u32{0}));
    // without relation arrays (the Simple graph alone) the tuples are the nodes behind those of the entities
    const u64 tuples = !rule.schema->emits_relations()
                           ? wl_extent(rule, out.arrays, "node_label") - entities
                           : wl_extent(rule, out.arrays, "relation_args") + graphs * argumentless;
    out.extents = {graphs, entities, tuples};
    for (const auto& [name, dtype] : rule.arrays)
        if (name == "entity_role" && wl_extent(rule, out.arrays, name) != entities)
            fail("entity_role has " + std::to_string(wl_extent(rule, out.arrays, name)) + " entries for " +
                 std::to_string(entities) + " entities");
    // an operand that may be absent
    const auto optional = [&](usize i, const char* name, ffi::DataType dtype, const std::vector<u64>& extents)
    {
        const ffi::AnyBuffer b = operand(i, name);
        return b.dimensions().size() == 1 && b.element_count() == 0 ? 0 : checked(b, name, dtype, extents);
    };
    const std::uintptr_t live = optional(arrays, "live", ffi::DataType::U32, {2});
    const ffi::AnyBuffer words = operand(arrays + 1, "sizes");
    const u64 sizes = words.element_count() == 0 ? 6 : static_cast<u64>(words.dimensions()[0]);
    if (sizes < 6)
        fail("sizes has " + std::to_string(sizes) + " words");
    out.counts = {live, optional(arrays + 1, "sizes", ffi::DataType::U32, {sizes, 2}),
                  attributes.stable ? optional(arrays + 2, "graphs", ffi::DataType::U8, {graphs}) : 0};

    const auto colors = [&](usize i, const char* name, u64 extent)
    {
        std::vector<u64> extents{extent, 2};
        if (!attributes.stable)
            extents.insert(extents.begin(), static_cast<u64>(attributes.rounds) + 1);
        return checked(result(i), name, ffi::DataType::U32, extents);
    };
    const std::uintptr_t graph = colors(0, "the colours of the graphs", graphs),
                         entity = colors(1, "the colours of the entities", attributes.entities != 0 ? entities : 0),
                         tuple = colors(2, "the colours of the tuples", attributes.tuples != 0 ? tuples : 0);
    out.results = {graph, entity, tuple,
                   attributes.stable ? checked(result(3), "the rounds", ffi::DataType::S32, {graphs}) : 0,
                   attributes.stable ? checked(result(4), "settled", ffi::DataType::U8, {graphs}) : 0,
                   checked(result(written - 1), "the status", ffi::DataType::U32, {2, 2})};
    if (scratch)
    {
        const ffi::AnyBuffer b = result(written);
        if (b.element_type() != ffi::DataType::U8)
            fail("the scratch is uint8");
        out.scratch = b.untyped_data();
        out.scratch_bytes = b.size_bytes();
    }
    return out;
}

template<int Platform>
WlEntry& entry_of(WlState<Platform>* state)
{
    if (!state || !state->entry)
        fail("the call has no rule (its instantiate stage did not run)");
    return *state->entry;
}

template<int Platform>
ffi::ErrorOr<std::unique_ptr<WlState<Platform>>> wl_instantiate(ffi::Dictionary attrs)
{
    const auto handle = attrs.get<i64>("handle");
    auto entry = handle.has_value() ? ffi_registry().find_as<WlEntry>(handle.value()) : nullptr;
    if (!entry)
        return ffi::Error::InvalidArgument("mymyr: wl: the call names no registered rule");
    auto state = std::make_unique<WlState<Platform>>();
    state->entry = std::move(entry);
    return state;
}

template<bool Stable>
ffi::Error wl_cpu(WlState<0>* state, i64 entities, i64 entity_capacity, i64 /*handle*/, i64 k, i64 max_entities,
                  i64 oblivious, i64 rounds, i64 threads, i64 tuples, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            WlEntry& entry = entry_of(state);
            const Attributes attributes{Stable,    entities, entity_capacity, k,     max_entities,
                                        oblivious, rounds,   threads,         tuples};
            const wl::Request request = attributes.request();
            const Buffers b = buffers_of(entry.rule, attributes, ops, rets, false);
            ++entry.cpu_calls;
            wl_run(entry.rule, request, b.arrays, b.extents, b.counts, b.results, static_cast<u32>(threads));
        });
}

#define MYMYR_WL_ATTRS                                                                                                 \
    .Attr<i64>("entities")                                                                                             \
        .Attr<i64>("entity_capacity")                                                                                  \
        .Attr<i64>("handle")                                                                                           \
        .Attr<i64>("k")                                                                                                \
        .Attr<i64>("max_entities")                                                                                     \
        .Attr<i64>("oblivious")                                                                                        \
        .Attr<i64>("rounds")                                                                                           \
        .Attr<i64>("threads")                                                                                          \
        .Attr<i64>("tuples")                                                                                           \
        .RemainingArgs()                                                                                               \
        .RemainingRets()

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_wl_instantiate_cpu, wl_instantiate<0>, ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_wl_refine_cpu, wl_cpu<false>,
                              ffi::Ffi::Bind().Ctx<ffi::State<WlState<0>>>() MYMYR_WL_ATTRS);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_wl_stable_cpu, wl_cpu<true>,
                              ffi::Ffi::Bind().Ctx<ffi::State<WlState<0>>>() MYMYR_WL_ATTRS);

#if defined(MYMYR_HAS_CUDA)
/// The alignment of the scratch, and the slack that its result has for it.
constexpr u64 k_scratch_align = 256;

template<bool Stable>
ffi::Error wl_cuda(cudaStream_t stream, i32 ordinal, WlState<1>* state, i64 entities, i64 entity_capacity,
                   i64 /*handle*/, i64 k, i64 max_entities, i64 oblivious, i64 rounds, i64 threads, i64 tuples,
                   ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            const cuda::CallScope scope(Stable ? "encoding.wl.stable" : "encoding.wl.refine");
            WlEntry& entry = entry_of(state);
            const Attributes attributes{Stable,    entities, entity_capacity, k,     max_entities,
                                        oblivious, rounds,   threads,         tuples};
            const wl::Request request = attributes.request();
            const Buffers b = buffers_of(entry.rule, attributes, ops, rets, true);
            const u64 pad = (k_scratch_align - reinterpret_cast<std::uintptr_t>(b.scratch) % k_scratch_align) %
                            k_scratch_align;
            if (!b.scratch || b.scratch_bytes < pad)
                fail("the scratch has " + std::to_string(b.scratch_bytes) + " bytes");
            {
                cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
                cuda::check(cudaStreamIsCapturing(stream, &capture), "cudaStreamIsCapturing");
                ++(capture == cudaStreamCaptureStatusNone ? entry.cuda_calls : entry.captured_calls);
            }
            wl_device_enqueue(entry.rule, request, b.arrays, b.extents, b.counts, b.results,
                              static_cast<char*>(b.scratch) + pad, b.scratch_bytes - pad, ordinal, stream);
        });
}

ffi::Error wl_initialize(i32 ordinal, WlState<1>* state, ffi::Dictionary, ffi::RemainingArgs, ffi::RemainingRets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            wl_device_upload(entry_of(state).rule, ordinal);
        });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_wl_instantiate_cuda, wl_instantiate<1>, ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_wl_initialize_cuda, wl_initialize,
                              ffi::Ffi::BindInitialize()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<WlState<1>>>()
                                  .Attrs()
                                  .RemainingArgs()
                                  .RemainingRets());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_wl_refine_cuda, wl_cuda<false>,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<WlState<1>>>() MYMYR_WL_ATTRS,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_wl_stable_cuda, wl_cuda<true>,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<WlState<1>>>() MYMYR_WL_ATTRS,
                              {ffi::Traits::kCmdBufferCompatible});
#endif  // MYMYR_HAS_CUDA
#undef MYMYR_WL_ATTRS
#endif  // MYMYR_HAS_XLA_FFI

/// As those of encoding_jax_bindings.cpp: a target with its platform, its handlers by stage and whether XLA may trace
/// it into command buffers, and a state type with its platform and registration.
using Target = std::tuple<std::string, std::string, std::map<std::string, nb::capsule>, bool>;
using TypeRegistration = std::tuple<std::string, std::string, std::map<std::string, nb::capsule>>;

std::vector<Target> ffi_targets()
{
    std::vector<Target> out;
#if defined(MYMYR_HAS_XLA_FFI)
    const auto add = [&](const char* name, const char* platform, bool traced,
                         const std::vector<std::pair<const char*, XLA_FFI_Handler*>>& handlers)
    {
        std::map<std::string, nb::capsule> stages;
        for (const auto& [stage, handler] : handlers)
            stages.emplace(stage, nb::capsule(reinterpret_cast<void*>(handler)));
        out.emplace_back(name, platform, std::move(stages), traced);
    };
    add("mymyr_wl_refine", "cpu", false,
        {{"instantiate", mymyr_ffi_wl_instantiate_cpu}, {"execute", mymyr_ffi_wl_refine_cpu}});
    add("mymyr_wl_stable", "cpu", false,
        {{"instantiate", mymyr_ffi_wl_instantiate_cpu}, {"execute", mymyr_ffi_wl_stable_cpu}});
#if defined(MYMYR_HAS_CUDA)
    add("mymyr_wl_refine", "CUDA", true,
        {{"instantiate", mymyr_ffi_wl_instantiate_cuda},
         {"initialize", mymyr_ffi_wl_initialize_cuda},
         {"execute", mymyr_ffi_wl_refine_cuda}});
    add("mymyr_wl_stable", "CUDA", true,
        {{"instantiate", mymyr_ffi_wl_instantiate_cuda},
         {"initialize", mymyr_ffi_wl_initialize_cuda},
         {"execute", mymyr_ffi_wl_stable_cuda}});
#endif
#endif
    return out;
}

std::vector<TypeRegistration> ffi_types()
{
    std::vector<TypeRegistration> out;
#if defined(MYMYR_HAS_XLA_FFI)
    const auto add = [&](const char* platform, ffi::TypeId* id, const ffi::TypeInfo* info)
    {
        std::map<std::string, nb::capsule> registration;
        registration.emplace("type_id", nb::capsule(static_cast<void*>(id)));
        registration.emplace("type_info", nb::capsule(const_cast<void*>(static_cast<const void*>(info))));
        out.emplace_back("mymyr_wl_call", platform, std::move(registration));
    };
    add("cpu", &WlState<0>::id, &k_wl_state_info<0>);
#if defined(MYMYR_HAS_CUDA)
    add("CUDA", &WlState<1>::id, &k_wl_state_info<1>);
#endif
#endif
    return out;
}
}  // namespace

void bind_encoding_wl_jax(nb::module_& parent)
{
    nb::module_ m = nb::cast<nb::module_>(parent.attr("_encoding_wl"));
    m.def(
        "register_rule", [](const PyWlRule& rule) { return ffi_registry().add(std::make_shared<WlEntry>(rule)); },
        "rule"_a,
        "Enters a rule into the registry of the XLA FFI handles for good and returns its handle, a new one per call. "
        "The copies of the rule in the memory of devices are those of the rule.");
    m.def(
        "rule_calls",
        [](i64 handle)
        {
            const auto entry = ffi_registry().find_as<WlEntry>(handle);
            if (!entry)
                throw std::invalid_argument("mymyr: wl: no rule is registered under handle " + std::to_string(handle));
            nb::dict out;
            out["cpu"] = entry->cpu_calls.load();
            out["cuda"] = entry->cuda_calls.load();
            out["captured"] = entry->captured_calls.load();
            return out;
        },
        "handle"_a,
        "How often the targets ran for a rule: 'cpu', 'cuda' and 'captured', the CUDA calls that XLA traced into a "
        "command buffer, which it then replays without calling the target.");
    m.def("ffi_targets", &ffi_targets,
          "The XLA FFI handlers as (target name, platform, {stage: capsule}, command-buffer compatible) for "
          "jax.ffi.register_ffi_target; empty without the XLA FFI headers.");
    m.def("ffi_types", &ffi_types,
          "The FFI state types as (name, platform, {'type_id': capsule, 'type_info': capsule}) for "
          "jax.ffi.register_ffi_type.");
}
}  // namespace mymyr::python
