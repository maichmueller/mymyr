// mymyr._core._rl_search_jax: the XLA FFI targets of mymyr.rl.jax.BatchSearch.
//   Search(engine)               a _rl_search.BatchSearch registered for the targets below: `handle` is the FFI
//                                attribute of their calls
//   ffi_targets(), ffi_types()   the XLA FFI handlers and the state types, for jax.ffi.register_ffi_target and
//                                jax.ffi.register_ffi_type (empty without the XLA FFI headers)
//
// The targets run the host engine (CPU) or cuda::DeviceBatchSearch (CUDA, on XLA's stream) over the arrays of a set of
// searches. `arrays` are those of HostBatchSearch::layout() in its order, the arrays of the searches with one row per
// search of the call, and on CUDA those of Search.scratch_layout() after them; u64 and f64 are uint32 pairs (a
// trailing 2).
//   mymyr_search_init          operands task_ids int32 [n], states uint32 [n, 2 R] or [0] (the initial states),
//                              goal_pos and goal_neg uint32 [n, 2 W] or [0] (the instances' goals); results arrays
//   mymyr_search_advance       operands arrays, and values that are updated in place (the results alias them). On CUDA
//                              it waits for nothing and runs inside command buffers
//   mymyr_search_advance_sync  the same for the tables whose expansion needs the host: on CUDA it waits for the number
//                              of successors, so XLA runs it outside command buffers
//   mymyr_search_supply        operands arrays, values float32 [E] or [M], overflow uint32 [2] or [0] (a word of the
//                              observation's device_sizes: not zero halts); results arrays, in place
//   mymyr_search_paths         operands the arrays of the searches, node int32 [n]; results schema [n, T], binding
//                              [n, T, L], index [n, T], length [n], replaced [n, T]
// Tree searches (mymyr.rl.jax.TreeSearch) replace supply and add their results:
//   mymyr_search_supply_tree   operands arrays, logits float32 [M], values float32 [P], overflow as for supply;
//                              results arrays, in place; the attribute flat_exponent is that of the values' type
//   mymyr_search_tree_result   operands the arrays of the searches, begin uint32 [n, 2] (where the successors of each
//                              start go), policy float32 [rows], visits int32 [rows], q float32 [rows]; results action
//                              int32 [n], schema [n], binding [n, L], value float32 [n], raw_value [n], and policy,
//                              visits and q with the rows of these searches written (what lies past them is left out)
// Attributes of every target: handle, domain (of the searches' instances), pad (the instance of unused batch rows) and
// goals (init was given goal masks).
//
// State and lifetime: the instantiate stage looks the handle up once and keeps the entry as the call's state, which XLA
// destroys with the executable: a compiled function works on after its search is gone. A call that XLA captures into a
// command buffer replays fixed addresses, so it has a device engine of its own, whose scratch is sized before the
// capture by a step over searches that have ended; the other calls share the entry's engine.

#include "ffi_registry.hpp"
#include "rl_search.hpp"
#include "typing.hpp"

#if defined(MYMYR_HAS_CUDA)
#include "capture_scope.hpp"
#include "jax_device_tables.hpp"
#include "mymyr/cuda/batch_search.hpp"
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
#include <cstring>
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

namespace
{
namespace bs = rl::batch_search;

#if defined(MYMYR_HAS_CUDA)
/// A device engine: given up without a wait, after the recorded calls on XLA's streams.
using Engine = DeviceTables<cuda::DeviceBatchSearch>;
#endif

/// A batch search registered for the targets.
struct SearchEntry : FfiEntry
{
    static inline std::atomic<i64> live{0};  // the entries that the Python object or a compiled call still holds
    SearchEntry() { ++live; }
    ~SearchEntry() override { --live; }

    std::shared_ptr<rl::HostBatchSearch> host;
    std::vector<rl::BatchSearchArray> layout;
    std::mutex host_mutex;  // the host engine serves one call at a time
    std::atomic<u64> cpu_calls{0}, cuda_calls{0}, captured_calls{0};
#if defined(MYMYR_HAS_CUDA)
    struct Device
    {
        cuda::ContextPtr ctx;
        std::mutex mutex;  // of the engines' scratch and of the maps
        std::map<u32, std::shared_ptr<Engine>> engines;  // by domain, for the calls outside captures
        std::vector<rl::BatchSearchArray> scratch;  // the device scratch, the largest of every domain's
    };
    std::mutex devices_mutex;
    std::map<int, std::shared_ptr<Device>> devices;

    [[nodiscard]] std::shared_ptr<Engine> make_engine(const Device& d, u32 domain) const
    {
        const cuda::PassiveWaits constructing;
        const cuda::detail::RelaxedCaptureScope capture_mode;
        const cuda::DeviceGuard guard(d.ctx->device());
        auto made = std::make_shared<Engine>();
        made->ctx = d.ctx;
        made->tables = std::make_shared<cuda::DeviceBatchSearch>(d.ctx, host->suite(), domain, host->config());
        return made;
    }

    /// The device `ordinal`, with an engine of every domain (made on first use).
    std::shared_ptr<Device> device(int ordinal)
    {
        std::lock_guard lock(devices_mutex);
        if (const auto it = devices.find(ordinal); it != devices.end())
            return it->second;
        const cuda::PassiveWaits constructing;
        const cuda::detail::RelaxedCaptureScope capture_mode;
        auto d = std::make_shared<Device>();
        d->ctx = cuda::DeviceContext::create(ordinal);
        for (u32 domain = 0; domain < host->suite()->num_domains(); ++domain)
        {
            auto engine = make_engine(*d, domain);
            for (const rl::BatchSearchArray& s : engine->tables->scratch_layout())
            {
                const auto it = std::find_if(d->scratch.begin(), d->scratch.end(),
                                             [&](const auto& x) { return std::strcmp(x.name, s.name) == 0; });
                if (it == d->scratch.end())
                    d->scratch.push_back(s);
                else
                {
                    u64 mine = 1, theirs = 1;
                    for (i64 n : s.shape)
                        mine *= static_cast<u64>(n);
                    for (i64 n : it->shape)
                        theirs *= static_cast<u64>(n);
                    if (mine > theirs)
                        it->shape = s.shape;
                }
            }
            d->engines.emplace(domain, std::move(engine));
        }
        devices.emplace(ordinal, d);
        return d;
    }
#endif
};
using SearchEntryPtr = std::shared_ptr<SearchEntry>;

/// The registration of a batch search (Python).
class PySearchFfi
{
public:
    explicit PySearchFfi(const PyBatchSearch& search) : m_entry(std::make_shared<SearchEntry>())
    {
        m_entry->host = search.engine;
        m_entry->layout = search.engine->layout();
        m_handle = ffi_registry().add(m_entry);
    }
    ~PySearchFfi() { ffi_registry().remove(m_handle); }
    PySearchFfi(const PySearchFfi&) = delete;
    PySearchFfi& operator=(const PySearchFfi&) = delete;

    [[nodiscard]] i64 handle() const noexcept { return m_handle; }
    [[nodiscard]] SearchEntry& entry() const noexcept { return *m_entry; }

private:
    SearchEntryPtr m_entry;
    i64 m_handle = 0;
};

#if defined(MYMYR_HAS_XLA_FFI)
namespace ffi = xla::ffi;

[[noreturn]] void fail(const std::string& why) { throw std::invalid_argument("mymyr: BatchSearch: " + why); }

/// The state of one call site of an executable.
template<int Platform>
struct SearchCall
{
    static ffi::TypeId id;
    SearchEntryPtr entry;
    u32 domain = 0, pad = 0;
    bool goals = false;
#if defined(MYMYR_HAS_CUDA)
    std::mutex mutex;
    std::map<int, std::shared_ptr<Engine>> captured;  // the engines of the captured calls
#endif
};
template<int Platform>
ffi::TypeId SearchCall<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_search_call_info = ffi::MakeTypeInfo<SearchCall<Platform>>();
using CpuSearchCall = SearchCall<0>;
using CudaSearchCall = SearchCall<1>;

template<class Call>
ffi::ErrorOr<std::unique_ptr<Call>> instantiate_search(ffi::Dictionary attrs)
{
    const auto handle = attrs.get<i64>("handle"), domain = attrs.get<i64>("domain"), pad = attrs.get<i64>("pad");
    const auto goals = attrs.get<bool>("goals");
    if (!handle.has_value() || !domain.has_value() || !pad.has_value() || !goals.has_value())
        return ffi::Error::InvalidArgument("mymyr: BatchSearch: a call needs 'handle', 'domain', 'pad' and 'goals'");
    auto call = std::make_unique<Call>();
    call->entry = ffi_registry().find_as<SearchEntry>(handle.value());
    if (!call->entry)
        return ffi::Error::InvalidArgument(
            "mymyr: BatchSearch: no search is registered under handle " + std::to_string(handle.value()) +
            " (it was collected; keep the BatchSearch alive until its functions are compiled)");
    const rl::TaskSuite& suite = *call->entry->host->suite();
    if (domain.value() < 0 || domain.value() >= suite.num_domains() || pad.value() < 0 ||
        pad.value() >= static_cast<i64>(suite.size()))
        return ffi::Error::InvalidArgument("mymyr: BatchSearch: no such domain or instance");
    call->domain = static_cast<u32>(domain.value());
    call->pad = static_cast<u32>(pad.value());
    call->goals = goals.value();
    return call;
}

ffi::AnyBuffer operand(const ffi::RemainingArgs& ops, usize i)
{
    const auto b = ops.get<ffi::AnyBuffer>(i);
    if (!b.has_value())
        fail("a call without its operand " + std::to_string(i));
    return *b;
}

ffi::AnyBuffer result(const ffi::RemainingRets& rets, usize i)
{
    const auto b = rets.get<ffi::AnyBuffer>(i);
    if (!b.has_value())
        fail("a call without its result " + std::to_string(i));
    return **b;
}

/// `b` as `count` elements of `type`.
template<class T>
T* typed(ffi::AnyBuffer b, const char* name, ffi::DataType type, u64 count)
{
    if (b.element_type() != type || static_cast<u64>(b.element_count()) != count)
        fail(std::string("'") + name + "' has the wrong type or shape");
    return static_cast<T*>(b.untyped_data());
}

u64 bytes_of(const rl::BatchSearchArray& s, u32 searches)
{
    u64 n = rl::dtype_bytes(s.dtype);
    for (usize i = 0; i < s.shape.size(); ++i)
        n *= i == 0 && s.scope == rl::BatchSearchArray::Scope::Search ? searches : static_cast<u64>(s.shape[i]);
    return n;
}

/// The searches of a call: the rows of its `control` array, the operand `first` + its place in the layout.
u32 searches_of(const SearchEntry& e, const ffi::RemainingArgs& ops)
{
    for (usize i = 0; i < e.layout.size(); ++i)
        if (std::strcmp(e.layout[i].name, "control") == 0)
        {
            const ffi::AnyBuffer b = operand(ops, i);
            if (b.dimensions().size() != 2 || b.dimensions()[0] < 1 ||
                b.dimensions()[0] > static_cast<i64>(e.host->config().searches))
                fail("'control' must have one row per search");
            return static_cast<u32>(b.dimensions()[0]);
        }
    fail("a layout without control words");
}

/// Points `a` (and, on a device, `d`: the arrays of `scratch`) at the results of a call over every array, which are
/// its first operands updated in place: copy(dst, src, bytes) where XLA gave a result its own buffer.
template<class Scratch, class Copy>
void bind_arrays(const SearchEntry& e, const std::vector<rl::BatchSearchArray>& scratch, const ffi::RemainingArgs& ops,
                 const ffi::RemainingRets& rets, u32 searches, rl::BatchSearchArrays& a, Scratch&& assign_scratch,
                 Copy&& copy)
{
    const usize n = e.layout.size() + scratch.size();
    if (ops.size() < n || rets.size() != n)
        fail(std::string("a call over these arrays has ") + std::to_string(n) + " of them, not " +
             std::to_string(rets.size()) + ": the state was made for another device (or another search)");
    a.searches = searches;
    for (usize i = 0; i < n; ++i)
    {
        const bool host = i < e.layout.size();
        const rl::BatchSearchArray& s = host ? e.layout[i] : scratch[i - e.layout.size()];
        ffi::AnyBuffer in = operand(ops, i), out = result(rets, i);
        const u64 bytes = out.size_bytes(), least = bytes_of(s, searches);
        // (a domain's device scratch can be smaller than the array, which is the largest of every domain's)
        if ((host ? bytes != least : bytes < least) || in.size_bytes() != bytes)
            fail(std::string("the array '") + s.name + "' has the wrong size");
        if (bytes && reinterpret_cast<std::uintptr_t>(out.untyped_data()) % rl::dtype_bytes(s.dtype) != 0)
            fail(std::string("the array '") + s.name + "' is not aligned");
        if (bytes && out.untyped_data() != in.untyped_data())
            copy(out.untyped_data(), in.untyped_data(), bytes);
        if (host)
            rl::HostBatchSearch::assign(a, s.name, out.untyped_data());
        else
            assign_scratch(s.name, out.untyped_data());
    }
}

/// The inputs of init.
struct InitArgs
{
    const i32* ids = nullptr;
    u32 searches = 0;
    ffi::AnyBuffer states, pos, neg;
};

InitArgs init_args(const ffi::RemainingArgs& ops)
{
    if (ops.size() != 4)
        fail("init has 4 operands");
    const ffi::AnyBuffer ids = operand(ops, 0);
    if (ids.element_type() != ffi::DataType::S32 || ids.dimensions().size() != 1)
        fail("'task_ids' must be int32 [searches]");
    InitArgs out{static_cast<const i32*>(ids.untyped_data()), static_cast<u32>(ids.element_count()), operand(ops, 1),
                 operand(ops, 2), operand(ops, 3)};
    const auto rows = [&](const ffi::AnyBuffer& b, const char* name)
    {
        if (b.element_count() && (b.element_type() != ffi::DataType::U32 || b.dimensions().size() != 2 ||
                                  b.dimensions()[0] != static_cast<i64>(out.searches) || b.dimensions()[1] % 2 != 0))
            fail(std::string("'") + name + "' must be uint32 [searches, 2 words]");
        if (b.element_count() && reinterpret_cast<std::uintptr_t>(b.untyped_data()) % alignof(u64) != 0)
            fail(std::string("'") + name + "' is not 8-byte aligned");
    };
    rows(out.states, "states");
    rows(out.pos, "goal_pos");
    rows(out.neg, "goal_neg");
    if ((out.pos.element_count() == 0) != (out.neg.element_count() == 0))
        fail("goals must be a pair of masks");
    return out;
}

[[nodiscard]] bool lookahead(const SearchEntry& e) { return e.host->config().algorithm == bs::Algorithm::Iw; }

/// Starts the searches of `args`, whose arrays are in host memory, through init(ids, starts, masks). With `marks` (IW)
/// an unknown task id is left to init, which marks the search.
template<class Init>
void with_start_views(const rl::TaskSuite& suite, u32 domain, const InitArgs& args, const void* ids_data,
                      const void* states, const void* pos, const void* neg, bool marks, Init&& init)
{
    const u32 n = args.searches;
    const i32* ids = static_cast<const i32*>(ids_data);
    for (u32 b = 0; b < n; ++b)
    {
        if (marks && (ids[b] < 0 || ids[b] >= static_cast<i64>(suite.size())))
            continue;
        if (ids[b] < 0 || ids[b] >= static_cast<i64>(suite.size()))
            fail("task id " + std::to_string(ids[b]) + " is outside the " + suite.noun() + "'s " +
                 std::to_string(suite.size()) + " instances");
        if (suite.domain_of(static_cast<u32>(ids[b])) != domain)
            fail("an instance of another domain");
    }
    const u32 W = suite.words(), NN = suite.numeric_words();
    std::vector<u64> initial;
    rl::StateBatchView starts{static_cast<const u64*>(states), n, W, W + NN, NN};
    if (args.states.element_count())
    {
        const u32 row = static_cast<u32>(args.states.dimensions()[1] / 2);
        if (row < NN || row > W + NN)
            fail("'states' must have at most the table's " + std::to_string(W) + " atom words and its " +
                 std::to_string(NN) + " numeric words per row");
        starts = {static_cast<const u64*>(states), n, row - NN, row, NN};
    }
    else
    {
        initial.resize(usize{n} * (W + NN));
        for (u32 b = 0; b < n; ++b)
            if (ids[b] >= 0 && ids[b] < static_cast<i64>(suite.size()))
                suite.initial_row(static_cast<u32>(ids[b]), initial.data() + usize{b} * (W + NN), W, NN);
        starts.data = initial.data();
    }
    rl::RowGoalMasks masks;
    if (args.pos.element_count())
    {
        const u32 gp = static_cast<u32>(args.pos.dimensions()[1] / 2);
        const u32 gn = static_cast<u32>(args.neg.dimensions()[1] / 2);
        masks = {{static_cast<const u64*>(pos), n, gp, gp, 0}, {static_cast<const u64*>(neg), n, gn, gn, 0}};
    }
    init(ids, starts, args.pos.element_count() ? &masks : nullptr);
}

/// The operands of supply after the arrays.
struct SupplyArgs
{
    const f32* values = nullptr;
    const i64* overflow = nullptr;
};

SupplyArgs supply_args(const SearchEntry& e, const ffi::RemainingArgs& ops, usize arrays)
{
    if (ops.size() != arrays + 2)
        fail("supply has the arrays, the values and the overflow word: the state was made for another device (or "
             "another search)");
    const rl::BatchSearchConfig& c = e.host->config();
    SupplyArgs out;
    out.values = typed<const f32>(operand(ops, arrays), "values", ffi::DataType::F32,
                                  c.scores == bs::Scores::State ? c.evaluations : c.successors);
    const ffi::AnyBuffer overflow = operand(ops, arrays + 1);
    if (overflow.element_count())
    {
        out.overflow = reinterpret_cast<const i64*>(typed<const u32>(overflow, "overflow", ffi::DataType::U32, 2));
        if (reinterpret_cast<std::uintptr_t>(out.overflow) % alignof(i64) != 0)
            fail("'overflow' is not 8-byte aligned");
    }
    return out;
}

/// The arrays of paths.
struct PathArgs
{
    rl::BatchSearchArrays a;
    const i32* node = nullptr;
    u32 steps = 0;
    i32 *schema = nullptr, *binding = nullptr, *index = nullptr, *length = nullptr, *replaced = nullptr;
};

PathArgs path_args(const SearchEntry& e, const ffi::RemainingArgs& ops, const ffi::RemainingRets& rets)
{
    std::vector<const rl::BatchSearchArray*> own;
    usize control = 0;
    for (const rl::BatchSearchArray& s : e.layout)
        if (s.scope == rl::BatchSearchArray::Scope::Search)
        {
            if (std::strcmp(s.name, "control") == 0)
                control = own.size();
            own.push_back(&s);
        }
    if (ops.size() != own.size() + 1 || rets.size() != 5)
        fail("paths has the arrays of the searches, their nodes and 5 results");
    PathArgs out;
    const ffi::AnyBuffer words = operand(ops, control);
    if (words.dimensions().size() != 2)
        fail("'control' must have one row per search");
    const u32 n = static_cast<u32>(words.dimensions()[0]);
    out.a.searches = n;
    for (usize i = 0; i < own.size(); ++i)
    {
        ffi::AnyBuffer b = operand(ops, i);
        if (b.size_bytes() != bytes_of(*own[i], n))
            fail(std::string("the array '") + own[i]->name + "' has the wrong size");
        rl::HostBatchSearch::assign(out.a, own[i]->name, b.untyped_data());
    }
    out.node = typed<const i32>(operand(ops, own.size()), "node", ffi::DataType::S32, n);
    const ffi::AnyBuffer schema = result(rets, 0);
    if (schema.dimensions().size() != 2 || schema.dimensions()[0] != static_cast<i64>(n))
        fail("'schema' must be [searches, steps]");
    out.steps = static_cast<u32>(schema.dimensions()[1]);
    const u64 cells = u64{n} * out.steps, L = e.host->suite()->label_width();
    out.schema = typed<i32>(schema, "schema", ffi::DataType::S32, cells);
    out.binding = typed<i32>(result(rets, 1), "binding", ffi::DataType::S32, cells * L);
    out.index = typed<i32>(result(rets, 2), "index", ffi::DataType::S32, cells);
    out.length = typed<i32>(result(rets, 3), "length", ffi::DataType::S32, n);
    out.replaced = typed<i32>(result(rets, 4), "replaced", ffi::DataType::S32, cells);
    return out;
}

/// The operands of supply_tree after the arrays.
struct TreeSupplyArgs
{
    const f32 *logits = nullptr, *values = nullptr;
    const i64* overflow = nullptr;
    u32 flat_exponent = 0;
};

TreeSupplyArgs tree_supply_args(const SearchEntry& e, const ffi::Dictionary& attrs, const ffi::RemainingArgs& ops,
                                usize arrays)
{
    if (ops.size() != arrays + 3)
        fail("supply_tree has the arrays, the logits, the values and the overflow word: the state was made for another "
             "device (or another search)");
    const rl::BatchSearchConfig& c = e.host->config();
    if (c.algorithm != bs::Algorithm::Tree)
        fail("supply_tree is a tree search's");
    const auto flat = attrs.get<i64>("flat_exponent");
    if (!flat.has_value() || flat.value() < 0 || flat.value() > 0xFFFFFFFF)
        fail("supply_tree needs 'flat_exponent'");
    TreeSupplyArgs out;
    out.flat_exponent = static_cast<u32>(flat.value());
    out.logits = typed<const f32>(operand(ops, arrays), "logits", ffi::DataType::F32, c.successors);
    out.values = typed<const f32>(operand(ops, arrays + 1), "value", ffi::DataType::F32, c.parents);
    const ffi::AnyBuffer overflow = operand(ops, arrays + 2);
    if (overflow.element_count())
    {
        out.overflow = reinterpret_cast<const i64*>(typed<const u32>(overflow, "overflow", ffi::DataType::U32, 2));
        if (reinterpret_cast<std::uintptr_t>(out.overflow) % alignof(i64) != 0)
            fail("'overflow' is not 8-byte aligned");
    }
    return out;
}

/// The arrays of tree_result.
struct TreeResultArgs
{
    rl::BatchSearchArrays a;
    rl::TreeSearchOutputs out;
    u64 rows = 0;
};

/// copy(dst, src, bytes) brings policy, visits and q into their results where XLA gave them their own buffers.
template<class Copy>
TreeResultArgs tree_result_args(const SearchEntry& e, const ffi::RemainingArgs& ops, const ffi::RemainingRets& rets,
                                Copy&& copy)
{
    if (e.host->config().algorithm != bs::Algorithm::Tree)
        fail("tree_result is a tree search's");
    std::vector<const rl::BatchSearchArray*> own;
    usize control = 0;
    for (const rl::BatchSearchArray& s : e.layout)
        if (s.scope == rl::BatchSearchArray::Scope::Search)
        {
            if (std::strcmp(s.name, "control") == 0)
                control = own.size();
            own.push_back(&s);
        }
    if (ops.size() != own.size() + 4 || rets.size() != 8)
        fail("tree_result has the arrays of the searches, where their rows begin, policy, visits, q and 8 results");
    TreeResultArgs out;
    const ffi::AnyBuffer words = operand(ops, control);
    if (words.dimensions().size() != 2)
        fail("'control' must have one row per search");
    const u32 n = static_cast<u32>(words.dimensions()[0]);
    out.a.searches = n;
    for (usize i = 0; i < own.size(); ++i)
    {
        ffi::AnyBuffer b = operand(ops, i);
        if (b.size_bytes() != bytes_of(*own[i], n))
            fail(std::string("the array '") + own[i]->name + "' has the wrong size");
        rl::HostBatchSearch::assign(out.a, own[i]->name, b.untyped_data());
    }
    const u64 L = e.host->suite()->label_width();
    const i32* begin = reinterpret_cast<const i32*>(
        typed<const u32>(operand(ops, own.size()), "begin", ffi::DataType::U32, u64{n} * 2));
    if (reinterpret_cast<std::uintptr_t>(begin) % alignof(i64) != 0)
        fail("'begin' is not 8-byte aligned");
    out.out.begin = reinterpret_cast<const i64*>(begin);
    out.out.action = typed<i32>(result(rets, 0), "action", ffi::DataType::S32, n);
    out.out.schema = typed<i32>(result(rets, 1), "schema", ffi::DataType::S32, n);
    out.out.binding = typed<i32>(result(rets, 2), "binding", ffi::DataType::S32, u64{n} * L);
    out.out.value = typed<f32>(result(rets, 3), "value", ffi::DataType::F32, n);
    out.out.raw_value = typed<f32>(result(rets, 4), "raw_value", ffi::DataType::F32, n);
    out.rows = static_cast<u64>(operand(ops, own.size() + 1).element_count());
    const auto rows = [&]<class T>(usize i, const char* name, ffi::DataType type, T*& to)
    {
        ffi::AnyBuffer in = operand(ops, own.size() + 1 + i), written = result(rets, 5 + i);
        to = typed<T>(written, name, type, out.rows);
        (void)typed<const T>(in, name, type, out.rows);
        if (out.rows && written.untyped_data() != in.untyped_data())
            copy(written.untyped_data(), in.untyped_data(), written.size_bytes());
    };
    rows(0, "policy", ffi::DataType::F32, out.out.policy);
    rows(1, "visits", ffi::DataType::S32, out.out.visits);
    rows(2, "q", ffi::DataType::F32, out.out.q);
    return out;
}

/// The host engine writes every successor of every start: into arrays of their number where the given ones are too
/// short.
void host_tree_result(rl::HostBatchSearch& host, const TreeResultArgs& p)
{
    const u64 nodes = host.config().max_states;
    u64 total = 0;
    for (u32 b = 0; b < p.a.searches; ++b)
        total = std::max(total, static_cast<u64>(p.out.begin[b]) + static_cast<u64>(p.a.num_edges[b * nodes]));
    if (total <= p.rows)
        return host.result(p.a, p.out);
    std::vector<f32> policy(total), q(total);
    std::vector<i32> visits(total);
    std::copy_n(p.out.policy, p.rows, policy.data());
    std::copy_n(p.out.visits, p.rows, visits.data());
    std::copy_n(p.out.q, p.rows, q.data());
    rl::TreeSearchOutputs all = p.out;
    all.policy = policy.data();
    all.visits = visits.data();
    all.q = q.data();
    host.result(p.a, all);
    std::copy_n(policy.data(), p.rows, p.out.policy);
    std::copy_n(visits.data(), p.rows, p.out.visits);
    std::copy_n(q.data(), p.rows, p.out.q);
}

// ------------------------------------------------------------------------------------------------ CPU

const std::vector<rl::BatchSearchArray> k_no_scratch;
constexpr auto k_no_device_scratch = [](const char*, void*) {};
constexpr auto k_host_copy = [](void* dst, const void* src, u64 bytes) { std::memcpy(dst, src, bytes); };

ffi::Error search_init_cpu(CpuSearchCall* call, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            SearchEntry& e = *call->entry;
            const InitArgs args = init_args(ops);
            if (rets.size() != e.layout.size())
                fail("init runs on another kind of device than the search's: place the inputs of a jitted call on the "
                     "search's device, or call it under jax.default_device(search.device)");
            rl::BatchSearchArrays a;
            a.searches = args.searches;
            a.pad_instance = call->pad;
            for (usize i = 0; i < e.layout.size(); ++i)
            {
                ffi::AnyBuffer out = result(rets, i);
                if (out.size_bytes() != bytes_of(e.layout[i], args.searches))
                    fail(std::string("the array '") + e.layout[i].name + "' has the wrong size");
                if (out.size_bytes())
                    std::memset(out.untyped_data(), 0, out.size_bytes());
                rl::HostBatchSearch::assign(a, e.layout[i].name, out.untyped_data());
            }
            std::lock_guard lock(e.host_mutex);
            ++e.cpu_calls;
            // an IW search marks an invalid start, as on CUDA, where the call cannot read it
            const bool marks = lookahead(e);
            with_start_views(*e.host->suite(), call->domain, args, args.ids, args.states.untyped_data(),
                             args.pos.untyped_data(), args.neg.untyped_data(), marks,
                             [&](const i32* ids, rl::StateBatchView starts, const rl::RowGoalMasks* masks)
                             {
                                 e.host->init(a, ids, starts, masks,
                                              marks ? rl::Invalid::Mark : rl::Invalid::Throw);
                             });
        });
}

ffi::Error search_advance_cpu(CpuSearchCall* call, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            SearchEntry& e = *call->entry;
            rl::BatchSearchArrays a;
            bind_arrays(e, k_no_scratch, ops, rets, searches_of(e, ops), a, k_no_device_scratch, k_host_copy);
            a.pad_instance = call->pad;
            std::lock_guard lock(e.host_mutex);
            ++e.cpu_calls;
            e.host->advance(a);
        });
}

ffi::Error search_supply_cpu(CpuSearchCall* call, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            SearchEntry& e = *call->entry;
            const SupplyArgs s = supply_args(e, ops, e.layout.size());
            rl::BatchSearchArrays a;
            bind_arrays(e, k_no_scratch, ops, rets, searches_of(e, ops), a, k_no_device_scratch, k_host_copy);
            a.pad_instance = call->pad;
            std::lock_guard lock(e.host_mutex);
            ++e.cpu_calls;
            e.host->supply(a, s.values, s.overflow && *s.overflow != 0);
        });
}

ffi::Error search_paths_cpu(CpuSearchCall* call, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            SearchEntry& e = *call->entry;
            const PathArgs p = path_args(e, ops, rets);
            std::lock_guard lock(e.host_mutex);
            ++e.cpu_calls;
            e.host->paths(p.a, p.node, p.steps, p.schema, p.binding, p.index, p.length, p.replaced);
        });
}

ffi::Error search_supply_tree_cpu(CpuSearchCall* call, ffi::Dictionary attrs, ffi::RemainingArgs ops,
                                  ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            SearchEntry& e = *call->entry;
            const TreeSupplyArgs s = tree_supply_args(e, attrs, ops, e.layout.size());
            rl::BatchSearchArrays a;
            bind_arrays(e, k_no_scratch, ops, rets, searches_of(e, ops), a, k_no_device_scratch, k_host_copy);
            a.pad_instance = call->pad;
            std::lock_guard lock(e.host_mutex);
            ++e.cpu_calls;
            e.host->supply_tree(a, s.logits, s.values, s.flat_exponent, s.overflow && *s.overflow != 0);
        });
}

ffi::Error search_tree_result_cpu(CpuSearchCall* call, ffi::Dictionary, ffi::RemainingArgs ops,
                                  ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            SearchEntry& e = *call->entry;
            TreeResultArgs p = tree_result_args(e, ops, rets, k_host_copy);
            p.a.pad_instance = call->pad;
            std::lock_guard lock(e.host_mutex);
            ++e.cpu_calls;
            host_tree_result(*e.host, p);
        });
}

#define MYMYR_SEARCH_BINDING .Attrs().RemainingArgs().RemainingRets()
#define MYMYR_SEARCH_CPU ffi::Ffi::Bind().Ctx<ffi::State<CpuSearchCall>>() MYMYR_SEARCH_BINDING
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_instantiate_cpu, instantiate_search<CpuSearchCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_init_cpu, search_init_cpu, MYMYR_SEARCH_CPU);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_advance_cpu, search_advance_cpu, MYMYR_SEARCH_CPU);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_supply_cpu, search_supply_cpu, MYMYR_SEARCH_CPU);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_paths_cpu, search_paths_cpu, MYMYR_SEARCH_CPU);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_supply_tree_cpu, search_supply_tree_cpu, MYMYR_SEARCH_CPU);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_tree_result_cpu, search_tree_result_cpu, MYMYR_SEARCH_CPU);

// ------------------------------------------------------------------------------------------------ CUDA

#if defined(MYMYR_HAS_CUDA)
struct StreamCopy
{
    cudaStream_t s;
    void operator()(void* dst, const void* src, u64 bytes) const
    {
        cuda::check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s), "cudaMemcpyAsync");
    }
};

struct DeviceArrays
{
    rl::BatchSearchArrays a;
    cuda::BatchSearchScratch d;
};

DeviceArrays device_arrays(const SearchEntry& e, const SearchEntry::Device& d, const ffi::RemainingArgs& ops,
                           const ffi::RemainingRets& rets, u32 searches, u32 pad, cudaStream_t s)
{
    DeviceArrays out;
    bind_arrays(
        e, d.scratch, ops, rets, searches, out.a,
        [&](const char* name, void* data) { (void)cuda::DeviceBatchSearch::assign_scratch(out.d, name, data); },
        StreamCopy{s});
    out.a.pad_instance = pad;
    return out;
}

/// Uploads the tables to the call's device, so that no execute stage does while XLA captures it.
ffi::Error search_initialize_cuda(i32 ordinal, CudaSearchCall* call, ffi::Dictionary, ffi::RemainingArgs,
                                  ffi::RemainingRets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            (void)call->entry->device(ordinal);
        });
}

bool capturing(cudaStream_t s)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cuda::check(cudaStreamIsCapturing(s, &status), "cudaStreamIsCapturing");
    return status != cudaStreamCaptureStatusNone;
}

/// An engine whose expander holds the scratch of a step of the call: it has run one, over a search that has ended and
/// into arrays of its own, on its context's stream.
std::shared_ptr<Engine> sized_engine(const SearchEntry& e, const SearchEntry::Device& d, u32 domain,
                                                      bool goals)
{
    const cuda::PassiveWaits constructing;
    const cuda::detail::RelaxedCaptureScope capture_mode;
    const cuda::DeviceGuard guard(d.ctx->device());
    auto engine = e.make_engine(d, domain);
    const cudaStream_t s = d.ctx->stream();
    const cuda::HostWait sized("the scratch of a captured batch search");
    std::vector<cuda::DeviceBuffer> own;
    DeviceArrays x;
    x.a.searches = 1;
    auto allocate = [&](const rl::BatchSearchArray& array)
    {
        const u64 bytes = std::max<u64>(bytes_of(array, 1), 8);
        own.emplace_back(d.ctx, bytes, s);
        cuda::check(cudaMemsetAsync(own.back().data(), 0, bytes, s), "cudaMemsetAsync");
        return own.back().data();
    };
    for (const rl::BatchSearchArray& array : e.layout)
        rl::HostBatchSearch::assign(x.a, array.name, allocate(array));
    for (const rl::BatchSearchArray& array : d.scratch)
        (void)cuda::DeviceBatchSearch::assign_scratch(x.d, array.name, allocate(array));
    cuda::check(cudaMemsetAsync(x.a.control + bs::k_status, 1, sizeof(u32), s), "cudaMemsetAsync");
    engine->tables->advance(x.a, x.d, goals, s);
    sized.stream(s);
    return engine;
}

ffi::Error search_advance_cuda(cudaStream_t st, i32 ordinal, CudaSearchCall* call, ffi::Dictionary,
                               ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            const cuda::CallScope scope("BatchSearch.step");
            SearchEntry& e = *call->entry;
            const auto d = e.device(ordinal);
            const DeviceArrays x = device_arrays(e, *d, ops, rets, searches_of(e, ops), call->pad, st);
            const bool captured = capturing(st);
            ++e.cuda_calls;
            const auto refuse = [&](const cuda::DeviceBatchSearch& engine)
            {
                if (const std::string why = engine.async_unsupported(e.host->config().parents); !why.empty())
                    fail("the call was traced for the CPU and runs on CUDA, where a step has to wait: " + why +
                         ". Make the BatchSearch with device= the device it runs on");
            };
            if (!captured)
            {
                std::lock_guard lock(d->mutex);
                Engine& shared = *d->engines.at(call->domain);
                refuse(*shared.tables);
                const EndOfCall<cuda::DeviceBatchSearch> end{&shared, st};
                shared.tables->advance(x.a, x.d, call->goals, st);
                return;
            }
            ++e.captured_calls;
            std::lock_guard lock(call->mutex);
            std::shared_ptr<Engine>& own = call->captured[ordinal];
            if (!own)
            {
                refuse(*d->engines.at(call->domain)->tables);
                own = sized_engine(e, *d, call->domain, call->goals);
            }
            own->tables->advance(x.a, x.d, call->goals, st);
        });
}

/// The same step for the tables whose expansion needs the host: it waits for the number of successors.
ffi::Error search_advance_sync_cuda(cudaStream_t st, i32 ordinal, CudaSearchCall* call, ffi::Dictionary,
                                    ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            const cuda::CallScope scope("BatchSearch.step");
            SearchEntry& e = *call->entry;
            const auto d = e.device(ordinal);
            const DeviceArrays x = device_arrays(e, *d, ops, rets, searches_of(e, ops), call->pad, st);
            std::lock_guard lock(d->mutex);
            ++e.cuda_calls;
            Engine& shared = *d->engines.at(call->domain);
            const EndOfCall<cuda::DeviceBatchSearch> end{&shared, st};
            shared.tables->advance_sync(x.a, x.d, call->goals, st);
        });
}

ffi::Error search_supply_cuda(cudaStream_t st, i32 ordinal, CudaSearchCall* call, ffi::Dictionary,
                              ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            const cuda::CallScope scope("BatchSearch.step");
            SearchEntry& e = *call->entry;
            const auto d = e.device(ordinal);
            const SupplyArgs s = supply_args(e, ops, e.layout.size() + d->scratch.size());
            const DeviceArrays x = device_arrays(e, *d, ops, rets, searches_of(e, ops), call->pad, st);
            ++e.cuda_calls;
            Engine& shared = *d->engines.at(call->domain);
            const EndOfCall<cuda::DeviceBatchSearch> end{capturing(st) ? nullptr : &shared, st};
            shared.tables->supply(x.a, x.d, s.values, s.overflow, st);
        });
}

ffi::Error search_paths_cuda(cudaStream_t st, i32 ordinal, CudaSearchCall* call, ffi::Dictionary,
                             ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            const cuda::CallScope scope("BatchSearchResult.paths");
            SearchEntry& e = *call->entry;
            const auto d = e.device(ordinal);
            const PathArgs p = path_args(e, ops, rets);
            ++e.cuda_calls;
            Engine& shared = *d->engines.at(call->domain);
            const EndOfCall<cuda::DeviceBatchSearch> end{capturing(st) ? nullptr : &shared, st};
            shared.tables->paths(p.a, {}, p.node, p.steps, p.schema, p.binding, p.index, p.length, p.replaced, st);
        });
}

ffi::Error search_supply_tree_cuda(cudaStream_t st, i32 ordinal, CudaSearchCall* call, ffi::Dictionary attrs,
                                   ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            const cuda::CallScope scope("TreeSearch.step");
            SearchEntry& e = *call->entry;
            const auto d = e.device(ordinal);
            const TreeSupplyArgs s = tree_supply_args(e, attrs, ops, e.layout.size() + d->scratch.size());
            const DeviceArrays x = device_arrays(e, *d, ops, rets, searches_of(e, ops), call->pad, st);
            ++e.cuda_calls;
            Engine& shared = *d->engines.at(call->domain);
            const EndOfCall<cuda::DeviceBatchSearch> end{capturing(st) ? nullptr : &shared, st};
            shared.tables->supply_tree(x.a, x.d, s.logits, s.values, s.flat_exponent, s.overflow, st);
        });
}

ffi::Error search_tree_result_cuda(cudaStream_t st, i32 ordinal, CudaSearchCall* call, ffi::Dictionary,
                                   ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            const cuda::CallScope scope("TreeSearch.result");
            SearchEntry& e = *call->entry;
            const auto d = e.device(ordinal);
            TreeResultArgs p = tree_result_args(e, ops, rets, StreamCopy{st});
            p.a.pad_instance = call->pad;
            ++e.cuda_calls;
            Engine& shared = *d->engines.at(call->domain);
            const EndOfCall<cuda::DeviceBatchSearch> end{capturing(st) ? nullptr : &shared, st};
            shared.tables->tree_result(p.a, {}, p.out, p.rows, st);
        });
}

/// The starts of IW searches from the call's device buffers (the arrays are zero): the call waits for nothing.
void start_on_device(SearchEntry& e, SearchEntry::Device& d, CudaSearchCall& call, const InitArgs& args,
                     const DeviceArrays& x, cudaStream_t st)
{
    const rl::TaskSuite& suite = *e.host->suite();
    const u32 NN = suite.numeric_words();
    cuda::searchk::StartRows from;
    from.task_ids = args.ids;
    if (args.states.element_count())
    {
        const u32 row = static_cast<u32>(args.states.dimensions()[1] / 2);
        if (row < NN || row > suite.words() + NN)
            fail("'states' must have at most the table's " + std::to_string(suite.words()) + " atom words and its " +
                 std::to_string(NN) + " numeric words per row");
        from.states = static_cast<const u64*>(args.states.untyped_data());
        from.words = row - NN;
    }
    if (args.pos.element_count())
    {
        if (args.pos.dimensions()[1] != args.neg.dimensions()[1])
            fail("'goal_pos' and 'goal_neg' must have the same words per row");
        from.goal_pos = static_cast<const u64*>(args.pos.untyped_data());
        from.goal_neg = static_cast<const u64*>(args.neg.untyped_data());
        from.goal_words = static_cast<u32>(args.pos.dimensions()[1] / 2);
    }
    std::lock_guard lock(d.mutex);
    ++e.cuda_calls;
    Engine& shared = *d.engines.at(call.domain);
    const EndOfCall<cuda::DeviceBatchSearch> end{&shared, st};
    shared.tables->start(x.a, x.d, from, st);
}

/// The inputs are copied to the host, where the start states are computed: the call waits.
ffi::Error search_init_cuda(cudaStream_t st, i32 ordinal, CudaSearchCall* call, ffi::Dictionary,
                            ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            SearchEntry& e = *call->entry;
            std::optional<cuda::WaitScope> scope;
            if (!lookahead(e))
                scope.emplace("BatchSearch.init", "the start states");
            const auto d = e.device(ordinal);
            const InitArgs args = init_args(ops);
            const usize host = e.layout.size();
            if (rets.size() != host + d->scratch.size())
                fail("init runs on another kind of device than the search's: place the inputs of a jitted call on the "
                     "search's device, or call it under jax.default_device(search.device)");
            DeviceArrays x;
            x.a.searches = args.searches;
            x.a.pad_instance = call->pad;
            for (usize i = 0; i < rets.size(); ++i)
            {
                const rl::BatchSearchArray& s = i < host ? e.layout[i] : d->scratch[i - host];
                ffi::AnyBuffer out = result(rets, i);
                const u64 bytes = out.size_bytes(), least = bytes_of(s, args.searches);
                if (i < host ? bytes != least : bytes < least)
                    fail(std::string("the array '") + s.name + "' has the wrong size");
                if (bytes)
                    cuda::check(cudaMemsetAsync(out.untyped_data(), 0, bytes, st), "cudaMemsetAsync");
                if (i < host)
                    rl::HostBatchSearch::assign(x.a, s.name, out.untyped_data());
                else
                    (void)cuda::DeviceBatchSearch::assign_scratch(x.d, s.name, out.untyped_data());
            }
            const bool goals = args.pos.element_count() != 0;
            if (lookahead(e) && d->engines.at(call->domain)->tables->start_unsupported(goals).empty())
                return start_on_device(e, *d, *call, args, x, st);
            if (!scope)  // the goals of an IW start that the device does not evaluate
                scope.emplace("IwLookahead", "the start states");
            // the inputs in host memory, in u64 words
            const auto words = [](const ffi::AnyBuffer& b) { return (b.size_bytes() + 7) / 8; };
            ffi::AnyBuffer ids_buffer = operand(ops, 0);
            std::vector<u64> ids(words(ids_buffer)), states(words(args.states)), pos(words(args.pos)),
                neg(words(args.neg));
            {
                const cuda::HostWait wait("the start states");
                const auto copy = [&](std::vector<u64>& to, const ffi::AnyBuffer& from)
                {
                    if (from.size_bytes())
                        wait.copy(to.data(), from.untyped_data(), from.size_bytes(), cudaMemcpyDeviceToHost, st);
                };
                copy(ids, ids_buffer);
                copy(states, args.states);
                copy(pos, args.pos);
                copy(neg, args.neg);
                wait.stream(st);
            }
            std::lock_guard lock(d->mutex);
            ++e.cuda_calls;
            Engine& shared = *d->engines.at(call->domain);
            const EndOfCall<cuda::DeviceBatchSearch> end{&shared, st};
            cuda::DeviceBatchSearch& engine = *shared.tables;
            // an IW search marks an invalid start, as start_on_device does
            const bool marks = lookahead(e);
            with_start_views(*e.host->suite(), call->domain, args, ids.data(), states.data(), pos.data(), neg.data(),
                             marks,
                             [&](const i32* task_ids, rl::StateBatchView starts, const rl::RowGoalMasks* masks) {
                                 engine.init(x.a, x.d, task_ids, starts, masks, st,
                                             marks ? rl::Invalid::Mark : rl::Invalid::Throw);
                             });
        });
}

#define MYMYR_SEARCH_CUDA                                                                                              \
    ffi::Ffi::Bind()                                                                                                   \
        .Ctx<ffi::PlatformStream<cudaStream_t>>()                                                                      \
        .Ctx<ffi::DeviceOrdinal>()                                                                                     \
        .Ctx<ffi::State<CudaSearchCall>>() MYMYR_SEARCH_BINDING
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_instantiate_cuda, instantiate_search<CudaSearchCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_initialize_cuda, search_initialize_cuda,
                              ffi::Ffi::BindInitialize()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaSearchCall>>() MYMYR_SEARCH_BINDING);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_init_cuda, search_init_cuda, MYMYR_SEARCH_CUDA);
// kernels and memsets on XLA's stream: compatible with command buffers
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_advance_cuda, search_advance_cuda, MYMYR_SEARCH_CUDA,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_advance_sync_cuda, search_advance_sync_cuda, MYMYR_SEARCH_CUDA);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_supply_cuda, search_supply_cuda, MYMYR_SEARCH_CUDA,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_paths_cuda, search_paths_cuda, MYMYR_SEARCH_CUDA,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_supply_tree_cuda, search_supply_tree_cuda, MYMYR_SEARCH_CUDA,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_search_tree_result_cuda, search_tree_result_cuda, MYMYR_SEARCH_CUDA,
                              {ffi::Traits::kCmdBufferCompatible});
#endif  // MYMYR_HAS_CUDA
#endif  // MYMYR_HAS_XLA_FFI

/// A target: its name, platform, handlers per execution stage and whether XLA may trace its calls into command buffers
/// (the trait kCmdBufferCompatible, which JAX's registration takes again).
using Target = std::tuple<std::string, std::string, std::map<std::string, nb::capsule>, bool>;

std::vector<Target> ffi_targets()
{
    std::vector<Target> out;
#if defined(MYMYR_HAS_XLA_FFI)
    const auto add = [&](const char* name, const char* platform, XLA_FFI_Handler* instantiate,
                         XLA_FFI_Handler* initialize, XLA_FFI_Handler* execute, bool command_buffer)
    {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", nb::capsule(reinterpret_cast<void*>(instantiate)));
        if (initialize)
            stages.emplace("initialize", nb::capsule(reinterpret_cast<void*>(initialize)));
        stages.emplace("execute", nb::capsule(reinterpret_cast<void*>(execute)));
        out.emplace_back(name, platform, std::move(stages), command_buffer);
    };
    const auto cpu = [&](const char* name, XLA_FFI_Handler* execute)
    { add(name, "cpu", mymyr_ffi_search_instantiate_cpu, nullptr, execute, false); };
    cpu("mymyr_search_init", mymyr_ffi_search_init_cpu);
    cpu("mymyr_search_advance", mymyr_ffi_search_advance_cpu);
    cpu("mymyr_search_advance_sync", mymyr_ffi_search_advance_cpu);
    cpu("mymyr_search_supply", mymyr_ffi_search_supply_cpu);
    cpu("mymyr_search_paths", mymyr_ffi_search_paths_cpu);
    cpu("mymyr_search_supply_tree", mymyr_ffi_search_supply_tree_cpu);
    cpu("mymyr_search_tree_result", mymyr_ffi_search_tree_result_cpu);
#if defined(MYMYR_HAS_CUDA)
    const auto gpu = [&](const char* name, XLA_FFI_Handler* execute, bool command_buffer)
    {
        add(name, "CUDA", mymyr_ffi_search_instantiate_cuda, mymyr_ffi_search_initialize_cuda, execute,
            command_buffer);
    };
    gpu("mymyr_search_init", mymyr_ffi_search_init_cuda, false);
    gpu("mymyr_search_advance", mymyr_ffi_search_advance_cuda, true);
    gpu("mymyr_search_advance_sync", mymyr_ffi_search_advance_sync_cuda, false);
    gpu("mymyr_search_supply", mymyr_ffi_search_supply_cuda, true);
    gpu("mymyr_search_paths", mymyr_ffi_search_paths_cuda, true);
    gpu("mymyr_search_supply_tree", mymyr_ffi_search_supply_tree_cuda, true);
    gpu("mymyr_search_tree_result", mymyr_ffi_search_tree_result_cuda, true);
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
    const auto add = [&](const char* platform, ffi::TypeId* id, const ffi::TypeInfo* info)
    {
        std::map<std::string, nb::capsule> reg;
        reg.emplace("type_id", nb::capsule(static_cast<void*>(id)));
        reg.emplace("type_info", nb::capsule(const_cast<void*>(static_cast<const void*>(info))));
        out.emplace_back("mymyr_search_call", platform, std::move(reg));
    };
    add("cpu", &CpuSearchCall::id, &k_search_call_info<0>);
#if defined(MYMYR_HAS_CUDA)
    add("CUDA", &CudaSearchCall::id, &k_search_call_info<1>);
#endif
#endif
    return out;
}
}  // namespace

void bind_rl_search_jax(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_rl_search_jax",
                                         "XLA FFI targets of the searches of a batch (mymyr.rl.jax).");
    nb::class_<PySearchFfi>(m, "Search", "A batch search registered for the XLA FFI targets.")
        .def(nb::init<const PyBatchSearch&>(), "engine"_a)
        .def_prop_ro("handle", &PySearchFfi::handle, "The FFI attribute `handle` of this search's calls.")
        .def(
            "scratch_layout",
            [](const PySearchFfi& self, int device)
            {
                std::vector<std::tuple<std::string, std::string, std::vector<i64>>> out;
#if defined(MYMYR_HAS_CUDA)
                std::shared_ptr<SearchEntry::Device> d;
                {
                    nb::gil_scoped_release release;
                    d = self.entry().device(device);
                }
                for (const rl::BatchSearchArray& s : d->scratch)
                    out.emplace_back(s.name,
                                     s.dtype == rl::DType::U8    ? "uint8"
                                     : s.dtype == rl::DType::I32 ? "int32"
                                     : s.dtype == rl::DType::U32 ? "uint32"
                                     : s.dtype == rl::DType::U64 ? "uint64"
                                                                 : "float64",
                                     s.shape);
#else
                (void)self;
                (void)device;
#endif
                return out;
            },
            "device"_a, "(name, dtype, shape) of the device scratch of a step on CUDA device `device`.")
        .def(
            "async_unsupported",
            [](const PySearchFfi& self, int device)
            {
                std::string why;
#if defined(MYMYR_HAS_CUDA)
                nb::gil_scoped_release release;
                SearchEntry& e = self.entry();
                const auto d = e.device(device);
                std::lock_guard lock(d->mutex);
                for (const auto& [domain, engine] : d->engines)
                    if (why.empty())
                        why = engine->tables->async_unsupported(e.host->config().parents);
#else
                (void)self;
                (void)device;
#endif
                return why;
            },
            "device"_a, "Why a step on CUDA device `device` waits for it (empty: it does not).")
        .def(
            "chunk_rows",
            [](const PySearchFfi& self, int device, u32 rows)
            {
#if defined(MYMYR_HAS_CUDA)
                nb::gil_scoped_release release;
                const auto d = self.entry().device(device);
                std::lock_guard lock(d->mutex);
                for (const auto& [domain, engine] : d->engines)
                    rows = std::min(rows, engine->tables->chunk_rows(rows));
#else
                (void)self;
                (void)device;
#endif
                return rows;
            },
            "device"_a, "rows"_a, "`rows` cut to the parents that one step expands without chunks.")
        .def(
            "stats",
            [](const PySearchFfi& self)
            {
                const SearchEntry& e = self.entry();
                return std::map<std::string, u64>{{"cpu_calls", e.cpu_calls.load()},
                                                  {"cuda_calls", e.cuda_calls.load()},
                                                  {"captured_calls", e.captured_calls.load()}};
            },
            "The calls of the targets so far (a replay of a command buffer enqueues none).");
    m.def("live_searches", [] { return SearchEntry::live.load(); },
          "The registrations that are alive, with their engines: a Search holds its own, and so does every compiled "
          "function that calls its targets.");
    m.def("ffi_targets", &ffi_targets);
    m.def("ffi_types", &ffi_types);
}
}  // namespace mymyr::python
