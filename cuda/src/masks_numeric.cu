// The action mask kernels over the rows of instances with numeric values (include/mymyr/cuda/mask_kernels.hpp): the
// schemas' mask matchers, whose bindings count where the numeric successor writer (numeric_writer.cuh) finds the action
// applicable. Compiled with --fmad=false, as numeric.cu.

#include "mymyr/cuda/mask_kernels.hpp"

#include "numeric_writer.cuh"

namespace mymyr::cuda::maskk
{
namespace
{
using namespace rl::dev;
using numeric::ActionWriter;
using numeric::device_row;
using numeric::numeric_preconditions;

constexpr unsigned k_block = 128;

unsigned grid(u64 threads)
{
    const u64 g = (threads + k_block - 1) / k_block;
    return static_cast<unsigned>(g < 65535u * 64u ? (g ? g : 1) : 65535u * 64u);
}

/// Row i's instance and view if the launch of width class OW runs it, else null.
template<u32 OW>
__device__ __forceinline__ const TaskView* numeric_task(const Rows& r, u64 i)
{
    const u32 inst = r.task_ids ? static_cast<u32>(r.task_ids[i]) : 0u;
    if (inst >= r.instances)
        return nullptr;
    const TaskView* t = r.views + inst;
    return t->ow == OW && t->numeric.slots ? t : nullptr;
}

/// Whether schema k's actions apply only under the rules of its numeric effects.
__device__ __forceinline__ bool numeric_effects(const TaskView& t, u32 k) { return t.numeric.schema[u64{k} * 2 + 1] != 0; }

/// The matcher `entry` of schema k (0: existence, d + 1: parameter d).
__device__ __forceinline__ const u32* mask_matcher(const TaskView& t, u32 k, u32 entry)
{
    return t.matcher + (u64{t.schema[u64{k} * k_sc_count + k_sc_masks]} + entry) * k_mc_count;
}

/// Runs a numeric matcher in the plan's order (the host's) over the row [nw atom words | slots].
template<u32 OW, class Emit>
__device__ __forceinline__ void run(const TaskView& t, const u32* mx, const u64* row, u32 nw, const u64* view,
                                    u32* bind, Emit& emit)
{
    const lifted::StateRef s{row, nw, nullptr, 0, row + nw};
    if constexpr (OW <= k_max_fc_ow)
    {
        if (device_fc(mx[k_mc_flags], MatchOrder::Matcher))
        {
            lifted::run_fc<OW, false, false, true>(t, mx, s, view, bind, emit);
            return;
        }
    }
    lifted::run_fixed<OW, lifted::k_max_depth, false, false, true>(t, mx, s, view, bind, emit);
}

/// The writer of the rules of schema k over one row (its successor goes to `out`, if it has rows).
template<u32 OW>
struct Rules
{
    lifted::Parents p;
    lifted::Views v;
    lifted::SuccessorRows out;
    ActionWriter<OW> writer;

    __device__ Rules(const TaskView& t, u32 k, const u64* row, u32 nw, const u64* view, u64 view_words, u32* error,
                     u32 bit)
        : p{row, 0, nw, 1, nullptr, 0}, v{const_cast<u64*>(view), view_words}, out{},
          writer{t, p, v, out, row, nullptr, k, 0, error, nw, bit}
    {
    }
};

/// Whether matcher mx of schema k has a binding over the row whose action applies; the first such binding in the
/// host's order is the one whose successor is checked.
template<u32 OW>
__device__ __forceinline__ bool first_applicable(const TaskView& t, const u32* mx, u32 k, const u64* row, u32 nw,
                                                 const u64* view, u64 view_words, u32* error, u32 bit)
{
    Rules<OW> rules(t, k, row, nw, view, view_words, error, bit);
    const bool numeric = numeric_effects(t, k);
    u32 bind[lifted::k_max_depth];
    bool found = false;
    auto emit = [&](const u32* b)
    {
        if (numeric && !rules.writer.collect(b))
            return true;
        found = true;
        return false;
    };
    run<OW>(t, mx, row, nw, view, bind, emit);
    return found;
}

template<u32 OW>
__global__ void k_numeric_schema_masks(Rows r, ViewRows v, u32 S, u8* out, u32* status)
{
    u64 row[lifted::k_max_words];
    const u64 n = r.rows * S;
    for (u64 x = u64{blockIdx.x} * blockDim.x + threadIdx.x; x < n; x += u64{gridDim.x} * blockDim.x)
    {
        const u64 i = x / S;
        const u32 k = static_cast<u32>(x % S);
        const TaskView* t = numeric_task<OW>(r, i);
        if (!t || k >= t->num_schemas)
            continue;
        const u32 nw = device_row(*t, r.data + i * r.stride, r.words, row);
        if (first_applicable<OW>(*t, mask_matcher(*t, k, 0), k, row, nw, v.data + i * v.words, v.words, status,
                                 k_overflow))
            out[x] = 1;
    }
}

template<u32 OW>
__global__ void k_numeric_object_masks(Rows r, ViewRows v, ObjectMasks m, u32* status)
{
    u64 row[lifted::k_max_words];
    u32 bind[lifted::k_max_depth];
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < r.rows; i += u64{gridDim.x} * blockDim.x)
    {
        const TaskView* t = numeric_task<OW>(r, i);
        const i32 sc = m.schema.schema ? m.schema.schema[i] : m.schema.value;
        if (!t || sc < 0 || static_cast<u32>(sc) >= t->num_schemas)
            continue;
        const u32 k = static_cast<u32>(sc), arity = t->schema[u64{k} * k_sc_count + k_sc_arity];
        if (m.depth >= arity)
        {
            atomicOr(status, k_bad_depth);
            continue;
        }
        const u32* mx = mask_matcher(*t, k, m.depth + 1);
        // a prefix object outside its parameter's static domain: no binding
        const u64* dom = t->dom0 + mx[k_mc_dom0];
        bool ok = true;
        for (u32 d = 0; d < m.depth && ok; ++d)
        {
            const u32 o = static_cast<u32>(m.prefix[i * m.stride + d]);
            ok = o < t->num_objects && ((dom[u64{d} * OW + o / 64] >> (o % 64)) & 1) != 0;
            bind[d] = o;
        }
        if (!ok)
            continue;
        const u32 nw = device_row(*t, r.data + i * r.stride, r.words, row);
        const u64* view = v.data + i * v.words;
        Rules<OW> rules(*t, k, row, nw, view, v.words, status, k_overflow);
        const bool numeric = numeric_effects(*t, k);
        u8* out = m.out + i * m.num_objects;
        const u32 depth = m.depth;
        auto emit = [&](const u32* b)
        {
            if (!out[b[depth]] && (!numeric || rules.writer.collect(b)))
                out[b[depth]] = 1;
            return true;
        };
        run<OW>(*t, mx, row, nw, view, bind, emit);
    }
}

template<u32 OW>
__global__ void k_numeric_applicable(Rows r, ViewRows v, SchemaArg a, const i32* binding, u32 width, u8* out,
                                     u32* status)
{
    u64 row[lifted::k_max_words];
    u32 bind[lifted::k_max_depth];
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < r.rows; i += u64{gridDim.x} * blockDim.x)
    {
        const TaskView* t = numeric_task<OW>(r, i);
        if (!t)
            continue;
        const i32 sc = a.schema ? a.schema[i] : a.value;
        bool ok = sc >= 0 && static_cast<u32>(sc) < t->num_schemas;
        if (ok)
        {
            const u32 k = static_cast<u32>(sc), arity = t->schema[u64{k} * k_sc_count + k_sc_arity];
            if (arity > width)
            {
                atomicOr(status, k_narrow_binding);
                ok = false;
            }
            for (u32 j = 0; j < arity && ok; ++j)
            {
                bind[j] = static_cast<u32>(binding[i * width + j]);
                ok = bind[j] < t->num_objects;
            }
            if (ok)
            {
                const u32 nw = device_row(*t, r.data + i * r.stride, r.words, row);
                ok = is_applicable(*t, k, bind, row, nw, nullptr, 0) && numeric_preconditions(*t, k, row, nw, bind);
                if (ok && numeric_effects(*t, k))
                {
                    Rules<OW> rules(*t, k, row, nw, v.data ? v.data + i * v.words : nullptr, v.words, status,
                                    k_overflow);
                    ok = rules.writer.collect(bind);
                }
            }
        }
        out[i] = ok ? 1 : 0;
    }
}

template<u32 OW>
__global__ void k_numeric_any(Rows r, ViewRows v, const u8* skip, u32* out, u64 stride, u32* error)
{
    u64 row[lifted::k_max_words];
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < r.rows; i += u64{gridDim.x} * blockDim.x)
    {
        const TaskView* t = numeric_task<OW>(r, i);
        if (!t || (skip && skip[i]))
            continue;
        const u32 nw = device_row(*t, r.data + i * r.stride, r.words, row);
        // the schemas in order, each with the matcher of the host's existence test (witness pruning)
        for (u32 k = 0; k < t->num_schemas; ++k)
        {
            const u32* mx = t->matcher + u64{t->schema[u64{k} * k_sc_count + k_sc_pre0]} * k_mc_count;
            if (first_applicable<OW>(*t, mx, k, row, nw, v.data + i * v.words, v.words, error, 1u))
            {
                out[i * stride] = 1;
                break;
            }
        }
    }
}

/// Calls f.template operator()<OW>() for the width class ow of the numeric kernels (cudaErrorInvalidValue for another).
template<class F>
cudaError_t by_numeric_width(u32 ow, F&& f)
{
    switch (ow)
    {
        case 1: return f.template operator()<1>();
        case 2: return f.template operator()<2>();
        case 3: return f.template operator()<3>();
        case 4: return f.template operator()<4>();
        case 5: return f.template operator()<5>();
        case 6: return f.template operator()<6>();
        case 7: return f.template operator()<7>();
        case 8: return f.template operator()<8>();
        default: return cudaErrorInvalidValue;
    }
}
}  // namespace

cudaError_t launch_numeric_schema_masks(const Rows& r, ViewRows v, u32 ow, u32 num_schemas, u8* out, u32* status,
                                        cudaStream_t s)
{
    if (r.rows == 0 || num_schemas == 0)
        return cudaSuccess;
    return by_numeric_width(ow, [&]<u32 OW>()
    {
        k_numeric_schema_masks<OW><<<grid(r.rows * num_schemas), k_block, 0, s>>>(r, v, num_schemas, out, status);
        return cudaGetLastError();
    });
}

cudaError_t launch_numeric_object_masks(const Rows& r, ViewRows v, u32 ow, const ObjectMasks& m, u32* status,
                                        cudaStream_t s)
{
    if (r.rows == 0)
        return cudaSuccess;
    return by_numeric_width(ow, [&]<u32 OW>()
    {
        k_numeric_object_masks<OW><<<grid(r.rows), k_block, 0, s>>>(r, v, m, status);
        return cudaGetLastError();
    });
}

cudaError_t launch_numeric_applicable(const Rows& r, ViewRows v, u32 ow, SchemaArg schema, const i32* binding,
                                      u32 width, u8* out, u32* status, cudaStream_t s)
{
    if (r.rows == 0)
        return cudaSuccess;
    return by_numeric_width(ow, [&]<u32 OW>()
    {
        k_numeric_applicable<OW><<<grid(r.rows), k_block, 0, s>>>(r, v, schema, binding, width, out, status);
        return cudaGetLastError();
    });
}

cudaError_t launch_numeric_any(const Rows& r, ViewRows v, u32 ow, const u8* skip, u32* out, u64 stride, u32* error,
                               cudaStream_t s)
{
    if (r.rows == 0)
        return cudaSuccess;
    return by_numeric_width(ow, [&]<u32 OW>()
    {
        k_numeric_any<OW><<<grid(r.rows), k_block, 0, s>>>(r, v, skip, out, stride, error);
        return cudaGetLastError();
    });
}
}  // namespace mymyr::cuda::maskk
