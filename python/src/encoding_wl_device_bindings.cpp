// The calls of mymyr._core._encoding_wl on batches in device memory (mymyr/encoding/_wl_torch.py, and
// encoding_wl_jax_bindings.cpp for the calls of JAX; CUDA builds).

#include "cuda_stream.hpp"
#include "encoding_wl_device.hpp"
#include "typing.hpp"

#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/wl.hpp"
#include "mymyr/encoding/schema.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <mutex>
#include <stdexcept>

namespace mymyr::python
{
cuda::ContextPtr process_context(int device);  // cuda_bindings.cpp

namespace
{
namespace wl = encoding::wl;
using namespace nb::literals;

/// `f(call)` with the call of the batch's index type. Its views live as long as `f` runs.
template<class F>
decltype(auto) with_call(const PyWlRule& rule, const wl::Request& request, const WlArraysArg& arrays,
                         const WlExtentsArg& extents, const F& f)
{
    const encoding::EncodingSchema& schema = *rule.schema;
    const auto make = [&]<class I>(I) -> decltype(auto)
    {
        const auto [batch, fields] = wl::view_of<I>(schema, std::get<0>(extents), wl_find(rule, arrays));
        cuda::WlCall<I> call;
        call.request = request;
        call.batch = batch;
        call.fields = fields;
        const u64 edges = wl_extent(rule, arrays, "edge_index");
        call.extents = {.graphs = std::get<0>(extents),
                        .entities = std::get<1>(extents),
                        .tuples = std::get<2>(extents),
                        // the edges of the Simple graph have two rows, and lead both ways
                        .arguments = batch.simple ? edges / 4 : wl_extent(rule, arrays, "relation_args"),
                        .static_arguments = rule.rule->view().statics ? wl_extent(rule, arrays, "static_args") : 0,
                        .cells = u64{batch.relations} + batch.static_relations,
                        .wide = sizeof(I) == 8};
        return f(call);
    };
    return schema.options().index == encoding::IndexType::I64 ? make(i64{}) : make(i32{});
}

/// The rule on a device, which is made there at the first use. The caller holds the mutex of the copies.
const cuda::WlDeviceRule& made_on(const PyWlRule& rule, int device)
{
    auto& copies = rule.copies->by_device;
    auto at = copies.find(device);
    if (at == copies.end())
        at = copies.emplace(device, std::make_shared<const cuda::WlDeviceRule>(process_context(device), rule.rule))
                 .first;
    return *static_cast<const cuda::WlDeviceRule*>(at->second.get());
}
}  // namespace

u64 wl_device_scratch(const PyWlRule& rule, const wl::Request& request, const WlArraysArg& arrays,
                      const WlExtentsArg& extents)
{
    return with_call(rule, request, arrays, extents,
                     [&](const auto& call) { return cuda::wl_scratch_bytes(*rule.rule, call); });
}

void wl_device_upload(const PyWlRule& rule, int device)
{
    const std::lock_guard lock(rule.copies->mutex);
    (void)made_on(rule, device);
}

void wl_device_enqueue(const PyWlRule& rule, const wl::Request& request, const WlArraysArg& arrays,
                       const WlExtentsArg& extents, const WlCountsArg& counts, const WlResultsArg& results,
                       void* scratch, u64 bytes, int device, cudaStream_t stream)
{
    const cuda::DeviceGuard guard(device);
    const cuda::WlDeviceRule* there = nullptr;
    {
        const std::lock_guard lock(rule.copies->mutex);
        if (!rule.copies->by_device.contains(device))
        {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            cuda::check(cudaStreamIsCapturing(stream, &capture), "cudaStreamIsCapturing");
            if (capture != cudaStreamCaptureStatusNone)
                throw std::invalid_argument("mymyr: encoding.wl: the first call on a device uploads the names of the "
                                            "relations: make one before the CUDA graph capture");
        }
        there = &made_on(rule, device);
    }
    with_call(rule, request, arrays, extents,
              [&]<class I>(cuda::WlCall<I>& call)
              {
                  call.live = reinterpret_cast<const i64*>(std::get<0>(counts));
                  call.sizes = reinterpret_cast<const i64*>(std::get<1>(counts));
                  call.asked = reinterpret_cast<const u8*>(std::get<2>(counts));
                  call.out = wl_outputs(extents, results);
                  call.status = reinterpret_cast<u64*>(std::get<5>(results));
                  cuda::wl_enqueue(*there, call, scratch, bytes, stream);
              });
}

void bind_encoding_wl_device(nb::module_& parent)
{
    nb::module_ m = nb::cast<nb::module_>(parent.attr("_encoding_wl"));
    m.def(
        "scratch_bytes",
        [](const PyWlRule& rule, const WlRequestArg& request, const WlArraysArg& arrays, const WlExtentsArg& extents)
        { return wl_device_scratch(rule, wl_request(request), arrays, extents); },
        "rule"_a, "request"_a, "arrays"_a, "extents"_a,
        "The bytes of device memory that enqueue needs beside the results. Of the arrays only the extents count.");
    m.def(
        "enqueue",
        [](const PyWlRule& rule, const WlRequestArg& request, const WlArraysArg& arrays, const WlExtentsArg& extents,
           const WlCountsArg& counts, const WlResultsArg& results, std::uintptr_t scratch, u64 bytes, int device,
           std::intptr_t stream)
        {
            const nb::gil_scoped_release release;
            wl_device_enqueue(rule, wl_request(request), arrays, extents, counts, results,
                              reinterpret_cast<void*>(scratch), bytes, device, cuda_stream(stream));
        },
        "rule"_a, "request"_a, "arrays"_a, "extents"_a, "counts"_a, "results"_a, "scratch"_a, "bytes"_a, "device"_a,
        "stream"_a,
        "Enqueues a refinement of arrays in the memory of a device on a stream. The arguments are those of Rule.run "
        "and the address of the scratch. The first call of a rule on a device uploads it, which waits; a call in a "
        "CUDA graph capture needs one before it. The rule must outlive the work and the graphs that captured it.");
}
}  // namespace mymyr::python
