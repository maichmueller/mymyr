#pragma once

// The Weisfeiler-Leman refinement of batches in device memory (encoding/wl.hpp has the levels, the options and the
// formulas, whose colours are those of the host bit for bit).
//
// A call enqueues a fixed sequence of launches on a stream and waits for nothing, so that it can be captured. It reads
// the live graphs and the overflow bits of a batch on the device, and takes its scratch from the caller, whose size
// follows from the extents of the arrays and from the request.

#include "mymyr/cuda/runtime.hpp"
#include "mymyr/encoding/wl_launch.hpp"

#include <cuda_runtime_api.h>

#include <memory>
#include <span>

namespace mymyr::cuda
{
/// A rule with a copy of its arrays, a few KB, in the memory of a device, for the calls of every stream and thread. It
/// must live as long as the calls that use it run, and as the graphs that captured them.
class WlDeviceRule
{
public:
    /// Copies the arrays and waits for the copy.
    WlDeviceRule(ContextPtr ctx, std::shared_ptr<const encoding::wl::Rule> rule);

    [[nodiscard]] const encoding::wl::Rule& host() const noexcept { return *m_rule; }
    /// The view of the host's rule, with pointers into the memory of the device.
    [[nodiscard]] const encoding::wl::RuleView& view() const noexcept { return m_view; }

private:
    std::shared_ptr<const encoding::wl::Rule> m_rule;
    DeviceBuffer m_block;
    encoding::wl::RuleView m_view;
};

/// A batch in device memory and where its colours go.
template<class I>
struct WlCall
{
    encoding::wl::Request request;
    encoding::wl::Extents extents;
    encoding::wl::BatchView<I> batch;  // of wl::view_of, for the extent of the graphs
    std::span<const encoding::wl::FieldView<I>> fields;
    const i64* live = nullptr;   // the live graphs (one word); null: all
    const i64* sizes = nullptr;  // the size words of a batch encoded with capacities
    const u8* asked = nullptr;   // [graphs] the graphs whose stable colours are asked for; null: all
    encoding::wl::Outputs out;
    /// [2] the status bits, and wl::graph_word of the first graph above the limit of the entities, or wl::k_no_graph.
    /// Unlike the host's refine and stable, a call refuses no graph: such a one has the colours 0 and the round -1, and
    /// the bit wl::k_too_large. A batch that overflowed gives its own bits and no colours, one with more live entities
    /// than extents.entities the bit wl::k_too_large and none.
    u64* status = nullptr;
};

/// The bytes of scratch of a call, whose pointers are not read. Throws std::invalid_argument for a request that no
/// level takes and std::length_error for arrays that are too large.
template<class I>
[[nodiscard]] u64 wl_scratch_bytes(const encoding::wl::Rule& rule, const WlCall<I>& call);

/// Enqueues the call on `stream`, of the current device, which is the one of the rule. `scratch` has at least
/// wl_scratch_bytes bytes, aligned to 256.
template<class I>
void wl_enqueue(const WlDeviceRule& rule, const WlCall<I>& call, void* scratch, u64 bytes, cudaStream_t stream);

extern template u64 wl_scratch_bytes(const encoding::wl::Rule&, const WlCall<i32>&);
extern template u64 wl_scratch_bytes(const encoding::wl::Rule&, const WlCall<i64>&);
extern template void wl_enqueue(const WlDeviceRule&, const WlCall<i32>&, void*, u64, cudaStream_t);
extern template void wl_enqueue(const WlDeviceRule&, const WlCall<i64>&, void*, u64, cudaStream_t);
}  // namespace mymyr::cuda
