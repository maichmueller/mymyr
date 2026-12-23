// The Weisfeiler-Leman refinement on the device (include/mymyr/cuda/wl.hpp): the arrays of the rules, and the calls.

#include "mymyr/cuda/wl.hpp"

#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/waits.hpp"
#include "wl_kernels.hpp"

#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mymyr::cuda
{
namespace wl = encoding::wl;

namespace
{
/// The arrays of a rule in one block, which is to be at `base`: the pointers of `view` become those into it.
std::vector<std::byte> packed(wl::RuleView& view, const std::byte* base)
{
    std::vector<std::byte> block;
    const auto put = [&]<class T>(const T*& array, u64 count)
    {
        const usize at = (block.size() + 7) / 8 * 8;
        block.resize(at + count * sizeof(T));
        if (count != 0)
            std::memcpy(block.data() + at, array, count * sizeof(T));
        array = reinterpret_cast<const T*>(base + at);
    };
    put(view.role, view.roles);
    put(view.role_flags, view.roles);
    put(view.constant, view.constants);
    put(view.relation, view.relations);
    put(view.flags, view.relations);
    put(view.arity, view.relations);
    put(view.key_position, view.relations);
    put(view.field, view.fields);
    put(view.read, view.max_arity);
    put(view.send, view.max_arity);
    return block;
}

/// Whether the values of numeric tuples are found by the running sum BatchView::numeric_skip.
template<class I>
bool needs_skip(const wl::RuleView& rule, const wl::BatchView<I>& batch)
{
    if (batch.simple || batch.relation_major)
        return false;
    for (u32 r = rule.first_numeric; r < rule.relations; ++r)
        if ((rule.flags[r] & wl::k_relation_used) != 0 && (rule.flags[r] & wl::k_relation_valued) != 0)
            return true;
    return false;
}

template<class I>
wl::Plan plan_for(const wl::Rule& rule, const WlCall<I>& call)
{
    const wl::Extents& extents = call.extents;
    const wl::RuleView& view = rule.view();
    rule.check_level(call.request.k);
    if (extents.graphs > static_cast<u64>(std::numeric_limits<i32>::max()))
        throw std::length_error("mymyr: wl: a device call takes at most 2^31 - 1 graphs");
    if (view.set && 2 * extents.arguments + extents.static_arguments > wl::k_max_set_arguments)
        throw std::length_error("mymyr: wl: the batch has " + std::to_string(extents.arguments) +
                                " tuple arguments, more than neighbors='set' counts on a device (2^30)");
    if (view.fields > wl::k_max_launch_fields)
        throw std::invalid_argument("mymyr: wl: the batch has " + std::to_string(view.fields) +
                                    " value arrays, a device call takes " + std::to_string(wl::k_max_launch_fields));
    const bool skip = needs_skip(view, call.batch);
    return wl::plan_of(call.request, view.set, extents, skip, skip ? detail::wl_scan_bytes(extents.graphs) : 0);
}
}  // namespace

WlDeviceRule::WlDeviceRule(ContextPtr ctx, std::shared_ptr<const wl::Rule> rule) : m_rule(std::move(rule))
{
    if (!ctx || !m_rule)
        throw std::invalid_argument("mymyr: wl: the rule of a device needs a device context and a rule");
    const PassiveWaits scope;
    m_view = m_rule->view();
    const DeviceGuard guard(ctx->device());
    const u64 bytes = packed(m_view, nullptr).size();
    m_block = DeviceBuffer(std::move(ctx), bytes);
    m_view = m_rule->view();
    const std::vector<std::byte> block = packed(m_view, static_cast<const std::byte*>(m_block.data()));
    const HostWait wait("the upload of the names of a rule");
    wait.copy(m_block.data(), block.data(), bytes, cudaMemcpyHostToDevice, m_block.stream());
    wait.stream(m_block.stream());
}

template<class I>
u64 wl_scratch_bytes(const wl::Rule& rule, const WlCall<I>& call)
{
    return plan_for(rule, call).bytes;
}

template<class I>
void wl_enqueue(const WlDeviceRule& rule, const WlCall<I>& call, void* scratch, u64 bytes, cudaStream_t stream)
{
    wl::Launch<I> p;
    p.request = call.request;
    p.plan = plan_for(rule.host(), call);
    if (bytes < p.plan.bytes)
        throw std::invalid_argument("mymyr: wl: the scratch has " + std::to_string(bytes) + " bytes, the call needs " +
                                    std::to_string(p.plan.bytes));
    if (call.fields.size() != rule.view().fields)
        throw std::invalid_argument("mymyr: wl: the batch has " + std::to_string(call.fields.size()) +
                                    " value arrays, its rule reads " + std::to_string(rule.view().fields));
    p.extents = call.extents;
    p.rule = rule.view();
    p.batch = call.batch;
    for (usize f = 0; f < call.fields.size(); ++f)
        p.field[f] = call.fields[f];
    p.live = call.live;
    p.sizes = call.sizes;
    p.asked = call.asked;
    p.out = call.out;
    p.status = call.status;
    p.scratch = static_cast<char*>(scratch);
    check(detail::launch_wl(p, needs_skip(rule.host().view(), call.batch), stream), "the kernels of a WL refinement");
}

template u64 wl_scratch_bytes(const wl::Rule&, const WlCall<i32>&);
template u64 wl_scratch_bytes(const wl::Rule&, const WlCall<i64>&);
template void wl_enqueue(const WlDeviceRule&, const WlCall<i32>&, void*, u64, cudaStream_t);
template void wl_enqueue(const WlDeviceRule&, const WlCall<i64>&, void*, u64, cudaStream_t);
}  // namespace mymyr::cuda
