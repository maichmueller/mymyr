#pragma once
// The searches of a batch on the device (rl/batch_search.hpp: the searches, their arrays and their rules). One
// DeviceBatchSearch serves the searches over the instances of one domain of a suite; the arrays are the suite's widths.
//
//   cuda::DeviceBatchSearch engine(ctx, suite, domain, config);
//   // the caller allocates engine.host().layout() and engine.scratch_layout() in device memory
//   engine.init(a, scratch, task_ids, starts, goals, stream);            // host inputs; waits once
//   engine.advance(a, scratch, goals != nullptr, stream);               // the batch: a.count, a.batch_*
//   engine.supply(a, scratch, values, overflow, stream);
//
// IW lookaheads (rl::BatchSearchConfig with Algorithm::Iw) also start from device arrays without a wait (start()), so
// that a whole lookahead, its start included, can be captured.
//
// Every array equals the one that rl::HostBatchSearch keeps, byte for byte after every call, but for the hash tables
// and, with state scores, the rows of the expansion past its total (which the next step overwrites). advance() and
// supply() of searches whose expansion stays on the device (async_unsupported() empty) enqueue kernels only: they
// wait for nothing and can be captured into a CUDA graph. Others need advance_sync(), which waits for the device.
//
// One thread at a time per object and its arrays.

#include "mymyr/cuda/batch_search_kernels.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/rl/batch_search.hpp"

#include <memory>
#include <string>
#include <vector>

namespace mymyr::cuda
{
/// The device scratch of a step, as scratch_layout() names it.
struct BatchSearchScratch
{
    searchk::Scratch d;
    u64* wide = nullptr;  // [M, W + nn]: the successors of a domain with numeric rows narrower than the suite's
};

class DeviceBatchSearch
{
public:
    /// Throws like rl::HostBatchSearch and costs::build.
    DeviceBatchSearch(ContextPtr ctx, rl::TaskSuitePtr suite, u32 domain, const rl::BatchSearchConfig& config);
    ~DeviceBatchSearch();
    DeviceBatchSearch(const DeviceBatchSearch&) = delete;
    DeviceBatchSearch& operator=(const DeviceBatchSearch&) = delete;

    [[nodiscard]] const ContextPtr& context() const noexcept;
    /// The host engine over the same suite: layouts, and what init and plan compute on the host.
    [[nodiscard]] const rl::HostBatchSearch& host() const noexcept;
    [[nodiscard]] u32 domain() const noexcept;

    /// The scratch arrays (all of scope Scratch, names "dev_..."); zero them before the first call.
    [[nodiscard]] std::vector<rl::BatchSearchArray> scratch_layout() const;
    /// The member of `d` that `name` names; false for another name.
    static bool assign_scratch(BatchSearchScratch& d, std::string_view name, void* data);

    /// Why a step of `rows` parents would need the host (empty: it does not).
    [[nodiscard]] std::string async_unsupported(u64 rows) const;
    /// `rows` cut to what one step can expand without chunks.
    [[nodiscard]] u32 chunk_rows(u32 rows) const;

    /// rl::HostBatchSearch::init with host inputs, into device arrays. Waits for the device once.
    void init(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, const i32* task_ids,
              rl::StateBatchView starts, const rl::RowGoalMasks* goals, cudaStream_t s,
              rl::Invalid invalid = rl::Invalid::Throw);
    /// IW: why start() cannot run (empty: it can): instance goals that the device does not evaluate. With goal masks
    /// (`goals`) it always can.
    [[nodiscard]] std::string start_unsupported(bool goals) const;
    /// IW: init() from device memory, rows of the suite's width (null states: the initial states; null task ids:
    /// instance 0). Enqueues only, so it can be captured. A search whose instance is unknown or of another domain, or
    /// whose row or goal mask sets atoms that its instance does not have, has status Failed (Failure::Start) and the
    /// initial state of the pad instance as its only node.
    void start(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, const searchk::StartRows& from,
               cudaStream_t s);
    /// rl::HostBatchSearch::advance; `goals`: whether init was given goals. Needs async_unsupported(P) empty.
    void advance(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, bool goals, cudaStream_t s);
    /// advance() with the expansion on the path that waits for the device.
    void advance_sync(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, bool goals, cudaStream_t s);
    /// rl::HostBatchSearch::supply: `values` (device) [E] or [M]; `overflow` (device, may be null): not zero halts.
    void supply(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, const f32* values, const i64* overflow,
                cudaStream_t s);
    // Tree searches (Algorithm::Tree): init, then the caller writes seeds, env_ids, draws and noise, then advance and
    // supply_tree while searches run, and tree_result for the answers.

    /// rl::HostBatchSearch::supply_tree: `logits` (device) [M], `values` (device) [P]; `overflow` as for supply.
    void supply_tree(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, const f32* logits, const f32* values,
                     u32 flat_exponent, const i64* overflow, cudaStream_t s);
    /// rl::HostBatchSearch::result into device arrays, without a wait. The successors of the starts that lie past
    /// the first `rows` of policy, visits and q are left out.
    void tree_result(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, const rl::TreeSearchOutputs& out,
                     u64 rows, cudaStream_t s);
    /// rl::HostBatchSearch::paths, device arrays.
    void paths(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, const i32* node, u32 steps, i32* schema,
               i32* binding, i32* index, i32* length, i32* replaced, cudaStream_t s);

    struct Impl;

private:
    std::unique_ptr<Impl> m;
};
}  // namespace mymyr::cuda
