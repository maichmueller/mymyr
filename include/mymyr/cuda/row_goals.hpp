#pragma once
// Goals of state rows on the device: rl::row_goals (rl/row_goals.hpp) over rows in device memory, with the same results
// bit for bit. The conditions under which the host function throws are bits of the row's status instead
// (rl/row_status.hpp), and the row gets the values of an invalid row.
//
// Destination-passing: the rows, the outputs and the scratch are device memory the caller owns; a call runs on one
// stream, synchronizes nothing and allocates nothing, so calls can be captured into CUDA graphs and replayed. The object
// is immutable after construction (the tables are uploaded and the context's stream synchronized), so any number of
// threads may call it at once on their own streams.
//
// Goals over derived atoms need the closure of each row under the axioms. The device evaluates it for the axioms of its
// expansion kernels (ChunkGenerator::axioms_unsupported) over object bitsets of at most lifted::k_max_ow words.
// unsupported() tells which goals are beyond them; calls that do not evaluate the instances' goals (goals given as
// masks, the status alone) run for every suite.

#include "mymyr/cuda/runtime.hpp"
#include "mymyr/rl/row_goals.hpp"
#include "mymyr/rl/task_suite.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mymyr::cuda
{
class RowGoals
{
public:
    /// Uploads the goals of the suite's instances, and the task arrays of those whose goals have derived literals.
    RowGoals(ContextPtr ctx, rl::TaskSuitePtr suite);
    ~RowGoals();
    RowGoals(const RowGoals&) = delete;
    RowGoals& operator=(const RowGoals&) = delete;

    /// Empty if the device evaluates the goals of every instance of the suite, else why not (for the first instance
    /// whose goal it does not evaluate).
    [[nodiscard]] static std::string unsupported(const rl::TaskSuite& suite);
    /// unsupported() of this object's suite.
    [[nodiscard]] const std::string& unsupported() const noexcept { return m_unsupported; }

    [[nodiscard]] const ContextPtr& context() const noexcept { return m_ctx; }
    [[nodiscard]] const rl::TaskSuitePtr& suite() const noexcept { return m_suite; }

    /// State rows in device memory: [rows, stride] u64, `words` atom words then the suite's numeric words, row i of
    /// instance task_ids[i] (device; null: a suite of one instance).
    struct Batch
    {
        const u64* states = nullptr;
        u64 rows = 0;
        u32 words = 0;
        u64 stride = 0;
        const i32* task_ids = nullptr;
    };
    /// Goals per row as masks (rl::RowGoalMasks) [rows, words], with one row per state or one for all of them.
    struct Masks
    {
        const u64* pos = nullptr;
        const u64* neg = nullptr;
        u64 rows = 0;
        u32 words = 0;
    };

    /// The scratch of a call that writes values under the goals of a suite's instances, where one of these goals has
    /// derived literals: words of a row of the matcher views and of the derived atoms. Other calls need no scratch.
    struct Scratch
    {
        u64 view_words = 0;
        u32 derived_words = 0;  // 0: no scratch

        /// The bytes (aligned to 8) for a call over `rows` rows. They stop growing where a call takes its rows in
        /// several passes.
        [[nodiscard]] u64 bytes(u64 rows) const noexcept;
    };
    /// The scratch of the calls over `suite`, from the tasks alone.
    [[nodiscard]] static Scratch scratch(const rl::TaskSuite& suite);
    /// scratch(*suite()).bytes(rows).
    [[nodiscard]] u64 scratch_bytes(u64 rows) const noexcept { return m_scratch.bytes(rows); }

    /// The outputs [rows] of rl::row_goals for the rows; a null output is not written. Throws std::invalid_argument for
    /// arrays of the wrong shapes, and for values under instance goals that unsupported() names.
    void run(const Batch& b, const Masks* goals, const rl::RowGoalOutputs& out, void* scratch, cudaStream_t s) const;
    /// The outputs under the instances' goals from rl::row_goals on the host, for a suite that unsupported() names. The
    /// call copies the rows and the outputs and waits for s, which `call` (a string literal) names. Throws
    /// std::invalid_argument while s is capturing.
    void run_on_host(const Batch& b, const rl::RowGoalOutputs& out, cudaStream_t s, const char* call) const;

private:
    struct Tables;
    void use(cudaStream_t s) const;

    ContextPtr m_ctx;
    rl::TaskSuitePtr m_suite;
    std::string m_unsupported;
    Scratch m_scratch;
    std::unique_ptr<const Tables> m_tables;
    mutable std::mutex m_mutex;
    mutable std::vector<cudaStream_t> m_streams;  // the streams the tables were used on
};
}  // namespace mymyr::cuda
