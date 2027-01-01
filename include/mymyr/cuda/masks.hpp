#pragma once
// Lifted action masks and label applicability on the device: rl::schema_masks, rl::parameter_masks and
// rl::is_applicable (rl/masks.hpp) over state rows in device memory, with the same results bit for bit, and the
// existence test of the label-mode environment (cuda/env.hpp). The kernels (cuda/mask_kernels.hpp) run each schema's
// mask matchers (rl/task_arrays_view.hpp, plan_schema k_sc_masks) over per-row matcher views: parameters before the
// asked one prebound from the prefix, the asked one enumerated, a witness searched for the rest.
//
// Destination-passing: the rows, the outputs, the views scratch ([rows, view_words()] u64 words) and the status word
// are device memory the caller owns; a call runs on one stream, zeroes its outputs and status first, synchronizes
// nothing and allocates nothing, so calls can be captured into CUDA graphs and replayed. Conditions under which the
// host functions throw set bits of the status word instead (rl/row_status.hpp, cuda/mask_kernels.hpp); the
// outputs of such rows are zero or unspecified.
//
// Rows of instances with numeric values are the atom words followed by the numeric words, in the CPU encoding; their
// masks take the numeric preconditions and the applicability rules of numeric effects (conflicting effects, undefined
// values, division by zero), and a successor value that is not an int32 sets maskk::k_overflow where the host raises.
//
// Tasks the kernels run: those of the device matchers (ChunkGenerator::unsupported) without axioms, whose schemas have
// at most lifted::k_max_depth parameters and, with numeric values, states of at most 64 words, numeric instances of at
// most 512 objects and no schema on the CPU fallback (unsupported() says why not). The object is immutable after
// construction (the tables are uploaded and the context's stream synchronized), so any number of threads may call it
// at once on their own streams.

#include "mymyr/cuda/device_table.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/rl/task_suite.hpp"

#include <mutex>
#include <string>
#include <vector>

namespace mymyr::cuda
{
class DeviceMasks
{
public:
    /// Uploads the suite's tables. Throws std::invalid_argument when the kernels do not run some instance.
    DeviceMasks(ContextPtr ctx, rl::TaskSuitePtr suite);
    DeviceMasks(const DeviceMasks&) = delete;
    DeviceMasks& operator=(const DeviceMasks&) = delete;

    /// Empty if the kernels run every instance of the suite, else why not (for the first instance they do not run).
    [[nodiscard]] static std::string unsupported(const rl::TaskSuite& suite);

    [[nodiscard]] const ContextPtr& context() const noexcept { return m_ctx; }
    [[nodiscard]] const rl::TaskSuitePtr& suite() const noexcept { return m_suite; }
    /// Words of the views scratch per row (the widest instance's matcher view, at least 1).
    [[nodiscard]] u64 view_words() const noexcept { return m_view_words; }
    /// The instances' device views [I] (the suite's global instance ids).
    [[nodiscard]] const rl::dev::TaskView* device_views() const noexcept;

    /// State rows in device memory: [rows, stride] u64 words, `words` atom words followed by the numeric words of a
    /// suite that has them, row i of instance task_ids[i] (device; null: a suite of one instance).
    struct Batch
    {
        const u64* states = nullptr;
        u64 rows = 0;
        u32 words = 0;
        u64 stride = 0;
        const i32* task_ids = nullptr;
    };
    /// A schema per row: schema[i] (device), or `value` for every row when schema is null.
    struct Schemas
    {
        const i32* schema = nullptr;
        i32 value = -1;
    };

    /// out [rows, suite.max_actions()] u8: rl::schema_masks.
    void schemas(const Batch& b, u8* out, u64* views, u32* status, cudaStream_t s) const;
    /// out [rows, num_objects] u8 (num_objects >= suite.max_objects()): rl::parameter_masks; prefix [rows, stride]
    /// (stride >= depth; may be null at depth 0). A depth at or past a selected schema's arity sets maskk::k_bad_depth.
    void objects(const Batch& b, Schemas schema, const i32* prefix, u32 stride, u32 depth, u8* out, u32 num_objects,
                 u64* views, u32* status, cudaStream_t s) const;
    /// Words of the views scratch per row of applicable() (0: it takes none).
    [[nodiscard]] u64 applicable_view_words() const noexcept { return m_applicable_views ? m_view_words : 0; }
    /// out [rows] u8: rl::is_applicable; binding [rows, width]. Fewer columns than a selected schema's arity set
    /// maskk::k_narrow_binding. views: [rows, applicable_view_words()].
    void applicable(const Batch& b, Schemas schema, const i32* binding, u32 width, u8* out, u64* views, u32* status,
                    cudaStream_t s) const;
    /// out[i * out_stride] = 1 if some action is applicable in row i, else 0, for the rows with skip[i] zero (skip
    /// null: every row; the others are not written). No checks of the rows. error (may be null): OR-ed with 1 where
    /// the successor of the action that the host's test ends at has a numeric value that is not an int32.
    void any(const Batch& b, const u8* skip, u32* out, u64 out_stride, u64* views, cudaStream_t s,
             u32* error = nullptr) const;
    /// The matcher views of the rows into views [rows, view_words()] (rows without an instance: not written).
    void views_of(const Batch& b, u64* views, cudaStream_t s) const;

private:
    void use(cudaStream_t s) const;
    void check_rows(const Batch& b, u32* status, cudaStream_t s) const;

    ContextPtr m_ctx;
    rl::TaskSuitePtr m_suite;
    std::vector<DeviceTaskTablePtr> m_tables;  // per domain
    rl::dev::TaskView m_view0{};               // instance 0's view (single-instance launches)
    DeviceBuffer m_views, m_words, m_slots;    // [I] device views, atom words, fluent slots
    DeviceBuffer m_action_views;               // [I] probabilistic: the views with the actions as the schemas
    /// The views the masks read: device_views(), or m_action_views.
    [[nodiscard]] const rl::dev::TaskView* action_views() const noexcept;
    // the object-bitset width classes of the instances without and with numeric values
    std::vector<u32> m_ows, m_numeric_ows;
    u64 m_view_words = 1;
    bool m_applicable_views = false;  // some instance with numeric values has conditional effects
    mutable std::mutex m_mutex;
    mutable std::vector<cudaStream_t> m_streams;  // the streams the buffers were used on
};
}  // namespace mymyr::cuda
