#pragma once
// The heuristics of state rows on the device: rl::RowHeuristic (rl/row_heuristic.hpp) over rows in device memory, with
// the same values and status bit for bit. The conditions under which the host function throws are
// bits of the row's status instead (rl/row_status.hpp), and the row gets NaN.
//
//   cuda::RowHeuristics on_device(ctx, host);                        // uploads the groundings, waits for the upload
//   const u64 bytes = on_device.scratch_bytes(rows, /*goals=*/false);
//   on_device.run(batch, nullptr, value, status, scratch, bytes, stream);
//
// Instances differ by orders of magnitude, so each gets the launch that suits it (cost variant, a warp or a block per
// row, shared or global scratch), and instances with the same launch form a class. A call sorts its valid rows into the
// classes on the device, and the groups of each class's launch take rows from the class's list until it is empty.
//
// Destination-passing: the rows, the outputs and the scratch are device memory the caller owns; a call runs on one
// stream, synchronizes nothing and allocates nothing, and the operations it enqueues depend on the table, the kind, the
// number of rows and whether goals are given, never on values: it can be captured into CUDA graphs and replayed. The
// object is immutable after construction, so any number of threads may call it at once on their own streams, each with
// its own scratch. A stream that a call ran on must live as long as the object.

#include "mymyr/cuda/heuristics.hpp"
#include "mymyr/cuda/row_goals.hpp"
#include "mymyr/cuda/state_space.hpp"
#include "mymyr/rl/row_heuristic.hpp"

#include <memory>

namespace mymyr::cuda
{
/// A device state space as the distances of one instance of rl::RowHeuristic::perfect (null for a null space): calls
/// on its device copy its rows and distances there on the device; calls on host rows read a host copy of the space,
/// downloaded once.
[[nodiscard]] rl::DistanceSpacePtr distance_space(DeviceStateSpacePtr space);

class RowHeuristics
{
public:
    /// A launch form in place of the one that each grounding would get: for tests and measurements; no value depends
    /// on it. `block`: a block per row instead of a warp. `global`: global scratch (and a block per row).
    struct Force
    {
        HeuristicVariant variant = HeuristicVariant::Auto;
        bool block = false;
        bool global = false;
    };

    /// Uploads the groundings of `h` and settles the launch classes (the perfect heuristic: builds the hash tables over
    /// the rows of the state spaces, on the device; device spaces are not copied through the host); waits for the
    /// upload. Throws std::invalid_argument for an instance whose scratch for one row exceeds h's max_scratch_bytes (the message names
    /// it).
    RowHeuristics(ContextPtr ctx, std::shared_ptr<const rl::RowHeuristic> h, const Force& force);
    RowHeuristics(ContextPtr ctx, std::shared_ptr<const rl::RowHeuristic> h);
    ~RowHeuristics();
    RowHeuristics(const RowHeuristics&) = delete;
    RowHeuristics& operator=(const RowHeuristics&) = delete;

    [[nodiscard]] const ContextPtr& context() const noexcept;
    [[nodiscard]] u64 device_bytes() const noexcept;
    [[nodiscard]] u32 launch_classes() const noexcept;

    /// The scratch in bytes that lets a call over `rows` rows (with goals given as masks: `goals`) use every block its
    /// classes are planned for; 0 for no rows.
    [[nodiscard]] u64 scratch_bytes(u64 rows, bool goals) const;

    /// The values and status of the rows of `b` into value[0, rows) and status[0, rows) (rl::RowHeuristic::evaluate
    /// with Invalid::Mark), under the instances' goals or the masks `goals`. `scratch` (aligned to 16 bytes) is not
    /// read before it is written. No wait, no allocation, capturable. Classes with global scratch take as many of their
    /// planned blocks as `scratch_bytes` has room for; std::invalid_argument if one block does not fit.
    void run(const RowGoals::Batch& b, const RowGoals::Masks* goals, f32* value, u8* status, void* scratch,
             u64 scratch_bytes, cudaStream_t s) const;

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};

/// RowHeuristics::scratch_bytes of a heuristic on `device`, from its groundings and the kernels' occupancy. Uploads
/// nothing.
[[nodiscard]] u64 row_heuristic_scratch(const rl::RowHeuristic& h, int device, u64 rows, bool goals);
}  // namespace mymyr::cuda
