#pragma once
// mymyr.rl.RowHeuristic's native object (rl_row_bindings.cpp), which the FFI targets of rl_row_jax_bindings.cpp register.

#include "mymyr/rl/row_heuristic.hpp"

#include <nanobind/nanobind.h>

#include <map>
#include <memory>
#include <mutex>

namespace mymyr::python
{
/// What a RowHeuristic has on CUDA devices (cuda_bindings.cpp): one cuda::RowHeuristics per device, made by the first
/// call there.
struct RowHeuristicDevices
{
    std::mutex mutex;
    std::map<int, std::shared_ptr<const void>> objects;  // cuda::RowHeuristics
    unsigned long long device_bytes = 0;
    unsigned launch_classes = 0;  // of the object made last
};

/// The distances of a mymyr.cuda.DeviceStateSpace (null for another object). The CUDA bindings install it (null in CPU
/// builds); RowHeuristic.perfect takes device spaces through it (rl_row_bindings.cpp).
using DeviceSpaceHook = rl::DistanceSpacePtr (*)(nanobind::handle obj);
void set_device_space_hook(DeviceSpaceHook hook) noexcept;

struct PyRowHeuristic
{
    std::shared_ptr<const rl::RowHeuristic> h;
    nanobind::object pool;   // the ThreadPool that the object's calls run on, alive as long as it is
    nanobind::object table;  // the table or suite that it values the rows of
    std::shared_ptr<RowHeuristicDevices> devices = std::make_shared<RowHeuristicDevices>();
};

/// The PyRowHeuristic of an object; TypeError for another one.
[[nodiscard]] inline const PyRowHeuristic& row_heuristic_object(nanobind::handle obj)
{
    if (!nanobind::isinstance<PyRowHeuristic>(obj))
        throw nanobind::type_error("mymyr: expected a mymyr._core._rl_rows.RowHeuristic");
    return nanobind::cast<const PyRowHeuristic&>(obj);
}

/// The heuristic of a PyRowHeuristic; TypeError for another object.
[[nodiscard]] inline std::shared_ptr<const rl::RowHeuristic> row_heuristic_of(nanobind::handle obj)
{
    return row_heuristic_object(obj).h;
}
}  // namespace mymyr::python
