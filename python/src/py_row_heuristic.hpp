#pragma once
// mymyr.rl.RowHeuristic's native object (rl_row_bindings.cpp), which the FFI targets of rl_row_jax_bindings.cpp register.

#include "mymyr/rl/row_heuristic.hpp"

#include <nanobind/nanobind.h>

#include <memory>

namespace mymyr::python
{
struct PyRowHeuristic
{
    std::shared_ptr<const rl::RowHeuristic> h;
    nanobind::object pool;   // the ThreadPool that the object's calls run on, alive as long as it is
    nanobind::object table;  // the table or suite that it values the rows of
};

/// The heuristic of a PyRowHeuristic; TypeError for another object.
[[nodiscard]] inline std::shared_ptr<const rl::RowHeuristic> row_heuristic_of(nanobind::handle obj)
{
    if (!nanobind::isinstance<PyRowHeuristic>(obj))
        throw nanobind::type_error("mymyr: expected a mymyr._core._rl_rows.RowHeuristic");
    return nanobind::cast<const PyRowHeuristic&>(obj).h;
}
}  // namespace mymyr::python
