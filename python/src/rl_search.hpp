#pragma once
// The host engine of a batch of searches as Python holds it (rl_search_bindings.cpp: its class; the XLA FFI targets of
// rl_search_jax_bindings.cpp run it too).

#include "py_table.hpp"

#include "mymyr/rl/batch_search.hpp"

#include <memory>

namespace mymyr::python
{
struct PyBatchSearch
{
    std::shared_ptr<rl::HostBatchSearch> engine;
    SuiteRef table;
};
}  // namespace mymyr::python
