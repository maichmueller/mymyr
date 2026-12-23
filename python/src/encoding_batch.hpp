#pragma once
// What other binding files read from the objects of mymyr.encoding (implemented in encoding_bindings.cpp).

#include "arrays.hpp"

#include "mymyr/encoding/schema.hpp"
#include "mymyr/rl/task_arrays.hpp"

#include <nanobind/nanobind.h>

#include <memory>

namespace mymyr::python
{
/// The arrays of a FlatBatch and how it exports them.
struct HostBatch
{
    std::shared_ptr<const rl::ArrayBundle> arrays;
    std::shared_ptr<const encoding::EncodingSchema> schema;
    Framework framework = Framework::Numpy;
    bool overflowed = false;  // encoded with capacities it exceeds: every array is zero
};

/// The batch that a FlatBatch object holds, or one without arrays for any other object.
[[nodiscard]] HostBatch host_batch_of(nb::handle obj);
/// The schema that an EncodingSchema object holds, or none for any other object.
[[nodiscard]] std::shared_ptr<const encoding::EncodingSchema> schema_of(nb::handle obj);
}  // namespace mymyr::python
