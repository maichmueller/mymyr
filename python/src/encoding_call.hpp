#pragma once

// The device side of a call variant (mymyr/encoding/call.hpp) for the torch operator and the XLA FFI target: the
// prepared shape of a bound call and the operands a prepared encode takes.

#include "mymyr/cuda/encoding.hpp"
#include "mymyr/encoding/call.hpp"

#include <span>
#include <vector>

namespace mymyr::python
{
/// The prepared shape of `signature` bound for `shape` (`extents` its resolved symbols): every passed operand at its
/// logical index with its logical extents, the graphs of the states, zero past the batch.
inline cuda::PreparedShape prepared_shape(const encoding::CallSignature& signature, const encoding::CallExtents& extents,
                                          const encoding::CallShape& shape)
{
    cuda::PreparedShape out;
    out.graphs = extents.graphs();
    out.operands.resize(signature.logical.operands.size());
    for (usize i = 0; i < signature.passed.size(); ++i)
        if (signature.passed[i] != ~u32{0})
            out.operands[signature.passed[i]] = {true, extents.logical(i)};
    out.capacities = shape.capacities;
    out.capacities.graphs = out.graphs;
    out.collections = shape.collections;
    out.zero_unused = true;
    return out;
}

/// The operands of a prepared encode (one per logical operand, null when absent) from the passed operands
/// (CallSignature::operands order); the live rows, when passed, go to `live`.
inline std::vector<const void*> logical_operands(const encoding::CallSignature& signature,
                                                 std::span<const void* const> passed, const u64*& live)
{
    std::vector<const void*> all(signature.logical.operands.size(), nullptr);
    live = nullptr;
    for (usize i = 0; i < signature.passed.size(); ++i)
        if (signature.passed[i] == ~u32{0})
            live = static_cast<const u64*>(passed[i]);
        else
            all[signature.passed[i]] = passed[i];
    return all;
}
}  // namespace mymyr::python
