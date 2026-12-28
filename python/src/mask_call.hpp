#pragma once
// An action-mask call over device rows, run by cuda_bindings.cpp for the functions of mymyr.rl, the torch custom ops
// and the XLA FFI targets of mymyr.rl.jax (CUDA builds only).

#include "device_hooks.hpp"

#include "mymyr/cuda/masks.hpp"

#include <string>

namespace mymyr::python
{
/// An action-mask call over device rows: the arguments of DeviceMasks plus the numeric words the host functions read.
struct MaskCall
{
    MaskKind kind = MaskKind::Schemas;
    cuda::DeviceMasks::Batch b;
    u32 numeric_words = 0;
    cuda::DeviceMasks::Schemas schema;
    const i32* labels = nullptr;  // the prefix (objects) or the binding (applicable), [rows, width]
    u32 width = 0;
    u32 depth = 0;
    u32 num_objects = 0;
    u8* out = nullptr;
    u64* views = nullptr;  // [rows, view_words] on the device: schemas, objects, and applicable where DeviceMasks takes it
    u32* status = nullptr;

    [[nodiscard]] u64 columns(const rl::TaskSuite& suite) const
    {
        return kind == MaskKind::Schemas ? suite.max_schemas() : kind == MaskKind::Objects ? num_objects : 1;
    }
};

/// Runs a mask call on stream s: on the device masks dm, whose errors are bits of *m.status and which wait for nothing,
/// or without them (`why` they do not run the suite) with the host functions, which wait for s, raise their errors and
/// are refused while s is capturing.
void run_mask_call(const rl::TaskSuite& suite, const cuda::DeviceMasks* dm, const std::string& why, const MaskCall& m,
                   cudaStream_t s);
}  // namespace mymyr::python
