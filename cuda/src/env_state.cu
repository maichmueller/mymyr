// The device kernels over an environment's state (include/mymyr/cuda/env_kernels.hpp): the distribution that it draws
// its instances from (the table of weights, rl::instance_thresholds of rl/sampling.hpp bit for bit) and the rows that
// continue from saved ones (rl::restore_rows).

#include "kernel_library.hpp"
#include "mymyr/cuda/env_kernels.hpp"
#include "mymyr/rl/sampling.hpp"

#include <algorithm>

#include <cub/device/device_scan.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace mymyr::cuda::envk
{
namespace
{
constexpr unsigned k_block = 256;
/// Added to the E of a weight (rl::weight_top: at least -1073), so that 0 stands for no weight above 0.
constexpr i32 k_top_bias = 2048;

unsigned grid_for(u64 n)
{
    return static_cast<unsigned>(std::clamp<u64>((n + k_block - 1) / k_block, 1, 65535u * 64u));
}

/// What the first launch finds over the weights: the largest E (biased; 0: none), and whether one is invalid.
struct WeightScale
{
    u32 top;
    u32 invalid;
};

__device__ __forceinline__ bool weight_at(const void* weights, bool f64, u64 i, u64& mantissa, i32& exponent)
{
    const u64 bits = f64 ? static_cast<const u64*>(weights)[i] : u64{static_cast<const u32*>(weights)[i]};
    return rl::weight_parts(bits, f64, mantissa, exponent);
}

__global__ void k_weight_scale(const void* weights, bool f64, u32 n, WeightScale* scale)
{
    u32 top = 0, invalid = 0;
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < n; i += u64{gridDim.x} * blockDim.x)
    {
        u64 mantissa = 0;
        i32 exponent = 0;
        if (!weight_at(weights, f64, i, mantissa, exponent))
            invalid = 1;
        else if (mantissa)
        {
            const u32 t = static_cast<u32>(rl::weight_top(mantissa, exponent) + k_top_bias);
            top = t > top ? t : top;
        }
    }
    if (top)
        atomicMax(&scale->top, top);
    if (invalid)
        atomicOr(&scale->invalid, 1u);
}

/// The units q_i of the weights (0 for an invalid one).
struct Units
{
    const void* weights;
    const WeightScale* scale;
    bool f64;
    __device__ u64 operator()(u64 i) const
    {
        u64 mantissa = 0;
        i32 exponent = 0;
        if (!weight_at(weights, f64, i, mantissa, exponent))
            return 0;
        return rl::weight_units(mantissa, exponent, static_cast<i32>(scale->top) - k_top_bias);
    }
};
using UnitsIt = thrust::transform_iterator<Units, thrust::counting_iterator<u64>, u64, u64>;

__global__ void k_thresholds(const u64* sums, const WeightScale* scale, u32 n, u32* thresholds, u32* error)
{
    const u64 total = sums[n - 1];
    if (scale->invalid || total == 0)
    {
        if (blockIdx.x == 0 && threadIdx.x == 0)
            atomicOr(error, 32u);
        return;
    }
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < n; i += u64{gridDim.x} * blockDim.x)
        thresholds[i] = rl::threshold(sums[i], total);
}

/// The parts of the scratch: the scale, the sums [n], the scan's own.
constexpr u64 k_align = 256;
u64 sums_end(u32 n) { return (k_align + u64{n} * sizeof(u64) + k_align - 1) / k_align * k_align; }

u64 scan_bytes(u32 n)
{
    size_t bytes = 0;
    const UnitsIt in(thrust::counting_iterator<u64>(0), Units{nullptr, nullptr, false});
    detail::require(cub::DeviceScan::InclusiveSum(nullptr, bytes, in, static_cast<u64*>(nullptr), n),
                    "cub::DeviceScan::InclusiveSum (instance weights)");
    return std::max<u64>(bytes, 1);
}

/// The columns of a launch_restore_narrow, by value.
struct NarrowColumns
{
    rl::RestoreColumn at[k_restore_columns];
};

/// The row that row i continues from, -1: it stays as it is.
__device__ __forceinline__ i64 source_row(const Restore& p, u64 i)
{
    if (p.mask && !p.mask[i])
        return -1;
    const i64 r = p.index ? p.index[i] : static_cast<i64>(i);
    return static_cast<u64>(r) < p.source_rows ? r : -1;
}

template<class T>
__device__ __forceinline__ void copy_entry(const rl::RestoreColumn& c, u64 dst, u64 src)
{
    static_cast<T*>(c.dst)[dst] = static_cast<const T*>(c.src)[src];
}

__global__ void k_restore_narrow(NarrowColumns columns, u32 n, Restore p)
{
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < p.rows; i += u64{gridDim.x} * blockDim.x)
    {
        const i64 r = source_row(p, i);
        if (r < 0)
        {
            if (!p.mask || p.mask[i])
                atomicOr(p.error, 64u);
            continue;
        }
        for (u32 k = 0; k < n; ++k)
        {
            const rl::RestoreColumn& c = columns.at[k];
            if (c.bytes == 8)
                copy_entry<u64>(c, i, static_cast<u64>(r));
            else if (c.bytes == 4)
                copy_entry<u32>(c, i, static_cast<u64>(r));
            else
                copy_entry<u8>(c, i, static_cast<u64>(r));
        }
    }
}

/// One entry of `units` Ts per row, a thread per T.
template<class T>
__global__ void k_restore_wide(T* dst, const T* src, u64 units, Restore p)
{
    const u64 total = p.rows * units;
    for (u64 at = u64{blockIdx.x} * blockDim.x + threadIdx.x; at < total; at += u64{gridDim.x} * blockDim.x)
    {
        const u64 i = at / units;
        const i64 r = source_row(p, i);
        if (r >= 0)
            dst[at] = src[static_cast<u64>(r) * units + (at - i * units)];
    }
}

template<class T>
cudaError_t launch_wide(const rl::RestoreColumn& c, const Restore& p, cudaStream_t s)
{
    const u64 units = c.bytes / sizeof(T);
    k_restore_wide<T><<<grid_for(p.rows * units), k_block, 0, s>>>(static_cast<T*>(c.dst), static_cast<const T*>(c.src),
                                                                   units, p);
    return cudaGetLastError();
}
}  // namespace

cudaError_t launch_restore_narrow(const rl::RestoreColumn* columns, u32 n, const Restore& p, cudaStream_t s)
{
    if (p.rows == 0)
        return cudaSuccess;
    if (n > k_restore_columns || !p.error)
        return cudaErrorInvalidValue;
    NarrowColumns c{};
    for (u32 k = 0; k < n; ++k)
    {
        if (columns[k].bytes != 1 && columns[k].bytes != 4 && columns[k].bytes != 8)
            return cudaErrorInvalidValue;
        c.at[k] = columns[k];
    }
    k_restore_narrow<<<grid_for(p.rows), k_block, 0, s>>>(c, n, p);
    return cudaGetLastError();
}

cudaError_t launch_restore_wide(const rl::RestoreColumn& c, const Restore& p, cudaStream_t s)
{
    if (p.rows == 0 || c.bytes == 0)
        return cudaSuccess;
    const u64 alignment = reinterpret_cast<u64>(c.dst) | reinterpret_cast<u64>(c.src) | c.bytes;
    if (alignment % sizeof(u64) == 0)
        return launch_wide<u64>(c, p, s);
    return alignment % sizeof(u32) == 0 ? launch_wide<u32>(c, p, s) : launch_wide<u8>(c, p, s);
}


cudaError_t launch_instance_thresholds(const void* weights, bool f64, u32 n, u32* thresholds, void* scratch,
                                       u64 scratch_bytes, u32* error, cudaStream_t s)
{
    return detail::kernel_launch([&]() -> cudaError_t
    {
        if (n == 0)
            return cudaSuccess;
        if (!weights || !thresholds || !scratch || !error || scratch_bytes <= sums_end(n))
            return cudaErrorInvalidValue;
        auto* bytes = static_cast<unsigned char*>(scratch);
        auto* scale = reinterpret_cast<WeightScale*>(bytes);
        auto* sums = reinterpret_cast<u64*>(bytes + k_align);
        if (const cudaError_t e = cudaMemsetAsync(scale, 0, sizeof(WeightScale), s); e != cudaSuccess)
            return e;
        k_weight_scale<<<grid_for(n), k_block, 0, s>>>(weights, f64, n, scale);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
            return e;
        const UnitsIt in(thrust::counting_iterator<u64>(0), Units{weights, scale, f64});
        size_t temp = scratch_bytes - sums_end(n);
        const cudaError_t e = cub::DeviceScan::InclusiveSum(bytes + sums_end(n), temp, in, sums, n, s);
        if (e != cudaSuccess)
            return e;
        k_thresholds<<<grid_for(n), k_block, 0, s>>>(sums, scale, n, thresholds, error);
        return cudaGetLastError();
    });
}
}  // namespace mymyr::cuda::envk

namespace mymyr::cuda::detail
{
KernelBytes query_instance_thresholds_scratch(u32 n) noexcept
{
    return kernel_bytes([&] { return n ? envk::sums_end(n) + envk::scan_bytes(n) : 0; });
}
}  // namespace mymyr::cuda::detail
