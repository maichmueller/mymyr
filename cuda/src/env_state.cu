// The device kernels of the distribution that an environment draws its instances from
// (include/mymyr/cuda/env_kernels.hpp): the table of weights, rl::instance_thresholds (rl/sampling.hpp) bit for bit.

#include "mymyr/cuda/env_kernels.hpp"
#include "mymyr/rl/sampling.hpp"

#include <algorithm>

#include <cub/device/device_scan.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace mymyr::cuda
{
void check(cudaError_t error, const char* what);
}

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
    check(cub::DeviceScan::InclusiveSum(nullptr, bytes, in, static_cast<u64*>(nullptr), n),
          "cub::DeviceScan::InclusiveSum (instance weights)");
    return std::max<u64>(bytes, 1);
}
}  // namespace

u64 instance_thresholds_scratch(u32 n) { return n ? sums_end(n) + scan_bytes(n) : 0; }

cudaError_t launch_instance_thresholds(const void* weights, bool f64, u32 n, u32* thresholds, void* scratch,
                                       u64 scratch_bytes, u32* error, cudaStream_t s)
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
}
}  // namespace mymyr::cuda::envk
