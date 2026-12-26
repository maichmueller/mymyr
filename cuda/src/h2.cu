// h² over triangular proposition-pair tables. A block evaluates one state with Jacobi sweeps; the two cost tables
// live in global scratch, and blocks reuse their slices while walking the batch.

#include "h2_group.cuh"

namespace mymyr::cuda::hk
{
namespace
{
__global__ void k_evaluate_h2(Relaxed r, Rows rows, u64 group_bytes, void* scratch, Out out)
{
    __shared__ H2State st;
    void* const own = static_cast<unsigned char*>(scratch) + u64{blockIdx.x} * group_bytes;
    const u64 n = rows.count && *rows.count < rows.n ? *rows.count : rows.n;
    for (u64 state = blockIdx.x; state < n; state += gridDim.x)
    {
        u8 status = k_ok;
        const u32 h = h2_one(r, rows.data + state * rows.stride, rows.words, own, st, &status);
        if (threadIdx.x == 0)
        {
            out.h[state] = h;
            if (out.status)
                out.status[state] = status;
            if (status != k_ok)
                atomicAdd(out.counters + (status == k_invalid ? 1 : 0), 1u);
        }
        __syncthreads();
    }
}
}  // namespace

cudaError_t launch_h2(const Relaxed& r, Rows rows, Launch l, Out out, cudaStream_t s)
{
    if (rows.n == 0)
        return cudaSuccess;
    if (!l.scratch || !out.h || !out.counters || !l.blocks || l.warp || l.shared || l.threads == 0 ||
        l.threads % 32 != 0 || l.threads > 1024)
        return cudaErrorInvalidValue;
    k_evaluate_h2<<<l.blocks, l.threads, 0, s>>>(r, rows, l.group_bytes, l.scratch, out);
    return cudaGetLastError();
}

cudaError_t occupancy_h2(const Launch& l, int* blocks_per_sm)
{
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_sm, k_evaluate_h2, static_cast<int>(l.threads), 0);
}
}  // namespace mymyr::cuda::hk
