// The library of the device code (libmymyr_cuda_kernels), which has its own instance of the CUDA runtime next to the
// host code's: the compatibility rule of its GPU code and the refusal of a device without any, launches from several
// threads into their contexts' streams, and the error of a failed launch.

#include "mymyr/cuda/arena.hpp"
#include "mymyr/cuda/kernels.hpp"
#include "mymyr/cuda/runtime.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace mymyr;
namespace k = mymyr::cuda::kernels;

namespace
{
constexpr u64 k_items = 100'000;

/// Fills `buffer` with value, value + 1, ... on `s` through the kernel library and reads it back with the host code's
/// runtime; the number of items that differ.
u64 iota_differences(cuda::DeviceBuffer& buffer, u64 value, cudaStream_t s)
{
    cuda::check(k::launch_delayed_iota(static_cast<u64*>(buffer.data()), k_items, value, 0, s), "launch_delayed_iota");
    buffer.record_stream(s);
    std::vector<u64> host(k_items);
    cuda::check(cudaMemcpyAsync(host.data(), buffer.data(), k_items * sizeof(u64), cudaMemcpyDeviceToHost, s), "D2H");
    cuda::check(cudaStreamSynchronize(s), "sync");
    u64 differences = 0;
    for (u64 i = 0; i < k_items; ++i)
        differences += host[i] != value + i;
    return differences;
}
}  // namespace

TEST(CudaGpuCode, RunsOnItsMajorVersionFromItsArchitectureOn)
{
    constexpr auto all = "CUDA 13.4.92, sm_80 sm_90 sm_100 sm_120";
    for (const int cc : {80, 86, 89, 90, 100, 103, 120, 121})
        EXPECT_TRUE(cuda::gpu_code_runs_on(all, cc)) << cc;
    for (const int cc : {70, 75, 110, 130})
        EXPECT_FALSE(cuda::gpu_code_runs_on(all, cc)) << cc;
    EXPECT_FALSE(cuda::gpu_code_runs_on("CUDA 13.4.92, sm_89", 80));
    EXPECT_FALSE(cuda::gpu_code_runs_on("CUDA 13.4.92, sm_89", 86));
    EXPECT_TRUE(cuda::gpu_code_runs_on("CUDA 13.4.92, sm_86", 89));
    EXPECT_FALSE(cuda::gpu_code_runs_on("CUDA 13.4.92, sm_89", 90));
    // PTX is compiled by the driver for every later capability
    EXPECT_TRUE(cuda::gpu_code_runs_on("CUDA 13.4.92, sm_80 compute_80", 120));
    EXPECT_TRUE(cuda::gpu_code_runs_on("CUDA 13.4.92, compute_90", 100));
    EXPECT_FALSE(cuda::gpu_code_runs_on("CUDA 13.4.92, compute_90", 89));
    // architecture-specific and family targets
    EXPECT_TRUE(cuda::gpu_code_runs_on("CUDA 13.4.92, sm_90a", 90));
    EXPECT_FALSE(cuda::gpu_code_runs_on("CUDA 13.4.92, sm_90a", 95));
    EXPECT_TRUE(cuda::gpu_code_runs_on("CUDA 13.4.92, sm_100f", 103));
    EXPECT_FALSE(cuda::gpu_code_runs_on("CUDA 13.4.92, sm_100f", 120));
    EXPECT_TRUE(cuda::gpu_code_runs_on("CUDA 13.4.92, unknown architectures", 75));
}

TEST(CudaGpuCode, ADeviceWithoutMatchingCodeIsRefusedByName)
{
    constexpr auto build = "CUDA 13.4.92, sm_90 sm_100";
    EXPECT_NO_THROW(cuda::require_gpu_code(build, 90, 0, "an H100"));
    try
    {
        cuda::require_gpu_code(build, 89, 1, "NVIDIA L4");
        FAIL() << "no error for a device without matching code";
    }
    catch (const cuda::CudaError& e)
    {
        EXPECT_EQ(e.code(), cudaErrorNoKernelImageForDevice);
        const std::string what = e.what();
        for (const char* part : {"mymyr: ", "device 1", "NVIDIA L4", "8.9", "sm_90 sm_100", "CMAKE_CUDA_ARCHITECTURES"})
            EXPECT_NE(what.find(part), std::string::npos) << part << " in " << what;
    }
}

TEST(CudaKernelLibrary, ThreadsLaunchIntoTheStreamsOfTheirContexts)
{
    if (cuda::device_count() == 0)
        GTEST_SKIP() << "no CUDA device";
    // each thread makes its context (the host code's runtime) and launches (the kernel library's): the first use of
    // either on a thread, in either order
    constexpr u32 threads = 8;
    std::atomic<u64> differences{0};
    std::vector<std::thread> workers;
    for (u32 t = 0; t < threads; ++t)
        workers.emplace_back(
            [&, t]
            {
                cuda::ContextOptions options;
                options.max_bytes = u64{64} << 20;
                const auto context = cuda::DeviceContext::create(0, options);
                cuda::Stream stream;
                cuda::DeviceBuffer buffer(context, k_items * sizeof(u64));
                context->synchronize();  // the allocation is ordered on the context's stream, its use on another
                for (u64 round = 0; round < 20; ++round)
                    differences += iota_differences(buffer, (u64{t} << 40) + round, stream);
                buffer.reset();
                context->synchronize();
            });
    for (std::thread& w : workers)
        w.join();
    EXPECT_EQ(differences.load(), 0u);
}

TEST(CudaKernelLibrary, AFailedLaunchReportsItsErrorOnce)
{
    if (cuda::device_count() == 0)
        GTEST_SKIP() << "no CUDA device";
    if (const char* injection = std::getenv("CUDA_INJECTION64_PATH"); injection && *injection)
        GTEST_SKIP() << "an injection tool reports the provoked errors";
    const auto context = cuda::DeviceContext::create(0);
    cuda::DeviceBuffer buffer(context, k_items * sizeof(u64));
    u64* const data = static_cast<u64*>(buffer.data());
    cuda::Stream stream;
    context->synchronize();
    // a capture that a synchronization has invalidated: every further launch on the stream fails
    cuda::check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    EXPECT_NE(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(k::launch_delayed_iota(data, k_items, 1, 0, stream), cudaErrorStreamCaptureInvalidated);
    cudaGraph_t graph = nullptr;
    EXPECT_NE(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    EXPECT_EQ(graph, nullptr);
    cuda::discard_last_error();
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    // neither runtime keeps the failure: the next launch succeeds
    EXPECT_EQ(iota_differences(buffer, 7, stream), 0u);
    buffer.reset();  // before the stream it was used on goes
    context->synchronize();
}
