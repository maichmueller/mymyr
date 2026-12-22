// The host waits of the CUDA backend (include/mymyr/cuda/waits.hpp). The only file that calls a blocking function of
// the CUDA runtime.

#include "capture_scope.hpp"

#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/waits.hpp"

#include <cstdio>

namespace mymyr::cuda
{
namespace detail
{
constinit thread_local SyncState sync_state{};
}

namespace
{
std::atomic<SyncWarning> sync_warning{nullptr};

/// The largest upload from pageable memory that the driver stages without waiting for the stream.
constexpr u64 k_staged_bytes = u64{64} << 10;

bool page_locked(const void* p)
{
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess)
    {
        (void)cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeHost;
}
}  // namespace

void set_sync_warning(SyncWarning warning) noexcept { sync_warning.store(warning, std::memory_order_release); }

void detail::announce_wait(const char* why)
{
    SyncState& state = sync_state;
    if (state.mode == SyncMode::Default || state.announced || state.passive)
        return;
    std::string message = std::string("mymyr: ") + (state.call ? state.call : "a call") + " waits for the device";
    if (why)
        message += std::string(" (") + why + ")";
    if (state.mode == SyncMode::Error)
        throw HostWaitError(message);
    // one report per named call; the calls of the report itself are none of its own
    const SyncState before = state;
    state.mode = SyncMode::Default;
    struct Restore
    {
        const SyncState& before;
        ~Restore() { sync_state.mode = before.mode; }
    } restore{before};
    if (const SyncWarning report = sync_warning.load(std::memory_order_acquire))
        report(message);
    else
        std::fprintf(stderr, "%s\n", message.c_str());
    state.announced = state.call != nullptr;
}

void HostWait::copy(void* dst, const void* src, u64 bytes, cudaMemcpyKind kind, cudaStream_t s) const
{
    if (bytes)
        check(cudaMemcpyAsync(dst, src, bytes, kind, s), "cudaMemcpyAsync");
}

void HostWait::copy_2d(void* dst, u64 dst_pitch, const void* src, u64 src_pitch, u64 width, u64 rows,
                       cudaMemcpyKind kind, cudaStream_t s) const
{
    if (width && rows)
        check(cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, rows, kind, s), "cudaMemcpy2DAsync");
}

void HostWait::stream(cudaStream_t s) const
{
    ++detail::sync_state.count;
    check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
}

void HostWait::event(const Event& e) const
{
    ++detail::sync_state.count;
    check(cudaEventSynchronize(e.get()), "cudaEventSynchronize");
}

void copy_to_host(void* dst, const void* src, u64 bytes, cudaStream_t s, const char* why)
{
    if (bytes == 0)
        return;
    const HostWait wait(why);
    wait.copy(dst, src, bytes, cudaMemcpyDeviceToHost, s);
    wait.stream(s);
}

void cleanup_wait(cudaStream_t s) noexcept
{
    ++detail::sync_state.count;
    if (cudaStreamSynchronize(s) != cudaSuccess)
        (void)cudaGetLastError();
}

void cleanup_wait(const Event& e) noexcept
{
    ++detail::sync_state.count;
    if (cudaEventSynchronize(e.get()) != cudaSuccess)
        (void)cudaGetLastError();
}

void copy_pinned(void* dst, const void* src, u64 bytes, cudaMemcpyKind kind, cudaStream_t s)
{
    if (bytes == 0)
        return;
    if (sync_mode() != SyncMode::Default && !page_locked(kind == cudaMemcpyHostToDevice ? src : dst))
    {
        detail::announce_wait("a copy of host memory that is not page-locked");
        ++detail::sync_state.count;
    }
    check(cudaMemcpyAsync(dst, src, bytes, kind, s), "cudaMemcpyAsync");
}

void enqueue_upload(void* dst, const void* src, u64 bytes, cudaStream_t s)
{
    if (bytes == 0)
        return;
    if (bytes > k_staged_bytes && !page_locked(src))
    {
        detail::announce_wait("a large upload from pageable memory");
        ++detail::sync_state.count;
    }
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s), "cudaMemcpyAsync");
}

void free_pinned(void* p) noexcept
{
    if (!p)
        return;
    detail::RelaxedCaptureScope capture_mode;
    ++detail::sync_state.count;
    (void)cudaFreeHost(p);
}

void free_managed(void* p) noexcept
{
    if (!p)
        return;
    detail::RelaxedCaptureScope capture_mode;
    ++detail::sync_state.count;
    (void)cudaFree(p);
}
}  // namespace mymyr::cuda
