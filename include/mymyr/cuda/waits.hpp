#pragma once
// The host waits of the CUDA backend: every place where this library or its bindings block the calling thread until the
// device gets somewhere. All of them go through this header, which counts them (sync_count) and, in the calling
// thread's mode, warns of a wait or refuses it before it begins (SyncMode, SyncModeScope):
//   - HostWait: one wait, announced where it is constructed, with the copies to or from pageable memory it completes;
//     wait(): the same for a stream without copies;
//   - cleanup_wait(): the waits of destructors and of error paths, counted and never refused;
//   - copy_to_host(): a download into pageable memory, which waits by itself;
//   - copy_pinned() and enqueue_upload(): the copies between host and device that do not wait;
//   - free_pinned() and free_managed(): the frees that wait for the device.
// A call names itself (CallScope) or, if it always waits, is announced as a whole (WaitScope), so that a refused call
// has done nothing. Constructors wait for their uploads (PassiveWaits: counted, never refused).
// The state is per thread. A call's worker threads take over the caller's (SyncInheritance).
// Host code only.

#include "mymyr/core/types.hpp"

#include <cuda_runtime_api.h>

#include <atomic>
#include <stdexcept>
#include <string>

namespace mymyr::cuda
{
class Event;

/// What a host wait does in this thread besides waiting.
enum class SyncMode : u8
{
    Default,  // nothing: it is counted
    Warn,     // reports it once per call (set_sync_warning), then waits
    Error,    // throws HostWaitError instead of waiting
};

/// A wait refused in SyncMode::Error: "mymyr: <call> waits for the device (<why>)". Nothing has waited; the objects of
/// the refused call remain usable, and the call can be repeated.
class HostWaitError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

namespace detail
{
/// A thread's mode, the call it is in, and its waits so far.
struct SyncState
{
    const char* call = nullptr;  // the outermost named call (a string literal)
    u64 count = 0;
    SyncMode mode = SyncMode::Default;
    bool announced = false;  // the call has been reported, or may wait: its further waits are only counted
    bool passive = false;    // in a constructor or destructor: waits are only counted
};
extern constinit thread_local SyncState sync_state;

/// Reports or refuses a wait outside SyncMode::Default.
void announce_wait(const char* why);
}  // namespace detail

/// The calling thread's mode (SyncMode::Default when a thread starts).
[[nodiscard]] inline SyncMode sync_mode() noexcept { return detail::sync_state.mode; }
inline void set_sync_mode(SyncMode mode) noexcept { detail::sync_state.mode = mode; }
/// The host waits of the calling thread so far, those of the worker threads of its calls included.
[[nodiscard]] inline u64 sync_count() noexcept { return detail::sync_state.count; }

/// How SyncMode::Warn reports a wait (default: a line on stderr). It may throw, which refuses the wait. It runs inside
/// the waiting call, whose object may be locked: it must not use that object. Process-wide.
using SyncWarning = void (*)(const std::string& message);
void set_sync_warning(SyncWarning warning) noexcept;

/// Sets the calling thread's mode for a scope.
class SyncModeScope
{
public:
    explicit SyncModeScope(SyncMode mode) noexcept : m_previous(sync_mode()) { set_sync_mode(mode); }
    ~SyncModeScope() { set_sync_mode(m_previous); }
    SyncModeScope(const SyncModeScope&) = delete;
    SyncModeScope& operator=(const SyncModeScope&) = delete;

private:
    SyncMode m_previous;
};

/// Names the call for the waits in it. The outermost scope names; `call` is a string literal.
class CallScope
{
public:
    explicit CallScope(const char* call) noexcept
        : m_outer(detail::sync_state.call == nullptr), m_announced(detail::sync_state.announced)
    {
        if (m_outer)
            detail::sync_state.call = call;
    }
    ~CallScope()
    {
        if (!m_outer)
            return;
        detail::sync_state.call = nullptr;
        detail::sync_state.announced = m_announced;
    }
    CallScope(const CallScope&) = delete;
    CallScope& operator=(const CallScope&) = delete;

private:
    bool m_outer;
    bool m_announced;
};

/// A call that waits whatever its input is: refused or reported here, before it has done anything; the waits inside
/// are counted. Place it before the first change of an object and before any lock.
class WaitScope
{
public:
    explicit WaitScope(const char* call, const char* why = nullptr)
        : m_call(call), m_announced(detail::sync_state.announced)
    {
        if (detail::sync_state.mode != SyncMode::Default)
            detail::announce_wait(why);
        detail::sync_state.announced = true;
    }
    ~WaitScope() { detail::sync_state.announced = m_announced; }
    WaitScope(const WaitScope&) = delete;
    WaitScope& operator=(const WaitScope&) = delete;

private:
    CallScope m_call;
    bool m_announced;
};

/// Counts the waits of a scope without reporting or refusing them: constructors, which wait for what they upload.
class PassiveWaits
{
public:
    PassiveWaits() noexcept : m_previous(detail::sync_state.passive) { detail::sync_state.passive = true; }
    ~PassiveWaits() { detail::sync_state.passive = m_previous; }
    PassiveWaits(const PassiveWaits&) = delete;
    PassiveWaits& operator=(const PassiveWaits&) = delete;

private:
    bool m_previous;
};

/// One wait of the host, announced by the constructor: in SyncMode::Error it throws there, before the copies that the
/// wait completes are enqueued. Then the copies (host memory that must stay in place until the wait: pageable memory,
/// whose downloads block by themselves), then stream() or event().
class HostWait
{
public:
    explicit HostWait(const char* why)
    {
        if (detail::sync_state.mode != SyncMode::Default)
            detail::announce_wait(why);
    }
    HostWait(const HostWait&) = delete;
    HostWait& operator=(const HostWait&) = delete;

    /// Enqueues a copy between host and device that the wait completes (nothing for 0 bytes).
    void copy(void* dst, const void* src, u64 bytes, cudaMemcpyKind kind, cudaStream_t s) const;
    void copy_2d(void* dst, u64 dst_pitch, const void* src, u64 src_pitch, u64 width, u64 rows, cudaMemcpyKind kind,
                 cudaStream_t s) const;
    /// Waits for the work enqueued on s.
    void stream(cudaStream_t s) const;
    /// Waits for the work the event records.
    void event(const Event& e) const;
    /// Waits in `block()`, for a thread that waits for the device.
    template<class F>
    void until(F&& block) const
    {
        ++detail::sync_state.count;
        block();
    }
};

/// Waits for the work enqueued on s.
inline void wait(cudaStream_t s, const char* why) { HostWait(why).stream(s); }

/// Copies from the device into host memory of any kind and waits until the copy has landed (nothing for 0 bytes).
void copy_to_host(void* dst, const void* src, u64 bytes, cudaStream_t s, const char* why);

/// Waits of destructors and error paths: counted, never refused; errors are dropped.
void cleanup_wait(cudaStream_t s) noexcept;
void cleanup_wait(const Event& e) noexcept;

/// Enqueues a copy between the device and page-locked host memory, which the host does not wait for (nothing for 0
/// bytes). Outside SyncMode::Default the host memory is checked: a copy of other memory is a wait.
void copy_pinned(void* dst, const void* src, u64 bytes, cudaMemcpyKind kind, cudaStream_t s);
/// Enqueues an upload whose host memory may be pageable (nothing for 0 bytes). The driver stages it, so it does not
/// wait, unless it is pageable and too large for that (over 64 KB), which is a wait. Pageable memory must hold the data
/// until the stream has passed the copy if the driver copies it late: keep it, or wait (HostWait::copy).
void enqueue_upload(void* dst, const void* src, u64 bytes, cudaStream_t s);

/// cudaFreeHost and cudaFree of managed memory: both wait for the device's work; counted, never refused.
void free_pinned(void* p) noexcept;
void free_managed(void* p) noexcept;

/// The calling thread's mode and call for the threads it starts: construct it before them; each opens a Scope first.
/// The destructor, on the thread that joined them, adds their waits to its own.
class SyncInheritance
{
public:
    SyncInheritance() noexcept : m_state(detail::sync_state) {}
    ~SyncInheritance() { detail::sync_state.count += m_count.load(std::memory_order_relaxed); }
    SyncInheritance(const SyncInheritance&) = delete;
    SyncInheritance& operator=(const SyncInheritance&) = delete;

    class Scope
    {
    public:
        explicit Scope(SyncInheritance& from) noexcept : m_from(from), m_previous(detail::sync_state)
        {
            detail::sync_state = from.m_state;
            detail::sync_state.count = 0;
        }
        ~Scope()
        {
            m_from.m_count.fetch_add(detail::sync_state.count, std::memory_order_relaxed);
            detail::sync_state = m_previous;
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        SyncInheritance& m_from;
        detail::SyncState m_previous;
    };

private:
    detail::SyncState m_state;
    std::atomic<u64> m_count{0};
};
}  // namespace mymyr::cuda
