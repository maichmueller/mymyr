#pragma once
// Freeing a search's large structures off the caller's thread.
//
// Returning the pages of a large search tree or state store to the system (and, past a memory limit, its swap slots)
// takes seconds per tens of GB, after the search has already stopped: a cancelled or timed-out search would hold its
// caller that long. dispose() hands such structures to a detached thread and returns at once. At most one background
// free runs per process: a dispose() that finds one in flight frees its structures on the caller's thread before it
// returns, so back-to-back searches never stack the memory of several finished searches on top of a running one.
//
// The memory resource the arenas allocate through (host_memory()) is never destroyed, so a free may still run while
// the process exits.

#include "mymyr/core/types.hpp"

#include <atomic>
#include <concepts>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>

namespace mymyr::detail
{
/// Structures of at least this many bytes together are freed off the caller's thread by dispose().
inline constexpr u64 k_background_free_bytes = u64{256} << 20;

/// The one background free a process runs at a time.
class BackgroundFree
{
public:
    /// Claims the slot; false while another background free holds it.
    [[nodiscard]] static bool try_begin() noexcept
    {
        bool expected = false;
        return flag().compare_exchange_strong(expected, true, std::memory_order_acq_rel);
    }
    /// Releases the slot.
    static void end() noexcept { flag().store(false, std::memory_order_release); }
    /// Whether a background free is running.
    [[nodiscard]] static bool busy() noexcept { return flag().load(std::memory_order_acquire); }

private:
    static std::atomic<bool>& flag() noexcept
    {
        static std::atomic<bool> f{false};
        return f;
    }
};

/// The bytes a structure holds: its bytes() if it has one, a vector's capacity otherwise.
template<class T>
[[nodiscard]] u64 bytes_of(const T& x) noexcept
{
    if constexpr (requires { { x.bytes() } -> std::convertible_to<u64>; })
        return x.bytes();
    else
        return u64{x.capacity()} * sizeof(typename T::value_type);
}

/// Drops `objects` (moved from), which hold `bytes` bytes together. Below k_background_free_bytes they stay with the
/// caller, untouched, and are freed when they go out of scope. Otherwise they move into one bundle that a detached
/// thread frees, or, while another background free runs (or no thread could be started), that is freed here before
/// dispose() returns; either way nothing is left with the caller. Returns whether the bundle went to a background
/// thread.
template<class... T>
bool dispose(u64 bytes, T&&... objects) noexcept
{
    static_assert((std::is_rvalue_reference_v<T&&> && ...), "dispose() takes its objects by std::move");
    static_assert((std::is_nothrow_move_constructible_v<std::remove_cvref_t<T>> && ...));
    using Bundle = std::tuple<std::remove_cvref_t<T>...>;
    if (bytes < k_background_free_bytes)
        return false;
    if (BackgroundFree::try_begin())
    {
        Bundle* owned = nullptr;
        try
        {
            owned = new Bundle(std::move(objects)...);
            std::thread(
                [owned]
                {
                    delete owned;
                    BackgroundFree::end();
                })
                .detach();
            return true;
        }
        catch (...)
        {
            if (owned)
                delete owned;  // the objects moved in: freed here
            else
                Bundle dropped(std::move(objects)...);
            BackgroundFree::end();
            return false;
        }
    }
    Bundle dropped(std::move(objects)...);  // freed here, as this scope ends
    return false;
}

/// Disposes of the objects it refers to when it goes out of scope, however the scope ends: declared after them, it
/// runs first, and the emptied objects then destroy at no cost. The threshold applies to the bytes they hold then
/// (bytes_of each).
template<class... T>
class DisposeOnExit
{
public:
    explicit DisposeOnExit(T&... objects) noexcept : m_objects(objects...) {}
    ~DisposeOnExit()
    {
        std::apply([](T&... x) { (void) dispose((bytes_of(x) + ...), std::move(x)...); }, m_objects);
    }
    DisposeOnExit(const DisposeOnExit&) = delete;
    DisposeOnExit& operator=(const DisposeOnExit&) = delete;

private:
    std::tuple<T&...> m_objects;
};
template<class... T>
DisposeOnExit(T&...) -> DisposeOnExit<T...>;
}  // namespace mymyr::detail
