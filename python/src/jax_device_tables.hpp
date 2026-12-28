#pragma once
// What the XLA FFI targets keep on a CUDA device and XLA's streams use: given up without a wait, and freed by a worker
// after the recorded calls, without a use of their streams (rl_row_jax_bindings.cpp, rl_search_jax_bindings.cpp).

#include "capture_scope.hpp"
#include "completed_release.hpp"
#include "deferred_release.hpp"
#include "ffi_registry.hpp"
#include "mymyr/cuda/runtime.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mymyr::python
{
/// The tables of a registration on one CUDA device, which XLA's streams read.
template<class Tables>
struct DeviceTables
{
    cuda::ContextPtr ctx;
    std::shared_ptr<Tables> tables;
    std::mutex mutex;
    std::vector<std::unique_ptr<cuda::Event>> last_uses;  // the ends of the calls outside captures
    std::atomic<bool> failed{false};

    DeviceTables() = default;
    DeviceTables(const DeviceTables&) = delete;
    DeviceTables& operator=(const DeviceTables&) = delete;

    /// The end of a call on `s`: XLA may destroy the stream before the tables go.
    void record(cudaStream_t s) noexcept
    {
        try
        {
            std::lock_guard lock(mutex);
            const cuda::detail::RelaxedCaptureScope capture_mode;
            std::erase_if(last_uses, [](const auto& e) { return e->done(); });
            auto end = std::make_unique<cuda::Event>();
            end->record(s);
            last_uses.push_back(std::move(end));
        }
        catch (...)
        {
            failed.store(true);
        }
    }

    /// The tables on their way to the worker that frees them.
    struct Retiring
    {
        cuda::ContextPtr ctx;
        std::shared_ptr<Tables> tables;

        Retiring() = default;
        Retiring(const Retiring&) = delete;
        Retiring& operator=(const Retiring&) = delete;
        void keep() noexcept { (void)new std::shared_ptr<Tables>(std::move(tables)); }
        ~Retiring()
        {
            try
            {
                cuda::detail::release_completed(ctx, tables);
            }
            catch (...)
            {
                keep();
            }
        }
    };

    /// Gives the tables up without waiting: a worker frees them after the recorded calls. (Command buffers that
    /// captured them have ended: XLA keeps an executable until its runs are complete.) On a device that has failed,
    /// or that is gone at the end of the process, their memory stays allocated.
    ~DeviceTables()
    {
        if (!tables)
            return;
        const Detached detached;
        const cuda::detail::RelaxedCaptureScope capture_mode;
        const auto retiring = std::make_shared<Retiring>();
        retiring->ctx = ctx;
        retiring->tables = std::move(tables);
        try
        {
            if (failed.load())
                throw std::runtime_error("mymyr: a call of a JAX target failed on the device");
            const cuda::DeviceGuard guard(ctx->device());
            for (const auto& end : last_uses)
                end->wait_on(ctx->stream());
            cuda::detail::release_after(ctx, retiring);
        }
        catch (...)
        {
            retiring->keep();
        }
    }
};

/// Records the end of an execute on its stream, outside captures.
template<class Tables>
struct EndOfCall
{
    DeviceTables<Tables>* device;
    cudaStream_t s;
    ~EndOfCall()
    {
        if (device)
            device->record(s);
    }
};
}  // namespace mymyr::python
