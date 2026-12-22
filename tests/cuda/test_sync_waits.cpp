// The guard of the host waits (mymyr/cuda/waits.hpp; GPU 0: CUDA_VISIBLE_DEVICES=0, skipped without a device): its
// modes, names and counts, the scopes of calls, constructors and worker threads, and refused waits: nothing has
// waited, the objects stay usable, the call can be repeated, and what it launched is still ordered by its stream.

#include "../cpp/support/suite.hpp"
#include "deferred_release.hpp"
#include "mymyr/cuda/arena.hpp"
#include "mymyr/cuda/brfs.hpp"
#include "mymyr/cuda/device_task.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/waits.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace mymyr;
using namespace mymyr::test;
using cuda::SyncMode;

namespace
{
#define SKIP_WITHOUT_GPU()                                                                                             \
    do                                                                                                                 \
    {                                                                                                                  \
        if (cuda::device_count() == 0)                                                                                 \
            GTEST_SKIP() << "no CUDA device";                                                                          \
    } while (0)

/// The message of the refused wait of `call`, or "" if it waited or waits for nothing.
std::string refusal(const std::function<void()>& call)
{
    const cuda::SyncModeScope mode(SyncMode::Error);
    try
    {
        call();
    }
    catch (const cuda::HostWaitError& e)
    {
        return e.what();
    }
    return {};
}

std::vector<std::string> reports;  // of the tests' warning hook

struct Reports
{
    explicit Reports(cuda::SyncWarning report = [](const std::string& message) { reports.push_back(message); })
    {
        reports.clear();
        cuda::set_sync_warning(report);
    }
    ~Reports() { cuda::set_sync_warning(nullptr); }
};

/// Keeps a stream busy until open().
class StreamGate
{
public:
    explicit StreamGate(cudaStream_t s)
    {
        cuda::check(cudaLaunchHostFunc(s, [](void* p) {
            auto* self = static_cast<StreamGate*>(p);
            std::unique_lock lock(self->m_mutex);
            self->m_changed.wait(lock, [&] { return self->m_open; });
            self->m_left = true;
            self->m_changed.notify_all();
        }, this), "cudaLaunchHostFunc");
    }
    ~StreamGate()
    {
        open();
        std::unique_lock lock(m_mutex);
        m_changed.wait(lock, [&] { return m_left; });
    }
    StreamGate(const StreamGate&) = delete;
    StreamGate& operator=(const StreamGate&) = delete;
    void open()
    {
        std::lock_guard lock(m_mutex);
        m_open = true;
        m_changed.notify_all();
    }

private:
    std::mutex m_mutex;
    std::condition_variable m_changed;
    bool m_open = false, m_left = false;
};
}  // namespace

TEST(SyncWaits, ModesCountReportAndRefuse)
{
    SKIP_WITHOUT_GPU();
    const cuda::Stream s;
    ASSERT_EQ(cuda::sync_mode(), SyncMode::Default);
    u64 before = cuda::sync_count();
    cuda::wait(s, "the test");
    EXPECT_EQ(cuda::sync_count(), before + 1);

    // refused before the wait: the stream is still busy, and the wait goes through afterwards
    StreamGate gate(s);
    before = cuda::sync_count();
    EXPECT_EQ(refusal([&] { cuda::wait(s, "the test"); }), "mymyr: a call waits for the device (the test)");
    EXPECT_EQ(refusal([&] { const cuda::CallScope call("Test.call"); cuda::wait(s, "the test"); }),
              "mymyr: Test.call waits for the device (the test)");
    EXPECT_EQ(cuda::sync_count(), before);
    EXPECT_EQ(cudaStreamQuery(s), cudaErrorNotReady);
    EXPECT_EQ(cuda::sync_mode(), SyncMode::Default);

    // reported once per named call, then waited for
    gate.open();
    const Reports hook;
    {
        const cuda::SyncModeScope mode(SyncMode::Warn);
        const cuda::CallScope call("Test.call");
        cuda::wait(s, "the first");
        cuda::wait(s, "the second");
        EXPECT_EQ(cuda::sync_mode(), SyncMode::Warn);
    }
    EXPECT_EQ(reports, std::vector<std::string>{"mymyr: Test.call waits for the device (the first)"});
    EXPECT_EQ(cuda::sync_count(), before + 2);
}

TEST(SyncWaits, AThrowingReportRefusesTheWait)
{
    SKIP_WITHOUT_GPU();
    const cuda::Stream s;
    const Reports hook([](const std::string& message) { throw std::domain_error(message); });
    const cuda::SyncModeScope mode(SyncMode::Warn);
    const u64 before = cuda::sync_count();
    EXPECT_THROW(cuda::wait(s, "the test"), std::domain_error);
    EXPECT_EQ(cuda::sync_count(), before);
    EXPECT_EQ(cuda::sync_mode(), SyncMode::Warn);
    EXPECT_THROW(cuda::wait(s, "the test"), std::domain_error);  // reported again: the call has not waited
}

TEST(SyncWaits, ScopesNameTheOutermostCallAndRefuseItAtItsStart)
{
    SKIP_WITHOUT_GPU();
    const cuda::Stream s;
    bool entered = false;
    const auto inner = [&] {
        const cuda::WaitScope scope("Inner.call", "its result");
        entered = true;
        cuda::wait(s, "the wait inside");
    };
    EXPECT_EQ(refusal(inner), "mymyr: Inner.call waits for the device (its result)");
    EXPECT_EQ(refusal([&] { const cuda::CallScope outer("Outer.call"); inner(); }),
              "mymyr: Outer.call waits for the device (its result)");
    EXPECT_FALSE(entered);
    EXPECT_EQ(refusal([&] { const cuda::WaitScope outer("Outer.call"); }), "mymyr: Outer.call waits for the device");

    // a constructor's waits and those of cleanups are counted, never refused
    const u64 before = cuda::sync_count();
    EXPECT_EQ(refusal([&] {
        {
            const cuda::PassiveWaits constructing;
            inner();
        }
        cuda::cleanup_wait(s);
        cuda::Event e;
        e.record(s);
        cuda::cleanup_wait(e);
    }), "");
    EXPECT_TRUE(entered);
    EXPECT_EQ(cuda::sync_count(), before + 3);
}

TEST(SyncWaits, ThreadsHaveTheirOwnModeAndWorkersInheritTheirCallers)
{
    SKIP_WITHOUT_GPU();
    const cuda::Stream s;
    const cuda::SyncModeScope mode(SyncMode::Error);
    const cuda::CallScope call("Test.call");
    const u64 before = cuda::sync_count();
    std::string worker;
    u64 counted = 0;
    std::thread([&] {
        cuda::DeviceGuard guard(0);
        cuda::wait(s, "another thread");
        counted = cuda::sync_count();
    }).join();
    EXPECT_EQ(counted, 1u);
    EXPECT_EQ(cuda::sync_count(), before);
    {
        cuda::SyncInheritance inheritance;
        std::thread([&] {
            const cuda::SyncInheritance::Scope scope(inheritance);
            cuda::DeviceGuard guard(0);
            cuda::cleanup_wait(s);
            try
            {
                cuda::wait(s, "a worker");
            }
            catch (const cuda::HostWaitError& e)
            {
                worker = e.what();
            }
        }).join();
    }
    EXPECT_EQ(worker, "mymyr: Test.call waits for the device (a worker)");
    EXPECT_EQ(cuda::sync_count(), before + 1);
}

TEST(SyncWaits, CopiesAnnounceOnlyTheOnesThatWait)
{
    SKIP_WITHOUT_GPU();
    auto ctx = cuda::DeviceContext::create(0, {.max_bytes = u64{256} << 20});
    const u64 small = u64{16} << 10, large = u64{1} << 20;
    cuda::DeviceBuffer device(ctx, large);
    cuda::PinnedBuffer pinned(large);
    std::vector<std::byte> pageable(large, std::byte{7}), back(large);
    const cudaStream_t s = ctx->stream();
    EXPECT_EQ(refusal([&] { cuda::copy_pinned(device.data(), pinned.data(), large, cudaMemcpyHostToDevice, s); }), "");
    EXPECT_EQ(refusal([&] { cuda::enqueue_upload(device.data(), pinned.data(), large, s); }), "");
    EXPECT_EQ(refusal([&] { cuda::enqueue_upload(device.data(), pageable.data(), small, s); }), "");
    EXPECT_EQ(refusal([&] {
        cuda::enqueue_upload(nullptr, nullptr, 0, s);
        cuda::copy_to_host(nullptr, nullptr, 0, s, "nothing");
    }), "");
    EXPECT_NE(refusal([&] {
        cuda::copy_pinned(device.data(), pageable.data(), small, cudaMemcpyHostToDevice, s);
    }), "");
    EXPECT_NE(refusal([&] { cuda::enqueue_upload(device.data(), pageable.data(), large, s); }), "");
    EXPECT_EQ(refusal([&] { cuda::copy_to_host(back.data(), device.data(), small, s, "the result"); }),
              "mymyr: a call waits for the device (the result)");
    EXPECT_EQ(back[0], std::byte{0});
    cuda::copy_to_host(back.data(), device.data(), small, s, "the result");
    EXPECT_EQ(back[small - 1], std::byte{7});
}

TEST(SyncWaits, ContextCallsAreRefusedAsAWholeAndRepeatable)
{
    SKIP_WITHOUT_GPU();
    auto ctx = cuda::DeviceContext::create(0, {.max_bytes = u64{256} << 20});
    EXPECT_EQ(refusal([&] { ctx->synchronize(); }), "mymyr: DeviceContext::synchronize waits for the device");
    EXPECT_NE(refusal([&] { (void)ctx->usage(); }), "");
    EXPECT_NE(refusal([&] { ctx->trim(); }), "");
    EXPECT_NE(refusal([&] { (void)ctx->device_memory().allocate(64, 64); }), "");
    const u64 before = cuda::sync_count();
    ctx->synchronize();
    EXPECT_EQ(cuda::sync_count(), before + 2);  // its two streams
    EXPECT_EQ(ctx->usage().used, 0u);
    ctx->trim();

    // construction and destruction in the mode Error
    EXPECT_EQ(refusal([&] {
        auto other = cuda::DeviceContext::create(0, {.max_bytes = u64{256} << 20});
        cuda::DeviceArena arena(other, 8, 0, true);
        const cuda::PinnedBuffer pinned(4096);
        const cuda::Stream stream;
    }), "");
}

TEST(SyncWaits, AnAllocationWaitsForReleasesOnlyIfItDoesNotFit)
{
    SKIP_WITHOUT_GPU();
    auto ctx = cuda::DeviceContext::create(0, {.max_bytes = u64{96} << 20});
    const u64 half = u64{56} << 20;
    struct Held  // what a finished call still holds until the gate opens
    {
        cuda::DeviceBuffer buffer;
        std::mutex mutex;
        std::condition_variable changed;
        bool open = false;
        ~Held()
        {
            std::unique_lock lock(mutex);
            changed.wait(lock, [&] { return open; });
        }
    };
    auto held = std::make_shared<Held>();
    Held& state = *held;
    state.buffer = cuda::DeviceBuffer(ctx, half);
    cuda::detail::release_after(ctx, std::shared_ptr<void>(std::move(held)));
    EXPECT_EQ(refusal([&] { const cuda::DeviceBuffer fits(ctx, 4096); }), "");
    std::optional<cuda::DeviceBuffer> next;
    const std::string message = refusal([&] { next.emplace(ctx, half); });
    EXPECT_NE(message.find("an allocation that does not fit"), std::string::npos) << message;
    EXPECT_FALSE(next);
    {
        std::lock_guard lock(state.mutex);
        state.open = true;
        state.changed.notify_all();
    }
    next.emplace(ctx, half);  // now it waits, and fits
    EXPECT_NE(next->data(), nullptr);
}

TEST(SyncWaits, ARefusedCallsBuffersAreStillFreedInStreamOrder)
{
    SKIP_WITHOUT_GPU();
    auto ctx = cuda::DeviceContext::create(0, {.max_bytes = u64{256} << 20});
    const u64 bytes = u64{160} << 20;  // two of them do not fit, so the second reuses the first's memory
    const cudaStream_t s = ctx->stream();
    cuda::DeviceBuffer kept(ctx, 4096), second(ctx, 4096);
    StreamGate gate(s);
    const auto call = [&](int value, cuda::DeviceBuffer& out) {
        const cuda::CallScope name("Test.call");
        const cuda::DeviceBuffer scratch(ctx, bytes);
        cuda::check(cudaMemsetAsync(scratch.data(), value, bytes, s), "cudaMemsetAsync");
        cuda::check(cudaMemcpyAsync(out.data(), static_cast<const std::byte*>(scratch.data()) + bytes - 4096, 4096,
                                    cudaMemcpyDeviceToDevice, s), "cudaMemcpyAsync");
        cuda::wait(s, "its result");
    };
    EXPECT_EQ(refusal([&] { call(3, kept); }), "mymyr: Test.call waits for the device (its result)");
    EXPECT_EQ(cudaStreamQuery(s), cudaErrorNotReady);  // the launched work is pending, its scratch freed after it
    EXPECT_NE(refusal([&] { call(5, second); }), "");
    gate.open();
    std::vector<unsigned char> a(4096), b(4096);
    cuda::copy_to_host(a.data(), kept.data(), a.size(), s, "the first result");
    cuda::copy_to_host(b.data(), second.data(), b.size(), s, "the second result");
    EXPECT_EQ(a, std::vector<unsigned char>(4096, 3));
    EXPECT_EQ(b, std::vector<unsigned char>(4096, 5));
}

TEST(SyncWaits, ARefusedSearchCanBeRepeated)
{
    SKIP_WITHOUT_GPU();
    auto ctx = cuda::DeviceContext::create(0, {.max_bytes = u64{2} << 30});
    const TaskPtr task = Task::from_text_file(task_path("blocks__probBLOCKS-8-0"));
    cuda::DeviceBrfsOptions options;
    options.max_states = 2000;
    cuda::DeviceBrfs search(ctx, task, options);
    EXPECT_EQ(refusal([&] { (void)search.run(); }).substr(0, 23), "mymyr: DeviceBrfs::run ");
    cuda::DeviceBrfs reference(ctx, task, options);
    const auto a = search.run(), b = reference.run();
    EXPECT_EQ(a.result.states, b.result.states);
    EXPECT_EQ(a.result.status, b.result.status);

    std::shared_ptr<cuda::DeviceTask> device;
    EXPECT_EQ(refusal([&] { device = cuda::DeviceTask::upload(ctx, *task); }), "");
    std::vector<std::byte> block(device->bytes());
    EXPECT_EQ(refusal([&] { device->download(block.data()); }), "mymyr: DeviceTask::download waits for the device");
    device->download(block.data());
    EXPECT_EQ(std::memcmp(block.data(), device->bundle().block(), block.size()), 0);
}
