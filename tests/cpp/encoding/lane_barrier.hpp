#pragma once

// The barrier at which the lanes of a group, run as threads, wait for each other. The lanes meet very often and can be
// more than the processors, so a waiting lane blocks: std::barrier may poll with sleeps in between (libc++).

#include <condition_variable>
#include <functional>
#include <mutex>
#include <utility>

#include "mymyr/core/types.hpp"

namespace mymyr::test
{
class LaneBarrier
{
public:
    /// `on_sync` runs in the last lane to arrive, before the lanes go on.
    explicit LaneBarrier(u32 lanes, std::function<void()> on_sync = {})
        : m_lanes(lanes), m_waiting(lanes), m_on_sync(std::move(on_sync))
    {
    }

    void arrive_and_wait()
    {
        std::unique_lock lock(m_mutex);
        if (--m_waiting != 0)
        {
            m_all_here.wait(lock, [this, round = m_round] { return m_round != round; });
            return;
        }
        if (m_on_sync)
            m_on_sync();
        m_waiting = m_lanes;
        ++m_round;
        lock.unlock();
        m_all_here.notify_all();
    }

private:
    std::mutex m_mutex;
    std::condition_variable m_all_here;
    u32 m_lanes, m_waiting;
    u64 m_round = 0;
    std::function<void()> m_on_sync;
};
}  // namespace mymyr::test
