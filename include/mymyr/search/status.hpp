#pragma once
// How a search ended (SearchControl, mymyr/search/control.hpp). A header of its own for device code, which cannot
// include the state headers that the rest of the search control needs.

#include "mymyr/core/types.hpp"

namespace mymyr::search
{
enum class SearchStatus : u8
{
    Solved,       // a goal state was reached; the result carries the plan
    Exhausted,    // every reachable (non-blocked, non-pruned) state was expanded without reaching the goal
    OutOfStates,  // Budget::max_states or max_expanded hit
    OutOfTime,    // Budget::max_seconds hit
    Cancelled,    // CancelToken requested, or an observer asked to stop
    Failed,       // the search cannot run on this task (e.g. an unsupported feature); see the result's message
    Unsolvable,   // the goal can never hold: it contains a static literal that is false
    OutOfMemory,  // Budget::max_bytes hit
};

[[nodiscard]] constexpr const char* to_string(SearchStatus s) noexcept
{
    switch (s)
    {
        case SearchStatus::Solved: return "solved";
        case SearchStatus::Exhausted: return "exhausted";
        case SearchStatus::OutOfStates: return "out_of_states";
        case SearchStatus::OutOfTime: return "out_of_time";
        case SearchStatus::Cancelled: return "cancelled";
        case SearchStatus::Failed: return "failed";
        case SearchStatus::Unsolvable: return "unsolvable";
        case SearchStatus::OutOfMemory: return "out_of_memory";
    }
    return "?";
}
}  // namespace mymyr::search
