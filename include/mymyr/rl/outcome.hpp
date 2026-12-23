#pragma once
// How a step ends an episode: the `outcome` of the environments' steps (rl/env.hpp), host and device.

#include "mymyr/core/types.hpp"

namespace mymyr::rl
{
enum class Outcome : u8
{
    Ongoing = 0,    // this step did not end the episode
    Goal = 1,       // the reached state is a goal
    DeadEnd = 2,    // a terminal dead end
    StepLimit = 3,  // the instance's step limit is reached, not terminated
};
inline constexpr u32 k_outcomes = 3;  // the outcomes that end an episode: 1 to k_outcomes

/// The outcome of a step: `over`: an earlier step ended the episode, so this one does not.
[[nodiscard]] MYMYR_HD constexpr Outcome outcome_of(bool over, bool terminated, bool goal, bool truncated)
{
    if (over || !(terminated || truncated))
        return Outcome::Ongoing;
    return !terminated ? Outcome::StepLimit : goal ? Outcome::Goal : Outcome::DeadEnd;
}
}  // namespace mymyr::rl
