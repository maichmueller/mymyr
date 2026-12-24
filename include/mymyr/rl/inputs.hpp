#pragma once
// The rollout inputs of environments after their step (mymyr.rl's input providers, updated natively): one row's update
// shared by the host loop (apply_inputs) and the device kernel (cuda::envk::launch_inputs, a warp per row).
//
// Device-code subset: included by .cu files compiled by nvcc as C++23; POD and raw pointers.

#include "mymyr/core/types.hpp"

namespace mymyr::rl
{
/// One executed-transition recorder (mymyr.rl.TransitionRecorder): a ring of `capacity` items per environment.
/// `count`, `head` (the physical slot of the oldest item) and `executed` (the episode's executed transitions) are
/// [rows]; each recorded column is [rows, capacity, ...] (null: not recorded); logical item j of row i is at slot
/// (head[i] + j) % capacity.
struct InputRing
{
    u32 capacity = 0;
    i32* count = nullptr;
    i32* head = nullptr;
    i32* executed = nullptr;
    i32* final_count = nullptr;  // [rows] count and head as the final observation sees them (null: not wanted)
    i32* final_head = nullptr;
    i32* clock = nullptr;      // [rows, capacity] the item's index among the episode's executed transitions
    i32* age = nullptr;        // [rows, capacity] the executed transitions from the item to the observation (1: newest)
    i32* timestamp = nullptr;  // [rows, capacity] the episode's step counter before the item's step
    u64* words = nullptr;      // [rows, capacity, words] the pre-step state words
    i32* schema = nullptr;     // [rows, capacity] the item's label
    i32* binding = nullptr;    // [rows, capacity, label_width]
    u64* added = nullptr;      // [rows, capacity, words] the atoms the transition made true (with `removed`)
    u64* removed = nullptr;    // [rows, capacity, words] the atoms it made false
};

/// The most recorders one update serves.
inline constexpr u32 k_input_rings = 4;

/// The rollout inputs of every environment after its step: the step's executed transitions (schema >= 0) are appended
/// from the staged pre-step words and step counters, their effects from the pre-step words and the reached ones
/// (`final_states` for the rows that autoreset; without them an autoreset row's appended item, which no observation
/// sees, keeps its effects columns as they are); `final_*` receive what the final observation sees (the transition
/// appended, previous = the pre-step words); the rows that autoreset (`autoreset`, terminated or truncated) start over
/// (empty rings, previous = the reached initial state); then the current rows are staged as the next step's pre-step
/// columns and `task` takes the rows' task ids.
struct Inputs
{
    u64 rows = 0;
    u32 words = 0;        // atom words of a state
    u32 row_words = 0;    // the stride of `states`
    u32 state_words = 0;  // words of a row of `stage` and `previous`: `words`, or `row_words` with the numeric words
    u32 label_width = 0;  // binding columns of the step's labels and of the rings
    u8 autoreset = 0;
    // the step (its in-place state after the autoreset, and its outputs)
    const u64* states = nullptr;   // [rows, row_words]
    const i32* steps = nullptr;    // [rows]
    const i32* task_ids = nullptr; // [rows] (null: instance 0, a table of one)
    const i32* schema = nullptr;   // [rows] -1: no move
    const i32* binding = nullptr;  // [rows, label_width]
    const u8* terminated = nullptr;
    const u8* truncated = nullptr;
    const u64* final_states = nullptr;  // [rows, row_words] the reached states before the autoreset (null: not given)
    // per environment
    i32* task = nullptr;            // [rows] the task the provider state is numbered by
    u64* stage = nullptr;           // [rows, state_words] the next step's pre-step words (null: not needed)
    i32* stage_steps = nullptr;     // [rows] the next step's pre-step counters (null: no timestamp)
    u64* previous = nullptr;        // [rows, state_words] the next observation's previous words (null: none)
    u64* final_previous = nullptr;  // [rows, state_words] the final observation's (null: not wanted)
    u32 num_rings = 0;
    InputRing rings[k_input_rings];
};

/// Whether `p` names every array its columns need.
[[nodiscard]] inline bool inputs_valid(const Inputs& p) noexcept
{
    bool words = false, timestamp = false;
    bool ok = p.states && p.task && p.schema && p.num_rings <= k_input_rings && p.state_words >= p.words &&
              p.state_words <= p.row_words &&
              (!p.autoreset || (p.terminated && p.truncated));
    for (u32 r = 0; ok && r < p.num_rings; ++r)
    {
        const InputRing& R = p.rings[r];
        words = words || R.words || R.added;
        timestamp = timestamp || R.timestamp;
        ok = R.capacity && R.count && R.head && R.executed && !R.final_count == !R.final_head &&
             !R.added == !R.removed && (!R.binding || p.binding) && (!R.timestamp || p.steps);
    }
    return ok && !((words || p.previous || p.final_previous) && !p.stage) && !(timestamp && !p.stage_steps) &&
           !(p.stage_steps && !p.steps);
}

/// x mod H for x in [0, 2H).
[[nodiscard]] MYMYR_HD i32 ring_slot(i32 x, i32 H) noexcept { return x < H ? x : x - H; }

/// Row i of `p` by `lanes` cooperating threads (this one is `lane`): the lanes take the live items' ages, the words,
/// effects and binding columns, lane 0 a ring's scalars after `sync()` (every lane has then read the counters lane 0
/// writes).
/// Each staged word is read and then overwritten by the same lane. Counters outside a ring (count in [0, H], head in
/// [0, H)) are taken as an empty ring, so that no slot leaves the row's columns.
template<class Sync>
MYMYR_HD void inputs_row(const Inputs& p, u64 i, u32 lane, u32 lanes, Sync sync)
{
    const u64* reached = p.states + i * p.row_words;
    const u64* pre = p.stage ? p.stage + i * p.state_words : nullptr;
    const i32 schema = p.schema[i];
    const bool moved = schema >= 0;
    const bool done = p.autoreset && (p.terminated[i] || p.truncated[i]);
    // the state the transition reached: before the autoreset of a done row (null: not given)
    const u64* after = done ? (p.final_states ? p.final_states + i * p.row_words : nullptr) : reached;
    for (u32 r = 0; r < p.num_rings; ++r)
    {
        const InputRing& R = p.rings[r];
        const i32 H = static_cast<i32>(R.capacity);
        const i32 c0 = R.count[i], h0 = R.head[i], e = R.executed[i];
        const bool valid = c0 >= 0 && c0 <= H && h0 >= 0 && h0 < H;
        const i32 c = valid ? c0 : 0, h = valid ? h0 : 0;
        const u64 row = i * R.capacity;
        const u64 at = row + static_cast<u64>(ring_slot(h + c, H));
        if (moved)
        {
            // the live items age by one; the new item (at the oldest's slot when the ring is full) has age 1
            for (i32 j = static_cast<i32>(lane); R.age && j < (c < H ? c + 1 : H); j += static_cast<i32>(lanes))
            {
                const u64 slot = row + static_cast<u64>(ring_slot(h + j, H));
                R.age[slot] = j == c || (c == H && j == 0) ? 1 : R.age[slot] + 1;
            }
            for (u32 w = lane; R.words && w < p.words; w += lanes)
                R.words[at * p.words + w] = pre[w];
            for (u32 w = lane; R.binding && w < p.label_width; w += lanes)
                R.binding[at * p.label_width + w] = p.binding[i * p.label_width + w];
            for (u32 w = lane; R.added && after && w < p.words; w += lanes)
            {
                R.added[at * p.words + w] = after[w] & ~pre[w];
                R.removed[at * p.words + w] = pre[w] & ~after[w];
            }
        }
        sync();
        if (lane != 0)
            continue;
        i32 c2 = c, h2 = h, e2 = e;
        if (moved)
        {
            if (R.clock)
                R.clock[at] = e;
            if (R.timestamp)
                R.timestamp[at] = p.stage_steps[i];
            if (R.schema)
                R.schema[at] = schema;
            if (c == H)
                h2 = ring_slot(h + 1, H);
            else
                ++c2;
            ++e2;
        }
        if (R.final_count)
        {
            R.final_count[i] = c2;
            R.final_head[i] = h2;
        }
        if (done)
            c2 = h2 = e2 = 0;
        R.count[i] = c2;
        R.head[i] = h2;
        R.executed[i] = e2;
    }
    for (u32 w = lane; pre && w < p.state_words; w += lanes)
    {
        const u64 before = pre[w], now = reached[w];
        if (p.final_previous)
            p.final_previous[i * p.state_words + w] = before;
        if (p.previous)
            p.previous[i * p.state_words + w] = done ? now : before;
        p.stage[i * p.state_words + w] = now;
    }
    if (lane == 0)
    {
        if (p.stage_steps)
            p.stage_steps[i] = p.steps[i];
        p.task[i] = p.task_ids ? p.task_ids[i] : 0;
    }
}

/// The barrier of a single lane.
struct NoSync
{
    MYMYR_HD void operator()() const noexcept {}
};

/// Every row of `p` on the host (inputs_valid(p) holds).
inline void apply_inputs(const Inputs& p) noexcept
{
    for (u64 i = 0; i < p.rows; ++i)
        inputs_row(p, i, 0, 1, NoSync{});
}
}  // namespace mymyr::rl
