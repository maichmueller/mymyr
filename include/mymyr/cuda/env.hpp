#pragma once
// The environment step on the device: rl::HostEnv's step over a task table or a task suite of several domains
// (rl/env.hpp: same semantics, same RNG streams, same results bit for bit) for environment batches that live in
// device memory. Destination-passing: every array of rl::EnvBatch and rl::StepOutputs is device memory the caller owns; the work
// runs on one stream (set_stream; null: the context's stream) in stream order.
//
// Two paths, chosen per table or suite (fast_unsupported() says why the fast one does not apply):
//   - fast: no host round trip in a step. The batch carries a per-environment cache of its current states, the count
//     cache [rows, cache_schemas()] (lifted::CountCache: the successor counts per schema, a fingerprint of the state,
//     the packed canonical keys of the bindings of the schemas whose segments are sorted and, over a table of several
//     instances, two columns of the launch order that groups the rows by instance) and the matcher views [rows, V]
//     (V: the widest instance's view; EnvBatch::counts / views; reset(), refresh() and step() keep them current). A
//     step is select (the index from the action or the RNG, then its (schema, rank) from the cached counts), pick (the
//     rank-th binding of that one segment in canonical order, read from the cached keys, or found by the segment's
//     matcher where nothing is recorded; written over the parent row), views and count caches of the reached states
//     (in L2-sized chunks), and finish (goal test, rewards, termination, truncation, autoreset). No synchronization,
//     no allocation after the first step. Over several instances the multi-instance kernels run the same steps, each
//     thread resolving its row's instance; the launches go per object-bitset width group and row-width bucket
//     (set_launch; the groups concurrently, on auxiliary streams of the env forked from its stream and joined back
//     into it by events), in the cached launch order (recomputed by reset(), refresh() and steps that may autoreset into other instances; a
//     batch rearranged since then is detected and runs in batch order: the same results, slower). A step's select also
//     finds where each instance's rows start in that order, so the step's launches take the positions of their own
//     groups' rows only (range launches, lifted::Multi::starts). Needs (classical tables): every
//     instance runs completely on the fast kernels (no CPU-fallback schemas or conditional effects, and
//     axioms only where the device evaluates them: ChunkGenerator::axioms_unsupported), frozen atom slots, and packed
//     canonical-order keys within 64 bits (lifted::pick_keys_fit). Numeric tables (one domain, one or several
//     instances) run the numeric kernels of a table's instances (cuda/numeric_kernels.hpp) over the rows in the
//     device's format [W atom words | one double per slot of the widest instance], converted in the env's scratch by
//     each call: the count cache is the successor counts per schema alone (no fingerprint, records or launch order), a
//     step's pick searches the picked schema's bindings again for the rank-th that applies (in canonical order), writes
//     the successor, its label and, where a cost depends on the state, its cost, and the goal flags of the reached
//     states cover numeric conditions. They need what detail::multi_unsupported names (conditional effects and axioms
//     without numeric comparisons included), a numeric value in every instance, rows of at most lifted::k_max_words
//     words, and canonical-order keys of every schema within 64 bits. A successor value that is not an int32 (i32
//     storage), which the host raises in the step, is flagged on the device and raised by check_errors(). Axioms: the
//     views of a state hold its derived atoms too, and each row of the views cache ends in the state's derived words
//     (cache_view_words() counts them): the reached states' views and derived words come from the device's axiom
//     evaluation (lifted::launch_encoding_axioms, every row in batch order before the counts), the picks' and counts'
//     matchers read the derived words, and goals with derived literals are tested over them. State rows, hashes and
//     visited tables hold the fluent atoms only (the derived atoms are a function of them). Over a suite of
//     several domains every domain runs the multi-instance kernels of its table (detail::multi_unsupported
//     empty): the launch order groups the rows by domain, then as each table's; each domain's picks and counts take its
//     rows' positions only and run on a stream of their own (forked from the env's stream and joined back by events);
//     select, the views (one launch over every domain's rows) and finish run once over the batch (the count cache is
//     laid out with the suite's widest schema count, a domain's schemas past its own counting 0);
//   - general: tables with CPU-fallback schemas, classical tables with conditional effects, axioms beyond the device's
//     evaluator, suites of several domains with a numeric domain, and instances the
//     device kernels cannot run at all (ChunkGenerator::unsupported: their rows are expanded on the host, the
//     DeviceExpander's Host parts; the other instances stay on the device). A step expands the current states into
//     internal flat buffers with SuiteExpander (a table's DeviceExpander, or one per domain; canonical order, goal
//     flags; it synchronizes), moves every environment to its chosen row, and counts the reached states'
//     successors with a second expansion. The cache arrays are not used.
// Label mode (rl::EnvConfig::actions = rl::ActionSpace::Label) has a path of its own, on the device without host round
// trips and capturable like the fast path: a step applies each row's given label where it is applicable
// (envk::launch_label_step), then tests the moved rows for an applicable action with the existence matchers of the
// device masks (cuda/masks.hpp, from the rows' matcher views in the env's scratch) and finishes as the fast path does.
// The count cache is one column, the 0/1 count (cache_schemas() 1, cache_view_words() 0). It needs the device masks'
// tasks (no axioms) whose schemas have no conditional effects, or a numeric table of them with a numeric value in every
// instance, whose moves run the numeric successor writer (conditional effects included; fast_unsupported() says why
// not). There is no general path in label mode.
//
// Probabilistic tasks: the schemas of actions, counts, masks and labels are the actions, and a move draws the outcome
// of its action from (seed, env id, draw counter) as rl::HostEnv does. On the fast path a kernel replaces each row's
// picked action by the drawn outcome's schema before the successor is written; the general path moves to the row of the
// drawn outcome in the expansion, and counts the reached states' actions with one more expansion. step() needs the
// batch's draw counters (std::invalid_argument without them).
// Both paths keep the batch's at_goal flags (rl::EnvBatch::at_goal, required): reset() writes them, a step reads them
// for its absorbing rows instead of testing the current states, and writes those of the reached states (the goal test
// of its finish, or the flat expansion's goal flags) and of autoresets (the initial state's), so no step tests a state
// on the host; refresh() recomputes them.
// Visited tables (rl::EnvBatch::visited, rl/visited.hpp): every path keeps them as the host does, in device memory, one
// thread per row (so the tables' layout is the host's, word for word): reset() clears a row's table and inserts the
// initial state's key, a step's finish tests and inserts the reached state's (StepOutputs::revisited) unless the row's
// episode is over without autoreset, and an autoreset restarts the table with the new initial state; overflow sets
// the status on the device (no host read). The keys are State::hash of the rows (an instance's own numeric words).
// Costs (rl::EnvConfig::costs): a step's finish evaluates the cost program (mymyr/cuda/cost_program.hpp) of the row's
// instance at the label of its move. A cost that depends on the state (conditional total-cost effects, costs or metrics
// over numeric fluents) is computed by the move of a numeric table on the fast path, from the states before and after
// the move; on the general path on the host, from the states before the move, for every row of the batch. The costs
// never decide the path.
// The results do not depend on the path, the chunk sizes, the bucket launches or the launch configuration, and an
// environment's trajectory does not depend on the batch it runs in (its RNG stream is its id, EnvBatch::first_env +
// row, or env_ids[row]).
//
// CUDA graphs: on the fast path, reset(), refresh() and step() may be captured into a CUDA graph (stream capture
// of the env's stream: cudaStreamBeginCapture, torch.cuda.graph, torch.compile's CUDA graph trees, XLA's command
// buffers) and replayed: a call launches the same kernels with the same shapes for a given batch size and table (the
// auxiliary streams of a table's launch groups fork from the env's stream and join back into it by events, so a
// capture sees one stream graph), synchronizes nothing and allocates nothing once its scratch is sized for the batch
// (reserve(), or one call of that size before the capture). Everything a step reads is device memory: the batch's
// arrays, the env's constants and scratch, and the RNG key (set_seed() writes it on the device, so replays of graphs
// captured before follow it). A replay equals the calls it captured, byte for byte, on whatever the batch's arrays
// hold then. The general path synchronizes on the successor count (capture_unsupported() says so). Scratch that grows
// after a capture keeps its old buffers alive until the env is destroyed, since graphs captured before still use them;
// a graph must not outlive its env.
//
// One DeviceEnv serves one thread at a time; its scratch is reused across calls.

#include "mymyr/cuda/device_table.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/rl/env.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/rl/task_table.hpp"

#include <memory>
#include <span>
#include <string>

namespace mymyr::cuda
{
class DeviceEnv
{
public:
    enum class Path : u8
    {
        Auto,     // fast when the table or suite allows it
        Fast,     // throws std::invalid_argument when it does not
        General,  // always the flat expand
    };

    DeviceEnv(ContextPtr ctx, rl::TaskSuitePtr suite, const rl::EnvConfig& config, Path path = Path::Auto,
              cudaStream_t stream = nullptr);
    /// Over a table: the suite of its one domain (TaskSuite::of).
    DeviceEnv(ContextPtr ctx, const rl::TaskTablePtr& table, const rl::EnvConfig& config, Path path = Path::Auto,
              cudaStream_t stream = nullptr)
        : DeviceEnv(std::move(ctx), rl::TaskSuite::of(table), config, path, stream)
    {
    }
    ~DeviceEnv();
    DeviceEnv(const DeviceEnv&) = delete;
    DeviceEnv& operator=(const DeviceEnv&) = delete;

    /// Empty if the fast path runs `suite`, else the reason (for the first instance it does not run; over several
    /// domains "domain d (name): ...").
    [[nodiscard]] static std::string fast_unsupported(const rl::TaskSuite& suite, const rl::EnvConfig& config);
    [[nodiscard]] static std::string fast_unsupported(const rl::TaskTable& table, const rl::EnvConfig& config)
    {
        return fast_unsupported(*rl::TaskSuite::of(table), config);
    }

    [[nodiscard]] const ContextPtr& context() const noexcept;
    /// The suite of the env's instances (over a table: the suite of its one domain, TaskSuite::of).
    [[nodiscard]] const rl::TaskSuitePtr& suite() const noexcept;
    [[nodiscard]] const rl::EnvConfig& config() const noexcept;
    /// The RNG key of the random policy (EnvConfig::seed), on the host and on the device (stream-ordered: steps
    /// enqueued before keep the old key; graphs replayed after take the new one).
    void set_seed(u64 seed);
    /// rl::HostEnv::set_instance_weights on device arrays: the distribution of the weights [instances] (doubles, or
    /// floats without f64) into `thresholds` [instances] (null: the env's own, EnvConfig::instance_thresholds), in stream
    /// order: calls enqueued before draw from what it held. Weights that are negative, not finite or all zero leave the
    /// distribution as it is and are reported by check_errors(). Capturable on every path.
    void set_instance_weights(const void* weights, bool f64, u32* thresholds = nullptr);
    /// The env's own bank of starts (EnvConfig::starts; entries 0: none), device memory that stays the env's. A caller
    /// that passes banks as arguments (EnvBatch::bank) takes the shapes of their arrays from it and may copy it, in
    /// stream order, into a new one.
    [[nodiscard]] rl::BankView bank() const noexcept;
    /// rl::HostEnv::write_starts on device arrays: writes `starts` (device memory) into `bank` (device memory: the
    /// env's own, or a caller's of the same shapes, which reset() and step() read as EnvBatch::bank) where
    /// starts.valid[k] and mask[k] (device, null: all), and derives the successor counts and caches of every entry, in
    /// stream order: resets and steps enqueued before begin from what the bank held, those after (and replays of graphs
    /// captured before) from the new entries. The entries that are not written keep what `bank` held, so a caller that
    /// makes a bank from another copies that one's arrays into it first. A task id outside the suite, or a state or
    /// goal with slots its instance does not have, leaves the entry as it was and is reported by check_errors().
    /// Capturable on the fast path and in Label mode (reserve(), or a call before the capture, sizes the scratch); the
    /// general path synchronizes. Throws std::invalid_argument without EnvConfig::starts and for arrays that do not fit
    /// the bank (rl::check_bank, rl::check_starts).
    void write_starts(const rl::BankOut& bank, const rl::StartsView& starts, const u8* mask = nullptr);
    /// write_starts into the env's own bank (throws without one).
    void set_starts(const rl::StartsView& starts, const u8* mask = nullptr);
    /// The bank's entries into device arrays `out` (rows: the bank's size; words: words()), in stream order.
    void copy_starts(const rl::StartsOut& out);
    [[nodiscard]] bool fast() const noexcept;
    /// Empty if reset(), refresh() and step() can be captured into a CUDA graph (the fast path), else why not.
    [[nodiscard]] std::string capture_unsupported() const;
    /// Sizes the scratch of calls over batches of up to `rows` rows (a call of more rows grows it; a captured call
    /// cannot).
    void reserve(u64 rows);
    /// The stream of the following calls (null: the context's stream). A stream that is capturing is taken without
    /// a wait on the previous stream (the capture was begun after the work it depends on).
    void set_stream(cudaStream_t s);
    [[nodiscard]] cudaStream_t stream() const noexcept;
    /// Rows per chunk of the fast path's views and counts, or per chunk of the general path's DeviceExpander (0:
    /// automatic). The results do not depend on it.
    void set_chunk_rows(u64 rows) noexcept;
    /// How the fast path's pick (and the general path's write) is launched over the row-width buckets of a table of
    /// several instances, or of each domain of a suite (defaults: the pick Widest, the general path's write the
    /// expander's PerBucket; BucketLaunch).
    /// The results do not depend on it.
    void set_launch(BucketLaunch launch) noexcept;

    /// Row width in atom words (TaskSuite::words(): the widest domain's).
    [[nodiscard]] u32 words() const noexcept;
    /// Numeric words per row, in the CPU encoding of each instance.
    [[nodiscard]] u32 numeric_words() const noexcept { return suite()->numeric_words(); }
    [[nodiscard]] u32 row_words() const noexcept { return words() + numeric_words(); }
    /// Largest schema arity (0 when every schema is nullary): the label width of step().
    [[nodiscard]] u32 label_width() const noexcept;
    /// Columns of the fast path's cache arrays: EnvBatch::counts [rows, cache_schemas()] (u32 words of the count cache,
    /// lifted::CountCache: the counts per schema come first, TaskSuite::max_schemas() of them; then, over several
    /// instances, the two launch-order columns) and views [rows, cache_view_words()]; 0 on the general path.
    [[nodiscard]] u32 cache_schemas() const noexcept;
    [[nodiscard]] u64 cache_view_words() const noexcept;
    /// Schemas whose segments the count cache records (lifted::CountCache regions, the most of any instance; 0: none,
    /// or the general path): sorted segments whose canonical ranks fit a region (their rank bitmap) or of deep
    /// matchers (their keys), whose picks then read the region instead of searching again.
    [[nodiscard]] u32 cache_regions() const noexcept;
    /// Successors of an instance's initial state.
    [[nodiscard]] u32 initial_count(u32 instance) const;

    /// rl::HostEnv::reset on device arrays; mask [rows] (device, null: all rows). The rows' task ids (device; with a
    /// bank of starts: their start_ids) are the caller's (global ids of the suite), or with `sample` the selected rows'
    /// next sampled instances (the config's sampler and the batch's reset counters; drawn on the device); an id outside
    /// the suite resets the row into instance 0 and is reported by check_errors().
    void reset(rl::EnvBatch& b, const u8* mask = nullptr, i32* count = nullptr, bool keep_goals = false,
               bool sample = false);
    /// Recomputes the cache (fast path: counts, views, launch order), the successor counts of the current states and
    /// the at_goal flags, after the caller wrote states, task ids or goal masks (the general path tests goals without
    /// per-env masks on the host). Per-env masks that set bits past their instance's fluent slots set a sticky
    /// device error; supply valid masks and refresh before using the observation or stepping.
    void refresh(rl::EnvBatch& b, i32* count = nullptr);
    /// rl::HostEnv::clear_visited on device arrays: the visited tables of the rows with mask[i] != 0 (mask [rows]
    /// device, null: all rows) hold their current states' keys only; the overflow status is kept. A task id outside the suite
    /// hashes as instance 0 and is reported by check_errors(). Capturable on every path.
    void clear_visited(rl::EnvBatch& b, const u8* mask = nullptr);
    /// rl::restore_rows on device arrays (index, mask: device): the rows of a batch of this env continue from those of
    /// saved arrays. `columns`: every array of the batch, its cache included. Over several instances the cached launch
    /// order of the batch, whose task ids and counts (null on the general path) are `task_ids` and `counts`, is made
    /// anew, unless every row takes its own. A row whose index is outside [0, source_rows) stays as it is and is
    /// reported by check_errors(). Capturable on every path.
    void restore(std::span<const rl::RestoreColumn> columns, u64 rows, u64 source_rows, const i64* index,
                 const u8* mask, const i32* task_ids, u32* counts);
    void goal(const rl::EnvBatch& b, u8* goal);
    /// rl::HostEnv::step on device arrays; action [rows] (device, none: the random policy); next_task_ids [rows]
    /// (device, optional: the instance an autoresetting row restarts in, of any domain of the suite; an id outside it,
    /// in any row, is reported by check_errors() and by the general path's next step or refresh, and an autoresetting
    /// row keeps its instance).
    void step(rl::EnvBatch& b, const rl::StepOutputs& out, rl::Actions action = {}, const i32* next_task_ids = nullptr);
    /// rl::HostEnv's label-mode step on device arrays: labels (device) of each row's domain and instance; an
    /// inapplicable label does not move and sets `invalid`; counts are 0/1. Throws std::invalid_argument unless the env
    /// is in label mode.
    void step(rl::EnvBatch& b, const rl::StepOutputs& out, rl::Labels labels, const i32* next_task_ids = nullptr);
    /// The random policy's next choices without a step (TorchRL's rand_action): out[i] = the successor index step()
    /// would draw now for row i (draws, count [rows] device; the env's key, env id first_env + i), limited to
    /// max_actions (~u32{0}: no limit), 0 where count[i] is 0.
    void random_actions(const u64* draws, const i32* count, u64 rows, u64 first_env, u32 max_actions, i64* out);
    /// Synchronizes the stream; throws std::logic_error if a fast-path step found a state whose cache did not match it
    /// (states written without refresh()), std::overflow_error if a numeric table's fast path met a successor value
    /// that is not an int32 (i32 storage), std::invalid_argument for task ids outside the suite (reset, next_task_ids),
    /// per-env goal masks outside their instance's fluent slots, invalid instance weights or restored rows outside
    /// their source. Not during a capture (the flags of replayed graphs accumulate until the next check). The general
    /// path's step() and refresh() synchronize anyway: they raise the flagged arguments first.
    void check_errors();

    struct Impl;

private:
    std::unique_ptr<Impl> m;
};
}  // namespace mymyr::cuda
