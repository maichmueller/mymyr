// The device expand (include/mymyr/cuda/expand.hpp): the single-instance path (ChunkGenerator), the one-pass
// multi-instance path (the multi-instance kernels, table_launch.hpp), the per-instance path (parts expanded apart by
// single-instance expanders and scattered back) and the host path (rl::expand on the host's threads).

#include "capture_scope.hpp"
#include "completed_release.hpp"

#include "mymyr/cuda/expand.hpp"


#include "expand_axioms.hpp"
#include "expand_drop.hpp"
#include "numeric_pad.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/core/thread_pool.hpp"
#include "mymyr/cuda/generator.hpp"
#include "mymyr/cuda/numeric_kernels.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/rl/task_arrays.hpp"
#include "table_launch.hpp"

#include <algorithm>
#include <thread>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mymyr::cuda
{
namespace
{
/// Views of one chunk at most (larger batches are expanded in chunks of parents).
constexpr u64 k_view_budget = u64{256} << 20;

// control words (device and pinned host); k_axioms_refused: the axiom evaluator's flag for instances it cannot
// evaluate (never set: a Multi table's axioms are within the device's evaluator); k_numeric: nonzero when a
// successor value of a numeric Multi table is not an int32 (i32 storage; Single has the generator's word)
constexpr u32 k_bad_row = 0, k_words_needed = 1, k_error = 2, k_overflow = 3, k_bad_id = 4, k_live = 5,
              k_axioms_refused = 6, k_numeric = 7, k_ctl_words = 8;

constexpr const char* k_not_int32 =
    "mymyr: a numeric value is not an int32; build the task with 64-bit float numeric storage";

template<class T>
T* scratch_of(Scratch& sc, const ContextPtr& ctx, u64 n, cudaStream_t s)
{
    return static_cast<T*>(sc.ensure(ctx, std::max<u64>(n, 1) * sizeof(T), s));
}
}  // namespace

struct DeviceExpander::Impl
{
    ContextPtr ctx;
    rl::TaskTablePtr table;
    Mode mode = Mode::Single;
    std::string apart;  // Host, PerInstance: what keeps the table from the device's kernels
    u32 slots = 0;  // the numeric slots of the widest instance (0: a classical table)
    BucketLaunch launch = BucketLaunch::PerBucket;
    cudaStream_t s = nullptr;
    u64 chunk_rows = 0;  // set_chunk_rows
    Scratch ctl, sort, numeric_in, numeric_out, digest_offsets;
    detail::ExpansionDrop drop;
    bool drop_noops = false;
    const i32* generated_offsets = nullptr;  // the pre-drop offsets of the last call with drop_noops
    // an expansion's rows apart from the caller's outputs: Multi's labels of deferred successors the caller does not
    // take, or of a mapped write; Single's and PerInstance's expansion before it is scattered to the caller's rows
    Scratch t_succ, t_schema, t_binding, t_parent, t_goal, t_derived, t_offsets, t_hash, t_noop;
    PinnedBuffer host_ctl{k_ctl_words * sizeof(u32)};
    PinnedBuffer totals;  // per chunk

    struct Chunk
    {
        u64 first = 0, rows = 0, total = 0, base = 0;
        u64 seg_base = 0;  // Multi: the chunk's segment offsets in `seg`
    };
    rl::StateBatchView in{};
    const u32* rows_dev = nullptr;
    rl::ExpandOptions opt{};
    const i32* ids = nullptr;
    u64 stride = 0;
    std::vector<Chunk> chunks;
    u64 total = 0;
    bool counted = false;
    bool kept = false;  // one chunk: its views and segment offsets are still there

    // Single
    std::unique_ptr<ChunkGenerator> gen;
    std::vector<u64> host_states;
    // Multi
    DeviceTaskTablePtr dt;
    detail::TableLaunch plan;
    DeviceBuffer limits;  // [I] the instances' fluent slots (frozen)
    Scratch views, counts, seg, scan, order_temp, order, pos;
    detail::Fanout fan;  // the launches over the plan's row groups, concurrently
    // Multi with axioms: the device's evaluator over the instances; the derived words of the chunk's parents (beside
    // its views); the successors' instances, scratch views and derived words; the live row count of an asynchronous
    // batch, widened
    bool axioms = false;
    detail::AxiomClosure closure;
    Scratch parent_derived, succ_ids, succ_views, succ_derived, live_rows;
    bool segs_kept = false;  // every chunk's launch order and segment offsets are still there (count() ran)
    i64 views_chunk = -1;    // the chunk whose views are in `views`
    // PerInstance
    struct Part
    {
        u32 instance = 0;
        u64 start = 0, rows = 0, total = 0, base = 0;
    };
    std::vector<std::unique_ptr<DeviceExpander>> subs;  // per instance, made on first use
    std::vector<Part> parts;
    std::vector<i32> host_ids;
    Scratch part_limits, index, gathered, row_counts, batch_offsets;
    // Host (and Single batches of numeric rows wider than the numeric kernels hold): rl::expand on the host's threads
    bool on_host = false;  // the counted batch is expanded on the host
    std::unique_ptr<ThreadPool> pool;
    rl::ExpandScratch pool_scratch;
    std::vector<u64> h_rows;
    std::vector<i32> h_ids, h_offsets;

    [[nodiscard]] u32* dctl() { return scratch_of<u32>(ctl, ctx, k_ctl_words, s); }
    [[nodiscard]] u32* hctl() const { return static_cast<u32*>(host_ctl.data()); }

    /// Zeroes the control words; bad_row and bad_id start at "none".
    u32* reset_ctl()
    {
        u32* d = dctl();
        check(cudaMemsetAsync(d, 0, k_ctl_words * sizeof(u32), s), "cudaMemsetAsync");
        check(cudaMemsetAsync(d + k_bad_row, 0xFF, sizeof(u32), s), "cudaMemsetAsync");
        check(cudaMemsetAsync(d + k_bad_id, 0xFF, sizeof(u32), s), "cudaMemsetAsync");
        return d;
    }

    /// After the control words were copied down and the stream synchronized: the validation errors of count().
    void throw_bad_rows()
    {
        const u32 bad_id = hctl()[k_bad_id], bad_row = hctl()[k_bad_row];
        if (bad_id != 0xFFFFFFFFu)
        {
            i32 v = 0;
            const HostWait wait("the task id outside the table");
            wait.copy(&v, ids + bad_id, sizeof(i32), cudaMemcpyDeviceToHost, s);
            wait.stream(s);
            throw std::invalid_argument("mymyr: task id " + std::to_string(v) + " of row " + std::to_string(bad_id) +
                                        " is outside the table's " + std::to_string(table->size()) + " instances");
        }
        if (bad_row != 0xFFFFFFFFu)
            throw std::invalid_argument("mymyr: expand: state row " + std::to_string(bad_row) +
                                        " sets atom slots its instance does not have (a state of another task?)");
    }

    /// The parents of one chunk: their views (view_words each) within the budget, their (state, schema) segments
    /// within int32.
    [[nodiscard]] u64 chunk_limit(u64 view_words, u32 num_schemas) const
    {
        const u64 S = std::max<u32>(num_schemas, 1);
        u64 per = std::max<u64>(1, std::min<u64>(k_view_budget / std::max<u64>(8, view_words * 8), (u64{1} << 30) / S));
        return chunk_rows ? std::min(per, chunk_rows) : per;
    }

    /// Chunks of parents of chunk_limit() rows.
    void make_chunks(u64 view_words, u32 num_schemas)
    {
        const u64 per = chunk_limit(view_words, num_schemas);
        chunks.clear();
        for (u64 b = 0; b < in.rows; b += per)
            chunks.push_back({b, std::min(per, in.rows - b), 0, 0});
        if (totals.size() < std::max<usize>(chunks.size(), 1) * sizeof(u32))
            totals = PinnedBuffer(std::max<usize>(chunks.size(), 1) * sizeof(u32));
    }

    /// The chunks' totals (copied down, the stream synchronized) into chunks[].total / base and `total`.
    void sum_chunks()
    {
        const auto* tot = static_cast<const u32*>(totals.data());
        total = 0;
        for (usize k = 0; k < chunks.size(); ++k)
        {
            chunks[k].total = tot[k];
            chunks[k].base = total;
            total += tot[k];
        }
    }

    [[nodiscard]] u32 label_columns(const rl::Expansion& out) const
    {
        return out.binding ? out.label_width : std::max<u32>(1, table->label_width());
    }

    // ------------------------------------------------------------------------------------------ Single
    ChunkInput input(const Chunk& c) const
    {
        ChunkInput x;
        const u32 row_words = in.words + slots;
        x.states = slots ? static_cast<const u64*>(numeric_in.data()) + c.first * row_words : in.data + c.first * stride;
        x.stride = slots ? row_words : stride;
        x.words = row_words;
        x.rows = static_cast<u32>(c.rows);
        x.rows_dev = rows_dev;
        x.host_states = host_states.empty() ? nullptr : host_states.data() + c.first * row_words;
        x.host_stride = row_words;
        x.parent_base = static_cast<u32>(c.first);
        return x;
    }

    /// Numeric tables: the batch's rows in the device's format [atom words | one double per slot], in numeric_in
    /// (a row without an instance is zero).
    void convert_input()
    {
        const u32 W = in.words + slots;
        auto* rows = scratch_of<u64>(numeric_in, ctx, in.rows * W, s);
        if (mode == Mode::Single)
            check(numeric::launch_convert(gen->view(), in.data, stride, in.words, rows, W, in.words, in.rows, true, s),
                  "numeric input");
        else
            check(numeric::launch_convert_multi(dt->device_views(), plan.instances, ids, in.data, stride, in.words,
                                                rows, W, in.words, in.rows, true, s),
                  "numeric input");
    }

    /// numeric_errors = false: a value that is not an int32 stays on the device (gen->numeric_error()).
    void prepare_single(const Chunk& c, bool numeric_errors = true)
    {
        gen->begin(input(c), opt.witness_pruning, opt.canonical_order);
        gen->views();
        gen->count(numeric_errors);
    }

    u64 count_single()
    {
        u32* d = reset_ctl();
        const u32 row_words = in.words + slots;
        if (slots)
            convert_input();
        // the parents on the host for the CPU fallback and the axioms
        host_states.clear();
        if (gen->needs_host(opt.witness_pruning) && in.rows)
        {
            host_states.resize(in.rows * row_words);
            const HostWait parents("the parents of schemas and axioms that run on the host");
            parents.copy_2d(host_states.data(), row_words * sizeof(u64), slots ? numeric_in.data() : in.data,
                            (slots ? row_words : stride) * sizeof(u64), row_words * sizeof(u64), in.rows,
                            cudaMemcpyDeviceToHost, s);
            parents.stream(s);
        }
        if (ids)
            check(lifted::launch_check_ids(ids, 1, in.rows, d + k_bad_id, s), "launch_check_ids");
        // rows with bits past the assigned slots (rl::expand's validation)
        const u32 limit = table->task(0)->atoms().fluent_slots();
        if (opt.validate && in.rows && static_cast<u64>(in.words) * 64 > limit)
            check(lifted::launch_check_rows(in.data, stride, in.words, in.rows, limit, d + k_bad_row, s), "launch_check_rows");
        make_chunks(gen->view_words(), gen->num_schemas());
        auto* tot = static_cast<u32*>(totals.data());
        for (usize k = 0; k < chunks.size(); ++k)
        {
            prepare_single(chunks[k]);
            copy_pinned(tot + k, gen->seg_offsets() + chunks[k].rows * gen->num_schemas(), sizeof(u32),
                        cudaMemcpyDeviceToHost, s);
        }
        copy_pinned(hctl(), d, k_ctl_words * sizeof(u32), cudaMemcpyDeviceToHost, s);
        wait(s, "the number of successors");
        throw_bad_rows();
        sum_chunks();
        return total;
    }

    void write_single(rl::Expansion& out)
    {
        const Task& task = *table->task(0);
        u32* d = dctl();
        check(cudaMemsetAsync(d + k_words_needed, 0, 2 * sizeof(u32), s), "cudaMemsetAsync");
        const u32 W = out.words + slots, S = gen->num_schemas();
        u64* successor_rows = out.succ;
        if (slots && out.succ)
            successor_rows = static_cast<u64*>(numeric_out.ensure(ctx, std::min(total, out.capacity) * W * sizeof(u64), s));
        const u32 L = out.binding ? out.label_width : gen->label_width();
        // long segments that need sorting get an indexed scratch when no binding rows are written (or at the capacity)
        u64 widest = 0;
        for (const Chunk& c : chunks)
            widest = std::max(widest, c.total);
        u32* sc = nullptr;
        if (opt.canonical_order && gen->sorts(opt.witness_pruning) && widest)
            sc = static_cast<u32*>(sort.ensure(ctx, widest * L * sizeof(u32), s));
        if (out.offsets && chunks.empty())
            check(cudaMemsetAsync(out.offsets, 0, sizeof(i32), s), "cudaMemsetAsync");
        u32 host_need = 0;
        for (const Chunk& c : chunks)
        {
            if (!kept)
                prepare_single(c);
            const u64 base = c.base;
            lifted::Labels lab;
            lab.binding = out.binding ? reinterpret_cast<u32*>(out.binding) + base * L : nullptr;
            lab.schema = out.schema ? reinterpret_cast<u32*>(out.schema) + base : nullptr;
            lab.parent = out.parent ? reinterpret_cast<u32*>(out.parent) + base : nullptr;
            lab.capacity = base < out.capacity ? out.capacity - base : 0;
            lab.label_width = L;
            lab.parent_base = static_cast<u32>(c.first);
            lab.scratch = sc;
            lab.scratch_rows = sc ? c.total : 0;
            lab.scratch_indexed = 1;
            lab.error = d + k_error;
            u64* words = successor_rows && base < out.capacity ? successor_rows + base * W : nullptr;
            u64* hashes = out.succ_hash && base < out.capacity ? out.succ_hash + base : nullptr;
            u8* noops = out.noop && base < out.capacity ? out.noop + base : nullptr;
            gen->write(lab, words, W, d + k_words_needed, hashes, noops);
            while (gen->resolve_missing())
                gen->write(lab, words, W, d + k_words_needed, hashes, noops);
            host_need = std::max(host_need, gen->host_words_needed(W));
            if (out.offsets)
                check(lifted::launch_state_offsets(gen->seg_offsets(), S, c.rows, base, out.offsets + c.first, s),
                      "launch_state_offsets");
        }
        const u64 n = std::min(total, out.capacity);
        if (out.derived && n)
            gen->derived_rows(successor_rows, W, W, n, out.derived, out.derived_words);
        // goal flags of the written successors; a goal over derived atoms reads the derived words just computed
        const bool goal_from_words = out.derived && out.derived_words && task.compiled().goal.uses_derived;
        if (out.goal && n)
        {
            if (goal_from_words)
            {
                for (u64 b = 0; b < n; b += 0x7FFFFFFFull)
                {
                    const u64 c = std::min<u64>(n - b, 0x7FFFFFFFull);
                    const u64* rows = successor_rows + b * W;
                    const u64* der = out.derived + b * out.derived_words;
                    if (slots)
                    {
                        const lifted::Parents p{rows, W, out.words, static_cast<u32>(c), der, out.derived_words};
                        check(numeric::launch_goals(gen->view(), p, nullptr, nullptr, c, out.goal + b, s), "numeric goals");
                    }
                    else
                        check(lifted::launch_goal_rows_derived(gen->view(), rows, W, c, der, out.derived_words, out.goal + b, s),
                              "launch_goal_rows_derived");
                }
            }
            else if (slots && (!task.compiled().goal.uses_derived || gen->device_axioms()))
                gen->goal_flags(successor_rows, W, W, n, nullptr, n, out.goal);
            else if (!task.compiled().goal.uses_derived)
                check(lifted::launch_goal_rows(gen->view(), out.succ, W, n, nullptr, out.goal, s), "launch_goal_rows");
            else if (gen->device_axioms())
            {
                // goals over derived atoms: the successors' axioms on the device (lazy slots: may intern derived atoms,
                // which does not change the rows)
                gen->goal_flags(out.succ, W, W, n, nullptr, n, out.goal);
            }
            else
            {
                std::vector<u64> rows(n * W);
                std::vector<u8> flags(n);
                const HostWait successors("goal tests on the host");
                successors.copy(rows.data(), successor_rows, n * W * sizeof(u64), cudaMemcpyDeviceToHost, s);
                successors.stream(s);
                for (u64 j = 0; j < n; ++j)
                {
                    const State decoded = numeric::decode(task, rows.data() + j * W, W);
                    flags[j] = static_cast<u8>(task.is_goal(decoded.view()));
                }
                const HostWait goals("the goal flags' upload");  // (a pageable source)
                goals.copy(out.goal, flags.data(), n, cudaMemcpyHostToDevice, s);
                goals.stream(s);
            }
        }
        if (slots && out.succ)
            check(numeric::launch_convert(gen->view(), successor_rows, W, out.words, out.succ,
                                           out.words + out.numeric_words, out.words, n, false, s), "numeric output");
        finish_write(out, host_need);
    }

    /// The words_needed / error words of a write (synchronizes), out.total and out.words_needed.
    void finish_write(rl::Expansion& out, u32 extra_need)
    {
        u32* d = dctl();
        copy_pinned(hctl() + k_words_needed, d + k_words_needed, 2 * sizeof(u32), cudaMemcpyDeviceToHost, s);
        wait(s, "the successors' row width and errors");
        if (hctl()[k_error])
            throw std::logic_error("mymyr: device expand: a sorted segment found no scratch (internal error)");
        out.total = total;
        out.generated = total;  // the device keeps every successor
        out.words_needed = std::max(hctl()[k_words_needed], extra_need);
        kept = chunks.size() == 1;  // one chunk: a second write() reuses its views and offsets
    }

    // ------------------------------------------------------------------------------------------ Multi
    [[nodiscard]] lifted::Multi multi_of(const Chunk& c) const
    {
        lifted::Multi m = plan.multi(*dt, opt.witness_pruning, opt.canonical_order, ids + c.first);
        // A live prefix is in input order; sorted padding must not displace its rows.
        m.order = rows_dev ? nullptr : static_cast<const u32*>(order.data()) + c.first;
        return m;
    }

    [[nodiscard]] lifted::Parents parents_of(const Chunk& c) const
    {
        // axioms: the derived words of the chunk's parents, from prepare_multi's closure
        const u64* der = axioms ? static_cast<const u64*>(parent_derived.data()) : nullptr;
        // numeric tables: the converted rows (convert_input)
        const u64 row_words = slots ? in.words + slots : stride;
        const u64* rows = slots ? static_cast<const u64*>(numeric_in.data()) : in.data;
        return lifted::Parents{rows + c.first * row_words, row_words, in.words, static_cast<u32>(c.rows),
                               der, axioms ? closure.words : 0u, rows_dev};
    }

    /// The chunk's launch order, views (with axioms: the closure of its parents, their views over fluent and derived
    /// atoms and their derived words), counts and segment offsets (views_only: its views, from the kept order). The
    /// orders and segment offsets of all chunks are kept (count() sizes them), so write() rebuilds only the views of
    /// the chunks whose views are gone.
    void prepare_multi(const Chunk& c, bool views_only)
    {
        const u32 S = plan.num_schemas;
        const u64 n = c.rows, nseg = n * S + 1;
        if (nseg > 0x7FFFFFFFull)
            throw std::length_error("mymyr: device expand: more than 2^31 (state, schema) segments in one chunk");
        if (!views_only && !rows_dev)
        {
            auto* ord = scratch_of<u32>(order, ctx, in.rows, s) + c.first;
            auto* ps = scratch_of<u32>(pos, ctx, in.rows, s) + c.first;
            const u64 tb = lifted::order_temp_bytes(n);
            const auto* rid = reinterpret_cast<const u32*>(ids + c.first);
            check(lifted::launch_order(rid, plan.instances, plan.order_keys(), n, order_temp.ensure(ctx, tb, s), tb, ord, ps,
                                       1, s),
                  "launch_order");
            detail::check_order(ctx, rid, plan.instances, plan.order_keys(), n, ord, ps, 1, s);
        }
        auto* der = axioms ? scratch_of<u64>(parent_derived, ctx, n * closure.words, s) : nullptr;
        const lifted::Parents p = parents_of(c);
        const lifted::Views v{scratch_of<u64>(views, ctx, n * plan.view_words, s), plan.view_words};
        lifted::Multi m = multi_of(c);
        if (axioms)
        {
            // the views and derived words of every parent (the rows past a live count are absent)
            const u64* live = nullptr;
            if (rows_dev)
            {
                auto* l = scratch_of<u64>(live_rows, ctx, 1, s);
                check(detail::launch_widen_count(rows_dev, l, s), "launch_widen_count");
                live = l;
            }
            closure.run(p.data, p.stride, in.words, n, ids + c.first, v.data, v.words, der,
                        dctl() + k_axioms_refused, s, 0, live);
        }
        else
            check(lifted::launch_view_multi(m, p, v, s), "launch_view_multi");
        views_chunk = static_cast<i64>(&c - chunks.data());
        if (views_only)
            return;
        auto* cnt = scratch_of<u32>(counts, ctx, nseg, s);
        auto* sg = static_cast<u32*>(seg.data()) + c.seg_base;
        check(cudaMemsetAsync(cnt, 0, nseg * sizeof(u32), s), "cudaMemsetAsync");
        const lifted::SchemaSet fixed = plan.set(opt.witness_pruning, opt.canonical_order, false);
        const lifted::SchemaSet fc = plan.set(opt.witness_pruning, opt.canonical_order, true);
        // the OW groups concurrently
        const auto groups = static_cast<u32>(plan.ows.size());
        u32* numeric_error = slots ? dctl() + k_numeric : nullptr;
        fan.fork(s, groups);
        for (u32 gi = 0; gi < groups; ++gi)
        {
            m.ow = plan.ows[gi];
            if (slots)
            {
                check(numeric::launch_count_multi(m, p, v, opt.witness_pruning, opt.canonical_order, cnt,
                                                  m.num_schemas, numeric_error, fan.lane(s, gi)),
                      "numeric count");
                continue;
            }
            if (fixed.count)
                check(lifted::launch_count_multi(m, p, v, fixed, cnt, fan.lane(s, gi)), "launch_count_multi");
            if (fc.count && m.ow <= lifted::k_max_fc_ow)
                check(lifted::launch_count_multi(m, p, v, fc, cnt, fan.lane(s, gi)), "launch_count_multi (fc)");
        }
        fan.join(s, groups);
        const u64 stb = lifted::scan_temp_bytes(nseg);
        check(lifted::launch_scan(cnt, sg, nseg, scan.ensure(ctx, stb, s), stb, s), "launch_scan");
    }

    u64 count_multi()
    {
        u32* d = reset_ctl();
        check(lifted::launch_check_multi(static_cast<const u32*>(limits.data()), plan.instances, ids,
                                         opt.validate ? in.data : nullptr, stride, in.words, in.rows, d + k_bad_id,
                                         d + k_bad_row, s),
              "launch_check_multi");
        if (slots)
            convert_input();
        make_chunks(plan.view_words, plan.num_schemas);
        u64 nseg = 0;
        for (Chunk& c : chunks)
        {
            c.seg_base = nseg;
            nseg += c.rows * plan.num_schemas + 1;
        }
        (void)scratch_of<u32>(seg, ctx, nseg, s);
        auto* tot = static_cast<u32*>(totals.data());
        for (usize k = 0; k < chunks.size(); ++k)
        {
            prepare_multi(chunks[k], false);
            const u32* kept = static_cast<const u32*>(seg.data()) + chunks[k].seg_base;
            copy_pinned(tot + k, kept + chunks[k].rows * plan.num_schemas, sizeof(u32), cudaMemcpyDeviceToHost, s);
        }
        segs_kept = true;
        copy_pinned(hctl(), d, k_ctl_words * sizeof(u32), cudaMemcpyDeviceToHost, s);
        wait(s, "the number of successors");
        throw_bad_rows();
        if (hctl()[k_numeric])
            throw std::overflow_error(k_not_int32);
        sum_chunks();
        return total;
    }

    /// The sort scratch of a canonical write over Multi's plan whose longest chunk (or bounded batch) has `rows` rows
    /// of L label words.
    [[nodiscard]] u32* sort_scratch(u64 rows, u32 L)
    {
        if (!opt.canonical_order || !plan.w[opt.witness_pruning ? 0 : 1][0].sorts || !rows)
            return nullptr;
        return static_cast<u32*>(sort.ensure(ctx, rows * L * sizeof(u32), s));
    }

    /// Numeric tables: the labels and successor rows of chunk c's counts through the numeric kernels.
    void launch_write_numeric(const Chunk& c, const u32* sg, const lifted::Labels& lab,
                              const lifted::SuccessorRows& rows, u32 atoms)
    {
        const lifted::Parents p = parents_of(c);
        const lifted::Views v{static_cast<u64*>(views.data()), plan.view_words};
        lifted::Multi m = multi_of(c);
        const auto groups = static_cast<u32>(plan.ows.size());
        u32* numeric_error = dctl() + k_numeric;
        fan.fork(s, groups);
        for (u32 gi = 0; gi < groups; ++gi)
        {
            m.ow = plan.ows[gi];
            check(numeric::launch_write_multi(m, p, v, opt.witness_pruning, opt.canonical_order, sg, lab, rows, atoms,
                                              numeric_error, fan.lane(s, gi)),
                  "numeric write");
        }
        fan.join(s, groups);
    }

    /// Numeric tables: the derived words, goal flags and rows in the CPU encoding of the successor rows [0, n) in the
    /// device's format (`device_rows`, row_words wide, the outputs' atom words first). `live` (may be null): a device
    /// word that is 0 for an invalid batch, whose goal flags stay zero.
    void finish_numeric_rows(rl::Expansion& out, u64 n, const u64* device_rows, u32 row_words, const u32* live)
    {
        if (!n || !device_rows)
            return;
        const i32* sid = successor_instances(nullptr, n);
        u64* der = nullptr;
        u32 dw = 0;
        if (axioms && (out.derived || out.goal))
        {
            dw = out.derived ? out.derived_words : closure.words;
            der = out.derived ? out.derived : scratch_of<u64>(succ_derived, ctx, n * dw, s);
            close_successors(device_rows, row_words, out.words, sid, n, der, dw);
        }
        if (out.goal)
        {
            check(cudaMemsetAsync(out.goal, 0, n, s), "cudaMemsetAsync");
            check(numeric::launch_goals_multi(dt->device_views(), plan.instances, sid, device_rows, row_words,
                                              out.words, n, der, dw, out.goal, live, s),
                  "numeric goals");
        }
        if (out.succ)
            check(numeric::launch_convert_multi(dt->device_views(), plan.instances, sid, device_rows, row_words,
                                                out.words, out.succ, out.words + out.numeric_words, out.words, n,
                                                false, s),
                  "numeric output");
    }

    /// write() of a numeric Multi table: the successors in the device's format in numeric_out, then
    /// finish_numeric_rows.
    void write_multi_numeric(rl::Expansion& out)
    {
        u32* d = dctl();
        check(cudaMemsetAsync(d + k_words_needed, 0, 2 * sizeof(u32), s), "cudaMemsetAsync");
        const u32 W = out.words, row_words = W + slots, S = plan.num_schemas, L = label_columns(out);
        u64 widest = 0;
        for (const Chunk& c : chunks)
            widest = std::max(widest, c.total);
        u32* sc = sort_scratch(widest, L);
        if (out.offsets && chunks.empty())
            check(cudaMemsetAsync(out.offsets, 0, sizeof(i32), s), "cudaMemsetAsync");
        const u64 n = std::min(total, out.capacity);
        if (out.derived && out.derived_words && n)
            check(cudaMemsetAsync(out.derived, 0, n * out.derived_words * sizeof(u64), s), "cudaMemsetAsync");
        u64* device_rows = (out.succ || out.goal || out.derived) && n
                               ? scratch_of<u64>(numeric_out, ctx, n * row_words, s)
                               : nullptr;
        // the last chunk first: count() left its views
        for (usize ci = chunks.size(); ci-- > 0;)
        {
            const Chunk& c = chunks[ci];
            if (!segs_kept)
                prepare_multi(c, false);
            else if (views_chunk != static_cast<i64>(ci))
                prepare_multi(c, true);
            const u64 base = c.base;
            const u64 cap = base < out.capacity ? std::min(out.capacity - base, c.total) : 0;
            lifted::SuccessorRows rows;
            rows.words = device_rows && cap ? device_rows + base * row_words : nullptr;
            rows.hash = out.succ_hash && cap ? out.succ_hash + base : nullptr;
            rows.noop = out.noop && cap ? out.noop + base : nullptr;
            rows.out_words = row_words;
            rows.words_needed = d + k_words_needed;
            lifted::Labels lab;
            lab.binding = out.binding ? reinterpret_cast<u32*>(out.binding) + base * L : nullptr;
            lab.schema = out.schema ? reinterpret_cast<u32*>(out.schema) + base : nullptr;
            lab.parent = out.parent ? reinterpret_cast<u32*>(out.parent) + base : nullptr;
            lab.capacity = cap;
            lab.label_width = L;
            lab.parent_base = static_cast<u32>(c.first);
            lab.scratch = sc;
            lab.scratch_rows = sc ? c.total : 0;
            lab.scratch_indexed = 1;
            lab.error = d + k_error;
            const auto* sg = static_cast<const u32*>(seg.data()) + c.seg_base;
            launch_write_numeric(c, sg, lab, rows, W);
            if (out.offsets)
                check(lifted::launch_state_offsets(sg, S, c.rows, base, out.offsets + c.first, s),
                    "launch_state_offsets");
        }
        finish_numeric_rows(out, n, device_rows, row_words, nullptr);
        finish_write(out, 0);
    }

    void write_multi(rl::Expansion& out, const RowMap* map)
    {
        if (slots)
        {
            write_multi_numeric(out);  // (a mapped write of a numeric table goes through write_mapped)
            return;
        }
        u32* d = dctl();
        check(cudaMemsetAsync(d + k_words_needed, 0, 2 * sizeof(u32), s), "cudaMemsetAsync");
        const u32 W = out.words, S = plan.num_schemas;
        // the successor rows' stride: a mapped write goes into a larger batch's rows, which in a suite with numeric
        // domains hold numeric words behind the atom words (zero here: this table has none)
        const u32 row_words = W + out.numeric_words;
        // mapped: the labels in scratch at the table's label width (the put widens them at the batch rows)
        const u32 L = map ? std::max<u32>(1, table->label_width()) : label_columns(out);
        u64 widest = 0;
        for (const Chunk& c : chunks)
            widest = std::max(widest, c.total);
        u32* sc = sort_scratch(widest, L);
        if (out.offsets && chunks.empty() && !map)
            check(cudaMemsetAsync(out.offsets, 0, sizeof(i32), s), "cudaMemsetAsync");
        // derived words: those of instances without axioms are zero, the others' successor_axioms() below sets (a
        // mapped write leaves the larger batch's other rows to the caller, which zeroes them)
        if (out.derived && out.derived_words && !map && std::min(total, out.capacity))
            check(cudaMemsetAsync(out.derived, 0, std::min(total, out.capacity) * out.derived_words * sizeof(u64), s),
                  "cudaMemsetAsync");
        const lifted::SchemaSet fixed = plan.set(opt.witness_pruning, opt.canonical_order, false);
        const lifted::SchemaSet fc = plan.set(opt.witness_pruning, opt.canonical_order, true);
        // the last chunk first: count() left its views
        for (usize ci = chunks.size(); ci-- > 0;)
        {
            const Chunk& c = chunks[ci];
            if (!segs_kept)
                prepare_multi(c, false);
            else if (views_chunk != static_cast<i64>(ci))
                prepare_multi(c, true);
            const u64 base = c.base;
            // the rows labeled here: the chunk's below the capacity at its first successor, or (mapped) all of them
            const u64 cap = map ? c.total : base < out.capacity ? std::min(out.capacity - base, c.total) : 0;
            lifted::SuccessorRows rows;
            rows.words = out.succ && cap ? (map ? out.succ : out.succ + base * row_words) : nullptr;
            rows.hash = out.succ_hash && cap ? (map ? out.succ_hash : out.succ_hash + base) : nullptr;
            rows.noop = out.noop && cap ? (map ? out.noop : out.noop + base) : nullptr;
            rows.out_words = row_words;
            rows.words_needed = d + k_words_needed;
            // the successors after the labels, by launch_put_multi: the widest instance's long segments do not
            // bound the launch; the labels it reads are the caller's or scratch
            const bool defer = map || rows.words;
            rows.deferred = defer ? 1 : 0;
            lifted::Labels lab;
            lab.binding = !map && out.binding ? reinterpret_cast<u32*>(out.binding) + base * L
                          : defer             ? scratch_of<u32>(t_binding, ctx, cap * L, s)
                                              : nullptr;
            lab.schema = !map && out.schema ? reinterpret_cast<u32*>(out.schema) + base
                         : defer            ? scratch_of<u32>(t_schema, ctx, cap, s)
                                            : nullptr;
            lab.parent = !map && out.parent ? reinterpret_cast<u32*>(out.parent) + base
                         : defer            ? scratch_of<u32>(t_parent, ctx, cap, s)
                                            : nullptr;
            lab.capacity = cap;
            lab.label_width = L;
            lab.parent_base = static_cast<u32>(c.first);
            lab.scratch = sc;
            lab.scratch_rows = sc ? c.total : 0;
            lab.scratch_indexed = 1;
            lab.error = d + k_error;
            const lifted::Parents p = parents_of(c);
            const lifted::Views v{static_cast<u64*>(views.data()), plan.view_words};
            const auto* sg = static_cast<const u32*>(seg.data()) + c.seg_base;
            // the launches (row groups by OW and bucket) concurrently
            lifted::Multi m = multi_of(c);
            const auto& launches = plan.launches(launch);
            const auto groups = static_cast<u32>(launches.size());
            fan.fork(s, groups);
            for (u32 gi = 0; gi < groups; ++gi)
            {
                const detail::TableLaunch::Launch& l = launches[gi];
                m.ow = l.ow;
                m.words_lo = l.lo;
                m.words_hi = l.hi;
                if (fixed.count)
                    check(lifted::launch_write_multi(m, p, v, fixed, sg, lab, rows, l.wb, fan.lane(s, gi)),
                          "launch_write_multi");
                if (fc.count && l.ow <= lifted::k_max_fc_ow)
                    check(lifted::launch_write_multi(m, p, v, fc, sg, lab, rows, l.wb, fan.lane(s, gi)),
                          "launch_write_multi (fc)");
            }
            fan.join(s, groups);
            if (defer)
            {
                // every row of the chunk in one launch, with its goal flag (mapped: at its batch row, with its labels)
                lifted::PutRows to;
                if (map)
                {
                    to.rows = map->rows;
                    to.batch_offsets = map->batch_offsets;
                    to.capacity = out.capacity;
                    to.binding = reinterpret_cast<u32*>(out.binding);
                    to.label_width = out.label_width;
                    to.schema = reinterpret_cast<u32*>(out.schema);
                    to.parent = reinterpret_cast<u32*>(out.parent);
                }
                // the goal flags (with axioms: successor_axioms(), over the successors' derived words)
                to.goal = out.goal && rows.words && !axioms ? (map ? out.goal : out.goal + base) : nullptr;
                check(lifted::launch_put_multi(m, p, sg, lab, rows, to, c.total, s), "launch_put_multi");
            }
            if (out.offsets && !map)
                check(lifted::launch_state_offsets(sg, S, c.rows, base, out.offsets + c.first, s), "launch_state_offsets");
        }
        successor_axioms(out, map, map ? out.capacity : std::min(total, out.capacity));
        finish_write(out, 0);
    }

    /// Axioms (Multi): the derived words (out.derived) and goal flags (out.goal) of the successor rows [0, n) of
    /// out.succ from their instances' axioms, each row's instance its parent's (the chunks' segment offsets; mapped:
    /// at the batch rows of `map`). Rows that are no successor of the batch keep their derived words and goal flags
    /// (unmapped: their goal flags are zeroed). Stream-ordered on s: capturable.
    void successor_axioms(const rl::Expansion& out, const RowMap* map, u64 n)
    {
        if (!axioms || n == 0 || !out.succ || !(out.derived || out.goal))
            return;
        const u32 W = out.words;
        const i32* sid = successor_instances(map, n);
        const u32 dw = out.derived ? out.derived_words : closure.words;
        u64* der = out.derived ? out.derived : scratch_of<u64>(succ_derived, ctx, n * dw, s);
        const u32 row_words = W + out.numeric_words;
        close_successors(out.succ, row_words, W, sid, n, der, dw);
        if (!out.goal)
            return;
        if (!map)
            check(cudaMemsetAsync(out.goal, 0, n, s), "cudaMemsetAsync");
        check(detail::launch_goal_rows_derived_multi(dt->device_views(), plan.instances, sid, out.succ, row_words,
            W, n, der, dw,
                                                     out.goal, s),
              "launch_goal_rows_derived_multi");
    }

    /// The instance of every successor row below n, its parent's (Multi, after the counts; -1: no successor of the
    /// batch; mapped: at the batch rows of `map`).
    const i32* successor_instances(const RowMap* map, u64 n)
    {
        auto* sid = scratch_of<i32>(succ_ids, ctx, n, s);
        check(cudaMemsetAsync(sid, 0xFF, n * sizeof(i32), s), "cudaMemsetAsync");
        const auto* sg = static_cast<const u32*>(seg.data());
        for (const Chunk& c : chunks)
            check(detail::launch_successor_ids(sg + c.seg_base, plan.num_schemas, c.rows, c.base, ids + c.first,
                                               map ? map->rows + c.first : nullptr, map ? map->batch_offsets : nullptr,
                                               n, sid, s),
                  "launch_successor_ids");
        return sid;
    }

    /// The derived words (dw each) of successor rows of `words` atom words, `row_stride` apart, from the axioms of
    /// their instances, in chunks of views within the view budget.
    void close_successors(const u64* rows, u64 row_stride, u32 words, const i32* sid, u64 n, u64* der, u32 dw)
    {
        const u64 per = std::max<u64>(1, k_view_budget / std::max<u64>(8, plan.view_words * 8));
        auto* v = scratch_of<u64>(succ_views, ctx, std::min(per, n) * plan.view_words, s);
        for (u64 b = 0; b < n; b += per)
            closure.run(rows + b * row_stride, row_stride, words, std::min(per, n - b), sid + b, v, plan.view_words,
                        der + b * dw, dctl() + k_axioms_refused, s, dw);
    }

    /// The counted batch's CSR offsets (Multi: from the kept segment offsets).
    void offsets_multi(i32* out)
    {
        if (chunks.empty())
            check(cudaMemsetAsync(out, 0, sizeof(i32), s), "cudaMemsetAsync");
        for (const Chunk& c : chunks)
        {
            if (!segs_kept)
                prepare_multi(c, false);
            check(lifted::launch_state_offsets(static_cast<const u32*>(seg.data()) + c.seg_base, plan.num_schemas, c.rows,
                                               c.base, out + c.first, s),
                  "launch_state_offsets");
        }
        segs_kept = true;
    }

    // ------------------------------------------------------------------------------------------ asynchronous
    /// Whether numeric rows of `words` atom words are wider than the numeric kernels hold.
    [[nodiscard]] bool wide_numeric(u32 words) const { return slots && lifted::wide_row(words + slots); }

    [[nodiscard]] std::string async_unsupported(u64 rows, const rl::ExpandOptions& o, u32 words) const
    {
        const std::string wide = "numeric states of more than " + std::to_string(lifted::k_max_words) +
                                 " words are expanded on the host";
        switch (mode)
        {
            case Mode::Host:
                return wide_numeric(words ? words : table->words())
                           ? wide
                           : "the device kernels cannot run the table's instance, which is expanded on the host: " +
                                 apart;
            case Mode::PerInstance: return "the table's instances are expanded apart: " + apart;
            case Mode::Single:
                if (wide_numeric(words ? words : table->words()))
                    return wide;
                if (!gen->async_capable(o.witness_pruning) || gen->missing_flag())
                    return "schemas or axioms of the task run on the CPU";
                return rows > chunk_limit(gen->view_words(), gen->num_schemas()) ? "the batch needs several chunks of views"
                                                                                   : "";
            case Mode::Multi:
                if (wide_numeric(words ? words : table->words()))
                    return wide;
                return rows > chunk_limit(plan.view_words, plan.num_schemas) ? "the batch needs several chunks of views" : "";
        }
        return "";
    }

    /// expand_async after the checks: the batch as one chunk, its total, overflow and validation kept on the device.
    void expand_async(rl::Expansion& out, u32* status)
    {
        u32* d = reset_ctl();
        chunks.clear();
        host_states.clear();
        if (in.rows)
            chunks.push_back({0, in.rows, 0, 0});
        const bool single = mode == Mode::Single;
        const u32 S = single ? gen->num_schemas() : plan.num_schemas;
        if (single)
        {
            if (ids)
                check(lifted::launch_check_ids(ids, 1, in.rows, d + k_bad_id, s, rows_dev), "launch_check_ids");
            const u32 limit = table->task(0)->atoms().fluent_slots();
            if (opt.validate && in.rows && static_cast<u64>(in.words) * 64 > limit)
                check(lifted::launch_check_rows(in.data, stride, in.words, in.rows, limit, d + k_bad_row, s, rows_dev),
                      "launch_check_rows");
        }
        else
            check(lifted::launch_check_multi(static_cast<const u32*>(limits.data()), plan.instances, ids,
                                             opt.validate ? in.data : nullptr, stride, in.words, in.rows, d + k_bad_id,
                                             d + k_bad_row, s, rows_dev),
                  "launch_check_multi");
        // rows past the total stay zero rows, whose goal flags and derived words the evaluations below compute
        if (out.succ && out.capacity)
            check(cudaMemsetAsync(out.succ, 0, out.capacity * (out.words + out.numeric_words) * sizeof(u64), s),
                  "cudaMemsetAsync");
        if (chunks.empty())
        {
            check(cudaMemsetAsync(out.offsets, 0, sizeof(i32), s), "cudaMemsetAsync");
            check(cudaMemsetAsync(status, 0, sizeof(u32), s), "cudaMemsetAsync");
            if (out.derived && out.capacity)
                check(cudaMemsetAsync(out.derived, 0, out.capacity * out.derived_words * sizeof(u64), s), "cudaMemsetAsync");
            if (out.goal && out.capacity)
                check(cudaMemsetAsync(out.goal, 0, out.capacity, s), "cudaMemsetAsync");
            return;
        }
        const Chunk& c = chunks[0];
        const u32* sg = nullptr;
        if (slots)
            convert_input();
        if (single)
        {
            prepare_single(c, false);
            sg = gen->seg_offsets();
        }
        else
        {
            (void)scratch_of<u32>(seg, ctx, c.rows * S + 1, s);
            prepare_multi(c, false);
            sg = static_cast<const u32*>(seg.data());
        }
        check(lifted::launch_expansion_status(sg + c.rows * S, out.capacity, d + k_bad_id, d + k_bad_row, d + k_live,
                                              status, s),
              "launch_expansion_status");
        if (slots)
            check(numeric::launch_status(single ? gen->numeric_error() : d + k_numeric, d + k_live, status, s),
                  "numeric status");
        if (slots && single)
            write_single_numeric_async(out, d);
        else if (slots)
            write_multi_numeric_async(out, d, sg);
        else if (single)
            write_single_async(out, d);
        else
            write_multi_async(out, d, sg);
        check(lifted::launch_state_offsets(sg, S, c.rows, 0, out.offsets, s), "launch_state_offsets");
        check(lifted::launch_expansion_written(d + k_words_needed, d + k_error, status, s), "launch_expansion_written");
    }

    /// The labels of an asynchronous write: the caller's arrays at the capacity, nothing written unless the batch is
    /// valid (k_live).
    lifted::Labels async_labels(const rl::Expansion& out, u32* d, u32 L, u32* sc) const
    {
        lifted::Labels lab;
        lab.binding = reinterpret_cast<u32*>(out.binding);
        lab.schema = reinterpret_cast<u32*>(out.schema);
        lab.parent = reinterpret_cast<u32*>(out.parent);
        lab.capacity = out.capacity;
        lab.label_width = L;
        lab.parent_base = 0;
        lab.scratch = sc;
        lab.scratch_rows = sc ? out.capacity : 0;
        lab.scratch_indexed = 1;
        lab.error = d + k_error;
        lab.live = d + k_live;
        return lab;
    }

    /// The numeric writes of an asynchronous expansion go to numeric_out, the whole capacity in the device's format,
    /// zero where nothing is written (rows past the total; every row of an invalid batch).
    u64* bounded_device_rows(const rl::Expansion& out, u32 row_words)
    {
        const u64 n = out.capacity;
        if (!n || !(out.succ || out.goal || out.derived))
            return nullptr;
        auto* rows = scratch_of<u64>(numeric_out, ctx, n * row_words, s);
        check(cudaMemsetAsync(rows, 0, n * row_words * sizeof(u64), s), "cudaMemsetAsync");
        return rows;
    }

    void write_single_numeric_async(rl::Expansion& out, u32* d)
    {
        const Task& task = *table->task(0);
        const u32 W = out.words + slots, L = out.binding ? out.label_width : gen->label_width();
        const u64 n = out.capacity;
        u32* sc = nullptr;
        if (opt.canonical_order && gen->sorts(opt.witness_pruning) && n)
            sc = static_cast<u32*>(sort.ensure(ctx, n * L * sizeof(u32), s));
        u64* rows = bounded_device_rows(out, W);
        gen->write(async_labels(out, d, L, sc), rows, W, d + k_words_needed, out.succ_hash, out.noop);
        if (out.derived && n)
            gen->derived_rows(rows, W, W, n, out.derived, out.derived_words);
        if (out.goal && n)
        {
            if (out.derived && out.derived_words && task.compiled().goal.uses_derived)
            {
                const lifted::Parents p{rows, W, out.words, static_cast<u32>(n), out.derived, out.derived_words};
                check(numeric::launch_goals(gen->view(), p, nullptr, nullptr, n, out.goal, s), "numeric goals");
            }
            else
                gen->goal_flags(rows, W, W, n, nullptr, n, out.goal);
        }
        if (out.succ && n)
            check(numeric::launch_convert(gen->view(), rows, W, out.words, out.succ,
                out.words + out.numeric_words, out.words,
                                          n, false, s),
                  "numeric output");
    }

    void write_multi_numeric_async(rl::Expansion& out, u32* d, const u32* sg)
    {
        const Chunk& c = chunks[0];
        const u32 W = out.words, row_words = W + slots, L = label_columns(out);
        const u64 n = out.capacity;
        u32* sc = sort_scratch(n, L);
        // the rows past the total: zero derived words and goal flags
        if (out.derived && out.derived_words && n)
            check(cudaMemsetAsync(out.derived, 0, n * out.derived_words * sizeof(u64), s), "cudaMemsetAsync");
        if (out.goal && n)
            check(cudaMemsetAsync(out.goal, 0, n, s), "cudaMemsetAsync");
        u64* device_rows = bounded_device_rows(out, row_words);
        lifted::SuccessorRows rows;
        rows.words = device_rows;
        rows.hash = n ? out.succ_hash : nullptr;
        rows.noop = n ? out.noop : nullptr;
        rows.out_words = row_words;
        rows.words_needed = d + k_words_needed;
        launch_write_numeric(c, sg, async_labels(out, d, L, sc), rows, W);
        finish_numeric_rows(out, n, device_rows, row_words, d + k_live);
    }

    void write_single_async(rl::Expansion& out, u32* d)
    {
        const Task& task = *table->task(0);
        const u32 W = out.words, L = out.binding ? out.label_width : gen->label_width();
        const u64 n = out.capacity;
        u32* sc = nullptr;
        if (opt.canonical_order && gen->sorts(opt.witness_pruning) && n)
            sc = static_cast<u32*>(sort.ensure(ctx, n * L * sizeof(u32), s));
        gen->write(async_labels(out, d, L, sc), out.succ, W, d + k_words_needed, out.succ_hash, out.noop);
        if (out.derived && n)
            gen->derived_rows(out.succ, W, W, n, out.derived, out.derived_words);
        if (!out.goal || !n)
            return;
        if (out.derived && out.derived_words && task.compiled().goal.uses_derived)
            check(lifted::launch_goal_rows_derived(gen->view(), out.succ, W, n, out.derived, out.derived_words, out.goal, s),
                  "launch_goal_rows_derived");
        else if (!task.compiled().goal.uses_derived)
            check(lifted::launch_goal_rows(gen->view(), out.succ, W, n, nullptr, out.goal, s), "launch_goal_rows");
        else
            gen->goal_flags(out.succ, W, W, n, nullptr, n, out.goal);
    }

    void write_multi_async(rl::Expansion& out, u32* d, const u32* sg)
    {
        const Chunk& c = chunks[0];
        const u32 W = out.words, L = label_columns(out);
        const u64 n = out.capacity;
        u32* sc = sort_scratch(n, L);
        // the rows past the total: zero derived words and goal flags
        if (out.derived && out.derived_words && n)
            check(cudaMemsetAsync(out.derived, 0, n * out.derived_words * sizeof(u64), s), "cudaMemsetAsync");
        if (out.goal && n)
            check(cudaMemsetAsync(out.goal, 0, n, s), "cudaMemsetAsync");
        lifted::SuccessorRows rows;
        rows.words = n ? out.succ : nullptr;
        rows.hash = n ? out.succ_hash : nullptr;
        rows.noop = n ? out.noop : nullptr;
        rows.out_words = W;
        rows.words_needed = d + k_words_needed;
        const bool defer = rows.words != nullptr;
        rows.deferred = defer ? 1 : 0;
        lifted::Labels lab = async_labels(out, d, L, sc);
        if (defer)
        {
            lab.binding = out.binding ? lab.binding : scratch_of<u32>(t_binding, ctx, n * L, s);
            lab.schema = out.schema ? lab.schema : scratch_of<u32>(t_schema, ctx, n, s);
            lab.parent = out.parent ? lab.parent : scratch_of<u32>(t_parent, ctx, n, s);
        }
        const lifted::SchemaSet fixed = plan.set(opt.witness_pruning, opt.canonical_order, false);
        const lifted::SchemaSet fc = plan.set(opt.witness_pruning, opt.canonical_order, true);
        const lifted::Parents p = parents_of(c);
        const lifted::Views v{static_cast<u64*>(views.data()), plan.view_words};
        lifted::Multi m = multi_of(c);
        const auto& launches = plan.launches(launch);
        const auto groups = static_cast<u32>(launches.size());
        fan.fork(s, groups);
        for (u32 gi = 0; gi < groups; ++gi)
        {
            const detail::TableLaunch::Launch& l = launches[gi];
            m.ow = l.ow;
            m.words_lo = l.lo;
            m.words_hi = l.hi;
            if (fixed.count)
                check(lifted::launch_write_multi(m, p, v, fixed, sg, lab, rows, l.wb, fan.lane(s, gi)), "launch_write_multi");
            if (fc.count && l.ow <= lifted::k_max_fc_ow)
                check(lifted::launch_write_multi(m, p, v, fc, sg, lab, rows, l.wb, fan.lane(s, gi)),
                      "launch_write_multi (fc)");
        }
        fan.join(s, groups);
        if (defer)
        {
            lifted::PutRows to;
            to.goal = axioms ? nullptr : out.goal;
            check(lifted::launch_put_multi(m, p, sg, lab, rows, to, n, s), "launch_put_multi");
        }
        // axioms: the derived words and goal flags of every row below the capacity (past the total: zero)
        successor_axioms(out, nullptr, n);
    }

    // ------------------------------------------------------------------------------------------ Host
    /// Whether the batch in `in` is expanded on the host: an instance the device kernels cannot run, or numeric rows
    /// wider than the numeric kernels hold.
    [[nodiscard]] bool host_batch() const
    {
        if (mode == Mode::Host)
            return true;
        return (mode == Mode::Single || mode == Mode::Multi) && wide_numeric(in.words);
    }

    /// rl::expand of the host's copy of the batch on the host's threads (bit for bit the single-threaded call's).
    void expand_host(rl::Expansion& e)
    {
        if (!pool)
            pool = std::make_unique<ThreadPool>(std::max<u32>(1, std::thread::hardware_concurrency()));
        const u32 RW = in.words + in.numeric_words;
        rl::expand(*table, rl::StateBatchView{h_rows.data(), in.rows, in.words, RW, in.numeric_words},
                   ids ? h_ids.data() : nullptr, e, opt, *pool, pool_scratch);
    }

    u64 count_host()
    {
        const u64 n = in.rows;
        const u32 RW = in.words + in.numeric_words;
        h_rows.resize(n * RW);
        h_ids.resize(ids ? n : 0);
        const HostWait batch("a batch that is expanded on the host");
        batch.copy_2d(h_rows.data(), RW * sizeof(u64), in.data, stride * sizeof(u64), RW * sizeof(u64), n,
                      cudaMemcpyDeviceToHost, s);
        if (ids)
            batch.copy(h_ids.data(), ids, n * sizeof(i32), cudaMemcpyDeviceToHost, s);
        batch.stream(s);
        rl::Expansion e;
        e.words = std::max<u32>(1, in.words);
        e.numeric_words = in.numeric_words;
        e.label_width = std::max<u32>(1, table->label_width());
        h_offsets.resize(n + 1);
        e.offsets = h_offsets.data();
        expand_host(e);
        total = e.total;
        chunks.clear();
        return total;
    }

    void offsets_host(i32* out)
    {
        const HostWait wait("the offsets' upload");  // (a pageable source)
        wait.copy(out, h_offsets.data(), h_offsets.size() * sizeof(i32), cudaMemcpyHostToDevice, s);
        wait.stream(s);
    }

    /// The host expansion at out's widths, copied up to out's arrays.
    void write_host(rl::Expansion& out)
    {
        const u64 n = std::min(total, out.capacity);
        const u32 RW = out.words + out.numeric_words, L = label_columns(out);
        std::vector<u64> succ(out.succ ? n * RW : 0);
        std::vector<i32> parent(out.parent ? n : 0), schema(out.schema ? n : 0), binding(out.binding ? n * L : 0);
        std::vector<u8> goal(out.goal ? n : 0);
        std::vector<u64> derived(out.derived ? n * out.derived_words : 0), hashes(out.succ_hash ? n : 0);
        std::vector<u8> noops(out.noop ? n : 0);
        rl::Expansion e;
        e.capacity = n;
        e.words = out.words;
        e.numeric_words = out.numeric_words;
        e.label_width = L;
        e.succ = out.succ ? succ.data() : nullptr;
        e.parent = out.parent ? parent.data() : nullptr;
        e.schema = out.schema ? schema.data() : nullptr;
        e.binding = out.binding ? binding.data() : nullptr;
        e.goal = out.goal ? goal.data() : nullptr;
        e.derived = out.derived ? derived.data() : nullptr;
        e.derived_words = out.derived_words;
        e.succ_hash = out.succ_hash ? hashes.data() : nullptr;
        e.noop = out.noop ? noops.data() : nullptr;
        e.offsets = out.offsets ? h_offsets.data() : nullptr;
        expand_host(e);
        const HostWait sources("the host expansion's upload");  // (pageable)
        auto up = [&](void* dst, const void* src, u64 bytes)
        {
            if (dst)
                sources.copy(dst, src, bytes, cudaMemcpyHostToDevice, s);
        };
        up(out.succ, succ.data(), succ.size() * sizeof(u64));
        up(out.parent, parent.data(), parent.size() * sizeof(i32));
        up(out.schema, schema.data(), schema.size() * sizeof(i32));
        up(out.binding, binding.data(), binding.size() * sizeof(i32));
        up(out.goal, goal.data(), goal.size());
        up(out.derived, derived.data(), derived.size() * sizeof(u64));
        up(out.offsets, h_offsets.data(), h_offsets.size() * sizeof(i32));
        up(out.succ_hash, hashes.data(), hashes.size() * sizeof(u64));
        up(out.noop, noops.data(), noops.size());
        sources.stream(s);
        out.total = e.total;
        out.generated = e.total;
        out.words_needed = e.words_needed;
    }

    // ------------------------------------------------------------------------------------------ PerInstance
    DeviceExpander& sub(u32 i)
    {
        if (!subs[i])
        {
            subs[i] = std::make_unique<DeviceExpander>(ctx, rl::TaskTable::single(table->task(i)), s);
            subs[i]->set_chunk_rows(chunk_rows);
        }
        return *subs[i];
    }

    u64 count_parts()
    {
        const u32 I = table->size();
        const u64 n = in.rows;
        // the task ids on the host: the rows' grouping by instance
        host_ids.resize(n);
        const HostWait task_ids("the task ids of instances that are expanded apart");
        task_ids.copy(host_ids.data(), ids, n * sizeof(i32), cudaMemcpyDeviceToHost, s);
        task_ids.stream(s);
        table->check_task_ids(host_ids.data(), n);
        // rows with bits past their instance's atom slots
        if (opt.validate && n)
        {
            std::vector<u32> lim(I);
            for (u32 i = 0; i < I; ++i)
                lim[i] = table->task(i)->atoms().fluent_slots();
            auto* dl = scratch_of<u32>(part_limits, ctx, I, s);
            const HostWait errors("invalid rows");
            errors.copy(dl, lim.data(), I * sizeof(u32), cudaMemcpyHostToDevice, s);
            u32* d = reset_ctl();
            check(lifted::launch_check_multi(dl, I, ids, in.data, stride, in.words, n, d + k_bad_id, d + k_bad_row, s),
                  "launch_check_multi");
            errors.copy(hctl(), d, k_ctl_words * sizeof(u32), cudaMemcpyDeviceToHost, s);
            errors.stream(s);
            throw_bad_rows();
        }
        // parts: the rows of each instance, in batch order, gathered into consecutive positions
        std::vector<u64> per(I, 0);
        for (u64 r = 0; r < n; ++r)
            ++per[static_cast<u32>(host_ids[r])];
        parts.clear();
        std::vector<u64> next(I, 0);
        u64 at = 0;
        for (u32 i = 0; i < I; ++i)
            if (per[i])
            {
                parts.push_back({i, at, per[i], 0, 0});
                next[i] = at;
                at += per[i];
            }
        std::vector<u32> idx(n);
        for (u64 r = 0; r < n; ++r)
            idx[next[static_cast<u32>(host_ids[r])]++] = static_cast<u32>(r);
        auto* di = scratch_of<u32>(index, ctx, n, s);
        auto* g = scratch_of<u64>(gathered, ctx, n * std::max<u32>(in.words + in.numeric_words, 1), s);
        if (n)
        {
            enqueue_upload(di, idx.data(), n * sizeof(u32), s);
            check(lifted::launch_gather_rows(in.data, stride, in.words + in.numeric_words, n, di, n, g, s), "launch_gather_rows");
        }
        rl::ExpandOptions o = opt;
        o.validate = false;  // validated above, against the batch's rows
        total = 0;
        for (Part& p : parts)
        {
            p.total = sub(p.instance).count(rl::StateBatchView{g + p.start * (in.words + in.numeric_words), p.rows, in.words,
                                                            in.words + in.numeric_words, table->task(p.instance)->numeric_words()}, nullptr, o);
            p.base = total;
            total += p.total;
        }
        chunks.clear();
        return total;
    }

    /// The batch's CSR offsets [rows + 1] into `out` from the parts' (part k's at toff + start + k).
    void batch_offsets_of(const i32* toff, i32* out)
    {
        const u64 n = in.rows;
        auto* cnt = scratch_of<u32>(row_counts, ctx, n + 1, s);
        check(cudaMemsetAsync(cnt, 0, (n + 1) * sizeof(u32), s), "cudaMemsetAsync");
        const auto* di = static_cast<const u32*>(index.data());
        for (usize k = 0; k < parts.size(); ++k)
            check(lifted::launch_part_counts(di + parts[k].start, toff + parts[k].start + k, parts[k].rows, cnt, s),
                  "launch_part_counts");
        const u64 stb = lifted::scan_temp_bytes(n + 1);
        check(lifted::launch_scan(cnt, reinterpret_cast<u32*>(out), n + 1, scan.ensure(ctx, stb, s), stb, s), "launch_scan");
    }

    void offsets_parts(i32* out)
    {
        auto* toff = scratch_of<i32>(t_offsets, ctx, in.rows + parts.size(), s);
        for (usize k = 0; k < parts.size(); ++k)
            sub(parts[k].instance).offsets(toff + parts[k].start + k);
        batch_offsets_of(toff, out);
    }

    /// Each instance's part expanded into scratch, then its rows put at their batch positions (mapped: at the rows of
    /// the larger batch, through map->rows).
    void write_parts(rl::Expansion& out, const RowMap* map)
    {
        const u32 W = out.words, RW = W + out.numeric_words, L = label_columns(out);
        const u64 n = in.rows, T = total;
        auto* ts = out.succ ? scratch_of<u64>(t_succ, ctx, T * std::max<u32>(RW, 1), s) : nullptr;
        auto* tsc = out.schema ? scratch_of<i32>(t_schema, ctx, T, s) : nullptr;
        auto* tb = out.binding ? scratch_of<i32>(t_binding, ctx, T * L, s) : nullptr;
        auto* th = out.succ_hash ? scratch_of<u64>(t_hash, ctx, T, s) : nullptr;
        auto* tn = out.noop ? scratch_of<u8>(t_noop, ctx, T, s) : nullptr;
        auto* tp = scratch_of<i32>(t_parent, ctx, T, s);
        auto* tg = out.goal ? scratch_of<u8>(t_goal, ctx, T, s) : nullptr;
        auto* toff = scratch_of<i32>(t_offsets, ctx, n + parts.size(), s);
        // each part's derived words at its own instance's width
        std::vector<u64> dbase(parts.size() + 1, 0);
        for (usize k = 0; k < parts.size(); ++k)
            dbase[k + 1] = dbase[k] + (out.derived ? parts[k].total * own_derived_words(parts[k].instance) : 0);
        auto* td = out.derived && dbase.back() ? scratch_of<u64>(t_derived, ctx, dbase.back(), s) : nullptr;
        u32 need = 0;
        for (usize k = 0; k < parts.size(); ++k)
        {
            const Part& p = parts[k];
            rl::Expansion e;
            e.capacity = p.total;
            e.words = W;
            e.numeric_words = table->task(p.instance)->numeric_words();
            e.label_width = L;
            e.succ = ts ? ts + p.base * RW : nullptr;
            e.parent = tp + p.base;
            e.schema = tsc ? tsc + p.base : nullptr;
            e.binding = tb ? tb + p.base * L : nullptr;
            e.goal = tg ? tg + p.base : nullptr;
            e.succ_hash = th ? th + p.base : nullptr;
            e.noop = tn ? tn + p.base : nullptr;
            e.derived_words = out.derived ? own_derived_words(p.instance) : 0;
            e.derived = td ? td + dbase[k] : nullptr;
            e.offsets = toff + p.start + k;
            sub(p.instance).write(e);
            need = std::max(need, e.words_needed);
        }
        // the batch's CSR offsets from the parts' counts (mapped: the larger batch's), then every part's rows to their
        // batch positions
        const auto* di = static_cast<const u32*>(index.data());
        const i32* go = map ? map->batch_offsets : nullptr;
        if (!map)
        {
            i32* o = out.offsets ? out.offsets : scratch_of<i32>(batch_offsets, ctx, n + 1, s);
            batch_offsets_of(toff, o);
            go = o;
        }
        for (usize k = 0; k < parts.size(); ++k)
        {
            const Part& p = parts[k];
            lifted::PartScatter x;
            x.rows = di + p.start;
            x.outer = map ? map->rows : nullptr;
            x.offsets = toff + p.start + k;
            x.batch_offsets = go;
            x.total = p.total;
            x.parent = tp + p.base;
            x.succ = ts ? ts + p.base * RW : nullptr;
            x.words = W + table->task(p.instance)->numeric_words();
            x.out_words = RW;
            x.schema = tsc ? tsc + p.base : nullptr;
            x.binding = tb ? tb + p.base * L : nullptr;
            x.label_width = L;
            x.out_label_width = L;
            x.goal = tg ? tg + p.base : nullptr;
            x.derived = td ? td + dbase[k] : nullptr;
            x.derived_words = out.derived ? own_derived_words(p.instance) : 0;
            x.out_derived_words = out.derived_words;
            x.out_derived = out.derived;
            x.capacity = out.capacity;
            x.out_succ = out.succ;
            x.out_schema = out.schema;
            x.out_binding = out.binding;
            x.out_parent = out.parent;
            x.out_goal = out.goal;
            x.hash = th ? th + p.base : nullptr;
            x.noop = tn ? tn + p.base : nullptr;
            x.out_hash = out.succ_hash;
            x.out_noop = out.noop;
            check(lifted::launch_part_scatter(x, s), "launch_part_scatter");
        }
        u32* d = dctl();
        check(cudaMemsetAsync(d + k_words_needed, 0, 2 * sizeof(u32), s), "cudaMemsetAsync");
        finish_write(out, need);
    }

    // ------------------------------------------------------------------------------------------ a part of a larger batch
    void offsets_single(i32* out)
    {
        if (chunks.empty())
            check(cudaMemsetAsync(out, 0, sizeof(i32), s), "cudaMemsetAsync");
        for (const Chunk& c : chunks)
        {
            if (!kept)
                prepare_single(c);
            check(lifted::launch_state_offsets(gen->seg_offsets(), gen->num_schemas(), c.rows, c.base, out + c.first, s),
                  "launch_state_offsets");
        }
    }

    /// Single's mapped write: the expansion into scratch at the table's widths (ChunkGenerator writes at its rows), then
    /// scattered to the batch rows, widened.
    /// write() into a larger batch through scratch: Single, Host and numeric Multi.
    void write_mapped(rl::Expansion& out, const RowMap& map)
    {
        const u64 T = total;
        const bool any = out.succ || out.schema || out.binding || out.parent || out.goal || out.derived || out.succ_hash || out.noop;
        rl::Expansion e;
        e.capacity = any ? T : 0;
        e.words = table->numeric() ? out.words : std::max<u32>(1, std::min(out.words, table->words()));
        e.numeric_words = table->numeric_words();
        e.label_width = std::max<u32>(1, std::min(out.label_width, table->label_width()));
        e.succ = out.succ ? scratch_of<u64>(t_succ, ctx, T * (e.words + e.numeric_words), s) : nullptr;
        e.parent = any ? scratch_of<i32>(t_parent, ctx, T, s) : nullptr;
        e.schema = out.schema ? scratch_of<i32>(t_schema, ctx, T, s) : nullptr;
        e.binding = out.binding ? scratch_of<i32>(t_binding, ctx, T * e.label_width, s) : nullptr;
        e.goal = out.goal ? scratch_of<u8>(t_goal, ctx, T, s) : nullptr;
        e.succ_hash = out.succ_hash ? scratch_of<u64>(t_hash, ctx, T, s) : nullptr;
        e.noop = out.noop ? scratch_of<u8>(t_noop, ctx, T, s) : nullptr;
        e.derived_words = 0;
        for (u32 i = 0; out.derived && i < table->size(); ++i)
            e.derived_words = std::max(e.derived_words, own_derived_words(i));
        e.derived = e.derived_words ? scratch_of<u64>(t_derived, ctx, T * e.derived_words, s) : nullptr;
        e.offsets = scratch_of<i32>(t_offsets, ctx, in.rows + 1, s);
        if (on_host)
            write_host(e);
        else if (mode == Mode::Multi)
            write_multi(e, nullptr);
        else
            write_single(e);
        out.total = e.total;
        out.generated = e.total;
        out.words_needed = e.words_needed;
        if (!any)
            return;
        lifted::PartScatter x;
        x.rows = map.rows;
        x.offsets = e.offsets;
        x.batch_offsets = map.batch_offsets;
        x.total = T;
        x.parent = e.parent;
        x.succ = e.succ;
        x.words = e.words + e.numeric_words;
        x.out_words = out.words + out.numeric_words;
        x.schema = e.schema;
        x.binding = e.binding;
        x.label_width = e.label_width;
        x.out_label_width = out.label_width;
        x.goal = e.goal;
        x.derived = e.derived;
        x.derived_words = e.derived_words;
        x.out_derived_words = out.derived_words;
        x.out_derived = out.derived;
        x.capacity = out.capacity;
        x.out_succ = out.succ;
        x.out_schema = out.schema;
        x.out_binding = out.binding;
        x.out_parent = out.parent;
        x.out_goal = out.goal;
        x.hash = e.succ_hash;
        x.noop = e.noop;
        x.out_hash = out.succ_hash;
        x.out_noop = out.noop;
        check(lifted::launch_part_scatter(x, s), "launch_part_scatter");
        wait(s, "the successors");  // as write(): the outputs are done
    }

    [[nodiscard]] u32 own_derived_words(u32 instance) const
    {
        return bits::words_for(table->task(instance)->atoms().derived_slots());
    }

    u32 max_numeric_slots() const
    {
        u32 n = 0;
        for (u32 i = 0; i < table->size(); ++i)
            n = std::max(n, table->task(i)->numeric_slots());
        return n;
    }

    /// The checks of write() on its destinations.
    void check_write(const rl::Expansion& out, bool mapped = false) const
    {
        if (!counted)
            throw std::logic_error("mymyr: DeviceExpander::write: count() first");
        if (out.binding && out.label_width < table->label_width())
            throw std::invalid_argument("mymyr: expand: label width " + std::to_string(out.label_width) +
                                        " is below the largest schema arity " + std::to_string(table->label_width()));
        if (out.capacity > rl::k_max_rows)
            throw std::invalid_argument("mymyr: expand: capacity above 2^31 - 1 rows");
        if (out.succ && out.words == 0 && out.capacity)
            throw std::invalid_argument("mymyr: expand: successor rows of zero words");
        if (out.goal && !out.succ)
            throw std::invalid_argument("mymyr: expand: goal flags need the successor rows");
        if (out.derived && !out.succ)
            throw std::invalid_argument("mymyr: expand: derived words need the successor rows");
        if (out.derived && out.derived_words < table->derived_words())
            throw std::invalid_argument("mymyr: expand: derived rows of " + std::to_string(out.derived_words) +
                                        " words; the table has instances of " + std::to_string(table->derived_words()));
        if (mapped ? out.numeric_words < table->numeric_words() : out.numeric_words != table->numeric_words())
            throw std::invalid_argument("mymyr: device expand: output numeric width differs from the table");
        if (out.offsets && total > rl::k_max_rows)
            throw std::length_error("mymyr: expand: more than 2^31 - 1 successors in one batch");
    }
};

DeviceExpander::DeviceExpander(ContextPtr ctx, rl::TaskTablePtr table, cudaStream_t stream) : m(std::make_unique<Impl>())
{
    if (!ctx || !table)
        throw std::invalid_argument("mymyr: DeviceExpander: null context or table");
    Impl& I = *m;
    I.ctx = std::move(ctx);
    I.table = std::move(table);
    I.s = stream ? stream : I.ctx->stream();
    DeviceGuard g(I.ctx->device());
    const PassiveWaits constructing;
    I.slots = I.max_numeric_slots();
    if (I.table->size() == 1)
        I.apart = ChunkGenerator::unsupported(*I.table->task(0));
    else
        I.apart = detail::multi_unsupported(*I.table, true, true);
    if (I.table->size() == 1 && !I.apart.empty())
        I.mode = Mode::Host;
    else if (I.table->size() == 1)
    {
        I.mode = Mode::Single;
        I.gen = std::make_unique<ChunkGenerator>(I.ctx, I.table->task(0), I.s);
    }
    else if (I.apart.empty())
    {
        I.mode = Mode::Multi;
        I.dt = DeviceTaskTable::upload(I.ctx, I.table);
        I.dt->acquire(I.s);
        I.plan = detail::plan_launches(I.ctx, *I.dt, I.s);
        for (u32 i = 0; i < I.table->size(); ++i)
            I.axioms = I.axioms || I.table->task(i)->has_axioms();
        if (I.axioms)
            I.closure = detail::AxiomClosure::create(
                I.ctx, I.table->size(), [&](u32 i) { return I.dt->view(i); },
                [&](u32 i) { return rl::task_view(I.dt->bundle(i)); },
                [&](u32 i) -> const Task& { return *I.table->task(i); }, I.s);
        std::vector<u32> lim(I.table->size());
        for (u32 i = 0; i < I.table->size(); ++i)
            lim[i] = I.table->task(i)->atoms().fluent_slots();
        I.limits = DeviceBuffer(I.ctx, lim.size() * sizeof(u32), I.s);
        const HostWait wait("the expander's upload");  // (a pageable source)
        wait.copy(I.limits.data(), lim.data(), lim.size() * sizeof(u32), cudaMemcpyHostToDevice, I.s);
        wait.stream(I.s);
    }
    else
    {
        I.mode = Mode::PerInstance;
        I.subs.resize(I.table->size());
    }
}

DeviceExpander::~DeviceExpander()
{
    detail::RelaxedCaptureScope capture_mode;
    if (m && m->ctx && !detail::completed_release_active())
    {
        try
        {
            DeviceGuard g(m->ctx->device());
            cleanup_wait(m->s);
        }
        catch (...)
        {
        }
    }
}

const ContextPtr& DeviceExpander::context() const noexcept { return m->ctx; }
const rl::TaskTablePtr& DeviceExpander::table() const noexcept { return m->table; }
DeviceExpander::Mode DeviceExpander::mode() const noexcept { return m->mode; }
cudaStream_t DeviceExpander::stream() const noexcept { return m->s; }
void DeviceExpander::set_launch(BucketLaunch launch) noexcept { m->launch = launch; }

void DeviceExpander::set_chunk_rows(u64 rows) noexcept
{
    m->chunk_rows = rows;
    for (auto& x : m->subs)
        if (x)
            x->set_chunk_rows(rows);
}

void DeviceExpander::set_stream(cudaStream_t s)
{
    Impl& I = *m;
    s = s ? s : I.ctx->stream();
    if (s == I.s)
        return;
    DeviceGuard g(I.ctx->device());
    if (!detail::capturing(s))  // a capturing stream cannot wait on work outside its graph
        stream_wait(s, I.s);
    if (I.gen)
        I.gen->set_stream(s);
    if (I.dt)
    {
        I.dt->acquire(s);
        I.plan.record_stream(s);
        I.limits.record_stream(s);
        if (I.axioms)
        {
            I.closure.records.record_stream(s);
            I.closure.reads.record_stream(s);
        }
    }
    for (auto& x : I.subs)
        if (x)
            x->set_stream(s);
    I.s = s;
    I.kept = false;  // the scratch moves to the new stream as it is next needed
    I.segs_kept = false;
    I.views_chunk = -1;
    if (I.mode == Mode::PerInstance)
        I.counted = false;  // the gathered parts are scratch
}

u64 DeviceExpander::count(rl::StateBatchView in, const i32* task_ids, const rl::ExpandOptions& opt)
{
    Impl& I = *m;
    I.rows_dev = nullptr;
    DeviceGuard guard(I.ctx->device());
    I.counted = false;
    I.kept = false;
    I.segs_kept = false;
    I.views_chunk = -1;
    if (in.rows && !in.data)
        throw std::invalid_argument("mymyr: expand: null state buffer");
    if (in.stride && in.stride < in.words + in.numeric_words)
        throw std::invalid_argument("mymyr: expand: row stride smaller than the row width");
    if (in.numeric_words != I.table->numeric_words())
        throw std::invalid_argument("mymyr: device expand: input numeric width differs from the table");
    if (in.rows > rl::k_max_rows)
        throw std::invalid_argument("mymyr: expand: more than 2^31 - 1 states in one batch");
    if (!task_ids && in.rows && I.table->size() > 1)
        throw std::invalid_argument("mymyr: expand: a batch over a table of " + std::to_string(I.table->size()) +
                                    " instances needs task ids");
    const WaitScope scope("DeviceExpander::count", "the number of successors");
    I.in = in;
    I.opt = opt;
    I.drop_noops = opt.drop_noops;
    I.opt.drop_noops = false;
    I.ids = task_ids;
    I.stride = in.stride ? in.stride : in.words + in.numeric_words;
    I.on_host = I.host_batch();
    if (I.on_host)
        I.count_host();
    else
        switch (I.mode)
        {
            case Mode::Single: I.count_single(); break;
            case Mode::Multi: I.count_multi(); break;
            case Mode::PerInstance: I.count_parts(); break;
            case Mode::Host: break;
        }
    I.counted = true;
    I.kept = I.mode != Mode::PerInstance && I.chunks.size() == 1;
    return I.total;
}

void DeviceExpander::write(rl::Expansion& out)
{
    Impl& I = *m;
    I.check_write(out);
    if (I.drop_noops && out.capacity && !out.index)
        throw std::invalid_argument("mymyr: expand: drop_noops requires index");
    const WaitScope scope("DeviceExpander::write", "the successors");
    DeviceGuard guard(I.ctx->device());
    rl::Expansion dest = out;
    if ((I.drop_noops || out.index) && !dest.offsets)
        dest.offsets = scratch_of<i32>(I.digest_offsets, I.ctx, I.in.rows + 1, I.s);
    rl::Expansion raw = I.drop_noops ? I.drop.prepare(dest, I.in.rows, I.ctx, I.s) : dest;
    I.generated_offsets = I.drop_noops ? raw.offsets : nullptr;
    if (I.on_host)
        I.write_host(raw);
    else
        switch (I.mode)
        {
            case Mode::Single: I.write_single(raw); break;
            case Mode::Multi: I.write_multi(raw, nullptr); break;
            case Mode::PerInstance: I.write_parts(raw, nullptr); break;
            case Mode::Host: break;
        }
    out.generated = I.total;
    out.total = raw.total;
    out.words_needed = raw.words_needed;
    if (I.drop_noops)
    {
        I.drop.compact(raw, dest, I.in.rows, I.ctx, I.s);
        i32 kept = 0;
        const HostWait wait("the number of successors without no-ops");
        wait.copy(&kept, dest.offsets + I.in.rows, sizeof(i32), cudaMemcpyDeviceToHost, I.s);
        wait.stream(I.s);
        out.total = static_cast<u32>(kept);
    }
    else if (out.index)
    {
        check(launch_expansion_indices(detail::expansion_rows(dest), I.in.rows, I.s), "launch_expansion_indices");
        wait(I.s, "the successors");
    }
}

void DeviceExpander::offsets(i32* out)
{
    Impl& I = *m;
    if (!I.counted)
        throw std::logic_error("mymyr: DeviceExpander::offsets: count() first");
    if (!out)
        throw std::invalid_argument("mymyr: DeviceExpander::offsets: null destination");
    if (I.total > rl::k_max_rows)
        throw std::length_error("mymyr: expand: more than 2^31 - 1 successors in one batch");
    DeviceGuard guard(I.ctx->device());
    if (I.on_host)
    {
        I.offsets_host(out);
        return;
    }
    switch (I.mode)
    {
        case Mode::Single: I.offsets_single(out); break;
        case Mode::Multi: I.offsets_multi(out); break;
        case Mode::PerInstance: I.offsets_parts(out); break;
        case Mode::Host: break;
    }
}

void DeviceExpander::write(rl::Expansion& out, const RowMap& map)
{
    Impl& I = *m;
    I.check_write(out, true);
    if (I.in.rows && (!map.rows || !map.batch_offsets))
        throw std::invalid_argument("mymyr: DeviceExpander::write: a row map without rows or batch offsets");
    const WaitScope scope("DeviceExpander::write", "the successors");
    DeviceGuard guard(I.ctx->device());
    switch (I.on_host ? Mode::Host : I.mode)
    {
        case Mode::Single:
        case Mode::Host: I.write_mapped(out, map); break;
        case Mode::Multi:
            if (I.slots)
                I.write_mapped(out, map);
            else
                I.write_multi(out, &map);
            break;
        case Mode::PerInstance: I.write_parts(out, &map); break;
    }
}

void DeviceExpander::expand(rl::StateBatchView in, const i32* task_ids, rl::Expansion& out, const rl::ExpandOptions& options)
{
    // the rows of a probabilistic task would be outcomes, not actions (count() and write() serve the environments)
    m->table->require_deterministic("expand (rl.outcomes gives the rows of the determinization their actions and "
                                    "probabilities)");
    const WaitScope scope("DeviceExpander::expand", "the number of successors");
    count(in, task_ids, options);
    write(out);
}

std::string DeviceExpander::async_unsupported(u64 rows, const rl::ExpandOptions& options, u32 words) const
{
    return m->async_unsupported(rows, options, words);
}

void DeviceExpander::expand_async(rl::StateBatchView in, const i32* task_ids, rl::Expansion& out, u32* status,
                                  const rl::ExpandOptions& options, const u32* rows_dev)
{
    Impl& I = *m;
    I.table->require_deterministic("expand (rl.outcomes gives the rows of the determinization their actions and "
                                   "probabilities)");
    DeviceGuard guard(I.ctx->device());
    if (const std::string why = I.async_unsupported(in.rows, options, in.words); !why.empty())
        throw std::invalid_argument("mymyr: device expand: the expansion needs the host: " + why);
    if (!status || !out.offsets)
        throw std::invalid_argument("mymyr: device expand: an asynchronous expansion needs a status word and offsets");
    I.counted = false;
    I.kept = false;
    I.segs_kept = false;
    I.views_chunk = -1;
    if (in.rows && !in.data)
        throw std::invalid_argument("mymyr: expand: null state buffer");
    if (in.stride && in.stride < in.words + in.numeric_words)
        throw std::invalid_argument("mymyr: expand: row stride smaller than the row width");
    if (in.numeric_words != I.table->numeric_words())
        throw std::invalid_argument("mymyr: device expand: input numeric width differs from the table");
    if (in.rows > rl::k_max_rows)
        throw std::invalid_argument("mymyr: expand: more than 2^31 - 1 states in one batch");
    if (!task_ids && in.rows && I.table->size() > 1)
        throw std::invalid_argument("mymyr: expand: a batch over a table of " + std::to_string(I.table->size()) +
                                    " instances needs task ids");
    I.in = in;
    I.rows_dev = rows_dev;
    I.opt = options;
    I.drop_noops = options.drop_noops;
    I.opt.drop_noops = false;
    I.ids = task_ids;
    I.stride = in.stride ? in.stride : in.words + in.numeric_words;
    I.total = 0;
    I.counted = true;  // the checks of write() on the destinations
    I.check_write(out);
    I.counted = false;
    if (options.drop_noops && out.capacity && !out.index)
        throw std::invalid_argument("mymyr: expand: drop_noops requires index");
    rl::Expansion raw = options.drop_noops ? I.drop.prepare(out, in.rows, I.ctx, I.s) : out;
    I.generated_offsets = options.drop_noops ? raw.offsets : nullptr;
    I.expand_async(raw, status);
    if (options.drop_noops)
        I.drop.compact(raw, out, in.rows, I.ctx, I.s, status);
    else if (out.index || out.succ_hash || out.noop)
        check(launch_expansion_indices(detail::expansion_rows(out), in.rows, I.s, status), "launch_expansion_indices");
}

const i32* DeviceExpander::generated_offsets() const noexcept { return m->generated_offsets; }

void DeviceExpander::pad(const rl::Expansion& flat, u64 rows, rl::PaddedExpansion& out)
{
    Impl& I = *m;
    if (!flat.offsets)
        throw std::invalid_argument("mymyr: pad: the flat expansion has no offsets");
    if (out.succ && flat.succ && out.words < flat.words)
        throw std::invalid_argument("mymyr: pad: padded rows narrower than the flat rows");
    if (out.numeric_words != flat.numeric_words)
        throw std::invalid_argument("mymyr: pad: numeric widths differ");
    if (out.binding && flat.binding && out.label_width < flat.label_width)
        throw std::invalid_argument("mymyr: pad: padded label width below the flat label width");
    if (out.derived && flat.derived && out.derived_words < flat.derived_words)
        throw std::invalid_argument("mymyr: pad: padded derived rows narrower than the flat rows");
    const WaitScope scope("DeviceExpander::pad", "whether the rows fit");
    DeviceGuard guard(I.ctx->device());
    const cudaStream_t s = I.s;
    u32* d = I.dctl();
    check(cudaMemsetAsync(d + k_overflow, 0, sizeof(u32), s), "cudaMemsetAsync");
    lifted::Flat f{flat.offsets, flat.capacity, flat.succ, flat.words + flat.numeric_words, flat.schema, flat.binding, flat.label_width, flat.goal, flat.derived, flat.derived_words};
    lifted::Padded p{out.k, out.index, out.mask, out.count, out.succ, out.words + out.numeric_words, out.schema, out.binding, out.label_width,
                     out.goal, d + k_overflow, out.derived, out.derived_words};
    f.hash = flat.succ_hash;
    f.noop = flat.noop;
    f.index = flat.index;
    p.hash = out.succ_hash;
    p.noop = out.noop;
    p.canonical = out.canonical;
    if (flat.numeric_words)
        check(numeric::launch_pad(f, rows, p, flat.numeric_words, s), "numeric::launch_pad");
    else
        check(lifted::launch_pad(f, rows, p, s), "launch_pad");
    copy_pinned(I.hctl() + k_overflow, d + k_overflow, sizeof(u32), cudaMemcpyDeviceToHost, s);
    wait(s, "whether the rows fit");
    out.overflow = flat.overflow() || I.hctl()[k_overflow] != 0;
}
}  // namespace mymyr::cuda
