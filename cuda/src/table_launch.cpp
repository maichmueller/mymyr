// The launch plan of multi-instance batches over a task table (table_launch.hpp).

#include "table_launch.hpp"

#include "axiom_reads.hpp"
#include "mymyr/cuda/generator.hpp"
#include "mymyr/cuda/waits.hpp"

#include <algorithm>
#include <numeric>
#include <set>
#include <stdexcept>

namespace mymyr::cuda::detail
{
namespace
{
template<class T>
DeviceBuffer upload(const ContextPtr& ctx, const std::vector<T>& v, cudaStream_t s)
{
    DeviceBuffer b(ctx, std::max<u64>(v.size(), 1) * sizeof(T), s);
    enqueue_upload(b.data(), v.data(), v.size() * sizeof(T), s);
    return b;
}
}  // namespace

std::string multi_unsupported(const rl::TaskTable& table, bool device_axioms, bool numeric)
{
    const bool numeric_kernels = numeric && table.numeric();
    for (u32 i = 0; i < table.size(); ++i)
    {
        const Task& task = *table.task(i);
        const std::string at = "instance " + std::to_string(i) + ": ";
        if (const std::string why = ChunkGenerator::unsupported(task); !why.empty())
            return at + why;
        if (task.numeric_slots() && !numeric_kernels)
            return at + "numeric states";
        if (task.has_axioms() && !device_axioms)
            return at + "axioms";
        if (task.has_axioms())
            if (std::string why = ChunkGenerator::axioms_unsupported(task); !why.empty())
                return at + why;
        for (const bool witness : {true, false})
        {
            const SchemaPlacement pl = ChunkGenerator::place(task, witness);
            if (pl.host_count)
                return at + "a schema on the CPU fallback";
            if (pl.ce_count && !numeric_kernels)
                return at + "conditional effects";
            if (pl.deep_count)
                return at + "a matcher deeper than " + std::to_string(lifted::k_max_depth) + " parameters";
        }
    }
    return {};
}

lifted::SchemaSet TableLaunch::set(bool witness, bool canonical, bool fc, bool pick) const
{
    const Kinds& k = w[witness ? 0 : 1][canonical ? 0 : 1];
    const bool picks = pick && k.picks.data();
    const auto* base = static_cast<const u32*>(picks ? k.pick_sets.data() : k.sets.data());
    const u32 fixed = picks ? k.pick_fixed : k.n_fixed, forward = picks ? k.pick_fc : k.n_fc;
    return lifted::SchemaSet{fc ? base + fixed : base, fc ? forward : fixed, num_schemas, witness ? 1u : 0u,
                             canonical ? 1u : 0u, fc ? 1u : 0u};
}

lifted::Multi TableLaunch::multi(const DeviceTaskTable& dt, bool witness, bool canonical, const i32* inst,
                                 bool pick) const
{
    lifted::Multi m;
    m.views = dt.device_views();
    m.inst = reinterpret_cast<const u32*>(inst);
    const Kinds& k = w[witness ? 0 : 1][canonical ? 0 : 1];
    m.fc_of = static_cast<const u8*>(pick && k.picks.data() ? k.picks.data() : k.kinds.data());
    m.num_schemas = num_schemas;
    m.instances = instances;
    return m;
}

void TableLaunch::record_stream(cudaStream_t s)
{
    key.record_stream(s);
    for (auto& per_order : w)
        for (Kinds& k : per_order)
        {
            k.kinds.record_stream(s);
            k.sets.record_stream(s);
            if (k.picks.data())
            {
                k.picks.record_stream(s);
                k.pick_sets.record_stream(s);
            }
        }
}

TableLaunch plan_launches(const ContextPtr& ctx, const DeviceTaskTable& dt, cudaStream_t s, u32 num_schemas,
                          bool actions_only)
{
    TableLaunch p;
    const rl::TaskTable& table = *dt.table();
    const u32 I = table.size(), S = std::max(num_schemas, table.num_schemas());
    p.instances = I;
    p.num_schemas = S;
    std::vector<u32> ow(I), wb(I);
    for (u32 i = 0; i < I; ++i)
    {
        const rl::dev::TaskView& v = dt.view(i);
        ow[i] = v.ow;
        wb[i] = lifted::row_class(std::max<u32>(1, v.state_words), v.ow);  // the row-width bucket
        p.view_words = std::max<u64>(p.view_words, u64{v.view_rows} * v.ow);
    }
    // launch order: instances ranked by (OW, bucket, id)
    std::vector<u32> rank(I);
    std::iota(rank.begin(), rank.end(), 0u);
    std::sort(rank.begin(), rank.end(), [&](u32 a, u32 b) { return ow[a] != ow[b] ? ow[a] < ow[b] : wb[a] != wb[b] ? wb[a] < wb[b] : a < b; });
    p.host_key.resize(I);
    for (u32 r = 0; r < I; ++r)
        p.host_key[rank[r]] = r;
    p.key = upload(ctx, p.host_key, s);
    // the keys of the ranks with OW o and a bucket in (lo, hi]
    auto keys = [&](u32 o, u32 lo, u32 hi)
    {
        TableLaunch::Keys k{I, 0};
        for (u32 r = 0; r < I; ++r)
            if (ow[rank[r]] == o && wb[rank[r]] > lo && wb[rank[r]] <= hi)
            {
                k.lo = std::min(k.lo, r);
                k.hi = r + 1;
            }
        return k;
    };
    // launches: per OW group, at its widest bucket or per bucket
    std::set<u32> ows(ow.begin(), ow.end());
    for (const u32 o : ows)
    {
        std::set<u32> buckets;
        for (u32 i = 0; i < I; ++i)
            if (ow[i] == o)
                buckets.insert(wb[i]);
        const u32 widest = *buckets.rbegin();
        p.ows.push_back(o);
        p.ow_keys.push_back(keys(o, 0, widest));
        p.widest.push_back({o, 0, widest, widest, p.ow_keys.back()});
        // a bucket's rows have more state words than the group's bucket below it
        u32 below = 0;
        for (const u32 b : buckets)
        {
            p.per_bucket.push_back({o, below, b, b, keys(o, below, b)});
            below = b;
        }
    }
    // the device's matcher kinds per instance (rl::dev::device_fc; the env and the expander write binding labels:
    // under witness pruning with the CPU's witnesses), and the union sets
    for (u32 k = 0; k < 4; ++k)
    {
        const u32 wi = k / 2, ci = k % 2;
        const rl::dev::MatchOrder order = ci == 1 ? rl::dev::MatchOrder::Matcher
                                          : wi == 0 ? rl::dev::MatchOrder::Witness
                                                    : rl::dev::MatchOrder::Free;
        std::vector<u8> kinds(u64{I} * S, 2);
        bool sorts = false;
        for (u32 i = 0; i < I; ++i)
        {
            const Task& task = *table.task(i);
            const rl::dev::TaskView tv = rl::task_view(dt.bundle(i));
            const SchemaPlacement pl = ChunkGenerator::place(task, wi == 0);
            for (const u32 x : pl.device)
            {
                const u32 flags = rl::dev::schema_matcher_flags(tv, x, wi == 0);
                const bool fc = rl::dev::device_fc(flags, order);
                kinds[u64{i} * S + x] = fc ? 1 : 0;
                sorts = sorts || (ci == 0 && task.compiled().schemas[x].arity > 1 && rl::dev::device_sorts(flags, fc));
            }
        }
        TableLaunch::Kinds& kd = p.w[wi][ci];
        // the union sets of `of`: the schemas some instance runs with each matcher (a schema of kind 2 is in the fixed
        // set, whose launch writes its zero count)
        auto union_sets = [&](const std::vector<u8>& of, u32& n_fixed, u32& n_fc)
        {
            std::vector<u8> any_fixed(S, 0), any_fc(S, 0);
            for (u32 i = 0; i < I; ++i)
                for (u32 x = 0; x < S; ++x)
                    (of[u64{i} * S + x] == 1 ? any_fc : any_fixed)[x] = 1;
            std::vector<u32> sets;
            for (u32 x = 0; x < S; ++x)
                if (any_fixed[x])
                    sets.push_back(x);
            n_fixed = static_cast<u32>(sets.size());
            for (u32 x = 0; x < S; ++x)
                if (any_fc[x])
                    sets.push_back(x);
            n_fc = static_cast<u32>(sets.size()) - n_fixed;
            return sets;
        };
        std::vector<u8> picks;
        std::vector<u32> pick_sets;
        if (actions_only && table.probabilistic())
        {
            picks = kinds;
            pick_sets = union_sets(picks, kd.pick_fixed, kd.pick_fc);
            for (u32 i = 0; i < I; ++i)
                for (u32 x = table.num_actions(); x < S; ++x)
                    kinds[u64{i} * S + x] = 2;  // an outcome past its action's first: no count
        }
        const std::vector<u32> sets = union_sets(kinds, kd.n_fixed, kd.n_fc);
        kd.kinds = upload(ctx, kinds, s);
        kd.sets = upload(ctx, sets, s);
        if (!picks.empty())
        {
            kd.picks = upload(ctx, picks, s);
            kd.pick_sets = upload(ctx, pick_sets, s);
            wait(s, "the launch plan's upload");  // the pageable sources go
        }
        kd.sorts = sorts;
    }
    wait(s, "the launch plan's upload");  // the pageable sources above
    return p;
}

bool capturing(cudaStream_t s)
{
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(s, &st), "cudaStreamIsCapturing");
    return st != cudaStreamCaptureStatusNone;
}

void check_order(const ContextPtr& ctx, const u32* inst, u32 instances, lifted::OrderKeys keys, u64 n, const u32* order,
                 const u32* pos, u64 stride, cudaStream_t s)
{
#ifndef NDEBUG
    if (n == 0 || capturing(s))
        return;
    const PassiveWaits checking;  // (debug builds only: a call that does not wait elsewhere is not refused here)
    DeviceBuffer bad(ctx, sizeof(u32), s);
    check(cudaMemsetAsync(bad.data(), 0, sizeof(u32), s), "cudaMemsetAsync");
    check(lifted::launch_check_order_keys(inst, instances, keys, n, order, pos, stride, static_cast<u32*>(bad.data()), s),
          "launch_check_order_keys");
    u32 h = 0;
    const HostWait wait("the check of a launch order");
    wait.copy(&h, bad.data(), sizeof(u32), cudaMemcpyDeviceToHost, s);
    wait.stream(s);
    if (h)
        throw std::logic_error("mymyr: a launch order is not a stable sort of the batch's rows by key (internal error)");
#else
    (void)ctx, (void)inst, (void)instances, (void)keys, (void)n, (void)order, (void)pos, (void)stride, (void)s;
#endif
}

void Fanout::reserve(u32 n)
{
    while (m_aux.size() + 1 < n)
    {
        m_aux.push_back(std::make_unique<Stream>());
        m_done.emplace_back();
    }
}

void Fanout::fork(cudaStream_t s, u32 n)
{
    if (n <= 1)
        return;
    reserve(n);
    m_forked.record(s);
    for (u32 i = 1; i < n; ++i)
        m_forked.wait_on(m_aux[i - 1]->get());
}

void Fanout::join(cudaStream_t s, u32 n)
{
    for (u32 i = 1; i < n; ++i)
    {
        m_done[i - 1].record(m_aux[i - 1]->get());
        m_done[i - 1].wait_on(s);
    }
}
AxiomClosure AxiomClosure::create(const ContextPtr& ctx, u32 n, const std::function<rl::dev::TaskView(u32)>& device_view,
                                  const std::function<rl::dev::TaskView(u32)>& host_view,
                                  const std::function<const Task&(u32)>& task, cudaStream_t s,
                                  const std::function<bool(u32)>& needed)
{
    AxiomClosure c;
    c.instances = n;
    std::vector<u64> reads;
    std::vector<u64> at(n), len(n);
    for (u32 g = 0; g < n; ++g)
    {
        if (needed && !needed(g))
            continue;
        const rl::dev::TaskView hv = host_view(g);
        c.words = std::max<u32>({c.words, 1u, bits::words_for(hv.derived_slots)});
        bool fc = false;
        for (u32 a = 0; a < hv.n_axioms; ++a)
            fc = fc || rl::dev::device_fc(rl::dev::axiom_matcher_flags(hv, a), rl::dev::MatchOrder::Free);
        fc = fc && hv.ow <= lifted::k_max_fc_ow;
        const auto it = std::ranges::find(c.ow, hv.ow);
        if (it == c.ow.end())
        {
            c.ow.push_back(hv.ow);
            c.fc.push_back(fc ? 1 : 0);
        }
        else if (fc)
            c.fc[static_cast<usize>(it - c.ow.begin())] = 1;
        at[g] = reads.size();
        if (task(g).has_axioms())
        {
            const std::vector<u64> rd = axiom_reads(task(g).compiled());
            reads.insert(reads.end(), rd.begin(), rd.end());
            len[g] = rd.size();
        }
    }
    c.reads = upload(ctx, reads, s);
    std::vector<lifted::EncodingAxiomInstance> rec(n);
    for (u32 g = 0; g < n; ++g)
    {
        if (needed && !needed(g))
        {
            rec[g].modes = 0;
            continue;
        }
        rec[g].view = device_view(g);
        rec[g].reads = len[g] ? static_cast<const u64*>(c.reads.data()) + at[g] : nullptr;
        rec[g].modes = 1;  // evaluated under mode 0, run()'s
    }
    c.records = upload(ctx, rec, s);
    return c;
}

void AxiomClosure::run(const u64* states, u64 stride, u32 row_words, u64 n, const i32* ids, u64* views, u64 view_words,
                       u64* derived, u32* invalid, cudaStream_t s, u32 derived_stride, const u64* live) const
{
    if (n == 0)
        return;
    lifted::EncodingAxioms a;
    a.instances = static_cast<const lifted::EncodingAxiomInstance*>(records.data());
    a.count = instances;
    a.states = states;
    a.stride = stride;
    a.words = row_words;
    a.rows = n;
    a.task_ids = instances > 1 ? ids : nullptr;
    a.views = views;
    a.view_words = view_words;
    a.derived = derived;
    a.derived_words = derived_stride ? derived_stride : words;
    a.invalid = invalid;
    a.live = reinterpret_cast<const i64*>(live);  // a count of at most n
    a.class_ow = ow.data();
    a.class_fc = fc.data();
    a.launches = static_cast<u32>(ow.size());
    check(lifted::launch_encoding_axioms(a, s), "launch_encoding_axioms");
}
}  // namespace mymyr::cuda::detail
