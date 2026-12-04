// mymyr_relations_bench: the CPU executor of relation definitions on the worked definition of the A/B harness
// (bench/python/encoding_ab_relations.py), against a hand-specialized encoder of the same definition.
//
//   mymyr_relations_bench --domain D.pddl --problem P.pddl [--problem P2.pddl ...] --inputs DIR --n N --words W
//                         --window H --candidates K [--definition worked|facts|object-rows|sequence]
//                         [--layout graph|relation] [--index int32|int64] [--threads T] [--calls C]
//                         [--extra-relations E] [--reference]
//
// DIR holds the inputs as raw little-endian arrays: rows (u64 [N, W]), task_ids (i32 [N]), previous (u64 [N, W]),
// cand_count (i32 [N]), cand_objects (i32 [N, K, 2]), trace_count, trace_head (i32 [N]), trace_dt, trace_act
// (i32 [N, H]); the table holds one instance per --problem, row g of instance task_ids[g].
//
// The definition (relations in name order): added_on = on - previous.on and kept_on = on & previous.on over the
// objects, clear_now = clear, proposed = the candidate rows and proposed_twice = each row's objects twice, a collection
// `step` over the newest 8 items of the trace (entity_ref its logical position, fields act and dt) with step_item over
// each step and next_step over each pair of successive steps. `facts`, `object-rows` and `sequence` keep their part.
// --extra-relations E adds E
// relations named after all of these over the objects of an optional input of object rows that no call gives (empty
// cells: the dense [G, R] arrays of a larger catalog).
//
// Both encoders write the capacity form into buffers allocated once with the batch's exact sizes: the rows are
// validated (task ids, object ids, counts and ring heads), counted, scanned and filled, on T threads. The default
// encoder is FlatEncoder over the definition; --reference is the hand-specialized one, which knows the definition at
// compile time: no operator descriptor, slot projection or catalog traversal, only the bound instance tables (the
// slots of on and clear and their objects) that the executor binds as well. Both write the same bytes.
//
// The process sets everything up, encodes once and prints {"ready":true,"digest":"...",...} (FNV-1a over every
// output array, in a fixed order); each line "run" on standard input then times --calls encodes and prints
// {"times_us":[...],"digest":"..."}; "quit" ends it.

#include "mymyr/encoding/encoder.hpp"
#include "mymyr/encoding/spec.hpp"
#include "mymyr/frontend/domain.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace mymyr;
using namespace mymyr::encoding;

namespace
{
constexpr u32 k_keep = 8;
constexpr u8 k_step_role = 9;  // the first role code after the built-in roles: the collection's

[[noreturn]] void usage(const std::string& message)
{
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::exit(2);
}

struct Args
{
    std::string domain, inputs, definition = "worked", layout = "graph", index = "int32";
    std::vector<std::string> problems;
    u64 n = 0;
    u32 words = 0, window = 0, candidates = 0, threads = 1, calls = 5, extra = 0;
    bool reference = false;
};

Args parse(int argc, char** argv)
{
    Args a;
    for (int i = 1; i < argc; ++i)
    {
        const std::string flag = argv[i];
        const auto value = [&]() -> std::string
        {
            if (i + 1 >= argc)
                usage("missing value for " + flag);
            return argv[++i];
        };
        if (flag == "--domain") a.domain = value();
        else if (flag == "--problem") a.problems.push_back(value());
        else if (flag == "--inputs") a.inputs = value();
        else if (flag == "--definition") a.definition = value();
        else if (flag == "--layout") a.layout = value();
        else if (flag == "--index") a.index = value();
        else if (flag == "--n") a.n = std::stoull(value());
        else if (flag == "--words") a.words = static_cast<u32>(std::stoul(value()));
        else if (flag == "--window") a.window = static_cast<u32>(std::stoul(value()));
        else if (flag == "--candidates") a.candidates = static_cast<u32>(std::stoul(value()));
        else if (flag == "--threads") a.threads = static_cast<u32>(std::stoul(value()));
        else if (flag == "--calls") a.calls = static_cast<u32>(std::stoul(value()));
        else if (flag == "--extra-relations") a.extra = static_cast<u32>(std::stoul(value()));
        else if (flag == "--reference") a.reference = true;
        else usage("unknown option " + flag);
    }
    if (a.domain.empty() || a.problems.empty() || a.inputs.empty() || !a.n || !a.words)
        usage("--domain, --problem, --inputs, --n and --words are required");
    if (a.definition != "worked" && a.definition != "facts" && a.definition != "object-rows" && a.definition != "sequence")
        usage("--definition is worked, facts, object-rows or sequence");
    return a;
}

template<class T> std::vector<T> read_array(const std::string& path, u64 count)
{
    std::vector<T> out(count);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T))))
        throw std::runtime_error("cannot read " + std::to_string(count) + " entries of " + path);
    return out;
}

struct Inputs
{
    std::vector<u64> rows, previous;
    std::vector<i32> task_ids, cand_count, cand_objects, trace_count, trace_head, trace_dt, trace_act;
};

// ------------------------------------------------------------------------------------------------ the definition

struct Parts
{
    bool facts, rows, sequence;
};

Parts parts_of(const std::string& definition)
{
    const bool all = definition == "worked";
    return {all || definition == "facts", all || definition == "object-rows", all || definition == "sequence"};
}

EncodingSpec definition_of(const Parts& p, u32 extra)
{
    EncodingSpec spec;
    if (extra)
    {
        const ObjectRows absent = spec.object_rows("absent", 1, true);
        for (u32 i = 0; i < extra; ++i)
        {
            char name[32];
            std::snprintf(name, sizeof name, "zz_absent_%05u", i);
            spec.relation(name, absent, absent.objects());
        }
    }
    if (p.facts)
    {
        const StateWords previous = spec.state_words("previous");
        const Facts on = spec.facts("on", 2);
        const Facts before = previous.facts("on", 2);
        const Facts added = on - before;
        const Facts kept = on & before;
        spec.relation("added_on", added, added.objects());
        spec.relation("kept_on", kept, kept.objects());
        const Facts clear = spec.facts("clear", 1);
        spec.relation("clear_now", clear, clear.objects());
    }
    if (p.rows)
    {
        const ObjectRows candidates = spec.object_rows("candidates", 2);
        spec.relation("proposed", candidates, candidates.objects());
        spec.relation("proposed_twice", candidates, candidates.objects() + candidates.objects());
    }
    if (p.sequence)
    {
        const Sequence trace = spec.sequence("trace", k_keep);
        const Collection step =
            spec.entities("step", trace, trace.source_index(), {{"dt", trace.field("dt")}, {"act", trace.field("act")}});
        spec.relation("step_item", trace, step[trace.item()]);
        const Pairs pair = trace.pairs(0, 1);
        spec.relation("next_step", pair, step[pair.left()] + step[pair.right()]);
    }
    return spec;
}

// ------------------------------------------------------------------------------------------------ the reference

/// The bound tables of one instance: its objects, its state width and, per word, the slots of on and clear with the
/// objects of every slot.
struct InstanceTables
{
    u32 objects = 0, words = 0, slots = 0;
    std::vector<u64> on_mask, clear_mask;
    std::vector<i32> first, second;  // per fluent slot: its first and second object (-1: none)
};

std::vector<InstanceTables> bind_tables(const rl::TaskTable& table, u32 width)
{
    std::vector<InstanceTables> out;
    for (u32 i = 0; i < table.size(); ++i)
    {
        const Task& task = *table.task(i);
        InstanceTables t;
        t.objects = task.num_objects();
        t.words = task.words();
        t.slots = task.atoms().fluent_slots();
        t.on_mask.assign(width, 0);
        t.clear_mask.assign(width, 0);
        t.first.assign(t.slots, -1);
        t.second.assign(t.slots, -1);
        const auto& predicates = task.data().predicates;
        for (u32 s = 0; s < t.slots; ++s)
        {
            const u32 predicate = task.atoms().predicate(SlotId{s}).v;
            const std::string_view name = task.data().str(predicates[predicate].name);
            const auto args = task.atoms().arguments(SlotId{s});
            if (name == "on" && args.size() == 2)
                t.on_mask[s / 64] |= u64{1} << (s % 64);
            else if (name == "clear" && args.size() == 1)
                t.clear_mask[s / 64] |= u64{1} << (s % 64);
            else
                continue;
            t.first[s] = static_cast<i32>(args[0]);
            t.second[s] = args.size() > 1 ? static_cast<i32>(args[1]) : -1;
        }
        out.push_back(std::move(t));
    }
    return out;
}

/// The arrays of a batch of the definition (both encoders write into these).
struct Out
{
    void* task_ids;
    void* num_objects;
    void* entity_offsets;
    u8* entity_role;
    void* entity_ref;
    void* relation_counts;
    void* relation_offsets;
    void* relation_arg_offsets;
    void* relation_args;
    void* step_offsets;
    void* step_entity;
    i32* step_dt;
    i32* step_act;
};

/// The hand-specialized encoder: the relations of the parts in name order (added_on, clear_now, kept_on, next_step,
/// proposed, proposed_twice, step_item), with their arities known at compile time.
template<class I, bool F, bool O, bool S, bool RelationMajor>
class Reference
{
    // relation ids in name order of the parts present
    static constexpr u32 rAdded = 0, rClear = rAdded + F, rKept = rClear + F, rNext = rKept + F, rProposed = rNext + S,
                         rTwice = rProposed + O, rItem = rTwice + O, RK = rItem + S;
    static constexpr u32 arity(u32 r)
    {
        if (F && (r == rAdded || r == rKept)) return 2;
        if (F && r == rClear) return 1;
        if (S && r == rNext) return 2;
        if (O && r == rProposed) return 2;
        if (O && r == rTwice) return 4;
        return 1;  // step_item
    }

public:
    /// `extra`: relations after the known ones (by name) over an input that is never given: their cells are empty.
    Reference(const std::vector<InstanceTables>& tables, const Inputs& in, u64 n, u32 width, u32 K, u32 H, u32 extra)
        : m_t(tables), m_in(in), m_n(n), m_width(width), m_K(K), m_H(H), m_R(RK + extra), m_counts(n * m_R), m_entities(n),
          m_used(n)
    {
    }

    /// Validates, counts, scans and fills the batch on the pool's members; returns the sizes words
    /// [entities, tuples, args, targets, history, status, step entities].
    std::array<u64, 7> encode(ThreadPool& pool, const Out& out)
    {
        const u32 members = static_cast<u32>(std::min<u64>(pool.size(), (m_n + k_graphs_per_member - 1) / k_graphs_per_member));
        std::vector<std::array<u64, 4>> totals(members);  // entities, tuples, args, step entities
        std::vector<std::string> errors(members);
        const auto each = [&](auto&& f)
        {
            if (members <= 1)
                f(0u);
            else
                pool.run([&](u32 t) { if (t < members) f(t); });
        };
        each([&](u32 t)
             {
                 const auto [lo, hi] = ThreadPool::slice(m_n, t, members);
                 try { totals[t] = count(lo, hi); }
                 catch (const std::exception& e) { errors[t] = e.what(); }
             });
        for (const std::string& e : errors)
            if (!e.empty())
                throw std::invalid_argument(e);
        std::vector<std::array<u64, 4>> starts(members);
        std::array<u64, 4> run{};
        for (u32 t = 0; t < members; ++t)
        {
            starts[t] = run;
            for (u32 k = 0; k < 4; ++k)
                run[k] += totals[t][k];
        }
        if constexpr (RelationMajor)
            scan_relation_major(out);
        each([&](u32 t)
             {
                 const auto [lo, hi] = ThreadPool::slice(m_n, t, members);
                 fill(lo, hi, starts[t], out);
             });
        static_cast<I*>(out.entity_offsets)[m_n] = static_cast<I>(run[0]);
        if constexpr (S)
            static_cast<I*>(out.step_offsets)[m_n] = static_cast<I>(run[3]);
        if constexpr (!RelationMajor)
        {
            static_cast<I*>(out.relation_offsets)[m_n * m_R] = static_cast<I>(run[1]);
            static_cast<I*>(out.relation_arg_offsets)[m_n * m_R] = static_cast<I>(run[2]);
        }
        return {run[0], run[1], run[2], 0, 0, 0, run[3]};
    }

private:
    const u64* row(const std::vector<u64>& v, u64 g) const { return v.data() + g * m_width; }

    void check(u64 g, const InstanceTables*& tables) const
    {
        const i32 id = m_in.task_ids[g];
        if (id < 0 || static_cast<u64>(id) >= m_t.size())
            throw std::invalid_argument("row " + std::to_string(g) + ": task id out of range");
        tables = &m_t[static_cast<u32>(id)];
        const InstanceTables& t = *tables;
        for (const std::vector<u64>* words : {&m_in.rows, &m_in.previous})
        {
            if (!F && words == &m_in.previous)
                continue;
            const u64* w = row(*words, g);
            for (u32 k = t.slots / 64; k < m_width; ++k)
            {
                const u64 allowed = k == t.slots / 64 ? (u64{1} << (t.slots % 64)) - 1 : 0;
                if (w[k] & ~allowed)
                    throw std::invalid_argument("row " + std::to_string(g) + ": a bit past the instance's slots");
            }
        }
        if constexpr (O)
        {
            const i32 c = m_in.cand_count[g];
            if (c < 0 || static_cast<u32>(c) > m_K)
                throw std::invalid_argument("row " + std::to_string(g) + ": candidates count out of range");
            const i32* objects = m_in.cand_objects.data() + g * m_K * 2;
            for (i32 k = 0; k < 2 * c; ++k)
                if (objects[k] < 0 || static_cast<u32>(objects[k]) >= t.objects)
                    throw std::invalid_argument("row " + std::to_string(g) + ": candidate object out of range");
        }
        if constexpr (S)
        {
            const i32 c = m_in.trace_count[g], h = m_in.trace_head[g];
            if (c < 0 || static_cast<u32>(c) > m_H || (m_H && (h < 0 || static_cast<u32>(h) >= m_H)))
                throw std::invalid_argument("row " + std::to_string(g) + ": trace count or head out of range");
        }
    }

    std::array<u64, 4> count(u64 lo, u64 hi)
    {
        std::array<u64, 4> total{};
        for (u64 g = lo; g < hi; ++g)
        {
            const InstanceTables* tp = nullptr;
            check(g, tp);
            const InstanceTables& t = *tp;
            u32* c = m_counts.data() + g * m_R;
            u32 used = 0;
            if constexpr (F)
            {
                const u64 *s = row(m_in.rows, g), *p = row(m_in.previous, g);
                u32 added = 0, kept = 0, clear = 0;
                for (u32 w = 0; w < t.words; ++w)
                {
                    added += static_cast<u32>(std::popcount(s[w] & ~p[w] & t.on_mask[w]));
                    kept += static_cast<u32>(std::popcount(s[w] & p[w] & t.on_mask[w]));
                    clear += static_cast<u32>(std::popcount(s[w] & t.clear_mask[w]));
                }
                c[rAdded] = added, c[rKept] = kept, c[rClear] = clear;
            }
            if constexpr (O)
                c[rProposed] = c[rTwice] = static_cast<u32>(m_in.cand_count[g]);
            if constexpr (S)
            {
                used = std::min<u32>(static_cast<u32>(m_in.trace_count[g]), k_keep);
                c[rItem] = used;
                c[rNext] = used ? used - 1 : 0;
            }
            m_used[g] = used;
            m_entities[g] = t.objects + used;
            total[0] += t.objects + used;
            for (u32 r = 0; r < RK; ++r)
                total[1] += c[r], total[2] += u64{c[r]} * arity(r);
            total[3] += used;
        }
        return total;
    }

    /// relation_offsets and relation_arg_offsets of the relation-major layout: segment r * G + g.
    void scan_relation_major(const Out& out) const
    {
        I* offsets = static_cast<I*>(out.relation_offsets);
        I* arg_offsets = static_cast<I*>(out.relation_arg_offsets);
        u64 tuples = 0, args = 0;
        for (u32 r = 0; r < m_R; ++r)
            for (u64 g = 0; g < m_n; ++g)
            {
                offsets[r * m_n + g] = static_cast<I>(tuples);
                arg_offsets[r * m_n + g] = static_cast<I>(args);
                tuples += m_counts[g * m_R + r];
                args += u64{m_counts[g * m_R + r]} * arity(r);
            }
        offsets[m_R * m_n] = static_cast<I>(tuples);
        arg_offsets[m_R * m_n] = static_cast<I>(args);
    }

    void fill(u64 lo, u64 hi, std::array<u64, 4> at, const Out& out) const
    {
        I* entity_offsets = static_cast<I*>(out.entity_offsets);
        I* entity_ref = static_cast<I*>(out.entity_ref);
        I* counts = static_cast<I*>(out.relation_counts);
        I* offsets = static_cast<I*>(out.relation_offsets);
        I* arg_offsets = static_cast<I*>(out.relation_arg_offsets);
        I* args = static_cast<I*>(out.relation_args);
        u64 entity = at[0], tuple = at[1], arg = at[2], step = at[3];
        for (u64 g = lo; g < hi; ++g)
        {
            const InstanceTables& t = m_t[static_cast<u32>(m_in.task_ids[g])];
            const u32* c = m_counts.data() + g * m_R;
            const I base = static_cast<I>(entity);
            static_cast<i32*>(out.task_ids)[g] = m_in.task_ids[g];
            static_cast<I*>(out.num_objects)[g] = static_cast<I>(t.objects);
            entity_offsets[g] = base;
            for (u32 o = 0; o < t.objects; ++o)
                out.entity_role[entity + o] = 0, entity_ref[entity + o] = static_cast<I>(o);
            const u32 used = m_used[g];
            const I first_step = static_cast<I>(entity + t.objects);
            if constexpr (S)
            {
                const i32 count = m_in.trace_count[g], head = m_in.trace_head[g];
                const u32 start = static_cast<u32>(count) - used;
                static_cast<I*>(out.step_offsets)[g] = static_cast<I>(step);
                for (u32 j = 0; j < used; ++j)
                {
                    const u32 p = start + j;
                    const u64 slot = g * m_H + (p + static_cast<u32>(head)) % m_H;
                    out.entity_role[entity + t.objects + j] = k_step_role;
                    entity_ref[entity + t.objects + j] = static_cast<I>(p);
                    static_cast<I*>(out.step_entity)[step + j] = static_cast<I>(first_step + static_cast<I>(j));
                    out.step_dt[step + j] = m_in.trace_dt[slot];
                    out.step_act[step + j] = m_in.trace_act[slot];
                }
            }
            // the cell (g, r): its count and offsets, then a cursor into relation_args
            const auto cell = [&](u32 r) -> I*
            {
                counts[g * m_R + r] = static_cast<I>(c[r]);
                if constexpr (RelationMajor)
                    return args + static_cast<u64>(arg_offsets[r * m_n + g]);
                else
                {
                    offsets[g * m_R + r] = static_cast<I>(tuple);
                    arg_offsets[g * m_R + r] = static_cast<I>(arg);
                    I* cursor = args + arg;
                    tuple += c[r];
                    arg += u64{c[r]} * arity(r);
                    return cursor;
                }
            };
            for (u32 r = 0; r < m_R; ++r)
            {
                I* a = cell(r);
                if (F && (r == rAdded || r == rKept || r == rClear))
                {
                    const u64 *s = row(m_in.rows, g), *p = row(m_in.previous, g);
                    for (u32 w = 0; w < t.words; ++w)
                    {
                        u64 bits = r == rAdded ? s[w] & ~p[w] & t.on_mask[w]
                                   : r == rKept ? s[w] & p[w] & t.on_mask[w]
                                                : s[w] & t.clear_mask[w];
                        for (; bits; bits &= bits - 1)
                        {
                            const u32 slot = w * 64 + static_cast<u32>(std::countr_zero(bits));
                            *a++ = base + static_cast<I>(t.first[slot]);
                            if (r != rClear)
                                *a++ = base + static_cast<I>(t.second[slot]);
                        }
                    }
                }
                else if (O && (r == rProposed || r == rTwice))
                {
                    const i32* objects = m_in.cand_objects.data() + g * m_K * 2;
                    for (u32 k = 0; k < c[r]; ++k)
                    {
                        *a++ = base + static_cast<I>(objects[2 * k]);
                        *a++ = base + static_cast<I>(objects[2 * k + 1]);
                        if (r == rTwice)
                        {
                            *a++ = base + static_cast<I>(objects[2 * k]);
                            *a++ = base + static_cast<I>(objects[2 * k + 1]);
                        }
                    }
                }
                else if (S && r == rItem)
                    for (u32 j = 0; j < used; ++j)
                        *a++ = first_step + static_cast<I>(j);
                else if (S && r == rNext)
                    for (u32 j = 0; j + 1 < used; ++j)
                        *a++ = first_step + static_cast<I>(j), *a++ = first_step + static_cast<I>(j + 1);
            }
            entity += m_entities[g];
            step += used;
        }
    }

    const std::vector<InstanceTables>& m_t;
    const Inputs& m_in;
    u64 m_n;
    u32 m_width, m_K, m_H, m_R;
    std::vector<u32> m_counts, m_entities, m_used;
};

u64 fnv(u64 h, const void* data, u64 bytes)
{
    const auto* p = static_cast<const unsigned char*>(data);
    for (u64 i = 0; i < bytes; ++i)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        const Args a = parse(argc, argv);
        std::vector<TaskPtr> tasks;
        for (const std::string& problem : a.problems)
            tasks.push_back(Task::create(*frontend::load_task(a.domain, problem)));
        const auto table = rl::TaskTable::create(tasks);
        const u64 n = a.n;
        const u32 W = a.words, K = a.candidates, H = a.window;
        const std::string dir = a.inputs + "/";
        Inputs in;
        in.rows = read_array<u64>(dir + "rows", n * W);
        in.task_ids = read_array<i32>(dir + "task_ids", n);
        in.previous = read_array<u64>(dir + "previous", n * W);
        in.cand_count = read_array<i32>(dir + "cand_count", n);
        in.cand_objects = read_array<i32>(dir + "cand_objects", n * K * 2);
        in.trace_count = read_array<i32>(dir + "trace_count", n);
        in.trace_head = read_array<i32>(dir + "trace_head", n);
        in.trace_dt = read_array<i32>(dir + "trace_dt", n * H);
        in.trace_act = read_array<i32>(dir + "trace_act", n * H);
        const Parts parts = parts_of(a.definition);
        PhysicalOptions physical;
        physical.layout = a.layout == "relation" ? Layout::Relation : Layout::Graph;
        physical.index = a.index == "int64" ? IndexType::I64 : IndexType::I32;
        const auto encoder = FlatEncoder::create(table, definition_of(parts, a.extra), physical);

        // the executor's inputs, in definition order (by name: absent, candidates, previous, trace)
        std::vector<InputArrays> arrays;
        if (a.extra)
            arrays.push_back(InputArrays{});  // the optional input, not given
        const i32* fields[2] = {in.trace_act.data(), in.trace_dt.data()};  // the trace's fields in name order
        if (parts.rows)
        {
            InputArrays x{};
            x.count = in.cand_count.data(), x.objects = in.cand_objects.data(), x.rows = K;
            arrays.push_back(x);
        }
        if (parts.facts)
        {
            InputArrays x{};
            x.words = in.previous.data(), x.stride = W, x.width = W;
            arrays.push_back(x);
        }
        if (parts.sequence)
        {
            InputArrays x{};
            x.count = in.trace_count.data(), x.head = in.trace_head.data(), x.fields = fields, x.items = H;
            arrays.push_back(x);
        }
        EncodeInput input;
        input.states = {in.rows.data(), n, W, W, 0};
        input.task_ids = in.task_ids.data();
        input.inputs = arrays.data();
        input.num_inputs = static_cast<u32>(arrays.size());

        // the exact sizes, then the buffers of the capacity form with them
        ThreadPool pool(a.threads);
        EncodeScratch scratch;
        FlatSizes sizes;
        ExtraSizes extra;
        (void)encoder->encode_capacity(input, BatchShape{n, 1, 1, 0, 0, 0}, pool, scratch, sizes, nullptr, &extra,
                                       std::vector<u64>(parts.sequence ? 1 : 0, 1));
        const BatchShape shape{n, sizes.entities, sizes.args, 0, 0, 0};
        const std::vector<u64> collection_caps = extra.collections;
        const u64 R = encoder->schema().num_relations();
        const u64 isz = physical.index == IndexType::I64 ? 8 : 4;
        const u64 C = collection_caps.empty() ? 0 : collection_caps[0];
        // the output arrays, each its own zeroed block of whole words
        std::vector<std::vector<u64>> storage;
        const auto block = [&](u64 bytes) -> void*
        {
            storage.emplace_back(bytes / 8 + 1, 0);
            return storage.back().data();
        };
        FlatBuffers b;
        b.task_ids = static_cast<i32*>(block(n * 4));
        b.num_objects = block(n * isz);
        b.entity_offsets = block((n + 1) * isz);
        b.entity_role = static_cast<u8*>(block(sizes.entities));
        b.entity_ref = block(sizes.entities * isz);
        b.relation_counts = block(n * R * isz);
        b.relation_offsets = block((n * R + 1) * isz);
        b.relation_arg_offsets = block((n * R + 1) * isz);
        b.relation_args = block(sizes.args * isz);
        Out out{b.task_ids, b.num_objects, b.entity_offsets, b.entity_role, b.entity_ref, b.relation_counts,
                b.relation_offsets, b.relation_arg_offsets, b.relation_args, nullptr, nullptr, nullptr, nullptr};
        i32* collection_fields[2] = {nullptr, nullptr};
        CollectionBuffers collection;
        if (parts.sequence)
        {
            collection_fields[0] = out.step_act = static_cast<i32*>(block(C * 4));  // the fields in name order
            collection_fields[1] = out.step_dt = static_cast<i32*>(block(C * 4));
            collection.offsets = out.step_offsets = block((n + 1) * isz);
            collection.entity = out.step_entity = block(C * isz);
            collection.fields = collection_fields;
            b.collections = &collection;
        }
        const std::vector<InstanceTables> tables = bind_tables(*table, W);
        std::array<u64, 7> words{};
        const auto encode_once = [&]()
        {
            if (!a.reference)
            {
                ExtraSizes e;
                const FlatSizes s = encoder->encode_into(input, shape, b, pool, scratch, nullptr, &e, collection_caps);
                words = {s.entities, s.tuples, s.args, s.targets, s.history, s.overflow, e.collections.empty() ? 0 : e.collections[0]};
                return;
            }
            const auto run = [&]<class I, bool F, bool O, bool S, bool M>()
            {
                static std::unique_ptr<Reference<I, F, O, S, M>> r;
                if (!r)
                    r = std::make_unique<Reference<I, F, O, S, M>>(tables, in, n, W, K, H, a.extra);
                words = r->encode(pool, out);
            };
            const auto by_layout = [&]<class I, bool F, bool O, bool S>()
            {
                if (physical.layout == Layout::Relation) run.template operator()<I, F, O, S, true>();
                else run.template operator()<I, F, O, S, false>();
            };
            const auto by_parts = [&]<class I>()
            {
                if (parts.facts && parts.rows && parts.sequence) by_layout.template operator()<I, true, true, true>();
                else if (parts.facts) by_layout.template operator()<I, true, false, false>();
                else if (parts.rows) by_layout.template operator()<I, false, true, false>();
                else by_layout.template operator()<I, false, false, true>();
            };
            if (isz == 8) by_parts.template operator()<i64>();
            else by_parts.template operator()<i32>();
        };
        const auto digest = [&]()
        {
            u64 h = 1469598103934665603ull;
            h = fnv(h, b.task_ids, n * 4);
            h = fnv(h, b.num_objects, n * isz);
            h = fnv(h, b.entity_offsets, (n + 1) * isz);
            h = fnv(h, b.entity_role, words[0]);
            h = fnv(h, b.entity_ref, words[0] * isz);
            h = fnv(h, b.relation_counts, n * R * isz);
            h = fnv(h, b.relation_offsets, (n * R + 1) * isz);
            h = fnv(h, b.relation_arg_offsets, (n * R + 1) * isz);
            h = fnv(h, b.relation_args, words[2] * isz);
            if (parts.sequence)
            {
                h = fnv(h, out.step_offsets, (n + 1) * isz);
                h = fnv(h, out.step_entity, words[6] * isz);
                h = fnv(h, out.step_dt, words[6] * 4);
                h = fnv(h, out.step_act, words[6] * 4);
            }
            h = fnv(h, words.data(), sizeof words);
            char text[17];
            std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(h));
            return std::string(text);
        };
        encode_once();
        std::printf("{\"ready\":true,\"digest\":\"%s\",\"n\":%llu,\"relations\":%llu,\"entities\":%llu,\"tuples\":%llu,"
                    "\"args\":%llu,\"collection\":%llu,\"reference\":%s}\n",
                    digest().c_str(), static_cast<unsigned long long>(n), static_cast<unsigned long long>(R),
                    static_cast<unsigned long long>(words[0]), static_cast<unsigned long long>(words[1]),
                    static_cast<unsigned long long>(words[2]), static_cast<unsigned long long>(words[6]),
                    a.reference ? "true" : "false");
        std::fflush(stdout);
        char line[64];
        while (std::fgets(line, sizeof line, stdin))
        {
            const std::string command(line, std::strcspn(line, "\r\n"));
            if (command == "quit")
                break;
            if (command != "run")
            {
                std::printf("{\"error\":\"unknown command\"}\n");
                std::fflush(stdout);
                continue;
            }
            std::printf("{\"times_us\":[");
            for (u32 c = 0; c < a.calls; ++c)
            {
                const auto t0 = std::chrono::steady_clock::now();
                encode_once();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                std::printf("%s%.3f", c ? "," : "", us);
            }
            std::printf("],\"digest\":\"%s\"}\n", digest().c_str());
            std::fflush(stdout);
        }
        return 0;
    }
    catch (const std::exception& e)
    {
        std::string message = e.what();
        for (char& c : message)
            if (c == '"' || c == '\\' || c == '\n')
                c = ' ';
        std::printf("{\"error\":\"%s\"}\n", message.c_str());
        return 1;
    }
}
