#pragma once

// The refinement of a batch (wl.hpp, wl_tuples.hpp) as a device runs it: a fixed sequence of launches over one block of
// scratch. The sequence, its workers and the size of the scratch follow from the extents of the batch's arrays and from
// the request alone (Plan), so that it can be captured once and replayed over other contents.
//
//   begin_launch         clears the results and sets the state of the call: the live graphs and the bits of the batch
//   level_one_worker     takes graphs one by one and runs level 1: one launch by workers of a few lanes, which leaves the
//                        large graphs to a second one by workers of many. Of a request for a higher level, a graph that
//                        level 1 does not settle has its entities numbered and labelled, and goes to the queue of its
//                        size class
//   tuple_worker         one launch for each size class: takes the graphs of the queue and runs the levels 2 and 3
//
// A worker is a group of lanes with a share of the scratch of its own. Every lane of a worker calls the function of the
// launch once, with the same arguments but for its group. The functions are templates over the group, the memory
// operations and the fold as the bodies are; the memory has two more operations, which take effect at once:
//
//   take(at, n)      at += n; returns what at was
//   least(at, x)     at = min(at, x)
//
// A graph above the limit of the entities and one that was cut by the limit of the rounds have the colours 0 and the
// round -1, and set their bits in the status.

#include "mymyr/encoding/buffers.hpp"
#include "mymyr/encoding/wl_tuples.hpp"

namespace mymyr::encoding::wl
{
/// What a call asks for.
struct Request
{
    bool stable = false;  // the stable colours, or those of every round up to `rounds`
    u32 k = 1;
    Variant variant = Variant::Folklore;
    u32 rounds = 0;        // refine: the rounds; stable: the most rounds of a step, at least 1
    u64 max_entities = 0;  // Limits::max_entities
    bool tuples = true;

    /// The steps run a folklore fold.
    [[nodiscard]] MYMYR_HD constexpr bool folds() const
    {
        return k > 1 && (variant == Variant::Folklore || (stable && k == 3));
    }
    /// The entities of the largest graph that some level of the request refines.
    [[nodiscard]] MYMYR_HD constexpr u64 entity_limit() const { return wl::entity_limit(stable ? 2 : k, k, max_entities); }
};

/// The extents of the arrays of a batch and of its results.
struct Extents
{
    u64 graphs = 0;
    u64 entities = 0;
    u64 tuples = 0;            // of the results
    u64 arguments = 0;         // of the graphs' tuples; those of the static blocks are not among them
    u64 static_arguments = 0;  // of the static blocks
    u64 cells = 0;             // per graph: the relations, and the static relations of a batch with static blocks
    bool wide = false;         // the index type is i64
};

/// The word that names a graph above the limit of the entities: the smallest one is that of the first graph.
[[nodiscard]] MYMYR_HD constexpr u64 graph_word(u64 graph, u64 entities) { return graph << 32 | entities; }
/// The word of a call without such a graph.
inline constexpr u64 k_no_graph = ~u64{0};
/// The status bit of a call that found a graph above the limit of the entities: that of a batch above its capacities.
inline constexpr u32 k_too_large = k_overflow_capacity;

/// What a call takes of a batch.
struct Admitted
{
    u64 graphs = 0;  // the live graphs, none of a batch that `bits` refuses
    u64 bits = 0;    // the status bits of the batch
};
/// What a call takes of a batch with `graphs` graphs and `entities` entities in its extents. `live`: the live graphs,
/// clamped to the extent, or null for all. `sizes`: the size words, whose sixth holds the overflow bits, or null. The
/// arrays of a batch that overflowed hold nothing. One whose live graphs have more entities than the extent has not
/// told its true one: the results and the scratch have no room for it, as if it had overflowed its capacities.
template<class I>
[[nodiscard]] MYMYR_HD Admitted admitted(const I* entity_offsets, const i64* live, const i64* sizes, u64 graphs,
                                         u64 entities)
{
    Admitted out{graphs, sizes ? static_cast<u64>(sizes[5]) & 7 : 0};
    if (live)
        out.graphs = *live < 0 ? 0 : static_cast<u64>(*live) < graphs ? static_cast<u64>(*live) : graphs;
    if (out.bits == 0 && out.graphs != 0 && static_cast<u64>(entity_offsets[out.graphs]) > entities)
        out.bits = k_overflow_capacity;
    if (out.bits != 0)
        out.graphs = 0;
    return out;
}

// ------------------------------------------------------------------------------------------------ plans

/// The value arrays of a batch that a launch takes at most.
inline constexpr u32 k_max_launch_fields = 64;
inline constexpr u32 k_max_size_classes = 16;  // a plan has at most 12

/// The graphs of one launch of tuple_worker.
struct SizeClass
{
    u32 level = 2;    // the highest level that it runs
    u32 lanes = 256;  // of a worker
    u64 bound = 0;    // the most entities of its graphs
    u64 workers = 0;
    u64 stride = 0;     // the bytes of scratch of a worker
    u64 queue = 0;      // where its queue begins
    u64 lines = 0;      // the lines whose slots are in the scratch of a worker, for the folklore fold over sets
    bool local = false;  // the slots of the lines are in the memory of the lanes instead
};

/// What the plans are made with. It decides how fast a call is and how much scratch it takes, never what it gives.
struct Tuning
{
    /// The graphs up to `bound` entities that are in no class before, and the lanes of a worker for them.
    struct Class
    {
        u64 bound = 0;
        u32 lanes = 0;
    };

    // level 1: the lanes of a worker for the graphs of up to `narrow` entities, and those of one for larger graphs
    u32 lanes = 32;
    u32 wide_lanes = 256;
    u64 narrow = 192;
    // the first size classes of level 2 and those of level 3, up to one without lanes. Those after them double the
    // bound and have the same lanes as the last one
    Class classes[2][4] = {{{32, 64}, {64, 256}}, {{16, 128}, {32, 256}, {48, 256}, {64, 256}}};
    u32 line_lanes = 32;           // that share a line of the folklore fold over sets
    u64 local_bytes = 40u << 10;   // of the slots of the lines that the memory of the lanes of a worker holds
    u64 all_lanes = u64{1} << 17;  // of a launch, somewhat more than a device runs at a time
    u64 budget = u64{256} << 20;   // the bytes of scratch for the workers of a launch, unless a single one needs more
};

/// The launches of a request and where the parts of the scratch begin, in bytes.
struct Plan
{
    u32 classes = 0;  // the launches of tuple_worker
    SizeClass size_class[k_max_size_classes];
    u64 workers = 0;       // of level 1
    u64 wide_workers = 0;  // of its second launch, for the graphs of more than `narrow` entities; 0: there is none
    u32 wide_lanes = 0;    // of a worker of the second launch
    u64 narrow = 0;
    u64 pool = 0;          // the messages of a launch that are taken from the pool, for Neighbors::Set
    u64 fixed = 0;         // level 1: the messages of a worker for graphs with static blocks
    u64 head = 0, skip = 0, scan = 0, messages = 0, message_slots = 0, number = 0, label = 0, count = 0, queue = 0;
    u64 cells = 0, color = 0, next = 0, slot = 0, fixed_messages = 0, wide_queue = 0;  // of level 1
    u64 tuple_scratch = 0;                                             // of the size classes, over those of level 1
    u64 bytes = 0;
};

/// The state of a call.
struct Head
{
    u64 graphs = 0;   // the live graphs
    u64 pool[2] = {};  // the messages taken from the pool, by the workers of level 1 and by those above
    u32 next = 0;     // the next graph
    u32 wide = 0;     // the graphs that the second launch of level 1 takes, and those it has taken
    u32 wide_taken = 0;
    u32 queued[k_max_size_classes] = {};
    u32 taken[k_max_size_classes] = {};
};

namespace launch
{
[[nodiscard]] constexpr u64 least(u64 a, u64 b) { return a < b ? a : b; }
[[nodiscard]] constexpr u64 most(u64 a, u64 b) { return a < b ? b : a; }
/// Reserves `bytes` at `end`, which stays a multiple of 128.
[[nodiscard]] constexpr u64 reserve(u64& end, u64 bytes)
{
    const u64 at = end;
    end += (bytes + 127) / 128 * 128;
    return at;
}
[[nodiscard]] constexpr u64 cell_bytes(const Extents& extents)
{
    return extents.cells * (extents.wide ? sizeof(Cell<i64>) : sizeof(Cell<i32>));
}
/// The workers of a launch for at most `graphs` graphs.
[[nodiscard]] constexpr u64 workers_for(u64 graphs, u64 lanes, u64 bytes, const Tuning& tuning)
{
    const u64 fit = bytes == 0 ? graphs : tuning.budget / bytes;
    return most(1, least(least(graphs, tuning.all_lanes / lanes), fit));
}

/// The scratch of a worker of a size class: the bytes from its beginning to each part.
struct TupleParts
{
    u64 cells = 0, color = 0, heard = 0, work = 0, member = 0, pairs = 0, message = 0, slot = 0, lines = 0, bytes = 0;
};
[[nodiscard]] MYMYR_HD constexpr TupleParts tuple_parts(const Request& request, bool set, const SizeClass& c,
                                                        u64 cell_bytes, u64 static_arguments)
{
    const u64 size = tuples_of(c.level, c.bound);
    u64 end = 0;
    const auto part = [&end](u64 bytes)
    {
        const u64 at = end;
        end += (bytes + 127) / 128 * 128;
        return at;
    };
    TupleParts p;
    p.cells = part(cell_bytes);
    p.color = part(8 * size);
    p.heard = part(8 * size);
    p.work = part(8 * work_extent(c.level, request.folds() ? Variant::Folklore : Variant::Oblivious, c.bound));
    p.member = part(request.stable ? 4 * size : 0);
    p.pairs = part(request.stable && c.level == 3 ? 8 * c.bound * c.bound : 0);
    p.message = part(set ? 8 * static_arguments : 0);
    p.slot = part(set ? 16 * static_arguments : 0);
    p.lines = part(16 * c.bound * c.lines);
    p.bytes = end;
    return p;
}
}  // namespace launch

/// The launches of a request for a batch of these extents; `set`: Neighbors::Set. `scan`: the bytes that the running sum
/// BatchView::numeric_skip takes besides its entries, if the batch needs one.
[[nodiscard]] constexpr Plan plan_of(const Request& request, bool set, const Extents& extents, bool skip, u64 scan,
                                     const Tuning& tuning = {})
{
    using namespace launch;
    const u64 G = extents.graphs, E = extents.entities, cells = cell_bytes(extents);
    Plan p;
    u64 end = 0;
    p.head = reserve(end, sizeof(Head));
    p.skip = reserve(end, skip ? 8 * (G + 1) : 0);
    p.scan = reserve(end, skip ? scan : 0);
    // a graph whose arguments a worker has no room for takes room from the pool: twice its own arguments are more than
    // all it has then
    const bool messages = set && (request.stable || request.k == 1);
    p.fixed = messages ? 2 * extents.static_arguments : 0;
    p.pool = set ? (extents.static_arguments != 0 && messages ? 2 : 1) * extents.arguments : 0;
    p.messages = reserve(end, 8 * p.pool);
    p.message_slots = reserve(end, 16 * p.pool);
    if (request.k > 1)
    {
        p.number = reserve(end, 4 * E);
        p.label = reserve(end, 8 * E);
        p.count = reserve(end, 4 * G);
        const u64 limit = request.entity_limit(), largest = least(limit, E);
        const u64 triples = request.k == 3 ? least(wl::entity_limit(3, 3, request.max_entities), E) : 0;
        u64 queue = 0, below = 0;
        // no graph is in a class if there is none, and stable has none without entities
        for (bool more = G != 0 && (E != 0 || !request.stable); more;)
        {
            SizeClass& c = p.size_class[p.classes++];
            c.level = request.k == 3 && (below < triples || largest == 0) ? 3 : 2;
            Tuning::Class next{2 * below, 0};
            for (const Tuning::Class& listed : tuning.classes[c.level - 2])
            {
                if (listed.lanes == 0)
                    break;
                next.lanes = listed.lanes;
                if (listed.bound > below)
                {
                    next.bound = listed.bound;
                    break;
                }
            }
            c.bound = least(next.bound, c.level == 3 ? triples : largest);
            c.lanes = next.lanes;
            const u64 lines = set && request.folds() ? most(1, c.lanes / tuning.line_lanes) : 0;
            c.local = lines != 0 && 16 * lines * c.bound <= tuning.local_bytes;
            c.lines = c.local ? 0 : lines;
            c.stride = tuple_parts(request, set, c, cells, extents.static_arguments).bytes;
            const u64 graphs = below == 0 ? G : least(G, E / (below + 1));
            c.workers = workers_for(graphs, c.lanes, c.stride, tuning);
            c.queue = queue;
            queue += graphs;
            below = c.bound;
            more = below < largest;
        }
        p.queue = reserve(end, 4 * queue);
    }
    const u64 shared = end;
    p.narrow = tuning.narrow;
    p.wide_lanes = tuning.wide_lanes;
    const u64 wide = E > p.narrow ? least(G, E / (p.narrow + 1)) : 0;  // the most graphs of more entities than that
    if (G != 0)
        p.workers = workers_for(G, tuning.lanes, cells + 24 * p.fixed, tuning);
    if (wide != 0)
        p.wide_workers = workers_for(wide, tuning.wide_lanes, cells + 24 * p.fixed, tuning);
    const u64 workers = most(p.workers, p.wide_workers);  // the two launches run one after the other
    const bool slots = messages || request.stable;
    p.cells = reserve(end, workers * cells);
    p.color = reserve(end, 8 * E);
    p.next = reserve(end, 8 * E);
    p.slot = reserve(end, slots ? 16 * E : 0);
    p.fixed_messages = reserve(end, 24 * p.fixed * workers);
    p.wide_queue = reserve(end, 4 * wide);
    p.bytes = end;
    u64 tuples = 0;
    for (u32 c = 0; c < p.classes; ++c)
        tuples = most(tuples, p.size_class[c].workers * p.size_class[c].stride);
    end = shared;
    p.tuple_scratch = reserve(end, tuples);
    p.bytes = most(p.bytes, end);
    return p;
}

// ------------------------------------------------------------------------------------------------ results

/// Where the rows of a call go: pointers that may be null, and the extents of a row.
struct Outputs
{
    u64* graph = nullptr;
    u64* entity = nullptr;
    u64* tuple = nullptr;
    i32* round = nullptr;
    u8* settled = nullptr;
    u64 graphs = 0, entities = 0, tuples = 0;  // the extents of a row
};

/// The sink of refine_graph and refine_tuples: the rows of graph g.
struct RowSink
{
    const Outputs& out;
    u64 g;

    MYMYR_HD void graph(u32 round, u64 color) const
    {
        if (out.graph)
            out.graph[round * out.graphs + g] = color;
    }
    MYMYR_HD void entity(u32 round, u64 e, u64 color) const
    {
        if (out.entity)
            out.entity[round * out.entities + e] = color;
    }
    MYMYR_HD void tuple(u32 round, u64 t, u64 color) const { out.tuple[round * out.tuples + t] = color; }
};

/// The sink of stable_graph and stable_tuples for graph g.
struct StableSink
{
    const Outputs& out;
    u64 g;

    MYMYR_HD void graph(u64 color, i32 round, bool settled) const
    {
        if (out.graph)
            out.graph[g] = color;
        if (out.round)
            out.round[g] = round;
        if (out.settled)
            out.settled[g] = settled ? 1 : 0;
    }
    MYMYR_HD void entity(u64 e, u64 color) const
    {
        if (out.entity)
            out.entity[e] = color;
    }
    MYMYR_HD void tuple(u64 t, u64 color) const { out.tuple[t] = color; }
};

// ------------------------------------------------------------------------------------------------ launches

/// What the workers of a call read: plain pointers, so that it can be the argument of a kernel.
template<class I>
struct Launch
{
    Request request;
    Plan plan;
    Extents extents;
    RuleView rule;
    BatchView<I> batch;  // of the extent of the graphs, without the fields and numeric_skip
    FieldView<I> field[k_max_launch_fields];
    const i64* live = nullptr;   // the live graphs and the size words of a batch, as admitted() takes them
    const i64* sizes = nullptr;
    const u8* asked = nullptr;   // [graphs] the graphs asked for; null: all
    Outputs out;
    u64* status = nullptr;  // [2]: the bits, and the graph_word of the first graph that is too large
    char* scratch = nullptr;

    template<class T>
    [[nodiscard]] MYMYR_HD T* at(u64 offset) const
    {
        return reinterpret_cast<T*>(scratch + offset);
    }
    [[nodiscard]] MYMYR_HD Head& head() const { return *at<Head>(plan.head); }
    /// The batch with its live graphs. The launch must outlive it.
    [[nodiscard]] MYMYR_HD BatchView<I> view() const
    {
        BatchView<I> v = batch;
        v.graphs = head().graphs;
        v.fields = field;
        v.numeric_skip = at<u64>(plan.skip) + 1;
        return v;
    }
};

/// The words that begin_launch writes, to size its launch by.
[[nodiscard]] constexpr u64 begin_words(const Request& request, const Extents& extents)
{
    const u64 rows = request.stable ? 1 : u64{request.rounds} + 1;
    return rows * (extents.graphs + extents.entities + (request.tuples ? extents.tuples : 0));
}

/// The first launch, by `lanes` lanes that need no order.
template<class I>
MYMYR_HD void begin_launch(const Launch<I>& p, u64 lane, u64 lanes)
{
    const u64 rows = p.request.stable ? 1 : u64{p.request.rounds} + 1;
    const auto fill = [&](auto* out, u64 extent, auto value)
    {
        if (out)
            for (u64 i = lane; i < extent; i += lanes)
                out[i] = value;
    };
    fill(p.out.graph, rows * p.out.graphs, u64{0});
    fill(p.out.entity, rows * p.out.entities, u64{0});
    fill(p.out.tuple, rows * p.out.tuples, u64{0});
    fill(p.out.round, p.out.graphs, i32{-1});
    fill(p.out.settled, p.out.graphs, u8{0});
    if (lane != 0)
        return;
    const Admitted batch = admitted(p.batch.entity_offsets, p.live, p.sizes, p.extents.graphs, p.extents.entities);
    p.head() = Head{};
    p.head().graphs = batch.graphs;
    p.status[0] = batch.bits;
    p.status[1] = k_no_graph;
}

namespace launch
{
/// Clears slots[0, count) by the lanes of the group, which may use them after it.
template<class Group>
MYMYR_HD void clear_slots(const Group& grp, u64* slots, u64 count)
{
    for (u64 i = grp.lane(); i < count; i += grp.size())
        slots[i] = 0;
    grp.sync();
}

/// Takes the next number of a counter for the group.
template<class Group, class Memory, class T>
[[nodiscard]] MYMYR_HD T take(const Group& grp, const Memory& memory, T& at, T n)
{
    return grp.sum(grp.lane() == 0 ? memory.take(at, n) : T{0});
}

template<class I, class Group, class Memory>
MYMYR_HD void note(const Launch<I>& p, const Group& grp, const Memory& memory, u32 bit)
{
    if (grp.lane() == 0)
        memory.mark(p.status[0], bit);
}
template<class I, class Group, class Memory>
MYMYR_HD void note_too_large(const Launch<I>& p, const Group& grp, const Memory& memory, u64 g, u64 entities)
{
    note(p, grp, memory, k_too_large);
    if (grp.lane() == 0)
        memory.least(p.status[1], graph_word(g, entities));
}

/// The messages and slots of a graph for `count` messages: those of the worker if it has as many, else of the pool.
template<class I, class Group, class Memory>
MYMYR_HD void place_messages(const Launch<I>& p, const Group& grp, const Memory& memory, u64 count, u64 own,
                             u64* own_message, u64* own_slot, u64& pool, u64*& message, u64*& slot)
{
    message = own_message;
    slot = own_slot;
    if (count <= own)
        return;
    const u64 at = take(grp, memory, pool, count);
    message = p.template at<u64>(p.plan.messages) + at;
    slot = p.template at<u64>(p.plan.message_slots) + 2 * at;
}
}  // namespace launch

/// A worker of level 1. Stable: Request::stable. `wide`: of the second launch, which is there if Plan::wide_workers is
/// not 0.
template<bool Stable, class I, class Group, class Memory>
MYMYR_HD void level_one_worker(const Launch<I>& p, bool wide, u64 worker, const Group& grp, const Memory& memory)
{
    const RuleView& rule = p.rule;
    const Request& request = p.request;
    const Plan& plan = p.plan;
    const BatchView<I> batch = p.view();
    Head& head = p.head();
    const bool upper = request.k > 1, messages = rule.set && (Stable || !upper);
    const u32 step = step_of(request.k, request.variant);
    Scratch<I> scratch;
    scratch.cells = p.template at<Cell<I>>(plan.cells) + worker * p.extents.cells;
    u64* fixed = p.template at<u64>(plan.fixed_messages) + worker * 3 * plan.fixed;
    for (;;)
    {
        u64 g = launch::take(grp, memory, wide ? head.wide_taken : head.next, u32{1});
        if (g >= (wide ? u64{head.wide} : batch.graphs))
            return;
        if (wide)
            g = p.template at<u32>(plan.wide_queue)[g];
        if (p.asked && p.asked[g] == 0)
            continue;
        const u64 base = static_cast<u64>(batch.entity_offsets[g]);
        const u32 range = static_cast<u32>(static_cast<u64>(batch.entity_offsets[g + 1]) - base);
        if (!wide && range > plan.narrow)
        {
            if (grp.lane() == 0)
                p.template at<u32>(plan.wide_queue)[memory.take(head.wide, u32{1})] = static_cast<u32>(g);
            continue;
        }
        // the cells and messages of this graph go over those of the graph before, which other lanes have written
        grp.sync();
        scratch.color = p.template at<u64>(plan.color) + base;
        scratch.next = p.template at<u64>(plan.next) + base;
        scratch.slot = p.template at<u64>(plan.slot) + 2 * base;
        if (Stable || messages)
        {
            const u64 arguments = messages ? arguments_of(rule, batch, g) : 0;
            if (messages)
            {
                u64* slot = nullptr;
                launch::place_messages(p, grp, memory, arguments, plan.fixed, fixed, fixed + plan.fixed, head.pool[0],
                                       scratch.message, slot);
                if (arguments > range)
                    scratch.slot = slot;
            }
            scratch.slots = slot_extent(rule, range, arguments);
            scratch.epoch = 1;
            launch::clear_slots(grp, scratch.slot, scratch.slots);
        }

        u32* number = p.template at<u32>(plan.number) + base;
        u64* label = p.template at<u64>(plan.label) + base;
        u32 entities = 0;
        if constexpr (Stable)
        {
            StableSink sink{p.out, g};
            const StableResult result =
                stable_graph(rule, batch, g, step, request.rounds, request.tuples, grp, memory, scratch, sink);
            if (result.outcome == Outcome::Cut)
                launch::note(p, grp, memory, k_cut_rounds);
            if (result.outcome != Outcome::Open)
                continue;
            entities = number_entities(
                grp, range, scratch.color, [&result](u64 color) { return result.label(color); }, number, label);
        }
        else if (!upper)
        {
            RowSink sink{p.out, g};
            refine_graph(rule, batch, g, request.rounds, request.tuples, grp, memory, scratch, sink);
            continue;
        }
        else
        {
            const GraphColors<I, Group, Memory> labels(rule, batch, g, grp, memory, scratch);
            entities = number_entities(
                grp, range, scratch.color, [](u64 color) { return color; }, number, label);
        }

        if (entities > request.entity_limit())
        {
            launch::note_too_large(p, grp, memory, g, entities);
            continue;
        }
        if (grp.lane() == 0)
        {
            u32 c = 0;
            while (entities > plan.size_class[c].bound)
                ++c;
            p.template at<u32>(plan.count)[g] = entities;
            p.template at<u32>(plan.queue)[plan.size_class[c].queue + memory.take(head.queued[c], u32{1})] =
                static_cast<u32>(g);
        }
    }
}

/// A worker of the size class `index`, whose level is K. `fold` has the slots of the lines for as many entities as the
/// class has at most.
template<u32 K, bool Stable, class I, class Group, class Memory, class Fold>
MYMYR_HD void tuple_worker(const Launch<I>& p, u32 index, u64 worker, const Group& grp, const Memory& memory,
                           const Fold& fold)
{
    const RuleView& rule = p.rule;
    const Request& request = p.request;
    const SizeClass& c = p.plan.size_class[index];
    const BatchView<I> batch = p.view();
    Head& head = p.head();
    const u32 step = step_of(request.k, request.variant);
    const launch::TupleParts part =
        launch::tuple_parts(request, rule.set, c, p.extents.cells * sizeof(Cell<I>), p.extents.static_arguments);
    const u64 at = p.plan.tuple_scratch + worker * c.stride;
    Cell<I>* cells = p.template at<Cell<I>>(at + part.cells);
    TupleScratch scratch;
    scratch.color = p.template at<u64>(at + part.color);
    scratch.heard = p.template at<u64>(at + part.heard);
    scratch.work = p.template at<u64>(at + part.work);
    scratch.member = p.template at<u32>(at + part.member);
    scratch.pairs = p.template at<u64>(at + part.pairs);
    for (;;)
    {
        const u32 next = launch::take(grp, memory, head.taken[index], u32{1});
        if (next >= head.queued[index])
            return;
        const u64 g = p.template at<u32>(p.plan.queue)[c.queue + next];
        const u64 base = static_cast<u64>(batch.entity_offsets[g]);
        TupleGraph<I> graph{g, cells, 0, p.template at<u32>(p.plan.count)[g], p.template at<u32>(p.plan.number) + base,
                            p.template at<u64>(p.plan.label) + base};
        graph.cells = list_cells(rule, batch, g, grp, cells);  // it begins with the sync() that the scratch needs
        grp.sync();
        if (rule.set)
        {
            const u64 largest = largest_cell(rule, cells, graph.cells);
            launch::place_messages(p, grp, memory, largest, p.extents.static_arguments,
                                   p.template at<u64>(at + part.message), p.template at<u64>(at + part.slot),
                                   head.pool[1], scratch.message, scratch.slot);
            scratch.slots = 2 * largest;
            scratch.epoch = 1;
            launch::clear_slots(grp, scratch.slot, scratch.slots);
        }
        if constexpr (Stable)
        {
            StableSink sink{p.out, g};
            const Outcome outcome = stable_tuples<K>(rule, batch, graph, step, request.rounds, request.tuples, grp,
                                                     memory, fold, scratch, sink);
            if (outcome == Outcome::Cut)
                launch::note(p, grp, memory, k_cut_rounds);
            if (outcome == Outcome::Open)  // the level above does not take it
                launch::note_too_large(p, grp, memory, g, graph.entities);
        }
        else
        {
            RowSink sink{p.out, g};
            refine_tuples<K>(rule, batch, graph, request.variant, request.rounds, request.tuples, grp, memory, fold,
                             scratch, sink);
        }
    }
}

/// The fold of the folklore variant by all lanes of a graph. Over a multiset every lane has k-tuples of its own, at level
/// 2 in four rows at a time, which share what they read of a column. Over sets the lines go to the groups `line`, this
/// one the `first` of `lines`, with 2 * n slots each.
template<class Group, class Line, class Memory>
struct GroupFold
{
    const Group& grp;
    const Line& line;
    const Memory& memory;
    u64 first = 0;
    u64 lines = 1;
    u64* slot = nullptr;

    template<u32 K>
    MYMYR_HD void add(bool set, u32 n, const u64* mixed, u64* into) const
    {
        if (set)
            LineFold<Line, Memory>{line, memory, first, lines, slot}.template add<K>(true, n, mixed, into);
        else if constexpr (K == 2)
            for (u64 u = grp.lane(); u < u64{n} * ((n + 3) / 4); u += grp.size())
                add_rows(static_cast<u32>(u / n) * 4, static_cast<u32>(u % n), n, mixed, into);
        else
            for (u64 u = grp.lane(); u < tuples_of(3, n); u += grp.size())
            {
                const u64 row = n, plane = row * row, size = plane * row;
                const u64 last = u % row, above = u / row, mid = above % row, top = above / row;
                const u64 *a = mixed + mid * row + last, *b = mixed + size + top * plane + last,
                          *c = mixed + 2 * size + above * row;
                u64 sum = 0;
                for (u32 w = 0; w < n; ++w)
                    sum += hash::mix64(a[w * plane] + b[w * row] + c[w]);
                into[u] += sum;
            }
    }

private:
    /// Level 2: the sums of column `v` in the rows from `top` on, up to four.
    static MYMYR_HD void add_rows(u32 top, u32 v, u32 n, const u64* mixed, u64* into)
    {
        const u64 row = n;
        const u64 *left = mixed + top * row, *right = mixed + row * row + v;
        u64 sum[4] = {};
        if (top + 4 <= n)
            for (u32 w = 0; w < n; ++w)
            {
                const u64 x = right[w * row];
                sum[0] += left[w] * x;
                sum[1] += left[row + w] * x;
                sum[2] += left[2 * row + w] * x;
                sum[3] += left[3 * row + w] * x;
            }
        else
            for (u32 w = 0; w < n; ++w)
            {
                const u64 x = right[w * row];
                for (u32 r = 0; r < 3; ++r)
                    if (top + r < n)
                        sum[r] += left[r * row + w] * x;
            }
        for (u32 r = 0; r < 4; ++r)
            if (top + r < n)
                into[(top + r) * row + v] += sum[r];
    }
};
}  // namespace mymyr::encoding::wl
