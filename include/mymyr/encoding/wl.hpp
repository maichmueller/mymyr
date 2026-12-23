#pragma once

// The Weisfeiler-Leman hierarchy of the graphs of an encoded batch: colour refinement at the levels k = 1, 2 and 3, the
// oblivious and the folklore variant of the last two, over the relation arrays, after a number of rounds and up to the
// stable colouring.
//
// A graph is what its batch holds: entities, labelled by their role and by the values of their fields, and a multiset
// of tuples, each with its relation, its value if it has one, and its entities by position. Level k colours the
// k-tuples of the entities. All arithmetic is modulo 2^64, mix is hash::mix64, K is k_carry, and a name is a hash of
// its text (name_color). With the places p of a tuple t over the entities a_p:
//
//     label(e)  = name(role, r), and with fields mix(name(role, r) + sum over the fields of mix(bits ^ name(value, f)))
//                 with f the name of the field's array; for an object that constant_labels labels: name(constant, c)
//     val(t)    = 0, or mix(bits ^ name(value, numeric_values)) for a tuple of a numeric relation
//
// Level 1, with READ[p] = mix(G * (p + 1)), SEND[p] = mix(G * (p + 257)) and G = k_golden:
//
//     c_0(e)    = label(e)
//     t_i(t)    = mix(name(relation, r) + val(t) + sum over p of mix(c_i(a_p) ^ READ[p]))
//     c_i+1(e)  = mix(c_i(e) * K + sum of mix(t_i(t) + SEND[p]) over the places (t, p) that hold e)
//
// Level k of 2 and 3 has a place q = (q_1, .., q_k) for every k positions of a tuple, i(q) their number in base 256
// with the first one highest, READ[q] = mix(G * (i(q) + B)), SEND[q] = mix(G * (i(q) + 2 * B)), B = 2^20 for k = 2 and
// 2^26 for k = 3, and x[j] the j-th of the labels of the k-tuple's entities. u[j:w] is the k-tuple u with the entity w
// in place j, j from 0 on:
//
//     c_0(u)    = mix(name(equal, "<k> <code>") + sum over j of mix(x[j] ^ READ[j]))    (READ of level 1)
//                 code: a bit for each of the pairs (1, 2), (1, 3), (2, 3) of equal entries, the first one highest
//     t_i(t)    = mix(name(relation, r) + name(level, k) + val(t) + sum over q of mix(c_i(a[q]) ^ READ[q]))
//     M_i(u)    = sum of mix(t_i(t) + SEND[q]) over the places (t, q) that hold u
//     folklore, with Hj = name(fold, "<k> <j>"):
//     k = 2:      F(u) = sum over the entities w of mix(c(u[1:w]) ^ H0) * mix(c(u[0:w]) ^ H1)
//     k = 3:      F(u) = sum over w of mix(mix(c(u[0:w]) ^ H0) + mix(c(u[1:w]) ^ H1) + mix(c(u[2:w]) ^ H2))
//     oblivious:  F(u) = sum over j of mix((sum over w of mix(c(u[j:w]) + name(graph, node))) ^ name(place, "<k> <j>"))
//     c_i+1(u)  = mix(mix(c_i(u) * K + M_i(u)) * K + F_i(u))
//
// With Neighbors::Set a distinct message counts once for its entity or k-tuple, and so does a distinct term of a fold:
// the colours of (u[0:w], .., u[k-1:w]) for the folklore one, the colour of u[j:w] within its j for the oblivious one.
//
// An entity's colour at level k is that of (e, .., e). The graph's colour after i rounds is
//
//     g_i       = mix(name(graph, k) + sum over the k-tuples of mix(c_i + name(graph, node))
//                     + sum over the tuples without entities of mix(mix(name(relation, r) + val) + name(graph, tuple)))
//
// The stable colours go through the steps "1", "2 oblivious", "2", "3 oblivious" and "3", the last two of the folklore
// variant, up to the one asked for. A step refines until a round gives the graph no more colours. That round is taken,
// and over the colours c, t and g after it
//
//     S = mix(g * K + name(stable, step)),  E(e) = mix(S * K + c(e)),  T(t) = mix(S * K + t(t))
//
// are the graph's stable colours. "2 oblivious" starts from x[j] = E(u_j) of level 1, "3 oblivious" from x[j] = mix(S *
// K + c(pair j)) of "2" and the pairs (1, 2), (1, 3), (2, 3), and a folklore step goes on with the colours at which the
// oblivious one ended. A graph is settled at a step if its entities all have different colours there: the graph is
// then known up to names (over sets also up to how often a tuple is there, which no level sees), and every later step
// only renames its colours,
//
//     S' = mix(S * K + name(settled, step)),  E'(e) = mix(S' * K + E(e)),  T'(t) = mix(S' * K + T(t))
//
// The colour 0 stands for no colour. A colour depends on the graph alone, never on the batch, its layout, its index
// type or the processor.
//
// refine_graph and stable_graph are the bodies of level 1 that the host loops and a device kernel run, wl_tuples.hpp
// has those of the levels above. They allocate nothing and take their scratch, the lanes that share a graph
// (detail::SoloGroup for one), the memory operations of those lanes and the consumer of the colours as arguments.

#include "mymyr/core/hash.hpp"
#include "mymyr/core/thread_pool.hpp"
#include "mymyr/core/types.hpp"
#include "mymyr/encoding/options.hpp"

#include <algorithm>
#include <bit>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mymyr::rl
{
class ArrayBundle;
enum class DType : u8;
}

namespace mymyr::encoding
{
class EncodingSchema;
}

namespace mymyr::encoding::wl
{
/// The version of the formulas above: colours of two versions are not comparable.
inline constexpr u32 k_hash_version = 1;
inline constexpr u32 k_max_level = 3;
/// The k-tuples of the largest graph that levels 2 and 3 refine by default: 512 entities at k = 2, 64 at k = 3.
inline constexpr u64 k_max_node_tuples = u64{1} << 18;
/// The places of the largest relation that levels 2 and 3 read.
inline constexpr u32 k_max_tuple_places = 256;
/// The arguments of the largest graph that Neighbors::Set reads (arguments_of).
inline constexpr u64 k_max_set_arguments = (u64{1} << 31) - 1;
/// The most entities that Limits::max_entities allows at level k: their k-tuples are numbered in 32 bits.
[[nodiscard]] MYMYR_HD constexpr u64 most_entities(u32 k) { return k == 2 ? 65'535 : 1'625; }
/// The most entities of a graph that `level` (2 or 3) refines in a call for level k with Limits::max_entities. That
/// limit is the one of level k: the level below it takes what it takes by default, and more if level k does.
[[nodiscard]] MYMYR_HD constexpr u64 entity_limit(u32 level, u32 k, u64 max_entities)
{
    const u64 usual = level == 2 ? 512 : 64;
    return max_entities > usual || (level == k && max_entities != 0) ? max_entities : usual;
}
static_assert(entity_limit(2, 2, 0) * entity_limit(2, 2, 0) == k_max_node_tuples &&
              entity_limit(3, 3, 0) * entity_limit(3, 3, 0) * entity_limit(3, 3, 0) == k_max_node_tuples);
/// The status bit of a graph that was cut by Limits::max_rounds, beside k_overflow_capacity, k_overflow_index and
/// k_overflow_input of the batch.
inline constexpr u32 k_cut_rounds = 8;
inline constexpr u64 k_golden = 0x9E3779B97F4A7C15ULL;
inline constexpr u64 k_carry = 0xD6E8FEB86659FD93ULL;

enum class Neighbors : u8
{
    Multiset,  // an entity or k-tuple counts every tuple that it is in, and a fold every term
    Set,       // those of one colour that hold it in one place count once, and so do equal terms of a fold
};
[[nodiscard]] std::string_view to_string(Neighbors value) noexcept;

/// How a k-tuple of level 2 or 3 sees the k-tuples that differ from it in one place. Level 1 has one variant.
enum class Variant : u8
{
    Folklore,   // for every entity w the k of them that have w in a place, together
    Oblivious,  // for every place those that differ in it, whatever the other places have
};
[[nodiscard]] std::string_view to_string(Variant value) noexcept;

/// The steps of the stable colours, each at least as fine as the one before: 1, 2 oblivious, 2 folklore, 3 oblivious
/// and 3 folklore.
inline constexpr u32 k_steps = 5;
[[nodiscard]] MYMYR_HD constexpr u32 step_of(u32 k, Variant variant)
{
    return k == 1 ? 0 : 2 * k - (variant == Variant::Oblivious ? 3 : 2);
}

/// The entity roles that the refinement knows by code (EntityRole): the only entity past the objects of a graph with
/// implicit entity arrays, and the virtual nodes that the predicate slots of a static block stand for.
inline constexpr u8 k_auxiliary_role = 8;
inline constexpr u8 k_virtual_role = 1;

/// Flags of RuleView::flags, per relation.
inline constexpr u8 k_relation_used = 1;      // its tuples take part
inline constexpr u8 k_relation_distinct = 2;  // the schema gives it no tuple twice in a graph
inline constexpr u8 k_relation_valued = 4;    // its tuples have values that take part
/// Flags of RuleView::role_flags, per entity role.
inline constexpr u8 k_role_of_tuples = 1;  // an entity of it is there iff a tuple that takes part touches it
inline constexpr u8 k_role_valued = 2;     // its entities have fields that take part

/// The names of level 2 or 3.
struct LevelNames
{
    u64 equal[8] = {};
    u64 fold[3] = {};
    u64 place[3] = {};
    u64 level = 0;
    u64 graph = 0;
};

/// How the graphs of a schema are read, as the refinement reads it: plain pointers, so that a kernel can hold it.
struct RuleView
{
    u32 relations = 0;
    u32 constants = 0;
    u32 max_arity = 0;
    u32 roles = 0;          // the entity roles of the schema
    u32 fields = 0;         // the entity value arrays of the schema's batches (BatchView::fields)
    u32 first_numeric = 0;  // the relations from this id on are the numeric ones
    bool set = false;       // Neighbors::Set
    bool statics = false;   // a static relation of a schema with shared statics takes part
    const u64* role = nullptr;          // [roles] their names
    const u8* role_flags = nullptr;     // [roles] k_role_*
    const u64* constant = nullptr;      // [constants] the labels of the constants, the first objects of every graph
    const u64* relation = nullptr;      // [relations] their names
    const u8* flags = nullptr;          // [relations] k_relation_*
    const u32* arity = nullptr;         // [relations]
    const i32* key_position = nullptr;  // [relations] the position of the predicate slot, or -1
    const u64* field = nullptr;         // [fields] the name of each value array, 0 for one that takes no part
    const u64* read = nullptr;          // [max_arity] READ
    const u64* send = nullptr;          // [max_arity] SEND
    u64 numeric = 0;                    // the name of numeric_values
    u64 graph = 0, node = 0, tuple = 0;  // the names of the colours of a graph
    u64 stable[k_steps] = {};            // the names of the steps
    u64 settled[k_steps] = {};           // and those for a graph that is settled before them
    LevelNames levels[k_max_level - 1];  // of the levels 2 and 3
};

enum class ValueType : u8
{
    I32,
    I64,
    F32,
    F64,
};

/// The bits that a value counts by: those of the integer as i64, and of the number as f64 with one zero and one NaN.
/// Those of a number follow from its own bits without arithmetic on it, so that they are the same where denormal numbers
/// are flushed to zero, as XLA does on the CPU.
[[nodiscard]] MYMYR_HD u64 value_bits(i64 x) { return static_cast<u64>(x); }
[[nodiscard]] MYMYR_HD u64 value_bits(f64 x)
{
    constexpr u64 infinity = 0x7FF0000000000000ULL, sign = 0x8000000000000000ULL;
#if defined(__CUDA_ARCH__)
    const u64 bits = static_cast<u64>(__double_as_longlong(x));
#else
    const u64 bits = std::bit_cast<u64>(x);
#endif
    const u64 magnitude = bits & ~sign;
    return magnitude > infinity ? 0x7FF8000000000000ULL : magnitude == 0 ? 0 : bits;
}
[[nodiscard]] MYMYR_HD u64 value_bits(f32 x)
{
#if defined(__CUDA_ARCH__)
    const u32 bits = static_cast<u32>(__float_as_int(x));
#else
    const u32 bits = std::bit_cast<u32>(x);
#endif
    const u32 magnitude = bits & 0x7FFFFFFFU;
    if (magnitude > 0x7F800000U)
        return 0x7FF8000000000000ULL;
    if (magnitude == 0)
        return 0;
    u64 exponent = magnitude >> 23, fraction = magnitude & 0x7FFFFFU;
    if (exponent == 0xFF)
        exponent = 0x7FF;
    else
    {
        exponent += 1023 - 127;
        if (magnitude < 0x800000U)  // a denormal number, a normal one as f64
        {
            for (++exponent; (fraction & 0x800000U) == 0; --exponent)
                fraction <<= 1;
            fraction &= 0x7FFFFFU;
        }
    }
    return u64{bits >> 31} << 63 | exponent << 52 | fraction << 29;
}

/// An array of values.
struct ValueView
{
    const void* data = nullptr;
    ValueType type = ValueType::I32;

    [[nodiscard]] MYMYR_HD u64 bits(u64 i) const
    {
        switch (type)
        {
            case ValueType::I32: return value_bits(static_cast<i64>(static_cast<const i32*>(data)[i]));
            case ValueType::I64: return value_bits(static_cast<const i64*>(data)[i]);
            case ValueType::F32: return value_bits(static_cast<const f32*>(data)[i]);
            default: return value_bits(static_cast<const f64*>(data)[i]);
        }
    }
};

/// A value array with an entry for every entity of one role: the entries [offsets[g], offsets[g + 1]) are those of
/// graph g's entities entity[i].
template<class I>
struct FieldView
{
    const I* offsets = nullptr;
    const I* entity = nullptr;
    ValueView values;
};

/// The arrays of a batch as the refinement reads them, I the index type. Offsets are read up to the live graphs only.
template<class I>
struct BatchView
{
    u64 graphs = 0;  // the live graphs, which the cells of the relation layout are laid out for
    u32 relations = 0;
    bool relation_major = false;
    const I* num_objects = nullptr;
    const I* entity_offsets = nullptr;
    const u8* entity_role = nullptr;  // null when the entity arrays are implicit
    const I* entity_ref = nullptr;    // null likewise
    const I* relation_offsets = nullptr;
    const I* relation_arg_offsets = nullptr;
    const I* relation_args = nullptr;
    // A batch that holds the Simple graph alone has these instead of the relation offsets: a graph's tuples are its
    // nodes behind those of its entities, relation after relation, and the first half of its edges leads from the
    // entities of the tuples to them, position after position. relation_args is the source row of the edges.
    bool simple = false;
    const I* node_offsets = nullptr;
    const i32* node_label = nullptr;  // that of relation r is first_label + r
    const I* edge_offsets = nullptr;
    i32 first_label = 0;
    // values
    ValueView numeric;                     // the values of the numeric tuples, or of the nodes of the Simple graph
    // [graphs] graph layout with numeric relations: the sum of other_tuples over the graphs up to g, itself included
    const u64* numeric_skip = nullptr;
    const FieldView<I>* fields = nullptr;  // [RuleView::fields]
    // shared statics
    u32 static_relations = 0;  // 0: the batch has no static blocks
    u64 static_instances = 0;  // the entries of static_task_ids; those past the live instances are 0
    const i32* task_ids = nullptr;
    const i32* static_task_ids = nullptr;
    const I* static_relation = nullptr;
    const I* static_offsets = nullptr;
    const I* static_arg_offsets = nullptr;
    const I* static_args = nullptr;

    [[nodiscard]] MYMYR_HD u64 segment(u64 g, u32 r) const
    {
        return relation_major ? u64{r} * graphs + g : g * relations + r;
    }
    /// The tuples of the graphs, the static blocks not counted.
    [[nodiscard]] MYMYR_HD u64 tuples() const
    {
        return simple ? static_cast<u64>(node_offsets[graphs]) - static_cast<u64>(entity_offsets[graphs])
                      : static_cast<u64>(relation_offsets[graphs * relations]);
    }
    /// What the entity 0 of graph g is called in relation_args.
    [[nodiscard]] MYMYR_HD I first_entity(u64 g) const { return simple ? node_offsets[g] : entity_offsets[g]; }
    /// Graph layout: the tuples of graph g of the relations before `first_numeric`.
    [[nodiscard]] MYMYR_HD u64 other_tuples(u32 first_numeric, u64 g) const
    {
        return static_cast<u64>(relation_offsets[g * relations + first_numeric] - relation_offsets[g * relations]);
    }
    /// The entry of `numeric` for the tuple t of graph g.
    [[nodiscard]] MYMYR_HD u64 value_of(const RuleView& rule, u64 g, u64 t) const
    {
        if (simple)
            return t + static_cast<u64>(entity_offsets[g + 1]);
        return t - (relation_major ? static_cast<u64>(relation_offsets[u64{rule.first_numeric} * graphs])
                                   : numeric_skip[g]);
    }
    /// The static block of graph g: the index of its instance among the ascending live instances.
    [[nodiscard]] MYMYR_HD u64 block(u64 g) const
    {
        const i32 task = task_ids[g];
        u64 lo = 0, hi = static_instances;
        while (lo + 1 < hi)
        {
            const u64 mid = lo + (hi - lo) / 2;
            // an entry 0 behind the first one is unused capacity
            if (static_task_ids[mid] != 0 && static_task_ids[mid] <= task)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    }
};

/// A non-empty cell of a graph: the tuples of one relation.
template<class I>
struct Cell
{
    I tuple;         // its first tuple: of the batch, or of the graph's static block
    I arg;           // its first argument in relation_args or static_args
    u32 relation;
    u32 tuples;
    u32 args;        // the arguments of the graph's cells before it
    i32 key_entity;  // a static cell with a predicate slot: the graph-local virtual node of its predicate
    bool fixed;      // the cell is of the static block, whose entities are graph-local
};

/// The arguments of graph g's tuples, those of its static block included.
template<class I>
[[nodiscard]] MYMYR_HD u64 arguments_of(const RuleView& rule, const BatchView<I>& batch, u64 g)
{
    u64 count = 0;
    if (batch.simple)
        count = static_cast<u64>(batch.edge_offsets[g + 1] - batch.edge_offsets[g]) / 2;
    else if (batch.relation_major)
        for (u32 r = 0; r < batch.relations; ++r)
        {
            const u64 s = batch.segment(g, r);
            count += static_cast<u64>(batch.relation_arg_offsets[s + 1] - batch.relation_arg_offsets[s]);
        }
    else
        count = static_cast<u64>(batch.relation_arg_offsets[(g + 1) * batch.relations] -
                                 batch.relation_arg_offsets[g * batch.relations]);
    if (rule.statics && batch.static_relations != 0)
    {
        const u64 first = batch.block(g) * batch.static_relations;
        count += static_cast<u64>(batch.static_arg_offsets[first + batch.static_relations] -
                                  batch.static_arg_offsets[first]);
    }
    return count;
}

/// The scratch of one graph with n entities and a arguments (arguments_of). Only `slot` has to be cleared, once before
/// its first use. The lanes that share it may go on from graph to graph without a sync() of their own.
template<class I>
struct Scratch
{
    Cell<I>* cells = nullptr;  // [relations + static_relations]
    u64* color = nullptr;      // [n]
    u64* next = nullptr;       // [n]
    u64* message = nullptr;    // [a] with Neighbors::Set
    u64* slot = nullptr;       // [slots], slots >= slot_extent(rule, n, a): entries of earlier epochs are free
    u64 slots = 0;
    u32 epoch = 1;  // the first epoch that no entry of `slot` has; left at the first unused one, on every lane
};
/// The words of Scratch::slot for a graph of n entities and a arguments.
[[nodiscard]] MYMYR_HD constexpr u64 slot_extent(const RuleView& rule, u64 n, u64 a)
{
    return 2 * (rule.set && a > n ? a : n);
}

/// The memory operations of the lanes that share a graph. SoloMemory is that of a single lane; a device's are atomic.
///   add(at, x)                     at += x
///   mark(at, bits)                 at |= bits
///   load(at)                       what at is, while other lanes may exchange it
///   exchange(at, expected, value)  at = value if at == expected; returns what at was
struct SoloMemory
{
    MYMYR_HD void add(u64& at, u64 x) const { at += x; }
    MYMYR_HD void mark(u64& at, u64 bits) const { at |= bits; }
    [[nodiscard]] MYMYR_HD u64 load(u64& at) const { return at; }
    MYMYR_HD u64 exchange(u64& at, u64 expected, u64 value) const
    {
        const u64 was = at;
        if (was == expected)
            at = value;
        return was;
    }
};

/// Enters `entry` into the open-addressing table slots[0, size) from slot `at` on, unless it holds an equal one
/// (`equal(held)`), and returns the entry that it holds. `is_free(held)` says which slots are free. Equal entries must
/// begin at the same slot, and the table must have a free one left.
template<class Memory, class Free, class Equal>
MYMYR_HD u64 enter(const Memory& memory, u64* slots, u64 size, u64 at, u64 entry, const Free& is_free,
                   const Equal& equal)
{
    for (;;)
    {
        u64 held = memory.load(slots[at]);
        if (is_free(held))
        {
            const u64 was = memory.exchange(slots[at], held, entry);
            if (was == held)
                return entry;
            held = was;
        }
        if (equal(held))
            return held;
        at = at + 1 == size ? 0 : at + 1;
    }
}
/// The slot of `size` that a table begins at for a hash. `size` is at most 2^34.
[[nodiscard]] MYMYR_HD u64 slot_of(u64 hash, u64 size) { return ((hash >> 34) * size) >> 30; }

/// The next epoch of the scratch, one that no entry of its slots has: when the epochs end, the slots are cleared and
/// they start again. The lanes are in step before it.
template<class Group, class Table>
[[nodiscard]] MYMYR_HD u32 next_epoch(const Group& grp, Table& scratch)
{
    if (scratch.epoch == ~u32{0})
    {
        for (u64 at = grp.lane(); at < scratch.slots; at += grp.size())
            scratch.slot[at] = 0;
        grp.sync();
        scratch.epoch = 1;
    }
    return scratch.epoch++;
}

/// The cells of a batch that holds the Simple graph alone.
template<class I, class Group>
MYMYR_HD u32 list_simple_cells(const RuleView& rule, const BatchView<I>& batch, u64 g, const Group& grp, Cell<I>* cells)
{
    const u64 end = static_cast<u64>(batch.node_offsets[g + 1]);
    const u64 entities = static_cast<u64>(batch.entity_offsets[g + 1]);
    u64 v = static_cast<u64>(batch.node_offsets[g]) + (entities - static_cast<u64>(batch.entity_offsets[g]));
    u64 arg = static_cast<u64>(batch.edge_offsets[g]);
    u32 count = 0, args = 0;
    while (v < end)
    {
        const i32 label = batch.node_label[v];
        u64 lo = v, hi = end;  // the last node of this label is in [lo, hi)
        for (u64 reach = 1; lo + reach < hi; reach *= 2)
            if (batch.node_label[lo + reach] == label)
                lo += reach;
            else
                hi = lo + reach;
        while (lo + 1 < hi)
        {
            const u64 mid = lo + (hi - lo) / 2;
            if (batch.node_label[mid] == label)
                lo = mid;
            else
                hi = mid;
        }
        const u32 r = static_cast<u32>(label - batch.first_label), tuples = static_cast<u32>(hi - v);
        const u32 places = tuples * rule.arity[r];
        if ((rule.flags[r] & k_relation_used) != 0)
        {
            if (grp.lane() == 0)
                cells[count] = {static_cast<I>(v - entities), static_cast<I>(arg), r, tuples, args, -1, false};
            ++count;
            args += places;
        }
        arg += places;
        v = hi;
    }
    return count;
}

/// Lists the non-empty cells of the participating relations of graph g, those of the static block first, and returns
/// their number. The lanes may read them after a sync(). It begins with one, since a lane may still read what the
/// scratch holds of the graph before.
template<class I, class Group>
MYMYR_HD u32 list_cells(const RuleView& rule, const BatchView<I>& batch, u64 g, const Group& grp, Cell<I>* cells)
{
    grp.sync();
    if (batch.simple)
        return list_simple_cells(rule, batch, g, grp, cells);
    u32 count = 0, args = 0;
    const auto place = [&](const Cell<I>& cell, bool has)
    {
        u32 listed = 0, listed_args = 0;
        const u32 at = grp.exclusive_scan(has ? 1u : 0u, listed);
        const u32 before = grp.exclusive_scan(has ? cell.tuples * rule.arity[cell.relation] : 0u, listed_args);
        if (has)
        {
            cells[count + at] = cell;
            cells[count + at].args = args + before;
        }
        count += listed;
        args += listed_args;
    };
    if (rule.statics && batch.static_relations != 0)
    {
        const u64 first = batch.block(g) * batch.static_relations;
        const u64 entities = static_cast<u64>(batch.entity_offsets[g]);
        const u32 n = static_cast<u32>(static_cast<u64>(batch.entity_offsets[g + 1]) - entities);
        for (u32 base = 0; base < batch.static_relations; base += grp.size())
        {
            const u32 k = base + grp.lane();
            Cell<I> cell{};
            bool has = false;
            if (k < batch.static_relations)
            {
                const u32 r = static_cast<u32>(batch.static_relation[k]);
                const u32 tuples = static_cast<u32>(batch.static_offsets[first + k + 1] -
                                                    batch.static_offsets[first + k]);
                has = tuples != 0 && (rule.flags[r] & k_relation_used) != 0;
                if (has)
                {
                    cell = {static_cast<I>(batch.static_offsets[first + k] - batch.static_offsets[first]),
                            batch.static_arg_offsets[first + k], r, tuples, 0, -1, true};
                    if (rule.key_position[r] >= 0)
                    {
                        const I key = batch.static_args[static_cast<u64>(cell.arg) +
                                                        static_cast<u32>(rule.key_position[r])];
                        for (u32 e = static_cast<u32>(batch.num_objects[g]); e < n && cell.key_entity < 0; ++e)
                            if (batch.entity_role[entities + e] == k_virtual_role &&
                                batch.entity_ref[entities + e] == key)
                                cell.key_entity = static_cast<i32>(e);
                    }
                }
            }
            place(cell, has);
        }
    }
    for (u32 base = 0; base < batch.relations; base += grp.size())
    {
        const u32 r = base + grp.lane();
        Cell<I> cell{};
        bool has = false;
        if (r < batch.relations && (rule.flags[r] & k_relation_used) != 0)
        {
            const u64 s = batch.segment(g, r);
            const u32 tuples = static_cast<u32>(batch.relation_offsets[s + 1] - batch.relation_offsets[s]);
            has = tuples != 0;
            cell = {batch.relation_offsets[s], batch.relation_arg_offsets[s], r, tuples, 0, -1, false};
        }
        place(cell, has);
    }
    return count;
}

/// The entities of one cell's tuples by graph-local id.
template<class I>
struct CellArgs
{
    const I* args;
    I base;            // that of the graph's first entity; 0 for the graph-local ids of a static block
    u32 key_position;  // the predicate slot of a static cell, else past every position
    u32 key_entity;

    /// `first`: BatchView::first_entity of the graph.
    MYMYR_HD CellArgs(const RuleView& rule, const BatchView<I>& batch, I first, const Cell<I>& cell)
        : args((cell.fixed ? batch.static_args : batch.relation_args) + cell.arg),
          base(cell.fixed ? I{0} : first),
          key_position(cell.fixed && rule.key_position[cell.relation] >= 0
                           ? static_cast<u32>(rule.key_position[cell.relation])
                           : ~0u),
          key_entity(static_cast<u32>(cell.key_entity))
    {
    }
    [[nodiscard]] MYMYR_HD u32 entity(const I* tuple, u32 p) const
    {
        return p == key_position ? key_entity : static_cast<u32>(tuple[p] - base);
    }
};

/// What a tuple's colour begins with at every level: the name of its relation and its value. `i` counts the tuples of
/// the cell.
template<class I>
[[nodiscard]] MYMYR_HD u64 tuple_salt(const RuleView& rule, const BatchView<I>& batch, u64 g, const Cell<I>& cell,
                                      u32 i)
{
    const u64 name = rule.relation[cell.relation];
    if ((rule.flags[cell.relation] & k_relation_valued) == 0)
        return name;
    return name + hash::mix64(batch.numeric.bits(batch.value_of(rule, g, static_cast<u64>(cell.tuple) + i)) ^
                              rule.numeric);
}

/// Whether a cell can send one entity the same message twice. Messages name their relation and position, so a single
/// tuple cannot, and neither can distinct unary tuples.
template<class I>
[[nodiscard]] MYMYR_HD bool can_repeat(const RuleView& rule, const Cell<I>& cell)
{
    return cell.tuples > 1 &&
           !(rule.arity[cell.relation] == 1 && (rule.flags[cell.relation] & k_relation_distinct) != 0);
}

/// The colours of level 1 of one graph, held in its scratch. Every lane of the group makes one and calls the same
/// functions in the same order.
template<class I, class Group, class Memory>
class GraphColors
{
public:
    /// Lists the graph's cells and gives its entities their labels.
    MYMYR_HD GraphColors(const RuleView& rule, const BatchView<I>& batch, u64 g, const Group& grp, const Memory& memory,
                         Scratch<I>& scratch)
        : m_rule(rule), m_batch(batch), m_grp(grp), m_memory(memory), m_scratch(scratch), m_graph(g),
          m_first(batch.entity_offsets[g]), m_args_first(batch.first_entity(g)),
          m_n(static_cast<u32>(batch.entity_offsets[g + 1] - batch.entity_offsets[g])),
          m_objects(static_cast<u32>(batch.num_objects[g])), m_cells(list_cells(rule, batch, g, grp, scratch.cells))
    {
        const u32 lanes = grp.size(), lane = grp.lane();
        for (u32 e = lane; e < m_n; e += lanes)
        {
            scratch.color[e] = e < rule.constants && e < m_objects ? rule.constant[e] : rule.role[role(e)];
            scratch.next[e] = 0;
        }
        grp.sync();
        if (rule.fields != 0)
            add_fields();
        if (m_n > m_objects)
            leave_out_untouched();
    }

    /// The cells that Scratch::cells lists.
    [[nodiscard]] MYMYR_HD u32 cells() const { return m_cells; }

    /// `report(e, color)` for the entities of this lane, by graph-local id; the colour 0 is that of an entity that is
    /// not there.
    template<class Report>
    MYMYR_HD void entities(const Report& report) const
    {
        for (u32 e = m_grp.lane(); e < m_n; e += m_grp.size())
            report(e, m_scratch.color[e]);
    }

    /// Computes the colours of the graph's tuples over those of its entities. With `send` the entities are sent their
    /// messages, which step() takes in; with `all` every tuple of this lane is reported, `report(cell, i, color)` for
    /// the i-th of its cell. Returns this lane's part of the graph's colour for the tuples without entities.
    template<class Report>
    MYMYR_HD u64 tuples(bool send, bool all, const Report& report) const
    {
        const u32 lanes = m_grp.size();
        u64 loose = 0;
        u32 skew = m_grp.lane();
        for (u32 c = 0; c < m_cells; ++c)
        {
            const Cell<I> cell = m_scratch.cells[c];
            const u32 arity = m_rule.arity[cell.relation];
            if (arity != 0 && !send && !all)
                continue;
            const CellArgs<I> of(m_rule, m_batch, m_args_first, cell);
            const bool defer = m_rule.set && can_repeat(m_rule, cell);
            for (u32 i = skew; i < cell.tuples; i += lanes)
            {
                const I* tuple = of.args + u64{i} * arity;
                u64 sum = tuple_salt(m_rule, m_batch, m_graph, cell, i);
                for (u32 p = 0; p < arity; ++p)
                    sum += hash::mix64(m_scratch.color[of.entity(tuple, p)] ^ m_rule.read[p]);
                const u64 color = hash::mix64(sum);
                if (all)
                    report(cell, i, color);
                if (arity == 0)
                    loose += hash::mix64(color + m_rule.tuple);
                if (!send)
                    continue;
                for (u32 p = 0; p < arity; ++p)
                {
                    const u64 message = hash::mix64(color + m_rule.send[p]);
                    if (defer)
                        m_scratch.message[u64{cell.args} + u64{i} * arity + p] = message;
                    else
                        m_memory.add(m_scratch.next[of.entity(tuple, p)], message);
                }
            }
            skew = (skew + lanes - cell.tuples % lanes) % lanes;
        }
        return loose;
    }

    /// The next colours of the entities, from the messages of tuples(true, ..).
    MYMYR_HD void step() const
    {
        m_grp.sync();
        if (m_rule.set)
            send_distinct();
        for (u32 e = m_grp.lane(); e < m_n; e += m_grp.size())
        {
            if (m_scratch.color[e] != 0)
                m_scratch.color[e] = hash::mix64(m_scratch.color[e] * k_carry + m_scratch.next[e]);
            m_scratch.next[e] = 0;
        }
        m_grp.sync();
    }

    /// The colour of the graph over the present colours of its entities, on every lane. `loose` is what tuples()
    /// returned to the lane.
    [[nodiscard]] MYMYR_HD u64 graph(u64 loose) const
    {
        u64 sum = loose;
        for (u32 e = m_grp.lane(); e < m_n; e += m_grp.size())
            if (m_scratch.color[e] != 0)
                sum += hash::mix64(m_scratch.color[e] + m_rule.node);
        return hash::mix64(m_rule.graph + m_grp.sum(sum));
    }

    /// The number of different colours of the entities, and of the entities that are there, on every lane. The lanes
    /// are in step before it.
    [[nodiscard]] MYMYR_HD u32 distinct(u32& present) const
    {
        const u32 epoch = next_epoch(m_grp, m_scratch);
        const u64 size = 2 * u64{m_n};
        u32 mine = 0, there = 0;
        for (u32 e = m_grp.lane(); e < m_n; e += m_grp.size())
        {
            const u64 color = m_scratch.color[e];
            if (color == 0)
                continue;
            ++there;
            mine += enter_key(color, size, m_scratch.slot, epoch, e,
                              [&](u32 other) { return m_scratch.color[other] == color; })
                        ? 1
                        : 0;
        }
        present = m_grp.sum(there);
        return m_grp.sum(mine);
    }

private:
    [[nodiscard]] MYMYR_HD u32 role(u32 e) const
    {
        return e < m_objects         ? 0
               : m_batch.entity_role ? m_batch.entity_role[static_cast<u64>(m_first) + e]
                                     : k_auxiliary_role;
    }

    /// Adds the values of the entities to their labels.
    MYMYR_HD void add_fields() const
    {
        const u32 lanes = m_grp.size(), lane = m_grp.lane();
        for (u32 f = 0; f < m_rule.fields; ++f)
        {
            if (m_rule.field[f] == 0)
                continue;
            const FieldView<I>& field = m_batch.fields[f];
            const u64 end = static_cast<u64>(field.offsets[m_graph + 1]);
            for (u64 i = static_cast<u64>(field.offsets[m_graph]) + lane; i < end; i += lanes)
                m_memory.add(m_scratch.next[static_cast<u32>(field.entity[i] - m_first)],
                             hash::mix64(field.values.bits(i) ^ m_rule.field[f]));
        }
        m_grp.sync();
        for (u32 e = lane; e < m_n; e += lanes)
        {
            if ((m_rule.role_flags[role(e)] & k_role_valued) != 0)
                m_scratch.color[e] = hash::mix64(m_scratch.color[e] + m_scratch.next[e]);
            m_scratch.next[e] = 0;
        }
        m_grp.sync();
    }

    /// Takes the colour of the entities that stand for tuples of which none takes part.
    MYMYR_HD void leave_out_untouched() const
    {
        const u32 lanes = m_grp.size(), lane = m_grp.lane();
        u32 skew = lane;
        for (u32 c = 0; c < m_cells; ++c)
        {
            const Cell<I> cell = m_scratch.cells[c];
            const CellArgs<I> of(m_rule, m_batch, m_args_first, cell);
            const u32 arity = m_rule.arity[cell.relation];
            for (u32 i = skew; i < cell.tuples; i += lanes)
                for (u32 p = 0; p < arity; ++p)
                    if (const u32 e = of.entity(of.args + u64{i} * arity, p); e >= m_objects)
                        m_memory.mark(m_scratch.next[e], 1);
            skew = (skew + lanes - cell.tuples % lanes) % lanes;
        }
        m_grp.sync();
        for (u32 e = lane; e < m_n; e += lanes)
            if (e >= m_objects)
            {
                if (m_scratch.next[e] == 0 && (m_rule.role_flags[role(e)] & k_role_of_tuples) != 0)
                    m_scratch.color[e] = 0;
                m_scratch.next[e] = 0;
            }
        m_grp.sync();
    }

    /// Enters `key` into the table of `size` slots unless it holds an equal key of this epoch (`equal(other)`); returns
    /// whether it was entered.
    template<class Equal>
    MYMYR_HD bool enter_key(u64 hash, u64 size, u64* slots, u32 epoch, u32 key, const Equal& equal) const
    {
        const u64 entry = u64{epoch} << 32 | key;
        return enter(
                   m_memory, slots, size, slot_of(hash, size), entry, [&](u64 held) { return (held >> 32) != epoch; },
                   [&](u64 held) { return equal(static_cast<u32>(held)); }) == entry;
    }

    /// Sends the deferred messages, each (message, entity) of a cell once: by the first lane that enters it into the
    /// cell's slots. Equal messages of an entity come from one cell, since they name the relation and the position.
    MYMYR_HD void send_distinct() const
    {
        const u32 lanes = m_grp.size(), epoch = next_epoch(m_grp, m_scratch);
        u32 skew = m_grp.lane();
        for (u32 c = 0; c < m_cells; ++c)
        {
            const Cell<I> cell = m_scratch.cells[c];
            const CellArgs<I> of(m_rule, m_batch, m_args_first, cell);
            const u32 arity = m_rule.arity[cell.relation];
            if (can_repeat(m_rule, cell))
            {
                const u64* messages = m_scratch.message + cell.args;
                const u64 size = 2 * u64{cell.tuples} * arity;
                for (u32 i = skew; i < cell.tuples; i += lanes)
                    for (u32 p = 0; p < arity; ++p)
                    {
                        const u32 k = i * arity + p;
                        const u32 e = of.entity(of.args + u64{i} * arity, p);
                        if (enter_key(hash::mix64(messages[k] + e), size, m_scratch.slot + 2 * u64{cell.args}, epoch, k,
                                      [&](u32 other)
                                      { return messages[other] == messages[k] && of.args[other] == of.args[k]; }))
                            m_memory.add(m_scratch.next[e], messages[k]);
                    }
            }
            skew = (skew + lanes - cell.tuples % lanes) % lanes;
        }
        m_grp.sync();
    }

    const RuleView& m_rule;
    const BatchView<I>& m_batch;
    const Group& m_grp;
    const Memory& m_memory;
    Scratch<I>& m_scratch;
    u64 m_graph;
    I m_first, m_args_first;  // the graph's first entity in the entity arrays and in the arguments
    u32 m_n, m_objects, m_cells;
};

/// The colours of graph g after 0, 1, .., rounds rounds of level 1. They go to `sink`, by the lane that computed them:
///
///   sink.graph(round, color)      of the graph
///   sink.entity(round, e, color)  of the entity e of the batch; color 0: it is not there
///   sink.tuple(round, t, color)   with `tuples`, of the tuple t of the batch; those of a static block have no place
///
/// The nodes of relations and entities that take no part are not reported, or with the colour 0.
template<class I, class Group, class Memory, class Sink>
MYMYR_HD void refine_graph(const RuleView& rule, const BatchView<I>& batch, u64 g, u32 rounds, bool tuples,
                           const Group& grp, const Memory& memory, Scratch<I>& scratch, Sink& sink)
{
    const u64 base = static_cast<u64>(batch.entity_offsets[g]);
    const GraphColors<I, Group, Memory> colors(rule, batch, g, grp, memory, scratch);
    for (u32 round = 0;; ++round)
    {
        colors.entities([&](u32 e, u64 color) { sink.entity(round, base + e, color); });
        const u64 loose = colors.tuples(round != rounds, tuples, [&](const Cell<I>& cell, u32 i, u64 color)
                                        {
                                            if (!cell.fixed)
                                                sink.tuple(round, static_cast<u64>(cell.tuple) + i, color);
                                        });
        const u64 color = colors.graph(loose);
        if (grp.lane() == 0)
            sink.graph(round, color);
        if (round == rounds)
            break;
        colors.step();
    }
}

/// How the refinement of a graph to its stable colours ended.
enum class Outcome : u8
{
    Stable,  // the colours of the step asked for went to the sink
    Cut,     // the rounds of a step were too few: sink.graph(0, -1, false), and nothing else
    Open,    // the graph is not settled below the step asked for, and nothing went to the sink
};
struct StableResult
{
    Outcome outcome = Outcome::Open;
    // of a graph that is Open
    u64 color = 0;  // its stable colour of level 1
    u32 cells = 0;  // the cells that the scratch lists

    /// The stable colour of level 1 of an entity whose colour in the scratch is `last`, not 0: what stable_tuples reads
    /// as TupleGraph::label.
    [[nodiscard]] MYMYR_HD u64 label(u64 last) const { return hash::mix64(color * k_carry + last); }
};

/// The stable colours of a graph at the step `asked`, over its colours at the end of `step`: the same step, or one at
/// which it is settled.
struct StableNames
{
    u64 link[k_steps] = {};
    u32 links;

    MYMYR_HD StableNames(const RuleView& rule, u64 graph, u32 step, u32 asked) : links(asked - step + 1)
    {
        link[0] = hash::mix64(graph * k_carry + rule.stable[step]);
        for (u32 i = 1; i < links; ++i)
            link[i] = hash::mix64(link[i - 1] * k_carry + rule.settled[step + i]);
    }
    [[nodiscard]] MYMYR_HD u64 graph() const { return link[links - 1]; }
    /// Of an entity or a tuple.
    [[nodiscard]] MYMYR_HD u64 operator()(u64 color) const
    {
        for (u32 i = 0; i < links; ++i)
            color = hash::mix64(link[i] * k_carry + color);
        return color;
    }
};

/// The stable colours of level 1 of graph g, found within `max_rounds` rounds (at least 1): a graph whose classes are
/// final after s rounds needs s + 1 of them. If level 1 is the step `asked` (step_of), or the graph is settled there,
/// the colours of that step go to `sink`, first the graph's and then the others by the lane that computed them:
///
///   sink.graph(color, round, settled)  of the graph, its s at the step asked for (0 if it is settled below), and
///                                      whether it is settled there
///   sink.entity(e, color)              of the entity e of the batch; color 0: it is not there
///   sink.tuple(t, color)               with `tuples`, of the tuple t of the batch
///
/// The scratch holds the last colours of the entities when it returns, 0 for one that is not there, and
/// StableResult::label makes the stable ones of them. The result is the same on every lane.
template<class I, class Group, class Memory, class Sink>
MYMYR_HD StableResult stable_graph(const RuleView& rule, const BatchView<I>& batch, u64 g, u32 asked, u32 max_rounds,
                                   bool tuples, const Group& grp, const Memory& memory, Scratch<I>& scratch, Sink& sink)
{
    const u64 base = static_cast<u64>(batch.entity_offsets[g]);
    const GraphColors<I, Group, Memory> colors(rule, batch, g, grp, memory, scratch);
    const auto nothing = [](const Cell<I>&, u32, u64) {};
    u32 present = 0;
    u32 classes = colors.distinct(present);
    for (u32 round = 0; round < max_rounds; ++round)
    {
        colors.tuples(true, false, nothing);
        colors.step();
        const u32 now = colors.distinct(present);
        if (now != classes)
        {
            classes = now;
            continue;
        }
        const u64 color = colors.graph(colors.tuples(false, false, nothing));
        if (asked != 0 && now != present)
            return {Outcome::Open, StableNames(rule, color, 0, 0).graph(), colors.cells()};
        const StableNames named(rule, color, 0, asked);
        if (grp.lane() == 0)
            sink.graph(named.graph(), asked == 0 ? static_cast<i32>(round) : 0, now == present);
        colors.entities([&](u32 e, u64 c) { sink.entity(base + e, c == 0 ? 0 : named(c)); });
        if (tuples)
            colors.tuples(false, true, [&](const Cell<I>& cell, u32 i, u64 c)
                          {
                              if (!cell.fixed)
                                  sink.tuple(static_cast<u64>(cell.tuple) + i, named(c));
                          });
        return {Outcome::Stable};
    }
    if (grp.lane() == 0)
        sink.graph(u64{0}, -1, false);
    return {Outcome::Cut};
}

// ------------------------------------------------------------------------------------------------ host

/// The colour of a name: the 64-bit FNV-1a hash of (k_hash_version, kind, name), mixed.
[[nodiscard]] u64 name_color(std::string_view kind, std::string_view name);

struct Options
{
    /// What takes no part, as if the batch did not have it. A name is a lane (to_string(Lane)), the group "goals" (the
    /// relations of the goal itself: lanes goal, goal_satisfaction and goal_derivation at level 0), a relation, or a
    /// value array ("numeric_values", "history_dt", "<collection>_<field>"); "lane:", "relation:" or "value:" in front
    /// says which when a name has several meanings. An entity that stands for a tuple goes with it, and the history
    /// steps with the lane history. The relations that a definition declares are in the lane custom alone.
    std::vector<std::string> ignore;
    Neighbors neighbors = Neighbors::Multiset;
};

/// How the graphs of one schema are read. Immutable. Schemas of one schema_fingerprint give equal rules for equal
/// options.
class Rule
{
public:
    /// Throws std::invalid_argument ("mymyr: wl: ...") for a name of `ignore` that is unknown or has several meanings,
    /// and for a lane that no relation is in if the schema is of a definition with relations of its own.
    [[nodiscard]] static std::shared_ptr<const Rule> create(const EncodingSchema& schema, const Options& options = {});
    [[nodiscard]] const RuleView& view() const noexcept { return m_view; }
    /// Throws std::invalid_argument unless level k reads the graphs: k is 1, 2 or 3, and above 1 no relation that takes
    /// part has more than k_max_tuple_places places.
    void check_level(u32 k) const;

    Rule(const Rule&) = delete;
    Rule& operator=(const Rule&) = delete;

private:
    Rule() = default;

    std::vector<std::string> m_name;  // of the relations
    std::vector<u64> m_role, m_constant, m_relation, m_field, m_read, m_send;
    std::vector<u8> m_role_flags, m_flags;
    std::vector<u32> m_arity;
    std::vector<i32> m_key_position;
    RuleView m_view;
};

/// An array of a batch, in host or device memory.
struct ArrayRef
{
    const void* data = nullptr;
    rl::DType dtype;
    u64 extent = 0;  // its entries
};

/// The array of a name, or none if the batch does not have it.
using FindArray = std::function<std::optional<ArrayRef>(std::string_view name)>;

/// The view of a batch of `schema` over the arrays that `find` gives, of which `graphs` graphs are live. I is the
/// schema's index type, i32 or i64. No array is read, so that they may be in any memory. The view lacks what is no
/// array of the batch: BatchView::fields, whose entries come beside it, and BatchView::numeric_skip where it needs one.
/// Throws std::invalid_argument for an array that is missing and for values that no ValueType has.
template<class I>
[[nodiscard]] std::pair<BatchView<I>, std::vector<FieldView<I>>> view_of(const EncodingSchema& schema, u64 graphs,
                                                                         const FindArray& find);

/// The arrays of a batch of `schema` that view_of asks for, with their dtypes.
[[nodiscard]] std::vector<std::pair<std::string, rl::DType>> array_names(const EncodingSchema& schema);

/// The arrays of a host batch with either index type.
struct BatchArrays
{
    IndexType index = IndexType::I32;
    u64 graphs = 0;        // the graphs of the batch
    u64 graph_extent = 0;  // the extent of the arrays over graphs: the graphs, or their capacity
    u64 entities = 0;      // the extent of the arrays over entities, likewise
    u64 tuples = 0;        // the tuples of the graphs, the static blocks not counted
    BatchView<i32> narrow;
    BatchView<i64> wide;
    std::shared_ptr<const void> owned;  // what the views read that the bundle does not have

    /// The arrays of `arrays`, a batch of `schema` in host memory that did not overflow. The bundle must outlive them.
    /// The tuples of a batch that holds the Simple graph alone are read from its nodes and edges, in their order.
    [[nodiscard]] static BatchArrays of(const rl::ArrayBundle& arrays, const EncodingSchema& schema);
    /// The same over the arrays of host memory that `find` gives, of which `graphs` graphs are live. The results may
    /// have more entities and tuples than the batch: set the extents of the result to them.
    [[nodiscard]] static BatchArrays over(const EncodingSchema& schema, u64 graphs, const FindArray& find);
};

struct Limits
{
    /// The most rounds that a step of the stable colours runs. A graph that needs more at a step up to the one asked
    /// for has the colours 0 and the round -1.
    std::optional<u32> max_rounds;
    /// Levels 2 and 3: the most entities of a graph that level k refines, at most most_entities(k); 0: as many as give
    /// k_max_node_tuples k-tuples. entity_limit says what this makes of level 2 on the way to level 3.
    u64 max_entities = 0;
};

/// The threads that the functions below use for a batch of `graphs`: at most `threads`, one per graph, and at level 1
/// one per 256 graphs.
[[nodiscard]] constexpr u32 threads_for(u32 k, u64 graphs, u32 threads)
{
    const u64 useful = k == 1 ? graphs / 256 + (graphs % 256 != 0) : graphs;
    return static_cast<u32>(std::min<u64>(threads, std::max<u64>(1, useful)));
}

/// The colours after 0, 1, .., rounds rounds of level k from the labels, of the G = batch.graph_extent graphs, E =
/// batch.entities entities and T = batch.tuples tuples; 0 for unused capacity. A null pointer is not written. Level 1
/// has the same colours in both variants. Returns the status, 0. Throws std::invalid_argument for a level other than 1,
/// 2 and 3, and above level 1 for a relation of more than 256 places and a graph of more entities than the limit. With
/// `too_large` such a graph is no error, as in a call on a device: it has the colours 0, the status the bit
/// k_too_large, and `too_large` gets the graph_word of the first one, k_no_graph if there is none (wl_launch.hpp).
u32 refine(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, Variant variant, u32 rounds,
           const Limits& limits, u64* graph /* [rounds + 1, G] */, u64* entity /* [rounds + 1, E] */,
           u64* tuple /* [rounds + 1, T] */, u64* too_large = nullptr);

/// The stable colours of the variant of level k, and for each graph the rounds of this step that gave it more colours:
/// 0 for one that is settled below. `graphs` says of each of the batch.graphs graphs whether it is asked for (empty:
/// all are); the others and unused capacity have the colours 0 and the round -1. Only graphs that are not settled below
/// level k count for the limit of the entities. `settled` says of each graph that has colours whether it is settled at
/// the step asked for: two of them with one colour there have one at every later step. Returns the status: k_cut_rounds
/// if Limits::max_rounds cut a graph. `too_large` as in refine; such a graph has the round -1.
u32 stable(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, Variant variant, const Limits& limits,
           std::span<const u8> graphs, u64* graph /* [G] */, u64* entity /* [E] */, u64* tuple /* [T] */,
           i32* round /* [G] */, u8* settled = nullptr /* [G] */, u64* too_large = nullptr);

/// A graph of a batch, or one of its entities or tuples in it.
struct Item
{
    enum class Kind : u8
    {
        Graph,
        Entity,
        Tuple,
    };
    u64 graph = 0;
    Kind kind = Kind::Graph;
    u64 node = 0;  // the entity or tuple of the batch
};

/// The graph of an item apart from its batch: its entities 0 to n - 1, those that are there, and its tuples, the asked
/// entity or tuple marked.
struct Structure
{
    struct Block
    {
        u32 arity = 0;
        u32 tuples = 0;
        usize salt = 0;  // of its first tuple
        usize arg = 0;   // of its first tuple
    };
    std::vector<u64> label;     // [n]
    std::vector<Block> blocks;  // the tuples, by relation
    std::vector<u64> salt;      // per tuple: its relation and value
    std::vector<u32> args;      // the entities of the tuples
};
[[nodiscard]] Structure structure_of(const Rule& rule, const BatchArrays& batch, Item item);

/// 1 if the items are one up to the names of the entities, which is checked tuple by tuple, 0 if they are not, and -1
/// if `budget` refinements of both graphs do not tell.
[[nodiscard]] i32 same_graph(const Structure& a, const Structure& b, u64 budget = 10'000);
[[nodiscard]] i32 same_graph(const Rule& rule, const BatchArrays& a, Item x, const BatchArrays& b, Item y,
                             u64 budget = 10'000);
}  // namespace mymyr::encoding::wl
