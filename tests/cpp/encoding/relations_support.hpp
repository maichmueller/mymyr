#pragma once
// Test support of relation definitions: the worked row (a definition over state words, object rows and a sequence
// with a collection) and its rows, and the snapshot definition over predicate families with its equivalent declared
// predicate by predicate, shared by the tests of the host and device executors.

#include "support.hpp"

#include "mymyr/encoding/encoder.hpp"
#include "mymyr/encoding/spec.hpp"

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr::test::relations
{
using namespace mymyr::encoding;

inline u32 object_id(const Task& task, std::string_view name)
{
    for (u32 o = 0; o < task.data().objects.size(); ++o)
        if (task.object_name(ObjectId{o}) == name)
            return o;
    ADD_FAILURE() << "no object " << name;
    return 0;
}

/// The definition of the worked row: the facts of on that the previous words do not have, candidate rows, and a trace
/// of four retained steps linked to their successors and to the steps two back.
struct Worked
{
    EncodingSpec spec;
    RelationHandle added_on, proposed_support, next_step, two_steps_back;
};

inline Worked worked_definition()
{
    Worked w{EncodingSpec(), {}, {}, {}, {}};
    EncodingSpec& spec = w.spec;
    const StateWords previous = spec.state_words("previous");
    const Facts on = spec.facts({"on", 2});
    const Facts new_on = on - previous.facts({"on", 2});
    w.added_on = spec.relation("added_on", new_on, new_on.objects());
    const encoding::Rows candidates = spec.rows("candidates");
    const Slots candidates_objects = candidates.objects("objects", 2);
    w.proposed_support = spec.relation("proposed_support", candidates, candidates_objects);
    const encoding::Rows trace = spec.rows("trace", 4);
    const NodeSet step = spec.entities("step", {trace}, {{"dt", trace.field("dt")}});
    const Ends pair = trace.pairs(0, 1);
    w.next_step = spec.relation("next_step", pair, step[pair.left()] + step[pair.right()]);
    const Ends back = trace.pairs(2, 0);
    w.two_steps_back = spec.relation("two_steps_back", back, step[back.left()] + step[back.right()]);
    return w;
}

/// The rows of the worked row and two more: graph 0 the worked row (a live count of five in a trace of six), graph 1
/// unchanged facts with no candidate and an empty trace, graph 2 duplicate candidates and two steps. Padding (rows past
/// a count, items past a count) holds values that no encoding may read.
struct WorkedRows
{
    test::Rows rows;
    std::vector<u64> previous;
    std::vector<i32> candidate_count{2, 0, 3};
    std::vector<i32> candidate_objects;
    std::vector<i32> trace_count{5, 0, 2};
    std::vector<i32> dt;    // [3, 6], oldest first
    std::vector<i32> head;  // the ring layout of the same trace
    std::vector<i32> ring_dt;
    const i32* fields[1] = {nullptr};
    const i32* ring_fields[1] = {nullptr};
    InputArrays inputs[3];

    std::map<std::string, u32> object;
};

inline void make_worked_rows(const rl::TaskTable& table, WorkedRows& w, bool ring)
{
    const Task& task = *table.task(0);
    for (const char* name : {"a", "b", "c", "d", "g", "h"})
        w.object[name] = object_id(task, name);
    auto& o = w.object;
    const u32 words = table.words();
    w.rows.words = words;
    w.rows.data.assign(3 * words, 0);
    w.rows.task_ids = {0, 0, 0};
    w.previous.assign(3 * words, 0);
    auto set = [&](std::vector<u64>& rows, u64 g, const char* x, const char* y)
    {
        std::vector<u64> row(words, 0);
        test::set_bit(row, test::atom_slot(task, AtomKind::Fluent, "on", {o[x], o[y]}));
        for (u32 k = 0; k < words; ++k)
            rows[g * words + k] |= row[k];
    };
    set(w.previous, 0, "a", "b");
    set(w.previous, 0, "c", "d");
    set(w.rows.data, 0, "b", "c");
    set(w.rows.data, 0, "c", "d");
    set(w.previous, 1, "b", "c");
    set(w.rows.data, 1, "b", "c");
    set(w.rows.data, 2, "a", "b");
    const i32 poison = -77;
    w.candidate_objects = {i32(o["d"]), i32(o["a"]), i32(o["a"]), i32(o["b"]), poison, 999,  // graph 0: 2 live rows
                           poison, poison, poison, poison, poison, poison,                    // graph 1: none
                           i32(o["h"]), i32(o["g"]), i32(o["g"]), i32(o["h"]), i32(o["h"]), i32(o["g"])};
    w.dt = {10, 11, 12, 13, 14, poison, poison, poison, poison, poison, poison, poison, 20, 21, poison, poison, poison,
            poison};
    // the ring layout: the oldest item of graph g at slot head[g], logical position p at (head[g] + p) mod 6
    w.head = {3, 5, 4};
    w.ring_dt.assign(18, poison);
    for (u64 g = 0; g < 3; ++g)
        for (i32 p = 0; p < w.trace_count[g]; ++p)
            w.ring_dt[g * 6 + (w.head[g] + p) % 6] = w.dt[g * 6 + p];
    w.fields[0] = w.dt.data();
    w.ring_fields[0] = w.ring_dt.data();
    // the inputs in definition order: candidates, previous, trace (by name)
    w.inputs[0] = {};
    w.inputs[0].count = w.candidate_count.data();
    w.inputs[0].objects = w.candidate_objects.data();
    w.inputs[0].rows = 3;
    w.inputs[1] = {};
    w.inputs[1].words = w.previous.data();
    w.inputs[1].stride = words;
    w.inputs[1].width = words;
    w.inputs[2] = {};
    w.inputs[2].count = w.trace_count.data();
    w.inputs[2].fields = ring ? w.ring_fields : w.fields;
    w.inputs[2].head = ring ? w.head.data() : nullptr;
    w.inputs[2].items = 6;
}

inline EncodeInput input_of(const WorkedRows& w)
{
    EncodeInput in;
    in.states = w.rows.view();
    in.task_ids = w.rows.task_ids.data();
    in.inputs = w.inputs;
    in.num_inputs = 3;
    return in;
}

inline rl::TaskTablePtr eight_blocks() { return rl::TaskTable::single(test::pddl_task("blocks", "probBLOCKS-8-0")); }

/// The snapshot definition: per fluent predicate p the facts newly true against the previous state words `previous`
/// (`added_p`), kept (`kept_p`, their objects twice) and no longer true (`gone_p`, the objects of the previous words'
/// facts), and per predicate p of arity k its facts in the state (`now_p/k`: static rows, fluent and derived slots).
/// With `family` each is declared once over a predicate family; otherwise for each predicate of `domain` one by one,
/// under the same names and slots. With `preset` the relations extend the preset of the options without goals.
inline EncodingSpec snapshot_definition(const DomainSignature& domain, bool family, bool preset)
{
    EncodingSpec spec = preset ? EncodingSpec::preset(test::encoder_options()) : EncodingSpec();
    const StateWords previous = spec.state_words("previous");
    if (family)
    {
        const PredicateFamily fluent = spec.each_domain_predicate({.static_predicates = false, .derived = false});
        const Facts now = spec.facts(fluent), before = previous.facts(fluent);
        const Facts added = now - before, kept = now & before, gone = before - now;
        spec.relation("added_" + fluent.name(), added, added.objects());
        spec.relation("kept_" + fluent.name(), kept, kept.objects() + kept.objects());
        spec.relation("gone_" + fluent.name(), gone, before.objects());
        const PredicateFamily every = spec.each_domain_predicate();
        const Facts all = spec.facts(every);
        spec.relation("now_" + every.name() + "/" + every.arity(), all, all.objects());
        return spec;
    }
    // the members of the two families: every predicate but equality and the top types' (the default filter)
    for (const DomainSignature::Predicate& p : domain.predicates)
    {
        if (p.name == "=" || p.name == "object" || p.name == "number")
            continue;
        const Facts all = spec.facts({p.name, p.arity});
        spec.relation("now_" + p.name + "/" + std::to_string(p.arity), all, all.objects());
        if (p.kind != PredicateKind::Fluent)
            continue;
        const Facts now = spec.facts({p.name, p.arity}), before = previous.facts({p.name, p.arity});
        const Facts added = now - before, kept = now & before, gone = before - now;
        spec.relation("added_" + p.name, added, added.objects());
        spec.relation("kept_" + p.name, kept, kept.objects() + kept.objects());
        spec.relation("gone_" + p.name, gone, before.objects());
    }
    return spec;
}

/// The tables of the snapshot definition's domains: eight blocks (the nullary handempty), gripper (the static room,
/// ball and gripper) and the philosophers (derived predicates).
inline std::vector<rl::TaskTablePtr> snapshot_tables()
{
    return {eight_blocks(), rl::TaskTable::single(test::pddl_task("gripper", "p01")),
            rl::TaskTable::single(test::pddl_task("philosophers", "p03-phil4"))};
}

/// Expects two batches of a definition and of its equivalent (snapshot_definition with and without families) to hold
/// the same bytes: every array and scalar but the schema fingerprint, which covers each definition's own declarations.
inline void expect_same_batches(const rl::ArrayBundle& a, const rl::ArrayBundle& b)
{
    ASSERT_EQ(a.bytes(), b.bytes());
    EXPECT_EQ(std::memcmp(a.block(), b.block(), a.bytes()), 0);
    auto x = a.scalars(), y = b.scalars();
    for (auto* scalars : {&x, &y})
        std::erase_if(*scalars, [](const auto& s) { return s.first == "schema_fingerprint"; });
    EXPECT_EQ(x, y);
}

}  // namespace mymyr::test::relations
