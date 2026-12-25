#include "mymyr/encoding/schema.hpp"
#include "mymyr/encoding/signature.hpp"
#include "mymyr/encoding/spec.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace mymyr;
using namespace mymyr::encoding;

namespace
{
DomainSignature blocks()
{
    DomainSignature d;
    d.predicates = {{"number", 1, PredicateKind::Static},  {"object", 1, PredicateKind::Static},
                    {"on", 2, PredicateKind::Fluent},      {"ontable", 1, PredicateKind::Fluent},
                    {"clear", 1, PredicateKind::Fluent},   {"handempty", 0, PredicateKind::Fluent},
                    {"holding", 1, PredicateKind::Fluent}, {"above", 2, PredicateKind::Derived}};
    d.schemas = {{"pick-up", 1}, {"put-down", 1}, {"stack", 2}, {"unstack", 2}};
    return d;
}

std::vector<std::string> names(const EncodingSchema& schema)
{
    std::vector<std::string> out;
    for (const Relation& relation : schema.relations())
        out.push_back(relation.name);
    return out;
}

std::vector<SlotRole> roles(const EncodingSchema& schema, u32 id)
{
    const auto span = schema.slot_roles(id);
    return {span.begin(), span.end()};
}

/// Expects `run` to throw std::invalid_argument whose message contains `part`.
template <class F>
void expect_refused(F&& run, std::string_view part)
{
    try
    {
        run();
        ADD_FAILURE() << "no exception, expected one with: " << part;
    }
    catch (const std::invalid_argument& x)
    {
        EXPECT_NE(std::string_view(x.what()).find(part), std::string_view::npos) << x.what();
    }
}

/// The worked example: the facts of on that the previous state words do not have, bounded object rows, and a trace
/// whose retained steps are entities linked to their successors and to the steps two back.
struct Example
{
    EncodingSpec spec;
    RelationHandle added_on, proposed_support, next_step, two_steps_back;
};

Example worked_example(EncodingSpec spec = EncodingSpec())
{
    Example e{spec, {}, {}, {}, {}};
    const StateWords previous = spec.state_words("previous");
    const Facts on = spec.facts({"on", 2});
    const Facts new_on = on - previous.facts({"on", 2});
    e.added_on = spec.relation("added_on", new_on, new_on.objects());
    const Rows candidates = spec.rows("candidates");
    const Slots candidates_objects = candidates.objects("objects", 2);
    e.proposed_support = spec.relation("proposed_support", candidates, candidates_objects);
    const Rows trace = spec.rows("trace", 4);
    const Field dt = trace.field("dt");
    const NodeSet step = spec.entities("step", {trace}, {{"dt", dt}});
    const Ends pair = trace.pairs(0, 1);
    e.next_step = spec.relation("next_step", pair, step[pair.left()] + step[pair.right()]);
    const Ends back = trace.pairs(2, 0);
    e.two_steps_back = spec.relation("two_steps_back", back, step[back.left()] + step[back.right()]);
    return e;
}

FlatOptions no_goals()
{
    FlatOptions o;
    o.goal_derivations = {};
    return o;
}

TEST(EncodingSpec, DeclarationsAreCheckedWhenTheyAreMade)
{
    EncodingSpec spec;
    const StateWords previous = spec.state_words("previous");
    const Facts on = spec.facts({"on", 2});
    spec.relation("on_now", on, on.objects());
    expect_refused([&] { spec.relation("on_now", on, on.objects()); }, "already has the relation 'on_now'");
    expect_refused([&] { (void)spec.state_words("previous"); }, "already has the input 'previous'");
    expect_refused([&] { (void)spec.state_words("state"); }, "'state' is reserved");
    expect_refused([&] { (void)spec.state_words("not a name"); }, "an input's name is an identifier");
    // the operands of a state-words input take its name: the names of the core operands stay theirs
    for (const char* core : {"task_ids", "derived", "history_dt", "action_schema", "action_status"})
        expect_refused([&] { (void)spec.state_words(core); }, "is the name of a core operand of an encode call");
    expect_refused([&] { (void)spec.rows("action_offsets", 2); }, "'action_offsets' is the name of a core operand");

    // a handle of another definition, also one at the same node index
    EncodingSpec other;
    (void)other.state_words("previous");
    const Facts foreign = other.facts({"on", 2});
    expect_refused([&] { spec.relation("foreign", foreign, foreign.objects()); }, "belongs to another definition");
    expect_refused([&] { (void)(on - foreign); }, "belongs to another definition");
    expect_refused([&] { spec.relation("mixed", on, foreign.objects()); }, "belongs to another definition");

    // masks over another predicate or slot universe, and nested mask expressions
    expect_refused([&] { (void)(on - previous.facts({"clear", 1})); }, "over different predicates");
    expect_refused([&] { (void)(spec.facts({"on", 2}, PredicateKind::Fluent) - spec.facts({"on", 2}, PredicateKind::Derived)); },
                   "different slot universes");
    expect_refused([&] { (void)(spec.facts({"number", 1}, PredicateKind::Static) & spec.facts({"number", 1})); },
                   "are rows, not a mask over slots");
    const Facts added = on - previous.facts({"on", 2});
    expect_refused([&] { (void)(added - on); }, "no atom can be in the difference");

    // slots must be about the relation's items
    const Facts clear = spec.facts({"clear", 1});
    expect_refused([&] { spec.relation("bad_objects", on, clear.objects()); }, "an invalid projection");
    expect_refused([&] { spec.relation("no_slots", on, Slots()); }, "has no slot");
    const Rows trace = spec.rows("trace", 3);
    const Rows other_trace = spec.rows("other_trace", 3);
    const NodeSet step = spec.entities("step", {trace});
    const Ends pair = trace.pairs(0, 1);
    const Ends other_pair = other_trace.pairs(0, 1);
    expect_refused([&] { (void)step[other_pair.left()]; },
                   "the node set 'step' has no node of every row of 'other_trace'");
    expect_refused([&] { spec.relation("wrong_pairs", other_pair, step[pair.left()]); }, "an invalid projection");
    expect_refused([&] { (void)spec.entities("again", {trace}); }, "'trace' already has nodes in step");
    expect_refused([&] { (void)spec.entities("none", {}); }, "at least one source");
    EXPECT_NO_THROW((void)trace.pairs(1, 1));  // each retained position from the second with itself
    EXPECT_NO_THROW((void)trace.pairs(0, 3));  // past the retained window: a relation without pairs
    expect_refused([&] { (void)spec.rows("empty", 0); }, "retain at least one row");
    for (const char* name : {"offsets", "entity", "count", "head", "first", "objects"})
        expect_refused([&] { (void)trace.field(name); },
                       "other than 'offsets', 'entity', 'count', 'head' and 'first'");
    (void)trace.field("dt");
    expect_refused([&] { (void)spec.entities("x", {other_trace}, {{"dt", trace.field("dt")}}); },
                   "is not a field of");

    // the names of node sets may not take a built-in slot role or output name, nor a role of other entities
    for (const char* name : {"history", "auxiliary", "argument"})
        expect_refused([&] { (void)spec.entities(name, {other_trace}); }, "built-in slot role");
    for (const char* name : {"object", "predicate_virtual"})
        expect_refused([&] { (void)spec.entities(name, {other_trace}); }, "built-in entity role");
    expect_refused([&] { (void)spec.entities("goal", {other_trace}); }, "is that of goal literals");
    expect_refused([&] { (void)spec.entities("relation", {other_trace}); }, "gives the output");

    // a nullary predicate's facts need no slot
    const Facts handempty = spec.facts({"handempty", 0});
    EXPECT_NO_THROW(spec.relation("free", handempty, Slots()));

    spec.freeze();
    EXPECT_TRUE(spec.frozen());
    expect_refused([&] { (void)spec.state_words("late"); }, "the definition is frozen");
    spec.freeze();
}

TEST(EncodingSpec, EqualDeclarationsInAnyOrderGiveEqualPrograms)
{
    const Example a = worked_example();
    // the same declarations, inputs and relations in reverse order
    EncodingSpec b;
    const Rows trace = b.rows("trace", 4);
    const NodeSet step = b.entities("step", {trace}, {{"dt", trace.field("dt")}});
    const Ends back = trace.pairs(2, 0);
    b.relation("two_steps_back", back, step[back.left()] + step[back.right()]);
    const Ends pair = trace.pairs(0, 1);
    b.relation("next_step", pair, step[pair.left()] + step[pair.right()]);
    const Rows candidates = b.rows("candidates");
    const Slots candidates_objects = candidates.objects("objects", 2);
    b.relation("proposed_support", candidates, candidates_objects);
    const Facts on = b.facts({"on", 2});
    const StateWords previous = b.state_words("previous");
    const Facts new_on = on - previous.facts({"on", 2});
    b.relation("added_on", new_on, new_on.objects());
    EXPECT_EQ(a.spec.program()->canonical, b.program()->canonical);
    EXPECT_EQ(a.spec.fingerprint(), b.fingerprint());
    EXPECT_NE(a.spec.fingerprint(), 0u);

    // every logical choice is part of the identity
    const auto fingerprint_of = [](auto&& declare)
    {
        EncodingSpec spec;
        declare(spec);
        return spec.fingerprint();
    };
    const u64 difference = fingerprint_of([](EncodingSpec& s)
    {
        const Facts x = s.facts({"on", 2}) - s.state_words("previous").facts({"on", 2});
        s.relation("r", x, x.objects());
    });
    const u64 reversed = fingerprint_of([](EncodingSpec& s)
    {
        const Facts x = s.state_words("previous").facts({"on", 2}) - s.facts({"on", 2});
        s.relation("r", x, x.objects());
    });
    const u64 intersection = fingerprint_of([](EncodingSpec& s)
    {
        const Facts x = s.facts({"on", 2}) & s.state_words("previous").facts({"on", 2});
        s.relation("r", x, x.objects());
    });
    const u64 extra_input = fingerprint_of([](EncodingSpec& s)
    {
        const Facts x = s.facts({"on", 2}) - s.state_words("previous").facts({"on", 2});
        (void)s.rows("unused").objects("objects", 1);
        s.relation("r", x, x.objects());
    });
    const u64 optional = fingerprint_of([](EncodingSpec& s)
    {
        const Facts x = s.facts({"on", 2}) - s.state_words("previous", true).facts({"on", 2});
        s.relation("r", x, x.objects());
    });
    const u64 renamed = fingerprint_of([](EncodingSpec& s)
    {
        const Facts x = s.facts({"on", 2}) - s.state_words("earlier").facts({"on", 2});
        s.relation("r", x, x.objects());
    });
    std::vector<u64> all{difference, reversed, intersection, extra_input, optional, renamed};
    std::ranges::sort(all);
    EXPECT_EQ(std::ranges::adjacent_find(all), all.end());

    const auto pairs_of = [](u32 left, u32 right, u32 keep, bool swap)
    {
        EncodingSpec s;
        const Rows t = s.rows("trace", keep);
        const NodeSet c = s.entities("step", {t});
        const Ends p = t.pairs(left, right);
        s.relation("link", p, swap ? c[p.right()] + c[p.left()] : c[p.left()] + c[p.right()]);
        return s.fingerprint();
    };
    std::vector<u64> pairs{pairs_of(0, 1, 4, false), pairs_of(1, 0, 4, false), pairs_of(0, 1, 4, true),
                           pairs_of(0, 1, 5, false), pairs_of(0, 2, 4, false)};
    std::ranges::sort(pairs);
    EXPECT_EQ(std::ranges::adjacent_find(pairs), pairs.end());
}

TEST(EncodingSpec, TheProgramSeparatesTheOutputOrderFromTheDependencies)
{
    const Example e = worked_example();
    const SpecProgram& p = *e.spec.program();
    ASSERT_EQ(p.relations.size(), 4u);
    EXPECT_EQ(p.relations[0].name, "added_on");
    EXPECT_EQ(p.relations[3].name, "two_steps_back");
    ASSERT_EQ(p.inputs.size(), 3u);
    EXPECT_EQ(p.inputs[0].name, "candidates");
    EXPECT_EQ(p.inputs[1].name, "previous");
    EXPECT_EQ(p.inputs[2].name, "trace");
    ASSERT_EQ(p.collections.size(), 1u);
    // the difference reads its operands first
    const u32 r = p.find_relation("added_on");
    const std::vector<u32> deps(p.operator_deps.begin() + p.operator_dep_offsets[r],
                                p.operator_deps.begin() + p.operator_dep_offsets[r + 1]);
    ASSERT_EQ(deps.size(), 3u);
    EXPECT_EQ(p.operators[deps[2]].op, SpecOp::Difference);
    EXPECT_EQ(p.operators[deps[2]].key, "(state.facts(on/2) - previous.facts(on/2))");
    EXPECT_EQ(p.operators[p.operators[deps[2]].a].key, "state.facts(on/2)");
    EXPECT_EQ(p.operators[p.operators[deps[2]].b].key, "previous.facts(on/2)");
    for (u32 k = 0; k < p.operators.size(); ++k)
    {
        if (p.operators[k].a != SpecProgram::k_none)
        {
            EXPECT_LT(p.operators[k].a, k);
            EXPECT_LT(p.operators[k].b, k);
        }
    }
    const u32 n = p.find_relation("next_step");
    EXPECT_EQ(p.collection_dep_offsets[n + 1] - p.collection_dep_offsets[n], 1u);
    EXPECT_EQ(p.collection_dep_offsets[r + 1] - p.collection_dep_offsets[r], 0u);
    EXPECT_EQ(program_index(e.next_step), n);
    EXPECT_EQ(definition_fingerprint(e.next_step), p.fingerprint);
}

TEST(EncodingSpec, TheCanonicalFormRoundTripsAndRestoresTheHandles)
{
    const Example e = worked_example(EncodingSpec::preset(no_goals()));
    const std::string& text = e.spec.program()->canonical;
    const EncodingSpec restored = EncodingSpec::from_canonical(text);
    EXPECT_TRUE(restored.frozen());
    EXPECT_EQ(restored.program()->canonical, text);
    EXPECT_EQ(restored.fingerprint(), e.spec.fingerprint());
    ASSERT_TRUE(restored.program()->preset.has_value());
    EXPECT_TRUE(restored.program()->preset->goal_derivations.empty());

    // equal definitions, equal handles; an open definition equals only itself
    EXPECT_TRUE(restored == e.spec);
    EXPECT_TRUE(restored.relation("next_step") == e.next_step);
    EXPECT_FALSE(restored.relation("next_step") == e.added_on);
    EXPECT_TRUE(restored.nodes("step") == e.spec.nodes("step"));
    Example open = worked_example(EncodingSpec::preset(no_goals()));
    EXPECT_TRUE(open.spec == open.spec);
    EXPECT_FALSE(open.spec == e.spec);
    EXPECT_FALSE(open.next_step == e.next_step);
    EXPECT_FALSE(open.spec.frozen());
    open.spec.freeze();
    EXPECT_TRUE(open.spec == e.spec);
    EXPECT_TRUE(open.next_step == restored.relation("next_step"));
    Example other = worked_example();  // without the preset
    other.spec.freeze();
    EXPECT_FALSE(other.spec == e.spec);
    EXPECT_FALSE(other.next_step == e.next_step);

    // handles by name and kind
    const RelationHandle next = restored.relation("next_step");
    EXPECT_EQ(next.key(), "next_step");
    EXPECT_EQ(next.kind(), HandleKind::Relation);
    EXPECT_EQ(restored.nodes("step").kind(), HandleKind::Collection);
    EXPECT_EQ(restored.input("trace").kind(), HandleKind::Input);
    EXPECT_EQ(restored.handle(HandleKind::View, "(state.facts(on/2) - previous.facts(on/2))").kind(), HandleKind::View);
    EXPECT_EQ(restored.handle(HandleKind::Field, "trace.dt").kind(), HandleKind::Field);
    expect_refused([&] { (void)restored.relation("missing"); }, "has no relation 'missing'");
    expect_refused([&] { (void)restored.handle(HandleKind::Collection, "next_step"); }, "has no collection 'next_step'");

    // malformed text, another format and dangling or cyclic references
    expect_refused([&] { (void)EncodingSpec::from_canonical("{"); }, "the serialized definition");
    expect_refused([&] { (void)EncodingSpec::from_canonical("[]"); }, "the serialized definition");
    std::string version = text;
    version.replace(version.find("\"format\":1"), 10, "\"format\":9");
    expect_refused([&] { (void)EncodingSpec::from_canonical(version); }, "format");
    std::string cyclic = text;
    const std::size_t at = cyclic.find("{\"a\":0,");
    ASSERT_NE(at, std::string::npos);
    cyclic.replace(at, 7, "{\"a\":9,");
    expect_refused([&] { (void)EncodingSpec::from_canonical(cyclic); }, "a cyclic or dangling dependency");
}

TEST(EncodingSpec, AnUneditedPresetBindsToTheSchemaOfItsOptions)
{
    const DomainSignature d = blocks();
    std::vector<FlatOptions> variants{FlatOptions{}};
    auto vary = [&](auto change)
    {
        FlatOptions o;
        change(o);
        variants.push_back(o);
    };
    vary([](FlatOptions& o) { o.goal_derivations = {GoalDerivation::Plain}; });
    vary([](FlatOptions& o) { o.goal_derivations = {GoalDerivation::Plain, GoalDerivation::Satisfied, GoalDerivation::Unsatisfied}; });
    vary([](FlatOptions& o) { o.max_goal_level = 1; });
    vary([](FlatOptions& o) { o.include_static = false; });
    vary([](FlatOptions& o) { o.include_derived = DerivedRelations::None; });
    vary([](FlatOptions& o) { o.nullary = Nullary::Omit; });
    vary([](FlatOptions& o) { o.predicate_virtual_nodes = true; });
    vary([](FlatOptions& o) { o.include_actions = false; });
    vary([](FlatOptions& o) { o.targets = {NodeKind::Action}; });
    vary([](FlatOptions& o) { o.targets = {NodeKind::Goal}; });
    vary([](FlatOptions& o) { o.targets = {{NodeKind::Goal, GoalDerivation::Unsatisfied}}; });
    vary([](FlatOptions& o) { o.nodes = {{NodeKind::Object}}; });
    vary([](FlatOptions& o) { o.layout = Layout::Relation; });
    vary([](FlatOptions& o) { o.index = IndexType::I64; });
    vary([](FlatOptions& o)
    {
        o.max_goal_level = 2;
        o.goal_derivations = {GoalDerivation::Plain, GoalDerivation::Satisfied};
        o.targets = {NodeKind::Goal, NodeKind::Subgoal, NodeKind::History, NodeKind::Action};
        o.goal_node_in = GoalNodeIn::Plain;
        o.history = true;
        o.layout = Layout::Relation;
        o.index = IndexType::I64;
    });
    for (const FlatOptions& o : variants)
    {
        const auto builtin = EncodingSchema::create(d, o);
        const EncodingSpec spec = EncodingSpec::preset(logical_options(o));
        EXPECT_TRUE(spec.program()->is_preset());
        const auto bound = EncodingSchema::create(d, spec, physical_options(o));
        EXPECT_FALSE(bound->custom());
        EXPECT_EQ(bound->fingerprint(), builtin->fingerprint());
        EXPECT_EQ(names(*bound), names(*builtin));
        for (u32 id = 0; id < builtin->num_relations(); ++id)
            EXPECT_EQ(roles(*bound, id), roles(*builtin, id));
        // a restored preset is the same preset
        const auto restored = EncodingSchema::create(d, EncodingSpec::from_canonical(spec.program()->canonical),
                                                     physical_options(o));
        EXPECT_EQ(restored->fingerprint(), builtin->fingerprint());
    }
    FlatOptions horizon;
    horizon.horizon.mode = HorizonMode::Full;
    EXPECT_FALSE(EncodingSpec::preset(horizon).program()->is_preset());  // a definition over the rows of a tree
    horizon.predicate_virtual_nodes = true;
    expect_refused([&] { (void)EncodingSpec::preset(horizon); }, "has no predicate virtual nodes");
    FlatOptions physical;
    physical.layout = Layout::Relation;
    expect_refused([&] { (void)EncodingSpec::preset(physical); }, "are options of the encoder");
}

TEST(EncodingSchema, ACustomSchemaExtendsItsPresetCatalog)
{
    const DomainSignature d = blocks();
    const auto builtin = EncodingSchema::create(d, no_goals());
    const Example e = worked_example(EncodingSpec::preset(no_goals()));
    const auto schema = EncodingSchema::create(d, e.spec);
    EXPECT_TRUE(schema->custom());
    EXPECT_TRUE(schema->has_preset());
    EXPECT_NE(schema->fingerprint(), builtin->fingerprint());
    const auto all = names(*schema);
    EXPECT_TRUE(std::ranges::is_sorted(all));
    EXPECT_EQ(all.size(), builtin->num_relations() + 4);
    for (const std::string& name : names(*builtin))
        EXPECT_TRUE(schema->find(name).has_value()) << name;

    // the definition's relations by handle and by name
    const u32 added = schema->find(e.added_on);
    EXPECT_EQ(schema->find("added_on"), added);
    EXPECT_EQ(schema->relation(added).lane, Lane::Custom);
    EXPECT_EQ(schema->relation(added).logical_arity, 2u);
    EXPECT_EQ(schema->relation(added).arity, 2u);
    EXPECT_EQ(roles(*schema, added), (std::vector<SlotRole>{SlotRole::Argument, SlotRole::Argument}));
    ASSERT_NE(schema->custom_relation(added), nullptr);
    EXPECT_EQ(schema->custom_relation(*schema->find("on")), nullptr);

    // the collection's codes follow the built-in ones
    const auto entity_roles = schema->entity_role_names();
    const auto slot_roles = schema->slot_role_names();
    ASSERT_EQ(entity_roles.size(), k_basic_entity_roles + 1);
    EXPECT_EQ(entity_roles.back(), "step");
    ASSERT_EQ(slot_roles.size(), k_basic_slot_roles + 1);
    EXPECT_EQ(slot_roles.back(), "step_slot");
    EXPECT_EQ(schema->target_group_names().size(), k_basic_target_groups);
    ASSERT_EQ(schema->custom_collections().size(), 1u);
    EXPECT_EQ(schema->custom_collections()[0].entity_role, k_basic_entity_roles);
    EXPECT_EQ(schema->custom_collections()[0].slot_role, k_basic_slot_roles);
    const u32 next = schema->find(e.next_step);
    const SlotRole step_slot = static_cast<SlotRole>(k_basic_slot_roles);
    EXPECT_EQ(roles(*schema, next), (std::vector<SlotRole>{step_slot, step_slot}));
    EXPECT_EQ(schema->relation(next).logical_arity, 0u);
    EXPECT_EQ(schema->relation(next).arity, 2u);
    // the built-in schema keeps its names
    EXPECT_EQ(builtin->entity_role_names().size(), k_basic_entity_roles);

    // without a preset the catalog holds the definition's relations alone
    const Example alone = worked_example();
    const auto bare = EncodingSchema::create(d, alone.spec);
    EXPECT_EQ(names(*bare), (std::vector<std::string>{"added_on", "next_step", "proposed_support", "two_steps_back"}));
    EXPECT_FALSE(bare->has_preset());
    EXPECT_FALSE(bare->options().include_actions);
}

TEST(EncodingSchema, ReorderedDomainsBindACustomDefinitionToTheSameCatalog)
{
    const DomainSignature d = blocks();
    const Example e = worked_example(EncodingSpec::preset(no_goals()));
    const auto reference = EncodingSchema::create(d, e.spec);
    std::mt19937 rng(11);
    for (int round = 0; round < 6; ++round)
    {
        DomainSignature shuffled = d;
        std::ranges::shuffle(shuffled.predicates, rng);
        std::ranges::shuffle(shuffled.schemas, rng);
        const auto schema = EncodingSchema::create(shuffled, e.spec);
        EXPECT_EQ(schema->fingerprint(), reference->fingerprint());
        EXPECT_EQ(names(*schema), names(*reference));
        for (const RelationHandle& h : {e.added_on, e.proposed_support, e.next_step, e.two_steps_back})
            EXPECT_EQ(schema->find(h), reference->find(h));
        EXPECT_EQ(reference->rebind(shuffled)->fingerprint(), reference->fingerprint());
    }
    // the physical options are the encoder's: they do not change a custom schema's identity
    PhysicalOptions physical;
    physical.layout = Layout::Relation;
    physical.index = IndexType::I64;
    const auto relation_major = EncodingSchema::create(d, e.spec, physical);
    EXPECT_EQ(relation_major->fingerprint(), reference->fingerprint());
    EXPECT_EQ(relation_major->physical(), physical);
    EXPECT_EQ(relation_major->rebind(d)->physical(), physical);
}

TEST(EncodingSchema, ACustomDefinitionThatDoesNotBindIsRefused)
{
    const DomainSignature d = blocks();
    const auto bind = [&](auto&& declare, const PhysicalOptions& physical = {})
    {
        EncodingSpec spec = EncodingSpec::preset(no_goals());
        declare(spec);
        return EncodingSchema::create(d, spec, physical);
    };
    const auto over = [](std::string predicate, u32 arity, std::optional<PredicateKind> kind = std::nullopt)
    {
        return [=](EncodingSpec& s)
        {
            const Facts f = s.facts({predicate, arity}, kind);
            s.relation("r", f, f.objects());
        };
    };
    expect_refused([&] { (void)bind(over("missing", 1)); }, "the domain has no predicate 'missing'");
    expect_refused([&] { (void)bind(over("on", 3)); }, "the domain's predicate 'on'");
    expect_refused([&] { (void)bind(over("on", 2, PredicateKind::Derived)); }, "the domain's predicate 'on' is");
    expect_refused([&] { (void)bind([](EncodingSpec& s)
    {
        const Facts f = s.state_words("previous").facts({"above", 2});
        s.relation("r", f, f.objects());
    }); }, "state words hold fluent slots");
    expect_refused([&] { (void)bind([](EncodingSpec& s)
    {
        const Facts f = s.facts({"number", 1}) - s.facts({"object", 1});
        (void)f;
    }); }, "over different predicates");
    expect_refused([&] { (void)bind([](EncodingSpec& s)
    {
        const Facts f = s.facts({"number", 1}) & s.state_words("previous").facts({"number", 1});
        s.relation("r", f, f.objects());
    }); }, "state words hold fluent slots");
    expect_refused([&] { (void)bind([](EncodingSpec& s)
    {
        const Facts f = s.facts({"on", 2});
        s.relation("on", f, f.objects());
    }); }, "also the name of a relation of its preset");
    PhysicalOptions simple;
    simple.outputs = Outputs{Output::Simple};
    expect_refused([&] { (void)bind(over("on", 2), simple); }, "stores the relation arrays only");
    PhysicalOptions shared;
    shared.statics = Statics::Shared;
    expect_refused([&] { (void)bind(over("on", 2), shared); }, "repeats the static tuples");
    PhysicalOptions labelled;
    labelled.constant_labels = true;
    expect_refused([&] { (void)bind(over("on", 2), labelled); }, "has no constant_labels");

    // a handle of another definition finds nothing in the schema, also one with the same node index
    const Example e = worked_example();
    Example twin = worked_example();
    twin.spec.freeze();  // a handle carries its definition's identity once the definition is frozen
    const Example changed = worked_example(EncodingSpec::preset(no_goals()));
    const auto schema = EncodingSchema::create(d, e.spec);
    EXPECT_EQ(schema->find(twin.next_step), schema->find(e.next_step));  // an equal definition: the same identity
    (void)EncodingSchema::create(d, changed.spec);
    expect_refused([&] { (void)schema->find(changed.next_step); }, "belongs to another definition");
    expect_refused([&] { (void)EncodingSchema::create(d, no_goals())->find(e.next_step); }, "binds no definition");
}

TEST(EncodingSpec, TheFactsOfAPredicateFamilyAreCheckedWhenDeclared)
{
    EncodingSpec spec;
    const StateWords previous = spec.state_words("previous");
    const PredicateFamily fluent = spec.each_domain_predicate({.static_predicates = false, .derived = false});
    const PredicateFamily every = spec.each_domain_predicate();
    const PredicateFamily derived = spec.each_domain_predicate({.static_predicates = false, .fluent = false});
    const Facts now = spec.facts(fluent), before = previous.facts(fluent);
    const Facts added = now - before;
    EXPECT_EQ(added.key(), "(state.facts(each_domain_predicate(fluent,compiled)) - "
                           "previous.facts(each_domain_predicate(fluent,compiled)))");
    EXPECT_EQ(added.family(), fluent);
    EXPECT_EQ(added.predicate(), "");
    EXPECT_FALSE(spec.facts({"on", 2}).family());
    EXPECT_EQ(spec.facts(fluent), now);  // a view is a value: the same declaration
    // state words hold fluent slots; a family's members have their own kinds; static facts are rows, not masks
    expect_refused([&] { (void)previous.facts(every); }, "state words hold fluent slots");
    expect_refused([&] { (void)previous.facts(derived); }, "state words hold fluent slots");
    expect_refused([&] { (void)spec.facts(fluent, PredicateKind::Fluent); }, "the facts of a family take no kind");
    expect_refused([&] { (void)(spec.facts(every) - spec.facts(every)); }, "no atom can be in the difference");
    // aligned operands name the same member: a family combines with the same family only
    expect_refused([&] { (void)(now - previous.facts({"on", 2})); }, "over different predicates");
    expect_refused([&] { (void)(spec.facts({"on", 2}) & before); }, "over different predicates");
    expect_refused([&] { (void)(spec.facts(derived) - now); }, "over different predicates");
    EXPECT_EQ((spec.facts(derived) & spec.facts(derived)).family(), derived);
    // a relation over them is one per member: a template of the family's names, with the members' objects
    expect_refused([&] { spec.relation("added", added, added.objects()); }, "its name is a template");
    expect_refused([&] { spec.relation("added_" + every.name(), added, added.objects()); }, "its name is a template");
    expect_refused([&] { spec.relation("added_" + fluent.arity(), added, added.objects()); }, "without their names");
    expect_refused([&] { spec.relation("added_" + fluent.name(), added, Slots()); }, "has no slot");
    expect_refused([&] { spec.relation("added_" + fluent.name(), added, spec.facts(every).objects()); },
                   "an invalid projection");
    const Facts on = spec.facts({"on", 2});
    expect_refused([&] { spec.relation("on_" + fluent.name(), on, added.objects()); }, "has a name template");
    expect_refused([&] { spec.relation("on", on, added.objects()); }, "an invalid projection");
    spec.relation("added_" + fluent.name(), added, before.objects() + added.objects());  // aligned: the same members
    EncodingSpec other;
    expect_refused([&] { (void)other.facts(fluent); }, "belongs to another definition");
    expect_refused([&] { (void)other.state_words("w").facts(fluent); }, "belongs to another definition");
}

TEST(EncodingSchema, AFamilysFactsExpandToTheRelationsOfItsMembers)
{
    const DomainSignature d = blocks();
    // newly true facts of every fluent predicate, and the facts of every predicate, against the declarations of their
    // members one by one
    const auto definition = [](bool family, FlatOptions preset)
    {
        EncodingSpec spec = EncodingSpec::preset(preset);
        const StateWords previous = spec.state_words("previous");
        if (family)
        {
            const PredicateFamily fluent = spec.each_domain_predicate({.static_predicates = false, .derived = false});
            const Facts added = spec.facts(fluent) - previous.facts(fluent);
            spec.relation("added_" + fluent.name(), added, added.objects());
            const PredicateFamily every = spec.each_domain_predicate();
            const Facts all = spec.facts(every);
            spec.relation("now_" + every.name() + "_" + every.arity(), all, all.objects());
            return spec;
        }
        const std::tuple<const char*, u32, PredicateKind> members[] = {
            {"on", 2, PredicateKind::Fluent},        {"ontable", 1, PredicateKind::Fluent},
            {"clear", 1, PredicateKind::Fluent},     {"handempty", 0, PredicateKind::Fluent},
            {"holding", 1, PredicateKind::Fluent},   {"above", 2, PredicateKind::Derived}};
        for (const auto& [name, arity, kind] : members)
        {
            const Facts all = spec.facts({name, arity});
            spec.relation(std::string("now_") + name + "_" + std::to_string(arity), all, all.objects());
            if (kind != PredicateKind::Fluent)
                continue;
            const Facts added = spec.facts({name, arity}) - previous.facts({name, arity});
            spec.relation(std::string("added_") + name, added, added.objects());
        }
        return spec;
    };
    for (const Nullary nullary : {Nullary::Auxiliary, Nullary::Arity0, Nullary::Omit})
        for (const bool virtual_nodes : {false, true})
        {
            FlatOptions o = no_goals();
            o.nullary = nullary;
            o.predicate_virtual_nodes = virtual_nodes;
            const auto family = EncodingSchema::create(d, definition(true, o));
            const auto each = EncodingSchema::create(d, definition(false, o));
            ASSERT_EQ(names(*family), names(*each));
            for (u32 id = 0; id < family->num_relations(); ++id)
            {
                EXPECT_EQ(roles(*family, id), roles(*each, id)) << family->relation(id).name;
                const CustomRelation* f = family->custom_relation(id);
                const CustomRelation* e = each->custom_relation(id);
                ASSERT_EQ(f == nullptr, e == nullptr);
                if (!f)
                    continue;
                EXPECT_EQ(f->slots.size(), e->slots.size());
                for (usize k = 0; k < f->slots.size() && k < e->slots.size(); ++k)
                    EXPECT_EQ(std::memcmp(&f->slots[k], &e->slots[k], sizeof(f->slots[k])), 0);
                EXPECT_GE(f->predicate, 0);
            }
            EXPECT_NE(family->fingerprint(), each->fingerprint());
        }
    // the members: the preset's filters (no equality, no top types), the nullary handempty without a slot
    const auto family = EncodingSchema::create(d, definition(true, no_goals()));
    for (const char* name : {"added_on", "added_handempty", "now_on_2", "now_above_2", "now_handempty_0"})
        EXPECT_TRUE(family->find(name)) << name;
    for (const char* name : {"now_object_1", "now_number_1", "added_above"})
        EXPECT_FALSE(family->find(name)) << name;
    EXPECT_EQ(family->relation(*family->find("added_handempty")).arity, 0u);
    // a generated member's name is refused where the definition or its preset has it already
    expect_refused([&]
    {
        EncodingSpec spec = definition(true, no_goals());
        const Facts on = spec.facts({"on", 2});
        spec.relation("now_on_2", on, on.objects());
        (void)EncodingSchema::create(d, spec);
    }, "two relations are named 'now_on_2'");
    expect_refused([&]
    {
        EncodingSpec spec = EncodingSpec::preset(no_goals());
        const PredicateFamily fluent = spec.each_domain_predicate({.static_predicates = false, .derived = false});
        const Facts now = spec.facts(fluent);
        spec.relation(fluent.name(), now, now.objects());
        (void)EncodingSchema::create(d, spec);
    }, "also the name of a relation of its preset");
    // the record holds the declaration: a fingerprint of its own, the same after a round trip, no member names
    const EncodingSpec spec = definition(true, no_goals());
    const EncodingSpec restored = EncodingSpec::from_canonical(spec.program()->canonical);
    EXPECT_EQ(restored.program()->canonical, spec.program()->canonical);
    EXPECT_EQ(restored.fingerprint(), spec.fingerprint());
    EXPECT_EQ(spec.program()->canonical.find("\"on\""), std::string::npos);
    EXPECT_NE(spec.program()->canonical.find("{\"kind\":\"arguments\"}"), std::string::npos);
    EXPECT_NE(spec.fingerprint(), definition(false, no_goals()).fingerprint());
    EXPECT_EQ(names(*EncodingSchema::create(d, restored)), names(*family));
    EncodingSpec wider = EncodingSpec::preset(no_goals());
    {
        const PredicateFamily fluent =
            wider.each_domain_predicate({.static_predicates = false, .derived = false, .equality = true});
        const Facts added = wider.facts(fluent) - wider.state_words("previous").facts(fluent);
        wider.relation("added_" + fluent.name(), added, added.objects());
    }
    EXPECT_NE(wider.fingerprint(), spec.fingerprint());
}

TEST(EncodingSchema, RoleCodesOfCollectionsFitAByte)
{
    const DomainSignature d = blocks();
    const auto with = [&](u32 collections)
    {
        EncodingSpec spec;
        for (u32 c = 0; c < collections; ++c)
            (void)spec.entities("c" + std::to_string(1000 + c), {spec.rows("s" + std::to_string(1000 + c), 2)});
        return EncodingSchema::create(d, spec);
    };
    const u32 most = k_max_role_codes - static_cast<u32>(k_basic_entity_roles);
    const auto full = with(most);
    EXPECT_EQ(full->entity_role_names().size(), k_max_role_codes);
    EXPECT_EQ(full->entity_role_names().back(), "c" + std::to_string(1000 + most - 1));
    EXPECT_EQ(full->custom_collections().back().entity_role, k_max_role_codes - 1);
    expect_refused([&] { (void)with(most + 1); }, "more than the 256 that a u8 code holds");
}

TEST(LogicalSignature, TheOperandsAndResultsFollowTheSchemaAndTheDefinition)
{
    const DomainSignature d = blocks();
    const Example e = worked_example(EncodingSpec::preset(no_goals()));
    const LogicalSignature s = logical_signature(*EncodingSchema::create(d, e.spec));
    std::vector<std::string> operands, results;
    for (const SignatureArray& a : s.operands)
        operands.push_back(a.name);
    for (const SignatureArray& a : s.results)
        results.push_back(a.name);
    EXPECT_EQ(operands, (std::vector<std::string>{"states", "task_ids", "derived", "action_offsets", "action_schema",
                                                  "action_binding", "action_parent", "action_index", "action_status",
                                                  "candidates.count", "candidates.objects", "previous", "trace.count",
                                                  "trace.head", "trace.dt"}));
    EXPECT_EQ(results, (std::vector<std::string>{"task_ids", "num_objects", "entity_offsets", "entity_role",
                                                 "entity_ref", "relation_counts", "relation_offsets",
                                                 "relation_arg_offsets", "relation_args", "step_offsets",
                                                 "step_entity", "step_dt", "sizes"}));
    EXPECT_EQ(s.size_words, (std::vector<std::string>{"entities", "tuples", "args", "targets", "history", "status",
                                                      "step"}));
    const SignatureArray& objects = s.operands[10];
    EXPECT_EQ(objects.dtype, "int32");
    EXPECT_EQ(objects.extents, (std::vector<std::string>{"G", "K[candidates]", "2"}));
    EXPECT_EQ(objects.row_axis, 0u);
    EXPECT_FALSE(objects.optional);
    EXPECT_TRUE(s.operands[1].optional);
    EXPECT_EQ(s.results.back().extents, (std::vector<std::string>{"7"}));
    // the expansion rows: optional, their offsets one per graph and one more, their labels X rows of Bx objects
    EXPECT_EQ(s.operands[3].extents, (std::vector<std::string>{"G+1"}));
    EXPECT_EQ(s.operands[5].extents, (std::vector<std::string>{"X", "Bx"}));
    EXPECT_EQ(s.operands[8].extents, (std::vector<std::string>{"1"}));
    for (usize i = 3; i < 9; ++i)
        EXPECT_TRUE(s.operands[i].optional && s.operands[i].dtype == "int32") << s.operands[i].name;
    FlatOptions bare = no_goals();
    bare.include_actions = false;
    const LogicalSignature without = logical_signature(*EncodingSchema::create(d, EncodingSpec::preset(bare)));
    EXPECT_EQ(without.operands.size(), 3u);

    // shared statics: the static block arrays after the base arrays, their three size words before the size words
    FlatOptions shared = no_goals();
    shared.statics = Statics::Shared;
    const LogicalSignature statics = logical_signature(*EncodingSchema::create(d, shared));
    const auto at = [&](const std::string& name)
    {
        for (usize i = 0; i < statics.results.size(); ++i)
            if (statics.results[i].name == name)
                return i;
        return statics.results.size();
    };
    EXPECT_EQ(at("static_relations") + 3, statics.results.size());
    EXPECT_EQ(at("static_sizes") + 2, statics.results.size());
    EXPECT_EQ(statics.results[at("static_sizes")].extents, (std::vector<std::string>{"3"}));
    EXPECT_EQ(statics.results[at("static_sizes")].dtype, "uint64");
    EXPECT_EQ(statics.results[at("static_offsets")].extents, (std::vector<std::string>{"I*Rs+1"}));

    PhysicalOptions wide;
    wide.index = IndexType::I64;
    const LogicalSignature w = logical_signature(*EncodingSchema::create(d, e.spec, wide));
    EXPECT_EQ(w.results[1].dtype, "int64");
    EXPECT_EQ(w.operands[0].dtype, "uint64");
}

TEST(EncodingSpec, EveryArrayOfACollectionHasANameNoOtherArrayHas)
{
    // `a` exporting the field `b_offsets` and the collection `a_b` would both write a_b_offsets: whichever is declared
    // second is refused, naming both arrays
    for (const bool field_first : {true, false})
    {
        EncodingSpec spec;
        const Rows s1 = spec.rows("s1", 3);
        const Rows s2 = spec.rows("s2", 3);
        const std::function<void()> a = [&]
        { (void)spec.entities("a", {s1}, {{"b_offsets", s1.field("x")}}); };
        const std::function<void()> ab = [&] { (void)spec.entities("a_b", {s2}); };
        (field_first ? a : ab)();
        expect_refused(field_first ? ab : a,
                       field_first ? "two arrays are named 'a_b_offsets': the offsets of node set 'a_b' and the "
                                     "field 'b_offsets' of node set 'a'"
                                   : "two arrays are named 'a_b_offsets': the field 'b_offsets' of node set 'a' and "
                                     "the offsets of node set 'a_b'");
    }
    // the entity ids and the fields alike
    EncodingSpec spec;
    const Rows s1 = spec.rows("s1", 3);
    const Rows s2 = spec.rows("s2", 3);
    (void)spec.entities("a_b", {s2}, {{"y", s2.field("y")}});
    expect_refused([&] { (void)spec.entities("a", {s1}, {{"b_entity", s1.field("x")}}); },
                   "two arrays are named 'a_b_entity'");
    expect_refused([&] { (void)spec.entities("a", {s1}, {{"b_y", s1.field("x")}}); },
                   "two arrays are named 'a_b_y': the field 'b_y' of node set 'a' and the field 'y' of node set "
                   "'a_b'");
    // names that are prefixes of each other are no collision
    const NodeSet a = spec.entities("a", {s1}, {{"b_x", s1.field("x")}});
    spec.relation("r1", s1, a[s1.item()]);
    spec.freeze();
    const SpecProgram& program = *spec.program();
    const SpecProgram::CollectionArrays arrays = program.collections[program.find_collection("a")].arrays();
    EXPECT_EQ(arrays.offsets, "a_offsets");
    EXPECT_EQ(arrays.entity, "a_entity");
    EXPECT_EQ(arrays.fields, (std::vector<std::string>{"a_b_x"}));
    // a field may not take the name of an array of every batch either
    EncodingSpec batch;
    const Rows h = batch.rows("h", 3);
    expect_refused([&] { (void)batch.entities("history", {h}); }, "built-in slot role");
    expect_refused([&] { (void)batch.entities("relation", {h}); }, "gives the output");
    expect_refused([&] { (void)batch.entities("num", {h}, {{"objects", h.field("x")}}); },
                   "the field 'objects' of node set 'num' gives the output num_objects, an array of every batch");
}

TEST(EncodingSpec, AStoredDefinitionMayHaveTwoSetsOverOneSequence)
{
    // the first format let several sets number the items of one sequence: such a text keeps its meaning and fingerprint
    EncodingSpec spec;
    const Rows trace = spec.rows("trace", 3);
    const NodeSet a = spec.entities("a", {trace}), z = spec.entities("z", {spec.rows("other", 3)});
    spec.relation("both", trace, a[trace.item()]);
    std::string text = spec.program()->canonical;
    const auto swap = [&](const std::string& from, const std::string& to)
    {
        const usize at = text.find(from);
        ASSERT_NE(at, std::string::npos) << from << " in " << text;
        text.replace(at, from.size(), to);
    };
    swap("\"input\":\"other\",\"name\":\"z\"", "\"input\":\"trace\",\"name\":\"z\"");
    const EncodingSpec restored = EncodingSpec::from_canonical(text);
    EXPECT_EQ(restored.program()->canonical, text);
    const auto schema = EncodingSchema::create(blocks(), restored);
    EXPECT_EQ(schema->custom_collections().size(), 2u);
    EXPECT_TRUE(schema->nodes().empty());
}

TEST(LogicalSignature, ACollectionsResultsAreAtThePositionsItsSignatureGives)
{
    const DomainSignature d = blocks();
    EncodingSpec spec = EncodingSpec::preset(no_goals());
    const Rows s1 = spec.rows("s1", 3);
    const Rows s2 = spec.rows("s2", 3);
    const NodeSet a = spec.entities("a", {s1}, {{"b_x", s1.field("x")}});
    const NodeSet ab = spec.entities("a_b", {s2}, {{"y", s2.field("y")}});
    spec.relation("r1", s1, a[s1.item()]);
    spec.relation("r2", s2, ab[s2.item()]);
    const LogicalSignature s = logical_signature(*EncodingSchema::create(d, spec));
    ASSERT_EQ(s.collections.size(), 2u);
    const std::vector<std::pair<std::string, std::vector<std::string>>> want{
        {"a", {"a_offsets", "a_entity", "a_b_x"}}, {"a_b", {"a_b_offsets", "a_b_entity", "a_b_y"}}};
    for (usize k = 0; k < 2; ++k)
    {
        const SignatureCollection& c = s.collections[k];
        EXPECT_EQ(c.name, want[k].first);
        EXPECT_EQ(c.fields.size(), 1u);
        for (usize part = 0; part < 3; ++part)
            EXPECT_EQ(s.results[c.first_result + part].name, want[k].second[part]);
    }
}
}
