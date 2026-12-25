#include "support.hpp"

#include "mymyr/encoding/capacity.hpp"
#include "mymyr/encoding/context.hpp"
#include "mymyr/encoding/explain.hpp"
#include "mymyr/encoding/stream.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mymyr;
using namespace mymyr::encoding;
namespace lanes = mymyr::encoding::detail;

namespace
{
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

struct Example
{
    EncodingSpec spec;
    RelationHandle added_on, proposed_support, next_step, two_steps_back;
};

/// The facts of on that the previous state words do not have, bounded candidate rows, and a trace of four retained
/// steps linked to their successors and to the steps two back.
Example worked_example(EncodingSpec spec)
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
    const NodeSet step = spec.entities("step", {trace}, {{"dt", trace.field("dt")}});
    const Ends pair = trace.pairs(0, 1);
    e.next_step = spec.relation("next_step", pair, step[pair.left()] + step[pair.right()]);
    const Ends back = trace.pairs(2, 0);
    e.two_steps_back = spec.relation("two_steps_back", back, step[back.left()] + step[back.right()]);
    return e;
}

std::string file_text(const std::string& path)
{
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

/// The blocks task smedium over its domain with the predicates declared in the opposite order.
rl::TaskTablePtr reordered_blocks()
{
    const std::string directory = std::string(MYMYR_TEST_DATA_DIR) + "/pddl/blocks/";
    std::string domain = file_text(directory + "domain.pddl");
    const std::string declared =
        "(:predicates (on ?x ?y)\n\t       (ontable ?x)\n\t       (clear ?x)\n\t       (handempty)\n\t       (holding ?x)\n\t       )";
    const std::size_t at = domain.find(declared);
    EXPECT_NE(at, std::string::npos);
    domain.replace(at, declared.size(),
                   "(:predicates (holding ?x)\n\t       (handempty)\n\t       (clear ?x)\n\t       (ontable ?x)\n\t       (on ?x ?y))");
    const std::filesystem::path path = std::filesystem::path(::testing::TempDir()) / "spec_reordered_blocks_domain.pddl";
    std::ofstream(path) << domain;
    auto table = rl::TaskTable::single(Task::create(*frontend::load_task(path, directory + "smedium.pddl")));
    std::filesystem::remove(path);
    return table;
}

std::vector<lanes::CustomCell> custom_cells(const EncodingContext& context, u32 instance)
{
    const lanes::CustomView v = context.custom_view();
    const u32* row = v.inst + u64{instance} * lanes::k_custom_columns;
    return {v.cells + row[lanes::k_custom_cell_offset],
            v.cells + row[lanes::k_custom_cell_offset] + row[lanes::k_custom_cell_count]};
}

TEST(EncodingSpecContext, CustomCellsAndTheTraversalFollowThePublicRelationIds)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const Example e = worked_example(EncodingSpec::preset(test::encoder_options()));
    const auto encoder = FlatEncoder::create(table, e.spec);
    const EncodingSchema& schema = encoder->schema();
    const EncodingContext& context = encoder->context();
    ASSERT_TRUE(schema.custom());
    EXPECT_NE(context.arrays().find("custom_cells"), nullptr);
    const auto builtin = FlatEncoder::create(table, test::encoder_options());
    EXPECT_EQ(builtin->context().arrays().find("custom_cells"), nullptr);
    // custom_inst, custom_cells, custom_slots, custom_traversal, custom_inputs, custom_collections, custom_fields,
    // custom_schemas and custom_cell_info
    EXPECT_EQ(builtin->context().arrays().arrays().size() + 9, context.arrays().arrays().size());

    const std::vector<lanes::CustomCell> cells = custom_cells(context, 0);
    ASSERT_EQ(cells.size(), 4u);
    EXPECT_EQ(cells[0].relation, schema.find(e.added_on));
    EXPECT_EQ(cells[1].relation, schema.find(e.next_step));
    EXPECT_EQ(cells[2].relation, schema.find(e.proposed_support));
    EXPECT_EQ(cells[3].relation, schema.find(e.two_steps_back));
    const SpecProgram& program = *schema.spec();
    EXPECT_EQ(cells[0].op, static_cast<u32>(lanes::CustomOp::Difference));
    EXPECT_EQ(cells[0].operand, lanes::k_words_fluent);
    EXPECT_EQ(cells[0].operand2, lanes::k_words_input + program.find_input("previous"));
    EXPECT_LT(cells[0].a, cells[0].b);
    EXPECT_EQ(cells[0].arity, 2u);
    EXPECT_EQ(cells[1].op, static_cast<u32>(lanes::CustomOp::Pairs));
    EXPECT_EQ(cells[1].operand, program.find_input("trace"));
    EXPECT_EQ(cells[1].a, 0u);
    EXPECT_EQ(cells[1].b, 1u);
    EXPECT_EQ(cells[2].op, static_cast<u32>(lanes::CustomOp::Rows));
    EXPECT_EQ(cells[2].operand, program.find_input("candidates"));
    EXPECT_EQ(cells[3].a, 2u);
    EXPECT_EQ(cells[3].b, 0u);

    // the slot table: the objects of the difference's items, the entities of the pairs' sides
    const lanes::CustomView v = context.custom_view();
    EXPECT_EQ(v.slots[cells[0].projection].kind, lanes::k_slot_object);
    EXPECT_EQ(v.slots[cells[0].projection + 1].column, 1u);
    const lanes::CustomSlot& left = v.slots[cells[1].projection];
    const lanes::CustomSlot& right = v.slots[cells[1].projection + 1];
    EXPECT_EQ(left.kind, lanes::k_slot_entity);
    EXPECT_EQ(left.collection, program.find_collection("step"));
    EXPECT_EQ(left.position, static_cast<u32>(Position::Left));
    EXPECT_EQ(right.position, static_cast<u32>(Position::Right));

    // the native cells keep the relations of the preset under their public ids, and every traversal walks native and
    // custom cells in ascending relation id
    const lanes::InstanceView native = lanes::instance_view(context.view(), 0);
    const lanes::InstanceView reference = lanes::instance_view(builtin->context().view(), 0);
    ASSERT_EQ(native.num_cells, reference.num_cells);
    for (u32 k = 0; k < native.num_cells; ++k)
        EXPECT_EQ(schema.relation(native.cells[k].relation).name,
                  builtin->schema().relation(reference.cells[k].relation).name);
    const u32* row = v.inst;
    const u32 offset = row[lanes::k_custom_traversal], count = row[lanes::k_custom_traversal + 1];
    ASSERT_EQ(count, native.num_cells + cells.size());
    std::vector<u32> ids;
    for (u32 k = 0; k < count; ++k)
    {
        const u32 entry = v.traversal[offset + k];
        ids.push_back((entry & lanes::k_custom_ref) ? cells[entry & ~lanes::k_custom_ref].relation
                                                    : native.cells[entry].relation);
    }
    EXPECT_TRUE(std::ranges::is_sorted(ids));
    EXPECT_EQ(std::ranges::adjacent_find(ids), ids.end());
    EXPECT_EQ(row[lanes::k_custom_needs], 0u);
}

TEST(EncodingSpecContext, AReorderedDomainBindsToTheSameIdsAndCells)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const auto reordered = reordered_blocks();
    ASSERT_NE(table->predicate_names(), reordered->predicate_names());
    const Example e = worked_example(EncodingSpec::preset(test::encoder_options()));
    const auto a = FlatEncoder::create(table, e.spec);
    const auto b = FlatEncoder::create(reordered, e.spec);
    EXPECT_EQ(a->schema().fingerprint(), b->schema().fingerprint());
    for (const RelationHandle& h : {e.added_on, e.proposed_support, e.next_step, e.two_steps_back})
        EXPECT_EQ(a->schema().find(h), b->schema().find(h));
    const auto x = custom_cells(a->context(), 0), y = custom_cells(b->context(), 0);
    ASSERT_EQ(x.size(), y.size());
    for (usize k = 0; k < x.size(); ++k)
    {
        EXPECT_EQ(x[k].relation, y[k].relation);
        EXPECT_EQ(x[k].op, y[k].op);
        EXPECT_EQ(x[k].b - x[k].a, y[k].b - y[k].a);
    }
    // a schema bound to the reordered domain serves the original table
    const auto foreign = EncodingContext::create(table, b->schema_ptr());
    const auto own = custom_cells(a->context(), 0), served = custom_cells(*foreign, 0);
    ASSERT_EQ(own.size(), served.size());
    for (usize k = 0; k < own.size(); ++k)
    {
        EXPECT_EQ(own[k].a, served[k].a);
        EXPECT_EQ(own[k].b, served[k].b);
    }
}

TEST(EncodingSpecContext, RelationsOverDerivedFactsAddTheNeedForDerivedWords)
{
    const auto table = rl::TaskTable::single(test::pddl_task("features", "p01"));
    FlatOptions options = test::encoder_options();
    options.include_derived = DerivedRelations::None;
    EncodingSpec spec = EncodingSpec::preset(options);
    const Facts available = spec.facts({"available", 1});
    spec.relation("available_now", available, available.objects());
    const auto builtin = FlatEncoder::create(table, options);
    const auto custom = FlatEncoder::create(table, spec);
    EXPECT_FALSE(builtin->context().needs_derived(0));
    EXPECT_TRUE(custom->context().needs_derived(0));
    const auto cells = custom_cells(custom->context(), 0);
    ASSERT_EQ(cells.size(), 1u);
    EXPECT_EQ(cells[0].op, static_cast<u32>(lanes::CustomOp::DerivedFacts));
    EXPECT_EQ(cells[0].operand, lanes::k_words_derived);
    EXPECT_EQ(custom->context().custom_view().inst[lanes::k_custom_needs], 1u);
}

TEST(EncodingSpecContext, TheDeviceContextOfAHistoryPresetBindsItsDeclarationsWithTheBuiltInBounds)
{
    std::mt19937_64 rng(2026);
    CapacityBoundsOptions bounds;
    bounds.graphs = 3;
    bounds.history_steps = 5;
    bounds.actions = false;
    for (const auto& [name, problem] : {std::pair{"blocks", "smedium"}, std::pair{"features", "p01"}})
    {
        const auto table = rl::TaskTable::single(test::pddl_task(name, problem)->frozen());
        for (u32 round = 0; round < 24; ++round)
        {
            FlatOptions options;
            options.goal_derivations = {};
            options.history = true;
            options.history_actions = rng() % 3 != 0;
            options.history_order = rng() % 2 == 0;
            if (rng() % 2 == 0)
                options.history_max_steps = static_cast<u32>(1 + rng() % 3);
            options.targets = {};
            if (rng() % 2 == 0)
                options.targets.push_back(NodeKind::History);
            options.nullary = static_cast<Nullary>(rng() % 3);
            options.predicate_virtual_nodes = rng() % 3 == 0;
            options.include_derived = static_cast<DerivedRelations>(rng() % 3);
            options.equality = rng() % 2 == 0;
            options.include_actions = rng() % 4 == 0;
            options.layout = rng() % 2 == 0 ? Layout::Graph : Layout::Relation;
            options.index = rng() % 2 == 0 ? IndexType::I32 : IndexType::I64;
            const std::string where = std::string(name) + " round " + std::to_string(round);
            const auto host = FlatEncoder::create(table, options)->context_ptr();
            const auto device = EncodingContext::for_device(host);
            EXPECT_FALSE(host->declares_history()) << where;
            EXPECT_EQ(host->program(), nullptr) << where;
            ASSERT_TRUE(device->declares_history()) << where;
            EXPECT_NE(device->program(), nullptr) << where;
            EXPECT_EQ(EncodingContext::for_device(host), device) << where;
            EXPECT_EQ(EncodingContext::for_device(device), device) << where;
            const CapacityBounds a = capacity_bounds(*host, bounds), b = capacity_bounds(*device, bounds);
            EXPECT_EQ(a.entities, b.entities) << where;
            EXPECT_EQ(a.args, b.args) << where;
            EXPECT_EQ(a.targets, b.targets) << where;
            EXPECT_EQ(a.history, b.history) << where;
        }
    }
    // the device encodes the built-in cells of other schemas: without history, with the Simple graph or shared
    // statics, and of a custom schema
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    FlatOptions plain = test::encoder_options();
    FlatOptions simple = plain, shared = plain;
    simple.history = shared.history = true;
    simple.outputs = {Output::Relations, Output::Simple};
    shared.statics = Statics::Shared;
    for (const FlatOptions& options : {plain, simple, shared})
    {
        const auto host = FlatEncoder::create(table, options)->context_ptr();
        EXPECT_EQ(EncodingContext::for_device(host), host);
    }
    const auto custom = FlatEncoder::create(table, worked_example(EncodingSpec::preset(plain)).spec)->context_ptr();
    EXPECT_EQ(EncodingContext::for_device(custom), custom);
}

TEST(EncodingSpecContext, ACustomDefinitionNeedsItsInputs)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const Example e = worked_example(EncodingSpec::preset(test::encoder_options()));
    const auto encoder = FlatEncoder::create(table, e.spec);
    const test::Rows rows = test::random_walk(*table, 0, 4, 3);
    EncodeInput in;
    in.states = rows.view();
    in.task_ids = rows.task_ids.data();
    expect_refused([&] { (void)encoder->encode(in); }, "the definition has 3 inputs, the call gives 0");
    FlatStream stream(encoder);
    expect_refused([&] { stream.append(in); }, "the definition has 3 inputs, the call gives 0");
    EXPECT_EQ(stream.size(), 0u);
    expect_refused([&] { (void)capacity_bounds(encoder->context(), {.graphs = 4}); }, "3 inputs, 0 extents are given");

    // an unedited preset encodes as its options do
    const auto preset = FlatEncoder::create(table, EncodingSpec::preset(test::encoder_options()));
    const auto options = FlatEncoder::create(table, test::encoder_options());
    EXPECT_FALSE(preset->schema().custom());
    EXPECT_EQ(preset->schema().fingerprint(), options->schema().fingerprint());
    const auto x = preset->encode(in), y = options->encode(in);
    ASSERT_EQ(x->arrays().size(), y->arrays().size());
    for (usize i = 0; i < x->arrays().size(); ++i)
    {
        const rl::ArrayInfo& a = x->arrays()[i];
        const rl::ArrayInfo& b = y->arrays()[i];
        ASSERT_EQ(a.name, b.name);
        EXPECT_EQ(a.shape, b.shape) << a.name;
        EXPECT_EQ(std::memcmp(x->data(a), y->data(b), a.elements() * rl::dtype_bytes(a.dtype)), 0) << a.name;
    }
    PhysicalOptions physical;
    physical.layout = Layout::Relation;
    FlatOptions relation_major = test::encoder_options();
    relation_major.layout = Layout::Relation;
    EXPECT_EQ(FlatEncoder::create(table, EncodingSpec::preset(test::encoder_options()), physical)
                  ->schema()
                  .fingerprint(),
              FlatEncoder::create(table, relation_major)->schema().fingerprint());
}

TEST(EncodingSpecContext, TheFingerprintCoversNoPhysicalOption)
{
    const auto table = rl::TaskTable::single(test::pddl_task("gripper", "p01"));
    auto definition = []
    {
        EncodingSpec spec;
        const Facts at = spec.facts({"at", 2});
        spec.relation("place", at, at.objects());
        return spec;
    };
    auto fingerprint = [&](const EncodingSpec& spec, const PhysicalOptions& physical)
    { return FlatEncoder::create(table, spec, physical)->schema().fingerprint(); };
    const u64 plain = fingerprint(definition(), {});
    PhysicalOptions other;
    other.layout = Layout::Relation;
    other.index = IndexType::I64;
    EXPECT_EQ(fingerprint(definition(), other), plain);
    // a definition without relations
    EXPECT_EQ(fingerprint(EncodingSpec(), other), fingerprint(EncodingSpec(), {}));
    EXPECT_NE(fingerprint(EncodingSpec(), {}), plain);
    PhysicalOptions labelled;
    labelled.constant_labels = true;
    for (const EncodingSpec& spec : {definition(), EncodingSpec()})
        EXPECT_THROW((void)fingerprint(spec, labelled), std::invalid_argument);
}

TEST(EncodingSpecContext, ExplainShowsTheSourceSlotsOperatorAndBoundOfEachRelation)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const Example e = worked_example(EncodingSpec::preset(test::encoder_options()));
    const auto encoder = FlatEncoder::create(table, e.spec);
    const Explanation x = explain(encoder->context());
    ASSERT_EQ(x.relations.size(), encoder->schema().num_relations());
    const auto plan = [&](const RelationHandle& h) -> const RelationPlan& { return x.relations[encoder->schema().find(h)]; };

    const RelationPlan& added = plan(e.added_on);
    EXPECT_EQ(added.name, "added_on");
    EXPECT_EQ(added.lane, "custom");
    EXPECT_EQ(added.source, "(state.facts(on/2) - previous.facts(on/2))");
    EXPECT_EQ(added.op, "mask_difference");
    EXPECT_EQ(added.kernel, "objects2");
    EXPECT_EQ(added.slots, (std::vector<std::string>{"object 0", "object 1"}));
    EXPECT_EQ(added.bound, "slots(on)");
    const RelationPlan& on = x.relations[*encoder->schema().find("on")];
    EXPECT_EQ(on.op, "fluent_slots");
    EXPECT_EQ(on.bound, "slots(on)");
    ASSERT_TRUE(added.max_tuples && on.max_tuples);
    EXPECT_EQ(*added.max_tuples, *on.max_tuples);
    EXPECT_GT(*on.max_tuples, 0u);

    const RelationPlan& support = plan(e.proposed_support);
    EXPECT_EQ(support.op, "row_items");
    EXPECT_EQ(support.source, "candidates");
    EXPECT_EQ(support.bound, "min(count[candidates], K[candidates])");
    EXPECT_FALSE(support.max_tuples);

    const RelationPlan& next = plan(e.next_step);
    EXPECT_EQ(next.op, "row_pairs");
    EXPECT_EQ(next.kernel, "left_right");
    EXPECT_EQ(next.source, "trace.pairs(0, 1)");
    EXPECT_EQ(next.slots, (std::vector<std::string>{"step[left]", "step[right]"}));
    EXPECT_EQ(next.bound, "max(min(count[trace], 4) - 1, 0)");
    EXPECT_EQ(next.max_tuples, std::optional<u64>(3));
    const RelationPlan& back = plan(e.two_steps_back);
    EXPECT_EQ(back.source, "trace.pairs(2, 0)");
    EXPECT_EQ(back.max_tuples, std::optional<u64>(2));

    // the inputs a call supplies, and the readable form
    ASSERT_EQ(x.inputs.size(), 3u);
    EXPECT_EQ(x.inputs[0].name, "candidates");
    ASSERT_EQ(x.inputs[0].arrays.size(), 2u);
    EXPECT_EQ(x.inputs[0].arrays[1].name, "candidates.objects");
    ASSERT_EQ(x.inputs[2].arrays.size(), 3u);
    EXPECT_EQ(x.inputs[2].arrays[1].name, "trace.head");
    EXPECT_TRUE(x.inputs[2].arrays[1].optional);
    EXPECT_EQ(x.inputs[2].arrays.back().name, "trace.dt");
    EXPECT_EQ(x.derived_instances, 0u);
    EXPECT_EQ(x.instances, 1u);
    // the nodes: the objects first, and the relations whose tuples hold a node of each kind
    const auto node = [&](std::string_view name) -> const NodePlan*
    {
        const auto it = std::ranges::find(x.nodes, name, &NodePlan::name);
        return it == x.nodes.end() ? nullptr : &*it;
    };
    ASSERT_FALSE(x.nodes.empty());
    EXPECT_EQ(x.nodes.front().name, "object");
    EXPECT_EQ(x.nodes.front().max_nodes, std::optional<u64>(table->max_objects()));
    ASSERT_NE(node("step"), nullptr);
    EXPECT_EQ(node("step")->bound, "min(count[trace], 4)");
    EXPECT_EQ(node("step")->max_nodes, std::optional<u64>(4));
    EXPECT_EQ(node("step")->relations, (std::vector<std::string>{"next_step", "two_steps_back"}));
    EXPECT_EQ(node("history_step"), nullptr);

    const std::string text = x.text();
    EXPECT_NE(text.find("added_on [custom] mask_difference/objects2 <- (state.facts(on/2) - previous.facts(on/2)); "
                        "slots (object 0, "
                        "object 1); tuples <= slots(on) <= "),
              std::string::npos)
        << text;
    EXPECT_NE(text.find("input trace (rows, required): trace.count int32[G] trace.head int32[G] (optional) "
                        "trace.dt int32[G, H[trace]]"),
              std::string::npos)
        << text;
}
}
