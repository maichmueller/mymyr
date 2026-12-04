#pragma once

// The relation catalog of an encoding: which relations a batch of encoded states holds, in which order, with which
// arities and slot roles. A schema is a function of the domain (its predicates and action schemas) and the options
// alone, never of the instances of a task table, so a table of training instances and one of evaluation instances over
// the same domain give the same relation ids to the same relations.
//
// Relations are named in the convention `[+]on[g][sat]`: a sign prefix `[+]` / `[-]` for goal and history relations,
// the predicate or action schema name, a modifier `[hist]` for history relations, a goal level `[g]` (the goal) or
// `[sg]`, `[ssg]`, `[sssg]` (subgoal layers), a derivation `[sat]` / `[unsat]` / `[sat+]` / `[sat-]`, and `[state]` for
// the state-anchored variant of a full horizon without its root; the numeric relations `[num]f` list the ground terms of
// a numeric function f. The history relations of actions (FlatOptions::history_actions) carry the action relation name
// with `[hist]` and no sign, `drive[hist]`, and `_hist_next_` (FlatOptions::history_order) relates consecutive history
// steps. The catalog is sorted by name, bytewise, which makes the relation ids independent of the
// declaration order in the domain, and the numeric relations follow it, sorted by name: their ids are the last ones, so
// a schema without numeric functions has the ids it would have without that lane. State relations carry the plain
// predicate name.
//
// A schema can also be the binding of a relation definition (EncodingSpec, spec.hpp) to a domain: its relations are the
// preset's built-in relations (if the definition extends one) and the definition's own relations, of lane Custom, sorted
// together by name with the numeric relations last. Such a custom schema allocates an entity role and a slot role
// `<collection>_slot` for each collection of the definition, after the built-in codes, in bytewise name order within
// each namespace. Binding an unchanged preset gives the preset's built-in schema.

#include "mymyr/encoding/detail/custom_cells.hpp"
#include "mymyr/encoding/options.hpp"
#include "mymyr/encoding/spec.hpp"
#include "mymyr/rl/task_table.hpp"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr::encoding
{
/// Version of the catalog rules; part of the fingerprint.
inline constexpr u32 k_schema_version = 1;

enum class PredicateKind : u8
{
    Static,
    Fluent,
    Derived,
};

/// What a schema is built from: the predicates and action schemas of a domain, in declaration order.
struct DomainSignature
{
    struct Predicate
    {
        std::string name;
        u32 arity = 0;
        PredicateKind kind = PredicateKind::Fluent;
        /// A helper of the domain (formalism::HelperKind::Domain): a derived predicate that normalization introduced.
        bool compiled = false;
    };
    struct ActionSchema
    {
        std::string name;
        /// The parameters of the normalized schema: the written ones and those normalization adds for the variables of
        /// an existential condition, without the collapsed ones (formalism::CollapsedParameter). An action relation
        /// holds all of them.
        u32 arity = 0;
    };
    enum class FunctionKind : u8
    {
        Static,     // its values are fixed by the problem
        Fluent,     // the states give it values
        Auxiliary,  // total-cost: it only feeds the metric
    };
    struct Function
    {
        std::string name;
        u32 arity = 0;
        FunctionKind kind = FunctionKind::Static;
    };
    std::vector<Predicate> predicates;
    std::vector<ActionSchema> schemas;
    /// The numeric functions of the domain, in declaration order. Only the fluent ones have relations.
    std::vector<Function> functions;
    /// The constants of the domain, in declaration order: they are the first objects of every instance, so the
    /// constant with index c is the object with id c.
    std::vector<std::string> constants;
    /// Whether `constants` lists the domain's constants: false when an instance was read from mymyr's text format,
    /// which does not record them (FlatOptions::constant_labels then refuses the domain).
    bool constants_recorded = true;

    /// The domain of a task table: its domain predicates (the front end's helper predicates for quantified conditions
    /// among them; the predicates only a problem's axioms define are not part of it), its numeric functions and its
    /// action schemas. Throws std::invalid_argument if the instances do not declare the same numeric functions.
    [[nodiscard]] static DomainSignature of(const rl::TaskTable& table);
};

/// The part of a batch a relation belongs to.
enum class Lane : u8
{
    Fluent,           // the atoms of a fluent predicate in the state
    Static,           // the atoms of a static predicate (the types included)
    Derived,          // the atoms of a derived predicate in the state
    Goal,             // goal literals (and subgoal literals of a level above 0)
    GoalDerivation,   // goal literals that hold / do not hold in the state
    GoalSatisfaction, // the same for the nodes of a horizon, and the goals a delta node newly satisfies / falsifies
    History,          // literals and actions of earlier steps, and the order of the steps
    Action,           // the ground actions of one action schema
    Parent,           // the parent relation of a horizon
    Sibling,          // the sibling relation of a horizon
    Cousin,           // the cousin relation of a horizon
    Numeric,          // the ground terms of a numeric function, each with a value of the state
    Custom,           // a relation of a definition (EncodingSchema::custom_relation describes it)
};

[[nodiscard]] std::string_view to_string(Lane lane) noexcept;

/// What one position of a tuple holds. Argument positions come last, behind the positions of the other roles.
enum class SlotRole : u8
{
    Argument,
    Predicate,      // the entity of the tuple's predicate (predicate virtual nodes)
    State,          // the state node of a horizon
    Action,         // the entity of the ground action
    GoalTarget,
    SubgoalTarget,
    HistoryTarget,
    History,        // the entity of the history step
    Auxiliary,      // the graph's auxiliary entity: the only argument of a nullary relation (Nullary::Auxiliary)
};

/// The roles of the entities of a graph. Objects come first.
enum class EntityRole : u8
{
    Object,
    PredicateVirtual,
    Goal,
    Subgoal,
    Action,
    History,
    HistoryTarget,
    State,
    Auxiliary,  // one per graph; the entity that nullary atoms are tuples over
};

/// The name of the auxiliary entity of a graph.
inline constexpr std::string_view k_auxiliary_entity_name = "auxiliary";

/// The codes of the target groups: the group of an entity that can be a target. They are fixed, not numbered by the
/// groups that an encoder has.
enum class TargetGroup : u8
{
    Goal,
    Subgoal,
    Action,
    History,
    State,
};

inline constexpr std::array<std::string_view, 9> k_slot_role_names = {
    "argument_slot",    "predicate_slot",      "state_slot",          "action_slot",   "goal_target_slot",
    "subgoal_target_slot", "history_target_slot", "history_slot", "auxiliary_slot"};
inline constexpr std::array<std::string_view, 9> k_entity_role_names = {
    "object", "predicate_virtual", "goal", "subgoal", "action", "history", "history_target", "state",
    k_auxiliary_entity_name};
inline constexpr std::array<std::string_view, 5> k_target_group_names = {"goal", "subgoal", "action", "history",
                                                                          "state"};

[[nodiscard]] inline std::string_view to_string(SlotRole role) noexcept
{
    return k_slot_role_names[static_cast<usize>(role)];
}
[[nodiscard]] inline std::string_view to_string(EntityRole role) noexcept
{
    return k_entity_role_names[static_cast<usize>(role)];
}
[[nodiscard]] inline std::string_view to_string(TargetGroup group) noexcept
{
    return k_target_group_names[static_cast<usize>(group)];
}

/// The most codes of each role namespace (entity roles, slot roles, target groups): their codes are u8.
inline constexpr u32 k_max_role_codes = 256;

/// How a custom relation's tuples are made, resolved against a domain. A relation over a family is one custom relation
/// per member, each with the member's predicate or action schemas.
struct CustomRelation
{
    u32 relation = 0;  // SpecProgram::relations index
    u32 producer = 0;  // SpecProgram::operators index of its source
    i32 predicate = -1;                          // ItemLiterals: the domain predicate (DomainSignature::predicates id)
    PredicateKind kind = PredicateKind::Fluent;  // ItemLiterals: its kind
    std::vector<u32> schemas;  // ItemActions: the domain's action schemas of the family member, ascending
    std::vector<detail::CustomSlot> slots;  // its encoded slots in order: the rows of the context's slot table
};

/// A domain's resolution of an operator of a definition that reads facts (SpecOp::StateFacts, InputFacts, and the
/// operands of Difference and Intersection): the domain predicate and its kind.
struct ResolvedFacts
{
    i32 predicate = -1;  // DomainSignature::predicates id; -1 for an operator that reads no predicate
    PredicateKind kind = PredicateKind::Fluent;
};

/// The codes of a definition's collection in a custom schema.
struct CustomCollection
{
    u32 collection = 0;  // SpecProgram::collections index
    u8 entity_role = 0;  // the role of its entities (EncodingSchema::entity_role_names)
    u8 slot_role = 0;    // the role of a slot that refers to one of them (EncodingSchema::slot_role_names)
};

/// The slots a relation over the literals of `predicate_arity`-ary predicates (ProjectionKind::PredicateSlots) or over
/// the actions of a `predicate_arity`-ary action family (BindingSlots) gets under `options`: the predicate slot (with
/// predicate virtual nodes; literals only), then the arguments, or for arity 0 the auxiliary slot (Nullary::Auxiliary)
/// or none (Arity0); none at all under Nullary::Omit for arity 0, which has no relation (`omitted` then true).
struct SlotGroup
{
    bool predicate = false;
    u32 arguments = 0;
    bool auxiliary = false;
    bool omitted = false;
};
[[nodiscard]] SlotGroup slot_group(const FlatOptions& options, ProjectionKind kind, u32 arity);

/// One relation of the catalog.
struct Relation
{
    std::string name;
    Lane lane = Lane::Fluent;
    i8 sign = 0;                                // +1, -1, or 0 for a relation without a sign
    std::optional<u8> level;                    // goal level (0: the goal); none for other relations
    std::optional<GoalDerivation> derivation;   // none for plain goal relations and relations without a goal
    bool state_anchored = false;                // the `[state]` variant of a full horizon without its root
    i32 predicate = -1;                         // domain predicate id, or -1
    bool compiled = false;                      // the predicate is a derived one that normalization introduced
                                                // (DomainSignature::Predicate::compiled)
    i32 schema = -1;                            // first action schema of this name and arity, or -1
    i32 function = -1;                          // numeric function (DomainSignature::functions), or -1
    u32 arity = 0;                              // encoded arity: the slots of the other roles plus the arguments
                                                // (one auxiliary slot for a nullary predicate, none under
                                                // Nullary::Arity0)
    u32 logical_arity = 0;                      // arguments: the arity of the predicate or action schema
};

class EncodingSchema;

/// A relation of a definition bound to a domain (a relation over a family: one per member whose slot group is not
/// omitted): its catalog entry (lane Custom, with the sign, predicate, action schema and arguments of its member), its
/// slot roles and how its tuples are made.
struct BoundRelation
{
    Relation relation;
    std::vector<SlotRole> roles;
    CustomRelation custom;
};

/// The relations of `program` bound to `domain` under `options` (the slot groups of literals and actions follow them):
/// families expanded in their members' order, names from the templates, the codes of the collections (`collections`,
/// one per program collection) and of the target groups from `schema`'s role names. Throws std::invalid_argument for
/// a definition that does not bind: a predicate or action the domain lacks or has with another arity, and two of its
/// relations of one name.
[[nodiscard]] std::vector<BoundRelation> bind_relations(const DomainSignature& domain, const SpecProgram& program,
                                                        const FlatOptions& options, const EncodingSchema& schema,
                                                        std::span<const CustomCollection> collections);

/// How the history relations of a schema without a definition of its own run: the built-in history cells, or the
/// declarations of EncodingSpec::preset_history on the executor of relation definitions (on the CPU, for flat batches
/// of the relation arrays with repeated statics and no numeric relations; other schemas keep the built-in cells). Both
/// give the same batches. The choice is process-wide and read when an encoding context is created.
enum class HistoryExecution : u8
{
    Native,
    Declarations,
};
void set_history_execution(HistoryExecution execution) noexcept;
[[nodiscard]] HistoryExecution history_execution() noexcept;

/// Throws std::invalid_argument for a custom schema (EncodingSchema::custom) on an executor without relation definitions
/// (`executor`: the CUDA or the JAX one; the CPU encoder executes them). The message names the executor and the
/// schema's first custom relation.
void require_executor(const EncodingSchema& schema, std::string_view executor);

class EncodingSchema
{
public:
    /// Builds the catalog of `domain` under `options` (checked and normalized, see normalized()). Throws
    /// std::invalid_argument ("mymyr: encoding: ...") for invalid options, a domain with two predicates of one name, or
    /// two relations that would get the same name. Action schemas may share a name: those of one name and arity share
    /// a relation.
    [[nodiscard]] static std::shared_ptr<const EncodingSchema> create(const DomainSignature& domain,
                                                                     const FlatOptions& options = {});
    [[nodiscard]] static std::shared_ptr<const EncodingSchema> create(const rl::TaskTable& table,
                                                                     const FlatOptions& options = {});
    /// Binds the definition `spec` (frozen by the call) to `domain` with the physical options `physical`. An unchanged
    /// preset gives create(domain, preset options with `physical`). Otherwise the result is a custom schema: the
    /// preset's relations and the definition's, resolved against the domain (predicates by name, checked against their
    /// declared arity and kind; mask operands checked to share their slot universe). Throws std::invalid_argument for
    /// a definition that does not bind: a predicate the domain lacks or has with another arity or kind, masks over
    /// different slot universes, the facts of a predicate the options leave out (`=` without equality), a relation
    /// name that is also a preset relation's, more than k_max_role_codes codes in a role namespace, and the physical
    /// or preset options a custom schema does not support (the Simple output, shared statics, numeric relations).
    [[nodiscard]] static std::shared_ptr<const EncodingSchema> create(const DomainSignature& domain,
                                                                     const EncodingSpec& spec,
                                                                     const PhysicalOptions& physical = {});
    [[nodiscard]] static std::shared_ptr<const EncodingSchema> create(const rl::TaskTable& table,
                                                                     const EncodingSpec& spec,
                                                                     const PhysicalOptions& physical = {});
    /// The same definition (or options) and physical options bound to `domain`: equal to this schema iff the
    /// fingerprints are equal, with `domain`'s own predicate and schema ids.
    [[nodiscard]] std::shared_ptr<const EncodingSchema> rebind(const DomainSignature& domain) const;
    /// The schema of `domain` without any relation: the native part of a custom schema without a preset.
    [[nodiscard]] static std::shared_ptr<const EncodingSchema> empty(const DomainSignature& domain,
                                                                    const PhysicalOptions& physical = {});

    /// The options in normal form. Of a custom schema: the preset's options (with every relation family off for a
    /// definition without a preset) and the physical options of the binding.
    [[nodiscard]] const FlatOptions& options() const noexcept { return m_options; }
    /// The physical options (PhysicalOptions) of options().
    [[nodiscard]] PhysicalOptions physical() const noexcept { return physical_options(m_options); }

    /// Whether the schema binds a definition that is not an unchanged preset: it has relations of lane Custom or
    /// collections, and the encoder needs an executor for them.
    [[nodiscard]] bool custom() const noexcept { return m_spec != nullptr; }
    /// The definition a custom schema binds (null for any other schema).
    [[nodiscard]] const std::shared_ptr<const SpecProgram>& spec() const noexcept { return m_spec; }
    /// Whether the definition of a custom schema extends a preset (options() then gives the preset's options).
    [[nodiscard]] bool has_preset() const noexcept { return m_spec && m_spec->preset.has_value(); }
    /// The custom relation with id `id`, or null for a relation of another lane.
    [[nodiscard]] const CustomRelation* custom_relation(u32 id) const;
    /// The resolution of each operator of the definition (SpecProgram::operators), empty for a schema without one.
    [[nodiscard]] std::span<const ResolvedFacts> resolved_operators() const noexcept { return m_resolved; }
    /// The codes of each collection of the definition, in SpecProgram::collections order.
    [[nodiscard]] std::span<const CustomCollection> custom_collections() const noexcept { return m_collections; }
    /// The relation id of a handle of a definition with this schema's definition fingerprint. Throws
    /// std::invalid_argument for a handle of another definition (even one whose node index matches) or of another
    /// kind, and for a schema that binds no definition.
    [[nodiscard]] u32 find(const RelationHandle& relation) const;

    /// The relations, sorted by name (bytewise) and followed by the numeric relations, sorted by name; a relation's id is
    /// its position.
    [[nodiscard]] u32 num_relations() const noexcept { return static_cast<u32>(m_relations.size()); }
    [[nodiscard]] const std::vector<Relation>& relations() const noexcept { return m_relations; }
    [[nodiscard]] const Relation& relation(u32 id) const { return m_relations.at(id); }
    /// The id of the relation with this name.
    [[nodiscard]] std::optional<u32> find(std::string_view name) const;

    /// The slot roles of a relation, one per encoded position: its leading slots (state, action, targets, history),
    /// then the predicate slot, then the arguments (the auxiliary slot for a nullary predicate, nothing under
    /// Nullary::Arity0: a nullary state relation then has no slot at all).
    [[nodiscard]] std::span<const SlotRole> slot_roles(u32 id) const;
    /// All slot roles, relation after relation, and the offset of each relation's roles (num_relations() + 1 entries).
    [[nodiscard]] std::span<const SlotRole> all_slot_roles() const noexcept { return m_roles; }
    [[nodiscard]] std::span<const u32> slot_role_offsets() const noexcept { return m_role_offsets; }

    /// The relation of each action schema of the domain (empty without action relations). The front end splits an
    /// action whose precondition has a disjunction into one schema per disjunct: schemas of one name and arity share a
    /// relation, and a name with several arities has one relation `name#arity` per arity.
    [[nodiscard]] std::span<const i32> schema_relations() const noexcept { return m_schema_relation; }
    /// The history relation of each action schema of the domain (FlatOptions::history_actions; empty without it),
    /// shared like the action relations; -1 for a schema without parameters under Nullary::Omit, which has none.
    [[nodiscard]] std::span<const i32> schema_history_relations() const noexcept { return m_schema_history_relation; }

    /// The key of a relation's predicate for the predicate virtual nodes, a relation id: the predicate's plain state
    /// relation, or its first relation if the schema has none; -1 for a relation without a predicate. The entity_ref
    /// of a virtual node is its key.
    [[nodiscard]] i32 virtual_key(u32 relation) const { return m_virtual_key.at(relation); }

    /// The rank of a relation's predicate among the predicates that have relations, by ascending name of the domain
    /// predicate; -1 for a relation without a predicate. A graph numbers its virtual nodes in the order of these ranks.
    [[nodiscard]] i32 virtual_rank(u32 relation) const { return m_virtual_rank.at(relation); }

    /// The predicates that have relations (the distinct ranks).
    [[nodiscard]] u32 num_virtual_predicates() const noexcept { return m_num_virtual_predicates; }

    /// The names of all entity roles, slot roles and target groups, indexed by code. The built-in codes are fixed (the
    /// auxiliary role is listed whether or not the schema has nullary relations); a custom schema appends the codes of
    /// its collections.
    [[nodiscard]] std::span<const std::string_view> entity_role_names() const noexcept { return m_entity_role_names; }
    [[nodiscard]] std::span<const std::string_view> slot_role_names() const noexcept { return m_slot_role_names; }
    [[nodiscard]] std::span<const std::string_view> target_group_names() const noexcept { return m_target_group_names; }
    /// The entity role and the slot role of the targets of the target group with code `group`: of goal targets Goal
    /// and GoalTarget, of subgoal targets Subgoal and SubgoalTarget, of ground actions Action and Action, of history
    /// targets HistoryTarget and HistoryTarget, of horizon states State and State, and of a group `g` of a definition
    /// the codes of `g_target` and `g_target_slot`.
    [[nodiscard]] std::pair<u8, u8> target_roles(u8 group) const;
    /// The domain name of a relation's predicate, action schema or numeric function, the name a description of its
    /// tuples uses (an action relation `name#arity` has the schema name); empty for a relation of none of them (the
    /// order of the history steps, a definition's relations over its inputs).
    [[nodiscard]] std::string_view member_name(u32 id) const { return m_member_names.at(id); }

    /// Whether a batch of this schema omits `entity_role` and `entity_ref`: the options say `entity_arrays = auto` and
    /// configure nothing that makes an entity of another role than object or auxiliary: no target sources, no predicate
    /// virtual nodes, no action relations (their ground actions are entities), no history (its steps are entities) and
    /// no horizon mode. Every entity of every graph is then an object or the auxiliary entity. The omitted arrays are
    /// then implicit: the entity with local index j of graph g (entity id entity_offsets[g] + j) has role Object and
    /// ref j if j < num_objects[g], and otherwise role Auxiliary and ref -1 (it is the graph's last and only entity
    /// past the objects).
    [[nodiscard]] bool implicit_entity_arrays() const noexcept { return m_implicit_entities; }
    /// Whether a batch stores `relation_counts` (FlatOptions::emit_counts).
    [[nodiscard]] bool emits_counts() const noexcept { return m_options.emit_counts; }
    /// Whether a batch stores `goal_complete`: the schema has goal relations (of any level or derivation).
    [[nodiscard]] bool has_goal_complete() const noexcept { return m_goal_complete; }
    /// Whether a batch stores the target arrays `target_offsets`, `target_entity` and `target_group`: the options name
    /// at least one target source, a horizon mode (its candidate state nodes are the targets), or relations of a
    /// definition give their tuples targets.
    [[nodiscard]] bool has_targets() const noexcept
    {
        return !m_options.targets.empty() || m_options.horizon.mode != HorizonMode::None || m_own_targets;
    }
    /// Whether the schema is that of a horizon: batches then hold state entities (see FlatHorizonEncoder).
    [[nodiscard]] bool has_horizon() const noexcept { return m_options.horizon.mode != HorizonMode::None; }

    /// Whether a batch stores the history arrays `history_offsets`, `history_entity` and `history_dt`
    /// (FlatOptions::history).
    [[nodiscard]] bool has_history() const noexcept { return m_options.history; }
    /// Whether the schema has subgoal relations: goal relations of a level above 0, including the ones of a horizon.
    [[nodiscard]] bool has_subgoals() const noexcept { return m_subgoals; }

    /// Whether a batch stores the relation arrays (relation_counts, relation_offsets, relation_arg_offsets and
    /// relation_args): FlatOptions::outputs has Relations.
    [[nodiscard]] bool emits_relations() const noexcept { return m_options.outputs.contains(Output::Relations); }
    /// Whether the schema has numeric relations (a numeric domain with include_numeric).
    [[nodiscard]] bool has_numeric() const noexcept { return m_first_numeric != num_relations(); }
    /// The id of the first numeric relation: the relations from it on are the numeric ones (num_relations() without any).
    [[nodiscard]] u32 first_numeric_relation() const noexcept { return m_first_numeric; }
    /// Whether a batch stores `numeric_values`: the schema has numeric relations and stores the relation arrays.
    [[nodiscard]] bool stores_numeric_values() const noexcept { return has_numeric() && emits_relations(); }
    /// Whether a batch stores `node_value`: the schema has numeric relations and stores the Simple graph.
    [[nodiscard]] bool stores_node_value() const noexcept { return has_numeric() && emits_simple(); }

    /// Whether a batch stores the Simple graph (node_offsets, node_label, edge_offsets, edge_index and edge_label):
    /// FlatOptions::outputs has Simple.
    [[nodiscard]] bool emits_simple() const noexcept { return m_options.outputs.contains(Output::Simple); }
    /// The largest encoded arity of a relation, K: slot k of an atom's tuple labels its edge to the entity k, and the
    /// edge back has the label K + k. At least 1.
    [[nodiscard]] u32 simple_max_arity() const noexcept { return m_simple_max_arity; }
    /// The relations without argument slots (encoded arity 0: the nullary relations under Nullary::Arity0 that have no
    /// leading slot). A cell of one holds at most one tuple, the empty one, which bounds the Simple nodes of a batch
    /// within capacities (simple_node_capacity).
    [[nodiscard]] u32 argumentless_relations() const noexcept { return m_argumentless_relations; }
    /// The domain's constants a node label of its own is given with FlatOptions::constant_labels (otherwise 0).
    [[nodiscard]] u32 simple_constants() const noexcept { return m_simple_constants; }
    /// The number of node labels of the Simple graph: the 9 entity roles, then one per relation, then one per
    /// constant with constant_labels.
    [[nodiscard]] u32 simple_node_labels() const noexcept
    {
        return static_cast<u32>(k_entity_role_names.size()) + num_relations() + m_simple_constants;
    }
    /// The number of edge labels of the Simple graph, 2K.
    [[nodiscard]] u32 simple_edge_labels() const noexcept { return 2 * m_simple_max_arity; }
    /// The name of each node label: the entity role names, then the relation names, then the constant names. Label
    /// 9 + r is relation r; with constant_labels label 9 + R + c is the constant c.
    [[nodiscard]] std::vector<std::string> simple_label_names() const;
    /// The name of each edge label: "<k>" for the edge from the entity at position k of an atom to the atom, "<k>^-1"
    /// for the edge back (label K + k).
    [[nodiscard]] std::vector<std::string> simple_edge_label_names() const;

    /// Whether a batch stores the static tuples once per instance, in static blocks (FlatOptions::statics).
    [[nodiscard]] bool shared_statics() const noexcept { return m_options.statics == Statics::Shared; }
    /// The ids of the relations of the static lane, ascending (catalog order): with shared statics, the relations whose
    /// tuples a batch stores in its static blocks instead of in its graphs.
    [[nodiscard]] std::span<const u32> static_relations() const noexcept { return m_static_relations; }

    /// A 64-bit hash of the catalog (names, lanes, arities, slot roles), the rule version, and the options that shape
    /// the encoded arrays beyond the catalog (of a custom schema: of the catalog, the role names, the definition's
    /// fingerprint and the kinds of the predicates its operators resolved to, and of no physical option): the layout, the index type, whether relation_counts and the entity arrays
    /// are stored, whether the statics are shared, the target sources, the history lane with its step limit, the horizon
    /// mode and root policy, the outputs and constant labels when they differ from the default (relations only, no
    /// constant labels), and the numeric dtype of a schema that stores numeric values. It does not depend on the
    /// declaration order of the domain, on predicate or schema ids, or on the process or the build.
    [[nodiscard]] u64 fingerprint() const noexcept { return m_fingerprint; }

private:
    EncodingSchema() = default;
    friend struct SchemaBuilder;

    FlatOptions m_options;
    std::shared_ptr<const SpecProgram> m_spec;
    std::vector<CustomRelation> m_custom;   // per custom relation, in id order
    std::vector<u32> m_custom_index;        // per relation: its m_custom entry, or ~0
    std::vector<ResolvedFacts> m_resolved;
    std::vector<CustomCollection> m_collections;
    std::vector<std::string> m_role_storage;  // the custom role names
    std::vector<std::string_view> m_entity_role_names, m_slot_role_names, m_target_group_names;
    std::vector<Relation> m_relations;
    std::vector<std::string> m_member_names;  // per relation: member_name
    std::vector<SlotRole> m_roles;
    std::vector<u32> m_role_offsets;
    std::vector<i32> m_schema_relation;
    std::vector<i32> m_schema_history_relation;
    std::vector<i32> m_virtual_key;
    std::vector<i32> m_virtual_rank;
    std::vector<u32> m_static_relations;
    u32 m_num_virtual_predicates = 0;
    u32 m_simple_max_arity = 1;
    u32 m_argumentless_relations = 0;
    u32 m_simple_constants = 0;
    u32 m_first_numeric = 0;
    std::vector<std::string> m_constants;
    bool m_implicit_entities = false;
    bool m_own_targets = false;  // relations of the definition have per-tuple targets
    bool m_goal_complete = false;
    bool m_subgoals = false;
    u64 m_fingerprint = 0;
};
}
