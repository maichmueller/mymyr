#pragma once

// Options of the relational encodings. They decide which relations an EncodingSchema (schema.hpp) lists and how the
// encoded arrays are laid out; every option that changes the encoded output is part of the schema fingerprint.

#include "mymyr/core/types.hpp"
#include "mymyr/encoding/repeated_literals.hpp"

#include <array>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr::encoding
{
/// A small set of enumerators of E (at most 32 of them), ordered by enumerator value when iterated.
template<class E>
class EnumSet
{
public:
    constexpr EnumSet() noexcept = default;
    constexpr EnumSet(std::initializer_list<E> members) noexcept
    {
        for (E member : members)
            insert(member);
    }

    constexpr void insert(E member) noexcept { m_bits |= bit(member); }
    constexpr void erase(E member) noexcept { m_bits &= ~bit(member); }
    [[nodiscard]] constexpr bool contains(E member) const noexcept { return (m_bits & bit(member)) != 0; }
    [[nodiscard]] constexpr bool empty() const noexcept { return m_bits == 0; }
    /// The members as a bit mask (bit i: the enumerator with value i).
    [[nodiscard]] constexpr u32 bits() const noexcept { return m_bits; }
    /// The members in enumerator order.
    [[nodiscard]] std::vector<E> members() const
    {
        std::vector<E> out;
        for (u32 i = 0; i < 32; ++i)
            if ((m_bits >> i) & 1u)
                out.push_back(static_cast<E>(i));
        return out;
    }
    [[nodiscard]] friend constexpr bool operator==(EnumSet, EnumSet) noexcept = default;

private:
    [[nodiscard]] static constexpr u32 bit(E member) noexcept { return u32{1} << static_cast<u32>(member); }
    u32 m_bits = 0;
};

/// The parts of the goal literals that have relations, nodes or targets of their own. Plain is every literal; Satisfied
/// / Unsatisfied are the literals that hold / do not hold in the encoded state. The added and kept parts divide these
/// two by the previous state of the row: AddedSatisfied and AddedUnsatisfied are the literals whose truth has changed
/// since then (newly satisfied, newly unsatisfied), KeptSatisfied and KeptUnsatisfied those whose truth has not (still
/// satisfied, still unsatisfied). In a delta horizon the added parts compare a node with its root instead.
enum class GoalDerivation : u8
{
    Plain,
    Satisfied,
    Unsatisfied,
    AddedSatisfied,
    AddedUnsatisfied,
    KeptSatisfied,
    KeptUnsatisfied,
};

/// The things that can be entities of a graph and targets of a batch: the objects, the literals of the goal, those of
/// the subgoal levels, the ground actions, the literals and actions of the history steps, and the states of a horizon,
/// which can be named as targets only. State nodes, history steps and the auxiliary entity exist whenever a relation
/// needs them.
enum class NodeKind : u8
{
    Object,
    Goal,
    Subgoal,
    Action,
    History,
    State,
};

/// A name of FlatOptions::nodes and FlatOptions::targets: a kind of node, for goals and subgoals optionally one part of
/// them (`goal_satisfied`: the goal literals that hold). `goal_plain` is every goal in one undivided group; `goal` is
/// every goal, divided as the goal relations are.
struct NodeName
{
    NodeKind kind = NodeKind::Object;
    /// Goals and subgoals: the part, or nullopt for the bare name.
    std::optional<GoalDerivation> part = std::nullopt;

    constexpr NodeName() noexcept = default;
    constexpr NodeName(NodeKind kind, std::optional<GoalDerivation> part = std::nullopt) noexcept
        : kind(kind), part(part)
    {
    }

    /// The name a text spells, or nullopt.
    [[nodiscard]] static std::optional<NodeName> parse(std::string_view text) noexcept;
    [[nodiscard]] std::string str() const;

    [[nodiscard]] friend constexpr bool operator==(const NodeName&, const NodeName&) noexcept = default;
};

/// The names the texts spell, for the option `option` ("nodes" or "targets"). Throws std::invalid_argument for a text
/// that spells none, with the kinds that exist.
[[nodiscard]] std::vector<NodeName> parse_node_names(std::string_view option, std::span<const std::string> texts);

/// Which goal relations carry the node of a goal literal in front of its objects. Every: each relation all of whose
/// literals have nodes. Plain: the plain relation alone, for goals that are one undivided group; the `entity_ref` of
/// such a node is the position of its literal's tuple in the plain relation instead of its literal key (literals.hpp).
enum class GoalNodeIn : u8
{
    Every,
    Plain,
};

/// What an encoding stores. Relations is the relation tuples (the relation_* arrays); Simple is the homogeneous
/// atom-object incidence graph built from the same tuples (the node_*, edge_* arrays).
enum class Output : u8
{
    Relations,
    Simple,
};

using GoalDerivations = EnumSet<GoalDerivation>;
using Outputs = EnumSet<Output>;

/// The goal relations of every encoder by default: the goal split into the literals that hold and those that do not.
inline constexpr GoalDerivations k_default_goal_derivations{GoalDerivation::Satisfied, GoalDerivation::Unsatisfied};

/// Order of the tuples of a batch: Graph groups them by graph and then by relation, Relation by relation and then by
/// graph (all tuples of a relation are contiguous across the graphs).
enum class Layout : u8
{
    Graph,
    Relation,
};

/// Whether a batch stores `entity_role` and `entity_ref`. Auto omits them when the options leave every entity of every
/// graph an object or the auxiliary entity (EncodingSchema::implicit_entity_arrays has the exact rule and the implicit
/// values); Always stores them.
enum class EntityArrays : u8
{
    Auto,
    Always,
};

/// Where the tuples of the static relations (the static predicates, the types included) live. Repeat writes them into
/// every graph. Shared leaves the static relations empty in the graphs and writes the static tuples of each instance
/// once for the batch, in static blocks (encoder.hpp), with graph-local entity ids.
enum class Statics : u8
{
    Repeat,
    Shared,
};

/// How the atoms of a nullary predicate (a predicate without arguments) are encoded. Auxiliary makes each a tuple over
/// the graph's auxiliary entity, an entity a graph has exactly when it has such a tuple, so that the fact has a node to
/// attach to. Arity0 gives the nullary relations no argument slot: a tuple holds only the slots of its other roles (a
/// state tuple is empty), and no graph has an auxiliary entity. Omit leaves the nullary predicates out of the catalog.
/// A nullary numeric function is a tuple over the auxiliary entity under Auxiliary and Omit, and a tuple without
/// arguments under Arity0.
enum class Nullary : u8
{
    Auxiliary,
    Arity0,
    Omit,
};

/// Which derived predicates have relations. All: every derived predicate has a state relation. None: none has one
/// (their goal, subgoal and history relations stay). Domain: the derived predicates that normalization introduced
/// (formalism::Predicate::compiled: the helpers `@domain-<k>` of quantified and disjunctive conditions) have no relation
/// at all, neither state nor goal, subgoal, history or horizon ones; every other predicate, the derived ones the domain
/// declares included, keeps every relation the other options ask for. An instance's goal never lists a helper of the
/// domain (a quantified or disjunctive goal part becomes a derived predicate of the problem, which no catalog lists);
/// a goal, subgoal or history step of a row that names a helper's atom has nothing to hold it under Domain.
enum class DerivedRelations : u8
{
    All,
    Domain,
    None,
};

/// The integer type of every index, count and offset array.
enum class IndexType : u8
{
    I32,
    I64,
};

/// The floating-point type of `numeric_values`: the value of a numeric tuple is rounded to it (to nearest, ties to even).
enum class NumericDtype : u8
{
    F32,
    F64,
};

/// Which states a horizon encoding relates. Full encodes the complete state of every node, Delta the atoms a node
/// adds to / deletes from its root, Action the root's state plus the actions that lead to the nodes.
enum class HorizonMode : u8
{
    None,  // no horizon: single states
    Full,
    Delta,
    Action,
};

/// How the root state of a horizon takes part: Include encodes it with a state slot and makes it a target candidate,
/// EncodeOnly encodes it with a state slot but not as a candidate, Exclude encodes its relations without a state slot.
enum class RootPolicy : u8
{
    Include,
    Exclude,
    EncodeOnly,
};

/// At which state nodes of a full horizon the unsatisfied goal relations list the goal literals that do not hold: the
/// root alone, which shows the whole goal once (the satisfied relations show at every node which of it holds there), or
/// every state node.
enum class UnsatisfiedAt : u8
{
    Root,
    States,
};

struct HorizonOptions
{
    HorizonMode mode = HorizonMode::None;
    /// Include without a horizon mode: any other policy needs one.
    RootPolicy root = RootPolicy::Include;
    /// Adds the relation `_parent_` (state slot, state slot) between a node and its parent. Needs a horizon mode.
    bool parent_relation = false;
    /// Adds the relation `_sibling_` (state slot, state slot) between two nodes that share a parent, as the pair in
    /// both orders. The parents of a node are the sources of the distinct parent edges into it (the edges of
    /// `_parent_`, which the root policy decides), a self-loop excluded. Needs a horizon mode.
    bool sibling_relation = false;
    /// Adds the relation `_cousin_` (state slot, state slot) between two nodes whose parents are siblings: a parent p
    /// of the one, a parent q of the other, p != q, and a node that is a parent of both p and q. Both orders. Needs a
    /// horizon mode.
    bool cousin_relation = false;
    /// Where the unsatisfied goals are listed. With Root and the root policy Exclude the relations
    /// `[+]p[g][unsat][state]` do not exist. It matters in full mode with the unsatisfied goal derivation only and is
    /// normalized to Root elsewhere.
    UnsatisfiedAt unsatisfied_at = UnsatisfiedAt::Root;

    [[nodiscard]] friend constexpr bool operator==(const HorizonOptions&, const HorizonOptions&) noexcept = default;
};

/// Options of the flat relational encoding and its horizon variants.
struct FlatOptions
{
    /// Goal relation variants per predicate and sign. By default a goal literal is a tuple of one of two relations: of
    /// the satisfied goals while it holds, else of the unsatisfied ones. nodes and targets never change them.
    GoalDerivations goal_derivations = k_default_goal_derivations;
    /// What has an entity of its own. A relation starts with the node of its item when every item of it has one, so the
    /// arities depend on the options alone. nullopt: the objects, the actions (with include_actions), and what targets
    /// name. Every graph has its objects. A goal node needs a goal relation whose literals all have nodes. In a horizon
    /// the objects and the goals can have nodes beside its states; a part of the goals is then the one at the root, the
    /// state that all of the graph shares.
    std::optional<std::vector<NodeName>> nodes = std::nullopt;
    /// The nodes a batch lists as targets, all but the objects. `goal` is every goal, in the groups its nodes have; a
    /// part is one group (`goal_unsatisfied`). In a horizon `state` names its state nodes, the targets of an empty list.
    std::vector<NodeName> targets{};
    /// Which goal relations carry the goal nodes; normalized to Every without goal and subgoal nodes.
    GoalNodeIn goal_node_in = GoalNodeIn::Every;
    /// Subgoal layers beyond the goal: relations of level 1 .. max_goal_level, named `[sg]`, `[ssg]`, `[sssg]`.
    /// At most 3.
    u32 max_goal_level = 0;
    /// Placement of literals listed at several goal levels (the goal is level 0); normalized to Every without subgoal
    /// levels.
    RepeatedLiterals repeated_literals = k_default_repeated_literals;
    /// Relations of the static predicates (the types included) in the state lane.
    bool include_static = true;
    /// Relations of the derived predicates in the state lane (see DerivedRelations).
    DerivedRelations include_derived = DerivedRelations::All;
    /// One relation `[num]f` for each numeric function f of the domain that a state gives values to (a fluent function;
    /// not total-cost), with one tuple per ground function term of the instance and its value in `numeric_values`.
    /// Without it the numeric part of the states is ignored.
    bool include_numeric = true;
    /// How the nullary predicates are encoded: over the auxiliary entity, without an argument slot, or not at all.
    Nullary nullary = Nullary::Auxiliary;
    /// Relations of the equality predicate `=`.
    bool equality = false;
    /// A predicate slot in the tuples of the predicate relations: a graph gets an entity for each predicate that has a
    /// tuple in it (and none for the others), listed in relation order.
    bool predicate_virtual_nodes = false;
    /// One relation per action schema.
    bool include_actions = true;
    /// The history lane: rows bring steps of earlier literals (FlatBatch inputs `history`), encoded in the history
    /// relations `[+]p[hist]` and `[-]p[hist]` with one entity per step. A batch then has the arrays history_offsets,
    /// history_entity and history_dt. Without it the history relations stay empty.
    bool history = false;
    /// With history, the newest this many steps of a row are encoded (at least 1; nullopt: all of them).
    std::optional<u32> history_max_steps = std::nullopt;
    /// With history, a step may also carry one action (HistoryInput::action_schema), encoded in the history relation
    /// `<a>[hist]` of its schema's action relation name `a` (`name`, or `name#arity` for a name with several arities):
    /// [history target]? + [history step] + the objects of the action's binding. A schema without parameters has the
    /// auxiliary slot, no argument slot or no relation as `nullary` gives nullary predicates. Needs history.
    bool history_actions = false;
    /// With history, the relation `_hist_next_` (history step, history step) holds each pair of consecutive encoded steps
    /// of a row, the older one first, so the order of the steps is visible in the tuples. Needs history.
    bool history_order = false;
    /// The arrays a batch stores: the relation arrays, the Simple graph, or both. Simple needs no predicate virtual
    /// nodes and stores the entity arrays; without Relations a batch has no relation arrays (and the layout and
    /// emit_counts have no meaning, so they stay at their defaults).
    Outputs outputs{Output::Relations};
    /// Simple: an object that is a constant of the domain gets a node label of its own (otherwise every object has the
    /// label of its role). Needs the Simple output and the domain's constants, the same ones in every instance
    /// (DomainSignature::constants_fault): a table without them is refused.
    bool constant_labels = false;
    Layout layout = Layout::Graph;
    IndexType index = IndexType::I32;
    /// The type of `numeric_values`; only a schema with numeric relations stores it.
    NumericDtype numeric_dtype = NumericDtype::F32;
    /// Stores `relation_counts`. Without it, the tuples of a cell are the difference of two consecutive
    /// `relation_offsets` (in layout order).
    bool emit_counts = true;
    /// Always stores the entity arrays; Auto omits them when the schema allows it
    /// (EncodingSchema::implicit_entity_arrays).
    EntityArrays entity_arrays = EntityArrays::Always;
    /// Whether the static tuples are repeated in every graph or stored once per instance (see Statics).
    Statics statics = Statics::Repeat;
    HorizonOptions horizon{};

    [[nodiscard]] friend bool operator==(const FlatOptions&, const FlatOptions&) noexcept = default;
};

/// Checks the options and returns them in normal form: nodes and targets are resolved to the names of what exists, in
/// the order object, goal, subgoal, action, history, state, so that applying it again changes nothing. Throws
/// std::invalid_argument ("mymyr: encoding: ...") for
/// - max_goal_level above 3;
/// - nodes without the objects, and names of nodes or targets that repeat or share goals;
/// - subgoal, action and history names without subgoal levels, action relations (include_actions) and history;
/// - targets without a node, and objects as targets;
/// - goal nodes and goal targets that no goal derivation has a relation for;
/// - goal_node_in = Plain with goal nodes other than one undivided group of a schema with the plain goal derivation;
/// - history_max_steps, history_actions or history_order without history, history_max_steps of 0, or history together
///   with a horizon mode;
/// - added goal derivations in a horizon mode other than delta, and kept ones in any horizon mode;
/// - state targets without a horizon mode; with one, nodes and targets other than states, objects and goals, added and
///   kept parts of the goals among them, and goal_node_in = Plain with goal nodes;
/// - the action horizon mode without action relations;
/// - a parent, sibling or cousin relation, or a root policy other than Include, without a horizon mode;
/// - no output, constant_labels without the Simple output, the Simple output with predicate virtual nodes or with
///   entity_arrays = auto, and, without the Relations output, a layout other than Graph or emit_counts = false.
[[nodiscard]] FlatOptions normalized(const FlatOptions& options);

/// Sets of goal literals by whether they hold in the encoded state and whether that is as in the previous state: bit 0
/// the still unsatisfied ones, bit 1 the newly unsatisfied, bit 2 the still satisfied, bit 3 the newly satisfied ones.
using GoalClasses = u8;
inline constexpr u32 k_num_goal_classes = 4;
inline constexpr GoalClasses k_unsatisfied_goals = 3;
inline constexpr GoalClasses k_satisfied_goals = 12;
inline constexpr GoalClasses k_all_goals = 15;

/// The literals a goal relation of the derivation lists.
[[nodiscard]] constexpr GoalClasses goal_classes(GoalDerivation derivation) noexcept
{
    switch (derivation)
    {
        case GoalDerivation::Plain: return k_all_goals;
        case GoalDerivation::Satisfied: return k_satisfied_goals;
        case GoalDerivation::Unsatisfied: return k_unsatisfied_goals;
        case GoalDerivation::AddedSatisfied: return 8;
        case GoalDerivation::AddedUnsatisfied: return 2;
        case GoalDerivation::KeptSatisfied: return 4;
        case GoalDerivation::KeptUnsatisfied: return 1;
    }
    return 0;
}

/// Whether the part depends on the previous state: an added or a kept part.
[[nodiscard]] constexpr bool compares_states(GoalDerivation derivation) noexcept
{
    return derivation >= GoalDerivation::AddedSatisfied;
}

/// The nodes and targets among the literals of the goal or of the subgoal levels.
struct GoalNodes
{
    /// The literals with a node, and those of them that are targets.
    GoalClasses nodes = 0;
    GoalClasses targets = 0;
    /// Whether the nodes have a role, and the targets a group, for each part (otherwise the one of the kind).
    bool node_parts = false;
    bool target_parts = false;
    /// Per class (bit) of `nodes` and of `targets`: the part it is listed in, Plain without parts.
    std::array<GoalDerivation, k_num_goal_classes> node_part{};
    std::array<GoalDerivation, k_num_goal_classes> target_part{};

    [[nodiscard]] friend constexpr bool operator==(const GoalNodes&, const GoalNodes&) noexcept = default;
};

/// What the normalized options make of the literals of `kind` (Goal or Subgoal).
[[nodiscard]] GoalNodes goal_nodes(const FlatOptions& options, NodeKind kind) noexcept;
/// Whether some nodes or targets of the normalized options are parts of the goals or subgoals.
[[nodiscard]] bool has_goal_parts(const FlatOptions& options) noexcept;

/// The goal literals of a goal relation of a horizon, by their truth at the root. A relation that lists the literals
/// that hold at a node below the root can have any of them.
struct HorizonGoals
{
    /// The classes that the tuples of the relation can be of.
    GoalClasses listed = 0;
    /// The classes all of whose literals the relation has.
    GoalClasses whole = 0;
};
/// Those of the relations of `derivation` in a horizon with these options; `anchored`: the relation `[state]` of the
/// nodes below an excluded root.
[[nodiscard]] HorizonGoals horizon_goals(const HorizonOptions& options, GoalDerivation derivation,
                                         bool anchored = false) noexcept;
/// Whether the normalized options have relations, nodes or targets of an added or a kept part of the goals, outside of
/// a horizon: the rows of such an encoding bring a previous state each (EncodeInput::previous).
[[nodiscard]] bool reads_previous(const FlatOptions& options) noexcept;
/// Whether the normalized options name nodes, or targets, of the kind.
[[nodiscard]] bool names_node(const FlatOptions& options, NodeKind kind) noexcept;
[[nodiscard]] bool names_target(const FlatOptions& options, NodeKind kind) noexcept;

/// Throws std::invalid_argument ("mymyr: encoding: ...") if the options store the static tuples once per instance. An
/// encoding family whose graphs need the static tuples among their own tuples calls it where it builds its schema;
/// `family` names the family in the message.
void require_repeated_statics(const FlatOptions& options, std::string_view family);

/// The text of an enumerator ("plain", "satisfied", "unsatisfied", "added_satisfied", "added_unsatisfied",
/// "kept_satisfied", "kept_unsatisfied"; "object", "goal", "subgoal", "action", "history"; "every", "plain"; "root",
/// "states"; "graph", "relation"; "auto", "always"; "repeat", "shared"; "int32", "int64";
/// "every", "lowest", "highest"; "float32", "float64"; "none", "full", "delta", "action"; "include", "exclude",
/// "encode_only"; "relations", "simple"; "auxiliary", "arity0", "omit"; "all", "domain", "none"),
/// and its inverse: nullopt for text that names no enumerator.
[[nodiscard]] std::string_view to_string(GoalDerivation value) noexcept;
[[nodiscard]] std::string_view to_string(NodeKind value) noexcept;
[[nodiscard]] std::string_view to_string(GoalNodeIn value) noexcept;
[[nodiscard]] std::string_view to_string(UnsatisfiedAt value) noexcept;
[[nodiscard]] std::string_view to_string(Layout value) noexcept;
[[nodiscard]] std::string_view to_string(EntityArrays value) noexcept;
[[nodiscard]] std::string_view to_string(Statics value) noexcept;
[[nodiscard]] std::string_view to_string(RepeatedLiterals value) noexcept;
[[nodiscard]] std::string_view to_string(IndexType value) noexcept;
[[nodiscard]] std::string_view to_string(NumericDtype value) noexcept;
[[nodiscard]] std::string_view to_string(HorizonMode value) noexcept;
[[nodiscard]] std::string_view to_string(RootPolicy value) noexcept;
[[nodiscard]] std::string_view to_string(Output value) noexcept;
[[nodiscard]] std::string_view to_string(Nullary value) noexcept;
[[nodiscard]] std::string_view to_string(DerivedRelations value) noexcept;
[[nodiscard]] std::optional<GoalDerivation> parse_goal_derivation(std::string_view text) noexcept;
[[nodiscard]] std::optional<GoalNodeIn> parse_goal_node_in(std::string_view text) noexcept;
[[nodiscard]] std::optional<UnsatisfiedAt> parse_unsatisfied_at(std::string_view text) noexcept;
[[nodiscard]] std::optional<Layout> parse_layout(std::string_view text) noexcept;
[[nodiscard]] std::optional<EntityArrays> parse_entity_arrays(std::string_view text) noexcept;
[[nodiscard]] std::optional<Statics> parse_statics(std::string_view text) noexcept;
[[nodiscard]] std::optional<RepeatedLiterals> parse_repeated_literals(std::string_view text) noexcept;
[[nodiscard]] std::optional<IndexType> parse_index_type(std::string_view text) noexcept;
[[nodiscard]] std::optional<NumericDtype> parse_numeric_dtype(std::string_view text) noexcept;
[[nodiscard]] std::optional<HorizonMode> parse_horizon_mode(std::string_view text) noexcept;
[[nodiscard]] std::optional<RootPolicy> parse_root_policy(std::string_view text) noexcept;
[[nodiscard]] std::optional<Output> parse_output(std::string_view text) noexcept;
[[nodiscard]] std::optional<Nullary> parse_nullary(std::string_view text) noexcept;
[[nodiscard]] std::optional<DerivedRelations> parse_derived_relations(std::string_view text) noexcept;
}
