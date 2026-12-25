#pragma once

// Relation definitions of the flat encoder: what an encoding's relations are made of, declared once and bound to a task
// table at encoder construction.
//
// An EncodingSpec is built from typed handles. Its sources are the facts of the encoded state and of the previous one,
// the literals of the goal and of the subgoal levels, the applicable actions and the states they lead to, inputs that a
// call passes beside the states (state words aligned with the row's task, and rows with columns: integers, objects,
// states, literals, actions and references to other rows, actions and nodes) and the conjunctions of such masks. A node
// set (EncodingSpec::entities) gives each item of its sources one entity. Relations name a source and the slots of each
// tuple: objects of the source's items and nodes of any number of sets, in any order, also the nodes that references
// name. EncodingSpec::targets lists the nodes of a set, or some of them, as targets. EncodingSpec::preset
// (options) is the definition of the built-in catalog that the options give; declarations added to it extend that
// catalog, and its node sets are among those of the definition (EncodingSpec::nodes).
//
//     EncodingSpec spec;
//     const PredicateFamily p = spec.each_domain_predicate({.static_predicates = false});
//     const auto [done, todo] = spec.goal().split(spec.state());
//     const NodeSet fact = spec.entities("fact", {spec.state().facts(p)});
//     const NodeSet goal = spec.entities("goal", {{"done", done}, {"todo", todo}});
//     const Facts want = spec.goal().facts(p, +1), met = want & spec.state().facts(p);
//     spec.relation("meets_" + p.name(), met, fact[met] + goal[met]);
//     spec.relation("wants_" + p.name(), want, goal[want] + want.objects());
//     const ActionFamily a = spec.each_normalized_action_family();
//     const BindingItems step = spec.actions().of(a);
//     const NodeSet move = spec.entities("move", {step});
//     spec.relation(a.name(), step, move[step] + step.objects());
//     spec.targets("todo", goal[todo]);
//     spec.freeze();
//
// A handle belongs to one definition: using it with another definition throws, also when the other definition has a
// node with the same index. Every declaration is checked when it is made (duplicate names, handles of another
// definition, a slot that is not about the relation's items, masks over different predicates); the domain-dependent
// checks (a predicate the domain lacks, a wrong arity or kind, masks of different slot universes) run when the
// definition is bound to a table (EncodingSchema::create, FlatEncoder::create). A view over a predicate family and the
// relations over it are declared once and expanded when the definition is bound: one relation per member of the
// family in the domain, exactly the relation a declaration of that member alone gives. Freezing seals the builder and
// normalizes the definition into a SpecProgram: a canonical, serializable form whose fingerprint covers every logical
// choice (sources, operands and their order, slots, retention, optionality) and no physical one (layout, index type,
// capacities). Two definitions with equal declarations, made in any order, have equal programs.

#include "mymyr/core/types.hpp"
#include "mymyr/encoding/options.hpp"

#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mymyr::encoding
{
enum class PredicateKind : u8;

/// The newest format of the serialized form of a definition (SpecProgram::canonical); part of the fingerprint. A text
/// has the oldest format that can say it. Format 1 names the targets of its preset in `target_sources`: one node for
/// each target, those of the goals in the plain relations alone, and a node for each action of the action relations.
/// Format 2 has `nodes`, `targets` and `goal_node_in` in its place, for every other choice of nodes, and it has the
/// conjunctions, node sets over any source, node references and targets of a definition. Both write rows without a
/// limit whose one column is the objects `objects` as `object_rows`, and rows of integers, one column of signed masks
/// and one of bindings as a `sequence`; format 2 has every other choice of columns.
inline constexpr u32 k_spec_format = 2;

/// The kinds of inputs a call passes beside the states. Each kind has a fixed array form (SpecProgram::Input).
enum class InputKind : u8
{
    StateWords,  // u64 [G, W]: fluent words of each row, numbered by the row's task like the states
    Rows,        // count i32 [G] and the arrays [G, K, ...] of its columns: the first count[g] rows of graph g, in
                 // order (the ragged and ring forms: InputArrays)
};

/// The types of the columns of a rows input, with their array forms (G graphs, K rows each):
///   I32            i32 [G, K]: one value per row;
///   SignedMasks    the literals observed at each row, masks over the slots of the graph's instance: `<column>.pos` and
///                  `<column>.neg` u64 [G, K, W] over the fluent slots, `<column>.derived_pos` and
///                  `<column>.derived_neg` u64 [G, K, D] over the derived slots, each optional (a missing mask has no
///                  set bit); the absence of a positive bit is no negative observation;
///   TaggedBinding  the action of each row: `<column>.schema` i32 [G, K], a schema id of the table or -1 for none, and
///                  `<column>.binding` i32 [G, K, B], its instance-local objects through the schema's arity and -1 past
///                  it (B at least the table's label width);
///   Objects        i32 [G, K, arity]: instance-local objects;
///   Ref            i32 [G, K]: what a row names, the index of a row of an input, the canonical successor index of an
///                  action of the call or the literal key of a node (goal_mask_atoms); -1 names nothing, in an optional
///                  column alone;
///   States         u64 [G, K, W], the fluent words of a state per row, and `<column>.derived` u64 [G, K, D], optional:
///                  the encoder evaluates the axioms of a state without them.
/// An input has at most one column of signed masks and one of tagged bindings.
enum class FieldType : u8
{
    I32,
    SignedMasks,
    TaggedBinding,
    Objects,
    Ref,
    States,
};

/// What the values of a Ref column name.
enum class RefTarget : u8
{
    Rows,     // rows of an input, by their index
    Actions,  // the actions of the call, by their canonical successor index
    Nodes,    // the literals or atoms with a node in a set, by their literal key
};

/// The operators of a normalized definition: how the items of a relation's source are extracted, each with its operands
/// in SpecProgram::Operator and its own canonical form. A further source (such as the complement of a mask within a
/// declared slot range) would be a further operator.
enum class SpecOp : u8
{
    StateFacts,    // the facts of a predicate: the set bits of the row's fluent or derived slots, or the instance's
                   // static rows; ascending slot (static row) order
    InputFacts,    // the set bits of a state-words input in a fluent predicate's slots; ascending slot order
    Difference,    // a & ~b of two masks over the same predicate and slot universe; the order of a
    Intersection,  // a & b of two such masks; the order of a
    Rows,          // the rows of an input that has the objects `objects` alone, in input order, duplicates kept
    Items,         // the retained rows of an input: the last min(count, keep_last) without the first `from`, in order
    Pairs,         // the pairs (j + left, j + right) of retained positions for increasing j, both positions retained
    ItemLiterals,  // the literals of one sign of a predicate in the signed masks of the retained rows: row order,
                   // then ascending slot; at most used x (slots of the predicate)
    ItemActions,   // the actions of one normalized action family in the tagged bindings of the retained rows: row
                   // order; at most one per row across the family
    Expression,    // the atoms of a predicate that are in each mask of a conjunction, or not in it (Operator::terms):
                   // in the order of their objects, for a term over a column of an input row by row, for one over the
                   // successor states action by action
    Actions,       // the applicable ground actions of one normalized action family, each once: by their bindings
    Distinct,      // the distinct pairs of rows that two reference columns name, ascending
    Siblings,      // the ordered pairs of different children of one parent among the pairs (parent, child) of a
                   // Distinct
    Cousins,       // the ordered pairs of different children of two siblings
    DistinctActions,  // the distinct (value of a reference column, binding) of an ItemActions, ascending
};

/// The masks that a conjunction is over (SpecOp::Expression).
enum class TermSource : u8
{
    State,     // the encoded state
    Previous,  // the state before it (EncodeInput::previous)
    Words,     // a state-words input
    Goal,      // the literals of the goal (level 0) or of a subgoal level, of the operator's sign
    Masks,     // the literals of the operator's sign in the signed masks of an input's retained rows
    States,    // a column of states: the state of each retained row, or of the row that a reference column names
    After,     // the state that each action of the call leads to
};

/// The most masks one conjunction is over.
inline constexpr u32 k_max_terms = 4;

/// Which row the node of a slot is of: the row of the item itself, an end of a pair, or the first or last retained row
/// of an input.
enum class Position : u8
{
    Item,
    Left,
    Right,
    First,
    Last,
};

/// What one slot of a relation's tuples holds.
enum class ProjectionKind : u8
{
    Object,          // object `column` of the item: a predicate argument of a fact, a column of an object row
    Arguments,       // the arguments of a fact of a predicate family's facts, resolved per member at binding: an Object
                     // slot per argument of the member, in order (none for a nullary member)
    Entity,          // the node of a set over rows that the item's position refers to
    PredicateSlots,  // the objects of a literal, resolved per predicate at binding: the predicate's virtual node (under
                     // the preset's predicate_virtual_nodes), then its arguments, or for a nullary predicate the
                     // auxiliary entity (Nullary::Auxiliary), nothing (Arity0) or no relation (Omit)
    BindingSlots,    // the objects of an action, resolved per action family at binding: those of its normalized
                     // binding, or for a family without parameters what the nullary policy gives
    Node,            // the node that the item itself has in a set
    RowObject,       // object `column` of an objects column of the item's row
    Ref,             // the node in a set that a reference column of the item's row names
    RefItem,         // the node that the item, a fact of a row, has in the row that a reference column names
};

/// The kinds of handles; a handle's symbolic key is unique among the handles of its kind in one definition. A relation
/// over a family's view (the facts of a predicate family, its literals, an action family's actions) is declared once
/// for every member of the family, with a name template: the binder expands it over the domain
/// (EncodingSchema::create) into one relation of lane Custom per member.
enum class HandleKind : u8
{
    Input,
    Field,
    View,  // a mask, some rows of an input, the actions of rows or of the call, or pairs of rows
    Collection,  // a node set
    Relation,
    Family,  // the members of a domain family: every domain predicate, every normalized action family
};

/// The domain families a declaration can range over; their members are found when the definition is bound.
enum class FamilyKind : u8
{
    Predicates,  // the domain predicates that pass a PredicateFilter, in declaration order
    Actions,     // the normalized action families: the action schemas of one name and arity (split schemas share one)
};

/// Which domain predicates a predicate family has.
struct PredicateFilter
{
    bool static_predicates = true;
    bool fluent = true;
    bool derived = true;
    bool equality = false;  // the equality predicate `=`
    bool compiled = true;   // the derived predicates that normalization introduced (DomainSignature::Predicate::compiled)
    bool types = false;     // the predicates of the top types `object` and `number`

    [[nodiscard]] friend bool operator==(const PredicateFilter&, const PredicateFilter&) noexcept = default;
};

/// One token of a relation name template: literal text, or the member's domain name, qualified name or arity.
struct NameToken
{
    enum class Kind : u8
    {
        Text,
        Name,           // the predicate's or the action schema's name
        QualifiedName,  // of an action family: its name, `name#arity` when the domain has the name with several arities
        Arity,          // the member's arity, in decimal
    };
    Kind kind = Kind::Text;
    std::string text;  // Text: the text

    [[nodiscard]] friend bool operator==(const NameToken&, const NameToken&) noexcept = default;
};

/// The keep_last of rows that are all retained.
inline constexpr u32 k_keep_all = ~u32{0};
/// The first rows that a view of rows (Rows::from) leaves out at most.
inline constexpr u32 k_max_view_start = 0xffff;

[[nodiscard]] std::string_view to_string(InputKind kind) noexcept;
[[nodiscard]] std::string_view to_string(FieldType type) noexcept;
[[nodiscard]] std::string_view to_string(RefTarget target) noexcept;
[[nodiscard]] std::string_view to_string(SpecOp op) noexcept;
[[nodiscard]] std::string_view to_string(Position position) noexcept;
[[nodiscard]] std::string_view to_string(HandleKind kind) noexcept;
[[nodiscard]] std::string_view to_string(FamilyKind kind) noexcept;

/// The normalized, immutable form of a frozen definition. Inputs, collections and relations are sorted by name;
/// operators are deduplicated and listed operands first (a post-order walk from the collections and relations in name
/// order), so equal declarations give equal programs whatever the order they were made in. Views that no relation reads
/// are dropped; every declared input stays (it is part of the call's operands).
struct SpecProgram
{
    static constexpr u32 k_none = ~u32{0};

    struct Field
    {
        std::string name;
        FieldType type = FieldType::I32;
        u32 arity = 0;                         // Objects: the objects of a row
        bool optional = false;                 // Ref: -1 names nothing
        RefTarget target = RefTarget::Rows;    // Ref
        u32 to = k_none;                       // Ref: the input or the node set whose rows or nodes the values name
        u32 from = 0;                          // Ref to rows: the first `from` retained rows are none of them
        std::optional<NodeKind> preset;        // Ref to nodes: a set of the preset instead of a declared one

        [[nodiscard]] friend bool operator==(const Field&, const Field&) = default;
    };
    struct Input
    {
        std::string name;
        InputKind kind = InputKind::StateWords;
        bool optional = false;   // a missing optional input is empty: no rows, no set bit
        u32 keep_last = 0;       // Rows: the newest rows retained (k_keep_all: every row)
        std::vector<Field> fields;  // Rows: the columns by name

        /// The objects of a row if the input is a plain list of them: every row is retained, and the one column is the
        /// objects `objects`. Such an input has an execution of its own (SpecOp::Rows); 0 for any other input.
        [[nodiscard]] u32 list_arity() const noexcept;
    };
    /// A domain family that operators range over (sorted by key).
    struct Family
    {
        FamilyKind kind = FamilyKind::Predicates;
        PredicateFilter filter;  // Predicates
        std::string key;
    };
    /// One mask of a conjunction.
    struct Term
    {
        TermSource source = TermSource::State;
        u32 index = 0;      // Words: the input; Goal: the level; Masks: the field of the operator's input; States: the
                            // field of `input`
        bool holds = true;  // the atoms are in the mask, or they are not
        u32 input = k_none;  // States: the input of the column
        u32 ref = k_none;    // States: the reference column of the operator's input whose row has the state, k_none for
                             // the state of the operator's row

        [[nodiscard]] friend auto operator<=>(const Term&, const Term&) noexcept = default;
    };
    struct Operator
    {
        SpecOp op = SpecOp::StateFacts;
        std::string predicate;                // facts and literals: the predicate's name; Actions, ItemActions: the
                                              // action schema's name (empty with a family)
        u32 arity = 0;                        // facts, literals and actions: the declared arity (0 with a family);
                                              // Rows: the objects of a row
        std::optional<PredicateKind> kind;    // StateFacts, Expression: the declared kind, if any
        u32 input = k_none;                   // InputFacts, an operator over rows, an Expression over a column: the
                                              // input
        u32 from = 0;                         // an operator over rows: the first retained rows that are left out
        u32 a = k_none, b = k_none;           // Difference, Intersection: the operand operators; Siblings, Cousins (a):
                                              // the Distinct; DistinctActions (a): the ItemActions
        u32 left = 0, right = 0;              // Pairs: the constant offsets; Distinct: the reference columns
        u32 field = k_none;                   // ItemLiterals, ItemActions, an Expression over signed masks: the field;
                                              // DistinctActions: the reference column
        u32 family = k_none;                  // the family the operator ranges over, if any: facts, literals, actions
        i32 sign = 0;                         // ItemLiterals, Expression over literals: +1 or -1; of atoms 0
        std::vector<Term> terms;              // Expression: the conjunction, sorted, each mask once
        std::string key;                      // the symbolic key of the view (handles find the operator by it)
    };
    struct CollectionField
    {
        std::string name;  // the exported name
        u32 field = 0;     // the index of the input's field
    };
    /// The names of the arrays a node set writes: `<name>_offsets`, `<name>_entity` and `<name>_<field>` per exported
    /// field, in the collection's field order. A definition's array names are unique: every consumer finds a
    /// collection's arrays by these names, never by parsing a name.
    struct CollectionArrays
    {
        std::string offsets;
        std::string entity;
        std::vector<std::string> fields;
    };
    /// A source of a node set and the entity role of its nodes.
    struct NodeSource
    {
        u32 op = 0;
        std::string role;  // empty: the set's name

        [[nodiscard]] friend auto operator<=>(const NodeSource&, const NodeSource&) = default;
    };
    /// A node set: one entity per item of its sources. The nodes of a graph are ordered by what their source is about
    /// (rows first, then the plain relation name of a literal or an atom and the action relation name), by input, by
    /// row and by objects.
    struct Collection
    {
        std::string name;
        u32 input = k_none;  // the nodes are the retained rows of this input, in order, and of nothing else (never of a
                             // plain list of objects): entity_ref is the row's index in the input, older rows included
        std::string role;    // with `input`: the entity role, empty for the set's name
        std::vector<NodeSource> sources;  // without `input`: the disjoint sources, sorted
        std::vector<CollectionField> fields;  // with `input`, by exported name
        /// The history steps of a preset: entity role history, the block of the history steps, and the outputs
        /// history_offsets, history_entity and history_dt (preset_history alone declares it).
        bool history = false;

        [[nodiscard]] CollectionArrays arrays() const;
    };
    struct Projection
    {
        ProjectionKind kind = ProjectionKind::Object;
        u32 column = 0;          // Object: the object of the item; RowObject: that of the column
        u32 collection = k_none; // Entity, Node, Ref, RefItem: the node set
        Position position = Position::Item;
        std::optional<Nullary> nullary;  // Arguments, PredicateSlots, BindingSlots: the policy of these objects alone
        std::optional<NodeKind> preset;  // a set of the preset (Goal, Subgoal, Action) instead of a declared one
        u32 input = k_none;  // RowObject, Ref, RefItem: the input of the column; Entity of a first or last row: its
                             // input
        u32 field = k_none;  // RowObject, Ref, RefItem: the column
        u32 from = 0;        // Entity of a first or last row: the retained rows left out before it

        [[nodiscard]] friend bool operator==(const Projection&, const Projection&) noexcept = default;
    };
    /// Nodes listed as targets of a group: those of the items of `sources`, or every node of the set without any.
    struct Target
    {
        std::string group;
        u32 collection = k_none;
        std::optional<NodeKind> preset;
        std::vector<u32> sources;
    };
    struct Relation
    {
        std::string name;          // with a template: its text, the tokens of the member written {name},
                                   // {qualified_name} and {arity}
        u32 producer = 0;          // the operator whose items become tuples
        u32 first_projection = 0;  // the slots: projections [first_projection, first_projection + slots)
        u32 slots = 0;
        std::vector<NameToken> name_template;  // a relation over a family: the name of each member; empty otherwise
        std::string target;  // the target group of the entity each tuple starts with (empty: none); definitions of
                             // event logs with targets have it
    };

    /// The keyword options this definition extends (only their logical fields; the physical ones are at their
    /// defaults), or none for a definition that starts from an empty catalog.
    std::optional<FlatOptions> preset;
    /// Without a preset: what the objects of a nullary literal or action are.
    Nullary nullary = Nullary::Auxiliary;
    std::vector<Input> inputs;
    std::vector<Family> families;
    std::vector<Operator> operators;
    std::vector<Collection> collections;
    std::vector<Projection> projections;
    std::vector<Relation> relations;
    std::vector<Target> targets;  // sorted by group and set
    /// Execution dependencies, separate from the output order of `relations`: relation r reads the operators
    /// operator_deps[operator_dep_offsets[r] ...) (its producer and the producer's operands, operands first) and the
    /// node sets collection_deps[collection_dep_offsets[r] ...) (ascending).
    std::vector<u32> operator_dep_offsets, operator_deps, collection_dep_offsets, collection_deps;
    /// The canonical serialized form (compact JSON with sorted keys) and the 64-bit hash of it.
    std::string canonical;
    u64 fingerprint = 0;

    /// Whether the program is a preset without declarations: binding it gives the preset's built-in schema.
    [[nodiscard]] bool is_preset() const noexcept
    {
        return preset && inputs.empty() && collections.empty() && relations.empty() && targets.empty();
    }
    /// Whether the definition reads the state before the encoded one, the goal, a subgoal level (the highest one, 0
    /// for none) or the applicable actions, beyond what its preset reads.
    [[nodiscard]] bool reads_previous() const noexcept;
    [[nodiscard]] bool reads_goal() const noexcept;
    [[nodiscard]] u32 subgoal_levels() const noexcept;
    [[nodiscard]] bool reads_actions() const noexcept;
    /// Whether the relations, node sets or targets have a form that the cells of facts, inputs and items do not cover
    /// (conjunctions, the actions of the call, nodes of literals, atoms and actions, targets of node sets).
    [[nodiscard]] bool has_node_cells() const noexcept;
    /// Whether the definition reads the states that the actions of the call lead to.
    [[nodiscard]] bool reads_after() const noexcept;
    /// Whether the definition reads rows in a form beyond lists of objects and sequences: columns of objects,
    /// references and states, views of the rows, first and last rows, distinct pairs, siblings and cousins, or the
    /// successor states.
    [[nodiscard]] bool has_links() const noexcept;
    [[nodiscard]] u32 find_input(std::string_view name) const noexcept;
    [[nodiscard]] u32 find_collection(std::string_view name) const noexcept;
    [[nodiscard]] u32 find_relation(std::string_view name) const noexcept;
    [[nodiscard]] u32 find_operator(std::string_view key) const noexcept;
    /// The column `name` of rows input `input`, or k_none.
    [[nodiscard]] u32 find_field(u32 input, std::string_view name) const noexcept;
};

/// The logical options of `options` (physical fields reset to their defaults), and the physical options it has.
[[nodiscard]] FlatOptions logical_options(const FlatOptions& options);
/// The options that only choose how a batch is stored: the layout, the index type, the numeric dtype, whether the
/// counts and entity arrays are stored, the statics' representation and the outputs. They are encoder arguments, not
/// part of a definition, whose schema takes the Relations output, repeated statics and no constant_labels alone.
struct PhysicalOptions
{
    Layout layout = Layout::Graph;
    IndexType index = IndexType::I32;
    NumericDtype numeric_dtype = NumericDtype::F32;
    bool emit_counts = true;
    EntityArrays entity_arrays = EntityArrays::Always;
    Statics statics = Statics::Repeat;
    Outputs outputs{Output::Relations};
    bool constant_labels = false;

    [[nodiscard]] friend bool operator==(const PhysicalOptions&, const PhysicalOptions&) noexcept = default;
};
[[nodiscard]] PhysicalOptions physical_options(const FlatOptions& options);
/// `logical` with the physical fields of `physical`.
[[nodiscard]] FlatOptions with_physical(FlatOptions logical, const PhysicalOptions& physical);

namespace detail
{
struct SpecState;
struct SpecNode;
}

class EncodingSpec;
class Slots;
class Facts;
class StateWords;
class Rows;
class Ends;
class RefColumn;
class NodeSet;
class NodeRef;
class StateSource;
class LiteralSource;
class ActionRows;
class PredicateFamily;
class ActionFamily;
class Bindings;
class BindingItems;
class NameTemplate;
class PredicateRef;
class RelationHandle;
class SpecHandle;
[[nodiscard]] u64 definition_fingerprint(const SpecHandle& handle);
[[nodiscard]] u32 program_index(const SpecHandle& handle);

/// What every handle has: its definition, kind and symbolic key. Handles are immutable values; copies refer to the
/// same node of the same definition.
class SpecHandle
{
public:
    [[nodiscard]] HandleKind kind() const;
    /// The kind of an input handle and the operator of a view handle; none for the other handles.
    [[nodiscard]] std::optional<InputKind> input_kind() const;
    [[nodiscard]] std::optional<SpecOp> op() const;
    /// The type of a field handle and the kind of a family handle; none for the other handles.
    [[nodiscard]] std::optional<FieldType> field_type() const;
    [[nodiscard]] std::optional<FamilyKind> family_kind() const;
    /// The symbolic key: the name of an input, collection or relation, `<input>.<field>` of a field, and an expression
    /// such as `(state.facts(on/2) - previous.facts(on/2))` of a view.
    [[nodiscard]] const std::string& key() const;
    /// The definition of the handle.
    [[nodiscard]] EncodingSpec spec() const;
    /// Whether two handles are the same declaration: the same node of one definition, or the declarations of the same
    /// kind and key of two equal definitions (EncodingSpec's operator==), such as a definition and its restored copy.
    friend bool operator==(const SpecHandle& a, const SpecHandle& b) noexcept;

protected:
    SpecHandle() = default;
    SpecHandle(std::shared_ptr<detail::SpecState> state, u32 node) : m_state(std::move(state)), m_node(node) {}

    std::shared_ptr<detail::SpecState> m_state;
    u32 m_node = 0;

    friend class EncodingSpec;
    friend class Slots;
    friend class Facts;
    friend class StateWords;
    friend class Rows;
    friend class Ends;
    friend class NodeSet;
    friend class StateSource;
    friend class LiteralSource;
    friend class ActionRows;
    friend class PredicateFamily;
    friend class ActionFamily;
    friend class Bindings;
    friend class BindingItems;
    friend class NameTemplate;
    friend class PredicateRef;
    friend class RelationHandle;
    friend struct detail::SpecState;
    friend u64 definition_fingerprint(const SpecHandle& handle);
    friend u32 program_index(const SpecHandle& handle);
};

/// A row that a node of a set over rows is of: the row of an item, an end of a pair, or the first or last row.
class RowRef : public SpecHandle
{
public:
    [[nodiscard]] Position position() const noexcept { return m_position; }

private:
    RowRef(std::shared_ptr<detail::SpecState> state, u32 node, Position position)
        : SpecHandle(std::move(state), node), m_position(position)
    {
    }
    Position m_position = Position::Item;
    friend class Rows;
    friend class Ends;
    friend class NodeSet;
    friend class Facts;
    friend class BindingItems;
    friend class EncodingSpec;
};

/// The slots of a relation's tuples, in order: `a + b` concatenates.
class Slots
{
public:
    /// No slot: the slots of a relation over the facts of a nullary predicate.
    Slots() = default;
    struct Term
    {
        ProjectionKind kind = ProjectionKind::Object;
        u32 source = 0;      // objects: the view whose objects; Entity, Node, RefItem: the declaration of the item, or
                             // of the rows whose first or last one is named; RowObject, Ref: the column's rows
        u32 column = 0;      // Object, RowObject: the object of the item or the column
        u32 collection = 0;  // Entity, Node, Ref, RefItem: the node set's declaration
        Position position = Position::Item;
        std::optional<Nullary> nullary;  // objects_as
        u32 field = SpecProgram::k_none;  // RowObject, Ref, RefItem: the column's declaration
    };
    [[nodiscard]] Slots operator+(const Slots& other) const;
    [[nodiscard]] const std::vector<Term>& terms() const noexcept { return m_terms; }
    [[nodiscard]] usize size() const noexcept { return m_terms.size(); }

protected:
    Slots(std::shared_ptr<detail::SpecState> state, std::vector<Term> terms)
        : m_state(std::move(state)), m_terms(std::move(terms))
    {
    }
    std::shared_ptr<detail::SpecState> m_state;
    std::vector<Term> m_terms;
    friend class EncodingSpec;
    friend class Facts;
    friend class BindingItems;
    friend class Rows;
    friend class NodeSet;
};

/// The nodes that items have in a set, `set[items]`: one slot of a relation over those items, and the nodes of a target
/// group (EncodingSpec::targets), whose items may also be those of a literal source.
class NodeRef : public Slots
{
private:
    NodeRef(std::shared_ptr<detail::SpecState> state, std::vector<Term> terms, u32 set, std::vector<u32> items)
        : Slots(std::move(state), std::move(terms)), m_set(set), m_items(std::move(items))
    {
    }
    u32 m_set = 0;
    std::vector<u32> m_items;  // the declarations of the items
    friend class NodeSet;
    friend class EncodingSpec;
};

/// The predicate the facts of a view are of: one predicate by name and arity (`{"on", 2}`), or every member of a
/// predicate family (EncodingSpec::each_domain_predicate), whose facts are one view declared once and bound per member.
class PredicateRef
{
public:
    PredicateRef(std::string_view name, u32 arity);
    PredicateRef(const PredicateFamily& family);  // NOLINT(google-explicit-constructor): a family stands for its members
    /// Whether the reference is a predicate family.
    [[nodiscard]] bool is_family() const noexcept { return m_state != nullptr; }
    /// The predicate's name and arity (empty and 0 for a family).
    [[nodiscard]] const std::string& name() const noexcept { return m_name; }
    [[nodiscard]] u32 arity() const noexcept { return m_arity; }

private:
    std::string m_name;
    u32 m_arity = 0;
    std::shared_ptr<detail::SpecState> m_state;  // a family: its definition and node
    u32 m_family = 0;
    friend class EncodingSpec;
    friend class StateWords;
    friend class StateSource;
    friend class LiteralSource;
};

/// The atoms or literals of a predicate, or of each member of a predicate family: those of a state or the literals of a
/// goal level or of an input's signed masks, and the conjunctions of at most k_max_terms such masks.
class Facts : public SpecHandle
{
public:
    /// The predicate's name and arity; empty and 0 for the facts of a family.
    [[nodiscard]] const std::string& predicate() const;
    [[nodiscard]] u32 arity() const;
    /// The predicate family whose members' facts these are, if any.
    [[nodiscard]] std::optional<PredicateFamily> family() const;
    /// +1 or -1 for literals, 0 for atoms.
    [[nodiscard]] i32 sign() const;
    /// The row that the facts of an input's column are of, for a node set over the rows (`step[facts.item()]`).
    [[nodiscard]] RowRef item() const;
    /// The predicate's arguments of each fact, one slot per argument; for a family's facts the arguments of each
    /// member, resolved when the definition is bound. The objects of a nullary literal follow the definition's nullary
    /// policy, those of a nullary atom are none. Beside a preset with predicate virtual nodes the objects of a literal
    /// start with the node of its predicate.
    [[nodiscard]] Slots objects() const;
    /// The same with a nullary policy of these slots alone.
    [[nodiscard]] Slots objects_as(Nullary nullary) const;
    /// The facts that both have. They are of the same predicate or the same predicate family (member by member), of one
    /// sign and of the items of one input.
    [[nodiscard]] Facts operator&(const Facts& other) const;
    /// The facts of this source that `other` does not have. `other` adds one mask at most: the difference is then a
    /// conjunction with that mask negated.
    [[nodiscard]] Facts operator-(const Facts& other) const;
    /// The facts whose literal holds in the state, or does not: for a literal of sign -1 its atom is not in the state,
    /// or is. An atom counts as its positive literal.
    [[nodiscard]] Facts true_in(const StateSource& state) const;
    [[nodiscard]] Facts false_in(const StateSource& state) const;

private:
    using SpecHandle::SpecHandle;
    [[nodiscard]] Facts combine(const Facts& other, SpecOp op) const;
    friend class EncodingSpec;
    friend class StateWords;
    friend class StateSource;
    friend class LiteralSource;
    friend class NodeSet;
};

/// A state whose atoms facts are taken from: the encoded one (EncodingSpec::state), the one before it
/// (EncodingSpec::previous), a state-words input, one per row (Rows::states) or per action (ActionRows::after).
class StateSource
{
public:
    StateSource(const StateWords& words);  // NOLINT(google-explicit-constructor): state words are a state
    /// The facts of a predicate, or of each member of a predicate family; `kind`, if given, must be the predicate's
    /// kind in the domain (a family's members have the kinds its filter selects, and take no `kind`).
    [[nodiscard]] Facts facts(const PredicateRef& predicate, std::optional<PredicateKind> kind = std::nullopt) const;
    /// For a column of states: the state of the row that `ref` names, one per row of the reference column's input. The
    /// state of a row that is not there (-1, a row outside the view or the retained ones) has no fluent and no derived
    /// atom; the static atoms are those of every state.
    [[nodiscard]] StateSource operator[](const RefColumn& ref) const;
    /// For a column of states: the states of these rows alone, a view of the column's input.
    [[nodiscard]] StateSource operator[](const Rows& rows) const;

private:
    StateSource(std::shared_ptr<detail::SpecState> state, TermSource source, u32 of)
        : m_state(std::move(state)), m_source(source), m_input(of)
    {
    }
    std::shared_ptr<detail::SpecState> m_state;
    TermSource m_source = TermSource::State;
    u32 m_input = 0;  // Words: the input; States: the column
    u32 m_ref = SpecProgram::k_none;  // States: the reference column whose rows have the states
    u32 m_from = 0;   // the retained rows of the column's or the reference's input that are left out
    friend class Rows;
    friend class ActionRows;
    friend class EncodingSpec;
    friend class Facts;
    friend class LiteralSource;
};

/// The literals of the goal (EncodingSpec::goal), of a subgoal level or of a column of signed masks
/// (Rows::signed_masks), all of them or those that hold or do not hold in some states.
class LiteralSource
{
public:
    /// The literals of sign `sign` (+1 or -1) of a predicate, or of each member of a predicate family.
    [[nodiscard]] Facts facts(const PredicateRef& predicate, i32 sign) const;
    /// The literals of both signs of every predicate that has goal relations.
    [[nodiscard]] std::vector<Facts> literals() const;
    [[nodiscard]] LiteralSource true_in(const StateSource& state) const;
    [[nodiscard]] LiteralSource false_in(const StateSource& state) const;
    /// The literals that hold in the state, and those that do not.
    [[nodiscard]] std::pair<LiteralSource, LiteralSource> split(const StateSource& state) const;

private:
    LiteralSource(std::shared_ptr<detail::SpecState> state, u32 level) : m_state(std::move(state)), m_level(level) {}
    std::shared_ptr<detail::SpecState> m_state;
    u32 m_level = 0;
    u32 m_field = SpecProgram::k_none;  // signed masks: the column's declaration
    u32 m_from = 0;                     // signed masks: the retained rows left out
    std::vector<std::pair<StateSource, bool>> m_states;
    friend class EncodingSpec;
    friend class NodeSet;
    friend class Rows;
};

/// An input of state words: u64 [G, W], fluent words numbered by the row's task.
class StateWords : public SpecHandle
{
public:
    /// The facts of a fluent predicate in these words, or of each member of a family of fluent predicates (a family
    /// without static and derived predicates).
    [[nodiscard]] Facts facts(const PredicateRef& predicate) const;

private:
    using SpecHandle::SpecHandle;
    friend class EncodingSpec;
};

/// An int32 column of an input's rows: i32 [G, K].
class Field : public SpecHandle
{
private:
    using SpecHandle::SpecHandle;
    friend class Rows;
    friend class EncodingSpec;
};

/// A column of an input's rows whose values name rows, actions of the call or nodes: i32 [G, K]. `set[ref]` is the node
/// that a row's value names; a tuple whose value names none (-1, a row outside the view or the retained ones, an atom
/// that does not hold, a literal without a node in the set) does not exist.
class RefColumn : public SpecHandle
{
private:
    RefColumn(std::shared_ptr<detail::SpecState> state, u32 node, u32 from)
        : SpecHandle(std::move(state), node), m_from(from)
    {
    }
    u32 m_from = 0;  // the rows it was taken from leave the first retained ones out
    friend class Rows;
    friend class StateSource;
    friend class NodeSet;
    friend class BindingItems;
    friend class EncodingSpec;
};

/// Pairs of rows of an input: Rows::pairs, Rows::distinct and their kin.
class Ends : public SpecHandle
{
public:
    [[nodiscard]] RowRef left() const;
    [[nodiscard]] RowRef right() const;
    /// Of distinct pairs (parent, child): the ordered pairs of different children of one parent, ascending.
    [[nodiscard]] Ends siblings() const;
    /// The ordered pairs of different children of two siblings, ascending.
    [[nodiscard]] Ends cousins() const;

private:
    using SpecHandle::SpecHandle;
    [[nodiscard]] Ends kin(SpecOp op) const;
    friend class Rows;
    friend class EncodingSpec;
};

/// An input of rows with columns: the first count[g] rows of graph g (InputArrays has the ragged and the ring form),
/// of which the newest `keep_last` are retained; or a view of them without the first `from` retained ones. Declaring a
/// column again with the same type returns it. A column's name is an identifier other than the names of an input's
/// other arrays (`count`, `offsets`, `entity`, `head`, `first`); `objects` is an objects column.
class Rows : public SpecHandle
{
public:
    [[nodiscard]] u32 keep_last() const;
    /// An int32 column.
    [[nodiscard]] Field field(std::string_view name) const;
    /// A column of `arity` objects: its objects as slots of a relation over the rows or over facts or actions of them.
    [[nodiscard]] Slots objects(std::string_view name, u32 arity = 1) const;
    /// A column that names rows of `to`, an input or a view of one; a view's value is still the row's index in the
    /// input. With `optional` the value -1 names nothing.
    [[nodiscard]] RefColumn ref(std::string_view name, const Rows& to, bool optional = false) const;
    /// A column that names actions of the call, by their canonical successor index.
    [[nodiscard]] RefColumn ref(std::string_view name, const ActionRows& to, bool optional = false) const;
    /// A column that names nodes of `to`, a set of goal or subgoal literals or of atoms of a graph, by their literal
    /// keys.
    [[nodiscard]] RefColumn ref(std::string_view name, const NodeSet& to, bool optional = false) const;
    /// A column of states.
    [[nodiscard]] StateSource states(std::string_view name) const;
    /// The column of signed masks: literals observed at each row.
    [[nodiscard]] LiteralSource signed_masks(std::string_view name) const;
    /// The column of tagged action bindings.
    [[nodiscard]] Bindings bindings(std::string_view name) const;
    /// The rows without the first `first` retained ones.
    [[nodiscard]] Rows from(u32 first) const;
    /// The first and the last of these rows; a graph without rows has none.
    [[nodiscard]] RowRef first() const;
    [[nodiscard]] RowRef last() const;
    /// The pairs of retained positions (j + left, j + right) for increasing j: exactly max(used - max(left, right), 0)
    /// of them for `used` retained rows. Equal offsets pair each position with itself.
    [[nodiscard]] Ends pairs(u32 left, u32 right) const;
    /// The distinct pairs of rows that two reference columns name, ascending; a row of which one names nothing is left
    /// out.
    [[nodiscard]] Ends distinct(const RefColumn& left, const RefColumn& right) const;
    /// The row itself, for a relation over the rows.
    [[nodiscard]] RowRef item() const;

private:
    using SpecHandle::SpecHandle;
    /// The column `field` of these rows, added or found.
    [[nodiscard]] u32 column(std::string_view name, const detail::SpecNode& field) const;
    friend class StateSource;
    friend class EncodingSpec;
};

/// A relation name: literal text and the tokens of a family member (PredicateFamily::name, ActionFamily::
/// qualified_name, ...), concatenated with `+`. A name without tokens is a plain relation name.
class NameTemplate
{
public:
    NameTemplate() = default;
    NameTemplate(std::string_view text);  // NOLINT(google-explicit-constructor): text is a plain name
    NameTemplate(const char* text) : NameTemplate(std::string_view(text)) {}  // NOLINT(google-explicit-constructor)
    NameTemplate(const std::string& text) : NameTemplate(std::string_view(text)) {}  // NOLINT(google-explicit-constructor)
    [[nodiscard]] NameTemplate operator+(const NameTemplate& other) const;
    [[nodiscard]] friend NameTemplate operator+(std::string_view text, const NameTemplate& name)
    {
        return NameTemplate(text) + name;
    }
    [[nodiscard]] const std::vector<NameToken>& tokens() const noexcept { return m_tokens; }
    /// Whether the template has a token of a member (a name, qualified name or arity).
    [[nodiscard]] bool parameterized() const noexcept;
    /// The text, the tokens written {name}, {qualified_name} and {arity}.
    [[nodiscard]] std::string text() const;

private:
    NameTemplate(std::shared_ptr<detail::SpecState> state, u32 family, NameToken::Kind kind);
    std::shared_ptr<detail::SpecState> m_state;
    u32 m_family = SpecProgram::k_none;
    std::vector<NameToken> m_tokens;
    friend class PredicateFamily;
    friend class ActionFamily;
    friend class EncodingSpec;
};

/// Every domain predicate that passes a filter, as one handle: the views and relations made with it are declared once
/// and bound for each member.
class PredicateFamily : public SpecHandle
{
public:
    [[nodiscard]] NameTemplate name() const;
    [[nodiscard]] NameTemplate arity() const;
    [[nodiscard]] const PredicateFilter& filter() const;

private:
    using SpecHandle::SpecHandle;
    friend class EncodingSpec;
};

/// Every normalized action family of the domain (the action schemas of one name and arity), as one handle.
class ActionFamily : public SpecHandle
{
public:
    [[nodiscard]] NameTemplate name() const;
    /// The family's action relation name: the schema name, `name#arity` when the domain has it with several arities.
    [[nodiscard]] NameTemplate qualified_name() const;
    [[nodiscard]] NameTemplate arity() const;

private:
    using SpecHandle::SpecHandle;
    friend class EncodingSpec;
};

/// The actions of one normalized action family, or of each family: the applicable ones (EncodingSpec::actions), each
/// ground action once, or those of the rows of an input's tagged bindings.
class BindingItems : public SpecHandle
{
public:
    /// The row of an action of an input's rows, for a node set over the rows.
    [[nodiscard]] RowRef item() const;
    /// The objects of an action's binding; those of an action without parameters follow the definition's nullary
    /// policy.
    [[nodiscard]] Slots objects() const;
    /// The same with a nullary policy of these slots alone.
    [[nodiscard]] Slots objects_as(Nullary nullary) const;
    /// Of the actions of an input's rows: the distinct pairs of a value of the reference column `ref` and an action,
    /// ascending; a row whose reference names nothing is left out. The slots of a relation over them are the action's
    /// objects and `set[ref]`.
    [[nodiscard]] BindingItems distinct(const RefColumn& ref) const;

private:
    using SpecHandle::SpecHandle;
    friend class Bindings;
    friend class ActionRows;
    friend class EncodingSpec;
};

/// The ground actions that apply in the encoded state: the successors that a call with actions passes.
class ActionRows
{
public:
    /// The actions of each member of `actions`.
    [[nodiscard]] BindingItems of(const ActionFamily& actions) const;
    /// The actions of the schemas named `action` with `arity` normalized parameters.
    [[nodiscard]] BindingItems of(std::string_view action, u32 arity) const;
    /// The state that each action leads to: facts of it are per distinct ground action. A call then passes the
    /// expansion with its successor states.
    [[nodiscard]] StateSource after() const;

private:
    explicit ActionRows(std::shared_ptr<detail::SpecState> state) : m_state(std::move(state)) {}
    std::shared_ptr<detail::SpecState> m_state;
    friend class Rows;
    friend class EncodingSpec;
};

/// The tagged action bindings of an input's rows (FieldType::TaggedBinding).
class Bindings : public SpecHandle
{
public:
    /// The actions of each member of `actions`.
    [[nodiscard]] BindingItems of(const ActionFamily& actions) const;
    /// The actions of the schemas named `action` with `arity` normalized parameters.
    [[nodiscard]] BindingItems of(std::string_view action, u32 arity) const;

private:
    Bindings(std::shared_ptr<detail::SpecState> state, u32 node, u32 from)
        : SpecHandle(std::move(state), node), m_from(from)
    {
    }
    [[nodiscard]] BindingItems items(detail::SpecNode node, const std::string& actions) const;
    u32 m_from = 0;
    friend class Rows;
    friend class EncodingSpec;
};

/// A source of a node set with the entity role of its nodes: facts, literals, actions or the rows of an input, or
/// several of them. An empty role is the name of the set.
struct NodeSource
{
    NodeSource(std::string role, const LiteralSource& source);
    NodeSource(std::string role, std::vector<SpecHandle> sources) : role(std::move(role)), sources(std::move(sources)) {}
    NodeSource(std::string role, const SpecHandle& source) : role(std::move(role)), sources{source} {}
    NodeSource(const SpecHandle& source) : sources{source} {}               // NOLINT(google-explicit-constructor)
    NodeSource(const LiteralSource& source) : NodeSource(std::string(), source) {}  // NOLINT(google-explicit-constructor)

    std::string role;
    std::vector<SpecHandle> sources;
};

/// A set of nodes: one entity per item of its sources (EncodingSpec::entities), or a set of the preset
/// (EncodingSpec::nodes).
class NodeSet : public SpecHandle
{
public:
    /// The node of the item `item` of a relation's source: facts or actions that lie in the set, or the rows the set is
    /// over, also for facts and actions of those rows. A set over every action of those rows, or of the call for facts
    /// of ActionRows::after, names the action of the item's row.
    [[nodiscard]] NodeRef operator[](const SpecHandle& item) const;
    /// The node that a reference column of the relation's rows names.
    [[nodiscard]] NodeRef operator[](const RefColumn& ref) const;
    /// The node that the item `item`, facts per row, has in the row that `ref` names, in a set over facts of those
    /// rows: `held[parent, stays]` is the same atom at the parent.
    [[nodiscard]] NodeRef at(const RefColumn& ref, const Facts& item) const;
    /// The nodes of these literals, for a target group.
    [[nodiscard]] NodeRef operator[](const LiteralSource& literals) const;
    /// The node of the row that `row` refers to.
    [[nodiscard]] NodeRef operator[](const RowRef& row) const;

private:
    using SpecHandle::SpecHandle;
    friend class EncodingSpec;
};

/// A relation of the definition. A bound schema maps it to its relation id (EncodingSchema::find); a relation over a
/// family is one relation per member (EncodingSchema::find(name) by the member's name).
class RelationHandle : public SpecHandle
{
private:
    using SpecHandle::SpecHandle;
    friend class EncodingSpec;
};

struct EventNames;
struct EventRelations;

/// A search tree as inputs of rows (EncodingSpec::tree): `nodes` has a row per node with its state, node 0 the root;
/// `edges` a row per edge with its ends and its action.
struct Tree
{
    Rows nodes, edges;
    StateSource state;
    RefColumn src, dst;
    Bindings actions;
};

/// A relation definition under construction, then frozen. Copies share one definition.
class EncodingSpec
{
public:
    /// A definition that starts from an empty catalog. `nullary` is what the objects of a nullary literal or action
    /// are: the auxiliary entity, nothing (Arity0), or no relation (Omit).
    explicit EncodingSpec(Nullary nullary = Nullary::Auxiliary);
    /// The definition of the built-in catalog of `options`: binding it unchanged gives the schema
    /// EncodingSchema::create gives for the options (same relations, ids and fingerprint). With a horizon mode it is a
    /// definition over the rows of a tree, the input `tree` (EncodingSpec::tree): its relations have the names and the
    /// tuples of the horizon encoder's, over the node sets `tree` (the states), `goal` and `subgoal`. Throws
    /// std::invalid_argument for invalid options, a horizon with predicate virtual nodes or with subgoal levels whose
    /// repeated literals are placed at one of them, and physical options that differ from their defaults (they are the
    /// encoder's: see PhysicalOptions).
    [[nodiscard]] static EncodingSpec preset(const FlatOptions& options);
    /// The definition that `canonical` (SpecProgram::canonical) serializes, frozen. Throws std::invalid_argument for a
    /// malformed text, a format it does not know and a definition that the builder would refuse (including cyclic or
    /// dangling references); a stored definition alone may have several sets over one sequence.
    [[nodiscard]] static EncodingSpec from_canonical(std::string_view canonical);

    // The states, the literals and the actions of a call.
    [[nodiscard]] StateSource state() const;
    /// The state before the encoded one: every call then passes `previous`, at the first state of an episode the states
    /// themselves.
    [[nodiscard]] StateSource previous() const;
    /// The literals of the goal, of the row's instance or of the call's row goals.
    [[nodiscard]] LiteralSource goal() const;
    /// The literals of subgoal level `level` (1 to 3), at most the preset's max_goal_level.
    [[nodiscard]] LiteralSource subgoal(u32 level) const;
    [[nodiscard]] ActionRows actions() const;
    /// The facts of the predicate `predicate` in the row's state (static facts: the instance's), or of each member of a
    /// predicate family; `kind`, if given, must be the predicate's kind in the domain (a family's members have the
    /// kinds its filter selects, and take no `kind`).
    [[nodiscard]] Facts facts(const PredicateRef& predicate, std::optional<PredicateKind> kind = std::nullopt);

    // Inputs. Names are identifiers, unique among the inputs, other than "state" and the names of the core operands of
    // an encode call (encoding::is_core_operand); an optional input may be missing from a call. A name can have parts
    // joined by dots, whose first ones name a group of inputs (`tree.nodes`): no input has the name of a group.
    [[nodiscard]] StateWords state_words(std::string_view name, bool optional = false);
    /// `keep_last` at least 1.
    [[nodiscard]] Rows rows(std::string_view name, u32 keep_last = k_keep_all, bool optional = false);
    /// The rows `<name>.nodes` and `<name>.edges` of a tree. Without `root` the root is no item: `nodes` is the view
    /// without it, and a reference to it names nothing. Declaring a tree again, or that of a horizon's preset, returns
    /// it.
    [[nodiscard]] Tree tree(std::string_view name = "tree", bool root = true);

    /// A node set with one entity per item of `each`: facts and literals (their conjunctions included), actions, or the
    /// rows of an input, each source with the entity role of its nodes. An item has one node: the sources of all sets
    /// are disjoint. `entity_ref` is the row or, for facts of a graph, the literal key (goal_mask_atoms) of the literal
    /// or atom and for the actions of the call the canonical successor index. A set over the rows of one input exports
    /// the int32 columns `fields` (exported name, column) of its rows.
    NodeSet entities(std::string_view name, const std::vector<NodeSource>& each,
                     const std::vector<std::pair<std::string, Field>>& fields = {});
    /// A relation with one tuple per item of `each` (facts or literals, the actions of the call or of an input, the
    /// rows of an input, or pairs of rows), whose slots are `slots`: objects of the items and of their rows, and nodes
    /// of any node sets: those of the items and those that reference columns of their rows name. Over a family's view
    /// (the facts of a predicate family, the actions of each family) the name is a template with a token of the family:
    /// one relation per member, named by the template, which is the relation the member's own view would give. A member
    /// that no item can have (an atom of a static predicate that holds in one state and not in another) has no
    /// relation.
    RelationHandle relation(const NameTemplate& name, const SpecHandle& each, const Slots& slots);
    /// Lists every node of `nodes`, or those of the items of `nodes` (`set[items]`), as targets of the group `group`. A
    /// node is listed at most once. The targets of a graph are in the order of its entities.
    void targets(std::string_view group, const NodeSet& nodes);
    void targets(std::string_view group, const NodeRef& nodes);

    // Domain families.
    /// Every domain predicate that passes `filter`, in declaration order.
    [[nodiscard]] PredicateFamily each_domain_predicate(const PredicateFilter& filter = {});
    /// Every normalized action family of the domain.
    [[nodiscard]] ActionFamily each_normalized_action_family();

    /// The definition of a preset's history relations, frozen, which a binder executes in place of the built-in
    /// history cells when the preset's history runs as declarations: the rows `history` (keep_last the
    /// history_max_steps, or every step) with the columns `dt`, `observed` (SignedMasks) and, with history_actions,
    /// `taken` (TaggedBinding); the node set `history` of its steps (the built-in history steps and arrays); the
    /// relations of event_relations with EventNames::history() (targets if the preset's `targets` name "history"); and
    /// with history_order `_hist_next_` over the pairs (0, 1). Throws std::invalid_argument for options without
    /// history.
    [[nodiscard]] static EncodingSpec preset_history(const FlatOptions& options);

    /// Seals the definition and normalizes it (SpecProgram); declaring afterwards throws std::invalid_argument.
    /// Idempotent.
    void freeze();
    [[nodiscard]] bool frozen() const noexcept;
    /// The normalized program (freezes the definition first).
    [[nodiscard]] const std::shared_ptr<const SpecProgram>& program() const;
    /// SpecProgram::fingerprint (freezes the definition first).
    [[nodiscard]] u64 fingerprint() const { return program()->fingerprint; }

    /// The handles of the definition by name and kind (a restored definition reacquires its handles this way); throw
    /// std::invalid_argument for a name the definition does not have.
    [[nodiscard]] RelationHandle relation(std::string_view name) const;
    /// A declared node set, or a set of the preset: "goal" (the nodes of goal literals, all of them or the parts its
    /// `nodes` names), "subgoal" and "action".
    [[nodiscard]] NodeSet nodes(std::string_view name) const;
    /// The names of the node sets, the preset's first.
    [[nodiscard]] std::vector<std::string> node_names() const;
    [[nodiscard]] SpecHandle input(std::string_view name) const;
    /// The handle of kind `kind` with symbolic key `key` (SpecHandle::key).
    [[nodiscard]] SpecHandle handle(HandleKind kind, std::string_view key) const;
    /// `handle`, a handle of this definition, as its typed class H: Facts (atoms or literals), StateWords or Rows (an
    /// input of that kind, a view of rows), Field, RefColumn or Bindings (a column of that type), Ends, BindingItems,
    /// PredicateFamily, ActionFamily, NodeSet or RelationHandle. Throws std::invalid_argument for a
    /// handle of another definition or class.
    template<class H>
    [[nodiscard]] H typed(const SpecHandle& handle) const;

    /// Whether two specs are equal definitions: the same definition, or two frozen ones with the same canonical form
    /// (and so the same fingerprint), such as a definition and its copy restored from its canonical form. A definition
    /// that is not frozen equals only itself; comparing freezes nothing.
    friend bool operator==(const EncodingSpec& a, const EncodingSpec& b) noexcept;

private:
    explicit EncodingSpec(std::shared_ptr<detail::SpecState> state) : m_state(std::move(state)) {}
    /// The preset of the normalized options of a horizon.
    [[nodiscard]] static EncodingSpec tree_preset(const FlatOptions& options);
    /// Gives every tuple of a relation over an event log a target entity of its own in front.
    void tuple_targets(const RelationHandle& relation, std::string_view group);
    std::shared_ptr<detail::SpecState> m_state;
    friend class SpecHandle;
    friend class LiteralSource;
    friend EventRelations event_relations(EncodingSpec& spec, const NodeSet& step, const LiteralSource& observed,
                                          const std::optional<Bindings>& taken, const EventNames& names, bool targets,
                                          const PredicateFilter& predicates, std::string_view event);
};

/// The names an event log's relations get from event_relations: per sign the name template of a predicate's literals,
/// the name template of an action family's actions, and the target group of their per-tuple targets.
struct EventNames
{
    std::function<NameTemplate(const PredicateFamily&, i32 sign)> literal;
    std::function<NameTemplate(const ActionFamily&)> action;
    std::string group;
    /// The names of the history relations: `[+]p[hist]` and `[-]p[hist]`, `name[hist]` (`name#arity[hist]` for a name
    /// of several arities), the target group `history`.
    [[nodiscard]] static EventNames history();
};

/// The relations event_relations declares.
struct EventRelations
{
    RelationHandle positive, negative;    // the literals of each sign, one relation per predicate
    std::optional<RelationHandle> action;  // the actions, one relation per action family (with `taken` only)
    std::optional<NodeSet> nodes;          // the node set of the literals and actions (with `event` only)
};

/// The relations of an event log, the one recipe of a rollout's history and of a caller's events: for every predicate
/// of `predicates` and each sign the literals that `observed` holds at a retained row, `(step, objects...)`; with
/// `taken` for every normalized action family the action of a row, `(step, objects...)`; `step` the node set over the
/// rows. With `targets` each tuple starts with an entity of its own, a target of the group
/// `names.group`, whose entity_ref is the tuple's graph-major ordinal: the group `history` is the built-in one, another
/// identifier a group of the definition, whose targets follow the node sets with the role `<group>_target`. The names
/// come from `names`. With `event` the literals and the actions are the items of a node set of that name instead, whose
/// node comes in front of each tuple.
EventRelations event_relations(EncodingSpec& spec, const NodeSet& step, const LiteralSource& observed,
                               const std::optional<Bindings>& taken, const EventNames& names, bool targets,
                               const PredicateFilter& predicates = {}, std::string_view event = {});

/// The identity of the definition a handle belongs to, once frozen: its fingerprint (0 before freezing). A bound
/// schema accepts the handles of definitions with its fingerprint.
[[nodiscard]] u64 definition_fingerprint(const SpecHandle& handle);
/// The handle's node in the normalized program of its definition: the input, operator, node set or relation index
/// (SpecProgram::k_none for a view no relation reads, and before freezing).
[[nodiscard]] u32 program_index(const SpecHandle& handle);
}
