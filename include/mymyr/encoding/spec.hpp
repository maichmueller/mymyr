#pragma once

// Relation definitions of the flat encoder: what an encoding's relations are made of, declared once and bound to a task
// table at encoder construction.
//
// An EncodingSpec is built from typed handles. Its sources are the facts of the encoded state, inputs that a call passes
// beside the states (state words aligned with the row's task, bounded lists of object rows, sequences of steps with
// int32 fields) and the views over them (aligned mask differences and intersections, the retained items of a sequence
// and pairs of its positions). Relations name a source and the slots of each tuple: objects of the source's items and
// entities of declared collections. EncodingSpec::preset(options) is the definition of the built-in catalog that the
// options give; declarations added to it extend that catalog.
//
//     EncodingSpec spec;
//     const StateWords previous = spec.state_words("previous");
//     const Facts on = spec.facts({"on", 2});
//     const Facts added = on - previous.facts({"on", 2});
//     spec.relation("added_on", added, added.objects());
//     const PredicateFamily fluent = spec.each_domain_predicate({.static_predicates = false, .derived = false});
//     const Facts newly = spec.facts(fluent) - previous.facts(fluent);  // for every fluent predicate of the domain
//     spec.relation("added_" + fluent.name(), newly, newly.objects());
//     const Sequence trace = spec.sequence("trace", 4);
//     const Collection step = spec.entities("step", trace, trace.source_index(), {{"dt", trace.field("dt")}});
//     const Pairs next = trace.pairs(0, 1);
//     spec.relation("next_step", next, step[next.left()] + step[next.right()]);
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
/// Format 2 has `nodes`, `targets` and `goal_node_in` in its place, for every other choice of nodes.
inline constexpr u32 k_spec_format = 2;

/// The kinds of inputs a call passes beside the states. Each kind has a fixed array form (SpecProgram::Input).
enum class InputKind : u8
{
    StateWords,  // u64 [G, W]: fluent words of each row, numbered by the row's task like the states
    ObjectRows,  // count i32 [G] and objects i32 [G, K, arity]: the first count[g] rows of graph g, in order
    Sequence,    // count i32 [G] and one array [G, H] per field: the first count[g] items of graph g, oldest first
};

/// The types of the fields of a sequence's items, with their array forms (G rows, H items each):
///   I32            i32 [G, H]: one value per item;
///   SignedMasks    the literals observed at each item, masks over the slots of the row's instance: `<field>.pos` and
///                  `<field>.neg` u64 [G, H, W] over the fluent slots, `<field>.derived_pos` and `<field>.derived_neg`
///                  u64 [G, H, D] over the derived slots, each optional (a missing mask has no set bit); the absence
///                  of a positive bit is no negative observation;
///   TaggedBinding  the action at each item: `<field>.schema` i32 [G, H], a schema id of the table or -1 for none, and
///                  `<field>.binding` i32 [G, H, B], its instance-local objects through the schema's arity and -1 past
///                  it (B at least the table's label width).
/// A sequence has at most one field of each of the two kinds.
enum class FieldType : u8
{
    I32,
    SignedMasks,
    TaggedBinding,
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
    Rows,          // the first count[g] rows of an object-rows input, in input order, duplicates kept
    Items,         // the retained items of a sequence: the last min(count, keep_last), oldest first
    Pairs,         // the pairs (j + left, j + right) of retained positions for increasing j, both positions retained
    ItemLiterals,  // the literals of one sign of a predicate in the signed masks of the retained items: item order,
                   // then ascending slot; at most used x (slots of the predicate)
    ItemActions,   // the actions of one normalized action family in the tagged bindings of the retained items: item
                   // order; at most one per item across the family
};

/// Which item of a source's tuple an entity slot refers to: the item itself (Items) or a side of a pair (Pairs).
enum class Position : u8
{
    Item,
    Left,
    Right,
};

/// What one slot of a relation's tuples holds. A target slot that a relation prepends to its tuples (an entity of a
/// target group, one per tuple) is a further kind, with its group's code allocated like the collections' roles.
enum class ProjectionKind : u8
{
    Object,          // object `column` of the item: a predicate argument of a fact, a column of an object row
    Arguments,       // the arguments of a fact of a predicate family's facts, resolved per member at binding: an Object
                     // slot per argument of the member, in order (none for a nullary member)
    Entity,          // the entity of a collection that the item's position refers to
    PredicateSlots,  // the slots of a literal of ItemLiterals, resolved per predicate at binding: the predicate's
                     // virtual node (under the preset's predicate_virtual_nodes), then its arguments, or for a nullary
                     // predicate the auxiliary entity (Nullary::Auxiliary), nothing (Arity0) or no relation (Omit)
    BindingSlots,    // the slots of an action of ItemActions, resolved per action family at binding: the objects of
                     // its normalized binding, or for a family without parameters what the nullary policy gives
};

/// How a collection maps an item to its entity reference (entity_ref): further mappings are further enumerators.
enum class EntityKey : u8
{
    SourceIndex,  // the item's index in its input sequence (before the retained window drops older items)
};

/// The kinds of handles; a handle's symbolic key is unique among the handles of its kind in one definition. A relation
/// over a family's view (the facts of a predicate family, its literals, an action family's actions) is declared once
/// for every member of the family, with a name template: the binder expands it over the domain
/// (EncodingSchema::create) into one relation of lane Custom per member.
enum class HandleKind : u8
{
    Input,
    Field,
    View,  // a mask, the items of a sequence or object-rows input, or pairs of a sequence's positions
    Collection,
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

/// The keep_last of a sequence that retains every item.
inline constexpr u32 k_keep_all = ~u32{0};

[[nodiscard]] std::string_view to_string(InputKind kind) noexcept;
[[nodiscard]] std::string_view to_string(FieldType type) noexcept;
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
    };
    struct Input
    {
        std::string name;
        InputKind kind = InputKind::StateWords;
        bool optional = false;   // a missing optional input is empty: no rows, no items, no set bit
        u32 arity = 0;           // ObjectRows: the objects of a row
        u32 keep_last = 0;       // Sequence: the newest items retained (k_keep_all: every item)
        std::vector<Field> fields;  // Sequence: by name
    };
    /// A domain family that operators range over (sorted by key).
    struct Family
    {
        FamilyKind kind = FamilyKind::Predicates;
        PredicateFilter filter;  // Predicates
        std::string key;
    };
    struct Operator
    {
        SpecOp op = SpecOp::StateFacts;
        std::string predicate;                // StateFacts, InputFacts, ItemLiterals: the predicate's name; ItemActions:
                                              // the action schema's name (empty with a family)
        u32 arity = 0;                        // StateFacts, InputFacts, ItemLiterals, ItemActions: the declared arity
                                              // (0 with a family); Rows: the row width
        std::optional<PredicateKind> kind;    // StateFacts: the declared kind, if any
        u32 input = k_none;                   // InputFacts, Rows, Items, Pairs, ItemLiterals, ItemActions: the input
        u32 a = k_none, b = k_none;           // Difference, Intersection: the operand operators
        u32 left = 0, right = 0;              // Pairs: the constant offsets
        u32 field = k_none;                   // ItemLiterals, ItemActions: the input's field
        u32 family = k_none;                  // the family the operator ranges over, if any: the facts operators
                                              // (StateFacts, InputFacts, Difference, Intersection), ItemLiterals,
                                              // ItemActions
        i32 sign = 0;                         // ItemLiterals: +1 or -1
        std::string key;                      // the symbolic key of the view (handles find the operator by it)
    };
    struct CollectionField
    {
        std::string name;  // the exported name
        u32 field = 0;     // the index of the input's field
    };
    /// The names of the arrays a collection writes: `<name>_offsets`, `<name>_entity` and `<name>_<field>` per exported
    /// field, in the collection's field order. A definition's array names are unique: every consumer finds a
    /// collection's arrays by these names, never by parsing a name.
    struct CollectionArrays
    {
        std::string offsets;
        std::string entity;
        std::vector<std::string> fields;
    };
    struct Collection
    {
        std::string name;
        u32 input = 0;  // a sequence: one entity per retained item, oldest first
        EntityKey ref = EntityKey::SourceIndex;
        std::vector<CollectionField> fields;  // by exported name
        /// The history steps of a preset: entity role history, the block of the history steps, and the outputs
        /// history_offsets, history_entity and history_dt (preset_history alone declares it).
        bool history = false;

        [[nodiscard]] CollectionArrays arrays() const;
    };
    struct Projection
    {
        ProjectionKind kind = ProjectionKind::Object;
        u32 column = 0;          // Object: the object of the item
        u32 collection = k_none; // Entity: the collection
        Position position = Position::Item;
    };
    struct Relation
    {
        std::string name;          // with a template: its text, the tokens of the member written {name},
                                   // {qualified_name} and {arity}
        u32 producer = 0;          // the operator whose items become tuples
        u32 first_projection = 0;  // the slots: projections [first_projection, first_projection + slots)
        u32 slots = 0;
        std::vector<NameToken> name_template;  // a relation over a family: the name of each member; empty otherwise
        std::string target;  // the target group of the entity each tuple starts with (empty: none)
    };

    /// The keyword options this definition extends (only their logical fields; the physical ones are at their defaults),
    /// or none for a definition that starts from an empty catalog.
    std::optional<FlatOptions> preset;
    std::vector<Input> inputs;
    std::vector<Family> families;
    std::vector<Operator> operators;
    std::vector<Collection> collections;
    std::vector<Projection> projections;
    std::vector<Relation> relations;
    /// Execution dependencies, separate from the output order of `relations`: relation r reads the operators
    /// operator_deps[operator_dep_offsets[r] ...) (its producer and the producer's operands, operands first) and the
    /// collections collection_deps[collection_dep_offsets[r] ...) (ascending).
    std::vector<u32> operator_dep_offsets, operator_deps, collection_dep_offsets, collection_deps;
    /// The canonical serialized form (compact JSON with sorted keys) and the 64-bit hash of it.
    std::string canonical;
    u64 fingerprint = 0;

    /// Whether the program is a preset without declarations: binding it gives the preset's built-in schema.
    [[nodiscard]] bool is_preset() const noexcept
    {
        return preset && inputs.empty() && collections.empty() && relations.empty();
    }
    [[nodiscard]] u32 find_input(std::string_view name) const noexcept;
    [[nodiscard]] u32 find_collection(std::string_view name) const noexcept;
    [[nodiscard]] u32 find_relation(std::string_view name) const noexcept;
    [[nodiscard]] u32 find_operator(std::string_view key) const noexcept;
    /// The field `name` of sequence input `input`, or k_none.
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
}

class EncodingSpec;
class Slots;
class Facts;
class StateWords;
class ObjectRows;
class Sequence;
class Pairs;
class Collection;
class PredicateFamily;
class ActionFamily;
class SignedMasks;
class TaggedBindings;
class ItemFacts;
class ItemBindings;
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
    friend class ObjectRows;
    friend class Sequence;
    friend class Pairs;
    friend class Collection;
    friend class PredicateFamily;
    friend class ActionFamily;
    friend class SignedMasks;
    friend class TaggedBindings;
    friend class ItemFacts;
    friend class ItemBindings;
    friend class NameTemplate;
    friend class PredicateRef;
    friend class RelationHandle;
    friend struct detail::SpecState;
    friend u64 definition_fingerprint(const SpecHandle& handle);
    friend u32 program_index(const SpecHandle& handle);
};

/// Which item of a source a collection entity refers to: a sequence's item, or a side of a pair.
class PositionRef : public SpecHandle
{
public:
    [[nodiscard]] Position position() const noexcept { return m_position; }

private:
    PositionRef(std::shared_ptr<detail::SpecState> state, u32 node, Position position)
        : SpecHandle(std::move(state), node), m_position(position)
    {
    }
    Position m_position = Position::Item;
    friend class Sequence;
    friend class Pairs;
    friend class Collection;
    friend class ItemFacts;
    friend class ItemBindings;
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
        u32 source = 0;      // Object: the view or input whose objects; Entity: the node of the position
        u32 column = 0;      // Object: the object of the item
        u32 collection = 0;  // Entity: the collection node
        Position position = Position::Item;
    };
    [[nodiscard]] Slots operator+(const Slots& other) const;
    [[nodiscard]] const std::vector<Term>& terms() const noexcept { return m_terms; }
    [[nodiscard]] usize size() const noexcept { return m_terms.size(); }

private:
    Slots(std::shared_ptr<detail::SpecState> state, std::vector<Term> terms)
        : m_state(std::move(state)), m_terms(std::move(terms))
    {
    }
    std::shared_ptr<detail::SpecState> m_state;
    std::vector<Term> m_terms;
    friend class EncodingSpec;
    friend class Facts;
    friend class ObjectRows;
    friend class Collection;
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
    friend class SignedMasks;
};

/// The facts of a predicate, or of each member of a predicate family: in the encoded state, in a state-words input, or
/// a difference or intersection of two such masks over the same predicate (the same family).
class Facts : public SpecHandle
{
public:
    /// The predicate's name and arity; empty and 0 for the facts of a family.
    [[nodiscard]] const std::string& predicate() const;
    [[nodiscard]] u32 arity() const;
    /// The predicate family whose members' facts these are, if any.
    [[nodiscard]] std::optional<PredicateFamily> family() const;
    /// The predicate's arguments of each fact, one slot per argument; for a family's facts the arguments of each member
    /// (ProjectionKind::Arguments), resolved when the definition is bound.
    [[nodiscard]] Slots objects() const;
    /// The facts of this mask that `other` does not have (a & ~b); both are the facts of the state or of an input (not
    /// themselves a difference or intersection) and name the same predicate and arity, or the same predicate family
    /// (member by member: the facts of each member of the family), which has no static predicates.
    [[nodiscard]] Facts operator-(const Facts& other) const;
    /// The facts both masks have (a & b).
    [[nodiscard]] Facts operator&(const Facts& other) const;

private:
    using SpecHandle::SpecHandle;
    [[nodiscard]] Facts combine(const Facts& other, SpecOp op) const;
    friend class EncodingSpec;
    friend class StateWords;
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

/// An input of bounded object rows: count i32 [G] and objects i32 [G, K, arity] (instance-local object ids).
class ObjectRows : public SpecHandle
{
public:
    [[nodiscard]] u32 arity() const;
    /// The objects of each row, one slot per column.
    [[nodiscard]] Slots objects() const;

private:
    using SpecHandle::SpecHandle;
    friend class EncodingSpec;
};

/// An int32 field of a sequence's items: i32 [G, H].
class Field : public SpecHandle
{
private:
    using SpecHandle::SpecHandle;
    friend class Sequence;
    friend class EncodingSpec;
};

/// The pairs (j + left, j + right) of a sequence's retained positions.
class Pairs : public SpecHandle
{
public:
    [[nodiscard]] PositionRef left() const;
    [[nodiscard]] PositionRef right() const;

private:
    using SpecHandle::SpecHandle;
    friend class Sequence;
    friend class EncodingSpec;
};

/// How a collection references its entities' items; made by Sequence::source_index.
class EntityRefOf : public SpecHandle
{
public:
    [[nodiscard]] EntityKey ref() const noexcept { return m_ref; }

private:
    EntityRefOf(std::shared_ptr<detail::SpecState> state, u32 node, EntityKey ref)
        : SpecHandle(std::move(state), node), m_ref(ref)
    {
    }
    EntityKey m_ref = EntityKey::SourceIndex;
    friend class Sequence;
};

/// An input sequence: count i32 [G] and one array [G, H] per field; the newest `keep_last` items of a row are retained.
class Sequence : public SpecHandle
{
public:
    [[nodiscard]] u32 keep_last() const;
    /// Declares the field `name` of the items (or returns it when it is declared with the same type). A field's name
    /// is an identifier other than the names of a sequence's arrays (`offsets`, `entity`, `count`, `head`, `objects`).
    [[nodiscard]] Field field(std::string_view name, FieldType type = FieldType::I32) const;
    /// Declares the signed atom masks `name` of the items (FieldType::SignedMasks), or returns them when declared.
    [[nodiscard]] SignedMasks signed_atom_masks(std::string_view name) const;
    /// Declares the tagged action bindings `name` of the items (FieldType::TaggedBinding), or returns them.
    [[nodiscard]] TaggedBindings tagged_bindings(std::string_view name) const;
    /// The pairs of retained positions (j + left, j + right) for increasing j: exactly max(used - max(left, right), 0)
    /// of them for `used` retained items (none when keep_last is at most max(left, right)). Equal offsets pair each
    /// position with itself.
    [[nodiscard]] Pairs pairs(u32 left, u32 right) const;
    /// The retained item itself, for a relation over the items.
    [[nodiscard]] PositionRef item() const;
    /// The item's index in the input (before older items are dropped): the entity_ref of a collection's entity.
    [[nodiscard]] EntityRefOf source_index() const;

private:
    using SpecHandle::SpecHandle;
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

/// The literals of one sign of a predicate (or of each member of a predicate family) in the signed masks of a
/// sequence's retained items.
class ItemFacts : public SpecHandle
{
public:
    /// The item at which a literal is observed, for a collection over the sequence (`step[rows.item()]`).
    [[nodiscard]] PositionRef item() const;
    [[nodiscard]] i32 sign() const;

private:
    using SpecHandle::SpecHandle;
    friend class SignedMasks;
    friend class EncodingSpec;
};

/// The actions of one normalized action family (or of each family) in the tagged bindings of a sequence's items.
class ItemBindings : public SpecHandle
{
public:
    [[nodiscard]] PositionRef item() const;

private:
    using SpecHandle::SpecHandle;
    friend class TaggedBindings;
    friend class EncodingSpec;
};

/// The signed atom masks of a sequence's items (FieldType::SignedMasks).
class SignedMasks : public SpecHandle
{
public:
    /// The literals of sign `sign` (+1 or -1) of the predicate `predicate` (its fluent or derived slots; a static
    /// predicate has none), or of each member of a predicate family.
    [[nodiscard]] ItemFacts facts(const PredicateRef& predicate, i32 sign) const;

private:
    using SpecHandle::SpecHandle;
    friend class Sequence;
    friend class EncodingSpec;
};

/// The tagged action bindings of a sequence's items (FieldType::TaggedBinding).
class TaggedBindings : public SpecHandle
{
public:
    /// The actions of each member of `actions`.
    [[nodiscard]] ItemBindings bindings(const ActionFamily& actions) const;
    /// The actions of the schemas named `action` with `arity` normalized parameters.
    [[nodiscard]] ItemBindings bindings(std::string_view action, u32 arity) const;

private:
    using SpecHandle::SpecHandle;
    friend class Sequence;
    friend class EncodingSpec;
};

/// Entities, one per retained item of a sequence, with exported fields.
class Collection : public SpecHandle
{
public:
    /// The entity that `position` of a tuple's item refers to: one slot.
    [[nodiscard]] Slots operator[](const PositionRef& position) const;

private:
    using SpecHandle::SpecHandle;
    friend class EncodingSpec;
};

/// A relation of the definition. A bound schema maps it to its relation id (EncodingSchema::find); a relation over a
/// family is one relation per member (EncodingSchema::find(name) by the member's name).
class RelationHandle : public SpecHandle
{
public:
    /// Gives every tuple an entity of its own in front: a target of the target group `group`, whose entity_ref is the
    /// tuple's graph-major ordinal in its graph (`ref` "graph_major_tuple", the only reference). The group `history` is
    /// the built-in group of the history targets (their entity block and role); any other identifier, apart from the
    /// built-in group names, is a group of the definition, whose targets follow the collections' entities, in relation
    /// order, then tuple order, with the role `<group>_target`. Before freezing, once per relation.
    void prepend_tuple_target(std::string_view group, std::string_view ref = "graph_major_tuple") const;

private:
    using SpecHandle::SpecHandle;
    friend class EncodingSpec;
};

/// A relation definition under construction, then frozen. Copies share one definition.
class EncodingSpec
{
public:
    /// A definition that starts from an empty catalog.
    EncodingSpec();
    /// The definition of the built-in catalog of `options`: binding it unchanged gives the schema EncodingSchema::create
    /// gives for the options (same relations, ids and fingerprint). Throws std::invalid_argument for invalid options,
    /// a horizon (a horizon has no definition form), and physical options that differ from their defaults (they are
    /// the encoder's: see PhysicalOptions).
    [[nodiscard]] static EncodingSpec preset(const FlatOptions& options);
    /// The definition that `canonical` (SpecProgram::canonical) serializes, frozen. Throws std::invalid_argument for a
    /// malformed text, a format it does not know and a definition that the builder would refuse (including cyclic or
    /// dangling references).
    [[nodiscard]] static EncodingSpec from_canonical(std::string_view canonical);

    // The encoded state.
    /// The facts of the predicate `predicate` in the row's state (static facts: the instance's), or of each member of a
    /// predicate family; `kind`, if given, must be the predicate's kind in the domain (a family's members have the
    /// kinds its filter selects, and take no `kind`).
    [[nodiscard]] Facts facts(const PredicateRef& predicate, std::optional<PredicateKind> kind = std::nullopt);

    // Inputs. Names are identifiers, unique among the inputs, other than "state" and the names of the core operands of
    // an encode call (encoding::is_core_operand); an optional input may be missing from a call.
    [[nodiscard]] StateWords state_words(std::string_view name, bool optional = false);
    [[nodiscard]] ObjectRows object_rows(std::string_view name, u32 arity, bool optional = false);
    /// `keep_last` at least 1.
    [[nodiscard]] Sequence sequence(std::string_view name, u32 keep_last, bool optional = false);

    /// A collection of entities, one per retained item of `each`, with entity_ref `ref` and the exported fields
    /// `fields` (exported name, field of `each`).
    Collection entities(std::string_view name, const Sequence& each, const EntityRefOf& ref,
                        const std::vector<std::pair<std::string, Field>>& fields = {});
    /// A relation with one tuple per item of `each` (a Facts mask, an ObjectRows or Sequence input, Pairs, ItemFacts or
    /// ItemBindings), whose slots are `slots`: objects of `each`'s items, entities that its positions refer to, and the
    /// slot groups of a literal or an action (predicate_slots, binding_slots). Over a family's view (the facts of a
    /// predicate family, with their objects among the slots) the name is a template with a token of the family: one
    /// relation per member, named by the template, which is the relation the member's own view would give.
    RelationHandle relation(const NameTemplate& name, const SpecHandle& each, const Slots& slots);

    // Domain families and their slots.
    /// Every domain predicate that passes `filter`, in declaration order.
    [[nodiscard]] PredicateFamily each_domain_predicate(const PredicateFilter& filter = {});
    /// Every normalized action family of the domain.
    [[nodiscard]] ActionFamily each_normalized_action_family();
    /// The slots of the literals of `rows` (ProjectionKind::PredicateSlots).
    [[nodiscard]] Slots predicate_slots(const ItemFacts& rows) const;
    /// The slots of the actions of `rows` (ProjectionKind::BindingSlots).
    [[nodiscard]] Slots binding_slots(const ItemBindings& rows) const;
    /// `fixed` followed by `group`.
    [[nodiscard]] static Slots slots(const Slots& fixed, const Slots& group) { return fixed + group; }

    /// The definition of a preset's history relations, frozen, which a binder executes in place of the built-in
    /// history cells when the preset's history runs as declarations: the sequence `history` (keep_last the
    /// history_max_steps, or every step) with the fields `dt`, `observed` (SignedMasks) and, with history_actions,
    /// `taken` (TaggedBinding); the collection `history` of its steps (the built-in history steps and arrays); the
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
    [[nodiscard]] Collection collection(std::string_view name) const;
    [[nodiscard]] SpecHandle input(std::string_view name) const;
    /// The handle of kind `kind` with symbolic key `key` (SpecHandle::key).
    [[nodiscard]] SpecHandle handle(HandleKind kind, std::string_view key) const;
    /// `handle`, a handle of this definition, as its typed class H: Facts (a mask view), StateWords, ObjectRows or
    /// Sequence (an input of that kind), Field, SignedMasks or TaggedBindings (a field of that type), Pairs, ItemFacts,
    /// ItemBindings, PredicateFamily, ActionFamily, Collection or RelationHandle. Throws std::invalid_argument for a
    /// handle of another definition or class.
    template<class H>
    [[nodiscard]] H typed(const SpecHandle& handle) const;

    /// Whether two specs are equal definitions: the same definition, or two frozen ones with the same canonical form
    /// (and so the same fingerprint), such as a definition and its copy restored from its canonical form. A definition
    /// that is not frozen equals only itself; comparing freezes nothing.
    friend bool operator==(const EncodingSpec& a, const EncodingSpec& b) noexcept;

private:
    explicit EncodingSpec(std::shared_ptr<detail::SpecState> state) : m_state(std::move(state)) {}
    std::shared_ptr<detail::SpecState> m_state;
    friend class SpecHandle;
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
};

/// The relations of an event log, the one recipe of a rollout's history and of a caller's events: for every predicate
/// of `predicates` and each sign the literals that `observed` holds at a retained item, `(step, predicate slots...)`;
/// with `taken` for every normalized action family the action of an item, `(step, binding slots...)`; `step` the
/// collection over the sequence of the items. With `targets` each tuple starts with a target of `names.group`. The
/// names come from `names`.
EventRelations event_relations(EncodingSpec& spec, const Collection& step, const SignedMasks& observed,
                               const std::optional<TaggedBindings>& taken, const EventNames& names, bool targets,
                               const PredicateFilter& predicates = {});

/// The identity of the definition a handle belongs to, once frozen: its fingerprint (0 before freezing). A bound
/// schema accepts the handles of definitions with its fingerprint.
[[nodiscard]] u64 definition_fingerprint(const SpecHandle& handle);
/// The handle's node in the normalized program of its definition: the input, operator, collection or relation index
/// (SpecProgram::k_none for a view no relation reads, and before freezing).
[[nodiscard]] u32 program_index(const SpecHandle& handle);
}
