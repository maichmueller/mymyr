#pragma once

// Relation definitions of the flat encoder: what an encoding's relations are made of, declared once and bound to a task
// table at encoder construction.
//
// An EncodingSpec is built from typed handles. Its sources are the facts of the encoded state, inputs that a call passes
// beside the states (state words aligned with the row's task, bounded lists of object rows, sequences of steps with
// int32 fields) and the views over them (aligned mask differences and intersections, the retained items of a sequence
// and pairs of its positions). Relations name a source and the slots of each tuple: objects of the source's items and
// entities of declared collections. EncodingSpec::from_legacy(options) is the definition of the built-in catalog that the
// options give; declarations added to it extend that catalog.
//
//     EncodingSpec spec;
//     const StateWords previous = spec.state_words("previous");
//     const Facts on = spec.facts("on", 2);
//     const Facts added = on - previous.facts("on", 2);
//     spec.relation("added_on", added, added.objects());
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
// definition is bound to a table (EncodingSchema::create, FlatEncoder::create). Freezing seals the builder and
// normalizes the definition into a SpecProgram: a canonical, serializable form whose fingerprint covers every logical
// choice (sources, operands and their order, slots, retention, optionality) and no physical one (layout, index type,
// capacities). Two definitions with equal declarations, made in any order, have equal programs.

#include "mymyr/core/types.hpp"
#include "mymyr/encoding/options.hpp"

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

/// Version of the serialized form of a definition (SpecProgram::canonical); part of the fingerprint.
inline constexpr u32 k_spec_format = 1;

/// The kinds of inputs a call passes beside the states. Each kind has a fixed array form (SpecProgram::Input).
enum class InputKind : u8
{
    StateWords,  // u64 [G, W]: fluent words of each row, numbered by the row's task like the states
    ObjectRows,  // count i32 [G] and objects i32 [G, K, arity]: the first count[g] rows of graph g, in order
    Sequence,    // count i32 [G] and one array [G, H] per field: the first count[g] items of graph g, oldest first
};

/// The types of the fields of a sequence's items. The per-item sources of later kinds are further enumerators with
/// their array forms: signed literal masks over a step's fluent and derived slots, and tagged action bindings (a schema
/// id or -1 and its normalized binding).
enum class FieldType : u8
{
    I32,
};

/// The operators of a normalized definition: how the items of a relation's source are extracted. Further sources are
/// further operators, each with its operands in SpecProgram::Operator and its own canonical form: the positive or
/// negative literals of a step's signed masks, the action of a step's tagged binding, and the complement of a mask
/// within a declared slot range.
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
    Object,  // object `column` of the item: a predicate argument of a fact, a column of an object row
    Entity,  // the entity of a collection that the item's position refers to
};

/// How a collection maps an item to its entity reference (entity_ref): further mappings are further enumerators.
enum class EntityKey : u8
{
    SourceIndex,  // the item's index in its input sequence (before the retained window drops older items)
};

/// The kinds of handles; a handle's symbolic key is unique among the handles of its kind in one definition. A
/// declaration made once per member of a domain family (every fluent predicate, every action family), whose relation
/// names are templates expanded at binding, is a further kind: its expansion runs where the catalog is built
/// (EncodingSchema::create) and gives relations of lane Custom like the others.
enum class HandleKind : u8
{
    Input,
    Field,
    View,  // a mask, the items of a sequence or object-rows input, or pairs of a sequence's positions
    Collection,
    Relation,
};

[[nodiscard]] std::string_view to_string(InputKind kind) noexcept;
[[nodiscard]] std::string_view to_string(FieldType type) noexcept;
[[nodiscard]] std::string_view to_string(SpecOp op) noexcept;
[[nodiscard]] std::string_view to_string(Position position) noexcept;
[[nodiscard]] std::string_view to_string(HandleKind kind) noexcept;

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
        u32 keep_last = 0;       // Sequence: the newest items retained
        std::vector<Field> fields;  // Sequence: by name
    };
    struct Operator
    {
        SpecOp op = SpecOp::StateFacts;
        std::string predicate;                // StateFacts, InputFacts: the predicate's name
        u32 arity = 0;                        // StateFacts, InputFacts: its declared arity; Rows: the row width
        std::optional<PredicateKind> kind;    // StateFacts: the declared kind, if any
        u32 input = k_none;                   // InputFacts, Rows, Items, Pairs: the input
        u32 a = k_none, b = k_none;           // Difference, Intersection: the operand operators
        u32 left = 0, right = 0;              // Pairs: the constant offsets
        std::string key;                      // the symbolic key of the view (handles find the operator by it)
    };
    struct CollectionField
    {
        std::string name;  // the exported name
        u32 field = 0;     // the index of the input's field
    };
    struct Collection
    {
        std::string name;
        u32 input = 0;  // a sequence: one entity per retained item, oldest first
        EntityKey ref = EntityKey::SourceIndex;
        std::vector<CollectionField> fields;  // by exported name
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
        std::string name;
        u32 producer = 0;          // the operator whose items become tuples
        u32 first_projection = 0;  // the slots: projections [first_projection, first_projection + slots)
        u32 slots = 0;
    };

    /// The keyword options this definition extends (only their logical fields; the physical ones are at their defaults),
    /// or none for a definition that starts from an empty catalog.
    std::optional<FlatOptions> preset;
    std::vector<Input> inputs;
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
    [[nodiscard]] bool legacy() const noexcept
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
/// part of a definition.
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
    /// The symbolic key: the name of an input, collection or relation, `<input>.<field>` of a field, and an expression
    /// such as `(state.facts(on/2) - previous.facts(on/2))` of a view.
    [[nodiscard]] const std::string& key() const;
    /// The definition of the handle.
    [[nodiscard]] EncodingSpec spec() const;
    /// Whether two handles are the same node of the same definition.
    [[nodiscard]] friend bool operator==(const SpecHandle& a, const SpecHandle& b) noexcept
    {
        return a.m_state == b.m_state && a.m_node == b.m_node;
    }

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

/// The facts of a predicate: in the encoded state, in a state-words input, or a difference or intersection of two
/// such masks over the same predicate.
class Facts : public SpecHandle
{
public:
    [[nodiscard]] const std::string& predicate() const;
    [[nodiscard]] u32 arity() const;
    /// The predicate's arguments of each fact, one slot per argument.
    [[nodiscard]] Slots objects() const;
    /// The facts of this mask that `other` does not have (a & ~b); both are the facts of the state or of an input (not
    /// themselves a difference or intersection) and name the same predicate and arity.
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
    /// The facts of a fluent predicate in these words.
    [[nodiscard]] Facts facts(std::string_view predicate, u32 arity) const;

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
    /// Declares the field `name` of the items (or returns it when it is declared with the same type).
    [[nodiscard]] Field field(std::string_view name, FieldType type = FieldType::I32) const;
    /// The pairs of retained positions (j + left, j + right) for increasing j: exactly max(used - max(left, right), 0)
    /// of them for `used` retained items.
    [[nodiscard]] Pairs pairs(u32 left, u32 right) const;
    /// The retained item itself, for a relation over the items.
    [[nodiscard]] PositionRef item() const;
    /// The item's index in the input (before older items are dropped): the entity_ref of a collection's entity.
    [[nodiscard]] EntityRefOf source_index() const;

private:
    using SpecHandle::SpecHandle;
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

/// A relation of the definition. A bound schema maps it to its relation id (EncodingSchema::find).
class RelationHandle : public SpecHandle
{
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
    [[nodiscard]] static EncodingSpec from_legacy(const FlatOptions& options);
    /// The definition that `canonical` (SpecProgram::canonical) serializes, frozen. Throws std::invalid_argument for a
    /// malformed text, another format version and a definition that the builder would refuse (including cyclic or
    /// dangling references).
    [[nodiscard]] static EncodingSpec from_canonical(std::string_view canonical);

    // The encoded state.
    /// The facts of the predicate `predicate` of arity `arity` in the row's state (static facts: the instance's);
    /// `kind`, if given, must be the predicate's kind in the domain.
    [[nodiscard]] Facts facts(std::string_view predicate, u32 arity, std::optional<PredicateKind> kind = std::nullopt);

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
    /// A relation with one tuple per item of `each` (a Facts mask, an ObjectRows or Sequence input, or Pairs), whose
    /// slots are `slots`: objects of `each`'s items and entities that its positions refer to.
    RelationHandle relation(std::string_view name, const SpecHandle& each, const Slots& slots);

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
    /// Sequence (an input of that kind), Field, Pairs, Collection or RelationHandle. Throws std::invalid_argument for a
    /// handle of another definition or class.
    template<class H>
    [[nodiscard]] H typed(const SpecHandle& handle) const;

    /// Whether two specs are the same definition (not merely equal ones: compare fingerprints for that).
    [[nodiscard]] friend bool operator==(const EncodingSpec& a, const EncodingSpec& b) noexcept
    {
        return a.m_state == b.m_state;
    }

private:
    explicit EncodingSpec(std::shared_ptr<detail::SpecState> state) : m_state(std::move(state)) {}
    std::shared_ptr<detail::SpecState> m_state;
    friend class SpecHandle;
};

/// The identity of the definition a handle belongs to, once frozen: its fingerprint (0 before freezing). A bound
/// schema accepts the handles of definitions with its fingerprint.
[[nodiscard]] u64 definition_fingerprint(const SpecHandle& handle);
/// The handle's node in the normalized program of its definition: the input, operator, collection or relation index
/// (SpecProgram::k_none for a view no relation reads, and before freezing).
[[nodiscard]] u32 program_index(const SpecHandle& handle);
}
