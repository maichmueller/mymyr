#include "mymyr/encoding/spec.hpp"

#include "mymyr/encoding/schema.hpp"
#include "mymyr/encoding/signature.hpp"

#include "fnv.hpp"
#include "spec_json.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <deque>
#include <mutex>
#include <set>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace mymyr::encoding
{
namespace
{
constexpr u32 k_none = SpecProgram::k_none;

[[noreturn]] void invalid(const std::string& why)
{
    throw std::invalid_argument("mymyr: encoding: " + why);
}

std::string quoted(std::string_view name) { return "'" + std::string(name) + "'"; }

bool is_identifier(std::string_view name)
{
    if (name.empty() || !(std::isalpha(static_cast<unsigned char>(name.front())) || name.front() == '_'))
        return false;
    return std::ranges::all_of(name, [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; });
}

std::string_view kind_text(PredicateKind kind)
{
    switch (kind)
    {
    case PredicateKind::Static: return "static";
    case PredicateKind::Fluent: return "fluent";
    case PredicateKind::Derived: return "derived";
    }
    return "";
}

std::optional<PredicateKind> parse_kind(std::string_view text)
{
    for (PredicateKind kind : {PredicateKind::Static, PredicateKind::Fluent, PredicateKind::Derived})
        if (kind_text(kind) == text)
            return kind;
    return std::nullopt;
}

/// The order and multiplicity of an operator's items, written into the serialized form.
std::pair<std::string_view, std::string_view> order_of(SpecOp op)
{
    switch (op)
    {
    case SpecOp::StateFacts:
    case SpecOp::InputFacts: return {"slot", "set"};
    case SpecOp::Difference:
    case SpecOp::Intersection: return {"first_operand", "set"};
    case SpecOp::Rows: return {"input", "list"};
    case SpecOp::Items:
    case SpecOp::Pairs: return {"time", "list"};
    }
    return {};
}
}  // namespace

std::string_view to_string(InputKind kind) noexcept
{
    switch (kind)
    {
    case InputKind::StateWords: return "state_words";
    case InputKind::ObjectRows: return "object_rows";
    case InputKind::Sequence: return "sequence";
    }
    return "";
}

std::string_view to_string(FieldType type) noexcept
{
    switch (type)
    {
    case FieldType::I32: return "int32";
    }
    return "";
}

std::string_view to_string(SpecOp op) noexcept
{
    switch (op)
    {
    case SpecOp::StateFacts: return "state_facts";
    case SpecOp::InputFacts: return "input_facts";
    case SpecOp::Difference: return "difference";
    case SpecOp::Intersection: return "intersection";
    case SpecOp::Rows: return "rows";
    case SpecOp::Items: return "items";
    case SpecOp::Pairs: return "pairs";
    }
    return "";
}

std::string_view to_string(Position position) noexcept
{
    switch (position)
    {
    case Position::Item: return "item";
    case Position::Left: return "left";
    case Position::Right: return "right";
    }
    return "";
}

std::string_view to_string(HandleKind kind) noexcept
{
    switch (kind)
    {
    case HandleKind::Input: return "input";
    case HandleKind::Field: return "field";
    case HandleKind::View: return "view";
    case HandleKind::Collection: return "collection";
    case HandleKind::Relation: return "relation";
    }
    return "";
}

// ------------------------------------------------------------------------------------------------ options

FlatOptions logical_options(const FlatOptions& options)
{
    return with_physical(options, PhysicalOptions{});
}

PhysicalOptions physical_options(const FlatOptions& o)
{
    return {o.layout, o.index, o.numeric_dtype, o.emit_counts, o.entity_arrays, o.statics, o.outputs, o.constant_labels};
}

FlatOptions with_physical(FlatOptions o, const PhysicalOptions& p)
{
    o.layout = p.layout;
    o.index = p.index;
    o.numeric_dtype = p.numeric_dtype;
    o.emit_counts = p.emit_counts;
    o.entity_arrays = p.entity_arrays;
    o.statics = p.statics;
    o.outputs = p.outputs;
    o.constant_labels = p.constant_labels;
    return o;
}

// ------------------------------------------------------------------------------------------------ the builder state

namespace detail
{
/// One declaration of a definition.
struct SpecNode
{
    HandleKind kind = HandleKind::View;
    SpecOp op = SpecOp::StateFacts;          // views
    InputKind input_kind = InputKind::StateWords;  // inputs
    std::string name;                        // inputs, fields, collections, relations; the predicate of a mask
    std::string key;
    u32 arity = 0;                           // masks, object rows
    std::optional<PredicateKind> pkind;      // state facts
    u32 input = k_none;                      // fields, input facts, pairs: the input node
    u32 a = k_none, b = k_none;              // difference, intersection
    u32 left = 0, right = 0;                 // pairs
    bool optional = false;                   // inputs
    u32 keep_last = 0;                       // sequences
    FieldType type = FieldType::I32;         // fields
    std::vector<std::pair<std::string, u32>> fields;  // collections: exported name, field node
    u32 each = k_none;                       // collections, relations
    std::vector<Slots::Term> slots;          // relations
};

struct SpecState
{
    /// Guards every member: a definition may be declared from several threads. `nodes` is a deque, so the references
    /// that at() returns stay valid while declarations are added.
    mutable std::recursive_mutex mutex;
    std::deque<SpecNode> nodes;
    std::optional<FlatOptions> preset;
    std::map<std::pair<HandleKind, std::string>, u32, std::less<>> by_key;
    std::shared_ptr<const SpecProgram> program;
    std::vector<u32> program_index;  // per node, once frozen

    void require_open() const
    {
        if (program)
            invalid("the definition is frozen: declare everything before binding or freezing it");
    }
    /// Adds a node under its key, or returns the node a declaration with the same key made (views are values).
    u32 add(SpecNode node, bool unique)
    {
        std::lock_guard lock(mutex);
        require_open();
        const auto found = by_key.find(std::pair{node.kind, node.key});
        if (found != by_key.end())
        {
            if (unique)
                invalid("the definition already has the " + std::string(to_string(node.kind)) + " " + quoted(node.key));
            return found->second;
        }
        const u32 id = static_cast<u32>(nodes.size());
        by_key.emplace(std::pair{node.kind, node.key}, id);
        nodes.push_back(std::move(node));
        return id;
    }
    const SpecNode& at(u32 id) const
    {
        std::lock_guard lock(mutex);
        return nodes.at(id);
    }
    void freeze();
};
}  // namespace detail

namespace
{
using detail::SpecNode;
using detail::SpecState;

void same_definition(const std::shared_ptr<SpecState>& self, const std::shared_ptr<SpecState>& other, std::string_view what)
{
    if (!other)
        invalid(std::string(what) + " is an empty handle");
    if (self != other)
        invalid(std::string(what) + " belongs to another definition");
}

bool is_mask(const SpecNode& node)
{
    return node.kind == HandleKind::View &&
           (node.op == SpecOp::StateFacts || node.op == SpecOp::InputFacts || node.op == SpecOp::Difference ||
            node.op == SpecOp::Intersection);
}

/// The declared kind a facts mask's slot universe must have (fluent for an input), if it is known before binding.
std::optional<PredicateKind> declared_universe(const SpecNode& node)
{
    return node.op == SpecOp::InputFacts ? std::optional(PredicateKind::Fluent) : node.pkind;
}

/// The names of the arrays and scalars of a batch, which the outputs of a collection must not take.
constexpr std::array<std::string_view, 42> k_batch_names = {
    "task_ids", "num_objects", "entity_offsets", "entity_role", "entity_ref", "relation_counts", "relation_offsets",
    "relation_arg_offsets", "relation_args", "goal_complete", "target_offsets", "target_entity", "target_group",
    "history_offsets", "history_entity", "history_dt", "node_offsets", "node_label", "node_value", "edge_offsets",
    "edge_index", "edge_label", "numeric_values", "static_task_ids", "static_offsets", "static_arg_offsets",
    "static_args", "static_relations", "version", "num_graphs", "num_relations", "layout", "index_dtype",
    "schema_fingerprint", "table_fingerprint", "statics", "numeric_dtype", "numeric_relations", "simple_node_labels",
    "simple_edge_labels", "sizes", "static_sizes"};

void check_collection_name(std::string_view name)
{
    if (!is_identifier(name))
        invalid("a collection's name is an identifier (it names the collection's outputs), not " + quoted(name));
    for (std::string_view builtin : k_entity_role_names)
        if (name == builtin)
            invalid("the collection name " + quoted(name) + " is the name of a built-in entity role");
    for (std::string_view builtin : k_slot_role_names)
        if (std::string(name) + "_slot" == builtin)
            invalid("the collection name " + quoted(name) + " gives the name of a built-in slot role");
    for (std::string_view suffix : {"_offsets", "_entity"})
        if (std::ranges::find(k_batch_names, std::string(name) + std::string(suffix)) != k_batch_names.end())
            invalid("the collection name " + quoted(name) + " gives the output " + std::string(name) +
                    std::string(suffix) + ", an array of every batch");
}
}  // namespace

// ------------------------------------------------------------------------------------------------ handles

HandleKind SpecHandle::kind() const { return m_state->at(m_node).kind; }
std::optional<InputKind> SpecHandle::input_kind() const
{
    const SpecNode& node = m_state->at(m_node);
    return node.kind == HandleKind::Input ? std::optional(node.input_kind) : std::nullopt;
}
std::optional<SpecOp> SpecHandle::op() const
{
    const SpecNode& node = m_state->at(m_node);
    return node.kind == HandleKind::View ? std::optional(node.op) : std::nullopt;
}
const std::string& SpecHandle::key() const { return m_state->at(m_node).key; }
EncodingSpec SpecHandle::spec() const { return EncodingSpec(m_state); }

u64 definition_fingerprint(const SpecHandle& handle)
{
    if (!handle.m_state)
        return 0;
    std::lock_guard lock(handle.m_state->mutex);
    return handle.m_state->program ? handle.m_state->program->fingerprint : 0;
}

u32 program_index(const SpecHandle& handle)
{
    if (!handle.m_state)
        return k_none;
    std::lock_guard lock(handle.m_state->mutex);
    return handle.m_state->program ? handle.m_state->program_index.at(handle.m_node) : k_none;
}

Slots Slots::operator+(const Slots& other) const
{
    std::vector<Term> terms = m_terms;
    if (m_state && other.m_state && m_state != other.m_state)
        invalid("slots of two definitions cannot be concatenated");
    terms.insert(terms.end(), other.m_terms.begin(), other.m_terms.end());
    return Slots(m_state ? m_state : other.m_state, std::move(terms));
}

const std::string& Facts::predicate() const { return m_state->at(m_node).name; }
u32 Facts::arity() const { return m_state->at(m_node).arity; }

Slots Facts::objects() const
{
    std::vector<Slots::Term> terms;
    for (u32 k = 0; k < arity(); ++k)
        terms.push_back({ProjectionKind::Object, m_node, k, 0, Position::Item});
    return Slots(m_state, std::move(terms));
}

Facts Facts::combine(const Facts& other, SpecOp op) const
{
    same_definition(m_state, other.m_state, "the second mask");
    const std::shared_ptr<SpecState>& state = m_state;
    const u32 a = m_node, b = other.m_node;
    const SpecNode& x = state->at(a);
    const SpecNode& y = state->at(b);
    const char* symbol = op == SpecOp::Difference ? " - " : " & ";
    for (const SpecNode* operand : {&x, &y})
        if (operand->op != SpecOp::StateFacts && operand->op != SpecOp::InputFacts)
            invalid("the operands of a mask difference or intersection are the facts of the state or of an input, not " +
                    operand->key);
    if (x.name != y.name || x.arity != y.arity)
        invalid("the masks " + x.key + " and " + y.key + " are over different predicates: a mask difference or "
                "intersection needs the same predicate, slot universe and row instance");
    const auto ux = declared_universe(x), uy = declared_universe(y);
    if (ux && uy && *ux != *uy)
        invalid("the masks " + x.key + " and " + y.key + " are over different slot universes (" +
                std::string(kind_text(*ux)) + " and " + std::string(kind_text(*uy)) + ")");
    if ((ux == PredicateKind::Static || uy == PredicateKind::Static))
        invalid("the facts of a static predicate are rows, not a mask over slots: " + x.key + symbol + y.key);
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = op;
    node.name = x.name;
    node.arity = x.arity;
    node.a = a;
    node.b = b;
    node.key = "(" + x.key + symbol + y.key + ")";
    return Facts(state, state->add(std::move(node), false));
}

Facts Facts::operator-(const Facts& other) const { return combine(other, SpecOp::Difference); }
Facts Facts::operator&(const Facts& other) const { return combine(other, SpecOp::Intersection); }

Facts StateWords::facts(std::string_view predicate, u32 arity) const
{
    if (predicate.empty())
        invalid("a predicate name is not empty");
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::InputFacts;
    node.name = predicate;
    node.arity = arity;
    node.input = m_node;
    node.key = m_state->at(m_node).name + ".facts(" + std::string(predicate) + "/" + std::to_string(arity) + ")";
    return Facts(m_state, m_state->add(std::move(node), false));
}

u32 ObjectRows::arity() const { return m_state->at(m_node).arity; }

Slots ObjectRows::objects() const
{
    std::vector<Slots::Term> terms;
    for (u32 k = 0; k < arity(); ++k)
        terms.push_back({ProjectionKind::Object, m_node, k, 0, Position::Item});
    return Slots(m_state, std::move(terms));
}

PositionRef Pairs::left() const { return PositionRef(m_state, m_node, Position::Left); }
PositionRef Pairs::right() const { return PositionRef(m_state, m_node, Position::Right); }

u32 Sequence::keep_last() const { return m_state->at(m_node).keep_last; }

Field Sequence::field(std::string_view name, FieldType type) const
{
    if (!is_identifier(name) || name == "offsets" || name == "entity")
        invalid("a field's name is an identifier other than 'offsets' and 'entity', not " + quoted(name));
    const std::string key = m_state->at(m_node).name + "." + std::string(name);
    std::lock_guard lock(m_state->mutex);
    const auto found = m_state->by_key.find(std::pair{HandleKind::Field, key});
    if (found != m_state->by_key.end())
    {
        if (m_state->at(found->second).type != type)
            invalid("the field " + quoted(key) + " is declared with another type");
        return Field(m_state, found->second);
    }
    SpecNode node;
    node.kind = HandleKind::Field;
    node.name = name;
    node.key = key;
    node.input = m_node;
    node.type = type;
    return Field(m_state, m_state->add(std::move(node), true));
}

Pairs Sequence::pairs(u32 left, u32 right) const
{
    const SpecNode& sequence = m_state->at(m_node);
    if (std::max(left, right) >= sequence.keep_last)
        invalid("the pairs (" + std::to_string(left) + ", " + std::to_string(right) + ") of " + quoted(sequence.name) +
                " need positions below keep_last = " + std::to_string(sequence.keep_last));
    if (left == right)
        invalid("the pairs of a sequence relate two different positions, not (" + std::to_string(left) + ", " +
                std::to_string(right) + ")");
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::Pairs;
    node.input = m_node;
    node.left = left;
    node.right = right;
    node.key = sequence.name + ".pairs(" + std::to_string(left) + ", " + std::to_string(right) + ")";
    std::lock_guard lock(m_state->mutex);
    return Pairs(m_state, m_state->add(std::move(node), false));
}

PositionRef Sequence::item() const { return PositionRef(m_state, m_node, Position::Item); }
EntityRefOf Sequence::source_index() const { return EntityRefOf(m_state, m_node, EntityKey::SourceIndex); }

Slots Collection::operator[](const PositionRef& position) const
{
    same_definition(m_state, position.m_state, "the position");
    const SpecNode& collection = m_state->at(m_node);
    const SpecNode& at = m_state->at(position.m_node);
    const u32 sequence = position.position() == Position::Item ? position.m_node : at.input;
    if (sequence != collection.each)
        invalid("the collection " + quoted(collection.name) + " has the entities of the items of " +
                quoted(m_state->at(collection.each).name) + ", not of " + quoted(m_state->at(sequence).name) +
                ": a wrong entity collection");
    return Slots(m_state, {{ProjectionKind::Entity, position.m_node, 0, m_node, position.position()}});
}

// ------------------------------------------------------------------------------------------------ the definition

EncodingSpec::EncodingSpec() : m_state(std::make_shared<SpecState>()) {}

EncodingSpec EncodingSpec::from_legacy(const FlatOptions& options)
{
    if (options.horizon.mode != HorizonMode::None || !(options.horizon == HorizonOptions{}))
        invalid("a horizon encoding has no definition form: build it with its encoder's options");
    const PhysicalOptions physical = physical_options(options);
    if (physical != PhysicalOptions{})
        invalid("the layout, index_dtype, numeric_dtype, emit_counts, entity_arrays, statics, outputs and "
                "constant_labels are options of the encoder, not of a definition: pass them to the encoder");
    EncodingSpec spec;
    spec.m_state->preset = normalized(options);
    return spec;
}

Facts EncodingSpec::facts(std::string_view predicate, u32 arity, std::optional<PredicateKind> kind)
{
    if (predicate.empty())
        invalid("a predicate name is not empty");
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::StateFacts;
    node.name = predicate;
    node.arity = arity;
    node.pkind = kind;
    node.key = "state.facts(" + std::string(predicate) + "/" + std::to_string(arity) +
               (kind ? ":" + std::string(kind_text(*kind)) : "") + ")";
    std::lock_guard lock(m_state->mutex);
    return Facts(m_state, m_state->add(std::move(node), false));
}

namespace
{
SpecNode input_node(std::string_view name, InputKind kind, bool optional)
{
    if (!is_identifier(name))
        invalid("an input's name is an identifier, not " + quoted(name));
    if (name == "state")
        invalid("the input name 'state' is reserved for the encoded state");
    if (is_core_operand(name))
        invalid("the input name " + quoted(name) + " is the name of a core operand of an encode call");
    SpecNode node;
    node.kind = HandleKind::Input;
    node.input_kind = kind;
    node.name = name;
    node.key = name;
    node.optional = optional;
    return node;
}
}  // namespace

StateWords EncodingSpec::state_words(std::string_view name, bool optional)
{
    std::lock_guard lock(m_state->mutex);
    return StateWords(m_state, m_state->add(input_node(name, InputKind::StateWords, optional), true));
}

ObjectRows EncodingSpec::object_rows(std::string_view name, u32 arity, bool optional)
{
    SpecNode node = input_node(name, InputKind::ObjectRows, optional);
    if (arity == 0)
        invalid("the rows of " + quoted(name) + " need at least one object");
    node.arity = arity;
    std::lock_guard lock(m_state->mutex);
    return ObjectRows(m_state, m_state->add(std::move(node), true));
}

Sequence EncodingSpec::sequence(std::string_view name, u32 keep_last, bool optional)
{
    SpecNode node = input_node(name, InputKind::Sequence, optional);
    if (keep_last == 0)
        invalid("the sequence " + quoted(name) + " retains at least one item (keep_last >= 1)");
    node.keep_last = keep_last;
    std::lock_guard lock(m_state->mutex);
    return Sequence(m_state, m_state->add(std::move(node), true));
}

Collection EncodingSpec::entities(std::string_view name, const Sequence& each, const EntityRefOf& ref,
                                  const std::vector<std::pair<std::string, Field>>& fields)
{
    same_definition(m_state, each.m_state, "the source of collection " + quoted(name));
    same_definition(m_state, ref.m_state, "the reference of collection " + quoted(name));
    check_collection_name(name);
    if (ref.m_node != each.m_node)
        invalid("the entity_ref of collection " + quoted(name) + " must be of its own sequence " +
                quoted(m_state->at(each.m_node).name));
    SpecNode node;
    node.kind = HandleKind::Collection;
    node.name = name;
    node.key = name;
    node.each = each.m_node;
    std::set<std::string, std::less<>> exported;
    for (const auto& [field_name, field] : fields)
    {
        same_definition(m_state, field.m_state, "the field " + quoted(field_name));
        if (!is_identifier(field_name) || field_name == "offsets" || field_name == "entity")
            invalid("an exported field's name is an identifier other than 'offsets' and 'entity', not " +
                    quoted(field_name));
        if (field.kind() != HandleKind::Field || m_state->at(field.m_node).input != each.m_node)
            invalid("the field " + quoted(field_name) + " of collection " + quoted(name) + " is not a field of " +
                    quoted(m_state->at(each.m_node).name));
        if (!exported.insert(field_name).second)
            invalid("the collection " + quoted(name) + " exports two fields named " + quoted(field_name));
        if (std::ranges::find(k_batch_names, std::string(name) + "_" + field_name) != k_batch_names.end())
            invalid("the field " + quoted(field_name) + " of collection " + quoted(name) + " gives the output " +
                    std::string(name) + "_" + field_name + ", an array of every batch");
        node.fields.emplace_back(field_name, field.m_node);
    }
    std::lock_guard lock(m_state->mutex);
    return Collection(m_state, m_state->add(std::move(node), true));
}

RelationHandle EncodingSpec::relation(std::string_view name, const SpecHandle& each, const Slots& slots)
{
    same_definition(m_state, each.m_state, "the source of relation " + quoted(name));
    if (slots.m_state)
        same_definition(m_state, slots.m_state, "a slot of relation " + quoted(name));
    if (name.empty())
        invalid("a relation's name is not empty");
    const SpecNode& source = m_state->at(each.m_node);
    const bool rows = source.kind == HandleKind::Input && source.input_kind == InputKind::ObjectRows;
    const bool items = source.kind == HandleKind::Input && source.input_kind == InputKind::Sequence;
    const bool pairs = source.kind == HandleKind::View && source.op == SpecOp::Pairs;
    if (!is_mask(source) && !rows && !items && !pairs)
        invalid("the source of relation " + quoted(name) +
                " is a mask of facts, an object-rows input, a sequence or pairs of a sequence, not " + source.key);
    for (const Slots::Term& term : slots.terms())
    {
        const SpecNode& of = m_state->at(term.source);
        if (term.kind == ProjectionKind::Object)
        {
            const bool aligned = is_mask(source) && is_mask(of) && of.name == source.name && of.arity == source.arity;
            if (!aligned && term.source != each.m_node)
                invalid("relation " + quoted(name) + ": the objects of " + of.key + " are not the objects of its items (" +
                        source.key + "): an invalid projection");
        }
        else if (term.source != each.m_node)
            invalid("relation " + quoted(name) + ": an entity slot refers to a position of " + of.key +
                    ", the relation's items are " + source.key + ": an invalid projection");
    }
    if (slots.terms().empty() && !(is_mask(source) && source.arity == 0))
        invalid("relation " + quoted(name) + " has no slot: only the facts of a nullary predicate (at most one tuple "
                "per graph) make a relation without slots");
    SpecNode node;
    node.kind = HandleKind::Relation;
    node.name = name;
    node.key = name;
    node.each = each.m_node;
    node.slots = slots.terms();
    std::lock_guard lock(m_state->mutex);
    return RelationHandle(m_state, m_state->add(std::move(node), true));
}

// ------------------------------------------------------------------------------------------------ freezing

namespace
{
/// The canonical serialized form of a program: compact JSON with sorted keys.
std::string canonical_text(const SpecProgram& p);
}

void detail::SpecState::freeze()
{
    if (program)
        return;
    auto out = std::make_shared<SpecProgram>();
    out->preset = preset;
    program_index.assign(nodes.size(), k_none);

    // inputs and their fields, by name
    std::vector<u32> inputs, collections, relations;
    for (u32 id = 0; id < nodes.size(); ++id)
    {
        const HandleKind kind = nodes[id].kind;
        if (kind == HandleKind::Input)
            inputs.push_back(id);
        else if (kind == HandleKind::Collection)
            collections.push_back(id);
        else if (kind == HandleKind::Relation)
            relations.push_back(id);
    }
    const auto by_name = [&](u32 x, u32 y) { return nodes[x].name < nodes[y].name; };
    std::ranges::sort(inputs, by_name);
    std::ranges::sort(collections, by_name);
    std::ranges::sort(relations, by_name);
    for (u32 id : inputs)
    {
        const SpecNode& node = nodes[id];
        SpecProgram::Input input{node.name, node.input_kind, node.optional, node.arity, node.keep_last, {}};
        program_index[id] = static_cast<u32>(out->inputs.size());
        std::vector<u32> fields;
        for (u32 f = 0; f < nodes.size(); ++f)
            if (nodes[f].kind == HandleKind::Field && nodes[f].input == id)
                fields.push_back(f);
        std::ranges::sort(fields, by_name);
        for (u32 f : fields)
        {
            program_index[f] = static_cast<u32>(input.fields.size());
            input.fields.push_back({nodes[f].name, nodes[f].type});
        }
        out->inputs.push_back(std::move(input));
    }

    // operators: a post-order walk from the relations by name, deduplicated by key
    std::vector<u8> state(nodes.size(), 0);  // 1: on the walk's path, 2: lowered
    std::vector<u32> lowered(nodes.size(), k_none);  // the operator of a source node (an input's Rows or Items)
    std::unordered_map<std::string, u32> by_key;
    auto lower = [&](auto&& self, u32 id) -> u32
    {
        if (state[id] == 2)
            return lowered[id];
        if (state[id] == 1)
            invalid("the declaration " + nodes[id].key + " depends on itself: a cyclic dependency");
        state[id] = 1;
        const SpecNode& node = nodes[id];
        SpecProgram::Operator op;
        if (node.kind == HandleKind::Input)
        {
            op.op = node.input_kind == InputKind::ObjectRows ? SpecOp::Rows : SpecOp::Items;
            op.input = program_index[id];
            op.arity = node.arity;
            op.key = node.key;
        }
        else
        {
            op.op = node.op;
            op.predicate = node.name;
            op.arity = node.arity;
            op.kind = node.pkind;
            op.left = node.left;
            op.right = node.right;
            op.key = node.key;
            if (node.input != k_none)
                op.input = program_index[node.input];
            if (node.a != k_none)
                op.a = self(self, node.a);
            if (node.b != k_none)
                op.b = self(self, node.b);
        }
        const auto [found, fresh] = by_key.try_emplace(op.key, static_cast<u32>(out->operators.size()));
        if (fresh)
            out->operators.push_back(std::move(op));
        state[id] = 2;
        lowered[id] = found->second;
        if (node.kind == HandleKind::View)
            program_index[id] = found->second;
        return found->second;
    };

    for (u32 id : collections)
    {
        const SpecNode& node = nodes[id];
        SpecProgram::Collection collection;
        collection.name = node.name;
        collection.input = program_index[node.each];
        std::vector<std::pair<std::string, u32>> fields = node.fields;
        std::ranges::sort(fields);
        for (const auto& [name, field] : fields)
            collection.fields.push_back({name, program_index[field]});
        program_index[id] = static_cast<u32>(out->collections.size());
        out->collections.push_back(std::move(collection));
    }
    out->operator_dep_offsets.push_back(0);
    out->collection_dep_offsets.push_back(0);
    for (u32 id : relations)
    {
        const SpecNode& node = nodes[id];
        SpecProgram::Relation relation;
        relation.name = node.name;
        relation.producer = lower(lower, node.each);
        relation.first_projection = static_cast<u32>(out->projections.size());
        relation.slots = static_cast<u32>(node.slots.size());
        std::set<u32> used;
        for (const Slots::Term& term : node.slots)
        {
            SpecProgram::Projection projection;
            projection.kind = term.kind;
            projection.column = term.column;
            if (term.kind == ProjectionKind::Entity)
            {
                projection.collection = program_index[term.collection];
                projection.position = term.position;
                used.insert(projection.collection);
            }
            out->projections.push_back(projection);
        }
        program_index[id] = static_cast<u32>(out->relations.size());
        // the operators the producer reads, operands first
        std::vector<u32> deps;
        auto walk = [&](auto&& self, u32 op) -> void
        {
            if (std::ranges::find(deps, op) != deps.end())
                return;
            const SpecProgram::Operator& o = out->operators[op];
            if (o.a != k_none)
                self(self, o.a);
            if (o.b != k_none)
                self(self, o.b);
            deps.push_back(op);
        };
        walk(walk, relation.producer);
        out->operator_deps.insert(out->operator_deps.end(), deps.begin(), deps.end());
        out->operator_dep_offsets.push_back(static_cast<u32>(out->operator_deps.size()));
        out->collection_deps.insert(out->collection_deps.end(), used.begin(), used.end());
        out->collection_dep_offsets.push_back(static_cast<u32>(out->collection_deps.size()));
        out->relations.push_back(std::move(relation));
    }
    out->canonical = canonical_text(*out);
    Hasher hasher;
    hasher.text("mymyr.encoding.spec");
    hasher.integer(k_spec_format);
    hasher.text(out->canonical);
    out->fingerprint = hasher.value();
    program = std::move(out);
}

void EncodingSpec::freeze()
{
    std::lock_guard lock(m_state->mutex);
    m_state->freeze();
}

bool EncodingSpec::frozen() const noexcept
{
    std::lock_guard lock(m_state->mutex);
    return m_state->program != nullptr;
}

const std::shared_ptr<const SpecProgram>& EncodingSpec::program() const
{
    std::lock_guard lock(m_state->mutex);
    m_state->freeze();
    return m_state->program;
}

SpecHandle EncodingSpec::handle(HandleKind kind, std::string_view key) const
{
    std::lock_guard lock(m_state->mutex);
    const auto found = m_state->by_key.find(std::pair{kind, std::string(key)});
    if (found == m_state->by_key.end())
        invalid("the definition has no " + std::string(to_string(kind)) + " " + quoted(key));
    return SpecHandle(m_state, found->second);
}

RelationHandle EncodingSpec::relation(std::string_view name) const
{
    const SpecHandle h = handle(HandleKind::Relation, name);
    return RelationHandle(h.m_state, h.m_node);
}

Collection EncodingSpec::collection(std::string_view name) const
{
    const SpecHandle h = handle(HandleKind::Collection, name);
    return Collection(h.m_state, h.m_node);
}

SpecHandle EncodingSpec::input(std::string_view name) const { return handle(HandleKind::Input, name); }

template<class H>
H EncodingSpec::typed(const SpecHandle& handle) const
{
    same_definition(m_state, handle.m_state, "the handle");
    const SpecNode& node = m_state->at(handle.m_node);
    const auto input = [&](InputKind kind) { return node.kind == HandleKind::Input && node.input_kind == kind; };
    bool fits = false;
    std::string_view name;
    if constexpr (std::is_same_v<H, Facts>)
        fits = is_mask(node), name = "the facts of a predicate";
    else if constexpr (std::is_same_v<H, StateWords>)
        fits = input(InputKind::StateWords), name = "a state-words input";
    else if constexpr (std::is_same_v<H, ObjectRows>)
        fits = input(InputKind::ObjectRows), name = "an object-rows input";
    else if constexpr (std::is_same_v<H, Sequence>)
        fits = input(InputKind::Sequence), name = "a sequence input";
    else if constexpr (std::is_same_v<H, Field>)
        fits = node.kind == HandleKind::Field, name = "a field";
    else if constexpr (std::is_same_v<H, Pairs>)
        fits = node.kind == HandleKind::View && node.op == SpecOp::Pairs, name = "the pairs of a sequence";
    else if constexpr (std::is_same_v<H, Collection>)
        fits = node.kind == HandleKind::Collection, name = "a collection";
    else
    {
        static_assert(std::is_same_v<H, RelationHandle>);
        fits = node.kind == HandleKind::Relation, name = "a relation";
    }
    if (!fits)
        invalid("the handle " + node.key + " is not " + std::string(name));
    return H(handle.m_state, handle.m_node);
}

template Facts EncodingSpec::typed<Facts>(const SpecHandle&) const;
template StateWords EncodingSpec::typed<StateWords>(const SpecHandle&) const;
template ObjectRows EncodingSpec::typed<ObjectRows>(const SpecHandle&) const;
template Sequence EncodingSpec::typed<Sequence>(const SpecHandle&) const;
template Field EncodingSpec::typed<Field>(const SpecHandle&) const;
template Pairs EncodingSpec::typed<Pairs>(const SpecHandle&) const;
template Collection EncodingSpec::typed<Collection>(const SpecHandle&) const;
template RelationHandle EncodingSpec::typed<RelationHandle>(const SpecHandle&) const;

// ------------------------------------------------------------------------------------------------ lookup

namespace
{
template<class Items>
u32 find_named(const Items& items, std::string_view name) noexcept
{
    const auto it = std::ranges::lower_bound(items, name, {}, [](const auto& x) -> std::string_view { return x.name; });
    return it != items.end() && it->name == name ? static_cast<u32>(it - items.begin()) : k_none;
}
}  // namespace

u32 SpecProgram::find_input(std::string_view name) const noexcept { return find_named(inputs, name); }
u32 SpecProgram::find_collection(std::string_view name) const noexcept { return find_named(collections, name); }
u32 SpecProgram::find_relation(std::string_view name) const noexcept { return find_named(relations, name); }
u32 SpecProgram::find_field(u32 input, std::string_view name) const noexcept
{
    return input < inputs.size() ? find_named(inputs[input].fields, name) : k_none;
}
u32 SpecProgram::find_operator(std::string_view key) const noexcept
{
    for (u32 k = 0; k < operators.size(); ++k)
        if (operators[k].key == key)
            return k;
    return k_none;
}

// ------------------------------------------------------------------------------------------------ serialized form

namespace
{
using json::Value;
using json::Writer;

void write_preset(Writer& w, const FlatOptions& o)
{
    w.begin_object();
    w.key("equality").boolean(o.equality);
    w.key("goal_derivations").begin_array();
    for (GoalDerivation d : o.goal_derivations.members())
        w.string(to_string(d));
    w.end_array();
    w.key("history").boolean(o.history);
    w.key("history_actions").boolean(o.history_actions);
    w.key("history_max_steps");
    if (o.history_max_steps)
        w.integer(*o.history_max_steps);
    else
        w.null();
    w.key("history_order").boolean(o.history_order);
    w.key("include_actions").boolean(o.include_actions);
    w.key("include_derived").string(to_string(o.include_derived));
    w.key("include_numeric").boolean(o.include_numeric);
    w.key("include_static").boolean(o.include_static);
    w.key("max_goal_level").integer(o.max_goal_level);
    w.key("nullary").string(to_string(o.nullary));
    w.key("predicate_virtual_nodes").boolean(o.predicate_virtual_nodes);
    w.key("repeated_literals").string(to_string(o.repeated_literals));
    w.key("target_sources").begin_array();
    for (TargetSource t : o.targets.members())
        w.string(to_string(t));
    w.end_array();
    w.end_object();
}

std::string canonical_text(const SpecProgram& p)
{
    Writer w;
    w.begin_object();
    w.key("collections").begin_array();
    for (const SpecProgram::Collection& c : p.collections)
    {
        w.begin_object();
        w.key("fields").begin_array();
        for (const SpecProgram::CollectionField& f : c.fields)
        {
            w.begin_object();
            w.key("field").string(p.inputs[c.input].fields[f.field].name);
            w.key("name").string(f.name);
            w.end_object();
        }
        w.end_array();
        w.key("input").string(p.inputs[c.input].name);
        w.key("name").string(c.name);
        w.key("ref").string("source_index");
        w.end_object();
    }
    w.end_array();
    w.key("format").integer(k_spec_format);
    w.key("inputs").begin_array();
    for (const SpecProgram::Input& in : p.inputs)
    {
        w.begin_object();
        if (in.kind == InputKind::ObjectRows)
        {
            w.key("arity").integer(in.arity);
            w.key("dtype").string("int32");
        }
        if (in.kind == InputKind::Sequence)
        {
            w.key("fields").begin_array();
            for (const SpecProgram::Field& f : in.fields)
            {
                w.begin_object();
                w.key("name").string(f.name);
                w.key("type").string(to_string(f.type));
                w.end_object();
            }
            w.end_array();
            w.key("keep_last").integer(in.keep_last);
        }
        w.key("kind").string(to_string(in.kind));
        w.key("name").string(in.name);
        w.key("optional").boolean(in.optional);
        if (in.kind == InputKind::StateWords)
            w.key("universe").string("fluent");
        w.end_object();
    }
    w.end_array();
    w.key("operators").begin_array();
    for (const SpecProgram::Operator& op : p.operators)
    {
        w.begin_object();
        if (op.a != k_none)
            w.key("a").integer(op.a);
        if (op.op == SpecOp::StateFacts || op.op == SpecOp::InputFacts)
            w.key("arity").integer(op.arity);
        if (op.b != k_none)
            w.key("b").integer(op.b);
        if (op.input != k_none)
            w.key("input").string(p.inputs[op.input].name);
        if (op.op == SpecOp::StateFacts)
        {
            w.key("kind");
            if (op.kind)
                w.string(kind_text(*op.kind));
            else
                w.null();
        }
        if (op.op == SpecOp::Pairs)
            w.key("left").integer(op.left);
        const auto [order, multiplicity] = order_of(op.op);
        w.key("multiplicity").string(multiplicity);
        w.key("op").string(to_string(op.op));
        w.key("order").string(order);
        if (op.op == SpecOp::StateFacts || op.op == SpecOp::InputFacts)
            w.key("predicate").string(op.predicate);
        if (op.op == SpecOp::Pairs)
            w.key("right").integer(op.right);
        w.end_object();
    }
    w.end_array();
    w.key("preset");
    if (p.preset)
        write_preset(w, *p.preset);
    else
        w.null();
    w.key("relations").begin_array();
    for (const SpecProgram::Relation& r : p.relations)
    {
        w.begin_object();
        w.key("name").string(r.name);
        w.key("producer").integer(r.producer);
        w.key("slots").begin_array();
        for (u32 k = 0; k < r.slots; ++k)
        {
            const SpecProgram::Projection& s = p.projections[r.first_projection + k];
            w.begin_object();
            if (s.kind == ProjectionKind::Object)
            {
                w.key("column").integer(s.column);
                w.key("kind").string("object");
            }
            else
            {
                w.key("collection").string(p.collections[s.collection].name);
                w.key("kind").string("entity");
                w.key("position").string(to_string(s.position));
            }
            w.end_object();
        }
        w.end_array();
        w.end_object();
    }
    w.end_array();
    w.end_object();
    return w.take();
}

// reading

[[noreturn]] void bad(const std::string& why) { invalid("the serialized definition " + why); }

const Value& member(const Value& object, std::string_view key, json::Type type)
{
    const Value* v = object.get(key);
    if (!v)
        bad("has no '" + std::string(key) + "'");
    if (v->type != type)
        bad("has a '" + std::string(key) + "' of the wrong type");
    return *v;
}

std::string text_of(const Value& object, std::string_view key) { return member(object, key, json::Type::String).text; }
i64 int_of(const Value& object, std::string_view key) { return member(object, key, json::Type::Int).number; }
bool bool_of(const Value& object, std::string_view key) { return member(object, key, json::Type::Bool).flag; }

u32 u32_of(const Value& object, std::string_view key)
{
    const i64 v = int_of(object, key);
    if (v < 0 || v > i64{~u32{0}})
        bad("has a '" + std::string(key) + "' out of range");
    return static_cast<u32>(v);
}

void only_keys(const Value& object, std::initializer_list<std::string_view> keys, std::string_view what)
{
    if (object.type != json::Type::Object)
        bad("has " + std::string(what) + " that is not an object");
    for (const std::string& key : object.keys)
        if (std::ranges::find(keys, key) == keys.end())
            bad("has an unknown key '" + key + "' in " + std::string(what));
}

template<class E, class Parse>
E parse_enum(const Value& object, std::string_view key, Parse parse)
{
    const auto value = parse(text_of(object, key));
    if (!value)
        bad("has an unknown '" + std::string(key) + "' value");
    return *value;
}

FlatOptions read_preset(const Value& v)
{
    only_keys(v,
              {"equality", "goal_derivations", "history", "history_actions", "history_max_steps", "history_order",
               "include_actions", "include_derived", "include_numeric", "include_static", "max_goal_level", "nullary",
               "predicate_virtual_nodes", "repeated_literals", "target_sources"},
              "the preset");
    FlatOptions o;
    o.equality = bool_of(v, "equality");
    o.goal_derivations = {};
    for (const Value& d : member(v, "goal_derivations", json::Type::Array).items)
    {
        const auto parsed = d.type == json::Type::String ? parse_goal_derivation(d.text) : std::nullopt;
        if (!parsed)
            bad("has an unknown goal derivation");
        o.goal_derivations.insert(*parsed);
    }
    o.history = bool_of(v, "history");
    o.history_actions = bool_of(v, "history_actions");
    const Value& steps = *v.get("history_max_steps");
    if (steps.type == json::Type::Int)
        o.history_max_steps = u32_of(v, "history_max_steps");
    else if (steps.type != json::Type::Null)
        bad("has a 'history_max_steps' of the wrong type");
    o.history_order = bool_of(v, "history_order");
    o.include_actions = bool_of(v, "include_actions");
    o.include_derived = parse_enum<DerivedRelations>(v, "include_derived", parse_derived_relations);
    o.include_numeric = bool_of(v, "include_numeric");
    o.include_static = bool_of(v, "include_static");
    o.max_goal_level = u32_of(v, "max_goal_level");
    o.nullary = parse_enum<Nullary>(v, "nullary", parse_nullary);
    o.predicate_virtual_nodes = bool_of(v, "predicate_virtual_nodes");
    o.repeated_literals = parse_enum<RepeatedLiterals>(v, "repeated_literals", parse_repeated_literals);
    for (const Value& t : member(v, "target_sources", json::Type::Array).items)
    {
        const auto parsed = t.type == json::Type::String ? parse_target_source(t.text) : std::nullopt;
        if (!parsed)
            bad("has an unknown target source");
        o.targets.insert(*parsed);
    }
    return o;
}
}  // namespace

EncodingSpec EncodingSpec::from_canonical(std::string_view canonical)
{
    const Value root = json::parse(canonical);
    only_keys(root, {"collections", "format", "inputs", "operators", "preset", "relations"}, "the definition");
    if (int_of(root, "format") != k_spec_format)
        bad("is of format " + std::to_string(int_of(root, "format")) + ", this build reads format " +
            std::to_string(k_spec_format));
    const Value* preset = root.get("preset");
    if (!preset)
        bad("has no 'preset'");
    EncodingSpec spec = preset->type == json::Type::Null ? EncodingSpec() : from_legacy(read_preset(*preset));

    std::map<std::string, SpecHandle, std::less<>> inputs;
    std::map<std::string, Field, std::less<>> fields;  // "<input>.<field>"
    for (const Value& in : member(root, "inputs", json::Type::Array).items)
    {
        only_keys(in, {"arity", "dtype", "fields", "keep_last", "kind", "name", "optional", "universe"}, "an input");
        const std::string name = text_of(in, "name");
        const std::string kind = text_of(in, "kind");
        const bool optional = bool_of(in, "optional");
        if (kind == "state_words")
        {
            if (text_of(in, "universe") != "fluent")
                bad("has a state-words input of an unknown universe");
            inputs.emplace(name, spec.state_words(name, optional));
        }
        else if (kind == "object_rows")
        {
            if (text_of(in, "dtype") != "int32")
                bad("has object rows of an unknown dtype");
            inputs.emplace(name, spec.object_rows(name, u32_of(in, "arity"), optional));
        }
        else if (kind == "sequence")
        {
            const Sequence sequence = spec.sequence(name, u32_of(in, "keep_last"), optional);
            for (const Value& f : member(in, "fields", json::Type::Array).items)
            {
                only_keys(f, {"name", "type"}, "a field");
                if (text_of(f, "type") != "int32")
                    bad("has a field of an unknown type");
                fields.emplace(name + "." + text_of(f, "name"), sequence.field(text_of(f, "name")));
            }
            inputs.emplace(name, sequence);
        }
        else
            bad("has an input of unknown kind '" + kind + "'");
    }
    auto input_named = [&](const std::string& name) -> const SpecHandle&
    {
        const auto it = inputs.find(name);
        if (it == inputs.end())
            bad("refers to an undeclared input '" + name + "'");
        return it->second;
    };
    // operators refer only to earlier ones: a reference to a later operator is cyclic or dangling
    std::vector<SpecHandle> operators;
    const Value& ops = member(root, "operators", json::Type::Array);
    for (u32 k = 0; k < ops.items.size(); ++k)
    {
        const Value& op = ops.items[k];
        only_keys(op, {"a", "arity", "b", "input", "kind", "left", "multiplicity", "op", "order", "predicate", "right"},
                  "an operator");
        const auto earlier = [&](std::string_view key) -> const SpecHandle&
        {
            const u32 at = u32_of(op, key);
            if (at >= k)
                bad("has operator " + std::to_string(k) + " reading operator " + std::to_string(at) +
                    ", which does not precede it (a cyclic or dangling dependency)");
            return operators[at];
        };
        const std::string name = text_of(op, "op");
        std::optional<SpecOp> code;
        for (SpecOp candidate : {SpecOp::StateFacts, SpecOp::InputFacts, SpecOp::Difference, SpecOp::Intersection,
                                 SpecOp::Rows, SpecOp::Items, SpecOp::Pairs})
            if (to_string(candidate) == name)
                code = candidate;
        if (!code)
            bad("has an operator of unknown kind '" + name + "'");
        const auto [order, multiplicity] = order_of(*code);
        if (text_of(op, "order") != order || text_of(op, "multiplicity") != multiplicity)
            bad("has a " + name + " operator whose order or multiplicity is not its operator's");
        switch (*code)
        {
        case SpecOp::StateFacts:
        {
            std::optional<PredicateKind> kind;
            const Value* k = op.get("kind");
            if (!k)
                bad("has a state_facts operator without 'kind'");
            if (k->type == json::Type::String)
            {
                kind = parse_kind(k->text);
                if (!kind)
                    bad("has an unknown predicate kind '" + k->text + "'");
            }
            else if (k->type != json::Type::Null)
                bad("has a 'kind' of the wrong type");
            operators.push_back(spec.facts(text_of(op, "predicate"), u32_of(op, "arity"), kind));
            break;
        }
        case SpecOp::InputFacts:
        {
            const SpecHandle& in = input_named(text_of(op, "input"));
            if (in.spec().m_state->at(in.m_node).input_kind != InputKind::StateWords)
                bad("reads the facts of an input that is not state words");
            operators.push_back(StateWords(in.m_state, in.m_node).facts(text_of(op, "predicate"), u32_of(op, "arity")));
            break;
        }
        case SpecOp::Difference:
        case SpecOp::Intersection:
        {
            const SpecHandle& a = earlier("a");
            const SpecHandle& b = earlier("b");
            if (a.kind() != HandleKind::View || b.kind() != HandleKind::View ||
                !is_mask(a.m_state->at(a.m_node)) || !is_mask(b.m_state->at(b.m_node)))
                bad("combines operators that are not masks");
            const Facts fa(a.m_state, a.m_node), fb(b.m_state, b.m_node);
            operators.push_back(*code == SpecOp::Difference ? fa - fb : fa & fb);
            break;
        }
        case SpecOp::Rows:
        case SpecOp::Items:
        {
            const SpecHandle& in = input_named(text_of(op, "input"));
            const InputKind want = *code == SpecOp::Rows ? InputKind::ObjectRows : InputKind::Sequence;
            if (in.m_state->at(in.m_node).input_kind != want)
                bad("has a " + name + " operator over an input of another kind");
            operators.push_back(in);
            break;
        }
        case SpecOp::Pairs:
        {
            const SpecHandle& in = input_named(text_of(op, "input"));
            if (in.m_state->at(in.m_node).input_kind != InputKind::Sequence)
                bad("has pairs of an input that is not a sequence");
            operators.push_back(Sequence(in.m_state, in.m_node).pairs(u32_of(op, "left"), u32_of(op, "right")));
            break;
        }
        }
    }
    std::map<std::string, Collection, std::less<>> collections;
    for (const Value& c : member(root, "collections", json::Type::Array).items)
    {
        only_keys(c, {"fields", "input", "name", "ref"}, "a collection");
        const std::string input = text_of(c, "input");
        const SpecHandle& in = input_named(input);
        if (in.m_state->at(in.m_node).input_kind != InputKind::Sequence)
            bad("has a collection over an input that is not a sequence");
        if (text_of(c, "ref") != "source_index")
            bad("has a collection with an unknown entity reference");
        const Sequence sequence(in.m_state, in.m_node);
        std::vector<std::pair<std::string, Field>> exported;
        for (const Value& f : member(c, "fields", json::Type::Array).items)
        {
            only_keys(f, {"field", "name"}, "a collection field");
            const auto it = fields.find(input + "." + text_of(f, "field"));
            if (it == fields.end())
                bad("exports an undeclared field '" + text_of(f, "field") + "' of '" + input + "'");
            exported.emplace_back(text_of(f, "name"), it->second);
        }
        const std::string name = text_of(c, "name");
        collections.emplace(name, spec.entities(name, sequence, sequence.source_index(), exported));
    }
    for (const Value& r : member(root, "relations", json::Type::Array).items)
    {
        only_keys(r, {"name", "producer", "slots"}, "a relation");
        const u32 producer = u32_of(r, "producer");
        if (producer >= operators.size())
            bad("has a relation whose producer is not an operator");
        const SpecHandle& each = operators[producer];
        const SpecNode& source = each.m_state->at(each.m_node);
        Slots slots(spec.m_state, {});
        for (const Value& s : member(r, "slots", json::Type::Array).items)
        {
            only_keys(s, {"collection", "column", "kind", "position"}, "a slot");
            const std::string kind = text_of(s, "kind");
            if (kind == "object")
            {
                const u32 column = u32_of(s, "column");
                if (column >= source.arity)
                    bad("has an object slot past its source's objects");
                slots = slots + Slots(spec.m_state, {{ProjectionKind::Object, each.m_node, column, 0, Position::Item}});
            }
            else if (kind == "entity")
            {
                const auto c = collections.find(text_of(s, "collection"));
                if (c == collections.end())
                    bad("refers to an undeclared collection '" + text_of(s, "collection") + "'");
                const std::string position = text_of(s, "position");
                std::optional<PositionRef> at;
                if (position == "item" && source.kind == HandleKind::Input)
                    at = Sequence(each.m_state, each.m_node).item();
                else if ((position == "left" || position == "right") && source.kind == HandleKind::View &&
                         source.op == SpecOp::Pairs)
                {
                    const Pairs p(each.m_state, each.m_node);
                    at = position == "left" ? p.left() : p.right();
                }
                if (!at)
                    bad("has an entity slot at a position its source does not have");
                slots = slots + c->second[*at];
            }
            else
                bad("has a slot of unknown kind '" + kind + "'");
        }
        spec.relation(text_of(r, "name"), each, slots);
    }
    spec.freeze();
    return spec;
}
}
