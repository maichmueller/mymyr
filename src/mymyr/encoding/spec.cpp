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
    case SpecOp::ItemLiterals: return {"time_then_slot", "list"};
    case SpecOp::ItemActions: return {"time", "list"};
    }
    return {};
}

std::string_view token_text(NameToken::Kind kind)
{
    switch (kind)
    {
    case NameToken::Kind::Text: return "text";
    case NameToken::Kind::Name: return "name";
    case NameToken::Kind::QualifiedName: return "qualified_name";
    case NameToken::Kind::Arity: return "arity";
    }
    return "";
}

/// The key of a predicate family: the filter's choices.
std::string family_key(FamilyKind kind, const PredicateFilter& f)
{
    if (kind == FamilyKind::Actions)
        return "each_normalized_action_family()";
    std::string key = "each_domain_predicate(";
    bool first = true;
    for (const auto& [on, name] : {std::pair{f.static_predicates, "static"}, std::pair{f.fluent, "fluent"},
                                   std::pair{f.derived, "derived"}, std::pair{f.equality, "equality"},
                                   std::pair{f.compiled, "compiled"}, std::pair{f.types, "types"}})
        if (on)
        {
            key += first ? "" : ",";
            key += name;
            first = false;
        }
    return key + ")";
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
    case FieldType::SignedMasks: return "signed_atom_masks";
    case FieldType::TaggedBinding: return "tagged_binding";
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
    case SpecOp::ItemLiterals: return "item_literals";
    case SpecOp::ItemActions: return "item_actions";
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
    case HandleKind::Family: return "family";
    }
    return "";
}

std::string_view to_string(FamilyKind kind) noexcept
{
    return kind == FamilyKind::Predicates ? "predicates" : "actions";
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
    std::string name;                        // inputs, fields, collections, relations; the predicate of a mask (empty
                                             // for a family's)
    std::string key;
    u32 arity = 0;                           // masks (0 for a family's), object rows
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
    u32 field = k_none;                      // item views: the field node
    u32 family = k_none;                     // masks and item views: the family node, if any
    i32 sign = 0;                            // item literals
    FamilyKind family_kind = FamilyKind::Predicates;  // families
    PredicateFilter filter;                  // predicate families
    std::vector<NameToken> name_template;    // relations over a family
    std::string target;                      // relations: the target group of their per-tuple targets
    bool history = false;                    // the collection of a preset's history steps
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

/// Whether the node is a view over the items of a sequence's field (ItemLiterals, ItemActions).
bool is_item_view(const SpecNode& node)
{
    return node.kind == HandleKind::View && (node.op == SpecOp::ItemLiterals || node.op == SpecOp::ItemActions);
}

/// Whether the node is a view over the members of a family: the facts of a predicate family, the literals of one, the
/// actions of an action family.
bool is_family_view(const SpecNode& node)
{
    return (is_mask(node) || is_item_view(node)) && node.family != k_none;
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

/// The attributes of the host, device and JAX batches with a name a collection's array could take (`<a>_<b>`, apart from
/// k_batch_names): a collection array of that name would be shadowed by the attribute, or would shadow it.
constexpr std::array<std::string_view, 11> k_batch_attributes = {
    "array_names", "as_dict",           "device_graphs",   "device_sizes", "device_static_sizes", "from_arrays",
    "from_call",   "implicit_entities", "nbytes_by_array", "tree_flatten", "tree_unflatten"};

/// The built-in names of a table that a definition on `preset` cannot take: those its schema lists.
std::span<const std::string_view> listed(std::span<const std::string_view> names, u32 basic,
                                         const std::optional<FlatOptions>& preset)
{
    return preset && has_goal_parts(*preset) ? names : names.first(basic);
}

void check_collection_name(std::string_view name, const std::optional<FlatOptions>& preset)
{
    if (!is_identifier(name))
        invalid("a collection's name is an identifier (it names the collection's outputs), not " + quoted(name));
    for (std::string_view builtin : listed(k_entity_role_names, k_basic_entity_roles, preset))
        if (name == builtin)
            invalid("the collection name " + quoted(name) + " is the name of a built-in entity role");
    for (std::string_view builtin : listed(k_slot_role_names, k_basic_slot_roles, preset))
        if (std::string(name) + "_slot" == builtin)
            invalid("the collection name " + quoted(name) + " gives the name of a built-in slot role");
    for (std::string_view suffix : {"_offsets", "_entity"})
        if (std::ranges::find(k_batch_names, std::string(name) + std::string(suffix)) != k_batch_names.end())
            invalid("the collection name " + quoted(name) + " gives the output " + std::string(name) +
                    std::string(suffix) + ", an array of every batch");
}

/// The arrays of the collection node `node` (SpecProgram::Collection::arrays), each with what writes it.
std::vector<std::pair<std::string, std::string>> collection_outputs(const SpecNode& node)
{
    const std::string c = "collection " + quoted(node.name);
    std::vector<std::pair<std::string, std::string>> out{{node.name + "_offsets", "the offsets of " + c},
                                                         {node.name + "_entity", "the entity ids of " + c}};
    for (const auto& [field, id] : node.fields)
        out.emplace_back(node.name + "_" + field, "the field " + quoted(field) + " of " + c);
    return out;
}

/// Refuses the collection node `node` if one of its arrays has the name of an array of every batch or of an array of
/// another collection of `state`: every array of a batch has a name of its own.
void check_collection_outputs(const SpecState& state, const SpecNode& node)
{
    const std::vector<std::pair<std::string, std::string>> mine = collection_outputs(node);
    for (const auto& [array, owner] : mine)
    {
        if (std::ranges::find(k_batch_names, array) != k_batch_names.end())
            invalid(owner + " gives the output " + array + ", an array of every batch");
        if (std::ranges::find(k_batch_attributes, array) != k_batch_attributes.end())
            invalid("two arrays are named " + quoted(array) + ": " + owner + " and the batch's own " + array +
                    "; rename the collection or its field");
    }
    for (const SpecNode& other : state.nodes)
    {
        if (other.kind != HandleKind::Collection)
            continue;
        for (const auto& [array, owner] : collection_outputs(other))
            for (const auto& [own, own_owner] : mine)
                if (array == own)
                    invalid("two arrays are named " + quoted(array) + ": " + own_owner + " and " + owner +
                            "; rename one of them");
    }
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
std::optional<FieldType> SpecHandle::field_type() const
{
    const SpecNode& node = m_state->at(m_node);
    return node.kind == HandleKind::Field ? std::optional(node.type) : std::nullopt;
}
std::optional<FamilyKind> SpecHandle::family_kind() const
{
    const SpecNode& node = m_state->at(m_node);
    return node.kind == HandleKind::Family ? std::optional(node.family_kind) : std::nullopt;
}
const std::string& SpecHandle::key() const { return m_state->at(m_node).key; }
EncodingSpec SpecHandle::spec() const { return EncodingSpec(m_state); }

namespace
{
/// The program of a frozen definition, null for an open one (or no definition).
std::shared_ptr<const SpecProgram> frozen_program(const std::shared_ptr<detail::SpecState>& state)
{
    if (!state)
        return nullptr;
    std::lock_guard lock(state->mutex);
    return state->program;
}

/// Whether two definitions are equal: the same one, or two frozen ones with the same canonical form.
bool equal_definitions(const std::shared_ptr<detail::SpecState>& a, const std::shared_ptr<detail::SpecState>& b)
{
    if (a == b)
        return true;
    const auto pa = frozen_program(a), pb = frozen_program(b);
    return pa && pb && pa->fingerprint == pb->fingerprint && pa->canonical == pb->canonical;
}
}  // namespace

bool operator==(const SpecHandle& a, const SpecHandle& b) noexcept
{
    if (a.m_state == b.m_state)
        return a.m_node == b.m_node;
    if (!equal_definitions(a.m_state, b.m_state))
        return false;
    const SpecNode& x = a.m_state->at(a.m_node);
    const SpecNode& y = b.m_state->at(b.m_node);
    return x.kind == y.kind && x.key == y.key;
}

bool operator==(const EncodingSpec& a, const EncodingSpec& b) noexcept
{
    return equal_definitions(a.m_state, b.m_state);
}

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

PredicateRef::PredicateRef(std::string_view name, u32 arity) : m_name(name), m_arity(arity)
{
    if (name.empty())
        invalid("a predicate name is not empty");
}

PredicateRef::PredicateRef(const PredicateFamily& family) : m_state(family.m_state), m_family(family.m_node)
{
    if (!m_state)
        invalid("the predicate family is an empty handle");
}

const std::string& Facts::predicate() const { return m_state->at(m_node).name; }
u32 Facts::arity() const { return m_state->at(m_node).arity; }

std::optional<PredicateFamily> Facts::family() const
{
    const u32 family = m_state->at(m_node).family;
    return family == k_none ? std::nullopt : std::optional(PredicateFamily(m_state, family));
}

Slots Facts::objects() const
{
    std::vector<Slots::Term> terms;
    if (m_state->at(m_node).family != k_none)
        terms.push_back({ProjectionKind::Arguments, m_node, 0, 0, Position::Item});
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
    if (x.family != y.family)
        invalid("the masks " + x.key + " and " + y.key + " are over different predicates: a mask difference or "
                "intersection needs the same predicate, slot universe and row instance, and the facts of a predicate "
                "family combine with the facts of the same family, member by member");
    if (x.name != y.name || x.arity != y.arity)
        invalid("the masks " + x.key + " and " + y.key + " are over different predicates: a mask difference or "
                "intersection needs the same predicate, slot universe and row instance");
    if (x.family != k_none && state->at(x.family).filter.static_predicates)
        invalid("the facts of static predicates are rows, not masks over slots: " + x.key + symbol + y.key +
                " needs a family without static predicates (each_domain_predicate with static off)");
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
    node.family = x.family;
    node.a = a;
    node.b = b;
    node.key = "(" + x.key + symbol + y.key + ")";
    return Facts(state, state->add(std::move(node), false));
}

Facts Facts::operator-(const Facts& other) const { return combine(other, SpecOp::Difference); }
Facts Facts::operator&(const Facts& other) const { return combine(other, SpecOp::Intersection); }

namespace
{
/// The predicate of a view's key: `name/arity`, or the key of the family `family`.
std::string predicate_key(const SpecState& state, const PredicateRef& predicate, u32 family)
{
    return predicate.is_family() ? state.at(family).key : predicate.name() + "/" + std::to_string(predicate.arity());
}
}  // namespace

Facts StateWords::facts(const PredicateRef& predicate) const
{
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::InputFacts;
    node.name = predicate.name();
    node.arity = predicate.arity();
    node.input = m_node;
    if (predicate.is_family())
    {
        same_definition(m_state, predicate.m_state, "the predicate family");
        const PredicateFilter& filter = m_state->at(predicate.m_family).filter;
        if (filter.static_predicates || filter.derived)
            invalid("state words hold fluent slots: the facts of a family in " + quoted(m_state->at(m_node).name) +
                    " are of a family of fluent predicates (each_domain_predicate with static and derived off), not "
                    "of " + m_state->at(predicate.m_family).key);
        node.family = predicate.m_family;
    }
    node.key = m_state->at(m_node).name + ".facts(" + predicate_key(*m_state, predicate, node.family) + ")";
    std::lock_guard lock(m_state->mutex);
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
    if (!is_identifier(name) || name == "offsets" || name == "entity" || is_sequence_control_name(name))
        invalid("a field's name is an identifier other than 'offsets', 'entity', 'count', 'head' and 'objects', not " +
                quoted(name));
    const std::string key = m_state->at(m_node).name + "." + std::string(name);
    std::lock_guard lock(m_state->mutex);
    const auto found = m_state->by_key.find(std::pair{HandleKind::Field, key});
    if (found != m_state->by_key.end())
    {
        if (m_state->at(found->second).type != type)
            invalid("the field " + quoted(key) + " is declared with another type");
        return Field(m_state, found->second);
    }
    if (type != FieldType::I32)
        for (const SpecNode& other : m_state->nodes)
            if (other.kind == HandleKind::Field && other.input == m_node && other.type == type)
                invalid("the sequence " + quoted(m_state->at(m_node).name) + " already has the " +
                        std::string(to_string(type)) + " field " + quoted(other.name) + ": one per sequence");
    SpecNode node;
    node.kind = HandleKind::Field;
    node.name = name;
    node.key = key;
    node.input = m_node;
    node.type = type;
    return Field(m_state, m_state->add(std::move(node), true));
}

SignedMasks Sequence::signed_atom_masks(std::string_view name) const
{
    const Field f = field(name, FieldType::SignedMasks);
    return SignedMasks(f.m_state, f.m_node);
}

TaggedBindings Sequence::tagged_bindings(std::string_view name) const
{
    const Field f = field(name, FieldType::TaggedBinding);
    return TaggedBindings(f.m_state, f.m_node);
}

Pairs Sequence::pairs(u32 left, u32 right) const
{
    const SpecNode& sequence = m_state->at(m_node);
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

// ------------------------------------------------------------------------------------------------ name templates

NameTemplate::NameTemplate(std::string_view text)
{
    if (!text.empty())
        m_tokens.push_back({NameToken::Kind::Text, std::string(text)});
}

NameTemplate::NameTemplate(std::shared_ptr<detail::SpecState> state, u32 family, NameToken::Kind kind)
    : m_state(std::move(state)), m_family(family), m_tokens{{kind, {}}}
{
}

NameTemplate NameTemplate::operator+(const NameTemplate& other) const
{
    if (m_state && other.m_state && (m_state != other.m_state || m_family != other.m_family))
        invalid("a name template has the tokens of one family of one definition");
    NameTemplate out = *this;
    if (!out.m_state)
    {
        out.m_state = other.m_state;
        out.m_family = other.m_family;
    }
    for (const NameToken& token : other.m_tokens)
        if (token.kind == NameToken::Kind::Text && !out.m_tokens.empty() &&
            out.m_tokens.back().kind == NameToken::Kind::Text)
            out.m_tokens.back().text += token.text;
        else
            out.m_tokens.push_back(token);
    return out;
}

bool NameTemplate::parameterized() const noexcept
{
    return std::ranges::any_of(m_tokens, [](const NameToken& t) { return t.kind != NameToken::Kind::Text; });
}

std::string NameTemplate::text() const
{
    std::string out;
    for (const NameToken& token : m_tokens)
        out += token.kind == NameToken::Kind::Text ? token.text : "{" + std::string(token_text(token.kind)) + "}";
    return out;
}

NameTemplate PredicateFamily::name() const { return NameTemplate(m_state, m_node, NameToken::Kind::Name); }
NameTemplate PredicateFamily::arity() const { return NameTemplate(m_state, m_node, NameToken::Kind::Arity); }
const PredicateFilter& PredicateFamily::filter() const { return m_state->at(m_node).filter; }
NameTemplate ActionFamily::name() const { return NameTemplate(m_state, m_node, NameToken::Kind::Name); }
NameTemplate ActionFamily::qualified_name() const
{
    return NameTemplate(m_state, m_node, NameToken::Kind::QualifiedName);
}
NameTemplate ActionFamily::arity() const { return NameTemplate(m_state, m_node, NameToken::Kind::Arity); }

// ------------------------------------------------------------------------------------------------ item views

namespace
{
std::string sign_text(i32 sign) { return sign > 0 ? "+" : "-"; }
}  // namespace

ItemFacts SignedMasks::facts(const PredicateRef& predicate, i32 sign) const
{
    if (predicate.is_family())
        same_definition(m_state, predicate.m_state, "the predicate family");
    if (sign != 1 && sign != -1)
        invalid("the sign of a literal is +1 or -1, not " + std::to_string(sign));
    const SpecNode& field = m_state->at(m_node);
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::ItemLiterals;
    node.input = field.input;
    node.field = m_node;
    node.name = predicate.name();
    node.arity = predicate.arity();
    if (predicate.is_family())
        node.family = predicate.m_family;
    node.sign = sign;
    node.key = field.key + ".facts(" + predicate_key(*m_state, predicate, node.family) + ", " + sign_text(sign) + ")";
    std::lock_guard lock(m_state->mutex);
    return ItemFacts(m_state, m_state->add(std::move(node), false));
}

ItemBindings TaggedBindings::bindings(const ActionFamily& actions) const
{
    same_definition(m_state, actions.m_state, "the action family");
    const SpecNode& field = m_state->at(m_node);
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::ItemActions;
    node.input = field.input;
    node.field = m_node;
    node.family = actions.m_node;
    node.key = field.key + ".bindings(" + m_state->at(actions.m_node).key + ")";
    std::lock_guard lock(m_state->mutex);
    return ItemBindings(m_state, m_state->add(std::move(node), false));
}

ItemBindings TaggedBindings::bindings(std::string_view action, u32 arity) const
{
    if (action.empty())
        invalid("an action schema name is not empty");
    const SpecNode& field = m_state->at(m_node);
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::ItemActions;
    node.input = field.input;
    node.field = m_node;
    node.name = action;
    node.arity = arity;
    node.key = field.key + ".bindings(" + std::string(action) + "/" + std::to_string(arity) + ")";
    std::lock_guard lock(m_state->mutex);
    return ItemBindings(m_state, m_state->add(std::move(node), false));
}

PositionRef ItemFacts::item() const { return PositionRef(m_state, m_node, Position::Item); }
i32 ItemFacts::sign() const { return m_state->at(m_node).sign; }
PositionRef ItemBindings::item() const { return PositionRef(m_state, m_node, Position::Item); }

void RelationHandle::prepend_tuple_target(std::string_view group, std::string_view ref) const
{
    if (ref != "graph_major_tuple")
        invalid("a per-tuple target refers to its tuple by its graph-major ordinal: ref 'graph_major_tuple', not " +
                quoted(ref));
    if (!is_identifier(group))
        invalid("a target group's name is an identifier, not " + quoted(group));
    for (std::string_view builtin : listed(k_target_group_names, k_basic_target_groups, m_state->preset))
        if (group == builtin && group != "history")
            invalid("the target group " + quoted(group) + " is a built-in group of the preset: per-tuple targets "
                    "take 'history' or a group of the definition");
    std::lock_guard lock(m_state->mutex);
    m_state->require_open();
    SpecNode& node = m_state->nodes.at(m_node);
    if (!node.target.empty())
        invalid("the relation " + quoted(node.name) + " already has per-tuple targets (group " + quoted(node.target) +
                ")");
    if (!is_item_view(m_state->at(node.each)))
        invalid("the relation " + quoted(node.name) + " is not over the literals or actions of a sequence's items: "
                "per-tuple targets are for those relations");
    node.target = group;
}

Slots Collection::operator[](const PositionRef& position) const
{
    same_definition(m_state, position.m_state, "the position");
    const SpecNode& collection = m_state->at(m_node);
    const SpecNode& at = m_state->at(position.m_node);
    // the item of a sequence is the sequence itself; a pair's side and an item view's item are of the view's input
    const u32 sequence =
        position.position() == Position::Item && at.kind == HandleKind::Input ? position.m_node : at.input;
    if (sequence != collection.each)
        invalid("the collection " + quoted(collection.name) + " has the entities of the items of " +
                quoted(m_state->at(collection.each).name) + ", not of " + quoted(m_state->at(sequence).name) +
                ": a wrong entity collection");
    return Slots(m_state, {{ProjectionKind::Entity, position.m_node, 0, m_node, position.position()}});
}

// ------------------------------------------------------------------------------------------------ the definition

EncodingSpec::EncodingSpec() : m_state(std::make_shared<SpecState>()) {}

EncodingSpec EncodingSpec::preset(const FlatOptions& options)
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

Facts EncodingSpec::facts(const PredicateRef& predicate, std::optional<PredicateKind> kind)
{
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::StateFacts;
    node.name = predicate.name();
    node.arity = predicate.arity();
    node.pkind = kind;
    if (predicate.is_family())
    {
        same_definition(m_state, predicate.m_state, "the predicate family");
        if (kind)
            invalid("the members of " + m_state->at(predicate.m_family).key + " have the kinds its filter selects: "
                    "the facts of a family take no kind");
        node.family = predicate.m_family;
    }
    node.key = "state.facts(" + predicate_key(*m_state, predicate, node.family) +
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
    check_collection_name(name, m_state->preset);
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
        node.fields.emplace_back(field_name, field.m_node);
    }
    std::lock_guard lock(m_state->mutex);
    m_state->require_open();
    if (m_state->by_key.contains(std::pair{HandleKind::Collection, node.key}))
        invalid("the definition already has the collection " + quoted(node.key));
    check_collection_outputs(*m_state, node);
    return Collection(m_state, m_state->add(std::move(node), true));
}

PredicateFamily EncodingSpec::each_domain_predicate(const PredicateFilter& filter)
{
    SpecNode node;
    node.kind = HandleKind::Family;
    node.family_kind = FamilyKind::Predicates;
    node.filter = filter;
    node.key = family_key(FamilyKind::Predicates, filter);
    std::lock_guard lock(m_state->mutex);
    return PredicateFamily(m_state, m_state->add(std::move(node), false));
}

ActionFamily EncodingSpec::each_normalized_action_family()
{
    SpecNode node;
    node.kind = HandleKind::Family;
    node.family_kind = FamilyKind::Actions;
    node.key = family_key(FamilyKind::Actions, {});
    std::lock_guard lock(m_state->mutex);
    return ActionFamily(m_state, m_state->add(std::move(node), false));
}

Slots EncodingSpec::predicate_slots(const ItemFacts& rows) const
{
    same_definition(m_state, rows.m_state, "the literals of the predicate slots");
    return Slots(m_state, {{ProjectionKind::PredicateSlots, rows.m_node, 0, 0, Position::Item}});
}

Slots EncodingSpec::binding_slots(const ItemBindings& rows) const
{
    same_definition(m_state, rows.m_state, "the actions of the binding slots");
    return Slots(m_state, {{ProjectionKind::BindingSlots, rows.m_node, 0, 0, Position::Item}});
}

RelationHandle EncodingSpec::relation(const NameTemplate& name_template, const SpecHandle& each, const Slots& slots)
{
    const std::string name = name_template.text();
    same_definition(m_state, each.m_state, "the source of relation " + quoted(name));
    if (slots.m_state)
        same_definition(m_state, slots.m_state, "a slot of relation " + quoted(name));
    if (name_template.m_state)
        same_definition(m_state, name_template.m_state, "the name template of relation " + quoted(name));
    if (name.empty())
        invalid("a relation's name is not empty");
    const SpecNode& source = m_state->at(each.m_node);
    const bool rows = source.kind == HandleKind::Input && source.input_kind == InputKind::ObjectRows;
    const bool items = source.kind == HandleKind::Input && source.input_kind == InputKind::Sequence;
    const bool pairs = source.kind == HandleKind::View && source.op == SpecOp::Pairs;
    const bool item_view = is_item_view(source);
    if (!is_mask(source) && !rows && !items && !pairs && !item_view)
        invalid("the source of relation " + quoted(name) +
                " is a mask of facts, an object-rows input, a sequence, pairs of a sequence, or the literals or "
                "actions of a sequence's items, not " + source.key);
    const bool family = is_family_view(source);
    if (family && (!name_template.parameterized() || name_template.m_family != source.family))
        invalid("relation " + quoted(name) + " is declared for every member of " + m_state->at(source.family).key +
                ": its name is a template with a token of that family (its name or qualified name)");
    if (!family && name_template.parameterized())
        invalid("relation " + quoted(name) + " has a name template, but its source " + source.key +
                " is not a family's view");
    if (family)
    {
        const bool named = std::ranges::any_of(name_template.tokens(), [](const NameToken& t)
                                               { return t.kind == NameToken::Kind::Name ||
                                                        t.kind == NameToken::Kind::QualifiedName; });
        const bool qualified = std::ranges::any_of(
            name_template.tokens(), [](const NameToken& t) { return t.kind == NameToken::Kind::QualifiedName; });
        if (!named)
            invalid("relation " + quoted(name) + " names the members of " + m_state->at(source.family).key +
                    " without their names: its template needs {name} or {qualified_name}");
        if (qualified && m_state->at(source.family).family_kind != FamilyKind::Actions)
            invalid("relation " + quoted(name) + ": a qualified name is a token of an action family");
    }
    u32 groups = 0, arguments = 0;
    for (const Slots::Term& term : slots.terms())
    {
        const SpecNode& of = m_state->at(term.source);
        if (term.kind == ProjectionKind::Arguments)
        {
            // the facts of a family's member have its arguments: the source's and an aligned mask's (the same family)
            if (!(is_mask(source) && family && is_mask(of) && of.family == source.family))
                invalid("relation " + quoted(name) + ": the objects of " + of.key + " are not the objects of its items (" +
                        source.key + "): an invalid projection");
            ++arguments;
            continue;
        }
        if (term.kind == ProjectionKind::PredicateSlots || term.kind == ProjectionKind::BindingSlots)
        {
            const SpecOp want = term.kind == ProjectionKind::PredicateSlots ? SpecOp::ItemLiterals : SpecOp::ItemActions;
            if (term.source != each.m_node || source.op != want)
                invalid("relation " + quoted(name) + ": the " +
                        (want == SpecOp::ItemLiterals ? "predicate slots of " : "binding slots of ") + of.key +
                        " are slots of a relation over those " +
                        (want == SpecOp::ItemLiterals ? "literals" : "actions") + ", not over " + source.key +
                        ": an invalid projection");
            ++groups;
            continue;
        }
        if (item_view && term.kind == ProjectionKind::Object)
            invalid("relation " + quoted(name) + ": the objects of a literal or an action of " + source.key +
                    " are its predicate or binding slots (predicate_slots, binding_slots): an invalid projection");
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
    if (groups > 1)
        invalid("relation " + quoted(name) + " has the predicate or binding slots of its items twice");
    if (item_view && groups == 0)
        invalid("relation " + quoted(name) + " over " + source.key + " needs the " +
                (source.op == SpecOp::ItemLiterals ? "predicate slots (predicate_slots)" : "binding slots (binding_slots)") +
                " of its items");
    if (family && is_mask(source) && arguments == 0)
        invalid("relation " + quoted(name) + " over the facts of " + m_state->at(source.family).key +
                " needs the objects of its facts (objects): each member's relation has a slot per argument");
    if (slots.terms().empty() && !(is_mask(source) && source.arity == 0 && !family))
        invalid("relation " + quoted(name) + " has no slot: only the facts of a nullary predicate (at most one tuple "
                "per graph) make a relation without slots");
    SpecNode node;
    node.kind = HandleKind::Relation;
    node.name = name;
    node.key = name;
    node.each = each.m_node;
    node.slots = slots.terms();
    if (family)
        node.name_template = name_template.tokens();
    std::lock_guard lock(m_state->mutex);
    return RelationHandle(m_state, m_state->add(std::move(node), true));
}

// ------------------------------------------------------------------------------------------------ freezing

namespace
{
/// The canonical serialized form of a program: compact JSON with sorted keys.
std::string canonical_text(const SpecProgram& p);
/// The format of the canonical form of a program: the oldest one that says its preset.
u32 text_format(const SpecProgram& p);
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
    // the families the relations' sources range over, by key
    std::vector<u32> families;
    for (u32 id : relations)
    {
        const SpecNode& source = nodes[nodes[id].each];
        if (is_family_view(source) && std::ranges::find(families, source.family) == families.end())
            families.push_back(source.family);
    }
    std::ranges::sort(families, [&](u32 x, u32 y) { return nodes[x].key < nodes[y].key; });
    for (u32 id : families)
    {
        program_index[id] = static_cast<u32>(out->families.size());
        out->families.push_back({nodes[id].family_kind, nodes[id].filter, nodes[id].key});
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
            op.sign = node.sign;
            if (node.field != k_none)
                op.field = program_index[node.field];
            if (node.family != k_none)
                op.family = program_index[node.family];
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
        collection.history = node.history;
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
        relation.name_template = node.name_template;
        relation.target = node.target;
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
    hasher.integer(text_format(*out));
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
    else if constexpr (std::is_same_v<H, SignedMasks>)
        fits = node.kind == HandleKind::Field && node.type == FieldType::SignedMasks, name = "signed atom masks";
    else if constexpr (std::is_same_v<H, TaggedBindings>)
        fits = node.kind == HandleKind::Field && node.type == FieldType::TaggedBinding, name = "tagged bindings";
    else if constexpr (std::is_same_v<H, ItemFacts>)
        fits = node.kind == HandleKind::View && node.op == SpecOp::ItemLiterals, name = "the literals of items";
    else if constexpr (std::is_same_v<H, ItemBindings>)
        fits = node.kind == HandleKind::View && node.op == SpecOp::ItemActions, name = "the actions of items";
    else if constexpr (std::is_same_v<H, PredicateFamily>)
        fits = node.kind == HandleKind::Family && node.family_kind == FamilyKind::Predicates,
        name = "a predicate family";
    else if constexpr (std::is_same_v<H, ActionFamily>)
        fits = node.kind == HandleKind::Family && node.family_kind == FamilyKind::Actions, name = "an action family";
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
template SignedMasks EncodingSpec::typed<SignedMasks>(const SpecHandle&) const;
template TaggedBindings EncodingSpec::typed<TaggedBindings>(const SpecHandle&) const;
template ItemFacts EncodingSpec::typed<ItemFacts>(const SpecHandle&) const;
template ItemBindings EncodingSpec::typed<ItemBindings>(const SpecHandle&) const;
template PredicateFamily EncodingSpec::typed<PredicateFamily>(const SpecHandle&) const;
template ActionFamily EncodingSpec::typed<ActionFamily>(const SpecHandle&) const;

// ------------------------------------------------------------------------------------------------ event logs

EventNames EventNames::history()
{
    EventNames names;
    names.literal = [](const PredicateFamily& p, i32 sign) { return (sign > 0 ? "[+]" : "[-]") + p.name() + "[hist]"; };
    names.action = [](const ActionFamily& a) { return a.qualified_name() + "[hist]"; };
    names.group = "history";
    return names;
}

EventRelations event_relations(EncodingSpec& spec, const Collection& step, const SignedMasks& observed,
                               const std::optional<TaggedBindings>& taken, const EventNames& names, bool targets,
                               const PredicateFilter& predicates)
{
    const PredicateFamily pred = spec.each_domain_predicate(predicates);
    std::optional<RelationHandle> literal[2];
    for (const i32 sign : {1, -1})
    {
        const ItemFacts rows = observed.facts(pred, sign);
        const RelationHandle rel = spec.relation(names.literal(pred, sign), rows,
                                                 EncodingSpec::slots(step[rows.item()], spec.predicate_slots(rows)));
        if (targets)
            rel.prepend_tuple_target(names.group);
        literal[sign > 0 ? 0 : 1] = rel;
    }
    EventRelations out{*literal[0], *literal[1], std::nullopt};
    if (taken)
    {
        const ActionFamily action = spec.each_normalized_action_family();
        const ItemBindings rows = taken->bindings(action);
        const RelationHandle rel = spec.relation(names.action(action), rows,
                                                 EncodingSpec::slots(step[rows.item()], spec.binding_slots(rows)));
        if (targets)
            rel.prepend_tuple_target(names.group);
        out.action = rel;
    }
    return out;
}

EncodingSpec EncodingSpec::preset_history(const FlatOptions& given)
{
    const FlatOptions options = normalized(given);
    if (!options.history)
        invalid("the options have no history: a preset declares history relations only with history=True");
    const bool targets = names_target(options, NodeKind::History);
    if (names_node(options, NodeKind::History) && !targets)
        invalid("the history nodes of declared relations are targets: write targets=(\"history\",)");
    EncodingSpec spec;
    const u32 keep = options.history_max_steps.value_or(0);
    const Sequence steps = spec.sequence("history", keep == 0 ? k_keep_all : keep);
    const Field dt = steps.field("dt");
    const SignedMasks observed = steps.signed_atom_masks("observed");
    std::optional<TaggedBindings> taken;
    if (options.history_actions)
        taken = steps.tagged_bindings("taken");
    // the collection of the steps is the built-in one: its name is the built-in entity role's, which a definition's own
    // collection cannot take
    SpecNode node;
    node.kind = HandleKind::Collection;
    node.name = "history";
    node.key = "history";
    node.each = steps.m_node;
    node.fields.emplace_back("dt", dt.m_node);
    node.history = true;
    const Collection step = [&]
    {
        std::lock_guard lock(spec.m_state->mutex);
        return Collection(spec.m_state, spec.m_state->add(std::move(node), true));
    }();
    // every predicate has history relations, the top types' included
    PredicateFilter filter;
    filter.equality = options.equality;
    filter.compiled = options.include_derived != DerivedRelations::Domain;
    filter.types = true;
    event_relations(spec, step, observed, taken, EventNames::history(), targets, filter);
    if (options.history_order)
    {
        const Pairs next = steps.pairs(0, 1);
        spec.relation("_hist_next_", next, step[next.left()] + step[next.right()]);
    }
    // the preset's nullary policy and predicate virtual nodes decide the predicate and binding slots
    spec.m_state->preset = options;
    spec.freeze();
    return spec;
}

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

SpecProgram::CollectionArrays SpecProgram::Collection::arrays() const
{
    CollectionArrays out{name + "_offsets", name + "_entity", {}};
    out.fields.reserve(fields.size());
    for (const CollectionField& f : fields)
        out.fields.push_back(name + "_" + f.name);
    return out;
}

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

/// Whether format 1 says the nodes and targets of the normalized options: `target_sources` alone, with the nodes that
/// follow from it, and no part of the goals that a previous state decides.
bool in_format_1(const FlatOptions& o)
{
    if (reads_previous(o))
        return false;
    FlatOptions implied = o;
    implied.nodes = std::nullopt;
    const bool goals = names_target(o, NodeKind::Goal) || names_target(o, NodeKind::Subgoal);
    implied.goal_node_in = goals ? GoalNodeIn::Plain : GoalNodeIn::Every;
    if (goals && !o.goal_derivations.contains(GoalDerivation::Plain))
        return false;
    return std::ranges::none_of(o.targets, [](const NodeName& name) { return name.part.has_value(); }) &&
           normalized(implied) == o;
}

u32 text_format(const SpecProgram& p) { return p.preset && !in_format_1(*p.preset) ? k_spec_format : 1; }

void write_names(Writer& w, std::string_view key, const std::vector<NodeName>& names)
{
    w.key(key).begin_array();
    for (const NodeName& name : names)
        w.string(name.str());
    w.end_array();
}

void write_preset(Writer& w, const FlatOptions& o, u32 format)
{
    w.begin_object();
    w.key("equality").boolean(o.equality);
    w.key("goal_derivations").begin_array();
    for (GoalDerivation d : o.goal_derivations.members())
        w.string(to_string(d));
    w.end_array();
    if (format != 1)
        w.key("goal_node_in").string(to_string(o.goal_node_in));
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
    if (format != 1)
        write_names(w, "nodes", *o.nodes);
    w.key("nullary").string(to_string(o.nullary));
    w.key("predicate_virtual_nodes").boolean(o.predicate_virtual_nodes);
    w.key("repeated_literals").string(to_string(o.repeated_literals));
    write_names(w, format == 1 ? "target_sources" : "targets", o.targets);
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
        if (c.history)
            w.key("history").boolean(true);
        w.key("input").string(p.inputs[c.input].name);
        w.key("name").string(c.name);
        w.key("ref").string("source_index");
        w.end_object();
    }
    w.end_array();
    if (!p.families.empty())
    {
        w.key("families").begin_array();
        for (const SpecProgram::Family& f : p.families)
        {
            w.begin_object();
            const bool predicates = f.kind == FamilyKind::Predicates;
            if (predicates)
            {
                w.key("compiled").boolean(f.filter.compiled);
                w.key("derived").boolean(f.filter.derived);
                w.key("equality").boolean(f.filter.equality);
                w.key("fluent").boolean(f.filter.fluent);
            }
            w.key("kind").string(to_string(f.kind));
            if (predicates)
            {
                w.key("static").boolean(f.filter.static_predicates);
                w.key("types").boolean(f.filter.types);
            }
            w.end_object();
        }
        w.end_array();
    }
    const u32 format = text_format(p);
    w.key("format").integer(format);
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
            w.key("keep_last");
            if (in.keep_last == k_keep_all)
                w.null();
            else
                w.integer(in.keep_last);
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
        const bool item = op.op == SpecOp::ItemLiterals || op.op == SpecOp::ItemActions;
        const bool facts = op.op == SpecOp::StateFacts || op.op == SpecOp::InputFacts;
        // a family's operator names its family; the operands of a difference or intersection name it for both
        const bool member = (item || facts) && op.family != k_none;
        const bool concrete = (item || facts) && op.family == k_none;
        if (op.a != k_none)
            w.key("a").integer(op.a);
        if (op.op == SpecOp::ItemActions && concrete)
            w.key("action").string(op.predicate);
        if (concrete)
            w.key("arity").integer(op.arity);
        if (op.b != k_none)
            w.key("b").integer(op.b);
        if (member)
            w.key("family").integer(op.family);
        if (item)
            w.key("field").string(p.inputs[op.input].fields[op.field].name);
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
        if (concrete && op.op != SpecOp::ItemActions)
            w.key("predicate").string(op.predicate);
        if (op.op == SpecOp::Pairs)
            w.key("right").integer(op.right);
        if (op.op == SpecOp::ItemLiterals)
            w.key("sign").integer(op.sign);
        w.end_object();
    }
    w.end_array();
    w.key("preset");
    if (p.preset)
        write_preset(w, *p.preset, format);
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
            else if (s.kind == ProjectionKind::Arguments)
                w.key("kind").string("arguments");
            else if (s.kind == ProjectionKind::Entity)
            {
                w.key("collection").string(p.collections[s.collection].name);
                w.key("kind").string("entity");
                w.key("position").string(to_string(s.position));
            }
            else
                w.key("kind").string(s.kind == ProjectionKind::PredicateSlots ? "predicate_slots" : "binding_slots");
            w.end_object();
        }
        w.end_array();
        if (!r.target.empty())
            w.key("target").string(r.target);
        if (!r.name_template.empty())
        {
            w.key("template").begin_array();
            for (const NameToken& token : r.name_template)
            {
                w.begin_object();
                w.key("kind").string(token_text(token.kind));
                if (token.kind == NameToken::Kind::Text)
                    w.key("text").string(token.text);
                w.end_object();
            }
            w.end_array();
        }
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

std::vector<NodeName> read_names(const Value& v, std::string_view key)
{
    std::vector<NodeName> out;
    for (const Value& t : member(v, key, json::Type::Array).items)
    {
        const auto parsed = t.type == json::Type::String ? NodeName::parse(t.text) : std::nullopt;
        if (!parsed)
            bad("has an unknown name in '" + std::string(key) + "'");
        out.push_back(*parsed);
    }
    return out;
}

FlatOptions read_preset(const Value& v, u32 format)
{
    if (format == 1)
        only_keys(v,
                  {"equality", "goal_derivations", "history", "history_actions", "history_max_steps", "history_order",
                   "include_actions", "include_derived", "include_numeric", "include_static", "max_goal_level",
                   "nullary", "predicate_virtual_nodes", "repeated_literals", "target_sources"},
                  "the preset");
    else
        only_keys(v,
                  {"equality", "goal_derivations", "goal_node_in", "history", "history_actions", "history_max_steps",
                   "history_order", "include_actions", "include_derived", "include_numeric", "include_static",
                   "max_goal_level", "nodes", "nullary", "predicate_virtual_nodes", "repeated_literals", "targets"},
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
    if (format == 1)
    {
        // a target of format 1 is a goal, subgoal, action or history literal with a node of its own
        o.targets = read_names(v, "target_sources");
        for (const NodeName& name : o.targets)
            if (name.part || name.kind == NodeKind::Object)
                bad("has an unknown target source");
        const bool goals = names_target(o, NodeKind::Goal) || names_target(o, NodeKind::Subgoal);
        o.goal_node_in = goals ? GoalNodeIn::Plain : GoalNodeIn::Every;
        return o;
    }
    o.nodes = read_names(v, "nodes");
    o.targets = read_names(v, "targets");
    o.goal_node_in = parse_enum<GoalNodeIn>(v, "goal_node_in", parse_goal_node_in);
    return o;
}
}  // namespace

EncodingSpec EncodingSpec::from_canonical(std::string_view canonical)
{
    const Value root = json::parse(canonical);
    only_keys(root, {"collections", "families", "format", "inputs", "operators", "preset", "relations"},
              "the definition");
    const i64 format = int_of(root, "format");
    if (format < 1 || format > i64{k_spec_format})
        bad("is of format " + std::to_string(format) + ", this build reads the formats 1 to " +
            std::to_string(k_spec_format));
    const Value* preset = root.get("preset");
    if (!preset)
        bad("has no 'preset'");
    EncodingSpec spec = preset->type == json::Type::Null
                            ? EncodingSpec()
                            : EncodingSpec::preset(read_preset(*preset, static_cast<u32>(format)));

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
            const Value* keep = in.get("keep_last");
            if (!keep)
                bad("has a sequence without 'keep_last'");
            const Sequence sequence =
                spec.sequence(name, keep->type == json::Type::Null ? k_keep_all : u32_of(in, "keep_last"), optional);
            for (const Value& f : member(in, "fields", json::Type::Array).items)
            {
                only_keys(f, {"name", "type"}, "a field");
                std::optional<FieldType> type;
                for (FieldType t : {FieldType::I32, FieldType::SignedMasks, FieldType::TaggedBinding})
                    if (to_string(t) == text_of(f, "type"))
                        type = t;
                if (!type)
                    bad("has a field of an unknown type");
                fields.emplace(name + "." + text_of(f, "name"), sequence.field(text_of(f, "name"), *type));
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
    std::vector<SpecHandle> families;
    if (const Value* listed = root.get("families"))
    {
        if (listed->type != json::Type::Array)
            bad("has 'families' of the wrong type");
        for (const Value& f : listed->items)
        {
            const std::string kind = text_of(f, "kind");
            if (kind == "actions")
            {
                only_keys(f, {"kind"}, "an action family");
                families.push_back(spec.each_normalized_action_family());
            }
            else if (kind == "predicates")
            {
                only_keys(f, {"compiled", "derived", "equality", "fluent", "kind", "static", "types"},
                          "a predicate family");
                PredicateFilter filter;
                filter.compiled = bool_of(f, "compiled");
                filter.derived = bool_of(f, "derived");
                filter.equality = bool_of(f, "equality");
                filter.fluent = bool_of(f, "fluent");
                filter.static_predicates = bool_of(f, "static");
                filter.types = bool_of(f, "types");
                families.push_back(spec.each_domain_predicate(filter));
            }
            else
                bad("has a family of unknown kind '" + kind + "'");
        }
    }
    // the field of an item operator, of the type the operator reads
    const auto field_of = [&](const Value& op, FieldType type) -> SpecHandle
    {
        const std::string input = text_of(op, "input");
        const auto it = fields.find(input + "." + text_of(op, "field"));
        if (it == fields.end() || it->second.m_state->at(it->second.m_node).type != type)
            bad("reads the undeclared " + std::string(to_string(type)) + " field '" + text_of(op, "field") + "' of '" +
                input + "'");
        return it->second;
    };
    const auto family_of = [&](const Value& op, FamilyKind kind) -> std::optional<SpecHandle>
    {
        if (!op.get("family"))
            return std::nullopt;
        const u32 at = u32_of(op, "family");
        if (at >= families.size() || families[at].m_state->at(families[at].m_node).family_kind != kind)
            bad("has an operator over a family it does not declare");
        return families[at];
    };
    // operators refer only to earlier ones: a reference to a later operator is cyclic or dangling
    std::vector<SpecHandle> operators;
    const Value& ops = member(root, "operators", json::Type::Array);
    for (u32 k = 0; k < ops.items.size(); ++k)
    {
        const Value& op = ops.items[k];
        only_keys(op, {"a", "action", "arity", "b", "family", "field", "input", "kind", "left", "multiplicity", "op",
                       "order", "predicate", "right", "sign"},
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
                                 SpecOp::Rows, SpecOp::Items, SpecOp::Pairs, SpecOp::ItemLiterals, SpecOp::ItemActions})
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
            if (const auto family = family_of(op, FamilyKind::Predicates))
                operators.push_back(spec.facts(PredicateFamily(family->m_state, family->m_node), kind));
            else
                operators.push_back(spec.facts({text_of(op, "predicate"), u32_of(op, "arity")}, kind));
            break;
        }
        case SpecOp::InputFacts:
        {
            const SpecHandle& in = input_named(text_of(op, "input"));
            if (in.spec().m_state->at(in.m_node).input_kind != InputKind::StateWords)
                bad("reads the facts of an input that is not state words");
            const StateWords words(in.m_state, in.m_node);
            if (const auto family = family_of(op, FamilyKind::Predicates))
                operators.push_back(words.facts(PredicateFamily(family->m_state, family->m_node)));
            else
                operators.push_back(words.facts({text_of(op, "predicate"), u32_of(op, "arity")}));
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
        case SpecOp::ItemLiterals:
        {
            const SpecHandle f = field_of(op, FieldType::SignedMasks);
            const SignedMasks masks(f.m_state, f.m_node);
            const i64 sign = int_of(op, "sign");
            if (sign != 1 && sign != -1)
                bad("has item literals of a sign other than +1 and -1");
            if (const auto family = family_of(op, FamilyKind::Predicates))
                operators.push_back(masks.facts(PredicateFamily(family->m_state, family->m_node), static_cast<i32>(sign)));
            else
                operators.push_back(masks.facts({text_of(op, "predicate"), u32_of(op, "arity")}, static_cast<i32>(sign)));
            break;
        }
        case SpecOp::ItemActions:
        {
            const SpecHandle f = field_of(op, FieldType::TaggedBinding);
            const TaggedBindings taken(f.m_state, f.m_node);
            if (const auto family = family_of(op, FamilyKind::Actions))
                operators.push_back(taken.bindings(ActionFamily(family->m_state, family->m_node)));
            else
                operators.push_back(taken.bindings(text_of(op, "action"), u32_of(op, "arity")));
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
        only_keys(r, {"name", "producer", "slots", "target", "template"}, "a relation");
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
            if (kind == "predicate_slots" || kind == "binding_slots")
            {
                const bool literals = kind == "predicate_slots";
                if (!is_item_view(source) || (source.op == SpecOp::ItemLiterals) != literals)
                    bad("has " + kind + " of a source that has none");
                slots = slots + (literals ? spec.predicate_slots(ItemFacts(each.m_state, each.m_node))
                                          : spec.binding_slots(ItemBindings(each.m_state, each.m_node)));
            }
            else if (kind == "arguments")
            {
                if (!is_mask(source) || source.family == k_none)
                    bad("has the arguments of a source that is not the facts of a predicate family");
                slots = slots + Facts(each.m_state, each.m_node).objects();
            }
            else if (kind == "object")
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
                else if (position == "item" && is_item_view(source))
                    at = PositionRef(each.m_state, each.m_node, Position::Item);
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
        NameTemplate name(text_of(r, "name"));
        if (const Value* tokens = r.get("template"))
        {
            if (tokens->type != json::Type::Array || !is_family_view(source))
                bad("has a name template for a relation that is not over a family");
            const bool actions = source.op == SpecOp::ItemActions;
            const PredicateFamily predicates(each.m_state, source.family);
            const ActionFamily families(each.m_state, source.family);
            name = NameTemplate();
            for (const Value& token : tokens->items)
            {
                const std::string kind = text_of(token, "kind");
                only_keys(token, {"kind", "text"}, "a name token");
                if (kind == "text")
                    name = name + NameTemplate(text_of(token, "text"));
                else if (kind == "name")
                    name = name + (actions ? families.name() : predicates.name());
                else if (kind == "qualified_name" && actions)
                    name = name + families.qualified_name();
                else if (kind == "arity")
                    name = name + (actions ? families.arity() : predicates.arity());
                else
                    bad("has a name token of unknown kind '" + kind + "'");
            }
            if (name.text() != text_of(r, "name"))
                bad("has a relation whose name is not its template's text");
        }
        const RelationHandle relation = spec.relation(name, each, slots);
        if (r.get("target"))
            relation.prepend_tuple_target(text_of(r, "target"));
    }
    spec.freeze();
    return spec;
}
}
