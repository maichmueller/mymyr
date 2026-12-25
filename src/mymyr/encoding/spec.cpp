#include "mymyr/encoding/spec.hpp"

#include "mymyr/encoding/schema.hpp"
#include "mymyr/encoding/signature.hpp"

#include "conjunction.hpp"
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

/// The order and multiplicity of an operator's items, written into the serialized form. `rows`: an Expression has the
/// items of each row of an input or of each action.
std::pair<std::string_view, std::string_view> order_of(SpecOp op, bool rows)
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
    case SpecOp::Expression:
        return rows ? std::pair<std::string_view, std::string_view>{"time_then_slot", "list"}
                    : std::pair<std::string_view, std::string_view>{"slot", "set"};
    case SpecOp::Actions: return {"binding", "set"};
    case SpecOp::Distinct:
    case SpecOp::Siblings:
    case SpecOp::Cousins: return {"pair", "set"};
    case SpecOp::DistinctActions: return {"reference_then_binding", "set"};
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
    case InputKind::Rows: return "rows";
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
    case FieldType::Objects: return "objects";
    case FieldType::Ref: return "ref";
    case FieldType::States: return "states";
    }
    return "";
}

std::string_view to_string(RefTarget target) noexcept
{
    switch (target)
    {
    case RefTarget::Rows: return "rows";
    case RefTarget::Actions: return "actions";
    case RefTarget::Nodes: return "nodes";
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
    case SpecOp::Expression: return "expression";
    case SpecOp::Actions: return "actions";
    case SpecOp::Distinct: return "distinct";
    case SpecOp::Siblings: return "siblings";
    case SpecOp::Cousins: return "cousins";
    case SpecOp::DistinctActions: return "distinct_actions";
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
    case Position::First: return "first";
    case Position::Last: return "last";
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
/// One mask of a conjunction.
struct NodeTerm
{
    MaskTerm term;
    u32 of = k_none;   // Words: the input's declaration; Masks, States: the column's
    u32 ref = k_none;  // States: the declaration of the reference column whose rows have the state

    [[nodiscard]] friend auto operator<=>(const NodeTerm& a, const NodeTerm& b) { return a.term <=> b.term; }
    [[nodiscard]] friend bool operator==(const NodeTerm& a, const NodeTerm& b) { return a.term == b.term; }
};

/// One declaration of a definition.
struct SpecNode
{
    HandleKind kind = HandleKind::View;
    SpecOp op = SpecOp::StateFacts;          // views
    InputKind input_kind = InputKind::StateWords;  // inputs
    std::string name;                        // inputs, fields, collections, relations; the predicate of a mask (empty
                                             // for a family's)
    std::string key;
    u32 arity = 0;                           // masks (0 for a family's), columns of objects
    std::optional<PredicateKind> pkind;      // state facts
    u32 input = k_none;                      // fields, input facts, views of rows: the input node
    u32 from = 0;                            // views of rows: the first retained rows left out
    u32 a = k_none, b = k_none;              // difference, intersection; siblings, cousins, distinct actions (a)
    u32 left = 0, right = 0;                 // pairs: the offsets; distinct pairs: the reference columns
    bool optional = false;                   // inputs, reference columns
    u32 keep_last = 0;                       // rows
    RefTarget target = RefTarget::Rows;      // reference columns
    u32 to = k_none, to_from = 0;            // reference columns: the input with the first rows left out, or the set
    FieldType type = FieldType::I32;         // fields
    std::vector<std::pair<std::string, u32>> fields;  // collections: exported name, field node
    u32 each = k_none;                       // relations, node sets over the rows of one input
    std::vector<Slots::Term> slots;          // relations
    u32 field = k_none;                      // item views: the field node
    u32 family = k_none;                     // masks and item views: the family node, if any
    i32 sign = 0;                            // literals
    std::vector<NodeTerm> terms;             // expressions
    std::vector<std::pair<std::string, u32>> sources;  // node sets over anything else: role, declaration
    std::string role;                        // node sets over the rows of one input: the role, empty for the name
    std::optional<NodeKind> preset;          // the node sets of the preset
    FamilyKind family_kind = FamilyKind::Predicates;  // families
    PredicateFilter filter;                  // predicate families
    std::vector<NameToken> name_template;    // relations over a family
    std::string group;                       // relations: the target group of their per-tuple targets
    bool history = false;                    // the node set of a preset's history steps
};

/// Targets of a definition: the nodes of the items `sources` of a node set, every node without sources.
struct TargetDeclaration
{
    std::string group;
    u32 set = k_none;
    std::vector<u32> sources;
};

struct SpecState
{
    /// Guards every member: a definition may be declared from several threads. `nodes` is a deque, so the references
    /// that at() returns stay valid while declarations are added.
    mutable std::recursive_mutex mutex;
    std::deque<SpecNode> nodes;
    std::optional<FlatOptions> preset;
    Nullary nullary = Nullary::Auxiliary;
    std::vector<TargetDeclaration> targets;
    std::map<std::pair<HandleKind, std::string>, u32, std::less<>> by_key;
    std::shared_ptr<const SpecProgram> program;
    std::vector<u32> program_index;  // per node, once frozen
    bool restoring = false;  // a stored definition may have several sets over one sequence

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
                invalid("the definition already has the " + std::string(to_string(node.kind)) + " " +
                        quoted(node.kind == HandleKind::Relation ? node.name : node.key));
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

bool is_facts(const SpecNode& node)
{
    return node.kind == HandleKind::View &&
           (node.op == SpecOp::StateFacts || node.op == SpecOp::InputFacts || node.op == SpecOp::Difference ||
            node.op == SpecOp::Intersection || node.op == SpecOp::ItemLiterals || node.op == SpecOp::Expression);
}

bool is_actions(const SpecNode& node)
{
    return node.kind == HandleKind::View &&
           (node.op == SpecOp::ItemActions || node.op == SpecOp::Actions || node.op == SpecOp::DistinctActions);
}

/// Whether the node is pairs of rows.
bool is_ends(const SpecNode& node)
{
    return node.kind == HandleKind::View && (node.op == SpecOp::Pairs || node.op == SpecOp::Distinct ||
                                             node.op == SpecOp::Siblings || node.op == SpecOp::Cousins);
}

/// Whether the node is the facts of one mask of the state or of a state-words input.
bool is_words(const SpecNode& node)
{
    return node.kind == HandleKind::View && (node.op == SpecOp::StateFacts || node.op == SpecOp::InputFacts);
}

/// Whether the node is the rows of an input or a view of them.
bool is_rows(const SpecNode& node)
{
    return (node.kind == HandleKind::Input && node.input_kind == InputKind::Rows) ||
           (node.kind == HandleKind::View && node.op == SpecOp::Items);
}

/// The rows that the items of a source are of: an input's without the first `from` retained ones, or the actions of the
/// call (facts of the successor states). Neither for a source of the graph and for pairs.
struct RowsOf
{
    u32 input = k_none;
    u32 from = 0;
    bool after = false;

    [[nodiscard]] bool any() const { return input != k_none || after; }
};

RowsOf rows_of(const SpecState& state, u32 id)
{
    const SpecNode& node = state.at(id);
    if (node.kind == HandleKind::Input)
        return node.input_kind == InputKind::Rows ? RowsOf{id} : RowsOf{};
    if (node.kind != HandleKind::View)
        return {};
    switch (node.op)
    {
    case SpecOp::Items:
    case SpecOp::ItemActions:
    case SpecOp::ItemLiterals: return {node.input, node.from};
    case SpecOp::Expression:
        for (const detail::NodeTerm& t : node.terms)
            if (t.term.mask.source == TermSource::After)
                return {k_none, 0, true};
        return {node.input, node.from};
    default: return {};
    }
}

/// The rows as text: the input, or its view.
std::string rows_text(const SpecState& state, u32 input, u32 from)
{
    return state.at(input).name + (from != 0 ? "[" + std::to_string(from) + ":]" : "");
}

/// Whether the node is a view over the members of a family.
bool is_family_view(const SpecNode& node) { return (is_facts(node) || is_actions(node)) && node.family != k_none; }

/// The declared kind a facts mask's slot universe must have (fluent for an input), if it is known before binding.
std::optional<PredicateKind> declared_universe(const SpecNode& node)
{
    return node.op == SpecOp::InputFacts ? std::optional(PredicateKind::Fluent) : node.pkind;
}

std::string sign_text(i32 sign) { return sign > 0 ? "+" : "-"; }

/// The masks of a facts view.
std::vector<detail::NodeTerm> terms_of(const SpecState& state, const SpecNode& node)
{
    const auto one = [](TermSource source, std::string name, u32 of, i32 sign)
    { return detail::NodeTerm{{{source, 0, std::move(name), sign}, true}, of}; };
    switch (node.op)
    {
    case SpecOp::StateFacts: return {one(TermSource::State, {}, k_none, 0)};
    case SpecOp::InputFacts: return {one(TermSource::Words, state.at(node.input).name, node.input, 0)};
    case SpecOp::ItemLiterals: return {one(TermSource::Masks, state.at(node.field).key, node.field, node.sign)};
    case SpecOp::Expression: return node.terms;
    default: break;
    }
    std::vector<detail::NodeTerm> out = terms_of(state, state.at(node.a));
    out.push_back(terms_of(state, state.at(node.b)).front());
    out.back().term.holds = node.op == SpecOp::Intersection;
    std::ranges::sort(out);
    return out;
}

/// What the items of a facts view can be.
detail::Conjunction conjunction_of(const SpecState& state, const SpecNode& node)
{
    detail::Conjunction x;
    x.predicate = node.name;
    if (node.family != k_none)
        x.filter = state.at(node.family).filter;
    x.kind = declared_universe(node);
    x.sign = node.sign;
    for (const detail::NodeTerm& t : terms_of(state, node))
    {
        x.terms.push_back(t.term);
        if (t.term.mask.source == TermSource::Masks || t.term.mask.source == TermSource::States)
            x.rows = state.at(node.input).name;
        else if (t.term.mask.source == TermSource::After)
            x.rows = detail::k_action_rows;
    }
    x.from = node.from;
    return x;
}

/// The predicate of a view as text: the name, or the token of a family's members.
std::string about(const SpecNode& node) { return node.family == k_none ? node.name : "{name}"; }

/// The facts among the sources of a node set.
std::vector<detail::Conjunction> facts_of_set(const SpecState& state, const SpecNode& set)
{
    if (set.preset)
        return *set.preset == NodeKind::Action ? std::vector<detail::Conjunction>{}
                                               : detail::preset_literals(*state.preset, *set.preset, false);
    std::vector<detail::Conjunction> out;
    for (const auto& [role, source] : set.sources)
        if (const SpecNode& node = state.at(source); is_facts(node))
            out.push_back(conjunction_of(state, node));
    return out;
}

/// Whether the actions of `x` are among those of `y`, and whether they can share one.
bool among(const SpecNode& x, const SpecNode& y)
{
    return x.op == y.op && x.op != SpecOp::DistinctActions && x.field == y.field && y.from <= x.from &&
           (y.family != k_none || (x.family == k_none && x.name == y.name && x.arity == y.arity));
}
bool share_actions(SpecNode x, SpecNode y)
{
    x.from = y.from = 0;
    return among(x, y) || among(y, x);
}

/// How the items of a view are named in a node set.
detail::Naming membership(const SpecState& state, const SpecNode& set, const SpecNode& item)
{
    using detail::Verdict;
    detail::Naming out;
    if (is_facts(item))
    {
        out = detail::naming(conjunction_of(state, item), facts_of_set(state, set));
    }
    else if (is_actions(item))
    {
        const bool every = set.preset == NodeKind::Action && item.op == SpecOp::Actions;
        if (every || std::ranges::any_of(set.sources, [&](const auto& s) { return among(item, state.at(s.second)); }))
            out.verdict = Verdict::Yes;
    }
    return out;
}

/// Whether the node set has a node for each retained row of input `input` but the first `from`.
bool over_rows(const SpecState& state, const SpecNode& set, u32 input, u32 from = ~u32{0})
{
    if (set.preset || input == k_none)
        return false;
    return set.each == input || std::ranges::any_of(set.sources,
                                                    [&](const auto& s)
                                                    {
                                                        const RowsOf rows = rows_of(state, s.second);
                                                        return is_rows(state.at(s.second)) && rows.input == input &&
                                                               rows.from <= from;
                                                    });
}

/// Whether the node set names the rows `rows`: it has a node per row, or one for every action of them.
bool names_rows(const SpecState& state, const SpecNode& set, const RowsOf& rows)
{
    const SpecOp actions = rows.after ? SpecOp::Actions : SpecOp::ItemActions;
    return (rows.after && set.preset == NodeKind::Action) || over_rows(state, set, rows.input, rows.from) ||
           (rows.any() && std::ranges::any_of(set.sources,
                                              [&](const auto& s)
                                              {
                                                  const SpecNode& of = state.at(s.second);
                                                  return is_actions(of) && of.op == actions && of.family != k_none &&
                                                         of.input == rows.input && of.from <= rows.from;
                                              }));
}

/// Whether the node set is over some of the actions of the rows `rows` without being over all of them.
bool names_some_actions(const SpecState& state, const SpecNode& set, const RowsOf& rows)
{
    const SpecOp actions = rows.after ? SpecOp::Actions : SpecOp::ItemActions;
    return rows.any() && !names_rows(state, set, rows) &&
           std::ranges::any_of(set.sources, [&](const auto& s)
                               {
                                   const SpecNode& of = state.at(s.second);
                                   return is_actions(of) && of.op == actions && of.input == rows.input;
                               });
}

/// Refuses the masks as those of one conjunction, or gives them in their normal form.
std::vector<detail::NodeTerm> normal_terms(std::vector<detail::NodeTerm> terms, const std::string& text)
{
    std::ranges::sort(terms);
    const auto twice = std::ranges::unique(terms);
    terms.erase(twice.begin(), twice.end());
    for (usize k = 1; k < terms.size(); ++k)
        if (terms[k].term.mask == terms[k - 1].term.mask)
            invalid("no atom can be in " + text + ": one mask would have to hold it and not to hold it");
    if (terms.size() > k_max_terms)
        invalid(text + " is over more than " + std::to_string(k_max_terms) + " masks: one source has at most " +
                std::to_string(k_max_terms));
    return terms;
}

/// Adds the facts that are in the masks of `node.terms` (Expression), or returns the view of one mask.
u32 add_facts(SpecState& state, SpecNode node)
{
    std::lock_guard lock(state.mutex);
    node.kind = HandleKind::View;
    const std::string predicate = (node.family != k_none ? state.at(node.family).key
                                                         : node.name + "/" + std::to_string(node.arity)) +
                                  (node.pkind ? ":" + std::string(kind_text(*node.pkind)) : "");
    std::string text;
    u32 wanted = 0;
    for (const bool holds : {true, false})
        for (const detail::NodeTerm& t : node.terms)
        {
            if (t.term.holds != holds)
                continue;
            wanted += holds ? 1 : 0;
            const detail::MaskId& mask = t.term.mask;
            text += text.empty() ? "" : holds ? " & " : " - ";
            switch (mask.source)
            {
            case TermSource::State: text += "state"; break;
            case TermSource::Previous: text += "previous"; break;
            case TermSource::Words:
            case TermSource::Masks:
            case TermSource::States:
            case TermSource::After: text += mask.name; break;
            case TermSource::Goal:
                text += mask.level == 0 ? "goal" : "subgoal(" + std::to_string(mask.level) + ")";
                break;
            }
            text += ".facts(" + predicate + (mask.literal() ? ", " + sign_text(mask.sign) : "") + ")";
            if (mask.literal())
                node.sign = mask.sign;
            if (mask.source == TermSource::Masks)
            {
                node.field = t.of;
                node.input = state.at(t.of).input;
            }
            if (mask.source == TermSource::States)
                node.input = state.at(t.ref != k_none ? t.ref : t.of).input;
        }
    if (wanted == 0)
        invalid("a source of facts needs a mask that holds them, and " + text + " has none");
    if (node.terms.size() == 1)
    {
        const detail::NodeTerm term = node.terms.front();
        const TermSource source = term.term.mask.source;
        if (source == TermSource::State || source == TermSource::Words ||
            (source == TermSource::Masks && node.from == 0))
        {
            node.op = source == TermSource::State   ? SpecOp::StateFacts
                      : source == TermSource::Words ? SpecOp::InputFacts
                                                    : SpecOp::ItemLiterals;
            if (source == TermSource::Words)
            {
                node.input = term.of;
                node.pkind = std::nullopt;
                text = term.term.mask.name + ".facts(" +
                       (node.family != k_none ? state.at(node.family).key
                                              : node.name + "/" + std::to_string(node.arity)) + ")";
            }
            node.terms.clear();
            node.key = std::move(text);
            return state.add(std::move(node), false);
        }
    }
    else
        text = "(" + text + ")";
    if (node.from != 0)
        text += " of " + rows_text(state, node.input, node.from);
    node.op = SpecOp::Expression;
    node.key = std::move(text);
    if (node.pkind == PredicateKind::Static)
        if (const detail::Conjunction x = conjunction_of(state, node);
            detail::contradictory(x, {PredicateKind::Static, x.predicate == "=", false, detail::is_top_type(x.predicate)}))
            invalid("facts: " + node.name + " is static, so no two states differ in it: " + node.key + " has none");
    return state.add(std::move(node), false);
}

/// The names of the arrays and scalars of a batch, which the outputs of a node set must not take.
constexpr std::array<std::string_view, 42> k_batch_names = {
    "task_ids", "num_objects", "entity_offsets", "entity_role", "entity_ref", "relation_counts", "relation_offsets",
    "relation_arg_offsets", "relation_args", "goal_complete", "target_offsets", "target_entity", "target_group",
    "history_offsets", "history_entity", "history_dt", "node_offsets", "node_label", "node_value", "edge_offsets",
    "edge_index", "edge_label", "numeric_values", "static_task_ids", "static_offsets", "static_arg_offsets",
    "static_args", "static_relations", "version", "num_graphs", "num_relations", "layout", "index_dtype",
    "schema_fingerprint", "table_fingerprint", "statics", "numeric_dtype", "numeric_relations", "simple_node_labels",
    "simple_edge_labels", "sizes", "static_sizes"};

/// The attributes of the host, device and JAX batches with a name a node set's array could take (`<a>_<b>`, apart from
/// k_batch_names): an array of that name would be shadowed by the attribute, or would shadow it.
constexpr std::array<std::string_view, 11> k_batch_attributes = {
    "array_names", "as_dict",           "device_graphs",   "device_sizes", "device_static_sizes", "from_arrays",
    "from_call",   "implicit_entities", "nbytes_by_array", "tree_flatten", "tree_unflatten"};

/// The built-in names of a table that the schema of a definition on `preset` lists.
std::span<const std::string_view> listed(std::span<const std::string_view> names, u32 basic,
                                         const std::optional<FlatOptions>& preset)
{
    return preset && has_goal_parts(*preset) ? names : names.first(basic);
}

void check_set_name(std::string_view name)
{
    if (!is_identifier(name))
        invalid("a node set's name is an identifier (it names the set's outputs), not " + quoted(name));
    for (std::string_view builtin : {"argument", "predicate", "auxiliary", "history", "history_target", "goal_target",
                                     "subgoal_target"})
        if (name == builtin)
            invalid("the node set name " + quoted(name) + " gives the name of a built-in slot role");
    for (std::string_view suffix : {"_offsets", "_entity"})
        if (std::ranges::find(k_batch_names, std::string(name) + std::string(suffix)) != k_batch_names.end())
            invalid("the node set name " + quoted(name) + " gives the output " + std::string(name) +
                    std::string(suffix) + ", an array of every batch");
}

/// What the nodes of a source stand for, as the built-in names say it.
struct NodeMeaning
{
    bool goal = false, subgoal = false, action = false, atom = false, row = false;
};

NodeMeaning meaning_of(const detail::Home& home)
{
    const bool goals = home.literal && home.literal->source == TermSource::Goal && home.rows.empty();
    NodeMeaning m;
    m.goal = goals && home.literal->level == 0;
    m.subgoal = goals && home.literal->level > 0;
    m.atom = !home.literal && home.rows.empty();
    return m;
}

NodeMeaning meaning_of(const SpecState& state, const SpecNode& source)
{
    if (is_facts(source))
        return meaning_of(detail::home_of(conjunction_of(state, source)));
    NodeMeaning m;
    m.action = source.op == SpecOp::Actions && source.kind == HandleKind::View;
    m.row = is_rows(source);
    return m;
}

/// Refuses the name of an entity role or a target group that would give a built-in name another meaning, or the one
/// that the preset's own nodes or targets have. `what` names the declaration, `kind` is "role" or "group".
void check_builtin_name(std::string_view name, const NodeMeaning& m, const std::optional<FlatOptions>& preset,
                        const std::string& what, bool group)
{
    const std::string kind = group ? "target group " : "entity role ";
    if (!is_identifier(name))
        invalid(what + ": a" + (group ? " target group's" : "n entity role's") + " name is an identifier, not " +
                quoted(name));
    const auto needs = [&](bool fits, std::string_view of)
    {
        if (!fits)
            invalid(what + ": the built-in " + kind + quoted(name) + " is that of " + std::string(of) +
                    ": use another name");
    };
    if (!group)
        for (std::string_view builtin : {"object", "predicate_virtual", "auxiliary", "history", "history_target"})
            if (name == builtin)
                invalid(what + ": " + quoted(name) + " is the name of a built-in entity role");
    if (group && name == "history")
        invalid(what + ": 'history' is the built-in target group of the history targets");
    std::optional<NodeKind> of;
    if (name == "goal" || name.starts_with("goal_"))
        for (std::string_view builtin : k_target_group_names)
            if (name == builtin)
                needs(m.goal, "goal literals"), of = NodeKind::Goal;
    if (name == "subgoal" || name.starts_with("subgoal_"))
        for (std::string_view builtin : k_target_group_names)
            if (name == builtin)
                needs(m.subgoal, "subgoal literals"), of = NodeKind::Subgoal;
    if (name == "action")
        needs(m.action, "the applicable actions"), of = NodeKind::Action;
    if (name == "state")
        needs(m.row, "the states of rows");
    if (name == "fluent" || name == "derived" || name == "static")
        needs(m.atom, "atoms of the state");
    if (preset && of && (group ? names_target(*preset, *of) : names_node(*preset, *of)))
        invalid(what + ": the preset's own " + (group ? "targets" : "nodes") + " have the " + kind + quoted(name) +
                ": use another name");
}

/// The arrays of the node set `node` (SpecProgram::Collection::arrays), each with what writes it.
std::vector<std::pair<std::string, std::string>> set_outputs(const SpecNode& node)
{
    const std::string c = "node set " + quoted(node.name);
    std::vector<std::pair<std::string, std::string>> out{{node.name + "_offsets", "the offsets of " + c},
                                                         {node.name + "_entity", "the entity ids of " + c}};
    for (const auto& [field, id] : node.fields)
        out.emplace_back(node.name + "_" + field, "the field " + quoted(field) + " of " + c);
    return out;
}

/// Refuses the node set `node` if one of its arrays has the name of an array of every batch or of an array of another
/// node set of `state`: every array of a batch has a name of its own.
void check_set_outputs(const SpecState& state, const SpecNode& node)
{
    const std::vector<std::pair<std::string, std::string>> mine = set_outputs(node);
    for (const auto& [array, owner] : mine)
    {
        if (std::ranges::find(k_batch_names, array) != k_batch_names.end())
            invalid(owner + " gives the output " + array + ", an array of every batch");
        if (std::ranges::find(k_batch_attributes, array) != k_batch_attributes.end())
            invalid("two arrays are named " + quoted(array) + ": " + owner + " and the batch's own " + array +
                    "; rename the node set or its field");
    }
    for (const SpecNode& other : state.nodes)
    {
        if (other.kind != HandleKind::Collection || other.preset)
            continue;
        for (const auto& [array, owner] : set_outputs(other))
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

i32 Facts::sign() const
{
    const SpecNode& node = m_state->at(m_node);
    const detail::Home home = detail::home_of(conjunction_of(*m_state, node));
    return home.literal ? home.literal->sign : 0;
}

RowRef Facts::item() const
{
    if (!rows_of(*m_state, m_node).any())
        invalid("the facts " + key() + " are not of the rows of an input: they have no row");
    return RowRef(m_state, m_node, Position::Item);
}

namespace
{
/// The objects of the facts `node`: for literals the slots of their nullary policy.
std::vector<Slots::Term> objects_of(const SpecState& state, u32 id, std::optional<Nullary> nullary)
{
    const SpecNode& node = state.at(id);
    if (detail::home_of(conjunction_of(state, node)).literal)
        return {{ProjectionKind::PredicateSlots, id, 0, 0, Position::Item, nullary}};
    std::vector<Slots::Term> terms;
    if (node.family != k_none || (nullary && node.arity == 0))
        terms.push_back({ProjectionKind::Arguments, id, 0, 0, Position::Item, nullary});
    for (u32 k = 0; k < node.arity; ++k)
        terms.push_back({ProjectionKind::Object, id, k, 0, Position::Item, std::nullopt});
    return terms;
}
}  // namespace

Slots Facts::objects() const { return Slots(m_state, objects_of(*m_state, m_node, std::nullopt)); }
Slots Facts::objects_as(Nullary nullary) const { return Slots(m_state, objects_of(*m_state, m_node, nullary)); }

namespace
{
/// Refuses a conjunction of `x` and `y`: they are of different predicates or kinds, signs or inputs.
void check_same_facts(const SpecState& state, const SpecNode& x, const SpecNode& y)
{
    if (x.family != y.family)
        invalid("the masks " + x.key + " and " + y.key + " are over different predicates: a mask difference or "
                "intersection needs the same predicate, slot universe and row instance, and the facts of a predicate "
                "family combine with the facts of the same family, member by member");
    if (x.name != y.name || x.arity != y.arity)
        invalid("the masks " + x.key + " and " + y.key + " are over different predicates: a mask difference or "
                "intersection needs the same predicate, slot universe and row instance");
    const auto ux = declared_universe(x), uy = declared_universe(y);
    if (ux && uy && *ux != *uy)
        invalid("the masks " + x.key + " and " + y.key + " are over different slot universes (" +
                std::string(kind_text(*ux)) + " and " + std::string(kind_text(*uy)) + ")");
    if (x.sign != 0 && y.sign != 0 && x.sign != y.sign)
        invalid("the literals " + x.key + " and " + y.key + " have two signs: the literals that one conjunction reads "
                "are of one sign");
    const detail::Conjunction cx = conjunction_of(state, x), cy = conjunction_of(state, y);
    if (cx.rows.empty() || cy.rows.empty())
        return;
    const auto text = [](const detail::Conjunction& c)
    { return quoted(c.rows + (c.from != 0 ? "[" + std::to_string(c.from) + ":]" : "")); };
    if (cx.rows != cy.rows)
        invalid("the facts " + x.key + " and " + y.key + " are facts of the rows of two inputs, " + text(cx) + " and " +
                text(cy));
    if (cx.from != cy.from)
        invalid("the facts " + x.key + " and " + y.key + " are of two views of one input, " + text(cx) + " and " +
                text(cy));
}
}  // namespace

Facts Facts::combine(const Facts& other, SpecOp op) const
{
    const std::shared_ptr<SpecState>& state = m_state;
    const u32 a = m_node, b = other.m_node;
    const SpecNode& x = state->at(a);
    const SpecNode& y = state->at(b);
    const char* symbol = op == SpecOp::Difference ? " - " : " & ";
    if (x.family != k_none && state->at(x.family).filter.static_predicates)
        invalid("the facts of static predicates are rows, not masks over slots: " + x.key + symbol + y.key +
                " needs a family without static predicates (each_domain_predicate with static off)");
    if (declared_universe(x) == PredicateKind::Static || declared_universe(y) == PredicateKind::Static)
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

Facts Facts::operator&(const Facts& other) const
{
    same_definition(m_state, other.m_state, "the second mask");
    const SpecNode& x = m_state->at(m_node);
    const SpecNode& y = m_state->at(other.m_node);
    check_same_facts(*m_state, x, y);
    if (m_node == other.m_node)
        return *this;
    if (is_words(x) && is_words(y))
        return combine(other, SpecOp::Intersection);
    SpecNode node;
    node.name = x.name;
    node.arity = x.arity;
    node.family = x.family;
    node.pkind = x.pkind ? x.pkind : y.pkind;
    node.from = std::max(x.from, y.from);
    node.terms = terms_of(*m_state, x);
    node.terms.append_range(terms_of(*m_state, y));
    node.terms = normal_terms(std::move(node.terms), "(" + x.key + " & " + y.key + ")");
    return Facts(m_state, add_facts(*m_state, std::move(node)));
}

Facts Facts::operator-(const Facts& other) const
{
    same_definition(m_state, other.m_state, "the second mask");
    const SpecNode& x = m_state->at(m_node);
    const SpecNode& y = m_state->at(other.m_node);
    check_same_facts(*m_state, x, y);
    if (m_node == other.m_node)
        invalid("no atom can be in the difference of " + x.key + " and itself");
    if (is_words(x) && is_words(y))
        return combine(other, SpecOp::Difference);
    // the terms of `other` that this source does not have already; without an item of both there is nothing to remove
    const std::vector<detail::NodeTerm> mine = terms_of(*m_state, x);
    std::vector<detail::NodeTerm> more;
    for (const detail::NodeTerm& t : terms_of(*m_state, y))
    {
        const auto same = std::ranges::find(mine, t.term.mask, [](const detail::NodeTerm& own) { return own.term.mask; });
        if (same == mine.end())
            more.push_back(t);
        else if (same->term.holds != t.term.holds)
            return *this;
    }
    const std::string text = "(" + x.key + " - " + y.key + ")";
    if (more.empty())
        invalid("no atom can be in the difference " + text);
    if (more.size() > 1)
        invalid("the right side of " + text + " adds more than one condition, so the difference is no conjunction: "
                "declare a relation per part");
    SpecNode node;
    node.name = x.name;
    node.arity = x.arity;
    node.family = x.family;
    node.pkind = x.pkind ? x.pkind : y.pkind;
    node.from = std::max(x.from, y.from);
    more.front().term.holds = !more.front().term.holds;
    node.terms = mine;
    node.terms.push_back(more.front());
    node.terms = normal_terms(std::move(node.terms), text);
    return Facts(m_state, add_facts(*m_state, std::move(node)));
}

Facts Facts::true_in(const StateSource& state) const
{
    const SpecNode& x = m_state->at(m_node);
    const Facts held = state.facts(x.family == k_none ? PredicateRef(x.name, x.arity)
                                                      : PredicateRef(PredicateFamily(m_state, x.family)));
    return sign() >= 0 ? *this & held : *this - held;
}

Facts Facts::false_in(const StateSource& state) const
{
    const SpecNode& x = m_state->at(m_node);
    const Facts held = state.facts(x.family == k_none ? PredicateRef(x.name, x.arity)
                                                      : PredicateRef(PredicateFamily(m_state, x.family)));
    return sign() >= 0 ? *this - held : *this & held;
}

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

StateSource::StateSource(const StateWords& words)
    : m_state(words.m_state), m_source(TermSource::Words), m_input(words.m_node)
{
    if (!m_state)
        invalid("the state words are an empty handle");
}

Facts StateSource::facts(const PredicateRef& predicate, std::optional<PredicateKind> kind) const
{
    if (m_source == TermSource::Words)
    {
        if (kind && *kind != PredicateKind::Fluent)
            invalid("state words hold fluent slots: " + quoted(m_state->at(m_input).name) + " has no " +
                    std::string(kind_text(*kind)) + " facts");
        return StateWords(m_state, m_input).facts(predicate);
    }
    SpecNode node;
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
    std::string name;
    if (m_source == TermSource::After)
        name = "actions.after";
    else if (m_source == TermSource::States)
        name = m_state->at(m_input).key + (m_ref != k_none ? "[" + m_state->at(m_ref).key + "]" : "");
    node.from = m_from;
    node.terms = {
        {{{m_source, 0, std::move(name), 0}, true}, m_source == TermSource::States ? m_input : k_none, m_ref}};
    return Facts(m_state, add_facts(*m_state, std::move(node)));
}

StateSource StateSource::operator[](const RefColumn& ref) const
{
    same_definition(m_state, ref.m_state, "the reference column");
    if (m_source != TermSource::States || m_ref != k_none)
        invalid(
            "the state of a row that a column names is one of a column of states: S[ref] with S = rows.states(name)");
    const SpecNode& column = m_state->at(ref.m_node);
    const SpecNode& states = m_state->at(m_input);
    if (column.target != RefTarget::Rows || column.to != states.input)
        invalid(column.key + " does not index the rows of " + states.key);
    StateSource out = *this;
    out.m_ref = ref.m_node;
    out.m_from = ref.m_from;
    return out;
}

StateSource StateSource::operator[](const Rows& rows) const
{
    same_definition(m_state, rows.m_state, "the rows");
    const RowsOf view = rows_of(*m_state, rows.m_node);
    if (m_source != TermSource::States || m_ref != k_none || m_state->at(m_input).input != view.input)
        invalid("the states of some rows are those of a column of these rows: S[rows[k:]] with S = rows.states(name)");
    StateSource out = *this;
    out.m_from = view.from;
    return out;
}

Facts LiteralSource::facts(const PredicateRef& predicate, i32 sign) const
{
    if (sign != 1 && sign != -1)
        invalid("the sign of a literal is +1 or -1, not " + std::to_string(sign));
    SpecNode node;
    node.name = predicate.name();
    node.arity = predicate.arity();
    if (predicate.is_family())
    {
        same_definition(m_state, predicate.m_state, "the predicate family");
        node.family = predicate.m_family;
    }
    const bool masks = m_field != k_none;
    node.from = m_from;
    node.terms = {{{{masks ? TermSource::Masks : TermSource::Goal, m_level, masks ? m_state->at(m_field).key : "", sign},
                    true},
                   m_field}};
    Facts out(m_state, add_facts(*m_state, std::move(node)));
    for (const auto& [state, holds] : m_states)
        out = holds ? out.true_in(state) : out.false_in(state);
    return out;
}

std::vector<Facts> LiteralSource::literals() const
{
    const PredicateFamily p = EncodingSpec(m_state).each_domain_predicate(detail::goal_filter(m_state->preset));
    return {facts(p, 1), facts(p, -1)};
}

LiteralSource LiteralSource::true_in(const StateSource& state) const
{
    same_definition(m_state, state.m_state, "the state of the literals");
    LiteralSource out = *this;
    out.m_states.emplace_back(state, true);
    return out;
}

LiteralSource LiteralSource::false_in(const StateSource& state) const
{
    LiteralSource out = true_in(state);
    out.m_states.back().second = false;
    return out;
}

std::pair<LiteralSource, LiteralSource> LiteralSource::split(const StateSource& state) const
{
    return {true_in(state), false_in(state)};
}

RowRef Ends::left() const { return RowRef(m_state, m_node, Position::Left); }
RowRef Ends::right() const { return RowRef(m_state, m_node, Position::Right); }
Ends Ends::siblings() const { return kin(SpecOp::Siblings); }
Ends Ends::cousins() const { return kin(SpecOp::Cousins); }

Ends Ends::kin(SpecOp op) const
{
    const SpecNode& pairs = m_state->at(m_node);
    if (pairs.op != SpecOp::Distinct)
        invalid(std::string(to_string(op)) + " are those of distinct pairs of a parent and a child: "
                "rows.distinct(parent, child)." + std::string(to_string(op)) + "()");
    const SpecNode& parent = m_state->at(pairs.left);
    const SpecNode& child = m_state->at(pairs.right);
    if (parent.to != child.to)
        invalid(std::string(to_string(op)) + ": the parents and children of " + pairs.key +
                " are rows of two inputs, " + quoted(m_state->at(parent.to).name) + " and " +
                quoted(m_state->at(child.to).name));
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = op;
    node.a = m_node;
    node.key = pairs.key + "." + std::string(to_string(op)) + "()";
    std::lock_guard lock(m_state->mutex);
    return Ends(m_state, m_state->add(std::move(node), false));
}

u32 Rows::keep_last() const { return m_state->at(rows_of(*m_state, m_node).input).keep_last; }

u32 Rows::column(std::string_view name, const detail::SpecNode& field) const
{
    const u32 input = rows_of(*m_state, m_node).input;
    std::lock_guard lock(m_state->mutex);
    const bool objects = name == "objects" && field.type != FieldType::Objects;
    if (!is_identifier(name) || name == "offsets" || name == "entity" || objects ||
        (is_rows_control_name(name) && !(m_state->restoring && name == "first")))
        invalid("a column's name is an identifier other than 'offsets', 'entity', 'count', 'head' and 'first', and "
                "'objects' is a column of objects: not " + quoted(name));
    const std::string key = m_state->at(input).name + "." + std::string(name);
    const auto found = m_state->by_key.find(std::pair{HandleKind::Field, key});
    if (found != m_state->by_key.end())
    {
        const SpecNode& old = m_state->at(found->second);
        if (old.type != field.type || old.arity != field.arity)
            invalid("the column " + quoted(key) + " is declared with another type");
        if (std::tie(old.optional, old.target, old.to, old.to_from) !=
            std::tie(field.optional, field.target, field.to, field.to_from))
            invalid("the column " + quoted(key) + " is declared with another target");
        return found->second;
    }
    if (field.type == FieldType::SignedMasks || field.type == FieldType::TaggedBinding)
        for (const SpecNode& other : m_state->nodes)
            if (other.kind == HandleKind::Field && other.input == input && other.type == field.type)
                invalid("the rows " + quoted(m_state->at(input).name) + " already have the " +
                        std::string(to_string(field.type)) + " column " + quoted(other.name) + ": one per input");
    SpecNode node = field;
    node.kind = HandleKind::Field;
    node.name = name;
    node.key = key;
    node.input = input;
    return m_state->add(std::move(node), true);
}

Field Rows::field(std::string_view name) const { return Field(m_state, column(name, {})); }

Slots Rows::objects(std::string_view name, u32 arity) const
{
    if (arity == 0)
        invalid("the column " + quoted(name) + " of objects needs at least one object");
    SpecNode node;
    node.type = FieldType::Objects;
    node.arity = arity;
    const u32 field = column(name, node);
    std::vector<Slots::Term> terms;
    for (u32 k = 0; k < arity; ++k)
        terms.push_back({ProjectionKind::RowObject, m_node, k, 0, Position::Item, std::nullopt, field});
    return Slots(m_state, std::move(terms));
}

RefColumn Rows::ref(std::string_view name, const Rows& to, bool optional) const
{
    same_definition(m_state, to.m_state, "the rows that " + quoted(name) + " names");
    const RowsOf rows = rows_of(*m_state, to.m_node);
    SpecNode node;
    node.type = FieldType::Ref;
    node.optional = optional;
    node.to = rows.input;
    node.to_from = rows.from;
    return RefColumn(m_state, column(name, node), rows_of(*m_state, m_node).from);
}

RefColumn Rows::ref(std::string_view name, const ActionRows& to, bool optional) const
{
    same_definition(m_state, to.m_state, "the actions that " + quoted(name) + " names");
    SpecNode node;
    node.type = FieldType::Ref;
    node.optional = optional;
    node.target = RefTarget::Actions;
    return RefColumn(m_state, column(name, node), rows_of(*m_state, m_node).from);
}

RefColumn Rows::ref(std::string_view name, const NodeSet& to, bool optional) const
{
    same_definition(m_state, to.m_state, "the nodes that " + quoted(name) + " names");
    const SpecNode& set = m_state->at(to.m_node);
    // the literal key tells the literals of a graph apart, or its atoms: not the two, and no item of a row
    bool literals = set.preset == NodeKind::Goal || set.preset == NodeKind::Subgoal, atoms = false;
    bool other = set.each != k_none || set.preset == NodeKind::Action;
    for (const auto& [role, source] : set.sources)
    {
        if (!is_facts(m_state->at(source)) || rows_of(*m_state, source).any())
            other = true;
        else
            (detail::home_of(conjunction_of(*m_state, m_state->at(source))).literal ? literals : atoms) = true;
    }
    if (other || literals == atoms)
        invalid("rows " + m_state->at(rows_of(*m_state, m_node).input).name + ": " + std::string(name) +
                " can hold the literal keys of a set of goals or of a set of state atoms, and " + set.key +
                " is neither: use a column that names rows or actions, or two sets");
    SpecNode node;
    node.type = FieldType::Ref;
    node.optional = optional;
    node.target = RefTarget::Nodes;
    node.to = to.m_node;
    return RefColumn(m_state, column(name, node), rows_of(*m_state, m_node).from);
}

StateSource Rows::states(std::string_view name) const
{
    SpecNode node;
    node.type = FieldType::States;
    StateSource out(m_state, TermSource::States, column(name, node));
    out.m_from = rows_of(*m_state, m_node).from;
    return out;
}

LiteralSource Rows::signed_masks(std::string_view name) const
{
    SpecNode node;
    node.type = FieldType::SignedMasks;
    LiteralSource out(m_state, 0);
    out.m_field = column(name, node);
    out.m_from = rows_of(*m_state, m_node).from;
    return out;
}

Bindings Rows::bindings(std::string_view name) const
{
    SpecNode node;
    node.type = FieldType::TaggedBinding;
    return Bindings(m_state, column(name, node), rows_of(*m_state, m_node).from);
}

Rows Rows::from(u32 first) const
{
    if (first == 0)
        return *this;
    const RowsOf rows = rows_of(*m_state, m_node);
    if (first > k_max_view_start - rows.from)
        invalid("a view of the rows " + quoted(m_state->at(rows.input).name) + " starts at most at row " +
                std::to_string(k_max_view_start));
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::Items;
    node.input = rows.input;
    node.from = rows.from + first;
    node.key = rows_text(*m_state, node.input, node.from);
    std::lock_guard lock(m_state->mutex);
    return Rows(m_state, m_state->add(std::move(node), false));
}

RowRef Rows::first() const { return RowRef(m_state, m_node, Position::First); }
RowRef Rows::last() const { return RowRef(m_state, m_node, Position::Last); }

Ends Rows::pairs(u32 left, u32 right) const
{
    const RowsOf rows = rows_of(*m_state, m_node);
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::Pairs;
    node.input = rows.input;
    node.from = rows.from;
    node.left = left;
    node.right = right;
    node.key = rows_text(*m_state, rows.input, rows.from) + ".pairs(" + std::to_string(left) + ", " +
               std::to_string(right) + ")";
    std::lock_guard lock(m_state->mutex);
    return Ends(m_state, m_state->add(std::move(node), false));
}

Ends Rows::distinct(const RefColumn& left, const RefColumn& right) const
{
    same_definition(m_state, left.m_state, "the first column of distinct pairs");
    same_definition(m_state, right.m_state, "the second column of distinct pairs");
    const RowsOf rows = rows_of(*m_state, m_node);
    const std::string text = rows_text(*m_state, rows.input, rows.from);
    for (const RefColumn& column : {left, right})
    {
        const SpecNode& c = m_state->at(column.m_node);
        if (c.input != rows.input)
            invalid(text + ".distinct: " + c.key + " is no column of its rows");
        if (c.target != RefTarget::Rows)
            invalid(text + ".distinct: " + c.key + " names no rows, and distinct pairs are pairs of rows");
    }
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::Distinct;
    node.input = rows.input;
    node.from = rows.from;
    node.left = left.m_node;
    node.right = right.m_node;
    node.key = text + ".distinct(" + m_state->at(left.m_node).name + ", " + m_state->at(right.m_node).name + ")";
    std::lock_guard lock(m_state->mutex);
    return Ends(m_state, m_state->add(std::move(node), false));
}

RowRef Rows::item() const { return RowRef(m_state, m_node, Position::Item); }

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

BindingItems Bindings::items(SpecNode node, const std::string& actions) const
{
    const SpecNode& field = m_state->at(m_node);
    node.kind = HandleKind::View;
    node.op = SpecOp::ItemActions;
    node.input = field.input;
    node.from = m_from;
    node.field = m_node;
    node.key = field.key + ".bindings(" + actions + ")" +
               (m_from != 0 ? " of " + rows_text(*m_state, node.input, m_from) : "");
    std::lock_guard lock(m_state->mutex);
    return BindingItems(m_state, m_state->add(std::move(node), false));
}

BindingItems Bindings::of(const ActionFamily& actions) const
{
    same_definition(m_state, actions.m_state, "the action family");
    SpecNode node;
    node.family = actions.m_node;
    return items(std::move(node), m_state->at(actions.m_node).key);
}

BindingItems Bindings::of(std::string_view action, u32 arity) const
{
    if (action.empty())
        invalid("an action schema name is not empty");
    SpecNode node;
    node.name = action;
    node.arity = arity;
    return items(std::move(node), std::string(action) + "/" + std::to_string(arity));
}

RowRef BindingItems::item() const
{
    if (m_state->at(m_node).op != SpecOp::ItemActions)
        invalid("the actions " + key() + " are not of the rows of an input: they have no row");
    return RowRef(m_state, m_node, Position::Item);
}

BindingItems BindingItems::distinct(const RefColumn& ref) const
{
    same_definition(m_state, ref.m_state, "the reference column");
    const SpecNode& of = m_state->at(m_node);
    const SpecNode& column = m_state->at(ref.m_node);
    if (of.op != SpecOp::ItemActions)
        invalid("the distinct actions of a column are those of the rows of an input, not " + of.key);
    if (column.input != of.input)
        invalid(of.key + ".distinct: " + column.key + " is no column of its rows");
    if (column.target != RefTarget::Rows)
        invalid(of.key + ".distinct: " + column.key + " names no rows");
    SpecNode node = of;
    node.op = SpecOp::DistinctActions;
    node.a = m_node;
    node.field = ref.m_node;
    node.key = of.key + ".distinct(" + column.name + ")";
    std::lock_guard lock(m_state->mutex);
    return BindingItems(m_state, m_state->add(std::move(node), false));
}

Slots BindingItems::objects() const
{
    return Slots(m_state, {{ProjectionKind::BindingSlots, m_node, 0, 0, Position::Item, std::nullopt}});
}

Slots BindingItems::objects_as(Nullary nullary) const
{
    return Slots(m_state, {{ProjectionKind::BindingSlots, m_node, 0, 0, Position::Item, nullary}});
}

BindingItems ActionRows::of(const ActionFamily& actions) const
{
    same_definition(m_state, actions.m_state, "the action family");
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::Actions;
    node.family = actions.m_node;
    node.key = "actions.of(" + m_state->at(actions.m_node).key + ")";
    std::lock_guard lock(m_state->mutex);
    return BindingItems(m_state, m_state->add(std::move(node), false));
}

BindingItems ActionRows::of(std::string_view action, u32 arity) const
{
    if (action.empty())
        invalid("an action schema name is not empty");
    SpecNode node;
    node.kind = HandleKind::View;
    node.op = SpecOp::Actions;
    node.name = action;
    node.arity = arity;
    node.key = "actions.of(" + std::string(action) + "/" + std::to_string(arity) + ")";
    std::lock_guard lock(m_state->mutex);
    return BindingItems(m_state, m_state->add(std::move(node), false));
}

StateSource ActionRows::after() const { return StateSource(m_state, TermSource::After, k_none); }

NodeSource::NodeSource(std::string name, const LiteralSource& source) : role(std::move(name))
{
    for (const Facts& facts : source.literals())
        sources.push_back(facts);
}

NodeRef NodeSet::operator[](const SpecHandle& item) const
{
    same_definition(m_state, item.m_state, "the item of the node set " + quoted(key()));
    const SpecNode& set = m_state->at(m_node);
    const SpecNode& of = m_state->at(item.m_node);
    // the item itself has a node in the set, or its row has one
    const bool row = is_rows(of) || (names_rows(*m_state, set, rows_of(*m_state, item.m_node)) &&
                                     membership(*m_state, set, of).verdict == detail::Verdict::No);
    return NodeRef(m_state,
                   {{row ? ProjectionKind::Entity : ProjectionKind::Node, item.m_node, 0, m_node, Position::Item,
                     std::nullopt}},
                   m_node, {item.m_node});
}

NodeRef NodeSet::operator[](const LiteralSource& literals) const
{
    same_definition(m_state, literals.m_state, "the literals of the node set " + quoted(key()));
    std::vector<u32> items;
    for (const Facts& facts : literals.literals())
        items.push_back(facts.m_node);
    return NodeRef(m_state, {{ProjectionKind::Node, items.front(), 0, m_node, Position::Item, std::nullopt}}, m_node, items);
}

namespace
{
/// The rows that the row `position` of the declaration `id` can be: the item's, an end of pairs, or the first or last.
RowsOf rows_at(const SpecState& state, u32 id, Position position)
{
    const SpecNode& at = state.at(id);
    if (!is_ends(at))
        return rows_of(state, id);
    if (at.op == SpecOp::Pairs)
        return {at.input, at.from};
    // the children of a parent are what the second column names
    const SpecNode& pairs = at.op == SpecOp::Distinct ? at : state.at(at.a);
    const SpecNode& column =
        state.at(at.op == SpecOp::Distinct && position == Position::Left ? pairs.left : pairs.right);
    return {column.to, column.to_from};
}
}  // namespace

NodeRef NodeSet::operator[](const RowRef& row) const
{
    same_definition(m_state, row.m_state, "the row");
    const SpecNode& set = m_state->at(m_node);
    const RowsOf rows = rows_at(*m_state, row.m_node, row.position());
    const bool item = row.position() == Position::Item && names_rows(*m_state, set, rows);
    // a row that a column names may be outside the rows of the set: such a pair makes no tuple
    const bool named = is_ends(m_state->at(row.m_node)) && m_state->at(row.m_node).op != SpecOp::Pairs;
    if (!item && !over_rows(*m_state, set, rows.input, named ? k_max_view_start : rows.from))
        invalid("the node set " + quoted(set.key) + " has no node of every row of " +
                quoted(rows.after ? std::string(detail::k_action_rows) : rows_text(*m_state, rows.input, rows.from)) +
                ": a wrong node set");
    return NodeRef(m_state, {{ProjectionKind::Entity, row.m_node, 0, m_node, row.position(), std::nullopt}}, m_node,
                   {row.m_node});
}

NodeRef NodeSet::operator[](const RefColumn& ref) const
{
    same_definition(m_state, ref.m_state, "the reference column");
    const SpecNode& set = m_state->at(m_node);
    const SpecNode& column = m_state->at(ref.m_node);
    const bool fits = column.target == RefTarget::Nodes     ? column.to == m_node
                      : column.target == RefTarget::Actions ? names_rows(*m_state, set, {k_none, 0, true})
                                                            : over_rows(*m_state, set, column.to);
    if (!fits)
        invalid(column.key + " does not index the nodes " + set.key + ": it names " +
                (column.target == RefTarget::Actions ? "the actions of the call"
                 : column.target == RefTarget::Nodes ? "the nodes " + m_state->at(column.to).key
                                                     : "rows of " + quoted(m_state->at(column.to).name)));
    const u32 rows = column.input;
    return NodeRef(m_state, {{ProjectionKind::Ref, rows, 0, m_node, Position::Item, std::nullopt, ref.m_node}}, m_node,
                   {});
}

NodeRef NodeSet::at(const RefColumn& ref, const Facts& item) const
{
    same_definition(m_state, ref.m_state, "the reference column");
    same_definition(m_state, item.m_state, "the item of the node set " + quoted(key()));
    return NodeRef(m_state,
                   {{ProjectionKind::RefItem, item.m_node, 0, m_node, Position::Item, std::nullopt, ref.m_node}},
                   m_node, {});
}

namespace
{
/// The node sets of the preset, by name.
std::vector<NodeKind> preset_sets(const std::optional<FlatOptions>& preset)
{
    std::vector<NodeKind> out;
    if (preset)
        for (const NodeKind kind : {NodeKind::Goal, NodeKind::Subgoal, NodeKind::Action})
            if (names_node(*preset, kind))
                out.push_back(kind);
    return out;
}

SpecNode preset_set(NodeKind kind)
{
    SpecNode node;
    node.kind = HandleKind::Collection;
    node.name = to_string(kind);
    node.key = node.name;
    node.preset = kind;
    return node;
}
}  // namespace

// ------------------------------------------------------------------------------------------------ the definition

EncodingSpec::EncodingSpec(Nullary nullary) : m_state(std::make_shared<SpecState>()) { m_state->nullary = nullary; }

EncodingSpec EncodingSpec::preset(const FlatOptions& options)
{
    const PhysicalOptions physical = physical_options(options);
    if (physical != PhysicalOptions{})
        invalid("the layout, index_dtype, numeric_dtype, emit_counts, entity_arrays, statics, outputs and "
                "constant_labels are options of the encoder, not of a definition: pass them to the encoder");
    const FlatOptions given = normalized(options);
    if (given.horizon.mode != HorizonMode::None)
        return tree_preset(given);
    EncodingSpec spec;
    spec.m_state->preset = given;
    for (NodeKind kind : preset_sets(spec.m_state->preset))
        spec.m_state->add(preset_set(kind), true);
    return spec;
}

EncodingSpec EncodingSpec::tree_preset(const FlatOptions& o)
{
    const bool placed = o.max_goal_level != 0 && o.repeated_literals != RepeatedLiterals::Every;
    if (o.predicate_virtual_nodes)
        invalid("the definition of a horizon has no predicate virtual nodes: write predicate_virtual_nodes=False, or "
                "use the horizon's encoder");
    if (placed)
        invalid("the definition of a horizon lists a literal at each of its levels: write repeated_literals=\"every\", "
                "or use the horizon's encoder");
    const HorizonOptions& h = o.horizon;
    const bool rooted = h.root != RootPolicy::Exclude, full = h.mode == HorizonMode::Full;
    EncodingSpec spec(o.nullary);
    const Tree tree = spec.tree("tree", rooted);
    const StateSource now = spec.state(), at = tree.state;

    PredicateFilter goals;  // the predicates with goal relations
    goals.equality = o.equality;
    goals.compiled = o.include_derived != DerivedRelations::Domain;
    PredicateFilter atoms = goals;  // those with state relations
    atoms.types = true;
    atoms.static_predicates = o.include_static;
    atoms.derived = o.include_derived != DerivedRelations::None;
    const auto changing = [](PredicateFilter filter)
    {
        filter.static_predicates = filter.types = filter.equality = false;
        return filter;
    };

    // The nodes: a node per literal, with the role of its part at the root, and one per state.
    const auto part_of = [&](const LiteralSource& literals, const NodeName& name)
    {
        return !name.part || *name.part == GoalDerivation::Plain ? literals
               : *name.part == GoalDerivation::Satisfied         ? literals.true_in(now)
                                                                 : literals.false_in(now);
    };
    const auto levels_of = [&](NodeKind kind)
    {
        std::vector<LiteralSource> out;
        if (kind == NodeKind::Goal)
            out.push_back(spec.goal());
        for (u32 level = 1; kind == NodeKind::Subgoal && level <= o.max_goal_level; ++level)
            out.push_back(spec.subgoal(level));
        return out;
    };
    const auto label = [](const NodeName& name)
    { return name.part == GoalDerivation::Plain ? std::string(to_string(name.kind)) : name.str(); };
    std::array<std::optional<NodeSet>, 2> literal_nodes;
    for (const NodeKind kind : {NodeKind::Goal, NodeKind::Subgoal})
    {
        std::vector<NodeSource> parts;
        for (const NodeName& name : *o.nodes)
            if (name.kind == kind)
            {
                std::vector<SpecHandle> sources;
                for (const LiteralSource& literals : levels_of(kind))
                    for (const Facts& facts : part_of(literals, name).literals())
                        sources.push_back(facts);
                parts.emplace_back(label(name), std::move(sources));
            }
        if (!parts.empty())
            literal_nodes[kind == NodeKind::Goal ? 0 : 1] = spec.entities(to_string(kind), parts);
    }
    // the entities of a definition are in the order of the names of its sets: the goals, the subgoals, the states
    const NodeSet state = spec.entities("tree", {NodeSource("state", tree.nodes)});

    // The relations of the root and those of the nodes, a goal relation with the node of its literal behind the state.
    const auto objects = [&](const Facts& x) { return x.objects_as(o.nullary); };
    const auto of_root = [&](const NameTemplate& name, const Facts& x, const Slots& slots)
    {
        if (rooted)
            spec.relation(name, x, state[tree.nodes.first()] + slots);
        else
            spec.relation(name, x, slots);
    };
    const auto of_nodes = [&](const NameTemplate& name, const Facts& x, const Slots& slots)
    { spec.relation(name, x, state[x] + slots); };

    const PredicateFamily every = spec.each_domain_predicate(atoms);
    const PredicateFamily moving = spec.each_domain_predicate(changing(atoms));
    if (full && rooted)
    {
        PredicateFilter fixed = atoms;
        fixed.fluent = fixed.derived = false;
        if (o.include_static)
        {
            const PredicateFamily p = spec.each_domain_predicate(fixed);
            const Facts x = now.facts(p);
            of_root(p.name(), x, objects(x));
        }
        const Facts x = at.facts(moving);
        of_nodes(moving.name(), x, objects(x));
    }
    else
    {
        const Facts x = now.facts(every);
        of_root(every.name(), x, objects(x));
    }
    if (full && !rooted)
    {
        const Facts x = at.facts(moving);
        of_nodes(moving.name() + "[state]", x, objects(x));
    }
    if (h.mode == HorizonMode::Delta)
    {
        const PredicateFamily p = spec.each_domain_predicate(changing(goals));
        const Facts added = at.facts(p) - now.facts(p), deleted = now.facts(p) - at.facts(p);
        of_nodes("[+]" + p.name(), added, objects(added));
        of_nodes("[-]" + p.name(), deleted, objects(deleted));
    }

    const PredicateFamily wanted = spec.each_domain_predicate(goals);
    const PredicateFamily reached = spec.each_domain_predicate(changing(goals));
    for (u32 level = 0; level <= o.max_goal_level; ++level)
    {
        const LiteralSource literals = level == 0 ? spec.goal() : spec.subgoal(level);
        const std::optional<NodeSet>& nodes = literal_nodes[level == 0 ? 0 : 1];
        const GoalClasses have = goal_nodes(o, level == 0 ? NodeKind::Goal : NodeKind::Subgoal).nodes;
        const std::string mark = "[" + std::string(level, 's') + "g]";
        for (const i32 sign : {1, -1})
        {
            const std::string side = sign > 0 ? "[+]" : "[-]";
            const auto slots = [&](GoalDerivation part, const Facts& x, bool anchored = false)
            {
                const bool carries = nodes && (horizon_goals(h, part, anchored).listed & ~have) == 0;
                return carries ? (*nodes)[x] + objects(x) : objects(x);
            };
            const auto root = [&](GoalDerivation part, const char* suffix, const Facts& x)
            { of_root(side + wanted.name() + mark + suffix, x, slots(part, x)); };
            const Facts want = literals.facts(wanted, sign);
            if (o.goal_derivations.contains(GoalDerivation::Plain))
                root(GoalDerivation::Plain, "", want);
            for (const GoalDerivation part : {GoalDerivation::Satisfied, GoalDerivation::Unsatisfied})
            {
                if (!o.goal_derivations.contains(part))
                    continue;
                const bool satisfied = part == GoalDerivation::Satisfied;
                const std::string suffix = satisfied ? "[sat]" : "[unsat]";
                const auto in = [&](const StateSource& where)
                { return satisfied ? want.true_in(where) : want.false_in(where); };
                const bool everywhere = full && (satisfied || h.unsatisfied_at == UnsatisfiedAt::States);
                if (!everywhere || !rooted)
                    root(part, suffix.c_str(), in(now));
                if (everywhere)
                {
                    const Facts x = in(at);
                    of_nodes(side + wanted.name() + mark + suffix + (rooted ? "" : "[state]"), x,
                             slots(part, x, !rooted));
                }
            }
            for (const GoalDerivation part : {GoalDerivation::AddedSatisfied, GoalDerivation::AddedUnsatisfied})
                if (o.goal_derivations.contains(part))
                {
                    const Facts all = literals.facts(reached, sign);
                    const bool satisfied = part == GoalDerivation::AddedSatisfied;
                    const Facts x = satisfied ? all.false_in(now).true_in(at) : all.true_in(now).false_in(at);
                    of_nodes(side + reached.name() + mark + (satisfied ? "[sat+]" : "[sat-]"), x, slots(part, x));
                }
        }
    }

    // The edges: the action that leads to a node, and the kin of the nodes.
    if (o.include_actions)
    {
        const ActionFamily actions = spec.each_normalized_action_family();
        const BindingItems x = tree.actions.of(actions).distinct(tree.dst);
        spec.relation(actions.qualified_name(), x, state[tree.dst] + x.objects_as(Nullary::Arity0));
    }
    if (h.parent_relation || h.sibling_relation || h.cousin_relation)
    {
        const Ends parents = tree.edges.distinct(tree.src, tree.dst);
        const auto pairs = [&](const char* name, const Ends& x)
        { spec.relation(name, x, state[x.left()] + state[x.right()]); };
        if (h.parent_relation)
            pairs("_parent_", parents);
        if (h.sibling_relation)
            pairs("_sibling_", parents.siblings());
        if (h.cousin_relation)
            pairs("_cousin_", parents.cousins());
    }

    for (const NodeName& name : o.targets)
    {
        if (name.kind == NodeKind::State)
        {
            if (h.root == RootPolicy::EncodeOnly)
                spec.targets("state", state[tree.nodes.from(1)]);
            else
                spec.targets("state", state);
            continue;
        }
        const NodeSet& nodes = *literal_nodes[name.kind == NodeKind::Goal ? 0 : 1];
        for (const LiteralSource& literals : levels_of(name.kind))
            spec.targets(label(name), nodes[part_of(literals, name)]);
    }
    return spec;
}

Facts EncodingSpec::facts(const PredicateRef& predicate, std::optional<PredicateKind> kind)
{
    return state().facts(predicate, kind);
}

StateSource EncodingSpec::state() const { return StateSource(m_state, TermSource::State, k_none); }

StateSource EncodingSpec::previous() const
{
    for (const std::string_view name : {"previous", "previous_derived"})
    {
        std::lock_guard lock(m_state->mutex);
        if (m_state->by_key.contains(std::pair{HandleKind::Input, std::string(name)}))
            invalid("the input " + quoted(name) + " is named like the operand of the previous state (spec.previous): "
                    "rename it");
    }
    return StateSource(m_state, TermSource::Previous, k_none);
}

LiteralSource EncodingSpec::goal() const { return LiteralSource(m_state, 0); }

LiteralSource EncodingSpec::subgoal(u32 level) const
{
    if (level < 1 || level > 3)
        invalid("the subgoal levels are 1 to 3, not " + std::to_string(level));
    if (m_state->preset && level > m_state->preset->max_goal_level)
        invalid("subgoal(" + std::to_string(level) + "): the preset has " +
                (m_state->preset->max_goal_level == 0
                     ? "no subgoal levels"
                     : "the subgoal levels up to " + std::to_string(m_state->preset->max_goal_level)) +
                ": write max_goal_level=" + std::to_string(level));
    return LiteralSource(m_state, level);
}

ActionRows EncodingSpec::actions() const { return ActionRows(m_state); }

namespace
{
SpecNode input_node(const SpecState& state, std::string_view name, InputKind kind, bool optional)
{
    for (std::string_view rest = name;;)
    {
        const usize dot = rest.find('.');
        if (!is_identifier(rest.substr(0, dot)))
            invalid("an input's name is an identifier, or identifiers joined by dots, not " + quoted(name));
        if (dot == std::string_view::npos)
            break;
        rest.remove_prefix(dot + 1);
    }
    if (name == "state")
        invalid("the input name 'state' is reserved for the encoded state");
    if (is_core_operand(name.substr(0, name.find('.'))))
        invalid("the input name " + quoted(name) + " is the name of a core operand of an encode call");
    for (const SpecNode& other : state.nodes)
        if (other.kind == HandleKind::Input &&
            (other.name.starts_with(std::string(name) + ".") || name.starts_with(other.name + ".")))
            invalid("the inputs " + quoted(other.name) + " and " + quoted(name) +
                    ": one name is the group of the other: use another name");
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
    return StateWords(m_state, m_state->add(input_node(*m_state, name, InputKind::StateWords, optional), true));
}

Rows EncodingSpec::rows(std::string_view name, u32 keep_last, bool optional)
{
    if (keep_last == 0)
        invalid("the rows " + quoted(name) + " retain at least one row (keep_last >= 1)");
    std::lock_guard lock(m_state->mutex);
    SpecNode node = input_node(*m_state, name, InputKind::Rows, optional);
    node.keep_last = keep_last;
    return Rows(m_state, m_state->add(std::move(node), true));
}

Tree EncodingSpec::tree(std::string_view name, bool root)
{
    const std::string group(name);
    std::lock_guard lock(m_state->mutex);
    const auto declared = [&](const std::string& input) -> Rows
    {
        const auto found = m_state->by_key.find(std::pair{HandleKind::Input, input});
        return found == m_state->by_key.end() ? rows(input) : typed<Rows>(SpecHandle(m_state, found->second));
    };
    Rows nodes = declared(group + ".nodes");
    if (!root)
        nodes = nodes.from(1);
    const Rows edges = declared(group + ".edges");
    const StateSource state = nodes.states("state");
    const RefColumn src = edges.ref("src", nodes), dst = edges.ref("dst", nodes);
    return {nodes, edges, state, src, dst, edges.bindings("actions")};
}

namespace
{
/// The text of the items of a source in an error: the literals or atoms, the actions, or the rows.
std::string items_text(const SpecState& state, const SpecNode& source)
{
    if (is_facts(source))
        return detail::home_name(detail::home_of(conjunction_of(state, source)), about(source));
    return is_rows(source) ? quoted(source.key) : is_actions(source) && source.family == k_none ? source.name
                                                                                                 : source.key;
}

/// Whether an item of `source` can have a node in the set `other` already.
detail::Verdict shares_items(const SpecState& state, const SpecNode& source, const SpecNode& other)
{
    using detail::Verdict;
    if (is_facts(source))
    {
        Verdict out = Verdict::No;
        const detail::Conjunction x = conjunction_of(state, source);
        for (const detail::Conjunction& part : facts_of_set(state, other))
            out = std::max(out, detail::overlap(x, part));
        return out;
    }
    if (is_rows(source))
    {
        const u32 id = source.kind == HandleKind::Input ? state.by_key.at(std::pair{HandleKind::Input, source.key})
                                                        : source.input;
        return over_rows(state, other, id) ? Verdict::Yes : Verdict::No;
    }
    if (other.preset)
        return other.preset == NodeKind::Action && source.op == SpecOp::Actions ? Verdict::Yes : Verdict::No;
    return std::ranges::any_of(other.sources,
                               [&](const auto& s)
                               {
                                   const SpecNode& of = state.at(s.second);
                                   return is_actions(of) && share_actions(source, of);
                               })
               ? Verdict::Yes
               : Verdict::No;
}

}  // namespace

NodeSet EncodingSpec::entities(std::string_view name, const std::vector<NodeSource>& each,
                               const std::vector<std::pair<std::string, Field>>& fields)
{
    const std::string what = "entities " + std::string(name);
    check_set_name(name);
    std::lock_guard lock(m_state->mutex);
    m_state->require_open();
    for (NodeKind kind : preset_sets(m_state->preset))
        if (name == to_string(kind))
            invalid("the preset has the node set " + quoted(name) + ": use spec.nodes[\"" + std::string(name) +
                    "\"], or another name");
    if (m_state->by_key.contains(std::pair{HandleKind::Collection, std::string(name)}))
        invalid("the definition already has the node set " + quoted(name));
    SpecNode node;
    node.kind = HandleKind::Collection;
    node.name = name;
    node.key = name;
    for (const NodeSource& source : each)
        for (const SpecHandle& of : source.sources)
        {
            same_definition(m_state, of.m_state, "a source of the node set " + quoted(name));
            const SpecNode& x = m_state->at(of.m_node);
            if ((!is_facts(x) && !is_actions(x) && !is_rows(x)) || x.op == SpecOp::DistinctActions)
                invalid(what + ": a source is facts or literals, actions, or the rows of an input, not " + x.key);
            const std::string role = source.role.empty() ? std::string(name) : source.role;
            check_builtin_name(role, meaning_of(*m_state, x), m_state->preset, what, false);
            const RowsOf rows = rows_of(*m_state, of.m_node);
            for (const auto& [other_role, other] : node.sources)
            {
                if (const RowsOf others = rows_of(*m_state, other);
                    rows.input != k_none && rows.input == others.input && rows.from != others.from)
                    invalid(what + ": its sources are of two views of one input, " +
                            quoted(rows_text(*m_state, others.input, others.from)) + " and " +
                            quoted(rows_text(*m_state, rows.input, rows.from)) + ": use one view, or two sets");
                SpecNode alone;
                alone.sources = {{other_role, other}};
                if (shares_items(*m_state, x, alone) == detail::Verdict::Yes)
                    invalid(what + ": " + items_text(*m_state, x) + " can be in two of the sources, and an item has one "
                            "node: write sources that share none (a & b, a - b)");
            }
            node.sources.emplace_back(role == name ? std::string() : role, of.m_node);
        }
    if (node.sources.empty())
        invalid(what + ": a node set has at least one source");
    for (const auto& [role, source] : node.sources)
    {
        const SpecNode& x = m_state->at(source);
        const auto refuse_shared = [&](const SpecNode& other, const std::string& use)
        {
            if (shares_items(*m_state, x, other) == detail::Verdict::Yes)
                invalid(what + ": " + items_text(*m_state, x) + " already has nodes in " + other.name +
                        ", and an item has one node: use " + use + ", or one set with two roles");
        };
        for (NodeKind kind : preset_sets(m_state->preset))
            refuse_shared(preset_set(kind), "spec.nodes[\"" + std::string(to_string(kind)) + "\"]");
        for (const SpecNode& other : m_state->nodes)
            if (other.kind == HandleKind::Collection && !other.preset &&
                !(m_state->restoring && other.each == source && node.sources.size() == 1))
                refuse_shared(other, other.name);
    }
    // a set over all rows of one input has their fields
    if (node.sources.size() == 1 && m_state->at(node.sources.front().second).kind == HandleKind::Input)
    {
        node.each = node.sources.front().second;
        node.role = node.sources.front().first;
        node.sources.clear();
    }
    else if (!fields.empty())
        invalid(what + ": a set over all rows of one input exports fields, a set over other sources has none");
    std::set<std::string, std::less<>> exported;
    for (const auto& [field_name, field] : fields)
    {
        same_definition(m_state, field.m_state, "the field " + quoted(field_name));
        if (!is_identifier(field_name) || field_name == "offsets" || field_name == "entity")
            invalid("an exported field's name is an identifier other than 'offsets' and 'entity', not " +
                    quoted(field_name));
        if (field.kind() != HandleKind::Field || m_state->at(field.m_node).input != node.each)
            invalid("the field " + quoted(field_name) + " of node set " + quoted(name) + " is not a field of " +
                    quoted(m_state->at(node.each).name));
        if (!exported.insert(field_name).second)
            invalid("the node set " + quoted(name) + " exports two fields named " + quoted(field_name));
        if (m_state->at(field.m_node).type != FieldType::I32)
            invalid("the column " + quoted(m_state->at(field.m_node).key) + " of node set " + quoted(name) +
                    " is no field: a node set exports the columns of integers");
        node.fields.emplace_back(field_name, field.m_node);
    }
    check_set_outputs(*m_state, node);
    return NodeSet(m_state, m_state->add(std::move(node), true));
}

namespace
{
/// The text of the items `x` of a target group or a relation that have no node in the set, or two.
[[noreturn]] void refuse_member(const std::string& what, const SpecNode& set, const detail::Naming& m)
{
    if (m.verdict != detail::Verdict::No)
        invalid(what + ": an item has two nodes in " + set.key + ", one as " + detail::home_text(m.homes[0], "{name}") +
                " and one as " + detail::home_text(m.homes[1], "{name}") + ": use two sets");
    invalid(what + ": not every item is one of the nodes " + set.key + ": write the intersection with its sources");
}
}  // namespace

void EncodingSpec::targets(std::string_view group, const NodeSet& nodes)
{
    targets(group, NodeRef(m_state, {}, nodes.m_node, {}));
}

void EncodingSpec::targets(std::string_view group, const NodeRef& nodes)
{
    using detail::Verdict;
    const std::string what = "targets " + std::string(group);
    same_definition(m_state, nodes.m_state, what + ": the node set");
    std::lock_guard lock(m_state->mutex);
    m_state->require_open();
    const SpecNode& set = m_state->at(nodes.m_set);
    if (set.kind != HandleKind::Collection)
        invalid(what + ": a target group lists the nodes of a node set, not " + set.key);
    for (const Slots::Term& t : nodes.terms())
        if (t.kind == ProjectionKind::Ref || t.kind == ProjectionKind::RefItem || t.position != Position::Item)
            invalid(what + ": a target group lists the nodes of items, and several items can name one node by a "
                    "reference, an end or a fixed row: list the rows of " + set.key);
    // the facts, actions or rows that a declaration lists, all of the set without items
    const auto items_of = [&](const std::vector<u32>& items)
    {
        std::vector<u32> out = items;
        if (items.empty() && set.each != k_none)
            out = {set.each};
        else if (items.empty())
            for (const auto& [role, source] : set.sources)
                out.push_back(source);
        return out;
    };
    std::vector<u32> sources = nodes.m_items;
    std::ranges::sort(sources, {}, [&](u32 id) -> const std::string& { return m_state->at(id).key; });
    const auto facts_of = [&](const std::vector<u32>& items)
    {
        std::vector<detail::Conjunction> out;
        if (items.empty())
            return facts_of_set(*m_state, set);
        for (u32 id : items)
            if (is_facts(m_state->at(id)))
                out.push_back(conjunction_of(*m_state, m_state->at(id)));
        return out;
    };
    // what the items of a source are in the set
    const auto homes_in_set = [&](const detail::Conjunction& x)
    { return detail::naming(x, facts_of_set(*m_state, set)).homes; };
    for (u32 id : sources)
    {
        const SpecNode& x = m_state->at(id);
        if (is_rows(x))
        {
            if (const RowsOf rows = rows_of(*m_state, id); !over_rows(*m_state, set, rows.input, rows.from))
                refuse_member(what, set, {});
            continue;
        }
        if (!is_facts(x) && !is_actions(x))
            invalid(what + ": the items are facts, actions or rows with nodes in " + set.key + ", not " + x.key);
        const detail::Naming m = membership(*m_state, set, x);
        if (const RowsOf rows = rows_of(*m_state, id); m.verdict == Verdict::No && names_rows(*m_state, set, rows))
            invalid(what + ": the source has items per " +
                    (rows.after ? "action" : "row of " + m_state->at(rows.input).name) +
                    " and names the node of their row, which several of them share");
        if (m.verdict == Verdict::No || m.twice)
            refuse_member(what, set, m);
        if (is_facts(x))
            if (const detail::Conjunction facts = conjunction_of(*m_state, x);
                !facts.rows.empty() &&
                std::ranges::any_of(m.homes, [](const detail::Home& home) { return home.rows.empty(); }))
                invalid(what + ": the source has items per " +
                        (facts.rows == detail::k_action_rows ? "action" : "row of " + facts.rows) + " and " + set.key +
                        " has nodes per graph");
    }
    // the group's name says what its nodes are
    NodeMeaning meaning{true, true, true, true, true};
    const auto narrow = [&](const NodeMeaning& m)
    {
        meaning = {meaning.goal && m.goal, meaning.subgoal && m.subgoal, meaning.action && m.action,
                   meaning.atom && m.atom, meaning.row && m.row};
    };
    if (set.preset)
        narrow({*set.preset == NodeKind::Goal, *set.preset == NodeKind::Subgoal, *set.preset == NodeKind::Action, false,
                false});
    for (u32 id : items_of(sources))
    {
        const SpecNode& x = m_state->at(id);
        if (!is_facts(x))
            narrow(meaning_of(*m_state, x));
        else
            for (const detail::Home& home : homes_in_set(conjunction_of(*m_state, x)))
                narrow(meaning_of(home));
    }
    check_builtin_name(group, meaning, m_state->preset, what, true);
    // a node is listed once
    const auto twice = [&](const std::vector<detail::Conjunction>& other)
    {
        for (const detail::Conjunction& x : facts_of(sources))
            for (const detail::Conjunction& y : other)
                if (detail::shared(x, y) == Verdict::Yes &&
                    std::ranges::any_of(homes_in_set(x), [&, in = homes_in_set(y)](const detail::Home& home)
                                        { return std::ranges::find(in, home) != in.end(); }))
                    return true;
        return false;
    };
    const auto twice_other = [&](const std::vector<u32>& items)
    {
        for (u32 x : items_of(sources))
            for (u32 y : items_of(items))
            {
                const SpecNode &a = m_state->at(x), &b = m_state->at(y);
                if ((is_rows(a) && is_rows(b) && rows_of(*m_state, x).input == rows_of(*m_state, y).input) ||
                    (is_actions(a) && is_actions(b) && share_actions(a, b)))
                    return true;
            }
        return false;
    };
    for (const detail::TargetDeclaration& other : m_state->targets)
        if (other.set == nodes.m_set &&
            (twice(facts_of(other.sources)) || twice_other(other.sources) ||
             (set.preset == NodeKind::Action && (sources.empty() || other.sources.empty()))))
            invalid(what + ": " + other.group + " and " + std::string(group) +
                    " can list one node, and a node is listed once");
    if (set.preset && names_target(*m_state->preset, *set.preset) &&
        (*set.preset == NodeKind::Action || twice(detail::preset_literals(*m_state->preset, *set.preset, true))))
        invalid(what + ": the preset's targets already list nodes of " + set.key + ", and a node is listed once");
    m_state->targets.push_back({std::string(group), nodes.m_set, std::move(sources)});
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

namespace
{
/// How the facts `x` of the rows of an input are named in a node set in the row that the reference `column` names: the
/// facts of that row are those with the states that x reads by the column.
detail::Naming named_naming(const SpecState& state, const SpecNode& set, const SpecNode& x, const SpecNode& column)
{
    const detail::Conjunction there =
        detail::in_named_row(conjunction_of(state, x), column.key, state.at(column.to).name);
    std::vector<detail::Conjunction> parts = facts_of_set(state, set);
    std::erase_if(parts, [&](const detail::Conjunction& part) { return part.rows != there.rows; });
    return detail::naming(there, parts);
}
}  // namespace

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
    const bool facts = is_facts(source), actions = is_actions(source);
    if (!facts && !actions && !is_rows(source) && !is_ends(source))
        invalid("the source of relation " + quoted(name) +
                " is facts or literals, actions, the rows of an input, or pairs of rows, not " + source.key);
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
    for (const Slots::Term& term : slots.terms())
    {
        const SpecNode& of = m_state->at(term.source);
        const RowsOf rows = rows_of(*m_state, each.m_node);
        if (term.kind == ProjectionKind::RowObject)
        {
            if (source.op == SpecOp::DistinctActions || rows.input != rows_of(*m_state, term.source).input)
                invalid("relation " + quoted(name) + ": " + m_state->at(term.field).key +
                        " is no column of the row of an item of " + source.key + ": an invalid projection");
            continue;
        }
        if (term.kind == ProjectionKind::Ref || term.kind == ProjectionKind::RefItem)
        {
            const SpecNode& column = m_state->at(term.field);
            const SpecNode& set = m_state->at(term.collection);
            if (source.kind == HandleKind::View && source.op == SpecOp::DistinctActions
                    ? source.field != term.field
                    : rows.input != column.input)
                invalid("relation " + quoted(name) + ": " + column.key + " is no column of the rows of its items (" +
                        source.key + "): an invalid projection");
            if (term.kind == ProjectionKind::Ref)
                continue;
            if (term.source != each.m_node || !facts || column.target != RefTarget::Rows)
                invalid("relation " + quoted(name) + ": " + set.key +
                        "[reference, x] is the node of the relation's own "
                        "facts x in the row that a column names: an invalid projection");
            const detail::Naming m = named_naming(*m_state, set, source, column);
            if (m.verdict == detail::Verdict::No || m.twice)
                invalid("relation " + quoted(name) + ": not every item is an atom with a node of " + set.key +
                        " in the row that " + column.key + " names: write the intersection with the facts of that row");
            continue;
        }
        if (term.kind == ProjectionKind::Entity &&
            (term.position == Position::First || term.position == Position::Last))
            continue;
        if (term.kind == ProjectionKind::Entity || term.kind == ProjectionKind::Node)
        {
            const SpecNode& set = m_state->at(term.collection);
            if (term.source != each.m_node)
                invalid("relation " + quoted(name) + ": a slot has the node of an item of " + of.key + " in " + set.key +
                        ", the relation's items are " + source.key + ": an invalid projection");
            if (term.kind == ProjectionKind::Node)
                if (const detail::Naming m = membership(*m_state, set, source);
                    m.verdict == detail::Verdict::No || m.twice)
                {
                    if (!m.twice && facts && names_some_actions(*m_state, set, rows))
                        invalid("relation " + quoted(name) + ": an item is a fact of any " +
                                (rows.after ? "action" : "row of " + m_state->at(rows.input).name) + ", and " +
                                set.key + " has nodes of some actions alone: make it a set over every action, of "
                                "each_normalized_action_family()");
                    refuse_member("relation " + name, set, m);
                }
            continue;
        }
        // the objects of a source over the same predicate or family are those of the relation's items
        const bool aligned = (facts && is_facts(of) && of.family == source.family && of.name == source.name &&
                              of.arity == source.arity) ||
                             (actions && is_actions(of) && of.family == source.family && of.name == source.name &&
                              of.arity == source.arity);
        if (!aligned && term.source != each.m_node)
            invalid("relation " + quoted(name) + ": the objects of " + of.key + " are not the objects of its items (" +
                    source.key + "): an invalid projection");
    }
    if (slots.terms().empty() &&
        !(facts && source.arity == 0 && !family && conjunction_of(*m_state, source).rows.empty()))
        invalid("relation " + quoted(name) + " has no slot: only the facts of a nullary predicate (at most one tuple "
                "per graph) make a relation without slots");
    SpecNode node;
    node.kind = HandleKind::Relation;
    node.name = name;
    // one template may name the members of several families: {name} of the predicates and {name} of the actions
    node.key = family ? name + " over " + m_state->at(source.family).key : name;
    node.each = each.m_node;
    node.slots = slots.terms();
    if (family)
        node.name_template = name_template.tokens();
    std::lock_guard lock(m_state->mutex);
    return RelationHandle(m_state, m_state->add(std::move(node), true));
}

void EncodingSpec::tuple_targets(const RelationHandle& relation, std::string_view group)
{
    if (!is_identifier(group))
        invalid("a target group's name is an identifier, not " + quoted(group));
    for (std::string_view builtin : listed(k_target_group_names, k_basic_target_groups, m_state->preset))
        if (group == builtin && group != "history")
            invalid("the target group " + quoted(group) + " is a built-in group of the preset: the targets of an event "
                    "log take 'history' or a group of the definition");
    std::lock_guard lock(m_state->mutex);
    m_state->require_open();
    m_state->nodes.at(relation.m_node).group = group;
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
    out->nullary = preset ? Nullary::Auxiliary : nullary;
    program_index.assign(nodes.size(), k_none);

    // inputs and their fields, by name
    std::vector<u32> inputs, collections, relations;
    for (u32 id = 0; id < nodes.size(); ++id)
    {
        const HandleKind kind = nodes[id].kind;
        if (kind == HandleKind::Input)
            inputs.push_back(id);
        else if (kind == HandleKind::Collection && !nodes[id].preset)
            collections.push_back(id);
        else if (kind == HandleKind::Relation)
            relations.push_back(id);
    }
    // the families that the sources of relations, node sets and targets range over, by key
    std::vector<u32> families;
    const auto add_family = [&](u32 id)
    {
        const SpecNode& source = nodes[id];
        if (is_family_view(source) && std::ranges::find(families, source.family) == families.end())
            families.push_back(source.family);
    };
    for (u32 id : relations)
        add_family(nodes[id].each);
    for (u32 id : collections)
        for (const auto& [role, source] : nodes[id].sources)
            add_family(source);
    for (const TargetDeclaration& t : targets)
        for (u32 source : t.sources)
            add_family(source);
    std::ranges::sort(families, [&](u32 x, u32 y) { return nodes[x].key < nodes[y].key; });
    for (u32 id : families)
    {
        program_index[id] = static_cast<u32>(out->families.size());
        out->families.push_back({nodes[id].family_kind, nodes[id].filter, nodes[id].key});
    }
    const auto by_name = [&](u32 x, u32 y) { return nodes[x].name < nodes[y].name; };
    std::ranges::sort(inputs, by_name);
    std::ranges::sort(collections, by_name);
    std::ranges::sort(relations, [&](u32 x, u32 y)
                      { return std::tie(nodes[x].name, nodes[x].key) < std::tie(nodes[y].name, nodes[y].key); });
    for (u32 k = 0; k < inputs.size(); ++k)
        program_index[inputs[k]] = k;
    for (u32 k = 0; k < collections.size(); ++k)
        program_index[collections[k]] = k;
    for (u32 id : inputs)
    {
        const SpecNode& node = nodes[id];
        SpecProgram::Input input{node.name, node.input_kind, node.optional, node.keep_last, {}};
        std::vector<u32> fields;
        for (u32 f = 0; f < nodes.size(); ++f)
            if (nodes[f].kind == HandleKind::Field && nodes[f].input == id)
                fields.push_back(f);
        std::ranges::sort(fields, by_name);
        for (u32 f : fields)
        {
            program_index[f] = static_cast<u32>(input.fields.size());
            const SpecNode& column = nodes[f];
            SpecProgram::Field field{column.name, column.type, column.arity, column.optional, column.target, k_none,
                                     column.to_from, std::nullopt};
            if (column.to != k_none && nodes[column.to].preset)
                field.preset = nodes[column.to].preset;
            else if (column.to != k_none)
                field.to = program_index[column.to];
            input.fields.push_back(std::move(field));
        }
        out->inputs.push_back(std::move(input));
    }

    // operators: a post-order walk from the node sets and relations by name and the targets by group, deduplicated by
    // key, so the form does not depend on the order of the declarations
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
            op.input = program_index[id];
            op.arity = out->inputs[op.input].list_arity();
            op.op = op.arity != 0 ? SpecOp::Rows : SpecOp::Items;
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
            if (node.op == SpecOp::Distinct)
                op.left = program_index[node.left], op.right = program_index[node.right];
            op.from = node.from;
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
            for (const NodeTerm& t : node.terms)
                op.terms.push_back(
                    {t.term.mask.source, t.of != k_none ? program_index[t.of] : t.term.mask.level, t.term.holds,
                     t.term.mask.source == TermSource::States ? program_index[nodes[t.of].input] : k_none,
                     t.ref != k_none ? program_index[t.ref] : k_none});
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
        std::vector<std::pair<std::string, u32>> sources = node.sources;
        // the rows of a plain list have no fields: a set over them has them for its source
        if (node.each != k_none && out->inputs[program_index[node.each]].list_arity() != 0)
            sources = {{node.role, node.each}};
        else if (node.each != k_none)
            collection.input = program_index[node.each], collection.role = node.role;
        std::ranges::sort(sources, {}, [&](const auto& source) -> const std::string& { return nodes[source.second].key; });
        for (const auto& [role, source] : sources)
            collection.sources.push_back({lower(lower, source), role});
        std::ranges::sort(collection.sources);
        collection.history = node.history;
        std::vector<std::pair<std::string, u32>> fields = node.fields;
        std::ranges::sort(fields);
        for (const auto& [name, field] : fields)
            collection.fields.push_back({name, program_index[field]});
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
        relation.target = node.group;
        std::set<u32> used;
        for (const Slots::Term& term : node.slots)
        {
            SpecProgram::Projection projection;
            projection.kind = term.kind;
            projection.column = term.column;
            projection.nullary = term.nullary;
            if (term.kind == ProjectionKind::Entity || term.kind == ProjectionKind::Node)
            {
                projection.preset = nodes[term.collection].preset;
                projection.collection = program_index[term.collection];
                projection.position = term.position;
                if (!projection.preset)
                    used.insert(projection.collection);
                if (term.position == Position::First || term.position == Position::Last)
                {
                    const RowsOf rows = rows_of(*this, term.source);
                    projection.input = program_index[rows.input];
                    projection.from = rows.from;
                }
            }
            if (term.field != k_none)
            {
                projection.input = program_index[nodes[term.field].input];
                projection.field = program_index[term.field];
            }
            if (term.kind == ProjectionKind::Ref || term.kind == ProjectionKind::RefItem)
            {
                projection.preset = nodes[term.collection].preset;
                projection.collection = program_index[term.collection];
                if (!projection.preset)
                    used.insert(projection.collection);
            }
            // the objects of the items of a plain list
            if (term.kind == ProjectionKind::RowObject && out->operators[relation.producer].op == SpecOp::Rows)
            {
                projection.kind = ProjectionKind::Object;
                projection.input = projection.field = k_none;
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
    const auto target_order = [&](const TargetDeclaration& t)
    {
        std::vector<std::string_view> keys;
        for (u32 source : t.sources)
            keys.push_back(nodes[source].key);
        return std::tuple(std::string_view(t.group), std::string_view(nodes[t.set].key), std::move(keys));
    };
    std::vector<const TargetDeclaration*> listed;
    for (const TargetDeclaration& t : targets)
        listed.push_back(&t);
    std::ranges::sort(listed, {}, [&](const TargetDeclaration* t) { return target_order(*t); });
    for (const TargetDeclaration* declared : listed)
    {
        const TargetDeclaration& t = *declared;
        SpecProgram::Target target{t.group, program_index[t.set], nodes[t.set].preset, {}};
        for (u32 source : t.sources)
            target.sources.push_back(lower(lower, source));
        std::ranges::sort(target.sources);
        out->targets.push_back(std::move(target));
    }
    std::ranges::sort(out->targets, {}, [](const SpecProgram::Target& t)
                      { return std::tie(t.group, t.preset, t.collection, t.sources); });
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
    if (found != m_state->by_key.end())
        return SpecHandle(m_state, found->second);
    u32 named = k_none;
    for (u32 id = 0; kind == HandleKind::Relation && id < m_state->nodes.size(); ++id)
        if (const SpecNode& node = m_state->nodes[id]; node.kind == kind && node.name == key)
        {
            if (named != k_none)
                invalid("the definition has two relation templates " + quoted(key) + ": " +
                        quoted(m_state->nodes[named].key) + " and " + quoted(node.key));
            named = id;
        }
    if (named == k_none)
        invalid("the definition has no " + std::string(to_string(kind)) + " " + quoted(key));
    return SpecHandle(m_state, named);
}

RelationHandle EncodingSpec::relation(std::string_view name) const
{
    const SpecHandle h = handle(HandleKind::Relation, name);
    return RelationHandle(h.m_state, h.m_node);
}

NodeSet EncodingSpec::nodes(std::string_view name) const
{
    const SpecHandle h = handle(HandleKind::Collection, name);
    return NodeSet(h.m_state, h.m_node);
}

std::vector<std::string> EncodingSpec::node_names() const
{
    std::lock_guard lock(m_state->mutex);
    std::vector<std::string> out, declared;
    for (NodeKind kind : preset_sets(m_state->preset))
        out.emplace_back(to_string(kind));
    for (const SpecNode& node : m_state->nodes)
        if (node.kind == HandleKind::Collection && !node.preset)
            declared.push_back(node.name);
    std::ranges::sort(declared);
    out.append_range(declared);
    return out;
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
        fits = is_facts(node), name = "the facts of a predicate";
    else if constexpr (std::is_same_v<H, StateWords>)
        fits = input(InputKind::StateWords), name = "a state-words input";
    else if constexpr (std::is_same_v<H, Rows>)
        fits = is_rows(node), name = "the rows of an input";
    else if constexpr (std::is_same_v<H, Field>)
        fits = node.kind == HandleKind::Field, name = "a field";
    else if constexpr (std::is_same_v<H, RefColumn>)
        fits = node.kind == HandleKind::Field && node.type == FieldType::Ref, name = "a reference column";
    else if constexpr (std::is_same_v<H, Bindings>)
        fits = node.kind == HandleKind::Field && node.type == FieldType::TaggedBinding, name = "a column of actions";
    else if constexpr (std::is_same_v<H, BindingItems>)
        fits = is_actions(node), name = "the actions of a call or of items";
    else if constexpr (std::is_same_v<H, PredicateFamily>)
        fits = node.kind == HandleKind::Family && node.family_kind == FamilyKind::Predicates,
        name = "a predicate family";
    else if constexpr (std::is_same_v<H, ActionFamily>)
        fits = node.kind == HandleKind::Family && node.family_kind == FamilyKind::Actions, name = "an action family";
    else if constexpr (std::is_same_v<H, Ends>)
        fits = is_ends(node), name = "pairs of rows";
    else if constexpr (std::is_same_v<H, NodeSet>)
        fits = node.kind == HandleKind::Collection, name = "a node set";
    else
    {
        static_assert(std::is_same_v<H, RelationHandle>);
        fits = node.kind == HandleKind::Relation, name = "a relation";
    }
    if (!fits)
        invalid("the handle " + node.key + " is not " + std::string(name));
    if constexpr (std::is_same_v<H, RefColumn> || std::is_same_v<H, Bindings>)
        return H(handle.m_state, handle.m_node, 0);
    else
        return H(handle.m_state, handle.m_node);
}

template Facts EncodingSpec::typed<Facts>(const SpecHandle&) const;
template StateWords EncodingSpec::typed<StateWords>(const SpecHandle&) const;
template Rows EncodingSpec::typed<Rows>(const SpecHandle&) const;
template RefColumn EncodingSpec::typed<RefColumn>(const SpecHandle&) const;
template Bindings EncodingSpec::typed<Bindings>(const SpecHandle&) const;
template Field EncodingSpec::typed<Field>(const SpecHandle&) const;
template Ends EncodingSpec::typed<Ends>(const SpecHandle&) const;
template NodeSet EncodingSpec::typed<NodeSet>(const SpecHandle&) const;
template RelationHandle EncodingSpec::typed<RelationHandle>(const SpecHandle&) const;
template BindingItems EncodingSpec::typed<BindingItems>(const SpecHandle&) const;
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

EventRelations event_relations(EncodingSpec& spec, const NodeSet& step, const LiteralSource& observed,
                               const std::optional<Bindings>& taken, const EventNames& names, bool targets,
                               const PredicateFilter& predicates, std::string_view event)
{
    if (targets && !event.empty())
        invalid(
            "the events have nodes of their own: list them with targets(group, relations.nodes), without `targets`");
    const PredicateFamily pred = spec.each_domain_predicate(predicates);
    const Facts literals[2] = {observed.facts(pred, 1), observed.facts(pred, -1)};
    std::optional<ActionFamily> action;
    std::optional<BindingItems> actions;
    if (taken)
        action = spec.each_normalized_action_family(), actions = taken->of(*action);
    std::optional<NodeSet> nodes;
    if (!event.empty())
    {
        std::vector<SpecHandle> all{literals[0], literals[1]};
        if (actions)
            all.push_back(*actions);
        nodes = spec.entities(event, {NodeSource(std::string(), std::move(all))});
    }
    const auto relation = [&](const NameTemplate& name, const auto& rows)
    {
        const Slots slots = step[rows.item()] + rows.objects();
        const RelationHandle rel = spec.relation(name, rows, nodes ? (*nodes)[rows] + slots : slots);
        if (targets)
            spec.tuple_targets(rel, names.group);
        return rel;
    };
    const RelationHandle positive = relation(names.literal(pred, 1), literals[0]);
    const RelationHandle negative = relation(names.literal(pred, -1), literals[1]);
    EventRelations out{positive, negative, std::nullopt, nodes};
    if (actions)
        out.action = relation(names.action(*action), *actions);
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
    const Rows steps = spec.rows("history", keep == 0 ? k_keep_all : keep);
    const Field dt = steps.field("dt");
    const LiteralSource observed = steps.signed_masks("observed");
    std::optional<Bindings> taken;
    if (options.history_actions)
        taken = steps.bindings("taken");
    // the node set of the steps is the built-in one: its name is the built-in entity role's, which a definition's own
    // set cannot take
    SpecNode node;
    node.kind = HandleKind::Collection;
    node.name = "history";
    node.key = "history";
    node.each = steps.m_node;
    node.fields.emplace_back("dt", dt.m_node);
    node.history = true;
    const NodeSet step = [&]
    {
        std::lock_guard lock(spec.m_state->mutex);
        return NodeSet(spec.m_state, spec.m_state->add(std::move(node), true));
    }();
    // every predicate has history relations, the top types' included
    PredicateFilter filter;
    filter.equality = options.equality;
    filter.compiled = options.include_derived != DerivedRelations::Domain;
    filter.types = true;
    event_relations(spec, step, observed, taken, EventNames::history(), targets, filter);
    if (options.history_order)
    {
        const Ends next = steps.pairs(0, 1);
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

namespace
{
template<class F>
bool any_term(const SpecProgram& p, F&& f)
{
    return std::ranges::any_of(p.operators, [&](const SpecProgram::Operator& op) { return std::ranges::any_of(op.terms, f); });
}
}  // namespace

bool SpecProgram::reads_previous() const noexcept
{
    return any_term(*this, [](const Term& t) { return t.source == TermSource::Previous; });
}
bool SpecProgram::reads_goal() const noexcept
{
    return any_term(*this, [](const Term& t) { return t.source == TermSource::Goal && t.index == 0; });
}
u32 SpecProgram::subgoal_levels() const noexcept
{
    u32 levels = 0;
    for (const Operator& op : operators)
        for (const Term& t : op.terms)
            if (t.source == TermSource::Goal)
                levels = std::max(levels, t.index);
    return levels;
}
bool SpecProgram::reads_actions() const noexcept
{
    return reads_after() ||
           std::ranges::any_of(operators, [](const Operator& op) { return op.op == SpecOp::Actions; }) ||
           std::ranges::any_of(inputs, [](const Input& in)
                               { return std::ranges::any_of(in.fields, [](const Field& f) {
                                     return f.type == FieldType::Ref && f.target == RefTarget::Actions; }); });
}
bool SpecProgram::reads_after() const noexcept
{
    return any_term(*this, [](const Term& t) { return t.source == TermSource::After; });
}
bool SpecProgram::has_links() const noexcept
{
    const auto linked = [](const Field& f)
    { return f.type == FieldType::Objects || f.type == FieldType::Ref || f.type == FieldType::States; };
    return reads_after() || any_term(*this, [](const Term& t) { return t.source == TermSource::States; }) ||
           std::ranges::any_of(inputs, [&](const Input& in)
                               { return in.list_arity() == 0 && std::ranges::any_of(in.fields, linked); }) ||
           std::ranges::any_of(operators,
                               [&](const Operator& op)
                               {
                                   return op.from != 0 || op.op == SpecOp::Distinct || op.op == SpecOp::Siblings ||
                                          op.op == SpecOp::Cousins || op.op == SpecOp::DistinctActions ||
                                          (op.op == SpecOp::Pairs && inputs[op.input].list_arity() != 0);
                               }) ||
           std::ranges::any_of(projections,
                               [&](const Projection& s)
                               {
                                   if (s.kind == ProjectionKind::Entity && s.position == Position::Item)
                                       return s.preset || (collections[s.collection].input == k_none &&
                                                           std::ranges::none_of(collections[s.collection].sources,
                                                                                [&](const NodeSource& n)
                                                                                {
                                                                                    const SpecOp op =
                                                                                        operators[n.op].op;
                                                                                    return op == SpecOp::Rows ||
                                                                                           op == SpecOp::Items;
                                                                                }));
                                   return s.kind == ProjectionKind::RowObject || s.kind == ProjectionKind::Ref ||
                                          s.kind == ProjectionKind::RefItem || s.position == Position::First ||
                                          s.position == Position::Last;
                               });
}
u32 SpecProgram::Input::list_arity() const noexcept
{
    return kind == InputKind::Rows && keep_last == k_keep_all && fields.size() == 1 &&
                   fields[0].type == FieldType::Objects && fields[0].name == "objects"
               ? fields[0].arity
               : 0;
}
bool SpecProgram::has_node_cells() const noexcept
{
    return !targets.empty() ||
           std::ranges::any_of(operators, [](const Operator& op)
                               { return op.op == SpecOp::Expression || op.op == SpecOp::Actions; }) ||
           std::ranges::any_of(collections, [](const Collection& c) { return !c.sources.empty(); }) ||
           std::ranges::any_of(projections, [](const Projection& s) { return s.kind == ProjectionKind::Node; });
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

u32 text_format(const SpecProgram& p)
{
    const bool format_1 =
        (!p.preset || in_format_1(*p.preset)) && !p.has_node_cells() && !p.has_links() &&
        p.nullary == Nullary::Auxiliary &&
        std::ranges::all_of(p.collections, [](const SpecProgram::Collection& c) { return c.role.empty(); }) &&
        std::ranges::none_of(p.projections, [](const SpecProgram::Projection& s) { return s.nullary.has_value(); });
    return format_1 ? 1 : k_spec_format;
}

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

std::string_view term_text(TermSource source)
{
    switch (source)
    {
    case TermSource::State: return "state";
    case TermSource::Previous: return "previous";
    case TermSource::Words: return "state_words";
    case TermSource::Goal: return "goal";
    case TermSource::Masks: return "signed_atom_masks";
    case TermSource::States: return "states";
    case TermSource::After: return "after";
    }
    return "";
}

/// Whether the columns of rows are those of a `sequence`: integers, signed masks and bindings.
bool is_sequence(const SpecProgram::Input& in)
{
    return in.kind == InputKind::Rows &&
           std::ranges::all_of(in.fields, [](const SpecProgram::Field& f)
                               { return f.type == FieldType::I32 || f.type == FieldType::SignedMasks ||
                                        f.type == FieldType::TaggedBinding; });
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
        if (c.input != k_none)
            w.key("input").string(p.inputs[c.input].name);
        w.key("name").string(c.name);
        if (c.input != k_none)
        {
            w.key("ref").string("source_index");
            if (!c.role.empty())
                w.key("role").string(c.role);
        }
        else
        {
            w.key("sources").begin_array();
            for (const SpecProgram::NodeSource& source : c.sources)
            {
                w.begin_object();
                w.key("each").integer(source.op);
                if (!source.role.empty())
                    w.key("role").string(source.role);
                w.end_object();
            }
            w.end_array();
        }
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
        const u32 list = in.list_arity();
        if (list != 0)
        {
            w.key("arity").integer(list);
            w.key("dtype").string("int32");
        }
        if (in.kind == InputKind::Rows && list == 0)
        {
            w.key("fields").begin_array();
            for (const SpecProgram::Field& f : in.fields)
            {
                w.begin_object();
                const bool ref = f.type == FieldType::Ref;
                if (f.type == FieldType::Objects)
                    w.key("arity").integer(f.arity);
                if (f.from != 0)
                    w.key("from").integer(f.from);
                w.key("name").string(f.name);
                if (ref)
                {
                    w.key("optional").boolean(f.optional);
                    if (f.preset)
                        w.key("preset").string(to_string(*f.preset));
                    w.key("target").string(to_string(f.target));
                    if (f.to != k_none)
                        w.key("to").string(f.target == RefTarget::Rows ? p.inputs[f.to].name
                                                                       : p.collections[f.to].name);
                }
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
        w.key("kind").string(list != 0 ? "object_rows" : is_sequence(in) ? "sequence" : to_string(in.kind));
        w.key("name").string(in.name);
        w.key("optional").boolean(in.optional);
        if (in.kind == InputKind::StateWords)
            w.key("universe").string("fluent");
        w.end_object();
    }
    w.end_array();
    if (p.nullary != Nullary::Auxiliary)
        w.key("nullary").string(to_string(p.nullary));
    w.key("operators").begin_array();
    for (const SpecProgram::Operator& op : p.operators)
    {
        w.begin_object();
        const bool actions =
            op.op == SpecOp::ItemActions || op.op == SpecOp::Actions || op.op == SpecOp::DistinctActions;
        const bool item = op.op == SpecOp::ItemLiterals || actions || op.op == SpecOp::Expression;
        const bool facts = op.op == SpecOp::StateFacts || op.op == SpecOp::InputFacts;
        // a family's operator names its family; the operands of a difference or intersection name it for both
        const bool member = (item || facts) && op.family != k_none;
        const bool concrete = (item || facts) && op.family == k_none;
        if (op.a != k_none)
            w.key("a").integer(op.a);
        if (actions && concrete)
            w.key("action").string(op.predicate);
        if (concrete)
            w.key("arity").integer(op.arity);
        if (op.b != k_none)
            w.key("b").integer(op.b);
        if (member)
            w.key("family").integer(op.family);
        if (op.field != k_none)
            w.key("field").string(p.inputs[op.input].fields[op.field].name);
        if (op.from != 0)
            w.key("from").integer(op.from);
        if (op.input != k_none)
            w.key("input").string(p.inputs[op.input].name);
        if (op.op == SpecOp::StateFacts || op.op == SpecOp::Expression)
        {
            w.key("kind");
            if (op.kind)
                w.string(kind_text(*op.kind));
            else
                w.null();
        }
        if (op.op == SpecOp::Pairs)
            w.key("left").integer(op.left);
        if (op.op == SpecOp::Distinct)
            w.key("left").string(p.inputs[op.input].fields[op.left].name);
        const bool after =
            std::ranges::any_of(op.terms, [](const SpecProgram::Term& t) { return t.source == TermSource::After; });
        const auto [order, multiplicity] = order_of(op.op, op.input != k_none || after);
        w.key("multiplicity").string(multiplicity);
        w.key("op").string(to_string(op.op));
        w.key("order").string(order);
        if (concrete && !actions)
            w.key("predicate").string(op.predicate);
        if (op.op == SpecOp::Pairs)
            w.key("right").integer(op.right);
        if (op.op == SpecOp::Distinct)
            w.key("right").string(p.inputs[op.input].fields[op.right].name);
        if (op.op == SpecOp::ItemLiterals || (op.op == SpecOp::Expression && op.sign != 0))
            w.key("sign").integer(op.sign);
        if (op.op == SpecOp::Expression)
        {
            w.key("terms").begin_array();
            for (const SpecProgram::Term& t : op.terms)
            {
                w.begin_object();
                const bool states = t.source == TermSource::States;
                if (states)
                    w.key("column").string(p.inputs[t.input].fields[t.index].name);
                w.key("holds").boolean(t.holds);
                if (t.source == TermSource::Words || states)
                    w.key("input").string(p.inputs[states ? t.input : t.index].name);
                if (t.source == TermSource::Goal)
                    w.key("level").integer(t.index);
                if (t.ref != k_none)
                    w.key("ref").string(p.inputs[op.input].fields[t.ref].name);
                w.key("source").string(term_text(t.source));
                w.end_object();
            }
            w.end_array();
        }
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
            else if (s.kind == ProjectionKind::RowObject)
            {
                w.key("column").integer(s.column);
                w.key("field").string(p.inputs[s.input].fields[s.field].name);
                w.key("kind").string("row_object");
            }
            else if (s.kind == ProjectionKind::Entity || s.kind == ProjectionKind::Node ||
                     s.kind == ProjectionKind::Ref || s.kind == ProjectionKind::RefItem)
            {
                if (!s.preset)
                    w.key("collection").string(p.collections[s.collection].name);
                if (s.field != k_none)
                    w.key("field").string(p.inputs[s.input].fields[s.field].name);
                if (s.from != 0)
                    w.key("from").integer(s.from);
                if (s.position == Position::First || s.position == Position::Last)
                    w.key("input").string(p.inputs[s.input].name);
                w.key("kind").string(s.kind == ProjectionKind::Entity ? "entity"
                                     : s.kind == ProjectionKind::Node ? "node"
                                     : s.kind == ProjectionKind::Ref  ? "ref"
                                                                      : "ref_item");
                if (s.kind == ProjectionKind::Entity)
                    w.key("position").string(to_string(s.position));
                if (s.preset)
                    w.key("preset").string(to_string(*s.preset));
            }
            else
                w.key("kind").string(s.kind == ProjectionKind::PredicateSlots ? "predicate_slots" : "binding_slots");
            if (s.nullary)
                w.key("nullary").string(to_string(*s.nullary));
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
    if (!p.targets.empty())
    {
        w.key("targets").begin_array();
        for (const SpecProgram::Target& t : p.targets)
        {
            w.begin_object();
            if (!t.preset)
                w.key("collection").string(p.collections[t.collection].name);
            if (!t.sources.empty())
            {
                w.key("each").begin_array();
                for (u32 op : t.sources)
                    w.integer(op);
                w.end_array();
            }
            w.key("group").string(t.group);
            if (t.preset)
                w.key("preset").string(to_string(*t.preset));
            w.end_object();
        }
        w.end_array();
    }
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
    only_keys(root,
              {"collections", "families", "format", "inputs", "nullary", "operators", "preset", "relations",
                     "targets"},
              "the definition");
    const i64 format = int_of(root, "format");
    if (format < 1 || format > i64{k_spec_format})
        bad("is of format " + std::to_string(format) + ", this build reads the formats 1 to " +
            std::to_string(k_spec_format));
    const Value* preset = root.get("preset");
    if (!preset)
        bad("has no 'preset'");
    EncodingSpec spec = preset->type == json::Type::Null
                            ? EncodingSpec(root.get("nullary") ? parse_enum<Nullary>(root, "nullary", parse_nullary)
                                                               : Nullary::Auxiliary)
                            : EncodingSpec::preset(read_preset(*preset, static_cast<u32>(format)));
    spec.m_state->restoring = true;

    std::map<std::string, SpecHandle, std::less<>> inputs;
    std::map<std::string, SpecHandle, std::less<>> fields;  // "<input>.<column>"
    std::vector<std::pair<std::string, const Value*>> refs;  // the reference columns with their inputs
    const auto keep_last_of = [](const Value& in)
    {
        const Value* keep = in.get("keep_last");
        if (!keep)
            bad("has rows without 'keep_last'");
        return keep->type == json::Type::Null ? k_keep_all : u32_of(in, "keep_last");
    };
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
            const Rows rows = spec.rows(name, k_keep_all, optional);
            (void)rows.objects("objects", u32_of(in, "arity"));
            fields.emplace(name + ".objects", spec.handle(HandleKind::Field, name + ".objects"));
            inputs.emplace(name, rows);
        }
        else if (kind == "sequence" || kind == "rows")
        {
            const Rows rows = spec.rows(name, keep_last_of(in), optional);
            for (const Value& f : member(in, "fields", json::Type::Array).items)
            {
                const std::string column = text_of(f, "name"), type = text_of(f, "type");
                if (type == to_string(FieldType::Ref) && kind == "rows")
                {
                    only_keys(f, {"from", "name", "optional", "preset", "target", "to", "type"}, "a reference column");
                    refs.emplace_back(name, &f);
                    continue;
                }
                const bool objects = type == to_string(FieldType::Objects) && kind == "rows";
                if (objects)
                    only_keys(f, {"arity", "name", "type"}, "a column of objects");
                else
                    only_keys(f, {"name", "type"}, "a field");
                if (type == to_string(FieldType::I32))
                    (void)rows.field(column);
                else if (type == to_string(FieldType::SignedMasks))
                    (void)rows.signed_masks(column);
                else if (type == to_string(FieldType::TaggedBinding))
                    (void)rows.bindings(column);
                else if (objects)
                    (void)rows.objects(column, u32_of(f, "arity"));
                else if (type == to_string(FieldType::States) && kind == "rows")
                    (void)rows.states(column);
                else
                    bad("has a field of an unknown type");
                fields.emplace(name + "." + column, spec.handle(HandleKind::Field, name + "." + column));
            }
            inputs.emplace(name, rows);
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
    const auto rows_named = [&](const Value& v, std::string_view key, const char* use) -> Rows
    {
        const SpecHandle& in = input_named(text_of(v, key));
        if (in.m_state->at(in.m_node).input_kind != InputKind::Rows)
            bad(std::string("has ") + use + " of an input that has no rows");
        return Rows(in.m_state, in.m_node).from(v.get("from") ? u32_of(v, "from") : 0);
    };
    const auto declare_ref = [&](const std::string& input, const Value& f, const auto& to)
    {
        const SpecHandle& in = input_named(input);
        const std::string column = text_of(f, "name");
        fields.emplace(input + "." + column, Rows(in.m_state, in.m_node).ref(column, to, bool_of(f, "optional")));
    };
    for (const auto& [input, f] : refs)
        if (text_of(*f, "target") == to_string(RefTarget::Rows))
            declare_ref(input, *f, rows_named(*f, "to", "a reference to rows"));
        else if (text_of(*f, "target") == to_string(RefTarget::Actions))
            declare_ref(input, *f, spec.actions());
        else if (text_of(*f, "target") != to_string(RefTarget::Nodes))
            bad("has a reference column of an unknown target");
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
    // the column `key` of the input of an operator, a slot or a term, of the type it reads
    const auto column_of = [&](const std::string& input, const Value& of, std::string_view key,
                               FieldType type) -> SpecHandle
    {
        const auto it = fields.find(input + "." + text_of(of, key));
        if (it == fields.end() || it->second.m_state->at(it->second.m_node).type != type)
            bad("reads the undeclared " + std::string(to_string(type)) + " field '" + text_of(of, key) + "' of '" +
                input + "'");
        return it->second;
    };
    const auto field_of = [&](const Value& op, FieldType type)
    { return column_of(text_of(op, "input"), op, "field", type); };
    const auto ref_of = [&](const std::string& input, const Value& of, std::string_view key) -> RefColumn
    {
        const SpecHandle column = column_of(input, of, key, FieldType::Ref);
        return RefColumn(column.m_state, column.m_node, 0);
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
    const auto declared_kind = [](const Value& op) -> std::optional<PredicateKind>
    {
        const Value* k = op.get("kind");
        if (!k)
            bad("has an operator over facts without 'kind'");
        if (k->type == json::Type::Null)
            return std::nullopt;
        if (k->type != json::Type::String)
            bad("has a 'kind' of the wrong type");
        const std::optional<PredicateKind> kind = parse_kind(k->text);
        if (!kind)
            bad("has an unknown predicate kind '" + k->text + "'");
        return kind;
    };
    // operators refer only to earlier ones: a reference to a later operator is cyclic or dangling
    std::vector<SpecHandle> operators;
    const Value& ops = member(root, "operators", json::Type::Array);
    for (u32 k = 0; k < ops.items.size(); ++k)
    {
        const Value& op = ops.items[k];
        only_keys(op,
                  {"a", "action", "arity", "b", "family", "field", "from", "input", "kind", "left", "multiplicity",
                   "op", "order", "predicate", "right", "sign", "terms"},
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
                                 SpecOp::Rows, SpecOp::Items, SpecOp::Pairs, SpecOp::ItemLiterals, SpecOp::ItemActions,
                                 SpecOp::Expression, SpecOp::Actions, SpecOp::Distinct, SpecOp::Siblings,
                                 SpecOp::Cousins, SpecOp::DistinctActions})
            if (to_string(candidate) == name)
                code = candidate;
        if (!code)
            bad("has an operator of unknown kind '" + name + "'");
        const Value* listed_terms = op.get("terms");
        const bool after =
            listed_terms && std::ranges::any_of(listed_terms->items, [](const Value& t)
                                                { return text_of(t, "source") == term_text(TermSource::After); });
        const auto [order, multiplicity] = order_of(*code, op.get("input") != nullptr || after);
        if (text_of(op, "order") != order || text_of(op, "multiplicity") != multiplicity)
            bad("has a " + name + " operator whose order or multiplicity is not its operator's");
        switch (*code)
        {
        case SpecOp::StateFacts:
        {
            const std::optional<PredicateKind> kind = declared_kind(op);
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
                !is_words(a.m_state->at(a.m_node)) || !is_words(b.m_state->at(b.m_node)))
                bad("combines operators that are not masks");
            const Facts fa(a.m_state, a.m_node), fb(b.m_state, b.m_node);
            check_same_facts(*spec.m_state, a.m_state->at(a.m_node), b.m_state->at(b.m_node));
            operators.push_back(fa.combine(fb, *code));
            break;
        }
        case SpecOp::Rows:
        case SpecOp::Items:
        {
            const Rows rows = rows_named(op, "input", "rows");
            const SpecNode& in = rows.m_state->at(rows_of(*rows.m_state, rows.m_node).input);
            const bool list = !op.get("from") && std::ranges::any_of(
                member(root, "inputs", json::Type::Array).items,
                [&](const Value& i) { return text_of(i, "name") == in.name && text_of(i, "kind") == "object_rows"; });
            if (list != (*code == SpecOp::Rows))
                bad("has a " + name + " operator over an input of another kind");
            operators.push_back(rows);
            break;
        }
        case SpecOp::Pairs:
            operators.push_back(rows_named(op, "input", "pairs").pairs(u32_of(op, "left"), u32_of(op, "right")));
            break;
        case SpecOp::Distinct:
        {
            const std::string input = text_of(op, "input");
            operators.push_back(rows_named(op, "input", "distinct pairs")
                                    .distinct(ref_of(input, op, "left"), ref_of(input, op, "right")));
            break;
        }
        case SpecOp::Siblings:
        case SpecOp::Cousins:
        {
            const SpecHandle& a = earlier("a");
            if (a.kind() != HandleKind::View || !is_ends(a.m_state->at(a.m_node)))
                bad("has " + name + " of an operator that is not distinct pairs");
            operators.push_back(Ends(a.m_state, a.m_node).kin(*code));
            break;
        }
        case SpecOp::DistinctActions:
        {
            const SpecHandle& a = earlier("a");
            if (a.kind() != HandleKind::View || !is_actions(a.m_state->at(a.m_node)))
                bad("has distinct actions of an operator that is not actions");
            operators.push_back(BindingItems(a.m_state, a.m_node).distinct(ref_of(text_of(op, "input"), op, "field")));
            break;
        }
        case SpecOp::ItemLiterals:
        {
            const SpecHandle f = field_of(op, FieldType::SignedMasks);
            const LiteralSource masks = rows_named(op, "input", "literals").signed_masks(f.m_state->at(f.m_node).name);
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
            const Bindings taken = rows_named(op, "input", "actions").bindings(f.m_state->at(f.m_node).name);
            if (const auto family = family_of(op, FamilyKind::Actions))
                operators.push_back(taken.of(ActionFamily(family->m_state, family->m_node)));
            else
                operators.push_back(taken.of(text_of(op, "action"), u32_of(op, "arity")));
            break;
        }
        case SpecOp::Actions:
            if (const auto family = family_of(op, FamilyKind::Actions))
                operators.push_back(spec.actions().of(ActionFamily(family->m_state, family->m_node)));
            else
                operators.push_back(spec.actions().of(text_of(op, "action"), u32_of(op, "arity")));
            break;
        case SpecOp::Expression:
        {
            SpecNode node;
            node.pkind = declared_kind(op);
            if (const auto family = family_of(op, FamilyKind::Predicates))
                node.family = family->m_node;
            else
            {
                node.name = text_of(op, "predicate");
                node.arity = u32_of(op, "arity");
            }
            i32 sign = 0;
            if (op.get("sign"))
            {
                const i64 s = int_of(op, "sign");
                if (s != 1 && s != -1)
                    bad("has literals of a sign other than +1 and -1");
                sign = static_cast<i32>(s);
            }
            for (const Value& t : member(op, "terms", json::Type::Array).items)
            {
                only_keys(t, {"column", "holds", "input", "level", "ref", "source"}, "a term");
                const std::string source = text_of(t, "source");
                detail::NodeTerm term;
                term.term.holds = bool_of(t, "holds");
                detail::MaskId& mask = term.term.mask;
                if (source == term_text(TermSource::Previous))
                    mask.source = TermSource::Previous;
                else if (source == term_text(TermSource::Words))
                {
                    const SpecHandle& in = input_named(text_of(t, "input"));
                    if (in.m_state->at(in.m_node).input_kind != InputKind::StateWords)
                        bad("reads the facts of an input that is not state words");
                    // the check of the facts of an input: a family of fluent predicates
                    if (node.family != k_none)
                        (void)StateWords(in.m_state, in.m_node).facts(PredicateFamily(spec.m_state, node.family));
                    mask = {TermSource::Words, 0, in.key(), 0};
                    term.of = in.m_node;
                }
                else if (source == term_text(TermSource::Goal))
                {
                    const u32 level = u32_of(t, "level");
                    if (level != 0)
                        (void)spec.subgoal(level);
                    mask = {TermSource::Goal, level, {}, sign};
                }
                else if (source == term_text(TermSource::Masks))
                {
                    const SpecHandle f = field_of(op, FieldType::SignedMasks);
                    mask = {TermSource::Masks, 0, f.key(), sign};
                    term.of = f.m_node;
                }
                else if (source == term_text(TermSource::States))
                {
                    const SpecHandle column = column_of(text_of(t, "input"), t, "column", FieldType::States);
                    std::string mask_name = column.key();
                    term.of = column.m_node;
                    if (t.get("ref"))
                    {
                        const RefColumn ref = ref_of(text_of(op, "input"), t, "ref");
                        term.ref = ref.m_node;
                        mask_name += "[" + ref.key() + "]";
                    }
                    mask = {TermSource::States, 0, std::move(mask_name), 0};
                }
                else if (source == term_text(TermSource::After))
                    mask = {TermSource::After, 0, "actions.after", 0};
                else if (source != term_text(TermSource::State))
                    bad("has a term over '" + source + "', which is no source of facts");
                if (mask.literal() && sign == 0)
                    bad("has literals without a sign");
                node.terms.push_back(std::move(term));
            }
            if (op.get("from"))
                node.from = rows_of(*spec.m_state, rows_named(op, "input", "facts").m_node).from;
            node.terms = normal_terms(std::move(node.terms), "an expression of the serialized definition");
            operators.push_back(SpecHandle(spec.m_state, add_facts(*spec.m_state, std::move(node))));
            break;
        }
        }
    }
    const auto operator_at = [&](const Value& v) -> const SpecHandle&
    {
        if (v.type != json::Type::Int || v.number < 0 || static_cast<usize>(v.number) >= operators.size())
            bad("has a source that is not an operator");
        return operators[static_cast<usize>(v.number)];
    };
    std::map<std::string, NodeSet, std::less<>> collections;
    for (const Value& c : member(root, "collections", json::Type::Array).items)
    {
        only_keys(c, {"fields", "input", "name", "ref", "role", "sources"}, "a collection");
        if (const Value* listed = c.get("sources"))
        {
            if (listed->type != json::Type::Array || c.get("input"))
                bad("has a node set with sources of the wrong form");
            std::vector<NodeSource> each;
            for (const Value& source : listed->items)
            {
                only_keys(source, {"each", "role"}, "a source");
                each.emplace_back(source.get("role") ? text_of(source, "role") : std::string(),
                                  operator_at(member(source, "each", json::Type::Int)));
            }
            const std::string name = text_of(c, "name");
            collections.emplace(name, spec.entities(name, each));
            continue;
        }
        const std::string input = text_of(c, "input");
        const Rows rows = rows_named(c, "input", "a collection");
        if (text_of(c, "ref") != "source_index")
            bad("has a collection with an unknown entity reference");
        std::vector<std::pair<std::string, Field>> exported;
        for (const Value& f : member(c, "fields", json::Type::Array).items)
        {
            only_keys(f, {"field", "name"}, "a collection field");
            const auto it = fields.find(input + "." + text_of(f, "field"));
            if (it == fields.end())
                bad("exports an undeclared field '" + text_of(f, "field") + "' of '" + input + "'");
            exported.emplace_back(text_of(f, "name"), Field(it->second.m_state, it->second.m_node));
        }
        const std::string name = text_of(c, "name");
        const std::string role = c.get("role") ? text_of(c, "role") : std::string();
        collections.emplace(name, spec.entities(name, {NodeSource(role, rows)}, exported));
    }
    // the node set of a slot or a target group
    const auto set_of = [&](const Value& v) -> NodeSet
    {
        if (v.get("preset"))
        {
            const std::string name = text_of(v, "preset");
            if (!spec.m_state->by_key.contains(std::pair{HandleKind::Collection, name}))
                bad("refers to the nodes '" + name + "' that its preset does not have");
            return spec.nodes(name);
        }
        const auto c = collections.find(text_of(v, "collection"));
        if (c == collections.end())
            bad("refers to an undeclared collection '" + text_of(v, "collection") + "'");
        return c->second;
    };
    // the columns that name nodes of the sets
    for (const auto& [input, f] : refs)
        if (text_of(*f, "target") == to_string(RefTarget::Nodes))
        {
            const std::string to = text_of(*f, f->get("preset") ? "preset" : "to");
            if (!spec.m_state->by_key.contains(std::pair{HandleKind::Collection, to}))
                bad("has a reference to the undeclared nodes '" + to + "'");
            declare_ref(input, *f, spec.nodes(to));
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
            only_keys(s, {"collection", "column", "field", "from", "input", "kind", "nullary", "position", "preset"},
                      "a slot");
            const std::string kind = text_of(s, "kind");
            const std::optional<Nullary> nullary =
                s.get("nullary") ? std::optional(parse_enum<Nullary>(s, "nullary", parse_nullary)) : std::nullopt;
            if (kind == "predicate_slots" || kind == "binding_slots" || kind == "arguments")
            {
                const bool actions = kind == "binding_slots";
                if (actions ? !is_actions(source) : !is_facts(source))
                    bad("has " + kind + " of a source that has none");
                const ProjectionKind of = actions                     ? ProjectionKind::BindingSlots
                                          : kind == "predicate_slots" ? ProjectionKind::PredicateSlots
                                                                      : ProjectionKind::Arguments;
                if (of == ProjectionKind::Arguments && source.family == k_none && source.arity != 0)
                    bad("has the arguments of a source that is not the facts of a predicate family");
                slots = slots + Slots(spec.m_state, {{of, each.m_node, 0, 0, Position::Item, nullary}});
            }
            else if (kind == "node")
                slots = slots + set_of(s)[each];
            else if (kind == "ref" || kind == "ref_item")
            {
                if (source.input == k_none && !is_rows(source))
                    bad("has a reference slot of a source without rows");
                const std::string input = spec.m_state->at(is_rows(source) ? rows_of(*spec.m_state, each.m_node).input
                                                                           : source.input).name;
                const RefColumn ref = ref_of(input, s, "field");
                if (kind == "ref_item" && !is_facts(source))
                    bad("has the node of a fact of a source that is not facts");
                slots = slots + (kind == "ref" ? set_of(s)[ref] : set_of(s).at(ref, Facts(each.m_state, each.m_node)));
            }
            else if (kind == "row_object" || (kind == "object" && is_rows(source)))
            {
                const RowsOf rows = rows_of(*spec.m_state, each.m_node);
                if (rows.input == k_none)
                    bad("has objects of a row of a source without rows");
                const std::string input = spec.m_state->at(rows.input).name;
                const auto it = fields.find(input + "." + (kind == "object" ? "objects" : text_of(s, "field")));
                const u32 column = u32_of(s, "column");
                if (it == fields.end() || spec.m_state->at(it->second.m_node).type != FieldType::Objects ||
                    column >= spec.m_state->at(it->second.m_node).arity)
                    bad("has an object slot past its source's objects");
                slots = slots + Slots(spec.m_state, {{ProjectionKind::RowObject, each.m_node, column, 0, Position::Item,
                                                      std::nullopt, it->second.m_node}});
            }
            else if (kind == "object")
            {
                const u32 column = u32_of(s, "column");
                if (column >= source.arity)
                    bad("has an object slot past its source's objects");
                slots = slots + Slots(spec.m_state,
                                      {{ProjectionKind::Object, each.m_node, column, 0, Position::Item, std::nullopt}});
            }
            else if (kind == "entity")
            {
                const std::string position = text_of(s, "position");
                std::optional<RowRef> at;
                if (position == "item" && !is_ends(source) && rows_of(*spec.m_state, each.m_node).any())
                    at = RowRef(each.m_state, each.m_node, Position::Item);
                else if ((position == "left" || position == "right") && is_ends(source))
                    at = RowRef(each.m_state, each.m_node, position == "left" ? Position::Left : Position::Right);
                else if (position == "first" || position == "last")
                {
                    const Rows rows = rows_named(s, "input", "a slot");
                    at = position == "first" ? rows.first() : rows.last();
                }
                if (!at)
                    bad("has an entity slot at a position its source does not have");
                slots = slots + set_of(s)[*at];
            }
            else
                bad("has a slot of unknown kind '" + kind + "'");
        }
        NameTemplate name(text_of(r, "name"));
        if (const Value* tokens = r.get("template"))
        {
            if (tokens->type != json::Type::Array || !is_family_view(source))
                bad("has a name template for a relation that is not over a family");
            const bool actions = is_actions(source);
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
            spec.tuple_targets(relation, text_of(r, "target"));
    }
    if (root.get("targets"))
        for (const Value& t : member(root, "targets", json::Type::Array).items)
        {
            only_keys(t, {"collection", "each", "group", "preset"}, "a target group");
            const NodeSet set = set_of(t);
            std::vector<u32> items;
            if (t.get("each"))
                for (const Value& source : member(t, "each", json::Type::Array).items)
                    items.push_back(operator_at(source).m_node);
            spec.targets(text_of(t, "group"), NodeRef(spec.m_state, {}, set.m_node, std::move(items)));
        }
    spec.freeze();
    return spec;
}
}
