#include "bind_nodes.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <tuple>

namespace mymyr::encoding::detail
{
namespace
{
constexpr u32 k_none = SpecProgram::k_none;
static_assert(k_none == k_no_node_input);
static_assert(static_cast<u32>(TermSource::State) == static_cast<u32>(MaskSource::State) &&
              static_cast<u32>(TermSource::Previous) == static_cast<u32>(MaskSource::Previous) &&
              static_cast<u32>(TermSource::Words) == static_cast<u32>(MaskSource::Words) &&
              static_cast<u32>(TermSource::Goal) == static_cast<u32>(MaskSource::Goal) &&
              static_cast<u32>(TermSource::Masks) == static_cast<u32>(MaskSource::Items) &&
              static_cast<u32>(TermSource::States) == static_cast<u32>(MaskSource::States) &&
              static_cast<u32>(TermSource::After) == static_cast<u32>(MaskSource::After) &&
              static_cast<u32>(FieldType::Objects) == k_column_objects &&
              static_cast<u32>(FieldType::Ref) == k_column_ref &&
              static_cast<u32>(RefTarget::Nodes) == k_ref_nodes && static_cast<u32>(RefTarget::Rows) == 0 &&
              k_max_terms == k_max_terms_of_expression);

[[noreturn]] void invalid(const std::string& why) { throw std::invalid_argument("mymyr: encoding: " + why); }

std::string_view kind_name(PredicateKind kind)
{
    return kind == PredicateKind::Static ? "static" : kind == PredicateKind::Fluent ? "fluent" : "derived";
}

bool reads_words(const Conjunction& x)
{
    return std::ranges::any_of(x.terms, [](const MaskTerm& t) { return t.mask.source == TermSource::Words; });
}

/// The input whose rows facts are of.
u32 rows_input(const SpecProgram& program, const std::string& rows)
{
    return rows.empty() ? k_no_node_input : rows == k_action_rows ? k_action_input : program.find_input(rows);
}

std::string column_name(const SpecProgram& program, u32 input, u32 field)
{
    return program.inputs[input].name + "." + program.inputs[input].fields[field].name;
}

/// The input and column of the name `<input>.<column>`.
std::pair<u32, u32> column_named(const SpecProgram& program, std::string_view name)
{
    for (u32 k = 0; k < program.inputs.size(); ++k)
        for (u32 f = 0; f < program.inputs[k].fields.size(); ++f)
            if (column_name(program, k, f) == name)
                return {k, f};
    throw std::logic_error("mymyr: encoding: a mask names no column");
}

NodeKind kind_of(NodeBlock block)
{
    return block == NodeBlock::Goal ? NodeKind::Goal : block == NodeBlock::Subgoal ? NodeKind::Subgoal : NodeKind::Action;
}
NodeBlock block_of(NodeKind kind)
{
    return kind == NodeKind::Goal ? NodeBlock::Goal : kind == NodeKind::Subgoal ? NodeBlock::Subgoal : NodeBlock::Action;
}
}  // namespace

std::vector<FamilyMember> action_families(const DomainSignature& domain)
{
    std::unordered_map<std::string_view, std::set<u32>> arities;
    for (const DomainSignature::ActionSchema& source : domain.schemas)
        arities[source.name].insert(source.arity);
    std::vector<FamilyMember> out;
    std::unordered_map<std::string, usize> index;
    for (u32 s = 0; s < domain.schemas.size(); ++s)
    {
        const DomainSignature::ActionSchema& source = domain.schemas[s];
        const std::string qualified =
            arities[source.name].size() > 1 ? source.name + "#" + std::to_string(source.arity) : source.name;
        const auto [at, fresh] = index.try_emplace(qualified, out.size());
        if (fresh)
            out.push_back({source.name, qualified, source.arity, -1, {}});
        out[at->second].schemas.push_back(s);
    }
    return out;
}

bool reads_facts(SpecOp op) noexcept
{
    switch (op)
    {
    case SpecOp::StateFacts:
    case SpecOp::InputFacts:
    case SpecOp::Difference:
    case SpecOp::Intersection:
    case SpecOp::ItemLiterals:
    case SpecOp::Expression: return true;
    default: return false;
    }
}

Resolver::Resolver(const DomainSignature& domain, const SpecProgram& program)
    : m_domain(domain), m_program(program), m_families(action_families(domain))
{
    for (u32 p = 0; p < domain.predicates.size(); ++p)
        m_predicates.emplace(domain.predicates[p].name, p);
}

void Resolver::terms(u32 index, std::vector<MaskTerm>& out, bool holds) const
{
    const SpecProgram::Operator& op = m_program.operators[index];
    const auto field = [&](u32 f) { return column_name(m_program, op.input, f); };
    switch (op.op)
    {
    case SpecOp::StateFacts: out.push_back({{TermSource::State, 0, {}, 0}, holds}); break;
    case SpecOp::InputFacts: out.push_back({{TermSource::Words, 0, m_program.inputs[op.input].name, 0}, holds}); break;
    case SpecOp::Difference:
    case SpecOp::Intersection:
        terms(op.a, out, true);
        terms(op.b, out, op.op == SpecOp::Intersection);
        break;
    case SpecOp::ItemLiterals: out.push_back({{TermSource::Masks, 0, field(op.field), op.sign}, holds}); break;
    case SpecOp::Expression:
        for (const SpecProgram::Term& t : op.terms)
        {
            MaskId mask{t.source, 0, {}, 0};
            if (t.source == TermSource::Words)
                mask.name = m_program.inputs[t.index].name;
            else if (t.source == TermSource::Goal)
                mask.level = t.index;
            else if (t.source == TermSource::Masks)
                mask.name = field(t.index);
            else if (t.source == TermSource::States)
                mask.name = column_name(m_program, t.input, t.index) +
                            (t.ref != k_none ? "[" + field(t.ref) + "]" : std::string());
            else if (t.source == TermSource::After)
                mask.name = "actions.after";
            if (mask.literal())
                mask.sign = op.sign;
            out.push_back({std::move(mask), t.holds});
        }
        break;
    default: break;
    }
}

Conjunction Resolver::facts(u32 index, const FamilyMember& member) const
{
    const SpecProgram::Operator& op = m_program.operators[index];
    Conjunction x;
    x.predicate = member.name;
    x.known = class_of(m_domain.predicates[static_cast<u32>(member.predicate)]);
    x.sign = op.sign;
    if ((op.op == SpecOp::ItemLiterals || op.op == SpecOp::Expression) && op.input != k_none)
        x.rows = m_program.inputs[op.input].name;
    if (std::ranges::any_of(op.terms, [](const SpecProgram::Term& t) { return t.source == TermSource::After; }))
        x.rows = k_action_rows;
    x.from = op.from;
    terms(index, x.terms, true);
    std::ranges::sort(x.terms);
    return x;
}

std::vector<FamilyMember> Resolver::members(u32 index) const
{
    const SpecProgram::Operator& op = m_program.operators[index];
    std::vector<FamilyMember> out;
    if (op.op == SpecOp::Actions || op.op == SpecOp::ItemActions || op.op == SpecOp::DistinctActions)
    {
        if (op.family != k_none)
            return m_families;
        for (const FamilyMember& m : m_families)
            if (m.name == op.predicate && m.arity == op.arity)
                out.push_back(m);
        if (out.empty())
            invalid("the definition reads " + op.key + ", but the domain has no action schema '" + op.predicate +
                    "' of arity " + std::to_string(op.arity));
        return out;
    }
    if (!reads_facts(op.op))
        return out;
    const auto member = [&](u32 p)
    {
        const DomainSignature::Predicate& predicate = m_domain.predicates[p];
        return FamilyMember{predicate.name, predicate.name, predicate.arity, static_cast<i32>(p), {}};
    };
    if (op.family != k_none)
    {
        for (u32 p = 0; p < m_domain.predicates.size(); ++p)
        {
            const PredicateClass c = class_of(m_domain.predicates[p]);
            if (!passes(m_program.families[op.family].filter, c))
                continue;
            const FamilyMember m = member(p);
            if (!contradictory(facts(index, m), c))
                out.push_back(m);
        }
        return out;
    }
    const auto found = m_predicates.find(op.predicate);
    if (found == m_predicates.end())
        invalid("the definition reads " + op.key + ", but the domain has no predicate '" + op.predicate + "'");
    const DomainSignature::Predicate& p = m_domain.predicates[found->second];
    if (p.arity != op.arity)
        invalid("the definition reads " + op.key + ", but the domain's predicate '" + op.predicate + "' has arity " +
                std::to_string(p.arity));
    if (op.kind && *op.kind != p.kind)
        invalid("the definition reads " + op.key + ", but the domain's predicate '" + op.predicate + "' is " +
                std::string(kind_name(p.kind)));
    out.push_back(member(found->second));
    const Conjunction x = facts(index, out.front());
    if (reads_words(x) && p.kind != PredicateKind::Fluent)
        invalid("the definition reads " + op.key + ": state words hold fluent slots, and the domain's predicate '" +
                op.predicate + "' is " + std::string(kind_name(p.kind)));
    if (contradictory(x, *x.known))
        invalid("facts: " + op.predicate + " is static, so no two states differ in it: " + op.key + " has none");
    return out;
}

NodeBinder::NodeBinder(const Resolver& resolver, const FlatOptions& options, const EncodingSchema& schema)
    : m_resolver(resolver), m_program(resolver.program()), m_options(options), m_schema(schema)
{
    // the preset's sets that the definition names, whole: the place of a node counts those before it
    const auto named = [&](NodeKind kind)
    {
        return std::ranges::any_of(m_program.projections,
                                   [&](const SpecProgram::Projection& p) { return p.preset == kind; }) ||
               std::ranges::any_of(m_program.targets,
                                   [&](const SpecProgram::Target& t) { return t.preset == kind; });
    };
    for (const NodeKind kind : {NodeKind::Goal, NodeKind::Subgoal, NodeKind::Action})
        if (named(kind))
            add_preset(kind);
    for (u32 c = 0; c < m_program.collections.size(); ++c)
        add_collection(c);
    check_disjoint();
    for (const SpecProgram::Target& t : m_program.targets)
        add_target(t);
    finish();
}

u8 NodeBinder::role(std::string_view name) const
{
    const auto names = m_schema.entity_role_names();
    return static_cast<u8>(std::ranges::find(names, name) - names.begin());
}
u8 NodeBinder::group(std::string_view name) const
{
    const auto names = m_schema.target_group_names();
    return static_cast<u8>(std::ranges::find(names, name) - names.begin());
}

std::string NodeBinder::set_name(const Cell& cell) const
{
    return cell.cell.collection != k_none ? m_program.collections[cell.cell.collection].name
                                          : std::string(to_string(kind_of(static_cast<NodeBlock>(cell.cell.block))));
}

NodeBinder::Cell& NodeBinder::facts_cell(u32 collection, const Home& home, const FamilyMember& member)
{
    const std::string name = home_name(home, member.name);
    for (Cell& c : m_cells)
        if (c.cell.kind == static_cast<u32>(NodeCellKind::Facts) && c.cell.collection == collection && c.home == home &&
            c.name == name)
            return c;
    Cell c;
    c.cell.kind = static_cast<u32>(NodeCellKind::Facts);
    c.cell.collection = collection;
    c.cell.input = rows_input(m_program, home.rows);
    c.name = name;
    c.input = home.rows;
    c.home = home;
    m_cells.push_back(std::move(c));
    return m_cells.back();
}

void NodeBinder::add_preset(NodeKind kind)
{
    const u32 first = static_cast<u32>(m_cells.size());
    if (kind == NodeKind::Action)
    {
        for (const FamilyMember& m : m_resolver.families())
        {
            Cell c;
            c.cell.kind = static_cast<u32>(NodeCellKind::Actions);
            c.cell.collection = c.cell.input = k_none;
            c.cell.arity = m.arity;
            c.cell.a = static_cast<u32>(m_out.schemas.size());
            m_out.schemas.insert(m_out.schemas.end(), m.schemas.begin(), m.schemas.end());
            c.cell.b = static_cast<u32>(m_out.schemas.size());
            c.name = m.qualified;
            c.roles.push_back(static_cast<u8>(EntityRole::Action));
            m_cells.push_back(std::move(c));
        }
    }
    else
        for (const Conjunction& nodes : preset_literals(m_options, kind, false))
            for (u32 p = 0; p < m_resolver.domain().predicates.size(); ++p)
            {
                const DomainSignature::Predicate& predicate = m_resolver.domain().predicates[p];
                // a nullary literal that the preset leaves out has no relation, and so no node
                if (!passes(*nodes.filter, class_of(predicate)) ||
                    (predicate.arity == 0 && m_options.nullary == Nullary::Omit))
                    continue;
                Conjunction x = nodes;
                x.filter = std::nullopt;
                x.predicate = predicate.name;
                x.known = class_of(predicate);
                if (contradictory(x, *x.known))
                    continue;
                Cell& c = facts_cell(k_none, home_of(x), {predicate.name, predicate.name, predicate.arity,
                                                          static_cast<i32>(p), {}});
                c.parts.push_back(std::move(x));
                c.roles.push_back(static_cast<u8>(kind == NodeKind::Goal ? EntityRole::Goal : EntityRole::Subgoal));
            }
    for (u32 k = first; k < m_cells.size(); ++k)
        m_cells[k].cell.block = static_cast<u32>(block_of(kind));
}

void NodeBinder::add_collection(u32 index)
{
    const SpecProgram::Collection& collection = m_program.collections[index];
    if (collection.input != k_none)
    {
        // the nodes are the collection's own: a cell only for the targets among them
        if (std::ranges::none_of(m_program.targets,
                                 [&](const SpecProgram::Target& t) { return !t.preset && t.collection == index; }))
            return;
        Cell c;
        c.cell.kind = static_cast<u32>(NodeCellKind::Rows);
        c.cell.block = static_cast<u32>(NodeBlock::Collection);
        c.cell.collection = index;
        c.cell.input = collection.input;
        c.input = m_program.inputs[collection.input].name;
        c.roles.push_back(m_schema.custom_collections()[index].entity_role);
        m_cells.push_back(std::move(c));
        return;
    }
    for (const SpecProgram::NodeSource& source : collection.sources)
    {
        const u8 code = role(source.role.empty() ? collection.name : source.role);
        const SpecProgram::Operator& op = m_program.operators[source.op];
        if (reads_facts(op.op))
        {
            for (const FamilyMember& m : m_resolver.members(source.op))
            {
                Conjunction x = m_resolver.facts(source.op, m);
                Cell& c = facts_cell(index, home_of(x), m);
                c.cell.from = x.from;
                for (const Conjunction& part : c.parts)
                    if (overlap(part, x) != Verdict::No)
                        invalid("entities " + collection.name + ": " + c.name + " can be in two of the sources, and an item "
                                "has one node: write sources that share none (a & b, a - b)");
                c.parts.push_back(std::move(x));
                c.roles.push_back(code);
            }
            continue;
        }
        const auto add = [&](NodeCellKind kind, const FamilyMember* m)
        {
            Cell c;
            c.cell.kind = static_cast<u32>(kind);
            c.cell.block = static_cast<u32>(NodeBlock::Own);
            c.cell.collection = index;
            c.cell.input = op.input;
            c.cell.from = op.from;
            if (op.input != k_none)
                c.input = m_program.inputs[op.input].name;
            if (m)
            {
                c.name = m->qualified;
                c.cell.arity = m->arity;
                c.cell.a = static_cast<u32>(m_out.schemas.size());
                m_out.schemas.insert(m_out.schemas.end(), m->schemas.begin(), m->schemas.end());
                c.cell.b = static_cast<u32>(m_out.schemas.size());
            }
            c.roles.push_back(code);
            m_cells.push_back(std::move(c));
        };
        if (op.op == SpecOp::Rows || op.op == SpecOp::Items)
            add(NodeCellKind::Rows, nullptr);
        else
            for (const FamilyMember& m : m_resolver.members(source.op))
                add(op.op == SpecOp::Actions ? NodeCellKind::Actions : NodeCellKind::ItemActions, &m);
    }
}

void NodeBinder::check_disjoint() const
{
    // the literals of the preset have nodes whether or not the definition names them
    std::vector<Conjunction> preset;
    if (m_program.preset)
        for (const NodeKind kind : {NodeKind::Goal, NodeKind::Subgoal})
            if (names_node(m_options, kind))
                preset.append_range(preset_literals(m_options, kind, false));
    for (const Cell& c : m_cells)
        for (const Conjunction& x : c.parts)
        {
            if (c.cell.collection == k_none)
                continue;
            const auto refuse = [&](const std::string& other, const std::string& use)
            {
                invalid("entities " + set_name(c) + ": " + c.name + " already has nodes in " + other +
                        ", and an item has one node: use " + use + ", or one set with two roles");
            };
            for (const Conjunction& nodes : preset)
                if (overlap(x, nodes) != Verdict::No)
                {
                    const std::string set = c.home.literal->level == 0 ? "goal" : "subgoal";
                    refuse(set, "spec.nodes[\"" + set + "\"]");
                }
            for (const Cell& other : m_cells)
                if (other.cell.collection != k_none && other.cell.collection < c.cell.collection && other.name == c.name)
                    for (const Conjunction& y : other.parts)
                        if (x.predicate == y.predicate && overlap(x, y) != Verdict::No)
                            refuse(set_name(other), set_name(other));
        }
}

const NodeBinder::Cell* NodeBinder::find_facts(u32 collection, NodeBlock block, const Conjunction& x,
                                               const std::string& what, bool of_rows) const
{
    const Cell* found = nullptr;
    for (const Home& home : homes_of(x))
        for (const Cell& c : m_cells)
        {
            if (c.cell.kind != static_cast<u32>(NodeCellKind::Facts) || c.cell.collection != collection ||
                (collection == k_none && c.cell.block != static_cast<u32>(block)) || !(c.home == home) ||
                (of_rows && home.rows.empty()) ||
                c.parts.front().predicate != x.predicate || inside(x, home, c.parts) != Verdict::Yes)
                continue;
            if (found)
                invalid(what + ": an item has two nodes in " + set_name(c) + ", one as " +
                        home_text(found->home, x.predicate) + " and one as " + home_text(c.home, x.predicate) +
                        ": use two sets");
            found = &c;
        }
    return found;
}

std::optional<u32> NodeBinder::cell(const SpecProgram::Projection& projection, u32 op, const FamilyMember& member,
                                    const std::string& what) const
{
    const u32 collection = projection.preset ? k_none : projection.collection;
    const NodeBlock block = projection.preset ? block_of(*projection.preset) : NodeBlock::Own;
    if (reads_facts(m_program.operators[op].op))
    {
        const Conjunction x = m_resolver.facts(op, member);
        if (const Cell* c = find_facts(collection, block, x, what))
            return static_cast<u32>(c - m_cells.data());
        if (projection.preset && member.arity == 0 && m_options.nullary == Nullary::Omit)
            return std::nullopt;
        invalid(what + ": not every item is one of the nodes " +
                (projection.preset ? std::string(to_string(*projection.preset)) : m_program.collections[collection].name) +
                ": write the intersection with its sources");
    }
    const u32 input = m_program.operators[op].input;
    for (u32 k = 0; k < m_cells.size(); ++k)
    {
        const Cell& c = m_cells[k];
        if (c.cell.collection == collection && (collection != k_none || c.cell.block == static_cast<u32>(block)) &&
            (c.cell.kind == static_cast<u32>(NodeCellKind::Actions) ||
             c.cell.kind == static_cast<u32>(NodeCellKind::ItemActions)) &&
            c.cell.input == input && c.name == member.qualified)
            return k;
    }
    invalid(what + ": not every action is one of the nodes");
}

u32 NodeBinder::row_cell(u32 collection, u32 input) const
{
    for (u32 k = 0; k < m_cells.size(); ++k)
        if (m_cells[k].cell.collection == collection && m_cells[k].cell.input == input &&
            m_cells[k].cell.kind == static_cast<u32>(NodeCellKind::Rows))
            return k;
    throw std::logic_error("mymyr: encoding: a node set has no nodes of the rows a slot names");
}

std::pair<u32, u32> NodeBinder::cells_of(const SpecProgram::Projection& projection) const
{
    const u32 block = projection.preset ? static_cast<u32>(block_of(*projection.preset)) : 0u;
    const auto in_set = [&](const Cell& c)
    { return projection.preset ? c.cell.collection == k_none && c.cell.block == block
                               : c.cell.collection == projection.collection; };
    const auto first = std::ranges::find_if(m_cells, in_set);
    const auto last = std::ranges::find_if_not(first, m_cells.end(), in_set);
    return {static_cast<u32>(first - m_cells.begin()), static_cast<u32>(last - m_cells.begin())};
}

bool NodeBinder::is_named(const SpecProgram::Projection& p, u32 op) const
{
    if (p.kind == ProjectionKind::Ref || p.kind == ProjectionKind::RefItem)
        return true;
    if (p.kind != ProjectionKind::Entity)
        return false;
    const SpecOp of = m_program.operators[op].op;
    if (p.position == Position::First || p.position == Position::Last || of == SpecOp::Distinct ||
        of == SpecOp::Siblings || of == SpecOp::Cousins || p.preset)
        return true;
    if (m_program.collections[p.collection].input != k_none)
        return false;
    const auto [first, last] = cells_of(p);
    return std::ranges::none_of(m_cells.begin() + first, m_cells.begin() + last, [](const Cell& c)
                                { return c.cell.kind == static_cast<u32>(NodeCellKind::Rows); });
}

u32 NodeBinder::name(const SpecProgram::Projection& p, u32 index, const FamilyMember& member, const std::string& what)
{
    const SpecProgram::Operator& op = m_program.operators[index];
    const auto [first, last] = cells_of(p);
    NodeName out{};
    out.collection = out.cell = k_no_node_input;
    out.first_cell = first;
    out.cells = last - first;
    out.field = p.field;
    const auto rows_of_set = [&]
    {
        if (!p.preset && m_program.collections[p.collection].input != k_none)
            out.collection = p.collection;
        else if (out.input != k_action_input)
            for (u32 k = first; k < last; ++k)
                if (m_cells[k].cell.input == out.input && m_cells[k].cell.kind == static_cast<u32>(NodeCellKind::Rows))
                    out.cell = k;
    };
    if (p.kind == ProjectionKind::Entity)
    {
        out.what = k_name_row;
        out.field = k_none;
        if (p.position == Position::First || p.position == Position::Last)
        {
            out.where = p.position == Position::First ? k_at_first : k_at_last;
            out.input = p.input;
            out.from = p.from;
        }
        else if (p.position == Position::Item)
        {
            out.where = k_at_item;
            out.input = reads_facts(op.op) ? rows_input(m_program, m_resolver.facts(index, member).rows) : op.input;
        }
        else
        {
            const SpecProgram::Operator& pairs = op.op == SpecOp::Distinct ? op : m_program.operators[op.a];
            out.where = p.position == Position::Left ? k_at_left : k_at_right;
            const bool parent = op.op == SpecOp::Distinct && p.position == Position::Left;
            out.input = m_program.inputs[pairs.input].fields[parent ? pairs.left : pairs.right].to;
        }
        rows_of_set();
    }
    else
    {
        out.where = k_at_ref;
        const SpecProgram::Field& column = m_program.inputs[p.input].fields[p.field];
        if (p.kind == ProjectionKind::RefItem)
        {
            // the facts of the named row are those with the states that the item reads by the column
            out.what = k_name_fact;
            const Conjunction there =
                in_named_row(m_resolver.facts(index, member), column_name(m_program, p.input, p.field),
                             m_program.inputs[column.to].name);
            const Cell* found = find_facts(p.collection, NodeBlock::Own, there, what, true);
            if (!found)
                invalid(what + ": not every item is an atom with a node of " +
                        m_program.collections[p.collection].name + " in the row that " +
                        column_name(m_program, p.input, p.field) + " names");
            out.cell = static_cast<u32>(found - m_cells.data());
            out.input = column.to;
        }
        else if (column.target == RefTarget::Nodes)
            out.what = k_name_key;
        else
        {
            out.what = k_name_row;
            out.input = column.target == RefTarget::Actions ? k_action_input : column.to;
            rows_of_set();
        }
    }
    const auto same = [&](const NodeName& o)
    {
        return std::tie(o.what, o.where, o.collection, o.cell, o.first_cell, o.cells, o.input, o.field, o.from) ==
               std::tie(out.what, out.where, out.collection, out.cell, out.first_cell, out.cells, out.input, out.field,
                        out.from);
    };
    const auto found = std::ranges::find_if(m_out.links, same);
    if (found != m_out.links.end())
        return static_cast<u32>(found - m_out.links.begin());
    m_out.links.push_back(out);
    return static_cast<u32>(m_out.links.size()) - 1u;
}

void NodeBinder::add_target(const SpecProgram::Target& target)
{
    const u32 collection = target.preset ? k_none : target.collection;
    const NodeBlock block = target.preset ? block_of(*target.preset) : NodeBlock::Own;
    const std::string what = "targets " + target.group;
    const u8 code = group(target.group);
    const auto list = [&](Cell& c, const std::vector<Conjunction>& facts)
    {
        const auto twice = [&](u8 other)
        {
            invalid(what + ": " + std::string(m_schema.target_group_names()[other]) + " and " + target.group +
                    " can list one node, and a node is listed once");
        };
        if (facts.empty() && !c.groups.empty())
            twice(c.groups.front());
        for (const Conjunction& x : facts)
        {
            for (usize k = 0; k < c.targets.size(); ++k)
                if (shared(x, c.targets[k]) != Verdict::No)
                    twice(c.groups[k]);
            if (target.preset && names_target(m_options, *target.preset))
                for (Conjunction y : preset_literals(m_options, *target.preset, true))
                    if (home_of(y) == c.home && shared(x, y) != Verdict::No)
                        invalid(what + ": the preset's targets already list nodes of " + set_name(c) +
                                ", and a node is listed once");
            c.targets.push_back(x);
            c.groups.push_back(code);
        }
        if (facts.empty())
            c.groups.push_back(code);
    };
    const auto in_set = [&](const Cell& c)
    { return c.cell.collection == collection && (collection != k_none || c.cell.block == static_cast<u32>(block)); };
    if (target.sources.empty())
    {
        for (Cell& c : m_cells)
            if (in_set(c))
                list(c, std::vector<Conjunction>(c.parts));
        return;
    }
    for (const u32 source : target.sources)
    {
        const SpecProgram::Operator& op = m_program.operators[source];
        if (op.op == SpecOp::Rows || op.op == SpecOp::Items)
        {
            Cell& c = m_cells[row_cell(collection, op.input)];
            list(c, {});
            if (op.from > c.cell.from)
                c.targets_from = op.from;
            continue;
        }
        SpecProgram::Projection projection;
        projection.collection = collection;
        projection.preset = target.preset;
        for (const FamilyMember& m : m_resolver.members(source))
            if (const std::optional<u32> at = cell(projection, source, m, what))
            {
                list(m_cells[*at], reads_facts(op.op) ? std::vector<Conjunction>{m_resolver.facts(source, m)}
                                                      : std::vector<Conjunction>{});
                if (op.op == SpecOp::ItemActions && op.from > m_cells[*at].cell.from)
                    m_cells[*at].targets_from = op.from;
            }
    }
}

u32 NodeBinder::expression(const Conjunction& x, i32 predicate)
{
    MaskExpression e{};
    e.predicate = static_cast<u32>(predicate);
    e.flags = (x.known->kind == PredicateKind::Derived ? k_mask_derived : 0u) |
              (x.known->kind == PredicateKind::Static ? k_mask_static : 0u) |
              (x.sign < 0 ? k_mask_negative : 0u) | (x.from << k_mask_from_shift);
    e.input = rows_input(m_program, x.rows);
    const auto states = [&](const std::string& mask)
    {
        const usize named = mask.find('[');
        const auto [input, field] = column_named(m_program, std::string_view(mask).substr(0, named));
        const u32 ref =
            named == std::string::npos
                ? 0u
                : column_named(m_program, std::string_view(mask).substr(named + 1, mask.size() - named - 2)).second +
                      1u;
        return input | (field << k_term_column_bits) | (ref << (2u * k_term_column_bits));
    };
    for (const MaskTerm& t : x.terms)
    {
        const u32 index = t.mask.source == TermSource::Words    ? m_program.find_input(t.mask.name)
                          : t.mask.source == TermSource::Goal   ? t.mask.level
                          : t.mask.source == TermSource::States ? states(t.mask.name)
                                                                : 0u;
        e.terms[e.num_terms++] = static_cast<u32>(t.mask.source) | (t.holds ? k_term_holds : 0u) |
                                 (index << k_term_index_shift);
    }
    const auto same = [&](const MaskExpression& o)
    {
        return std::tie(o.predicate, o.flags, o.input, o.num_terms) == std::tie(e.predicate, e.flags, e.input, e.num_terms) &&
               std::ranges::equal(o.terms, e.terms);
    };
    const auto found = std::ranges::find_if(m_out.expressions, same);
    if (found != m_out.expressions.end())
        return static_cast<u32>(found - m_out.expressions.begin());
    m_out.expressions.push_back(e);
    return static_cast<u32>(m_out.expressions.size()) - 1u;
}

void NodeBinder::finish()
{
    // the order of the nodes: the preset's sets, then the declared ones, each by the plain name of its items, the input
    // and the kind. The parts and targets of a cell keep the order of their expressions, which does not matter: an item
    // is in one of them.
    std::ranges::stable_sort(m_cells, {}, [](const Cell& c)
                             {
                                 const bool own = c.cell.collection != k_none;
                                 return std::tuple(own, own ? c.cell.collection : c.cell.block, std::string_view(c.name),
                                                   std::string_view(c.input), c.cell.kind);
                             });
    const auto id_of = [&](const std::string& name)
    {
        for (u32 p = 0; p < m_resolver.domain().predicates.size(); ++p)
            if (m_resolver.domain().predicates[p].name == name)
                return static_cast<i32>(p);
        return -1;
    };
    const auto limit = [&](const Cell& c, usize count, std::string_view what)
    {
        if (count > k_max_node_parts)
            invalid("the node set " + set_name(c) + " has " + std::to_string(count) + " " + std::string(what) + " of " +
                    c.name + ", more than the " + std::to_string(k_max_node_parts) + " that one predicate can have");
    };
    for (Cell& c : m_cells)
    {
        limit(c, c.parts.size(), "sources");
        limit(c, c.targets.size(), "target sources");
        c.cell.first_part = static_cast<u32>(m_out.parts.size());
        c.cell.parts = static_cast<u32>(c.roles.size());
        for (usize k = 0; k < c.roles.size(); ++k)
            m_out.parts.push_back({c.parts.empty() ? k_none : expression(c.parts[k], id_of(c.parts[k].predicate)),
                                   c.roles[k]});
        c.cell.first_target = static_cast<u32>(m_out.targets.size());
        c.cell.targets = static_cast<u32>(c.groups.size());
        for (usize k = 0; k < c.groups.size(); ++k)
            m_out.targets.push_back(
                {c.targets.empty() ? c.targets_from : expression(c.targets[k], id_of(c.targets[k].predicate)),
                 c.groups[k]});
        m_out.cells.push_back(c.cell);
        m_out.names.push_back(c.name);
    }
}
}
