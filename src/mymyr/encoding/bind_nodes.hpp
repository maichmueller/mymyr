#pragma once

// The node sets, targets and conjunctions of a definition bound to a domain: the expressions of its facts per predicate
// and the node cells of its sets (detail/custom_cells.hpp), which every instance of a table shares. Not part of the
// interface.

#include "conjunction.hpp"

#include "mymyr/encoding/schema.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mymyr::encoding::detail
{
/// One member of a family, or the one target of an operator without a family: a predicate, or the action schemas of
/// one name and arity.
struct FamilyMember
{
    std::string name, qualified;
    u32 arity = 0;
    i32 predicate = -1;
    std::vector<u32> schemas;
};

/// The normalized action families of `domain`: the schemas of one name and arity, in the order of their first schema,
/// qualified `name#arity` when the name has several arities.
[[nodiscard]] std::vector<FamilyMember> action_families(const DomainSignature& domain);

/// Whether an operator reads facts: atoms or literals of a predicate.
[[nodiscard]] bool reads_facts(SpecOp op) noexcept;

/// Binds the operators of a program to the predicates and actions of a domain.
class Resolver
{
public:
    Resolver(const DomainSignature& domain, const SpecProgram& program);

    /// The members that the items of operator `op` can be of: the predicates or the action families of its family or
    /// name, none for rows and pairs. A predicate of a family that no item can be of is left out. Throws
    /// std::invalid_argument for a name that the domain lacks or has with another arity or kind, and for a conjunction
    /// that no atom of a named static predicate can satisfy.
    [[nodiscard]] std::vector<FamilyMember> members(u32 op) const;
    /// The facts of operator `op` over the predicate of `member`.
    [[nodiscard]] Conjunction facts(u32 op, const FamilyMember& member) const;
    [[nodiscard]] const DomainSignature& domain() const noexcept { return m_domain; }
    [[nodiscard]] const SpecProgram& program() const noexcept { return m_program; }
    [[nodiscard]] const std::vector<FamilyMember>& families() const noexcept { return m_families; }

private:
    void terms(u32 op, std::vector<MaskTerm>& out, bool holds) const;

    const DomainSignature& m_domain;
    const SpecProgram& m_program;
    std::unordered_map<std::string_view, u32> m_predicates;
    std::vector<FamilyMember> m_families;
};

/// The node cells of a program under the options `options` of its preset, with the codes of `schema`'s role and group
/// names.
class NodeBinder
{
public:
    NodeBinder(const Resolver& resolver, const FlatOptions& options, const EncodingSchema& schema);

    /// The index of the expression of these facts, added unless it is there.
    [[nodiscard]] u32 expression(const Conjunction& facts, i32 predicate);
    /// The node cell with the nodes of the items of operator `op` that are of `member`, in the set of `projection`;
    /// none if the preset gives them no node (a nullary literal under Nullary::Omit). `what` names the relation in an
    /// error.
    [[nodiscard]] std::optional<u32> cell(const SpecProgram::Projection& projection, u32 op, const FamilyMember& member,
                                          const std::string& what) const;
    /// The node cell over the rows of input `input` in declared set `collection`.
    [[nodiscard]] u32 row_cell(u32 collection, u32 input) const;
    /// The index in BoundNodes::links of what the slot `projection` of a relation over operator `op` names: the node of
    /// a row or of its action, of the literal that a column names, or of the item, a fact of `member`, in the row that
    /// a column names.
    [[nodiscard]] u32 name(const SpecProgram::Projection& projection, u32 op, const FamilyMember& member,
                           const std::string& what);
    /// Whether slot `projection` over operator `op` is such a node, and no node that an item's own place gives.
    [[nodiscard]] bool is_named(const SpecProgram::Projection& projection, u32 op) const;
    [[nodiscard]] BoundNodes take() { return std::move(m_out); }

private:
    /// A node cell with what its parts and targets are.
    struct Cell
    {
        NodeCell cell{};
        std::string name;  // of the plain relation of its items, empty for rows
        std::string input;
        Home home;
        std::vector<Conjunction> parts;
        std::vector<u8> roles;
        std::vector<Conjunction> targets;
        std::vector<u8> groups;
        u32 targets_from = SpecProgram::k_none;  // of rows: the first retained rows that are no targets, if some are
                                                 // not
    };

    void add_preset(NodeKind kind);
    void add_collection(u32 collection);
    void add_target(const SpecProgram::Target& target);
    void check_disjoint() const;
    void finish();
    Cell& facts_cell(u32 collection, const Home& home, const FamilyMember& member);
    /// The cell that has a node for every fact of `x`, null without one. `of_rows`: only one of the rows of an input.
    [[nodiscard]] const Cell* find_facts(u32 collection, NodeBlock block, const Conjunction& x, const std::string& what,
                                         bool of_rows = false) const;
    [[nodiscard]] std::string set_name(const Cell& cell) const;
    /// The node cells [first, second) of the set of `projection`.
    [[nodiscard]] std::pair<u32, u32> cells_of(const SpecProgram::Projection& projection) const;
    [[nodiscard]] u8 role(std::string_view name) const;
    [[nodiscard]] u8 group(std::string_view name) const;

    const Resolver& m_resolver;
    const SpecProgram& m_program;
    const FlatOptions& m_options;
    const EncodingSchema& m_schema;
    std::vector<Cell> m_cells;
    BoundNodes m_out;
};
}
