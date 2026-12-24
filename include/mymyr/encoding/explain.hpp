#pragma once

// What an encoder does with its schema over its table, relation by relation: the source of each relation, its slots,
// the native operator that extracts its tuples and the bound on the tuples of one graph; the nodes a graph can have and
// the relations that carry them; and what a call must supply.

#include "mymyr/encoding/context.hpp"
#include "mymyr/encoding/signature.hpp"

#include <optional>
#include <string>
#include <vector>

namespace mymyr::encoding
{
struct RelationPlan
{
    u32 id = 0;
    std::string name;
    std::string lane;
    std::string source;              // the definition's view (`(state.facts(on/2) - previous.facts(on/2))`) or the lane
    std::vector<std::string> slots;  // per slot: `object k` of the item, `<collection>[left]`, or a built-in slot role
    std::string op;                  // the native operator: a detail::CustomOp or the native cell kind
    /// How the executor writes a definition's relation (detail::custom_kernel): `objects1` ... `objects4` (the item's
    /// objects in column order), `item`, `left_right` (the two sides of a pair), `projection` (the general loop over
    /// the slots), `nodes` (a conjunction, the actions of the call, or slots that are nodes of literals, atoms or
    /// actions) or `empty` (no slot); empty for a relation of the built-in catalog.
    std::string kernel;
    std::string bound;               // the bound on the tuples of one graph, as a formula
    std::optional<u64> max_tuples;   // its value over the table when the table alone decides it
};

/// The nodes of one kind that a graph can have.
struct NodePlan
{
    /// The name FlatOptions::nodes gives them (`object`, `goal_unsatisfied`), or for nodes that no option names
    /// `auxiliary`, `predicate`, `history_step`, `state`, a node set of the definition (`goal:todo` for the nodes of
    /// role `todo` of set `goal`) or a target group of its event relations.
    std::string name;
    std::string source;                  // what they stand for (`the goal literals that do not hold`)
    std::string role;                    // their role (EncodingSchema::entity_role_names)
    std::vector<std::string> targets;    // the groups they are targets of (EncodingSchema::target_group_names)
    std::string bound;                   // the bound on the nodes of one graph, as a formula
    /// Its value over the table when the table alone decides it; of the goal nodes the value for the graphs that keep
    /// their instance's goal.
    std::optional<u64> max_nodes;
    std::vector<std::string> relations;  // the relations whose tuples hold one, in id order
};

struct InputRequirement
{
    std::string name;
    std::string kind;  // to_string(InputKind)
    bool optional = false;
    std::vector<SignatureArray> arrays;  // the operands that carry it
};

struct Explanation
{
    std::vector<RelationPlan> relations;  // in id order
    std::vector<NodePlan> nodes;          // the objects first
    std::vector<InputRequirement> inputs;  // by name
    /// The instances whose graphs read the derived words of a row (the evaluator runs for them unless the call passes
    /// the words), of `instances`.
    u32 derived_instances = 0, instances = 0;
    /// A readable table of the above.
    [[nodiscard]] std::string text() const;
};

/// The explanation of `context`'s schema over its table.
[[nodiscard]] Explanation explain(const EncodingContext& context);
}
