#pragma once

// What an encoder does with its schema over its table, relation by relation: the source of each relation, its slots,
// the native operator that extracts its tuples and the bound on the tuples of one graph, and what a call must supply.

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
    std::string bound;               // the bound on the tuples of one graph, as a formula
    std::optional<u64> max_tuples;   // its value over the table when the table alone decides it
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
