#pragma once
// Problems from values: a PDDL problem of a Domain from lists of objects, atoms, numeric values and a goal, without
// writing PDDL text by hand.
//
//   mymyr::frontend::ProblemSpec p;
//   p.objects = {{"a", {"block"}}, {"b", {"block"}}};
//   p.init = {{"on", {"a", "b"}}, {"ontable", {"b"}}, {"clear", {"a"}}, {"handempty", {}}};
//   p.goal = {{"on", {"b", "a"}}};
//   std::shared_ptr<const mymyr::formalism::TaskData> t = domain->instantiate(p);
//
// problem_text writes the problem's PDDL and instantiate reads it with the front end, so the task is the one the front
// end makes of that text. Every name and number is checked before it is written, so that an entry of a list cannot
// change the structure of the text. Names are read without regard to case, as the front end reads PDDL.

#include "mymyr/frontend/domain.hpp"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr::frontend
{
struct ProblemSpec
{
    struct Object
    {
        std::string name;
        std::vector<std::string> types;  // empty: `object`; several: (either ...)
    };
    /// A ground atom or literal. `init` takes positive ones only.
    struct Literal
    {
        std::string predicate;
        std::vector<std::string> objects;
        bool positive = true;
    };
    /// The initial value of a ground function: `(= (function objects...) value)`.
    struct Value
    {
        std::string function;
        std::vector<std::string> objects;
        f64 value = 0;
    };

    std::string name = "problem";
    std::vector<Object> objects;  // without the constants of the domain, which every problem has
    std::vector<Literal> init;    // atoms over predicates the domain declares, not derived
    std::vector<Value> values;
    std::vector<Literal> goal;             // the conjunction of these literals
    std::optional<std::string> goal_text;  // one PDDL goal formula instead of `goal`, taken as it is
    std::optional<std::string> metric;     // e.g. "minimize (total-cost)"
    /// Requirement flags beyond those of the domain and the ones the values above need, e.g. ":adl".
    std::vector<std::string> requirements;
    /// Sections of the problem that declare and define its own derived predicates, each as it is: `(:predicates ...)`
    /// and `(:derived ...)`. `goal` may name these predicates as well as the domain's.
    std::vector<std::string> definitions;
};

/// The PDDL problem of `spec` for `domain`. Throws std::invalid_argument ("mymyr: <entry>: <what is wrong>", e.g.
/// "mymyr: init[3] '(on a zz)': there is no object 'zz'") for an unknown predicate, function, object or type, a wrong
/// number of arguments, an argument of a wrong type, a derived predicate or a negative literal in `init`, an object
/// given twice, a name that is not a PDDL name, a number that is not finite, both `goal` and `goal_text`, and a
/// `goal_text`, `metric` or definition that is not one parenthesized list. What `goal_text`, `metric` and the
/// definitions mention is checked by the front end when the text is read (PddlError).
[[nodiscard]] std::string problem_text(const Domain& domain, const ProblemSpec& spec);

/// The spec of an instantiated task of `domain`: its objects, its initial atoms (static ones first) and numeric
/// values from `task`, and its goal, metric, requirements and derived predicates from `problem`, the PDDL the task was
/// read from. Change it and give it to instantiate() for a variant of the task. With an empty `problem` the spec has
/// no goal, metric, requirements or definitions.
[[nodiscard]] ProblemSpec problem_spec(const Domain& domain, const formalism::TaskData& task, std::string_view problem = {});

/// Removes objects of the spec, with the initial atoms and values that name them. Names are read without regard to
/// case. Throws std::invalid_argument for a name the spec has no object of (a constant of the domain included), and
/// when `goal`, `goal_text`, `metric` or a definition names a removed object.
void remove_objects(const Domain& domain, ProblemSpec& spec, std::span<const std::string> names);
}  // namespace mymyr::frontend
