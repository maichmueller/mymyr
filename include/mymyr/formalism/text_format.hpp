#pragma once
// Reader and writer for mymyr's normalized task text format: a plain-text serialization of a TaskData (O P SI FI G
// A, with numeric sections N NI NG added for tasks with functions). It carries no names beyond predicates, functions,
// schemas and the constants of the domain; the other objects become "o<i>" and parameters "x<i>". A predicate line
// starts with its kind: S (static), F (fluent), D (derived), C (a helper of the domain) or P (a helper of the problem);
// the helpers are the derived predicates that normalization introduced (Predicate::helper).
//
// write_task_text() writes it; read_task_text() and read_task_text_file() read it back.
// Numbers use locale-independent decimal notation, with inf, -inf, nan and -nan for non-finite values.
// NaN payloads and signaling bits are not serialized.

#include "mymyr/formalism/task_data.hpp"

#include <iosfwd>
#include <string>

namespace mymyr::formalism
{
/// Reads either the plain lifted format (O P SI FI G A [X] [C] [PR] [K] [EG]) or the numeric one (O P N SI FI NI G NG M
/// A X [C] [PR] [K] [EG], with NC / NE / NA blocks per condition and effect). A section "PR <determinized> <k>" gives
/// what each of the k schemas of a probabilistic domain stands for (TaskData::outcomes): its action, outcome index and
/// probability as numerator and denominator. A section "C <k>" marks a task whose unused
/// parameters were collapsed and lists its k collapsed parameters (schema, position, written, representative or -1). A
/// section "K <k> <name>..." names the k constants of the domain, the first k objects (TaskData::constants_recorded);
/// an object that is not a constant and whose "o<i>" is the name of one gets underscores behind it. A text without the
/// section does not say which objects are constants. Throws std::runtime_error on malformed input.
TaskData read_task_text(std::istream& in);
TaskData read_task_text_file(const std::string& path);

/// The optional sections of a task's text, each written only for a task that records what it holds.
struct TextSections
{
    /// "K <k> <name>...": the constants of the domain (TaskData::constants_recorded; "K 0" for a domain with none).
    bool constants = true;
    /// "EG <complete> <k>", then k ground literals (predicate, sign, objects): the encoding goal. Without it, reading
    /// derives the encoding goal from the planner's goal (set_encoding_goal_from_normalized).
    bool encoding_goal = false;
    /// The number of parameters a disjunct of a precondition did not add, after the arity of each of the copies into
    /// which the disjunction splits an action (TaskData::original_arity). Without it, reading takes all of them as the
    /// action's own.
    bool original_arities = true;
};

/// Writes the task in this text format: the numeric variant iff the task has functions or a metric.
std::string write_task_text(const TaskData& t, const TextSections& sections = {});
}  // namespace mymyr::formalism
