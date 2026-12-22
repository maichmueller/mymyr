#pragma once

// A checker of the array contract of an encoded batch (encoder.hpp), for tests and debugging: it is linear in the batch
// and not meant for hot paths.

#include "mymyr/encoding/schema.hpp"
#include "mymyr/rl/task_arrays.hpp"

namespace mymyr::encoding
{
/// What a batch holds: an encoding, or the all-zero arrays of an encoding that did not fit its capacities.
enum class BatchForm : u8
{
    Encoded,
    Overflowed,
};

/// Throws std::invalid_argument ("mymyr: encoding: ...") naming the first violation of the contract of a batch encoded
/// for `schema`:
/// - array names, dtypes and shapes, and the scalars; entity_role, entity_ref and relation_args may be longer than the
///   batch needs (a capacity bundle), with zeros past it; relation_counts is present iff the schema stores counts, and
///   entity_role and entity_ref are present iff the schema does not have implicit entity arrays;
/// - offsets: start at 0, never decrease, end at the sizes of the arrays they index; the differences of relation_offsets
///   (cell (g, r) is segment g * R + r, or r * G + g in a relation-major batch) equal relation_counts, those of
///   relation_arg_offsets the counts times the relations' arities;
/// - every argument lies in the entity range of its graph, and the entity at an argument position has the role of the
///   position's slot role (an object for an argument slot, the auxiliary entity for an auxiliary slot, ...);
/// - each graph's objects come first and have their own index as entity_ref; a graph has at most one auxiliary entity, at
///   local index num_objects, and has it iff one of its tuples uses an auxiliary slot;
/// - no tuple occurs twice in a cell, and the tuples of a cell ascend strictly in lexicographic order;
/// - goal_complete is present iff the schema has goal relations, with values 0 and 1; the target arrays are present iff
///   the schema has targets, and target_offsets is a valid offset array; the history arrays are present iff the schema
///   has history, and history_offsets is a valid offset array;
/// - the entities of a graph past its objects are, in this order: the auxiliary entity; the goal entities, one per
///   literal of the goal that has a node, in the order of the names of the plain goal relations and then of the
///   literals' objects, each the first argument of the tuples of its literal in every relation whose literals all have
///   nodes, and referring to the literal by its key (literal_key.hpp; -2 minus the literal's row for a constant
///   literal); the subgoal entities, one per literal of the subgoal levels that has a node, numbered and referring the
///   same way; the action entities, one per tuple of an action relation with an action slot, numbered in the order of
///   the relations and tuples, each the first argument of its tuple and referring to a row of the graph's expansion (a
///   non-negative entity_ref); the history step entities, one per step of the graph's history, listed in step order by
///   history_entity and with ascending entity_ref; the history target entities, one per tuple of the history relations
///   with a history slot, numbered in the order of the relations and tuples, each the first argument of its tuple and
///   referring to it by its index among the graph's tuples in graph-major order (the cells' tuples in relation order);
///   the predicate virtual entities, one per predicate that has a tuple in the graph and none for the others, ascending
///   in the name of the predicate (EncodingSchema::virtual_rank; the entity_ref is the predicate's key,
///   EncodingSchema::virtual_key), each the predicate slot of exactly the tuples of its predicate's relations;
/// - with goal nodes in the plain relations alone (GoalNodeIn::Plain) the goal and subgoal entities are instead one per
///   tuple of those relations, numbered and referring like the history target entities;
/// - an entity of divided goals has the role of its part, and the literal holds or does not hold accordingly;
/// - the graph's targets are, in this order and each kind with its group (EncodingSchema::target_group_names): the goal
///   entities, the subgoal entities, the action entities and the history target entities whose kind or part the options
///   name in targets. A target of divided goals has the group of its part;
/// - with the Simple output: node_offsets is the entity offsets plus the tuples of the graphs before; the entity nodes
///   come first, labelled by their roles (or constants); the atom nodes follow, labelled with their relation after the
///   labels of the roles (EncodingSchema::simple_roles) in relation order;
///   the edges of a graph are the forward edges of its atoms' positions in (atom, position) order with the label of the
///   position, then the reverse edges with the label K + position, each between the atom and the entity at that
///   position, an entity of the position's slot role; and, when the batch stores the relation arrays, the atoms and
///   edges are exactly the tuples of the relations in graph-major tuple order.
/// - a custom schema's batch has version 2 and, per collection of its definition, `<name>_offsets` (a valid offset
///   array counting each graph's entities of the collection), `<name>_entity` (listing them in order) and one int32
///   array per field; the entities of a graph past its built-in ones are its collections' entities, one block per
///   collection in definition order with ascending, non-negative source indices as entity_ref, then the targets of the
///   definition's target groups, one per tuple of a relation with such a target, numbered in relation and tuple order,
///   each the first argument of its tuple, referring to the tuple by its graph-major index and listed in the target
///   arrays after the built-in targets with its group; a slot of a collection or target role holds an entity of that
///   collection or group; the tuples of the definition's relations keep the order and multiplicity of their sources;
/// - numeric_values is present iff the schema stores numeric values (a float32 or float64 array by numeric_dtype, which
///   the scalar numeric_dtype repeats), holds one entry per tuple of the numeric relations in the order of their
///   segments, and is zero past them; node_value is present iff the schema stores node values, is zero for every node
///   that is no numeric atom and, when the relation arrays are stored, equals the numeric value of every numeric atom
///   rounded to float32.
/// The relation arrays are checked iff the schema stores them.
///
/// `form` Overflowed checks the batch of an encoding that did not fit its capacities (FlatSizes::overflowed): the same
/// contract for its zero contents, except that static_relations is zero like every other array instead of listing the
/// schema's static relations, and then that every array is zero, apart from a custom schema's size words (they hold
/// the status and sizes of the encoding).
void validate(const rl::ArrayBundle& batch, const EncodingSchema& schema, BatchForm form = BatchForm::Encoded);
}
