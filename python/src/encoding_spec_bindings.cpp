#include "encoding_spec.hpp"

#include "mymyr/encoding/explain.hpp"
#include "mymyr/encoding/schema.hpp"
#include "mymyr/encoding/signature.hpp"
#include "mymyr/encoding/spec.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace mymyr::python
{
using namespace nb::literals;

namespace
{
using encoding::EncodingSpec;

/// The definition's input declarations: spec.input.
struct SpecInputs
{
    EncodingSpec spec;
};
/// The node sets of a definition: spec.nodes.
struct SpecNodes
{
    EncodingSpec spec;
};

std::optional<encoding::PredicateKind> predicate_kind(const std::optional<std::string>& kind)
{
    if (!kind)
        return std::nullopt;
    if (*kind == "fluent")
        return encoding::PredicateKind::Fluent;
    if (*kind == "derived")
        return encoding::PredicateKind::Derived;
    if (*kind == "static")
        return encoding::PredicateKind::Static;
    throw nb::value_error(("mymyr: encoding: a predicate's kind is 'fluent', 'derived', 'static' or None, not '" + *kind +
                           "'")
                              .c_str());
}

/// `slots`: Slots, or a tuple or list of Slots (concatenated in order).
encoding::Slots slots_of(nb::handle slots)
{
    if (nb::isinstance<encoding::Slots>(slots))
        return nb::cast<encoding::Slots>(slots);
    if (nb::isinstance<nb::tuple>(slots) || nb::isinstance<nb::list>(slots))
    {
        encoding::Slots out;
        for (nb::handle item : slots)
        {
            if (!nb::isinstance<encoding::Slots>(item))
                throw nb::type_error("mymyr: encoding: the slots of a relation are Slots or a sequence of Slots");
            out = out + nb::cast<encoding::Slots>(item);
        }
        return out;
    }
    throw nb::type_error("mymyr: encoding: the slots of a relation are Slots or a sequence of Slots");
}

/// A handle as the Python object of its class (Facts, StateWords, ...).
nb::typed<nb::object, encoding::SpecHandle> typed_handle(const encoding::SpecHandle& handle)
{
    const EncodingSpec spec = handle.spec();
    const auto as = [](auto&& typed) { return nb::typed<nb::object, encoding::SpecHandle>(nb::cast(typed)); };
    switch (handle.kind())
    {
    case encoding::HandleKind::Input:
        switch (*handle.input_kind())
        {
        case encoding::InputKind::StateWords: return as(spec.typed<encoding::StateWords>(handle));
        case encoding::InputKind::Rows: return as(spec.typed<encoding::Rows>(handle));
        }
        break;
    case encoding::HandleKind::Field:
        switch (*handle.field_type())
        {
        case encoding::FieldType::I32: return as(spec.typed<encoding::Field>(handle));
        case encoding::FieldType::TaggedBinding: return as(spec.typed<encoding::Bindings>(handle));
        case encoding::FieldType::Ref: return as(spec.typed<encoding::RefColumn>(handle));
        default: break;  // literals, objects and states have no handle class: the rows give them by name
        }
        break;
    case encoding::HandleKind::View:
        switch (*handle.op())
        {
        case encoding::SpecOp::Pairs:
        case encoding::SpecOp::Distinct:
        case encoding::SpecOp::Siblings:
        case encoding::SpecOp::Cousins: return as(spec.typed<encoding::Ends>(handle));
        case encoding::SpecOp::Rows:
        case encoding::SpecOp::Items: return as(spec.typed<encoding::Rows>(handle));
        case encoding::SpecOp::Actions:
        case encoding::SpecOp::ItemActions:
        case encoding::SpecOp::DistinctActions: return as(spec.typed<encoding::BindingItems>(handle));
        default: return as(spec.typed<encoding::Facts>(handle));
        }
    case encoding::HandleKind::Collection: return as(spec.typed<encoding::NodeSet>(handle));
    case encoding::HandleKind::Relation: return as(spec.typed<encoding::RelationHandle>(handle));
    case encoding::HandleKind::Family:
        return *handle.family_kind() == encoding::FamilyKind::Predicates
                   ? as(spec.typed<encoding::PredicateFamily>(handle))
                   : as(spec.typed<encoding::ActionFamily>(handle));
    }
    return nb::typed<nb::object, encoding::SpecHandle>(nb::cast(handle));
}

encoding::HandleKind handle_kind(const std::string& kind)
{
    for (encoding::HandleKind k : {encoding::HandleKind::Input, encoding::HandleKind::Field, encoding::HandleKind::View,
                                   encoding::HandleKind::Collection, encoding::HandleKind::Relation,
                                   encoding::HandleKind::Family})
        if (encoding::to_string(k) == kind)
            return k;
    throw nb::value_error(("mymyr: encoding: a handle's kind is 'input', 'field', 'view', 'collection', 'relation' or "
                           "'family', not '" + kind + "'")
                              .c_str());
}

/// A relation's name: a str, or a NameTemplate of a family's members.
/// A relation's name: a str or a NameTemplate.
using NameArg = Arg<std::variant<encoding::NameTemplate, std::string>>;

encoding::NameTemplate name_template(nb::handle name)
{
    if (nb::isinstance<nb::str>(name))
        return encoding::NameTemplate(nb::cast<std::string>(name));
    if (nb::isinstance<encoding::NameTemplate>(name))
        return nb::cast<encoding::NameTemplate>(name);
    throw nb::type_error("mymyr: encoding: a relation's name is a str or a NameTemplate");
}

/// A predicate of a facts view: a PredicateFamily (without an arity), or a predicate name with its arity.
using PredicateArg = Arg<std::variant<std::string, encoding::PredicateFamily>>;

encoding::PredicateRef predicate_ref(const PredicateArg& predicate, std::optional<u32> arity)
{
    if (nb::isinstance<encoding::PredicateFamily>(predicate))
    {
        if (arity)
            throw nb::type_error("mymyr: encoding: the arity of a predicate family is its members'");
        return nb::cast<const encoding::PredicateFamily&>(predicate);
    }
    if (!nb::isinstance<nb::str>(predicate) || !arity)
        throw nb::type_error("mymyr: encoding: the facts are of a PredicateFamily, or of a predicate name with its arity");
    return {nb::cast<std::string>(predicate), *arity};
}

/// A state whose atoms facts are taken from, or that literals are compared with.
using StateArg = Arg<std::variant<encoding::StateSource, encoding::StateWords>>;

encoding::StateSource state_source(const StateArg& state)
{
    if (nb::isinstance<encoding::StateSource>(state))
        return nb::cast<encoding::StateSource>(state);
    if (nb::isinstance<encoding::StateWords>(state))
        return nb::cast<const encoding::StateWords&>(state);
    throw nb::type_error("mymyr: encoding: a state is spec.state, spec.previous or an input of state words");
}

/// An action family without an arity, or an action name with its arity.
using ActionArg = Arg<std::variant<std::string, encoding::ActionFamily>>;

template<class Of>
encoding::BindingItems actions_of(const Of& of, const ActionArg& action, std::optional<u32> arity)
{
    if (nb::isinstance<encoding::ActionFamily>(action))
    {
        if (arity)
            throw nb::type_error("mymyr: encoding: the arity of an action family is its members'");
        return of(nb::cast<const encoding::ActionFamily&>(action));
    }
    if (!nb::isinstance<nb::str>(action) || !arity)
        throw nb::type_error("mymyr: encoding: the actions are of an ActionFamily, or of an action name with its arity");
    return of(nb::cast<std::string>(action), *arity);
}

encoding::Nullary nullary_policy(const std::string& policy)
{
    for (const encoding::Nullary n : {encoding::Nullary::Auxiliary, encoding::Nullary::Arity0, encoding::Nullary::Omit})
        if (encoding::to_string(n) == policy)
            return n;
    throw nb::value_error(
        ("mymyr: encoding: nullary is 'auxiliary', 'arity0' or 'omit', not '" + policy + "'").c_str());
}

/// What a reference column can name: rows, the actions of the call or the nodes of a set.
using RefTargetArg = Arg<std::variant<encoding::Rows, encoding::ActionRows, encoding::NodeSet>>;

encoding::RefColumn ref_column(const encoding::Rows& rows, std::string_view name, const RefTargetArg& to, bool optional)
{
    if (nb::isinstance<encoding::Rows>(to))
        return rows.ref(name, nb::cast<const encoding::Rows&>(to), optional);
    if (nb::isinstance<encoding::ActionRows>(to))
        return rows.ref(name, nb::cast<const encoding::ActionRows&>(to), optional);
    if (nb::isinstance<encoding::NodeSet>(to))
        return rows.ref(name, nb::cast<const encoding::NodeSet&>(to), optional);
    throw nb::type_error("mymyr: encoding: a reference column names Rows, spec.actions or a NodeSet");
}

/// `rows[0]`, `rows[-1]` and `rows[k:]`.
nb::typed<nb::object, std::variant<encoding::RowRef, encoding::Rows>> rows_item(
    const encoding::Rows& rows, const Arg<std::variant<i64, nb::slice>>& item)
{
    using Out = nb::typed<nb::object, std::variant<encoding::RowRef, encoding::Rows>>;
    if (nb::isinstance<nb::slice>(item))
    {
        const nb::object start = item.attr("start");
        i64 from = 0;
        if (!start.is_none() && !nb::try_cast(start, from))
            throw nb::type_error("mymyr: encoding: the start of a view of rows is an int");
        if (from < 0 || from >= i64{encoding::k_keep_all} || !item.attr("stop").is_none() ||
            !item.attr("step").is_none())
            throw nb::value_error(
                "mymyr: encoding: rows: a view is rows[k:] with k >= 0; the last k rows are keep_last=k");
        return Out(nb::cast(rows.from(static_cast<u32>(from))));
    }
    i64 index = 0;
    if (!nb::try_cast(item, index))
        throw nb::type_error("mymyr: encoding: rows are indexed by 0, -1 or a slice k:");
    if (index != 0 && index != -1)
        throw nb::value_error("mymyr: encoding: rows: rows[0] is the first and rows[-1] the last row of a graph; no "
                              "other row has a node by its position");
    return Out(nb::cast(index == 0 ? rows.first() : rows.last()));
}

/// Adds the sources of a node set that `source` stands for under `role`: a view, an input of rows, literals, or a list
/// of them.
void add_sources(std::vector<encoding::NodeSource>& out, const std::string& role, nb::handle source)
{
    if (nb::isinstance<encoding::LiteralSource>(source))
        out.emplace_back(role, nb::cast<const encoding::LiteralSource&>(source));
    else if (nb::isinstance<encoding::SpecHandle>(source))
        out.emplace_back(role, nb::cast<const encoding::SpecHandle&>(source));
    else if (nb::isinstance<nb::list>(source) || nb::isinstance<nb::tuple>(source))
        for (nb::handle item : source)
            add_sources(out, role, item);
    else
        throw nb::type_error("mymyr: encoding: a source of a node set is Facts, a LiteralSource, BindingItems or Rows, "
                             "a list of them, or a dict of an entity role to one of these");
}

/// The sign of a literal: +1 or -1.
i32 literal_sign(i32 sign)
{
    if (sign != 1 && sign != -1)
        throw nb::value_error(("mymyr: encoding: a literal's sign is +1 or -1, not " + std::to_string(sign)).c_str());
    return sign;
}

std::string canonical_text(const RecordDict& record)
{
    return nb::cast<std::string>(nb::module_::import_("json").attr("dumps")(record, "sort_keys"_a = true,
                                                                            "separators"_a = nb::make_tuple(",", ":")));
}

nb::dict array_dict(const encoding::SignatureArray& a)
{
    nb::dict out;
    out["name"] = a.name;
    out["dtype"] = a.dtype;
    out["extents"] = nb::tuple(nb::cast(a.extents));
    out["row_axis"] = a.row_axis;
    out["optional"] = a.optional;
    return out;
}

nb::list arrays_list(const std::vector<encoding::SignatureArray>& arrays)
{
    nb::list out;
    for (const encoding::SignatureArray& a : arrays)
        out.append(array_dict(a));
    return out;
}
}  // namespace

nb::typed<nb::object, std::optional<RecordDict>> signature_dict(const encoding::EncodingSchema& schema)
{
    if (schema.has_horizon())
        return nb::typed<nb::object, std::optional<RecordDict>>(nb::none());
    const encoding::LogicalSignature s = encoding::logical_signature(schema);
    nb::dict out;
    out["operands"] = arrays_list(s.operands);
    out["results"] = arrays_list(s.results);
    out["size_words"] = nb::tuple(nb::cast(s.size_words));
    nb::list collections;
    for (const encoding::SignatureCollection& c : s.collections)
    {
        nb::dict d;
        d["name"] = c.name;
        d["first_result"] = c.first_result;
        d["fields"] = nb::tuple(nb::cast(c.fields));
        collections.append(d);
    }
    out["collections"] = collections;
    nb::list inputs;
    if (schema.custom())
        for (const encoding::SpecProgram::Input& in : schema.spec()->inputs)
        {
            nb::dict d;
            d["name"] = in.name;
            d["kind"] = in.kind == encoding::InputKind::StateWords ? "state_words" : "rows";
            nb::list columns;
            for (const encoding::SpecProgram::Field& f : in.fields)
                columns.append(nb::make_tuple(f.name, std::string(encoding::to_string(f.type)), f.arity));
            d["columns"] = nb::tuple(columns);
            inputs.append(d);
        }
    out["inputs"] = inputs;
    return nb::typed<nb::object, std::optional<RecordDict>>(out);
}

nb::dict explanation_dict(const encoding::EncodingContext& context)
{
    encoding::Explanation x;
    {
        nb::gil_scoped_release release;
        x = encoding::explain(context);
    }
    nb::list relations;
    for (const encoding::RelationPlan& r : x.relations)
    {
        nb::dict d;
        d["id"] = r.id;
        d["name"] = r.name;
        d["lane"] = r.lane;
        d["source"] = r.source;
        d["slots"] = nb::tuple(nb::cast(r.slots));
        d["op"] = r.op;
        d["kernel"] = r.kernel;
        d["bound"] = r.bound;
        d["max_tuples"] = r.max_tuples ? nb::object(nb::int_(*r.max_tuples)) : nb::none();
        relations.append(d);
    }
    nb::list nodes;
    for (const encoding::NodePlan& n : x.nodes)
    {
        nb::dict d;
        d["name"] = n.name;
        d["source"] = n.source;
        d["role"] = n.role;
        d["targets"] = nb::tuple(nb::cast(n.targets));
        d["bound"] = n.bound;
        d["max_nodes"] = n.max_nodes ? nb::object(nb::int_(*n.max_nodes)) : nb::none();
        d["relations"] = nb::tuple(nb::cast(n.relations));
        nodes.append(d);
    }
    nb::list inputs;
    for (const encoding::InputRequirement& in : x.inputs)
    {
        nb::dict d;
        d["name"] = in.name;
        d["kind"] = in.kind;
        d["optional"] = in.optional;
        d["arrays"] = arrays_list(in.arrays);
        inputs.append(d);
    }
    nb::dict out;
    out["relations"] = relations;
    out["nodes"] = nodes;
    out["inputs"] = inputs;
    out["derived_instances"] = x.derived_instances;
    out["instances"] = x.instances;
    out["text"] = x.text();
    return out;
}

nb::typed<nb::object, std::optional<EncodingSpec>> spec_of(const encoding::EncodingSchema& schema)
{
    using Out = nb::typed<nb::object, std::optional<EncodingSpec>>;
    if (schema.custom())
        return Out(nb::cast(EncodingSpec::from_canonical(schema.spec()->canonical)));
    if (schema.has_horizon())
        return Out(nb::none());  // a schema of its own: its definition (EncodingSpec.preset) binds to another one
    return Out(nb::cast(EncodingSpec::preset(encoding::logical_options(schema.options()))));
}

void bind_encoding_spec(nb::module_& module)
{
    using encoding::SpecHandle;

    nb::class_<encoding::Slots>(
        module, "Slots",
        "The slots of a relation's tuples, in order: the objects of the relation's items and the entities that the "
        "positions of its items refer to. `a + b` concatenates; a tuple or list of Slots is their concatenation.")
        .def(nb::init<>(), "No slot: the slots of a relation over the facts of a nullary predicate.")
        .def("__add__", [](const encoding::Slots& a, const encoding::Slots& b) { return a + b; }, "other"_a)
        .def("__len__", &encoding::Slots::size);

    nb::class_<SpecHandle>(
        module, "SpecHandle",
        "A declaration of an EncodingSpec: an input, a column of one, a view (facts, a mask difference or "
        "intersection, some rows of an input, pairs of rows), a node set or a relation. Handles are immutable and "
        "belong to one definition; using one with another definition raises ValueError. Equal handles are the same "
        "declaration: the declarations of one kind and key of equal definitions (EncodingSpec.__eq__), so a definition "
        "restored by pickle or from_dict gives handles equal to the original's.")
        .def_prop_ro("kind", [](const SpecHandle& h) { return std::string(encoding::to_string(h.kind())); },
                     "'input', 'field', 'view', 'collection', 'relation' or 'family'.")
        .def_prop_ro("key", &SpecHandle::key,
                     "The symbolic key: the name of an input, node set or relation, `<input>.<column>` of a column, an "
                     "expression such as `(state.facts(on/2) - previous.facts(on/2))` of a view.")
        .def_prop_ro("spec", &SpecHandle::spec, "The definition the handle belongs to.")
        .def(
            "__eq__",
            [](const SpecHandle& self, nb::handle other)
            { return nb::isinstance<SpecHandle>(other) && self == nb::cast<const SpecHandle&>(other); },
            "other"_a)
        .def("__hash__", [](const SpecHandle& self) { return std::hash<std::string>{}(self.key()); })
        .def("__repr__", [](const SpecHandle& self)
             { return "<" + std::string(encoding::to_string(self.kind())) + " " + self.key() + ">"; });

    nb::class_<encoding::Facts, SpecHandle>(
        module, "Facts",
        "The atoms of a predicate, or of each member of a predicate family, in a state (spec.state.facts, "
        "spec.previous.facts, StateWords.facts, also one per row or action), or the literals of one sign of the goal, "
        "of a subgoal level or of the signed masks of an input's rows (spec.goal.facts, spec.subgoal(l).facts, "
        "rows.signed_masks(name).facts). `a & b` are the facts of both, `a - b` those of a that b does not have, "
        "`true_in(state)` and `false_in(state)` the literals that hold in a state or do not: conjunctions of at most "
        "four masks over the same predicate (the same family, member by member). A relation over the facts of a family "
        "is declared once with a NameTemplate and bound as one relation per member, the relation the member's own "
        "facts would give.")
        .def_prop_ro(
            "predicate",
            [](const encoding::Facts& self)
            { return self.family() ? std::nullopt : std::optional<std::string>(self.predicate()); },
            "The predicate's name (None for the facts of a family).")
        .def_prop_ro(
            "arity",
            [](const encoding::Facts& self) { return self.family() ? std::nullopt : std::optional<u32>(self.arity()); },
            "The predicate's arity (None for the facts of a family).")
        .def_prop_ro("family", &encoding::Facts::family, "The PredicateFamily whose members' facts these are, or None.")
        .def_prop_ro("sign", [](const encoding::Facts& self)
                     { return self.sign() == 0 ? std::nullopt : std::optional<i32>(self.sign()); },
                     "+1 or -1 for literals, None for atoms.")
        .def_prop_ro("item", &encoding::Facts::item,
                     "The row of facts per row of an input, for a node set over the rows (`step[facts.item]`, the same "
                     "as `step[facts]`).")
        .def_prop_ro("objects", &encoding::Facts::objects,
                     "The predicate's arguments of each fact, one slot each (of a family: each member's arguments). A "
                     "nullary literal has the slot that the definition's nullary policy gives, a nullary atom none. "
                     "Beside a preset with predicate virtual nodes those of a literal start with its predicate's node.")
        .def(
            "objects_as", [](const encoding::Facts& self, const std::string& nullary)
            { return self.objects_as(nullary_policy(nullary)); }, "nullary"_a,
            "The objects with a nullary policy of these slots alone: 'auxiliary', 'arity0' or 'omit'.")
        .def("true_in", [](const encoding::Facts& self, const StateArg& state) { return self.true_in(state_source(state)); },
             "state"_a, "The facts whose literal holds in `state` (an atom counts as its positive literal).")
        .def("false_in",
             [](const encoding::Facts& self, const StateArg& state) { return self.false_in(state_source(state)); },
             "state"_a, "The facts whose literal does not hold in `state`.")
        .def("__sub__", [](const encoding::Facts& a, const encoding::Facts& b) { return a - b; }, "other"_a,
             "The facts that `other` does not have; `other` adds one mask at most.")
        .def("__and__", [](const encoding::Facts& a, const encoding::Facts& b) { return a & b; }, "other"_a,
             "The facts that both have.");

    nb::class_<encoding::StateSource>(
        module, "StateSource",
        "A state whose atoms facts are taken from: the encoded one (EncodingSpec.state), the one before it "
        "(EncodingSpec.previous), the one of each row of an input (Rows.states) or the one that each action leads to "
        "(spec.actions.after). An input of state words serves in its place.")
        .def(
            "__getitem__",
            [](const encoding::StateSource& self, const Arg<std::variant<encoding::RefColumn, encoding::Rows>>& of)
            {
                if (nb::isinstance<encoding::RefColumn>(of))
                    return self[nb::cast<const encoding::RefColumn&>(of)];
                if (nb::isinstance<encoding::Rows>(of))
                    return self[nb::cast<const encoding::Rows&>(of)];
                throw nb::type_error("mymyr: encoding: the states of a column are taken by a reference column or by a "
                                     "view of its rows");
            },
            "rows"_a,
            "Of a column of states: `states[ref]` is the state of the row that `ref` names, one per row of the "
            "reference column's input (a value that names no retained row gives a state without fluent and derived "
            "atoms); `states[rows[k:]]` are the states of these rows alone.")
        .def(
            "facts",
            [](const encoding::StateSource& self, const PredicateArg& predicate, std::optional<u32> arity,
               const std::optional<std::string>& kind)
            { return self.facts(predicate_ref(predicate, arity), predicate_kind(kind)); },
            "predicate"_a, nb::kw_only(), "arity"_a.none() = nb::none(), "kind"_a.none() = nb::none(),
            "The facts of the predicate named `predicate` of arity `arity` in the state (static facts: the instance's "
            "rows), or of each member of a PredicateFamily. `kind` ('fluent', 'derived', 'static'), if given, must be "
            "the predicate's kind in the domain; a family's members have the kinds its filter selects and take no "
            "kind.");

    nb::class_<encoding::LiteralSource>(
        module, "LiteralSource",
        "Literals of both signs of every predicate that has goal relations: those of the goal (EncodingSpec.goal), of "
        "a subgoal level (EncodingSpec.subgoal) or observed at the rows of an input (Rows.signed_masks), all of them "
        "or those that hold or do not hold in some states. A node set or a target group takes them as one source.")
        .def(
            "facts",
            [](const encoding::LiteralSource& self, const PredicateArg& predicate, i32 sign, std::optional<u32> arity)
            { return self.facts(predicate_ref(predicate, arity), literal_sign(sign)); },
            "predicate"_a, "sign"_a, nb::kw_only(), "arity"_a.none() = nb::none(),
            "The literals of sign `sign` (+1 or -1) of each member of a PredicateFamily, or of the predicate named "
            "`predicate` of arity `arity`.")
        .def("true_in",
             [](const encoding::LiteralSource& self, const StateArg& state) { return self.true_in(state_source(state)); },
             "state"_a, "The literals that hold in `state`.")
        .def("false_in",
             [](const encoding::LiteralSource& self, const StateArg& state) { return self.false_in(state_source(state)); },
             "state"_a, "The literals that do not hold in `state`.")
        .def("split",
             [](const encoding::LiteralSource& self, const StateArg& state) { return self.split(state_source(state)); },
             "state"_a, "The literals that hold in `state`, and those that do not.");

    nb::class_<encoding::StateWords, SpecHandle>(
        module, "StateWords",
        "An input of state words, uint64 [G, W]: fluent words numbered by the row's task, like the states.")
        .def(
            "facts", [](const encoding::StateWords& self, const PredicateArg& predicate, std::optional<u32> arity)
            { return self.facts(predicate_ref(predicate, arity)); },
            "predicate"_a, nb::kw_only(), "arity"_a.none() = nb::none(),
            "The facts of the fluent predicate named `predicate` of arity `arity` in these words, or of each member of "
            "a PredicateFamily of fluent predicates (each_domain_predicate(static=False, derived=False)).");

    nb::class_<encoding::RowRef, SpecHandle>(
        module, "RowRef",
        "The row that a node of a set over rows is of: the row of an item, an end of a pair, or the first or last row "
        "of a graph (`rows[0]`, `rows[-1]`).")
        .def_prop_ro("position",
                     [](const encoding::RowRef& p) { return std::string(encoding::to_string(p.position())); });

    nb::class_<encoding::Field, SpecHandle>(module, "Field", "An int32 column of an input's rows: [G, K].");

    nb::class_<encoding::RefColumn, SpecHandle>(
        module, "RefColumn",
        "A column of an input's rows whose values name rows, actions of the call or nodes, int32 [G, K] (Rows.ref). "
        "`set[ref]` is the node that a row's value names. A tuple whose value names no node does not exist: -1, a row "
        "outside the view or the retained ones, an atom that does not hold, a literal without a node in the set.");

    nb::class_<encoding::Ends, SpecHandle>(
        module, "Ends",
        "Pairs of rows of an input: Rows.pairs, Rows.distinct, and the siblings and cousins of the latter.")
        .def_prop_ro("left", &encoding::Ends::left, "The row on the left of each pair, for a node set over the rows.")
        .def_prop_ro("right", &encoding::Ends::right, "The row on the right of each pair.")
        .def("siblings", &encoding::Ends::siblings,
             "Of distinct pairs (parent, child): the ordered pairs of different children of one parent, ascending.")
        .def("cousins", &encoding::Ends::cousins,
             "Of distinct pairs (parent, child): the ordered pairs of different children of two siblings, ascending.");

    nb::class_<encoding::NameTemplate>(
        module, "NameTemplate",
        "A relation name made of literal text and the tokens of a family member (PredicateFamily.name, "
        "ActionFamily.qualified_name, ...), concatenated with `+` (a str on either side is literal text). A relation "
        "over a family's view is named by a template: one relation per member.")
        .def(nb::init<const std::string&>(), "text"_a, "The literal name `text`.")
        .def("__add__", [](const encoding::NameTemplate& a, const NameArg& b) { return a + name_template(b); },
             "other"_a)
        .def("__radd__", [](const encoding::NameTemplate& a, const NameArg& b) { return name_template(b) + a; },
             "other"_a)
        .def_prop_ro("text", &encoding::NameTemplate::text,
                     "The template with its tokens written {name}, {qualified_name} and {arity}.")
        .def_prop_ro(
            "tokens",
            [](const encoding::NameTemplate& self)
            {
                std::vector<std::pair<std::string, std::string>> out;
                for (const encoding::NameToken& token : self.tokens())
                {
                    switch (token.kind)
                    {
                    case encoding::NameToken::Kind::Text: out.emplace_back("text", token.text); break;
                    case encoding::NameToken::Kind::Name: out.emplace_back("name", ""); break;
                    case encoding::NameToken::Kind::QualifiedName: out.emplace_back("qualified_name", ""); break;
                    case encoding::NameToken::Kind::Arity: out.emplace_back("arity", ""); break;
                    }
                }
                return out;
            },
            "The tokens in order: ('text', text), ('name', ''), ('qualified_name', '') or ('arity', '').")
        .def_prop_ro("parameterized", &encoding::NameTemplate::parameterized,
                     "Whether the template has a token of a family member.")
        .def("__str__", &encoding::NameTemplate::text)
        .def("__repr__", [](const encoding::NameTemplate& self) { return "<NameTemplate " + self.text() + ">"; });

    nb::class_<encoding::PredicateFamily, SpecHandle>(
        module, "PredicateFamily",
        "Every domain predicate that passes a filter (EncodingSpec.each_domain_predicate), as one handle: the views "
        "and relations made with it are declared once and bound for each member.")
        .def_prop_ro("name", &encoding::PredicateFamily::name, "The member's predicate name, as a name token.")
        .def_prop_ro("arity", &encoding::PredicateFamily::arity, "The member's arity, as a name token.")
        .def_prop_ro(
            "filter",
            [](const encoding::PredicateFamily& self)
            {
                const encoding::PredicateFilter& f = self.filter();
                nb::dict out;
                out["static"] = f.static_predicates;
                out["fluent"] = f.fluent;
                out["derived"] = f.derived;
                out["equality"] = f.equality;
                out["compiled"] = f.compiled;
                out["types"] = f.types;
                return out;
            },
            "The filter, keyed like the keywords of each_domain_predicate.");

    nb::class_<encoding::ActionFamily, SpecHandle>(
        module, "ActionFamily",
        "Every normalized action family of the domain (the action schemas of one name and arity), as one handle "
        "(EncodingSpec.each_normalized_action_family).")
        .def_prop_ro("name", &encoding::ActionFamily::name, "The family's schema name, as a name token.")
        .def_prop_ro("qualified_name", &encoding::ActionFamily::qualified_name,
                     "The family's action relation name: the schema name, `name#arity` when the domain has the name "
                     "with several arities.")
        .def_prop_ro("arity", &encoding::ActionFamily::arity, "The family's arity, as a name token.");

    nb::class_<encoding::BindingItems, SpecHandle>(
        module, "BindingItems",
        "The actions of one normalized action family (or of each family): the applicable ground actions of a call, "
        "each once (EncodingSpec.actions.of), or those of an input's rows (Rows.bindings(name).of), an item per row "
        "whose action is of the family.")
        .def_prop_ro("item", &encoding::BindingItems::item,
                     "The row of an action of an input, for a node set over its rows.")
        .def("distinct", &encoding::BindingItems::distinct, "ref"_a,
             "Of the actions of an input's rows: the distinct pairs of the row that `ref` names and an action, "
             "ascending; `set[ref]` is then the node of that row.")
        .def_prop_ro("objects", &encoding::BindingItems::objects,
                     "The normalized parameters of each action, one slot each. An action without parameters has the "
                     "slot that the definition's nullary policy gives.")
        .def(
            "objects_as", [](const encoding::BindingItems& self, const std::string& nullary)
            { return self.objects_as(nullary_policy(nullary)); }, "nullary"_a,
            "The objects with a nullary policy of these slots alone: 'auxiliary', 'arity0' or 'omit'.");

    nb::class_<encoding::ActionRows>(
        module, "SpecActions",
        "The ground actions that apply in the encoded state, which a call passes with `actions` "
        "(EncodingSpec.actions).")
        .def_prop_ro("after", &encoding::ActionRows::after,
                     "The state that each action leads to: `goal.false_in(spec.state).true_in(spec.actions.after)` are "
                     "the pairs of an action and a goal that it newly satisfies. The actions of a call then have "
                     "successor states (EncodingActions.of with successors).")
        .def(
            "of",
            [](const encoding::ActionRows& self, const ActionArg& action, std::optional<u32> arity)
            { return actions_of([&](const auto&... a) { return self.of(a...); }, action, arity); },
            "action"_a, nb::kw_only(), "arity"_a.none() = nb::none(),
            "The actions of each member of an ActionFamily, or of the schemas named `action` with `arity` normalized "
            "parameters.");

    nb::class_<encoding::Bindings, SpecHandle>(
        module, "Bindings",
        "The actions of an input's rows (Rows.bindings): `<column>.schema` int32 [G, K], a schema id of the table or "
        "-1 for none, and `<column>.binding` int32 [G, K, B], its normalized parameters (objects of the row's task).")
        .def(
            "of",
            [](const encoding::Bindings& self, const ActionArg& action, std::optional<u32> arity)
            { return actions_of([&](const auto&... a) { return self.of(a...); }, action, arity); },
            "action"_a, nb::kw_only(), "arity"_a.none() = nb::none(),
            "The actions of each member of an ActionFamily, or of the schemas named `action` with `arity` normalized "
            "parameters: an item per row whose action is of them.");

    nb::class_<encoding::Rows, SpecHandle>(
        module, "Rows",
        "An input of rows with columns (EncodingSpec.input.rows), of which the newest keep_last of a graph are "
        "retained, oldest first, or a view `rows[k:]` of them without the first k retained ones. A call passes a dict: "
        "padded, `count` int32 [G] and one array [G, K, ...] per column; ragged, `offsets` [G + 1] and arrays [N, "
        "...]; or a ring, `count` and `head` int32 [G], with `first` int32 [G], the serial number of the oldest stored "
        "row, when columns refer to its rows. Declaring a column again with the same type returns it. A column's name "
        "is an identifier other than 'offsets', 'entity', 'count', 'head' and 'first'; 'objects' is a column of "
        "objects.")
        .def_prop_ro(
            "keep_last", [](const encoding::Rows& self)
            { return self.keep_last() == encoding::k_keep_all ? std::nullopt : std::optional<u32>(self.keep_last()); },
            "How many rows are retained, None for all.")
        .def("field", &encoding::Rows::field, "name"_a, "A column of integers, int32 [G, K].")
        .def("objects", &encoding::Rows::objects, "name"_a, "arity"_a = 1,
             "A column of `arity` objects, int32 [G, K, arity] (objects of the row's task), as slots of a relation "
             "over the rows or over facts or actions of them.")
        .def("ref", &ref_column, "name"_a, "to"_a, "optional"_a = false,
             "A column int32 [G, K] whose values name what the graph has in `to`: Rows, by the index of the row in its "
             "input (also for a view; in a ring by its serial number); spec.actions, by the canonical successor index "
             "of the action; or a NodeSet of goal or subgoal literals or of atoms of the state, by literal key "
             "(encoding.literal_keys). With `optional` the value -1 names nothing.")
        .def("states", &encoding::Rows::states, "name"_a,
             "A column of states: `<name>` uint64 [G, K, W], fluent words numbered by the row's task, and "
             "`<name>.derived` uint64 [G, K, D], optional (the encoder evaluates the axioms without it).")
        .def("signed_masks", &encoding::Rows::signed_masks, "name"_a,
             "The column of literals observed at each row, masks over the fluent and derived slots of the row's task: "
             "`<name>.pos` and `<name>.neg` uint64 [G, K, W], with derived predicates `<name>.derived_pos` and "
             "`<name>.derived_neg` uint64 [G, K, D]. One per input.")
        .def("bindings", &encoding::Rows::bindings, "name"_a, "The column of actions, one per row. One per input.")
        .def("pairs", &encoding::Rows::pairs, "left"_a, "right"_a,
             "The pairs (j + left, j + right) of the rows' positions for increasing j: max(used - max(left, right), 0) "
             "of them for `used` rows (equal offsets pair each row with itself).")
        .def("distinct", &encoding::Rows::distinct, "left"_a, "right"_a,
             "The distinct pairs of rows that two reference columns of these rows name, ascending; a row of which one "
             "names nothing is left out.")
        .def_prop_ro("item", &encoding::Rows::item, "The row, for a relation over the rows.")
        .def("__getitem__", &rows_item, "index"_a,
             "`rows[0]` and `rows[-1]`: the first and the last of the rows of a graph, whose node is `set[rows[0]]`; "
             "`rows[k:]`: the rows without the first k. The last k rows are those of keep_last=k.");

    nb::class_<encoding::Tree>(
        module, "Tree",
        "A search tree as inputs of rows (EncodingSpec.input.tree): a row of `nodes` per node, with its state, row 0 "
        "the root, and a row of `edges` per edge, with its ends and its action. A call passes a HorizonView, or a dict "
        "{'nodes': {...}, 'edges': {...}} of their columns.")
        .def_ro("nodes", &encoding::Tree::nodes, "The nodes (without the root: the view of the others).")
        .def_ro("edges", &encoding::Tree::edges, "The edges.")
        .def_ro("state", &encoding::Tree::state,
                "The states of the nodes; `state[src]` and `state[dst]` those of an edge.")
        .def_ro("src", &encoding::Tree::src, "The node that each edge starts at.")
        .def_ro("dst", &encoding::Tree::dst, "The node that each edge leads to.")
        .def_ro("actions", &encoding::Tree::actions, "The action of each edge.");

    nb::class_<encoding::NodeRef, encoding::Slots>(
        module, "NodeRef",
        "The nodes that items have in a set, `set[items]`: one slot of a relation over those items, and the nodes that "
        "EncodingSpec.targets lists.");

    nb::class_<encoding::NodeSet, SpecHandle>(
        module, "NodeSet",
        "A set of nodes, one entity per item of its sources: a declared one (EncodingSpec.entities) or one of the "
        "preset (EncodingSpec.nodes). `set[items]` is the node of an item of a relation's source: facts or actions "
        "that lie in the set (`fact[here]`, `goal[want]`, `move[actions]`), or rows (`step[trace]`, "
        "`step[pairs.left]`, `step[trace[0]]`, and `step[facts]` for facts and actions of the rows that the set is "
        "over). `set[ref]` is the node that a reference column of the relation's rows names, and `set[ref, facts]` the "
        "node that the same atom has in the row that `ref` names. With a LiteralSource it is the nodes of those "
        "literals, for a target group.")
        .def(
            "__getitem__",
            [](const encoding::NodeSet& self,
               const Arg<std::variant<SpecHandle, encoding::LiteralSource,
                                      std::pair<encoding::RefColumn, encoding::Facts>>>& items) -> encoding::NodeRef
            {
                if (nb::isinstance<nb::tuple>(items) && nb::len(items) == 2)
                {
                    const nb::object ref = items[0], facts = items[1];
                    if (nb::isinstance<encoding::RefColumn>(ref) && nb::isinstance<encoding::Facts>(facts))
                        return self.at(nb::cast<const encoding::RefColumn&>(ref),
                                       nb::cast<const encoding::Facts&>(facts));
                }
                if (nb::isinstance<encoding::RefColumn>(items))
                    return self[nb::cast<const encoding::RefColumn&>(items)];
                if (nb::isinstance<encoding::LiteralSource>(items))
                    return self[nb::cast<const encoding::LiteralSource&>(items)];
                if (nb::isinstance<encoding::RowRef>(items))
                    return self[nb::cast<const encoding::RowRef&>(items)];
                if (!nb::isinstance<SpecHandle>(items))
                    throw nb::type_error("mymyr: encoding: the nodes of a set are those of Facts, a LiteralSource, "
                                         "BindingItems, a row, a RefColumn, or a pair (RefColumn, Facts)");
                return self[nb::cast<const SpecHandle&>(items)];
            },
            "items"_a);

    nb::class_<encoding::RelationHandle, SpecHandle>(
        module, "RelationHandle",
        "A relation of a definition. A schema of the definition maps it to its relation id (schema.relation_id); a "
        "relation over a family is one relation per member, found by the member's name.");

    nb::class_<encoding::EventNames>(
        module, "EventNames",
        "The names an event log's relations get from event_relations: `literal(predicates, sign)` gives the name "
        "template of a predicate family's literals of a sign, `action(actions)` that of an action family's actions, "
        "and `group` is the target group of their per-tuple targets. EventNames(literal=, action=, group=) takes the "
        "two as callables (each returning a NameTemplate or a str); a variant of the event_relations recipe calls "
        "them, also those of EventNames.history().")
        .def(
            "__init__",
            [](encoding::EventNames* self,
               nb::typed<nb::callable, std::variant<encoding::NameTemplate, std::string>(
                                           const encoding::PredicateFamily&, i32)> literal,
               nb::typed<nb::callable, std::variant<encoding::NameTemplate, std::string>(
                                           const encoding::ActionFamily&)> action,
               std::string group)
            {
                new (self) encoding::EventNames{
                    [literal](const encoding::PredicateFamily& p, i32 sign)
                    {
                        return name_template(literal(p, sign));
                    },
                    [action](const encoding::ActionFamily& a)
                    {
                        return name_template(action(a));
                    },
                    std::move(group)};
            },
            nb::kw_only(), "literal"_a, "action"_a, "group"_a)
        .def(
            "literal",
            [](const encoding::EventNames& self, const encoding::PredicateFamily& predicates, i32 sign)
            { return self.literal(predicates, literal_sign(sign)); },
            "predicates"_a, "sign"_a,
            "The name template of the literals of sign `sign` (+1 or -1) of the predicate family `predicates`.")
        .def(
            "action", [](const encoding::EventNames& self, const encoding::ActionFamily& actions)
            { return self.action(actions); }, "actions"_a,
            "The name template of the actions of the action family `actions`.")
        .def_prop_ro("group", [](const encoding::EventNames& self) { return self.group; },
                     "The target group of the per-tuple targets.")
        .def_static("history", &encoding::EventNames::history,
                    "The names of the history relations: `[+]p[hist]` and `[-]p[hist]`, `name[hist]` "
                    "(`name#arity[hist]` for a name of several arities), the target group 'history'.");

    nb::class_<encoding::EventRelations>(module, "EventRelations", "The relations event_relations declares.")
        .def_ro("positive", &encoding::EventRelations::positive, "The positive literals, one relation per predicate.")
        .def_ro("negative", &encoding::EventRelations::negative, "The negative literals, one relation per predicate.")
        .def_ro("action", &encoding::EventRelations::action,
                "The actions, one relation per action family (None without `taken`).")
        .def_ro("nodes", &encoding::EventRelations::nodes,
                "The node set of the literals and actions (None without `event`).");

    nb::class_<SpecInputs>(module, "SpecInputs",
                           "The inputs of a definition (EncodingSpec.input). An input's name is an identifier, unique "
                           "among the inputs, other than 'state' and the names of the core operands of an encode call "
                           "(states, task_ids, derived and the goal, subgoal, history and action arrays of "
                           "schema.signature). Identifiers joined by dots name an input of a group: a call passes "
                           "`tree.nodes` and `tree.edges` as {'tree': {'nodes': ..., 'edges': ...}}.")
        .def(
            "state_words", [](SpecInputs& self, std::string_view name, bool optional)
            { return self.spec.state_words(name, optional); },
            "name"_a, "optional"_a = false,
            "Declares state words aligned with the row's task: uint64 [G, W] over its fluent slots.")
        .def(
            "rows",
            [](SpecInputs& self, std::string_view name, std::optional<u32> keep_last, bool optional)
            { return self.spec.rows(name, keep_last.value_or(encoding::k_keep_all), optional); },
            "name"_a, "keep_last"_a.none() = nb::none(), "optional"_a = false,
            "Declares rows, of which the newest `keep_last` of a graph are retained (None: all). Their columns are "
            "declared on the result.")
        .def(
            "tree", [](SpecInputs& self, std::string_view name, bool root) { return self.spec.tree(name, root); },
            "name"_a = "tree", "root"_a = true,
            "Declares a search tree: the rows `<name>.nodes` with the states `state` and `<name>.edges` with the "
            "references `src` and `dst` and the actions `actions`. Without `root` the root is no item: `nodes` is the "
            "view without it, and an edge from it names no node.")
        .def(
            "__getitem__",
            [](const SpecInputs& self, std::string_view name)
            {
                return nb::typed<nb::object, std::variant<encoding::StateWords, encoding::Rows>>(
                    typed_handle(self.spec.input(name)));
            },
            "name"_a, "The input named `name`. Raises ValueError for an unknown name.");

    nb::class_<SpecNodes>(module, "SpecNodes",
                          "The node sets of a definition by name (EncodingSpec.nodes): the sets of its preset ('goal', "
                          "'subgoal' and 'action', as far as the preset's options name such nodes) and the declared "
                          "ones.")
        .def("__getitem__", [](const SpecNodes& self, std::string_view name) { return self.spec.nodes(name); }, "name"_a,
             "The node set `name`. Raises ValueError for a name the definition does not have.")
        .def("__contains__",
             [](const SpecNodes& self, std::string_view name)
             {
                 const std::vector<std::string> names = self.spec.node_names();
                 return std::ranges::find(names, name) != names.end();
             },
             "name"_a)
        .def("__len__", [](const SpecNodes& self) { return self.spec.node_names().size(); })
        .def("__iter__", [](const SpecNodes& self) { return nb::iter(nb::tuple(nb::cast(self.spec.node_names()))); })
        .def("keys", [](const SpecNodes& self) { return self.spec.node_names(); }, "The names, the preset's sets first.");

    nb::class_<EncodingSpec>(
        module, "EncodingSpec",
        "A relation definition of the flat encoder: what an encoding's relations are made of, declared once and bound "
        "to a table when an encoder is built (FlatRelationEncoder(table, spec=spec)). Its sources are the facts of the "
        "encoded state and of the one before it (spec.state, spec.previous), the literals of the goal and of the "
        "subgoal levels (spec.goal, spec.subgoal), the applicable actions and the states they lead to (spec.actions), "
        "inputs passed beside the states (spec.input: state words, rows with columns, a search tree) and views over "
        "them (conjunctions of masks, pairs of rows). spec.entities(name, each) declares a node set, one entity per "
        "item of its sources; spec.relation(name, each, slots) a relation with a tuple per item of `each`, whose slots "
        "are objects of the item and its nodes in any sets, in any order, also nodes that reference columns name; "
        "spec.targets lists the nodes of a set, or some of them, as targets.\n\n"
        "EncodingSpec() starts from an empty catalog; EncodingSpec.preset(**options) is the catalog of the "
        "keyword options (an unchanged preset gives that schema, with its ids and fingerprint), and declarations "
        "extend it. Every declaration is checked when it is made; the checks against a domain run when the definition "
        "is bound. Binding freezes it: the definition is then immutable, and its fingerprint covers every logical "
        "choice and no physical one. A definition pickles as its canonical form; to_dict and from_dict give a plain "
        "dict that json writes and reads back unchanged.")
        .def(
            "__init__", [](EncodingSpec* self, const std::string& nullary)
            { new (self) EncodingSpec(nullary_policy(nullary)); }, nb::kw_only(), "nullary"_a = "auxiliary",
            "An empty definition. `nullary` is what the objects of a literal or action without arguments are: the "
            "auxiliary entity ('auxiliary'), nothing ('arity0'), or no relation ('omit').")
        .def_static(
            "preset",
            [](nb::kwargs options)
            {
                return nb::cast<EncodingSpec>(
                    nb::module_::import_("mymyr._core._encoding").attr("_spec_preset")(**options));
            },
            "The definition of the catalog that the keyword options give (the options of EncodingSchema without a "
            "table, at their defaults when left out). The physical options (layout, index_dtype, numeric_dtype, "
            "emit_counts, entity_arrays, statics, outputs, constant_labels) are the encoder's and must keep their "
            "defaults here. With a horizon_mode it is a definition over the rows of a tree, the input `tree`: "
            "`encode(inputs={'tree': view})` gives the graphs of the horizon encoder with these options, whose node sets "
            "are nodes['tree'] (the states), nodes['goal'] and nodes['subgoal']; it takes neither predicate virtual nodes nor "
            "subgoal levels with repeated_literals other than 'every'. Raises ValueError otherwise.")
        .def_static(
            "from_dict", [](const RecordDict& record) { return EncodingSpec::from_canonical(canonical_text(record)); },
            "record"_a,
            "The frozen definition that `record` (to_dict, also after a JSON round trip) describes. Raises ValueError "
            "for a malformed record, another format and a definition the builder refuses.")
        .def_prop_ro("input", [](const EncodingSpec& self) { return SpecInputs{self}; },
                     "The input declarations: state_words, rows, tree, and inputs by name (`input[name]`).")
        .def_prop_ro("state", &EncodingSpec::state, "The encoded state: facts(predicate, arity=...), facts(family).")
        .def_prop_ro("previous", &EncodingSpec::previous,
                     "The state before the encoded one: every call of the encoder then passes `previous`, at the first "
                     "state of an episode the states themselves.")
        .def_prop_ro("goal", &EncodingSpec::goal, "The literals of the goal.")
        .def("subgoal", &EncodingSpec::subgoal, "level"_a,
             "The literals of subgoal level `level` (1 to 3), at most the preset's max_goal_level.")
        .def_prop_ro("actions", &EncodingSpec::actions,
                     "The applicable actions: actions.of(family), and the states they lead to, actions.after.")
        .def_prop_ro("nodes", [](const EncodingSpec& self) { return SpecNodes{self}; },
                     "The node sets by name: those of the preset (`nodes[\"goal\"]`) and the declared ones.")
        .def(
            "entities",
            [](EncodingSpec& self, std::string_view name,
               const Arg<std::variant<SpecHandle, encoding::LiteralSource, nb::list, nb::dict>>& each,
               const std::optional<nb::dict>& fields)
            {
                std::vector<encoding::NodeSource> sources;
                if (nb::isinstance<nb::dict>(each))
                    for (auto [role, source] : nb::cast<nb::dict>(each))
                    {
                        if (!nb::isinstance<nb::str>(role))
                            throw nb::type_error("mymyr: encoding: the roles of a node set are str");
                        add_sources(sources, nb::cast<std::string>(role), source);
                    }
                else
                    add_sources(sources, "", each);
                std::vector<std::pair<std::string, encoding::Field>> exported;
                if (fields)
                    for (auto [key, value] : *fields)
                        exported.emplace_back(nb::cast<std::string>(key), nb::cast<encoding::Field>(value));
                return self.entities(name, sources, exported);
            },
            "name"_a, "each"_a, nb::kw_only(), "fields"_a.none() = nb::none(),
            "Declares the node set `name` with one entity per item of `each`: Facts, a LiteralSource, "
            "BindingItems or Rows, a list of them, or a dict of an entity role to one of these "
            "(without it the role is the set's name). An item has one node: the sources of all sets are disjoint. The "
            "nodes are ordered by the names of what they are about, then by row and objects. `entity_ref` is the row, "
            "or the literal key (goal_mask_atoms) of a literal or atom, or the canonical successor index of an action. "
            "A set over the rows of one input exports the fields `fields` ({exported name: field}). A batch gets "
            "`<name>_offsets`, `<name>_entity` and `<name>_<field>`.")
        .def(
            "targets",
            [](EncodingSpec& self, std::string_view group,
               const Arg<std::variant<encoding::NodeSet, encoding::NodeRef>>& nodes)
            {
                if (nb::isinstance<encoding::NodeSet>(nodes))
                    self.targets(group, nb::cast<const encoding::NodeSet&>(nodes));
                else if (nb::isinstance<encoding::NodeRef>(nodes))
                    self.targets(group, nb::cast<const encoding::NodeRef&>(nodes));
                else
                    throw nb::type_error("mymyr: encoding: the targets of a group are a NodeSet or the nodes set[items]");
            },
            "group"_a, "nodes"_a,
            "Lists every node of a set, or those of some items (`goal[todo]`), as targets of the group `group`. A node "
            "is listed once. The targets of a graph are in the order of its entities, after those of a preset.")
        .def(
            "relation",
            [](EncodingSpec& self,
               const nb::typed<nb::object, std::variant<std::string, encoding::NameTemplate>>& name,
               const SpecHandle& each,
               const nb::typed<nb::object, std::variant<encoding::Slots, std::vector<encoding::Slots>>>& slots)
            { return self.relation(name_template(name), each, slots_of(slots)); },
            "name"_a, "each"_a, "slots"_a,
            "Declares the relation `name` with one tuple per item of `each` (Facts, BindingItems, Rows or "
            "Ends) and the slots `slots` (Slots or a sequence of Slots: the objects of each's items "
            "and the nodes that the items have in any number of node sets, in any order: "
            "`fact[both] + goal[both] + both.objects`). Over a family's view `name` is a NameTemplate with a token of "
            "the family: one relation per member, named by the template.")
        .def(
            "relation", [](const EncodingSpec& self, std::string_view name) { return self.relation(name); }, "name"_a,
            "The relation `name` of the definition. Raises ValueError for an unknown name.")
        .def(
            "each_domain_predicate",
            [](EncodingSpec& self, bool static_predicates, bool fluent, bool derived, bool equality, bool compiled,
               bool types)
            {
                return self.each_domain_predicate(
                    encoding::PredicateFilter{static_predicates, fluent, derived, equality, compiled, types});
            },
            nb::kw_only(), "static"_a = true, "fluent"_a = true, "derived"_a = true, "equality"_a = false,
            "compiled"_a = true, "types"_a = false,
            "Every domain predicate of the kinds `static`, `fluent` and `derived`, in declaration order: with "
            "`equality` the equality predicate, with `compiled` the derived predicates that normalization introduces, "
            "with `types` the predicates of the top types object and number.")
        .def("each_normalized_action_family", &EncodingSpec::each_normalized_action_family,
             "Every normalized action family of the domain: the action schemas of one name and arity.")
        .def(
            "handle",
            [](const EncodingSpec& self, const std::string& kind, std::string_view key)
            { return typed_handle(self.handle(handle_kind(kind), key)); },
            "kind"_a, "key"_a,
            "The handle of kind `kind` ('input', 'field', 'view', 'collection', 'relation', 'family') with key `key`, "
            "as its class. Raises ValueError for a key the definition does not have.")
        .def("freeze", &EncodingSpec::freeze, "Seals the definition (declaring afterwards raises ValueError).")
        .def_prop_ro("frozen", &EncodingSpec::frozen)
        .def_prop_ro("fingerprint", &EncodingSpec::fingerprint,
                     "The 64-bit hash of the canonical form (freezes the definition).")
        .def_prop_ro(
            "canonical", [](const EncodingSpec& self) { return self.program()->canonical; },
            "The canonical form: compact JSON with sorted keys (freezes the definition).")
        .def_prop_ro(
            "is_preset", [](const EncodingSpec& self) { return self.program()->is_preset(); },
            "Whether the definition is a preset without declarations: binding it gives the preset's built-in schema "
            "(freezes the definition).")
        .def(
            "to_dict",
            [](const EncodingSpec& self)
            { return nb::cast<RecordDict>(nb::module_::import_("json").attr("loads")(self.program()->canonical)); },
            "The canonical form as a dict (freezes the definition).")
        .def(
            "__eq__",
            [](const EncodingSpec& self, nb::handle other)
            { return nb::isinstance<EncodingSpec>(other) && self == nb::cast<const EncodingSpec&>(other); },
            "other"_a,
            "Whether both are equal definitions: the same definition, or two frozen ones with the same canonical form "
            "(and fingerprint), such as a definition and its copy restored by pickle or from_dict. A definition that "
            "is not frozen equals only itself; comparing freezes nothing.")
        .def(
            "__hash__", [](const EncodingSpec& self) { return std::hash<u64>{}(self.fingerprint()); },
            "The hash of the fingerprint (freezes the definition, so that its hash and equality stay fixed).")
        .def(
            "__reduce__",
            [](const EncodingSpec& self)
            {
                return nb::make_tuple(nb::module_::import_("mymyr._pickle").attr("_restore_encoding_spec"),
                                      nb::make_tuple(self.program()->canonical));
            },
            "A definition pickles as its canonical form (freezing it).")
        .def("__repr__", [](const EncodingSpec& self)
             {
                 if (!self.frozen())
                     return std::string("<EncodingSpec, open>");
                 char hex[17];
                 std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(self.fingerprint()));
                 return "<EncodingSpec " + std::string(hex) + ">";
             });
    module.def(
        "_spec_from_canonical", [](const std::string& canonical) { return EncodingSpec::from_canonical(canonical); },
        "canonical"_a);
    module.def(
        "event_relations",
        [](EncodingSpec& spec, const encoding::NodeSet& step, const encoding::LiteralSource& observed,
           const std::optional<encoding::Bindings>& taken, const encoding::EventNames& names, bool targets,
           const std::optional<nb::dict>& predicates, const std::optional<std::string>& event)
        {
            encoding::PredicateFilter filter;
            if (predicates)
                for (auto [key, value] : *predicates)
                {
                    const std::string k = nb::cast<std::string>(key);
                    bool* field = k == "static"     ? &filter.static_predicates
                                  : k == "fluent"   ? &filter.fluent
                                  : k == "derived"  ? &filter.derived
                                  : k == "equality" ? &filter.equality
                                  : k == "compiled" ? &filter.compiled
                                  : k == "types"    ? &filter.types
                                                    : nullptr;
                    if (!field)
                        throw nb::value_error(("mymyr: encoding: a predicate filter has the keys static, fluent, "
                                               "derived, equality, compiled and types, not '" + k + "'")
                                                  .c_str());
                    *field = nb::cast<bool>(value);
                }
            return encoding::event_relations(spec, step, observed, taken, names, targets, filter,
                                             event.value_or(std::string()));
        },
        "spec"_a, "step"_a, "observed"_a, "taken"_a.none() = nb::none(), nb::kw_only(), "names"_a, "targets"_a = false,
        "predicates"_a.none() = nb::none(), "event"_a.none() = nb::none(),
        "Declares the relations of an event log in `spec`: for every predicate that passes `predicates` (a dict with "
        "the keywords of EncodingSpec.each_domain_predicate) and each sign the literals `observed` holds at a retained "
        "item, `(step, objects of the literal...)`; with `taken` for every normalized action family the action of an "
        "item, `(step, objects of the action...)`. `step` is the node set over the items. With `targets` each tuple "
        "starts with a target of `names.group`; with `event` the literals and actions are the items of a node set of "
        "that name (EventRelations.nodes) instead, whose node comes in front. Returns the EventRelations.");
}
}
