#include "encoding_spec.hpp"

#include "mymyr/encoding/explain.hpp"
#include "mymyr/encoding/signature.hpp"
#include "mymyr/encoding/spec.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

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
/// The encoded state: spec.state.
struct SpecState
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

encoding::FieldType field_type(const std::string& dtype)
{
    if (dtype == "int32")
        return encoding::FieldType::I32;
    throw nb::value_error(("mymyr: encoding: a sequence field's dtype is 'int32', not '" + dtype + "'").c_str());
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
        case encoding::InputKind::ObjectRows: return as(spec.typed<encoding::ObjectRows>(handle));
        case encoding::InputKind::Sequence: return as(spec.typed<encoding::Sequence>(handle));
        }
        break;
    case encoding::HandleKind::Field: return as(spec.typed<encoding::Field>(handle));
    case encoding::HandleKind::View:
        return *handle.op() == encoding::SpecOp::Pairs ? as(spec.typed<encoding::Pairs>(handle))
                                                       : as(spec.typed<encoding::Facts>(handle));
    case encoding::HandleKind::Collection: return as(spec.typed<encoding::Collection>(handle));
    case encoding::HandleKind::Relation: return as(spec.typed<encoding::RelationHandle>(handle));
    }
    return nb::typed<nb::object, encoding::SpecHandle>(nb::cast(handle));
}

encoding::HandleKind handle_kind(const std::string& kind)
{
    for (encoding::HandleKind k : {encoding::HandleKind::Input, encoding::HandleKind::Field, encoding::HandleKind::View,
                                   encoding::HandleKind::Collection, encoding::HandleKind::Relation})
        if (encoding::to_string(k) == kind)
            return k;
    throw nb::value_error(("mymyr: encoding: a handle's kind is 'input', 'field', 'view', 'collection' or 'relation', "
                           "not '" + kind + "'")
                              .c_str());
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
        return Out(nb::none());
    return Out(nb::cast(EncodingSpec::from_legacy(encoding::logical_options(schema.options()))));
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
        "A declaration of an EncodingSpec: an input, a field, a view (facts, a mask difference or intersection, pairs "
        "of a sequence), a collection or a relation. Handles are immutable and belong to one definition; using one "
        "with another definition raises ValueError. Equal handles are the same declaration of the same definition.")
        .def_prop_ro("kind", [](const SpecHandle& h) { return std::string(encoding::to_string(h.kind())); },
                     "'input', 'field', 'view', 'collection' or 'relation'.")
        .def_prop_ro("key", &SpecHandle::key,
                     "The symbolic key: the name of an input, collection or relation, `<input>.<field>` of a field, an "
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
        "The facts of a predicate: in the encoded state (spec.state.facts), in state words (StateWords.facts), or the "
        "difference `a - b` (the facts of a that b does not have) or intersection `a & b` of two such masks over the "
        "same predicate.")
        .def_prop_ro("predicate", &encoding::Facts::predicate)
        .def_prop_ro("arity", &encoding::Facts::arity)
        .def_prop_ro("objects", &encoding::Facts::objects, "The predicate's arguments of each fact, one slot each.")
        .def("__sub__", [](const encoding::Facts& a, const encoding::Facts& b) { return a - b; }, "other"_a)
        .def("__and__", [](const encoding::Facts& a, const encoding::Facts& b) { return a & b; }, "other"_a);

    nb::class_<encoding::StateWords, SpecHandle>(
        module, "StateWords",
        "An input of state words, uint64 [G, W]: fluent words numbered by the row's task, like the states.")
        .def("facts", &encoding::StateWords::facts, "predicate"_a, "arity"_a,
             "The facts of the fluent predicate `predicate` in these words.");

    nb::class_<encoding::ObjectRows, SpecHandle>(
        module, "ObjectRows",
        "An input of bounded object rows: count int32 [G] and objects int32 [G, K, arity] (instance-local object ids); "
        "a relation over it has a tuple for each of the first count[g] rows, in input order.")
        .def_prop_ro("arity", &encoding::ObjectRows::arity)
        .def_prop_ro("objects", &encoding::ObjectRows::objects, "The objects of each row, one slot per column.");

    nb::class_<encoding::Field, SpecHandle>(module, "SequenceField", "An int32 field of a sequence's items: [G, H].");

    nb::class_<encoding::PositionRef, SpecHandle>(
        module, "PositionRef",
        "Which item of a source a collection entity refers to: a sequence's item, or a side of a pair.")
        .def_prop_ro("position", [](const encoding::PositionRef& p) { return std::string(encoding::to_string(p.position())); });

    nb::class_<encoding::Pairs, SpecHandle>(
        module, "Pairs",
        "The pairs (j + left, j + right) of a sequence's retained positions, for increasing j: max(used - max(left, "
        "right), 0) of them for `used` retained items.")
        .def_prop_ro("left", &encoding::Pairs::left)
        .def_prop_ro("right", &encoding::Pairs::right);

    nb::class_<encoding::EntityRefOf, SpecHandle>(
        module, "EntityRef", "How a collection's entities reference their items (SequenceInput.source_index).")
        .def_prop_ro("ref", [](const encoding::EntityRefOf&) { return std::string("source_index"); });

    nb::class_<encoding::Sequence, SpecHandle>(
        module, "SequenceInput",
        "An input sequence: count int32 [G] and one array [G, H] per field; the newest keep_last items of a row are "
        "retained, oldest first.")
        .def_prop_ro("keep_last", &encoding::Sequence::keep_last)
        .def(
            "field", [](const encoding::Sequence& s, std::string_view name, const std::string& dtype)
            { return s.field(name, field_type(dtype)); },
            "name"_a, "dtype"_a = "int32",
            "Declares the field `name` of the items (or returns it when it is declared with the same dtype).")
        .def("pairs", &encoding::Sequence::pairs, "left"_a, "right"_a,
             "The pairs (j + left, j + right) of the retained positions (two different offsets below keep_last).")
        .def_prop_ro("item", &encoding::Sequence::item, "The retained item, for a relation over the items.")
        .def_prop_ro("source_index", &encoding::Sequence::source_index,
                     "The item's index in the input: the entity_ref of a collection's entity.");

    nb::class_<encoding::Collection, SpecHandle>(
        module, "Collection",
        "Entities, one per retained item of a sequence, with exported fields. `collection[position]` is the slot of "
        "the entity that `position` (SequenceInput.item, Pairs.left, Pairs.right) refers to.")
        .def("__getitem__", &encoding::Collection::operator[], "position"_a);

    nb::class_<encoding::RelationHandle, SpecHandle>(
        module, "RelationHandle",
        "A relation of a definition. A schema of the definition maps it to its relation id (schema.relation_id).");

    nb::class_<SpecInputs>(module, "SpecInputs",
                           "The inputs of a definition (EncodingSpec.input). An input's name is an identifier, unique "
                           "among the inputs, other than 'state' and the names of the core operands of an encode call "
                           "(states, task_ids, derived and the goal, subgoal, history and action arrays of "
                           "schema.signature).")
        .def(
            "state_words", [](SpecInputs& self, std::string_view name, bool optional)
            { return self.spec.state_words(name, optional); },
            "name"_a, nb::kw_only(), "optional"_a = false,
            "Declares state words aligned with the row's task: uint64 [G, W] over its fluent slots.")
        .def(
            "object_rows", [](SpecInputs& self, std::string_view name, u32 arity, bool optional)
            { return self.spec.object_rows(name, arity, optional); },
            "name"_a, nb::kw_only(), "arity"_a, "optional"_a = false,
            "Declares bounded object rows: count int32 [G] and objects int32 [G, K, arity].")
        .def(
            "sequence", [](SpecInputs& self, std::string_view name, u32 keep_last, bool optional)
            { return self.spec.sequence(name, keep_last, optional); },
            "name"_a, nb::kw_only(), "keep_last"_a, "optional"_a = false,
            "Declares a sequence of steps whose newest keep_last items are retained: count int32 [G] and its fields.")
        .def(
            "__getitem__",
            [](const SpecInputs& self, std::string_view name)
            {
                return nb::typed<nb::object, std::variant<encoding::StateWords, encoding::ObjectRows, encoding::Sequence>>(
                    typed_handle(self.spec.input(name)));
            },
            "name"_a, "The input named `name`. Raises ValueError for an unknown name.");

    nb::class_<SpecState>(module, "SpecState", "The encoded state of a definition (EncodingSpec.state).")
        .def(
            "facts",
            [](SpecState& self, std::string_view predicate, u32 arity, const std::optional<std::string>& kind)
            { return self.spec.facts(predicate, arity, predicate_kind(kind)); },
            "predicate"_a, nb::kw_only(), "arity"_a, "kind"_a.none() = nb::none(),
            "The facts of `predicate` of arity `arity` in the row's state (static facts: the instance's rows). `kind` "
            "('fluent', 'derived', 'static'), if given, must be the predicate's kind in the domain.");

    nb::class_<EncodingSpec>(
        module, "EncodingSpec",
        "A relation definition of the flat encoder: what an encoding's relations are made of, declared once and bound "
        "to a table when an encoder is built (FlatRelationEncoder(table, spec=spec)). Its sources are the facts of the "
        "encoded state (spec.state), inputs passed beside the states (spec.input: state words, bounded object rows, "
        "sequences of steps) and views over them (mask differences and intersections, the pairs of a sequence). "
        "spec.relation(name, each=, slots=) declares a relation with a tuple per item of `each`; spec.entities "
        "declares a collection of entities, one per retained item of a sequence.\n\n"
        "EncodingSpec() starts from an empty catalog; EncodingSpec.from_legacy(**options) is the catalog of the "
        "keyword options (an unchanged preset gives that schema, with its ids and fingerprint), and declarations "
        "extend it. Every declaration is checked when it is made; the checks against a domain run when the definition "
        "is bound. Binding freezes it: the definition is then immutable, and its fingerprint covers every logical "
        "choice and no physical one. A definition pickles as its canonical form; to_dict and from_dict give a plain "
        "dict that json writes and reads back unchanged.")
        .def(nb::init<>())
        .def_static(
            "from_legacy",
            [](nb::kwargs options)
            {
                return nb::cast<EncodingSpec>(
                    nb::module_::import_("mymyr._core._encoding").attr("_spec_from_legacy")(**options));
            },
            "The definition of the catalog that the keyword options give (the options of EncodingSchema without a "
            "table, at their defaults when left out). The physical options (layout, index_dtype, numeric_dtype, "
            "emit_counts, entity_arrays, statics, outputs, constant_labels) are the encoder's and must keep their "
            "defaults here; horizons have no definition. Raises ValueError otherwise.")
        .def_static(
            "from_dict", [](const RecordDict& record) { return EncodingSpec::from_canonical(canonical_text(record)); },
            "record"_a,
            "The frozen definition that `record` (to_dict, also after a JSON round trip) describes. Raises ValueError "
            "for a malformed record, another format and a definition the builder refuses.")
        .def_prop_ro("input", [](const EncodingSpec& self) { return SpecInputs{self}; },
                     "The input declarations: state_words, object_rows, sequence, and inputs by name (`input[name]`).")
        .def_prop_ro("state", [](const EncodingSpec& self) { return SpecState{self}; },
                     "The encoded state: facts(predicate, arity=...).")
        .def(
            "entities",
            [](EncodingSpec& self, std::string_view name, const encoding::Sequence& each,
               const encoding::EntityRefOf& ref, const std::optional<nb::dict>& fields)
            {
                std::vector<std::pair<std::string, encoding::Field>> exported;
                if (fields)
                    for (auto [key, value] : *fields)
                        exported.emplace_back(nb::cast<std::string>(key), nb::cast<encoding::Field>(value));
                return self.entities(name, each, ref, exported);
            },
            "name"_a, nb::kw_only(), "each"_a, "ref"_a, "fields"_a.none() = nb::none(),
            "Declares the collection `name`: one entity per retained item of the sequence `each`, oldest first, with "
            "entity_ref `ref` (each.source_index) and the exported fields `fields` ({exported name: field of each}). "
            "A batch gets `<name>_offsets`, `<name>_entity` and `<name>_<field>`.")
        .def(
            "relation",
            [](EncodingSpec& self, std::string_view name, const SpecHandle& each,
               const nb::typed<nb::object, std::variant<encoding::Slots, std::vector<encoding::Slots>>>& slots)
            { return self.relation(name, each, slots_of(slots)); },
            "name"_a, nb::kw_only(), "each"_a, "slots"_a,
            "Declares the relation `name` with one tuple per item of `each` (Facts, ObjectRows, SequenceInput or Pairs) and "
            "the slots `slots` (Slots or a sequence of Slots, made of the objects of each's items and the entities its "
            "positions refer to).")
        .def(
            "relation", [](const EncodingSpec& self, std::string_view name) { return self.relation(name); }, "name"_a,
            "The relation `name` of the definition. Raises ValueError for an unknown name.")
        .def(
            "collection", [](const EncodingSpec& self, std::string_view name) { return self.collection(name); },
            "name"_a, "The collection `name` of the definition. Raises ValueError for an unknown name.")
        .def(
            "handle",
            [](const EncodingSpec& self, const std::string& kind, std::string_view key)
            { return typed_handle(self.handle(handle_kind(kind), key)); },
            "kind"_a, "key"_a,
            "The handle of kind `kind` ('input', 'field', 'view', 'collection', 'relation') with key `key`, as its "
            "class. Raises ValueError for a key the definition does not have.")
        .def("freeze", &EncodingSpec::freeze, "Seals the definition (declaring afterwards raises ValueError).")
        .def_prop_ro("frozen", &EncodingSpec::frozen)
        .def_prop_ro("fingerprint", &EncodingSpec::fingerprint,
                     "The 64-bit hash of the canonical form (freezes the definition).")
        .def_prop_ro(
            "canonical", [](const EncodingSpec& self) { return self.program()->canonical; },
            "The canonical form: compact JSON with sorted keys (freezes the definition).")
        .def_prop_ro(
            "is_preset", [](const EncodingSpec& self) { return self.program()->legacy(); },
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
            "other"_a, "Whether both are the same definition (equal definitions have equal fingerprints).")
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
    // a definition is mutable until it is frozen, and equal definitions are different objects: it is no dict key
    nb::type<EncodingSpec>().attr("__hash__") = nb::none();
    module.def(
        "_spec_from_canonical", [](const std::string& canonical) { return EncodingSpec::from_canonical(canonical); },
        "canonical"_a);
}
}
