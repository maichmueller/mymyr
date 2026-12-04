#pragma once
// The relation definitions of the flat encoder in Python (encoding_spec_bindings.cpp): EncodingSpec, its handles and
// slots in mymyr._core._encoding, and the dictionaries that describe a schema's call signature and an encoder's plan.

#include "typing.hpp"

#include "mymyr/encoding/context.hpp"
#include "mymyr/encoding/schema.hpp"

#include <nanobind/nanobind.h>

#include <optional>
#include <string>

namespace mymyr::python
{
namespace nb = nanobind;

namespace ann
{
/// mymyr.encoding.Explanation (encoder.explain()).
struct EncodingExplanation
{
};
/// The encoder of a framework call: a flat relation, horizon, transition or effects encoder.
struct EncodingCallEncoder
{
};
/// An input or collection of a definition: its handle or name.
struct EncodingDefinitionKey
{
};
}

/// A dict of plain values: the records of a definition and of a call signature.
using RecordDict = nb::typed<nb::dict, std::string, ann::Any>;

/// Defines EncodingSpec, its input and state namespaces, the handle classes and Slots in `module`.
void bind_encoding_spec(nb::module_& module);

/// Defines call_signature and HostCall (encoding_call_bindings.cpp) in `module`.
void bind_encoding_call(nb::module_& module);

/// The logical call signature of `schema` (encoding::logical_signature) as {"operands": [...], "results": [...],
/// "size_words": [...]}, one dict per array (name, dtype, extents, row_axis, optional); None for a horizon schema.
[[nodiscard]] nb::typed<nb::object, std::optional<RecordDict>> signature_dict(const encoding::EncodingSchema& schema);

/// The explanation of `context` (encoding::explain) as a dict of plain values.
[[nodiscard]] nb::dict explanation_dict(const encoding::EncodingContext& context);

/// The definition of `schema`: the one a custom schema binds (restored from its canonical form), the preset of the
/// options of a flat schema, None for a horizon schema.
[[nodiscard]] nb::typed<nb::object, std::optional<encoding::EncodingSpec>>
spec_of(const encoding::EncodingSchema& schema);
}

namespace nanobind::detail
{
template<>
struct type_caster<mymyr::python::ann::EncodingExplanation>
{
    static constexpr auto Name = const_name("mymyr._typing.Explanation");
};
template<>
struct type_caster<mymyr::python::ann::EncodingCallEncoder>
{
    static constexpr auto Name = const_name(
        "FlatRelationEncoder | FlatHorizonEncoder | FlatTransitionEncoder | FlatTransitionEffectsEncoder");
};
template<>
struct type_caster<mymyr::python::ann::EncodingDefinitionKey>
{
    static constexpr auto Name = const_name("StateWords | ObjectRows | SequenceInput | Collection | str");
};
}
