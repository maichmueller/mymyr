#include "arrays.hpp"
#include "device_hooks.hpp"
#include "encoding_batch.hpp"
#include "encoding_spec.hpp"
#include "py_expansion.hpp"
#include "py_datasets.hpp"
#include "py_pool.hpp"
#include "py_table.hpp"
#include "rl_imports.hpp"

#include "mymyr/core/threads.hpp"
#include "mymyr/encoding/capacity.hpp"
#include "mymyr/encoding/detail/node_bounds.hpp"
#include "mymyr/encoding/encoder.hpp"
#include "mymyr/encoding/collate.hpp"
#include "mymyr/encoding/hgraph.hpp"
#include "mymyr/encoding/horizon_graphs.hpp"
#include "mymyr/encoding/literals.hpp"
#include "mymyr/encoding/schema.hpp"
#include "mymyr/encoding/stream.hpp"
#include "mymyr/encoding/validate.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

namespace mymyr::python::ann
{
struct EncodingLayout
{
};
struct EncodingIndexDtype
{
};
struct EncodingNumericDtype
{
};
struct EncodingHorizonMode
{
};
struct EncodingRootPolicy
{
};
struct EncodingNodes
{
};
struct EncodingGoalNodeIn
{
};
struct EncodingUnsatisfiedAt
{
};
struct EncodingGoals
{
};
struct EncodingActions
{
};
struct EncodingSubgoals
{
};
struct EncodingHistory
{
};
struct EncodingGraphDescription
{
};
struct EncodingHorizonView
{
};
struct EncodingStateIds
{
};
struct EncodingHorizonModeRequired
{
};
struct EncodingBatch
{
};
struct EncodingActionRows
{
};
struct EncodingArrays
{
};
struct EncodingDeviceStream
{
};
struct EncodingEntityArrays
{
};
struct HGraphEdgeType
{
};
struct EncodingStatics
{
};
struct EncodingRepeatedLiterals
{
};
struct EncodingNullary
{
};
struct EncodingIncludeDerived
{
};
struct EncodingLiteralSource
{
};
struct EncodingBoundsSource
{
};
struct EncodingTableSource
{
};
struct EncodingRelationKey
{
};
struct EncodingCollectionKey
{
};
struct EncodingInputKey
{
};
struct EncodingInputShape
{
};
struct EncodingCapacity
{
};
struct EncodingRelationView
{
};
struct EncodingNodeSetView
{
};
}

namespace nanobind::detail
{
template<>
struct type_caster<mymyr::python::ann::EncodingLayout>
{
    static constexpr auto Name = const_name("typing.Literal['graph', 'relation']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingIndexDtype>
{
    static constexpr auto Name = const_name("typing.Literal['int32', 'int64']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingNumericDtype>
{
    static constexpr auto Name = const_name("typing.Literal['float32', 'float64']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingEntityArrays>
{
    static constexpr auto Name = const_name("typing.Literal['auto', 'always']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingRepeatedLiterals>
{
    static constexpr auto Name = const_name("typing.Literal['every', 'lowest', 'highest']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingNullary>
{
    static constexpr auto Name = const_name("typing.Literal['auxiliary', 'arity0', 'omit']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingIncludeDerived>
{
    static constexpr auto Name = const_name("bool | typing.Literal['domain']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingStatics>
{
    static constexpr auto Name = const_name("typing.Literal['repeat', 'shared']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingHorizonMode>
{
    static constexpr auto Name = const_name("typing.Literal['full', 'delta', 'action'] | None");
};
template<>
struct type_caster<mymyr::python::ann::EncodingHorizonModeRequired>
{
    static constexpr auto Name = const_name("typing.Literal['full', 'delta', 'action']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingGoals>
{
    static constexpr auto Name = const_name(
        "mymyr._typing.GoalMasks | tuple[mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack] | "
        "tuple[mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack, "
        "mymyr._typing.SupportsDLPack]");
};
template<>
struct type_caster<mymyr::python::ann::EncodingSubgoals>
{
    static constexpr auto Name = const_name(
        "mymyr._typing.LayerMasks | tuple[mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack] | "
        "tuple[mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack, "
        "mymyr._typing.SupportsDLPack]");
};
template<>
struct type_caster<mymyr::python::ann::EncodingHistory>
{
    static constexpr auto Name = const_name(
        "tuple[mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack] | "
        "tuple[mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack, "
        "mymyr._typing.SupportsDLPack | None] | tuple[mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack, "
        "mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack | None, mymyr._typing.SupportsDLPack, "
        "mymyr._typing.SupportsDLPack] | tuple[mymyr._typing.SupportsDLPack | None, mymyr._typing.SupportsDLPack | "
        "None, mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack | None, mymyr._typing.SupportsDLPack | None, "
        "mymyr._typing.SupportsDLPack | None, mymyr._typing.SupportsDLPack, mymyr._typing.SupportsDLPack]");
};
template<>
struct type_caster<mymyr::python::ann::EncodingGraphDescription>
{
    static constexpr auto Name = const_name("mymyr._typing.GraphDescription");
};
template<>
struct type_caster<mymyr::python::ann::EncodingHorizonView>
{
    static constexpr auto Name = const_name("mymyr._typing.SupportsHorizonView");
};
template<>
struct type_caster<mymyr::python::ann::EncodingStateIds>
{
    static constexpr auto Name = const_name("mymyr._typing.SupportsDLPack | collections.abc.Sequence[int]");
};
template<>
struct type_caster<mymyr::python::ann::EncodingBatch>
{
    static constexpr auto Name = const_name("FlatBatch | mymyr._typing.DeviceFlatBatch");
};
template<>
struct type_caster<mymyr::python::ann::EncodingActionRows>
{
    static constexpr auto Name = const_name("mymyr._typing.ActionRows");
};
template<>
struct type_caster<mymyr::python::ann::EncodingArrays>
{
    static constexpr auto Name = const_name("collections.abc.Mapping[str, typing.Any]");
};
template<>
struct type_caster<mymyr::python::ann::EncodingDeviceStream>
{
    static constexpr auto Name = const_name("mymyr._typing.DeviceFlatStream");
};
template<>
struct type_caster<mymyr::python::ann::EncodingActions>
{
    static constexpr auto Name = const_name("mymyr._core._rl.Expansion | mymyr._typing.DeviceActionRows | tuple[typing.Any, ...]");
};
template<>
struct type_caster<mymyr::python::ann::HGraphEdgeType>
{
    static constexpr auto Name = const_name("tuple[str, str, str]");
};
template<>
struct type_caster<mymyr::python::ann::EncodingLiteralSource>
{
    static constexpr auto Name =
        const_name("FlatRelationEncoder | FlatHorizonEncoder | FlatTransitionEncoder | FlatTransitionEffectsEncoder | "
                   "mymyr._core._rl.TaskTable | mymyr._core.Task | mymyr._core.TaskHandle");
};
template<>
struct type_caster<mymyr::python::ann::EncodingBoundsSource>
{
    static constexpr auto Name = const_name(
        "mymyr._core._rl.TaskTable | mymyr._core._rl.TaskSuite | mymyr._core.Task | mymyr._core.TaskHandle");
};
template<>
struct type_caster<mymyr::python::ann::EncodingTableSource>
{
    static constexpr auto Name = const_name("mymyr._core._rl.TaskTable | mymyr._core.Task | mymyr._core.TaskHandle");
};
template<>
struct type_caster<mymyr::python::ann::EncodingRelationKey>
{
    static constexpr auto Name = const_name("RelationHandle | str");
};
template<>
struct type_caster<mymyr::python::ann::EncodingCollectionKey>
{
    static constexpr auto Name = const_name("NodeSet | str");
};
template<>
struct type_caster<mymyr::python::ann::EncodingInputKey>
{
    static constexpr auto Name = const_name("StateWords | Rows | str");
};
template<>
struct type_caster<mymyr::python::ann::EncodingInputShape>
{
    static constexpr auto Name = const_name("int | collections.abc.Sequence[int]");
};
template<>
struct type_caster<mymyr::python::ann::EncodingCapacity>
{
    static constexpr auto Name = const_name("int | dict[NodeSet | str, int]");
};
template<>
struct type_caster<mymyr::python::ann::EncodingRelationView>
{
    static constexpr auto Name = const_name("mymyr._typing.RelationView");
};
template<>
struct type_caster<mymyr::python::ann::EncodingNodeSetView>
{
    static constexpr auto Name = const_name("mymyr._typing.BatchNodeSetView");
};
template<>
struct type_caster<mymyr::python::ann::EncodingRootPolicy>
{
    static constexpr auto Name = const_name("typing.Literal['include', 'exclude', 'encode_only']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingNodes>
{
    static constexpr auto Name = const_name("collections.abc.Sequence[str] | None");
};
template<>
struct type_caster<mymyr::python::ann::EncodingGoalNodeIn>
{
    static constexpr auto Name = const_name("typing.Literal['every', 'plain']");
};
template<>
struct type_caster<mymyr::python::ann::EncodingUnsatisfiedAt>
{
    static constexpr auto Name = const_name("typing.Literal['root', 'states']");
};
}

namespace mymyr::python
{
using namespace nb::literals;

namespace
{
using ArrayOut = Arg<ann::Any>;
using ResultDict = nb::typed<nb::dict, std::string, ann::Any>;
using TextSequenceArg = Arg<std::vector<std::string>>;
using DerivedArg = Arg<ann::ArrayLike>;
using GoalsArg = Arg<ann::EncodingGoals>;
using ActionsArg = Arg<ann::EncodingActions>;
using SubgoalsArg = Arg<ann::EncodingSubgoals>;
using HistoryArg = Arg<ann::EncodingHistory>;

struct PyEncodingSchema
{
    std::shared_ptr<const encoding::EncodingSchema> schema;
};

struct PyFlatEncoder
{
    TableRef reference;
    nb::object pickle_source;
    nb::object spec;  // the EncodingSpec the encoder was built from, if any
    std::shared_ptr<const encoding::FlatEncoder> encoder;
    std::mutex pool_mutex;  // guards the idle pools
    struct IdlePools
    {
        std::vector<std::shared_ptr<ThreadPool>> pools;  // of `threads` members each
        u32 threads = 0;
        pid_t process = 0;
    } idle;
    static constexpr usize k_max_idle = 4;  // the idle pools kept (calls running at once beyond it build their own)

    PyFlatEncoder(TableRef reference_, std::shared_ptr<const encoding::FlatEncoder> encoder_)
        : reference(std::move(reference_)), encoder(std::move(encoder_))
    {
    }

    /// A pool of `threads` members (at least 1) for one call, handed back with release(): calls in sequence reuse one
    /// pool, and calls that run at once each get a pool of their own (a pool runs one job at a time). A one-member pool
    /// starts no thread and is made per call. Pools made by another process (before a fork) have no workers here and
    /// are dropped without being joined.
    std::shared_ptr<ThreadPool> acquire(u32 threads)
    {
        if (threads == 1)
            return std::make_shared<ThreadPool>(1);
        std::vector<std::shared_ptr<ThreadPool>> dropped;  // joined after the lock
        {
            std::lock_guard lock(pool_mutex);
            const pid_t process = getpid();
            if (idle.process != process)
            {
                for (auto& p : idle.pools)
                    new std::shared_ptr<ThreadPool>(std::move(p));  // intentionally leaked: its workers are gone
                idle = {{}, threads, process};
            }
            if (idle.threads != threads)
            {
                dropped = std::move(idle.pools);
                idle = {{}, threads, process};
            }
            if (!idle.pools.empty())
            {
                auto p = std::move(idle.pools.back());
                idle.pools.pop_back();
                return p;
            }
        }
        return std::make_shared<ThreadPool>(threads);
    }
    /// Returns a pool acquire() gave (kept for the next call unless the thread count changed or enough are idle).
    void release(std::shared_ptr<ThreadPool> p)
    {
        if (p->size() == 1)
            return;
        std::lock_guard lock(pool_mutex);
        if (idle.process == getpid() && idle.threads == p->size() && idle.pools.size() < k_max_idle)
            idle.pools.push_back(std::move(p));
        // else p joins its workers after the lock: a count change, or more concurrent calls than idle pools
    }
};

/// The Simple encoder: a FlatRelationEncoder whose batches hold the Simple graph and no relation arrays.
struct PySimpleEncoder : PyFlatEncoder
{
    using PyFlatEncoder::PyFlatEncoder;
};

/// The horizon encoder: the state of a FlatRelationEncoder (the two classes share it; the horizon encoder has no streams).
struct PyFlatHorizonEncoder : PyFlatEncoder
{
    using PyFlatEncoder::PyFlatEncoder;
};

/// The rooted horizon encoder: a horizon encoder with other defaults.
struct PyFlatRootedHorizonEncoder : PyFlatHorizonEncoder
{
    using PyFlatHorizonEncoder::PyFlatHorizonEncoder;
};

/// The encoders of the transitions of states (the horizon of depth one of each state).
struct PyFlatTransitionEncoder : PyFlatEncoder
{
    using PyFlatEncoder::PyFlatEncoder;
};
struct PyFlatTransitionEffectsEncoder : PyFlatEncoder
{
    using PyFlatEncoder::PyFlatEncoder;
};

struct PyFlatBatch
{
    std::shared_ptr<const rl::ArrayBundle> arrays;
    std::shared_ptr<const encoding::EncodingSchema> schema;
    Framework framework = Framework::Numpy;
    std::optional<encoding::FlatSizes> sizes;  // set by an encoding with capacities
    encoding::ExtraSizes extra;                // with sizes: the numeric count and the static block sizes
    nb::object action_rows{};                  // the mymyr.rl.ActionRows of encode(actions=True), or null
};

nb::typed<nb::dict, std::string, u64> batch_nbytes_by_array(const PyFlatBatch& batch)
{
    nb::dict out;
    for (const auto& array : batch.arrays->arrays())
        out[nb::str(array.name.view().data(), array.name.view().size())] = array.elements() * rl::dtype_bytes(array.dtype);
    return nb::typed<nb::dict, std::string, u64>(out);
}

u64 batch_nbytes(const PyFlatBatch& batch)
{
    u64 bytes = 0;
    for (const auto& array : batch.arrays->arrays())
        bytes += array.elements() * rl::dtype_bytes(array.dtype);
    return bytes;
}

// ------------------------------------------------------------------------------------------------ options

[[noreturn]] void option_error(const char* name, const std::string& allowed, nb::handle got)
{
    throw nb::value_error(("mymyr: encoding: " + std::string(name) + " must be one of " + allowed + ", got " +
                           nb::cast<std::string>(nb::repr(got)))
                              .c_str());
}

std::string text_of(nb::handle value, const char* name)
{
    if (!nb::isinstance<nb::str>(value))
        throw nb::type_error(("mymyr: encoding: " + std::string(name) + " must be a string, not " +
                              nb::cast<std::string>(nb::str(value.type().attr("__name__"))))
                                 .c_str());
    return nb::cast<std::string>(value);
}

/// The enumerator named by a string argument; `parse` maps text to an optional enumerator, `allowed` lists the texts.
template<class Parse>
auto choice(nb::handle value, const char* name, Parse parse, const std::string& allowed)
{
    const auto parsed = parse(text_of(value, name));
    if (!parsed)
        option_error(name, allowed, value);
    return *parsed;
}

/// Refuses a value that is no collection of options (a single string is none).
void check_collection(nb::handle value, const char* name)
{
    if (nb::isinstance<nb::str>(value) || !PyObject_HasAttrString(value.ptr(), "__iter__"))
        throw nb::type_error(("mymyr: encoding: " + std::string(name) + " must be a collection of strings").c_str());
}

/// The enumerators named by an iterable of strings.
template<class E, class Parse>
encoding::EnumSet<E> choice_set(nb::handle value, const char* name, Parse parse, const std::string& allowed)
{
    check_collection(value, name);
    encoding::EnumSet<E> out;
    for (nb::handle item : value)
        out.insert(choice(item, name, parse, allowed));
    return out;
}

/// The names of nodes= and targets=, in the order given.
std::vector<encoding::NodeName> node_names(nb::handle value, const char* name)
{
    check_collection(value, name);
    std::vector<std::string> texts;
    for (nb::handle item : value)
        texts.push_back(text_of(item, name));
    return encoding::parse_node_names(name, texts);
}

/// include_derived: True (every derived predicate), False (none) or "domain" (the declared ones).
encoding::DerivedRelations derived_relations(nb::handle value)
{
    if (PyBool_Check(value.ptr()))
        return value.ptr() == Py_True ? encoding::DerivedRelations::All : encoding::DerivedRelations::None;
    if (nb::isinstance<nb::str>(value) && std::string_view(nb::borrow<nb::str>(value).c_str()) == "domain")
        return encoding::DerivedRelations::Domain;
    throw nb::value_error(("mymyr: encoding: include_derived must be True, False or 'domain', not " +
                           nb::cast<std::string>(nb::repr(value)))
                              .c_str());
}

encoding::FlatOptions schema_options(nb::handle goal_derivations, nb::handle nodes, nb::handle targets,
                                     nb::handle goal_node_in, nb::handle max_goal_level, nb::handle repeated_literals,
                                     bool include_static, nb::handle include_derived, bool include_numeric,
                                     nb::handle nullary, bool equality, bool predicate_virtual_nodes,
                                     bool include_actions, nb::handle layout, nb::handle index_dtype,
                                     nb::handle numeric_dtype, bool emit_counts, nb::handle entity_arrays,
                                     nb::handle statics, nb::handle outputs, bool constant_labels,
                                     nb::handle horizon_mode, nb::handle root_policy, bool parent_relation,
                                     bool sibling_relation, bool cousin_relation, nb::handle unsatisfied_at,
                                     bool history, nb::handle history_max_steps, bool history_actions,
                                     bool history_order, bool horizon_optional)
{
    using namespace encoding;
    FlatOptions options;
    options.goal_derivations = choice_set<GoalDerivation>(
        goal_derivations, "goal_derivations", parse_goal_derivation,
        "'plain', 'satisfied', 'unsatisfied', 'added_satisfied', 'added_unsatisfied', 'kept_satisfied', "
        "'kept_unsatisfied'");
    if (!nodes.is_none())
        options.nodes = node_names(nodes, "nodes");
    options.targets = node_names(targets, "targets");
    options.goal_node_in = choice(goal_node_in, "goal_node_in", parse_goal_node_in, "'every', 'plain'");
    const i64 level = int_arg<i64>(max_goal_level, "max_goal_level");
    if (level < 0 || level > 3)
        throw nb::value_error(("mymyr: encoding: max_goal_level must be in [0, 3], got " + std::to_string(level)).c_str());
    options.max_goal_level = static_cast<u32>(level);
    options.repeated_literals = choice(repeated_literals, "repeated_literals", parse_repeated_literals,
                                       "'every', 'lowest', 'highest'");
    options.include_static = include_static;
    options.include_derived = derived_relations(include_derived);
    options.include_numeric = include_numeric;
    options.nullary = choice(nullary, "nullary", parse_nullary, "'auxiliary', 'arity0', 'omit'");
    options.equality = equality;
    options.predicate_virtual_nodes = predicate_virtual_nodes;
    options.include_actions = include_actions;
    options.layout = choice(layout, "layout", parse_layout, "'graph', 'relation'");
    options.index = choice(index_dtype, "index_dtype", parse_index_type, "'int32', 'int64'");
    options.numeric_dtype = choice(numeric_dtype, "numeric_dtype", parse_numeric_dtype, "'float32', 'float64'");
    options.emit_counts = emit_counts;
    options.entity_arrays = choice(entity_arrays, "entity_arrays", parse_entity_arrays, "'auto', 'always'");
    options.statics = choice(statics, "statics", parse_statics, "'repeat', 'shared'");
    options.outputs = choice_set<Output>(outputs, "outputs", parse_output, "'relations', 'simple'");
    options.constant_labels = constant_labels;
    if (!horizon_mode.is_none())
    {
        const std::string allowed = horizon_optional ? "'full', 'delta', 'action' or None" : "'full', 'delta', 'action'";
        options.horizon.mode = choice(horizon_mode, "horizon_mode", parse_horizon_mode, allowed);
        if (options.horizon.mode == HorizonMode::None)  // None is the spelling of no horizon
            option_error("horizon_mode", allowed, horizon_mode);
    }
    if (!root_policy.is_none())
        options.horizon.root =
            choice(root_policy, "root_policy", parse_root_policy, "'include', 'exclude', 'encode_only' or None");
    options.horizon.parent_relation = parent_relation;
    options.horizon.sibling_relation = sibling_relation;
    options.horizon.cousin_relation = cousin_relation;
    options.horizon.unsatisfied_at =
        choice(unsatisfied_at, "unsatisfied_at", parse_unsatisfied_at, "'root', 'states'");
    options.history = history;
    options.history_max_steps = opt_int_arg<u32>(history_max_steps, "history_max_steps", 1);
    options.history_actions = history_actions;
    options.history_order = history_order;
    return options;
}

template<class E>
nb::list texts_of(const std::vector<E>& values)
{
    nb::list out;
    for (E value : values)
        out.append(std::string(encoding::to_string(value)));
    return out;
}

nb::tuple node_texts(const std::vector<encoding::NodeName>& names)
{
    nb::list out;
    for (const encoding::NodeName& name : names)
        out.append(name.str());
    return nb::tuple(out);
}

nb::dict options_dict(const encoding::FlatOptions& o)
{
    nb::dict out;
    out["goal_derivations"] = nb::tuple(texts_of(o.goal_derivations.members()));
    out["nodes"] = o.nodes ? nb::object(node_texts(*o.nodes)) : nb::none();
    out["targets"] = node_texts(o.targets);
    out["goal_node_in"] = std::string(encoding::to_string(o.goal_node_in));
    out["max_goal_level"] = o.max_goal_level;
    out["repeated_literals"] = std::string(encoding::to_string(o.repeated_literals));
    out["include_static"] = o.include_static;
    switch (o.include_derived)
    {
    case encoding::DerivedRelations::All: out["include_derived"] = true; break;
    case encoding::DerivedRelations::None: out["include_derived"] = false; break;
    case encoding::DerivedRelations::Domain: out["include_derived"] = "domain"; break;
    }
    out["include_numeric"] = o.include_numeric;
    out["nullary"] = std::string(encoding::to_string(o.nullary));
    out["equality"] = o.equality;
    out["predicate_virtual_nodes"] = o.predicate_virtual_nodes;
    out["include_actions"] = o.include_actions;
    out["layout"] = std::string(encoding::to_string(o.layout));
    out["index_dtype"] = std::string(encoding::to_string(o.index));
    out["numeric_dtype"] = std::string(encoding::to_string(o.numeric_dtype));
    out["emit_counts"] = o.emit_counts;
    out["entity_arrays"] = std::string(encoding::to_string(o.entity_arrays));
    out["statics"] = std::string(encoding::to_string(o.statics));
    out["outputs"] = nb::tuple(texts_of(o.outputs.members()));
    out["constant_labels"] = o.constant_labels;
    const bool horizon = o.horizon.mode != encoding::HorizonMode::None;
    out["horizon_mode"] = horizon ? nb::object(nb::cast(std::string(encoding::to_string(o.horizon.mode)))) : nb::none();
    out["root_policy"] = horizon ? nb::object(nb::cast(std::string(encoding::to_string(o.horizon.root)))) : nb::none();
    out["parent_relation"] = o.horizon.parent_relation;
    out["sibling_relation"] = o.horizon.sibling_relation;
    out["cousin_relation"] = o.horizon.cousin_relation;
    out["unsatisfied_at"] = std::string(encoding::to_string(o.horizon.unsatisfied_at));
    out["history"] = o.history;
    out["history_max_steps"] = o.history_max_steps ? nb::object(nb::cast(*o.history_max_steps)) : nb::none();
    out["history_actions"] = o.history_actions;
    out["history_order"] = o.history_order;
    return out;
}

constexpr const char* k_option_doc =
    "goal_derivations: which literals the goal relations list. By default a goal literal that holds in the encoded "
    "state is a tuple of its 'satisfied' relation `[+]p[g][sat]` / `[-]p[g][sat]`, one that does not hold a tuple of "
    "its 'unsatisfied' relation `[+]p[g][unsat]` / `[-]p[g][unsat]`. 'plain' has one relation `[+]p[g]` / `[-]p[g]` "
    "with every goal literal, beside the others if they are listed too. 'added_satisfied' (`[sat+]`) and "
    "'added_unsatisfied' (`[sat-]`) list the goals that hold now and did not before and those that held and no longer "
    "do, 'kept_satisfied' (`[sat=]`) and 'kept_unsatisfied' (`[unsat=]`) those that hold, or do not, now as before: "
    "with one of these four names, here or in `nodes` or `targets`, a call gives the state before each row "
    "(`previous`). In a delta horizon the added parts list what a node changes against its root. nodes: "
    "what has an entity of its own, a collection of 'object', 'goal', 'subgoal', 'action' and 'history'; 'object' is "
    "required. A relation starts with the node of its item when every item of the relation has one, so "
    "`[+]at[g][sat]` is (goal, ball, room) with goal nodes and (ball, room) without. 'goal' gives every goal literal a "
    "node with the role of the part it is in, goal_satisfied or goal_unsatisfied (role goal if "
    "goal_derivations has 'plain'); 'goal_satisfied' and 'goal_unsatisfied' give a node to one part, and 'goal_plain' "
    "to every goal in one undivided group; 'subgoal' likewise for the subgoal levels. "
    "'goal_added_satisfied', 'goal_added_unsatisfied', 'goal_kept_satisfied' and 'goal_kept_unsatisfied' are the "
    "parts of these two against the previous state: a finer part takes its goals out of the coarser one named with "
    "it. "
    "None: the objects, the actions with include_actions, and what targets needs. targets: which nodes a batch lists "
    "as targets, a collection of the same names without 'object': 'goal' is every goal, in the groups its nodes have, "
    "'goal_satisfied' and the other parts one group each. goal_node_in: 'every' puts the node of a goal into each goal "
    "relation all of whose literals have nodes; 'plain' puts it into the plain relation alone (for undivided goals), "
    "and its entity_ref is then the position of its tuple. max_goal_level: subgoal levels beyond the goal (0 to 3): "
    "the relations `[sg]`, `[ssg]`, `[sssg]` of each level hold the literals of the `subgoals` layers of a row. "
    "repeated_literals: 'every' keeps a literal at every listing level, 'lowest' at its lowest, 'highest' at its "
    "highest (the goal is level 0); each cell contains unique tuples. history: "
    "the history relations `[+]p[hist]` / `[-]p[hist]` hold the literals of the `history` steps of a row; "
    "history_max_steps: only the newest this many steps of a row are encoded (None: all). history_actions: a step "
    "may also carry one action, held by the history relation `<a>[hist]` of its schema's action relation name `a` "
    "(`name`, or `name#arity` for a name with several arities): the step and the objects of the action's binding (a "
    "schema without parameters is encoded as nullary predicates are). history_order: the relation `_hist_next_` holds "
    "(step, next step) for each pair of consecutive encoded steps of a row. Both need history. "
    "include_static / include_derived: the state relations of the static (types included) / derived "
    "predicates (their goal, subgoal and history relations stay); include_derived='domain' removes every relation "
    "(state, goal, subgoal, history, horizon) of the helpers `@domain-<k>` that normalization introduces for "
    "quantified and disjunctive conditions and keeps all relations of the other predicates, the derived ones the "
    "domain declares included (relation_compiled tells the two kinds apart). include_numeric: one relation "
    "`[num]f` for each numeric function f of the domain that a state gives "
    "values to (a fluent function; total-cost is not one), with one tuple per ground term of f in the instance "
    "(over the term's objects; over the auxiliary entity for a nullary function, no argument with nullary='arity0') "
    "and its value in the batch's "
    "numeric_values (node_value with the Simple graph); False ignores the numeric part of the states. numeric_dtype: "
    "the dtype of numeric_values (a function term without a value is NaN). nullary: how the predicates without "
    "arguments are encoded: 'auxiliary' makes their atoms tuples over the graph's auxiliary entity (role auxiliary, "
    "present in a graph exactly when such a tuple is), 'arity0' gives their relations no argument slot (a state tuple "
    "is empty, a goal or history tuple holds only its leading slots; nullary numeric functions likewise, and no graph "
    "has an auxiliary entity), 'omit' leaves them out (a nullary numeric function keeps its tuple over the auxiliary "
    "entity). equality: relations of the equality predicate `=`. predicate_virtual_nodes: a predicate "
    "slot in the predicate relations' tuples: a graph gets a virtual entity (role predicate_virtual) for each "
    "predicate that has a tuple in it, numbered by ascending predicate name, and none for the others; its entity_ref "
    "is the id of the predicate's key relation (its plain state relation, else its first relation). include_actions: "
    "one relation per action schema; its tuples start with the action's node unless `nodes` leaves the actions out. "
    "layout, index_dtype: how the indices of a batch are stored; layout='relation' stores the tuples relation by "
    "relation across the graphs (cell (g, r) is segment r * G + g instead of g * R + r). emit_counts=False omits "
    "relation_counts (the tuples of a segment are the difference of two relation_offsets). entity_arrays='auto' omits "
    "entity_role and entity_ref when every entity is an object or the auxiliary entity (`nodes` holds the objects "
    "alone, no predicate_virtual_nodes, history or horizon_mode). statics='shared' leaves the static relations empty "
    "in the graphs and stores the static tuples of each instance once per batch (static_task_ids, static_offsets, "
    "static_arg_offsets, static_args, static_relations; the entity ids in static_args are graph-local); the device "
    "does not encode it, and horizon encoders and the Simple graph refuse it. outputs: what a batch stores, a "
    "collection of 'relations' (the relation_* arrays) and 'simple' (the Simple graph: node_offsets, node_label, "
    "edge_offsets, edge_index and edge_label; it needs entity_arrays='always', no predicate_virtual_nodes and "
    "statics='repeat', and without 'relations' the layout and emit_counts keep their defaults). constant_labels: with "
    "'simple', each constant of the domain has a node label of its own (otherwise an object has the label of its "
    "role); a task read from the text format does not record the constants and is refused. Raises ValueError for "
    "invalid combinations and for horizon encodings of a domain with numeric functions.";

constexpr const char* k_horizon_option_doc =
    " horizon_mode, root_policy, parent_relation, sibling_relation, cousin_relation: the horizon variants "
    "(root_policy defaults to 'include' and needs a horizon_mode for any other value; None for either of the two "
    "choices means no horizon and the default policy; see FlatHorizonEncoder).";

constexpr const char* k_unsatisfied_at_doc =
    " unsatisfied_at: with horizon_mode 'full', where the unsatisfied goal relations list the goal literals that do "
    "not hold: 'root' at the root alone, which shows the whole goal once (the satisfied relations show at every node "
    "which of it holds there; with root_policy 'exclude' the graph has the root's unsatisfied goals without a state), "
    "'states' at every node. A horizon always has its state nodes. `nodes` can add those of the goals and subgoals: one "
    "node per literal for the whole graph, in the tuples of every state that list it, behind the state; "
    "'goal_satisfied' and 'goal_unsatisfied' are then the goals that hold and do not hold at the root. `targets` can "
    "name them and 'state', the candidate states; without `targets` a horizon has the targets 'state'.";

/// Which options of the horizon a class that is built from a table takes, and their defaults: EncodingSchema takes
/// them all and none is required; FlatRelationEncoder takes none; FlatHorizonEncoder requires `horizon_mode`;
/// FlatRootedHorizonEncoder has a mode and defaults of its own; the transition encoders fix the mode; SimpleEncoder
/// takes none and fixes the outputs to the Simple graph.
enum class HorizonArgs
{
    Optional,
    Absent,
    Required,
    Rooted,
    Transition,
    TransitionEffects,
    Simple,
};

// the options other than the horizon's, in the order of the signatures
#define MYMYR_ENCODING_ARGS_BASE                                                                                      \
    TextSequenceArg goal_derivations, Arg<ann::EncodingNodes> nodes, TextSequenceArg targets,                         \
        Arg<ann::EncodingGoalNodeIn> goal_node_in, IntArg max_goal_level,                                             \
        Arg<ann::EncodingRepeatedLiterals> repeated_literals, bool include_static,                                    \
        Arg<ann::EncodingIncludeDerived> include_derived, bool include_numeric, Arg<ann::EncodingNullary> nullary,    \
        bool equality, bool predicate_virtual_nodes, bool include_actions, Arg<ann::EncodingLayout> layout,           \
        Arg<ann::EncodingIndexDtype> index_dtype, Arg<ann::EncodingNumericDtype> numeric_dtype, bool emit_counts,     \
        Arg<ann::EncodingEntityArrays> entity_arrays, Arg<ann::EncodingStatics> statics
#define MYMYR_ENCODING_ARGS MYMYR_ENCODING_ARGS_BASE, TextSequenceArg outputs, bool constant_labels
#define MYMYR_ENCODING_PASS_BASE                                                                                      \
    goal_derivations, nodes, targets, goal_node_in, max_goal_level, repeated_literals, include_static,                \
        include_derived, include_numeric, nullary, equality, predicate_virtual_nodes, include_actions, layout,        \
        index_dtype, numeric_dtype, emit_counts, entity_arrays, statics
#define MYMYR_ENCODING_PASS MYMYR_ENCODING_PASS_BASE, outputs, constant_labels
#define MYMYR_ENCODING_DEFAULTS_BASE                                                                                  \
    "goal_derivations"_a = nb::tuple(texts_of(encoding::k_default_goal_derivations.members())),                       \
    "nodes"_a = nb::none(), "targets"_a = nb::tuple(),                                                                \
    "goal_node_in"_a = std::string(encoding::to_string(encoding::GoalNodeIn::Every)), "max_goal_level"_a = 0,         \
    "repeated_literals"_a = std::string(encoding::to_string(encoding::k_default_repeated_literals)),                  \
    "include_static"_a = true, "include_derived"_a = true, "include_numeric"_a = true,                                \
    "nullary"_a = std::string(encoding::to_string(encoding::Nullary::Auxiliary)),                                     \
    "equality"_a = false, "predicate_virtual_nodes"_a = false, "include_actions"_a = true,                            \
    "layout"_a = "graph", "index_dtype"_a = "int32", "numeric_dtype"_a = "float32", "emit_counts"_a = true,           \
    "entity_arrays"_a = "always", "statics"_a = "repeat"
#define MYMYR_ENCODING_DEFAULTS                                                                                       \
    MYMYR_ENCODING_DEFAULTS_BASE, "outputs"_a = nb::make_tuple("relations"), "constant_labels"_a = false
#define MYMYR_ENCODING_UNSATISFIED_AT                                                                                 \
    "unsatisfied_at"_a = std::string(encoding::to_string(encoding::UnsatisfiedAt::Root))

/// The physical options of the keyword arguments: the ones that a relation definition (spec=) leaves to the encoder.
constexpr std::string_view k_physical_option_names =
    "layout, index_dtype, numeric_dtype, emit_counts, entity_arrays, statics, outputs and constant_labels";

/// The constructor of the classes that are built from a table and the encoding options (EncodingSchema, the encoders):
/// the keyword arguments are parsed here once. `make(self, reference, options)` constructs the object; with a relation
/// definition (EncodingSchema and FlatRelationEncoder: spec=), `make(self, reference, options, spec)`, the definition
/// null without one.
template<HorizonArgs H, class Py, class... Extra, class Make>
void define_init(nb::class_<Py, Extra...>& cls, Make make, const char* doc)
{
    auto construct = [make](Py* self, TableArg table, MYMYR_ENCODING_ARGS, nb::handle horizon_mode,
                            nb::handle root_policy, bool parent_relation, bool sibling_relation, bool cousin_relation,
                            nb::handle unsatisfied_at, bool history, nb::handle history_max_steps, bool history_actions,
                            bool history_order, const encoding::EncodingSpec* spec)
    {
        nb::object source = nb::borrow(table);
        if constexpr (H == HorizonArgs::Absent || H == HorizonArgs::Simple || H == HorizonArgs::Optional)
            if ((nb::isinstance<PyTask>(source) || nb::isinstance<PyHandle>(source)) &&
                !owner_of(source).core->task->atoms().frozen())
                source = frozen_task(source);
        const TableRef reference = table_of(source);
        if ((H == HorizonArgs::Required || H == HorizonArgs::Rooted) && horizon_mode.is_none())
            throw nb::value_error(
                "mymyr: encoding: a horizon encoder needs a horizon_mode ('full', 'delta' or 'action'); "
                "FlatRelationEncoder encodes states without a horizon");
        const encoding::FlatOptions options = schema_options(
            MYMYR_ENCODING_PASS, horizon_mode, root_policy, parent_relation, sibling_relation, cousin_relation,
            unsatisfied_at, history, history_max_steps, history_actions, history_order, H == HorizonArgs::Optional);
        if constexpr (H == HorizonArgs::Optional || H == HorizonArgs::Absent)
        {
            if (spec && !(encoding::logical_options(options) == encoding::logical_options(encoding::FlatOptions{})))
                throw nb::value_error(("mymyr: encoding: with spec=, the definition gives the relations: pass only "
                                       "the physical options (" + std::string(k_physical_option_names) +
                                       "), and extend EncodingSpec.preset(...) for the catalog of other options")
                                          .c_str());
            make(self, reference, options, spec);
        }
        else
            make(self, reference, options);
        if constexpr (H == HorizonArgs::Absent || H == HorizonArgs::Simple)
            self->pickle_source = nb::borrow(table);
    };
    // what the classes without the argument pass for unsatisfied_at
    const auto root = [] { return nb::str(encoding::to_string(encoding::UnsatisfiedAt::Root).data()); };
    if constexpr (H == HorizonArgs::Optional)
    {
        cls.def(
            "__init__",
            [construct](Py* self, TableArg table, MYMYR_ENCODING_ARGS, Arg<ann::EncodingHorizonMode> horizon_mode,
                        Arg<ann::EncodingRootPolicy> root_policy, bool parent_relation, bool sibling_relation,
                        bool cousin_relation, Arg<ann::EncodingUnsatisfiedAt> unsatisfied_at, bool history,
                        IntArg history_max_steps, bool history_actions, bool history_order,
                        std::optional<encoding::EncodingSpec> spec)
            {
                construct(self, table, MYMYR_ENCODING_PASS, horizon_mode, root_policy, parent_relation,
                          sibling_relation, cousin_relation, unsatisfied_at, history, history_max_steps,
                          history_actions, history_order, spec ? &*spec : nullptr);
            },
            "table"_a, nb::kw_only(), MYMYR_ENCODING_DEFAULTS, "horizon_mode"_a = nb::none(),
            "root_policy"_a = nb::none(), "parent_relation"_a = false, "sibling_relation"_a = false,
            "cousin_relation"_a = false, MYMYR_ENCODING_UNSATISFIED_AT, "history"_a = false,
            "history_max_steps"_a.none() = nb::none(), "history_actions"_a = false, "history_order"_a = false,
            "spec"_a.none() = nb::none(), doc);
    }
    else if constexpr (H == HorizonArgs::Absent)
    {
        cls.def(
            "__init__",
            [construct, root](Py* self, TableArg table, MYMYR_ENCODING_ARGS, bool history, IntArg history_max_steps,
                              bool history_actions, bool history_order, std::optional<encoding::EncodingSpec> spec)
            {
                construct(self, table, MYMYR_ENCODING_PASS, nb::none(), nb::none(), false, false, false, root(),
                          history, history_max_steps, history_actions, history_order, spec ? &*spec : nullptr);
            },
            "table"_a, nb::kw_only(), MYMYR_ENCODING_DEFAULTS, "history"_a = false, "history_max_steps"_a.none() = nb::none(),
            "history_actions"_a = false, "history_order"_a = false, "spec"_a.none() = nb::none(), doc);
    }
    else if constexpr (H == HorizonArgs::Simple)
    {
        cls.def(
            "__init__",
            [construct, root](Py* self, TableArg table, MYMYR_ENCODING_ARGS_BASE, bool constant_labels, bool history,
                              IntArg history_max_steps, bool history_actions, bool history_order)
            {
                construct(self, table, MYMYR_ENCODING_PASS_BASE, TextSequenceArg(nb::make_tuple("simple")),
                          constant_labels, nb::none(), nb::none(), false, false, false, root(), history,
                          history_max_steps, history_actions, history_order, nullptr);
            },
            "table"_a, nb::kw_only(), MYMYR_ENCODING_DEFAULTS_BASE, "constant_labels"_a = false, "history"_a = false,
            "history_max_steps"_a.none() = nb::none(), "history_actions"_a = false, "history_order"_a = false, doc);
    }
    else if constexpr (H == HorizonArgs::Required)
    {
        cls.def(
            "__init__",
            [construct](Py* self, TableArg table, Arg<ann::EncodingHorizonModeRequired> horizon_mode,
                        MYMYR_ENCODING_ARGS, Arg<ann::EncodingRootPolicy> root_policy, bool parent_relation,
                        bool sibling_relation, bool cousin_relation, Arg<ann::EncodingUnsatisfiedAt> unsatisfied_at)
            {
                construct(self, table, MYMYR_ENCODING_PASS, horizon_mode, root_policy, parent_relation,
                          sibling_relation, cousin_relation, unsatisfied_at, false, nb::none(), false, false, nullptr);
            },
            "table"_a, nb::kw_only(), "horizon_mode"_a.none(), MYMYR_ENCODING_DEFAULTS, "root_policy"_a = nb::none(),
            "parent_relation"_a = false, "sibling_relation"_a = false, "cousin_relation"_a = false,
            MYMYR_ENCODING_UNSATISFIED_AT, doc);
    }
    else if constexpr (H == HorizonArgs::Rooted)
    {
        cls.def(
            "__init__",
            [construct](Py* self, TableArg table, Arg<ann::EncodingHorizonModeRequired> horizon_mode,
                        MYMYR_ENCODING_ARGS, Arg<ann::EncodingRootPolicy> root_policy, bool parent_relation,
                        bool sibling_relation, bool cousin_relation, Arg<ann::EncodingUnsatisfiedAt> unsatisfied_at)
            {
                construct(self, table, MYMYR_ENCODING_PASS, horizon_mode, root_policy, parent_relation,
                          sibling_relation, cousin_relation, unsatisfied_at, false, nb::none(), false, false, nullptr);
            },
            "table"_a, nb::kw_only(), "horizon_mode"_a.none() = "full", MYMYR_ENCODING_DEFAULTS,
            "root_policy"_a = "encode_only", "parent_relation"_a = true, "sibling_relation"_a = false,
            "cousin_relation"_a = false, MYMYR_ENCODING_UNSATISFIED_AT, doc);
    }
    else
    {
        cls.def(
            "__init__",
            [construct](Py* self, TableArg table, MYMYR_ENCODING_ARGS, Arg<ann::EncodingRootPolicy> root_policy,
                        bool parent_relation, Arg<ann::EncodingUnsatisfiedAt> unsatisfied_at)
            {
                const nb::str fixed_mode(H == HorizonArgs::Transition ? "full" : "delta");
                construct(self, table, MYMYR_ENCODING_PASS, fixed_mode, root_policy, parent_relation, false, false,
                          unsatisfied_at, false, nb::none(), false, false, nullptr);
            },
            "table"_a, nb::kw_only(), MYMYR_ENCODING_DEFAULTS, "root_policy"_a = "exclude", "parent_relation"_a = false,
            MYMYR_ENCODING_UNSATISFIED_AT, doc);
    }
}

/// EncodingSpec.preset: the definition of the catalog of the keyword options of EncodingSchema (without a table).
void define_spec_preset(nb::module_& module)
{
    module.def(
        "_spec_preset",
        [](MYMYR_ENCODING_ARGS, Arg<ann::EncodingHorizonMode> horizon_mode, Arg<ann::EncodingRootPolicy> root_policy,
           bool parent_relation, bool sibling_relation, bool cousin_relation,
           Arg<ann::EncodingUnsatisfiedAt> unsatisfied_at, bool history, IntArg history_max_steps, bool history_actions,
           bool history_order)
        {
            return encoding::EncodingSpec::preset(
                schema_options(MYMYR_ENCODING_PASS, horizon_mode, root_policy, parent_relation, sibling_relation,
                               cousin_relation, unsatisfied_at, history, history_max_steps, history_actions,
                               history_order, true));
        },
        nb::kw_only(), MYMYR_ENCODING_DEFAULTS, "horizon_mode"_a = nb::none(), "root_policy"_a = nb::none(),
        "parent_relation"_a = false, "sibling_relation"_a = false, "cousin_relation"_a = false,
        MYMYR_ENCODING_UNSATISFIED_AT, "history"_a = false, "history_max_steps"_a.none() = nb::none(),
        "history_actions"_a = false, "history_order"_a = false,
        "The definition of the catalog of the keyword options (EncodingSpec.preset).");
}

#undef MYMYR_ENCODING_ARGS_BASE
#undef MYMYR_ENCODING_ARGS
#undef MYMYR_ENCODING_PASS_BASE
#undef MYMYR_ENCODING_PASS
#undef MYMYR_ENCODING_DEFAULTS_BASE
#undef MYMYR_ENCODING_DEFAULTS
#undef MYMYR_ENCODING_UNSATISFIED_AT

// ------------------------------------------------------------------------------------------------ the catalog

template<class Field>
auto relation_column(const encoding::EncodingSchema& schema, Field field)
{
    using Out = std::decay_t<decltype(field(std::declval<const encoding::Relation&>()))>;
    std::vector<Out> out;
    out.reserve(schema.num_relations());
    for (const encoding::Relation& relation : schema.relations())
        out.push_back(field(relation));
    return out;
}

/// The read-only properties that describe the catalog of an EncodingSchema, defined on every class that has one;
/// `schema_of(self)` returns it.
template<class Py, class SchemaOf>
void define_schema_properties(nb::class_<Py>& cls, SchemaOf schema_of)
{
    cls.def_prop_ro(
           "options", [schema_of](const Py& self) { return options_dict(schema_of(self).options()); },
           "The options in normal form, as the keyword arguments that rebuild this schema.")
        .def_prop_ro("num_relations", [schema_of](const Py& self) { return schema_of(self).num_relations(); },
                     "The number of relations in the catalog.")
        .def_prop_ro(
            "implicit_entities", [schema_of](const Py& self) { return schema_of(self).implicit_entity_arrays(); },
            "Whether the entity arrays are implicit under these options: entity_role and entity_ref are then omitted "
            "from batches (entity_arrays='auto' and every entity is an object or the auxiliary entity).")
        .def_prop_ro(
            "reads_actions", [schema_of](const Py& self) { return schema_of(self).reads_actions(); },
            "Whether a batch encodes the applicable actions that a call gives (`actions`): the options have action "
            "relations (`include_actions`), or the definition reads EncodingSpec.actions.")
        .def_prop_ro(
            "reads_goals", [schema_of](const Py& self) { return schema_of(self).has_goal_complete(); },
            "Whether a batch encodes the goals of its rows (`goals`) and stores `goal_complete`: the schema has goal "
            "relations or nodes, or the definition reads EncodingSpec.goal or EncodingSpec.subgoal.")
        .def_prop_ro(
            "has_targets", [schema_of](const Py& self) { return schema_of(self).has_targets(); },
            "Whether a batch lists targets (`target_offsets`, `target_entity`, `target_group`): of the option "
            "`targets`, of a horizon's states or of the definition (EncodingSpec.targets).")
        .def(
            "_action_costs",
            [schema_of](const Py& self, const std::vector<u32>& arities)
            {
                const encoding::ActionCosts c = schema_of(self).action_costs(arities);
                return std::tuple(c.entities, c.args, c.graph_rows, c.rows);
            },
            "arities"_a)
        .def_prop_ro(
            "_node_items",
            [schema_of](const Py& self)
            {
                // the entity roles of the goal literals and of the actions among the nodes of a definition, those of
                // the preset's goal nodes included where their references are literal keys; none for a preset
                const encoding::BoundNodes& nodes = schema_of(self).nodes();
                std::set<int> goals, actions;
                const encoding::FlatOptions& options = schema_of(self).options();
                if (schema_of(self).spec() && !options.goal_derivations.empty() &&
                    options.goal_node_in != encoding::GoalNodeIn::Plain)
                {
                    const std::span<const std::string_view> names = schema_of(self).entity_role_names();
                    for (usize code = 0; code < std::min(names.size(), encoding::k_entity_role_names.size()); ++code)
                        if (names[code] == encoding::k_entity_role_names[code] &&
                            (names[code].starts_with("goal") || names[code].starts_with("subgoal")))
                            goals.insert(static_cast<int>(code));
                }
                for (const encoding::detail::NodeCell& cell : nodes.cells)
                    for (u32 k = 0; k < cell.parts; ++k)
                    {
                        const encoding::detail::NodePart& part = nodes.parts[cell.first_part + k];
                        if (cell.kind == static_cast<u32>(encoding::detail::NodeCellKind::Actions))
                            actions.insert(part.code);
                        else if (cell.kind == static_cast<u32>(encoding::detail::NodeCellKind::Facts) &&
                                 encoding::detail::literal_level(nodes.expressions[part.expression]) >= 0)
                            goals.insert(part.code);
                    }
                return std::pair(std::vector<int>(goals.begin(), goals.end()),
                                 std::vector<int>(actions.begin(), actions.end()));
            })
        .def_prop_ro(
            "reads_previous", [schema_of](const Py& self) { return schema_of(self).reads_previous(); },
            "Whether a call gives the state before each row (`previous`): goal_derivations, nodes or targets name an "
            "added or a kept part of the goals (never with a horizon), or the definition reads EncodingSpec.previous.")
        .def_prop_ro(
            "relation_names",
            [schema_of](const Py& self)
            { return relation_column(schema_of(self), [](const encoding::Relation& r) { return r.name; }); },
            "The relation names in catalog order; a relation's id is its position.")
        .def_prop_ro(
            "relation_arities",
            [schema_of](const Py& self)
            { return relation_column(schema_of(self), [](const encoding::Relation& r) { return r.arity; }); },
            "The encoded arity of each relation: its slots plus its arguments.")
        .def_prop_ro(
            "relation_logical_arities",
            [schema_of](const Py& self)
            { return relation_column(schema_of(self), [](const encoding::Relation& r) { return r.logical_arity; }); },
            "The number of arguments of each relation (the arity of its predicate or action schema).")
        .def_prop_ro(
            "relation_lanes",
            [schema_of](const Py& self)
            {
                return relation_column(
                    schema_of(self), [](const encoding::Relation& r) { return std::string(encoding::to_string(r.lane)); });
            },
            "The lane of each relation: fluent, static, derived, goal, goal_derivation, goal_satisfaction, history, "
            "action or parent.")
        .def_prop_ro(
            "relation_signs",
            [schema_of](const Py& self)
            {
                return relation_column(schema_of(self),
                                       [](const encoding::Relation& r) { return static_cast<int>(r.sign); });
            },
            "1 for `[+]` relations, -1 for `[-]` relations, 0 for relations without a sign.")
        .def_prop_ro(
            "relation_levels",
            [schema_of](const Py& self)
            {
                return relation_column(schema_of(self), [](const encoding::Relation& r)
                                       { return r.level ? static_cast<int>(*r.level) : -1; });
            },
            "The goal level of each relation (0: the goal, 1: first subgoal layer, ...), -1 for none.")
        .def_prop_ro(
            "relation_derivations",
            [schema_of](const Py& self)
            {
                return relation_column(
                    schema_of(self),
                    [](const encoding::Relation& r)
                    {
                        return r.derivation ? std::optional<std::string>(std::string(encoding::to_string(*r.derivation)))
                                            : std::nullopt;
                    });
            },
            "The goal derivation of each relation (satisfied, unsatisfied, added_satisfied, added_unsatisfied, "
            "kept_satisfied, kept_unsatisfied), None "
            "for plain goal relations (every goal literal) and relations without a goal.")
        .def_prop_ro(
            "relation_predicates",
            [schema_of](const Py& self)
            { return relation_column(schema_of(self), [](const encoding::Relation& r) { return r.predicate; }); },
            "The domain predicate id of each relation, -1 for action and parent relations, the history relations of "
            "actions and the order of the history steps.")
        .def_prop_ro(
            "relation_compiled",
            [schema_of](const Py& self)
            { return relation_column(schema_of(self), [](const encoding::Relation& r) { return r.compiled; }); },
            "Whether each relation's predicate is a derived predicate that normalization introduced (a helper "
            "`@domain-<k>` of a quantified or disjunctive condition) rather than one the domain declares; False for "
            "relations without a predicate. include_derived='domain' leaves out every relation of these.")
        .def_prop_ro(
            "relation_schemas",
            [schema_of](const Py& self)
            { return relation_column(schema_of(self), [](const encoding::Relation& r) { return r.schema; }); },
            "The first action schema id of each action relation and of each history relation of actions, -1 for the "
            "others.")
        .def_prop_ro(
            "relation_slot_roles",
            [schema_of](const Py& self)
            {
                const encoding::EncodingSchema& schema = schema_of(self);
                std::vector<std::vector<int>> out;
                for (u32 id = 0; id < schema.num_relations(); ++id)
                {
                    std::vector<int> roles;
                    for (encoding::SlotRole role : schema.slot_roles(id))
                        roles.push_back(static_cast<int>(role));
                    out.push_back(std::move(roles));
                }
                return out;
            },
            "The role of each position of each relation's tuples, as indices into slot_role_names.")
        .def_prop_ro(
            "schema_relations",
            [schema_of](const Py& self)
            {
                const auto ids = schema_of(self).schema_relations();
                return std::vector<i32>(ids.begin(), ids.end());
            },
            "The relation id of each action schema of the domain (empty without action relations). Action schemas "
            "of one name and arity share a relation; a name with several arities has one relation `name#arity` each. "
            "-1 for a schema without parameters under nullary='omit' when `nodes` leaves the actions out, which has "
            "none.")
        .def_prop_ro(
            "schema_history_relations",
            [schema_of](const Py& self)
            {
                const auto ids = schema_of(self).schema_history_relations();
                return std::vector<i32>(ids.begin(), ids.end());
            },
            "The history relation of each action schema of the domain (empty without history_actions): the relation "
            "`<a>[hist]` of its action relation name `a`, shared like the action relations; -1 for a schema without "
            "parameters under nullary='omit', which has none.")
        .def_prop_ro("slot_role_names",
                     [schema_of](const Py& self)
                     {
                         const auto names = schema_of(self).slot_role_names();
                         return std::vector<std::string>(names.begin(), names.end());
                     },
                     "The names of the slot roles (relation_slot_roles holds indices into them).")
        .def_prop_ro(
            "entity_role_names",
            [schema_of](const Py& self)
            {
                const auto names = schema_of(self).entity_role_names();
                return std::vector<std::string>(names.begin(), names.end());
            },
            "The roles of the entities of a graph; the role of an entity is its index. The auxiliary role is used by "
            "the nullary relations under nullary='auxiliary', and by the nullary numeric functions under "
            "nullary='auxiliary' and nullary='omit'. The roles of the parts of the goals (goal_satisfied, "
            "goal_unsatisfied, goal_added_satisfied, goal_added_unsatisfied, goal_kept_satisfied, "
            "goal_kept_unsatisfied, then the same of the subgoals) exist when `nodes` or `targets` name parts.")
        .def_prop_ro(
            "simple_label_names",
            [schema_of](const Py& self) { return schema_of(self).simple_label_names(); },
            "The node labels of the Simple graph, indexed by label: the entity roles (entity_role_names), then the "
            "relations (relation_names), then, with constant_labels, the constants of the domain. The vocabulary is "
            "the same whether or not the schema stores the Simple graph.")
        .def_prop_ro(
            "simple_edge_label_names",
            [schema_of](const Py& self) { return schema_of(self).simple_edge_label_names(); },
            "The edge labels of the Simple graph: '0' .. 'K-1' for the edge from the entity at that position of a tuple "
            "to its atom node, then '0^-1' .. '(K-1)^-1' for the reverse edges, K the largest arity of a relation; "
            "edge_label % K is the position.")
        .def_prop_ro(
            "simple_constants", [schema_of](const Py& self) { return schema_of(self).simple_constants(); },
            "The domain constants that have a node label of their own (0 without constant_labels).")
        .def_prop_ro(
            "constants",
            [schema_of](const Py& self) -> std::optional<std::vector<std::string>>
            {
                const encoding::EncodingSchema& schema = schema_of(self);
                if (!schema.constants_fault().empty())
                    return std::nullopt;
                return std::vector<std::string>(schema.constants().begin(), schema.constants().end());
            },
            "The names of the constants of the domain in declaration order ([] for a domain without any): the object "
            "with index c of every instance is the constant c. None if the instances have no common constants "
            "(constants_fault says why).")
        .def_prop_ro(
            "constants_fault",
            [schema_of](const Py& self) { return schema_of(self).constants_fault(); },
            "Why the instances of the schema's table have no common constants: one does not record its constants, or "
            "the first difference between those of two instances. '' if they have; constant_labels=True needs them.")
        .def_prop_ro(
            "outputs", [schema_of](const Py& self) { return nb::tuple(texts_of(schema_of(self).options().outputs.members())); },
            "What a batch stores: 'relations' (the relation_* arrays) and/or 'simple' (the Simple graph).")
        .def_prop_ro(
            "target_group_names",
            [schema_of](const Py& self)
            {
                const auto names = schema_of(self).target_group_names();
                return std::vector<std::string>(names.begin(), names.end());
            },
            "The target groups: the group code of a target is its index. The groups of the parts of the goals exist "
            "when `nodes` or `targets` name parts.")
        .def_prop_ro(
            "_target_entity_roles",
            [schema_of](const Py& self)
            {
                const std::vector<u8> roles = schema_of(self).target_entity_roles();
                return std::vector<int>(roles.begin(), roles.end());
            })
        .def_prop_ro(
            "_definition_targets",
            [schema_of](const Py& self)
            {
                // the target groups that the definition lists or gives its tuples, with their codes
                const encoding::EncodingSchema& schema = schema_of(self);
                std::vector<std::pair<std::string, int>> out;
                const auto names = schema.target_group_names();
                for (usize code = 0; schema.custom() && code < names.size(); ++code)
                    if (std::ranges::contains(schema.spec()->targets, names[code], &encoding::SpecProgram::Target::group) ||
                        std::ranges::contains(schema.spec()->relations, names[code], &encoding::SpecProgram::Relation::target))
                        out.emplace_back(std::string(names[code]), static_cast<int>(code));
                return out;
            })
        .def_prop_ro(
            "target_group_roles",
            [schema_of](const Py& self)
            {
                const encoding::EncodingSchema& schema = schema_of(self);
                std::vector<std::pair<int, int>> out;
                for (usize g = 0; g < schema.target_group_names().size(); ++g)
                {
                    const auto [entity, slot] = schema.target_roles(static_cast<u8>(g));
                    out.emplace_back(entity, slot);
                }
                return out;
            },
            "The entity role and the slot role of the targets of each target group, as (index into "
            "entity_role_names, index into slot_role_names), indexed by group code. Of a group that lists nodes of "
            "sets with several roles it is the first.")
        .def_prop_ro(
            "relation_members",
            [schema_of](const Py& self)
            {
                const encoding::EncodingSchema& schema = schema_of(self);
                std::vector<std::string> out;
                for (u32 id = 0; id < schema.num_relations(); ++id)
                    out.emplace_back(schema.member_name(id));
                return out;
            },
            "The domain name of each relation's predicate, action schema or numeric function (an action relation "
            "`name#arity` has the schema name); '' for a relation of none of them.")
        .def_prop_ro(
            "custom", [schema_of](const Py& self) { return schema_of(self).custom(); },
            "Whether the schema binds a relation definition that is not an unchanged preset (EncodingSpec): its "
            "relations of lane 'custom' and its collections need the definition's executors to be encoded.")
        .def_prop_ro(
            "spec", [schema_of](const Py& self) { return spec_of(schema_of(self)); },
            "The relation definition of the schema (EncodingSpec, frozen): the one a custom schema binds, restored "
            "from its canonical form (its handles have the definition's identity: relation_id takes them), the "
            "preset of the options of any other flat schema, None for a horizon schema.")
        .def_prop_ro(
            "signature", [schema_of](const Py& self) { return signature_dict(schema_of(self)); },
            "The logical call signature of the schema: {'operands': [...], 'results': [...], 'size_words': [...], "
            "'collections': [...]}, one dict per array (name, dtype, extents as symbols, row_axis, optional) in call "
            "order: the operands an encode call reads (the states, task ids, derived words, the row goals, subgoal "
            "layers and history steps the schema has, then the definition's inputs by name) and the results it writes "
            "(the batch arrays, then per collection its offsets, entities and fields, then the size words); per "
            "collection of the definition its name, first_result (the index of its offsets among the results, its "
            "entities and then its fields after them) and fields (the exported names). None for a horizon schema.")
        .def_prop_ro(
            "schema_fingerprint", [schema_of](const Py& self) { return schema_of(self).fingerprint(); },
            "A 64-bit hash of the catalog and the options that shape the output; stable across processes and builds.")
        .def_prop_ro(
            "version", [](const Py&) { return encoding::k_schema_version; },
            "The version of the catalog rules, which the fingerprint includes: schemas of different versions differ in "
            "their catalog or its order for the same domain and options.")
        .def(
            "relation_id",
            [schema_of](const Py& self, const std::string& name)
            {
                const auto id = schema_of(self).find(name);
                if (!id)
                    throw nb::key_error(("mymyr: encoding: no relation named '" + name + "'").c_str());
                return *id;
            },
            "name"_a, "The id of the relation with this name. Raises KeyError for an unknown name.")
        .def(
            "relation_id",
            [schema_of](const Py& self, const encoding::RelationHandle& relation) { return schema_of(self).find(relation); },
            "relation"_a,
            "The id of the relation of a relation definition's handle. The handle must be of a definition with this "
            "schema's definition fingerprint (the bound one, or one equal to it); raises ValueError otherwise.");
}

// ------------------------------------------------------------------------------------------------ encoding

nb::object batch_array(const PyFlatBatch& batch, const char* name)
{
    const rl::ArrayInfo* info = batch.arrays->find(name);
    if (!info)
        throw nb::attribute_error((std::string("mymyr: encoding: this batch has no ") + name).c_str());
    ArraySpec spec;
    spec.owner = std::shared_ptr<const void>(batch.arrays, batch.arrays->data(*info));
    spec.data = batch.arrays->data(*info);
    spec.dtype = info->dtype;
    spec.shape = info->shape.vec();
    spec.readonly = true;
    return export_array(std::move(spec), batch.framework, default_words(batch.framework));
}

using PoolArg = Arg<PyPool>;
using CapacitiesArg = std::optional<nb::typed<nb::dict, std::string, ann::EncodingCapacity>>;
/// encode's `inputs`: the arrays of each input of a custom schema's definition, by handle or name.
using InputsArg = std::optional<nb::typed<nb::dict, ann::EncodingInputKey, ann::Any>>;
/// capacity_bounds' `input_shapes`: the extent of each input of a custom schema's definition, by handle or name.
using InputShapesArg = std::optional<nb::typed<nb::dict, ann::EncodingInputKey, ann::EncodingInputShape>>;
/// capacity_bounds' `input_totals`: the rows of all graphs together of inputs of rows, by handle or name.
using InputTotalsArg = std::optional<nb::typed<nb::dict, ann::EncodingInputKey, nb::int_>>;

/// The capacities of a call: the batch's and, with shared statics, those of the static blocks.
struct Capacities
{
    encoding::BatchShape batch;
    std::optional<encoding::StaticShape> statics;
    std::vector<u64> collections;  // a custom schema: the capacity of each collection of its definition
};

/// The index of the input (`collection` false) or the collection of `schema`'s definition that `key` names: a handle of
/// the definition (its fingerprint) or a name. `what` names the argument in errors.
u32 definition_index(const encoding::EncodingSchema& schema, nb::handle key, bool collection, const std::string& what)
{
    const encoding::SpecProgram& program = *schema.spec();
    const u32 n = static_cast<u32>(collection ? program.collections.size() : program.inputs.size());
    const auto name_of = [&](u32 k) -> const std::string&
    { return collection ? program.collections[k].name : program.inputs[k].name; };
    const char* kind = collection ? "node set" : "input";
    const auto of_preset = [&](const std::string& name)
    {
        throw nb::value_error(("mymyr: encoding: '" + name + "' of " + what + " is a node set of the preset: a batch "
                               "tells its nodes by entity_role")
                                  .c_str());
    };
    if (nb::isinstance<encoding::SpecHandle>(key))
    {
        const auto& handle = nb::cast<const encoding::SpecHandle&>(key);
        if (handle.kind() != (collection ? encoding::HandleKind::Collection : encoding::HandleKind::Input))
            throw nb::type_error(("mymyr: encoding: a key of " + what + (collection ? " is a " : " is an ") + kind +
                                  " of the definition, not '" + handle.key() + "'")
                                     .c_str());
        if (encoding::definition_fingerprint(handle) != program.fingerprint)
            throw nb::value_error(("mymyr: encoding: the " + std::string(kind) + " '" + handle.key() + "' of " + what +
                                   " belongs to another definition than the schema's")
                                      .c_str());
        const u32 index = encoding::program_index(handle);
        if (index >= n)
            of_preset(handle.key());
        return index;
    }
    if (nb::isinstance<nb::str>(key))
    {
        const std::string name = nb::cast<std::string>(key);
        std::string names;
        for (u32 k = 0; k < n; ++k)
        {
            if (name_of(k) == name)
                return k;
            names += (k ? ", '" : "'") + name_of(k) + "'";
        }
        if (collection && program.preset && (name == "goal" || name == "subgoal" || name == "action"))
            of_preset(name);
        throw nb::value_error(("mymyr: encoding: the definition has no " + std::string(kind) + " '" + name + "' (" +
                               what + "); its " + kind + "s are " + (n ? names : std::string("none")))
                                  .c_str());
    }
    throw nb::type_error(("mymyr: encoding: a key of " + what + " is a handle of the definition or a name, not " +
                          nb::cast<std::string>(nb::repr(key)))
                             .c_str());
}

/// The declared rows of each input of a custom schema's definition (capacity_bounds' input_shapes), from an int or the
/// shape [N, K, ...] of a column; empty for another schema.
std::vector<u64> input_extents(const encoding::EncodingSchema& schema, const InputShapesArg& shapes)
{
    if (!schema.custom())
    {
        if (shapes && shapes->size() != 0)
            throw nb::value_error(
                "mymyr: encoding: input_shapes are given, but the schema binds no relation definition with inputs");
        return {};
    }
    const encoding::SpecProgram& program = *schema.spec();
    std::vector<u64> out(program.inputs.size(), 0);
    std::vector<u8> seen(out.size(), 0);
    if (shapes)
        for (auto [key, value] : *shapes)
        {
            const u32 k = definition_index(schema, key, false, "input_shapes");
            const std::string what = "input_shapes['" + program.inputs[k].name + "']";
            seen[k] = 1;
            if ((nb::isinstance<nb::tuple>(value) || nb::isinstance<nb::list>(value)) && nb::len(value) >= 2)
                out[k] = int_arg<u64>(value[1], what.c_str());
            else if (nb::isinstance<nb::int_>(value) && !PyBool_Check(value.ptr()))
                out[k] = int_arg<u64>(value, what.c_str());
            else
                throw nb::type_error(("mymyr: encoding: " + what +
                                      " is the most rows of a graph, an int, or the shape [N, K, ...] of a column of "
                                      "the input")
                                         .c_str());
        }
    for (usize k = 0; k < out.size(); ++k)
        if (!seen[k] && program.inputs[k].kind != encoding::InputKind::StateWords)
            throw nb::value_error(("mymyr: encoding: the bounds of the definition need input_shapes['" +
                                   program.inputs[k].name + "']: the most rows of a graph")
                                      .c_str());
    return out;
}

/// The rows that all graphs have together in each input of a custom schema's definition (capacity_bounds'
/// input_totals), k_unbounded where nothing is said; empty without any.
std::vector<u64> input_totals(const encoding::EncodingSchema& schema, const InputTotalsArg& totals)
{
    if (!totals || totals->size() == 0)
        return {};
    if (!schema.custom())
        throw nb::value_error(
            "mymyr: encoding: input_totals are given, but the schema binds no relation definition with inputs");
    const encoding::SpecProgram& program = *schema.spec();
    std::vector<u64> out(program.inputs.size(), encoding::k_unbounded);
    for (auto [key, value] : *totals)
    {
        const u32 k = definition_index(schema, key, false, "input_totals");
        const std::string what = "input_totals['" + program.inputs[k].name + "']";
        if (program.inputs[k].kind == encoding::InputKind::StateWords)
            throw nb::value_error(("mymyr: encoding: " + what + ": the input is state words, one row per graph").c_str());
        if (!nb::isinstance<nb::int_>(value) || PyBool_Check(value.ptr()))
            throw nb::type_error(("mymyr: encoding: " + what + " is the most rows of all graphs together, an int").c_str());
        out[k] = int_arg<u64>(value, what.c_str());
    }
    return out;
}

Capacities capacities_of(const nb::dict& value, const encoding::EncodingSchema& schema)
{
    const bool shared = schema.shared_statics();
    encoding::BatchShape out;
    encoding::StaticShape static_out;
    bool entities = false, graphs = false, args = false, targets = false, history = false, numeric = false,
         static_instances = false, static_args = false;
    nb::handle collections_in;
    for (auto [key, item] : value)
    {
        const std::string name = text_of(key, "capacities key");
        if (name == "collections")
            collections_in = item;
        else if (name == "entities")
            out.entities = int_arg<u64>(item, "capacities['entities']"), entities = true;
        else if (name == "graphs")
            out.graphs = int_arg<u64>(item, "capacities['graphs']"), graphs = true;
        else if (name == "args")
            out.args = int_arg<u64>(item, "capacities['args']"), args = true;
        else if (name == "targets")
            out.targets = int_arg<u64>(item, "capacities['targets']"), targets = true;
        else if (name == "history")
            out.history = int_arg<u64>(item, "capacities['history']"), history = true;
        else if (name == "numeric")
            out.numeric = int_arg<u64>(item, "capacities['numeric']"), numeric = true;
        else if (name == "static_instances")
            static_out.instances = int_arg<u64>(item, "capacities['static_instances']"), static_instances = true;
        else if (name == "static_args")
            static_out.args = int_arg<u64>(item, "capacities['static_args']"), static_args = true;
        else
            throw nb::value_error(("mymyr: encoding: capacities has the unknown key '" + name +
                                   "'; the keys are 'graphs', 'entities', 'args', 'targets', 'history', 'numeric', "
                                   "'static_instances', 'static_args' and 'collections'")
                                      .c_str());
    }
    if (!(entities && graphs && args))
        throw nb::value_error("mymyr: encoding: capacities needs the keys 'entities', 'graphs' and 'args'");
    if (!targets && schema.has_targets())
        throw nb::value_error("mymyr: encoding: the schema has targets: capacities needs the key 'targets' as well");
    if (!history && schema.has_history())
        throw nb::value_error("mymyr: encoding: the schema has history: capacities needs the key 'history' as well");
    if (!numeric && schema.stores_numeric_values())
        throw nb::value_error("mymyr: encoding: the schema has numeric values: capacities needs the key 'numeric' as well");
    if (shared && !(static_instances && static_args))
        throw nb::value_error(
            "mymyr: encoding: the schema shares its statics: capacities needs the keys 'static_instances' and "
            "'static_args' as well");
    if (!shared && (static_instances || static_args))
        throw nb::value_error(
            "mymyr: encoding: the schema repeats its statics: capacities takes no 'static_instances' or 'static_args'");
    // a custom schema: the capacity of each collection, by name or handle
    const usize C = schema.spec() ? schema.spec()->collections.size() : 0;
    std::vector<u64> collections(C, 0);
    if (C == 0 && collections_in.is_valid())
        throw nb::value_error("mymyr: encoding: the schema has no collections: capacities takes no 'collections'");
    if (C != 0)
    {
        if (!collections_in.is_valid() || !nb::isinstance<nb::dict>(collections_in))
            throw nb::value_error(
                "mymyr: encoding: the schema's definition has collections: capacities needs the key 'collections', a "
                "dict of each collection's capacity (its entities in the batch) by name or handle");
        std::vector<u8> seen(C, 0);
        for (auto [key, item] : nb::borrow<nb::dict>(collections_in))
        {
            const u32 k = definition_index(schema, key, true, "capacities['collections']");
            if (seen[k]++)
                throw nb::value_error(("mymyr: encoding: capacities['collections'] gives the collection '" +
                                       schema.spec()->collections[k].name + "' twice")
                                          .c_str());
            collections[k] = int_arg<u64>(item, "capacities['collections']");
        }
        for (usize k = 0; k < C; ++k)
            if (!seen[k])
                throw nb::value_error(("mymyr: encoding: capacities['collections'] needs the collection '" +
                                       schema.spec()->collections[k].name + "'")
                                          .c_str());
    }
    return {out, shared ? std::optional(static_out) : std::nullopt, std::move(collections)};
}

/// The constant literals of the rows from the `constants` attribute of `masks` (a GoalMasks or LayerMasks; none: no
/// attribute, or None): an int32 array [N, K, C] or [1, K, C] (the literals of every row), K literals per row of C
/// entries each (encoding::ConstantInput), converted into `copy` when it holds another integer type.
void import_constants(rlimp::Imports& imports, nb::handle masks, const char* name, u64 rows, std::vector<i32>& copy,
                      encoding::ConstantInput& out)
{
    if (!PyObject_HasAttrString(masks.ptr(), "constants"))
        return;
    nb::object value = masks.attr("constants");
    if (value.is_none())
        return;
    std::vector<i64> shape;
    const i32* data = imports.ints32(value, name, {-1, -1, -1}, copy, &shape);
    if (static_cast<u64>(shape[0]) != rows && shape[0] != 1)
        throw nb::value_error((std::string("mymyr: encoding: ") + name + " has " + std::to_string(shape[0]) +
                               " rows: one per state (" + std::to_string(rows) + ") or a single shared row")
                                  .c_str());
    if (shape[1] == 0)
        return;
    out.rows = data;
    out.capacity = static_cast<u32>(shape[1]);
    out.width = static_cast<u32>(shape[2]);
    out.stride = shape[0] == 1 && rows != 1 ? 0 : u64{out.capacity} * out.width;
}

/// The goal masks of the rows from `goals`, a pair (goal_pos, goal_neg) or a quadruple that adds the masks over the
/// derived slots: arrays [N, W] or [1, W] (one goal for every row) of 64-bit words or 32-bit halves; a GoalMasks with
/// constant literals also gives those.
void import_goals(rlimp::Imports& imports, nb::handle goals, u64 rows, encoding::EncodeInput& input,
                  std::vector<i32>& constants_copy)
{
    constexpr const char* k_shape = "mymyr: encoding: goals must be (goal_pos, goal_neg) or (goal_pos, goal_neg, "
                                    "goal_derived_pos, goal_derived_neg)";
    if (nb::isinstance<nb::str>(goals) || !PyObject_HasAttrString(goals.ptr(), "__len__"))
        throw nb::type_error(k_shape);
    const usize size = nb::len(goals);
    if (size != 2 && size != 4)
        throw nb::value_error(k_shape);
    static constexpr const char* names[] = {"goals[0] (goal_pos)", "goals[1] (goal_neg)", "goals[2] (goal_derived_pos)",
                                            "goals[3] (goal_derived_neg)"};
    const u64* masks[4] = {};
    u64 strides[2] = {};
    u32 widths[2] = {};
    i64 extents[2] = {};
    for (usize k = 0; k < size; ++k)
    {
        std::vector<i64> lead;
        u32 words = 0;
        masks[k] = imports.words_nd(goals[k], names[k], {-1}, false, lead, words);
        if (!masks[k])
            throw nb::type_error((std::string("mymyr: encoding: ") + names[k] + " must be an array, not None").c_str());
        if (lead[0] != 1 && static_cast<u64>(lead[0]) != rows)
            throw nb::value_error((std::string("mymyr: encoding: ") + names[k] + " has " + std::to_string(lead[0]) +
                                   " rows: one per state (" + std::to_string(rows) + ") or a single shared row")
                                      .c_str());
        const usize pair = k / 2;
        if (k % 2 == 1 && (widths[pair] != words || extents[pair] != lead[0]))
            throw nb::value_error(
                (std::string("mymyr: encoding: ") + names[k] + " has another shape than " + names[k - 1]).c_str());
        widths[pair] = words;
        extents[pair] = lead[0];
        strides[pair] = (lead[0] == 1 && rows != 1) ? 0 : words;
    }
    input.goal_pos = masks[0];
    input.goal_neg = masks[1];
    input.goal_words = widths[0];
    input.goal_stride = strides[0];
    if (size == 4)
    {
        input.goal_derived_pos = masks[2];
        input.goal_derived_neg = masks[3];
        input.goal_derived_words = widths[1];
        input.goal_derived_stride = strides[1];
    }
    import_constants(imports, goals, "goals.constants", rows, constants_copy, input.goal_constants);
}

/// One mask array [N or 1, L, W] of the layers of a call: its extents and word width.
struct LayerArray
{
    const u64* data = nullptr;
    u64 rows = 0;
    u32 layers = 0, words = 0;
};

LayerArray import_layer_array(rlimp::Imports& imports, nb::handle value, const char* name, u64 rows, bool may_share)
{
    LayerArray out;
    std::vector<i64> lead;
    out.data = imports.words_nd(value, name, {-1, -1}, false, lead, out.words);
    if (!out.data)
        throw nb::type_error((std::string("mymyr: encoding: ") + name + " must be an array, not None").c_str());
    if (static_cast<u64>(lead[0]) != rows && !(may_share && lead[0] == 1))
        throw nb::value_error((std::string("mymyr: encoding: ") + name + " has " + std::to_string(lead[0]) +
                               " rows: one per state (" + std::to_string(rows) +
                               (may_share ? ") or a single shared row" : ")"))
                                  .c_str());
    out.rows = static_cast<u64>(lead[0]);
    out.layers = static_cast<u32>(lead[1]);
    return out;
}

/// The positive and negative masks at `at` and `at + 1` of `items` as the layers of `l`, with the same extents.
void import_layer_pair(rlimp::Imports& imports, nb::handle items, usize at, const char* const* names, u64 rows,
                       bool may_share, bool derived, encoding::LayerInput& l)
{
    const LayerArray pos = import_layer_array(imports, items[at], names[at], rows, may_share);
    const LayerArray neg = import_layer_array(imports, items[at + 1], names[at + 1], rows, may_share);
    if (pos.rows != neg.rows || pos.layers != neg.layers || pos.words != neg.words)
        throw nb::value_error(
            (std::string("mymyr: encoding: ") + names[at + 1] + " has another shape than " + names[at]).c_str());
    const u64 stride = (pos.rows == 1 && rows != 1) ? 0 : u64{pos.layers} * pos.words;
    if (!derived)
    {
        l.pos = pos.data;
        l.neg = neg.data;
        l.stride = stride;
        l.layers = pos.layers;
        l.words = pos.words;
        return;
    }
    if (pos.layers != l.layers)
        throw nb::value_error((std::string("mymyr: encoding: ") + names[at] + " has " + std::to_string(pos.layers) +
                               " layers, " + names[0] + " has " + std::to_string(l.layers))
                                  .c_str());
    l.derived_pos = pos.data;
    l.derived_neg = neg.data;
    l.derived_stride = (pos.rows == 1 && rows != 1) ? 0 : u64{pos.layers} * pos.words;
    l.derived_words = pos.words;
}

usize layer_tuple_size(nb::handle value, const char* shape_message, std::initializer_list<usize> allowed)
{
    if (nb::isinstance<nb::str>(value) || !PyObject_HasAttrString(value.ptr(), "__len__"))
        throw nb::type_error(shape_message);
    const usize size = nb::len(value);
    for (const usize a : allowed)
        if (size == a)
            return size;
    throw nb::value_error(shape_message);
}

/// The subgoal layers of the rows from `subgoals`, a pair (pos, neg) or a quadruple that adds the masks over the
/// derived slots: arrays [N, L, W] or [1, L, W] (the layers of every row) of 64-bit words or 32-bit halves; a LayerMasks
/// with constant literals also gives those.
void import_subgoals(rlimp::Imports& imports, nb::handle subgoals, u64 rows, encoding::EncodeInput& input,
                     std::vector<i32>& constants_copy)
{
    constexpr const char* k_shape =
        "mymyr: encoding: subgoals must be (pos, neg) or (pos, neg, derived_pos, derived_neg)";
    const usize size = layer_tuple_size(subgoals, k_shape, {2, 4});
    static constexpr const char* names[] = {"subgoals[0] (pos)", "subgoals[1] (neg)", "subgoals[2] (derived_pos)",
                                            "subgoals[3] (derived_neg)"};
    import_layer_pair(imports, subgoals, 0, names, rows, true, false, input.subgoals);
    if (size == 4)
        import_layer_pair(imports, subgoals, 2, names, rows, true, true, input.subgoals);
    import_constants(imports, subgoals, "subgoals.constants", rows, constants_copy, input.subgoal_constants);
}

/// The int32 copies of the history arrays that are not int32 already.
struct HistoryCopies
{
    std::vector<i32> dt, count, action_schema, action_binding;
};

/// The history of the rows from `history`, (pos, neg, dt), (pos, neg, dt, count), (pos, neg, dt, count, derived_pos,
/// derived_neg) or (pos, neg, dt, count, derived_pos, derived_neg, action_schema, action_binding): masks [N, H, W], dt
/// [N, H], count [N] (None: every step valid) and the action of each step, its schema [N, H] (-1: none) and binding
/// [N, H, B]. In the last form the derived pair may be None, and so may the masks: steps of actions alone, H from
/// action_schema.
void import_history(rlimp::Imports& imports, HistoryCopies& copies, nb::handle history, u64 count_rows,
                    encoding::HistoryInput& out)
{
    constexpr const char* k_shape =
        "mymyr: encoding: history must be (pos, neg, dt), (pos, neg, dt, count), (pos, neg, dt, count, derived_pos, "
        "derived_neg) or (pos, neg, dt, count, derived_pos, derived_neg, action_schema, action_binding)";
    const usize size = layer_tuple_size(history, k_shape, {3, 4, 6, 8});
    static constexpr const char* names[] = {"history[0] (pos)",         "history[1] (neg)",
                                            "history[2] (dt)",          "history[3] (count)",
                                            "history[4] (derived_pos)", "history[5] (derived_neg)",
                                            "history[6] (action_schema)", "history[7] (action_binding)"};
    const bool actions = size == 8;
    const i64 rows = static_cast<i64>(count_rows);
    auto none = [&](usize at) { return history[at].is_none() && history[at + 1].is_none(); };
    if (actions && (history[6].is_none() || history[7].is_none()))
        throw nb::type_error("mymyr: encoding: history[6] (action_schema) and history[7] (action_binding) must be "
                             "arrays, not None");
    if (actions && none(0))
    {
        // steps of actions alone: no masks
        if (!none(4))
            throw nb::value_error("mymyr: encoding: the history's derived masks need its masks over the fluent slots");
        std::vector<i64> extents;
        out.action_schema = imports.ints32(history[6], names[6], {rows, -1}, copies.action_schema, &extents);
        out.masks.layers = static_cast<u32>(extents[1]);
    }
    else
        import_layer_pair(imports, history, 0, names, count_rows, false, false, out.masks);
    const i64 steps = out.masks.layers;
    out.dt = imports.ints32(history[2], names[2], {rows, steps}, copies.dt);
    if (!out.dt && count_rows * static_cast<u64>(steps) != 0)
        throw nb::type_error("mymyr: encoding: history[2] (dt) must be an array, not None");
    if (size >= 4)
        out.count = imports.ints32(history[3], names[3], {rows}, copies.count);
    if (size >= 6 && !(actions && none(4)))
        import_layer_pair(imports, history, 4, names, count_rows, false, true, out.masks);
    if (!actions)
        return;
    if (!out.action_schema)
        out.action_schema = imports.ints32(history[6], names[6], {rows, steps}, copies.action_schema);
    std::vector<i64> extents;
    out.action_binding = imports.ints32(history[7], names[7], {rows, steps, -1}, copies.action_binding, &extents);
    out.action_width = static_cast<u32>(extents[2]);
}

/// The rows of one call, imported from the Python objects: the arrays are read where they are, and the members keep
/// them alive.
struct ImportedRows
{
    StateBatch states, previous;
    std::vector<u64> previous_copy;  // the previous states in the width of the states
    std::unordered_map<const SlotMap*, std::shared_ptr<const std::vector<u32>>> map_snapshots;
    std::vector<SlotMapView> slot_maps;
    std::unordered_map<const std::vector<u32>*, std::vector<u32>> missing_slots;
    std::vector<i32> ids_copy, edge_binding_copy, goal_constants_copy, subgoal_constants_copy;
    HistoryCopies history_copies;
    std::vector<std::vector<i32>> horizon_copies;  // the converted offset and edge arrays of a horizon
    std::shared_ptr<void> ids_keep;
    rlimp::Imports imports{-1, dl::k_stream_default, false};
    ExpansionBuffers actions;
    std::array<std::vector<i32>, 6> action_copies;     // the arrays of given action rows converted to int32
    bool actions_overflowed = false;                   // the given action rows did not fit their expansion: not encoded
    std::vector<encoding::InputArrays> spec_inputs;    // a custom schema: the inputs of its definition
    std::vector<std::vector<const i32*>> spec_fields;  // the arrays of the columns of each input of rows
    std::vector<std::vector<encoding::StateColumn>> spec_states;  // and its columns of states
    std::deque<std::vector<i32>> spec_copies;          // inputs converted to int32
    encoding::EncodeInput input;
};

/// Checks that the State objects of `states` (`what`: "state" or "previous state") are states of the instances of their
/// rows. With `maps`, states of a task with lazy atom slots get the map to the slots of their instance there (one per
/// row, or none for a batch that needs no map); without it they are refused.
void check_state_tasks(ImportedRows& rows, const rl::TaskTable& table, const StateBatch& states, const i32* ids,
                       const char* what, std::vector<SlotMapView>* slot_maps)
{
    std::map<std::pair<u64, u32>, std::shared_ptr<SlotMap>> maps;
    for (u64 row = 0; row < states.owner_tasks.size(); ++row)
    {
        const u32 instance = ids ? static_cast<u32>(ids[row]) : 0;
        const Task& expected = *table.task(instance);
        const Task& given = *states.owner_tasks[row];
        if (slot_maps && !given.atoms().frozen())
        {
            auto [entry, inserted] = maps.try_emplace({given.uid(), instance});
            if (inserted)
                entry->second = given.slot_map_to(expected);
            if (const auto& map = entry->second)
            {
                auto [cached, fresh] = rows.map_snapshots.try_emplace(map.get());
                if (fresh)
                    cached->second = map->snapshot();
                const auto& snapshot = cached->second;
                if (slot_maps->empty())
                    slot_maps->resize(states.view.rows);
                static const u32 empty_map = 0;
                (*slot_maps)[row] = {snapshot->empty() ? &empty_map : snapshot->data(),
                                       static_cast<u32>(snapshot->size())};
                auto [missing, inserted] = rows.missing_slots.try_emplace(snapshot.get());
                if (inserted)
                    for (u32 slot = 0; slot < snapshot->size(); ++slot)
                        if ((*snapshot)[slot] == AtomIndex::k_empty)
                            missing->second.push_back(slot);
                for (u32 slot : missing->second)
                    if (slot / 64 < states.view.words &&
                        (states.view.row(row)[slot / 64] & (u64{1} << (slot % 64))))
                        throw nb::value_error(("mymyr: encoding: atom " + given.format(SlotId{slot}) +
                                               " has no slot in the frozen task").c_str());
                continue;
            }
        }
        if (given.uid() == expected.uid() ||
            (given.fingerprint() == expected.fingerprint() &&
             given.encoding_fingerprint() == expected.encoding_fingerprint()))
            continue;
        throw nb::value_error((std::string("mymyr: encoding: ") + what + " " + std::to_string(row) +
                               " is not a state of instance " + std::to_string(instance) +
                               " of the table (its task id): its task differs in fingerprint or atom encoding")
                                  .c_str());
    }
}

/// The state rows and instance ids of a call: `state_arg` goes to rows.states; the result is the validated instance of
/// each row (null: instance 0).
const i32* import_state_rows(ImportedRows& rows, const rl::TaskTable& table, StatesLike state_arg, TaskIdsArg task_ids,
                             bool allow_maps = false)
{
    rows.states = import_rows(state_arg, packed_words(state_arg), table.numeric_words());
    const StateBatch& states = rows.states;
    const i32* ids = import_task_ids(task_ids, states.view.rows, table.size(), rows.ids_copy, rows.ids_keep);
    if (states.view.rows && table.size() > 1 && !ids)
        throw nb::value_error("mymyr: encoding: task_ids are required for a multi-instance table");
    table.check_task_ids(ids, states.view.rows);
    check_state_tasks(rows, table, states, ids, "state", allow_maps ? &rows.slot_maps : nullptr);
    return ids;
}

/// The rows of an expansion given as arrays: an object with `offsets`, `schema` and `binding` (a mymyr.rl.ActionRows)
/// or the tuple (schema, binding, offsets). Null handles: `actions` is neither. An object with offsets may also have
/// `succ` and `derived`, the successor states of the rows and their derived words, for a definition that reads them.
struct GivenActionRows
{
    nb::object offsets, schema, binding, parent, index, status, succ, derived;
};

GivenActionRows given_action_rows(nb::handle actions)
{
    GivenActionRows out;
    if (nb::hasattr(actions, "offsets") && nb::hasattr(actions, "schema") && nb::hasattr(actions, "binding"))
    {
        out.offsets = actions.attr("offsets");
        out.schema = actions.attr("schema");
        out.binding = actions.attr("binding");
        out.parent = nb::getattr(actions, "parent", nb::none());
        out.index = nb::getattr(actions, "index", nb::none());
        out.status = nb::getattr(actions, "status", nb::none());
        out.succ = nb::getattr(actions, "succ", nb::none());
        out.derived = nb::getattr(actions, "derived", nb::none());
    }
    else if ((nb::isinstance<nb::tuple>(actions) || nb::isinstance<nb::list>(actions)) && nb::len(actions) == 3)
    {
        out.schema = actions[0];
        out.binding = actions[1];
        out.offsets = actions[2];
        out.parent = out.index = out.status = out.succ = out.derived = nb::none();
    }
    return out;
}

/// The rows `given` of an expansion of `states` rows; the encoder checks their labels against the instances of its
/// table. Rows whose status word says that they did not fit their expansion set rows.actions_overflowed. With
/// `reads_after` the successor states are taken where they are given, `numeric` words of each its numeric ones.
void import_action_rows(ImportedRows& rows, const GivenActionRows& given, u64 states, bool reads_after, u32 numeric)
{
    const auto optional = [&](nb::handle array, const char* name, usize k, std::initializer_list<i64> shape,
                              std::vector<i64>* extents = nullptr) -> i32*
    {  // (read, never written)
        return const_cast<i32*>(rows.imports.ints32(array, name, shape, rows.action_copies[k], extents));
    };
    const auto required = [&](nb::handle array, const char* name, usize k, std::initializer_list<i64> shape,
                              std::vector<i64>* extents = nullptr) -> i32*
    {
        if (array.is_none())
            throw nb::value_error(("mymyr: encoding: '" + std::string(name) + "' must be an array, not None").c_str());
        return optional(array, name, k, shape, extents);
    };
    rl::Expansion& x = rows.actions.view;
    std::vector<i64> extents;
    x.offsets = required(given.offsets, "actions.offsets", 0, {static_cast<i64>(states) + 1});
    x.schema = required(given.schema, "actions.schema", 1, {-1}, &extents);
    const i64 count = extents[0];
    x.capacity = static_cast<u64>(count);
    x.binding = required(given.binding, "actions.binding", 2, {count, -1}, &extents);
    if (extents[1] > std::numeric_limits<i32>::max())
        throw nb::value_error("mymyr: encoding: 'actions.binding' has too many columns");
    x.label_width = static_cast<u32>(extents[1]);
    x.parent = optional(given.parent, "actions.parent", 3, {count});
    x.index = optional(given.index, "actions.index", 4, {count});
    if (reads_after && !given.succ.is_none())
    {
        std::vector<i64> lead;
        u32 words = 0;
        x.succ = rows.imports.words_nd(given.succ, "actions.succ", {count}, false, lead, words);
        if (words < numeric)
            throw nb::value_error(("mymyr: encoding: 'actions.succ' has " + std::to_string(words) +
                                   " words, fewer than the " + std::to_string(numeric) + " numeric words of the table")
                                      .c_str());
        x.words = words - numeric;
        x.numeric_words = numeric;
        if (!given.derived.is_none())
            x.derived = rows.imports.words_nd(given.derived, "actions.derived", {count}, false, lead, x.derived_words);
    }
    const i32* status = optional(given.status, "actions.status", 5, {1});
    if (status && (*status & 6) == 6)
        throw std::overflow_error(
            "mymyr: a numeric value is not an int32; build the task with 64-bit float numeric storage");
    if (status && (*status & ~1) != 0)
        throw nb::value_error("mymyr: encoding: the actions are those of an expansion with an invalid row: a task id "
                              "outside its table, or a state row that is not one of its instance (its status bit 1)");
    rows.actions_overflowed = status && *status != 0;
    if (!rows.actions_overflowed && x.offsets[0] != 0)
        throw nb::value_error("mymyr: encoding: 'actions.offsets' must start at 0");
}

/// The rows of a mymyr.rl.Expansion, which was made over the encoder's `table` or over tasks equal to its instances.
void import_expansion(ImportedRows& rows, nb::handle actions, const rl::TaskTable& table, u64 states, const i32* ids)
{
    rows.actions = expansion_buffers(actions);
    const rl::TaskTable& made_over = *rows.actions.table;
    if (rows.actions.states != states)
        throw nb::value_error(("mymyr: encoding: actions expand " + std::to_string(rows.actions.states) +
                               " states, the batch has " + std::to_string(states) + " rows")
                                  .c_str());
    const auto actions_of = [](const auto& all, const rl::TaskTable& t) { return std::span(all).first(t.num_actions()); };
    if (!std::ranges::equal(actions_of(made_over.schema_names(), made_over), actions_of(table.schema_names(), table)) ||
        !std::ranges::equal(actions_of(made_over.schema_arities(), made_over), actions_of(table.schema_arities(), table)))
        throw nb::value_error("mymyr: encoding: actions were expanded over another domain than the encoder's");
    for (u64 row = 0; row < states; ++row)
    {
        const u32 instance = ids ? static_cast<u32>(ids[row]) : 0;
        if (rows.actions.task_ids[row] != static_cast<i32>(instance))
            throw nb::value_error(("mymyr: encoding: the actions of state " + std::to_string(row) +
                                   " were expanded for instance " + std::to_string(rows.actions.task_ids[row]) +
                                   ", the batch has instance " + std::to_string(instance))
                                      .c_str());
        // the rows' bindings and schemas are those of the instance they were expanded for: it must be the encoder's
        if (instance >= made_over.size())
            throw nb::value_error(("mymyr: encoding: the actions were expanded over a table without instance " +
                                   std::to_string(instance))
                                      .c_str());
        const Task& expected = *table.task(instance);
        const Task& given = *made_over.task(instance);
        if (given.uid() != expected.uid() && (given.fingerprint() != expected.fingerprint() ||
                                              given.encoding_fingerprint() != expected.encoding_fingerprint()))
            throw nb::value_error(("mymyr: encoding: the actions of state " + std::to_string(row) +
                                   " were expanded over another task than instance " + std::to_string(instance) +
                                   " of the encoder's table: it differs in fingerprint or atom encoding")
                                      .c_str());
    }
}

/// The previous states of the rows (`previous_arg`, States or an array as the states) and their derived words.
void import_previous(ImportedRows& rows, const encoding::FlatEncoder& encoder, StatesLike previous_arg,
                     DerivedArg derived_arg)
{
    const rl::TaskTable& table = encoder.table();
    const rl::StateBatchView& states = rows.states.view;
    encoding::EncodeInput& input = rows.input;
    rows.previous = import_rows(previous_arg, packed_words(previous_arg), table.numeric_words());
    const rl::StateBatchView& previous = rows.previous.view;
    if (previous.rows != states.rows)
        throw nb::value_error(("mymyr: encoding: previous has " + std::to_string(previous.rows) +
                               " rows, the states " + std::to_string(states.rows))
                                  .c_str());
    std::vector<SlotMapView> maps;
    check_state_tasks(rows, table, rows.previous, input.task_ids, "previous state", &maps);
    const auto map_of = [](const std::vector<SlotMapView>& of, u64 row)
    { return of.empty() ? static_cast<const u32*>(nullptr) : of[row].data; };
    for (u64 row = 0; row < states.rows && !(maps.empty() && rows.slot_maps.empty()); ++row)
        if (map_of(maps, row) != map_of(rows.slot_maps, row))
            throw nb::value_error(("mymyr: encoding: the state and the previous state of row " + std::to_string(row) +
                                   " have other atom slots: give states of one task")
                                      .c_str());
    input.previous = previous;
    // packed States are as wide as the widest of them, which the two lists need not agree in
    if (previous.words != states.words && !rows.previous.owner_tasks.empty())
    {
        const u64 width = u64{states.words} + states.numeric_words;
        rows.previous_copy.assign(states.rows * width, 0);
        for (u64 row = 0; row < states.rows; ++row)
        {
            const u64* from = previous.row(row);
            u64* to = rows.previous_copy.data() + row * width;
            const u32 words = std::min(previous.words, states.words);
            std::copy_n(from, words, to);
            if (std::any_of(from + words, from + previous.words, [](u64 w) { return w != 0; }))
                throw nb::value_error(("mymyr: encoding: the previous state of row " + std::to_string(row) +
                                       " is wider than the states")
                                          .c_str());
            std::copy_n(from + previous.words, previous.numeric_words, to + states.words);
        }
        input.previous = {rows.previous_copy.data(), states.rows, states.words, width, states.numeric_words};
    }
    std::vector<i64> extents;
    u32 words = 0;
    input.previous_derived =
        rows.imports.words_nd(derived_arg, "previous_derived", {static_cast<i64>(states.rows)}, false, extents, words);
    input.previous_derived_stride = words;
}

void import_rows(ImportedRows& rows, const encoding::FlatEncoder& encoder, StatesLike state_arg, TaskIdsArg task_ids,
                 DerivedArg derived_arg, GoalsArg goals_arg, ActionsArg actions_arg, SubgoalsArg subgoals_arg,
                 HistoryArg history_arg)
{
    const rl::TaskTable& table = encoder.table();
    const i32* ids = import_state_rows(rows, table, state_arg, task_ids, !encoder.schema().has_horizon());
    const StateBatch& states = rows.states;

    encoding::EncodeInput& input = rows.input;
    input.states = states.view;
    input.slot_maps = rows.slot_maps.empty() ? nullptr : rows.slot_maps.data();
    input.task_ids = ids;
    std::vector<i64> extents;
    u32 derived_words = 0;
    input.derived = rows.imports.words_nd(derived_arg, "derived", {static_cast<i64>(states.view.rows)}, false, extents,
                                          derived_words);
    input.derived_stride = derived_words;
    if (!goals_arg.is_none())
        import_goals(rows.imports, goals_arg, states.view.rows, input, rows.goal_constants_copy);
    if (!subgoals_arg.is_none())
        import_subgoals(rows.imports, subgoals_arg, states.view.rows, input, rows.subgoal_constants_copy);
    if (!history_arg.is_none())
        import_history(rows.imports, rows.history_copies, history_arg, states.view.rows, input.history);

    if (!actions_arg.is_none())
    {
        const GivenActionRows given =
            is_host_expansion(actions_arg) ? GivenActionRows{} : given_action_rows(actions_arg);
        if (given.offsets.is_valid())
            import_action_rows(rows, given, states.view.rows, encoder.schema().reads_after(), table.numeric_words());
        else
            import_expansion(rows, actions_arg, table, states.view.rows, ids);
        if (!rows.actions_overflowed)
            input.actions = &rows.actions.view;
        else if (!encoder.schema().reads_actions())
            throw nb::value_error("mymyr: encoding: actions are given, but the schema has no action relations");
    }
}

/// Refuses given action rows that did not fit their expansion, where no capacity flag can report them.
void need_complete_actions(const ImportedRows& rows)
{
    if (rows.actions_overflowed)
        throw nb::value_error("mymyr: encoding: the expansion rows are not complete: the expansion overflowed its "
                              "capacity (its status bit 0)");
}

/// Runs `work(pool)` on the pool of a call (`pool=`, else one of the encoder's of `threads` members) with the GIL released.
template<class Work>
void run_on_pool(PyFlatEncoder& self, u32 threads, PoolArg pool_in, Work&& work)
{
    PyPool* held = pool_arg(pool_in);
    std::shared_ptr<ThreadPool> own;
    if (!held)
        own = self.acquire(threads == 0 ? hardware_threads() : threads);
    struct Release
    {
        PyFlatEncoder& self;
        std::shared_ptr<ThreadPool>& pool;
        ~Release()
        {
            if (pool)
                self.release(std::move(pool));
        }
    } give_back{self, own};
    nb::gil_scoped_release release;
    std::unique_lock<std::mutex> hold;
    if (held)
        hold = std::unique_lock(held->mutex);
    work(held ? *held->pool : *own);
}

/// Whether `value` gives rows in the ring form: a mymyr.encoding.RowRing, or an object with its count, head and dict of
/// fields (a recorder's mymyr.rl.Trace).
bool is_row_ring(nb::handle value)
{
    static const nb::handle ring = nb::object(nb::module_::import_("mymyr.encoding._spec").attr("RowRing")).release();
    if (PyObject_IsInstance(value.ptr(), ring.ptr()) == 1)
        return true;
    return nb::hasattr(value, "count") && nb::hasattr(value, "head") && nb::hasattr(value, "fields") &&
           nb::isinstance<nb::dict>(value.attr("fields"));
}

/// The rows input `k` of the definition (`input`) from its value in encode's `inputs`, into rows.spec_inputs[k].
class RowsImport
{
public:
    RowsImport(ImportedRows& rows, const encoding::SpecProgram::Input& input, u32 k, u64 graphs)
        : m_rows(rows), m_input(input), m_arrays(rows.spec_inputs[k]), m_fields(rows.spec_fields[k]),
          m_states(rows.spec_states[k]), m_graphs(static_cast<i64>(graphs)), m_columns(input.fields.size(), nb::none()),
          m_parts(input.fields.size())
    {
    }

    void read(nb::handle value)
    {
        nb::object count = nb::none(), head = nb::none(), offsets = nb::none(), first = nb::none();
        const auto control = [&](const nb::dict& d, const char* key, nb::object& out)
        {
            if (d.contains(key))
                out = nb::borrow(d[key]);
        };
        const usize F = m_input.fields.size();
        if (is_row_ring(value))
        {
            count = value.attr("count");
            head = value.attr("head");
            if (nb::hasattr(value, "first"))
                first = value.attr("first");
            name_columns(nb::borrow<nb::dict>(value.attr("fields")), true);
        }
        else if (nb::isinstance<nb::dict>(value))
        {
            const nb::dict d = nb::borrow<nb::dict>(value);
            control(d, "count", count);
            control(d, "head", head);
            control(d, "offsets", offsets);
            if (!has_column("first"))  // an older definition can have a column of that name
                control(d, "first", first);
            name_columns(d, false);
        }
        else if ((nb::isinstance<nb::tuple>(value) || nb::isinstance<nb::list>(value)) && nb::len(value) == 1 + F)
        {
            count = nb::borrow(value[0]);
            for (usize f = 0; f < F; ++f)
                m_columns[f] = nb::borrow(value[1 + f]);
        }
        if (count.is_none() == offsets.is_none())
            throw nb::type_error(
                ("mymyr: encoding: the input '" + m_input.name +
                 "' is rows: (count, *columns) with its columns in name order, {'count': count, '<column>': values, "
                 "...} with an optional 'head' and 'first', {'offsets': "
                 "offsets, '<column>': values, ...}, or a mymyr.encoding.RowRing or a mymyr.rl.Trace; count int32 [N], "
                 "offsets int32 [N + 1], a column [N, K, ...], or [offsets[N], ...] with offsets")
                    .c_str());
        m_ragged = !offsets.is_none();
        if (m_ragged)
            m_arrays.offsets = ints(offsets, "offsets", {m_graphs + 1});
        else
            m_arrays.count = ints(count, "count", {m_graphs});
        if (!head.is_none())
            m_arrays.head = ints(head, "head", {m_graphs});
        if (!first.is_none())
            m_arrays.first = ints(first, "first", {m_graphs});
        m_fields.assign(F, nullptr);
        for (usize f = 0; f < F; ++f)
            column(f);
        if (m_input.list_arity() != 0)
        {
            m_arrays.objects = m_fields[0];
            m_arrays.rows = static_cast<u64>(m_extent);
            return;
        }
        // rows without columns have no arrays: their counts are bounded by int32 alone
        m_arrays.items = F == 0 ? static_cast<u64>(std::numeric_limits<i32>::max()) : static_cast<u64>(m_extent);
        m_arrays.fields = F == 0 ? nullptr : m_fields.data();
        m_arrays.states = m_states.empty() ? nullptr : m_states.data();
    }

private:
    [[nodiscard]] bool has_column(std::string_view name) const
    { return std::ranges::any_of(m_input.fields, [&](const auto& f) { return f.name == name; }); }
    [[nodiscard]] std::string column_text(const std::string& column) const
    { return "mymyr: encoding: the column '" + column + "' of the input '" + m_input.name + "' "; }

    /// The arrays of the columns of `d`: by name, or by `<column>.<part>` for a column of several arrays.
    void name_columns(const nb::dict& d, bool columns_alone)
    {
        for (auto [key, item] : d)
        {
            const std::string name = nb::isinstance<nb::str>(key) ? nb::cast<std::string>(key) : std::string();
            if (!columns_alone && !has_column(name) &&
                (name == "count" || name == "head" || name == "offsets" || name == "first"))
                continue;
            const usize dot = name.find('.');
            const std::string_view column = std::string_view(name).substr(0, dot);
            const auto at = std::ranges::find_if(m_input.fields, [&](const auto& f) { return f.name == column; });
            if (at == m_input.fields.end())
                throw nb::value_error(("mymyr: encoding: the input '" + m_input.name + "' has no column " +
                                       nb::cast<std::string>(nb::repr(key)))
                                          .c_str());
            const usize f = static_cast<usize>(at - m_input.fields.begin());
            if (dot == std::string::npos)
                m_columns[f] = nb::borrow(item);
            else
                m_parts[f][nb::str(name.substr(dot + 1).c_str())] = item;
        }
    }

    const i32* ints(nb::handle array, const std::string& part, std::initializer_list<i64> shape,
                    std::vector<i64>* extents = nullptr)
    {
        return m_rows.imports.ints32(array, (m_input.name + "." + part).c_str(), shape,
                                     m_rows.spec_copies.emplace_back(), extents);
    }
    /// An int32 column with the trailing extents `tail` (-1: any).
    const i32* int_column(nb::handle array, const std::string& part, std::optional<i64> tail, i64* width = nullptr)
    {
        std::vector<i64> extents;
        const i32* data = nullptr;
        if (m_ragged)
            data = tail ? ints(array, part, {m_extent, *tail}, &extents) : ints(array, part, {m_extent}, &extents);
        else
            data = tail ? ints(array, part, {m_graphs, m_extent, *tail}, &extents)
                        : ints(array, part, {m_graphs, m_extent}, &extents);
        m_extent = extents[m_ragged ? 0 : 1];
        if (width)
            *width = extents.back();
        return data;
    }
    /// A column of words, `width` of them per row.
    const u64* word_column(nb::handle array, const std::string& part, u32& width)
    {
        std::vector<i64> lead;
        const std::string name = m_input.name + "." + part;
        const u64* data = m_ragged ? m_rows.imports.words_nd(array, name.c_str(), {m_extent}, false, lead, width)
                                   : m_rows.imports.words_nd(array, name.c_str(), {m_graphs, m_extent}, false, lead,
                                                             width);
        m_extent = lead[m_ragged ? 0 : 1];
        return data;
    }

    /// The arrays of column f, which has the parts `keys` of which the first `required` must be given: a dict of them,
    /// a tuple in this order, or the arrays given as `<column>.<part>`.
    std::vector<nb::object> parts(usize f, std::initializer_list<const char*> keys, usize required) const
    {
        const std::string& column = m_input.fields[f].name;
        const nb::object& value = m_columns[f];
        std::vector<nb::object> out(keys.size(), nb::none());
        const auto named = [&](const nb::dict& d)
        {
            for (auto [key, item] : d)
            {
                const auto at = std::ranges::find_if(keys, [&](const char* k)
                                                     { return nb::isinstance<nb::str>(key) &&
                                                              nb::cast<std::string>(key) == k; });
                if (at == keys.end())
                    throw nb::value_error(
                        (column_text(column) + "has no part " + nb::cast<std::string>(nb::repr(key))).c_str());
                out[static_cast<usize>(at - keys.begin())] = nb::borrow(item);
            }
        };
        if (nb::isinstance<nb::dict>(value))
            named(nb::borrow<nb::dict>(value));
        else if ((nb::isinstance<nb::tuple>(value) || nb::isinstance<nb::list>(value)) && nb::len(value) >= required &&
                 nb::len(value) <= keys.size())
            for (usize i = 0; i < nb::len(value); ++i)
                out[i] = nb::borrow(value[i]);
        named(m_parts[f]);
        for (usize i = 0; i < required; ++i)
            if (out[i].is_none())
                throw nb::value_error(
                    (column_text(column) + "is missing its '" + std::string(*(keys.begin() + i)) + "' array").c_str());
        return out;
    }

    void column(usize f)
    {
        const encoding::SpecProgram::Field& field = m_input.fields[f];
        const std::string& name = field.name;
        if (m_columns[f].is_none() && nb::len(m_parts[f]) == 0)
            throw nb::value_error(
                ("mymyr: encoding: the column '" + name + "' of the input '" + m_input.name + "' is missing").c_str());
        switch (field.type)
        {
        case encoding::FieldType::I32:
        case encoding::FieldType::Ref: m_fields[f] = int_column(m_columns[f], name, std::nullopt); return;
        case encoding::FieldType::Objects:
            m_fields[f] = int_column(m_columns[f], name, static_cast<i64>(field.arity));
            return;
        case encoding::FieldType::States: return states(f);
        case encoding::FieldType::SignedMasks: return masks(f);
        case encoding::FieldType::TaggedBinding:
        {
            const std::vector<nb::object> tagged = parts(f, {"schema", "binding"}, 2);
            m_arrays.schema = int_column(tagged[0], name + ".schema", std::nullopt);
            i64 width = 0;
            m_arrays.binding = int_column(tagged[1], name + ".binding", -1, &width);
            m_arrays.binding_width = static_cast<u32>(width);
            return;
        }
        }
    }

    void states(usize f)
    {
        const std::string& name = m_input.fields[f].name;
        if (m_columns[f].is_none())
            throw nb::value_error((column_text(name) + "is missing its words").c_str());
        nb::object derived = nb::none();
        for (auto [key, item] : m_parts[f])
        {
            if (nb::cast<std::string>(key) != "derived")
                throw nb::value_error(
                    (column_text(name) + "has no part " + nb::cast<std::string>(nb::repr(key))).c_str());
            derived = nb::borrow(item);
        }
        m_states.resize(m_input.fields.size());
        encoding::StateColumn& c = m_states[f];
        c.words = word_column(m_columns[f], name, c.width);
        c.stride = c.width;
        if (derived.is_none())
            return;
        c.derived = word_column(derived, name + ".derived", c.derived_width);
        c.derived_stride = c.derived_width;
    }

    void masks(usize f)
    {
        const std::string& name = m_input.fields[f].name;
        encoding::LayerInput& m = m_arrays.masks;
        const std::vector<nb::object> masks = parts(f, {"pos", "neg", "derived_pos", "derived_neg"}, 2);
        const auto pair = [&](const nb::object& pos, const nb::object& neg, const std::string& prefix, const u64*& p,
                              const u64*& n, u32& width, u64& stride)
        {
            p = word_column(pos, name + "." + prefix + "pos", width);
            u32 other = 0;
            n = word_column(neg, name + "." + prefix + "neg", other);
            if (other != width)
                throw nb::value_error((column_text(name) + "has " + (prefix.empty() ? "" : "derived ") +
                                       "masks of different widths")
                                          .c_str());
            stride = static_cast<u64>(m_extent) * width;
        };
        pair(masks[0], masks[1], "", m.pos, m.neg, m.words, m.stride);
        if (masks[2].is_none() != masks[3].is_none())
            throw nb::value_error((column_text(name) + "needs both derived masks or neither").c_str());
        if (!masks[2].is_none())
            pair(masks[2], masks[3], "derived_", m.derived_pos, m.derived_neg, m.derived_words, m.derived_stride);
    }

    ImportedRows& m_rows;
    const encoding::SpecProgram::Input& m_input;
    encoding::InputArrays& m_arrays;
    std::vector<const i32*>& m_fields;
    std::vector<encoding::StateColumn>& m_states;
    i64 m_graphs = 0;
    i64 m_extent = -1;  // the rows of a graph, or in the ragged form of all graphs
    bool m_ragged = false;
    std::vector<nb::object> m_columns;  // the value of each column
    std::vector<nb::dict> m_parts;      // the arrays given as <column>.<part>
};

/// The arrays of input `k` of the definition (`input`) from its value in encode's `inputs`, into rows.spec_inputs[k].
void import_spec_input(ImportedRows& rows, const encoding::SpecProgram::Input& input, u32 k, nb::handle value,
                       u64 graphs)
{
    if (input.kind == encoding::InputKind::Rows)
        return RowsImport(rows, input, k, graphs).read(value);
    encoding::InputArrays& a = rows.spec_inputs[k];
    std::vector<i64> lead;
    a.words =
        rows.imports.words_nd(value, input.name.c_str(), {static_cast<i64>(graphs)}, false, lead, a.width, &a.stride);
}

/// The inputs of a custom schema's definition from encode's `inputs` (a dict from an input handle or name to its
/// arrays) into rows.input; nothing for another schema (encode refuses inputs given to it).
void import_spec_inputs(ImportedRows& rows, const encoding::EncodingSchema& schema, const InputsArg& inputs)
{
    if (!schema.custom())
        return;
    const encoding::SpecProgram& program = *schema.spec();
    const u32 n = static_cast<u32>(program.inputs.size());
    rows.spec_inputs.assign(n, encoding::InputArrays{});
    rows.spec_fields.assign(n, {});
    rows.spec_states.assign(n, {});
    std::vector<u8> seen(n, 0);
    if (inputs)
        for (auto [key, value] : *inputs)
        {
            const u32 k = definition_index(schema, key, false, "inputs");
            if (seen[k]++)
                throw nb::value_error(
                    ("mymyr: encoding: inputs gives the input '" + program.inputs[k].name + "' twice").c_str());
            if (!value.is_none())
                import_spec_input(rows, program.inputs[k], k, value, rows.input.states.rows);
        }
    rows.input.inputs = n ? rows.spec_inputs.data() : nullptr;
    rows.input.num_inputs = n;
}

/// Makes `batch`, encoded with capacities, that of action rows which did not fit their expansion: every array and size
/// zero, with the capacity flag.
void clear_overflowed(PyFlatBatch& batch)
{
    encoding::FlatSizes sizes;
    sizes.overflow = encoding::k_overflow_capacity;
    encoding::ExtraSizes extra;
    extra.collections.assign(batch.extra.collections.size(), 0);
    const auto memory = [&](const rl::ArrayInfo& info) { return const_cast<void*>(batch.arrays->data(info)); };
    for (const rl::ArrayInfo& info : batch.arrays->arrays())
        std::memset(memory(info), 0, info.elements() * rl::dtype_bytes(info.dtype));
    if (const rl::ArrayInfo* words = batch.arrays->find("sizes"))
        encoding::write_size_words(static_cast<u64*>(memory(*words)), sizes, extra);
    batch.sizes = sizes;
    batch.extra = extra;
}

/// Encodes the imported rows on the pool of the call; `prepare(pool)` runs first (it may complete rows.input).
template<class Prepare>
PyFlatBatch run_encoding(PyFlatEncoder& self, ImportedRows& rows, Framework framework, u32 threads, PoolArg pool_in,
                         const std::optional<Capacities>& capacities, Prepare&& prepare)
{
    PyFlatBatch output;
    output.framework = framework;
    output.schema = self.encoder->schema_ptr();
    encoding::EncodeScratch& scratch = encoding::EncodeScratch::of_this_thread();
    run_on_pool(self, threads, pool_in,
                [&](ThreadPool& pool)
                {
                    prepare(pool);
                    if (capacities)
                    {
                        encoding::FlatSizes sizes;
                        const encoding::StaticShape* static_caps =
                            capacities->statics ? &*capacities->statics : nullptr;
                        output.arrays = self.encoder->encode_capacity(rows.input, capacities->batch, pool, scratch,
                                                                      sizes, static_caps, &output.extra,
                                                                      capacities->collections);
                        output.sizes = sizes;
                    }
                    else
                        output.arrays = self.encoder->encode(rows.input, pool, scratch);
                });
    if (rows.actions_overflowed)
        clear_overflowed(output);
    return output;
}

PyFlatBatch run_encoding(PyFlatEncoder& self, ImportedRows& rows, Framework framework, u32 threads, PoolArg pool_in,
                         const std::optional<Capacities>& capacities)
{
    return run_encoding(self, rows, framework, threads, pool_in, capacities, [](ThreadPool&) {});
}

/// What FlatBuffers::collections of reused buffers points at, and the size words of a custom schema's batch.
struct ReusedCollections
{
    std::vector<encoding::CollectionBuffers> buffers;
    std::vector<i32*> fields;
    u64* size_words = nullptr;
};

/// The destination arrays inside the bundle of `batch`, which must have been made by an encoder of `encoder`'s schema,
/// physical options and table for `caps` and `graphs` rows (ValueError otherwise). The bundle is written in place: the
/// batch was handed out as const, but its memory is the encoder's own block. A custom schema's collections go to
/// `kept`.
encoding::FlatBuffers reusable_buffers(const encoding::FlatEncoder& encoder, const PyFlatBatch& batch,
                                       const Capacities& caps, u64 graphs, ReusedCollections& kept)
{
    const encoding::EncodingSchema& schema = encoder.schema();
    auto refuse = [](const std::string& why) { throw nb::value_error(("mymyr: encoding: into " + why).c_str()); };
    if (!batch.sizes)
        refuse("must be a batch encoded with capacities");
    if (batch.schema->fingerprint() != schema.fingerprint() || batch.schema->num_relations() != schema.num_relations())
        refuse("is a batch of another schema");
    // the arrays' storage: a custom schema's fingerprint covers its definition, whatever its index type, layout and
    // stored arrays
    if (batch.schema->physical() != schema.physical())
        refuse("is a batch of other physical options (layout, index type, stored arrays) than this encoder's");
    // the task ids of the batch, and with shared statics its static blocks, are of the instances of its table
    if (batch.arrays->scalar("table_fingerprint") != std::bit_cast<i64>(encoder.table_fingerprint()))
        refuse("is a batch of another table");
    if (batch.arrays->scalar("num_graphs") != static_cast<i64>(graphs))
        refuse("has " + std::to_string(batch.arrays->scalar("num_graphs")) + " graphs, the call " + std::to_string(graphs));
    const encoding::BatchShape& shape = caps.batch;
    const encoding::StaticShape statics = caps.statics.value_or(encoding::StaticShape{});
    const u64 Rs = schema.shared_statics() ? schema.static_relations().size() : 0;
    encoding::FlatBuffers out;
    constexpr u64 any = std::numeric_limits<u64>::max();
    auto at = [&](const char* name, u64 elements) -> void*
    {
        const rl::ArrayInfo* info = batch.arrays->find(name);
        if (!info)
            return nullptr;
        if (elements != any && info->elements() != elements)
            refuse(std::string("has ") + std::to_string(info->elements()) + " entries in '" + name +
                   "', the capacities ask for " + std::to_string(elements));
        return const_cast<void*>(batch.arrays->data(*info));
    };
    out.task_ids = static_cast<i32*>(at("task_ids", any));
    out.num_objects = at("num_objects", any);
    out.entity_offsets = at("entity_offsets", any);
    out.entity_role = static_cast<u8*>(at("entity_role", shape.entities));
    out.entity_ref = at("entity_ref", shape.entities);
    out.relation_counts = at("relation_counts", any);
    out.relation_offsets = at("relation_offsets", any);
    out.relation_arg_offsets = at("relation_arg_offsets", any);
    out.relation_args = at("relation_args", shape.args);
    out.goal_complete = static_cast<u8*>(at("goal_complete", any));
    out.target_offsets = at("target_offsets", any);
    out.target_entity = at("target_entity", shape.targets);
    out.target_group = static_cast<u8*>(at("target_group", shape.targets));
    out.static_task_ids = static_cast<i32*>(at("static_task_ids", statics.instances));
    out.static_offsets = at("static_offsets", statics.instances * Rs + 1);
    out.static_arg_offsets = at("static_arg_offsets", statics.instances * Rs + 1);
    out.static_args = at("static_args", statics.args);
    out.static_relations = at("static_relations", any);
    out.history_offsets = at("history_offsets", any);
    out.history_entity = at("history_entity", shape.history);
    out.history_dt = static_cast<i32*>(at("history_dt", shape.history));
    out.node_offsets = at("node_offsets", any);
    const u64 nodes = encoding::simple_node_capacity(graphs, shape, schema.argumentless_relations());
    out.node_label = static_cast<i32*>(at("node_label", nodes));
    out.edge_offsets = at("edge_offsets", any);
    out.edge_index = at("edge_index", 2 * (2 * shape.args));
    out.edge_stride = 2 * shape.args;
    out.edge_label = static_cast<i32*>(at("edge_label", 2 * shape.args));
    out.numeric_values = at("numeric_values", shape.numeric);
    out.node_value = static_cast<f32*>(at("node_value", nodes));
    if (const encoding::SpecProgram* program = schema.custom() ? schema.spec().get() : nullptr)
    {
        const usize C = program->collections.size();
        usize fields = 0;
        for (const encoding::SpecProgram::Collection& c : program->collections)
            fields += c.fields.size();
        kept.buffers.assign(C, encoding::CollectionBuffers{});
        kept.fields.assign(fields, nullptr);
        usize f = 0;
        for (usize k = 0; k < C; ++k)
        {
            const encoding::SpecProgram::CollectionArrays arrays = program->collections[k].arrays();
            encoding::CollectionBuffers& buffers = kept.buffers[k];
            buffers.offsets = at(arrays.offsets.c_str(), graphs + 1);
            buffers.entity = at(arrays.entity.c_str(), caps.collections[k]);
            buffers.fields = kept.fields.data() + f;
            for (const std::string& field : arrays.fields)
                kept.fields[f++] = static_cast<i32*>(at(field.c_str(), caps.collections[k]));
        }
        out.collections = C ? kept.buffers.data() : nullptr;
        kept.size_words = static_cast<u64*>(at("sizes", 6 + C));
    }
    return out;
}

/// Encodes the imported rows into the arrays of `batch` (a batch of the same schema, table, rows and capacities), as
/// encode_capacity does into a new one: the entries past the sizes are zero, and a batch that does not fit is all zero.
void encode_into_batch(PyFlatEncoder& self, ImportedRows& rows, u32 threads, PoolArg pool_in, const Capacities& caps,
                       PyFlatBatch& batch)
{
    const encoding::FlatEncoder& encoder = *self.encoder;
    ReusedCollections kept;
    const encoding::FlatBuffers out = reusable_buffers(encoder, batch, caps, rows.input.states.rows, kept);
    const encoding::StaticShape* static_caps = caps.statics ? &*caps.statics : nullptr;
    encoding::EncodeScratch& scratch = encoding::EncodeScratch::of_this_thread();
    encoding::FlatSizes sizes;
    encoding::ExtraSizes extra;
    run_on_pool(self, threads, pool_in,
                [&](ThreadPool& pool)
                {
                    sizes = encoder.encode_into(rows.input, caps.batch, out, pool, scratch, static_caps, &extra,
                                                caps.collections);
                });
    if (sizes.overflowed())
        for (const rl::ArrayInfo& info : batch.arrays->arrays())
            std::memset(const_cast<void*>(batch.arrays->data(info)), 0, info.elements() * rl::dtype_bytes(info.dtype));
    else
        encoder.clear_capacity_tails(out, sizes, extra, rows.input.states.rows, caps.batch,
                                     caps.statics.value_or(encoding::StaticShape{}), caps.collections);
    if (kept.size_words)
        encoding::write_size_words(kept.size_words, sizes, extra);
    batch.sizes = sizes;
    batch.extra = extra;
    if (rows.actions_overflowed)
        clear_overflowed(batch);
}

/// A NumPy array, which is never on the device: the check that keeps host encodes at their cost.
bool is_numpy_array(nb::handle value)
{
    static const nb::handle ndarray = nb::object(nb::module_::import_("numpy").attr("ndarray")).release();
    return value.type().ptr() == ndarray.ptr();
}

/// An array object that lives in CUDA memory: DLPack's device, or a __cuda_array_interface__.
bool is_device_array(nb::handle value)
{
    const PyTypeObject* type = Py_TYPE(value.ptr());
    if (value.is_none() || type == &PyList_Type || type == &PyTuple_Type || type == &PyLong_Type ||
        is_numpy_array(value) || type == reinterpret_cast<PyTypeObject*>(nb::type<PyState>().ptr()))
        return false;
    const nb::handle cls = value.type();
    if (PyObject_HasAttrString(cls.ptr(), "__dlpack_device__"))
        return is_cuda_array(value);
    return PyObject_HasAttrString(cls.ptr(), "__cuda_array_interface__") ||
           PyObject_HasAttrString(value.ptr(), "__cuda_array_interface__");
}

/// Whether an argument of `encode` is a CUDA device array; with `masks`, a tuple of masks (the goals, the subgoal layers
/// or the history) of which one is.
bool on_device(nb::handle value, bool masks = false)
{
    if (!masks)
        return is_device_array(value);
    if (nb::isinstance<nb::tuple>(value) || nb::isinstance<nb::list>(value))
        for (nb::handle item : value)
            if (is_device_array(item))
                return true;
    return false;
}

/// The value of each input of a custom schema's definition in `inputs` (by handle or name; null: none), None for one it
/// does not give, in definition order. `required`: a required input that it does not give raises ValueError.
nb::list definition_inputs(const encoding::EncodingSchema& schema, const nb::dict* inputs, bool required)
{
    const std::vector<encoding::SpecProgram::Input>& program = schema.spec()->inputs;
    nb::list list;
    for (usize k = 0; k < program.size(); ++k)
        list.append(nb::none());
    if (inputs)
        for (auto [key, value] : *inputs)
        {
            const u32 k = definition_index(schema, key, false, "inputs");
            if (!list[k].is_none())
                throw nb::value_error(
                    ("mymyr: encoding: inputs gives the input '" + program[k].name + "' twice").c_str());
            list[k] = value;
        }
    for (usize k = 0; required && k < program.size(); ++k)
        if (list[k].is_none() && !program[k].optional)
            throw nb::value_error(
                ("mymyr: encoding: the input '" + program[k].name + "' is required: the call does not give it").c_str());
    return list;
}

/// Refuses a call without the previous states that the schema compares with, and one with previous states for no use.
void need_previous(const encoding::EncodingSchema& schema, bool given, bool derived)
{
    if (schema.reads_previous() && !given)
        throw nb::value_error("mymyr: encoding: this schema compares with a previous state: pass previous=, at the "
                              "first state of an episode the states themselves");
    if (!schema.reads_previous() && (given || derived))
        throw nb::value_error("mymyr: encoding: previous states are given, but no part of the goals in the schema "
                              "compares with them (goal_derivations, nodes and targets name no added or kept part)");
}

/// Replaces the groups of inputs (`{"tree": {"nodes": ..., "edges": ...}}`, a HorizonView) by the inputs of their
/// names, and takes the states and task ids of a call without `states` from its tree
/// (mymyr.encoding._spec.call_inputs).
void resolve_input_groups(const encoding::EncodingSchema& schema, StatesLike& states, TaskIdsArg& task_ids,
                          InputsArg& inputs)
{
    const auto names_group = [&](nb::handle key)
    {
        if (!nb::isinstance<nb::str>(key))
            return false;
        const std::string prefix = nb::cast<std::string>(key) + ".";
        return std::ranges::any_of(schema.spec()->inputs, [&](const auto& in) { return in.name.starts_with(prefix); });
    };
    bool groups = false;
    if (inputs && schema.custom())
        for (auto [key, value] : *inputs)
            groups = groups || names_group(key);
    if (!groups)
    {
        if (states.is_none())
            throw nb::type_error(
                "mymyr: encoding: the call needs the states of its rows (only a tree supplies its own)");
        return;
    }
    std::vector<std::string> names;
    for (const encoding::SpecProgram::Input& in : schema.spec()->inputs)
        names.push_back(in.name);
    const nb::object out =
        nb::module_::import_("mymyr.encoding._spec").attr("call_inputs")(states, task_ids, *inputs, names);
    states = StatesLike(nb::object(out[0]));
    task_ids = TaskIdsArg(nb::object(out[1]));
    inputs = nb::cast<InputsArg>(nb::object(out[2]));
}

/// The rows of a call that has device arrays are encoded on the device (mymyr.encoding._device).
Arg<ann::EncodingBatch> encode(PyFlatEncoder& self, StatesLike state_arg, TaskIdsArg task_ids, DerivedArg derived_arg,
                               GoalsArg goals_arg, ActionsArg actions_arg, SubgoalsArg subgoals_arg,
                               HistoryArg history_arg, Arg<ann::Framework> framework, IntArg threads_in,
                               PoolArg pool_in, CapacitiesArg capacities_in, Arg<PyFlatBatch> into,
                               InputsArg inputs, StatesLike previous_arg, DerivedArg previous_derived_arg)
{
    resolve_input_groups(self.encoder->schema(), state_arg, task_ids, inputs);
    const u32 threads = threads_arg(threads_in);
    need_previous(self.encoder->schema(), !previous_arg.is_none(), !previous_derived_arg.is_none());
    if (inputs && inputs->size() != 0 && !self.encoder->schema().custom())
        throw nb::value_error(
            "mymyr: encoding: inputs are given, but the encoder's schema binds no relation definition with inputs");
    if (on_device(state_arg) || on_device(task_ids) || on_device(derived_arg) || on_device(goals_arg, true) ||
        on_device(subgoals_arg, true) || on_device(history_arg, true) || on_device(previous_arg) ||
        on_device(previous_derived_arg))
    {
        if (!into.is_none())
            throw nb::value_error("mymyr: encoding: into is for rows in host memory");
        // the definition's inputs by index (None: not given) and the collections' capacities in definition order
        const encoding::EncodingSchema& schema = self.encoder->schema();
        nb::object device_inputs = nb::none();
        if (schema.custom())
        {
            const nb::dict given = inputs ? nb::dict(*inputs) : nb::dict();
            device_inputs = definition_inputs(schema, &given, false);
        }
        nb::object device_capacities = nb::none();
        if (capacities_in)
        {
            nb::dict copy;
            for (auto [key, item] : *capacities_in)
                copy[key] = item;
            if (schema.custom() && !schema.spec()->collections.empty())
                copy["collections"] = nb::cast(capacities_of(*capacities_in, schema).collections);
            device_capacities = copy;
        }
        return Arg<ann::EncodingBatch>(
            nb::module_::import_("mymyr.encoding._device")
                .attr("encode")(nb::find(&self), state_arg, task_ids, derived_arg, goals_arg, actions_arg,
                                subgoals_arg, history_arg, framework, threads_in, pool_in, device_capacities,
                                nb::arg("inputs") = device_inputs, nb::arg("previous") = previous_arg,
                                nb::arg("previous_derived") = previous_derived_arg));
    }
    const std::optional<Capacities> capacities =
        capacities_in ? std::optional(capacities_of(*capacities_in, self.encoder->schema()))
                      : std::nullopt;
    ImportedRows rows;
    import_rows(rows, *self.encoder, state_arg, task_ids, derived_arg, goals_arg, actions_arg, subgoals_arg,
                history_arg);
    if (!previous_arg.is_none())
        import_previous(rows, *self.encoder, previous_arg, previous_derived_arg);
    import_spec_inputs(rows, self.encoder->schema(), inputs);
    if (!capacities)
        need_complete_actions(rows);
    if (!into.is_none())
    {
        if (!nb::isinstance<PyFlatBatch>(into))
            throw nb::type_error("mymyr: encoding: into must be a FlatBatch");
        if (!capacities)
            throw nb::value_error("mymyr: encoding: into needs capacities");
        auto& batch = nb::cast<PyFlatBatch&>(into);
        encode_into_batch(self, rows, threads, pool_in, *capacities, batch);
        nb::object earlier;  // the rows of the batch's earlier encoding, released after the lock
        {
            nb::ft_object_guard guard(into);
            earlier = std::move(batch.action_rows);
        }
        return Arg<ann::EncodingBatch>(into);
    }
    return Arg<ann::EncodingBatch>(
        nb::cast(run_encoding(self, rows, parse_framework(framework, state_arg), threads, pool_in, capacities)));
}

/// The nodes and edges of a horizon batch, imported from the attributes of `view` (see HorizonView): the node rows go to
/// rows.states, the offsets and edges are read where they are or converted into the copies held by `rows`.
void import_horizon(ImportedRows& rows, const encoding::FlatEncoder& encoder, nb::handle view, DerivedArg derived_arg,
                    GoalsArg goals_arg, SubgoalsArg subgoals_arg)
{
    auto field = [&](const char* name)
    {
        if (!PyObject_HasAttrString(view.ptr(), name))
            throw nb::attribute_error(
                (std::string("mymyr: encoding: the horizon view has no attribute '") + name +
                 "' (nodes, node_offsets, edge_offsets, edge_src, edge_dst, edge_schema, edge_binding, task_ids)")
                    .c_str());
        return nb::getattr(view, name);
    };
    const nb::object nodes = field("nodes");
    rows.states = import_states(nodes, packed_words(nodes));
    const StateBatch& states = rows.states;
    const rl::TaskTable& table = encoder.table();
    encoding::HorizonInput& horizon = rows.input.horizon;
    horizon.nodes = states.view;

    rows.horizon_copies.resize(7);
    std::vector<i64> extent;
    const nb::object node_offsets = field("node_offsets");
    if (node_offsets.is_none())
        throw nb::type_error("mymyr: encoding: node_offsets must be an array, not None");
    horizon.node_offsets = rows.imports.ints32(node_offsets, "node_offsets", {-1}, rows.horizon_copies[0], &extent);
    if (extent[0] < 1)
        throw nb::value_error("mymyr: encoding: node_offsets must have G + 1 entries (G graphs)");
    horizon.graphs = static_cast<u64>(extent[0] - 1);
    const nb::object edge_offsets = field("edge_offsets");
    if (edge_offsets.is_none())
        throw nb::type_error("mymyr: encoding: edge_offsets must be an array, not None");
    horizon.edge_offsets = rows.imports.ints32(edge_offsets, "edge_offsets", {-1}, rows.horizon_copies[1], &extent);
    if (static_cast<u64>(extent[0]) != horizon.graphs + 1)
        throw nb::value_error(("mymyr: encoding: edge_offsets must have G + 1 = " + std::to_string(horizon.graphs + 1) +
                               " entries (one more than graphs), got " + std::to_string(extent[0]))
                                  .c_str());
    const nb::object edge_src = field("edge_src");
    horizon.edge_src = rows.imports.ints32(edge_src, "edge_src", {-1}, rows.horizon_copies[2]);
    horizon.edge_dst = rows.imports.ints32(field("edge_dst"), "edge_dst", {-1}, rows.horizon_copies[3]);
    // the edge arrays share one extent E
    const i64 edges = horizon.edge_offsets[horizon.graphs];
    for (const char* name : {"edge_src", "edge_dst", "edge_schema"})
    {
        const nb::object a = field(name);
        if (!a.is_none() && nb::len(a) != static_cast<usize>(edges))
            throw nb::value_error((std::string("mymyr: encoding: ") + name + " has " + std::to_string(nb::len(a)) +
                                   " entries, edge_offsets ends at " + std::to_string(edges))
                                      .c_str());
    }
    horizon.edge_schema = rows.imports.ints32(field("edge_schema"), "edge_schema", {-1}, rows.horizon_copies[4]);
    std::vector<i64> binding_extent;
    horizon.edge_binding =
        rows.imports.ints32(field("edge_binding"), "edge_binding", {-1, -1}, rows.edge_binding_copy, &binding_extent);
    if (horizon.edge_binding)
    {
        if (binding_extent[0] != edges)
            throw nb::value_error(("mymyr: encoding: edge_binding has " + std::to_string(binding_extent[0]) +
                                   " rows, edge_offsets ends at " + std::to_string(edges))
                                      .c_str());
        horizon.label_width = static_cast<u32>(binding_extent[1]);
    }

    const nb::object parent_offsets = nb::getattr(view, "parent_offsets", nb::none());
    const nb::object parent_edges = nb::getattr(view, "parent_edges", nb::none());
    if (parent_offsets.is_none() != parent_edges.is_none())
        throw nb::value_error("mymyr: encoding: canonical parent pairs need both parent_offsets and parent_edges");
    if (!parent_offsets.is_none())
    {
        horizon.parent_offsets = rows.imports.ints32(parent_offsets, "parent_offsets", {-1}, rows.horizon_copies[5], &extent);
        if (static_cast<u64>(extent[0]) != horizon.graphs + 1)
            throw nb::value_error("mymyr: encoding: parent_offsets must have G + 1 entries");
        horizon.parent_edges = rows.imports.ints32(parent_edges, "parent_edges", {-1}, rows.horizon_copies[6], &extent);
        horizon.parent_pairs = static_cast<u64>(extent[0]);
    }

    const i32* ids = import_task_ids(field("task_ids"), horizon.graphs, table.size(), rows.ids_copy, rows.ids_keep);
    if (horizon.graphs && table.size() > 1 && !ids)
        throw nb::value_error("mymyr: encoding: task_ids are required for a multi-instance table");
    rows.input.task_ids = ids;
    // States given as objects belong to the task of their graph (the encoder reports offsets that are not valid)
    if (!states.owner_tasks.empty())
        for (u64 g = 0; g < horizon.graphs; ++g)
        {
            const i64 first = horizon.node_offsets[g], last = horizon.node_offsets[g + 1];
            if (first < 0 || last < first || static_cast<u64>(last) > states.owner_tasks.size())
                break;
            const u32 instance = ids ? static_cast<u32>(ids[g]) : 0;
            const Task& expected = *table.task(instance);
            for (i64 node = first; node < last; ++node)
            {
                const Task& given = *states.owner_tasks[static_cast<usize>(node)];
                if (given.uid() == expected.uid() ||
                    (given.fingerprint() == expected.fingerprint() &&
                     given.encoding_fingerprint() == expected.encoding_fingerprint()))
                    continue;
                throw nb::value_error(("mymyr: encoding: node " + std::to_string(node - first) + " of graph " +
                                       std::to_string(g) + " is not a state of instance " + std::to_string(instance) +
                                       " of the table (its task id): its task differs in fingerprint or atom encoding")
                                          .c_str());
            }
        }

    encoding::EncodeInput& input = rows.input;
    u32 derived_words = 0;
    std::vector<i64> lead;
    input.derived = rows.imports.words_nd(derived_arg, "derived", {static_cast<i64>(states.view.rows)}, false, lead,
                                          derived_words);
    input.derived_stride = derived_words;
    if (!goals_arg.is_none())
        import_goals(rows.imports, goals_arg, horizon.graphs, input, rows.goal_constants_copy);
    if (!subgoals_arg.is_none())
        import_subgoals(rows.imports, subgoals_arg, horizon.graphs, input, rows.subgoal_constants_copy);
}

Arg<ann::EncodingBatch> encode_horizon(PyFlatHorizonEncoder& self, Arg<ann::EncodingHorizonView> view, DerivedArg derived_arg,
                           GoalsArg goals_arg, SubgoalsArg subgoals_arg, Arg<ann::Framework> framework,
                           IntArg threads_in, PoolArg pool_in, CapacitiesArg capacities_in)
{
    const u32 threads = threads_arg(threads_in);
    const std::optional<Capacities> capacities =
        capacities_in ? std::optional(capacities_of(*capacities_in, self.encoder->schema()))
                      : std::nullopt;
    ImportedRows rows;
    if (on_device(nb::getattr(view, "nodes")))
        return Arg<ann::EncodingBatch>(nb::module_::import_("mymyr.encoding._device_horizon")
            .attr("encode_horizon")(nb::find(&self), view, derived_arg, goals_arg, subgoals_arg, framework,
                                    threads_in, pool_in, capacities_in ? nb::object(*capacities_in) : nb::none()));
    import_horizon(rows, *self.encoder, view, derived_arg, goals_arg, subgoals_arg);
    return Arg<ann::EncodingBatch>(nb::cast(run_encoding(self, rows,
        parse_framework(framework, nb::getattr(view, "nodes")), threads, pool_in, capacities)));
}

/// The expansion of the parent rows of a transition encoding, made here: the successors of every row with their labels
/// (and their derived words, when `want_derived`).
struct OwnExpansion
{
    rl::Expansion view;
    std::vector<u64> succ, derived;
    std::vector<i32> schema, binding, offsets;

    void expand(const rl::TaskTable& table, rl::StateBatchView parents, const i32* ids, bool want_derived, ThreadPool& pool)
    {
        thread_local rl::ExpandScratch scratch;
        rl::Expansion& out = view;
        out = {};
        out.words = parents.words;
        out.label_width = table.label_width();
        out.derived_words = want_derived ? table.derived_words() : 0;
        out.capacity = std::max<u64>(64, parents.rows * 8);
        offsets.assign(parents.rows + 1, 0);
        for (;;)
        {
            succ.resize(out.capacity * out.words);
            schema.resize(out.capacity);
            binding.resize(out.capacity * out.label_width);
            derived.resize(out.capacity * out.derived_words);
            out.succ = succ.data();
            out.schema = schema.data();
            out.binding = binding.data();
            out.derived = out.derived_words ? derived.data() : nullptr;
            out.offsets = offsets.data();
            rl::expand(table, parents, ids, out, rl::ExpandOptions{}, pool, scratch);
            if (out.words_needed > out.words)
                throw std::invalid_argument("mymyr: encoding: a successor needs " + std::to_string(out.words_needed) +
                                            " state words, the rows have " + std::to_string(out.words));
            if (out.total <= out.capacity)
                return;
            out.capacity = out.total;
        }
    }
};

template<class Py>
Arg<ann::EncodingBatch> encode_transitions(Py& self, StatesLike state_arg, TaskIdsArg task_ids, DerivedArg derived_arg,
                               GoalsArg goals_arg, ActionsArg actions_arg, SubgoalsArg subgoals_arg,
                               Arg<ann::Framework> framework, IntArg threads_in, PoolArg pool_in,
                               CapacitiesArg capacities_in)
{
    if (on_device(state_arg))
        return Arg<ann::EncodingBatch>(nb::module_::import_("mymyr.encoding._device_horizon")
            .attr("encode_transitions")(nb::find(&self), state_arg, task_ids, derived_arg, goals_arg, actions_arg,
                                        subgoals_arg, framework, threads_in, pool_in,
                                        capacities_in ? nb::object(*capacities_in) : nb::none()));
    if (actions_arg.is_none()) // expanded here
        self.encoder->table().require_deterministic(
            nb::cast<std::string>(nb::find(&self).type().attr("__name__")) + ".encode");
    const u32 threads = threads_arg(threads_in);
    const std::optional<Capacities> capacities =
        capacities_in ? std::optional(capacities_of(*capacities_in, self.encoder->schema()))
                      : std::nullopt;
    ImportedRows rows;
    import_rows(rows, *self.encoder, state_arg, task_ids, derived_arg, goals_arg, actions_arg, subgoals_arg, nb::none());
    need_complete_actions(rows);
    encoding::EncodeInput& input = rows.input;
    const rl::StateBatchView parents = input.states;
    const u64* parent_derived = input.derived;
    const u64 parent_derived_stride = input.derived_stride;
    const i32* ids = input.task_ids;
    const rl::Expansion* given = actions_arg.is_none() ? nullptr : &rows.actions.view;
    if (given && parent_derived && !given->derived)
        throw nb::value_error(
            "mymyr: encoding: derived needs successors that hold their derived atoms: expand with derived=True, or give "
            "no derived (they are evaluated here)");
    input.actions = nullptr;

    OwnExpansion own;
    encoding::HorizonGraphs graphs;
    return Arg<ann::EncodingBatch>(nb::cast(run_encoding(
        self, rows, parse_framework(framework, state_arg), threads, pool_in, capacities,
        [&](ThreadPool& pool)
        {
            const rl::TaskTable& table = self.encoder->table();
            if (!given)
                own.expand(table, parents, ids, parent_derived != nullptr, pool);
            graphs = encoding::transition_graphs(table, parents, ids, given ? *given : own.view, parent_derived,
                                                 parent_derived_stride);
            input.states = {};
            input.horizon = graphs.input();
            input.derived = graphs.derived.empty() ? nullptr : graphs.derived.data();
            input.derived_stride = graphs.derived_words;
        })));
}

constexpr std::pair<const char*, const char*> k_batch_arrays[] = {
    {"task_ids", "int32 [G]: the instance of each graph."},
    {"num_objects", "index [G]: the objects of each graph's instance (the auxiliary entity is not counted)."},
    {"entity_offsets",
     "index [G + 1]: graph g's entities are [entity_offsets[g], entity_offsets[g + 1]); entity ids are batch-global."},
    {"entity_role",
     "uint8 [E]: the role of each entity, an index into entity_role_names. Absent when the entity arrays are implicit "
     "(FlatBatch.implicit_entities)."},
    {"entity_ref",
     "index [E]: an object's instance-local id; a goal or subgoal entity's literal key, 16 * slot + 4 * level + 2 * "
     "derived + negative, the slot that of its atom among the instance's fluent or derived atoms (a literal of fixed "
     "truth: -2 - its row among the literals of fixed truth of its graph and level), or, with goal_node_in='plain', "
     "its tuple (its index among the graph's tuples in graph-major order); a history entity's tuple; "
     "an action entity's canonical successor index: its first row among its "
     "graph's rows of the expansion given as `actions` (the expansion row is actions.offsets[g] + entity_ref), or that "
     "row's actions.index for an expansion with drop_noops; a history step's index among the valid "
     "steps of its row (step entity_ref of the row's `history`); a predicate virtual node's key (the id of its "
     "predicate's state relation); -1 for the auxiliary entity. The same in both layouts. Absent when implicit."},
    {"relation_counts",
     "index [G, R]: the tuples of each (graph, relation) cell, indexed (g, r) in both layouts. Absent with "
     "emit_counts=False."},
    {"relation_offsets",
     "index [G * R + 1]: cell (g, r) is the segment s = g * R + r (layout 'graph') or r * G + g (layout "
     "'relation') and holds the tuples [relation_offsets[s], relation_offsets[s + 1])."},
    {"relation_arg_offsets", "index [G * R + 1]: the same offsets into relation_args."},
    {"relation_args", "index [A]: the entities of the tuples, tuple after tuple, `arity` per tuple of the relation."},
    {"goal_complete",
     "uint8 [G]: 1 iff the goal relations of the graph hold its whole goal: its instance's goal when every conjunct could "
     "be expanded into literals (Task.encoding_goal_complete) and no literal whose truth a state can change was left "
     "out by the options (a nullary literal with nullary='omit'), always for a goal given with `goals`. Absent when the "
     "schema has no goal relations."},
    {"target_offsets",
     "index [G + 1]: graph g's targets are [target_offsets[g], target_offsets[g + 1]). Absent without `targets`."},
    {"target_entity",
     "index [T]: the entity of each target (goal, subgoal, action, then history target entities), graph after graph in "
     "entity order. Absent like target_offsets."},
    {"target_group",
     "uint8 [T]: the group of each target, an index into target_group_names (0: goal, 1: subgoal, 2: action, 3: "
     "history, 4: state; 5 to 10: the goals that are satisfied, unsatisfied, added_satisfied, added_unsatisfied, "
     "kept_satisfied, kept_unsatisfied; 11 to 16: the subgoals likewise). "
     "Absent like target_offsets."},
    {"history_offsets",
     "index [G + 1]: graph g's history steps are [history_offsets[g], history_offsets[g + 1]). Absent without "
     "history."},
    {"history_entity",
     "index [S]: the entity of each history step, graph after graph in step order (oldest first). Absent like "
     "history_offsets."},
    {"history_dt", "int32 [S]: the dt of each history step. Absent like history_offsets."},
    {"node_offsets",
     "index [G + 1]: graph g's Simple nodes are [node_offsets[g], node_offsets[g + 1]): its entities in entity order, "
     "then one node per tuple in graph-major tuple order. Absent without the Simple output."},
    {"node_label",
     "int32 [V]: the label of each Simple node: an entity's role, K + r for an atom of relation r, K the entity roles "
     "(K + R + j for the j-th constant with constant_labels); schema.simple_label_names names them. Absent like "
     "node_offsets."},
    {"edge_offsets",
     "index [G + 1]: graph g's Simple edges are [edge_offsets[g], edge_offsets[g + 1]): all its forward edges in (tuple, "
     "position) order, then all its reverse edges in the same order. Absent like node_offsets."},
    {"edge_index",
     "index [2, E]: row 0 the source and row 1 the target node of each Simple edge (batch-global node ids): the entity "
     "to its atom (forward) and the atom to its entity (reverse). Absent like node_offsets."},
    {"edge_label",
     "int32 [E]: the label of each Simple edge: k for the forward edge of position k, K + k for its reverse, K the "
     "largest arity of a relation; schema.simple_edge_label_names names them. Absent like node_offsets."},
    {"numeric_values",
     "float32 or float64 [T_num] (options numeric_dtype): the value of each numeric tuple (the tuples of the `[num]f` "
     "relations), in the order in which the numeric tuples appear in relation_args: graph after graph in layout "
     "'graph', relation after relation in layout 'relation'. NaN for a function term without a value. Absent without "
     "numeric relations or the 'relations' output."},
    {"node_value",
     "float32 [V]: the value of each numeric atom node of the Simple graph (NaN: no value), 0 for every other node. Absent "
     "without numeric relations or the 'simple' output."},
    {"static_task_ids",
     "int32 [I_b]: the instances whose static blocks the batch holds (the distinct instances of its graphs), ascending. "
     "Present with statics='shared' only."},
    {"static_offsets",
     "index [I_b * R_s + 1]: the tuples of static relation k (k-th of static_relations) in the block of the b-th "
     "instance are the segment b * R_s + k: [static_offsets[b * R_s + k], static_offsets[b * R_s + k + 1]). Present "
     "with statics='shared' only."},
    {"static_arg_offsets", "index [I_b * R_s + 1]: the same offsets into static_args."},
    {"static_args",
     "index [A_s]: the entities of the static tuples, tuple after tuple, `arity` per tuple of the relation, in "
     "graph-local ids: an object is its instance-local id, the auxiliary entity is num_objects, and the predicate slot "
     "of a predicate relation (predicate_virtual_nodes) holds the predicate's key, the entity_ref of its virtual "
     "node. Add entity_offsets[g] to the ids of every graph g that uses the block of task_ids[g]."},
    {"static_relations",
     "index [R_s]: the relation ids of the static relations, ascending; the k-th is the relation of segment k of every "
     "block."},
};

// ------------------------------------------------------------------------------------------------ streams

using IndicesArg = Arg<std::variant<ann::ArrayLike, nb::typed<nb::sequence, int>, int>>;
using Int64Array = nb::ndarray<nb::numpy, i64, nb::ndim<1>>;

Int64Array int64_array(std::vector<i64> values)
{
    auto* owner = new std::vector<i64>(std::move(values));
    nb::capsule capsule(owner, [](void* p) noexcept { delete static_cast<std::vector<i64>*>(p); });
    const usize shape[1] = {owner->size()};
    return Int64Array(owner->data(), 1, shape, capsule);
}

/// The indices of a call: an int, an integer array or a sequence of ints.
std::vector<i64> index_list(nb::handle obj)
{
    if (nb::isinstance<nb::int_>(obj))
        return {int_arg<i64>(obj, "index")};
    // a contiguous int64 array is copied as it is; any other array or sequence is read item by item
    using Array = nb::ndarray<const i64, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    Array array;
    if (dl::import_ndarray(obj, array, false))
        return std::vector<i64>(array.data(), array.data() + array.shape(0));
    if (nb::isinstance<nb::str>(obj) || !nb::isinstance<nb::sequence>(obj))
        throw nb::type_error("mymyr: encoding: indices must be an int, a sequence of ints or an integer array");
    std::vector<i64> out;
    for (nb::handle item : obj)
        out.push_back(int_arg<i64>(item, "index"));
    return out;
}

// ------------------------------------------------------------------------------------------------ horizon graphs

template<class T>
nb::object numpy_array(std::vector<T> values, std::initializer_list<usize> shape)
{
    auto* owner = new std::vector<T>(std::move(values));
    nb::capsule capsule(owner, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    const std::vector<usize> dims(shape);
    return nb::cast(nb::ndarray<nb::numpy, T>(owner->data(), dims.size(), dims.data(), capsule));
}

/// The arrays of the horizon graphs as the attributes of a HorizonView.
ResultDict horizon_view_arrays(encoding::HorizonGraphs&& graphs)
{
    const usize graph_count = graphs.graphs(), rows = graphs.num_nodes(), edges = graphs.num_edges();
    nb::dict out;
    out["nodes"] = numpy_array<u64>(std::move(graphs.nodes), {rows, graphs.words});
    out["node_offsets"] = numpy_array<i32>(std::move(graphs.node_offsets), {graph_count + 1});
    out["edge_offsets"] = numpy_array<i32>(std::move(graphs.edge_offsets), {graph_count + 1});
    out["edge_src"] = numpy_array<i32>(std::move(graphs.edge_src), {edges});
    out["edge_dst"] = numpy_array<i32>(std::move(graphs.edge_dst), {edges});
    out["edge_schema"] = numpy_array<i32>(std::move(graphs.edge_schema), {edges});
    out["edge_binding"] = numpy_array<i32>(std::move(graphs.edge_binding), {edges, graphs.label_width});
    out["task_ids"] = numpy_array<i32>(std::move(graphs.task_ids), {graph_count});
    out["truncated"] = numpy_array<u8>(std::move(graphs.truncated), {graph_count});
    const usize pairs = graphs.parent_edges.size();
    out["parent_offsets"] = numpy_array<i32>(std::move(graphs.parent_offsets), {graph_count + 1});
    out["parent_edges"] = numpy_array<i32>(std::move(graphs.parent_edges), {pairs});
    return ResultDict(out);
}

encoding::HorizonBuild build_options(IntArg depth, Arg<std::optional<std::uint64_t>> max_nodes, bool truncate, bool merge)
{
    encoding::HorizonBuild options;
    options.depth = int_arg<u32>(depth, "depth", 0, 1u << 20);
    if (const auto limit = opt_int_arg<u64>(max_nodes, "max_nodes", 1))
        options.max_nodes = *limit;
    options.truncate = truncate;
    options.merge = merge;
    return options;
}

ResultDict build_horizon(TableArg table_in, StatesLike roots_in, TaskIdsArg task_ids, IntArg depth,
                         Arg<std::optional<std::uint64_t>> max_nodes, bool truncate, bool merge, IntArg threads_in,
                         PoolArg pool_in)
{
    const encoding::HorizonBuild options = build_options(depth, max_nodes, truncate, merge);
    const u32 threads = threads_arg(threads_in);
    const TableRef reference = table_of(table_in);
    const rl::TaskTable& table = *reference.table;
    if (table.numeric_words() != 0)
        throw nb::value_error("mymyr: encoding: the table is numeric: horizons of numeric states are not encoded");
    ImportedRows rows;
    const i32* ids = import_state_rows(rows, table, roots_in, task_ids);
    PyPool* held = pool_arg(pool_in);
    std::optional<ThreadPool> own;
    if (!held)
        own.emplace(threads == 0 ? hardware_threads() : threads);
    encoding::HorizonGraphs graphs;
    {
        nb::gil_scoped_release release;
        std::unique_lock<std::mutex> hold;
        if (held)
            hold = std::unique_lock(held->mutex);
        rl::ExpandScratch scratch;
        graphs = encoding::build_horizon_graphs(table, rows.states.view, ids, options, held ? *held->pool : *own, scratch);
    }
    return horizon_view_arrays(std::move(graphs));
}

ResultDict build_horizon_of_space(const PyStateSpace& space_in, Arg<ann::EncodingStateIds> roots_in, IntArg depth,
                                  Arg<std::optional<std::uint64_t>> max_nodes, bool truncate, bool merge)
{
    const encoding::HorizonBuild options = build_options(depth, max_nodes, truncate, merge);
    const datasets::StateSpace& space = *space_in.space;
    if (space.numeric_words() != 0)
        throw nb::value_error("mymyr: encoding: the state space is numeric: horizons of numeric states are not encoded");
    if (!space.has_labels())
        throw nb::value_error("mymyr: encoding: the state space has no transition labels (generate it with labels=True)");
    std::vector<u32> roots;
    if (roots_in.is_none())
    {
        roots.resize(space.num_states());
        std::iota(roots.begin(), roots.end(), u32{0});
    }
    else
    {
        for (const i64 id : index_list(roots_in))
        {
            if (id < 0 || id >= static_cast<i64>(space.num_states()))
                throw nb::value_error(("mymyr: encoding: root " + std::to_string(id) + " is not a state of the space of " +
                                       std::to_string(space.num_states()) + " states")
                                          .c_str());
            roots.push_back(static_cast<u32>(id));
        }
    }
    encoding::SuccessorGraph graph;
    graph.states = space.num_states();
    graph.words = space.words();
    graph.state_words = space.state_words().data();
    graph.row_stride = space.row_words();
    graph.offsets = space.forward_offsets().data();
    graph.targets = space.forward_targets().data();
    graph.schemas = space.label_schemas().data();
    graph.bindings = space.label_bindings().data();
    graph.label_width = space.label_width();
    encoding::HorizonGraphs graphs;
    {
        nb::gil_scoped_release release;
        graphs = encoding::build_horizon_graphs(graph, roots, 0, options);
    }
    return horizon_view_arrays(std::move(graphs));
}

struct PyFlatStream
{
    nb::object encoder;  // the FlatRelationEncoder
    Framework framework = Framework::Numpy;
    std::unique_ptr<encoding::FlatStream> stream;
    [[nodiscard]] PyFlatEncoder& owner() const { return *nb::inst_ptr<PyFlatEncoder>(encoder); }
};

struct PyFlatMutableStream
{
    nb::object encoder;
    Framework framework = Framework::Numpy;
    std::unique_ptr<encoding::FlatMutableStream> stream;
    [[nodiscard]] PyFlatEncoder& owner() const { return *nb::inst_ptr<PyFlatEncoder>(encoder); }
};

/// The batch of the rows a stream holds. The encoding runs on the pool of the call, as `encode` does.
template<class Py>
PyFlatBatch flush_stream(Py& self, Arg<ann::Framework> framework, IntArg threads_in, PoolArg pool_in,
                         CapacitiesArg capacities_in)
{
    PyFlatEncoder& encoder = self.owner();
    const u32 threads = threads_arg(threads_in);
    const std::optional<Capacities> capacities =
        capacities_in ? std::optional(capacities_of(*capacities_in, encoder.encoder->schema()))
                      : std::nullopt;
    PyFlatBatch output;
    output.framework = framework.is_none() ? self.framework : parse_framework(framework);
    output.schema = encoder.encoder->schema_ptr();
    run_on_pool(encoder, threads, pool_in,
                [&](ThreadPool& pool)
                {
                    if (capacities)
                    {
                        encoding::FlatSizes sizes;
                        const encoding::StaticShape* static_caps =
                            capacities->statics ? &*capacities->statics : nullptr;
                        output.arrays = self.stream->flush(pool, capacities->batch, sizes, static_caps,
                                                           &output.extra, capacities->collections);
                        output.sizes = sizes;
                    }
                    else
                        output.arrays = self.stream->flush(pool);
                });
    return output;
}

/// The rows of a stream's append or update: those of `encode`, with the previous states of a schema that compares with
/// them and the inputs of a custom schema's definition.
void import_stream_rows(ImportedRows& rows, const encoding::FlatEncoder& encoder, StatesLike states,
                        TaskIdsArg task_ids, DerivedArg derived, GoalsArg goals, ActionsArg actions,
                        SubgoalsArg subgoals, HistoryArg history, InputsArg inputs, StatesLike previous,
                        DerivedArg previous_derived)
{
    resolve_input_groups(encoder.schema(), states, task_ids, inputs);
    if (inputs && inputs->size() != 0 && !encoder.schema().custom())
        throw nb::value_error(
            "mymyr: encoding: inputs are given, but the encoder's schema binds no relation definition with inputs");
    import_rows(rows, encoder, states, task_ids, derived, goals, actions, subgoals, history);
    need_complete_actions(rows);
    need_previous(encoder.schema(), !previous.is_none(), !previous_derived.is_none());
    if (!previous.is_none())
        import_previous(rows, encoder, previous, previous_derived);
    import_spec_inputs(rows, encoder.schema(), inputs);
}

void append_to_stream(PyFlatStream& self, StatesLike states, TaskIdsArg task_ids, DerivedArg derived, GoalsArg goals,
                      ActionsArg actions, SubgoalsArg subgoals, HistoryArg history, const InputsArg& inputs,
                      StatesLike previous, DerivedArg previous_derived)
{
    ImportedRows rows;
    import_stream_rows(rows, *self.owner().encoder, states, task_ids, derived, goals, actions, subgoals, history,
                       inputs, previous, previous_derived);
    nb::gil_scoped_release release;
    self.stream->append(rows.input);
}

/// append / update of a mutable stream: `change(stream, indices, input)`.
template<class Change>
void change_mutable_stream(PyFlatMutableStream& self, IndicesArg indices_arg, StatesLike states, TaskIdsArg task_ids,
                           DerivedArg derived, GoalsArg goals, ActionsArg actions, SubgoalsArg subgoals,
                           HistoryArg history, const InputsArg& inputs, StatesLike previous,
                           DerivedArg previous_derived, Change change)
{
    const std::vector<i64> indices = index_list(indices_arg);
    ImportedRows rows;
    import_stream_rows(rows, *self.owner().encoder, states, task_ids, derived, goals, actions, subgoals, history,
                       inputs, previous, previous_derived);
    try
    {
        nb::gil_scoped_release release;
        change(*self.stream, std::span<const i64>(indices), rows.input);
    }
    catch (const std::out_of_range& e)
    {
        throw nb::key_error(e.what());
    }
}

constexpr const char* k_row_inputs_doc =
    "`states`, `task_ids`, `derived`, `goals` and `actions` are as in `FlatRelationEncoder.encode`, and the rows are "
    "copied. All rows of a stream give the same inputs (a stream without rows takes any set of them with its first "
    "rows): a stream with `goals` keeps a goal for every row, a stream with `actions` the action rows of every state. "
    "With `actions`, the rows of the expansion belong to the states of this call, in order (`actions.num_states` equals "
    "the number of rows): the stream keeps their schemas and bindings, graph by graph. With a custom schema, "
    "`inputs` gives the inputs of its definition as in `encode` (every row of the stream gives the same ones): the "
    "stream keeps each row's state words and retained rows, a ring's in logical order. "
    "`previous` and `previous_derived` are as in `encode`: the stream of an encoder that `reads_previous` keeps the "
    "state before each row. ";
}  // namespace

/// Pickling of an encoder class: its table and options with the schema fingerprint; loading builds the encoder again and
/// raises ValueError ("mymyr: encoding: ...") if its schema's fingerprint differs.
template<class Py, class... Extra>
void define_reduce(nb::class_<Py, Extra...>& cls, const char* class_name)
{
    cls.def(
        "__reduce__",
        [class_name](Py& self)
        {
            nb::dict options = options_dict(self.encoder->schema().options());
            if (self.encoder->schema().custom())
            {
                // a custom encoder: its definition and the physical options
                nb::dict physical;
                for (const char* key : {"layout", "index_dtype", "numeric_dtype", "emit_counts", "entity_arrays",
                                        "statics", "outputs", "constant_labels"})
                    physical[key] = options[key];
                physical["spec"] = self.spec.is_valid() ? self.spec : spec_of(self.encoder->schema());
                options = physical;
            }
            return nb::make_tuple(nb::module_::import_("mymyr._pickle").attr("_restore_flat_encoder"),
                                  nb::make_tuple(class_name,
                                                 self.pickle_source.is_valid() ? self.pickle_source : self.reference.obj,
                                                 options, self.encoder->schema().fingerprint()));
        },
        "An encoder pickles as its table and options with the schema fingerprint; loading builds the encoder again "
        "and raises ValueError (\"mymyr: encoding: ...\") if its schema's fingerprint differs.");
}

/// The members that the two encoder classes share: the catalog's properties, the table, the names of a graph's entities
/// and pickling.
template<class Py, class... Extra>
void define_encoder_common(nb::class_<Py, Extra...>& cls, const char* class_name)
{
    define_schema_properties(cls, [](const Py& self) -> const encoding::EncodingSchema& { return self.encoder->schema(); });
    cls.def_prop_ro("table", [](const Py& self) { return TableArg(self.reference.obj); },
                    "The TaskTable (or TaskSuite) the encoder encodes states of.")
        .def_prop_ro(
            "table_fingerprint", [](const Py& self) { return self.encoder->table_fingerprint(); },
            "The fingerprint of the table (TaskTable.fingerprint), the batches' table_fingerprint: batches collate only "
            "with batches of the same table, whose task ids name the same instances.")
        .def_prop_ro(
            "schema", [](const Py& self) { return PyEncodingSchema{self.encoder->schema_ptr()}; },
            "The EncodingSchema of the encoder.")
        .def(
            "entity_names",
            [](nb::handle self, nb::typed<nb::handle, PyFlatBatch> batch, IntArg graph)
            {
                return nb::typed<nb::object, std::vector<std::string>>(
                    nb::module_::import_("mymyr.encoding._names").attr("entity_names")(self, batch, graph));
            },
            "batch"_a, "graph"_a,
            "The names of the entities of graph `graph` of `batch` (a batch of this encoder's schema and table), in "
            "entity order: "
            "an object by its name in the task, the auxiliary entity `auxiliary`, a goal entity `[+](on a b)[g]` "
            "(`[-]` for a negative literal; a nullary literal is `[+](handempty)[g]`), a subgoal entity "
            "`[+](on a b)[sg]` (`[ssg]`, `[sssg]` for the higher levels), an action entity `(unstack a b)`, a history "
            "step `history:<dt>#<i>` (i counts the graph's history steps from 0), a history target "
            "`history:<dt>#<i>:[+](on a b)`, a state entity of a horizon graph `target:<k>` (k is the index of its node "
            "in the graph; the root is `target:0`), a predicate virtual node `predicate:on`. Entities of a graph that "
            "carry the same name (an object called `auxiliary` and the auxiliary entity) are told apart by position "
            "only. The names are built from the batch's arrays and the task; nothing is stored in the batch.")
        .def(
            "describe",
            [](nb::handle self, nb::typed<nb::handle, PyFlatBatch> batch, IntArg graph)
            {
                return nb::typed<nb::object, ann::EncodingGraphDescription>(
                    nb::module_::import_("mymyr.encoding._names").attr("describe")(self, batch, graph));
            },
            "batch"_a, "graph"_a,
            "A readable view of graph `graph` of `batch`: a GraphDescription with its entities (role and name, in entity "
            "order) and, for each relation that has tuples, the tuples as tuples of entity names; `str(description)` "
            "prints it.")
        .def_prop_ro(
            "spec",
            [](const Py& self)
            {
                return self.spec.is_valid() ? nb::typed<nb::object, std::optional<encoding::EncodingSpec>>(self.spec)
                                            : spec_of(self.encoder->schema());
            },
            "The relation definition of the encoder: the EncodingSpec it was built from (spec=), or the preset of its "
            "options.")
        .def(
            "explain",
            [](const Py& self)
            {
                return nb::typed<nb::object, ann::EncodingExplanation>(
                    nb::module_::import_("mymyr.encoding._spec")
                        .attr("_explanation")(explanation_dict(self.encoder->context())));
            },
            "What the encoder does with its schema over its table (an Explanation): per relation its source, slots, "
            "native operator and the bound on its tuples per graph, the inputs a call supplies, and how many "
            "instances need derived words.");
    define_reduce(cls, class_name);
}

// ------------------------------------------------------------------------------------------------ batches from arrays

using BatchArraysArg = Arg<ann::EncodingArrays>;
using SizesArg = std::optional<nb::typed<nb::dict, std::string, ann::Any>>;

constexpr const char* k_batch_scalars[] = {"version",           "num_graphs",         "num_relations",
                                           "layout",            "index_dtype",        "schema_fingerprint",
                                           "table_fingerprint", "statics",            "numeric_dtype",
                                           "numeric_relations", "simple_node_labels", "simple_edge_labels"};

/// Whether a batch of `schema` has the scalar `name` of k_batch_scalars: the numeric ones iff it stores numeric values,
/// the Simple ones iff it has the Simple graph, the others always.
bool schema_has_scalar(const encoding::EncodingSchema& schema, std::string_view name)
{
    if (name == "numeric_dtype" || name == "numeric_relations")
        return schema.stores_numeric_values();
    if (name == "simple_node_labels" || name == "simple_edge_labels")
        return schema.emits_simple();
    return true;
}

bool is_batch_array_name(std::string_view name)
{
    for (const auto& entry : k_batch_arrays)
        if (name == entry.first)
            return true;
    return false;
}

/// An integer scalar of a dictionary of batch arrays: a Python or NumPy integer (also 0-d).
i64 batch_scalar_value(nb::handle value, const std::string& name)
{
    nb::object number = nb::steal(PyNumber_Index(value.ptr()));
    if (!number.is_valid())
    {
        PyErr_Clear();
        number = nb::steal(PyNumber_Long(value.ptr()));
        if (!number.is_valid())
        {
            PyErr_Clear();
            throw nb::type_error(("mymyr: encoding: the batch's '" + name + "' must be an integer").c_str());
        }
    }
    int overflow = 0;
    const long long out = PyLong_AsLongLongAndOverflow(number.ptr(), &overflow);
    if (overflow != 0)
    {
        // a fingerprint above 2^63 - 1 is stored as the signed value of the same bits
        const unsigned long long bits = PyLong_AsUnsignedLongLongMask(number.ptr());
        return std::bit_cast<i64>(static_cast<u64>(bits));
    }
    if (out == -1 && PyErr_Occurred())
        throw nb::python_error();
    return out;
}

/// The array `value` of a batch (host memory, int32, int64 or uint8, at most two dimensions) as bytes in C order.
void add_batch_array(rl::ArrayBundle::Builder& builder, const std::string& name, nb::handle value)
{
    nb::ndarray<nb::ro> array;
    if (!dl::import_ndarray(value, array, false) || array.device_type() != nb::device::cpu::value)
        throw nb::type_error(
            ("mymyr: encoding: the batch's '" + name + "' must be an array in host memory (NumPy, or a DLPack array on the CPU)")
                .c_str());
    rl::DType dtype;
    if (array.dtype() == nb::dtype<i32>())
        dtype = rl::DType::I32;
    else if (array.dtype() == nb::dtype<i64>())
        dtype = rl::DType::I64;
    else if (array.dtype() == nb::dtype<u8>() || array.dtype() == nb::dtype<bool>())
        dtype = rl::DType::U8;
    else if (array.dtype() == nb::dtype<f32>())
        dtype = rl::DType::F32;
    else if (array.dtype() == nb::dtype<u64>())
        dtype = rl::DType::U64;
    else if (array.dtype() == nb::dtype<f64>())
        dtype = rl::DType::F64;
    else
        throw nb::type_error(
            ("mymyr: encoding: the batch's '" + name + "' must be an int32, int64, uint8, uint64, float32 or float64 "
             "array").c_str());
    if (array.ndim() < 1 || array.ndim() > 2)
        throw nb::value_error(("mymyr: encoding: the batch's '" + name + "' must have one or two dimensions").c_str());
    const usize item = array.dtype().bits / 8;
    std::vector<i64> shape(array.ndim());
    u64 count = 1;
    for (usize i = 0; i < array.ndim(); ++i)
        count *= static_cast<u64>(shape[i] = static_cast<i64>(array.shape(i)));
    std::vector<std::byte> bytes(count * item);
    const auto* base = static_cast<const std::byte*>(array.data());
    if (array.ndim() == 1)
    {
        const i64 stride = array.stride(0);
        for (u64 i = 0; i < count; ++i)
            std::memcpy(bytes.data() + i * item, base + static_cast<i64>(i) * stride * static_cast<i64>(item), item);
    }
    else
    {
        const u64 columns = static_cast<u64>(shape[1]);
        for (u64 r = 0; r < static_cast<u64>(shape[0]); ++r)
            for (u64 c = 0; c < columns; ++c)
                std::memcpy(bytes.data() + (r * columns + c) * item,
                            base + (static_cast<i64>(r) * array.stride(0) + static_cast<i64>(c) * array.stride(1)) *
                                       static_cast<i64>(item),
                            item);
    }
    builder.add_bytes(rl::ArrayName(name), dtype, rl::ArrayShape(shape), std::move(bytes), false);
}

/// The sizes of a batch of `schema` with capacities, from the dictionary `FlatBatch.sizes` gives: its FlatSizes and, in
/// `extra`, its numeric count (with numeric values), static block sizes (with shared statics) and the entities of each
/// collection of a custom schema's definition (`collections`, by name).
encoding::FlatSizes sizes_of(nb::handle dict, const encoding::EncodingSchema& schema, encoding::ExtraSizes& extra)
{
    auto field = [&](const char* key) -> nb::object
    {
        nb::object value = nb::steal(PyObject_GetItem(dict.ptr(), nb::str(key).ptr()));
        if (!value.is_valid())
        {
            PyErr_Clear();
            return nb::none();
        }
        return value;
    };
    encoding::FlatSizes out;
    auto number = [&](const char* key, u64& slot, bool required)
    {
        nb::object value = field(key);
        if (value.is_none())
        {
            if (required)
                throw nb::value_error(("mymyr: encoding: sizes has no '" + std::string(key) + "'").c_str());
            return;
        }
        const i64 n = batch_scalar_value(value, key);
        if (n < 0)
            throw nb::value_error(("mymyr: encoding: sizes['" + std::string(key) + "'] is negative").c_str());
        slot = static_cast<u64>(n);
    };
    number("entities", out.entities, true);
    number("tuples", out.tuples, true);
    number("args", out.args, true);
    number("targets", out.targets, true);
    number("history", out.history, schema.has_history());
    number("numeric", extra.numeric, schema.stores_numeric_values());
    const bool shared = schema.shared_statics();
    number("static_instances", extra.statics.instances, shared);
    number("static_tuples", extra.statics.tuples, shared);
    number("static_args", extra.statics.args, shared);
    auto flag = [&](const char* key)
    {
        nb::object value = field(key);
        return !value.is_none() && PyObject_IsTrue(value.ptr()) == 1;
    };
    out.overflow = (flag("capacity_overflow") ? encoding::k_overflow_capacity : 0) |
                   (flag("index_overflow") ? encoding::k_overflow_index : 0) |
                   (flag("invalid_input") ? encoding::k_overflow_input : 0);
    if (!field("overflow").is_none() && flag("overflow") != out.overflowed())
        throw nb::value_error("mymyr: encoding: sizes['overflow'] contradicts its capacity_overflow, index_overflow "
                              "and invalid_input");
    if (schema.custom())
    {
        const nb::object given = field("collections");
        if (given.is_none() || !PyMapping_Check(given.ptr()))
            throw nb::value_error("mymyr: encoding: sizes has no 'collections': the entities of each collection of "
                                  "the definition, by name");
        const std::vector<encoding::SpecProgram::Collection>& collections = schema.spec()->collections;
        if (PyMapping_Size(given.ptr()) != static_cast<Py_ssize_t>(collections.size()))
            throw nb::value_error(("mymyr: encoding: sizes['collections'] must name the " +
                                   std::to_string(collections.size()) + " collections of the definition")
                                      .c_str());
        extra.collections.assign(collections.size(), 0);
        for (usize k = 0; k < collections.size(); ++k)
        {
            const std::string& name = collections[k].name;
            nb::object value = nb::steal(PyObject_GetItem(given.ptr(), nb::str(name.c_str()).ptr()));
            if (!value.is_valid())
            {
                PyErr_Clear();
                throw nb::value_error(("mymyr: encoding: sizes['collections'] has no '" + name + "'").c_str());
            }
            const i64 n = batch_scalar_value(value, "collections");
            if (n < 0)
                throw nb::value_error(("mymyr: encoding: sizes['collections']['" + name + "'] is negative").c_str());
            extra.collections[k] = static_cast<u64>(n);
        }
    }
    return out;
}

/// A batch of `schema` from its arrays and scalars (the dictionary `FlatBatch.as_dict` gives, or what NumPy saves and
/// loads of it): the arrays are copied, and the bundle is checked against the schema's array contract.
PyFlatBatch batch_from_arrays(const PyEncodingSchema& schema, nb::handle arrays, nb::handle sizes_arg,
                              Arg<ann::Framework> framework)
{
    if (!PyMapping_Check(arrays.ptr()) || !nb::hasattr(arrays, "keys"))
        throw nb::type_error("mymyr: encoding: the arrays of a batch must be a mapping of names to arrays (as as_dict gives them)");
    // a custom schema's batch has its collections' arrays and its size words after the arrays of the contract
    const encoding::SpecProgram* program = schema.schema->custom() ? schema.schema->spec().get() : nullptr;
    std::vector<std::string> own_arrays;
    if (program)
    {
        for (const encoding::SpecProgram::Collection& c : program->collections)
        {
            encoding::SpecProgram::CollectionArrays arrays = c.arrays();
            own_arrays.push_back(std::move(arrays.offsets));
            own_arrays.push_back(std::move(arrays.entity));
            for (std::string& f : arrays.fields)
                own_arrays.push_back(std::move(f));
        }
        own_arrays.emplace_back("sizes");
    }
    rl::ArrayBundle::Builder builder;
    std::map<std::string, i64> scalars;
    bool any_array = false;
    nb::object keys = nb::steal(PyMapping_Keys(arrays.ptr()));
    if (!keys.is_valid())
        throw nb::python_error();
    // the arrays in the order of the contract, so that the block does not depend on the order of the mapping
    std::vector<std::pair<std::string, nb::object>> found;
    for (nb::handle key : keys)
    {
        if (!nb::isinstance<nb::str>(key))
            throw nb::type_error("mymyr: encoding: the names of a batch's arrays must be strings");
        const std::string name = nb::cast<std::string>(key);
        nb::object value = nb::steal(PyObject_GetItem(arrays.ptr(), key.ptr()));
        if (!value.is_valid())
            throw nb::python_error();
        if (std::ranges::find(k_batch_scalars, name) != std::end(k_batch_scalars))
        {
            if (!schema_has_scalar(*schema.schema, name))
                throw nb::value_error(
                    ("mymyr: encoding: the batch has '" + name + "', which a batch of its schema does not have").c_str());
            scalars[name] = batch_scalar_value(value, name);
        }
        else if (is_batch_array_name(name) || std::ranges::find(own_arrays, name) != own_arrays.end())
            found.emplace_back(name, std::move(value));
        else
            throw nb::value_error(("mymyr: encoding: unknown batch array '" + name + "'").c_str());
    }
    for (const auto& entry : k_batch_arrays)
        for (const auto& [name, value] : found)
            if (name == entry.first)
            {
                add_batch_array(builder, name, value);
                any_array = true;
            }
    for (const std::string& own : own_arrays)
    {
        const auto at = std::ranges::find(found, own, [](const auto& entry) { return entry.first; });
        if (at == found.end())
            throw nb::value_error(("mymyr: encoding: the batch of a custom schema has no '" + own + "'").c_str());
        add_batch_array(builder, own, at->second);
    }
    for (const char* name : k_batch_scalars)
    {
        if (!schema_has_scalar(*schema.schema, name))
            continue;
        const auto at = scalars.find(name);
        if (at == scalars.end())
            throw nb::value_error(("mymyr: encoding: the batch has no '" + std::string(name) + "'").c_str());
        builder.scalar(rl::ArrayName(name), at->second);
    }
    if (!any_array)
        throw nb::value_error("mymyr: encoding: the batch has no arrays");
    PyFlatBatch out;
    out.schema = schema.schema;
    out.framework = parse_framework(framework);
    auto bundle = std::make_shared<const rl::ArrayBundle>(builder.build());
    std::optional<encoding::FlatSizes> given;
    if (!sizes_arg.is_none())
        given = sizes_of(sizes_arg, *schema.schema, out.extra);
    // every batch, also one that overflowed (whose arrays must then all be zero), is of this schema and version and
    // has the arrays of its contract
    const bool overflowed = given && given->overflowed();
    encoding::validate(*bundle, *schema.schema,
                       overflowed ? encoding::BatchForm::Overflowed : encoding::BatchForm::Encoded);
    if (program)
    {
        // the size words: the batch's entities, tuples, arguments, targets and history steps, its status, and the
        // entities of each collection
        const rl::ArrayInfo& info = *bundle->find("sizes");
        const usize C = program->collections.size();
        if (info.dtype != rl::DType::U64 || info.shape != std::vector<i64>{static_cast<i64>(6 + C)})
            throw nb::value_error(("mymyr: encoding: the batch's 'sizes' must be a uint64 array of " +
                                   std::to_string(6 + C) + " words")
                                      .c_str());
        const u64* words = static_cast<const u64*>(bundle->data(info));
        const bool wide = bundle->scalar("index_dtype") == 1;
        const auto last = [&](const std::string& name) -> u64
        {
            const rl::ArrayInfo* a = bundle->find(name);
            if (!a)
                return 0;
            const auto* p = static_cast<const std::byte*>(bundle->data(*a));
            const u64 at = a->elements() - 1;
            return wide ? static_cast<u64>(reinterpret_cast<const i64*>(p)[at])
                        : static_cast<u64>(reinterpret_cast<const i32*>(p)[at]);
        };
        // the size words are the batch's account of its sizes; given sizes are another, which must agree with them,
        // also when the batch overflowed and its arrays (all zero) show nothing
        if (given)
        {
            bool same = words[0] == given->entities && words[1] == given->tuples && words[2] == given->args &&
                        words[3] == given->targets && words[4] == given->history && words[5] == given->overflow;
            for (usize k = 0; k < C; ++k)
                same = same && words[6 + k] == out.extra.collections[k];
            if (!same)
                throw nb::value_error("mymyr: encoding: the sizes do not match the size words of the batch ('sizes')");
        }
        bool agree = words[0] == last("entity_offsets") && words[1] == last("relation_offsets") &&
                     words[2] == last("relation_arg_offsets") && words[3] == last("target_offsets") &&
                     words[4] == last("history_offsets") && words[5] == 0;
        out.extra.collections.assign(words + 6, words + 6 + C);
        for (usize k = 0; k < C; ++k)
            agree = agree && words[6 + k] == last(program->collections[k].arrays().offsets);
        if (!overflowed && !agree)
            throw nb::value_error("mymyr: encoding: the size words of the batch ('sizes') do not match its arrays");
    }
    if (given)
    {
        const encoding::FlatSizes& sizes = *given;
        if (!overflowed)
        {
            // the arrays passed validate, so every offset array named here exists and is long enough
            const encoding::EncodingSchema& contract = *schema.schema;
            const bool wide = bundle->scalar("index_dtype") == 1;
            auto entry = [&](const char* name, u64 at) -> u64
            {
                const auto* p = static_cast<const std::byte*>(bundle->data(*bundle->find(name)));
                return wide ? static_cast<u64>(reinterpret_cast<const i64*>(p)[at])
                            : static_cast<u64>(reinterpret_cast<const i32*>(p)[at]);
            };
            auto last = [&](const char* name) { return entry(name, bundle->find(name)->elements() - 1); };
            const u64 G = static_cast<u64>(bundle->scalar("num_graphs"));
            const u64 R = contract.num_relations();
            bool agree = sizes.entities == last("entity_offsets");
            if (contract.emits_relations())
            {
                agree = agree && sizes.tuples == last("relation_offsets") && sizes.args == last("relation_arg_offsets");
                if (contract.stores_numeric_values())
                {
                    // the numeric tuples are those of the cells of the last relations, the numeric ones
                    const bool relation_major = contract.options().layout == encoding::Layout::Relation;
                    u64 numeric = 0;
                    for (u64 g = 0; g < G; ++g)
                        for (u64 r = contract.first_numeric_relation(); r < R; ++r)
                        {
                            const u64 cell = relation_major ? r * G + g : g * R + r;
                            numeric += entry("relation_offsets", cell + 1) - entry("relation_offsets", cell);
                        }
                    agree = agree && out.extra.numeric == numeric;
                }
            }
            if (contract.emits_simple())
                agree = agree && sizes.entities + sizes.tuples == last("node_offsets") &&
                        2 * sizes.args == last("edge_offsets");
            agree = agree && (!contract.has_targets() || sizes.targets == last("target_offsets")) &&
                    (!contract.has_history() || sizes.history == last("history_offsets"));
            if (contract.shared_statics())
            {
                // one block per distinct instance of the graphs
                const auto* task_ids = static_cast<const i32*>(bundle->data(*bundle->find("task_ids")));
                const std::set<i32> instances(task_ids, task_ids + G);
                agree = agree && out.extra.statics.instances == instances.size() &&
                        out.extra.statics.tuples == last("static_offsets") &&
                        out.extra.statics.args == last("static_arg_offsets");
            }
            if (!agree)
                throw nb::value_error("mymyr: encoding: the sizes do not match the batch's offsets");
        }
        out.sizes = sizes;
    }
    out.arrays = std::move(bundle);
    return out;
}

// ------------------------------------------------------------------------------------------------ HGraph view

/// The view of a batch and the batch itself (its framework is the default of the view's arrays).
struct PyHGraphView
{
    encoding::HGraphView view;
    PyFlatBatch batch;
};

/// An edge type of the view: the tuple (relation, position, `_symbol_`) or its reverse (`_symbol_`, position,
/// relation).
struct EdgeTypeRef
{
    u64 id = 0;
    bool reverse = false;
};

using NodeTypeArg = Arg<std::string>;
using EdgeTypeArg = Arg<ann::HGraphEdgeType>;

Framework view_framework(const PyHGraphView& self, Arg<ann::Framework> framework)
{
    return framework.is_none() ? self.batch.framework : parse_framework(framework);
}

u32 node_type_of(const PyHGraphView& self, nb::handle value)
{
    if (!nb::isinstance<nb::str>(value))
        throw nb::type_error("mymyr: encoding: a node type is a name (str)");
    const std::string name = nb::cast<std::string>(value);
    if (name == encoding::k_symbol_node_type)
        return self.view.symbol_type();
    if (const auto id = self.view.schema()->find(name))
        return *id;
    throw nb::key_error(("mymyr: encoding: no node type " + name).c_str());
}

EdgeTypeRef edge_type_of(const PyHGraphView& self, nb::handle value)
{
    if (!nb::isinstance<nb::tuple>(value) || nb::len(value) != 3 ||
        !nb::isinstance<nb::str>(value[0]) || !nb::isinstance<nb::str>(value[1]) || !nb::isinstance<nb::str>(value[2]))
        throw nb::type_error("mymyr: encoding: an edge type is a tuple (relation, position, '_symbol_') of three str, "
                             "or the reverse ('_symbol_', position, relation)");
    const std::string first = nb::cast<std::string>(value[0]), position = nb::cast<std::string>(value[1]),
                      last = nb::cast<std::string>(value[2]);
    const bool reverse = first == encoding::k_symbol_node_type;
    if (reverse == (last == encoding::k_symbol_node_type))
        throw nb::key_error(("mymyr: encoding: no edge type (" + first + ", " + position + ", " + last + ")").c_str());
    const std::string& relation_name = reverse ? last : first;
    u32 slot = 0;
    const char* const begin = position.data();
    const char* const end = begin + position.size();
    const auto parsed = std::from_chars(begin, end, slot);
    const auto relation = self.view.schema()->find(relation_name);
    const auto id = relation && parsed.ec == std::errc{} && parsed.ptr == end && std::to_string(slot) == position
                        ? self.view.find_edge_type(*relation, slot)
                        : std::nullopt;
    if (!id)
        throw nb::key_error(("mymyr: encoding: no edge type (" + first + ", " + position + ", " + last + ")").c_str());
    return {*id, reverse};
}

/// A new array of `count` indices of the batch's index type, written by `write(void* out)`.
template<class Write>
nb::object new_index_array(const PyHGraphView& self, u64 count, Framework framework, Write write)
{
    auto make = [&]<class T>()
    {
        auto values = std::make_shared<std::vector<T>>(count);
        write(values->data());
        ArraySpec spec;
        spec.owner = values;
        spec.data = values->data();
        spec.dtype = std::is_same_v<T, i64> ? rl::DType::I64 : rl::DType::I32;
        spec.shape = {static_cast<i64>(count)};
        spec.readonly = true;
        return export_array(std::move(spec), framework, default_words(framework));
    };
    return self.view.wide() ? make.template operator()<i64>() : make.template operator()<i32>();
}

/// The array of a row of the batch (no copy; strided for an edge row).
nb::object row_array(const PyHGraphView& self, const encoding::IndexRow& row, Framework framework)
{
    ArraySpec spec;
    spec.owner = std::shared_ptr<const void>(self.view.batch(), row.data());
    spec.data = row.data();
    spec.dtype = row.wide() ? rl::DType::I64 : rl::DType::I32;
    spec.shape = {static_cast<i64>(row.size())};
    spec.strides = {static_cast<i64>(row.stride())};
    spec.readonly = true;
    return export_array(std::move(spec), framework, default_words(framework));
}

nb::object arange_array(const PyHGraphView& self, u64 edge_type, Framework framework)
{
    return new_index_array(self, self.view.num_edges(edge_type), framework,
                           [&](void* out) { self.view.edge_index_0(edge_type, out); });
}

nb::tuple edge_type_name(const encoding::HGraphView& view, u64 edge_type, bool reverse)
{
    const encoding::HGraphEdgeType type = view.edge_type(edge_type);
    const std::string relation(view.node_type_name(type.relation)), slot = std::to_string(type.slot),
                      symbol(encoding::k_symbol_node_type);
    return reverse ? nb::make_tuple(symbol, slot, relation) : nb::make_tuple(relation, slot, symbol);
}

void bind_hgraph(nb::module_& module)
{
    nb::class_<PyHGraphView> hgraph(
        module, "HGraphView",
        "A relation-major FlatBatch as one heterogeneous graph, without copying its tuples. A node type is a relation "
        "of the schema (its nodes are the relation's tuples, the atoms, numbered across the batch) or `_symbol_` (its "
        "nodes are the entities of the graphs, numbered by their batch-global entity ids; the graph g's are "
        "[entity_offsets[g], entity_offsets[g + 1])). The edge type (relation, k, '_symbol_') leads from each tuple "
        "of the relation to the entity at position k of the tuple; its reverse (`_symbol_`, k, relation) has the same "
        "edges the other way round. A nullary relation has one position, its auxiliary slot, so its edge goes to the "
        "graph's auxiliary entity; under nullary='arity0' a nullary state relation has no position: its node type has "
        "no edge type. Row 0 of an edge type is the tuple number (an arange, made when asked for) and "
        "row 1 the entity ids: a strided view of the batch's `relation_args`. The view keeps the batch alive. "
        "`mymyr.encoding.hgraph(batch)` makes one. The batch must be relation-major, encoded without "
        "predicate_virtual_nodes and with the static tuples in every graph; ValueError otherwise. "
        "All array methods return arrays of `framework` (default: the batch's); the index dtype is the batch's.");
    hgraph
        .def(
            "__init__",
            [](PyHGraphView* self, const PyFlatBatch& batch)
            {
                try
                {
                    new (self) PyHGraphView{encoding::HGraphView::of(batch.arrays, batch.schema), batch};
                }
                catch (const std::invalid_argument& error)
                {
                    throw nb::value_error(error.what());
                }
            },
            "batch"_a,
            "The view of `batch`, a FlatBatch of one of the single-state, horizon, rooted-horizon or transition "
            "encoders. Raises ValueError for a graph-major batch, for predicate virtual nodes, and for shared static "
            "tuples.")
        .def_prop_ro(
            "batch", [](const PyHGraphView& self) { return self.batch; }, "The FlatBatch that the view is of.")
        .def_prop_ro("nbytes", [](const PyHGraphView& self) { return batch_nbytes(self.batch); },
                     "The bytes of the backing batch; excludes arrays made on request by the view.")
        .def_prop_ro("nbytes_by_array", [](const PyHGraphView& self) { return batch_nbytes_by_array(self.batch); },
                     "The backing batch's array names and payload bytes, as in FlatBatch.nbytes_by_array.")
        .def_prop_ro(
            "num_graphs", [](const PyHGraphView& self) { return self.view.num_graphs(); },
            "The number of graphs of the batch.")
        .def_prop_ro(
            "node_types",
            [](const PyHGraphView& self)
            {
                std::vector<std::string> names;
                for (u32 type = 0; type < self.view.num_node_types(); ++type)
                    names.emplace_back(self.view.node_type_name(type));
                return names;
            },
            "The node types: the names of the schema's relations, in relation order, then `_symbol_`.")
        .def_prop_ro(
            "edge_types",
            [](const PyHGraphView& self)
            {
                nb::list types;
                for (u64 id = 0; id < self.view.num_edge_types(); ++id)
                    types.append(edge_type_name(self.view, id, false));
                return nb::typed<nb::list, ann::HGraphEdgeType>(types);
            },
            "The edge types (relation, position, '_symbol_'), for every relation in relation order and every "
            "position of its tuples (the position is the slot number as a str, the positions of the relation's "
            "`slot_roles`).")
        .def_prop_ro(
            "reverse_edge_types",
            [](const PyHGraphView& self)
            {
                nb::list types;
                for (u64 id = 0; id < self.view.num_edge_types(); ++id)
                    types.append(edge_type_name(self.view, id, true));
                return nb::typed<nb::list, ann::HGraphEdgeType>(types);
            },
            "The reverse of each edge type, in the same order: ('_symbol_', position, relation).")
        .def(
            "num_nodes",
            [](const PyHGraphView& self, NodeTypeArg node_type)
            { return self.view.num_nodes(node_type_of(self, node_type)); },
            "node_type"_a, "The number of nodes of a node type in the whole batch: the tuples of the relation, or the entities.")
        .def(
            "ptr",
            [](const PyHGraphView& self, NodeTypeArg node_type, Arg<ann::Framework> framework) -> ArrayOut
            {
                const u32 type = node_type_of(self, node_type);
                const Framework fw = view_framework(self, framework);
                if (type == self.view.symbol_type())
                    return ArrayOut(row_array(self, self.view.symbol_ptr(), fw));
                return ArrayOut(new_index_array(self, self.view.num_graphs() + 1, fw,
                                                [&](void* out) { self.view.relation_ptr(type, out); }));
            },
            "node_type"_a, nb::kw_only(), "framework"_a = nb::none(),
            "The first node of each graph in a node type, and the end: [G + 1] entries, graph g's nodes of the type "
            "are [ptr[g], ptr[g + 1]). For `_symbol_` it is the batch's entity_offsets (no copy); for a relation the "
            "tuple offsets of its graphs counted from the relation's first tuple (a new array).")
        .def(
            "num_edges",
            [](const PyHGraphView& self, EdgeTypeArg edge_type)
            { return self.view.num_edges(edge_type_of(self, edge_type).id); },
            "edge_type"_a, "The number of edges of an edge type in the whole batch: the tuples of its relation.")
        .def(
            "edge_index_0",
            [](const PyHGraphView& self, EdgeTypeArg edge_type, Arg<ann::Framework> framework) -> ArrayOut
            {
                const EdgeTypeRef ref = edge_type_of(self, edge_type);
                const Framework fw = view_framework(self, framework);
                return ArrayOut(ref.reverse ? row_array(self, self.view.edge_index_1(ref.id), fw)
                                            : arange_array(self, ref.id, fw));
            },
            "edge_type"_a, nb::kw_only(), "framework"_a = nb::none(),
            "Row 0 of an edge type, the source of each edge: for (relation, k, '_symbol_') the tuple numbers 0 .. n - 1 "
            "(a new array), for the reverse type the entity ids (a view of the batch).")
        .def(
            "edge_index_1",
            [](const PyHGraphView& self, EdgeTypeArg edge_type, Arg<ann::Framework> framework) -> ArrayOut
            {
                const EdgeTypeRef ref = edge_type_of(self, edge_type);
                const Framework fw = view_framework(self, framework);
                return ArrayOut(ref.reverse ? arange_array(self, ref.id, fw)
                                            : row_array(self, self.view.edge_index_1(ref.id), fw));
            },
            "edge_type"_a, nb::kw_only(), "framework"_a = nb::none(),
            "Row 1 of an edge type, the destination of each edge: for (relation, k, '_symbol_') the entity at position "
            "k of each tuple, a strided read-only view of the batch's relation_args (no copy; its stride is the "
            "relation's arity); for the reverse type the tuple numbers (a new array). A framework that cannot import "
            "a strided DLPack tensor copies it.")
        .def(
            "edge_index",
            [](const PyHGraphView& self, EdgeTypeArg edge_type, Arg<ann::Framework> framework)
            {
                const EdgeTypeRef ref = edge_type_of(self, edge_type);
                const Framework fw = view_framework(self, framework);
                nb::object tuples = arange_array(self, ref.id, fw);
                nb::object entities = row_array(self, self.view.edge_index_1(ref.id), fw);
                return ref.reverse ? nb::make_tuple(entities, tuples) : nb::make_tuple(tuples, entities);
            },
            "edge_type"_a, nb::kw_only(), "framework"_a = nb::none(),
            "The pair (edge_index_0, edge_index_1) of an edge type.")
        .def_prop_ro(
            "entity_role",
            [](const PyHGraphView& self) -> ArrayOut
            {
                const Framework fw = self.batch.framework;
                if (const u8* stored = self.view.stored_entity_roles())
                {
                    ArraySpec spec;
                    spec.owner = std::shared_ptr<const void>(self.view.batch(), stored);
                    spec.data = stored;
                    spec.dtype = rl::DType::U8;
                    spec.shape = {static_cast<i64>(self.view.num_entities())};
                    spec.readonly = true;
                    return ArrayOut(export_array(std::move(spec), fw, default_words(fw)));
                }
                auto roles = std::make_shared<std::vector<u8>>(self.view.num_entities());
                self.view.write_entity_roles(roles->data());
                ArraySpec spec;
                spec.owner = roles;
                spec.data = roles->data();
                spec.dtype = rl::DType::U8;
                spec.shape = {static_cast<i64>(roles->size())};
                spec.readonly = true;
                return ArrayOut(export_array(std::move(spec), fw, default_words(fw)));
            },
            "The feature of the `_symbol_` nodes: the role of each entity [E] as uint8, an index into "
            "schema.entity_role_names. The batch's entity_role array (no copy), or made from num_objects when the "
            "batch's entity arrays are implicit.");
}

std::shared_ptr<const encoding::FlatEncoder> flat_encoder_of(nb::handle obj)
{
    if (nb::isinstance<PyFlatHorizonEncoder>(obj))
        return nb::cast<const PyFlatHorizonEncoder&>(obj).encoder;
    if (nb::isinstance<PyFlatTransitionEncoder>(obj))
        return nb::cast<const PyFlatTransitionEncoder&>(obj).encoder;
    if (nb::isinstance<PyFlatTransitionEffectsEncoder>(obj))
        return nb::cast<const PyFlatTransitionEffectsEncoder&>(obj).encoder;
    return nb::cast<const PyFlatEncoder&>(obj).encoder;
}

HostBatch host_batch_of(nb::handle obj)
{
    if (!nb::isinstance<PyFlatBatch>(obj))
        return {};
    const PyFlatBatch& batch = nb::cast<const PyFlatBatch&>(obj);
    return {batch.arrays, batch.schema, batch.framework, batch.sizes && batch.sizes->overflowed()};
}

std::shared_ptr<const encoding::EncodingSchema> schema_of(nb::handle obj)
{
    return nb::isinstance<PyEncodingSchema>(obj) ? nb::cast<const PyEncodingSchema&>(obj).schema : nullptr;
}

// ------------------------------------------------------------------------------------------------ literals

namespace
{
/// The context and the table of a literal helper's source: an encoder's own, or the context of a TaskTable, Task or
/// TaskHandle with the default options, made once per table or task. The literal section of a context does not
/// depend on the options.
struct LiteralSource
{
    TableRef reference;
    std::shared_ptr<const encoding::EncodingContext> context;
};

LiteralSource literal_source(nb::handle source)
{
    const PyFlatEncoder* encoder = nullptr;
    if (nb::isinstance<PyFlatEncoder>(source))
        encoder = nb::inst_ptr<PyFlatEncoder>(source);
    else if (nb::isinstance<PyFlatHorizonEncoder>(source))
        encoder = nb::inst_ptr<PyFlatHorizonEncoder>(source);
    else if (nb::isinstance<PyFlatTransitionEncoder>(source))
        encoder = nb::inst_ptr<PyFlatTransitionEncoder>(source);
    else if (nb::isinstance<PyFlatTransitionEffectsEncoder>(source))
        encoder = nb::inst_ptr<PyFlatTransitionEffectsEncoder>(source);
    if (encoder)
        return {encoder->reference, encoder->encoder->context_ptr()};
    if (!nb::isinstance<PyTable>(source) && !nb::isinstance<PyTask>(source) && !nb::isinstance<PyHandle>(source))
        throw nb::type_error(
            ("mymyr: encoding: expected an encoder, a mymyr.rl.TaskTable, a Task or a TaskHandle, not " +
             nb::cast<std::string>(nb::type_name(source.type())))
                .c_str());
    TableRef reference = table_of(source);
    std::shared_ptr<const void> context;
    {
        std::lock_guard lock(reference.encoding_mutex());
        std::shared_ptr<const void>& cached = reference.encoding_context();
        if (!cached)
            cached = encoding::EncodingContext::create(
                reference.table, encoding::EncodingSchema::create(*reference.table, encoding::FlatOptions{}));
        context = cached;
    }
    return {std::move(reference), std::static_pointer_cast<const encoding::EncodingContext>(context)};
}

using I32Vector = nb::ndarray<const i32, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I32Matrix = nb::ndarray<const i32, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U8Vector = nb::ndarray<const u8, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

std::span<const i32> span_of(const I32Vector& a) { return {dl::with_memory(a).data(), a.shape(0)}; }
std::span<const i32> span_of(const std::optional<I32Vector>& a)
{
    return a ? span_of(*a) : std::span<const i32>{};
}

encoding::FixedLiterals fixed_of(const std::string& fixed)
{
    if (fixed == "decide")
        return encoding::FixedLiterals::Decide;
    if (fixed == "raise")
        return encoding::FixedLiterals::Raise;
    if (fixed == "encode")
        return encoding::FixedLiterals::Encode;
    throw nb::value_error(("mymyr: encoding: fixed must be 'decide', 'raise' or 'encode', not '" + fixed + "'").c_str());
}

/// The masks as (pos, neg, derived_pos, derived_neg, unsatisfiable, constants) NumPy arrays: [rows, words] (with
/// `layered`, [rows, layers, words]), the derived pair None for a table without derived words, unsatisfiable uint8 [rows]
/// ([rows, layers]), constants int32 [rows, K, C] (None unless the literals of fixed truth are encoded).
using MasksTuple = nb::typed<nb::tuple, ann::Any, ann::Any, ann::Any, ann::Any, ann::Any, ann::Any>;
using LiteralSourceArg = Arg<ann::EncodingLiteralSource>;

MasksTuple masks_tuple(encoding::LiteralMasks&& m, bool layered)
{
    const usize rows = m.rows, layers = m.layers;
    auto words = [&](std::vector<u64>&& v, usize width)
    {
        return layered ? numpy_array(std::move(v), {rows, layers, width}) : numpy_array(std::move(v), {rows, width});
    };
    nb::object pos = words(std::move(m.pos), m.words), neg = words(std::move(m.neg), m.words);
    nb::object derived_pos = nb::none(), derived_neg = nb::none();
    if (m.derived_words)
    {
        derived_pos = words(std::move(m.derived_pos), m.derived_words);
        derived_neg = words(std::move(m.derived_neg), m.derived_words);
    }
    nb::object unsatisfiable = layered ? numpy_array(std::move(m.unsatisfiable), {rows, layers})
                                       : numpy_array(std::move(m.unsatisfiable), {rows});
    nb::object constants = nb::none();
    if (m.constant_width)
        constants = numpy_array(std::move(m.constants), {rows, usize{m.constant_capacity}, usize{m.constant_width}});
    return MasksTuple(nb::make_tuple(pos, neg, derived_pos, derived_neg, unsatisfiable, constants));
}

nb::typed<nb::tuple, ann::Any, ann::Any> literal_slots(LiteralSourceArg source, I32Vector predicates, I32Matrix objects,
                                                       std::optional<I32Vector> task_ids)
{
    const LiteralSource s = literal_source(source);
    const usize n = predicates.shape(0);
    if (objects.shape(0) != n || (task_ids && task_ids->shape(0) != n))
        throw nb::value_error("mymyr: encoding: predicates, objects and task_ids must have one entry per literal");
    if (!task_ids && s.context->table().size() != 1)
        throw nb::value_error("mymyr: encoding: task_ids are required for a table of several instances");
    std::vector<encoding::LiteralKind> kinds(n);
    std::vector<i32> slots(n);
    const encoding::LiteralArrays literals{span_of(predicates), {dl::with_memory(objects).data(), n * objects.shape(1)},
                                           static_cast<u32>(objects.shape(1))};
    encoding::resolve_literals(*s.context, literals, span_of(task_ids), kinds, slots);
    std::vector<u8> kind_codes(n);
    std::ranges::transform(kinds, kind_codes.begin(), [](encoding::LiteralKind k) { return static_cast<u8>(k); });
    return nb::typed<nb::tuple, ann::Any, ann::Any>(
        nb::make_tuple(numpy_array(std::move(kind_codes), {n}), numpy_array(std::move(slots), {n})));
}

MasksTuple literal_masks(LiteralSourceArg source, I32Vector predicates, I32Matrix objects, U8Vector positive,
                         I32Vector rows, u32 num_rows, std::optional<I32Vector> task_ids,
                         std::optional<I32Vector> layers, u32 num_layers, const std::string& fixed,
                         bool instance_constants)
{
    const LiteralSource s = literal_source(source);
    const usize n = predicates.shape(0);
    if (objects.shape(0) != n)
        throw nb::value_error("mymyr: encoding: predicates and objects must have one entry per literal");
    const encoding::LiteralArrays literals{span_of(predicates), {dl::with_memory(objects).data(), n * objects.shape(1)},
                                           static_cast<u32>(objects.shape(1))};
    const encoding::LiteralPlacement placement{{dl::with_memory(positive).data(), positive.shape(0)},
                                               span_of(rows), num_rows, span_of(layers), layers ? num_layers : 1,
                                               span_of(task_ids), instance_constants};
    return masks_tuple(encoding::literal_masks(*s.context, literals, placement, fixed_of(fixed)), layers.has_value());
}

/// The instance of each of `num_rows` rows from `task_ids` (empty: instance 0, for a table of one instance).
std::span<const i32> row_instances(const rl::TaskTable& table, u32 num_rows, const std::optional<I32Vector>& task_ids)
{
    if (task_ids ? task_ids->shape(0) != num_rows : num_rows > 0 && table.size() != 1)
        throw nb::value_error(task_ids ? "mymyr: encoding: task_ids must have one entry per row"
                                       : "mymyr: encoding: task_ids are required for a table of several instances");
    const std::span<const i32> instances = span_of(task_ids);
    for (const i32 instance : instances)
        if (instance < 0 || static_cast<u32>(instance) >= table.size())
            throw nb::value_error(
                ("mymyr: encoding: task_ids must be in [0, " + std::to_string(table.size()) + ")").c_str());
    return instances;
}

/// The masks of rows of literals given as Task.literal takes them: `rows[r]` is a list of literals, or with `layered`
/// a list of layers, each a list of literals. Names are parsed in the task of each row's instance.
MasksTuple named_literal_masks(LiteralSourceArg source, nb::typed<nb::list, ann::Any> rows,
                               std::optional<I32Vector> task_ids, bool layered, const std::string& fixed_name,
                               bool instance_constants)
{
    const encoding::FixedLiterals fixed = fixed_of(fixed_name);
    const LiteralSource s = literal_source(source);
    const rl::TaskTable& table = s.context->table();
    const u32 num_rows = static_cast<u32>(rows.size());
    const std::span<const i32> instances = row_instances(table, num_rows, task_ids);
    const u32 width = s.context->max_arity();
    std::vector<i32> predicates, objects, row_of, layer_of;
    std::vector<u8> positive;
    u32 num_layers = layered ? 0 : 1;
    auto add = [&](u32 row, u32 layer, nb::handle item)
    {
        const u32 instance = instances.empty() ? 0 : static_cast<u32>(instances[row]);
        const GroundLiteral literal = ground_literal_of(s.reference.core_of(instance), item);
        const u32 table_predicate = table.instance(instance).pred_map.at(literal.atom.predicate.v);
        if (table_predicate >= table.num_domain_predicates())
            throw nb::value_error(("mymyr: encoding: the literal " + nb::cast<std::string>(nb::repr(item)) +
                                   " is over a derived predicate of its problem alone, which the encoding has no "
                                   "relation for")
                                      .c_str());
        predicates.push_back(static_cast<i32>(table_predicate));
        for (u32 k = 0; k < width; ++k)
            objects.push_back(k < literal.atom.objects.size() ? static_cast<i32>(literal.atom.objects[k].v) : -1);
        positive.push_back(literal.positive ? 1 : 0);
        row_of.push_back(static_cast<i32>(row));
        layer_of.push_back(static_cast<i32>(layer));
    };
    for (u32 r = 0; r < num_rows; ++r)
    {
        nb::handle row = rows[r];
        if (!layered)
        {
            for (nb::handle item : row)
                add(r, 0, item);
            continue;
        }
        u32 layer = 0;
        for (nb::handle literals : row)
        {
            for (nb::handle item : literals)
                add(r, layer, item);
            ++layer;
        }
        num_layers = std::max(num_layers, layer);
    }
    const encoding::LiteralArrays literals{predicates, objects, width};
    const encoding::LiteralPlacement placement{positive, row_of, num_rows, layer_of, num_layers, instances,
                                               instance_constants};
    return masks_tuple(encoding::literal_masks(*s.context, literals, placement, fixed), layered);
}

/// The actions of rows of history steps given as Task.action takes them alone: `rows[r][k]` is the action of step k
/// of row r, or None. Returns (schema int32 [rows, steps], binding int32 [rows, steps, label_width]), steps the most of
/// any row: -1 for a step without an action and past a schema's parameters.
nb::typed<nb::tuple, ann::Any, ann::Any> named_history_actions(LiteralSourceArg source,
                                                               nb::typed<nb::list, ann::Any> rows,
                                                               std::optional<I32Vector> task_ids)
{
    const LiteralSource s = literal_source(source);
    const rl::TaskTable& table = s.context->table();
    // the rows and their steps as tuples, which no other thread can change: the arrays are sized and filled from the
    // same snapshot of the lists
    std::vector<nb::tuple> row_steps;
    for (nb::handle row : nb::tuple(rows))
        row_steps.emplace_back(row);
    const u32 num_rows = static_cast<u32>(row_steps.size());
    const std::span<const i32> instances = row_instances(table, num_rows, task_ids);
    usize steps = 0;
    for (const nb::tuple& row : row_steps)
        steps = std::max<usize>(steps, row.size());
    const usize width = table.label_width();
    std::vector<i32> schema(num_rows * steps, -1), binding(num_rows * steps * width, -1);
    for (u32 r = 0; r < num_rows; ++r)
    {
        PyTaskCore& core = s.reference.core_of(instances.empty() ? 0 : static_cast<u32>(instances[r]));
        usize k = r * steps;
        for (nb::handle item : row_steps[r])
        {
            if (!item.is_none())
            {
                const auto [id, objects] = action_label_of(core, item);
                schema[k] = static_cast<i32>(id);
                for (usize j = 0; j < objects.size(); ++j)
                    binding[k * width + j] = static_cast<i32>(objects[j]);
            }
            ++k;
        }
    }
    return nb::typed<nb::tuple, ann::Any, ann::Any>(nb::make_tuple(
        numpy_array(std::move(schema), {usize{num_rows}, steps}),
        numpy_array(std::move(binding), {usize{num_rows}, steps, width})));
}
}  // namespace

void bind_encoding(nb::module_& parent)
{
    nb::module_ module = parent.def_submodule("_encoding", "Native classical relational encodings");
    bind_encoding_spec(module);
    bind_encoding_call(module);
    module.def(
        "definition_index",
        [](const PyEncodingSchema& schema, Arg<ann::EncodingDefinitionKey> key, bool collection)
        {
            if (!schema.schema->custom())
                throw nb::value_error("mymyr: encoding: the schema binds no relation definition");
            return definition_index(*schema.schema, key, collection, collection ? "collections" : "inputs");
        },
        "schema"_a, "key"_a, "collection"_a = false,
        "The index of an input (or collection) of the schema's definition, by handle or name.");
    module.def(
        "definition_index",
        [](Arg<ann::EncodingCallEncoder> encoder, Arg<ann::EncodingDefinitionKey> key, bool collection)
        {
            const encoding::EncodingSchema& schema = flat_encoder_of(encoder)->schema();
            if (!schema.custom())
                throw nb::value_error("mymyr: encoding: the encoder's schema binds no relation definition");
            return definition_index(schema, key, collection, collection ? "collections" : "inputs");
        },
        "encoder"_a, "key"_a, "collection"_a = false,
        "The index of an input (or collection) of the encoder's definition, by handle or name.");
    define_spec_preset(module);

    nb::enum_<encoding::LiteralKind>(module, "LiteralKind", nb::is_arithmetic(),
                                     "What decides the truth of a ground atom in an instance's states (literal_slots).")
        .value("FLUENT", encoding::LiteralKind::Fluent, "The atom has a fluent slot.")
        .value("DERIVED", encoding::LiteralKind::Derived, "The atom has a derived slot.")
        .value("STATIC_TRUE", encoding::LiteralKind::StaticTrue,
               "The atom is over a static predicate and holds in every state.")
        .value("STATIC_FALSE", encoding::LiteralKind::StaticFalse,
               "The atom is over a static predicate and holds in no state.")
        .value("UNREACHABLE", encoding::LiteralKind::Unreachable,
               "The atom is over a fluent or derived predicate but has no slot: it holds in no state.")
        .value("INVALID", encoding::LiteralKind::Invalid,
               "The task id, the predicate, an object or the -1 padding is out of range.");
    module.def(
        "_definition_inputs",
        [](PyFlatEncoder& self, const InputsArg& inputs, bool required)
        {
            if (!self.encoder->schema().custom())
                throw nb::value_error("mymyr: encoding: the encoder's schema binds no relation definition with inputs");
            const nb::dict given = inputs ? nb::dict(*inputs) : nb::dict();
            return definition_inputs(self.encoder->schema(), &given, required);
        },
        "encoder"_a, "inputs"_a.none(), "required"_a,
        "The value of each input of the encoder's definition in `inputs` (by handle or name), None for one it does not "
        "give, in definition order. With `required`, a required input that it does not give raises ValueError.");
    module.def(
        "_constant_width",
        [](LiteralSourceArg source)
        { return encoding::detail::k_constant_objects + literal_source(source).context->max_arity(); },
        "source"_a, "The columns of a constant literal of the source's encodings (3 + the context's max_arity).");
    module.def("_literal_slots", &literal_slots, "source"_a, "predicates"_a, "objects"_a, "task_ids"_a.none(),
               "(kind uint8 [N], slot int32 [N]) of N literals given as arrays (mymyr.encoding.literal_slots).");
    module.def(
        "_literal_slot_counts",
        [](LiteralSourceArg source)
        {
            const LiteralSource s = literal_source(source);
            const encoding::detail::ContextView view = s.context->view();
            std::vector<i32> out;
            out.reserve(usize{view.num_instances} * 2);
            for (u32 i = 0; i < view.num_instances; ++i)
            {
                const encoding::detail::InstanceView v = encoding::detail::instance_view(view, i);
                out.push_back(static_cast<i32>(v.fluent_slots));
                out.push_back(static_cast<i32>(v.derived_slots));
            }
            return nb::typed<nb::object, ann::Any>(numpy_array(std::move(out), {usize{view.num_instances}, 2}));
        },
        "source"_a, "int32 [instances, 2]: the fluent and the derived slots of each instance of the source.");
    module.def(
        "_literal_texts",
        [](LiteralSourceArg source, I32Vector keys, i64 task)
        {
            const LiteralSource s = literal_source(source);
            std::vector<std::string> out;
            out.reserve(keys.shape(0));
            for (const i32 key : span_of(keys))
                out.push_back(key == -1 ? std::string() : encoding::literal_text(*s.context, task, key));
            return out;
        },
        "source"_a, "keys"_a, "task"_a,
        "The literals that literal keys name in instance `task` (mymyr.encoding.literal_text).");
    module.def("_literal_masks", &literal_masks, "source"_a, "predicates"_a, "objects"_a, "positive"_a, "rows"_a,
               "num_rows"_a, "task_ids"_a.none(), "layers"_a.none(), "num_layers"_a, "fixed"_a,
               "instance_constants"_a = false,
               "(pos, neg, derived_pos, derived_neg, unsatisfiable, constants) of literals given as arrays "
               "(mymyr.encoding.literal_masks).");
    module.def("_named_literal_masks", &named_literal_masks, "source"_a, "rows"_a, "task_ids"_a.none(), "layered"_a,
               "fixed"_a, "instance_constants"_a = false,
               "(pos, neg, derived_pos, derived_neg, unsatisfiable, constants) of rows of literals as Task.literal "
               "takes them (mymyr.encoding.goal_masks, subgoal_masks, history_masks).");
    module.def("_named_history_actions", &named_history_actions, "source"_a, "rows"_a, "task_ids"_a.none(),
               "(schema int32 [N, H], binding int32 [N, H, label_width]) of rows of history steps' actions as "
               "Task.action takes them, None for a step without one (mymyr.encoding.history_masks).");
    module.def("_collate", [](const std::vector<PyFlatBatch>& batches)
    {
        if (batches.empty())
            throw nb::value_error("mymyr: encoding: collate needs at least one batch");
        const encoding::EncodingSchema& schema = *batches.front().schema;
        std::vector<std::shared_ptr<const rl::ArrayBundle>> arrays;
        arrays.reserve(batches.size());
        for (const auto& b : batches)
        {
            if (b.sizes && b.sizes->overflowed())
                throw nb::value_error("mymyr: encoding: cannot collate an overflowed batch");
            arrays.push_back(b.arrays);
        }
        std::shared_ptr<const rl::ArrayBundle> result;
        {
            nb::gil_scoped_release release;
            result = encoding::collate(arrays, schema.custom() ? schema.spec().get() : nullptr);
        }
        return PyFlatBatch{std::move(result), batches.front().schema, batches.front().framework, std::nullopt, {}};
    }, "batches"_a,
       "Concatenates host batches of one schema, table and layout, shifting offsets and entity ids (also those of the "
       "collections of a relation definition; entity references stay graph-local).");

    nb::class_<PyEncodingSchema> schema_class(
        module, "EncodingSchema",
        "The relation catalog of an encoding: the relations a batch of encoded states holds, sorted by name, with their "
        "arities and slot roles. It depends on the domain of the task or table and on the options, never on the "
        "instances, so tables over the same domain agree on the relation ids.");
    static const std::string schema_doc =
        std::string("The catalog of the domain of `table` (a Task, TaskHandle or TaskTable) under the options. ") +
        k_option_doc + k_horizon_option_doc + k_unsatisfied_at_doc;
    define_init<HorizonArgs::Optional>(
        schema_class,
        [](PyEncodingSchema* self, const TableRef& reference, const encoding::FlatOptions& options,
           const encoding::EncodingSpec* spec)
        {
            new (self) PyEncodingSchema{
                spec ? encoding::EncodingSchema::create(*reference.table, *spec, encoding::physical_options(options))
                     : encoding::EncodingSchema::create(*reference.table, options)};
        },
        schema_doc.c_str());
    define_schema_properties(schema_class,
                             [](const PyEncodingSchema& self) -> const encoding::EncodingSchema& { return *self.schema; });

    nb::class_<PyFlatBatch> batch(
        module, "FlatBatch",
        "The graphs of a batch of states: one graph per row, with the tuples of every relation of the schema. The arrays "
        "are read-only and keep the batch alive; every export shares their memory.");
    batch.def_prop_ro("num_graphs", [](const PyFlatBatch& self) { return self.arrays->scalar("num_graphs"); },
                      "The number of graphs (states) in the batch.")
        .def_prop_ro("nbytes", &batch_nbytes,
                     "The sum of the output arrays' bytes, including unused capacity. Excludes scalars, alignment, "
                     "allocator overhead, inputs, schema and scratch.")
        .def_prop_ro("nbytes_by_array", &batch_nbytes_by_array,
                     "A dict of output array names to payload bytes (shape times dtype size), including unused "
                     "capacity. Computed from metadata without exporting the arrays.")
        .def_prop_ro("num_relations", [](const PyFlatBatch& self) { return self.arrays->scalar("num_relations"); },
                     "The number of relations of the schema the batch was encoded with.")
        .def_prop_ro(
            "table_fingerprint",
            [](const PyFlatBatch& self) { return std::bit_cast<u64>(self.arrays->scalar("table_fingerprint")); },
            "The fingerprint of the table the batch was encoded over (TaskTable.fingerprint, the encoder's "
            "table_fingerprint): its task ids index that table's instances.")
        .def_prop_ro(
            "schema", [](const PyFlatBatch& self) { return PyEncodingSchema{self.schema}; },
            "The EncodingSchema the batch was encoded for.")
        .def_prop_ro(
            "implicit_entities", [](const PyFlatBatch& self) { return self.schema->implicit_entity_arrays(); },
            "True if the batch has no entity_role and entity_ref: entity j of graph g is an object with role 0 and "
            "ref j if j < num_objects[g], else the graph's auxiliary entity (role 8, ref -1).")
        .def_prop_ro(
            "sizes",
            [](const PyFlatBatch& self) -> std::optional<nb::dict>
            {
                if (!self.sizes)
                    return std::nullopt;
                nb::dict out;
                out["entities"] = self.sizes->entities;
                out["tuples"] = self.sizes->tuples;
                out["args"] = self.sizes->args;
                out["targets"] = self.sizes->targets;
                if (self.schema->has_history())
                    out["history"] = self.sizes->history;
                if (self.schema->stores_numeric_values())
                    out["numeric"] = self.extra.numeric;
                if (self.schema->shared_statics())
                {
                    out["static_instances"] = self.extra.statics.instances;
                    out["static_tuples"] = self.extra.statics.tuples;
                    out["static_args"] = self.extra.statics.args;
                }
                out["overflow"] = self.sizes->overflowed();
                out["capacity_overflow"] = (self.sizes->overflow & encoding::k_overflow_capacity) != 0;
                out["index_overflow"] = (self.sizes->overflow & encoding::k_overflow_index) != 0;
                out["invalid_input"] = (self.sizes->overflow & encoding::k_overflow_input) != 0;
                if (self.schema->custom())
                {
                    nb::dict collections;
                    const auto& program = *self.schema->spec();
                    for (usize k = 0; k < program.collections.size() && k < self.extra.collections.size(); ++k)
                        collections[nb::str(program.collections[k].name.c_str())] = self.extra.collections[k];
                    out["collections"] = collections;
                }
                return out;
            },
            "After an encoding with capacities: the true entities, tuples, args and targets of the batch (and its "
            "history steps, if the schema has history, its numeric tuples, if it has numeric values, and with shared "
            "statics its static_instances, static_tuples and static_args) and whether it overflowed (`overflow`: the "
            "batch is all zero), "
            "because of the capacities (`capacity_overflow`) or the index type (`index_overflow`), and for a schema "
            "bound to a relation definition the entities of each collection (`collections`, by name); None "
            "otherwise.")
        .def_prop_ro(
            "action_rows",
            [](const PyFlatBatch& self)
            {
                return nb::typed<nb::object, std::optional<ann::EncodingActionRows>>(
                    self.action_rows.is_valid() ? self.action_rows : nb::none());
            },
            "The expansion rows that the action entities of a batch of encode(actions=True) stand for "
            "(mymyr.rl.ActionRows: their labels, offsets and status, without successor rows), in the batch's "
            "framework, or None for any other batch. mymyr.encoding.action_rows(batch) gives the row of each target.",
            nb::lock_self())
        .def(
            "_keep_action_rows",
            [](PyFlatBatch& self, nb::typed<nb::object, ann::EncodingActionRows> rows)
            { std::swap(self.action_rows, static_cast<nb::object&>(rows)); },
            "rows"_a.none(), nb::lock_self())
        .def(
            "as_dict",
            [](const PyFlatBatch& self, Arg<ann::Framework> framework)
            {
                const Framework target = framework.is_none() ? self.framework : parse_framework(framework);
                return ResultDict(nb::cast<nb::dict>(export_bundle(self.arrays, target, default_words(target))));
            },
            "framework"_a = nb::none(),
            "The scalars (version, num_graphs, num_relations, layout, index_dtype, schema_fingerprint, "
            "table_fingerprint, statics and, with numeric values, numeric_dtype and numeric_relations) and the arrays "
            "of the batch, zero-copy, "
            "in the framework (default: the batch's).");
    for (const auto& [name, doc] : k_batch_arrays)
        batch.def_prop_ro(name, [name = name](const PyFlatBatch& self) { return ArrayOut(batch_array(self, name)); }, doc);
    batch.def(
        "relation",
        [](nb::handle self, Arg<ann::EncodingRelationKey> relation) -> Arg<ann::EncodingRelationView>
        {
            const PyFlatBatch& b = nb::cast<const PyFlatBatch&>(self);
            u32 id = 0;
            if (nb::isinstance<encoding::RelationHandle>(relation))
                id = b.schema->find(nb::cast<const encoding::RelationHandle&>(relation));
            else if (nb::isinstance<nb::str>(relation))
            {
                const std::optional<u32> found = b.schema->find(nb::cast<std::string>(relation));
                if (!found)
                    throw nb::value_error(("mymyr: encoding: the schema has no relation '" +
                                           nb::cast<std::string>(relation) + "'")
                                              .c_str());
                id = *found;
            }
            else
                throw nb::type_error("mymyr: encoding: relation is a RelationHandle of the schema's definition or a "
                                     "relation name");
            const encoding::Relation& r = b.schema->relation(id);
            return Arg<ann::EncodingRelationView>(
                nb::module_::import_("mymyr.encoding._spec").attr("RelationView")(self, id, r.name, r.arity));
        },
        "relation"_a,
        "The tuples of one relation (a RelationHandle of the schema's definition or a relation name): a "
        "mymyr.encoding.RelationView with its schema id, the batch's resident arrays and the segment of each graph "
        "(graph-major, a relation spans one segment per graph, apart from each other); its decode() copies the "
        "tuples to the host for inspection.");
    batch.def(
        "nodes",
        [](nb::handle self, Arg<ann::EncodingCollectionKey> nodes) -> Arg<ann::EncodingNodeSetView>
        {
            const PyFlatBatch& b = nb::cast<const PyFlatBatch&>(self);
            if (!b.schema->custom())
                throw nb::value_error("mymyr: encoding: the batch's schema declares no node set");
            const u32 k = definition_index(*b.schema, nodes, true, "nodes");
            const encoding::SpecProgram::Collection& c = b.schema->spec()->collections[k];
            std::vector<std::string> fields;
            for (const encoding::SpecProgram::CollectionField& f : c.fields)
                fields.push_back(f.name);
            encoding::SpecProgram::CollectionArrays own = c.arrays();
            std::vector<std::string> arrays{std::move(own.offsets), std::move(own.entity)};
            arrays.insert(arrays.end(), std::make_move_iterator(own.fields.begin()),
                          std::make_move_iterator(own.fields.end()));
            return Arg<ann::EncodingNodeSetView>(
                nb::module_::import_("mymyr.encoding._spec")
                    .attr("NodeSetView")(self, k, c.name, nb::tuple(nb::cast(fields)), nb::tuple(nb::cast(arrays))));
        },
        "nodes"_a,
        "The nodes of one declared set of the schema's definition (a NodeSet or its name): a "
        "mymyr.encoding.NodeSetView with the batch's resident offsets, entity and field arrays; its decode() "
        "copies them to the host per graph.");
    batch.def_static(
        "from_arrays",
        [](const PyEncodingSchema& schema, BatchArraysArg arrays, SizesArg sizes, Arg<ann::Framework> framework)
        {
            const nb::object none = nb::none();
            return batch_from_arrays(schema, arrays, sizes ? nb::handle(*sizes) : nb::handle(none), framework);
        },
        "schema"_a, "arrays"_a, nb::kw_only(), "sizes"_a = nb::none(), "framework"_a = nb::none(),
        "The batch of `schema` (an EncodingSchema) that `arrays` holds: the dictionary `as_dict` gives (also after "
        "numpy.savez and numpy.load, which turn the scalars into 0-d arrays). The arrays are copied, so the batch owns "
        "its memory, and checked against the array contract of the schema: names, dtypes and shapes, the offsets, the "
        "entity roles and references, the order and uniqueness of the tuples. ValueError (\"mymyr: encoding: ...\") "
        "names the first violation, among them a batch of another schema (its `schema_fingerprint` differs) or a "
        "version of the format this build does not read. The scalars are those of the schema's batches (the numeric "
        "ones with numeric values, the Simple ones with the Simple graph); `table_fingerprint` is kept as it is, so "
        "the batch collates with the batches of its table only. `sizes`: the dictionary `sizes` of a batch encoded "
        "with capacities (with its numeric and static block sizes), which makes the arrays with their capacities' "
        "sizes a batch again; they must match the offsets (and of a schema bound to a relation definition, its "
        "`collections` and the batch's size words, the array `sizes`, also when it overflowed), "
        "and a batch whose sizes say it overflowed passes the same checks and must in addition be all zero. framework: "
        "the framework of the batch's exports (default NumPy).");

    nb::class_<PyFlatEncoder> encoder_class(
        module, "FlatRelationEncoder", nb::is_weak_referenceable(),
        "Encodes states into relational graphs: one graph per state, with the instance's objects as entities (plus one "
        "auxiliary entity when a nullary tuple over it exists) and, for every relation of the schema, the tuples of the state's "
        "fluent, derived and static atoms. A graph holds nothing that its state and instance do not have.");
    static const std::string encoder_doc =
        std::string("The encoder of a Task, TaskHandle or one-domain TaskTable under the options of EncodingSchema, "
                    "except the horizon options (FlatHorizonEncoder encodes horizons). ") +
        k_option_doc;
    define_init<HorizonArgs::Absent>(
        encoder_class,
        [](PyFlatEncoder* self, const TableRef& reference, const encoding::FlatOptions& options,
           const encoding::EncodingSpec* spec)
        {
            new (self) PyFlatEncoder{
                reference, spec ? encoding::FlatEncoder::create(reference.table, *spec, encoding::physical_options(options))
                                : encoding::FlatEncoder::create(reference.table, options)};
            if (spec)
                self->spec = nb::cast(*spec);
        },
        encoder_doc.c_str());
    define_encoder_common(encoder_class, "FlatRelationEncoder");
    module.def(
        "_capacity_counts",
        [](const PyFlatEncoder& self, Arg<ann::EncodingTableSource> table, u64 graphs, bool actions,
           u64 history, const InputShapesArg& input_shapes, const InputTotalsArg& totals_of) -> ResultDict
        {
            const std::vector<u64> totals = input_totals(self.encoder->schema(), totals_of);
            const std::vector<u64> extents = input_extents(self.encoder->schema(), input_shapes);
            nb::object source = nb::borrow(table);
            if ((nb::isinstance<PyTask>(source) || nb::isinstance<PyHandle>(source)) &&
                !owner_of(source).core->task->atoms().frozen())
                source = frozen_task(source);
            const TableRef reference = table_of(source);
            const encoding::FlatEncoder& encoder = *self.encoder;
            encoding::CapacityBounds b;
            {
                nb::gil_scoped_release release;
                // another table of the domain gets a context of its own (EncodingContext::create checks the domain)
                const auto context = reference.table.get() == &encoder.table()
                                         ? encoder.context_ptr()
                                         : encoding::EncodingContext::create(reference.table, encoder.schema_ptr());
                b = encoding::capacity_bounds(*context, {graphs, actions, history, extents, totals});
            }
            const encoding::EncodingSchema& schema = encoder.schema();
            auto value = [](u64 v) { return v == encoding::k_unbounded ? nb::none() : nb::object(nb::int_(v)); };
            nb::dict out;
            out["graphs"] = value(b.graphs);
            out["entities"] = value(b.entities);
            out["args"] = value(b.args);
            if (schema.has_targets())
                out["targets"] = value(b.targets);
            if (schema.has_history())
                out["history"] = value(b.history);
            if (schema.stores_numeric_values())
                out["numeric"] = value(b.numeric);
            if (schema.shared_statics())
            {
                out["static_instances"] = value(b.static_instances);
                out["static_args"] = value(b.static_args);
            }
            if (actions && schema.reads_actions())
                out["successors"] = value(b.successors);
            nb::list tuples;
            for (u64 v : b.relation_tuples)
                tuples.append(value(v));
            out["relation_tuples"] = tuples;
            out["relation_exact"] = std::vector<bool>(b.relation_exact.begin(), b.relation_exact.end());
            if (schema.custom() && !b.collections.empty())
            {
                nb::dict collections;
                for (usize k = 0; k < b.collections.size(); ++k)
                    collections[nb::str(schema.spec()->collections[k].name.c_str())] = value(b.collections[k]);
                out["collections"] = collections;
            }
            out["reason"] = b.unbounded_reason;
            return nb::borrow<ResultDict>(out);
        },
        "encoder"_a, "table"_a, "graphs"_a, "actions"_a, "history"_a, "input_shapes"_a = nb::none(),
        "input_totals"_a = nb::none(),
        "The bounds of encoding::capacity_bounds for `encoder`'s schema over `table` (None: unbounded); "
        "encoding.FlatRelationEncoder.capacity_bounds wraps them.");
    encoder_class.def(
        "capacity_bounds",
        [](nb::handle self, Arg<ann::EncodingBoundsSource> table_or_suite, IntArg graphs, bool actions,
           bool drop_noops, IntArg history, const InputShapesArg& input_shapes,
           const InputTotalsArg& totals) -> ResultDict
        {
            return nb::borrow<ResultDict>(
                nb::module_::import_("mymyr.encoding._capacity")
                    .attr("capacity_bounds")(self, table_or_suite, graphs, actions, drop_noops, history,
                                             input_shapes ? nb::object(*input_shapes) : nb::none(),
                                             totals ? nb::object(*totals) : nb::none()));
        },
        "table_or_suite"_a, "graphs"_a, nb::kw_only(), "actions"_a = true, "drop_noops"_a = false, "history"_a = 0,
        "input_shapes"_a = nb::none(), "input_totals"_a = nb::none(),
        "Capacities that no batch of `graphs` rows over `table_or_suite` (a Task, TaskHandle or TaskTable of this "
        "encoder's domain, or a TaskSuite: its tables of this domain) exceeds, computed from the instances and the "
        "schema alone: a mymyr.encoding.CapacityBounds, a dict usable as `capacities` of encode and as "
        "BatchedEnv(obs_capacities=...), with the tuples of each relation in `relation_tuples` and which bounds are "
        "exact in `exact`. actions: the rows bring expansion rows (obs_actions=True): the action relations get the "
        "ground actions that the delete relaxation reaches, and the dict 'successors' with drop_noops "
        "(obs_drop_noops=True). history: with history relations, the most steps of a row (0: history_max_steps). "
        "input_shapes: for a schema bound to a relation definition, the most rows that a graph has in each input of "
        "rows, by handle or name: an int, or the shape [N, K, ...] of a column; the dict then has 'collections', the "
        "entities of each collection by name, for capacities. input_totals: the most rows of such an input that all "
        "graphs have together, by handle or name, where few of them have many rows (ragged rows): what is made of the "
        "rows is then bounded by these rows, not by `graphs` times the most rows of one.");
    encoder_class
        .def("encode", &encode, "states"_a = nb::none(), "task_ids"_a = nb::none(), nb::kw_only(),
             "derived"_a = nb::none(), "goals"_a = nb::none(), "actions"_a = nb::none(), "subgoals"_a = nb::none(),
             "history"_a = nb::none(), "framework"_a = nb::none(), "threads"_a = 1, "pool"_a = nb::none(),
             "capacities"_a = nb::none(), "into"_a = nb::none(), "inputs"_a = nb::none(), "previous"_a = nb::none(),
             "previous_derived"_a = nb::none(),
             "Encodes the rows `states` (an array of state words [N, W] of any DLPack framework, u64 words or u32 "
             "halves [N, 2W], or a State or list of States) into one graph each. task_ids: the instance of each row "
             "(required for a table of several instances). previous: the state before each row, in the form of the "
             "states, for an encoder with added or kept parts of the goals (`reads_previous`), which needs it, and for "
             "no other one: the goals of a row are compared with the same goals in it. At the first state of an "
             "episode pass the state itself: then no goal is newly satisfied or unsatisfied. previous_derived: their "
             "derived atom words, as `derived`. derived: the derived atom words of each row [N, D] (default: evaluated "
             "here). goals: a goal for every row instead of its instance's goal, (goal_pos, goal_neg) or "
             "(goal_pos, goal_neg, goal_derived_pos, goal_derived_neg): masks over the fluent (derived) atom slots "
             "[N, W] ([N, D]), or [1, W] for one goal shared by all rows, as `rl.goal_masks` returns them, or the "
             "GoalMasks of `mymyr.encoding.goal_masks` (goals from lists of literals); the "
             "goal relations then hold exactly these literals (no constant part), and goal_complete is 1. "
             "Under include_derived='domain' a derived bit of a helper atom (in the goals, subgoal layers or encoded "
             "history steps) raises ValueError naming the literal: the encoding has no relation for it. "
             "With subgoal layers, repeated_literals decides which levels hold these literals. "
             "`rl.goal_masks` gives the instance's goal over fluent slots only, no derived masks, so that a "
             "call with them equals a call without `goals` only for an instance whose complete goal has no literal "
             "over a static or derived predicate or over an atom without a slot. "
             "actions: the mymyr.rl.Expansion of the same states over the same table (rl.expand(table, states, "
             "task_ids)): the action relations then hold one tuple (action entity, objects...) per distinct ground "
             "action among the expansion rows of each state, in lexicographic order of the objects, and "
             "`entity_ref` of an action entity is the index of its first row among the rows of its own state "
             "(apply that action with expansion.succ[expansion.offsets[g] + entity_ref]); for an expansion "
             "with an `index` (rl.expand(..., drop_noops=True)) it is the row's `index`, its position in the "
             "state's full canonical order (encoding.action_rows finds the row). Without it the "
             "action relations are empty. The expansion must be over the encoder's own table or over tasks that "
             "have, per instance, the same fingerprint and atom encoding. The rows must be in canonical order "
             "(rl.expand's default); an expansion made with witness_pruning=True gives the pruned set of actions. "
             "Rows given as arrays are taken too, the `action_rows` of another batch (mymyr.rl.ActionRows) or "
             "(schema, binding, offsets), int32 arrays in host memory: their labels are checked against the "
             "instances, a `status` with bit 0 (the expansion overflowed) makes the batch overflow with capacities "
             "and raises ValueError without, and bit 1 (an invalid row) raises ValueError. "
             "subgoals: the subgoal layers of each row, (pos, neg) or (pos, neg, derived_pos, derived_neg): masks "
             "[N, L, W] ([N, L, D]), or [1, L, W] for layers shared by all rows, with L at most max_goal_level; layer "
             "l fills the relations of level l + 1, with repeated_literals deciding the placement of literals "
             "listed at several levels. history: the history of each row, (pos, neg, dt), (pos, neg, dt, count), (pos, "
             "neg, dt, count, derived_pos, derived_neg) or (pos, neg, dt, count, derived_pos, derived_neg, "
             "action_schema, action_binding): masks [N, H, W] ([N, H, D]) of its steps oldest first, dt "
             "[N, H] integers and count [N] the valid steps of each row (a prefix; None: all H); only the newest "
             "history_max_steps of them are encoded. With history_actions, action_schema [N, H] (-1: none) and "
             "action_binding [N, H, B] give the action of each step: its schema in the table's numbering and its "
             "objects, instance-local, -1 past the schema's parameters (rl.Expansion.schema and .binding); the "
             "derived pair and, for steps of actions alone, the masks may then be None. "
             "`mymyr.encoding.subgoal_masks` (a LayerMasks) and `history_masks` build both from lists of literals "
             "and actions. "
             "The arrays of the result are in `framework` (default: that of `states`; NumPy for States). Raises "
             "ValueError for invalid input. threads: graphs are split over this many threads (0: one per "
             "hardware thread; a batch of 1024 graphs or fewer is encoded on the calling thread); the encoder keeps "
             "pools of that size (calls running at once each take one), rebuilt when the count changes. pool: a "
             "mymyr.rl.ThreadPool to use instead (it takes precedence over threads; one batch at a time runs on it). "
             "The result does not depend on either. "
             "capacities: a dict with the keys 'graphs', 'entities', 'args' (and 'targets' with `targets`, "
             "'history' with history, 'numeric' with numeric values, 'static_instances' and 'static_args' with "
             "statics='shared'); the batch then has relation_args, the entity arrays, the target arrays, the "
             "history arrays and numeric_values of exactly the capacities' sizes (the first sizes['entities'] / "
             "sizes['args'] / sizes['targets'] / sizes['history'] entries hold the encoding, the rest is "
             "zero) and `sizes` reports the true sizes. The Simple arrays have 'entities' + 'args' nodes and 2 * "
             "'args' edges (edge_index is [2, 2 * 'args']), the first sizes['entities'] + sizes['tuples'] nodes and "
             "2 * sizes['args'] edges holding the graph. A batch that does not fit its "
             "capacities (or the index type) is all zero and has sizes['overflow'] "
             "set; nothing raises. into: a FlatBatch that an earlier call with the same capacities made for the same "
             "number of rows of this schema and table; the encoding then overwrites its arrays in place (all of them, "
             "the static blocks of the call's instances included) and the call returns it, with `sizes` updated (it "
             "needs capacities; ValueError if the batch does not fit the call). Every array "
             "or tensor exported from that batch changes with it and nothing waits for readers, so use it only once "
             "the batch's previous contents are no longer read. Rows (and task_ids, derived, goals, subgoals, history) "
             "in CUDA memory are encoded on the device into torch tensors: a DeviceFlatBatch is returned, actions is "
             "their expansion on the device, into and pool are refused and threads has no effect. inputs: the inputs "
             "of a schema bound to a relation definition (FlatRelationEncoder(table, spec=...)), a dict from an input "
             "handle or name to its arrays (int32; other integer types are converted): state words [N, W] like the "
             "states; rows as (count [N], *columns [N, K, ...] in name order), {'count': ..., '<column>': ..., 'head': "
             "..., 'first': ...}, {'offsets': [N + 1], '<column>': [offsets[N], ...]} without padding, or for the ring "
             "layout mymyr.encoding.RowRing(count, head, **columns) or a recorder's mymyr.rl.Trace (Rows describes the "
             "columns). A tree (spec.input.tree) takes a HorizonView, or {'nodes': ..., 'edges': ...}, and supplies "
             "the states: the call leaves `states` out, and the task ids of a view are those of the call. "
             "A missing optional input (absent "
             "or None) is empty. Counts outside [0, K], ring heads outside [0, K), and of live rows objects outside "
             "the row's instance and references outside what they name raise ValueError naming the row and the input; "
             "rows past a count are never read. The batch then has each collection's <name>_offsets, <name>_entity and "
             "<name>_<field> arrays and the size words `sizes` (FlatBatch.relation and FlatBatch.nodes view them); "
             "with capacities, capacities['collections'] gives the entities of each collection by name or handle.")
        .def(
            "reserve_device",
            [](nb::handle self, IntArg graphs, Arg<ann::Any> device, StreamArg stream)
            {
                nb::module_::import_("mymyr.encoding._device").attr("reserve")(self, graphs, device, stream);
            },
            "graphs"_a, nb::kw_only(), "device"_a = nb::none(), "stream"_a = nb::none(),
            "Makes the device workspace of `stream` (a torch.cuda.Stream or a cudaStream_t; default: torch's current "
            "stream of `device`, default the current CUDA device) hold batches of up to `graphs` rows, uploading the "
            "encoder's context to the device if needed. Exact encodes reserve on demand. Capacity encodes use "
            "torch-owned scratch and need no reservation, including during capture. "
            "Raises ValueError for options the device does not encode.")
        .def(
            "release_device",
            [](nb::handle self, Arg<ann::Any> device, StreamArg stream)
            {
                nb::module_::import_("mymyr.encoding._device").attr("release")(self, device, stream);
            },
            nb::kw_only(), "device"_a = nb::none(), "stream"_a = nb::none(),
            "Frees the device workspace of `stream`, or of every stream of `device` (default: the current CUDA device) "
            "without one. The uploaded context stays with the encoder. Captured capacity scratch belongs to its graph.")
        .def(
            "stream",
            [](PyFlatEncoder& self, Arg<ann::Framework> framework)
            {
                return PyFlatStream{nb::borrow(nb::find(&self)), parse_framework(framework),
                                    std::make_unique<encoding::FlatStream>(self.encoder)};
            },
            nb::kw_only(), "framework"_a = nb::none(),
            "An append-only stream of rows for this encoder (FlatStream). framework: the framework of the batches its "
            "flushes return (default NumPy).")
        .def(
            "device_stream",
            [](nb::handle self, IntArg capacity, Arg<ann::Any> device, bool goals, bool derived, bool derived_goals,
               IntArg constant_literals, IntArg history, bool history_literals, bool history_derived,
               const InputShapesArg& input_shapes, bool subgoals, bool derived_subgoals, IntArg actions)
            {
                return Arg<ann::EncodingDeviceStream>(nb::module_::import_("mymyr.encoding._device").attr("DeviceFlatStream")(
                    self, capacity, "device"_a = device, "goals"_a = goals, "derived"_a = derived,
                    "derived_goals"_a = derived_goals, "constant_literals"_a = constant_literals, "history"_a = history,
                    "history_literals"_a = history_literals, "history_derived"_a = history_derived,
                    "input_shapes"_a = input_shapes ? nb::object(*input_shapes) : nb::none(), "subgoals"_a = subgoals,
                    "derived_subgoals"_a = derived_subgoals, "actions"_a = actions));
            },
            "capacity"_a, nb::kw_only(), "device"_a = nb::none(), "goals"_a = false, "derived"_a = false,
            "derived_goals"_a = false, "constant_literals"_a = 0, "history"_a = 0, "history_literals"_a = true,
            "history_derived"_a = false, "input_shapes"_a = nb::none(), "subgoals"_a = false,
            "derived_subgoals"_a = false, "actions"_a = 0,
            "A ring of CUDA rows bound to the current torch stream, with capturable append and capacity flush. "
            "constant_literals: the constant literals of its goal, and of its subgoal layers, each row can hold (needs "
            "goals or subgoals). subgoals: each row holds max_goal_level subgoal layers (over the derived slots too "
            "with derived_subgoals). actions: the expansion rows of all its rows together that the ring can hold; "
            "every append then gives the expansion of its rows. history: the history "
            "steps each row can hold (needs a schema with history), with their literal masks (history_literals; False: "
            "steps of actions alone, for history_actions), their derived masks (history_derived) and, with "
            "history_actions, their actions. input_shapes: with a custom schema whose definition has inputs, the "
            "most rows that a graph has in each input of rows, by handle or name; appends then take "
            "inputs= as encode does.")
        .def(
            "mutable_stream",
            [](PyFlatEncoder& self, Arg<ann::Framework> framework)
            {
                return PyFlatMutableStream{nb::borrow(nb::find(&self)), parse_framework(framework),
                                           std::make_unique<encoding::FlatMutableStream>(self.encoder)};
            },
            nb::kw_only(), "framework"_a = nb::none(),
            "A stream of rows under indices you choose, whose rows can be replaced and removed (FlatMutableStream). "
            "framework: the framework of the batches its flushes return (default NumPy).")
    ;

    nb::class_<PySimpleEncoder, PyFlatEncoder> simple_class(
        module, "SimpleEncoder",
        "Encodes states into homogeneous graphs with integer node and edge labels, the form that standard graph neural "
        "networks consume: one graph per state with a node for each entity (an object, the auxiliary entity, a goal, "
        "action or history entity, ...) and a node for each tuple of the relational encoding, and, for every position of "
        "a tuple, an edge from the entity at that position to the tuple's node and one back. A node's label is the role of "
        "its entity or, after the roles, the relation of its tuple (schema.simple_label_names); an edge's label is its "
        "position k, or K + k for the reverse edge, K the largest arity of a relation. The graph is exactly the "
        "relational encoding's tuples: nothing is merged or renumbered, and a graph holds nothing that its state and "
        "instance do not have. A batch has the arrays node_offsets, node_label, edge_offsets, edge_index and "
        "edge_label next to task_ids, num_objects, entity_offsets, entity_role and entity_ref, and no relation arrays. "
        "It is a FlatRelationEncoder with outputs=('simple',): encode, stream and the capacity form are the same, on "
        "the host and on a CUDA device, which refuses numeric relations (include_numeric=False leaves them out).");
    static const std::string simple_doc =
        std::string("The Simple encoder of a Task, TaskHandle or one-domain TaskTable under the options of "
                    "FlatRelationEncoder, except outputs, which is fixed. A layout other than 'graph' and emit_counts=False "
                    "are refused (a batch has no relation arrays for them to shape), and so are entity_arrays='auto' "
                    "(the graph keeps the entity arrays) and predicate_virtual_nodes (an atom's label names its "
                    "predicate). ") +
        k_option_doc;
    define_init<HorizonArgs::Simple>(
        simple_class,
        [](PySimpleEncoder* self, const TableRef& reference, const encoding::FlatOptions& options)
        { new (self) PySimpleEncoder{reference, encoding::FlatEncoder::create(reference.table, options)}; },
        simple_doc.c_str());
    define_reduce(simple_class, "SimpleEncoder");

    nb::class_<PyFlatHorizonEncoder> horizon_class(
        module, "FlatHorizonEncoder", nb::is_weak_referenceable(),
        "Encodes horizons into relational graphs: one graph per root state, holding the root and the nodes below it (a "
        "node is a state reached from the root by a path of actions) as state entities, next to the instance's objects "
        "(and the auxiliary entity when a nullary tuple exists). The relations hold the facts of the nodes (anchored by "
        "their state entity), the goal literals of the root, the goal's satisfaction at the nodes, what a node adds to or "
        "deletes from its root (the delta mode) and the edges of the horizon: one action tuple (the action relations, "
        "with the action's objects) and, with parent_relation, one `_parent_` tuple per edge. The nodes and edges are "
        "given as a HorizonView (mymyr.encoding.HorizonView; `rl.expand` rows have this form). Streams do not encode "
        "horizons. The device encodes horizon views of any depth into torch arrays.");
    static const std::string horizon_doc =
        std::string("The horizon encoder of a Task, TaskHandle or one-domain TaskTable. horizon_mode ('full', 'delta' or "
                    "'action') is required; `history` is not an option of a horizon. ") +
        k_option_doc + k_horizon_option_doc + k_unsatisfied_at_doc;
    define_init<HorizonArgs::Required>(
        horizon_class,
        [](PyFlatHorizonEncoder* self, const TableRef& reference, const encoding::FlatOptions& options)
        { new (self) PyFlatHorizonEncoder{reference, encoding::FlatEncoder::create(reference.table, options)}; },
        horizon_doc.c_str());
    define_encoder_common(horizon_class, "FlatHorizonEncoder");
    horizon_class.def(
        "encode", &encode_horizon, "view"_a, nb::kw_only(), "derived"_a = nb::none(), "goals"_a = nb::none(),
        "subgoals"_a = nb::none(), "framework"_a = nb::none(), "threads"_a = 1, "pool"_a = nb::none(),
        "capacities"_a = nb::none(),
        "Encodes the horizons of `view` (a HorizonView: its attributes `nodes`, `node_offsets`, `edge_offsets`, "
        "`edge_src`, `edge_dst`, `edge_schema`, `edge_binding` and `task_ids`) into one graph each. nodes: the node rows "
        "[M, W] (state words of any DLPack framework, u64 words or u32 halves [M, 2W], or a list of States); graph g's "
        "nodes are the rows node_offsets[g] to node_offsets[g + 1] (node_offsets [G + 1] int32 from 0, strictly "
        "ascending), its first row is the root and node k of the graph is row node_offsets[g] + k. The edges of graph "
        "g are the entries edge_offsets[g] to edge_offsets[g + 1] of edge_src and edge_dst [E] (graph-local node "
        "indices: the edge leads from node edge_src to node edge_dst), edge_schema [E] (the action schema) and "
        "edge_binding [E, L] (the action's objects, L at least the table's label width): they give the action and "
        "parent tuples one per edge, in the order of the edges, without sorting or removing duplicates; the arrays a "
        "schema does not read may be None. task_ids: the instance of each graph [G] (required for a table of several "
        "instances). derived: the derived atom words of each node row [M, D] (default: evaluated here). goals, "
        "subgoals: as in FlatRelationEncoder.encode, but per graph [G, ...] (or one row shared by all graphs). "
        "framework, threads, pool and capacities are as in FlatRelationEncoder.encode (capacities' 'graphs' bounds the "
        "horizons, not the node rows, and it needs the key 'targets': the candidate nodes). A state entity's "
        "`entity_ref` is the node's index in its graph, so the row of the node in `nodes` is node_offsets[g] + "
        "entity_ref. Raises ValueError (\"mymyr: encoding: ...\", naming the graph) for invalid input.");

    nb::class_<PyFlatRootedHorizonEncoder, PyFlatHorizonEncoder> rooted_class(
        module, "FlatRootedHorizonEncoder",
        "A FlatHorizonEncoder for horizons seen from their root: the root is an encoded state entity (`target:0`) that is "
        "not a target candidate, and the `_parent_` relation holds the edges. The parents of a node are the sources of "
        "the `_parent_` edges into it (parallel edges count once, every distinct parent counts, a self-loop does not, and "
        "with root_policy 'exclude' the root's edges are no parent edges). With `sibling_relation` the relation "
        "`_sibling_` holds every ordered pair (i, j) of different nodes with a parent in common, and with "
        "`cousin_relation` the relation `_cousin_` every ordered pair (i, j) of different nodes with a parent p of i and a "
        "parent q of j that are different siblings. Both are sets over the merged nodes of the horizon, in ascending "
        "(i, j) order. It encodes what FlatHorizonEncoder encodes, with other defaults: horizon_mode 'full', root_policy "
        "'encode_only', parent_relation True.");
    static const std::string rooted_doc =
        std::string("The rooted horizon encoder of a Task, TaskHandle or one-domain TaskTable. ") + k_option_doc +
        k_horizon_option_doc + k_unsatisfied_at_doc;
    define_init<HorizonArgs::Rooted>(
        rooted_class,
        [](PyFlatRootedHorizonEncoder* self, const TableRef& reference, const encoding::FlatOptions& options)
        { new (self) PyFlatRootedHorizonEncoder{reference, encoding::FlatEncoder::create(reference.table, options)}; },
        rooted_doc.c_str());
    define_reduce(rooted_class, "FlatRootedHorizonEncoder");

    constexpr const char* transition_encode_doc =
        "Encodes the transitions of the rows `states` (an array of state words [N, W] of any DLPack framework, or a State "
        "or list of States) into one graph each: the horizon of depth one of a row, where node 0 is the row and node k "
        "its k-th successor (one node per successor, none merged, in the order of rl.expand), with one edge per "
        "successor. It equals `FlatHorizonEncoder.encode(mymyr.encoding.horizon(table, states, depth=1, merge=False))` "
        "for an encoder with the same options. task_ids, derived, goals, subgoals, framework, threads, pool and capacities "
        "are as in FlatRelationEncoder.encode (derived: the derived atom words of the rows; it needs `actions` with "
        "derived atoms, rl.expand(..., derived=True)). actions: the rl.Expansion of the same states over the same table "
        "(default: expanded here); its successor rows are encoded, so an expansion made with witness_pruning=True "
        "gives the pruned transitions. A state's successor equal to the state is a node of its own and the edge leads "
        "to it.";
    nb::class_<PyFlatTransitionEncoder> transition_class(
        module, "FlatTransitionEncoder", nb::is_weak_referenceable(),
        "Encodes the transitions of states: one graph per state holding the state and its successors as state entities "
        "next to the instance's objects, each successor with its facts (horizon_mode 'full') and the action that leads "
        "to it (the action relations). The state itself is not encoded by default (root_policy 'exclude'): a graph is "
        "the state's successors.");
    static const std::string transition_doc =
        std::string("The transition encoder of a Task, TaskHandle or one-domain TaskTable under the options of "
                    "EncodingSchema. root_policy ('exclude', 'encode_only' or 'include') says how the state takes part "
                    "and parent_relation adds a `_parent_` tuple for each successor; the horizon mode is fixed. ") +
        k_option_doc + k_unsatisfied_at_doc;
    define_init<HorizonArgs::Transition>(
        transition_class,
        [](PyFlatTransitionEncoder* self, const TableRef& reference, const encoding::FlatOptions& options)
        { new (self) PyFlatTransitionEncoder{reference, encoding::FlatEncoder::create(reference.table, options)}; },
        transition_doc.c_str());
    define_encoder_common(transition_class, "FlatTransitionEncoder");
    transition_class.def("encode", &encode_transitions<PyFlatTransitionEncoder>, "states"_a, "task_ids"_a = nb::none(), nb::kw_only(),
                         "derived"_a = nb::none(), "goals"_a = nb::none(), "actions"_a = nb::none(),
                         "subgoals"_a = nb::none(), "framework"_a = nb::none(), "threads"_a = 1, "pool"_a = nb::none(),
                         "capacities"_a = nb::none(), transition_encode_doc);

    nb::class_<PyFlatTransitionEffectsEncoder> effects_class(
        module, "FlatTransitionEffectsEncoder", nb::is_weak_referenceable(),
        "Encodes the effects of the transitions of states: FlatTransitionEncoder with the delta mode, so a successor "
        "holds what it adds to and deletes from its state (nothing for a transition that leaves the state unchanged, a "
        "self-loop included) instead of its facts.");
    static const std::string effects_doc =
        std::string("The transition effects encoder of a Task, TaskHandle or one-domain TaskTable under the options of "
                    "EncodingSchema. The goal derivations 'added_satisfied' and 'added_unsatisfied' are the goal "
                    "literals that a transition adds. unsatisfied_at changes nothing here: only the full mode lists "
                    "the unsatisfied goals at every node. ") +
        k_option_doc;
    define_init<HorizonArgs::TransitionEffects>(
        effects_class,
        [](PyFlatTransitionEffectsEncoder* self, const TableRef& reference, const encoding::FlatOptions& options)
        { new (self) PyFlatTransitionEffectsEncoder{reference, encoding::FlatEncoder::create(reference.table, options)}; },
        effects_doc.c_str());
    define_encoder_common(effects_class, "FlatTransitionEffectsEncoder");
    effects_class.def("encode", &encode_transitions<PyFlatTransitionEffectsEncoder>, "states"_a, "task_ids"_a = nb::none(), nb::kw_only(),
                      "derived"_a = nb::none(), "goals"_a = nb::none(), "actions"_a = nb::none(),
                      "subgoals"_a = nb::none(), "framework"_a = nb::none(), "threads"_a = 1, "pool"_a = nb::none(),
                      "capacities"_a = nb::none(), transition_encode_doc);

    module.def("_build_horizon", &build_horizon, "table"_a, "roots"_a, "task_ids"_a = nb::none(), nb::kw_only(),
               "depth"_a = 1, "max_nodes"_a = nb::none(), "truncate"_a = false, "merge"_a = true, "threads"_a = 1,
               "pool"_a = nb::none(), "The arrays of mymyr.encoding.horizon.");
    module.def("_build_horizon_of_space", &build_horizon_of_space, "space"_a, "roots"_a = nb::none(), nb::kw_only(),
               "depth"_a = 1, "max_nodes"_a = nb::none(), "truncate"_a = false, "merge"_a = true,
               "The arrays of mymyr.encoding.horizon_of_space.");

    nb::class_<PyFlatStream> stream_class(
        module, "FlatStream",
        "An append-only stream of rows (`FlatRelationEncoder.stream()`). `append` copies rows with their per-row "
        "inputs; `flush` encodes everything appended since the last flush in one call, returns the FlatBatch "
        "`FlatRelationEncoder.encode` returns for those rows in the order of the appends, and empties the stream. "
        "Calls are safe from several threads (they take turns).");
    stream_class
        .def("append", &append_to_stream, "states"_a = nb::none(), "task_ids"_a = nb::none(), nb::kw_only(),
             "derived"_a = nb::none(), "goals"_a = nb::none(), "actions"_a = nb::none(), "subgoals"_a = nb::none(),
             "history"_a = nb::none(), "inputs"_a = nb::none(), "previous"_a = nb::none(),
             "previous_derived"_a = nb::none(),
             (std::string("Appends the rows `states`. ") + k_row_inputs_doc +
              "A call that raises appends nothing. Errors that only the encoder sees (a state bit the instance has no "
              "atom for, actions out of canonical order, labels of another instance) raise at the flush, which then "
              "keeps the rows: `clear()` drops them.")
                 .c_str())
        .def(
            "flush", &flush_stream<PyFlatStream>, nb::kw_only(), "framework"_a = nb::none(), "threads"_a = 1,
            "pool"_a = nb::none(), "capacities"_a = nb::none(),
            "Encodes the rows held, in the order they were appended, and empties the stream: the result equals "
            "`encoder.encode(rows, ...)` over the same rows bit for bit. framework, threads, pool and capacities are "
            "as in `encode`; `framework` defaults to the stream's. The graph g of the batch is the g-th appended row. "
            "With `actions`, the action rows are those appended for each state with their canonical index: the "
            "expansion row of an action entity of the state that was row k of an append with expansion x is "
            "`x.offsets[k] + entity_ref` (for x with an `index`: the row of state k whose index is entity_ref). If the "
            "encoding raises (or, with `capacities`, overflows: `sizes['overflow']`), the rows are kept, so that the "
            "flush can be repeated with larger capacities. A stream without rows flushes to a batch of no graphs.")
        .def(
            "clear", [](PyFlatStream& self) { self.stream->clear(); }, "Drops every row.")
        .def("__len__", [](const PyFlatStream& self) { return self.stream->size(); }, "The rows held.")
        .def_prop_ro("encoder", [](const PyFlatStream& self) { return nb::typed<nb::object, PyFlatEncoder>(self.encoder); },
                     "The FlatRelationEncoder of the stream.");

    nb::class_<PyFlatMutableStream> mutable_class(
        module, "FlatMutableStream",
        "A stream of rows under indices you choose (`FlatRelationEncoder.mutable_stream()`): `append` stores rows "
        "under new indices, `update` replaces the rows under held indices, `remove` drops them. `flush` encodes "
        "the rows held in ascending order of their indices, so the graph j of the batch is the row of `indices()[j]`, "
        "and keeps the rows (`clear()` drops them). The batch equals `FlatRelationEncoder.encode` over the same rows "
        "in that order, bit for bit. Calls are safe from several threads (they take turns).");
    mutable_class
        .def(
            "append",
            [](PyFlatMutableStream& self, IndicesArg indices, StatesLike states, TaskIdsArg task_ids, DerivedArg derived,
               GoalsArg goals, ActionsArg actions, SubgoalsArg subgoals, HistoryArg history, const InputsArg& inputs,
               StatesLike previous, DerivedArg previous_derived)
            {
                change_mutable_stream(self, indices, states, task_ids, derived, goals, actions, subgoals, history,
                                      inputs, previous, previous_derived,
                                      [](encoding::FlatMutableStream& stream, std::span<const i64> at,
                                         const encoding::EncodeInput& in) { stream.append(at, in); });
            },
            "indices"_a, "states"_a = nb::none(), "task_ids"_a = nb::none(), nb::kw_only(), "derived"_a = nb::none(),
            "goals"_a = nb::none(), "actions"_a = nb::none(), "subgoals"_a = nb::none(), "history"_a = nb::none(),
            "inputs"_a = nb::none(), "previous"_a = nb::none(), "previous_derived"_a = nb::none(),
            (std::string("Stores row k of `states` under `indices[k]` (an int, an integer array or a sequence of ints; "
                         "any 64-bit integers, negative ones included). ") +
             k_row_inputs_doc +
             "Raises ValueError for an index that is held already or repeats; a call that raises changes nothing.")
                .c_str())
        .def(
            "update",
            [](PyFlatMutableStream& self, IndicesArg indices, StatesLike states, TaskIdsArg task_ids, DerivedArg derived,
               GoalsArg goals, ActionsArg actions, SubgoalsArg subgoals, HistoryArg history, const InputsArg& inputs,
               StatesLike previous, DerivedArg previous_derived)
            {
                change_mutable_stream(self, indices, states, task_ids, derived, goals, actions, subgoals, history,
                                      inputs, previous, previous_derived,
                                      [](encoding::FlatMutableStream& stream, std::span<const i64> at,
                                         const encoding::EncodeInput& in) { stream.update(at, in); });
            },
            "indices"_a, "states"_a = nb::none(), "task_ids"_a = nb::none(), nb::kw_only(), "derived"_a = nb::none(),
            "goals"_a = nb::none(), "actions"_a = nb::none(), "subgoals"_a = nb::none(), "history"_a = nb::none(),
            "inputs"_a = nb::none(), "previous"_a = nb::none(), "previous_derived"_a = nb::none(),
            (std::string("Replaces the rows under `indices` with the rows `states`, with all their inputs. ") +
             k_row_inputs_doc +
             "Raises KeyError for an index that is not held and ValueError for one that repeats; a call that raises "
             "changes nothing.")
                .c_str())
        .def(
            "remove",
            [](PyFlatMutableStream& self, IndicesArg indices_arg)
            {
                const std::vector<i64> indices = index_list(indices_arg);
                try
                {
                    nb::gil_scoped_release release;
                    self.stream->remove(indices);
                }
                catch (const std::out_of_range& e)
                {
                    throw nb::key_error(e.what());
                }
            },
            "indices"_a,
            "Removes the rows under `indices`. Raises KeyError for an index that is not held and ValueError for one that "
            "repeats; a call that raises changes nothing.")
        .def(
            "flush", &flush_stream<PyFlatMutableStream>, nb::kw_only(), "framework"_a = nb::none(), "threads"_a = 1,
            "pool"_a = nb::none(), "capacities"_a = nb::none(),
            "Encodes the rows held in ascending order of their indices and keeps them: the graph j of the batch is the "
            "row of `indices()[j]`. framework, threads, pool and capacities are as in `encode`; `framework` defaults "
            "to the stream's. With `actions`, the action rows are those given for each state: the expansion row of an "
            "action entity of the state that was row k of an append or update with expansion x is "
            "`x.offsets[k] + entity_ref`. A stream without rows flushes to a batch of no graphs.")
        .def(
            "clear", [](PyFlatMutableStream& self) { self.stream->clear(); }, "Drops every row.")
        .def(
            "indices", [](PyFlatMutableStream& self) { return int64_array(self.stream->indices()); },
            "The indices of the rows held, ascending: the order of the graphs of a flush.")
        .def(
            "__contains__", [](const PyFlatMutableStream& self, Arg<ann::Any> index)
            {
                // a value that is not an integer, or not a 64-bit one, is no index of a row
                i64 value = 0;
                if (!PyIndex_Check(index.ptr()))
                    return false;
                const nb::object integer = nb::steal(PyNumber_Index(index.ptr()));
                if (!integer.is_valid())
                {
                    PyErr_Clear();
                    return false;
                }
                return nb::try_cast<i64>(integer, value) && self.stream->contains(value);
            },
            "index"_a.none(), "Whether a row is held under `index`; False for a value that is not a 64-bit integer.")
        .def("__len__", [](const PyFlatMutableStream& self) { return self.stream->size(); }, "The rows held.")
        .def_prop_ro(
            "encoder", [](const PyFlatMutableStream& self) { return nb::typed<nb::object, PyFlatEncoder>(self.encoder); },
            "The FlatRelationEncoder of the stream.");

    bind_hgraph(module);
}
}
