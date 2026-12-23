#pragma once
// A rule of the Weisfeiler-Leman refinement and a batch given by the addresses of its arrays, for the calls of the
// tensor frameworks (encoding_wl_bindings.cpp, encoding_wl_device_bindings.cpp, encoding_wl_jax_bindings.cpp).

#include "mymyr/encoding/wl_launch.hpp"
#include "mymyr/rl/task_arrays.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace mymyr::python
{
/// The rule of a schema, with the arrays of a batch of the schema that it reads. A copy shares what it holds.
struct PyWlRule
{
    std::shared_ptr<const encoding::EncodingSchema> schema;
    std::shared_ptr<const encoding::wl::Rule> rule;
    std::vector<std::pair<std::string, rl::DType>> arrays;
    /// The cuda::WlDeviceRule of each device with a call of the rule, which made it.
    struct Copies
    {
        std::mutex mutex;
        std::map<int, std::shared_ptr<const void>> by_device;
    };
    std::shared_ptr<Copies> copies = std::make_shared<Copies>();
};

/// What Rule.request gives: stable, k, oblivious, the rounds, max_entities (0: the default) and tuples.
using WlRequestArg = std::tuple<bool, u32, bool, u32, u64, bool>;
/// The extents of the results (graphs, entities, tuples).
using WlExtentsArg = std::tuple<u64, u64, u64>;
/// The address and the entries of each of PyWlRule::arrays.
using WlArraysArg = std::vector<std::pair<std::uintptr_t, u64>>;
/// The addresses of the live graphs (one int64), of the size words and of the mask of the graphs asked for; 0: none.
using WlCountsArg = std::tuple<std::uintptr_t, std::uintptr_t, std::uintptr_t>;
/// The addresses of the results: graph, entity, tuple, round, settled and status; 0: not written.
using WlResultsArg = std::tuple<std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                std::uintptr_t>;

inline encoding::wl::Request wl_request(const WlRequestArg& arg)
{
    const auto& [stable, k, oblivious, rounds, max_entities, tuples] = arg;
    return {stable, k, oblivious ? encoding::wl::Variant::Oblivious : encoding::wl::Variant::Folklore, rounds,
            max_entities, tuples};
}

/// The entries of an array of the rule, 0 for one that it does not read.
[[nodiscard]] inline u64 wl_extent(const PyWlRule& rule, const WlArraysArg& arrays, std::string_view name)
{
    for (usize i = 0; i < rule.arrays.size() && i < arrays.size(); ++i)
        if (rule.arrays[i].first == name)
            return arrays[i].second;
    return 0;
}

/// The arrays of a batch by name.
[[nodiscard]] inline encoding::wl::FindArray wl_find(const PyWlRule& rule, const WlArraysArg& arrays)
{
    if (arrays.size() != rule.arrays.size())
        throw std::invalid_argument("mymyr: wl: a call takes the arrays that its rule names");
    return [&rule, &arrays](std::string_view name) -> std::optional<encoding::wl::ArrayRef>
    {
        for (usize i = 0; i < rule.arrays.size(); ++i)
            if (rule.arrays[i].first == name)
                return encoding::wl::ArrayRef{reinterpret_cast<const void*>(arrays[i].first), rule.arrays[i].second,
                                              arrays[i].second};
        return std::nullopt;
    };
}

[[nodiscard]] inline encoding::wl::Outputs wl_outputs(const WlExtentsArg& extents, const WlResultsArg& results)
{
    const auto& [graph, entity, tuple, round, settled, status] = results;
    return {reinterpret_cast<u64*>(graph),  reinterpret_cast<u64*>(entity),  reinterpret_cast<u64*>(tuple),
            reinterpret_cast<i32*>(round),  reinterpret_cast<u8*>(settled),  std::get<0>(extents),
            std::get<1>(extents),           std::get<2>(extents)};
}

/// Refines a batch in host memory with `threads` threads (0: one per hardware thread), as Rule.run says. It works on
/// no Python object, and a graph above the limit of the entities is no error.
void wl_run(const PyWlRule& rule, const encoding::wl::Request& request, const WlArraysArg& arrays,
            const WlExtentsArg& extents, const WlCountsArg& counts, const WlResultsArg& results, u32 threads);
}  // namespace mymyr::python
