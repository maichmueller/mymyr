#pragma once
// Task-level arrays for encoders, environments and device kernels.
//
//   - atom_metadata(task): what an observation encoder needs, and nothing more (mymyr ships no encoders):
//       atom_pred [F], atom_args (CSR: atom_args_offsets [F+1] + atom_args), atom_args_padded [F, A] (-1 padding),
//       atom_cid [F] (the portable canonical id), predicate-grouped slots (pred_slot_offsets [P+1] + pred_slots [F]),
//       pred_arity / pred_kind [P], the derived atoms' pred / args and predicate groups (derived_pred_slot_offsets
//       [P+1] + derived_pred_slots [D]), the static atoms, and object counts.
//       Under fixed slots (every mode but lazy) the slots of one predicate are one range, ascending in the
//       lexicographic order of their object tuples (object ids), and the predicates' ranges follow their ids: so
//       pred_slots and derived_pred_slots are the identity, and predicate p's fluent slots are
//       [pred_slot_offsets[p], pred_slot_offsets[p + 1]) (derived ones likewise). Under lazy slots the groups list the
//       slots of each predicate in ascending slot order.
//   - goal_masks(task): gpos / gneg as state words. Positive and negative fluent goal literals; the goal's
//     derived literals, if any, are listed separately. GoalMasks::undecided says whether the masks are the whole goal.
//   - device_arrays(task): the flat, versioned POD export: scalars plus named arrays, a superset of the above
//     with the initial state and the typed-dense canonical layout. Version 1 holds what the host already fixes.
//     Version 2 (the default) is a strict superset: it appends section "plan" (arrays plan_*, scalars plan_*),
//     the compiled matcher, effect, axiom and goal tables with every pointer replaced by an offset, the slot table
//     snapshot and the static relations; rl/task_arrays_view.hpp documents the layout and reads it on the host and the
//     device (cuda::DeviceTask uploads the block once). Sections are versioned (scalars section_core, section_plan),
//     so later versions can append sections without moving what exists. Numeric tasks add init_numeric [NN] and
//     the scalars numeric_slots, numeric_words, numeric_storage to the core (absent for classical tasks). Version 2
//     appends numeric section 1: num_* arrays for postfix programs, function tables, checks, ordered effects and
//     initial double values; rl/numeric_arrays_view.hpp describes their layouts.
//
// Everything is a snapshot: immutable once built, so it may be exported zero-copy to any number of consumers (JAX
// requires that an imported buffer is never written again). Under lazy slots the snapshot covers the atom slots
// published when it was taken (F grows later); in frozen mode it covers every slot.

#include "mymyr/core/block_cache.hpp"
#include "mymyr/core/types.hpp"
#include "mymyr/rl/task_arrays_view.hpp"
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr::rl
{
enum class DType : u8
{
    Bool,
    I8,
    U8,
    I32,
    U32,
    I64,
    U64,
    F32,  // the CPU pool's rewards
    F64,  // state spaces' costs and cost goal distances
};

[[nodiscard]] constexpr u32 dtype_bytes(DType d) noexcept
{
    switch (d)
    {
        case DType::Bool:
        case DType::I8:
        case DType::U8: return 1;
        case DType::I32:
        case DType::U32:
        case DType::F32: return 4;
        case DType::I64:
        case DType::U64:
        case DType::F64: return 8;
    }
    return 1;
}

/// An array's name, held inline (at most k_capacity characters) so that describing an array allocates nothing.
class ArrayName
{
public:
    static constexpr usize k_capacity = 31;
    ArrayName() = default;
    ArrayName(std::string_view text)
    {
        if (text.size() > k_capacity)
            throw std::length_error("ArrayBundle: the name '" + std::string(text) + "' is longer than 31 characters");
        std::ranges::copy(text, m_text.begin());
        m_size = static_cast<u8>(text.size());
    }
    ArrayName(const char* text) : ArrayName(std::string_view(text)) {}
    ArrayName(const std::string& text) : ArrayName(std::string_view(text)) {}
    [[nodiscard]] operator std::string_view() const noexcept { return {m_text.data(), m_size}; }
    [[nodiscard]] std::string_view view() const noexcept { return *this; }
    [[nodiscard]] std::string str() const { return std::string(view()); }
    [[nodiscard]] const char* data() const noexcept { return m_text.data(); }
    [[nodiscard]] usize size() const noexcept { return m_size; }
    [[nodiscard]] friend bool operator==(const ArrayName& a, std::string_view b) noexcept { return a.view() == b; }
    [[nodiscard]] friend bool operator==(const ArrayName& a, const ArrayName& b) noexcept { return a.view() == b.view(); }
    [[nodiscard]] friend bool operator==(const ArrayName& a, const char* b) noexcept { return a.view() == b; }
    friend std::ostream& operator<<(std::ostream& out, const ArrayName& name) { return out << name.view(); }

private:
    std::array<char, k_capacity> m_text{};  // not terminated: use view()
    u8 m_size = 0;
};

/// The dimensions of an array, held inline (at most k_max_rank of them).
class ArrayShape
{
public:
    static constexpr usize k_max_rank = 4;
    ArrayShape() = default;
    ArrayShape(std::initializer_list<i64> dims) { assign(dims.begin(), dims.size()); }
    ArrayShape(const std::vector<i64>& dims) { assign(dims.data(), dims.size()); }
    [[nodiscard]] usize size() const noexcept { return m_rank; }
    [[nodiscard]] bool empty() const noexcept { return m_rank == 0; }
    [[nodiscard]] i64 operator[](usize i) const noexcept { return m_dims[i]; }
    [[nodiscard]] i64 back() const noexcept { return m_dims[m_rank - 1]; }
    [[nodiscard]] const i64* begin() const noexcept { return m_dims.data(); }
    [[nodiscard]] const i64* end() const noexcept { return m_dims.data() + m_rank; }
    [[nodiscard]] std::vector<i64> vec() const { return std::vector<i64>(begin(), end()); }
    [[nodiscard]] friend bool operator==(const ArrayShape& a, const ArrayShape& b) noexcept
    {
        return std::equal(a.begin(), a.end(), b.begin(), b.end());
    }

private:
    void assign(const i64* dims, usize rank)
    {
        if (rank > k_max_rank)
            throw std::length_error("ArrayBundle: an array has more than 4 dimensions");
        std::copy(dims, dims + rank, m_dims.begin());
        m_rank = static_cast<u8>(rank);
    }
    std::array<i64, k_max_rank> m_dims{};
    u8 m_rank = 0;
};

struct ArrayInfo
{
    ArrayName name;
    DType dtype = DType::I32;
    ArrayShape shape;
    u64 offset = 0;      // bytes into the bundle's block (64-byte aligned)
    bool words = false;  // the last dimension holds state words: exporters may reinterpret it per framework
    [[nodiscard]] u64 elements() const noexcept
    {
        u64 n = 1;
        for (i64 s : shape)
            n *= static_cast<u64>(s);
        return n;
    }
};

/// Named immutable arrays in one aligned block, plus named integer scalars.
class ArrayBundle
{
public:
    [[nodiscard]] const std::vector<ArrayInfo>& arrays() const noexcept { return m_arrays; }
    [[nodiscard]] const std::vector<std::pair<ArrayName, i64>>& scalars() const noexcept { return m_scalars; }
    [[nodiscard]] const void* data(const ArrayInfo& a) const noexcept { return m_base + a.offset; }
    [[nodiscard]] const ArrayInfo* find(std::string_view name) const noexcept;
    [[nodiscard]] i64 scalar(std::string_view name, i64 fallback = -1) const noexcept;
    [[nodiscard]] u64 bytes() const noexcept { return m_bytes; }
    /// The block holding every array (64-byte aligned, bytes() long): uploads copy it as one piece.
    [[nodiscard]] const std::byte* block() const noexcept { return m_base; }
    /// Write access to an array while the caller still owns the bundle non-const (to fill an array that was reserved
    /// with Builder::add_uninitialized). A bundle that has been shared is only reachable as const.
    [[nodiscard]] void* mutable_data(const ArrayInfo& a) noexcept { return m_base + a.offset; }
    [[nodiscard]] void* mutable_data(std::string_view name) noexcept
    {
        const ArrayInfo* a = find(name);
        return a ? m_base + a->offset : nullptr;
    }

    class Builder;

private:
    std::vector<ArrayInfo> m_arrays;
    std::vector<std::pair<ArrayName, i64>> m_scalars;
    HostBlock m_block;  // 64-byte aligned; recycled through the block cache when large
    std::byte* m_base = nullptr;
    u64 m_bytes = 0;
};

class ArrayBundle::Builder
{
public:
    /// Adds an array (copied at build()).
    template<class T>
    void add(ArrayName name, DType dtype, ArrayShape shape, const std::vector<T>& values, bool words = false)
    {
        const auto* p = reinterpret_cast<const std::byte*>(values.data());
        add_bytes(name, dtype, shape, std::vector<std::byte>(p, p + values.size() * sizeof(T)), words);
    }
    void add_bytes(ArrayName name, DType dtype, ArrayShape shape, std::vector<std::byte> bytes, bool words);
    /// Reserves an array in the block without copying anything in: its contents are unspecified until the caller writes
    /// them through ArrayBundle::mutable_data (the padding between arrays is zero).
    void add_uninitialized(ArrayName name, DType dtype, ArrayShape shape, bool words = false);
    Builder()
    {
        m_items.reserve(12);
        m_scalars.reserve(8);
    }
    void scalar(ArrayName name, i64 value) { m_scalars.emplace_back(name, value); }
    [[nodiscard]] ArrayBundle build();

private:
    struct Item
    {
        ArrayInfo info;
        std::vector<std::byte> bytes;
        u64 size = 0;  // bytes of the array
        bool uninitialized = false;
    };
    std::vector<Item> m_items;
    std::vector<std::pair<ArrayName, i64>> m_scalars;
};

/// Kind codes of pred_kind.
inline constexpr i32 k_pred_static = 0, k_pred_fluent = 1, k_pred_derived = 2;

/// Code of an atom mode in exports (the scalar atom_mode, the C API's mymyr_task_view): 0 lazy slots, 1 dense
/// (slot = canonical id), 2 reachable.
[[nodiscard]] inline constexpr i32 atom_mode_code(AtomMode m) noexcept
{
    return m == AtomMode::Lazy ? 0 : m == AtomMode::Dense ? 1 : 2;
}

/// Snapshot of the atom metadata (see the file comment).
[[nodiscard]] ArrayBundle atom_metadata(const Task& task);

struct GoalMasks
{
    std::vector<u64> pos, neg;              // fluent goal literals as state words (trimmed to the assigned width)
    std::vector<u32> derived_pos, derived_neg;  // derived goal literals, as derived slots
    // the parts of the goal that hold in no reachable state: its positive literals over atoms without a slot, and one
    // part for a goal that is statically false (plan::Goal::unsatisfiable)
    u32 open = 0;
    bool unsatisfiable = false;  // open > 0
    // why a mask test of (pos, neg) does not decide the goal: "derived literals", "numeric constraints", "a statically
    // false part" or "a positive literal over an atom that no reachable state has"; empty: it does
    std::string undecided;
    [[nodiscard]] bool uses_derived() const noexcept { return !derived_pos.empty() || !derived_neg.empty(); }
};

/// The goal as masks. Assigns slots to the goal's atoms under lazy slots (the task's only mutation).
[[nodiscard]] GoalMasks goal_masks(const Task& task);

/// The latest layout version (the default); version 1 stays available and unchanged.
inline constexpr u32 k_device_arrays_version = 2;
/// Section versions of the latest layout.
inline constexpr u32 k_section_core_version = 1;  // version 1's arrays
inline constexpr u32 k_section_plan_version = 3;  // compiled plans (task_arrays_view.hpp); 2: the compact view, plan_view_map;
                                                  // 3: the mask matchers (plan_schema k_sc_masks; k_none where
                                                  // exports_mask_matchers is false)

/// The versioned POD export of the task. Throws std::invalid_argument for an unknown version, and
/// std::length_error when a version-2 table outgrows its u32 offsets.
[[nodiscard]] ArrayBundle device_arrays(const Task& task, u32 version = k_device_arrays_version);
/// The export of the latest version as device task tables, environments and encoders upload it: every schema of the
/// task, those of a probabilistic task's outcomes included (which device_arrays refuses, whose rows would be taken for
/// actions). The caller tells actions from outcomes.
[[nodiscard]] ArrayBundle device_table_arrays(const Task& task);
/// The rows of the per-state view of device_arrays' plan section (plan_view_rows), without the export.
[[nodiscard]] u32 device_view_rows(const Task& task);
/// Whether device_arrays' plan section holds the mask matchers of the task's schemas (plan_schema k_sc_masks; else
/// k_sc_masks is k_none): tasks without axioms whose schemas have at most dev::k_max_matcher_depth parameters, among
/// which are the tasks the device masks (cuda/masks.hpp) run.
[[nodiscard]] bool exports_mask_matchers(const Task& task);

/// The work of the device's two matchers of one plan matcher: its fixed-order search and its fail-first forward
/// checking (cuda/src/lifted_device.cuh run_fixed / run_fc), in units of a word read or written, summed over the
/// sample states of device_search_costs.
struct SearchCost
{
    u64 fixed = 0, fc = 0;
};
/// Forward checking copies and scans a stack of domains per search node where the fixed order intersects a few rows
/// (the kernels' local-memory stacks: 2.4-9.3 KB per thread against 0.3-2 KB), and the device launches the
/// forward-checking schemas apart from the others: the device prefers it where the model puts it at less than
/// 1 / k_fc_margin of the fixed order's work.
inline constexpr u64 k_fc_margin = 4;
[[nodiscard]] constexpr bool prefers_fc(SearchCost c) noexcept { return c.fc * k_fc_margin < c.fixed; }
/// Sample states of device_search_costs: the initial state and its first successors.
inline constexpr usize k_probe_states = 32;
struct DeviceSearchCosts
{
    std::vector<std::array<SearchCost, 2>> schemas;  // per schema: pre[0] (witness pruning), pre[1]; zero: not probed
    std::vector<SearchCost> axioms;                  // per axiom body, in plan_axiom order (strata, then axioms)
    u32 states = 0;                                  // sample states
};
/// The device's search costs of every schema matcher and axiom body the device kernels can run (at most
/// dev::k_deep_matcher_depth parameters, no numeric constraints), replayed on the CPU's engine over sample states: the
/// initial state and, in frozen mode, its successors in canonical order (at most k_probe_states states; under lazy
/// slots generating them would intern atoms, so only the initial state). Deterministic. device_arrays sets
/// dev::k_mc_device_fc from it; numeric plans use their compiled matcher's search order.
[[nodiscard]] DeviceSearchCosts device_search_costs(const Task& task);

/// A view of a version-2 export whose block starts at `base` (nullptr: the bundle's own host block; otherwise a copy
/// of block(), e.g. on the device). Throws std::invalid_argument if the bundle is not version 2 or later.
[[nodiscard]] dev::TaskView task_view(const ArrayBundle& bundle, const void* base = nullptr);
}  // namespace mymyr::rl
