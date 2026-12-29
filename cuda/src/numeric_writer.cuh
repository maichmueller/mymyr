#pragma once
// The numeric successor of a binding (ActionWriter) and the successors of one (row, schema), for the kernels of one
// instance (numeric.cu) and of a table's instances (numeric_multi.cu). Both translation units compile with
// --fmad=false.

#include "mymyr/cuda/numeric_kernels.hpp"

#include "lifted_device.cuh"

namespace mymyr::cuda::numeric
{
namespace
{
using namespace rl::dev;
using namespace lifted;

/// The applicability rules of the numeric and total-cost effects (task/numeric.hpp), as on the CPU: only the effects
/// that fire record their families.
template<u32 OW>
struct ActionWriter
{
    const TaskView& t;
    const Parents& p;
    const Views& v;
    const SuccessorRows& out;
    const u64* row;
    const u64* derived;
    u32 schema, parent;
    u32* error;
    u32 atoms = 0;  // the atom words of the successor rows: out.words rows are [atoms | one double per slot]
    u32 overflow_bit = 1;  // OR-ed into *error for a successor value that is not an int32
    u64 values[k_max_words];
    u8 family[k_max_words];
    u8 touched[k_max_words];
    u64 adds[k_max_words], dels[k_max_words];
    u8 aux_family = 0;
    f64 aux_value = 0;
    bool valid = true;
    bool missing_atom = false;

    // out of line: CUDA 13.4's cicc crashes when this is inlined into the 4-word instantiations of ground_labels and
    // costs
    __noinline__ __device__ bool group(u32 id, const u32* bind)
    {
        const auto& n = t.numeric;
        const u32* g = n.groups + u64{id} * 5;
        for (u32 i = 0; i < g[1]; ++i)
        {
            const u32* e = n.effects + u64{g[0] + i} * 8;
            const u32 slot = e[2] ? static_cast<u32>(numeric_lookup(
                                        n, e[3], numeric_key(n, e[3], e[4], e[5], t.num_objects, bind)))
                                  : e[1];
            if (slot == k_none)
                return false;
            const u8 f = e[0] == 0 ? 1 : e[0] <= 2 ? 2 : 3;
            if (family[slot] && (family[slot] != f || f == 1))
                return false;
            family[slot] = f;
            const f64 value = numeric_eval(n, e[6], e[7], row + p.words, bind, t.num_objects);
            if (std::isnan(value) || (e[0] == 4 && value == 0))  // undefined, or a scale-down by zero
                return false;
            if (e[0] != 0 && std::isnan(numeric_value(row + p.words, slot)))
                return false;  // only assign gives an undefined function a value (in the state before the action)
            touched[slot] = 1;
            values[slot] = numeric_bits(numeric_assign(e[0], numeric_value(values, slot), value));
        }
        if (g[2] != k_none)
        {
            const u8 f = g[2] == 0 ? 1 : g[2] <= 2 ? 2 : 3;
            if (aux_family && (aux_family != f || f == 1))
                return false;
            aux_family = f;
            const f64 value = numeric_eval(n, g[3], g[4], row + p.words, bind, t.num_objects);
            if (std::isnan(value) || (g[2] == 4 && value == 0))
                return false;
            aux_value = numeric_assign(g[2], aux_value, value);
        }
        return true;
    }

    __device__ void literal(u32 begin, u32 count, const u32* bind, bool add)
    {
        for (u32 i = 0; i < count; ++i)
        {
            const u64 key = pattern_key(t, begin + i, bind);
            const u32 slot = slot_of(t, key);
            if (slot == k_none)
            {
                missing_atom |= add;
                if (add && out.missing_bits && key < t.fluent_total)
                {
                    atomicOr(out.missing_bits + (key >> 5), 1u << (key & 31));
                    atomicOr(out.missing_flag, 1u);
                }
                continue;
            }
            (add ? adds : dels)[slot >> 6] |= u64{1} << (slot & 63);
        }
    }

    __device__ void ce_literals(u32 id, const u32* bind)
    {
        const u32* ce = t.cond_effect + u64{id} * 5;
        literal(ce[1], ce[2], bind, true);
        literal(ce[3], ce[4], bind, false);
    }

    __device__ void conditional(u32 id, u32* bind, bool numeric)
    {
        const u32* ce = t.cond_effect + u64{id} * 5;
        const u32* meta = t.numeric.ce + u64{id} * 3;
        const u32* mx = t.matcher + u64{ce[0]} * k_mc_count;
        const StateRef state{row, p.words, derived, p.derived_words, row + p.words};
        const u64* view = v.data + u64{parent} * v.words;
        if (numeric && !meta[2])
        {
            // only an effect that fires executes (and records its families)
            bool fires = false;
            auto emit = [&](const u32* b) { fires = true; ce_literals(id, b); };
            run_fixed<OW, k_ce_depth, false, false, true>(t, mx, state, view, bind, emit);
            if (fires)
                valid &= group(meta[0], bind);
        }
        else
        {
            auto emit = [&](const u32* b)
            {
                if (!valid)
                    return;
                if (numeric)
                    valid = group(meta[0], b);
                if (valid)
                    ce_literals(id, b);
            };
            run_fixed<OW, k_ce_depth, false, false, true>(t, mx, state, view, bind, emit);
        }
    }

    __device__ bool collect(const u32* binding)
    {
        u32 bind[k_max_depth];
        const u32* sc = t.schema + u64{schema} * k_sc_count;
        for (u32 i = 0; i < sc[k_sc_arity]; ++i)
            bind[i] = binding[i];
        for (u32 i = 0; i < t.numeric.slots; ++i)
        {
            values[i] = row[p.words + i];
            family[i] = touched[i] = 0;
        }
        for (u32 i = 0; i < k_max_words; ++i)
            adds[i] = dels[i] = 0;
        valid = true;
        aux_family = 0;
        missing_atom = false;
        literal(sc[k_sc_adds], sc[k_sc_adds_n], bind, true);
        literal(sc[k_sc_dels], sc[k_sc_dels_n], bind, false);
        const u32* ns = t.numeric.schema + u64{schema} * 2;
        for (u32 i = 0; i < ns[1] && valid; ++i)
        {
            const u32* ref = t.numeric.order + u64{ns[0] + i} * 2;
            if (ref[0])
                conditional(ref[1], bind, true);
            else
                valid = group(ref[1], bind);
        }
        if (!valid)
            return false;
        for (u32 i = 0; i < sc[k_sc_ces_n]; ++i)
        {
            const u32 id = sc[k_sc_ces] + i;
            if (!t.numeric.ce[u64{id} * 3 + 1])
                conditional(id, bind, false);
        }
        for (u32 i = 0; i < t.numeric.slots; ++i)
            if (touched[i])
            {
                const f64 value = numeric_canonical(t.numeric, numeric_value(values, i));
                if (t.numeric.storage &&
                    (!(value >= -2147483648.0 && value <= 2147483647.0) || value != std::nearbyint(value)))
                {
                    if (error)
                        atomicOr(error, overflow_bit);
                }
                values[i] = numeric_bits(value);
            }
        return true;
    }

    /// The atom words that the successor needs.
    __device__ u32 needed_words() const
    {
        u32 needed = 0;
        for (u32 w = 0; w < k_max_words; ++w)
            if (((w < p.words ? row[w] : 0) & ~dels[w]) | adds[w])
                needed = w + 1;
        return needed;
    }

    __device__ void put(u64 position)
    {
        const u32 needed = needed_words();
        if (out.words_needed && needed > atoms)
            atomicMax(out.words_needed, needed);
        if (out.hash || out.noop)
        {
            u64 atom[k_max_words], num[k_max_words]{};
            bool same = !missing_atom;
            for (u32 w = 0; w < k_max_words; ++w)
            {
                atom[w] = ((w < p.words ? row[w] : 0) & ~dels[w]) | adds[w];
                same = same && atom[w] == (w < p.words ? row[w] : 0);
            }
            const u32 slots = t.numeric.slots, nn = t.numeric.storage ? (slots + 1) / 2 : slots;
            for (u32 k = 0; k < slots; ++k)
            {
                same = same && values[k] == row[p.words + k];
                if (t.numeric.storage)
                    num[k >> 1] |= u64{static_cast<u32>(static_cast<i32>(numeric_value(values, k)))} << ((k & 1) * 32);
                else
                    num[k] = values[k];
            }
            if (out.hash) out.hash[position] = hash::state(atom, k_max_words, num, nn);
            if (out.noop) out.noop[position] = same ? 1 : 0;
        }
        if (!out.words) return;
        u64* dst = out.words + position * out.out_words;
        if (needed > atoms)
        {
            for (u32 w = 0; w < out.out_words; ++w)
                dst[w] = 0;
            return;
        }
        for (u32 w = 0; w < atoms; ++w)
            dst[w] = ((w < p.words ? row[w] : 0) & ~dels[w]) | adds[w];
        for (u32 w = 0; w < t.numeric.slots; ++w)
            dst[atoms + w] = values[w];
    }
};

/// The row x (words atom words followed by the numeric words) of an instance with numeric values, as the numeric
/// matchers and ActionWriter read it: y is [the instance's atom words (returned) | one double per slot], at most
/// k_max_words words together (the callers refuse wider instances).
__device__ __forceinline__ u32 device_row(const TaskView& t, const u64* x, u32 words, u64* y)
{
    const u32 nw = words < t.state_words ? words : t.state_words;
    for (u32 w = 0; w < nw; ++w)
        y[w] = x[w];
    for (u32 slot = 0; slot < t.numeric.slots; ++slot)
        y[nw + slot] = numeric_bits(t.numeric.storage
                                        ? static_cast<f64>(static_cast<i32>(static_cast<u32>(
                                              x[words + (slot >> 1)] >> ((slot & 1) * 32))))
                                        : numeric_value(x + words, slot));
    return nw;
}

/// Whether the numeric preconditions of schema k (those of its matcher without witness pruning) hold for bind.
__device__ __forceinline__ bool numeric_preconditions(const TaskView& t, u32 k, const u64* drow, u32 nw,
                                                      const u32* bind)
{
    const u32* matcher = t.numeric.matcher + u64{t.schema[u64{k} * k_sc_count + k_sc_pre1]} * 8;
    bool ok = true;
    for (u32 j = 0; j < matcher[1] && ok; ++j)
        ok = numeric_holds(t.numeric, matcher[0] + j, drow + nw, bind, t.num_objects);
    for (u32 j = 0; j < matcher[3] && ok; ++j)
        ok = numeric_holds(t.numeric, matcher[2] + j, drow + nw, bind, t.num_objects);
    return ok;
}

/// The successors of `schema` from the row `parent` (segment parent * S + schema): their number into counts, or (Write)
/// their labels and rows at offsets[segment], in the canonical order where the matcher binds out of it.
template<u32 OW, bool Write>
__device__ __forceinline__ void successors_of(const TaskView& t, const Parents& p, const Views& v,
                                              const SuccessorRows& out, u32 atoms, const Labels& labels, u32 parent,
                                              u32 schema, u32 segment, bool fc, bool witness, bool canonical,
                                              const u32* offsets, u32* counts, u32* error)
{
    const u32* sc = t.schema + u64{schema} * k_sc_count;
    const u32* mx = t.matcher + u64{sc[witness ? k_sc_pre0 : k_sc_pre1]} * k_mc_count;
    const u64* row = p.data + u64{parent} * p.stride;
    const u64* derived = p.derived ? p.derived + u64{parent} * p.derived_words : nullptr;
    const StateRef state{row, p.words, derived, p.derived_words, row + p.words};
    const u64* view = v.data + u64{parent} * v.words;
    ActionWriter<OW> writer{t, p, v, out, row, derived, schema, parent, error, atoms};
    u32 bind[k_max_depth];
    auto run = [&](auto& emit)
    {
        if (fc && OW <= k_max_fc_ow)
            run_fc<OW, false, false, true>(t, mx, state, view, bind, emit);
        else
            run_fixed<OW, k_max_depth, false, false, true>(t, mx, state, view, bind, emit);
    };
    u32 count = 0;
    if constexpr (!Write)
    {
        auto emit = [&](const u32* b) { if (writer.collect(b)) ++count; };
        run(emit);
        counts[segment] = count;
    }
    else
    {
        const u32 first = offsets[segment], end = offsets[segment + 1], arity = sc[k_sc_arity];
        const bool sort = arity > 1 && canonical && device_sorts(mx[k_mc_flags], fc);
        u32* scratch = nullptr;
        if (sort && end > first)
        {
            if (labels.binding && end <= labels.capacity)
                scratch = labels.binding + u64{first} * labels.label_width;
            else if (labels.scratch && labels.scratch_indexed && end <= labels.scratch_rows)
                scratch = labels.scratch + u64{first} * labels.label_width;
            else if (labels.scratch && !labels.scratch_indexed && end - first <= labels.scratch_rows)
                scratch = labels.scratch;
            if (!scratch)
            {
                if (labels.error) atomicOr(labels.error, 1u);
                return;
            }
        }
        auto put = [&](u32 index, const u32* b)
        {
            const u64 pos = u64{first} + index;
            if (pos >= labels.capacity)
            {
                if (out.words_needed)
                {
                    const u32 need = writer.needed_words();
                    if (need > writer.atoms)
                        atomicMax(out.words_needed, need);
                }
                return;
            }
            if (labels.schema) labels.schema[pos] = schema;
            if (labels.parent) labels.parent[pos] = labels.parent_base + parent;
            if (labels.binding)
                for (u32 i = 0; i < labels.label_width; ++i)
                    labels.binding[pos * labels.label_width + i] = i < arity ? b[i] : k_none;
            if (out.words || out.hash || out.noop) writer.put(pos);
        };
        auto emit = [&](const u32* b)
        {
            if (!writer.collect(b)) return;
            if (sort)
                for (u32 i = 0; i < arity; ++i) scratch[u64{count} * labels.label_width + i] = b[i];
            else
                put(count, b);
            ++count;
        };
        run(emit);
        if (sort)
        {
            sort_rows(scratch, count, labels.label_width, arity);
            for (u32 i = 0; i < count; ++i)
            {
                const u32* b = scratch + u64{i} * labels.label_width;
                writer.collect(b);
                put(i, b);
            }
        }
    }
}
}  // namespace
}  // namespace mymyr::cuda::numeric
