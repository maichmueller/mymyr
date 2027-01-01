#pragma once
// Successor generation: the public API over the per-thread engine.
//   - for_each_applicable(state, f): f(const ActionLabel&, const Delta&) for every applicable action. The Delta holds
//     the raw effect slots (conditional effects evaluated in the state), to be applied as "delete, then add";
//   - any_applicable(state), is_applicable(state, action), apply(state, action);
//   - witness pruning (on by default): parameters that occur in no effect are bound last and only need one witness.
//     It must be off for labelled state spaces, where every binding is a distinct transition;
//   - canonical order (on by default): per state, actions come ordered by schema, then lexicographically by
//     binding (the schema's parameter order). Schemas whose matcher already binds its parameters in index order with
//     the fixed-order search emit in that order for free; the others are buffered per schema and sorted.
// Numeric tasks (task/numeric.hpp): numeric preconditions are checked inside the matchers; a binding whose numeric
// or total-cost effects break the applicability rules is not applicable (never emitted); the Delta carries the
// successor's numeric words and the total-cost effects of the action (the shared cost evaluation: every search takes
// action costs from it through heuristics::ActionCosts).
// A Successors object lives in a Workspace: lease one with `WorkspaceLease ws = task.workspace();` and use
// ws->successors() while the lease lives. Calls on one object are not reentrant: code inside its callback that needs a
// successor generator of the same task leases another workspace (Task::workspace() never hands out a leased one).

#include "mymyr/axioms/evaluator.hpp"
#include "mymyr/state/state.hpp"
#include "mymyr/successor/action.hpp"
#include "mymyr/successor/detail/engine.hpp"
#include "mymyr/task/plan.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace mymyr
{
/// The applicable actions of states and their successors, one action per schema of the task.
///
/// A schema of a probabilistic task (Task::is_probabilistic()) is one outcome of an action: the schemas below
/// Task::num_actions() are the actions, each with its first outcome, and those above are the other outcomes. This class
/// does not check for that; a caller that means actions must check is_probabilistic() and refuse the task, or take its
/// determinization, in which choosing the outcome is part of choosing the action.
class Successors
{
public:
    Successors(detail::Engine& engine, AxiomEvaluator& axioms);
    Successors(const Successors&) = delete;
    Successors& operator=(const Successors&) = delete;

    void set_witness_pruning(bool on) noexcept { m_witness = on; }
    void set_canonical_order(bool on) noexcept { m_canonical = on; }
    /// Restricts generate() to the schemas s with only[s] != 0 (nullptr: every schema; the array must outlive its
    /// use). The CUDA backend runs the schemas its kernels do not support on the CPU this way (per-schema fallback).
    void set_schema_filter(const u8* only) noexcept { m_only = only; }
    [[nodiscard]] bool witness_pruning() const noexcept { return m_witness; }
    [[nodiscard]] bool canonical_order() const noexcept { return m_canonical; }

    [[nodiscard]] detail::Engine& engine() noexcept { return m_e; }
    [[nodiscard]] u32 arity(u32 schema) const noexcept { return m_arity[schema]; }
    [[nodiscard]] u32 num_schemas() const noexcept { return static_cast<u32>(m_arity.size()); }
    [[nodiscard]] AxiomEvaluator& axioms() noexcept { return m_ax; }

    // ------------------------------------------------------------------------------------------ high-level API
    /// Calls f(const ActionLabel&, const Delta&) for every applicable action of s. If f returns bool, false stops
    /// the enumeration. The label and delta are valid during the call only.
    template<class F>
    void for_each_applicable(StateView s, F&& f)
    {
        prepare(s);
        generate<std::is_same_v<std::invoke_result_t<F&, const ActionLabel&, const Delta&>, bool>>(
            [&](u32 schema, const ObjectId* binding, const Delta& d) -> bool
            {
                const ActionLabel label{SchemaId{schema}, {binding, m_arity[schema]}};
                if constexpr (std::is_same_v<std::invoke_result_t<F&, const ActionLabel&, const Delta&>, bool>)
                    return f(label, d);
                else
                {
                    f(label, d);
                    return true;
                }
            });
    }

    /// The applicable actions of s (in canonical order when canonical order is on).
    [[nodiscard]] std::vector<Action> applicable_actions(StateView s)
    {
        std::vector<Action> out;
        for_each_applicable(s, [&](const ActionLabel& a, const Delta&) { out.emplace_back(a); });
        return out;
    }

    [[nodiscard]] bool any_applicable(StateView s)
    {
        prepare(s);
        return any();
    }

    /// Whether `a` (schema and full binding) is applicable in s.
    [[nodiscard]] bool is_applicable(StateView s, const ActionLabel& a);

    /// Writes the successor of s under `a` into out. Throws std::invalid_argument if `a` is not applicable in s.
    void apply(StateView s, const ActionLabel& a, StateBuilder& out);
    /// apply(s, a, out) that also returns the action's Delta (valid until the next call on this object).
    Delta apply_with_delta(StateView s, const ActionLabel& a, StateBuilder& out);
    [[nodiscard]] State apply(StateView s, const ActionLabel& a)
    {
        StateBuilder b;
        apply(s, a, b);
        return b.build();
    }

    /// Goal test of s (evaluates the axioms when the goal has derived literals).
    [[nodiscard]] bool is_goal(StateView s)
    {
        point_at(s);
        return goal_holds();
    }
    /// The goal count of s: how many parts of the goal do not hold (see unsatisfied_goals() below).
    [[nodiscard]] u32 unsatisfied_goals(StateView s)
    {
        point_at(s);
        return unsatisfied_goals();
    }

    // ------------------------------------------------------------------------------------------ low-level API
    // Search loops: prepare(s) once per expanded state, then goal_holds() and generate(emit). The state words must
    // stay valid and unchanged until the next prepare().

    /// Points the engine at s, builds its view and closes it under the axioms.
    void prepare(StateView s)
    {
        m_e.set_state(s.w, s.nw);
        m_e.set_numeric(s.num);
        m_e.build_view();
        if (!m_ax.empty())
            m_ax.evaluate();
    }
    /// Whether the goal holds in the prepared state.
    [[nodiscard]] bool goal_holds() const noexcept
    {
        const plan::Goal& g = m_e.compiled().goal;
        if (g.unsatisfiable)
            return false;
        for (const plan::Check& c : g.lits)
            if (!m_e.holds(c))
                return false;
        for (const plan::NumCheck& c : m_e.compiled().num.goal)
            if (!m_e.holds(c))
                return false;
        return true;
    }
    /// How many parts of the goal do not hold in the prepared state: its distinct fluent and derived literals, its
    /// numeric constraints, and one part for a goal that is statically false. 0 iff goal_holds().
    [[nodiscard]] u32 unsatisfied_goals() const noexcept
    {
        const plan::Goal& g = m_e.compiled().goal;
        u32 n = g.unsatisfiable ? 1 : 0;
        for (const plan::Check& c : g.lits)
            n += m_e.holds(c) ? 0 : 1;
        for (const plan::NumCheck& c : m_e.compiled().num.goal)
            n += m_e.holds(c) ? 0 : 1;
        return n;
    }
    [[nodiscard]] bool needs_view_for_goal() const noexcept { return m_e.compiled().goal.uses_derived; }
    /// Prepares s for the goal test alone: the view and the axioms only where the goal has derived literals.
    void point_at(StateView s)
    {
        if (needs_view_for_goal())
            return prepare(s);
        m_e.set_state(s.w, s.nw);
        m_e.set_numeric(s.num);
    }

    /// Calls emit(u32 schema, const ObjectId* binding, const Delta& delta) -> bool for every applicable action of the
    /// prepared state. With Stop, emit returning false ends the enumeration and generate returns false.
    template<bool Stop, class Emit>
    bool generate(Emit&& emit)
    {
        return generate<Stop>(static_cast<Emit&&>(emit), m_witness, m_canonical);
    }
    /// generate() with explicit settings (searches pass their own options instead of changing this object's), over
    /// the schemas [first_schema, end_schema) only.
    template<bool Stop, class Emit>
    bool generate(Emit&& emit, bool witness_pruning, bool canonical_order, u32 first_schema = 0,
                  u32 end_schema = ~u32{0})
    {
        return generate_polled<Stop>(static_cast<Emit&&>(emit), NeverStop{}, witness_pruning, canonical_order,
                                     first_schema, end_schema);
    }

    /// generate() that also asks stop() -> bool whether to give up while it buffers and sorts a schema's bindings for
    /// the canonical order, work that emits nothing and so cannot be stopped through emit: a schema with tens of
    /// millions of applicable bindings in one state takes seconds there. stop() is asked every few thousand
    /// bindings; once it answers true generate_polled returns false at once, having emitted part of the state's
    /// actions.
    template<bool Stop, class Emit, class StopFn>
    bool generate_polled(Emit&& emit, StopFn&& stop, bool witness_pruning, bool canonical_order, u32 first_schema = 0,
                         u32 end_schema = ~u32{0})
    {
        constexpr bool polled = !std::is_same_v<std::remove_cvref_t<StopFn>, NeverStop>;
        m_e.clear_stop();
        m_cd.num = m_e.numeric();
        const u32 wi = witness_pruning ? 0 : 1;
        const u32 end = std::min(end_schema, static_cast<u32>(m_schemas.size()));
        for (u32 s = first_schema; s < end; ++s)
        {
            if (m_only && !m_only[s])
                continue;
            SchemaExec& se = m_schemas[s];
            if (!canonical_order || se.ordered[wi])
            {
                auto f = [&]() -> bool
                {
                    if (!collect(se))
                        return true;  // numeric effects break the applicability rules
                    return emit(s, m_e.bind(), delta(se));
                };
                m_e.run<Stop>(se.pre[wi], f);
                if constexpr (Stop)
                    if (m_e.stopped())
                        return false;
                continue;
            }
            // canonical order: buffer the bindings of this schema, sort them, then collect effects and emit
            const u32 arity = se.plan->arity;
            m_rows.clear();
            usize until_poll = k_poll_bindings;
            auto buffer = [&]() -> bool
            {
                if constexpr (polled)
                    if (m_rows.size() + arity > m_rows.capacity())  // the growth copies every row so far: ask first
                    {
                        until_poll = k_poll_bindings;
                        if (stop())
                            return false;
                    }
                const ObjectId* b = m_e.bind();
                for (u32 i = 0; i < arity; ++i)
                    m_rows.push_back(b[i].v);
                if constexpr (polled)
                    if (--until_poll == 0)
                    {
                        until_poll = k_poll_bindings;
                        return !stop();
                    }
                return true;
            };
            m_e.run<polled>(se.pre[wi], buffer);
            if constexpr (polled)
                if (m_e.stopped())
                    return false;
            const usize n = m_rows.size() / arity;
            if (n == 0)
                continue;
            ObjectId* bind = m_e.bind();
            if (arity * m_pack_bits <= 64)
            {
                m_keys.clear();
                m_keys.reserve(n);
                for (usize r0 = 0; r0 < n; r0 += k_poll_bindings)
                {
                    if constexpr (polled)
                        if (r0 != 0 && stop())
                            return false;
                    const usize r1 = std::min(n, r0 + k_poll_bindings);
                    for (usize r = r0; r < r1; ++r)
                    {
                        u64 k = 0;
                        for (u32 i = 0; i < arity; ++i)
                            k = (k << m_pack_bits) | m_rows[r * arity + i];
                        m_keys.push_back(k);
                    }
                }
                if (!sort_keys(arity * m_pack_bits, stop))
                    return false;
                const u64 mask = m_pack_bits == 64 ? ~u64{0} : (u64{1} << m_pack_bits) - 1;
                for (usize r = 0; r < n; ++r)
                {
                    u64 k = m_keys[r];
                    for (u32 i = arity; i-- > 0;)
                    {
                        bind[i] = ObjectId{static_cast<u32>(k & mask)};
                        k >>= m_pack_bits;
                    }
                    if (!collect(se))
                        continue;
                    if (!emit(s, static_cast<const ObjectId*>(bind), delta(se)))
                        if constexpr (Stop)
                            return false;
                }
            }
            else
            {
                if (!sort_rows(arity, stop))
                    return false;
                const u32* rows = m_rows.data();
                for (usize r = 0; r < n; ++r)
                {
                    for (u32 i = 0; i < arity; ++i)
                        bind[i] = ObjectId{rows[static_cast<usize>(m_perm[r]) * arity + i]};
                    if (!collect(se))
                        continue;
                    if (!emit(s, static_cast<const ObjectId*>(bind), delta(se)))
                        if constexpr (Stop)
                            return false;
                }
            }
        }
        return true;
    }

    /// Whether the prepared state has an applicable action (witness pruning is used regardless of the setting).
    [[nodiscard]] bool any();

    /// Whether some full binding of schema is applicable in the prepared state, independent of witness settings.
    [[nodiscard]] bool schema_applicable(u32 schema);
    /// Objects extending prefix at depth to an applicable full binding. Writes words_for(num_objects) words;
    /// invalid schemas, depths, prefix lengths or objects produce zeros.
    void parameter_mask(u32 schema, std::span<const ObjectId> prefix, u32 depth, u64* out);
    /// Prepares a mask row, reusing the view and axiom closure when its contents match the last prepared mask row.
    void prepare_masks(StateView s);
    /// The successor of the prepared state `s` under `a` into out, without preparing s again (many labels of one
    /// state); false, leaving out and delta unspecified, if `a` is malformed or not applicable in s. With `delta`, the
    /// action's Delta (valid until the next call on this object).
    [[nodiscard]] bool apply_prepared(StateView s, const ActionLabel& a, StateBuilder& out, Delta* delta = nullptr);

    /// Effects of the binding currently in engine().bind() for `schema` (preconditions are not checked). Numeric tasks:
    /// `ok` is false when the numeric effects break the applicability rules (the delta is then incomplete).
    Delta effects(u32 schema, bool* ok = nullptr)
    {
        const bool valid = collect(m_schemas[schema]);
        if (ok)
            *ok = valid;
        m_cd.num = m_e.numeric();
        return delta(m_schemas[schema]);
    }

private:
    struct NeverStop
    {
        constexpr bool operator()() const noexcept { return false; }
    };
    /// Bindings buffered, and keys sorted, between two questions to generate_polled's stop.
    static constexpr usize k_poll_bindings = usize{1} << 14;
    /// Schemas with at least this many bindings in a state sort them by radix, as packed keys or, wider, as rows of
    /// ids (passes that can stop between chunks, and faster than a comparison sort at that size); fewer take std::sort.
    static constexpr usize k_radix_from = usize{1} << 16;

    /// m_perm = the order of the buffered rows (m_rows, `arity` ids each) that sorts them lexicographically; false
    /// (order unspecified) when stop() asked to give up. Many rows of a polled generation sort by radix, column by
    /// column from the last, with stop() asked between chunks.
    template<class StopFn>
    bool sort_rows(u32 arity, StopFn& stop)
    {
        const usize n = m_rows.size() / arity;
        const u32* rows = m_rows.data();
        m_perm.resize(n);
        for (usize r = 0; r < n; ++r)
            m_perm[r] = static_cast<u32>(r);
        if (n < k_radix_from || std::is_same_v<std::remove_cvref_t<StopFn>, NeverStop>)
        {
            std::sort(m_perm.begin(), m_perm.end(),
                      [&](u32 a, u32 b)
                      {
                          return std::lexicographical_compare(rows + static_cast<usize>(a) * arity, rows + static_cast<usize>(a + 1) * arity,
                                                              rows + static_cast<usize>(b) * arity, rows + static_cast<usize>(b + 1) * arity);
                      });
            return true;
        }
        constexpr u32 digit = 16;
        constexpr usize radix = usize{1} << digit;
        m_perm_tmp.resize(n);
        m_radix_count.resize(radix);
        u32* src = m_perm.data();
        u32* dst = m_perm_tmp.data();
        for (u32 col = arity; col-- > 0;)
            for (u32 shift = 0; shift < m_pack_bits; shift += digit)
            {
                auto key = [&](u32 r) { return (rows[static_cast<usize>(r) * arity + col] >> shift) & (radix - 1); };
                std::fill(m_radix_count.begin(), m_radix_count.end(), usize{0});
                for (usize i = 0; i < n; ++i)
                {
                    ++m_radix_count[key(src[i])];
                    if ((i + 1) % k_poll_bindings == 0 && stop())
                        return false;
                }
                usize sum = 0;
                for (usize& c : m_radix_count)
                    sum += std::exchange(c, sum);
                for (usize i = 0; i < n; ++i)
                {
                    dst[m_radix_count[key(src[i])]++] = src[i];
                    if ((i + 1) % k_poll_bindings == 0 && stop())
                        return false;
                }
                std::swap(src, dst);
            }
        if (src != m_perm.data())
            m_perm.swap(m_perm_tmp);
        return true;
    }

    /// Sorts m_keys (each below 2^bits) ascending; false (keys unspecified) when stop() asked to give up.
    template<class StopFn>
    bool sort_keys(u32 bits, StopFn& stop)
    {
        const usize n = m_keys.size();
        if (n < k_radix_from || std::is_same_v<std::remove_cvref_t<StopFn>, NeverStop>)
        {
            if (n > 1)
                std::sort(m_keys.begin(), m_keys.end());
            return true;
        }
        constexpr u32 digit = 16;
        constexpr usize radix = usize{1} << digit;
        m_keys_tmp.resize(n);
        m_radix_count.resize(radix);
        u64* src = m_keys.data();
        u64* dst = m_keys_tmp.data();
        for (u32 shift = 0; shift < bits; shift += digit)
        {
            std::fill(m_radix_count.begin(), m_radix_count.end(), usize{0});
            for (usize i = 0; i < n; ++i)
            {
                ++m_radix_count[(src[i] >> shift) & (radix - 1)];
                if ((i + 1) % k_poll_bindings == 0 && stop())
                    return false;
            }
            usize sum = 0;
            for (usize& c : m_radix_count)
                sum += std::exchange(c, sum);
            for (usize i = 0; i < n; ++i)
            {
                dst[m_radix_count[(src[i] >> shift) & (radix - 1)]++] = src[i];
                if ((i + 1) % k_poll_bindings == 0 && stop())
                    return false;
            }
            std::swap(src, dst);
        }
        if (src != m_keys.data())
            m_keys.swap(m_keys_tmp);
        return true;
    }

    struct SchemaExec
    {
        const plan::Schema* plan = nullptr;
        detail::ExecMatcher pre[2];  // witness pruning on / off
        std::vector<detail::ExecMatcher> ces;
        bool ordered[2] = {false, false};  // emits in canonical order without sorting
        bool numeric = false;              // numeric or total-cost effects (collect_numeric)
        std::vector<std::unique_ptr<detail::ExecMatcher>> masks;
    };

    /// The Delta of the action collected last for schema `se` (valid until the next collect). A schema without numeric
    /// and total-cost effects keeps the parent's numeric words and has no writes: its collect() touches no numeric
    /// scratch and its Delta is m_cd, whose numeric part is set once per state (classical tasks pay nothing).
    [[nodiscard]] const Delta& delta(const SchemaExec& se) noexcept
    {
        if (se.numeric) [[unlikely]]
        {
            m_nd = Delta{m_adds, m_dels, m_dnum, m_nnum, {m_writes.data(), m_writes.size()}, {m_aux.data(), m_aux.size()}};
            return m_nd;
        }
        m_cd.add = {m_adds.data(), m_adds.size()};
        m_cd.del = {m_dels.data(), m_dels.size()};
        return m_cd;
    }

    /// Effects of the bound action: false if its numeric effects break the applicability rules.
    bool collect(SchemaExec& se)
    {
        if (se.numeric) [[unlikely]]
            return collect_numeric(se);
        collect_literals(se);
        return true;
    }
    bool collect_numeric(SchemaExec& se);
    bool numeric_effects(const std::vector<plan::NumEffect>& es, bool has_aux, const plan::AuxEffect& aux,
                         std::vector<NumericWrite>& writes, std::vector<AuxWrite>& auxes);
    void ce_literals(const plan::CondEffect& ce)
    {
        for (const plan::Pattern& p : ce.dels)
            if (const u32 s = m_e.find(p); s != AtomIndex::k_empty)
                m_dels.push_back(SlotId{s});
        for (const plan::Pattern& p : ce.adds)
            m_adds.push_back(SlotId{m_e.intern(p)});
    }

    /// Calls f() for every firing binding of conditional effect `ce` (bound in m_e.bind()): the matcher, or the true
    /// atoms of its driver predicate (plan::CondEffect::driver).
    template<class F>
    void run_ce(const plan::CondEffect& ce, detail::ExecMatcher& xm, F& f)
    {
        if (ce.driver == plan::CondEffect::k_no_driver)
        {
            m_e.run<false>(xm, f);
            return;
        }
        const plan::Matcher& m = ce.cond;
        ObjectId* bind = m_e.bind();
        const formalism::Term* terms = ce.driver_terms.data();
        const u32 n = static_cast<u32>(ce.driver_terms.size()), OW = m_e.ow();
        const AtomIndex& atoms = m_e.atoms();
        for (u32 s : m_e.true_atoms(ce.driver))
        {
            const u32* args = atoms.record(AtomKind::Fluent, s) + 1;
            for (u32 i = 0; i < n; ++i)
                if (terms[i] >= static_cast<formalism::Term>(m.first_free))
                    bind[terms[i]] = ObjectId{args[i]};
            bool ok = true;
            for (u32 i = 0; i < n && ok; ++i)  // objects, prebound parameters and repeated forall parameters
                ok = (terms[i] >= 0 ? bind[terms[i]].v : formalism::term_object(terms[i]).v) == args[i];
            for (u32 v = m.first_free; v < m.total && ok; ++v)
            {
                const u32 o = bind[v].v;
                ok = (m.dom0[static_cast<usize>(v) * OW + (o >> 6)] >> (o & 63)) & 1;
            }
            for (usize i = 0; i < ce.lits.size() && ok; ++i)
                ok = m_e.holds(ce.lits[i]);
            for (usize i = 0; i < m.npre.size() && ok; ++i)
                ok = m_e.holds(m.npre[i]);
            for (usize i = 0; i < m.nchecks.size() && ok; ++i)
                ok = m_e.holds(m.nchecks[i]);
            if (ok)
                f();
        }
    }

    void collect_literals(SchemaExec& se)
    {
        m_adds.clear();
        m_dels.clear();
        const plan::Schema& ps = *se.plan;
        for (const plan::Pattern& p : ps.dels)
            if (const u32 s = m_e.find(p); s != AtomIndex::k_empty)
                m_dels.push_back(SlotId{s});
        for (const plan::Pattern& p : ps.adds)
            m_adds.push_back(SlotId{m_e.intern(p)});
        for (usize i = 0; i < ps.ces.size(); ++i)
        {
            const plan::CondEffect& ce = ps.ces[i];
            auto f = [&]() -> bool
            {
                for (const plan::Pattern& p : ce.dels)
                    if (const u32 s = m_e.find(p); s != AtomIndex::k_empty)
                        m_dels.push_back(SlotId{s});
                for (const plan::Pattern& p : ce.adds)
                    m_adds.push_back(SlotId{m_e.intern(p)});
                return true;
            };
            run_ce(ce, se.ces[i], f);
        }
    }
    bool bind_label(const ActionLabel& a);
    bool applicable_bound(u32 schema) const;
    /// out = s with the effects of `schema` under the bound binding (applicability checked and collected).
    Delta write_successor(StateView s, u32 schema, StateBuilder& out);

    detail::Engine& m_e;
    AxiomEvaluator& m_ax;
    std::vector<SchemaExec> m_schemas;
    std::vector<u32> m_arity;
    LineVector<SlotId> m_adds, m_dels;  // per-state scratch (see LineAllocator)
    Delta m_cd, m_nd;                   // delta(): classical schemas, numeric schemas
    LineVector<u32> m_rows, m_perm, m_perm_tmp;
    LineVector<u64> m_keys, m_keys_tmp;
    std::vector<usize> m_radix_count;
    // numerics (per-state scratch)
    const u64* m_dnum = nullptr;  // the delta's numeric words: the parent's, or m_num_next
    u32 m_nnum = 0;
    LineVector<u64> m_num_next;
    LineVector<u8> m_fam;  // per slot: the effect family recorded for the current binding
    LineVector<u32> m_fam_touched;
    u8 m_aux_fam = 0;
    std::vector<NumericWrite> m_writes, m_tw;
    std::vector<AuxWrite> m_aux, m_ta;
    std::vector<f64> m_vals;  // per slot: the successor value being built
    LineVector<u32> m_val_touched;
    LineVector<u8> m_val_mark;
    u32 m_pack_bits = 1;
    const u8* m_only = nullptr;  // set_schema_filter
    bool m_witness = true;
    bool m_canonical = true;
    State m_mask_state;
    u64 m_mask_revision = ~u64{0};
    detail::ExecMatcher& mask_matcher(u32 schema, u32 depth);
};

/// Builds the successor words of `cur` (n words) under delta d (delete, then add) into out, grown as needed.
/// Returns the trimmed length. `out` is any vector of u64 (a LineVector for per-thread hot loops).
template<class Vec>
inline u32 apply_delta(const u64* cur, u32 n, const Delta& d, Vec& out)
{
    u32 wn = n;
    MYMYR_NOVECTOR
    for (SlotId a : d.add)
    {
        const u32 w = bits::word_of(a.v) + 1;
        wn = w > wn ? w : wn;
    }
    if (out.size() < wn) [[unlikely]]
        out.resize(wn + 8, 0);
    u64* nx = out.data();
    u32 i = 0;
    MYMYR_NOVECTOR
    for (; i < n; ++i)  // states are a few words: a loop beats a memcpy call
        nx[i] = cur[i];
    MYMYR_NOVECTOR
    for (; i < wn; ++i)
        nx[i] = 0;
    for (SlotId x : d.del)
        if (bits::word_of(x.v) < wn)
            bits::reset(nx, x.v);
    for (SlotId x : d.add)
        bits::set(nx, x.v);
    MYMYR_NOVECTOR
    while (wn > 0 && nx[wn - 1] == 0)
        --wn;
    return wn;
}
}  // namespace mymyr
