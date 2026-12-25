#include "mymyr/cuda/encoding.hpp"
#include "mymyr/encoding/detail/lanes.hpp"
#include "encoding_rows.hpp"

#include <limits>
#include <optional>
#include <stdexcept>

namespace mymyr::cuda
{
namespace
{
[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument("mymyr: encoding: " + what); }

/// The constant literals of appended rows against the column of a ring (none: ring.rows null); `what` they are of.
void check_ring_constants(const encoding::ConstantInput& c, const encoding::ConstantInput& ring,
                          const std::string& what)
{
    if (!c.rows)
        return;
    if (!ring.rows)
        refuse("the device ring holds no constant " + what + " literals: construct it with room for them");
    if (c.width != ring.width || c.capacity > ring.capacity || (c.stride != 0 && c.stride < u64{c.capacity} * c.width))
        refuse("the constant " + what + " literals of the appended rows are " + std::to_string(c.capacity) +
               " rows of " + std::to_string(c.width) + " columns, the device ring holds at most " +
               std::to_string(ring.capacity) + " of " + std::to_string(ring.width));
}

/// The previous states of appended rows against the columns of a ring (none: ring.previous null).
void check_ring_previous(const DeviceEncodeInput& in, const DeviceEncodeInput& ring)
{
    if (!ring.previous && (in.previous || in.previous_derived))
        refuse("previous states are given, but the device ring's schema does not compare with them");
    if (!ring.previous)
        return;
    if (!in.previous)
        refuse("the device ring holds the previous state of each row: every append gives them, at the first state of "
               "an episode the states themselves");
    if (in.previous_stride < u64{in.state_words} + in.numeric_words)
        refuse("the row stride of the previous states is smaller than their width");
    if (bool(in.previous_derived) != bool(ring.previous_derived) ||
        (in.previous_derived && in.previous_derived_stride < ring.previous_derived_stride))
        refuse(ring.previous_derived ? "the device ring holds the derived words of the previous states: every append "
                                       "gives them, as wide as the table's"
                                     : "the device ring holds no derived words of the previous states: construct it "
                                       "with derived words");
}

/// The subgoal layers of appended rows against the columns of a ring (none: ring.subgoals.layers 0).
void check_ring_subgoals(const DeviceEncodeInput& in, const DeviceEncodeInput& ring)
{
    const encoding::LayerInput &m = in.subgoals, &r = ring.subgoals;
    if (!m.layers && !m.pos && !m.derived_pos && !in.subgoal_constants.rows)
        return;
    if (!r.layers)
        refuse("the device ring holds no subgoal layers: construct it with room for them");
    if (m.layers > r.layers)
        refuse("the appended rows have " + std::to_string(m.layers) + " subgoal layers, the device ring holds " +
               std::to_string(r.layers));
    if (m.layers && (!m.pos || !m.neg || (m.derived_pos == nullptr) != (m.derived_neg == nullptr)))
        refuse("the subgoal masks come in pairs, and derived masks need the masks over the fluent slots");
    if (m.derived_pos && !r.derived_pos)
        refuse("the device ring holds no derived masks for its subgoal layers: construct it with derived subgoal "
               "masks");
    if (m.layers && (m.words != r.words || (m.stride && m.stride < u64{m.layers} * m.words) ||
                     (m.derived_pos && (m.derived_words != r.derived_words ||
                                        (m.derived_stride && m.derived_stride < u64{m.layers} * m.derived_words)))))
        refuse("the subgoal masks of the appended rows must be as wide as the device ring's (the table's words and "
               "derived words)");
    if (in.subgoal_constants.rows && !m.layers)
        refuse("the constant literals of subgoal layers need the layers' masks");
    check_ring_constants(in.subgoal_constants, ring.subgoal_constants, "subgoal");
}

/// The expansion rows of appended states against the columns of a ring (none: ring.actions.offsets null).
void check_ring_actions(const DeviceActionInput& in, const DeviceActionInput& ring)
{
    if (!in.offsets && !ring.offsets)
        return;
    if (!ring.offsets)
        refuse("the device ring holds no expansion rows: construct it with room for them");
    if (!in.offsets)
        refuse("the device ring holds the expansion rows of its states: every append gives them");
    if (in.label_width != ring.label_width)
        refuse("the bindings of the appended expansion rows have " + std::to_string(in.label_width) +
               " columns, the device ring's " + std::to_string(ring.label_width) + " (the table's label width)");
    if ((in.capacity && (!in.schema || (in.label_width && !in.binding))) ||
        (ring.capacity && (!ring.schema || !ring.index || (ring.label_width && !ring.binding))))
        refuse("expansion rows need schema and binding arrays, and those of a device ring an index");
    if (ring.capacity > static_cast<u64>(std::numeric_limits<i32>::max()))
        refuse("the expansion rows of a device ring are counted in int32: at most 2**31 - 1");
}

/// The states that `rows` expansion rows lead to against those of a ring (none: ring.succ null). Without a row their
/// arrays may be missing.
void check_ring_after(const DeviceAfterInput& in, const DeviceAfterInput& ring, u64 rows)
{
    if (!in.succ && !in.derived && !ring.succ)
        return;
    if (!ring.succ)
        refuse("the device ring holds no states after the actions: its schema reads none");
    if (rows == 0)
        return;
    if (!in.succ)
        refuse("the device ring holds the states that the expansion rows lead to: every append gives them");
    if (in.words != ring.words || in.stride < in.words || ring.stride < ring.words)
        refuse("the states after the appended actions have " + std::to_string(in.words) + " words, the device ring's " +
               std::to_string(ring.words) + " (the table's words)");
    if (bool(in.derived) != bool(ring.derived) || (in.derived && in.derived_stride < ring.derived_stride))
        refuse(ring.derived ? "the device ring holds the derived words of the states after the actions: every append "
                              "gives them, as wide as the table's"
                            : "the device ring holds no derived words of the states after the actions: construct it "
                              "with derived words");
}

/// The history of appended rows against the history columns of a ring (none: ring.masks.layers 0).
void check_ring_history(const encoding::HistoryInput& in, const encoding::HistoryInput& ring)
{
    const encoding::LayerInput &m = in.masks, &r = ring.masks;
    const bool given = m.layers || in.count || in.dt || in.action_schema || m.pos || m.derived_pos;
    if (!given)
        return;
    if (!r.layers || !ring.count || !ring.dt)
        refuse("the device ring holds no history steps: construct it with room for them");
    if (m.layers > r.layers)
        refuse("the appended rows have " + std::to_string(m.layers) + " history steps, the device ring holds at most " +
               std::to_string(r.layers));
    if (m.layers && !in.dt)
        refuse("the history steps need their dt");
    if ((m.pos == nullptr) != (m.neg == nullptr) || (m.derived_pos == nullptr) != (m.derived_neg == nullptr) ||
        (m.derived_pos && !m.pos))
        refuse("the history masks come in pairs, and derived masks need the masks over the fluent slots");
    if (m.pos && !r.pos)
        refuse("the device ring holds no literal masks for its history steps: construct it with history literals");
    if (m.derived_pos && !r.derived_pos)
        refuse("the device ring holds no derived masks for its history steps: construct it with derived history masks");
    if (in.action_schema && !ring.action_schema)
        refuse("the device ring holds no actions for its history steps: its schema has no history_actions");
    if ((m.pos && (m.words != r.words || m.stride < u64{m.layers} * m.words)) ||
        (m.derived_pos && (m.derived_words != r.derived_words || m.derived_stride < u64{m.layers} * m.derived_words)))
        refuse("the history masks of the appended rows must be as wide as the device ring's (the table's words and "
               "derived words)");
    if (in.action_schema && m.layers && (!in.action_binding && in.action_width))
        refuse("the history actions need their bindings");
    if (in.action_schema && in.action_width != ring.action_width)
        refuse("the history actions of the appended rows have bindings of " + std::to_string(in.action_width) +
               " columns, the device ring's " + std::to_string(ring.action_width) + " (the table's largest action arity)");
}
}

void append_rows(const DeviceEncodeInput& in, const DeviceEncodeInput& ring, u64* status, cudaStream_t stream)
{
    if (!in.graphs) return;
    if (in.horizon.node_offsets || ring.horizon.node_offsets)
        refuse("a device ring carries no horizon views");
    auto invalid = [] { throw std::invalid_argument("mymyr: encoding: appended rows must match the device ring's columns and widths"); };
    check_ring_history(in.history, ring.history);
    check_ring_subgoals(in, ring);
    check_ring_actions(in.actions, ring.actions);
    check_ring_after(in.after, ring.after, in.actions.capacity);
    check_ring_previous(in, ring);
    if (!status || !ring.graphs || !ring.states || !ring.task_ids || in.graphs_device || in.row_start || in.dropped ||
        !in.states || in.state_words != ring.state_words || in.numeric_words != ring.numeric_words ||
        in.state_stride < u64{in.state_words} + in.numeric_words ||
        ring.state_stride < u64{ring.state_words} + ring.numeric_words)
        invalid();
    if (bool(in.derived) != bool(ring.derived) || (in.derived && in.derived_stride < ring.derived_stride) ||
        bool(in.goal_pos) != bool(ring.goal_pos) || bool(in.goal_neg) != bool(ring.goal_neg) ||
        bool(in.goal_derived_pos) != bool(ring.goal_derived_pos) || bool(in.goal_derived_neg) != bool(ring.goal_derived_neg) ||
        (in.goal_pos && (in.goal_words != ring.goal_words || (in.goal_stride && in.goal_stride < in.goal_words))) ||
        (in.goal_derived_pos && (in.goal_derived_words != ring.goal_derived_words ||
                               (in.goal_derived_stride && in.goal_derived_stride < in.goal_derived_words))))
        invalid();
    // (a ring holds constant goal literals only with goals, which every append then gives)
    check_ring_constants(in.goal_constants, ring.goal_constants, "goal");
    check(launch_append_rows(in, ring, status, stream), "append encoding rows");
}

void finish_rows(u64* status, u64 capacity, cudaStream_t stream)
{
    if (!status || !capacity)
        throw std::invalid_argument("mymyr: encoding: finish_rows needs ring status and a positive capacity");
    check(launch_clear_rows(status, capacity, false, stream), "finish encoding rows");
}

void check_stream_schema(const encoding::EncodingSchema& schema)
{
    if (schema.has_horizon())
        refuse("a device stream carries no horizon nodes or edges");
}

void clear_rows(u64* status, u64 capacity, cudaStream_t stream)
{
    if (!status || !capacity)
        throw std::invalid_argument("mymyr: encoding: clear_rows needs ring status and a positive capacity");
    check(launch_clear_rows(status, capacity, true, stream), "clear encoding rows");
}

struct DeviceRowStream::Impl
{
    static const ContextPtr& checked(const ContextPtr& ctx, const std::shared_ptr<const encoding::FlatEncoder>& host)
    {
        if (!host)
            throw std::invalid_argument("mymyr: encoding: a device stream needs an encoder");
        check_stream_schema(host->schema());
        return ctx;
    }

    /// The columns of the subgoal layers: every append writes all layers of its rows.
    template<class Table, class Allocate>
    void allocate_subgoals(u64 capacity, const RingSubgoals& subgoals, u32 constant_width, const Table& table,
                           Allocate& allocate)
    {
        encoding::LayerInput& m = ring.subgoals;
        m.layers = subgoals.layers;
        m.words = table.words();
        m.stride = u64{m.layers} * m.words;
        m.pos = static_cast<u64*>(allocate(capacity, m.stride * sizeof(u64)));
        m.neg = static_cast<u64*>(allocate(capacity, m.stride * sizeof(u64)));
        if (subgoals.derived && table.derived_words())
        {
            m.derived_words = table.derived_words();
            m.derived_stride = u64{m.layers} * m.derived_words;
            m.derived_pos = static_cast<u64*>(allocate(capacity, m.derived_stride * sizeof(u64)));
            m.derived_neg = static_cast<u64*>(allocate(capacity, m.derived_stride * sizeof(u64)));
        }
        if (subgoals.constant_literals)
        {
            const u64 stride = u64{subgoals.constant_literals} * constant_width;
            ring.subgoal_constants = {static_cast<i32*>(allocate(capacity, stride * sizeof(i32))), stride,
                                      subgoals.constant_literals, constant_width};
        }
    }

    /// The columns of the expansion rows, `rows` of them over the live rows of the ring.
    template<class Allocate>
    void allocate_actions(u64 capacity, u64 rows, u32 label_width, Allocate& allocate)
    {
        auto* offsets = static_cast<i32*>(allocate(capacity + 1, sizeof(i32)));
        check(cudaMemsetAsync(offsets, 0, sizeof(i32), stream), "initialize the ring's expansion offsets");
        DeviceActionInput& a = ring.actions;
        a.offsets = offsets;
        a.schema = static_cast<i32*>(allocate(rows, sizeof(i32)));
        a.index = static_cast<i32*>(allocate(rows, sizeof(i32)));
        a.label_width = label_width;
        a.capacity = rows;
        if (label_width)
            a.binding = static_cast<i32*>(allocate(rows, label_width * sizeof(i32)));
    }
    /// The columns of the states that the expansion rows lead to, with their derived words if the ring holds those.
    template<class Table, class Allocate>
    void allocate_after(u64 rows, const Table& table, Allocate& allocate)
    {
        DeviceAfterInput& s = ring.after;
        s.words = table.words();
        s.stride = s.words;
        s.succ = static_cast<u64*>(allocate(rows, s.stride * sizeof(u64)));
        if (!ring.derived)
            return;
        s.derived_stride = table.derived_words();
        s.derived = static_cast<u64*>(allocate(rows, s.derived_stride * sizeof(u64)));
    }

    /// The history columns of the ring: masks and dt zero, counts zero, actions -1 (no row has a step).
    template<class Table, class Allocate>
    void allocate_history(u64 capacity, const RingHistory& history, bool actions, const Table& table, Allocate& allocate)
    {
        encoding::LayerInput& m = ring.history.masks;
        const u64 steps = history.steps;
        m.layers = history.steps;
        if (history.literals)
        {
            m.words = table.words();
            m.stride = steps * m.words;
            auto* pos = static_cast<u64*>(allocate(capacity, m.stride * sizeof(u64)));
            auto* neg = static_cast<u64*>(allocate(capacity, m.stride * sizeof(u64)));
            check(cudaMemsetAsync(pos, 0, capacity * m.stride * sizeof(u64), stream), "initialize history masks");
            check(cudaMemsetAsync(neg, 0, capacity * m.stride * sizeof(u64), stream), "initialize history masks");
            m.pos = pos;
            m.neg = neg;
            if (history.derived && table.derived_words())
            {
                m.derived_words = table.derived_words();
                m.derived_stride = steps * m.derived_words;
                auto* dpos = static_cast<u64*>(allocate(capacity, m.derived_stride * sizeof(u64)));
                auto* dneg = static_cast<u64*>(allocate(capacity, m.derived_stride * sizeof(u64)));
                check(cudaMemsetAsync(dpos, 0, capacity * m.derived_stride * sizeof(u64), stream), "initialize history masks");
                check(cudaMemsetAsync(dneg, 0, capacity * m.derived_stride * sizeof(u64), stream), "initialize history masks");
                m.derived_pos = dpos;
                m.derived_neg = dneg;
            }
        }
        auto* dt = static_cast<i32*>(allocate(capacity, steps * sizeof(i32)));
        auto* count = static_cast<i32*>(allocate(capacity, sizeof(i32)));
        check(cudaMemsetAsync(dt, 0, capacity * steps * sizeof(i32), stream), "initialize history dt");
        check(cudaMemsetAsync(count, 0, capacity * sizeof(i32), stream), "initialize history counts");
        ring.history.dt = dt;
        ring.history.count = count;
        if (actions)
        {
            const u32 width = table.label_width();
            auto* schema = static_cast<i32*>(allocate(capacity, steps * sizeof(i32)));
            check(cudaMemsetAsync(schema, 0xff, capacity * steps * sizeof(i32), stream), "initialize history actions");
            ring.history.action_schema = schema;
            ring.history.action_width = width;
            if (width)
            {
                auto* binding = static_cast<i32*>(allocate(capacity, steps * width * sizeof(i32)));
                check(cudaMemsetAsync(binding, 0xff, capacity * steps * width * sizeof(i32), stream),
                      "initialize history actions");
                ring.history.action_binding = binding;
            }
        }
    }

    /// The ring arrays of the definition's inputs (`extents`: per input its rows or items), as the flush passes them.
    template<class Table, class Allocate>
    void allocate_inputs(const encoding::SpecProgram& program, const std::vector<u64>& extents, u64 capacity,
                         const Table& table, Allocate& allocate)
    {
        const usize n = program.inputs.size();
        if (extents.size() != n)
            throw std::invalid_argument("mymyr: encoding: a device stream of a definition with " + std::to_string(n) +
                                        " inputs needs input_extents: per input the most rows of a graph (0 for state "
                                        "words), not " + std::to_string(extents.size()));
        inputs.assign(n, encoding::InputArrays{});
        input_fields.assign(n, {});
        input_states.assign(n, {});
        const u32 W = table.words(), D = table.derived_words(), B = table.label_width();
        const auto ints = [&](u64 width)
        {
            auto* p = static_cast<i32*>(allocate(capacity, width * sizeof(i32)));
            check(cudaMemsetAsync(p, 0, capacity * width * sizeof(i32), stream), "initialize a device stream input");
            return p;
        };
        const auto words = [&](u64 width) { return static_cast<u64*>(allocate(capacity, width * sizeof(u64))); };
        for (usize k = 0; k < n; ++k)
        {
            const encoding::SpecProgram::Input& input = program.inputs[k];
            encoding::InputArrays& a = inputs[k];
            const u64 extent = extents[k];
            if (extent > std::numeric_limits<u32>::max())
                throw std::invalid_argument("mymyr: encoding: the input_extents entry of the input '" + input.name +
                                            "' is past 32 bits");
            if (input.kind == encoding::InputKind::StateWords)
            {
                a.words = words(W);
                a.width = W;
                a.stride = W;
            }
            else if (const u32 arity = input.list_arity(); arity != 0)
            {
                a.count = ints(1);
                a.rows = extent;
                a.objects = ints(std::max<u64>(1, extent * arity));
                if (encoding::has_first_operand(program, static_cast<u32>(k)))
                    a.first = ints(1);
            }
            else
            {
                a.count = ints(1);
                a.head = ints(1);
                if (encoding::has_first_operand(program, static_cast<u32>(k)))
                    a.first = ints(1);
                a.items = input.fields.empty() ? k_fieldless_items : extent;
                input_fields[k].assign(input.fields.size(), nullptr);
                for (usize j = 0; j < input.fields.size(); ++j)
                    switch (input.fields[j].type)
                    {
                    case encoding::FieldType::I32:
                    case encoding::FieldType::Ref: input_fields[k][j] = ints(std::max<u64>(1, extent)); break;
                    case encoding::FieldType::Objects:
                        input_fields[k][j] = ints(std::max<u64>(1, extent * input.fields[j].arity));
                        break;
                    case encoding::FieldType::States:
                    {
                        input_states[k].resize(input.fields.size());
                        encoding::StateColumn& c = input_states[k][j];
                        c.words = words(std::max<u64>(1, extent * W));
                        c.width = W;
                        c.stride = W;
                        if (ring.derived)
                        {
                            c.derived = words(std::max<u64>(1, extent * D));
                            c.derived_width = D;
                            c.derived_stride = D;
                        }
                        break;
                    }
                    case encoding::FieldType::SignedMasks:
                        a.masks.pos = words(std::max<u64>(1, extent * W));
                        a.masks.neg = words(std::max<u64>(1, extent * W));
                        a.masks.words = W;
                        a.masks.stride = extent * W;
                        if (D)
                        {
                            a.masks.derived_pos = words(std::max<u64>(1, extent * D));
                            a.masks.derived_neg = words(std::max<u64>(1, extent * D));
                            a.masks.derived_words = D;
                            a.masks.derived_stride = extent * D;
                        }
                        break;
                    case encoding::FieldType::TaggedBinding:
                        a.schema = ints(std::max<u64>(1, extent));
                        a.binding = B ? ints(extent * B) : nullptr;
                        a.binding_width = B;
                        break;
                    }
                a.fields = input_fields[k].data();
                if (!input_states[k].empty())
                    a.states = input_states[k].data();
            }
        }
        ring.inputs = inputs.data();
        ring.num_inputs = static_cast<u32>(n);
    }

    /// The columns that copy the inputs `given` of `rows` appended rows into the ring. Throws std::invalid_argument for
    /// inputs that are not the definition's, a missing required input, and more rows, or other widths, than
    /// the ring holds.
    std::vector<RingColumn> input_columns(const encoding::SpecProgram& program, const encoding::InputArrays* given,
                                          u32 num_given, u64 rows) const
    {
        const usize n = program.inputs.size();
        if (num_given != n || (n != 0 && !given))
            throw std::invalid_argument("mymyr: encoding: the definition has " + std::to_string(n) +
                                        " inputs, the append gives " + std::to_string(num_given));
        std::vector<RingColumn> out;
        const auto units = [](const auto* p) { return reinterpret_cast<const u32*>(p); };
        const auto ring_units = [](const auto* p) { return const_cast<u32*>(reinterpret_cast<const u32*>(p)); };
        for (usize k = 0; k < n; ++k)
        {
            const encoding::SpecProgram::Input& input = program.inputs[k];
            const encoding::InputArrays& a = given[k];
            const encoding::InputArrays& r = inputs[k];
            const std::string name = "mymyr: encoding: the input '" + input.name + "'";
            const bool present =
                input.kind == encoding::InputKind::StateWords ? a.words != nullptr : a.count || a.offsets;
            if (!present && !input.optional && rows)
                throw std::invalid_argument(name + " is required: the append does not give it");
            if (a.offsets && (a.count || a.head))
                throw std::invalid_argument(name + " is given by offsets and by counts or ring heads: give one form");
            // rows by their offsets: as many as all appended rows have, a row's own bounded where they are copied
            const bool ragged = present && a.offsets;
            const u64 total = input.list_arity() != 0 ? a.rows : a.items;
            if (ragged && total > std::numeric_limits<i32>::max())
                throw std::invalid_argument(name + " has " + std::to_string(total) + " rows, past its int32 offsets");
            // references hold the serial numbers of a call that gives them, else the places of the rows
            const auto first_column = [&]
            {
                if (r.first)
                    out.push_back({present ? units(a.first) : nullptr, ring_units(r.first), 1, 0, 1, nullptr, nullptr,
                                   nullptr, 1, 0, 0, RingColumnKind::Row});
            };
            if (input.kind == encoding::InputKind::StateWords)
            {
                if (present && (a.width != r.width || a.stride < a.width))
                    throw std::invalid_argument(name + " has " + std::to_string(a.width) +
                                                " words, the device ring holds " + std::to_string(r.width));
                out.push_back({present ? units(a.words) : nullptr, ring_units(r.words), a.stride * 2, 0, u64{r.width} * 2,
                               nullptr, nullptr, nullptr, r.width * 2u, 0, 0, RingColumnKind::Row});
            }
            else if (const u32 arity = input.list_arity(); arity != 0)
            {
                if (present && !ragged && a.rows > r.rows)
                    throw std::invalid_argument(name + " has " + std::to_string(a.rows) +
                                                " rows, the device ring holds " + std::to_string(r.rows) +
                                                " (input_extents)");
                const u32 given_rows = present ? static_cast<u32>(a.rows) : 0u;
                const u32 held = static_cast<u32>(r.rows);
                out.push_back({nullptr, ring_units(r.count), 0, 0, 1, present ? a.count : nullptr, nullptr,
                               present ? a.offsets : nullptr, 1, given_rows, held, RingColumnKind::Count});
                first_column();
                if (ragged)
                    out.push_back({units(a.objects), ring_units(r.objects), 0, arity, r.rows * arity, nullptr, nullptr,
                                   a.offsets, arity, given_rows, held, RingColumnKind::Items});
                else if (given_rows)
                    out.push_back({units(a.objects), ring_units(r.objects), u64{given_rows} * arity, 0, r.rows * arity,
                                   nullptr, nullptr, nullptr, given_rows * arity, 0, 0, RingColumnKind::Row});
            }
            else
            {
                const bool fieldless = input.fields.empty();
                if (present && !fieldless && !ragged && a.items > r.items)
                    throw std::invalid_argument(name + " has " + std::to_string(a.items) +
                                                " rows, the device ring holds " + std::to_string(r.items) +
                                                " (input_extents)");
                const u32 items = present && !fieldless ? static_cast<u32>(a.items) : 0u;
                const u32 H = fieldless ? 0u : static_cast<u32>(r.items);
                const i32* count = present ? a.count : nullptr;
                const i32* head = present ? a.head : nullptr;
                const i32* offsets = ragged ? a.offsets : nullptr;
                const u32 bounded = static_cast<u32>(k_fieldless_items);
                out.push_back({nullptr, ring_units(r.count), 0, 0, 1, count, head, offsets, 1,
                               ragged && fieldless ? bounded : items, ragged && fieldless ? bounded : H,
                               RingColumnKind::Count});
                out.push_back({nullptr, ring_units(r.head), 0, 0, 1, nullptr, nullptr, nullptr, 1, 0, 0,
                               RingColumnKind::Head});
                first_column();
                const auto item_column = [&](const void* src, const void* dst, u64 src_row, u64 src_item, u32 per_item)
                {
                    out.push_back({present ? units(static_cast<const u32*>(src)) : nullptr,
                                   ring_units(static_cast<const u32*>(dst)), src_row, src_item, u64{H} * per_item,
                                   count, head, offsets, per_item, items, H, RingColumnKind::Items});
                };
                for (usize j = 0; j < input.fields.size(); ++j)
                {
                    const std::string field = name + ", column '" + input.fields[j].name + "',";
                    switch (input.fields[j].type)
                    {
                    case encoding::FieldType::I32:
                    case encoding::FieldType::Ref:
                    case encoding::FieldType::Objects:
                    {
                        if (present && items && (!a.fields || !a.fields[j]))
                            throw std::invalid_argument(field + " is null");
                        const u32 width =
                            input.fields[j].type == encoding::FieldType::Objects ? input.fields[j].arity : 1u;
                        item_column(present && a.fields ? a.fields[j] : nullptr, r.fields[j], a.items * width, width,
                                    width);
                        break;
                    }
                    case encoding::FieldType::States:
                    {
                        const encoding::StateColumn from = present && a.states ? a.states[j] : encoding::StateColumn{};
                        const encoding::StateColumn& to = r.states[j];
                        if (present && items && (!from.words || from.width != to.width || from.stride < from.width))
                            throw std::invalid_argument(field + " needs states of the table's words");
                        item_column(from.words, to.words, a.items * from.stride * 2, from.stride * 2, to.width * 2u);
                        if (present && items && bool(from.derived) != bool(to.derived))
                            throw std::invalid_argument(
                                field + (to.derived
                                             ? " needs the derived words of its states: the device ring holds them"
                                             : " has derived words: construct the device ring with derived words"));
                        if (to.derived)
                        {
                            if (from.derived &&
                                (from.derived_width != to.derived_width || from.derived_stride < from.derived_width))
                                throw std::invalid_argument(field + " needs derived words as wide as the table's");
                            item_column(from.derived, to.derived, a.items * from.derived_stride * 2,
                                        from.derived_stride * 2, to.derived_width * 2u);
                        }
                        break;
                    }
                    case encoding::FieldType::SignedMasks:
                    {
                        const encoding::LayerInput& m = a.masks;
                        if (present && items &&
                            (!m.pos || !m.neg || m.words != r.masks.words || m.stride < u64{items} * m.words ||
                             (m.derived_pos && (m.derived_words != r.masks.derived_words ||
                                                m.derived_stride < u64{items} * m.derived_words))))
                            throw std::invalid_argument(field + " needs its masks over the table's words (and its "
                                                                "derived masks over the table's derived words)");
                        const u32 w = r.masks.words * 2u, d = r.masks.derived_words * 2u;
                        item_column(m.pos, r.masks.pos, m.stride * 2, w, w);
                        item_column(m.neg, r.masks.neg, m.stride * 2, w, w);
                        if (r.masks.derived_pos)
                        {
                            item_column(m.derived_pos, r.masks.derived_pos, m.derived_stride * 2, d, d);
                            item_column(m.derived_neg, r.masks.derived_neg, m.derived_stride * 2, d, d);
                        }
                        break;
                    }
                    case encoding::FieldType::TaggedBinding:
                        if (present && items && (!a.schema || a.binding_width != r.binding_width ||
                                                 (r.binding_width && !a.binding)))
                            throw std::invalid_argument(field + " needs its schemas and bindings of " +
                                                        std::to_string(r.binding_width) + " objects");
                        item_column(a.schema, r.schema, a.items, 1, 1);
                        if (r.binding_width)
                            item_column(a.binding, r.binding, a.items * r.binding_width, r.binding_width,
                                        r.binding_width);
                        break;
                    }
                }
            }
        }
        return out;
    }

    ContextPtr context;
    DeviceEncoder encoder;
    cudaStream_t stream;
    DeviceEncodeInput ring;
    std::vector<DeviceBuffer> columns;
    std::optional<EncodingWorkspace> workspace;
    const encoding::SpecProgram* program = nullptr;  // the definition of a custom schema with inputs
    std::vector<encoding::InputArrays> inputs;
    std::vector<std::vector<const i32*>> input_fields;
    std::vector<std::vector<encoding::StateColumn>> input_states;

    Impl(ContextPtr ctx, std::shared_ptr<const encoding::FlatEncoder> host, u64 capacity, cudaStream_t s,
         bool goals, bool derived, bool derived_goals, u32 constant_literals, const RingHistory& history,
         const std::vector<u64>& input_extents, const RingSubgoals& subgoals, u64 action_rows)
        : context(std::move(ctx)), encoder(checked(context, host), host), stream(s ? s : context->stream())
    {
        if (!capacity || (derived_goals && !goals))
            throw std::invalid_argument("mymyr: encoding: a device stream needs positive capacity and derived goals need fluent goals");
        if (constant_literals && !goals)
            throw std::invalid_argument("mymyr: encoding: constant goal literals need goal masks");
        const auto& options = host->schema().options();
        if (history.steps && !options.history)
            throw std::invalid_argument("mymyr: encoding: history steps need a schema with history");
        if (history.steps && !history.literals && !options.history_actions)
            throw std::invalid_argument("mymyr: encoding: history steps without literals need the schema's history_actions");
        if (history.derived && !history.literals)
            throw std::invalid_argument("mymyr: encoding: derived history masks need history steps with literals");
        if (subgoals.layers > options.max_goal_level)
            refuse("a device ring of " + std::to_string(subgoals.layers) + " subgoal layers needs a schema with as "
                   "many levels, not " + std::to_string(options.max_goal_level));
        if (!subgoals.layers && (subgoals.derived || subgoals.constant_literals))
            refuse("derived masks and constant literals of subgoal layers need subgoal layers");
        if (action_rows && !host->schema().reads_actions())
            refuse("expansion rows need a schema with action relations");
        if (action_rows > static_cast<u64>(std::numeric_limits<i32>::max()))
            refuse("the expansion rows of a device ring are counted in int32: at most 2**31 - 1");
        DeviceGuard guard(context->device());
        ring.graphs = capacity;
        ring.row_capacity = capacity;
        ring.state_words = host->table().words();
        ring.numeric_words = host->table().numeric_words();
        ring.state_stride = u64{ring.state_words} + ring.numeric_words;
        ring.derived_stride = host->table().derived_words();
        ring.goal_words = ring.state_words;
        ring.goal_stride = ring.state_words;
        ring.goal_derived_words = host->table().derived_words();
        ring.goal_derived_stride = ring.goal_derived_words;
        const encoding::EncodingSchema& schema = host->schema();
        if (schema.custom() && !schema.spec()->inputs.empty())
            program = schema.spec().get();
        else if (!input_extents.empty())
            throw std::invalid_argument("mymyr: encoding: input_extents are for a definition with inputs");
        usize arrays = 32;
        for (usize k = 0; program && k < program->inputs.size(); ++k)
            arrays += 4 + 4 * std::max<usize>(1, program->inputs[k].fields.size());
        columns.reserve(arrays);
        auto allocate = [&](u64 count, u64 width) -> void*
        {
            if (width && count > std::numeric_limits<u64>::max() / width)
                throw std::overflow_error("mymyr: encoding: device stream size overflow");
            columns.emplace_back(context, count * width, stream);
            return columns.back().data();
        };
        auto* status = static_cast<u64*>(allocate(3, sizeof(u64)));
        check(cudaMemsetAsync(status, 0, 3 * sizeof(u64), stream), "initialize encoding ring");
        ring.row_start = status;
        ring.graphs_device = reinterpret_cast<const i64*>(status + 1);
        ring.dropped = status + 2;
        ring.states = static_cast<u64*>(allocate(capacity, ring.state_stride * sizeof(u64)));
        ring.task_ids = static_cast<i32*>(allocate(capacity, sizeof(i32)));
        if (derived && ring.derived_stride)
            ring.derived = static_cast<u64*>(allocate(capacity, ring.derived_stride * sizeof(u64)));
        if (host->schema().reads_previous())
        {
            ring.previous_stride = ring.state_stride;
            ring.previous = static_cast<u64*>(allocate(capacity, ring.previous_stride * sizeof(u64)));
            if (ring.derived)
            {
                ring.previous_derived_stride = ring.derived_stride;
                ring.previous_derived =
                    static_cast<u64*>(allocate(capacity, ring.previous_derived_stride * sizeof(u64)));
            }
        }
        if (goals)
        {
            ring.goal_pos = static_cast<u64*>(allocate(capacity, ring.goal_words * sizeof(u64)));
            ring.goal_neg = static_cast<u64*>(allocate(capacity, ring.goal_words * sizeof(u64)));
        }
        if (derived_goals && ring.goal_derived_words)
        {
            ring.goal_derived_pos = static_cast<u64*>(allocate(capacity, ring.goal_derived_words * sizeof(u64)));
            ring.goal_derived_neg = static_cast<u64*>(allocate(capacity, ring.goal_derived_words * sizeof(u64)));
        }
        const u32 width = encoding::detail::k_constant_objects + host->context().max_arity();
        if (constant_literals)
        {
            const u64 stride = u64{constant_literals} * width;
            ring.goal_constants = {static_cast<i32*>(allocate(capacity, stride * sizeof(i32))), stride,
                                   constant_literals, width};
        }
        if (subgoals.layers)
            allocate_subgoals(capacity, subgoals, width, host->table(), allocate);
        if (action_rows)
        {
            allocate_actions(capacity, action_rows, host->table().label_width(), allocate);
            if (schema.reads_after())
                allocate_after(action_rows, host->table(), allocate);
        }
        if (history.steps)
            allocate_history(capacity, history, options.history_actions, host->table(), allocate);
        if (program)
            allocate_inputs(*program, input_extents, capacity, host->table(), allocate);
        encoder.reserve(BatchShape{capacity, 0, 0, 0}, stream, encoder.link_scratch(ring));
        workspace.emplace(encoder.acquire(stream));
    }
};

DeviceRowStream::DeviceRowStream(ContextPtr ctx, std::shared_ptr<const encoding::FlatEncoder> encoder, u64 capacity,
                                 cudaStream_t stream, bool goals, bool derived, bool derived_goals,
                                 u32 constant_literals, const RingHistory& history,
                                 const std::vector<u64>& input_extents, const RingSubgoals& subgoals, u64 action_rows)
    : m_impl(std::make_unique<Impl>(std::move(ctx), std::move(encoder), capacity, stream, goals, derived, derived_goals,
                                    constant_literals, history, input_extents, subgoals, action_rows))
{
}
DeviceRowStream::~DeviceRowStream() = default;
u64 DeviceRowStream::capacity() const noexcept { return m_impl->ring.graphs; }
cudaStream_t DeviceRowStream::stream() const noexcept { return m_impl->stream; }
const u64* DeviceRowStream::status() const noexcept { return m_impl->ring.row_start; }
void DeviceRowStream::append(const DeviceEncodeInput& in)
{
    DeviceGuard guard(m_impl->context->device());
    if (m_impl->program)
    {
        // the rows' inputs go to the slots the rows take, before the append commits them
        const std::vector<RingColumn> all = m_impl->input_columns(*m_impl->program, in.inputs, in.num_inputs, in.graphs);
        for (usize first = 0; in.graphs && first < all.size(); first += k_ring_columns)
        {
            RingColumns chunk;
            chunk.count = static_cast<u32>(std::min<usize>(k_ring_columns, all.size() - first));
            std::copy_n(all.begin() + static_cast<std::ptrdiff_t>(first), chunk.count, chunk.column);
            check(launch_append_inputs(chunk, in.graphs, capacity(), status(), stream()), "append the rows' inputs");
        }
    }
    else if (in.inputs || in.num_inputs)
        throw std::invalid_argument("mymyr: encoding: the device ring's schema has no definition inputs");
    DeviceEncodeInput rows = in;
    rows.inputs = nullptr;
    rows.num_inputs = 0;
    append_rows(rows, m_impl->ring, const_cast<u64*>(status()), stream());
}
void DeviceRowStream::flush(const DeviceOutput& output)
{
    DeviceGuard guard(m_impl->context->device());
    m_impl->encoder.encode(*m_impl->workspace, m_impl->ring, output);
    finish_rows(const_cast<u64*>(status()), capacity(), stream());
}
void DeviceRowStream::clear()
{
    DeviceGuard guard(m_impl->context->device());
    clear_rows(const_cast<u64*>(status()), capacity(), stream());
}
}
