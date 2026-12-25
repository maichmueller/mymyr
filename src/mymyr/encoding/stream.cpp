#include "mymyr/encoding/stream.hpp"

#include "encode_pass.hpp"
#include "mymyr/core/hash.hpp"
#include "mymyr/encoding/literals.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace mymyr::encoding
{
namespace
{
[[noreturn]] void invalid(const std::string& why) { throw std::invalid_argument("mymyr: encoding: " + why); }

/// The per-row inputs the rows of a stream carry.
struct Inputs
{
    bool derived = false;        // the derived words of each row
    bool previous_derived = false;  // the derived words of each row's previous state
    bool goals = false;          // the goal masks over the fluent slots
    bool derived_goals = false;  // and over the derived slots
    bool actions = false;        // the action rows of each row's state
    bool action_derived = false;  // the derived words of the states after them
    std::vector<u64> custom;     // a custom schema: per input of its definition, whether the rows give it (bit 0),
                                 // their oldest serial number (bit 1) and the derived words of the states of column f
                                 // (bit 2 + f)
    [[nodiscard]] friend bool operator==(const Inputs&, const Inputs&) noexcept = default;
};

/// The inputs `inputs` in words; `program` names the inputs of a custom schema's definition.
[[nodiscard]] std::string describe(const Inputs& inputs, const SpecProgram* program)
{
    std::string out;
    const auto add = [&out](const char* what)
    {
        out += out.empty() ? "" : ", ";
        out += what;
    };
    if (inputs.derived)
        add("derived words");
    if (inputs.previous_derived)
        add("the derived words of the previous states");
    if (inputs.goals)
        add(inputs.derived_goals ? "goals with derived masks" : "goals");
    if (inputs.actions)
        add(inputs.action_derived ? "actions with the derived words after them" : "actions");
    for (usize k = 0; k < inputs.custom.size(); ++k)
        if (inputs.custom[k])
            add(("the input '" + program->inputs[k].name + "'" + (inputs.custom[k] & 2u ? " with first" : "") +
                 (inputs.custom[k] >> 2 ? " with derived words" : ""))
                    .c_str());
    return out.empty() ? "no per-row inputs" : out;
}

/// Whether the words [from, width) of a row are zero.
[[nodiscard]] bool zero_tail(const u64* row, u32 width, u32 from) noexcept
{
    for (u32 w = from; w < width; ++w)
        if (row[w] != 0)
            return false;
    return true;
}

/// Copies `source` (`from` words) into `to` words: truncated, or padded with zero words.
void copy_words(u64* to, u32 width, const u64* source, u32 from)
{
    const u32 common = std::min(width, from);
    if (common)
        std::memcpy(to, source, usize{common} * sizeof(u64));
    if (width > common)
        std::memset(to + common, 0, usize{width - common} * sizeof(u64));
}

/// `v`'s data, or a valid pointer to no element when it is empty (an input array of no rows or items is still given).
template<class T>
[[nodiscard]] const T* data_or_empty(const std::vector<T>& v) noexcept
{
    static const T k_none{};
    return v.empty() ? &k_none : v.data();
}

/// The inputs of a custom schema's definition (SpecProgram::inputs) that the rows of a stream give, by slot: a row's
/// state words in a fixed-width row of the table's words, and the rows of a rows input in an arena of the input, where
/// a slot owns one span of entries, beside the row's count. The retained rows are stored (every row for a definition
/// with links, whose references name rows outside the window too) oldest first (those of a ring in logical order), with
/// their int32 columns, their signed masks and states over the table's words and derived words (zero derived masks for
/// rows without them: they hold no literal) and their tagged bindings at the table's label width (-1 past a schema's
/// arity, as the encoder requires of a binding). A flush gathers them in the padded form of InputArrays: the rows of
/// every graph padded to the largest count of the flush, a stored row at its logical position (the positions before a
/// graph's window are padding, never read), so that a row's index, a collection's entity_ref, is the one its append
/// gave. Not synchronized.
class CustomInputs
{
public:
    CustomInputs(const FlatEncoder& encoder, u32 words, u32 derived_words, u32 label_width)
        : m_encoder(encoder), m_program(encoder.schema().custom() ? encoder.schema().spec().get() : nullptr),
          m_words(words), m_derived_words(derived_words), m_label_width(label_width)
    {
        if (!m_program)
            return;
        m_stored.resize(m_program->inputs.size());
        for (usize k = 0; k < m_stored.size(); ++k)
        {
            const SpecProgram::Input& input = m_program->inputs[k];
            Stored& st = m_stored[k];
            if (input.list_arity() != 0)
                st.int_width.push_back(input.list_arity());
            else if (input.kind == InputKind::Rows)
                layout_columns(st, input);
            st.ints.resize(st.int_width.size());
            st.bits.resize(st.bit_width.size());
        }
    }

    [[nodiscard]] const SpecProgram* program() const noexcept { return m_program; }

    /// Checks the definition's inputs that `in` gives as an encode of `in` checks them (their arrays, then each row's
    /// counts, heads, objects, masks and actions) and returns, per input, whether the rows give it. Throws
    /// std::invalid_argument.
    [[nodiscard]] std::vector<u64> check(const EncodeInput& in) const
    {
        if (!m_program)
        {
            if (in.inputs || in.num_inputs)
                invalid("inputs are given, but the schema binds no relation definition with inputs");
            return {};
        }
        std::vector<detail::InputView> views;
        detail::bind_input_views(*m_program, in, views);
        detail::SpecCall call{};
        call.inputs = views.data();
        call.num_inputs = static_cast<u32>(views.size());
        const detail::ContextView view = m_encoder.context().view();
        const bool links = m_program->has_links() || std::any_of(in.inputs, in.inputs + in.num_inputs,
                                                                 [](const InputArrays& a) { return a.linked(); });
        if (links)
        {
            call.custom = m_encoder.context().link_view();
            if (in.actions && m_encoder.schema().reads_after())
            {
                if (!in.actions->succ && in.actions->offsets[in.states.rows] > 0)
                    invalid("the definition reads the states that the actions lead to: the action expansion needs its "
                            "successor states (succ)");
                call.succ = in.actions->succ;
                call.succ_stride = u64{in.actions->words} + in.actions->numeric_words;
            }
        }
        for (u64 g = 0; g < in.states.rows; ++g)
        {
            const detail::InstanceView v =
                detail::instance_view(view, in.task_ids ? static_cast<u32>(in.task_ids[g]) : 0u);
            if (links && detail::refuse_links(call, v, in.actions, g))
                invalid(detail::link_input_fault_text(*m_program, call, v, in.actions, g, in.states.rows));
            for (const detail::InputView& input :
                 links ? std::span<const detail::InputView>() : std::span(std::as_const(views)))
            {
                u64 row = 0;
                u32 column = 0;
                if (detail::input_fault(input, v, g, row, column) != detail::InputFault::Valid)
                    invalid(detail::input_fault_text(*m_program, call, v, g));
            }
        }
        std::vector<u64> given(views.size(), 0);
        for (usize k = 0; k < views.size(); ++k)
        {
            const InputArrays& a = in.inputs[k];
            if (!a.present())
                continue;
            given[k] = 1u | (a.first ? 2u : 0u);
            for (u32 f = 0; a.states && f < std::min<usize>(m_program->inputs[k].fields.size(), 62); ++f)
                given[k] |= u64{a.states[f].derived != nullptr} << (2u + f);
        }
        return given;
    }

    /// Makes room for `slots` slots of rows that give the inputs `given`.
    void resize(u64 slots, const std::vector<u64>& given)
    {
        for (usize k = 0; k < m_stored.size(); ++k)
        {
            Stored& st = m_stored[k];
            st.count.resize(slots, 0);
            st.first.resize(slots, 0);
            st.spans.resize(slots);
            if (given[k] && m_program->inputs[k].kind == InputKind::StateWords)
                st.words.resize(slots * m_words);
        }
    }

    /// Stores the inputs `given` of row g of `in` (checked) into `slot`, which gives up what it held.
    void write(u32 slot, const EncodeInput& in, u64 g, const std::vector<u64>& given)
    {
        for (usize k = 0; k < m_stored.size(); ++k)
        {
            if (!given[k])
                continue;
            const SpecProgram::Input& input = m_program->inputs[k];
            const InputArrays& a = in.inputs[k];
            Stored& st = m_stored[k];
            if (input.kind == InputKind::StateWords)
            {
                copy_words(&st.words[usize{slot} * m_words], m_words, a.words + g * a.stride, a.width);
                continue;
            }
            drop(st, slot);
            const u32 count = static_cast<u32>(a.offsets ? a.offsets[g + 1] - a.offsets[g] : a.count[g]);
            const u32 used = m_program->has_links() ? count : std::min(count, input.keep_last);
            st.count[slot] = static_cast<i32>(count);
            st.first[slot] = a.first ? a.first[g] : 0;
            st.spans[slot] = {st.entries, used};
            st.entries += used;
            if (const u32 arity = input.list_arity(); arity != 0)
            {
                const i32* rows = a.objects + (a.offsets ? static_cast<u64>(a.offsets[g]) : g * a.rows) * arity;
                st.ints[0].insert(st.ints[0].end(), rows, rows + u64{used} * arity);
                continue;
            }
            for (u32 p = count - used; p < count; ++p)
                if (a.offsets)
                    append_row(st, a, 0, static_cast<u64>(a.offsets[g]) + p);
                else
                    append_row(st, a, g, a.head ? (static_cast<u64>(a.head[g]) + p) % a.items : p);
        }
    }

    /// Gives up the rows of `slot`.
    void drop(u32 slot)
    {
        for (Stored& st : m_stored)
            if (slot < st.spans.size())
                drop(st, slot);
    }

    void reset()
    {
        for (Stored& st : m_stored)
        {
            st.words.clear();
            st.count.clear();
            st.first.clear();
            st.spans.clear();
            for (std::vector<i32>& column : st.ints)
                column.clear();
            for (std::vector<u64>& column : st.bits)
                column.clear();
            st.entries = st.garbage = 0;
        }
    }

    /// Rewrites the arena of an input without the entries of freed or replaced slots once they outweigh the live ones.
    void compact_if_sparse()
    {
        for (Stored& st : m_stored)
        {
            if (st.garbage < k_compact_entries || st.garbage * 2 < st.entries)
                continue;
            const auto keep = [&](auto& column, u32 width)
            {
                std::remove_cvref_t<decltype(column)> next;
                next.reserve((st.entries - st.garbage) * width);
                for (const Span& span : st.spans)
                    next.insert(next.end(), column.begin() + static_cast<std::ptrdiff_t>(span.begin * width),
                                column.begin() + static_cast<std::ptrdiff_t>((span.begin + span.count) * width));
                column = std::move(next);
            };
            for (usize c = 0; c < st.ints.size(); ++c)
                keep(st.ints[c], st.int_width[c]);
            for (usize c = 0; c < st.bits.size(); ++c)
                keep(st.bits[c], st.bit_width[c]);
            u64 begin = 0;
            for (Span& span : st.spans)
            {
                span.begin = begin;
                begin += span.count;
            }
            st.entries = begin;
            st.garbage = 0;
        }
    }

    /// The inputs of the rows in the order `order` (null: slots 0 .. n - 1) into `in`, in buffers of this object valid
    /// until the next call that changes the store or assembles. Rows that give no input of the definition (none held)
    /// give each input empty.
    void assemble(const u32* order, u64 n, const std::vector<u64>& given, EncodeInput& in)
    {
        if (!m_program)
            return;
        m_arrays.assign(m_stored.size(), InputArrays{});
        for (usize k = 0; k < m_stored.size(); ++k)
        {
            if (n != 0 && !given[k])
                continue;
            const SpecProgram::Input& input = m_program->inputs[k];
            Stored& st = m_stored[k];
            InputArrays& a = m_arrays[k];
            const auto slot_of = [&](u64 i) { return order ? order[i] : static_cast<u32>(i); };
            if (input.kind == InputKind::StateWords)
            {
                if (order)
                {
                    st.gather_words.resize(n * m_words);
                    for (u64 i = 0; i < n; ++i)
                        std::copy_n(st.words.begin() + static_cast<std::ptrdiff_t>(usize{order[i]} * m_words), m_words,
                                    st.gather_words.begin() + static_cast<std::ptrdiff_t>(i * m_words));
                }
                a.words = data_or_empty(order ? st.gather_words : st.words);
                a.stride = a.width = m_words;
                continue;
            }
            u64 extent = 0;
            st.gather_count.resize(n);
            for (u64 i = 0; i < n; ++i)
            {
                st.gather_count[i] = st.count[slot_of(i)];
                extent = std::max<u64>(extent, static_cast<u64>(st.gather_count[i]));
            }
            // entry j of a row's span goes to position count - used + j of its row: the newest items last
            const auto gather = [&](auto& to, const auto& from, u32 width, auto fill)
            {
                to.assign(n * extent * width, fill);
                for (u64 i = 0; i < n; ++i)
                {
                    const Span span = st.spans[slot_of(i)];
                    const u64 at = i * extent + static_cast<u64>(st.gather_count[i]) - span.count;
                    std::copy_n(from.begin() + static_cast<std::ptrdiff_t>(span.begin * width), u64{span.count} * width,
                                to.begin() + static_cast<std::ptrdiff_t>(at * width));
                }
            };
            st.gather_ints.resize(st.ints.size());
            st.gather_bits.resize(st.bits.size());
            for (usize c = 0; c < st.ints.size(); ++c)
                gather(st.gather_ints[c], st.ints[c], st.int_width[c],
                       c == st.schema_column || c == st.schema_column + 1 ? i32{-1} : i32{0});
            for (usize c = 0; c < st.bits.size(); ++c)
                gather(st.gather_bits[c], st.bits[c], st.bit_width[c], u64{0});
            a.count = data_or_empty(st.gather_count);
            if (n != 0 && (given[k] & 2u) != 0)
            {
                st.gather_first.resize(n);
                for (u64 i = 0; i < n; ++i)
                    st.gather_first[i] = st.first[slot_of(i)];
                a.first = st.gather_first.data();
            }
            if (input.list_arity() != 0)
            {
                a.objects = data_or_empty(st.gather_ints[0]);
                a.rows = extent;
                continue;
            }
            a.items = extent;
            st.gather_fields.assign(input.fields.size(), nullptr);
            for (usize f = 0; f < input.fields.size(); ++f)
                if (st.field_column[f] != k_no_column)
                    st.gather_fields[f] = data_or_empty(st.gather_ints[st.field_column[f]]);
            a.fields = st.gather_fields.empty() ? nullptr : st.gather_fields.data();
            if (st.mask_column != k_no_column)
            {
                const u32 c = st.mask_column;
                a.masks.pos = data_or_empty(st.gather_bits[c]);
                a.masks.neg = data_or_empty(st.gather_bits[c + 1]);
                a.masks.words = m_words;
                a.masks.stride = extent * m_words;
                if (m_derived_words)
                {
                    a.masks.derived_pos = data_or_empty(st.gather_bits[c + 2]);
                    a.masks.derived_neg = data_or_empty(st.gather_bits[c + 3]);
                    a.masks.derived_words = m_derived_words;
                    a.masks.derived_stride = extent * m_derived_words;
                }
            }
            st.gather_states.assign(st.state_column.size(), {});
            for (usize f = 0; f < st.state_column.size(); ++f)
                if (const u32 c = st.state_column[f]; c != k_no_column)
                {
                    StateColumn& column = st.gather_states[f];
                    column.words = data_or_empty(st.gather_bits[c]);
                    column.stride = column.width = m_words;
                    if (m_derived_words && n != 0 && f < 62 && (given[k] >> (2u + f) & 1u) != 0)
                    {
                        column.derived = data_or_empty(st.gather_bits[c + 1]);
                        column.derived_stride = column.derived_width = m_derived_words;
                    }
                    a.states = st.gather_states.data();
                }
            if (st.schema_column != k_no_column)
            {
                a.schema = data_or_empty(st.gather_ints[st.schema_column]);
                a.binding = data_or_empty(st.gather_ints[st.schema_column + 1]);
                a.binding_width = m_label_width;
            }
        }
        in.inputs = m_arrays.data();
        in.num_inputs = static_cast<u32>(m_arrays.size());
    }

private:
    struct Span
    {
        u64 begin = 0;  // the slot's first entry in the arena
        u32 count = 0;
    };

    static constexpr u32 k_no_column = std::numeric_limits<u32>::max();
    /// Entries of garbage in an arena below which it is not compacted.
    static constexpr u64 k_compact_entries = 4096;

    /// The rows of one input. The arena of a plain list of objects has one column, the objects of its rows; that of
    /// other rows the int32 columns (fields, references and objects) and the schema and binding of its tagged bindings,
    /// and the masks pos, neg, derived pos and derived neg of its signed masks and the words and derived words of its
    /// states (the derived ones when the table has derived words).
    struct Stored
    {
        std::vector<u64> words;              // state words: [slots, words]
        std::vector<i32> count;              // [slots] the row's count of rows
        std::vector<i32> first;              // [slots] the serial number of its oldest row
        std::vector<Span> spans;             // [slots] the row's stored rows in the arena
        std::vector<u32> int_width, bit_width;
        std::vector<std::vector<i32>> ints;  // [entries, int_width[c]] per column c
        std::vector<std::vector<u64>> bits;  // [entries, bit_width[c]] per column c
        std::vector<u32> field_column;       // per column of the input, its int32 column (k_no_column: none)
        std::vector<u32> state_column;       // per column of the input, the column of its states, their derived
                                             // words next
        u32 mask_column = k_no_column;       // the first column of the signed masks
        u32 schema_column = k_no_column;     // the schema column of the tagged bindings, their binding the next one
        u64 entries = 0;                     // the arena's entries
        u64 garbage = 0;                     // the entries no slot owns
        // the buffers of a flush
        std::vector<u64> gather_words;
        std::vector<i32> gather_count, gather_first;
        std::vector<StateColumn> gather_states;
        std::vector<std::vector<i32>> gather_ints;
        std::vector<std::vector<u64>> gather_bits;
        std::vector<const i32*> gather_fields;
    };

    /// The columns of the arena of rows that are no plain list of objects.
    void layout_columns(Stored& st, const SpecProgram::Input& input) const
    {
        st.field_column.assign(input.fields.size(), k_no_column);
        st.state_column.assign(input.fields.size(), k_no_column);
        const auto bits = [&](std::initializer_list<u32> widths)
        {
            const u32 at = static_cast<u32>(st.bit_width.size());
            st.bit_width.insert(st.bit_width.end(), widths);
            return at;
        };
        for (usize f = 0; f < input.fields.size(); ++f)
            switch (input.fields[f].type)
            {
            case FieldType::I32:
            case FieldType::Ref:
            case FieldType::Objects:
                st.field_column[f] = static_cast<u32>(st.int_width.size());
                st.int_width.push_back(std::max(input.fields[f].arity, 1u));
                break;
            case FieldType::SignedMasks:
                st.mask_column = bits({m_words, m_words});
                if (m_derived_words)
                    bits({m_derived_words, m_derived_words});
                break;
            case FieldType::States:
                st.state_column[f] = bits({m_words});
                if (m_derived_words)
                    bits({m_derived_words});
                break;
            case FieldType::TaggedBinding:
                st.schema_column = static_cast<u32>(st.int_width.size());
                st.int_width.insert(st.int_width.end(), {1u, m_label_width});
                break;
            }
    }

    void drop(Stored& st, u32 slot)
    {
        st.garbage += st.spans[slot].count;
        st.spans[slot] = {};
        st.count[slot] = 0;
    }

    /// Appends the row in physical slot `item` of graph g of `a` (of ragged rows graph 0 has all) to the arena of `st`.
    void append_row(Stored& st, const InputArrays& a, u64 g, u64 item)
    {
        const u64 at = g * a.items + item;
        for (usize f = 0; f < st.field_column.size(); ++f)
            if (const u32 c = st.field_column[f]; c != k_no_column)
            {
                const i32* row = a.fields[f] + at * st.int_width[c];
                st.ints[c].insert(st.ints[c].end(), row, row + st.int_width[c]);
            }
        if (st.schema_column != k_no_column)
        {
            st.ints[st.schema_column].push_back(a.schema[at]);
            std::vector<i32>& binding = st.ints[st.schema_column + 1];
            const usize begin = binding.size();
            binding.resize(begin + m_label_width, -1);
            // past the label width (every schema's arity) a valid binding holds -1 only
            std::copy_n(a.binding + at * a.binding_width, std::min(a.binding_width, m_label_width),
                        binding.begin() + static_cast<std::ptrdiff_t>(begin));
        }
        if (st.bits.empty())
            return;
        const LayerInput& m = a.masks;
        const auto append = [&](std::vector<u64>& column, u32 width, const u64* from, u64 stride, u32 from_width)
        {
            const usize begin = column.size();
            column.resize(begin + width);
            copy_words(column.data() + begin, width, from ? from + g * stride + item * from_width : nullptr,
                       from ? from_width : 0u);
        };
        if (const u32 c = st.mask_column; c != k_no_column)
        {
            append(st.bits[c], m_words, m.pos, m.stride, m.words);
            append(st.bits[c + 1], m_words, m.neg, m.stride, m.words);
            if (m_derived_words)
            {
                append(st.bits[c + 2], m_derived_words, m.derived_pos, m.derived_stride, m.derived_words);
                append(st.bits[c + 3], m_derived_words, m.derived_neg, m.derived_stride, m.derived_words);
            }
        }
        for (usize f = 0; f < st.state_column.size(); ++f)
            if (const u32 c = st.state_column[f]; c != k_no_column)
            {
                const StateColumn& s = a.states[f];
                const auto state = [&](std::vector<u64>& column, u32 width, const u64* from, u64 stride, u32 from_width)
                {
                    const usize begin = column.size();
                    column.resize(begin + width);
                    copy_words(column.data() + begin, width, from ? from + at * stride : nullptr,
                               from ? from_width : 0u);
                };
                state(st.bits[c], m_words, s.words, s.stride, s.width);
                if (m_derived_words)
                    state(st.bits[c + 1], m_derived_words, s.derived, s.derived_stride, s.derived_width);
            }
    }

    const FlatEncoder& m_encoder;
    const SpecProgram* m_program;  // the definition of a custom schema, else null
    u32 m_words, m_derived_words, m_label_width;
    std::vector<Stored> m_stored;      // per input of the definition
    std::vector<InputArrays> m_arrays;  // the inputs of a flush
};

/// The rows of a stream and their per-row inputs, in fixed-width columns indexed by slot, in the layout of EncodeInput.
/// A slot holds one row; the rows of an append-only stream occupy the slots 0 .. n - 1, a mutable stream also frees
/// slots and reuses them. Not synchronized.
class RowStore
{
public:
    explicit RowStore(const FlatEncoder& encoder)
        : m_encoder(encoder), m_words(encoder.table().words()), m_numeric_words(encoder.table().numeric_words()),
          m_row_words(m_words + m_numeric_words), m_derived_words(encoder.context().max_derived_words()),
          m_mask_derived_words(encoder.table().derived_words()), m_label_width(encoder.table().label_width()),
          m_previous(encoder.schema().reads_previous()), m_after(encoder.schema().reads_after()),
          m_subgoals(encoder.schema().has_subgoals()),
          m_history(encoder.schema().has_history()),
          m_history_actions(encoder.schema().has_history() && encoder.schema().options().history_actions),
          m_levels(encoder.schema().options().max_goal_level),
          m_constant_width(detail::k_constant_objects + encoder.context().view().max_arity),
          m_history_max_steps(encoder.schema().options().history_max_steps.value_or(0)),
          m_custom(encoder, m_words, m_mask_derived_words, m_label_width)
    {
    }

    [[nodiscard]] u64 live() const noexcept { return m_live; }
    [[nodiscard]] u64 slots() const noexcept { return m_slots; }
    [[nodiscard]] const Inputs& inputs() const noexcept { return m_inputs; }
    [[nodiscard]] const SpecProgram* program() const noexcept { return m_custom.program(); }

    /// Checks `in` as rows to store and returns the inputs it gives. Throws std::invalid_argument.
    [[nodiscard]] Inputs check(const EncodeInput& in) const
    {
        const rl::TaskTable& table = m_encoder.table();
        const EncodingSchema& schema = m_encoder.schema();
        const u64 n = in.states.rows;
        if (in.states.numeric_words != m_numeric_words)
            invalid("the state rows have " + std::to_string(in.states.numeric_words) + " numeric words, the table's rows have " +
                    std::to_string(m_numeric_words));
        if (n && !in.states.data)
            invalid("the state buffer is null");
        if (in.states.stride && in.states.stride < u64{in.states.words} + in.states.numeric_words)
            invalid("the state row stride is smaller than its width");
        if (!m_previous && (in.previous.data || in.previous_derived))
            invalid("previous states are given, but no part of the goals in the schema compares with them");
        if (m_previous && n)
            check_previous(in);
        table.check_task_ids(in.task_ids, n);
        m_encoder.check_layer_inputs(in);
        Inputs given;
        if (in.derived && m_derived_words)
        {
            if (in.derived_stride < m_derived_words)
                invalid("the derived row stride is smaller than the derived words of an instance");
            given.derived = true;
        }
        if (in.previous_derived && m_derived_words)
        {
            if (in.previous_derived_stride < m_derived_words)
                invalid("the derived row stride of the previous states is smaller than the derived words of an "
                        "instance");
            given.previous_derived = true;
        }
        if (in.goal_pos && !schema.has_goal_complete())
            invalid("goals are given, but the schema has no goal relations");
        if ((in.goal_pos == nullptr) != (in.goal_neg == nullptr))
            invalid("the goal needs both goal_pos and goal_neg");
        if ((in.goal_derived_pos == nullptr) != (in.goal_derived_neg == nullptr))
            invalid("the derived goal needs both goal_derived_pos and goal_derived_neg");
        if (in.goal_derived_pos && !in.goal_pos)
            invalid("the derived goal masks need the goal masks over the fluent slots");
        given.goals = in.goal_pos != nullptr;
        given.derived_goals = given.goals && in.goal_derived_pos != nullptr && m_mask_derived_words != 0;
        if (const rl::Expansion* x = in.actions)
        {
            if (!schema.reads_actions())
                invalid("actions are given, but the schema has no action relations");
            if (!x->offsets || !x->schema || !x->binding)
                invalid("the action expansion needs its offsets, schema and binding arrays");
            if (x->overflow())
                invalid("the action expansion overflowed: it has " + std::to_string(x->total) +
                        " rows for a capacity of " + std::to_string(x->capacity) + " and rows of " +
                        std::to_string(x->words) + " words (" + std::to_string(x->words_needed) + " needed)");
            if (x->label_width < m_label_width)
                invalid("the action expansion's label width " + std::to_string(x->label_width) +
                        " is below the table's largest action arity " + std::to_string(m_label_width));
            given.actions = true;
            given.action_derived = m_after && x->derived && m_mask_derived_words != 0;
            if (m_after && x->derived && x->derived_words < m_mask_derived_words)
                invalid("the derived words of the states after the actions are fewer than those of an instance");
        }
        std::vector<u64> mapped_state;
        for (u64 g = 0; g < n; ++g)
        {
            const u32 instance_id = in.task_ids ? static_cast<u32>(in.task_ids[g]) : 0;
            const rl::TaskTable::Instance& instance = table.instance(instance_id);
            const SlotMapView map = in.slot_maps ? in.slot_maps[g] : SlotMapView{in.slot_map, in.slot_map_size};
            if (map.data)
            {
                mapped_state.resize(instance.words);
                map_fluent_words(map, {in.states.row(g), in.states.words}, mapped_state,
                                 instance.task->atoms().fluent_slots());
                if (m_previous)
                    map_fluent_words(map, {in.previous.row(g), in.previous.words}, mapped_state,
                                     instance.task->atoms().fluent_slots());
            }
            if (!map.data && in.states.words < instance.words)
                invalid("state " + std::to_string(g) + " has " + std::to_string(in.states.words) +
                        " words, its instance needs " + std::to_string(instance.words));
            if (!map.data && !zero_tail(in.states.row(g), in.states.words, m_words))
                invalid("state " + std::to_string(g) + " sets an atom bit its instance does not have");
            if (m_previous && !map.data && !zero_tail(in.previous.row(g), in.previous.words, m_words))
                invalid("the previous state of row " + std::to_string(g) +
                        " sets an atom bit its instance does not have");
            if (in.goal_pos)
            {
                if (in.goal_words < instance.words)
                    invalid("the goal of state " + std::to_string(g) + " has " + std::to_string(in.goal_words) +
                            " words, its instance needs " + std::to_string(instance.words));
                const u64 at = g * in.goal_stride;
                if (!zero_tail(in.goal_pos + at, in.goal_words, m_words) || !zero_tail(in.goal_neg + at, in.goal_words, m_words))
                    invalid("the goal of state " + std::to_string(g) + " sets an atom bit its instance does not have");
            }
            if (in.goal_derived_pos)
            {
                if (in.goal_derived_words < instance.derived_words)
                    invalid("the derived goal of state " + std::to_string(g) + " has " +
                            std::to_string(in.goal_derived_words) + " words, its instance needs " +
                            std::to_string(instance.derived_words));
                const u64 at = g * in.goal_derived_stride;
                if (!zero_tail(in.goal_derived_pos + at, in.goal_derived_words, m_mask_derived_words) ||
                    !zero_tail(in.goal_derived_neg + at, in.goal_derived_words, m_mask_derived_words))
                    invalid("the derived goal of state " + std::to_string(g) + " sets an atom bit its instance does not have");
                if (const std::string literal = omitted_literal(m_encoder.context(), instance_id,
                                                                in.goal_derived_pos + at, in.goal_derived_neg + at);
                    in.goal_pos && !literal.empty())
                    invalid("the goal of state " + std::to_string(g) + " lists the literal " + literal + ", which " +
                            k_omitted_literal_reason);
            }
            if (const LayerInput& l = in.subgoals; l.layers != 0)
            {
                if (l.words < instance.words || (l.derived_pos && l.derived_words < instance.derived_words))
                    invalid("the subgoal layers of state " + std::to_string(g) +
                            " are narrower than its instance needs (" + std::to_string(instance.words) + " words, " +
                            std::to_string(instance.derived_words) + " derived words)");
                if (!zero_layer_tails(l, g, l.layers))
                    invalid("the subgoal layers of state " + std::to_string(g) +
                            " set an atom bit its instance does not have");
                check_omitted(l, g, instance_id, 0, std::min(l.layers, m_levels), "subgoal layer");
            }
            if (const LayerInput& l = in.history.masks; l.layers != 0 || in.history.count)
            {
                const i64 steps = in.history.count ? in.history.count[g] : static_cast<i64>(l.layers);
                if (steps < 0 || steps > static_cast<i64>(l.layers))
                    invalid("the history count of state " + std::to_string(g) + " is " + std::to_string(steps) +
                            ", outside [0, " + std::to_string(l.layers) + "]");
                // steps of actions only have no masks
                if (steps != 0 && l.pos &&
                    (l.words < instance.words || (l.derived_pos && l.derived_words < instance.derived_words)))
                    invalid("the history steps of state " + std::to_string(g) +
                            " are narrower than its instance needs (" + std::to_string(instance.words) + " words, " +
                            std::to_string(instance.derived_words) + " derived words)");
                if (l.pos && !zero_layer_tails(l, g, static_cast<u32>(steps)))
                    invalid("the history steps of state " + std::to_string(g) +
                            " set an atom bit its instance does not have");
                // the encoded steps: the newest history_max_steps of the valid ones
                const u32 used = static_cast<u32>(std::min<i64>(steps, m_history_max_steps ? m_history_max_steps : steps));
                check_omitted(l, g, instance_id, static_cast<u32>(steps) - used, static_cast<u32>(steps), "history step");
                if (in.history.action_schema)
                {
                    const detail::LayerSource source{{}, in.history, m_history_max_steps, {}};
                    const detail::ContextView view = m_encoder.context().view();
                    if (!detail::history_actions_valid(detail::instance_view(view, instance_id), source, g))
                        invalid(detail::history_action_fault(view, source, instance_id, g,
                                                             "the history of state " + std::to_string(g)));
                }
            }
            if (in.goal_pos && in.goal_constants.rows)
                check_constants(in.goal_constants, g, instance_id, 1, "the goal of state " + std::to_string(g));
            if (in.subgoals.layers != 0 && in.subgoal_constants.rows)
                check_constants(in.subgoal_constants, g, instance_id, std::min(in.subgoals.layers, m_levels),
                                "the subgoal layers of state " + std::to_string(g));
            if (const rl::Expansion* x = in.actions)
            {
                const i32 first = x->offsets[g], last = x->offsets[g + 1];
                if (first < 0 || first > last || static_cast<u64>(last) > x->capacity)
                    invalid("the action rows of state " + std::to_string(g) + " are not a slice of the expansion");
                if (x->parent)
                    for (i32 r = first; r < last; ++r)
                        if (static_cast<u64>(x->parent[r]) != g)
                            invalid("expansion row " + std::to_string(r) + " belongs to state " +
                                    std::to_string(x->parent[r]) + ", not to state " + std::to_string(g));
            }
        }
        given.custom = m_custom.check(in);
        return given;
    }

    /// Throws std::invalid_argument unless the rows `in` give their previous states, as wide as the states.
    void check_previous(const EncodeInput& in) const
    {
        const rl::StateBatchView& previous = in.previous;
        if (!previous.data && m_row_words)
            invalid("this schema compares with a previous state, which the rows do not give: at the first state of an "
                    "episode it is the state itself");
        if (previous.rows != in.states.rows || previous.words != in.states.words ||
            previous.numeric_words != in.states.numeric_words)
            invalid("the previous states are " + std::to_string(previous.rows) + " rows of " +
                    std::to_string(previous.words + previous.numeric_words) + " words, the states " +
                    std::to_string(in.states.rows) + " rows of " +
                    std::to_string(in.states.words + in.states.numeric_words));
        if (previous.stride && previous.stride < u64{previous.words} + previous.numeric_words)
            invalid("the row stride of the previous states is smaller than their width");
    }

    /// Throws std::invalid_argument unless the constant literals of row g of `c` can be encoded for the row's instance
    /// with `layers` layers, and fit the stream's rows (no object column past the widest predicate set).
    void check_constants(const ConstantInput& c, u64 g, u32 instance, u32 layers, const std::string& what) const
    {
        const detail::ConstantRows rows = detail::constant_rows(c, g);
        for (u32 k = 0; k < rows.count; ++k)
            for (u32 j = m_constant_width; j < rows.width; ++j)
                if (rows.row(k)[j] != -1)
                    invalid(what + ": constant literal " + std::to_string(k) + " has more objects than any predicate");
        if (const std::string why = constant_fault_text(m_encoder.context(), instance, rows, layers);
            !why.empty())
            invalid(what + ": " + why);
    }

    /// Whether the first `layers` layers of row g of `l` are zero beyond the words (derived words) of the table.
    /// Refuses a literal over a predicate that the encoding leaves out in the derived masks of layers [first, end)
    /// of row g of `l` (literals.hpp omitted_literal), naming the layer `name` + its index.
    void check_omitted(const LayerInput& l, u64 g, u32 instance, u32 first, u32 end, const std::string& name) const
    {
        for (u32 k = first; k < end && l.derived_pos; ++k)
        {
            const u64 at = g * l.derived_stride + u64{k} * l.derived_words;
            if (const std::string literal =
                    omitted_literal(m_encoder.context(), instance, l.derived_pos + at, l.derived_neg + at);
                !literal.empty())
                invalid(name + " " + std::to_string(k) + " of state " + std::to_string(g) + " lists the literal " +
                        literal + ", which " + k_omitted_literal_reason);
        }
    }

    [[nodiscard]] bool zero_layer_tails(const LayerInput& l, u64 g, u32 layers) const noexcept
    {
        for (u32 k = 0; k < layers; ++k)
        {
            const u64 at = g * l.stride + u64{k} * l.words;
            if (!zero_tail(l.pos + at, l.words, m_words) || !zero_tail(l.neg + at, l.words, m_words))
                return false;
            if (l.derived_pos)
            {
                const u64 derived_at = g * l.derived_stride + u64{k} * l.derived_words;
                if (!zero_tail(l.derived_pos + derived_at, l.derived_words, m_mask_derived_words) ||
                    !zero_tail(l.derived_neg + derived_at, l.derived_words, m_mask_derived_words))
                    return false;
            }
        }
        return true;
    }

    /// Throws std::invalid_argument unless rows that give `given` can join the rows held.
    void check_inputs(const Inputs& given) const
    {
        if (m_live != 0 && !(given == m_inputs))
            invalid("the stream holds rows with " + describe(m_inputs, program()) + ", these rows have " +
                    describe(given, program()));
    }

    /// Makes room for `rows` more rows of `given` (checked) and `action_rows` more action rows, so that storing them
    /// does not grow the columns row by row.
    void reserve(const Inputs& given, u64 rows, u64 action_rows)
    {
        adopt(given);
        const u64 slots = m_slots + rows;
        grow(m_states, slots * m_row_words);
        grow(m_task_ids, slots);
        grow(m_spans, slots);
        if (m_previous)
            grow(m_previous_states, slots * m_row_words);
        if (m_inputs.derived)
            grow(m_derived, slots * m_derived_words);
        if (m_inputs.previous_derived)
            grow(m_previous_derived, slots * m_derived_words);
        if (m_inputs.goals)
        {
            grow(m_goal_pos, slots * m_words);
            grow(m_goal_neg, slots * m_words);
        }
        if (m_inputs.derived_goals)
        {
            grow(m_goal_derived_pos, slots * m_mask_derived_words);
            grow(m_goal_derived_neg, slots * m_mask_derived_words);
        }
        if (m_inputs.actions)
        {
            grow(m_schema, m_schema.size() + action_rows);
            grow(m_index, m_index.size() + action_rows);
            grow(m_binding, (m_schema.size() + action_rows) * m_label_width);
        }
    }

    /// A free slot, for rows of `given` (checked); the first row after the stream was empty sets its inputs.
    u32 allocate(const Inputs& given)
    {
        adopt(given);
        u32 slot;
        if (!m_free.empty())
        {
            slot = m_free.back();
            m_free.pop_back();
        }
        else
        {
            if (m_slots >= std::numeric_limits<u32>::max())
                throw std::length_error("mymyr: encoding: the stream holds too many rows");
            slot = static_cast<u32>(m_slots++);
            m_states.resize(m_slots * m_row_words);
            m_task_ids.resize(m_slots);
            m_spans.resize(m_slots);
            m_goal_constants.resize(m_slots);
            m_sub_constants.resize(m_slots);
            if (m_subgoals)
            {
                m_has_layers.resize(m_slots, 0);
                m_sub_pos.resize(m_slots * m_levels * m_words);
                m_sub_neg.resize(m_slots * m_levels * m_words);
                m_sub_derived_pos.resize(m_slots * m_levels * m_mask_derived_words);
                m_sub_derived_neg.resize(m_slots * m_levels * m_mask_derived_words);
            }
            if (m_history)
                m_history_spans.resize(m_slots);
            m_custom.resize(m_slots, m_inputs.custom);
            if (m_previous)
                m_previous_states.resize(m_slots * m_row_words);
            if (m_inputs.derived)
                m_derived.resize(m_slots * m_derived_words);
            if (m_inputs.previous_derived)
                m_previous_derived.resize(m_slots * m_derived_words);
            if (m_inputs.goals)
            {
                m_goal_pos.resize(m_slots * m_words);
                m_goal_neg.resize(m_slots * m_words);
            }
            if (m_inputs.derived_goals)
            {
                m_goal_derived_pos.resize(m_slots * m_mask_derived_words);
                m_goal_derived_neg.resize(m_slots * m_mask_derived_words);
            }
        }
        ++m_live;
        return slot;
    }

    /// Writes row g of `in` (checked) into `slot`; a slot that held a row gives up its action rows.
    void write(u32 slot, const EncodeInput& in, u64 g)
    {
        write_state(&m_states[usize{slot} * m_row_words], in, in.states, g);
        if (m_previous)
            write_state(&m_previous_states[usize{slot} * m_row_words], in, in.previous, g);
        m_task_ids[slot] = in.task_ids ? in.task_ids[g] : 0;
        if (m_inputs.derived)
            copy_words(&m_derived[usize{slot} * m_derived_words], m_derived_words, in.derived + g * in.derived_stride,
                       m_derived_words);
        if (m_inputs.previous_derived)
            copy_words(&m_previous_derived[usize{slot} * m_derived_words], m_derived_words,
                       in.previous_derived + g * in.previous_derived_stride, m_derived_words);
        if (m_inputs.goals)
        {
            const u64 at = g * in.goal_stride;
            copy_words(&m_goal_pos[usize{slot} * m_words], m_words, in.goal_pos + at, in.goal_words);
            copy_words(&m_goal_neg[usize{slot} * m_words], m_words, in.goal_neg + at, in.goal_words);
        }
        store_constants(m_goal_constants[slot], m_inputs.goals ? in.goal_constants : ConstantInput{}, g);
        if (m_inputs.derived_goals)
        {
            const u64 at = g * in.goal_derived_stride;
            copy_words(&m_goal_derived_pos[usize{slot} * m_mask_derived_words], m_mask_derived_words,
                       in.goal_derived_pos + at, in.goal_derived_words);
            copy_words(&m_goal_derived_neg[usize{slot} * m_mask_derived_words], m_mask_derived_words,
                       in.goal_derived_neg + at, in.goal_derived_words);
        }
        if (m_subgoals)
            write_subgoals(slot, in, g);
        if (m_history)
            write_history(slot, in, g);
        m_custom.write(slot, in, g, m_inputs.custom);
        if (m_inputs.actions)
        {
            const rl::Expansion& x = *in.actions;
            drop_actions(slot);
            const u64 first = static_cast<u64>(x.offsets[g]);
            const u32 count = static_cast<u32>(x.offsets[g + 1] - x.offsets[g]);
            const u64 begin = m_schema.size();
            m_spans[slot] = {begin, count};
            m_schema.insert(m_schema.end(), x.schema + first, x.schema + first + count);
            if (x.index)
                m_index.insert(m_index.end(), x.index + first, x.index + first + count);
            else
                for (u32 r = 0; r < count; ++r)
                    m_index.push_back(static_cast<i32>(r));
            if (m_after)
            {
                const u64 stride = u64{x.words} + x.numeric_words;
                m_succ.resize((begin + count) * m_row_words);
                for (u32 r = 0; r < count; ++r)
                {
                    const u64* state = x.succ + (first + r) * stride;
                    u64* row = m_succ.data() + (begin + r) * m_row_words;
                    copy_words(row, m_words, state, x.words);
                    std::copy_n(state + x.words, m_numeric_words, row + m_words);
                }
            }
            if (m_inputs.action_derived)
            {
                m_succ_derived.resize((begin + count) * m_mask_derived_words);
                for (u32 r = 0; r < count; ++r)
                    copy_words(m_succ_derived.data() + (begin + r) * m_mask_derived_words, m_mask_derived_words,
                               x.derived + (first + r) * x.derived_words, m_mask_derived_words);
            }
            m_binding.resize((begin + count) * m_label_width);
            for (u32 r = 0; r < count && m_label_width; ++r)
                std::memcpy(&m_binding[(begin + r) * m_label_width], x.binding + (first + r) * x.label_width,
                            usize{m_label_width} * sizeof(i32));
        }
    }

    /// Frees `slot`; once no row is held the stream is empty again.
    void release(u32 slot)
    {
        drop_actions(slot);
        drop_history(slot);
        m_custom.drop(slot);
        mark_layers(slot, false);
        m_goal_constants[slot].clear();
        m_sub_constants[slot].clear();
        m_free.push_back(slot);
        if (--m_live == 0)
            reset();
    }

    /// Drops every row and its storage's contents (the memory is kept for the next rows).
    void reset()
    {
        m_live = m_slots = 0;
        m_inputs = {};
        m_states.clear();
        m_task_ids.clear();
        m_derived.clear();
        m_previous_states.clear();
        m_previous_derived.clear();
        m_goal_pos.clear();
        m_goal_neg.clear();
        m_goal_derived_pos.clear();
        m_goal_derived_neg.clear();
        m_goal_constants.clear();
        m_sub_constants.clear();
        m_spans.clear();
        m_schema.clear();
        m_index.clear();
        m_binding.clear();
        m_sub_pos.clear();
        m_sub_neg.clear();
        m_sub_derived_pos.clear();
        m_sub_derived_neg.clear();
        m_has_layers.clear();
        m_layered_rows = 0;
        m_history_spans.clear();
        m_history_pos.clear();
        m_history_neg.clear();
        m_history_derived_pos.clear();
        m_history_derived_neg.clear();
        m_history_dt.clear();
        m_history_action.clear();
        m_history_binding.clear();
        m_custom.reset();
        m_free.clear();
        m_garbage = 0;
        m_history_garbage = 0;
    }

    /// The input of the rows in the order `order` (null: slots 0 .. n - 1, which must be all slots, none free). It
    /// points into the store, or into the gather buffers when the order is not the storage order; both are valid until
    /// the next call that changes the store or assembles.
    [[nodiscard]] EncodeInput assemble(const u32* order, u64 n)
    {
        EncodeInput in;
        in.states = {nullptr, n, m_words, m_row_words, m_numeric_words};
        m_custom.assemble(order, n, m_inputs.custom, in);
        if (n == 0)
            return in;
        const bool direct = order == nullptr;
        const auto gather = [&](auto& to, const auto& from, u32 width, auto*& pointer)
        {
            if (direct)
            {
                pointer = from.data();
                return;
            }
            to.resize(n * width);
            for (u64 i = 0; i < n; ++i)
                if (width)
                    std::memcpy(&to[i * width], &from[usize{order[i]} * width], usize{width} * sizeof(from[0]));
            pointer = to.data();
        };
        const u64* states = nullptr;
        gather(m_gather_states, m_states, m_row_words, states);
        in.states.data = states;
        const i32* ids = nullptr;
        gather(m_gather_ids, m_task_ids, 1, ids);
        in.task_ids = ids;
        if (m_inputs.derived)
        {
            gather(m_gather_derived, m_derived, m_derived_words, in.derived);
            in.derived_stride = m_derived_words;
        }
        if (m_previous)
        {
            const u64* previous = nullptr;
            gather(m_gather_previous, m_previous_states, m_row_words, previous);
            in.previous = {previous, n, m_words, m_row_words, m_numeric_words};
        }
        if (m_inputs.previous_derived)
        {
            gather(m_gather_previous_derived, m_previous_derived, m_derived_words, in.previous_derived);
            in.previous_derived_stride = m_derived_words;
        }
        if (m_inputs.goals)
        {
            gather(m_gather_goal_pos, m_goal_pos, m_words, in.goal_pos);
            gather(m_gather_goal_neg, m_goal_neg, m_words, in.goal_neg);
            in.goal_stride = in.goal_words = m_words;
        }
        if (m_inputs.derived_goals)
        {
            gather(m_gather_goal_derived_pos, m_goal_derived_pos, m_mask_derived_words, in.goal_derived_pos);
            gather(m_gather_goal_derived_neg, m_goal_derived_neg, m_mask_derived_words, in.goal_derived_neg);
            in.goal_derived_stride = in.goal_derived_words = m_mask_derived_words;
        }
        if (m_inputs.goals)
            in.goal_constants = gather_constants(m_gather_goal_constants, m_goal_constants, order, n);
        if (m_subgoals && m_layered_rows != 0)  // rows without layers need no layer input
        {
            gather(m_gather_sub_pos, m_sub_pos, m_levels * m_words, in.subgoals.pos);
            gather(m_gather_sub_neg, m_sub_neg, m_levels * m_words, in.subgoals.neg);
            in.subgoals.stride = u64{m_levels} * m_words;
            in.subgoals.layers = m_levels;
            in.subgoals.words = m_words;
            if (m_mask_derived_words)
            {
                const u32 per_row = m_levels * m_mask_derived_words;
                gather(m_gather_sub_derived_pos, m_sub_derived_pos, per_row, in.subgoals.derived_pos);
                gather(m_gather_sub_derived_neg, m_sub_derived_neg, per_row, in.subgoals.derived_neg);
                in.subgoals.derived_stride = u64{m_levels} * m_mask_derived_words;
                in.subgoals.derived_words = m_mask_derived_words;
            }
            in.subgoal_constants = gather_constants(m_gather_sub_constants, m_sub_constants, order, n);
        }
        if (m_history)
            assemble_history(order, n, in);
        if (m_inputs.actions)
            assemble_actions(order, n, in);
        return in;
    }

    /// Rewrites the arenas without the rows (steps) of freed or replaced slots once they outweigh the live ones.
    void compact_if_sparse()
    {
        compact_history_if_sparse();
        m_custom.compact_if_sparse();
        if (!m_inputs.actions || m_garbage < k_compact_rows || m_garbage * 2 < m_schema.size())
            return;
        std::vector<i32> schema, index, binding;
        std::vector<u64> succ, succ_derived;
        const auto keep = [](std::vector<u64>& to, const std::vector<u64>& from, const Span& span, u64 width)
        {
            to.insert(to.end(), from.begin() + static_cast<std::ptrdiff_t>(span.begin * width),
                      from.begin() + static_cast<std::ptrdiff_t>((span.begin + span.count) * width));
        };
        schema.reserve(m_schema.size() - m_garbage);
        index.reserve(m_schema.size() - m_garbage);
        binding.reserve((m_schema.size() - m_garbage) * m_label_width);
        for (Span& span : m_spans)
        {
            const u64 begin = schema.size();
            if (m_after)
                keep(succ, m_succ, span, m_row_words);
            if (m_inputs.action_derived)
                keep(succ_derived, m_succ_derived, span, m_mask_derived_words);
            schema.insert(schema.end(), m_schema.begin() + static_cast<std::ptrdiff_t>(span.begin),
                          m_schema.begin() + static_cast<std::ptrdiff_t>(span.begin + span.count));
            index.insert(index.end(), m_index.begin() + static_cast<std::ptrdiff_t>(span.begin),
                         m_index.begin() + static_cast<std::ptrdiff_t>(span.begin + span.count));
            binding.insert(binding.end(), m_binding.begin() + static_cast<std::ptrdiff_t>(span.begin * m_label_width),
                           m_binding.begin() + static_cast<std::ptrdiff_t>((span.begin + span.count) * m_label_width));
            span.begin = begin;
        }
        m_schema = std::move(schema);
        m_index = std::move(index);
        m_binding = std::move(binding);
        m_succ = std::move(succ);
        m_succ_derived = std::move(succ_derived);
        m_garbage = 0;
    }

private:
    /// The row g of `states` (the states or the previous states of `in`) in the atom slots of its instance into `row`.
    void write_state(u64* row, const EncodeInput& in, const rl::StateBatchView& states, u64 g) const
    {
        const SlotMapView map = in.slot_maps ? in.slot_maps[g] : SlotMapView{in.slot_map, in.slot_map_size};
        if (map.data)
        {
            const u32 instance = in.task_ids ? static_cast<u32>(in.task_ids[g]) : 0;
            map_fluent_words(map, {states.row(g), states.words}, {row, m_words},
                             m_encoder.table().task(instance)->atoms().fluent_slots());
        }
        else
            copy_words(row, m_words, states.row(g), states.words);
        if (m_numeric_words)
            std::memcpy(row + m_words, states.row(g) + states.words, usize{m_numeric_words} * sizeof(u64));
    }

    /// Records whether `slot` holds subgoal layers, and counts the rows that do.
    void mark_layers(u32 slot, bool has)
    {
        if (!m_subgoals || m_has_layers[slot] == static_cast<u8>(has))
            return;
        m_has_layers[slot] = static_cast<u8>(has);
        if (has)
            ++m_layered_rows;
        else
            --m_layered_rows;
    }

    /// Stores the constant literals of row g of `c` (none if `c` has none) as rows of the stream's width.
    void store_constants(std::vector<i32>& to, const ConstantInput& c, u64 g) const
    {
        to.clear();
        if (!c.rows)
            return;
        const detail::ConstantRows rows = detail::constant_rows(c, g);
        to.assign(u64{rows.count} * m_constant_width, -1);
        for (u32 k = 0; k < rows.count; ++k)
            std::copy_n(rows.row(k), std::min(rows.width, m_constant_width), to.data() + u64{k} * m_constant_width);
    }

    /// The constant literals of the rows in the order `order` (null: slots 0 .. n - 1) as one input, in `to`, as wide
    /// as the most literals of a row; no input if no row has any.
    [[nodiscard]] ConstantInput gather_constants(std::vector<i32>& to, const std::vector<std::vector<i32>>& from,
                                                 const u32* order, u64 n) const
    {
        u64 capacity = 0;
        for (u64 i = 0; i < n; ++i)
            capacity = std::max<u64>(capacity, from[order ? order[i] : i].size() / m_constant_width);
        if (capacity == 0)
            return {};
        const u64 stride = capacity * m_constant_width;
        to.assign(n * stride, -1);
        for (u64 i = 0; i < n; ++i)
        {
            const std::vector<i32>& rows = from[order ? order[i] : i];
            std::ranges::copy(rows, to.begin() + static_cast<std::ptrdiff_t>(i * stride));
        }
        return {to.data(), stride, static_cast<u32>(capacity), m_constant_width};
    }

    /// Stores the subgoal layers of row g of `in` into `slot`: its layers, then zero layers up to the schema's levels.
    void write_subgoals(u32 slot, const EncodeInput& in, u64 g)
    {
        const LayerInput& l = in.subgoals;
        const u32 given = std::min(l.layers, m_levels);
        mark_layers(slot, given != 0);
        store_constants(m_sub_constants[slot], given != 0 ? in.subgoal_constants : ConstantInput{}, g);
        const auto store = [&](std::vector<u64>& to, const u64* from, u32 width, u32 from_width, u64 at)
        {
            u64* dst = to.data() + usize{slot} * m_levels * width;
            for (u32 k = 0; k < m_levels; ++k)
                if (k < given && from)
                    copy_words(dst + usize{k} * width, width, from + at + u64{k} * from_width, from_width);
                else
                    std::fill_n(dst + usize{k} * width, width, u64{0});
        };
        store(m_sub_pos, l.pos, m_words, l.words, g * l.stride);
        store(m_sub_neg, l.neg, m_words, l.words, g * l.stride);
        if (m_mask_derived_words)
        {
            store(m_sub_derived_pos, l.derived_pos, m_mask_derived_words, l.derived_words, g * l.derived_stride);
            store(m_sub_derived_neg, l.derived_neg, m_mask_derived_words, l.derived_words, g * l.derived_stride);
        }
    }

    /// Stores the valid history steps of row g of `in` into the history arena as the slot's span: their masks (zero
    /// for steps of actions only), their dt and, with history actions, their actions (-1 where a step has none).
    void write_history(u32 slot, const EncodeInput& in, u64 g)
    {
        drop_history(slot);
        const LayerInput& l = in.history.masks;
        if (l.layers == 0)
            return;
        const u32 steps = in.history.count ? static_cast<u32>(in.history.count[g]) : l.layers;
        if (steps == 0)
            return;
        const u64 begin = m_history_dt.size();
        m_history_spans[slot] = {begin, steps};
        const auto append = [&](std::vector<u64>& to, const u64* from, u32 width, u32 from_width, u64 at)
        {
            to.resize((begin + steps) * width);
            for (u32 k = 0; k < steps; ++k)
                if (from)
                    copy_words(to.data() + (begin + k) * width, width, from + at + u64{k} * from_width, from_width);
                else
                    std::fill_n(to.data() + (begin + k) * width, width, u64{0});
        };
        append(m_history_pos, l.pos, m_words, l.words, g * l.stride);
        append(m_history_neg, l.neg, m_words, l.words, g * l.stride);
        if (m_mask_derived_words)
        {
            append(m_history_derived_pos, l.derived_pos, m_mask_derived_words, l.derived_words, g * l.derived_stride);
            append(m_history_derived_neg, l.derived_neg, m_mask_derived_words, l.derived_words, g * l.derived_stride);
        }
        m_history_dt.insert(m_history_dt.end(), in.history.dt + g * l.layers, in.history.dt + g * l.layers + steps);
        if (m_history_actions)
        {
            const HistoryInput& h = in.history;
            m_history_action.resize(begin + steps, -1);
            m_history_binding.resize((begin + steps) * m_label_width, -1);
            for (u32 k = 0; k < steps && h.action_schema; ++k)
            {
                const u64 step = g * l.layers + k;
                m_history_action[begin + k] = h.action_schema[step];
                // the binding past the table's width holds -1 only (checked)
                if (m_label_width)
                    std::memcpy(&m_history_binding[(begin + k) * m_label_width], h.action_binding + step * h.action_width,
                                usize{m_label_width} * sizeof(i32));
            }
        }
    }

    /// Gives up the history steps of `slot`.
    void drop_history(u32 slot)
    {
        if (!m_history)
            return;
        m_history_garbage += m_history_spans[slot].count;
        m_history_spans[slot] = {};
    }

    /// The history of the rows in the order `order`, padded to the longest history: one set of masks per row, its steps
    /// oldest first and zero past its count.
    void assemble_history(const u32* order, u64 n, EncodeInput& in)
    {
        u32 longest = 0;
        for (u64 i = 0; i < n; ++i)
            longest = std::max(longest, m_history_spans[order ? order[i] : i].count);
        if (longest == 0)
            return;
        m_gather_history_count.resize(n);
        m_gather_history_dt.assign(n * longest, 0);
        const auto pad = [&](std::vector<u64>& to, const std::vector<u64>& from, u32 width)
        {
            to.assign(n * longest * width, 0);
            for (u64 i = 0; i < n; ++i)
            {
                const Span span = m_history_spans[order ? order[i] : i];
                if (span.count && width)
                    std::memcpy(&to[i * longest * width], &from[span.begin * width],
                                usize{span.count} * width * sizeof(u64));
            }
        };
        pad(m_gather_history_pos, m_history_pos, m_words);
        pad(m_gather_history_neg, m_history_neg, m_words);
        if (m_mask_derived_words)
        {
            pad(m_gather_history_derived_pos, m_history_derived_pos, m_mask_derived_words);
            pad(m_gather_history_derived_neg, m_history_derived_neg, m_mask_derived_words);
        }
        for (u64 i = 0; i < n; ++i)
        {
            const Span span = m_history_spans[order ? order[i] : i];
            m_gather_history_count[i] = static_cast<i32>(span.count);
            if (span.count)
                std::copy_n(m_history_dt.begin() + static_cast<std::ptrdiff_t>(span.begin), span.count,
                            m_gather_history_dt.begin() + static_cast<std::ptrdiff_t>(i * longest));
        }
        LayerInput& l = in.history.masks;
        l.pos = m_gather_history_pos.data();
        l.neg = m_gather_history_neg.data();
        l.stride = u64{longest} * m_words;
        l.layers = longest;
        l.words = m_words;
        if (m_mask_derived_words)
        {
            l.derived_pos = m_gather_history_derived_pos.data();
            l.derived_neg = m_gather_history_derived_neg.data();
            l.derived_stride = u64{longest} * m_mask_derived_words;
            l.derived_words = m_mask_derived_words;
        }
        in.history.dt = m_gather_history_dt.data();
        in.history.count = m_gather_history_count.data();
        if (m_history_actions)
        {
            m_gather_history_action.assign(n * longest, -1);
            m_gather_history_binding.assign(n * longest * m_label_width, -1);
            for (u64 i = 0; i < n; ++i)
            {
                const Span span = m_history_spans[order ? order[i] : i];
                if (span.count == 0)
                    continue;
                std::copy_n(m_history_action.begin() + static_cast<std::ptrdiff_t>(span.begin), span.count,
                            m_gather_history_action.begin() + static_cast<std::ptrdiff_t>(i * longest));
                std::copy_n(m_history_binding.begin() + static_cast<std::ptrdiff_t>(span.begin * m_label_width),
                            u64{span.count} * m_label_width,
                            m_gather_history_binding.begin() + static_cast<std::ptrdiff_t>(i * longest * m_label_width));
            }
            in.history.action_schema = m_gather_history_action.data();
            in.history.action_binding = m_gather_history_binding.data();
            in.history.action_width = m_label_width;
        }
    }

    void compact_history_if_sparse()
    {
        if (!m_history || m_history_garbage < k_compact_rows || m_history_garbage * 2 < m_history_dt.size())
            return;
        const auto keep = [&](std::vector<u64>& arena, u32 width)
        {
            std::vector<u64> next;
            next.reserve((m_history_dt.size() - m_history_garbage) * width);
            for (const Span& span : m_history_spans)
                next.insert(next.end(), arena.begin() + static_cast<std::ptrdiff_t>(span.begin * width),
                            arena.begin() + static_cast<std::ptrdiff_t>((span.begin + span.count) * width));
            arena = std::move(next);
        };
        keep(m_history_pos, m_words);
        keep(m_history_neg, m_words);
        if (m_mask_derived_words)
        {
            keep(m_history_derived_pos, m_mask_derived_words);
            keep(m_history_derived_neg, m_mask_derived_words);
        }
        const auto keep_i32 = [&](std::vector<i32>& arena, u32 width)
        {
            std::vector<i32> next;
            next.reserve((m_history_dt.size() - m_history_garbage) * width);
            for (const Span& span : m_history_spans)
                next.insert(next.end(), arena.begin() + static_cast<std::ptrdiff_t>(span.begin * width),
                            arena.begin() + static_cast<std::ptrdiff_t>((span.begin + span.count) * width));
            arena = std::move(next);
        };
        if (m_history_actions)
        {
            keep_i32(m_history_action, 1);
            keep_i32(m_history_binding, m_label_width);
        }
        std::vector<i32> dt;
        dt.reserve(m_history_dt.size() - m_history_garbage);
        for (Span& span : m_history_spans)
        {
            const u64 begin = dt.size();
            dt.insert(dt.end(), m_history_dt.begin() + static_cast<std::ptrdiff_t>(span.begin),
                      m_history_dt.begin() + static_cast<std::ptrdiff_t>(span.begin + span.count));
            span.begin = begin;
        }
        m_history_dt = std::move(dt);
        m_history_garbage = 0;
    }

    /// The first rows after the stream was empty set its inputs.
    void adopt(const Inputs& given)
    {
        if (m_live == 0 && !(given == m_inputs))
        {
            reset();
            m_inputs = given;
        }
    }

    /// Reserves capacity for `size` elements, at least doubling it so that repeated appends stay linear.
    template <class T>
    static void grow(std::vector<T>& column, u64 size)
    {
        if (size > column.capacity())
            column.reserve(std::max<u64>(size, 2 * column.capacity()));
    }

    /// Gives up the action rows of `slot`.
    void drop_actions(u32 slot)
    {
        if (!m_inputs.actions)
            return;
        m_garbage += m_spans[slot].count;
        m_spans[slot] = {};
    }

    void assemble_actions(const u32* order, u64 n, EncodeInput& in)
    {
        static const i32 k_empty = 0;
        // the rows are one run of the arena when each row's rows follow the previous row's
        bool contiguous = order == nullptr;
        for (u64 i = 1; contiguous && i < n; ++i)
            contiguous = m_spans[i].begin == m_spans[i - 1].begin + m_spans[i - 1].count;
        m_action_offsets.resize(n + 1);
        u64 total = 0;
        for (u64 i = 0; i < n; ++i)
        {
            m_action_offsets[i] = static_cast<i32>(total);
            total += m_spans[order ? order[i] : i].count;
            if (total > rl::k_max_rows)
                throw std::length_error("mymyr: encoding: the stream holds more action rows than an expansion can");
        }
        m_action_offsets[n] = static_cast<i32>(total);
        const i32* schema = &k_empty;
        const i32* index = &k_empty;
        const i32* binding = &k_empty;
        if (contiguous)
        {
            const u64 begin = m_spans[0].begin;
            if (total)
            {
                schema = m_schema.data() + begin;
                index = m_index.data() + begin;
                binding = m_label_width ? m_binding.data() + begin * m_label_width : &k_empty;
            }
        }
        else
        {
            m_gather_schema.resize(total);
            m_gather_index.resize(total);
            m_gather_binding.resize(total * m_label_width);
            for (u64 i = 0; i < n; ++i)
            {
                const Span span = m_spans[order ? order[i] : i];
                const u64 to = static_cast<u64>(m_action_offsets[i]);
                std::copy_n(m_schema.begin() + static_cast<std::ptrdiff_t>(span.begin), span.count,
                            m_gather_schema.begin() + static_cast<std::ptrdiff_t>(to));
                std::copy_n(m_index.begin() + static_cast<std::ptrdiff_t>(span.begin), span.count,
                            m_gather_index.begin() + static_cast<std::ptrdiff_t>(to));
                if (m_label_width)
                    std::copy_n(m_binding.begin() + static_cast<std::ptrdiff_t>(span.begin * m_label_width),
                                span.count * m_label_width,
                                m_gather_binding.begin() + static_cast<std::ptrdiff_t>(to * m_label_width));
            }
            if (total)
            {
                schema = m_gather_schema.data();
                index = m_gather_index.data();
                binding = m_label_width ? m_gather_binding.data() : &k_empty;
            }
        }
        m_expansion = {};
        m_expansion.capacity = m_expansion.total = total;
        m_expansion.label_width = m_label_width;
        m_expansion.schema = const_cast<i32*>(schema);
        m_expansion.index = const_cast<i32*>(index);
        m_expansion.binding = const_cast<i32*>(binding);
        m_expansion.offsets = m_action_offsets.data();
        const auto states = [&](const std::vector<u64>& rows, std::vector<u64>& gathered, u64 width) -> u64*
        {
            if (contiguous)
                return const_cast<u64*>(data_or_empty(rows)) + (total != 0 ? m_spans[0].begin * width : 0u);
            gathered.clear();
            for (u64 i = 0; i < n; ++i)
            {
                const Span span = m_spans[order ? order[i] : i];
                gathered.insert(gathered.end(), rows.begin() + static_cast<std::ptrdiff_t>(span.begin * width),
                                rows.begin() + static_cast<std::ptrdiff_t>((span.begin + span.count) * width));
            }
            return const_cast<u64*>(data_or_empty(gathered));
        };
        if (m_after)
        {
            m_expansion.words = m_words;
            m_expansion.numeric_words = m_numeric_words;
            m_expansion.succ = states(m_succ, m_gather_succ, m_row_words);
        }
        if (m_inputs.action_derived)
        {
            m_expansion.derived_words = m_mask_derived_words;
            m_expansion.derived = states(m_succ_derived, m_gather_succ_derived, m_mask_derived_words);
        }
        in.actions = &m_expansion;
    }

    struct Span
    {
        u64 begin = 0;  // the first row of the slot's action rows in the arena
        u32 count = 0;
    };

    /// Rows of garbage in the action arena below which it is not compacted.
    static constexpr u64 k_compact_rows = 4096;

    const FlatEncoder& m_encoder;
    u32 m_words, m_numeric_words, m_row_words;
    u32 m_derived_words;       // of a state, 0 if no relation reads its derived atoms
    u32 m_mask_derived_words;  // of the literals of goals, layers and inputs: read also without those of the state
    u32 m_label_width;
    bool m_previous;             // the schema compares with previous states: the store holds the row's
    bool m_after;                // it reads the states after the actions: the store holds them with the action rows
    bool m_subgoals, m_history;  // the schema has subgoal / history relations: the store holds the rows' layers / steps
    bool m_history_actions;      // the schema has history actions: the store holds the actions of the steps
    u32 m_levels;                // the subgoal layers stored per row: the schema's levels
    Inputs m_inputs;
    u64 m_live = 0, m_slots = 0;
    std::vector<u32> m_free;
    std::vector<u64> m_states, m_derived, m_goal_pos, m_goal_neg, m_goal_derived_pos, m_goal_derived_neg;
    std::vector<u64> m_previous_states, m_previous_derived;  // the rows' previous states and their derived words
    std::vector<i32> m_task_ids;
    std::vector<Span> m_spans;
    // the action arena: the schema of each row, its canonical index (its position in the full expansion of its state)
    // and its binding [rows, label width]
    std::vector<i32> m_schema, m_index, m_binding;
    std::vector<u64> m_succ, m_succ_derived;  // of a schema that reads them: the states after the rows [rows,
                                              // row words]
    u64 m_garbage = 0;                     // rows of the arena that no slot owns
    std::vector<u64> m_sub_pos, m_sub_neg, m_sub_derived_pos, m_sub_derived_neg;  // [slots, levels * words]
    std::vector<u8> m_has_layers;  // [slots] whether the row holds subgoal layers
    // [slots] the constant literals of each row's goal and subgoal layers, rows of m_constant_width
    std::vector<std::vector<i32>> m_goal_constants, m_sub_constants;
    std::vector<i32> m_gather_goal_constants, m_gather_sub_constants;
    u32 m_constant_width;
    u32 m_history_max_steps;  // the schema's history_max_steps, 0: all steps
    u64 m_layered_rows = 0;        // the live rows that do
    // the history arena: the steps of each slot's history one after the other (a slot's span), oldest first
    std::vector<Span> m_history_spans;
    std::vector<u64> m_history_pos, m_history_neg, m_history_derived_pos, m_history_derived_neg;  // [steps, words]
    std::vector<i32> m_history_dt;                                                                // [steps]
    std::vector<i32> m_history_action, m_history_binding;  // with history actions: [steps], [steps, label width]
    u64 m_history_garbage = 0;  // steps of the arena that no slot owns
    // the buffers of a flush
    std::vector<u64> m_gather_states, m_gather_derived, m_gather_goal_pos, m_gather_goal_neg, m_gather_goal_derived_pos,
        m_gather_goal_derived_neg, m_gather_previous, m_gather_previous_derived, m_gather_succ, m_gather_succ_derived;
    std::vector<u64> m_gather_sub_pos, m_gather_sub_neg, m_gather_sub_derived_pos, m_gather_sub_derived_neg;
    std::vector<u64> m_gather_history_pos, m_gather_history_neg, m_gather_history_derived_pos,
        m_gather_history_derived_neg;
    std::vector<i32> m_gather_history_dt, m_gather_history_count, m_gather_history_action, m_gather_history_binding;
    std::vector<i32> m_gather_ids, m_gather_schema, m_gather_index, m_gather_binding, m_action_offsets;
    rl::Expansion m_expansion;
    CustomInputs m_custom;  // the inputs of a custom schema's definition
};

/// The action rows of the states of `rows` (they have been checked).
[[nodiscard]] u64 action_rows_of(const EncodeInput& rows) noexcept
{
    return rows.actions ? static_cast<u64>(rows.actions->offsets[rows.states.rows] - rows.actions->offsets[0]) : 0;
}

[[nodiscard]] const FlatEncoder& required(const std::shared_ptr<const FlatEncoder>& encoder)
{
    if (!encoder)
        invalid("a stream needs an encoder");
    if (encoder->schema().has_horizon())
        invalid("a stream does not encode horizons: a horizon batch is built whole and encoded in one call");
    return *encoder;
}

/// The batch of `in`, and for the capacity form its sizes. The working memory is the calling thread's, kept between
/// calls, so that the first flush of a stream on a thread that has encoded before does not grow it again.
std::shared_ptr<const rl::ArrayBundle> encode_rows(const FlatEncoder& encoder, const EncodeInput& in, ThreadPool& pool,
                                                   const BatchShape* capacities, FlatSizes* sizes,
                                                   const StaticShape* static_capacities = nullptr,
                                                   ExtraSizes* extra = nullptr,
                                                   std::span<const u64> collection_capacities = {})
{
    EncodeScratch& scratch = EncodeScratch::of_this_thread();
    return capacities ? encoder.encode_capacity(in, *capacities, pool, scratch, *sizes, static_capacities, extra,
                                                collection_capacities)
                      : encoder.encode(in, pool, scratch);
}
}  // namespace

// ------------------------------------------------------------------------------------------------ FlatStream

struct FlatStream::Impl
{
    explicit Impl(std::shared_ptr<const FlatEncoder> e) : encoder(std::move(e)), store(required(encoder)) {}

    std::shared_ptr<const FlatEncoder> encoder;
    mutable std::mutex mutex;
    RowStore store;
};

FlatStream::FlatStream(std::shared_ptr<const FlatEncoder> encoder) : m_impl(std::make_unique<Impl>(std::move(encoder)))
{
}
FlatStream::~FlatStream() = default;
FlatStream::FlatStream(FlatStream&&) noexcept = default;
FlatStream& FlatStream::operator=(FlatStream&&) noexcept = default;

const std::shared_ptr<const FlatEncoder>& FlatStream::encoder() const noexcept { return m_impl->encoder; }

void FlatStream::append(const EncodeInput& rows)
{
    std::lock_guard lock(m_impl->mutex);
    RowStore& store = m_impl->store;
    if (rows.states.rows == 0)
        return;
    const Inputs given = store.check(rows);
    store.check_inputs(given);
    store.reserve(given, rows.states.rows, action_rows_of(rows));
    for (u64 g = 0; g < rows.states.rows; ++g)
        store.write(store.allocate(given), rows, g);
}

u64 FlatStream::size() const
{
    std::lock_guard lock(m_impl->mutex);
    return m_impl->store.live();
}

void FlatStream::clear()
{
    std::lock_guard lock(m_impl->mutex);
    m_impl->store.reset();
}

std::shared_ptr<const rl::ArrayBundle> FlatStream::flush(ThreadPool& pool)
{
    std::lock_guard lock(m_impl->mutex);
    RowStore& store = m_impl->store;
    const EncodeInput in = store.assemble(nullptr, store.live());
    auto out = encode_rows(*m_impl->encoder, in, pool, nullptr, nullptr);
    store.reset();
    return out;
}

std::shared_ptr<const rl::ArrayBundle> FlatStream::flush(ThreadPool& pool, const BatchShape& capacities, FlatSizes& sizes,
                                                         const StaticShape* static_capacities, ExtraSizes* extra,
                                                         std::span<const u64> collection_capacities)
{
    std::lock_guard lock(m_impl->mutex);
    RowStore& store = m_impl->store;
    const EncodeInput in = store.assemble(nullptr, store.live());
    auto out = encode_rows(*m_impl->encoder, in, pool, &capacities, &sizes, static_capacities, extra,
                           collection_capacities);
    if (!sizes.overflowed())
        store.reset();
    return out;
}

// ------------------------------------------------------------------------------------------------ FlatMutableStream

namespace
{
/// A map from an index to a slot: open addressing over a power-of-two table (linear probing, deletion by shifting
/// the following entries back, so there are no tombstones), at most 5/8 full.
class SlotMap
{
public:
    [[nodiscard]] usize size() const noexcept { return m_size; }

    [[nodiscard]] const u32* find(i64 key) const noexcept
    {
        if (m_size == 0)
            return nullptr;
        for (usize i = home(key);; i = (i + 1) & m_mask)
        {
            const Entry& e = m_entries[i];
            if (!e.used)
                return nullptr;
            if (e.key == key)
                return &e.slot;
        }
    }
    [[nodiscard]] bool contains(i64 key) const noexcept { return find(key) != nullptr; }

    /// Makes room for `count` entries in all.
    void reserve(usize count)
    {
        usize capacity = std::max<usize>(m_entries.size(), k_min_capacity);
        while (count * 8 > capacity * 5)
            capacity *= 2;
        if (capacity > m_entries.size())
            rehash(capacity);
    }

    /// Adds `key`, which must not be in the map.
    void insert(i64 key, u32 slot)
    {
        reserve(m_size + 1);
        usize i = home(key);
        while (m_entries[i].used)
            i = (i + 1) & m_mask;
        m_entries[i] = {key, slot, true};
        ++m_size;
    }

    /// Removes `key`, which must be in the map.
    void erase(i64 key) noexcept
    {
        usize hole = home(key);
        while (!m_entries[hole].used || m_entries[hole].key != key)
            hole = (hole + 1) & m_mask;
        for (usize i = (hole + 1) & m_mask; m_entries[i].used; i = (i + 1) & m_mask)
        {
            // the entry moves into the hole unless its home lies cyclically in (hole, i]
            if (((i - home(m_entries[i].key)) & m_mask) >= ((i - hole) & m_mask))
            {
                m_entries[hole] = m_entries[i];
                hole = i;
            }
        }
        m_entries[hole].used = false;
        --m_size;
    }

    void clear() noexcept
    {
        for (Entry& e : m_entries)
            e.used = false;
        m_size = 0;
    }

    /// Calls `f(key, slot)` for every entry, in no particular order.
    template <class F>
    void for_each(F&& f) const
    {
        for (const Entry& e : m_entries)
            if (e.used)
                f(e.key, e.slot);
    }

private:
    struct Entry
    {
        i64 key = 0;
        u32 slot = 0;
        bool used = false;
    };

    static constexpr usize k_min_capacity = 16;

    /// Where the probe for `key` starts: eight consecutive keys start eight consecutive places (counters are the
    /// common indices, and a run of them then touches one or two cache lines), the runs are scattered by a mix.
    [[nodiscard]] usize home(i64 key) const noexcept
    {
        const u64 k = static_cast<u64>(key);
        return (hash::mix64(k >> 3) + k) & m_mask;
    }

    void rehash(usize capacity)
    {
        std::vector<Entry> old(capacity);
        old.swap(m_entries);
        m_mask = capacity - 1;
        for (const Entry& e : old)
        {
            if (!e.used)
                continue;
            usize i = home(e.key);
            while (m_entries[i].used)
                i = (i + 1) & m_mask;
            m_entries[i] = e;
        }
    }

    std::vector<Entry> m_entries;
    usize m_mask = 0;
    usize m_size = 0;
};
}  // namespace

struct FlatMutableStream::Impl
{
    explicit Impl(std::shared_ptr<const FlatEncoder> e) : encoder(std::move(e)), store(required(encoder)) {}

    /// The rows in ascending index order: `sorted` (index, slot) and the slots alone. An append keeps them current
    /// (the new rows are added, or merged in when they do not ascend above the largest index); a removal invalidates
    /// them and the next call rebuilds them from the map.
    void order()
    {
        if (order_valid)
            return;
        sorted.clear();
        sorted.reserve(slot_of.size());
        slot_of.for_each([this](i64 index, u32 slot) { sorted.emplace_back(index, slot); });
        std::sort(sorted.begin(), sorted.end(), by_index);
        slots_from(0);
        order_valid = true;
    }

    /// An append calls begin_append() before it stores its rows, track() for each stored row and end_append() after
    /// the last one.
    void begin_append()
    {
        merging = order_valid;
        order_valid = false;
        first_new = sorted.size();
        ascending = true;
    }
    void track(i64 index, u32 slot)
    {
        if (!merging)
            return;
        ascending = ascending && (sorted.empty() || index > sorted.back().first);
        sorted.emplace_back(index, slot);
    }
    void end_append()
    {
        if (!merging)
            return;
        if (!ascending)
        {
            const auto middle = sorted.begin() + static_cast<std::ptrdiff_t>(first_new);
            std::sort(middle, sorted.end(), by_index);
            std::inplace_merge(sorted.begin(), middle, sorted.end(), by_index);
        }
        slots_from(ascending ? first_new : 0);
        order_valid = true;
    }

    /// Whether the slots of `sorted` are 0, 1, 2, ... and fill the store, so that a flush reads its storage as it is.
    [[nodiscard]] bool direct() const noexcept { return identity && store.slots() == slots.size(); }

    void reset()
    {
        store.reset();
        slot_of.clear();
        sorted.clear();
        slots.clear();
        identity = order_valid = true;
    }

    std::shared_ptr<const FlatEncoder> encoder;
    mutable std::mutex mutex;
    RowStore store;
    SlotMap slot_of;
    std::vector<std::pair<i64, u32>> sorted;  // (index, slot) by index; valid iff order_valid
    std::vector<u32> slots;                   // the slot of each entry of `sorted`
    bool order_valid = true;
    bool identity = true;  // slots[i] == i for every entry

private:
    static bool by_index(const std::pair<i64, u32>& a, const std::pair<i64, u32>& b) noexcept { return a.first < b.first; }

    /// Brings `slots` and `identity` up to date for the entries of `sorted` from `from` on.
    void slots_from(usize from)
    {
        slots.resize(sorted.size());
        if (from == 0)
            identity = true;
        for (usize i = from; i < sorted.size(); ++i)
        {
            slots[i] = sorted[i].second;
            identity = identity && slots[i] == i;
        }
    }

    bool merging = false;   // an append is under way on a current order
    bool ascending = true;  // the rows it added ascend above the largest index
    usize first_new = 0;    // where they start in `sorted`
};

namespace
{
/// Throws std::invalid_argument if `indices` repeats an index.
void check_distinct(std::span<const i64> indices)
{
    // indices that ascend strictly (the usual append) are distinct
    if (std::adjacent_find(indices.begin(), indices.end(), std::greater_equal<>{}) == indices.end())
        return;
    std::vector<i64> sorted(indices.begin(), indices.end());
    std::sort(sorted.begin(), sorted.end());
    const auto repeated = std::adjacent_find(sorted.begin(), sorted.end());
    if (repeated != sorted.end())
        invalid("the index " + std::to_string(*repeated) + " is given twice");
}

void check_row_count(std::span<const i64> indices, const EncodeInput* rows)
{
    if (rows && indices.size() != rows->states.rows)
        invalid(std::to_string(indices.size()) + " indices for " + std::to_string(rows->states.rows) + " rows");
}

[[noreturn]] void not_held(i64 index)
{
    throw std::out_of_range("mymyr: encoding: the index " + std::to_string(index) + " is not in the stream");
}
}  // namespace

FlatMutableStream::FlatMutableStream(std::shared_ptr<const FlatEncoder> encoder)
    : m_impl(std::make_unique<Impl>(std::move(encoder)))
{
}
FlatMutableStream::~FlatMutableStream() = default;
FlatMutableStream::FlatMutableStream(FlatMutableStream&&) noexcept = default;
FlatMutableStream& FlatMutableStream::operator=(FlatMutableStream&&) noexcept = default;

const std::shared_ptr<const FlatEncoder>& FlatMutableStream::encoder() const noexcept { return m_impl->encoder; }

void FlatMutableStream::append(std::span<const i64> indices, const EncodeInput& rows)
{
    std::lock_guard lock(m_impl->mutex);
    Impl& s = *m_impl;
    check_row_count(indices, &rows);
    if (indices.empty())
        return;
    check_distinct(indices);
    for (const i64 index : indices)
        if (s.slot_of.contains(index))
            invalid("the index " + std::to_string(index) + " is in the stream already; update it instead");
    const Inputs given = s.store.check(rows);
    s.store.check_inputs(given);
    s.store.reserve(given, indices.size(), action_rows_of(rows));
    s.slot_of.reserve(s.slot_of.size() + indices.size());
    s.begin_append();
    for (u64 g = 0; g < indices.size(); ++g)
    {
        const u32 slot = s.store.allocate(given);
        s.store.write(slot, rows, g);
        s.slot_of.insert(indices[g], slot);
        s.track(indices[g], slot);
    }
    s.end_append();
}

void FlatMutableStream::update(std::span<const i64> indices, const EncodeInput& rows)
{
    std::lock_guard lock(m_impl->mutex);
    Impl& s = *m_impl;
    check_row_count(indices, &rows);
    if (indices.empty())
        return;
    for (const i64 index : indices)
        if (!s.slot_of.contains(index))
            not_held(index);
    check_distinct(indices);
    const Inputs given = s.store.check(rows);
    s.store.check_inputs(given);
    for (u64 g = 0; g < indices.size(); ++g)
        s.store.write(*s.slot_of.find(indices[g]), rows, g);
    s.store.compact_if_sparse();
}

void FlatMutableStream::remove(std::span<const i64> indices)
{
    std::lock_guard lock(m_impl->mutex);
    Impl& s = *m_impl;
    for (const i64 index : indices)
        if (!s.slot_of.contains(index))
            not_held(index);
    check_distinct(indices);
    if (indices.empty())
        return;
    s.order_valid = false;
    for (const i64 index : indices)
    {
        const u32 slot = *s.slot_of.find(index);
        s.slot_of.erase(index);
        s.store.release(slot);
    }
    if (s.slot_of.size() == 0)
        s.reset();
    else
        s.store.compact_if_sparse();
}

bool FlatMutableStream::contains(i64 index) const
{
    std::lock_guard lock(m_impl->mutex);
    return m_impl->slot_of.contains(index);
}

u64 FlatMutableStream::size() const
{
    std::lock_guard lock(m_impl->mutex);
    return m_impl->slot_of.size();
}

void FlatMutableStream::clear()
{
    std::lock_guard lock(m_impl->mutex);
    m_impl->reset();
}

std::vector<i64> FlatMutableStream::indices() const
{
    std::lock_guard lock(m_impl->mutex);
    m_impl->order();
    std::vector<i64> out(m_impl->sorted.size());
    for (usize i = 0; i < out.size(); ++i)
        out[i] = m_impl->sorted[i].first;
    return out;
}

std::shared_ptr<const rl::ArrayBundle> FlatMutableStream::flush(ThreadPool& pool)
{
    std::lock_guard lock(m_impl->mutex);
    Impl& s = *m_impl;
    s.order();
    const EncodeInput in = s.store.assemble(s.direct() ? nullptr : s.slots.data(), s.slots.size());
    return encode_rows(*s.encoder, in, pool, nullptr, nullptr);
}

std::shared_ptr<const rl::ArrayBundle> FlatMutableStream::flush(ThreadPool& pool, const BatchShape& capacities,
                                                                FlatSizes& sizes, const StaticShape* static_capacities,
                                                                ExtraSizes* extra,
                                                                std::span<const u64> collection_capacities)
{
    std::lock_guard lock(m_impl->mutex);
    Impl& s = *m_impl;
    s.order();
    const EncodeInput in = s.store.assemble(s.direct() ? nullptr : s.slots.data(), s.slots.size());
    return encode_rows(*s.encoder, in, pool, &capacities, &sizes, static_capacities, extra, collection_capacities);
}
}  // namespace mymyr::encoding
