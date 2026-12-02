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
/// The history of appended rows against the history columns of a ring (none: ring.masks.layers 0).
void check_ring_history(const encoding::HistoryInput& in, const encoding::HistoryInput& ring)
{
    const encoding::LayerInput &m = in.masks, &r = ring.masks;
    const bool given = m.layers || in.count || in.dt || in.action_schema || m.pos || m.derived_pos;
    if (!given)
        return;
    auto refuse = [](const std::string& what) { throw std::invalid_argument("mymyr: encoding: " + what); };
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
    if (in.actions.offsets || in.horizon.node_offsets || ring.actions.offsets || ring.horizon.node_offsets)
        throw std::invalid_argument("mymyr: encoding: a device ring carries no expansion labels or horizon views");
    if (in.subgoals.layers || ring.subgoals.layers)
        throw std::invalid_argument("mymyr: encoding: a device ring carries no subgoal layers");
    auto invalid = [] { throw std::invalid_argument("mymyr: encoding: appended rows must match the device ring's columns and widths"); };
    check_ring_history(in.history, ring.history);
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
    if (const encoding::ConstantInput& c = in.goal_constants; c.rows)
    {
        if (!ring.goal_constants.rows || !in.goal_pos)
            throw std::invalid_argument("mymyr: encoding: the device ring holds no constant goal literals: construct it "
                                        "with room for them");
        if (c.width != ring.goal_constants.width || c.capacity > ring.goal_constants.capacity ||
            (c.stride != 0 && c.stride < u64{c.capacity} * c.width))
            throw std::invalid_argument(
                "mymyr: encoding: the constant goal literals of the appended rows are " + std::to_string(c.capacity) +
                " rows of " + std::to_string(c.width) + " columns, the device ring holds at most " +
                std::to_string(ring.goal_constants.capacity) + " of " + std::to_string(ring.goal_constants.width));
    }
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
    const auto& o = schema.options();
    if (schema.has_horizon())
        throw std::invalid_argument("mymyr: encoding: a device stream carries no horizon nodes or edges");
    if (o.max_goal_level != 0)
        throw std::invalid_argument("mymyr: encoding: a device stream carries no subgoal layers");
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

    ContextPtr context;
    DeviceEncoder encoder;
    cudaStream_t stream;
    DeviceEncodeInput ring;
    std::vector<DeviceBuffer> columns;
    std::optional<EncodingWorkspace> workspace;

    Impl(ContextPtr ctx, std::shared_ptr<const encoding::FlatEncoder> host, u64 capacity, cudaStream_t s,
         bool goals, bool derived, bool derived_goals, u32 constant_literals, const RingHistory& history)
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
        columns.reserve(18);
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
        ring.graphs_device = status + 1;
        ring.dropped = status + 2;
        ring.states = static_cast<u64*>(allocate(capacity, ring.state_stride * sizeof(u64)));
        ring.task_ids = static_cast<i32*>(allocate(capacity, sizeof(i32)));
        if (derived && ring.derived_stride)
            ring.derived = static_cast<u64*>(allocate(capacity, ring.derived_stride * sizeof(u64)));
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
        if (constant_literals)
        {
            const u32 width = encoding::detail::k_constant_objects + host->context().max_arity();
            const u64 stride = u64{constant_literals} * width;
            ring.goal_constants = {static_cast<i32*>(allocate(capacity, stride * sizeof(i32))), stride,
                                   constant_literals, width};
        }
        if (history.steps)
            allocate_history(capacity, history, options.history_actions, host->table(), allocate);
        encoder.reserve(BatchShape{capacity, 0, 0, 0}, stream);
        workspace.emplace(encoder.acquire(stream));
    }
};

DeviceRowStream::DeviceRowStream(ContextPtr ctx, std::shared_ptr<const encoding::FlatEncoder> encoder, u64 capacity,
                                 cudaStream_t stream, bool goals, bool derived, bool derived_goals,
                                 u32 constant_literals, const RingHistory& history)
    : m_impl(std::make_unique<Impl>(std::move(ctx), std::move(encoder), capacity, stream, goals, derived, derived_goals,
                                    constant_literals, history))
{
}
DeviceRowStream::~DeviceRowStream() = default;
u64 DeviceRowStream::capacity() const noexcept { return m_impl->ring.graphs; }
cudaStream_t DeviceRowStream::stream() const noexcept { return m_impl->stream; }
const u64* DeviceRowStream::status() const noexcept { return m_impl->ring.row_start; }
void DeviceRowStream::append(const DeviceEncodeInput& in)
{
    DeviceGuard guard(m_impl->context->device());
    append_rows(in, m_impl->ring, const_cast<u64*>(status()), stream());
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
