// Shared machinery of the best-first searches (best_first_detail.hpp): the search context and the store and queue
// selection. The searches are in astar.cpp, gbfs.cpp and beam.cpp.

#include "best_first_detail.hpp"

#include "mymyr/search/goal.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <string_view>

namespace mymyr::search::bf
{
Context::Context(const Task& t, const BestFirstOptions& opt, BestFirstResult& res, const char* algorithm)
    : task(t), o(opt), r(res), lease(t.workspace()), succ(lease->successors()), nn(t.numeric_words()), m_blocked(1, 16, t.numeric_words())
{
    m_t0 = Clock::now();
    m_search_t0 = m_t0;
    r.algorithm = algorithm;
    weight = o.weight;
    bound = o.cost_bound;
    bounded = bound != std::numeric_limits<double>::infinity();
    const Budget& b = o.control.budget;
    m_timed = std::isfinite(b.max_seconds);
    if (m_timed)
        m_deadline = m_t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(std::max(0.0, b.max_seconds)));
    obs = o.control.observer;
    witness = o.witness_pruning;
    canonical = o.canonical_order;
    max_states = b.max_states;
    start = o.start ? *o.start : task.initial_state();
    if (o.control.goal.kind == GoalSpec::Kind::Custom && !o.control.goal.test)
        throw std::invalid_argument("mymyr best-first search: GoalSpec::Custom without a test");
    inf_is_dead_end = o.control.goal.kind != GoalSpec::Kind::Custom;
    goal_view = o.control.goal.kind == GoalSpec::Kind::AnyOf &&
                std::ranges::any_of(o.control.goal.goals, &GoalSpec::AtomGoal::needs_view);
    try
    {
        m_costs = std::make_unique<heuristics::ActionCosts>(task);
    }
    catch (const std::invalid_argument& e)
    {
        r.status = SearchStatus::Failed;
        r.message = e.what();
        m_ok = false;
        return;
    }
    costs = m_costs.get();
    g0 = costs->initial(start.view());
    if (o.evaluator)
        h = o.evaluator;
    else
    {
        m_owned = own_heuristic(task, o.heuristic, o.control, m_t0);
        h = m_owned.get();
    }
    h->set_interrupt([this] { return (m_timed && Clock::now() >= m_deadline) || o.control.cancel.requested(); });
    batched = h->batched();
    path_dependent = h->path_dependent();
    bound_with_h = bounded && h->admissible() && o.control.goal.kind != GoalSpec::Kind::Custom;
    status_words = path_dependent ? h->status_words() : 0;
    if (path_dependent && batched)
        throw std::invalid_argument("mymyr best-first search: a path-dependent heuristic cannot evaluate in batches");
    if (path_dependent && o.control.goal.kind == GoalSpec::Kind::AnyOf)
        throw std::invalid_argument(std::string("mymyr best-first search: the path-dependent heuristic '") +
                                    heuristics::to_string(h->kind()) +
                                    "' estimates the task's goal; goal alternatives are not supported");
    for (const State& s : o.control.blocked_states)
    {
        if (s.numeric_words() != nn)
            throw std::invalid_argument("mymyr best-first search: a blocked state has no numeric values of this task");
        m_blocked.insert(s.view());
    }
    m_has_blocked = !o.control.blocked_states.empty();
}

std::unique_ptr<heuristics::Heuristic> own_heuristic(const Task& task, heuristics::Options ho, const SearchControl& control,
                                                     Clock::time_point t0)
{
    const double secs = control.budget.max_seconds;
    const bool timed = std::isfinite(secs);
    if (timed)
        ho.budget.max_seconds = std::min(ho.budget.max_seconds, std::max(0.0, secs - seconds_since(t0)));
    ho.budget.cancel = control.cancel;
    auto stopped = [&] { return control.cancel.requested() || (timed && seconds_since(t0) >= secs); };
    std::unique_ptr<heuristics::Heuristic> h;
    try
    {
        h = heuristics::make_heuristic(task, ho);
    }
    catch (const std::runtime_error&)
    {
        if (stopped())  // a grounded-only kind whose grounding the time or the token cut short
            throw heuristics::Interrupted();
        throw;
    }
    if (stopped())
        throw heuristics::Interrupted();
    return h;
}

void check_options(const BestFirstOptions& o, const char* algorithm, bool astar)
{
    const std::string who = std::string("mymyr ") + algorithm + ": ";
    if (!(std::isfinite(o.weight) && o.weight >= 1))
        throw std::invalid_argument(who + "the weight must be finite and at least 1 (got " + std::to_string(o.weight) + ")");
    if (std::isnan(o.cost_bound))
        throw std::invalid_argument(who + "the cost bound is NaN");
    if (!astar && o.weight != 1)
        throw std::invalid_argument(who + "a weight applies to A* only");
    if (!astar && o.cost_bound != std::numeric_limits<double>::infinity())
        throw std::invalid_argument(who + "a cost bound applies to A* only");
    if (o.expansion_batch == 0 ||
        (o.expansion_batch != 1 && std::string_view(algorithm) != "astar_eager" && std::string_view(algorithm) != "gbfs_eager"))
        throw std::invalid_argument(who + "expansion_batch must be positive, and above 1 only for eager A* and eager GBFS");
    if (o.queue == BestFirstOptions::Queue::Bucket && o.weight != std::floor(o.weight))
        throw std::invalid_argument(who + "a bucket queue needs an integral weight (use the heap or the automatic queue)");
}

Context::~Context()
{
    if (h)
        h->set_interrupt({});
}

f64 Context::evaluate(StateView s)
{
    ++r.evaluations;
    if (o.control.goal.kind == GoalSpec::Kind::AnyOf)
        return h->evaluate(s, o.control.goal.goals);
    return h->evaluate(s);
}

f64 Context::evaluate(StateView s, const Nodes& nodes, u32 id)
{
    if (!path_dependent)
        return evaluate(s);
    ++r.evaluations;
    return h->evaluate(s, nodes.path_of(id));
}

void Context::evaluate(std::span<const StateView> states, std::span<f64> out)
{
    r.evaluations += states.size();
    if (o.control.goal.kind == GoalSpec::Kind::AnyOf)
    {
        for (usize i = 0; i < states.size(); ++i)
            out[i] = h->evaluate(states[i], o.control.goal.goals);
        return;
    }
    h->evaluate_batch(states, out);
}

void Context::evaluate_fresh(const Transitions& tr, bool stop_at_goal, bool goals_too)
{
    m_batch.clear();
    m_batch_index.clear();
    fresh_goal.assign(tr.size(), 0);
    fresh_h.assign(tr.size(), 0);
    for (usize i = 0; i < tr.size(); ++i)
    {
        const Transitions::T& t = tr[i];
        if (!t.fresh)
            continue;
        const StateView v = tr.view(t);
        const bool goal = is_goal(v);
        fresh_goal[i] = goal;
        if (!goal || goals_too)
        {
            m_batch.push_back(v);
            m_batch_index.push_back(static_cast<u32>(i));
        }
        if (goal && stop_at_goal)
            break;
    }
    if (m_batch.empty())
        return;
    m_batch_h.resize(m_batch.size());
    evaluate(m_batch, m_batch_h);
    for (usize j = 0; j < m_batch.size(); ++j)
        fresh_h[m_batch_index[j]] = m_batch_h[j];
}

bool Context::is_goal(StateView s)
{
    const GoalSpec& g = o.control.goal;
    switch (g.kind)
    {
        case GoalSpec::Kind::Task: return succ.is_goal(s);
        case GoalSpec::Kind::AnyOf:
            if (goal_view)
                succ.prepare(s);
            for (const GoalSpec::AtomGoal& a : g.goals)
                if (holds(a, succ, s))
                    return true;
            return false;
        case GoalSpec::Kind::Custom: return g.test(s);
    }
    return false;
}

bool Context::unsolvable() const
{
    return o.control.goal.kind == GoalSpec::Kind::Task && task.compiled().goal.unsatisfiable;
}

void Context::begin_search()
{
    m_search_t0 = Clock::now();
    r.setup_seconds = std::chrono::duration<double>(m_search_t0 - m_t0).count();
    m_next_progress = std::max<u64>(1, o.control.progress_interval);
    if (obs)
        obs->on_start(start.view());
}

bool Context::keep_going()
{
    const Budget& b = o.control.budget;
    if (r.stats.expanded >= b.max_expanded)
    {
        r.status = SearchStatus::OutOfStates;
        return false;
    }
    if ((m_tick++ & 7) == 0 && !check_time_and_token())
        return false;
    if (!check_memory())
        return false;
    if (obs && r.stats.expanded >= m_next_progress)
    {
        m_next_progress = r.stats.expanded + std::max<u64>(1, o.control.progress_interval);
        r.stats.seconds = seconds_since(m_search_t0);
        if (!obs->on_progress(r.stats))
        {
            r.status = SearchStatus::Cancelled;
            return false;
        }
    }
    return true;
}

bool Context::check_time_and_token()
{
    if (m_timed && Clock::now() >= m_deadline)
    {
        r.status = SearchStatus::OutOfTime;
        return false;
    }
    if (o.control.cancel.requested())
    {
        r.status = SearchStatus::Cancelled;
        return false;
    }
    return true;
}

bool Context::check_memory()
{
    const u64 limit = o.control.budget.max_bytes;
    if (limit == std::numeric_limits<u64>::max())
        return true;
    if (!held)
        throw std::logic_error("mymyr " + r.algorithm + ": the search does not measure its memory (max_bytes)");
    if (held() + buffer_bytes() < limit)
        return true;
    r.status = SearchStatus::OutOfMemory;
    return false;
}

void Context::solved(const Nodes& nodes, u32 id, StateView goal, bool cheapest)
{
    solved(nodes.plan(id, succ), nodes.g[id], goal, cheapest);
}

void Context::solved(std::vector<Action> plan, f64 g, StateView goal, bool cheapest)
{
    r.status = SearchStatus::Solved;
    r.plan = std::move(plan);
    r.cost = g;
    r.goal_state = State(goal);
    if (!cheapest || costs->unit())
        return;
    // Plan extraction: between two consecutive states of the path the action that gives the successor
    // the lowest metric value is taken.
    r.cost = heuristics::plan_metric(succ, *costs, start, g0, r.plan);
}

void Context::finish(u64 states, u64 bytes)
{
    r.stats.states = states;
    r.stats.seconds = seconds_since(m_search_t0);
    r.stats.memory_bytes = bytes + buffer_bytes();
    if (h)
        r.heuristic = h->stats();
    if (r.status != SearchStatus::Solved)
    {
        r.plan.clear();
        r.cost = 0;
        r.goal_state.reset();
    }
    if (obs)
    {
        if (r.status == SearchStatus::Solved)
            obs->on_solution(r.plan, r.cost);
        obs->on_end(r.status, r.stats);
    }
}

bool use_buckets(const Context& c)
{
    switch (c.o.queue)
    {
        case BestFirstOptions::Queue::Bucket: return true;
        case BestFirstOptions::Queue::Heap: return false;
        case BestFirstOptions::Queue::Auto: break;
    }
    // Buckets pay off when g - g0 and h are small integers: integral constant action costs of at most 64 (the
    // heuristics then produce integers too: unit costs count actions, real costs sum the same integral costs) and an
    // integral weight, which keeps g + weight * h integral. Any other key (a caller's evaluator, a decreasing cost, a
    // deep search) moves the queue into a heap without changing the order of pops.
    const heuristics::ActionCosts& k = *c.costs;
    return k.integral() && k.max_constant() >= 0 && k.max_constant() <= 64 && c.weight == std::floor(c.weight);
}

BestFirstOptions::Store store_kind(const Context& c)
{
    if (c.o.store != BestFirstOptions::Store::Auto)
        return c.o.store;
    // Flat for W <= 8 words, Chunked above (the width: frozen W, else the width lazy slots may grow to)
    const Task& t = c.task;
    const u32 w = t.atoms().frozen() ? t.words() : t.max_words();
    return w <= 8 ? BestFirstOptions::Store::Flat : BestFirstOptions::Store::Chunked;
}
}  // namespace mymyr::search::bf
