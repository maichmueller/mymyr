#pragma once
// Monte Carlo tree search of one start state with the values and the policy of a caller's function (mymyr.rl.TreeSearch):
// Gumbel MuZero (Danihelka, Guez, Schrittwieser, Silver, "Policy improvement by planning with Gumbel", ICLR 2022), with
// Gumbel noise and sequential halving at the root and the deterministic choice of equation 14 below it, over the ragged
// action sets of the states. This header is for host and device code: what a search does with its arrays is here, once;
// an engine expands the states and hands the rows and the function's values to it.
//
// A search has a tree of nodes, one per simulation and the root, and a store of edges, the successors of its expanded
// nodes. A step of a running search is
//
//   Tree::select()   walk from the root to an edge without a node, or back the value of a leaf of the tree up
//   (expand the state of that edge, call the function for the successors)
//   Tree::insert()   the node of that edge, its edges, and the backup of its value
//
// and a search whose root has no edges yet asks for the root in place of an edge.
//
// Equal results. Only +, -, *, / and comparisons of IEEE numbers are used, without fused operations (compile the host
// with -ffp-contract=off and CUDA with --fmad=false), and exp and log are the polynomials below. Every sum over the
// edges of a node is a sum of integers (fixed point), and everything else over them is a minimum, a maximum or an
// argmax that takes the first of equal entries, so no result depends on the order in which the edges are read: any
// number of threads may share a node's edges, which is what the lanes of select() and insert() do (OneLane on the host,
// a warp on a device). The sum of the returns of a node is a float sum in the order of the
// simulations, which one search runs one after the other.

#include "mymyr/core/types.hpp"
#include "mymyr/rl/batch_search_layout.hpp"
#include "mymyr/rl/rng.hpp"

namespace mymyr::rl::tree_search
{
// ------------------------------------------------------------------------------------------------ elementary functions

inline constexpr f64 k_ln2_high = 6.93147180369123816490e-01;  // ln 2 in two parts, the first with 20 zero bits
inline constexpr f64 k_ln2_low = 1.90821492927058770002e-10;
inline constexpr f64 k_inverse_ln2 = 1.44269504088896338700e+00;

[[nodiscard]] MYMYR_HD_HOT f64 infinity() { return __builtin_bit_cast(f64, u64{0x7FF0000000000000ull}); }

/// e^x, to a few units in the last place. 0 below -708, +inf above 709.
[[nodiscard]] MYMYR_HD f64 det_exp(f64 x)
{
    if (x != x)
        return x;
    if (x < -708.0)
        return 0.0;
    if (x > 709.0)
        return infinity();
    const i64 k = static_cast<i64>(x * k_inverse_ln2 + (x < 0 ? -0.5 : 0.5));
    const f64 r = (x - static_cast<f64>(k) * k_ln2_high) - static_cast<f64>(k) * k_ln2_low;  // |r| <= ln(2) / 2
    // Taylor series to r^13 / 13!
    f64 p = 1.0 / 6227020800.0;
    p = p * r + 1.0 / 479001600.0;
    p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    // times 2^k, in two factors where 2^k alone is no normal number
    const i64 half = k / 2;
    const f64 a = __builtin_bit_cast(f64, static_cast<u64>(1023 + half) << 52);
    const f64 b = __builtin_bit_cast(f64, static_cast<u64>(1023 + (k - half)) << 52);
    return (p * a) * b;
}

/// The natural logarithm of a positive normal number.
[[nodiscard]] MYMYR_HD f64 det_log(f64 x)
{
    const u64 bits = __builtin_bit_cast(u64, x);
    i64 e = static_cast<i64>(bits >> 52) - 1023;
    f64 m = __builtin_bit_cast(f64, (bits & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull);  // [1, 2)
    if (m > 1.41421356237309504880)
    {
        m *= 0.5;
        ++e;
    }
    // log m = 2 atanh(s) with s = (m - 1) / (m + 1), |s| < 0.172
    const f64 s = (m - 1.0) / (m + 1.0), z = s * s;
    f64 p = 1.0 / 21.0;
    p = p * z + 1.0 / 19.0;
    p = p * z + 1.0 / 17.0;
    p = p * z + 1.0 / 15.0;
    p = p * z + 1.0 / 13.0;
    p = p * z + 1.0 / 11.0;
    p = p * z + 1.0 / 9.0;
    p = p * z + 1.0 / 7.0;
    p = p * z + 1.0 / 5.0;
    p = p * z + 1.0 / 3.0;
    const f64 log_m = 2.0 * (s + s * z * p);
    return static_cast<f64>(e) * k_ln2_high + (static_cast<f64>(e) * k_ln2_low + log_m);
}

// ------------------------------------------------------------------------------------------------ draws

/// The Gumbel(0) noise of action `action` of a root at (seed, env, draw): -log(-log(u)) with u in (0, 1) from the first
/// 52 bits of the Philox block of counter (draw lo, draw hi, env, rng::k_tree + 256 * action): every action of every
/// draw has a block of its own.
[[nodiscard]] MYMYR_HD f64 gumbel(u64 seed, u64 env, u64 draw, u32 action)
{
    const u64 bits = rng::bits64(seed, env, draw, rng::k_tree + (action << 8));
    const f64 u = (static_cast<f64>(bits >> 12) + 0.5) * 0x1p-52;
    return -det_log(-det_log(u));
}

// ------------------------------------------------------------------------------------------------ sequential halving

/// The number of visits that the root's edge of simulation `t` (0-based) has, for `m` considered actions and a budget of
/// `simulations` (the schedule of sequential halving of mctx, Algorithm 2 of the paper).
[[nodiscard]] MYMYR_HD u32 considered_visits(u32 m, u32 simulations, u32 t)
{
    if (m <= 1)
        return t;
    u32 rounds = 0;  // ceil(log2 m)
    while ((u64{1} << rounds) < m)
        ++rounds;
    u64 left = t;
    u32 visits = 0;
    for (u32 k = m;; k = k / 2 > 2 ? k / 2 : 2)
    {
        const u64 share = u64{simulations} / (u64{rounds} * k);
        const u64 extra = share > 1 ? share : 1;
        const u64 phase = extra * k;
        if (left < phase)
            return visits + static_cast<u32>(left / k);
        left -= phase;
        visits += static_cast<u32>(extra);
    }
}

// ------------------------------------------------------------------------------------------------ lanes

/// The threads that share the edges of one node: lane l reads the edges l, l + width, l + 2 width, ..., reduce() joins
/// what the lanes hold (the same on every lane afterwards), and sync() waits for all of them. This is one thread.
struct OneLane
{
    [[nodiscard]] MYMYR_HD static constexpr u32 lane() { return 0; }
    [[nodiscard]] MYMYR_HD static constexpr u32 width() { return 1; }
    template<class T>
    [[nodiscard]] MYMYR_HD static T reduce(const T& x)
    {
        return x;
    }
    MYMYR_HD static void sync() {}
};

// What a lane holds of the sums, extrema and argmaxes over edges; join() does not depend on the order of its sides.

struct EdgeExtrema
{
    f64 least = __builtin_bit_cast(f64, u64{0x7FF0000000000000ull});  // of q over the visited edges
    f64 most = __builtin_bit_cast(f64, u64{0xFFF0000000000000ull});
    f64 prior = __builtin_bit_cast(f64, u64{0xFFF0000000000000ull});  // the largest logit of a visited edge
    f64 top_logit = __builtin_bit_cast(f64, u64{0xFFF0000000000000ull});
    u32 visits = 0, max_visits = 0, selectable = 0, unvisited = 0;

    [[nodiscard]] MYMYR_HD EdgeExtrema join(const EdgeExtrema& o) const
    {
        return {o.least < least ? o.least : least,
                o.most > most ? o.most : most,
                o.prior > prior ? o.prior : prior,
                o.top_logit > top_logit ? o.top_logit : top_logit,
                visits + o.visits,
                o.max_visits > max_visits ? o.max_visits : max_visits,
                selectable + o.selectable,
                unvisited | o.unvisited};
    }
};

struct PriorSums
{
    u64 weight = 0, high = 0, low = 0;
    [[nodiscard]] MYMYR_HD PriorSums join(const PriorSums& o) const
    {
        return {weight + o.weight, high + o.high, low + o.low};
    }
};

struct Largest
{
    f64 value;
    [[nodiscard]] MYMYR_HD Largest join(const Largest& o) const { return {o.value > value ? o.value : value}; }
};

struct Sum
{
    u64 value;
    [[nodiscard]] MYMYR_HD Sum join(const Sum& o) const { return {value + o.value}; }
};

/// The best edge: the matching ones before the others, then the larger score, then the first.
struct Best
{
    f64 score;
    u32 edge, matched;
    [[nodiscard]] MYMYR_HD Best join(const Best& o) const
    {
        const bool other = o.matched > matched ||
                           (o.matched == matched && (o.score > score || (o.score == score && o.edge < edge)));
        return other ? o : *this;
    }
};

// ------------------------------------------------------------------------------------------------ the options

/// Fixed point of the sums over edges: the priors of visited edges, their values as shares of the range, and the terms
/// of a softmax. A sum of at most k_max_edges terms below 2^40 fits 64 bits.
inline constexpr f64 k_prior_one = 0x1p32, k_share_one = 0x1p31, k_term_one = 0x1p40;
inline constexpr u32 k_max_edges = u32{1} << 23;

/// Two values of q count as equal for a node when they differ by at most this share of the larger magnitude, as in
/// mymyr.rl.segment_improve: rounding must not be scaled up to a preference. An exponent e: the share is 2^-e, e = 16,
/// or the last place of the half precision type of the function's values (10 for float16, 7 for bfloat16).
inline constexpr u32 k_flat_exponent = 16;

/// The control words of a tree search: words of batch_search::Control that a tree has a use of its own for. k_status,
/// k_nodes, k_goal_node, k_batch_take, k_batch_begin, k_fail_next and k_reason mean what they mean there.
namespace control
{
inline constexpr u32 k_edges = batch_search::k_frontier_count;       // edges stored
inline constexpr u32 k_simulations = batch_search::k_frontier_next;  // simulations backed up
inline constexpr u32 k_leaf_edge = batch_search::k_pending;          // i32: what waits for insert()
inline constexpr u32 k_leaf_node = batch_search::k_expanded;         // the node of that edge
inline constexpr u32 k_flat = batch_search::k_generated;             // the exponent of the flat range
}  // namespace control

/// What waits for insert() (control::k_leaf_edge): an edge, the root, or nothing.
inline constexpr i32 k_root_leaf = -1, k_no_leaf = -2;

/// The bits of a node's flags.
inline constexpr u8 k_terminal = 1;   // a goal: its value is 0
inline constexpr u8 k_dead = 2;       // no successor: its value is 0 (the dead end's reward is its edge's)
inline constexpr u8 k_stuck = 4;      // every action has probability 0: a leaf with the network's value
inline constexpr u8 k_root_goal = 8;  // the start satisfies the goal
/// The bits of an edge's flags.
inline constexpr u8 k_edge_goal = 1;    // the successor satisfies the goal
inline constexpr u8 k_edge_masked = 2;  // probability 0: a logit of -inf, or a state of the path

/// The root's statistics of one node (equations 8, 10, 11 and 33 of the paper).
struct Stats
{
    f64 mixed = 0;      // v_mix, the completed value of an edge without a visit
    f64 low = 0;        // the smallest completed value
    f64 span = 0;       // the range of the completed values
    f64 scale = 0;      // (visit_offset + the largest visit count) * value_scale
    f64 top_logit = 0;  // the largest logit
    f64 top = 0;        // the largest logit + sigma(completed q)
    u64 terms = 0;      // the softmax of those: the sum of exp(x - top) in units of 2^-40
    u32 visits = 0;     // the sum of the visit counts
    u32 most = 0;       // the largest visit count
    u32 selectable = 0;  // edges of nonzero probability
    bool flat = false;   // the completed values count as equal
};

/// One search of a batch: its arrays, BatchSearchArrays of a configuration of a tree.
struct Tree
{
    const Params& p;
    const BatchSearchArrays& a;
    u32 b;

    [[nodiscard]] MYMYR_HD u32& word(u32 w) const { return a.control[usize{b} * batch_search::k_control_words + w]; }
    [[nodiscard]] MYMYR_HD bool running() const
    {
        return word(batch_search::k_status) == batch_search::k_running_status;
    }
    [[nodiscard]] MYMYR_HD i32 leaf() const { return static_cast<i32>(word(control::k_leaf_edge)); }
    MYMYR_HD void set_leaf(i32 edge) const { word(control::k_leaf_edge) = static_cast<u32>(edge); }

    [[nodiscard]] MYMYR_HD usize node_at(u32 node) const { return usize{b} * p.max_nodes + node; }
    [[nodiscard]] MYMYR_HD usize edge_at(u32 edge) const { return usize{b} * p.max_edges + edge; }
    [[nodiscard]] MYMYR_HD u64* node_row(u32 node) const { return a.states + node_at(node) * p.row_words; }
    [[nodiscard]] MYMYR_HD u64* edge_row(u32 edge) const { return a.edge_states + edge_at(edge) * p.row_words; }

    MYMYR_HD void finish(search::SearchStatus s) const
    {
        word(batch_search::k_status) = batch_search::status_code(s);
        set_leaf(k_no_leaf);
    }
    MYMYR_HD void fail(batch_search::Failure why) const
    {
        word(batch_search::k_reason) = static_cast<u32>(why);
        finish(search::SearchStatus::Failed);
    }
    /// The end of a search whose simulations are done.
    MYMYR_HD void end() const
    {
        finish(static_cast<i32>(word(batch_search::k_goal_node)) >= 0 ? search::SearchStatus::Solved
                                                                        : search::SearchStatus::Exhausted);
    }

    // ---------------------------------------------------------------------------------------- the edges of a node

    [[nodiscard]] MYMYR_HD bool selectable(u32 e) const { return !(a.edge_flags[edge_at(e)] & k_edge_masked); }
    [[nodiscard]] MYMYR_HD u32 visits(u32 e) const
    {
        const i32 child = a.edge_child[edge_at(e)];
        return child < 0 ? 0 : static_cast<u32>(a.visits[node_at(static_cast<u32>(child))]);
    }
    /// q of a visited edge: the reward plus gamma times the mean of the child's returns.
    [[nodiscard]] MYMYR_HD f64 q(u32 e) const
    {
        const usize n = node_at(static_cast<u32>(a.edge_child[edge_at(e)]));
        return a.reward[n] + p.gamma * (a.returns[n] / static_cast<f64>(a.visits[n]));
    }
    [[nodiscard]] MYMYR_HD f64 logit(u32 e) const { return static_cast<f64>(a.edge_logit[edge_at(e)]); }
    /// The completed value (equation 10).
    [[nodiscard]] MYMYR_HD f64 completed(u32 e, const Stats& s) const { return visits(e) ? q(e) : s.mixed; }
    /// sigma of the completed value (equation 8).
    [[nodiscard]] MYMYR_HD f64 sigma(u32 e, const Stats& s) const
    {
        return s.flat ? 0.0 : (completed(e, s) - s.low) / s.span * s.scale;
    }
    /// The improved policy of an edge (equation 11); 0 for one of probability 0.
    [[nodiscard]] MYMYR_HD f64 improved(u32 e, const Stats& s) const
    {
        if (!selectable(e))
            return 0.0;
        return det_exp(logit(e) + sigma(e, s) - s.top) / (static_cast<f64>(s.terms) / k_term_one);
    }

    template<class Lanes = OneLane>
    [[nodiscard]] MYMYR_HD Stats stats(u32 node, const Lanes& lanes = {}) const
    {
        const usize n = node_at(node);
        const u32 first = static_cast<u32>(a.first_edge[n]), last = first + static_cast<u32>(a.num_edges[n]);
        const u32 begin = first + lanes.lane(), step = lanes.width();
        EdgeExtrema x;
        for (u32 e = begin; e < last; e += step)
        {
            if (!selectable(e))
                continue;
            ++x.selectable;
            if (logit(e) > x.top_logit)
                x.top_logit = logit(e);
            const u32 count = visits(e);
            if (!count)
            {
                x.unvisited = 1;
                continue;
            }
            x.visits += count;
            if (count > x.max_visits)
                x.max_visits = count;
            const f64 value = q(e);
            x.least = value < x.least ? value : x.least;
            x.most = value > x.most ? value : x.most;
            x.prior = logit(e) > x.prior ? logit(e) : x.prior;
        }
        x = lanes.reduce(x);
        Stats s;
        s.top_logit = x.top_logit;
        s.visits = x.visits;
        s.most = x.max_visits;
        s.selectable = x.selectable;
        const f64 least = x.least, most = x.most, prior = x.prior;
        const bool unvisited = x.unvisited != 0;
        const f64 raw = static_cast<f64>(a.raw_value[n]);
        s.mixed = raw;
        if (s.visits)
        {
            // the mean q of the visited edges weighted by their priors, as a distance from the smallest; a product of a
            // prior and a share is below 2^64, and its halves are summed apart
            const f64 range = most - least;
            PriorSums sums;
            for (u32 e = begin; e < last; e += step)
            {
                if (!selectable(e) || !visits(e))
                    continue;
                const u64 w = static_cast<u64>(det_exp(logit(e) - prior) * k_prior_one);
                const u64 share = range > 0 ? static_cast<u64>((q(e) - least) / range * k_share_one) : 0;
                const u64 product = w * share;
                sums.weight += w;
                sums.high += product >> 32;
                sums.low += product & 0xFFFFFFFFull;
            }
            sums = lanes.reduce(sums);
            const f64 sum = static_cast<f64>(sums.high) * 0x1p32 + static_cast<f64>(sums.low);
            const f64 mean = least + sum / static_cast<f64>(sums.weight) / k_share_one * range;
            const f64 total = static_cast<f64>(s.visits);
            s.mixed = (raw + total * mean) / (1.0 + total);
        }
        f64 high = most;
        s.low = least;
        if (unvisited)
        {
            s.low = s.mixed < s.low ? s.mixed : s.low;
            high = s.mixed > high ? s.mixed : high;
        }
        if (!s.selectable)
            return s;
        s.span = high - s.low;
        const f64 lower = s.low < 0 ? -s.low : s.low, upper = high < 0 ? -high : high;
        const f64 share = __builtin_bit_cast(f64, u64{1023 - word(control::k_flat)} << 52);  // 2^-exponent
        s.flat = !(s.span > share * (lower > upper ? lower : upper));
        s.scale = (p.visit_offset + static_cast<f64>(s.most)) * p.value_scale;
        Largest top{-infinity()};
        for (u32 e = begin; e < last; e += step)
        {
            if (!selectable(e))
                continue;
            const f64 y = logit(e) + sigma(e, s);
            top.value = y > top.value ? y : top.value;
        }
        s.top = lanes.reduce(top).value;
        Sum terms{0};
        for (u32 e = begin; e < last; e += step)
            if (selectable(e))
                terms.value += static_cast<u64>(det_exp(logit(e) + sigma(e, s) - s.top) * k_term_one);
        s.terms = lanes.reduce(terms).value;
        return s;
    }

    /// The root's rule: the edge with the largest g + logit + sigma(completed q) among those with `count` visits
    /// (any with another number of visits if there is none).
    template<class Lanes = OneLane>
    [[nodiscard]] MYMYR_HD u32 best_root_edge(const Stats& s, u32 count, const Lanes& lanes = {}) const
    {
        const u32 first = static_cast<u32>(a.first_edge[node_at(0)]);
        const u32 last = first + static_cast<u32>(a.num_edges[node_at(0)]);
        Best best{-infinity(), first, 0};
        for (u32 e = first + lanes.lane(); e < last; e += lanes.width())
        {
            if (!selectable(e))
                continue;
            const u32 match = visits(e) == count;
            const f64 x = a.edge_gumbel[edge_at(e)] + (logit(e) - s.top_logit) + sigma(e, s);
            if (match > best.matched || (match == best.matched && x > best.score))
                best = {x, e, match};
        }
        return lanes.reduce(best).edge;
    }

    /// The choice below the root (equation 14): the largest improved policy minus the share of the visits.
    template<class Lanes = OneLane>
    [[nodiscard]] MYMYR_HD u32 best_interior_edge(u32 node, const Stats& s, const Lanes& lanes = {}) const
    {
        const usize n = node_at(node);
        const u32 first = static_cast<u32>(a.first_edge[n]), last = first + static_cast<u32>(a.num_edges[n]);
        Best best{-infinity(), first, 0};
        const f64 total = 1.0 + static_cast<f64>(s.visits);
        for (u32 e = first + lanes.lane(); e < last; e += lanes.width())
        {
            if (!selectable(e))
                continue;
            const f64 x = improved(e, s) - static_cast<f64>(visits(e)) / total;
            if (x > best.score)
                best = {x, e, 0};
        }
        return lanes.reduce(best).edge;
    }

    // ---------------------------------------------------------------------------------------- the steps

    /// Adds the return `value` of the node `node` to it and, discounted and with the rewards of the edges, to every node
    /// above it. False where that walk does not end within max_nodes nodes, as every walk up a tree does.
    [[nodiscard]] MYMYR_HD bool backup(u32 node, f64 value) const
    {
        u32 length = 0;
        for (i32 v = static_cast<i32>(node); v >= 0;)
        {
            if (length++ == p.max_nodes)
                return false;
            const usize n = node_at(static_cast<u32>(v));
            ++a.visits[n];
            a.returns[n] += value;
            value = a.reward[n] + p.gamma * value;
            v = a.parent[n];
        }
        return true;
    }

    /// Counts a simulation that was backed up; the last one ends the search.
    MYMYR_HD void simulated() const
    {
        if (++word(control::k_simulations) >= p.simulations)
            end();
    }

    /// A node for `edge` of node `parent`, without edges of its own.
    [[nodiscard]] MYMYR_HD u32 add_node(u32 parent, u32 edge) const
    {
        const u32 node = word(batch_search::k_nodes)++;
        const usize n = node_at(node), e = edge_at(edge);
        const u64* row = edge_row(edge);
        for (u32 w = 0; w < p.row_words; ++w)
            node_row(node)[w] = row[w];
        a.node_hash[n] = batch_search::row_hash(row, p.row_words);
        a.parent[n] = static_cast<i32>(parent);
        a.node_edge[n] = static_cast<i32>(edge);
        a.index[n] = static_cast<i32>(edge) - a.first_edge[node_at(parent)];
        a.schema[n] = a.edge_schema[e];
        for (u32 i = 0; i < p.label_width; ++i)
            a.binding[n * p.label_width + i] = a.edge_binding[e * p.label_width + i];
        a.depth[n] = a.depth[node_at(parent)] + 1;
        a.reward[n] = a.edge_reward[e];
        a.first_edge[n] = static_cast<i32>(word(control::k_edges));
        a.edge_child[e] = static_cast<i32>(node);
        return node;
    }

    /// One simulation of a running search whose root has its edges and that waits for no insert(): walks from the root
    /// to an edge without a node, which then waits (leaf()), or ends at a leaf of the tree, whose value is backed up: a
    /// goal (a goal successor becomes its node here, without the function), a dead end, a node whose actions all have
    /// probability 0 or one of depth max_depth. Every walk over the links of the nodes is bounded by max_nodes, so a
    /// search whose arrays hold no tree fails (Failure::Inconsistent) instead of walking for ever.
    template<class Lanes = OneLane>
    MYMYR_HD void select(const Lanes& lanes = {}) const
    {
        u32 node = 0;
        for (u32 length = 0; length < p.max_nodes; ++length)
        {
            const Stats s = stats(node, lanes);
            const u32 edge =
                node == 0 ? best_root_edge(s,
                                           considered_visits(p.considered < s.selectable ? p.considered : s.selectable,
                                                             p.simulations, word(control::k_simulations)),
                                           lanes)
                          : best_interior_edge(node, s, lanes);
            const i32 child = a.edge_child[edge_at(edge)];
            if (child < 0)
            {
                const bool to_goal = a.edge_flags[edge_at(edge)] & k_edge_goal;
                lanes.sync();  // the walk has read what it needs: one lane writes its end
                if (lanes.lane() != 0)
                    return;
                if (!to_goal)
                {
                    word(control::k_leaf_node) = node;
                    set_leaf(static_cast<i32>(edge));
                    return;
                }
                const u32 goal = add_node(node, edge);
                a.flags[node_at(goal)] = k_terminal;
                if (static_cast<i32>(word(batch_search::k_goal_node)) < 0)
                    word(batch_search::k_goal_node) = goal;
                if (!backup(goal, 0.0))
                    return fail(batch_search::Failure::Inconsistent);
                return simulated();
            }
            node = static_cast<u32>(child);
            const usize n = node_at(node);
            const u8 flags = a.flags[n];
            const bool over = flags & (k_terminal | k_dead);
            if (!over && !(flags & k_stuck) && static_cast<u32>(a.depth[n]) < p.max_depth)
                continue;
            lanes.sync();
            if (lanes.lane() != 0)
                return;
            if (!backup(node, over ? 0.0 : static_cast<f64>(a.raw_value[n])))
                return fail(batch_search::Failure::Inconsistent);
            return simulated();
        }
        lanes.sync();
        if (lanes.lane() == 0)
            fail(batch_search::Failure::Inconsistent);
    }

    /// Whether the state `row` of hash h is that of `node` or of a node above it.
    [[nodiscard]] MYMYR_HD bool on_path(u32 node, const u64* row, u64 h) const
    {
        u32 length = 0;  // bounded as in backup(), which then fails the search
        for (i32 v = static_cast<i32>(node); v >= 0 && length < p.max_nodes;
             v = a.parent[node_at(static_cast<u32>(v))], ++length)
        {
            if (a.node_hash[node_at(static_cast<u32>(v))] != h)
                continue;
            const u64* other = node_row(static_cast<u32>(v));
            u32 w = 0;
            while (w < p.row_words && other[w] == row[w])
                ++w;
            if (w == p.row_words)
                return true;
        }
        return false;
    }

    /// A start that satisfies the goal has its answer. It keeps the number of its successors, the actions of the result
    /// (all 0 there), and stores none of them, so neither `max_edges` nor the rows of a step apply to it.
    MYMYR_HD void end_goal_start(u32 count) const
    {
        a.first_edge[node_at(0)] = 0;
        a.num_edges[node_at(0)] = static_cast<i32>(count);
        finish(search::SearchStatus::Solved);
    }

    /// What waits (leaf()), expanded: its `count` successors are the rows [first, first + count) of an expansion, the
    /// function's `logits` of them [first + count) and its `value` of the state. `rows` gives goal(r), whether row r
    /// satisfies the search's goal, and cost(r), the cost of the action of row r (asked for only with a cost weight).
    /// The root: seed, env and draw give its noise (none without `noise`). A node of depth max_depth is never searched
    /// below and keeps no edges.
    template<class Rows, class Lanes = OneLane>
    MYMYR_HD void insert(u32 first, u32 count, const f32* logits, f32 value, const Rows& rows,
                         const Lanes& lanes = {}) const
    {
        const i32 waiting = leaf();
        const bool root = waiting == k_root_leaf;
        const u32 lane = lanes.lane(), width = lanes.width();
        if (root && (a.flags[node_at(0)] & k_root_goal))
        {
            lanes.sync();
            if (lane == 0)
                end_goal_start(count);
            return;
        }
        const bool cut = !root && static_cast<u32>(a.depth[node_at(word(control::k_leaf_node))]) + 1 >= p.max_depth;
        const u32 stored = cut ? 0 : count;
        const u32 used = word(control::k_edges);
        if (stored > p.max_edges - used)
        {
            lanes.sync();
            if (lane != 0)
                return;
            if (root)
                return fail(batch_search::Failure::Edges);
            return finish(search::SearchStatus::OutOfStates);
        }
        const f32 top = static_cast<f32>(infinity());
        Sum bad{0};
        for (u32 i = lane; i < count; i += width)
            bad.value += !(logits[first + i] < top);  // NaN or +inf
        const bool refused = lanes.reduce(bad).value || (count && !(value - value == 0));
        // masked revisits rest on no loop paying, which a negative action cost can break
        Sum paying{0};
        if (!refused && p.mask_revisits && p.cost_weight != 0)
            for (u32 i = lane; i < stored; i += width)
                paying.value += logits[first + i] != -top &&
                                p.step_reward - p.cost_weight * rows.cost(first + i) > 0;
        const bool pays = lanes.reduce(paying).value != 0;
        if (refused || pays)
        {
            lanes.sync();
            if (lane == 0)
                fail(refused ? batch_search::Failure::Value : batch_search::Failure::NegativeCost);
            return;
        }
        const u32 parent = root ? 0 : word(control::k_leaf_node);
        const u32 node = root ? 0 : word(batch_search::k_nodes);
        const usize n = node_at(node);
        lanes.sync();
        if (lane == 0)
        {
            set_leaf(k_no_leaf);
            if (!root)
                static_cast<void>(add_node(parent, static_cast<u32>(waiting)));
            a.first_edge[n] = static_cast<i32>(used);
            a.num_edges[n] = static_cast<i32>(stored);
            word(control::k_edges) = used + stored;
        }
        lanes.sync();  // on_path reads the new node
        Sum open_edges{0};
        for (u32 i = lane; i < stored; i += width)
        {
            const u32 r = first + i, edge = used + i;
            const usize e = edge_at(edge);
            const u64* row = rows.row(r);
            for (u32 w = 0; w < p.row_words; ++w)
                edge_row(edge)[w] = row[w];
            a.edge_schema[e] = rows.schema(r);
            for (u32 k = 0; k < p.label_width; ++k)
                a.edge_binding[e * p.label_width + k] = rows.binding(r)[k];
            const bool goal = rows.goal(r);
            const f32 logit = logits[r];
            const bool masked = logit == -static_cast<f32>(infinity()) ||
                                (p.mask_revisits && on_path(node, row, batch_search::row_hash(row, p.row_words)));
            a.edge_logit[e] = logit;
            a.edge_reward[e] = p.step_reward + (goal ? p.goal_reward : 0.0) -
                               (p.cost_weight != 0 ? p.cost_weight * rows.cost(r) : 0.0);
            a.edge_child[e] = -1;
            a.edge_flags[e] = static_cast<u8>((goal ? k_edge_goal : 0) | (masked ? k_edge_masked : 0));
            if (root)
                a.edge_gumbel[e] = a.noise[b] ? gumbel(a.seeds[b], a.env_ids[b], a.draws[b], i) : 0.0;
            open_edges.value += !masked;
        }
        const u64 open = lanes.reduce(open_edges).value;
        lanes.sync();
        if (lane != 0)
            return;
        const bool dead = count == 0;
        a.raw_value[n] = dead ? 0.0f : value;
        if (dead)
            a.flags[n] = k_dead;
        else if (!open && !cut)
            a.flags[n] = k_stuck;
        if (root)
        {
            a.visits[n] = 1;
            a.returns[n] = static_cast<f64>(a.raw_value[n]);
            if (dead)
                return finish(search::SearchStatus::Unsolvable);
            if (!open || !p.simulations)
                return end();
            return;
        }
        if (dead)
            a.reward[n] += p.dead_end_reward;
        if (!backup(node, static_cast<f64>(a.raw_value[n])))
            return fail(batch_search::Failure::Inconsistent);
        simulated();
    }

    // ---------------------------------------------------------------------------------------- the result

    /// Whether the root's edges give a policy: not before the root is expanded, nor for a failed search.
    [[nodiscard]] MYMYR_HD bool answers() const
    {
        return word(batch_search::k_status) != batch_search::status_code(search::SearchStatus::Failed) &&
               !(a.flags[node_at(0)] & k_root_goal);
    }

    /// The result of the simulations so far: the chosen edge (its position among the root's successors, -1 without
    /// one), the value and the network's value of the root, and over the root's edges, if asked for, the improved
    /// policy, the visit counts and the completed values (0 for an edge of probability 0).
    /// Only the first `room` of the root's edges are written there.
    MYMYR_HD void result(i32& action, f32& value, f32& raw, f32* policy, i32* visit_counts, f32* values,
                         u32 room = ~u32{0}) const
    {
        const usize n = node_at(0);
        const u32 first = static_cast<u32>(a.first_edge[n]), count = static_cast<u32>(a.num_edges[n]);
        const bool dead = a.flags[n] & k_dead, goal = a.flags[n] & k_root_goal;
        action = -1;
        value = dead && !goal ? static_cast<f32>(p.dead_end_reward) : 0.0f;
        raw = a.raw_value[n];
        for (u32 i = 0; i < count && i < room; ++i)
        {
            policy[i] = 0;
            visit_counts[i] = 0;
            values[i] = 0;
        }
        if (!answers() || dead || !a.visits[n])
            return;
        const Stats s = stats(0);
        value = static_cast<f32>(s.mixed);
        if (!s.selectable)
            return;
        u32 most = 0;
        for (u32 i = 0; i < count; ++i)
        {
            const u32 e = first + i;
            if (!selectable(e))
                continue;
            if (i < room)
            {
                policy[i] = static_cast<f32>(improved(e, s));
                visit_counts[i] = static_cast<i32>(visits(e));
                values[i] = static_cast<f32>(completed(e, s));
            }
            most = visits(e) > most ? visits(e) : most;
        }
        action = static_cast<i32>(best_root_edge(s, most) - first);
    }
};
}  // namespace mymyr::rl::tree_search
