#include "probabilistic.hpp"

#include "diagnose.hpp"

#include <loki/details/pddl/parser.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string_view>

namespace mymyr::frontend::detail
{
using formalism::Fraction;

namespace
{
/// The spelling of "probabilistic" that loki reads: its grammar has a typo, which this finds out, so that a corrected
/// loki is read as well.
const std::string& loki_keyword()
{
    static const std::string keyword = []
    {
        try
        {
            loki::Parser parser("(define (domain d) (:requirements :strips :non-deterministic) (:predicates (p)) "
                                "(:action a :parameters () :precondition (and) :effect (probabilistic 1 (p))))",
                                "", loki::ParserOptions());
            return std::string("probabilistic");
        }
        catch (const std::exception&)
        {
            return std::string("probablistic");
        }
    }();
    return keyword;
}

bool is_choice(const Node& n) { return n.head() == "probabilistic" || n.head() == "probablistic"; }

/// A replacement of [begin, end) of the text; equal positions insert.
struct Edit
{
    size_t begin, end;
    std::string with;
};

/// The text with the edits applied. A replacement by nothing blanks the range, keeping its line breaks.
std::string with_edits(const std::string& text, std::vector<Edit> edits)
{
    std::ranges::stable_sort(edits, {}, &Edit::begin);
    std::string out;
    out.reserve(text.size() + 64);
    size_t at = 0;
    for (const Edit& e : edits)
    {
        out.append(text, at, e.begin - at);
        out += e.with;
        for (size_t i = e.begin; i < e.end; ++i)
            if (text[i] == '\n')
                out += '\n';
        at = e.end;
    }
    out.append(text, at, std::string::npos);
    return out;
}

[[noreturn]] void fail(const std::string& text, const std::string& path, size_t pos, std::string message)
{
    throw PddlError(std::move(message), path, line_of(text, pos), action_at(text, pos));
}

bool is_decimal_digit(char c) { return c >= '0' && c <= '9'; }

/// A PPDDL probability: "0.9", ".8", "1.", "1e-1" or "9/10", exactly. Nothing when `s` is no non-negative number or
/// its reduced terms exceed 2^63.
std::optional<Fraction> parse_number(std::string_view s)
{
    if (!s.empty() && s.front() == '+')
        s.remove_prefix(1);
    const auto integer = [](std::string_view digits) -> std::optional<u64>
    {
        u64 v = 0;
        const auto [p, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), v);
        if (digits.empty() || ec != std::errc{} || p != digits.data() + digits.size())
            return std::nullopt;
        return v;
    };
    if (const size_t slash = s.find('/'); slash != std::string_view::npos)
    {
        const auto n = integer(s.substr(0, slash)), d = integer(s.substr(slash + 1));
        if (!n || !d || *d == 0)
            return std::nullopt;
        return formalism::detail::reduced(*n, *d);
    }
    i64 exponent = 0;
    if (const size_t e = s.find('e'); e != std::string_view::npos)
    {
        std::string_view x = s.substr(e + 1);
        if (!x.empty() && x.front() == '+')
            x.remove_prefix(1);
        const auto [p, ec] = std::from_chars(x.data(), x.data() + x.size(), exponent);
        if (x.empty() || ec != std::errc{} || p != x.data() + x.size() || std::abs(exponent) > 1000)
            return std::nullopt;
        s = s.substr(0, e);
    }
    std::string digits;
    bool point = false;
    for (const char c : s)
    {
        if (c == '.' && !point)
            point = true;
        else if (is_decimal_digit(c))
        {
            digits += c;
            exponent -= point ? 1 : 0;
        }
        else
            return std::nullopt;
    }
    if (digits.empty())
        return std::nullopt;
    while (digits.size() > 1 && digits.back() == '0')
    {
        digits.pop_back();
        ++exponent;
    }
    digits.erase(0, std::min(digits.find_first_not_of('0'), digits.size() - 1));
    const auto mantissa = integer(digits);
    if (!mantissa)
        return std::nullopt;
    if (*mantissa == 0)
        return Fraction{};
    u128 n = *mantissa, d = 1;
    for (i64 k = 0; k < std::abs(exponent); ++k)
    {
        u128& x = exponent > 0 ? n : d;
        x *= 10;
        if (x > (u128{1} << 96))  // far beyond what reducing can bring into 63 bits
            return std::nullopt;
    }
    return formalism::detail::reduced(n, d);
}

/// The (define (domain ...) ...) of a text, if it has one.
const Node* domain_define(const std::vector<Node>& top)
{
    for (const Node& d : top)
        if (d.head() == "define" && d.list.size() > 1 && d.list[1].head() == "domain")
            return &d;
    return nullptr;
}

/// Where loki expects each section of a domain: :requirements, :types, :constants, :predicates, :functions,
/// :constraints, then the actions and the rest.
size_t section_rank(std::string_view head)
{
    constexpr std::array<std::string_view, 6> order{":requirements", ":types", ":constants",
                                                    ":predicates",   ":functions", ":constraints"};
    return static_cast<size_t>(std::ranges::find(order, head) - order.begin());
}

/// Whether a list inside `n` is a section of a domain: a parenthesis missing at the end of one section swallows the
/// next.
bool holds_section(const Node& n)
{
    return std::ranges::any_of(n.list, [](const Node& x)
                               { return (!x.list.empty() && x.head().starts_with(":") && section_rank(x.head()) < 6) ||
                                        x.head() == ":action" || x.head() == ":derived" || holds_section(x); });
}

/// Whether an effect changes (total-cost): an increase, decrease or assign of it.
bool changes_total_cost(const Node& n)
{
    const std::string_view head = n.head();
    if ((head == "increase" || head == "decrease" || head == "assign") && n.list.size() > 1 &&
        n.list[1].head() == "total-cost")
        return true;
    return std::ranges::any_of(n.list, changes_total_cost);
}

/// Whether an action changes (total-cost) in its effect.
bool uses_total_cost(const Node& action)
{
    for (size_t k = 1; k + 1 < action.list.size(); ++k)
        if (action.list[k].word == ":effect")
            return changes_total_cost(action.list[k + 1]);
    return false;
}

/// Whether a :predicates section has a predicate of that name.
bool names_predicate(const Node& define, std::string_view name)
{
    const auto named = [&](const Node& p) { return p.head() == name; };
    return std::ranges::any_of(define.list, [&](const Node& s)
                               { return s.head() == ":predicates" && std::ranges::any_of(s.list, named); });
}

/// Gives the actions that have no :parameters an empty list, declares (total-cost) if the actions use it and no
/// :functions section does, and closes a domain that a missing parenthesis left open
/// at the end of the file, if every section is closed. Nothing else is touched.
std::string complete(std::string text)
{
    const std::vector<Token> tk = tokenize(text);
    size_t i = 0;
    const std::vector<Node> top = nodes(tk, i, 0);
    const Node* define = domain_define(top);
    if (!define)
        return text;
    std::vector<Edit> edits;
    for (const Node& s : define->list)
        if (s.head() == ":action" && s.list.size() > 1)
        {
            bool parameters = false;
            for (size_t k = 2; k < s.list.size(); k += 2)
                parameters |= s.list[k].word == ":parameters";
            if (!parameters && !s.list[1].word.empty())
                edits.push_back({s.list[1].end, s.list[1].end, " :parameters ()"});
        }
    const auto cost = [](const Node& f) { return f.head() == "total-cost"; };
    const auto declares = [&](const Node& s) { return s.head() == ":functions" && std::ranges::any_of(s.list, cost); };
    if (std::ranges::any_of(define->list, [](const Node& s) { return s.head() == ":action" && uses_total_cost(s); }) &&
        std::ranges::none_of(define->list, declares) && !names_predicate(*define, "total-cost") &&
        define->list[1].end != std::string_view::npos)
    {
        const auto functions = std::ranges::find(define->list, std::string_view(":functions"), &Node::head);
        if (functions != define->list.end() && functions->end != std::string_view::npos)
            edits.push_back({functions->end - 1, functions->end - 1, " (total-cost) - number"});
        else
            edits.push_back({define->list[1].end, define->list[1].end, " (:functions (total-cost) - number)"});
    }
    const auto balance = std::ranges::count(tk, std::string_view("("), &Token::text) -
                         std::ranges::count(tk, std::string_view(")"), &Token::text);
    // only behind an action with an effect: after a :derived the parenthesis could close the rule or the domain
    const Node& last = define->list.back();
    const bool action_last =
        last.head() == ":action" && std::ranges::any_of(last.list, [](const Node& x) { return x.word == ":effect"; });
    if (balance == 1 && define == &top.back() && action_last &&
        std::ranges::none_of(define->list, [](const Node& s) { return holds_section(s); }))
        edits.push_back({text.size(), text.size(), "\n)"});
    return edits.empty() ? std::move(text) : with_edits(text, std::move(edits));
}

/// The sections of the domain in the order loki reads them, if they are not (`lines` then says, for each line of the
/// result, the line of the text it came from). Sections that occur twice are left as they are.
std::string in_order(std::string text, std::vector<u32>& lines)
{
    const std::vector<Token> tk = tokenize(text);
    size_t i = 0;
    const std::vector<Node> top = nodes(tk, i, 0);
    const Node* define = domain_define(top);
    if (!define || define->list.size() < 3)
        return text;
    std::vector<const Node*> slots;
    for (size_t k = 2; k < define->list.size(); ++k)
    {
        const Node& s = define->list[k];
        if (s.list.empty() || s.end == std::string_view::npos)
            return text;
        slots.push_back(&s);
    }
    std::vector<const Node*> sorted = slots;
    std::ranges::stable_sort(sorted, {}, [](const Node* s) { return section_rank(s->head()); });
    if (sorted == slots)
        return text;
    for (size_t k = 1; k < sorted.size(); ++k)
        if (const size_t r = section_rank(sorted[k]->head()); r < 6 && r == section_rank(sorted[k - 1]->head()))
            return text;
    std::vector<size_t> newline;
    for (size_t k = 0; k < text.size(); ++k)
        if (text[k] == '\n')
            newline.push_back(k);
    std::string out;
    out.reserve(text.size());
    lines.assign(1, 0);
    bool seen = false;  // the line being written has a character that is no space
    const auto emit = [&](size_t begin, size_t end)
    {
        u32 line = static_cast<u32>(std::ranges::lower_bound(newline, begin) - newline.begin()) + 1;
        for (size_t k = begin; k < end; ++k)
        {
            out += text[k];
            if (text[k] == '\n')
            {
                lines.back() = lines.back() != 0 ? lines.back() : line;
                lines.push_back(0);
                seen = false;
                ++line;
            }
            else if (!seen && text[k] != ' ' && text[k] != '\t' && text[k] != '\r')
            {
                lines.back() = line;
                seen = true;
            }
        }
    };
    const auto line_break = [&]  // a section is alone on its lines, so that each line has one source line
    {
        if (seen)
        {
            out += '\n';
            lines.push_back(0);
            seen = false;
        }
    };
    size_t at = 0;
    for (size_t k = 0; k < slots.size(); ++k)
    {
        emit(at, slots[k]->pos);
        line_break();
        emit(sorted[k]->pos, sorted[k]->end);
        line_break();
        at = slots[k]->end;
    }
    emit(at, text.size());
    if (lines.back() == 0)
        lines.back() = static_cast<u32>(newline.size()) + 1;
    return out;
}

bool is_reward(const Node& n) { return n.word == "reward" || (n.list.size() == 1 && n.list[0].word == "reward"); }

constexpr std::string_view k_rewards_hint = "; load with rewards=\"ignore\" to drop them (mymyr's environments set their "
                                            "own reward)";

/// Walks the effect of an action, writing its choices as loki reads them.
struct Effects
{
    const std::string &text, &path;
    bool ignore_rewards;
    bool ppddl;  // the domain is PPDDL: (increase (reward) ...) is its reward, not a numeric fluent of that name
    Choices& found;
    std::vector<Edit>& edits;

    void walk(const Node& n)
    {
        const std::string_view head = n.head();
        if (head == "and")
        {
            for (size_t i = 1; i < n.list.size(); ++i)
                walk(n.list[i]);
        }
        else if ((head == "when" || head == "forall") && n.list.size() == 3)
            walk(n.list[2]);
        else if (head == "oneof" && found.probabilistic)
            fail(text, path, n.pos, std::string(k_oneof));
        else if (is_choice(n))
            choice(n);
        else if (ppddl && (head == "increase" || head == "decrease") && n.list.size() == 3 && is_reward(n.list[1]) &&
                 n.end != std::string_view::npos)
        {
            if (!ignore_rewards)
                fail(text, path, n.pos,
                     "PPDDL rewards are not supported (" + std::string(head) + " (reward))" + std::string(k_rewards_hint));
            edits.push_back({n.pos, n.end, "(and)"});
        }
    }

    void choice(const Node& n)
    {
        edits.push_back({n.list[0].pos, n.list[0].end, loki_keyword()});
        Fraction sum;
        for (size_t i = 1; i < n.list.size(); i += 2)
        {
            const Node& p = n.list[i];
            if (p.word.empty())
                fail(text, path, p.pos, "a probability is a number; expressions are not PPDDL");
            if (i + 1 >= n.list.size())
                fail(text, path, p.pos, "expected an effect after the probability " + std::string(p.word));
            if (p.word.starts_with('-'))
                fail(text, path, p.pos, "negative probability " + std::string(p.word));
            const std::optional<Fraction> value = parse_number(p.word);
            if (!value)
                fail(text, path, p.pos,
                     "'" + std::string(p.word) +
                         "' is not a probability: a number such as 0.9, 9/10 or 1e-1, with terms below 2^63 "
                         "(expressions are not PPDDL)");
            const std::optional<Fraction> next = formalism::add(sum, *value);
            if (!next)
                fail(text, path, p.pos, "the probabilities need a denominator above 2^63; write them with fewer digits");
            sum = *next;
            if (formalism::greater(sum, {1, 1}))
                fail(text, path, p.pos, "the probabilities of a probabilistic effect sum to more than 1");
            edits.push_back({p.pos, p.end, std::to_string(found.probability.size())});
            found.probability.push_back(*value);
            walk(n.list[i + 1]);
        }
    }
};

bool has_choice(const Node& n) { return is_choice(n) || std::ranges::any_of(n.list, has_choice); }

/// The sections of the (define ...) of a text: of its first define of that `kind` ("domain" or "problem"), if it has
/// one (a problem behind a domain, or a domain behind a problem, is not read), else of every define.
std::vector<const Node*> sections(const std::vector<Node>& top, std::string_view kind)
{
    std::vector<const Node*> out;
    const auto of_kind = std::ranges::find_if(
        top, [&](const Node& d) { return d.head() == "define" && d.list.size() > 1 && d.list[1].head() == kind; });
    for (const Node& define : top)
        if (of_kind == top.end() || &define == &*of_kind)
            for (const Node& s : define.list)
                if (!s.list.empty())
                    out.push_back(&s);
    return out;
}

bool mentions(std::string_view text, std::string_view word) { return text.find(word) != std::string_view::npos; }

/// Blanks the PPDDL requirements of rewards, or refuses them.
void requirements(const std::string& text, const std::string& path, const Node& section, bool ignore_rewards,
                  std::vector<Edit>& edits)
{
    for (size_t i = 1; i < section.list.size(); ++i)
    {
        const Node& flag = section.list[i];
        if (flag.word != ":rewards" && flag.word != ":mdp")
            continue;
        if (!ignore_rewards)
            fail(text, path, flag.pos,
                 "PPDDL rewards are not supported (requirement " + std::string(flag.word) + ")" +
                     std::string(k_rewards_hint));
        edits.push_back({flag.pos, flag.end, ""});
    }
}

/// What prepare_domain reads of a domain's text (its views point into the text).
struct Scan
{
    std::vector<Token> tokens;
    std::vector<Node> top;
    std::vector<const Node*> parts;    // the sections
    const Node* declared = nullptr;    // (:requirements ...)
    const Node* name = nullptr;        // (domain <name>)
    std::vector<const Node*> effects;  // of the actions
    bool ppddl_requirement = false;    // :rewards or :mdp
    bool probabilistic_requirement = false;  // :probabilistic-effects
};

Scan scan(const std::string& text, Choices& found)
{
    Scan d;
    d.tokens = tokenize(text);
    size_t i = 0;
    d.top = nodes(d.tokens, i, 0);
    d.parts = sections(d.top, "domain");
    for (const Node* s : d.parts)
    {
        if (s->head() == "domain")
            d.name = s;
        else if (s->head() == ":requirements")
        {
            d.declared = s;
            for (const Node& flag : s->list)
                d.ppddl_requirement |= flag.word == ":rewards" || flag.word == ":mdp";
            for (const Node& flag : s->list)
                d.probabilistic_requirement |= flag.word == ":probabilistic-effects";
        }
        else if (s->head() == ":action")
            for (size_t k = 1; k + 1 < s->list.size(); ++k)
                if (s->list[k].word == ":effect")
                {
                    d.effects.push_back(&s->list[k + 1]);
                    found.probabilistic |= has_choice(s->list[k + 1]);
                }
    }
    return d;
}
}  // namespace

std::string prepare_domain(std::string text, const std::string& path, bool ignore_rewards, Choices& found)
{
    found = {};
    found.probability.resize(1);
    if (!mentions(text, "probab") && !mentions(text, ":rewards") && !mentions(text, ":mdp"))
        return text;
    Scan d = scan(text, found);
    found.lenient = found.probabilistic || d.probabilistic_requirement;
    if (found.lenient)
        if (std::string tidy = in_order(complete(text), found.lines); tidy != text)
        {
            text = std::move(tidy);
            d = scan(text, found);
        }
    const std::vector<const Node*>& parts = d.parts;
    const Node* const declared = d.declared;
    const Node* const name = d.name;
    const std::vector<const Node*>& effects = d.effects;
    const bool ppddl_requirement = d.ppddl_requirement;
    found.rewards = found.probabilistic || ppddl_requirement;
    std::vector<Edit> edits;
    if (declared)
        requirements(text, path, *declared, ignore_rewards, edits);
    Effects walker{text, path, ignore_rewards, found.rewards, found, edits};
    for (const Node* e : effects)
        walker.walk(*e);
    // (reward) among the functions. In a typed list "f g - number h" a type belongs to the functions since the last
    // one, so the type of rewards alone goes with them.
    if (found.rewards)
        for (const Node* s : parts)
        {
            if (s->head() != ":functions")
                continue;
            size_t others = 0;  // functions that stay
            const Node* first = nullptr;
            std::vector<Edit> blanked;
            size_t rewards = 0, kept = 0;  // of the functions that wait for their type
            for (size_t k = 1; k < s->list.size(); ++k)
            {
                const Node& x = s->list[k];
                if (x.word == "-" && k + 1 < s->list.size())
                {
                    const Node& type = s->list[++k];
                    if (rewards > 0 && kept == 0)
                    {
                        blanked.push_back({x.pos, x.end, ""});
                        blanked.push_back({type.pos, type.end, ""});
                    }
                    rewards = kept = 0;
                }
                else if (x.list.empty())
                    continue;
                else if (is_reward(x))
                {
                    first = first ? first : &x;
                    ++rewards;
                    blanked.push_back({x.pos, x.end, ""});
                }
                else
                {
                    ++kept;
                    ++others;
                }
            }
            if (!first)
                continue;
            if (!ignore_rewards)
                fail(text, path, first->pos,
                     "PPDDL rewards are not supported (function (reward))" + std::string(k_rewards_hint));
            if (others == 0 && s->end != std::string_view::npos)
                edits.push_back({s->pos, s->end, ""});
            else
                edits.insert(edits.end(), blanked.begin(), blanked.end());
        }
    // loki asks for :non-deterministic
    if (found.probabilistic &&
        !(declared && std::ranges::any_of(declared->list, [](const Node& f) { return f.word == ":non-deterministic"; })))
    {
        found.declared.push_back(":non-deterministic");
        if (declared && declared->end != std::string_view::npos)
            edits.push_back({declared->end - 1, declared->end - 1, " :non-deterministic"});
        else if (name && name->end != std::string_view::npos)
            edits.push_back({name->end, name->end, " (:requirements :strips :non-deterministic)"});
    }
    return edits.empty() ? std::move(text) : with_edits(text, std::move(edits));
}

std::string problem_part(std::string text, const std::string& path, bool lenient)
{
    const auto starts_with_domain = [&]
    {
        size_t i = 0;
        for (const std::string_view word : {"(", "define", "(", "domain"})
        {
            while (i < text.size() && (std::isspace(static_cast<unsigned char>(text[i])) || text[i] == ';'))
                i = text[i] == ';' ? std::min(text.find('\n', i), text.size()) : i + 1;
            if (i >= text.size() || text.compare(i, word.size(), word) != 0)
                return false;
            i += word.size();
        }
        return true;
    };
    if (!starts_with_domain())
        return text;
    const std::vector<Token> tk = tokenize(text);
    size_t i = 0;
    const std::vector<Node> top = nodes(tk, i, 0);
    const auto is_problem = [](const Node& n)
    { return n.head() == "define" && n.list.size() > 1 && n.list[1].head() == "problem"; };
    const bool problem = top.size() > 1 && top[0].end != std::string_view::npos && std::ranges::any_of(top, is_problem);
    if (!lenient || !problem)
        throw PddlError("this is a PDDL domain, where a problem belongs (the domain comes first, then the problem)",
                        path);
    const auto first = std::ranges::find_if(top, is_problem);
    if (const auto second = std::find_if(first + 1, top.end(), is_problem); second != top.end())
        throw PddlError("the file has more than one problem behind its domain; read each from a file of its own", path,
                        line_of(text, second->pos));
    return with_edits(text, {{top[0].pos, top[0].end, ""}});  // the domain is blanked, its lines stay
}

std::string prepare_problem(std::string text, const std::string& path, bool ignore_rewards, const Choices& domain)
{
    const bool rewards = domain.rewards || mentions(text, ":goal-reward") || mentions(text, ":rewards") ||
                         mentions(text, ":mdp");
    if (!rewards && !mentions(text, "probab"))
        return text;
    const std::vector<Token> tk = tokenize(text);
    size_t i = 0;
    const std::vector<Node> top = nodes(tk, i, 0);
    std::vector<Edit> edits;
    for (const Node* s : sections(top, "problem"))
    {
        const std::string_view head = s->head();
        if (head == ":init")
            for (const Node& entry : s->list)
            {
                if (is_choice(entry))
                    fail(text, path, entry.pos,
                         "probabilistic initial states are not supported; give the initial states as a bank of starts "
                         "(the starts= of the environments)");
                if (rewards && entry.head() == "=" && entry.list.size() == 3 && is_reward(entry.list[1]) &&
                    entry.end != std::string_view::npos)
                {
                    if (!ignore_rewards)
                        fail(text, path, entry.pos,
                             "PPDDL rewards are not supported (= (reward))" + std::string(k_rewards_hint));
                    edits.push_back({entry.pos, entry.end, ""});
                }
            }
        if (!rewards || s->end == std::string_view::npos)
            continue;
        if (head == ":requirements")
            requirements(text, path, *s, ignore_rewards, edits);
        const bool metric = head == ":metric" && s->list.size() == 3 && s->list[1].word == "maximize" && is_reward(s->list[2]);
        if (head == ":goal-reward" || metric)
        {
            if (!ignore_rewards)
                fail(text, path, s->pos,
                     std::string("PPDDL rewards are not supported (") +
                         (metric ? ":metric maximize (reward)" : ":goal-reward") + ")" + std::string(k_rewards_hint));
            edits.push_back({s->pos, s->end, ""});
        }
    }
    return edits.empty() ? std::move(text) : with_edits(text, std::move(edits));
}

std::string declare_requirement(std::string text, std::string_view flag, std::string_view kind)
{
    const std::vector<Token> tk = tokenize(text);
    size_t i = 0;
    const std::vector<Node> top = nodes(tk, i, 0);
    const Node* define = nullptr;  // of the file's first domain or problem
    for (const Node& d : top)
        if (!define && d.head() == "define" && d.list.size() > 1 && d.list[1].head() == kind)
            define = &d;
    if (!define)
        return text;
    for (const Node& s : define->list)
        if (s.head() == ":requirements" && s.end != std::string_view::npos)
        {
            text.insert(s.end - 1, " " + std::string(flag));
            return text;
        }
    size_t at = define->list[1].end;  // behind (domain ..) or (problem ..) and (:domain ..)
    if (define->list.size() > 2 && define->list[2].head() == ":domain")
        at = define->list[2].end;
    if (at != std::string_view::npos)
        text.insert(at, " (:requirements :strips " + std::string(flag) + ")");
    return text;
}

std::string requirement_to_declare(std::string_view what, std::string_view text)
{
    constexpr std::string_view prefix = "Undefined requirement: ";
    if (!what.starts_with(prefix))
        return {};
    what.remove_prefix(prefix.size());
    what = what.substr(0, what.find('\n'));
    // what loki asks for in a domain of PPDDL: it is the flag that the construct names, or one of two that stand for it
    constexpr std::array<std::string_view, 10> asked{
        ":typing", ":equality", ":negative-preconditions", ":disjunctive-preconditions", ":existential-preconditions",
        ":universal-preconditions", ":conditional-effects", ":derived-predicates", ":action-costs", ":numeric-fluents"};
    if (what == ":action-costs or :numeric-fluents")
        return std::string(text.find("total-cost") != std::string_view::npos ? ":action-costs" : ":numeric-fluents");
    return std::ranges::find(asked, what) != asked.end() ? std::string(what) : std::string();
}

u32 original_line(const Choices& found, u32 line)
{
    return line >= 1 && line <= found.lines.size() ? found.lines[line - 1] : line;
}

namespace
{
std::string name_of(const formalism::TaskData& t, formalism::Str s) { return std::string(t.str(s)); }
}  // namespace

void order_outcomes(formalism::TaskData& t, const std::vector<std::vector<Fraction>>& probability)
{
    const u32 S = static_cast<u32>(t.schemas.size());
    // copies[i][j]: the schemas of outcome j of the PDDL's action i, in order: one, or the copies that a disjunctive
    // precondition splits it into
    std::vector<std::vector<std::vector<u32>>> copies(probability.size());
    for (u32 i = 0; i < probability.size(); ++i)
        copies[i].resize(probability[i].size());
    std::vector<std::string> base(S);
    std::vector<std::pair<u32, u32>> tag(S);
    for (u32 s = 0; s < S; ++s)
    {
        const std::string name = name_of(t, t.schemas[s].name);
        const size_t at = name.rfind('@'), dot = name.rfind('.');
        if (at == std::string::npos || dot == std::string::npos || dot < at)
            throw std::logic_error("mymyr frontend: an outcome without its tag: " + name);
        base[s] = name.substr(0, at);
        const u32 i = static_cast<u32>(std::stoul(name.substr(at + 1, dot - at - 1)));
        const u32 j = static_cast<u32>(std::stoul(name.substr(dot + 1)));
        tag[s] = {i, j};
        copies.at(i).at(j).push_back(s);
    }
    // the actions: every copy of every first outcome, in schema order
    std::vector<u32> order;
    std::vector<u32> copy_of(S, 0), action_of(S, 0);
    std::vector<u32> actions;  // the schemas that are first outcomes
    for (u32 s = 0; s < S; ++s)
        if (tag[s].second == 0)
        {
            action_of[s] = static_cast<u32>(actions.size());
            actions.push_back(s);
        }
    const u32 A = static_cast<u32>(actions.size());
    std::vector<formalism::Schema> schemas;
    std::vector<formalism::SchemaOutcome> outcomes;
    std::vector<std::string> names;
    for (u32 a = 0; a < A; ++a)
    {
        const u32 s = actions[a];
        const Fraction p = probability[tag[s].first][0];
        schemas.push_back(t.schemas[s]);
        outcomes.push_back({a, 0, p.numerator, p.denominator});
        names.push_back(base[s]);
    }
    for (u32 a = 0; a < A; ++a)
    {
        const u32 first = actions[a], i = tag[first].first;
        const auto& firsts = copies[i][0];
        const size_t c = static_cast<size_t>(std::ranges::find(firsts, first) - firsts.begin());
        for (u32 j = 1; j < probability[i].size(); ++j)
        {
            if (copies[i][j].size() != firsts.size() ||
                !formalism::same_applicability(t, t.schemas[first], t.schemas[copies[i][j][c]]))
                throw std::logic_error("mymyr frontend: the outcomes of action " + base[first] +
                                       " differ in their preconditions");
            const Fraction p = probability[i][j];
            schemas.push_back(t.schemas[copies[i][j][c]]);
            outcomes.push_back({a, j, p.numerator, p.denominator});
            names.push_back(base[first] + "@" + std::to_string(j));
        }
    }
    for (u32 s = 0; s < schemas.size(); ++s)
        schemas[s].name = t.intern_string(names[s]);
    const bool choices = schemas.size() > A;
    t.schemas = std::move(schemas);
    if (choices)
        t.outcomes = std::move(outcomes);
}
}  // namespace mymyr::frontend::detail
