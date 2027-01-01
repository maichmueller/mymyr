#include "diagnose.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mymyr::frontend
{
namespace
{
std::string format_error(const std::string& message, const std::string& path, u32 line, const std::string& action)
{
    std::string out = path;
    if (line != 0)
        out += (out.empty() ? "line " : ":") + std::to_string(line);
    if (!out.empty())
        out += ": ";
    out += message;
    if (!action.empty())
        out += " (in action " + action + ")";
    return out;
}
}  // namespace

PddlError::PddlError(std::string message, std::string path, u32 line, std::string action)
    : std::invalid_argument(format_error(message, path, line, action)), m_message(std::move(message)),
      m_path(std::move(path)), m_line(line), m_action(std::move(action))
{
}
}  // namespace mymyr::frontend

namespace mymyr::frontend::detail
{
namespace
{
bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

/// Case-insensitive equality with a lower-case word (texts given as strings are not lower-cased).
bool is(std::string_view word, std::string_view lower)
{
    return word.size() == lower.size() &&
           std::equal(word.begin(), word.end(), lower.begin(),
                      [](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == b; });
}

std::string lower(std::string_view s)
{
    std::string out(s);
    for (char& c : out)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_number(std::string_view s)
{
    if (!s.empty() && (s.front() == '-' || s.front() == '+'))
        s.remove_prefix(1);
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)) || c == '.'; });
}

}  // namespace

std::vector<Token> tokenize(std::string_view t)
{
    std::vector<Token> out;
    size_t i = 0;
    while (i < t.size())
    {
        const char c = t[i];
        if (c == ';')
        {
            while (i < t.size() && t[i] != '\n')
                ++i;
            continue;
        }
        if (is_space(c))
        {
            ++i;
            continue;
        }
        if (c == '(' || c == ')')
        {
            out.push_back({t.substr(i, 1), i});
            ++i;
            continue;
        }
        const size_t b = i;
        while (i < t.size() && !is_space(t[i]) && t[i] != '(' && t[i] != ')' && t[i] != ';')
            ++i;
        out.push_back({t.substr(b, i - b), b});
    }
    return out;
}

namespace
{
bool is_word(const Token& t) { return t.text != "(" && t.text != ")"; }

struct Finding
{
    std::string message;
    size_t pos = 0;
};

/// Requirement flags mymyr does not support, with what they declare.
constexpr std::array<std::pair<std::string_view, std::string_view>, 9> k_unsupported_requirements{{
    {":durative-actions", "durative actions"},
    {":duration-inequalities", "duration inequalities"},
    {":continuous-effects", "continuous effects"},
    {":time", "processes and events"},
    {":timed-initial-literals", "timed initial literals"},
    {":preferences", "preferences"},
    {":constraints", "trajectory constraints"},
    {":object-fluents", "object fluents"},
    {":non-deterministic", "non-deterministic effects"},
}};

/// Requirement flags mymyr reads.
constexpr std::array<std::string_view, 15> k_supported_requirements{
    ":strips", ":typing", ":negative-preconditions", ":disjunctive-preconditions", ":equality",
    ":existential-preconditions", ":universal-preconditions", ":quantified-preconditions", ":conditional-effects",
    ":fluents", ":numeric-fluents", ":adl", ":derived-predicates", ":action-costs", ":probabilistic-effects",
};

/// The first construct of `text` mymyr does not support (by position), else the first requirement flag it does not
/// support or know.
std::optional<Finding> unsupported_construct(std::string_view text, bool choices)
{
    const std::vector<Token> tk = tokenize(text);
    std::vector<std::string_view> heads;  // the head word of every open list ("" if it has none)
    std::optional<Finding> flag;
    std::string_view function;  // the function declared last in a :functions list
    const auto word_at = [&](size_t i) -> std::string_view { return i < tk.size() && is_word(tk[i]) ? tk[i].text : ""; };
    for (size_t i = 0; i < tk.size(); ++i)
    {
        const Token& t = tk[i];
        if (t.text == ")")
        {
            if (!heads.empty())
                heads.pop_back();
            continue;
        }
        const std::string_view parent = heads.empty() ? std::string_view{} : heads.back();
        if (t.text == "(")
        {
            const std::string_view head = word_at(i + 1);
            heads.push_back(head);
            const std::string_view name = word_at(i + 2);
            if (is(head, ":durative-action"))
                return Finding{"durative actions are not supported (:durative-action " + std::string(name) + ")", t.pos};
            if (is(head, ":process"))
                return Finding{"processes are not supported (:process " + std::string(name) + ")", t.pos};
            if (is(head, ":event"))
                return Finding{"events are not supported (:event " + std::string(name) + ")", t.pos};
            if (is(head, "preference"))
                return Finding{"preferences are not supported (preference " + std::string(name) + ")", t.pos};
            if (is(head, ":constraints"))
                return Finding{"trajectory constraints are not supported (:constraints)", t.pos};
            if (is(head, "oneof"))
                return Finding{std::string(k_oneof), t.pos};
            if (is(parent, ":init") && is(head, "at") && is_number(name))
                return Finding{"timed initial literals are not supported (at " + std::string(name) + " ...)", t.pos};
            if (is(parent, ":functions"))
                function = head;
            continue;
        }
        if (i > 0 && tk[i - 1].text == "(")
            continue;  // a list's head word
        if (is(parent, ":requirements") && !flag)
        {
            const std::string f = lower(t.text);
            const auto u = std::ranges::find(k_unsupported_requirements, std::string_view(f),
                                             &std::pair<std::string_view, std::string_view>::first);
            if (u != k_unsupported_requirements.end() && !(f == ":non-deterministic" && choices))
                flag = Finding{"requirement " + f + " is not supported (" + std::string(u->second) + ")", t.pos};
            else if (f != ":non-deterministic" &&
                     std::ranges::find(k_supported_requirements, std::string_view(f)) == k_supported_requirements.end())
                flag = Finding{"unknown requirement " + f, t.pos};
        }
        if (is(parent, ":functions") && t.text == "-")
        {
            const std::string_view type = word_at(i + 1);
            if (!type.empty() && !is(type, "number"))
                return Finding{"object fluents are not supported (function '" + std::string(function) + "' has type '" +
                                   std::string(type) + "')",
                               t.pos};
        }
    }
    return flag;
}

}  // namespace

std::vector<Node> nodes(const std::vector<Token>& tk, size_t& i, u32 depth)
{
    std::vector<Node> out;
    while (i < tk.size())
    {
        const Token& t = tk[i++];
        if (t.text == ")")
            return out;
        if (t.text != "(")
            out.push_back({t.text, t.pos, t.pos + t.text.size(), {}});
        else if (depth < 1000)  // loki accepts nothing nested this deeply
        {
            std::vector<Node> inner = nodes(tk, i, depth + 1);
            const size_t end = i <= tk.size() && i > 0 && tk[i - 1].text == ")" ? tk[i - 1].pos + 1 : std::string_view::npos;
            out.push_back({{}, t.pos, end, std::move(inner)});
        }
    }
    return out;
}

namespace
{
using TypedNames = std::vector<std::pair<std::string_view, std::vector<std::string_view>>>;

/// A typed list "a b - t c - (either t u) d" from `list[from]` on: every name with its types (none for untyped ones).
TypedNames typed_list(const std::vector<Node>& list, size_t from)
{
    TypedNames out;
    size_t pending = 0;  // names that wait for their type
    for (size_t i = from; i < list.size(); ++i)
    {
        if (list[i].word != "-")
        {
            out.push_back({list[i].word, {}});
            ++pending;
            continue;
        }
        if (++i >= list.size())
            break;
        std::vector<std::string_view> types;
        if (list[i].list.empty())
            types.push_back(list[i].word);
        else
            for (size_t k = 1; k < list[i].list.size(); ++k)  // (either t u ...)
                types.push_back(list[i].list[k].word);
        for (size_t k = out.size() - pending; k < out.size(); ++k)
            out[k].second = types;
        pending = 0;
    }
    return out;
}

/// The names and types that decide whether an atom's arguments have the types of its predicate's parameters.
struct Signature
{
    std::map<std::string_view, std::vector<std::string_view>> bases, objects;  // types; declared objects
    std::map<std::string_view, std::vector<std::vector<std::string_view>>> predicates;

    void declare(const std::vector<Node>& top)
    {
        for (const Node& define : top)
            for (const Node& section : define.list)
            {
                const std::string_view head = section.head();
                if (head == ":types")
                    for (auto& [name, types] : typed_list(section.list, 1))
                        bases[name] = types;
                else if (head == ":constants" || head == ":objects")
                    for (auto& [name, types] : typed_list(section.list, 1))
                        objects[name] = types;
                else if (head == ":predicates")
                    for (size_t i = 1; i < section.list.size(); ++i)
                    {
                        const Node& p = section.list[i];
                        std::vector<std::vector<std::string_view>> params;
                        for (auto& [name, types] : typed_list(p.list, 1))
                            params.push_back(types);
                        predicates[p.head()] = std::move(params);
                    }
            }
    }

    /// Whether an object of the types `of` is of one of the types `among`.
    [[nodiscard]] bool compatible(std::vector<std::string_view> of, const std::vector<std::string_view>& among) const
    {
        if (among.empty())
            return true;
        of.push_back("object");
        std::set<std::string_view> seen;
        while (!of.empty())
        {
            const std::string_view t = of.back();
            of.pop_back();
            if (std::ranges::find(among, t) != among.end())
                return true;
            if (seen.insert(t).second)
                if (const auto it = bases.find(t); it != bases.end())
                    of.insert(of.end(), it->second.begin(), it->second.end());
        }
        return false;
    }

    /// The first atom in `node` with an object argument of a wrong type: its message and position.
    [[nodiscard]] std::optional<Finding> ill_typed(const Node& node) const
    {
        const std::string_view head = node.head();
        if (head == ":types" || head == ":constants" || head == ":objects" || head == ":predicates" ||
            head == ":functions" || head == ":init")
            return std::nullopt;
        if (const auto p = predicates.find(head); p != predicates.end() && p->second.size() + 1 == node.list.size())
            for (size_t i = 0; i < p->second.size(); ++i)
                if (const auto o = objects.find(node.list[i + 1].word);
                    o != objects.end() && !compatible(o->second, p->second[i]))
                    return Finding{"object '" + std::string(o->first) + "' has a type incompatible with parameter " +
                                       std::to_string(i) + " of '" + std::string(head) + "'",
                                   node.pos};
        for (const Node& child : node.list)
            if (std::optional<Finding> f = ill_typed(child))
                return f;
        return std::nullopt;
    }
};

/// The first ill-typed atom of `text`, which is the domain's PDDL itself or a problem of `domain`.
std::optional<Finding> ill_typed_atom(std::string_view text, std::string_view domain)
{
    const std::vector<Token> tk = tokenize(text), dtk = tokenize(domain);
    size_t i = 0, k = 0;
    const std::vector<Node> top = nodes(tk, i, 0), declared = nodes(dtk, k, 0);
    Signature s;
    s.declare(declared);
    s.declare(top);
    for (const Node& n : top)
        if (std::optional<Finding> f = s.ill_typed(n))
            return f;
    return std::nullopt;
}

/// The parts of a loki error message: "<head>\nIn file <path>, line <n>:\n[Error! Expecting: <x> here:]\n<source
/// line>\n<marker line>" (the marker '^' or '~...~' under the offending text); "In line <n>:" for text without a file.
struct LokiMessage
{
    std::string head;
    u32 line = 0;
    bool syntax = false;  // a parse error ("Error! Expecting: ...")
    std::string expecting;
    std::string marked;  // the source text under the marker
    u32 column = 0;
};

std::optional<LokiMessage> parse_loki(std::string_view msg)
{
    size_t in_file = msg.find("In file ");
    if (in_file == std::string_view::npos)
        in_file = msg.find("In line ");
    if (in_file == std::string_view::npos)
        return std::nullopt;
    LokiMessage m;
    std::string_view head = msg.substr(0, in_file);
    while (!head.empty() && is_space(head.back()))
        head.remove_suffix(1);
    while (!head.empty() && is_space(head.front()))
        head.remove_prefix(1);
    m.head = std::string(head);
    const size_t eol = msg.find('\n', in_file);
    const std::string_view loc = msg.substr(in_file, eol == std::string_view::npos ? std::string_view::npos : eol - in_file);
    const size_t at = loc.rfind("line ");
    if (at == std::string_view::npos)
        return std::nullopt;
    for (size_t i = at + 5; i < loc.size() && std::isdigit(static_cast<unsigned char>(loc[i])); ++i)
        m.line = m.line * 10 + static_cast<u32>(loc[i] - '0');
    std::vector<std::string_view> lines;
    for (size_t p = eol == std::string_view::npos ? msg.size() : eol + 1; p < msg.size();)
    {
        const size_t e = std::min(msg.find('\n', p), msg.size());
        lines.push_back(msg.substr(p, e - p));
        p = e + 1;
    }
    std::string_view source, marker;
    for (size_t i = 0; i < lines.size(); ++i)
    {
        const std::string_view l = lines[i];
        if (l.starts_with("Error! Expecting: "))
        {
            m.syntax = true;
            std::string_view x = l.substr(18);
            if (x.ends_with(" here:"))
                x.remove_suffix(6);
            m.expecting = std::string(x);
            continue;
        }
        if (std::all_of(l.begin(), l.end(), is_space))
            continue;
        source = l;
        if (i + 1 < lines.size())
            marker = lines[i + 1];
        break;
    }
    const size_t c = marker.find_first_of("^~");
    if (c != std::string_view::npos && c < source.size())
    {
        m.column = static_cast<u32>(c);
        size_t n = 1;
        while (c + n < marker.size() && marker[c + n] == '~')
            ++n;
        m.marked = std::string(source.substr(c, n));
    }
    return m;
}

/// Byte offset of (line, column) in `text` (clamped to the text).
size_t offset_of(std::string_view text, u32 line, u32 column)
{
    size_t p = 0;
    for (u32 l = 1; l < line && p < text.size(); ++l)
    {
        const size_t e = text.find('\n', p);
        if (e == std::string_view::npos)
            return text.size();
        p = e + 1;
    }
    return std::min(text.size(), p + column);
}

/// The word that starts at byte offset `pos` (a parenthesis is a word of its own; leading space is skipped).
std::string word_near(std::string_view text, size_t pos)
{
    while (pos < text.size() && is_space(text[pos]))
        ++pos;
    if (pos < text.size() && (text[pos] == '(' || text[pos] == ')'))
        return std::string(1, text[pos]);
    size_t e = pos;
    while (e < text.size() && !is_space(text[e]) && text[e] != '(' && text[e] != ')')
        ++e;
    return std::string(text.substr(pos, e - pos));
}

/// The text between the first pair of double quotes after `from` in `s`, and the position after it.
std::optional<std::pair<std::string, size_t>> quoted(std::string_view s, size_t from = 0)
{
    const size_t a = s.find('"', from);
    if (a == std::string_view::npos)
        return std::nullopt;
    const size_t b = s.find('"', a + 1);
    if (b == std::string_view::npos)
        return std::nullopt;
    return std::pair{std::string(s.substr(a + 1, b - a - 1)), b + 1};
}

/// loki's message for a semantic error, worded to name the construct.
std::string reword(const LokiMessage& m)
{
    std::string_view h = m.head;
    while (!h.empty() && (h.back() == '.' || is_space(h.back())))
        h.remove_suffix(1);
    // "The predicate with name "x" is undefined", "The function skeleton with name "x" is not defined in the ..."
    if (h.starts_with("The ") && h.find(" with name \"") != std::string_view::npos &&
        (h.ends_with(" is undefined") || h.find(" is not defined") != std::string_view::npos))
    {
        std::string kind(h.substr(4, h.find(" with name \"") - 4));
        if (kind.ends_with(" skeleton"))
            kind.resize(kind.size() - 9);
        if (auto q = quoted(h))
            return "undefined " + kind + " '" + q->first + "'";
    }
    // "Mismatched arity 1!=2" under "(clear ?x ?y)": the declared arity, then the number of arguments given
    if (h.starts_with("Mismatched arity "))
    {
        const std::string_view n = h.substr(17);
        const size_t ne = n.find("!=");
        std::string_view marked = m.marked;
        if (marked.starts_with('('))
            marked.remove_prefix(1);
        const std::string what = word_near(marked, 0);
        const std::string name = what.empty() ? std::string("a predicate") : "'" + what + "'";
        if (ne != std::string_view::npos)
            return "wrong number of arguments for " + name + " (" + std::string(n.substr(ne + 2)) + " given, " +
                   std::string(n.substr(0, ne)) + " expected)";
    }
    // Mismatched domain names "d != other
    if (h.starts_with("Mismatched domain names"))
    {
        std::string_view names = h.substr(23);
        while (!names.empty() && (is_space(names.front()) || names.front() == '"'))
            names.remove_prefix(1);
        while (!names.empty() && names.back() == '"')
            names.remove_suffix(1);
        const size_t ne = names.find(" != ");
        if (ne != std::string_view::npos)
            return "the problem is for domain '" + std::string(names.substr(ne + 4)) + "', not for domain '" +
                   std::string(names.substr(0, ne)) + "'";
    }
    if (h.starts_with("Undefined requirement: "))
        return "requirement " + std::string(h.substr(23)) + " is used but not declared in :requirements";
    if (h.starts_with("Unsupported requirement: "))
        return "requirement " + std::string(h.substr(25)) + " is not supported";
    if (!h.empty())
        return std::string(h);
    return "invalid PDDL";
}

std::string_view strip_prefix(std::string_view s, std::string_view prefix)
{
    if (s.starts_with(prefix))
        s.remove_prefix(prefix.size());
    return s;
}
}  // namespace

void reject_dropped_constructs(std::string_view text, const std::string& path)
{
    static constexpr std::string_view k = ":constraints";
    for (size_t p = text.find(k); p != std::string_view::npos; p = text.find(k, p + 1))
    {
        size_t open = p;
        while (open > 0 && is_space(text[open - 1]))
            --open;
        const size_t end = p + k.size();
        if (open > 0 && text[open - 1] == '(' && (end == text.size() || is_space(text[end]) || text[end] == '('))
            throw PddlError("trajectory constraints are not supported (:constraints)", path, line_of(text, open - 1));
    }
}

namespace
{

/// The first variable of the condition `n` that neither `scope` nor a quantifier around it declares, or nullptr.
const Node* undeclared_variable(const Node& n, std::vector<std::string_view>& scope)
{
    if (n.list.empty())
        return n.word.starts_with('?') && std::ranges::find(scope, n.word) == scope.end() ? &n : nullptr;
    const size_t outer = scope.size();
    size_t i = 0;
    if ((n.head() == "exists" || n.head() == "forall") && n.list.size() > 1)
    {
        for (const Node& x : n.list[1].list)
            if (x.word.starts_with('?'))
                scope.push_back(x.word);
        i = 2;
    }
    const Node* found = nullptr;
    for (; i < n.list.size() && !found; ++i)
        found = undeclared_variable(n.list[i], scope);
    scope.resize(outer);
    return found;
}

}  // namespace

void reject_inconsistent_derived(std::string_view text, const std::string& path)
{
    if (text.find(":derived") == std::string_view::npos)
        return;
    const std::vector<Token> tk = tokenize(text);
    size_t at = 0;
    const std::vector<Node> top = nodes(tk, at, 0);
    const auto is_domain = [](const Node& d)
    { return d.head() == "define" && d.list.size() > 1 && d.list[1].head() == "domain"; };
    const auto domain = std::ranges::find_if(top, is_domain);
    if (domain == top.end())
        return;
    // loki does not compare the head of a derived predicate with the predicate's declaration: its parser fails on it
    std::map<std::string_view, size_t> arity;  // the variables of each declared predicate
    const auto variables = [](const Node& n)
    {
        return static_cast<size_t>(
            std::ranges::count_if(n.list, [](const Node& x) { return x.word.starts_with('?'); }));
    };
    // a typed list whose "-" does not follow a variable is a syntax error, which loki reports
    const auto well_formed = [](const Node& n)
    {
        for (size_t i = 1; i < n.list.size(); ++i)
            if (n.list[i].word == "-" && (i < 2 || !n.list[i - 1].word.starts_with('?')))
                return false;
        return true;
    };
    for (const Node& s : domain->list)
        if (s.head() == ":predicates")
            for (size_t i = 1; i < s.list.size(); ++i)
                if (!s.list[i].list.empty() && well_formed(s.list[i]))
                    arity.emplace(s.list[i].head(), variables(s.list[i]));
    for (const Node& s : domain->list)
        if (s.head() == ":derived" && s.list.size() == 3 && !s.list[1].list.empty() &&
            well_formed(s.list[1]))
        {
            const Node& head = s.list[1];
            const auto declared = arity.find(head.head());
            if (declared != arity.end() && declared->second != variables(head))
                throw PddlError("wrong number of arguments for derived predicate '" + std::string(head.head()) + "' (" +
                                    std::to_string(variables(head)) + " given, " + std::to_string(declared->second) +
                                    " expected)",
                                path, line_of(text, head.pos));
            // loki reads a variable that nothing declares as one of an exists around the rule
            std::vector<std::string_view> scope;
            for (const Node& x : head.list)
                if (x.word.starts_with('?'))
                    scope.push_back(x.word);
            if (const Node* x = undeclared_variable(s.list[2], scope))
                throw PddlError("undefined variable '" + std::string(x->word) +
                                    "' (in the rule of derived predicate '" + std::string(head.head()) + "')",
                                path, line_of(text, x->pos));
        }
}

u32 line_of(std::string_view text, size_t pos)
{
    pos = std::min(pos, text.size());
    return 1 + static_cast<u32>(std::count(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(pos), '\n'));
}

std::string action_at(std::string_view text, size_t pos)
{
    const std::vector<Token> tk = tokenize(text);
    u32 depth = 0, action_depth = 0;
    std::string_view name;
    for (size_t i = 0; i < tk.size() && tk[i].pos <= pos; ++i)
    {
        if (tk[i].text == "(")
        {
            ++depth;
            if (action_depth == 0 && i + 2 < tk.size() && is(tk[i + 1].text, ":action") && is_word(tk[i + 2]))
            {
                action_depth = depth;
                name = tk[i + 2].text;
            }
        }
        else if (tk[i].text == ")")
        {
            if (depth == action_depth)
            {
                action_depth = 0;
                name = {};
            }
            if (depth > 0)
                --depth;
        }
    }
    return std::string(name);
}

size_t action_position(std::string_view text, std::string_view name)
{
    const std::vector<Token> tk = tokenize(text);
    for (size_t i = 0; i + 2 < tk.size(); ++i)
        if (tk[i].text == "(" && is(tk[i + 1].text, ":action") && tk[i + 2].text == name)
            return tk[i].pos;
    return std::string_view::npos;
}

PddlError diagnose(const std::exception& e, std::string_view text, const std::string& path, std::string_view domain,
                   bool choices)
{
    if (const auto* p = dynamic_cast<const PddlError*>(&e))
        return *p;
    // loki, reporting a goal or precondition atom with an argument of a wrong type, asks for the position of a term it
    // recorded none for, and fails with std::out_of_range
    if (dynamic_cast<const std::out_of_range*>(&e))
        if (std::optional<Finding> f = ill_typed_atom(text, domain.empty() ? text : domain))
            return PddlError(std::move(f->message), path, line_of(text, f->pos), action_at(text, f->pos));
    const std::string_view what = e.what();
    if (const std::optional<LokiMessage> m = parse_loki(what); m && m->line != 0)
    {
        const size_t pos = offset_of(text, m->line, m->column);
        if (m->syntax || m->head.starts_with("Unsupported requirement") || m->head.starts_with("Undefined requirement"))
            if (std::optional<Finding> f = unsupported_construct(text, choices))
                return PddlError(std::move(f->message), path, line_of(text, f->pos), action_at(text, f->pos));
        if (m->syntax)
        {
            std::string msg = "syntax error";
            // loki names what it expected by a quoted literal, or by a grammar rule (not shown)
            if (m->expecting.size() >= 3 && m->expecting.front() == '\'' && m->expecting.back() == '\'')
                msg += ", expected " + m->expecting;
            if (const std::string w = word_near(text, pos); !w.empty())
                msg += " at '" + w + "'";
            else if (pos >= text.size())
                msg += " at the end of the file";
            return PddlError(std::move(msg), path, m->line, action_at(text, pos));
        }
        return PddlError(reword(*m), path, m->line, action_at(text, pos));
    }
    // an error of the translation into mymyr's formalism: an unsupported construct loki accepted explains it best
    if (std::optional<Finding> f = unsupported_construct(text, choices))
        return PddlError(std::move(f->message), path, line_of(text, f->pos), action_at(text, f->pos));
    std::string msg(strip_prefix(what, "mymyr frontend: "));
    u32 line = 0;
    if (msg.starts_with("negative literals in the initial state"))
    {
        // the first negative literal of :init
        const std::vector<Token> tk = tokenize(text);
        bool in_init = false;
        for (size_t i = 0; i + 1 < tk.size() && line == 0; ++i)
            if (tk[i].text == "(" && is(tk[i + 1].text, ":init"))
                in_init = true;
            else if (in_init && tk[i].text == "(" && is(tk[i + 1].text, "not"))
                line = line_of(text, tk[i].pos);
    }
    return PddlError(std::move(msg), path, line);
}
}  // namespace mymyr::frontend::detail
