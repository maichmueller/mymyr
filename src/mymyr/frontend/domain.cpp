#include "mymyr/frontend/domain.hpp"
#include "mymyr/frontend/problem.hpp"

#include "diagnose.hpp"
#include "init_reader.hpp"
#include "normalize.hpp"
#include "probabilistic.hpp"
#include "translate.hpp"

#include <loki/details/pddl/exceptions.hpp>
#include <loki/details/pddl/parser.hpp>
#include <loki/details/pddl/translator.hpp>
#include <loki/details/utils/filesystem.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>

namespace mymyr::frontend
{
namespace
{
/// Runs `f`, which reads `text` (the PDDL of `path`), and turns its errors into PddlError (diagnose.hpp; `domain`
/// is the domain's PDDL when `text` is a problem; the lines of an error are those of the file if `lines` is the
/// domain's choices, else those of `text`). Allocation failures and unreadable files propagate as they are.
template<class F>
auto reading(const std::string& text, const std::filesystem::path& path, std::string_view domain,
             const detail::Choices& choices, const detail::Choices* lines, F&& f)
{
    try
    {
        return f();
    }
    catch (const std::bad_alloc&)
    {
        throw;
    }
    catch (const std::filesystem::filesystem_error&)
    {
        throw;
    }
    catch (const std::exception& e)
    {
        PddlError error = detail::diagnose(e, text, path.string(), domain, choices.probabilistic);
        if (lines && !lines->lines.empty())
            throw PddlError(error.message(), error.path(), detail::original_line(*lines, error.line()), error.action());
        throw error;
    }
}
}  // namespace

struct Domain::Impl
{
    std::filesystem::path path;
    std::string text;  // the domain's PDDL as loki got it (for error messages about problems)
    std::unique_ptr<loki::Parser> parser;  // parse_problem mutates it: guarded by parse_mutex
    std::unique_ptr<loki::DomainTranslationResult> translation;
    std::unique_ptr<detail::DomainState> state;
    std::optional<formalism::TaskData> view;  // the domain with union types applied, if it has union-typed variables
    detail::InitOrderTables init_tables;
    DomainOptions options;
    detail::PredicateOrigin origin;  // declared: the predicates of the parsed domain (the others are loki's)
    detail::Choices choices;         // probabilistic effects and rewards (probabilistic.hpp)
    mutable std::mutex parse_mutex;

    Impl(std::string pddl, std::filesystem::path p, DomainOptions o)
        : path(std::move(p)), text(std::move(pddl)), options(std::move(o))
    {
        std::string prepared = reading(text, path, {}, choices, &choices, [&] {
            detail::reject_dropped_constructs(text, path.string());
            detail::reject_inconsistent_derived(text, path.string());
            return detail::prepare_domain(text, path.string(), options.rewards == Rewards::Ignore, choices);
        });
        text = std::move(prepared);
        reading(text, path, {}, choices, &choices, [&] {
            for (;;)  // a domain with choices is read without the requirements that it uses and does not declare
                try
                {
                    parser = std::make_unique<loki::Parser>(text, path, loki::ParserOptions());
                    break;
                }
                catch (const loki::UndefinedRequirementError& e)
                {
                    std::string flag = choices.lenient ? detail::requirement_to_declare(e.what(), text) : "";
                    if (flag.empty() || std::ranges::contains(choices.declared, flag))
                        throw;
                    text = detail::declare_requirement(std::move(text), flag, "domain");
                    choices.declared.push_back(std::move(flag));
                }
            detail::NormalizedDomain normalized = detail::translate_loki_domain(
                parser->get_domain(), choices.probabilistic ? &choices.probability : nullptr,
                [&](const std::string& message, const std::string& action)
                {
                    const size_t at = detail::action_position(text, action);
                    throw PddlError(message, path.string(), at == std::string::npos ? 0 : detail::line_of(text, at), action);
                });
            translation = std::make_unique<loki::DomainTranslationResult>(std::move(normalized.translation));
            for (const auto& pred : parser->get_domain()->get_predicates())
                origin.declared.insert(pred->get_name());
            origin.argument_order = &options.generated_argument_order;
            state = detail::translate_domain(translation->get_translated_domain(), origin);
            if (choices.probabilistic)
            {
                detail::order_outcomes(state->data, normalized.probability);
                // the translation writes a requirement as "::name"
                if (std::ranges::contains(choices.declared, std::string(":non-deterministic")))
                    std::erase(state->data.requirements, "::non-deterministic");
                if (std::ranges::find(state->data.requirements, std::string("::probabilistic-effects")) ==
                    state->data.requirements.end())
                    state->data.requirements.push_back("::probabilistic-effects");
            }
            formalism::TaskData v = state->data;
            if (detail::apply_union_types(*state, v, false))
                view = std::move(v);
            init_tables = detail::make_init_order_tables(*state, parser->get_domain(), translation->get_translated_domain());
        });
    }

    TaskPtr instantiate(const std::string& problem, const std::filesystem::path& problem_path,
                        const InstantiateOptions& options) const
    {
        return reading(problem, problem_path, text, choices, nullptr, [&] {
            std::string part = detail::problem_part(problem, problem_path.string(), choices.lenient);
            detail::reject_dropped_constructs(part, problem_path.string());
            std::string prepared = detail::prepare_problem(std::move(part), problem_path.string(),
                                                           this->options.rewards == Rewards::Ignore, choices);
            std::vector<std::string> declared = choices.declared;  // the domain's, and then the problem's own
            for (;;)
                try
                {
                    return instantiate_unchecked(prepared, problem_path, options, declared);
                }
                catch (const loki::UndefinedRequirementError& e)
                {
                    // :equality is the domain's to declare: without it the domain has no "="
                    std::string flag = choices.lenient ? detail::requirement_to_declare(e.what(), prepared) : "";
                    if (flag.empty() || flag == ":equality" || std::ranges::contains(declared, flag))
                        throw;
                    prepared = detail::declare_requirement(std::move(prepared), flag, "problem");
                    declared.push_back(std::move(flag));
                }
        });
    }

    /// `declared`: the requirements that the text pass added (only :non-deterministic is not the task's)
    TaskPtr instantiate_unchecked(const std::string& text, const std::filesystem::path& problem_path,
                                  const InstantiateOptions& options, const std::vector<std::string>& declared) const
    {
        // profiling aid: MYMYR_FRONTEND_TIMING=1 prints the time of each stage to stderr
        static const bool timing = std::getenv("MYMYR_FRONTEND_TIMING") != nullptr;
        auto t0 = std::chrono::steady_clock::now();
        auto lap = [&](const char* what)
        {
            if (!timing)
                return;
            const auto t1 = std::chrono::steady_clock::now();
            std::fprintf(stderr, "  %-14s %8.3f ms\n", what, std::chrono::duration<double, std::milli>(t1 - t0).count());
            t0 = t1;
        };
        const detail::TextRange section = options.fast_init ? detail::find_init_section(text) : detail::TextRange{};
        lap("find section");
        loki::Problem parsed;
        {
            const std::lock_guard lock(parse_mutex);
            parsed = section.empty() ? parser->parse_problem(text, problem_path, loki::ParserOptions())
                                     : parser->parse_problem(detail::without_section(text, section), problem_path, loki::ParserOptions());
        }
        lap("loki parse");
        const loki::Problem translated = loki::translate(detail::normalize_problem(parsed), *translation);
        lap("loki translate");
        const detail::ObjectMap objects = detail::map_objects(*state, translated);
        const detail::GroundInit init =
            section.empty() ? detail::read_loki_init(*state, translated, objects)
                            : detail::read_fast_init(*state, init_tables, translated, objects,
                                                     std::string_view(text).substr(section.begin, section.end - section.begin),
                                                     problem_path.string(), detail::line_of(text, section.begin));
        lap("init");
        detail::PredicateOrigin problem_origin = origin;
        for (const auto& pred : parsed->get_predicates())
            problem_origin.declared.insert(pred->get_name());
        formalism::TaskData data = detail::translate_problem(*state, translated, init, objects, problem_origin);
        lap("translate");
        // the problem's requirements include the domain's
        if (std::ranges::contains(declared, std::string(":non-deterministic")))
            std::erase(data.requirements, "::non-deterministic");
        detail::record_encoding_goal(*state, parsed, data);
        lap("encoding goal");
        if (options.collapse_unused_parameters)
        {
            // the type predicates: the domain's, and the static predicates the problem adds (unions of types)
            std::vector<u8> type_predicate(data.predicates.size(), 0);
            for (u32 p = 0; p < type_predicate.size(); ++p)
                type_predicate[p] = p < state->pred_type.size() ? state->pred_type[p] != ~0u
                                                                 : data.predicates[p].kind == formalism::PredKind::Static;
            formalism::collapse_unused_parameters(data, type_predicate);
            lap("collapse");
        }
        return std::make_shared<const formalism::TaskData>(std::move(data));
    }
};

Domain::Domain(std::unique_ptr<Impl> impl) : m_impl(std::move(impl)) {}
Domain::~Domain() = default;

std::shared_ptr<const Domain> Domain::from_file(const std::filesystem::path& path, const DomainOptions& options)
{
    return std::shared_ptr<const Domain>(new Domain(std::make_unique<Impl>(detail::read_pddl_file(path), path, options)));
}

std::shared_ptr<const Domain> Domain::from_string(std::string_view text, const std::filesystem::path& path, const DomainOptions& options)
{
    return std::shared_ptr<const Domain>(new Domain(std::make_unique<Impl>(detail::preprocess_pddl(text), path, options)));
}

TaskPtr Domain::instantiate_file(const std::filesystem::path& problem_path, const InstantiateOptions& options) const
{
    return m_impl->instantiate(detail::read_pddl_file(problem_path), problem_path, options);
}

TaskPtr Domain::instantiate_string(std::string_view text, const std::filesystem::path& path, const InstantiateOptions& options) const
{
    return m_impl->instantiate(detail::preprocess_pddl(text), path, options);
}

TaskPtr Domain::instantiate(const ProblemSpec& spec, const InstantiateOptions& options) const
{
    return instantiate_string(problem_text(*this, spec), "", options);
}

bool Domain::declares_predicate(std::string_view name) const
{
    return m_impl->origin.declared.contains(std::string(name));
}

const formalism::TaskData& Domain::domain_data() const { return m_impl->view ? *m_impl->view : m_impl->state->data; }
const std::string& Domain::name() const { return m_impl->state->data.domain_name; }
const std::filesystem::path& Domain::path() const { return m_impl->path; }

const DomainOptions& Domain::options() const { return m_impl->options; }

TaskPtr load_task(const std::filesystem::path& domain_path, const std::filesystem::path& problem_path, const InstantiateOptions& options)
{
    return Domain::from_file(domain_path)->instantiate_file(problem_path, options);
}
}  // namespace mymyr::frontend
