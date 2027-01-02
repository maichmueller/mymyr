// mymyr.Domain: the loki PDDL front end. A domain is parsed and normalized once; problems
// are instantiated from it many times, from any number of threads. Each instantiation returns the normalized task as
// mymyr.formalism.NormalizedTask, which mymyr.Task compiles. The NormalizedTask remembers its PDDL text, so a Task
// built from it pickles as its source.
//
// Errors: frontend::PddlError becomes mymyr.PddlError (a ValueError with the path, line and action), and a file that
// cannot be read an OSError (FileNotFoundError when it does not exist).

#include "formalism_task.hpp"
#include "py_domain.hpp"

#include "mymyr/frontend/domain.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>

#include <cctype>
#include <cerrno>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace nb = nanobind;
using namespace nb::literals;

namespace mymyr::python
{
std::string read_file(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::filesystem::filesystem_error("mymyr: cannot open the file", path,
                                                std::error_code(errno ? errno : ENOENT, std::generic_category()));
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

void expect_pddl(std::string_view text, std::string_view kind, const std::string& path)
{
    usize i = 0;
    auto skip = [&] {
        while (i < text.size())
            if (std::isspace(static_cast<unsigned char>(text[i])))
                ++i;
            else if (text[i] == ';')
                while (i < text.size() && text[i] != '\n')
                    ++i;
            else
                break;
    };
    auto open = [&] {
        skip();
        if (i == text.size() || text[i] != '(')
            return false;
        ++i;
        skip();
        return true;
    };
    auto word = [&] {
        std::string w;
        while (i < text.size() && (std::isalnum(static_cast<unsigned char>(text[i])) || text[i] == '-' || text[i] == '_'))
            w += static_cast<char>(std::tolower(static_cast<unsigned char>(text[i++])));
        return w;
    };
    if (!open() || word() != "define" || !open())
        return;
    const std::string w = word();
    if (w == "domain" && kind == "problem")
        return;  // Domain::instantiate refuses it, or reads the problem behind the domain of a PPDDL file
    if ((w == "domain" || w == "problem") && w != kind)
        throw frontend::PddlError("this is a PDDL " + w + ", where a " + std::string(kind) +
                                      " belongs (the domain comes first, then the problem)",
                                  path);
}

frontend::Rewards rewards_of(std::string_view name)
{
    if (name == "refuse")
        return frontend::Rewards::Refuse;
    if (name == "ignore")
        return frontend::Rewards::Ignore;
    throw std::invalid_argument("mymyr: rewards must be 'refuse' or 'ignore', not '" + std::string(name) + "'");
}

PyDomain load_domain(const std::filesystem::path& path, frontend::Rewards rewards)
{
    auto text = std::make_shared<const std::string>(read_file(path.string()));
    expect_pddl(*text, "domain", path.string());
    return PyDomain{frontend::Domain::from_file(path, {.rewards = rewards}), std::move(text), path.string()};
}

std::string read_problem(const std::filesystem::path& path)
{
    std::string text = read_file(path.string());
    expect_pddl(text, "problem", path.string());
    return text;
}

namespace
{
std::shared_ptr<const TaskSource> pddl_source(const PyDomain& d, std::string problem, std::string problem_path)
{
    auto s = std::make_shared<TaskSource>();
    s->kind = TaskSource::Kind::Pddl;
    s->domain = d.text ? *d.text : std::string();
    s->domain_path = d.path;
    s->parsed = d.d;
    s->problem = std::move(problem);
    s->problem_path = std::move(problem_path);
    return s;
}
}  // namespace

namespace
{
/// Raises the Python exception of a C++ exception the front end throws (see the top of the file).
void translate_frontend_error(const std::exception_ptr& p, void*)
{
    try
    {
        std::rethrow_exception(p);
    }
    catch (const frontend::PddlError& e)
    {
        nb::object cls = nb::module_::import_("mymyr._errors").attr("PddlError");
        auto or_none = [](const std::string& s) -> nb::object {
            if (s.empty())
                return nb::none();
            return nb::str(s.c_str(), s.size());
        };
        nb::object line = nb::none();
        if (e.line() != 0)
            line = nb::cast(e.line());
        nb::object err = cls(e.message(), or_none(e.path()), line, or_none(e.action()));
        PyErr_SetObject(cls.ptr(), err.ptr());
    }
    catch (const std::filesystem::filesystem_error& e)
    {
        // OSError(errno, strerror, filename) is the subclass of the errno: FileNotFoundError for ENOENT
        const std::error_code& c = e.code();
        nb::object err = nb::handle(PyExc_OSError)(c.value(), c.message(), e.path1().string());
        PyErr_SetObject(reinterpret_cast<PyObject*>(Py_TYPE(err.ptr())), err.ptr());
    }
}
}  // namespace

void bind_frontend(nb::module_& m)
{
    nb::register_exception_translator(translate_frontend_error);

    nb::class_<PyDomain>(m, "Domain",
                         "A PDDL domain, parsed and normalized once by loki. Instantiating problems is thread-safe.")
        .def_static(
            "from_file",
            [](const std::filesystem::path& path, std::string_view rewards) {
                const frontend::Rewards r = rewards_of(rewards);
                nb::gil_scoped_release release;
                return load_domain(path, r);
            },
            "path"_a, nb::kw_only(), "rewards"_a = "refuse",
            "Parse and normalize the domain file. rewards: what to do with PPDDL's rewards, of the domain and its "
            "problems: 'refuse' (PddlError) or 'ignore' (drop them).")
        .def_static(
            "from_string",
            [](std::string_view text, std::string_view rewards) {
                auto copy = std::make_shared<const std::string>(text);
                const frontend::Rewards r = rewards_of(rewards);
                nb::gil_scoped_release release;
                expect_pddl(*copy, "domain", "");
                return PyDomain{frontend::Domain::from_string(*copy, "", {.rewards = r}), copy, ""};
            },
            "text"_a, nb::kw_only(), "rewards"_a = "refuse", "Parse and normalize domain PDDL text (rewards as for "
            "from_file).")
        .def(
            "instantiate",
            [](const PyDomain& self, const std::filesystem::path& problem, bool fast_init, bool collapse_unused_parameters) {
                nb::gil_scoped_release release;
                std::string text = read_problem(problem);
                auto data = self.d->instantiate_file(
                    problem, {.fast_init = fast_init, .collapse_unused_parameters = collapse_unused_parameters});
                return FormalismTask{std::move(data), pddl_source(self, std::move(text), problem.string())};
            },
            "problem"_a, nb::kw_only(), "fast_init"_a = true, "collapse_unused_parameters"_a = true,
            "Instantiate a problem file. fast_init reads :init in one pass instead of through loki; the result is the "
            "same. collapse_unused_parameters removes the action parameters that nothing but their type mentions (no "
            "precondition, effect or effect condition): one action stands for the actions with any object of the type, "
            "written with the first object of the type. False binds them to every object of their type.")
        .def(
            "instantiate_string",
            [](const PyDomain& self, std::string_view text, bool fast_init, bool collapse_unused_parameters) {
                std::string copy(text);
                nb::gil_scoped_release release;
                expect_pddl(copy, "problem", "");
                auto data = self.d->instantiate_string(
                    copy, "", {.fast_init = fast_init, .collapse_unused_parameters = collapse_unused_parameters});
                return FormalismTask{std::move(data), pddl_source(self, std::move(copy), "")};
            },
            "text"_a, nb::kw_only(), "fast_init"_a = true, "collapse_unused_parameters"_a = true,
            "Instantiate problem PDDL text (the options as for instantiate).")
        .def_prop_ro(
            "formalism",
            [](const PyDomain& self) {
                // shares the domain's ownership: the TaskData lives inside it
                return FormalismTask{std::shared_ptr<const formalism::TaskData>(self.d, &self.d->domain_data()), nullptr};
            },
            "The normalized domain alone (mymyr.formalism.NormalizedTask): types, constants (as its objects), "
            "predicates, functions, schemas and the domain's axioms; no initial state and no goal.")
        .def_prop_ro("name", [](const PyDomain& self) { return self.d->name(); },
                     "The name of the PDDL domain.")
        .def_prop_ro("path", [](const PyDomain& self) { return self.d->path(); },
                     "The file the domain was read from (empty for Domain.from_string).")
        .def("__repr__", [](const PyDomain& self) { return "Domain(" + self.d->name() + ")"; });
}
}  // namespace mymyr::python
