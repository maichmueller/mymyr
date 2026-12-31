// Problems from values (frontend/problem.hpp): the task of a spec equals the task of the problem text written here, the
// spec of a task instantiates to that task, and the messages that name an entry.

#include "../support/text.hpp"
#include "mymyr/formalism/pddl_writer.hpp"
#include "mymyr/formalism/text_format.hpp"
#include "mymyr/frontend/domain.hpp"
#include "mymyr/frontend/problem.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <limits>
#include <string>
#include <vector>

using namespace mymyr;
using frontend::ProblemSpec;

namespace
{
constexpr const char* k_domain = R"(
(define (domain depot)
  (:requirements :typing :numeric-fluents :action-costs)
  (:types place thing - object room yard - place box - thing)
  (:constants hall - room)
  (:predicates (at ?t - thing ?p - place) (road ?a ?b - place))
  (:functions (weight ?t - thing) (total-cost))
  (:action move
    :parameters (?t - thing ?a ?b - place)
    :precondition (and (at ?t ?a) (road ?a ?b))
    :effect (and (not (at ?t ?a)) (at ?t ?b) (increase (total-cost) (weight ?t))))))";

constexpr const char* k_problem = R"(
(define (problem two) (:domain depot)
  (:objects y - yard b c - box)
  (:init (at b y) (at c hall) (road y hall) (= (weight b) 0.1) (= (weight c) 3) (= (total-cost) 0))
  (:goal (and (at b hall)))
  (:metric minimize (total-cost))))";

ProblemSpec spec()
{
    ProblemSpec p;
    p.name = "two";
    p.objects = {{"y", {"yard"}}, {"b", {"box"}}, {"C", {"Box"}}};
    p.init = {{"at", {"b", "y"}}, {"at", {"c", "hall"}}, {"road", {"y", "HALL"}}};
    p.values = {{"weight", {"b"}, 0.1}, {"weight", {"c"}, 3}, {"total-cost", {}, 0}};
    p.goal = {{"at", {"b", "hall"}}};
    p.metric = "minimize (total-cost)";
    return p;
}

std::string text_of(const frontend::TaskPtr& t) { return formalism::write_task_text(*t, {.encoding_goal = true}); }

std::string refusal(const frontend::Domain& d, const ProblemSpec& p)
{
    try
    {
        (void)frontend::problem_text(d, p);
    }
    catch (const std::invalid_argument& e)
    {
        return e.what();
    }
    return "";
}
}  // namespace

TEST(Problem, InstantiatesAsTheWrittenProblem)
{
    const auto d = frontend::Domain::from_string(k_domain);
    const auto expected = d->instantiate_string(k_problem);
    EXPECT_EQ(test::tokens(text_of(d->instantiate(spec()))), test::tokens(text_of(expected)));
    EXPECT_TRUE(d->declares_predicate("at"));
    EXPECT_FALSE(d->declares_predicate("box"));
}

TEST(Problem, SpecOfATask)
{
    const auto d = frontend::Domain::from_string(k_domain);
    const auto task = d->instantiate_string(k_problem);
    ProblemSpec p = frontend::problem_spec(*d, *task, k_problem);
    EXPECT_EQ(p.objects.size(), 3u);
    EXPECT_EQ(p.init.size(), 3u);
    EXPECT_EQ(p.values.size(), 3u);
    ASSERT_TRUE(p.goal_text && p.metric);
    EXPECT_EQ(test::tokens(text_of(d->instantiate(p))), test::tokens(text_of(task)));

    const std::vector<std::string> removed{"C"};
    frontend::remove_objects(*d, p, removed);
    EXPECT_EQ(p.objects.size(), 2u);
    EXPECT_EQ(p.init.size(), 2u);
    EXPECT_EQ(p.values.size(), 2u);
    const std::vector<std::string> named{"b"}, constant{"hall"};
    EXPECT_THROW(frontend::remove_objects(*d, p, named), std::invalid_argument);
    EXPECT_THROW(frontend::remove_objects(*d, p, constant), std::invalid_argument);
    EXPECT_EQ(p.objects.size(), 2u);

    // the '-' of a difference is not the one that precedes a type
    ProblemSpec q = spec();
    q.metric = "minimize (- (weight c) (weight b))";
    const std::vector<std::string> first{"c"};
    EXPECT_THROW(frontend::remove_objects(*d, q, first), std::invalid_argument);
}

TEST(Problem, NumbersReadBackExactly)
{
    const auto d = frontend::Domain::from_string(k_domain);
    ProblemSpec p = spec();
    for (const f64 v : {1.0 / 3.0, 1e-300, 1.7976931348623157e308, -2.5, -0.0, 4503599627370497.0})
    {
        p.values[0].value = v;
        const auto task = d->instantiate(p);
        bool found = false;
        for (const auto* values : {&task->static_values, &task->fluent_values})
            for (const auto& x : *values)
                found |= x.value == v;
        EXPECT_TRUE(found) << formalism::pddl_number(v);
    }
}

TEST(Problem, RefusalsNameTheEntry)
{
    const auto d = frontend::Domain::from_string(k_domain);
    auto with = [](auto change) {
        ProblemSpec p = spec();
        change(p);
        return p;
    };
    EXPECT_EQ(refusal(*d, with([](ProblemSpec& p) { p.init.push_back({"on", {"b", "y"}}); })),
              "mymyr: init[3] '(on b y)': there is no predicate 'on'");
    EXPECT_EQ(refusal(*d, with([](ProblemSpec& p) { p.init[1].objects[0] = "zz"; })),
              "mymyr: init[1] '(at zz hall)': there is no object 'zz'");
    EXPECT_EQ(refusal(*d, with([](ProblemSpec& p) { p.goal[0].objects = {"y", "b"}; })),
              "mymyr: goal[0] '(at y b)': object 'y' is of type 'yard', argument 0 of 'at' takes 'thing'");
    EXPECT_EQ(refusal(*d, with([](ProblemSpec& p) { p.values[1].value = std::numeric_limits<f64>::infinity(); })),
              "mymyr: values['(weight c)']: the value is not finite");
    EXPECT_EQ(refusal(*d, with([](ProblemSpec& p) { p.objects.push_back({"b) (:init", {}}); })),
              "mymyr: objects['b) (:init']: not a PDDL name (a letter, then letters, digits, '-' and '_')");
    EXPECT_EQ(refusal(*d, with([](ProblemSpec& p) { p.goal_text = "(at b hall)"; })),
              "mymyr: goal: give either literals or a formula, not both");
    EXPECT_EQ(refusal(*d, with([](ProblemSpec& p) { p.requirements = {":adl) (:init"}; })),
              "mymyr: requirements[0] ':adl) (:init': expected a requirement flag such as ':adl'");
    EXPECT_EQ(refusal(*d, with([](ProblemSpec& p) { p.definitions = {"(:init (at b hall))"}; })),
              "mymyr: definitions[0] '(:init (at b hall))': expected '(:predicates ...)' or '(:derived ...)'");
}

TEST(Problem, GoalLiteralsOfTheProblemsOwnDerivedPredicates)
{
    const auto d = frontend::Domain::from_string(k_domain);
    ProblemSpec p = spec();
    p.requirements = {":derived-predicates"};
    p.definitions = {"(:predicates (done ?x - box))", "(:derived (done ?x - box) (at ?x hall))"};
    p.goal = {{"done", {"b"}}};
    ProblemSpec formula = p;
    formula.goal.clear();
    formula.goal_text = "(and (done b))";
    EXPECT_EQ(test::tokens(text_of(d->instantiate(p))), test::tokens(text_of(d->instantiate(formula))));

    ProblemSpec wrong = p;
    wrong.goal = {{"done", {"y"}}};
    EXPECT_EQ(refusal(*d, wrong),
              "mymyr: goal[0] '(done y)': object 'y' is of type 'yard', argument 0 of 'done' takes 'box'");
    wrong = p;
    wrong.init.push_back({"done", {"b"}});
    EXPECT_EQ(refusal(*d, wrong),
              "mymyr: init[3] '(done b)': 'done' is a derived predicate: its atoms follow from the axioms");
}

TEST(Problem, WronglyTypedGoalAtomOfAProblemText)
{
    const auto d = frontend::Domain::from_string(k_domain);
    try
    {
        (void)d->instantiate_string("(define (problem p) (:domain depot)\n (:objects y - yard b - box)\n"
                                    " (:goal (and (at b hall)\n  (at b b))))");
        FAIL();
    }
    catch (const frontend::PddlError& e)
    {
        EXPECT_EQ(e.message(), "object 'b' has a type incompatible with parameter 1 of 'at'");
        EXPECT_EQ(e.line(), 4u);
    }
}
