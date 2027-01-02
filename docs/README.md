# mymyr documentation

These pages describe the Python package, optional CUDA backend, plain-C API and C++ package.

- [Getting started](getting-started.md): install a wheel or build from source, parse a task and run a search.
- [API conventions](conventions.md): the option names and defaults, the result fields and the status values every
  module shares.
- [Command line](cli.md): the `mymyr plan`, `validate`, `write` and `info` commands, options and exit codes.
- [Parsing and tasks](parsing-and-tasks.md): PDDL, task and state values, unused parameters, errors, formalism views,
  actions and binding generators.
- [Formula values](formulas.md): atoms, literals, conditions, state checks, pickling and search goals.
- [Search](search.md): breadth-first search, the IW family, best-first search, heuristics, goals, budgets, observers,
  negative action costs and plan validation.
- [Heuristics](heuristics.md): relaxation heuristics, h², set-additive and perfect heuristics, and batches of rows.
- [Datasets](datasets.md): state spaces, generalized state spaces, samplers, knowledge bases, tuple graphs and training rows (also from plans, for behaviour cloning).
- [Reinforcement learning](rl.md): batched expansion, environments on the CPU and on CUDA, captured rollouts, JAX and
  PyTorch, policy helpers over action sets and Gymnasium environments, also for
  [probabilistic tasks](rl.md#probabilistic-tasks) (PPDDL).
- [Native encoding](encoding.md): relational graphs of states as flat arrays, and the relation catalog.
- [The Weisfeiler-Leman hierarchy of an encoding](wl.md): which states, actions and facts an encoding lets a network
  tell apart, after how many layers, and at which level.
- [CUDA](cuda.md): device requirements, supported operations and current task limits.
- [C API](c-api.md): the versioned `mymyr/ext.h` function table and a C consumer.
- [C++ package](cpp-package.md): install layout, CMake targets and a downstream consumer.
- [Release notes](release-notes.md): what a release adds, changed defaults and options, and what they mean for stored
  models.

The executable Python scripts are in [`examples/`](../examples/). They use PDDL fixtures from `tests/data/` so they can
run from the repository root.

## Running the documentation examples

`tests/python/test_docs.py` extracts each fenced `python` block and runs a page's blocks in order in one namespace. A
block marked `python skip-if-no-cuda` needs a CUDA-enabled mymyr build and a visible CUDA device. These blocks are
skipped in CPU-only runs. A block marked `python needs-<module>` (for example `needs-gymnasium`) imports an optional
package and is skipped without it. Keep snippets short and use repository fixtures when a task file is needed.

`tests/python/test_examples.py` runs every `examples/*.py` script in a subprocess. Its optional framework/device
requirements are declared in the test's small example table so CPU-only CI can skip them explicitly.
