"""mymyr: a data-oriented, lifted-first planning core with free-threaded Python bindings.

    task = mymyr.Task.from_pddl("domain.pddl", "p01.pddl")   # immutable, shared by threads
    s = task.initial_state                                     # a value: hashable, picklable, thread-safe
    for a in task.applicable_actions(s):                       # Action = label (schema, binding), canonical order
        t = task.apply(s, a)
    for a in task.bindings("stack", s, partial={"x": "a"}):  # one schema's actions with parameters fixed
        ...
    s2 = task.state(["(on a b)", "(clear a)"])                 # a state from its atoms (values= for numeric tasks)
    g = task.ground_condition(["(on a b)", "(not (clear c))"])  # formulas: atoms, literals, conditions
    r = mymyr.search.astar(task, goal=g)                       # goal=: ground conditions, any of which counts
    h = task.local()                                           # per-thread handle for hot Python loops
    exp = mymyr.rl.expand(task, states)                        # batched: flat CSR + padded view, zero-copy arrays
    r = mymyr.search.iw(task, max_width=2)                     # searches: iw, siw, brfs, astar, gbfs, beam
    space = mymyr.datasets.state_space(task)                   # state spaces, samplers, object graphs
"""

import os as _os

try:
    from mymyr import _core
except ImportError as error:
    # the loader's message for a CUDA kernel library of another build (its symbol version) or without one
    if "MYMYR_CUDA_KERNELS" not in str(error) and "libmymyr_cuda_kernels" not in str(error):
        raise
    raise ImportError(
        "mymyr: the CUDA kernel library libmymyr_cuda_kernels.so is missing or belongs to another build of mymyr than "
        f"this extension; reinstall mymyr ({error})"
    ) from error
from mymyr import formalism
from mymyr._errors import PddlError
from mymyr._probabilistic import Determinization, Outcome
from mymyr._core import (
    Action,
    ApplicableActions,
    Bindings,
    DLArray,
    GroundConjunctions,
    SlotMap,
    State,
    Task,
    TaskHandle,
    __version__,
    block_cache_bytes,
    build_info,
    free_threaded_build,
    hash_rows,
    trim_block_cache,
    write_pddl,
)
from mymyr._core._formalism import (
    Atom,
    ConjunctiveCondition,
    GroundAtom,
    GroundCondition,
    GroundLiteral,
    Literal,
    Variable,
)
from mymyr import datasets, encoding, rl, search

__all__ = [
    "Action",
    "ApplicableActions",
    "Atom",
    "Bindings",
    "ConjunctiveCondition",
    "DLArray",
    "Determinization",
    "GroundAtom",
    "GroundCondition",
    "GroundConjunctions",
    "GroundLiteral",
    "Literal",
    "Outcome",
    "PddlError",
    "SlotMap",
    "State",
    "Task",
    "TaskHandle",
    "Variable",
    "__version__",
    "block_cache_bytes",
    "build_info",
    "datasets",
    "encoding",
    "formalism",
    "free_threaded_build",
    "get_cmake_dir",
    "get_include",
    "hash_rows",
    "rl",
    "search",
    "trim_block_cache",
    "write_pddl",
]

if hasattr(_core, "Domain"):  # built with the loki front end (MYMYR_FRONTEND, the default)
    from mymyr._core import Domain

    __all__.append("Domain")


# The installed C++ package (headers, CMake package, libraries) sits next to the compiled extension: in a wheel that
# is this package's directory, in an editable install the package directory in site-packages, while the Python
# sources stay in the source tree.
_INSTALL_DIR = _os.path.dirname(_os.path.abspath(_core.__file__))


def get_include() -> str:
    """The include directory of the C++ headers (``mymyr/*.hpp``, and ``mymyr/ext.h`` of the plain-C API).

    The C++ package is a source-level interface: consumers compile with C++26 (GCC 16, or clang 22 with libc++) and
    the C++ standard library the wheel was built with (libstdc++ on Linux, libc++ on macOS), and are rebuilt when
    mymyr changes. The plain-C API in ``mymyr/ext.h`` is the stable binary interface. The directory exists in an
    installed wheel and in an editable install (``pip install -e``), not in an in-tree build.
    """
    return _os.path.join(_INSTALL_DIR, "include")


def get_cmake_dir() -> str:
    """The directory of ``mymyrConfig.cmake``: pass it as ``-Dmymyr_DIR=...`` to CMake and use
    ``find_package(mymyr CONFIG REQUIRED COMPONENTS core encoding frontend)`` for the targets ``mymyr::core``,
    ``mymyr::encoding`` and ``mymyr::frontend`` (and ``mymyr::cuda`` in a CUDA wheel). The libraries are static and carry their
    dependencies, so nothing else needs to be installed.

    Like :func:`get_include`, this is a source-level interface that needs C++26; it exists in an installed wheel and
    in an editable install.
    """
    return _os.path.join(_INSTALL_DIR, "lib", "cmake", "mymyr")
