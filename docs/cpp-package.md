# C++ package

An installed mymyr package exports CMake targets in the `mymyr::` namespace. `mymyr::core` contains the planning
core; `mymyr::encoding` adds native relational observations; `mymyr::frontend` adds PDDL parsing; `mymyr::cuda` is present
when the package was built with CUDA. Request only
the components the consumer uses:

```cmake
find_package(mymyr CONFIG REQUIRED COMPONENTS core frontend)
target_link_libraries(app PRIVATE mymyr::core mymyr::frontend)
```

For a native source build, install CMake 3.25 or newer and Ninja, and select a C++26 compiler with `CC` and `CXX`
(GCC 16 on Linux, or a suitable Apple Clang/libc++ toolchain on macOS). Export them for both the dependency and
main builds: dependency sub-builds inherit the compiler from the environment. From the checkout root:

```bash
export CMAKE_BUILD_PARALLEL_LEVEL=8
cmake -S dependencies -B build/dependencies -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMYMYR_DEPS_PREFIX="$PWD/build/deps"
cmake --build build/dependencies -j 8
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMYMYR_DEPS_PREFIX="$PWD/build/deps" -DMYMYR_BENCH=OFF
cmake --build build/native -j 8
ctest --test-dir build/native --output-on-failure
cmake --install build/native --prefix "$PWD/build/install"
```

Alternatively, `bash ci/wheel_toolchain.sh "$PWD/build/toolchain"` builds the dependencies under
`build/toolchain/deps`; use that directory as `MYMYR_DEPS_PREFIX`. On Linux it also downloads conda-forge GCC 16;
on macOS it uses the Xcode compiler and `MACOSX_DEPLOYMENT_TARGET` (default 15.0) for the dependencies.

For sanitizer builds, configure a separate build directory with `-DMYMYR_SANITIZE='address;undefined'` or
`-DMYMYR_SANITIZE=thread`. To instrument the parser with ASan too, build its dependencies with ASan as described in
[the superbuild](../dependencies/CMakeLists.txt), select that prefix and add `-DMYMYR_DEPS_SANITIZED=ON`.

Set `mymyr_DIR` to `<prefix>/lib/cmake/mymyr` when configuring a consumer (`build/install` is the prefix above).
An installed wheel contains the same headers and CMake
package; `mymyr.get_include()` returns its header directory and `mymyr.get_cmake_dir()` returns its CMake package
directory. An editable install (`pip install -e .`) has them too, next to its compiled extension in
site-packages; a build tree used through `PYTHONPATH` has none.

The package's C++ headers and static libraries are a source-level interface. Build consumers with C++26 (GCC 16 or
Clang 22 with libc++) and the standard library used to build the package, then rebuild them when mymyr changes. The
plain-C interface in [`mymyr/ext.h`](../include/mymyr/ext.h) provides the stable binary interface.

`mymyr::frontend` reads PDDL with `frontend::Domain` ([`mymyr/frontend/domain.hpp`](../include/mymyr/frontend/domain.hpp))
and takes problems as values with `frontend::ProblemSpec`
([`mymyr/frontend/problem.hpp`](../include/mymyr/frontend/problem.hpp)): `domain->instantiate(spec)` gives the task of
the objects, initial atoms, numeric values and goal, `frontend::problem_text` their PDDL, and `frontend::problem_spec`
the spec of an instantiated task, to change it and instantiate it again. This is
[`Task.from_problem` and `Task.variant`](parsing-and-tasks.md#problems-from-values) of Python.

```cpp
const auto domain = mymyr::frontend::Domain::from_file("blocks/domain.pddl");
mymyr::frontend::ProblemSpec p;
p.objects = {{"a", {}}, {"b", {}}};
p.init = {{"on", {"a", "b"}}, {"ontable", {"b"}}, {"clear", {"a"}}, {"handempty", {}}};
p.goal = {{"on", {"b", "a"}}};
const std::shared_ptr<const mymyr::formalism::TaskData> task = domain->instantiate(p);
```

The `mymyr::cuda` component is built with `-DMYMYR_CUDA=ON`, which needs CUDA 13.4 or newer and CMake 4.4 or newer: its
device code is C++23 (nvcc with the project's GCC 16 as host compiler), while the headers a consumer includes stay
C++26. Its binaries run on NVIDIA drivers 580 or newer; see the [CUDA page](cuda.md).

`mymyr::cuda` is a static library of the host code, and it links `mymyr::cuda_kernels`, the shared library
`libmymyr_cuda_kernels.so` with the device code, which lies next to the static libraries (in a wheel install,
`mymyr/lib`). A consumer needs the CUDA toolkit for the headers and the CUDA runtime, but no nvcc and no GPU to build;
it needs the shared library at run time. CMake puts its directory into the run path of programs in the build tree; a
program that is installed elsewhere needs the library on the loader's path or next to it, for example with
`install(IMPORTED_RUNTIME_ARTIFACTS mymyr::cuda_kernels)` and an `INSTALL_RPATH` that finds it. The static libraries and
the shared library are parts of one build of mymyr: take them from the same install.

The kernels belong to the CUDA runtime of the shared library, which is not the runtime of the program that links it.
Streams, events, graphs and memory pass between the two as between any two libraries. The runtime API does not
resolve the kernel nodes of a CUDA graph that captured work of mymyr: read such a node with the driver API
(`cuGraphKernelNodeGetParams`).

The checked-in [C++ consumer project](../tests/cmake_consumer/) uses `find_package`, links `mymyr::core` and
`mymyr::frontend`, parses a PDDL task, then prints “IW ... plan length ...” from its result. It also has a core-only
mode that reads a normalized task file. The [consumer check script](../ci/check_cmake_consumer.sh) configures, builds
and runs both modes, and with a CUDA install a third that runs a device BrFS
([`cuda_main.cpp`](../tests/cmake_consumer/cuda_main.cpp)). In a wheel install, pass `$(.venv/bin/python -c 'import mymyr; print(mymyr.get_cmake_dir())')` as
the package directory.

```python
import mymyr

print(mymyr.get_include())
print(mymyr.get_cmake_dir())
```
