# The CUDA backend, in two libraries:
#   - libmymyr_cuda_kernels (mymyr_cuda_kernels), a shared library of every device translation unit (*.cu) with the
#     kernel launchers. It depends on neither Python nor mymyr_core, links the C++ and CUDA runtimes into itself and
#     exports the symbols of kernels.map.in only; kernel_library.hpp says what crosses that boundary. A wheel holds the
#     device code once, in this library, which the Python extension and C++ users both load.
#   - libmymyr_cuda (mymyr_cuda), a static library of the host code, which links to it: the device runtime layer, the
#     uploads, arenas and drivers.
# Included from the top-level CMakeLists.txt when MYMYR_CUDA=ON, after enable_language(CUDA).
#
# Dialects:
#   - host code (*.cpp here, the tests, the Python bindings) is C++26 and built by the project's C++ compiler (GCC 16);
#     it includes <cuda_runtime_api.h>, a C header;
#   - device translation units (*.cu) are compiled by nvcc as C++23 (CUDA_STANDARD) with the project's GCC as nvcc's
#     host compiler (CMAKE_CUDA_HOST_COMPILER). They include only the device-code subset: core/types.hpp,
#     rl/task_arrays_view.hpp, cuda/kernels.hpp, cuda/lifted.hpp, cuda/state_set.hpp (and CUB / Thrust). Launchers
#     exchange PODs, raw pointers and cudaStream_t only, so no standard-library type crosses between the two compilers.

set(MYMYR_CUDA_KERNELS_DIR "" CACHE PATH
    "A directory with a prebuilt libmymyr_cuda_kernels.so of these sources, used instead of compiling the device code")
option(MYMYR_CUDA_LINEINFO "Compile the device code with line information (nvcc -lineinfo) for profilers" ON)

add_library(mymyr_cuda STATIC
    src/runtime.cpp
    src/waits.cpp
    src/deferred_release.cpp
    src/arena.cpp
    src/device_task.cpp
    src/generator.cpp
    src/brfs.cpp
    src/expand.cpp
    src/multi_iw.cpp
    src/rollouts.cpp
)
add_library(mymyr::cuda ALIAS mymyr_cuda)
set_target_properties(mymyr_cuda PROPERTIES EXPORT_NAME cuda POSITION_INDEPENDENT_CODE ON)
# the environment step on the device (cuda/env.hpp, cuda/env_kernels.hpp)
target_sources(mymyr_cuda PRIVATE src/env.cpp)
# lifted action masks and label applicability on the device (cuda/masks.hpp, cuda/mask_kernels.hpp)
target_sources(mymyr_cuda PRIVATE src/masks.cpp)
# batched grounded heuristics, device A* and GBFS (cuda/heuristics.hpp, cuda/astar.hpp, cuda/gbfs.hpp)
target_sources(mymyr_cuda PRIVATE src/heuristics.cpp src/heuristic_tables.cpp src/row_heuristics.cpp src/astar.cpp
                                  src/anytime.cpp src/ehc.cpp src/gbfs.cpp src/numeric_best_first.cpp)
# task tables on the device
target_sources(mymyr_cuda PRIVATE src/device_table.cpp src/table_launch.cpp)
# device state spaces, one task or the instances of a table in waves (cuda/state_space.hpp)
target_sources(mymyr_cuda PRIVATE src/state_space.cpp)
# IW over task tables (cuda/multi_iw.hpp: the searches grouped by instance)
target_sources(mymyr_cuda PRIVATE src/multi_iw_table.cpp)
# the relational encoder on the device: its context and scratch (cuda/encoding.hpp)
target_sources(mymyr_cuda PRIVATE src/encoding.cpp src/encoding_prepared.cpp src/encoding_stream.cpp
                                  src/encoding_collate.cpp)
# the Weisfeiler-Leman refinement of encoded batches (cuda/wl.hpp)
target_sources(mymyr_cuda PRIVATE src/wl.cpp)
# task suites (several domains) on the device: the suite expand and the domain split of a batch
target_sources(mymyr_cuda PRIVATE src/suite_expand.cpp)
# device action costs (cuda/cost_program.hpp: programs over static functions, the state spaces and A*)
target_sources(mymyr_cuda PRIVATE src/cost_program.cpp src/row_costs.cpp)
target_sources(mymyr_cuda PRIVATE src/goal_program.cpp)
# goals of state rows, numeric constraints included (cuda/row_goals.hpp)
target_sources(mymyr_cuda PRIVATE src/row_goals.cpp)
# the searches of a batch (cuda/batch_search.hpp), with the host engine's arithmetic in their keys and costs
target_sources(mymyr_cuda PRIVATE src/batch_search.cpp)
target_include_directories(mymyr_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mymyr_cuda
    PUBLIC mymyr::core mymyr::encoding CUDA::cudart_static
           $<BUILD_INTERFACE:mymyr_cuda_kernels> $<INSTALL_INTERFACE:mymyr::cuda_kernels>
    PRIVATE $<BUILD_INTERFACE:mymyr_warnings>)
target_compile_definitions(mymyr_cuda PUBLIC MYMYR_HAS_CUDA=1)

# ------------------------------------------------------------------------------------------------ the kernel library
# What the host code and the kernel library share: the device code, its launchers' declarations and the public headers.
# Its digest names the kernel library's symbol version, so that the loader refuses a library built from other sources.
# A change to one of these files configures again; a new file is part of the digest from the next configuration on.
file(GLOB_RECURSE _mymyr_kernel_inputs
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cuh ${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp
    ${PROJECT_SOURCE_DIR}/include/mymyr/*.hpp ${PROJECT_SOURCE_DIR}/include/mymyr/*.h)
list(APPEND _mymyr_kernel_inputs ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt ${CMAKE_CURRENT_SOURCE_DIR}/kernels.map.in
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_library.cmake
    ${CMAKE_CURRENT_SOURCE_DIR}/lifted_units.cmake ${CMAKE_CURRENT_SOURCE_DIR}/encoding_units.cmake
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernel_info.cpp)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_mymyr_kernel_inputs})
set(_mymyr_kernel_digest "${MYMYR_VERSION}\n")
foreach(_file IN LISTS _mymyr_kernel_inputs)
    file(SHA256 "${_file}" _hash)
    file(RELATIVE_PATH _name ${PROJECT_SOURCE_DIR} "${_file}")
    string(APPEND _mymyr_kernel_digest "${_name} ${_hash}\n")
endforeach()
string(SHA256 _mymyr_kernel_digest "${_mymyr_kernel_digest}")
string(SUBSTRING "${_mymyr_kernel_digest}" 0 16 MYMYR_CUDA_KERNELS_ID)

if(MYMYR_CUDA_KERNELS_DIR)
    set(_kernels "${MYMYR_CUDA_KERNELS_DIR}/libmymyr_cuda_kernels.so")
    set(_id_file "${MYMYR_CUDA_KERNELS_DIR}/mymyr_cuda_kernels.id")
    if(NOT EXISTS "${_kernels}" OR NOT EXISTS "${_id_file}")
        message(FATAL_ERROR "mymyr: MYMYR_CUDA_KERNELS_DIR=${MYMYR_CUDA_KERNELS_DIR} holds no "
                            "libmymyr_cuda_kernels.so with its mymyr_cuda_kernels.id")
    endif()
    file(STRINGS "${_id_file}" _built_id LIMIT_COUNT 1)
    if(NOT _built_id STREQUAL MYMYR_CUDA_KERNELS_ID)
        message(FATAL_ERROR "mymyr: the kernel library in ${MYMYR_CUDA_KERNELS_DIR} was built from other sources "
                            "(its id is ${_built_id}, that of these sources ${MYMYR_CUDA_KERNELS_ID}); build it again")
    endif()
    add_library(mymyr_cuda_kernels SHARED IMPORTED GLOBAL)
    set_target_properties(mymyr_cuda_kernels PROPERTIES IMPORTED_LOCATION "${_kernels}"
                                                        IMPORTED_SONAME libmymyr_cuda_kernels.so)
    install(FILES "${_kernels}" DESTINATION "${MYMYR_SDK_DIR}lib")
else()
    include(${CMAKE_CURRENT_LIST_DIR}/kernel_library.cmake)
endif()

# The gtests (tests/cuda/test_cuda.cpp) are declared in tests/cpp/CMakeLists.txt, where GTest is found.

# ------------------------------------------------------------------------------------------------ cost measurements
if(MYMYR_BENCH)
    add_executable(mymyr_device_costs_bench ${PROJECT_SOURCE_DIR}/bench/cuda/device_costs_bench.cpp)
    target_link_libraries(mymyr_device_costs_bench PRIVATE mymyr::cuda mymyr_warnings)
    target_compile_definitions(mymyr_device_costs_bench PRIVATE
        MYMYR_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        MYMYR_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
    add_executable(mymyr_device_brfs_bench ${PROJECT_SOURCE_DIR}/bench/cuda/device_brfs_bench.cpp)
    target_link_libraries(mymyr_device_brfs_bench PRIVATE mymyr::cuda mymyr_warnings)
    add_executable(mymyr_device_iw_bench ${PROJECT_SOURCE_DIR}/bench/cuda/device_iw_bench.cpp)
    target_link_libraries(mymyr_device_iw_bench PRIVATE mymyr::cuda mymyr_warnings)
    # random-policy rollouts of device environments
    add_executable(mymyr_device_env_rollout_bench ${PROJECT_SOURCE_DIR}/bench/cuda/device_env_rollout_bench.cpp)
    target_link_libraries(mymyr_device_env_rollout_bench PRIVATE mymyr::cuda mymyr_warnings)
    # the batched device heuristics against the CPU heuristic, device A* and GBFS against the CPU searches
    add_executable(mymyr_device_heuristics_bench ${PROJECT_SOURCE_DIR}/bench/cuda/device_heuristics_bench.cpp)
    target_link_libraries(mymyr_device_heuristics_bench PRIVATE mymyr::cuda mymyr_warnings)
    if(TARGET mymyr_frontend)
        target_link_libraries(mymyr_device_heuristics_bench PRIVATE mymyr::frontend)
    endif()
    # device BrFS on tasks with conditional effects and axioms (text tasks, or PDDL through the front end)
    add_executable(mymyr_device_conditional_bench ${PROJECT_SOURCE_DIR}/bench/cuda/device_conditional_bench.cpp)
    target_link_libraries(mymyr_device_conditional_bench PRIVATE mymyr::cuda mymyr_warnings)
    if(TARGET mymyr_frontend)
        target_link_libraries(mymyr_device_conditional_bench PRIVATE mymyr::frontend)
        target_compile_definitions(mymyr_device_conditional_bench PRIVATE MYMYR_DEVICE_CONDITIONAL_FRONTEND=1)
    endif()
    # mixed-table env steps and expand against single instances, views memory, table construction and upload
    if(TARGET mymyr_frontend)
        add_executable(mymyr_table_bench ${PROJECT_SOURCE_DIR}/bench/cuda/table_bench.cpp)
        target_link_libraries(mymyr_table_bench PRIVATE mymyr::cuda mymyr::frontend mymyr_warnings)
        target_compile_definitions(mymyr_table_bench PRIVATE
            MYMYR_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
            MYMYR_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
        # the device relational encoder on the rows of a task: captured replays, nodes of the graph, scratch
        add_executable(mymyr_device_encoding_bench ${PROJECT_SOURCE_DIR}/bench/cuda/device_encoding_bench.cpp)
        target_link_libraries(mymyr_device_encoding_bench PRIVATE mymyr::cuda mymyr::encoding mymyr::frontend
                                                                  ${CMAKE_DL_LIBS} mymyr_warnings)
        # device state spaces against the host (one large space; many small instances of a table)
        add_executable(mymyr_device_state_space_bench ${PROJECT_SOURCE_DIR}/bench/cuda/device_state_space_bench.cpp)
        target_link_libraries(mymyr_device_state_space_bench PRIVATE mymyr::cuda mymyr::frontend mymyr_warnings)
        target_compile_definitions(mymyr_device_state_space_bench PRIVATE
            MYMYR_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
            MYMYR_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
        # suite batches (several domains) against one batch per domain, env steps and expand
        add_executable(mymyr_task_suite_bench ${PROJECT_SOURCE_DIR}/bench/cuda/task_suite_bench.cpp)
        target_link_libraries(mymyr_task_suite_bench PRIVATE mymyr::cuda mymyr::frontend mymyr_warnings)
        target_compile_definitions(mymyr_task_suite_bench PRIVATE
            MYMYR_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
            MYMYR_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
    endif()
endif()

set_source_files_properties(src/numeric_best_first.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
