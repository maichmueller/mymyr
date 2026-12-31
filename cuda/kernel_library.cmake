# libmymyr_cuda_kernels from its sources (cuda/CMakeLists.txt includes this unless MYMYR_CUDA_KERNELS_DIR names a
# prebuilt one): the device translation units with their launchers, linked into one shared library.

add_library(mymyr_cuda_kernels SHARED
    src/kernel_info.cpp
    src/kernels.cu
    src/lifted.cu
    src/state_set.cu
    src/multi_iw.cu
    src/translate.cu
)
# The toolkit version and GPU code that cuda::build_info() reports: SASS as sm_<n>, PTX as compute_<n>; native, all and
# all-major as the architectures CMake resolved them to.
set(_mymyr_cuda_archs "${CMAKE_CUDA_ARCHITECTURES}")
if(_mymyr_cuda_archs STREQUAL "native" AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    set(_mymyr_cuda_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
elseif(_mymyr_cuda_archs STREQUAL "all" AND CMAKE_CUDA_ARCHITECTURES_ALL)
    set(_mymyr_cuda_archs "${CMAKE_CUDA_ARCHITECTURES_ALL}")
elseif(_mymyr_cuda_archs STREQUAL "all-major" AND CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
    set(_mymyr_cuda_archs "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
endif()
set(_mymyr_cuda_code "")
foreach(_arch IN LISTS _mymyr_cuda_archs)
    if(_arch MATCHES "^([0-9]+[a-z]?)-real$")
        list(APPEND _mymyr_cuda_code "sm_${CMAKE_MATCH_1}")
    elseif(_arch MATCHES "^([0-9]+[a-z]?)-virtual$")
        list(APPEND _mymyr_cuda_code "compute_${CMAKE_MATCH_1}")
    elseif(_arch MATCHES "^([0-9]+[a-z]?)$")
        list(APPEND _mymyr_cuda_code "sm_${CMAKE_MATCH_1}" "compute_${CMAKE_MATCH_1}")
    else()
        list(APPEND _mymyr_cuda_code "${_arch}")
    endif()
endforeach()
list(JOIN _mymyr_cuda_code " " _mymyr_cuda_code)
set_source_files_properties(src/kernel_info.cpp PROPERTIES COMPILE_DEFINITIONS
    "MYMYR_CUDA_TOOLKIT_VERSION=\"${CMAKE_CUDA_COMPILER_VERSION}\";MYMYR_CUDA_CODE=\"${_mymyr_cuda_code}\"")
# the environment step
target_sources(mymyr_cuda_kernels PRIVATE src/env.cu src/env_state.cu)
# action masks and label applicability
target_sources(mymyr_cuda_kernels PRIVATE src/masks.cu src/masks_numeric.cu)
# novelty rewards, prefix masks and hindsight relabels
target_sources(mymyr_cuda_kernels PRIVATE src/rl_ops.cu src/rl_match.cu)
# grounded heuristics and best-first search
target_sources(mymyr_cuda_kernels PRIVATE src/heuristics.cu src/h2.cu src/row_heuristics.cu src/row_distances.cu
                                          src/lm_cut.cu src/astar.cu)
# axiom strata
target_sources(mymyr_cuda_kernels PRIVATE src/axioms.cu)
# the kernel instantiations of the successor generator (conditional effects, wide rows, deep matchers, picks, count
# caches), generated: one translation unit per group of kernels (lifted_units.cmake), so that the compiles are small
# and parallel. The fill kernels of the relational encoder are generated in the same way (encoding_units.cmake). The
# units are object libraries, so that those of the largest kernels can take a job pool of their own.
include(${CMAKE_CURRENT_LIST_DIR}/lifted_units.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/encoding_units.cmake)
add_library(mymyr_cuda_lifted_units OBJECT ${_mymyr_lifted_light_sources})
add_library(mymyr_cuda_lifted_heavy OBJECT ${_mymyr_lifted_heavy_sources})
add_library(mymyr_cuda_encoding_heavy OBJECT ${_mymyr_encoding_heavy_sources})
# multi-instance launches, conditional effects and axioms over task tables
target_sources(mymyr_cuda_kernels PRIVATE src/expand_axioms.cu src/lifted_multi.cu src/lifted_multi_write.cu
                                          src/lifted_multi_pick.cu)
# device state spaces
target_sources(mymyr_cuda_kernels PRIVATE src/state_space.cu)
# the relational encoder
target_sources(mymyr_cuda_kernels PRIVATE src/encoding.cu src/encoding_goal_nodes.cu src/encoding_previous.cu
    src/encoding_sets.cu src/encoding_previous_sets.cu src/encoding_links.cu src/encoding_horizon_nodes.cu
    src/encoding_literals.cu src/encoding_horizon.cu src/encoding_space_horizon.cu src/encoding_rows.cu
    src/encoding_collate.cu)
# its fill kernels, but for the units of mymyr_cuda_encoding_heavy
target_sources(mymyr_cuda_kernels PRIVATE ${_mymyr_encoding_sources})
# the Weisfeiler-Leman refinement, the task suites, action costs, numeric programs, goals of rows and batched searches
target_sources(mymyr_cuda_kernels PRIVATE src/wl.cu src/suite.cu src/row_costs.cu src/numeric.cu src/numeric_multi.cu
    src/numeric_env.cu src/numeric_pad.cu src/row_goals.cu src/batch_search.cu src/tree_search.cu)
# Numeric programs use the CPU's operation order and rounding at every arithmetic instruction.
set_source_files_properties(src/numeric.cu src/numeric_multi.cu src/numeric_env.cu src/masks_numeric.cu src/row_goals.cu
                            src/batch_search.cu src/tree_search.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
# Most of what the encode kernels write is read by later kernels, not by the encoder: their global stores are
# cache-streaming (evict-first), which leaves the L2 to the rows and to the kernels around an encode.
set_source_files_properties(src/encoding.cu src/encoding_goal_nodes.cu src/encoding_previous.cu src/encoding_sets.cu
    src/encoding_previous_sets.cu src/encoding_links.cu src/encoding_horizon_nodes.cu ${_mymyr_encoding_sources}
    ${_mymyr_encoding_heavy_sources} PROPERTIES COMPILE_OPTIONS "-Xptxas=-dscm=cs")

foreach(target mymyr_cuda_kernels mymyr_cuda_lifted_units mymyr_cuda_lifted_heavy mymyr_cuda_encoding_heavy)
    # the headers only: the kernel library links no mymyr library
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(${target} PRIVATE CUDA::cudart_static $<BUILD_INTERFACE:mymyr_warnings>)
    if(MYMYR_CUDA_LINEINFO)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    endif()
    target_compile_definitions(${target} PRIVATE MYMYR_HAS_CUDA=1)
    set_target_properties(${target} PROPERTIES
        CUDA_STANDARD 23
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
        CUDA_RUNTIME_LIBRARY Static
        POSITION_INDEPENDENT_CODE ON)
endforeach()
foreach(units mymyr_cuda_lifted_units mymyr_cuda_lifted_heavy mymyr_cuda_encoding_heavy)
    target_sources(mymyr_cuda_kernels PRIVATE $<TARGET_OBJECTS:${units}>)
endforeach()

# The exported interface and its version (kernels.map.in), and the id that a build against this library checks.
configure_file(kernels.map.in ${CMAKE_CURRENT_BINARY_DIR}/kernels.map @ONLY)
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/mymyr_cuda_kernels.id CONTENT "@MYMYR_CUDA_KERNELS_ID@\n" @ONLY)
# Linked by the C++ compiler. CMake adds no RPATH: the library needs glibc only. (Wheels also drop what a toolchain
# adds to every link: MYMYR_ORIGIN_RUNPATHS_ONLY.)
set_target_properties(mymyr_cuda_kernels PROPERTIES
    LINKER_LANGUAGE CXX
    SKIP_BUILD_RPATH ON
    LINK_DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/kernels.map)
target_link_options(mymyr_cuda_kernels PRIVATE
    LINKER:--version-script=${CMAKE_CURRENT_BINARY_DIR}/kernels.map LINKER:-Bsymbolic-functions)
# A private C++ runtime, its symbols hidden with the others: the process's libstdc++ may be older, and no C++ object
# crosses the library's boundary.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT MYMYR_SANITIZE)
    target_link_options(mymyr_cuda_kernels PRIVATE -static-libstdc++ -static-libgcc LINKER:--exclude-libs,ALL
                        LINKER:--no-undefined)
endif()
install(TARGETS mymyr_cuda_kernels LIBRARY DESTINATION "${MYMYR_SDK_DIR}lib")

# Device translation units need up to about 5 GB per architecture in nvcc's front end and ptxas (1.3 GB on average),
# and the eight units of the largest kernels (conditional effects over 16 or more object-bitset words, the fills of
# definitions whose rows refer to each other) up to about 4.8 GB, and up to 18 GB for sm_100 and sm_120; nvcc
# --threads=<t> builds t architectures of a unit at once, with their memory added up. With Ninja,
# -DCMAKE_JOB_POOLS=cuda_compile=<n> runs at most n of the library's compiles at a time while the rest of the build
# keeps its parallelism; cuda_compile_heavy=<m> additionally bounds the compiles of the largest kernels (the units of
# mymyr_cuda_lifted_heavy and mymyr_cuda_encoding_heavy), which otherwise share cuda_compile.
if(CMAKE_JOB_POOLS MATCHES "(^|;)cuda_compile=[0-9]+")
    set_target_properties(mymyr_cuda_kernels mymyr_cuda_lifted_units PROPERTIES JOB_POOL_COMPILE cuda_compile)
    set_target_properties(mymyr_cuda_lifted_heavy mymyr_cuda_encoding_heavy PROPERTIES JOB_POOL_COMPILE cuda_compile)
endif()
if(CMAKE_JOB_POOLS MATCHES "(^|;)cuda_compile_heavy=[0-9]+")
    set_target_properties(mymyr_cuda_lifted_heavy mymyr_cuda_encoding_heavy
                          PROPERTIES JOB_POOL_COMPILE cuda_compile_heavy)
endif()
