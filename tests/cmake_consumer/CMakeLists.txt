# A downstream C++ project that uses an installed mymyr (a `cmake --install` prefix or the installed wheel):
#
#   cmake -S tests/cmake_consumer -B build/consumer -Dmymyr_DIR=<prefix>/lib/cmake/mymyr
#   cmake --build build/consumer
#   build/consumer/consumer tests/data/pddl/logistics00/domain.pddl tests/cmake_consumer/data/problem.pddl
#
# With -DMYMYR_CONSUMER_FRONTEND=OFF the project uses the core component only and reads a normalized task file
# (tests/cmake_consumer/data/task.txt) instead of PDDL. With -DMYMYR_CONSUMER_CUDA=ON it also builds cuda_consumer, which
# uses the cuda component (it needs the CUDA toolkit, and to search a device):
#
#   build/consumer/cuda_consumer tests/cmake_consumer/data/task.txt
#
# ci/check_cmake_consumer.sh runs them.
cmake_minimum_required(VERSION 3.25)
project(mymyr_cmake_consumer LANGUAGES CXX)

option(MYMYR_CONSUMER_FRONTEND "Use the PDDL front end component" ON)
option(MYMYR_CONSUMER_CUDA "Build cuda_consumer with the cuda component" OFF)
if(MYMYR_CONSUMER_FRONTEND)
    find_package(mymyr CONFIG REQUIRED COMPONENTS core encoding frontend)
else()
    find_package(mymyr CONFIG REQUIRED COMPONENTS core encoding)
endif()

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE mymyr::core mymyr::encoding)
if(MYMYR_CONSUMER_FRONTEND)
    target_link_libraries(consumer PRIVATE mymyr::frontend)
endif()
# A GCC outside the system prefix ships a newer libstdc++ than the loader finds by default.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT APPLE)
    target_link_options(consumer PRIVATE -static-libstdc++ -static-libgcc)
endif()
if(MYMYR_CONSUMER_CUDA)
    find_package(mymyr CONFIG REQUIRED COMPONENTS cuda)
    add_executable(cuda_consumer cuda_main.cpp)
    target_link_libraries(cuda_consumer PRIVATE mymyr::cuda)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT APPLE)
        target_link_options(cuda_consumer PRIVATE -static-libstdc++ -static-libgcc)
    endif()
endif()
