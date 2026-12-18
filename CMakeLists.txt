cmake_minimum_required(VERSION 3.20)
project(distributed_vector_db LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT MSVC)
    add_compile_options(-O3 -march=native -Wall -Wextra)
endif()

option(BUILD_CPP_TESTS "Build C++ unit tests" ON)
option(BUILD_PYTHON_BINDINGS "Build Python bindings" OFF)

add_library(vectordb_core STATIC 
    cpp/src/distance.cpp
    cpp/src/wal.cpp
)

target_include_directories(vectordb_core PUBLIC cpp/include)
set_target_properties(vectordb_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

If(BUILD_CPP_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        v1.15.2
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    include(GoogleTest)

    add_executable(test_mp1 tests/test_mp1.cpp)
    target_link_libraries(test_mp1 PRIVATE vectordb_core GTest::gtest_main)
    gtest_discover_tests(test_mp1)

    add_executable(test_wal tests/test_wal.cpp)
    target_link_libraries(test_wal PRIVATE vectordb_core GTest::gtest_main)
    gtest_discover_tests(test_wal)

endif()

if(BUILD_PYTHON_BINDINGS)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_vectordb_core cpp/src/bindings.cpp)
    if(MINGW)
        target_compile_options(_vectordb_core PRIVATE -O2 -fvisibility=default)
        target_link_options(_vectordb_core PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
    target_link_libraries(_vectordb_core PRIVATE vectordb_core)

    install(TARGETS _vectordb_core LIBRARY DESTINATION vectordb)

endif()