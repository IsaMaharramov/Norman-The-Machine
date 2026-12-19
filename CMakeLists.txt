cmake_minimum_required(VERSION 3.15...3.31)
project(norman LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(NORMAN_BUILD_PYTHON "Build the Python extension" ON)
option(NORMAN_BUILD_TESTS "Build the native tests" OFF)

find_package(Threads REQUIRED)

set(NORMAN_SOURCES
  cpp/src/reactor.cpp
  cpp/src/axial.cpp
  cpp/src/plant.cpp
  cpp/src/control.cpp
  cpp/src/planner.cpp
)

function(norman_target name)
  target_include_directories(${name} PRIVATE cpp/include)
  target_link_libraries(${name} PRIVATE Threads::Threads)
  if(MSVC)
    target_compile_options(${name} PRIVATE /W4 /O2)
  else()
    target_compile_options(${name} PRIVATE -Wall -Wextra -O3)
  endif()
endfunction()

if(NORMAN_BUILD_PYTHON)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core ${NORMAN_SOURCES} cpp/src/bindings.cpp)
  norman_target(_core)
  install(TARGETS _core DESTINATION norman)
endif()

if(NORMAN_BUILD_TESTS)
  enable_testing()
  add_executable(norman_tests
    ${NORMAN_SOURCES}
    cpp/tests/main.cpp
    cpp/tests/test_reactor.cpp
    cpp/tests/test_axial.cpp
    cpp/tests/test_planner.cpp
  )
  norman_target(norman_tests)
  add_test(NAME norman_tests COMMAND norman_tests)
endif()
