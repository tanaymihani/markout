# C++ core of markout: the fill simulator for one stock's day (_queue_sim) and the NASDAQ feed
# handler that covers every stock at once (_itch).
#
#   cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release \
#         -Dpybind11_DIR=$(.venv/bin/python -m pybind11 --cmakedir) \
#         -DPython_EXECUTABLE=$PWD/.venv/bin/python
#   cmake --build build/cpp -j            (the same as `make cpp`)
#
# Both modules are written straight into src/markout/lob/, so `from markout.lob import
# _queue_sim, _itch` works in the editable install. The install() rule lets the same file
# serve a scikit-build-core wheel build later.
#
# With -DMARKOUT_SANITIZE=ON it builds neither, but cpp/stress.cpp: the same code under
# AddressSanitizer and UndefinedBehaviorSanitizer, fed with random and broken input
# (`make sanitize`).
cmake_minimum_required(VERSION 3.18)
project(markout_queue_sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MARKOUT_SANITIZE "Build the stress test with sanitizers instead of the Python modules" OFF)

# Some Command Line Tools installs ship a stub usr/include/c++/v1 next to clang that
# shadows the SDK's complete libc++ headers, so even <cstddef> is "not found". If the
# standard headers are unusable, point clang at the SDK's libc++ instead.
include(CheckIncludeFileCXX)
check_include_file_cxx(cstddef MARKOUT_HAVE_CSTDDEF)
set(MARKOUT_LIBCXX "")
if(NOT MARKOUT_HAVE_CSTDDEF AND APPLE AND EXISTS "${CMAKE_OSX_SYSROOT}/usr/include/c++/v1/cstddef")
  message(STATUS "libc++ headers next to the compiler are incomplete; using ${CMAKE_OSX_SYSROOT}/usr/include/c++/v1")
  set(MARKOUT_LIBCXX -nostdinc++ -isystem "${CMAKE_OSX_SYSROOT}/usr/include/c++/v1")
endif()

# -O3, and nothing that could change floating-point results: no -ffast-math, and no
# fused multiply-add contraction (clang contracts a*b+c by default on arm64). The
# output must be bit-identical to the Python reference.
set(MARKOUT_FLAGS ${MARKOUT_LIBCXX} -O3 -ffp-contract=off -Wall -Wextra)

if(MARKOUT_SANITIZE)
  add_executable(stress stress.cpp market.cpp execution.cpp maker.cpp queue_sim.cpp match_cancels.cpp)
  set(MARKOUT_CHECKS -fsanitize=address,undefined -fno-sanitize-recover=all)
  # the standard library's own bounds checks: libstdc++, libc++
  target_compile_definitions(stress PRIVATE _GLIBCXX_ASSERTIONS _LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE)
  target_compile_options(stress PRIVATE ${MARKOUT_FLAGS} -O1 -g -fno-omit-frame-pointer ${MARKOUT_CHECKS})
  target_link_options(stress PRIVATE ${MARKOUT_CHECKS})
  return()
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_queue_sim bindings.cpp queue_sim.cpp match_cancels.cpp)
pybind11_add_module(_itch itch_bindings.cpp market.cpp execution.cpp maker.cpp)

foreach(module _queue_sim _itch)
  target_include_directories(${module} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(${module} PRIVATE ${MARKOUT_FLAGS})
  # $<1:...> stops multi-config generators from appending a per-config subdirectory.
  set_target_properties(${module} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_SOURCE_DIR}/../src/markout/lob>")
endforeach()

install(TARGETS _queue_sim _itch DESTINATION markout/lob)
