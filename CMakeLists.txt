# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.16.3)

if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

project(momentum)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

# Needed by mt_defs.cmake
# For scikit-build-core builds, we use Development.Module (doesn't require libpython-dev)
# For regular builds, we need full Development component
if(SKBUILD)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
else()
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
endif()
include(cmake/mt_defs.cmake)

# Print intro
message(STATUS "")
message(STATUS "============================================")
message(STATUS "                Momentum")
message(STATUS "============================================")
message(STATUS "")

# Print OS and architecture information
message(STATUS "[ System Info ]")
message(STATUS "- Operating System    : ${CMAKE_SYSTEM_NAME}")
message(STATUS "- Processor Arch      : ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "")

# Print build tool information
message(STATUS "[ Build Tools ]")
message(STATUS "- CMake               : ${CMAKE_VERSION}")
message(STATUS "- CMake Generator     : ${CMAKE_GENERATOR}")
message(STATUS "- C Compiler          : ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION}")
message(STATUS "- C++ Compiler        : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
if(MSVC)
  message(STATUS "- CMake Toolchain File: ${CMAKE_TOOLCHAIN_FILE}")
endif()
message(STATUS "")

# Print CMake variables
message(STATUS "[ CMake Variables ]")
mt_print_flags(CMAKE_C_FLAGS)
mt_print_flags(CMAKE_CXX_FLAGS)
mt_print_flags(CMAKE_CUDA_FLAGS)
message(STATUS "")

#===============================================================================
# Build dependencies
#===============================================================================

include(GNUInstallDirs)

#===============================================================================
# Build Options
#===============================================================================

mt_option(BUILD_SHARED_LIBS "Build as shared libraries" ON)

# MOMENTUM_BUILD_WITH_FBXSDK environment variable controls whether FBX SDK is available
# If not set or OFF, MOMENTUM_ENABLE_FBX_SAVING is forced to OFF
# This ensures the open source build only uses FBX SDK when explicitly available
if(DEFINED ENV{MOMENTUM_BUILD_WITH_FBXSDK} AND "$ENV{MOMENTUM_BUILD_WITH_FBXSDK}")
  # FBX SDK is available, allow enabling FBX saving
  mt_option(MOMENTUM_ENABLE_FBX_SAVING "Enable FBX saving via Autodesk FBX SDK (FBX loading always available via OpenFBX)" $ENV{MOMENTUM_BUILD_WITH_FBXSDK})
else()
  # FBX SDK is not available, force FBX saving to OFF
  set(MOMENTUM_ENABLE_FBX_SAVING OFF CACHE BOOL "Enable FBX saving via Autodesk FBX SDK (FBX loading always available via OpenFBX)" FORCE)
  if(DEFINED MOMENTUM_ENABLE_FBX_SAVING_OVERRIDE AND MOMENTUM_ENABLE_FBX_SAVING_OVERRIDE)
    message(WARNING "MOMENTUM_ENABLE_FBX_SAVING was requested but MOMENTUM_BUILD_WITH_FBXSDK environment variable is not set. FBX SDK support requires MOMENTUM_BUILD_WITH_FBXSDK=ON. Forcing MOMENTUM_ENABLE_FBX_SAVING to OFF.")
  endif()
endif()
mt_option(MOMENTUM_BUILD_IO_USD "Build USD I/O support" OFF)
mt_option(MOMENTUM_BUILD_PYMOMENTUM "Build Python binding" OFF)
mt_option(MOMENTUM_USE_SYSTEM_MOMENTUM "Build PyMomentum against an installed momentum" OFF)
mt_option(MOMENTUM_BUILD_TORCH_EXTENSIONS "Build PyMomentum modules that link against the PyTorch C++ API" ON)
mt_option(MOMENTUM_BUILD_CUDA_RASTERIZER "Build the CUDA rasterizer and PyMomentum binding" OFF)
mt_option(MOMENTUM_BUILD_TESTING "Enable building tests" OFF)
mt_option(MOMENTUM_BUILD_EXAMPLES "Enable building examples" OFF)
mt_option(MOMENTUM_BUILD_RERUN "Build native Rerun C++ visualization support" ON)
mt_option(MOMENTUM_ENABLE_PROFILING "Enable building with profiling annotations" OFF)
mt_option(MOMENTUM_ENABLE_SIMD "Enable building with SIMD instructions" ON)
mt_option(MOMENTUM_SINGLE_THREADED "Run all Momentum work serially on the calling thread, without dispenso" OFF)
mt_option(MOMENTUM_INSTALL_EXAMPLES "Install examples" OFF)
mt_option(MOMENTUM_USE_SYSTEM_GOOGLETEST "Use GoogleTest installed in system" OFF)
mt_option(MOMENTUM_USE_SYSTEM_MDSPAN "Use mdspan installed in system" OFF)
mt_option(MOMENTUM_USE_SYSTEM_PYBIND11 "Use pybind11 installed in system" OFF)
mt_option(MOMENTUM_USE_SYSTEM_RERUN_CPP_SDK "Use Rerun C++ SDK installed in system" OFF)
mt_option(MOMENTUM_USE_SYSTEM_TRACY "Use Tracy installed in system" OFF)

if(MOMENTUM_ENABLE_PROFILING AND CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
  # Force disable profiling on Mac x86 to avoid initialization failure:
  # "Tracy Profiler initialization failure: CPU doesn't support invariant TSC."
  # Defining TRACY_NO_INVARIANT_CHECK=1 or TRACY_TIMER_FALLBACK is not recommended,
  # as it may lead to inaccurate profiling results.
  message(WARNING "MOMENTUM_ENABLE_PROFILING was set to ON, but Tracy profiling is not supported on Mac x86 due to CPU incompatibility. Disabling profiling.")
  set(MOMENTUM_ENABLE_PROFILING OFF CACHE BOOL "Enable building with profiling annotations" FORCE)
endif()

if(MOMENTUM_SINGLE_THREADED AND MOMENTUM_BUILD_PYMOMENTUM)
  message(FATAL_ERROR "MOMENTUM_SINGLE_THREADED does not support MOMENTUM_BUILD_PYMOMENTUM: PyMomentum uses Dispenso directly.")
endif()

if(MOMENTUM_INSTALL_EXAMPLES AND NOT MOMENTUM_BUILD_EXAMPLES)
  message(WARNING "MOMENTUM_INSTALL_EXAMPLES is ON, but MOMENTUM_BUILD_EXAMPLES is OFF. No examples will be built or installed.")
endif()

mt_print_options()

if(MOMENTUM_BUILD_CUDA_RASTERIZER)
  if(CMAKE_VERSION VERSION_LESS 3.18)
    message(FATAL_ERROR "MOMENTUM_BUILD_CUDA_RASTERIZER requires CMake 3.18 or newer")
  endif()
  # enable_language(CUDA) also takes the architectures from the CUDAARCHS environment variable.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    message(FATAL_ERROR "Set CMAKE_CUDA_ARCHITECTURES when enabling MOMENTUM_BUILD_CUDA_RASTERIZER")
  endif()
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "MOMENTUM_BUILD_CUDA_RASTERIZER requires a CUDA compiler")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

#===============================================================================
# Find dependencies
#===============================================================================

# 3rd party
find_package(Ceres CONFIG REQUIRED)
find_package(CLI11 CONFIG REQUIRED)
if(NOT MOMENTUM_SINGLE_THREADED)
  find_package(Dispenso CONFIG REQUIRED)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # GCC 14 reports noisy -Wstringop-overflow diagnostics from Dispenso's
    # vendored moodycamel queue during template instantiation. The include
    # directories are already marked as system, but the warning still appears in
    # every translation unit using dispenso::parallel_for and overwhelms CI logs.
    target_compile_options(Dispenso::dispenso INTERFACE -Wno-stringop-overflow)
  endif()
endif()
find_package(drjit CONFIG REQUIRED)
# DrJit's debug assertions emit jit_raise references when NDEBUG is unset. Keep
# drjit-core out of release builds to avoid pulling large transitive libraries
# into wheels.
set(momentum_drjit_core_debug_link "$<$<CONFIG:Debug>:drjit-core>")
find_package(Eigen3 CONFIG REQUIRED)
if(DEFINED Eigen3_VERSION AND
   (Eigen3_VERSION VERSION_LESS 5.0.0 OR Eigen3_VERSION VERSION_GREATER_EQUAL 5.1.0))
  message(FATAL_ERROR "Momentum requires Eigen 5.0.x; found ${Eigen3_VERSION}")
endif()
find_package(ezc3d CONFIG REQUIRED)
find_package(Microsoft.GSL CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(fx-gltf CONFIG REQUIRED)
find_package(indicators 2.3 CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(openfbx CONFIG REQUIRED)

set(momentum_needs_openfbx_debug_target OFF)
if(MSVC AND (CMAKE_CONFIGURATION_TYPES OR CMAKE_BUILD_TYPE STREQUAL "Debug"))
  set(momentum_needs_openfbx_debug_target ON)
endif()

set(momentum_openfbx_link_libraries OpenFBX)
if(momentum_needs_openfbx_debug_target)
  include(FetchContent)

  # The conda-forge Windows package only provides a Release OpenFBX static
  # library. Use it for normal builds and wheels, but build OpenFBX from source
  # for MSVC Debug so its runtime library matches the rest of the Debug build.
  FetchContent_Declare(
    momentum_openfbx
    GIT_REPOSITORY https://github.com/nem0/OpenFBX.git
    GIT_TAG v0.9
    SOURCE_SUBDIR runtime
  )
  FetchContent_MakeAvailable(momentum_openfbx)

  add_library(momentum_openfbx_debug STATIC EXCLUDE_FROM_ALL
    "${momentum_openfbx_SOURCE_DIR}/src/ofbx.cpp"
  )
  target_include_directories(momentum_openfbx_debug
    PUBLIC "${momentum_openfbx_SOURCE_DIR}/src"
  )
  target_link_libraries(momentum_openfbx_debug
    PRIVATE
      $<IF:$<TARGET_EXISTS:libdeflate::libdeflate_shared>,libdeflate::libdeflate_shared,libdeflate::libdeflate_static>
  )
  target_compile_definitions(momentum_openfbx_debug PRIVATE _LARGEFILE64_SOURCE)
  set_target_properties(momentum_openfbx_debug PROPERTIES
    OUTPUT_NAME OpenFBX
    POSITION_INDEPENDENT_CODE ON
  )

  set(momentum_openfbx_link_libraries
    "$<BUILD_INTERFACE:$<$<CONFIG:Debug>:momentum_openfbx_debug>>"
    "$<BUILD_INTERFACE:$<$<NOT:$<CONFIG:Debug>>:OpenFBX>>"
    "$<INSTALL_INTERFACE:OpenFBX>"
  )
endif()
if(MOMENTUM_BUILD_IO_USD)
  find_package(pxr CONFIG REQUIRED HINTS ${CMAKE_INSTALL_PREFIX} ${CMAKE_INSTALL_PREFIX}/cmake)
  find_package(TBB CONFIG REQUIRED)
endif()
find_package(re2 MODULE REQUIRED)
find_package(spdlog CONFIG REQUIRED)
if(MSVC AND MOMENTUM_BUILD_CUDA_RASTERIZER)
  # spdlog 1.16 and older add /Zc:__cplusplus for every language, and nvcc reads it as an input
  # file, so hand it to the host compiler in CUDA sources.
  get_target_property(_spdlog_options spdlog::spdlog_header_only INTERFACE_COMPILE_OPTIONS)
  if(_spdlog_options)
    list(
      TRANSFORM _spdlog_options
      REPLACE "^/Zc:__cplusplus$"
      "$<IF:$<COMPILE_LANGUAGE:CUDA>,-Xcompiler=/Zc:__cplusplus,/Zc:__cplusplus>"
    )
    set_target_properties(
      spdlog::spdlog_header_only PROPERTIES INTERFACE_COMPILE_OPTIONS "${_spdlog_options}"
    )
  endif()
endif()
find_package(urdfdom CONFIG REQUIRED)

if(MOMENTUM_USE_SYSTEM_MDSPAN)
  find_package(mdspan CONFIG REQUIRED)
else()
  # Use standalone mdspan (header-only) instead of full Kokkos.
  # Full Kokkos with CUDA sets CMAKE_CXX_COMPILER to nvcc_wrapper globally,
  # which breaks pybind11 compilation. We only need mdspan headers.
  include(FetchContent)
  FetchContent_Declare(mdspan
    URL https://github.com/kokkos/mdspan/archive/refs/heads/stable.tar.gz
  )
  set(MDSPAN_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
  set(MDSPAN_ENABLE_BENCHMARKS OFF CACHE BOOL "" FORCE)
  set(MDSPAN_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(mdspan)
endif()

if(MOMENTUM_BUILD_RERUN)
  if(MOMENTUM_USE_SYSTEM_RERUN_CPP_SDK)
    find_package(rerun_sdk CONFIG REQUIRED)
  else()
    include(FetchContent)
    FetchContent_Declare(rerun_sdk
      URL https://github.com/rerun-io/rerun/releases/download/0.31.3/rerun_cpp_sdk.zip
    )
    FetchContent_MakeAvailable(rerun_sdk)
  endif()

  # Workaround for Arrow build failure in cibuildwheel
  if(TARGET arrow_shared)
    # If arrow_shared is already defined (e.g. by rerun_sdk), ensure we don't try to build it again
    # or if it's an imported target, we are good.
  elseif(TARGET Arrow::arrow_shared)
    # System arrow found
  else()
    # If rerun_sdk didn't provide arrow, we might need to find it
    if(MOMENTUM_USE_SYSTEM_RERUN_CPP_SDK)
      find_package(Arrow CONFIG REQUIRED)
    endif()
  endif()
endif()

if(MOMENTUM_ENABLE_PROFILING)
  if(MOMENTUM_USE_SYSTEM_TRACY)
    find_package(Tracy CONFIG REQUIRED)
  else()
    include(FetchContent)
    FetchContent_Declare(tracy
      GIT_REPOSITORY https://github.com/wolfpld/tracy.git
      GIT_TAG v0.11.1
      GIT_SHALLOW TRUE
      GIT_PROGRESS TRUE
    )
    FetchContent_MakeAvailable(tracy)
    if(MSVC)
      target_compile_options(TracyClient PRIVATE /W0)
    else()
      target_compile_options(TracyClient PRIVATE -w)
    endif()
  endif()
endif()

#===============================================================================
# Compiler Settings
#===============================================================================

if(MOMENTUM_BUILD_TESTING OR MOMENTUM_BUILD_PYMOMENTUM)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  # GCC emits very noisy psABI notes for arm64 vector and Eigen types after its
  # GCC 10 ABI correction. We build the wheel with one toolchain, so these notes
  # do not indicate a mixed-ABI problem and only obscure real warnings in CI.
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wno-psabi>)
endif()

if(MSVC)
  # C/C++ only: nvcc treats unknown slash options as input files.
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>)
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
endif()

# Build only PyMomentum, linking the momentum and axel libraries that are
# already installed (e.g. by the momentum-cpp package) instead of rebuilding them.
if(MOMENTUM_USE_SYSTEM_MOMENTUM)
  if(NOT MOMENTUM_BUILD_PYMOMENTUM)
    message(FATAL_ERROR "MOMENTUM_USE_SYSTEM_MOMENTUM requires MOMENTUM_BUILD_PYMOMENTUM")
  endif()
  if(CMAKE_VERSION VERSION_LESS 3.18)
    message(FATAL_ERROR "MOMENTUM_USE_SYSTEM_MOMENTUM requires CMake 3.18 or newer")
  endif()
  find_package(momentum CONFIG REQUIRED)
  # Map the in-tree target names used by pymomentum to the exported targets.
  add_library(axel ALIAS axel::axel)
  foreach(_target
      camera character character_sequence_solver character_solver common diff_ik
      io_bvh io_character io_fbx io_file_save_options io_gltf io_legacy_json
      io_marker io_obj io_shape io_skeleton io_urdf io_usd marker_tracker math
      momentum process_markers rasterizer rasterizer_cuda skeleton solver)
    if(TARGET momentum::${_target})
      add_library(${_target} ALIAS momentum::${_target})
    endif()
  endforeach()
  # Not installed, but used by pymomentum.geometry_test_utils.
  mt_library(
    NAME character_test_helpers
    HEADERS_VARS character_test_helpers_public_headers
    SOURCES_VARS character_test_helpers_sources
    PUBLIC_LINK_LIBRARIES
      character
    NO_INSTALL
  )
  add_subdirectory(pymomentum)
  return()
endif()

# 1st party
# TODO: Make Axel as a separate project and change to find_package(axel CONFIG REQUIRED)
add_subdirectory(axel)

#===============================================================================
# Build momentum
#===============================================================================

mt_library(
  NAME progress_bar
  HEADERS_VARS progress_bar_public_headers
  SOURCES_VARS progress_bar_sources
  PUBLIC_LINK_LIBRARIES
    indicators::indicators
)

mt_library(
  NAME common
  HEADERS_VARS common_public_headers
  SOURCES_VARS common_sources
  PUBLIC_LINK_LIBRARIES
    fmt::fmt-header-only
    progress_bar
    spdlog::spdlog_header_only
  PUBLIC_COMPILE_DEFINITIONS
    MOMENTUM_WITH_SPDLOG=1
)

# Momentum's internal parallel loops use Dispenso unless built single-threaded.
if(MOMENTUM_SINGLE_THREADED)
  set(momentum_parallel_link_libraries)
else()
  set(momentum_parallel_link_libraries Dispenso::dispenso)
endif()

mt_library(
  NAME parallel
  HEADERS_VARS parallel_public_headers
  PUBLIC_LINK_LIBRARIES
    common
    ${momentum_parallel_link_libraries}
)

mt_library(
  NAME simd
  HEADERS_VARS simd_public_headers
  PUBLIC_LINK_LIBRARIES
    Eigen3::Eigen
    drjit
    # DrJit's debug assertions emit jit_raise references when NDEBUG is unset.
    ${momentum_drjit_core_debug_link}
)

mt_library(
  NAME camera
  HEADERS_VARS
    camera_public_headers
  SOURCES_VARS
    camera_sources
  PUBLIC_LINK_LIBRARIES
    simd
    drjit
    Eigen3::Eigen
)

mt_library(
  NAME fmt_eigen
  HEADERS_VARS fmt_eigen_public_headers
  PUBLIC_LINK_LIBRARIES
    fmt::fmt-header-only
    Eigen3::Eigen
)

mt_library(
  NAME online_qr
  HEADERS_VARS online_qr_public_headers
  SOURCES_VARS online_qr_sources
  PUBLIC_LINK_LIBRARIES
    common
    fmt_eigen
    Eigen3::Eigen
    Microsoft.GSL::GSL
)

mt_library(
  NAME math
  HEADERS_VARS math_public_headers
  SOURCES_VARS math_sources
  PUBLIC_LINK_LIBRARIES
    common
    fmt_eigen
    online_qr
    Eigen3::Eigen
    Microsoft.GSL::GSL
  PRIVATE_LINK_LIBRARIES
    axel
)

mt_library(
  NAME coordinate_system
  HEADERS_VARS coordinate_system_public_headers
  SOURCES_VARS coordinate_system_sources
  PUBLIC_LINK_LIBRARIES
    math
)

mt_library(
  NAME simd_generalized_loss
  HEADERS_VARS simd_generalized_loss_public_headers
  SOURCES_VARS simd_generalized_loss_sources
  PUBLIC_LINK_LIBRARIES
    math
    simd
)

mt_library(
  NAME skeleton
  HEADERS_VARS skeleton_public_headers
  SOURCES_VARS skeleton_sources
  PUBLIC_LINK_LIBRARIES
    common
    math
    Eigen3::Eigen
    Microsoft.GSL::GSL
)

mt_library(
  NAME character
  HEADERS_VARS character_public_headers
  SOURCES_VARS character_sources
  PUBLIC_LINK_LIBRARIES
    common
    math
    skeleton
    axel
    Eigen3::Eigen
    Microsoft.GSL::GSL
  PRIVATE_LINK_LIBRARIES
    parallel
)

mt_library(
  NAME character_test_helpers
  HEADERS_VARS character_test_helpers_public_headers
  SOURCES_VARS character_test_helpers_sources
  PUBLIC_LINK_LIBRARIES
    character
  NO_INSTALL
)

mt_library(
  NAME solver
  HEADERS_VARS solver_public_headers
  SOURCES_VARS solver_sources
  PUBLIC_LINK_LIBRARIES
    common
    math
    Eigen3::Eigen
    Microsoft.GSL::GSL
)

mt_library(
  NAME character_solver
  HEADERS_VARS character_solver_public_headers
  SOURCES_VARS character_solver_sources
  PUBLIC_LINK_LIBRARIES
    camera
    character
    solver
    axel
    Eigen3::Eigen
    Microsoft.GSL::GSL
  PRIVATE_LINK_LIBRARIES
    parallel
)

mt_library(
  NAME character_solver_simd
  HEADERS_VARS character_solver_simd_public_headers
  SOURCES_VARS character_solver_simd_sources
  PUBLIC_LINK_LIBRARIES
    character_solver
    simd
  PRIVATE_LINK_LIBRARIES
    parallel
)

mt_library(
  NAME character_sequence_solver
  HEADERS_VARS character_sequence_solver_public_headers
  SOURCES_VARS character_sequence_solver_sources
  PUBLIC_LINK_LIBRARIES
    character_solver
    Eigen3::Eigen
    Microsoft.GSL::GSL
  PRIVATE_LINK_LIBRARIES
    parallel
)

mt_library(
  NAME momentum
  PUBLIC_LINK_LIBRARIES
    common
    simd
    online_qr
    math
    solver
    skeleton
    character
    character_solver
    character_solver_simd
    character_sequence_solver
)

mt_library(
  NAME diff_ik
  HEADERS_VARS diff_ik_public_headers
  SOURCES_VARS diff_ik_sources
  PUBLIC_LINK_LIBRARIES
    character_solver
    Ceres::ceres
    ${momentum_parallel_link_libraries}
)

mt_library(
  NAME io_common
  HEADERS_VARS io_common_public_headers
  SOURCES_VARS io_common_sources
  PUBLIC_LINK_LIBRARIES
    common
    Microsoft.GSL::GSL
)

mt_library(
  NAME io_skeleton
  HEADERS_VARS io_skeleton_public_headers
  SOURCES_VARS io_skeleton_sources
  PUBLIC_LINK_LIBRARIES
    character
  PRIVATE_LINK_LIBRARIES
    io_common
    nlohmann_json::nlohmann_json
    re2::re2
)

mt_library(
  NAME io_shape
  HEADERS_VARS io_shape_public_headers
  SOURCES_VARS io_shape_sources
  PUBLIC_LINK_LIBRARIES
    character
)

if(MOMENTUM_ENABLE_FBX_SAVING)
  find_package(FbxSdk MODULE REQUIRED)

  # Fix FBX SDK header typos for Clang 19 compatibility
  set(_fbx_header "${FBXSDK_INCLUDE_DIR}/fbxsdk/core/base/fbxredblacktree.h")
  if(EXISTS "${_fbx_header}")
    file(READ "${_fbx_header}" _content)
    string(REPLACE "mLefttChild" "mLeftChild" _content "${_content}")
    string(REPLACE "mRighttChild" "mRightChild" _content "${_content}")
    set(_patched_header "${CMAKE_BINARY_DIR}/fbxsdk_patched/fbxsdk/core/base/fbxredblacktree.h")
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/fbxsdk_patched/fbxsdk/core/base")
    file(WRITE "${_patched_header}" "${_content}")
    target_include_directories(fbxsdk::fbxsdk BEFORE INTERFACE "${CMAKE_BINARY_DIR}/fbxsdk_patched")
  endif()

  set(io_fbx_private_link_libraries fbxsdk::fbxsdk)
else()
  # When FBX SDK is not available, use OpenFBX-only mode (OpenFBX is always available)
  set(io_fbx_private_link_libraries )
endif()

# Header-only library for file save options
mt_library(
  NAME io_file_save_options
  HEADERS_VARS
    io_file_save_options_public_headers
)

mt_library(
  NAME io_json_utils
  HEADERS_VARS io_json_utils_public_headers
  SOURCES_VARS io_json_utils_sources
  PUBLIC_LINK_LIBRARIES
    character
    nlohmann_json::nlohmann_json
  PRIVATE_LINK_LIBRARIES
    common
    math
)

mt_library(
  NAME io_fbx
  HEADERS_VARS
    io_fbx_public_headers
  PRIVATE_HEADERS_VARS
    io_fbx_private_headers
  SOURCES_VARS
    io_fbx_sources
  PUBLIC_LINK_LIBRARIES
    io_file_save_options
    io_skeleton
  PRIVATE_LINK_LIBRARIES
    io_common
    io_json_utils
    ${io_fbx_private_link_libraries}
    ${momentum_openfbx_link_libraries}
)

if(MOMENTUM_ENABLE_FBX_SAVING)
  target_compile_definitions(io_fbx PRIVATE MOMENTUM_WITH_FBX_SDK)
endif()

mt_library(
  NAME io_gltf
  HEADERS_VARS
    io_gltf_public_headers
  PRIVATE_HEADERS_VARS
    io_gltf_private_headers
  SOURCES_VARS io_gltf_sources
  PUBLIC_LINK_LIBRARIES
    character
    coordinate_system
    io_common
    io_file_save_options
    io_json_utils
    io_skeleton
    fx-gltf::fx-gltf
  PRIVATE_LINK_LIBRARIES
    nlohmann_json::nlohmann_json
)

mt_library(
  NAME io_urdf
  HEADERS_VARS
    io_urdf_public_headers
  PRIVATE_HEADERS_VARS
    io_urdf_private_headers
  SOURCES_VARS io_urdf_sources
  PUBLIC_LINK_LIBRARIES
    character
    io_common
    io_skeleton
    urdfdom::urdf_parser
)

if(MOMENTUM_BUILD_IO_USD)
  mt_library(
    NAME io_usd
    HEADERS_VARS io_usd_public_headers
    PRIVATE_HEADERS_VARS io_usd_private_headers
    SOURCES_VARS io_usd_sources
    PUBLIC_LINK_LIBRARIES
      character
      io_common
      io_file_save_options
      io_json_utils
      io_skeleton
    PRIVATE_LINK_LIBRARIES
      usd
      usdGeom
      usdSkel
      TBB::tbb
      Python3::Python  # Conda USD has Python symbols on both Linux and macOS
  )
  set(io_usd_library io_usd)
else()
  set(io_usd_library )
endif()

mt_library(
  NAME io_legacy_json
  HEADERS_VARS io_legacy_json_public_headers
  SOURCES_VARS io_legacy_json_sources
  PUBLIC_LINK_LIBRARIES
    character
    io_common
    io_skeleton
    nlohmann_json::nlohmann_json
)

mt_library(
  NAME io_bvh
  HEADERS_VARS io_bvh_public_headers
  SOURCES_VARS io_bvh_sources
  PUBLIC_LINK_LIBRARIES
    character
    io_common
)

mt_library(
  NAME io_obj
  HEADERS_VARS io_obj_public_headers
  SOURCES_VARS io_obj_sources
  PUBLIC_LINK_LIBRARIES
    character
    io_common
)

mt_library(
  NAME io_motion
  HEADERS_VARS io_motion_public_headers
  SOURCES_VARS io_motion_sources
  PUBLIC_LINK_LIBRARIES
    character
)

mt_library(
  NAME io_marker
  HEADERS_VARS io_marker_public_headers
  SOURCES_VARS io_marker_sources
  PUBLIC_LINK_LIBRARIES
    character
    coordinate_system
  PRIVATE_LINK_LIBRARIES
    io_common
    io_gltf
    io_fbx
    ezc3d
)

mt_library(
  NAME io_character
  HEADERS_VARS io_public_headers
  SOURCES_VARS io_sources
  PUBLIC_LINK_LIBRARIES
    character
    io_fbx
    io_file_save_options
    io_gltf
    io_skeleton
  PRIVATE_LINK_LIBRARIES
    io_shape
    fmt::fmt
)

mt_library(
  NAME io
  PUBLIC_LINK_LIBRARIES
    io_bvh
    io_character
    io_common
    io_legacy_json
    io_marker
    io_obj
    io_motion
    io_shape
    ${io_usd_library}
)

mt_library(
  NAME marker_tracker
  HEADERS_VARS
    marker_tracker_public_headers
  SOURCES_VARS
    marker_tracker_sources
  PUBLIC_LINK_LIBRARIES
    character_sequence_solver
    character_solver
)

mt_library(
  NAME app_utils
  HEADERS_VARS
    app_utils_public_headers
  SOURCES_VARS
    app_utils_sources
  PUBLIC_LINK_LIBRARIES
    character
    marker_tracker
    CLI11::CLI11
  PRIVATE_LINK_LIBRARIES
    io
)

mt_library(
  NAME process_markers
  HEADERS_VARS
    process_markers_public_headers
  SOURCES_VARS
    process_markers_sources
  PUBLIC_LINK_LIBRARIES
    app_utils
    marker_tracker
    skeleton
  PRIVATE_LINK_LIBRARIES
    io_marker
)

mt_library(
  NAME rasterizer
  HEADERS_VARS
    rasterizer_public_headers
  SOURCES_VARS
    rasterizer_sources
  PUBLIC_LINK_LIBRARIES
    camera
    common
    drjit
    Eigen3::Eigen
    mdspan::mdspan
    Microsoft.GSL::GSL
  PUBLIC_COMPILE_DEFINITIONS
    MDSPAN_USE_PAREN_OPERATOR=1
)

if(MOMENTUM_BUILD_CUDA_RASTERIZER)
  # The static CUDA runtime by default, so modules such as the wheels' _renderer_cuda need only the
  # NVIDIA driver, not a matching libcudart. CMAKE_CUDA_RUNTIME_LIBRARY=Shared selects the shared one.
  string(TOUPPER "${CMAKE_CUDA_RUNTIME_LIBRARY}" _rasterizer_cuda_runtime_kind)
  if(_rasterizer_cuda_runtime_kind STREQUAL "SHARED")
    set(_rasterizer_cuda_runtime CUDA::cudart)
  else()
    set(_rasterizer_cuda_runtime CUDA::cudart_static)
  endif()
  mt_library(
    NAME rasterizer_cuda
    HEADERS_VARS
      rasterizer_cuda_public_headers
    PRIVATE_HEADERS_VARS
      rasterizer_cuda_private_headers
    SOURCES_VARS
      rasterizer_cuda_sources
    PUBLIC_LINK_LIBRARIES
      camera
      common
      ${_rasterizer_cuda_runtime}
      Eigen3::Eigen
    PRIVATE_LINK_LIBRARIES
      rasterizer
  )
  set_target_properties(rasterizer_cuda PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
  )
endif()

if(MOMENTUM_BUILD_RERUN)
  mt_library(
    NAME rerun_eigen_adapters
    HEADERS_VARS
      rerun_eigen_adapters_public_headers
    PUBLIC_LINK_LIBRARIES
      Eigen3::Eigen
      rerun_sdk
  )

  mt_library(
    NAME rerun
    HEADERS_VARS
      rerun_public_headers
    SOURCES_VARS
      rerun_sources
    PUBLIC_LINK_LIBRARIES
      character
      rerun_sdk
    PRIVATE_LINK_LIBRARIES
      rerun_eigen_adapters
      axel
  )

  mt_library(
    NAME rerun_sink
    HEADERS_VARS
      rerun_sink_public_headers
    SOURCES_VARS
      rerun_sink_sources
    PUBLIC_LINK_LIBRARIES
      rerun
      CLI11::CLI11
    PRIVATE_LINK_LIBRARIES
      common
  )
endif()

#===============================================================================
# Tests
#===============================================================================

if(MOMENTUM_BUILD_TESTING)
  find_package(Boost CONFIG REQUIRED)

  enable_testing()
  mt_setup_gtest()

  mt_library(
    NAME test_helpers
    HEADERS_VARS test_helpers_public_headers
    SOURCES_VARS test_helpers_sources
    PUBLIC_LINK_LIBRARIES
      common
      GTest::gtest
    PRIVATE_LINK_LIBRARIES
      Boost::boost
    NO_INSTALL
  )

  mt_library(
    NAME character_test_helpers_gtest
    HEADERS_VARS character_test_helpers_gtest_public_headers
    SOURCES_VARS character_test_helpers_gtest_sources
    PUBLIC_LINK_LIBRARIES
      character
    PRIVATE_LINK_LIBRARIES
      GTest::gmock
      GTest::gtest
    NO_INSTALL
  )

  mt_library(
    NAME solver_test_helper
    HEADERS_VARS solver_test_helper_public_headers
    PUBLIC_LINK_LIBRARIES
      solver
    NO_INSTALL
  )

  mt_library(
    NAME error_function_helper
    HEADERS_VARS error_function_helper_public_headers
    SOURCES_VARS error_function_helper_sources
    PUBLIC_LINK_LIBRARIES
      character
      character_solver
    PRIVATE_LINK_LIBRARIES
      GTest::gmock
      GTest::gtest
    NO_INSTALL
  )

  set(io_test_helper_libs )
  if(APPLE)
    set(io_test_helper_sources io_test_helper_sources_macos)
    list(APPEND io_test_helper_libs "-framework Foundation")
  elseif(UNIX)
    set(io_test_helper_sources io_test_helper_sources_linux)
  elseif(WIN32)
    set(io_test_helper_sources io_test_helper_sources_windows)
  else()
    message(FATAL_ERROR "Unsupported platform")
  endif()

  mt_library(
    NAME io_test_helper
    HEADERS_VARS io_test_helper_public_headers
    SOURCES_VARS ${io_test_helper_sources}
    PUBLIC_LINK_LIBRARIES
      test_helpers
      Microsoft.GSL::GSL
    PRIVATE_LINK_LIBRARIES
      ${io_test_helper_libs}
    NO_INSTALL
  )

  mt_test(
    NAME common_test
    SOURCES_VARS common_test_sources
    LINK_LIBRARIES common
  )

  mt_test(
    NAME parallel_test
    SOURCES_VARS parallel_test_sources
    LINK_LIBRARIES parallel
  )

  mt_test(
    NAME progress_bar_test
    SOURCES_VARS progress_bar_test_sources
    LINK_LIBRARIES progress_bar
  )

  mt_test(
    NAME simd_test
    SOURCES_VARS simd_test_sources
    LINK_LIBRARIES simd
  )

  mt_test(
    NAME online_qr_test
    SOURCES_VARS online_qr_test_sources
    LINK_LIBRARIES
      math
      online_qr
  )

  mt_test(
    NAME math_test
    SOURCES_VARS math_test_sources
    LINK_LIBRARIES
      math
      test_helpers
  )

  mt_test(
    NAME coordinate_system_test
    SOURCES_VARS coordinate_system_test_sources
    LINK_LIBRARIES coordinate_system
  )

  mt_test(
    NAME simd_generalized_loss_test
    SOURCES_VARS simd_generalized_loss_test_sources
    LINK_LIBRARIES simd_generalized_loss
  )

  # TODO: Add the rest of solver_test_sources; gauss_newton_solver_test and trust_region_qr_test
  # cover part of it.
  mt_test(
    NAME gauss_newton_solver_test
    SOURCES_VARS gauss_newton_solver_test_sources
    LINK_LIBRARIES solver
  )

  mt_test(
    NAME trust_region_qr_test
    SOURCES_VARS trust_region_qr_test_sources
    LINK_LIBRARIES solver
  )

  mt_test(
    NAME character_test
    SOURCES_VARS character_test_sources
    LINK_LIBRARIES
      character
      character_test_helpers
      test_helpers
  )

  mt_test(
    NAME character_solver_test
    SOURCES_VARS character_solver_test_sources
    LINK_LIBRARIES
      character_solver
      character_test_helpers
      error_function_helper
      solver_test_helper
      test_helpers
  )

  if(NOT APPLE) # TODO: Fix
    mt_test(
      NAME character_solver_simd_test
      SOURCES_VARS character_solver_simd_test_sources
      LINK_LIBRARIES
        character_solver
        character_solver_simd
        character_test_helpers
        error_function_helper
    )
  endif()

  mt_test(
    NAME character_sequence_solver_test
    SOURCES_VARS character_sequence_solver_test_sources
    LINK_LIBRARIES
      character_sequence_solver
      character_test_helpers
      solver_test_helper
  )

  # TODO: Fix test failures on macOS
  if(NOT APPLE)
    mt_test(
      NAME diff_ik_test
      HEADERS_VARS diff_ik_test_headers
      SOURCES_VARS diff_ik_test_sources
      LINK_LIBRARIES
        character_test_helpers
        diff_ik
        io_gltf
        io_skeleton
    )
  endif()

  mt_test(
    NAME io_common_test
    LINK_LIBRARIES io_common io_json_utils
    SOURCES_VARS io_common_test_sources
  )

  # TODO: Add io_gltf_test

  mt_test(
    NAME io_gltf_mesh_test
    SOURCES_VARS io_gltf_mesh_test_sources
    LINK_LIBRARIES io_gltf
  )

  mt_test(
    NAME io_marker_test
    SOURCES_VARS io_marker_test_sources
    LINK_LIBRARIES
      io_gltf
      io_marker
      io_test_helper
    ENV
      "TEST_RESOURCES_PATH=${CMAKE_SOURCE_DIR}/momentum/test/resources"
  )

  mt_test(
    NAME io_shape_test
    SOURCES_VARS io_shape_test_sources
    LINK_LIBRARIES
      character
      character_test_helpers
      io_shape
      io_test_helper
  )

  mt_test(
    NAME io_skeleton_test
    SOURCES_VARS io_skeleton_test_sources
    LINK_LIBRARIES
      character_test_helpers
      io_skeleton
      io_test_helper
      character_test_helpers_gtest
  )

  mt_test(
    NAME io_bvh_test
    SOURCES_VARS io_bvh_test_sources
    LINK_LIBRARIES
      character_test_helpers
      io_bvh
      io_test_helper
    ENV
      "TEST_RESOURCES_PATH=${CMAKE_SOURCE_DIR}/momentum/test/resources"
  )

  mt_test(
    NAME io_obj_test
    SOURCES_VARS io_obj_test_sources
    LINK_LIBRARIES
      io_obj
      io_test_helper
  )

  mt_test(
    NAME io_motion_test
    SOURCES_VARS io_motion_test_sources
    LINK_LIBRARIES
      character
      character_test_helpers
      io_motion
      io_test_helper
  )

  mt_test(
    NAME io_legacy_json_test
    SOURCES_VARS io_legacy_json_test_sources
    LINK_LIBRARIES
      character_test_helpers
      character_test_helpers_gtest
      io_legacy_json
      io_test_helper
    ENV
      "TEST_RESOURCES_PATH=${CMAKE_SOURCE_DIR}/momentum/test/resources"
  )

  if(MOMENTUM_BUILD_IO_USD)
    mt_test(
      NAME io_usd_test
      SOURCES_VARS io_usd_test_sources
      LINK_LIBRARIES
        character_test_helpers
        io_usd
        io_test_helper
        Python3::Python
      ENV
        "TEST_RESOURCES_PATH=${CMAKE_SOURCE_DIR}/momentum/test/resources"
    )

    mt_test(
      NAME io_usd_gltf_roundtrip_test
      SOURCES_VARS io_usd_gltf_roundtrip_test_sources
      LINK_LIBRARIES
        character_test_helpers
        character_test_helpers_gtest
        io_gltf
        io_test_helper
        io_usd
        Python3::Python
    )
  endif()

  mt_test(
    NAME camera_test
    SOURCES_VARS camera_test_sources
    LINK_LIBRARIES
      camera
  )

  mt_test(
    NAME rasterizer_test
    SOURCES_VARS rasterizer_test_sources
    LINK_LIBRARIES
      rasterizer
      axel
  )

  if(MOMENTUM_BUILD_CUDA_RASTERIZER)
    mt_test(
      NAME rasterizer_cuda_test
      SOURCES_VARS rasterizer_cuda_test_sources
      LINK_LIBRARIES
        rasterizer
        rasterizer_cuda
    )
  endif()

  mt_test(
    NAME glove_utils_test
    SOURCES_VARS glove_utils_test_sources
    LINK_LIBRARIES
      character_test_helpers
      marker_tracker
  )

  mt_test(
    NAME marker_gap_fill_test
    SOURCES_VARS marker_gap_fill_test_sources
    LINK_LIBRARIES
      character_test_helpers
      marker_tracker
  )

  if(MOMENTUM_BUILD_RERUN)
    mt_test(
      NAME rerun_test
      SOURCES_VARS rerun_test_sources
      LINK_LIBRARIES
        character_test_helpers
        rerun
        rerun_eigen_adapters
    )

    mt_test(
      NAME rerun_sink_test
      SOURCES_VARS rerun_sink_test_sources
      LINK_LIBRARIES
        io_test_helper
        rerun_sink
    )
  endif()
endif()

#===============================================================================
# Examples
#===============================================================================

if(MOMENTUM_BUILD_EXAMPLES)
  mt_executable(
    NAME hello_world
    SOURCES_VARS hello_world_sources
    LINK_LIBRARIES
      math
  )

  mt_library(
    NAME convert_model_helpers
    HEADERS_VARS convert_model_headers
    SOURCES_VARS convert_model_helpers_sources
    PUBLIC_LINK_LIBRARIES
      character
    PRIVATE_LINK_LIBRARIES
      io_bvh
      io_character
      io_marker
      io_urdf
    NO_INSTALL
  )

  mt_executable(
    NAME convert_model
    SOURCES_VARS convert_model_sources
    LINK_LIBRARIES
      convert_model_helpers
      CLI11::CLI11
  )

  mt_executable(
    NAME export_rig
    SOURCES_VARS export_rig_sources
    LINK_LIBRARIES
      convert_model_helpers
      CLI11::CLI11
  )

  mt_executable(
    NAME apply_motion
    SOURCES_VARS apply_motion_sources
    LINK_LIBRARIES
      convert_model_helpers
      CLI11::CLI11
  )

  mt_executable(
    NAME split_characters
    SOURCES_VARS split_characters_sources
    LINK_LIBRARIES
      convert_model_helpers
      io_common
      CLI11::CLI11
  )

  mt_executable(
    NAME combine_characters
    SOURCES_VARS combine_characters_sources
    LINK_LIBRARIES
      convert_model_helpers
      io_marker
      CLI11::CLI11
  )

  if(MOMENTUM_BUILD_RERUN)
    mt_executable(
      NAME glb_viewer
      SOURCES_VARS glb_viewer_sources
      LINK_LIBRARIES
        io_gltf
        rerun
        rerun_sink
        CLI11::CLI11
        rerun_sdk
    )

    mt_executable(
      NAME fbx_viewer
      SOURCES_VARS fbx_viewer_sources
      LINK_LIBRARIES
        io_fbx
        rerun
        rerun_sink
        CLI11::CLI11
        rerun_sdk
    )

    mt_executable(
      NAME c3d_viewer
      SOURCES_VARS c3d_viewer_sources
      LINK_LIBRARIES
        io_marker
        rerun
        rerun_sink
        CLI11::CLI11
        rerun_sdk
    )

    mt_executable(
      NAME urdf_viewer
      SOURCES_VARS urdf_viewer_sources
      LINK_LIBRARIES
        io_urdf
        rerun
        rerun_sink
        CLI11::CLI11
        rerun_sdk
    )

    mt_executable(
      NAME bvh_viewer
      SOURCES_VARS bvh_viewer_sources
      LINK_LIBRARIES
        io_bvh
        rerun
        rerun_sink
        CLI11::CLI11
        rerun_sdk
    )
  endif()

  mt_executable(
    NAME animate_shapes
    SOURCES_VARS animate_shapes_sources
    LINK_LIBRARIES
      io_character
      io_shape
      CLI11::CLI11
  )

  mt_executable(
    NAME process_markers_app
    SOURCES_VARS process_markers_app_sources
    LINK_LIBRARIES
      app_utils
      common
      process_markers
  )

  mt_executable(
    NAME refine_motion
    SOURCES_VARS refine_motion_sources
    LINK_LIBRARIES
      app_utils
      io_gltf
      io_marker
      io_skeleton
      marker_tracker
  )

  mt_executable(
    NAME export_objs
    SOURCES_VARS export_objs_sources
    LINK_LIBRARIES
      character
      io_fbx
      io_gltf
      CLI11::CLI11
  )

  if(MOMENTUM_BUILD_IO_USD AND MOMENTUM_BUILD_RERUN)
    mt_executable(
      NAME usd_viewer
      SOURCES_VARS usd_viewer_sources
      LINK_LIBRARIES
        io_usd
        rerun
        rerun_sink
        CLI11::CLI11
        rerun_sdk
    )
  endif()

endif()

#===============================================================================
# Install momentum
#===============================================================================

get_property(targets GLOBAL PROPERTY MOMENTUM_TARGETS)
get_property(executables GLOBAL PROPERTY MOMENTUM_EXECUTABLES)

if(targets)
  message(STATUS "[Installing libraries]")
  foreach(target ${targets})
    message(STATUS "  - ${target}")
  endforeach()
else()
  message(STATUS "No libraries to install.")
endif()

if(executables)
  message(STATUS "[Installing executables]")
  foreach(executable ${executables})
    message(STATUS "  - ${executable}")
  endforeach()
else()
  message(STATUS "No executables to install.")
endif()

# Generate required install artifacts for CMake buildsystem
include(CMakePackageConfigHelpers)
set(MOMENTUM_CONFIG_INPUT cmake/momentum-config.cmake.in)
set(MOMENTUM_CONFIG_OUTPUT ${CMAKE_BINARY_DIR}/cmake/momentum-config.cmake)
set(MOMENTUM_CONFIG_INSTALL_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME})
configure_package_config_file(
  ${MOMENTUM_CONFIG_INPUT}
  ${MOMENTUM_CONFIG_OUTPUT}
  INSTALL_DESTINATION ${MOMENTUM_CONFIG_INSTALL_DIR}
)
install(
  FILES ${MOMENTUM_CONFIG_OUTPUT}
  DESTINATION ${MOMENTUM_CONFIG_INSTALL_DIR}
)

# Install CMake modules
install(
  FILES cmake/Findre2.cmake cmake/FindFbxSdk.cmake
  DESTINATION ${MOMENTUM_CONFIG_INSTALL_DIR}
)

# Install headers
install(
  DIRECTORY momentum
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  COMPONENT headers
  FILES_MATCHING PATTERN "*.h"
  PATTERN "*/examples/*" EXCLUDE
  PATTERN "*/test/*" EXCLUDE
  PATTERN "*/website/*" EXCLUDE
)

# Install targets (lib)
install(
  TARGETS ${targets}
  EXPORT momentumTargets
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
install(
  EXPORT momentumTargets
  NAMESPACE momentum::
  DESTINATION ${MOMENTUM_CONFIG_INSTALL_DIR}
)

# Install executables
install(
  TARGETS ${executables}
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

#===============================================================================
# PyMomentum
#===============================================================================

if(MOMENTUM_BUILD_PYMOMENTUM)
  add_subdirectory(pymomentum)
endif()
