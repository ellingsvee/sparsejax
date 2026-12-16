cmake_minimum_required(VERSION 3.18)
project(${SKBUILD_PROJECT_NAME} LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import jax.ffi; print(jax.ffi.include_dir())"
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE XLA_FFI_INCLUDE_DIR)
find_package(nanobind CONFIG REQUIRED)

find_package(SuiteSparse_config CONFIG)
find_package(CHOLMOD CONFIG)
if(NOT CHOLMOD_FOUND OR NOT SuiteSparse_config_FOUND)
  message(WARNING "SuiteSparse (CHOLMOD) not found: sparsejax._native is not built. "
                  "Install libsuitesparse-dev or conda-forge suitesparse.")
  return()
endif()
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

set(SPARSEJAX_SOURCES
  csrc/module.cc
  csrc/cpu/symbolic.cc
  csrc/cpu/selinv.cc
  csrc/cpu/cholmod_ffi.cc)

nanobind_add_module(_native NB_STATIC ${SPARSEJAX_SOURCES})
target_include_directories(_native PRIVATE csrc ${XLA_FFI_INCLUDE_DIR})
target_link_libraries(_native PRIVATE SuiteSparse::CHOLMOD SuiteSparse::SuiteSparseConfig
                      LAPACK::LAPACK BLAS::BLAS)

if(NOT CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()
include(CheckLanguage)
check_language(CUDA)
option(SPARSEJAX_CUDA "Build the cuDSS GPU backend" ON)
if(SPARSEJAX_CUDA AND CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
      "import importlib.util, pathlib; s = importlib.util.find_spec('nvidia.cu13'); print(pathlib.Path(next(iter(s.submodule_search_locations))))"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE CUDSS_PIP_ROOT ERROR_QUIET)
  find_path(CUDSS_INCLUDE_DIR cudss.h HINTS ${CUDSS_ROOT} $ENV{CUDSS_ROOT} ${CUDSS_PIP_ROOT}
            PATH_SUFFIXES include)
  find_library(CUDSS_LIBRARY NAMES libcudss.so.1 cudss NAMES_PER_DIR HINTS ${CUDSS_ROOT} $ENV{CUDSS_ROOT}
               ${CUDSS_PIP_ROOT} PATH_SUFFIXES lib lib64)
  if(CUDSS_INCLUDE_DIR AND CUDSS_LIBRARY)
    message(STATUS "cuDSS: ${CUDSS_LIBRARY}")
    set(CMAKE_CUDA_STANDARD 17)
    if(NOT SPARSEJAX_CUDA_ARCHITECTURES)
      set(SPARSEJAX_CUDA_ARCHITECTURES 80 86 89 90 100 120)
    endif()
    target_sources(_native PRIVATE csrc/gpu/cudss_ffi.cc csrc/gpu/kernels.cu)
    target_compile_definitions(_native PRIVATE SPARSEJAX_CUDA)
    target_include_directories(_native PRIVATE ${CUDSS_INCLUDE_DIR})
    target_link_libraries(_native PRIVATE ${CUDSS_LIBRARY} CUDA::cudart)
    set_target_properties(_native PROPERTIES INSTALL_RPATH "$ORIGIN/../nvidia/cu13/lib"
                          CUDA_ARCHITECTURES "${SPARSEJAX_CUDA_ARCHITECTURES}")
  else()
    message(WARNING "cuDSS not found: building the CPU backend only.")
  endif()
endif()

install(TARGETS _native LIBRARY DESTINATION sparsejax)
