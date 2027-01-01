cmake_minimum_required(VERSION 3.25)
project(cuproof LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CUPROOF_NATIVE_ARCH "Enable -march=native" OFF)
set(CUPROOF_OPT_FLAGS -O3)
if(CUPROOF_NATIVE_ARCH)
  list(APPEND CUPROOF_OPT_FLAGS -march=native)
endif()

option(CUPROOF_TESTS "Build tests and benchmarks" ON)
option(CUPROOF_STATIC_DEPS "Link OpenSSL and zlib statically into the worker" OFF)
if(CUPROOF_STATIC_DEPS)
  set(OPENSSL_USE_STATIC_LIBS ON)
  set(ZLIB_USE_STATIC_LIBS ON)
endif()

find_path(CUPTI_INCLUDE_DIR cupti.h PATHS /usr/local/cuda/include /usr/local/cuda/extras/CUPTI/include /usr/include)
find_package(OpenSSL REQUIRED)
find_package(ZLIB REQUIRED)

add_library(cuproof_ipc INTERFACE)
target_include_directories(cuproof_ipc INTERFACE csrc include)

add_library(cuproof_inject SHARED
  csrc/inject/entry.cpp
  csrc/inject/cupti_adapter.cpp
  csrc/inject/nvml_poller.cpp
  csrc/inject/pm_sampler.cpp
)
target_link_libraries(cuproof_inject PRIVATE cuproof_ipc dl pthread)
if(CUPTI_INCLUDE_DIR)
  target_include_directories(cuproof_inject PRIVATE ${CUPTI_INCLUDE_DIR})
endif()
target_compile_options(cuproof_inject PRIVATE ${CUPROOF_OPT_FLAGS} -Wall -Wextra -fvisibility=hidden)

add_library(cuproof_worker SHARED
  csrc/worker/cplog.cpp
  csrc/worker/c_api.cpp
  csrc/worker/bundle.cpp
  csrc/worker/seal.cpp
  csrc/worker/demangle.cpp
  csrc/worker/host_sampler.cpp
  csrc/worker/symbols.cpp
)
target_link_libraries(cuproof_worker PRIVATE cuproof_ipc OpenSSL::Crypto ZLIB::ZLIB)
target_link_options(cuproof_worker PRIVATE -Wl,--exclude-libs,ALL)
target_compile_options(cuproof_worker PRIVATE ${CUPROOF_OPT_FLAGS} -Wall -Wextra)

#un-tested: loading the eBPF sampler
option(CUPROOF_EBPF "Build the eBPF host sampler (needs clang, bpftool, libbpf and kernel BTF)" OFF)
if(CUPROOF_EBPF)
  find_program(CLANG clang REQUIRED)
  find_program(BPFTOOL bpftool REQUIRED)
  find_path(BPF_INCLUDE_DIR bpf/libbpf.h REQUIRED)
  find_library(BPF_LIBRARY NAMES bpf libbpf.so.1 REQUIRED)
  set(BPF_DIR ${CMAKE_CURRENT_BINARY_DIR}/bpf)
  add_custom_command(OUTPUT ${BPF_DIR}/host_stacks.skel.h
    COMMAND ${CMAKE_COMMAND} -E make_directory ${BPF_DIR}
    COMMAND ${BPFTOOL} btf dump file /sys/kernel/btf/vmlinux format c > ${BPF_DIR}/vmlinux.h
    COMMAND ${CLANG} -O2 -g -target bpf -D__TARGET_ARCH_x86 -Wno-missing-declarations -I${BPF_DIR} -I${BPF_INCLUDE_DIR}
      -I${CMAKE_CURRENT_SOURCE_DIR}/csrc/bpf -c ${CMAKE_CURRENT_SOURCE_DIR}/csrc/bpf/host_stacks.bpf.c -o ${BPF_DIR}/host_stacks.o
    COMMAND ${BPFTOOL} gen skeleton ${BPF_DIR}/host_stacks.o name host_stacks_bpf > ${BPF_DIR}/host_stacks.skel.h
    DEPENDS csrc/bpf/host_stacks.bpf.c csrc/bpf/host_stacks.h)
  target_sources(cuproof_worker PRIVATE ${BPF_DIR}/host_stacks.skel.h)
  target_include_directories(cuproof_worker PRIVATE ${BPF_DIR} ${BPF_INCLUDE_DIR})
  target_compile_definitions(cuproof_worker PRIVATE CUPROOF_HAVE_BPF)
  target_link_libraries(cuproof_worker PRIVATE ${BPF_LIBRARY})
endif()

set(CUPROOF_CUDA_RPATH "$ORIGIN:$ORIGIN/../nvidia/cu13/lib:$ORIGIN/../nvidia/cupti/lib:$ORIGIN/../nvidia/cublas/lib:$ORIGIN/../nvidia/cuda_runtime/lib:/usr/local/cuda/extras/CUPTI/lib64:/usr/local/cuda/lib64")
set_target_properties(cuproof_inject PROPERTIES INSTALL_RPATH "${CUPROOF_CUDA_RPATH}")

install(TARGETS cuproof_inject cuproof_worker LIBRARY DESTINATION cuproof)

if(CUPROOF_TESTS)
  enable_testing()
  foreach(t test_ring test_ipc test_capture_bundle test_edges test_budget test_fatbin)
    add_executable(${t} tests/cpp/${t}.cpp)
    target_link_libraries(${t} PRIVATE cuproof_ipc cuproof_worker ZLIB::ZLIB)
    target_compile_options(${t} PRIVATE -Wall -Wextra -UNDEBUG)
    add_test(NAME ${t} COMMAND ${t})
  endforeach()

  add_executable(bench_overhead tests/cpp/bench_overhead.cpp)
  target_link_libraries(bench_overhead PRIVATE cuproof_ipc)
  target_compile_options(bench_overhead PRIVATE ${CUPROOF_OPT_FLAGS} -Wall -Wextra)
endif()

include(CheckLanguage)
if(DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CUPROOF_USER_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
endif()
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  #un-tested: SM80, SM86, SM89, SM90, SM100
  if(NOT CUPROOF_USER_ARCHS)
    set(CMAKE_CUDA_ARCHITECTURES 80 86-real 89-real 90-real)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
      list(APPEND CMAKE_CUDA_ARCHITECTURES 100-real 120-real)
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}" CACHE STRING "CUDA architectures" FORCE)
  endif()


  add_executable(cuproof-replay csrc/worker/replay.cpp)
  target_link_libraries(cuproof-replay PRIVATE cuproof_ipc cuproof_worker CUDA::cuda_driver)
  target_compile_options(cuproof-replay PRIVATE ${CUPROOF_OPT_FLAGS} -Wall -Wextra)
  set_target_properties(cuproof-replay PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")

  add_executable(cuproof-gemm csrc/gpu/gemm_lt.cpp)
  target_link_libraries(cuproof-gemm PRIVATE cuproof_ipc CUDA::cublasLt CUDA::cudart)
  target_compile_options(cuproof-gemm PRIVATE ${CUPROOF_OPT_FLAGS} -Wall -Wextra)

  add_executable(cuproof-calibrate csrc/gpu/probes.cu)
  target_compile_options(cuproof-calibrate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)

  add_executable(cuproof-canary csrc/gpu/canary.cu)
  target_link_libraries(cuproof-canary PRIVATE cuproof_ipc CUDA::cublasLt)
  target_compile_options(cuproof-canary PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)

  add_library(cuproof_finite SHARED csrc/gpu/finite_probe.cu)
  target_link_libraries(cuproof_finite PRIVATE cuproof_ipc)
  target_compile_options(cuproof_finite PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)

  add_executable(cuproof-stats csrc/gpu/stats.cu)
  target_compile_options(cuproof-stats PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)

  if(CUPROOF_TESTS)
    add_executable(bench_cuda tests/cpp/bench_cuda.cu)
    add_executable(fault_app tests/cpp/fault_app.cu)
    add_executable(tune_app tests/cpp/tune_app.cu)
    add_executable(test_fp8_nan_and_pruning tests/cpp/test_fp8_nan_and_pruning.cu)
    target_compile_options(test_fp8_nan_and_pruning PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3> -UNDEBUG)
    add_test(NAME test_fp8_nan_and_pruning COMMAND test_fp8_nan_and_pruning)

    add_executable(test_advanced_capture_replay tests/cpp/test_advanced_capture_replay.cpp)
    target_link_libraries(test_advanced_capture_replay PRIVATE cuproof_ipc cuproof_worker)
    target_compile_options(test_advanced_capture_replay PRIVATE -Wall -Wextra -UNDEBUG)
    add_test(NAME test_advanced_capture_replay COMMAND test_advanced_capture_replay $<TARGET_FILE:cuproof-replay>)

    add_executable(test_cupti_capture_e2e tests/cpp/test_cupti_capture_e2e.cu)
    target_link_libraries(test_cupti_capture_e2e PRIVATE cuproof_ipc cuproof_worker CUDA::cuda_driver rt)
    target_compile_options(test_cupti_capture_e2e PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3> -UNDEBUG)
    add_test(NAME test_cupti_capture_e2e COMMAND test_cupti_capture_e2e $<TARGET_FILE:cuproof_inject> $<TARGET_FILE:cuproof-replay>)
  endif()

  set_target_properties(cuproof-gemm cuproof-canary PROPERTIES INSTALL_RPATH "${CUPROOF_CUDA_RPATH}")
  install(TARGETS cuproof-replay cuproof-gemm cuproof-calibrate cuproof-stats cuproof-canary cuproof_finite RUNTIME DESTINATION cuproof LIBRARY DESTINATION cuproof)
endif()
