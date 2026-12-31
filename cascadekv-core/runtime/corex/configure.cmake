# SPDX-License-Identifier: Apache-2.0
set(COREX_ROOT "/usr/local/corex" CACHE PATH "COREX SDK")
set(COREX_ARCH "ivcore11" CACHE STRING "Iluvatar target architecture")
find_program(COREX_CLANG clang++ PATHS "${COREX_ROOT}/bin" NO_DEFAULT_PATH REQUIRED)
find_library(COREX_CUDART cudart PATHS "${COREX_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
# SDK version strings do not reliably describe the CUDA compatibility API.
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES "${COREX_ROOT}/include")
set(CMAKE_REQUIRED_LIBRARIES "${COREX_CUDART}")
check_cxx_source_compiles([=[
  #include <cuda_runtime_api.h>
  int main() {
    cudaMemcpyAttributes a{};
    a.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    void* dst[1]{};
    const void* src[1]{};
    size_t n = 1, idx = 0;
    auto rc = cudaMemcpyBatchAsync(dst, src, &n, 1, &a, &idx, 1, nullptr);
    return rc == cudaErrorCallRequiresNewerDriver || rc == cudaErrorNotSupported;
  }
]=] CKV_COREX_BATCH_API)
cmake_pop_check_state()
