# SPDX-License-Identifier: Apache-2.0
set(CKV_BACKEND corex)
add_library(ckv_gpu_api INTERFACE)
target_include_directories(ckv_gpu_api SYSTEM INTERFACE "${COREX_ROOT}/include")
target_link_libraries(ckv_gpu_api INTERFACE "${COREX_CUDART}")
if(CKV_COREX_BATCH_API)
  target_compile_definitions(ckv_gpu_api INTERFACE CKV_COREX_BATCH_API)
endif()
set(corex_objects)
set(corex_dir "${CMAKE_CURRENT_LIST_DIR}")
foreach(kernel IN ITEMS scatter planes)
  set(obj "${CMAKE_CURRENT_BINARY_DIR}/corex_${kernel}.o")
  list(APPEND corex_objects "${obj}")
  add_custom_command(OUTPUT "${obj}"
    COMMAND "${COREX_CLANG}" -std=c++17 -O3 -fPIC -x ivcore
            "--cuda-path=${COREX_ROOT}" "--cuda-gpu-arch=${COREX_ARCH}"
            "-I${CKV_RUNTIME}" -c "${corex_dir}/${kernel}.cu" -o "${obj}"
    DEPENDS ${corex_dir}/${kernel}.cu ${corex_dir}/mla.h
            ${corex_dir}/planes.h ${CKV_RUNTIME}/block.h VERBATIM)
endforeach()
target_sources(cascadekv PRIVATE ${corex_dir}/backend.cpp
  ${corex_dir}/cross_layer.cpp ${corex_dir}/mla.cpp ${corex_objects})
target_link_libraries(cascadekv PRIVATE ckv_gpu_api)
