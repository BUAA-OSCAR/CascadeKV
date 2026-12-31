# SPDX-License-Identifier: Apache-2.0
if(CASCADEKV_HIP)
  add_library(ckv_gpu_api INTERFACE)
  set(CKV_BACKEND hip)
  target_link_libraries(ckv_gpu_api INTERFACE hip::host)
  target_include_directories(cascadekv PRIVATE ${CKV_RUNTIME}/hip)
  target_sources(cascadekv PRIVATE
    ${CKV_RUNTIME}/hip/backend.cpp ${CKV_RUNTIME}/hip/transfer.cpp
    ${CKV_RUNTIME}/hip/cross_layer.cpp ${CKV_RUNTIME}/hip/mla.cpp
    ${CKV_RUNTIME}/hip/scatter.hip)
  set_target_properties(cascadekv PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  target_link_libraries(cascadekv PRIVATE hip::host)
elseif(CASCADEKV_ASCEND)
  set(CKV_BACKEND ascend)
  target_compile_definitions(cascadekv PUBLIC CKV_ASCEND)
  target_sources(cascadekv PRIVATE
    ${CKV_RUNTIME}/ascend/backend.cpp ${CKV_RUNTIME}/ascend/copy.cpp)
  target_include_directories(cascadekv PRIVATE ${CKV_RUNTIME}/ascend ${ASCEND_INCLUDE})
  target_link_libraries(cascadekv PRIVATE ${ASCENDCL})
elseif(CASCADEKV_COREX)
  include(${CKV_RUNTIME}/corex/build.cmake)
else()
  add_library(ckv_gpu_api INTERFACE)
  set(CKV_BACKEND cuda)
  target_link_libraries(ckv_gpu_api INTERFACE CUDA::cudart)
  target_include_directories(cascadekv PRIVATE ${CKV_RUNTIME}/cuda)
  target_sources(cascadekv PRIVATE
    ${CKV_RUNTIME}/cuda/backend.cpp ${CKV_RUNTIME}/cuda/cross_layer.cpp
    ${CKV_RUNTIME}/cuda/mla.cpp ${CKV_RUNTIME}/cuda/scatter.cu)
  if(CASCADEKV_RDMA)
    pkg_check_modules(IBVERBS REQUIRED IMPORTED_TARGET libibverbs)
    target_sources(cascadekv PRIVATE
      ${CKV_RUNTIME}/cuda/rdma.cpp ${CKV_RUNTIME}/cuda/rdma_verbs.cpp)
    target_compile_definitions(cascadekv PUBLIC CKV_RDMA)
    target_link_libraries(cascadekv PRIVATE PkgConfig::IBVERBS CUDA::cuda_driver)
  endif()
  target_compile_features(cascadekv PRIVATE cuda_std_17)
  target_link_libraries(cascadekv PRIVATE CUDA::cudart)
  set_target_properties(cascadekv PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
if(TARGET ckv_gpu_api)
  target_include_directories(ckv_gpu_api INTERFACE
    ${CKV_RUNTIME} ${CKV_RUNTIME}/${CKV_BACKEND})
endif()
