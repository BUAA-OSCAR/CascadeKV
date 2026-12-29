set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
foreach(tool ckv-pool ckv-mkfs ckv-fsck)
  configure_file(${tool} "${PROJECT_BINARY_DIR}/${tool}" COPYONLY)
  install(PROGRAMS ${tool} DESTINATION "${CKV_BIN}")
endforeach()

# The file-backed SPDK test helper uses the same CLI and transfer protocol.
add_library(ckv_pool_cli OBJECT main.cpp transfer.cpp)
target_include_directories(ckv_pool_cli PRIVATE "${CKV_CORE}")
target_link_libraries(ckv_pool_cli PUBLIC ckv_pool_storage)
if(CKV_STORAGE_BACKEND STREQUAL "spdk")
  target_compile_definitions(ckv_pool_cli PRIVATE CKV_POOL_SPDK)
endif()

set(helper "ckv-pool-${CKV_STORAGE_BACKEND}")
add_executable(${helper} $<TARGET_OBJECTS:ckv_pool_cli>)
target_link_libraries(${helper} PRIVATE ckv_pool_storage)
install(TARGETS ${helper} RUNTIME DESTINATION "${CKV_BIN}")
