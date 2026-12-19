# HPCC backend: toolchain, and source files
file(GLOB TILE_LANG_HPCC_ALWAYS_SRCS
  src/hpcc/codegen/intrin_rule_hpcc.cc
  src/hpcc/op/copy_analysis.cc
  src/hpcc/target_utils.cc
  src/hpcc/transform/lower_hpcc_intrin.cc
)
list(APPEND TILE_LANG_SRCS ${TILE_LANG_HPCC_ALWAYS_SRCS})

if (NOT USE_HPCC)
  return()
endif()

include(cmake/FindHPCC.cmake)
find_hpcc(${USE_HPCC})

file(GLOB TILE_LANG_HPCC_SRCS
  src/hpcc/op/*.cc
  src/hpcc/codegen/codegen_hpcc.cc
  src/hpcc/codegen/rt_mod_hpcc.cc
  src/hpcc/runtime/hpcc_module.cc
  src/hpcc/runtime/hpcc_target_kind.cc
  src/hpcc/runtime/hpcc_device_api.cc
  src/cuda/transform/*.cc
  src/hpcc/transform/*.cc
  src/hpcc/runtime/hpcc_runtime.cc
)
list(APPEND TILE_LANG_SRCS ${TILE_LANG_HPCC_SRCS})

list(APPEND TILE_LANG_INCLUDES ${HPCC_INCLUDE_DIRS})
