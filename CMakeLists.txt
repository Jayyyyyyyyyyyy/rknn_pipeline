cmake_minimum_required(VERSION 3.10)
project(rknn_pipeline CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wno-unused-parameter)

# ---- 复用 M0 的后处理单测(可选) ----
add_executable(test_post src/postprocess/yolo26_post.cc tests/test_post.cc)
target_include_directories(test_post PRIVATE src src/postprocess)
add_executable(test_seg src/postprocess/seg_post.cc src/postprocess/yolo26_post.cc tests/test_seg.cc)
# track 单测: bytetrack.h 数学修复与行为语义守卫(header-only,免链接)
add_executable(test_track src/postprocess/yolo26_post.cc tests/test_track.cc)
target_include_directories(test_track PRIVATE src src/postprocess)
# depth 聚合单测: 框内深度众数 + letterbox 映射(header-only,免链接)
add_executable(test_depth tests/test_depth.cc)
target_include_directories(test_depth PRIVATE src/postprocess src/aggregator)
# nav 单测: 走廊扫描 + 决策状态机(header-only,免链接)
add_executable(test_nav tests/test_nav.cc)
target_include_directories(test_nav PRIVATE src/postprocess src/nav src/sink)
add_executable(bench_nav tools/bench_nav.cc)
target_include_directories(bench_nav PRIVATE src src/nav src/postprocess src/sink src/core /usr/include/rockchip)
add_executable(test_trust tests/test_trust.cc)
target_include_directories(test_trust PRIVATE src src/nav src/postprocess src/sink src/core /usr/include/rockchip)
target_include_directories(test_seg PRIVATE src src/postprocess)
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm")
  target_compile_definitions(test_seg PRIVATE SEG_NEON_EMU=1)
endif()

option(PIPELINE_TESTS_ONLY "only unit tests" OFF)
if(PIPELINE_TESTS_ONLY)
  return()
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED libavformat libavcodec libavutil)

set(RKNN_ROOT "" CACHE PATH "rknpu2 runtime root")
set(MPP_ROOT "" CACHE PATH "rockchip mpp root")
set(RGA_ROOT "" CACHE PATH "librga root")
find_path(RKNN_INCLUDE_DIR rknn_api.h HINTS ${RKNN_ROOT}/include ${RKNN_ROOT})
find_library(RKNN_LIB NAMES rknnrt HINTS ${RKNN_ROOT}/aarch64 ${RKNN_ROOT})
find_path(MPP_INCLUDE_DIR rk_mpi.h PATH_SUFFIXES rockchip HINTS ${MPP_ROOT}/include)
find_library(MPP_LIB NAMES rockchip_mpp HINTS ${MPP_ROOT}/lib)
find_path(RGA_INCLUDE_DIR im2d.hpp PATH_SUFFIXES rga HINTS ${RGA_ROOT}/include)
find_library(RGA_LIB NAMES rga HINTS ${RGA_ROOT}/lib)
foreach(v RKNN_INCLUDE_DIR RKNN_LIB MPP_INCLUDE_DIR MPP_LIB RGA_INCLUDE_DIR RGA_LIB)
  if(NOT ${v})
    message(FATAL_ERROR "${v} not found. Pass -DRKNN_ROOT/-DMPP_ROOT/-DRGA_ROOT")
  endif()
endforeach()

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES ${MPP_INCLUDE_DIR})
set(CMAKE_REQUIRED_LIBRARIES ${MPP_LIB})
check_cxx_source_compiles("
#include <rk_mpi.h>
int main() { MppBuffer b = nullptr; mpp_buffer_sync_begin(b); mpp_buffer_sync_end(b); return 0; }
" HAVE_MPP_SYNC)

add_executable(run_pipeline
  apps/run_pipeline.cc
  src/core/pipeline.cc
  src/source/mpp_decoder.cc
  src/preprocess/rga_letterbox.cc
  src/infer/rknn_det.cc
  src/postprocess/yolo26_post.cc
  src/postprocess/seg_post.cc
  src/utils/yaml.cc
  src/monitor/monitor.cc
)
target_include_directories(run_pipeline PRIVATE
  src src/core src/source src/preprocess src/infer src/models
  src/postprocess src/sink src/utils src/monitor src/dispatcher
  src/scheduler src/aggregator
  ${RKNN_INCLUDE_DIR} ${MPP_INCLUDE_DIR} ${RGA_INCLUDE_DIR} ${FFMPEG_INCLUDE_DIRS}
  /usr/include/freetype2)
target_link_directories(run_pipeline PRIVATE ${FFMPEG_LIBRARY_DIRS})
target_link_libraries(run_pipeline PRIVATE
  ${RKNN_LIB} ${MPP_LIB} ${RGA_LIB} ${FFMPEG_LIBRARIES} pthread freetype)
if(HAVE_MPP_SYNC)
  target_compile_definitions(run_pipeline PRIVATE HAVE_MPP_SYNC=1)
endif()
