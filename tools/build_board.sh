#!/usr/bin/env bash
# 板上编译 rknn_pipeline(原生工具链,不用交叉编译的旧 build/)
set -euo pipefail
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$PROJ/build-native"
mkdir -p "$BUILD"
cd "$BUILD"
cmake .. -DRKNN_ROOT="$PROJ/third_party/librknn_api" \
         -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)" run_pipeline test_post test_seg test_track test_depth test_nav
# 测试不是只编译:全部跑一遍,编译期就拦住回归(golden 测试依赖 tests/golden 数据)
for t in test_post test_seg test_track test_depth test_nav; do
  echo "--- run $t ---"
  "$BUILD/$t"
done
echo "OK: $BUILD/run_pipeline"
