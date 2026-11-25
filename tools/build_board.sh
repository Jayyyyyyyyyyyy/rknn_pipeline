#!/usr/bin/env bash
# 板上编译 rknn_pipeline(原生工具链,不用交叉编译的旧 build/)
set -euo pipefail
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$PROJ/build-native"
mkdir -p "$BUILD"
cd "$BUILD"
cmake .. -DRKNN_ROOT="$PROJ/third_party/librknn_api" \
         -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)" run_pipeline test_post test_seg
echo "OK: $BUILD/run_pipeline"
