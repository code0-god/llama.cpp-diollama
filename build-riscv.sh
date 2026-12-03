#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
shared=ON
if [[ ${1:-} == static ]]; then shared=OFF; shift; fi
case ${NPU_PRESET:-gemmini-int8-d16-rocc} in
    gemmini-int8-d16-rocc) dim=16 ;;
    gemmini-int8-d32-rocc) dim=32 ;;
    gemmini-int8-d64-rocc) dim=64 ;;
    *) echo "unsupported Gemmini preset: $NPU_PRESET" >&2; exit 2 ;;
esac
build=${BUILD_DIR:-build-riscv}
cmake -S "$root" -B "$build" -G Ninja -DCMAKE_TOOLCHAIN_FILE="$root/cmake/toolchains/riscv64-linux.cmake" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS="$shared" -DGGML_GEMMINI=ON -DGGML_GEMMINI_OPTION=WS -DNPU_D="$dim" \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
    -DGGML_RVV=OFF -DGGML_RV_ZFH=OFF -DGGML_RV_ZICBOP=OFF -DGGML_RV_ZIHINTPAUSE=OFF \
    -DLOG_CYCLE="${LOG_CYCLE:-0}" -DLOG_DEBUG="${LOG_DEBUG:-0}" "$@"
cmake --build "$build" --target llama -j "${BUILD_JOBS:-6}"
