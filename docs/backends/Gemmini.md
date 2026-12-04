# Gemmini / DioLlama

The backend runs INT8 weight-stationary matmul with per-tensor activation scales. Linear weights are GGUF I8 matrices with an F32 scalar named `<weight-name>.scale`. The CPU embedding lookup applies the same sidecar. `tools/quantize/per_tensor_i8.py` creates this layout. The backend does not introduce GGUF tensor types.

Build a static guest with the RISC-V Linux toolchain:

```sh
BUILD_DIR=/tmp/rv-build ./build-riscv.sh static \
  -DNPU_D=32 -DNPU_SPAD_BANKS=4 -DNPU_SPAD_BANK_ROWS=4096 \
  -DNPU_ACC_BANKS=2 -DNPU_ACC_ROWS=1024 -DNPU_DMA_MAX_BYTES=64 \
  -DGGML_GEMMINI_OFFLOAD_ATTENTION=ON
```

Geometry must match the device. Optional attention offload packs QK/PV operands and uses the same INT8 WS tiler. `GGML_NPU_OFFLOAD_ATTENTION` remains an alias. By default, CPU and Gemmini host loops share an OpenMP team and `GGML_GEMMINI_DEDICATED_ISSUER` reserves hart 0 for RoCC on static RISC-V Linux builds. Set `GGML_GEMMINI_ENABLE_OPENMP=OFF` or `GGML_OPENMP=OFF` to run the Gemmini host loops serially. With the dedicated issuer enabled and OpenMP off, the ggml CPU pool uses at most the remaining harts.

When only one hart or OpenMP thread is available at startup, the application runs on hart 0 and issues RoCC commands directly.

For simulator measurements set `DIO=1` in the external `workloads/llama/build.sh` recipe, or configure `GGML_GEMMINI_DIO=ON` and `DIOLLAMA_SDK_INCLUDE` directly. Never run the instrumented RISC-V binary on hardware. The application owns ROI, step and token markers. `GGML_DIO_OPS=1` enables op spans; `GGML_GEMMINI_DIO_STRUCTURE=OFF` omits semantic part and node labels. Driver work is reported as `npu.*` and activation packing as `quant.activation`.
