# Gemmini / DioLlama

The backend runs INT8 weight-stationary matmul with per-tensor activation scales. Linear weights are Q8_T (`GGML_TYPE_Q8_T`, id 64, DioLlama's own): int8 values and one F32 scale per tensor, the scalar tensor `<base>.scale` (as upstream names the scales of F8_E4M3 and NVFP4), which the model loader hands to the matmul through `ggml_mul_mat_ext` (`src[2]`). `llama-quantize <in> <out> Q8_T` creates it from F16, BF16 or F32: every plain matmul weight becomes Q8_T, an embedding or an expert takes Q8_0, and `--tensor-type <name>=q8_t` selects tensors one by one. The CPU backend runs Q8_T too, so a Q8_T model needs no NPU.

Build a static guest with the RISC-V Linux toolchain:

```sh
BUILD_DIR=/tmp/rv-build ./build-riscv.sh static \
  -DNPU_D=32 -DNPU_SPAD_BANKS=4 -DNPU_SPAD_BANK_ROWS=4096 \
  -DNPU_ACC_BANKS=2 -DNPU_ACC_ROWS=1024 -DNPU_DMA_MAX_BYTES=64 \
  -DGGML_GEMMINI_OFFLOAD_ATTENTION=ON
```

Geometry must match the device. Optional attention offload packs QK/PV operands and uses the same INT8 WS tiler. `GGML_NPU_OFFLOAD_ATTENTION` remains an alias. By default, CPU and Gemmini host loops share an OpenMP team and `GGML_GEMMINI_DEDICATED_ISSUER` reserves hart 0 for RoCC on static RISC-V Linux builds. Set `GGML_GEMMINI_ENABLE_OPENMP=OFF` or `GGML_OPENMP=OFF` to run the Gemmini host loops serially. With the dedicated issuer enabled and OpenMP off, the ggml CPU pool uses at most the remaining harts.

When only one hart or OpenMP thread is available at startup, the application runs on hart 0 and issues RoCC commands directly.

For simulator measurements set `DIO=1` in the external `workloads/llama/build.sh` recipe, or configure `GGML_GEMMINI_DIO=ON` directly; `DIOLLAMA_SDK_INCLUDE` defaults to the in-tree SDK, [`diollama-sdk/include`](../../diollama-sdk/README.md). Never run the instrumented RISC-V binary on hardware. The application owns ROI, step and token markers. `GGML_DIO_OPS=1` enables op spans; `GGML_GEMMINI_DIO_STRUCTURE=OFF` omits semantic part and node labels. Driver work is reported as `npu.*` and activation packing as `quant.activation`.
