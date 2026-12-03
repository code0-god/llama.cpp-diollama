# Gemmini / DioLlama

This backend runs standard Gemmini INT8 matrix products on a RISC-V host with a RoCC accelerator. The device shares host memory with the CPU. Only the coordinator issues RoCC commands; optional OpenMP parallelizes host preparation and postprocessing. The backend does not add GGUF tensor type IDs.

## Build a static guest

Inside the RISC-V Linux toolchain environment:

```sh
NPU_PRESET=gemmini-int8-d16-rocc BUILD_DIR=/tmp/rv-build \
  LOG_CYCLE=0 LOG_DEBUG=0 ./build-riscv.sh static \
  -DNPU_D=32 -DNPU_SPAD_BANKS=4 -DNPU_SPAD_BANK_ROWS=4096 \
  -DNPU_ACC_BANKS=2 -DNPU_ACC_ROWS=1024 -DNPU_DMA_MAX_BYTES=64 \
  -DGGML_GEMMINI_ACTIVATION_QUANT=TENSOR -DGGML_GEMMINI_ENABLE_RMD=OFF \
  -DGGML_GEMMINI_OFFLOAD_ATTENTION=ON -DGGML_GEMMINI_ENABLE_OPENMP=ON -DGGML_OPENMP=ON
```

The script builds `llama` and its dependencies, not a workload executable. The external DioLlama `workloads/llama/build.sh <source> <out> [-D...]` links its benchmark against those archives. Use `DIO=1` with that wrapper for simulation. Direct CMake users enable `GGML_GEMMINI_DIO` and provide `DIOLLAMA_SDK_INCLUDE` containing `diollama.h`. Do not execute an SDK-enabled RISC-V binary on real hardware.

`cmake/ggml-gemmini-options.cmake` owns labels, choices, ordered groups and hidden controls. The old `GGML_NPU_OFFLOAD_ATTENTION` spelling also enables explicit QK/PV offload. `NPU_D` and the other hardware parameters must match the accelerator. The RoCC build defaults to WS. `GGML_GEMMINI_OPTION=CPU` selects the standard backend's software math path, not a simulated accelerator.

### Alternate matmul providers

* `GGML_GEMMINI_PB=ON`: DIM32 INT WS, `ACTIVATION_QUANT=BLOCK`, `BLOCK_SIZE=32`, RMD off. Linear weights must be Q8_0, not I8 with a scalar sidecar. Activations use ggml's Q8_0 reference quantizer. Each K block produces an INT32 partial; the host multiplies by the product of the two widened FP16 scales and accumulates in order in FP32. QK/PV use the same block math, requiring a reduction dimension divisible by 32. Unsupported assigned products fail; there is no fallback that reinterprets a weight.
* `GGML_GEMMINI_FP32=ON`: DIM8 WS, OpenMP and PB off. Requires an **FP32 accelerator**, not an INT8 array with its dimension set to 8. Packs F16/F32 operands and issues the primitive WS load, preload, compute and full-width store commands through the built-in transport. No external SDK overlay, FP32 weight cache or special buffer-lifetime hooks. This is separate from `GGML_GEMMINI_COMPUTE_TYPE=FLOAT`, the standard provider's reference math.

For both providers set `NPU_D` to the required dimension and leave the separate tensor-quantized attention switch off. Neither introduces a GGUF type.

## Weights and traces

Per-tensor I8 weights use an ordinary GGUF I8 matrix and an F32 scalar named `<weight-name>.scale`. That sidecar is also applied to token embedding rows. Q4_0 and Q8_0 retain their upstream block layouts. Unsupported types are not reinterpreted as another format.

Set `GGML_DIO_OPS=1` in the guest for `op.*` spans and semantic `dio.node.*` labels. `dio.part.*` spans cover graph parts and `npu.*` spans cover host-side driver work. The workload owns ROI, step and token markers. The SDK reports physical dispatch: upstream `SET_ROWS` is not `CPY`, and fused `GLU` does not emit two fictitious operations. A/B builds can turn off structure labels with `GGML_GEMMINI_DIO_STRUCTURE=OFF` while retaining op, layer and driver instrumentation.
