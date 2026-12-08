# DioLlama SDK

The contract between a guest program and the DioLlama simulator. Header-only C99 / C++11; nothing
to link, and nothing here depends on llama.cpp or ggml.

| Path | Content |
|---|---|
| `include/diollama.h` | measurement API: region of interest, steps, layers, spans, metrics |
| `include/diollama_npu.h` | NPU transport for guest backends: issue, issue with response, fence |
| `tools/dio_npu_config.py` | generates `diollama_npu_config.h` from a hardware profile |
| `tools/dio_preflight.py` | checks an ELF's SDK records against runner settings |
| `examples/dio_example.c` | a minimal instrumented program |
| `tests/` | smoke test of every call (`make -C diollama-sdk/tests`) and tool tests |

llama.cpp uses this directory when built with `-DGGML_GEMMINI_DIO=ON`
(`DIOLLAMA_SDK_INCLUDE` defaults to `diollama-sdk/include`).

Guides and the normative specification: the DioLlama documentation, sections **SDK** and
**Reference -> SDK specification**.
