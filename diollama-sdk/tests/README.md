# DioLlama SDK smoke test

`dio_smoke.c` exercises every `diollama.h` call. `make` builds:

| Target | Build | Purpose |
|---|---|---|
| `dio_smoke_on` | static RV64, `-DDIO_INSTRUMENTATION=1` | emits custom-0 events |
| `dio_smoke_off` | static RV64, `-DDIO_INSTRUMENTATION=0` | no event instruction; ROI m5 ops remain |
| `native` | host `cc`, instrumentation requested | proves the calls are no-ops off-target; runs the binary |

`dio_smoke.expected` lists the simulator-side events of `dio_smoke_on`
(`hart<TAB>kind<TAB>name<TAB>value`, no ticks, per-hart program order).
`w1`/`w2` stand for the two worker harts (`w1` records `w.v = 5`, `w2`
records `-1`). The three malformed marks are listed in the `# invalid`
comment block: they are diagnostics, not rows. The program prints
`SMOKE OK` and exits 0 in every build.

Both ELFs carry identical 16-byte `DIOLLAMA` records in section `.diollama`
(`instrumentation` = 1 or 0). Check the instruction word count with:

    riscv64-linux-gnu-objdump -d dio_smoke_on | grep -c '\.insn\|0x0b'

or scan `.text` for `(w & 0x707f) == 0x300b`; the OFF binary has none.
The tests dir is built with `make -C sdk/tests`; `make clean` removes outputs.
