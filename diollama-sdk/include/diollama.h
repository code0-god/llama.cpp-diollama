/*
 * Copyright (c) 2026 Ajou University AISA Lab
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met: redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer;
 * redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution;
 * neither the name of the copyright holders nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/*
 * DioLlama runtime SDK (DioLlama SDK specification, sections 3 and 4).
 *
 * Header-only measurement API. C99 / C++11, no runtime library.
 *
 *   DIO_INSTRUMENTATION   0 (default) or 1, the same value in every
 *                         translation unit of a program.
 *
 * Instrumentation ON emits one custom-0 "event_hint" instruction per
 * annotation, only when the target is RV64 (__riscv with __riscv_xlen ==
 * 64). The event is simulator-only: never run an ON build on RTL, FPGA or
 * silicon. With instrumentation OFF, or off-target (host builds), every
 * annotation compiles to nothing and the counters return zero. __riscv
 * alone never enables the instruction.
 *
 * dio_roi_begin() and dio_roi_end() additionally execute the m5 work ops
 * (work_begin + reset_stats, work_end) on RISC-V targets with
 * instrumentation ON *and* OFF; they control the timed window.
 *
 * Name rules (dio_span_begin/end, dio_metric key, dio_mark):
 *   - pass the address of a NUL-terminated string literal: immutable,
 *     readable guest storage that lives as long as the process. No heap,
 *     stack, formatted or computed names.
 *   - grammar: components [a-z][a-z0-9_]* joined by single dots, 1..63
 *     ASCII bytes, case-sensitive. "dio" and "dio.*" are reserved, as is
 *     the "npu" and "npu.*" span names for CPU-side NPU driver work.
 *   - the simulator reads at most 64 bytes and stops at the first NUL. A
 *     bad pointer, a bad name or a missing NUL within 64 bytes is counted
 *     as a diagnostic and invalidates the measurement; the guest never
 *     faults. This header does not check names.
 *   - a span end must name the span on top of the same hart's stack.
 *   Arguments of every call must be free of side effects.
 *
 * Every translation unit that includes this header on a RISC-V target
 * also carries a 16-byte "DIOLLAMA" record in ELF section ".diollama":
 * magic[8], uint32 sdk_version, uint32 instrumentation (little endian).
 * A reader must reject an ELF whose records differ (mixed TUs).
 */
#ifndef DIOLLAMA_H
#define DIOLLAMA_H

#include <stdint.h>

#define DIO_SDK_VERSION UINT32_C(0x00010000) /* major << 16 | minor */

#ifndef DIO_INSTRUMENTATION
#define DIO_INSTRUMENTATION 0
#endif
#if DIO_INSTRUMENTATION != 0 && DIO_INSTRUMENTATION != 1
#error "DIO_INSTRUMENTATION must be 0 or 1"
#endif

#if defined(__riscv)
#define DIO_RISCV 1
#else
#define DIO_RISCV 0
#endif

#if DIO_RISCV && DIO_INSTRUMENTATION
#if !defined(__riscv_xlen) || __riscv_xlen != 64
#error "DIO_INSTRUMENTATION=1 needs an RV64 target"
#endif
#define DIO_EVENTS 1
#else
#define DIO_EVENTS 0
#endif

#if defined(__GNUC__)
#define DIO_INLINE static inline __attribute__((always_inline))
#else
#define DIO_INLINE static inline
#endif

#if DIO_RISCV

/* Build-info record, one per translation unit (identical when consistent). */
struct dio_build_info {
    char magic[8];
    uint32_t sdk_version;
    uint32_t instrumentation;
};

static const struct dio_build_info dio_build_info_record
    __attribute__((used, section(".diollama"), aligned(8))) = {
    { 'D', 'I', 'O', 'L', 'L', 'A', 'M', 'A' },
    DIO_SDK_VERSION,
    DIO_INSTRUMENTATION
};

/* m5 work ops: custom-3 (0x7b), funct3 = 0, like workloads/llama/diollama_roi.h. */
#define DIO_M5OP(func)                                                      \
    do {                                                                    \
        register uint64_t dio_a0 __asm__("a0") = 0;                         \
        register uint64_t dio_a1 __asm__("a1") = 0;                         \
        __asm__ volatile(".word 0x7b | (" #func " << 25)"                   \
                         : "+r"(dio_a0) : "r"(dio_a1) : "memory");          \
    } while (0)

#endif /* DIO_RISCV */

#if DIO_EVENTS

/* Event tags, bits 63:60 of rs2 (spec section 4). */
#define DIO_TAG_VERSION    UINT64_C(0)
#define DIO_TAG_ROI_BEGIN  UINT64_C(1)
#define DIO_TAG_ROI_END    UINT64_C(2)
#define DIO_TAG_SPAN_BEGIN UINT64_C(3)
#define DIO_TAG_SPAN_END   UINT64_C(4)
#define DIO_TAG_STEP       UINT64_C(5)
#define DIO_TAG_LAYER      UINT64_C(6)
#define DIO_TAG_METRIC     UINT64_C(7)
#define DIO_TAG_MARK       UINT64_C(8)

#define DIO_PAYLOAD_MASK   ((UINT64_C(1) << 60) - 1)

/* One event_hint: .insn r 0x0b, 3, 0, x0, rs1 = literal VA, rs2 = word. */
DIO_INLINE void dio_event(uint64_t tag, const void *literal,
                          uint64_t payload)
{
    uint64_t word = (tag << 60) | (payload & DIO_PAYLOAD_MASK);
    __asm__ volatile(".insn r 0x0b, 3, 0, x0, %0, %1"
                     : : "r"(literal), "r"(word) : "memory");
}

#endif /* DIO_EVENTS */

/* Wire version: ON, once per process before the first ROI, coordinator. */
DIO_INLINE void dio_version(uint32_t required)
{
#if DIO_EVENTS
    static const char lit[] = "dio.version";
    dio_event(DIO_TAG_VERSION, lit, required);
#else
    (void)required;
#endif
}

/* Run control: m5 work_begin / work_end in both ON and OFF builds. */
DIO_INLINE void dio_roi_begin(void)
{
#if DIO_RISCV
    DIO_M5OP(0x5a); /* M5OP_WORK_BEGIN */
    DIO_M5OP(0x40); /* M5OP_RESET_STATS */
#endif
#if DIO_EVENTS
    {
        static const char lit[] = "dio.roi";
        dio_event(DIO_TAG_ROI_BEGIN, lit, 0);
    }
#endif
}

DIO_INLINE void dio_roi_end(void)
{
#if DIO_EVENTS
    {
        static const char lit[] = "dio.roi";
        dio_event(DIO_TAG_ROI_END, lit, 0);
    }
#endif
#if DIO_RISCV
    DIO_M5OP(0x5b); /* M5OP_WORK_END */
#endif
}

DIO_INLINE void dio_span_begin(const char *name)
{
#if DIO_EVENTS
    dio_event(DIO_TAG_SPAN_BEGIN, name, 0);
#else
    (void)name;
#endif
}

DIO_INLINE void dio_span_end(const char *name)
{
#if DIO_EVENTS
    dio_event(DIO_TAG_SPAN_END, name, 0);
#else
    (void)name;
#endif
}

/* Concatenate static literals; recorders apply the ordinary span-name grammar. */
#define DIO_PART_NAME(name) "dio.part." name
#define DIO_NODE_NAME(name) "dio.node." name
#define DIO_PART_BEGIN(name) dio_span_begin(DIO_PART_NAME(name))
#define DIO_PART_END(name)   dio_span_end(DIO_PART_NAME(name))
#define DIO_NODE_BEGIN(name) dio_span_begin(DIO_NODE_NAME(name))
#define DIO_NODE_END(name)   dio_span_end(DIO_NODE_NAME(name))

/* Activity-only copy of a coordinator span, for work on a team thread. */
#define DIO_TEAM_NAME(name) name ".dio.team"

/* Step and layer start markers; indices strictly increase (spec section 3). */
DIO_INLINE void dio_step(uint32_t index)
{
#if DIO_EVENTS
    static const char lit[] = "dio.step";
    dio_event(DIO_TAG_STEP, lit, index);
#else
    (void)index;
#endif
}

DIO_INLINE void dio_layer(uint32_t index)
{
#if DIO_EVENTS
    static const char lit[] = "dio.layer";
    dio_event(DIO_TAG_LAYER, lit, index);
#else
    (void)index;
#endif
}

/*
 * Signed point sample; the representable range is [-2^59, 2^59-1]. A value
 * outside it is never wrapped: the event is sent with a NULL name so the
 * simulator counts a diagnostic and marks the measurement invalid.
 */
DIO_INLINE void dio_metric(const char *key, int64_t value)
{
#if DIO_EVENTS
    if (value < -(INT64_C(1) << 59) || value > (INT64_C(1) << 59) - 1)
        key = 0;
    dio_event(DIO_TAG_METRIC, key, (uint64_t)value);
#else
    (void)key;
    (void)value;
#endif
}

DIO_INLINE void dio_mark(const char *name)
{
#if DIO_EVENTS
    dio_event(DIO_TAG_MARK, name, 0);
#else
    (void)name;
#endif
}

/* Absolute rdcycle / rdinstret of the calling hart; zero off-target. */
DIO_INLINE uint64_t dio_cycle(void)
{
#if DIO_RISCV
    uint64_t v;
    __asm__ volatile("rdcycle %0" : "=r"(v));
    return v;
#else
    return 0;
#endif
}

DIO_INLINE uint64_t dio_instret(void)
{
#if DIO_RISCV
    uint64_t v;
    __asm__ volatile("rdinstret %0" : "=r"(v));
    return v;
#else
    return 0;
#endif
}

#if defined(__cplusplus) && __cplusplus >= 201103L

/* Scope guard: constructor begins the span, destructor ends it. */
class dio_span_guard {
  public:
    explicit dio_span_guard(const char *name) : name_(name)
    {
        dio_span_begin(name_);
    }
    ~dio_span_guard() noexcept { dio_span_end(name_); }
    dio_span_guard(const dio_span_guard &) = delete;
    dio_span_guard &operator=(const dio_span_guard &) = delete;

  private:
    const char *name_;
};

#define DIO_SPAN_CAT2(a, b) a##b
#define DIO_SPAN_CAT(a, b) DIO_SPAN_CAT2(a, b)
/* Use inside braces; do not jump past the guard's destruction. */
#define DIO_SPAN(name) \
    dio_span_guard DIO_SPAN_CAT(dio_span_guard_, __COUNTER__)(name)

#endif /* __cplusplus */

#endif /* DIOLLAMA_H */
