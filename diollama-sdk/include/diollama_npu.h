/*
 * DioLlama NPU backend transport (DioLlama SDK specification, section 7.2).
 *
 * Header-only issue/fence primitives for a guest NPU backend. They are plain
 * inline assembly: no instrumentation switch affects them, and each carries
 * a "memory" clobber so the compiler cannot move buffer accesses across it.
 *
 *   dio_npu_issue(funct, rs1, rs2)     posted command: custom-3 (0x7b),
 *                                      funct3=3 (xd=0, xs1=1, xs2=1), rd=x0
 *   dio_npu_issue_rd(funct, rs1, rs2)  responding command: funct3=7 (xd=1);
 *                                      returns the uint64_t register value
 *   dio_npu_fence()                    plain RISC-V fence
 *
 * funct must be an integer constant expression in 0..127 (an "i"
 * constraint feeds it to .insn); anything else fails to assemble. rs1 and
 * rs2 are uint64_t. Only the wired hart (DIO_NPU_WIRED_HART) may issue.
 */
#ifndef DIOLLAMA_NPU_H
#define DIOLLAMA_NPU_H

#include <stdint.h>

#if defined(__riscv)

#define dio_npu_issue(funct, rs1, rs2)                                        \
    do {                                                                      \
        __asm__ volatile(".insn r 0x7b, 3, %0, x0, %1, %2"                    \
                         :                                                    \
                         : "i"(funct), "r"((uint64_t)(rs1)),                  \
                           "r"((uint64_t)(rs2))                               \
                         : "memory");                                         \
    } while (0)

#define dio_npu_issue_rd(funct, rs1, rs2)                                     \
    ({                                                                        \
        uint64_t dio_npu_rd_;                                                 \
        __asm__ volatile(".insn r 0x7b, 7, %1, %0, %2, %3"                    \
                         : "=r"(dio_npu_rd_)                                  \
                         : "i"(funct), "r"((uint64_t)(rs1)),                  \
                           "r"((uint64_t)(rs2))                               \
                         : "memory");                                         \
        dio_npu_rd_;                                                          \
    })

static inline void dio_npu_fence(void)
{
    __asm__ volatile("fence" ::: "memory");
}

#endif /* __riscv */

#endif /* DIOLLAMA_NPU_H */
