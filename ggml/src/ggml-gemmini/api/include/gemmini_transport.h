/*
 * Gemmini command transport: the only place commands leave the software.
 *
 * issue() hands one command to the accelerator (or a model of it). It returns
 * when the command was accepted, never when its work is done. A command with
 * xd = 1 must be given a response pointer, one with xd = 0 must not: the
 * transport never invents a response for a command that has none.
 *
 * drain() is the Gemmini fence: on RoCC a CPU "fence", which Rocket stalls
 * until the accelerator is no longer busy. Gemmini returns no status for it
 *.
 */
#ifndef GEMMINI_TRANSPORT_H
#define GEMMINI_TRANSPORT_H

#include <stddef.h>
#include <stdint.h>

#include "gemmini_command.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct gemmini_transport {
    void *context;
    gemmini_status_t (*issue)(void *context, const gemmini_command_t *command, uint64_t *response);
    gemmini_status_t (*drain)(void *context);
} gemmini_transport_t;

/* Checks the xd/response pairing, then calls transport->issue. */
gemmini_status_t gemmini_issue(const gemmini_transport_t *transport, const gemmini_command_t *command,
                               uint64_t *response);
gemmini_status_t gemmini_issue_all(const gemmini_transport_t *transport, const gemmini_command_t *commands,
                                   size_t count);
gemmini_status_t gemmini_drain(const gemmini_transport_t *transport);

/*
 * RoCC custom-3 issue. On RISC-V it executes the instruction; on any other
 * target every call returns GEMMINI_ERR_NO_HARDWARE.
 */
const gemmini_transport_t *gemmini_rocc_transport(void);
int gemmini_rocc_available(void);


#ifdef __cplusplus
}
#endif

#endif /* GEMMINI_TRANSPORT_H */
