#include "issuer.hpp"
#include "../ggml-dio.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <omp.h>
#include <semaphore.h>
#include <thread>

namespace {
// One port, one outstanding request. The acknowledgement keeps stack arguments
// alive and orders DMA completion before the submitting thread consumes output.
std::mutex submit;
sem_t ready, done;
void (*request)(void *);
void * argument;
bool started;
bool direct;

void wait(sem_t & sem) {
    while (sem_wait(&sem) != 0) {
        if (errno != EINTR) { std::abort(); }
    }
}

struct Command {
    const gemmini_command_t * cmd;
    uint64_t * response;
    gemmini_status_t status;
};

void issue(void * p) {
    DIO_SPAN("npu.issue");
    auto & c = *static_cast<Command *>(p);
    const auto * hw = ggml_gemmini_direct_transport();
    c.status = c.cmd ? hw->issue(hw->context, c.cmd, c.response) : hw->drain(hw->context);
}

gemmini_status_t send(void *, const gemmini_command_t * cmd, uint64_t * response) {
    Command c{cmd, response, GEMMINI_ERR_TRANSPORT};
    ggml_gemmini_issuer_call(issue, &c);
    return c.status;
}
gemmini_status_t drain(void *) { return send(nullptr, nullptr, nullptr); }
} // namespace

const gemmini_transport_t * ggml_gemmini_issuer_transport() {
    if (direct) {
        return ggml_gemmini_direct_transport();
    }
    static const gemmini_transport_t transport{nullptr, send, drain};
    return &transport;
}

void ggml_gemmini_issuer_call(void (*fn)(void *), void * arg) {
    if (direct) {
        // Coordinator markers stay on the main thread in direct mode.
        fn(arg);
        return;
    }
    if (!started) {
        std::fputs("Gemmini dedicated issuer requires linking with -Wl,--wrap=main\n", stderr);
        std::abort();
    }
    std::lock_guard<std::mutex> lock(submit);
    argument = arg;
    request = fn;
    sem_post(&ready);
    wait(done);
}

int ggml_gemmini_issuer_main(int (*entry)(int, char **, char **), int argc, char ** argv, char ** envp) {
    const int threads = omp_get_max_threads();
    if (threads < 2 || omp_get_num_procs() < 2 || omp_get_thread_limit() < 2) {
        direct = true;
        omp_set_num_threads(1);
        std::fputs("Gemmini dedicated issuer disabled: fewer than two harts/threads available; using direct RoCC\n", stderr);
        return entry(argc, argv, envp);
    }
    if (sem_init(&ready, 0, 0) || sem_init(&done, 0, 0)) {
        std::fputs("Gemmini dedicated issuer requires POSIX semaphores\n", stderr);
        return EXIT_FAILURE;
    }
    started = true;
    int result;
    std::thread host([&] {
        omp_set_num_threads(threads - 1);
        result = entry(argc, argv, envp);
        ggml_gemmini_issuer_call(nullptr, nullptr);
    });
    for (;;) {
        wait(ready);
        const auto fn = request;
        if (fn) { fn(argument); }
        sem_post(&done);
        if (!fn) { break; }
    }
    host.join();
    started = false;
    sem_destroy(&done);
    sem_destroy(&ready);
    return result;
}
