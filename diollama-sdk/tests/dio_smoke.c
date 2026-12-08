/*
 * DioLlama SDK smoke test: every call once, nested spans, two workers,
 * three malformed names. Expected simulator events: dio_smoke.expected.
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>

#include "diollama.h"

/* 70 bytes, no NUL: the simulator must not accept a truncated name. */
static const char unterminated[70] = { [0 ... 69] = 'a' };

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t all_ready = PTHREAD_COND_INITIALIZER;
static int ready;
static volatile uint64_t sink;

static void *worker(void *arg)
{
    int64_t value = (int64_t)(intptr_t)arg;

    pthread_mutex_lock(&lock);
    if (++ready == 2)
        pthread_cond_broadcast(&all_ready);
    while (ready < 2)
        pthread_cond_wait(&all_ready, &lock);
    pthread_mutex_unlock(&lock);

    dio_span_begin("w.work");
    for (int i = 0; i < 1000; i++)
        sink += (uint64_t)i;
    dio_metric("w.v", value);
    dio_span_end("w.work");
    return NULL;
}

int main(void)
{
    pthread_t threads[2];
    uint64_t c0 = dio_cycle();

    dio_version(DIO_SDK_VERSION);
    dio_roi_begin();

    dio_step(0);
    dio_layer(0);
    dio_span_begin("a.outer");
    dio_span_begin("a.inner");
    dio_span_end("a.inner");
    dio_span_end("a.outer");

    dio_layer(1);
    pthread_create(&threads[0], NULL, worker, (void *)(intptr_t)5);
    pthread_create(&threads[1], NULL, worker, (void *)(intptr_t)-1);
    pthread_join(threads[0], NULL);
    pthread_join(threads[1], NULL);
    dio_mark("m.point");

    dio_step(1);
    dio_mark("Bad.Name");
    dio_mark(unterminated);
    dio_mark(NULL);

    dio_roi_end();

#if DIO_RISCV
    if (dio_cycle() <= c0 || dio_instret() == 0) {
        puts("SMOKE FAIL: counters");
        return 1;
    }
#endif
    (void)c0;
    puts("SMOKE OK");
    return 0;
}
