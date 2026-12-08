/*
 * Minimal DioLlama SDK example ("Instrument a program" in the DioLlama docs): a timed region with
 * steps, layers, two spans per layer and a metric. Setup runs before the ROI.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "diollama.h"

#define STEPS 2
#define LAYERS 3
#define N 4096

static int32_t weights[LAYERS][N];
static int32_t act[N];

static int64_t layer_forward(int layer)
{
    int64_t nonzero = 0;

    dio_span_begin("app.prepare");
    for (int i = 0; i < N; i++) {
        act[i] = act[i] / 2 + 1;
        nonzero += act[i] != 0;
    }
    dio_span_end("app.prepare");

    dio_span_begin("app.compute");
    int64_t acc = 0;
    for (int i = 0; i < N; i++)
        acc += (int64_t)act[i] * weights[layer][i];
    dio_span_end("app.compute");

    dio_metric("app.nonzero", nonzero);
    return acc;
}

int main(void)
{
    /* Setup ("model load") stays outside the region of interest. */
    for (int l = 0; l < LAYERS; l++)
        for (int i = 0; i < N; i++)
            weights[l][i] = (i * 7 + l) % 13 - 6;

    dio_version(DIO_SDK_VERSION);
    dio_roi_begin();

    int64_t result = 0;
    for (int s = 0; s < STEPS; s++) {
        dio_step((uint32_t)s);
        for (int l = 0; l < LAYERS; l++) {
            dio_layer((uint32_t)l);
            result += layer_forward(l);
        }
    }

    dio_roi_end();

    printf("result %lld\n", (long long)result);
    return EXIT_SUCCESS;
}
