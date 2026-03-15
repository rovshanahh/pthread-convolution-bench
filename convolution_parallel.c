/*
 * convolution_parallel.c
 * Parallel 2D Image Convolution using Pthreads
 *
 * Compile: gcc convolution_parallel.c -o conv_parallel -lpthread -lm
 * Run:     ./conv_parallel
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <pthread.h>
#include <time.h>
#include <math.h>

#define KERNEL_SIZE  5
#define MAX_THREADS  64
#define OUTPUT_FILE  "results_parallel.txt"

/*
 * 5x5 Gaussian blur kernel — all weights sum to 1.0.
 * Center (36/256) contributes most; weights fall off outward.
 */
static const float KERNEL[KERNEL_SIZE][KERNEL_SIZE] = {
    {1/256.0f,  4/256.0f,  6/256.0f,  4/256.0f, 1/256.0f},
    {4/256.0f, 16/256.0f, 24/256.0f, 16/256.0f, 4/256.0f},
    {6/256.0f, 24/256.0f, 36/256.0f, 24/256.0f, 6/256.0f},
    {4/256.0f, 16/256.0f, 24/256.0f, 16/256.0f, 4/256.0f},
    {1/256.0f,  4/256.0f,  6/256.0f,  4/256.0f, 1/256.0f}
};

/* Shared by all threads — threads READ g_img_in, WRITE to g_img_out */
static float *g_img_in  = NULL;
static float *g_img_out = NULL;
static int    g_rows    = 0;
static int    g_cols    = 0;

/* Job ticket handed to each thread — defines which rows it owns */
typedef struct {
    int start_row;
    int end_row;
} ThreadArgs;

/*
 * THREAD FUNCTION — runs on every worker thread simultaneously.
 * Each thread works on its own row band; no two threads write the same pixel.
 * This is why no locking is needed — zero overlap in writes.
 */
void *convolve(void *arg)
{
    ThreadArgs *a    = (ThreadArgs *)arg;  /* cast void* back to our struct */
    int         half = KERNEL_SIZE / 2;   /* = 2; kernel reaches 2 pixels in each direction */

    for (int r = a->start_row; r < a->end_row; r++) {
        for (int c = 0; c < g_cols; c++) {
            float sum = 0.0f;

            /* Slide 5x5 kernel over this pixel's neighborhood — core convolution */
            for (int kr = -half; kr <= half; kr++) {
                for (int kc = -half; kc <= half; kc++) {
                    int rr = r + kr;
                    int cc = c + kc;

                    /* Border clamping: snap out-of-bounds coords to nearest edge pixel */
                    if (rr < 0)        rr = 0;
                    if (rr >= g_rows)  rr = g_rows - 1;
                    if (cc < 0)        cc = 0;
                    if (cc >= g_cols)  cc = g_cols - 1;

                    /* pixel value x kernel weight; rr*g_cols+cc converts 2D to 1D index */
                    sum += g_img_in[rr * g_cols + cc] * KERNEL[kr + half][kc + half];
                }
            }
            g_img_out[r * g_cols + c] = sum;  /* write result to output buffer only */
        }
    }
    return NULL;
}

/* Run convolution for given image size, thread count, and repetitions. Returns wall time. */
double run_convolution(int N, int nthreads, int reps)
{
    g_rows = N;
    g_cols = N;

    srand(42);  /* fixed seed — same image every run for fair comparison */
    for (int i = 0; i < N * N; i++)
        g_img_in[i] = (float)(rand() % 256);
    memset(g_img_out, 0, (size_t)N * N * sizeof(float));

    pthread_t  threads[MAX_THREADS];
    ThreadArgs args[MAX_THREADS];

    /* Divide rows evenly; first 'remainder' threads get one extra row */
    int rows_per_thread = N / nthreads;
    int remainder       = N % nthreads;

    int current_row = 0;
    for (int i = 0; i < nthreads; i++) {
        args[i].start_row = current_row;
        args[i].end_row   = current_row + rows_per_thread + (i < remainder ? 1 : 0);
        current_row = args[i].end_row;
    }

    /* Start timing — includes thread overhead, computation, and memory access */
    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    for (int rep = 0; rep < reps; rep++) {

        /* Launch all threads — they now run in parallel on separate CPU cores */
        for (int i = 0; i < nthreads; i++)
            pthread_create(&threads[i], NULL, convolve, &args[i]);

        /* BARRIER — wait for all threads to finish before touching the buffers */
        for (int i = 0; i < nthreads; i++)
            pthread_join(threads[i], NULL);

        /* Swap buffers (just pointer swap, no data copied) — output becomes next input */
        float *tmp = g_img_in;
        g_img_in   = g_img_out;
        g_img_out  = tmp;
    }

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    return (t_end.tv_sec  - t_start.tv_sec)
         + (t_end.tv_nsec - t_start.tv_nsec) / 1e9;
}

void print_both(FILE *f, const char *fmt, ...)
{
    va_list args;
    va_start(args, fmt); vprintf(fmt, args);     va_end(args);
    va_start(args, fmt); vfprintf(f, fmt, args); va_end(args);
}

int main(void)
{
    int sizes[] = {  512, 1024, 2048, 4096 };
    int reps[]  = {  100,  100,   50,   20 };
    int n_sizes = 4;

    int thread_counts[] = { 1, 2, 4, 8, 16, 32, 64 };
    int n_threads = 7;

    int maxN = sizes[n_sizes - 1];
    g_img_in  = (float *)malloc((size_t)maxN * maxN * sizeof(float));
    g_img_out = (float *)malloc((size_t)maxN * maxN * sizeof(float));
    if (!g_img_in || !g_img_out) { printf("Error: malloc failed.\n"); return 1; }

    FILE *f = fopen(OUTPUT_FILE, "w");
    if (!f) { printf("Error: could not open output file.\n"); return 1; }

    print_both(f, "================================================================\n");
    print_both(f, "  Parallel 2D Image Convolution — Pthreads\n");
    print_both(f, "================================================================\n");

    for (int s = 0; s < n_sizes; s++) {
        int N = sizes[s];
        int R = reps[s];

        print_both(f, "\n  Image size: %dx%d   Repetitions: %d\n", N, N, R);
        print_both(f, "  %-10s %-14s %-10s %-12s\n", "Threads", "Time (s)", "Speedup", "Efficiency");
        print_both(f, "  --------------------------------------------------\n");

        double time_1thread = 0.0;

        for (int t = 0; t < n_threads; t++) {
            int    nt      = thread_counts[t];
            double elapsed = run_convolution(N, nt, R);

            if (nt == 1) time_1thread = elapsed;

            /* Speedup = how many times faster than 1 thread
             * Efficiency = speedup / threads (1.0 = perfect, drops with overhead) */
            double speedup    = time_1thread / elapsed;
            double efficiency = speedup / nt;

            print_both(f, "  %-10d %-14.4f %-10.4f %-12.4f\n", nt, elapsed, speedup, efficiency);
        }
    }

    print_both(f, "\n================================================================\n");
    print_both(f, "  Done. Results saved to: %s\n", OUTPUT_FILE);
    print_both(f, "================================================================\n");

    fclose(f);
    free(g_img_in);
    free(g_img_out);
    return 0;
}