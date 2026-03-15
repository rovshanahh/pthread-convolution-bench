/*
 * convolution_mutex.c
 * Parallel 2D Image Convolution — MUTEX version
 *
 * Demonstrates mutex synchronisation for a shared counter
 * and a mutex + condition variable barrier (macOS safe).
 *
 * Compile: gcc convolution_mutex.c -o conv_mutex -lpthread -lm
 * Run:     ./conv_mutex
 *
 * Output:  printed to terminal AND saved to results_mutex.txt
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
 #define OUTPUT_FILE  "results_mutex.txt"
 
 static const float KERNEL[KERNEL_SIZE][KERNEL_SIZE] = {
     {1/256.0f,  4/256.0f,  6/256.0f,  4/256.0f, 1/256.0f},
     {4/256.0f, 16/256.0f, 24/256.0f, 16/256.0f, 4/256.0f},
     {6/256.0f, 24/256.0f, 36/256.0f, 24/256.0f, 6/256.0f},
     {4/256.0f, 16/256.0f, 24/256.0f, 16/256.0f, 4/256.0f},
     {1/256.0f,  4/256.0f,  6/256.0f,  4/256.0f, 1/256.0f}
 };
 
 /* ---------- shared data ---------- */
 static float  *g_img_in   = NULL;
 static float  *g_img_out  = NULL;
 static int     g_rows     = 0;
 static int     g_cols     = 0;
 static int     g_nthreads = 0;
 static int     g_reps     = 0;
 
 /* mutex: protects shared completed-rows counter */
 static int             g_completed_rows = 0;
 static pthread_mutex_t g_counter_mutex;
 
 /* barrier: mutex + condition variable (macOS compatible) */
 static int             g_barrier_count = 0;
 static int             g_barrier_phase = 0;
 static pthread_mutex_t g_barrier_mutex;
 static pthread_cond_t  g_barrier_cond;
 
 static void thread_barrier(void)
 {
     pthread_mutex_lock(&g_barrier_mutex);
     int local_phase = g_barrier_phase;
     g_barrier_count++;
     if (g_barrier_count == g_nthreads) {
         g_barrier_count = 0;
         g_barrier_phase = 1 - local_phase;
         pthread_cond_broadcast(&g_barrier_cond);
     } else {
         while (g_barrier_phase == local_phase)
             pthread_cond_wait(&g_barrier_cond, &g_barrier_mutex);
     }
     pthread_mutex_unlock(&g_barrier_mutex);
 }
 
 typedef struct {
     long thread_id;
     int  row_start;
     int  row_end;
 } ThreadArg;
 
 void *convolution_thread(void *arg)
 {
     ThreadArg *targ = (ThreadArg *)arg;
     int half = KERNEL_SIZE / 2;
 
     for (int rep = 0; rep < g_reps; rep++) {
 
         for (int r = targ->row_start; r < targ->row_end; r++) {
             for (int c = 0; c < g_cols; c++) {
                 float sum = 0.0f;
                 for (int kr = -half; kr <= half; kr++) {
                     for (int kc = -half; kc <= half; kc++) {
                         int rr = r + kr;
                         int cc = c + kc;
                         if (rr < 0) rr = 0;
                         if (rr >= g_rows) rr = g_rows - 1;
                         if (cc < 0) cc = 0;
                         if (cc >= g_cols) cc = g_cols - 1;
                         sum += g_img_in[rr * g_cols + cc]
                                * KERNEL[kr + half][kc + half];
                     }
                 }
                 g_img_out[r * g_cols + c] = sum;
             }
         }
 
         /* mutex: update shared progress counter */
         pthread_mutex_lock(&g_counter_mutex);
         g_completed_rows += (targ->row_end - targ->row_start);
         pthread_mutex_unlock(&g_counter_mutex);
 
         /* barrier 1: all threads finish writing before swap */
         thread_barrier();
 
         if (targ->thread_id == 0) {
             float *tmp   = g_img_in;
             g_img_in     = g_img_out;
             g_img_out    = tmp;
             g_completed_rows = 0;
         }
 
         /* barrier 2: all threads wait for swap to complete */
         thread_barrier();
     }
 
     pthread_exit(NULL);
 }
 
 /* ---------- run one configuration, return wall time ---------- */
 double run_convolution(int N, int nthreads, int reps)
 {
     g_rows     = N;
     g_cols     = N;
     g_nthreads = nthreads;
     g_reps     = reps;
 
     srand(42);
     for (int i = 0; i < N * N; i++)
         g_img_in[i] = (float)(rand() % 256);
     memset(g_img_out, 0, (size_t)N * N * sizeof(float));
 
     /* reset barrier and counter state */
     g_completed_rows = 0;
     g_barrier_count  = 0;
     g_barrier_phase  = 0;
 
     pthread_t threads[MAX_THREADS];
     ThreadArg args[MAX_THREADS];
 
     int rows_per_thread = N / nthreads;
     int remainder       = N % nthreads;
 
     struct timespec t_start, t_end;
     clock_gettime(CLOCK_MONOTONIC, &t_start);
 
     int current_row = 0;
     for (int i = 0; i < nthreads; i++) {
         args[i].thread_id = (long)i;
         args[i].row_start = current_row;
         args[i].row_end   = current_row + rows_per_thread + (i < remainder ? 1 : 0);
         current_row = args[i].row_end;
         pthread_create(&threads[i], NULL, convolution_thread, (void *)&args[i]);
     }
 
     for (int i = 0; i < nthreads; i++)
         pthread_join(threads[i], NULL);
 
     clock_gettime(CLOCK_MONOTONIC, &t_end);
 
     return (t_end.tv_sec  - t_start.tv_sec)
          + (t_end.tv_nsec - t_start.tv_nsec) / 1e9;
 }
 
 /* ---------- print to both terminal and file ---------- */
 void print_both(FILE *f, const char *fmt, ...)
 {
     va_list args;
     va_start(args, fmt);
     vprintf(fmt, args);
     va_end(args);
     va_start(args, fmt);
     vfprintf(f, fmt, args);
     va_end(args);
 }
 
 /* ---------- main ---------- */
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
 
     pthread_mutex_init(&g_counter_mutex, NULL);
     pthread_mutex_init(&g_barrier_mutex, NULL);
     pthread_cond_init(&g_barrier_cond,   NULL);
 
     FILE *f = fopen(OUTPUT_FILE, "w");
     if (!f) { printf("Error: could not open %s\n", OUTPUT_FILE); return 1; }
 
     print_both(f, "================================================================\n");
     print_both(f, "  Parallel 2D Image Convolution — Mutex version\n");
     print_both(f, "================================================================\n");
 
     for (int s = 0; s < n_sizes; s++) {
         int N = sizes[s];
         int R = reps[s];
 
         print_both(f, "\n  Image size: %dx%d   Repetitions: %d\n", N, N, R);
         print_both(f, "  %-10s %-14s %-10s %-12s\n",
                    "Threads", "Time (s)", "Speedup", "Efficiency");
         print_both(f, "  --------------------------------------------------\n");
 
         double time_1thread = 0.0;
 
         for (int t = 0; t < n_threads; t++) {
             int    nt      = thread_counts[t];
             double elapsed = run_convolution(N, nt, R);
 
             if (nt == 1) time_1thread = elapsed;
 
             double speedup    = time_1thread / elapsed;
             double efficiency = speedup / nt;
 
             print_both(f, "  %-10d %-14.4f %-10.4f %-12.4f\n",
                        nt, elapsed, speedup, efficiency);
         }
     }
 
     print_both(f, "\n================================================================\n");
     print_both(f, "  Done. Results saved to: %s\n", OUTPUT_FILE);
     print_both(f, "================================================================\n");
 
     fclose(f);
     pthread_mutex_destroy(&g_counter_mutex);
     pthread_mutex_destroy(&g_barrier_mutex);
     pthread_cond_destroy(&g_barrier_cond);
     free(g_img_in);
     free(g_img_out);
     return 0;
 }