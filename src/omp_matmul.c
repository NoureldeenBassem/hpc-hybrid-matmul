/*
 * omp_matmul.c  --  2. OpenMP version (shared memory)
 * ----------------------------------------------------------------------------
 * Fork-join: at "#pragma omp parallel for" the main thread starts a team of
 * threads, the loop iterations are shared among them, and all threads wait
 * at the end of the loop.
 *
 *   parallel for   : the tiles of C are shared among the threads
 *   reduction      : sum of C[i][j]^2 (Frobenius norm), and the dot kernel
 *   schedule types : static / dynamic / guided with a chosen chunk size
 *   thread scaling : the number of threads is a command-line argument
 *
 * Kernels:
 *   blocked  parallel for over the tiles (default)                <- REQUIRED
 *   rows     parallel for over single rows, plain i-k-j loop     <- EXTRA
 *   dot      each C[i][j] is a dot product with "omp simd reduction" <- EXTRA
 * The EXTRA kernels are not required by the project PDF. They are used in the
 * report: rows in Figure 2, dot in Figure 2 and Table 9 (accuracy).
 *
 * Build: gcc -O3 -march=native -fopenmp -o omp_matmul omp_matmul.c -lm
 * Run  : ./omp_matmul 2000 4                     (n, threads)
 *        ./omp_matmul 2000 4 dynamic 1           (n, threads, schedule, chunk)
 *        ./omp_matmul 2000 4 static 0 dot        (..., kernel)
 *        ./omp_matmul 2000 4 static 0 blocked omp.bin   (..., file for compare_accuracy)
 *        chunk 0 = OpenMP default chunk size
 */
#include "common.h"
#include <omp.h>

/* Parallel for over the tiles. collapse(2) joins the two loops into one list
 * of tiles. Each tile is written by one thread only, so there is no data race. */
static void multiply_blocked(const real *A, const real *B, real *C, int n)
{
    int tiles_i = num_tiles(n, TILE_I);
    int tiles_j = num_tiles(n, TILE_J);
    int ti, tj;
    #pragma omp parallel for collapse(2) schedule(runtime) shared(A, B, C, n, tiles_i, tiles_j) private(ti, tj)
    for (ti = 0; ti < tiles_i; ti++)
        for (tj = 0; tj < tiles_j; tj++)
            multiply_tile_id(A, B, C, ti, tj, n, n);
}

/* EXTRA (not required by the project PDF): report Figure 2.
 * Parallel for over single rows of C, plain i-k-j loop (no tiling). */
static void multiply_rows_omp(const real *A, const real *B, real *C, int n)
{
    int i;
    #pragma omp parallel for schedule(runtime) shared(A, B, C, n) private(i)
    for (i = 0; i < n; i++)
        multiply_rows_ikj(&A[IDX(i, 0, n)], B, &C[IDX(i, 0, n)], 1, n);
}

/* EXTRA (not required by the project PDF): report Figure 2 and Table 9.
 * Dot-product kernel: B is transposed, then each C[i][j] is a dot product.
 * "omp simd reduction" keeps partial sums in vector lanes and adds them at
 * the end, which changes the order of the additions (accuracy study).      */
static void multiply_dot(const real *A, const real *B, real *C, int n)
{
    real *BT = new_matrix(n, n);
    int i, j;
    #pragma omp parallel for shared(B, BT, n) private(i, j)
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            BT[IDX(j, i, n)] = B[IDX(i, j, n)];

    #pragma omp parallel for collapse(2) schedule(runtime) shared(A, BT, C, n) private(i, j)
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) {
            real sum = 0;
            #pragma omp simd reduction(+:sum)
            for (int k = 0; k < n; k++)
                sum += A[IDX(i, k, n)] * BT[IDX(j, k, n)];
            C[IDX(i, j, n)] = sum;
        }
    free(BT);
}

int main(int argc, char *argv[])
{
    int n        = (argc > 1) ? atoi(argv[1]) : 2000;     /* matrix size          */
    int threads  = (argc > 2) ? atoi(argv[2]) : 4;        /* number of threads    */
    char *sched  = (argc > 3) ? argv[3] : "static";       /* schedule type        */
    int chunk    = (argc > 4) ? atoi(argv[4]) : 0;        /* chunk size           */
    char *kernel = (argc > 5) ? argv[5] : "blocked";      /* which kernel (only "blocked" is required) */
    char *file   = (argc > 6) ? argv[6] : NULL;           /* optional sample file */

    /* thread scaling: choose the number of threads */
    omp_set_num_threads(threads);

    /* schedule types: used by every schedule(runtime) loop */
    if      (strcmp(sched, "dynamic") == 0) omp_set_schedule(omp_sched_dynamic, chunk);
    else if (strcmp(sched, "guided")  == 0) omp_set_schedule(omp_sched_guided, chunk);
    else                                    omp_set_schedule(omp_sched_static, chunk);

    real *A = new_matrix(n, n);
    real *B = new_matrix(n, n);
    real *C = new_matrix(n, n);
    fill_matrix(A, 0, 0, n, n);
    fill_matrix(B, 1, 0, n, n);

    double start = omp_get_wtime();
    if      (strcmp(kernel, "rows") == 0) multiply_rows_omp(A, B, C, n);   /* EXTRA */
    else if (strcmp(kernel, "dot")  == 0) multiply_dot(A, B, C, n);        /* EXTRA */
    else                                  multiply_blocked(A, B, C, n);    /* REQUIRED (default) */
    double end = omp_get_wtime();

    /* reduction: each thread sums its part privately, OpenMP adds the parts */
    double sum = 0.0;
    long t;
    #pragma omp parallel for reduction(+:sum) private(t)
    for (t = 0; t < (long)n * n; t++)
        sum += (double)C[t] * C[t];

    printf("OpenMP      n = %d, threads = %d, schedule = %s,%d, kernel = %s\n", n, threads, sched, chunk, kernel);
    printf("Time        = %.4f s  (%.2f GFLOP/s)\n", end - start, 2.0 * n * n * (double)n / (end - start) * 1e-9);
    printf("||C||       = %.10e (reduction)\n", sqrt(sum));
    printf("Result      = %s\n", check_result(C, n) ? "PASSED" : "FAILED");
    if (file) save_sample_rows(file, strcmp(kernel, "blocked") == 0 ? "omp" :
                               strcmp(kernel, "rows") == 0 ? "omp_rows" : "omp_dot", C, n);

    free(A); free(B); free(C);
    return 0;
}
