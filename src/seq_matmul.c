/*
 * seq_matmul.c  --  1. Sequential version (baseline)
 * ----------------------------------------------------------------------------
 * One thread. Its time T_seq is the reference for every speedup:
 *     speedup S = T_seq / T_parallel,   efficiency E = S / cores
 *
 * Kernels:
 *   blocked  tiled i-k-j multiply (default, shared by all CPU versions)  <- REQUIRED
 *   ikj      plain i-k-j loop without tiling                     <- EXTRA
 *   ijk      textbook i-j-k loop: the inner loop jumps down B    <- EXTRA
 *   kahan    i-j-k with Kahan compensated summation              <- EXTRA
 * The EXTRA kernels are not required by the project PDF. They are used in the
 * report: ikj and ijk in Table 2 (effect of loop order and tiling), kahan in
 * the accuracy chapter (Table 9).
 *
 * Build: gcc -O3 -march=native -o seq_matmul seq_matmul.c -lm
 * Run  : ./seq_matmul 2000                  (n)
 *        ./seq_matmul 2000 ijk              (n, kernel)
 *        ./seq_matmul 2000 blocked seq.bin  (n, kernel, file for compare_accuracy)
 */
#include "common.h"

/* EXTRA (not required by the project PDF): report Table 2.
 * Textbook i-j-k loop: C[i][j] = sum over k of A[i][k] * B[k][j].
 * B is read down a column (stride n), which is slow for the cache. */
static void multiply_ijk(const real *A, const real *B, real *C, int n)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            real sum = 0;
            for (int k = 0; k < n; k++)
                sum += A[IDX(i, k, n)] * B[IDX(k, j, n)];
            C[IDX(i, j, n)] = sum;
        }
}

/* EXTRA (not required by the project PDF): report Table 9 (accuracy).
 * Kahan summation: 'comp' keeps the small part lost in each addition and adds
 * it back in the next one, so the rounding error of the sum is much smaller.
 * B is transposed first so both operands are read along rows.               */
static void multiply_kahan(const real *A, const real *B, real *C, int n)
{
    real *BT = new_matrix(n, n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            BT[IDX(j, i, n)] = B[IDX(i, j, n)];

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            real sum = 0, comp = 0;
            for (int k = 0; k < n; k++) {
                real y = A[IDX(i, k, n)] * BT[IDX(j, k, n)] - comp;
                real t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
            C[IDX(i, j, n)] = sum;
        }
    free(BT);
}

int main(int argc, char *argv[])
{
    int n        = (argc > 1) ? atoi(argv[1]) : 2000;     /* matrix size          */
    char *kernel = (argc > 2) ? argv[2] : "blocked";      /* which kernel (only "blocked" is required) */
    char *file   = (argc > 3) ? argv[3] : NULL;           /* optional sample file */

    real *A = new_matrix(n, n);
    real *B = new_matrix(n, n);
    real *C = new_matrix(n, n);
    fill_matrix(A, 0, 0, n, n);
    fill_matrix(B, 1, 0, n, n);

    double start = get_time();
    if      (strcmp(kernel, "ikj")   == 0) multiply_rows_ikj(A, B, C, n, n);     /* EXTRA */
    else if (strcmp(kernel, "ijk")   == 0) multiply_ijk(A, B, C, n);             /* EXTRA */
    else if (strcmp(kernel, "kahan") == 0) multiply_kahan(A, B, C, n);           /* EXTRA */
    else                                   matmul_rows_blocked(A, B, C, n, n);   /* REQUIRED (default) */
    double end = get_time();

    printf("Sequential  n = %d, kernel = %s\n", n, kernel);
    printf("Time        = %.4f s  (%.2f GFLOP/s)\n", end - start, 2.0 * n * n * (double)n / (end - start) * 1e-9);
    printf("Result      = %s\n", check_result(C, n) ? "PASSED" : "FAILED");
    if (file) {                                           /* name used by compare_accuracy */
        char name[32];
        /* EXTRA: the no-FMA build (seq_matmul_nofma) is used only in report Table 9 */
#ifdef NOFMA
        snprintf(name, sizeof name, "seq_nofma");
#else
        if (strcmp(kernel, "blocked") == 0) snprintf(name, sizeof name, "seq");
        else                                snprintf(name, sizeof name, "seq_%s", kernel);
#endif
        save_sample_rows(file, name, C, n);
    }

    free(A); free(B); free(C);
    return 0;
}
