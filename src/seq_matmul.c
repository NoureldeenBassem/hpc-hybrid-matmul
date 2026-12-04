/*
 * seq_matmul.c  --  1. Sequential baseline
 * ---------------------------------------------------------------------------
 * Single-threaded C = A x B.  Its run time T_seq(N) is the reference used to
 * compute every speedup S = T_seq / T_parallel in the report.
 *
 * Kernels (-k):
 *   blocked (default) cache-blocked i-k-j kernel shared by all CPU versions
 *          (see matmul_tile in common.h)
 *   ikj    plain i-k-j loop order, no cache blocking (memory-bound for big N)
 *   ijk    textbook i-j-k triple loop (strided access to B) - shown only to
 *          illustrate why the loop order matters
 *   kahan  i-j-k with Kahan compensated summation (on B transposed) - used in
 *          the floating-point accuracy study to show how the summation
 *          algorithm, not just the precision, controls the rounding error
 *
 * Build : gcc -O3 -march=native -o seq_matmul seq_matmul.c -lm
 * Run   : ./seq_matmul -n 4000 [-k blocked|ikj|ijk|kahan] [--dump file] [--noverify]
 */
#include "common.h"

/* Tag written into --dump files.  The Makefile also builds this program with
 * -ffp-contract=off -DSEQ_TAG="seq_nofma" (no fused multiply-add) for the
 * floating-point accuracy study.                                          */
#ifndef SEQ_TAG
#define SEQ_TAG "seq"
#endif

/* Textbook loop order: inner loop walks down a column of B (stride N). */
static void matmul_ijk(const real *A, const real *B, real *C, int N)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            real sum = 0;
            for (int k = 0; k < N; k++)
                sum += A[IDX(i, k, N)] * B[IDX(k, j, N)];
            C[IDX(i, j, N)] = sum;
        }
}

/* Kahan (compensated) summation of each dot product.  B is transposed
 * first so that both operands are read with unit stride.  The compiler
 * must NOT reassociate here, so this file is never built with -ffast-math. */
static void matmul_kahan(const real *A, const real *B, real *C, int N)
{
    real *BT = (real *)xmalloc((size_t)N * N * sizeof(real));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            BT[IDX(j, i, N)] = B[IDX(i, j, N)];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            const real *a = &A[IDX(i, 0, N)], *b = &BT[IDX(j, 0, N)];
            real sum = 0, comp = 0;   /* no -ffast-math: order is kept */
            for (int k = 0; k < N; k++) {
                real y = a[k] * b[k] - comp;
                real t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
            C[IDX(i, j, N)] = sum;
        }
    free(BT);
}

int main(int argc, char *argv[])
{
    int N = 2000, verify = 1;
    const char *kernel = "blocked", *dump = NULL;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-n") && a + 1 < argc)       N = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-k") && a + 1 < argc)  kernel = argv[++a];
        else if (!strcmp(argv[a], "--dump") && a + 1 < argc) dump = argv[++a];
        else if (!strcmp(argv[a], "--noverify"))          verify = 0;
        else { fprintf(stderr, "usage: %s -n N [-k blocked|ikj|ijk|kahan] [--dump f] [--noverify]\n", argv[0]); return 1; }
    }

    size_t bytes = (size_t)N * N * sizeof(real);
    real *A = (real *)xmalloc(bytes), *B = (real *)xmalloc(bytes), *C = (real *)xmalloc(bytes);
    fill_matrix_rows(A, 0, 0, N, N);
    fill_matrix_rows(B, 1, 0, N, N);

    result_t r;
    result_init(&r, "seq", kernel, N);

    double t0 = wall_time();
    if (!strcmp(kernel, "ijk"))        matmul_ijk(A, B, C, N);
    else if (!strcmp(kernel, "kahan")) matmul_kahan(A, B, C, N);
    else if (!strcmp(kernel, "ikj"))   matmul_rows_ikj(A, B, C, 0, N, N);
    else                               matmul_rows_blocked(A, B, C, N, N);
    double t1 = wall_time();

    r.t_total = r.t_comp = t1 - t0;
    r.checksum = checksum_matrix(C, N);
    r.pass = verify ? verify_result(C, N, &r.max_rel_err) : 1;
    result_print(&r);
    if (dump) {
        char tag[32];
        if (!strcmp(kernel, "blocked")) snprintf(tag, sizeof tag, "%s", SEQ_TAG);
        else                        snprintf(tag, sizeof tag, "seq_%s", kernel);
        dump_sample_rows(dump, tag, C, N);
    }

    free(A); free(B); free(C);
    return r.pass ? 0 : 2;
}
