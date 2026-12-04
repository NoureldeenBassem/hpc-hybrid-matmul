/*
 * omp_matmul.c  --  2. OpenMP shared-memory version
 * ---------------------------------------------------------------------------
 * Fork-join loop parallelism (Lecture 3): the master thread forks a team at
 * "#pragma omp parallel for", the iterations of the outer loop are shared
 * among the threads and the team joins at the implicit barrier.
 *
 * Kernels (-k):
 *   blocked (default) "#pragma omp parallel for collapse(2)" over the
 *                   (row-tile, column-tile) pairs of C.  Every thread runs
 *                   the same cache-blocked kernel as the sequential code on
 *                   its own tiles -> no data races (each C tile is written
 *                   by exactly one thread) and bit-identical results.
 *   rows            "#pragma omp parallel for" over the single rows i of C
 *                   with the plain (unblocked) i-k-j body: simplest possible
 *                   parallelisation, but memory-bandwidth bound for big N.
 *   dot             each C[i][j] is a dot product computed with
 *                   "#pragma omp simd reduction(+:sum)" on B transposed,
 *                   while the (i,j) iteration space is shared with
 *                   "parallel for collapse(2)".  The reduction re-associates
 *                   the additions, which changes the rounding (see report).
 *
 * The schedule clause is "schedule(runtime)" and the kind/chunk are chosen
 * on the command line through omp_set_schedule(), so one binary is used to
 * compare static / dynamic / guided (Lecture 3, FOR directive SCHEDULE).
 *
 * A thread-level "reduction(+:...)" is also used to compute the Frobenius
 * norm of C in parallel.
 *
 * Build : gcc -O3 -march=native -fopenmp -o omp_matmul omp_matmul.c -lm
 * Run   : ./omp_matmul -n 4000 -t 8 [-s static|dynamic|guided] [-c chunk]
 *                      [-k blocked|rows|dot] [--dump file] [--noverify]
 *         (OMP_NUM_THREADS is overridden by -t when given)
 */
#include "common.h"
#include <omp.h>

static void matmul_omp_blocked(const real *A, const real *B, real *C, int N)
{
    const int ti_n = tiles_i(N), tj_n = tiles_j(N);
    /* collapse(2): the ti_n * tj_n independent tiles form ONE iteration
     * space that the schedule distributes among the threads.            */
    #pragma omp parallel for collapse(2) schedule(runtime) default(none) shared(A, B, C, N, ti_n, tj_n)
    for (int ti = 0; ti < ti_n; ti++)
        for (int tj = 0; tj < tj_n; tj++)
            matmul_tile_id(A, B, C, ti, tj, N, N);
}

static void matmul_omp_rows(const real *A, const real *B, real *C, int N)
{
    /* i is private automatically (loop variable of an omp for);
     * A, B, C, N are shared - threads only READ A and B and each thread
     * WRITES a disjoint set of rows of C.                                */
    #pragma omp parallel for schedule(runtime) default(none) shared(A, B, C, N)
    for (int i = 0; i < N; i++)
        matmul_rows_ikj(A, B, C, i, i + 1, N);
}

static void matmul_omp_dot(const real *A, const real *B, real *C, int N)
{
    real *BT = (real *)xmalloc((size_t)N * N * sizeof(real));

    /* parallel transpose so that B is read with unit stride */
    #pragma omp parallel for schedule(static) default(none) shared(B, BT, N)
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            BT[IDX(j, i, N)] = B[IDX(i, j, N)];

    #pragma omp parallel for collapse(2) schedule(runtime) default(none) shared(A, BT, C, N)
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            const real *a = &A[IDX(i, 0, N)];
            const real *b = &BT[IDX(j, 0, N)];
            real sum = 0;
            /* SIMD reduction: partial sums in vector lanes, combined at end */
            #pragma omp simd reduction(+:sum)
            for (int k = 0; k < N; k++)
                sum += a[k] * b[k];
            C[IDX(i, j, N)] = sum;
        }
    free(BT);
}

int main(int argc, char *argv[])
{
    int N = 2000, threads = omp_get_max_threads(), chunk = 0, verify = 1;
    const char *sched = "static", *kernel = "blocked", *dump = NULL;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-n") && a + 1 < argc)        N = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-t") && a + 1 < argc)   threads = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-s") && a + 1 < argc)   sched = argv[++a];
        else if (!strcmp(argv[a], "-c") && a + 1 < argc)   chunk = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-k") && a + 1 < argc)   kernel = argv[++a];
        else if (!strcmp(argv[a], "--dump") && a + 1 < argc) dump = argv[++a];
        else if (!strcmp(argv[a], "--noverify"))           verify = 0;
        else { fprintf(stderr, "usage: %s -n N -t T [-s static|dynamic|guided] [-c chunk] [-k blocked|rows|dot] [--dump f] [--noverify]\n", argv[0]); return 1; }
    }

    omp_sched_t kind = omp_sched_static;
    if (!strcmp(sched, "dynamic"))     kind = omp_sched_dynamic;
    else if (!strcmp(sched, "guided")) kind = omp_sched_guided;
    else if (strcmp(sched, "static"))  { fprintf(stderr, "unknown schedule %s\n", sched); return 1; }
    omp_set_schedule(kind, chunk);       /* chunk <= 0 -> implementation default */
    omp_set_num_threads(threads);

    size_t bytes = (size_t)N * N * sizeof(real);
    real *A = (real *)xmalloc(bytes), *B = (real *)xmalloc(bytes), *C = (real *)xmalloc(bytes);

    /* Parallel initialisation ("first touch": on multi-socket machines the
     * pages are placed in the memory of the socket that touches them).   */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        fill_matrix_rows(&A[IDX(i, 0, N)], 0, i, 1, N);
        fill_matrix_rows(&B[IDX(i, 0, N)], 1, i, 1, N);
    }

    char variant[64];
    snprintf(variant, sizeof variant, "%s-%s-%d", kernel, sched, chunk);
    result_t r;
    result_init(&r, "omp", variant, N);
    r.threads = threads;

    double t0 = omp_get_wtime();
    if (!strcmp(kernel, "dot"))       matmul_omp_dot(A, B, C, N);
    else if (!strcmp(kernel, "rows")) matmul_omp_rows(A, B, C, N);
    else                              matmul_omp_blocked(A, B, C, N);
    double t1 = omp_get_wtime();
    r.t_total = r.t_comp = t1 - t0;

    /* Thread-level reduction: Frobenius norm ||C||_F computed in parallel */
    double fro = 0.0;
    #pragma omp parallel for reduction(+:fro) schedule(static)
    for (long t = 0; t < (long)N * N; t++)
        fro += (double)C[t] * (double)C[t];
    printf(" ||C||_F (omp reduction) = %.10e   threads used = %d\n", sqrt(fro), threads);

    r.checksum = checksum_matrix(C, N);
    r.pass = verify ? verify_result(C, N, &r.max_rel_err) : 1;
    result_print(&r);
    if (dump) dump_sample_rows(dump, !strcmp(kernel, "dot") ? "omp_dot" : (!strcmp(kernel, "rows") ? "omp_rows" : "omp"), C, N);

    free(A); free(B); free(C);
    return r.pass ? 0 : 2;
}
