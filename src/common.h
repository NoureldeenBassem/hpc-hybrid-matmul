/*
 * common.h  --  Shared definitions for every matrix-multiplication version
 * ---------------------------------------------------------------------------
 * EED474 High Performance Computing - Term Project
 * Hybrid MPI + OpenMP + CUDA implementation of large-scale matrix multiply
 *
 *   C = A x B        (A, B, C are N x N, stored row-major in 1-D arrays)
 *
 * Everything that must be IDENTICAL across the sequential, OpenMP, MPI,
 * CUDA and hybrid programs lives here, so that the only thing that changes
 * between versions is the parallelisation strategy:
 *
 *   - the floating-point type  (real = double by default, float with
 *     -DUSE_FLOAT) -> used for the floating-point accuracy study
 *   - the deterministic matrix generator (every version multiplies exactly
 *     the same matrices, no file I/O needed)
 *   - the sequential CPU kernel (i-k-j loop order) reused by every CPU code
 *   - correctness verification against a long-double reference
 *   - result dumping (sampled rows) for the accuracy-comparison tool
 *   - one machine-readable "CSV," output line used by the scripts
 *
 * The file is header-only (static functions) so each program can be built
 * from a single source file, exactly like the lecture examples
 * (e.g. "mpicc -O -o mpi_hello mpi_hello.c").
 */
#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

/* "restrict" is C99; when this header is compiled as C++ (by nvcc) use the
 * GNU spelling instead.                                                  */
#ifdef __cplusplus
#define restrict __restrict__
#endif

/* ------------------------------------------------------------------ */
/* Precision selection                                                 */
/* ------------------------------------------------------------------ */
#ifdef USE_FLOAT
typedef float real;
#define REAL_NAME   "float"
#define REAL_EPS    5.9604644775390625e-08   /* unit roundoff u = 2^-24 */
#else
typedef double real;
#define REAL_NAME   "double"
#define REAL_EPS    1.1102230246251565e-16   /* unit roundoff u = 2^-53 */
#endif

#define DEFAULT_SEED      2026ULL
#define NUM_SAMPLE_ROWS   64      /* rows written by --dump                 */
#define NUM_CHECK_ENTRIES 48      /* random entries checked by verify()     */

/* Index helper for row-major storage: element (i,j) of an n-column matrix */
#define IDX(i, j, n) ((size_t)(i) * (size_t)(n) + (size_t)(j))

/* ------------------------------------------------------------------ */
/* Deterministic matrix generator                                      */
/* ------------------------------------------------------------------ */
/* splitmix64: a tiny, high-quality integer hash.  Hashing (matrix, i, j)
 * means any process / thread / GPU can generate any element on its own
 * and every version sees bit-identical input matrices.                */
static inline uint64_t splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Element (i,j) of matrix 'which' (0 = A, 1 = B) as a double in [-1, 1). */
static inline double gen_value(int which, long i, long j)
{
    uint64_t key = DEFAULT_SEED * 0x100000001B3ULL
                 ^ ((uint64_t)which << 62)
                 ^ ((uint64_t)i << 31)
                 ^ (uint64_t)j;
    uint64_t h = splitmix64(key);
    /* top 53 bits -> [0,1) -> [-1,1) */
    return ((double)(h >> 11) * 0x1.0p-53) * 2.0 - 1.0;
}

/* Fill rows [row0, row0+rows) of an N x N matrix 'which' into buf. */
static inline void fill_matrix_rows(real *buf, int which, int row0, int rows, int N)
{
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < N; j++)
            buf[IDX(i, j, N)] = (real)gen_value(which, row0 + i, j);
}

/* ------------------------------------------------------------------ */
/* Memory helpers                                                      */
/* ------------------------------------------------------------------ */
static inline void *xmalloc(size_t bytes)
{
    void *p = NULL;
    /* 64-byte alignment = one cache line, good for SIMD loads */
    if (posix_memalign(&p, 64, bytes ? bytes : 64) != 0) {
        fprintf(stderr, "ERROR: cannot allocate %.1f MB\n", bytes / 1048576.0);
        exit(EXIT_FAILURE);
    }
    return p;
}

/* ------------------------------------------------------------------ */
/* Wall-clock timer (used by the non-MPI programs; MPI uses MPI_Wtime) */
/* ------------------------------------------------------------------ */
static inline double wall_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ------------------------------------------------------------------ */
/* The CPU kernels                                                     */
/* ------------------------------------------------------------------ */
/* Plain i-k-j loop order on rows [i_begin, i_end) of C = A_block x B
 * (A_block / C_block hold those rows, B is the full N x N matrix).
 * The innermost loop walks along a row of B and a row of C with unit
 * stride, so it is auto-vectorised by the compiler.  For large N, however,
 * every row of C streams the WHOLE matrix B (N^2 elements) from DRAM, so
 * the kernel is memory-bandwidth bound.  Kept as the "ikj" variant.     */
static inline void matmul_rows_ikj(const real *restrict A_block,
                                   const real *restrict B,
                                   real *restrict C_block,
                                   int i_begin, int i_end, int N)
{
    for (int i = i_begin; i < i_end; i++) {
        real *restrict c_row = &C_block[IDX(i, 0, N)];
        for (int j = 0; j < N; j++) c_row[j] = (real)0;
        for (int k = 0; k < N; k++) {
            const real a_ik = A_block[IDX(i, k, N)];
            const real *restrict b_row = &B[IDX(k, 0, N)];
            for (int j = 0; j < N; j++)
                c_row[j] += a_ik * b_row[j];
        }
    }
}

/* Cache-blocked (tiled) i-k-j kernel used by EVERY CPU version.
 *
 * C is divided into tiles of BLK_I rows x BLK_J columns.  For one tile, the
 * k dimension is walked in panels of BLK_K: the BLK_K x BLK_J panel of B
 * (128 x 512 doubles = 512 KB) stays in the L2 cache and is reused by all
 * BLK_I rows of the tile, and each C row segment (512 doubles = 4 KB)
 * stays in L1.  DRAM traffic for B drops by a factor of BLK_I.
 *
 * Summation order: the kk panels are visited in increasing order and k
 * increases inside a panel, so every C[i][j] is still accumulated in the
 * natural order k = 0,1,...,N-1 - exactly as in matmul_rows_ikj.  All CPU
 * versions (sequential, OpenMP, MPI, hybrid) therefore produce
 * bit-identical results, whatever the number of threads / processes.    */
#define BLK_I 64
#define BLK_K 128
#define BLK_J 512

/* One tile: rows [i0,i1) x columns [j0,j1) of C_block. */
/* noinline: one compiled copy of the kernel is shared by every CPU version
 * (identical code generation), and its arguments are plain values, so the
 * compiler can keep N and the pointers in registers even when it is called
 * from inside an OpenMP parallel region.                               */
static __attribute__((noinline)) void matmul_tile(const real *restrict A_block,
                               const real *restrict B,
                               real *restrict C_block,
                               int i0, int i1, int j0, int j1, int N)
{
    for (int i = i0; i < i1; i++)
        for (int j = j0; j < j1; j++) C_block[IDX(i, j, N)] = (real)0;
    for (int kk = 0; kk < N; kk += BLK_K) {
        const int k1 = kk + BLK_K < N ? kk + BLK_K : N;
        for (int i = i0; i < i1; i++) {
            real *restrict c_row = &C_block[IDX(i, 0, N)];
            for (int k = kk; k < k1; k++) {
                const real a_ik = A_block[IDX(i, k, N)];     /* in a register */
                const real *restrict b_row = &B[IDX(k, 0, N)];
                for (int j = j0; j < j1; j++)                /* vectorised    */
                    c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

/* Number of tiles along the rows / columns of an m x N block of C. */
static inline int tiles_i(int m) { return (m + BLK_I - 1) / BLK_I; }
static inline int tiles_j(int N) { return (N + BLK_J - 1) / BLK_J; }

/* Tile t = (ti, tj) of an m-row block of C. */
static inline void matmul_tile_id(const real *A_block, const real *B, real *C_block,
                                  int ti, int tj, int m, int N)
{
    int i0 = ti * BLK_I, i1 = i0 + BLK_I < m ? i0 + BLK_I : m;
    int j0 = tj * BLK_J, j1 = j0 + BLK_J < N ? j0 + BLK_J : N;
    matmul_tile(A_block, B, C_block, i0, i1, j0, j1, N);
}

/* Sequential driver: all tiles of an m-row block (used by seq and MPI). */
static inline void matmul_rows_blocked(const real *A_block, const real *B,
                                       real *C_block, int m, int N)
{
    for (int ti = 0; ti < tiles_i(m); ti++)
        for (int tj = 0; tj < tiles_j(N); tj++)
            matmul_tile_id(A_block, B, C_block, ti, tj, m, N);
}

/* ------------------------------------------------------------------ */
/* Correctness verification                                            */
/* ------------------------------------------------------------------ */
/* Recomputes NUM_CHECK_ENTRIES pseudo-random entries of C in 80-bit long
 * double straight from the generator and checks them against the
 * standard forward-error bound of a dot product of length N:
 *
 *     |C_ij - exact_ij|  <=  gamma * sum_k |a_ik| |b_kj|,
 *     gamma = (N + 2) * u     (u = unit roundoff of 'real')
 *
 * The "+2" covers the rounding of the inputs to float in the float build.
 * Any indexing / communication bug produces an error of the same order
 * as the entries themselves and is therefore always detected.
 *
 * C must be the full N x N result (in the MPI programs: on the root).
 * Returns 1 if all entries pass; *max_rel receives max |err| / sum|a||b|. */
static inline int verify_result(const real *C, int N, double *max_rel)
{
    uint64_t state = 0xC0FFEEULL;
    double worst = 0.0;
    int ok = 1;
    const double gamma = (N + 2) * REAL_EPS;
    for (int t = 0; t < NUM_CHECK_ENTRIES; t++) {
        long i, j;
        if (t == 0)      { i = 0;     j = 0;     }   /* corners always */
        else if (t == 1) { i = N - 1; j = N - 1; }
        else if (t == 2) { i = 0;     j = N - 1; }
        else if (t == 3) { i = N - 1; j = 0;     }
        else {
            state = splitmix64(state); i = (long)(state % (uint64_t)N);
            state = splitmix64(state); j = (long)(state % (uint64_t)N);
        }
        long double exact = 0.0L, absum = 0.0L;
        for (long k = 0; k < N; k++) {
            long double a = (long double)(real)gen_value(0, i, k);
            long double b = (long double)(real)gen_value(1, k, j);
            exact += a * b;
            absum += fabsl(a * b);
        }
        double err = fabs((double)((long double)C[IDX(i, j, N)] - exact));
        double rel = err / (double)absum;
        if (rel > worst) worst = rel;
        if (err > gamma * (double)absum) ok = 0;
    }
    *max_rel = worst;
    return ok;
}

/* Sum of all entries of C in long double - a cheap global fingerprint. */
static inline long double checksum_matrix(const real *C, int N)
{
    long double s = 0.0L;
    for (size_t t = 0; t < (size_t)N * N; t++) s += C[t];
    return s;
}

/* ------------------------------------------------------------------ */
/* Dump of sampled rows (input of tools/compare_accuracy.c)            */
/* ------------------------------------------------------------------ */
static inline int sample_row(int k, int N)
{
    return (int)(((long)k * (N - 1)) / (NUM_SAMPLE_ROWS - 1));
}

/* File layout: int32 N, int32 sizeof(real), char tag[32],
 *              then NUM_SAMPLE_ROWS x N doubles.                        */
static inline void dump_sample_rows(const char *path, const char *tag,
                             const real *C, int N)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return; }
    int hdr[2] = { N, (int)sizeof(real) };
    char name[32] = {0};
    snprintf(name, sizeof(name), "%s", tag);
    fwrite(hdr, sizeof(int), 2, f);
    fwrite(name, 1, sizeof(name), f);
    double *row = (double *)malloc((size_t)N * sizeof(double));
    for (int k = 0; k < NUM_SAMPLE_ROWS; k++) {
        int i = sample_row(k, N);
        for (int j = 0; j < N; j++) row[j] = (double)C[IDX(i, j, N)];
        fwrite(row, sizeof(double), (size_t)N, f);
    }
    free(row);
    fclose(f);
}

/* ------------------------------------------------------------------ */
/* Uniform result reporting                                            */
/* ------------------------------------------------------------------ */
typedef struct {
    const char *version;   /* seq, omp, mpi, cuda, hybrid_omp, ...        */
    const char *variant;   /* kernel / schedule / comm-mode description   */
    int    N;
    int    procs;          /* MPI processes (1 if none)                    */
    int    threads;        /* OpenMP threads per process (1 if none)       */
    int    block;          /* CUDA block edge (0 if none)                  */
    double t_total;        /* end-to-end wall time of the multiplication   */
    double t_comp;         /* pure computation time                        */
    double t_comm;         /* MPI communication time                       */
    double t_h2d, t_kernel, t_d2h;   /* CUDA breakdown                     */
    long double checksum;
    double max_rel_err;
    int    pass;
} result_t;

static inline void result_init(result_t *r, const char *version, const char *variant, int N)
{
    memset(r, 0, sizeof(*r));
    r->version = version; r->variant = variant; r->N = N;
    r->procs = 1; r->threads = 1;
}

/* Prints a readable summary and ONE line beginning with "CSV," that the
 * experiment scripts collect into results/<name>.csv                        */
static inline void result_print(const result_t *r)
{
    double flops  = 2.0 * (double)r->N * (double)r->N * (double)r->N;
    double tref   = r->t_comp > 0 ? r->t_comp : r->t_total;
    double gflops = r->t_total > 0 ? flops / r->t_total * 1e-9 : 0.0;
    printf("----------------------------------------------------------\n");
    printf(" version   : %s (%s)  precision=%s\n", r->version, r->variant, REAL_NAME);
    printf(" N=%d  procs=%d  threads=%d  block=%d\n", r->N, r->procs, r->threads, r->block);
    printf(" total time      : %10.4f s   (%.2f GFLOP/s)\n", r->t_total, gflops);
    if (r->t_comp   > 0) printf(" compute time    : %10.4f s\n", r->t_comp);
    if (r->t_comm   > 0) printf(" comm time       : %10.4f s   (comm/comp = %.4f)\n",
                                r->t_comm, r->t_comm / tref);
    if (r->t_kernel > 0) printf(" H2D/kernel/D2H  : %8.4f / %8.4f / %8.4f s\n",
                                r->t_h2d, r->t_kernel, r->t_d2h);
    printf(" checksum        : %.15Le\n", r->checksum);
    printf(" verification    : %s (max rel. error %.3e)\n",
           r->pass ? "PASSED" : "FAILED", r->max_rel_err);
    printf("CSV,%s,%s,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.15Le,%.4e,%d\n",
           r->version, r->variant, REAL_NAME, r->N, r->procs, r->threads, r->block,
           r->t_total, r->t_comp, r->t_comm, r->t_h2d, r->t_kernel, r->t_d2h,
           gflops, r->checksum, r->max_rel_err, r->pass);
    fflush(stdout);
}

#define CSV_HEADER "tag,version,variant,precision,N,procs,threads,block,t_total,t_comp,t_comm,t_h2d,t_kernel,t_d2h,gflops,checksum,max_rel_err,pass"

#endif /* COMMON_H */
