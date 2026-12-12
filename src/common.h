/*
 * common.h  --  Code shared by every version of the project
 * ----------------------------------------------------------------------------
 * EED474 High Performance Computing - Term Project
 * Hybrid MPI + OpenMP + CUDA large-scale matrix multiplication:  C = A x B
 *
 * A, B and C are n x n matrices stored row by row in 1-D arrays.
 * Everything that must be the SAME in all versions is here, so the versions
 * only differ in how they divide the work:
 *   - the number type (double, or float with -DUSE_FLOAT)
 *   - the input matrices (built from a hash, identical everywhere)
 *   - the tiled CPU multiply used by all CPU versions
 *   - the correctness check and the floating-point error
 *   - saving sample rows of C for the accuracy comparison (compare_accuracy.c)
 */
#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

/* "restrict" tells the compiler that two pointers never point to the same
 * memory, so it can vectorise the loops. nvcc (C++) spells it __restrict__. */
#ifdef __cplusplus
#define restrict __restrict__
#endif

/* Number type: double by default, float when compiled with -DUSE_FLOAT.
 * Used for the floating-point accuracy study (float vs double).          */
#ifdef USE_FLOAT
typedef float real;
#define UNIT_ROUNDOFF 5.9604644775390625e-08    /* u = 2^-24 */
#else
typedef double real;
#define UNIT_ROUNDOFF 1.1102230246251565e-16    /* u = 2^-53 */
#endif

/* Position of element (i, j) in a matrix with n columns: i*n + j */
#define IDX(i, j, n) ((size_t)(i) * (size_t)(n) + (size_t)(j))

/* ---------------------------------------------------------------------------
 * Input matrices
 * --------------------------------------------------------------------------- */

/* Small integer hash (splitmix64): turns a number into a random-looking number. */
static inline uint64_t hash64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Value of element (i, j) of matrix 'which' (0 = A, 1 = B), in [-1, 1).
 * Computed from (which, i, j) only, so any process, thread or GPU can build
 * any element by itself and every version multiplies the same matrices.   */
static inline double gen_value(int which, long i, long j)
{
    uint64_t key = 2026ULL * 0x100000001B3ULL ^ ((uint64_t)which << 62)
                 ^ ((uint64_t)i << 31) ^ (uint64_t)j;
    return ((double)(hash64(key) >> 11) * 0x1.0p-53) * 2.0 - 1.0;
}

/* Fill 'rows' rows of matrix 'which', starting at global row 'row0', into M. */
static inline void fill_matrix(real *M, int which, int row0, int rows, int n)
{
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < n; j++)
            M[IDX(i, j, n)] = (real)gen_value(which, row0 + i, j);
}

/* Allocate a matrix of rows x n numbers, aligned to 64 bytes (one cache
 * line) so the vector instructions of the multiply run at full speed. */
static inline real *new_matrix(long rows, long n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, (size_t)rows * n * sizeof(real) + 64) != 0) {
        printf("Out of memory\n");
        exit(1);
    }
    return (real *)p;
}

/* Wall-clock time in seconds (MPI programs use MPI_Wtime instead). */
static inline double get_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* ---------------------------------------------------------------------------
 * CPU multiply
 * --------------------------------------------------------------------------- */

/* EXTRA (not required by the project PDF): used only by the 'ikj' and 'rows' comparison runs (report Table 2).
 * Plain i-k-j loop without tiling, on 'rows' rows of C.
 * The inner loop walks along a row of B and of C (good for the cache), but
 * for large n every row of C reads the whole of B from main memory.        */
static void multiply_rows_ikj(const real *restrict A, const real *restrict B,
                              real *restrict C, int rows, int n)
{
    for (int i = 0; i < rows; i++) {
        real *restrict c_row = &C[IDX(i, 0, n)];          /* row i of C */
        for (int j = 0; j < n; j++)
            c_row[j] = 0;
        for (int k = 0; k < n; k++) {
            real a = A[IDX(i, k, n)];                     /* A[i][k]    */
            const real *restrict b_row = &B[IDX(k, 0, n)];   /* row k of B */
            for (int j = 0; j < n; j++)
                c_row[j] += a * b_row[j];
        }
    }
}

/* Tiled (cache-blocked) i-k-j multiply, used by EVERY CPU version.
 * C is cut into tiles of 64 rows x 512 columns. For one tile, k is walked in
 * pieces of 128, so a 128 x 512 piece of B (512 KB) stays in the L2 cache and
 * is reused by the 64 rows of the tile.
 * Each C[i][j] is still summed in the order k = 0, 1, ..., n-1, so all CPU
 * versions give bit-for-bit identical results for any number of threads or
 * processes.                                                                */
#define TILE_I 64
#define TILE_K 128
#define TILE_J 512

/* One tile: rows [i0, i1) and columns [j0, j1) of C. */
static __attribute__((noinline))
void multiply_tile(const real *restrict A, const real *restrict B, real *restrict C,
                   int i0, int i1, int j0, int j1, int n)
{
    for (int i = i0; i < i1; i++)                  /* start the tile at 0 */
        for (int j = j0; j < j1; j++)
            C[IDX(i, j, n)] = 0;

    for (int kk = 0; kk < n; kk += TILE_K) {       /* k in pieces of 128 */
        int k_end = (kk + TILE_K < n) ? kk + TILE_K : n;
        for (int i = i0; i < i1; i++) {
            real *restrict c_row = &C[IDX(i, 0, n)];             /* row i of C */
            for (int k = kk; k < k_end; k++) {
                real a = A[IDX(i, k, n)];                        /* A[i][k]    */
                const real *restrict b_row = &B[IDX(k, 0, n)];   /* row k of B */
                for (int j = j0; j < j1; j++)
                    c_row[j] += a * b_row[j];    /* C[i][j] += A[i][k] * B[k][j] */
            }
        }
    }
}

/* Number of tiles needed to cover 'size' elements (rounded up). */
static inline int num_tiles(int size, int tile) { return (size + tile - 1) / tile; }

/* Run tile number (ti, tj) of a block of C that has 'rows' rows. */
static inline void multiply_tile_id(const real *A, const real *B, real *C,
                                    int ti, int tj, int rows, int n)
{
    int i0 = ti * TILE_I, i1 = (i0 + TILE_I < rows) ? i0 + TILE_I : rows;
    int j0 = tj * TILE_J, j1 = (j0 + TILE_J < n)    ? j0 + TILE_J : n;
    multiply_tile(A, B, C, i0, i1, j0, j1, n);
}

/* All tiles of a block of 'rows' rows, one after another (sequential and MPI). */
static inline void matmul_rows_blocked(const real *A, const real *B, real *C, int rows, int n)
{
    for (int ti = 0; ti < num_tiles(rows, TILE_I); ti++)
        for (int tj = 0; tj < num_tiles(n, TILE_J); tj++)
            multiply_tile_id(A, B, C, ti, tj, rows, n);
}

/* ---------------------------------------------------------------------------
 * Correctness check and floating-point error
 * ---------------------------------------------------------------------------
 * Recomputes 48 entries of C (the 4 corners + 44 random ones) in 80-bit long
 * double and checks the standard rounding-error bound of a dot product:
 *     |C_ij - exact_ij| <= (n + 2) * u * sum_k |a_ik * b_kj|
 * Prints the largest relative error. Returns 1 = PASSED, 0 = FAILED.        */
static int check_result(const real *C, int n)
{
    uint64_t state = 12345;
    double max_err = 0;
    int ok = 1;
    for (int t = 0; t < 48; t++) {
        long i, j;
        if      (t == 0) { i = 0;     j = 0;     }
        else if (t == 1) { i = n - 1; j = n - 1; }
        else if (t == 2) { i = 0;     j = n - 1; }
        else if (t == 3) { i = n - 1; j = 0;     }
        else { state = hash64(state); i = state % n; state = hash64(state); j = state % n; }

        long double exact = 0, abs_sum = 0;
        for (long k = 0; k < n; k++) {
            long double p = (long double)(real)gen_value(0, i, k) * (real)gen_value(1, k, j);
            exact += p;
            abs_sum += fabsl(p);
        }
        double err = (double)(fabsl(C[IDX(i, j, n)] - exact) / abs_sum);
        if (err > max_err) max_err = err;
        if (err > (n + 2) * UNIT_ROUNDOFF) ok = 0;
    }
    printf("Precision   = %s, max relative error = %.3e\n",
           sizeof(real) == 4 ? "float" : "double", max_err);
    return ok;
}

/* ---------------------------------------------------------------------------
 * Sample rows of C for the accuracy comparison
 * ---------------------------------------------------------------------------
 * Writes 64 evenly spaced rows of C (as double) to a file. compare_accuracy.c
 * reads these files and compares every version with an 80-bit reference.
 * File: int n, int sizeof(real), char name[32], then 64 x n doubles.        */
#define SAMPLE_ROWS 64

static inline int sample_row(int s, int n) { return (int)(((long)s * (n - 1)) / (SAMPLE_ROWS - 1)); }

static void save_sample_rows(const char *file, const char *name, const real *C, int n)
{
    FILE *f = fopen(file, "wb");
    if (!f) { perror(file); return; }
    int header[2] = { n, (int)sizeof(real) };
    char label[32] = {0};
    snprintf(label, sizeof label, "%s", name);
    fwrite(header, sizeof(int), 2, f);
    fwrite(label, 1, sizeof label, f);
    double *row = (double *)malloc((size_t)n * sizeof(double));
    for (int s = 0; s < SAMPLE_ROWS; s++) {
        int i = sample_row(s, n);
        for (int j = 0; j < n; j++) row[j] = (double)C[IDX(i, j, n)];
        fwrite(row, sizeof(double), (size_t)n, f);
    }
    free(row);
    fclose(f);
}

#endif /* COMMON_H */
