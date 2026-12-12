/*
 * hybrid_mpi_omp.c  --  5a. Hybrid MPI + OpenMP
 * ----------------------------------------------------------------------------
 * MPI across nodes : row-block decomposition with collectives, as in mpi_matmul.c
 * OpenMP in a node : each MPI process runs a team of threads on its own rows
 * Total cores used = p processes x T threads.
 *
 * MPI_Init_thread(MPI_THREAD_FUNNELED): threads exist, but only the main
 * thread calls MPI (every MPI call is outside the parallel region).
 *
 * Build: mpicc -O3 -march=native -fopenmp -o hybrid_mpi_omp hybrid_mpi_omp.c -lm
 * Run  : mpirun -np 2 ./hybrid_mpi_omp 2000 4            (n, threads per process)
 *        mpirun -np 2 ./hybrid_mpi_omp 2000 4 hyomp.bin  (..., file for compare_accuracy)
 *        (add --bind-to none so the threads of one process can use several cores)
 */
#include <mpi.h>
#include <omp.h>
#include "common.h"

#ifdef USE_FLOAT
#define MPI_REAL_TYPE MPI_FLOAT
#else
#define MPI_REAL_TYPE MPI_DOUBLE
#endif

int main(int argc, char *argv[])
{
    int myrank, p, provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int n       = (argc > 1) ? atoi(argv[1]) : 2000;     /* matrix size          */
    int threads = (argc > 2) ? atoi(argv[2]) : 4;        /* threads per process  */
    char *file  = (argc > 3) ? argv[3] : NULL;           /* optional sample file */
    omp_set_num_threads(threads);

    /* ---- domain decomposition (same as the MPI version) ---- */
    int *cnt = malloc(p * sizeof(int));
    int *disp = malloc(p * sizeof(int));
    for (int r = 0, row = 0; r < p; r++) {
        int rows_r = n / p + (r < n % p ? 1 : 0);   /* first n % p ranks get one extra row */
        cnt[r]  = rows_r * n;
        disp[r] = row * n;
        row += rows_r;
    }
    int rows = cnt[myrank] / n;                 /* my number of rows */

    real *A = new_matrix(myrank == 0 ? n : rows, n);
    real *C = new_matrix(myrank == 0 ? n : rows, n);
    real *B = new_matrix(n, n);
    if (myrank == 0) {
        fill_matrix(A, 0, 0, n, n);
        fill_matrix(B, 1, 0, n, n);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    /* 1. distribution: B to everyone, rows of A to each process */
    MPI_Bcast(B, n * n, MPI_REAL_TYPE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(A, cnt, disp, MPI_REAL_TYPE,
                 myrank == 0 ? MPI_IN_PLACE : A, cnt[myrank], MPI_REAL_TYPE,
                 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    /* 2. computation: the OpenMP threads share the tiles of MY rows */
    int tiles_i = num_tiles(rows, TILE_I);
    int tiles_j = num_tiles(n, TILE_J);
    int ti, tj;
    #pragma omp parallel for collapse(2) schedule(static) shared(A, B, C, n, rows, tiles_i, tiles_j) private(ti, tj)
    for (ti = 0; ti < tiles_i; ti++)
        for (tj = 0; tj < tiles_j; tj++)
            multiply_tile_id(A, B, C, ti, tj, rows, n);
    MPI_Barrier(MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    /* 3. gathering: rows of C back to rank 0 */
    MPI_Gatherv(myrank == 0 ? MPI_IN_PLACE : C, cnt[myrank], MPI_REAL_TYPE,
                C, cnt, disp, MPI_REAL_TYPE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double end = MPI_Wtime();

    if (myrank == 0) {
        double t_comm = (t1 - start) + (end - t2);
        double t_comp = t2 - t1;
        printf("MPI+OpenMP  n = %d, %d processes x %d threads = %d cores\n", n, p, threads, p * threads);
        printf("Time        = %.4f s  (%.2f GFLOP/s)\n", end - start, 2.0 * n * n * (double)n / (end - start) * 1e-9);
        printf("Comp / Comm = %.4f s / %.4f s\n", t_comp, t_comm);
        printf("Result      = %s\n", check_result(C, n) ? "PASSED" : "FAILED");
        if (file) save_sample_rows(file, "hybrid_mpi_omp", C, n);
    }

    free(A); free(B); free(C); free(cnt); free(disp);
    MPI_Finalize();
    return 0;
}
