/*
 * mpi_matmul.c  --  3. MPI version (distributed memory)
 * ----------------------------------------------------------------------------
 * Domain decomposition (row blocks, extending the Lecture 2 example): rank r
 * owns a block of n/p consecutive rows of A and C (the first n % p ranks get
 * one extra row) and needs ALL of B.
 *
 *   1. distribution : rows of A to each rank, B to every rank
 *   2. computation  : each rank computes its rows of C (no communication)
 *   3. gathering    : the rows of C go back to rank 0
 *
 * Modes:
 *   p2p   point-to-point: rank 0 loops over the ranks with MPI_Send / MPI_Recv
 *   coll  collectives: MPI_Bcast, MPI_Scatterv, MPI_Gatherv (tree-based)
 *
 * Communication overhead: MPI_Barrier + MPI_Wtime time each phase, and the
 * program prints T_comm / T_comp. MPI_Reduce gives the slowest and fastest
 * compute time (load imbalance).
 * Strong scaling: same n, more processes. Weak scaling: n grows with p.
 *
 * Build: mpicc -O3 -march=native -o mpi_matmul mpi_matmul.c -lm
 * Run  : mpirun -np 4 ./mpi_matmul 2000 p2p             (n, mode)
 *        mpirun -np 4 ./mpi_matmul 2000 coll
 *        mpirun -np 4 ./mpi_matmul 2000 coll mpi.bin    (..., file for compare_accuracy)
 */
#include <mpi.h>
#include "common.h"

#ifdef USE_FLOAT
#define MPI_REAL_TYPE MPI_FLOAT
#else
#define MPI_REAL_TYPE MPI_DOUBLE
#endif

int main(int argc, char *argv[])
{
    int myrank, p;
    MPI_Status status;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int n        = (argc > 1) ? atoi(argv[1]) : 2000;            /* matrix size          */
    int use_coll = (argc > 2) && strcmp(argv[2], "coll") == 0;   /* p2p or coll          */
    char *file   = (argc > 3) ? argv[3] : NULL;                  /* optional sample file */
    int tag = 0;

    /* ---- domain decomposition: rows and offsets of every rank ---- */
    int *cnt = malloc(p * sizeof(int));     /* numbers sent to each rank (rows * n) */
    int *disp = malloc(p * sizeof(int));     /* where each block starts in A and C   */
    for (int r = 0, row = 0; r < p; r++) {
        int rows_r = n / p + (r < n % p ? 1 : 0);   /* first n % p ranks get one extra row */
        cnt[r]  = rows_r * n;
        disp[r] = row * n;
        row += rows_r;
    }
    int rows = cnt[myrank] / n;                 /* my number of rows */

    /* rank 0 holds the full matrices; the others hold their rows of A and C */
    real *A = new_matrix(myrank == 0 ? n : rows, n);
    real *C = new_matrix(myrank == 0 ? n : rows, n);
    real *B = new_matrix(n, n);            /* everyone needs all of B */
    if (myrank == 0) {
        fill_matrix(A, 0, 0, n, n);
        fill_matrix(B, 1, 0, n, n);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    /* ================= 1. distribution of A and B ================= */
    if (use_coll) {
        MPI_Bcast(B, n * n, MPI_REAL_TYPE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(A, cnt, disp, MPI_REAL_TYPE,
                     myrank == 0 ? MPI_IN_PLACE : A, cnt[myrank], MPI_REAL_TYPE,
                     0, MPI_COMM_WORLD);
    } else if (myrank != 0) {
        MPI_Recv(A, rows * n, MPI_REAL_TYPE, 0, tag, MPI_COMM_WORLD, &status);
        MPI_Recv(B, n * n, MPI_REAL_TYPE, 0, tag, MPI_COMM_WORLD, &status);
    } else {
        for (int i = 1; i < p; i++) {
            MPI_Send(&A[disp[i]], cnt[i], MPI_REAL_TYPE, i, tag, MPI_COMM_WORLD);
            MPI_Send(B, n * n, MPI_REAL_TYPE, i, tag, MPI_COMM_WORLD);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    /* ================= 2. computation of my rows of C ================= */
    double my_start = MPI_Wtime();
    matmul_rows_blocked(A, B, C, rows, n);
    double my_comp = MPI_Wtime() - my_start;
    MPI_Barrier(MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    /* ================= 3. gathering of C on rank 0 ================= */
    if (use_coll) {
        MPI_Gatherv(myrank == 0 ? MPI_IN_PLACE : C, cnt[myrank], MPI_REAL_TYPE,
                    C, cnt, disp, MPI_REAL_TYPE, 0, MPI_COMM_WORLD);
    } else if (myrank != 0) {
        MPI_Send(C, rows * n, MPI_REAL_TYPE, 0, tag, MPI_COMM_WORLD);
    } else {
        for (int i = 1; i < p; i++)
            MPI_Recv(&C[disp[i]], cnt[i], MPI_REAL_TYPE, i, tag, MPI_COMM_WORLD, &status);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double end = MPI_Wtime();

    /* EXTRA (not required by the project PDF): slowest and fastest compute time -> load imbalance */
    double comp_max, comp_min;
    MPI_Reduce(&my_comp, &comp_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_comp, &comp_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);

    if (myrank == 0) {
        double t_comm = (t1 - start) + (end - t2);    /* distribution + gathering */
        double t_comp = t2 - t1;                      /* computation              */
        printf("MPI         n = %d, processes = %d, mode = %s\n", n, p, use_coll ? "coll" : "p2p");
        printf("Time        = %.4f s  (%.2f GFLOP/s)\n", end - start, 2.0 * n * n * (double)n / (end - start) * 1e-9);
        printf("Comp / Comm = %.4f s / %.4f s  (comm/comp = %.4f)\n", t_comp, t_comm, t_comm / t_comp);
        /* EXTRA: load imbalance */
        printf("Compute max / min = %.4f / %.4f s  (load imbalance %.1f %%)\n",
               comp_max, comp_min, 100.0 * (comp_max - comp_min) / comp_max);
        printf("Result      = %s\n", check_result(C, n) ? "PASSED" : "FAILED");
        if (file) save_sample_rows(file, use_coll ? "mpi_coll" : "mpi_p2p", C, n);
    }

    free(A); free(B); free(C); free(cnt); free(disp);
    MPI_Finalize();
    return 0;
}
