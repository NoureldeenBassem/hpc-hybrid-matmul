/*
 * mpi_matmul.c  --  3. MPI distributed-memory version
 * ---------------------------------------------------------------------------
 * Domain decomposition : 1-D row-block distribution (Lecture 2, "MPI Matrix
 *                        Multiplication": from = myrank*n/p, to = ...).
 *                        Rank r owns rows [off[r], off[r]+rows[r]) of A and C
 *                        and needs ALL of B.  N need not be divisible by p:
 *                        the first N % p ranks get one extra row.
 *
 *   rank 0 (root)          ranks 1..p-1
 *   generate A, B
 *   --- distribution -----------------------------------------------------
 *   A block r  -> rank r   (p2p: MPI_Send / MPI_Recv   coll: MPI_Scatterv)
 *   B          -> all      (p2p: MPI_Send / MPI_Recv   coll: MPI_Bcast)
 *   --- computation (no communication) -----------------------------------
 *   C_r = A_r x B          (same cache-blocked kernel as the sequential code)
 *   --- result gathering -------------------------------------------------
 *   C block r  -> rank 0   (p2p: MPI_Send / MPI_Recv   coll: MPI_Gatherv)
 *   --- statistics --------------------------------------------------------
 *   MPI_Reduce(MAX / MIN) of the compute times  -> load imbalance
 *
 * -m p2p  : point-to-point only, exactly the pattern of the lecture slides
 *           (root loops over the workers with MPI_Send).
 * -m coll : collective operations (MPI_Bcast, MPI_Scatterv, MPI_Gatherv,
 *           MPI_Reduce), tree-based inside the MPI library.
 *
 * Communication overhead analysis: MPI_Barrier separates the three phases
 * and MPI_Wtime (Lecture 2) times each of them, so
 *       t_comm = t_distribution + t_gather ,   t_comp = max_r t_comp(r)
 * and the program prints the comm/comp ratio and the bytes moved.
 *
 * Build : mpicc -O3 -march=native -o mpi_matmul mpi_matmul.c -lm
 * Run   : mpirun -np 4 ./mpi_matmul -n 4000 [-m p2p|coll] [--dump f] [--noverify]
 */
#include <mpi.h>
#include "common.h"

#ifdef USE_FLOAT
#define MPI_REAL_T MPI_FLOAT
#else
#define MPI_REAL_T MPI_DOUBLE
#endif

#define TAG_A 1
#define TAG_B 2
#define TAG_C 3

int main(int argc, char *argv[])
{
    int my_rank, comm_sz;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);

    /* ---- command line (every rank parses argv; only rank 0 prints) ---- */
    int N = 2000, verify = 1, use_coll = 1;
    const char *dump = NULL;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-n") && a + 1 < argc)        N = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-m") && a + 1 < argc)   use_coll = strcmp(argv[++a], "p2p") != 0;
        else if (!strcmp(argv[a], "--dump") && a + 1 < argc) dump = argv[++a];
        else if (!strcmp(argv[a], "--noverify"))           verify = 0;
        else {
            if (my_rank == 0) fprintf(stderr, "usage: mpirun -np P %s -n N [-m p2p|coll] [--dump f] [--noverify]\n", argv[0]);
            MPI_Finalize(); return 1;
        }
    }

    /* ---- domain decomposition: rows and offsets of every rank ---- */
    int *rows = (int *)malloc(comm_sz * sizeof(int));
    int *off  = (int *)malloc(comm_sz * sizeof(int));
    int *cnt  = (int *)malloc(comm_sz * sizeof(int));   /* element counts */
    int *disp = (int *)malloc(comm_sz * sizeof(int));   /* element offsets */
    for (int r = 0, o = 0; r < comm_sz; r++) {
        rows[r] = N / comm_sz + (r < N % comm_sz ? 1 : 0);
        off[r]  = o;  o += rows[r];
        cnt[r]  = rows[r] * N;
        disp[r] = off[r] * N;
    }
    const int my_rows = rows[my_rank];

    /* ---- allocation ----
     * root: full A, B, C (its own block is the first block of A and C)
     * others: their A block, a full copy of B, their C block            */
    size_t full  = (size_t)N * N * sizeof(real);
    size_t block = (size_t)my_rows * N * sizeof(real);
    real *A, *B, *C;
    B = (real *)xmalloc(full);
    if (my_rank == 0) {
        A = (real *)xmalloc(full);
        C = (real *)xmalloc(full);
        fill_matrix_rows(A, 0, 0, N, N);
        fill_matrix_rows(B, 1, 0, N, N);
    } else {
        A = (real *)xmalloc(block);
        C = (real *)xmalloc(block);
    }

    /* ================= 1. distribution of A and B ================= */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();
    if (use_coll) {
        MPI_Bcast(B, N * N, MPI_REAL_T, 0, MPI_COMM_WORLD);
        MPI_Scatterv(A, cnt, disp, MPI_REAL_T,
                     my_rank == 0 ? MPI_IN_PLACE : (void *)A, cnt[my_rank], MPI_REAL_T,
                     0, MPI_COMM_WORLD);
    } else if (my_rank == 0) {
        for (int dest = 1; dest < comm_sz; dest++) {
            MPI_Send(&A[(size_t)disp[dest]], cnt[dest], MPI_REAL_T, dest, TAG_A, MPI_COMM_WORLD);
            MPI_Send(B, N * N, MPI_REAL_T, dest, TAG_B, MPI_COMM_WORLD);
        }
    } else {
        MPI_Recv(A, cnt[my_rank], MPI_REAL_T, 0, TAG_A, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(B, N * N, MPI_REAL_T, 0, TAG_B, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t_dist_end = MPI_Wtime();

    /* ================= 2. local computation ================= */
    double tc0 = MPI_Wtime();
    matmul_rows_blocked(A, B, C, my_rows, N);
    double my_comp = MPI_Wtime() - tc0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t_comp_end = MPI_Wtime();

    /* ================= 3. gathering of C ================= */
    if (use_coll) {
        MPI_Gatherv(my_rank == 0 ? MPI_IN_PLACE : (void *)C, cnt[my_rank], MPI_REAL_T,
                    C, cnt, disp, MPI_REAL_T, 0, MPI_COMM_WORLD);
    } else if (my_rank == 0) {
        for (int src = 1; src < comm_sz; src++)
            MPI_Recv(&C[(size_t)disp[src]], cnt[src], MPI_REAL_T, src, TAG_C,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else {
        MPI_Send(C, cnt[my_rank], MPI_REAL_T, 0, TAG_C, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    /* ---- statistics with collective reductions ---- */
    double comp_max, comp_min;
    MPI_Reduce(&my_comp, &comp_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_comp, &comp_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);

    if (my_rank == 0) {
        double t_dist   = t_dist_end - t_start;
        double t_gather = t_end - t_comp_end;
        /* bytes that actually cross process boundaries */
        double moved = ((double)(comm_sz - 1) * N * N          /* B copies  */
                      + 2.0 * (double)(N - rows[0]) * N)        /* A and C   */
                      * sizeof(real);
        printf(" decomposition   : %d ranks, rows/rank = %d..%d\n",
               comm_sz, rows[comm_sz - 1], rows[0]);
        printf(" distribution    : %.4f s   gather: %.4f s   data moved: %.1f MB\n",
               t_dist, t_gather, moved / 1048576.0);
        printf(" compute max/min : %.4f / %.4f s   (load imbalance %.2f %%)\n",
               comp_max, comp_min, comp_max > 0 ? 100.0 * (comp_max - comp_min) / comp_max : 0.0);

        result_t r;
        result_init(&r, "mpi", use_coll ? "coll" : "p2p", N);
        r.procs   = comm_sz;
        r.t_total = t_end - t_start;
        r.t_comp  = t_comp_end - t_dist_end;      /* slowest rank + barrier */
        r.t_comm  = t_dist + t_gather;
        r.checksum = checksum_matrix(C, N);
        r.pass = verify ? verify_result(C, N, &r.max_rel_err) : 1;
        result_print(&r);
        if (dump) dump_sample_rows(dump, use_coll ? "mpi_coll" : "mpi_p2p", C, N);
        if (!r.pass) MPI_Abort(MPI_COMM_WORLD, 2);
    }

    free(A); free(B); free(C);
    free(rows); free(off); free(cnt); free(disp);
    MPI_Finalize();
    return 0;
}
