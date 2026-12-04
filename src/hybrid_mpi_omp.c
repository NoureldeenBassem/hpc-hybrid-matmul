/*
 * hybrid_mpi_omp.c  --  5a. Hybrid MPI + OpenMP version
 * ---------------------------------------------------------------------------
 * Two levels of parallelism:
 *   - MPI across nodes  : row-block domain decomposition exactly as in
 *                         mpi_matmul.c (MPI_Bcast of B, MPI_Scatterv of A,
 *                         MPI_Gatherv of C).  One MPI process per node (or
 *                         per socket) is the usual deployment.
 *   - OpenMP inside node: each MPI process forks a team of threads that share
 *                         the cache-blocked tiles of its rows with
 *                         "#pragma omp parallel for collapse(2)".
 *
 * MPI is initialised with MPI_Init_thread(MPI_THREAD_FUNNELED): only the
 * master thread calls MPI, all MPI calls are outside the parallel regions.
 *
 * Total cores used = P (processes) x T (threads per process).  Running
 * with different P x T splits of the same core count shows the trade-off
 * between communication volume (every process needs its own copy of B)
 * and thread overheads.
 *
 * Build : mpicc -O3 -march=native -fopenmp -o hybrid_mpi_omp hybrid_mpi_omp.c -lm
 * Run   : mpirun -np 2 --bind-to none -x OMP_NUM_THREADS=6 ./hybrid_mpi_omp -n 4000
 *         (or -t 6 instead of OMP_NUM_THREADS; --bind-to none lets the
 *          threads of one process spread over several cores)
 */
#include <mpi.h>
#include <omp.h>
#include "common.h"

#ifdef USE_FLOAT
#define MPI_REAL_T MPI_FLOAT
#else
#define MPI_REAL_T MPI_DOUBLE
#endif

int main(int argc, char *argv[])
{
    int provided, my_rank, comm_sz;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    if (provided < MPI_THREAD_FUNNELED && my_rank == 0)
        fprintf(stderr, "warning: MPI library does not provide MPI_THREAD_FUNNELED\n");

    int N = 2000, verify = 1, threads = omp_get_max_threads();
    const char *dump = NULL;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-n") && a + 1 < argc)        N = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-t") && a + 1 < argc)   threads = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--dump") && a + 1 < argc) dump = argv[++a];
        else if (!strcmp(argv[a], "--noverify"))           verify = 0;
        else {
            if (my_rank == 0) fprintf(stderr, "usage: mpirun -np P %s -n N [-t T] [--dump f] [--noverify]\n", argv[0]);
            MPI_Finalize(); return 1;
        }
    }
    omp_set_num_threads(threads);

    /* ---- row-block decomposition ---- */
    int *rows = (int *)malloc(comm_sz * sizeof(int));
    int *cnt  = (int *)malloc(comm_sz * sizeof(int));
    int *disp = (int *)malloc(comm_sz * sizeof(int));
    for (int r = 0, o = 0; r < comm_sz; r++) {
        rows[r] = N / comm_sz + (r < N % comm_sz ? 1 : 0);
        cnt[r]  = rows[r] * N;
        disp[r] = o * N;
        o += rows[r];
    }
    const int my_rows = rows[my_rank];

    size_t full  = (size_t)N * N * sizeof(real);
    size_t block = (size_t)my_rows * N * sizeof(real);
    real *B = (real *)xmalloc(full);
    real *A = (real *)xmalloc(my_rank == 0 ? full : block);
    real *C = (real *)xmalloc(my_rank == 0 ? full : block);
    if (my_rank == 0) {
        fill_matrix_rows(A, 0, 0, N, N);
        fill_matrix_rows(B, 1, 0, N, N);
    }

    /* ---- 1. distribution (collectives) ---- */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();
    MPI_Bcast(B, N * N, MPI_REAL_T, 0, MPI_COMM_WORLD);
    MPI_Scatterv(A, cnt, disp, MPI_REAL_T,
                 my_rank == 0 ? MPI_IN_PLACE : (void *)A, cnt[my_rank], MPI_REAL_T,
                 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_dist_end = MPI_Wtime();

    /* ---- 2. computation: OpenMP threads share this rank's rows ---- */
    double tc0 = MPI_Wtime();
    const int ti_n = tiles_i(my_rows), tj_n = tiles_j(N);
    #pragma omp parallel for collapse(2) schedule(static) default(none) shared(A, B, C, N, my_rows, ti_n, tj_n)
    for (int ti = 0; ti < ti_n; ti++)
        for (int tj = 0; tj < tj_n; tj++)
            matmul_tile_id(A, B, C, ti, tj, my_rows, N);
    double my_comp = MPI_Wtime() - tc0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t_comp_end = MPI_Wtime();

    /* ---- 3. gathering ---- */
    MPI_Gatherv(my_rank == 0 ? MPI_IN_PLACE : (void *)C, cnt[my_rank], MPI_REAL_T,
                C, cnt, disp, MPI_REAL_T, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    double comp_max, comp_min;
    MPI_Reduce(&my_comp, &comp_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_comp, &comp_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);

    if (my_rank == 0) {
        printf(" layout          : %d MPI processes x %d OpenMP threads = %d cores\n",
               comm_sz, threads, comm_sz * threads);
        printf(" distribution    : %.4f s   gather: %.4f s\n",
               t_dist_end - t_start, t_end - t_comp_end);
        printf(" compute max/min : %.4f / %.4f s\n", comp_max, comp_min);
        result_t r;
        result_init(&r, "hybrid_omp", "coll", N);
        r.procs   = comm_sz;
        r.threads = threads;
        r.t_total = t_end - t_start;
        r.t_comp  = t_comp_end - t_dist_end;
        r.t_comm  = (t_dist_end - t_start) + (t_end - t_comp_end);
        r.checksum = checksum_matrix(C, N);
        r.pass = verify ? verify_result(C, N, &r.max_rel_err) : 1;
        result_print(&r);
        if (dump) dump_sample_rows(dump, "hybrid_mpi_omp", C, N);
        if (!r.pass) MPI_Abort(MPI_COMM_WORLD, 2);
    }

    free(A); free(B); free(C); free(rows); free(cnt); free(disp);
    MPI_Finalize();
    return 0;
}
