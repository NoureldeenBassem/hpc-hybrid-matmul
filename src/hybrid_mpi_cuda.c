/*
 * hybrid_mpi_cuda.c  --  5b. Hybrid MPI + CUDA version
 * ---------------------------------------------------------------------------
 *   - MPI across nodes : row-block decomposition with collectives
 *                        (MPI_Bcast B, MPI_Scatterv A, MPI_Gatherv C).
 *   - CUDA per node    : every MPI process multiplies its block of rows on a
 *                        GPU of its own node with the tiled shared-memory
 *                        kernel of cuda_kernels.cu.
 *
 * GPU selection: the processes running on the same node are numbered with
 * MPI_Comm_split_type(MPI_COMM_TYPE_SHARED) and local rank r uses GPU
 * (r mod #GPUs of that node).  On a cluster with one GPU per node and one
 * process per node every process gets its own GPU; on a single-GPU
 * workstation several processes share the device (time-slicing), which is
 * exactly what the experiments in the report show.
 *
 * Build : nvcc -O3 -arch=sm_89 -c cuda_kernels.cu -o cuda_kernels.o
 *         mpicc -O3 -o hybrid_mpi_cuda hybrid_mpi_cuda.c cuda_kernels.o \
 *               -L<cuda>/lib64 -lcudart -lstdc++ -lm
 * Run   : mpirun -np 2 ./hybrid_mpi_cuda -n 8000 [-b 16|32] [-k tiled|naive]
 */
#include <mpi.h>
#include "cuda_kernels.h"

#ifdef USE_FLOAT
#define MPI_REAL_T MPI_FLOAT
#else
#define MPI_REAL_T MPI_DOUBLE
#endif

int main(int argc, char *argv[])
{
    int my_rank, comm_sz;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);

    int N = 2000, verify = 1, block = 32, kernel = KERNEL_TILED;
    const char *dump = NULL;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-n") && a + 1 < argc)        N = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-b") && a + 1 < argc)   block = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-k") && a + 1 < argc)   kernel = strcmp(argv[++a], "naive") ? KERNEL_TILED : KERNEL_NAIVE;
        else if (!strcmp(argv[a], "--dump") && a + 1 < argc) dump = argv[++a];
        else if (!strcmp(argv[a], "--noverify"))           verify = 0;
        else {
            if (my_rank == 0) fprintf(stderr, "usage: mpirun -np P %s -n N [-b 16|32] [-k tiled|naive] [--dump f] [--noverify]\n", argv[0]);
            MPI_Finalize(); return 1;
        }
    }

    /* ---- node-local rank -> GPU ---- */
    MPI_Comm node_comm;
    int local_rank, local_size;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, my_rank, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_size(node_comm, &local_size);
    int ngpu = gpu_select_device(local_rank);
    if (ngpu == 0) {
        fprintf(stderr, "rank %d: no CUDA device\n", my_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (my_rank == 0) gpu_print_device();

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
    size_t blk   = (size_t)my_rows * N * sizeof(real);
    real *B = (real *)xmalloc(full);
    real *A = (real *)xmalloc(my_rank == 0 ? full : blk);
    real *C = (real *)xmalloc(my_rank == 0 ? full : blk);
    if (my_rank == 0) {
        fill_matrix_rows(A, 0, 0, N, N);
        fill_matrix_rows(B, 1, 0, N, N);
    }

    /* warm-up launch (module load) outside the timed region */
    {
        gpu_times_t w;
        gpu_matmul(B, B, C, block, block, kernel, block, &w);
    }

    /* ---- 1. distribution ---- */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();
    MPI_Bcast(B, N * N, MPI_REAL_T, 0, MPI_COMM_WORLD);
    MPI_Scatterv(A, cnt, disp, MPI_REAL_T,
                 my_rank == 0 ? MPI_IN_PLACE : (void *)A, cnt[my_rank], MPI_REAL_T,
                 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_dist_end = MPI_Wtime();

    /* ---- 2. computation on the GPU of this node ---- */
    gpu_times_t gt;
    double tc0 = MPI_Wtime();
    if (gpu_matmul(A, B, C, my_rows, N, kernel, block, &gt) != 0) MPI_Abort(MPI_COMM_WORLD, 3);
    double my_comp = MPI_Wtime() - tc0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t_comp_end = MPI_Wtime();

    /* ---- 3. gathering ---- */
    MPI_Gatherv(my_rank == 0 ? MPI_IN_PLACE : (void *)C, cnt[my_rank], MPI_REAL_T,
                C, cnt, disp, MPI_REAL_T, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    /* GPU time breakdown of the slowest rank (MPI_MAX reductions) */
    double mine[4] = { gt.h2d, gt.kernel, gt.d2h, my_comp }, worst[4];
    MPI_Reduce(mine, worst, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (my_rank == 0) {
        printf(" layout          : %d MPI processes, %d GPU(s) on this node, %d process(es) per node\n",
               comm_sz, ngpu, local_size);
        printf(" distribution    : %.4f s   gather: %.4f s\n",
               t_dist_end - t_start, t_end - t_comp_end);
        result_t r;
        char variant[32];
        snprintf(variant, sizeof variant, "%s", gpu_kernel_name(kernel));
        result_init(&r, "hybrid_cuda", variant, N);
        r.procs   = comm_sz;
        r.block   = block;
        r.t_total = t_end - t_start;
        r.t_comp  = t_comp_end - t_dist_end;
        r.t_comm  = (t_dist_end - t_start) + (t_end - t_comp_end);
        r.t_h2d = worst[0]; r.t_kernel = worst[1]; r.t_d2h = worst[2];
        r.checksum = checksum_matrix(C, N);
        r.pass = verify ? verify_result(C, N, &r.max_rel_err) : 1;
        result_print(&r);
        if (dump) dump_sample_rows(dump, "hybrid_mpi_cuda", C, N);
        if (!r.pass) MPI_Abort(MPI_COMM_WORLD, 2);
    }

    MPI_Comm_free(&node_comm);
    free(A); free(B); free(C); free(rows); free(cnt); free(disp);
    MPI_Finalize();
    return 0;
}
