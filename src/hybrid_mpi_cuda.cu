/*
 * hybrid_mpi_cuda.cu  --  5b. Hybrid MPI + CUDA
 * ----------------------------------------------------------------------------
 * MPI across nodes : row-block decomposition with collectives, as in mpi_matmul.c
 * CUDA per node    : each process multiplies its rows on a GPU of its node
 *                    with the tiled shared-memory kernel
 *
 * GPU choice: MPI_Comm_split_type(MPI_COMM_TYPE_SHARED) numbers the processes
 * of the same machine; local rank r uses GPU (r mod number of GPUs). With one
 * GPU per node each process has its own GPU; on a one-GPU laptop the
 * processes share it.
 *
 * Build: nvcc -O3 -arch=sm_89 -ccbin mpicxx -o hybrid_mpi_cuda hybrid_mpi_cuda.cu
 * Run  : mpirun -np 2 ./hybrid_mpi_cuda 2000             (n)
 *        mpirun -np 2 ./hybrid_mpi_cuda 2000 hycuda.bin  (n, file for compare_accuracy)
 */
#include <mpi.h>
#include "common.h"
#include <cuda_runtime.h>

#ifdef USE_FLOAT
#define MPI_REAL_TYPE MPI_FLOAT
#else
#define MPI_REAL_TYPE MPI_DOUBLE
#endif
#define TILE 32

/* tiled shared-memory kernel on rows [row0, row0 + slab) of a block of 'rows' rows */
__global__ void matmul_tiled(const real *A, const real *B, real *C, int n, int row0, int rows)
{
    __shared__ real As[TILE][TILE];
    __shared__ real Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = row0 + blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    real sum = 0;

    for (int t = 0; t < n; t += TILE) {
        As[ty][tx] = (row < rows && t + tx < n) ? A[(size_t)row * n + t + tx] : 0;
        Bs[ty][tx] = (t + ty < n && col < n) ? B[(size_t)(t + ty) * n + col] : 0;
        __syncthreads();
        for (int k = 0; k < TILE; k++)
            sum += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < rows && col < n)
        C[(size_t)row * n + col] = sum;
}

int main(int argc, char *argv[])
{
    int myrank, p;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int n      = (argc > 1) ? atoi(argv[1]) : 2000;     /* matrix size          */
    char *file = (argc > 2) ? argv[2] : NULL;           /* optional sample file */

    /* ---- one GPU per process: local rank on this machine -> GPU ---- */
    MPI_Comm node_comm;
    int local_rank, num_gpus;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, myrank, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &local_rank);
    cudaGetDeviceCount(&num_gpus);
    cudaSetDevice(local_rank % num_gpus);

    /* ---- domain decomposition (same as the MPI version) ---- */
    int *cnt = (int *)malloc(p * sizeof(int));
    int *disp = (int *)malloc(p * sizeof(int));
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

    /* GPU memory, and a warm-up launch outside the timed part */
    real *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, (size_t)rows * n * sizeof(real));
    cudaMalloc(&d_B, (size_t)n * n * sizeof(real));
    cudaMalloc(&d_C, (size_t)rows * n * sizeof(real));
    dim3 threadsPerBlock(TILE, TILE);
    matmul_tiled<<<1, threadsPerBlock>>>(d_B, d_B, d_B, TILE, 0, 0);
    cudaDeviceSynchronize();

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    /* 1. distribution: B to everyone, rows of A to each process */
    MPI_Bcast(B, n * n, MPI_REAL_TYPE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(A, cnt, disp, MPI_REAL_TYPE,
                 myrank == 0 ? MPI_IN_PLACE : A, cnt[myrank], MPI_REAL_TYPE,
                 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    /* 2. computation: my rows on my GPU (copy in, kernel slabs, copy out) */
    double g0 = MPI_Wtime();
    cudaMemcpy(d_A, A, (size_t)rows * n * sizeof(real), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, (size_t)n * n * sizeof(real), cudaMemcpyHostToDevice);
    double g1 = MPI_Wtime();
    int slab = (int)(4e10 / (2.0 * n * (double)n)) / TILE * TILE;     /* watchdog-safe slabs */
    if (slab < TILE) slab = TILE;
    for (int row0 = 0; row0 < rows; row0 += slab) {
        int h = (rows - row0 < slab) ? rows - row0 : slab;
        dim3 numBlocks((n + TILE - 1) / TILE, (h + TILE - 1) / TILE);
        matmul_tiled<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, n, row0, rows);
    }
    cudaDeviceSynchronize();
    double g2 = MPI_Wtime();
    cudaMemcpy(C, d_C, (size_t)rows * n * sizeof(real), cudaMemcpyDeviceToHost);
    double g3 = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    /* 3. gathering: rows of C back to rank 0 */
    MPI_Gatherv(myrank == 0 ? MPI_IN_PLACE : C, cnt[myrank], MPI_REAL_TYPE,
                C, cnt, disp, MPI_REAL_TYPE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double end = MPI_Wtime();

    /* EXTRA (not required by the project PDF): GPU time breakdown of the slowest process (report Figure 8) */
    double mine[3] = { g1 - g0, g2 - g1, g3 - g2 }, worst[3];
    MPI_Reduce(mine, worst, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (myrank == 0) {
        printf("MPI+CUDA    n = %d, processes = %d, GPUs on this machine = %d\n", n, p, num_gpus);
        printf("Time        = %.4f s  (%.2f GFLOP/s)\n", end - start, 2.0 * n * n * (double)n / (end - start) * 1e-9);
        printf("Comm        = %.4f s   GPU phase = %.4f s\n", (t1 - start) + (end - t2), t2 - t1);
        /* EXTRA: GPU time breakdown */
        printf("H2D / kernel / D2H (slowest process) = %.4f / %.4f / %.4f s\n", worst[0], worst[1], worst[2]);
        printf("Result      = %s\n", check_result(C, n) ? "PASSED" : "FAILED");
        if (file) save_sample_rows(file, "hybrid_mpi_cuda", C, n);
    }

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    MPI_Comm_free(&node_comm);
    free(A); free(B); free(C); free(cnt); free(disp);
    MPI_Finalize();
    return 0;
}
