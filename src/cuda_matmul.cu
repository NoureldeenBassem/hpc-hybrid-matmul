/*
 * cuda_matmul.cu  --  4. CUDA version (GPU)
 * ----------------------------------------------------------------------------
 * One GPU thread computes one element of C. Threads form 2-D blocks of
 * block x block threads (16x16 or 32x32), and the blocks form a 2-D grid:
 *     col = blockIdx.x * blockDim.x + threadIdx.x
 *     row = blockIdx.y * blockDim.y + threadIdx.y
 *
 * Kernels:
 *   naive        reads A and B from global memory; neighbour threads read
 *                neighbour addresses of B and C (coalesced access)
 *   uncoalesced  same maths with x and y swapped: neighbour threads touch
 *                addresses n apart (used to measure the value of coalescing)
 *   tiled        shared-memory tiling: a block loads a tile of A and of B
 *                into __shared__ memory and reuses it TILE times
 *
 * Measured: host-to-device copy, kernel time, device-to-host copy (cudaEvent),
 * and the theoretical occupancy of the chosen kernel and block size.
 *
 * Long kernels: on Windows/WSL a kernel that runs longer than about 2 s is
 * stopped by the display watchdog, so C is computed in slabs of rows with
 * one kernel launch per slab.
 *
 * Build: nvcc -O3 -arch=sm_89 -o cuda_matmul cuda_matmul.cu
 * Run  : ./cuda_matmul 2000 tiled 16              (n, kernel, block size)
 *        ./cuda_matmul 2000 naive 32
 *        ./cuda_matmul 2000 tiled 16 pinned       (page-locked host memory, EXTRA)
 *        ./cuda_matmul 2000 tiled 16 pageable cuda.bin   (..., file for compare_accuracy)
 */
#include "common.h"
#include <cuda_runtime.h>

/* ---------- 1. naive kernel: global memory, coalesced ---------- */
__global__ void matmul_naive(const real *A, const real *B, real *C, int n, int row0, int rows)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = row0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < n) {
        real sum = 0;
        for (int k = 0; k < n; k++)
            sum += A[(size_t)row * n + k] * B[(size_t)k * n + col];
        C[(size_t)row * n + col] = sum;
    }
}

/* ---------- 2. uncoalesced kernel: x and y swapped ---------- */
__global__ void matmul_uncoalesced(const real *A, const real *B, real *C, int n, int row0, int rows)
{
    int row = row0 + blockIdx.y * blockDim.y + threadIdx.x;
    int col = blockIdx.x * blockDim.x + threadIdx.y;
    if (row < rows && col < n) {
        real sum = 0;
        for (int k = 0; k < n; k++)
            sum += A[(size_t)row * n + k] * B[(size_t)k * n + col];
        C[(size_t)row * n + col] = sum;
    }
}

/* ---------- 3. tiled kernel: shared memory ---------- */
template <int TILE>
__global__ void matmul_tiled(const real *A, const real *B, real *C, int n, int row0, int rows)
{
    __shared__ real As[TILE][TILE];            /* tile of A in on-chip memory */
    __shared__ real Bs[TILE][TILE];            /* tile of B in on-chip memory */

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = row0 + blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    real sum = 0;

    for (int t = 0; t < n; t += TILE) {
        /* each thread loads one element of A and one of B (0 outside the matrix) */
        As[ty][tx] = (row < rows && t + tx < n) ? A[(size_t)row * n + t + tx] : 0;
        Bs[ty][tx] = (t + ty < n && col < n) ? B[(size_t)(t + ty) * n + col] : 0;
        __syncthreads();                       /* wait until the tile is loaded */

        for (int k = 0; k < TILE; k++)
            sum += As[ty][k] * Bs[k][tx];
        __syncthreads();                       /* wait before the next tile is loaded */
    }
    if (row < rows && col < n)
        C[(size_t)row * n + col] = sum;
}

typedef void (*kernel_t)(const real *, const real *, real *, int, int, int);

int main(int argc, char *argv[])
{
    int n        = (argc > 1) ? atoi(argv[1]) : 2000;                     /* matrix size     */
    char *kernel = (argc > 2) ? argv[2] : (char *)"tiled";                /* which kernel    */
    int block    = (argc > 3) ? atoi(argv[3]) : 16;                       /* 16 or 32        */
    int pinned   = (argc > 4) && strcmp(argv[4], "pinned") == 0;          /* pinned memory (EXTRA) */
    char *file   = (argc > 5) ? argv[5] : NULL;                           /* sample file     */
    if (block != 16 && block != 32) block = 16;
    size_t size = (size_t)n * n * sizeof(real);

    /* host (CPU) matrices */
    real *h_A = new_matrix(n, n);
    real *h_B = new_matrix(n, n);
    real *h_C = new_matrix(n, n);
    fill_matrix(h_A, 0, 0, n, n);
    fill_matrix(h_B, 1, 0, n, n);
    /* EXTRA (not required by the project PDF): pinned (page-locked) host memory makes the copies faster.
     * Used only in report Figure 4. */
    if (pinned) {
        cudaHostRegister(h_A, size, cudaHostRegisterDefault);
        cudaHostRegister(h_B, size, cudaHostRegisterDefault);
        cudaHostRegister(h_C, size, cudaHostRegisterDefault);
    }

    /* device (GPU) matrices */
    real *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    /* pick the kernel */
    kernel_t kern;
    double work_per_launch;                    /* floating-point operations per launch */
    if (strcmp(kernel, "naive") == 0)            { kern = matmul_naive;       work_per_launch = 1e10; }
    else if (strcmp(kernel, "uncoalesced") == 0) { kern = matmul_uncoalesced; work_per_launch = 2e9;  }
    else if (block == 32)                        { kern = matmul_tiled<32>;   work_per_launch = 4e10; }
    else                                         { kern = matmul_tiled<16>;   work_per_launch = 4e10; }

    /* rows per launch, so that no single launch runs longer than the watchdog allows */
    int slab = (int)(work_per_launch / (2.0 * n * (double)n));
    slab = (slab / block) * block;
    if (slab < block) slab = block;
    if (slab > n)     slab = n;

    dim3 threadsPerBlock(block, block);

    kern<<<1, threadsPerBlock>>>(d_A, d_B, d_C, block, 0, block);   /* warm-up (not timed) */
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    /* copy A and B to the GPU */
    cudaEventRecord(e0);
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    cudaEventRecord(e1);

    /* launch the kernel, one slab of rows at a time */
    int launches = 0;
    for (int row0 = 0; row0 < n; row0 += slab) {
        int h = (n - row0 < slab) ? n - row0 : slab;
        dim3 numBlocks((n + block - 1) / block, (h + block - 1) / block);
        kern<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, n, row0, n);
        launches++;
    }
    cudaEventRecord(e2);

    /* copy C back to the CPU */
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
    cudaEventRecord(e3);
    cudaEventSynchronize(e3);

    float h2d, kt, d2h;
    cudaEventElapsedTime(&h2d, e0, e1);
    cudaEventElapsedTime(&kt,  e1, e2);
    cudaEventElapsedTime(&d2h, e2, e3);

    /* theoretical occupancy = active warps per SM / maximum warps per SM */
    cudaDeviceProp prop;
    cudaFuncAttributes attr;
    int blocksPerSM;
    cudaGetDeviceProperties(&prop, 0);
    cudaFuncGetAttributes(&attr, kern);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kern, block * block, 0);
    int active_warps = blocksPerSM * block * block / 32;
    int max_warps    = prop.maxThreadsPerMultiProcessor / 32;

    printf("CUDA        n = %d, kernel = %s, block = %dx%d, %s memory, %d launch(es)\n",
           n, kernel, block, block, pinned ? "pinned" : "pageable", launches);
    printf("H2D copy    = %.4f s\n", h2d / 1000);
    printf("Kernel      = %.4f s  (%.2f GFLOP/s)\n", kt / 1000, 2.0 * n * n * (double)n / (kt / 1000) * 1e-9);
    printf("D2H copy    = %.4f s\n", d2h / 1000);
    printf("Total       = %.4f s\n", (h2d + kt + d2h) / 1000);
    printf("Occupancy   = %.0f%%  (%d blocks/SM, %d regs/thread, %d B shared/block)\n",
           100.0 * active_warps / max_warps, blocksPerSM, attr.numRegs, (int)attr.sharedSizeBytes);
    printf("Result      = %s\n", check_result(h_C, n) ? "PASSED" : "FAILED");
    if (file) {
        char name[32];
        snprintf(name, sizeof name, "cuda_%s%d", kernel, block);
        save_sample_rows(file, name, h_C, n);
    }

    if (pinned) { cudaHostUnregister(h_A); cudaHostUnregister(h_B); cudaHostUnregister(h_C); }   /* EXTRA */
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return 0;
}
