/*
 * cuda_kernels.cu  --  GPU kernels + host-side launcher (Lectures 5 and 6)
 * ---------------------------------------------------------------------------
 * Thread hierarchy (Lecture 5): a 2-D grid of 2-D blocks, one thread per
 * element of C:
 *        col = blockIdx.x * blockDim.x + threadIdx.x
 *        row = blockIdx.y * blockDim.y + threadIdx.y
 *        grid = ((N + B - 1) / B , (rows + B - 1) / B) ,  block = (B, B)
 *
 * Kernels
 *   mm_naive        every operand is read from GLOBAL memory (slow, high
 *                   latency - Lecture 6).  threadIdx.x walks along a row of
 *                   C and B, so the 32 threads of a warp read 32 consecutive
 *                   words of B and write 32 consecutive words of C:
 *                   COALESCED accesses, while A[row][k] is a broadcast.
 *   mm_uncoalesced  identical arithmetic, but threadIdx.x is mapped to the
 *                   ROW: the threads of a warp read A and write C with a
 *                   stride of N elements -> one memory transaction per
 *                   thread.  Used to measure the value of coalescing.
 *   mm_tiled<TILE>  SHARED-MEMORY tiling (Lecture 6).  Each block computes a
 *                   TILE x TILE tile of C.  For every k-tile the block loads
 *                   one TILE x TILE tile of A and one of B into __shared__
 *                   memory with coalesced loads (each thread loads one
 *                   element of each), synchronises with __syncthreads(),
 *                   and then every thread performs TILE multiply-adds out of
 *                   on-chip memory.  Global-memory traffic drops by a factor
 *                   of TILE compared with mm_naive.
 *
 * Host flow (Lecture 5): cudaMalloc -> cudaMemcpy H2D -> kernel<<<grid,
 * block>>> -> cudaMemcpy D2H -> cudaFree, each step timed with cudaEvents.
 *
 * Long kernels and the display watchdog
 *   On Windows/WSL (WDDM driver) a single kernel running longer than ~2 s
 *   is killed by the TDR watchdog.  The launcher therefore splits C into
 *   horizontal slabs of rows and launches one kernel per slab; the total
 *   kernel time is measured across all launches.  The per-launch overhead
 *   (a few microseconds) is negligible compared with the work per slab.
 */
#include <cuda_runtime.h>
#include "cuda_kernels.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,     \
                    __LINE__, cudaGetErrorString(e_));                          \
            return -1;                                                          \
        }                                                                       \
    } while (0)

/* ------------------------------------------------------------------ */
/* Kernels.  M = number of rows of the A/C block, row0 = first row of  */
/* the slab handled by this launch.                                    */
/* ------------------------------------------------------------------ */
__global__ void mm_naive(const real *__restrict__ A, const real *__restrict__ B,
                         real *__restrict__ C, int M, int N, int row0)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = row0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        real sum = 0;
        for (int k = 0; k < N; k++)
            sum += A[(size_t)row * N + k] * B[(size_t)k * N + col];
        C[(size_t)row * N + col] = sum;
    }
}

__global__ void mm_uncoalesced(const real *__restrict__ A, const real *__restrict__ B,
                               real *__restrict__ C, int M, int N, int row0)
{
    /* NOTE the swapped roles of x and y compared with mm_naive */
    int row = row0 + blockIdx.y * blockDim.y + threadIdx.x;
    int col = blockIdx.x * blockDim.x + threadIdx.y;
    if (row < M && col < N) {
        real sum = 0;
        for (int k = 0; k < N; k++)
            sum += A[(size_t)row * N + k] * B[(size_t)k * N + col];
        C[(size_t)row * N + col] = sum;
    }
}

template <int TILE>
__global__ void mm_tiled(const real *__restrict__ A, const real *__restrict__ B,
                         real *__restrict__ C, int M, int N, int row0)
{
    __shared__ real As[TILE][TILE];      /* tile of A in on-chip memory   */
    __shared__ real Bs[TILE][TILE];      /* tile of B in on-chip memory   */

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = row0 + blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;
    real sum = 0;                        /* accumulator kept in a register */

    for (int t = 0; t < N; t += TILE) {
        /* cooperative, coalesced load: consecutive tx -> consecutive
         * addresses.  Out-of-range elements are padded with zeros so any
         * N (not only multiples of TILE) is handled correctly.           */
        As[ty][tx] = (row < M && t + tx < N) ? A[(size_t)row * N + t + tx] : (real)0;
        Bs[ty][tx] = (t + ty < N && col < N) ? B[(size_t)(t + ty) * N + col] : (real)0;
        __syncthreads();                 /* tile fully loaded before use  */

        #pragma unroll
        for (int k = 0; k < TILE; k++)
            sum += As[ty][k] * Bs[k][tx];   /* As: broadcast, Bs: conflict-free */
        __syncthreads();                 /* finished before tile reload   */
    }
    if (row < M && col < N)
        C[(size_t)row * N + col] = sum;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */
typedef void (*kernel_fn)(const real *, const real *, real *, int, int, int);

static kernel_fn pick_kernel(int kernel, int block)
{
    if (kernel == KERNEL_TILED) {
        if (block == 16) return mm_tiled<16>;
        if (block == 32) return mm_tiled<32>;
        if (block == 8)  return mm_tiled<8>;
        return NULL;
    }
    return kernel == KERNEL_UNCOALESCED ? mm_uncoalesced : mm_naive;
}

extern "C" const char *gpu_kernel_name(int kernel)
{
    switch (kernel) {
    case KERNEL_NAIVE:       return "naive";
    case KERNEL_UNCOALESCED: return "uncoalesced";
    case KERNEL_TILED:       return "tiled";
    }
    return "?";
}

extern "C" int gpu_select_device(int dev)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 0;
    CUDA_CHECK(cudaSetDevice(dev % count));
    CUDA_CHECK(cudaFree(0));             /* create the context now, so its */
    return count;                        /* cost is not timed later        */
}

extern "C" const char *gpu_device_name(void)
{
    static cudaDeviceProp p;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&p, dev);
    return p.name;
}

extern "C" void gpu_print_device(void)
{
    cudaDeviceProp p;
    int dev = 0, rt = 0, drv = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&p, dev);
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    printf(" GPU %d            : %s (compute capability %d.%d)\n", dev, p.name, p.major, p.minor);
    printf(" CUDA runtime/drv : %d.%d / %d.%d\n", rt / 1000, (rt % 100) / 10, drv / 1000, (drv % 100) / 10);
    printf(" SMs              : %d   max threads/SM: %d   max blocks/SM: %d\n",
           p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.maxBlocksPerMultiProcessor);
    printf(" registers/SM     : %d   shared mem/SM: %zu KB   shared mem/block: %zu KB\n",
           p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor / 1024, p.sharedMemPerBlock / 1024);
    printf(" global memory    : %.2f GB   memory bus: %d bit   L2: %d KB\n",
           p.totalGlobalMem / 1073741824.0, p.memoryBusWidth, p.l2CacheSize / 1024);
    printf("GPUINFO,%s,%d.%d,%d,%d,%d,%d,%zu,%.2f\n", p.name, p.major, p.minor,
           p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.maxBlocksPerMultiProcessor,
           p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor, p.totalGlobalMem / 1073741824.0);
}

extern "C" int gpu_pin(void *ptr, size_t bytes)
{
    return cudaHostRegister(ptr, bytes, cudaHostRegisterDefault) == cudaSuccess ? 0 : -1;
}

extern "C" void gpu_unpin(void *ptr) { cudaHostUnregister(ptr); }

/* ------------------------------------------------------------------ */
/* Theoretical occupancy (Lecture 4: many resident warps hide latency) */
/* ------------------------------------------------------------------ */
extern "C" int gpu_occupancy(int kernel, int block, gpu_occupancy_t *o)
{
    kernel_fn fn = pick_kernel(kernel, block);
    if (!fn) return -1;
    cudaDeviceProp p;
    int dev = 0;
    cudaGetDevice(&dev);
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    cudaFuncAttributes fa;
    CUDA_CHECK(cudaFuncGetAttributes(&fa, fn));

    const int tpb = block * block;
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, tpb, 0));

    o->regs_per_thread      = fa.numRegs;
    o->static_smem          = (int)fa.sharedSizeBytes;
    o->threads_per_block    = tpb;
    o->active_blocks_per_sm = blocks;
    o->max_warps_per_sm     = p.maxThreadsPerMultiProcessor / 32;
    o->active_warps_per_sm  = blocks * ((tpb + 31) / 32);
    o->occupancy            = (double)o->active_warps_per_sm / o->max_warps_per_sm;

    /* Which resource is the limit?  (per-SM limits, see CUDA occupancy calc.) */
    int warps_pb   = (tpb + 31) / 32;
    int lim_thr    = p.maxThreadsPerMultiProcessor / tpb;
    int lim_blk    = p.maxBlocksPerMultiProcessor;
    int lim_smem   = fa.sharedSizeBytes
                   ? (int)(p.sharedMemPerMultiprocessor / (fa.sharedSizeBytes + p.reservedSharedMemPerBlock))
                   : 1 << 30;
    int regs_warp  = ((fa.numRegs * 32 + 255) / 256) * 256;   /* 256-reg alloc unit */
    int lim_reg    = fa.numRegs ? (p.regsPerMultiprocessor / regs_warp) / warps_pb : 1 << 30;
    o->limiter = "threads/SM";
    int m = lim_thr;
    if (lim_blk  < m) { m = lim_blk;  o->limiter = "blocks/SM"; }
    if (lim_reg  < m) { m = lim_reg;  o->limiter = "registers"; }
    if (lim_smem < m) { m = lim_smem; o->limiter = "shared memory"; }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Launcher                                                            */
/* ------------------------------------------------------------------ */
extern "C" int gpu_matmul(const real *A_rows, const real *B, real *C_rows,
                          int rows, int N, int kernel, int block, gpu_times_t *t)
{
    kernel_fn fn = pick_kernel(kernel, block);
    if (!fn) { fprintf(stderr, "unsupported kernel/block %d/%d\n", kernel, block); return -1; }

    const size_t bytesAB = (size_t)rows * N * sizeof(real);
    const size_t bytesB  = (size_t)N * N * sizeof(real);
    real *dA = NULL, *dB = NULL, *dC = NULL;
    cudaEvent_t e0, e1, e2, e3;

    double ta = wall_time();
    CUDA_CHECK(cudaMalloc((void **)&dA, bytesAB));
    CUDA_CHECK(cudaMalloc((void **)&dB, bytesB));
    CUDA_CHECK(cudaMalloc((void **)&dC, bytesAB));
    t->alloc = wall_time() - ta;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    /* ---- host -> device ---- */
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(dA, A_rows, bytesAB, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B, bytesB, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));

    /* ---- kernels, one per slab of rows (watchdog-safe, see header) ---- */
    double budget = kernel == KERNEL_TILED ? 4e10 : (kernel == KERNEL_NAIVE ? 1e10 : 2e9);
    long slab = (long)(budget / (2.0 * (double)N * (double)N));
    slab = (slab / block) * block;
    if (slab < block) slab = block;
    if (slab > rows)  slab = rows;
    dim3 threads(block, block);
    t->launches = 0;
    for (int r0 = 0; r0 < rows; r0 += (int)slab) {
        int h = (rows - r0 < slab) ? rows - r0 : (int)slab;
        dim3 grid((N + block - 1) / block, (h + block - 1) / block);
        fn<<<grid, threads>>>(dA, dB, dC, rows, N, r0);
        t->launches++;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));

    /* ---- device -> host ---- */
    CUDA_CHECK(cudaMemcpy(C_rows, dC, bytesAB, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    float ms01, ms12, ms23;
    cudaEventElapsedTime(&ms01, e0, e1);
    cudaEventElapsedTime(&ms12, e1, e2);
    cudaEventElapsedTime(&ms23, e2, e3);
    t->h2d = ms01 * 1e-3; t->kernel = ms12 * 1e-3; t->d2h = ms23 * 1e-3;

    ta = wall_time();
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    t->alloc += wall_time() - ta;
    return 0;
}
