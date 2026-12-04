/*
 * cuda_kernels.h  --  C interface to the GPU matrix-multiplication kernels
 * ---------------------------------------------------------------------------
 * Implemented in cuda_kernels.cu.  The interface is plain C (extern "C") so
 * that it can be called both from cuda_matmul.cu (stand-alone CUDA program)
 * and from hybrid_mpi_cuda.c (compiled by mpicc and linked with the CUDA
 * object file).
 */
#ifndef CUDA_KERNELS_H
#define CUDA_KERNELS_H

#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Kernel variants */
enum {
    KERNEL_NAIVE       = 0,   /* 1 thread = 1 C element, global memory only,
                                 threadIdx.x -> column  (coalesced)          */
    KERNEL_UNCOALESCED = 1,   /* same, but threadIdx.x -> row: neighbouring
                                 threads touch addresses N elements apart     */
    KERNEL_TILED       = 2    /* shared-memory tiling, TILE = block edge      */
};

typedef struct {
    double h2d;      /* host -> device copy of A-block and B   [s]          */
    double kernel;   /* all kernel launches                    [s]          */
    double d2h;      /* device -> host copy of the C-block     [s]          */
    double alloc;    /* cudaMalloc + cudaFree                  [s]          */
    int    launches; /* number of kernel launches (row slabs)                */
} gpu_times_t;

typedef struct {
    int    regs_per_thread;
    int    static_smem;        /* bytes of __shared__ per block              */
    int    threads_per_block;
    int    active_blocks_per_sm;
    int    active_warps_per_sm;
    int    max_warps_per_sm;
    double occupancy;          /* active warps / max warps (theoretical)      */
    const char *limiter;       /* resource that limits the occupancy          */
} gpu_occupancy_t;

/* Returns the number of CUDA devices (0 if none) and selects device 'dev'. */
int  gpu_select_device(int dev);
/* Prints the properties of the current device. */
void gpu_print_device(void);
/* Name of the current device (static buffer). */
const char *gpu_device_name(void);

/* Computes C_rows = A_rows x B on the GPU, where A_rows / C_rows hold 'rows'
 * consecutive rows of the N x N matrices.  block = 16 or 32.
 * Returns 0 on success.                                                    */
int  gpu_matmul(const real *A_rows, const real *B, real *C_rows,
                int rows, int N, int kernel, int block, gpu_times_t *t);

/* Theoretical occupancy of a kernel/block configuration (no launch).      */
int  gpu_occupancy(int kernel, int block, gpu_occupancy_t *o);

/* Page-locks (pins) an existing host buffer: faster, DMA-able transfers.  */
int  gpu_pin(void *ptr, size_t bytes);
void gpu_unpin(void *ptr);

const char *gpu_kernel_name(int kernel);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_KERNELS_H */
