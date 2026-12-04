/*
 * cuda_matmul.cu  --  4. CUDA GPU version (stand-alone program)
 * ---------------------------------------------------------------------------
 * Runs one kernel / block-size configuration of cuda_kernels.cu on the whole
 * matrix and reports
 *     - host -> device transfer time   (cudaEvent)
 *     - kernel time                    (cudaEvent)
 *     - device -> host transfer time   (cudaEvent)
 *     - theoretical occupancy of the configuration
 *
 * Build : nvcc -O3 -arch=sm_89 -o cuda_matmul cuda_matmul.cu cuda_kernels.cu
 * Run   : ./cuda_matmul -n 4000 [-k naive|uncoalesced|tiled] [-b 16|32]
 *                       [--pinned] [--dump file] [--noverify]
 *         ./cuda_matmul --info        (device + occupancy table only)
 */
#include "cuda_kernels.h"

static int kernel_from_name(const char *s)
{
    if (!strcmp(s, "naive"))       return KERNEL_NAIVE;
    if (!strcmp(s, "uncoalesced")) return KERNEL_UNCOALESCED;
    if (!strcmp(s, "tiled"))       return KERNEL_TILED;
    return -1;
}

static void print_occupancy_table(void)
{
    const int kernels[3] = { KERNEL_NAIVE, KERNEL_UNCOALESCED, KERNEL_TILED };
    const int blocks[3]  = { 8, 16, 32 };
    printf(" %-12s %5s %5s %6s %6s %6s %6s %8s  %s\n", "kernel", "block", "regs",
           "smem", "blk/SM", "warps", "max", "occup.", "limited by");
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            gpu_occupancy_t o;
            if (gpu_occupancy(kernels[a], blocks[b], &o) != 0) continue;
            printf(" %-12s %2dx%-2d %5d %6d %6d %6d %6d %7.1f%%  %s\n",
                   gpu_kernel_name(kernels[a]), blocks[b], blocks[b], o.regs_per_thread,
                   o.static_smem, o.active_blocks_per_sm, o.active_warps_per_sm,
                   o.max_warps_per_sm, 100.0 * o.occupancy, o.limiter);
            printf("OCC,%s,%s,%d,%d,%d,%d,%d,%d,%.4f,%s\n", gpu_kernel_name(kernels[a]),
                   REAL_NAME, blocks[b], o.regs_per_thread, o.static_smem,
                   o.active_blocks_per_sm, o.active_warps_per_sm, o.max_warps_per_sm,
                   o.occupancy, o.limiter);
        }
}

int main(int argc, char *argv[])
{
    int N = 2000, block = 16, verify = 1, pinned = 0, info_only = 0;
    int kernel = KERNEL_TILED;
    const char *dump = NULL;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-n") && a + 1 < argc)        N = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-b") && a + 1 < argc)   block = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-k") && a + 1 < argc)   kernel = kernel_from_name(argv[++a]);
        else if (!strcmp(argv[a], "--dump") && a + 1 < argc) dump = argv[++a];
        else if (!strcmp(argv[a], "--pinned"))             pinned = 1;
        else if (!strcmp(argv[a], "--noverify"))           verify = 0;
        else if (!strcmp(argv[a], "--info"))               info_only = 1;
        else kernel = -1;
    }
    if (kernel < 0 || (block != 8 && block != 16 && block != 32)) {
        fprintf(stderr, "usage: %s -n N [-k naive|uncoalesced|tiled] [-b 8|16|32] [--pinned] [--dump f] [--noverify] [--info]\n", argv[0]);
        return 1;
    }
    if (gpu_select_device(0) == 0) { fprintf(stderr, "No CUDA device found\n"); return 1; }
    gpu_print_device();
    if (info_only) { print_occupancy_table(); return 0; }

    size_t bytes = (size_t)N * N * sizeof(real);
    real *A = (real *)xmalloc(bytes), *B = (real *)xmalloc(bytes), *C = (real *)xmalloc(bytes);
    fill_matrix_rows(A, 0, 0, N, N);
    fill_matrix_rows(B, 1, 0, N, N);
    if (pinned && (gpu_pin(A, bytes) || gpu_pin(B, bytes) || gpu_pin(C, bytes))) {
        fprintf(stderr, "warning: cudaHostRegister failed, using pageable memory\n");
        pinned = 0;
    }

    /* warm-up launch on a small problem: loads the kernel module so the
     * one-time start-up cost is not included in the measurement          */
    {
        gpu_times_t w;
        int n0 = 2 * block;
        gpu_matmul(A, B, C, n0, n0, kernel, block, &w);
    }

    gpu_times_t t;
    if (gpu_matmul(A, B, C, N, N, kernel, block, &t) != 0) return 3;

    gpu_occupancy_t o;
    gpu_occupancy(kernel, block, &o);
    printf(" kernel launches : %d (row slabs)   pinned host memory: %s\n", t.launches, pinned ? "yes" : "no");
    printf(" occupancy       : %.1f%% (%d blocks x %d threads / SM, %d regs/thread, %d B smem/block, limited by %s)\n",
           100.0 * o.occupancy, o.active_blocks_per_sm, o.threads_per_block,
           o.regs_per_thread, o.static_smem, o.limiter);
    printf(" kernel GFLOP/s  : %.2f\n", 2.0 * N * (double)N * N / t.kernel * 1e-9);

    char variant[48];
    snprintf(variant, sizeof variant, "%s%s", gpu_kernel_name(kernel), pinned ? "-pinned" : "");
    result_t r;
    result_init(&r, "cuda", variant, N);
    r.block   = block;
    r.t_h2d = t.h2d; r.t_kernel = t.kernel; r.t_d2h = t.d2h;
    r.t_comp  = t.kernel;
    r.t_total = t.h2d + t.kernel + t.d2h;
    r.checksum = checksum_matrix(C, N);
    r.pass = verify ? verify_result(C, N, &r.max_rel_err) : 1;
    result_print(&r);
    if (dump) {
        char tag[32];
        snprintf(tag, sizeof tag, "cuda_%s%d", gpu_kernel_name(kernel), block);
        dump_sample_rows(dump, tag, C, N);
    }
    if (pinned) { gpu_unpin(A); gpu_unpin(B); gpu_unpin(C); }
    free(A); free(B); free(C);
    return r.pass ? 0 : 2;
}
