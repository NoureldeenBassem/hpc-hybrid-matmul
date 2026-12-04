"""
Static (result-independent) chapters of the technical report:
1. Introduction, 2. Background, 3. Methodology, 4. Parallel Design.
"""


def introduction(R):
    R.h1("Introduction")
    R.para("Dense matrix multiplication, C = A × B, is the core of many scientific and engineering "
           "codes. Linear solvers, simulations, signal processing and deep learning all spend most "
           "of their time in it. For two N × N matrices it needs 2N³ floating-point operations but "
           "only touches 3N² values. This high ratio of arithmetic to data makes it a good test "
           "for parallel computers: a well-designed program should keep every core or GPU thread "
           "busy, while a poorly designed one is held back by memory traffic or communication. "
           "For N = 10000 one multiplication is two trillion operations, which takes minutes on "
           "a single core.")
    R.para("This project designs, implements and evaluates five versions of the same computation, "
           "following the term-project requirements. The versions are a sequential C baseline, an "
           "OpenMP shared-memory version, an MPI distributed-memory version, a CUDA GPU version "
           "with shared-memory tiling, and two hybrid versions (MPI + OpenMP and MPI + CUDA). All "
           "versions share one code base. They multiply bit-identical input matrices and check "
           "their own results against a higher-precision reference, so the performance numbers "
           "always belong to correct programs.")
    R.para("Section 2 reviews the programming models, Sections 3 and 4 give the methodology "
           "and design, Sections 5 to 7 the performance, results and scalability, Section 8 "
           "the floating-point accuracy, and Section 9 concludes.")


def background(R):
    R.h1("Background")
    R.para("Parallel computers fall into two main memory organisations. In shared-memory "
           "systems, all cores read and write one address space. In distributed-memory systems, "
           "every node has private memory and nodes cooperate by exchanging messages. GPUs add a "
           "third, massively parallel level inside a node. The three programming models used "
           "here target these levels.")
    R.h2("Message Passing Interface (MPI)")
    R.para("MPI is the standard library for distributed-memory programming. A program runs as a "
           "set of processes that share no variables. Each process learns its identity with "
           "MPI_Comm_rank and the size of the job with MPI_Comm_size, and all data exchange is "
           "explicit. Point-to-point communication (MPI_Send and MPI_Recv) moves a message "
           "between two ranks, matched by source, tag and communicator. Collective operations "
           "(MPI_Bcast, MPI_Scatterv, MPI_Gatherv, MPI_Reduce) involve every process of a "
           "communicator and are implemented internally with tree or pipeline algorithms. "
           "MPI_Wtime provides the wall-clock timer used for all MPI measurements in this work. "
           "Because data must be copied between address spaces, the main costs of an MPI program "
           "are message latency, bandwidth and load imbalance.")
    R.h2("OpenMP")
    R.para("OpenMP is a directive-based API for shared-memory multithreading in C, C++ and "
           "Fortran. It follows the fork-join model. The master thread runs sequentially until "
           "it reaches a parallel region, forks a team of threads, and joins them at the "
           "implicit barrier at the end of the region. The work-sharing directive "
           "`#pragma omp for` splits loop iterations among the threads, and the schedule clause "
           "controls how: static gives fixed chunks, dynamic hands chunks out on request, guided "
           "uses chunks of decreasing size, and runtime defers the choice to OMP_SCHEDULE or "
           "omp_set_schedule. Data-sharing clauses (shared, private, firstprivate) decide what "
           "each thread sees, and the reduction clause gives every thread a private copy of an "
           "accumulator and combines the copies at the end. These features avoid race conditions "
           "without explicit locks.")
    R.h2("CUDA")
    R.para("CUDA is NVIDIA's platform for general-purpose GPU programming. A program has host "
           "code, which runs on the CPU, and device code (kernels marked __global__), which the "
           "GPU runs with thousands of threads in parallel. Threads are grouped into blocks and "
           "blocks into a grid. Each thread finds its data from blockIdx, blockDim and threadIdx. "
           "Host and device memories are separate, so data is moved explicitly with cudaMemcpy. "
           "The device memory hierarchy has a large but slow global memory, a small and fast "
           "on-chip shared memory per block, and registers per thread. Shared memory lets the "
           "threads of a block cooperate after a __syncthreads() barrier. Performance depends "
           "on three things: (i) enough resident warps to hide memory latency (occupancy), "
           "(ii) coalesced global accesses, where the 32 threads of a warp read consecutive "
           "addresses, and (iii) reusing data from shared memory instead of global memory.")
    R.h2("Performance Metrics")
    R.para("Let T_seq be the time of the sequential baseline and T_p the time of a parallel "
           "version on p processing elements (threads, processes or cores). This report uses "
           "the standard definitions below. For weak scaling, the problem size grows with p so "
           "that the work per processing element stays constant. Because the work is 2N³, "
           "constant work per process means N grows as p^(1/3).")
    R.equation("S(p) = T_seq / T_p ,    E(p) = S(p) / p ,    E_weak(p) = T_1(N₀) / T_p(N₀·p^(1/3))")
    R.para("Throughput is reported as GFLOP/s = 2N³ / (t · 10⁹). For MPI, the "
           "communication-to-computation ratio T_comm / T_comp measures the communication "
           "overhead. For CUDA, the theoretical occupancy is the number of active warps per "
           "streaming multiprocessor (SM) divided by the hardware maximum.")


def methodology(R, sysinfo):
    R.h1("Methodology")
    R.para("This section describes the platform, how the input matrices are produced, how "
           "every run is timed and verified, and which experiments are run.")
    R.h2("Experimental Platform")
    R.para("All measurements were taken on one laptop, described in Table "
           f"{R.next_tab()}. The programs ran under Ubuntu Linux in WSL 2 on Windows 11, so "
           "Linux tools, Open MPI and the CUDA toolkit could be used directly. The machine has a "
           "single CPU socket, so the MPI processes communicate through shared memory instead "
           "of a network. Section 7 discusses what this means for a real cluster.")
    R.table(["Component", "Specification"], sysinfo, "Hardware and software of the test platform",
            col_widths=[4.5, 11.5])
    R.h2("Input Data and Precision")
    R.para("Reading two 800 MB matrices from disk would dominate the run time. Every element is "
           "therefore computed with a 64-bit integer hash (splitmix64) of the matrix identifier "
           "and its row and column indices, scaled to [-1, 1). Any process, thread or GPU can "
           "produce any element on its own, and every version multiplies exactly the same "
           "matrices. The programs use double precision (64-bit IEEE-754) by default. Compiling "
           "with -DUSE_FLOAT gives single-precision (32-bit) builds, which are used in the "
           "accuracy study. All matrices are stored row-major in contiguous 64-byte-aligned 1-D "
           "arrays.")
    R.h2("Timing and Verification")
    R.para("Only the multiplication is timed, not the matrix generation. The timers are "
           "clock_gettime or omp_get_wtime for the shared-memory codes and MPI_Wtime for the "
           "MPI codes. In the MPI codes, barriers separate the distribution, computation and "
           "gathering phases so each can be timed on its own. CUDA events measure the "
           "host-to-device copy, the kernel and the device-to-host copy separately. Every "
           "configuration with N ≤ 4000 was repeated three times and the shortest time kept; "
           "larger runs were run once.")
    R.para("Every program checks its own result before reporting. It recomputes 48 entries of "
           "C, including the four corners, in 80-bit long double directly from the generator. "
           "Each entry must satisfy the classical forward error bound of a dot product, "
           "|ĉ − c| ≤ (N + 2)·u·Σ|a_ik·b_kj|, where u is the unit roundoff. An indexing, "
           "decomposition or communication error is as large as the entries themselves, so it "
           "cannot pass. Every reported run passed. A separate tool (compare_accuracy) analyses 64 complete sampled rows for "
           "the accuracy study in Section 8.")
    R.h2("Experimental Design")
    R.para("The experiments follow the example setup in the project description, extended "
           "upwards to show the very large case:")
    R.bullets([
        "Matrix sizes N = 2000, 4000, 8000 and 10000 (the largest has 10⁸ elements per matrix "
        "and needs 2·10¹² floating-point operations).",
        "OpenMP threads 1, 2, 4, 8, 12 and 16. The CPU has 12 hardware threads, so 16 "
        "deliberately oversubscribes it. The schedules compared are static, static with "
        "chunk 1 and 64, dynamic with chunk 1 and 16, and guided.",
        "MPI processes 1, 2, 4 and 8, in both point-to-point and collective modes, for "
        "strong scaling, and for weak scaling with N = 2000·p^(1/3).",
        "CUDA block sizes 16×16 and 32×32 for the naive, uncoalesced and tiled kernels, in "
        "double and single precision, with pageable and pinned host memory.",
        "Hybrid MPI + OpenMP with every split of the 12 hardware threads into "
        "processes × threads, and hybrid MPI + CUDA with 1, 2 and 4 processes.",
    ])


def design(R):
    R.h1("Parallel Design")
    R.para("All versions share src/common.h, which contains the precision switch, the "
           "generator, the verification code and the sequential kernel. Each version therefore "
           "differs from the baseline only in how the work is divided. This section explains "
           "these design decisions.")
    R.h2("Sequential Baseline")
    R.para("The textbook i-j-k loop reads B down a column, with a stride of N elements. Every "
           "access then touches a new cache line, and for large N it misses the cache. The "
           "i-k-j order fixes the stride: the innermost loop walks along one row of B and one "
           "row of C with unit stride, and the compiler vectorises it with AVX2 fused "
           "multiply-add instructions, but every row of C still streams all of B from memory, "
           "so for large N the loop is bandwidth-bound. The baseline therefore uses a cache-blocked version of the i-k-j loop, "
           "shown below. C is split into tiles of 64 × 512 elements. For each tile, k is "
           "processed in panels of 128, so the 128 × 512 panel of B (512 KB) stays in the L2 "
           "cache and is reused by all 64 rows of the tile, which cuts memory traffic for B "
           "by a factor of 64. The panels are visited in increasing order, so every C[i][j] "
           "still accumulates its terms in the order k = 0, …, N−1, and the blocked kernel "
           "gives bit-identical results to the plain loop. The plain i-k-j, textbook i-j-k and Kahan-compensated "
           "loops are kept as options for comparison.")
    R.code("""
for (kk = 0; kk < N; kk += 128)                  /* k-panel: B panel stays in L2  */
    for (i = i0; i < i0 + 64; i++)               /* 64 rows reuse the same panel  */
        for (k = kk; k < kk + 128; k++) {
            a_ik = A[i][k];                      /* kept in a register            */
            for (j = j0; j < j0 + 512; j++)      /* unit stride: vectorised (FMA) */
                C[i][j] += a_ik * B[k][j];
        }""")
    R.h2("OpenMP Version")
    R.para("The tiles of C are independent, so the two tile loops are fused into one "
           "iteration space with `#pragma omp parallel for collapse(2) schedule(runtime)`. "
           "This space holds 504 tiles for N = 4000, enough to balance the load. Each thread "
           "writes only its own tiles of C and only reads A and B, so there are no data races "
           "and no synchronisation other than the implicit barrier at the end of the loop. "
           "The schedule kind and chunk size are set with omp_set_schedule from the command "
           "line, so one binary compares static, dynamic and guided scheduling. Two further "
           "kernels are available for comparison. The first (-k rows) is the simplest "
           "possible parallelisation: a `parallel for` over the rows of the unblocked i-k-j "
           "loop. The second (-k dot) transposes B in parallel and computes every C[i][j] as "
           "a dot product with `#pragma omp simd reduction(+:sum)`. A thread-level "
           "`reduction(+:fro)` also computes the Frobenius norm of the result.")
    R.h2("MPI Version")
    R.para("The MPI version uses a one-dimensional row-block domain decomposition, which "
           "extends the matrix example of the MPI lecture. Rank r owns rows [off_r, off_r + "
           "rows_r) of A and C and needs all of B. When p does not divide N, the first N mod p "
           "ranks receive one extra row, so the load differs by at most one row. Rank 0 "
           "generates the matrices and runs the three phases below. The point-to-point mode "
           "(-m p2p) reproduces the lecture pattern, where the root loops over the workers "
           "with MPI_Send. The collective mode (-m coll) uses MPI_Bcast, MPI_Scatterv and "
           "MPI_Gatherv, which the library implements with logarithmic-depth trees. Every rank "
           "multiplies its rows with the same cache-blocked kernel. Finally, "
           "MPI_Reduce with MPI_MAX and MPI_MIN collects the slowest and fastest computation "
           "times to measure load imbalance.")
    R.code("""
MPI_Bcast   (B, N*N, MPI_DOUBLE, 0, comm);                        /* phase 1 */
MPI_Scatterv(A, cnt, disp, MPI_DOUBLE, A_loc, cnt[rank], ..., 0, comm);
matmul_rows_blocked(A_loc, B, C_loc, rows[rank], N);             /* phase 2 */
MPI_Gatherv (C_loc, cnt[rank], ..., C, cnt, disp, MPI_DOUBLE, 0, comm); /* 3 */""")
    R.para("Each process needs its own copy of B, so the communication volume is "
           "(p − 1)·N² + 2·N²·(p − 1)/p elements, while the computation per process is 2N³/p. "
           "The communication-to-computation ratio therefore grows roughly in proportion to "
           "p²/N. This simple model is compared with the measurements in Section 7.")
    R.h2("CUDA Version")
    R.para("The CUDA version launches a two-dimensional grid of two-dimensional blocks, one "
           "thread per element of C. Three kernels were written to isolate the effect of each "
           "optimisation:")
    R.bullets([
        "**naive** maps threadIdx.x to the column. The 32 threads of a warp read 32 "
        "consecutive elements of B and write 32 consecutive elements of C (coalesced), while "
        "A[row][k] is a broadcast. Every operand still comes from global memory.",
        "**uncoalesced** does the same arithmetic but maps threadIdx.x to the row. "
        "Neighbouring threads then access addresses N elements apart, and every thread needs "
        "its own memory transaction.",
        "**tiled** is the shared-memory version. Each block computes a TILE × TILE tile of C. "
        "For each step along k, the threads load one tile of A and one tile of B into "
        "__shared__ arrays with coalesced loads, synchronise, and perform TILE multiply-adds "
        "from on-chip memory. Each global value is then reused TILE times, which divides the "
        "global-memory traffic by TILE. Out-of-range elements are padded with zeros, so any "
        "N is supported.",
    ])
    R.code("""
for (t = 0; t < N; t += TILE) {
    As[ty][tx] = A[row][t + tx];      /* coalesced load into shared memory */
    Bs[ty][tx] = B[t + ty][col];
    __syncthreads();                  /* tile complete before it is used   */
    for (k = 0; k < TILE; k++) sum += As[ty][k] * Bs[k][tx];
    __syncthreads();                  /* everyone done before overwrite    */
}
C[row][col] = sum;""")
    R.para("Under WSL the GPU is driven by the Windows display driver, which stops any kernel "
           "that runs longer than about two seconds (the TDR watchdog), so the launcher splits C "
           "into horizontal slabs of about 4·10¹⁰ operations, one kernel per slab; the kernel "
           "time covers all launches. A warm-up kernel runs before timing.")
    R.h2("Hybrid Versions")
    R.para("The MPI + OpenMP version keeps the row-block MPI decomposition across nodes. Inside "
           "each process, a `parallel for collapse(2)` shares the tiles of that process's rows "
           "among OpenMP threads. "
           "MPI is initialised with MPI_Init_thread(MPI_THREAD_FUNNELED), because only the "
           "master thread calls MPI, always outside parallel regions. On a cluster the natural "
           "layout is one process per node (or per socket) with one thread per core. The "
           "experiments run every split of the 12 hardware threads, from 1 × 12 to 12 × 1. "
           "The MPI + CUDA version computes each process's block with the tiled kernel on a "
           "GPU of its node. The processes on a node are numbered with MPI_Comm_split_type "
           "(MPI_COMM_TYPE_SHARED), and node-local rank r uses GPU r mod (number of GPUs), so "
           "one process per node gets one GPU per node.")
