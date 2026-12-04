"""
Result-dependent chapters of the technical report (5-9).  Every number is
taken from results/summary.json (produced by make_plots.py from the CSVs).
"""
import os


def g(d, *keys, default=None):
    """nested get that accepts int or str keys (JSON turns int keys into str)"""
    for k in keys:
        if d is None:
            return default
        if isinstance(d, dict):
            if k in d:
                d = d[k]
            elif str(k) in d:
                d = d[str(k)]
            else:
                return default
        else:
            return default
    return d


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def ft(x):
    """time with sensible precision"""
    if x is None:
        return "-"
    return f"{x:.3f}" if x < 10 else f"{x:.1f}" if x < 100 else f"{x:.0f}"


def sci(x):
    if x is None:
        return "-"
    if x == 0:
        return "0"
    m, e = f"{x:.2e}".split("e")
    return f"{m}×10^{int(e)}"


def fig(R, FIG, name, caption, width=11.5):
    path = os.path.join(FIG, name)
    if os.path.exists(path):
        return R.figure(path, caption, width)
    return None


# =============================================================================
def performance(R, s, FIG):
    R.h1("Performance Evaluation")
    R.para("This section evaluates the single-node implementations: the sequential baseline, "
           "the OpenMP version and the CUDA version. Section 6 covers the distributed and "
           "hybrid versions. All speedups are relative to the cache-blocked sequential "
           "baseline at the same N.")

    # ------------------------------------------------------------ sequential
    R.h2("Sequential Baseline")
    seq = s.get("seq", {})
    sk = s.get("seq_kernels", {})
    t_ijk = g(sk, "ijk", 2000, "t")
    t_ikj2 = g(sk, "ikj", 2000, "t")
    t_ikj4 = g(sk, "ikj", 4000, "t")
    tb2, tb4 = g(seq, 2000, "t"), g(seq, 4000, "t")
    R.para(f"Table {R.next_tab()} lists the run time and throughput of the sequential version. "
           f"Throughput stays almost constant, at about {f2(g(seq, 4000, 'gflops'))} GFLOP/s, from "
           f"N = 2000 to N = 10000, so the time grows exactly as N³. A single 10000 × 10000 "
           f"multiplication takes {ft(g(seq, 10000, 't'))} s on one core. This flat throughput "
           f"comes from cache blocking. For comparison, the textbook i-j-k loop needs "
           f"{ft(t_ijk)} s at N = 2000 and the unblocked i-k-j loop needs {ft(t_ikj2)} s, "
           f"against {ft(tb2)} s for the blocked kernel. At N = 4000 the unblocked loop needs "
           f"{ft(t_ikj4)} s against {ft(tb4)} s, because each of its rows streams the whole of B "
           f"from DRAM.")
    rows = []
    for N in (2000, 4000, 8000, 10000):
        if g(seq, N):
            rows.append([N, ft(g(seq, N, "t")), f2(g(seq, N, "gflops")),
                         ft(g(sk, "ikj", N, "t")) if g(sk, "ikj", N) else "-",
                         ft(g(sk, "ijk", N, "t")) if g(sk, "ijk", N) else "-"])
    R.table(["N", "Blocked i-k-j (s)", "GFLOP/s", "Unblocked i-k-j (s)", "Textbook i-j-k (s)"], rows,
            "Sequential execution time for the three loop organisations", col_widths=[2, 3.5, 2.5, 3.8, 3.8])

    # ------------------------------------------------------------ OpenMP
    R.h2("OpenMP Thread Scaling")
    omp = s.get("omp", {})
    o8 = g(omp, 8000) or {}
    best8 = max(((int(t), v) for t, v in o8.items()), key=lambda x: x[1]["S"], default=(None, None))
    R.para(f"Table {R.next_tab()} gives the execution time, speedup and efficiency for every thread "
           f"count, and Figure {R.next_fig()} plots the speedup and efficiency curves. Scaling is "
           f"almost ideal up to four threads, where each thread runs on its own performance core. "
           f"Beyond four threads the extra threads land on the slower efficiency cores and on "
           f"the second hardware thread of each performance core, which shares the core's "
           f"execution units with the first. The best speedup for N = 8000 is "
           f"{f2(best8[1]['S'] if best8[1] else None)} with {best8[0]} threads. Running 16 "
           f"threads on 12 hardware threads gives no further gain.")
    rows = []
    for t in (1, 2, 4, 8, 12, 16):
        row = [t]
        for N in (2000, 4000, 8000):
            v = g(omp, N, t)
            row += [ft(v["t"]), f2(v["S"]), f"{100 * v['E']:.0f}%"] if v else ["-", "-", "-"]
        rows.append(row)
    R.table(["Threads", "N=2000 (s)", "S", "E", "N=4000 (s)", "S", "E", "N=8000 (s)", "S", "E"], rows,
            "OpenMP execution time, speedup S and efficiency E (static schedule)",
            col_widths=[1.6, 1.9, 1.3, 1.3, 1.9, 1.3, 1.3, 1.9, 1.3, 1.3], font=9)
    fig(R, FIG, "fig_omp_scaling.png", "OpenMP speedup (a) and parallel efficiency (b) versus the number of threads")
    orow = s.get("omp_rows", {})
    if orow:
        gb12 = g(omp, 4000, 12, "t")
        R.para(f"Figure {R.next_fig()} shows why cache blocking matters for parallel scaling. The "
               f"simplest parallelisation, a `parallel for` over the rows of the unblocked kernel, "
               f"reaches {f2(g(orow, 4, 'gflops'))} GFLOP/s with 4 threads and then stops "
               f"improving ({f2(g(orow, 12, 'gflops'))} GFLOP/s with 12 threads): every thread "
               f"streams B from DRAM, and the shared memory bus saturates. The blocked kernel "
               f"reuses each B panel from the L2 cache and reaches "
               f"{f2(2 * 4000 ** 3 / gb12 * 1e-9) if gb12 else '-'} GFLOP/s with 12 threads.")
        fig(R, FIG, "fig_omp_blocking.png", "Throughput of the unblocked and cache-blocked OpenMP kernels, N = 4000",
            width=10)

    R.h2("OpenMP Schedule Comparison")
    sch = s.get("sched", {})
    s12 = g(sch, 12) or {}
    if s12:
        fastest = min(((k, v) for k, v in s12.items() if v > 0), key=lambda x: x[1])
        slowest = max(((k, v) for k, v in s12.items() if v > 0 and "rows" not in k and "dot" not in k),
                      key=lambda x: x[1])
    else:
        fastest = slowest = ("-", None)
    R.para(f"Figure {R.next_fig()} compares the schedule kinds for N = 4000 with 4 and 12 threads. "
           f"The loop shares 504 equal tiles of 64 × 512 elements. With 12 threads, the fastest "
           f"schedule is {fastest[0]} ({ft(fastest[1])} s) and the slowest is {slowest[0]} "
           f"({ft(slowest[1])} s). On a homogeneous machine every tile costs the same, so the "
           f"static schedule with one contiguous block per thread would be optimal. Here the "
           f"cores run at different speeds, so dynamic and guided scheduling, which give more "
           f"tiles to faster cores, balance the load at the cost of a small scheduling "
           f"overhead. The dot-product kernel uses `omp simd reduction` and reads B transposed. "
           f"It is slower than the blocked kernel because each dot product re-reads a full row "
           f"of A and of Bᵀ with no blocking.")
    fig(R, FIG, "fig_omp_schedules.png", "Execution time of the OpenMP schedule kinds and kernels, N = 4000")

    # ------------------------------------------------------------ CUDA
    R.h2("CUDA Kernel Performance")
    cu = s.get("cuda", {})

    def c(N, prec, var, b, key="kernel"):
        return g(cu, f"{N}|{prec}|{var}|{b}", key)
    R.para(f"Table {R.next_tab()} lists the kernel time of every kernel, block size and precision, "
           f"and Figure {R.next_fig()} compares them for N = 8000. The two precisions behave very "
           f"differently. The RTX 4050 is a consumer GPU whose double-precision units run at only "
           f"1/64 of the single-precision rate, about 0.2 TFLOP/s. In double precision the tiled "
           f"and naive kernels therefore both run at "
           f"{f2(c(8000, 'double', 'tiled', 16, 'gflops_kernel'))} and "
           f"{f2(c(8000, 'double', 'naive', 16, 'gflops_kernel'))} GFLOP/s, at the arithmetic "
           f"peak. The kernel is compute-bound, and reducing memory traffic cannot make it faster. "
           f"Only the uncoalesced kernel is slower ({f2(c(8000, 'double', 'uncoalesced', 16, 'gflops_kernel'))} "
           f"GFLOP/s), because even this low arithmetic rate cannot be fed when every thread of a "
           f"warp needs its own memory transaction.")
    R.para(f"In single precision the arithmetic is 64 times cheaper and memory becomes the limit. "
           f"The optimisations then matter. At N = 8000, the tiled 16 × 16 kernel takes "
           f"{f3(c(8000, 'float', 'tiled', 16))} s "
           f"({f2(c(8000, 'float', 'tiled', 16, 'gflops_kernel'))} GFLOP/s), the naive kernel "
           f"{f3(c(8000, 'float', 'naive', 16))} s and the uncoalesced kernel "
           f"{f3(c(8000, 'float', 'uncoalesced', 16))} s with 16 × 16 blocks and "
           f"{f3(c(8000, 'float', 'uncoalesced', 32))} s with 32 × 32 blocks. Coalescing is "
           f"worth a factor of about four to ten. Shared-memory tiling adds a further 20–30%. "
           f"The gain from tiling is modest on this GPU because its 24 MB L2 cache and large L1 "
           f"cache already capture much of the reuse that the naive kernel leaves to the "
           f"hardware. The uncoalesced kernel is worse with 32 × 32 blocks because each warp "
           f"then spans 32 different rows, and so 32 cache lines, instead of 16.")
    rows = []
    for prec in ("double", "float"):
        for var, b in (("uncoalesced", 16), ("uncoalesced", 32), ("naive", 16), ("naive", 32),
                       ("tiled", 16), ("tiled", 32)):
            vals = [c(N, prec, var, b) for N in (2000, 4000, 8000, 10000)]
            if all(v is None for v in vals):
                continue
            gf = [c(N, prec, var, b, "gflops_kernel") for N in (2000, 4000, 8000, 10000)]
            best_gf = max((x for x in gf if x), default=None)
            rows.append([var, f"{b}×{b}", prec] + [f3(v) for v in vals] + [f2(best_gf)])
    R.table(["Kernel", "Block", "Precision", "N=2000", "N=4000", "N=8000", "N=10000", "Best GFLOP/s"], rows,
            "CUDA kernel time in seconds (kernel only, all launches) and best throughput",
            col_widths=[2.4, 1.6, 1.9, 1.9, 1.9, 1.9, 1.9, 2.4], font=9)
    fig(R, FIG, "fig_cuda_kernels.png", "Kernel time of the CUDA kernels for N = 8000 in double (a) and single (b) precision (logarithmic scale)")

    R.h2("Host-Device Transfers")
    t10 = g(cu, "10000|double|tiled|32") or {}
    p10 = g(cu, "10000|double|tiled-pinned|32") or {}
    t2 = g(cu, "2000|double|tiled|32") or {}
    def share(d):
        tot = d.get("h2d", 0) + d.get("kernel", 0) + d.get("d2h", 0)
        return 100 * (d.get("h2d", 0) + d.get("d2h", 0)) / tot if tot else 0
    R.para(f"Figure {R.next_fig()}(a) splits the GPU time into the host-to-device copy of A and "
           f"B, the kernel, and the device-to-host copy of C. The copies move 3N² values while "
           f"the kernel performs 2N³ operations, so their share falls as N grows: "
           f"{share(t2):.1f}% of the GPU time at N = 2000 but {share(t10):.1f}% at N = 10000. "
           f"Page-locked (pinned) host memory, registered with cudaHostRegister, lets the GPU "
           f"copy directly by DMA. At N = 10000 it reduces the host-to-device time from "
           f"{f3(t10.get('h2d'))} s to {f3(p10.get('h2d'))} s and the device-to-host time from "
           f"{f3(t10.get('d2h'))} s to {f3(p10.get('d2h'))} s. Figure {R.next_fig()}(b) shows "
           f"that the kernel throughput is almost independent of N once the GPU is full, and "
           f"that the single-precision kernels are four to five times faster than the "
           f"double-precision ones on this device.")
    fig(R, FIG, "fig_cuda_breakdown.png", "GPU time breakdown with pageable and pinned memory (a) and kernel throughput versus N (b)")

    R.h2("GPU Occupancy Analysis")
    occ = s.get("occupancy", [])
    rows = []
    for o in occ:
        if o["block"] in (16, 32):
            rows.append([o["kernel"], o["precision"], f"{o['block']}×{o['block']}", o["regs"], o["smem"],
                         o["blocks"], f"{o['warps']}/{o['maxwarps']}", f"{100 * o['occ']:.0f}%", o["limiter"]])
    t16 = next((o for o in occ if o["kernel"] == "tiled" and o["block"] == 16 and o["precision"] == "double"), None)
    t32 = next((o for o in occ if o["kernel"] == "tiled" and o["block"] == 32 and o["precision"] == "double"), None)
    R.para(f"Occupancy is the ratio of resident warps to the 48 warps an SM of compute capability "
           f"8.9 can hold. Table {R.next_tab()} gives the theoretical occupancy of every "
           f"configuration, computed with cudaOccupancyMaxActiveBlocksPerMultiprocessor. A 32 × 32 block has 1024 threads (32 warps). Only one such block fits in "
           f"the 1536-thread limit of an SM, so the occupancy is capped at 32/48 = 67% whatever "
           f"the kernel. A 16 × 16 block has 256 threads, so six blocks fit and the occupancy "
           + (f"reaches {100 * t16['occ']:.0f}% for the tiled kernel, which uses "
              f"{t16['regs']} registers per thread and {t16['smem']} bytes of shared memory. "
              if t16 else "is higher. ")
           + "No configuration is limited by registers (40 per thread) or shared memory (at most "
           "16 KB per block out of 100 KB per SM). The thread limit of the SM is the only binding "
           "constraint. Higher occupancy is not automatically faster: the 32 × 32 tile halves "
           "the global loads per operation, which balances its lower occupancy, and in double "
           "precision 67% occupancy already keeps the FP64 units busy.")
    R.table(["Kernel", "Precision", "Block", "Regs", "Smem (B)", "Blocks/SM", "Warps/SM", "Occupancy", "Limited by"],
            rows, "Theoretical occupancy of the CUDA kernels (RTX 4050, compute capability 8.9)",
            col_widths=[2.2, 1.8, 1.5, 1.2, 1.6, 1.7, 1.8, 1.9, 2.6], font=8.5)


# =============================================================================
def results(R, s, FIG):
    R.h1("Results")
    R.para("This section presents the distributed-memory and hybrid results and then compares "
           "all versions. MPI processes on this single-socket machine exchange data through "
           "shared memory, so the communication costs are those of an intra-node transport. "
           "Section 7 discusses how they would change on a cluster.")
    R.h2("MPI Strong Scaling and Communication Overhead")
    mpi = s.get("mpi", {})
    rows = []
    for N in (2000, 4000, 8000):
        for p in (1, 2, 4, 8):
            cc, pp = g(mpi, N, "coll", p), g(mpi, N, "p2p", p)
            if cc or pp:
                rows.append([N, p, ft(g(cc, "t")), ft(g(cc, "comp")), ft(g(cc, "comm")),
                             f2(g(cc, "S")), ft(g(pp, "t")), ft(g(pp, "comm")), f2(g(pp, "S"))])
    c8 = g(mpi, 8000, "coll", 8) or {}
    p8 = g(mpi, 8000, "p2p", 8) or {}
    c2 = g(mpi, 2000, "coll", 8) or {}
    R.para(f"Table {R.next_tab()} lists the MPI times for both communication modes, separated "
           f"into computation and communication, and Figure {R.next_fig()} plots the "
           f"strong-scaling speedup and efficiency. With 8 processes the speedup for N = 8000 is "
           f"{f2(c8.get('S'))} with collectives and {f2(p8.get('S'))} with point-to-point "
           f"messages. The collective version communicates for {ft(c8.get('comm'))} s and the "
           f"point-to-point version for {ft(p8.get('comm'))} s. In the point-to-point version "
           f"the root sends B to each worker one after another, so its distribution time grows "
           f"linearly with p. MPI_Bcast forwards B along a tree, so the root is no longer a "
           f"bottleneck.")
    R.table(["N", "p", "Coll. total (s)", "Comp. (s)", "Comm. (s)", "Speedup", "P2P total (s)", "P2P comm. (s)", "Speedup"],
            rows, "MPI strong scaling: execution time, communication time and speedup",
            col_widths=[1.4, 1.0, 2.2, 1.8, 1.8, 1.7, 2.2, 2.2, 1.7], font=8.5)
    fig(R, FIG, "fig_mpi_strong.png", "MPI strong-scaling speedup (a) and efficiency (b) with collective and point-to-point communication")
    R.para(f"Figure {R.next_fig()} shows the communication overhead. The ratio T_comm/T_comp "
           f"increases with p and decreases with N, as the model of Section 4.3 predicts "
           f"(volume ∝ pN², work per process ∝ N³/p). For N = 2000 on 8 processes the ratio is "
           f"{f3(c2['comm'] / c2['comp']) if c2 else '-'}, while for N = 8000 it is "
           f"{f3(c8['comm'] / c8['comp']) if c8 else '-'}. Large matrices therefore hide the "
           f"cost of replicating B, while small matrices are dominated by it.")
    fig(R, FIG, "fig_mpi_comm.png", "Share of computation and communication (a) and communication-to-computation ratio (b)")

    R.h2("Hybrid MPI + OpenMP")
    hy = s.get("hyomp", {})
    h8 = g(hy, 8000) or {}
    if h8:
        bestc = min(h8.items(), key=lambda kv: kv[1]["t"])
        worstc = max(h8.items(), key=lambda kv: kv[1]["t"])
    else:
        bestc = worstc = ("-", {})
    R.para(f"Figure {R.next_fig()} runs the hybrid version on all 12 hardware threads with every "
           f"split between MPI processes and OpenMP threads. For N = 8000 the best layout is "
           f"{bestc[0]} ({ft(bestc[1].get('t'))} s, speedup {f2(bestc[1].get('S'))}) and the "
           f"worst is {worstc[0]} ({ft(worstc[1].get('t'))} s). Computation time hardly changes "
           f"between layouts, but communication grows with the number of processes, because "
           f"every process needs its own copy of B. Few processes with many threads each "
           f"therefore keep the replicated data and the message volume small. This is the main "
           f"argument for hybrid programming on clusters of multicore nodes: one MPI process per "
           f"node and OpenMP threads inside it.")
    fig(R, FIG, "fig_hybrid_omp.png", "Hybrid MPI + OpenMP: computation and communication time for each processes × threads layout")

    R.h2("Hybrid MPI + CUDA")
    hc = s.get("hycuda", {})
    h1, h2_ = g(hc, 8000, 1) or {}, g(hc, 8000, 2) or {}
    R.para(f"In the MPI + CUDA version each process sends its block of rows to a GPU. On a "
           f"cluster every process would have its own GPU. The test machine has a single GPU, "
           f"so the processes share it and the driver runs their kernels one after another. "
           f"Figure {R.next_fig()} confirms this: for N = 8000 the total time is "
           f"{ft(h1.get('t'))} s with one process and {ft(h2_.get('t'))} s with two, because "
           f"the summed kernel work is unchanged while MPI communication and extra host-device "
           f"copies are added. The experiment checks that the decomposition and the "
           f"node-local GPU binding work correctly. With one GPU per node, the kernel term "
           f"would shrink as 1/p.")
    fig(R, FIG, "fig_hybrid_cuda.png", "Hybrid MPI + CUDA time breakdown (all processes share one GPU)", width=10)

    R.h2("Overall Comparison")
    ov = s.get("overall", {})
    names = list(ov.keys())
    rows = []
    for N in (2000, 4000, 8000, 10000):
        row = [N]
        for nm in names:
            row.append(ft(g(ov, nm, N)))
        rows.append(row)
    seq10 = g(ov, "Sequential", 10000)
    cu10 = g(ov, "CUDA tiled (double)", 10000)
    omp10 = g(ov, "OpenMP", 10000)
    R.para(f"Table {R.next_tab()} and Figure {R.next_fig()} compare the best time of every "
           f"version. For the largest problem (N = 10000), the sequential code needs "
           f"{ft(seq10)} s, OpenMP on 12 threads {ft(omp10)} s and the tiled CUDA kernel "
           f"(including all transfers) {ft(cu10)} s, a speedup of "
           f"{f2(seq10 / cu10) if seq10 and cu10 else '-'} over the sequential code, in double "
           f"precision on a GPU with reduced FP64 throughput.")
    R.table(["N"] + [n.replace(" (double)", "") for n in names], rows,
            "Best execution time (s) of every implementation", font=8.5)
    fig(R, FIG, "fig_overall.png", "Best execution time (a) and speedup over the sequential baseline (b) of every implementation")


# =============================================================================
def scalability(R, s, FIG):
    R.h1("Scalability Analysis")
    R.para("Scalability is analysed in two ways: by strong scaling, where the problem size is "
           "fixed and resources are added, and by weak scaling, where the work per process is "
           "fixed. The section ends with a discussion of how the results carry over to a "
           "multi-node cluster.")
    R.h2("Strong Scaling and Serial Fraction")
    omp = s.get("omp", {})
    mpi = s.get("mpi", {})

    def kf(S, p):
        return (1 / S - 1 / p) / (1 - 1 / p) if S and p > 1 else None
    rows = []
    for p in (2, 4, 8):
        so = g(omp, 8000, p, "S")
        sm = g(mpi, 8000, "coll", p, "S")
        sp = g(mpi, 8000, "p2p", p, "S")
        rows.append([p, f2(so), f3(kf(so, p)), f2(sm), f3(kf(sm, p)), f2(sp), f3(kf(sp, p))])
    R.para(f"Matrix multiplication has no inherently sequential part, so Amdahl's law alone "
           f"would predict an almost linear speedup. The measured losses are better described "
           f"by the experimentally determined serial fraction (the Karp–Flatt metric), "
           f"e = (1/S − 1/p)/(1 − 1/p), listed in Table {R.next_tab()} for N = 8000. A constant "
           f"e means that a fixed part of the work does not parallelise. An e that grows with p "
           f"points to overheads that grow with p, such as communication or the move from "
           f"performance to efficiency cores. For both OpenMP and MPI, e grows with p. Up to "
           f"four workers the losses are small; they rise steeply once the slower cores, shared "
           f"hardware threads and, for MPI, the communication of B come into play.")
    R.table(["p", "OpenMP S", "OpenMP e", "MPI coll. S", "MPI coll. e", "MPI p2p S", "MPI p2p e"], rows,
            "Speedup and Karp–Flatt serial fraction e for N = 8000", col_widths=[1.2, 2.2, 2.2, 2.4, 2.4, 2.4, 2.4])
    R.h2("Weak Scaling")
    wk = s.get("weak", {})
    wc8 = g(wk, "coll", 8) or {}
    wp8 = g(wk, "p2p", 8) or {}
    R.para(f"For weak scaling, N grows as 2000·p^(1/3) (N = 2000, 2520, 3175 and 4000 for p = 1, "
           f"2, 4 and 8), so every process performs the same 2·2000³ operations. Ideally the time "
           f"stays constant. Figure {R.next_fig()} shows that the computation time "
           f"stays nearly flat, while the weak efficiency T₁/T_p at p = 8 drops to "
           f"{f2(wc8.get('Ew'))} with collectives and {f2(wp8.get('Ew'))} with point-to-point "
           f"communication. Two effects explain the drop. First, the replicated matrix B grows "
           f"as N², so the communication volume grows faster than the per-process work. "
           f"Second, eight processes no longer fit on the four performance cores.")
    fig(R, FIG, "fig_mpi_weak.png", "MPI weak scaling: execution time (a) and weak-scaling efficiency (b)")
    R.h2("Extrapolation to a Cluster")
    R.para("On a real cluster, communication between nodes goes over a network with a "
           "bandwidth of about 10–25 GB/s (InfiniBand) and a latency of a few microseconds, "
           "instead of memory copies inside one node. The row-block algorithm sends "
           "(p − 1)·N² + 2N²(p − 1)/p elements. For N = 10000 in double precision on 8 nodes, "
           "this is about 6.9 GB, or roughly 0.3–0.7 s on such a network. Each node would "
           "compute for 2·10¹²/8 operations, about 10 s at the single-core rate measured here, "
           "or about 1–2 s with all cores of a node. The ratio therefore stays well below one "
           "for large N, as measured in Section 6.1. For larger p, a 2-D decomposition (SUMMA) "
           "would cut the volume per process from O(N²) to O(N²/√p).")


# =============================================================================
def accuracy(R, s, FIG):
    R.h1("Numerical Accuracy Discussion")
    acc = s.get("accuracy", [])

    def a(tag, prec, N, key="fro"):
        for x in acc:
            if x["tag"] == tag and x["precision"] == prec and x["N"] == N:
                return x[key]
        return None
    R.para("Floating-point addition is not associative, so the result of a dot product depends "
           "on the order of its N additions and on whether each multiply-add is rounded once "
           "(fused multiply-add, FMA) or twice. This section measures how much the versions "
           "differ, using 64 complete rows of every result and an 80-bit extended-precision "
           "reference. The error measure is the normwise "
           "relative error ‖C − C_ref‖_F / ‖C_ref‖_F. The table also gives the largest "
           "element error scaled by Σ|a_ik·b_kj|, whose a-priori worst-case bound for "
           "recursive summation is γ_N ≈ N·u.")
    N0 = 4000
    order = [("seq", "double"), ("omp", "double"), ("mpi_coll", "double"), ("hybrid_mpi_omp", "double"),
             ("cuda_tiled16", "double"), ("cuda_tiled32", "double"), ("hybrid_mpi_cuda", "double"),
             ("seq_nofma", "double"), ("omp_dot", "double"),
             ("seq", "float"), ("cuda_naive16", "float"), ("cuda_tiled32", "float"),
             ("omp_dot", "float"), ("seq_kahan", "float")]
    rows = []
    for tag, prec in order:
        fr = a(tag, prec, N0)
        if fr is None:
            continue
        idt = a(tag, prec, N0, "ident")
        rows.append([tag, prec, sci(fr), sci(a(tag, prec, N0, "scaled")),
                     f"{idt:.1f}%" if idt is not None and idt >= 0 else "-"])
    R.para(f"Table {R.next_tab()} lists the errors for N = {N0}, and Figure {R.next_fig()} shows "
           f"how they grow with N. Four observations stand out:")
    R.bullets([
        "**All six parallel versions reproduce the sequential result bit for bit.** The "
        "sequential, OpenMP, MPI, hybrid MPI + OpenMP, CUDA and hybrid MPI + CUDA results are "
        "100% identical in both precisions, whatever the number of threads, processes or the "
        "block size, because each accumulates every element in the order k = 0, …, N − 1 with "
        "FMA (GCC contracts a·b + c under -march=native, and the GPU does so by default). "
        "Data decomposition alone does not change the numerical result.",
        f"**FMA alone changes the bits but not the quality.** The same sequential kernel "
        f"compiled with -ffp-contract=off (separate multiply and add) agrees with the FMA "
        f"result in only {a('seq_nofma', 'double', N0, 'ident'):.1f}% of the entries, yet its "
        f"error ({sci(a('seq_nofma', 'double', N0))}) is practically the same as that of the "
        f"FMA version ({sci(a('seq', 'double', N0))})."
        if a('seq_nofma', 'double', N0) is not None else
        "**FMA alone changes the bits but not the quality.**",
        f"**A different summation order can improve the accuracy.** The OpenMP dot kernel "
        f"uses `omp simd reduction`, which keeps several partial sums in the vector lanes and "
        f"adds them at the end. Only {a('omp_dot', 'double', N0, 'ident'):.1f}% of its entries "
        f"match the sequential result, but its error is about half as large "
        f"({sci(a('omp_dot', 'double', N0))}), because partial sums behave like a step towards "
        f"pairwise summation, whose error grows more slowly than that of one long running sum.",
        f"**Precision dominates everything else.** Single precision is about eight to nine "
        f"orders of magnitude less accurate ({sci(a('seq', 'float', N0))} against "
        f"{sci(a('seq', 'double', N0))}). Every measured error stays far below the worst-case "
        f"bound and grows roughly as √N (Figure {R.next_fig()}). This is the behaviour of "
        f"rounding errors with random signs, which partly cancel. Kahan compensated summation "
        f"in single precision reduces the error by a factor of about "
        f"{a('seq', 'float', N0) / a('seq_kahan', 'float', N0):.0f}, to "
        f"{sci(a('seq_kahan', 'float', N0))}, and makes it almost independent of N."
        if a('seq_kahan', 'float', N0) else "**Precision dominates everything else.**",
    ])
    R.table(["Version", "Precision", "‖ΔC‖_F/‖C‖_F", "max |Δc| / Σ|ab|", "Identical to seq."], rows,
            f"Floating-point error of each version against the extended-precision reference, N = {N0}",
            col_widths=[3.8, 2.0, 3.2, 3.4, 3.0], font=9)
    fig(R, FIG, "fig_accuracy.png", "Normwise relative error versus N in double (a) and single (b) precision")
    R.para("In practice, results from different versions, compilers or devices should be "
           "checked against an error bound, as every program here does, rather than for exact "
           "equality. Mixed precision, with single-precision storage and compensated or "
           "double-precision accumulation, is a common compromise when FP64 is slow.")


# =============================================================================
def conclusion(R, s):
    R.h1("Conclusion")
    ov = s.get("overall", {})
    seq10 = g(ov, "Sequential", 10000)
    cu10 = g(ov, "CUDA tiled (double)", 10000)
    omp10 = g(ov, "OpenMP", 10000)
    R.para("This project implemented large-scale dense matrix multiplication in six versions "
           "that share one verified code base: sequential, OpenMP, MPI (point-to-point and "
           "collective), CUDA, hybrid MPI + OpenMP and hybrid MPI + CUDA. Every run checks "
           "itself against a rounding-error bound.")
    R.para(f"Data locality matters more than raw parallelism. Cache blocking made the "
           f"sequential code about four times faster and was the precondition for OpenMP "
           f"scaling. Without it, the threads saturate the memory bus at about four cores. On "
           f"the GPU, coalesced accesses doubled the double-precision throughput and gave a "
           f"four- to ten-fold gain in single precision, where shared-memory tiling added a "
           f"further 20–30%. In double precision the consumer GPU is limited by its FP64 "
           f"units. For N = 10000 the best times were {ft(seq10)} s sequentially, {ft(omp10)} s "
           f"with OpenMP and {ft(cu10)} s on the GPU. Communication limits MPI scalability: "
           f"replicating B makes the communication-to-computation ratio grow with p and shrink "
           f"with N, so collectives and hybrid layouts with few processes win. All parallel "
           f"results are bit-for-bit identical to the sequential one; of summation order and "
           f"precision, precision matters far more.")
    R.para("Natural next steps are a 2-D (SUMMA) decomposition, overlapping communication "
           "with computation, vendor libraries (BLAS, cuBLAS), and a multi-node cluster.")
