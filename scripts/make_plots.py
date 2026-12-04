#!/usr/bin/env python3
"""
make_plots.py - turns results/*.csv into the figures and tables of the report.

    python scripts/make_plots.py            (run from the project root)

Outputs
    report/figures/*.png      figures used in the report
    results/summary.json      every number quoted in the report tables
For every configuration the MINIMUM time over the repetitions is used
(the least-perturbed run on a laptop that also runs other software).
"""
import csv, json, os, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True,
    "grid.alpha": 0.3, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})
COL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]


def load(name):
    path = os.path.join(RES, name + ".csv")
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("N", "procs", "threads", "block", "pass"):
                r[k] = int(r[k])
            for k in ("t_total", "t_comp", "t_comm", "t_h2d", "t_kernel", "t_d2h",
                      "gflops", "max_rel_err"):
                r[k] = float(r[k])
            rows.append(r)
    return rows


def best(rows, key):
    """min t_total per key(row) -> row"""
    out = {}
    for r in rows:
        k = key(r)
        if k not in out or r["t_total"] < out[k]["t_total"]:
            out[k] = r
    return out


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("  figure", name)


summary = {}
seq = best(load("seq"), lambda r: r["N"])
T_seq = {N: r["t_total"] for N, r in seq.items()}
summary["seq"] = {N: {"t": r["t_total"], "gflops": r["gflops"]} for N, r in seq.items()}
# other sequential kernels (ijk, unblocked ikj) -> summary["seq_kernels"][variant][N]
sk = load("seq_kernels")
summary["seq_kernels"] = {}
for r in sk:
    d = summary["seq_kernels"].setdefault(r["variant"], {})
    if r["N"] not in d or r["t_total"] < d[r["N"]]["t"]:
        d[r["N"]] = {"t": r["t_total"], "gflops": r["gflops"]}
all_rows = []

# ---------------------------------------------------------------- OpenMP scaling
omp = load("omp")
all_rows += omp
if omp:
    b = best(omp, lambda r: (r["N"], r["threads"]))
    Ns = sorted({k[0] for k in b if k[0] in T_seq and k[0] <= 8000})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    summary["omp"] = {}
    for c, N in zip(COL, Ns):
        Ts = sorted(t for (n, t) in b if n == N)
        S = [T_seq[N] / b[(N, t)]["t_total"] for t in Ts]
        E = [s / t for s, t in zip(S, Ts)]
        ax[0].plot(Ts, S, "o-", color=c, label=f"N = {N}")
        ax[1].plot(Ts, E, "o-", color=c, label=f"N = {N}")
        summary["omp"][N] = {t: {"t": b[(N, t)]["t_total"], "S": s, "E": e} for t, s, e in zip(Ts, S, E)}
    Tmax = max(t for (_, t) in b)
    ax[0].plot([1, Tmax], [1, Tmax], "k--", lw=1, label="ideal")
    ax[0].axvline(8, color="grey", ls=":", lw=1); ax[0].axvline(12, color="grey", ls=":", lw=1)
    ax[0].set(xlabel="OpenMP threads", ylabel="Speedup  $T_{seq}/T_p$", title="(a) Speedup")
    ax[1].axhline(1, color="k", ls="--", lw=1)
    ax[1].set(xlabel="OpenMP threads", ylabel="Efficiency  $S/p$", title="(b) Efficiency", ylim=(0, 1.15))
    for a in ax:
        a.set_xticks([1, 2, 4, 8, 12, 16]); a.legend(fontsize=8)
    save(fig, "fig_omp_scaling.png")
    # unblocked row-parallel kernel (memory-bandwidth wall), N = 4000
    orow = best(load("omp_rows"), lambda r: r["threads"])
    if orow:
        summary["omp_rows"] = {t: {"t": r["t_total"], "gflops": r["gflops"]} for t, r in orow.items()}
        Nr = next(iter(orow.values()))["N"]
        if Nr in {k[0] for k in b}:
            fig, ax = plt.subplots(figsize=(6.2, 3.4))
            Ts = sorted(orow)
            ax.plot(Ts, [orow[t]["gflops"] for t in Ts], "s--", color=COL[3], label="unblocked rows (parallel for)")
            Tb = sorted(t for (n, t) in b if n == Nr and t in Ts)
            ax.plot(Tb, [b[(Nr, t)]["gflops"] for t in Tb], "o-", color=COL[0], label="cache-blocked tiles (collapse(2))")
            ax.set(xlabel="OpenMP threads", ylabel="GFLOP/s", title=f"Effect of cache blocking, N = {Nr}")
            ax.set_xticks(Ts); ax.legend(fontsize=8)
            save(fig, "fig_omp_blocking.png")
    big = [r for r in omp if r["N"] == 10000]
    if big:
        summary["omp10000"] = min(r["t_total"] for r in big)

# ---------------------------------------------------------------- schedules
sch = load("sched")
all_rows += sch
if sch:
    b = best(sch, lambda r: (r["threads"], r["variant"]))
    order = ["blocked-static-0", "blocked-static-1", "blocked-static-64", "blocked-dynamic-1",
             "blocked-dynamic-16", "blocked-guided-0", "dot-static-0", "rows-static-0"]
    labels = ["static", "static,1", "static,64", "dynamic,1", "dynamic,16", "guided",
              "dot kernel\nsimd reduction", "unblocked\nrows"]
    Ts = sorted({t for t, _ in b})
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.8 / len(Ts)
    summary["sched"] = {}
    N = sch[0]["N"]
    for i, t in enumerate(Ts):
        vals = [b[(t, v)]["t_total"] if (t, v) in b else 0 for v in order]
        xs = [x + (i - (len(Ts) - 1) / 2) * w for x in range(len(order))]
        ax.bar(xs, vals, w, label=f"{t} threads", color=COL[i])
        for x, v in zip(xs, vals):
            ax.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
        summary["sched"][t] = {lab.replace("\n", " "): v for lab, v in zip(labels, vals)}
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, fontsize=8)
    ax.set(ylabel="Time (s)", title=f"OpenMP schedule comparison, N = {N}")
    ax.legend()
    save(fig, "fig_omp_schedules.png")

# ---------------------------------------------------------------- MPI strong scaling
mpi = load("mpi")
all_rows += mpi
if mpi:
    b = best(mpi, lambda r: (r["N"], r["variant"], r["procs"]))
    Ns = sorted({k[0] for k in b})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    summary["mpi"] = {}
    for c, N in zip(COL, Ns):
        for mode, ls in (("coll", "-"), ("p2p", "--")):
            Ps = sorted(p for (n, m, p) in b if n == N and m == mode)
            if not Ps:
                continue
            S = [T_seq[N] / b[(N, mode, p)]["t_total"] for p in Ps]
            E = [s / p for s, p in zip(S, Ps)]
            ax[0].plot(Ps, S, "o" + ls, color=c, label=f"N={N} {mode}")
            ax[1].plot(Ps, E, "o" + ls, color=c, label=f"N={N} {mode}")
            for p, s, e in zip(Ps, S, E):
                r = b[(N, mode, p)]
                summary["mpi"].setdefault(N, {}).setdefault(mode, {})[p] = {
                    "t": r["t_total"], "comp": r["t_comp"], "comm": r["t_comm"], "S": s, "E": e}
    ax[0].plot([1, 8], [1, 8], "k:", lw=1, label="ideal")
    ax[0].set(xlabel="MPI processes", ylabel="Speedup", title="(a) Strong-scaling speedup")
    ax[1].axhline(1, color="k", ls=":", lw=1)
    ax[1].set(xlabel="MPI processes", ylabel="Efficiency", title="(b) Strong-scaling efficiency", ylim=(0, 1.15))
    for a in ax:
        a.set_xticks([1, 2, 4, 8]); a.legend(fontsize=7, ncol=2)
    save(fig, "fig_mpi_strong.png")

    # communication vs computation (collective mode)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    labels, comp, comm, ratio = [], [], [], {}
    for N in Ns:
        for p in (2, 4, 8):
            if (N, "coll", p) in b:
                r = b[(N, "coll", p)]
                labels.append(f"{N}\np={p}"); comp.append(r["t_comp"]); comm.append(r["t_comm"])
    x = range(len(labels))
    tot = [a + c for a, c in zip(comp, comm)]
    ax[0].bar(x, [100 * a / t for a, t in zip(comp, tot)], color=COL[0], label="computation")
    ax[0].bar(x, [100 * c / t for c, t in zip(comm, tot)], bottom=[100 * a / t for a, t in zip(comp, tot)],
              color=COL[3], label="communication")
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels(labels, fontsize=7)
    ax[0].set(ylabel="% of total time", title="(a) Time share (collective mode)")
    ax[0].legend(fontsize=8, loc="lower right")
    for c, mode in zip((COL[0], COL[1]), ("coll", "p2p")):
        for N, mk in zip(Ns, ("o", "s", "^")):
            Ps = [p for p in (2, 4, 8) if (N, mode, p) in b]
            rr = [b[(N, mode, p)]["t_comm"] / b[(N, mode, p)]["t_comp"] for p in Ps]
            ax[1].plot(Ps, rr, mk + ("-" if mode == "coll" else "--"), color=c, label=f"N={N} {mode}")
    ax[1].set_yscale("log")
    ax[1].set(xlabel="MPI processes", ylabel="$T_{comm}/T_{comp}$", title="(b) Communication-to-computation ratio")
    ax[1].set_xticks([2, 4, 8]); ax[1].legend(fontsize=7, ncol=2)
    save(fig, "fig_mpi_comm.png")

# ---------------------------------------------------------------- MPI weak scaling
weak = load("weak")
all_rows += weak
if weak:
    b = best(weak, lambda r: (r["variant"], r["procs"]))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    summary["weak"] = {}
    for c, mode in zip((COL[0], COL[1]), ("coll", "p2p")):
        Ps = sorted(p for (m, p) in b if m == mode)
        t1 = b[(mode, 1)]["t_total"]
        ax[0].plot(Ps, [b[(mode, p)]["t_total"] for p in Ps], "o-", color=c, label=f"{mode} total")
        ax[0].plot(Ps, [b[(mode, p)]["t_comp"] for p in Ps], "s:", color=c, label=f"{mode} computation")
        ax[1].plot(Ps, [t1 / b[(mode, p)]["t_total"] for p in Ps], "o-", color=c, label=mode)
        summary["weak"][mode] = {p: {"N": b[(mode, p)]["N"], "t": b[(mode, p)]["t_total"],
                                      "comp": b[(mode, p)]["t_comp"], "comm": b[(mode, p)]["t_comm"],
                                      "Ew": t1 / b[(mode, p)]["t_total"]} for p in Ps}
    ax[0].set(xlabel="MPI processes  (N = 2000, 2520, 3175, 4000)", ylabel="Time (s)", title="(a) Weak-scaling time")
    ax[1].axhline(1, color="k", ls=":", lw=1)
    ax[1].set(xlabel="MPI processes", ylabel="Weak efficiency $T_1/T_p$", title="(b) Weak-scaling efficiency", ylim=(0, 1.15))
    for a in ax:
        a.set_xticks([1, 2, 4, 8]); a.legend(fontsize=8)
    save(fig, "fig_mpi_weak.png")

# ---------------------------------------------------------------- CUDA
cu = load("cuda")
all_rows += cu
if cu:
    b = best(cu, lambda r: (r["N"], r["precision"], r["variant"], r["block"]))
    summary["cuda"] = {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": {"t": r["t_total"], "h2d": r["t_h2d"], "kernel": r["t_kernel"],
                                                         "d2h": r["t_d2h"], "gflops_kernel": 2.0 * k[0] ** 3 / r["t_kernel"] * 1e-9}
                       for k, r in b.items()}
    # kernel comparison at N=2000/4000
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, (N, prec) in zip(ax, ((8000, "double"), (8000, "float"))):
        cfgs = [("uncoalesced", 16), ("uncoalesced", 32), ("naive", 16), ("naive", 32), ("tiled", 16), ("tiled", 32)]
        vals = [b[(N, prec, v, bl)]["t_kernel"] if (N, prec, v, bl) in b else 0 for v, bl in cfgs]
        bars = a.bar(range(len(cfgs)), vals, color=[COL[3], COL[3], COL[1], COL[1], COL[2], COL[2]])
        for bb, v in zip(bars, vals):
            a.text(bb.get_x() + bb.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        a.set_xticks(range(len(cfgs)))
        a.set_xticklabels([f"{v}\n{bl}x{bl}" for v, bl in cfgs], fontsize=7)
        a.set_yscale("log")
        a.set(ylabel="Kernel time (s, log)", title=f"({'a' if prec == 'double' else 'b'}) N = {N}, {prec} precision")
    save(fig, "fig_cuda_kernels.png")

    # time breakdown vs N (tiled 32, double) pageable vs pinned
    Ns = sorted({k[0] for k in b if k[1] == "double" and k[2] == "tiled"})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    labels, h2d, ker, d2h = [], [], [], []
    for N in Ns:
        for v in ("tiled", "tiled-pinned"):
            if (N, "double", v, 32) in b:
                r = b[(N, "double", v, 32)]
                labels.append(f"{N}\n{'pinned' if 'pinned' in v else 'pageable'}")
                h2d.append(r["t_h2d"]); ker.append(r["t_kernel"]); d2h.append(r["t_d2h"])
    x = list(range(len(labels)))
    tot = [a + k + d for a, k, d in zip(h2d, ker, d2h)]
    p1 = [100 * k / t for k, t in zip(ker, tot)]
    p2 = [100 * a / t for a, t in zip(h2d, tot)]
    p3 = [100 * d / t for d, t in zip(d2h, tot)]
    ax[0].bar(x, p1, color=COL[2], label="kernel")
    ax[0].bar(x, p2, bottom=p1, color=COL[0], label="H2D copy")
    ax[0].bar(x, p3, bottom=[a + c for a, c in zip(p1, p2)], color=COL[1], label="D2H copy")
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=7)
    ax[0].set(ylabel="% of GPU time", title="(a) Time breakdown, tiled 32x32, double", ylim=(0, 100))
    ax[0].legend(fontsize=8, loc="lower left")
    for c, (prec, v, bl) in zip(COL, [("double", "tiled", 16), ("double", "naive", 16), ("double", "uncoalesced", 16),
                                      ("float", "tiled", 16), ("float", "naive", 16), ("float", "uncoalesced", 16)]):
        NN = [N for N in Ns if (N, prec, v, bl) in b]
        ax[1].plot(NN, [2.0 * N ** 3 / b[(N, prec, v, bl)]["t_kernel"] * 1e-9 for N in NN], "o-",
                   color=c, label=f"{v} {bl}x{bl} {prec}")
    ax[1].set_yscale("log")
    ax[1].set(xlabel="N", ylabel="Kernel GFLOP/s (log)", title="(b) Kernel throughput")
    ax[1].legend(fontsize=7, ncol=2)
    save(fig, "fig_cuda_breakdown.png")

# ---------------------------------------------------------------- occupancy
occ_path = os.path.join(RES, "occupancy.csv")
if os.path.exists(occ_path):
    occ, gpu = [], None
    with open(occ_path) as f:
        for line in f:
            p = line.strip().split(",")
            if p[0] == "OCC":
                occ.append({"kernel": p[1], "precision": p[2], "block": int(p[3]), "regs": int(p[4]),
                            "smem": int(p[5]), "blocks": int(p[6]), "warps": int(p[7]),
                            "maxwarps": int(p[8]), "occ": float(p[9]), "limiter": p[10]})
            elif p[0] == "GPUINFO":
                gpu = p[1:]
    summary["occupancy"] = occ
    summary["gpu"] = gpu
    fig, ax = plt.subplots(figsize=(9, 3.4))
    sel = [o for o in occ if o["block"] in (16, 32)]
    labels = [f"{o['kernel']}\n{o['block']}x{o['block']}\n{o['precision']}" for o in sel]
    vals = [100 * o["occ"] for o in sel]
    bars = ax.bar(range(len(sel)), vals, color=[COL[2] if o["kernel"] == "tiled" else COL[1] for o in sel])
    for bb, o in zip(bars, sel):
        ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height(), f"{100*o['occ']:.0f}%\n{o['regs']} reg",
                ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(sel))); ax.set_xticklabels(labels, fontsize=6.5)
    ax.set(ylabel="Theoretical occupancy (%)", ylim=(0, 125), title="Theoretical occupancy per kernel configuration")
    save(fig, "fig_cuda_occupancy.png")

# ---------------------------------------------------------------- hybrid MPI+OpenMP
hy = load("hyomp")
all_rows += hy
if hy:
    b = best(hy, lambda r: (r["N"], r["procs"], r["threads"]))
    Ns = sorted({k[0] for k in b})
    fig, ax = plt.subplots(1, len(Ns), figsize=(10, 3.6))
    if len(Ns) == 1:
        ax = [ax]
    summary["hyomp"] = {}
    for a, N in zip(ax, Ns):
        cfg = sorted([(p, t) for (n, p, t) in b if n == N])
        comp = [b[(N, p, t)]["t_comp"] for p, t in cfg]
        comm = [b[(N, p, t)]["t_comm"] for p, t in cfg]
        x = range(len(cfg))
        a.bar(x, comp, color=COL[0], label="computation")
        a.bar(x, comm, bottom=comp, color=COL[3], label="communication")
        for xi, (c1, c2) in zip(x, zip(comp, comm)):
            a.text(xi, c1 + c2, f"{c1+c2:.2f}", ha="center", va="bottom", fontsize=7)
        a.set_xticks(list(x)); a.set_xticklabels([f"{p}x{t}" for p, t in cfg], fontsize=8)
        a.set(xlabel="MPI processes x OpenMP threads", ylabel="Time (s)", title=f"N = {N}")
        a.legend(fontsize=8)
        summary["hyomp"][N] = {f"{p}x{t}": {"t": b[(N, p, t)]["t_total"], "comp": b[(N, p, t)]["t_comp"],
                                           "comm": b[(N, p, t)]["t_comm"], "S": T_seq.get(N, 0) / b[(N, p, t)]["t_total"]}
                               for p, t in cfg}
    save(fig, "fig_hybrid_omp.png")

# ---------------------------------------------------------------- hybrid MPI+CUDA
hc = load("hycuda")
all_rows += hc
if hc:
    b = best(hc, lambda r: (r["N"], r["procs"]))
    Ns = sorted({k[0] for k in b})
    fig, ax = plt.subplots(figsize=(8, 3.4))
    labels, parts = [], {"MPI communication": [], "H2D": [], "kernel": [], "D2H": []}
    summary["hycuda"] = {}
    for N in Ns:
        for p in sorted(pp for (n, pp) in b if n == N):
            r = b[(N, p)]
            labels.append(f"{N}\np={p}")
            parts["MPI communication"].append(r["t_comm"]); parts["H2D"].append(r["t_h2d"])
            parts["kernel"].append(r["t_kernel"]); parts["D2H"].append(r["t_d2h"])
            summary["hycuda"].setdefault(N, {})[p] = {"t": r["t_total"], "comm": r["t_comm"], "h2d": r["t_h2d"],
                                                       "kernel": r["t_kernel"], "d2h": r["t_d2h"]}
    bottom = [0] * len(labels)
    for c, (k, v) in zip((COL[3], COL[0], COL[2], COL[1]), parts.items()):
        ax.bar(range(len(labels)), v, bottom=bottom, color=c, label=k)
        bottom = [x + y for x, y in zip(bottom, v)]
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.set(ylabel="Time (s)", title="Hybrid MPI + CUDA (one GPU shared by p processes)")
    ax.legend(fontsize=8)
    save(fig, "fig_hybrid_cuda.png")

# ---------------------------------------------------------------- overall comparison
if T_seq:
    best_by = {}
    def keep(name, N, t):
        if N not in best_by.setdefault(name, {}) or t < best_by[name][N]:
            best_by[name][N] = t
    for N, t in T_seq.items():
        keep("Sequential", N, t)
    for r in omp:
        keep("OpenMP", r["N"], r["t_total"])
    for r in mpi:
        keep("MPI", r["N"], r["t_total"])
    for r in hy:
        keep("Hybrid MPI+OpenMP", r["N"], r["t_total"])
    for r in cu:
        if r["precision"] == "double" and r["variant"] in ("tiled", "tiled-pinned"):
            keep("CUDA tiled (double)", r["N"], r["t_total"])
    for r in hc:
        keep("Hybrid MPI+CUDA", r["N"], r["t_total"])
    summary["overall"] = best_by
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for c, (name, d) in zip(COL, best_by.items()):
        Ns = sorted(d)
        ax[0].plot(Ns, [d[N] for N in Ns], "o-", color=c, label=name)
        Ns2 = [N for N in Ns if N in T_seq]
        ax[1].plot(Ns2, [T_seq[N] / d[N] for N in Ns2], "o-", color=c, label=name)
    ax[0].set_yscale("log")
    ax[0].set(xlabel="Matrix size N", ylabel="Best time (s, log)", title="(a) Execution time")
    ax[1].set_yscale("log")
    ax[1].set(xlabel="Matrix size N", ylabel="Speedup vs sequential (log)", title="(b) Speedup")
    for a in ax:
        a.legend(fontsize=7)
    save(fig, "fig_overall.png")

# ---------------------------------------------------------------- accuracy
acc_path = os.path.join(RES, "accuracy.csv")
if os.path.exists(acc_path):
    acc = []
    with open(acc_path) as f:
        for line in f:
            p = line.strip().split(",")
            if p[0] == "ACC":
                acc.append({"tag": p[1], "precision": p[2], "N": int(p[3]), "fro": float(p[4]),
                            "max_abs": float(p[5]), "scaled": float(p[6]), "gamma": float(p[7]),
                            "ident": float(p[8]), "fro_total": float(p[9])})
    summary["accuracy"] = acc
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    for a, prec in zip(ax, ("double", "float")):
        tags = sorted({x["tag"] for x in acc if x["precision"] == prec})
        for i, t in enumerate(tags):
            pts = sorted((x["N"], x["fro"]) for x in acc if x["tag"] == t and x["precision"] == prec)
            mk = "osd^v<>ph*"[i % 10]
            a.plot([p[0] for p in pts], [max(p[1], 1e-20) for p in pts], mk + "-", label=t, ms=4,
                   color=COL[i % len(COL)], alpha=0.85)
        u = 1.11e-16 if prec == "double" else 5.96e-8
        Ns = sorted({x["N"] for x in acc})
        a.plot(Ns, [u] * len(Ns), "k:", lw=1, label="unit roundoff u")
        a.set_xscale("log"); a.set_yscale("log")
        a.set(xlabel="N", ylabel=r"$\|C-C_{ref}\|_F / \|C_{ref}\|_F$", title=f"({'a' if prec=='double' else 'b'}) {prec} precision")
        a.legend(fontsize=6.5, ncol=2)
    save(fig, "fig_accuracy.png")

with open(os.path.join(RES, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1, default=str)
print("summary written to results/summary.json")
