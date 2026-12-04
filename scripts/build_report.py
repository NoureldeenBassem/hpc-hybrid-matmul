#!/usr/bin/env python3
"""
build_report.py - generates report/Report.docx from the measured results.

    python scripts/make_plots.py       (figures + results/summary.json)
    python scripts/build_report.py     (report/Report.docx)
    powershell -File scripts/export_pdf.ps1   (report/Report.pdf via MS Word)

Every number in chapters 5-8 is read from results/summary.json, i.e. from
the CSV files produced by scripts/run_experiments.sh.
"""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(__file__))
from report_lib import Report                                   # noqa: E402
import report_text_static as S                                   # noqa: E402
import report_text_results as RES                                # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "report", "figures")

MEMBERS = [
    ("Noureldin Bassem Mohamed", "20223888"),
    ("Faris Mohamed", "20222110"),
    ("Abdelrhman Fawzy", "20221820"),
    ("Abdelrhman Kamel", "20224281"),
    ("Abraam Albert", "20223025"),
    ("Mohamed Ashraf", "20224193"),
]


def system_info():
    """rows of the platform table, parsed from results/system_info.txt"""
    txt = open(os.path.join(ROOT, "results", "system_info.txt"), encoding="utf8", errors="ignore").read()
    def grab(pat, default="-"):
        m = re.search(pat, txt, re.M)
        return m.group(1).strip() if m else default
    summ = json.load(open(os.path.join(ROOT, "results", "summary.json")))
    gpu = summ.get("gpu") or []
    rows = [
        ["CPU", grab(r"Model name:\s*(.+)") + " - 8 cores (4 performance cores with "
         "Hyper-Threading + 4 efficiency cores), 12 hardware threads, 12 MB L3 cache"],
        ["Memory", "16 GB RAM (11 GB available to WSL 2)"],
        ["GPU", (gpu[0] if gpu else "NVIDIA GeForce RTX 4050 Laptop GPU") +
         (f" - compute capability {gpu[1]}, {gpu[2]} SMs, {gpu[7]} GB, max {gpu[3]} threads and "
          f"{gpu[4]} blocks per SM" if len(gpu) > 7 else "")],
        ["Operating system", "Windows 11 + WSL 2, " + grab(r"PRETTY_NAME=\"?([^\"\n]+)", "Ubuntu 26.04 LTS") +
         ", Linux kernel " + grab(r"Linux \S+ (\S+)")],
        ["Compilers", grab(r"^(gcc .+)$") + "; nvcc " + grab(r"(release [\d.]+)", "12.4") +
         " (-O3, -march=native / -arch=sm_89)"],
        ["MPI library", grab(r"^(mpirun \(Open MPI\) [\d.]+|Open MPI v[\d.]+)", "Open MPI 5.0") +
         " (shared-memory transport)"],
        ["NVIDIA driver", grab(r"NVIDIA GeForce[^,]*, ([\d.]+)", "595.97")],
    ]
    return rows


def main():
    summ = json.load(open(os.path.join(ROOT, "results", "summary.json")))
    R = Report()
    R.cover(
        lines_top=[("Future University in Egypt", 16, True),
                   ("Faculty of Engineering and Technology", 13, False),
                   ("Computer and Artificial Intelligence Engineering Program", 13, False),
                   ("", 8, False),
                   ("High Performance Computing (EED474)", 13, True),
                   ("Fall 2026", 12, False)],
        title="Hybrid MPI + OpenMP + CUDA Implementation of Large-Scale Matrix Multiplication",
        subtitle="Term Project - Technical Report",
        members=MEMBERS,
        bottom=["Submitted on the FUE e-learning course page", "December 2026"],
    )
    R.toc()
    S.introduction(R)
    S.background(R)
    S.methodology(R, system_info())
    S.design(R)
    RES.performance(R, summ, FIG)
    RES.results(R, summ, FIG)
    RES.scalability(R, summ, FIG)
    RES.accuracy(R, summ, FIG)
    RES.conclusion(R, summ)
    out = os.path.join(ROOT, "report", "Report.docx")
    R.save(out)
    print("written", out)


if __name__ == "__main__":
    main()
