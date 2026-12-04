# EED474 High Performance Computing – Term Project

## Hybrid MPI + OpenMP + CUDA Large-Scale Matrix Multiplication

This project computes **C = A × B** for dense N × N matrices (up to 10000 × 10000)
with six implementations. It measures how each one performs and scales, and how
accurate its floating-point results are. All programs multiply exactly the same
matrices (a deterministic hash generator), and every program checks its own
result.

| # | Program | Source | Parallel model |
|---|---------|--------|----------------|
| 1 | `seq_matmul`      | `src/seq_matmul.c`      | Sequential baseline (cache-blocked i-k-j kernel, plus `ikj`, `ijk` and `kahan` variants) |
| 2 | `omp_matmul`      | `src/omp_matmul.c`      | OpenMP `parallel for collapse(2)` over cache tiles, `reduction`, `schedule(runtime)` (static / dynamic / guided) |
| 3 | `mpi_matmul`      | `src/mpi_matmul.c`      | MPI row-block domain decomposition, point-to-point (`-m p2p`) or collectives (`-m coll`) |
| 4 | `cuda_matmul`     | `src/cuda_matmul.cu` + `src/cuda_kernels.cu` | CUDA naive / uncoalesced / **tiled shared-memory** kernels, 16×16 and 32×32 blocks |
| 5a | `hybrid_mpi_omp`  | `src/hybrid_mpi_omp.c`  | MPI across nodes + OpenMP threads inside each node |
| 5b | `hybrid_mpi_cuda` | `src/hybrid_mpi_cuda.c` | MPI across nodes + one GPU per MPI process (node-local rank → GPU) |
| – | `compare_accuracy` | `src/compare_accuracy.c` | Floating-point error of each version against an 80-bit long-double reference |

`src/common.h` holds the shared code: the precision switch (`double` by default,
`float` with `-DUSE_FLOAT`), the matrix generator, the cache-blocked kernel used
by every CPU version, the verification and the uniform output format.

---

## 1. Requirements

* Linux (or **WSL 2** on Windows), with a C compiler that supports OpenMP (gcc ≥ 9)
* An MPI implementation (Open MPI or MPICH) that provides `mpicc` and `mpirun`
* The CUDA toolkit (`nvcc`) and an NVIDIA GPU, needed only for the CUDA and MPI+CUDA programs
* Python 3 with `matplotlib`, needed only to regenerate the figures

On Ubuntu / WSL:

```bash
sudo apt install build-essential openmpi-bin libopenmpi-dev nvidia-cuda-toolkit
```

## 2. Compilation

```bash
make                    # every program, double precision, plus the float variants (*_f)
make cpu                # CPU programs only (no CUDA toolkit needed)
make CUDA_ARCH=sm_86    # pick your GPU architecture (default sm_89 = RTX 40xx)
make CUDA_HOME=/usr/local/cuda   # where libcudart lives, if not in a default path
make clean
```

The binaries are written to `bin/`. You can also compile each program by hand:

```bash
gcc   -O3 -march=native            -o seq_matmul      src/seq_matmul.c      -lm
gcc   -O3 -march=native -fopenmp   -o omp_matmul      src/omp_matmul.c      -lm
mpicc -O3 -march=native            -o mpi_matmul      src/mpi_matmul.c      -lm
nvcc  -O3 -arch=sm_89              -o cuda_matmul     src/cuda_matmul.cu src/cuda_kernels.cu
mpicc -O3 -march=native -fopenmp   -o hybrid_mpi_omp  src/hybrid_mpi_omp.c  -lm
nvcc  -O3 -arch=sm_89 -c src/cuda_kernels.cu -o cuda_kernels.o
mpicc -O3 -o hybrid_mpi_cuda src/hybrid_mpi_cuda.c cuda_kernels.o -L/usr/local/cuda/lib64 -lcudart -lstdc++ -lm
```

Add `-DUSE_FLOAT` to any of these lines to build the single-precision version.

## 3. Running

Every program takes `-n N` (matrix size, default 2000). Each one prints a
readable summary and one machine-readable line that starts with `CSV,`.

```bash
# 1. sequential baseline
./bin/seq_matmul -n 4000                 # -k blocked (default) | ikj | ijk | kahan

# 2. OpenMP: threads, schedule kind and chunk, kernel
./bin/omp_matmul -n 4000 -t 8 -s static
./bin/omp_matmul -n 4000 -t 8 -s dynamic -c 16
./bin/omp_matmul -n 4000 -t 8 -s guided
./bin/omp_matmul -n 4000 -t 8 -k dot     # dot-product kernel with omp simd reduction
./bin/omp_matmul -n 4000 -t 8 -k rows    # unblocked row-parallel kernel (memory bound)

# 3. MPI: collectives (default) or point-to-point
mpirun -np 4 ./bin/mpi_matmul -n 4000 -m coll
mpirun -np 4 ./bin/mpi_matmul -n 4000 -m p2p

# 4. CUDA: kernel and block size
./bin/cuda_matmul -n 4000 -k tiled -b 32
./bin/cuda_matmul -n 4000 -k naive -b 16
./bin/cuda_matmul -n 4000 -k uncoalesced -b 16
./bin/cuda_matmul -n 4000 -k tiled -b 32 --pinned    # page-locked host memory
./bin/cuda_matmul --info                             # device + occupancy table

# 5a. hybrid MPI + OpenMP  (P processes x T threads)
mpirun -np 2 --bind-to none -x OMP_NUM_THREADS=6 ./bin/hybrid_mpi_omp -n 8000 -t 6

# 5b. hybrid MPI + CUDA    (each process drives a GPU)
mpirun -np 2 ./bin/hybrid_mpi_cuda -n 8000 -b 32

# accuracy study: dump 64 sampled rows, then compare them with a long-double reference
./bin/seq_matmul    -n 2000 --dump seq.bin
./bin/cuda_matmul_f -n 2000 --dump cuda_f.bin
./bin/compare_accuracy seq.bin cuda_f.bin
```

Common options: `--dump file` writes the sampled rows for the accuracy tool, and
`--noverify` skips the self-check.

On a machine with fewer cores than MPI processes, add `--oversubscribe` to
`mpirun`. For the hybrid version, add `--bind-to none` so that the threads of
one process are not all pinned to a single core.

**WSL 2 only:** if `hybrid_mpi_cuda` prints `no CUDA device` under `mpirun`, a
native Linux `libcuda.so` is being loaded instead of the WSL driver. Put the WSL
driver directory first on every rank's library path (the experiment script does
this automatically):

```bash
mpirun -np 2 -x LD_LIBRARY_PATH=/usr/lib/wsl/lib ./bin/hybrid_mpi_cuda -n 8000
```

### Correctness check

Every program recomputes 48 entries of C, including the four corners, in 80-bit
`long double` directly from the generator. It accepts each entry only if it
satisfies the classical rounding-error bound of a length-N dot product:

    |C_ij - exact_ij| <= (N+2) * u * sum_k |a_ik * b_kj|

Here `u` is the unit roundoff, 2^-53 for double and 2^-24 for float. The result
line shows `verification : PASSED` and the exit code is 0. An indexing or
communication bug produces errors of the same order as the entries themselves,
so it always fails this check. The CPU versions (sequential, OpenMP, MPI and
MPI+OpenMP) add the terms in the same order, so their results are also
**bit-for-bit identical**: `compare_accuracy` reports `identical_to_seq = 100%`.

### Independent check against NumPy

`scripts/check_numpy.py` rebuilds A and B in Python from the same generator,
multiplies them with NumPy (OpenBLAS, which shares no code with this project)
and compares the rows each program wrote with `--dump`:

```bash
./bin/seq_matmul -n 2000 --dump seq.bin      # same for every other program
python3 scripts/check_numpy.py *.bin
```

All seven runs (sequential, OpenMP, MPI p2p, MPI collectives, CUDA,
MPI+OpenMP, MPI+CUDA) agree with NumPy to a relative error of 1.5e-15, well
inside the rounding-error bound (`results/numpy_check.txt`). The same script
reports `FAILED` if one entry is changed by only 1e-9.

## 4. Reproducing every experiment of the report

```bash
make
bash scripts/run_experiments.sh          # all sections (about 1 hour on a laptop)
bash scripts/run_experiments.sh omp mpi  # or only some sections:
                                         # seq omp sched mpi weak cuda occ hyomp hycuda acc
python3 scripts/make_plots.py            # figures -> report/figures, numbers -> results/summary.json
python3 scripts/build_report.py          # report/Report.docx (then exported to PDF)
```

`results/*.csv` holds every measurement (all repetitions). `results/logs/` holds
the full program output, and `results/system_info.txt` describes the test
machine.

## 5. Folder layout

```
Submission/
├── README.md               this file
├── Makefile
├── src/                    documented source code (C, CUDA)
├── scripts/                experiment driver, plotting, report generator
├── results/                raw CSV measurements, logs, accuracy data
└── report/                 Report.pdf (technical report), Report.docx, figures/
```
