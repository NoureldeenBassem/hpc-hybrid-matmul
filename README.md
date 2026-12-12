# EED474 High Performance Computing – Term Project

## Hybrid MPI + OpenMP + CUDA Large-Scale Matrix Multiplication

The programs compute **C = A × B** for dense n × n matrices (tested up to
10000 × 10000). All versions multiply exactly the same matrices, use the same
tiled CPU multiply, and check their own result.

| # | File | Version |
|---|------|---------|
| 1 | `src/seq_matmul.c` | Sequential baseline (tiled i-k-j; also `ikj`, `ijk`, `kahan` kernels) |
| 2 | `src/omp_matmul.c` | OpenMP: `parallel for`, `reduction`, static / dynamic / guided schedules |
| 3 | `src/mpi_matmul.c` | MPI: row-block decomposition, point-to-point or collective communication |
| 4 | `src/cuda_matmul.cu` | CUDA: naive, uncoalesced and shared-memory tiled kernels, 16×16 / 32×32 blocks |
| 5a | `src/hybrid_mpi_omp.c` | MPI across nodes + OpenMP threads inside each process |
| 5b | `src/hybrid_mpi_cuda.cu` | MPI across nodes + one GPU per process |
| – | `src/compare_accuracy.c` | Floating-point error of every version against an 80-bit reference |
| – | `src/common.h` | Shared code: number type, input matrices, tiled multiply, result check |

The technical report and the presentation are in `report/`.

## 1. Requirements

* Linux or WSL 2 (Ubuntu) with `gcc` (OpenMP support)
* Open MPI or MPICH (`mpicc`, `mpirun`)
* CUDA toolkit (`nvcc`) and an NVIDIA GPU, only for the CUDA programs

On Ubuntu / WSL:

    sudo apt install build-essential openmpi-bin libopenmpi-dev nvidia-cuda-toolkit

## 2. Compilation

    make              # all programs
    make cpu          # CPU programs only (no CUDA toolkit needed)
    make ARCH=sm_86   # choose the GPU architecture (default sm_89 = RTX 40xx)
    make clean

Programs are written to `bin/`. `make` also builds `seq_matmul_f`, `omp_matmul_f`, `cuda_matmul_f` (single
precision, `-DUSE_FLOAT`) and `seq_matmul_nofma` (no fused multiply-add,
`-ffp-contract=off`) for the accuracy study. Each program can also be built by
hand (inside `src/`) with the command written at the top of its source file.

## 3. Running

All arguments are optional and positional. The last argument of every program
is an optional file name where 64 sample rows of C are saved for
`compare_accuracy`.

    ./bin/seq_matmul 4000                          # n
    ./bin/seq_matmul 2000 ijk                      # n, kernel: blocked | ikj | ijk | kahan

    ./bin/omp_matmul 4000 8                        # n, threads
    ./bin/omp_matmul 4000 12 dynamic 1             # n, threads, schedule, chunk (0 = default)
    ./bin/omp_matmul 4000 8 static 0 dot           # ..., kernel: blocked | rows | dot

    mpirun -np 4 ./bin/mpi_matmul 4000 coll        # n, mode: p2p | coll
    mpirun -np 4 ./bin/mpi_matmul 4000 p2p

    ./bin/cuda_matmul 8000 tiled 16                # n, kernel: naive | uncoalesced | tiled, block: 16 | 32
    ./bin/cuda_matmul 8000 tiled 16 pinned         # page-locked host memory

    mpirun -np 2 --bind-to none ./bin/hybrid_mpi_omp 4000 6    # n, threads per process
    mpirun -np 2 ./bin/hybrid_mpi_cuda 8000                    # n

Each program prints its time (and, depending on the version, the
communication time, the GPU copy and kernel times and the occupancy), the
largest relative error, and `Result = PASSED` when C is correct.

## 4. Floating-point accuracy comparison

    ./bin/seq_matmul 4000 blocked seq.bin
    ./bin/omp_matmul 4000 8 static 0 blocked omp.bin
    mpirun -np 4 ./bin/mpi_matmul 4000 coll mpi.bin
    ./bin/cuda_matmul 4000 tiled 16 pageable cuda.bin
    ./bin/compare_accuracy seq.bin omp.bin mpi.bin cuda.bin

`compare_accuracy` prints the normwise and largest scaled error of each file
against an 80-bit reference, and the percentage of entries that are bit-for-bit
equal to the first file.

## 5. Correctness check

Every program recomputes 48 entries of C (the 4 corners and 44 random ones) in
80-bit `long double` and checks the rounding-error bound

    |C_ij - exact_ij| <= (n + 2) * u * sum_k |a_ik * b_kj|

where u is 2^-53 for double and 2^-24 for float. All CPU versions add the terms
of each C_ij in the same order, so their results are bit-for-bit identical.

## 6. Extra parts (not required by the project description)

These parts go beyond the project requirements. They are kept because the
report uses them, and they are marked `EXTRA` in the source code.

| Extra part | File | Used in the report |
|------------|------|--------------------|
| `ikj` and `ijk` kernels | `src/seq_matmul.c`, `src/common.h` | Table 2: effect of loop order and tiling |
| `kahan` kernel, `seq_matmul_nofma` build | `src/seq_matmul.c`, `Makefile` | Table 9: accuracy |
| `rows` and `dot` OpenMP kernels | `src/omp_matmul.c` | Figure 2, Table 9 |
| pinned host memory | `src/cuda_matmul.cu` | Figure 4: GPU transfers |
| load imbalance (MPI_Reduce of compute times) | `src/mpi_matmul.c` | Section 4.3 |
| GPU time breakdown per process | `src/hybrid_mpi_cuda.cu` | Figure 8 |

