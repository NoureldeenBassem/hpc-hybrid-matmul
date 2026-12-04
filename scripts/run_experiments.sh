#!/usr/bin/env bash
# =============================================================================
#  run_experiments.sh - runs every experiment of the report and collects the
#  "CSV," lines printed by the programs into results/*.csv
#
#  usage:  bash scripts/run_experiments.sh [section ...]
#          sections: seq omp sched mpi weak cuda occ hyomp hycuda acc
#          (no argument = all sections)
#
#  REPS  : repetitions of every configuration (min. time is used), default 3
#  Big runs (N >= 8000) are executed once to keep the total time reasonable.
# =============================================================================
set -u
cd "$(dirname "$0")/.."
# relative paths: the project folder may contain spaces
BIN=./bin
RES=./results
LOG=$RES/logs
DUMPS=${DUMPS:-/tmp/matmul_dumps}
REPS=${REPS:-3}
mkdir -p "$RES" "$LOG" "$DUMPS"

HDR="tag,version,variant,precision,N,procs,threads,block,t_total,t_comp,t_comm,t_h2d,t_kernel,t_d2h,gflops,checksum,max_rel_err,pass"
MPIRUN="mpirun --oversubscribe --bind-to none"
# WSL 2: the CUDA driver lives in /usr/lib/wsl/lib.  Under mpirun a native Linux
# libcuda.so (if one is installed) can be loaded instead and the GPU is not
# found, so the WSL directory is put first on the library path of every rank.
if [ -d /usr/lib/wsl/lib ]; then
  MPIRUN="$MPIRUN -x LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# run <csv-name> <reps> <command...>
run() {
    local csv=$RES/$1.csv; shift
    local reps=$1; shift
    [ -f "$csv" ] || echo "$HDR" > "$csv"
    for ((r = 1; r <= reps; r++)); do
        echo ">>> [$r/$reps] $*" | tee -a "$LOG/$(basename "$csv" .csv).log"
        "$@" 2>&1 | tee -a "$LOG/$(basename "$csv" .csv).log" | grep '^CSV,' >> "$csv"
    done
}
reps_for() { if [ "$1" -ge 8000 ]; then echo 1; else echo "$REPS"; fi; }

SECTIONS=${*:-"seq omp sched mpi weak cuda occ hyomp hycuda acc"}
has() { [[ " $SECTIONS " == *" $1 "* ]]; }

# ---- system information ----------------------------------------------------
{
  echo "date: $(date)"; uname -a; lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|L2|L3'
  free -g | head -2; gcc --version | head -1; mpirun --version | head -1
  nvcc --version | tail -1; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
} > "$RES/system_info.txt" 2>&1

# ---- 1. sequential baseline --------------------------------------------------
if has seq; then
  for N in 2000 4000 8000 10000; do run seq "$(reps_for $N)" $BIN/seq_matmul -n $N; done
  # loop-order / cache-blocking illustration (other kernels of the baseline)
  run seq_kernels 1 $BIN/seq_matmul -n 2000 -k ijk
  for N in 2000 4000; do run seq_kernels 1 $BIN/seq_matmul -n $N -k ikj; done
fi

# ---- 2. OpenMP thread scaling (static schedule) -------------------------------
if has omp; then
  for N in 2000 4000 8000; do
    for T in 1 2 4 8 12 16; do run omp "$(reps_for $N)" $BIN/omp_matmul -n $N -t $T -s static; done
  done
  run omp 1 $BIN/omp_matmul -n 10000 -t 12 -s static
  # unblocked row-parallel kernel: shows the memory-bandwidth wall
  for T in 1 2 4 8 12; do run omp_rows $REPS $BIN/omp_matmul -n 4000 -t $T -k rows; done
fi

# ---- 2b. OpenMP schedule comparison ------------------------------------------
if has sched; then
  for N in 4000; do
    for T in 4 12; do
      run sched $REPS $BIN/omp_matmul -n $N -t $T -s static
      run sched $REPS $BIN/omp_matmul -n $N -t $T -s static  -c 1
      run sched $REPS $BIN/omp_matmul -n $N -t $T -s static  -c 64
      run sched $REPS $BIN/omp_matmul -n $N -t $T -s dynamic -c 1
      run sched $REPS $BIN/omp_matmul -n $N -t $T -s dynamic -c 16
      run sched $REPS $BIN/omp_matmul -n $N -t $T -s guided
      run sched $REPS $BIN/omp_matmul -n $N -t $T -s static  -k dot
      run sched $REPS $BIN/omp_matmul -n $N -t $T -s static  -k rows
    done
  done
fi

# ---- 3. MPI strong scaling (collective and point-to-point) -------------------
if has mpi; then
  for N in 2000 4000 8000; do
    for P in 1 2 4 8; do
      run mpi "$(reps_for $N)" $MPIRUN -np $P $BIN/mpi_matmul -n $N -m coll
      run mpi "$(reps_for $N)" $MPIRUN -np $P $BIN/mpi_matmul -n $N -m p2p
    done
  done
fi

# ---- 3b. MPI weak scaling: work per process N^3/P constant (N = 2000 P^1/3) --
if has weak; then
  for PN in "1 2000" "2 2520" "4 3175" "8 4000"; do
    set -- $PN
    run weak $REPS $MPIRUN -np $1 $BIN/mpi_matmul -n $2 -m coll
    run weak $REPS $MPIRUN -np $1 $BIN/mpi_matmul -n $2 -m p2p
  done
fi

# ---- 4. CUDA kernels, block sizes, transfers ---------------------------------
if has cuda; then
  # every kernel x block size x precision; pinned host memory for tiled 32x32
  for N in 2000 4000 8000 10000; do
    R=$(reps_for $N)
    for K in tiled naive uncoalesced; do
      for B in 16 32; do
        run cuda $R $BIN/cuda_matmul   -n $N -k $K -b $B
        run cuda $R $BIN/cuda_matmul_f -n $N -k $K -b $B
      done
    done
    run cuda $R $BIN/cuda_matmul -n $N -k tiled -b 32 --pinned
  done
fi

# ---- 4b. occupancy table -----------------------------------------------------
if has occ; then
  $BIN/cuda_matmul   --info | tee "$LOG/occupancy_double.log" | grep -E '^(OCC|GPUINFO),' >  "$RES/occupancy.csv"
  $BIN/cuda_matmul_f --info | tee "$LOG/occupancy_float.log"  | grep -E '^OCC,'           >> "$RES/occupancy.csv"
fi

# ---- 5a. hybrid MPI + OpenMP: same 12 hardware threads, different splits -----
if has hyomp; then
  for N in 4000 8000; do
    for PT in "1 12" "2 6" "3 4" "4 3" "6 2" "12 1"; do
      set -- $PT
      run hyomp "$(reps_for $N)" $MPIRUN -np $1 -x OMP_NUM_THREADS=$2 $BIN/hybrid_mpi_omp -n $N -t $2
    done
  done
fi

# ---- 5b. hybrid MPI + CUDA ---------------------------------------------------
if has hycuda; then
  for N in 4000 8000 10000; do
    PS="1 2 4"; [ $N -ge 10000 ] && PS="1 2"     # 4 x 1.2 GB would not fit in 6 GB of GPU memory
    for P in $PS; do run hycuda "$(reps_for $N)" $MPIRUN -np $P $BIN/hybrid_mpi_cuda -n $N -b 32; done
  done
fi

# ---- 6. floating-point accuracy study ----------------------------------------
if has acc; then
  rm -f "$DUMPS"/*.bin
  for N in 1000 2000 4000 8000; do
    D=$DUMPS
    $BIN/seq_matmul     -n $N --dump $D/seq_d_$N.bin        > /dev/null
    $BIN/seq_matmul_f   -n $N --dump $D/seq_f_$N.bin        > /dev/null
    $BIN/seq_matmul_nofma -n $N --dump $D/seqnofma_d_$N.bin > /dev/null   # no FMA
    $BIN/omp_matmul     -n $N -t 12 --dump $D/omp_d_$N.bin  > /dev/null
    $BIN/omp_matmul     -n $N -t 12 -k dot --dump $D/ompdot_d_$N.bin > /dev/null
    $BIN/omp_matmul_f   -n $N -t 12 -k dot --dump $D/ompdot_f_$N.bin > /dev/null
    $MPIRUN -np 4 $BIN/mpi_matmul -n $N --dump $D/mpi_d_$N.bin > /dev/null
    $MPIRUN -np 2 -x OMP_NUM_THREADS=6 $BIN/hybrid_mpi_omp -n $N -t 6 --dump $D/hyomp_d_$N.bin > /dev/null
    $MPIRUN -np 2 $BIN/hybrid_mpi_cuda -n $N --dump $D/hycuda_d_$N.bin > /dev/null
    for B in 16 32; do
      $BIN/cuda_matmul   -n $N -k tiled -b $B --dump $D/cuda${B}_d_$N.bin > /dev/null
      $BIN/cuda_matmul_f -n $N -k tiled -b $B --dump $D/cuda${B}_f_$N.bin > /dev/null
    done
    $BIN/cuda_matmul_f -n $N -k naive -b 16 --dump $D/cudanaive_f_$N.bin > /dev/null
    if [ $N -le 4000 ]; then
      $BIN/seq_matmul_f -n $N -k kahan --dump $D/kahan_f_$N.bin > /dev/null
    fi
  done
  $BIN/compare_accuracy "$DUMPS"/*.bin | tee "$LOG/accuracy.log" | grep -E '^ACC(HDR)?,' > "$RES/accuracy.csv"
fi

echo "done: results in $RES"
