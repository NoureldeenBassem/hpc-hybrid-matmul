# =============================================================================
#  EED474 Term Project - Hybrid MPI + OpenMP + CUDA Matrix Multiplication
# =============================================================================
#  make            build every program (double precision) + float variants
#  make cpu        only the CPU programs (no CUDA toolkit needed)
#  make clean      remove bin/
#
#  Variables you may override:  make CUDA_ARCH=sm_75  CUDA_HOME=/usr/local/cuda
# =============================================================================

CC         = gcc
MPICC     ?= mpicc
NVCC      ?= nvcc
# sm_89 = RTX 40xx (Ada), sm_86 = RTX 30xx, sm_75 = T4 / RTX 20xx
CUDA_ARCH ?= sm_89
CUDA_HOME ?= /usr/local/cuda

SRC     = src
BIN     = bin
# Identical CPU flags for every CPU program -> bit-identical results
CFLAGS  = -O3 -march=native -Wall -Wno-unknown-pragmas -std=gnu11
OMPFLAG = -fopenmp
NVFLAGS = -O3 -arch=$(CUDA_ARCH) -std=c++17 -Xcompiler -Wall
CUDALIB = -L$(CUDA_HOME)/lib64 -lcudart -lstdc++
LIBS    = -lm

CPU_PROGS = $(BIN)/seq_matmul $(BIN)/omp_matmul $(BIN)/mpi_matmul $(BIN)/hybrid_mpi_omp \
            $(BIN)/compare_accuracy $(BIN)/seq_matmul_f $(BIN)/omp_matmul_f $(BIN)/seq_matmul_nofma
GPU_PROGS = $(BIN)/cuda_matmul $(BIN)/cuda_matmul_f $(BIN)/hybrid_mpi_cuda

.PHONY: all cpu gpu clean
all: cpu gpu
cpu: $(CPU_PROGS)
gpu: $(GPU_PROGS)

$(BIN):
	mkdir -p $(BIN)

# ---- 1. sequential -----------------------------------------------------------
$(BIN)/seq_matmul: $(SRC)/seq_matmul.c $(SRC)/common.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LIBS)
$(BIN)/seq_matmul_nofma: $(SRC)/seq_matmul.c $(SRC)/common.h | $(BIN)
	$(CC) $(CFLAGS) -ffp-contract=off -DSEQ_TAG='"seq_nofma"' -o $@ $< $(LIBS)
$(BIN)/seq_matmul_f: $(SRC)/seq_matmul.c $(SRC)/common.h | $(BIN)
	$(CC) $(CFLAGS) -DUSE_FLOAT -o $@ $< $(LIBS)

# ---- 2. OpenMP ---------------------------------------------------------------
$(BIN)/omp_matmul: $(SRC)/omp_matmul.c $(SRC)/common.h | $(BIN)
	$(CC) $(CFLAGS) $(OMPFLAG) -o $@ $< $(LIBS)
$(BIN)/omp_matmul_f: $(SRC)/omp_matmul.c $(SRC)/common.h | $(BIN)
	$(CC) $(CFLAGS) $(OMPFLAG) -DUSE_FLOAT -o $@ $< $(LIBS)

# ---- 3. MPI ------------------------------------------------------------------
$(BIN)/mpi_matmul: $(SRC)/mpi_matmul.c $(SRC)/common.h | $(BIN)
	$(MPICC) $(CFLAGS) -o $@ $< $(LIBS)

# ---- 4. CUDA -----------------------------------------------------------------
$(BIN)/cuda_kernels.o: $(SRC)/cuda_kernels.cu $(SRC)/cuda_kernels.h $(SRC)/common.h | $(BIN)
	$(NVCC) $(NVFLAGS) -c -o $@ $<
$(BIN)/cuda_kernels_f.o: $(SRC)/cuda_kernels.cu $(SRC)/cuda_kernels.h $(SRC)/common.h | $(BIN)
	$(NVCC) $(NVFLAGS) -DUSE_FLOAT -c -o $@ $<
$(BIN)/cuda_matmul: $(SRC)/cuda_matmul.cu $(BIN)/cuda_kernels.o | $(BIN)
	$(NVCC) $(NVFLAGS) -o $@ $< $(BIN)/cuda_kernels.o
$(BIN)/cuda_matmul_f: $(SRC)/cuda_matmul.cu $(BIN)/cuda_kernels_f.o | $(BIN)
	$(NVCC) $(NVFLAGS) -DUSE_FLOAT -o $@ $< $(BIN)/cuda_kernels_f.o

# ---- 5. hybrids --------------------------------------------------------------
$(BIN)/hybrid_mpi_omp: $(SRC)/hybrid_mpi_omp.c $(SRC)/common.h | $(BIN)
	$(MPICC) $(CFLAGS) $(OMPFLAG) -o $@ $< $(LIBS)
$(BIN)/hybrid_mpi_cuda: $(SRC)/hybrid_mpi_cuda.c $(BIN)/cuda_kernels.o | $(BIN)
	$(MPICC) $(CFLAGS) -o $@ $< $(BIN)/cuda_kernels.o $(CUDALIB) $(LIBS)

# ---- accuracy tool -----------------------------------------------------------
$(BIN)/compare_accuracy: $(SRC)/compare_accuracy.c $(SRC)/common.h | $(BIN)
	$(CC) -O2 -march=native -Wall -std=gnu11 $(OMPFLAG) -o $@ $< $(LIBS)

clean:
	rm -rf $(BIN)
