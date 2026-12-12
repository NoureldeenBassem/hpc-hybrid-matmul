# EED474 term project - build file
#   make        build everything (double precision + float and no-FMA variants)
#   make cpu    build only the CPU programs (no CUDA needed)
#   make clean  delete the programs
# seq_matmul_nofma is EXTRA (not required): used only in report Table 9.
# Sources are in src/, programs are written to bin/.
# Change ARCH to your GPU (sm_89 = RTX 40xx, sm_86 = RTX 30xx).
ARCH  = sm_89
CFLAGS = -O3 -march=native
B = bin

CPU = $(B)/seq_matmul $(B)/omp_matmul $(B)/mpi_matmul $(B)/hybrid_mpi_omp $(B)/compare_accuracy \
      $(B)/seq_matmul_f $(B)/omp_matmul_f $(B)/seq_matmul_nofma
GPU = $(B)/cuda_matmul $(B)/cuda_matmul_f $(B)/hybrid_mpi_cuda

all: cpu gpu
cpu: $(CPU)
gpu: $(GPU)

$(B):
	mkdir -p $(B)

$(B)/seq_matmul: src/seq_matmul.c src/common.h | $(B)
	gcc $(CFLAGS) -o $@ src/seq_matmul.c -lm
$(B)/seq_matmul_f: src/seq_matmul.c src/common.h | $(B)
	gcc $(CFLAGS) -DUSE_FLOAT -o $@ src/seq_matmul.c -lm
$(B)/seq_matmul_nofma: src/seq_matmul.c src/common.h | $(B)
	gcc $(CFLAGS) -ffp-contract=off -DNOFMA -o $@ src/seq_matmul.c -lm
$(B)/omp_matmul: src/omp_matmul.c src/common.h | $(B)
	gcc $(CFLAGS) -fopenmp -o $@ src/omp_matmul.c -lm
$(B)/omp_matmul_f: src/omp_matmul.c src/common.h | $(B)
	gcc $(CFLAGS) -fopenmp -DUSE_FLOAT -o $@ src/omp_matmul.c -lm
$(B)/mpi_matmul: src/mpi_matmul.c src/common.h | $(B)
	mpicc $(CFLAGS) -o $@ src/mpi_matmul.c -lm
$(B)/hybrid_mpi_omp: src/hybrid_mpi_omp.c src/common.h | $(B)
	mpicc $(CFLAGS) -fopenmp -o $@ src/hybrid_mpi_omp.c -lm
$(B)/compare_accuracy: src/compare_accuracy.c src/common.h | $(B)
	gcc -O2 -o $@ src/compare_accuracy.c -lm
$(B)/cuda_matmul: src/cuda_matmul.cu src/common.h | $(B)
	nvcc -O3 -arch=$(ARCH) -o $@ src/cuda_matmul.cu
$(B)/cuda_matmul_f: src/cuda_matmul.cu src/common.h | $(B)
	nvcc -O3 -arch=$(ARCH) -DUSE_FLOAT -o $@ src/cuda_matmul.cu
$(B)/hybrid_mpi_cuda: src/hybrid_mpi_cuda.cu src/common.h | $(B)
	nvcc -O3 -arch=$(ARCH) -ccbin mpicxx -o $@ src/hybrid_mpi_cuda.cu

clean:
	rm -rf $(B) *.bin
