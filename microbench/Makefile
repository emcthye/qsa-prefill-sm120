# sm_120 microbenchmarks. Binaries go to ../build/microbench, ptxas register reports to ../build/microbench/*.ptxas.
CUDA_HOME ?= /usr/local/cuda
NVCC      := $(CUDA_HOME)/bin/nvcc
OUT       := ../build/microbench
# -maxrregcount=255: without it ptxas on sm_120 keeps register use near the full-occupancy budget (~40) and
# consumes early loads before issuing later ones, so a kernel written with U loads in flight really has ~6.
FLAGS     := -O3 -std=c++17 -arch=sm_120 -lineinfo -maxrregcount=255 -Xptxas -v
BINS      := dram l2 rowgather mma

all: $(addprefix $(OUT)/,$(BINS))

$(OUT)/%: %.cu mb_common.cuh | $(OUT)
	$(NVCC) $(FLAGS) -o $@ $< -lcuda 2> $@.ptxas || (cat $@.ptxas; false)

$(OUT):
	mkdir -p $@

clean:
	rm -rf $(OUT)

.PHONY: all clean
