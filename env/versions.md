# Environment

Every timing in `results/final-bench/` and `results/e2e/` was measured on this stack.

| Part | Version |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition: architecture sm_120, 188 SMs (the GPU's processor blocks), 128 MiB L2 cache, 96 GB GDDR7, 600 W limit |
| Clock | Locked at 2,250 MHz for kernel timing (`bench/run.sh`). The maximum boost clock is 2,430 MHz |
| Driver | 620.85.02 |
| CUDA Toolkit | 13.2 (nvcc 13.2.86) |
| System | Ubuntu 26.04.1, Linux 7.0.0-44, Python 3.14 |
| PyTorch, Triton | 2.14.0+cu132, 3.8.0 |
| CuTe DSL | nvidia-cutlass-dsl 4.8.0 |
| vLLM | 0.1.dev26393+gf247de72b, from the public image `vllm/vllm-openai:qwen4-x86_64-cu132`, digest `sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae` |
| FlashInfer in that image | 0.7.6 |
| FlashInfer for the FlashInfer rows | 0.7.8, built from commit `521ab0f3b76a7b6a932259daba13818d747e5e7b` |
| vLLM pull request 75862 | commit `4badb0b36ac88c11769b1ce3d3b96909a2a748ba` |

**Two environments.** The FlashInfer in the vLLM image is older than FlashInfer's support for this call on this GPU, so the FlashInfer rows use a newer build in a second environment, `.venv-fi`. B20p was timed in both. The two averages, 2,420.8 µs and 2,419.2 µs, differ by less than 0.1%.

**Python packages.** `bench-packages.txt` lists the packages of the vLLM image with their versions. One package that the benchmarks don't use is left out of the list.

**Root access.** The driver lets only an administrator read the GPU's performance counters and lock its clock. `tools/ncu.sh` and `tools/clocks.sh` therefore call `sudo`.

**Older measurements.** The rates in `results/microbench/` were measured with driver 595.112.07. A repeat with the driver above gave the same peak rates within 0.2%. `results/README.md` says when each set of results was taken.
