# Sparse Attention Prefill Kernel For RTX PRO 6000 Blackwell Server Edition (sm_120)

This repo holds a GPU kernel for the sparse attention step of Qwen4-35B-A3B while the model reads a prompt, written in NVIDIA's CuTe DSL. On one RTX PRO 6000 Blackwell Server Edition, a call for a 7,616-token piece of the prompt takes **2,421 µs, against 8,605 µs** for the kernel and settings vLLM uses by default. That is **3.55× faster** on average over six positions in the prompt, and 2.70× to 7.18× faster at the single positions.

It is also 2.27× faster than vLLM's kernel at the best settings found for this card, and 2.05× faster than the fastest existing kernel measured, which is in an open vLLM pull request.

**Use B21a if you want to run the kernel.** The numbers on this page are for B20p, the version that was benchmarked. B21a is B20p with two problems fixed: a NaN in the cached values could spread to other rows, and extremely large keys gave NaN. It takes 0.8% longer, and the section [Limits](#limits) has the details.

## What The Kernel Computes

Ten of the model's 40 layers use query-selected sparse attention. Each token of the prompt attends to at most 2,051 earlier tokens, however long the prompt is: 512 selected blocks of 4 tokens, plus up to 3 of the newest tokens. One call handles 7,616 prompt tokens with 16 query heads, 2 key-value heads and a head size of 256, all in BF16. In vLLM this is the function `qsa_sparse_paged_attention`.

vLLM's kernel reads the selected tokens separately for every query. Neighbouring queries select many of the same blocks, though: on two recorded prompts, 16 neighbours together usually need about 4 times the blocks of a single query, not 16 times. Over the 340 recorded calls it is 1.5 to 6.2 times. The kernel here, B20p, reads each block once for 16 neighbours and masks out the tokens that a query did not select.

Sharing reads this way is not a new idea. vLLM pull request [55430](https://github.com/vllm-project/vllm/pull/55430) did it for groups of 2 queries, and pull request [69735](https://github.com/vllm-project/vllm/pull/69735) added a FlashInfer kernel with groups of 8 that does not support this GPU. This repo adds an implementation for this GPU, with groups of 16.

## Result

Time per call in µs. "Tokens before" is how much of the prompt the model has already read when the call starts. The clock is locked at 2,250 MHz, and the GPU's L2 cache is emptied before each run.

| Tokens before | vLLM default | vLLM, best settings | vLLM PR 75862, best settings | **B20p** | B20p against vLLM default |
|---|---|---|---|---|---|
| 0 | 7,639.6 | 4,844.3 | 4,397.5 | **1,064.5** | 7.18× |
| 23K | 8,789.2 | 5,613.8 | 5,088.9 | **2,647.7** | 3.32× |
| 46K | 8,802.5 | 5,623.4 | 5,091.2 | **2,979.9** | 2.95× |
| 69K | 8,785.2 | 5,625.5 | 5,098.7 | **2,846.4** | 3.09× |
| 91K | 8,846.8 | 5,626.0 | 5,095.6 | **2,571.8** | 3.44× |
| 114K | 8,839.1 | 5,630.1 | 5,103.9 | **3,273.8** | 2.70× |
| **Geometric mean** | **8,605.2** | **5,485.6** | **4,972.0** | **2,420.8** | **3.55×** |

- **The first position lifts the average.** At the start of a prompt there are few tokens to choose from, so neighbouring queries overlap the most. Without that position, B20p is 2.70× to 3.44× faster than vLLM's default.
- **Every baseline had its settings tuned.** vLLM's kernel and the pull request's kernel each ran at 64 combinations of tile size, splits and warps. Both are fastest at the same one (block size 16, one split, 4 warps).
- **The pull request is not merged.** The comparison uses commit `4badb0b3` of [vLLM PR 75862](https://github.com/vllm-project/vllm/pull/75862). At the settings its author chose it takes 5,738.4 µs. The author measured on the Max-Q edition of the card, so those settings were not chosen for this one.
- **FlashInfer's two kernels for this call are slower than vLLM's at its best settings.** The default backend takes 7,481.3 µs. The experimental `b12x` backend takes 6,338.5 µs, or 7,120.5 µs with the output gate that the model also needs.
- **B20p takes 1.13× its reference time of 2,144.7 µs.** The reference is how long the card needs just to read the shared blocks from L2, or just to do the tensor-core work of the groups, whichever is longer, at rates measured on this card. B20p skips some of that tensor-core work, so the reference is a yardstick and not a strict limit.
- **Without the clock lock the gain is similar.** At 69K tokens B20p is 3.26× faster than vLLM's default and 1.80× faster than the pull request's kernel.

Every number is in [`results/final-bench/summary.md`](results/final-bench/summary.md), with the spread of each timing.

## Correctness

The limits below are this project's own choice. The output must be within 1% of an fp32 reference overall (relative L2 error), and each element within 0.01 + 0.02 × the reference value.

- **Test cases:** B20p passes all 20, including odd sizes, two requests in one call, scattered memory pages and padding rows.
- **Fresh inputs:** it also passes an audit with random seeds and block selections that were never used during development. On part of the rows the reference is computed in fp64.
- **The check can fail:** a kernel that drops each query's last selected block is rejected.
- **Race checker:** NVIDIA's `racecheck` finds no errors in B20p on a full call of 7,616 rows, and compute-sanitizer's other three tools find none either. `racecheck` does catch two copies of the kernel with a deliberate race. [`results/README.md`](results/README.md) explains the runs, and `tools/racecheck.sh` repeats them.
- **In the server:** on six calls taken from a running server, B20p's error against the fp32 reference is 0.00099 to 0.00143. vLLM's own kernel has 0.00093 to 0.00135 on the same calls.
- **Answers:** on 200 LongBench-v2 questions the model scores 41.5% with B19w, the version just before the final one, and 40.0% with vLLM's default. The margin of error is ±6.8 points, so the two cannot be told apart. B20p gives the same output as B19w, bit for bit, when a call has no padding rows.

- **B21a:** it passes the same 20 test cases and the audit, and the four compute-sanitizer tools find no errors in it. `bench/qsa_nonfinite.py` tests the two problems it fixes. B21a passes that test, and B20p fails it.

The records are in [`results/correctness/`](results/correctness/), and those of B21a in [`results/b21a/`](results/b21a/).

## Server Runs

This test runs the whole model in vLLM with 61 users at once. Each user sends a different prompt of 126,000 tokens and gets 4,096 tokens back. Only the sparse attention kernel for the prompt changes between the rows. Each run starts a fresh server, and the values are averages over the runs.

| Sparse attention kernel | Runs | Output tokens per second | Median time to first token | P99 time to first token | Median time per output token | P99 time per output token | Time to first token, one user alone |
|---|---|---|---|---|---|---|---|
| vLLM default | 3 | 440.3 | 175.8 s | 343.6 s | 92.6 ms | 127.5 ms | 5.45 s |
| vLLM, best settings | 3 | 460.5 | 161.3 s | 315.9 s | 90.0 ms | 121.4 ms | 5.05 s |
| vLLM PR 75862, best settings | 3 | 467.2 | 158.7 s | 311.1 s | 88.8 ms | 119.8 ms | 4.87 s |
| **B20p** | 3 | 490.4 | 146.5 s | 287.9 s | 85.6 ms | 113.8 ms | 4.53 s |

- **Against vLLM's default,** B20p gives 11.4% more output tokens per second and a median time to first token that is 16.7% shorter.
- **Against the pull request's kernel,** it gives 5.0% more output tokens per second and a median time to first token that is 7.7% shorter.
- **Against vLLM's kernel at its best settings,** it gives 6.5% more output tokens per second and a median time to first token that is 9.2% shorter.
- **The gap is larger than the noise.** B20p's worst run is better than the best run of every other kernel, in output rate and in median time to first token.
- **The gain is smaller than for the kernel alone,** because this kernel is only one part of the work of reading a prompt.
- **The times to first token are long** because all 61 prompts arrive at the same moment and wait for each other.
- **How the kernels are connected:** a small vLLM plugin, `bench/e2e/plugin/`, replaces only the attention call for prompt tokens. A replacement kernel file pays for one extra copy of its output per call, and that copy is included in the times.

The lowest and highest run of each value are in [`results/e2e/summary.md`](results/e2e/summary.md).

## How It Got There

Times are averages over the six positions. The kernels named in the first column are in `kernels/cute_dsl/`.

| Step | Average time, µs | What changed |
|---|---|---|
| vLLM default | 8,605 | |
| vLLM, best settings | 5,486 | Only the launch settings |
| B0 | 4,552 | 16 neighbouring queries share one set of reads |
| B2p | 4,018 | The shared list of blocks is built with a bitmap instead of a sort |
| B5m | 2,990 | Data for the next tile is fetched while the tensor cores work, and the longest groups run first |
| B9c | 2,719 | Tensor-core work that no query needs is skipped, and similar queries are placed together so that more can be skipped |
| B18i | 2,418 | Fewer instructions in the main loop, and the next group starts while the last one finishes |
| B20p | 2,421 | Correct for very large caches and for padding rows. This step was not meant to be faster |

B21a came after the final benchmark, so it isn't in the table. Timed side by side with B20p in a later session, it takes 2,436.5 µs on average against 2,417.9 µs.

`results/steps/` has the timing of every attempt, including the ones that were rejected and an earlier design (A0 to A2) that kept the reads separate and was stopped at 6,601 µs.

## Reproduce

### What You Need

- **GPU:** one RTX PRO 6000 Blackwell Server Edition. The kernels are compiled for its architecture, sm_120. The kernel benchmark needs about 10 GB of GPU memory.
- **Root access:** `sudo` for locking the GPU clock and for the profiler.
- **Software:** Linux, driver 620.85.02, CUDA Toolkit 13.2, Python 3.14 and Docker. All versions are in [`env/versions.md`](env/versions.md).
- **Data for the kernel benchmark:** nothing to download. The block selections recorded from real prompts are in `bench/op/qwen4_qsa_prefill/selection.npz`. The queries, keys and values are random numbers.
- **For the server runs only:** the `Qwen/Qwen4-35B-A3B` checkpoint, the LongBench-v2 dataset (465 MB, downloaded by a script), the GPU's full 96 GB, and about 250 GB of host memory.

### Install

```bash
env/setup.sh
```

This builds `.venv` from the public vLLM Docker image. It took about 7 minutes with the image (9.7 GB) already downloaded, and the result takes 20 GB of disk. The FlashInfer baselines need a newer FlashInfer, which goes into a second environment, `.venv-fi`. This step downloads and builds FlashInfer, and took about 15 minutes:

```bash
. env/activate.sh && scripts/setup_fi_env.sh
```

### Run

Run these from the top folder of the repo, after `. env/activate.sh`.

| What | Command | Time |
|---|---|---|
| Correctness test | `pytest tests` | About 70 seconds |
| One kernel at one position | `bench/run.sh 0 quick python bench/qsa_final.py --impl "stock file:kernels/cute_dsl/B20p_qsa_padding_rows.py" --samples d69k` | 15 seconds |
| Settings sweep | `scripts/final_bench_qsa.sh 0 tune out/final-bench` | About 15 minutes |
| Final benchmark, after the sweep | `TUNED_PR=16,1,4 TUNED_B12X=2 scripts/final_bench_qsa.sh 0 final out/final-bench` | About 15 minutes |
| Audit with fresh inputs | `bench/run.sh 0 audit python bench/qsa_audit.py file:kernels/cute_dsl/B20p_qsa_padding_rows.py` | 40 seconds |
| NaN values and very large keys | `python bench/qsa_nonfinite.py file:kernels/cute_dsl/B21a_qsa_nonfinite_values.py` | 15 seconds |
| Race checker and its controls | `tools/racecheck.sh 0` | 5 minutes |
| The four sanitizer tools on B21a | `tools/sanitize_b21a.sh 0` | 4 minutes |
| Card limits | `microbench/run.sh 0` | 40 seconds |
| Server runs, 4 kernels × 3 runs | `bench/trace/fetch_longbench.sh && MODEL_DIR=<checkpoint> scripts/server_runs.sh 0` | About 3 hours 15 minutes |
| Answer test | `MODEL_DIR=<checkpoint> bench/e2e/correctness/run.sh 0` | |

The first argument of the benchmark scripts is the GPU number. They stop if another program is using that GPU.

### What To Expect

- **Time per call:** the table under "Result". On the machine used here, two rounds in opposite order agreed within 0.12% in all but one case, which differed by 0.67%.
- **Tests:** every B20p and B21a case passes, B20p fails the test for NaN values and very large keys, and both kernels with a deliberate bug are caught.
- **Other machines:** a different driver or clock changes the times. The ratios between kernels are the better thing to compare.

### Raw Data

[`results/README.md`](results/README.md) lists every results folder, what produced it and when.

## Limits

- The kernel was tested on one GPU model, one attention shape and BF16 only.
- It handles prompt tokens only. While the model writes its answer, vLLM's own kernel still runs.
- The block selections in the kernel benchmark come from two prompts of one dataset, LongBench-v2. At each of the six positions, the benchmark uses the model layer with the middle amount of overlap. Prompts whose neighbouring tokens select very different blocks would gain less.
- **B20p needs finite values and keys that are not extremely large.** B21a fixes both:
  - **NaN or infinite values:** the 16 rows of a group share their reads. In B20p, if one row selects a value that is NaN or infinite, other rows of its group can become NaN too. vLLM's kernel keeps it to the rows that select it, and so does B21a. It looks for bad rows after the main work and computes them again from their own tokens only.
  - **Very large keys:** in a test with keys around 10⁸, B20p's output contained NaN, and with keys around 10⁷ it did not. B21a had none with keys around 10⁸ and 10¹². vLLM's kernel had none with keys around 10⁸.
  - **What it costs:** B21a takes 0.8% longer on normal calls. A call that does contain a NaN is much slower, 20 to 24 ms instead of about 3 ms in a test at 69K tokens, even if only a few rows are affected.

## Layout

| Folder | Contents |
|---|---|
| `kernels/cute_dsl/` | B21a, which is the version to use, B20p, which is the version that was benchmarked, and the five earlier versions in the table above |
| `baselines/` | The kernel file of vLLM PR 75862, unchanged |
| `bench/` | Benchmark, correctness checks, recorded inputs, and the server test in `bench/e2e/` |
| `microbench/` | Programs that measure the card's limits |
| `scripts/` | The commands that produced the results, and the summaries |
| `tests/` | The correctness check as a pytest |
| `tools/` | Clock lock, profiler and memory-checker wrappers |
| `env/` | Setup scripts and versions |
| `results/` | Raw results and summaries |
| `figures/` | Charts of the results, drawn by `scripts/make_figures.py` |

## License

Apache-2.0. `baselines/vllm_pr75862_qsa.py` comes from vLLM, which has the same license.
