# Results

| Folder | What it holds | Produced by | Measured |
|---|---|---|---|
| `final-bench/` | Every baseline and the six kernels in this repo at six prompt positions, the settings sweep, and one position without the clock lock. `summary.md` and `tuning.md` are the tables, and `NOTES.md` explains them | `scripts/final_bench_qsa.sh` | 22 December 2026, driver 620.85.02 |
| `e2e/` | The server runs. `summary.md` is the table, and `call-paths.txt` shows how many calls each run made | `scripts/server_runs.sh` | 22 December 2026, driver 620.85.02 |
| `steps/` | One timing file per attempt, kept or rejected, and the correctness cases of each in `gate/`. `stock` is vLLM's default and `stock-tuned` its best settings | `bench/qsa_bench.py`, `bench/qsa_gate.py` | 9 and 10 December 2026, in several sessions |
| `correctness/` | Test cases, audit and memory check of B20p, a kernel with a deliberate bug, the check inside the server, and the LongBench-v2 answers | `bench/qsa_gate.py`, `bench/qsa_audit.py`, `tools/sanitize.sh`, `bench/e2e/` | 10 December 2026 |
| `b21a/` | B21a, the version of B20p that keeps a NaN to the rows that select it and handles very large keys. `gate.jsonl` and `audit.jsonl` are the test cases and the audit. `nonfinite-B21a.jsonl` and `nonfinite-B20p.jsonl` are the test of the two problems, which B20p fails. `timing-r1.jsonl` and `timing-r2.jsonl` time both kernels in opposite order, `timing-nan.jsonl` times a call with NaN values, and `sanitizer/` holds the five logs of compute-sanitizer | `bench/qsa_gate.py`, `bench/qsa_audit.py`, `bench/qsa_nonfinite.py`, `bench/qsa_final.py`, `tools/sanitize_b21a.sh` | 26 December 2026, driver 620.85.02 |
| `study/qsa-overlap/` | How much the selections of neighbouring queries overlap, on two real prompts | `bench/study/qsa_overlap/` | 9 December 2026 |
| `study/qsa-tune/` | An earlier settings sweep of vLLM's kernel at two positions. `final-bench/tuning.md` replaces it | `bench/study/qsa_tune/tune.py` | 9 December 2026 |
| `study/stock-prefill/` | The time of every kernel in one prompt step of vLLM's default, from vLLM's profiler | vLLM's profiler, 9 steps | December 2026 |
| `flashinfer-backend/` | B20p adapted to FlashInfer's `qsa_sparse_paged_attention`. `recorded-calls.jsonl` compares it with B20p on the six benchmark calls: the output is bit-identical and it takes about 3% longer, because it reads token positions instead of block numbers. `synthetic.csv` compares it with FlashInfer's default backend on made-up selections with 0% to 90% shared blocks. The files that start with `main-` repeat both on FlashInfer's main branch at `7a651a1fe`, where the default backend is 0.7% faster (7,438.0 µs on average). They time the version of the backend that handles very large keys correctly and keeps a NaN to the rows that select it, which takes about 0.5% longer. Its output is no longer bit-identical to B20p's, and it is equally accurate. `main-b12x.jsonl` and `main-b12x-gated.jsonl` time FlashInfer's `b12x` kernel there, without and with the output gate. The `main-` files were run after the change to one line that is described under "Race checker" below | The backend's own benchmark in FlashInfer | 22 and 26 December 2026 |
| `profiles/` | A few Nsight Compute counters for B0 and B20p at the 69K position. The full reports are attached to the v1.0 release | `tools/ncu.sh`, `tools/ncu_counters.py` | 9 December (B0) and 22 December 2026 (B20p) |
| `microbench/` | The card's measured limits | `microbench/run.sh` | 4 December 2026, driver 595.112.07 |

**Which numbers to quote:** the ones in `final-bench/`, because they come from one session. The files in `steps/` come from several sessions and show the order of the work.

**File hashes:** `final-bench/env.txt` lists the hash of every kernel file that was timed. The kernel files in this repo differ from those only in comments and docstrings, so their hashes are different. The build of this repo checks that the code is the same.

**Deliberate bug:** `correctness/ctl_drop_last_block.jsonl` is a kernel that drops each query's last selected block. It fails 15 of 17 cases, as it should. The two it passes are a query with no blocks to drop, and the case that only asks for the same output twice.

**Card limits:** the microbenchmarks were repeated on 22 December 2026 with driver 620.85.02, the driver of the final benchmark. The highest rate of each one was within 0.2% of the value in `microbench/`.

**Memory check:** the memory checker ran on the two cases with padding rows and found 0 errors (`B20p-memcheck.txt`).

**The other sanitizer tools:** on 26 December 2026, compute-sanitizer's `memcheck`, `initcheck` and `synccheck` each found 0 errors on three B20p calls (`correctness/sanitizer/`, made with `bench/qsa_sanitize_cases.py`) and on a full call of 7,616 rows (`correctness/sanitizer/full-size/`).

**Race checker:** `correctness/race-controls/` holds the runs of `racecheck` from the same day, made with `tools/racecheck.sh`:

- `B20p.log`: the kernel unchanged gives 0 errors and correct output. `sizes.txt` lists this run and five more, with other prompt positions, padding rows and up to 7,616 rows. All six give 0 errors.
- `d69k-7616.log`: the full call. In the smaller calls each block handles at most one piece of work, so only this one checks that a block reuses its buffers safely.
- `early.log`: each thread signals the barrier without waiting for its copies to land, which is a real race. This gives 60 errors. The output happened to be correct.
- `nowait.log`: nobody waits at one slot's barrier, which is a real race. This gives 10 errors and wrong output.
- `offset.log`: the barriers, their order and the instruction are those of B20p, but the barrier's address is compiled as a register plus an offset. This gives 60 errors and correct output. These reports are false alarms.

The number of errors in the last three can differ by one or so from run to run.

**One line of B20p changed after the final benchmark.** It used to be compiled in the form of `offset.log`. The address now goes through a broadcast within the warp, so that the compiler doesn't fold the offset into the instruction. `timing.jsonl` compares the kernel before (`folded_offset`) and after (`broadcast`): the output is bit-identical on all six calls, and the average time is 2,420.5 µs before and 2,418.8 µs after. The changed kernel passes all 20 test cases and all 32 audit cases. The final benchmark, the server runs and the profiles used the kernel before the change.

**Answer test:** `correctness/longbench-B19w.jsonl` compares vLLM's default (`stock`), its best settings (`tuned`) and B19w. The answers were cut at 96 tokens, so 40, 39 and 46 of the 200 questions got no answer and count as wrong.

**Order of the server runs:** the runs of vLLM's default, the pull request's kernel and B20p took turns. The third run of the default failed because Docker restarted, so it was repeated later, and it agrees with the first two. The three runs of vLLM's best settings came after that, one after the other. `scripts/server_runs.sh` makes all four take turns.

**In the server files,** use `usage.completion_tokens` for the number of output tokens. The `tokens` field is 1% to 2% lower, because some tokens carry no text and are not counted there.
