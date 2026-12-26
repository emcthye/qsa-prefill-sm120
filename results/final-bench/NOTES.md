# Final Bench Of The Sparse Attention Prefill Call: Notes

- **When and where:** 22 December 2026, one NVIDIA RTX PRO 6000 Blackwell Server Edition, driver 620.85.02.
- **What ran:** `scripts/final_bench_qsa.sh` in three modes, `tune`, `final` and `default-clock`. The tables are in `tuning.md` and `summary.md`.
- **Timing:** each value is the median of 30 CUDA graph replays. "Cold" flushes the L2 cache before each replay, and "warm" replays back to back. The final bench ran in two rounds, the second in reverse order, on one GPU.
- **Clock:** locked at 2,250 MHz. The telemetry reads 2,242 MHz under load.
- **Spread:** the two rounds differ by at most 0.12% in every cell but one. The exception is B20p in the FlashInfer environment at depth 0, at 0.67%.
- **Correctness:** every row in the final bench passes the gate.
- **Tuning:** the stock kernel and the vLLM pull request's kernel each ran at 64 launch settings plus their own, at six depths with 10 replays. For each kernel, 49 of 65 passed at every depth. The other 16 are the settings with a block size of 128, and in both sweeps every failure was a request for more shared memory than the chip has. The two sweeps ran at the same time on two GPUs of the same model, because settings are only compared within one kernel.
- **Two environments:** the vLLM kernels ran with FlashInfer 0.7.6 installed, and the FlashInfer kernels with 0.7.8 built from commit `521ab0f3b76a7b6a932259daba13818d747e5e7b`. B20p ran in both and gave the same average within 0.1%.
- **In the baselines' favour:** the conversion from block IDs to token positions for both FlashInfer kernels is not timed. The b12x kernel does not apply the output gate, so `fi_b12x` leaves it out and `fi_b12x_gated` includes it.

## Default Clock, 69K Tokens Before The Chunk, Cold

| Kernel | Median, µs | p10 to p90, µs | B20p speed-up |
|---|---|---|---|
| Stock | 8,617.7 | 8,611.3 to 8,624.1 | 3.26× |
| vLLM pull request 75862, tuned | 4,748.3 | 4,747.0 to 4,752.3 | 1.80× |
| B20p | 2,644.0 | 2,638.8 to 2,797.5 | |

Without a lock the clock moves between about 2,310 and 2,392 MHz, so these values vary more than the locked ones.
