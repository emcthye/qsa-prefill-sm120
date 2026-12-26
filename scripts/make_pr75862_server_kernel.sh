#!/usr/bin/env bash
# Build the server-side version of vLLM PR 75862's kernel: the PR's file unchanged, plus a Model class with the forward
# signature that bench/e2e/plugin/qsa_candidate expects. One file, because serve.sh mounts one kernel file.
# Usage: scripts/make_pr75862_server_kernel.sh <block_n,splits,warps>   -> out/vllm_pr75862_server.py
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out
[[ $1 =~ ^[0-9]+,[0-9]+,[0-9]+$ ]] || { echo "config must be block_n,splits,warps" >&2; exit 2; }
{ cat baselines/vllm_pr75862_qsa.py
  cat <<P


# ---- added for the server test; everything above is vLLM PR 75862's file, unchanged ----
class Model(torch.nn.Module):
    """The PR's prompt call at the launch config the tuning sweep picked."""

    CONFIG = ($1)

    def forward(self, q, kv, indices, positions, block_table, token_to_req, output_gate):
        global _select_sm120_config
        _select_sm120_config = lambda *a: self.CONFIG  # noqa: E731  (this module only; vLLM's own table is untouched)
        rows = kv.view(kv.shape[0], kv.shape[1], 2, 2, 256)   # [blocks, page, KV head, K or V, dim]
        return qsa_sparse_paged_attention(q, rows[:, :, :, 0], rows[:, :, :, 1], indices, block_table, token_to_req,
                                          True, None, output_gate=output_gate, positions=positions, compress_ratio=4)
P
} > out/vllm_pr75862_server.py
echo "wrote out/vllm_pr75862_server.py with config $1"
