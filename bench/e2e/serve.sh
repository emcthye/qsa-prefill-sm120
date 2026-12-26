#!/usr/bin/env bash
# Start the 61-user server (bench/e2e/serve_config.sh) with one choice of sparse attention kernel for the prompt rows:
#   stock          vLLM's own Triton kernel with the launch settings vLLM picks
#   tuned          the same kernel at the best launch settings of the sweep (block size 16, 1 split, 4 warps)
#   <kernel.py>    a kernel file with a class Model, for example kernels/cute_dsl/B20p_qsa_padding_rows.py
# Nothing else differs between the choices. All of them run the mixture-of-experts layers on vLLM's Triton backend with
# the tile sizes in bench/configs. The plugin in bench/e2e/plugin logs which kernel every kind of call used.
# Usage: bench/e2e/serve.sh <stock|tuned|kernel.py> [gpu=0] [port=8410]
# Env:   MODEL_DIR (required)  NAME (container name)
#        QSA_CHECK=<N>  also compare N calls with an fp32 reference inside the server (slow: never while timing)
set -euo pipefail
cd "$(dirname "$0")/../.."
KERNEL=$1; GPU=${2:-0}; PORT=${3:-8410}; R=$PWD
export NAME=${NAME:-qsa-e2e}
ARGS=(-v "$R/bench/configs:/repo/configs:ro" -e VLLM_TUNED_CONFIG_FOLDER=/repo/configs)
if [ "$KERNEL" != stock ]; then
  ARGS+=(-v "$R/bench/e2e/plugin:/repo/plugin:ro" -e PYTHONPATH=/repo/plugin)
  if [ "$KERNEL" = tuned ]; then
    ARGS+=(-e QSA_CANDIDATE=tuned)
  else
    [ -f "$KERNEL" ] || { echo "no such kernel file: $KERNEL" >&2; exit 2; }
    ARGS+=(-v "$(realpath "$KERNEL"):/repo/qsa_kernel.py:ro" -e QSA_CANDIDATE=/repo/qsa_kernel.py -e QSA_FULL_KV=1)
  fi
  if [ -n "${QSA_CHECK:-}" ]; then
    ARGS+=(-v "$R/bench/op/qwen4_qsa_prefill:/repo/qsa_op:ro" -e "QSA_CHECK=$QSA_CHECK")
  fi
fi
export DOCKER_ARGS="${ARGS[*]}"
exec bench/e2e/serve_config.sh "$GPU" "$PORT" --moe-backend triton
