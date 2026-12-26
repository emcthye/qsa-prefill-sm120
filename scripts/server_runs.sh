#!/usr/bin/env bash
# The server comparison: four sparse attention kernels, RUNS runs each, every run on a freshly started server. The order
# rotates from run to run, so that a slow drift of the machine is spread over all four.
# It stops when another process is on the GPU, and never stops that process. Run again, it skips the finished runs.
# Usage: scripts/server_runs.sh <gpu> [runs=3] [port=8410]
# Env:   MODEL_DIR (required)  PREFIX (default "rerun": results go to results/e2e/<PREFIX>-<kernel>-r<run>)
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=$1; RUNS=${2:-3}; PORT=${3:-8410}; P=${PREFIX:-rerun}
: "${MODEL_DIR:?set MODEL_DIR to the Qwen4-35B-A3B checkpoint directory}"
[ -f out/vllm_pr75862_server.py ] || scripts/make_pr75862_server_kernel.sh 16,1,4
TAGS=(stock tuned pr75862 b20p)
KERNELS=(stock tuned out/vllm_pr75862_server.py kernels/cute_dsl/B20p_qsa_padding_rows.py)
for run in $(seq "$RUNS"); do
  for j in 0 1 2 3; do
    i=$(( (run - 1 + j) % 4 )); label=$P-${TAGS[$i]}-r$run
    if [ -s "results/e2e/$label/load1-r5.jsonl" ]; then echo "$label already done, skipped"; continue; fi
    busy=$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name --format=csv,noheader)
    if [ -n "$busy" ]; then echo "STOPPED before $label: GPU $GPU is in use: $busy"; exit 3; fi
    echo "$(date -u +%T) start $label"
    if bench/e2e/run_arm.sh "${KERNELS[$i]}" "$label" "$GPU" "$PORT"; then echo "$(date -u +%T) done $label"
    else echo "$(date -u +%T) FAILED $label"; fi
    sleep 20
  done
done
python3 scripts/e2e_summary.py --prefix "$P" | tee "results/e2e/$P-summary.md"
