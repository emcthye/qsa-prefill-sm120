#!/usr/bin/env bash
# Answer check: the same 200 LongBench-v2 questions with greedy decoding on vLLM's default sparse attention kernel, the
# tuned one and one kernel file, each on its own fresh server. The first 40 questions are asked twice on every server,
# to show how often one kernel disagrees with itself.
# Usage: bench/e2e/correctness/run.sh [gpu=0] [port=8410]
# Env:   MODEL_DIR (required)  KERNEL (default B20p)  OUT (default out/correctness)
set -uo pipefail
cd "$(dirname "$0")/../../.."
. env/activate.sh
: "${MODEL_DIR:?set MODEL_DIR to the Qwen4-35B-A3B checkpoint directory}"
GPU=${1:-0}; PORT=${2:-8410}; S=bench/e2e/correctness; C=${OUT:-out/correctness}
KERNEL=${KERNEL:-kernels/cute_dsl/B20p_qsa_padding_rows.py}
export NAME=qsa-e2e-g$GPU
CL="python $S/client.py $MODEL_DIR --port $PORT --items 200 --cap 48000 --gen 96"
mkdir -p "$C"
$CL --out /dev/null --build-only
arm() {  # arm <label> <kernel>
  mkdir -p "$C/$1"
  if bench/e2e/serve.sh "$2" "$GPU" "$PORT"; then
    $CL --out "$C/$1/r1.jsonl" --salt r1
    $CL --out "$C/$1/r2.jsonl" --salt r2 --limit 40
    docker logs "$NAME" > "$C/$1/server.log" 2>&1; docker stop -t 60 "$NAME" > /dev/null; sleep 10
  else
    echo "$1 failed to start" >&2; exit 1
  fi
}
arm stock stock; arm tuned tuned; arm candidate "$KERNEL"
python $S/analyse.py "$C" stock tuned candidate | tee "$C/analysis.jsonl"
