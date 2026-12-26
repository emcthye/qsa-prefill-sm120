#!/usr/bin/env bash
# compute-sanitizer on B21a: memcheck, synccheck and initcheck on a call of 7,616 rows that contains NaN values, and
# racecheck on 300 rows with NaN values and on a full call without them. All five run at the same time.
# Usage: tools/sanitize_b21a.sh [gpu]    Logs: out/sanitize-b21a/*.log
set -uo pipefail
cd "$(dirname "$0")/.."
. env/activate.sh
export CUDA_VISIBLE_DEVICES=${1:-0}
OUT=out/sanitize-b21a
mkdir -p $OUT
check() {  # log name, tool, extra options, then the arguments of qsa_sanitize_b21a.py
  local log=$OUT/$1.log tool=$2 opts=$3; shift 3
  "$CUDA_HOME/bin/compute-sanitizer" --tool $tool $opts --print-limit 20 --report-api-errors no \
    --target-processes all python -W ignore bench/qsa_sanitize_b21a.py "$@" > "$log" 2>&1
  echo "$(basename $log): exit $? | $(grep ' ran, ' $log || echo "DID NOT RUN") | $(grep SUMMARY $log | tail -1 | sed 's/^=* *//')"
}
OURS="--kernel-name kernel_substring=cutlass_kernel"   # only this kernel's launches, not PyTorch's own
# Without PyTorch's caching, memcheck sees the real end of every buffer.
PYTORCH_NO_CUDA_MEMORY_CACHING=1 check memcheck-nan memcheck "$OURS" 7616 &
PYTORCH_NO_CUDA_MEMORY_CACHING=1 check synccheck-nan synccheck "$OURS" 7616 &
PYTORCH_NO_CUDA_MEMORY_CACHING=1 check initcheck-nan initcheck "" 7616 &
check racecheck-nan-300 racecheck "--racecheck-report all --racecheck-num-workers 16 $OURS" 300 &
check racecheck-7616 racecheck "--racecheck-report all --racecheck-num-workers 32 $OURS" 7616 clean &
wait
