#!/usr/bin/env bash
# Run compute-sanitizer's racecheck on B20p and on its three control forms (see bench/qsa_race_controls.py), then on
# B20p with more rows, other prompt positions and padding rows, and last on a full call of 7,616 rows. In the smaller
# calls each block handles at most one piece of work, so only the full call checks how a block reuses its buffers.
# --kernel-name limits the check to this kernel's own launches. Without it racecheck also follows PyTorch's kernels, and the
# full call takes more than 20 minutes.
# Usage: tools/racecheck.sh [gpu]    Logs: out/race-controls/*.log
set -uo pipefail
cd "$(dirname "$0")/.."
. env/activate.sh
export CUDA_VISIBLE_DEVICES=${1:-0}
mkdir -p out/race-controls
check() {  # log name, then the arguments of qsa_race_controls.py
  local log=out/race-controls/$1.log; shift
  "$CUDA_HOME/bin/compute-sanitizer" --tool racecheck --racecheck-report ${REPORT:-analysis} --racecheck-num-workers 32 \
    --kernel-name kernel_substring=cutlass_kernel --print-limit 20 --report-api-errors no \
    --target-processes all python -W ignore bench/qsa_race_controls.py "$@" > "$log" 2>&1
}
for form in B20p offset early nowait; do check $form $form & done
wait
check d23k-129 B20p d23k 129 &
check d114k-129 B20p d114k 129 &
check d69k-300 B20p d69k 300 &
check d46k-129-padding B20p d46k 129 padding &
wait
REPORT=all check d69k-7616 B20p d69k 7616
# A run that printed no output line did not finish, so its report says nothing.
for log in B20p offset early nowait d23k-129 d114k-129 d69k-300 d46k-129-padding d69k-7616; do
  echo "$log: $(grep "output within" out/race-controls/$log.log || echo "DID NOT RUN") | $(grep "RACECHECK SUMMARY" out/race-controls/$log.log | sed 's/^=* *//')"
done
