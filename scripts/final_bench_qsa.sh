#!/usr/bin/env bash
# Tuning sweep and final bench of the sparse attention prefill call, on one GPU, in one session.
#   tune   every launch setting of each tunable baseline at all six depths (cold only, 10 replays)
#   final  every baseline and milestone kernel, ROUNDS rounds; even rounds run the list in reverse, so slow drift does
#          not favour either end; 30 replays per timing; SM clock locked at 2250 MHz by bench/run.sh
#   default-clock  stock, the best existing baseline and B20p without a clock lock, at one depth
# It stops when another process is on the GPU. It never stops that process. Run again with the same folder, it skips the
# steps that finished and repeats an interrupted one.
# Usage: scripts/final_bench_qsa.sh <gpu> tune|final|default-clock [out_dir=results/qsa/final-<UTC date>]
# Env:   ROUNDS (2)  TUNED_STOCK (16,1,4)  TUNED_PR  TUNED_B12X: the settings the sweep picked (final needs all three)
#        FAMILY (tune: any of "stock pr75862 b12x", default all)
#        BEST (default-clock: the best existing baseline, e.g. "stock@16,1,4")  DEPTH (default-clock: d69k)
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=$1; MODE=$2; OUT=${3:-results/qsa/final-$(date -u +%Y%m%d)}
ROUNDS=${ROUNDS:-2}
VLLM_PY=$PWD/.venv/bin/python; FI_PY=$PWD/.venv-fi/bin/python
mkdir -p "$OUT"
K=kernels/cute_dsl
B20P=file:$K/B20p_qsa_padding_rows.py

guard() {  # the GPU must be free before every step
  local busy; busy=$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
  if [ -n "$busy" ]; then echo "STOPPED: GPU $GPU is in use: $busy" | tee -a "$OUT/STOPPED"; exit 3; fi
}
one() {  # one <python> <label> <impls> [extra args]
  local py=$1 label=$2 impls=$3; shift 3
  if grep -qx 'exit=0' "$OUT/$label.done" 2>/dev/null; then echo "$label already done, skipped"; return; fi
  rm -f "$OUT/$label.jsonl"   # a partial file from an interrupted step
  guard
  local tools=""; [ "$py" = "$FI_PY" ] && tools="env NINJA_DIR=$PWD/.venv-fi/bin scripts/with_ninja.sh"
  bench/run.sh "$GPU" "qsa-$label" $tools "$py" bench/qsa_final.py --impl "$impls" --tag "$label" --out "$OUT/$label.jsonl" "$@" \
    > "$OUT/$label.log" 2>&1
  echo "exit=$?" > "$OUT/$label.done"
  echo "$(date -u +%T) $label $(cat "$OUT/$label.done")"
}
env_record() {
  { echo "$MODE started $(date -u +%FT%TZ) gpu=$GPU rounds=$ROUNDS sm_mhz=${SM_MHZ:-2250}"
    nvidia-smi -i "$GPU" --query-gpu=name,driver_version,vbios_version,clocks.max.sm,power.limit,persistence_mode --format=csv
    git -C out/flashinfer-src rev-parse HEAD
    sha256sum $K/B*_qsa_*.py bench/qsa_bench.py bench/qsa_final.py baselines/*.py; } >> "$OUT/env.txt" 2>&1
}

guard; env_record
case $MODE in
tune)
  CFG=""; for b in 16 32 64 128; do for s in 1 2 4 8; do for w in 1 2 4 8; do CFG="$CFG $b,$s,$w"; done; done; done
  S=stock; P=pr75862; for c in $CFG; do S="$S stock@$c"; P="$P pr75862@$c"; done
  F=${FAMILY:-stock pr75862 b12x}   # one family per GPU can run at once: settings are only compared within a family
  case " $F " in *" stock "*) one "$VLLM_PY" tune-stock "$S" --reps 10 --cold-only ;; esac
  case " $F " in *" pr75862 "*) one "$VLLM_PY" tune-pr75862 "$P" --reps 10 --cold-only ;; esac
  case " $F " in *" b12x "*) one "$FI_PY" tune-b12x "fi_b12x@1 fi_b12x@2 fi_b12x@4" --reps 10 --cold-only ;; esac
  python3 scripts/summarize_final_qsa.py --tune "$OUT" | tee "$OUT/tuning.md" ;;
final)
  : "${TUNED_PR:?run tune first}" "${TUNED_B12X:?run tune first}"
  LIST="V|stock V|stock@${TUNED_STOCK:-16,1,4} V|pr75862 V|pr75862@$TUNED_PR F|fi_default F|fi_b12x F|fi_b12x@$TUNED_B12X
        F|fi_b12x_gated@$TUNED_B12X F|$B20P"
  for m in B0_qsa_grouped_plain B2p_qsa_grouped_bitmap_prep B5m_qsa_persistent_mbarrier_ring B9c_qsa_skip_zfill_rowperm \
           B18i_qsa_overlapped_item_boundary B20p_qsa_padding_rows; do LIST="$LIST V|file:$K/$m.py"; done
  [ "$TUNED_B12X" = 2 ] && LIST=$(echo $LIST | sed 's/F|fi_b12x@2 //')   # 2 is b12x's own default: do not time it twice
  LIST=$(echo $LIST | tr ' ' '\n' | awk '!seen[$0]++' | tr '\n' ' ')
  REV=""; for x in $LIST; do REV="$x $REV"; done
  for r in $(seq "$ROUNDS"); do
    if [ $((r % 2)) = 1 ]; then O=$LIST; else O=$REV; fi
    for x in $O; do
      impl=${x#*|}; e=${x%%|*}; py=$VLLM_PY; [ "$e" = F ] && py=$FI_PY
      n=$(basename "${impl#file:}" .py | tr '@,' '--')
      one "$py" "r$r-$e-$n" "$impl"
    done
  done
  python3 scripts/summarize_final_qsa.py "$OUT" | tee "$OUT/summary.md" ;;
default-clock)
  : "${BEST:?set BEST to the best existing baseline}"
  export SM_MHZ=default
  py=$VLLM_PY; case $BEST in fi_*) py=$FI_PY ;; esac
  one "$VLLM_PY" defclk-stock stock --samples "${DEPTH:-d69k}"
  one "$py" defclk-best "$BEST" --samples "${DEPTH:-d69k}"
  one "$VLLM_PY" defclk-B20p "$B20P" --samples "${DEPTH:-d69k}" ;;
*) echo "mode must be tune, final or default-clock" >&2; exit 2 ;;
esac
echo "QSA_BENCH_DONE $MODE $OUT"
