#!/usr/bin/env bash
# One server run of one sparse attention kernel (bench/e2e/serve.sh), on a freshly started server:
#   1. 61 users at once, each with a 126,000-token prompt and 4,096 output tokens
#   2. one user alone with a 126,000-token prompt and 1,024 output tokens, on five different prompts. Each prompt is new
#      to the server, because prefix caching would answer a repeated prompt without reading it again.
# Output: results/e2e/<label>/{load61,load1-r1..5}.jsonl and server.log
# Usage: bench/e2e/run_arm.sh <stock|tuned|kernel.py> <label> [gpu=0] [port=8410]      Env: MODEL_DIR (required)
set -euo pipefail
cd "$(dirname "$0")/../.."
KERNEL=$1; LABEL=$2; GPU=${3:-0}; PORT=${4:-8410}
OUT=results/e2e/$LABEL
mkdir -p "$OUT"
export NAME=qsa-e2e-g$GPU
. env/activate.sh
LOAD="python bench/e2e/load.py $MODEL_DIR --port $PORT --label $LABEL --prompt 126000"
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then echo "container $NAME already exists" >&2; exit 3; fi
bench/e2e/serve.sh "$KERNEL" "$GPU" "$PORT"
trap 'docker logs $NAME > "$OUT/server.log" 2>&1; docker stop -t 60 $NAME > /dev/null || true' EXIT
$LOAD --users 61 --gen 4096 --out "$OUT/load61.jsonl" | tail -1
for r in 1 2 3 4 5; do
  $LOAD --users 1 --offset $r --gen 1024 --out "$OUT/load1-r$r.jsonl" | tail -1
done
