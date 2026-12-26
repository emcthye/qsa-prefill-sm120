#!/usr/bin/env bash
# Sparse-attention overlap test, step 1: dump the top-k selection of every prefill step of two real 126K-token
# prompts under the 61-user setup (bench/e2e/serve_config.sh), then analyse with overlap.py.
# Usage: bench/study/qsa_overlap/run.sh [gpu=1] [port=8412]
set -uo pipefail
cd "$(dirname "$0")/../../.."
. env/activate.sh
export MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the Qwen4-35B-A3B checkpoint directory} NAME=qsa-dump
GPU=${1:-1}; PORT=${2:-8412}; R=$PWD; S=bench/study/qsa_overlap; D=out/qsa_dump
mkdir -p $D results/study/qsa-overlap && rm -f $D/*.pt $D/ARM
echo "$(date +%T) start server on GPU $GPU"
DOCKER_ARGS="-v $R/$S/plugin:/repo/plugin:ro -e PYTHONPATH=/repo/plugin -v $R/$D:/repo/dump -e QSA_DUMP_DIR=/repo/dump"   bench/e2e/serve_config.sh "$GPU" "$PORT" || { docker logs $NAME 2>&1 | tail -30; exit 1; }
ls $D   # must be empty
touch $D/ARM
python -c "import sys; sys.path.insert(0, 'bench/e2e'); import load; load.prompts('$MODEL_DIR', 2, 126000)"   # writes data/e2e/prompts-2x126000.json
python $S/send.py $PORT 2 data/e2e/prompts-2x126000.json
sleep 5; rm -f $D/ARM
docker logs $NAME > $D/server.log 2>&1; docker stop -t 60 $NAME > /dev/null
echo "$(date +%T) dumped $(ls $D/*.pt | wc -l) files"
