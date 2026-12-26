#!/usr/bin/env bash
# Build .venv, the environment of every measurement except the FlashInfer rows: the Python packages of the public vLLM
# image, copied out of it, so the kernel bench and the server run exactly the same vLLM, PyTorch, Triton and CuTe DSL.
# Needs: Docker, Python 3.14, CUDA Toolkit 13.2 (CUDA_HOME) and about 30 GB of disk. Usage: env/setup.sh
# The FlashInfer rows need a second environment: scripts/setup_fi_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=${VLLM_IMAGE:-vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae}
[ -e .venv ] && { echo ".venv exists; remove it first to rebuild" >&2; exit 1; }
docker pull "$IMAGE"
python3.14 -m venv .venv
C=$(docker create "$IMAGE")
trap 'docker rm "$C" > /dev/null' EXIT
docker cp "$C:/usr/local/lib/python3.14/dist-packages/." .venv/lib/python3.14/site-packages/
.venv/bin/python -m pip install -q pytest
.venv/bin/python - <<'P'
import cutlass, torch, triton, vllm
print("torch", torch.__version__, "triton", triton.__version__, "cutlass-dsl", cutlass.__version__, "vllm", vllm.__version__)
P
echo "done: . env/activate.sh"
