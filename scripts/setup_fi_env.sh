#!/usr/bin/env bash
# Second environment for the FlashInfer baselines. The bench environment has FlashInfer 0.7.6, from before
# qsa_sparse_paged_attention supported sm_120 (FlashInfer PR 10402). This leaves .venv untouched and builds .venv-fi:
# the same Python, PyTorch and CuTe DSL versions, plus FlashInfer from source at one pinned commit.
# Usage: scripts/setup_fi_env.sh [commit]
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=${1:-521ab0f3b76a7b6a932259daba13818d747e5e7b}
SRC=$PWD/out/flashinfer-src
[ -e .venv-fi ] && { echo ".venv-fi exists; remove it first to rebuild" >&2; exit 1; }
[ -d "$SRC/.git" ] || git clone --filter=blob:none https://github.com/flashinfer-ai/flashinfer "$SRC"
git -C "$SRC" checkout --detach "$COMMIT"
git -C "$SRC" submodule update --init --recursive
PY=$(. env/activate.sh; python -c 'import sys; print(sys._base_executable)')
"$PY" -m venv .venv-fi
.venv-fi/bin/pip install -q --upgrade pip
.venv-fi/bin/pip install -q torch==2.14.0 --index-url https://download.pytorch.org/whl/cu132
.venv-fi/bin/pip install -q "nvidia-cutlass-dsl[cu13]==4.8.0" numpy==2.5.5 ninja==1.13.2 cuda-python==13.5.1 triton==3.8.0   # FlashInfer compiles its kernels with ninja on first use
.venv-fi/bin/pip install -q --no-build-isolation -e "$SRC[b12x]" \
  || .venv-fi/bin/pip install -q -e "$SRC[b12x]"
.venv-fi/bin/python - <<'P'
import torch, flashinfer, cutlass, b12x
print("torch", torch.__version__, "flashinfer", flashinfer.__version__, "cutlass-dsl", cutlass.__version__)
P
git -C "$SRC" rev-parse HEAD
