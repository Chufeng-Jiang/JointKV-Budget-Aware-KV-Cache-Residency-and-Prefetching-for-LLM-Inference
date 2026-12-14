#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv --python 3.11.15 .venv
if [ ! -d vendor/transformers/.git ]; then
  mkdir -p vendor
  git clone --depth 1 --branch v4.57.3 https://github.com/huggingface/transformers.git vendor/transformers
fi
test "$(git -C vendor/transformers rev-parse HEAD)" = "47b0e478f324b54f177ea7998a0791870fdd0324"
uv pip install --python .venv/bin/python -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python --no-deps -e .
mkdir -p results logs profiling
.venv/bin/python -m jointkv.integration.patch_transformers
.venv/bin/python -m pytest -q
