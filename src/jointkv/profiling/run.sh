#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p profiling
NSYS=${NSYS:-"$PWD/tools/nsight/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys"}
"$NSYS" --version > profiling/nsight-version.txt
variants=("$@")
if [ ${#variants[@]} -eq 0 ]; then variants=(hf combined jointkv); fi
for variant in "${variants[@]}"; do
  args=(--method hf)
  if [ "$variant" = combined ]; then args=(--method custom --ratio 0.20833333333333334 --distance 1 --fixed); fi
  if [ "$variant" = jointkv ]; then args=(--method custom --ratio 0.1875 --distance 2); fi
  "$NSYS" profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite=true -o "profiling/14b-$variant" \
    .venv/bin/python -m jointkv.profiling.capture_decode "${args[@]}"
  "$NSYS" stats --report cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_gpu_kern_sum \
    "profiling/14b-$variant.nsys-rep" > "profiling/14b-$variant-summary.txt"
done

.venv/bin/python -m jointkv.profiling.analyze > profiling/analysis.log
