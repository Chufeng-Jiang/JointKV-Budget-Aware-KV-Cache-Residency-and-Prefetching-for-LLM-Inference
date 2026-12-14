#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache tools/nsight
curl -fL --retry 2 --max-time 180 \
  https://developer.nvidia.com/downloads/assets/tools/secure/nsight-systems/2026_6/nsightsystems-linux-cli-public-2026.6.1.251-39333969.deb \
  -o .cache/nsight-2026.6.1.deb
dpkg-deb -x .cache/nsight-2026.6.1.deb tools/nsight
tools/nsight/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys --version
