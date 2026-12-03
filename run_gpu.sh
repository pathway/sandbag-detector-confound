#!/usr/bin/env bash
# GPU host: gate, then all readings. Usage: run_gpu.sh
set -euo pipefail
cd ~/job/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
python run.py 2>&1 | grep --line-buffered -v Warning | tee ../out/run.log
