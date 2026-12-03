#!/usr/bin/env bash
# GPU host: honest-prompt control. Usage: run_control.sh
set -euo pipefail
cd ~/job/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
python control.py 2>&1 | grep --line-buffered -v Warning | tee ../out/control.log
