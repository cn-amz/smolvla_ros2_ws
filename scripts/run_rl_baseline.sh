#!/usr/bin/env bash
# Simulation-only resource probe, with the original runtime's GPU library paths.
set -euo pipefail
probe_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
probe_python="/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python"
probe_site="/home/kaly-guo/anaconda3/envs/smolvla_ur5e/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$probe_site/nvidia/cu13/lib:$probe_site/nvidia/cudnn/lib:$probe_site/tensorrt_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$probe_python" -u "$probe_root/scripts/rl_baseline.py" "$@"
