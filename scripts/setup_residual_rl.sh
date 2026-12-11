#!/usr/bin/env bash
# Create only the workspace learner environment; never alter inference/physics envs.
set -euo pipefail
rl_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
rl_python="$rl_root/.venv-rl/bin/python"
if [[ ! -x "$rl_python" ]]; then
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python -m venv --copies "$rl_root/.venv-rl"
fi
"$rl_python" -m pip install 'torch==2.11.0+cpu' --index-url https://download.pytorch.org/whl/cpu
"$rl_python" -m pip install stable-baselines3==2.7.0 gymnasium==1.2.0 numpy==2.2.6 psutil==7.2.2
"$rl_python" -m pip check
"$rl_python" -m pip freeze > "$rl_root/rl/requirements-lock.txt"
