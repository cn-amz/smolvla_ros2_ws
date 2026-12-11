#!/usr/bin/env bash
# Build an isolated runtime. Never upgrades the shared robot/policy environments.
set -euo pipefail
SMOLVLA_WS=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SMOLVLA_BASE_PYTHON=${SMOLVLA_BASE_PYTHON:-/home/kaly-guo/anaconda3/envs/mujoco_ur5_py312/bin/python}
SMOLVLA_RUNTIME="$SMOLVLA_WS/.venv-mujoco313"
SMOLVLA_SOURCES="$SMOLVLA_WS/.runtime-src"
SMOLVLA_NATIVE="$SMOLVLA_SOURCES/mujoco-3.13.0"
SMOLVLA_PATCH="$SMOLVLA_WS/scripts/patches/mujoco-3.13-flex-rotation-seed.patch"
"$SMOLVLA_BASE_PYTHON" -m venv --system-site-packages "$SMOLVLA_RUNTIME"
"$SMOLVLA_RUNTIME/bin/python" -m pip install 'mujoco==3.13.0'
mkdir -p "$SMOLVLA_SOURCES"
if [[ ! -d "$SMOLVLA_NATIVE/.git" ]]; then
  git clone --depth 1 --branch 3.13.0 https://github.com/google-deepmind/mujoco.git "$SMOLVLA_NATIVE"
fi
[[ $(git -C "$SMOLVLA_NATIVE" rev-parse HEAD) == 123347c0eeab7e13c8da0828ab593bbd95bcf335 ]]
if git -C "$SMOLVLA_NATIVE" apply --check "$SMOLVLA_PATCH" 2>/dev/null; then
  git -C "$SMOLVLA_NATIVE" apply "$SMOLVLA_PATCH"
else
  git -C "$SMOLVLA_NATIVE" apply --reverse --check "$SMOLVLA_PATCH"
fi
cmake -S "$SMOLVLA_NATIVE" -B "$SMOLVLA_NATIVE/build" -DCMAKE_BUILD_TYPE=Release \
  -DMUJOCO_BUILD_EXAMPLES=OFF -DMUJOCO_BUILD_TESTS=OFF -DMUJOCO_BUILD_SIMULATE=OFF
cmake --build "$SMOLVLA_NATIVE/build" --target mujoco -j 6
if [[ ! -f "$SMOLVLA_SOURCES/mujoco-3.13.0.tar.gz" ]]; then
  "$SMOLVLA_RUNTIME/bin/python" -m pip download --no-binary=mujoco --no-deps \
    'mujoco==3.13.0' -d "$SMOLVLA_SOURCES"
fi
# Official sdist includes generated binding headers absent from the git tree.
"$SMOLVLA_RUNTIME/bin/python" - "$SMOLVLA_SOURCES" <<'PY'
import sys, tarfile
from pathlib import Path
root = Path(sys.argv[1])
target = root / 'python-sdist'
if not (target / 'mujoco-3.13.0/setup.py').exists():
    with tarfile.open(root / 'mujoco-3.13.0.tar.gz') as archive:
        archive.extractall(target, filter='data')
setup = target / 'mujoco-3.13.0/setup.py'
setup.write_text(setup.read_text().replace("f'-j{os.cpu_count()}'", "'-j6'"))
PY
# Rebuild bindings too: the official Linux wheel uses libc++, whereas the local
# compiler uses libstdc++. Replacing only libmujoco would corrupt MjSpec strings.
MUJOCO_PATH="$SMOLVLA_NATIVE" \
MUJOCO_PLUGIN_PATH="$SMOLVLA_RUNTIME/lib/python3.12/site-packages/mujoco/plugin" \
  "$SMOLVLA_RUNTIME/bin/python" -m pip install --no-deps --no-cache-dir \
    "$SMOLVLA_SOURCES/python-sdist/mujoco-3.13.0"
"$SMOLVLA_RUNTIME/bin/python" - "$SMOLVLA_PATCH" <<'PY'
import hashlib, json, sys
from pathlib import Path
import mujoco
library = Path(mujoco.__file__).parent / 'libmujoco.so.3.13.0'
metadata = dict(mujoco=mujoco.__version__, source_commit='123347c0eeab7e13c8da0828ab593bbd95bcf335',
                patch='scripts/patches/mujoco-3.13-flex-rotation-seed.patch',
                patch_sha256=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),
                library_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
(Path(sys.prefix) / 'softbody-runtime.json').write_text(json.dumps(metadata, indent=2) + '\n')
print(json.dumps(metadata, indent=2))
PY
PYTHONPATH="$SMOLVLA_WS/src/smolvla_mujoco_bridge${PYTHONPATH:+:$PYTHONPATH}" \
  "$SMOLVLA_RUNTIME/bin/python" -m unittest discover \
    -s "$SMOLVLA_WS/src/smolvla_mujoco_bridge/test" -p test_softbody_robot_scene.py
