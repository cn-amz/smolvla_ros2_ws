"""Replay a saved policy step without ROS, a viewer, or hardware access."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/smolvla_mujoco_bridge'))
sys.path.insert(0, '/home/kaly-guo/CodeSpcae/gello_teleop')
from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment
from smolvla_mujoco_bridge.softbody_mesh import signed_volumes


def replay(path):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata']))
        before, action = saved['before'].copy(), saved['action'].copy()
        expected_failed = saved['failed'].copy()
    if metadata['mujoco'] != mujoco.__version__:
        raise RuntimeError('Replay requires the same MuJoCo runtime as the snapshot')
    library = Path(mujoco.__file__).parent / f'libmujoco.so.{mujoco.__version__}'
    if metadata.get('library_sha256') != hashlib.sha256(library.read_bytes()).hexdigest():
        raise RuntimeError('Replay runtime library hash differs or is missing')
    # Legacy snapshots predate the mount-contact correction. Replay the
    # original physics by default rather than silently changing the model.
    config = dict(metadata['config'])
    config.setdefault('pad_internal_contact_filter', False)
    config.setdefault('pad_compression_barrier', False)
    config.setdefault('adaptive_substeps', False)
    config.setdefault('banana_compression_barrier', False)
    env = SoftBodyEnvironment(**config)
    try:
        mujoco.mj_setState(env.model, env.data, before, metadata['state_spec'])
        mujoco.mj_forward(env.model, env.data)
        failure = None
        try:
            env.step(action)
        except RuntimeError as error:
            failure = str(error)
        ratios = {}
        for fid, asset in zip(env._flex_ids, env._assets):
            start = env.model.flex_vertadr[fid]
            vertices = env.data.flexvert_xpos[start:start + len(asset['points'])]
            ratios[mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_FLEX, fid)] = float(np.min(
                signed_volumes(vertices, asset['elements']) /
                signed_volumes(asset['points'], asset['elements'])))
        expected = mujoco.MjData(env.model)
        mujoco.mj_setState(env.model, expected, expected_failed, metadata['state_spec'])
        matches = dict(reason=failure is not None and failure.split('; snapshot=')[0] == metadata['reason'],
                       time=abs(env.data.time-metadata['time']) < 1e-10,
                       qpos=bool(np.allclose(env.data.qpos, expected.qpos, rtol=1e-9, atol=1e-10)),
                       qvel=bool(np.allclose(env.data.qvel, expected.qvel, rtol=1e-9, atol=1e-10)))
        return dict(reproduced=all(matches.values()), failed_again=failure is not None, matches=matches, failure=failure,
                    time=float(env.data.time), minimum_volume_ratio=ratios)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    args = parser.parse_args()
    result = replay(args.snapshot)
    print(json.dumps(result, indent=2))
    raise SystemExit(2 if result['reproduced'] else 1)
