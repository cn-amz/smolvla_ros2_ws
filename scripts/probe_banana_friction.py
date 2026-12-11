"""Offline contact probe, not a policy success benchmark or real robot command.

Place the fruit in open jaws at park, preload 2 s without gravity, then hold
2 s with gravity. Report slip AND bilateral pad contact; low slip alone may
mean support by another finger surface. Never attach or reposition while held.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/smolvla_mujoco_bridge'))
import mujoco
import numpy as np
from smolvla_mujoco_bridge.scene import FruitScene


def probe(variant, friction):
    scene = FruitScene(banana_model=variant, pad_sliding_friction=friction)
    try:
        action = scene.reset()
        env = scene._environment
        env.model.opt.gravity[:] = 0
        address = env.object_qpos_addrs['banana']
        velocity = env.object_qvel_addrs['banana']
        rotation = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        centre = (np.array([0, -.026, .008]) if variant == 'capsule'
                  else env.model.body_ipos[env.model.body('banana').id].copy())
        env.data.qpos[address:address + 3] = (
            env.gripper_pinch_position() + [0, 0, -.01] - rotation @ centre)
        env.data.qpos[address + 3:address + 7] = [2 ** -.5, 0, 0, 2 ** -.5]
        env.data.qvel[velocity:velocity + 6] = 0
        mujoco.mj_forward(env.model, env.data)
        action[6] = 1
        for _ in range(200):
            scene.step(action)
        start = env.data.qpos[address:address + 3].copy()
        preload_forces = env.ag95_banana_contact_forces()
        env.model.opt.gravity[:] = [0, 0, -9.81]
        bilateral_steps = 0
        max_forces = {'left': 0., 'right': 0.}
        for _ in range(200):
            scene.step(action)
            forces = env.ag95_banana_contact_forces()
            bilateral_steps += all(value > .05 for value in forces.values())
            for side in forces:
                max_forces[side] = max(max_forces[side], forces[side])
        end = env.data.qpos[address:address + 3].copy()
        return dict(model=variant, sliding_friction=friction,
                    gravity_hold_s=2, preload_forces_N=preload_forces,
                    drop_mm=float((start[2] - end[2]) * 1000),
                    displacement_mm=float(np.linalg.norm(end - start) * 1000),
                    bilateral_pad_fraction=bilateral_steps / 200,
                    max_pad_forces_N=max_forces,
                    virtual_attachment=bool(env._ag95_banana_attached))
    finally:
        scene.close()


if __name__ == '__main__':
    print(json.dumps([probe(model, mu) for model in ('capsule', 'ycb')
                      for mu in (.001, .8)], indent=2))
