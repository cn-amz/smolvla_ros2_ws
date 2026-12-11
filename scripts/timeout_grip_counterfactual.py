#!/usr/bin/env python3
"""GPU-free open-loop counterfactual on a recorded trilinear episode (diagnostic only).

Replays the recorded arm commands tick by tick and changes one variable: the
gripper command after the first bilateral pad-banana contact. Variants:
  recorded      - recorded applied_ctrl unchanged (fidelity check)
  offset:<x>    - recorded gripper command + x (residual-like constant closure)
  floor:<x>     - gripper command >= measured gripper state + x
  sagcomp       - recorded arm targets shifted by the static gravity sag (qfrc_bias/kp at the
                  current state), so steady-state joints reach the policy target
The same ContactGuard as the worker is applied. Metrics mirror rl_baseline.py and
LiftTask decides success. Open loop: the frozen policy cannot react to the change,
so this isolates the physical effect of grip command, not a closed-loop outcome.
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'rl')]
import numpy as np
import mujoco
from replay_physics_trajectory import build, enable_validity, minima
from banana_residual.contact_guard import ContactGuard
from banana_residual.core import LiftTask


def probe(env):
    m, d = env.model, env.data
    flex = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, n) for n in ('banana', 'left_pad', 'right_pad')}
    table = m.geom('table_top').id

    def points(name):
        adr = m.flex_vertadr[flex[name]]
        return d.flexvert_xpos[adr:adr+m.flex_vertnum[flex[name]]]

    def metrics():
        p = points('banana'); normal = d.geom_xmat[table].reshape(3, 3)[:, 2]
        clearance = float(np.min((p-d.geom_xpos[table])@normal)-m.geom_size[table, 2])
        forces = {'left_pad': 0., 'right_pad': 0.}; contacts = {'left_pad': 0, 'right_pad': 0}
        force = np.zeros(6); table_contacts = 0
        for i in range(d.ncon):
            c = d.contact[i]; fids = list(c.flex)
            if flex['banana'] not in fids: continue
            if table in list(c.geom): table_contacts += 1
            for name in forces:
                if flex[name] in fids:
                    mujoco.mj_contactForce(m, d, i, force); forces[name] += abs(float(force[0])); contacts[name] += 1
        return dict(banana_bottom_clearance_m=clearance, pad_banana_contacts=contacts,
                    pad_banana_normal_force_abs_sum_n=forces, banana_table_contacts=table_contacts,
                    banana_center=p.mean(0).tolist())
    return metrics


def run(rows, variant):
    env = build(volume_measure='trilinear'); env.reset(); enable_validity(env)
    dofs = env.model.jnt_dofadr[env.arm_joint_ids]; kp = env.model.actuator_gainprm[env.arm_actuator_ids, 0]
    metrics = probe(env); guard = ContactGuard(); task = LiftTask()
    kind, _, value = variant.partition(':'); value = float(value or 0)
    grasped = False; out = []; err = 0.; success_t = None
    for i, row in enumerate(rows):
        a = np.asarray(row['applied_ctrl'], float).copy()
        a[6] = np.clip(a[6], 0., 1.)
        state = float(env.get_smolvla_state()[6])
        if grasped and kind == 'offset': a[6] = min(1., a[6]+value)
        if grasped and kind == 'floor': a[6] = min(1., max(a[6], state+value))
        if kind == 'sagcomp': a[:6] += env.data.qfrc_bias[dofs]/kp
        a, _ = guard.apply(a, state, minima(env))
        env.step(a); m = metrics()
        if kind == 'recorded':
            err = max(err, abs(m['banana_bottom_clearance_m']-row['banana_bottom_clearance_m']),
                      float(np.max(np.abs(np.subtract(m['banana_center'], row['banana_center'])))))
        both = all(v > 0 for v in m['pad_banana_contacts'].values())
        grasped = grasped or both
        ev = task.advance(m)
        if ev['new_success']: success_t = float(env.data.time)
        out.append(dict(t=float(env.data.time), clear=m['banana_bottom_clearance_m'], both=both,
                        minF=min(m['pad_banana_normal_force_abs_sum_n'].values()), grip_cmd=float(a[6]), grip=state,
                        limit=env.model_limit))
        if env.model_limit or task.success or task.dropped: break
    t = np.array([o['t'] for o in out]); both = np.array([o['both'] for o in out])
    first = t[both.argmax()] if both.any() else None
    lost = next((o['t'] for k, o in enumerate(out) if k and out[k-1]['both'] and not o['both']), None)
    return dict(variant=variant, ticks=len(out), end_t=float(t[-1]), success=task.success, success_t=success_t,
                dropped=task.dropped, model_limit=out[-1]['limit'], peak_clearance_m=max(o['clear'] for o in out),
                first_bilateral_t=first, first_loss_t=lost, fidelity_max_abs_err=err if kind == 'recorded' else None,
                median_grip_force_n=float(np.median([o['minF'] for o in out if o['both']])) if both.any() else 0.,
                min_pad_J=minima(env)[1:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trajectory', type=Path, required=True)
    p.add_argument('--variants', nargs='+', default=['recorded', 'offset:0.02', 'offset:0.043', 'floor:0.02', 'floor:0.043'])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(l) for l in a.trajectory.open() if l.strip()]
    results = []
    for v in a.variants:
        r = run(rows, v); r['trajectory'] = str(a.trajectory); results.append(r)
        print(json.dumps(r), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(results, indent=1)+'\n')


if __name__ == '__main__':
    main()
