#!/usr/bin/env python3
"""Offline three-flex fixture, NOT AG95 force-limited or policy qualification.

Exit 2 for any failed grasp gate, even if all 7000 physics steps are stable.
Targets drive translating pad mounts through soft welds by default. Welds have
no motor force limit; this is not an AG95 actuator model. No ROS or robot is used.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/smolvla_mujoco_bridge'))
from smolvla_mujoco_bridge.softbody_grasp_fixture import build_grasp_fixture, contact_report, grasp_gates
from smolvla_mujoco_bridge.softbody_model import load_asset, load_materials
from smolvla_mujoco_bridge.softbody_mesh import signed_volumes, lumped_masses


def probe(args):
    # Preserve old programmatic Namespace callers for baseline reproduction.
    mount_mode = getattr(args, 'mount_mode', 'mocap')
    impratio = getattr(args, 'impratio', 1.)
    weld_impedance = getattr(args, 'weld_impedance', .9999)
    lift_profile = getattr(args, 'lift_profile', 'linear')
    if lift_profile not in ('linear', 'smooth'):
        raise ValueError('lift_profile must be linear or smooth')
    result = dict(mujoco=mujoco.__version__, configuration=vars(args).copy(),
                  materials=load_materials(), scope='offline fixture; NOT AG95 or policy',
                  status='failed', completed_steps=0, trace=[])
    result['configuration']['output'] = str(args.output)
    result['configuration'].update(mount_mode=mount_mode, impratio=impratio,
                                   weld_impedance=weld_impedance, lift_profile=lift_profile)
    start = time.perf_counter()
    stable = True
    hold, released, max_pen = [], False, 0.
    try:
        model = build_grasp_fixture(jacobian=args.jacobian, integrator=args.integrator,
                                    solver=args.solver, mount_mode=mount_mode,
                                    impratio=impratio, weld_impedance=weld_impedance)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        mounts = data.mocap_pos.copy()
        mount_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, s + '_pad_mount')
                     for s in ('left', 'right')]
        assets = [load_asset(n) for n in ('banana', 'pad', 'pad')]
        reference_volumes = [signed_volumes(a['points'], a['elements']) for a in assets]
        min_volume_ratios = np.full(3, np.inf)
        weights = lumped_masses(assets[0]['points'], assets[0]['elements'], .12)
        lift_reference = None
        for index in range(7000):
            t = index * .001
            closure = np.clip(t - .5, 0., 1.) * args.closure_m
            if t >= 5.:
                closure *= max(0., 6. - t)
            data.mocap_pos[:] = mounts
            data.mocap_pos[0, 1] -= closure
            data.mocap_pos[1, 1] += closure
            lift = np.clip(t - 2., 0., 1.)
            if lift_profile == 'smooth':
                lift = lift * lift * (3 - 2 * lift)
            data.mocap_pos[:, 2] += lift * .05
            before = data.time
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            if (np.any(data.warning.number) or
                    abs(data.time - before - .001) > 1e-9 or
                    not all(np.isfinite(a).all() for a in
                            (data.qpos, data.qvel, data.qacc, data.flexvert_xpos))):
                raise RuntimeError('non-finite state, warning or automatic reset')
            volume_ratios = []
            for fid, asset in enumerate(assets):
                adr = model.flex_vertadr[fid]
                vertices = data.flexvert_xpos[adr:adr + len(asset['points'])]
                ratios = signed_volumes(vertices, asset['elements']) / reference_volumes[fid]
                worst = int(np.argmin(ratios))
                volume_ratios.append(float(ratios[worst]))
                min_volume_ratios[fid] = min(min_volume_ratios[fid], ratios[worst])
                if ratios[worst] <= 0:
                    raise RuntimeError(f'tetrahedral inversion: flex={fid}, element={worst}, '
                                       f'ratio={ratios[worst]}, step={index + 1}')
            banana = data.flexvert_xpos[:len(assets[0]['points'])]
            com = np.average(banana, weights=weights, axis=0)
            relative = com - data.xpos[mount_ids].mean(axis=0)
            if index == 1999:
                lift_reference = relative.copy()
            report = contact_report(model, data)
            max_pen = max(max_pen, report['max_penetration_m'])
            row = dict(time_s=float(data.time), clearance_m=float(banana[:, 2].min()),
                       min_volume_ratios=volume_ratios,
                       mount_tracking_error_m=float(np.max(np.linalg.norm(
                           data.xpos[mount_ids] - data.mocap_pos, axis=1))),
                       relative_slip_m=float(np.linalg.norm(relative - lift_reference))
                       if lift_reference is not None else 0., **report)
            if 3000 <= index < 5000:
                hold.append(row)
            if index == 6999:
                released = (report['left_normal_N'] < .01 and report['right_normal_N'] < .01
                            and report['other_support_normal_N'] > .5
                            and row['clearance_m'] < .001)
            if index % 10 == 0 or index == 6999:
                result['trace'].append(row)
            result['completed_steps'] = index + 1
        result['min_volume_ratios'] = min_volume_ratios.tolist()
    except (RuntimeError, ValueError, mujoco.FatalError) as exc:
        stable = False
        result['failure'] = str(exc)
    metrics = dict(stable=stable, hold_samples=len(hold),
                   clearance=min((r['clearance_m'] for r in hold), default=0.),
                   slip=max((r['relative_slip_m'] for r in hold), default=0.),
                   support=max((r['other_support_normal_N'] for r in hold), default=0.),
                   bilateral_fraction=sum(r['bilateral'] for r in hold) / max(1, len(hold)),
                   penetration=max_pen, released=released)
    result.update(metrics=metrics, gates=grasp_gates(**metrics),
                  wall_seconds=time.perf_counter() - start)
    result['status'] = 'passed' if all(result['gates'].values()) else 'failed'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--integrator', default='discrete', help='default requires MuJoCo 3.13')
    parser.add_argument('--solver', default='CG')
    parser.add_argument('--jacobian', choices=['sparse', 'dense'], default='sparse')
    parser.add_argument('--closure-m', type=float, default=.009)
    parser.add_argument('--mount-mode', choices=['mocap', 'welded'], default='welded')
    parser.add_argument('--impratio', type=float, default=10.)
    parser.add_argument('--weld-impedance', type=float, default=.9999)
    parser.add_argument('--lift-profile', choices=['linear', 'smooth'], default='smooth')
    args = parser.parse_args()
    if not np.isfinite(args.closure_m) or not 0 < args.closure_m <= .02:
        parser.error('closure-m must be finite and in (0, .02]')
    if args.output.exists():
        parser.error('output already exists; choose a new filename')
    report = probe(args)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(report['status'], report['gates'], report.get('failure', ''), flush=True)
    print('Report:', args.output, flush=True)
    return 0 if report['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
