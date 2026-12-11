#!/usr/bin/env python3
"""Offline qualification only; exits 2 when any physical stability gate fails.

No ROS, GPU, viewer, robot controller, or running simulation is touched.
"""
import argparse
import json
from pathlib import Path
import platform
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/smolvla_mujoco_bridge'))
from smolvla_mujoco_bridge.softbody_model import ASSETS, build_material_model, load_asset, load_materials
from smolvla_mujoco_bridge.softbody_diagnostics import checked_step
from smolvla_mujoco_bridge.softbody_mesh import signed_volumes


def probe(name, timestep, seconds, representation='full'):
    model = build_material_model(name, gravity=name == 'banana', timestep=timestep,
                                 representation=representation)
    data = mujoco.MjData(model)
    asset = load_asset(name)
    mujoco.mj_forward(model, data)
    rest = signed_volumes(data.flexvert_xpos, asset['elements'])
    result = dict(material=name, timestep_s=timestep, requested_duration_s=seconds,
                  nodes=model.nflexvert, tetrahedra=len(rest), status='passed',
                  representation=representation, independent_dofs=model.nv,
                  fixture='gravity on floor' if name == 'banana' else 'rear pinned; 1 mN on first free X dof for 50 ms',
                  viewer=False, cameras=False, inference=False)
    traces, durations = [], []
    start = time.perf_counter()
    for index in range(round(seconds / timestep)):
        if name == 'pad':
            data.qfrc_applied[0] = .001 if index * timestep < .05 else 0.
        before = time.perf_counter()
        try:
            volumes = checked_step(model, data, asset['elements'])
        except RuntimeError as exc:
            result.update(status='failed', failure=str(exc), failed_step=index + 1)
            break
        durations.append(time.perf_counter() - before)
        traces.append(dict(time_s=float(data.time), q0_m=float(data.qpos[0]),
                           force_N=float(data.qfrc_applied[0]),
                           min_volume_ratio=float((volumes / rest).min())))
    result.update(wall_seconds=time.perf_counter() - start,
                  final_mujoco_time_s=float(data.time), completed_steps=len(traces),
                  warning_counts=data.warning.number.tolist(), trace=traces)
    if durations:
        result['checked_step_ms_p50_p95_p99'] = (np.percentile(durations, [50, 95, 99]) * 1000).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--timestep', type=float, default=.001)
    parser.add_argument('--representation', choices=['full', 'trilinear'], default='full')
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0 or not np.isfinite(args.timestep) or args.timestep <= 0:
        parser.error('seconds and timestep must be finite and positive')
    if args.seconds < args.timestep:
        parser.error('duration must cover at least one step')
    if args.output.exists():
        parser.error('output already exists; use a new report filename')
    report = dict(mujoco=mujoco.__version__, python=platform.python_version(), platform=platform.platform(),
                  materials=load_materials(), assets=json.loads((ASSETS / 'manifest.json').read_text()),
                  acceptance_scope='initial numerical stability only, NOT full grasp qualification',
                  results=[probe(name, args.timestep, args.seconds, args.representation)
                           for name in ('banana', 'pad')])
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    for result in report['results']:
        print(result['material'], result['status'], result.get('failure', ''), flush=True)
    print(f'Report: {args.output}', flush=True)
    return 2 if any(r['status'] != 'passed' for r in report['results']) else 0


if __name__ == '__main__':
    raise SystemExit(main())
