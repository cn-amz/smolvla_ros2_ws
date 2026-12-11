#!/usr/bin/env python3
"""Replay one recorded episode under a given volume measure; same reset, same ctrl.

Reports outcome (model_limit / numerical failure / completed), both J measures,
pad-table load and whether the recorded legacy termination is reproduced.
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
from replay_physics_trajectory import build, enable_validity, minima

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--trajectory', type=Path, required=True); p.add_argument('--label', required=True)
    p.add_argument('--measure', choices=('tetra', 'trilinear'), required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(l) for l in a.trajectory.open() if l.strip()]
    env = build(volume_measure=a.measure); env.reset(); enable_validity(env)
    tetra_split = np.cumsum([len(q['elements']) for q in env._assets])[:-1]
    out = dict(label=a.label, measure=a.measure, recorded_ticks=len(rows), recorded_limit=rows[-1]['model_limit'],
               recorded_t=rows[-1]['sim_time'], outcome='completed_recorded_actions', error=None)
    lo_active = np.ones(3); lo_tetra = np.ones(3); err = 0.; started = time.perf_counter(); ticks = 0
    try:
        for row in rows:
            env.step(np.asarray(row['applied_ctrl'], float)); ticks += 1
            j = minima(env); t = [float(x.min()) for x in np.split(env._tetra_volume_ratios(), tetra_split)]
            lo_active = np.minimum(lo_active, j); lo_tetra = np.minimum(lo_tetra, t)
            err = max(err, float(np.max(np.abs(np.subtract(t, row['flex_min_volume_ratios'])))))
            if env.model_limit:
                out['outcome'] = 'model_limit:'+env.model_limit; break
    except RuntimeError as e:
        out['outcome'] = 'numerical_failure'; out['error'] = str(e).split('; snapshot=')[0]
    out.update(ticks=ticks, t=float(env.data.time), min_active_J=lo_active.tolist(), min_tetra_J=lo_tetra.tolist(),
               max_abs_tetra_J_error_vs_record=err, rejected_substeps=int(env.rejected_substeps),
               reproduces_record=bool(out['outcome'] == ('model_limit:'+rows[-1]['model_limit'] if rows[-1]['model_limit'] else 'completed_recorded_actions')
                                      and abs(env.data.time-rows[-1]['sim_time']) < 1e-9 and err == 0.),
               wall_ms_per_10ms=1e3*(time.perf_counter()-started)/max(ticks, 1))
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(out, indent=1)+'\n')
    print(json.dumps({k: out[k] for k in ('label', 'measure', 'outcome', 't', 'reproduces_record', 'min_active_J', 'error')}))

if __name__ == '__main__':
    main()
