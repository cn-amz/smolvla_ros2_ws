#!/usr/bin/env python3
"""Deterministic GPU-free replay of a recorded physics episode.

Drives SoftBodyEnvironment with the applied_ctrl recorded per 10 ms tick. No
policy is loaded: the control sequence is data. Physics reset ignores seed.
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src/smolvla_mujoco_bridge'), str(ROOT/'rl'), str(ROOT.parent/'gello_teleop')]
import numpy as np
import mujoco
from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment
from smolvla_mujoco_bridge.softbody_mesh import signed_volumes
from smolvla_mujoco_bridge.scene import DEFAULT_SCENE_PATH, DEFAULT_EXTERNAL_CAMERA_CALIBRATION
from banana_residual.core import model_limit_reason, VOLUME_LIMITS


def build(**overrides):
    env = SoftBodyEnvironment(scene_xml=str(DEFAULT_SCENE_PATH),
                              external_camera_calibration=str(DEFAULT_EXTERNAL_CAMERA_CALIBRATION),
                              domain_randomization=False, render_mode=None, **overrides)
    env.steps_per_policy = round(.01/env.model.opt.timestep)
    return env


def splits(env):
    return env.volume_splits()


def minima(env):
    return [float(x.min()) for x in np.split(env._volume_ratios(), splits(env))]


def enable_validity(env):
    s = splits(env)
    limits = VOLUME_LIMITS[env.volume_measure]
    env.validity_check = lambda r: model_limit_reason([float(x.min()) for x in np.split(r, s)], limits)


def flex_name(m, i):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, int(i))


def contacts(env):
    m, d = env.model, env.data
    out, force = [], np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        pair = ['flex:'+flex_name(m, f) if f >= 0 else
                'geom:'+(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or str(g)) if g >= 0 else 'none'
                for g, f in zip(c.geom, c.flex)]
        mujoco.mj_contactForce(m, d, i, force)
        out.append(dict(pair=pair, dist=float(c.dist), pos=c.pos.tolist(), normal=c.frame[:3].tolist(),
                        force_normal=float(force[0]), vert=[int(x) for x in c.vert], elem=[int(x) for x in c.elem]))
    return out


def worst(env, k=5):
    rows = []
    for fid, asset, ref in zip(env._flex_ids, env._assets, env._reference_volumes):
        adr = env.model.flex_vertadr[fid]
        cur = signed_volumes(env.data.flexvert_xpos[adr:adr+len(asset['points'])], asset['elements'])
        J = cur/ref
        rows.append(dict(flex=flex_name(env.model, fid),
                         worst=[dict(element=int(e), nodes=asset['elements'][e].tolist(), reference_m3=float(ref[e]),
                                     current_m3=float(cur[e]), J=float(J[e])) for e in np.argsort(J)[:k]],
                         J_percentiles={str(p): float(np.percentile(J, p)) for p in (0, 1, 5, 25, 50)}))
    return rows


def nodes(env):
    m, d = env.model, env.data
    out = {}
    for fid in env._flex_ids:
        s = m.flex_nodeadr[fid]
        out[flex_name(m, fid)] = [(d.xpos[b]+d.xmat[b].reshape(3, 3)@m.flex_node[s+i]).tolist()
                                  for i, b in enumerate(m.flex_nodebodyid[s:s+m.flex_nodenum[fid]])]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trajectory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tail', type=int, default=30)
    p.add_argument('--set', action='append', default=[], help='SoftBodyEnvironment override key=json')
    a = p.parse_args()
    overrides = {k: json.loads(v) for k, v in (s.split('=', 1) for s in a.set)}
    rows = [json.loads(l) for l in a.trajectory.open() if l.strip()]
    env = build(**overrides); env.reset(); enable_validity(env)
    rep = dict(trajectory=str(a.trajectory), recorded_ticks=len(rows), overrides=overrides, ticks=[], dense=[])
    for i, row in enumerate(rows):
        env.step(np.asarray(row['applied_ctrl'], float))
        J = minima(env)
        tetra = [float(x.min()) for x in np.split(env._tetra_volume_ratios(), np.cumsum([len(q['elements']) for q in env._assets])[:-1])]
        rep['ticks'].append(dict(i=i, t=float(env.data.time), J=J, tetra_J=tetra, rec_J=row['flex_min_volume_ratios'],
                                 err=float(np.max(np.abs(np.subtract(J, row['flex_min_volume_ratios'])))),
                                 grip_ctrl=float(row['applied_ctrl'][6]), grip=float(env.get_smolvla_state()[6]),
                                 limit=env.model_limit, rejected=int(env.rejected_substeps)))
        if i >= len(rows)-a.tail or env.model_limit:
            rep['dense'].append(dict(i=i, t=float(env.data.time), J=J, worst=worst(env), contacts=contacts(env), nodes=nodes(env)))
        if env.model_limit:
            break
    errs = [t['err'] for t in rep['ticks']]
    rep['fidelity'] = dict(compared=len(errs), max_abs_J_error=max(errs))
    rep['final'] = dict(t=float(env.data.time), J=minima(env), limit=env.model_limit,
                        recorded_limit=rows[-1]['model_limit'], recorded_t=rows[-1]['sim_time'],
                        rejected=int(env.rejected_substeps))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rep, indent=1)+'\n')
    print(json.dumps(dict(fidelity=rep['fidelity'], final=rep['final'])))


if __name__ == '__main__':
    main()
