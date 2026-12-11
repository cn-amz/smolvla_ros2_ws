#!/usr/bin/env python3
"""Replay one recorded episode and characterise the terminal model-limit state.

Per offending pad: contacts by partner, discrete tetra J (worst, with mesh
quality), and the trilinear map's own det F at Gauss points and tet centroids.
"""
import argparse, collections, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
import mujoco
from replay_physics_trajectory import build, enable_validity, minima, contacts, nodes
from smolvla_mujoco_bridge.softbody_mesh import signed_volumes

CORNERS = np.array(list(np.ndindex(2, 2, 2)))
GAUSS = .5 + np.array(list(np.ndindex(2, 2, 2)))*(1/np.sqrt(3)) - .5/np.sqrt(3)


def det_f(nodes_xyz, t, extent):
    grads = np.empty((len(t), 3, 3))
    for a in range(3):
        w = np.ones((len(t), 8))
        for b in range(3):
            if a == b:
                w *= np.where(CORNERS[None, :, b], 1., -1.)/extent[b]
            else:
                w *= np.where(CORNERS[None, :, b], t[:, None, b], 1-t[:, None, b])
        grads[:, :, a] = w @ nodes_xyz
    return np.linalg.det(grads)


def quality(points, elements):
    v = signed_volumes(points, elements)
    e = np.max([np.linalg.norm(points[elements[:, i]]-points[elements[:, j]], axis=1)
                for i in range(4) for j in range(i+1, 4)], axis=0)
    return 6*v/e**3


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--trajectory', type=Path, required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--set', action='append', default=[])
    a = p.parse_args()
    overrides = {k: json.loads(v) for k, v in (s.split('=', 1) for s in a.set)}
    rows = [json.loads(l) for l in a.trajectory.open() if l.strip()]
    env = build(**overrides); env.reset(); enable_validity(env)
    asset = env._assets[1]; P = asset['points']; E = asset['elements']
    low, high = P.min(0), P.max(0); ext = high-low
    rest = low + CORNERS*ext
    q = quality(P, E)
    cent = ((P-low)/ext)[E].mean(1)
    ref_g, ref_c = det_f(rest, GAUSS, ext), det_f(rest, cent, ext)
    names = ['left_pad', 'right_pad']
    history = collections.defaultdict(list)
    out = dict(label=a.label, trajectory=str(a.trajectory), overrides=overrides, recorded_ticks=len(rows),
               recorded_limit=rows[-1]['model_limit'], recorded_t=rows[-1]['sim_time'])
    for i, row in enumerate(rows):
        env.step(np.asarray(row['applied_ctrl'], float))
        nd = nodes(env)
        for side in names:
            X = np.array(nd[side])
            history[side+'_gauss_detF_min'].append(float((det_f(X, GAUSS, ext)/ref_g).min()))
        history['discrete_J'].append(minima(env))
        if env.model_limit:
            break
    out['replay_limit'] = env.model_limit; out['replay_t'] = float(env.data.time)
    out['replay_equal'] = bool(env.model_limit == rows[-1]['model_limit'] and
                               abs(env.data.time-rows[-1]['sim_time']) < 1e-9)
    J = minima(env); out['discrete_J'] = J
    nd = nodes(env)
    pads = {}
    for k, side in enumerate(names):
        fid = env._flex_ids[1+k]; adr = env.model.flex_vertadr[fid]
        cur = signed_volumes(env.data.flexvert_xpos[adr:adr+len(P)], E)/env._reference_volumes[1+k]
        X = np.array(nd[side])
        cj = det_f(X, cent, ext)/ref_c
        worst = np.argsort(cur)[:3]
        pads[side] = dict(discrete_min=float(cur.min()), discrete_max=float(cur.max()),
                          discrete_median=float(np.median(cur)),
                          gauss_detF_min=float((det_f(X, GAUSS, ext)/ref_g).min()),
                          centroid_detF_min=float(cj.min()),
                          worst=[dict(element=int(e), quality=float(q[e]), discrete_J=float(cur[e]),
                                      centroid_detF=float(cj[e])) for e in worst])
    out['pads'] = pads
    by = collections.defaultdict(lambda: dict(n=0, force_n=0., min_dist=1.))
    for c in contacts(env):
        key = ' | '.join(sorted(c['pair'])); b = by[key]
        b['n'] += 1; b['force_n'] += c['force_normal']; b['min_dist'] = min(b['min_dist'], c['dist'])
    out['contacts'] = dict(by)
    if env._compression is not None:
        # Compression-barrier generalized force vs. gravity scale for context.
        f = env._compression.force(env.model, env.data)
        out['pad_barrier_generalized_force_norm'] = float(np.linalg.norm(f))
    out['banana_clearance_recorded'] = rows[-1]['banana_bottom_clearance_m']
    out['min_over_episode'] = {k: (float(np.min(v)) if 'detF' in k else
                                  [float(x) for x in np.min(np.array(v), axis=0)]) for k, v in history.items()}
    out['rejected_substeps'] = int(env.rejected_substeps)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=1)+'\n')
    print(json.dumps(dict(label=a.label, equal=out['replay_equal'], J=[round(x, 4) for x in J],
                          gauss={s: round(pads[s]['gauss_detF_min'], 3) for s in names},
                          contacts={k: (v['n'], round(v['force_n'], 1)) for k, v in by.items()})))


if __name__ == '__main__':
    main()
