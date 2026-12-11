#!/usr/bin/env python3
"""CPU checks for the trilinear volume protocol.

1. Collision surface orientation: for every pad/banana boundary triangle, the
   deformed normal must agree in sign with the continuum normal cof(F) n0 of the
   trilinear map at the triangle centroid (a folded collision shell would not).
2. Reset identity between protocols and determinism of a trilinear replay.
3. Historical seed-1004 snapshot under the trilinear protocol, then 2 s hold.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
import mujoco
from replay_physics_trajectory import build, enable_validity, minima
from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment
from banana_residual.core import model_limit_reason, VOLUME_LIMITS
C = np.array(list(np.ndindex(2, 2, 2)))


def surface_check(env):
    worst = {}
    for k, vol in enumerate(env._map_volumes):
        fid = vol.flex_ids[0]; asset = vol.asset
        B = env._assets[k]['boundary'].reshape(-1, 3) if k else env._assets[0]['boundary'].reshape(-1, 3)
        P0 = asset['points']; low = P0.min(0); adr = env.model.flex_vertadr[fid]
        X = env.data.flexvert_xpos[adr:adr+len(P0)]; nodes = vol.nodes(env.model, env.data, fid)
        n0 = np.cross(P0[B[:, 1]]-P0[B[:, 0]], P0[B[:, 2]]-P0[B[:, 0]])
        n = np.cross(X[B[:, 1]]-X[B[:, 0]], X[B[:, 2]]-X[B[:, 0]])
        t = (P0[B].mean(1)-low)/vol.extent
        F = np.einsum('ni,snj->sij', nodes, vol._weight_gradients(t))
        F = F/np.cbrt(np.linalg.det(np.einsum('ni,snj->sij', low+C*vol.extent, vol._weight_gradients(t))))[:, None, None]
        cof = np.linalg.det(F)[:, None, None]*np.linalg.inv(F).transpose(0, 2, 1)
        nc = np.einsum('sij,sj->si', cof, n0)
        cos = np.einsum('ij,ij->i', n, nc)/np.linalg.norm(n, axis=1)/np.linalg.norm(nc, axis=1)
        worst[mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_FLEX, fid)] = float(cos.min())
    return worst


def main():
    out = {}
    eps = [l.split() for l in (ROOT/'docs/reinforcement-learning/evidence/20260927-pad-compression-rootcause/data/episodes.txt').read_text().splitlines()]
    orient = {}
    for path, label in eps:
        rows = [json.loads(l) for l in open(path) if l.strip()]
        env = build(volume_measure='trilinear'); env.reset(); enable_validity(env)
        lo = {}
        for i, row in enumerate(rows):
            env.step(np.asarray(row['applied_ctrl'], float))
            if i % 5 == 0 or i == len(rows)-1:
                for k, v in surface_check(env).items(): lo[k] = min(lo.get(k, 1.), v)
        orient[label] = lo; env.close()
        print(label, {k: round(v, 3) for k, v in lo.items()}, flush=True)
    out['min_cosine_deformed_vs_continuum_normal'] = orient
    out['surface_faces_flipped_any_episode'] = bool(min(min(v.values()) for v in orient.values()) <= 0)
    # 2. reset identity and determinism
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    states = []
    for measure in ('tetra', 'trilinear', 'trilinear'):
        env = build(volume_measure=measure); env.reset()
        s = np.empty(mujoco.mj_stateSize(env.model, spec)); mujoco.mj_getState(env.model, env.data, s, spec); states.append(s); env.close()
    out['reset_identical_tetra_vs_trilinear'] = bool(np.array_equal(states[0], states[1]))
    out['reset_identical_trilinear_repeat'] = bool(np.array_equal(states[1], states[2]))
    path = eps[3][0]; rows = [json.loads(l) for l in open(path) if l.strip()]
    finals = []
    for _ in range(2):
        env = build(volume_measure='trilinear'); env.reset(); enable_validity(env)
        for row in rows: env.step(np.asarray(row['applied_ctrl'], float))
        s = np.empty(mujoco.mj_stateSize(env.model, spec)); mujoco.mj_getState(env.model, env.data, s, spec); finals.append(s); env.close()
    out['trilinear_replay_bitwise_deterministic'] = dict(episode=eps[3][1], identical=bool(np.array_equal(*finals)))
    # 3. seed-1004 snapshot
    snap = ROOT/'docs/rl-eval50-paired-20260924/environment/physics_failures/failure-1790213554673524150-86636.npz'
    with np.load(snap) as z:
        meta = json.loads(str(z['metadata'])); before = z['before'].copy(); action = z['action'].copy()
    res = {}
    for measure in ('tetra', 'trilinear'):
        env = SoftBodyEnvironment(**dict(meta['config'], volume_measure=measure))
        mujoco.mj_setState(env.model, env.data, before, meta['state_spec']); mujoco.mj_forward(env.model, env.data)
        split = env.volume_splits(); lim = VOLUME_LIMITS[measure]
        env.validity_check = lambda r: model_limit_reason([x.min() for x in np.split(r, split)], lim)
        t0 = env.data.time; r = dict(outcome='completed_2s_hold')
        try:
            for _ in range(201):
                env.step(action)
                if env.model_limit: r['outcome'] = 'model_limit:'+env.model_limit; break
        except RuntimeError as e:
            r['outcome'] = 'numerical_failure'; r['error'] = str(e).split('; snapshot=')[0]
        r.update(elapsed_s=float(env.data.time-t0), final_J=[float(x.min()) for x in np.split(env._volume_ratios(), split)],
                 tetra_J=[float(x.min()) for x in np.split(env._tetra_volume_ratios(), np.cumsum([len(a['elements']) for a in env._assets])[:-1])],
                 rejected_substeps=int(env.rejected_substeps))
        res[measure] = r; env.close(); print('seed1004', measure, r, flush=True)
    out['seed1004_snapshot'] = res
    dst = ROOT/'docs/reinforcement-learning/evidence/20260927-pad-compression-rootcause/data/trilinear-protocol-checks.json'
    dst.write_text(json.dumps(out, indent=1)+'\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'min_cosine_deformed_vs_continuum_normal'}, indent=1))


if __name__ == '__main__':
    main()
