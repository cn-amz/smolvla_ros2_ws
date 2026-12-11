#!/usr/bin/env python3
"""Single-variable physics ablations on a recorded episode (same reset, same ctrl).

Variants change exactly one factor relative to the legacy protocol. Outcomes
distinguish model_limit, numerical failure (RuntimeError) and completion.
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
from replay_physics_trajectory import build
from banana_residual.core import model_limit_reason, VOLUME_LIMITS
from smolvla_mujoco_bridge import softbody_environment, softbody_scene_model, softbody_model
from smolvla_mujoco_bridge.softbody_compression import TrilinearVolume

VARIANTS = ('legacy', 'measure_validity_only', 'trilinear', 'no_pad_barrier', 'no_adaptive',
            'timestep_0.5ms', 'pad_young_x2', 'pad_damping_x10')


def patched_materials(key, factor):
    original = softbody_model.load_materials
    def load(path=None):
        config = original(path)
        config['pad'][key] *= factor
        return config
    return original, load


def make(variant):
    restore = None
    if variant in ('pad_young_x2', 'pad_damping_x10'):
        original, load = patched_materials('young' if variant == 'pad_young_x2' else 'damping',
                                           2. if variant == 'pad_young_x2' else 10.)
        for module in (softbody_environment, softbody_scene_model):
            module.load_materials = load
        restore = lambda: [setattr(m, 'load_materials', original) for m in (softbody_environment, softbody_scene_model)]
    try:
        kwargs = {}
        if variant == 'trilinear': kwargs['volume_measure'] = 'trilinear'
        if variant == 'no_pad_barrier': kwargs['pad_compression_barrier'] = False
        if variant == 'no_adaptive': kwargs['adaptive_substeps'] = False
        env = build(**kwargs)
    finally:
        if restore: restore()
    if variant == 'timestep_0.5ms':
        env.model.opt.timestep = .0005
        env.steps_per_policy = 20
    env.reset()
    if variant == 'timestep_0.5ms':
        pass  # reset settles at 10 x base step; shorter base step settles 0.25 s, recorded below
    split = env.volume_splits()
    limits = VOLUME_LIMITS[env.volume_measure]
    if variant == 'measure_validity_only':
        # Physics identical to legacy (tetra barrier/adaptive); only the limit reads det F.
        maps = (TrilinearVolume(env._flex_ids[:1], env._banana_rest_asset if hasattr(env, '_banana_rest_asset') and env._banana_rest_asset is not None else env._assets[0]),
                TrilinearVolume(env._flex_ids[1:2], env._assets[1]), TrilinearVolume(env._flex_ids[2:], env._assets[1]))
        env.validity_check = lambda r: model_limit_reason([float(v.ratios(env.model, env.data).min()) for v in maps],
                                                           VOLUME_LIMITS['trilinear'])
        env._diag_maps = maps
    else:
        env.validity_check = lambda r: model_limit_reason([float(x.min()) for x in np.split(r, split)], limits)
    return env


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--trajectory', type=Path, required=True)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(l) for l in a.trajectory.open() if l.strip()]
    env = make(a.variant)
    tetra_split = np.cumsum([len(q['elements']) for q in env._assets])[:-1]
    maps = getattr(env, '_diag_maps', None) or env._map_volumes or (
        TrilinearVolume(env._flex_ids[:1], env._banana_rest_asset) if env._banana_rest_asset is not None else None,
        TrilinearVolume(env._flex_ids[1:2], env._assets[1]), TrilinearVolume(env._flex_ids[2:], env._assets[1]))
    out = dict(label=a.label, variant=a.variant, trajectory=str(a.trajectory), recorded_ticks=len(rows),
               recorded_limit=rows[-1]['model_limit'], recorded_t=rows[-1]['sim_time'],
               reset_t=float(env.data.time), outcome='completed_recorded_actions', error=None)
    min_tetra = np.ones(3); min_map = np.ones(3); started = time.perf_counter(); ticks = 0
    try:
        for row in rows:
            env.step(np.asarray(row['applied_ctrl'], float)); ticks += 1
            tetra = [x.min() for x in np.split(env._tetra_volume_ratios(), tetra_split)]
            mp = [v.ratios(env.model, env.data).min() if v is not None else np.nan for v in maps]
            min_tetra = np.minimum(min_tetra, tetra); min_map = np.fmin(min_map, mp)
            if env.model_limit:
                out['outcome'] = 'model_limit:'+env.model_limit
                break
    except RuntimeError as error:
        out['outcome'] = 'numerical_failure'
        out['error'] = str(error).split('; snapshot=')[0]
    out.update(ticks=ticks, t=float(env.data.time), min_tetra_J=min_tetra.tolist(), min_map_J=min_map.tolist(),
               rejected_substeps=int(env.rejected_substeps), wall_s=time.perf_counter()-started,
               wall_per_tick_ms=1e3*(time.perf_counter()-started)/max(ticks, 1))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=1)+'\n')
    print(json.dumps({k: out[k] for k in ('label', 'variant', 'outcome', 't', 'ticks', 'min_tetra_J', 'min_map_J', 'rejected_substeps', 'error')}))


if __name__ == '__main__':
    main()
