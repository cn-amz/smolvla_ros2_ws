#!/usr/bin/env python3
"""Diagnostic closed-loop comparison on fixed validation base seeds (not the formal evaluator).

Methods: zero (frozen SmolVLA, zero PPO residual), fixed_grip (constant +.01
closure residual through the same limiter/guard), ppo:<dir> (deterministic
checkpoint with frozen VecNormalize). Physics protocol: --volume-measure.
One GPU worker, cases serial. Outcomes: success/drop/timeout/model_limit are
normal terminations; physics_error is a real numerical failure, counted apart.
"""
import argparse, hashlib, json, shutil, sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'rl'))
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from banana_residual.env import BananaResidualEnv
from banana_residual.ipc import RemotePhysicsError
from banana_residual.startup import digest

FIXED_GRIP = np.array([0, 0, 0, 0, 0, 0, .5], np.float32)  # x SCALE .10 x gain .2 = +.01 closure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--volume-measure', choices=('tetra', 'trilinear'), required=True)
    p.add_argument('--gravity-compensation', choices=('none', 'arm_bias'), default='none')
    p.add_argument('--wrist-camera-convention', choices=('legacy', 'opencv'), default='legacy')
    p.add_argument('--contact-guard-protocol', choices=('legacy', 'trilinear_v1'), default=None, help='Override config guard protocol; default legacy when absent')
    p.add_argument('--arm-residual-multiplier', type=float, default=1.)
    p.add_argument('--retain-trajectories', action='store_true', help='Archive every episode before worker rotation')
    p.add_argument('--methods', nargs='+', required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(101, 109)))
    p.add_argument('--config', type=Path, default=ROOT/'rl/configs/residual_ppo_8192_multiseed_contact_guard.json')
    a = p.parse_args()
    if any(2001 <= s <= 2050 for s in a.seeds): p.error('sealed final holdout seeds 2001-2050 are not allowed here')
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(a.config.read_text())
    guard_protocol = a.contact_guard_protocol or cfg.get('contact_guard_protocol', 'legacy')
    from banana_residual.contact_guard import ContactGuard
    ContactGuard(protocol=guard_protocol, volume_measure=a.volume_measure)
    cfg['contact_guard_protocol'] = guard_protocol
    torch.set_num_threads(1)
    policies = {}
    for m in a.methods:
        if m.startswith('ppo:'):
            d = Path(m[4:]).resolve()
            policies[m] = dict(dir=d, sha={f: digest(d/f) for f in ('ppo_final.zip', 'vecnormalize.pkl')})
        elif m not in ('zero', 'fixed_grip'):
            p.error(f'unknown method {m}')
    sources = [Path(__file__), *sorted((ROOT/'rl/banana_residual').glob('*.py')), ROOT/'scripts/rl_baseline.py',
               *sorted((ROOT/'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge').glob('softbody*.py')),
               *sorted((ROOT/'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/assets/softbody').glob('*'))]
    protocol = dict(kind='diagnostic, not the formal original/reinforced evaluator', volume_measure=a.volume_measure, gravity_compensation=a.gravity_compensation, wrist_camera_convention=a.wrist_camera_convention, arm_residual_multiplier=a.arm_residual_multiplier,
                    methods=a.methods, seeds=a.seeds, config=str(a.config), residual_gain=cfg['residual_gain'],
                    contact_guard=cfg['contact_guard'], contact_guard_protocol=guard_protocol, max_episode_steps=cfg['max_episode_steps'],
                    fixed_grip_residual=FIXED_GRIP.tolist(), policies={k: dict(dir=str(v['dir']), sha=v['sha']) for k, v in policies.items()},
                    source_sha256={str(s.relative_to(ROOT)): digest(s) for s in sources if s.is_file()},
                    note='same seeds across methods/protocols are paired repeats, not independent scenes')
    (out/'config.json').write_text(json.dumps(cfg, indent=2))
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2))
    env = BananaResidualEnv(out/'worker', max_steps=cfg['max_episode_steps'], gamma=cfg['gamma'],
                            residual_gain=cfg['residual_gain'], contact_guard=cfg['contact_guard'], contact_guard_protocol=guard_protocol,
                            volume_measure=a.volume_measure, gravity_compensation=a.gravity_compensation, wrist_camera_convention=a.wrist_camera_convention, arm_residual_multiplier=a.arm_residual_multiplier)
    rows = []
    try:
        for m, pol in policies.items():
            pol['model'] = PPO.load(pol['dir']/'ppo_final.zip', device='cpu'); pol['model'].policy.set_training_mode(False)
            pol['norm'] = VecNormalize.load(pol['dir']/'vecnormalize.pkl', DummyVecEnv([lambda: env]))
            pol['norm'].training = False; pol['norm'].norm_reward = False
            pol['frozen'] = (pol['norm'].obs_rms.mean.copy(), pol['norm'].obs_rms.var.copy())
        for i, seed in enumerate(a.seeds):
            for m in (a.methods if i % 2 == 0 else list(reversed(a.methods))):
                began = time.monotonic(); h = hashlib.sha256(); steps = guards = 0; tick_ms = []
                row = dict(base_seed=seed, method=m, contact_guard_protocol=guard_protocol, volume_measure=a.volume_measure, gravity_compensation=a.gravity_compensation, wrist_camera_convention=a.wrist_camera_convention, arm_residual_multiplier=a.arm_residual_multiplier)
                try:
                    obs, reset = env.reset(options={'base_seed': seed}); row['episode_id'] = reset['episode_id']
                    peak = -1.; min_j = np.ones(3); min_tetra = np.ones(3); max_pad_table = 0.
                    while True:
                        if m == 'zero': act = np.zeros(7, np.float32)
                        elif m == 'fixed_grip': act = FIXED_GRIP
                        else: act = policies[m]['model'].predict(policies[m]['norm'].normalize_obs(obs), deterministic=True)[0]
                        h.update(np.asarray(act, np.float32).tobytes())
                        obs, _, term, trunc, info = env.step(act); steps += 1; guards += info['contact_guard_ticks']
                        tick_ms.append(1e3*info['wall_s']); mt = env.metrics
                        peak = max(peak, mt['banana_bottom_clearance_m']); min_j = np.minimum(min_j, mt['flex_min_volume_ratios'])
                        min_tetra = np.minimum(min_tetra, mt['tetra_min_volume_ratios'])
                        max_pad_table = max(max_pad_table, *mt['pad_table_normal_force_n'].values())
                        if term or trunc: break
                    if a.retain_trajectories:
                        archive = out/'trajectories'; archive.mkdir(exist_ok=True)
                        source = env.output/f"physics/episode_{reset['episode_id']:02d}_physics.jsonl"
                        target = archive/f"{env.output.name}-episode-{env.episode:02d}-seed-{seed}-{m.replace(':', '_').replace('/', '_')}.jsonl"
                        shutil.copy2(source, target)
                        row['trajectory'] = str(target.relative_to(out))
                    row.update(outcome='model_limit' if info['model_limit'] else 'success' if info['is_success'] else 'drop' if info['dropped'] else 'timeout',
                               model_limit=info['model_limit'], steps=steps, sim_seconds=info['sim_seconds'], contact_guard_ticks=guards,
                               peak_clearance_m=peak, min_active_J=min_j.tolist(), min_tetra_J=min_tetra.tolist(),
                               max_pad_table_force_n=max_pad_table, rejected_substeps=mt['rejected_substeps'],
                               transition_wall_ms_p50=float(np.median(tick_ms)))
                except RemotePhysicsError as e:
                    if a.retain_trajectories:
                        source = env.output/f"physics/episode_{env.episode:02d}_physics.jsonl"
                        if source.is_file():
                            archive = out/'trajectories'; archive.mkdir(exist_ok=True)
                            target = archive/f"{env.output.name}-episode-{env.episode:02d}-seed-{seed}-{m.replace(':', '_').replace('/', '_')}-partial.jsonl"
                            shutil.copy2(source, target)
                            row['trajectory'] = str(target.relative_to(out))
                    row.update(outcome='physics_error', error=str(e)[-2000:], steps=steps)
                    env.close(); env = BananaResidualEnv(out/f'worker-{len(rows)}', max_steps=cfg['max_episode_steps'], gamma=cfg['gamma'],
                                                         residual_gain=cfg['residual_gain'], contact_guard=cfg['contact_guard'], contact_guard_protocol=guard_protocol, volume_measure=a.volume_measure, gravity_compensation=a.gravity_compensation, wrist_camera_convention=a.wrist_camera_convention, arm_residual_multiplier=a.arm_residual_multiplier)
                row.update(wall_s=time.monotonic()-began, action_sha256=h.hexdigest()); rows.append(row)
                with (out/'episodes.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
                print(json.dumps({k: row.get(k) for k in ('base_seed', 'method', 'outcome', 'sim_seconds', 'min_active_J', 'peak_clearance_m', 'wall_s')}), flush=True)
        for m, pol in policies.items():
            assert np.array_equal(pol['norm'].obs_rms.mean, pol['frozen'][0]) and np.array_equal(pol['norm'].obs_rms.var, pol['frozen'][1])
            assert {f: digest(pol['dir']/f) for f in ('ppo_final.zip', 'vecnormalize.pkl')} == pol['sha']
        summary = {}
        for m in a.methods:
            r = [x for x in rows if x['method'] == m]
            summary[m] = {o: sum(x['outcome'] == o for x in r) for o in ('success', 'drop', 'timeout', 'model_limit', 'physics_error')}
            summary[m]['n'] = len(r); summary[m]['wall_s'] = sum(x['wall_s'] for x in r)
        (out/'summary.json').write_text(json.dumps(dict(status='completed', normalization_frozen=True, checkpoints_unchanged=True, summary=summary), indent=2))
        print(json.dumps(summary), flush=True)
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc()); raise
    finally:
        env.close()


if __name__ == '__main__':
    main()
