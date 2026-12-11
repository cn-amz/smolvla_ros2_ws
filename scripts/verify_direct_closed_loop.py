"""Paired original TRT/PyTorch diagnostics through unchanged physics IPC."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from multiprocessing import Pipe
from pathlib import Path
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'rl'), str(ROOT / 'scripts'), str(ROOT.parent / 'gello_teleop')]
import numpy as np
import torch
from PIL import Image
from banana_direct.pytorch_policy import OriginalSmolVLAPolicy
from banana_residual.core import LiftTask, ResidualLimiter, SCALE
from banana_residual.ipc import DeadlineConnection, RemotePhysicsError, RemoteWorkerError, cleanup_process_group
from banana_residual.seeds import validate_seed_pool
from smolvla_edge_deploy.edge.runtime import SmolVLARuntime
from rl_probe.contracts import schedule_actions, rtc_leftover
from verify_direct_checkpoint import (MODEL, CHECKPOINT, ASSETS, difference, write,
                                      verification_identity, offline_evidence_gate)
from checkpoint_resources import POWER


def phase_requirements(phase, trt_evidence):
    if phase not in ('trt', 'pytorch'):
        raise ValueError('Exactly one GPU backend per process is required')
    if phase == 'pytorch' and trt_evidence is None:
        raise ValueError('PyTorch phase requires completed TRT observations for later shadow')
    return 'original-' + phase


def phase_complete(results, seeds, method):
    expected = {(s, method) for s in seeds}
    keys = [(r['seed'], r['method']) for r in results]
    return (len(keys) == len(expected) and len(set(keys)) == len(keys) and set(keys) == expected
            and all(r['outcome'] in {'success','drop','timeout','model_limit'} for r in results))


def trt_protocol_matches(protocol, seeds, config, checkpoint_sha):
    return (protocol.get('seeds') == list(seeds)
            and protocol.get('phase') == 'original-trt'
            and protocol.get('config') == config
            and protocol.get('checkpoint_sha256') == checkpoint_sha)


def trt_resource_gate(result, launch, report, output, seeds, offline):
    """Require the successful external guard for this exact TRT worker."""
    try:
        duration = result['post_worker_exit_observation_s']
        pid = report['verification_pid']
        if (result['status'] != 'passed' or result['error'] is not None
                or type(pid) is not int or pid <= 1 or result['owned_pid'] != pid
                or result['returncode'] != 0
                or result['owned_process_group_gone'] is not True
                or result['owned_descendants_gone'] is not True
                or result['remaining_owned_descendant_pids'] != []
                or result['post_worker_exit_observation_complete'] is not True
                or result['post_worker_exit_observation_errors'] != []
                or not math.isfinite(duration) or duration < 60):
            return False
        argv = launch['argv']
        if (Path(argv[0]).resolve() != (ROOT/'.venv-dataset/bin/python').resolve()
                or argv[1] != '-u'
                or Path(argv[2]).resolve() != Path(__file__).resolve()):
            return False
        options = {}
        current = None
        for token in argv[3:]:
            if token.startswith('--'):
                if token in options: return False
                current = token
                options[current] = []
            elif current is None:
                return False
            else:
                options[current].append(token)
        required = {'--phase','--output','--offline-evidence','--seeds'}
        if not required <= set(options) or set(options) - required - {'--shadow-every'}:
            return False
        if any(len(options[k]) != 1 for k in required - {'--seeds'}): return False
        if '--shadow-every' in options and options['--shadow-every'] != ['10']: return False
        return (options['--phase'] == ['trt']
                and Path(options['--output'][0]).resolve() == output.resolve()
                and Path(options['--offline-evidence'][0]).resolve() == offline.resolve()
                and [int(s) for s in options['--seeds']] == list(seeds))
    except (KeyError, TypeError, ValueError, IndexError):
        return False


class BudgetedTrtRuntime(SmolVLARuntime):
    def _load_ort(self, provider, *, engines_dir=None, trt_fp16=False):
        if provider != 'trt' or trt_fp16:
            raise ValueError('Frozen TRT FP32 only')
        self.sess_opts.intra_op_num_threads = 1
        self.sess_opts.inter_op_num_threads = 1
        providers = [('TensorrtExecutionProvider', {
            'trt_engine_cache_enable':True, 'trt_engine_cache_path':str(engines_dir),
            'trt_fp16_enable':False, 'trt_max_workspace_size':512*1024**2}),
            ('CUDAExecutionProvider', {'cudnn_conv_algo_search':'DEFAULT',
                'gpu_mem_limit':1024*1024**2, 'arena_extend_strategy':'kSameAsRequested'}),
            'CPUExecutionProvider']
        self.sess_g1 = self.ort.InferenceSession(str(self.models_dir/'g1_prefix.onnx'),
                                               self.sess_opts, providers=providers)
        self.sess_g2 = self.ort.InferenceSession(str(self.models_dir/'g2_denoise.onnx'),
                                               self.sess_opts, providers=providers)


def closed_loop_gate(results, seeds, shadow_tolerance=.002):
    expected = {(seed, method) for seed in seeds for method in ['original-trt', 'original-pytorch']}
    keys = [(r['seed'], r['method']) for r in results]
    complete = len(keys) == len(expected) and len(set(keys)) == len(keys) and set(keys) == expected
    allowed = {'success', 'drop', 'timeout', 'model_limit'}
    valid = all(r['outcome'] in allowed for r in results)
    by_key = {(r['seed'], r['method']): r for r in results}
    pairs = [{'seed': seed, 'original': by_key[(seed, 'original-trt')]['outcome'],
              'pytorch': by_key[(seed, 'original-pytorch')]['outcome']}
             for seed in seeds if (seed, 'original-trt') in by_key and (seed, 'original-pytorch') in by_key]
    equal = complete and all(p['original'] == p['pytorch'] for p in pairs)
    shadow_max = max((r['shadow_max_abs_raw'] for r in results), default=0.)
    shadows_present = all(r['shadow_comparisons'] > 0 for r in results if r['method'] == 'original-trt')
    passed = complete and valid and equal and shadows_present and np.isfinite(shadow_max) and shadow_max <= shadow_tolerance
    return {'passed': bool(passed), 'complete': complete, 'all_pair_outcomes_equal': equal,
            'max_shadow_abs_raw': shadow_max, 'shadow_tolerance': shadow_tolerance, 'pairs': pairs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--offline-evidence', type=Path, required=True)
    parser.add_argument('--phase', choices=['trt','pytorch'], required=True)
    parser.add_argument('--trt-evidence', type=Path)
    parser.add_argument('--trt-resource-evidence', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(101, 109)))
    parser.add_argument('--shadow-every', type=int, default=10)
    args = parser.parse_args()
    method = phase_requirements(args.phase, args.trt_evidence)
    if args.phase == 'pytorch' and args.trt_resource_evidence is None:
        raise ValueError('PyTorch phase requires the completed TRT external resource guard')
    if POWER.read_text().strip() != 'on':
        raise RuntimeError('Recovery requires power/control=on before allocating GPU memory')
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Owned verification phase interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    if args.shadow_every != 10:
        raise ValueError('Frozen shadow comparison interval is 10 inferences')
    seeds = validate_seed_pool(args.seeds)
    if any(seed not in range(101, 109) for seed in seeds):
        raise ValueError('Only fixed diagnostic seeds 101–108 allowed')
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    alignment = json.loads((args.offline_evidence / 'alignment.json').read_text())
    gradients = json.loads((args.offline_evidence / 'gradient-check.json').read_text())
    identity = verification_identity()
    if not offline_evidence_gate(alignment, gradients, identity):
        raise RuntimeError('Offline and gradient evidence must pass and match current weights/sources')
    if hashlib.file_digest((CHECKPOINT / 'model.safetensors').open('rb'), 'sha256').hexdigest() != alignment['checkpoint_sha256']:
        raise RuntimeError('Current checkpoint differs from the offline-validated weights')
    output.mkdir(parents=True)
    config_path = ROOT / 'rl/configs/residual_ppo_81920_trilinear_arm_bias_guard_v1.json'
    config = json.loads(config_path.read_text())
    for key, value in [('volume_measure', 'trilinear'), ('gravity_compensation', 'arm_bias'),
                        ('wrist_camera_convention', 'legacy'), ('contact_guard_protocol', 'trilinear_v1'),
                        ('contact_guard', True), ('max_episode_steps', 600), ('residual_gain', .2)]:
        if config[key] != value:
            raise RuntimeError('Frozen protocol configuration changed: ' + key)
    protocol = {'config': config, 'seeds': seeds, 'methods': ['original-trt', 'original-pytorch'],
                'phase':method, 'execution':'one GPU model per process; shadow from saved TRT inputs',
                'note': 'paired noise seeds, fixed scene; lift/hold task; no training',
                'checkpoint_sha256': alignment['checkpoint_sha256'],
                'offline_evidence': str(args.offline_evidence.resolve()),
                'onnx_sha256': json.loads((MODEL / 'deploy_config.json').read_text())['sha256'],
                'shadow_raw_tolerance': .002, 'physical_J_limits': [.5, .5, .5],
                'shadow_every_inferences':args.shadow_every}
    write(output / 'protocol.json', protocol)
    gello = ROOT.parent / 'gello_teleop'
    sources = [ROOT/'scripts/rl_baseline.py', ROOT/'scripts/rl_probe/contracts.py',
               Path(__file__).resolve(), ROOT/'scripts/verify_direct_checkpoint.py',
               ROOT/'scripts/checkpoint_resources.py', config_path,
               *sorted((ROOT/'rl/banana_direct').glob('*.py')),
               *sorted((ROOT/'rl/banana_residual').glob('*.py')),
               *sorted((ROOT/'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge').glob('*.py')),
               *sorted((ROOT/'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/assets').rglob('*')),
               *sorted((gello/'smolvla_edge_deploy/edge').glob('*.py')),
               *sorted((gello/'teleop').glob('*.py')), *sorted((gello/'planning').glob('*.py')),
               gello/'scenes/scene_desktop_fruit_pick_place.xml',
               gello/'calibration/external_20260729/calibration_result.json',
               gello/'models/ag95_vendor_closed_loop.xml', gello/'models/realsense_d435i.xml',
               *sorted((gello/'models/ag95_vendor').rglob('*')),
               *sorted((ROOT.parent/'code/mujoco_menagerie/universal_robots_ur5e').rglob('*')),
               *sorted(CHECKPOINT.glob('*')), *sorted(ASSETS.glob('*'))]
    sources += [Path(p) for p in identity['sources_sha256']]
    sources = [p for p in sources if p.is_file()]
    hashes = {str(p.resolve()): hashlib.file_digest(p.open('rb'), 'sha256').hexdigest() for p in sources}
    write(output/'source-sha256.json', hashes)
    trt_report = None
    resource_hashes = {}
    if args.phase == 'pytorch':
        trt_report = json.loads((args.trt_evidence/'result.json').read_text())
        other = json.loads((args.trt_evidence/'protocol.json').read_text())
        other_hashes = json.loads((args.trt_evidence/'source-sha256.json').read_text())
        cleanup = json.loads((args.trt_evidence/'process-cleanup.json').read_text())
        if (trt_report['status'] != 'phase_complete'
                or trt_report.get('sources_and_checkpoint_unchanged') is not True
                or trt_report.get('models_updated') is not False
                or cleanup.get('owned_process_group_gone') is not True or cleanup.get('returncode') != 0
                or not trt_protocol_matches(other,seeds,config,protocol['checkpoint_sha256'])
                or hashes != other_hashes
                or not phase_complete(trt_report['episodes'], seeds, 'original-trt')):
            raise RuntimeError('TRT phase evidence does not match this frozen execution')
        guard = args.trt_resource_evidence
        guard_result = json.loads((guard/'result.json').read_text())
        guard_launch = json.loads((guard/'launch.json').read_text())
        guard_owned = json.loads((guard/'owned-process.json').read_text())
        if (not trt_resource_gate(guard_result,guard_launch,trt_report,args.trt_evidence,
                                  seeds,args.offline_evidence)
                or guard_owned != {'pid':trt_report['verification_pid'],
                                   'pgid':trt_report['verification_pid']}):
            raise RuntimeError('TRT resource guard did not pass for this exact phase and full exit observation')
        resource_hashes = {str((guard/rel).resolve()):
                           hashlib.file_digest((guard/rel).open('rb'),'sha256').hexdigest()
                           for rel in ['result.json','launch.json','owned-process.json','resources.jsonl']}
        write(output/'trt-resource-evidence.json', {'sha256':resource_hashes,
                                                  'resource_guard':str(guard.resolve())})
        for rel, digest in json.loads((args.trt_evidence/'artifacts-sha256.json').read_text()).items():
            if hashlib.file_digest((args.trt_evidence/rel).open('rb'),'sha256').hexdigest() != digest:
                raise RuntimeError('Retained TRT observation/artifact changed: '+rel)
    for path in sources:
        if path.suffix in ('.py', '.json', '.xml'):
            relative = (path.relative_to(ROOT.parent) if path.is_relative_to(ROOT.parent)
                        else Path('installed') / path.relative_to('/'))
            dest = output/'source-snapshot'/relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    for rel, expected in protocol['onnx_sha256'].items():
        actual = hashlib.file_digest((MODEL / rel).open('rb'), 'sha256').hexdigest()
        if actual != expected:
            raise RuntimeError('ONNX model hash differs: ' + rel)
    original = network = None
    if args.phase == 'trt':
        cache = output / 'engines'
        shutil.copytree(MODEL / 'engines/ort_trt_fp32', cache)
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        original = BudgetedTrtRuntime(MODEL, provider='trt', engines_dir=cache, trt_fp16=False)
        original.require_provider('TensorrtExecutionProvider')
        original.warmup()
        ref = original.compute_action_chunk(original.ref['img1_ref'], original.ref['img2_ref'],
                                            original.ref['state_ref'], noise=original.ref['noise_ref'])
        ref_expected = original.ref['ref_chunk'][0, :, :7] * original.action_std + original.action_mean
        reference = difference(ref, ref_expected)
        if reference['max_abs'] > .02:
            raise RuntimeError('Original TRT reference gate failed')
        write(output / 'providers.json', {'providers': original.sess_g1.get_providers(),
              'provider_options': original.sess_g1.get_provider_options(), 'trt_reference': reference,
              'budgets_not_global_caps':True})
    else:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(2560*1024**2/total,0)
        network = OriginalSmolVLAPolicy(CHECKPOINT, ASSETS)
        write(output/'providers.json', {'pytorch_load':network.load_report,
                                       'torch_allocator_budget_mib':2560})
    physics = output / 'physics'
    physics.mkdir()
    local, remote = Pipe()
    connection = DeadlineConnection(local)
    log = (output / 'physics.log').open('w')
    child = subprocess.Popen([str(ROOT / '.venv-mujoco313/bin/python'), '-u',
                              str(ROOT / 'scripts/rl_baseline.py'), '--child-fd', str(remote.fileno()),
                              '--output', str(physics)], pass_fds=(remote.fileno(),), start_new_session=True,
                             env={**os.environ, 'MUJOCO_GL': 'egl', 'SMOLVLA_PARENT_PID': str(os.getpid()),
                                  'SMOLVLA_GELLO_ROOT': str(gello),
                                  'SMOLVLA_SOFTBODY_VOLUME_MEASURE': 'trilinear',
                                  'SMOLVLA_GRAVITY_COMPENSATION': 'arm_bias',
                                  'SMOLVLA_WRIST_CAMERA_CONVENTION': 'legacy',
                                  'SMOLVLA_CONTACT_GUARD_PROTOCOL': 'trilinear_v1',
                                  'SMOLVLA_SOFTBODY_FAILURE_DIR': str(output / 'physics_failures')},
                             stdout=log, stderr=subprocess.STDOUT)
    remote.close()
    rid = 0
    results = []
    def checked(reply):
        if not reply['ok']:
            error = RemotePhysicsError if reply.get('worker_kind') == 'physics' else RemoteWorkerError
            raise error(reply['error'])
        return reply
    def request(command, timeout=90, **kwargs):
        nonlocal rid
        rid += 1
        reply = checked(connection.request({'command': command, 'request_id': rid, **kwargs}, timeout=timeout))
        if reply['request_id'] != rid:
            raise RuntimeError('Physics IPC identity mismatch')
        return reply
    try:
        hello = checked(connection.recv(timeout=90))
        if hello['pid'] != child.pid:
            raise RuntimeError('Unexpected physics subprocess identity')
        if hello['model_volume_limits'] != [.5, .5, .5] and tuple(hello['model_volume_limits']) != (.5, .5, .5):
            raise RuntimeError('Physical threshold mismatch')
        for key, value in [('volume_measure', 'trilinear'), ('gravity_compensation', 'arm_bias'),
                            ('wrist_camera_convention', 'legacy')]:
            if hello['physics_config'][key] != value:
                raise RuntimeError('Physics protocol mismatch: ' + key)
        if hello['contact_guard_protocol'] != 'trilinear_v1':
            raise RuntimeError('Guard protocol mismatch')
        if args.phase == 'pytorch':
            prior = json.loads((args.trt_evidence/'physics-manifest.json').read_text())
            if (hello['physics_config'] != prior['physics_config']
                    or hello['mujoco_library_sha256'] != prior['mujoco_library_sha256']
                    or hello['layout'] != prior['layout']):
                raise RuntimeError('Physics implementation or configuration differs between phases')
        write(output / 'physics-manifest.json', hello)
        episode = -1
        reset_state = None
        for order, seed in enumerate(seeds):
            methods = [method]
            for method in methods:
                episode += 1
                started = time.monotonic()
                case = output / f'seed-{seed}-{method}'
                case.mkdir()
                task = LiftTask()
                limiter = ResidualLimiter(SCALE * .2)
                previous = previous_ns = None
                noise = np.random.default_rng(seed).standard_normal((1, 50, 32), dtype=np.float32)
                row = {'seed': seed, 'method': method, 'episode': episode, 'inferences': 0,
                       'shadow_max_abs_raw': 0., 'shadow_comparisons': 0}
                minimum = np.ones(3)
                peak = -1.
                guard_ticks = 0
                inference_times = []
                action_hash = hashlib.sha256()
                try:
                    reset = request('reset', episode=episode, contact_guard=True, model_validity_limits=True)
                    state = np.asarray(reset['state'])
                    if reset_state is None:
                        reset_state = state.copy()
                    elif not np.array_equal(state, reset_state):
                        raise RuntimeError('Physics reset differs between cases')
                    np.save(case/'reset-state.npy',state,allow_pickle=False)
                    if args.phase == 'pytorch':
                        prior_state=np.load(args.trt_evidence/f'seed-{seed}-original-trt/reset-state.npy',allow_pickle=False)
                        if not np.array_equal(state,prior_state):
                            raise RuntimeError('Paired reset differs between TRT and PyTorch processes')
                    # Existing worker observes twice before its first inference.
                    request('observe')
                    for k in range(600):
                        if k % 10 == 0:
                            observation = request('observe')
                            now = k * 50_000_000
                            leftover = rtc_leftover(previous, previous_ns, now)
                            runtime = original if method == 'original-trt' else network
                            infer_start = time.monotonic()
                            previous, chunk = runtime.compute_action_chunk_full(
                                observation['wrist'], observation['external'], observation['state'],
                                noise=noise, prev_chunk_left_over=leftover, inference_delay=0)
                            if network is not None: torch.cuda.synchronize()
                            inference_times.append(time.monotonic() - infer_start)
                            previous_ns = observed_ns = now
                            row['inferences'] += 1
                            tag = f't{k:04d}'
                            np.savez_compressed(case / (tag + '.npz'), state=observation['state'],
                                                noise=noise, chunk=chunk, normalized=previous,
                                                leftover=np.zeros((0, 32), np.float32) if leftover is None else leftover)
                            Image.fromarray(observation['wrist']).save(case / (tag + '-wrist.png'))
                            Image.fromarray(observation['external']).save(case / (tag + '-external.png'))
                        base = schedule_actions(chunk, observed_ns, k * 50_000_000)
                        actions, _ = limiter.apply(base, np.zeros(7, np.float32))
                        action_hash.update(actions.tobytes())
                        result = request('step', episode=episode, transition=k, actions=actions, include_rows=True)
                        for physical in result['rows']:
                            task.advance(physical)
                            minimum = np.minimum(minimum, physical['flex_min_volume_ratios'])
                            peak = max(peak, physical['banana_bottom_clearance_m'])
                            guard_ticks += int(physical.get('contact_guard', {}).get('intervened', False))
                        limit = result.get('model_limit')
                        if limit or task.success or task.dropped or k == 599:
                            row.update(outcome='model_limit' if limit else 'success' if task.success else 'drop' if task.dropped else 'timeout',
                                       model_limit=limit, transitions=k+1,
                                       sim_seconds=result['metrics']['sim_time']-reset['metrics']['sim_time'])
                            break
                        if k % 100 == 0:
                            print('PROGRESS', seed, method, k, 'clearance', peak, flush=True)
                    row.update(min_J=minimum.tolist(), peak_clearance_m=peak,
                               contact_guard_ticks=guard_ticks, action_sha256=action_hash.hexdigest(),
                               inference_seconds_mean=float(np.mean(inference_times)))
                except RemotePhysicsError:
                    row.update(outcome='physics_error', error=traceback.format_exc())
                finally:
                    for path in physics.glob(f'episode_{episode:02d}_physics.jsonl*'):
                        shutil.copyfile(path, case / path.name)
                row['wall_s'] = time.monotonic() - started
                results.append(row)
                write(case / 'result.json', row)
                write(output / 'progress.json', {'completed': len(results), 'total': len(seeds), 'episodes': results})
                print('CASE', json.dumps(row), flush=True)
                if row['outcome'] == 'physics_error':
                    raise RuntimeError('Real numerical failure; stop verification')
        summary = {method: {outcome: sum(r['method'] == method and r['outcome'] == outcome for r in results)
                            for outcome in ['success', 'drop', 'timeout', 'model_limit', 'physics_error']}
                   for method in ['original-trt', 'original-pytorch']}
        artifact_hashes = {str(p.relative_to(output)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
                           for p in output.glob('seed-*/*') if p.is_file()}
        write(output/'artifacts-sha256.json', artifact_hashes)
        unchanged = all(hashlib.file_digest(Path(p).open('rb'), 'sha256').hexdigest() == h for p, h in hashes.items())
        complete = phase_complete(results, seeds, method) and unchanged
        write(output / 'result.json', {'status':'phase_complete' if complete else 'failed',
                                       'verification_pid':os.getpid(),
                                       'paired_verification_complete':False,
                                       'summary': summary, 'episodes': results, 'sources_and_checkpoint_unchanged': unchanged,
                                       'models_updated': False, 'reset_states_exact_equal': True})
        if not complete: raise RuntimeError('Incomplete or invalid single-backend phase')
        if network is not None:
            retained = json.loads(json.dumps(trt_report['episodes']))
            shadow_dir = output/'retained-trt-shadow'
            shadow_dir.mkdir()
            for row in retained:
                case = args.trt_evidence/f"seed-{row['seed']}-original-trt"
                for index,path in enumerate(sorted(case.glob('t*.npz'))):
                    if index % args.shadow_every: continue
                    with np.load(path) as z:
                        leftover = z['leftover']
                        norm, raw = network.compute_action_chunk_full(
                            np.asarray(Image.open(path.with_name(path.stem+'-wrist.png'))),
                            np.asarray(Image.open(path.with_name(path.stem+'-external.png'))),
                            z['state'], noise=z['noise'],
                            prev_chunk_left_over=leftover if len(leftover) else None, inference_delay=0)
                        error = difference(raw,z['chunk'])
                        row['shadow_max_abs_raw'] = max(row['shadow_max_abs_raw'],error['max_abs'])
                        row['shadow_comparisons'] += 1
                        np.savez_compressed(shadow_dir/f"seed-{row['seed']}-{path.stem}.npz",
                                            normalized=norm,raw=raw,reference=z['chunk'])
                        with (shadow_dir/'comparisons.jsonl').open('a') as f:
                            f.write(json.dumps({'seed':row['seed'],'tag':path.stem,**error})+'\n')
                print('SHADOW',row['seed'],row['shadow_max_abs_raw'],flush=True)
            paired = retained+results
            gate = closed_loop_gate(paired,seeds)
            after_shadow = all(hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()==h
                               for p,h in hashes.items())
            retained_unchanged = all(hashlib.file_digest((args.trt_evidence/rel).open('rb'),'sha256').hexdigest()==h
                                    for rel,h in json.loads((args.trt_evidence/'artifacts-sha256.json').read_text()).items())
            resource_unchanged = all(hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()==h
                                     for p,h in resource_hashes.items())
            gate['passed'] = gate['passed'] and unchanged and after_shadow and retained_unchanged and resource_unchanged
            write(output/'paired-result.json', {'status':'passed' if gate['passed'] else 'failed',**gate,
                'episodes':paired, 'models_updated':False,'sources_and_checkpoint_unchanged':unchanged,
                'after_shadow_sources_unchanged':after_shadow,'retained_trt_artifacts_unchanged':retained_unchanged,
                'trt_resource_evidence_unchanged':resource_unchanged,
                'trt_evidence':str(args.trt_evidence.resolve())})
            if not gate['passed']: raise RuntimeError('Paired outcome/shadow gate failed; all evidence retained')
    except BaseException:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        if child.poll() is None:
            try:
                request('close', timeout=3); child.wait(timeout=5)
            except Exception:
                pass
        cleanup_process_group(child, timeout=2)
        connection.close(); log.close()
        try:
            os.killpg(child.pid, 0)
            group_gone = False
        except ProcessLookupError:
            group_gone = True
        write(output/'process-cleanup.json', {'owned_pid': child.pid, 'returncode': child.returncode,
                                              'owned_process_group_gone': group_gone})
        del network, original
        gc.collect()
        if torch.cuda.is_initialized(): torch.cuda.empty_cache()
        if not group_gone:
            raise RuntimeError('Owned physics process group was not fully cleaned up')


if __name__ == '__main__':
    main()
