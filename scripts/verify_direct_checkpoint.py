"""Offline original-network/ONNX alignment and gradient checks; no training."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'rl'), str(ROOT / 'scripts'), str(ROOT.parent / 'gello_teleop')]
import numpy as np
import torch
from PIL import Image
import pyarrow.parquet as pq
from banana_direct.pytorch_policy import OriginalSmolVLAPolicy, rtc_arrays
from smolvla_edge_deploy.edge.runtime import SmolVLARuntime

MODEL = ROOT.parent / 'gello_teleop/smolvla_edge_pick_banana_gripper_smolvla_50ep_015000steps_7d_rtc_20260818/onnx'
CHECKPOINT = ROOT / 'models/pick_banana_gripper_015000/pretrained_model'
ASSETS = CHECKPOINT.parent / 'vlm-assets'


def verification_identity():
    """Bind numerical evidence to original weights, processors and actual code."""
    import importlib
    files = [*CHECKPOINT.glob('*'), *ASSETS.glob('*'), MODEL / 'norm.npz',
             MODEL / 'g1_prefix.onnx', MODEL / 'g2_denoise.onnx', MODEL / 'deploy_config.json',
             *sorted((ROOT / 'rl/banana_direct').glob('*.py')),
             Path(__file__).resolve(),
             *sorted((ROOT.parent / 'gello_teleop/smolvla_edge_deploy/edge').glob('*.py'))]
    for name in ['modeling_smolvla', 'configuration_smolvla', 'smolvlm_with_expert']:
        files.append(Path(importlib.import_module('lerobot.policies.smolvla.' + name).__file__))
    hashes = {str(p.resolve()): hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
              for p in files if p.is_file()}
    expected = json.loads((MODEL / 'deploy_config.json').read_text())['sha256']
    for rel, digest in expected.items():
        if hashes.get(str((MODEL / rel).resolve())) != digest:
            raise RuntimeError('Frozen ONNX deployment SHA mismatch: ' + rel)
    return {'checkpoint_sha256': hashes[str((CHECKPOINT / 'model.safetensors').resolve())],
            'sources_sha256': hashes,
            'versions': {p: importlib.metadata.version(p) for p in
                         ['torch', 'transformers', 'lerobot', 'onnxruntime-gpu']}}


def require_unused_offline_output(path):
    for name in ['alignment.json', 'gradient-check.json', 'alignment-progress.json', 'strict-load.json']:
        if (path / name).exists():
            raise FileExistsError('Preserve existing evidence; use a new output directory: ' + str(path / name))


def offline_evidence_gate(alignment, gradients, identity):
    if (alignment.get('identity') != identity or gradients.get('identity') != identity
            or alignment.get('all_passed') is not True
            or len(alignment.get('cases', [])) != 32
            or not all(row.get('passed') is True for row in alignment['cases'])
            or gradients.get('optimizer_step_performed') is not False
            or not np.isfinite(gradients.get('loss', float('nan')))):
        return False
    groups = gradients.get('groups', {})
    for name in ['action_expert', 'state_projection', 'action_projection']:
        group = groups.get(name, {})
        norm = group.get('gradient_norm', float('nan'))
        if (group.get('parameters', 0) <= 0 or group.get('requires_grad', 0) <= 0
                or group.get('tensors_with_grad', 0) <= 0
                or group.get('all_gradients_finite') is not True
                or not np.isfinite(norm) or norm <= 0):
            return False
    frozen = groups.get('frozen_vlm', {})
    return (frozen.get('parameters', 0) > 0 and frozen.get('requires_grad') == 0
            and frozen.get('tensors_with_grad') == 0 and frozen.get('gradient_norm') == 0.)


class StrictCudaRuntime(SmolVLARuntime):
    """Explicit FP32 CUDA comparison; existing deployment engines are unchanged."""
    def _load_ort(self, provider, *, engines_dir=None, trt_fp16=False):
        self.sess_opts.intra_op_num_threads = 1
        self.sess_opts.inter_op_num_threads = 1
        self.sess_opts.log_severity_level = 3
        providers = [('CUDAExecutionProvider', {'use_tf32': '0', 'cudnn_conv_algo_search': 'DEFAULT'}),
                     'CPUExecutionProvider']
        self.sess_g1 = self.ort.InferenceSession(str(self.models_dir / 'g1_prefix.onnx'),
                                                self.sess_opts, providers=providers)
        self.sess_g2 = self.ort.InferenceSession(str(self.models_dir / 'g2_denoise.onnx'),
                                                self.sess_opts, providers=providers)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def difference(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise RuntimeError('Mismatched/nonfinite comparison')
    delta = np.abs(a - b)
    return {'max_abs': float(delta.max()), 'mean_abs': float(delta.mean())}


def samples():
    with np.load(MODEL / 'norm.npz') as z:
        yield {'name': 'export-reference', 'wrist': z['img1_ref'], 'external': z['img2_ref'],
               'state': z['state_ref'], 'noise': z['noise_ref'], 'reference': z['ref_chunk'][0]}
    dataset = ROOT / 'datasets/pick_banana_50ep_lerobot_v3_20261006'
    conversion = json.loads((dataset / 'conversion.json').read_text())
    table = pq.read_table(dataset / 'data/chunk-000/file-000.parquet',
                          columns=['episode_index', 'frame_index', 'observation.state', 'source.camera_frame_ids'])
    rows = table.to_pylist()
    wanted = {(ep, fraction) for ep in [0, 10, 25, 49] for fraction in ['first', 'middle', 'last']}
    offsets = np.cumsum([0] + [e['frames'] for e in conversion['episodes']])
    for ep, fraction in sorted(wanted):
        n = conversion['episodes'][ep]['frames']
        index = {'first': 0, 'middle': n // 2, 'last': n - 1}[fraction]
        row = rows[int(offsets[ep]) + index]
        source = Path('/media/kaly-guo/gello_data/pick_banana') / conversion['episodes'][ep]['session']
        wrist_id, external_id = row['source.camera_frame_ids']
        yield {'name': f'demo-ep{ep:02d}-{fraction}',
               'wrist': np.load(source / 'rgb' / f'{wrist_id:08d}.npy', allow_pickle=False),
               'external': np.load(source / 'external_rgb' / f'{external_id:08d}.npy', allow_pickle=False),
               'state': np.asarray(row['observation.state'], np.float32),
               'noise': np.random.default_rng(101).standard_normal((1, 50, 32), dtype=np.float32)}
    previous = ROOT / 'docs/reinforcement-learning/evidence/20261002-contact-guard-adaptation/closed-loop/worker/policy'
    paths = sorted(previous.glob('*.npz'))
    if not paths:
        raise RuntimeError('No retained simulation observations available')
    for path in [paths[0], paths[len(paths)//2], paths[-1]]:
        with np.load(path) as z:
            rgb = np.asarray(Image.open(path.with_suffix('.jpg')))
            yield {'name': 'sim-' + path.stem, 'wrist': rgb[:, :640], 'external': rgb[:, 640:],
                   'state': z['state'],
                   'noise': np.random.default_rng(107).standard_normal((1, 50, 32), dtype=np.float32)}


def gradients(network, sample, output, identity):
    torch.cuda.empty_cache()
    network.policy.zero_grad(set_to_none=True)
    images, masks, state = network.prepare_inputs(sample['wrist'], sample['external'], sample['state'])
    with np.load(MODEL / 'norm.npz') as z:
        action = network.tensor(z['ref_chunk'])
    noise = network.tensor(sample['noise'])
    time_input = network.tensor([.5])
    losses = network.model(images, masks, network.lang_tokens, network.lang_masks, state,
                            action, noise=noise, time=time_input)
    loss = losses.mean()
    loss.backward()
    groups = {}
    for name, prefix in [('action_expert', 'model.vlm_with_expert.lm_expert.'),
                          ('state_projection', 'model.state_proj.'),
                          ('action_projection', 'model.action_out_proj.'),
                          ('frozen_vlm', 'model.vlm_with_expert.vlm.')]:
        params = [(n, p) for n, p in network.policy.named_parameters() if n.startswith(prefix)]
        grads = [p.grad for _, p in params if p.grad is not None]
        groups[name] = {'parameters': sum(p.numel() for _, p in params),
                        'requires_grad': sum(p.numel() for _, p in params if p.requires_grad),
                        'tensors_with_grad': len(grads),
                        'all_gradients_finite': all(bool(torch.isfinite(g).all()) for g in grads),
                        'gradient_norm': float(sum(float(g.double().square().sum()) for g in grads) ** .5)}
    for name in ['action_expert', 'state_projection', 'action_projection']:
        if groups[name]['tensors_with_grad'] == 0 or groups[name]['gradient_norm'] <= 0 or not groups[name]['all_gradients_finite']:
            raise RuntimeError('Original network is not differentiable: ' + name)
    if groups['frozen_vlm']['requires_grad'] or groups['frozen_vlm']['tensors_with_grad']:
        raise RuntimeError('Frozen VLM received gradients')
    result = {'identity': identity, 'loss': float(loss.detach()), 'groups': groups,
              'optimizer_step_performed': False, 'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated()}
    write(output / 'gradient-check.json', result)
    network.policy.zero_grad(set_to_none=True)
    print('GRADIENT CHECK', json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--skip-gradients', action='store_true')
    args = parser.parse_args()
    require_unused_offline_output(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    server_sha = json.loads((args.output / 'server-checkpoint-sha256.json').read_text())['sha256']
    actual_sha = hashlib.file_digest((CHECKPOINT / 'model.safetensors').open('rb'), 'sha256').hexdigest()
    if actual_sha != server_sha:
        raise RuntimeError('Downloaded checkpoint SHA mismatch')
    identity = verification_identity()
    print('Loading strictly verified original checkpoint', flush=True)
    network = OriginalSmolVLAPolicy(CHECKPOINT, ASSETS)
    write(args.output / 'strict-load.json', network.load_report)
    with np.load(MODEL / 'norm.npz') as z:
        if not np.array_equal(network.lang_tokens.cpu().numpy(), z['lang_tokens']) or not np.array_equal(network.lang_masks.cpu().numpy(), z['lang_masks']):
            raise RuntimeError('Language tokens differ from deployed export')
    print('Loading ONNX CUDA sessions', flush=True)
    runtime = StrictCudaRuntime(MODEL, provider='cuda')
    runtime.require_provider('CUDAExecutionProvider')
    tolerances = {'raw_chunk': 2e-4, 'normalized_chunk': 2e-3,
                  'prefix_cache': 2e-3, 'same_input_velocity': 2e-3}
    report = {'identity': identity, 'checkpoint_sha256': actual_sha, 'load': network.load_report,
              'versions': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'lerobot', 'onnxruntime-gpu']},
              'tolerances': tolerances, 'providers': runtime.sess_g1.get_providers(), 'cases': []}
    report['provider_options'] = runtime.sess_g1.get_provider_options()
    if report['provider_options']['CUDAExecutionProvider'].get('use_tf32') != '0':
        raise RuntimeError('Strict FP32 CUDA provider did not disable TF32')
    materialized = list(samples())
    for sample in materialized:
        tick = time.monotonic()
        with torch.no_grad():
            cache, masks = network.encode_prefix(sample['wrist'], sample['external'], sample['state'])
        ort_cache = runtime.encode_prefix(runtime._frame(sample['wrist']), runtime._frame(sample['external']),
                                          np.asarray(sample['state'], np.float32).reshape(1, 7))
        prefix_error = max(difference(p.cpu().numpy(), q)['max_abs'] for p, q in zip(cache, ort_cache[:-1]))
        if not np.array_equal(masks.cpu().numpy(), ort_cache[-1]):
            raise RuntimeError('Prefix masks differ')
        # Preserve and test one masked camera, including language/state token order.
        old_features = network.policy.config.input_features
        import draccus
        from lerobot.configs import PolicyFeature
        stale = json.loads((CHECKPOINT / 'config.json').read_text())['input_features']
        network.policy.config.input_features = {k: draccus.decode(PolicyFeature, v) for k, v in stale.items()}
        try:
            with torch.no_grad(): old_cache, old_masks = network.encode_prefix(sample['wrist'], sample['external'], sample['state'])
            unchanged = all(torch.equal(p, q) for p, q in zip(cache, old_cache)) and torch.equal(masks, old_masks)
        finally:
            network.policy.config.input_features = old_features
        if not unchanged:
            raise RuntimeError('Feature correction changed original prefix')
        for mode in ['no-leftover', 'with-leftover']:
            previous = None if mode == 'no-leftover' else np.random.default_rng(17).standard_normal((25, 32), dtype=np.float32)
            prev, weights = rtc_arrays(previous, inference_delay=0)
            feeds = {'prev_chunk_left_over': prev, 'prev_chunk_mask': weights}
            torch_x = network.tensor(sample['noise']).clone()
            ort_x = sample['noise'].copy()
            velocities = []
            with torch.no_grad():
                for index in range(10):
                    t = 1. + index * -.1
                    # Equal x and prefix cache isolate G2 from accumulated G1 drift.
                    equal_cache = [network.tensor(p) for p in ort_cache[:-1]]
                    same_torch = network.denoise_step(network.tensor(ort_x), network.tensor([t]), equal_cache,
                                                       network.tensor(ort_cache[-1]), network.tensor(prev), network.tensor(weights))
                    ort_v = runtime.denoise_step(ort_x, t, ort_cache, feeds)
                    velocities.append(difference(same_torch.cpu().numpy(), ort_v))
                    torch_v = network.denoise_step(torch_x, network.tensor([t]), cache, masks,
                                                   network.tensor(prev), network.tensor(weights))
                    torch_x = torch_x + -.1 * torch_v
                    ort_x = ort_x + -.1 * ort_v
            a, b = torch_x[0].cpu().numpy(), ort_x[0]
            ra = a[:, :7] * runtime.action_std + runtime.action_mean
            rb = b[:, :7] * runtime.action_std + runtime.action_mean
            interface_normalized, interface_raw = network.compute_action_chunk_full(
                sample['wrist'], sample['external'], sample['state'], noise=sample['noise'],
                prev_chunk_left_over=previous, inference_delay=0)
            row = {'sample': sample['name'], 'rtc': mode, 'prefix_cache_max_abs': prefix_error,
                   'feature_correction_exact_equal': unchanged, 'normalized': difference(a, b),
                   'raw': difference(ra, rb), 'execution_prefix_25': difference(ra[:25], rb[:25]),
                   'same_input_velocities': velocities,
                   'full_interface_normalized': difference(interface_normalized, a),
                   'full_interface_raw': difference(interface_raw, rb)}
            if mode == 'no-leftover' and 'reference' in sample:
                row['pytorch_vs_export_reference'] = difference(a, sample['reference'])
                row['onnx_vs_export_reference'] = difference(b, sample['reference'])
            row['passed'] = (row['raw']['max_abs'] <= tolerances['raw_chunk']
                             and row['normalized']['max_abs'] <= tolerances['normalized_chunk']
                             and prefix_error <= tolerances['prefix_cache']
                             and max(v['max_abs'] for v in velocities) <= tolerances['same_input_velocity']
                             and row['full_interface_raw']['max_abs'] <= tolerances['raw_chunk']
                             and row['full_interface_normalized']['max_abs'] <= tolerances['normalized_chunk'])
            report['cases'].append(row)
            np.savez_compressed(args.output / (sample['name'] + '-' + mode + '.npz'),
                                state=sample['state'], noise=sample['noise'], prev=prev, mask=weights,
                                pytorch_normalized=a, onnx_normalized=b, pytorch_raw=ra, onnx_raw=rb)
            write(args.output / 'alignment-progress.json', report)
            print('ALIGN', json.dumps({k: row[k] for k in ['sample', 'rtc', 'raw', 'normalized', 'passed']}), flush=True)
        print('Sample seconds', round(time.monotonic() - tick, 2), flush=True)
    report['all_passed'] = all(r['passed'] for r in report['cases'])
    report['wall_s'] = time.monotonic() - start
    report['gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    write(args.output / 'alignment.json', report)
    del runtime
    import gc
    gc.collect(); torch.cuda.empty_cache()
    if not report['all_passed']:
        raise RuntimeError('Offline original checkpoint/ONNX alignment did not pass; see alignment.json')
    if not args.skip_gradients:
        gradients(network, materialized[1], args.output, identity)
    if verification_identity() != identity:
        raise RuntimeError('Weights or execution sources changed during offline verification')
    print('OFFLINE VALIDATION COMPLETE', flush=True)


if __name__ == '__main__':
    main()
