"""Commit a healthy policy and its observation statistics after each update."""
import hashlib
import json
import os
import re
from pathlib import Path
import torch
from .storage import DEFAULT_MIN_FREE_BYTES, ensure_disk_space


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_bundle(folder, timesteps=None):
    """Verify a committed local model/statistics pair before loading pickle data."""
    folder = Path(folder).resolve()
    if timesteps is not None and (type(timesteps) is not int or timesteps < 0):
        raise ValueError('checkpoint step must be a nonnegative integer')
    name = 'checkpoint_latest.json' if timesteps is None else f'update_{timesteps:08d}.json'
    record = json.loads((folder/name).read_text())
    step = record['num_timesteps']
    if type(step) is not int or step < 0 or timesteps is not None and step != timesteps:
        raise ValueError('checkpoint step mismatch')
    for key, suffix in [('model', '.zip'), ('normalization', '_vecnormalize.pkl')]:
        path = Path(record[key]).resolve()
        if path != folder/f'update_{step:08d}{suffix}':
            raise ValueError('checkpoint path does not belong to selected run/step')
        if _sha256(path) != record['sha256'].get(path.name):
            raise ValueError('checkpoint hash mismatch: '+path.name)
    return record


def load_training_bundle(algorithm, vector_env, folder):
    """Resume optimizer and statistics into a fresh episode, not a physics snapshot."""
    from stable_baselines3.common.vec_env import VecNormalize
    record = read_bundle(folder)
    normalizer = VecNormalize.load(record['normalization'], vector_env)
    normalizer.training = True
    normalizer.norm_reward = False
    model = algorithm.load(record['model'], env=normalizer, device='cpu', force_reset=True)
    if model.num_timesteps != record['num_timesteps'] or model._n_updates != record['n_updates']:
        raise ValueError('checkpoint counters do not match saved policy')
    if not model.policy.optimizer.state_dict()['state']:
        raise ValueError('checkpoint has no trained optimizer state')
    return model, normalizer, record


def save_bundle(model, normalizer, folder, keep_last=8, min_free_bytes=DEFAULT_MIN_FREE_BYTES):
    if keep_last is not None and keep_last < 1:
        raise ValueError('keep_last must retain at least the latest bundle')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if normalizer is None: raise ValueError('observation normalizer required')
    if any(not torch.isfinite(p).all() for p in model.policy.parameters()):
        raise ValueError('nonfinite policy cannot be committed')
    ensure_disk_space(folder, min_free_bytes)
    tag = f'update_{model.num_timesteps:08d}'
    policy = folder/(tag+'.zip')
    stats = folder/(tag+'_vecnormalize.pkl')
    if policy.exists() or stats.exists(): raise FileExistsError(tag)
    model.save(policy)
    ensure_disk_space(folder, min_free_bytes)
    normalizer.save(stats)
    for path in (policy, stats):
        with path.open('rb') as stream: os.fsync(stream.fileno())
    result = dict(model=str(policy.resolve()), normalization=str(stats.resolve()),
                  num_timesteps=model.num_timesteps, n_updates=model._n_updates,
                  sha256={p.name:_sha256(p) for p in (policy, stats)})
    # Every update gets its own integrity record; latest changes only after the
    # complete pair is durable. Milestones can then be verified independently.
    for target in (folder/(tag+'.json'), folder/'checkpoint_latest.json'):
        pending = target.with_suffix('.tmp')
        pending.write_text(json.dumps(result, indent=2))
        with pending.open('rb') as stream: os.fsync(stream.fileno())
        pending.replace(target)
        # Commit the pair and per-update directory entries BEFORE publishing
        # latest, then durably commit latest's rename too.
        fd = os.open(folder, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    if keep_last is not None:
        pairs = []
        for candidate in folder.glob('update_*.zip'):
            match = re.fullmatch(r'update_(\d{8,})\.zip', candidate.name)
            paired = candidate.with_name(candidate.stem+'_vecnormalize.pkl')
            if match and paired.is_file() and candidate != policy:
                pairs.append((int(match[1]), candidate, paired))
        pairs.sort(key=lambda pair: pair[0], reverse=True)
        for _, old_policy, old_stats in pairs[keep_last-1:]:
            old_policy.unlink()
            old_stats.unlink()
            old_policy.with_suffix('.json').unlink(missing_ok=True)
    return result
