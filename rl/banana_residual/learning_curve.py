"""Package committed milestone bundles without mixing normalization statistics."""
import json,os,shutil
from pathlib import Path
from .checkpoint import read_bundle,_sha256

def record_training_episode(path, info, training_step):
    """Small permanent episode journal, independent of rotating tick diagnostics."""
    outcome='model_limit' if info.get('model_limit') else 'success' if info['is_success'] else 'drop' if info['dropped'] else 'timeout'
    episode=info['episode']
    row=dict(training_step=int(training_step),base_seed=info['base_seed'],episode_id=info['episode_id'],
             outcome=outcome,model_limit=info.get('model_limit'),sim_seconds=info['sim_seconds'],
             return_sum=float(episode['r']),episode_steps=int(episode['l']),monitor_wall_s=float(episode['t']))
    with Path(path).open('a') as stream:
        stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
    return row

def prepare_milestone(training_directory, timesteps, output):
    current=Path(training_directory).resolve();output=Path(output)
    if output.exists():raise FileExistsError(output)
    config=json.loads((current/'config.json').read_text());visited=set()
    while current not in visited:
        visited.add(current)
        if json.loads((current/'config.json').read_text())!=config:
            raise ValueError('resume chain config mismatch')
        if (current/f'update_{timesteps:08d}.json').is_file():
            record=read_bundle(current,timesteps)
            output.mkdir(parents=True,exist_ok=False)
            for field,name in [('model','ppo_final.zip'),('normalization','vecnormalize.pkl')]:
                source=Path(record[field]);dest=output/name;shutil.copy2(source,dest)
                if _sha256(dest)!=record['sha256'][source.name]:raise ValueError('milestone copy hash mismatch')
            (output/'config.json').write_text(json.dumps(config,indent=2))
            (output/'checkpoint_manifest.json').write_text(json.dumps(record,indent=2))
            return record
        previous=json.loads((current/'run-options.json').read_text()).get('resume_from')
        if previous is None:raise FileNotFoundError(f'no committed checkpoint at {timesteps}')
        current=Path(previous).resolve()
    raise ValueError('resume chain contains a cycle')
