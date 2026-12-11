"""Simulation-only CPU PPO smoke training with mandatory local preflight."""
import argparse,json,sys,time,traceback,hashlib,importlib.metadata,signal
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'rl'),str(ROOT/'scripts')]

# Zero-residual preflight must reproduce the reference of the SAME physics protocol.
ZERO_BASELINE_REFERENCES={'tetra':'docs/rl-15000-resource-20260922-warmed/episode_00_physics.jsonl',
                          'trilinear':'docs/reinforcement-learning/evidence/20260927-pad-compression-rootcause/zero-baseline-trilinear/episode_00_physics.jsonl'}

def zero_baseline_reference(volume_measure='tetra', gravity_compensation='none', wrist_camera_convention='legacy'):
 if wrist_camera_convention not in ('legacy','opencv'):raise ValueError('wrist_camera_convention must be legacy or opencv')
 if wrist_camera_convention=='opencv':
  if volume_measure=='trilinear' and gravity_compensation=='arm_bias':
   return ROOT/'docs/reinforcement-learning/evidence/20261001-wrist-camera-convention/zero-baseline-trilinear-arm-bias-opencv/episode_00_physics.jsonl'
  raise ValueError('no validated zero baseline for this camera/gravity/volume protocol')
 if volume_measure not in ZERO_BASELINE_REFERENCES:raise ValueError('volume_measure must be tetra or trilinear')
 if gravity_compensation == 'none':return ROOT/ZERO_BASELINE_REFERENCES[volume_measure]
 if gravity_compensation == 'arm_bias' and volume_measure == 'trilinear':
  return ROOT/'docs/reinforcement-learning/evidence/20260930-gravity-compensation/zero-baseline-trilinear-arm-bias/episode_00_physics.jsonl'
 raise ValueError('no validated zero baseline for this gravity/volume protocol')

def prepare_training_config(cfg):
 """Validate fixed-scene seed partitions and separate PPO constructor arguments."""
 from banana_residual.seeds import validate_base_seed,validate_seed_pool
 from banana_residual.core import residual_scale
 from banana_residual.contact_guard import ContactGuard
 if validate_base_seed(cfg.get('n_envs',1),'n_envs')!=1:raise ValueError('training supports n_envs=1 only')
 pools={key:validate_seed_pool(cfg[key],key) if key in cfg else None
        for key in ('base_seed_pool','validation_base_seeds','final_holdout_base_seeds')}
 train=pools['base_seed_pool'] if pools['base_seed_pool'] is not None else (0,)
 validation=pools['validation_base_seeds'];holdout=pools['final_holdout_base_seeds']
 if holdout is not None and 0 in holdout:raise ValueError('final holdout must exclude preflight/reload seed 0')
 partitions={'training':train,'validation':validation,'final_holdout':holdout}
 names=list(partitions)
 for i,name in enumerate(names):
  for other in names[i+1:]:
   if set(partitions[name] or ()).intersection(partitions[other] or ()):
    raise ValueError(f'{name} and {other} base seeds must be disjoint')
 protocol=dict(training_base_seeds=list(train),
               evaluation_base_seeds=list(validation) if validation is not None else [0,0],
               evaluation_mode='held_out_base_seeds' if validation is not None else 'repeated_seed_determinism_check',
               final_holdout_base_seeds=list(holdout) if holdout is not None else [],
               final_holdout_used=False)
 if cfg.get('volume_measure','tetra') not in ZERO_BASELINE_REFERENCES:raise ValueError('volume_measure must be tetra or trilinear')
 protocol['volume_measure']=cfg.get('volume_measure','tetra')
 protocol['contact_guard_protocol']=cfg.get('contact_guard_protocol','legacy')
 ContactGuard(protocol=protocol['contact_guard_protocol'],volume_measure=protocol['volume_measure'])
 protocol['gravity_compensation']=cfg.get('gravity_compensation','none')
 protocol['wrist_camera_convention']=cfg.get('wrist_camera_convention','legacy')
 protocol['arm_residual_multiplier']=cfg.get('arm_residual_multiplier',1.)
 residual_scale(cfg.get('residual_gain',1.),protocol['arm_residual_multiplier'])
 zero_baseline_reference(protocol['volume_measure'],protocol['gravity_compensation'],protocol['wrist_camera_convention'])
 excluded={'task','total_timesteps','n_envs','max_episode_steps','residual_gain','contact_guard','contact_guard_protocol','volume_measure','gravity_compensation','arm_residual_multiplier','wrist_camera_convention',*pools}
 return {key:value for key,value in cfg.items() if key not in excluded},protocol

def evaluate_on_base_seeds(env,normalizer,model,base_seeds):
 """Avoid vector-env auto-resets: one explicit raw reset per evaluation case."""
 if normalizer.training:raise ValueError('evaluation normalization must be frozen')
 rows=[]
 for base_seed in base_seeds:
  raw,reset_info=env.reset(options={'base_seed':base_seed})
  obs=normalizer.normalize_obs(raw[None,:]);ret=0.;steps=0;start=time.perf_counter();action_hash=hashlib.sha256()
  while True:
   action,_=model.predict(obs,deterministic=True);action_hash.update(action.tobytes())
   raw,reward,terminated,truncated,info=env.step(action[0]);ret+=float(reward);steps+=1
   if terminated or truncated:break
   obs=normalizer.normalize_obs(raw[None,:])
  if info['base_seed']!=base_seed or reset_info['base_seed']!=base_seed:raise RuntimeError('evaluation base seed mismatch')
  rows.append(dict(base_seed=info['base_seed'],episode_id=info['episode_id'],steps=steps,return_sum=ret,
                   success=bool(info['is_success']),dropped=bool(info['dropped']),model_limit=info.get('model_limit'),
                   sim_seconds=info['sim_seconds'],action_sha256=action_hash.hexdigest(),wall_s=time.perf_counter()-start))
 return rows

def run(args):
 def interrupted(signum,frame):raise KeyboardInterrupt('owned training interrupted')
 signal.signal(signal.SIGTERM,interrupted)
 signal.signal(signal.SIGHUP,interrupted)
 import torch
 import psutil
 from stable_baselines3 import PPO
 from stable_baselines3.common.callbacks import BaseCallback
 from stable_baselines3.common.env_checker import check_env
 from stable_baselines3.common.monitor import Monitor
 from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
 from banana_residual.env import BananaResidualEnv
 from banana_residual.checkpoint import save_bundle,read_bundle,load_training_bundle
 from banana_residual.learning_curve import record_training_episode
 from rl_probe.resources import ResourceMonitor
 from banana_residual.storage import RotatingJsonl,ensure_disk_space
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 cfg=json.loads(args.config.read_text());params,seed_protocol=prepare_training_config(cfg)
 (out/'config.json').write_text(json.dumps(cfg,indent=2))
 physics_sources=list((ROOT/'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge').glob('softbody*.py'))
 physics_sources.append(ROOT/'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/assets/softbody/materials.json')
 manifest=dict(python=sys.executable,torch=torch.__version__,torch_cuda_version=torch.version.cuda,packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()},sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*list((ROOT/'rl/banana_residual').glob('*.py')),ROOT/'scripts/rl_baseline.py',*physics_sources]})
 (out/'learner_manifest.json').write_text(json.dumps(manifest,indent=2))
 resume_from=getattr(args,'resume_from',None)
 keep_all=bool(getattr(args,'keep_all_checkpoints',False))
 resume_record=None
 if resume_from is not None:
  resume_from=resume_from.resolve()
  if json.loads((resume_from/'config.json').read_text())!=cfg:raise ValueError('resume config differs from original training')
  previous_manifest=json.loads((resume_from/'learner_manifest.json').read_text())
  if previous_manifest['sources']!=manifest['sources'] or previous_manifest['torch']!=manifest['torch']:raise ValueError('resume source/runtime mismatch')
  resume_record=read_bundle(resume_from)
  if resume_record['num_timesteps']>=cfg['total_timesteps']:raise ValueError('checkpoint already reached training budget')
 (out/'run-options.json').write_text(json.dumps(dict(keep_all_checkpoints=keep_all,resume_from=str(resume_from) if resume_from else None,resume_record=resume_record,resume_semantics='new episode; policy/optimizer/normalization/counters restored, not physics/RNG trajectory'),indent=2))
 if torch.version.cuda is not None:raise RuntimeError('isolated learner must use CPU-only PyTorch')
 monitor=ResourceMonitor(out);monitor.start();env=None;vec=None
 report=dict(status='running',scope=f"{cfg['total_timesteps']}-step fixed-scene training; not a convergence guarantee",preflight=[],model_validity_limits=True,model_limit_terminal_penalty=-5.,seed_protocol=seed_protocol)
 def save():
  temporary=out/'result.tmp';temporary.write_text(json.dumps(report,indent=2,allow_nan=False));temporary.replace(out/'result.json')
 try:
  monitor.phase='worker_start'
  env=BananaResidualEnv(out/'environment',max_steps=cfg['max_episode_steps'],gamma=cfg['gamma'],residual_gain=cfg.get('residual_gain',1.),contact_guard=cfg.get('contact_guard',False),contact_guard_protocol=cfg.get('contact_guard_protocol','legacy'),volume_measure=cfg.get('volume_measure','tetra'),gravity_compensation=cfg.get('gravity_compensation','none'),wrist_camera_convention=cfg.get('wrist_camera_convention','legacy'),arm_residual_multiplier=cfg.get('arm_residual_multiplier',1.))
  print('Running SB3 environment check',flush=True)
  monitor.phase='env_check';check_env(env,warn=True,skip_render_check=True);report['check_env']='passed'
  if args.reuse_preflight is None:
   print('Running 30 s zero-residual baseline comparison',flush=True)
   monitor.phase='zero_residual_preflight';env.contact_guard=False;obs,_=env.reset(seed=0,options={'base_seed':0});zero_ep=env.episode;start=time.perf_counter()
   for _ in range(cfg['max_episode_steps']):
    obs,reward,term,trunc,info=env.step(np.zeros(7,np.float32))
    if term or trunc:break
   reference=zero_baseline_reference(cfg.get('volume_measure','tetra'),cfg.get('gravity_compensation','none'),cfg.get('wrist_camera_convention','legacy'))
   original=[json.loads(x) for x in reference.read_text().splitlines()]
   actual=[json.loads(x) for x in (out/f'environment/physics/episode_{zero_ep:02d}_physics.jsonl').read_text().splitlines()]
   if len(original)!=len(actual):raise RuntimeError('zero residual changed baseline episode length')
   errors={k:float(np.max(np.abs(np.asarray([x[k] for x in original])-np.asarray([x[k] for x in actual])))) for k in ['state','banana_center','applied_ctrl']}
   report['zero_baseline_max_abs_diff']=errors
   if max(errors.values())>1e-5:raise RuntimeError('zero residual does not reproduce warmed baseline')
   report['preflight'].append(dict(mode='zero_governor_off',episode=zero_ep,wall_s=time.perf_counter()-start,last_info=info))
   print('Zero baseline differences: '+str(errors),flush=True)
   monitor.phase='bounded_residual_preflight';env.contact_guard=cfg.get('contact_guard',False);env.reset(seed=0,options={'base_seed':0});start=time.perf_counter();peak=-float('inf');residual=np.array([0,0,0,0,0,0,.5],np.float32)
   for _ in range(cfg['max_episode_steps']):
    obs,reward,term,trunc,info=env.step(residual);peak=max(peak,env.metrics['banana_bottom_clearance_m'])
    if term or trunc:break
   report['preflight'].append(dict(mode='gripper_positive',gripper_delta=.05*cfg.get('residual_gain',1.),episode=env.episode,max_clearance_m=peak,wall_s=time.perf_counter()-start,last_info=info))
   save();print('Bounded residual preflight: '+str(report['preflight'][-1]),flush=True)
  else:
   previous=json.loads((args.reuse_preflight/'result.json').read_text())
   old_config=json.loads((args.reuse_preflight/'config.json').read_text())
   old_manifest=json.loads((args.reuse_preflight/'learner_manifest.json').read_text())
   if old_config!=cfg or previous.get('check_env')!='passed' or len(previous.get('preflight',[]))!=2:raise RuntimeError('incompatible preflight evidence')
   for source in [ROOT/'rl/banana_residual/core.py',ROOT/'rl/banana_residual/contact_guard.py',ROOT/'rl/banana_residual/worker.py',ROOT/'rl/banana_residual/env.py',ROOT/'rl/banana_residual/seeds.py',ROOT/'scripts/rl_baseline.py',*physics_sources]:
    path=str(source)
    if old_manifest['sources'].get(path)!=manifest['sources'][path]:raise RuntimeError('preflight physics/worker/action source changed or evidence missing')
   if max(previous['zero_baseline_max_abs_diff'].values())>1e-5:raise RuntimeError('previous baseline failed')
   report['preflight']=previous['preflight'];report['zero_baseline_max_abs_diff']=previous['zero_baseline_max_abs_diff']
   report['preflight_reused_from']=str(args.reuse_preflight.resolve());save()
   print('Reusing matching preflight evidence; environment, controller and worker hashes checked',flush=True)
  class HealthyPPO(PPO):
   def train(self):
    monitor.phase='ppo_update';rss_before=psutil.Process().memory_info().rss;start=time.perf_counter();super().train();update_s=time.perf_counter()-start;rss_after=psutil.Process().memory_info().rss
    for p in self.policy.parameters():
     if not torch.isfinite(p).all():raise RuntimeError('nonfinite policy parameter')
    logs={k:float(v) for k,v in self.logger.name_to_value.items() if k.startswith('train/') and np.isscalar(v)}
    for k,v in logs.items():
     if k!='train/explained_variance' and not np.isfinite(v):raise RuntimeError('nonfinite training metric '+k)
    logs={k:(v if np.isfinite(v) else None) for k,v in logs.items()}
    checkpoint=save_bundle(self,self.get_vec_normalize_env(),out,keep_last=None if keep_all else 8)
    with RotatingJsonl(out/'updates.jsonl') as f:f.write(json.dumps(dict(timesteps=self.num_timesteps,wall_s=update_s,learner_rss_before_mib=rss_before/2**20,learner_rss_after_mib=rss_after/2**20,checkpoint=checkpoint,metrics=logs))+'\n')
    report.update(actual_timesteps=self.num_timesteps,sb3_n_updates=self._n_updates,latest_checkpoint=checkpoint,phase='training');save()
    print(json.dumps(dict(training_step=self.num_timesteps,total_timesteps=cfg['total_timesteps'],update_s=update_s,metrics=logs)),flush=True)
    monitor.phase='rollout'
  class HealthCallback(BaseCallback):
   def _on_rollout_start(self):monitor.phase='rollout'
   def _on_step(self):
    for done,info in zip(self.locals['dones'],self.locals['infos']):
     if done:record_training_episode(out/'training_episodes.jsonl',info,self.num_timesteps)
    return True
   def _on_rollout_end(self):
    b=self.model.rollout_buffer
    for name in ['observations','actions','rewards','log_probs','advantages','returns']:
     if not np.isfinite(getattr(b,name)).all():raise RuntimeError('nonfinite rollout '+name)
    ensure_disk_space(out,required_bytes=16*1024**2)
    self.model.save(out/'latest_pre_update')
  # Enable stochastic base-noise sampling only after deterministic checks finish.
  env.base_seed_pool=cfg.get('base_seed_pool')
  raw_vec=DummyVecEnv([lambda:Monitor(env)])
  if resume_from is None:
   vec=VecNormalize(raw_vec,norm_obs=True,norm_reward=False,gamma=cfg['gamma'],clip_obs=10.)
   model=HealthyPPO('MlpPolicy',vec,verbose=0,**params)
  else:
   model,vec,resume_record=load_training_bundle(HealthyPPO,raw_vec,resume_from)
   report.update(resumed_from=str(resume_from),resumed_at_timesteps=model.num_timesteps);save()
  remaining=cfg['total_timesteps']-model.num_timesteps
  start=time.perf_counter();model.learn(total_timesteps=remaining,callback=HealthCallback(),reset_num_timesteps=resume_from is None)
  report['training_wall_s']=time.perf_counter()-start;report['actual_timesteps']=model.num_timesteps;report['sb3_n_updates']=model._n_updates
  ensure_disk_space(out,required_bytes=16*1024**2)
  monitor.phase='checkpoint';model.save(out/'ppo_final');vec.save(out/'vecnormalize.pkl')
  # Reload both model/optimizer and normalization while retaining the single GPU worker.
  reloaded=PPO.load(out/'ppo_final.zip',device='cpu')
  eval_vec=VecNormalize.load(out/'vecnormalize.pkl',vec.venv);eval_vec.training=False;eval_vec.norm_reward=False
  vec.training=False
  if not np.array_equal(vec.obs_rms.mean,eval_vec.obs_rms.mean):raise RuntimeError('normalization reload mismatch')
  report['optimizer_state_entries']=len(reloaded.policy.optimizer.state_dict()['state'])
  if report['optimizer_state_entries']==0:raise RuntimeError('optimizer state not restored')
  raw_probe,_=env.reset(options={'base_seed':0});probe=eval_vec.normalize_obs(raw_probe[None,:])
  report['reload_probe_base_seed']=0
  before,_=model.predict(probe,deterministic=True);after,_=reloaded.predict(probe,deterministic=True)
  report['reload_action_max_abs_diff']=float(np.max(np.abs(before-after)))
  if report['reload_action_max_abs_diff']>1e-7:raise RuntimeError('reload changed deterministic action')
  frozen_count=float(eval_vec.obs_rms.count)
  monitor.phase='evaluation';report['evaluation_mode']=seed_protocol['evaluation_mode']
  report['evaluation']=evaluate_on_base_seeds(env,eval_vec,reloaded,seed_protocol['evaluation_base_seeds'])
  report['evaluation_normalization_frozen']=float(eval_vec.obs_rms.count)==frozen_count
  if report['evaluation_mode']=='repeated_seed_determinism_check':
   report['evaluation_actions_repeated']=report['evaluation'][0]['action_sha256']==report['evaluation'][1]['action_sha256']
  if not report['evaluation_normalization_frozen']:raise RuntimeError('evaluation updated normalization')
  report['status']='completed';save()
 except BaseException:
  report['status']='failed';report['error']=traceback.format_exc();save();raise
 finally:
  monitor.phase='cleanup'
  if vec is not None:vec.close()
  elif env is not None:env.close()
  report['resource_summary']=monitor.close();save()

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--reuse-preflight',type=Path);p.add_argument('--config',type=Path,default=ROOT/'rl/configs/residual_ppo_15000_contact_guard.json')
 p.add_argument('--keep-all-checkpoints',action='store_true',help='Preserve every healthy model/normalizer update for learning curves')
 p.add_argument('--resume-from',type=Path,help='Resume matching config/source healthy checkpoint into a new output directory and fresh episode')
 run(p.parse_args())
