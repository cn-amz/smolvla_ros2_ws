"""Gymnasium low-dimensional privileged residual environment, CPU learner."""
import json,os,subprocess,time,uuid
from pathlib import Path
from multiprocessing import Pipe
import gymnasium as gym
import numpy as np
from .core import SCALE,LiftTask,residual_scale
from .seeds import validate_base_seed,validate_seed_pool
from .contact_guard import ContactGuard
from .storage import RotatingJsonl,RotatingPipeLog,StorageBudgetError
from .ipc import (DeadlineConnection, InfrastructureError, ProtocolError, RemoteWorkerError,
                  RemotePhysicsError, cleanup_process_group)
ROOT=Path(__file__).resolve().parents[2]

class BananaResidualEnv(gym.Env):
 metadata={'render_modes':[]}
 def __init__(self,output,max_steps=600,gamma=.99,residual_gain=1.,contact_guard=False,model_validity_limits=True,precision="fp32",allow_reference_drift=False,base_seed_pool=None,volume_measure='tetra',gravity_compensation='none',arm_residual_multiplier=1.,wrist_camera_convention='legacy',contact_guard_protocol='legacy'):
  if volume_measure not in ('tetra','trilinear'):raise ValueError("volume_measure must be 'tetra' or 'trilinear'")
  ContactGuard(protocol=contact_guard_protocol,volume_measure=volume_measure)
  self.contact_guard_protocol=contact_guard_protocol
  if gravity_compensation not in ('none','arm_bias'):raise ValueError("gravity_compensation must be 'none' or 'arm_bias'")
  residual_scale(residual_gain,arm_residual_multiplier)
  self.arm_residual_multiplier=float(arm_residual_multiplier)
  if wrist_camera_convention not in ('legacy','opencv'):raise ValueError("wrist_camera_convention must be 'legacy' or 'opencv'")
  self.wrist_camera_convention=wrist_camera_convention
  self.gravity_compensation=gravity_compensation
  self.volume_measure=volume_measure
  self.base_seed_pool=base_seed_pool
  if precision not in ("fp32","fp16"):raise ValueError("precision must be fp32 or fp16")
  if allow_reference_drift and precision!="fp16":raise ValueError("drift override requires fp16")
  super().__init__();self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
  self.action_space=gym.spaces.Box(-1,1,(7,),np.float32)
  self.observation_space=gym.spaces.Box(-np.inf,np.inf,(74,),np.float32)
  self.contact_guard=bool(contact_guard)
  self.model_validity_limits=bool(model_validity_limits)
  self.residual_gain=float(residual_gain)
  if not 0<self.residual_gain<=1:raise ValueError('residual_gain must be in (0,1]')
  self.max_steps=max_steps;self.gamma=gamma;self.episode=-1;self.rid=0;self.run_id=uuid.uuid4().hex;self.closed=False;self.ready=False
  connection,other=Pipe();self.conn=DeadlineConnection(connection);self.log=RotatingPipeLog(self.output/'worker.log');self.trace=RotatingJsonl(self.output/'transitions.jsonl')
  prefix=Path('/home/kaly-guo/anaconda3/envs/smolvla_ur5e');site=prefix/'lib/python3.12/site-packages'
  libs=':'.join(str(site/p) for p in ['nvidia/cu13/lib','nvidia/cudnn/lib','tensorrt_libs'])
  self.child=None
  try:
   self.child=subprocess.Popen([str(prefix/'bin/python'),'-u',str(ROOT/'rl/banana_residual/worker.py'),str(other.fileno()),str(self.output),precision,str(int(allow_reference_drift))],pass_fds=(other.fileno(),),start_new_session=True,env={**os.environ,'LD_LIBRARY_PATH':libs+':'+os.environ.get('LD_LIBRARY_PATH',''),'SMOLVLA_PARENT_PID':str(os.getpid()),'SMOLVLA_SOFTBODY_VOLUME_MEASURE':volume_measure,'SMOLVLA_CONTACT_GUARD_PROTOCOL':contact_guard_protocol,'SMOLVLA_GRAVITY_COMPENSATION':gravity_compensation,'SMOLVLA_WRIST_CAMERA_CONVENTION':wrist_camera_convention,'SMOLVLA_ARM_RESIDUAL_MULTIPLIER':str(self.arm_residual_multiplier)},stdout=self.log,stderr=subprocess.STDOUT)
   other.close();self.log.seal()
   self.manifest=self._recv(240)['manifest']
   if self.manifest['simulation'].get('contact_guard_protocol','legacy')!=contact_guard_protocol:raise ProtocolError('physics child contact guard protocol mismatch')
   if self.manifest['simulation']['physics_config'].get('volume_measure','tetra')!=volume_measure:raise ProtocolError('physics child volume measure mismatch')
   if self.manifest['simulation']['physics_config'].get('wrist_camera_convention','legacy')!=wrist_camera_convention:raise ProtocolError('physics child wrist camera convention mismatch')
   if self.manifest.get('arm_residual_multiplier',1.)!=self.arm_residual_multiplier:raise ProtocolError('worker arm residual multiplier mismatch')
   if self.manifest['simulation']['physics_config'].get('gravity_compensation','none')!=gravity_compensation:raise ProtocolError('physics child gravity compensation mismatch')
  except BaseException:
   other.close();self.conn.close();self.close();raise
 def _check_response(self,r):
  if getattr(getattr(self,'log',None),'error',None) is not None:raise self.log.error
  if not isinstance(r,dict) or 'ok' not in r:raise ProtocolError('invalid worker response')
  if not r['ok']:
   kind=r.get('worker_kind')
   error=InfrastructureError if kind=='infrastructure' else RemotePhysicsError if kind=='physics' else RemoteWorkerError
   raise error(r['error'])
  return r
 def _recv(self,timeout=120):
  return self._check_response(self.conn.recv(timeout=timeout))
 def _request(self,command,timeout=120,**kw):
  self.rid+=1
  try:
   r=self.conn.request(dict(command=command,request_id=self.rid,run_id=self.run_id,episode=self.episode,**kw),timeout=timeout)
   if not isinstance(r,dict) or r.get('request_id')!=self.rid or r.get('run_id')!=self.run_id:raise ProtocolError('request identity mismatch')
   return self._check_response(r)
  except (InfrastructureError,RemoteWorkerError,StorageBudgetError):
   self.conn.close();self.close()
   if getattr(getattr(self,'log',None),'error',None) is not None:raise self.log.error
   raise
 def _observation(self,r,velocity):
  m=r['metrics'];contacts=m['pad_banana_contacts'];force=m['pad_banana_normal_force_abs_sum_n']
  o=np.r_[m['state'],m['arm_qdot'],m['banana_minus_pad_midpoint_world'],velocity,m['banana_bottom_clearance_m'],
          [force['left_pad']/50,force['right_pad']/50],[contacts['left_pad']>0,contacts['right_pad']>0,m['banana_table_contacts']>0],
          np.asarray(r['base']).ravel(),np.asarray(r['residual'])[-1]/SCALE,[self.steps/self.max_steps,(self.steps%10)/10],self.task.hold_ticks/200,m['flex_min_volume_ratios'],float(m['contact_guard_active'])].astype(np.float32)
  if o.shape!=(74,) or not np.isfinite(o).all():raise RuntimeError('invalid privileged observation')
  return o
 @property
 def base_seed_pool(self):
  return getattr(self,'_base_seed_pool',None)
 @base_seed_pool.setter
 def base_seed_pool(self,values):
  self._base_seed_pool=None if values is None else validate_seed_pool(values)
 def reset(self,*,seed=None,options=None):
  options=options or {}
  explicit=validate_base_seed(options['base_seed']) if 'base_seed' in options else None
  super().reset(seed=seed);self.episode+=1;self.steps=0;self.task=LiftTask();self.last_action=np.zeros(7,np.float32)
  self.base_seed=explicit if explicit is not None else (self.base_seed_pool[int(self.np_random.integers(len(self.base_seed_pool)))] if self.base_seed_pool is not None else 0)
  r=self._request('reset',base_seed=self.base_seed,residual_gain=self.residual_gain,contact_guard=self.contact_guard,model_validity_limits=self.model_validity_limits);self.metrics=r['metrics'];self.origin=self.metrics['sim_time'];self.ready=True
  return self._observation(r,np.zeros(3)),{'episode_id':self.episode,'base_seed':self.base_seed,'privileged':True}
 def step(self,action):
  if not self.ready:raise RuntimeError('reset required')
  u=np.asarray(action,np.float32)
  if u.shape!=(7,) or not np.isfinite(u).all():raise ValueError('finite action[7] required')
  u=np.clip(u,-1,1);start=time.perf_counter();old=self.metrics;r=self._request('step',action=u);self.steps+=1
  self.metrics=r['metrics'];new_success=False;new_drop=False
  for row in r['rows']:
   event=self.task.advance(row);new_success|=event['new_success'];new_drop|=event['new_drop']
  model_limit=r.get('model_limit')
  if model_limit:self.task.success=False
  terminated=bool(self.task.success or self.task.dropped or model_limit)
  truncated=bool(self.steps>=self.max_steps and not terminated)
  shaping=self.gamma*(0. if terminated else self.task.potential(self.metrics))-self.task.potential(old)
  terms=dict(shaping=shaping,success=10.*(new_success and not model_limit),drop=-5.*(new_drop and not model_limit),model_limit=-5.*bool(model_limit),magnitude=-.01*float(np.mean(u*u)),smoothness=-.01*float(np.mean((u-self.last_action)**2)))
  reward=float(sum(terms.values()));self.last_action=u.copy()
  elapsed=self.metrics['sim_time']-old['sim_time']
  if not 1<=len(r['rows'])<=5:raise RuntimeError('invalid physical row count')
  if model_limit:
   if not (len(r['rows'])-1)*.01 < elapsed <= len(r['rows'])*.01+1e-7:raise RuntimeError('terminal physical clock drift')
  elif abs(elapsed-len(r['rows'])*.01)>1e-7:raise RuntimeError('physical clock drift')
  if not model_limit and abs(self.metrics['sim_time']-self.origin-self.steps*.05)>1e-7:raise RuntimeError('simulation clock drift')
  velocity=(np.array(self.metrics['banana_center'])-old['banana_center'])/elapsed
  obs=self._observation(r,velocity)
  info=dict(is_success=bool(self.task.success),dropped=bool(self.task.dropped),reward_terms=terms,sim_seconds=self.steps*.05,
            model_limit=model_limit,physical_ticks=len(r['rows']),
            contact_guard_ticks=sum(bool(row.get('contact_guard',{}).get('intervened',False)) for row in r['rows']),
            episode_id=self.episode,base_seed=self.base_seed,transition=self.steps,wall_s=time.perf_counter()-start,privileged=True)
  info['sim_seconds']=self.metrics['sim_time']-self.origin
  self.trace.write(json.dumps({**info,'reward':reward,'terminated':terminated,'truncated':truncated})+'\n');self.trace.flush()
  if terminated or truncated:self.ready=False
  return obs,reward,terminated,truncated,info
 def close(self):
  if self.closed:return
  self.closed=True;self.ready=False
  try:
   if self.child is not None and self.child.poll() is None and not self.conn.closed:
    try:self._request('close',timeout=5)
    except (InfrastructureError,RemoteWorkerError,StorageBudgetError):pass
  finally:
   self.conn.close()
   try:
    if self.child is not None:cleanup_process_group(self.child,timeout=2)
   finally:self.log.close();self.trace.close()
