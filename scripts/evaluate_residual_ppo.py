#!/usr/bin/env python3
"""Paired, resumable frozen-model evaluation. Never trains or retries errors silently."""
import argparse,fcntl,hashlib,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'rl'))
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from banana_residual.env import BananaResidualEnv
from banana_residual.ipc import InfrastructureError,RemotePhysicsError
from banana_residual.evaluation import CaseStore,run_cases
from banana_residual.assessment import VALID_OUTCOMES, summarize_evaluation
from banana_residual.startup import digest
from banana_residual.storage import ensure_disk_space
from rl_probe.resources import ResourceMonitor

VALID=VALID_OUTCOMES

def summarize(rows,count,methods=('original','reinforced')):
    return summarize_evaluation(rows,count,methods)


def environment_protocol(cfg):
    """Resolve legacy defaults once for both the manifest and actual worker."""
    from banana_residual.contact_guard import ContactGuard
    defaults=dict(volume_measure='tetra',gravity_compensation='none',wrist_camera_convention='legacy',
                  arm_residual_multiplier=1.,contact_guard_protocol='legacy')
    options={key:cfg.get(key,value) for key,value in defaults.items()}
    ContactGuard(protocol=options['contact_guard_protocol'],volume_measure=options['volume_measure'])
    return options


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    parser.add_argument('--count',type=int,default=50)
    parser.add_argument('--seed-start',type=int,default=1001)
    parser.add_argument('--resume',action='store_true',help='Resume matching protocol; recorded errors are not silently retried')
    parser.add_argument('--precision',choices=('fp32','fp16'),default='fp32')
    parser.add_argument('--method',choices=('paired','original','reinforced'),default='paired')
    parser.add_argument('--allow-reference-drift',action='store_true',help='FP16 original simulation diagnosis only; record failed reference check')
    args=parser.parse_args()
    if args.allow_reference_drift and (args.precision!='fp16' or args.method!='original'):parser.error('reference drift override requires original FP16 diagnostic evaluation')
    methods=('original','reinforced') if args.method=='paired' else (args.method,)
    if args.count<1 or args.seed_start<0:parser.error('positive count and nonnegative seed required')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=args.resume)
    lock=(out/'.evaluation.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('another evaluator owns this output directory')
    checkpoint=args.checkpoint_dir.resolve();files=[checkpoint/'ppo_final.zip',checkpoint/'vecnormalize.pkl']
    hashes={str(p):digest(p) for p in files};cfg=json.loads((checkpoint/'config.json').read_text())
    sources=[Path(__file__),*sorted((ROOT/'rl/banana_residual').glob('*.py')),ROOT/'scripts/rl_baseline.py',
             ROOT/'scripts/rl_probe/resources.py',ROOT/'scripts/rl_probe/contracts.py',
             *sorted((ROOT/'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge').glob('softbody*.py')),
             ROOT/'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/assets/softbody/materials.json']
    protocol=dict(version=3,precision=args.precision,allow_reference_drift=args.allow_reference_drift,methods=list(methods),checkpoints=hashes,config=cfg,source_sha256={str(p):digest(p) for p in sources},
        count_per_method=args.count,base_seeds=list(range(args.seed_start,args.seed_start+args.count)),
        fixed_scene=True,held_out_sampling_noise_only=True,deterministic_ppo=True,model_validity_limits=True,
        common_contact_guard=cfg['contact_guard'],**environment_protocol(cfg),residual_gain=cfg['residual_gain'],max_episode_steps=cfg['max_episode_steps'],
        success='banana bottom >=3cm, bilateral pad contact and no table contact continuously 2s',
        original='Frozen SmolVLA with zero PPO residual and common contact guard',
        failure_policy='Record known physics/transport errors separately; rebuild worker; stop after 3 consecutive errors. Unknown bugs/disk errors are fatal.',
        retention=dict(physics_recent_episodes=8,policy_recent_chunks=120,log_segment_bytes=8*1024**2,log_backups=3))
    if args.resume:
        if json.loads((out/'protocol.json').read_text())!=protocol:raise RuntimeError('resume protocol/model/source mismatch; use a new output directory')
    else:(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    store=CaseStore(out);store.export();start=time.monotonic()
    cases=[(seed,method) for i,seed in enumerate(protocol['base_seeds']) for method in
           (methods if i%2==0 else tuple(reversed(methods)))]
    if not {(r['base_seed'],r['method']) for r in store.load()}<=set(cases):raise RuntimeError('journal contains cases outside protocol')
    session_id=0
    while (out/f'session-{session_id:03d}').exists():session_id+=1
    session=out/f'session-{session_id:03d}';session.mkdir()
    state=dict(status='starting',pid=os.getpid(),started_unix=time.time(),session=session.name,resumed=args.resume)
    def save():
        state.update(wall_s=time.monotonic()-start,results=summarize(store.load(),args.count,methods))
        tmp=out/'status.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
    save();monitor=ResourceMonitor(session);monitor.start();generation=0
    torch.set_num_threads(1)
    model=None
    class Runner:
        def __init__(self):
            nonlocal generation
            self.env=None;self.norm=None;self.directory=session/f'worker-{generation:03d}';generation+=1
            state.update(worker_directory=str(self.directory),startup_status=str(self.directory/'startup_status.json'));save()
            monitor.phase='initialization';ensure_disk_space(out,required_bytes=64*1024**2)
            try:
                self.env=BananaResidualEnv(self.directory,max_steps=cfg['max_episode_steps'],gamma=cfg['gamma'],
                    residual_gain=cfg['residual_gain'],contact_guard=cfg['contact_guard'],precision=args.precision,allow_reference_drift=args.allow_reference_drift,
                    **environment_protocol(cfg))
                self.norm=VecNormalize.load(files[1],DummyVecEnv([lambda:self.env]))
                self.norm.training=False;self.norm.norm_reward=False
                self.frozen=(self.norm.obs_rms.mean.copy(),self.norm.obs_rms.var.copy(),float(self.norm.obs_rms.count))
            except BaseException:
                if self.env is not None:self.env.close()
                raise
        def run(self,seed,method):
            monitor.phase=method;began=time.monotonic();obs,reset=self.env.reset(options={'base_seed':seed})
            total=0.;steps=0;guards=0;ticks=0;actions=hashlib.sha256()
            while True:
                action=np.zeros(7,np.float32) if method=='original' else model.predict(self.norm.normalize_obs(obs),deterministic=True)[0]
                actions.update(action.tobytes());obs,reward,terminated,truncated,info=self.env.step(action)
                total+=reward;steps+=1;guards+=info['contact_guard_ticks'];ticks+=info['physical_ticks']
                if steps%100==0:state['current']['steps']=steps;save()
                if terminated or truncated:break
            outcome='model_limit' if info['model_limit'] else 'success' if info['is_success'] else 'drop' if info['dropped'] else 'timeout'
            wall=time.monotonic()-began
            return dict(base_seed=seed,method=method,precision=args.precision,outcome=outcome,steps=steps,episode_id=reset['episode_id'],
                worker_directory=str(self.directory),reward=total,sim_seconds=info['sim_seconds'],model_limit=info['model_limit'],
                contact_guard_ticks=guards,physical_ticks=ticks,wall_s=wall,transitions_per_second=steps/wall,action_sha256=actions.hexdigest())
        def close(self):
            try:
                assert np.array_equal(self.norm.obs_rms.mean,self.frozen[0])
                assert np.array_equal(self.norm.obs_rms.var,self.frozen[1])
                assert float(self.norm.obs_rms.count)==self.frozen[2]
            finally:self.env.close()
    def event(kind,row):
        state['status']='running'
        state['current']={**row,'steps':0} if kind=='starting' else None
        if kind=='finished':print(json.dumps(row),flush=True)
        save()
    try:
        model=PPO.load(files[0],device='cpu');model.policy.set_training_mode(False)
        run_cases(cases,store,Runner,recoverable=(InfrastructureError,RemotePhysicsError),physics_errors=(RemotePhysicsError,),on_event=event)
        assert all(digest(p)==hashes[str(p)] for p in files)
        errors=any(r['outcome'] not in VALID for r in store.load())
        state.update(status='completed_with_errors' if errors else 'completed',normalization_frozen=True,checkpoints_unchanged=True);save()
    except BaseException:
        state.update(status='failed',error=traceback.format_exc());save();raise
    finally:
        monitor.phase='cleanup'
        try:state['resources']=monitor.close()
        finally:save();fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

if __name__=='__main__':main()
